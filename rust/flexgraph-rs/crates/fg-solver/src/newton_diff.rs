//! Pillar 7 — End-to-End Differentiable Physics & System Identification (`newton_diff`).
//!
//! Provides a unified FP64 differentiation and parameter-identification layer over
//! [`NewtonModel`], [`NewtonState`], [`NewtonControl`], and [`CoupledMultiSolver`]:
//! - [`NewtonDiffParam`], [`get_newton_param`], and [`set_newton_param`]: validated
//!   getters/setters spanning rigid bodies, contact materials, articulated motors,
//!   Cosserat/VBD cables, and multi-material MLS-MPM continua.
//! - [`NewtonSolverSpec`], [`NewtonTrajectoryLoss`], and [`rollout_newton`]:
//!   declarative multi-physics rollout specification and squared Euclidean tracking loss.
//! - [`kamino_active_set_ift_grad`]: analytical active-set Implicit Function Theorem
//!   (IFT) sensitivity solver for [`KaminoSolverRs`] with exact multi-substep
//!   forward-mode tangent propagation across bilateral joints, implicit PD motors,
//!   gyroscopic midpoint steps, `SE(3)` Lie-group integration, and full anisotropic
//!   elliptic Coulomb sliding friction cones.
//! - [`compute_newton_trajectory_grad`]: Rayon-parallel central FP64 finite-difference
//!   trajectory gradients applicable uniformly across `Kamino`, `VbdUnified`,
//!   `ImplicitMPM`, and coupled multi-solver pipelines.
//! - [`NewtonSysIdConfig`], [`NewtonSysIdResult`], and [`NewtonSysIdOptimizer`]:
//!   projected Adam optimizer in linear or log-parameter space with backtracking line
//!   search and steepest-descent fallback.

use crate::implicit_mpm::{ImplicitMpmConfig, ImplicitMpmSolverRs};
use crate::kamino::{compute_solref_solimp_erp_cfm, KaminoConfig, KaminoSolverRs};
use crate::mpm_materials::{
    alpha_dp_from_friction_deg, cohesion_pa_to_hencky, lame_from_e_nu,
};
use crate::newton_arch::{
    make_vec6, vec6_lin_ang, CoupledMultiSolver, NewtonControl, NewtonJointKind, NewtonJointSpec,
    NewtonModel, NewtonState, PhysicsSolver,
};
use crate::vbd_unified::{VbdCableConfig, VbdUnifiedSolverRs};
use fg_contact::narrowphase::NpShape;
use fg_contact::pipeline::{ContactPointRs, ContactsBuffer};
use fg_math::{so3_dexp, so3_dexp_inv, Mat3, Quat, Se3, SolRefImp, Vec3, Vec6};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const MAX_BAUMGARTE_LIN: f64 = 10.0;
const MAX_BAUMGARTE_ANG: f64 = 10.0;
const RHO_MIN: f64 = 1e-6;
const RHO_MAX: f64 = 1e2;
const ADAPTIVE_RHO_INTERVAL: usize = 8;
const ADAPTIVE_RHO_RATIO: f64 = 10.0;
const RESTITUTION_VEL_THRESHOLD: f64 = 0.1;
const DEFAULT_UNBOUNDED_MOTOR_FORCE: f64 = 1.0e6;
const MIN_DIAG_SCALE: f64 = 1.0e-6;
const ACTIVE_IMPULSE_TOL: f64 = 1.0e-12;
const MOTOR_SAT_REL_TOL: f64 = 1.0e-7;
const SLIP_ELLIPSE_REL_TOL: f64 = 1.0e-5;
const SLIP_VEL_TOL: f64 = 1.0e-9;

// ============================================================================
// Differentiable Parameter Addressing
// ============================================================================

/// Scalar physical parameter addressable inside a [`NewtonModel`] for
/// differentiation and system identification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum NewtonDiffParam {
    /// Rigid-body mass `m` (kg). Body-frame inertia `i_body` is held fixed.
    BodyMass { body_id: usize },
    /// Contact material forward sliding friction coefficient `mu_fwd >= 0`.
    MaterialMuFwd { material_id: usize },
    /// Contact material backward sliding friction coefficient `mu_bwd >= 0`.
    /// Reads `mu_bwd.unwrap_or(mu_fwd)` and writes `mu_bwd = Some(val)`.
    MaterialMuBwd { material_id: usize },
    /// Contact material lateral sliding friction coefficient `mu_lat >= 0`.
    MaterialMuLat { material_id: usize },
    /// Joint implicit PD motor proportional gain `motor_kp >= 0`.
    JointMotorKp { joint_id: usize },
    /// Joint implicit PD motor derivative gain `motor_kd >= 0`.
    JointMotorKd { joint_id: usize },
    /// Cable Young's modulus `E > 0` (Pa).
    CableYoungsModulus { cable_id: usize },
    /// MLS-MPM cloud Young's modulus `E > 0` (Pa); updates Lamé `(mu, lam)`.
    MpmYoungsModulus { cloud_id: usize },
    /// MLS-MPM cloud Drucker-Prager friction angle `phi` in `[0, 90)` deg; updates `alpha_dp`.
    MpmFrictionAngleDeg { cloud_id: usize },
    /// MLS-MPM cloud Mohr-Coulomb cohesion `c >= 0` (Pa); updates Hencky `cohesion_c`.
    MpmCohesionPa { cloud_id: usize },
}

/// Read the current FP64 value of `param` from `model`.
pub fn get_newton_param(model: &NewtonModel, param: &NewtonDiffParam) -> Result<f64, String> {
    match *param {
        NewtonDiffParam::BodyMass { body_id } => model
            .bodies
            .get(body_id)
            .map(|b| b.mass)
            .ok_or_else(|| format!("BodyMass: body_id {body_id} out of bounds ({})", model.bodies.len())),
        NewtonDiffParam::MaterialMuFwd { material_id } => model
            .materials
            .get(material_id)
            .map(|m| m.mu_fwd)
            .ok_or_else(|| {
                format!(
                    "MaterialMuFwd: material_id {material_id} out of bounds ({})",
                    model.materials.len()
                )
            }),
        NewtonDiffParam::MaterialMuBwd { material_id } => model
            .materials
            .get(material_id)
            .map(|m| m.mu_bwd.unwrap_or(m.mu_fwd))
            .ok_or_else(|| {
                format!(
                    "MaterialMuBwd: material_id {material_id} out of bounds ({})",
                    model.materials.len()
                )
            }),
        NewtonDiffParam::MaterialMuLat { material_id } => model
            .materials
            .get(material_id)
            .map(|m| m.mu_lat)
            .ok_or_else(|| {
                format!(
                    "MaterialMuLat: material_id {material_id} out of bounds ({})",
                    model.materials.len()
                )
            }),
        NewtonDiffParam::JointMotorKp { joint_id } => model
            .joints
            .get(joint_id)
            .map(|j| j.motor_kp)
            .ok_or_else(|| {
                format!(
                    "JointMotorKp: joint_id {joint_id} out of bounds ({})",
                    model.joints.len()
                )
            }),
        NewtonDiffParam::JointMotorKd { joint_id } => model
            .joints
            .get(joint_id)
            .map(|j| j.motor_kd)
            .ok_or_else(|| {
                format!(
                    "JointMotorKd: joint_id {joint_id} out of bounds ({})",
                    model.joints.len()
                )
            }),
        NewtonDiffParam::CableYoungsModulus { cable_id } => model
            .cables
            .get(cable_id)
            .map(|c| c.youngs_modulus)
            .ok_or_else(|| {
                format!(
                    "CableYoungsModulus: cable_id {cable_id} out of bounds ({})",
                    model.cables.len()
                )
            }),
        NewtonDiffParam::MpmYoungsModulus { cloud_id } => model
            .mpm_clouds
            .get(cloud_id)
            .map(|c| c.material.youngs_modulus)
            .ok_or_else(|| {
                format!(
                    "MpmYoungsModulus: cloud_id {cloud_id} out of bounds ({})",
                    model.mpm_clouds.len()
                )
            }),
        NewtonDiffParam::MpmFrictionAngleDeg { cloud_id } => model
            .mpm_clouds
            .get(cloud_id)
            .map(|c| c.material.friction_angle_deg)
            .ok_or_else(|| {
                format!(
                    "MpmFrictionAngleDeg: cloud_id {cloud_id} out of bounds ({})",
                    model.mpm_clouds.len()
                )
            }),
        NewtonDiffParam::MpmCohesionPa { cloud_id } => {
            let cloud = model.mpm_clouds.get(cloud_id).ok_or_else(|| {
                format!(
                    "MpmCohesionPa: cloud_id {cloud_id} out of bounds ({})",
                    model.mpm_clouds.len()
                )
            })?;
            let mat = &cloud.material;
            let bulk_denom = (1.0 - 2.0 * mat.poisson_ratio).max(1e-6);
            let bulk_k = (mat.youngs_modulus / (3.0 * bulk_denom)).max(1e-6);
            let tan_phi = mat.friction_angle_deg.to_radians().tan().max(1e-3);
            Ok(mat.cohesion_c * bulk_k * tan_phi)
        }
    }
}

/// Write `val` into `model` for `param`, enforcing finiteness and physical domain bounds.
///
/// Derived constitutive fields are updated consistently:
/// - `MpmYoungsModulus` recomputes Lamé `(mu, lam)` from `(val, poisson_ratio)` while
///   leaving `cohesion_c` (Hencky threshold) unchanged.
/// - `MpmFrictionAngleDeg` recomputes `alpha_dp`.
/// - `MpmCohesionPa` recomputes `cohesion_c` via [`cohesion_pa_to_hencky`].
/// - `BodyMass` updates `body.mass` while leaving `i_body` unchanged so the partial
///   derivative `d/dm` is explicit and decoupled from rotational inertia.
pub fn set_newton_param(
    model: &mut NewtonModel,
    param: &NewtonDiffParam,
    val: f64,
) -> Result<(), String> {
    if !val.is_finite() {
        return Err(format!("set_newton_param({param:?}): value must be finite, got {val}"));
    }
    match *param {
        NewtonDiffParam::BodyMass { body_id } => {
            let n = model.bodies.len();
            let body = model
                .bodies
                .get_mut(body_id)
                .ok_or_else(|| format!("BodyMass: body_id {body_id} out of bounds ({n})"))?;
            if body.is_static {
                if val < 0.0 {
                    return Err(format!("BodyMass[{body_id}] (static): expected >= 0, got {val}"));
                }
            } else if val <= 0.0 {
                return Err(format!("BodyMass[{body_id}] (dynamic): expected > 0, got {val}"));
            }
            body.mass = val;
        }
        NewtonDiffParam::MaterialMuFwd { material_id } => {
            if val < 0.0 {
                return Err(format!("MaterialMuFwd[{material_id}]: expected >= 0, got {val}"));
            }
            let n = model.materials.len();
            let mat = model
                .materials
                .get_mut(material_id)
                .ok_or_else(|| format!("MaterialMuFwd: material_id {material_id} out of bounds ({n})"))?;
            mat.mu_fwd = val;
        }
        NewtonDiffParam::MaterialMuBwd { material_id } => {
            if val < 0.0 {
                return Err(format!("MaterialMuBwd[{material_id}]: expected >= 0, got {val}"));
            }
            let n = model.materials.len();
            let mat = model
                .materials
                .get_mut(material_id)
                .ok_or_else(|| format!("MaterialMuBwd: material_id {material_id} out of bounds ({n})"))?;
            mat.mu_bwd = Some(val);
        }
        NewtonDiffParam::MaterialMuLat { material_id } => {
            if val < 0.0 {
                return Err(format!("MaterialMuLat[{material_id}]: expected >= 0, got {val}"));
            }
            let n = model.materials.len();
            let mat = model
                .materials
                .get_mut(material_id)
                .ok_or_else(|| format!("MaterialMuLat: material_id {material_id} out of bounds ({n})"))?;
            mat.mu_lat = val;
        }
        NewtonDiffParam::JointMotorKp { joint_id } => {
            if val < 0.0 {
                return Err(format!("JointMotorKp[{joint_id}]: expected >= 0, got {val}"));
            }
            let n = model.joints.len();
            let joint = model
                .joints
                .get_mut(joint_id)
                .ok_or_else(|| format!("JointMotorKp: joint_id {joint_id} out of bounds ({n})"))?;
            joint.motor_kp = val;
        }
        NewtonDiffParam::JointMotorKd { joint_id } => {
            if val < 0.0 {
                return Err(format!("JointMotorKd[{joint_id}]: expected >= 0, got {val}"));
            }
            let n = model.joints.len();
            let joint = model
                .joints
                .get_mut(joint_id)
                .ok_or_else(|| format!("JointMotorKd: joint_id {joint_id} out of bounds ({n})"))?;
            joint.motor_kd = val;
        }
        NewtonDiffParam::CableYoungsModulus { cable_id } => {
            if val <= 0.0 {
                return Err(format!("CableYoungsModulus[{cable_id}]: expected > 0, got {val}"));
            }
            let n = model.cables.len();
            let cable = model
                .cables
                .get_mut(cable_id)
                .ok_or_else(|| format!("CableYoungsModulus: cable_id {cable_id} out of bounds ({n})"))?;
            cable.youngs_modulus = val;
        }
        NewtonDiffParam::MpmYoungsModulus { cloud_id } => {
            if val <= 0.0 {
                return Err(format!("MpmYoungsModulus[{cloud_id}]: expected > 0, got {val}"));
            }
            let n = model.mpm_clouds.len();
            let cloud = model
                .mpm_clouds
                .get_mut(cloud_id)
                .ok_or_else(|| format!("MpmYoungsModulus: cloud_id {cloud_id} out of bounds ({n})"))?;
            let (mu, lam) = lame_from_e_nu(val, cloud.material.poisson_ratio);
            if !mu.is_finite() || !lam.is_finite() {
                return Err(format!(
                    "MpmYoungsModulus[{cloud_id}]: non-finite Lame parameters for E={val}"
                ));
            }
            cloud.material.youngs_modulus = val;
            cloud.material.mu = mu;
            cloud.material.lam = lam;
        }
        NewtonDiffParam::MpmFrictionAngleDeg { cloud_id } => {
            if !(0.0..90.0).contains(&val) {
                return Err(format!(
                    "MpmFrictionAngleDeg[{cloud_id}]: expected in [0, 90), got {val}"
                ));
            }
            let n = model.mpm_clouds.len();
            let cloud = model
                .mpm_clouds
                .get_mut(cloud_id)
                .ok_or_else(|| format!("MpmFrictionAngleDeg: cloud_id {cloud_id} out of bounds ({n})"))?;
            cloud.material.friction_angle_deg = val;
            cloud.material.alpha_dp = alpha_dp_from_friction_deg(val);
        }
        NewtonDiffParam::MpmCohesionPa { cloud_id } => {
            if val < 0.0 {
                return Err(format!("MpmCohesionPa[{cloud_id}]: expected >= 0, got {val}"));
            }
            let n = model.mpm_clouds.len();
            let cloud = model
                .mpm_clouds
                .get_mut(cloud_id)
                .ok_or_else(|| format!("MpmCohesionPa: cloud_id {cloud_id} out of bounds ({n})"))?;
            let mat = &mut cloud.material;
            mat.cohesion_c = cohesion_pa_to_hencky(
                val,
                mat.youngs_modulus,
                mat.poisson_ratio,
                mat.friction_angle_deg,
            );
        }
    }
    Ok(())
}

fn param_is_strictly_positive(model: &NewtonModel, param: &NewtonDiffParam) -> bool {
    match *param {
        NewtonDiffParam::BodyMass { body_id } => {
            model.bodies.get(body_id).map_or(true, |b| !b.is_static)
        }
        NewtonDiffParam::CableYoungsModulus { .. }
        | NewtonDiffParam::MpmYoungsModulus { .. } => true,
        NewtonDiffParam::MaterialMuFwd { .. }
        | NewtonDiffParam::MaterialMuBwd { .. }
        | NewtonDiffParam::MaterialMuLat { .. }
        | NewtonDiffParam::JointMotorKp { .. }
        | NewtonDiffParam::JointMotorKd { .. }
        | NewtonDiffParam::MpmFrictionAngleDeg { .. }
        | NewtonDiffParam::MpmCohesionPa { .. } => false,
    }
}

// ============================================================================
// Solver Spec, Trajectory Loss & Rollout
// ============================================================================

/// Declarative multi-physics solver configuration compiled into a [`CoupledMultiSolver`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct NewtonSolverSpec {
    /// Broadphase spatial hash cell size (m).
    pub cell_size: f64,
    /// Optional rigid-body closed-loop Proximal-ADMM solver configuration.
    pub kamino: Option<KaminoConfig>,
    /// Optional matrix-free implicit APIC MLS-MPM solver configuration.
    pub implicit_mpm: Option<ImplicitMpmConfig>,
    /// Optional unified colored VBD Cosserat cable solver configuration.
    pub vbd_cable: Option<VbdCableConfig>,
}

impl Default for NewtonSolverSpec {
    fn default() -> Self {
        Self {
            cell_size: 0.25,
            kamino: None,
            implicit_mpm: None,
            vbd_cable: None,
        }
    }
}

impl NewtonSolverSpec {
    /// Construct a [`CoupledMultiSolver`] bound to `model`'s collision pipeline.
    ///
    /// If all three solver options are `None`, defaults to [`KaminoConfig::default`].
    pub fn build_coupled_solver(&self, model: &NewtonModel) -> Result<CoupledMultiSolver, String> {
        if !self.cell_size.is_finite() || self.cell_size <= 0.0 {
            return Err(format!(
                "NewtonSolverSpec.cell_size must be finite and > 0, got {}",
                self.cell_size
            ));
        }

        let mut solvers: Vec<Box<dyn PhysicsSolver>> = Vec::new();
        if let Some(ref cfg) = self.kamino {
            solvers.push(Box::new(KaminoSolverRs::new(cfg.clone())));
        }
        if let Some(ref cfg) = self.vbd_cable {
            solvers.push(Box::new(VbdUnifiedSolverRs::new(cfg.clone())));
        }
        if let Some(ref cfg) = self.implicit_mpm {
            cfg.validate()?;
            solvers.push(Box::new(ImplicitMpmSolverRs::new(cfg.clone())));
        }
        if solvers.is_empty() {
            solvers.push(Box::new(KaminoSolverRs::new(KaminoConfig::default())));
        }

        let pipeline = model.build_collision_pipeline(self.cell_size);
        Ok(CoupledMultiSolver::new(pipeline, solvers))
    }
}

/// Weighted squared Euclidean terminal-state tracking loss:
/// `L = sum 0.5 * w * ||x - x_ref||^2`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct NewtonTrajectoryLoss {
    /// Target world-frame body positions `(body_id, pos_ref)`.
    pub body_pos_targets: Vec<(usize, Vec3)>,
    /// Target world-frame body linear velocities `(body_id, vel_ref)`.
    pub body_vel_targets: Vec<(usize, Vec3)>,
    /// Target world-frame cable vertex positions `(global_vertex_id, pos_ref)`.
    pub cable_pos_targets: Vec<(usize, Vec3)>,
    /// Optional target MLS-MPM mass-weighted center of mass.
    pub mpm_com_target: Option<Vec3>,
    /// Weight applied to rigid-body position error terms.
    pub w_body_pos: f64,
    /// Weight applied to rigid-body linear velocity error terms.
    pub w_body_vel: f64,
    /// Weight applied to cable vertex position error terms.
    pub w_cable_pos: f64,
    /// Weight applied to MLS-MPM center-of-mass error term.
    pub w_mpm_com: f64,
}

impl Default for NewtonTrajectoryLoss {
    fn default() -> Self {
        Self {
            body_pos_targets: Vec::new(),
            body_vel_targets: Vec::new(),
            cable_pos_targets: Vec::new(),
            mpm_com_target: None,
            w_body_pos: 1.0,
            w_body_vel: 1.0,
            w_cable_pos: 1.0,
            w_mpm_com: 1.0,
        }
    }
}

impl NewtonTrajectoryLoss {
    /// Compute the scalar tracking loss `sum 0.5 * w * ||x - x_ref||^2` at `state`.
    pub fn evaluate(&self, state: &NewtonState, model: &NewtonModel) -> f64 {
        let mut loss = 0.0_f64;

        for &(bid, target) in &self.body_pos_targets {
            if let Some(pose) = state.body_pose.get(bid) {
                loss += 0.5 * self.w_body_pos * (pose.pos - target).norm_sq();
            }
        }
        for &(bid, target) in &self.body_vel_targets {
            if let Some(&vel) = state.body_vel.get(bid) {
                let (v_lin, _) = vec6_lin_ang(vel);
                loss += 0.5 * self.w_body_vel * (v_lin - target).norm_sq();
            }
        }
        for &(vid, target) in &self.cable_pos_targets {
            if let Some(&pos) = state.cable_pos.get(vid) {
                loss += 0.5 * self.w_cable_pos * (pos - target).norm_sq();
            }
        }
        if let Some(target) = self.mpm_com_target {
            if let Some(com) = mpm_center_of_mass(state, model) {
                loss += 0.5 * self.w_mpm_com * (com - target).norm_sq();
            }
        }

        loss
    }
}

fn mpm_center_of_mass(state: &NewtonState, model: &NewtonModel) -> Option<Vec3> {
    let n = model.total_mpm_particles.min(state.particle_pos.len());
    if n == 0 {
        return None;
    }
    let mut sum_pos = Vec3::ZERO;
    let mut sum_mass = 0.0_f64;
    for p in 0..n {
        let mp = model.particle_mass.get(p).copied().unwrap_or(0.0);
        if mp.is_finite() && mp > 0.0 {
            sum_pos += state.particle_pos[p] * mp;
            sum_mass += mp;
        }
    }
    if sum_mass > 0.0 {
        Some(sum_pos / sum_mass)
    } else {
        let mean = state.particle_pos[..n]
            .iter()
            .fold(Vec3::ZERO, |acc, &p| acc + p)
            / (n as f64);
        Some(mean)
    }
}

/// Execute a deterministic multi-step rollout with the solvers specified in `solver_spec`.
///
/// Control handling:
/// - `controls.is_empty()`: broadcasts [`NewtonControl::zero_for`] across all steps.
/// - `controls.len() == 1`: broadcasts `controls[0]` across all steps.
/// - `controls.len() == steps`: applies `controls[step_idx]` at step `step_idx`.
pub fn rollout_newton(
    model: &NewtonModel,
    init_state: &NewtonState,
    controls: &[NewtonControl],
    solver_spec: &NewtonSolverSpec,
    dt: f64,
    steps: usize,
) -> Result<NewtonState, String> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(format!("rollout_newton requires finite dt > 0, got {dt}"));
    }
    if !controls.is_empty() && controls.len() != 1 && controls.len() != steps {
        return Err(format!(
            "rollout_newton: controls len {} must be 0, 1, or steps ({steps})",
            controls.len()
        ));
    }
    if steps == 0 {
        return Ok(init_state.clone());
    }

    let mut coupled = solver_spec.build_coupled_solver(model)?;
    let mut s0 = init_state.clone();
    let mut s1 = init_state.clone();
    let zero_ctrl = if controls.is_empty() {
        Some(NewtonControl::zero_for(model))
    } else {
        None
    };

    for step_idx in 0..steps {
        let ctrl = if let Some(ref zc) = zero_ctrl {
            zc
        } else if controls.len() == 1 {
            &controls[0]
        } else {
            &controls[step_idx]
        };
        coupled.step_coupled(model, &mut s0, &mut s1, ctrl, dt)?;
    }

    if !s0.is_finite() {
        return Err("rollout_newton produced non-finite state".to_string());
    }
    Ok(s0)
}

/// Multi-timestamp tracking loss summed over `(step_idx, loss_spec)` checkpoints.
///
/// Checkpoint `step_idx == 0` evaluates directly against `init_state`; `step_idx >= 1`
/// evaluates immediately after completing step `step_idx`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NewtonSeriesLoss {
    pub checkpoints: Vec<(usize, NewtonTrajectoryLoss)>,
}

/// Evaluate a multi-timestamp [`NewtonSeriesLoss`] across a deterministic rollout.
///
/// Control handling matches [`rollout_newton`] against `max_step = max(step_idx)`.
pub fn rollout_newton_series_loss(
    model: &NewtonModel,
    init_state: &NewtonState,
    controls: &[NewtonControl],
    solver_spec: &NewtonSolverSpec,
    dt: f64,
    series_loss: &NewtonSeriesLoss,
) -> Result<f64, String> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(format!(
            "rollout_newton_series_loss requires finite dt > 0, got {dt}"
        ));
    }
    if series_loss.checkpoints.is_empty() {
        return Err("rollout_newton_series_loss requires at least 1 checkpoint".to_string());
    }

    let mut order: Vec<usize> = (0..series_loss.checkpoints.len()).collect();
    order.sort_by_key(|&idx| series_loss.checkpoints[idx].0);
    let max_step = series_loss.checkpoints[*order.last().expect("non-empty")].0;

    if !controls.is_empty()
        && controls.len() != 1
        && (max_step == 0 || controls.len() != max_step)
    {
        return Err(format!(
            "rollout_newton_series_loss: controls len {} must be 0, 1, or max_step ({max_step})",
            controls.len()
        ));
    }

    let mut total_loss = 0.0_f64;
    let mut cursor = 0usize;
    while cursor < order.len() && series_loss.checkpoints[order[cursor]].0 == 0 {
        total_loss += series_loss.checkpoints[order[cursor]]
            .1
            .evaluate(init_state, model);
        cursor += 1;
    }

    if max_step > 0 {
        let mut coupled = solver_spec.build_coupled_solver(model)?;
        let mut s0 = init_state.clone();
        let mut s1 = init_state.clone();
        let zero_ctrl = if controls.is_empty() {
            Some(NewtonControl::zero_for(model))
        } else {
            None
        };

        for step_idx in 0..max_step {
            let ctrl = if let Some(ref zc) = zero_ctrl {
                zc
            } else if controls.len() == 1 {
                &controls[0]
            } else {
                &controls[step_idx]
            };
            coupled.step_coupled(model, &mut s0, &mut s1, ctrl, dt)?;
            let cur_step = step_idx + 1;
            while cursor < order.len() && series_loss.checkpoints[order[cursor]].0 == cur_step {
                total_loss += series_loss.checkpoints[order[cursor]].1.evaluate(&s0, model);
                cursor += 1;
            }
        }

        if !s0.is_finite() {
            return Err("rollout_newton_series_loss produced non-finite state".to_string());
        }
    }

    if !total_loss.is_finite() {
        return Err("rollout_newton_series_loss produced non-finite loss".to_string());
    }
    Ok(total_loss)
}

// ============================================================================
// Analytical Kamino Active-Set IFT Sensitivity
// ============================================================================

/// Result of an analytical active-set IFT gradient evaluation for [`KaminoSolverRs`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KaminoIftGradResult {
    /// Loss evaluated at the converged post-step state.
    pub loss: f64,
    /// Analytical sensitivities `dL/dtheta` aligned with `params`.
    pub grads: Vec<f64>,
    /// Number of active unilateral contact blocks (`z_n > 0`) on the final substep.
    pub active_contacts: usize,
    /// Number of active motor constraint rows (`|z| > 0`) on the final substep.
    pub active_motors: usize,
}

#[derive(Copy, Clone)]
struct SanitizedKaminoCfg {
    substeps: usize,
    max_iters: usize,
    rho: f64,
    alpha: f64,
    tol_primal: f64,
    tol_dual: f64,
    erp: f64,
    cfm: f64,
    adaptive_rho: bool,
    use_gyroscopic: bool,
    enable_torsional_friction: bool,
    use_material_solref: bool,
}

fn sanitize_kamino_cfg(cfg: &KaminoConfig) -> SanitizedKaminoCfg {
    SanitizedKaminoCfg {
        substeps: cfg.substeps.max(1),
        max_iters: cfg.max_iters.max(1),
        rho: if cfg.rho.is_finite() {
            cfg.rho.clamp(RHO_MIN, RHO_MAX)
        } else {
            1e-2
        },
        alpha: if cfg.alpha_overrelax.is_finite() {
            cfg.alpha_overrelax.clamp(0.1, 1.99)
        } else {
            1.6
        },
        tol_primal: if cfg.tol_primal.is_finite() && cfg.tol_primal > 0.0 {
            cfg.tol_primal
        } else {
            1e-6
        },
        tol_dual: if cfg.tol_dual.is_finite() && cfg.tol_dual > 0.0 {
            cfg.tol_dual
        } else {
            1e-6
        },
        erp: if cfg.erp.is_finite() {
            cfg.erp.clamp(0.0, 1.0)
        } else {
            0.2
        },
        cfm: if cfg.cfm.is_finite() && cfg.cfm >= 0.0 {
            cfg.cfm
        } else {
            1e-8
        },
        adaptive_rho: cfg.adaptive_rho,
        use_gyroscopic: cfg.use_gyroscopic,
        enable_torsional_friction: cfg.enable_torsional_friction,
        use_material_solref: cfg.use_material_solref,
    }
}

#[derive(Copy, Clone)]
enum IftRowKind {
    Bilateral,
    UnilateralPos,
    UnilateralNeg,
    Motor { limit: f64 },
    ContactNormal {
        mu_fwd: f64,
        mu_bwd: f64,
        mu_lat: f64,
        mu_torsion: f64,
        fwd_on_b: bool,
        has_torsion: bool,
    },
    ContactTangent,
    ContactTorsion,
}

#[derive(Copy, Clone)]
enum RowMeta {
    JointLin {
        joint_idx: usize,
        dir: Vec3,
        axis_mode: JointLinMode,
        err_raw: f64,
        erp_j: f64,
    },
    JointAng {
        joint_idx: usize,
        dir: Vec3,
        axis_mode: JointAngMode,
        err_raw: f64,
        erp_j: f64,
    },
    JointLimit {
        joint_idx: usize,
        is_revolute: bool,
        coord: f64,
        limit_val: f64,
        is_lower: bool,
        erp_j: f64,
        max_bias: f64,
    },
    JointMotor {
        joint_idx: usize,
        is_revolute: bool,
        coord: f64,
        q_des: f64,
        qd_des: f64,
        kp: f64,
        kd: f64,
    },
    ContactNormal {
        contact_idx: usize,
        pen: f64,
        baumgarte_active: bool,
        bounce_active: bool,
        restitution: f64,
        erp_eff: f64,
        derp_dpen: f64,
        dcfm_dpen: f64,
        dcfm_dwii: f64,
    },
    ContactTangent {
        contact_idx: usize,
        is_t2: bool,
    },
    ContactTorsion {
        contact_idx: usize,
    },
}

#[derive(Copy, Clone)]
enum JointLinMode {
    FixedAxis,
    PrismaticT1,
    PrismaticT2,
    Distance,
}

#[derive(Copy, Clone)]
enum JointAngMode {
    RevoluteT1,
    RevoluteT2,
    FixedAxis,
}

#[derive(Copy, Clone)]
struct IftConstraintRow {
    body_a: Option<usize>,
    body_b: Option<usize>,
    j_a: Vec6,
    j_b: Vec6,
    rhs: f64,
    cfm_eff: f64,
    kind: IftRowKind,
    meta: RowMeta,
}

#[derive(Copy, Clone)]
struct IftContactCache {
    local_a: Option<usize>,
    local_b: Option<usize>,
    r_a_local: Vec3,
    r_b_local: Vec3,
    world_pt_init: Vec3,
    normal: Vec3,
    t1: Vec3,
    t2: Vec3,
    penetration_init: f64,
    mu_fwd: f64,
    mu_bwd: f64,
    mu_lat: f64,
    mu_torsion: f64,
    fwd_on_b: bool,
    restitution: f64,
    solref: [f64; 2],
    solimp: [f64; 5],
    material_a: usize,
    material_b: usize,
    friction_overridden: bool,
    fric_axis_local: Option<Vec3>,
    fric_owner_is_b: bool,
    is_sphere_a: bool,
    radius_a: f64,
    local_pos_a: Vec3,
    is_sphere_b: bool,
    radius_b: f64,
    local_pos_b: Vec3,
    is_plane_a: bool,
    is_plane_b: bool,
    is_sdf_a: bool,
}

#[inline]
fn vec3_is_finite(v: Vec3) -> bool {
    v.0[0].is_finite() && v.0[1].is_finite() && v.0[2].is_finite()
}

#[inline]
fn vec6_is_finite(v: Vec6) -> bool {
    v.0.iter().all(|x| x.is_finite())
}

#[inline]
fn orthonormal_basis(n_raw: Vec3) -> (Vec3, Vec3, Vec3) {
    let n = n_raw.normalized_or(Vec3::EZ);
    let ref_v = if n.x().abs() < 0.9 { Vec3::EX } else { Vec3::EY };
    let t1 = ref_v.cross(n).normalized_or(Vec3::EX);
    let t2 = n.cross(t1).normalized_or(Vec3::EY);
    (n, t1, t2)
}

#[inline]
fn contact_orthonormal_basis(n_raw: Vec3, tangent_hint: Option<Vec3>) -> (Vec3, Vec3, Vec3) {
    let n = n_raw.normalized_or(Vec3::EZ);
    if let Some(hint) = tangent_hint {
        if vec3_is_finite(hint) {
            let proj = hint - n * n.dot(hint);
            let p_sq = proj.norm_sq();
            if p_sq.is_finite() && p_sq > 1e-12 {
                let t1 = proj / p_sq.sqrt();
                let t2 = n.cross(t1).normalized_or(Vec3::EY);
                return (n, t1, t2);
            }
        }
    }
    orthonormal_basis(n)
}

#[inline]
fn orthonormal_basis_tangent(
    n_raw: Vec3,
    dn_raw: Vec3,
) -> (Vec3, Vec3, Vec3, Vec3, Vec3, Vec3) {
    let n_sq = n_raw.norm_sq();
    if n_sq <= 1e-24 {
        return (
            Vec3::EZ,
            Vec3::EX,
            Vec3::EY,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
        );
    }
    let n_norm = n_sq.sqrt();
    let n = n_raw / n_norm;
    let dn = (dn_raw - n * n.dot(dn_raw)) / n_norm;
    let ref_v = if n.x().abs() < 0.9 { Vec3::EX } else { Vec3::EY };
    let c1 = ref_v.cross(n);
    let c1_sq = c1.norm_sq();
    if c1_sq <= 1e-24 {
        return (
            n,
            Vec3::EX,
            n.cross(Vec3::EX),
            dn,
            Vec3::ZERO,
            dn.cross(Vec3::EX),
        );
    }
    let c1_norm = c1_sq.sqrt();
    let t1 = c1 / c1_norm;
    let dc1 = ref_v.cross(dn);
    let dt1 = (dc1 - t1 * t1.dot(dc1)) / c1_norm;
    let t2 = n.cross(t1);
    let dt2 = dn.cross(t1) + n.cross(dt1);
    (n, t1, t2, dn, dt1, dt2)
}

#[inline]
fn body_inertia_world_inv(rot: Quat, inv_i_body: Vec3) -> Mat3 {
    let r = rot.to_mat3();
    r.mul_mat(Mat3::diag(inv_i_body.0))
        .mul_mat(r.transpose())
        .symmetrize()
}

#[inline]
fn apply_minv_vec6(inv_m: f64, inv_i_w: Mat3, j: Vec6) -> Vec6 {
    let (lin, ang) = vec6_lin_ang(j);
    make_vec6(lin * inv_m, inv_i_w.mul_vec(ang))
}

fn solve_gyroscopic_midpoint_with_tangent(
    i_body: Vec3,
    w0: Vec3,
    tau_b: Vec3,
    h: f64,
) -> (Vec3, Mat3) {
    let i_mat = Mat3::diag(i_body.0);
    let inv_i = Vec3::new(1.0 / i_body.x(), 1.0 / i_body.y(), 1.0 / i_body.z());
    let mul_i = |v: Vec3| Vec3::new(i_body.x() * v.x(), i_body.y() * v.y(), i_body.z() * v.z());
    let mul_inv_i = |v: Vec3| Vec3::new(inv_i.x() * v.x(), inv_i.y() * v.y(), inv_i.z() * v.z());

    let l0 = mul_i(w0);
    let h_tau = tau_b * h;
    let scale = (l0 + h_tau).norm().max(1.0);
    let tol = 1e-13 * scale;

    let mut w = w0 + mul_inv_i(h_tau - w0.cross(l0) * h);
    if !vec3_is_finite(w) {
        w = w0;
    }

    for _ in 0..8 {
        let wm = (w0 + w) * 0.5;
        let lm = mul_i(wm);
        let f = mul_i(w - w0) + wm.cross(lm) * h - h_tau;
        if f.norm() <= tol {
            break;
        }
        let jac = i_mat + (wm.skew().mul_mat(i_mat) - lm.skew()) * (0.5 * h);
        let Some(jac_inv) = jac.inv() else {
            break;
        };
        let dw = jac_inv.mul_vec(f);
        if !vec3_is_finite(dw) {
            break;
        }
        w -= dw;
    }

    let w_sol = if vec3_is_finite(w) {
        w
    } else {
        w0 + mul_inv_i(h_tau)
    };
    let wm = (w0 + w_sol) * 0.5;
    let lm = mul_i(wm);
    let jac = i_mat + (wm.skew().mul_mat(i_mat) - lm.skew()) * (0.5 * h);
    let jac_inv = jac.inv().unwrap_or_else(|| Mat3::diag(inv_i.0));
    (w_sol, jac_inv)
}

fn project_elliptic_disk(yt1: f64, yt2: f64, r1: f64, r2: f64) -> (f64, f64) {
    if !yt1.is_finite() || !yt2.is_finite() || !r1.is_finite() || !r2.is_finite() {
        return (0.0, 0.0);
    }
    let max_r = r1.max(r2);
    if max_r <= 1e-15 {
        return (0.0, 0.0);
    }
    let s1 = r1 / max_r;
    let s2 = r2 / max_r;
    if s1 <= 1e-12 {
        return (0.0, yt2.clamp(-r2, r2));
    }
    if s2 <= 1e-12 {
        return (yt1.clamp(-r1, r1), 0.0);
    }

    let y1 = yt1 / max_r;
    let y2 = yt2 / max_r;
    let e = (y1 / s1).hypot(y2 / s2);
    if !e.is_finite() {
        return (0.0, 0.0);
    }
    if e <= 1.0 {
        return (yt1, yt2);
    }
    if (s1 - s2).abs() <= 1e-12 {
        let scale = 1.0 / e;
        return (yt1 * scale, yt2 * scale);
    }

    let s1_sq = s1 * s1;
    let s2_sq = s2 * s2;
    let a1 = s1 * y1;
    let a2 = s2 * y2;
    let mut lo = 0.0_f64;
    let mut hi = a1.abs() + a2.abs();
    let mut t = 0.5 * hi;

    for _ in 0..16 {
        let d1 = s1_sq + t;
        let d2 = s2_sq + t;
        let p1 = a1 / d1;
        let p2 = a2 / d2;
        let g = p1 * p1 + p2 * p2 - 1.0;
        if g.abs() <= 1e-13 || (hi - lo) <= 1e-13 * (1.0 + t) {
            break;
        }
        if g > 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        let dg = -2.0 * (p1 * p1 / d1 + p2 * p2 / d2);
        let next = if dg.is_finite() && dg.abs() > 1e-30 {
            t - g / dg
        } else {
            0.5 * (lo + hi)
        };
        t = if next > lo && next < hi {
            next
        } else {
            0.5 * (lo + hi)
        };
    }

    let x1 = (s1_sq * y1 / (s1_sq + t)) * max_r;
    let x2 = (s2_sq * y2 / (s2_sq + t)) * max_r;
    if x1.is_finite() && x2.is_finite() {
        (x1, x2)
    } else {
        let scale = 1.0 / e;
        (yt1 * scale, yt2 * scale)
    }
}

fn factor_spd_preconditioned(
    w: &[f64],
    diag_d: &[f64],
    m: usize,
    rho: f64,
    l_out: &mut [f64],
) -> Result<f64, String> {
    let mut diag_scale = 0.0_f64;
    for i in 0..m {
        diag_scale = diag_scale.max((w[i * m + i] + rho * diag_d[i]).abs());
    }
    diag_scale = diag_scale.max(1.0);

    const SHIFTS: [f64; 6] = [0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2];
    for &rel_shift in &SHIFTS {
        let shift = rel_shift * diag_scale;
        let min_piv = 1e-15 * diag_scale;
        let mut ok = true;
        l_out.fill(0.0);

        for i in 0..m {
            let row_i = i * m;
            for j in 0..=i {
                let row_j = j * m;
                let mut sum = w[row_i + j];
                if i == j {
                    sum += rho * diag_d[i] + shift;
                }
                for k in 0..j {
                    sum -= l_out[row_i + k] * l_out[row_j + k];
                }
                if i == j {
                    if !sum.is_finite() || sum <= min_piv {
                        ok = false;
                        break;
                    }
                    l_out[row_i + i] = sum.sqrt();
                } else {
                    l_out[row_i + j] = sum / l_out[row_j + j];
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            return Ok(shift);
        }
    }
    Err("newton_diff: SPD Cholesky factorization failed in Kamino IFT".to_string())
}

fn solve_cholesky(l: &[f64], m: usize, rhs: &[f64], y: &mut [f64], x: &mut [f64]) {
    for i in 0..m {
        let row_i = i * m;
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= l[row_i + k] * y[k];
        }
        y[i] = sum / l[row_i + i];
    }
    for i in (0..m).rev() {
        let mut sum = y[i];
        for k in (i + 1)..m {
            sum -= l[k * m + i] * x[k];
        }
        x[i] = sum / l[i * m + i];
    }
}

/// Dense multi-RHS linear solve `A X = B` (`A` is `n x n`, `B` is `n x k`) using
/// Gaussian elimination with partial pivoting and Tikhonov normal-equation fallback
/// if `A` is numerically rank-deficient (e.g. zero-CFM redundant coplanar contacts).
fn solve_dense_linear_multi_rhs(a_in: &[f64], b_in: &[f64], n: usize, k: usize) -> Vec<f64> {
    if n == 0 || k == 0 {
        return vec![0.0; n * k];
    }

    let max_abs = a_in.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())).max(1.0);
    let piv_tol = 1e-13 * max_abs;

    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    let mut singular = false;

    for col in 0..n {
        let mut best_row = col;
        let mut best_val = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > best_val {
                best_val = v;
                best_row = row;
            }
        }
        if !best_val.is_finite() || best_val <= piv_tol {
            singular = true;
            break;
        }
        if best_row != col {
            for c in col..n {
                a.swap(col * n + c, best_row * n + c);
            }
            for rhs_c in 0..k {
                b.swap(col * k + rhs_c, best_row * k + rhs_c);
            }
        }
        let piv = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / piv;
            a[row * n + col] = 0.0;
            for c in (col + 1)..n {
                a[row * n + c] -= factor * a[col * n + c];
            }
            for rhs_c in 0..k {
                b[row * k + rhs_c] -= factor * b[col * k + rhs_c];
            }
        }
    }

    if !singular {
        let mut x = vec![0.0; n * k];
        for row in (0..n).rev() {
            let diag = a[row * n + row];
            for rhs_c in 0..k {
                let mut sum = b[row * k + rhs_c];
                for c in (row + 1)..n {
                    sum -= a[row * n + c] * x[c * k + rhs_c];
                }
                x[row * k + rhs_c] = sum / diag;
            }
        }
        return x;
    }

    // Damped normal equations: (A^T A + lam I) X = A^T B.
    let mut ata = vec![0.0; n * n];
    let mut atb = vec![0.0; n * k];
    for r in 0..n {
        for i in 0..n {
            let ari = a_in[r * n + i];
            if ari == 0.0 {
                continue;
            }
            for j in i..n {
                ata[i * n + j] += ari * a_in[r * n + j];
            }
            for rhs_c in 0..k {
                atb[i * k + rhs_c] += ari * b_in[r * k + rhs_c];
            }
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            ata[j * n + i] = ata[i * n + j];
        }
    }
    let lam = 1e-11 * max_abs * max_abs;
    let diag_ones = vec![1.0; n];
    let mut l_mat = vec![0.0; n * n];
    if factor_spd_preconditioned(&ata, &diag_ones, n, lam, &mut l_mat).is_ok() {
        let mut rhs_col = vec![0.0; n];
        let mut y = vec![0.0; n];
        let mut sol_col = vec![0.0; n];
        let mut x = vec![0.0; n * k];
        for rhs_c in 0..k {
            for i in 0..n {
                rhs_col[i] = atb[i * k + rhs_c];
            }
            solve_cholesky(&l_mat, n, &rhs_col, &mut y, &mut sol_col);
            for i in 0..n {
                x[i * k + rhs_c] = sol_col[i];
            }
        }
        x
    } else {
        vec![0.0; n * k]
    }
}

fn contact_has_friction_override(model: &NewtonModel, body_a: usize, body_b: usize) -> bool {
    let (Ok(a), Ok(b)) = (u32::try_from(body_a), u32::try_from(body_b)) else {
        return false;
    };
    let key = if a <= b { (a, b) } else { (b, a) };
    model
        .pair_overrides
        .iter()
        .any(|&(pair, ov)| pair == key && (ov.friction.is_some() || ov.condim == Some(1)))
}

fn solref_erp_cfm_with_derivs(
    solref: [f64; 2],
    solimp: [f64; 5],
    pen: f64,
    h: f64,
    default_erp: f64,
    default_cfm: f64,
    w_ii: f64,
) -> (f64, f64, f64, f64, f64) {
    let (erp_eff, cfm_eff) = compute_solref_solimp_erp_cfm(
        solref,
        solimp,
        pen,
        h,
        default_erp,
        default_cfm,
        w_ii,
    );
    if !h.is_finite()
        || h <= 0.0
        || !pen.is_finite()
        || !solref.iter().all(|v| v.is_finite())
        || !solimp.iter().all(|v| v.is_finite())
        || (solref[0] == 0.0 && solref[1] == 0.0)
    {
        return (erp_eff, cfm_eff, 0.0, 0.0, 0.0);
    }
    let sri = SolRefImp::from_mujoco(
        solref,
        [
            solimp[0],
            solimp[1],
            solimp[2].max(0.0),
            solimp[3],
            solimp[4].max(1.0),
        ],
    );
    let [k_base, b_base, imp, imp_p] = sri.kbip(pen.max(0.0), 2.0 * h);
    let direct = sri.is_direct_mode();
    let eff_mass = if w_ii.is_finite() && w_ii > 1e-12 {
        1.0 / w_ii
    } else {
        1.0
    };
    let mass_scale = if direct { 1.0 } else { eff_mass };
    let k_phys = mass_scale * imp * imp * k_base;
    let b_phys = mass_scale * imp * b_base;
    if !k_phys.is_finite() || !b_phys.is_finite() || k_phys < 0.0 || b_phys < 0.0 {
        return (erp_eff, cfm_eff, 0.0, 0.0, 0.0);
    }
    let denom = b_phys + h * k_phys;
    if !denom.is_finite() || denom <= 1e-12 {
        return (erp_eff, cfm_eff, 0.0, 0.0, 0.0);
    }
    let erp_raw = h * k_phys / denom;
    let soft_cfm = 1.0 / (h * denom);
    let cfm_cap = 1e4 * w_ii.max(1.0);
    let mut derp_dpen = 0.0_f64;
    let mut dcfm_dpen = 0.0_f64;
    if pen > 0.0 && imp_p != 0.0 {
        let dk_dp = mass_scale * 2.0 * imp * imp_p * k_base;
        let db_dp = mass_scale * imp_p * b_base;
        let ddenom_dp = db_dp + h * dk_dp;
        if erp_raw > 1e-3 && erp_raw < 0.99 {
            derp_dpen = (h * dk_dp * denom - h * k_phys * ddenom_dp) / (denom * denom);
        }
        if soft_cfm.is_finite() && soft_cfm >= 0.0 && soft_cfm < cfm_cap {
            dcfm_dpen = -ddenom_dp / (h * denom * denom);
        }
    }
    let mut dcfm_dwii = 0.0_f64;
    if soft_cfm.is_finite() && soft_cfm >= 0.0 {
        if soft_cfm < cfm_cap {
            if !direct && w_ii.is_finite() && w_ii > 1e-12 {
                dcfm_dwii = soft_cfm / w_ii;
            }
        } else if w_ii.is_finite() && w_ii > 1.0 {
            dcfm_dwii = 1e4;
        }
    }
    (erp_eff, cfm_eff, derp_dpen, dcfm_dpen, dcfm_dwii)
}

fn build_ift_contact_cache(
    model: &NewtonModel,
    contacts: &[ContactPointRs],
    b_start: usize,
    b_end: usize,
    is_static: &[bool],
    poses: &[Se3],
) -> Vec<IftContactCache> {
    let mut cache = Vec::with_capacity(contacts.len());
    for c in contacts {
        if !vec3_is_finite(c.point_world)
            || !vec3_is_finite(c.normal_a_to_b)
            || !c.penetration.is_finite()
            || c.normal_a_to_b.norm_sq() <= 1e-24
        {
            continue;
        }
        let local_a = if c.body_a >= b_start && c.body_a < b_end {
            Some(c.body_a - b_start)
        } else {
            None
        };
        let local_b = if c.body_b >= b_start && c.body_b < b_end {
            Some(c.body_b - b_start)
        } else {
            None
        };
        if local_a.is_some() && local_a == local_b {
            continue;
        }
        let stat_a = c.is_static_a || local_a.map_or(true, |la| is_static[la]);
        let stat_b = c.is_static_b || local_b.map_or(true, |lb| is_static[lb]);
        if stat_a && stat_b {
            continue;
        }

        let (normal, t1, t2) = contact_orthonormal_basis(c.normal_a_to_b, c.tangent_hint);
        let r_a_local = match local_a {
            Some(la) => poses[la].rot.inv_rotate(c.point_world - poses[la].pos),
            None => c.point_world,
        };
        let r_b_local = match local_b {
            Some(lb) => poses[lb].rot.inv_rotate(c.point_world - poses[lb].pos),
            None => c.point_world,
        };
        let mu_fwd = if c.mu_fwd.is_finite() { c.mu_fwd.max(0.0) } else { 0.0 };
        let mu_bwd = if c.mu_bwd.is_finite() {
            c.mu_bwd.max(0.0)
        } else {
            mu_fwd
        };
        let mu_lat = if c.mu_lat.is_finite() { c.mu_lat.max(0.0) } else { 0.0 };
        let mu_torsion = if c.mu_torsion.is_finite() {
            c.mu_torsion.max(0.0)
        } else {
            0.0
        };
        let is_sdf_a = c.collider_a >= model.colliders.len();
        let col_a_opt = model.colliders.get(c.collider_a);
        let col_b_opt = model.colliders.get(c.collider_b);
        let (is_sphere_a, radius_a, local_pos_a, is_plane_a) =
            match col_a_opt.map(|col| (col.shape, col.local_pose.pos)) {
                Some((NpShape::Sphere { radius }, lp)) => (true, radius, lp, false),
                Some((NpShape::Plane { .. }, lp)) => (false, 0.0, lp, true),
                _ => (false, 0.0, Vec3::ZERO, false),
            };
        let (is_sphere_b, radius_b, local_pos_b, is_plane_b) =
            match col_b_opt.map(|col| (col.shape, col.local_pose.pos)) {
                Some((NpShape::Sphere { radius }, lp)) => (true, radius, lp, false),
                Some((NpShape::Plane { .. }, lp)) => (false, 0.0, lp, true),
                _ => (false, 0.0, Vec3::ZERO, false),
            };
        let fric_axis_local = if c.tangent_hint.is_some() {
            let owner_col = if c.fwd_on_b { col_b_opt } else { col_a_opt };
            owner_col.and_then(|col| col.friction_axis_local)
        } else {
            None
        };
        cache.push(IftContactCache {
            local_a,
            local_b,
            r_a_local,
            r_b_local,
            world_pt_init: c.point_world,
            normal,
            t1,
            t2,
            penetration_init: c.penetration,
            mu_fwd,
            mu_bwd,
            mu_lat,
            mu_torsion,
            fwd_on_b: c.fwd_on_b,
            restitution: if c.restitution.is_finite() {
                c.restitution.clamp(0.0, 1.0)
            } else {
                0.0
            },
            solref: c.solref,
            solimp: c.solimp,
            material_a: c.material_a,
            material_b: c.material_b,
            friction_overridden: contact_has_friction_override(model, c.body_a, c.body_b),
            fric_axis_local,
            fric_owner_is_b: c.fwd_on_b,
            is_sphere_a,
            radius_a,
            local_pos_a,
            is_sphere_b,
            radius_b,
            local_pos_b,
            is_plane_a,
            is_plane_b,
            is_sdf_a,
        });
    }
    cache
}

#[allow(clippy::too_many_arguments)]
fn push_ift_joint_rows(
    j: &NewtonJointSpec,
    j_idx: usize,
    b_start: usize,
    b_end: usize,
    is_static: &[bool],
    poses: &[Se3],
    v_free: &[Vec6],
    control: &NewtonControl,
    cfg: &SanitizedKaminoCfg,
    h: f64,
    rows: &mut Vec<IftConstraintRow>,
) -> Result<(), String> {
    if j.body_a < b_start || j.body_a >= b_end {
        return Err(format!(
            "newton_diff: joint[{j_idx}] body_a {} outside world range [{b_start}, {b_end})",
            j.body_a
        ));
    }
    let la = j.body_a - b_start;
    let lb = match j.body_b {
        Some(gb) => {
            if gb < b_start || gb >= b_end {
                return Err(format!(
                    "newton_diff: joint[{j_idx}] body_b {gb} outside world range [{b_start}, {b_end})"
                ));
            }
            if gb == j.body_a {
                return Ok(());
            }
            Some(gb - b_start)
        }
        None => None,
    };
    let stat_a = is_static[la];
    let stat_b = lb.map_or(true, |idx| is_static[idx]);
    if stat_a && stat_b {
        return Ok(());
    }

    let pose_a = poses[la];
    let pose_b = lb.map_or(Se3::IDENTITY, |idx| poses[idx]);
    let r_a = pose_a.rot.rotate(j.local_anchor_a);
    let r_b = pose_b.rot.rotate(j.local_anchor_b);
    let p_a = pose_a.pos + r_a;
    let p_b = pose_b.pos + r_b;

    let vfa = v_free[la];
    let vfb = lb.map_or(Vec6::ZERO, |idx| v_free[idx]);

    let erp_j = if j.erp.is_finite() && j.erp > 0.0 {
        j.erp.min(1.0)
    } else {
        cfg.erp
    };
    let cfm_j = if j.cfm.is_finite() && j.cfm > 0.0 {
        j.cfm
    } else {
        cfg.cfm
    };
    let cfm_eff = cfm_j / h;
    let inv_h = 1.0 / h;
    let row_a = Some(la);
    let row_b = lb;

    let push_lin = |rows: &mut Vec<IftConstraintRow>, dir: Vec3, err: f64, axis_mode: JointLinMode| {
        let j_a = make_vec6(-dir, -(r_a.cross(dir)));
        let j_b = if row_b.is_some() {
            make_vec6(dir, r_b.cross(dir))
        } else {
            Vec6::ZERO
        };
        let bias = (erp_j * inv_h * err).clamp(-MAX_BAUMGARTE_LIN, MAX_BAUMGARTE_LIN);
        let rhs = j_a.dot(vfa) + j_b.dot(vfb) + bias;
        rows.push(IftConstraintRow {
            body_a: row_a,
            body_b: row_b,
            j_a,
            j_b,
            rhs,
            cfm_eff,
            kind: IftRowKind::Bilateral,
            meta: RowMeta::JointLin {
                joint_idx: j_idx,
                dir,
                axis_mode,
                err_raw: err,
                erp_j,
            },
        });
    };

    let push_ang = |rows: &mut Vec<IftConstraintRow>, dir: Vec3, err: f64, axis_mode: JointAngMode| {
        let j_a = make_vec6(Vec3::ZERO, -dir);
        let j_b = if row_b.is_some() {
            make_vec6(Vec3::ZERO, dir)
        } else {
            Vec6::ZERO
        };
        let bias = (erp_j * inv_h * err).clamp(-MAX_BAUMGARTE_ANG, MAX_BAUMGARTE_ANG);
        let rhs = j_a.dot(vfa) + j_b.dot(vfb) + bias;
        rows.push(IftConstraintRow {
            body_a: row_a,
            body_b: row_b,
            j_a,
            j_b,
            rhs,
            cfm_eff,
            kind: IftRowKind::Bilateral,
            meta: RowMeta::JointAng {
                joint_idx: j_idx,
                dir,
                axis_mode,
                err_raw: err,
                erp_j,
            },
        });
    };

    let push_limit_and_motor = |rows: &mut Vec<IftConstraintRow>,
                                j_a: Vec6,
                                j_b: Vec6,
                                coord: f64,
                                max_bias: f64,
                                is_revolute: bool| {
        if let Some(lo) = j.limit_lower {
            if lo.is_finite() && coord < lo {
                let bias = (erp_j * inv_h * (coord - lo)).clamp(-max_bias, 0.0);
                let rhs = j_a.dot(vfa) + j_b.dot(vfb) + bias;
                rows.push(IftConstraintRow {
                    body_a: row_a,
                    body_b: row_b,
                    j_a,
                    j_b,
                    rhs,
                    cfm_eff,
                    kind: IftRowKind::UnilateralPos,
                    meta: RowMeta::JointLimit {
                        joint_idx: j_idx,
                        is_revolute,
                        coord,
                        limit_val: lo,
                        is_lower: true,
                        erp_j,
                        max_bias,
                    },
                });
            }
        }
        if let Some(hi) = j.limit_upper {
            if hi.is_finite() && coord > hi {
                let bias = (erp_j * inv_h * (coord - hi)).clamp(0.0, max_bias);
                let rhs = j_a.dot(vfa) + j_b.dot(vfb) + bias;
                rows.push(IftConstraintRow {
                    body_a: row_a,
                    body_b: row_b,
                    j_a,
                    j_b,
                    rhs,
                    cfm_eff,
                    kind: IftRowKind::UnilateralNeg,
                    meta: RowMeta::JointLimit {
                        joint_idx: j_idx,
                        is_revolute,
                        coord,
                        limit_val: hi,
                        is_lower: false,
                        erp_j,
                        max_bias,
                    },
                });
            }
        }

        let kp = if j.motor_kp.is_finite() { j.motor_kp.max(0.0) } else { 0.0 };
        let kd = if j.motor_kd.is_finite() { j.motor_kd.max(0.0) } else { 0.0 };
        let fmax = if j.motor_max_force.is_finite() {
            j.motor_max_force.max(0.0)
        } else {
            0.0
        };
        if kp > 0.0 || kd > 0.0 || fmax > 0.0 {
            let q_des = control.joint_target_pos.get(j_idx).copied().unwrap_or(0.0);
            let qd_des = control.joint_target_vel.get(j_idx).copied().unwrap_or(0.0);
            let limit = if fmax > 0.0 {
                fmax * h
            } else {
                DEFAULT_UNBOUNDED_MOTOR_FORCE * h
            };
            let (bias, motor_cfm) = if kp > 0.0 || kd > 0.0 {
                let k_eff = kd + h * kp;
                let v_target = (kp * (q_des - coord) + kd * qd_des) / k_eff;
                (-v_target, 1.0 / (h * k_eff))
            } else {
                (-qd_des, cfm_eff)
            };
            let rhs = j_a.dot(vfa) + j_b.dot(vfb) + bias;
            rows.push(IftConstraintRow {
                body_a: row_a,
                body_b: row_b,
                j_a,
                j_b,
                rhs,
                cfm_eff: motor_cfm,
                kind: IftRowKind::Motor { limit },
                meta: RowMeta::JointMotor {
                    joint_idx: j_idx,
                    is_revolute,
                    coord,
                    q_des,
                    qd_des,
                    kp,
                    kd,
                },
            });
        }
    };

    let delta_p = p_b - p_a;
    let q_fa = pose_a.rot.mul(j.local_rot_a.normalized()).normalized();
    let q_fb = pose_b.rot.mul(j.local_rot_b.normalized()).normalized();

    match j.kind {
        NewtonJointKind::Spherical => {
            push_lin(rows, Vec3::EX, delta_p.x(), JointLinMode::FixedAxis);
            push_lin(rows, Vec3::EY, delta_p.y(), JointLinMode::FixedAxis);
            push_lin(rows, Vec3::EZ, delta_p.z(), JointLinMode::FixedAxis);
        }
        NewtonJointKind::Revolute => {
            push_lin(rows, Vec3::EX, delta_p.x(), JointLinMode::FixedAxis);
            push_lin(rows, Vec3::EY, delta_p.y(), JointLinMode::FixedAxis);
            push_lin(rows, Vec3::EZ, delta_p.z(), JointLinMode::FixedAxis);

            let axis_a = pose_a
                .rot
                .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                .normalized_or(Vec3::EZ);
            let axis_b = pose_b
                .rot
                .rotate(j.local_axis_b.normalized_or(Vec3::EZ))
                .normalized_or(Vec3::EZ);
            let (a_w, t1, t2) = orthonormal_basis(axis_a);
            let e_align = Quat::from_two_unit_vectors(a_w, axis_b).log();
            push_ang(rows, t1, t1.dot(e_align), JointAngMode::RevoluteT1);
            push_ang(rows, t2, t2.dot(e_align), JointAngMode::RevoluteT2);

            let q_rel = q_fb.mul(q_fa.conj()).canonical();
            let theta = 2.0 * a_w.dot(q_rel.vec()).atan2(q_rel.w());
            let j_a_h = make_vec6(Vec3::ZERO, -a_w);
            let j_b_h = if row_b.is_some() {
                make_vec6(Vec3::ZERO, a_w)
            } else {
                Vec6::ZERO
            };
            push_limit_and_motor(rows, j_a_h, j_b_h, theta, MAX_BAUMGARTE_ANG, true);
        }
        NewtonJointKind::Prismatic => {
            let axis_a = pose_a
                .rot
                .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                .normalized_or(Vec3::EZ);
            let (a_w, t1, t2) = orthonormal_basis(axis_a);
            push_lin(rows, t1, t1.dot(delta_p), JointLinMode::PrismaticT1);
            push_lin(rows, t2, t2.dot(delta_p), JointLinMode::PrismaticT2);

            let phi_err = q_fb.mul(q_fa.conj()).log();
            push_ang(rows, Vec3::EX, phi_err.x(), JointAngMode::FixedAxis);
            push_ang(rows, Vec3::EY, phi_err.y(), JointAngMode::FixedAxis);
            push_ang(rows, Vec3::EZ, phi_err.z(), JointAngMode::FixedAxis);

            let slide = a_w.dot(delta_p);
            let j_a_s = make_vec6(-a_w, -(r_a.cross(a_w)));
            let j_b_s = if row_b.is_some() {
                make_vec6(a_w, r_b.cross(a_w))
            } else {
                Vec6::ZERO
            };
            push_limit_and_motor(rows, j_a_s, j_b_s, slide, MAX_BAUMGARTE_LIN, false);
        }
        NewtonJointKind::Fixed => {
            push_lin(rows, Vec3::EX, delta_p.x(), JointLinMode::FixedAxis);
            push_lin(rows, Vec3::EY, delta_p.y(), JointLinMode::FixedAxis);
            push_lin(rows, Vec3::EZ, delta_p.z(), JointLinMode::FixedAxis);
            let phi_err = q_fb.mul(q_fa.conj()).log();
            push_ang(rows, Vec3::EX, phi_err.x(), JointAngMode::FixedAxis);
            push_ang(rows, Vec3::EY, phi_err.y(), JointAngMode::FixedAxis);
            push_ang(rows, Vec3::EZ, phi_err.z(), JointAngMode::FixedAxis);
        }
        NewtonJointKind::Distance => {
            let dist = delta_p.norm();
            let dir = if dist > 1e-12 { delta_p / dist } else { Vec3::EX };
            push_lin(rows, dir, dist - j.target_distance, JointLinMode::Distance);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_ift_contact_rows(
    cc: &IftContactCache,
    contact_idx: usize,
    poses: &[Se3],
    v_curr: &[Vec6],
    v_free: &[Vec6],
    inv_mass: &[f64],
    inv_i_world: &[Mat3],
    is_static: &[bool],
    cfg: &SanitizedKaminoCfg,
    h: f64,
    rows: &mut Vec<IftConstraintRow>,
) {
    let p_a_c = match cc.local_a {
        Some(la) => poses[la].transform_point(cc.r_a_local),
        None => cc.world_pt_init,
    };
    let p_b_c = match cc.local_b {
        Some(lb) => poses[lb].transform_point(cc.r_b_local),
        None => cc.world_pt_init,
    };
    let r_a = match cc.local_a {
        Some(la) => p_a_c - poses[la].pos,
        None => Vec3::ZERO,
    };
    let r_b = match cc.local_b {
        Some(lb) => p_b_c - poses[lb].pos,
        None => Vec3::ZERO,
    };

    let sep_delta = cc.normal.dot(p_b_c - p_a_c);
    let pen = cc.penetration_init - sep_delta;

    let vfa = cc.local_a.map_or(Vec6::ZERO, |la| v_free[la]);
    let vfb = cc.local_b.map_or(Vec6::ZERO, |lb| v_free[lb]);
    let vca = cc.local_a.map_or(Vec6::ZERO, |la| v_curr[la]);
    let vcb = cc.local_b.map_or(Vec6::ZERO, |lb| v_curr[lb]);

    let ja_n = if cc.local_a.is_some() {
        make_vec6(-cc.normal, -(r_a.cross(cc.normal)))
    } else {
        Vec6::ZERO
    };
    let jb_n = if cc.local_b.is_some() {
        make_vec6(cc.normal, r_b.cross(cc.normal))
    } else {
        Vec6::ZERO
    };

    let vn_pre = ja_n.dot(vca) + jb_n.dot(vcb);
    let cfm_t = cfg.cfm / h;
    let mut baumgarte_active = false;
    let mut bounce_active = false;
    let mut erp_eff = cfg.erp;
    let mut cfm_n = cfm_t;
    let mut derp_dpen = 0.0_f64;
    let mut dcfm_dpen = 0.0_f64;
    let mut dcfm_dwii = 0.0_f64;
    let bias_n = if pen >= 0.0 {
        if cfg.use_material_solref {
            let mut w_ii = 0.0_f64;
            if let Some(la) = cc.local_a {
                if !is_static[la] {
                    w_ii += ja_n.dot(apply_minv_vec6(inv_mass[la], inv_i_world[la], ja_n));
                }
            }
            if let Some(lb) = cc.local_b {
                if !is_static[lb] {
                    w_ii += jb_n.dot(apply_minv_vec6(inv_mass[lb], inv_i_world[lb], jb_n));
                }
            }
            let (e_eff, c_eff, de_dp, dc_dp, dc_dw) = solref_erp_cfm_with_derivs(
                cc.solref, cc.solimp, pen, h, cfg.erp, cfg.cfm, w_ii,
            );
            erp_eff = e_eff;
            cfm_n = c_eff;
            derp_dpen = de_dp;
            dcfm_dpen = dc_dp;
            dcfm_dwii = dc_dw;
        }
        let raw_bg = erp_eff / h * pen;
        let baumgarte = raw_bg.min(MAX_BAUMGARTE_LIN);
        let bounce = if cc.restitution > 0.0 && vn_pre < -RESTITUTION_VEL_THRESHOLD {
            -cc.restitution * vn_pre
        } else {
            0.0
        };
        if bounce > baumgarte {
            bounce_active = true;
            -bounce
        } else {
            baumgarte_active = raw_bg < MAX_BAUMGARTE_LIN;
            -baumgarte
        }
    } else {
        -pen / h
    };

    let has_torsion = cfg.enable_torsional_friction && cc.mu_torsion > 0.0;
    rows.push(IftConstraintRow {
        body_a: cc.local_a,
        body_b: cc.local_b,
        j_a: ja_n,
        j_b: jb_n,
        rhs: ja_n.dot(vfa) + jb_n.dot(vfb) + bias_n,
        cfm_eff: cfm_n,
        kind: IftRowKind::ContactNormal {
            mu_fwd: cc.mu_fwd,
            mu_bwd: cc.mu_bwd,
            mu_lat: cc.mu_lat,
            mu_torsion: cc.mu_torsion,
            fwd_on_b: cc.fwd_on_b,
            has_torsion,
        },
        meta: RowMeta::ContactNormal {
            contact_idx,
            pen,
            baumgarte_active,
            bounce_active,
            restitution: cc.restitution,
            erp_eff,
            derp_dpen,
            dcfm_dpen,
            dcfm_dwii,
        },
    });

    for (ti, &t) in [cc.t1, cc.t2].iter().enumerate() {
        let ja_t = if cc.local_a.is_some() {
            make_vec6(-t, -(r_a.cross(t)))
        } else {
            Vec6::ZERO
        };
        let jb_t = if cc.local_b.is_some() {
            make_vec6(t, r_b.cross(t))
        } else {
            Vec6::ZERO
        };
        rows.push(IftConstraintRow {
            body_a: cc.local_a,
            body_b: cc.local_b,
            j_a: ja_t,
            j_b: jb_t,
            rhs: ja_t.dot(vfa) + jb_t.dot(vfb),
            cfm_eff: cfm_t,
            kind: IftRowKind::ContactTangent,
            meta: RowMeta::ContactTangent {
                contact_idx,
                is_t2: ti == 1,
            },
        });
    }

    if has_torsion {
        let ja_spin = if cc.local_a.is_some() {
            make_vec6(Vec3::ZERO, -cc.normal)
        } else {
            Vec6::ZERO
        };
        let jb_spin = if cc.local_b.is_some() {
            make_vec6(Vec3::ZERO, cc.normal)
        } else {
            Vec6::ZERO
        };
        rows.push(IftConstraintRow {
            body_a: cc.local_a,
            body_b: cc.local_b,
            j_a: ja_spin,
            j_b: jb_spin,
            rhs: ja_spin.dot(vfa) + jb_spin.dot(vfb),
            cfm_eff: cfm_t,
            kind: IftRowKind::ContactTorsion,
            meta: RowMeta::ContactTorsion { contact_idx },
        });
    }
}

/// Exact derivative of `Quat::from_two_unit_vectors(a_w, axis_b).log()` under tangent
/// perturbations `(d_a_w, d_axis_b)`.
fn align_log_tangent(a_w: Vec3, axis_b: Vec3, d_a_w: Vec3, d_axis_b: Vec3) -> Vec3 {
    let u = a_w.cross(axis_b);
    let du = d_a_w.cross(axis_b) + a_w.cross(d_axis_b);
    let c = a_w.dot(axis_b);
    let s = u.norm();
    if s <= 1e-6 || (1.0 + c) <= 1e-12 {
        return du;
    }
    let dc = d_a_w.dot(axis_b) + a_w.dot(d_axis_b);
    let u_dot_du = u.dot(du);
    let ds = u_dot_du / s;
    let f = 2.0 * s.atan2(1.0 + c) / s;
    let d_atan = ((1.0 + c) * ds - s * dc) / (2.0 * (1.0 + c));
    let df = (2.0 * d_atan - f * ds) / s;
    f * du + df * u
}

/// Exact tangent of joint hinge angle `theta = 2 * atan2(a_w . q_rel.vec(), q_rel.w())`.
fn revolute_angle_tangent(
    q_fa: Quat,
    q_fb: Quat,
    a_w: Vec3,
    d_a_w: Vec3,
    dphi_a: Vec3,
    dphi_b: Vec3,
) -> f64 {
    let q_rel_raw = q_fb.mul(q_fa.conj());
    let sign = if q_rel_raw.w() < 0.0 { -1.0 } else { 1.0 };
    let q_rel = if sign < 0.0 {
        Quat::new(
            -q_rel_raw.0[0],
            -q_rel_raw.0[1],
            -q_rel_raw.0[2],
            -q_rel_raw.0[3],
        )
    } else {
        q_rel_raw
    };
    let dqa = Quat::new(dphi_a.x(), dphi_a.y(), dphi_a.z(), 0.0);
    let dqb = Quat::new(dphi_b.x(), dphi_b.y(), dphi_b.z(), 0.0);
    let dq_raw = dqb.mul(q_rel_raw);
    let dq_sub = q_rel_raw.mul(dqa);
    let dq_rel = Quat::new(
        0.5 * sign * (dq_raw.0[0] - dq_sub.0[0]),
        0.5 * sign * (dq_raw.0[1] - dq_sub.0[1]),
        0.5 * sign * (dq_raw.0[2] - dq_sub.0[2]),
        0.5 * sign * (dq_raw.0[3] - dq_sub.0[3]),
    );
    let v_r = q_rel.vec();
    let w_r = q_rel.w();
    let dv_r = dq_rel.vec();
    let dw_r = dq_rel.w();
    let num = a_w.dot(v_r);
    let d_num = d_a_w.dot(v_r) + a_w.dot(dv_r);
    let denom = (num * num + w_r * w_r).max(1e-30);
    2.0 * (w_r * d_num - num * dw_r) / denom
}

#[inline]
fn geom_mean_mat_deriv(c_mu: f64, mat_val: f64, has_a: bool, has_b: bool) -> f64 {
    if has_a && has_b {
        1.0
    } else if mat_val > 1e-15 {
        0.5 * c_mu / mat_val
    } else {
        0.0
    }
}

#[inline]
fn contact_mu_derivs(
    model: &NewtonModel,
    cc: &IftContactCache,
    param: &NewtonDiffParam,
) -> (f64, f64, f64) {
    if cc.friction_overridden {
        return (0.0, 0.0, 0.0);
    }
    match *param {
        NewtonDiffParam::MaterialMuFwd { material_id } => {
            let has_a = cc.material_a == material_id;
            let has_b = cc.material_b == material_id;
            if !has_a && !has_b {
                return (0.0, 0.0, 0.0);
            }
            let Some(mat) = model.materials.get(material_id) else {
                return (0.0, 0.0, 0.0);
            };
            let d_fwd = geom_mean_mat_deriv(cc.mu_fwd, mat.mu_fwd, has_a, has_b);
            let d_bwd = if mat.mu_bwd.is_none() {
                geom_mean_mat_deriv(cc.mu_bwd, mat.mu_fwd, has_a, has_b)
            } else {
                0.0
            };
            (d_fwd, d_bwd, 0.0)
        }
        NewtonDiffParam::MaterialMuBwd { material_id } => {
            let has_a = cc.material_a == material_id;
            let has_b = cc.material_b == material_id;
            if !has_a && !has_b {
                return (0.0, 0.0, 0.0);
            }
            let Some(mat) = model.materials.get(material_id) else {
                return (0.0, 0.0, 0.0);
            };
            let mat_bwd = mat.mu_bwd.unwrap_or(mat.mu_fwd);
            let d_bwd = geom_mean_mat_deriv(cc.mu_bwd, mat_bwd, has_a, has_b);
            (0.0, d_bwd, 0.0)
        }
        NewtonDiffParam::MaterialMuLat { material_id } => {
            let has_a = cc.material_a == material_id;
            let has_b = cc.material_b == material_id;
            if !has_a && !has_b {
                return (0.0, 0.0, 0.0);
            }
            let Some(mat) = model.materials.get(material_id) else {
                return (0.0, 0.0, 0.0);
            };
            let d_lat = geom_mean_mat_deriv(cc.mu_lat, mat.mu_lat, has_a, has_b);
            (0.0, 0.0, d_lat)
        }
        _ => (0.0, 0.0, 0.0),
    }
}

#[derive(Copy, Clone)]
enum ContactActKind {
    Stick,
    SlideAniso { mu1: f64, mu_lat: f64, use_bwd: bool },
    SlideOnlyT1 { mu1: f64, sign_vt1: f64, use_bwd: bool },
    SlideOnlyT2 { mu_lat: f64, sign_vt2: f64 },
    StickOnlyT1,
    StickOnlyT2,
    Frictionless,
}

#[derive(Copy, Clone)]
enum RowActRole {
    Inactive,
    Equality { act_idx: usize },
    ContactNormal { act_idx: usize, block_kind: ContactActKind, has_torsion: bool },
    ContactTangent1 { act_idx: usize },
    ContactTangent2 { act_idx: usize },
    ContactTorsion { act_idx: usize, sliding: bool, sign_vs: f64, mu_torsion: f64 },
}

/// Exact adjoint of [`orthonormal_basis_tangent`] returning `adj_n_raw`.
#[inline]
fn orthonormal_basis_vjp(n_raw: Vec3, adj_t1: Vec3, adj_t2: Vec3) -> Vec3 {
    let n_sq = n_raw.norm_sq();
    if n_sq <= 1e-24 {
        return Vec3::ZERO;
    }
    let n_norm = n_sq.sqrt();
    let n = n_raw / n_norm;
    let ref_v = if n.x().abs() < 0.9 { Vec3::EX } else { Vec3::EY };
    let c1 = ref_v.cross(n);
    let c1_sq = c1.norm_sq();
    let adj_dn = if c1_sq <= 1e-24 {
        Vec3::EX.cross(adj_t2)
    } else {
        let c1_norm = c1_sq.sqrt();
        let t1 = c1 / c1_norm;
        let mut adj_dn_acc = t1.cross(adj_t2);
        let adj_t1_tot = adj_t1 + adj_t2.cross(n);
        let adj_dc1 = (adj_t1_tot - t1 * t1.dot(adj_t1_tot)) / c1_norm;
        adj_dn_acc += adj_dc1.cross(ref_v);
        adj_dn_acc
    };
    (adj_dn - n * n.dot(adj_dn)) / n_norm
}

/// Exact adjoint of [`align_log_tangent`] returning `(adj_a_w, adj_axis_b)`.
fn align_log_vjp(a_w: Vec3, axis_b: Vec3, adj_e: Vec3) -> (Vec3, Vec3) {
    let u = a_w.cross(axis_b);
    let c = a_w.dot(axis_b);
    let s = u.norm();
    if s <= 1e-6 || (1.0 + c) <= 1e-12 {
        let adj_a_w = axis_b.cross(adj_e);
        let adj_axis_b = adj_e.cross(a_w);
        return (adj_a_w, adj_axis_b);
    }
    let f = 2.0 * s.atan2(1.0 + c) / s;
    let mut adj_du = adj_e * f;
    let adj_df = adj_e.dot(u);
    let adj_d_atan = adj_df * (2.0 / s);
    let adj_ds = adj_df * (-f / s) + adj_d_atan * 0.5;
    let adj_dc = adj_d_atan * (-s / (2.0 * (1.0 + c)));
    adj_du += u * (adj_ds / s);
    let adj_a_w = axis_b.cross(adj_du) + axis_b * adj_dc;
    let adj_axis_b = adj_du.cross(a_w) + a_w * adj_dc;
    (adj_a_w, adj_axis_b)
}

/// Exact adjoint of [`revolute_angle_tangent`] returning `(adj_a_w, adj_dphi_a, adj_dphi_b)`.
fn revolute_angle_vjp(q_fa: Quat, q_fb: Quat, a_w: Vec3, adj_theta: f64) -> (Vec3, Vec3, Vec3) {
    let q_rel_raw = q_fb.mul(q_fa.conj());
    let sign = if q_rel_raw.w() < 0.0 { -1.0 } else { 1.0 };
    let v_r = q_rel_raw.vec() * sign;
    let w_r = q_rel_raw.w() * sign;
    let num = a_w.dot(v_r);
    let denom = (num * num + w_r * w_r).max(1e-30);
    let g = adj_theta * 2.0 / denom;
    let adj_d_num = g * w_r;
    let adj_dw_r = -g * num;
    let adj_a_w = v_r * adj_d_num;
    let av = a_w * adj_d_num;
    let aw = adj_dw_r;
    let rv = q_rel_raw.vec();
    let rw = q_rel_raw.w();
    let c = 0.5 * sign;
    let adj_dphi_b = (av * rw + rv.cross(av) - rv * aw) * c;
    let adj_dphi_a = (av * rw + av.cross(rv) - rv * aw) * (-c);
    (adj_a_w, adj_dphi_a, adj_dphi_b)
}

#[allow(clippy::too_many_arguments)]
fn assemble_active_k_mat(
    roles: &[RowActRole],
    act_to_row: &[usize],
    w_mat: &[f64],
    z: &[f64],
    v_res: &[f64],
    m: usize,
) -> (Vec<f64>, Vec<(f64, f64)>) {
    let n_act = act_to_row.len();
    let mut k_mat = vec![0.0_f64; n_act * n_act];
    let mut aniso_scales = vec![(1.0_f64, 1.0_f64); m];

    for &ri in act_to_row {
        match roles[ri] {
            RowActRole::Equality { act_idx }
            | RowActRole::ContactNormal { act_idx, .. } => {
                for (aj, &rj) in act_to_row.iter().enumerate() {
                    k_mat[act_idx * n_act + aj] = w_mat[ri * m + rj];
                }
                if let RowActRole::ContactNormal {
                    block_kind,
                    has_torsion,
                    ..
                } = roles[ri]
                {
                    let zn = z[ri];
                    let zt1 = z[ri + 1];
                    let zt2 = z[ri + 2];
                    let vt1 = v_res[ri + 1];
                    let vt2 = v_res[ri + 2];

                    match block_kind {
                        ContactActKind::Stick => {
                            for tr in [ri + 1, ri + 2] {
                                let at = match roles[tr] {
                                    RowActRole::ContactTangent1 { act_idx }
                                    | RowActRole::ContactTangent2 { act_idx } => act_idx,
                                    _ => continue,
                                };
                                for (aj, &rj) in act_to_row.iter().enumerate() {
                                    k_mat[at * n_act + aj] = w_mat[tr * m + rj];
                                }
                            }
                        }
                        ContactActKind::StickOnlyT1 => {
                            if let RowActRole::ContactTangent1 { act_idx: at1 } = roles[ri + 1] {
                                for (aj, &rj) in act_to_row.iter().enumerate() {
                                    k_mat[at1 * n_act + aj] = w_mat[(ri + 1) * m + rj];
                                }
                            }
                        }
                        ContactActKind::StickOnlyT2 => {
                            if let RowActRole::ContactTangent2 { act_idx: at2 } = roles[ri + 2] {
                                for (aj, &rj) in act_to_row.iter().enumerate() {
                                    k_mat[at2 * n_act + aj] = w_mat[(ri + 2) * m + rj];
                                }
                            }
                        }
                        ContactActKind::SlideOnlyT1 { mu1, sign_vt1, .. } => {
                            if let RowActRole::ContactTangent1 { act_idx: at1 } = roles[ri + 1] {
                                k_mat[at1 * n_act + at1] = 1.0;
                                k_mat[at1 * n_act + act_idx] = sign_vt1 * mu1;
                            }
                        }
                        ContactActKind::SlideOnlyT2 { mu_lat, sign_vt2 } => {
                            if let RowActRole::ContactTangent2 { act_idx: at2 } = roles[ri + 2] {
                                k_mat[at2 * n_act + at2] = 1.0;
                                k_mat[at2 * n_act + act_idx] = sign_vt2 * mu_lat;
                            }
                        }
                        ContactActKind::SlideAniso { mu1, mu_lat, .. } => {
                            let (at1, at2) = match (roles[ri + 1], roles[ri + 2]) {
                                (
                                    RowActRole::ContactTangent1 { act_idx: a1 },
                                    RowActRole::ContactTangent2 { act_idx: a2 },
                                ) => (a1, a2),
                                _ => continue,
                            };
                            let r1 = mu1 * zn;
                            let r2 = mu_lat * zn;
                            let r1_sq = r1 * r1;
                            let r2_sq = r2 * r2;
                            let mu1_sq = mu1 * mu1;
                            let mu2_sq = mu_lat * mu_lat;

                            let c_n = -1.0 / zn;
                            let c_1 = zt1 / r1_sq;
                            let c_2 = zt2 / r2_sq;
                            let s_e = c_n.abs().max(c_1.abs()).max(c_2.abs()).max(1e-30);
                            k_mat[at1 * n_act + act_idx] = c_n / s_e;
                            k_mat[at1 * n_act + at1] = c_1 / s_e;
                            k_mat[at1 * n_act + at2] = c_2 / s_e;

                            let q1 = zt1 / mu1_sq;
                            let q2 = zt2 / mu2_sq;
                            let mut row_o_max = 0.0_f64;
                            for (aj, &rj) in act_to_row.iter().enumerate() {
                                let mut val = q2 * w_mat[(ri + 1) * m + rj]
                                    - q1 * w_mat[(ri + 2) * m + rj];
                                if aj == at1 {
                                    val -= vt2 / mu1_sq;
                                } else if aj == at2 {
                                    val += vt1 / mu2_sq;
                                }
                                k_mat[at2 * n_act + aj] = val;
                                row_o_max = row_o_max.max(val.abs());
                            }
                            let s_o = row_o_max.max(1e-30);
                            for aj in 0..n_act {
                                k_mat[at2 * n_act + aj] /= s_o;
                            }
                            aniso_scales[ri] = (s_e, s_o);
                        }
                        ContactActKind::Frictionless => {}
                    }
                    if has_torsion && ri + 3 < m {
                        if let RowActRole::ContactTorsion {
                            act_idx: at_s,
                            sliding,
                            sign_vs,
                            mu_torsion,
                        } = roles[ri + 3]
                        {
                            if sliding {
                                k_mat[at_s * n_act + at_s] = 1.0;
                                k_mat[at_s * n_act + act_idx] = sign_vs * mu_torsion;
                            } else {
                                for (aj, &rj) in act_to_row.iter().enumerate() {
                                    k_mat[at_s * n_act + aj] = w_mat[(ri + 3) * m + rj];
                                }
                            }
                        }
                    }
                }
            }
            RowActRole::ContactTangent1 { .. }
            | RowActRole::ContactTangent2 { .. }
            | RowActRole::ContactTorsion { .. }
            | RowActRole::Inactive => {}
        }
    }
    (k_mat, aniso_scales)
}

#[allow(clippy::too_many_arguments)]
fn classify_active_rows(
    rows: &[IftConstraintRow],
    z: &[f64],
    v_res: &[f64],
) -> (Vec<RowActRole>, Vec<usize>, usize, usize) {
    let m = rows.len();
    let mut roles = vec![RowActRole::Inactive; m];
    let mut act_to_row = Vec::with_capacity(m);
    let mut active_contacts_sub = 0usize;
    let mut active_motors_sub = 0usize;
    let mut ri = 0usize;
    while ri < m {
        match rows[ri].kind {
            IftRowKind::Bilateral => {
                let act_idx = act_to_row.len();
                act_to_row.push(ri);
                roles[ri] = RowActRole::Equality { act_idx };
                ri += 1;
            }
            IftRowKind::UnilateralPos => {
                if z[ri] > ACTIVE_IMPULSE_TOL {
                    let act_idx = act_to_row.len();
                    act_to_row.push(ri);
                    roles[ri] = RowActRole::Equality { act_idx };
                }
                ri += 1;
            }
            IftRowKind::UnilateralNeg => {
                if z[ri] < -ACTIVE_IMPULSE_TOL {
                    let act_idx = act_to_row.len();
                    act_to_row.push(ri);
                    roles[ri] = RowActRole::Equality { act_idx };
                }
                ri += 1;
            }
            IftRowKind::Motor { limit } => {
                if z[ri].abs() > ACTIVE_IMPULSE_TOL {
                    active_motors_sub += 1;
                }
                if limit > 0.0 && z[ri].abs() < limit * (1.0 - MOTOR_SAT_REL_TOL) {
                    let act_idx = act_to_row.len();
                    act_to_row.push(ri);
                    roles[ri] = RowActRole::Equality { act_idx };
                }
                ri += 1;
            }
            IftRowKind::ContactNormal {
                mu_fwd,
                mu_bwd,
                mu_lat,
                mu_torsion,
                fwd_on_b,
                has_torsion,
            } if ri + 2 < m && (!has_torsion || ri + 3 < m) => {
                let stride = if has_torsion { 4 } else { 3 };
                let zn = z[ri];
                if zn <= ACTIVE_IMPULSE_TOL {
                    ri += stride;
                    continue;
                }
                active_contacts_sub += 1;
                let zt1 = z[ri + 1];
                let zt2 = z[ri + 2];
                let vt1 = v_res[ri + 1];
                let vt2 = v_res[ri + 2];
                let s_fwd = if fwd_on_b { 1.0 } else { -1.0 };
                let use_bwd = if zt1 != 0.0 {
                    s_fwd * zt1 > 0.0
                } else {
                    s_fwd * vt1 < 0.0
                };
                let mu1 = if use_bwd { mu_bwd } else { mu_fwd };

                let block_kind = if mu1 <= 1e-15 && mu_lat <= 1e-15 {
                    ContactActKind::Frictionless
                } else if mu1 <= 1e-15 {
                    let r2 = mu_lat * zn;
                    if zt2.abs() >= r2 * (1.0 - SLIP_ELLIPSE_REL_TOL) && vt2.abs() > SLIP_VEL_TOL {
                        ContactActKind::SlideOnlyT2 {
                            mu_lat,
                            sign_vt2: vt2.signum(),
                        }
                    } else {
                        ContactActKind::StickOnlyT2
                    }
                } else if mu_lat <= 1e-15 {
                    let r1 = mu1 * zn;
                    if zt1.abs() >= r1 * (1.0 - SLIP_ELLIPSE_REL_TOL) && vt1.abs() > SLIP_VEL_TOL {
                        ContactActKind::SlideOnlyT1 {
                            mu1,
                            sign_vt1: vt1.signum(),
                            use_bwd,
                        }
                    } else {
                        ContactActKind::StickOnlyT1
                    }
                } else {
                    let r1 = mu1 * zn;
                    let r2 = mu_lat * zn;
                    let ell = (zt1 / r1).hypot(zt2 / r2);
                    let vt_norm = vt1.hypot(vt2);
                    let q1 = zt1 / (r1 * r1);
                    let q2 = zt2 / (r2 * r2);
                    let aligned = -(vt1 * q1 + vt2 * q2) > 0.0;
                    if ell >= 1.0 - SLIP_ELLIPSE_REL_TOL && vt_norm > SLIP_VEL_TOL && aligned {
                        ContactActKind::SlideAniso {
                            mu1,
                            mu_lat,
                            use_bwd,
                        }
                    } else {
                        ContactActKind::Stick
                    }
                };

                let act_n = act_to_row.len();
                act_to_row.push(ri);
                roles[ri] = RowActRole::ContactNormal {
                    act_idx: act_n,
                    block_kind,
                    has_torsion,
                };
                match block_kind {
                    ContactActKind::Frictionless => {}
                    ContactActKind::StickOnlyT1 | ContactActKind::SlideOnlyT1 { .. } => {
                        let act_t1 = act_to_row.len();
                        act_to_row.push(ri + 1);
                        roles[ri + 1] = RowActRole::ContactTangent1 { act_idx: act_t1 };
                    }
                    ContactActKind::StickOnlyT2 | ContactActKind::SlideOnlyT2 { .. } => {
                        let act_t2 = act_to_row.len();
                        act_to_row.push(ri + 2);
                        roles[ri + 2] = RowActRole::ContactTangent2 { act_idx: act_t2 };
                    }
                    ContactActKind::Stick | ContactActKind::SlideAniso { .. } => {
                        let act_t1 = act_to_row.len();
                        act_to_row.push(ri + 1);
                        roles[ri + 1] = RowActRole::ContactTangent1 { act_idx: act_t1 };
                        let act_t2 = act_to_row.len();
                        act_to_row.push(ri + 2);
                        roles[ri + 2] = RowActRole::ContactTangent2 { act_idx: act_t2 };
                    }
                }
                if has_torsion {
                    let zs = z[ri + 3];
                    let vs = v_res[ri + 3];
                    let lim_s = mu_torsion * zn;
                    let sliding = zs.abs() >= lim_s * (1.0 - SLIP_ELLIPSE_REL_TOL)
                        && vs.abs() > SLIP_VEL_TOL
                        && vs * zs < 0.0;
                    let act_s = act_to_row.len();
                    act_to_row.push(ri + 3);
                    roles[ri + 3] = RowActRole::ContactTorsion {
                        act_idx: act_s,
                        sliding,
                        sign_vs: if vs != 0.0 { vs.signum() } else { -zs.signum() },
                        mu_torsion,
                    };
                }
                ri += stride;
            }
            _ => {
                ri += 1;
            }
        }
    }
    (roles, act_to_row, active_contacts_sub, active_motors_sub)
}

/// Output of reverse-mode active-set adjoint VJP differentiation through [`KaminoSolverRs`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NewtonKaminoVjpResult {
    pub loss: f64,
    pub d_params: Vec<f64>,
    pub d_joint_target_pos: Vec<Vec<f64>>,
    pub d_body_wrench_ext: Vec<Vec<Vec6>>,
    pub d_init_pos: Vec<Vec3>,
    pub d_init_vel: Vec<Vec6>,
    pub active_contacts_last_step: usize,
    pub active_motors_last_step: usize,
}

struct SubstepTape {
    poses_prev: Vec<Se3>,
    vels_prev: Vec<Vec6>,
    v_free: Vec<Vec6>,
    v_next: Vec<Vec6>,
    inv_i_world: Vec<Mat3>,
    gyro_jinv: Vec<Mat3>,
    gyro_wm: Vec<Vec3>,
    gyro_w1b: Vec<Vec3>,
    tot_wrench: Vec<Vec6>,
    rows: Vec<IftConstraintRow>,
    z: Vec<f64>,
    w_mat: Vec<f64>,
    minv_jt_a: Vec<Vec6>,
    minv_jt_b: Vec<Vec6>,
    w_c: Vec<Vec6>,
    dv_c: Vec<Vec6>,
    v_res: Vec<f64>,
    roles: Vec<RowActRole>,
    act_to_row: Vec<usize>,
}

/// Compute analytical active-set IFT sensitivities of a single [`KaminoSolverRs`] step
/// (propagating exact forward-mode tangents across all `cfg.substeps`) w.r.t. `params`.
///
/// Directly differentiates:
/// - `MaterialMuFwd` / `MaterialMuLat` through the active isotropic or anisotropic
///   elliptic Coulomb cone (accounting for geometric-mean material combination),
/// - `JointMotorKp` / `JointMotorKd` through the active implicit PD motor constraint,
/// - `BodyMass` through `M^{-1}`, Delassus compliance `W = J M^{-1} J^T + diag(cfm_eff)`,
///   and unconstrained external/feedforward forces (`i_body` held fixed).
#[allow(clippy::too_many_arguments)]
pub fn kamino_active_set_ift_grad(
    model: &NewtonModel,
    state_in: &NewtonState,
    control: &NewtonControl,
    contacts: &ContactsBuffer,
    cfg: &KaminoConfig,
    params: &[NewtonDiffParam],
    loss_spec: &NewtonTrajectoryLoss,
    dt: f64,
) -> Result<KaminoIftGradResult, String> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(format!("kamino_active_set_ift_grad requires finite dt > 0, got {dt}"));
    }
    let n_worlds = model.n_worlds();
    if n_worlds == 0 {
        return Err("kamino_active_set_ift_grad requires at least 1 world".to_string());
    }
    if state_in.body_pose.len() != model.bodies.len()
        || state_in.body_vel.len() != model.bodies.len()
    {
        return Err("kamino_active_set_ift_grad: state_in body buffer length mismatch".to_string());
    }
    for param in params {
        let _ = get_newton_param(model, param)?;
    }

    let scfg = sanitize_kamino_cfg(cfg);
    let h = dt / (scfg.substeps as f64);
    let n_params = params.len();

    let mut state_out = state_in.clone();
    let mut total_grads = vec![0.0_f64; n_params];
    let mut total_active_contacts = 0usize;
    let mut total_active_motors = 0usize;

    for world_id in 0..n_worlds {
        let (b_start, b_end) = model.world_body_ranges[world_id];
        let (j_start, j_end) = model.world_joint_ranges.get(world_id).copied().unwrap_or((0, 0));
        let n_local = b_end - b_start;
        let gravity = model.world_gravity.get(world_id).copied().unwrap_or(Vec3::ZERO);

        let mut poses = state_in.body_pose[b_start..b_end].to_vec();
        let mut vels = state_in.body_vel[b_start..b_end].to_vec();

        let mut is_static = Vec::with_capacity(n_local);
        let mut inv_mass = Vec::with_capacity(n_local);
        let mut i_body_vec = Vec::with_capacity(n_local);
        let mut inv_i_body_vec = Vec::with_capacity(n_local);
        let mut lin_damp = Vec::with_capacity(n_local);
        let mut ang_damp = Vec::with_capacity(n_local);
        let mut ext_wrench = Vec::with_capacity(n_local);

        for i in 0..n_local {
            let gb = b_start + i;
            let spec = &model.bodies[gb];
            let stat = spec.is_static || !spec.mass.is_finite() || spec.mass <= 0.0;
            is_static.push(stat);
            if stat {
                inv_mass.push(0.0);
                i_body_vec.push(Vec3::new(1.0, 1.0, 1.0));
                inv_i_body_vec.push(Vec3::ZERO);
            } else {
                let ib = Vec3::new(
                    spec.i_body[0].max(1e-12),
                    spec.i_body[1].max(1e-12),
                    spec.i_body[2].max(1e-12),
                );
                inv_mass.push(1.0 / spec.mass);
                i_body_vec.push(ib);
                inv_i_body_vec.push(Vec3::new(1.0 / ib.x(), 1.0 / ib.y(), 1.0 / ib.z()));
            }
            lin_damp.push((-spec.linear_damping.max(0.0) * h).exp());
            ang_damp.push((-spec.angular_damping.max(0.0) * h).exp());
            let w_state = state_in.body_ext_wrench.get(gb).copied().unwrap_or(Vec6::ZERO);
            let w_ctrl = control.body_wrench_ext.get(gb).copied().unwrap_or(Vec6::ZERO);
            ext_wrench.push(w_state + w_ctrl);

            if !vec3_is_finite(poses[i].pos)
                || !poses[i].rot.0.iter().all(|v| v.is_finite())
                || !vec6_is_finite(vels[i])
            {
                return Err(format!(
                    "kamino_active_set_ift_grad: world[{world_id}] body[{gb}] non-finite state"
                ));
            }
        }

        let contact_cache = build_ift_contact_cache(
            model,
            contacts.for_world(world_id),
            b_start,
            b_end,
            &is_static,
            &poses,
        );
        let n_contacts = contact_cache.len();

        // Precompute direct parameter sensitivities for body inverse mass and contact friction.
        let mut d_inv_mass = vec![0.0_f64; n_local * n_params];
        let mut d_mu_fwd = vec![0.0_f64; n_contacts * n_params];
        let mut d_mu_bwd = vec![0.0_f64; n_contacts * n_params];
        let mut d_mu_lat = vec![0.0_f64; n_contacts * n_params];
        for (p, param) in params.iter().enumerate() {
            match *param {
                NewtonDiffParam::BodyMass { body_id } => {
                    if body_id >= b_start && body_id < b_end {
                        let li = body_id - b_start;
                        if !is_static[li] {
                            let m_b = model.bodies[body_id].mass;
                            d_inv_mass[li * n_params + p] = -1.0 / (m_b * m_b);
                        }
                    }
                }
                NewtonDiffParam::MaterialMuFwd { .. }
                | NewtonDiffParam::MaterialMuBwd { .. }
                | NewtonDiffParam::MaterialMuLat { .. } => {
                    for (ci, cc) in contact_cache.iter().enumerate() {
                        let (df, db, dl) = contact_mu_derivs(model, cc, param);
                        d_mu_fwd[ci * n_params + p] = df;
                        d_mu_bwd[ci * n_params + p] = db;
                        d_mu_lat[ci * n_params + p] = dl;
                    }
                }
                _ => {}
            }
        }

        // Forward-mode tangent state: [local_body * n_params + param].
        let mut d_pos = vec![Vec3::ZERO; n_local * n_params];
        let mut d_phi = vec![Vec3::ZERO; n_local * n_params];
        let mut d_vel_lin = vec![Vec3::ZERO; n_local * n_params];
        let mut d_vel_ang = vec![Vec3::ZERO; n_local * n_params];

        let mut last_active_contacts = 0usize;
        let mut last_active_motors = 0usize;

        for _sub in 0..scfg.substeps {
            let poses_prev = poses.clone();
            let vels_prev = vels.clone();

            // 0. Feedforward joint wrenches.
            let mut ff_wrench = vec![Vec6::ZERO; n_local];
            for j_idx in j_start..j_end {
                let tau_ff = control.joint_torque_ff.get(j_idx).copied().unwrap_or(0.0);
                if !tau_ff.is_finite() || tau_ff == 0.0 {
                    continue;
                }
                let j = &model.joints[j_idx];
                if j.body_a < b_start || j.body_a >= b_end {
                    continue;
                }
                let la = j.body_a - b_start;
                let lb = j
                    .body_b
                    .filter(|&gb| gb >= b_start && gb < b_end && gb != j.body_a)
                    .map(|gb| gb - b_start);
                match j.kind {
                    NewtonJointKind::Revolute => {
                        let axis = poses[la]
                            .rot
                            .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                            .normalized_or(Vec3::EZ);
                        let torque = axis * tau_ff;
                        ff_wrench[la] += make_vec6(Vec3::ZERO, -torque);
                        if let Some(lb_idx) = lb {
                            ff_wrench[lb_idx] += make_vec6(Vec3::ZERO, torque);
                        }
                    }
                    NewtonJointKind::Prismatic => {
                        let axis = poses[la]
                            .rot
                            .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                            .normalized_or(Vec3::EZ);
                        let force = axis * tau_ff;
                        let r_a = poses[la].rot.rotate(j.local_anchor_a);
                        ff_wrench[la] += make_vec6(-force, -(r_a.cross(force)));
                        if let Some(lb_idx) = lb {
                            let r_b = poses[lb_idx].rot.rotate(j.local_anchor_b);
                            ff_wrench[lb_idx] += make_vec6(force, r_b.cross(force));
                        }
                    }
                    _ => {}
                }
            }

            // 1. Free velocity + gyroscopic midpoint Jacobian inverse.
            let mut inv_i_world = vec![Mat3::ZERO; n_local];
            let mut v_free = vec![Vec6::ZERO; n_local];
            let mut gyro_jinv = vec![Mat3::IDENTITY; n_local];
            let mut gyro_wm = vec![Vec3::ZERO; n_local];
            let mut gyro_w1b = vec![Vec3::ZERO; n_local];
            let mut tot_wrench = vec![Vec6::ZERO; n_local];

            for i in 0..n_local {
                if is_static[i] {
                    v_free[i] = vels[i];
                    continue;
                }
                let q = poses[i].rot.normalized();
                inv_i_world[i] = body_inertia_world_inv(q, inv_i_body_vec[i]);
                let (vn, wn) = vec6_lin_ang(vels[i]);
                let wt = ext_wrench[i] + ff_wrench[i];
                tot_wrench[i] = wt;
                let (f_ext, tau_ext) = vec6_lin_ang(wt);

                let vf = (vn + (gravity + f_ext * inv_mass[i]) * h) * lin_damp[i];
                let wf = if scfg.use_gyroscopic {
                    let w0_b = q.inv_rotate(wn);
                    let tau_b = q.inv_rotate(tau_ext);
                    let (w1_b, jac_inv) =
                        solve_gyroscopic_midpoint_with_tangent(i_body_vec[i], w0_b, tau_b, h);
                    gyro_jinv[i] = jac_inv;
                    gyro_wm[i] = (w0_b + w1_b) * 0.5;
                    gyro_w1b[i] = w1_b;
                    q.rotate(w1_b) * ang_damp[i]
                } else {
                    (wn + inv_i_world[i].mul_vec(tau_ext) * h) * ang_damp[i]
                };
                v_free[i] = make_vec6(vf, wf);
            }

            // 2. Assemble constraint Jacobian rows.
            let mut rows = Vec::with_capacity((j_end - j_start) * 6 + n_contacts * 3);
            for j_idx in j_start..j_end {
                push_ift_joint_rows(
                    &model.joints[j_idx],
                    j_idx,
                    b_start,
                    b_end,
                    &is_static,
                    &poses,
                    &v_free,
                    control,
                    &scfg,
                    h,
                    &mut rows,
                )?;
            }
            for (ci, cc) in contact_cache.iter().enumerate() {
                push_ift_contact_rows(
                    cc,
                    ci,
                    &poses,
                    &vels,
                    &v_free,
                    &inv_mass,
                    &inv_i_world,
                    &is_static,
                    &scfg,
                    h,
                    &mut rows,
                );
            }

            let m = rows.len();
            let mut z = vec![0.0_f64; m];
            let mut w_mat = vec![0.0_f64; m * m];
            let mut minv_jt_a = vec![Vec6::ZERO; m];
            let mut minv_jt_b = vec![Vec6::ZERO; m];
            let mut v_next = v_free.clone();

            if m > 0 {
                // 3. Delassus compliance matrix W = J M^{-1} J^T + diag(cfm_eff).
                let mut body_rows = vec![Vec::<(usize, bool)>::new(); n_local];
                for (ri, row) in rows.iter().enumerate() {
                    if let Some(la) = row.body_a {
                        if !is_static[la] {
                            minv_jt_a[ri] = apply_minv_vec6(inv_mass[la], inv_i_world[la], row.j_a);
                            body_rows[la].push((ri, false));
                        }
                    }
                    if let Some(lb) = row.body_b {
                        if !is_static[lb] {
                            minv_jt_b[ri] = apply_minv_vec6(inv_mass[lb], inv_i_world[lb], row.j_b);
                            body_rows[lb].push((ri, true));
                        }
                    }
                }
                for b in 0..n_local {
                    if is_static[b] {
                        continue;
                    }
                    let inc = &body_rows[b];
                    for &(ri, is_b_i) in inc {
                        let minv_ji = if is_b_i { minv_jt_b[ri] } else { minv_jt_a[ri] };
                        for &(rj, is_b_j) in inc {
                            if rj < ri {
                                continue;
                            }
                            let jj = if is_b_j { rows[rj].j_b } else { rows[rj].j_a };
                            w_mat[ri * m + rj] += jj.dot(minv_ji);
                        }
                    }
                }
                for ri in 0..m {
                    w_mat[ri * m + ri] += rows[ri].cfm_eff;
                    for rj in (ri + 1)..m {
                        w_mat[rj * m + ri] = w_mat[ri * m + rj];
                    }
                }

                // 4. Preconditioned Proximal-ADMM solve matching KaminoSolverRs identically.
                let mut diag_d = vec![1.0_f64; m];
                let mut ri = 0usize;
                while ri < m {
                    match rows[ri].kind {
                        IftRowKind::ContactNormal {
                            has_torsion: true, ..
                        } if ri + 3 < m => {
                            let dn = w_mat[ri * m + ri].max(MIN_DIAG_SCALE);
                            let dt_sc = w_mat[(ri + 1) * m + (ri + 1)]
                                .max(w_mat[(ri + 2) * m + (ri + 2)])
                                .max(MIN_DIAG_SCALE);
                            let ds = w_mat[(ri + 3) * m + (ri + 3)].max(MIN_DIAG_SCALE);
                            diag_d[ri] = dn;
                            diag_d[ri + 1] = dt_sc;
                            diag_d[ri + 2] = dt_sc;
                            diag_d[ri + 3] = ds;
                            ri += 4;
                        }
                        IftRowKind::ContactNormal { .. } if ri + 2 < m => {
                            let dn = w_mat[ri * m + ri].max(MIN_DIAG_SCALE);
                            let dt_sc = w_mat[(ri + 1) * m + (ri + 1)]
                                .max(w_mat[(ri + 2) * m + (ri + 2)])
                                .max(MIN_DIAG_SCALE);
                            diag_d[ri] = dn;
                            diag_d[ri + 1] = dt_sc;
                            diag_d[ri + 2] = dt_sc;
                            ri += 3;
                        }
                        _ => {
                            diag_d[ri] = w_mat[ri * m + ri].max(MIN_DIAG_SCALE);
                            ri += 1;
                        }
                    }
                }

                let mut rho = scfg.rho;
                let mut l_mat = vec![0.0_f64; m * m];
                factor_spd_preconditioned(&w_mat, &diag_d, m, rho, &mut l_mat)?;

                let mut lam_hat = vec![0.0_f64; m];
                let mut lam_bar = vec![0.0_f64; m];
                let mut z_next = vec![0.0_f64; m];
                let mut u = vec![0.0_f64; m];
                let mut admm_rhs = vec![0.0_f64; m];
                let mut chol_y = vec![0.0_f64; m];
                let one_m_alpha = 1.0 - scfg.alpha;

                for iter in 0..scfg.max_iters {
                    for i in 0..m {
                        admm_rhs[i] = -rows[i].rhs + rho * diag_d[i] * (z[i] - u[i]);
                    }
                    solve_cholesky(&l_mat, m, &admm_rhs, &mut chol_y, &mut lam_hat);
                    if lam_hat.iter().any(|v| !v.is_finite()) {
                        return Err("newton_diff: non-finite ADMM iterate in Kamino IFT".to_string());
                    }
                    for i in 0..m {
                        lam_bar[i] = scfg.alpha * lam_hat[i] + one_m_alpha * z[i];
                    }

                    let mut i = 0usize;
                    while i < m {
                        let y = lam_bar[i] + u[i];
                        match rows[i].kind {
                            IftRowKind::Bilateral => {
                                z_next[i] = y;
                                i += 1;
                            }
                            IftRowKind::UnilateralPos => {
                                z_next[i] = y.max(0.0);
                                i += 1;
                            }
                            IftRowKind::UnilateralNeg => {
                                z_next[i] = y.min(0.0);
                                i += 1;
                            }
                            IftRowKind::Motor { limit } => {
                                z_next[i] = y.clamp(-limit, limit);
                                i += 1;
                            }
                            IftRowKind::ContactNormal {
                                mu_fwd,
                                mu_bwd,
                                mu_lat,
                                mu_torsion,
                                fwd_on_b,
                                has_torsion,
                            } if i + 2 < m && (!has_torsion || i + 3 < m) => {
                                let zn = y.max(0.0);
                                let yt1 = lam_bar[i + 1] + u[i + 1];
                                let yt2 = lam_bar[i + 2] + u[i + 2];
                                let s_fwd = if fwd_on_b { 1.0 } else { -1.0 };
                                let mu1_proj = if s_fwd * yt1 > 0.0 { mu_bwd } else { mu_fwd };
                                let (zt1, zt2) =
                                    project_elliptic_disk(yt1, yt2, mu1_proj * zn, mu_lat * zn);
                                z_next[i] = zn;
                                z_next[i + 1] = zt1;
                                z_next[i + 2] = zt2;
                                if has_torsion {
                                    let ys = lam_bar[i + 3] + u[i + 3];
                                    let lim_s = mu_torsion * zn;
                                    z_next[i + 3] = ys.clamp(-lim_s, lim_s);
                                    i += 4;
                                } else {
                                    i += 3;
                                }
                            }
                            IftRowKind::ContactNormal { .. }
                            | IftRowKind::ContactTangent
                            | IftRowKind::ContactTorsion => {
                                z_next[i] = y;
                                i += 1;
                            }
                        }
                    }

                    let mut r_p = 0.0_f64;
                    let mut r_d = 0.0_f64;
                    let mut r_p_norm = 0.0_f64;
                    let mut r_d_norm = 0.0_f64;
                    for idx in 0..m {
                        let di = diag_d[idx];
                        let d_sqrt = di.sqrt();
                        u[idx] += lam_bar[idx] - z_next[idx];
                        let dp = (z_next[idx] - lam_hat[idx]).abs();
                        let dz = (z_next[idx] - z[idx]).abs();
                        r_p = r_p.max(dp);
                        r_d = r_d.max(rho * di * dz);
                        r_p_norm = r_p_norm.max(d_sqrt * dp);
                        r_d_norm = r_d_norm.max(rho * d_sqrt * dz);
                        z[idx] = z_next[idx];
                    }
                    if !r_p.is_finite() || !r_d.is_finite() {
                        break;
                    }
                    if r_p <= scfg.tol_primal && r_d <= scfg.tol_dual {
                        break;
                    }
                    if scfg.adaptive_rho
                        && (iter + 1) % ADAPTIVE_RHO_INTERVAL == 0
                        && (iter + 1) < scfg.max_iters
                    {
                        let new_rho = if r_p_norm > ADAPTIVE_RHO_RATIO * r_d_norm
                            && r_p > scfg.tol_primal
                            && rho < RHO_MAX
                        {
                            let ratio = (r_p_norm / r_d_norm.max(1e-30)).sqrt().clamp(2.0, 4.0);
                            (rho * ratio).min(RHO_MAX)
                        } else if r_d_norm > ADAPTIVE_RHO_RATIO * r_p_norm
                            && r_d > scfg.tol_dual
                            && rho > RHO_MIN
                        {
                            let ratio = (r_p_norm / r_d_norm.max(1e-30)).sqrt().clamp(0.25, 0.5);
                            (rho * ratio).max(RHO_MIN)
                        } else {
                            rho
                        };
                        if (new_rho - rho).abs() > 1e-12 * rho {
                            let u_scale = rho / new_rho;
                            for ui in &mut u {
                                *ui *= u_scale;
                            }
                            rho = new_rho;
                            factor_spd_preconditioned(&w_mat, &diag_d, m, rho, &mut l_mat)?;
                        }
                    }
                }

                // 5. Primal velocity recovery.
                for (ri, row) in rows.iter().enumerate() {
                    let zi = z[ri];
                    if zi == 0.0 {
                        continue;
                    }
                    if let Some(la) = row.body_a {
                        if !is_static[la] {
                            v_next[la] += minv_jt_a[ri] * zi;
                        }
                    }
                    if let Some(lb) = row.body_b {
                        if !is_static[lb] {
                            v_next[lb] += minv_jt_b[ri] * zi;
                        }
                    }
                }
            }

            // ----------------------------------------------------------------
            // Analytical Forward-Mode Active-Set IFT Tangent Step
            // ----------------------------------------------------------------
            let mut active_contacts_sub = 0usize;
            let mut active_motors_sub = 0usize;

            if n_params > 0 {
                let mut d_vf_lin = vec![Vec3::ZERO; n_local * n_params];
                let mut d_vf_ang = vec![Vec3::ZERO; n_local * n_params];

                // (a) Tangent of feedforward joint wrenches.
                let mut d_ff_lin = vec![Vec3::ZERO; n_local * n_params];
                let mut d_ff_ang = vec![Vec3::ZERO; n_local * n_params];
                for j_idx in j_start..j_end {
                    let tau_ff = control.joint_torque_ff.get(j_idx).copied().unwrap_or(0.0);
                    if !tau_ff.is_finite() || tau_ff == 0.0 {
                        continue;
                    }
                    let j = &model.joints[j_idx];
                    if j.body_a < b_start || j.body_a >= b_end {
                        continue;
                    }
                    let la = j.body_a - b_start;
                    let lb = j
                        .body_b
                        .filter(|&gb| gb >= b_start && gb < b_end && gb != j.body_a)
                        .map(|gb| gb - b_start);
                    let axis = poses_prev[la]
                        .rot
                        .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                        .normalized_or(Vec3::EZ);
                    let r_a = poses_prev[la].rot.rotate(j.local_anchor_a);
                    let r_b = lb.map_or(Vec3::ZERO, |idx| poses_prev[idx].rot.rotate(j.local_anchor_b));
                    for p in 0..n_params {
                        let dphi_a = d_phi[la * n_params + p];
                        let d_axis = dphi_a.cross(axis);
                        match j.kind {
                            NewtonJointKind::Revolute => {
                                let d_torque = d_axis * tau_ff;
                                d_ff_ang[la * n_params + p] -= d_torque;
                                if let Some(lb_idx) = lb {
                                    d_ff_ang[lb_idx * n_params + p] += d_torque;
                                }
                            }
                            NewtonJointKind::Prismatic => {
                                let force = axis * tau_ff;
                                let d_force = d_axis * tau_ff;
                                let dr_a = dphi_a.cross(r_a);
                                d_ff_lin[la * n_params + p] -= d_force;
                                d_ff_ang[la * n_params + p] -= dr_a.cross(force) + r_a.cross(d_force);
                                if let Some(lb_idx) = lb {
                                    let dphi_b = d_phi[lb_idx * n_params + p];
                                    let dr_b = dphi_b.cross(r_b);
                                    d_ff_lin[lb_idx * n_params + p] += d_force;
                                    d_ff_ang[lb_idx * n_params + p] +=
                                        dr_b.cross(force) + r_b.cross(d_force);
                                }
                            }
                            _ => {}
                        }
                    }
                }

                // (b) Tangent of unconstrained free velocity.
                for i in 0..n_local {
                    if is_static[i] {
                        continue;
                    }
                    let q = poses_prev[i].rot.normalized();
                    let (f_ext, tau_ext) = vec6_lin_ang(tot_wrench[i]);
                    let (_, wn) = vec6_lin_ang(vels_prev[i]);
                    let i_b = i_body_vec[i];
                    let mul_ib = |v: Vec3| Vec3::new(i_b.x() * v.x(), i_b.y() * v.y(), i_b.z() * v.z());
                    let qw1 = q.rotate(gyro_w1b[i]);
                    let inv_iw_tau = inv_i_world[i].mul_vec(tau_ext);

                    for p in 0..n_params {
                        let idx = i * n_params + p;
                        let dphi = d_phi[idx];
                        let dvn = d_vel_lin[idx];
                        let dwn = d_vel_ang[idx];
                        let df_ff = d_ff_lin[idx];
                        let dtau_ff = d_ff_ang[idx];
                        let dim = d_inv_mass[idx];

                        d_vf_lin[idx] =
                            (dvn + (df_ff * inv_mass[i] + f_ext * dim) * h) * lin_damp[i];
                        d_vf_ang[idx] = if scfg.use_gyroscopic {
                            let dw0_b = q.inv_rotate(dwn - dphi.cross(wn));
                            let dtau_b = q.inv_rotate(dtau_ff - dphi.cross(tau_ext));
                            let wm = gyro_wm[i];
                            let lm = mul_ib(wm);
                            let rhs_g = mul_ib(dw0_b) + dtau_b * h
                                - (wm.cross(mul_ib(dw0_b)) + dw0_b.cross(lm)) * (0.5 * h);
                            let dw1_b = gyro_jinv[i].mul_vec(rhs_g);
                            (dphi.cross(qw1) + q.rotate(dw1_b)) * ang_damp[i]
                        } else {
                            let d_inv_i_tau = dphi.cross(inv_iw_tau)
                                + inv_i_world[i].mul_vec(dtau_ff - dphi.cross(tau_ext));
                            (dwn + d_inv_i_tau * h) * ang_damp[i]
                        };
                    }
                }

                // (c) Classify active rows and solve the active-set KKT / Coulomb linear system.
                let mut dz = vec![0.0_f64; m * n_params];
                let mut d_delta_v_free_lin = vec![Vec3::ZERO; n_local * n_params];
                let mut d_delta_v_free_ang = vec![Vec3::ZERO; n_local * n_params];

                if m > 0 {
                    // Constraint impulses accumulated on each body: w_c[i] = sum_r j_i[r] * z[r].
                    let mut w_c = vec![Vec6::ZERO; n_local];
                    let mut dv_c = vec![Vec6::ZERO; n_local];
                    for i in 0..n_local {
                        dv_c[i] = v_next[i] - v_free[i];
                    }
                    for (ri, row) in rows.iter().enumerate() {
                        let zi = z[ri];
                        if zi == 0.0 {
                            continue;
                        }
                        if let Some(la) = row.body_a {
                            w_c[la] += row.j_a * zi;
                        }
                        if let Some(lb) = row.body_b {
                            w_c[lb] += row.j_b * zi;
                        }
                    }

                    // Constraint velocity residual v_res = W z + rhs = J (v_next - v_free) + cfm_eff z + rhs.
                    let mut v_res = vec![0.0_f64; m];
                    for (ri, row) in rows.iter().enumerate() {
                        let mut vr = row.rhs + row.cfm_eff * z[ri];
                        if let Some(la) = row.body_a {
                            vr += row.j_a.dot(dv_c[la]);
                        }
                        if let Some(lb) = row.body_b {
                            vr += row.j_b.dot(dv_c[lb]);
                        }
                        v_res[ri] = vr;
                    }

                    // Build active row mapping.
                    let (roles, act_to_row, ac_sub, am_sub) =
                        classify_active_rows(&rows, &z, &v_res);
                    active_contacts_sub = ac_sub;
                    active_motors_sub = am_sub;

                    // Compute dJ, d_rhs, d_cfm_eff for all rows and all parameters.
                    let mut d_ja = vec![Vec6::ZERO; m * n_params];
                    let mut d_jb = vec![Vec6::ZERO; m * n_params];
                    let mut d_rhs_base = vec![0.0_f64; m * n_params];
                    let mut d_cfm_eff = vec![0.0_f64; m * n_params];

                    for (ri, row) in rows.iter().enumerate() {
                        match row.meta {
                            RowMeta::JointLin {
                                joint_idx,
                                dir,
                                axis_mode,
                                err_raw,
                                erp_j,
                            } => {
                                let j = &model.joints[joint_idx];
                                let la = row.body_a.expect("joint row has body_a");
                                let lb = row.body_b;
                                let r_a = poses_prev[la].rot.rotate(j.local_anchor_a);
                                let r_b = lb.map_or(Vec3::ZERO, |idx| {
                                    poses_prev[idx].rot.rotate(j.local_anchor_b)
                                });
                                let p_a = poses_prev[la].pos + r_a;
                                let p_b = lb.map_or(j.local_anchor_b, |idx| poses_prev[idx].pos + r_b);
                                let delta_p = p_b - p_a;
                                let axis_a = poses_prev[la]
                                    .rot
                                    .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                                    .normalized_or(Vec3::EZ);
                                let vfa = v_free[la];
                                let vfb = lb.map_or(Vec6::ZERO, |idx| v_free[idx]);
                                let raw_bg = erp_j / h * err_raw;
                                let bg_active = raw_bg.abs() < MAX_BAUMGARTE_LIN;

                                for p in 0..n_params {
                                    let dphi_a = d_phi[la * n_params + p];
                                    let dr_a = dphi_a.cross(r_a);
                                    let dp_a = d_pos[la * n_params + p] + dr_a;
                                    let (dr_b, dp_b) = match lb {
                                        Some(lb_idx) => {
                                            let dp = d_phi[lb_idx * n_params + p];
                                            let dr = dp.cross(r_b);
                                            (dr, d_pos[lb_idx * n_params + p] + dr)
                                        }
                                        None => (Vec3::ZERO, Vec3::ZERO),
                                    };
                                    let d_delta_p = dp_b - dp_a;
                                    let (d_dir, d_err) = match axis_mode {
                                        JointLinMode::FixedAxis => {
                                            let component = if (dir.x() - 1.0).abs() < 1e-12 {
                                                d_delta_p.x()
                                            } else if (dir.y() - 1.0).abs() < 1e-12 {
                                                d_delta_p.y()
                                            } else {
                                                d_delta_p.z()
                                            };
                                            (Vec3::ZERO, component)
                                        }
                                        JointLinMode::PrismaticT1 => {
                                            let (_, t1, _, _, dt1, _) =
                                                orthonormal_basis_tangent(axis_a, dphi_a.cross(axis_a));
                                            (dt1, dt1.dot(delta_p) + t1.dot(d_delta_p))
                                        }
                                        JointLinMode::PrismaticT2 => {
                                            let (_, _, t2, _, _, dt2) =
                                                orthonormal_basis_tangent(axis_a, dphi_a.cross(axis_a));
                                            (dt2, dt2.dot(delta_p) + t2.dot(d_delta_p))
                                        }
                                        JointLinMode::Distance => {
                                            let dist = delta_p.norm();
                                            if dist > 1e-12 {
                                                let d_dist = dir.dot(d_delta_p);
                                                let dd = (d_delta_p - dir * d_dist) / dist;
                                                (dd, d_dist)
                                            } else {
                                                (Vec3::ZERO, dir.dot(d_delta_p))
                                            }
                                        }
                                    };
                                    let dja = make_vec6(-d_dir, -(dr_a.cross(dir) + r_a.cross(d_dir)));
                                    let djb = if lb.is_some() {
                                        make_vec6(d_dir, dr_b.cross(dir) + r_b.cross(d_dir))
                                    } else {
                                        Vec6::ZERO
                                    };
                                    let dvfa = make_vec6(
                                        d_vf_lin[la * n_params + p],
                                        d_vf_ang[la * n_params + p],
                                    );
                                    let dvfb = lb.map_or(Vec6::ZERO, |lb_idx| {
                                        make_vec6(
                                            d_vf_lin[lb_idx * n_params + p],
                                            d_vf_ang[lb_idx * n_params + p],
                                        )
                                    });
                                    let d_bias = if bg_active {
                                        erp_j / h * d_err
                                    } else {
                                        0.0
                                    };
                                    let rp = ri * n_params + p;
                                    d_ja[rp] = dja;
                                    d_jb[rp] = djb;
                                    d_rhs_base[rp] = dja.dot(vfa)
                                        + row.j_a.dot(dvfa)
                                        + djb.dot(vfb)
                                        + row.j_b.dot(dvfb)
                                        + d_bias;
                                }
                            }
                            RowMeta::JointAng {
                                joint_idx,
                                dir,
                                axis_mode,
                                err_raw,
                                erp_j,
                            } => {
                                let j = &model.joints[joint_idx];
                                let la = row.body_a.expect("joint row has body_a");
                                let lb = row.body_b;
                                let pose_a = poses_prev[la];
                                let pose_b = lb.map_or(Se3::IDENTITY, |idx| poses_prev[idx]);
                                let q_fa = pose_a.rot.mul(j.local_rot_a.normalized()).normalized();
                                let q_fb = pose_b.rot.mul(j.local_rot_b.normalized()).normalized();
                                let q_rel = q_fb.mul(q_fa.conj()).canonical();
                                let phi_err = q_rel.log();
                                let jli = so3_dexp_inv(phi_err);
                                let axis_a = pose_a
                                    .rot
                                    .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                                    .normalized_or(Vec3::EZ);
                                let axis_b = pose_b
                                    .rot
                                    .rotate(j.local_axis_b.normalized_or(Vec3::EZ))
                                    .normalized_or(Vec3::EZ);
                                let e_align = Quat::from_two_unit_vectors(axis_a, axis_b).log();
                                let vfa = v_free[la];
                                let vfb = lb.map_or(Vec6::ZERO, |idx| v_free[idx]);
                                let raw_bg = erp_j / h * err_raw;
                                let bg_active = raw_bg.abs() < MAX_BAUMGARTE_ANG;

                                for p in 0..n_params {
                                    let dphi_a = d_phi[la * n_params + p];
                                    let dphi_b = lb.map_or(Vec3::ZERO, |idx| d_phi[idx * n_params + p]);
                                    let (d_dir, d_err) = match axis_mode {
                                        JointAngMode::RevoluteT1 => {
                                            let (a_w, t1, _, da_w, dt1, _) =
                                                orthonormal_basis_tangent(axis_a, dphi_a.cross(axis_a));
                                            let de = align_log_tangent(
                                                a_w,
                                                axis_b,
                                                da_w,
                                                dphi_b.cross(axis_b),
                                            );
                                            (dt1, dt1.dot(e_align) + t1.dot(de))
                                        }
                                        JointAngMode::RevoluteT2 => {
                                            let (a_w, _, t2, da_w, _, dt2) =
                                                orthonormal_basis_tangent(axis_a, dphi_a.cross(axis_a));
                                            let de = align_log_tangent(
                                                a_w,
                                                axis_b,
                                                da_w,
                                                dphi_b.cross(axis_b),
                                            );
                                            (dt2, dt2.dot(e_align) + t2.dot(de))
                                        }
                                        JointAngMode::FixedAxis => {
                                            let d_phi_err =
                                                jli.mul_vec(dphi_b - q_rel.rotate(dphi_a));
                                            let component = if (dir.x() - 1.0).abs() < 1e-12 {
                                                d_phi_err.x()
                                            } else if (dir.y() - 1.0).abs() < 1e-12 {
                                                d_phi_err.y()
                                            } else {
                                                d_phi_err.z()
                                            };
                                            (Vec3::ZERO, component)
                                        }
                                    };
                                    let dja = make_vec6(Vec3::ZERO, -d_dir);
                                    let djb = if lb.is_some() {
                                        make_vec6(Vec3::ZERO, d_dir)
                                    } else {
                                        Vec6::ZERO
                                    };
                                    let dvfa = make_vec6(
                                        d_vf_lin[la * n_params + p],
                                        d_vf_ang[la * n_params + p],
                                    );
                                    let dvfb = lb.map_or(Vec6::ZERO, |lb_idx| {
                                        make_vec6(
                                            d_vf_lin[lb_idx * n_params + p],
                                            d_vf_ang[lb_idx * n_params + p],
                                        )
                                    });
                                    let d_bias = if bg_active {
                                        erp_j / h * d_err
                                    } else {
                                        0.0
                                    };
                                    let rp = ri * n_params + p;
                                    d_ja[rp] = dja;
                                    d_jb[rp] = djb;
                                    d_rhs_base[rp] = dja.dot(vfa)
                                        + row.j_a.dot(dvfa)
                                        + djb.dot(vfb)
                                        + row.j_b.dot(dvfb)
                                        + d_bias;
                                }
                            }
                            RowMeta::JointLimit {
                                joint_idx,
                                is_revolute,
                                coord,
                                limit_val,
                                is_lower,
                                erp_j,
                                max_bias,
                            } => {
                                let j = &model.joints[joint_idx];
                                let la = row.body_a.expect("limit row has body_a");
                                let lb = row.body_b;
                                let pose_a = poses_prev[la];
                                let pose_b = lb.map_or(Se3::IDENTITY, |idx| poses_prev[idx]);
                                let a_w = pose_a
                                    .rot
                                    .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                                    .normalized_or(Vec3::EZ);
                                let q_fa = pose_a.rot.mul(j.local_rot_a.normalized()).normalized();
                                let q_fb = pose_b.rot.mul(j.local_rot_b.normalized()).normalized();
                                let r_a = pose_a.rot.rotate(j.local_anchor_a);
                                let r_b = lb.map_or(Vec3::ZERO, |_idx| {
                                    pose_b.rot.rotate(j.local_anchor_b)
                                });
                                let delta_p = (pose_b.pos + r_b) - (pose_a.pos + r_a);
                                let vfa = v_free[la];
                                let vfb = lb.map_or(Vec6::ZERO, |idx| v_free[idx]);
                                let raw_bg = erp_j / h * (coord - limit_val);
                                let bg_active = if is_lower {
                                    raw_bg > -max_bias && raw_bg < 0.0
                                } else {
                                    raw_bg < max_bias && raw_bg > 0.0
                                };

                                for p in 0..n_params {
                                    let dphi_a = d_phi[la * n_params + p];
                                    let dphi_b = lb.map_or(Vec3::ZERO, |idx| d_phi[idx * n_params + p]);
                                    let da_w = dphi_a.cross(a_w);
                                    let (dja, djb, d_coord) = if is_revolute {
                                        let dc = revolute_angle_tangent(
                                            q_fa, q_fb, a_w, da_w, dphi_a, dphi_b,
                                        );
                                        (
                                            make_vec6(Vec3::ZERO, -da_w),
                                            if lb.is_some() {
                                                make_vec6(Vec3::ZERO, da_w)
                                            } else {
                                                Vec6::ZERO
                                            },
                                            dc,
                                        )
                                    } else {
                                        let dr_a = dphi_a.cross(r_a);
                                        let dr_b = dphi_b.cross(r_b);
                                        let d_dp = (lb.map_or(Vec3::ZERO, |idx| {
                                            d_pos[idx * n_params + p]
                                        }) + dr_b)
                                            - (d_pos[la * n_params + p] + dr_a);
                                        let dc = da_w.dot(delta_p) + a_w.dot(d_dp);
                                        (
                                            make_vec6(-da_w, -(dr_a.cross(a_w) + r_a.cross(da_w))),
                                            if lb.is_some() {
                                                make_vec6(da_w, dr_b.cross(a_w) + r_b.cross(da_w))
                                            } else {
                                                Vec6::ZERO
                                            },
                                            dc,
                                        )
                                    };
                                    let dvfa = make_vec6(
                                        d_vf_lin[la * n_params + p],
                                        d_vf_ang[la * n_params + p],
                                    );
                                    let dvfb = lb.map_or(Vec6::ZERO, |lb_idx| {
                                        make_vec6(
                                            d_vf_lin[lb_idx * n_params + p],
                                            d_vf_ang[lb_idx * n_params + p],
                                        )
                                    });
                                    let d_bias = if bg_active {
                                        erp_j / h * d_coord
                                    } else {
                                        0.0
                                    };
                                    let rp = ri * n_params + p;
                                    d_ja[rp] = dja;
                                    d_jb[rp] = djb;
                                    d_rhs_base[rp] = dja.dot(vfa)
                                        + row.j_a.dot(dvfa)
                                        + djb.dot(vfb)
                                        + row.j_b.dot(dvfb)
                                        + d_bias;
                                }
                            }
                            RowMeta::JointMotor {
                                joint_idx,
                                is_revolute,
                                coord,
                                q_des,
                                qd_des,
                                kp,
                                kd,
                            } => {
                                let j = &model.joints[joint_idx];
                                let la = row.body_a.expect("motor row has body_a");
                                let lb = row.body_b;
                                let pose_a = poses_prev[la];
                                let pose_b = lb.map_or(Se3::IDENTITY, |idx| poses_prev[idx]);
                                let a_w = pose_a
                                    .rot
                                    .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                                    .normalized_or(Vec3::EZ);
                                let q_fa = pose_a.rot.mul(j.local_rot_a.normalized()).normalized();
                                let q_fb = pose_b.rot.mul(j.local_rot_b.normalized()).normalized();
                                let r_a = pose_a.rot.rotate(j.local_anchor_a);
                                let r_b = lb.map_or(Vec3::ZERO, |_idx| {
                                    pose_b.rot.rotate(j.local_anchor_b)
                                });
                                let delta_p = (pose_b.pos + r_b) - (pose_a.pos + r_a);
                                let vfa = v_free[la];
                                let vfb = lb.map_or(Vec6::ZERO, |idx| v_free[idx]);
                                let has_pd = kp > 0.0 || kd > 0.0;
                                let k_eff = kd + h * kp;

                                for (p, param) in params.iter().enumerate() {
                                    let dphi_a = d_phi[la * n_params + p];
                                    let dphi_b = lb.map_or(Vec3::ZERO, |idx| d_phi[idx * n_params + p]);
                                    let da_w = dphi_a.cross(a_w);
                                    let (dja, djb, d_coord) = if is_revolute {
                                        let dc = revolute_angle_tangent(
                                            q_fa, q_fb, a_w, da_w, dphi_a, dphi_b,
                                        );
                                        (
                                            make_vec6(Vec3::ZERO, -da_w),
                                            if lb.is_some() {
                                                make_vec6(Vec3::ZERO, da_w)
                                            } else {
                                                Vec6::ZERO
                                            },
                                            dc,
                                        )
                                    } else {
                                        let dr_a = dphi_a.cross(r_a);
                                        let dr_b = dphi_b.cross(r_b);
                                        let d_dp = (lb.map_or(Vec3::ZERO, |idx| {
                                            d_pos[idx * n_params + p]
                                        }) + dr_b)
                                            - (d_pos[la * n_params + p] + dr_a);
                                        let dc = da_w.dot(delta_p) + a_w.dot(d_dp);
                                        (
                                            make_vec6(-da_w, -(dr_a.cross(a_w) + r_a.cross(da_w))),
                                            if lb.is_some() {
                                                make_vec6(da_w, dr_b.cross(a_w) + r_b.cross(da_w))
                                            } else {
                                                Vec6::ZERO
                                            },
                                            dc,
                                        )
                                    };
                                    let dvfa = make_vec6(
                                        d_vf_lin[la * n_params + p],
                                        d_vf_ang[la * n_params + p],
                                    );
                                    let dvfb = lb.map_or(Vec6::ZERO, |lb_idx| {
                                        make_vec6(
                                            d_vf_lin[lb_idx * n_params + p],
                                            d_vf_ang[lb_idx * n_params + p],
                                        )
                                    });
                                    let mut d_bias = 0.0_f64;
                                    let mut d_cfm = 0.0_f64;
                                    if has_pd && k_eff > 0.0 {
                                        let ke2 = k_eff * k_eff;
                                        let err_term = (q_des - coord) - h * qd_des;
                                        d_bias += (kp / k_eff) * d_coord;
                                        match *param {
                                            NewtonDiffParam::JointMotorKp { joint_id }
                                                if joint_id == joint_idx =>
                                            {
                                                d_bias -= kd * err_term / ke2;
                                                d_cfm -= 1.0 / ke2;
                                            }
                                            NewtonDiffParam::JointMotorKd { joint_id }
                                                if joint_id == joint_idx =>
                                            {
                                                d_bias += kp * err_term / ke2;
                                                d_cfm -= 1.0 / (h * ke2);
                                            }
                                            _ => {}
                                        }
                                    }
                                    let rp = ri * n_params + p;
                                    d_ja[rp] = dja;
                                    d_jb[rp] = djb;
                                    d_cfm_eff[rp] = d_cfm;
                                    d_rhs_base[rp] = dja.dot(vfa)
                                        + row.j_a.dot(dvfa)
                                        + djb.dot(vfb)
                                        + row.j_b.dot(dvfb)
                                        + d_bias;
                                }
                            }
                            RowMeta::ContactNormal {
                                contact_idx,
                                pen,
                                baumgarte_active,
                                bounce_active,
                                restitution,
                                erp_eff,
                                derp_dpen,
                                dcfm_dpen,
                                dcfm_dwii,
                            } => {
                                let cc = &contact_cache[contact_idx];
                                let r_a = cc.local_a.map_or(Vec3::ZERO, |la| {
                                    poses_prev[la].rot.rotate(cc.r_a_local)
                                });
                                let r_b = cc.local_b.map_or(Vec3::ZERO, |lb| {
                                    poses_prev[lb].rot.rotate(cc.r_b_local)
                                });
                                let vfa = cc.local_a.map_or(Vec6::ZERO, |la| v_free[la]);
                                let vfb = cc.local_b.map_or(Vec6::ZERO, |lb| v_free[lb]);
                                let vca = cc.local_a.map_or(Vec6::ZERO, |la| vels_prev[la]);
                                let vcb = cc.local_b.map_or(Vec6::ZERO, |lb| vels_prev[lb]);

                                for p in 0..n_params {
                                    let (dr_a, dp_a_c, dvca, dvfa, dphi_a_v, dim_a) = match cc.local_a {
                                        Some(la) => {
                                            let idx = la * n_params + p;
                                            let dr = d_phi[idx].cross(r_a);
                                            (
                                                dr,
                                                d_pos[idx] + dr,
                                                make_vec6(d_vel_lin[idx], d_vel_ang[idx]),
                                                make_vec6(d_vf_lin[idx], d_vf_ang[idx]),
                                                d_phi[idx],
                                                d_inv_mass[idx],
                                            )
                                        }
                                        None => (
                                            Vec3::ZERO,
                                            Vec3::ZERO,
                                            Vec6::ZERO,
                                            Vec6::ZERO,
                                            Vec3::ZERO,
                                            0.0,
                                        ),
                                    };
                                    let (dr_b, dp_b_c, dvcb, dvfb, dphi_b_v, dim_b) = match cc.local_b {
                                        Some(lb) => {
                                            let idx = lb * n_params + p;
                                            let dr = d_phi[idx].cross(r_b);
                                            (
                                                dr,
                                                d_pos[idx] + dr,
                                                make_vec6(d_vel_lin[idx], d_vel_ang[idx]),
                                                make_vec6(d_vf_lin[idx], d_vf_ang[idx]),
                                                d_phi[idx],
                                                d_inv_mass[idx],
                                            )
                                        }
                                        None => (
                                            Vec3::ZERO,
                                            Vec3::ZERO,
                                            Vec6::ZERO,
                                            Vec6::ZERO,
                                            Vec3::ZERO,
                                            0.0,
                                        ),
                                    };
                                    let dja = if cc.local_a.is_some() {
                                        make_vec6(Vec3::ZERO, -(dr_a.cross(cc.normal)))
                                    } else {
                                        Vec6::ZERO
                                    };
                                    let djb = if cc.local_b.is_some() {
                                        make_vec6(Vec3::ZERO, dr_b.cross(cc.normal))
                                    } else {
                                        Vec6::ZERO
                                    };
                                    let d_pen = -cc.normal.dot(dp_b_c - dp_a_c);
                                    let mut d_cfm = 0.0_f64;
                                    let d_bias = if pen >= 0.0 {
                                        if dcfm_dpen != 0.0 {
                                            d_cfm += dcfm_dpen * d_pen;
                                        }
                                        if dcfm_dwii != 0.0 {
                                            let mut dw_ii = 0.0_f64;
                                            if let Some(la) = cc.local_a {
                                                if !is_static[la] {
                                                    let (jl, ja) = vec6_lin_ang(row.j_a);
                                                    let minv_ja = apply_minv_vec6(
                                                        inv_mass[la],
                                                        inv_i_world[la],
                                                        row.j_a,
                                                    );
                                                    let ma = minv_ja.ang();
                                                    dw_ii += dim_a * jl.norm_sq()
                                                        + 2.0 * minv_ja.dot(dja)
                                                        + 2.0 * dphi_a_v.dot(ma.cross(ja));
                                                }
                                            }
                                            if let Some(lb) = cc.local_b {
                                                if !is_static[lb] {
                                                    let (jl, ja) = vec6_lin_ang(row.j_b);
                                                    let minv_jb = apply_minv_vec6(
                                                        inv_mass[lb],
                                                        inv_i_world[lb],
                                                        row.j_b,
                                                    );
                                                    let ma = minv_jb.ang();
                                                    dw_ii += dim_b * jl.norm_sq()
                                                        + 2.0 * minv_jb.dot(djb)
                                                        + 2.0 * dphi_b_v.dot(ma.cross(ja));
                                                }
                                            }
                                            d_cfm += dcfm_dwii * dw_ii;
                                        }
                                        if bounce_active {
                                            let d_vn_pre = dja.dot(vca)
                                                + row.j_a.dot(dvca)
                                                + djb.dot(vcb)
                                                + row.j_b.dot(dvcb);
                                            restitution * d_vn_pre
                                        } else if baumgarte_active {
                                            -((erp_eff + pen * derp_dpen) / h * d_pen)
                                        } else {
                                            0.0
                                        }
                                    } else {
                                        -d_pen / h
                                    };
                                    let rp = ri * n_params + p;
                                    d_ja[rp] = dja;
                                    d_jb[rp] = djb;
                                    d_cfm_eff[rp] = d_cfm;
                                    d_rhs_base[rp] = dja.dot(vfa)
                                        + row.j_a.dot(dvfa)
                                        + djb.dot(vfb)
                                        + row.j_b.dot(dvfb)
                                        + d_bias;
                                }
                            }
                            RowMeta::ContactTorsion { contact_idx } => {
                                let cc = &contact_cache[contact_idx];
                                for p in 0..n_params {
                                    let mut drhs = 0.0_f64;
                                    if let Some(la) = cc.local_a {
                                        let idx = la * n_params + p;
                                        drhs += row.j_a.dot(make_vec6(d_vf_lin[idx], d_vf_ang[idx]));
                                    }
                                    if let Some(lb) = cc.local_b {
                                        let idx = lb * n_params + p;
                                        drhs += row.j_b.dot(make_vec6(d_vf_lin[idx], d_vf_ang[idx]));
                                    }
                                    d_rhs_base[ri * n_params + p] = drhs;
                                }
                            }
                            RowMeta::ContactTangent { contact_idx, is_t2 } => {
                                let cc = &contact_cache[contact_idx];
                                let t_vec = if is_t2 { cc.t2 } else { cc.t1 };
                                let r_a = cc.local_a.map_or(Vec3::ZERO, |la| {
                                    poses_prev[la].rot.rotate(cc.r_a_local)
                                });
                                let r_b = cc.local_b.map_or(Vec3::ZERO, |lb| {
                                    poses_prev[lb].rot.rotate(cc.r_b_local)
                                });
                                let vfa = cc.local_a.map_or(Vec6::ZERO, |la| v_free[la]);
                                let vfb = cc.local_b.map_or(Vec6::ZERO, |lb| v_free[lb]);

                                for p in 0..n_params {
                                    let (dr_a, dvfa) = match cc.local_a {
                                        Some(la) => {
                                            let idx = la * n_params + p;
                                            (
                                                d_phi[idx].cross(r_a),
                                                make_vec6(d_vf_lin[idx], d_vf_ang[idx]),
                                            )
                                        }
                                        None => (Vec3::ZERO, Vec6::ZERO),
                                    };
                                    let (dr_b, dvfb) = match cc.local_b {
                                        Some(lb) => {
                                            let idx = lb * n_params + p;
                                            (
                                                d_phi[idx].cross(r_b),
                                                make_vec6(d_vf_lin[idx], d_vf_ang[idx]),
                                            )
                                        }
                                        None => (Vec3::ZERO, Vec6::ZERO),
                                    };
                                    let dja = if cc.local_a.is_some() {
                                        make_vec6(Vec3::ZERO, -(dr_a.cross(t_vec)))
                                    } else {
                                        Vec6::ZERO
                                    };
                                    let djb = if cc.local_b.is_some() {
                                        make_vec6(Vec3::ZERO, dr_b.cross(t_vec))
                                    } else {
                                        Vec6::ZERO
                                    };
                                    let rp = ri * n_params + p;
                                    d_ja[rp] = dja;
                                    d_jb[rp] = djb;
                                    d_rhs_base[rp] = dja.dot(vfa)
                                        + row.j_a.dot(dvfa)
                                        + djb.dot(vfb)
                                        + row.j_b.dot(dvfb);
                                }
                            }
                        }
                    }

                    // Compute d_delta_v_free[i, p] = d(M_i^{-1}) w_c[i] + M_i^{-1} (dJ^T z)_i
                    // and effective RHS shift d_rhs_eff[r, p] = d_rhs_base[r, p] + (dW z)[r, p].
                    for i in 0..n_local {
                        if is_static[i] {
                            continue;
                        }
                        let (wc_lin, wc_ang) = vec6_lin_ang(w_c[i]);
                        let minv_wc_ang = inv_i_world[i].mul_vec(wc_ang);
                        for p in 0..n_params {
                            let idx = i * n_params + p;
                            let dphi = d_phi[idx];
                            let d_lin = wc_lin * d_inv_mass[idx];
                            let d_ang =
                                dphi.cross(minv_wc_ang) - inv_i_world[i].mul_vec(dphi.cross(wc_ang));
                            d_delta_v_free_lin[idx] = d_lin;
                            d_delta_v_free_ang[idx] = d_ang;
                        }
                    }
                    for (ri, row) in rows.iter().enumerate() {
                        let zi = z[ri];
                        if zi == 0.0 {
                            continue;
                        }
                        if let Some(la) = row.body_a {
                            if !is_static[la] {
                                for p in 0..n_params {
                                    let idx = la * n_params + p;
                                    let d_wt =
                                        apply_minv_vec6(inv_mass[la], inv_i_world[la], d_ja[ri * n_params + p] * zi);
                                    let (dl, da) = vec6_lin_ang(d_wt);
                                    d_delta_v_free_lin[idx] += dl;
                                    d_delta_v_free_ang[idx] += da;
                                }
                            }
                        }
                        if let Some(lb) = row.body_b {
                            if !is_static[lb] {
                                for p in 0..n_params {
                                    let idx = lb * n_params + p;
                                    let d_wt =
                                        apply_minv_vec6(inv_mass[lb], inv_i_world[lb], d_jb[ri * n_params + p] * zi);
                                    let (dl, da) = vec6_lin_ang(d_wt);
                                    d_delta_v_free_lin[idx] += dl;
                                    d_delta_v_free_ang[idx] += da;
                                }
                            }
                        }
                    }

                    let mut d_rhs_eff = d_rhs_base;
                    for (ri, row) in rows.iter().enumerate() {
                        for p in 0..n_params {
                            let rp = ri * n_params + p;
                            let mut shift = d_cfm_eff[rp] * z[ri];
                            if let Some(la) = row.body_a {
                                let idx = la * n_params + p;
                                let ddv = make_vec6(d_delta_v_free_lin[idx], d_delta_v_free_ang[idx]);
                                shift += d_ja[rp].dot(dv_c[la]) + row.j_a.dot(ddv);
                            }
                            if let Some(lb) = row.body_b {
                                let idx = lb * n_params + p;
                                let ddv = make_vec6(d_delta_v_free_lin[idx], d_delta_v_free_ang[idx]);
                                shift += d_jb[rp].dot(dv_c[lb]) + row.j_b.dot(ddv);
                            }
                            d_rhs_eff[rp] += shift;
                        }
                    }

                    // Assemble active-set linear system K dz_act = rhs_ift.
                    let n_act = act_to_row.len();
                    if n_act > 0 {
                        let (k_mat, aniso_scales) = assemble_active_k_mat(
                            &roles,
                            &act_to_row,
                            &w_mat,
                            &z,
                            &v_res,
                            m,
                        );
                        let mut b_mat = vec![0.0_f64; n_act * n_params];

                        for &ri in &act_to_row {
                            match roles[ri] {
                                RowActRole::Equality { act_idx }
                                | RowActRole::ContactNormal { act_idx, .. } => {
                                    for p in 0..n_params {
                                        b_mat[act_idx * n_params + p] =
                                            -d_rhs_eff[ri * n_params + p];
                                    }
                                    if let RowActRole::ContactNormal {
                                        block_kind,
                                        has_torsion,
                                        ..
                                    } = roles[ri]
                                    {
                                        let contact_idx = match rows[ri].meta {
                                            RowMeta::ContactNormal { contact_idx, .. } => {
                                                contact_idx
                                            }
                                            _ => continue,
                                        };
                                        let zn = z[ri];
                                        let zt1 = z[ri + 1];
                                        let zt2 = z[ri + 2];
                                        let vt1 = v_res[ri + 1];
                                        let vt2 = v_res[ri + 2];

                                        match block_kind {
                                            ContactActKind::Stick => {
                                                for tr in [ri + 1, ri + 2] {
                                                    let at = match roles[tr] {
                                                        RowActRole::ContactTangent1 { act_idx }
                                                        | RowActRole::ContactTangent2 { act_idx } => {
                                                            act_idx
                                                        }
                                                        _ => continue,
                                                    };
                                                    for p in 0..n_params {
                                                        b_mat[at * n_params + p] =
                                                            -d_rhs_eff[tr * n_params + p];
                                                    }
                                                }
                                            }
                                            ContactActKind::StickOnlyT1 => {
                                                if let RowActRole::ContactTangent1 { act_idx: at1 } =
                                                    roles[ri + 1]
                                                {
                                                    for p in 0..n_params {
                                                        b_mat[at1 * n_params + p] =
                                                            -d_rhs_eff[(ri + 1) * n_params + p];
                                                    }
                                                }
                                            }
                                            ContactActKind::StickOnlyT2 => {
                                                if let RowActRole::ContactTangent2 { act_idx: at2 } =
                                                    roles[ri + 2]
                                                {
                                                    for p in 0..n_params {
                                                        b_mat[at2 * n_params + p] =
                                                            -d_rhs_eff[(ri + 2) * n_params + p];
                                                    }
                                                }
                                            }
                                            ContactActKind::SlideOnlyT1 {
                                                sign_vt1, use_bwd, ..
                                            } => {
                                                if let RowActRole::ContactTangent1 { act_idx: at1 } =
                                                    roles[ri + 1]
                                                {
                                                    for p in 0..n_params {
                                                        let dmu = if use_bwd {
                                                            d_mu_bwd[contact_idx * n_params + p]
                                                        } else {
                                                            d_mu_fwd[contact_idx * n_params + p]
                                                        };
                                                        b_mat[at1 * n_params + p] =
                                                            -sign_vt1 * zn * dmu;
                                                    }
                                                }
                                            }
                                            ContactActKind::SlideOnlyT2 { sign_vt2, .. } => {
                                                if let RowActRole::ContactTangent2 { act_idx: at2 } =
                                                    roles[ri + 2]
                                                {
                                                    for p in 0..n_params {
                                                        let dmu =
                                                            d_mu_lat[contact_idx * n_params + p];
                                                        b_mat[at2 * n_params + p] =
                                                            -sign_vt2 * zn * dmu;
                                                    }
                                                }
                                            }
                                            ContactActKind::SlideAniso {
                                                mu1,
                                                mu_lat,
                                                use_bwd,
                                            } => {
                                                let (at1, at2) = match (roles[ri + 1], roles[ri + 2])
                                                {
                                                    (
                                                        RowActRole::ContactTangent1 { act_idx: a1 },
                                                        RowActRole::ContactTangent2 { act_idx: a2 },
                                                    ) => (a1, a2),
                                                    _ => continue,
                                                };
                                                let (s_e, s_o) = aniso_scales[ri];
                                                let r1 = mu1 * zn;
                                                let r2 = mu_lat * zn;
                                                let r1_sq = r1 * r1;
                                                let r2_sq = r2 * r2;
                                                let mu1_sq = mu1 * mu1;
                                                let mu2_sq = mu_lat * mu_lat;
                                                let mu1_cu = mu1_sq * mu1;
                                                let mu2_cu = mu2_sq * mu_lat;
                                                let q1 = zt1 / mu1_sq;
                                                let q2 = zt2 / mu2_sq;

                                                for p in 0..n_params {
                                                    let dmu1 = if use_bwd {
                                                        d_mu_bwd[contact_idx * n_params + p]
                                                    } else {
                                                        d_mu_fwd[contact_idx * n_params + p]
                                                    };
                                                    let dmu2 = d_mu_lat[contact_idx * n_params + p];
                                                    let rhs_e = (zt1 * zt1) / (r1_sq * mu1) * dmu1
                                                        + (zt2 * zt2) / (r2_sq * mu_lat) * dmu2;
                                                    b_mat[at1 * n_params + p] = rhs_e / s_e;

                                                    let dvt1 = d_rhs_eff[(ri + 1) * n_params + p];
                                                    let dvt2 = d_rhs_eff[(ri + 2) * n_params + p];
                                                    let lhs_theta = q2 * dvt1 - q1 * dvt2
                                                        + (2.0 * vt2 * zt1 / mu1_cu) * dmu1
                                                        - (2.0 * vt1 * zt2 / mu2_cu) * dmu2;
                                                    b_mat[at2 * n_params + p] = -lhs_theta / s_o;
                                                }
                                            }
                                            ContactActKind::Frictionless => {}
                                        }
                                        if has_torsion && ri + 3 < m {
                                            if let RowActRole::ContactTorsion {
                                                act_idx: at_s,
                                                sliding: false,
                                                ..
                                            } = roles[ri + 3]
                                            {
                                                for p in 0..n_params {
                                                    b_mat[at_s * n_params + p] =
                                                        -d_rhs_eff[(ri + 3) * n_params + p];
                                                }
                                            }
                                        }
                                    }
                                }
                                RowActRole::ContactTangent1 { .. }
                                | RowActRole::ContactTangent2 { .. }
                                | RowActRole::ContactTorsion { .. }
                                | RowActRole::Inactive => {}
                            }
                        }

                        let dz_act = solve_dense_linear_multi_rhs(&k_mat, &b_mat, n_act, n_params);
                        for (ai, &ri) in act_to_row.iter().enumerate() {
                            for p in 0..n_params {
                                dz[ri * n_params + p] = dz_act[ai * n_params + p];
                            }
                        }
                    }
                }

                // (d) Propagate velocity and SE(3) Lie-group pose tangents.
                let mut d_vn_lin = d_vf_lin;
                let mut d_vn_ang = d_vf_ang;
                for i in 0..n_local {
                    if is_static[i] {
                        continue;
                    }
                    for p in 0..n_params {
                        let idx = i * n_params + p;
                        d_vn_lin[idx] += d_delta_v_free_lin[idx];
                        d_vn_ang[idx] += d_delta_v_free_ang[idx];
                    }
                }
                for (ri, row) in rows.iter().enumerate() {
                    if let Some(la) = row.body_a {
                        if !is_static[la] {
                            let (ml, ma) = vec6_lin_ang(minv_jt_a[ri]);
                            for p in 0..n_params {
                                let dzi = dz[ri * n_params + p];
                                let idx = la * n_params + p;
                                d_vn_lin[idx] += ml * dzi;
                                d_vn_ang[idx] += ma * dzi;
                            }
                        }
                    }
                    if let Some(lb) = row.body_b {
                        if !is_static[lb] {
                            let (ml, ma) = vec6_lin_ang(minv_jt_b[ri]);
                            for p in 0..n_params {
                                let dzi = dz[ri * n_params + p];
                                let idx = lb * n_params + p;
                                d_vn_lin[idx] += ml * dzi;
                                d_vn_ang[idx] += ma * dzi;
                            }
                        }
                    }
                }

                for i in 0..n_local {
                    if is_static[i] {
                        continue;
                    }
                    let (_, w_next) = vec6_lin_ang(v_next[i]);
                    let h_w = w_next * h;
                    let jl = so3_dexp(h_w);
                    let dq = Quat::exp(h_w);
                    for p in 0..n_params {
                        let idx = i * n_params + p;
                        d_pos[idx] += d_vn_lin[idx] * h;
                        d_phi[idx] = jl.mul_vec(d_vn_ang[idx] * h) + dq.rotate(d_phi[idx]);
                        d_vel_lin[idx] = d_vn_lin[idx];
                        d_vel_ang[idx] = d_vn_ang[idx];
                    }
                }
            } else if m > 0 {
                let mut ri = 0usize;
                while ri < m {
                    match rows[ri].kind {
                        IftRowKind::Motor { .. } => {
                            if z[ri].abs() > ACTIVE_IMPULSE_TOL {
                                active_motors_sub += 1;
                            }
                            ri += 1;
                        }
                        IftRowKind::ContactNormal { has_torsion, .. }
                            if ri + 2 < m && (!has_torsion || ri + 3 < m) =>
                        {
                            if z[ri] > ACTIVE_IMPULSE_TOL {
                                active_contacts_sub += 1;
                            }
                            ri += if has_torsion { 4 } else { 3 };
                        }
                        _ => ri += 1,
                    }
                }
            }

            // 6. Commit primal step matching KaminoSolverRs::step.
            for i in 0..n_local {
                if !is_static[i] {
                    vels[i] = v_next[i];
                    poses[i] = poses[i].integrate_decoupled(vels[i], h);
                }
            }
            last_active_contacts = active_contacts_sub;
            last_active_motors = active_motors_sub;
        }

        // Write updated world slice into state_out and accumulate loss gradient.
        state_out.body_pose[b_start..b_end].copy_from_slice(&poses);
        state_out.body_vel[b_start..b_end].copy_from_slice(&vels);
        total_active_contacts += last_active_contacts;
        total_active_motors += last_active_motors;

        for &(bid, target) in &loss_spec.body_pos_targets {
            if bid >= b_start && bid < b_end {
                let li = bid - b_start;
                let err = poses[li].pos - target;
                for p in 0..n_params {
                    total_grads[p] += loss_spec.w_body_pos * err.dot(d_pos[li * n_params + p]);
                }
            }
        }
        for &(bid, target) in &loss_spec.body_vel_targets {
            if bid >= b_start && bid < b_end {
                let li = bid - b_start;
                let (v_lin, _) = vec6_lin_ang(vels[li]);
                let err = v_lin - target;
                for p in 0..n_params {
                    total_grads[p] += loss_spec.w_body_vel * err.dot(d_vel_lin[li * n_params + p]);
                }
            }
        }
    }

    state_out.time = state_in.time + dt;
    state_out.step_count = state_in.step_count + 1;
    let loss = loss_spec.evaluate(&state_out, model);

    Ok(KaminoIftGradResult {
        loss,
        grads: total_grads,
        active_contacts: total_active_contacts,
        active_motors: total_active_motors,
    })
}

/// Compute exact reverse-mode active-set adjoint vector-Jacobian products (VJP) across
/// a `steps`-step [`KaminoSolverRs`] rollout in one transposed KKT solve per substep.
///
/// Control sensitivity arrays `d_joint_target_pos` and `d_body_wrench_ext` have length
/// `steps` and contain `dL/d(controls_eff[step])` with respect to the control applied at
/// each step (`controls.is_empty()` broadcasts zero; `controls.len() == 1` broadcasts `controls[0]`).
#[allow(clippy::too_many_arguments)]
pub fn kamino_active_set_adjoint_vjp(
    model: &NewtonModel,
    init_state: &NewtonState,
    controls: &[NewtonControl],
    kamino_cfg: &KaminoConfig,
    cell_size: f64,
    dt: f64,
    steps: usize,
    loss_spec: &NewtonTrajectoryLoss,
    params: &[NewtonDiffParam],
) -> Result<NewtonKaminoVjpResult, String> {
    if !cell_size.is_finite() || cell_size <= 0.0 {
        return Err(format!(
            "kamino_active_set_adjoint_vjp requires finite cell_size > 0, got {cell_size}"
        ));
    }
    if !dt.is_finite() || dt <= 0.0 {
        return Err(format!(
            "kamino_active_set_adjoint_vjp requires finite dt > 0, got {dt}"
        ));
    }
    if !controls.is_empty() && controls.len() != 1 && controls.len() != steps {
        return Err(format!(
            "kamino_active_set_adjoint_vjp: controls len {} must be 0, 1, or steps ({steps})",
            controls.len()
        ));
    }
    let n_worlds = model.n_worlds();
    if n_worlds == 0 {
        return Err("kamino_active_set_adjoint_vjp requires at least 1 world".to_string());
    }
    let n_bodies = model.bodies.len();
    let n_joints = model.joints.len();
    if init_state.body_pose.len() != n_bodies || init_state.body_vel.len() != n_bodies {
        return Err(
            "kamino_active_set_adjoint_vjp: init_state body buffer length mismatch".to_string(),
        );
    }
    for param in params {
        let _ = get_newton_param(model, param)?;
    }

    let n_params = params.len();
    if steps == 0 {
        let loss = loss_spec.evaluate(init_state, model);
        let mut d_init_pos = vec![Vec3::ZERO; n_bodies];
        let mut d_init_vel = vec![Vec6::ZERO; n_bodies];
        for &(bid, target) in &loss_spec.body_pos_targets {
            if let Some(pose) = init_state.body_pose.get(bid) {
                if !model.bodies[bid].is_static {
                    d_init_pos[bid] += (pose.pos - target) * loss_spec.w_body_pos;
                }
            }
        }
        for &(bid, target) in &loss_spec.body_vel_targets {
            if let Some(&vel) = init_state.body_vel.get(bid) {
                if !model.bodies[bid].is_static {
                    let (v_lin, _) = vec6_lin_ang(vel);
                    d_init_vel[bid] += make_vec6((v_lin - target) * loss_spec.w_body_vel, Vec3::ZERO);
                }
            }
        }
        return Ok(NewtonKaminoVjpResult {
            loss,
            d_params: vec![0.0_f64; n_params],
            d_joint_target_pos: Vec::new(),
            d_body_wrench_ext: Vec::new(),
            d_init_pos,
            d_init_vel,
            active_contacts_last_step: 0,
            active_motors_last_step: 0,
        });
    }

    let scfg = sanitize_kamino_cfg(kamino_cfg);
    let h = dt / (scfg.substeps as f64);

    // Precompute immutable per-world body properties matching kamino_active_set_ift_grad.
    struct WorldMeta {
        b_start: usize,
        b_end: usize,
        j_start: usize,
        j_end: usize,
        n_local: usize,
        gravity: Vec3,
        is_static: Vec<bool>,
        inv_mass: Vec<f64>,
        i_body_vec: Vec<Vec3>,
        inv_i_body_vec: Vec<Vec3>,
        lin_damp: Vec<f64>,
        ang_damp: Vec<f64>,
    }

    let mut world_metas = Vec::with_capacity(n_worlds);
    for world_id in 0..n_worlds {
        let (b_start, b_end) = model.world_body_ranges[world_id];
        let (j_start, j_end) = model.world_joint_ranges.get(world_id).copied().unwrap_or((0, 0));
        let n_local = b_end - b_start;
        let gravity = model.world_gravity.get(world_id).copied().unwrap_or(Vec3::ZERO);

        let mut is_static = Vec::with_capacity(n_local);
        let mut inv_mass = Vec::with_capacity(n_local);
        let mut i_body_vec = Vec::with_capacity(n_local);
        let mut inv_i_body_vec = Vec::with_capacity(n_local);
        let mut lin_damp = Vec::with_capacity(n_local);
        let mut ang_damp = Vec::with_capacity(n_local);

        for i in 0..n_local {
            let gb = b_start + i;
            let spec = &model.bodies[gb];
            let stat = spec.is_static || !spec.mass.is_finite() || spec.mass <= 0.0;
            is_static.push(stat);
            if stat {
                inv_mass.push(0.0);
                i_body_vec.push(Vec3::new(1.0, 1.0, 1.0));
                inv_i_body_vec.push(Vec3::ZERO);
            } else {
                let ib = Vec3::new(
                    spec.i_body[0].max(1e-12),
                    spec.i_body[1].max(1e-12),
                    spec.i_body[2].max(1e-12),
                );
                inv_mass.push(1.0 / spec.mass);
                i_body_vec.push(ib);
                inv_i_body_vec.push(Vec3::new(1.0 / ib.x(), 1.0 / ib.y(), 1.0 / ib.z()));
            }
            lin_damp.push((-spec.linear_damping.max(0.0) * h).exp());
            ang_damp.push((-spec.angular_damping.max(0.0) * h).exp());
            if !vec3_is_finite(init_state.body_pose[gb].pos)
                || !init_state.body_pose[gb].rot.0.iter().all(|v| v.is_finite())
                || !vec6_is_finite(init_state.body_vel[gb])
            {
                return Err(format!(
                    "kamino_active_set_adjoint_vjp: world[{world_id}] body[{gb}] non-finite state"
                ));
            }
        }
        world_metas.push(WorldMeta {
            b_start,
            b_end,
            j_start,
            j_end,
            n_local,
            gravity,
            is_static,
            inv_mass,
            i_body_vec,
            inv_i_body_vec,
            lin_damp,
            ang_damp,
        });
    }

    let mut pipeline = model.build_collision_pipeline(cell_size);
    let mut contacts = ContactsBuffer::new();
    let mut state = init_state.clone();
    let zero_ctrl = if controls.is_empty() {
        Some(NewtonControl::zero_for(model))
    } else {
        None
    };

    let total_substeps = steps
        .checked_mul(scfg.substeps)
        .ok_or_else(|| "kamino_active_set_adjoint_vjp: steps * substeps overflow".to_string())?;
    let mut world_step_contacts: Vec<Vec<Vec<IftContactCache>>> =
        vec![Vec::with_capacity(steps); n_worlds];
    let mut world_tapes: Vec<Vec<SubstepTape>> = (0..n_worlds)
        .map(|_| Vec::with_capacity(total_substeps))
        .collect();
    let mut active_contacts_last_step = 0usize;
    let mut active_motors_last_step = 0usize;

    // ------------------------------------------------------------------------
    // Forward Rollout with Per-Substep Active-Set Tape Recording
    // ------------------------------------------------------------------------
    for step_idx in 0..steps {
        let ctrl = if let Some(ref zc) = zero_ctrl {
            zc
        } else if controls.len() == 1 {
            &controls[0]
        } else {
            &controls[step_idx]
        };

        pipeline.collide_into(&state.body_pose, &mut contacts);
        let mut step_active_contacts = 0usize;
        let mut step_active_motors = 0usize;

        for (world_id, wm) in world_metas.iter().enumerate() {
            let mut poses = state.body_pose[wm.b_start..wm.b_end].to_vec();
            let mut vels = state.body_vel[wm.b_start..wm.b_end].to_vec();

            let mut ext_wrench = Vec::with_capacity(wm.n_local);
            for i in 0..wm.n_local {
                let gb = wm.b_start + i;
                let w_state = state.body_ext_wrench.get(gb).copied().unwrap_or(Vec6::ZERO);
                let w_ctrl = ctrl.body_wrench_ext.get(gb).copied().unwrap_or(Vec6::ZERO);
                ext_wrench.push(w_state + w_ctrl);
            }

            let contact_cache = build_ift_contact_cache(
                model,
                contacts.for_world(world_id),
                wm.b_start,
                wm.b_end,
                &wm.is_static,
                &poses,
            );

            let mut last_ac = 0usize;
            let mut last_am = 0usize;

            for _sub in 0..scfg.substeps {
                let poses_prev = poses.clone();
                let vels_prev = vels.clone();

                // 0. Feedforward joint wrenches.
                let mut ff_wrench = vec![Vec6::ZERO; wm.n_local];
                for j_idx in wm.j_start..wm.j_end {
                    let tau_ff = ctrl.joint_torque_ff.get(j_idx).copied().unwrap_or(0.0);
                    if !tau_ff.is_finite() || tau_ff == 0.0 {
                        continue;
                    }
                    let j = &model.joints[j_idx];
                    if j.body_a < wm.b_start || j.body_a >= wm.b_end {
                        continue;
                    }
                    let la = j.body_a - wm.b_start;
                    let lb = j
                        .body_b
                        .filter(|&gb| gb >= wm.b_start && gb < wm.b_end && gb != j.body_a)
                        .map(|gb| gb - wm.b_start);
                    match j.kind {
                        NewtonJointKind::Revolute => {
                            let axis = poses[la]
                                .rot
                                .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                                .normalized_or(Vec3::EZ);
                            let torque = axis * tau_ff;
                            ff_wrench[la] += make_vec6(Vec3::ZERO, -torque);
                            if let Some(lb_idx) = lb {
                                ff_wrench[lb_idx] += make_vec6(Vec3::ZERO, torque);
                            }
                        }
                        NewtonJointKind::Prismatic => {
                            let axis = poses[la]
                                .rot
                                .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                                .normalized_or(Vec3::EZ);
                            let force = axis * tau_ff;
                            let r_a = poses[la].rot.rotate(j.local_anchor_a);
                            ff_wrench[la] += make_vec6(-force, -(r_a.cross(force)));
                            if let Some(lb_idx) = lb {
                                let r_b = poses[lb_idx].rot.rotate(j.local_anchor_b);
                                ff_wrench[lb_idx] += make_vec6(force, r_b.cross(force));
                            }
                        }
                        _ => {}
                    }
                }

                // 1. Free velocity + gyroscopic midpoint Jacobian inverse.
                let mut inv_i_world = vec![Mat3::ZERO; wm.n_local];
                let mut v_free = vec![Vec6::ZERO; wm.n_local];
                let mut gyro_jinv = vec![Mat3::IDENTITY; wm.n_local];
                let mut gyro_wm = vec![Vec3::ZERO; wm.n_local];
                let mut gyro_w1b = vec![Vec3::ZERO; wm.n_local];
                let mut tot_wrench = vec![Vec6::ZERO; wm.n_local];

                for i in 0..wm.n_local {
                    if wm.is_static[i] {
                        v_free[i] = vels[i];
                        continue;
                    }
                    let q = poses[i].rot.normalized();
                    inv_i_world[i] = body_inertia_world_inv(q, wm.inv_i_body_vec[i]);
                    let (vn, wn) = vec6_lin_ang(vels[i]);
                    let wt = ext_wrench[i] + ff_wrench[i];
                    tot_wrench[i] = wt;
                    let (f_ext, tau_ext) = vec6_lin_ang(wt);

                    let vf = (vn + (wm.gravity + f_ext * wm.inv_mass[i]) * h) * wm.lin_damp[i];
                    let wf = if scfg.use_gyroscopic {
                        let w0_b = q.inv_rotate(wn);
                        let tau_b = q.inv_rotate(tau_ext);
                        let (w1_b, jac_inv) =
                            solve_gyroscopic_midpoint_with_tangent(wm.i_body_vec[i], w0_b, tau_b, h);
                        gyro_jinv[i] = jac_inv;
                        gyro_wm[i] = (w0_b + w1_b) * 0.5;
                        gyro_w1b[i] = w1_b;
                        q.rotate(w1_b) * wm.ang_damp[i]
                    } else {
                        (wn + inv_i_world[i].mul_vec(tau_ext) * h) * wm.ang_damp[i]
                    };
                    v_free[i] = make_vec6(vf, wf);
                }

                // 2. Assemble constraint Jacobian rows.
                let mut rows = Vec::with_capacity((wm.j_end - wm.j_start) * 6 + contact_cache.len() * 3);
                for j_idx in wm.j_start..wm.j_end {
                    push_ift_joint_rows(
                        &model.joints[j_idx],
                        j_idx,
                        wm.b_start,
                        wm.b_end,
                        &wm.is_static,
                        &poses,
                        &v_free,
                        ctrl,
                        &scfg,
                        h,
                        &mut rows,
                    )?;
                }
                for (ci, cc) in contact_cache.iter().enumerate() {
                    push_ift_contact_rows(
                        cc,
                        ci,
                        &poses,
                        &vels,
                        &v_free,
                        &wm.inv_mass,
                        &inv_i_world,
                        &wm.is_static,
                        &scfg,
                        h,
                        &mut rows,
                    );
                }

                let m = rows.len();
                let mut z = vec![0.0_f64; m];
                let mut w_mat = vec![0.0_f64; m * m];
                let mut minv_jt_a = vec![Vec6::ZERO; m];
                let mut minv_jt_b = vec![Vec6::ZERO; m];
                let mut v_next = v_free.clone();
                let mut w_c = Vec::new();
                let mut dv_c = Vec::new();
                let mut v_res = Vec::new();
                let mut roles = Vec::new();
                let mut act_to_row = Vec::new();

                if m > 0 {
                    // 3. Delassus compliance matrix W = J M^{-1} J^T + diag(cfm_eff).
                    let mut body_rows = vec![Vec::<(usize, bool)>::new(); wm.n_local];
                    for (ri, row) in rows.iter().enumerate() {
                        if let Some(la) = row.body_a {
                            if !wm.is_static[la] {
                                minv_jt_a[ri] =
                                    apply_minv_vec6(wm.inv_mass[la], inv_i_world[la], row.j_a);
                                body_rows[la].push((ri, false));
                            }
                        }
                        if let Some(lb) = row.body_b {
                            if !wm.is_static[lb] {
                                minv_jt_b[ri] =
                                    apply_minv_vec6(wm.inv_mass[lb], inv_i_world[lb], row.j_b);
                                body_rows[lb].push((ri, true));
                            }
                        }
                    }
                    for b in 0..wm.n_local {
                        if wm.is_static[b] {
                            continue;
                        }
                        let inc = &body_rows[b];
                        for &(ri, is_b_i) in inc {
                            let minv_ji = if is_b_i { minv_jt_b[ri] } else { minv_jt_a[ri] };
                            for &(rj, is_b_j) in inc {
                                if rj < ri {
                                    continue;
                                }
                                let jj = if is_b_j { rows[rj].j_b } else { rows[rj].j_a };
                                w_mat[ri * m + rj] += jj.dot(minv_ji);
                            }
                        }
                    }
                    for ri in 0..m {
                        w_mat[ri * m + ri] += rows[ri].cfm_eff;
                        for rj in (ri + 1)..m {
                            w_mat[rj * m + ri] = w_mat[ri * m + rj];
                        }
                    }

                    // 4. Preconditioned Proximal-ADMM solve matching KaminoSolverRs.
                    let mut diag_d = vec![1.0_f64; m];
                    let mut ri = 0usize;
                    while ri < m {
                        match rows[ri].kind {
                            IftRowKind::ContactNormal {
                                has_torsion: true, ..
                            } if ri + 3 < m => {
                                let dn = w_mat[ri * m + ri].max(MIN_DIAG_SCALE);
                                let dt_sc = w_mat[(ri + 1) * m + (ri + 1)]
                                    .max(w_mat[(ri + 2) * m + (ri + 2)])
                                    .max(MIN_DIAG_SCALE);
                                let ds = w_mat[(ri + 3) * m + (ri + 3)].max(MIN_DIAG_SCALE);
                                diag_d[ri] = dn;
                                diag_d[ri + 1] = dt_sc;
                                diag_d[ri + 2] = dt_sc;
                                diag_d[ri + 3] = ds;
                                ri += 4;
                            }
                            IftRowKind::ContactNormal { .. } if ri + 2 < m => {
                                let dn = w_mat[ri * m + ri].max(MIN_DIAG_SCALE);
                                let dt_sc = w_mat[(ri + 1) * m + (ri + 1)]
                                    .max(w_mat[(ri + 2) * m + (ri + 2)])
                                    .max(MIN_DIAG_SCALE);
                                diag_d[ri] = dn;
                                diag_d[ri + 1] = dt_sc;
                                diag_d[ri + 2] = dt_sc;
                                ri += 3;
                            }
                            _ => {
                                diag_d[ri] = w_mat[ri * m + ri].max(MIN_DIAG_SCALE);
                                ri += 1;
                            }
                        }
                    }

                    let mut rho = scfg.rho;
                    let mut l_mat = vec![0.0_f64; m * m];
                    factor_spd_preconditioned(&w_mat, &diag_d, m, rho, &mut l_mat)?;

                    let mut lam_hat = vec![0.0_f64; m];
                    let mut lam_bar = vec![0.0_f64; m];
                    let mut z_next = vec![0.0_f64; m];
                    let mut u = vec![0.0_f64; m];
                    let mut admm_rhs = vec![0.0_f64; m];
                    let mut chol_y = vec![0.0_f64; m];
                    let one_m_alpha = 1.0 - scfg.alpha;

                    for iter in 0..scfg.max_iters {
                        for i in 0..m {
                            admm_rhs[i] = -rows[i].rhs + rho * diag_d[i] * (z[i] - u[i]);
                        }
                        solve_cholesky(&l_mat, m, &admm_rhs, &mut chol_y, &mut lam_hat);
                        if lam_hat.iter().any(|v| !v.is_finite()) {
                            return Err(
                                "kamino_active_set_adjoint_vjp: non-finite ADMM iterate"
                                    .to_string(),
                            );
                        }
                        for i in 0..m {
                            lam_bar[i] = scfg.alpha * lam_hat[i] + one_m_alpha * z[i];
                        }

                        let mut i = 0usize;
                        while i < m {
                            let y = lam_bar[i] + u[i];
                            match rows[i].kind {
                                IftRowKind::Bilateral => {
                                    z_next[i] = y;
                                    i += 1;
                                }
                                IftRowKind::UnilateralPos => {
                                    z_next[i] = y.max(0.0);
                                    i += 1;
                                }
                                IftRowKind::UnilateralNeg => {
                                    z_next[i] = y.min(0.0);
                                    i += 1;
                                }
                                IftRowKind::Motor { limit } => {
                                    z_next[i] = y.clamp(-limit, limit);
                                    i += 1;
                                }
                                IftRowKind::ContactNormal {
                                    mu_fwd,
                                    mu_bwd,
                                    mu_lat,
                                    mu_torsion,
                                    fwd_on_b,
                                    has_torsion,
                                } if i + 2 < m && (!has_torsion || i + 3 < m) => {
                                    let zn = y.max(0.0);
                                    let yt1 = lam_bar[i + 1] + u[i + 1];
                                    let yt2 = lam_bar[i + 2] + u[i + 2];
                                    let s_fwd = if fwd_on_b { 1.0 } else { -1.0 };
                                    let mu1_proj = if s_fwd * yt1 > 0.0 { mu_bwd } else { mu_fwd };
                                    let (zt1, zt2) =
                                        project_elliptic_disk(yt1, yt2, mu1_proj * zn, mu_lat * zn);
                                    z_next[i] = zn;
                                    z_next[i + 1] = zt1;
                                    z_next[i + 2] = zt2;
                                    if has_torsion {
                                        let ys = lam_bar[i + 3] + u[i + 3];
                                        let lim_s = mu_torsion * zn;
                                        z_next[i + 3] = ys.clamp(-lim_s, lim_s);
                                        i += 4;
                                    } else {
                                        i += 3;
                                    }
                                }
                                IftRowKind::ContactNormal { .. }
                                | IftRowKind::ContactTangent
                                | IftRowKind::ContactTorsion => {
                                    z_next[i] = y;
                                    i += 1;
                                }
                            }
                        }

                        let mut r_p = 0.0_f64;
                        let mut r_d = 0.0_f64;
                        let mut r_p_norm = 0.0_f64;
                        let mut r_d_norm = 0.0_f64;
                        for idx in 0..m {
                            let di = diag_d[idx];
                            let d_sqrt = di.sqrt();
                            u[idx] += lam_bar[idx] - z_next[idx];
                            let dp = (z_next[idx] - lam_hat[idx]).abs();
                            let dz = (z_next[idx] - z[idx]).abs();
                            r_p = r_p.max(dp);
                            r_d = r_d.max(rho * di * dz);
                            r_p_norm = r_p_norm.max(d_sqrt * dp);
                            r_d_norm = r_d_norm.max(rho * d_sqrt * dz);
                            z[idx] = z_next[idx];
                        }
                        if !r_p.is_finite() || !r_d.is_finite() {
                            break;
                        }
                        if r_p <= scfg.tol_primal && r_d <= scfg.tol_dual {
                            break;
                        }
                        if scfg.adaptive_rho
                            && (iter + 1) % ADAPTIVE_RHO_INTERVAL == 0
                            && (iter + 1) < scfg.max_iters
                        {
                            let new_rho = if r_p_norm > ADAPTIVE_RHO_RATIO * r_d_norm
                                && r_p > scfg.tol_primal
                                && rho < RHO_MAX
                            {
                                let ratio = (r_p_norm / r_d_norm.max(1e-30)).sqrt().clamp(2.0, 4.0);
                                (rho * ratio).min(RHO_MAX)
                            } else if r_d_norm > ADAPTIVE_RHO_RATIO * r_p_norm
                                && r_d > scfg.tol_dual
                                && rho > RHO_MIN
                            {
                                let ratio = (r_p_norm / r_d_norm.max(1e-30)).sqrt().clamp(0.25, 0.5);
                                (rho * ratio).max(RHO_MIN)
                            } else {
                                rho
                            };
                            if (new_rho - rho).abs() > 1e-12 * rho {
                                let u_scale = rho / new_rho;
                                for ui in &mut u {
                                    *ui *= u_scale;
                                }
                                rho = new_rho;
                                factor_spd_preconditioned(&w_mat, &diag_d, m, rho, &mut l_mat)?;
                            }
                        }
                    }

                    // 5. Primal velocity recovery.
                    for (ri, row) in rows.iter().enumerate() {
                        let zi = z[ri];
                        if zi == 0.0 {
                            continue;
                        }
                        if let Some(la) = row.body_a {
                            if !wm.is_static[la] {
                                v_next[la] += minv_jt_a[ri] * zi;
                            }
                        }
                        if let Some(lb) = row.body_b {
                            if !wm.is_static[lb] {
                                v_next[lb] += minv_jt_b[ri] * zi;
                            }
                        }
                    }

                    w_c = vec![Vec6::ZERO; wm.n_local];
                    dv_c = vec![Vec6::ZERO; wm.n_local];
                    for i in 0..wm.n_local {
                        dv_c[i] = v_next[i] - v_free[i];
                    }
                    for (ri, row) in rows.iter().enumerate() {
                        let zi = z[ri];
                        if zi == 0.0 {
                            continue;
                        }
                        if let Some(la) = row.body_a {
                            w_c[la] += row.j_a * zi;
                        }
                        if let Some(lb) = row.body_b {
                            w_c[lb] += row.j_b * zi;
                        }
                    }
                    v_res = vec![0.0_f64; m];
                    for (ri, row) in rows.iter().enumerate() {
                        let mut vr = row.rhs + row.cfm_eff * z[ri];
                        if let Some(la) = row.body_a {
                            vr += row.j_a.dot(dv_c[la]);
                        }
                        if let Some(lb) = row.body_b {
                            vr += row.j_b.dot(dv_c[lb]);
                        }
                        v_res[ri] = vr;
                    }
                    let (r_roles, r_act, ac_sub, am_sub) =
                        classify_active_rows(&rows, &z, &v_res);
                    roles = r_roles;
                    act_to_row = r_act;
                    last_ac = ac_sub;
                    last_am = am_sub;
                } else {
                    last_ac = 0;
                    last_am = 0;
                }

                // 6. Commit primal step matching KaminoSolverRs::step.
                for i in 0..wm.n_local {
                    if !wm.is_static[i] {
                        vels[i] = v_next[i];
                        poses[i] = poses[i].integrate_decoupled(vels[i], h);
                    }
                }

                world_tapes[world_id].push(SubstepTape {
                    poses_prev,
                    vels_prev,
                    v_free,
                    v_next,
                    inv_i_world,
                    gyro_jinv,
                    gyro_wm,
                    gyro_w1b,
                    tot_wrench,
                    rows,
                    z,
                    w_mat,
                    minv_jt_a,
                    minv_jt_b,
                    w_c,
                    dv_c,
                    v_res,
                    roles,
                    act_to_row,
                });
            }

            state.body_pose[wm.b_start..wm.b_end].copy_from_slice(&poses);
            state.body_vel[wm.b_start..wm.b_end].copy_from_slice(&vels);
            world_step_contacts[world_id].push(contact_cache);
            step_active_contacts += last_ac;
            step_active_motors += last_am;
        }

        active_contacts_last_step = step_active_contacts;
        active_motors_last_step = step_active_motors;
    }

    state.time = init_state.time + dt * (steps as f64);
    state.step_count = init_state.step_count + (steps as u64);
    let loss = loss_spec.evaluate(&state, model);

    // ------------------------------------------------------------------------
    // Reverse-Mode Active-Set Adjoint Pass
    // ------------------------------------------------------------------------
    let mut d_params = vec![0.0_f64; n_params];
    let mut d_joint_target_pos = vec![vec![0.0_f64; n_joints]; steps];
    let mut d_body_wrench_ext = vec![vec![Vec6::ZERO; n_bodies]; steps];
    let mut d_init_pos = vec![Vec3::ZERO; n_bodies];
    let mut d_init_vel = vec![Vec6::ZERO; n_bodies];

    for (world_id, wm) in world_metas.iter().enumerate() {
        let mut adj_pos = vec![Vec3::ZERO; wm.n_local];
        let mut adj_phi = vec![Vec3::ZERO; wm.n_local];
        let mut adj_vel_lin = vec![Vec3::ZERO; wm.n_local];
        let mut adj_vel_ang = vec![Vec3::ZERO; wm.n_local];

        for &(bid, target) in &loss_spec.body_pos_targets {
            if bid >= wm.b_start && bid < wm.b_end {
                let li = bid - wm.b_start;
                if !wm.is_static[li] {
                    adj_pos[li] += (state.body_pose[bid].pos - target) * loss_spec.w_body_pos;
                }
            }
        }
        for &(bid, target) in &loss_spec.body_vel_targets {
            if bid >= wm.b_start && bid < wm.b_end {
                let li = bid - wm.b_start;
                if !wm.is_static[li] {
                    let (v_lin, _) = vec6_lin_ang(state.body_vel[bid]);
                    adj_vel_lin[li] += (v_lin - target) * loss_spec.w_body_vel;
                }
            }
        }

        let n_wj = wm.j_end - wm.j_start;
        let mut adj_inv_mass = vec![0.0_f64; wm.n_local];
        let mut adj_kp = vec![0.0_f64; n_wj];
        let mut adj_kd = vec![0.0_f64; n_wj];

        for step_idx in (0..steps).rev() {
            let ctrl = if let Some(ref zc) = zero_ctrl {
                zc
            } else if controls.len() == 1 {
                &controls[0]
            } else {
                &controls[step_idx]
            };
            let contact_cache = &world_step_contacts[world_id][step_idx];
            let n_contacts = contact_cache.len();
            let mut adj_mu_fwd = vec![0.0_f64; n_contacts];
            let mut adj_mu_bwd = vec![0.0_f64; n_contacts];
            let mut adj_mu_lat = vec![0.0_f64; n_contacts];
            let mut adj_r_a_local = vec![Vec3::ZERO; n_contacts];
            let mut adj_r_b_local = vec![Vec3::ZERO; n_contacts];
            let mut adj_world_pt_init = vec![Vec3::ZERO; n_contacts];
            let mut adj_pen_init = vec![0.0_f64; n_contacts];
            let mut adj_normal = vec![Vec3::ZERO; n_contacts];
            let mut adj_t1 = vec![Vec3::ZERO; n_contacts];
            let mut adj_t2 = vec![Vec3::ZERO; n_contacts];
            let mut adj_q_des = vec![0.0_f64; n_wj];
            let mut adj_ext_lin = vec![Vec3::ZERO; wm.n_local];
            let mut adj_ext_ang = vec![Vec3::ZERO; wm.n_local];

            for sub in (0..scfg.substeps).rev() {
                let tape = &world_tapes[world_id][step_idx * scfg.substeps + sub];
                let m = tape.rows.len();

                // (1) Pull back SE(3) Lie-group pose update.
                let mut adj_pos_prev = vec![Vec3::ZERO; wm.n_local];
                let mut adj_phi_prev = vec![Vec3::ZERO; wm.n_local];
                let mut adj_vn_lin = vec![Vec3::ZERO; wm.n_local];
                let mut adj_vn_ang = vec![Vec3::ZERO; wm.n_local];

                for i in 0..wm.n_local {
                    if wm.is_static[i] {
                        continue;
                    }
                    let (_, w_next) = vec6_lin_ang(tape.v_next[i]);
                    let h_w = w_next * h;
                    let jl = so3_dexp(h_w);
                    let dq = Quat::exp(h_w);
                    adj_pos_prev[i] = adj_pos[i];
                    adj_phi_prev[i] = dq.inv_rotate(adj_phi[i]);
                    adj_vn_lin[i] = adj_vel_lin[i] + adj_pos[i] * h;
                    adj_vn_ang[i] = adj_vel_ang[i] + jl.transpose().mul_vec(adj_phi[i]) * h;
                }

                // (2) Pull back velocity recovery.
                let mut adj_vf_lin = adj_vn_lin.clone();
                let mut adj_vf_ang = adj_vn_ang.clone();
                let mut adj_ddv_lin = adj_vn_lin.clone();
                let mut adj_ddv_ang = adj_vn_ang.clone();
                let mut adj_v_prev_lin = vec![Vec3::ZERO; wm.n_local];
                let mut adj_v_prev_ang = vec![Vec3::ZERO; wm.n_local];

                if m > 0 {
                    let n_act = tape.act_to_row.len();
                    let mut adj_rhs_eff = vec![0.0_f64; m];

                    // (3) Solve ONE transposed active-set KKT linear system: K^T nu = adj_z_act.
                    if n_act > 0 {
                        let mut adj_z_act = vec![0.0_f64; n_act];
                        for (ai, &ri) in tape.act_to_row.iter().enumerate() {
                            let row = &tape.rows[ri];
                            let mut az = 0.0_f64;
                            if let Some(la) = row.body_a {
                                if !wm.is_static[la] {
                                    az += tape.minv_jt_a[ri]
                                        .dot(make_vec6(adj_vn_lin[la], adj_vn_ang[la]));
                                }
                            }
                            if let Some(lb) = row.body_b {
                                if !wm.is_static[lb] {
                                    az += tape.minv_jt_b[ri]
                                        .dot(make_vec6(adj_vn_lin[lb], adj_vn_ang[lb]));
                                }
                            }
                            adj_z_act[ai] = az;
                        }

                        let (k_mat, aniso_scales) = assemble_active_k_mat(
                            &tape.roles,
                            &tape.act_to_row,
                            &tape.w_mat,
                            &tape.z,
                            &tape.v_res,
                            m,
                        );
                        let mut k_mat_t = vec![0.0_f64; n_act * n_act];
                        for r in 0..n_act {
                            for c in 0..n_act {
                                k_mat_t[c * n_act + r] = k_mat[r * n_act + c];
                            }
                        }
                        let nu = solve_dense_linear_multi_rhs(&k_mat_t, &adj_z_act, n_act, 1);

                        for &ri in &tape.act_to_row {
                            match tape.roles[ri] {
                                RowActRole::Equality { act_idx }
                                | RowActRole::ContactNormal { act_idx, .. } => {
                                    adj_rhs_eff[ri] -= nu[act_idx];
                                    if let RowActRole::ContactNormal {
                                        block_kind,
                                        has_torsion,
                                        ..
                                    } = tape.roles[ri]
                                    {
                                        let contact_idx = match tape.rows[ri].meta {
                                            RowMeta::ContactNormal { contact_idx, .. } => {
                                                contact_idx
                                            }
                                            _ => continue,
                                        };
                                        let zn = tape.z[ri];
                                        let zt1 = tape.z[ri + 1];
                                        let zt2 = tape.z[ri + 2];
                                        let vt1 = tape.v_res[ri + 1];
                                        let vt2 = tape.v_res[ri + 2];

                                        match block_kind {
                                            ContactActKind::Stick => {
                                                for tr in [ri + 1, ri + 2] {
                                                    let at = match tape.roles[tr] {
                                                        RowActRole::ContactTangent1 { act_idx }
                                                        | RowActRole::ContactTangent2 { act_idx } => {
                                                            act_idx
                                                        }
                                                        _ => continue,
                                                    };
                                                    adj_rhs_eff[tr] -= nu[at];
                                                }
                                            }
                                            ContactActKind::StickOnlyT1 => {
                                                if let RowActRole::ContactTangent1 { act_idx: at1 } =
                                                    tape.roles[ri + 1]
                                                {
                                                    adj_rhs_eff[ri + 1] -= nu[at1];
                                                }
                                            }
                                            ContactActKind::StickOnlyT2 => {
                                                if let RowActRole::ContactTangent2 { act_idx: at2 } =
                                                    tape.roles[ri + 2]
                                                {
                                                    adj_rhs_eff[ri + 2] -= nu[at2];
                                                }
                                            }
                                            ContactActKind::SlideOnlyT1 {
                                                sign_vt1, use_bwd, ..
                                            } => {
                                                if let RowActRole::ContactTangent1 { act_idx: at1 } =
                                                    tape.roles[ri + 1]
                                                {
                                                    let g_mu1 = -sign_vt1 * zn * nu[at1];
                                                    if use_bwd {
                                                        adj_mu_bwd[contact_idx] += g_mu1;
                                                    } else {
                                                        adj_mu_fwd[contact_idx] += g_mu1;
                                                    }
                                                }
                                            }
                                            ContactActKind::SlideOnlyT2 { sign_vt2, .. } => {
                                                if let RowActRole::ContactTangent2 { act_idx: at2 } =
                                                    tape.roles[ri + 2]
                                                {
                                                    adj_mu_lat[contact_idx] +=
                                                        -sign_vt2 * zn * nu[at2];
                                                }
                                            }
                                            ContactActKind::SlideAniso {
                                                mu1,
                                                mu_lat,
                                                use_bwd,
                                            } => {
                                                let (at1, at2) =
                                                    match (tape.roles[ri + 1], tape.roles[ri + 2]) {
                                                        (
                                                            RowActRole::ContactTangent1 {
                                                                act_idx: a1,
                                                            },
                                                            RowActRole::ContactTangent2 {
                                                                act_idx: a2,
                                                            },
                                                        ) => (a1, a2),
                                                        _ => continue,
                                                    };
                                                let (s_e, s_o) = aniso_scales[ri];
                                                let r1 = mu1 * zn;
                                                let r2 = mu_lat * zn;
                                                let r1_sq = r1 * r1;
                                                let r2_sq = r2 * r2;
                                                let mu1_sq = mu1 * mu1;
                                                let mu2_sq = mu_lat * mu_lat;
                                                let mu1_cu = mu1_sq * mu1;
                                                let mu2_cu = mu2_sq * mu_lat;
                                                let q1 = zt1 / mu1_sq;
                                                let q2 = zt2 / mu2_sq;

                                                let g1 = nu[at1] / s_e;
                                                let mut g_mu1 = g1 * (zt1 * zt1) / (r1_sq * mu1);
                                                let mut g_mu2 = g1 * (zt2 * zt2) / (r2_sq * mu_lat);

                                                let g2 = -nu[at2] / s_o;
                                                adj_rhs_eff[ri + 1] += g2 * q2;
                                                adj_rhs_eff[ri + 2] -= g2 * q1;
                                                g_mu1 += g2 * (2.0 * vt2 * zt1 / mu1_cu);
                                                g_mu2 -= g2 * (2.0 * vt1 * zt2 / mu2_cu);

                                                if use_bwd {
                                                    adj_mu_bwd[contact_idx] += g_mu1;
                                                } else {
                                                    adj_mu_fwd[contact_idx] += g_mu1;
                                                }
                                                adj_mu_lat[contact_idx] += g_mu2;
                                            }
                                            ContactActKind::Frictionless => {}
                                        }
                                        if has_torsion && ri + 3 < m {
                                            if let RowActRole::ContactTorsion {
                                                act_idx: at_s,
                                                sliding: false,
                                                ..
                                            } = tape.roles[ri + 3]
                                            {
                                                adj_rhs_eff[ri + 3] -= nu[at_s];
                                            }
                                        }
                                    }
                                }
                                RowActRole::ContactTangent1 { .. }
                                | RowActRole::ContactTangent2 { .. }
                                | RowActRole::ContactTorsion { .. }
                                | RowActRole::Inactive => {}
                            }
                        }
                    }

                    // (4) Pull back d_rhs_eff -> d_rhs_base, d_cfm_eff, d_ja, d_jb, d_delta_v_free.
                    let mut adj_ja = vec![Vec6::ZERO; m];
                    let mut adj_jb = vec![Vec6::ZERO; m];
                    let mut adj_cfm_eff = vec![0.0_f64; m];
                    let adj_rhs_base = adj_rhs_eff;

                    for (ri, row) in tape.rows.iter().enumerate() {
                        let ar = adj_rhs_base[ri];
                        if ar == 0.0 {
                            continue;
                        }
                        adj_cfm_eff[ri] = ar * tape.z[ri];
                        if let Some(la) = row.body_a {
                            adj_ja[ri] += tape.dv_c[la] * ar;
                            let (al, aa) = vec6_lin_ang(row.j_a * ar);
                            adj_ddv_lin[la] += al;
                            adj_ddv_ang[la] += aa;
                        }
                        if let Some(lb) = row.body_b {
                            adj_jb[ri] += tape.dv_c[lb] * ar;
                            let (al, aa) = vec6_lin_ang(row.j_b * ar);
                            adj_ddv_lin[lb] += al;
                            adj_ddv_ang[lb] += aa;
                        }
                    }

                    // Pull back d_delta_v_free -> d_ja, d_jb, d_inv_mass, d_phi_prev.
                    for (ri, row) in tape.rows.iter().enumerate() {
                        let zi = tape.z[ri];
                        if zi == 0.0 {
                            continue;
                        }
                        if let Some(la) = row.body_a {
                            if !wm.is_static[la] {
                                let a_ddv = make_vec6(adj_ddv_lin[la], adj_ddv_ang[la]);
                                adj_ja[ri] += apply_minv_vec6(
                                    wm.inv_mass[la],
                                    tape.inv_i_world[la],
                                    a_ddv,
                                ) * zi;
                            }
                        }
                        if let Some(lb) = row.body_b {
                            if !wm.is_static[lb] {
                                let a_ddv = make_vec6(adj_ddv_lin[lb], adj_ddv_ang[lb]);
                                adj_jb[ri] += apply_minv_vec6(
                                    wm.inv_mass[lb],
                                    tape.inv_i_world[lb],
                                    a_ddv,
                                ) * zi;
                            }
                        }
                    }
                    for i in 0..wm.n_local {
                        if wm.is_static[i] {
                            continue;
                        }
                        let (wc_lin, wc_ang) = vec6_lin_ang(tape.w_c[i]);
                        let minv_wc_ang = tape.inv_i_world[i].mul_vec(wc_ang);
                        adj_inv_mass[i] += adj_ddv_lin[i].dot(wc_lin);
                        adj_phi_prev[i] += minv_wc_ang.cross(adj_ddv_ang[i])
                            - wc_ang.cross(tape.inv_i_world[i].mul_vec(adj_ddv_ang[i]));
                    }

                    // (5) Pull back d_rhs_base, d_ja, d_jb, d_cfm_eff per constraint row.
                    for (ri, row) in tape.rows.iter().enumerate() {
                        let ab = adj_rhs_base[ri];
                        let adj_cfm = adj_cfm_eff[ri];
                        let vfa = row.body_a.map_or(Vec6::ZERO, |la| tape.v_free[la]);
                        let vfb = row.body_b.map_or(Vec6::ZERO, |lb| tape.v_free[lb]);

                        if ab != 0.0 {
                            adj_ja[ri] += vfa * ab;
                            adj_jb[ri] += vfb * ab;
                            if let Some(la) = row.body_a {
                                let (al, aa) = vec6_lin_ang(row.j_a * ab);
                                adj_vf_lin[la] += al;
                                adj_vf_ang[la] += aa;
                            }
                            if let Some(lb) = row.body_b {
                                let (al, aa) = vec6_lin_ang(row.j_b * ab);
                                adj_vf_lin[lb] += al;
                                adj_vf_ang[lb] += aa;
                            }
                        }

                        let (aja_lin, aja_ang) = vec6_lin_ang(adj_ja[ri]);
                        let (ajb_lin, ajb_ang) = vec6_lin_ang(adj_jb[ri]);
                        let adj_bias = ab;

                        match row.meta {
                            RowMeta::JointLin {
                                joint_idx,
                                dir,
                                axis_mode,
                                err_raw,
                                erp_j,
                            } => {
                                let j = &model.joints[joint_idx];
                                let la = row.body_a.expect("joint row has body_a");
                                let lb = row.body_b;
                                let r_a = tape.poses_prev[la].rot.rotate(j.local_anchor_a);
                                let r_b = lb.map_or(Vec3::ZERO, |idx| {
                                    tape.poses_prev[idx].rot.rotate(j.local_anchor_b)
                                });
                                let p_a = tape.poses_prev[la].pos + r_a;
                                let p_b = lb.map_or(j.local_anchor_b, |idx| {
                                    tape.poses_prev[idx].pos + r_b
                                });
                                let delta_p = p_b - p_a;
                                let axis_a = tape.poses_prev[la]
                                    .rot
                                    .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                                    .normalized_or(Vec3::EZ);
                                let bg_active = (erp_j / h * err_raw).abs() < MAX_BAUMGARTE_LIN;
                                let adj_d_err = if bg_active {
                                    adj_bias * (erp_j / h)
                                } else {
                                    0.0
                                };

                                let mut adj_dir = -aja_lin + r_a.cross(aja_ang);
                                let mut adj_dr_a = aja_ang.cross(dir);
                                let mut adj_dr_b = Vec3::ZERO;
                                if lb.is_some() {
                                    adj_dir += ajb_lin - r_b.cross(ajb_ang);
                                    adj_dr_b += dir.cross(ajb_ang);
                                }

                                let mut adj_delta_p = Vec3::ZERO;
                                let mut adj_axis_a = Vec3::ZERO;
                                match axis_mode {
                                    JointLinMode::FixedAxis => {
                                        if (dir.x() - 1.0).abs() < 1e-12 {
                                            adj_delta_p.0[0] += adj_d_err;
                                        } else if (dir.y() - 1.0).abs() < 1e-12 {
                                            adj_delta_p.0[1] += adj_d_err;
                                        } else {
                                            adj_delta_p.0[2] += adj_d_err;
                                        }
                                    }
                                    JointLinMode::PrismaticT1 => {
                                        adj_dir += delta_p * adj_d_err;
                                        adj_delta_p += dir * adj_d_err;
                                        adj_axis_a +=
                                            orthonormal_basis_vjp(axis_a, adj_dir, Vec3::ZERO);
                                    }
                                    JointLinMode::PrismaticT2 => {
                                        adj_dir += delta_p * adj_d_err;
                                        adj_delta_p += dir * adj_d_err;
                                        adj_axis_a +=
                                            orthonormal_basis_vjp(axis_a, Vec3::ZERO, adj_dir);
                                    }
                                    JointLinMode::Distance => {
                                        let dist = delta_p.norm();
                                        if dist > 1e-12 {
                                            let adj_d_dist = adj_d_err - dir.dot(adj_dir) / dist;
                                            adj_delta_p += adj_dir / dist + dir * adj_d_dist;
                                        } else {
                                            adj_delta_p += dir * adj_d_err;
                                        }
                                    }
                                }

                                adj_pos_prev[la] -= adj_delta_p;
                                adj_dr_a -= adj_delta_p;
                                adj_phi_prev[la] += r_a.cross(adj_dr_a) + axis_a.cross(adj_axis_a);
                                if let Some(lb_idx) = lb {
                                    adj_pos_prev[lb_idx] += adj_delta_p;
                                    adj_dr_b += adj_delta_p;
                                    adj_phi_prev[lb_idx] += r_b.cross(adj_dr_b);
                                }
                            }
                            RowMeta::JointAng {
                                joint_idx,
                                dir,
                                axis_mode,
                                err_raw,
                                erp_j,
                            } => {
                                let j = &model.joints[joint_idx];
                                let la = row.body_a.expect("joint row has body_a");
                                let lb = row.body_b;
                                let pose_a = tape.poses_prev[la];
                                let pose_b = lb.map_or(Se3::IDENTITY, |idx| tape.poses_prev[idx]);
                                let q_fa = pose_a.rot.mul(j.local_rot_a.normalized()).normalized();
                                let q_fb = pose_b.rot.mul(j.local_rot_b.normalized()).normalized();
                                let q_rel = q_fb.mul(q_fa.conj()).canonical();
                                let phi_err = q_rel.log();
                                let jli = so3_dexp_inv(phi_err);
                                let axis_a = pose_a
                                    .rot
                                    .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                                    .normalized_or(Vec3::EZ);
                                let axis_b = pose_b
                                    .rot
                                    .rotate(j.local_axis_b.normalized_or(Vec3::EZ))
                                    .normalized_or(Vec3::EZ);
                                let e_align = Quat::from_two_unit_vectors(axis_a, axis_b).log();
                                let bg_active = (erp_j / h * err_raw).abs() < MAX_BAUMGARTE_ANG;
                                let adj_d_err = if bg_active {
                                    adj_bias * (erp_j / h)
                                } else {
                                    0.0
                                };
                                let mut adj_dir = -aja_ang;
                                if lb.is_some() {
                                    adj_dir += ajb_ang;
                                }

                                match axis_mode {
                                    JointAngMode::RevoluteT1 => {
                                        adj_dir += e_align * adj_d_err;
                                        let adj_e = dir * adj_d_err;
                                        let (adj_aw_e, adj_axis_b) =
                                            align_log_vjp(axis_a, axis_b, adj_e);
                                        let adj_axis_a = adj_aw_e
                                            + orthonormal_basis_vjp(axis_a, adj_dir, Vec3::ZERO);
                                        adj_phi_prev[la] += axis_a.cross(adj_axis_a);
                                        if let Some(lb_idx) = lb {
                                            adj_phi_prev[lb_idx] += axis_b.cross(adj_axis_b);
                                        }
                                    }
                                    JointAngMode::RevoluteT2 => {
                                        adj_dir += e_align * adj_d_err;
                                        let adj_e = dir * adj_d_err;
                                        let (adj_aw_e, adj_axis_b) =
                                            align_log_vjp(axis_a, axis_b, adj_e);
                                        let adj_axis_a = adj_aw_e
                                            + orthonormal_basis_vjp(axis_a, Vec3::ZERO, adj_dir);
                                        adj_phi_prev[la] += axis_a.cross(adj_axis_a);
                                        if let Some(lb_idx) = lb {
                                            adj_phi_prev[lb_idx] += axis_b.cross(adj_axis_b);
                                        }
                                    }
                                    JointAngMode::FixedAxis => {
                                        let mut adj_d_phi_err = Vec3::ZERO;
                                        if (dir.x() - 1.0).abs() < 1e-12 {
                                            adj_d_phi_err.0[0] = adj_d_err;
                                        } else if (dir.y() - 1.0).abs() < 1e-12 {
                                            adj_d_phi_err.0[1] = adj_d_err;
                                        } else {
                                            adj_d_phi_err.0[2] = adj_d_err;
                                        }
                                        let adj_diff = jli.transpose().mul_vec(adj_d_phi_err);
                                        adj_phi_prev[la] -= q_rel.inv_rotate(adj_diff);
                                        if let Some(lb_idx) = lb {
                                            adj_phi_prev[lb_idx] += adj_diff;
                                        }
                                    }
                                }
                            }
                            RowMeta::JointLimit {
                                joint_idx,
                                is_revolute,
                                coord,
                                limit_val,
                                is_lower,
                                erp_j,
                                max_bias,
                            } => {
                                let raw_bg = erp_j / h * (coord - limit_val);
                                let bg_active = if is_lower {
                                    raw_bg > -max_bias && raw_bg < 0.0
                                } else {
                                    raw_bg < max_bias && raw_bg > 0.0
                                };
                                let adj_d_coord = if bg_active {
                                    adj_bias * (erp_j / h)
                                } else {
                                    0.0
                                };
                                let j = &model.joints[joint_idx];
                                let la = row.body_a.expect("limit row has body_a");
                                let lb = row.body_b;
                                let pose_a = tape.poses_prev[la];
                                let pose_b = lb.map_or(Se3::IDENTITY, |idx| tape.poses_prev[idx]);
                                let a_w = pose_a
                                    .rot
                                    .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                                    .normalized_or(Vec3::EZ);
                                if is_revolute {
                                    let q_fa =
                                        pose_a.rot.mul(j.local_rot_a.normalized()).normalized();
                                    let q_fb =
                                        pose_b.rot.mul(j.local_rot_b.normalized()).normalized();
                                    let mut adj_aw_j = -aja_ang;
                                    if lb.is_some() {
                                        adj_aw_j += ajb_ang;
                                    }
                                    let (adj_aw_c, adj_dpa, adj_dpb) =
                                        revolute_angle_vjp(q_fa, q_fb, a_w, adj_d_coord);
                                    adj_phi_prev[la] += a_w.cross(adj_aw_j + adj_aw_c) + adj_dpa;
                                    if let Some(lb_idx) = lb {
                                        adj_phi_prev[lb_idx] += adj_dpb;
                                    }
                                } else {
                                    let r_a = pose_a.rot.rotate(j.local_anchor_a);
                                    let r_b = lb.map_or(Vec3::ZERO, |_| {
                                        pose_b.rot.rotate(j.local_anchor_b)
                                    });
                                    let delta_p = (pose_b.pos + r_b) - (pose_a.pos + r_a);
                                    let mut adj_aw =
                                        -aja_lin + r_a.cross(aja_ang) + delta_p * adj_d_coord;
                                    let mut adj_dr_a = aja_ang.cross(a_w);
                                    let mut adj_dr_b = Vec3::ZERO;
                                    if lb.is_some() {
                                        adj_aw += ajb_lin - r_b.cross(ajb_ang);
                                        adj_dr_b += a_w.cross(ajb_ang);
                                    }
                                    let adj_dp = a_w * adj_d_coord;
                                    adj_pos_prev[la] -= adj_dp;
                                    adj_dr_a -= adj_dp;
                                    adj_phi_prev[la] += r_a.cross(adj_dr_a) + a_w.cross(adj_aw);
                                    if let Some(lb_idx) = lb {
                                        adj_pos_prev[lb_idx] += adj_dp;
                                        adj_dr_b += adj_dp;
                                        adj_phi_prev[lb_idx] += r_b.cross(adj_dr_b);
                                    }
                                }
                            }
                            RowMeta::JointMotor {
                                joint_idx,
                                is_revolute,
                                coord,
                                q_des,
                                qd_des,
                                kp,
                                kd,
                            } => {
                                let has_pd = kp > 0.0 || kd > 0.0;
                                let k_eff = kd + h * kp;
                                let lj = joint_idx - wm.j_start;
                                let mut adj_d_coord = 0.0_f64;
                                if has_pd && k_eff > 0.0 {
                                    let ke2 = k_eff * k_eff;
                                    let err_term = (q_des - coord) - h * qd_des;
                                    adj_d_coord = adj_bias * (kp / k_eff);
                                    adj_q_des[lj] += adj_bias * (-kp / k_eff);
                                    adj_kp[lj] += adj_bias * (-kd * err_term / ke2)
                                        + adj_cfm * (-1.0 / ke2);
                                    adj_kd[lj] += adj_bias * (kp * err_term / ke2)
                                        + adj_cfm * (-1.0 / (h * ke2));
                                }
                                let j = &model.joints[joint_idx];
                                let la = row.body_a.expect("motor row has body_a");
                                let lb = row.body_b;
                                let pose_a = tape.poses_prev[la];
                                let pose_b = lb.map_or(Se3::IDENTITY, |idx| tape.poses_prev[idx]);
                                let a_w = pose_a
                                    .rot
                                    .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                                    .normalized_or(Vec3::EZ);
                                if is_revolute {
                                    let q_fa =
                                        pose_a.rot.mul(j.local_rot_a.normalized()).normalized();
                                    let q_fb =
                                        pose_b.rot.mul(j.local_rot_b.normalized()).normalized();
                                    let mut adj_aw_j = -aja_ang;
                                    if lb.is_some() {
                                        adj_aw_j += ajb_ang;
                                    }
                                    let (adj_aw_c, adj_dpa, adj_dpb) =
                                        revolute_angle_vjp(q_fa, q_fb, a_w, adj_d_coord);
                                    adj_phi_prev[la] += a_w.cross(adj_aw_j + adj_aw_c) + adj_dpa;
                                    if let Some(lb_idx) = lb {
                                        adj_phi_prev[lb_idx] += adj_dpb;
                                    }
                                } else {
                                    let r_a = pose_a.rot.rotate(j.local_anchor_a);
                                    let r_b = lb.map_or(Vec3::ZERO, |_| {
                                        pose_b.rot.rotate(j.local_anchor_b)
                                    });
                                    let delta_p = (pose_b.pos + r_b) - (pose_a.pos + r_a);
                                    let mut adj_aw =
                                        -aja_lin + r_a.cross(aja_ang) + delta_p * adj_d_coord;
                                    let mut adj_dr_a = aja_ang.cross(a_w);
                                    let mut adj_dr_b = Vec3::ZERO;
                                    if lb.is_some() {
                                        adj_aw += ajb_lin - r_b.cross(ajb_ang);
                                        adj_dr_b += a_w.cross(ajb_ang);
                                    }
                                    let adj_dp = a_w * adj_d_coord;
                                    adj_pos_prev[la] -= adj_dp;
                                    adj_dr_a -= adj_dp;
                                    adj_phi_prev[la] += r_a.cross(adj_dr_a) + a_w.cross(adj_aw);
                                    if let Some(lb_idx) = lb {
                                        adj_pos_prev[lb_idx] += adj_dp;
                                        adj_dr_b += adj_dp;
                                        adj_phi_prev[lb_idx] += r_b.cross(adj_dr_b);
                                    }
                                }
                            }
                            RowMeta::ContactNormal {
                                contact_idx,
                                pen,
                                baumgarte_active,
                                bounce_active,
                                restitution,
                                erp_eff,
                                derp_dpen,
                                dcfm_dpen,
                                dcfm_dwii,
                            } => {
                                let cc = &contact_cache[contact_idx];
                                let mut aja_cur = adj_ja[ri];
                                let mut ajb_cur = adj_jb[ri];
                                if pen >= 0.0 && dcfm_dwii != 0.0 {
                                    let adj_w_ii = adj_cfm * dcfm_dwii;
                                    if let Some(la) = cc.local_a {
                                        if !wm.is_static[la] {
                                            let (jl, ja) = vec6_lin_ang(row.j_a);
                                            let minv_ja = apply_minv_vec6(
                                                wm.inv_mass[la],
                                                tape.inv_i_world[la],
                                                row.j_a,
                                            );
                                            adj_inv_mass[la] += adj_w_ii * jl.norm_sq();
                                            aja_cur += minv_ja * (2.0 * adj_w_ii);
                                            adj_phi_prev[la] +=
                                                minv_ja.ang().cross(ja) * (2.0 * adj_w_ii);
                                        }
                                    }
                                    if let Some(lb) = cc.local_b {
                                        if !wm.is_static[lb] {
                                            let (jl, ja) = vec6_lin_ang(row.j_b);
                                            let minv_jb = apply_minv_vec6(
                                                wm.inv_mass[lb],
                                                tape.inv_i_world[lb],
                                                row.j_b,
                                            );
                                            adj_inv_mass[lb] += adj_w_ii * jl.norm_sq();
                                            ajb_cur += minv_jb * (2.0 * adj_w_ii);
                                            adj_phi_prev[lb] +=
                                                minv_jb.ang().cross(ja) * (2.0 * adj_w_ii);
                                        }
                                    }
                                }
                                let (aja_l, aja_a) = vec6_lin_ang(aja_cur);
                                let (ajb_l, ajb_a) = vec6_lin_ang(ajb_cur);
                                let p_a_c = cc.local_a.map_or(cc.world_pt_init, |la| {
                                    tape.poses_prev[la].transform_point(cc.r_a_local)
                                });
                                let p_b_c = cc.local_b.map_or(cc.world_pt_init, |lb| {
                                    tape.poses_prev[lb].transform_point(cc.r_b_local)
                                });
                                let r_a = cc.local_a.map_or(Vec3::ZERO, |la| {
                                    p_a_c - tape.poses_prev[la].pos
                                });
                                let r_b = cc.local_b.map_or(Vec3::ZERO, |lb| {
                                    p_b_c - tape.poses_prev[lb].pos
                                });
                                let mut aja_ang_tot = aja_a;
                                let mut ajb_ang_tot = ajb_a;
                                let mut adj_d_pen = 0.0_f64;

                                if pen >= 0.0 {
                                    adj_d_pen += adj_cfm * dcfm_dpen;
                                    if bounce_active {
                                        let g = adj_bias * restitution;
                                        let vca = cc
                                            .local_a
                                            .map_or(Vec6::ZERO, |la| tape.vels_prev[la]);
                                        let vcb = cc
                                            .local_b
                                            .map_or(Vec6::ZERO, |lb| tape.vels_prev[lb]);
                                        aja_ang_tot += (vca * g).ang();
                                        ajb_ang_tot += (vcb * g).ang();
                                        if let Some(la) = cc.local_a {
                                            let (al, aa) = vec6_lin_ang(row.j_a * g);
                                            adj_v_prev_lin[la] += al;
                                            adj_v_prev_ang[la] += aa;
                                        }
                                        if let Some(lb) = cc.local_b {
                                            let (al, aa) = vec6_lin_ang(row.j_b * g);
                                            adj_v_prev_lin[lb] += al;
                                            adj_v_prev_ang[lb] += aa;
                                        }
                                    } else if baumgarte_active {
                                        adj_d_pen -= adj_bias * ((erp_eff + pen * derp_dpen) / h);
                                    }
                                } else {
                                    adj_d_pen = -adj_bias / h;
                                }

                                adj_pen_init[contact_idx] += adj_d_pen;
                                adj_normal[contact_idx] -= (p_b_c - p_a_c) * adj_d_pen;

                                if let Some(la) = cc.local_a {
                                    let adj_dp_a_c = cc.normal * adj_d_pen;
                                    let adj_dr_a = aja_ang_tot.cross(cc.normal) + adj_dp_a_c;
                                    adj_pos_prev[la] += adj_dp_a_c;
                                    adj_phi_prev[la] += r_a.cross(adj_dr_a);
                                    adj_r_a_local[contact_idx] +=
                                        tape.poses_prev[la].rot.inv_rotate(adj_dr_a);
                                    adj_normal[contact_idx] += -aja_l + r_a.cross(aja_ang_tot);
                                } else {
                                    adj_world_pt_init[contact_idx] += cc.normal * adj_d_pen;
                                }
                                if let Some(lb) = cc.local_b {
                                    let adj_dp_b_c = -cc.normal * adj_d_pen;
                                    let adj_dr_b = cc.normal.cross(ajb_ang_tot) + adj_dp_b_c;
                                    adj_pos_prev[lb] += adj_dp_b_c;
                                    adj_phi_prev[lb] += r_b.cross(adj_dr_b);
                                    adj_r_b_local[contact_idx] +=
                                        tape.poses_prev[lb].rot.inv_rotate(adj_dr_b);
                                    adj_normal[contact_idx] += ajb_l - r_b.cross(ajb_ang_tot);
                                } else {
                                    adj_world_pt_init[contact_idx] -= cc.normal * adj_d_pen;
                                }
                            }
                            RowMeta::ContactTangent { contact_idx, is_t2 } => {
                                let cc = &contact_cache[contact_idx];
                                let t_vec = if is_t2 { cc.t2 } else { cc.t1 };
                                let adj_t = if is_t2 {
                                    &mut adj_t2[contact_idx]
                                } else {
                                    &mut adj_t1[contact_idx]
                                };
                                if let Some(la) = cc.local_a {
                                    let r_a = tape.poses_prev[la].rot.rotate(cc.r_a_local);
                                    let adj_dr_a = aja_ang.cross(t_vec);
                                    adj_phi_prev[la] += r_a.cross(adj_dr_a);
                                    adj_r_a_local[contact_idx] +=
                                        tape.poses_prev[la].rot.inv_rotate(adj_dr_a);
                                    *adj_t += -aja_lin + r_a.cross(aja_ang);
                                }
                                if let Some(lb) = cc.local_b {
                                    let r_b = tape.poses_prev[lb].rot.rotate(cc.r_b_local);
                                    let adj_dr_b = t_vec.cross(ajb_ang);
                                    adj_phi_prev[lb] += r_b.cross(adj_dr_b);
                                    adj_r_b_local[contact_idx] +=
                                        tape.poses_prev[lb].rot.inv_rotate(adj_dr_b);
                                    *adj_t += ajb_lin - r_b.cross(ajb_ang);
                                }
                            }
                            RowMeta::ContactTorsion { contact_idx } => {
                                let cc = &contact_cache[contact_idx];
                                if cc.local_a.is_some() {
                                    adj_normal[contact_idx] -= aja_ang;
                                }
                                if cc.local_b.is_some() {
                                    adj_normal[contact_idx] += ajb_ang;
                                }
                            }
                        }
                    }
                }

                // (6) Pull back unconstrained free velocity.
                let mut adj_ff_lin = vec![Vec3::ZERO; wm.n_local];
                let mut adj_ff_ang = vec![Vec3::ZERO; wm.n_local];

                for i in 0..wm.n_local {
                    if wm.is_static[i] {
                        continue;
                    }
                    let q = tape.poses_prev[i].rot.normalized();
                    let (f_ext, tau_ext) = vec6_lin_ang(tape.tot_wrench[i]);
                    let (_, wn) = vec6_lin_ang(tape.vels_prev[i]);
                    let i_b = wm.i_body_vec[i];
                    let mul_ib =
                        |v: Vec3| Vec3::new(i_b.x() * v.x(), i_b.y() * v.y(), i_b.z() * v.z());

                    let g_l = adj_vf_lin[i] * wm.lin_damp[i];
                    adj_v_prev_lin[i] += g_l;
                    let adj_f_tot = g_l * (wm.inv_mass[i] * h);
                    adj_ff_lin[i] += adj_f_tot;
                    adj_ext_lin[i] += adj_f_tot;
                    adj_inv_mass[i] += g_l.dot(f_ext) * h;

                    let g_a = adj_vf_ang[i] * wm.ang_damp[i];
                    if scfg.use_gyroscopic {
                        let qw1 = q.rotate(tape.gyro_w1b[i]);
                        let wm_g = tape.gyro_wm[i];
                        let lm = mul_ib(wm_g);
                        adj_phi_prev[i] += qw1.cross(g_a);
                        let adj_dw1_b = q.inv_rotate(g_a);
                        let adj_rhs_g = tape.gyro_jinv[i].transpose().mul_vec(adj_dw1_b);
                        let adj_dtau_b = adj_rhs_g * h;
                        let adj_dw0_b = mul_ib(adj_rhs_g)
                            - (mul_ib(adj_rhs_g.cross(wm_g)) + lm.cross(adj_rhs_g)) * (0.5 * h);
                        let adj_u_w = q.rotate(adj_dw0_b);
                        let adj_u_tau = q.rotate(adj_dtau_b);
                        adj_v_prev_ang[i] += adj_u_w;
                        adj_phi_prev[i] -= wn.cross(adj_u_w);
                        adj_ff_ang[i] += adj_u_tau;
                        adj_ext_ang[i] += adj_u_tau;
                        adj_phi_prev[i] -= tau_ext.cross(adj_u_tau);
                    } else {
                        let inv_iw_tau = tape.inv_i_world[i].mul_vec(tau_ext);
                        adj_v_prev_ang[i] += g_a;
                        let adj_dit = g_a * h;
                        adj_phi_prev[i] += inv_iw_tau.cross(adj_dit);
                        let adj_u_tau = tape.inv_i_world[i].mul_vec(adj_dit);
                        adj_ff_ang[i] += adj_u_tau;
                        adj_ext_ang[i] += adj_u_tau;
                        adj_phi_prev[i] -= tau_ext.cross(adj_u_tau);
                    }
                }

                // (7) Pull back feedforward joint wrenches.
                for j_idx in wm.j_start..wm.j_end {
                    let tau_ff = ctrl.joint_torque_ff.get(j_idx).copied().unwrap_or(0.0);
                    if !tau_ff.is_finite() || tau_ff == 0.0 {
                        continue;
                    }
                    let j = &model.joints[j_idx];
                    if j.body_a < wm.b_start || j.body_a >= wm.b_end {
                        continue;
                    }
                    let la = j.body_a - wm.b_start;
                    let lb = j
                        .body_b
                        .filter(|&gb| gb >= wm.b_start && gb < wm.b_end && gb != j.body_a)
                        .map(|gb| gb - wm.b_start);
                    let axis = tape.poses_prev[la]
                        .rot
                        .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                        .normalized_or(Vec3::EZ);
                    match j.kind {
                        NewtonJointKind::Revolute => {
                            let adj_d_torque =
                                -adj_ff_ang[la] + lb.map_or(Vec3::ZERO, |lb_idx| adj_ff_ang[lb_idx]);
                            adj_phi_prev[la] += axis.cross(adj_d_torque * tau_ff);
                        }
                        NewtonJointKind::Prismatic => {
                            let force = axis * tau_ff;
                            let r_a = tape.poses_prev[la].rot.rotate(j.local_anchor_a);
                            let mut adj_d_force = -adj_ff_lin[la] + r_a.cross(adj_ff_ang[la]);
                            let adj_dr_a = adj_ff_ang[la].cross(force);
                            adj_phi_prev[la] += r_a.cross(adj_dr_a);
                            if let Some(lb_idx) = lb {
                                let r_b = tape.poses_prev[lb_idx].rot.rotate(j.local_anchor_b);
                                adj_d_force += adj_ff_lin[lb_idx] - r_b.cross(adj_ff_ang[lb_idx]);
                                let adj_dr_b = force.cross(adj_ff_ang[lb_idx]);
                                adj_phi_prev[lb_idx] += r_b.cross(adj_dr_b);
                            }
                            adj_phi_prev[la] += axis.cross(adj_d_force * tau_ff);
                        }
                        _ => {}
                    }
                }

                // Carry state adjoints back to the start of this substep.
                for i in 0..wm.n_local {
                    if wm.is_static[i] {
                        adj_pos[i] = Vec3::ZERO;
                        adj_phi[i] = Vec3::ZERO;
                        adj_vel_lin[i] = Vec3::ZERO;
                        adj_vel_ang[i] = Vec3::ZERO;
                    } else {
                        adj_pos[i] = adj_pos_prev[i];
                        adj_phi[i] = adj_phi_prev[i];
                        adj_vel_lin[i] = adj_v_prev_lin[i];
                        adj_vel_ang[i] = adj_v_prev_ang[i];
                    }
                }
            }

            // Pull back step-start contact geometry & rotating `friction_axis_local` into
            // `adj_pos`/`adj_phi` at the start of `step_idx`.
            if !contact_cache.is_empty() {
                let poses_step0 = &world_tapes[world_id][step_idx * scfg.substeps].poses_prev;
                for (ci, cc) in contact_cache.iter().enumerate() {
                    let n = cc.normal;
                    let mut adj_n = adj_normal[ci];
                    if let Some(ax_loc) = cc.fric_axis_local {
                        let owner = if cc.fric_owner_is_b {
                            cc.local_b
                        } else {
                            cc.local_a
                        };
                        if let Some(lo) = owner {
                            if !wm.is_static[lo] {
                                let hint_w = poses_step0[lo].rot.rotate(ax_loc);
                                let proj = hint_w - n * n.dot(hint_w);
                                let p_norm = proj.norm();
                                if p_norm > 1e-6 {
                                    let adj_t1_tot = adj_t1[ci] + adj_t2[ci].cross(n);
                                    let adj_proj =
                                        (adj_t1_tot - cc.t1 * cc.t1.dot(adj_t1_tot)) / p_norm;
                                    let adj_hint_w = adj_proj - n * n.dot(adj_proj);
                                    adj_phi[lo] += hint_w.cross(adj_hint_w);
                                    adj_n += cc.t1.cross(adj_t2[ci])
                                        - adj_proj * n.dot(hint_w)
                                        - hint_w * n.dot(adj_proj);
                                }
                            }
                        }
                    } else {
                        adj_n += orthonormal_basis_vjp(n, adj_t1[ci], adj_t2[ci]);
                    }

                    let mut adj_pt = adj_world_pt_init[ci];
                    if let Some(la) = cc.local_a {
                        if !wm.is_static[la] {
                            let u_a = poses_step0[la].rot.rotate(cc.r_a_local);
                            let adj_u_a = poses_step0[la].rot.rotate(adj_r_a_local[ci]);
                            adj_pt += adj_u_a;
                            adj_pos[la] -= adj_u_a;
                            adj_phi[la] += adj_u_a.cross(u_a);
                        }
                    }
                    if let Some(lb) = cc.local_b {
                        if !wm.is_static[lb] {
                            let u_b = poses_step0[lb].rot.rotate(cc.r_b_local);
                            let adj_u_b = poses_step0[lb].rot.rotate(adj_r_b_local[ci]);
                            adj_pt += adj_u_b;
                            adj_pos[lb] -= adj_u_b;
                            adj_phi[lb] += adj_u_b.cross(u_b);
                        }
                    }

                    if cc.is_sphere_b && (cc.is_plane_a || cc.is_sdf_a) {
                        if let Some(lb) = cc.local_b {
                            if !wm.is_static[lb] {
                                let k = if cc.is_sdf_a { 1.0 } else { 0.5 };
                                let adj_c = adj_pt - n * (k * n.dot(adj_pt) + adj_pen_init[ci]);
                                adj_pos[lb] += adj_c;
                                let off_b = poses_step0[lb].rot.rotate(cc.local_pos_b);
                                adj_phi[lb] += off_b.cross(adj_c);
                            }
                        }
                    } else if cc.is_sphere_a && cc.is_plane_b {
                        if let Some(la) = cc.local_a {
                            if !wm.is_static[la] {
                                let adj_c = adj_pt - n * (0.5 * n.dot(adj_pt) - adj_pen_init[ci]);
                                adj_pos[la] += adj_c;
                                let off_a = poses_step0[la].rot.rotate(cc.local_pos_a);
                                adj_phi[la] += off_a.cross(adj_c);
                            }
                        }
                    } else if cc.is_sphere_a && cc.is_sphere_b {
                        if let (Some(la), Some(lb)) = (cc.local_a, cc.local_b) {
                            let off_a = poses_step0[la].rot.rotate(cc.local_pos_a);
                            let off_b = poses_step0[lb].rot.rotate(cc.local_pos_b);
                            let d = (poses_step0[lb].pos + off_b) - (poses_step0[la].pos + off_a);
                            let dist = d.norm();
                            if dist > 1e-12 {
                                let adj_n_tot =
                                    adj_n + adj_pt * (0.5 * (cc.radius_a - cc.radius_b));
                                let adj_d = (adj_n_tot - n * n.dot(adj_n_tot)) / dist
                                    - n * adj_pen_init[ci];
                                let adj_ca = adj_pt * 0.5 - adj_d;
                                let adj_cb = adj_pt * 0.5 + adj_d;
                                if !wm.is_static[la] {
                                    adj_pos[la] += adj_ca;
                                    adj_phi[la] += off_a.cross(adj_ca);
                                }
                                if !wm.is_static[lb] {
                                    adj_pos[lb] += adj_cb;
                                    adj_phi[lb] += off_b.cross(adj_cb);
                                }
                            }
                        }
                    } else if cc.local_a.is_none() && (cc.is_plane_a || cc.is_sdf_a) {
                        if let Some(lb) = cc.local_b {
                            if !wm.is_static[lb] {
                                let k = if cc.is_sdf_a { 1.0 } else { 0.5 };
                                let w_surf = cc.world_pt_init - n * (k * cc.penetration_init);
                                let adj_w = adj_pt - n * (k * n.dot(adj_pt) + adj_pen_init[ci]);
                                adj_pos[lb] += adj_w;
                                adj_phi[lb] += (w_surf - poses_step0[lb].pos).cross(adj_w);
                            }
                        }
                    } else if cc.local_b.is_none() && cc.is_plane_b {
                        if let Some(la) = cc.local_a {
                            if !wm.is_static[la] {
                                let w_surf = cc.world_pt_init + n * (0.5 * cc.penetration_init);
                                let adj_w = adj_pt - n * (0.5 * n.dot(adj_pt) - adj_pen_init[ci]);
                                adj_pos[la] += adj_w;
                                adj_phi[la] += (w_surf - poses_step0[la].pos).cross(adj_w);
                            }
                        }
                    }
                }
            }

            // Flush per-step friction parameter adjoints and control sensitivities.
            for (p, param) in params.iter().enumerate() {
                if matches!(
                    param,
                    NewtonDiffParam::MaterialMuFwd { .. }
                        | NewtonDiffParam::MaterialMuBwd { .. }
                        | NewtonDiffParam::MaterialMuLat { .. }
                ) {
                    for (ci, cc) in contact_cache.iter().enumerate() {
                        let (df, db, dl) = contact_mu_derivs(model, cc, param);
                        if df != 0.0 || db != 0.0 || dl != 0.0 {
                            d_params[p] +=
                                adj_mu_fwd[ci] * df + adj_mu_bwd[ci] * db + adj_mu_lat[ci] * dl;
                        }
                    }
                }
            }
            for lj in 0..n_wj {
                d_joint_target_pos[step_idx][wm.j_start + lj] += adj_q_des[lj];
            }
            for i in 0..wm.n_local {
                d_body_wrench_ext[step_idx][wm.b_start + i] +=
                    make_vec6(adj_ext_lin[i], adj_ext_ang[i]);
            }
        }

        // Flush per-world mass and joint motor parameter adjoints.
        for (p, param) in params.iter().enumerate() {
            match *param {
                NewtonDiffParam::BodyMass { body_id } => {
                    if body_id >= wm.b_start && body_id < wm.b_end {
                        let li = body_id - wm.b_start;
                        if !wm.is_static[li] {
                            let m_b = model.bodies[body_id].mass;
                            d_params[p] += adj_inv_mass[li] * (-1.0 / (m_b * m_b));
                        }
                    }
                }
                NewtonDiffParam::JointMotorKp { joint_id } => {
                    if joint_id >= wm.j_start && joint_id < wm.j_end {
                        d_params[p] += adj_kp[joint_id - wm.j_start];
                    }
                }
                NewtonDiffParam::JointMotorKd { joint_id } => {
                    if joint_id >= wm.j_start && joint_id < wm.j_end {
                        d_params[p] += adj_kd[joint_id - wm.j_start];
                    }
                }
                _ => {}
            }
        }

        for i in 0..wm.n_local {
            let gb = wm.b_start + i;
            d_init_pos[gb] = adj_pos[i];
            d_init_vel[gb] = make_vec6(adj_vel_lin[i], adj_vel_ang[i]);
        }
    }

    Ok(NewtonKaminoVjpResult {
        loss,
        d_params,
        d_joint_target_pos,
        d_body_wrench_ext,
        d_init_pos,
        d_init_vel,
        active_contacts_last_step,
        active_motors_last_step,
    })
}

// ============================================================================
// Rayon-Parallel Central FP64 Finite-Difference Gradients
// ============================================================================

/// Compute `(base_loss, grads)` across any solver configuration in `solver_spec`
/// using Rayon-parallel central FP64 finite differences.
///
/// Step size is `h = (rel_eps * val.abs().max(1.0)).max(1e-7)`, clamped cleanly
/// inside each parameter's valid domain (`val - h > 0` for strictly positive
/// parameters). At exact zero boundaries of non-negative parameters, a one-sided
/// forward difference is used.
fn plan_fd_probe(
    model: &NewtonModel,
    param: &NewtonDiffParam,
    val: f64,
    rel_eps: f64,
    bound_opt: Option<(f64, f64)>,
) -> Result<(f64, i8), String> {
    let h_raw = (rel_eps * val.abs().max(1.0)).max(1e-7);
    let strictly_pos = param_is_strictly_positive(model, param);
    let (dom_lo, dom_hi) = match *param {
        NewtonDiffParam::MpmFrictionAngleDeg { .. } => (0.0, 89.9),
        _ if strictly_pos => (0.0, f64::INFINITY),
        _ => (0.0, f64::INFINITY),
    };
    let (lo_eff, hi_eff) = match bound_opt {
        Some((b_lo, b_hi)) => (b_lo.max(dom_lo), b_hi.min(dom_hi)),
        None => (dom_lo, dom_hi),
    };
    if strictly_pos && val <= 0.0 && bound_opt.is_none() {
        return Err(format!(
            "compute_newton_grad: strictly positive parameter {param:?} has value {val}"
        ));
    }
    let scale = val.abs().max(1.0);
    let dist_lo = (val - lo_eff).max(0.0);
    let dist_hi = if hi_eff.is_finite() {
        (hi_eff - val).max(0.0)
    } else {
        f64::INFINITY
    };
    let at_lo = dist_lo <= 1e-12 * scale;
    let at_hi = hi_eff.is_finite() && dist_hi <= 1e-12 * scale;
    if at_lo && at_hi {
        return Ok((0.0, 2)); // pinned constant interval
    }
    if at_lo {
        let h_max = if dist_hi.is_finite() { 0.5 * dist_hi } else { h_raw };
        let h = h_raw.min(h_max);
        return Ok((h.max(1e-12_f64.min(dist_hi)), 1));
    }
    if at_hi {
        let mut h = h_raw.min(0.5 * dist_lo);
        if strictly_pos && lo_eff <= 0.0 {
            h = h.min(0.49 * val);
        }
        return Ok((h.max(1e-12_f64.min(dist_lo)), -1));
    }
    let mut h = h_raw.min(0.99 * dist_lo);
    if dist_hi.is_finite() {
        h = h.min(0.99 * dist_hi);
    }
    if strictly_pos && lo_eff <= 0.0 {
        h = h.min(0.49 * val);
    }
    if !h.is_finite() || h <= 0.0 {
        return Err(format!("compute_newton_grad: degenerate FD step for {param:?} at {val} in [{lo_eff}, {hi_eff}]"));
    }
    Ok((h, 0))
}

#[allow(clippy::too_many_arguments)]
pub fn compute_newton_trajectory_grad(
    model: &NewtonModel,
    init_state: &NewtonState,
    controls: &[NewtonControl],
    solver_spec: &NewtonSolverSpec,
    params: &[NewtonDiffParam],
    loss_spec: &NewtonTrajectoryLoss,
    dt: f64,
    steps: usize,
    rel_eps: f64,
) -> Result<(f64, Vec<f64>), String> {
    compute_newton_trajectory_grad_bounded(
        model,
        init_state,
        controls,
        solver_spec,
        params,
        loss_spec,
        dt,
        steps,
        rel_eps,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_newton_trajectory_grad_bounded(
    model: &NewtonModel,
    init_state: &NewtonState,
    controls: &[NewtonControl],
    solver_spec: &NewtonSolverSpec,
    params: &[NewtonDiffParam],
    loss_spec: &NewtonTrajectoryLoss,
    dt: f64,
    steps: usize,
    rel_eps: f64,
    bounds: Option<&[(f64, f64)]>,
) -> Result<(f64, Vec<f64>), String> {
    if !rel_eps.is_finite() || rel_eps <= 0.0 {
        return Err(format!(
            "compute_newton_trajectory_grad requires finite rel_eps > 0, got {rel_eps}"
        ));
    }
    let base_state = rollout_newton(model, init_state, controls, solver_spec, dt, steps)?;
    let base_loss = loss_spec.evaluate(&base_state, model);
    if !base_loss.is_finite() {
        return Err("compute_newton_trajectory_grad: non-finite base loss".to_string());
    }
    if params.is_empty() {
        return Ok((base_loss, Vec::new()));
    }

    struct FdPlan {
        param_idx: usize,
        val: f64,
        h: f64,
        mode: i8, // 0=central, 1=forward, -1=backward, 2=pinned
    }

    let mut plans = Vec::with_capacity(params.len());
    for (idx, param) in params.iter().enumerate() {
        let val = get_newton_param(model, param)?;
        let b_opt = bounds.and_then(|bs| bs.get(idx).copied());
        let (h, mode) = plan_fd_probe(model, param, val, rel_eps, b_opt)?;
        plans.push(FdPlan {
            param_idx: idx,
            val,
            h,
            mode,
        });
    }

    // Parallelize individual (+h, -h) rollouts so even single-parameter fits use multiple cores.
    let mut tasks = Vec::with_capacity(plans.len() * 2);
    for (pi, plan) in plans.iter().enumerate() {
        if plan.mode == 0 || plan.mode == 1 {
            tasks.push((pi, true, plan.val + plan.h));
        }
        if plan.mode == 0 || plan.mode == -1 {
            tasks.push((pi, false, plan.val - plan.h));
        }
    }

    let evals: Vec<(usize, bool, f64)> = tasks
        .into_par_iter()
        .map(|(pi, is_plus, perturbed_val)| {
            let mut m = model.clone();
            set_newton_param(&mut m, &params[plans[pi].param_idx], perturbed_val)?;
            let st = rollout_newton(&m, init_state, controls, solver_spec, dt, steps)?;
            let l = loss_spec.evaluate(&st, &m);
            if !l.is_finite() {
                return Err(format!(
                    "compute_newton_trajectory_grad: non-finite perturbed loss for {:?}",
                    params[plans[pi].param_idx]
                ));
            }
            Ok((pi, is_plus, l))
        })
        .collect::<Result<Vec<_>, String>>()?;

    let mut l_plus = vec![base_loss; plans.len()];
    let mut l_minus = vec![base_loss; plans.len()];
    for (pi, is_plus, l) in evals {
        if is_plus {
            l_plus[pi] = l;
        } else {
            l_minus[pi] = l;
        }
    }

    let mut grads = vec![0.0_f64; params.len()];
    for (pi, plan) in plans.iter().enumerate() {
        grads[plan.param_idx] = match plan.mode {
            1 => (l_plus[pi] - base_loss) / plan.h,
            -1 => (base_loss - l_minus[pi]) / plan.h,
            0 => (l_plus[pi] - l_minus[pi]) / (2.0 * plan.h),
            _ => 0.0,
        };
    }

    Ok((base_loss, grads))
}

// ============================================================================
// Projected Adam System Identification Optimizer
// ============================================================================

/// Configuration for [`NewtonSysIdOptimizer::fit`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct NewtonSysIdConfig {
    /// Adam learning rate in optimization coordinates (`u` or `log(theta)`).
    pub lr: f64,
    /// Maximum optimizer iterations.
    pub max_iters: usize,
    /// Exponential decay factor for first-moment estimate.
    pub beta1: f64,
    /// Exponential decay factor for second-moment estimate.
    pub beta2: f64,
    /// Numerical denominator stabilizer for Adam.
    pub eps: f64,
    /// Relative central finite-difference step size passed to [`compute_newton_trajectory_grad`].
    pub fd_eps: f64,
    /// Optional per-parameter `[min, max]` box bounds in physical `theta` space.
    pub param_bounds: Vec<(f64, f64)>,
    /// Elementwise gradient clip magnitude in optimization coordinates.
    pub grad_clip: f64,
    /// Loss threshold triggering early convergence termination.
    pub tol_loss: f64,
    /// Optimize in `log(theta)` coordinates for scale invariance across orders of magnitude.
    pub use_log_space: bool,
}

impl Default for NewtonSysIdConfig {
    fn default() -> Self {
        Self {
            lr: 0.1,
            max_iters: 30,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            fd_eps: 1e-4,
            param_bounds: Vec::new(),
            grad_clip: 1e6,
            tol_loss: 1e-10,
            use_log_space: true,
        }
    }
}

/// Summary returned by [`NewtonSysIdOptimizer::fit`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NewtonSysIdResult {
    /// Tracking loss before the first optimization step.
    pub initial_loss: f64,
    /// Final tracking loss achieved at termination.
    pub final_loss: f64,
    /// Recovered parameter values aligned with `params`.
    pub recovered_params: Vec<f64>,
    /// Loss trace starting at `initial_loss` with length `iters_run + 1`.
    pub loss_history: Vec<f64>,
    /// Number of optimization iterations completed.
    pub iters_run: usize,
    /// Whether the optimizer satisfied convergence criteria.
    pub converged: bool,
}

/// Projected Adam system identification optimizer with backtracking line search.
pub struct NewtonSysIdOptimizer;

impl NewtonSysIdOptimizer {
    /// Recover physical `params` inside `base_model` to minimize `targets` over
    /// a `steps`-step rollout of duration `dt` per step.
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        base_model: &NewtonModel,
        init_state: &NewtonState,
        controls: &[NewtonControl],
        solver_spec: &NewtonSolverSpec,
        params: &[NewtonDiffParam],
        targets: &NewtonTrajectoryLoss,
        dt: f64,
        steps: usize,
        cfg: &NewtonSysIdConfig,
    ) -> Result<NewtonSysIdResult, String> {
        let eval_loss = |m: &NewtonModel| -> Result<f64, String> {
            let st = rollout_newton(m, init_state, controls, solver_spec, dt, steps)?;
            Ok(targets.evaluate(&st, m))
        };
        let eval_grad = |m: &NewtonModel, bounds: &[(f64, f64)]| -> Result<(f64, Vec<f64>), String> {
            compute_newton_trajectory_grad_bounded(
                m,
                init_state,
                controls,
                solver_spec,
                params,
                targets,
                dt,
                steps,
                cfg.fd_eps,
                Some(bounds),
            )
        };
        Self::run_projected_adam(
            "NewtonSysIdOptimizer::fit",
            base_model,
            params,
            cfg,
            eval_loss,
            eval_grad,
        )
    }

    /// Recover physical `params` inside `base_model` to minimize a multi-timestamp
    /// [`NewtonSeriesLoss`] across all checkpoints using projected Adam and Rayon-parallel
    /// central FP64 finite differences.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_series(
        base_model: &NewtonModel,
        init_state: &NewtonState,
        controls: &[NewtonControl],
        solver_spec: &NewtonSolverSpec,
        params: &[NewtonDiffParam],
        series_loss: &NewtonSeriesLoss,
        dt: f64,
        cfg: &NewtonSysIdConfig,
    ) -> Result<NewtonSysIdResult, String> {
        if series_loss.checkpoints.is_empty() {
            return Err("NewtonSysIdOptimizer::fit_series requires at least 1 checkpoint".to_string());
        }
        let eval_loss = |m: &NewtonModel| -> Result<f64, String> {
            rollout_newton_series_loss(m, init_state, controls, solver_spec, dt, series_loss)
        };
        let eval_grad = |m: &NewtonModel, bounds: &[(f64, f64)]| -> Result<(f64, Vec<f64>), String> {
            compute_newton_series_grad_bounded(
                m,
                init_state,
                controls,
                solver_spec,
                params,
                series_loss,
                dt,
                cfg.fd_eps,
                Some(bounds),
            )
        };
        Self::run_projected_adam(
            "NewtonSysIdOptimizer::fit_series",
            base_model,
            params,
            cfg,
            eval_loss,
            eval_grad,
        )
    }

    fn run_projected_adam<FL, FG>(
        label: &str,
        base_model: &NewtonModel,
        params: &[NewtonDiffParam],
        cfg: &NewtonSysIdConfig,
        eval_loss: FL,
        eval_grad: FG,
    ) -> Result<NewtonSysIdResult, String>
    where
        FL: Fn(&NewtonModel) -> Result<f64, String>,
        FG: Fn(&NewtonModel, &[(f64, f64)]) -> Result<(f64, Vec<f64>), String>,
    {
        if params.is_empty() {
            return Err(format!("{label} requires at least 1 parameter"));
        }
        for i in 0..params.len() {
            for j in (i + 1)..params.len() {
                if params[i] == params[j] {
                    return Err(format!("{label}: duplicate parameter {:?}", params[i]));
                }
            }
        }
        if !cfg.lr.is_finite() || cfg.lr <= 0.0 {
            return Err(format!("NewtonSysIdConfig.lr must be finite and > 0, got {}", cfg.lr));
        }
        if !cfg.beta1.is_finite() || !(0.0..1.0).contains(&cfg.beta1) {
            return Err(format!("NewtonSysIdConfig.beta1 must be in [0, 1), got {}", cfg.beta1));
        }
        if !cfg.beta2.is_finite() || !(0.0..1.0).contains(&cfg.beta2) {
            return Err(format!("NewtonSysIdConfig.beta2 must be in [0, 1), got {}", cfg.beta2));
        }
        if !cfg.eps.is_finite() || cfg.eps <= 0.0 {
            return Err(format!("NewtonSysIdConfig.eps must be finite and > 0, got {}", cfg.eps));
        }
        if !cfg.grad_clip.is_finite() || cfg.grad_clip <= 0.0 {
            return Err(format!(
                "NewtonSysIdConfig.grad_clip must be finite and > 0, got {}",
                cfg.grad_clip
            ));
        }
        if !cfg.param_bounds.is_empty() && cfg.param_bounds.len() != params.len() {
            return Err(format!(
                "NewtonSysIdConfig.param_bounds len {} != params len {}",
                cfg.param_bounds.len(),
                params.len()
            ));
        }

        let n_p = params.len();
        let mut bounds = Vec::with_capacity(n_p);
        let mut theta = Vec::with_capacity(n_p);

        for (i, param) in params.iter().enumerate() {
            let val = get_newton_param(base_model, param)?;
            let (def_lo, def_hi) = match *param {
                NewtonDiffParam::MpmFrictionAngleDeg { .. } => {
                    (if cfg.use_log_space { 1e-6 } else { 0.0 }, 89.9)
                }
                _ if param_is_strictly_positive(base_model, param) || cfg.use_log_space => {
                    (1e-12, f64::INFINITY)
                }
                _ => (0.0, f64::INFINITY),
            };
            let (lo, hi) = if cfg.param_bounds.is_empty() {
                (def_lo, def_hi)
            } else {
                let (b_lo, b_hi) = cfg.param_bounds[i];
                if !b_lo.is_finite() || !b_hi.is_finite() || b_lo > b_hi {
                    return Err(format!(
                        "NewtonSysIdConfig.param_bounds[{i}] invalid: ({b_lo}, {b_hi})"
                    ));
                }
                if cfg.use_log_space && b_lo <= 0.0 {
                    return Err(format!(
                        "{label}: log-space optimization requires positive lower bound for {param:?} (b_lo={b_lo})"
                    ));
                }
                (b_lo.max(def_lo), b_hi.min(def_hi))
            };
            if lo > hi {
                return Err(format!(
                    "{label}: empty feasible interval [{lo}, {hi}] for {param:?}"
                ));
            }
            let init_clamped = val.clamp(lo, hi);
            if cfg.use_log_space && (init_clamped <= 0.0 || lo <= 0.0) {
                return Err(format!(
                    "{label}: log-space optimization requires positive value and lower bound for {param:?} (val={val}, clamped={init_clamped}, lo={lo})"
                ));
            }
            bounds.push((lo, hi));
            theta.push(init_clamped);
        }

        let mut model = base_model.clone();
        for (i, param) in params.iter().enumerate() {
            set_newton_param(&mut model, param, theta[i])?;
        }

        let initial_loss = eval_loss(&model)?;
        if !initial_loss.is_finite() {
            return Err(format!("{label}: non-finite initial loss"));
        }

        let mut loss = initial_loss;
        let hist_cap = cfg
            .max_iters
            .checked_add(1)
            .ok_or_else(|| format!("{label}: max_iters overflow"))?;
        let mut loss_history = Vec::with_capacity(hist_cap);
        loss_history.push(initial_loss);

        if initial_loss <= cfg.tol_loss || cfg.max_iters == 0 {
            return Ok(NewtonSysIdResult {
                initial_loss,
                final_loss: initial_loss,
                recovered_params: theta,
                loss_history,
                iters_run: 0,
                converged: initial_loss <= cfg.tol_loss,
            });
        }

        let mut u: Vec<f64> = if cfg.use_log_space {
            theta.iter().map(|&v| v.ln()).collect()
        } else {
            theta.clone()
        };
        let mut m_adam = vec![0.0_f64; n_p];
        let mut v_adam = vec![0.0_f64; n_p];
        let mut adam_step: i32 = 0;
        let mut iters_run = 0usize;
        let mut converged = false;

        let eval_candidate = |u_cand: &[f64]| -> Result<(Vec<f64>, f64, NewtonModel), String> {
            let mut m_cand = base_model.clone();
            let mut th_cand = Vec::with_capacity(n_p);
            for (i, param) in params.iter().enumerate() {
                let raw = if cfg.use_log_space {
                    u_cand[i].clamp(-700.0, 700.0).exp()
                } else {
                    u_cand[i]
                };
                let (lo, hi) = bounds[i];
                let clamped = raw.clamp(lo, hi);
                set_newton_param(&mut m_cand, param, clamped)?;
                th_cand.push(clamped);
            }
            let l = eval_loss(&m_cand)?;
            if !l.is_finite() {
                return Ok((th_cand, f64::INFINITY, m_cand));
            }
            Ok((th_cand, l, m_cand))
        };

        for iter in 1..=cfg.max_iters {
            let (cur_loss, grads_theta) = eval_grad(&model, &bounds)?;
            loss = cur_loss;
            if loss <= cfg.tol_loss {
                converged = true;
                break;
            }

            let mut g_u = Vec::with_capacity(n_p);
            let mut g_norm_sq = 0.0_f64;
            for i in 0..n_p {
                let raw_g = if cfg.use_log_space {
                    grads_theta[i] * theta[i]
                } else {
                    grads_theta[i]
                };
                if !raw_g.is_finite() {
                    return Err(format!(
                        "{label}: non-finite gradient for {:?}",
                        params[i]
                    ));
                }
                let clipped = raw_g.clamp(-cfg.grad_clip, cfg.grad_clip);
                g_u.push(clipped);
                g_norm_sq += clipped * clipped;
            }
            if g_norm_sq == 0.0 {
                converged = initial_loss > 0.0 && loss <= initial_loss * 1e-4;
                break;
            }

            adam_step = adam_step.saturating_add(1);
            let b1_corr = 1.0 - cfg.beta1.powi(adam_step);
            let b2_corr = 1.0 - cfg.beta2.powi(adam_step);
            let mut step_u = vec![0.0_f64; n_p];
            for i in 0..n_p {
                m_adam[i] = cfg.beta1 * m_adam[i] + (1.0 - cfg.beta1) * g_u[i];
                v_adam[i] = cfg.beta2 * v_adam[i] + (1.0 - cfg.beta2) * g_u[i] * g_u[i];
                let m_hat = m_adam[i] / b1_corr;
                let v_hat = v_adam[i] / b2_corr;
                step_u[i] = cfg.lr * m_hat / (v_hat.sqrt() + cfg.eps);
            }

            let mut accepted = None;
            let mut alpha = 1.0_f64;
            for _ in 0..10 {
                let u_cand: Vec<f64> = (0..n_p).map(|i| u[i] - alpha * step_u[i]).collect();
                let (th_cand, l_cand, m_cand) = eval_candidate(&u_cand)?;
                if l_cand < loss {
                    let u_proj: Vec<f64> = if cfg.use_log_space {
                        th_cand.iter().map(|&v| v.ln()).collect()
                    } else {
                        th_cand.clone()
                    };
                    accepted = Some((u_proj, th_cand, l_cand, m_cand));
                    break;
                }
                alpha *= 0.5;
            }

            // Fallback to normalized steepest descent if stale momentum points uphill.
            if accepted.is_none() {
                let g_norm = g_norm_sq.sqrt().max(1e-30);
                let mut sd_alpha = 1.0_f64;
                for _ in 0..10 {
                    let u_cand: Vec<f64> = (0..n_p)
                        .map(|i| u[i] - sd_alpha * cfg.lr * (g_u[i] / g_norm))
                        .collect();
                    let (th_cand, l_cand, m_cand) = eval_candidate(&u_cand)?;
                    if l_cand < loss {
                        let u_proj: Vec<f64> = if cfg.use_log_space {
                            th_cand.iter().map(|&v| v.ln()).collect()
                        } else {
                            th_cand.clone()
                        };
                        m_adam.fill(0.0);
                        v_adam.fill(0.0);
                        adam_step = 0;
                        accepted = Some((u_proj, th_cand, l_cand, m_cand));
                        break;
                    }
                    sd_alpha *= 0.5;
                }
            }

            let Some((u_new, th_new, l_new, m_new)) = accepted else {
                converged = initial_loss > 0.0 && loss <= initial_loss * 1e-4;
                break;
            };

            u = u_new;
            theta = th_new;
            loss = l_new;
            model = m_new;
            iters_run = iter;
            loss_history.push(loss);

            if loss <= cfg.tol_loss {
                converged = true;
                break;
            }
        }

        Ok(NewtonSysIdResult {
            initial_loss,
            final_loss: loss,
            recovered_params: theta,
            loss_history,
            iters_run,
            converged,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_newton_series_grad_bounded(
    model: &NewtonModel,
    init_state: &NewtonState,
    controls: &[NewtonControl],
    solver_spec: &NewtonSolverSpec,
    params: &[NewtonDiffParam],
    series_loss: &NewtonSeriesLoss,
    dt: f64,
    rel_eps: f64,
    bounds: Option<&[(f64, f64)]>,
) -> Result<(f64, Vec<f64>), String> {
    if !rel_eps.is_finite() || rel_eps <= 0.0 {
        return Err(format!(
            "compute_newton_series_grad requires finite rel_eps > 0, got {rel_eps}"
        ));
    }
    let base_loss =
        rollout_newton_series_loss(model, init_state, controls, solver_spec, dt, series_loss)?;
    if !base_loss.is_finite() {
        return Err("compute_newton_series_grad: non-finite base loss".to_string());
    }
    if params.is_empty() {
        return Ok((base_loss, Vec::new()));
    }

    struct FdPlan {
        param_idx: usize,
        val: f64,
        h: f64,
        mode: i8,
    }

    let mut plans = Vec::with_capacity(params.len());
    for (idx, param) in params.iter().enumerate() {
        let val = get_newton_param(model, param)?;
        let b_opt = bounds.and_then(|bs| bs.get(idx).copied());
        let (h, mode) = plan_fd_probe(model, param, val, rel_eps, b_opt)?;
        plans.push(FdPlan {
            param_idx: idx,
            val,
            h,
            mode,
        });
    }

    let mut tasks = Vec::with_capacity(plans.len() * 2);
    for (pi, plan) in plans.iter().enumerate() {
        if plan.mode == 0 || plan.mode == 1 {
            tasks.push((pi, true, plan.val + plan.h));
        }
        if plan.mode == 0 || plan.mode == -1 {
            tasks.push((pi, false, plan.val - plan.h));
        }
    }

    let evals: Vec<(usize, bool, f64)> = tasks
        .into_par_iter()
        .map(|(pi, is_plus, perturbed_val)| {
            let mut m = model.clone();
            set_newton_param(&mut m, &params[plans[pi].param_idx], perturbed_val)?;
            let l = rollout_newton_series_loss(
                &m,
                init_state,
                controls,
                solver_spec,
                dt,
                series_loss,
            )?;
            if !l.is_finite() {
                return Err(format!(
                    "compute_newton_series_grad: non-finite perturbed loss for {:?}",
                    params[plans[pi].param_idx]
                ));
            }
            Ok((pi, is_plus, l))
        })
        .collect::<Result<Vec<_>, String>>()?;

    let mut l_plus = vec![base_loss; plans.len()];
    let mut l_minus = vec![base_loss; plans.len()];
    for (pi, is_plus, l) in evals {
        if is_plus {
            l_plus[pi] = l;
        } else {
            l_minus[pi] = l;
        }
    }

    let mut grads = vec![0.0_f64; params.len()];
    for (pi, plan) in plans.iter().enumerate() {
        grads[plan.param_idx] = match plan.mode {
            1 => (l_plus[pi] - base_loss) / plan.h,
            -1 => (base_loss - l_minus[pi]) / plan.h,
            0 => (l_plus[pi] - l_minus[pi]) / (2.0 * plan.h),
            _ => 0.0,
        };
    }

    Ok((base_loss, grads))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mpm_materials::MpmMaterialCfg;
    use crate::newton_arch::{
        NewtonBodySpec, NewtonCableSpec, NewtonModelBuilder, NewtonMpmCloudSpec,
    };
    use fg_contact::narrowphase::NpShape;
    use fg_contact::pipeline::{PipelineCollider, PipelineMaterial};

    fn box_inertia(mass: f64, half_extents: Vec3) -> [f64; 3] {
        let (hx, hy, hz) = (half_extents.x(), half_extents.y(), half_extents.z());
        [
            mass * (hy * hy + hz * hz) / 3.0,
            mass * (hx * hx + hz * hz) / 3.0,
            mass * (hx * hx + hy * hy) / 3.0,
        ]
    }

    #[test]
    fn test_kamino_ift_grad_matches_central_fd() {
        // (a) Inclined plane sliding box: tilt around EX so downhill aligns with Kamino's t1 tangent
        //     (`EX x normal`), making MaterialMuFwd govern the downhill Coulomb sliding cone.
        //     Include a slight lateral velocity and distinct mu_lat to exercise the full anisotropic
        //     elliptic Coulomb cone IFT across substeps = 2.
        let g = 9.81_f64;
        let slope_rad = 25.0_f64.to_radians();
        let q_slope = Quat::from_axis_angle(Vec3::EX, -slope_rad);
        let normal = q_slope.rotate(Vec3::EZ);
        let downhill = q_slope.rotate(Vec3::EY);
        let half_extents = Vec3::new(0.30, 0.20, 0.10);
        let mass = 2.0_f64;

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
            i_body: box_inertia(mass, half_extents),
            initial_pose: Se3::new(normal * (half_extents.z() - 0.0005), q_slope),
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
        let mut ramp_pipeline = ramp_model.build_collision_pipeline(0.5);
        let mut ramp_contacts = ContactsBuffer::new();
        ramp_pipeline.collide_into(&ramp_state.body_pose, &mut ramp_contacts);

        let kamino_cfg = KaminoConfig {
            substeps: 2,
            max_iters: 400,
            tol_primal: 1e-12,
            tol_dual: 1e-12,
            adaptive_rho: true,
            erp: 0.2,
            cfm: 1e-8,
            use_gyroscopic: true,
            warm_start: false,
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
        let dt_ramp = 0.01_f64;

        let ift_ramp = kamino_active_set_ift_grad(
            &ramp_model,
            &ramp_state,
            &ramp_ctrl,
            &ramp_contacts,
            &kamino_cfg,
            &ramp_params,
            &ramp_loss,
            dt_ramp,
        )
        .expect("ramp IFT grad");
        assert!(
            ift_ramp.active_contacts >= 1,
            "expected active sliding contacts on ramp"
        );

        let ramp_spec = NewtonSolverSpec {
            cell_size: 0.5,
            kamino: Some(kamino_cfg.clone()),
            ..Default::default()
        };
        let (fd_ramp_loss, fd_ramp_grads) = compute_newton_trajectory_grad(
            &ramp_model,
            &ramp_state,
            &[ramp_ctrl],
            &ramp_spec,
            &ramp_params,
            &ramp_loss,
            dt_ramp,
            1,
            1e-4,
        )
        .expect("ramp FD grad");

        assert!(
            (ift_ramp.loss - fd_ramp_loss).abs() < 1e-10,
            "ramp loss mismatch: ift={} vs fd={fd_ramp_loss}",
            ift_ramp.loss
        );
        for (i, param) in ramp_params.iter().enumerate() {
            let g_ift = ift_ramp.grads[i];
            let g_fd = fd_ramp_grads[i];
            if matches!(param, NewtonDiffParam::BodyMass { .. }) && g_fd.abs() <= 1e-6 {
                // Galileo equivalence: flat sliding under uniform gravity has dL/dm ≈ 0.
                assert!(
                    (g_ift - g_fd).abs() < 1e-6,
                    "ramp BodyMass IFT vs FD mismatch: ift={g_ift:.10}, fd={g_fd:.10}"
                );
                continue;
            }
            assert!(
                g_fd.abs() > 1e-6,
                "ramp gradient for {param:?} unexpectedly near zero: {g_fd}"
            );
            let rel_err = (g_ift - g_fd).abs() / g_fd.abs().max(1e-12);
            assert!(
                rel_err < 1e-4,
                "ramp IFT vs FD mismatch for {param:?}: ift={g_ift:.10}, fd={g_fd:.10}, rel_err={rel_err:.3e}"
            );
        }

        // (b) Driven revolute hinge: verify JointMotorKp, JointMotorKd, and BodyMass across substeps = 2.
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
            motor_kp: 20.0,
            motor_kd: 2.0,
            motor_max_force: 50.0,
            ..Default::default()
        });
        let hinge_model = b_hinge.finalize().expect("valid hinge model");
        let hinge_state = NewtonState::allocate_for(&hinge_model);
        let mut hinge_ctrl = NewtonControl::zero_for(&hinge_model);
        hinge_ctrl.joint_target_pos[hinge] = 0.6;
        let empty_contacts = ContactsBuffer::new();

        let hinge_loss = NewtonTrajectoryLoss {
            body_pos_targets: vec![(arm, Vec3::new(0.0, 0.0, -0.25))],
            body_vel_targets: vec![(arm, Vec3::ZERO)],
            w_body_pos: 1.0,
            w_body_vel: 1.0,
            ..Default::default()
        };
        let hinge_params = vec![
            NewtonDiffParam::JointMotorKp { joint_id: hinge },
            NewtonDiffParam::JointMotorKd { joint_id: hinge },
            NewtonDiffParam::BodyMass { body_id: arm },
        ];
        let dt_hinge = 0.01_f64;

        let ift_hinge = kamino_active_set_ift_grad(
            &hinge_model,
            &hinge_state,
            &hinge_ctrl,
            &empty_contacts,
            &kamino_cfg,
            &hinge_params,
            &hinge_loss,
            dt_hinge,
        )
        .expect("hinge IFT grad");
        assert_eq!(ift_hinge.active_motors, 1, "expected 1 active motor row");

        let hinge_spec = NewtonSolverSpec {
            cell_size: 0.5,
            kamino: Some(kamino_cfg),
            ..Default::default()
        };
        let (fd_hinge_loss, fd_hinge_grads) = compute_newton_trajectory_grad(
            &hinge_model,
            &hinge_state,
            &[hinge_ctrl],
            &hinge_spec,
            &hinge_params,
            &hinge_loss,
            dt_hinge,
            1,
            1e-4,
        )
        .expect("hinge FD grad");

        assert!(
            (ift_hinge.loss - fd_hinge_loss).abs() < 1e-10,
            "hinge loss mismatch: ift={} vs fd={fd_hinge_loss}",
            ift_hinge.loss
        );
        for (i, param) in hinge_params.iter().enumerate() {
            let g_ift = ift_hinge.grads[i];
            let g_fd = fd_hinge_grads[i];
            assert!(
                g_fd.abs() > 1e-6,
                "hinge gradient for {param:?} unexpectedly near zero: {g_fd}"
            );
            let rel_err = (g_ift - g_fd).abs() / g_fd.abs().max(1e-12);
            assert!(
                rel_err < 1e-4,
                "hinge IFT vs FD mismatch for {param:?}: ift={g_ift:.10}, fd={g_fd:.10}, rel_err={rel_err:.3e}"
            );
        }
    }

    #[test]
    fn test_sysid_vbd_cable_youngs_modulus_recovery() {
        let l_tot = 0.5_f64;
        let n_seg = 10usize;
        let h = l_tot / (n_seg as f64);
        let e_true = 2.0e9_f64;
        let e_init = 1.0e9_f64;
        let verts: Vec<Vec3> = (0..=n_seg)
            .map(|i| Vec3::new((i as f64) * h, 0.0, 1.0))
            .collect();

        let build_model = |e_mod: f64| -> NewtonModel {
            let mut b = NewtonModelBuilder::new();
            let w = b.add_world(Vec3::new(0.0, 0.0, -9.81));
            b.add_cable(NewtonCableSpec {
                world_id: w,
                name: "cantilever".to_string(),
                vertices: verts.clone(),
                radius: 0.005,
                density: 1200.0,
                youngs_modulus: e_mod,
                shear_modulus: e_true / 2.6,
                damping: 40.0,
                pinned_vertices: vec![0, 1],
                body_attachments: Vec::new(),
                rest_curvature: false,
                bending_stiffness_scale: None,
            });
            b.finalize().expect("valid cantilever model")
        };

        let solver_spec = NewtonSolverSpec {
            cell_size: 0.25,
            vbd_cable: Some(VbdCableConfig {
                substeps: 4,
                vbd_iters: 40,
                chebyshev_rho: 0.8,
                self_collision: false,
                enforce_ground: false,
                enable_twist: false,
                ..Default::default()
            }),
            ..Default::default()
        };
        let dt = 0.002_f64;
        let steps = 40usize;

        let true_model = build_model(e_true);
        let init_state = NewtonState::allocate_for(&true_model);
        let true_final = rollout_newton(&true_model, &init_state, &[], &solver_spec, dt, steps)
            .expect("true cantilever rollout");
        let tip_ref = true_final.cable_pos[n_seg];

        let base_model = build_model(e_init);
        let params = vec![NewtonDiffParam::CableYoungsModulus { cable_id: 0 }];
        let targets = NewtonTrajectoryLoss {
            cable_pos_targets: vec![(n_seg, tip_ref)],
            w_cable_pos: 1.0e4,
            ..Default::default()
        };
        let fit_cfg = NewtonSysIdConfig {
            lr: 0.15,
            max_iters: 30,
            fd_eps: 1e-3,
            param_bounds: vec![(1.0e8, 2.0e10)],
            use_log_space: true,
            tol_loss: 1e-10,
            ..Default::default()
        };

        let res = NewtonSysIdOptimizer::fit(
            &base_model,
            &init_state,
            &[],
            &solver_spec,
            &params,
            &targets,
            dt,
            steps,
            &fit_cfg,
        )
        .expect("VBD cable SysID fit");

        let e_rec = res.recovered_params[0];
        let rel_err = (e_rec - e_true).abs() / e_true;
        assert!(
            res.final_loss < 0.01 * res.initial_loss,
            "insufficient loss reduction: init={}, final={}",
            res.initial_loss,
            res.final_loss
        );
        assert!(
            rel_err < 0.02,
            "recovered cable E={e_rec:.4e} vs true={e_true:.4e}, rel_err={:.3}%",
            rel_err * 100.0
        );
    }

    #[test]
    fn test_sysid_implicit_mpm_sand_modulus_recovery() {
        let e_true = 4.0e5_f64;
        let e_init = 2.0e5_f64;
        let nu = 0.25_f64;
        let rho = 1800.0_f64;
        let dx = 0.04_f64;
        let spacing = 0.02_f64;

        let mut positions = Vec::new();
        for ix in 0..2 {
            for iy in 0..2 {
                for iz in 0..6 {
                    positions.push(Vec3::new(
                        0.03 + f64::from(ix) * spacing,
                        0.03 + f64::from(iy) * spacing,
                        0.01 + f64::from(iz) * spacing,
                    ));
                }
            }
        }
        let vol_each = spacing.powi(3);

        let build_model = |e_mod: f64| -> NewtonModel {
            let mut b = NewtonModelBuilder::new();
            let w = b.add_world(Vec3::new(0.0, 0.0, -9.81));
            b.add_mpm_cloud(NewtonMpmCloudSpec {
                world_id: w,
                name: "sand_bed".to_string(),
                positions: positions.clone(),
                volumes: vec![vol_each; positions.len()],
                density: rho,
                material: MpmMaterialCfg::drucker_prager(e_mod, nu, 32.0, 0.005),
            });
            b.finalize().expect("valid sand MPM model")
        };

        let solver_spec = NewtonSolverSpec {
            cell_size: 0.25,
            implicit_mpm: Some(ImplicitMpmConfig {
                dx,
                substeps: 1,
                newton_iters: 4,
                pcg_iters: 40,
                pcg_tol: 1e-10,
                damping: 140.0,
                ground_z: 0.0,
                ground_mu: 0.6,
                enforce_ground: true,
                advance_rigid_poses: false,
                ..Default::default()
            }),
            ..Default::default()
        };
        let dt = 0.004_f64;
        let steps = 12usize;

        let true_model = build_model(e_true);
        let init_state = NewtonState::allocate_for(&true_model);
        let true_final = rollout_newton(&true_model, &init_state, &[], &solver_spec, dt, steps)
            .expect("true MPM sand rollout");
        let com_ref = mpm_center_of_mass(&true_final, &true_model).expect("non-empty MPM cloud");

        let base_model = build_model(e_init);
        let params = vec![NewtonDiffParam::MpmYoungsModulus { cloud_id: 0 }];
        let targets = NewtonTrajectoryLoss {
            mpm_com_target: Some(com_ref),
            w_mpm_com: 1.0e8,
            ..Default::default()
        };
        let fit_cfg = NewtonSysIdConfig {
            lr: 0.15,
            max_iters: 30,
            fd_eps: 1e-3,
            param_bounds: vec![(5.0e4, 2.0e6)],
            use_log_space: true,
            tol_loss: 1e-10,
            ..Default::default()
        };

        let res = NewtonSysIdOptimizer::fit(
            &base_model,
            &init_state,
            &[],
            &solver_spec,
            &params,
            &targets,
            dt,
            steps,
            &fit_cfg,
        )
        .expect("ImplicitMPM sand SysID fit");

        let e_rec = res.recovered_params[0];
        let rel_err = (e_rec - e_true).abs() / e_true;
        assert!(
            res.final_loss < 0.05 * res.initial_loss,
            "expected >95% loss reduction: init={}, final={}",
            res.initial_loss,
            res.final_loss
        );
        assert!(
            rel_err < 0.05,
            "recovered MPM E={e_rec:.4e} vs true={e_true:.4e}, rel_err={:.3}%",
            rel_err * 100.0
        );
    }

    #[test]
    fn test_kamino_adjoint_vjp_matches_forward_ift_and_fd() {
        let g = 9.81_f64;
        let kamino_cfg = KaminoConfig {
            substeps: 2,
            max_iters: 400,
            tol_primal: 1e-12,
            tol_dual: 1e-12,
            adaptive_rho: true,
            erp: 0.2,
            cfm: 1e-8,
            use_gyroscopic: true,
            warm_start: false,
            ..Default::default()
        };
        let cell_size = 0.5_f64;
        let solver_spec = NewtonSolverSpec {
            cell_size,
            kamino: Some(kamino_cfg.clone()),
            ..Default::default()
        };

        // (a) Inclined plane anisotropic sliding box with non-zero external wrench and spin.
        let slope_rad = 25.0_f64.to_radians();
        let q_slope = Quat::from_axis_angle(Vec3::EX, -slope_rad);
        let normal = q_slope.rotate(Vec3::EZ);
        let downhill = q_slope.rotate(Vec3::EY);
        let half_extents = Vec3::new(0.30, 0.20, 0.10);
        let mass = 2.0_f64;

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
            i_body: box_inertia(mass, half_extents),
            initial_pose: Se3::new(normal * (half_extents.z() - 0.0005), q_slope),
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
        let mut ramp_ctrl = NewtonControl::zero_for(&ramp_model);
        ramp_ctrl.body_wrench_ext[slider] = make_vec6(
            Vec3::new(0.2, 0.3, -0.1),
            Vec3::new(0.05, -0.04, 0.03),
        );
        let mut ramp_pipeline = ramp_model.build_collision_pipeline(cell_size);
        let mut ramp_contacts = ContactsBuffer::new();
        ramp_pipeline.collide_into(&ramp_state.body_pose, &mut ramp_contacts);

        let ramp_loss = NewtonTrajectoryLoss {
            body_pos_targets: vec![(slider, Vec3::new(0.02, -0.03, 0.05))],
            body_vel_targets: vec![(slider, Vec3::new(0.0, 0.1, 0.0))],
            w_body_pos: 1.0,
            w_body_vel: 1.0,
            ..Default::default()
        };
        let ramp_params = vec![
            NewtonDiffParam::MaterialMuFwd { material_id: mat },
            NewtonDiffParam::MaterialMuLat { material_id: mat },
            NewtonDiffParam::BodyMass { body_id: slider },
        ];
        let dt_ramp = 0.01_f64;

        let ift_ramp = kamino_active_set_ift_grad(
            &ramp_model,
            &ramp_state,
            &ramp_ctrl,
            &ramp_contacts,
            &kamino_cfg,
            &ramp_params,
            &ramp_loss,
            dt_ramp,
        )
        .expect("ramp IFT");
        let vjp_ramp = kamino_active_set_adjoint_vjp(
            &ramp_model,
            &ramp_state,
            &[ramp_ctrl.clone()],
            &kamino_cfg,
            cell_size,
            dt_ramp,
            1,
            &ramp_loss,
            &ramp_params,
        )
        .expect("ramp VJP");

        assert!(vjp_ramp.active_contacts_last_step >= 1);
        assert!(
            (vjp_ramp.loss - ift_ramp.loss).abs() < 1e-12,
            "ramp loss mismatch: vjp={} vs ift={}",
            vjp_ramp.loss,
            ift_ramp.loss
        );

        let (_, fd_ramp_grads) = compute_newton_trajectory_grad(
            &ramp_model,
            &ramp_state,
            &[ramp_ctrl.clone()],
            &solver_spec,
            &ramp_params,
            &ramp_loss,
            dt_ramp,
            1,
            1e-4,
        )
        .expect("ramp FD");

        for (i, param) in ramp_params.iter().enumerate() {
            let g_vjp = vjp_ramp.d_params[i];
            let g_ift = ift_ramp.grads[i];
            let g_fd = fd_ramp_grads[i];
            let ift_rel = (g_vjp - g_ift).abs() / g_ift.abs().max(1e-12);
            assert!(
                ift_rel < 1e-9,
                "ramp VJP vs IFT mismatch for {param:?}: vjp={g_vjp:.12e}, ift={g_ift:.12e}, rel={ift_rel:.3e}"
            );
            if matches!(param, NewtonDiffParam::BodyMass { .. }) && g_fd.abs() <= 1e-6 {
                assert!(
                    (g_vjp - g_fd).abs() < 1e-6,
                    "ramp BodyMass VJP vs FD mismatch: vjp={g_vjp:.10}, fd={g_fd:.10}"
                );
            } else {
                let fd_rel = (g_vjp - g_fd).abs() / g_fd.abs().max(1e-12);
                assert!(
                    fd_rel < 1e-4,
                    "ramp VJP vs FD mismatch for {param:?}: vjp={g_vjp:.10}, fd={g_fd:.10}, rel={fd_rel:.3e}"
                );
            }
        }

        // Check ramp d_body_wrench_ext[0][slider] and d_init_vel[slider] vs central FD.
        let eps_fd = 1e-4_f64;
        for c in 0..6 {
            let mut cp = ramp_ctrl.clone();
            let mut cm = ramp_ctrl.clone();
            cp.body_wrench_ext[slider][c] += eps_fd;
            cm.body_wrench_ext[slider][c] -= eps_fd;
            let sp = rollout_newton(&ramp_model, &ramp_state, &[cp], &solver_spec, dt_ramp, 1)
                .expect("wrench +");
            let sm = rollout_newton(&ramp_model, &ramp_state, &[cm], &solver_spec, dt_ramp, 1)
                .expect("wrench -");
            let g_fd =
                (ramp_loss.evaluate(&sp, &ramp_model) - ramp_loss.evaluate(&sm, &ramp_model))
                    / (2.0 * eps_fd);
            let g_vjp = vjp_ramp.d_body_wrench_ext[0][slider][c];
            let err = (g_vjp - g_fd).abs();
            let tol = 1e-7 + 1e-4 * g_fd.abs();
            assert!(
                err <= tol,
                "ramp wrench[{c}] mismatch: vjp={g_vjp:.10}, fd={g_fd:.10}, err={err:.3e}, tol={tol:.3e}"
            );
        }
        for c in 0..3 {
            let mut sp0 = ramp_state.clone();
            let mut sm0 = ramp_state.clone();
            sp0.body_vel[slider][c] += eps_fd;
            sm0.body_vel[slider][c] -= eps_fd;
            let sp = rollout_newton(
                &ramp_model,
                &sp0,
                &[ramp_ctrl.clone()],
                &solver_spec,
                dt_ramp,
                1,
            )
            .expect("v0 +");
            let sm = rollout_newton(
                &ramp_model,
                &sm0,
                &[ramp_ctrl.clone()],
                &solver_spec,
                dt_ramp,
                1,
            )
            .expect("v0 -");
            let g_fd =
                (ramp_loss.evaluate(&sp, &ramp_model) - ramp_loss.evaluate(&sm, &ramp_model))
                    / (2.0 * eps_fd);
            let g_vjp = vjp_ramp.d_init_vel[slider][c];
            if g_fd.abs() <= 1e-6 {
                assert!(
                    (g_vjp - g_fd).abs() < 1e-6,
                    "ramp init_vel[{c}] mismatch: vjp={g_vjp:.10}, fd={g_fd:.10}"
                );
            } else {
                let rel = (g_vjp - g_fd).abs() / g_fd.abs();
                assert!(
                    rel < 1e-4,
                    "ramp init_vel[{c}] mismatch: vjp={g_vjp:.10}, fd={g_fd:.10}, rel={rel:.3e}"
                );
            }
        }

        // (b) Driven revolute hinge: 1-step IFT parity + 3-step per-step control/init_vel VJP.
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
            motor_kp: 20.0,
            motor_kd: 2.0,
            motor_max_force: 50.0,
            ..Default::default()
        });
        let hinge_model = b_hinge.finalize().expect("valid hinge model");
        let hinge_state = NewtonState::allocate_for(&hinge_model);
        let mut hinge_ctrl = NewtonControl::zero_for(&hinge_model);
        hinge_ctrl.joint_target_pos[hinge] = 0.6;
        let empty_contacts = ContactsBuffer::new();
        let hinge_loss = NewtonTrajectoryLoss {
            body_pos_targets: vec![(arm, Vec3::new(0.0, 0.0, -0.25))],
            body_vel_targets: vec![(arm, Vec3::ZERO)],
            w_body_pos: 1.0,
            w_body_vel: 1.0,
            ..Default::default()
        };
        let hinge_params = vec![
            NewtonDiffParam::JointMotorKp { joint_id: hinge },
            NewtonDiffParam::JointMotorKd { joint_id: hinge },
            NewtonDiffParam::BodyMass { body_id: arm },
        ];
        let dt_hinge = 0.01_f64;

        let ift_hinge = kamino_active_set_ift_grad(
            &hinge_model,
            &hinge_state,
            &hinge_ctrl,
            &empty_contacts,
            &kamino_cfg,
            &hinge_params,
            &hinge_loss,
            dt_hinge,
        )
        .expect("hinge IFT");
        let vjp_hinge = kamino_active_set_adjoint_vjp(
            &hinge_model,
            &hinge_state,
            &[hinge_ctrl.clone()],
            &kamino_cfg,
            cell_size,
            dt_hinge,
            1,
            &hinge_loss,
            &hinge_params,
        )
        .expect("hinge VJP");
        assert_eq!(vjp_hinge.active_motors_last_step, 1);

        let (_, fd_hinge_grads) = compute_newton_trajectory_grad(
            &hinge_model,
            &hinge_state,
            &[hinge_ctrl.clone()],
            &solver_spec,
            &hinge_params,
            &hinge_loss,
            dt_hinge,
            1,
            1e-4,
        )
        .expect("hinge FD");
        for (i, param) in hinge_params.iter().enumerate() {
            let g_vjp = vjp_hinge.d_params[i];
            let g_ift = ift_hinge.grads[i];
            let g_fd = fd_hinge_grads[i];
            let ift_rel = (g_vjp - g_ift).abs() / g_ift.abs().max(1e-12);
            assert!(
                ift_rel < 1e-9,
                "hinge VJP vs IFT mismatch for {param:?}: vjp={g_vjp:.12e}, ift={g_ift:.12e}, rel={ift_rel:.3e}"
            );
            let fd_rel = (g_vjp - g_fd).abs() / g_fd.abs().max(1e-12);
            assert!(
                fd_rel < 1e-4,
                "hinge VJP vs FD mismatch for {param:?}: vjp={g_vjp:.10}, fd={g_fd:.10}, rel={fd_rel:.3e}"
            );
        }

        // 3-step trajectory checking per-step d_joint_target_pos, d_body_wrench_ext, d_params, d_init_vel.
        let mut ctrls_3 = vec![hinge_ctrl.clone(), hinge_ctrl.clone(), hinge_ctrl];
        ctrls_3[0].joint_target_pos[hinge] = 0.5;
        ctrls_3[1].joint_target_pos[hinge] = 0.7;
        ctrls_3[2].joint_target_pos[hinge] = 0.4;

        let vjp_3 = kamino_active_set_adjoint_vjp(
            &hinge_model,
            &hinge_state,
            &ctrls_3,
            &kamino_cfg,
            cell_size,
            dt_hinge,
            3,
            &hinge_loss,
            &hinge_params,
        )
        .expect("hinge 3-step VJP");

        for s in 0..3 {
            let mut cp = ctrls_3.clone();
            let mut cm = ctrls_3.clone();
            cp[s].joint_target_pos[hinge] += eps_fd;
            cm[s].joint_target_pos[hinge] -= eps_fd;
            let sp = rollout_newton(&hinge_model, &hinge_state, &cp, &solver_spec, dt_hinge, 3)
                .expect("qdes +");
            let sm = rollout_newton(&hinge_model, &hinge_state, &cm, &solver_spec, dt_hinge, 3)
                .expect("qdes -");
            let g_fd =
                (hinge_loss.evaluate(&sp, &hinge_model) - hinge_loss.evaluate(&sm, &hinge_model))
                    / (2.0 * eps_fd);
            let g_vjp = vjp_3.d_joint_target_pos[s][hinge];
            assert!(
                g_fd.abs() > 1e-6,
                "hinge d_joint_target_pos[{s}] near zero: {g_fd}"
            );
            let rel = (g_vjp - g_fd).abs() / g_fd.abs();
            assert!(
                rel < 1e-4,
                "hinge d_joint_target_pos[{s}] mismatch: vjp={g_vjp:.10}, fd={g_fd:.10}, rel={rel:.3e}"
            );
        }

        let (_, fd_3_params) = compute_newton_trajectory_grad(
            &hinge_model,
            &hinge_state,
            &ctrls_3,
            &solver_spec,
            &hinge_params,
            &hinge_loss,
            dt_hinge,
            3,
            1e-4,
        )
        .expect("hinge 3-step param FD");
        for (i, param) in hinge_params.iter().enumerate() {
            let g_vjp = vjp_3.d_params[i];
            let g_fd = fd_3_params[i];
            let rel = (g_vjp - g_fd).abs() / g_fd.abs().max(1e-12);
            assert!(
                rel < 1e-4,
                "hinge 3-step VJP vs FD mismatch for {param:?}: vjp={g_vjp:.10}, fd={g_fd:.10}, rel={rel:.3e}"
            );
        }

        for s in 0..3 {
            let mut cp = ctrls_3.clone();
            let mut cm = ctrls_3.clone();
            cp[s].body_wrench_ext[arm][4] += eps_fd;
            cm[s].body_wrench_ext[arm][4] -= eps_fd;
            let sp = rollout_newton(&hinge_model, &hinge_state, &cp, &solver_spec, dt_hinge, 3)
                .expect("hinge wrench +");
            let sm = rollout_newton(&hinge_model, &hinge_state, &cm, &solver_spec, dt_hinge, 3)
                .expect("hinge wrench -");
            let g_fd =
                (hinge_loss.evaluate(&sp, &hinge_model) - hinge_loss.evaluate(&sm, &hinge_model))
                    / (2.0 * eps_fd);
            let g_vjp = vjp_3.d_body_wrench_ext[s][arm][4];
            assert!(
                g_fd.abs() > 1e-6,
                "hinge d_body_wrench_ext[{s}][arm][4] near zero: {g_fd}"
            );
            let rel = (g_vjp - g_fd).abs() / g_fd.abs();
            assert!(
                rel < 1e-4,
                "hinge d_body_wrench_ext[{s}][arm][4] mismatch: vjp={g_vjp:.10}, fd={g_fd:.10}, rel={rel:.3e}"
            );
        }
        {
            let mut sp0 = hinge_state.clone();
            let mut sm0 = hinge_state.clone();
            sp0.body_vel[arm][4] += eps_fd;
            sm0.body_vel[arm][4] -= eps_fd;
            let sp = rollout_newton(&hinge_model, &sp0, &ctrls_3, &solver_spec, dt_hinge, 3)
                .expect("hinge w0 +");
            let sm = rollout_newton(&hinge_model, &sm0, &ctrls_3, &solver_spec, dt_hinge, 3)
                .expect("hinge w0 -");
            let g_fd =
                (hinge_loss.evaluate(&sp, &hinge_model) - hinge_loss.evaluate(&sm, &hinge_model))
                    / (2.0 * eps_fd);
            let g_vjp = vjp_3.d_init_vel[arm][4];
            assert!(g_fd.abs() > 1e-6, "hinge d_init_vel[arm][4] near zero: {g_fd}");
            let rel = (g_vjp - g_fd).abs() / g_fd.abs();
            assert!(
                rel < 1e-4,
                "hinge d_init_vel[arm][4] mismatch: vjp={g_vjp:.10}, fd={g_fd:.10}, rel={rel:.3e}"
            );
        }
    }

    #[test]
    fn test_sysid_multi_timestamp_series_recovery() {
        let g = 9.81_f64;
        let mu_true = 0.35_f64;
        let mu_init = 0.15_f64;
        let kp_true = 30.0_f64;
        let kp_init = 12.0_f64;
        let half_extents = Vec3::new(0.15, 0.15, 0.10);

        let build_model = |mu_val: f64, kp_val: f64| -> NewtonModel {
            let mut b = NewtonModelBuilder::new();
            let w = b.add_world(Vec3::new(0.0, 0.0, -g));
            let mat = b.add_material(PipelineMaterial {
                mu_fwd: mu_val,
                mu_lat: mu_val,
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
                i_body: box_inertia(1.0, half_extents),
                // Slide along +EY so Kamino's default t1 = EX x EZ = -EY engages mu_fwd directly.
                initial_pose: Se3::new(Vec3::new(0.0, 0.0, half_extents.z() - 0.0005), Quat::IDENTITY),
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
            let arm = b.add_body(NewtonBodySpec {
                world_id: w,
                name: "arm".to_string(),
                mass: 1.0,
                i_body: [0.05, 0.05, 0.05],
                initial_pose: Se3::new(Vec3::new(0.25, 0.0, 1.0), Quat::IDENTITY),
                ..Default::default()
            });
            b.add_joint(NewtonJointSpec {
                world_id: w,
                name: "motor_hinge".to_string(),
                kind: NewtonJointKind::Revolute,
                body_a: ground,
                body_b: Some(arm),
                local_anchor_a: Vec3::new(0.0, 0.0, 1.0),
                local_anchor_b: Vec3::new(-0.25, 0.0, 0.0),
                local_axis_a: Vec3::EY,
                local_axis_b: Vec3::EY,
                motor_kp: kp_val,
                motor_kd: 2.0,
                motor_max_force: 80.0,
                ..Default::default()
            });
            b.finalize().expect("valid series sysid model")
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
        let checkpoint_steps = [5usize, 10, 15, 20];

        let true_model = build_model(mu_true, kp_true);
        let init_state = NewtonState::allocate_for(&true_model);
        let mut ctrl = NewtonControl::zero_for(&true_model);
        ctrl.joint_target_pos[0] = 0.8;

        let mut coupled = solver_spec
            .build_coupled_solver(&true_model)
            .expect("build solver");
        let mut s0 = init_state.clone();
        let mut s1 = init_state.clone();
        let mut checkpoints = Vec::with_capacity(checkpoint_steps.len());
        let slider_id = 1usize;
        let arm_id = 2usize;
        for step in 1..=20 {
            coupled
                .step_coupled(&true_model, &mut s0, &mut s1, &ctrl, dt)
                .expect("true step");
            if checkpoint_steps.contains(&step) {
                let (v_slider, _) = vec6_lin_ang(s0.body_vel[slider_id]);
                let (v_arm, _) = vec6_lin_ang(s0.body_vel[arm_id]);
                checkpoints.push((
                    step,
                    NewtonTrajectoryLoss {
                        body_pos_targets: vec![
                            (slider_id, s0.body_pose[slider_id].pos),
                            (arm_id, s0.body_pose[arm_id].pos),
                        ],
                        body_vel_targets: vec![(slider_id, v_slider), (arm_id, v_arm)],
                        w_body_pos: 100.0,
                        w_body_vel: 10.0,
                        ..Default::default()
                    },
                ));
            }
        }
        let series_loss = NewtonSeriesLoss { checkpoints };

        let base_model = build_model(mu_init, kp_init);
        let params = vec![
            NewtonDiffParam::MaterialMuFwd { material_id: 0 },
            NewtonDiffParam::JointMotorKp { joint_id: 0 },
        ];
        let fit_cfg = NewtonSysIdConfig {
            lr: 0.15,
            max_iters: 50,
            fd_eps: 1e-4,
            param_bounds: vec![(0.01, 2.0), (1.0, 200.0)],
            use_log_space: true,
            tol_loss: 1e-12,
            ..Default::default()
        };

        let res = NewtonSysIdOptimizer::fit_series(
            &base_model,
            &init_state,
            &[ctrl],
            &solver_spec,
            &params,
            &series_loss,
            dt,
            &fit_cfg,
        )
        .expect("series sysid fit");

        let mu_rec = res.recovered_params[0];
        let kp_rec = res.recovered_params[1];
        let mu_err = (mu_rec - mu_true).abs() / mu_true;
        let kp_err = (kp_rec - kp_true).abs() / kp_true;
        assert!(
            res.final_loss < 0.01 * res.initial_loss,
            "expected >99% loss reduction: init={}, final={}",
            res.initial_loss,
            res.final_loss
        );
        assert!(
            mu_err < 0.01,
            "recovered mu_fwd={mu_rec:.6} vs true={mu_true:.6}, rel_err={:.3}%",
            mu_err * 100.0
        );
        assert!(
            kp_err < 0.01,
            "recovered motor_kp={kp_rec:.6} vs true={kp_true:.6}, rel_err={:.3}%",
            kp_err * 100.0
        );
    }
}
