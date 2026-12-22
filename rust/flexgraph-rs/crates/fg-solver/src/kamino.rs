//! Maximal-coordinate closed-loop rigid-body solver with preconditioned Proximal-ADMM
//! (`KaminoSolverRs`, mirroring Disney Research / Newton `SolverKamino`).
//!
//! # Formulation
//! Within each substep of duration `h = dt / substeps`:
//! 1. Compute unconstrained free velocities `v_free` for every dynamic body in world frame
//!    (`fg_math::Vec6` layout: `[linear (0..3); angular (3..6)]`, `Quat` layout: `[x, y, z, w]`).
//!    When [`KaminoConfig::use_gyroscopic`] is enabled, rotational dynamics are advanced in the
//!    body frame via implicit midpoint Euler:
//!    `I_b (w_b - w0) + h * w_m x (I_b w_m) - h * tau_b = 0`, `w_m = 0.5 * (w0 + w_b)`.
//!    For torque-free motion (`tau_b = 0`), this conserves both `||L||` and rotational kinetic
//!    energy to machine precision.
//! 2. Assemble the sparse constraint Jacobian `J` for all bilateral joints (`Spherical`,
//!    `Revolute`, `Prismatic`, `Fixed`, `Distance`, including joint limits, implicit PD motors,
//!    and world anchors `body_b == None`) and unilateral Coulomb contacts from
//!    [`ContactsBuffer::for_world`].
//! 3. Form the symmetric Delassus compliance matrix `W = J M^{-1} J^T + diag(cfm_eff)` per world
//!    by iterating over per-body incident constraint rows.
//! 4. Factor `A = W + rho * D` via pure-Rust SPD Cholesky with progressive diagonal shift retry,
//!    where `D = diag(d_i)` equilibrates row scales (grouped as an isotropic scalar per 3-row
//!    contact block so 2D elliptic Coulomb disk projection retains exact normality in the
//!    `D`-weighted metric).
//! 5. Iterate over-relaxed Proximal-ADMM dual updates to solve the complementarity / cone
//!    problem, optionally adapting `rho` in `[1e-6, 1e2]` with scaled dual rescaling.
//! 6. Recover post-constraint velocities `v_next = v_free + M^{-1} J^T z` and integrate poses
//!    on `SE(3)` via `x += h * v`, `q = unit(exp(h * w) * q)`.

use crate::newton_arch::{
    make_vec6, vec6_lin_ang, NewtonControl, NewtonJointKind, NewtonJointSpec, NewtonModel,
    NewtonState, NewtonStepStats, PhysicsSolver,
};
use fg_contact::pipeline::{ContactPointRs, ContactsBuffer};
use fg_math::{Mat3, Quat, Se3, SolRefImp, Vec3, Vec6};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

const MAX_BAUMGARTE_LIN: f64 = 10.0;
const MAX_BAUMGARTE_ANG: f64 = 10.0;
const RHO_MIN: f64 = 1e-6;
const RHO_MAX: f64 = 1e2;
const ADAPTIVE_RHO_INTERVAL: usize = 8;
const ADAPTIVE_RHO_RATIO: f64 = 10.0;
const RESTITUTION_VEL_THRESHOLD: f64 = 0.1;
const DEFAULT_UNBOUNDED_MOTOR_FORCE: f64 = 1.0e6;
const MIN_DIAG_SCALE: f64 = 1.0e-6;

/// Configuration parameters for [`KaminoSolverRs`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct KaminoConfig {
    /// Number of equal substeps per [`PhysicsSolver::step`] call.
    pub substeps: usize,
    /// Maximum Proximal-ADMM iterations per substep.
    pub max_iters: usize,
    /// Initial dimensionless ADMM penalty parameter (scaled by Delassus diagonal `D`).
    pub rho: f64,
    /// Over-relaxation factor `alpha in (0, 2)` for ADMM primal-dual acceleration.
    pub alpha_overrelax: f64,
    /// Primal infinity-norm residual tolerance `||z_next - lambda_hat||_inf`.
    pub tol_primal: f64,
    /// Dual infinity-norm residual tolerance `||rho * D * (z_next - z)||_inf`.
    pub tol_dual: f64,
    /// Default Baumgarte error reduction parameter in `[0, 1]`.
    pub erp: f64,
    /// Default constraint force mixing regularization (applied as `cfm / h`).
    pub cfm: f64,
    /// Enable scale-invariant adaptive `rho` updates with Cholesky re-factorization.
    pub adaptive_rho: bool,
    /// Enable exact momentum-conserving implicit midpoint gyroscopic solve.
    pub use_gyroscopic: bool,
    /// Enable 4-row Coulomb+torsion contact blocks using contact `mu_torsion`.
    pub enable_torsional_friction: bool,
    /// Use per-contact material `solref`/`solimp` compliance instead of global `erp`/`cfm`.
    pub use_material_solref: bool,
    /// Reuse converged ADMM dual/impulse vectors across substeps and steps.
    pub warm_start: bool,
}

impl Default for KaminoConfig {
    fn default() -> Self {
        Self {
            substeps: 4,
            max_iters: 80,
            rho: 1e-2,
            alpha_overrelax: 1.6,
            tol_primal: 1e-6,
            tol_dual: 1e-6,
            erp: 0.2,
            cfm: 1e-8,
            adaptive_rho: true,
            use_gyroscopic: true,
            enable_torsional_friction: false,
            use_material_solref: false,
            warm_start: true,
        }
    }
}

fn kamino_model_fingerprint(model: &NewtonModel) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |hash: &mut u64, v: u64| {
        *hash ^= v;
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, model.n_worlds() as u64);
    mix(&mut h, model.bodies.len() as u64);
    mix(&mut h, model.joints.len() as u64);
    mix(&mut h, model.colliders.len() as u64);
    for b in &model.bodies {
        mix(&mut h, b.world_id as u64);
        mix(&mut h, u64::from(b.is_static));
        mix(&mut h, b.mass.to_bits());
    }
    for j in &model.joints {
        mix(&mut h, j.world_id as u64);
        mix(&mut h, j.kind as u64);
        mix(&mut h, j.body_a as u64);
        mix(&mut h, j.body_b.unwrap_or(usize::MAX) as u64);
    }
    h
}

/// Pure-Rust FP64 maximal-coordinate closed-loop + Proximal-ADMM rigid-body solver.
#[derive(Clone, Debug, Default)]
pub struct KaminoSolverRs {
    pub cfg: KaminoConfig,
    warm_cache: Vec<HashMap<u64, (f64, f64)>>,
    last_rho: Vec<f64>,
    model_fingerprint: u64,
}

impl KaminoSolverRs {
    /// Construct a new [`KaminoSolverRs`] with the supplied configuration.
    pub fn new(cfg: KaminoConfig) -> Self {
        Self {
            cfg,
            warm_cache: Vec::new(),
            last_rho: Vec::new(),
            model_fingerprint: 0,
        }
    }

    /// Clear all cached per-world ADMM warm-start dual/impulse entries.
    pub fn clear_warm_start(&mut self) {
        for cache in &mut self.warm_cache {
            cache.clear();
        }
        self.last_rho.clear();
        self.model_fingerprint = 0;
    }
}

impl PhysicsSolver for KaminoSolverRs {
    fn name(&self) -> &'static str {
        "kamino_admm"
    }

    fn step(
        &mut self,
        model: &NewtonModel,
        state_in: &NewtonState,
        state_out: &mut NewtonState,
        control: &NewtonControl,
        contacts: &ContactsBuffer,
        dt: f64,
    ) -> Result<NewtonStepStats, String> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(format!("kamino_admm requires finite dt > 0, got {dt}"));
        }
        let n_worlds = model.n_worlds();
        if n_worlds == 0 {
            return Err("kamino_admm requires at least 1 world".to_string());
        }
        if model.world_body_ranges.len() != n_worlds {
            return Err(format!(
                "kamino_admm: world_body_ranges len {} != n_worlds {n_worlds}",
                model.world_body_ranges.len()
            ));
        }
        let n_bodies = model.bodies.len();
        if state_in.body_pose.len() != n_bodies || state_in.body_vel.len() != n_bodies {
            return Err(format!(
                "kamino_admm: state_in body buffers ({}, {}) != model.bodies len {n_bodies}",
                state_in.body_pose.len(),
                state_in.body_vel.len()
            ));
        }

        // Preserve non-rigid domains (`particle_*`, `cable_*`, `body_ext_wrench`) verbatim.
        state_out.copy_from(state_in);

        let cfg = sanitize_config(&self.cfg);
        let h = dt / (cfg.substeps as f64);

        let fp = kamino_model_fingerprint(model);
        if self.model_fingerprint != fp || self.warm_cache.len() != n_worlds {
            self.warm_cache.clear();
            self.warm_cache.resize_with(n_worlds, HashMap::new);
            self.last_rho.clear();
            self.last_rho.resize(n_worlds, cfg.rho);
            self.model_fingerprint = fp;
        }
        if !cfg.warm_start {
            for cache in &mut self.warm_cache {
                cache.clear();
            }
            self.last_rho.fill(cfg.rho);
        }

        let world_outputs: Vec<WorldStepOutput> = if n_worlds >= 2 {
            self.warm_cache
                .par_iter_mut()
                .zip(self.last_rho.par_iter_mut())
                .enumerate()
                .map(|(w, (warm, last_rho))| {
                    step_world(
                        w,
                        model,
                        state_in,
                        control,
                        contacts.for_world(w),
                        &cfg,
                        h,
                        warm,
                        last_rho,
                    )
                })
                .collect::<Result<Vec<_>, String>>()?
        } else {
            vec![step_world(
                0,
                model,
                state_in,
                control,
                contacts.for_world(0),
                &cfg,
                h,
                &mut self.warm_cache[0],
                &mut self.last_rho[0],
            )?]
        };

        let mut max_iters_used = 0usize;
        let mut max_primal = 0.0_f64;
        let mut max_dual = 0.0_f64;
        let mut total_contacts = 0usize;
        let mut total_ke = 0.0_f64;
        let mut all_converged = true;

        for out in world_outputs {
            let b_end = out.body_start + out.poses.len();
            state_out.body_pose[out.body_start..b_end].copy_from_slice(&out.poses);
            state_out.body_vel[out.body_start..b_end].copy_from_slice(&out.vels);
            max_iters_used = max_iters_used.max(out.iterations);
            max_primal = max_primal.max(out.primal_residual);
            max_dual = max_dual.max(out.dual_residual);
            total_contacts += out.n_contacts;
            total_ke += out.kinetic_energy;
            all_converged &= out.converged;
        }

        state_out.time = state_in.time + dt;
        state_out.step_count = state_in.step_count + 1;

        Ok(NewtonStepStats {
            solver_name: self.name().to_string(),
            substeps: cfg.substeps,
            iterations: max_iters_used,
            primal_residual: max_primal,
            dual_residual: max_dual,
            n_contacts: total_contacts,
            kinetic_energy: total_ke,
            max_penetration: contacts.max_penetration(),
            converged: all_converged,
        })
    }
}

#[derive(Copy, Clone)]
struct SanitizedConfig {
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
    warm_start: bool,
}

fn sanitize_config(cfg: &KaminoConfig) -> SanitizedConfig {
    SanitizedConfig {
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
        warm_start: cfg.warm_start,
    }
}

#[derive(Copy, Clone)]
enum RowKind {
    Bilateral,
    /// Complementarity row `J v^+ + b >= 0` with impulse `lambda >= 0`.
    UnilateralPos,
    /// Complementarity row `J v^+ + b <= 0` with impulse `lambda <= 0`.
    UnilateralNeg,
    /// Box-clamped motor impulse in `[-limit, +limit]`.
    Motor { limit: f64 },
    /// Normal row of a 3-row (or 4-row with torsion) Coulomb contact block.
    ContactNormal {
        mu_fwd: f64,
        mu_bwd: f64,
        mu_lat: f64,
        mu_torsion: f64,
        fwd_on_b: bool,
        has_torsion: bool,
    },
    /// Tangent row projected jointly with its preceding [`RowKind::ContactNormal`].
    ContactTangent,
    /// Torsional spin row projected jointly with its preceding [`RowKind::ContactNormal`].
    ContactTorsion,
}

#[derive(Copy, Clone)]
struct ConstraintRow {
    /// Local body index on side A (`None` when side A is an external static anchor).
    body_a: Option<usize>,
    /// Local body index on side B (`None` for world anchor or external static anchor).
    body_b: Option<usize>,
    j_a: Vec6,
    j_b: Vec6,
    /// Combined free velocity plus stabilization bias: `g = J v_free + b`.
    rhs: f64,
    /// Impulse-level diagonal compliance (`cfm / h`, or `1 / (h * (kd + h * kp))` for PD motors).
    cfm_eff: f64,
    kind: RowKind,
    /// Deterministic cross-step cache key (high bit 1 for joints, 0 for contacts).
    row_key: u64,
}

/// Cached local anchor offsets so multi-substep contacts update lever arms and gap drift cleanly.
#[derive(Copy, Clone)]
struct ContactCache {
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
    contact_key: u64,
}

struct WorldStepOutput {
    body_start: usize,
    poses: Vec<Se3>,
    vels: Vec<Vec6>,
    iterations: usize,
    primal_residual: f64,
    dual_residual: f64,
    n_contacts: usize,
    kinetic_energy: f64,
    converged: bool,
}

struct AdmmWorkspace {
    w: Vec<f64>,
    l_mat: Vec<f64>,
    diag_d: Vec<f64>,
    minv_jt_a: Vec<Vec6>,
    minv_jt_b: Vec<Vec6>,
    body_rows: Vec<Vec<(usize, bool)>>,
    lam_hat: Vec<f64>,
    lam_bar: Vec<f64>,
    z: Vec<f64>,
    z_next: Vec<f64>,
    u: Vec<f64>,
    admm_rhs: Vec<f64>,
    chol_y: Vec<f64>,
}

impl AdmmWorkspace {
    fn new(n_local_bodies: usize) -> Self {
        Self {
            w: Vec::new(),
            l_mat: Vec::new(),
            diag_d: Vec::new(),
            minv_jt_a: Vec::new(),
            minv_jt_b: Vec::new(),
            body_rows: vec![Vec::new(); n_local_bodies],
            lam_hat: Vec::new(),
            lam_bar: Vec::new(),
            z: Vec::new(),
            z_next: Vec::new(),
            u: Vec::new(),
            admm_rhs: Vec::new(),
            chol_y: Vec::new(),
        }
    }

    fn prepare(&mut self, m: usize) {
        self.w.clear();
        self.w.resize(m * m, 0.0);
        self.l_mat.resize(m * m, 0.0);
        self.diag_d.resize(m, 1.0);
        self.minv_jt_a.clear();
        self.minv_jt_a.resize(m, Vec6::ZERO);
        self.minv_jt_b.clear();
        self.minv_jt_b.resize(m, Vec6::ZERO);
        for list in &mut self.body_rows {
            list.clear();
        }
        self.lam_hat.resize(m, 0.0);
        self.lam_bar.resize(m, 0.0);
        self.z.clear();
        self.z.resize(m, 0.0);
        self.z_next.resize(m, 0.0);
        self.u.clear();
        self.u.resize(m, 0.0);
        self.admm_rhs.resize(m, 0.0);
        self.chol_y.resize(m, 0.0);
    }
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
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_contact_key(collider_a: usize, collider_b: usize, pt_slot: usize) -> u64 {
    let h1 = splitmix64(collider_a as u64);
    let h2 = splitmix64(h1 ^ (collider_b as u64).rotate_left(21));
    splitmix64(h2 ^ (pt_slot as u64).rotate_left(42))
}

#[inline]
fn joint_row_key(j_idx: usize, sub_row: u64) -> u64 {
    (1u64 << 63) | ((j_idx as u64) << 8) | (sub_row & 0xFF)
}

#[inline]
fn contact_row_key(contact_key: u64, sub_row: u64) -> u64 {
    ((contact_key << 4) & !(1u64 << 63)) | (sub_row & 0xF)
}

/// Convert MuJoCo `(solref, solimp)` material parameters into effective `(erp_eff, cfm_eff)`
/// for an impulse-level contact normal row with Delassus diagonal `w_ii = J M^{-1} J^T` at
/// substep duration `h`.
pub(crate) fn compute_solref_solimp_erp_cfm(
    solref: [f64; 2],
    solimp: [f64; 5],
    pen: f64,
    h: f64,
    default_erp: f64,
    default_cfm: f64,
    w_ii: f64,
) -> (f64, f64) {
    let fallback = (default_erp, default_cfm / h);
    if !h.is_finite()
        || h <= 0.0
        || !pen.is_finite()
        || !solref.iter().all(|v| v.is_finite())
        || !solimp.iter().all(|v| v.is_finite())
        || (solref[0] == 0.0 && solref[1] == 0.0)
    {
        return fallback;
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
    let eff_mass = if w_ii.is_finite() && w_ii > 1e-12 {
        1.0 / w_ii
    } else {
        1.0
    };
    let (k_phys, b_phys) = sri.to_force_stiffness_damping(pen.max(0.0), eff_mass, h);
    if !k_phys.is_finite() || !b_phys.is_finite() || k_phys < 0.0 || b_phys < 0.0 {
        return fallback;
    }
    let denom = (b_phys + h * k_phys).max(1e-12);
    let erp_eff = (h * k_phys / denom).clamp(1e-3, 0.99);
    let soft_cfm = 1.0 / (h * denom);
    let base_cfm = default_cfm / h;
    let cfm_cap = 1e4 * w_ii.max(1.0);
    let cfm_eff = if soft_cfm.is_finite() && soft_cfm >= 0.0 {
        base_cfm + soft_cfm.min(cfm_cap)
    } else {
        base_cfm
    };
    (erp_eff, cfm_eff.max(0.0))
}

#[inline]
fn orthonormal_basis(n_raw: Vec3) -> (Vec3, Vec3, Vec3) {
    let n = n_raw.normalized_or(Vec3::EZ);
    let ref_v = if n.x().abs() < 0.9 {
        Vec3::EX
    } else {
        Vec3::EY
    };
    let t1 = ref_v.cross(n).normalized_or(Vec3::EX);
    let t2 = n.cross(t1).normalized_or(Vec3::EY);
    (n, t1, t2)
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

/// Advance body-frame angular velocity via implicit midpoint Euler:
/// `I_b (w_b - w0) + h * w_m x (I_b w_m) - h * tau_b = 0`, where `w_m = 0.5 * (w0 + w_b)`.
/// For torque-free rotation (`tau_b == 0`), both `||I_b w_b||` and `w_b^T I_b w_b` are
/// conserved to machine precision.
fn solve_gyroscopic_midpoint(i_body: Vec3, w0: Vec3, tau_b: Vec3, h: f64) -> Vec3 {
    let i_mat = Mat3::diag(i_body.0);
    let inv_i = Vec3::new(1.0 / i_body.x(), 1.0 / i_body.y(), 1.0 / i_body.z());
    let mul_i = |v: Vec3| Vec3::new(i_body.x() * v.x(), i_body.y() * v.y(), i_body.z() * v.z());
    let mul_inv_i = |v: Vec3| Vec3::new(inv_i.x() * v.x(), inv_i.y() * v.y(), inv_i.z() * v.z());

    let l0 = mul_i(w0);
    let h_tau = tau_b * h;
    let scale = (l0 + h_tau).norm().max(1.0);
    let tol = 1e-13 * scale;

    // Explicit Euler predictor yields an O(h^2) starting point for quadratic Newton convergence.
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
        // Exact Jacobian: J = I_b + 0.5 * h * ([w_m]_x I_b - [I_b w_m]_x).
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

    if vec3_is_finite(w) {
        w
    } else {
        w0 + mul_inv_i(h_tau)
    }
}

/// Overflow-safe Euclidean projection of `(yt1, yt2)` onto the 2D Coulomb ellipse
/// `(x / r1)^2 + (y / r2)^2 <= 1` with `r1 = mu_fwd * zn`, `r2 = mu_lat * zn`.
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

    // Exact isotropic fast path when mu_fwd == mu_lat.
    if (s1 - s2).abs() <= 1e-12 {
        let scale = 1.0 / e;
        return (yt1 * scale, yt2 * scale);
    }

    // Anisotropic ellipse: safeguarded Newton-bisection for unique multiplier t > 0 satisfying
    // g(t) = (s1 * y1 / (s1^2 + t))^2 + (s2 * y2 / (s2^2 + t))^2 - 1 = 0.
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

/// Project `(yt1, yt2)` onto the asymmetric 2D Coulomb ellipse formed by two half-ellipses
/// sharing lateral semi-axis `r_lat` along `t2` and using `r_fwd`/`r_bwd` along `t1`.
///
/// With `v_next = v_free + M^{-1} J^T z`, positive `z_t1` pushes body B in `+t1` and body A
/// in `-t1`, so resisting forward slip along `+t1` corresponds to `yt1 <= 0` when `fwd_on_b`
/// is `true` and `yt1 >= 0` when `fwd_on_b` is `false`.
fn project_asymmetric_elliptic_disk(
    yt1: f64,
    yt2: f64,
    r_fwd: f64,
    r_bwd: f64,
    r_lat: f64,
    fwd_on_b: bool,
) -> (f64, f64) {
    if (r_fwd - r_bwd).abs() <= 1e-12 {
        return project_elliptic_disk(yt1, yt2, r_fwd, r_lat);
    }
    let r1 = if fwd_on_b {
        if yt1 <= 0.0 {
            r_fwd
        } else {
            r_bwd
        }
    } else if yt1 >= 0.0 {
        r_fwd
    } else {
        r_bwd
    };
    project_elliptic_disk(yt1, yt2, r1, r_lat)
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
    Err("kamino_admm: SPD Cholesky factorization failed after diagonal shifts".to_string())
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

fn build_contact_cache(
    contacts: &[ContactPointRs],
    b_start: usize,
    b_end: usize,
    is_static: &[bool],
    poses: &[Se3],
) -> Vec<ContactCache> {
    let mut cache = Vec::with_capacity(contacts.len());
    let mut pair_counts: HashMap<(usize, usize), usize> = HashMap::new();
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

        let (normal, t1, t2) = match c.tangent_hint {
            Some(hint) if vec3_is_finite(hint) => {
                let n = c.normal_a_to_b.normalized_or(Vec3::EZ);
                let h_proj = hint - n * hint.dot(n);
                if vec3_is_finite(h_proj) && h_proj.norm_sq() > 1e-18 {
                    let t1 = h_proj.normalized();
                    let t2 = n.cross(t1).normalized_or(Vec3::EY);
                    (n, t1, t2)
                } else {
                    orthonormal_basis(c.normal_a_to_b)
                }
            }
            _ => orthonormal_basis(c.normal_a_to_b),
        };
        let r_a_local = match local_a {
            Some(la) => poses[la].rot.inv_rotate(c.point_world - poses[la].pos),
            None => c.point_world,
        };
        let r_b_local = match local_b {
            Some(lb) => poses[lb].rot.inv_rotate(c.point_world - poses[lb].pos),
            None => c.point_world,
        };
        let mu_fwd = if c.mu_fwd.is_finite() {
            c.mu_fwd.max(0.0)
        } else {
            0.0
        };
        let mu_bwd = if c.mu_bwd.is_finite() {
            c.mu_bwd.max(0.0)
        } else {
            mu_fwd
        };
        let mu_lat = if c.mu_lat.is_finite() {
            c.mu_lat.max(0.0)
        } else {
            0.0
        };
        let mu_torsion = if c.mu_torsion.is_finite() {
            c.mu_torsion.max(0.0)
        } else {
            0.0
        };
        let restitution = if c.restitution.is_finite() {
            c.restitution.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pt_slot = {
            let cnt = pair_counts.entry((c.collider_a, c.collider_b)).or_insert(0);
            let slot = *cnt;
            *cnt += 1;
            slot
        };
        let contact_key = hash_contact_key(c.collider_a, c.collider_b, pt_slot);

        cache.push(ContactCache {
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
            restitution,
            solref: c.solref,
            solimp: c.solimp,
            contact_key,
        });
    }
    cache
}

#[allow(clippy::too_many_arguments)]
fn push_joint_rows(
    j: &NewtonJointSpec,
    j_idx: usize,
    b_start: usize,
    b_end: usize,
    is_static: &[bool],
    poses: &[Se3],
    v_free: &[Vec6],
    control: &NewtonControl,
    cfg: &SanitizedConfig,
    h: f64,
    rows: &mut Vec<ConstraintRow>,
) -> Result<(), String> {
    if j.body_a < b_start || j.body_a >= b_end {
        return Err(format!(
            "kamino_admm: joint[{j_idx}] body_a {} outside world range [{b_start}, {b_end})",
            j.body_a
        ));
    }
    let la = j.body_a - b_start;
    let lb = match j.body_b {
        Some(gb) => {
            if gb < b_start || gb >= b_end {
                return Err(format!(
                    "kamino_admm: joint[{j_idx}] body_b {gb} outside world range [{b_start}, {b_end})"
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

    let mut sub_row = 0u64;
    let push_lin = |rows: &mut Vec<ConstraintRow>, sub_row: &mut u64, dir: Vec3, err: f64| {
        let j_a = make_vec6(-dir, -(r_a.cross(dir)));
        let j_b = if row_b.is_some() {
            make_vec6(dir, r_b.cross(dir))
        } else {
            Vec6::ZERO
        };
        let bias = (erp_j * inv_h * err).clamp(-MAX_BAUMGARTE_LIN, MAX_BAUMGARTE_LIN);
        let rhs = j_a.dot(vfa) + j_b.dot(vfb) + bias;
        let row_key = joint_row_key(j_idx, *sub_row);
        *sub_row += 1;
        rows.push(ConstraintRow {
            body_a: row_a,
            body_b: row_b,
            j_a,
            j_b,
            rhs,
            cfm_eff,
            kind: RowKind::Bilateral,
            row_key,
        });
    };

    let push_ang = |rows: &mut Vec<ConstraintRow>, sub_row: &mut u64, dir: Vec3, err: f64| {
        let j_a = make_vec6(Vec3::ZERO, -dir);
        let j_b = if row_b.is_some() {
            make_vec6(Vec3::ZERO, dir)
        } else {
            Vec6::ZERO
        };
        let bias = (erp_j * inv_h * err).clamp(-MAX_BAUMGARTE_ANG, MAX_BAUMGARTE_ANG);
        let rhs = j_a.dot(vfa) + j_b.dot(vfb) + bias;
        let row_key = joint_row_key(j_idx, *sub_row);
        *sub_row += 1;
        rows.push(ConstraintRow {
            body_a: row_a,
            body_b: row_b,
            j_a,
            j_b,
            rhs,
            cfm_eff,
            kind: RowKind::Bilateral,
            row_key,
        });
    };

    let push_limit_and_motor = |rows: &mut Vec<ConstraintRow>,
                                j_a: Vec6,
                                j_b: Vec6,
                                coord: f64,
                                max_bias: f64| {
        if let Some(lo) = j.limit_lower {
            if lo.is_finite() && coord < lo {
                let bias = (erp_j * inv_h * (coord - lo)).clamp(-max_bias, 0.0);
                let rhs = j_a.dot(vfa) + j_b.dot(vfb) + bias;
                rows.push(ConstraintRow {
                    body_a: row_a,
                    body_b: row_b,
                    j_a,
                    j_b,
                    rhs,
                    cfm_eff,
                    kind: RowKind::UnilateralPos,
                    row_key: joint_row_key(j_idx, 10),
                });
            }
        }
        if let Some(hi) = j.limit_upper {
            if hi.is_finite() && coord > hi {
                let bias = (erp_j * inv_h * (coord - hi)).clamp(0.0, max_bias);
                let rhs = j_a.dot(vfa) + j_b.dot(vfb) + bias;
                rows.push(ConstraintRow {
                    body_a: row_a,
                    body_b: row_b,
                    j_a,
                    j_b,
                    rhs,
                    cfm_eff,
                    kind: RowKind::UnilateralNeg,
                    row_key: joint_row_key(j_idx, 11),
                });
            }
        }

        let kp = if j.motor_kp.is_finite() {
            j.motor_kp.max(0.0)
        } else {
            0.0
        };
        let kd = if j.motor_kd.is_finite() {
            j.motor_kd.max(0.0)
        } else {
            0.0
        };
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
                // Exact implicit PD: lambda = h * (kp * (q_des - (q + h*qd^+)) + kd * (qd_des - qd^+)).
                let k_eff = kd + h * kp;
                let v_target = (kp * (q_des - coord) + kd * qd_des) / k_eff;
                (-v_target, 1.0 / (h * k_eff))
            } else {
                (-qd_des, cfm_eff)
            };
            let rhs = j_a.dot(vfa) + j_b.dot(vfb) + bias;
            rows.push(ConstraintRow {
                body_a: row_a,
                body_b: row_b,
                j_a,
                j_b,
                rhs,
                cfm_eff: motor_cfm,
                kind: RowKind::Motor { limit },
                row_key: joint_row_key(j_idx, 12),
            });
        }
    };

    let delta_p = p_b - p_a;
    let q_fa = pose_a.rot.mul(j.local_rot_a.normalized()).normalized();
    let q_fb = pose_b.rot.mul(j.local_rot_b.normalized()).normalized();

    match j.kind {
        NewtonJointKind::Spherical => {
            push_lin(rows, &mut sub_row, Vec3::EX, delta_p.x());
            push_lin(rows, &mut sub_row, Vec3::EY, delta_p.y());
            push_lin(rows, &mut sub_row, Vec3::EZ, delta_p.z());
        }
        NewtonJointKind::Revolute => {
            push_lin(rows, &mut sub_row, Vec3::EX, delta_p.x());
            push_lin(rows, &mut sub_row, Vec3::EY, delta_p.y());
            push_lin(rows, &mut sub_row, Vec3::EZ, delta_p.z());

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
            push_ang(rows, &mut sub_row, t1, t1.dot(e_align));
            push_ang(rows, &mut sub_row, t2, t2.dot(e_align));

            let q_rel = q_fb.mul(q_fa.conj()).canonical();
            let theta = 2.0 * a_w.dot(q_rel.vec()).atan2(q_rel.w());
            let j_a_h = make_vec6(Vec3::ZERO, -a_w);
            let j_b_h = if row_b.is_some() {
                make_vec6(Vec3::ZERO, a_w)
            } else {
                Vec6::ZERO
            };
            push_limit_and_motor(rows, j_a_h, j_b_h, theta, MAX_BAUMGARTE_ANG);
        }
        NewtonJointKind::Prismatic => {
            let axis_a = pose_a
                .rot
                .rotate(j.local_axis_a.normalized_or(Vec3::EZ))
                .normalized_or(Vec3::EZ);
            let (a_w, t1, t2) = orthonormal_basis(axis_a);
            push_lin(rows, &mut sub_row, t1, t1.dot(delta_p));
            push_lin(rows, &mut sub_row, t2, t2.dot(delta_p));

            let phi_err = q_fb.mul(q_fa.conj()).log();
            push_ang(rows, &mut sub_row, Vec3::EX, phi_err.x());
            push_ang(rows, &mut sub_row, Vec3::EY, phi_err.y());
            push_ang(rows, &mut sub_row, Vec3::EZ, phi_err.z());

            let slide = a_w.dot(delta_p);
            let j_a_s = make_vec6(-a_w, -(r_a.cross(a_w)));
            let j_b_s = if row_b.is_some() {
                make_vec6(a_w, r_b.cross(a_w))
            } else {
                Vec6::ZERO
            };
            push_limit_and_motor(rows, j_a_s, j_b_s, slide, MAX_BAUMGARTE_LIN);
        }
        NewtonJointKind::Fixed => {
            push_lin(rows, &mut sub_row, Vec3::EX, delta_p.x());
            push_lin(rows, &mut sub_row, Vec3::EY, delta_p.y());
            push_lin(rows, &mut sub_row, Vec3::EZ, delta_p.z());
            let phi_err = q_fb.mul(q_fa.conj()).log();
            push_ang(rows, &mut sub_row, Vec3::EX, phi_err.x());
            push_ang(rows, &mut sub_row, Vec3::EY, phi_err.y());
            push_ang(rows, &mut sub_row, Vec3::EZ, phi_err.z());
        }
        NewtonJointKind::Distance => {
            let dist = delta_p.norm();
            let dir = if dist > 1e-12 {
                delta_p / dist
            } else {
                Vec3::EX
            };
            push_lin(rows, &mut sub_row, dir, dist - j.target_distance);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_contact_rows(
    cc: &ContactCache,
    poses: &[Se3],
    v_curr: &[Vec6],
    v_free: &[Vec6],
    inv_mass: &[f64],
    inv_i_world: &[Mat3],
    is_static: &[bool],
    cfg: &SanitizedConfig,
    h: f64,
    rows: &mut Vec<ConstraintRow>,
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

    // Track gap evolution along `normal_a_to_b` across substeps without re-pumping Baumgarte bias.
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
    let (bias_n, cfm_n) = if pen >= 0.0 {
        let (erp_n, cfm_eff_n) = if cfg.use_material_solref {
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
            compute_solref_solimp_erp_cfm(cc.solref, cc.solimp, pen, h, cfg.erp, cfg.cfm, w_ii)
        } else {
            (cfg.erp, cfm_t)
        };
        let baumgarte = (erp_n / h * pen).min(MAX_BAUMGARTE_LIN);
        let bounce = if cc.restitution > 0.0 && vn_pre < -RESTITUTION_VEL_THRESHOLD {
            -cc.restitution * vn_pre
        } else {
            0.0
        };
        (-baumgarte.max(bounce), cfm_eff_n)
    } else {
        // Speculative proximity contact: activate only if free motion closes the gap within `h`.
        (-pen / h, cfm_t)
    };

    let has_torsion = cfg.enable_torsional_friction && cc.mu_torsion > 0.0;
    rows.push(ConstraintRow {
        body_a: cc.local_a,
        body_b: cc.local_b,
        j_a: ja_n,
        j_b: jb_n,
        rhs: ja_n.dot(vfa) + jb_n.dot(vfb) + bias_n,
        cfm_eff: cfm_n,
        kind: RowKind::ContactNormal {
            mu_fwd: cc.mu_fwd,
            mu_bwd: cc.mu_bwd,
            mu_lat: cc.mu_lat,
            mu_torsion: cc.mu_torsion,
            fwd_on_b: cc.fwd_on_b,
            has_torsion,
        },
        row_key: contact_row_key(cc.contact_key, 0),
    });

    for (t_idx, &t) in [cc.t1, cc.t2].iter().enumerate() {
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
        rows.push(ConstraintRow {
            body_a: cc.local_a,
            body_b: cc.local_b,
            j_a: ja_t,
            j_b: jb_t,
            rhs: ja_t.dot(vfa) + jb_t.dot(vfb),
            cfm_eff: cfm_t,
            kind: RowKind::ContactTangent,
            row_key: contact_row_key(cc.contact_key, (t_idx as u64) + 1),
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
        rows.push(ConstraintRow {
            body_a: cc.local_a,
            body_b: cc.local_b,
            j_a: ja_spin,
            j_b: jb_spin,
            rhs: ja_spin.dot(vfa) + jb_spin.dot(vfb),
            cfm_eff: cfm_t,
            kind: RowKind::ContactTorsion,
            row_key: contact_row_key(cc.contact_key, 3),
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn step_world(
    world_id: usize,
    model: &NewtonModel,
    state_in: &NewtonState,
    control: &NewtonControl,
    world_contacts: &[ContactPointRs],
    cfg: &SanitizedConfig,
    h: f64,
    warm: &mut HashMap<u64, (f64, f64)>,
    last_rho: &mut f64,
) -> Result<WorldStepOutput, String> {
    let (b_start, b_end) = model.world_body_ranges[world_id];
    let (j_start, j_end) = model.world_joint_ranges.get(world_id).copied().unwrap_or((0, 0));
    if b_start > b_end || b_end > model.bodies.len() {
        return Err(format!(
            "kamino_admm: world[{world_id}] invalid body range ({b_start}, {b_end})"
        ));
    }
    if j_start > j_end || j_end > model.joints.len() {
        return Err(format!(
            "kamino_admm: world[{world_id}] invalid joint range ({j_start}, {j_end})"
        ));
    }

    let n_local = b_end - b_start;
    let gravity = model
        .world_gravity
        .get(world_id)
        .copied()
        .unwrap_or(Vec3::ZERO);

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
        let w_state = state_in
            .body_ext_wrench
            .get(gb)
            .copied()
            .unwrap_or(Vec6::ZERO);
        let w_ctrl = control
            .body_wrench_ext
            .get(gb)
            .copied()
            .unwrap_or(Vec6::ZERO);
        ext_wrench.push(w_state + w_ctrl);

        if !vec3_is_finite(poses[i].pos)
            || !poses[i].rot.0.iter().all(|v| v.is_finite())
            || !vec6_is_finite(vels[i])
        {
            return Err(format!(
                "kamino_admm: world[{world_id}] body[{gb}] contains non-finite state"
            ));
        }
    }

    let contact_cache = build_contact_cache(world_contacts, b_start, b_end, &is_static, &poses);

    let mut inv_i_world = vec![Mat3::ZERO; n_local];
    let mut v_free = vec![Vec6::ZERO; n_local];
    let mut ff_wrench = vec![Vec6::ZERO; n_local];
    let contact_stride = if cfg.enable_torsional_friction { 4 } else { 3 };
    let mut rows: Vec<ConstraintRow> = Vec::with_capacity(
        (j_end - j_start) * 6 + contact_cache.len() * contact_stride,
    );
    let mut ws = AdmmWorkspace::new(n_local);

    let mut max_iters_used = 0usize;
    let mut last_primal = 0.0_f64;
    let mut last_dual = 0.0_f64;
    let mut all_converged = true;

    for sub in 0..cfg.substeps {
        // 0. Optional feedforward joint torque / force along Revolute & Prismatic axes.
        ff_wrench.fill(Vec6::ZERO);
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

        // 1. Unconstrained free velocity with exact implicit midpoint gyroscopic step.
        for i in 0..n_local {
            if is_static[i] {
                inv_i_world[i] = Mat3::ZERO;
                v_free[i] = vels[i];
                continue;
            }
            let q = poses[i].rot.normalized();
            inv_i_world[i] = body_inertia_world_inv(q, inv_i_body_vec[i]);
            let (vn, wn) = vec6_lin_ang(vels[i]);
            let (f_ext, tau_ext) = vec6_lin_ang(ext_wrench[i] + ff_wrench[i]);

            let vf = (vn + (gravity + f_ext * inv_mass[i]) * h) * lin_damp[i];
            let wf = if cfg.use_gyroscopic {
                let w0_b = q.inv_rotate(wn);
                let tau_b = q.inv_rotate(tau_ext);
                let w1_b = solve_gyroscopic_midpoint(i_body_vec[i], w0_b, tau_b, h);
                q.rotate(w1_b) * ang_damp[i]
            } else {
                (wn + inv_i_world[i].mul_vec(tau_ext) * h) * ang_damp[i]
            };
            v_free[i] = make_vec6(vf, wf);
        }

        // 2. Assemble sparse constraint Jacobian rows (bilateral joints + contacts).
        rows.clear();
        for j_idx in j_start..j_end {
            push_joint_rows(
                &model.joints[j_idx],
                j_idx,
                b_start,
                b_end,
                &is_static,
                &poses,
                &v_free,
                control,
                cfg,
                h,
                &mut rows,
            )?;
        }
        for cc in &contact_cache {
            push_contact_rows(
                cc,
                &poses,
                &vels,
                &v_free,
                &inv_mass,
                &inv_i_world,
                &is_static,
                cfg,
                h,
                &mut rows,
            );
        }

        let m = rows.len();
        if m == 0 {
            last_primal = 0.0;
            last_dual = 0.0;
            if cfg.warm_start {
                warm.clear();
            }
            for i in 0..n_local {
                if !is_static[i] {
                    vels[i] = v_free[i];
                    poses[i] = poses[i].integrate_decoupled(vels[i], h);
                }
            }
            continue;
        }

        // 3. Sparse Delassus compliance matrix W = J M^{-1} J^T + diag(cfm_eff).
        ws.prepare(m);
        if cfg.warm_start && !warm.is_empty() {
            let contact_scale = if sub == 0 { 0.8 } else { 1.0 };
            for (ri, row) in rows.iter().enumerate() {
                if let Some(&(z0, u0)) = warm.get(&row.row_key) {
                    if z0.is_finite() && u0.is_finite() {
                        let scale = match row.kind {
                            RowKind::ContactNormal { .. }
                            | RowKind::ContactTangent
                            | RowKind::ContactTorsion => contact_scale,
                            RowKind::Bilateral
                            | RowKind::UnilateralPos
                            | RowKind::UnilateralNeg
                            | RowKind::Motor { .. } => 1.0,
                        };
                        ws.z[ri] = z0 * scale;
                        ws.u[ri] = u0 * scale;
                    }
                }
            }
        }
        for (ri, row) in rows.iter().enumerate() {
            if let Some(la) = row.body_a {
                if !is_static[la] {
                    ws.minv_jt_a[ri] = apply_minv_vec6(inv_mass[la], inv_i_world[la], row.j_a);
                    ws.body_rows[la].push((ri, false));
                }
            }
            if let Some(lb) = row.body_b {
                if !is_static[lb] {
                    ws.minv_jt_b[ri] = apply_minv_vec6(inv_mass[lb], inv_i_world[lb], row.j_b);
                    ws.body_rows[lb].push((ri, true));
                }
            }
        }
        for b in 0..n_local {
            if is_static[b] {
                continue;
            }
            let inc = &ws.body_rows[b];
            for &(ri, is_b_i) in inc {
                let minv_ji = if is_b_i {
                    ws.minv_jt_b[ri]
                } else {
                    ws.minv_jt_a[ri]
                };
                for &(rj, is_b_j) in inc {
                    if rj < ri {
                        continue;
                    }
                    let jj = if is_b_j { rows[rj].j_b } else { rows[rj].j_a };
                    ws.w[ri * m + rj] += jj.dot(minv_ji);
                }
            }
        }
        for ri in 0..m {
            ws.w[ri * m + ri] += rows[ri].cfm_eff;
            for rj in (ri + 1)..m {
                ws.w[rj * m + ri] = ws.w[ri * m + rj];
            }
        }

        // Diagonal preconditioning D: keep normal and torsion rows in their own units
        // (`kg^-1` vs `kg^-1 m^-2`), sharing a single scalar only across the 2D tangent ellipse.
        let mut ri = 0usize;
        while ri < m {
            match rows[ri].kind {
                RowKind::ContactNormal {
                    has_torsion: true, ..
                } if ri + 3 < m => {
                    let dn = ws.w[ri * m + ri].max(MIN_DIAG_SCALE);
                    let dt = ws.w[(ri + 1) * m + (ri + 1)]
                        .max(ws.w[(ri + 2) * m + (ri + 2)])
                        .max(MIN_DIAG_SCALE);
                    let ds = ws.w[(ri + 3) * m + (ri + 3)].max(MIN_DIAG_SCALE);
                    ws.diag_d[ri] = dn;
                    ws.diag_d[ri + 1] = dt;
                    ws.diag_d[ri + 2] = dt;
                    ws.diag_d[ri + 3] = ds;
                    ri += 4;
                }
                RowKind::ContactNormal { .. } if ri + 2 < m => {
                    let dn = ws.w[ri * m + ri].max(MIN_DIAG_SCALE);
                    let dt = ws.w[(ri + 1) * m + (ri + 1)]
                        .max(ws.w[(ri + 2) * m + (ri + 2)])
                        .max(MIN_DIAG_SCALE);
                    ws.diag_d[ri] = dn;
                    ws.diag_d[ri + 1] = dt;
                    ws.diag_d[ri + 2] = dt;
                    ri += 3;
                }
                _ => {
                    ws.diag_d[ri] = ws.w[ri * m + ri].max(MIN_DIAG_SCALE);
                    ri += 1;
                }
            }
        }

        // 4. Factor A = W + rho * D once, then run over-relaxed Proximal-ADMM dual loop.
        let mut rho = if cfg.warm_start && cfg.adaptive_rho && !warm.is_empty() {
            last_rho.clamp(RHO_MIN, RHO_MAX)
        } else {
            cfg.rho
        };
        factor_spd_preconditioned(&ws.w, &ws.diag_d, m, rho, &mut ws.l_mat)?;

        let mut iters_used = 0usize;
        let mut converged = false;
        let mut r_p = 0.0_f64;
        let mut r_d = 0.0_f64;

        for iter in 0..cfg.max_iters {
            iters_used = iter + 1;
            for i in 0..m {
                ws.admm_rhs[i] = -rows[i].rhs + rho * ws.diag_d[i] * (ws.z[i] - ws.u[i]);
            }
            solve_cholesky(&ws.l_mat, m, &ws.admm_rhs, &mut ws.chol_y, &mut ws.lam_hat);

            if ws.lam_hat.iter().any(|v| !v.is_finite()) {
                converged = false;
                r_p = f64::INFINITY;
                r_d = f64::INFINITY;
                break;
            }

            let one_m_alpha = 1.0 - cfg.alpha;
            for i in 0..m {
                ws.lam_bar[i] = cfg.alpha * ws.lam_hat[i] + one_m_alpha * ws.z[i];
            }

            // Cone / box / elliptic Coulomb projection: z_next = Proj_K(lam_bar + u).
            let mut i = 0usize;
            while i < m {
                let y = ws.lam_bar[i] + ws.u[i];
                match rows[i].kind {
                    RowKind::Bilateral => {
                        ws.z_next[i] = y;
                        i += 1;
                    }
                    RowKind::UnilateralPos => {
                        ws.z_next[i] = y.max(0.0);
                        i += 1;
                    }
                    RowKind::UnilateralNeg => {
                        ws.z_next[i] = y.min(0.0);
                        i += 1;
                    }
                    RowKind::Motor { limit } => {
                        ws.z_next[i] = y.clamp(-limit, limit);
                        i += 1;
                    }
                    RowKind::ContactNormal {
                        mu_fwd,
                        mu_bwd,
                        mu_lat,
                        mu_torsion,
                        fwd_on_b,
                        has_torsion,
                    } if i + 2 < m && (!has_torsion || i + 3 < m) => {
                        let zn = y.max(0.0);
                        let yt1 = ws.lam_bar[i + 1] + ws.u[i + 1];
                        let yt2 = ws.lam_bar[i + 2] + ws.u[i + 2];
                        let (zt1, zt2) = project_asymmetric_elliptic_disk(
                            yt1,
                            yt2,
                            mu_fwd * zn,
                            mu_bwd * zn,
                            mu_lat * zn,
                            fwd_on_b,
                        );
                        ws.z_next[i] = zn;
                        ws.z_next[i + 1] = zt1;
                        ws.z_next[i + 2] = zt2;
                        if has_torsion {
                            let y_spin = ws.lam_bar[i + 3] + ws.u[i + 3];
                            let lim_spin = mu_torsion * zn;
                            ws.z_next[i + 3] = y_spin.clamp(-lim_spin, lim_spin);
                            i += 4;
                        } else {
                            i += 3;
                        }
                    }
                    RowKind::ContactNormal { .. }
                    | RowKind::ContactTangent
                    | RowKind::ContactTorsion => {
                        ws.z_next[i] = y;
                        i += 1;
                    }
                }
            }

            r_p = 0.0;
            r_d = 0.0;
            let mut r_p_norm = 0.0_f64;
            let mut r_d_norm = 0.0_f64;
            for idx in 0..m {
                let di = ws.diag_d[idx];
                let d_sqrt = di.sqrt();
                ws.u[idx] += ws.lam_bar[idx] - ws.z_next[idx];
                let dp = (ws.z_next[idx] - ws.lam_hat[idx]).abs();
                let dz = (ws.z_next[idx] - ws.z[idx]).abs();
                r_p = r_p.max(dp);
                r_d = r_d.max(rho * di * dz);
                r_p_norm = r_p_norm.max(d_sqrt * dp);
                r_d_norm = r_d_norm.max(rho * d_sqrt * dz);
                ws.z[idx] = ws.z_next[idx];
            }

            if !r_p.is_finite() || !r_d.is_finite() {
                converged = false;
                break;
            }
            if r_p <= cfg.tol_primal && r_d <= cfg.tol_dual {
                converged = true;
                break;
            }

            if cfg.adaptive_rho && (iter + 1) % ADAPTIVE_RHO_INTERVAL == 0 && (iter + 1) < cfg.max_iters
            {
                let new_rho = if r_p_norm > ADAPTIVE_RHO_RATIO * r_d_norm
                    && r_p > cfg.tol_primal
                    && rho < RHO_MAX
                {
                    let ratio = (r_p_norm / r_d_norm.max(1e-30)).sqrt().clamp(2.0, 4.0);
                    (rho * ratio).min(RHO_MAX)
                } else if r_d_norm > ADAPTIVE_RHO_RATIO * r_p_norm
                    && r_d > cfg.tol_dual
                    && rho > RHO_MIN
                {
                    let ratio = (r_p_norm / r_d_norm.max(1e-30)).sqrt().clamp(0.25, 0.5);
                    (rho * ratio).max(RHO_MIN)
                } else {
                    rho
                };
                if (new_rho - rho).abs() > 1e-12 * rho {
                    let u_scale = rho / new_rho;
                    for ui in &mut ws.u {
                        *ui *= u_scale;
                    }
                    rho = new_rho;
                    factor_spd_preconditioned(&ws.w, &ws.diag_d, m, rho, &mut ws.l_mat)?;
                }
            }
        }

        max_iters_used = max_iters_used.max(iters_used);
        last_primal = r_p;
        last_dual = r_d;
        all_converged &= converged;

        if cfg.warm_start {
            warm.clear();
            *last_rho = rho;
            let u_save_scale = if cfg.adaptive_rho { 1.0 } else { rho / cfg.rho };
            for (ri, row) in rows.iter().enumerate() {
                let zi = ws.z[ri];
                let ui = ws.u[ri] * u_save_scale;
                if zi.is_finite() && ui.is_finite() {
                    warm.insert(row.row_key, (zi, ui));
                }
            }
        }

        // 5. Velocity recovery: v_next = v_free + M^{-1} J^T z.
        for i in 0..n_local {
            if !is_static[i] {
                vels[i] = v_free[i];
            }
        }
        for (ri, row) in rows.iter().enumerate() {
            let zi = ws.z[ri];
            if zi == 0.0 {
                continue;
            }
            if let Some(la) = row.body_a {
                if !is_static[la] {
                    vels[la] += ws.minv_jt_a[ri] * zi;
                }
            }
            if let Some(lb) = row.body_b {
                if !is_static[lb] {
                    vels[lb] += ws.minv_jt_b[ri] * zi;
                }
            }
        }

        // 6. SE(3) Lie-group integration: x += h * v, q = unit(exp(h * w) * q).
        for i in 0..n_local {
            if !is_static[i] {
                if !vec6_is_finite(vels[i]) {
                    return Err(format!(
                        "kamino_admm: world[{world_id}] body[{}] produced non-finite velocity",
                        b_start + i
                    ));
                }
                poses[i] = poses[i].integrate_decoupled(vels[i], h);
            }
        }
    }

    let mut ke = 0.0_f64;
    for i in 0..n_local {
        if is_static[i] {
            continue;
        }
        let spec = &model.bodies[b_start + i];
        let (v, w) = vec6_lin_ang(vels[i]);
        let wb = poses[i].rot.inv_rotate(w);
        let ib = spec.i_body;
        ke += 0.5 * spec.mass * v.norm_sq()
            + 0.5
                * (ib[0] * wb.x() * wb.x() + ib[1] * wb.y() * wb.y() + ib[2] * wb.z() * wb.z());
    }

    Ok(WorldStepOutput {
        body_start: b_start,
        poses,
        vels,
        iterations: max_iters_used,
        primal_residual: last_primal,
        dual_residual: last_dual,
        n_contacts: contact_cache.len(),
        kinetic_energy: ke,
        converged: all_converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::newton_arch::{NewtonBodySpec, NewtonModelBuilder};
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
    fn test_kamino_four_bar_closed_loop() {
        let mut builder = NewtonModelBuilder::new();
        let w = builder.add_world(Vec3::new(0.0, 0.0, -9.81));

        // Hanging parallelogram 4-bar linkage in the X-Z plane (hinge axis Y),
        // starting 60 deg below horizontal so gravity produces large smooth swinging
        // away from collinear singularities.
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
        let mut s0 = NewtonState::allocate_for(&model);
        let mut s1 = NewtonState::allocate_for(&model);
        let ctrl = NewtonControl::zero_for(&model);
        let empty_contacts = ContactsBuffer::new();
        let mut solver = KaminoSolverRs::new(KaminoConfig::default());

        let init_coupler_x = s0.body_pose[coupler].pos.x();
        let mut max_anchor_err = 0.0_f64;
        let mut max_swing_dx = 0.0_f64;

        for _ in 0..400 {
            let stats = solver
                .step(&model, &s0, &mut s1, &ctrl, &empty_contacts, 0.005)
                .expect("4-bar step must succeed");
            assert!(stats.kinetic_energy.is_finite());
            s0.swap(&mut s1);
            assert!(s0.is_finite());

            for j in &model.joints {
                let pa = s0.body_pose[j.body_a].transform_point(j.local_anchor_a);
                let pb = s0.body_pose[j.body_b.unwrap()].transform_point(j.local_anchor_b);
                max_anchor_err = max_anchor_err.max((pb - pa).norm());
            }
            max_swing_dx = max_swing_dx.max((s0.body_pose[coupler].pos.x() - init_coupler_x).abs());
        }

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
    fn test_kamino_torque_free_angular_momentum() {
        let mut builder = NewtonModelBuilder::new();
        let w = builder.add_world(Vec3::ZERO);
        builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "asymmetric_top".to_string(),
            mass: 1.0,
            i_body: [1.0, 2.0, 3.0],
            initial_pose: Se3::IDENTITY,
            initial_vel: make_vec6(Vec3::ZERO, Vec3::new(1.0, 1.0, 0.5)),
            linear_damping: 0.0,
            angular_damping: 0.0,
            ..Default::default()
        });

        let model = builder.finalize().expect("valid top model");
        let mut s0 = NewtonState::allocate_for(&model);
        let mut s1 = NewtonState::allocate_for(&model);
        let ctrl = NewtonControl::zero_for(&model);
        let empty_contacts = ContactsBuffer::new();
        let mut solver = KaminoSolverRs::new(KaminoConfig {
            use_gyroscopic: true,
            ..Default::default()
        });

        let (_, l0) = s0.total_rigid_momentum(&model);
        let l0_norm = l0.norm();
        let ke0 = s0.total_rigid_kinetic_energy(&model);

        for _ in 0..200 {
            solver
                .step(&model, &s0, &mut s1, &ctrl, &empty_contacts, 0.01)
                .expect("gyroscopic step must succeed");
            s0.swap(&mut s1);
        }

        let (_, l_end) = s0.total_rigid_momentum(&model);
        let rel_l_err = (l_end.norm() - l0_norm).abs() / l0_norm;
        let ke_end = s0.total_rigid_kinetic_energy(&model);
        let rel_ke_err = (ke_end - ke0).abs() / ke0;
        let rot_angle = s0.body_pose[0].rot.log().norm();

        assert!(rot_angle > 0.5, "body barely rotated: angle={rot_angle}");
        assert!(
            rel_l_err < 1e-5,
            "angular momentum norm drift too high: rel_err={rel_l_err}"
        );
        assert!(
            rel_ke_err < 1e-5,
            "rotational kinetic energy drift too high: rel_err={rel_ke_err}"
        );
    }

    #[test]
    fn test_kamino_inclined_plane_stick_slip() {
        let g = 9.81_f64;
        let slope_rad = 20.0_f64.to_radians();
        let q_slope = Quat::from_axis_angle(Vec3::EY, slope_rad);
        let normal = q_slope.rotate(Vec3::EZ);
        let downhill = q_slope.rotate(Vec3::EX);
        let half_extents = Vec3::new(0.30, 0.20, 0.10);
        let mass = 2.0_f64;

        let run_case = |mu: f64, steps: usize| -> NewtonState {
            let mut builder = NewtonModelBuilder::new();
            let w = builder.add_world(Vec3::new(0.0, 0.0, -g));
            let mat = builder.add_material(PipelineMaterial {
                mu_fwd: mu,
                mu_lat: mu,
                restitution: 0.0,
                ..Default::default()
            });
            let plane_body = builder.add_body(NewtonBodySpec {
                world_id: w,
                name: "ramp".to_string(),
                mass: 0.0,
                i_body: [0.0; 3],
                initial_pose: Se3::new(Vec3::ZERO, q_slope),
                is_static: true,
                ..Default::default()
            });
            let box_body = builder.add_body(NewtonBodySpec {
                world_id: w,
                name: "slider".to_string(),
                mass,
                i_body: box_inertia(mass, half_extents),
                initial_pose: Se3::new(normal * half_extents.z(), q_slope),
                ..Default::default()
            });
            builder.add_collider(PipelineCollider {
                body_id: plane_body,
                world_id: w,
                shape: NpShape::plane(Vec3::EZ, 0.0),
                material_id: mat,
                is_static: true,
                margin: 0.005,
                ..Default::default()
            });
            builder.add_collider(PipelineCollider {
                body_id: box_body,
                world_id: w,
                shape: NpShape::box_shape(half_extents),
                material_id: mat,
                margin: 0.005,
                ..Default::default()
            });

            let model = builder.finalize().expect("valid ramp model");
            let mut pipeline = model.build_collision_pipeline(0.5);
            let mut contacts = ContactsBuffer::new();
            let mut s0 = NewtonState::allocate_for(&model);
            let mut s1 = NewtonState::allocate_for(&model);
            let ctrl = NewtonControl::zero_for(&model);
            let mut solver = KaminoSolverRs::new(KaminoConfig::default());

            for _ in 0..steps {
                pipeline.collide_into(&s0.body_pose, &mut contacts);
                solver
                    .step(&model, &s0, &mut s1, &ctrl, &contacts, 0.005)
                    .expect("ramp step must succeed");
                s0.swap(&mut s1);
            }
            s0
        };

        // Stick regime: tan(20 deg) = 0.364 < mu = 0.50.
        let s_stick = run_case(0.50, 200);
        let v_stick = s_stick.body_vel[1].lin().norm();
        assert!(
            v_stick < 1e-3,
            "box should stick at mu=0.50 on 20 deg slope, got |v|={v_stick}"
        );

        // Slip regime: tan(20 deg) = 0.364 > mu = 0.20.
        let slip_steps = 100usize;
        let t_slip = (slip_steps as f64) * 0.005;
        let s_slip = run_case(0.20, slip_steps);
        let v_down = s_slip.body_vel[1].lin().dot(downhill);
        let a_meas = v_down / t_slip;
        let a_exact = g * (slope_rad.sin() - 0.20 * slope_rad.cos());
        let rel_err = (a_meas - a_exact).abs() / a_exact;
        assert!(
            rel_err < 0.02,
            "slip accel mismatch: measured={a_meas}, exact={a_exact}, rel_err={rel_err}"
        );
    }

    #[test]
    fn test_kamino_two_box_stack() {
        let mut builder = NewtonModelBuilder::new();
        let w = builder.add_world(Vec3::new(0.0, 0.0, -9.81));
        let mat = builder.add_material(PipelineMaterial {
            mu_fwd: 0.6,
            mu_lat: 0.6,
            restitution: 0.0,
            ..Default::default()
        });

        let h1 = Vec3::new(0.25, 0.25, 0.25);
        let h2 = Vec3::new(0.20, 0.20, 0.20);
        let ground = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "ground".to_string(),
            mass: 0.0,
            i_body: [0.0; 3],
            is_static: true,
            ..Default::default()
        });
        let box1 = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "box1".to_string(),
            mass: 2.0,
            i_body: box_inertia(2.0, h1),
            initial_pose: Se3::new(Vec3::new(0.0, 0.0, h1.z()), Quat::IDENTITY),
            ..Default::default()
        });
        let box2 = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "box2".to_string(),
            mass: 1.0,
            i_body: box_inertia(1.0, h2),
            // 5 mm drop onto box1 to test impact settling and rest stability.
            initial_pose: Se3::new(Vec3::new(0.0, 0.0, 2.0 * h1.z() + h2.z() + 0.005), Quat::IDENTITY),
            ..Default::default()
        });

        builder.add_collider(PipelineCollider {
            body_id: ground,
            world_id: w,
            shape: NpShape::plane(Vec3::EZ, 0.0),
            material_id: mat,
            is_static: true,
            margin: 0.005,
            ..Default::default()
        });
        builder.add_collider(PipelineCollider {
            body_id: box1,
            world_id: w,
            shape: NpShape::box_shape(h1),
            material_id: mat,
            margin: 0.005,
            ..Default::default()
        });
        builder.add_collider(PipelineCollider {
            body_id: box2,
            world_id: w,
            shape: NpShape::box_shape(h2),
            material_id: mat,
            margin: 0.005,
            ..Default::default()
        });

        let model = builder.finalize().expect("valid two-box stack model");
        let mut pipeline = model.build_collision_pipeline(0.5);
        let mut contacts = ContactsBuffer::new();
        let mut s0 = NewtonState::allocate_for(&model);
        let mut s1 = NewtonState::allocate_for(&model);
        let ctrl = NewtonControl::zero_for(&model);
        let mut solver = KaminoSolverRs::new(KaminoConfig::default());

        let mut max_pen = 0.0_f64;
        for _ in 0..300 {
            pipeline.collide_into(&s0.body_pose, &mut contacts);
            let stats = solver
                .step(&model, &s0, &mut s1, &ctrl, &contacts, 0.005)
                .expect("stack step must succeed");
            max_pen = max_pen.max(stats.max_penetration);
            s0.swap(&mut s1);
            assert!(s0.is_finite());
        }

        assert!(
            max_pen < 2e-3,
            "two-box stack penetration exceeded 2e-3 m: max_pen={max_pen}"
        );
        assert!(
            (s0.body_pose[box1].pos.z() - h1.z()).abs() < 2e-3,
            "box1 drifted vertically: z={}",
            s0.body_pose[box1].pos.z()
        );
        assert!(
            (s0.body_pose[box2].pos.z() - (2.0 * h1.z() + h2.z())).abs() < 3e-3,
            "box2 drifted vertically: z={}",
            s0.body_pose[box2].pos.z()
        );
        assert!(
            s0.body_vel[box1].norm() < 5e-3 && s0.body_vel[box2].norm() < 5e-3,
            "stack jitter detected: v1={}, v2={}",
            s0.body_vel[box1].norm(),
            s0.body_vel[box2].norm()
        );
    }

    #[test]
    fn test_kamino_body_frame_rotated_ratchet_friction() {
        let g = 9.81_f64;
        let half_extents = Vec3::new(0.20, 0.15, 0.08);
        let mass = 1.5_f64;
        let axis_local = Vec3::new(-1.0, 0.0, 0.0);

        let run_push = |yaw: f64, dir_world: Vec3, ground_first: bool| -> Vec3 {
            let mut builder = NewtonModelBuilder::new();
            let w = builder.add_world(Vec3::new(0.0, 0.0, -g));
            let mat = builder.add_material(PipelineMaterial {
                mu_fwd: 0.08,
                mu_bwd: Some(0.90),
                mu_lat: 1.0,
                restitution: 0.0,
                ..Default::default()
            });
            let q_yaw = Quat::from_axis_angle(Vec3::EZ, yaw);
            let start_pos = Vec3::new(0.0, 0.0, half_extents.z());

            let add_ground = |b: &mut NewtonModelBuilder| -> usize {
                let id = b.add_body(NewtonBodySpec {
                    world_id: w,
                    name: "ground".to_string(),
                    mass: 0.0,
                    i_body: [0.0; 3],
                    is_static: true,
                    ..Default::default()
                });
                b.add_collider(PipelineCollider {
                    body_id: id,
                    world_id: w,
                    shape: NpShape::plane(Vec3::EZ, 0.0),
                    material_id: mat,
                    is_static: true,
                    margin: 0.005,
                    ..Default::default()
                });
                id
            };
            let add_slider = |b: &mut NewtonModelBuilder| -> usize {
                let id = b.add_body(NewtonBodySpec {
                    world_id: w,
                    name: "slider".to_string(),
                    mass,
                    i_body: box_inertia(mass, half_extents),
                    initial_pose: Se3::new(start_pos, q_yaw),
                    initial_vel: make_vec6(dir_world * 2.0, Vec3::ZERO),
                    linear_damping: 0.0,
                    angular_damping: 0.0,
                    ..Default::default()
                });
                b.add_collider(PipelineCollider {
                    body_id: id,
                    world_id: w,
                    shape: NpShape::box_shape(half_extents),
                    material_id: mat,
                    margin: 0.005,
                    friction_axis_local: Some(axis_local),
                    ..Default::default()
                });
                id
            };

            let slider_body = if ground_first {
                let _ = add_ground(&mut builder);
                add_slider(&mut builder)
            } else {
                let sb = add_slider(&mut builder);
                let _ = add_ground(&mut builder);
                sb
            };

            let model = builder.finalize().expect("valid ratchet model");
            let mut pipeline = model.build_collision_pipeline(0.5);
            let mut contacts = ContactsBuffer::new();
            let mut s0 = NewtonState::allocate_for(&model);
            let mut s1 = NewtonState::allocate_for(&model);
            let ctrl = NewtonControl::zero_for(&model);
            let mut solver = KaminoSolverRs::new(KaminoConfig::default());

            for _ in 0..120 {
                pipeline.collide_into(&s0.body_pose, &mut contacts);
                solver
                    .step(&model, &s0, &mut s1, &ctrl, &contacts, 0.005)
                    .expect("ratchet step must succeed");
                s0.swap(&mut s1);
            }
            s0.body_pose[slider_body].pos - start_pos
        };

        for &(yaw, ground_first) in &[
            (0.0_f64, true),
            (std::f64::consts::FRAC_PI_2, true),
            (std::f64::consts::FRAC_PI_2, false),
        ] {
            let q = Quat::from_axis_angle(Vec3::EZ, yaw);
            let fwd_world = q.rotate(axis_local).normalized();
            let lat_world = Vec3::EZ.cross(fwd_world).normalized();

            let d_fwd = run_push(yaw, fwd_world, ground_first).dot(fwd_world);
            let d_bwd = run_push(yaw, -fwd_world, ground_first).dot(-fwd_world);
            let d_lat = run_push(yaw, lat_world, ground_first).dot(lat_world);

            assert!(
                d_fwd > d_bwd * 3.0,
                "yaw={yaw:.2} ground_first={ground_first}: forward slide {d_fwd} should exceed 3x backward {d_bwd}"
            );
            assert!(
                d_fwd > d_lat * 3.0,
                "yaw={yaw:.2} ground_first={ground_first}: forward slide {d_fwd} should exceed 3x lateral {d_lat}"
            );
        }
    }

    #[test]
    fn test_kamino_torsional_friction_and_solref_compliance() {
        // Part A: torsional spin friction decelerates a spinning sphere on flat ground.
        let run_spin = |enable_torsion: bool| -> f64 {
            let mut builder = NewtonModelBuilder::new();
            let w = builder.add_world(Vec3::new(0.0, 0.0, -9.81));
            let mat = builder.add_material(PipelineMaterial {
                mu_fwd: 0.5,
                mu_lat: 0.5,
                mu_torsion: 0.2,
                restitution: 0.0,
                ..Default::default()
            });
            let r = 0.1_f64;
            let mass = 1.0_f64;
            let i_sph = 0.4 * mass * r * r;
            let ground = builder.add_body(NewtonBodySpec {
                world_id: w,
                name: "ground".to_string(),
                mass: 0.0,
                i_body: [0.0; 3],
                is_static: true,
                ..Default::default()
            });
            let sphere = builder.add_body(NewtonBodySpec {
                world_id: w,
                name: "spinner".to_string(),
                mass,
                i_body: [i_sph; 3],
                initial_pose: Se3::new(Vec3::new(0.0, 0.0, r), Quat::IDENTITY),
                initial_vel: make_vec6(Vec3::ZERO, Vec3::new(0.0, 0.0, 10.0)),
                linear_damping: 0.0,
                angular_damping: 0.0,
                ..Default::default()
            });
            builder.add_collider(PipelineCollider {
                body_id: ground,
                world_id: w,
                shape: NpShape::plane(Vec3::EZ, 0.0),
                material_id: mat,
                is_static: true,
                margin: 0.005,
                ..Default::default()
            });
            builder.add_collider(PipelineCollider {
                body_id: sphere,
                world_id: w,
                shape: NpShape::sphere(r),
                material_id: mat,
                margin: 0.005,
                ..Default::default()
            });

            let model = builder.finalize().expect("valid spinner model");
            let mut pipeline = model.build_collision_pipeline(0.5);
            let mut contacts = ContactsBuffer::new();
            let mut s0 = NewtonState::allocate_for(&model);
            let mut s1 = NewtonState::allocate_for(&model);
            let ctrl = NewtonControl::zero_for(&model);
            let mut solver = KaminoSolverRs::new(KaminoConfig {
                enable_torsional_friction: enable_torsion,
                ..Default::default()
            });

            for _ in 0..40 {
                pipeline.collide_into(&s0.body_pose, &mut contacts);
                solver
                    .step(&model, &s0, &mut s1, &ctrl, &contacts, 0.005)
                    .expect("spinner step must succeed");
                s0.swap(&mut s1);
            }
            s0.body_vel[sphere].ang().z()
        };

        let wz_off = run_spin(false);
        let wz_on = run_spin(true);
        assert!(
            (wz_off - 10.0).abs() < 1e-2,
            "spin should stay constant when torsional friction is off, got {wz_off}"
        );
        assert!(
            wz_on.abs() < 0.2,
            "spin should decelerate strongly with torsional friction on, got {wz_on}"
        );

        // Part B: soft material solref settles deeper than stiff solref under gravity.
        let run_settle = |solref: [f64; 2]| -> f64 {
            let mut builder = NewtonModelBuilder::new();
            let w = builder.add_world(Vec3::new(0.0, 0.0, -9.81));
            let mat = builder.add_material(PipelineMaterial {
                mu_fwd: 0.6,
                mu_lat: 0.6,
                restitution: 0.0,
                solref,
                solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                ..Default::default()
            });
            let he = Vec3::new(0.15, 0.15, 0.10);
            let mass = 1.0_f64;
            let ground = builder.add_body(NewtonBodySpec {
                world_id: w,
                name: "ground".to_string(),
                mass: 0.0,
                i_body: [0.0; 3],
                is_static: true,
                ..Default::default()
            });
            let blk = builder.add_body(NewtonBodySpec {
                world_id: w,
                name: "block".to_string(),
                mass,
                i_body: box_inertia(mass, he),
                initial_pose: Se3::new(Vec3::new(0.0, 0.0, he.z()), Quat::IDENTITY),
                ..Default::default()
            });
            builder.add_collider(PipelineCollider {
                body_id: ground,
                world_id: w,
                shape: NpShape::plane(Vec3::EZ, 0.0),
                material_id: mat,
                is_static: true,
                margin: 0.005,
                ..Default::default()
            });
            builder.add_collider(PipelineCollider {
                body_id: blk,
                world_id: w,
                shape: NpShape::box_shape(he),
                material_id: mat,
                margin: 0.005,
                ..Default::default()
            });

            let model = builder.finalize().expect("valid compliance model");
            let mut pipeline = model.build_collision_pipeline(0.5);
            let mut contacts = ContactsBuffer::new();
            let mut s0 = NewtonState::allocate_for(&model);
            let mut s1 = NewtonState::allocate_for(&model);
            let ctrl = NewtonControl::zero_for(&model);
            let mut solver = KaminoSolverRs::new(KaminoConfig {
                use_material_solref: true,
                ..Default::default()
            });

            for _ in 0..200 {
                pipeline.collide_into(&s0.body_pose, &mut contacts);
                solver
                    .step(&model, &s0, &mut s1, &ctrl, &contacts, 0.005)
                    .expect("compliance step must succeed");
                s0.swap(&mut s1);
            }
            he.z() - s0.body_pose[blk].pos.z()
        };

        let pen_stiff = run_settle([0.005, 1.0]);
        let pen_soft = run_settle([0.08, 1.0]);
        assert!(
            pen_soft > pen_stiff * 5.0 && pen_soft > 2e-4,
            "soft solref should settle deeper than stiff: pen_stiff={pen_stiff}, pen_soft={pen_soft}"
        );

        // Verify direct negative (-stiffness, -damping) solref mode preserves compliance ordering.
        let (_, cfm_direct_stiff) = compute_solref_solimp_erp_cfm(
            [-100_000.0, -500.0],
            [0.9, 0.95, 0.001, 0.5, 2.0],
            0.001,
            0.00125,
            0.2,
            1e-8,
            1.0,
        );
        let (_, cfm_direct_soft) = compute_solref_solimp_erp_cfm(
            [-1_000.0, -50.0],
            [0.9, 0.95, 0.001, 0.5, 2.0],
            0.001,
            0.00125,
            0.2,
            1e-8,
            1.0,
        );
        assert!(
            cfm_direct_soft > cfm_direct_stiff * 10.0,
            "direct soft solref cfm {cfm_direct_soft} should far exceed stiff {cfm_direct_stiff}"
        );
    }

    #[test]
    fn test_kamino_warm_start_reduces_iterations() {
        let build_stack = || {
            let mut builder = NewtonModelBuilder::new();
            let w = builder.add_world(Vec3::new(0.0, 0.0, -9.81));
            let mat = builder.add_material(PipelineMaterial {
                mu_fwd: 0.6,
                mu_lat: 0.6,
                restitution: 0.0,
                ..Default::default()
            });
            let h1 = Vec3::new(0.25, 0.25, 0.25);
            let h2 = Vec3::new(0.20, 0.20, 0.20);
            let ground = builder.add_body(NewtonBodySpec {
                world_id: w,
                name: "ground".to_string(),
                mass: 0.0,
                i_body: [0.0; 3],
                is_static: true,
                ..Default::default()
            });
            let box1 = builder.add_body(NewtonBodySpec {
                world_id: w,
                name: "box1".to_string(),
                mass: 2.0,
                i_body: box_inertia(2.0, h1),
                initial_pose: Se3::new(Vec3::new(0.0, 0.0, h1.z()), Quat::IDENTITY),
                ..Default::default()
            });
            let box2 = builder.add_body(NewtonBodySpec {
                world_id: w,
                name: "box2".to_string(),
                mass: 1.0,
                i_body: box_inertia(1.0, h2),
                initial_pose: Se3::new(Vec3::new(0.0, 0.0, 2.0 * h1.z() + h2.z()), Quat::IDENTITY),
                ..Default::default()
            });
            builder.add_collider(PipelineCollider {
                body_id: ground,
                world_id: w,
                shape: NpShape::plane(Vec3::EZ, 0.0),
                material_id: mat,
                is_static: true,
                margin: 0.005,
                ..Default::default()
            });
            builder.add_collider(PipelineCollider {
                body_id: box1,
                world_id: w,
                shape: NpShape::box_shape(h1),
                material_id: mat,
                margin: 0.005,
                ..Default::default()
            });
            builder.add_collider(PipelineCollider {
                body_id: box2,
                world_id: w,
                shape: NpShape::box_shape(h2),
                material_id: mat,
                margin: 0.005,
                ..Default::default()
            });
            builder.finalize().expect("valid stack model")
        };

        let run_mode = |warm_start: bool| -> (usize, NewtonState) {
            let model = build_stack();
            let mut pipeline = model.build_collision_pipeline(0.5);
            let mut contacts = ContactsBuffer::new();
            let mut s0 = NewtonState::allocate_for(&model);
            let mut s1 = NewtonState::allocate_for(&model);
            let ctrl = NewtonControl::zero_for(&model);
            let mut solver = KaminoSolverRs::new(KaminoConfig {
                max_iters: 200,
                tol_primal: 1e-8,
                tol_dual: 1e-8,
                warm_start,
                ..Default::default()
            });

            let mut total_iters = 0usize;
            for step in 0..150 {
                pipeline.collide_into(&s0.body_pose, &mut contacts);
                let stats = solver
                    .step(&model, &s0, &mut s1, &ctrl, &contacts, 0.005)
                    .expect("stack step must succeed");
                assert!(stats.converged, "warm_start={warm_start} step={step} failed to converge");
                if step >= 20 {
                    total_iters += stats.iterations;
                }
                s0.swap(&mut s1);
            }
            solver.clear_warm_start();
            (total_iters, s0)
        };

        let (iters_cold, s_cold) = run_mode(false);
        let (iters_warm, s_warm) = run_mode(true);
        assert!(
            iters_warm < iters_cold,
            "warm start should reduce total ADMM iterations: warm={iters_warm}, cold={iters_cold}"
        );
        for b in 0..s_cold.body_pose.len() {
            let dp = (s_warm.body_pose[b].pos - s_cold.body_pose[b].pos).norm();
            let dq = s_warm.body_pose[b]
                .rot
                .mul(s_cold.body_pose[b].rot.conj())
                .log()
                .norm();
            assert!(
                dp < 1e-6 && dq < 1e-6,
                "body[{b}] pose mismatch between warm and cold: dp={dp}, dq={dq}"
            );
        }
    }
}
