//! Pure-Rust FP64 Torque-Based System Identification & Multi-Modal Observables (`sysid`).
//!
//! Direct pure-Rust port of `flexgraph.featherstone.sysid_torque` combining:
//! - Exact speed-derated PD motor torque observable ([`compute_speed_derated_pd_torques`]),
//! - Exact rigid-tree Center-of-Mass velocity and net Ground Reaction Force observables
//!   ([`compute_com_velocity`], [`compute_net_grf`]),
//! - Sparse bordered ridge-regularized normal-equation torque regressor solved via
//!   active-set box-constrained Levenberg-Marquardt Cholesky factorization
//!   ([`identify_torque_dynamics`]), reusing [`crate::control::compute_rnea`] for the
//!   rigid-body inertial, Coriolis, and gravitational torque basis,
//! - Rayon-parallel per-joint (fixed `mass_scale`) and multi-trajectory batch execution
//!   ([`identify_joint_dynamics_batch`]).
//!
//! # Identification Model
//! For each sample $t$ and active generalized velocity coordinate $j$:
//! $$\tau_{\mathrm{meas},t}[j] = m_s\,\tau_{\mathrm{RNEA}}(q_t,\dot{q}_t,\ddot{q}_t;1)[j]
//!   + a_j\,\ddot{q}_t[j] + d_j\,\dot{q}_t[j] + f_j\,\tanh\!\left(\frac{\dot{q}_t[j]}{v_\varepsilon}\right)
//!   + \varepsilon_t[j].$$
//! Column equilibration scales every active regressor column to unit $\ell_2$ norm before
//! forming the normal matrix so `rnea`, acceleration, velocity, and Coulomb-sign columns
//! stay well-conditioned even under noisy trajectories.

#![allow(clippy::needless_range_loop)]

use crate::control::compute_rnea;
use crate::featherstone::{
    ArticulationTreeRs, JOINT_FIXED, JOINT_FREE, JOINT_PRISMATIC, JOINT_REVOLUTE, JOINT_SPHERICAL,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;

// ============================================================================
// Public Data Structures
// ============================================================================

/// Configuration for torque-based rigid-body & actuator system identification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TorqueSysIdConfig {
    /// Whether to jointly identify the global `mass_scale` multiplier.
    pub fit_mass_scale: bool,
    /// Fixed `mass_scale` used when `fit_mass_scale == false` (mirrors `known_mass_scale`).
    pub fixed_mass_scale: f64,
    /// Initial guess for `mass_scale` when `fit_mass_scale == true`.
    pub init_mass_scale: f64,
    /// Optional per-DoF initial armature guesses (`len == 0` defaults to `0.0`).
    pub init_armature: Vec<f64>,
    /// Optional per-DoF initial viscous damping guesses (`len == 0` defaults to `0.0`).
    pub init_damping: Vec<f64>,
    /// Optional per-DoF initial Coulomb frictionloss guesses (`len == 0` defaults to `0.0`).
    pub init_frictionloss: Vec<f64>,
    /// Lower/upper clamping bounds for `mass_scale`.
    pub mass_scale_bounds: [f64; 2],
    /// Lower/upper clamping bounds for per-DoF rotor `armature`.
    pub armature_bounds: [f64; 2],
    /// Lower/upper clamping bounds for per-DoF viscous `damping`.
    pub damping_bounds: [f64; 2],
    /// Lower/upper clamping bounds for per-DoF Coulomb `frictionloss`.
    pub frictionloss_bounds: [f64; 2],
    /// Velocity smoothing threshold `v_eps > 0` for `tanh(qd / v_eps)`.
    pub v_eps: f64,
    /// Scale-invariant Tikhonov ridge penalty on equilibrated normal equations (`>= 0`).
    pub ridge_reg: f64,
    /// Initial Levenberg-Marquardt damping factor (`>= 0`).
    pub lm_lambda_init: f64,
    /// Minimum Levenberg-Marquardt damping factor (`> 0`).
    pub lm_lambda_min: f64,
    /// Maximum Levenberg-Marquardt damping factor (`>= lm_lambda_min`).
    pub lm_lambda_max: f64,
    /// Maximum active-set LM-Cholesky iterations (`>= 1`).
    pub max_iters: usize,
    /// Relative convergence tolerance on step norm and KKT projected gradient (`> 0`).
    pub tol: f64,
    /// Include `JOINT_FREE` floating-base DoFs when `dof_mask` is `None`.
    pub include_free_base: bool,
    /// Optional explicit per-DoF inclusion mask (`len == tree.n_v`).
    pub dof_mask: Option<Vec<bool>>,
}

impl Default for TorqueSysIdConfig {
    fn default() -> Self {
        Self {
            fit_mass_scale: true,
            fixed_mass_scale: 1.0,
            init_mass_scale: 1.0,
            init_armature: Vec::new(),
            init_damping: Vec::new(),
            init_frictionloss: Vec::new(),
            mass_scale_bounds: [0.1, 10.0],
            armature_bounds: [0.0, 10.0],
            damping_bounds: [0.0, 100.0],
            frictionloss_bounds: [0.0, 100.0],
            v_eps: 0.02,
            ridge_reg: 1e-8,
            lm_lambda_init: 1e-6,
            lm_lambda_min: 1e-12,
            lm_lambda_max: 1e8,
            max_iters: 50,
            tol: 1e-10,
            include_free_base: false,
            dof_mask: None,
        }
    }
}

impl TorqueSysIdConfig {
    /// Validate numerical hyperparameters, bounds, and optional masks against `n_v`.
    pub fn validate(&self, n_v: usize) -> Result<(), String> {
        if !self.fixed_mass_scale.is_finite() || self.fixed_mass_scale <= 0.0 {
            return Err(format!(
                "fixed_mass_scale must be finite and > 0, got {}",
                self.fixed_mass_scale
            ));
        }
        if !self.init_mass_scale.is_finite() || self.init_mass_scale <= 0.0 {
            return Err(format!(
                "init_mass_scale must be finite and > 0, got {}",
                self.init_mass_scale
            ));
        }
        validate_bounds("mass_scale_bounds", self.mass_scale_bounds, true)?;
        validate_bounds("armature_bounds", self.armature_bounds, false)?;
        validate_bounds("damping_bounds", self.damping_bounds, false)?;
        validate_bounds("frictionloss_bounds", self.frictionloss_bounds, false)?;

        if !self.init_armature.is_empty() && self.init_armature.len() != n_v {
            return Err(format!(
                "init_armature expected len 0 or {n_v}, got {}",
                self.init_armature.len()
            ));
        }
        if !self.init_damping.is_empty() && self.init_damping.len() != n_v {
            return Err(format!(
                "init_damping expected len 0 or {n_v}, got {}",
                self.init_damping.len()
            ));
        }
        if !self.init_frictionloss.is_empty() && self.init_frictionloss.len() != n_v {
            return Err(format!(
                "init_frictionloss expected len 0 or {n_v}, got {}",
                self.init_frictionloss.len()
            ));
        }
        if self.init_armature.iter().any(|v| !v.is_finite())
            || self.init_damping.iter().any(|v| !v.is_finite())
            || self.init_frictionloss.iter().any(|v| !v.is_finite())
        {
            return Err("initial joint parameter vectors contain non-finite values".into());
        }
        if !self.v_eps.is_finite() || self.v_eps <= 0.0 {
            return Err(format!("v_eps must be finite and > 0, got {}", self.v_eps));
        }
        if !self.ridge_reg.is_finite() || self.ridge_reg < 0.0 {
            return Err(format!(
                "ridge_reg must be finite and >= 0, got {}",
                self.ridge_reg
            ));
        }
        if !self.lm_lambda_init.is_finite() || self.lm_lambda_init < 0.0 {
            return Err(format!(
                "lm_lambda_init must be finite and >= 0, got {}",
                self.lm_lambda_init
            ));
        }
        if !self.lm_lambda_min.is_finite() || self.lm_lambda_min <= 0.0 {
            return Err(format!(
                "lm_lambda_min must be finite and > 0, got {}",
                self.lm_lambda_min
            ));
        }
        if !self.lm_lambda_max.is_finite() || self.lm_lambda_max < self.lm_lambda_min {
            return Err(format!(
                "lm_lambda_max ({}) must be finite and >= lm_lambda_min ({})",
                self.lm_lambda_max, self.lm_lambda_min
            ));
        }
        if self.max_iters < 1 {
            return Err("max_iters must be >= 1".into());
        }
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(format!("tol must be finite and > 0, got {}", self.tol));
        }
        if let Some(ref mask) = self.dof_mask {
            if mask.len() != n_v {
                return Err(format!(
                    "dof_mask expected len {n_v}, got {}",
                    mask.len()
                ));
            }
        }
        Ok(())
    }
}

/// One measured generalized-coordinate dynamics sample for torque SysID.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TorqueTrajectorySample {
    pub q: Vec<f64>,
    pub qd: Vec<f64>,
    pub qdd: Vec<f64>,
    pub tau_meas: Vec<f64>,
}

/// Identified rigid-body & actuator dynamics parameters plus fit diagnostics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TorqueSysIdResult {
    pub armature: Vec<f64>,
    pub damping: Vec<f64>,
    pub frictionloss: Vec<f64>,
    pub mass_scale: f64,
    pub initial_rmse: f64,
    pub final_rmse: f64,
    pub r2_score: f64,
    pub joint_r2: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
    pub elapsed_ms: f64,
    pub active_dofs: Vec<usize>,
    pub n_samples: usize,
    pub loss_history: Vec<f64>,
}

fn validate_bounds(name: &str, bounds: [f64; 2], require_positive: bool) -> Result<(), String> {
    let [lo, hi] = bounds;
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(format!("{name} must be finite with lo <= hi, got [{lo}, {hi}]"));
    }
    if require_positive && lo <= 0.0 {
        return Err(format!("{name} lower bound must be > 0, got {lo}"));
    }
    Ok(())
}

// ============================================================================
// Pure-Rust Torque & GRF Observables (Parity with `sysid_torque.py`)
// ============================================================================

#[inline(always)]
fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline(always)]
fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline(always)]
fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline(always)]
fn v3_unit(a: [f64; 3]) -> [f64; 3] {
    let n = v3_dot(a, a).sqrt().max(1e-15);
    [a[0] / n, a[1] / n, a[2] / n]
}

#[inline(always)]
fn q4_unit(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n.is_finite() && n > 1e-15 {
        let inv = 1.0 / n;
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

#[inline(always)]
fn q4_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[3] * b[0] + b[3] * a[0] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] + b[3] * a[1] + a[2] * b[0] - a[0] * b[2],
        a[3] * b[2] + b[3] * a[2] + a[0] * b[1] - a[1] * b[0],
        a[3] * b[3] - (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]),
    ]
}

#[inline(always)]
fn q4_rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let qv = [q[0], q[1], q[2]];
    let t = v3_scale(v3_cross(qv, v), 2.0);
    v3_add(v3_add(v, v3_scale(t, q[3])), v3_cross(qv, t))
}

#[inline(always)]
fn q4_to_mat3(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [x, y, z, w] = q;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

#[inline(always)]
fn m3_transpose(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

#[inline(always)]
fn m3_mul_v3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline(always)]
fn plucker_motion(e: [[f64; 3]; 3], r: [f64; 3], vp: [f64; 6]) -> [f64; 6] {
    let wp = [vp[0], vp[1], vp[2]];
    let up = [vp[3], vp[4], vp[5]];
    let wi = m3_mul_v3(e, wp);
    let ui = m3_mul_v3(e, v3_add(up, v3_cross(wp, r)));
    [wi[0], wi[1], wi[2], ui[0], ui[1], ui[2]]
}

#[inline(always)]
fn v6_add(a: [f64; 6], b: [f64; 6]) -> [f64; 6] {
    [
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3],
        a[4] + b[4],
        a[5] + b[5],
    ]
}

/// Compute speed-derated PD joint torques `[T][n_act]` matching `sysid_torque.compute_differentiable_torques`.
///
/// Law:
/// - `tau_raw = (kp_scale * kp) * (q_tgt - q) - (kd_scale * kd) * qd`
/// - `tcap    = tau_max * clamp(1 - |qd| / omega_max, 0, 1)` when `omega_max > 0` and `tau_raw * qd > 0`
/// - `tau     = clamp(tau_raw, -tcap, +tcap)`
pub fn compute_speed_derated_pd_torques(
    tree: &ArticulationTreeRs,
    q_traj: &[Vec<f64>],
    qd_traj: &[Vec<f64>],
    act_targets: &[Vec<f64>],
    kp_scale: f64,
    kd_scale: f64,
) -> Result<Vec<Vec<f64>>, String> {
    let t_len = q_traj.len();
    if qd_traj.len() != t_len || act_targets.len() != t_len {
        return Err(format!(
            "trajectory length mismatch: q={t_len}, qd={}, act_targets={}",
            qd_traj.len(),
            act_targets.len()
        ));
    }
    if !kp_scale.is_finite() || !kd_scale.is_finite() {
        return Err("kp_scale and kd_scale must be finite".into());
    }
    let kp_s = kp_scale.max(1e-4);
    let kd_s = kd_scale.max(1e-4);
    let n_act = tree.n_act;
    let mut out = Vec::with_capacity(t_len);

    for t in 0..t_len {
        let q = &q_traj[t];
        let qd = &qd_traj[t];
        let tgt = &act_targets[t];
        if q.len() != tree.n_q || qd.len() != tree.n_v || tgt.len() != n_act {
            return Err(format!(
                "frame {t} dim mismatch: expected (q={}, qd={}, act={}), got ({}, {}, {})",
                tree.n_q,
                tree.n_v,
                n_act,
                q.len(),
                qd.len(),
                tgt.len()
            ));
        }
        let mut tau_row = vec![0.0; n_act];
        for a in 0..n_act {
            let b_i = tree.body_of_act[a];
            let qi_i = tree.q_idx_of_act[a];
            let vi_i = tree.v_idx_of_act[a];
            if b_i < 0 || qi_i < 0 || vi_i < 0 {
                continue;
            }
            let b = b_i as usize;
            let q_j = q[qi_i as usize];
            let qd_j = qd[vi_i as usize];
            let q_tgt = tgt[a];
            let kp_eff = kp_s * tree.kp[b];
            let kd_eff = kd_s * tree.kd[b];
            let tau_raw = kp_eff * (q_tgt - q_j) - kd_eff * qd_j;
            let tlim = tree.tau_max[b].max(0.0);
            let wlim = tree.omega_max[b];
            let tcap = if wlim > 0.0 && tau_raw * qd_j > 0.0 {
                tlim * (1.0 - qd_j.abs() / wlim.max(1e-9)).clamp(0.0, 1.0)
            } else {
                tlim
            };
            tau_row[a] = tau_raw.clamp(-tcap, tcap);
        }
        out.push(tau_row);
    }

    Ok(out)
}

/// Compute total moving-body mass and normalized per-body mass weights matching `sysid_torque.py`.
fn moving_body_mass_weights(tree: &ArticulationTreeRs) -> (f64, Vec<f64>) {
    let nb = tree.n_bodies;
    let mut m_tb = vec![0.0; nb];
    for tb in 0..nb {
        let is_fixed_root = tree.parent[tb] < 0 && tree.joint_type[tb] == JOINT_FIXED;
        m_tb[tb] = if is_fixed_root { 0.0 } else { tree.mass[tb] };
    }
    let mut tot_mass: f64 = m_tb.iter().sum();
    if tot_mass <= 1e-12 {
        m_tb.copy_from_slice(&tree.mass);
        tot_mass = m_tb.iter().sum::<f64>().max(1e-12);
    }
    let weights = m_tb.into_iter().map(|m| m / tot_mass).collect();
    (tot_mass, weights)
}

/// Compute exact total Center-of-Mass world velocity `[vx, vy, vz]` for a single configuration.
pub fn compute_com_velocity(
    tree: &ArticulationTreeRs,
    q: &[f64],
    qd: &[f64],
) -> Result<[f64; 3], String> {
    if q.len() != tree.n_q || qd.len() != tree.n_v {
        return Err(format!(
            "state dim mismatch: expected q={}, qd={}, got q={}, qd={}",
            tree.n_q,
            tree.n_v,
            q.len(),
            qd.len()
        ));
    }
    let nb = tree.n_bodies;
    if nb == 0 {
        return Ok([0.0; 3]);
    }
    let (_tot_mass, weights) = moving_body_mass_weights(tree);
    let mut q_w = vec![[0.0, 0.0, 0.0, 1.0]; nb];
    let mut r_w = vec![[[0.0; 3]; 3]; nb];
    let mut v_b = vec![[0.0; 6]; nb];

    for b in 0..nb {
        let jt = tree.joint_type[b];
        let par = tree.parent[b];
        let qo = tree.q_offset[b];
        let vo = tree.v_offset[b];

        if jt == JOINT_FREE {
            let qb = q4_unit([q[qo + 3], q[qo + 4], q[qo + 5], q[qo + 6]]);
            q_w[b] = qb;
            r_w[b] = q4_to_mat3(qb);
            v_b[b] = [
                qd[vo],
                qd[vo + 1],
                qd[vo + 2],
                qd[vo + 3],
                qd[vo + 4],
                qd[vo + 5],
            ];
        } else if par < 0 {
            let qb = q4_unit(tree.x_t_quat[b]);
            q_w[b] = qb;
            r_w[b] = q4_to_mat3(qb);
            v_b[b] = [0.0; 6];
        } else {
            let p_idx = par as usize;
            let q_t = q4_unit(tree.x_t_quat[b]);
            let r_t = tree.x_t_pos[b];
            let ax = v3_unit(tree.axis_local[b]);
            let (q_rel, r_p, vj) = match jt {
                JOINT_FIXED => (q_t, r_t, [0.0; 6]),
                JOINT_REVOLUTE => {
                    let half = 0.5 * q[qo];
                    let s = half.sin();
                    let q_j = [ax[0] * s, ax[1] * s, ax[2] * s, half.cos()];
                    let qdv = qd[vo];
                    (
                        q4_unit(q4_mul(q_t, q_j)),
                        r_t,
                        [ax[0] * qdv, ax[1] * qdv, ax[2] * qdv, 0.0, 0.0, 0.0],
                    )
                }
                JOINT_PRISMATIC => {
                    let r_p = v3_add(r_t, v3_scale(q4_rotate(q_t, ax), q[qo]));
                    let qdv = qd[vo];
                    (
                        q_t,
                        r_p,
                        [0.0, 0.0, 0.0, ax[0] * qdv, ax[1] * qdv, ax[2] * qdv],
                    )
                }
                JOINT_SPHERICAL => {
                    let q_j = q4_unit([q[qo], q[qo + 1], q[qo + 2], q[qo + 3]]);
                    let vj = [qd[vo], qd[vo + 1], qd[vo + 2], 0.0, 0.0, 0.0];
                    (q4_unit(q4_mul(q_t, q_j)), r_t, vj)
                }
                _ => (q_t, r_t, [0.0; 6]),
            };
            let eb = m3_transpose(q4_to_mat3(q_rel));
            let qb = q4_unit(q4_mul(q_w[p_idx], q_rel));
            q_w[b] = qb;
            r_w[b] = q4_to_mat3(qb);
            v_b[b] = v6_add(plucker_motion(eb, r_p, v_b[p_idx]), vj);
        }
    }

    let mut v_com = [0.0; 3];
    for b in 0..nb {
        let w_b = [v_b[b][0], v_b[b][1], v_b[b][2]];
        let vl_b = [v_b[b][3], v_b[b][4], v_b[b][5]];
        let v_com_b = v3_add(vl_b, v3_cross(w_b, tree.com[b]));
        let v_com_w = m3_mul_v3(r_w[b], v_com_b);
        let wt = weights[b];
        v_com[0] += wt * v_com_w[0];
        v_com[1] += wt * v_com_w[1];
        v_com[2] += wt * v_com_w[2];
    }
    Ok(v_com)
}

/// Compute net Ground Reaction Force `F_grf = (mass_scale * M_tot) * (a_com - g)` matching `sysid_torque.py`.
///
/// When `q0_qd0` is `Some`, prepends `(q0, qd0)` and returns length `T`; otherwise returns `T - 1`.
pub fn compute_net_grf(
    tree: &ArticulationTreeRs,
    q_traj: &[Vec<f64>],
    qd_traj: &[Vec<f64>],
    mass_scale: f64,
    step_dt: f64,
    q0_qd0: Option<(&[f64], &[f64])>,
) -> Result<Vec<[f64; 3]>, String> {
    if !step_dt.is_finite() || step_dt <= 0.0 {
        return Err(format!("step_dt must be finite and > 0, got {step_dt}"));
    }
    if !mass_scale.is_finite() {
        return Err("mass_scale must be finite".into());
    }
    let t_len = q_traj.len();
    if qd_traj.len() != t_len {
        return Err(format!(
            "q_traj len ({t_len}) != qd_traj len ({})",
            qd_traj.len()
        ));
    }

    let mut v_all = Vec::with_capacity(t_len + usize::from(q0_qd0.is_some()));
    if let Some((q0, qd0)) = q0_qd0 {
        if t_len < 1 {
            return Err("q_traj must have at least 1 frame when q0_qd0 is provided".into());
        }
        v_all.push(compute_com_velocity(tree, q0, qd0)?);
    } else if t_len < 2 {
        return Err("q_traj must have at least 2 frames when q0_qd0 is None".into());
    }
    for t in 0..t_len {
        v_all.push(compute_com_velocity(tree, &q_traj[t], &qd_traj[t])?);
    }

    let (tot_mass, _weights) = moving_body_mass_weights(tree);
    let m_eff = mass_scale.max(1e-4) * tot_mass;
    let inv_dt = 1.0 / step_dt;
    let g = tree.gravity;
    let mut grf = Vec::with_capacity(v_all.len() - 1);
    for t in 0..(v_all.len() - 1) {
        let a_x = (v_all[t + 1][0] - v_all[t][0]) * inv_dt;
        let a_y = (v_all[t + 1][1] - v_all[t][1]) * inv_dt;
        let a_z = (v_all[t + 1][2] - v_all[t][2]) * inv_dt;
        grf.push([
            m_eff * (a_x - g[0]),
            m_eff * (a_y - g[1]),
            m_eff * (a_z - g[2]),
        ]);
    }
    Ok(grf)
}

// ============================================================================
// Torque Model Prediction & Active-Set LM-Cholesky Solver
// ============================================================================

/// Predict generalized torque vector for a single sample under the identification model.
pub fn predict_joint_torques(
    tree: &ArticulationTreeRs,
    sample: &TorqueTrajectorySample,
    mass_scale: f64,
    armature: &[f64],
    damping: &[f64],
    frictionloss: &[f64],
    v_eps: f64,
) -> Result<Vec<f64>, String> {
    let nv = tree.n_v;
    if armature.len() != nv || damping.len() != nv || frictionloss.len() != nv {
        return Err(format!(
            "parameter lengths must equal n_v={nv}, got ({}, {}, {})",
            armature.len(),
            damping.len(),
            frictionloss.len()
        ));
    }
    if !v_eps.is_finite() || v_eps <= 0.0 {
        return Err(format!("v_eps must be finite and > 0, got {v_eps}"));
    }
    let mut tau = compute_rnea(tree, &sample.q, Some(&sample.qd), Some(&sample.qdd), mass_scale)?;
    for j in 0..nv {
        let qd_j = sample.qd[j];
        let qdd_j = sample.qdd[j];
        tau[j] += armature[j] * qdd_j + damping[j] * qd_j + frictionloss[j] * (qd_j / v_eps).tanh();
    }
    Ok(tau)
}

/// Determine active generalized velocity DoFs included in torque SysID regression.
fn resolve_active_dofs(tree: &ArticulationTreeRs, cfg: &TorqueSysIdConfig) -> Vec<usize> {
    let nv = tree.n_v;
    if let Some(ref mask) = cfg.dof_mask {
        return (0..nv).filter(|&j| mask[j]).collect();
    }
    if cfg.include_free_base {
        return (0..nv).collect();
    }
    let mut is_free = vec![false; nv];
    for b in 0..tree.n_bodies {
        if tree.joint_type[b] == JOINT_FREE {
            let vo = tree.v_offset[b];
            let end = (vo + tree.n_v_body[b]).min(nv);
            for j in vo..end {
                is_free[j] = true;
            }
        }
    }
    (0..nv).filter(|&j| !is_free[j]).collect()
}

/// Solve symmetric positive-definite linear system `A x = b` (`n x n` row-major) via Cholesky.
fn cholesky_solve_spd(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.5 * (a[i * n + j] + a[j * n + i]);
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-30 {
                    return Err(format!(
                        "normal matrix not SPD at diagonal {i} (pivot={sum:.3e})"
                    ));
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut y = b.to_vec();
    for i in 0..n {
        let mut sum = y[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = y;
    for i in (0..n).rev() {
        let mut sum = x[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    if x.iter().all(|v| v.is_finite()) {
        Ok(x)
    } else {
        Err("non-finite solution from Cholesky solve".into())
    }
}

/// Compact 4-term sparse row representing one `(sample, active_dof)` torque equation.
#[derive(Clone, Copy)]
struct SparseObsRow {
    /// Variable indices `[mass_or_usize_max, arm, damp, fric]`.
    vars: [usize; 4],
    /// Unscaled feature values `[rnea_base, qdd, qd, tanh(qd / v_eps)]`.
    vals: [f64; 4],
    /// Number of active terms (`4` when fitting `mass_scale`, `3` when fixed).
    n_terms: usize,
    /// Target torque shifted by fixed `mass_scale * rnea_base` if applicable.
    target: f64,
}

struct BoxQpSolution {
    theta: Vec<f64>,
    iterations: usize,
    converged: bool,
    mse_history: Vec<f64>,
}

/// Solve box-constrained linear least squares with column equilibration, ridge penalty,
/// and active-set Levenberg-Marquardt Cholesky iterations.
fn solve_box_qp_lm(
    rows: &[SparseObsRow],
    n_params: usize,
    init: &[f64],
    prior: &[f64],
    lb: &[f64],
    ub: &[f64],
    cfg: &TorqueSysIdConfig,
) -> Result<BoxQpSolution, String> {
    let n_obs = rows.len();
    if n_obs == 0 || n_params == 0 {
        return Err("empty regression problem".into());
    }

    // 1. Compute column l2 norms for scale-invariant equilibration.
    let mut col_norm2 = vec![0.0; n_params];
    for row in rows {
        for c in 0..row.n_terms {
            let p = row.vars[c];
            let v = row.vals[c];
            col_norm2[p] += v * v;
        }
    }
    let mut active_col = vec![false; n_params];
    let mut scale = vec![1.0; n_params];
    for p in 0..n_params {
        let nrm = col_norm2[p].sqrt();
        if nrm.is_finite() && nrm > 1e-14 {
            active_col[p] = true;
            scale[p] = nrm;
        }
    }

    // 2. Transform into equilibrated shifted coordinates z[p] = scale[p] * (theta[p] - prior[p]).
    let mut lb_z = vec![0.0; n_params];
    let mut ub_z = vec![0.0; n_params];
    let mut z = vec![0.0; n_params];
    let mut theta_init_clamped = vec![0.0; n_params];
    for p in 0..n_params {
        let t0 = init[p].clamp(lb[p], ub[p]);
        theta_init_clamped[p] = t0;
        if active_col[p] {
            lb_z[p] = scale[p] * (lb[p] - prior[p]);
            ub_z[p] = scale[p] * (ub[p] - prior[p]);
            z[p] = (scale[p] * (t0 - prior[p])).clamp(lb_z[p], ub_z[p]);
        }
    }

    // Shifted target r0 = y - A * prior (evaluated directly per row).
    let mut r0 = Vec::with_capacity(n_obs);
    let mut r0_norm2 = 0.0;
    for row in rows {
        let mut pred_prior = 0.0;
        for c in 0..row.n_terms {
            let p = row.vars[c];
            if active_col[p] {
                pred_prior += row.vals[c] * prior[p];
            } else {
                // Keep unobservable parameters pinned at their clamped initial values.
                pred_prior += row.vals[c] * theta_init_clamped[p];
            }
        }
        let rv = row.target - pred_prior;
        r0.push(rv);
        r0_norm2 += rv * rv;
    }
    let g_scale = r0_norm2.sqrt().max(1.0);

    // 3. Assemble equilibrated normal matrix H = A_s^T A_s + ridge_reg * I.
    let mut h_mat = vec![0.0; n_params * n_params];
    for row in rows {
        for a in 0..row.n_terms {
            let pa = row.vars[a];
            if !active_col[pa] {
                continue;
            }
            let va = row.vals[a] / scale[pa];
            for b in a..row.n_terms {
                let pb = row.vars[b];
                if !active_col[pb] {
                    continue;
                }
                let vb = row.vals[b] / scale[pb];
                let prod = va * vb;
                h_mat[pa * n_params + pb] += prod;
                if pa != pb {
                    h_mat[pb * n_params + pa] += prod;
                }
            }
        }
    }
    let ridge = cfg.ridge_reg;
    for p in 0..n_params {
        if active_col[p] {
            h_mat[p * n_params + p] += ridge;
        }
    }

    let eval_state = |z_vec: &[f64]| -> (f64, f64, Vec<f64>) {
        let mut res = Vec::with_capacity(n_obs);
        let mut sse = 0.0;
        for (i, row) in rows.iter().enumerate() {
            let mut pred = 0.0;
            for c in 0..row.n_terms {
                let p = row.vars[c];
                if active_col[p] {
                    pred += (row.vals[c] / scale[p]) * z_vec[p];
                }
            }
            let e = pred - r0[i];
            sse += e * e;
            res.push(e);
        }
        let mut reg = 0.0;
        for p in 0..n_params {
            if active_col[p] {
                reg += z_vec[p] * z_vec[p];
            }
        }
        (0.5 * sse + 0.5 * ridge * reg, sse / (n_obs as f64), res)
    };

    let mut lm_lambda = cfg.lm_lambda_init;
    let (mut phi_cur, mse_init, mut res_cur) = eval_state(&z);
    let mut mse_history = Vec::with_capacity(cfg.max_iters + 1);
    mse_history.push(mse_init);

    let mut grad = vec![0.0; n_params];
    let mut free_vars = Vec::with_capacity(n_params);
    let mut z_cand = vec![0.0; n_params];
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..cfg.max_iters {
        iterations = iter + 1;
        grad.fill(0.0);
        for (i, row) in rows.iter().enumerate() {
            let e = res_cur[i];
            for c in 0..row.n_terms {
                let p = row.vars[c];
                if active_col[p] {
                    grad[p] += (row.vals[c] / scale[p]) * e;
                }
            }
        }
        for p in 0..n_params {
            if active_col[p] {
                grad[p] += ridge * z[p];
            }
        }

        // KKT projected gradient infinity norm & active-set identification.
        free_vars.clear();
        let mut proj_grad_inf = 0.0_f64;
        for p in 0..n_params {
            if !active_col[p] {
                continue;
            }
            let bound_tol_lo = 1e-12 * (1.0 + lb_z[p].abs());
            let bound_tol_hi = 1e-12 * (1.0 + ub_z[p].abs());
            let at_lo = z[p] <= lb_z[p] + bound_tol_lo;
            let at_hi = z[p] >= ub_z[p] - bound_tol_hi;
            let g_p = grad[p];

            let pg = z[p] - (z[p] - g_p).clamp(lb_z[p], ub_z[p]);
            let pg_abs = pg.abs();
            if pg_abs > proj_grad_inf {
                proj_grad_inf = pg_abs;
            }
            if !((at_lo && g_p >= 0.0) || (at_hi && g_p <= 0.0)) {
                free_vars.push(p);
            }
        }

        if free_vars.is_empty() || proj_grad_inf <= cfg.tol * g_scale {
            converged = true;
            break;
        }

        // Assemble reduced SPD normal system (H_FF + lm_lambda * I) dz_F = -g_F.
        let nf = free_vars.len();
        let mut h_red = vec![0.0; nf * nf];
        let mut rhs_red = vec![0.0; nf];
        let mut accepted = false;

        loop {
            for r in 0..nf {
                let pr = free_vars[r];
                rhs_red[r] = -grad[pr];
                for c in 0..nf {
                    let pc = free_vars[c];
                    h_red[r * nf + c] = h_mat[pr * n_params + pc];
                }
                h_red[r * nf + r] += lm_lambda;
            }

            if let Ok(dz_red) = cholesky_solve_spd(&h_red, &rhs_red, nf) {
                z_cand.copy_from_slice(&z);
                for (r, &pr) in free_vars.iter().enumerate() {
                    z_cand[pr] = (z[pr] + dz_red[r]).clamp(lb_z[pr], ub_z[pr]);
                }
                let (phi_new, mse_new, res_new) = eval_state(&z_cand);
                if phi_new.is_finite() && phi_new < phi_cur {
                    let mut step_sq = 0.0;
                    let mut norm_sq = 0.0;
                    for p in 0..n_params {
                        if active_col[p] {
                            let d = z_cand[p] - z[p];
                            step_sq += d * d;
                            norm_sq += z_cand[p] * z_cand[p];
                        }
                    }
                    let rel_step = step_sq.sqrt() / norm_sq.sqrt().max(1.0);
                    let rel_phi = (phi_cur - phi_new) / phi_cur.abs().max(1.0);
                    z.copy_from_slice(&z_cand);
                    phi_cur = phi_new;
                    res_cur = res_new;
                    mse_history.push(mse_new);
                    lm_lambda = (lm_lambda * 0.25).max(cfg.lm_lambda_min);
                    accepted = true;
                    if rel_step <= cfg.tol && rel_phi <= cfg.tol.max(1e-14) {
                        converged = true;
                    }
                    break;
                }
            }

            if lm_lambda >= cfg.lm_lambda_max {
                break;
            }
            lm_lambda = (lm_lambda * 4.0).min(cfg.lm_lambda_max);
        }

        if converged {
            break;
        }
        if !accepted {
            if proj_grad_inf <= 1e-6 * g_scale {
                converged = true;
            }
            break;
        }
    }

    let mut theta = vec![0.0; n_params];
    for p in 0..n_params {
        if active_col[p] {
            theta[p] = (prior[p] + z[p] / scale[p]).clamp(lb[p], ub[p]);
        } else {
            theta[p] = theta_init_clamped[p];
        }
    }

    Ok(BoxQpSolution {
        theta,
        iterations,
        converged,
        mse_history,
    })
}

/// Compute RMSE, global R^2, and per-DoF R^2 across `(samples, active_dofs)`.
fn compute_fit_metrics(
    samples: &[TorqueTrajectorySample],
    rnea_base: &[Vec<f64>],
    active_dofs: &[usize],
    nv: usize,
    mass_scale: f64,
    armature: &[f64],
    damping: &[f64],
    frictionloss: &[f64],
    v_eps: f64,
) -> (f64, f64, Vec<f64>) {
    let n_s = samples.len();
    let k_cnt = active_dofs.len();
    let n_obs = (n_s * k_cnt) as f64;

    let mut y_sum = 0.0;
    let mut sse_tot = 0.0;
    let mut joint_r2 = vec![0.0; nv];

    for &j in active_dofs {
        let mut j_sum = 0.0;
        let mut j_sse = 0.0;
        for t in 0..n_s {
            let y = samples[t].tau_meas[j];
            let qd_j = samples[t].qd[j];
            let qdd_j = samples[t].qdd[j];
            let y_hat = mass_scale * rnea_base[t][j]
                + armature[j] * qdd_j
                + damping[j] * qd_j
                + frictionloss[j] * (qd_j / v_eps).tanh();
            let err = y_hat - y;
            j_sum += y;
            j_sse += err * err;
        }
        let j_mean = j_sum / (n_s as f64);
        let mut j_sst = 0.0;
        for t in 0..n_s {
            let d = samples[t].tau_meas[j] - j_mean;
            j_sst += d * d;
        }
        joint_r2[j] = if j_sst <= 1e-15 {
            if j_sse <= 1e-15 { 1.0 } else { 0.0 }
        } else {
            1.0 - j_sse / j_sst
        };
        y_sum += j_sum;
        sse_tot += j_sse;
    }

    let y_mean = y_sum / n_obs;
    let mut sst_tot = 0.0;
    for &j in active_dofs {
        for t in 0..n_s {
            let d = samples[t].tau_meas[j] - y_mean;
            sst_tot += d * d;
        }
    }
    let rmse = (sse_tot / n_obs).sqrt();
    let r2 = if sst_tot <= 1e-15 {
        if sse_tot <= 1e-15 { 1.0 } else { 0.0 }
    } else {
        1.0 - sse_tot / sst_tot
    };
    (rmse, r2, joint_r2)
}

/// Identify `(mass_scale, armature, damping, frictionloss)` from measured torque trajectories.
///
/// Uses [`compute_rnea`] (evaluated in parallel via Rayon) for the rigid-body inertial/Coriolis/gravity
/// regressor and solves the column-equilibrated ridge-regularized normal equations via active-set
/// box-constrained Levenberg-Marquardt Cholesky factorization.
///
/// When `cfg.fit_mass_scale == false`, the problem decouples across joints and each active DoF's
/// `3x3` `(armature, damping, frictionloss)` normal system is solved in parallel with Rayon.
pub fn identify_torque_dynamics(
    tree: &ArticulationTreeRs,
    samples: &[TorqueTrajectorySample],
    cfg: &TorqueSysIdConfig,
) -> Result<TorqueSysIdResult, String> {
    let t0 = Instant::now();
    let nv = tree.n_v;
    let nq = tree.n_q;
    if nv == 0 {
        return Err("articulation tree has zero velocity DoFs (n_v == 0)".into());
    }
    if samples.is_empty() {
        return Err("torque SysID requires at least one trajectory sample".into());
    }
    cfg.validate(nv)?;

    let active_dofs = resolve_active_dofs(tree, cfg);
    if active_dofs.is_empty() {
        return Err("no active DoFs selected for torque SysID".into());
    }

    // Validate all samples before running parallel RNEA.
    for (t, s) in samples.iter().enumerate() {
        if s.q.len() != nq || s.qd.len() != nv || s.qdd.len() != nv || s.tau_meas.len() != nv {
            return Err(format!(
                "sample {t} dim mismatch: expected (q={nq}, qd={nv}, qdd={nv}, tau={nv}), got ({}, {}, {}, {})",
                s.q.len(),
                s.qd.len(),
                s.qdd.len(),
                s.tau_meas.len()
            ));
        }
        if s.q.iter().any(|v| !v.is_finite())
            || s.qd.iter().any(|v| !v.is_finite())
            || s.qdd.iter().any(|v| !v.is_finite())
            || s.tau_meas.iter().any(|v| !v.is_finite())
        {
            return Err(format!("sample {t} contains non-finite values"));
        }
    }

    // Parallel RNEA evaluation at unit mass_scale (strictly linear in mass_scale).
    let rnea_base: Vec<Vec<f64>> = if samples.len() >= 16 {
        samples
            .par_iter()
            .map(|s| compute_rnea(tree, &s.q, Some(&s.qd), Some(&s.qdd), 1.0))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        samples
            .iter()
            .map(|s| compute_rnea(tree, &s.q, Some(&s.qd), Some(&s.qdd), 1.0))
            .collect::<Result<Vec<_>, _>>()?
    };

    for (t, r) in rnea_base.iter().enumerate() {
        if r.iter().any(|v| !v.is_finite()) {
            return Err(format!("RNEA produced non-finite torque at sample {t}"));
        }
    }

    // Build initial guesses (clamped to bounds).
    let mut init_arm = vec![0.0_f64.clamp(cfg.armature_bounds[0], cfg.armature_bounds[1]); nv];
    let mut init_dmp = vec![0.0_f64.clamp(cfg.damping_bounds[0], cfg.damping_bounds[1]); nv];
    let mut init_frc = vec![0.0_f64.clamp(cfg.frictionloss_bounds[0], cfg.frictionloss_bounds[1]); nv];
    for j in 0..nv {
        if let Some(&v) = cfg.init_armature.get(j) {
            init_arm[j] = v.clamp(cfg.armature_bounds[0], cfg.armature_bounds[1]);
        }
        if let Some(&v) = cfg.init_damping.get(j) {
            init_dmp[j] = v.clamp(cfg.damping_bounds[0], cfg.damping_bounds[1]);
        }
        if let Some(&v) = cfg.init_frictionloss.get(j) {
            init_frc[j] = v.clamp(cfg.frictionloss_bounds[0], cfg.frictionloss_bounds[1]);
        }
    }
    let init_ms = if cfg.fit_mass_scale {
        cfg.init_mass_scale
            .clamp(cfg.mass_scale_bounds[0], cfg.mass_scale_bounds[1])
    } else {
        cfg.fixed_mass_scale
    };

    let (initial_rmse, _init_r2, _init_jr2) = compute_fit_metrics(
        samples,
        &rnea_base,
        &active_dofs,
        nv,
        init_ms,
        &init_arm,
        &init_dmp,
        &init_frc,
        cfg.v_eps,
    );

    let k_cnt = active_dofs.len();
    let n_s = samples.len();
    let mut armature = init_arm.clone();
    let mut damping = init_dmp.clone();
    let mut frictionloss = init_frc.clone();
    let mass_scale: f64;
    let iterations: usize;
    let converged: bool;
    let loss_history: Vec<f64>;

    if cfg.fit_mass_scale {
        let n_params = 1 + 3 * k_cnt;
        let mut lb = vec![0.0; n_params];
        let mut ub = vec![0.0; n_params];
        let mut init_vec = vec![0.0; n_params];
        let mut prior_vec = vec![0.0; n_params];

        lb[0] = cfg.mass_scale_bounds[0];
        ub[0] = cfg.mass_scale_bounds[1];
        init_vec[0] = init_ms;
        prior_vec[0] = 1.0_f64.clamp(lb[0], ub[0]);

        for (k, &j) in active_dofs.iter().enumerate() {
            let ia = 1 + 3 * k;
            let id = ia + 1;
            let ifr = ia + 2;
            lb[ia] = cfg.armature_bounds[0];
            ub[ia] = cfg.armature_bounds[1];
            init_vec[ia] = init_arm[j];
            prior_vec[ia] = 0.0_f64.clamp(lb[ia], ub[ia]);

            lb[id] = cfg.damping_bounds[0];
            ub[id] = cfg.damping_bounds[1];
            init_vec[id] = init_dmp[j];
            prior_vec[id] = 0.0_f64.clamp(lb[id], ub[id]);

            lb[ifr] = cfg.frictionloss_bounds[0];
            ub[ifr] = cfg.frictionloss_bounds[1];
            init_vec[ifr] = init_frc[j];
            prior_vec[ifr] = 0.0_f64.clamp(lb[ifr], ub[ifr]);
        }

        let mut rows = Vec::with_capacity(n_s * k_cnt);
        for t in 0..n_s {
            let s = &samples[t];
            let rb = &rnea_base[t];
            for (k, &j) in active_dofs.iter().enumerate() {
                let ia = 1 + 3 * k;
                let qd_j = s.qd[j];
                let qdd_j = s.qdd[j];
                rows.push(SparseObsRow {
                    vars: [0, ia, ia + 1, ia + 2],
                    vals: [rb[j], qdd_j, qd_j, (qd_j / cfg.v_eps).tanh()],
                    n_terms: 4,
                    target: s.tau_meas[j],
                });
            }
        }

        let sol = solve_box_qp_lm(&rows, n_params, &init_vec, &prior_vec, &lb, &ub, cfg)?;
        mass_scale = sol.theta[0];
        for (k, &j) in active_dofs.iter().enumerate() {
            let ia = 1 + 3 * k;
            armature[j] = sol.theta[ia];
            damping[j] = sol.theta[ia + 1];
            frictionloss[j] = sol.theta[ia + 2];
        }
        iterations = sol.iterations;
        converged = sol.converged;
        loss_history = sol.mse_history;
    } else {
        // Fixed mass_scale: decouple into K independent 3x3 problems solved in parallel via Rayon.
        let fixed_ms = cfg.fixed_mass_scale;
        let lb3 = [
            cfg.armature_bounds[0],
            cfg.damping_bounds[0],
            cfg.frictionloss_bounds[0],
        ];
        let ub3 = [
            cfg.armature_bounds[1],
            cfg.damping_bounds[1],
            cfg.frictionloss_bounds[1],
        ];
        let prior3 = [
            0.0_f64.clamp(lb3[0], ub3[0]),
            0.0_f64.clamp(lb3[1], ub3[1]),
            0.0_f64.clamp(lb3[2], ub3[2]),
        ];

        let per_joint: Vec<(usize, BoxQpSolution)> = active_dofs
            .par_iter()
            .map(|&j| {
                let mut rows = Vec::with_capacity(n_s);
                for t in 0..n_s {
                    let s = &samples[t];
                    let qd_j = s.qd[j];
                    let qdd_j = s.qdd[j];
                    rows.push(SparseObsRow {
                        vars: [0, 1, 2, usize::MAX],
                        vals: [qdd_j, qd_j, (qd_j / cfg.v_eps).tanh(), 0.0],
                        n_terms: 3,
                        target: s.tau_meas[j] - fixed_ms * rnea_base[t][j],
                    });
                }
                let init3 = [init_arm[j], init_dmp[j], init_frc[j]];
                let sol = solve_box_qp_lm(&rows, 3, &init3, &prior3, &lb3, &ub3, cfg)?;
                Ok((j, sol))
            })
            .collect::<Result<Vec<_>, String>>()?;

        let mut max_iter = 0usize;
        let mut all_conv = true;
        let mut max_hist_len = 0usize;
        for (j, sol) in &per_joint {
            armature[*j] = sol.theta[0];
            damping[*j] = sol.theta[1];
            frictionloss[*j] = sol.theta[2];
            if sol.iterations > max_iter {
                max_iter = sol.iterations;
            }
            all_conv &= sol.converged;
            if sol.mse_history.len() > max_hist_len {
                max_hist_len = sol.mse_history.len();
            }
        }
        let mut agg_hist = vec![0.0; max_hist_len];
        for h_i in 0..max_hist_len {
            let mut sum = 0.0;
            for (_, sol) in &per_joint {
                let v = sol
                    .mse_history
                    .get(h_i)
                    .copied()
                    .unwrap_or_else(|| *sol.mse_history.last().unwrap_or(&0.0));
                sum += v;
            }
            agg_hist[h_i] = sum / (k_cnt as f64);
        }
        mass_scale = fixed_ms;
        iterations = max_iter;
        converged = all_conv;
        loss_history = agg_hist;
    }

    let (final_rmse, r2_score, joint_r2) = compute_fit_metrics(
        samples,
        &rnea_base,
        &active_dofs,
        nv,
        mass_scale,
        &armature,
        &damping,
        &frictionloss,
        cfg.v_eps,
    );

    Ok(TorqueSysIdResult {
        armature,
        damping,
        frictionloss,
        mass_scale,
        initial_rmse,
        final_rmse,
        r2_score,
        joint_r2,
        iterations,
        converged,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        active_dofs,
        n_samples: n_s,
        loss_history,
    })
}

/// Run [`identify_torque_dynamics`] across multiple independent trajectories in parallel via Rayon.
pub fn identify_joint_dynamics_batch(
    tree: &ArticulationTreeRs,
    trajectories: &[Vec<TorqueTrajectorySample>],
    cfg: &TorqueSysIdConfig,
) -> Result<Vec<TorqueSysIdResult>, String> {
    if trajectories.is_empty() {
        return Ok(Vec::new());
    }
    trajectories
        .par_iter()
        .map(|traj| identify_torque_dynamics(tree, traj, cfg))
        .collect()
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::featherstone::{
        build_go2_tree_rs, compile_articulation_topology, GraphTopologyInput, TopoActuatorInput,
        TopoBodyInput, TopoJointInput,
    };
    use std::collections::BTreeMap;
    use std::f64::consts::TAU;

    fn splitmix64(mut s: u64) -> u64 {
        s = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        s = (s ^ (s >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        s ^ (s >> 31)
    }

    fn det_randn(seed: u64, idx: u64) -> f64 {
        let s0 = seed ^ idx.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let h1 = splitmix64(s0);
        let h2 = splitmix64(h1.wrapping_add(0x9e37_79b9_7f4a_7c15));
        let u1 = (((h1 >> 11) as f64) + 0.5) / 9_007_199_254_740_992.0;
        let u2 = (((h2 >> 11) as f64) + 0.5) / 9_007_199_254_740_992.0;
        (-2.0 * u1.clamp(1e-15, 1.0).ln()).sqrt() * (TAU * u2).cos()
    }

    fn build_2link_vertical_arm() -> ArticulationTreeRs {
        let input = GraphTopologyInput {
            name: "arm2_vertical".into(),
            gravity: [0.0, 0.0, -9.81],
            bodies: vec![
                TopoBodyInput {
                    name: "base".into(),
                    mass_kg: 1.0,
                    inertia_diag: [0.01, 0.01, 0.01],
                    inertia_mat3: None,
                    rest_pose_7d: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    fixed: true,
                    collision_radius_m: 0.0,
                    com_local: [0.0; 3],
                    rayleigh_alpha: 0.0,
                },
                TopoBodyInput {
                    name: "link1".into(),
                    mass_kg: 2.2,
                    inertia_diag: [0.02, 0.08, 0.08],
                    inertia_mat3: None,
                    rest_pose_7d: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    fixed: false,
                    collision_radius_m: 0.0,
                    com_local: [0.22, 0.0, 0.0],
                    rayleigh_alpha: 0.0,
                },
                TopoBodyInput {
                    name: "link2".into(),
                    mass_kg: 1.4,
                    inertia_diag: [0.01, 0.04, 0.04],
                    inertia_mat3: None,
                    rest_pose_7d: [0.45, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    fixed: false,
                    collision_radius_m: 0.0,
                    com_local: [0.18, 0.0, 0.0],
                    rayleigh_alpha: 0.0,
                },
            ],
            joints: vec![
                TopoJointInput {
                    name: "j1".into(),
                    body_a: 0,
                    body_b: 1,
                    joint_type: "revolute".into(),
                    anchor_a: [0.0, 0.0, 0.0],
                    anchor_b: [0.0, 0.0, 0.0],
                    axis_local: [0.0, 1.0, 0.0],
                    rel_pose_quat: [0.0, 0.0, 0.0, 1.0],
                    actuator_idx: 0,
                    kp: 80.0,
                    kd: 4.0,
                    tau_max: 50.0,
                    omega_max: 12.0,
                    limits: Some([-3.0, 3.0]),
                },
                TopoJointInput {
                    name: "j2".into(),
                    body_a: 1,
                    body_b: 2,
                    joint_type: "revolute".into(),
                    anchor_a: [0.45, 0.0, 0.0],
                    anchor_b: [0.0, 0.0, 0.0],
                    axis_local: [0.0, 1.0, 0.0],
                    rel_pose_quat: [0.0, 0.0, 0.0, 1.0],
                    actuator_idx: 1,
                    kp: 60.0,
                    kd: 3.0,
                    tau_max: 40.0,
                    omega_max: 12.0,
                    limits: Some([-2.8, 2.8]),
                },
            ],
            actuators: vec![
                TopoActuatorInput { name: "j1".into() },
                TopoActuatorInput { name: "j2".into() },
            ],
            beams: Vec::new(),
            capsule_colliders: Vec::new(),
            box_colliders: Vec::new(),
            default_joint_pos: BTreeMap::new(),
            joint_armature: BTreeMap::new(),
            default_armature: 0.0,
            joint_frictionloss: BTreeMap::new(),
            default_frictionloss: 0.0,
        };
        compile_articulation_topology(&input).expect("2-link arm must compile")
    }

    fn make_2link_samples(
        tree: &ArticulationTreeRs,
        n_samples: usize,
        mass_scale: f64,
        arm: &[f64],
        dmp: &[f64],
        frc: &[f64],
        v_eps: f64,
        noise_std: f64,
        seed: u64,
    ) -> Vec<TorqueTrajectorySample> {
        let mut samples = Vec::with_capacity(n_samples);
        let dt = 0.015;
        for t in 0..n_samples {
            let ts = t as f64 * dt;
            let q = vec![
                0.7 * (1.1 * ts).sin() + 0.35 * (2.9 * ts + 0.4).cos(),
                0.8 * (1.7 * ts + 0.7).sin() + 0.30 * (3.7 * ts - 0.5).cos(),
            ];
            let qd = vec![
                0.7 * 1.1 * (1.1 * ts).cos() - 0.35 * 2.9 * (2.9 * ts + 0.4).sin(),
                0.8 * 1.7 * (1.7 * ts + 0.7).cos() - 0.30 * 3.7 * (3.7 * ts - 0.5).sin(),
            ];
            let qdd = vec![
                -0.7 * 1.1 * 1.1 * (1.1 * ts).sin() - 0.35 * 2.9 * 2.9 * (2.9 * ts + 0.4).cos(),
                -0.8 * 1.7 * 1.7 * (1.7 * ts + 0.7).sin() - 0.30 * 3.7 * 3.7 * (3.7 * ts - 0.5).cos(),
            ];
            let mut tau = compute_rnea(tree, &q, Some(&qd), Some(&qdd), mass_scale).unwrap();
            for j in 0..tree.n_v {
                tau[j] += arm[j] * qdd[j] + dmp[j] * qd[j] + frc[j] * (qd[j] / v_eps).tanh();
                if noise_std > 0.0 {
                    tau[j] += noise_std * det_randn(seed, (t * 8 + j) as u64);
                }
            }
            samples.push(TorqueTrajectorySample {
                q,
                qd,
                qdd,
                tau_meas: tau,
            });
        }
        samples
    }

    fn make_go2_samples(
        tree: &ArticulationTreeRs,
        n_samples: usize,
        mass_scale: f64,
        arm: &[f64],
        dmp: &[f64],
        frc: &[f64],
        v_eps: f64,
        noise_std: f64,
        seed: u64,
    ) -> Vec<TorqueTrajectorySample> {
        let mut samples = Vec::with_capacity(n_samples);
        let dt = 0.012;
        for t in 0..n_samples {
            let ts = t as f64 * dt;
            let mut q = tree.q_default.clone();
            let mut qd = vec![0.0; tree.n_v];
            let mut qdd = vec![0.0; tree.n_v];

            // Gentle floating-base pitch/roll/heave excitation
            let roll = 0.12 * (0.9 * ts).sin();
            let pitch = 0.10 * (1.3 * ts + 0.2).sin();
            let hr = 0.5 * roll;
            let hp = 0.5 * pitch;
            let qx = hr.sin() * hp.cos();
            let qy = hr.cos() * hp.sin();
            let qz = -hr.sin() * hp.sin();
            let qw = hr.cos() * hp.cos();
            q[2] += 0.03 * (1.5 * ts).sin();
            q[3] = qx;
            q[4] = qy;
            q[5] = qz;
            q[6] = qw;
            qd[0] = 0.12 * 0.9 * (0.9 * ts).cos();
            qd[1] = 0.10 * 1.3 * (1.3 * ts + 0.2).cos();
            qd[5] = 0.03 * 1.5 * (1.5 * ts).cos();
            qdd[0] = -0.12 * 0.9 * 0.9 * (0.9 * ts).sin();
            qdd[1] = -0.10 * 1.3 * 1.3 * (1.3 * ts + 0.2).sin();
            qdd[5] = -0.03 * 1.5 * 1.5 * (1.5 * ts).sin();

            // Rich multi-frequency excitation across all 12 actuated joints (DoFs 6..18)
            for k in 0..12 {
                let f1 = 1.1 + 0.23 * (k as f64);
                let f2 = 2.7 + 0.19 * (k as f64);
                let ph = 0.41 * (k as f64);
                let a1 = 0.35;
                let a2 = 0.18;
                let qi = 7 + k;
                let vi = 6 + k;
                q[qi] = tree.q_default[qi] + a1 * (f1 * ts + ph).sin() + a2 * (f2 * ts - ph).cos();
                qd[vi] = a1 * f1 * (f1 * ts + ph).cos() - a2 * f2 * (f2 * ts - ph).sin();
                qdd[vi] = -a1 * f1 * f1 * (f1 * ts + ph).sin() - a2 * f2 * f2 * (f2 * ts - ph).cos();
            }

            let mut tau = compute_rnea(tree, &q, Some(&qd), Some(&qdd), mass_scale).unwrap();
            for j in 6..18 {
                tau[j] += arm[j] * qdd[j] + dmp[j] * qd[j] + frc[j] * (qd[j] / v_eps).tanh();
                if noise_std > 0.0 {
                    tau[j] += noise_std * det_randn(seed, (t * 32 + j) as u64);
                }
            }
            // Zero out unactuated floating-base measured torques to confirm automatic exclusion.
            for j in 0..6 {
                tau[j] = 0.0;
            }
            samples.push(TorqueTrajectorySample {
                q,
                qd,
                qdd,
                tau_meas: tau,
            });
        }
        samples
    }

    #[test]
    fn test_rnea_linearity_in_mass_scale() {
        let tree = build_go2_tree_rs(25.0, 0.5, 0.8);
        let samples = make_go2_samples(
            &tree,
            4,
            1.0,
            &vec![0.0; tree.n_v],
            &vec![0.0; tree.n_v],
            &vec![0.0; tree.n_v],
            0.02,
            0.0,
            1,
        );
        let s = &samples[2];
        let t1 = compute_rnea(&tree, &s.q, Some(&s.qd), Some(&s.qdd), 1.0).unwrap();
        let ts = compute_rnea(&tree, &s.q, Some(&s.qd), Some(&s.qdd), 1.37).unwrap();
        for j in 0..tree.n_v {
            assert!(
                (ts[j] - 1.37 * t1[j]).abs() < 1e-12,
                "mass_scale linearity violated at dof {j}: {} vs {}",
                ts[j],
                1.37 * t1[j]
            );
        }
    }

    #[test]
    fn test_recover_2link_noisy_params_under_2pct() {
        let tree = build_2link_vertical_arm();
        let cfg = TorqueSysIdConfig::default();
        let true_ms = 1.28;
        let true_arm = vec![0.18, 0.11];
        let true_dmp = vec![0.85, 0.52];
        let true_frc = vec![1.10, 0.75];

        let samples = make_2link_samples(
            &tree, 280, true_ms, &true_arm, &true_dmp, &true_frc, cfg.v_eps, 0.005, 42,
        );
        let res = identify_torque_dynamics(&tree, &samples, &cfg).expect("2-link sysid failed");

        assert!(res.converged);
        assert!(res.r2_score > 0.999, "r2={}", res.r2_score);
        assert!(res.final_rmse < res.initial_rmse * 0.01);

        let ms_err = (res.mass_scale - true_ms).abs() / true_ms;
        assert!(ms_err < 0.02, "mass_scale err={ms_err:.4}");
        for j in 0..2 {
            let ea = (res.armature[j] - true_arm[j]).abs() / true_arm[j];
            let ed = (res.damping[j] - true_dmp[j]).abs() / true_dmp[j];
            let ef = (res.frictionloss[j] - true_frc[j]).abs() / true_frc[j];
            assert!(ea < 0.02, "dof {j} armature err={ea:.4}");
            assert!(ed < 0.02, "dof {j} damping err={ed:.4}");
            assert!(ef < 0.02, "dof {j} frictionloss err={ef:.4}");
            assert!(res.joint_r2[j] > 0.999);
        }
    }

    #[test]
    fn test_recover_go2_noisy_params_and_batch_rayon() {
        let tree = build_go2_tree_rs(25.0, 0.5, 0.8);
        let cfg = TorqueSysIdConfig::default();
        let true_ms = 1.18;
        let mut true_arm = vec![0.0; tree.n_v];
        let mut true_dmp = vec![0.0; tree.n_v];
        let mut true_frc = vec![0.0; tree.n_v];
        for j in 6..18 {
            let k = (j - 6) as f64;
            true_arm[j] = 0.08 + 0.01 * (k % 3.0);
            true_dmp[j] = 0.45 + 0.05 * (k % 4.0);
            true_frc[j] = 0.65 + 0.06 * (k % 3.0);
        }

        let traj_a = make_go2_samples(
            &tree, 260, true_ms, &true_arm, &true_dmp, &true_frc, cfg.v_eps, 0.003, 101,
        );
        let traj_b = make_go2_samples(
            &tree, 260, true_ms, &true_arm, &true_dmp, &true_frc, cfg.v_eps, 0.003, 202,
        );
        let results =
            identify_joint_dynamics_batch(&tree, &[traj_a, traj_b], &cfg).expect("batch failed");
        assert_eq!(results.len(), 2);

        for (bi, res) in results.iter().enumerate() {
            assert!(res.converged, "batch {bi} did not converge");
            assert_eq!(res.active_dofs.len(), 12);
            assert!(res.r2_score > 0.999, "batch {bi} r2={}", res.r2_score);
            assert!(res.final_rmse < 0.01);

            let ms_err = (res.mass_scale - true_ms).abs() / true_ms;
            assert!(ms_err < 0.02, "batch {bi} mass_scale err={ms_err:.4}");
            for j in 6..18 {
                let ea = (res.armature[j] - true_arm[j]).abs() / true_arm[j];
                let ed = (res.damping[j] - true_dmp[j]).abs() / true_dmp[j];
                let ef = (res.frictionloss[j] - true_frc[j]).abs() / true_frc[j];
                assert!(ea < 0.02, "batch {bi} dof {j} armature err={ea:.4}");
                assert!(ed < 0.02, "batch {bi} dof {j} damping err={ed:.4}");
                assert!(ef < 0.02, "batch {bi} dof {j} frictionloss err={ef:.4}");
            }
        }
    }

    #[test]
    fn test_fixed_mass_scale_per_joint_rayon_path() {
        let tree = build_2link_vertical_arm();
        let true_ms = 1.35;
        let true_arm = vec![0.14, 0.09];
        let true_dmp = vec![0.60, 0.40];
        let true_frc = vec![0.80, 0.50];
        let cfg = TorqueSysIdConfig {
            fit_mass_scale: false,
            fixed_mass_scale: true_ms,
            ..Default::default()
        };
        let samples = make_2link_samples(
            &tree, 160, true_ms, &true_arm, &true_dmp, &true_frc, cfg.v_eps, 0.002, 7,
        );
        let res = identify_torque_dynamics(&tree, &samples, &cfg).expect("fixed mass sysid failed");
        assert!(res.converged);
        assert!((res.mass_scale - true_ms).abs() < 1e-15);
        assert!(res.r2_score > 0.9999);
        for j in 0..2 {
            assert!((res.armature[j] - true_arm[j]).abs() / true_arm[j] < 0.01);
            assert!((res.damping[j] - true_dmp[j]).abs() / true_dmp[j] < 0.01);
            assert!((res.frictionloss[j] - true_frc[j]).abs() / true_frc[j] < 0.01);
        }
    }

    #[test]
    fn test_ill_conditioned_and_empty_guards() {
        let tree = build_2link_vertical_arm();
        let cfg = TorqueSysIdConfig::default();

        // Empty sample slice must return Err.
        assert!(identify_torque_dynamics(&tree, &[], &cfg).is_err());

        // Dimension mismatch must return Err.
        let bad = TorqueTrajectorySample {
            q: vec![0.0],
            qd: vec![0.0, 0.0],
            qdd: vec![0.0, 0.0],
            tau_meas: vec![0.0, 0.0],
        };
        assert!(identify_torque_dynamics(&tree, &[bad], &cfg).is_err());

        // Non-finite sample must return Err.
        let nan_sample = TorqueTrajectorySample {
            q: vec![0.0, 0.0],
            qd: vec![f64::NAN, 0.0],
            qdd: vec![0.0, 0.0],
            tau_meas: vec![0.0, 0.0],
        };
        assert!(identify_torque_dynamics(&tree, &[nan_sample], &cfg).is_err());

        // Invalid bounds must return Err.
        let mut bad_cfg = cfg.clone();
        bad_cfg.damping_bounds = [5.0, 1.0];
        let one_s = make_2link_samples(
            &tree,
            1,
            1.0,
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            cfg.v_eps,
            0.0,
            1,
        );
        assert!(identify_torque_dynamics(&tree, &one_s, &bad_cfg).is_err());

        // Identical static samples (rank-deficient / zero qd & qdd): must remain finite and bounded.
        let static_tau = compute_rnea(&tree, &[0.3, -0.4], Some(&[0.0, 0.0]), Some(&[0.0, 0.0]), 1.2).unwrap();
        let static_sample = TorqueTrajectorySample {
            q: vec![0.3, -0.4],
            qd: vec![0.0, 0.0],
            qdd: vec![0.0, 0.0],
            tau_meas: static_tau,
        };
        let static_traj = vec![static_sample; 10];
        let res = identify_torque_dynamics(&tree, &static_traj, &cfg)
            .expect("ill-conditioned static case must not fail");
        assert!(res.mass_scale.is_finite());
        assert!(res.r2_score.is_finite());
        assert!(res.final_rmse.is_finite());
        assert!((res.mass_scale - 1.2).abs() < 1e-4);
        assert!(res.armature.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(res.damping.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(res.frictionloss.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn test_speed_derated_pd_and_net_grf_parity() {
        let tree = build_go2_tree_rs(20.0, 0.5, 0.8);
        let q0 = tree.q_default.clone();
        let mut qd0 = vec![0.0; tree.n_v];
        qd0[5] = 0.0; // vertical free-base velocity
        let mut q1 = q0.clone();
        let mut qd1 = qd0.clone();
        let dt = 0.01;
        // Free-fall body acceleration a_z = -9.81 => F_grf should equal 0 identically.
        qd1[5] = -9.81 * dt;
        q1[2] = q0[2] + 0.5 * (-9.81) * dt * dt;

        let grf = compute_net_grf(&tree, &[q1], &[qd1], 1.25, dt, Some((&q0, &qd0))).unwrap();
        assert_eq!(grf.len(), 1);
        assert!(grf[0][0].abs() < 1e-9);
        assert!(grf[0][1].abs() < 1e-9);
        assert!(grf[0][2].abs() < 1e-9);

        // Speed-derating saturation check on joint 0 (tau_max=23.7, omega_max=30.0)
        let mut qd_fast = vec![0.0; tree.n_v];
        qd_fast[6] = 15.0; // half of omega_max -> derated cap = 0.5 * 23.7 = 11.85
        let mut tgt = tree.act_default.clone();
        tgt[0] = q0[7] + 5.0; // large positive error -> tau_raw * qd > 0
        let tau = compute_speed_derated_pd_torques(&tree, &[q0], &[qd_fast], &[tgt], 1.0, 1.0)
            .unwrap();
        assert!((tau[0][0] - 11.85).abs() < 1e-12);
    }

    #[test]
    fn test_torque_sysid_config_serde_defaults() {
        let cfg: TorqueSysIdConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(cfg, TorqueSysIdConfig::default());
    }
}
