//! Differentiable Reduced-Order Model (ROM) via Implicit Function Theorem (IFT) Reverse-Mode
//! Adjoints and Millisecond Online System Identification (`RomOnlineSysId`).
//!
//! Computes exact trajectory gradients $\nabla_{u} \mathcal{L}$, $\nabla_{\theta} \mathcal{L}$,
//! and $\nabla_{(x_0, v_0)} \mathcal{L}$ across multi-step [`RomSerpWormWorld`] rollouts by
//! **reusing the cached per-segment `12x12` SPD Cholesky factors** from each forward step
//! (`5 x 12x12` triangular back-solves per step, zero matrix re-factorization!).
//!
//! Differentiable physical parameters ([`RomDiffParamKind`]):
//! - `WheelMu`: ground Coulomb friction $\mu$
//! - `WheelRolling`: tire rolling resistance coefficient $C_{rr}$
//! - `WheelClutchDragNm`: Option-1 metal needle-roller clutch drag torque $T_0$ (N·m)
//! - `StripStiffnessScale`: global multiplier on spring-steel ROM stiffness $(K_0, \mathrm{coef}_{\mathrm{nl}})$
//! - `TendonStiffness`: tendon cable stiffness $k_{\mathrm{ten}}$ (N/m)
//! - `MassScale`: robot plate mass/inertia scale factor

use crate::actuation::{
    advance_tendon_servos, evaluate_actuation_with_masses, tendon_lever_arm, ActuationState,
};
use crate::adjoint::TrajectoryLoss;
use crate::integrator::SolverError;
use crate::rom::{
    apply_s_flip, chol12_solve_only, clamp_strip_u6, eval_1strip_nl_energy_grad_hess,
    eval_1strip_nl_grad, eval_calibrated_bow_point, BeamRomEdge, BeamRomPrototype,
    GenericRomWorld, RomSerpWormWorld,
};
use crate::schur::RigidSchurFactor;
use fg_contact::{eval_arpc_site_with_mass, eval_sdf_surface_contact, ArpcSiteEval, ArpcSiteState};
use fg_ir::{ContactAttachment, ContactMode, ContactSiteSpec, DiffParamKind, DiffParamSpec};
use fg_math::{so3_dexp, Mat3, Quat, Se3, Vec3, Vec6};
use fg_sdf::{MaterialLibrary, NormalContactModel, SdfField};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Instant;

/// Physical parameter family supported by [`compute_rom_trajectory_adjoint`] and [`rom_online_sysid`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RomDiffParamKind {
    /// Ground Coulomb friction coefficient `mu_fwd` across ratchet wheels.
    WheelMu,
    /// Tire rolling resistance coefficient `rolling_resistance` across ratchet wheels.
    WheelRolling,
    /// Option-1 metal needle-roller clutch drag torque `clutch_drag_nm` (N·m).
    WheelClutchDragNm,
    /// Runtime multiplier on spring-steel strip ROM stiffness (`strip_stiffness_scale`).
    StripStiffnessScale,
    /// Axial tendon cable stiffness `stiffness` (N/m).
    TendonStiffness,
    /// Runtime multiplier on robot plate masses and rotational inertias (`mass_scale`).
    MassScale,
}

/// Specification of a single differentiable physical parameter for ROM adjoint & SysID.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RomDiffParamSpec {
    pub name: String,
    pub kind: RomDiffParamKind,
    /// Multiplicative scaling applied to the returned gradient `dL/d(p / scale)` (default `1.0`).
    #[serde(default = "default_one")]
    pub scale: f64,
    /// Lower physical bound used during [`rom_online_sysid`].
    #[serde(default = "default_min_bound")]
    pub min_val: f64,
    /// Upper physical bound used during [`rom_online_sysid`].
    #[serde(default = "default_max_bound")]
    pub max_val: f64,
}

fn default_one() -> f64 {
    1.0
}
fn default_min_bound() -> f64 {
    1e-5
}
fn default_max_bound() -> f64 {
    1e6
}

impl RomDiffParamSpec {
    pub fn new(name: impl Into<String>, kind: RomDiffParamKind, min_val: f64, max_val: f64) -> Self {
        Self {
            name: name.into(),
            kind,
            scale: 1.0,
            min_val,
            max_val,
        }
    }
}

/// Read the current scalar value of a [`RomDiffParamKind`] on `world`.
pub fn get_rom_diff_param(world: &RomSerpWormWorld, kind: RomDiffParamKind) -> f64 {
    match kind {
        RomDiffParamKind::WheelMu => world
            .graph
            .contact_sites
            .iter()
            .find_map(|s| match s.mode {
                ContactMode::RatchetWheel { mu_fwd, .. } => Some(mu_fwd),
                _ => None,
            })
            .unwrap_or(0.0),
        RomDiffParamKind::WheelRolling => world
            .graph
            .contact_sites
            .iter()
            .find_map(|s| match s.mode {
                ContactMode::RatchetWheel {
                    rolling_resistance, ..
                } => Some(rolling_resistance),
                _ => None,
            })
            .unwrap_or(0.0),
        RomDiffParamKind::WheelClutchDragNm => world
            .graph
            .contact_sites
            .iter()
            .find_map(|s| match s.mode {
                ContactMode::RatchetWheel { clutch_drag_nm, .. } => Some(clutch_drag_nm),
                _ => None,
            })
            .unwrap_or(0.0),
        RomDiffParamKind::StripStiffnessScale => world.strip_stiffness_scale,
        RomDiffParamKind::TendonStiffness => world
            .graph
            .tendons
            .first()
            .map_or(0.0, |t| t.stiffness),
        RomDiffParamKind::MassScale => world.mass_scale,
    }
}

/// Write a scalar value of a [`RomDiffParamKind`] onto `world` (invalidating tangent cache).
pub fn set_rom_diff_param(world: &mut RomSerpWormWorld, kind: RomDiffParamKind, value: f64) {
    match kind {
        RomDiffParamKind::WheelMu => {
            for s in &mut world.graph.contact_sites {
                if let ContactMode::RatchetWheel { ref mut mu_fwd, .. } = s.mode {
                    *mu_fwd = value.max(0.0);
                }
            }
        }
        RomDiffParamKind::WheelRolling => {
            for s in &mut world.graph.contact_sites {
                if let ContactMode::RatchetWheel {
                    ref mut rolling_resistance,
                    ..
                } = s.mode
                {
                    *rolling_resistance = value.max(0.0);
                }
            }
        }
        RomDiffParamKind::WheelClutchDragNm => {
            for s in &mut world.graph.contact_sites {
                if let ContactMode::RatchetWheel {
                    ref mut clutch_drag_nm,
                    ..
                } = s.mode
                {
                    *clutch_drag_nm = value.max(0.0);
                }
            }
        }
        RomDiffParamKind::StripStiffnessScale => {
            world.strip_stiffness_scale = value.max(1e-6);
        }
        RomDiffParamKind::TendonStiffness => {
            for t in &mut world.graph.tendons {
                t.stiffness = value.max(0.0);
            }
        }
        RomDiffParamKind::MassScale => {
            world.mass_scale = value.max(1e-6);
        }
    }
    world.invalidate_cache();
}

/// Output of [`compute_rom_trajectory_adjoint`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RomAdjointResult {
    /// Total scalar trajectory loss.
    pub loss: f64,
    /// Exact control gradients `dL/du[step][act_idx]`.
    pub grad_controls: Vec<Vec<f64>>,
    /// Exact parameter gradients `dL/dtheta[p]` (multiplied by `spec.scale`).
    pub grad_params: Vec<f64>,
    /// Exact initial-pose gradient `dL/dxi_0` in left-trivialized $SE(3)$ tangent coordinates.
    pub grad_init_poses: Vec<Vec6>,
    /// Exact initial-velocity gradient `dL/dv_0`.
    pub grad_init_vels: Vec<Vec6>,
    /// Recorded forward poses `[T + 1][n_plates]`.
    pub trajectory_poses: Vec<Vec<Se3>>,
    /// Forward rollout wall time (ms).
    pub forward_ms: f64,
    /// Reverse-mode IFT backward pass wall time (ms).
    pub backward_ms: f64,
}

/// Result of [`rom_online_sysid`] (millisecond parameter recovery from an observed rollout).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RomSysIdResult {
    pub param_names: Vec<String>,
    pub initial_values: Vec<f64>,
    pub recovered_values: Vec<f64>,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub iterations: usize,
    pub elapsed_ms: f64,
}

/// Configuration for [`rom_online_sysid`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RomSysIdConfig {
    pub max_iters: usize,
    pub lr: f64,
    pub grad_tol: f64,
    pub rel_loss_tol: f64,
}

impl Default for RomSysIdConfig {
    fn default() -> Self {
        Self {
            max_iters: 40,
            lr: 0.08,
            grad_tol: 1e-8,
            rel_loss_tol: 1e-9,
        }
    }
}

struct RomStepTape {
    poses_k: Vec<Se3>,
    vels_k: Vec<Vec6>,
    act_k: ActuationState,
    act_after_servo: ActuationState,
    contact_states_k: Vec<ArpcSiteState>,
    v_next: Vec<Vec6>,
    chol_l: Vec<[[f64; 12]; 12]>,
    chol_inv_d: Vec<[f64; 12]>,
    controls_k: Vec<f64>,
    bow_was_active: bool,
}

/// Evaluate segment `s`'s strip + optional strip-bow scalar contraction
/// `lambda_s^T (b_strip - S_strip * v_next_s)` strictly locally for `(pose0, pose1, v0, v1)`.
#[allow(clippy::too_many_arguments)]
fn eval_segment_strip_and_bow_scalar(
    world: &RomSerpWormWorld,
    pose0: Se3,
    pose1: Se3,
    v0: Vec6,
    v1: Vec6,
    vn0: Vec6,
    vn1: Vec6,
    lam0: Vec6,
    lam1: Vec6,
    ss: f64,
    dt: f64,
    include_bow: bool,
) -> f64 {
    let h = dt;
    let k_sc = h * (h + world.rayleigh_beta) * ss;
    let mut acc = 0.0;

    for k in 0..8 {
        let (u6, r_mid, p_mid) = world.rom.strip_kinematics(pose0, pose1, k);
        let u_c = clamp_strip_u6(u6);

        let (g_nl, k_loc_std) = if world.config.include_nonlinear_hessian {
            let (_, gn, hn) = eval_1strip_nl_energy_grad_hess(u_c, &world.rom.coef_nl);
            let k_u_tot = (world.rom.k0_u + hn).symmetrize();
            let k_safe = apply_s_flip(k_u_tot).project_spd(1e-6);
            (gn, k_safe)
        } else {
            (eval_1strip_nl_grad(u_c, &world.rom.coef_nl), world.rom.k0_std)
        };

        let y_loc = (world.rom.k0_u.mul_vec(u6) + g_nl) * ss;
        let f_loc = Vec3::new(y_loc.0[0], -y_loc.0[1], -y_loc.0[2]);
        let m_loc = Vec3::new(-y_loc.0[3], -y_loc.0[4], -y_loc.0[5]);
        let fw = r_mid.mul_vec(f_loc);
        let mw = r_mid.mul_vec(m_loc);

        let r0 = p_mid - pose0.pos;
        let r1 = p_mid - pose1.pos;
        let rhs0 = Vec6::from_parts(-h * fw, -h * (mw + r0.cross(fw)));
        let rhs1 = Vec6::from_parts(h * fw, h * (mw + r1.cross(fw)));
        acc += lam0.dot(rhs0) + lam1.dot(rhs1);

        // -lambda^T S_strip v_next = -(G1*lam1 - G0*lam0)^T Kw (G1*vn1 - G0*vn0)
        let r_t = r_mid.transpose();
        let dv_vn_lin = (vn1.lin() + vn1.ang().cross(r1)) - (vn0.lin() + vn0.ang().cross(r0));
        let dv_vn_ang = vn1.ang() - vn0.ang();
        let vn_loc = Vec6::from_parts(r_t.mul_vec(dv_vn_lin), r_t.mul_vec(dv_vn_ang));

        let dv_l_lin = (lam1.lin() + lam1.ang().cross(r1)) - (lam0.lin() + lam0.ang().cross(r0));
        let dv_l_ang = lam1.ang() - lam0.ang();
        let l_loc = Vec6::from_parts(r_t.mul_vec(dv_l_lin), r_t.mul_vec(dv_l_ang));
        acc -= k_sc * l_loc.dot(k_loc_std.mul_vec(vn_loc));

        // Optional analytic 3-point strip-bow contact against WorldSdf (calibrated bow helper)
        if include_bow && world.config.strip_bow_contact {
            let pts = world.rom.bow_world_points(u_c, r_mid, p_mid);
            const W0_ARR: [f64; 3] = [0.75, 0.50, 0.25];
            let imp_bp = world.config.implicit_contact;
            for bp in 0..3 {
                let p_bp = pts[bp];
                let q_bp = world.sdf.query(p_bp);
                if q_bp.phi < 0.002 {
                    let w0 = W0_ARR[bp];
                    let w1 = 1.0 - w0;
                    let r0p = p_bp - pose0.pos;
                    let r1p = p_bp - pose1.pos;
                    let v_bp = w0 * (v0.lin() + v0.ang().cross(r0p))
                        + w1 * (v1.lin() + v1.ang().cross(r1p));
                    let ev_bp = eval_calibrated_bow_point(
                        p_bp,
                        v_bp,
                        0.002,
                        bp,
                        world.sdf.as_ref(),
                        &world.sdf.materials,
                        h,
                        imp_bp,
                    );
                    if ev_bp.active {
                        let f_bp = ev_bp.force_world;
                        let r0_w = Vec6::from_parts(w0 * h * f_bp, w0 * h * r0p.cross(f_bp));
                        let r1_w = Vec6::from_parts(w1 * h * f_bp, w1 * h * r1p.cross(f_bp));
                        acc += lam0.dot(r0_w) + lam1.dot(r1_w);
                        if imp_bp && ev_bp.k_tan_3x3.trace() > 0.0 {
                            let vn_bp = w0 * (vn0.lin() + vn0.ang().cross(r0p))
                                + w1 * (vn1.lin() + vn1.ang().cross(r1p));
                            let l_bp = w0 * (lam0.lin() + lam0.ang().cross(r0p))
                                + w1 * (lam1.lin() + lam1.ang().cross(r1p));
                            acc -= l_bp.dot(ev_bp.k_tan_3x3.mul_vec(vn_bp));
                        }
                    }
                }
            }
        }
    }
    acc
}

/// Evaluate a single ARPC wheel contact site's Lagrangian contraction:
/// Scalar local Lagrangian contribution for an ARPC contact site alongside its discrete regime bitmask.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_arpc_scalar_from_eval(
    ev: &ArpcSiteEval,
    vn_p: Vec6,
    lam_p: Vec6,
    implicit_contact: bool,
    bar_spin: f64,
    bar_mem: Vec3,
    bar_play: f64,
    bar_sink: f64,
    dt: f64,
) -> (f64, u8) {
    let mut acc = bar_spin * ev.next_state.spin
        + bar_mem.dot(ev.next_state.memory_world)
        + bar_play * ev.next_state.ratchet_play
        + bar_sink * ev.next_state.soil_sinkage;
    if ev.active {
        if implicit_contact {
            acc += dt * lam_p.dot(ev.wrench) - lam_p.dot(ev.k_tan.mul_vec(vn_p));
        } else {
            acc += dt * lam_p.dot(ev.wrench - ev.wrench_comp);
        }
    }
    (acc, ev.regime_bits)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_arpc_site_scalar_with_regime(
    sdf: &dyn SdfField,
    materials: &MaterialLibrary,
    implicit_contact: bool,
    site: &ContactSiteSpec,
    pose_p: Se3,
    vel_p: Vec6,
    cs_in: ArpcSiteState,
    vn_p: Vec6,
    lam_p: Vec6,
    bar_spin: f64,
    bar_mem: Vec3,
    bar_play: f64,
    bar_sink: f64,
    eff_mass: f64,
    dt: f64,
) -> (f64, u8) {
    let ev = eval_arpc_site_with_mass(
        site,
        pose_p,
        vel_p,
        sdf,
        materials,
        &cs_in,
        dt,
        implicit_contact,
        eff_mass,
    );
    eval_arpc_scalar_from_eval(
        &ev,
        vn_p,
        lam_p,
        implicit_contact,
        bar_spin,
        bar_mem,
        bar_play,
        bar_sink,
        dt,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_arpc_site_scalar(
    sdf: &dyn SdfField,
    materials: &MaterialLibrary,
    implicit_contact: bool,
    site: &ContactSiteSpec,
    pose_p: Se3,
    vel_p: Vec6,
    cs_in: ArpcSiteState,
    vn_p: Vec6,
    lam_p: Vec6,
    bar_spin: f64,
    bar_mem: Vec3,
    bar_play: f64,
    bar_sink: f64,
    eff_mass: f64,
    dt: f64,
) -> f64 {
    eval_arpc_site_scalar_with_regime(
        sdf,
        materials,
        implicit_contact,
        site,
        pose_p,
        vel_p,
        cs_in,
        vn_p,
        lam_p,
        bar_spin,
        bar_mem,
        bar_play,
        bar_sink,
        eff_mass,
        dt,
    )
    .0
}

/// Regime-consistent finite difference avoiding non-smooth ARPC mode boundary jumps (`free_rolling` / `sliding`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn arpc_regime_fd(
    f0: f64,
    reg0: u8,
    fp: f64,
    reg_p: u8,
    hp: f64,
    fm: f64,
    reg_m: u8,
    hm: f64,
) -> f64 {
    match (hp > 0.0 && reg_p == reg0, hm > 0.0 && reg_m == reg0) {
        (true, true) => (fp - fm) / (hp + hm),
        (true, false) => (fp - f0) / hp,
        (false, true) => (f0 - fm) / hm,
        (false, false) => {
            let denom = hp + hm;
            if denom > 0.0 {
                (fp - fm) / denom
            } else {
                0.0
            }
        }
    }
}

/// Accumulate pose, velocity, and persistent ARPC state VJPs for one rigid-body-attached contact site.
#[allow(clippy::too_many_arguments)]
fn accumulate_rigid_body_arpc_vjp(
    sdf: &dyn SdfField,
    materials: &MaterialLibrary,
    implicit_contact: bool,
    site: &ContactSiteSpec,
    pose_p: Se3,
    vel_p: Vec6,
    cs0: ArpcSiteState,
    vn_p: Vec6,
    lam_p: Vec6,
    bs: f64,
    bm: Vec3,
    bp: f64,
    bk: f64,
    eff_m: f64,
    dt: f64,
    eps_x: f64,
    eps_v: f64,
    bar_x: &mut Vec6,
    bar_v: &mut Vec6,
    bar_spin: &mut f64,
    bar_mem: &mut Vec3,
    bar_play: &mut f64,
    bar_sink: &mut f64,
) {
    let ev_base = eval_arpc_site_with_mass(
        site,
        pose_p,
        vel_p,
        sdf,
        materials,
        &cs0,
        dt,
        implicit_contact,
        eff_m,
    );
    let has_state_bar = bs != 0.0 || bm.norm_sq() > 0.0 || bp != 0.0 || bk != 0.0;
    if !ev_base.active && !has_state_bar {
        return;
    }
    let (f0, reg0) = eval_arpc_scalar_from_eval(
        &ev_base,
        vn_p,
        lam_p,
        implicit_contact,
        bs,
        bm,
        bp,
        bk,
        dt,
    );
    let eval_at = |px: Se3, vx: Vec6, cx: ArpcSiteState| -> (f64, u8) {
        eval_arpc_site_scalar_with_regime(
            sdf,
            materials,
            implicit_contact,
            site,
            px,
            vx,
            cx,
            vn_p,
            lam_p,
            bs,
            bm,
            bp,
            bk,
            eff_m,
            dt,
        )
    };

    if ev_base.active {
        for d in 0..6 {
            let mut e_d = Vec6::ZERO;
            e_d.0[d] = eps_x;
            let (fp, rp) = eval_at(pose_p.integrate_decoupled(e_d, 1.0), vel_p, cs0);
            let (fm, rm) = eval_at(pose_p.integrate_decoupled(-e_d, 1.0), vel_p, cs0);
            bar_x.0[d] += arpc_regime_fd(f0, reg0, fp, rp, eps_x, fm, rm, eps_x);

            let mut vp = vel_p;
            let mut vm = vel_p;
            vp.0[d] += eps_v;
            vm.0[d] -= eps_v;
            let (gvp, rvp) = eval_at(pose_p, vp, cs0);
            let (gvm, rvm) = eval_at(pose_p, vm, cs0);
            bar_v.0[d] += arpc_regime_fd(f0, reg0, gvp, rvp, eps_v, gvm, rvm, eps_v);
        }
    }

    // Small persistent-state step (1e-8) paired with regime-consistent FD avoids jumping across clutch thresholds.
    let eps_c = 1e-8;
    {
        let mut cp = cs0;
        let mut cm = cs0;
        cp.spin += eps_c;
        cm.spin -= eps_c;
        let (fp, rp) = eval_at(pose_p, vel_p, cp);
        let (fm, rm) = eval_at(pose_p, vel_p, cm);
        *bar_spin += arpc_regime_fd(f0, reg0, fp, rp, eps_c, fm, rm, eps_c);
    }
    if ev_base.active {
        for d in 0..3 {
            let mut cp = cs0;
            let mut cm = cs0;
            cp.memory_world.0[d] += eps_c;
            cm.memory_world.0[d] -= eps_c;
            let (fp, rp) = eval_at(pose_p, vel_p, cp);
            let (fm, rm) = eval_at(pose_p, vel_p, cm);
            bar_mem.0[d] += arpc_regime_fd(f0, reg0, fp, rp, eps_c, fm, rm, eps_c);
        }
    }
    if cs0.ratchet_play > 0.0 || bp != 0.0 {
        let mut cp = cs0;
        let mut cm = cs0;
        cp.ratchet_play += eps_c;
        cm.ratchet_play = (cm.ratchet_play - eps_c).max(0.0);
        let hp = cp.ratchet_play - cs0.ratchet_play;
        let hm = cs0.ratchet_play - cm.ratchet_play;
        let (fp, rp) = eval_at(pose_p, vel_p, cp);
        let (fm, rm) = eval_at(pose_p, vel_p, cm);
        *bar_play += arpc_regime_fd(f0, reg0, fp, rp, hp, fm, rm, hm);
    }
    if cs0.soil_sinkage > 0.0 || bk != 0.0 {
        let mut cp = cs0;
        let mut cm = cs0;
        cp.soil_sinkage += eps_c;
        cm.soil_sinkage = (cm.soil_sinkage - eps_c).max(0.0);
        let hp = cp.soil_sinkage - cs0.soil_sinkage;
        let hm = cs0.soil_sinkage - cm.soil_sinkage;
        let (fp, rp) = eval_at(pose_p, vel_p, cp);
        let (fm, rm) = eval_at(pose_p, vel_p, cm);
        *bar_sink += arpc_regime_fd(f0, reg0, fp, rp, hp, fm, rm, hm);
    }
}

struct RomWorldGuard<'a> {
    world: &'a mut RomSerpWormWorld,
    snapshot: Option<RomSerpWormWorld>,
}

impl Drop for RomWorldGuard<'_> {
    fn drop(&mut self) {
        if let Some(snap) = self.snapshot.take() {
            *self.world = snap;
        }
    }
}

/// Compute exact IFT reverse-mode trajectory gradients `(dL/du, dL/dtheta, dL/dx0, dL/dv0)`
/// across a `controls.len()`-step rollout of [`RomSerpWormWorld`].
///
/// Reuses the cached per-segment `12x12` Cholesky factors from the forward pass (`tangent_interval`
/// and full dynamic world state are restored cleanly on return via RAII, including on `Err`).
pub fn compute_rom_trajectory_adjoint<L: TrajectoryLoss>(
    world_in: &mut RomSerpWormWorld,
    controls: &[Vec<f64>],
    dt: f64,
    loss_fn: &L,
    params: &[RomDiffParamSpec],
) -> Result<RomAdjointResult, SolverError> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(SolverError::InvalidDt(dt));
    }

    let snapshot = world_in.clone();
    let guard = RomWorldGuard {
        world: world_in,
        snapshot: Some(snapshot),
    };
    let world = &mut *guard.world;

    let n_steps = controls.len();
    let n_plates = world.n_plates;
    let n_seg = world.n_segments;
    let n_sites = world.graph.contact_sites.len();
    let n_tendons = world.graph.tendons.len();
    let n_t_act = world.actuation.tendon_servo_pos.len();
    let n_j_act = world.actuation.joint_targets.len();

    // Temporarily force exact per-step Cholesky factorization so cached factors match every step
    world.config.tangent_interval = 1;
    world.invalidate_cache();

    // 1. Forward pass recording lightweight tape
    let t_fwd = Instant::now();
    let mut tapes = Vec::with_capacity(n_steps);
    let mut traj_poses = Vec::with_capacity(n_steps + 1);
    let mut traj_vels = Vec::with_capacity(n_steps + 1);
    traj_poses.push(world.poses.clone());
    traj_vels.push(world.vels.clone());

    let mut total_loss = 0.0;
    let mut step_loss_gx = Vec::with_capacity(n_steps + 1);
    let mut step_loss_gv = Vec::with_capacity(n_steps + 1);
    let mut grad_controls = Vec::with_capacity(n_steps);

    for (k, u_k) in controls.iter().enumerate() {
        let (lk, gx_k, gv_k, gu_k) =
            loss_fn.step_loss_and_grad(k, &world.poses, &world.vels, Some(u_k));
        total_loss += lk;
        step_loss_gx.push(gx_k);
        step_loss_gv.push(gv_k);
        grad_controls.push(gu_k);

        let poses_k = world.poses.clone();
        let vels_k = world.vels.clone();
        world.set_all_targets(u_k);
        let act_k = world.actuation.clone();
        let contact_states_k = world.contact_states.clone();

        // Snapshot servo state right after advance_tendon_servos (matches step() phase 1)
        let mut act_after_servo = act_k.clone();
        advance_tendon_servos(&world.graph.tendons, &mut act_after_servo, dt);

        let diag = world.step(dt)?;
        if diag.failed {
            return Err(SolverError::NonFiniteState);
        }

        tapes.push(RomStepTape {
            poses_k,
            vels_k,
            act_k,
            act_after_servo,
            contact_states_k,
            v_next: world.vels.clone(),
            chol_l: world.cached_l.clone(),
            chol_inv_d: world.cached_inv_d.clone(),
            controls_k: u_k.clone(),
            bow_was_active: diag.active_bow_contacts > 0,
        });
        traj_poses.push(world.poses.clone());
        traj_vels.push(world.vels.clone());
    }
    let (l_term, gx_term, gv_term, _) =
        loss_fn.step_loss_and_grad(n_steps, &world.poses, &world.vels, None);
    total_loss += l_term;
    step_loss_gx.push(gx_term);
    step_loss_gv.push(gv_term);
    let forward_ms = t_fwd.elapsed().as_secs_f64() * 1000.0;

    // 2. Reverse-mode IFT backward pass
    let t_bwd = Instant::now();
    let mut bar_x = step_loss_gx[n_steps].clone();
    let mut bar_v = step_loss_gv[n_steps].clone();
    let mut bar_servo_pos = vec![0.0; n_t_act];
    let mut bar_tendon_tension = vec![0.0; n_tendons];
    let mut bar_seg_tensions: Vec<Vec<f64>> = world
        .actuation
        .tendons
        .iter()
        .map(|t| vec![0.0; t.segment_tensions.len()])
        .collect();
    let mut bar_prev_seg_lens: Vec<Vec<f64>> = world
        .actuation
        .tendons
        .iter()
        .map(|t| vec![0.0; t.prev_segment_lengths.len()])
        .collect();
    let mut bar_c_spin = vec![0.0; n_sites];
    let mut bar_c_mem = vec![Vec3::ZERO; n_sites];
    let mut bar_c_play = vec![0.0; n_sites];
    let mut bar_c_sink = vec![0.0; n_sites];

    let mut grad_params = vec![0.0; params.len()];
    let ms = world.mass_scale.max(1e-6);
    let ss = world.strip_stiffness_scale.max(1e-6);
    let body_masses: Vec<(f64, bool)> = (0..n_plates)
        .map(|p| (world.plate_masses[p] * ms, world.graph.bodies[p].is_fixed))
        .collect();
    let nt_packed = world.tendon_actuator_ids.len();
    let nj_packed = world.joint_actuator_ids.len();

    // Map each tendon actuator_id -> list of tendon indices driven by it
    let mut act_to_tendons: Vec<Vec<usize>> = vec![Vec::new(); n_t_act];
    for (ti, tspec) in world.graph.tendons.iter().enumerate() {
        act_to_tendons[tspec.actuator_id].push(ti);
    }

    for k in (0..n_steps).rev() {
        let tape = &tapes[k];

        // A. Pull back decoupled SE(3) pose integration: p_{k+1} = p_k + dt*v, q_{k+1} = exp(dt*w)*q_k
        let mut bar_x_prev = step_loss_gx[k].clone();
        let mut bar_v_tot = bar_v.clone();
        for p in 0..n_plates {
            if world.graph.bodies[p].is_fixed {
                bar_v_tot[p] = Vec6::ZERO;
                bar_x_prev[p] += bar_x[p];
                continue;
            }
            let w_dt = tape.v_next[p].ang() * dt;
            let dq_inv = Quat::exp(w_dt).conj();
            let dexp_t = so3_dexp(w_dt).transpose();
            bar_v_tot[p] += Vec6::from_parts(
                bar_x[p].lin() * dt,
                dexp_t.mul_vec(bar_x[p].ang()) * dt,
            );
            bar_x_prev[p] += Vec6::from_parts(bar_x[p].lin(), dq_inv.rotate(bar_x[p].ang()));
        }

        // B. IFT Adjoint solve S_s * lambda_s = bar_v_tot_s using cached 12x12 Cholesky factors!
        let mut lambda = vec![Vec6::ZERO; n_plates];
        for s in 0..n_seg {
            let p0 = 2 * s;
            let p1 = 2 * s + 1;
            let mut rhs12 = [0.0; 12];
            if !world.graph.bodies[p0].is_fixed {
                rhs12[0..6].copy_from_slice(&bar_v_tot[p0].0);
            }
            if !world.graph.bodies[p1].is_fixed {
                rhs12[6..12].copy_from_slice(&bar_v_tot[p1].0);
            }
            chol12_solve_only(&tape.chol_l[s], &tape.chol_inv_d[s], &mut rhs12);
            if !world.graph.bodies[p0].is_fixed {
                lambda[p0] = Vec6([rhs12[0], rhs12[1], rhs12[2], rhs12[3], rhs12[4], rhs12[5]]);
            }
            if !world.graph.bodies[p1].is_fixed {
                lambda[p1] = Vec6([rhs12[6], rhs12[7], rhs12[8], rhs12[9], rhs12[10], rhs12[11]]);
            }
        }

        // C1. Exact analytical mass / inertia / gravity pullbacks
        let mut bar_v_prev = step_loss_gv[k].clone();
        let ray_diag = 1.0 + world.rayleigh_alpha * dt;
        for p in 0..n_plates {
            if world.graph.bodies[p].is_fixed {
                continue;
            }
            let mp = world.plate_masses[p] * ms;
            let ip_w = if world.config.world_fixed_inertia {
                world.plate_inertias[p] * ms
            } else {
                let r = tape.poses_k[p].rot.to_mat3();
                r.mul_mat(world.plate_inertias[p] * ms).mul_mat(r.transpose())
            };
            bar_v_prev[p] += Vec6::from_parts(mp * lambda[p].lin(), ip_w.mul_vec(lambda[p].ang()));

            // Rotating inertia + gyroscopic pose/vel pullback when !world_fixed_inertia
            if !world.config.world_fixed_inertia {
                let eps = 1e-6;
                let eval_rot_inertial = |pose_p: Se3, vel_p: Vec6| -> f64 {
                    let r = pose_p.rot.to_mat3();
                    let iw = r.mul_mat(world.plate_inertias[p] * ms).mul_mat(r.transpose());
                    let gyro = vel_p.ang().cross(iw.mul_vec(vel_p.ang()));
                    let rhs_a = iw.mul_vec(vel_p.ang()) - dt * gyro;
                    let lhs_a = iw.mul_vec(tape.v_next[p].ang()) * ray_diag;
                    lambda[p].ang().dot(rhs_a - lhs_a)
                };
                for d in 3..6 {
                    let mut e_d = Vec6::ZERO;
                    e_d.0[d] = eps;
                    let pp = eval_rot_inertial(
                        tape.poses_k[p].integrate_decoupled(e_d, 1.0),
                        tape.vels_k[p],
                    );
                    let pm = eval_rot_inertial(
                        tape.poses_k[p].integrate_decoupled(-e_d, 1.0),
                        tape.vels_k[p],
                    );
                    bar_x_prev[p].0[d] += (pp - pm) / (2.0 * eps);

                    let mut vp = tape.vels_k[p];
                    let mut vm = tape.vels_k[p];
                    vp.0[d] += eps;
                    vm.0[d] -= eps;
                    let vp_s = eval_rot_inertial(tape.poses_k[p], vp);
                    let vm_s = eval_rot_inertial(tape.poses_k[p], vm);
                    // Subtract linear term already added above (`ip_w * lambda`) -> only gyro part!
                    let linear_d = ip_w.mul_vec(lambda[p].ang()).0[d - 3];
                    bar_v_prev[p].0[d] += (vp_s - vm_s) / (2.0 * eps) - linear_d;
                }
            }
        }

        // C2. Per-segment 8-strip ROM + 3-point bow contact local VJPs
        let eps_x = 1e-6;
        let eps_v = 1e-6;
        for s in 0..n_seg {
            let p0 = 2 * s;
            let p1 = 2 * s + 1;
            let pose0 = tape.poses_k[p0];
            let pose1 = tape.poses_k[p1];
            let v0 = tape.vels_k[p0];
            let v1 = tape.vels_k[p1];
            let vn0 = tape.v_next[p0];
            let vn1 = tape.v_next[p1];
            let l0 = lambda[p0];
            let l1 = lambda[p1];
            let bow_on = tape.bow_was_active;

            for d in 0..6 {
                let mut e_d = Vec6::ZERO;
                e_d.0[d] = eps_x;
                let fp0 = eval_segment_strip_and_bow_scalar(
                    world,
                    pose0.integrate_decoupled(e_d, 1.0),
                    pose1,
                    v0,
                    v1,
                    vn0,
                    vn1,
                    l0,
                    l1,
                    ss,
                    dt,
                    bow_on,
                );
                let fm0 = eval_segment_strip_and_bow_scalar(
                    world,
                    pose0.integrate_decoupled(-e_d, 1.0),
                    pose1,
                    v0,
                    v1,
                    vn0,
                    vn1,
                    l0,
                    l1,
                    ss,
                    dt,
                    bow_on,
                );
                bar_x_prev[p0].0[d] += (fp0 - fm0) / (2.0 * eps_x);

                let fp1 = eval_segment_strip_and_bow_scalar(
                    world,
                    pose0,
                    pose1.integrate_decoupled(e_d, 1.0),
                    v0,
                    v1,
                    vn0,
                    vn1,
                    l0,
                    l1,
                    ss,
                    dt,
                    bow_on,
                );
                let fm1 = eval_segment_strip_and_bow_scalar(
                    world,
                    pose0,
                    pose1.integrate_decoupled(-e_d, 1.0),
                    v0,
                    v1,
                    vn0,
                    vn1,
                    l0,
                    l1,
                    ss,
                    dt,
                    bow_on,
                );
                bar_x_prev[p1].0[d] += (fp1 - fm1) / (2.0 * eps_x);

                if bow_on {
                    let mut v0p = v0;
                    let mut v0m = v0;
                    v0p.0[d] += eps_v;
                    v0m.0[d] -= eps_v;
                    let gv0 = (eval_segment_strip_and_bow_scalar(
                        world, pose0, pose1, v0p, v1, vn0, vn1, l0, l1, ss, dt, true,
                    ) - eval_segment_strip_and_bow_scalar(
                        world, pose0, pose1, v0m, v1, vn0, vn1, l0, l1, ss, dt, true,
                    )) / (2.0 * eps_v);
                    bar_v_prev[p0].0[d] += gv0;

                    let mut v1p = v1;
                    let mut v1m = v1;
                    v1p.0[d] += eps_v;
                    v1m.0[d] -= eps_v;
                    let gv1 = (eval_segment_strip_and_bow_scalar(
                        world, pose0, pose1, v0, v1p, vn0, vn1, l0, l1, ss, dt, true,
                    ) - eval_segment_strip_and_bow_scalar(
                        world, pose0, pose1, v0, v1m, vn0, vn1, l0, l1, ss, dt, true,
                    )) / (2.0 * eps_v);
                    bar_v_prev[p1].0[d] += gv1;
                }
            }
        }

        // C3. Optional plate shell SDF contact VJP
        if world.config.plate_shell_contact {
            for p in 0..n_plates {
                let rad = world.graph.bodies[p].collision_radius;
                if rad <= 0.0 {
                    continue;
                }
                let q0 = world.sdf.query(tape.poses_k[p].pos);
                if q0.phi < rad + 1e-4 {
                    let eval_shell = |pos_p: Vec3, vel_lin: Vec3| -> f64 {
                        let ev = eval_sdf_surface_contact(
                            pos_p,
                            vel_lin,
                            rad,
                            world.sdf.as_ref(),
                            &world.sdf.materials,
                            dt,
                            world.config.implicit_contact,
                            1.0,
                        );
                        if !ev.active {
                            return 0.0;
                        }
                        let mut v = dt * lambda[p].lin().dot(ev.force_world);
                        if world.config.implicit_contact {
                            v -= lambda[p].lin().dot(ev.k_tan_3x3.mul_vec(tape.v_next[p].lin()));
                        }
                        v
                    };
                    for d in 0..3 {
                        let mut dp = Vec3::ZERO;
                        dp.0[d] = eps_x;
                        bar_x_prev[p].0[d] += (eval_shell(
                            tape.poses_k[p].pos + dp,
                            tape.vels_k[p].lin(),
                        ) - eval_shell(
                            tape.poses_k[p].pos - dp,
                            tape.vels_k[p].lin(),
                        )) / (2.0 * eps_x);
                        bar_v_prev[p].0[d] += (eval_shell(
                            tape.poses_k[p].pos,
                            tape.vels_k[p].lin() + dp,
                        ) - eval_shell(
                            tape.poses_k[p].pos,
                            tape.vels_k[p].lin() - dp,
                        )) / (2.0 * eps_v);
                    }
                }
            }
        }

        // C4. Per-wheel ARPC contact site local VJPs
        let mut bar_c_spin_prev = vec![0.0; n_sites];
        let mut bar_c_mem_prev = vec![Vec3::ZERO; n_sites];
        let mut bar_c_play_prev = vec![0.0; n_sites];
        let mut bar_c_sink_prev = vec![0.0; n_sites];

        for (si, site) in world.graph.contact_sites.iter().enumerate() {
            let ContactAttachment::RigidBody { body_id } = site.attachment else {
                continue;
            };
            if body_id >= n_plates {
                continue;
            }
            let p = body_id;
            let eff_m = world.plate_masses[p] * ms;
            accumulate_rigid_body_arpc_vjp(
                world.sdf.as_ref(),
                &world.sdf.materials,
                world.config.implicit_contact,
                site,
                tape.poses_k[p],
                tape.vels_k[p],
                tape.contact_states_k[si],
                tape.v_next[p],
                lambda[p],
                bar_c_spin[si],
                bar_c_mem[si],
                bar_c_play[si],
                bar_c_sink[si],
                eff_m,
                dt,
                eps_x,
                eps_v,
                &mut bar_x_prev[p],
                &mut bar_v_prev[p],
                &mut bar_c_spin_prev[si],
                &mut bar_c_mem_prev[si],
                &mut bar_c_play_prev[si],
                &mut bar_c_sink_prev[si],
            );
        }

        // C5. Tendons & Joints local VJPs (zero inner ActuationState clones!)
        let mut bar_servo_pos_mid = bar_servo_pos.clone();
        let mut bar_servo_vel_mid = vec![0.0; n_t_act];
        let mut bar_joint_tgt = vec![0.0; n_j_act];
        let mut bar_tendon_tension_prev = vec![0.0; n_tendons];
        let mut bar_seg_tensions_prev: Vec<Vec<f64>> = bar_seg_tensions
            .iter()
            .map(|v| vec![0.0; v.len()])
            .collect();
        let mut bar_prev_seg_lens_prev: Vec<Vec<f64>> = bar_prev_seg_lens
            .iter()
            .map(|v| vec![0.0; v.len()])
            .collect();

        let mut poses_tmp = tape.poses_k.clone();
        let mut vels_tmp = tape.vels_k.clone();
        let mut single_act = ActuationState {
            tendon_servo_pos: tape.act_after_servo.tendon_servo_pos.clone(),
            tendon_servo_target: tape.act_after_servo.tendon_servo_target.clone(),
            tendon_servo_vel: tape.act_after_servo.tendon_servo_vel.clone(),
            tendons: Vec::with_capacity(1),
            joint_targets: tape.act_after_servo.joint_targets.clone(),
            last_joint_torque: vec![0.0; n_j_act],
            last_joint_torque_cap: vec![0.0; n_j_act],
        };

        // Tendons
        for (ti, tspec) in world.graph.tendons.iter().enumerate() {
            let aid = tspec.actuator_id;
            let t_state_0 = &tape.act_after_servo.tendons[ti];
            let mut uniq_bodies: Vec<usize> = tspec.waypoints.iter().map(|w| w.body_id).collect();
            uniq_bodies.sort_unstable();
            uniq_bodies.dedup();

            // Base check: skip completely slack tendons with zero incoming cotangent
            single_act.tendons.clear();
            single_act.tendons.push(t_state_0.clone());
            let base_ev = evaluate_actuation_with_masses(
                n_plates,
                std::slice::from_ref(tspec),
                &[],
                &world.rest_poses,
                &poses_tmp,
                &vels_tmp,
                &mut single_act,
                0.0,
                0.0,
                false,
                true,
                true,
                Some(&body_masses),
                dt,
            );
            let ten_active = single_act.tendons[0].tension > 0.0
                || bar_tendon_tension[ti] != 0.0
                || (tspec.stick_slip_enabled
                    && (bar_seg_tensions[ti].iter().any(|&v| v != 0.0)
                        || bar_prev_seg_lens[ti].iter().any(|&v| v != 0.0)));
            let _ = base_ev;
            if !ten_active {
                continue;
            }

            let eval_tendon_scalar = |sa: &mut ActuationState,
                                      poses_cur: &[Se3],
                                      vels_cur: &[Vec6],
                                      t_in: &crate::actuation::TendonRuntimeState|
             -> f64 {
                sa.tendons[0].tension = t_in.tension;
                sa.tendons[0].segment_tensions.clone_from(&t_in.segment_tensions);
                sa.tendons[0]
                    .prev_segment_lengths
                    .clone_from(&t_in.prev_segment_lengths);
                let ev = evaluate_actuation_with_masses(
                    n_plates,
                    std::slice::from_ref(tspec),
                    &[],
                    &world.rest_poses,
                    poses_cur,
                    vels_cur,
                    sa,
                    0.0,
                    0.0,
                    false,
                    true,
                    true,
                    Some(&body_masses),
                    dt,
                );
                let mut s = bar_tendon_tension[ti] * sa.tendons[0].tension;
                if tspec.stick_slip_enabled {
                    for (&b, &v) in bar_seg_tensions[ti]
                        .iter()
                        .zip(sa.tendons[0].segment_tensions.iter())
                    {
                        s += b * v;
                    }
                    for (&b, &v) in bar_prev_seg_lens[ti]
                        .iter()
                        .zip(sa.tendons[0].prev_segment_lengths.iter())
                    {
                        s += b * v;
                    }
                }
                for &bi in &uniq_bodies {
                    s += dt * lambda[bi].dot(ev.body_wrenches[bi]);
                }
                s
            };

            for &bi in &uniq_bodies {
                let p_orig = poses_tmp[bi];
                let v_orig = vels_tmp[bi];
                for d in 0..6 {
                    let mut e_d = Vec6::ZERO;
                    e_d.0[d] = eps_x;
                    poses_tmp[bi] = p_orig.integrate_decoupled(e_d, 1.0);
                    let fp = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
                    poses_tmp[bi] = p_orig.integrate_decoupled(-e_d, 1.0);
                    let fm = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
                    poses_tmp[bi] = p_orig;
                    bar_x_prev[bi].0[d] += (fp - fm) / (2.0 * eps_x);

                    vels_tmp[bi].0[d] = v_orig.0[d] + eps_v;
                    let gvp = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
                    vels_tmp[bi].0[d] = v_orig.0[d] - eps_v;
                    let gvm = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
                    vels_tmp[bi] = v_orig;
                    bar_v_prev[bi].0[d] += (gvp - gvm) / (2.0 * eps_v);
                }
            }

            let eps_s = 1e-6;
            let sp0 = single_act.tendon_servo_pos[aid];
            single_act.tendon_servo_pos[aid] = sp0 + eps_s;
            let fp = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
            single_act.tendon_servo_pos[aid] = sp0 - eps_s;
            let fm = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
            single_act.tendon_servo_pos[aid] = sp0;
            bar_servo_pos_mid[aid] += (fp - fm) / (2.0 * eps_s);

            let sv0 = single_act.tendon_servo_vel[aid];
            single_act.tendon_servo_vel[aid] = sv0 + eps_s;
            let fp = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
            single_act.tendon_servo_vel[aid] = sv0 - eps_s;
            let fm = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
            single_act.tendon_servo_vel[aid] = sv0;
            bar_servo_vel_mid[aid] += (fp - fm) / (2.0 * eps_s);

            if tspec.stick_slip_enabled {
                let mut t_mod = t_state_0.clone();
                let n_ts = t_mod.segment_tensions.len();
                for s_i in 0..n_ts {
                    let st0 = t_mod.segment_tensions[s_i];
                    t_mod.segment_tensions[s_i] = st0 + eps_s;
                    let fp = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, &t_mod);
                    t_mod.segment_tensions[s_i] = st0 - eps_s;
                    let fm = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, &t_mod);
                    t_mod.segment_tensions[s_i] = st0;
                    bar_seg_tensions_prev[ti][s_i] += (fp - fm) / (2.0 * eps_s);

                    let pl0 = t_mod.prev_segment_lengths[s_i];
                    t_mod.prev_segment_lengths[s_i] = pl0 + eps_s;
                    let fp = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, &t_mod);
                    t_mod.prev_segment_lengths[s_i] = pl0 - eps_s;
                    let fm = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, &t_mod);
                    t_mod.prev_segment_lengths[s_i] = pl0;
                    bar_prev_seg_lens_prev[ti][s_i] += (fp - fm) / (2.0 * eps_s);
                }
            }
        }

        // Joints (stop-gaps + inter-segment yaw revolutes, zero clones!)
        for jspec in &world.graph.joints {
            let ba = jspec.body_a;
            let bb = jspec.body_b;
            let eval_joint_scalar =
                |sa: &mut ActuationState, poses_cur: &[Se3], vels_cur: &[Vec6]| -> f64 {
                    let ev = evaluate_actuation_with_masses(
                        n_plates,
                        &[],
                        std::slice::from_ref(jspec),
                        &world.rest_poses,
                        poses_cur,
                        vels_cur,
                        sa,
                        0.0,
                        0.0,
                        false,
                        false,
                        true,
                        Some(&body_masses),
                        dt,
                    );
                    dt * (lambda[ba].dot(ev.body_wrenches[ba])
                        + lambda[bb].dot(ev.body_wrenches[bb]))
                };
            // Skip inactive stop-gap joints cleanly
            if matches!(jspec.joint_type, fg_ir::JointType::AxialStopGap { .. })
                && eval_joint_scalar(&mut single_act, &poses_tmp, &vels_tmp).abs() == 0.0
            {
                continue;
            }

            for bi in [ba, bb] {
                let p_orig = poses_tmp[bi];
                let v_orig = vels_tmp[bi];
                for d in 0..6 {
                    let mut e_d = Vec6::ZERO;
                    e_d.0[d] = eps_x;
                    poses_tmp[bi] = p_orig.integrate_decoupled(e_d, 1.0);
                    let fp = eval_joint_scalar(&mut single_act, &poses_tmp, &vels_tmp);
                    poses_tmp[bi] = p_orig.integrate_decoupled(-e_d, 1.0);
                    let fm = eval_joint_scalar(&mut single_act, &poses_tmp, &vels_tmp);
                    poses_tmp[bi] = p_orig;
                    bar_x_prev[bi].0[d] += (fp - fm) / (2.0 * eps_x);

                    vels_tmp[bi].0[d] = v_orig.0[d] + eps_v;
                    let gvp = eval_joint_scalar(&mut single_act, &poses_tmp, &vels_tmp);
                    vels_tmp[bi].0[d] = v_orig.0[d] - eps_v;
                    let gvm = eval_joint_scalar(&mut single_act, &poses_tmp, &vels_tmp);
                    vels_tmp[bi] = v_orig;
                    bar_v_prev[bi].0[d] += (gvp - gvm) / (2.0 * eps_v);
                }
            }
            if let Some(aid) = jspec.actuator_id {
                let eps_j = 1e-6;
                let jt0 = single_act.joint_targets[aid];
                single_act.joint_targets[aid] = jt0 + eps_j;
                let fp = eval_joint_scalar(&mut single_act, &poses_tmp, &vels_tmp);
                single_act.joint_targets[aid] = jt0 - eps_j;
                let fm = eval_joint_scalar(&mut single_act, &poses_tmp, &vels_tmp);
                single_act.joint_targets[aid] = jt0;
                bar_joint_tgt[aid] += (fp - fm) / (2.0 * eps_j);
            }
        }

        // C6. Pull back advance_tendon_servos (act_k -> act_after_servo), zero allocations!
        let mut bar_servo_pos_prev = vec![0.0; n_t_act];
        let mut bar_tendon_tgt = vec![0.0; n_t_act];
        let eps_sv = 1e-6;
        for aid in 0..n_t_act {
            if (bar_servo_pos_mid[aid] == 0.0 && bar_servo_vel_mid[aid] == 0.0)
                || act_to_tendons[aid].is_empty()
            {
                continue;
            }
            let mut speed_lim = 0.0;
            let mut torque_lim = 0.0;
            let mut deadband = 0.0;
            let mut limits = [f64::NEG_INFINITY, f64::INFINITY];
            for &ti in &act_to_tendons[aid] {
                let spec = &world.graph.tendons[ti];
                speed_lim = spec.servo_speed_limit;
                torque_lim = spec.servo_torque_limit;
                deadband = spec.servo_deadband.max(0.0);
                if spec.angle_limits[0] < spec.angle_limits[1] {
                    limits = spec.angle_limits;
                }
            }
            let s_max = speed_lim * dt;

            let eval_single_servo = |sp: f64, tg: f64, load_override: Option<(usize, f64)>| -> f64 {
                let mut load = 0.0;
                for &ti in &act_to_tendons[aid] {
                    let tspec = &world.graph.tendons[ti];
                    let lever = tendon_lever_arm(tspec.drive_mode, sp);
                    let cap_mt = tspec.capstan_mu_theta.clamp(0.0, 0.6);
                    let ten = match load_override {
                        Some((oti, v)) if oti == ti => v,
                        _ => tape.act_k.tendons[ti].tension,
                    };
                    load += ten * lever * cap_mt.exp();
                }
                let raw_err = tg - sp;
                let eff_err = raw_err.signum() * (raw_err.abs() - deadband).max(0.0);
                let mut inc = eff_err.clamp(-s_max, s_max);
                if inc > 0.0 && torque_lim > 0.0 {
                    inc *= (1.0 - load / torque_lim).clamp(0.0, 1.0);
                }
                let next_pos = (sp + inc).clamp(limits[0], limits[1]);
                let next_vel = (next_pos - sp) / dt;
                bar_servo_pos_mid[aid] * next_pos + bar_servo_vel_mid[aid] * next_vel
            };

            let sp0 = tape.act_k.tendon_servo_pos[aid];
            let tg0 = tape.act_k.tendon_servo_target[aid];
            bar_servo_pos_prev[aid] +=
                (eval_single_servo(sp0 + eps_sv, tg0, None)
                    - eval_single_servo(sp0 - eps_sv, tg0, None))
                    / (2.0 * eps_sv);
            bar_tendon_tgt[aid] +=
                (eval_single_servo(sp0, tg0 + eps_sv, None)
                    - eval_single_servo(sp0, tg0 - eps_sv, None))
                    / (2.0 * eps_sv);
            for &ti in &act_to_tendons[aid] {
                let ten0 = tape.act_k.tendons[ti].tension;
                bar_tendon_tension_prev[ti] += (eval_single_servo(sp0, tg0, Some((ti, ten0 + eps_sv)))
                    - eval_single_servo(sp0, tg0, Some((ti, ten0 - eps_sv))))
                    / (2.0 * eps_sv);
            }
        }

        // Pack control gradients into controls_k layout ([tendon_targets..., joint_targets...])
        let n_u = tape.controls_k.len();
        if grad_controls[k].len() < n_u {
            grad_controls[k].resize(n_u, 0.0);
        }
        let split = nt_packed.min(n_u);
        for (slot, &aid) in world.tendon_actuator_ids[..split].iter().enumerate() {
            grad_controls[k][slot] += bar_tendon_tgt[aid];
        }
        if n_u > nt_packed {
            let j_cnt = nj_packed.min(n_u - nt_packed);
            for (slot, &aid) in world.joint_actuator_ids[..j_cnt].iter().enumerate() {
                grad_controls[k][nt_packed + slot] += bar_joint_tgt[aid];
            }
        }

        // C7. Physical parameter VJPs at step k
        for (pi, spec) in params.iter().enumerate() {
            let g_raw = match spec.kind {
                RomDiffParamKind::StripStiffnessScale => {
                    // Exact analytical derivative w.r.t. strip_stiffness_scale (linear in ss!)
                    let mut acc = 0.0;
                    for s in 0..n_seg {
                        let p0 = 2 * s;
                        let p1 = 2 * s + 1;
                        acc += eval_segment_strip_and_bow_scalar(
                            world,
                            tape.poses_k[p0],
                            tape.poses_k[p1],
                            tape.vels_k[p0],
                            tape.vels_k[p1],
                            tape.v_next[p0],
                            tape.v_next[p1],
                            lambda[p0],
                            lambda[p1],
                            1.0,
                            dt,
                            false,
                        );
                    }
                    acc
                }
                RomDiffParamKind::MassScale => {
                    // Exact analytical derivative w.r.t. mass_scale on rigid plate dynamics
                    let mut acc = 0.0;
                    let g = world.graph.gravity;
                    for p in 0..n_plates {
                        if world.graph.bodies[p].is_fixed {
                            continue;
                        }
                        let m_base = world.plate_masses[p];
                        let i_base = if world.config.world_fixed_inertia {
                            world.plate_inertias[p]
                        } else {
                            let r = tape.poses_k[p].rot.to_mat3();
                            r.mul_mat(world.plate_inertias[p]).mul_mat(r.transpose())
                        };
                        let gyro_base = if world.config.world_fixed_inertia {
                            Vec3::ZERO
                        } else {
                            tape.vels_k[p].ang().cross(i_base.mul_vec(tape.vels_k[p].ang()))
                        };
                        let d_lin =
                            m_base * (tape.vels_k[p].lin() + dt * g - ray_diag * tape.v_next[p].lin());
                        let d_ang = i_base.mul_vec(tape.vels_k[p].ang() - ray_diag * tape.v_next[p].ang())
                            - dt * gyro_base;
                        acc += lambda[p].lin().dot(d_lin) + lambda[p].ang().dot(d_ang);
                    }
                    // Include SolRefImp positive-mode mass sensitivity on contact sites & actuation
                    let eps_ms = 1e-5 * ms.max(1e-3);
                    let ms_p = ms + eps_ms;
                    let ms_m = (ms - eps_ms).max(1e-6);
                    let denom_ms = (ms_p - ms_m).max(1e-12);
                    for (si, site) in world.graph.contact_sites.iter().enumerate() {
                        if site.solref_imp.is_none() {
                            continue;
                        }
                        let ContactAttachment::RigidBody { body_id } = site.attachment else {
                            continue;
                        };
                        if body_id >= n_plates {
                            continue;
                        }
                        let cs0 = tape.contact_states_k[si];
                        let bs = bar_c_spin[si];
                        let bm = bar_c_mem[si];
                        let bp = bar_c_play[si];
                        let bk = bar_c_sink[si];
                        let fp = eval_arpc_site_scalar(
                            world.sdf.as_ref(),
                            &world.sdf.materials,
                            world.config.implicit_contact,
                            site,
                            tape.poses_k[body_id],
                            tape.vels_k[body_id],
                            cs0,
                            tape.v_next[body_id],
                            lambda[body_id],
                            bs,
                            bm,
                            bp,
                            bk,
                            world.plate_masses[body_id] * ms_p,
                            dt,
                        );
                        let fm = eval_arpc_site_scalar(
                            world.sdf.as_ref(),
                            &world.sdf.materials,
                            world.config.implicit_contact,
                            site,
                            tape.poses_k[body_id],
                            tape.vels_k[body_id],
                            cs0,
                            tape.v_next[body_id],
                            lambda[body_id],
                            bs,
                            bm,
                            bp,
                            bk,
                            world.plate_masses[body_id] * ms_m,
                            dt,
                        );
                        acc += (fp - fm) / denom_ms;
                    }
                    if world.graph.tendons.iter().any(|t| t.solref_imp.is_some())
                        || world.graph.joints.iter().any(|j| j.solref_imp.is_some())
                    {
                        let eval_act_ms = |m_sc: f64| -> f64 {
                            let bms: Vec<(f64, bool)> = (0..n_plates)
                                .map(|p| (world.plate_masses[p] * m_sc, world.graph.bodies[p].is_fixed))
                                .collect();
                            let mut sa = tape.act_after_servo.clone();
                            let ev = evaluate_actuation_with_masses(
                                n_plates,
                                &world.graph.tendons,
                                &world.graph.joints,
                                &world.rest_poses,
                                &tape.poses_k,
                                &tape.vels_k,
                                &mut sa,
                                0.0,
                                0.0,
                                false,
                                true,
                                true,
                                Some(&bms),
                                dt,
                            );
                            let mut s = 0.0;
                            for (ti, tspec) in world.graph.tendons.iter().enumerate() {
                                s += bar_tendon_tension[ti] * sa.tendons[ti].tension;
                                if tspec.stick_slip_enabled {
                                    for (&b, &v) in bar_seg_tensions[ti]
                                        .iter()
                                        .zip(sa.tendons[ti].segment_tensions.iter())
                                    {
                                        s += b * v;
                                    }
                                    for (&b, &v) in bar_prev_seg_lens[ti]
                                        .iter()
                                        .zip(sa.tendons[ti].prev_segment_lengths.iter())
                                    {
                                        s += b * v;
                                    }
                                }
                            }
                            for p in 0..n_plates {
                                s += dt * lambda[p].dot(ev.body_wrenches[p]);
                            }
                            s
                        };
                        acc += (eval_act_ms(ms_p) - eval_act_ms(ms_m)) / denom_ms;
                    }
                    acc
                }
                RomDiffParamKind::WheelMu
                | RomDiffParamKind::WheelRolling
                | RomDiffParamKind::WheelClutchDragNm => {
                    let mut acc = 0.0;
                    for (si, site) in world.graph.contact_sites.iter().enumerate() {
                        let ContactAttachment::RigidBody { body_id } = site.attachment else {
                            continue;
                        };
                        if body_id >= n_plates {
                            continue;
                        }
                        let ContactMode::RatchetWheel {
                            mu_fwd,
                            rolling_resistance,
                            clutch_drag_nm,
                            ..
                        } = site.mode
                        else {
                            continue;
                        };
                        let cur_site = match spec.kind {
                            RomDiffParamKind::WheelMu => mu_fwd,
                            RomDiffParamKind::WheelRolling => rolling_resistance,
                            RomDiffParamKind::WheelClutchDragNm => clutch_drag_nm,
                            _ => 0.0,
                        };
                        let eps_p = match spec.kind {
                            RomDiffParamKind::WheelClutchDragNm => 1e-6_f64.max(1e-4 * cur_site.abs()),
                            _ => 1e-6_f64.max(1e-5 * cur_site.abs()),
                        };
                        let mut site_p = site.clone();
                        let mut site_m = site.clone();
                        let p_plus = cur_site + eps_p;
                        let p_minus = (cur_site - eps_p).max(0.0);
                        let hp = p_plus - cur_site;
                        let hm = cur_site - p_minus;
                        let patch = |s_mut: &mut ContactSiteSpec, val: f64| {
                            if let ContactMode::RatchetWheel {
                                ref mut mu_fwd,
                                ref mut rolling_resistance,
                                ref mut clutch_drag_nm,
                                ..
                            } = s_mut.mode
                            {
                                match spec.kind {
                                    RomDiffParamKind::WheelMu => *mu_fwd = val,
                                    RomDiffParamKind::WheelRolling => *rolling_resistance = val,
                                    RomDiffParamKind::WheelClutchDragNm => *clutch_drag_nm = val,
                                    _ => {}
                                }
                            }
                        };
                        patch(&mut site_p, p_plus);
                        patch(&mut site_m, p_minus);
                        let eff_m = world.plate_masses[body_id] * ms;
                        let (f0, r0) = eval_arpc_site_scalar_with_regime(
                            world.sdf.as_ref(),
                            &world.sdf.materials,
                            world.config.implicit_contact,
                            site,
                            tape.poses_k[body_id],
                            tape.vels_k[body_id],
                            tape.contact_states_k[si],
                            tape.v_next[body_id],
                            lambda[body_id],
                            bar_c_spin[si],
                            bar_c_mem[si],
                            bar_c_play[si],
                            bar_c_sink[si],
                            eff_m,
                            dt,
                        );
                        let (fp, rp) = eval_arpc_site_scalar_with_regime(
                            world.sdf.as_ref(),
                            &world.sdf.materials,
                            world.config.implicit_contact,
                            &site_p,
                            tape.poses_k[body_id],
                            tape.vels_k[body_id],
                            tape.contact_states_k[si],
                            tape.v_next[body_id],
                            lambda[body_id],
                            bar_c_spin[si],
                            bar_c_mem[si],
                            bar_c_play[si],
                            bar_c_sink[si],
                            eff_m,
                            dt,
                        );
                        let (fm, rm) = eval_arpc_site_scalar_with_regime(
                            world.sdf.as_ref(),
                            &world.sdf.materials,
                            world.config.implicit_contact,
                            &site_m,
                            tape.poses_k[body_id],
                            tape.vels_k[body_id],
                            tape.contact_states_k[si],
                            tape.v_next[body_id],
                            lambda[body_id],
                            bar_c_spin[si],
                            bar_c_mem[si],
                            bar_c_play[si],
                            bar_c_sink[si],
                            eff_m,
                            dt,
                        );
                        acc += arpc_regime_fd(f0, r0, fp, rp, hp, fm, rm, hm);
                    }
                    acc
                }
                RomDiffParamKind::TendonStiffness => {
                    let mut acc = 0.0;
                    for (ti, tspec) in world.graph.tendons.iter().enumerate() {
                        let k_cur = tspec.stiffness;
                        let eps_p = 1e-4 * k_cur.abs().max(1.0);
                        let mut uniq: Vec<usize> =
                            tspec.waypoints.iter().map(|w| w.body_id).collect();
                        uniq.sort_unstable();
                        uniq.dedup();
                        let eval_t = |k_val: f64| -> f64 {
                            let mut ts_mod = tspec.clone();
                            ts_mod.stiffness = k_val;
                            let mut single_act = ActuationState {
                                tendon_servo_pos: tape.act_after_servo.tendon_servo_pos.clone(),
                                tendon_servo_target: tape.act_after_servo.tendon_servo_target.clone(),
                                tendon_servo_vel: tape.act_after_servo.tendon_servo_vel.clone(),
                                tendons: vec![tape.act_after_servo.tendons[ti].clone()],
                                joint_targets: Vec::new(),
                                last_joint_torque: Vec::new(),
                                last_joint_torque_cap: Vec::new(),
                            };
                            let ev = evaluate_actuation_with_masses(
                                n_plates,
                                std::slice::from_ref(&ts_mod),
                                &[],
                                &world.rest_poses,
                                &tape.poses_k,
                                &tape.vels_k,
                                &mut single_act,
                                0.0,
                                0.0,
                                false,
                                true,
                                true,
                                Some(&body_masses),
                                dt,
                            );
                            let mut s = bar_tendon_tension[ti] * single_act.tendons[0].tension;
                            if ts_mod.stick_slip_enabled {
                                for (&b, &v) in bar_seg_tensions[ti]
                                    .iter()
                                    .zip(single_act.tendons[0].segment_tensions.iter())
                                {
                                    s += b * v;
                                }
                                for (&b, &v) in bar_prev_seg_lens[ti]
                                    .iter()
                                    .zip(single_act.tendons[0].prev_segment_lengths.iter())
                                {
                                    s += b * v;
                                }
                            }
                            for &bi in &uniq {
                                s += dt * lambda[bi].dot(ev.body_wrenches[bi]);
                            }
                            s
                        };
                        let k_p = k_cur + eps_p;
                        let k_m = (k_cur - eps_p).max(0.0);
                        acc += (eval_t(k_p) - eval_t(k_m)) / (k_p - k_m).max(1e-12);
                    }
                    acc
                }
            };
            grad_params[pi] += g_raw * spec.scale;
        }

        // Advance cotangents backward to step k
        bar_x = bar_x_prev;
        bar_v = bar_v_prev;
        bar_servo_pos = bar_servo_pos_prev;
        bar_tendon_tension = bar_tendon_tension_prev;
        bar_seg_tensions = bar_seg_tensions_prev;
        bar_prev_seg_lens = bar_prev_seg_lens_prev;
        bar_c_spin = bar_c_spin_prev;
        bar_c_mem = bar_c_mem_prev;
        bar_c_play = bar_c_play_prev;
        bar_c_sink = bar_c_sink_prev;
    }

    let backward_ms = t_bwd.elapsed().as_secs_f64() * 1000.0;
    drop(guard);

    Ok(RomAdjointResult {
        loss: total_loss,
        grad_controls,
        grad_params,
        grad_init_poses: bar_x,
        grad_init_vels: bar_v,
        trajectory_poses: traj_poses,
        forward_ms,
        backward_ms,
    })
}

/// Millisecond Online System Identification (`RomOnlineSysId`) using IFT reverse-mode ROM adjoint
/// gradients with bounded normalized Adam optimization and backtracking overshoot protection.
///
/// Given a short observed trajectory (`loss_fn`, e.g. `PoseTrackingLoss` over 20–60 ms of plate
/// poses from Vicon/IMU/kinematics) and the applied `controls`, recovers unknown physical/tribology
/// parameters (`params`, e.g. `WheelMu`, `WheelRolling`, `WheelClutchDragNm`, `StripStiffnessScale`)
/// directly on `world` starting from `world`'s initial state before the call.
pub fn rom_online_sysid<L: TrajectoryLoss>(
    world: &mut RomSerpWormWorld,
    controls: &[Vec<f64>],
    dt: f64,
    loss_fn: &L,
    params: &[RomDiffParamSpec],
    cfg: &RomSysIdConfig,
) -> Result<RomSysIdResult, SolverError> {
    let t0 = Instant::now();
    let n_p = params.len();
    let init_world = world.clone();
    let init_vals: Vec<f64> = params.iter().map(|p| get_rom_diff_param(world, p.kind)).collect();
    let mut vals: Vec<f64> = init_vals
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let (lo, hi) = (
                params[i].min_val.min(params[i].max_val),
                params[i].min_val.max(params[i].max_val),
            );
            v.clamp(lo, hi)
        })
        .collect();

    // Normalize optimization in relative space u_i = val_i / ref_i so disparate parameter scales
    // (e.g. clutch_drag ~ 1.8e-3 vs tendon_stiffness ~ 8000) converge simultaneously!
    let refs: Vec<f64> = init_vals
        .iter()
        .zip(params.iter())
        .map(|(&v, sp)| v.abs().max(0.5 * (sp.min_val.abs() + sp.max_val.abs()).min(1.0)).max(1e-4))
        .collect();
    let mut scaled_params = params.to_vec();
    for i in 0..n_p {
        scaled_params[i].scale = refs[i];
    }

    let mut m_adam = vec![0.0; n_p];
    let mut v_adam = vec![0.0; n_p];
    let beta1 = 0.85_f64;
    let beta2 = 0.99_f64;
    let eps_adam = 1e-8;

    let mut best_loss = f64::INFINITY;
    let mut best_vals = vals.clone();
    let mut initial_loss = 0.0;
    let mut iters_done = 0usize;

    for iter in 0..cfg.max_iters {
        let mut adj_opt = None;
        for bt in 0..4 {
            *world = init_world.clone();
            for (i, sp) in params.iter().enumerate() {
                set_rom_diff_param(world, sp.kind, vals[i]);
            }
            match compute_rom_trajectory_adjoint(world, controls, dt, loss_fn, &scaled_params) {
                Ok(a) if a.loss.is_finite()
                    && (iter == 0 || !best_loss.is_finite() || a.loss <= best_loss * 8.0) =>
                {
                    adj_opt = Some(a);
                    break;
                }
                Err(e) if iter == 0 => {
                    *world = init_world;
                    return Err(e);
                }
                _ => {
                    if iter == 0 || bt == 3 {
                        break;
                    }
                    // Shrink trial estimate halfway toward best_vals and damp momentum on overshoot
                    for i in 0..n_p {
                        vals[i] = 0.5 * (vals[i] + best_vals[i]);
                        m_adam[i] *= 0.5;
                    }
                }
            }
        }
        let Some(adj) = adj_opt else {
            if iter == 0 {
                *world = init_world;
                return Err(SolverError::NonFiniteState);
            }
            break;
        };

        if iter == 0 {
            initial_loss = adj.loss;
        }
        if adj.loss < best_loss {
            best_loss = adj.loss;
            best_vals.clone_from(&vals);
        }
        iters_done = iter + 1;

        let proj_grad_sq: f64 = adj
            .grad_params
            .iter()
            .enumerate()
            .map(|(i, &g)| {
                let (lo, hi) = (
                    params[i].min_val.min(params[i].max_val),
                    params[i].min_val.max(params[i].max_val),
                );
                if (vals[i] <= lo + 1e-12 && g > 0.0) || (vals[i] >= hi - 1e-12 && g < 0.0) {
                    0.0
                } else {
                    g
                }
            })
            .map(|pg| pg * pg)
            .sum();
        let proj_grad_norm = proj_grad_sq.sqrt();
        if proj_grad_norm < cfg.grad_tol
            || (initial_loss > 0.0 && best_loss / initial_loss < cfg.rel_loss_tol)
        {
            break;
        }

        let t_step = (iter + 1) as f64;
        let b1_corr = 1.0 - beta1.powf(t_step);
        let b2_corr = 1.0 - beta2.powf(t_step);
        for i in 0..n_p {
            let g = if adj.grad_params[i].is_finite() {
                adj.grad_params[i]
            } else {
                0.0
            };
            m_adam[i] = beta1 * m_adam[i] + (1.0 - beta1) * g;
            v_adam[i] = beta2 * v_adam[i] + (1.0 - beta2) * g * g;
            let m_hat = m_adam[i] / b1_corr;
            let v_hat = v_adam[i] / b2_corr;
            let step_rel = cfg.lr * m_hat / (v_hat.sqrt() + eps_adam);
            let (lo, hi) = (
                params[i].min_val.min(params[i].max_val),
                params[i].min_val.max(params[i].max_val),
            );
            vals[i] = (vals[i] - step_rel * refs[i]).clamp(lo, hi);
        }
    }

    // Leave world cleanly configured with best recovered parameters & restored full initial state
    *world = init_world;
    for (i, sp) in params.iter().enumerate() {
        set_rom_diff_param(world, sp.kind, best_vals[i]);
    }

    Ok(RomSysIdResult {
        param_names: params.iter().map(|p| p.name.clone()).collect(),
        initial_values: init_vals,
        recovered_values: best_vals,
        initial_loss,
        final_loss: best_loss,
        iterations: iters_done,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

// ============================================================================
// Topology-Agnostic Generalized ROM Adjoint & Online SysID (`GenericRomWorld`)
// ============================================================================

fn resolve_rom_targets(target_ids: &[usize], total: usize) -> Vec<usize> {
    if target_ids.is_empty() {
        (0..total).collect()
    } else {
        target_ids.iter().copied().filter(|&i| i < total).collect()
    }
}

/// Read the current physical scalar value of a [`DiffParamSpec`] on [`GenericRomWorld`].
pub fn get_generic_rom_diff_param(world: &GenericRomWorld, spec: &DiffParamSpec) -> f64 {
    let first_id = spec.target_ids.first().copied().unwrap_or(0);
    match spec.kind {
        DiffParamKind::BeamYoungsModulus => world
            .graph
            .beams
            .get(first_id)
            .map_or(0.0, |b| b.material.youngs_modulus),
        DiffParamKind::BeamDampingBeta | DiffParamKind::RayleighBeta => world.rayleigh_beta,
        DiffParamKind::ContactMuFwd => world
            .graph
            .contact_sites
            .get(first_id)
            .map_or_else(
                || world.sdf.materials.get(0).mu,
                |s| match s.mode {
                    ContactMode::RatchetWheel { mu_fwd, .. }
                    | ContactMode::AnisotropicScale { mu_fwd, .. } => mu_fwd,
                    ContactMode::IsotropicPad { mu, .. } => {
                        if mu > 0.0 {
                            mu
                        } else {
                            world.materials.get(s.material_profile_id).mu
                        }
                    }
                },
            ),
        DiffParamKind::ContactMuRev => world
            .graph
            .contact_sites
            .get(first_id)
            .map_or(0.0, |s| match s.mode {
                ContactMode::AnisotropicScale { mu_rev, .. } => mu_rev,
                _ => 0.0,
            }),
        DiffParamKind::ContactStiffness => {
            let mat_id = world
                .graph
                .contact_sites
                .get(first_id)
                .map_or(0, |s| s.material_profile_id);
            match world.materials.get(mat_id).normal_model {
                NormalContactModel::KelvinVoigt { kn, .. } => kn,
                NormalContactModel::HuntCrossleyBekker { hc_k, .. } => hc_k,
            }
        }
        DiffParamKind::WallStiffness => {
            let mat_id = world
                .graph
                .contact_sites
                .get(first_id)
                .map_or(0, |s| s.material_profile_id);
            world.materials.get(mat_id).wall_stiffness
        }
        DiffParamKind::TendonStiffness => world
            .graph
            .tendons
            .get(first_id)
            .map_or(0.0, |t| t.stiffness),
        DiffParamKind::BodyMass => world.graph.bodies.get(first_id).map_or(0.0, |b| b.mass),
        DiffParamKind::ClutchDragNm => {
            if spec.target_ids.is_empty() {
                world
                    .graph
                    .contact_sites
                    .iter()
                    .find_map(|s| match s.mode {
                        ContactMode::RatchetWheel { clutch_drag_nm, .. } => Some(clutch_drag_nm),
                        _ => None,
                    })
                    .unwrap_or(0.0)
            } else {
                world
                    .graph
                    .contact_sites
                    .get(first_id)
                    .map_or(0.0, |s| match s.mode {
                        ContactMode::RatchetWheel { clutch_drag_nm, .. } => clutch_drag_nm,
                        _ => 0.0,
                    })
            }
        }
        DiffParamKind::RollingResistance => {
            if spec.target_ids.is_empty() {
                world
                    .graph
                    .contact_sites
                    .iter()
                    .find_map(|s| match s.mode {
                        ContactMode::RatchetWheel {
                            rolling_resistance, ..
                        } => Some(rolling_resistance),
                        _ => None,
                    })
                    .unwrap_or(0.0)
            } else {
                world
                    .graph
                    .contact_sites
                    .get(first_id)
                    .map_or(0.0, |s| match s.mode {
                        ContactMode::RatchetWheel {
                            rolling_resistance, ..
                        } => rolling_resistance,
                        _ => 0.0,
                    })
            }
        }
        DiffParamKind::JointKp => {
            if spec.target_ids.is_empty() {
                world
                    .graph
                    .joints
                    .iter()
                    .find(|j| {
                        !matches!(
                            j.joint_type,
                            fg_ir::JointType::AxialStopGap { .. }
                                | fg_ir::JointType::CableSpring { .. }
                        ) && (j.actuator_id.is_some() || j.kp != 0.0)
                    })
                    .or_else(|| world.graph.joints.first())
                    .map_or(0.0, |j| j.kp)
            } else {
                world.graph.joints.get(first_id).map_or(0.0, |j| j.kp)
            }
        }
        DiffParamKind::JointKd => {
            if spec.target_ids.is_empty() {
                world
                    .graph
                    .joints
                    .iter()
                    .find(|j| {
                        !matches!(
                            j.joint_type,
                            fg_ir::JointType::AxialStopGap { .. }
                                | fg_ir::JointType::CableSpring { .. }
                        ) && (j.actuator_id.is_some() || j.kd != 0.0)
                    })
                    .or_else(|| world.graph.joints.first())
                    .map_or(0.0, |j| j.kd)
            } else {
                world.graph.joints.get(first_id).map_or(0.0, |j| j.kd)
            }
        }
        DiffParamKind::RayleighAlpha => world.rayleigh_alpha,
    }
}

fn scale_beam_prototype(proto: &mut BeamRomPrototype, ratio: f64) {
    proto.k0_u = proto.k0_u * ratio;
    proto.k0_std = proto.k0_std * ratio;
    for c in &mut proto.coef_nl {
        *c *= ratio;
    }
}

/// Set a physical scalar parameter (`DiffParamSpec`) on [`GenericRomWorld`], rescaling condensed
/// ROM prototypes when `BeamYoungsModulus` changes and invalidating cached Schur factors.
pub fn set_generic_rom_diff_param(
    world: &mut GenericRomWorld,
    spec: &DiffParamSpec,
    raw_value: f64,
    clamp_bounds: bool,
) {
    let val = if clamp_bounds {
        if let Some([lo, hi]) = spec.bounds {
            raw_value.clamp(lo.min(hi), lo.max(hi))
        } else {
            raw_value
        }
    } else {
        raw_value
    };

    match spec.kind {
        DiffParamKind::BeamYoungsModulus => {
            let new_e = val.max(1e-3);
            let ids = resolve_rom_targets(&spec.target_ids, world.graph.beams.len());
            let mut is_targeted = vec![false; world.graph.beams.len()];
            for &id in &ids {
                is_targeted[id] = true;
            }
            // Group edges by existing proto_id so shared prototypes split cleanly only if needed
            let n_protos_orig = world.prototypes.len();
            let mut split_map: Vec<Option<usize>> = vec![None; n_protos_orig];
            for eid in 0..world.edges.len() {
                let bid = world.edges[eid].beam_id;
                if !is_targeted.get(bid).copied().unwrap_or(false) {
                    continue;
                }
                let pid = world.edges[eid].proto_id;
                let has_untargeted_sharer = world
                    .edges
                    .iter()
                    .any(|other| other.proto_id == pid && !is_targeted[other.beam_id]);
                let target_pid = if has_untargeted_sharer {
                    if let Some(np) = split_map[pid] {
                        np
                    } else {
                        let cloned = (*world.prototypes[pid]).clone();
                        let np = world.prototypes.len();
                        world.prototypes.push(Arc::new(cloned));
                        split_map[pid] = Some(np);
                        np
                    }
                } else {
                    pid
                };
                world.edges[eid].proto_id = target_pid;
            }
            let mut scaled_pid = vec![false; world.prototypes.len()];
            for edge in &world.edges {
                let bid = edge.beam_id;
                if !is_targeted[bid] {
                    continue;
                }
                let old_e = world.graph.beams[bid].material.youngs_modulus;
                if !scaled_pid[edge.proto_id] && old_e > 0.0 {
                    let ratio = new_e / old_e;
                    scale_beam_prototype(Arc::make_mut(&mut world.prototypes[edge.proto_id]), ratio);
                    scaled_pid[edge.proto_id] = true;
                }
                world.graph.beams[bid].material.youngs_modulus = new_e;
            }
        }
        DiffParamKind::BeamDampingBeta | DiffParamKind::RayleighBeta => {
            let beta = val.max(0.0);
            world.rayleigh_beta = beta;
            world.graph.solver_hints.rayleigh_beta = beta;
            let ids = resolve_rom_targets(&spec.target_ids, world.graph.beams.len());
            for id in ids {
                world.graph.beams[id].material.rayleigh_beta = beta;
            }
        }
        DiffParamKind::RayleighAlpha => {
            let alpha = val.max(0.0);
            world.rayleigh_alpha = alpha;
            world.graph.solver_hints.rayleigh_alpha = alpha;
            let ids = resolve_rom_targets(&spec.target_ids, world.graph.bodies.len());
            for id in ids {
                world.graph.bodies[id].rayleigh_alpha = alpha;
            }
        }
        DiffParamKind::ContactMuFwd => {
            let mu_v = val.max(0.0);
            let ids = resolve_rom_targets(&spec.target_ids, world.graph.contact_sites.len());
            for id in ids {
                let mat_id = world.graph.contact_sites[id].material_profile_id;
                match &mut world.graph.contact_sites[id].mode {
                    ContactMode::RatchetWheel { mu_fwd, .. }
                    | ContactMode::AnisotropicScale { mu_fwd, .. } => *mu_fwd = mu_v,
                    ContactMode::IsotropicPad { mu, .. } => {
                        if *mu > 0.0 {
                            *mu = mu_v;
                        } else if let Some(mat) = world.materials.get_mut(mat_id) {
                            mat.mu = mu_v;
                        }
                    }
                }
            }
        }
        DiffParamKind::ContactMuRev => {
            let mu_v = val.max(0.0);
            let ids = resolve_rom_targets(&spec.target_ids, world.graph.contact_sites.len());
            for id in ids {
                if let ContactMode::AnisotropicScale { mu_rev, .. } =
                    &mut world.graph.contact_sites[id].mode
                {
                    *mu_rev = mu_v;
                }
            }
        }
        DiffParamKind::ContactStiffness => {
            let k_v = val.max(0.0);
            let mat_ids: Vec<usize> = if spec.target_ids.is_empty() {
                (0..world.materials.len()).collect()
            } else {
                let mut ms: Vec<usize> = spec
                    .target_ids
                    .iter()
                    .filter_map(|&si| {
                        world
                            .graph
                            .contact_sites
                            .get(si)
                            .map(|s| s.material_profile_id)
                    })
                    .collect();
                ms.sort_unstable();
                ms.dedup();
                ms
            };
            for mid in mat_ids {
                if let Some(mat) = world.materials.get_mut(mid) {
                    match &mut mat.normal_model {
                        NormalContactModel::KelvinVoigt { kn, .. } => *kn = k_v,
                        NormalContactModel::HuntCrossleyBekker { hc_k, .. } => *hc_k = k_v,
                    }
                }
            }
        }
        DiffParamKind::WallStiffness => {
            let w_k = val.max(0.0);
            let mat_ids: Vec<usize> = if spec.target_ids.is_empty() {
                (0..world.materials.len()).collect()
            } else {
                let mut ms: Vec<usize> = spec
                    .target_ids
                    .iter()
                    .filter_map(|&si| {
                        world
                            .graph
                            .contact_sites
                            .get(si)
                            .map(|s| s.material_profile_id)
                    })
                    .collect();
                ms.sort_unstable();
                ms.dedup();
                ms
            };
            for mid in mat_ids {
                if let Some(mat) = world.materials.get_mut(mid) {
                    mat.wall_stiffness = w_k;
                }
            }
        }
        DiffParamKind::TendonStiffness => {
            let ids = resolve_rom_targets(&spec.target_ids, world.graph.tendons.len());
            for id in ids {
                world.graph.tendons[id].stiffness = val.max(0.0);
            }
        }
        DiffParamKind::BodyMass => {
            let ids = resolve_rom_targets(&spec.target_ids, world.graph.bodies.len());
            for id in ids {
                let new_raw = val.max(1e-6);
                let old_raw = world.graph.bodies[id].mass.max(1e-9);
                let extra = (world.body_masses[id] - old_raw).max(0.0);
                let old_eff = world.body_masses[id].max(1e-9);
                let new_eff = new_raw + extra;
                world.graph.bodies[id].mass = new_raw;
                world.graph.bodies[id].inertia =
                    world.graph.bodies[id].inertia * (new_raw / old_raw);
                world.body_masses[id] = new_eff;
                world.body_inertias[id] = world.body_inertias[id] * (new_eff / old_eff);
            }
        }
        DiffParamKind::ClutchDragNm => {
            let ids = resolve_rom_targets(&spec.target_ids, world.graph.contact_sites.len());
            for id in ids {
                if let ContactMode::RatchetWheel {
                    ref mut clutch_drag_nm,
                    ..
                } = world.graph.contact_sites[id].mode
                {
                    *clutch_drag_nm = val.max(0.0);
                }
            }
        }
        DiffParamKind::RollingResistance => {
            let ids = resolve_rom_targets(&spec.target_ids, world.graph.contact_sites.len());
            for id in ids {
                if let ContactMode::RatchetWheel {
                    ref mut rolling_resistance,
                    ..
                } = world.graph.contact_sites[id].mode
                {
                    *rolling_resistance = val.max(0.0);
                }
            }
        }
        DiffParamKind::JointKp => {
            let ids = resolve_rom_targets(&spec.target_ids, world.graph.joints.len());
            for id in ids {
                if spec.target_ids.is_empty()
                    && matches!(
                        world.graph.joints[id].joint_type,
                        fg_ir::JointType::AxialStopGap { .. } | fg_ir::JointType::CableSpring { .. }
                    )
                {
                    continue;
                }
                world.graph.joints[id].kp = val.max(0.0);
            }
        }
        DiffParamKind::JointKd => {
            let ids = resolve_rom_targets(&spec.target_ids, world.graph.joints.len());
            for id in ids {
                if spec.target_ids.is_empty()
                    && matches!(
                        world.graph.joints[id].joint_type,
                        fg_ir::JointType::AxialStopGap { .. } | fg_ir::JointType::CableSpring { .. }
                    )
                {
                    continue;
                }
                world.graph.joints[id].kd = val.max(0.0);
            }
        }
    }
    world.invalidate_cache();
}

struct GenericRomWorldGuard<'a> {
    world: &'a mut GenericRomWorld,
    snapshot: Option<GenericRomWorld>,
}

impl Drop for GenericRomWorldGuard<'_> {
    fn drop(&mut self) {
        if let Some(snap) = self.snapshot.take() {
            *self.world = snap;
        }
    }
}

struct GenericRomStepTape {
    poses_k: Vec<Se3>,
    vels_k: Vec<Vec6>,
    act_k: ActuationState,
    act_after_servo: ActuationState,
    contact_states_k: Vec<ArpcSiteState>,
    v_next: Vec<Vec6>,
    rigid_factor: RigidSchurFactor,
    controls_k: Vec<f64>,
    bow_was_active: bool,
}

#[allow(clippy::too_many_arguments)]
fn eval_generic_edge_and_bow_scalar(
    world: &GenericRomWorld,
    edge: &BeamRomEdge,
    proto: &BeamRomPrototype,
    materials: &MaterialLibrary,
    pose0: Se3,
    pose1: Se3,
    v0: Vec6,
    v1: Vec6,
    vn0: Vec6,
    vn1: Vec6,
    lam0: Vec6,
    lam1: Vec6,
    ss: f64,
    dt: f64,
    include_bow: bool,
) -> f64 {
    if edge.body_b.is_none() {
        return 0.0;
    }
    let h = dt;
    let k_sc = h * (h + world.rayleigh_beta) * ss;
    let (u6, r_mid, p_mid) = edge.kinematics(pose0, pose1);
    let u_c = clamp_strip_u6(u6);

    let (g_nl, k_loc_std) = if world.config.include_nonlinear_hessian {
        let (_, gn, hn) = eval_1strip_nl_energy_grad_hess(u_c, &proto.coef_nl);
        let k_u_tot = (proto.k0_u + hn).symmetrize();
        (gn, apply_s_flip(k_u_tot).project_spd(1e-6))
    } else {
        (eval_1strip_nl_grad(u_c, &proto.coef_nl), proto.k0_std)
    };

    let y_loc = (proto.k0_u.mul_vec(u6) + g_nl) * ss;
    let f_loc = Vec3::new(y_loc.0[0], -y_loc.0[1], -y_loc.0[2]);
    let m_loc = Vec3::new(-y_loc.0[3], -y_loc.0[4], -y_loc.0[5]);
    let fw = r_mid.mul_vec(f_loc);
    let mw = r_mid.mul_vec(m_loc);

    let r0 = p_mid - pose0.pos;
    let r1 = p_mid - pose1.pos;
    let mut acc = lam0.dot(Vec6::from_parts(-h * fw, -h * (mw + r0.cross(fw))))
        + lam1.dot(Vec6::from_parts(h * fw, h * (mw + r1.cross(fw))));

    let r_t = r_mid.transpose();
    let dv_vn_lin = (vn1.lin() + vn1.ang().cross(r1)) - (vn0.lin() + vn0.ang().cross(r0));
    let dv_vn_ang = vn1.ang() - vn0.ang();
    let vn_loc = Vec6::from_parts(r_t.mul_vec(dv_vn_lin), r_t.mul_vec(dv_vn_ang));

    let dv_l_lin = (lam1.lin() + lam1.ang().cross(r1)) - (lam0.lin() + lam0.ang().cross(r0));
    let dv_l_ang = lam1.ang() - lam0.ang();
    let l_loc = Vec6::from_parts(r_t.mul_vec(dv_l_lin), r_t.mul_vec(dv_l_ang));
    acc -= k_sc * l_loc.dot(k_loc_std.mul_vec(vn_loc));

    if include_bow && world.config.strip_bow_contact {
        if let Some(bow_rad) = edge.bow_contact_radius {
            let pts = proto.bow_world_points(u_c, r_mid, p_mid);
            const W0_ARR: [f64; 3] = [0.75, 0.50, 0.25];
            let imp_bp = world.config.implicit_contact;
            for bp in 0..3 {
                let p_bp = pts[bp];
                let q_bp = world.sdf.query(p_bp);
                if q_bp.phi < bow_rad {
                    let w0 = W0_ARR[bp];
                    let w1 = 1.0 - w0;
                    let r0p = p_bp - pose0.pos;
                    let r1p = p_bp - pose1.pos;
                    let v_bp = w0 * (v0.lin() + v0.ang().cross(r0p))
                        + w1 * (v1.lin() + v1.ang().cross(r1p));
                    let ev_bp = eval_calibrated_bow_point(
                        p_bp,
                        v_bp,
                        bow_rad,
                        bp,
                        world.sdf.as_ref(),
                        materials,
                        h,
                        imp_bp,
                    );
                    if ev_bp.active {
                        let f_bp = ev_bp.force_world;
                        acc += lam0.dot(Vec6::from_parts(w0 * h * f_bp, w0 * h * r0p.cross(f_bp)))
                            + lam1.dot(Vec6::from_parts(w1 * h * f_bp, w1 * h * r1p.cross(f_bp)));
                        if imp_bp && ev_bp.k_tan_3x3.trace() > 0.0 {
                            let vn_bp = w0 * (vn0.lin() + vn0.ang().cross(r0p))
                                + w1 * (vn1.lin() + vn1.ang().cross(r1p));
                            let l_bp = w0 * (lam0.lin() + lam0.ang().cross(r0p))
                                + w1 * (lam1.lin() + lam1.ang().cross(r1p));
                            acc -= l_bp.dot(ev_bp.k_tan_3x3.mul_vec(vn_bp));
                        }
                    }
                }
            }
        }
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn eval_beam_int_site_scalar(
    world: &GenericRomWorld,
    edge: &BeamRomEdge,
    n_el: usize,
    node_local_idx: usize,
    radius: f64,
    materials: &MaterialLibrary,
    p0: Se3,
    p1: Se3,
    v0: Vec6,
    v1: Vec6,
    vn0: Vec6,
    vn1: Vec6,
    lam0: Vec6,
    lam1: Vec6,
    dt: f64,
) -> f64 {
    let w1 = ((node_local_idx + 1) as f64 / (n_el.max(1) as f64)).clamp(0.0, 1.0);
    let w0 = 1.0 - w1;
    let a_pt = p0.transform_point(edge.t_p0);
    let b_pt = p1.transform_point(edge.t_p1);
    let pos = a_pt * w0 + b_pt * w1;
    let r0p = pos - p0.pos;
    let r1p = pos - p1.pos;
    let v_pt = w0 * (v0.lin() + v0.ang().cross(r0p)) + w1 * (v1.lin() + v1.ang().cross(r1p));
    let ev = eval_sdf_surface_contact(
        pos,
        v_pt,
        radius,
        world.sdf.as_ref(),
        materials,
        dt,
        world.config.implicit_contact,
        1.0,
    );
    if !ev.active {
        return 0.0;
    }
    let f = ev.force_world;
    let mut acc = lam0.dot(Vec6::from_parts(w0 * dt * f, w0 * dt * r0p.cross(f)));
    if edge.body_b.is_some() {
        acc += lam1.dot(Vec6::from_parts(w1 * dt * f, w1 * dt * r1p.cross(f)));
    }
    if world.config.implicit_contact && ev.k_tan_3x3.trace() > 0.0 {
        let l0_pt = lam0.lin() + lam0.ang().cross(r0p);
        let vn0_pt = vn0.lin() + vn0.ang().cross(r0p);
        acc -= (w0 * w0) * l0_pt.dot(ev.k_tan_3x3.mul_vec(vn0_pt));
        if edge.body_b.is_some() {
            let l1_pt = lam1.lin() + lam1.ang().cross(r1p);
            let vn1_pt = vn1.lin() + vn1.ang().cross(r1p);
            acc -= (w1 * w1) * l1_pt.dot(ev.k_tan_3x3.mul_vec(vn1_pt));
        }
    }
    acc
}

/// Compute exact IFT reverse-mode trajectory gradients across an arbitrary-topology
/// [`GenericRomWorld`] rollout, reusing cached [`RigidSchurFactor`]s and restoring world state
/// cleanly via RAII.
pub fn compute_generic_rom_adjoint<L: TrajectoryLoss>(
    world_in: &mut GenericRomWorld,
    controls: &[Vec<f64>],
    dt: f64,
    loss_fn: &L,
    params: &[DiffParamSpec],
) -> Result<RomAdjointResult, SolverError> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(SolverError::InvalidDt(dt));
    }

    let snapshot = world_in.clone();
    let guard = GenericRomWorldGuard {
        world: world_in,
        snapshot: Some(snapshot),
    };
    let world = &mut *guard.world;

    let n_steps = controls.len();
    let nb = world.graph.bodies.len();
    let n_free = world.analysis.num_free_bodies;
    let n_sites = world.graph.contact_sites.len();
    let n_tendons = world.graph.tendons.len();
    let n_t_act = world.actuation.tendon_servo_pos.len();
    let n_j_act = world.actuation.joint_targets.len();

    world.config.tangent_interval = 1;
    world.invalidate_cache();

    // 1. Forward pass recording per-step tapes
    let t_fwd = Instant::now();
    let mut tapes = Vec::with_capacity(n_steps);
    let mut traj_poses = Vec::with_capacity(n_steps + 1);
    traj_poses.push(world.poses.clone());

    let mut total_loss = 0.0;
    let mut step_loss_gx = Vec::with_capacity(n_steps + 1);
    let mut step_loss_gv = Vec::with_capacity(n_steps + 1);
    let mut grad_controls = Vec::with_capacity(n_steps);

    for (k, u_k) in controls.iter().enumerate() {
        let (lk, gx_k, gv_k, gu_k) =
            loss_fn.step_loss_and_grad(k, &world.poses, &world.vels, Some(u_k));
        total_loss += lk;
        step_loss_gx.push(gx_k);
        step_loss_gv.push(gv_k);
        grad_controls.push(gu_k);

        let poses_k = world.poses.clone();
        let vels_k = world.vels.clone();
        world.set_all_targets(u_k);
        let act_k = world.actuation.clone();
        let contact_states_k = world.contact_states.clone();

        let mut act_after_servo = act_k.clone();
        advance_tendon_servos(&world.graph.tendons, &mut act_after_servo, dt);

        let diag = world.step(dt)?;
        if diag.failed {
            return Err(SolverError::NonFiniteState);
        }
        let rigid_factor = world
            .cached_rigid_factor
            .clone()
            .ok_or(SolverError::NonFiniteState)?;

        tapes.push(GenericRomStepTape {
            poses_k,
            vels_k,
            act_k,
            act_after_servo,
            contact_states_k,
            v_next: world.vels.clone(),
            rigid_factor,
            controls_k: u_k.clone(),
            bow_was_active: diag.active_bow_contacts > 0,
        });
        traj_poses.push(world.poses.clone());
    }
    let (l_term, gx_term, gv_term, _) =
        loss_fn.step_loss_and_grad(n_steps, &world.poses, &world.vels, None);
    total_loss += l_term;
    step_loss_gx.push(gx_term);
    step_loss_gv.push(gv_term);
    let forward_ms = t_fwd.elapsed().as_secs_f64() * 1000.0;

    // 2. Reverse-mode IFT backward pass
    let t_bwd = Instant::now();
    let mut bar_x = step_loss_gx[n_steps].clone();
    let mut bar_v = step_loss_gv[n_steps].clone();
    let mut bar_servo_pos = vec![0.0; n_t_act];
    let mut bar_tendon_tension = vec![0.0; n_tendons];
    let mut bar_seg_tensions: Vec<Vec<f64>> = world
        .actuation
        .tendons
        .iter()
        .map(|t| vec![0.0; t.segment_tensions.len()])
        .collect();
    let mut bar_prev_seg_lens: Vec<Vec<f64>> = world
        .actuation
        .tendons
        .iter()
        .map(|t| vec![0.0; t.prev_segment_lengths.len()])
        .collect();
    let mut bar_c_spin = vec![0.0; n_sites];
    let mut bar_c_mem = vec![Vec3::ZERO; n_sites];
    let mut bar_c_play = vec![0.0; n_sites];
    let mut bar_c_sink = vec![0.0; n_sites];

    let mut grad_params = vec![0.0; params.len()];
    let ms = world.mass_scale.max(1e-6);
    let ss = world.strip_stiffness_scale.max(1e-6);
    let body_masses: Vec<(f64, bool)> = (0..nb)
        .map(|b| (world.body_masses[b] * ms, world.graph.bodies[b].is_fixed))
        .collect();
    let imp_k = if world.config.implicit_contact {
        dt * dt
    } else {
        0.0
    };
    let imp_c = if world.config.implicit_contact { dt } else { 0.0 };
    let nt_packed = world.tendon_actuator_ids.len();
    let nj_packed = world.joint_actuator_ids.len();

    let mut act_to_tendons: Vec<Vec<usize>> = vec![Vec::new(); n_t_act];
    for (ti, tspec) in world.graph.tendons.iter().enumerate() {
        act_to_tendons[tspec.actuator_id].push(ti);
    }

    for k in (0..n_steps).rev() {
        let tape = &tapes[k];

        // A. Decoupled SE(3) pose integration pullback
        let mut bar_x_prev = step_loss_gx[k].clone();
        let mut bar_v_tot = bar_v.clone();
        for b in 0..nb {
            if world.graph.bodies[b].is_fixed {
                bar_v_tot[b] = Vec6::ZERO;
                bar_x_prev[b] += bar_x[b];
                continue;
            }
            let w_dt = tape.v_next[b].ang() * dt;
            let dq_inv = Quat::exp(w_dt).conj();
            let dexp_t = so3_dexp(w_dt).transpose();
            bar_v_tot[b] += Vec6::from_parts(
                bar_x[b].lin() * dt,
                dexp_t.mul_vec(bar_x[b].ang()) * dt,
            );
            bar_x_prev[b] += Vec6::from_parts(bar_x[b].lin(), dq_inv.rotate(bar_x[b].ang()));
        }

        // B. Global Schur IFT solve S_free * lambda_free = bar_v_tot_free
        let mut lambda = vec![Vec6::ZERO; nb];
        if n_free > 0 {
            let mut rhs_free = Vec::with_capacity(n_free);
            for &b in &world.analysis.free_body_ids {
                rhs_free.push(bar_v_tot[b]);
            }
            let sol_free = tape
                .rigid_factor
                .solve(&rhs_free)
                .map_err(|_| SolverError::NonFiniteState)?;
            for (slot, &b) in world.analysis.free_body_ids.iter().enumerate() {
                lambda[b] = sol_free[slot];
            }
        }

        // C1. Rigid mass, inertia, gyroscopic, and Rayleigh-alpha pullbacks
        let mut bar_v_prev = step_loss_gv[k].clone();
        let ray_diag = 1.0 + world.rayleigh_alpha * dt;
        for b in 0..nb {
            if world.graph.bodies[b].is_fixed {
                continue;
            }
            let mb = world.body_masses[b] * ms;
            let ib_w = if world.config.world_fixed_inertia {
                world.body_inertias[b] * ms
            } else {
                let r = tape.poses_k[b].rot.to_mat3();
                r.mul_mat(world.body_inertias[b] * ms).mul_mat(r.transpose())
            };
            bar_v_prev[b] += Vec6::from_parts(mb * lambda[b].lin(), ib_w.mul_vec(lambda[b].ang()));

            if !world.config.world_fixed_inertia {
                let eps = 1e-6;
                let eval_rot_inertial = |pose_b: Se3, vel_b: Vec6| -> f64 {
                    let r = pose_b.rot.to_mat3();
                    let iw = r.mul_mat(world.body_inertias[b] * ms).mul_mat(r.transpose());
                    let gyro = vel_b.ang().cross(iw.mul_vec(vel_b.ang()));
                    let rhs_a = iw.mul_vec(vel_b.ang()) - dt * gyro;
                    let lhs_a = iw.mul_vec(tape.v_next[b].ang()) * ray_diag;
                    lambda[b].ang().dot(rhs_a - lhs_a)
                };
                for d in 3..6 {
                    let mut e_d = Vec6::ZERO;
                    e_d.0[d] = eps;
                    let pp = eval_rot_inertial(
                        tape.poses_k[b].integrate_decoupled(e_d, 1.0),
                        tape.vels_k[b],
                    );
                    let pm = eval_rot_inertial(
                        tape.poses_k[b].integrate_decoupled(-e_d, 1.0),
                        tape.vels_k[b],
                    );
                    bar_x_prev[b].0[d] += (pp - pm) / (2.0 * eps);

                    let mut vp = tape.vels_k[b];
                    let mut vm = tape.vels_k[b];
                    vp.0[d] += eps;
                    vm.0[d] -= eps;
                    let vp_s = eval_rot_inertial(tape.poses_k[b], vp);
                    let vm_s = eval_rot_inertial(tape.poses_k[b], vm);
                    let linear_d = ip_mul_row(&ib_w, &lambda[b].ang(), d - 3);
                    bar_v_prev[b].0[d] += (vp_s - vm_s) / (2.0 * eps) - linear_d;
                }
            }
        }

        // C2. Flexible BeamRomEdge + optional bow contact local VJPs
        let eps_x = 1e-6;
        let eps_v = 1e-6;
        for edge in &world.edges {
            let Some(bb) = edge.body_b else {
                continue;
            };
            let ba = edge.body_a;
            let proto = &world.prototypes[edge.proto_id];
            let pose0 = tape.poses_k[ba];
            let pose1 = tape.poses_k[bb];
            let v0 = tape.vels_k[ba];
            let v1 = tape.vels_k[bb];
            let vn0 = tape.v_next[ba];
            let vn1 = tape.v_next[bb];
            let l0 = lambda[ba];
            let l1 = lambda[bb];
            let bow_on = tape.bow_was_active && edge.bow_contact_radius.is_some();

            for d in 0..6 {
                let mut e_d = Vec6::ZERO;
                e_d.0[d] = eps_x;
                let fp0 = eval_generic_edge_and_bow_scalar(
                    world, edge, proto, &world.materials,
                    pose0.integrate_decoupled(e_d, 1.0), pose1, v0, v1, vn0, vn1, l0, l1, ss, dt, bow_on,
                );
                let fm0 = eval_generic_edge_and_bow_scalar(
                    world, edge, proto, &world.materials,
                    pose0.integrate_decoupled(-e_d, 1.0), pose1, v0, v1, vn0, vn1, l0, l1, ss, dt, bow_on,
                );
                bar_x_prev[ba].0[d] += (fp0 - fm0) / (2.0 * eps_x);

                let fp1 = eval_generic_edge_and_bow_scalar(
                    world, edge, proto, &world.materials,
                    pose0, pose1.integrate_decoupled(e_d, 1.0), v0, v1, vn0, vn1, l0, l1, ss, dt, bow_on,
                );
                let fm1 = eval_generic_edge_and_bow_scalar(
                    world, edge, proto, &world.materials,
                    pose0, pose1.integrate_decoupled(-e_d, 1.0), v0, v1, vn0, vn1, l0, l1, ss, dt, bow_on,
                );
                bar_x_prev[bb].0[d] += (fp1 - fm1) / (2.0 * eps_x);

                if bow_on {
                    let mut v0p = v0;
                    let mut v0m = v0;
                    v0p.0[d] += eps_v;
                    v0m.0[d] -= eps_v;
                    bar_v_prev[ba].0[d] += (eval_generic_edge_and_bow_scalar(
                        world, edge, proto, &world.materials,
                        pose0, pose1, v0p, v1, vn0, vn1, l0, l1, ss, dt, true,
                    ) - eval_generic_edge_and_bow_scalar(
                        world, edge, proto, &world.materials,
                        pose0, pose1, v0m, v1, vn0, vn1, l0, l1, ss, dt, true,
                    )) / (2.0 * eps_v);

                    let mut v1p = v1;
                    let mut v1m = v1;
                    v1p.0[d] += eps_v;
                    v1m.0[d] -= eps_v;
                    bar_v_prev[bb].0[d] += (eval_generic_edge_and_bow_scalar(
                        world, edge, proto, &world.materials,
                        pose0, pose1, v0, v1p, vn0, vn1, l0, l1, ss, dt, true,
                    ) - eval_generic_edge_and_bow_scalar(
                        world, edge, proto, &world.materials,
                        pose0, pose1, v0, v1m, vn0, vn1, l0, l1, ss, dt, true,
                    )) / (2.0 * eps_v);
                }
            }
        }

        // C3. Optional shell SDF contact VJPs
        if world.config.plate_shell_contact {
            for b in 0..nb {
                let rad = world.graph.bodies[b].collision_radius;
                if rad <= 0.0 {
                    continue;
                }
                let q0 = world.sdf.query(tape.poses_k[b].pos);
                if q0.phi < rad + 1e-4 {
                    let eval_shell = |pos_b: Vec3, vel_lin: Vec3| -> f64 {
                        let ev = eval_sdf_surface_contact(
                            pos_b,
                            vel_lin,
                            rad,
                            world.sdf.as_ref(),
                            &world.materials,
                            dt,
                            world.config.implicit_contact,
                            1.0,
                        );
                        if !ev.active {
                            return 0.0;
                        }
                        let mut v = dt * lambda[b].lin().dot(ev.force_world);
                        if world.config.implicit_contact {
                            v -= lambda[b].lin().dot(ev.k_tan_3x3.mul_vec(tape.v_next[b].lin()));
                        }
                        v
                    };
                    for d in 0..3 {
                        let mut dp = Vec3::ZERO;
                        dp.0[d] = eps_x;
                        bar_x_prev[b].0[d] += (eval_shell(tape.poses_k[b].pos + dp, tape.vels_k[b].lin())
                            - eval_shell(tape.poses_k[b].pos - dp, tape.vels_k[b].lin()))
                            / (2.0 * eps_x);
                        bar_v_prev[b].0[d] += (eval_shell(tape.poses_k[b].pos, tape.vels_k[b].lin() + dp)
                            - eval_shell(tape.poses_k[b].pos, tape.vels_k[b].lin() - dp))
                            / (2.0 * eps_v);
                    }
                }
            }
        }

        // C4. Per-site ARPC (RigidBody) & BeamInteriorNode contact VJPs
        let mut bar_c_spin_prev = vec![0.0; n_sites];
        let mut bar_c_mem_prev = vec![Vec3::ZERO; n_sites];
        let mut bar_c_play_prev = vec![0.0; n_sites];
        let mut bar_c_sink_prev = vec![0.0; n_sites];

        for (si, site) in world.graph.contact_sites.iter().enumerate() {
            match site.attachment {
                ContactAttachment::RigidBody { body_id } if body_id < nb => {
                    let p = body_id;
                    let eff_m = world.body_masses[p] * ms;
                    accumulate_rigid_body_arpc_vjp(
                        world.sdf.as_ref(),
                        &world.materials,
                        world.config.implicit_contact,
                        site,
                        tape.poses_k[p],
                        tape.vels_k[p],
                        tape.contact_states_k[si],
                        tape.v_next[p],
                        lambda[p],
                        bar_c_spin[si],
                        bar_c_mem[si],
                        bar_c_play[si],
                        bar_c_sink[si],
                        eff_m,
                        dt,
                        eps_x,
                        eps_v,
                        &mut bar_x_prev[p],
                        &mut bar_v_prev[p],
                        &mut bar_c_spin_prev[si],
                        &mut bar_c_mem_prev[si],
                        &mut bar_c_play_prev[si],
                        &mut bar_c_sink_prev[si],
                    );
                }
                ContactAttachment::BeamInteriorNode {
                    beam_id,
                    node_local_idx,
                } if beam_id < world.edges.len() => {
                    let edge = &world.edges[beam_id];
                    let n_el = world.graph.beams[beam_id].n_elements.max(1);
                    let ba = edge.body_a;
                    let p0 = tape.poses_k[ba];
                    let p1 = edge.body_b.map_or(p0, |bb| tape.poses_k[bb]);
                    let v0 = tape.vels_k[ba];
                    let v1 = edge.body_b.map_or(Vec6::ZERO, |bb| tape.vels_k[bb]);
                    let vn0 = tape.v_next[ba];
                    let vn1 = edge.body_b.map_or(Vec6::ZERO, |bb| tape.v_next[bb]);
                    let l0 = lambda[ba];
                    let l1 = edge.body_b.map_or(Vec6::ZERO, |bb| lambda[bb]);
                    if eval_beam_int_site_scalar(
                        world, edge, n_el, node_local_idx, site.radius, &world.materials,
                        p0, p1, v0, v1, vn0, vn1, l0, l1, dt,
                    )
                    .abs()
                        == 0.0
                    {
                        continue;
                    }
                    for d in 0..6 {
                        let mut e_d = Vec6::ZERO;
                        e_d.0[d] = eps_x;
                        bar_x_prev[ba].0[d] += (eval_beam_int_site_scalar(
                            world, edge, n_el, node_local_idx, site.radius, &world.materials,
                            p0.integrate_decoupled(e_d, 1.0), p1, v0, v1, vn0, vn1, l0, l1, dt,
                        ) - eval_beam_int_site_scalar(
                            world, edge, n_el, node_local_idx, site.radius, &world.materials,
                            p0.integrate_decoupled(-e_d, 1.0), p1, v0, v1, vn0, vn1, l0, l1, dt,
                        )) / (2.0 * eps_x);

                        let mut v0p = v0;
                        let mut v0m = v0;
                        v0p.0[d] += eps_v;
                        v0m.0[d] -= eps_v;
                        bar_v_prev[ba].0[d] += (eval_beam_int_site_scalar(
                            world, edge, n_el, node_local_idx, site.radius, &world.materials,
                            p0, p1, v0p, v1, vn0, vn1, l0, l1, dt,
                        ) - eval_beam_int_site_scalar(
                            world, edge, n_el, node_local_idx, site.radius, &world.materials,
                            p0, p1, v0m, v1, vn0, vn1, l0, l1, dt,
                        )) / (2.0 * eps_v);

                        if let Some(bb) = edge.body_b {
                            bar_x_prev[bb].0[d] += (eval_beam_int_site_scalar(
                                world, edge, n_el, node_local_idx, site.radius, &world.materials,
                                p0, p1.integrate_decoupled(e_d, 1.0), v0, v1, vn0, vn1, l0, l1, dt,
                            ) - eval_beam_int_site_scalar(
                                world, edge, n_el, node_local_idx, site.radius, &world.materials,
                                p0, p1.integrate_decoupled(-e_d, 1.0), v0, v1, vn0, vn1, l0, l1, dt,
                            )) / (2.0 * eps_x);

                            let mut v1p = v1;
                            let mut v1m = v1;
                            v1p.0[d] += eps_v;
                            v1m.0[d] -= eps_v;
                            bar_v_prev[bb].0[d] += (eval_beam_int_site_scalar(
                                world, edge, n_el, node_local_idx, site.radius, &world.materials,
                                p0, p1, v0, v1p, vn0, vn1, l0, l1, dt,
                            ) - eval_beam_int_site_scalar(
                                world, edge, n_el, node_local_idx, site.radius, &world.materials,
                                p0, p1, v0, v1m, vn0, vn1, l0, l1, dt,
                            )) / (2.0 * eps_v);
                        }
                    }
                }
                _ => {}
            }
        }

        // C5. Tendons & Joints local VJPs (including implicit joint coupling blocks!)
        let mut bar_servo_pos_mid = bar_servo_pos.clone();
        let mut bar_servo_vel_mid = vec![0.0; n_t_act];
        let mut bar_joint_tgt = vec![0.0; n_j_act];
        let mut bar_tendon_tension_prev = vec![0.0; n_tendons];
        let mut bar_seg_tensions_prev: Vec<Vec<f64>> = bar_seg_tensions
            .iter()
            .map(|v| vec![0.0; v.len()])
            .collect();
        let mut bar_prev_seg_lens_prev: Vec<Vec<f64>> = bar_prev_seg_lens
            .iter()
            .map(|v| vec![0.0; v.len()])
            .collect();

        let mut poses_tmp = tape.poses_k.clone();
        let mut vels_tmp = tape.vels_k.clone();
        let mut single_act = ActuationState {
            tendon_servo_pos: tape.act_after_servo.tendon_servo_pos.clone(),
            tendon_servo_target: tape.act_after_servo.tendon_servo_target.clone(),
            tendon_servo_vel: tape.act_after_servo.tendon_servo_vel.clone(),
            tendons: Vec::with_capacity(1),
            joint_targets: tape.act_after_servo.joint_targets.clone(),
            last_joint_torque: vec![0.0; n_j_act],
            last_joint_torque_cap: vec![0.0; n_j_act],
        };

        for (ti, tspec) in world.graph.tendons.iter().enumerate() {
            let aid = tspec.actuator_id;
            let t_state_0 = &tape.act_after_servo.tendons[ti];
            let mut uniq_bodies: Vec<usize> = tspec.waypoints.iter().map(|w| w.body_id).collect();
            uniq_bodies.sort_unstable();
            uniq_bodies.dedup();

            single_act.tendons.clear();
            single_act.tendons.push(t_state_0.clone());
            let _ = evaluate_actuation_with_masses(
                nb,
                std::slice::from_ref(tspec),
                &[],
                &world.rest_poses,
                &poses_tmp,
                &vels_tmp,
                &mut single_act,
                imp_k,
                imp_c,
                false,
                true,
                true,
                Some(&body_masses),
                dt,
            );
            let ten_active = single_act.tendons[0].tension > 0.0
                || bar_tendon_tension[ti] != 0.0
                || (tspec.stick_slip_enabled
                    && (bar_seg_tensions[ti].iter().any(|&v| v != 0.0)
                        || bar_prev_seg_lens[ti].iter().any(|&v| v != 0.0)));
            if !ten_active {
                continue;
            }

            let eval_tendon_scalar = |sa: &mut ActuationState,
                                      poses_cur: &[Se3],
                                      vels_cur: &[Vec6],
                                      t_in: &crate::actuation::TendonRuntimeState|
             -> f64 {
                sa.tendons[0].tension = t_in.tension;
                sa.tendons[0].segment_tensions.clone_from(&t_in.segment_tensions);
                sa.tendons[0]
                    .prev_segment_lengths
                    .clone_from(&t_in.prev_segment_lengths);
                let ev = evaluate_actuation_with_masses(
                    nb,
                    std::slice::from_ref(tspec),
                    &[],
                    &world.rest_poses,
                    poses_cur,
                    vels_cur,
                    sa,
                    imp_k,
                    imp_c,
                    false,
                    true,
                    true,
                    Some(&body_masses),
                    dt,
                );
                let mut s = bar_tendon_tension[ti] * sa.tendons[0].tension;
                if tspec.stick_slip_enabled {
                    for (&b, &v) in bar_seg_tensions[ti]
                        .iter()
                        .zip(sa.tendons[0].segment_tensions.iter())
                    {
                        s += b * v;
                    }
                    for (&b, &v) in bar_prev_seg_lens[ti]
                        .iter()
                        .zip(sa.tendons[0].prev_segment_lengths.iter())
                    {
                        s += b * v;
                    }
                }
                for &bi in &uniq_bodies {
                    s += dt * lambda[bi].dot(ev.body_wrenches[bi]);
                }
                s
            };

            for &bi in &uniq_bodies {
                let p_orig = poses_tmp[bi];
                let v_orig = vels_tmp[bi];
                for d in 0..6 {
                    let mut e_d = Vec6::ZERO;
                    e_d.0[d] = eps_x;
                    poses_tmp[bi] = p_orig.integrate_decoupled(e_d, 1.0);
                    let fp = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
                    poses_tmp[bi] = p_orig.integrate_decoupled(-e_d, 1.0);
                    let fm = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
                    poses_tmp[bi] = p_orig;
                    bar_x_prev[bi].0[d] += (fp - fm) / (2.0 * eps_x);

                    vels_tmp[bi].0[d] = v_orig.0[d] + eps_v;
                    let gvp = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
                    vels_tmp[bi].0[d] = v_orig.0[d] - eps_v;
                    let gvm = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
                    vels_tmp[bi] = v_orig;
                    bar_v_prev[bi].0[d] += (gvp - gvm) / (2.0 * eps_v);
                }
            }

            let eps_s = 1e-6;
            let sp0 = single_act.tendon_servo_pos[aid];
            single_act.tendon_servo_pos[aid] = sp0 + eps_s;
            let fp = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
            single_act.tendon_servo_pos[aid] = sp0 - eps_s;
            let fm = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
            single_act.tendon_servo_pos[aid] = sp0;
            bar_servo_pos_mid[aid] += (fp - fm) / (2.0 * eps_s);

            let sv0 = single_act.tendon_servo_vel[aid];
            single_act.tendon_servo_vel[aid] = sv0 + eps_s;
            let fp = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
            single_act.tendon_servo_vel[aid] = sv0 - eps_s;
            let fm = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, t_state_0);
            single_act.tendon_servo_vel[aid] = sv0;
            bar_servo_vel_mid[aid] += (fp - fm) / (2.0 * eps_s);

            if tspec.stick_slip_enabled {
                let mut t_mod = t_state_0.clone();
                let n_ts = t_mod.segment_tensions.len();
                for s_i in 0..n_ts {
                    let st0 = t_mod.segment_tensions[s_i];
                    t_mod.segment_tensions[s_i] = st0 + eps_s;
                    let fp = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, &t_mod);
                    t_mod.segment_tensions[s_i] = st0 - eps_s;
                    let fm = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, &t_mod);
                    t_mod.segment_tensions[s_i] = st0;
                    bar_seg_tensions_prev[ti][s_i] += (fp - fm) / (2.0 * eps_s);

                    let pl0 = t_mod.prev_segment_lengths[s_i];
                    t_mod.prev_segment_lengths[s_i] = pl0 + eps_s;
                    let fp = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, &t_mod);
                    t_mod.prev_segment_lengths[s_i] = pl0 - eps_s;
                    let fm = eval_tendon_scalar(&mut single_act, &poses_tmp, &vels_tmp, &t_mod);
                    t_mod.prev_segment_lengths[s_i] = pl0;
                    bar_prev_seg_lens_prev[ti][s_i] += (fp - fm) / (2.0 * eps_s);
                }
            }
        }

        // Joints (including implicit joint stiffness scattering!)
        for jspec in &world.graph.joints {
            let ba = jspec.body_a;
            let bb = jspec.body_b;
            let eval_joint_scalar =
                |js_mod: &fg_ir::JointEdgeSpec,
                 sa: &mut ActuationState,
                 poses_cur: &[Se3],
                 vels_cur: &[Vec6],
                 bms: &[(f64, bool)]|
                 -> f64 {
                    let ev = evaluate_actuation_with_masses(
                        nb,
                        &[],
                        std::slice::from_ref(js_mod),
                        &world.rest_poses,
                        poses_cur,
                        vels_cur,
                        sa,
                        imp_k,
                        imp_c,
                        false,
                        false,
                        true,
                        Some(bms),
                        dt,
                    );
                    let mut s = dt
                        * (lambda[ba].dot(ev.body_wrenches[ba])
                            + lambda[bb].dot(ev.body_wrenches[bb]));
                    if world.config.implicit_contact {
                        for &(iba, ibb, ref blk) in &ev.implicit_blocks {
                            s -= lambda[iba].dot(blk.mul_vec(tape.v_next[ibb]));
                        }
                    }
                    s
                };
            if matches!(jspec.joint_type, fg_ir::JointType::AxialStopGap { .. })
                && eval_joint_scalar(jspec, &mut single_act, &poses_tmp, &vels_tmp, &body_masses)
                    .abs()
                    == 0.0
            {
                continue;
            }
            for bi in [ba, bb] {
                let p_orig = poses_tmp[bi];
                let v_orig = vels_tmp[bi];
                for d in 0..6 {
                    let mut e_d = Vec6::ZERO;
                    e_d.0[d] = eps_x;
                    poses_tmp[bi] = p_orig.integrate_decoupled(e_d, 1.0);
                    let fp = eval_joint_scalar(
                        jspec,
                        &mut single_act,
                        &poses_tmp,
                        &vels_tmp,
                        &body_masses,
                    );
                    poses_tmp[bi] = p_orig.integrate_decoupled(-e_d, 1.0);
                    let fm = eval_joint_scalar(
                        jspec,
                        &mut single_act,
                        &poses_tmp,
                        &vels_tmp,
                        &body_masses,
                    );
                    poses_tmp[bi] = p_orig;
                    bar_x_prev[bi].0[d] += (fp - fm) / (2.0 * eps_x);

                    vels_tmp[bi].0[d] = v_orig.0[d] + eps_v;
                    let gvp = eval_joint_scalar(
                        jspec,
                        &mut single_act,
                        &poses_tmp,
                        &vels_tmp,
                        &body_masses,
                    );
                    vels_tmp[bi].0[d] = v_orig.0[d] - eps_v;
                    let gvm = eval_joint_scalar(
                        jspec,
                        &mut single_act,
                        &poses_tmp,
                        &vels_tmp,
                        &body_masses,
                    );
                    vels_tmp[bi] = v_orig;
                    bar_v_prev[bi].0[d] += (gvp - gvm) / (2.0 * eps_v);
                }
            }
            if let Some(aid) = jspec.actuator_id {
                let eps_j = 1e-6;
                let jt0 = single_act.joint_targets[aid];
                single_act.joint_targets[aid] = jt0 + eps_j;
                let fp = eval_joint_scalar(
                    jspec,
                    &mut single_act,
                    &poses_tmp,
                    &vels_tmp,
                    &body_masses,
                );
                single_act.joint_targets[aid] = jt0 - eps_j;
                let fm = eval_joint_scalar(
                    jspec,
                    &mut single_act,
                    &poses_tmp,
                    &vels_tmp,
                    &body_masses,
                );
                single_act.joint_targets[aid] = jt0;
                bar_joint_tgt[aid] += (fp - fm) / (2.0 * eps_j);
            }
        }

        // C6. Pull back advance_tendon_servos
        let mut bar_servo_pos_prev = vec![0.0; n_t_act];
        let mut bar_tendon_tgt = vec![0.0; n_t_act];
        let eps_sv = 1e-6;
        for aid in 0..n_t_act {
            if (bar_servo_pos_mid[aid] == 0.0 && bar_servo_vel_mid[aid] == 0.0)
                || act_to_tendons[aid].is_empty()
            {
                continue;
            }
            let mut speed_lim = 0.0;
            let mut torque_lim = 0.0;
            let mut deadband = 0.0;
            let mut limits = [f64::NEG_INFINITY, f64::INFINITY];
            for &ti in &act_to_tendons[aid] {
                let spec = &world.graph.tendons[ti];
                speed_lim = spec.servo_speed_limit;
                torque_lim = spec.servo_torque_limit;
                deadband = spec.servo_deadband.max(0.0);
                if spec.angle_limits[0] < spec.angle_limits[1] {
                    limits = spec.angle_limits;
                }
            }
            let s_max = speed_lim * dt;
            let eval_single_servo = |sp: f64, tg: f64, load_override: Option<(usize, f64)>| -> f64 {
                let mut load = 0.0;
                for &ti in &act_to_tendons[aid] {
                    let tspec = &world.graph.tendons[ti];
                    let lever = tendon_lever_arm(tspec.drive_mode, sp);
                    let cap_mt = tspec.capstan_mu_theta.clamp(0.0, 0.6);
                    let ten = match load_override {
                        Some((oti, v)) if oti == ti => v,
                        _ => tape.act_k.tendons[ti].tension,
                    };
                    load += ten * lever * cap_mt.exp();
                }
                let raw_err = tg - sp;
                let eff_err = raw_err.signum() * (raw_err.abs() - deadband).max(0.0);
                let mut inc = eff_err.clamp(-s_max, s_max);
                if inc > 0.0 && torque_lim > 0.0 {
                    inc *= (1.0 - load / torque_lim).clamp(0.0, 1.0);
                }
                let next_pos = (sp + inc).clamp(limits[0], limits[1]);
                let next_vel = (next_pos - sp) / dt;
                bar_servo_pos_mid[aid] * next_pos + bar_servo_vel_mid[aid] * next_vel
            };

            let sp0 = tape.act_k.tendon_servo_pos[aid];
            let tg0 = tape.act_k.tendon_servo_target[aid];
            bar_servo_pos_prev[aid] += (eval_single_servo(sp0 + eps_sv, tg0, None)
                - eval_single_servo(sp0 - eps_sv, tg0, None))
                / (2.0 * eps_sv);
            bar_tendon_tgt[aid] += (eval_single_servo(sp0, tg0 + eps_sv, None)
                - eval_single_servo(sp0, tg0 - eps_sv, None))
                / (2.0 * eps_sv);
            for &ti in &act_to_tendons[aid] {
                let ten0 = tape.act_k.tendons[ti].tension;
                bar_tendon_tension_prev[ti] +=
                    (eval_single_servo(sp0, tg0, Some((ti, ten0 + eps_sv)))
                        - eval_single_servo(sp0, tg0, Some((ti, ten0 - eps_sv))))
                        / (2.0 * eps_sv);
            }
        }

        // Pack control gradients
        let n_u = tape.controls_k.len();
        if grad_controls[k].len() < n_u {
            grad_controls[k].resize(n_u, 0.0);
        }
        let split = nt_packed.min(n_u);
        for (slot, &aid) in world.tendon_actuator_ids[..split].iter().enumerate() {
            grad_controls[k][slot] += bar_tendon_tgt[aid];
        }
        if n_u > nt_packed {
            let j_cnt = nj_packed.min(n_u - nt_packed);
            for (slot, &aid) in world.joint_actuator_ids[..j_cnt].iter().enumerate() {
                grad_controls[k][nt_packed + slot] += bar_joint_tgt[aid];
            }
        }

        // C7. Physical parameter VJPs across all 14 DiffParamKind variants
        for (pi, spec) in params.iter().enumerate() {
            let g_raw = match spec.kind {
                DiffParamKind::BeamYoungsModulus => {
                    let ids = resolve_rom_targets(&spec.target_ids, world.edges.len());
                    let mut acc = 0.0;
                    let eps_rel = 1e-6;
                    for eid in ids {
                        let edge = &world.edges[eid];
                        if edge.body_b.is_none() {
                            continue;
                        }
                        let bb = edge.body_b.unwrap();
                        let e_cur = world.graph.beams[edge.beam_id].material.youngs_modulus;
                        if e_cur <= 0.0 {
                            continue;
                        }
                        let ba = edge.body_a;
                        let mut p_plus = (*world.prototypes[edge.proto_id]).clone();
                        let mut p_minus = p_plus.clone();
                        scale_beam_prototype(&mut p_plus, 1.0 + eps_rel);
                        scale_beam_prototype(&mut p_minus, 1.0 - eps_rel);
                        let fp = eval_generic_edge_and_bow_scalar(
                            world, edge, &p_plus, &world.materials,
                            tape.poses_k[ba], tape.poses_k[bb], tape.vels_k[ba], tape.vels_k[bb],
                            tape.v_next[ba], tape.v_next[bb], lambda[ba], lambda[bb], ss, dt, false,
                        );
                        let fm = eval_generic_edge_and_bow_scalar(
                            world, edge, &p_minus, &world.materials,
                            tape.poses_k[ba], tape.poses_k[bb], tape.vels_k[ba], tape.vels_k[bb],
                            tape.v_next[ba], tape.v_next[bb], lambda[ba], lambda[bb], ss, dt, false,
                        );
                        acc += (fp - fm) / (2.0 * eps_rel * e_cur);
                    }
                    acc
                }
                DiffParamKind::BeamDampingBeta | DiffParamKind::RayleighBeta => {
                    let mut acc = 0.0;
                    for edge in &world.edges {
                        let Some(bb) = edge.body_b else {
                            continue;
                        };
                        let ba = edge.body_a;
                        let proto = &world.prototypes[edge.proto_id];
                        let (u6, r_mid, p_mid) = edge.kinematics(tape.poses_k[ba], tape.poses_k[bb]);
                        let u_c = clamp_strip_u6(u6);
                        let k_loc_std = if world.config.include_nonlinear_hessian {
                            let (_, _, hn) = eval_1strip_nl_energy_grad_hess(u_c, &proto.coef_nl);
                            apply_s_flip((proto.k0_u + hn).symmetrize()).project_spd(1e-6)
                        } else {
                            proto.k0_std
                        };
                        let r0 = p_mid - tape.poses_k[ba].pos;
                        let r1 = p_mid - tape.poses_k[bb].pos;
                        let r_t = r_mid.transpose();
                        let dv_vn_lin = (tape.v_next[bb].lin() + tape.v_next[bb].ang().cross(r1))
                            - (tape.v_next[ba].lin() + tape.v_next[ba].ang().cross(r0));
                        let dv_vn_ang = tape.v_next[bb].ang() - tape.v_next[ba].ang();
                        let vn_loc = Vec6::from_parts(r_t.mul_vec(dv_vn_lin), r_t.mul_vec(dv_vn_ang));

                        let dv_l_lin = (lambda[bb].lin() + lambda[bb].ang().cross(r1))
                            - (lambda[ba].lin() + lambda[ba].ang().cross(r0));
                        let dv_l_ang = lambda[bb].ang() - lambda[ba].ang();
                        let l_loc = Vec6::from_parts(r_t.mul_vec(dv_l_lin), r_t.mul_vec(dv_l_ang));
                        acc -= dt * ss * l_loc.dot(k_loc_std.mul_vec(vn_loc));
                    }
                    acc
                }
                DiffParamKind::RayleighAlpha => {
                    let mut acc = 0.0;
                    for b in 0..nb {
                        if world.graph.bodies[b].is_fixed {
                            continue;
                        }
                        let mb = world.body_masses[b] * ms;
                        let ib_w = if world.config.world_fixed_inertia {
                            world.body_inertias[b] * ms
                        } else {
                            let r = tape.poses_k[b].rot.to_mat3();
                            r.mul_mat(world.body_inertias[b] * ms).mul_mat(r.transpose())
                        };
                        acc -= dt
                            * (mb * lambda[b].lin().dot(tape.v_next[b].lin())
                                + lambda[b].ang().dot(ib_w.mul_vec(tape.v_next[b].ang())));
                    }
                    acc
                }
                DiffParamKind::BodyMass => {
                    let ids = resolve_rom_targets(&spec.target_ids, nb);
                    let mut acc = 0.0;
                    let g = world.graph.gravity;
                    let has_ten_sri = world.graph.tendons.iter().any(|t| t.solref_imp.is_some());
                    let has_jnt_sri = world.graph.joints.iter().any(|j| j.solref_imp.is_some());
                    for bid in ids {
                        if world.graph.bodies[bid].is_fixed {
                            continue;
                        }
                        let cur_m = world.body_masses[bid].max(1e-9);
                        let i_unit = if world.config.world_fixed_inertia {
                            world.body_inertias[bid] * (1.0 / cur_m)
                        } else {
                            let r = tape.poses_k[bid].rot.to_mat3();
                            r.mul_mat(world.body_inertias[bid] * (1.0 / cur_m))
                                .mul_mat(r.transpose())
                        };
                        let gyro_unit = if world.config.world_fixed_inertia {
                            Vec3::ZERO
                        } else {
                            tape.vels_k[bid].ang().cross(i_unit.mul_vec(tape.vels_k[bid].ang()))
                        };
                        let d_lin =
                            tape.vels_k[bid].lin() + dt * g - ray_diag * tape.v_next[bid].lin();
                        let d_ang = i_unit
                            .mul_vec(tape.vels_k[bid].ang() - ray_diag * tape.v_next[bid].ang())
                            - dt * gyro_unit;
                        acc += ms * (lambda[bid].lin().dot(d_lin) + lambda[bid].ang().dot(d_ang));

                        // SolRefImp mass sensitivity on Rigid sites & actuation
                        let m_cur = world.graph.bodies[bid].mass;
                        let eps_m = 1e-5 * m_cur.abs().max(1e-3);
                        let mp = (world.body_masses[bid] + eps_m) * ms;
                        let mm = (world.body_masses[bid] - eps_m).max(1e-6) * ms;
                        let denom_m = ((world.body_masses[bid] + eps_m)
                            - (world.body_masses[bid] - eps_m).max(1e-6))
                        .max(1e-12);

                        for (si, site) in world.graph.contact_sites.iter().enumerate() {
                            if site.solref_imp.is_none() {
                                continue;
                            }
                            if let ContactAttachment::RigidBody { body_id } = site.attachment {
                                if body_id == bid {
                                    let fp = eval_arpc_site_scalar(
                                        world.sdf.as_ref(), &world.materials, world.config.implicit_contact,
                                        site, tape.poses_k[bid], tape.vels_k[bid], tape.contact_states_k[si],
                                        tape.v_next[bid], lambda[bid], bar_c_spin[si], bar_c_mem[si],
                                        bar_c_play[si], bar_c_sink[si], mp, dt,
                                    );
                                    let fm = eval_arpc_site_scalar(
                                        world.sdf.as_ref(), &world.materials, world.config.implicit_contact,
                                        site, tape.poses_k[bid], tape.vels_k[bid], tape.contact_states_k[si],
                                        tape.v_next[bid], lambda[bid], bar_c_spin[si], bar_c_mem[si],
                                        bar_c_play[si], bar_c_sink[si], mm, dt,
                                    );
                                    acc += (fp - fm) / denom_m;
                                }
                            }
                        }

                        if has_ten_sri || has_jnt_sri {
                            let eval_bm = |m_eff: f64| -> f64 {
                                let mut bms = body_masses.clone();
                                bms[bid].0 = m_eff;
                                let mut sa = tape.act_after_servo.clone();
                                let ev = evaluate_actuation_with_masses(
                                    nb,
                                    &world.graph.tendons,
                                    &world.graph.joints,
                                    &world.rest_poses,
                                    &tape.poses_k,
                                    &tape.vels_k,
                                    &mut sa,
                                    imp_k,
                                    imp_c,
                                    false,
                                    true,
                                    true,
                                    Some(&bms),
                                    dt,
                                );
                                let mut s = 0.0;
                                for (ti, tspec) in world.graph.tendons.iter().enumerate() {
                                    s += bar_tendon_tension[ti] * sa.tendons[ti].tension;
                                    if tspec.stick_slip_enabled {
                                        for (&b, &v) in bar_seg_tensions[ti]
                                            .iter()
                                            .zip(sa.tendons[ti].segment_tensions.iter())
                                        {
                                            s += b * v;
                                        }
                                        for (&b, &v) in bar_prev_seg_lens[ti]
                                            .iter()
                                            .zip(sa.tendons[ti].prev_segment_lengths.iter())
                                        {
                                            s += b * v;
                                        }
                                    }
                                }
                                for b in 0..nb {
                                    s += dt * lambda[b].dot(ev.body_wrenches[b]);
                                }
                                if world.config.implicit_contact {
                                    for &(iba, ibb, ref blk) in &ev.implicit_blocks {
                                        s -= lambda[iba].dot(blk.mul_vec(tape.v_next[ibb]));
                                    }
                                }
                                s
                            };
                            acc += (eval_bm(mp) - eval_bm(mm)) / denom_m;
                        }
                    }
                    acc
                }
                DiffParamKind::TendonStiffness => {
                    let ids = resolve_rom_targets(&spec.target_ids, world.graph.tendons.len());
                    let mut acc = 0.0;
                    for ti in ids {
                        let tspec = &world.graph.tendons[ti];
                        let k_cur = tspec.stiffness;
                        let eps_p = 1e-4 * k_cur.abs().max(1.0);
                        let mut uniq: Vec<usize> =
                            tspec.waypoints.iter().map(|w| w.body_id).collect();
                        uniq.sort_unstable();
                        uniq.dedup();
                        let eval_t = |k_val: f64| -> f64 {
                            let mut ts_mod = tspec.clone();
                            ts_mod.stiffness = k_val;
                            let mut sa = ActuationState {
                                tendon_servo_pos: tape.act_after_servo.tendon_servo_pos.clone(),
                                tendon_servo_target: tape.act_after_servo.tendon_servo_target.clone(),
                                tendon_servo_vel: tape.act_after_servo.tendon_servo_vel.clone(),
                                tendons: vec![tape.act_after_servo.tendons[ti].clone()],
                                joint_targets: Vec::new(),
                                last_joint_torque: Vec::new(),
                                last_joint_torque_cap: Vec::new(),
                            };
                            let ev = evaluate_actuation_with_masses(
                                nb,
                                std::slice::from_ref(&ts_mod),
                                &[],
                                &world.rest_poses,
                                &tape.poses_k,
                                &tape.vels_k,
                                &mut sa,
                                imp_k,
                                imp_c,
                                false,
                                true,
                                true,
                                Some(&body_masses),
                                dt,
                            );
                            let mut s = bar_tendon_tension[ti] * sa.tendons[0].tension;
                            if ts_mod.stick_slip_enabled {
                                for (&b, &v) in bar_seg_tensions[ti]
                                    .iter()
                                    .zip(sa.tendons[0].segment_tensions.iter())
                                {
                                    s += b * v;
                                }
                                for (&b, &v) in bar_prev_seg_lens[ti]
                                    .iter()
                                    .zip(sa.tendons[0].prev_segment_lengths.iter())
                                {
                                    s += b * v;
                                }
                            }
                            for &bi in &uniq {
                                s += dt * lambda[bi].dot(ev.body_wrenches[bi]);
                            }
                            s
                        };
                        let k_p = k_cur + eps_p;
                        let k_m = (k_cur - eps_p).max(0.0);
                        acc += (eval_t(k_p) - eval_t(k_m)) / (k_p - k_m).max(1e-12);
                    }
                    acc
                }
                DiffParamKind::JointKp | DiffParamKind::JointKd => {
                    let ids = resolve_rom_targets(&spec.target_ids, world.graph.joints.len());
                    let mut acc = 0.0;
                    for ji in ids {
                        let jspec = &world.graph.joints[ji];
                        let ba = jspec.body_a;
                        let bb = jspec.body_b;
                        let cur_v = if spec.kind == DiffParamKind::JointKp {
                            jspec.kp
                        } else {
                            jspec.kd
                        };
                        let eps_p = 1e-5 * cur_v.abs().max(1e-2);
                        let vp = cur_v + eps_p;
                        let vm = (cur_v - eps_p).max(0.0);
                        let denom = (vp - vm).max(1e-12);
                        let mut jp = jspec.clone();
                        let mut jm = jspec.clone();
                        if spec.kind == DiffParamKind::JointKp {
                            jp.kp = vp;
                            jm.kp = vm;
                        } else {
                            jp.kd = vp;
                            jm.kd = vm;
                        }
                        let mut eval_j = |js_m: &fg_ir::JointEdgeSpec| -> f64 {
                            let ev = evaluate_actuation_with_masses(
                                nb,
                                &[],
                                std::slice::from_ref(js_m),
                                &world.rest_poses,
                                &tape.poses_k,
                                &tape.vels_k,
                                &mut single_act,
                                imp_k,
                                imp_c,
                                false,
                                false,
                                true,
                                Some(&body_masses),
                                dt,
                            );
                            let mut s = dt
                                * (lambda[ba].dot(ev.body_wrenches[ba])
                                    + lambda[bb].dot(ev.body_wrenches[bb]));
                            if world.config.implicit_contact {
                                for &(iba, ibb, ref blk) in &ev.implicit_blocks {
                                    s -= lambda[iba].dot(blk.mul_vec(tape.v_next[ibb]));
                                }
                            }
                            s
                        };
                        acc += (eval_j(&jp) - eval_j(&jm)) / denom;
                    }
                    acc
                }
                DiffParamKind::ContactMuFwd
                | DiffParamKind::ContactMuRev
                | DiffParamKind::ClutchDragNm
                | DiffParamKind::RollingResistance => {
                    let ids = resolve_rom_targets(&spec.target_ids, n_sites);
                    let mut acc = 0.0;
                    for si in ids {
                        let site = &world.graph.contact_sites[si];
                        let ContactAttachment::RigidBody { body_id } = site.attachment else {
                            continue;
                        };
                        if body_id >= nb {
                            continue;
                        }
                        let eff_m = world.body_masses[body_id] * ms;
                        let mut handled_via_mat = false;
                        let cur_v = match spec.kind {
                            DiffParamKind::ContactMuFwd => match site.mode {
                                ContactMode::RatchetWheel { mu_fwd, .. }
                                | ContactMode::AnisotropicScale { mu_fwd, .. } => Some(mu_fwd),
                                ContactMode::IsotropicPad { mu, .. } => {
                                    if mu > 0.0 {
                                        Some(mu)
                                    } else {
                                        handled_via_mat = true;
                                        Some(world.materials.get(site.material_profile_id).mu)
                                    }
                                }
                            },
                            DiffParamKind::ContactMuRev => match site.mode {
                                ContactMode::AnisotropicScale { mu_rev, .. } => Some(mu_rev),
                                _ => None,
                            },
                            DiffParamKind::ClutchDragNm => match site.mode {
                                ContactMode::RatchetWheel { clutch_drag_nm, .. } => {
                                    Some(clutch_drag_nm)
                                }
                                _ => None,
                            },
                            DiffParamKind::RollingResistance => match site.mode {
                                ContactMode::RatchetWheel {
                                    rolling_resistance, ..
                                } => Some(rolling_resistance),
                                _ => None,
                            },
                            _ => None,
                        };
                        let Some(c_val) = cur_v else {
                            continue;
                        };
                        let eps_p = match spec.kind {
                            DiffParamKind::ClutchDragNm => 1e-6_f64.max(1e-4 * c_val.abs()),
                            _ => 1e-6_f64.max(1e-5 * c_val.abs()),
                        };
                        let vp = c_val + eps_p;
                        let vm = (c_val - eps_p).max(0.0);
                        let hp = vp - c_val;
                        let hm = c_val - vm;
                        let (f0, r0) = eval_arpc_site_scalar_with_regime(
                            world.sdf.as_ref(), &world.materials, world.config.implicit_contact,
                            site, tape.poses_k[body_id], tape.vels_k[body_id], tape.contact_states_k[si],
                            tape.v_next[body_id], lambda[body_id], bar_c_spin[si], bar_c_mem[si],
                            bar_c_play[si], bar_c_sink[si], eff_m, dt,
                        );
                        if handled_via_mat {
                            let mut mats_p = world.materials.clone();
                            let mut mats_m = world.materials.clone();
                            if let Some(m) = mats_p.get_mut(site.material_profile_id) {
                                m.mu = vp;
                            }
                            if let Some(m) = mats_m.get_mut(site.material_profile_id) {
                                m.mu = vm;
                            }
                            let (fp, rp) = eval_arpc_site_scalar_with_regime(
                                world.sdf.as_ref(), &mats_p, world.config.implicit_contact,
                                site, tape.poses_k[body_id], tape.vels_k[body_id], tape.contact_states_k[si],
                                tape.v_next[body_id], lambda[body_id], bar_c_spin[si], bar_c_mem[si],
                                bar_c_play[si], bar_c_sink[si], eff_m, dt,
                            );
                            let (fm, rm) = eval_arpc_site_scalar_with_regime(
                                world.sdf.as_ref(), &mats_m, world.config.implicit_contact,
                                site, tape.poses_k[body_id], tape.vels_k[body_id], tape.contact_states_k[si],
                                tape.v_next[body_id], lambda[body_id], bar_c_spin[si], bar_c_mem[si],
                                bar_c_play[si], bar_c_sink[si], eff_m, dt,
                            );
                            acc += arpc_regime_fd(f0, r0, fp, rp, hp, fm, rm, hm);
                        } else {
                            let mut site_p = site.clone();
                            let mut site_m = site.clone();
                            let patch = |s_mut: &mut ContactSiteSpec, val: f64| match (spec.kind, &mut s_mut.mode) {
                                (
                                    DiffParamKind::ContactMuFwd,
                                    ContactMode::RatchetWheel { ref mut mu_fwd, .. }
                                    | ContactMode::AnisotropicScale { ref mut mu_fwd, .. },
                                ) => *mu_fwd = val,
                                (
                                    DiffParamKind::ContactMuFwd,
                                    ContactMode::IsotropicPad { ref mut mu, .. },
                                ) => *mu = val,
                                (
                                    DiffParamKind::ContactMuRev,
                                    ContactMode::AnisotropicScale { ref mut mu_rev, .. },
                                ) => *mu_rev = val,
                                (
                                    DiffParamKind::ClutchDragNm,
                                    ContactMode::RatchetWheel {
                                        ref mut clutch_drag_nm, ..
                                    },
                                ) => *clutch_drag_nm = val,
                                (
                                    DiffParamKind::RollingResistance,
                                    ContactMode::RatchetWheel {
                                        ref mut rolling_resistance,
                                        ..
                                    },
                                ) => *rolling_resistance = val,
                                _ => {}
                            };
                            patch(&mut site_p, vp);
                            patch(&mut site_m, vm);
                            let (fp, rp) = eval_arpc_site_scalar_with_regime(
                                world.sdf.as_ref(), &world.materials, world.config.implicit_contact,
                                &site_p, tape.poses_k[body_id], tape.vels_k[body_id], tape.contact_states_k[si],
                                tape.v_next[body_id], lambda[body_id], bar_c_spin[si], bar_c_mem[si],
                                bar_c_play[si], bar_c_sink[si], eff_m, dt,
                            );
                            let (fm, rm) = eval_arpc_site_scalar_with_regime(
                                world.sdf.as_ref(), &world.materials, world.config.implicit_contact,
                                &site_m, tape.poses_k[body_id], tape.vels_k[body_id], tape.contact_states_k[si],
                                tape.v_next[body_id], lambda[body_id], bar_c_spin[si], bar_c_mem[si],
                                bar_c_play[si], bar_c_sink[si], eff_m, dt,
                            );
                            acc += arpc_regime_fd(f0, r0, fp, rp, hp, fm, rm, hm);
                        }
                    }
                    acc
                }
                DiffParamKind::ContactStiffness | DiffParamKind::WallStiffness => {
                    let mat_ids: Vec<usize> = if spec.target_ids.is_empty() {
                        (0..world.materials.len()).collect()
                    } else {
                        let mut mids: Vec<usize> = spec
                            .target_ids
                            .iter()
                            .filter_map(|&si| {
                                world
                                    .graph
                                    .contact_sites
                                    .get(si)
                                    .map(|s| s.material_profile_id)
                            })
                            .collect();
                        mids.sort_unstable();
                        mids.dedup();
                        mids
                    };
                    let mut acc = 0.0;
                    for mid in mat_ids {
                        let cur_v = if spec.kind == DiffParamKind::WallStiffness {
                            world.materials.get(mid).wall_stiffness
                        } else {
                            match world.materials.get(mid).normal_model {
                                NormalContactModel::KelvinVoigt { kn, .. } => kn,
                                NormalContactModel::HuntCrossleyBekker { hc_k, .. } => hc_k,
                            }
                        };
                        let eps_p = 1e-4 * cur_v.abs().max(1.0);
                        let vp = cur_v + eps_p;
                        let vm = (cur_v - eps_p).max(0.0);
                        let denom = (vp - vm).max(1e-12);
                        let mut mats_p = world.materials.clone();
                        let mut mats_m = world.materials.clone();
                        if let (Some(mp), Some(mm)) = (mats_p.get_mut(mid), mats_m.get_mut(mid)) {
                            if spec.kind == DiffParamKind::WallStiffness {
                                mp.wall_stiffness = vp;
                                mm.wall_stiffness = vm;
                            } else {
                                match &mut mp.normal_model {
                                    NormalContactModel::KelvinVoigt { kn, .. } => *kn = vp,
                                    NormalContactModel::HuntCrossleyBekker { hc_k, .. } => *hc_k = vp,
                                }
                                match &mut mm.normal_model {
                                    NormalContactModel::KelvinVoigt { kn, .. } => *kn = vm,
                                    NormalContactModel::HuntCrossleyBekker { hc_k, .. } => *hc_k = vm,
                                }
                            }
                        }
                        let eval_with_mats = |mats: &MaterialLibrary| -> f64 {
                            let mut s = 0.0;
                            for (si, site) in world.graph.contact_sites.iter().enumerate() {
                                match site.attachment {
                                    ContactAttachment::RigidBody { body_id } if body_id < nb => {
                                        s += eval_arpc_site_scalar(
                                            world.sdf.as_ref(), mats, world.config.implicit_contact,
                                            site, tape.poses_k[body_id], tape.vels_k[body_id],
                                            tape.contact_states_k[si], tape.v_next[body_id],
                                            lambda[body_id], bar_c_spin[si], bar_c_mem[si],
                                            bar_c_play[si], bar_c_sink[si],
                                            world.body_masses[body_id] * ms, dt,
                                        );
                                    }
                                    ContactAttachment::BeamInteriorNode {
                                        beam_id,
                                        node_local_idx,
                                    } if beam_id < world.edges.len() => {
                                        let edge = &world.edges[beam_id];
                                        let ba = edge.body_a;
                                        let p0 = tape.poses_k[ba];
                                        let p1 = edge.body_b.map_or(p0, |bb| tape.poses_k[bb]);
                                        let v0 = tape.vels_k[ba];
                                        let v1 = edge.body_b.map_or(Vec6::ZERO, |bb| tape.vels_k[bb]);
                                        let vn0 = tape.v_next[ba];
                                        let vn1 = edge.body_b.map_or(Vec6::ZERO, |bb| tape.v_next[bb]);
                                        let l0 = lambda[ba];
                                        let l1 = edge.body_b.map_or(Vec6::ZERO, |bb| lambda[bb]);
                                        s += eval_beam_int_site_scalar(
                                            world, edge, world.graph.beams[beam_id].n_elements,
                                            node_local_idx, site.radius, mats,
                                            p0, p1, v0, v1, vn0, vn1, l0, l1, dt,
                                        );
                                    }
                                    _ => {}
                                }
                            }
                            if world.config.plate_shell_contact {
                                for b in 0..nb {
                                    let rad = world.graph.bodies[b].collision_radius;
                                    if rad > 0.0 {
                                        let ev = eval_sdf_surface_contact(
                                            tape.poses_k[b].pos, tape.vels_k[b].lin(),
                                            rad, world.sdf.as_ref(), mats, dt,
                                            world.config.implicit_contact, 1.0,
                                        );
                                        if ev.active {
                                            s += dt * lambda[b].lin().dot(ev.force_world);
                                            if world.config.implicit_contact {
                                                s -= lambda[b].lin().dot(ev.k_tan_3x3.mul_vec(tape.v_next[b].lin()));
                                            }
                                        }
                                    }
                                }
                            }
                            if tape.bow_was_active && world.config.strip_bow_contact {
                                for edge in &world.edges {
                                    let Some(bb) = edge.body_b else {
                                        continue;
                                    };
                                    if edge.bow_contact_radius.is_none() {
                                        continue;
                                    }
                                    let ba = edge.body_a;
                                    let proto = &world.prototypes[edge.proto_id];
                                    let (u6, r_mid, p_mid) = edge.kinematics(tape.poses_k[ba], tape.poses_k[bb]);
                                    let u_c = clamp_strip_u6(u6);
                                    if let Some(bow_rad) = edge.bow_contact_radius {
                                        let pts = proto.bow_world_points(u_c, r_mid, p_mid);
                                        const W0_ARR: [f64; 3] = [0.75, 0.50, 0.25];
                                        let imp_bp = world.config.implicit_contact;
                                        for bp in 0..3 {
                                            let p_bp = pts[bp];
                                            if world.sdf.query(p_bp).phi < bow_rad {
                                                let w0 = W0_ARR[bp];
                                                let w1 = 1.0 - w0;
                                                let r0p = p_bp - tape.poses_k[ba].pos;
                                                let r1p = p_bp - tape.poses_k[bb].pos;
                                                let v_bp = w0 * (tape.vels_k[ba].lin() + tape.vels_k[ba].ang().cross(r0p))
                                                    + w1 * (tape.vels_k[bb].lin() + tape.vels_k[bb].ang().cross(r1p));
                                                let ev_bp = eval_calibrated_bow_point(
                                                    p_bp, v_bp, bow_rad, bp, world.sdf.as_ref(), mats, dt, imp_bp,
                                                );
                                                if ev_bp.active {
                                                    let f_bp = ev_bp.force_world;
                                                    s += lambda[ba].dot(Vec6::from_parts(w0 * dt * f_bp, w0 * dt * r0p.cross(f_bp)))
                                                        + lambda[bb].dot(Vec6::from_parts(w1 * dt * f_bp, w1 * dt * r1p.cross(f_bp)));
                                                    if imp_bp && ev_bp.k_tan_3x3.trace() > 0.0 {
                                                        let vn_bp = w0 * (tape.v_next[ba].lin() + tape.v_next[ba].ang().cross(r0p))
                                                            + w1 * (tape.v_next[bb].lin() + tape.v_next[bb].ang().cross(r1p));
                                                        let l_bp = w0 * (lambda[ba].lin() + lambda[ba].ang().cross(r0p))
                                                            + w1 * (lambda[bb].lin() + lambda[bb].ang().cross(r1p));
                                                        s -= l_bp.dot(ev_bp.k_tan_3x3.mul_vec(vn_bp));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            s
                        };
                        acc += (eval_with_mats(&mats_p) - eval_with_mats(&mats_m)) / denom;
                    }
                    acc
                }
            };
            grad_params[pi] += g_raw * spec.scale;
        }

        bar_x = bar_x_prev;
        bar_v = bar_v_prev;
        bar_servo_pos = bar_servo_pos_prev;
        bar_tendon_tension = bar_tendon_tension_prev;
        bar_seg_tensions = bar_seg_tensions_prev;
        bar_prev_seg_lens = bar_prev_seg_lens_prev;
        bar_c_spin = bar_c_spin_prev;
        bar_c_mem = bar_c_mem_prev;
        bar_c_play = bar_c_play_prev;
        bar_c_sink = bar_c_sink_prev;
    }

    let backward_ms = t_bwd.elapsed().as_secs_f64() * 1000.0;
    drop(guard);

    Ok(RomAdjointResult {
        loss: total_loss,
        grad_controls,
        grad_params,
        grad_init_poses: bar_x,
        grad_init_vels: bar_v,
        trajectory_poses: traj_poses,
        forward_ms,
        backward_ms,
    })
}

#[inline]
fn ip_mul_row(m: &Mat3, v: &Vec3, row: usize) -> f64 {
    m.0[row][0] * v.0[0] + m.0[row][1] * v.0[1] + m.0[row][2] * v.0[2]
}

fn default_diff_bounds(kind: DiffParamKind) -> (f64, f64) {
    match kind {
        DiffParamKind::BeamYoungsModulus => (1e4, 1e12),
        DiffParamKind::BeamDampingBeta | DiffParamKind::RayleighBeta | DiffParamKind::RayleighAlpha => (0.0, 10.0),
        DiffParamKind::ContactMuFwd | DiffParamKind::ContactMuRev => (0.0, 5.0),
        DiffParamKind::RollingResistance => (0.0, 2.0),
        DiffParamKind::ClutchDragNm => (0.0, 1.0),
        DiffParamKind::ContactStiffness | DiffParamKind::WallStiffness | DiffParamKind::TendonStiffness => (1.0, 1e8),
        DiffParamKind::JointKp | DiffParamKind::JointKd => (0.0, 1e6),
        DiffParamKind::BodyMass => (1e-4, 1e4),
    }
}

/// Online system identification for arbitrary-topology [`GenericRomWorld`] robots over any subset of
/// the 14 [`DiffParamKind`] physical parameters.
pub fn generic_rom_online_sysid<L: TrajectoryLoss>(
    world: &mut GenericRomWorld,
    controls: &[Vec<f64>],
    dt: f64,
    loss_fn: &L,
    params: &[DiffParamSpec],
    cfg: &RomSysIdConfig,
) -> Result<RomSysIdResult, SolverError> {
    let t0 = Instant::now();
    let n_p = params.len();
    let init_world = world.clone();
    let init_vals: Vec<f64> = params
        .iter()
        .map(|p| get_generic_rom_diff_param(world, p))
        .collect();
    let bounds: Vec<(f64, f64)> = params
        .iter()
        .map(|p| {
            p.bounds
                .map_or_else(|| default_diff_bounds(p.kind), |[a, b]| (a.min(b), a.max(b)))
        })
        .collect();
    let mut vals: Vec<f64> = init_vals
        .iter()
        .enumerate()
        .map(|(i, &v)| v.clamp(bounds[i].0, bounds[i].1))
        .collect();

    let refs: Vec<f64> = init_vals
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let (lo, hi) = bounds[i];
            v.abs()
                .max(0.5 * (lo.abs() + hi.abs()).min(1.0))
                .max(1e-4)
        })
        .collect();
    let mut scaled_params = params.to_vec();
    for i in 0..n_p {
        scaled_params[i].scale = refs[i];
    }

    let mut m_adam = vec![0.0; n_p];
    let mut v_adam = vec![0.0; n_p];
    let beta1 = 0.85_f64;
    let beta2 = 0.99_f64;
    let eps_adam = 1e-8;

    let mut best_loss = f64::INFINITY;
    let mut best_vals = vals.clone();
    let mut initial_loss = 0.0;
    let mut iters_done = 0usize;

    for iter in 0..cfg.max_iters {
        let mut adj_opt = None;
        for bt in 0..4 {
            *world = init_world.clone();
            for (i, sp) in params.iter().enumerate() {
                set_generic_rom_diff_param(world, sp, vals[i], true);
            }
            match compute_generic_rom_adjoint(world, controls, dt, loss_fn, &scaled_params) {
                Ok(a) if a.loss.is_finite()
                    && (iter == 0 || !best_loss.is_finite() || a.loss <= best_loss * 8.0) =>
                {
                    adj_opt = Some(a);
                    break;
                }
                Err(e) if iter == 0 => {
                    *world = init_world;
                    return Err(e);
                }
                _ => {
                    if iter == 0 || bt == 3 {
                        break;
                    }
                    for i in 0..n_p {
                        vals[i] = 0.5 * (vals[i] + best_vals[i]);
                        m_adam[i] *= 0.5;
                    }
                }
            }
        }
        let Some(adj) = adj_opt else {
            if iter == 0 {
                *world = init_world;
                return Err(SolverError::NonFiniteState);
            }
            break;
        };

        if iter == 0 {
            initial_loss = adj.loss;
        }
        if adj.loss < best_loss {
            best_loss = adj.loss;
            best_vals.clone_from(&vals);
        }
        iters_done = iter + 1;

        let proj_grad_sq: f64 = adj
            .grad_params
            .iter()
            .enumerate()
            .map(|(i, &g)| {
                let (lo, hi) = bounds[i];
                if (vals[i] <= lo + 1e-12 && g > 0.0) || (vals[i] >= hi - 1e-12 && g < 0.0) {
                    0.0
                } else {
                    g
                }
            })
            .map(|pg| pg * pg)
            .sum();
        if proj_grad_sq.sqrt() < cfg.grad_tol
            || (initial_loss > 0.0 && best_loss / initial_loss < cfg.rel_loss_tol)
        {
            break;
        }

        let t_step = (iter + 1) as f64;
        let b1_corr = 1.0 - beta1.powf(t_step);
        let b2_corr = 1.0 - beta2.powf(t_step);
        for i in 0..n_p {
            let g = if adj.grad_params[i].is_finite() {
                adj.grad_params[i]
            } else {
                0.0
            };
            m_adam[i] = beta1 * m_adam[i] + (1.0 - beta1) * g;
            v_adam[i] = beta2 * v_adam[i] + (1.0 - beta2) * g * g;
            let m_hat = m_adam[i] / b1_corr;
            let v_hat = v_adam[i] / b2_corr;
            let step_rel = cfg.lr * m_hat / (v_hat.sqrt() + eps_adam);
            let (lo, hi) = bounds[i];
            vals[i] = (vals[i] - step_rel * refs[i]).clamp(lo, hi);
        }
    }

    *world = init_world;
    for (i, sp) in params.iter().enumerate() {
        set_generic_rom_diff_param(world, sp, best_vals[i], true);
    }

    Ok(RomSysIdResult {
        param_names: params.iter().map(|p| p.name.clone()).collect(),
        initial_values: init_vals,
        recovered_values: best_vals,
        initial_loss,
        final_loss: best_loss,
        iterations: iters_done,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}
