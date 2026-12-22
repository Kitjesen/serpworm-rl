//! Matrix-Free Implicit Newton-PCG MLS-MPM Solver (`SolverImplicitMPM`) for FlexGraph-Newton v5.
//!
//! Provides:
//! - [`ImplicitMpmConfig`]: solver discretization, Newton/PCG iteration caps, friction, and
//!   ground/rigid-coupling controls.
//! - [`ImplicitMpmSolverRs`]: pure-Rust FP64 sparse quadratic B-spline APIC MLS-MPM solver
//!   implementing [`PhysicsSolver`]. Supports CFL > 4 via matrix-free Newton-PCG implicit grid
//!   velocity solves over all five [`MpmMaterialKind`] constitutive models (`DruckerPrager`,
//!   `Snow`, `VonMises`, `Fluid`, `Corotated`), plus exact momentum-conserving equal-and-opposite
//!   two-way rigid-body impulse coupling against [`NpShape`] colliders (`Sphere`, `Box`, `Capsule`,
//!   `Cylinder`).
//! - [`RustImplicitMpmGpu`]: zero-`nvcc` NVRTC GPU runner executing the standalone strict-IEEE
//!   CUDA C++ kernels in `kernels/newton_implicit_mpm.cu` with 64-bit grid/particle indexing.

use crate::mpm_materials::{eval_mpm_stress_return, MpmMaterialCfg, MpmMaterialKind};
use crate::newton_arch::{
    make_vec6, vec6_lin_ang, NewtonControl, NewtonModel, NewtonState, NewtonStepStats,
    PhysicsSolver,
};
use crate::nvrtc_driver::{CudaDeviceBuf, CudaFunction, CudaModule, NvrtcCudaRuntime};
use fg_contact::narrowphase::NpShape;
use fg_contact::pipeline::ContactsBuffer;
use fg_math::{Mat3, Se3, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

/// Standalone strict-IEEE CUDA source for `SolverImplicitMPM`.
pub const NEWTON_IMPLICIT_MPM_SRC: &str = include_str!("../kernels/newton_implicit_mpm.cu");

const GPU_BLOCK_THREADS: u32 = 256;
const EPS_MASS: f64 = 1e-18;
const EPS_SAFE: f64 = 1e-12;
const EPS_PCG: f64 = 1e-30;
const GROUND_TOL: f64 = 1e-9;

/// Configuration for [`ImplicitMpmSolverRs`] and [`RustImplicitMpmGpu`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ImplicitMpmConfig {
    /// Background grid spacing `dx` (`m`).
    pub dx: f64,
    /// Number of implicit substeps per outer `step` call.
    pub substeps: usize,
    /// Maximum outer Newton iterations per substep.
    pub newton_iters: usize,
    /// Maximum inner matrix-free PCG iterations per Newton solve.
    pub pcg_iters: usize,
    /// Relative PCG residual tolerance.
    pub pcg_tol: f64,
    /// Exponential linear velocity damping rate (`1/s`).
    pub damping: f64,
    /// Flat ground plane height `z = ground_z` (`m`).
    pub ground_z: f64,
    /// Coulomb friction coefficient against the flat ground plane.
    pub ground_mu: f64,
    /// Coulomb friction coefficient for two-way grid-node vs. rigid-body coupling.
    pub rigid_mu: f64,
    /// Hard cap on active sparse grid nodes allocated per world.
    pub max_active_nodes: usize,
    /// Enforce unilateral flat ground contact and Coulomb friction at `z <= ground_z`.
    pub enforce_ground: bool,
    /// Advance rigid body poses by `dt_sub` inside `step` (leave `false` when coupled with a
    /// dedicated rigid-body solver that advances `body_pose`).
    pub advance_rigid_poses: bool,
}

impl Default for ImplicitMpmConfig {
    fn default() -> Self {
        Self {
            dx: 0.02,
            substeps: 1,
            newton_iters: 3,
            pcg_iters: 25,
            pcg_tol: 1e-6,
            damping: 0.5,
            ground_z: 0.0,
            ground_mu: 0.6,
            rigid_mu: 0.5,
            max_active_nodes: 500_000,
            enforce_ground: true,
            advance_rigid_poses: false,
        }
    }
}

impl ImplicitMpmConfig {
    /// Validate numerical parameters prior to stepping.
    pub fn validate(&self) -> Result<(), String> {
        if !self.dx.is_finite() || self.dx <= 0.0 {
            return Err(format!("ImplicitMpmConfig.dx must be finite and > 0, got {}", self.dx));
        }
        if self.substeps == 0 {
            return Err("ImplicitMpmConfig.substeps must be >= 1".to_string());
        }
        if self.newton_iters == 0 {
            return Err("ImplicitMpmConfig.newton_iters must be >= 1".to_string());
        }
        if self.pcg_iters == 0 {
            return Err("ImplicitMpmConfig.pcg_iters must be >= 1".to_string());
        }
        if !self.pcg_tol.is_finite() || self.pcg_tol < 0.0 {
            return Err(format!(
                "ImplicitMpmConfig.pcg_tol must be finite and >= 0, got {}",
                self.pcg_tol
            ));
        }
        if !self.damping.is_finite() || self.damping < 0.0 {
            return Err(format!(
                "ImplicitMpmConfig.damping must be finite and >= 0, got {}",
                self.damping
            ));
        }
        if !self.ground_z.is_finite()
            || !self.ground_mu.is_finite()
            || self.ground_mu < 0.0
            || !self.rigid_mu.is_finite()
            || self.rigid_mu < 0.0
        {
            return Err("ImplicitMpmConfig ground/friction parameters must be finite and >= 0".to_string());
        }
        if self.max_active_nodes == 0 {
            return Err("ImplicitMpmConfig.max_active_nodes must be >= 1".to_string());
        }
        Ok(())
    }
}

#[derive(Copy, Clone)]
struct ParticleStencil {
    nodes: [usize; 27],
    weights: [f64; 27],
    grads: [Vec3; 27],
    dpx: [Vec3; 27],
}

impl Default for ParticleStencil {
    fn default() -> Self {
        Self {
            nodes: [usize::MAX; 27],
            weights: [0.0; 27],
            grads: [Vec3::ZERO; 27],
            dpx: [Vec3::ZERO; 27],
        }
    }
}

struct SparseGrid {
    node_map: HashMap<(i32, i32, i32), usize>,
    node_coords: Vec<(i32, i32, i32)>,
    pos: Vec<Vec3>,
    mass: Vec<f64>,
    mom: Vec<Vec3>,
    vel: Vec<Vec3>,
    vel_star: Vec<Vec3>,
    f_int: Vec<Vec3>,
    diag_k: Vec<Vec3>,
    inv_diag: Vec<Vec3>,
    pin_z: Vec<bool>,
    dv: Vec<Vec3>,
    r: Vec<Vec3>,
    z: Vec<Vec3>,
    p: Vec<Vec3>,
    hp: Vec<Vec3>,
    vel_trial: Vec<Vec3>,
    stencils: Vec<ParticleStencil>,
    p_mu_spd: Vec<f64>,
    p_lam_spd: Vec<f64>,
}

impl SparseGrid {
    fn new() -> Self {
        Self {
            node_map: HashMap::new(),
            node_coords: Vec::new(),
            pos: Vec::new(),
            mass: Vec::new(),
            mom: Vec::new(),
            vel: Vec::new(),
            vel_star: Vec::new(),
            f_int: Vec::new(),
            diag_k: Vec::new(),
            inv_diag: Vec::new(),
            pin_z: Vec::new(),
            dv: Vec::new(),
            r: Vec::new(),
            z: Vec::new(),
            p: Vec::new(),
            hp: Vec::new(),
            vel_trial: Vec::new(),
            stencils: Vec::new(),
            p_mu_spd: Vec::new(),
            p_lam_spd: Vec::new(),
        }
    }

    fn reset(&mut self, n_particles: usize) {
        self.node_map.clear();
        self.node_coords.clear();
        self.pos.clear();
        self.mass.clear();
        self.mom.clear();
        self.vel.clear();
        self.vel_star.clear();
        self.f_int.clear();
        self.diag_k.clear();
        self.inv_diag.clear();
        self.pin_z.clear();
        self.dv.clear();
        self.r.clear();
        self.z.clear();
        self.p.clear();
        self.hp.clear();
        self.vel_trial.clear();
        self.stencils.clear();
        self.stencils.resize(n_particles, ParticleStencil::default());
        self.p_mu_spd.clear();
        self.p_mu_spd.resize(n_particles, 0.0);
        self.p_lam_spd.clear();
        self.p_lam_spd.resize(n_particles, 0.0);
    }

    fn get_or_insert_node(
        &mut self,
        coord: (i32, i32, i32),
        dx: f64,
        max_active_nodes: usize,
    ) -> Result<usize, String> {
        if let Some(&idx) = self.node_map.get(&coord) {
            return Ok(idx);
        }
        let idx = self.node_coords.len();
        if idx >= max_active_nodes {
            return Err(format!(
                "ImplicitMPM active sparse grid exceeded max_active_nodes ({max_active_nodes})"
            ));
        }
        self.node_map.insert(coord, idx);
        self.node_coords.push(coord);
        self.pos.push(Vec3::new(
            f64::from(coord.0) * dx,
            f64::from(coord.1) * dx,
            f64::from(coord.2) * dx,
        ));
        self.mass.push(0.0);
        self.mom.push(Vec3::ZERO);
        self.vel.push(Vec3::ZERO);
        self.vel_star.push(Vec3::ZERO);
        self.f_int.push(Vec3::ZERO);
        self.diag_k.push(Vec3::ZERO);
        self.inv_diag.push(Vec3::ZERO);
        self.pin_z.push(false);
        self.dv.push(Vec3::ZERO);
        self.r.push(Vec3::ZERO);
        self.z.push(Vec3::ZERO);
        self.p.push(Vec3::ZERO);
        self.hp.push(Vec3::ZERO);
        self.vel_trial.push(Vec3::ZERO);
        Ok(idx)
    }

    #[inline]
    fn len(&self) -> usize {
        self.node_coords.len()
    }
}

#[inline]
fn bspline_1d(fx: f64, inv_dx: f64) -> ([f64; 3], [f64; 3]) {
    let t0 = 1.5 - fx;
    let t1 = fx - 1.0;
    let t2 = fx - 0.5;
    let w = [0.5 * t0 * t0, 0.75 - t1 * t1, 0.5 * t2 * t2];
    let dw = [-t0 * inv_dx, -2.0 * t1 * inv_dx, t2 * inv_dx];
    (w, dw)
}

#[inline]
fn project_ground_node(z_pos: f64, ground_z: f64, ground_mu: f64, enforce_ground: bool, v: &mut Vec3) {
    if !enforce_ground {
        return;
    }
    if z_pos <= ground_z + GROUND_TOL && v.z() < 0.0 {
        let dvn = -v.z();
        v.0[2] = 0.0;
        let vt = v.x().hypot(v.y());
        if vt > EPS_SAFE {
            let drop = vt.min(ground_mu * dvn);
            let scale = (vt - drop) / vt;
            v.0[0] *= scale;
            v.0[1] *= scale;
        }
    }
}

#[inline]
fn spd_tangent_moduli(mat: &MpmMaterialCfg, f_trial: Mat3, vc_in: f64, dt_sub: f64) -> (f64, f64) {
    match mat.kind {
        MpmMaterialKind::DruckerPrager | MpmMaterialKind::VonMises | MpmMaterialKind::Corotated => {
            (mat.mu.max(0.0), mat.lam.max(0.0))
        }
        MpmMaterialKind::Snow => {
            let jp = vc_in.clamp(-std::f64::consts::LN_10, std::f64::consts::LN_10).exp();
            let hard = (mat.snow_hardening * (1.0 - jp)).clamp(-5.0, 5.0).exp();
            ((mat.mu * hard).max(0.0), (mat.lam * hard).max(0.0))
        }
        MpmMaterialKind::Fluid => {
            let mut det_f = f_trial.det();
            if !det_f.is_finite() {
                det_f = 1.0;
            }
            let j_f = det_f.clamp(0.2, 5.0);
            let j_pow = j_f.powf(-mat.fluid_gamma);
            let mu_s = (j_f * mat.fluid_visc / dt_sub.max(EPS_SAFE)).max(0.0);
            let lam_s = if j_pow >= 1.0 && j_pow.is_finite() {
                (j_f * mat.fluid_bulk * mat.fluid_gamma * j_pow).max(0.0)
            } else {
                0.0
            };
            (mu_s, lam_s)
        }
    }
}

#[inline]
fn shape_sdf_and_normal(shape: NpShape, col_pose: Se3, point_world: Vec3) -> Option<(f64, Vec3)> {
    let pl = col_pose.rot.inv_rotate(point_world - col_pose.pos);
    let (sd, n_local) = match shape {
        NpShape::Sphere { radius } => {
            if !radius.is_finite() || radius <= 0.0 {
                return None;
            }
            let d = pl.norm();
            let n = if d > EPS_SAFE { pl / d } else { Vec3::EZ };
            (d - radius, n)
        }
        NpShape::Box { half_extents: h } => {
            if h.x() <= 0.0 || h.y() <= 0.0 || h.z() <= 0.0 {
                return None;
            }
            let qx = pl.x().abs() - h.x();
            let qy = pl.y().abs() - h.y();
            let qz = pl.z().abs() - h.z();
            if qx > 0.0 || qy > 0.0 || qz > 0.0 {
                let ox = qx.max(0.0);
                let oy = qy.max(0.0);
                let oz = qz.max(0.0);
                let sd = (ox * ox + oy * oy + oz * oz).sqrt();
                let n = Vec3::new(
                    pl.x().signum() * ox,
                    pl.y().signum() * oy,
                    pl.z().signum() * oz,
                )
                .normalized_or(Vec3::EZ);
                (sd, n)
            } else if qx >= qy && qx >= qz {
                let s = if pl.x() >= 0.0 { 1.0 } else { -1.0 };
                (qx, Vec3::new(s, 0.0, 0.0))
            } else if qy >= qz {
                let s = if pl.y() >= 0.0 { 1.0 } else { -1.0 };
                (qy, Vec3::new(0.0, s, 0.0))
            } else {
                let s = if pl.z() >= 0.0 { 1.0 } else { -1.0 };
                (qz, Vec3::new(0.0, 0.0, s))
            }
        }
        NpShape::Capsule {
            radius,
            half_height,
        } => {
            if !radius.is_finite() || radius <= 0.0 || !half_height.is_finite() || half_height < 0.0
            {
                return None;
            }
            let cz = pl.z().clamp(-half_height, half_height);
            let diff = Vec3::new(pl.x(), pl.y(), pl.z() - cz);
            let d = diff.norm();
            let n = if d > EPS_SAFE { diff / d } else { Vec3::EX };
            (d - radius, n)
        }
        NpShape::Cylinder {
            radius,
            half_height,
        } => {
            if !radius.is_finite() || radius <= 0.0 || !half_height.is_finite() || half_height <= 0.0
            {
                return None;
            }
            let r_xy = pl.x().hypot(pl.y());
            let dx_c = r_xy - radius;
            let dz_c = pl.z().abs() - half_height;
            let (ux, uy) = if r_xy > EPS_SAFE {
                (pl.x() / r_xy, pl.y() / r_xy)
            } else {
                (1.0, 0.0)
            };
            if dx_c > 0.0 || dz_c > 0.0 {
                let ox = dx_c.max(0.0);
                let oz = dz_c.max(0.0);
                let sd = ox.hypot(oz);
                let sz = if pl.z() >= 0.0 { 1.0 } else { -1.0 };
                let n = Vec3::new(ux * ox, uy * ox, sz * oz).normalized_or(Vec3::EZ);
                (sd, n)
            } else if dx_c >= dz_c {
                (dx_c, Vec3::new(ux, uy, 0.0))
            } else {
                let sz = if pl.z() >= 0.0 { 1.0 } else { -1.0 };
                (dz_c, Vec3::new(0.0, 0.0, sz))
            }
        }
        NpShape::Plane { .. } => return None,
    };
    let n_world = col_pose.rot.rotate(n_local).normalized_or(Vec3::EZ);
    Some((sd, n_world))
}

#[inline]
fn world_inv_inertia(rot: fg_math::Quat, i_body: [f64; 3]) -> Mat3 {
    let inv_d = [
        if i_body[0].is_finite() && i_body[0] > EPS_MASS {
            1.0 / i_body[0]
        } else {
            0.0
        },
        if i_body[1].is_finite() && i_body[1] > EPS_MASS {
            1.0 / i_body[1]
        } else {
            0.0
        },
        if i_body[2].is_finite() && i_body[2] > EPS_MASS {
            1.0 / i_body[2]
        } else {
            0.0
        },
    ];
    let r = rot.to_mat3();
    r.mul_mat(Mat3::diag(inv_d)).mul_mat(r.transpose())
}

#[inline]
fn world_inertia(rot: fg_math::Quat, i_body: [f64; 3]) -> Mat3 {
    let r = rot.to_mat3();
    r.mul_mat(Mat3::diag(i_body)).mul_mat(r.transpose())
}

#[inline]
fn apic_spin_angular_momentum(mass: f64, dx: f64, c: Mat3) -> Vec3 {
    let scale = mass * 0.25 * dx * dx;
    let m = c.0;
    Vec3::new(
        scale * (m[2][1] - m[1][2]),
        scale * (m[0][2] - m[2][0]),
        scale * (m[1][0] - m[0][1]),
    )
}

#[inline]
fn vec_dot_slice(a: &[Vec3], b: &[Vec3]) -> f64 {
    let mut s = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x.dot(y);
    }
    s
}

#[inline]
fn vec_norm_sq(a: &[Vec3]) -> f64 {
    vec_dot_slice(a, a)
}

/// Pure-Rust FP64 sparse APIC MLS-MPM solver with matrix-free Newton-PCG implicit integration
/// and exact momentum-conserving two-way rigid-body impulse coupling.
pub struct ImplicitMpmSolverRs {
    /// Solver discretization and iteration configuration.
    pub config: ImplicitMpmConfig,
    grid: SparseGrid,
}

impl ImplicitMpmSolverRs {
    /// Construct a new [`ImplicitMpmSolverRs`] from `config`.
    pub fn new(config: ImplicitMpmConfig) -> Self {
        Self {
            config,
            grid: SparseGrid::new(),
        }
    }

    /// Construct a solver using default parameters with a custom grid spacing `dx`.
    pub fn with_dx(dx: f64) -> Self {
        Self::new(ImplicitMpmConfig {
            dx,
            ..ImplicitMpmConfig::default()
        })
    }

    /// Compute total `(linear_momentum, angular_momentum)` about the world origin combining all
    /// dynamic rigid bodies and all MPM particles (including APIC intrinsic spin angular momentum
    /// `m_p * (dx^2 / 4) * skew_vec(C_p)`).
    pub fn total_momentum(&self, model: &NewtonModel, state: &NewtonState) -> (Vec3, Vec3) {
        let mut lin = Vec3::ZERO;
        let mut ang = Vec3::ZERO;
        for (b, spec) in model.bodies.iter().enumerate() {
            if spec.is_static || !spec.mass.is_finite() || spec.mass <= 0.0 {
                continue;
            }
            let (vb, wb) = vec6_lin_ang(state.body_vel[b]);
            let pb = spec.mass * vb;
            lin += pb;
            ang += state.body_pose[b].pos.cross(pb)
                + world_inertia(state.body_pose[b].rot, spec.i_body).mul_vec(wb);
        }
        let dx = self.config.dx;
        for p in 0..model.total_mpm_particles {
            let mp = model.particle_mass[p];
            if !mp.is_finite() || mp <= 0.0 {
                continue;
            }
            let pp = mp * state.particle_vel[p];
            lin += pp;
            ang += state.particle_pos[p].cross(pp)
                + apic_spin_angular_momentum(mp, dx, state.particle_c[p]);
        }
        (lin, ang)
    }

    /// Step the solver with explicit control over whether rigid body poses are also integrated.
    pub fn step_with_rigid_advance(
        &mut self,
        model: &NewtonModel,
        state_in: &NewtonState,
        state_out: &mut NewtonState,
        control: &NewtonControl,
        contacts: &ContactsBuffer,
        dt: f64,
        advance_rigid_poses: bool,
    ) -> Result<NewtonStepStats, String> {
        let saved = self.config.advance_rigid_poses;
        self.config.advance_rigid_poses = advance_rigid_poses;
        let res = self.step(model, state_in, state_out, control, contacts, dt);
        self.config.advance_rigid_poses = saved;
        res
    }

    fn eval_forces_and_diag(
        &mut self,
        model: &NewtonModel,
        state: &NewtonState,
        particle_indices: &[usize],
        vel_field: &[Vec3],
        dt_sub: f64,
        update_tangent: bool,
    ) {
        for f in &mut self.grid.f_int {
            *f = Vec3::ZERO;
        }
        if update_tangent {
            for d in &mut self.grid.diag_k {
                *d = Vec3::ZERO;
            }
        }

        for (local_p, &p) in particle_indices.iter().enumerate() {
            let vol = model.particle_vol[p];
            if !vol.is_finite() || vol <= 0.0 {
                continue;
            }
            let stencil = &self.grid.stencils[local_p];
            let mut grad_v = Mat3::ZERO;
            for k in 0..27 {
                let ni = stencil.nodes[k];
                if ni == usize::MAX {
                    continue;
                }
                grad_v += vel_field[ni].outer(stencil.grads[k]);
            }

            let f_n = state.particle_f[p];
            let f_trial = (Mat3::IDENTITY + dt_sub * grad_v).mul_mat(f_n);
            let mat = &model.mpm_clouds[model.particle_cloud_id[p]].material;
            let ev = eval_mpm_stress_return(mat, f_trial, grad_v, state.particle_vc[p]);
            let pft = ev.first_piola.mul_mat(f_n.transpose());

            let (mu_s, lam_s) = if update_tangent {
                let m = spd_tangent_moduli(mat, f_trial, state.particle_vc[p], dt_sub);
                self.grid.p_mu_spd[local_p] = m.0;
                self.grid.p_lam_spd[local_p] = m.1;
                m
            } else {
                (self.grid.p_mu_spd[local_p], self.grid.p_lam_spd[local_p])
            };
            let ml = mu_s + lam_s;

            for k in 0..27 {
                let ni = stencil.nodes[k];
                if ni == usize::MAX {
                    continue;
                }
                let gw = stencil.grads[k];
                self.grid.f_int[ni] -= vol * pft.mul_vec(gw);
                if update_tangent {
                    let g2 = gw.norm_sq();
                    self.grid.diag_k[ni].0[0] += vol * (mu_s * g2 + ml * gw.x() * gw.x());
                    self.grid.diag_k[ni].0[1] += vol * (mu_s * g2 + ml * gw.y() * gw.y());
                    self.grid.diag_k[ni].0[2] += vol * (mu_s * g2 + ml * gw.z() * gw.z());
                }
            }
        }
    }

    fn apply_hessian_matvec_with_model(
        &mut self,
        model: &NewtonModel,
        particle_indices: &[usize],
        dt_sub: f64,
    ) {
        let n_nodes = self.grid.len();
        for i in 0..n_nodes {
            let m = self.grid.mass[i];
            let ms = if m.is_finite() && m > EPS_MASS { m } else { 0.0 };
            let mut pi = self.grid.p[i];
            if self.grid.pin_z[i] {
                pi.0[2] = 0.0;
            }
            self.grid.hp[i] = ms * pi;
        }

        let dt2 = dt_sub * dt_sub;
        for (local_p, &p) in particle_indices.iter().enumerate() {
            let vol = model.particle_vol[p];
            if !vol.is_finite() || vol <= 0.0 {
                continue;
            }
            let mu_s = self.grid.p_mu_spd[local_p];
            let lam_s = self.grid.p_lam_spd[local_p];
            if mu_s == 0.0 && lam_s == 0.0 {
                continue;
            }
            let stencil = &self.grid.stencils[local_p];
            let mut grad_p = Mat3::ZERO;
            for k in 0..27 {
                let ni = stencil.nodes[k];
                if ni == usize::MAX {
                    continue;
                }
                let mut pi = self.grid.p[ni];
                if self.grid.pin_z[ni] {
                    pi.0[2] = 0.0;
                }
                grad_p += pi.outer(stencil.grads[k]);
            }
            let sym_gp = grad_p.symmetrize();
            let tr_gp = grad_p.trace();
            let sigma_tan = (2.0 * mu_s) * sym_gp + Mat3::diag([lam_s * tr_gp; 3]);
            let scale = dt2 * vol;
            for k in 0..27 {
                let ni = stencil.nodes[k];
                if ni == usize::MAX {
                    continue;
                }
                let contrib = scale * sigma_tan.mul_vec(stencil.grads[k]);
                self.grid.hp[ni] += contrib;
            }
        }

        for i in 0..n_nodes {
            if self.grid.pin_z[i] {
                self.grid.hp[i].0[2] = 0.0;
            }
        }
    }

    fn compute_free_residual_norm(&self, dt_sub: f64, vel_field: &[Vec3]) -> f64 {
        let mut s = 0.0;
        for i in 0..self.grid.len() {
            let m = self.grid.mass[i];
            if !m.is_finite() || m <= EPS_MASS {
                continue;
            }
            let g = m * (vel_field[i] - self.grid.vel_star[i]) - dt_sub * self.grid.f_int[i];
            s += g.x() * g.x() + g.y() * g.y();
            if !self.grid.pin_z[i] {
                s += g.z() * g.z();
            }
        }
        s.sqrt()
    }

    fn couple_grid_with_rigid_bodies(
        &mut self,
        model: &NewtonModel,
        state_out: &mut NewtonState,
        world_id: usize,
    ) -> usize {
        let dx = self.config.dx;
        let rigid_mu = self.config.rigid_mu;
        let mut hits = 0usize;

        for col in &model.colliders {
            if col.world_id != world_id || matches!(col.shape, NpShape::Plane { .. }) {
                continue;
            }
            let body_id = col.body_id;
            if body_id >= model.bodies.len() {
                continue;
            }
            let body = &model.bodies[body_id];
            if body.world_id != world_id {
                continue;
            }
            let body_pose = state_out.body_pose[body_id];
            let col_pose = body_pose.compose(col.local_pose);
            let Some((aabb_lo, aabb_hi)) = col.shape.world_aabb(col_pose, dx) else {
                continue;
            };

            let is_dynamic =
                !body.is_static && !col.is_static && body.mass.is_finite() && body.mass > EPS_MASS;
            let inv_m_b = if is_dynamic { 1.0 / body.mass } else { 0.0 };
            let i_b_inv_w = if is_dynamic {
                world_inv_inertia(body_pose.rot, body.i_body)
            } else {
                Mat3::ZERO
            };
            let (mut v_b, mut w_b) = if is_dynamic {
                vec6_lin_ang(state_out.body_vel[body_id])
            } else {
                (Vec3::ZERO, Vec3::ZERO)
            };

            for i in 0..self.grid.len() {
                let m_i = self.grid.mass[i];
                if !m_i.is_finite() || m_i <= EPS_MASS {
                    continue;
                }
                let x_i = self.grid.pos[i];
                if x_i.x() < aabb_lo.x()
                    || x_i.x() > aabb_hi.x()
                    || x_i.y() < aabb_lo.y()
                    || x_i.y() > aabb_hi.y()
                    || x_i.z() < aabb_lo.z()
                    || x_i.z() > aabb_hi.z()
                {
                    continue;
                }
                let Some((sd, n)) = shape_sdf_and_normal(col.shape, col_pose, x_i) else {
                    continue;
                };
                if sd > 0.0 {
                    continue;
                }
                let r_i = x_i - body_pose.pos;
                let v_rel = self.grid.vel[i] - (v_b + w_b.cross(r_i));
                let vn = v_rel.dot(n);
                if vn >= 0.0 {
                    continue;
                }

                let inv_m_i = 1.0 / m_i;
                let r_x_n = r_i.cross(n);
                let w_n = inv_m_i + inv_m_b + r_x_n.dot(i_b_inv_w.mul_vec(r_x_n));
                if !w_n.is_finite() || w_n <= EPS_PCG {
                    continue;
                }
                let j_n = (-vn / w_n).max(0.0);
                let v_t = v_rel - vn * n;
                let vt_norm = v_t.norm();
                let j_vec = if vt_norm > EPS_SAFE && rigid_mu > 0.0 {
                    let t = v_t / vt_norm;
                    let r_x_t = r_i.cross(t);
                    let w_t = inv_m_i + inv_m_b + r_x_t.dot(i_b_inv_w.mul_vec(r_x_t));
                    let j_t = if w_t.is_finite() && w_t > EPS_PCG {
                        (-v_rel.dot(t) / w_t).clamp(-rigid_mu * j_n, rigid_mu * j_n)
                    } else {
                        0.0
                    };
                    j_n * n + j_t * t
                } else {
                    j_n * n
                };

                self.grid.vel[i] += j_vec * inv_m_i;
                if is_dynamic {
                    v_b -= j_vec * inv_m_b;
                    w_b -= i_b_inv_w.mul_vec(r_i.cross(j_vec));
                }
                hits += 1;
            }

            if is_dynamic {
                state_out.body_vel[body_id] = make_vec6(v_b, w_b);
            }
        }

        hits
    }

    fn step_world_substep(
        &mut self,
        model: &NewtonModel,
        state_out: &mut NewtonState,
        world_id: usize,
        particle_indices: &[usize],
        dt_sub: f64,
    ) -> Result<(usize, f64, usize, bool), String> {
        let dx = self.config.dx;
        let inv_dx = 1.0 / dx;
        let gravity = model
            .world_gravity
            .get(world_id)
            .copied()
            .unwrap_or(Vec3::ZERO);
        let damp_factor = (-self.config.damping.max(0.0) * dt_sub).exp();

        self.grid.reset(particle_indices.len());

        // 1. Sparse quadratic B-spline stencil assembly + APIC P2G transfer.
        for (local_p, &p) in particle_indices.iter().enumerate() {
            let mp = model.particle_mass[p];
            if !mp.is_finite() || mp <= 0.0 {
                continue;
            }
            let xp = state_out.particle_pos[p];
            let vp = state_out.particle_vel[p];
            let cp = state_out.particle_c[p];
            if !xp.x().is_finite() || !xp.y().is_finite() || !xp.z().is_finite() {
                continue;
            }
            let lx = xp.x() * inv_dx;
            let ly = xp.y() * inv_dx;
            let lz = xp.z() * inv_dx;
            let bx = (lx - 0.5).floor() as i32;
            let by = (ly - 0.5).floor() as i32;
            let bz = (lz - 0.5).floor() as i32;
            let (wx, dwx) = bspline_1d(lx - f64::from(bx), inv_dx);
            let (wy, dwy) = bspline_1d(ly - f64::from(by), inv_dx);
            let (wz, dwz) = bspline_1d(lz - f64::from(bz), inv_dx);

            let mut stencil = ParticleStencil::default();
            let mut slot = 0usize;
            for a in 0..3 {
                let ix = bx + a as i32;
                let dpx_x = f64::from(ix) * dx - xp.x();
                for b in 0..3 {
                    let iy = by + b as i32;
                    let dpx_y = f64::from(iy) * dx - xp.y();
                    let wxy = wx[a] * wy[b];
                    for c in 0..3 {
                        let iz = bz + c as i32;
                        let dpx_z = f64::from(iz) * dx - xp.z();
                        let w = wxy * wz[c];
                        let gw = Vec3::new(
                            dwx[a] * wy[b] * wz[c],
                            wx[a] * dwy[b] * wz[c],
                            wx[a] * wy[b] * dwz[c],
                        );
                        let dpx = Vec3::new(dpx_x, dpx_y, dpx_z);
                        let ni = self
                            .grid
                            .get_or_insert_node((ix, iy, iz), dx, self.config.max_active_nodes)?;
                        stencil.nodes[slot] = ni;
                        stencil.weights[slot] = w;
                        stencil.grads[slot] = gw;
                        stencil.dpx[slot] = dpx;
                        let wm = mp * w;
                        self.grid.mass[ni] += wm;
                        self.grid.mom[ni] += wm * (vp + cp.mul_vec(dpx));
                        slot += 1;
                    }
                }
            }
            self.grid.stencils[local_p] = stencil;
        }

        let n_nodes = self.grid.len();
        if n_nodes == 0 {
            return Ok((0, 0.0, 0, true));
        }

        // 2. Nodal free velocity v_star = (v_n + dt * g) * exp(-damping * dt).
        for i in 0..n_nodes {
            let m = self.grid.mass[i];
            if !m.is_finite() || m <= EPS_MASS {
                self.grid.vel_star[i] = Vec3::ZERO;
                self.grid.vel[i] = Vec3::ZERO;
                continue;
            }
            let mut v_s = (self.grid.mom[i] / m + dt_sub * gravity) * damp_factor;
            project_ground_node(
                self.grid.pos[i].z(),
                self.config.ground_z,
                self.config.ground_mu,
                self.config.enforce_ground,
                &mut v_s,
            );
            self.grid.vel_star[i] = v_s;
            self.grid.vel[i] = v_s;
        }

        // 3. Matrix-free Newton-PCG implicit grid velocity solve.
        let dt2 = dt_sub * dt_sub;
        let mut total_pcg_iters = 0usize;
        let mut final_res = 0.0_f64;
        let mut converged = true;

        let mut vel_scratch = std::mem::take(&mut self.grid.vel);
        for _newton in 0..self.config.newton_iters {
            self.eval_forces_and_diag(model, state_out, particle_indices, &vel_scratch, dt_sub, true);

            let mut res_norm_sq = 0.0_f64;
            for i in 0..n_nodes {
                let m = self.grid.mass[i];
                if !m.is_finite() || m <= EPS_MASS {
                    self.grid.pin_z[i] = true;
                    self.grid.r[i] = Vec3::ZERO;
                    self.grid.z[i] = Vec3::ZERO;
                    self.grid.p[i] = Vec3::ZERO;
                    self.grid.dv[i] = Vec3::ZERO;
                    self.grid.inv_diag[i] = Vec3::ZERO;
                    continue;
                }
                let mut r_i = m * (self.grid.vel_star[i] - vel_scratch[i])
                    + dt_sub * self.grid.f_int[i];
                if !r_i.x().is_finite() || !r_i.y().is_finite() || !r_i.z().is_finite() {
                    r_i = Vec3::ZERO;
                }
                let on_ground = self.config.enforce_ground
                    && self.grid.pos[i].z() <= self.config.ground_z + GROUND_TOL;
                let pin = on_ground && vel_scratch[i].z() <= EPS_SAFE && r_i.z() <= 0.0;
                self.grid.pin_z[i] = pin;
                if pin {
                    r_i.0[2] = 0.0;
                }

                let inv_d = Vec3::new(
                    1.0 / (m + dt2 * self.grid.diag_k[i].x().max(0.0)).max(EPS_MASS),
                    1.0 / (m + dt2 * self.grid.diag_k[i].y().max(0.0)).max(EPS_MASS),
                    if pin {
                        0.0
                    } else {
                        1.0 / (m + dt2 * self.grid.diag_k[i].z().max(0.0)).max(EPS_MASS)
                    },
                );
                let z_i = Vec3::new(r_i.x() * inv_d.x(), r_i.y() * inv_d.y(), r_i.z() * inv_d.z());
                self.grid.inv_diag[i] = inv_d;
                self.grid.dv[i] = Vec3::ZERO;
                self.grid.r[i] = r_i;
                self.grid.z[i] = z_i;
                self.grid.p[i] = z_i;
                res_norm_sq += r_i.norm_sq();
            }

            final_res = res_norm_sq.sqrt();
            if !final_res.is_finite() || final_res <= 1e-12 {
                break;
            }

            let mut rz = vec_dot_slice(&self.grid.r, &self.grid.z);
            if !rz.is_finite() || rz <= EPS_PCG {
                break;
            }
            let r_tol_sq = (self.config.pcg_tol * final_res).powi(2);

            for _pcg in 0..self.config.pcg_iters {
                total_pcg_iters += 1;
                self.apply_hessian_matvec_with_model(model, particle_indices, dt_sub);
                let p_hp = vec_dot_slice(&self.grid.p, &self.grid.hp);
                if !p_hp.is_finite() || p_hp <= EPS_PCG {
                    break;
                }
                let alpha = rz / p_hp;
                if !alpha.is_finite() {
                    break;
                }
                for i in 0..n_nodes {
                    self.grid.dv[i] += alpha * self.grid.p[i];
                    self.grid.r[i] -= alpha * self.grid.hp[i];
                    if self.grid.pin_z[i] {
                        self.grid.r[i].0[2] = 0.0;
                    }
                }
                if vec_norm_sq(&self.grid.r) <= r_tol_sq {
                    break;
                }
                for i in 0..n_nodes {
                    let ri = self.grid.r[i];
                    let id = self.grid.inv_diag[i];
                    self.grid.z[i] = Vec3::new(ri.x() * id.x(), ri.y() * id.y(), ri.z() * id.z());
                }
                let rz_new = vec_dot_slice(&self.grid.r, &self.grid.z);
                if !rz_new.is_finite() || rz_new <= EPS_PCG {
                    break;
                }
                let beta = rz_new / rz;
                if !beta.is_finite() {
                    break;
                }
                for i in 0..n_nodes {
                    self.grid.p[i] = self.grid.z[i] + beta * self.grid.p[i];
                }
                rz = rz_new;
            }

            // Backtracking line search guarding nonlinear plastic return corners.
            let mut step_ls = 1.0_f64;
            let mut accepted = false;
            let mut trial_buf = std::mem::take(&mut self.grid.vel_trial);
            for _ls in 0..5 {
                for i in 0..n_nodes {
                    let mut nv = vel_scratch[i] + step_ls * self.grid.dv[i];
                    if !nv.x().is_finite() || !nv.y().is_finite() || !nv.z().is_finite() {
                        nv = vel_scratch[i];
                    }
                    project_ground_node(
                        self.grid.pos[i].z(),
                        self.config.ground_z,
                        self.config.ground_mu,
                        self.config.enforce_ground,
                        &mut nv,
                    );
                    trial_buf[i] = nv;
                }
                self.eval_forces_and_diag(
                    model,
                    state_out,
                    particle_indices,
                    &trial_buf,
                    dt_sub,
                    false,
                );
                let cand_res = self.compute_free_residual_norm(dt_sub, &trial_buf);
                if cand_res.is_finite() && cand_res <= final_res + 1e-12 {
                    std::mem::swap(&mut vel_scratch, &mut trial_buf);
                    final_res = cand_res;
                    accepted = true;
                    break;
                }
                step_ls *= 0.5;
            }
            self.grid.vel_trial = trial_buf;
            if !accepted {
                converged = final_res.is_finite() && final_res < 1e-2;
                break;
            }
        }
        self.grid.vel = vel_scratch;

        if self.config.enforce_ground {
            for i in 0..n_nodes {
                project_ground_node(
                    self.grid.pos[i].z(),
                    self.config.ground_z,
                    self.config.ground_mu,
                    true,
                    &mut self.grid.vel[i],
                );
            }
        }

        // 4. Exact momentum-conserving two-way rigid-body impulse coupling.
        let rigid_hits = self.couple_grid_with_rigid_bodies(model, state_out, world_id);

        // 5. APIC G2P transfer, advection, and constitutive plastic return mapping.
        let apic_scale = 4.0 * inv_dx * inv_dx;
        for (local_p, &p) in particle_indices.iter().enumerate() {
            let stencil = &self.grid.stencils[local_p];
            let mut nv = Vec3::ZERO;
            let mut cp = Mat3::ZERO;
            for k in 0..27 {
                let ni = stencil.nodes[k];
                if ni == usize::MAX {
                    continue;
                }
                let vi = self.grid.vel[ni];
                let w = stencil.weights[k];
                nv += w * vi;
                cp += (apic_scale * w) * vi.outer(stencil.dpx[k]);
            }

            let mut np = state_out.particle_pos[p] + dt_sub * nv;
            if self.config.enforce_ground && np.z() < self.config.ground_z {
                np.0[2] = self.config.ground_z;
                if nv.z() < 0.0 {
                    nv.0[2] = 0.0;
                }
            }
            state_out.particle_pos[p] = np;
            state_out.particle_vel[p] = nv;
            state_out.particle_c[p] = cp;

            let f_tr = (Mat3::IDENTITY + dt_sub * cp).mul_mat(state_out.particle_f[p]);
            let mat = &model.mpm_clouds[model.particle_cloud_id[p]].material;
            let ev = eval_mpm_stress_return(mat, f_tr, cp, state_out.particle_vc[p]);
            state_out.particle_f[p] = ev.f_new;
            state_out.particle_vc[p] = ev.vc_new;
            let det_f = ev.f_new.det();
            state_out.particle_jp[p] = if det_f.is_finite() { det_f } else { 1.0 };
        }

        Ok((total_pcg_iters, final_res, rigid_hits, converged))
    }
}

impl PhysicsSolver for ImplicitMpmSolverRs {
    fn name(&self) -> &'static str {
        "ImplicitMPM"
    }

    fn step(
        &mut self,
        model: &NewtonModel,
        state_in: &NewtonState,
        state_out: &mut NewtonState,
        _control: &NewtonControl,
        contacts: &ContactsBuffer,
        dt: f64,
    ) -> Result<NewtonStepStats, String> {
        self.config.validate()?;
        if !dt.is_finite() || dt <= 0.0 {
            return Err(format!("ImplicitMpmSolverRs::step requires finite dt > 0, got {dt}"));
        }
        if state_in.body_pose.len() != model.bodies.len()
            || state_in.body_vel.len() != model.bodies.len()
            || state_in.particle_pos.len() != model.total_mpm_particles
        {
            return Err("ImplicitMpmSolverRs::step state buffer length mismatch with model".to_string());
        }

        // Copy full state so rigid poses (when unadvanced) and all cable_* fields are preserved.
        state_out.copy_from(state_in);

        let n_worlds = model.n_worlds();
        let mut world_particles: Vec<Vec<usize>> = vec![Vec::new(); n_worlds];
        for p in 0..model.total_mpm_particles {
            let wid = model.particle_world_id[p];
            if wid < n_worlds {
                world_particles[wid].push(p);
            }
        }

        let dt_sub = dt / self.config.substeps as f64;
        let mut total_iters = 0usize;
        let mut max_residual = 0.0_f64;
        let mut total_rigid_hits = 0usize;
        let mut all_converged = true;

        for _sub in 0..self.config.substeps {
            for world_id in 0..n_worlds {
                if !world_particles[world_id].is_empty() {
                    let plist = std::mem::take(&mut world_particles[world_id]);
                    let (iters, res, hits, conv) =
                        self.step_world_substep(model, state_out, world_id, &plist, dt_sub)?;
                    world_particles[world_id] = plist;
                    total_iters += iters;
                    max_residual = max_residual.max(res);
                    total_rigid_hits += hits;
                    all_converged &= conv;
                }
            }
            if self.config.advance_rigid_poses {
                for (b, spec) in model.bodies.iter().enumerate() {
                    if !spec.is_static && spec.mass.is_finite() && spec.mass > 0.0 {
                        state_out.body_pose[b] = state_out.body_pose[b]
                            .integrate_decoupled(state_out.body_vel[b], dt_sub);
                    }
                }
            }
        }

        state_out.time = state_in.time + dt;
        state_out.step_count = state_in.step_count.saturating_add(1);

        let mut ke = 0.0_f64;
        for (b, spec) in model.bodies.iter().enumerate() {
            if spec.is_static || !spec.mass.is_finite() || spec.mass <= 0.0 {
                continue;
            }
            let (vb, wb) = vec6_lin_ang(state_out.body_vel[b]);
            let iw = world_inertia(state_out.body_pose[b].rot, spec.i_body).mul_vec(wb);
            ke += 0.5 * spec.mass * vb.norm_sq() + 0.5 * wb.dot(iw);
        }
        for p in 0..model.total_mpm_particles {
            let mp = model.particle_mass[p];
            if mp.is_finite() && mp > 0.0 {
                ke += 0.5 * mp * state_out.particle_vel[p].norm_sq();
            }
        }

        Ok(NewtonStepStats {
            solver_name: self.name().to_string(),
            substeps: self.config.substeps,
            iterations: total_iters,
            primal_residual: max_residual,
            dual_residual: 0.0,
            n_contacts: contacts.contacts.len() + total_rigid_hits,
            kinetic_energy: ke,
            max_penetration: contacts.max_penetration(),
            converged: all_converged && state_out.is_finite(),
        })
    }
}

// ============================================================================
// GPU Runner (`RustImplicitMpmGpu`) via Zero-`nvcc` NVRTC
// ============================================================================

#[derive(Copy, Clone)]
enum ScalarArg {
    F32(f32),
    F64(f64),
}

impl ScalarArg {
    #[inline]
    fn from_f64(val: f64, is_fp64: bool) -> Self {
        if is_fp64 {
            Self::F64(val)
        } else {
            Self::F32(val as f32)
        }
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut c_void {
        match self {
            Self::F32(v) => (v as *mut f32).cast::<c_void>(),
            Self::F64(v) => (v as *mut f64).cast::<c_void>(),
        }
    }
}

#[inline]
fn grid_1d_u64(n: usize) -> [u32; 3] {
    let blocks = n.max(1).div_ceil(GPU_BLOCK_THREADS as usize);
    [blocks.min(u32::MAX as usize) as u32, 1, 1]
}

fn upload_f64_or_f32(buf: &CudaDeviceBuf, data: &[f64], fp64: bool) -> Result<(), String> {
    if fp64 {
        buf.copy_from_host(data)
    } else {
        let f32s: Vec<f32> = data.iter().map(|&x| x as f32).collect();
        buf.copy_from_host(&f32s)
    }
}

fn download_f64_or_f32(buf: &CudaDeviceBuf, out: &mut [f64], fp64: bool) -> Result<(), String> {
    if fp64 {
        buf.copy_to_host(out)
    } else {
        let mut f32s = vec![0.0_f32; out.len()];
        buf.copy_to_host(&mut f32s)?;
        for (dst, &src) in out.iter_mut().zip(f32s.iter()) {
            *dst = f64::from(src);
        }
        Ok(())
    }
}

/// GPU-accelerated NVRTC runner for `kernels/newton_implicit_mpm.cu`.
pub struct RustImplicitMpmGpu {
    rt: Arc<NvrtcCudaRuntime>,
    _module: CudaModule,
    fn_zero_grid: CudaFunction,
    fn_p2g: CudaFunction,
    fn_grid_prep: CudaFunction,
    fn_zero_force_diag: CudaFunction,
    fn_eval_force_diag: CudaFunction,
    fn_init_pcg: CudaFunction,
    fn_init_hp: CudaFunction,
    fn_matvec: CudaFunction,
    fn_dot: CudaFunction,
    fn_pcg_alpha: CudaFunction,
    fn_pcg_beta: CudaFunction,
    fn_apply_dv: CudaFunction,
    fn_g2p: CudaFunction,
    fp64: bool,
    n_particles: usize,
    grid_dims: [usize; 3],
    n_nodes: usize,
    dx: f64,
    origin: [f64; 3],
    // Grid buffers
    d_g_mass: CudaDeviceBuf,
    d_g_mom: CudaDeviceBuf,
    d_g_v: CudaDeviceBuf,
    d_g_v_star: CudaDeviceBuf,
    d_g_f: CudaDeviceBuf,
    d_g_diag: CudaDeviceBuf,
    d_g_dv: CudaDeviceBuf,
    d_g_r: CudaDeviceBuf,
    d_g_z: CudaDeviceBuf,
    d_g_p: CudaDeviceBuf,
    d_g_hp: CudaDeviceBuf,
    d_dot: CudaDeviceBuf,
    // Particle buffers
    d_p_pos: CudaDeviceBuf,
    d_p_vel: CudaDeviceBuf,
    d_p_c: CudaDeviceBuf,
    d_p_f: CudaDeviceBuf,
    d_p_vc: CudaDeviceBuf,
    d_p_j: CudaDeviceBuf,
    d_p_mass: CudaDeviceBuf,
    d_p_vol: CudaDeviceBuf,
    d_p_mu_spd: CudaDeviceBuf,
    d_p_lam_spd: CudaDeviceBuf,
}

impl RustImplicitMpmGpu {
    /// Compile `newton_implicit_mpm.cu` via NVRTC (strict IEEE, no `--use_fast_math`) and allocate
    /// persistent dense-grid and particle device buffers.
    pub fn new(
        rt: Arc<NvrtcCudaRuntime>,
        fp64: bool,
        n_particles: usize,
        grid_dims: [usize; 3],
        dx: f64,
    ) -> Result<Self, String> {
        if !dx.is_finite() || dx <= 0.0 {
            return Err(format!("RustImplicitMpmGpu requires finite dx > 0, got {dx}"));
        }
        if grid_dims[0] == 0 || grid_dims[1] == 0 || grid_dims[2] == 0 {
            return Err(format!("RustImplicitMpmGpu grid_dims must be > 0, got {grid_dims:?}"));
        }
        let n_nodes = grid_dims[0]
            .checked_mul(grid_dims[1])
            .and_then(|v| v.checked_mul(grid_dims[2]))
            .ok_or_else(|| "RustImplicitMpmGpu grid node count overflow".to_string())?;
        let elem_bytes = if fp64 { 8usize } else { 4usize };
        let flag = if fp64 { "-DFG_USE_FP64=1" } else { "-DFG_USE_FP64=0" };
        let kname = if fp64 {
            "newton_implicit_mpm_f64"
        } else {
            "newton_implicit_mpm_f32"
        };

        let art = rt.compile_cached(NEWTON_IMPLICIT_MPM_SRC, kname, None, &[flag], None, true)?;
        let module = rt.load_module(&art.binary)?;

        let g1 = n_nodes.checked_mul(elem_bytes).ok_or("grid byte overflow")?;
        let g3 = g1.checked_mul(3).ok_or("grid vec3 byte overflow")?;
        let p1 = n_particles.max(1).checked_mul(elem_bytes).ok_or("particle byte overflow")?;
        let p3 = p1.checked_mul(3).ok_or("particle vec3 byte overflow")?;
        let p9 = p1.checked_mul(9).ok_or("particle mat3 byte overflow")?;

        Ok(Self {
            fn_zero_grid: module.get_function("impm_zero_grid_kernel")?,
            fn_p2g: module.get_function("impm_p2g_kernel")?,
            fn_grid_prep: module.get_function("impm_grid_prep_kernel")?,
            fn_zero_force_diag: module.get_function("impm_zero_force_diag_kernel")?,
            fn_eval_force_diag: module.get_function("impm_eval_force_diag_kernel")?,
            fn_init_pcg: module.get_function("impm_init_pcg_kernel")?,
            fn_init_hp: module.get_function("impm_init_hp_kernel")?,
            fn_matvec: module.get_function("impm_matvec_kernel")?,
            fn_dot: module.get_function("impm_dot_kernel")?,
            fn_pcg_alpha: module.get_function("impm_pcg_alpha_kernel")?,
            fn_pcg_beta: module.get_function("impm_pcg_beta_kernel")?,
            fn_apply_dv: module.get_function("impm_apply_dv_kernel")?,
            fn_g2p: module.get_function("impm_g2p_kernel")?,
            rt: rt.clone(),
            _module: module,
            fp64,
            n_particles,
            grid_dims,
            n_nodes,
            dx,
            origin: [0.0, 0.0, 0.0],
            d_g_mass: rt.alloc_zeros(g1)?,
            d_g_mom: rt.alloc_zeros(g3)?,
            d_g_v: rt.alloc_zeros(g3)?,
            d_g_v_star: rt.alloc_zeros(g3)?,
            d_g_f: rt.alloc_zeros(g3)?,
            d_g_diag: rt.alloc_zeros(g3)?,
            d_g_dv: rt.alloc_zeros(g3)?,
            d_g_r: rt.alloc_zeros(g3)?,
            d_g_z: rt.alloc_zeros(g3)?,
            d_g_p: rt.alloc_zeros(g3)?,
            d_g_hp: rt.alloc_zeros(g3)?,
            d_dot: rt.alloc_zeros(elem_bytes)?,
            d_p_pos: rt.alloc_zeros(p3)?,
            d_p_vel: rt.alloc_zeros(p3)?,
            d_p_c: rt.alloc_zeros(p9)?,
            d_p_f: rt.alloc_zeros(p9)?,
            d_p_vc: rt.alloc_zeros(p1)?,
            d_p_j: rt.alloc_zeros(p1)?,
            d_p_mass: rt.alloc_zeros(p1)?,
            d_p_vol: rt.alloc_zeros(p1)?,
            d_p_mu_spd: rt.alloc_zeros(p1)?,
            d_p_lam_spd: rt.alloc_zeros(p1)?,
        })
    }

    /// Set the world-space origin of grid cell `(0, 0, 0)`.
    pub fn set_origin(&mut self, origin: [f64; 3]) {
        self.origin = origin;
    }

    /// Whether the compiled GPU module uses FP64 arithmetic.
    #[inline]
    pub fn is_fp64(&self) -> bool {
        self.fp64
    }

    /// Number of particles bound to this GPU runner.
    #[inline]
    pub fn n_particles(&self) -> usize {
        self.n_particles
    }

    /// Background grid dimensions `[nx, ny, nz]`.
    #[inline]
    pub fn grid_dims(&self) -> [usize; 3] {
        self.grid_dims
    }

    /// Upload particle state arrays to device memory.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_particles(
        &self,
        pos: &[Vec3],
        vel: &[Vec3],
        f: &[Mat3],
        c: &[Mat3],
        vc: &[f64],
        mass: &[f64],
        vol: &[f64],
    ) -> Result<(), String> {
        let n = self.n_particles;
        if pos.len() != n
            || vel.len() != n
            || f.len() != n
            || c.len() != n
            || vc.len() != n
            || mass.len() != n
            || vol.len() != n
        {
            return Err("RustImplicitMpmGpu::upload_particles slice length mismatch".to_string());
        }
        let mut pos_flat = Vec::with_capacity(n * 3);
        let mut vel_flat = Vec::with_capacity(n * 3);
        let mut f_flat = Vec::with_capacity(n * 9);
        let mut c_flat = Vec::with_capacity(n * 9);
        let mut j_flat = Vec::with_capacity(n);
        for i in 0..n {
            pos_flat.extend_from_slice(&pos[i].0);
            vel_flat.extend_from_slice(&vel[i].0);
            for row in &f[i].0 {
                f_flat.extend_from_slice(row);
            }
            for row in &c[i].0 {
                c_flat.extend_from_slice(row);
            }
            let det = f[i].det();
            j_flat.push(if det.is_finite() { det } else { 1.0 });
        }
        upload_f64_or_f32(&self.d_p_pos, &pos_flat, self.fp64)?;
        upload_f64_or_f32(&self.d_p_vel, &vel_flat, self.fp64)?;
        upload_f64_or_f32(&self.d_p_f, &f_flat, self.fp64)?;
        upload_f64_or_f32(&self.d_p_c, &c_flat, self.fp64)?;
        upload_f64_or_f32(&self.d_p_vc, vc, self.fp64)?;
        upload_f64_or_f32(&self.d_p_j, &j_flat, self.fp64)?;
        upload_f64_or_f32(&self.d_p_mass, mass, self.fp64)?;
        upload_f64_or_f32(&self.d_p_vol, vol, self.fp64)?;
        Ok(())
    }

    /// Download updated particle state arrays from device memory.
    pub fn download_particles(
        &self,
        pos: &mut [Vec3],
        vel: &mut [Vec3],
        f: &mut [Mat3],
        c: &mut [Mat3],
        vc: &mut [f64],
        jp: &mut [f64],
    ) -> Result<(), String> {
        let n = self.n_particles;
        if pos.len() != n
            || vel.len() != n
            || f.len() != n
            || c.len() != n
            || vc.len() != n
            || jp.len() != n
        {
            return Err("RustImplicitMpmGpu::download_particles slice length mismatch".to_string());
        }
        let mut pos_flat = vec![0.0_f64; n * 3];
        let mut vel_flat = vec![0.0_f64; n * 3];
        let mut f_flat = vec![0.0_f64; n * 9];
        let mut c_flat = vec![0.0_f64; n * 9];
        download_f64_or_f32(&self.d_p_pos, &mut pos_flat, self.fp64)?;
        download_f64_or_f32(&self.d_p_vel, &mut vel_flat, self.fp64)?;
        download_f64_or_f32(&self.d_p_f, &mut f_flat, self.fp64)?;
        download_f64_or_f32(&self.d_p_c, &mut c_flat, self.fp64)?;
        download_f64_or_f32(&self.d_p_vc, vc, self.fp64)?;
        download_f64_or_f32(&self.d_p_j, jp, self.fp64)?;
        for i in 0..n {
            pos[i] = Vec3::new(pos_flat[3 * i], pos_flat[3 * i + 1], pos_flat[3 * i + 2]);
            vel[i] = Vec3::new(vel_flat[3 * i], vel_flat[3 * i + 1], vel_flat[3 * i + 2]);
            for r in 0..3 {
                f[i].0[r] = [
                    f_flat[9 * i + 3 * r],
                    f_flat[9 * i + 3 * r + 1],
                    f_flat[9 * i + 3 * r + 2],
                ];
                c[i].0[r] = [
                    c_flat[9 * i + 3 * r],
                    c_flat[9 * i + 3 * r + 1],
                    c_flat[9 * i + 3 * r + 2],
                ];
            }
        }
        Ok(())
    }

    fn dot_product(&self, n_elems: usize, a_ptr: u64, b_ptr: u64) -> Result<f64, String> {
        let mut n_u64 = n_elems as u64;
        let mut ap = a_ptr;
        let mut bp = b_ptr;
        let mut op = self.d_dot.device_ptr();
        let grid_x = n_elems.max(1).div_ceil(GPU_BLOCK_THREADS as usize).clamp(1, 256) as u32;
        unsafe {
            self.d_dot.zero_async(ptr::null_mut())?;
            let mut params = [
                (&mut n_u64 as *mut u64).cast::<c_void>(),
                (&mut ap as *mut u64).cast::<c_void>(),
                (&mut bp as *mut u64).cast::<c_void>(),
                (&mut op as *mut u64).cast::<c_void>(),
            ];
            self.rt.launch_kernel(
                self.fn_dot,
                [grid_x, 1, 1],
                [GPU_BLOCK_THREADS, 1, 1],
                0,
                ptr::null_mut(),
                &mut params,
            )?;
        }
        let mut val = [0.0_f64];
        download_f64_or_f32(&self.d_dot, &mut val, self.fp64)?;
        Ok(val[0])
    }

    /// Execute `cfg.substeps` matrix-free Newton-PCG implicit MLS-MPM substeps on the GPU.
    /// Returns the total number of PCG iterations executed.
    pub fn step(
        &self,
        cfg: &ImplicitMpmConfig,
        mat: &MpmMaterialCfg,
        gravity: Vec3,
        dt: f64,
    ) -> Result<usize, String> {
        cfg.validate()?;
        if !dt.is_finite() || dt <= 0.0 {
            return Err(format!("RustImplicitMpmGpu::step requires finite dt > 0, got {dt}"));
        }
        if self.n_particles == 0 {
            return Ok(0);
        }
        self.rt.ensure_current_device()?;

        let fp64 = self.fp64;
        let dt_sub = dt / cfg.substeps as f64;
        let inv_dx = 1.0 / self.dx;
        let damp_factor = (-cfg.damping.max(0.0) * dt_sub).exp();
        let block = [GPU_BLOCK_THREADS, 1, 1];
        let g_grid = grid_1d_u64(self.n_nodes);
        let p_grid = grid_1d_u64(self.n_particles);
        let g3_grid = grid_1d_u64(self.n_nodes * 3);

        let mut total_pcg = 0usize;
        for _sub in 0..cfg.substeps {
            let mut n_nodes_u = self.n_nodes as u64;
            let mut n_p_u = self.n_particles as u64;
            let mut nx_u = self.grid_dims[0] as u64;
            let mut ny_u = self.grid_dims[1] as u64;
            let mut nz_u = self.grid_dims[2] as u64;
            let mut n_elems_u = (self.n_nodes * 3) as u64;
            let mut ox = ScalarArg::from_f64(self.origin[0], fp64);
            let mut oy = ScalarArg::from_f64(self.origin[1], fp64);
            let mut oz = ScalarArg::from_f64(self.origin[2], fp64);
            let mut dx_a = ScalarArg::from_f64(self.dx, fp64);
            let mut inv_dx_a = ScalarArg::from_f64(inv_dx, fp64);
            let mut dt_a = ScalarArg::from_f64(dt_sub, fp64);
            let mut gx = ScalarArg::from_f64(gravity.x(), fp64);
            let mut gy = ScalarArg::from_f64(gravity.y(), fp64);
            let mut gz = ScalarArg::from_f64(gravity.z(), fp64);
            let mut damp_a = ScalarArg::from_f64(damp_factor, fp64);
            let mut gz0 = ScalarArg::from_f64(cfg.ground_z, fp64);
            let mut gmu = ScalarArg::from_f64(cfg.ground_mu, fp64);
            let mut enforce_g: i32 = if cfg.enforce_ground { 1 } else { 0 };
            let mut mat_mode: i32 = mat.kind.mode_id();
            let mut mu_a = ScalarArg::from_f64(mat.mu, fp64);
            let mut lam_a = ScalarArg::from_f64(mat.lam, fp64);
            let mut alpha_dp_a = ScalarArg::from_f64(mat.alpha_dp, fp64);
            let mut coh_a = ScalarArg::from_f64(mat.cohesion_c, fp64);
            let mut thc_a = ScalarArg::from_f64(mat.snow_theta_c, fp64);
            let mut ths_a = ScalarArg::from_f64(mat.snow_theta_s, fp64);
            let mut sh_a = ScalarArg::from_f64(mat.snow_hardening, fp64);
            let mut sy_a = ScalarArg::from_f64(mat.yield_stress_pa, fp64);
            let mut fb_a = ScalarArg::from_f64(mat.fluid_bulk, fp64);
            let mut fg_a = ScalarArg::from_f64(mat.fluid_gamma, fp64);
            let mut fv_a = ScalarArg::from_f64(mat.fluid_visc, fp64);

            let mut p_g_mass = self.d_g_mass.device_ptr();
            let mut p_g_mom = self.d_g_mom.device_ptr();
            let mut p_g_v = self.d_g_v.device_ptr();
            let mut p_g_v_star = self.d_g_v_star.device_ptr();
            let mut p_g_f = self.d_g_f.device_ptr();
            let mut p_g_diag = self.d_g_diag.device_ptr();
            let mut p_g_dv = self.d_g_dv.device_ptr();
            let mut p_g_r = self.d_g_r.device_ptr();
            let mut p_g_z = self.d_g_z.device_ptr();
            let mut p_g_p = self.d_g_p.device_ptr();
            let mut p_g_hp = self.d_g_hp.device_ptr();
            let mut p_pos = self.d_p_pos.device_ptr();
            let mut p_vel = self.d_p_vel.device_ptr();
            let mut p_c = self.d_p_c.device_ptr();
            let mut p_f = self.d_p_f.device_ptr();
            let mut p_vc = self.d_p_vc.device_ptr();
            let mut p_j = self.d_p_j.device_ptr();
            let mut p_mass = self.d_p_mass.device_ptr();
            let mut p_vol = self.d_p_vol.device_ptr();
            let mut p_mu_spd = self.d_p_mu_spd.device_ptr();
            let mut p_lam_spd = self.d_p_lam_spd.device_ptr();

            unsafe {
                // 1. Zero grid
                let mut params = [
                    (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                    (&mut p_g_mass as *mut u64).cast::<c_void>(),
                    (&mut p_g_mom as *mut u64).cast::<c_void>(),
                    (&mut p_g_v as *mut u64).cast::<c_void>(),
                    (&mut p_g_v_star as *mut u64).cast::<c_void>(),
                    (&mut p_g_f as *mut u64).cast::<c_void>(),
                    (&mut p_g_diag as *mut u64).cast::<c_void>(),
                    (&mut p_g_dv as *mut u64).cast::<c_void>(),
                    (&mut p_g_r as *mut u64).cast::<c_void>(),
                    (&mut p_g_z as *mut u64).cast::<c_void>(),
                    (&mut p_g_p as *mut u64).cast::<c_void>(),
                    (&mut p_g_hp as *mut u64).cast::<c_void>(),
                ];
                self.rt
                    .launch_kernel(self.fn_zero_grid, g_grid, block, 0, ptr::null_mut(), &mut params)?;

                // 2. APIC P2G
                let mut params = [
                    (&mut n_p_u as *mut u64).cast::<c_void>(),
                    (&mut nx_u as *mut u64).cast::<c_void>(),
                    (&mut ny_u as *mut u64).cast::<c_void>(),
                    (&mut nz_u as *mut u64).cast::<c_void>(),
                    ox.as_mut_ptr(),
                    oy.as_mut_ptr(),
                    oz.as_mut_ptr(),
                    dx_a.as_mut_ptr(),
                    inv_dx_a.as_mut_ptr(),
                    (&mut p_pos as *mut u64).cast::<c_void>(),
                    (&mut p_vel as *mut u64).cast::<c_void>(),
                    (&mut p_c as *mut u64).cast::<c_void>(),
                    (&mut p_mass as *mut u64).cast::<c_void>(),
                    (&mut p_g_mass as *mut u64).cast::<c_void>(),
                    (&mut p_g_mom as *mut u64).cast::<c_void>(),
                ];
                self.rt
                    .launch_kernel(self.fn_p2g, p_grid, block, 0, ptr::null_mut(), &mut params)?;

                // 3. Grid free velocity v_star
                let mut params = [
                    (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                    (&mut ny_u as *mut u64).cast::<c_void>(),
                    (&mut nz_u as *mut u64).cast::<c_void>(),
                    oz.as_mut_ptr(),
                    dx_a.as_mut_ptr(),
                    dt_a.as_mut_ptr(),
                    gx.as_mut_ptr(),
                    gy.as_mut_ptr(),
                    gz.as_mut_ptr(),
                    damp_a.as_mut_ptr(),
                    gz0.as_mut_ptr(),
                    gmu.as_mut_ptr(),
                    (&mut enforce_g as *mut i32).cast::<c_void>(),
                    (&mut p_g_mass as *mut u64).cast::<c_void>(),
                    (&mut p_g_mom as *mut u64).cast::<c_void>(),
                    (&mut p_g_v_star as *mut u64).cast::<c_void>(),
                    (&mut p_g_v as *mut u64).cast::<c_void>(),
                ];
                self.rt
                    .launch_kernel(self.fn_grid_prep, g_grid, block, 0, ptr::null_mut(), &mut params)?;
            }

            // 4. Newton-PCG implicit solve
            for _newton in 0..cfg.newton_iters {
                unsafe {
                    let mut params = [
                        (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                        (&mut p_g_f as *mut u64).cast::<c_void>(),
                        (&mut p_g_diag as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_zero_force_diag,
                        g_grid,
                        block,
                        0,
                        ptr::null_mut(),
                        &mut params,
                    )?;

                    let mut params = [
                        (&mut n_p_u as *mut u64).cast::<c_void>(),
                        (&mut nx_u as *mut u64).cast::<c_void>(),
                        (&mut ny_u as *mut u64).cast::<c_void>(),
                        (&mut nz_u as *mut u64).cast::<c_void>(),
                        ox.as_mut_ptr(),
                        oy.as_mut_ptr(),
                        oz.as_mut_ptr(),
                        dx_a.as_mut_ptr(),
                        inv_dx_a.as_mut_ptr(),
                        dt_a.as_mut_ptr(),
                        (&mut mat_mode as *mut i32).cast::<c_void>(),
                        mu_a.as_mut_ptr(),
                        lam_a.as_mut_ptr(),
                        alpha_dp_a.as_mut_ptr(),
                        coh_a.as_mut_ptr(),
                        thc_a.as_mut_ptr(),
                        ths_a.as_mut_ptr(),
                        sh_a.as_mut_ptr(),
                        sy_a.as_mut_ptr(),
                        fb_a.as_mut_ptr(),
                        fg_a.as_mut_ptr(),
                        fv_a.as_mut_ptr(),
                        (&mut p_pos as *mut u64).cast::<c_void>(),
                        (&mut p_f as *mut u64).cast::<c_void>(),
                        (&mut p_vc as *mut u64).cast::<c_void>(),
                        (&mut p_vol as *mut u64).cast::<c_void>(),
                        (&mut p_g_v as *mut u64).cast::<c_void>(),
                        (&mut p_g_f as *mut u64).cast::<c_void>(),
                        (&mut p_g_diag as *mut u64).cast::<c_void>(),
                        (&mut p_mu_spd as *mut u64).cast::<c_void>(),
                        (&mut p_lam_spd as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_eval_force_diag,
                        p_grid,
                        block,
                        0,
                        ptr::null_mut(),
                        &mut params,
                    )?;

                    let mut params = [
                        (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                        (&mut nz_u as *mut u64).cast::<c_void>(),
                        oz.as_mut_ptr(),
                        dx_a.as_mut_ptr(),
                        dt_a.as_mut_ptr(),
                        gz0.as_mut_ptr(),
                        (&mut enforce_g as *mut i32).cast::<c_void>(),
                        (&mut p_g_mass as *mut u64).cast::<c_void>(),
                        (&mut p_g_v as *mut u64).cast::<c_void>(),
                        (&mut p_g_v_star as *mut u64).cast::<c_void>(),
                        (&mut p_g_f as *mut u64).cast::<c_void>(),
                        (&mut p_g_diag as *mut u64).cast::<c_void>(),
                        (&mut p_g_dv as *mut u64).cast::<c_void>(),
                        (&mut p_g_r as *mut u64).cast::<c_void>(),
                        (&mut p_g_z as *mut u64).cast::<c_void>(),
                        (&mut p_g_p as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_init_pcg,
                        g_grid,
                        block,
                        0,
                        ptr::null_mut(),
                        &mut params,
                    )?;
                }

                let mut rz = self.dot_product(self.n_nodes * 3, p_g_r, p_g_z)?;
                let rz0 = rz;
                if !rz.is_finite() || rz <= EPS_PCG {
                    continue;
                }
                let tol_sq = cfg.pcg_tol * cfg.pcg_tol;

                for _pcg in 0..cfg.pcg_iters {
                    total_pcg += 1;
                    unsafe {
                        let mut params = [
                            (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                            (&mut p_g_mass as *mut u64).cast::<c_void>(),
                            (&mut p_g_p as *mut u64).cast::<c_void>(),
                            (&mut p_g_hp as *mut u64).cast::<c_void>(),
                        ];
                        self.rt.launch_kernel(
                            self.fn_init_hp,
                            g_grid,
                            block,
                            0,
                            ptr::null_mut(),
                            &mut params,
                        )?;

                        let mut params = [
                            (&mut n_p_u as *mut u64).cast::<c_void>(),
                            (&mut nx_u as *mut u64).cast::<c_void>(),
                            (&mut ny_u as *mut u64).cast::<c_void>(),
                            (&mut nz_u as *mut u64).cast::<c_void>(),
                            ox.as_mut_ptr(),
                            oy.as_mut_ptr(),
                            oz.as_mut_ptr(),
                            inv_dx_a.as_mut_ptr(),
                            dt_a.as_mut_ptr(),
                            (&mut mat_mode as *mut i32).cast::<c_void>(),
                            mu_a.as_mut_ptr(),
                            lam_a.as_mut_ptr(),
                            sh_a.as_mut_ptr(),
                            fb_a.as_mut_ptr(),
                            fg_a.as_mut_ptr(),
                            fv_a.as_mut_ptr(),
                            (&mut p_pos as *mut u64).cast::<c_void>(),
                            (&mut p_f as *mut u64).cast::<c_void>(),
                            (&mut p_vc as *mut u64).cast::<c_void>(),
                            (&mut p_vol as *mut u64).cast::<c_void>(),
                            (&mut p_mu_spd as *mut u64).cast::<c_void>(),
                            (&mut p_lam_spd as *mut u64).cast::<c_void>(),
                            (&mut p_g_p as *mut u64).cast::<c_void>(),
                            (&mut p_g_hp as *mut u64).cast::<c_void>(),
                        ];
                        self.rt.launch_kernel(
                            self.fn_matvec,
                            p_grid,
                            block,
                            0,
                            ptr::null_mut(),
                            &mut params,
                        )?;
                    }

                    let p_hp = self.dot_product(self.n_nodes * 3, p_g_p, p_g_hp)?;
                    if !p_hp.is_finite() || p_hp <= EPS_PCG {
                        break;
                    }
                    let mut alpha_a = ScalarArg::from_f64(rz / p_hp, fp64);
                    unsafe {
                        let mut params = [
                            (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                            (&mut nz_u as *mut u64).cast::<c_void>(),
                            oz.as_mut_ptr(),
                            dx_a.as_mut_ptr(),
                            gz0.as_mut_ptr(),
                            (&mut enforce_g as *mut i32).cast::<c_void>(),
                            alpha_a.as_mut_ptr(),
                            (&mut p_g_mass as *mut u64).cast::<c_void>(),
                            (&mut p_g_diag as *mut u64).cast::<c_void>(),
                            (&mut p_g_v as *mut u64).cast::<c_void>(),
                            (&mut p_g_p as *mut u64).cast::<c_void>(),
                            (&mut p_g_hp as *mut u64).cast::<c_void>(),
                            (&mut p_g_dv as *mut u64).cast::<c_void>(),
                            (&mut p_g_r as *mut u64).cast::<c_void>(),
                            (&mut p_g_z as *mut u64).cast::<c_void>(),
                        ];
                        self.rt.launch_kernel(
                            self.fn_pcg_alpha,
                            g_grid,
                            block,
                            0,
                            ptr::null_mut(),
                            &mut params,
                        )?;
                    }

                    let rz_new = self.dot_product(self.n_nodes * 3, p_g_r, p_g_z)?;
                    if !rz_new.is_finite() || rz_new <= EPS_PCG || rz_new <= tol_sq * rz0 {
                        break;
                    }
                    let mut beta_a = ScalarArg::from_f64(rz_new / rz, fp64);
                    unsafe {
                        let mut params = [
                            (&mut n_elems_u as *mut u64).cast::<c_void>(),
                            beta_a.as_mut_ptr(),
                            (&mut p_g_z as *mut u64).cast::<c_void>(),
                            (&mut p_g_p as *mut u64).cast::<c_void>(),
                        ];
                        self.rt.launch_kernel(
                            self.fn_pcg_beta,
                            g3_grid,
                            block,
                            0,
                            ptr::null_mut(),
                            &mut params,
                        )?;
                    }
                    rz = rz_new;
                }

                unsafe {
                    let mut params = [
                        (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                        (&mut nz_u as *mut u64).cast::<c_void>(),
                        oz.as_mut_ptr(),
                        dx_a.as_mut_ptr(),
                        gz0.as_mut_ptr(),
                        gmu.as_mut_ptr(),
                        (&mut enforce_g as *mut i32).cast::<c_void>(),
                        (&mut p_g_mass as *mut u64).cast::<c_void>(),
                        (&mut p_g_dv as *mut u64).cast::<c_void>(),
                        (&mut p_g_v as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_apply_dv,
                        g_grid,
                        block,
                        0,
                        ptr::null_mut(),
                        &mut params,
                    )?;
                }
            }

            // 5. APIC G2P + constitutive plastic return
            unsafe {
                let mut params = [
                    (&mut n_p_u as *mut u64).cast::<c_void>(),
                    (&mut nx_u as *mut u64).cast::<c_void>(),
                    (&mut ny_u as *mut u64).cast::<c_void>(),
                    (&mut nz_u as *mut u64).cast::<c_void>(),
                    ox.as_mut_ptr(),
                    oy.as_mut_ptr(),
                    oz.as_mut_ptr(),
                    dx_a.as_mut_ptr(),
                    inv_dx_a.as_mut_ptr(),
                    dt_a.as_mut_ptr(),
                    gz0.as_mut_ptr(),
                    (&mut enforce_g as *mut i32).cast::<c_void>(),
                    (&mut mat_mode as *mut i32).cast::<c_void>(),
                    mu_a.as_mut_ptr(),
                    lam_a.as_mut_ptr(),
                    alpha_dp_a.as_mut_ptr(),
                    coh_a.as_mut_ptr(),
                    thc_a.as_mut_ptr(),
                    ths_a.as_mut_ptr(),
                    sh_a.as_mut_ptr(),
                    sy_a.as_mut_ptr(),
                    fb_a.as_mut_ptr(),
                    fg_a.as_mut_ptr(),
                    fv_a.as_mut_ptr(),
                    (&mut p_g_v as *mut u64).cast::<c_void>(),
                    (&mut p_pos as *mut u64).cast::<c_void>(),
                    (&mut p_vel as *mut u64).cast::<c_void>(),
                    (&mut p_c as *mut u64).cast::<c_void>(),
                    (&mut p_f as *mut u64).cast::<c_void>(),
                    (&mut p_vc as *mut u64).cast::<c_void>(),
                    (&mut p_j as *mut u64).cast::<c_void>(),
                ];
                self.rt
                    .launch_kernel(self.fn_g2p, p_grid, block, 0, ptr::null_mut(), &mut params)?;
            }
        }
        self.rt.synchronize()?;
        Ok(total_pcg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mpm_materials::lame_from_e_nu;
    use crate::newton_arch::{NewtonBodySpec, NewtonModelBuilder, NewtonMpmCloudSpec};
    use fg_contact::filter::CollisionGroupMask;
    use fg_contact::pipeline::{PipelineCollider, PipelineMaterial};
    use fg_math::Quat;

    fn make_particle_model(
        positions: Vec<Vec3>,
        vol_each: f64,
        density: f64,
        material: MpmMaterialCfg,
        gravity: Vec3,
        bodies: Vec<NewtonBodySpec>,
        colliders: Vec<PipelineCollider>,
    ) -> NewtonModel {
        let n = positions.len();
        let mut builder = NewtonModelBuilder::new();
        builder.add_world(gravity);
        builder.add_material(PipelineMaterial::default());
        for body in bodies {
            builder.add_body(body);
        }
        for col in colliders {
            builder.add_collider(col);
        }
        builder.add_mpm_cloud(NewtonMpmCloudSpec {
            world_id: 0,
            name: "test_cloud".to_string(),
            positions,
            volumes: vec![vol_each; n],
            density,
            material,
        });
        builder.finalize().expect("valid test NewtonModel")
    }

    #[test]
    fn test_implicit_mpm_large_step_cfl_gt_4() {
        let e = 5.0e5_f64;
        let nu = 0.25_f64;
        let rho = 1600.0_f64;
        let dx = 0.02_f64;
        let dt = 0.005_f64;
        let (mu, lam) = lame_from_e_nu(e, nu);
        let c_p = ((lam + 2.0 * mu) / rho).sqrt();
        let cfl = c_p * dt / dx;
        assert!(cfl > 4.0, "expected CFL > 4, got {cfl}");

        let mut positions = Vec::new();
        for ix in 0..3 {
            for iy in 0..3 {
                for iz in 0..8 {
                    positions.push(Vec3::new(
                        0.02 + f64::from(ix) * 0.01,
                        0.02 + f64::from(iy) * 0.01,
                        0.02 + f64::from(iz) * 0.01,
                    ));
                }
            }
        }
        let mat = MpmMaterialCfg::drucker_prager(e, nu, 32.0, 0.005);
        let model = make_particle_model(
            positions,
            0.01_f64.powi(3),
            rho,
            mat,
            Vec3::new(0.0, 0.0, -9.81),
            Vec::new(),
            Vec::new(),
        );
        let mut s_in = NewtonState::allocate_for(&model);
        let mut s_out = NewtonState::allocate_for(&model);
        let ctrl = NewtonControl::zero_for(&model);
        let contacts = ContactsBuffer::new();

        let mut solver = ImplicitMpmSolverRs::new(ImplicitMpmConfig {
            dx,
            substeps: 1,
            newton_iters: 3,
            pcg_iters: 25,
            pcg_tol: 1e-6,
            damping: 0.5,
            ground_z: 0.0,
            ground_mu: 0.6,
            rigid_mu: 0.5,
            max_active_nodes: 500_000,
            enforce_ground: true,
            advance_rigid_poses: false,
        });

        for _ in 0..20 {
            let stats = solver
                .step(&model, &s_in, &mut s_out, &ctrl, &contacts, dt)
                .expect("implicit MPM step must succeed at CFL > 4");
            assert!(stats.primal_residual.is_finite());
            s_in.swap(&mut s_out);
        }

        assert!(s_in.is_finite(), "particle state became non-finite at CFL={cfl}");
        let max_z = s_in
            .particle_pos
            .iter()
            .map(|p| p.z())
            .fold(f64::NEG_INFINITY, f64::max);
        let min_z = s_in
            .particle_pos
            .iter()
            .map(|p| p.z())
            .fold(f64::INFINITY, f64::min);
        assert!(min_z >= -1e-9, "column penetrated floor: min_z={min_z}");
        assert!(max_z > 0.02 && max_z < 0.25, "column height out of bounds: max_z={max_z}");
    }

    #[test]
    fn test_implicit_mpm_two_way_momentum_conservation() {
        let m_body = 2.0_f64;
        let radius = 0.06_f64;
        let inertia = 0.4 * m_body * radius * radius;
        let body = NewtonBodySpec {
            world_id: 0,
            name: "sphere".to_string(),
            mass: m_body,
            i_body: [inertia; 3],
            initial_pose: Se3::new(Vec3::ZERO, Quat::IDENTITY),
            initial_vel: make_vec6(Vec3::ZERO, Vec3::ZERO),
            is_static: false,
            linear_damping: 0.0,
            angular_damping: 0.0,
        };
        let collider = PipelineCollider {
            body_id: 0,
            world_id: 0,
            shape: NpShape::sphere(radius),
            local_pose: Se3::IDENTITY,
            filter: CollisionGroupMask::default(),
            material_id: 0,
            is_static: false,
            margin: 0.0,
            friction_axis_local: None,
        };

        // Off-center overlapping particle cluster driving both normal impulse and friction torque.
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
        let mat = MpmMaterialCfg::corotated(5.0e4, 0.30);
        let model = make_particle_model(
            positions,
            0.01_f64.powi(3),
            1200.0,
            mat,
            Vec3::ZERO,
            vec![body],
            vec![collider],
        );
        let mut s_in = NewtonState::allocate_for(&model);
        let mut s_out = NewtonState::allocate_for(&model);
        for v in &mut s_in.particle_vel {
            *v = Vec3::new(-2.0, 0.35, -0.15);
        }

        let ctrl = NewtonControl::zero_for(&model);
        let contacts = ContactsBuffer::new();
        let mut solver = ImplicitMpmSolverRs::new(ImplicitMpmConfig {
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
        });

        let (p_before, l_before) = solver.total_momentum(&model, &s_in);
        let stats = solver
            .step(&model, &s_in, &mut s_out, &ctrl, &contacts, 0.002)
            .expect("zero-G coupled step must succeed");
        let (p_after, l_after) = solver.total_momentum(&model, &s_out);

        let (vb_out, wb_out) = vec6_lin_ang(s_out.body_vel[0]);
        assert!(stats.n_contacts > 0, "expected rigid-grid node impacts");
        assert!(vb_out.norm() > 1e-4, "rigid body linear velocity did not respond: {vb_out:?}");
        assert!(wb_out.norm() > 1e-4, "rigid body angular velocity did not respond: {wb_out:?}");
        assert!(
            (p_after - p_before).norm() < 1e-10,
            "linear momentum drift: before={p_before:?}, after={p_after:?}, err={}",
            (p_after - p_before).norm()
        );
        assert!(
            (l_after - l_before).norm() < 1e-10,
            "angular momentum drift: before={l_before:?}, after={l_after:?}, err={}",
            (l_after - l_before).norm()
        );
    }

    #[test]
    fn test_implicit_mpm_gpu_compile_and_step() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => Arc::new(r),
            Err(_) => return,
        };
        let dx = 0.02_f64;
        let mut pos = Vec::new();
        for ix in 0..4 {
            for iy in 0..4 {
                for iz in 0..4 {
                    pos.push(Vec3::new(
                        0.08 + f64::from(ix) * 0.015,
                        0.08 + f64::from(iy) * 0.015,
                        0.04 + f64::from(iz) * 0.015,
                    ));
                }
            }
        }
        let n = pos.len();
        let vel = vec![Vec3::ZERO; n];
        let f = vec![Mat3::IDENTITY; n];
        let c = vec![Mat3::ZERO; n];
        let vc = vec![0.0_f64; n];
        let mass = vec![1600.0 * 0.015_f64.powi(3); n];
        let vol = vec![0.015_f64.powi(3); n];

        let gpu = RustImplicitMpmGpu::new(rt, true, n, [16, 16, 16], dx)
            .expect("newton_implicit_mpm.cu must compile cleanly in FP64");
        gpu.upload_particles(&pos, &vel, &f, &c, &vc, &mass, &vol)
            .expect("upload particles");

        let cfg = ImplicitMpmConfig {
            dx,
            substeps: 1,
            newton_iters: 2,
            pcg_iters: 20,
            pcg_tol: 1e-6,
            damping: 0.5,
            ground_z: 0.0,
            ground_mu: 0.6,
            rigid_mu: 0.5,
            max_active_nodes: 500_000,
            enforce_ground: true,
            advance_rigid_poses: false,
        };
        let mat = MpmMaterialCfg::drucker_prager(5.0e5, 0.25, 32.0, 0.005);
        for _ in 0..5 {
            let _iters = gpu
                .step(&cfg, &mat, Vec3::new(0.0, 0.0, -9.81), 0.005)
                .expect("GPU implicit MPM step must succeed");
        }

        let mut out_pos = vec![Vec3::ZERO; n];
        let mut out_vel = vec![Vec3::ZERO; n];
        let mut out_f = vec![Mat3::IDENTITY; n];
        let mut out_c = vec![Mat3::ZERO; n];
        let mut out_vc = vec![0.0_f64; n];
        let mut out_jp = vec![1.0_f64; n];
        gpu.download_particles(
            &mut out_pos,
            &mut out_vel,
            &mut out_f,
            &mut out_c,
            &mut out_vc,
            &mut out_jp,
        )
        .expect("download particles");

        for i in 0..n {
            assert!(
                out_pos[i].x().is_finite()
                    && out_pos[i].y().is_finite()
                    && out_pos[i].z().is_finite()
                    && out_pos[i].z() >= -1e-9,
                "invalid GPU particle position at {i}: {:?}",
                out_pos[i]
            );
            assert!(
                out_vel[i].x().is_finite()
                    && out_vel[i].y().is_finite()
                    && out_vel[i].z().is_finite(),
                "invalid GPU particle velocity at {i}: {:?}",
                out_vel[i]
            );
            assert!(out_jp[i].is_finite() && out_jp[i] > 0.0, "invalid GPU Jp at {i}");
        }
    }
}
