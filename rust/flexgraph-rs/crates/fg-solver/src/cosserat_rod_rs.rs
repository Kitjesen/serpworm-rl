//! Position and Orientation Based Cosserat Elastic Rod Solver (`Wave 11`).
//!
//! Pure-Rust FP64 port of `flexgraph/continuum/cosserat_rod_gpu.py` (Kugelstadt & Schömer,
//! SCA 2016) using race-free Red-Black Gauss-Seidel XPBD:
//! - Node positions `x [N]`, linear velocities `v [N]`
//! - Element orthonormal material frame quaternions `u [N-1]` (`[x, y, z, w]`) with local
//!   director `d3 = u * (0, 0, 1)` aligned along the rod tangent, and body-frame angular
//!   velocities `w [N-1]`
//! - Physical circular cross-section constants: `A = pi*r^2`, `G = E/(2*(1+nu))`,
//!   `I_x = I_y = pi*r^4/4`, `J_t = pi*r^4/2`
//! - Stretch-shear XPBD constraint (`K_ss = diag(GA, GA, EA)`)
//! - Bend-twist Darboux XPBD constraint (`K_bt = diag(EI_x, EI_y, GJ_t)`) with shortest-arc
//!   quaternion double-cover handling and clamped-to-free boundary quadrature correction
//! - Ground contact + Coulomb friction + Rayon batch stepping
//!
//! Named distinctly from `fg_solver::continuum::DerBeam*` to avoid re-export collisions.

#![allow(clippy::needless_range_loop)]

use fg_math::{Mat3, Quat, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

const EPS_SAFE: f64 = 1e-12;
const EPS_PIVOT: f64 = 1e-24;

/// Configuration parameters for [`CosseratRodSolverRs`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CosseratRodConfig {
    /// Macro time step (s).
    pub dt: f64,
    /// Number of XPBD substeps per macro step.
    pub substeps: usize,
    /// Number of Red-Black Gauss-Seidel XPBD constraint iterations per substep.
    pub xpbd_iters: usize,
    /// XPBD relaxation parameter in `(0, 2]`.
    pub xpbd_omega: f64,
    /// Circular rod cross-section radius `r` (m).
    pub radius: f64,
    /// Material density (kg/m^3).
    pub density: f64,
    /// Young's modulus `E` (Pa).
    pub youngs_modulus: f64,
    /// Poisson's ratio `nu` in `(-1, 0.5)`.
    pub poisson_ratio: f64,
    /// Translational Rayleigh damping (1/s).
    pub rayleigh_alpha: f64,
    /// Rotational damping (1/s).
    pub angular_damping: f64,
    /// Stretch-shear strain-rate damping coefficient.
    pub strain_damping: f64,
    /// Bend-twist strain-rate damping coefficient.
    pub bend_damping: f64,
    /// Ground Coulomb friction coefficient.
    pub sdf_mu: f64,
    /// Flat horizontal ground plane height `z = ground_z` (m).
    pub ground_z: f64,
    /// Enable ground plane contact clamping and friction.
    pub enable_ground_contact: bool,
    /// Linear speed cap (m/s); `<= 0.0` disables clamping.
    pub max_speed: f64,
    /// Angular speed cap (rad/s); `<= 0.0` disables clamping.
    pub max_ang_speed: f64,
    /// Gravity acceleration vector (m/s^2).
    pub gravity: Vec3,
}

impl Default for CosseratRodConfig {
    fn default() -> Self {
        Self {
            dt: 0.002,
            substeps: 10,
            xpbd_iters: 16,
            xpbd_omega: 1.0,
            radius: 0.005,
            density: 1100.0,
            youngs_modulus: 1.0e6,
            poisson_ratio: 0.35,
            rayleigh_alpha: 1.5,
            angular_damping: 1.5,
            strain_damping: 0.0,
            bend_damping: 0.0,
            sdf_mu: 0.5,
            ground_z: 0.0,
            enable_ground_contact: true,
            max_speed: 50.0,
            max_ang_speed: 0.0,
            gravity: Vec3::new(0.0, 0.0, -9.81),
        }
    }
}

/// Dynamic state of a single quaternion-framed Cosserat elastic rod.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CosseratRodState {
    /// Node positions `[N]`.
    pub x: Vec<Vec3>,
    /// Node linear velocities `[N]`.
    pub v: Vec<Vec3>,
    /// Element orthonormal material frame quaternions `[M = N - 1]` (`[x, y, z, w]`).
    pub u: Vec<Quat>,
    /// Element body-frame angular velocities `[M]`.
    pub w: Vec<Vec3>,
    /// Node pin flags `[N]`.
    pub node_pin_mask: Vec<bool>,
    /// Pinned target node positions `[N]`.
    pub node_pin_pos: Vec<Vec3>,
    /// Element orientation pin flags `[M]`.
    pub elem_pin_mask: Vec<bool>,
    /// Pinned target element quaternions `[M]`.
    pub elem_pin_quat: Vec<Quat>,
    x_prev: Vec<Vec3>,
    u_prev: Vec<Quat>,
    lam_ss: Vec<Vec3>,
    lam_bt: Vec<Vec3>,
}

impl CosseratRodState {
    /// Initialize state from rest node positions and element quaternions.
    pub fn from_rest(rest_pos: Vec<Vec3>, rest_quat: Vec<Quat>) -> Result<Self, String> {
        let n = rest_pos.len();
        if n < 2 {
            return Err(format!("rest_pos must have >= 2 nodes, got {n}"));
        }
        let m = n - 1;
        if rest_quat.len() != m {
            return Err(format!(
                "rest_quat length {} must equal N - 1 ({m})",
                rest_quat.len()
            ));
        }
        let j = m.saturating_sub(1);
        let u: Vec<Quat> = rest_quat.into_iter().map(|q| q.normalized()).collect();
        Ok(Self {
            x_prev: rest_pos.clone(),
            u_prev: u.clone(),
            node_pin_pos: rest_pos.clone(),
            elem_pin_quat: u.clone(),
            x: rest_pos,
            v: vec![Vec3::ZERO; n],
            u,
            w: vec![Vec3::ZERO; m],
            node_pin_mask: vec![false; n],
            elem_pin_mask: vec![false; m],
            lam_ss: vec![Vec3::ZERO; m],
            lam_bt: vec![Vec3::ZERO; j],
        })
    }

    /// Pin selected nodes and/or element orientations to target values (defaults to current).
    pub fn set_pins(
        &mut self,
        node_mask: Option<&[bool]>,
        node_pos: Option<&[Vec3]>,
        elem_mask: Option<&[bool]>,
        elem_quat: Option<&[Quat]>,
    ) -> Result<(), String> {
        let n = self.x.len();
        let m = self.u.len();
        if let Some(nm) = node_mask {
            if nm.len() != n {
                return Err(format!("node_mask len {} != N ({n})", nm.len()));
            }
            self.node_pin_mask.copy_from_slice(nm);
            if let Some(np) = node_pos {
                if np.len() != n {
                    return Err(format!("node_pos len {} != N ({n})", np.len()));
                }
                self.node_pin_pos.copy_from_slice(np);
            } else {
                self.node_pin_pos.copy_from_slice(&self.x);
            }
            for i in 0..n {
                if self.node_pin_mask[i] {
                    self.x[i] = self.node_pin_pos[i];
                    self.v[i] = Vec3::ZERO;
                }
            }
        }
        if let Some(em) = elem_mask {
            if em.len() != m {
                return Err(format!("elem_mask len {} != M ({m})", em.len()));
            }
            self.elem_pin_mask.copy_from_slice(em);
            if let Some(eq) = elem_quat {
                if eq.len() != m {
                    return Err(format!("elem_quat len {} != M ({m})", eq.len()));
                }
                for k in 0..m {
                    self.elem_pin_quat[k] = eq[k].normalized();
                }
            } else {
                self.elem_pin_quat.copy_from_slice(&self.u);
            }
            for k in 0..m {
                if self.elem_pin_mask[k] {
                    self.u[k] = self.elem_pin_quat[k];
                    self.w[k] = Vec3::ZERO;
                }
            }
        }
        Ok(())
    }

    /// Return element midpoint coordinates `[M]`.
    pub fn element_centers(&self) -> Vec<Vec3> {
        (0..self.u.len())
            .map(|i| (self.x[i] + self.x[i + 1]) * 0.5)
            .collect()
    }

    /// Return orthonormal material directors `(d1, d2, d3)` for each element.
    pub fn element_directors(&self) -> (Vec<Vec3>, Vec<Vec3>, Vec<Vec3>) {
        let m = self.u.len();
        let mut d1 = Vec::with_capacity(m);
        let mut d2 = Vec::with_capacity(m);
        let mut d3 = Vec::with_capacity(m);
        for q in &self.u {
            let rm = q.to_mat3();
            d1.push(rm.col(0));
            d2.push(rm.col(1));
            d3.push(rm.col(2));
        }
        (d1, d2, d3)
    }

    /// Maximum deviation `| ||u_i|| - 1 |` across all element quaternions.
    pub fn max_quat_norm_error(&self) -> f64 {
        self.u
            .iter()
            .map(|q| (q.norm() - 1.0).abs())
            .fold(0.0_f64, f64::max)
    }

    /// Verify all nodal/element positions, velocities, quaternions, and angular velocities are finite.
    pub fn is_finite(&self) -> bool {
        self.x
            .iter()
            .all(|p| p.x().is_finite() && p.y().is_finite() && p.z().is_finite())
            && self
                .v
                .iter()
                .all(|p| p.x().is_finite() && p.y().is_finite() && p.z().is_finite())
            && self
                .u
                .iter()
                .all(|q| q.0.iter().all(|c| c.is_finite()))
            && self
                .w
                .iter()
                .all(|p| p.x().is_finite() && p.y().is_finite() && p.z().is_finite())
    }
}

/// Unit quaternion `[x, y, z, w]` rotating `(0, 0, 1)` onto unit `axis`,
/// matching `_quat_from_z_to_vec` in `cosserat_rod_gpu.py`.
#[inline]
fn quat_from_z_to_vec(axis: Vec3) -> Quat {
    let ax = axis.normalized();
    let c = ax.z();
    if c > 1.0 - 1e-12 {
        Quat::IDENTITY
    } else if c < -1.0 + 1e-12 {
        Quat::new(1.0, 0.0, 0.0, 0.0)
    } else {
        Quat::new(-ax.y(), ax.x(), 0.0, 1.0 + c).normalized()
    }
}

/// Body-frame quaternion exponential update `u_new = normalize(u * exp(dth))`.
#[inline]
fn qexp_body(u: Quat, dth: Vec3) -> Quat {
    u.mul(Quat::exp(dth)).normalized()
}

/// Generate rest positions, material quaternions (`[x, y, z, w]`), and segment lengths
/// for a straight Cosserat rod matching `make_straight_rod` in `cosserat_rod_gpu.py`.
pub fn make_straight_rod(
    n_nodes: usize,
    length: f64,
    axis: Vec3,
    origin: Vec3,
    twist_rad: f64,
) -> Result<(Vec<Vec3>, Vec<Quat>, Vec<f64>), String> {
    if n_nodes < 2 {
        return Err(format!("n_nodes must be >= 2, got {n_nodes}"));
    }
    if !(length.is_finite() && length > 0.0) {
        return Err(format!("length must be > 0, got {length}"));
    }
    let ax_n = axis.norm();
    if !(ax_n.is_finite() && ax_n > 1e-12) {
        return Err("axis must be finite and non-zero".to_string());
    }
    let ax = axis / ax_n;
    let m = n_nodes - 1;
    let pos: Vec<Vec3> = (0..n_nodes)
        .map(|i| origin + ax * (length * (i as f64) / (m as f64)))
        .collect();
    let q_align = quat_from_z_to_vec(ax);
    let mut elem_quat = Vec::with_capacity(m);
    if twist_rad.abs() > 0.0 {
        for k in 0..m {
            let phi = twist_rad * ((k as f64 + 0.5) / (m as f64));
            let half = 0.5 * phi;
            let q_twist = Quat::new(0.0, 0.0, half.sin(), half.cos());
            elem_quat.push(q_align.mul(q_twist).normalized());
        }
    } else {
        elem_quat.resize(m, q_align);
    }
    let rest_len = vec![length / (m as f64); m];
    Ok((pos, elem_quat, rest_len))
}

/// Trace-normalized symmetric 3x3 solve `S * out = rhs` with diagonal fallback,
/// matching `cosserat_solve3x3` in `cosserat_rod_gpu.py`.
#[inline]
fn solve_3x3_trace_scaled(s: Mat3, rhs: Vec3) -> Vec3 {
    let tr = s.trace();
    if tr.is_finite() && tr > EPS_PIVOT {
        let scale = 3.0 / tr;
        let sn = s * scale;
        if let Some(sn_inv) = sn.inv() {
            let out = sn_inv.mul_vec(rhs) * scale;
            if out.x().is_finite() && out.y().is_finite() && out.z().is_finite() {
                return out;
            }
        }
    }
    Vec3::new(
        if s.0[0][0] > EPS_PIVOT { rhs.x() / s.0[0][0] } else { 0.0 },
        if s.0[1][1] > EPS_PIVOT { rhs.y() / s.0[1][1] } else { 0.0 },
        if s.0[2][2] > EPS_PIVOT { rhs.z() / s.0[2][2] } else { 0.0 },
    )
}

/// Accumulate `(w_r I + s_v [v]_x) * diag(w) * (w_r I - s_v [v]_x)` into symmetric `S`,
/// matching `accum_darboux_inertia` in `cosserat_rod_gpu.py`.
#[inline]
fn accum_darboux_inertia(wr: f64, v: Vec3, s_v: f64, w_i: Vec3, scale_g: f64, s: &mut Mat3) {
    let vx = s_v * v.x();
    let vy = s_v * v.y();
    let vz = s_v * v.z();
    let w0 = scale_g * w_i.x();
    let w1 = scale_g * w_i.y();
    let w2 = scale_g * w_i.z();
    let wr2 = wr * wr;

    s.0[0][0] += wr2 * w0 + vz * vz * w1 + vy * vy * w2;
    s.0[1][1] += vz * vz * w0 + wr2 * w1 + vx * vx * w2;
    s.0[2][2] += vy * vy * w0 + vx * vx * w1 + wr2 * w2;

    let s01 = wr * vz * (w0 - w1) - vx * vy * w2;
    let s02 = wr * vy * (w2 - w0) - vx * vz * w1;
    let s12 = wr * vx * (w1 - w2) - vy * vz * w0;
    s.0[0][1] += s01;
    s.0[1][0] += s01;
    s.0[0][2] += s02;
    s.0[2][0] += s02;
    s.0[1][2] += s12;
    s.0[2][1] += s12;
}

/// CPU FP64 Cosserat Elastic Rod Solver supporting single and Rayon-batched stepping.
#[derive(Clone, Debug)]
pub struct CosseratRodSolverRs {
    pub config: CosseratRodConfig,
    pub n_nodes: usize,
    pub n_elems: usize,
    pub n_joints: usize,
    pub area: f64,
    pub shear_modulus: f64,
    pub i_x: f64,
    pub i_y: f64,
    pub j_t: f64,
    pub ea: f64,
    pub ga: f64,
    pub ei_x: f64,
    pub ei_y: f64,
    pub gj_t: f64,
    pub rest_pos: Vec<Vec3>,
    pub rest_quat: Vec<Quat>,
    pub rest_len: Vec<f64>,
    pub rest_phi: Vec<Vec3>,
    pub rest_darboux: Vec<Vec3>,
    pub node_mass: Vec<f64>,
    pub inv_node_mass: Vec<f64>,
    pub elem_inertia: Vec<Vec3>,
    pub inv_elem_inertia: Vec<Vec3>,
}

impl CosseratRodSolverRs {
    /// Construct a Cosserat rod solver from rest geometry and material configuration.
    pub fn new(
        rest_pos: Vec<Vec3>,
        rest_quat: Option<Vec<Quat>>,
        rest_len: Option<Vec<f64>>,
        config: CosseratRodConfig,
    ) -> Result<Self, String> {
        if config.xpbd_iters < 1 {
            return Err(format!("xpbd_iters must be >= 1, got {}", config.xpbd_iters));
        }
        if !(config.xpbd_omega > 0.0 && config.xpbd_omega <= 2.0) {
            return Err(format!(
                "xpbd_omega must lie in (0, 2], got {}",
                config.xpbd_omega
            ));
        }
        if !(config.radius.is_finite()
            && config.radius > 0.0
            && config.density.is_finite()
            && config.density > 0.0
            && config.youngs_modulus.is_finite()
            && config.youngs_modulus > 0.0)
        {
            return Err("radius, density, and youngs_modulus must be finite and strictly positive".to_string());
        }
        if !(config.poisson_ratio > -1.0 && config.poisson_ratio < 0.5) {
            return Err(format!(
                "poisson_ratio must lie in (-1, 0.5), got {}",
                config.poisson_ratio
            ));
        }
        let n_nodes = rest_pos.len();
        if n_nodes < 2 {
            return Err(format!("rest_pos must have >= 2 nodes, got {n_nodes}"));
        }
        let n_elems = n_nodes - 1;
        let n_joints = n_elems.saturating_sub(1);

        let r = config.radius;
        let e = config.youngs_modulus;
        let nu = config.poisson_ratio;
        let area = PI * r * r;
        let shear_modulus = e / (2.0 * (1.0 + nu));
        let i_x = 0.25 * PI * r.powi(4);
        let i_y = i_x;
        let j_t = 0.5 * PI * r.powi(4);
        let ea = e * area;
        let ga = shear_modulus * area;
        let ei_x = e * i_x;
        let ei_y = e * i_y;
        let gj_t = shear_modulus * j_t;

        let diffs: Vec<Vec3> = (0..n_elems)
            .map(|k| rest_pos[k + 1] - rest_pos[k])
            .collect();
        let rlen: Vec<f64> = match rest_len {
            Some(rl) => {
                if rl.len() != n_elems {
                    return Err(format!("rest_len length {} != M ({n_elems})", rl.len()));
                }
                for (k, &li) in rl.iter().enumerate() {
                    if !li.is_finite() || li < 0.0 {
                        return Err(format!("rest_len[{k}] must be finite and >= 0, got {li}"));
                    }
                }
                rl
            }
            None => diffs.iter().map(|d| d.norm().max(1e-9)).collect(),
        };

        let rquat: Vec<Quat> = match rest_quat {
            Some(rq) => {
                if rq.len() != n_elems {
                    return Err(format!("rest_quat length {} != M ({n_elems})", rq.len()));
                }
                rq.into_iter().map(|q| q.normalized()).collect()
            }
            None => {
                let mut qs = Vec::with_capacity(n_elems);
                for (k, d) in diffs.iter().enumerate() {
                    let dn = d.norm();
                    let t_dir = if dn > 1e-12 { *d / dn } else { Vec3::EX };
                    if k == 0 {
                        qs.push(quat_from_z_to_vec(t_dir));
                    } else {
                        let q_prev = qs[k - 1];
                        let z_prev = q_prev.rotate(Vec3::EZ);
                        let c = z_prev.dot(t_dir).clamp(-1.0, 1.0);
                        if c > 1.0 - 1e-12 {
                            qs.push(q_prev);
                        } else if c < -1.0 + 1e-12 {
                            qs.push(quat_from_z_to_vec(t_dir));
                        } else {
                            let cr = z_prev.cross(t_dir);
                            let dq = Quat::new(cr.x(), cr.y(), cr.z(), 1.0 + c).normalized();
                            qs.push(dq.mul(q_prev).normalized());
                        }
                    }
                }
                qs
            }
        };

        let mut rest_phi = Vec::with_capacity(n_joints);
        let mut rest_darboux = Vec::with_capacity(n_joints);
        for j in 0..n_joints {
            let ua = rquat[j];
            let ub = rquat[j + 1];
            let s = if ua.dot(ub) >= 0.0 { 1.0 } else { -1.0 };
            let ub_s = Quat::new(s * ub.0[0], s * ub.0[1], s * ub.0[2], s * ub.0[3]);
            let q_rel = ua.conj().mul(ub_s);
            let phi = q_rel.vec() * 2.0;
            let l_bar = 0.5 * (rlen[j] + rlen[j + 1]);
            rest_phi.push(phi);
            rest_darboux.push(phi / l_bar.max(EPS_SAFE));
        }

        let mut node_mass = vec![0.0; n_nodes];
        let mut elem_inertia = Vec::with_capacity(n_elems);
        let mut inv_elem_inertia = Vec::with_capacity(n_elems);
        for i in 0..n_elems {
            let li = rlen[i];
            let m_e = config.density * area * li;
            node_mass[i] += 0.5 * m_e;
            node_mass[i + 1] += 0.5 * m_e;
            let i1 = (m_e * (0.25 * r * r + (li * li) / 12.0)).max(1e-18);
            let i3 = (0.5 * m_e * r * r).max(0.02 * i1).max(1e-18);
            elem_inertia.push(Vec3::new(i1, i1, i3));
            inv_elem_inertia.push(Vec3::new(1.0 / i1, 1.0 / i1, 1.0 / i3));
        }
        let inv_node_mass: Vec<f64> = node_mass
            .iter()
            .map(|&m| {
                if m > 0.0 && m.is_finite() {
                    1.0 / m.max(EPS_SAFE)
                } else {
                    0.0
                }
            })
            .collect();
        for m in &mut node_mass {
            if *m > 0.0 && m.is_finite() {
                *m = m.max(EPS_SAFE);
            } else {
                *m = 0.0;
            }
        }

        Ok(Self {
            config,
            n_nodes,
            n_elems,
            n_joints,
            area,
            shear_modulus,
            i_x,
            i_y,
            j_t,
            ea,
            ga,
            ei_x,
            ei_y,
            gj_t,
            rest_pos,
            rest_quat: rquat,
            rest_len: rlen,
            rest_phi,
            rest_darboux,
            node_mass,
            inv_node_mass,
            elem_inertia,
            inv_elem_inertia,
        })
    }

    /// Create a fresh [`CosseratRodState`] initialized at the solver's rest configuration.
    pub fn initial_state(&self) -> CosseratRodState {
        CosseratRodState::from_rest(self.rest_pos.clone(), self.rest_quat.clone())
            .expect("rest state already validated")
    }

    /// Evaluate `(stretch_shear_energy, bend_twist_energy, gravity_potential_energy)`.
    pub fn energies(&self, state: &CosseratRodState) -> (f64, f64, f64) {
        let mut e_ss = 0.0;
        let k_ss = [self.ga, self.ga, self.ea];
        for i in 0..self.n_elems {
            let l_i = self.rest_len[i];
            if l_i <= EPS_SAFE {
                continue;
            }
            let rm = state.u[i].to_mat3();
            let c_w = (state.x[i + 1] - state.x[i]) - rm.col(2) * l_i;
            for r in 0..3 {
                let eps_r = rm.col(r).dot(c_w) / l_i;
                e_ss += 0.5 * k_ss[r] * eps_r * eps_r * l_i;
            }
        }

        let mut e_bt = 0.0;
        let k_bt = [self.ei_x, self.ei_y, self.gj_t];
        for j in 0..self.n_joints {
            if self.rest_len[j] <= EPS_SAFE || self.rest_len[j + 1] <= EPS_SAFE {
                continue;
            }
            let ua = state.u[j];
            let ub = state.u[j + 1];
            let s = if ua.dot(ub) >= 0.0 { 1.0 } else { -1.0 };
            let ub_s = Quat::new(s * ub.0[0], s * ub.0[1], s * ub.0[2], s * ub.0[3]);
            let q_rel = ua.conj().mul(ub_s);
            let c_phi = q_rel.vec() * 2.0 - self.rest_phi[j];
            let l_bar = (0.5 * (self.rest_len[j] + self.rest_len[j + 1])).max(EPS_SAFE);
            for k in 0..3 {
                let kap = c_phi.0[k] / l_bar;
                e_bt += 0.5 * k_bt[k] * kap * kap * l_bar;
            }
        }

        let mut e_grav = 0.0;
        for i in 0..self.n_nodes {
            e_grav -= self.node_mass[i] * self.config.gravity.dot(state.x[i]);
        }

        (e_ss, e_bt, e_grav)
    }

    fn predict(
        &self,
        state: &mut CosseratRodState,
        dt_sub: f64,
        ext_forces: Option<&[Vec3]>,
        ext_torques: Option<&[Vec3]>,
    ) {
        if !(dt_sub.is_finite() && dt_sub > 0.0) {
            return;
        }
        let ra = if self.config.rayleigh_alpha.is_finite() {
            self.config.rayleigh_alpha.max(0.0)
        } else {
            0.0
        };
        let ad = if self.config.angular_damping.is_finite() {
            self.config.angular_damping.max(0.0)
        } else {
            0.0
        };
        let damp_v = 1.0 / (1.0 + ra * dt_sub);
        let damp_w = 1.0 / (1.0 + ad * dt_sub);
        let g = self.config.gravity;
        let max_sp = self.config.max_speed;
        let max_ang = self.config.max_ang_speed;

        for i in 0..self.n_nodes {
            if state.node_pin_mask[i] {
                let p = state.node_pin_pos[i];
                state.x_prev[i] = p;
                state.x[i] = p;
                state.v[i] = Vec3::ZERO;
                continue;
            }
            if self.inv_node_mass[i] <= 0.0 {
                state.x_prev[i] = state.x[i];
                state.v[i] = Vec3::ZERO;
                continue;
            }
            let x0 = state.x[i];
            state.x_prev[i] = x0;
            let f_ext = ext_forces.map_or(Vec3::ZERO, |ef| ef[i]);
            let acc = g + f_ext * self.inv_node_mass[i];
            let mut vn = state.v[i] * damp_v + acc * dt_sub;
            if max_sp > 0.0 && max_sp.is_finite() {
                let sp2 = vn.norm_sq();
                if !sp2.is_finite() {
                    vn = Vec3::ZERO;
                } else if sp2 > max_sp * max_sp {
                    vn = vn * (max_sp / sp2.sqrt());
                }
            }
            state.x[i] = x0 + vn * dt_sub;
        }

        let w_cap_base = 1.2 / dt_sub.max(1e-9);
        let w_cap = if max_ang > 0.0 && max_ang.is_finite() {
            w_cap_base.min(max_ang)
        } else {
            w_cap_base
        };
        for i in 0..self.n_elems {
            if state.elem_pin_mask[i] {
                let pq = state.elem_pin_quat[i].normalized();
                state.u_prev[i] = pq;
                state.u[i] = pq;
                state.w[i] = Vec3::ZERO;
            } else {
                let u0 = state.u[i].normalized();
                state.u_prev[i] = u0;
                let wc = state.w[i];
                let inv_i = self.inv_elem_inertia[i];
                let i_b = self.elem_inertia[i];
                let tau_loc = ext_torques.map_or(Vec3::ZERO, |et| u0.inv_rotate(et[i]));
                let iw = Vec3::new(i_b.x() * wc.x(), i_b.y() * wc.y(), i_b.z() * wc.z());
                let wx_iw = wc.cross(iw);
                let mut wp = Vec3::new(
                    wc.x() * damp_w + dt_sub * inv_i.x() * (tau_loc.x() - wx_iw.x()),
                    wc.y() * damp_w + dt_sub * inv_i.y() * (tau_loc.y() - wx_iw.y()),
                    wc.z() * damp_w + dt_sub * inv_i.z() * (tau_loc.z() - wx_iw.z()),
                );
                let wm2 = wp.norm_sq();
                if !wm2.is_finite() {
                    wp = Vec3::ZERO;
                } else if wm2 > w_cap * w_cap {
                    wp = wp * (w_cap / wm2.sqrt());
                }
                state.u[i] = qexp_body(u0, wp * dt_sub);
            }
            state.lam_ss[i] = Vec3::ZERO;
        }
        for j in 0..self.n_joints {
            state.lam_bt[j] = Vec3::ZERO;
        }
    }

    fn solve_stretch_shear_one(&self, state: &mut CosseratRodState, i: usize, dt_sub: f64) {
        let a = i;
        let b = i + 1;
        let w_a = if state.node_pin_mask[a] {
            0.0
        } else {
            self.inv_node_mass[a]
        };
        let w_b = if state.node_pin_mask[b] {
            0.0
        } else {
            self.inv_node_mass[b]
        };
        let e_pin = state.elem_pin_mask[i];
        let inv_i = self.inv_elem_inertia[i];
        let w_u0 = if e_pin { 0.0 } else { inv_i.x() };
        let w_u1 = if e_pin { 0.0 } else { inv_i.y() };
        if w_a + w_b <= EPS_PIVOT && e_pin {
            return;
        }
        let l_i = self.rest_len[i];
        if l_i <= EPS_SAFE {
            return;
        }

        let xa = state.x[a];
        let xb = state.x[b];
        let uc = state.u[i].normalized();
        let rm = uc.to_mat3();
        let d1 = rm.col(0);
        let d2 = rm.col(1);
        let d3 = rm.col(2);

        let c_w = (xb - xa) - d3 * l_i;
        let c_loc = [d1.dot(c_w), d2.dot(c_w), d3.dot(c_w)];
        let lam_w = state.lam_ss[i];
        let lam_loc = [d1.dot(lam_w), d2.dot(lam_w), d3.dot(lam_w)];

        let mut dc_loc = [0.0; 3];
        if self.config.strain_damping > 0.0 {
            let d3p = state.u_prev[i].rotate(Vec3::EZ);
            let cp_w = (state.x_prev[b] - state.x_prev[a]) - d3p * l_i;
            let dc_w = c_w - cp_w;
            dc_loc[0] = d1.dot(dc_w);
            dc_loc[1] = d2.dot(dc_w);
            dc_loc[2] = d3.dot(dc_w);
        }

        let dt2 = (dt_sub * dt_sub).max(EPS_PIVOT);
        let k_ss = [self.ga, self.ga, self.ea];
        let l2 = l_i * l_i;
        let w_rot = [w_u1 * l2, w_u0 * l2, 0.0];
        let w_lin = w_a + w_b;

        let mut d_lam_loc = [0.0; 3];
        for r in 0..3 {
            if k_ss[r] <= 0.0 {
                continue;
            }
            let alpha_tilde = l_i / (k_ss[r] * dt2).max(EPS_PIVOT);
            let gamma = if self.config.strain_damping > 0.0 {
                (self.config.strain_damping / (k_ss[r] * dt_sub).max(1e-18)).min(0.25)
            } else {
                0.0
            };
            let denom = (1.0 + gamma) * (w_lin + w_rot[r]) + alpha_tilde;
            if !denom.is_finite() || denom <= EPS_PIVOT {
                continue;
            }
            let dl = self.config.xpbd_omega
                * (-(c_loc[r] + alpha_tilde * lam_loc[r] + gamma * dc_loc[r]))
                / denom;
            if dl.is_finite() {
                d_lam_loc[r] = dl;
            }
        }

        let d_lam_w = d1 * d_lam_loc[0] + d2 * d_lam_loc[1] + d3 * d_lam_loc[2];
        state.lam_ss[i] = lam_w + d_lam_w;
        if w_a > 0.0 {
            state.x[a] = xa - d_lam_w * w_a;
        }
        if w_b > 0.0 {
            state.x[b] = xb + d_lam_w * w_b;
        }
        if !e_pin {
            let dth = Vec3::new(w_u0 * l_i * d_lam_loc[1], -w_u1 * l_i * d_lam_loc[0], 0.0);
            state.u[i] = qexp_body(uc, dth);
        }
    }

    fn solve_bend_twist_one(&self, state: &mut CosseratRodState, j: usize, dt_sub: f64) {
        let ia = j;
        let ib = j + 1;
        if self.rest_len[ia] <= EPS_SAFE || self.rest_len[ib] <= EPS_SAFE {
            return;
        }
        let pin_a = state.elem_pin_mask[ia];
        let pin_b = state.elem_pin_mask[ib];
        if pin_a && pin_b {
            return;
        }
        let wa = if pin_a {
            Vec3::ZERO
        } else {
            self.inv_elem_inertia[ia]
        };
        let wb = if pin_b {
            Vec3::ZERO
        } else {
            self.inv_elem_inertia[ib]
        };

        let ua = state.u[ia].normalized();
        let ub = state.u[ib].normalized();
        let s_ab = if ua.dot(ub) >= 0.0 { 1.0 } else { -1.0 };
        let ub_s = Quat::new(s_ab * ub.0[0], s_ab * ub.0[1], s_ab * ub.0[2], s_ab * ub.0[3]);
        let q_rel = ua.conj().mul(ub_s);
        let vr = q_rel.vec();
        let wr = q_rel.w();

        let c_phi = vr * 2.0 - self.rest_phi[j];

        let mut dc_phi = Vec3::ZERO;
        if self.config.bend_damping > 0.0 {
            let uap = state.u_prev[ia];
            let ubp = state.u_prev[ib];
            let sp = if uap.dot(ubp) >= 0.0 { 1.0 } else { -1.0 };
            let ubp_s = Quat::new(sp * ubp.0[0], sp * ubp.0[1], sp * ubp.0[2], sp * ubp.0[3]);
            let qrp = uap.conj().mul(ubp_s);
            dc_phi = (vr - qrp.vec()) * 2.0;
        }

        let l_bar = 0.5 * (self.rest_len[ia] + self.rest_len[ib]);
        // Boundary quadrature correction at clamped-to-free element interface
        let l_eff_bend = if pin_a != pin_b { 1.55 * l_bar } else { l_bar };
        let l_eff_twist = if pin_a != pin_b { 1.75 * l_bar } else { l_bar };
        let l_eff = [l_eff_bend, l_eff_bend, l_eff_twist];
        let k_bt = [self.ei_x, self.ei_y, self.gj_t];
        let dt2 = (dt_sub * dt_sub).max(EPS_PIVOT);

        let mut alpha_t = [0.0; 3];
        let mut gamma_t = [0.0; 3];
        for k in 0..3 {
            alpha_t[k] = l_eff[k] / (k_bt[k] * dt2).max(EPS_PIVOT);
            gamma_t[k] = if self.config.bend_damping > 0.0 {
                (self.config.bend_damping / (k_bt[k] * dt_sub).max(1e-18)).min(0.25)
            } else {
                0.0
            };
        }

        let mut s = Mat3::diag(alpha_t);
        let g_avg = 1.0 + (gamma_t[0] + gamma_t[1] + gamma_t[2]) / 3.0;
        if !pin_a {
            accum_darboux_inertia(wr, vr, -1.0, wa, g_avg, &mut s);
        }
        if !pin_b {
            accum_darboux_inertia(wr, vr, 1.0, wb, g_avg, &mut s);
        }

        let lam = state.lam_bt[j];
        let rhs = Vec3::new(
            self.config.xpbd_omega * (-(c_phi.x() + alpha_t[0] * lam.x() + gamma_t[0] * dc_phi.x())),
            self.config.xpbd_omega * (-(c_phi.y() + alpha_t[1] * lam.y() + gamma_t[1] * dc_phi.y())),
            self.config.xpbd_omega * (-(c_phi.z() + alpha_t[2] * lam.z() + gamma_t[2] * dc_phi.z())),
        );
        let d_lam = solve_3x3_trace_scaled(s, rhs);
        if !(d_lam.x().is_finite() && d_lam.y().is_finite() && d_lam.z().is_finite()) {
            return;
        }
        state.lam_bt[j] = lam + d_lam;

        let vxdl = vr.cross(d_lam);
        if !pin_a {
            let dth_a = Vec3::new(
                -wa.x() * (wr * d_lam.x() + vxdl.x()),
                -wa.y() * (wr * d_lam.y() + vxdl.y()),
                -wa.z() * (wr * d_lam.z() + vxdl.z()),
            );
            if dth_a.x().is_finite() && dth_a.y().is_finite() && dth_a.z().is_finite() {
                state.u[ia] = qexp_body(ua, dth_a);
            }
        }
        if !pin_b {
            let dth_b = Vec3::new(
                wb.x() * (wr * d_lam.x() - vxdl.x()),
                wb.y() * (wr * d_lam.y() - vxdl.y()),
                wb.z() * (wr * d_lam.z() - vxdl.z()),
            );
            if dth_b.x().is_finite() && dth_b.y().is_finite() && dth_b.z().is_finite() {
                state.u[ib] = qexp_body(ub, dth_b);
            }
        }
    }

    fn apply_ground_contact(&self, state: &mut CosseratRodState) {
        if !self.config.enable_ground_contact {
            return;
        }
        let r = self.config.radius;
        let gz = self.config.ground_z;
        let mu = self.config.sdf_mu;
        for i in 0..self.n_nodes {
            if state.node_pin_mask[i] {
                state.x[i] = state.node_pin_pos[i];
                continue;
            }
            if self.inv_node_mass[i] <= 0.0 {
                continue;
            }
            let mut p = state.x[i];
            let pen = r - (p.z() - gz);
            if pen > 0.0 {
                p.0[2] += pen;
                let dx = p - state.x_prev[i];
                let dt_mag = dx.x().hypot(dx.y());
                if mu.is_finite() && mu > 0.0 && dt_mag.is_finite() && dt_mag > EPS_SAFE {
                    let fric = (mu * pen).min(dt_mag);
                    let sc = -fric / dt_mag;
                    p.0[0] += sc * dx.x();
                    p.0[1] += sc * dx.y();
                }
                state.x[i] = p;
            }
        }
    }

    fn finalize(&self, state: &mut CosseratRodState, dt_sub: f64) {
        if !(dt_sub.is_finite() && dt_sub > 0.0) {
            return;
        }
        let inv_dt = 1.0 / dt_sub.max(EPS_SAFE);
        let max_sp = self.config.max_speed;
        let max_ang = self.config.max_ang_speed;

        for i in 0..self.n_nodes {
            if state.node_pin_mask[i] {
                state.x[i] = state.node_pin_pos[i];
                state.v[i] = Vec3::ZERO;
                continue;
            }
            if self.inv_node_mass[i] <= 0.0 {
                state.v[i] = Vec3::ZERO;
                continue;
            }
            let mut vn = (state.x[i] - state.x_prev[i]) * inv_dt;
            if max_sp > 0.0 && max_sp.is_finite() {
                let sp2 = vn.norm_sq();
                if !sp2.is_finite() {
                    vn = Vec3::ZERO;
                } else if sp2 > max_sp * max_sp {
                    vn = vn * (max_sp / sp2.sqrt());
                }
            }
            state.v[i] = vn;
        }

        for i in 0..self.n_elems {
            if state.elem_pin_mask[i] {
                state.u[i] = state.elem_pin_quat[i].normalized();
                state.w[i] = Vec3::ZERO;
                continue;
            }
            let uc = state.u[i].normalized();
            state.u[i] = uc;
            let dq = state.u_prev[i].conj().mul(uc);
            let s = if dq.w() < 0.0 { -1.0 } else { 1.0 };
            let mut wc = dq.vec() * (2.0 * s * inv_dt);
            if max_ang > 0.0 && max_ang.is_finite() {
                let w2 = wc.norm_sq();
                if !w2.is_finite() {
                    wc = Vec3::ZERO;
                } else if w2 > max_ang * max_ang {
                    wc = wc * (max_ang / w2.sqrt());
                }
            }
            state.w[i] = wc;
        }
    }

    /// Advance a single Cosserat rod state over `dt` (defaults to `config.dt`).
    pub fn step(
        &self,
        state: &mut CosseratRodState,
        dt: Option<f64>,
        ext_forces: Option<&[Vec3]>,
        ext_torques: Option<&[Vec3]>,
        substeps: Option<usize>,
    ) -> Result<(), String> {
        if state.x.len() != self.n_nodes || state.u.len() != self.n_elems {
            return Err("state dimensions do not match solver topology".to_string());
        }
        if let Some(ef) = ext_forces {
            if ef.len() != self.n_nodes {
                return Err(format!("ext_forces len {} != N ({})", ef.len(), self.n_nodes));
            }
        }
        if let Some(et) = ext_torques {
            if et.len() != self.n_elems {
                return Err(format!("ext_torques len {} != M ({})", et.len(), self.n_elems));
            }
        }
        let dt_tot = dt.unwrap_or(self.config.dt);
        if !(dt_tot.is_finite() && dt_tot >= 0.0) {
            return Err(format!("dt must be finite and >= 0, got {dt_tot}"));
        }
        if dt_tot == 0.0 {
            return Ok(());
        }
        let n_sub = substeps.unwrap_or(self.config.substeps).max(1);
        let dt_sub = dt_tot / (n_sub as f64);

        for _ in 0..n_sub {
            self.predict(state, dt_sub, ext_forces, ext_torques);
            for _ in 0..self.config.xpbd_iters {
                for parity in 0..2 {
                    let mut i = parity;
                    while i < self.n_elems {
                        self.solve_stretch_shear_one(state, i, dt_sub);
                        i += 2;
                    }
                }
                for parity in 0..2 {
                    let mut j = parity;
                    while j < self.n_joints {
                        self.solve_bend_twist_one(state, j, dt_sub);
                        j += 2;
                    }
                }
                self.apply_ground_contact(state);
            }
            self.finalize(state, dt_sub);
        }
        Ok(())
    }

    /// Advance a batch of Cosserat rod states in parallel using Rayon.
    pub fn step_batch(
        &self,
        states: &mut [CosseratRodState],
        dt: Option<f64>,
        ext_forces: Option<&[Vec<Vec3>]>,
        ext_torques: Option<&[Vec<Vec3>]>,
        substeps: Option<usize>,
    ) -> Result<(), String> {
        if let Some(efs) = ext_forces {
            if efs.len() != states.len() {
                return Err("ext_forces batch len mismatch".to_string());
            }
        }
        if let Some(ets) = ext_torques {
            if ets.len() != states.len() {
                return Err("ext_torques batch len mismatch".to_string());
            }
        }
        states
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(bi, st)| {
                let ef = ext_forces.map(|v| v[bi].as_slice());
                let et = ext_torques.map(|v| v[bi].as_slice());
                self.step(st, dt, ef, et, substeps)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cantilever_tip_deflection_matches_euler_bernoulli() {
        let n_nodes = 13;
        let length = 0.5;
        let radius = 0.01;
        let youngs = 2.0e8;
        let density = 1000.0;
        let g = -9.81;

        let (pos, quat, rlen) = make_straight_rod(
            n_nodes,
            length,
            Vec3::EX,
            Vec3::new(0.0, 0.0, 1.0),
            0.0,
        )
        .expect("straight rod");

        let cfg = CosseratRodConfig {
            dt: 0.005,
            substeps: 5,
            xpbd_iters: 64,
            xpbd_omega: 1.0,
            radius,
            density,
            youngs_modulus: youngs,
            poisson_ratio: 0.3,
            rayleigh_alpha: 35.0,
            angular_damping: 35.0,
            enable_ground_contact: false,
            gravity: Vec3::new(0.0, 0.0, g),
            ..Default::default()
        };
        let solver = CosseratRodSolverRs::new(pos, Some(quat), Some(rlen), cfg).expect("solver");
        let mut state = solver.initial_state();

        let mut node_mask = vec![false; n_nodes];
        node_mask[0] = true;
        let mut elem_mask = vec![false; n_nodes - 1];
        elem_mask[0] = true;
        state
            .set_pins(Some(&node_mask), None, Some(&elem_mask), None)
            .expect("pins");

        for _ in 0..80 {
            solver.step(&mut state, None, None, None, None).expect("step");
        }
        assert!(state.is_finite());

        // Euler-Bernoulli small-deflection formula for uniform self-weight:
        // delta = (q * L^4) / (8 * E * I) = (rho * |g| * L^4) / (2 * E * r^2)
        let q = density * solver.area * g.abs();
        let delta_eb = (q * length.powi(4)) / (8.0 * solver.ei_x);
        let delta_sim = 1.0 - state.x[n_nodes - 1].z();
        let rel_err = (delta_sim - delta_eb).abs() / delta_eb;
        assert!(
            rel_err < 0.10,
            "cantilever deflection mismatch: sim={delta_sim}, eb={delta_eb}, rel_err={rel_err}"
        );
        assert!(
            state.max_quat_norm_error() < 1e-12,
            "quat norm drift: {}",
            state.max_quat_norm_error()
        );
    }

    #[test]
    fn test_quaternion_norm_preserved_under_twist_and_bending() {
        let n_nodes = 11;
        let (pos, quat, rlen) = make_straight_rod(
            n_nodes,
            0.4,
            Vec3::EX,
            Vec3::new(0.0, 0.0, 0.5),
            1.2,
        )
        .expect("rod");
        let cfg = CosseratRodConfig {
            dt: 0.004,
            substeps: 4,
            xpbd_iters: 20,
            radius: 0.006,
            youngs_modulus: 5.0e6,
            rayleigh_alpha: 2.0,
            angular_damping: 2.0,
            ..Default::default()
        };
        let solver = CosseratRodSolverRs::new(pos, Some(quat), Some(rlen), cfg).expect("solver");
        let mut states = vec![solver.initial_state(), solver.initial_state()];
        let mut nm = vec![false; n_nodes];
        nm[0] = true;
        let mut em = vec![false; n_nodes - 1];
        em[0] = true;
        for st in &mut states {
            st.set_pins(Some(&nm), None, Some(&em), None).expect("pins");
        }
        let mut tip_torques = vec![vec![Vec3::ZERO; n_nodes - 1]; 2];
        tip_torques[0][n_nodes - 2] = Vec3::new(0.02, 0.0, 0.0);
        tip_torques[1][n_nodes - 2] = Vec3::new(-0.02, 0.01, 0.0);

        for _ in 0..30 {
            solver
                .step_batch(&mut states, None, None, Some(&tip_torques), None)
                .expect("batch step");
        }
        for st in &states {
            assert!(st.is_finite());
            assert!(
                st.max_quat_norm_error() < 1e-12,
                "quat norm drift: {}",
                st.max_quat_norm_error()
            );
        }
    }

    #[test]
    fn test_stretch_stiffness_stability_and_ground_contact() {
        // Part 1: Hanging stiff rod matches Hooke's law stretch under heavy tip load
        let n_nodes = 11;
        let length = 0.5;
        let radius = 0.005;
        let youngs = 5.0e7;
        let (pos, quat, rlen) = make_straight_rod(
            n_nodes,
            length,
            -Vec3::EZ,
            Vec3::new(0.0, 0.0, 1.0),
            0.0,
        )
        .expect("vertical rod");
        let cfg = CosseratRodConfig {
            dt: 0.004,
            substeps: 5,
            xpbd_iters: 40,
            radius,
            density: 1000.0,
            youngs_modulus: youngs,
            rayleigh_alpha: 40.0,
            angular_damping: 40.0,
            gravity: Vec3::ZERO,
            enable_ground_contact: false,
            ..Default::default()
        };
        let solver = CosseratRodSolverRs::new(pos, Some(quat), Some(rlen), cfg).expect("solver");
        let mut state = solver.initial_state();
        let mut nm = vec![false; n_nodes];
        nm[0] = true;
        let mut em = vec![false; n_nodes - 1];
        em[0] = true;
        state.set_pins(Some(&nm), None, Some(&em), None).expect("pins");
        let f_tip = 50.0;
        let mut ext_f = vec![Vec3::ZERO; n_nodes];
        ext_f[n_nodes - 1] = Vec3::new(0.0, 0.0, -f_tip);
        for _ in 0..80 {
            solver
                .step(&mut state, None, Some(&ext_f), None, None)
                .expect("step");
        }
        assert!(state.is_finite());
        let dl_expected = f_tip * length / solver.ea;
        let dl_sim = (1.0 - state.x[n_nodes - 1].z()) - length;
        let rel = (dl_sim - dl_expected).abs() / dl_expected;
        assert!(
            rel < 0.08,
            "stretch Hooke's law mismatch: sim={dl_sim}, expected={dl_expected}, rel={rel}"
        );

        // Part 2: Free-falling rod stops cleanly on ground z = 0 without tunneling
        let (pos_f, quat_f, rlen_f) = make_straight_rod(
            9,
            0.4,
            Vec3::EX,
            Vec3::new(-0.2, 0.0, 0.15),
            0.0,
        )
        .expect("falling rod");
        let cfg_f = CosseratRodConfig {
            dt: 0.004,
            substeps: 4,
            xpbd_iters: 16,
            radius: 0.01,
            ground_z: 0.0,
            enable_ground_contact: true,
            sdf_mu: 0.5,
            gravity: Vec3::new(0.0, 0.0, -9.81),
            ..Default::default()
        };
        let solver_f = CosseratRodSolverRs::new(pos_f, Some(quat_f), Some(rlen_f), cfg_f).expect("solver_f");
        let mut state_f = solver_f.initial_state();
        for _ in 0..80 {
            solver_f.step(&mut state_f, None, None, None, None).expect("fall step");
        }
        assert!(state_f.is_finite());
        let min_z = state_f.x.iter().map(|p| p.z()).fold(f64::INFINITY, f64::min);
        assert!(
            min_z >= solver_f.config.radius - 1e-6,
            "rod tunneled below ground plane: min_z={min_z}, radius={}",
            solver_f.config.radius
        );
        assert!(state_f.max_quat_norm_error() < 1e-12);
    }

    #[test]
    fn test_edge_cases_zero_length_antipodal_w_zero_and_friction_no_overshoot() {
        // NaN axis rejected cleanly.
        assert!(make_straight_rod(4, 0.2, Vec3::new(f64::NAN, 0.0, 0.0), Vec3::ZERO, 0.0).is_err());

        // Zero-length segment must not produce Inf inertia or NaN states.
        let pos_z = vec![Vec3::ZERO, Vec3::ZERO, Vec3::new(0.1, 0.0, 0.0)];
        let solver_z = CosseratRodSolverRs::new(
            pos_z,
            None,
            Some(vec![0.0, 0.1]),
            CosseratRodConfig::default(),
        )
        .unwrap();
        assert!(solver_z.inv_elem_inertia.iter().all(|v| v.x().is_finite() && v.y().is_finite() && v.z().is_finite()));
        assert_eq!(solver_z.inv_node_mass[0], 0.0);
        let mut st_z = solver_z.initial_state();
        let ext_f = vec![Vec3::new(100.0, 0.0, 0.0), Vec3::ZERO, Vec3::ZERO];
        solver_z.step(&mut st_z, Some(0.002), Some(&ext_f), None, Some(2)).unwrap();
        assert!(st_z.is_finite());
        assert_eq!(st_z.x[0], Vec3::ZERO); // zero-mass node remains stationary
        let (e_ss, e_bt, _) = solver_z.energies(&st_z);
        assert!(e_ss.is_finite() && e_bt.is_finite());

        // Antipodal quaternion (ub = -ua) yields zero bending energy; wr == 0 (180 deg) stays finite.
        let (pos, quat, rlen) = make_straight_rod(3, 0.2, Vec3::EZ, Vec3::new(0.0, 0.0, 0.5), 0.0).unwrap();
        let solver = CosseratRodSolverRs::new(pos.clone(), Some(quat.clone()), Some(rlen), CosseratRodConfig {
            enable_ground_contact: false,
            gravity: Vec3::ZERO,
            ..Default::default()
        })
        .unwrap();
        let mut st_ap = solver.initial_state();
        st_ap.u[1] = Quat::new(-quat[1].0[0], -quat[1].0[1], -quat[1].0[2], -quat[1].0[3]);
        assert!(solver.energies(&st_ap).1 < 1e-15);
        st_ap.u[1] = Quat::new(1.0, 0.0, 0.0, 0.0); // 180 deg relative rotation -> wr == 0
        solver.step(&mut st_ap, Some(0.002), None, None, Some(2)).unwrap();
        assert!(st_ap.is_finite());
        assert!(st_ap.max_quat_norm_error() < 1e-12);

        // Ground friction stick-slip: static cone clamps exactly to x_prev without overshoot/reversal.
        let (pos_g, quat_g, rlen_g) = make_straight_rod(2, 0.2, Vec3::EX, Vec3::ZERO, 0.0).unwrap();
        let solver_g = CosseratRodSolverRs::new(pos_g, Some(quat_g), Some(rlen_g), CosseratRodConfig {
            radius: 0.01,
            ground_z: 0.0,
            sdf_mu: 0.8,
            enable_ground_contact: true,
            ..Default::default()
        })
        .unwrap();
        let mut st_g = solver_g.initial_state();
        st_g.x_prev[0] = Vec3::new(0.0, 0.0, 0.01);
        st_g.x[0] = Vec3::new(0.002, 0.0, -0.005); // pen=0.015, mu*pen=0.012 > dx=0.002 -> stick!
        st_g.x_prev[1] = Vec3::new(0.2, 0.0, 0.01);
        st_g.x[1] = Vec3::new(0.25, 0.0, 0.005); // pen=0.005, mu*pen=0.004 < dx=0.05 -> slip forward!
        solver_g.apply_ground_contact(&mut st_g);
        assert!((st_g.x[0].x() - 0.0).abs() < 1e-14);
        assert!((st_g.x[1].x() - 0.246).abs() < 1e-14);
    }
}
