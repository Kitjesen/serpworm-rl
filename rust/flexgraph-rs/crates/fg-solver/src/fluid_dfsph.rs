//! Divergence-Free SPH (DFSPH) incompressible fluid solver (`Wave 5`).
//!
//! Pure-Rust FP64 port of the DFSPH solver from `flexgraph/continuum/fluid_sph_gpu.py`:
//! - 3D Monaghan (1992) cubic-spline kernel `W(r, H)` and `(1/r) dW/dr`
//! - Exact analytical half-space wall integrals `Psi(phi/H)` and `I(phi/H)`
//! - Lock-free deterministic 3D spatial-hash linked-list neighbor search with exact
//!   integer cell verification (zero hash-collision double counting)
//! - Bender & Koschier (2015/2017) factor `alpha_i`, divergence-free velocity solver,
//!   and constant-density solver with optional warm-starting
//! - Symmetric Monaghan artificial + Morris laminar viscosity, XSPH velocity smoothing,
//!   Akinci (2013) cohesion, and vorticity confinement (`vorticity_eps`)
//! - Ground/tank SDF wall boundary clamping and exact Newton's 3rd Law two-way buoyant
//!   rigid-body coupling accumulating force and torque onto [`RigidBuoyantBody`]

#![allow(clippy::needless_range_loop)]

use fg_math::{Mat3, Quat, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

const EPS_SAFE: f64 = 1e-12;
const EPS_PIVOT: f64 = 1e-24;
const EPS_NORM: f64 = 1e-12;
const HASH_PX: u32 = 73_856_093;
const HASH_PY: u32 = 19_349_663;
const HASH_PZ: u32 = 83_492_791;
/// Dispatch Rayon only when particle count amortizes thread-pool barrier cost on Windows.
const SPH_PAR_THRESHOLD: usize = 1024;

#[inline]
fn v3_is_finite(v: Vec3) -> bool {
    v.x().is_finite() && v.y().is_finite() && v.z().is_finite()
}

/// Fast quaternion-to-Mat3 conversion avoiding `skew()` + generic 3x3 matmul.
#[inline]
fn quat_to_mat3_fast(q: Quat) -> Mat3 {
    let n2 = q.dot(q);
    let u = if (n2 - 1.0).abs() <= 1e-12 {
        q
    } else if n2 > 1e-24 {
        let inv = 1.0 / n2.sqrt();
        Quat::new(q.0[0] * inv, q.0[1] * inv, q.0[2] * inv, q.0[3] * inv)
    } else {
        Quat::IDENTITY
    };
    let [x, y, z, w] = u.0;
    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;
    let xx = x * x2;
    let xy = x * y2;
    let xz = x * z2;
    let yy = y * y2;
    let yz = y * z2;
    let zz = z * z2;
    let wx = w * x2;
    let wy = w * y2;
    let wz = w * z2;
    Mat3([
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ])
}

/// Combined 3D cubic-spline kernel `W(r, H)` and `(1/r) dW/dr` sharing `q = r / H`.
#[inline]
fn sph_w_and_dw_over_r(r: f64, inv_h: f64, sigma3: f64) -> (f64, f64) {
    let q = r * inv_h;
    if q >= 1.0 {
        (0.0, 0.0)
    } else if q <= 0.5 {
        let q2 = q * q;
        let w = sigma3 * (6.0 * (q2 * q - q2) + 1.0);
        let dwr = if r > EPS_NORM {
            sigma3 * inv_h * inv_h * 6.0 * (3.0 * q - 2.0)
        } else {
            0.0
        };
        (w, dwr)
    } else {
        let t = 1.0 - q;
        let w = sigma3 * (2.0 * t * t * t);
        let dwr = if r > EPS_NORM {
            -sigma3 * inv_h * inv_h * 6.0 * (t * t) / q
        } else {
            0.0
        };
        (w, dwr)
    }
}

/// Configuration parameters for [`DfsphFluidSolverRs`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct DfsphConfig {
    /// Particle lattice spacing `dx` (m).
    pub spacing: f64,
    /// Kernel support radius `H` (defaults to `2.0 * spacing`).
    pub support_radius: f64,
    /// Rest fluid density `rho0` (kg/m^3).
    pub rest_density: f64,
    /// Artificial sound speed for Monaghan artificial viscosity (m/s).
    pub sound_speed: f64,
    /// Monaghan artificial viscosity parameter.
    pub alpha_visc: f64,
    /// Morris laminar kinematic viscosity (m^2/s).
    pub nu_visc: f64,
    /// XSPH velocity smoothing factor.
    pub xsph_eps: f64,
    /// Akinci (2013) pairwise surface-tension cohesion coefficient.
    pub cohesion: f64,
    /// Analytical SDF wall kinematic viscosity (m^2/s).
    pub wall_nu: f64,
    /// Wall bounce restitution coefficient in `[0, 1]`.
    pub wall_restitution: f64,
    /// Wall tangential friction fraction in `[0, 1]`.
    pub wall_friction: f64,
    /// Fluid-rigid artificial viscosity coefficient.
    pub rb_alpha: f64,
    /// Fluid-rigid laminar kinematic viscosity (m^2/s).
    pub rb_nu: f64,
    /// Constant-density solver iterations per substep.
    pub dfsph_dens_iters: usize,
    /// Divergence-free velocity solver iterations per substep.
    pub dfsph_div_iters: usize,
    /// Jacobi relaxation factor `omega` in `(0, 1]`.
    pub dfsph_omega: f64,
    /// Vorticity confinement strength (`0.0` disables confinement).
    pub vorticity_eps: f64,
    /// Enable Bender & Koschier (2017) warm-starting for `kappa` multipliers.
    pub warm_start: bool,
    /// Damping factor applied to warm-started `kappa` in `[0, 1]`.
    pub warm_start_factor: f64,
    /// Particle speed cap (m/s); `<= 0.0` disables clamping.
    pub max_speed: f64,
    /// Default macro time step (s).
    pub dt: f64,
    /// Number of substeps per macro step.
    pub substeps: usize,
    /// Gravity acceleration (m/s^2).
    pub gravity: Vec3,
    /// Optional open-top tank bounds: `ground_z` floor height.
    pub ground_z: f64,
    /// Optional side walls `[x_min, x_max, y_min, y_max]` for an open-top rectangular tank.
    pub tank_xy: Option<[f64; 4]>,
    /// Enable analytical SDF ground/tank boundary integrals and clamping.
    pub enable_boundaries: bool,
}

impl Default for DfsphConfig {
    fn default() -> Self {
        let spacing = 0.05;
        Self {
            spacing,
            support_radius: 2.0 * spacing,
            rest_density: 1000.0,
            sound_speed: 25.0,
            alpha_visc: 0.15,
            nu_visc: 1e-4,
            xsph_eps: 0.08,
            cohesion: 0.01,
            wall_nu: 5e-4,
            wall_restitution: 0.0,
            wall_friction: 0.02,
            rb_alpha: 0.25,
            rb_nu: 2e-3,
            dfsph_dens_iters: 8,
            dfsph_div_iters: 4,
            dfsph_omega: 0.65,
            vorticity_eps: 0.0,
            warm_start: true,
            warm_start_factor: 0.5,
            max_speed: 50.0,
            dt: 0.002,
            substeps: 1,
            gravity: Vec3::new(0.0, 0.0, -9.81),
            ground_z: 0.0,
            tank_xy: None,
            enable_boundaries: true,
        }
    }
}

/// Persistent DFSPH particle state buffers.
#[derive(Clone, Debug)]
pub struct DfsphParticleState {
    pub pos: Vec<Vec3>,
    pub vel: Vec<Vec3>,
    pub rho: Vec<f64>,
    pub pressure: Vec<f64>,
    pub alpha: Vec<f64>,
    pub kappa: Vec<f64>,
    pub kappa_dens_prev: Vec<f64>,
    pub kappa_div_prev: Vec<f64>,
    pub vorticity: Vec<Vec3>,
    pub xsph_dv: Vec<Vec3>,
    pub v_star: Vec<Vec3>,
}

impl DfsphParticleState {
    /// Allocate particle state initialized at rest velocity and density `rho0`.
    pub fn new(init_pos: Vec<Vec3>, rest_density: f64) -> Self {
        let n = init_pos.len();
        Self {
            pos: init_pos,
            vel: vec![Vec3::ZERO; n],
            rho: vec![rest_density; n],
            pressure: vec![0.0; n],
            alpha: vec![0.0; n],
            kappa: vec![0.0; n],
            kappa_dens_prev: vec![0.0; n],
            kappa_div_prev: vec![0.0; n],
            vorticity: vec![Vec3::ZERO; n],
            xsph_dv: vec![Vec3::ZERO; n],
            v_star: vec![Vec3::ZERO; n],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.pos.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    /// Generate a regular 3D fluid block `[x0, x1] x [y0, y1] x [z0, z1]` matching `make_fluid_block`.
    pub fn make_fluid_block(
        x_range: [f64; 2],
        y_range: [f64; 2],
        z_range: [f64; 2],
        spacing: f64,
        rest_density: f64,
    ) -> Result<Self, String> {
        if !(spacing.is_finite() && spacing > 0.0) {
            return Err(format!("spacing must be > 0, got {spacing}"));
        }
        if !(rest_density.is_finite() && rest_density > 0.0) {
            return Err(format!("rest_density must be > 0, got {rest_density}"));
        }
        for (name, r) in [("x_range", x_range), ("y_range", y_range), ("z_range", z_range)] {
            if !r[0].is_finite() || !r[1].is_finite() || r[1] <= r[0] {
                return Err(format!("invalid {name}: {r:?}"));
            }
        }
        let nx = ((x_range[1] - x_range[0]) / spacing).round().max(1.0) as usize;
        let ny = ((y_range[1] - y_range[0]) / spacing).round().max(1.0) as usize;
        let nz = ((z_range[1] - z_range[0]) / spacing).round().max(1.0) as usize;
        let dx = (x_range[1] - x_range[0]) / (nx as f64);
        let dy = (y_range[1] - y_range[0]) / (ny as f64);
        let dz = (z_range[1] - z_range[0]) / (nz as f64);
        let mut pts = Vec::with_capacity(nx * ny * nz);
        for ix in 0..nx {
            let x = x_range[0] + (ix as f64 + 0.5) * dx;
            for iy in 0..ny {
                let y = y_range[0] + (iy as f64 + 0.5) * dy;
                for iz in 0..nz {
                    let z = z_range[0] + (iz as f64 + 0.5) * dz;
                    pts.push(Vec3::new(x, y, z));
                }
            }
        }
        Ok(Self::new(pts, rest_density))
    }

    /// Check all particle positions and velocities are finite.
    pub fn is_finite(&self) -> bool {
        self.pos
            .iter()
            .all(|p| p.x().is_finite() && p.y().is_finite() && p.z().is_finite())
            && self
                .vel
                .iter()
                .all(|v| v.x().is_finite() && v.y().is_finite() && v.z().is_finite())
    }
}

/// Rigid body coupled two-way with DFSPH fluid via volume-calibrated boundary particles
/// (Akinci et al. 2012 + exact Newton's 3rd law momentum exchange).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RigidBuoyantBody {
    pub pos: Vec3,
    pub quat: Quat,
    pub lin_vel: Vec3,
    pub ang_vel: Vec3,
    pub mass: f64,
    /// Diagonal body-local inverse inertia tensor.
    pub inv_inertia_body: Vec3,
    /// Bounding sphere radius (used for floor contact when `integrate` is given `floor_z`).
    pub radius: f64,
    /// Body-local boundary/volume particle offsets.
    pub local_pos: Vec<Vec3>,
    /// Effective solid volume per boundary particle (m^3).
    pub volumes: Vec<f64>,
    /// Accumulated hydrodynamic force (world frame, N) over the latest substep.
    pub force_accum: Vec3,
    /// Accumulated hydrodynamic torque (world frame, N*m) over the latest substep.
    pub torque_accum: Vec3,
    pub lin_damping: f64,
    pub ang_damping: f64,
}

impl RigidBuoyantBody {
    /// Construct a buoyant sphere with volume-calibrated interior/boundary SPH particles
    /// matching `sample_sphere_boundary_particles` in `fluid_sph_gpu.py`.
    pub fn sphere(center: Vec3, radius: f64, density: f64, spacing: f64) -> Self {
        let r = radius.max(1e-6);
        let sp = spacing.max(1e-6);
        let n = ((2.0 * r / sp).round() as usize).max(2);
        let d = 2.0 * r / (n as f64);
        let mut local_pos = Vec::new();
        for ix in 0..n {
            let x = -r + (ix as f64 + 0.5) * d;
            for iy in 0..n {
                let y = -r + (iy as f64 + 0.5) * d;
                for iz in 0..n {
                    let z = -r + (iz as f64 + 0.5) * d;
                    if x * x + y * y + z * z <= r * r {
                        local_pos.push(Vec3::new(x, y, z));
                    }
                }
            }
        }
        if local_pos.is_empty() {
            local_pos.push(Vec3::ZERO);
        }
        let true_vol = (4.0 / 3.0) * PI * r * r * r;
        let vol_each = true_vol / (local_pos.len() as f64);
        let mass = (density * true_vol).max(1e-9);
        let inertia = (0.4 * mass * r * r).max(1e-12);
        Self {
            pos: center,
            quat: Quat::IDENTITY,
            lin_vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            mass,
            inv_inertia_body: Vec3::new(1.0 / inertia, 1.0 / inertia, 1.0 / inertia),
            radius: r,
            volumes: vec![vol_each; local_pos.len()],
            local_pos,
            force_accum: Vec3::ZERO,
            torque_accum: Vec3::ZERO,
            lin_damping: 0.0,
            ang_damping: 0.0,
        }
    }

    /// Construct a buoyant axis-aligned box with shell boundary particles
    /// matching `sample_box_boundary_particles` in `fluid_sph_gpu.py`.
    pub fn box_body(
        center: Vec3,
        half_extents: [f64; 3],
        density: f64,
        spacing: f64,
        shell_layers: Option<usize>,
    ) -> Self {
        let hx = half_extents[0].max(1e-6);
        let hy = half_extents[1].max(1e-6);
        let hz = half_extents[2].max(1e-6);
        let sp = spacing.max(1e-6);
        let nx = ((2.0 * hx / sp).round() as usize).max(1);
        let ny = ((2.0 * hy / sp).round() as usize).max(1);
        let nz = ((2.0 * hz / sp).round() as usize).max(1);
        let dx = 2.0 * hx / (nx as f64);
        let dy = 2.0 * hy / (ny as f64);
        let dz = 2.0 * hz / (nz as f64);
        let vol_each = dx * dy * dz;
        let mut local_pos = Vec::new();
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let keep = match shell_layers {
                        Some(l) if l > 0 => {
                            ix < l || ix + l >= nx || iy < l || iy + l >= ny || iz < l || iz + l >= nz
                        }
                        _ => true,
                    };
                    if keep {
                        local_pos.push(Vec3::new(
                            -hx + (ix as f64 + 0.5) * dx,
                            -hy + (iy as f64 + 0.5) * dy,
                            -hz + (iz as f64 + 0.5) * dz,
                        ));
                    }
                }
            }
        }
        if local_pos.is_empty() {
            local_pos.push(Vec3::ZERO);
        }
        let full_vol = 8.0 * hx * hy * hz;
        let mass = (density * full_vol).max(1e-9);
        let ix_m = ((mass / 3.0) * (hy * hy + hz * hz)).max(1e-12);
        let iy_m = ((mass / 3.0) * (hx * hx + hz * hz)).max(1e-12);
        let iz_m = ((mass / 3.0) * (hx * hx + hy * hy)).max(1e-12);
        Self {
            pos: center,
            quat: Quat::IDENTITY,
            lin_vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            mass,
            inv_inertia_body: Vec3::new(1.0 / ix_m, 1.0 / iy_m, 1.0 / iz_m),
            radius: hx.min(hy).min(hz),
            volumes: vec![vol_each; local_pos.len()],
            local_pos,
            force_accum: Vec3::ZERO,
            torque_accum: Vec3::ZERO,
            lin_damping: 0.0,
            ang_damping: 0.0,
        }
    }

    /// Clear accumulated hydrodynamic wrench.
    #[inline]
    pub fn clear_wrench(&mut self) {
        self.force_accum = Vec3::ZERO;
        self.torque_accum = Vec3::ZERO;
    }

    /// Integrate rigid pose and velocity from gravity + accumulated fluid wrench
    /// matching `sph_integrate_bodies_kernel` in `fluid_sph_gpu.py`.
    pub fn integrate(&mut self, gravity: Vec3, dt: f64, floor_z: Option<f64>) {
        if !(self.mass > EPS_SAFE && self.mass < 1e12 && self.mass.is_finite()) {
            return;
        }
        if !(dt.is_finite() && dt > 0.0) {
            return;
        }
        let inv_m = 1.0 / self.mass;
        let lin_d = if self.lin_damping.is_finite() {
            self.lin_damping.max(0.0)
        } else {
            0.0
        };
        let ang_d = if self.ang_damping.is_finite() {
            self.ang_damping.max(0.0)
        } else {
            0.0
        };
        let ld = 1.0 / (1.0 + lin_d * dt);
        let ad = 1.0 / (1.0 + ang_d * dt);

        self.lin_vel = (self.lin_vel + (gravity + self.force_accum * inv_m) * dt) * ld;

        let r_m = self.quat.to_mat3();
        let inv_i = self.inv_inertia_body;
        let inv_ix = if inv_i.x().is_finite() && inv_i.x() > 0.0 { inv_i.x() } else { 0.0 };
        let inv_iy = if inv_i.y().is_finite() && inv_i.y() > 0.0 { inv_i.y() } else { 0.0 };
        let inv_iz = if inv_i.z().is_finite() && inv_i.z() > 0.0 { inv_i.z() } else { 0.0 };

        self.pos += self.lin_vel * dt;
        if inv_ix > 0.0 && inv_iy > 0.0 && inv_iz > 0.0 {
            // Integrate world angular momentum L = R I_body R^T omega so torque-free
            // rotation conserves L exactly (includes Euler's gyroscopic term implicitly).
            let wb0 = r_m.transpose().mul_vec(self.ang_vel);
            let l_body0 = Vec3::new(wb0.x() / inv_ix, wb0.y() / inv_iy, wb0.z() / inv_iz);
            let l_w0 = r_m.mul_vec(l_body0);
            let l_w1 = (l_w0 + self.torque_accum * dt) * ad;

            let q_mid = Quat::exp(self.ang_vel * (0.5 * dt)).mul(self.quat).normalized();
            let r_mid = q_mid.to_mat3();
            let l_mid_b = r_mid.transpose().mul_vec(0.5 * (l_w0 + l_w1));
            let w_mid_w = r_mid.mul_vec(Vec3::new(
                l_mid_b.x() * inv_ix,
                l_mid_b.y() * inv_iy,
                l_mid_b.z() * inv_iz,
            ));
            self.quat = Quat::exp(w_mid_w * dt).mul(self.quat).normalized();

            let r_new = self.quat.to_mat3();
            let l_new_b = r_new.transpose().mul_vec(l_w1);
            self.ang_vel = r_new.mul_vec(Vec3::new(
                l_new_b.x() * inv_ix,
                l_new_b.y() * inv_iy,
                l_new_b.z() * inv_iz,
            ));
        } else {
            let tb = r_m.transpose().mul_vec(self.torque_accum);
            let ab = Vec3::new(tb.x() * inv_ix, tb.y() * inv_iy, tb.z() * inv_iz);
            let aw = r_m.mul_vec(ab);
            self.ang_vel = (self.ang_vel + aw * dt) * ad;
            let dq = Quat::exp(self.ang_vel * dt);
            self.quat = dq.mul(self.quat).normalized();
        }

        if let Some(fz) = floor_z {
            let min_center_z = fz + self.radius;
            if self.pos.z() < min_center_z {
                self.pos.0[2] = min_center_z;
                if self.lin_vel.z() < 0.0 {
                    self.lin_vel.0[2] = 0.0;
                }
            }
        }
    }
}

/// 3D cubic-spline smoothing kernel `W(r, H)` (`sigma3 = 8 / (pi * H^3)`).
#[inline]
pub fn sph_w(r: f64, inv_h: f64, sigma3: f64) -> f64 {
    let q = r * inv_h;
    if q >= 1.0 {
        0.0
    } else if q <= 0.5 {
        let q2 = q * q;
        sigma3 * (6.0 * (q2 * q - q2) + 1.0)
    } else {
        let t = 1.0 - q;
        sigma3 * (2.0 * t * t * t)
    }
}

/// Scalar `(1/r) * dW/dr` such that `grad_i W(x_i - x_j) = sph_dw_over_r(r) * (x_i - x_j)`.
#[inline]
pub fn sph_dw_over_r(r: f64, inv_h: f64, sigma3: f64) -> f64 {
    let q = r * inv_h;
    if q >= 1.0 || r <= EPS_NORM {
        return 0.0;
    }
    let fac = sigma3 * inv_h * inv_h;
    if q <= 0.5 {
        fac * 6.0 * (3.0 * q - 2.0)
    } else {
        let t = 1.0 - q;
        -fac * 6.0 * (t * t) / q
    }
}

/// Analytical 3D half-space kernel cap integral `Psi(d)` for `d = phi / H`.
#[inline]
pub fn sph_wall_psi(d: f64) -> f64 {
    if d >= 1.0 {
        0.0
    } else if d <= 0.0 {
        0.5
    } else if d <= 0.5 {
        let d2 = d * d;
        let d3 = d2 * d;
        let d5 = d3 * d2;
        let d6 = d5 * d;
        0.5 - (1.4 * d - (8.0 / 3.0) * d3 + 4.8 * d5 - 3.2 * d6)
    } else {
        let u = 1.0 - d;
        let u5 = u * u * u * u * u;
        1.6 * u5 - (16.0 / 15.0) * (u5 * u)
    }
}

/// Analytical boundary gradient integral `I(d) = -dPsi/dd`.
#[inline]
pub fn sph_wall_i(d: f64) -> f64 {
    if d >= 1.0 {
        0.0
    } else if d <= 0.0 {
        1.4
    } else if d <= 0.5 {
        let d2 = d * d;
        let d4 = d2 * d2;
        1.4 - 8.0 * d2 + 24.0 * d4 - 19.2 * d4 * d
    } else {
        let u = 1.0 - d;
        let u4 = u * u * u * u;
        8.0 * u4 - 6.4 * (u4 * u)
    }
}

/// Akinci et al. (2013) symmetric pairwise surface-tension cohesion spline `C(r, H)`.
#[inline]
pub fn sph_cohesion_c(r: f64, h: f64, coh_norm: f64) -> f64 {
    if r >= h || r <= EPS_NORM {
        return 0.0;
    }
    let hr = h - r;
    let v = hr * hr * hr * r * r * r;
    if 2.0 * r > h {
        coh_norm * v
    } else {
        let h2 = h * h;
        let h6 = h2 * h2 * h2;
        coh_norm * (2.0 * v - h6 * 0.015625)
    }
}

#[inline]
fn hash_cell(ix: i32, iy: i32, iz: i32, mask: u32) -> usize {
    let h = ((ix as u32).wrapping_mul(HASH_PX))
        ^ ((iy as u32).wrapping_mul(HASH_PY))
        ^ ((iz as u32).wrapping_mul(HASH_PZ));
    (h & mask) as usize
}

#[inline]
fn coord_to_cell(v: f64, inv_h: f64) -> i32 {
    let scaled = (v * inv_h).floor();
    let min_c = (i32::MIN + 2) as f64;
    let max_c = (i32::MAX - 2) as f64;
    scaled.clamp(min_c, max_c) as i32
}

/// Internal SDF hit for floor + optional open-top rectangular tank.
#[derive(Copy, Clone)]
struct BoundaryHit {
    phi: f64,
    normal: Vec3,
}

#[inline]
fn query_tank_sdf(p: Vec3, config: &DfsphConfig) -> BoundaryHit {
    let mut best = BoundaryHit {
        phi: p.z() - config.ground_z,
        normal: Vec3::EZ,
    };
    if let Some([x0, x1, y0, y1]) = config.tank_xy {
        let cand = [
            (p.x() - x0, Vec3::EX),
            (x1 - p.x(), -Vec3::EX),
            (p.y() - y0, Vec3::EY),
            (y1 - p.y(), -Vec3::EY),
        ];
        for (phi, n) in cand {
            if phi < best.phi {
                best = BoundaryHit { phi, normal: n };
            }
        }
    }
    best
}

/// Cached world-space rigid boundary particles for the current substep (reused zero-alloc).
struct RigidCloudWorld {
    xw: Vec<Vec3>,
    vw: Vec<Vec3>,
    vol: Vec<f64>,
    owner: Vec<usize>,
    body_pos: Vec<Vec3>,
    body_mass: Vec<f64>,
}

impl RigidCloudWorld {
    fn new() -> Self {
        Self {
            xw: Vec::new(),
            vw: Vec::new(),
            vol: Vec::new(),
            owner: Vec::new(),
            body_pos: Vec::new(),
            body_mass: Vec::new(),
        }
    }

    fn fill(&mut self, bodies: &[RigidBuoyantBody]) {
        self.xw.clear();
        self.vw.clear();
        self.vol.clear();
        self.owner.clear();
        self.body_pos.clear();
        self.body_mass.clear();
        for (bi, b) in bodies.iter().enumerate() {
            self.body_pos.push(b.pos);
            self.body_mass.push(b.mass);
            let r_m = quat_to_mat3_fast(b.quat);
            for (lp, &v_k) in b.local_pos.iter().zip(b.volumes.iter()) {
                let r_w = r_m.mul_vec(*lp);
                self.xw.push(b.pos + r_w);
                self.vw.push(b.lin_vel + b.ang_vel.cross(r_w));
                self.vol.push(v_k);
                self.owner.push(bi);
            }
        }
    }
}

/// Compact hot neighbor edge (32 bytes) storing `grad = m_j * (1/r dW/dr) * (x_i - x_j)`.
#[derive(Copy, Clone)]
struct NbrHot {
    grad: Vec3,
    idx: u32,
}

/// Auxiliary neighbor edge data used only once per substep in `apply_nonpressure_forces`.
#[derive(Copy, Clone)]
struct NbrAux {
    rvec: Vec3,
    r: f64,
    dwr: f64,
}

/// Per-particle reusable neighbor list for large-N parallel rebuild (`N >= SPH_PAR_THRESHOLD`).
struct NbrRow {
    f_hot: Vec<NbrHot>,
    f_aux: Vec<NbrAux>,
    r_hot: Vec<NbrHot>,
    r_aux: Vec<NbrAux>,
}

impl NbrRow {
    fn new() -> Self {
        Self {
            f_hot: Vec::new(),
            f_aux: Vec::new(),
            r_hot: Vec::new(),
            r_aux: Vec::new(),
        }
    }
}

/// Reusable CSR neighbor list and tank SDF cache built once per static-position phase
/// (pre- and post-advection), eliminating repeated 27-cell hash walks, `sqrt()`, and kernel evals.
struct NeighborCache {
    use_rows: bool,
    f_offsets: Vec<usize>,
    f_hot: Vec<NbrHot>,
    f_aux: Vec<NbrAux>,
    r_offsets: Vec<usize>,
    r_hot: Vec<NbrHot>,
    r_aux: Vec<NbrAux>,
    rows: Vec<NbrRow>,
    wall_wg: Vec<f64>,
    wall_iw: Vec<f64>,
    wall_phi: Vec<f64>,
    wall_normal: Vec<Vec3>,
}

impl NeighborCache {
    fn new() -> Self {
        Self {
            use_rows: false,
            f_offsets: Vec::new(),
            f_hot: Vec::new(),
            f_aux: Vec::new(),
            r_offsets: Vec::new(),
            r_hot: Vec::new(),
            r_aux: Vec::new(),
            rows: Vec::new(),
            wall_wg: Vec::new(),
            wall_iw: Vec::new(),
            wall_phi: Vec::new(),
            wall_normal: Vec::new(),
        }
    }

    #[inline]
    fn hot_slices(&self, i: usize) -> (&[NbrHot], &[NbrHot]) {
        if self.use_rows {
            let row = &self.rows[i];
            (&row.f_hot, &row.r_hot)
        } else {
            (
                &self.f_hot[self.f_offsets[i]..self.f_offsets[i + 1]],
                &self.r_hot[self.r_offsets[i]..self.r_offsets[i + 1]],
            )
        }
    }

    #[inline]
    fn all_slices(&self, i: usize) -> (&[NbrHot], &[NbrAux], &[NbrHot], &[NbrAux]) {
        if self.use_rows {
            let row = &self.rows[i];
            (&row.f_hot, &row.f_aux, &row.r_hot, &row.r_aux)
        } else {
            let fs = self.f_offsets[i];
            let fe = self.f_offsets[i + 1];
            let rs = self.r_offsets[i];
            let re = self.r_offsets[i + 1];
            (
                &self.f_hot[fs..fe],
                &self.f_aux[fs..fe],
                &self.r_hot[rs..re],
                &self.r_aux[rs..re],
            )
        }
    }
}

/// Deterministic 3D spatial hash grid holding fluid + rigid boundary particles.
struct SpatialHashGrid {
    mask: u32,
    cell_head: Vec<i32>,
    cell_next: Vec<i32>,
    cell_coord: Vec<[i32; 3]>,
}

impl SpatialHashGrid {
    fn new() -> Self {
        Self {
            mask: 0,
            cell_head: Vec::new(),
            cell_next: Vec::new(),
            cell_coord: Vec::new(),
        }
    }

    fn rebuild(&mut self, fluid_pos: &[Vec3], rb_xw: &[Vec3], inv_h: f64) {
        let total = fluid_pos.len() + rb_xw.len();
        let target_buckets = (total.saturating_mul(2).max(16)).next_power_of_two();
        self.mask = (target_buckets - 1) as u32;
        self.cell_head.clear();
        self.cell_head.resize(target_buckets, -1);
        self.cell_next.clear();
        self.cell_next.resize(total, -1);
        self.cell_coord.clear();
        self.cell_coord.resize(total, [0, 0, 0]);

        for (i, p) in fluid_pos.iter().enumerate() {
            if !v3_is_finite(*p) {
                continue;
            }
            let ix = coord_to_cell(p.x(), inv_h);
            let iy = coord_to_cell(p.y(), inv_h);
            let iz = coord_to_cell(p.z(), inv_h);
            self.cell_coord[i] = [ix, iy, iz];
            let b = hash_cell(ix, iy, iz, self.mask);
            self.cell_next[i] = self.cell_head[b];
            self.cell_head[b] = i as i32;
        }
        let n_f = fluid_pos.len();
        for (k, p) in rb_xw.iter().enumerate() {
            if !v3_is_finite(*p) {
                continue;
            }
            let slot = n_f + k;
            let ix = coord_to_cell(p.x(), inv_h);
            let iy = coord_to_cell(p.y(), inv_h);
            let iz = coord_to_cell(p.z(), inv_h);
            self.cell_coord[slot] = [ix, iy, iz];
            let b = hash_cell(ix, iy, iz, self.mask);
            self.cell_next[slot] = self.cell_head[b];
            self.cell_head[b] = slot as i32;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn build_particle_nbrs_and_density(
    i: usize,
    n: usize,
    pos: &[Vec3],
    rb: &RigidCloudWorld,
    grid: &SpatialHashGrid,
    cfg: &DfsphConfig,
    h: f64,
    h2: f64,
    inv_h: f64,
    sigma3: f64,
    m_f: f64,
    rho0: f64,
    denom_floor: f64,
    need_aux: bool,
    f_hot: &mut Vec<NbrHot>,
    f_aux: &mut Vec<NbrAux>,
    r_hot: &mut Vec<NbrHot>,
    r_aux: &mut Vec<NbrAux>,
) -> (f64, f64, f64, f64, f64, Vec3) {
    let xi = pos[i];
    if !v3_is_finite(xi) {
        return (rho0, 1.0 / denom_floor, 0.0, 0.0, f64::INFINITY, Vec3::EZ);
    }
    let has_rb = !rb.xw.is_empty();
    let [ix, iy, iz] = grid.cell_coord[i];
    let mut rho = 0.0;
    let mut sgrad = Vec3::ZERO;
    let mut sgrad2 = 0.0;

    for dx in -1..=1 {
        let Some(cx) = ix.checked_add(dx) else { continue; };
        for dy in -1..=1 {
            let Some(cy) = iy.checked_add(dy) else { continue; };
            for dz in -1..=1 {
                let Some(cz) = iz.checked_add(dz) else { continue; };
                let bkt = hash_cell(cx, cy, cz, grid.mask);
                let mut j_idx = grid.cell_head[bkt];
                while j_idx != -1 {
                    let j = j_idx as usize;
                    j_idx = grid.cell_next[j];
                    if grid.cell_coord[j] != [cx, cy, cz] {
                        continue;
                    }
                    if j < n {
                        let r_vec = xi - pos[j];
                        let r2 = r_vec.norm_sq();
                        if r2 < h2 {
                            let r = r2.sqrt();
                            let (w, dw_r) = sph_w_and_dw_over_r(r, inv_h, sigma3);
                            rho += m_f * w;
                            if j != i && r2 > EPS_PIVOT {
                                let gv = r_vec * (m_f * dw_r);
                                sgrad += gv;
                                sgrad2 += gv.norm_sq();
                                f_hot.push(NbrHot {
                                    grad: gv,
                                    idx: j as u32,
                                });
                                if need_aux {
                                    f_aux.push(NbrAux {
                                        rvec: r_vec,
                                        r,
                                        dwr: dw_r,
                                    });
                                }
                            }
                        }
                    } else if has_rb {
                        let k = j - n;
                        let r_vec = xi - rb.xw[k];
                        let r2 = r_vec.norm_sq();
                        if r2 < h2 {
                            let r = r2.sqrt();
                            let mk = rho0 * rb.vol[k];
                            let (w, dw_r) = sph_w_and_dw_over_r(r, inv_h, sigma3);
                            rho += mk * w;
                            if r2 > EPS_PIVOT {
                                let gv = r_vec * (mk * dw_r);
                                sgrad += gv;
                                r_hot.push(NbrHot {
                                    grad: gv,
                                    idx: k as u32,
                                });
                                if need_aux {
                                    r_aux.push(NbrAux {
                                        rvec: r_vec,
                                        r,
                                        dwr: dw_r,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut wall_wg = 0.0;
    let mut wall_iw = 0.0;
    let mut wall_phi = f64::INFINITY;
    let mut wall_normal = Vec3::EZ;
    if cfg.enable_boundaries {
        let hit = query_tank_sdf(xi, cfg);
        if hit.phi < h {
            let d_psi = hit.phi.max(0.0) * inv_h + 0.042;
            rho += rho0 * sph_wall_psi(d_psi);
            let r_wall = 0.225 * h;
            let phi_eff = hit.phi.max(r_wall);
            let iw = sph_wall_i(phi_eff * inv_h);
            let wg = rho0 * iw * inv_h;
            sgrad -= hit.normal * wg;
            wall_wg = wg;
            wall_iw = iw;
            wall_phi = hit.phi;
            wall_normal = hit.normal;
        }
    }

    let rho_c = rho.max(0.1 * rho0);
    let denom = (sgrad.norm_sq() + sgrad2).max(denom_floor);
    (rho_c, 1.0 / denom, wall_wg, wall_iw, wall_phi, wall_normal)
}

#[inline]
fn vorticity_for_particle(vi: Vec3, f_hot: &[NbrHot], vel: &[Vec3], rho: &[f64]) -> Vec3 {
    let mut wi = Vec3::ZERO;
    for e in f_hot {
        let j = e.idx as usize;
        let inv_rhoj = 1.0 / rho[j].max(EPS_SAFE);
        wi += (vi - vel[j]).cross(e.grad) * inv_rhoj;
    }
    wi
}

#[inline]
fn drho_dt_for_particle(
    vi: Vec3,
    f_hot: &[NbrHot],
    r_hot: &[NbrHot],
    vel: &[Vec3],
    rb_vw: &[Vec3],
    wall_wg: f64,
    wall_n: Vec3,
) -> f64 {
    let mut drho = 0.0;
    for e in f_hot {
        drho += (vi - vel[e.idx as usize]).dot(e.grad);
    }
    for e in r_hot {
        drho += (vi - rb_vw[e.idx as usize]).dot(e.grad);
    }
    if wall_wg > 0.0 {
        drho -= wall_wg * vi.dot(wall_n);
    }
    drho
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn pressure_dv_for_particle(
    ki: f64,
    f_hot: &[NbrHot],
    r_hot: &[NbrHot],
    kappa: &[f64],
    rb: &RigidCloudWorld,
    m_f: f64,
    dt_sub: f64,
    wall_wg: f64,
    wall_n: Vec3,
    mut wrenches: Option<&mut [(Vec3, Vec3)]>,
) -> Vec3 {
    let mut dv = Vec3::ZERO;
    for e in f_hot {
        let ksum = ki + kappa[e.idx as usize];
        if ksum > 0.0 {
            dv += e.grad * (-dt_sub * ksum);
        }
    }
    if ki > 0.0 {
        let neg_dt_ki = -dt_sub * ki;
        let mf_ki = m_f * ki;
        for e in r_hot {
            dv += e.grad * neg_dt_ki;
            if let Some(ws) = wrenches.as_deref_mut() {
                let k = e.idx as usize;
                let f_r = e.grad * mf_ki;
                let owner = rb.owner[k];
                let r_lev = rb.xw[k] - rb.body_pos[owner];
                ws[owner].0 += f_r;
                ws[owner].1 += r_lev.cross(f_r);
            }
        }
        if wall_wg > 0.0 {
            dv += wall_n * (dt_sub * ki * wall_wg);
        }
    }
    dv
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn nonpressure_for_particle(
    vi: Vec3,
    rhoi: f64,
    wi: Vec3,
    wi_norm: f64,
    f_hot: &[NbrHot],
    f_aux: &[NbrAux],
    r_hot: &[NbrHot],
    r_aux: &[NbrAux],
    vel: &[Vec3],
    rho: &[f64],
    vort: &[Vec3],
    rb: &RigidCloudWorld,
    cfg: &DfsphConfig,
    h: f64,
    h_half: f64,
    eta2: f64,
    inv_h: f64,
    sigma3: f64,
    coh_norm: f64,
    m_f: f64,
    inv_m: f64,
    rho0: f64,
    dt_sub: f64,
    inv_dt: f64,
    use_vort: bool,
    cap_speed: bool,
    max_sp2: f64,
    wall_wg: f64,
    wall_iw: f64,
    wall_phi: f64,
    wall_n: Vec3,
    mut wrenches: Option<&mut [(Vec3, Vec3)]>,
) -> (Vec3, Vec3) {
    let mut ai = cfg.gravity;
    let mut dv_xsph = Vec3::ZERO;
    let mut eta_vort = Vec3::ZERO;
    let r_min_rb = 0.35 * h;
    let r_wall = 0.225 * h;

    for (eh, ea) in f_hot.iter().zip(f_aux.iter()) {
        let j = eh.idx as usize;
        let r_vec = ea.rvec;
        let r = ea.r;
        let r2 = r * r;
        let rhoj = rho[j];
        let rho_bar = (0.5 * (rhoi + rhoj)).max(EPS_SAFE);
        let dw_r = ea.dwr;
        let dv = vi - vel[j];
        let v_dot_x = dv.dot(r_vec);
        let mut visc_coeff = 0.0;
        if cfg.alpha_visc > 0.0 && v_dot_x < 0.0 {
            let pi_ij = -(cfg.alpha_visc * h_half * cfg.sound_speed * v_dot_x)
                / (rho_bar * (r2 + eta2));
            visc_coeff -= pi_ij;
        }
        if cfg.nu_visc > 0.0 {
            visc_coeff += (10.0 * cfg.nu_visc * v_dot_x) / (rho_bar * (r2 + eta2));
        }
        if visc_coeff != 0.0 {
            ai += eh.grad * visc_coeff;
        }
        if cfg.cohesion > 0.0 {
            let c_r = sph_cohesion_c(r, h, coh_norm);
            let k_coh = -(cfg.cohesion * m_f * c_r * (rho0 / rho_bar)) / r.max(EPS_NORM);
            ai += r_vec * k_coh;
        }
        if cfg.xsph_eps > 0.0 {
            let w_ij = sph_w(r, inv_h, sigma3);
            let xs = cfg.xsph_eps * (m_f / rho_bar) * w_ij;
            dv_xsph -= dv * xs;
        }
        if use_vort {
            let wj_norm = vort[j].norm();
            let vg = (m_f / rhoj.max(EPS_SAFE)) * (wj_norm - wi_norm) * dw_r;
            eta_vort += r_vec * vg;
        }
    }

    for (eh, ea) in r_hot.iter().zip(r_aux.iter()) {
        let k = eh.idx as usize;
        let r_vec = ea.rvec;
        let r = ea.r;
        let r2 = r * r;
        let dv = vi - rb.vw[k];
        let v_dot_x = dv.dot(r_vec);
        let rho_bar = (0.5 * (rhoi + rho0)).max(EPS_SAFE);
        let mut visc_coeff = 0.0;
        if cfg.rb_alpha > 0.0 && v_dot_x < 0.0 {
            let pi_ik = -(cfg.rb_alpha * h_half * cfg.sound_speed * v_dot_x)
                / (rho_bar * (r2 + eta2));
            visc_coeff -= pi_ik;
        }
        if cfg.rb_nu > 0.0 {
            visc_coeff += (10.0 * cfg.rb_nu * v_dot_x) / (rho_bar * (r2 + eta2));
        }
        let mut f_k_to_i = eh.grad * (m_f * visc_coeff);

        let owner = rb.owner[k];
        if r < r_min_rb {
            let mb = rb.body_mass[owner];
            let inv_mb = if mb > EPS_SAFE && mb < 1e12 {
                1.0 / mb
            } else {
                0.0
            };
            let m_eff = 1.0 / (inv_m + inv_mb);
            let pen = r_min_rb - r;
            let inv_r = 1.0 / r;
            let vn = v_dot_x * inv_r;
            let fn_val = 0.15 * m_eff * inv_dt * (0.25 * pen * inv_dt + (-vn).max(0.0));
            f_k_to_i += r_vec * (fn_val * inv_r);
        }

        // Exact Newton's 3rd law: +F on fluid, -F & torque on rigid body
        ai += f_k_to_i * inv_m;
        if let Some(ws) = wrenches.as_deref_mut() {
            let neg_f = -f_k_to_i;
            let r_lev = rb.xw[k] - rb.body_pos[owner];
            ws[owner].0 += neg_f;
            ws[owner].1 += r_lev.cross(neg_f);
        }
    }

    if use_vort {
        let eta_mag = eta_vort.norm();
        if eta_mag > EPS_NORM {
            let n_v = eta_vort / eta_mag;
            let mut av = n_v.cross(wi) * cfg.vorticity_eps;
            let av_mag = av.norm();
            let av_cap = 0.25 * vi.norm() * inv_dt + 5.0;
            if av_mag > av_cap {
                av = av * (av_cap / av_mag);
            }
            ai += av;
        }
    }

    if wall_wg > 0.0 {
        if cfg.wall_nu > 0.0 {
            let g_visc = ((2.0 * cfg.wall_nu * rho0 / rhoi.max(EPS_SAFE)) * wall_iw * inv_h)
                .min(0.25 * inv_dt);
            ai -= vi * g_visc;
        }
        if wall_phi < r_wall {
            let pen = r_wall - wall_phi;
            let vn = vi.dot(wall_n);
            let a_pen = 0.30 * inv_dt * (0.35 * pen * inv_dt + (-vn).max(0.0));
            ai += wall_n * a_pen;
        }
    }

    let mut v_new = vi + ai * dt_sub;
    if cap_speed {
        let sp2 = v_new.norm_sq();
        if !sp2.is_finite() {
            v_new = Vec3::ZERO;
        } else if sp2 > max_sp2 {
            v_new = v_new * (cfg.max_speed / sp2.sqrt());
        }
    }
    (v_new, dv_xsph)
}

/// CPU FP64 Divergence-Free SPH fluid solver with vorticity confinement, warm-starting,
/// and exact two-way buoyant rigid-body coupling.
pub struct DfsphFluidSolverRs {
    pub config: DfsphConfig,
    pub inv_h: f64,
    pub sigma3: f64,
    pub coh_norm: f64,
    pub particle_mass: f64,
    grid: SpatialHashGrid,
    // Reusable scratch buffers for zero steady-state heap allocation per substep.
    rb: RigidCloudWorld,
    nbr: NeighborCache,
    scratch_drho: Vec<f64>,
    scratch_kappa_acc: Vec<f64>,
    wrench_tot: Vec<(Vec3, Vec3)>,
    wrench_sub: Vec<(Vec3, Vec3)>,
    prev_dt_sub: f64,
}

impl DfsphFluidSolverRs {
    /// Construct a validated DFSPH solver from `config`.
    pub fn new(config: DfsphConfig) -> Result<Self, String> {
        if !(config.spacing.is_finite() && config.spacing > 0.0) {
            return Err(format!("spacing must be > 0, got {}", config.spacing));
        }
        if !(config.support_radius.is_finite() && config.support_radius > 0.0) {
            return Err(format!(
                "support_radius must be > 0, got {}",
                config.support_radius
            ));
        }
        if !(config.rest_density.is_finite() && config.rest_density > 0.0) {
            return Err(format!(
                "rest_density must be > 0, got {}",
                config.rest_density
            ));
        }
        if !(config.dfsph_omega > 0.0 && config.dfsph_omega <= 1.0) {
            return Err(format!(
                "dfsph_omega must lie in (0, 1], got {}",
                config.dfsph_omega
            ));
        }
        if !(config.vorticity_eps.is_finite() && config.vorticity_eps >= 0.0) {
            return Err(format!(
                "vorticity_eps must be finite and >= 0, got {}",
                config.vorticity_eps
            ));
        }
        let h = config.support_radius;
        let inv_h = 1.0 / h;
        let sigma3 = 8.0 / (PI * h * h * h);
        let coh_norm = 32.0 / (PI * h.powi(9));
        let particle_mass = config.rest_density * config.spacing.powi(3);
        if !(inv_h.is_finite()
            && sigma3.is_finite()
            && coh_norm.is_finite()
            && particle_mass.is_finite()
            && particle_mass > 0.0)
        {
            return Err("derived SPH kernel/mass constants overflowed or underflowed".to_string());
        }
        Ok(Self {
            config,
            inv_h,
            sigma3,
            coh_norm,
            particle_mass,
            grid: SpatialHashGrid::new(),
            rb: RigidCloudWorld::new(),
            nbr: NeighborCache::new(),
            scratch_drho: Vec::new(),
            scratch_kappa_acc: Vec::new(),
            wrench_tot: Vec::new(),
            wrench_sub: Vec::new(),
            prev_dt_sub: 0.0,
        })
    }

    fn rebuild_nbrs_inner(
        &mut self,
        pos: &[Vec3],
        mut rho_alpha: Option<(&mut [f64], &mut [f64])>,
        need_aux: bool,
    ) {
        let n = pos.len();
        self.grid.rebuild(pos, &self.rb.xw, self.inv_h);

        let h = self.config.support_radius;
        let h2 = h * h;
        let inv_h = self.inv_h;
        let sigma3 = self.sigma3;
        let m_f = self.particle_mass;
        let rho0 = self.config.rest_density;
        let rho_h = rho0 * inv_h;
        let denom_floor = (1e-4 * rho_h * rho_h).max(EPS_PIVOT);
        let cfg = &self.config;
        let rb = &self.rb;
        let grid = &self.grid;
        let nbr = &mut self.nbr;

        nbr.wall_wg.resize(n, 0.0);
        nbr.wall_iw.resize(n, 0.0);
        nbr.wall_phi.resize(n, f64::INFINITY);
        nbr.wall_normal.resize(n, Vec3::EZ);

        if n < SPH_PAR_THRESHOLD {
            nbr.use_rows = false;
            nbr.f_offsets.clear();
            nbr.f_hot.clear();
            nbr.f_aux.clear();
            nbr.r_offsets.clear();
            nbr.r_hot.clear();
            nbr.r_aux.clear();
            nbr.f_offsets.reserve(n + 1);
            nbr.r_offsets.reserve(n + 1);
            nbr.f_offsets.push(0);
            nbr.r_offsets.push(0);
            for i in 0..n {
                let (rho_c, alpha_i, w_wg, w_iw, w_phi, w_n) = build_particle_nbrs_and_density(
                    i,
                    n,
                    pos,
                    rb,
                    grid,
                    cfg,
                    h,
                    h2,
                    inv_h,
                    sigma3,
                    m_f,
                    rho0,
                    denom_floor,
                    need_aux,
                    &mut nbr.f_hot,
                    &mut nbr.f_aux,
                    &mut nbr.r_hot,
                    &mut nbr.r_aux,
                );
                if let Some((ref mut rho_s, ref mut alpha_s)) = rho_alpha {
                    rho_s[i] = rho_c;
                    alpha_s[i] = alpha_i;
                }
                nbr.wall_wg[i] = w_wg;
                nbr.wall_iw[i] = w_iw;
                nbr.wall_phi[i] = w_phi;
                nbr.wall_normal[i] = w_n;
                nbr.f_offsets.push(nbr.f_hot.len());
                nbr.r_offsets.push(nbr.r_hot.len());
            }
        } else {
            nbr.use_rows = true;
            if nbr.rows.len() != n {
                nbr.rows.resize_with(n, NbrRow::new);
            }
            if let Some((rho_s, alpha_s)) = rho_alpha {
                nbr.rows
                    .par_iter_mut()
                    .zip(rho_s.par_iter_mut())
                    .zip(alpha_s.par_iter_mut())
                    .zip(nbr.wall_wg.par_iter_mut())
                    .zip(nbr.wall_iw.par_iter_mut())
                    .zip(nbr.wall_phi.par_iter_mut())
                    .zip(nbr.wall_normal.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, ((((((row, rho_o), alpha_o), wg_o), iw_o), phi_o), wn_o))| {
                        row.f_hot.clear();
                        row.f_aux.clear();
                        row.r_hot.clear();
                        row.r_aux.clear();
                        let (rho_c, alpha_i, w_wg, w_iw, w_phi, w_n) =
                            build_particle_nbrs_and_density(
                                i,
                                n,
                                pos,
                                rb,
                                grid,
                                cfg,
                                h,
                                h2,
                                inv_h,
                                sigma3,
                                m_f,
                                rho0,
                                denom_floor,
                                need_aux,
                                &mut row.f_hot,
                                &mut row.f_aux,
                                &mut row.r_hot,
                                &mut row.r_aux,
                            );
                        *rho_o = rho_c;
                        *alpha_o = alpha_i;
                        *wg_o = w_wg;
                        *iw_o = w_iw;
                        *phi_o = w_phi;
                        *wn_o = w_n;
                    });
            } else {
                nbr.rows
                    .par_iter_mut()
                    .zip(nbr.wall_wg.par_iter_mut())
                    .zip(nbr.wall_iw.par_iter_mut())
                    .zip(nbr.wall_phi.par_iter_mut())
                    .zip(nbr.wall_normal.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, ((((row, wg_o), iw_o), phi_o), wn_o))| {
                        row.f_hot.clear();
                        row.f_aux.clear();
                        row.r_hot.clear();
                        row.r_aux.clear();
                        let (_rho_c, _alpha_i, w_wg, w_iw, w_phi, w_n) =
                            build_particle_nbrs_and_density(
                                i,
                                n,
                                pos,
                                rb,
                                grid,
                                cfg,
                                h,
                                h2,
                                inv_h,
                                sigma3,
                                m_f,
                                rho0,
                                denom_floor,
                                need_aux,
                                &mut row.f_hot,
                                &mut row.f_aux,
                                &mut row.r_hot,
                                &mut row.r_aux,
                            );
                        *wg_o = w_wg;
                        *iw_o = w_iw;
                        *phi_o = w_phi;
                        *wn_o = w_n;
                    });
            }
        }
    }

    fn rebuild_phase(&mut self, state: &mut DfsphParticleState, need_aux: bool) {
        let n = state.len();
        if state.rho.len() != n {
            state.rho.resize(n, self.config.rest_density);
        }
        if state.alpha.len() != n {
            state.alpha.resize(n, 0.0);
        }
        self.rebuild_nbrs_inner(
            &state.pos,
            Some((&mut state.rho, &mut state.alpha)),
            need_aux,
        );
    }

    /// Compute particle densities `rho` and DFSPH stiffness factors `alpha_i`.
    pub fn compute_density_and_alpha(
        &mut self,
        state: &mut DfsphParticleState,
        bodies: &[RigidBuoyantBody],
    ) {
        self.rb.fill(bodies);
        self.rebuild_phase(state, true);
    }

    fn compute_vorticity_cached(state: &mut DfsphParticleState, nbr: &NeighborCache) {
        let n = state.len();
        if state.vorticity.len() != n {
            state.vorticity.resize(n, Vec3::ZERO);
        }
        let vel = &state.vel;
        let rho = &state.rho;
        let vort = &mut state.vorticity;
        if n < SPH_PAR_THRESHOLD {
            for i in 0..n {
                let (f_hot, _) = nbr.hot_slices(i);
                vort[i] = vorticity_for_particle(vel[i], f_hot, vel, rho);
            }
        } else {
            vort.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let (f_hot, _) = nbr.hot_slices(i);
                *dst = vorticity_for_particle(vel[i], f_hot, vel, rho);
            });
        }
    }

    /// Compute SPH vorticity `omega_i = sum_j (m_f / rho_j) (v_i - v_j) x grad_i W_ij`.
    pub fn compute_vorticity(&self, state: &mut DfsphParticleState) {
        Self::compute_vorticity_cached(state, &self.nbr);
    }

    fn eval_drho_dt_cached(
        nbr: &NeighborCache,
        rb: &RigidCloudWorld,
        state: &DfsphParticleState,
        out_drho: &mut Vec<f64>,
    ) {
        let n = state.len();
        if out_drho.len() != n {
            out_drho.resize(n, 0.0);
        }
        let vel = &state.vel;
        let rb_vw = &rb.vw;
        if n < SPH_PAR_THRESHOLD {
            for i in 0..n {
                let (f_hot, r_hot) = nbr.hot_slices(i);
                out_drho[i] = drho_dt_for_particle(
                    vel[i],
                    f_hot,
                    r_hot,
                    vel,
                    rb_vw,
                    nbr.wall_wg[i],
                    nbr.wall_normal[i],
                );
            }
        } else {
            out_drho.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let (f_hot, r_hot) = nbr.hot_slices(i);
                *dst = drho_dt_for_particle(
                    vel[i],
                    f_hot,
                    r_hot,
                    vel,
                    rb_vw,
                    nbr.wall_wg[i],
                    nbr.wall_normal[i],
                );
            });
        }
    }

    /// Evaluate the material density rate `d(rho_i)/dt` for all particles using current grid.
    pub fn eval_drho_dt(
        &mut self,
        state: &DfsphParticleState,
        bodies: &[RigidBuoyantBody],
    ) -> Vec<f64> {
        self.rb.fill(bodies);
        self.rebuild_nbrs_inner(&state.pos, None, false);
        Self::eval_drho_dt_cached(&self.nbr, &self.rb, state, &mut self.scratch_drho);
        self.scratch_drho.clone()
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_nonpressure_cached(
        cfg: &DfsphConfig,
        inv_h: f64,
        sigma3: f64,
        coh_norm: f64,
        m_f: f64,
        nbr: &NeighborCache,
        rb: &RigidCloudWorld,
        state: &mut DfsphParticleState,
        body_wrenches: &mut [(Vec3, Vec3)],
        dt_sub: f64,
    ) {
        if !(dt_sub.is_finite() && dt_sub > 0.0) {
            return;
        }
        let n = state.len();
        let nb = body_wrenches.len();
        let has_rb_w = nb > 0 && !rb.xw.is_empty();
        if state.v_star.len() != n {
            state.v_star.resize(n, Vec3::ZERO);
        }
        if state.xsph_dv.len() != n {
            state.xsph_dv.resize(n, Vec3::ZERO);
        }
        let h = cfg.support_radius;
        let h_half = 0.5 * h;
        let eta2 = 0.01 * h_half * h_half;
        let inv_m = 1.0 / m_f;
        let rho0 = cfg.rest_density;
        let inv_dt = 1.0 / dt_sub.max(1e-9);
        let use_vort = cfg.vorticity_eps > 0.0;
        let max_sp = cfg.max_speed;
        let cap_speed = max_sp > 0.0 && max_sp.is_finite();
        let max_sp2 = max_sp * max_sp;

        let vel = &state.vel;
        let rho = &state.rho;
        let vort = &state.vorticity;
        let v_star = &mut state.v_star;
        let xsph_dv = &mut state.xsph_dv;

        if n < SPH_PAR_THRESHOLD {
            for i in 0..n {
                let wi = if use_vort { vort[i] } else { Vec3::ZERO };
                let wi_norm = if use_vort { wi.norm() } else { 0.0 };
                let (f_hot, f_aux, r_hot, r_aux) = nbr.all_slices(i);
                let w_opt = if has_rb_w {
                    Some(&mut body_wrenches[..])
                } else {
                    None
                };
                let (vn, xs) = nonpressure_for_particle(
                    vel[i],
                    rho[i],
                    wi,
                    wi_norm,
                    f_hot,
                    f_aux,
                    r_hot,
                    r_aux,
                    vel,
                    rho,
                    vort,
                    rb,
                    cfg,
                    h,
                    h_half,
                    eta2,
                    inv_h,
                    sigma3,
                    coh_norm,
                    m_f,
                    inv_m,
                    rho0,
                    dt_sub,
                    inv_dt,
                    use_vort,
                    cap_speed,
                    max_sp2,
                    nbr.wall_wg[i],
                    nbr.wall_iw[i],
                    nbr.wall_phi[i],
                    nbr.wall_normal[i],
                    w_opt,
                );
                v_star[i] = vn;
                xsph_dv[i] = xs;
            }
        } else if !has_rb_w {
            v_star
                .par_iter_mut()
                .zip(xsph_dv.par_iter_mut())
                .enumerate()
                .for_each(|(i, (vs, xs))| {
                    let wi = if use_vort { vort[i] } else { Vec3::ZERO };
                    let wi_norm = if use_vort { wi.norm() } else { 0.0 };
                    let (f_hot, f_aux, r_hot, r_aux) = nbr.all_slices(i);
                    let (vn, dxs) = nonpressure_for_particle(
                        vel[i],
                        rho[i],
                        wi,
                        wi_norm,
                        f_hot,
                        f_aux,
                        r_hot,
                        r_aux,
                        vel,
                        rho,
                        vort,
                        rb,
                        cfg,
                        h,
                        h_half,
                        eta2,
                        inv_h,
                        sigma3,
                        coh_norm,
                        m_f,
                        inv_m,
                        rho0,
                        dt_sub,
                        inv_dt,
                        use_vort,
                        cap_speed,
                        max_sp2,
                        nbr.wall_wg[i],
                        nbr.wall_iw[i],
                        nbr.wall_phi[i],
                        nbr.wall_normal[i],
                        None,
                    );
                    *vs = vn;
                    *xs = dxs;
                });
        } else {
            let w_delta: Vec<(Vec3, Vec3)> = v_star
                .par_iter_mut()
                .zip(xsph_dv.par_iter_mut())
                .enumerate()
                .fold(
                    || vec![(Vec3::ZERO, Vec3::ZERO); nb],
                    |mut local_w, (i, (vs, xs))| {
                        let wi = if use_vort { vort[i] } else { Vec3::ZERO };
                        let wi_norm = if use_vort { wi.norm() } else { 0.0 };
                        let (f_hot, f_aux, r_hot, r_aux) = nbr.all_slices(i);
                        let (vn, dxs) = nonpressure_for_particle(
                            vel[i],
                            rho[i],
                            wi,
                            wi_norm,
                            f_hot,
                            f_aux,
                            r_hot,
                            r_aux,
                            vel,
                            rho,
                            vort,
                            rb,
                            cfg,
                            h,
                            h_half,
                            eta2,
                            inv_h,
                            sigma3,
                            coh_norm,
                            m_f,
                            inv_m,
                            rho0,
                            dt_sub,
                            inv_dt,
                            use_vort,
                            cap_speed,
                            max_sp2,
                            nbr.wall_wg[i],
                            nbr.wall_iw[i],
                            nbr.wall_phi[i],
                            nbr.wall_normal[i],
                            Some(&mut local_w),
                        );
                        *vs = vn;
                        *xs = dxs;
                        local_w
                    },
                )
                .reduce(
                    || vec![(Vec3::ZERO, Vec3::ZERO); nb],
                    |mut a, b| {
                        for bi in 0..nb {
                            a[bi].0 += b[bi].0;
                            a[bi].1 += b[bi].1;
                        }
                        a
                    },
                );
            for bi in 0..nb {
                body_wrenches[bi].0 += w_delta[bi].0;
                body_wrenches[bi].1 += w_delta[bi].1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_pressure_vel_cached(
        cfg: &DfsphConfig,
        m_f: f64,
        nbr: &NeighborCache,
        rb: &RigidCloudWorld,
        state: &mut DfsphParticleState,
        body_wrenches: &mut [(Vec3, Vec3)],
        dt_sub: f64,
    ) {
        let n = state.len();
        let nb = body_wrenches.len();
        let has_rb_w = nb > 0 && !rb.xw.is_empty();
        let max_sp = cfg.max_speed;
        let cap_speed = max_sp > 0.0 && max_sp.is_finite();
        let max_sp2 = max_sp * max_sp;
        let kappa = &state.kappa;
        let vel = &mut state.vel;

        if n < SPH_PAR_THRESHOLD {
            for i in 0..n {
                let (f_hot, r_hot) = nbr.hot_slices(i);
                let w_opt = if has_rb_w {
                    Some(&mut body_wrenches[..])
                } else {
                    None
                };
                // Disjoint from `state.kappa`/`state.pos` -> update `vel[i]` directly in place.
                let dv = pressure_dv_for_particle(
                    kappa[i],
                    f_hot,
                    r_hot,
                    kappa,
                    rb,
                    m_f,
                    dt_sub,
                    nbr.wall_wg[i],
                    nbr.wall_normal[i],
                    w_opt,
                );
                let mut vn = vel[i] + dv;
                if cap_speed {
                    let sp2 = vn.norm_sq();
                    if !sp2.is_finite() {
                        vn = Vec3::ZERO;
                    } else if sp2 > max_sp2 {
                        vn = vn * (max_sp / sp2.sqrt());
                    }
                }
                vel[i] = vn;
            }
        } else if !has_rb_w {
            vel.par_iter_mut().enumerate().for_each(|(i, v_i)| {
                let (f_hot, r_hot) = nbr.hot_slices(i);
                let dv = pressure_dv_for_particle(
                    kappa[i],
                    f_hot,
                    r_hot,
                    kappa,
                    rb,
                    m_f,
                    dt_sub,
                    nbr.wall_wg[i],
                    nbr.wall_normal[i],
                    None,
                );
                let mut vn = *v_i + dv;
                if cap_speed {
                    let sp2 = vn.norm_sq();
                    if !sp2.is_finite() {
                        vn = Vec3::ZERO;
                    } else if sp2 > max_sp2 {
                        vn = vn * (max_sp / sp2.sqrt());
                    }
                }
                *v_i = vn;
            });
        } else {
            let w_delta: Vec<(Vec3, Vec3)> = vel
                .par_iter_mut()
                .enumerate()
                .fold(
                    || vec![(Vec3::ZERO, Vec3::ZERO); nb],
                    |mut local_w, (i, v_i)| {
                        let (f_hot, r_hot) = nbr.hot_slices(i);
                        let dv = pressure_dv_for_particle(
                            kappa[i],
                            f_hot,
                            r_hot,
                            kappa,
                            rb,
                            m_f,
                            dt_sub,
                            nbr.wall_wg[i],
                            nbr.wall_normal[i],
                            Some(&mut local_w),
                        );
                        let mut vn = *v_i + dv;
                        if cap_speed {
                            let sp2 = vn.norm_sq();
                            if !sp2.is_finite() {
                                vn = Vec3::ZERO;
                            } else if sp2 > max_sp2 {
                                vn = vn * (max_sp / sp2.sqrt());
                            }
                        }
                        *v_i = vn;
                        local_w
                    },
                )
                .reduce(
                    || vec![(Vec3::ZERO, Vec3::ZERO); nb],
                    |mut a, b| {
                        for bi in 0..nb {
                            a[bi].0 += b[bi].0;
                            a[bi].1 += b[bi].1;
                        }
                        a
                    },
                );
            for bi in 0..nb {
                body_wrenches[bi].0 += w_delta[bi].0;
                body_wrenches[bi].1 += w_delta[bi].1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_constant_density_cached(
        cfg: &DfsphConfig,
        m_f: f64,
        prev_dt_sub: f64,
        nbr: &NeighborCache,
        rb: &RigidCloudWorld,
        scratch_drho: &mut Vec<f64>,
        kappa_acc: &mut Vec<f64>,
        state: &mut DfsphParticleState,
        body_wrenches: &mut [(Vec3, Vec3)],
        dt_sub: f64,
        iters: usize,
    ) {
        if !(dt_sub.is_finite() && dt_sub > 0.0) {
            return;
        }
        let n = state.len();
        let rho0 = cfg.rest_density;
        let omega = cfg.dfsph_omega;
        let inv_h2 = 1.0 / (dt_sub * dt_sub).max(1e-18);

        if state.pressure.len() != n {
            state.pressure.resize(n, 0.0);
        }
        state.pressure.fill(0.0);
        if state.kappa.len() != n {
            state.kappa.resize(n, 0.0);
        }
        kappa_acc.resize(n, 0.0);
        kappa_acc.fill(0.0);

        // Optional Bender & Koschier (2017) warm-start
        if cfg.warm_start
            && prev_dt_sub.is_finite()
            && prev_dt_sub > EPS_SAFE
            && cfg.warm_start_factor > 0.0
            && state.kappa_dens_prev.len() == n
        {
            let dt_ratio = (prev_dt_sub / dt_sub.max(EPS_SAFE)).clamp(0.0, 2.0);
            let scale = cfg.warm_start_factor * dt_ratio;
            let mut any_ws = false;
            for i in 0..n {
                if state.rho[i] >= 0.8 * rho0 && state.kappa_dens_prev[i] > 0.0 {
                    let kw = state.kappa_dens_prev[i] * scale;
                    state.kappa[i] = kw;
                    state.pressure[i] += state.rho[i] * state.rho[i] * kw;
                    kappa_acc[i] += kw;
                    any_ws = true;
                } else {
                    state.kappa[i] = 0.0;
                }
            }
            if any_ws {
                Self::apply_pressure_vel_cached(cfg, m_f, nbr, rb, state, body_wrenches, dt_sub);
            }
        }

        for _ in 0..iters {
            Self::eval_drho_dt_cached(nbr, rb, state, scratch_drho);
            for i in 0..n {
                let rho_i = state.rho[i];
                let rho_star = rho_i + dt_sub * scratch_drho[i];
                let err = (rho_star - rho0).max(0.0);
                let kap = omega * err * inv_h2 * state.alpha[i];
                state.kappa[i] = kap;
                state.pressure[i] += rho_i * rho_i * kap;
                kappa_acc[i] += kap;
            }
            Self::apply_pressure_vel_cached(cfg, m_f, nbr, rb, state, body_wrenches, dt_sub);
        }

        if state.kappa_dens_prev.len() != n {
            state.kappa_dens_prev.resize(n, 0.0);
        }
        state.kappa_dens_prev.copy_from_slice(kappa_acc);
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_divergence_free_cached(
        cfg: &DfsphConfig,
        m_f: f64,
        prev_dt_sub: f64,
        nbr: &NeighborCache,
        rb: &RigidCloudWorld,
        scratch_drho: &mut Vec<f64>,
        kappa_acc: &mut Vec<f64>,
        state: &mut DfsphParticleState,
        body_wrenches: &mut [(Vec3, Vec3)],
        dt_sub: f64,
        iters: usize,
    ) {
        if !(dt_sub.is_finite() && dt_sub > 0.0) {
            return;
        }
        let n = state.len();
        let rho0 = cfg.rest_density;
        let omega = cfg.dfsph_omega;
        let inv_h = 1.0 / dt_sub.max(1e-9);

        if state.kappa.len() != n {
            state.kappa.resize(n, 0.0);
        }
        kappa_acc.resize(n, 0.0);
        kappa_acc.fill(0.0);

        if cfg.warm_start
            && prev_dt_sub.is_finite()
            && prev_dt_sub > EPS_SAFE
            && cfg.warm_start_factor > 0.0
            && state.kappa_div_prev.len() == n
        {
            let dt_ratio = (prev_dt_sub / dt_sub.max(EPS_SAFE)).clamp(0.0, 2.0);
            let scale = cfg.warm_start_factor * dt_ratio;
            let mut any_ws = false;
            for i in 0..n {
                if state.rho[i] >= 0.75 * rho0 && state.kappa_div_prev[i] > 0.0 {
                    let kw = state.kappa_div_prev[i] * scale;
                    state.kappa[i] = kw;
                    kappa_acc[i] += kw;
                    any_ws = true;
                } else {
                    state.kappa[i] = 0.0;
                }
            }
            if any_ws {
                Self::apply_pressure_vel_cached(cfg, m_f, nbr, rb, state, body_wrenches, dt_sub);
            }
        }

        for _ in 0..iters {
            Self::eval_drho_dt_cached(nbr, rb, state, scratch_drho);
            for i in 0..n {
                if state.rho[i] < 0.75 * rho0 || scratch_drho[i] <= 0.0 {
                    state.kappa[i] = 0.0;
                    continue;
                }
                let kap = omega * scratch_drho[i] * inv_h * state.alpha[i];
                state.kappa[i] = kap;
                kappa_acc[i] += kap;
            }
            Self::apply_pressure_vel_cached(cfg, m_f, nbr, rb, state, body_wrenches, dt_sub);
        }

        if state.kappa_div_prev.len() != n {
            state.kappa_div_prev.resize(n, 0.0);
        }
        state.kappa_div_prev.copy_from_slice(kappa_acc);
    }

    /// Run a standalone divergence-free velocity projection on current positions & velocities.
    pub fn project_divergence_free(
        &mut self,
        state: &mut DfsphParticleState,
        bodies: &mut [RigidBuoyantBody],
        dt_sub: f64,
        iters: usize,
    ) {
        if !(dt_sub.is_finite() && dt_sub > 0.0) {
            return;
        }
        let nb = bodies.len();
        self.rb.fill(bodies);
        self.rebuild_phase(state, false);
        self.wrench_sub.resize(nb, (Vec3::ZERO, Vec3::ZERO));
        self.wrench_sub.fill((Vec3::ZERO, Vec3::ZERO));
        Self::solve_divergence_free_cached(
            &self.config,
            self.particle_mass,
            self.prev_dt_sub,
            &self.nbr,
            &self.rb,
            &mut self.scratch_drho,
            &mut self.scratch_kappa_acc,
            state,
            &mut self.wrench_sub,
            dt_sub,
            iters,
        );
        for (b, &(f, tau)) in bodies.iter_mut().zip(self.wrench_sub.iter()) {
            b.force_accum += f;
            b.torque_accum += tau;
        }
    }

    fn advect_particles(&self, state: &mut DfsphParticleState, dt_sub: f64) {
        let r_clamp = 0.35 * self.config.spacing;
        let rest = if self.config.wall_restitution.is_finite() {
            self.config.wall_restitution.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let fric = if self.config.wall_friction.is_finite() {
            self.config.wall_friction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let cfg = &self.config;

        for i in 0..state.len() {
            let mut v = state.vel[i];
            let mut p = state.pos[i] + (v + state.xsph_dv[i]) * dt_sub;

            if cfg.enable_boundaries {
                // Clamp against all violated tank planes sequentially so corners stay watertight
                let mut planes: [(f64, Vec3); 5] = [(0.0, Vec3::EZ); 5];
                planes[0] = (p.z() - cfg.ground_z, Vec3::EZ);
                let mut n_planes = 1usize;
                if let Some([x0, x1, y0, y1]) = cfg.tank_xy {
                    planes[1] = (p.x() - x0, Vec3::EX);
                    planes[2] = (x1 - p.x(), -Vec3::EX);
                    planes[3] = (p.y() - y0, Vec3::EY);
                    planes[4] = (y1 - p.y(), -Vec3::EY);
                    n_planes = 5;
                }
                for &(phi, n) in &planes[..n_planes] {
                    if phi < r_clamp {
                        let pen = r_clamp - phi;
                        p += n * pen;
                        let vn = v.dot(n);
                        if vn < 0.0 {
                            v += n * (-(1.0 + rest) * vn);
                            if fric > 0.0 {
                                let vn2 = v.dot(n);
                                let vt = v - n * vn2;
                                let keep = (1.0 - fric).max(0.0);
                                v = n * vn2 + vt * keep;
                            }
                        }
                    }
                }
            }
            state.pos[i] = p;
            state.vel[i] = v;
        }
    }

    /// Advance the DFSPH fluid (and optionally integrate coupled buoyant rigid bodies) over `dt`.
    pub fn step(
        &mut self,
        state: &mut DfsphParticleState,
        bodies: &mut [RigidBuoyantBody],
        dt: Option<f64>,
        substeps: Option<usize>,
        integrate_bodies: bool,
    ) -> Result<(), String> {
        let dt_tot = dt.unwrap_or(self.config.dt);
        if !(dt_tot.is_finite() && dt_tot >= 0.0) {
            return Err(format!("dt must be finite and >= 0, got {dt_tot}"));
        }
        if dt_tot == 0.0 {
            return Ok(());
        }
        let n_sub = substeps.unwrap_or(self.config.substeps).max(1);
        let dt_sub = dt_tot / (n_sub as f64);
        let inv_sub = 1.0 / (n_sub as f64);
        let nb = bodies.len();

        self.wrench_tot.resize(nb, (Vec3::ZERO, Vec3::ZERO));
        self.wrench_tot.fill((Vec3::ZERO, Vec3::ZERO));
        self.wrench_sub.resize(nb, (Vec3::ZERO, Vec3::ZERO));
        for b in bodies.iter_mut() {
            b.clear_wrench();
        }

        for _ in 0..n_sub {
            self.wrench_sub.fill((Vec3::ZERO, Vec3::ZERO));
            self.rb.fill(bodies);
            // Phase 1 (pre-advection): single spatial-hash + CSR neighbor list + aux + wall cache.
            self.rebuild_phase(state, true);

            if self.config.vorticity_eps > 0.0 {
                Self::compute_vorticity_cached(state, &self.nbr);
            }

            Self::apply_nonpressure_cached(
                &self.config,
                self.inv_h,
                self.sigma3,
                self.coh_norm,
                self.particle_mass,
                &self.nbr,
                &self.rb,
                state,
                &mut self.wrench_sub,
                dt_sub,
            );
            state.vel.copy_from_slice(&state.v_star);

            Self::solve_constant_density_cached(
                &self.config,
                self.particle_mass,
                self.prev_dt_sub,
                &self.nbr,
                &self.rb,
                &mut self.scratch_drho,
                &mut self.scratch_kappa_acc,
                state,
                &mut self.wrench_sub,
                dt_sub,
                self.config.dfsph_dens_iters,
            );

            self.advect_particles(state, dt_sub);

            // Phase 2 (post-advection): bodies did not move yet -> reuse `self.rb`, skip aux edges.
            self.rebuild_phase(state, false);

            Self::solve_divergence_free_cached(
                &self.config,
                self.particle_mass,
                self.prev_dt_sub,
                &self.nbr,
                &self.rb,
                &mut self.scratch_drho,
                &mut self.scratch_kappa_acc,
                state,
                &mut self.wrench_sub,
                dt_sub,
                self.config.dfsph_div_iters,
            );

            self.prev_dt_sub = dt_sub;

            for (bi, b) in bodies.iter_mut().enumerate() {
                self.wrench_tot[bi].0 += self.wrench_sub[bi].0 * inv_sub;
                self.wrench_tot[bi].1 += self.wrench_sub[bi].1 * inv_sub;
                if integrate_bodies {
                    b.force_accum = self.wrench_sub[bi].0;
                    b.torque_accum = self.wrench_sub[bi].1;
                    let floor = if self.config.enable_boundaries {
                        Some(self.config.ground_z)
                    } else {
                        None
                    };
                    b.integrate(self.config.gravity, dt_sub, floor);
                }
            }
        }

        for (bi, b) in bodies.iter_mut().enumerate() {
            b.force_accum = self.wrench_tot[bi].0;
            b.torque_accum = self.wrench_tot[bi].1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cubic_spline_kernel_and_wall_integrals() {
        let h = 0.1;
        let inv_h = 1.0 / h;
        let sigma3 = 8.0 / (PI * h * h * h);
        assert!((sph_w(0.0, inv_h, sigma3) - sigma3).abs() < 1e-12);
        assert_eq!(sph_w(h, inv_h, sigma3), 0.0);
        // Check dW/dr via central finite difference
        for &r in &[0.02, 0.045, 0.07] {
            let eps = 1e-7;
            let num = (sph_w(r + eps, inv_h, sigma3) - sph_w(r - eps, inv_h, sigma3)) / (2.0 * eps);
            let ana = sph_dw_over_r(r, inv_h, sigma3) * r;
            assert!((num - ana).abs() < 1e-5 * ana.abs().max(1.0));
        }
        // Check -dPsi/dd == I(d)
        for &d in &[0.1, 0.35, 0.5, 0.75] {
            let eps = 1e-7;
            let num = -(sph_wall_psi(d + eps) - sph_wall_psi(d - eps)) / (2.0 * eps);
            let ana = sph_wall_i(d);
            assert!((num - ana).abs() < 1e-6);
        }
    }

    #[test]
    fn test_hydrostatic_rest_density_stability() {
        let sp = 0.05;
        let cfg = DfsphConfig {
            spacing: sp,
            support_radius: 2.0 * sp,
            rest_density: 1000.0,
            dfsph_dens_iters: 10,
            dfsph_div_iters: 4,
            dfsph_omega: 0.65,
            dt: 0.002,
            substeps: 1,
            ground_z: 0.0,
            tank_xy: Some([0.0, 0.25, 0.0, 0.25]),
            ..Default::default()
        };
        let mut solver = DfsphFluidSolverRs::new(cfg.clone()).expect("solver");
        let mut state = DfsphParticleState::make_fluid_block(
            [0.0, 0.25],
            [0.0, 0.25],
            [0.0, 0.25],
            sp,
            1000.0,
        )
        .expect("block");
        let mut bodies = Vec::new();
        for _ in 0..25 {
            solver.step(&mut state, &mut bodies, None, None, false).expect("step");
        }
        assert!(state.is_finite());
        let max_rho = state.rho.iter().copied().fold(0.0_f64, f64::max);
        assert!(
            max_rho < 1.15 * cfg.rest_density,
            "hydrostatic max density drifted too high: {max_rho}"
        );
        let min_z = state.pos.iter().map(|p| p.z()).fold(f64::INFINITY, f64::min);
        assert!(min_z >= 0.0, "particles leaked below floor: {min_z}");
    }

    #[test]
    fn test_divergence_free_projection_reduces_max_drho_dt() {
        let sp = 0.05;
        let cfg = DfsphConfig {
            spacing: sp,
            support_radius: 2.0 * sp,
            rest_density: 1000.0,
            dfsph_omega: 0.6,
            warm_start: false,
            enable_boundaries: false,
            ..Default::default()
        };
        let mut solver = DfsphFluidSolverRs::new(cfg).expect("solver");
        let mut state = DfsphParticleState::make_fluid_block(
            [-0.15, 0.15],
            [-0.15, 0.15],
            [-0.15, 0.15],
            sp,
            1000.0,
        )
        .expect("block");
        // Converging inward velocity field -> strong positive compression (drho/dt > 0)
        for (p, v) in state.pos.iter().zip(state.vel.iter_mut()) {
            *v = -(*p) * 3.0;
        }
        let mut bodies = Vec::new();
        solver.compute_density_and_alpha(&mut state, &bodies);
        let active: Vec<usize> = (0..state.len())
            .filter(|&i| state.rho[i] >= 0.75 * solver.config.rest_density)
            .collect();
        assert!(!active.is_empty(), "expected interior fluid particles with rho >= 0.75 * rho0");

        let before = solver.eval_drho_dt(&state, &bodies);
        let max_before = active.iter().map(|&i| before[i].abs()).fold(0.0_f64, f64::max);
        assert!(max_before > 10.0);

        solver.project_divergence_free(&mut state, &mut bodies, 0.002, 16);
        let after = solver.eval_drho_dt(&state, &bodies);
        let max_after = active.iter().map(|&i| after[i].abs()).fold(0.0_f64, f64::max);
        assert!(
            max_after < 0.35 * max_before,
            "expected divergence-free projection to reduce max |drho/dt|: {max_before} -> {max_after}"
        );
    }

    #[test]
    fn test_vorticity_confinement_finite_and_boosts_curl() {
        let sp = 0.05;
        let base_cfg = DfsphConfig {
            spacing: sp,
            support_radius: 2.0 * sp,
            rest_density: 1000.0,
            alpha_visc: 0.05,
            nu_visc: 1e-3,
            xsph_eps: 0.0,
            cohesion: 0.0,
            enable_boundaries: false,
            gravity: Vec3::ZERO,
            warm_start: false,
            dfsph_dens_iters: 2,
            dfsph_div_iters: 2,
            dt: 0.002,
            substeps: 1,
            ..Default::default()
        };
        let mut cfg_v = base_cfg.clone();
        cfg_v.vorticity_eps = 2.0;

        let make_swirl = || {
            let mut s = DfsphParticleState::make_fluid_block(
                [-0.15, 0.15],
                [-0.15, 0.15],
                [-0.10, 0.10],
                sp,
                1000.0,
            )
            .expect("block");
            for (p, v) in s.pos.iter().zip(s.vel.iter_mut()) {
                let r2 = p.x() * p.x() + p.y() * p.y();
                let amp = (-r2 / (0.08 * 0.08)).exp() * 6.0;
                *v = Vec3::new(-amp * p.y(), amp * p.x(), 0.0);
            }
            s
        };

        let mut s_off = make_swirl();
        let mut s_on = make_swirl();
        let mut solver_off = DfsphFluidSolverRs::new(base_cfg).expect("off");
        let mut solver_on = DfsphFluidSolverRs::new(cfg_v).expect("on");
        let mut b1 = Vec::new();
        let mut b2 = Vec::new();

        for _ in 0..8 {
            solver_off.step(&mut s_off, &mut b1, None, None, false).expect("off step");
            solver_on.step(&mut s_on, &mut b2, None, None, false).expect("on step");
        }
        assert!(s_on.is_finite());
        solver_off.compute_density_and_alpha(&mut s_off, &b1);
        solver_off.compute_vorticity(&mut s_off);
        solver_on.compute_density_and_alpha(&mut s_on, &b2);
        solver_on.compute_vorticity(&mut s_on);

        let curl_off: f64 = s_off.vorticity.iter().map(|w| w.norm()).sum();
        let curl_on: f64 = s_on.vorticity.iter().map(|w| w.norm()).sum();
        assert!(curl_off.is_finite() && curl_on.is_finite());
        assert!(
            curl_on > curl_off,
            "expected vorticity confinement to boost/preserve curl: on={curl_on}, off={curl_off}"
        );
    }

    #[test]
    fn test_buoyant_sphere_floats_and_conserves_momentum_pairwise() {
        // Part 1: Exact pairwise linear momentum conservation in gravity-free, wall-free coupling
        let sp = 0.05;
        let cfg_cons = DfsphConfig {
            spacing: sp,
            support_radius: 2.0 * sp,
            rest_density: 1000.0,
            gravity: Vec3::ZERO,
            enable_boundaries: false,
            warm_start: false,
            xsph_eps: 0.0,
            cohesion: 0.0,
            vorticity_eps: 0.0,
            max_speed: 1000.0,
            dt: 0.001,
            substeps: 1,
            dfsph_dens_iters: 4,
            dfsph_div_iters: 2,
            ..Default::default()
        };
        let mut solver_c = DfsphFluidSolverRs::new(cfg_cons).expect("solver");
        let mut fluid_c = DfsphParticleState::make_fluid_block(
            [-0.12, 0.12],
            [-0.12, 0.12],
            [-0.12, 0.12],
            sp,
            1000.0,
        )
        .expect("block");
        let mut sphere_c = RigidBuoyantBody::sphere(Vec3::new(0.0, 0.0, 0.0), 0.08, 500.0, sp);
        sphere_c.lin_vel = Vec3::new(0.0, 0.0, 1.5);
        let p_mom = |f: &DfsphParticleState, b: &RigidBuoyantBody, mf: f64| -> Vec3 {
            let pf: Vec3 = f.vel.iter().copied().fold(Vec3::ZERO, |acc, v| acc + v) * mf;
            pf + b.lin_vel * b.mass
        };
        let p0 = p_mom(&fluid_c, &sphere_c, solver_c.particle_mass);
        let mut bodies_c = vec![sphere_c];
        for _ in 0..5 {
            solver_c
                .step(&mut fluid_c, &mut bodies_c, None, None, true)
                .expect("step");
        }
        let p1 = p_mom(&fluid_c, &bodies_c[0], solver_c.particle_mass);
        assert!(
            (p1 - p0).norm() < 1e-10,
            "expected pairwise momentum conservation: p0={p0:?}, p1={p1:?}"
        );

        // Part 2: Light buoyant sphere (rho=300 < 1000) floats above floor under gravity
        let cfg_b = DfsphConfig {
            spacing: sp,
            support_radius: 2.0 * sp,
            rest_density: 1000.0,
            gravity: Vec3::new(0.0, 0.0, -9.81),
            ground_z: 0.0,
            tank_xy: Some([-0.15, 0.15, -0.15, 0.15]),
            enable_boundaries: true,
            dfsph_dens_iters: 8,
            dfsph_div_iters: 4,
            dt: 0.002,
            substeps: 1,
            ..Default::default()
        };
        let mut solver_b = DfsphFluidSolverRs::new(cfg_b).expect("buoyancy solver");
        let mut fluid_b = DfsphParticleState::make_fluid_block(
            [-0.15, 0.15],
            [-0.15, 0.15],
            [0.0, 0.30],
            sp,
            1000.0,
        )
        .expect("tank fluid");
        let r = 0.06;
        let sphere_b = RigidBuoyantBody::sphere(Vec3::new(0.0, 0.0, 0.12), r, 300.0, sp);
        let mut bodies_b = vec![sphere_b];
        for _ in 0..40 {
            solver_b
                .step(&mut fluid_b, &mut bodies_b, None, None, true)
                .expect("buoy step");
        }
        assert!(fluid_b.is_finite());
        assert!(
            bodies_b[0].pos.z() > r + 0.02,
            "expected buoyant sphere to float above floor, got z={}",
            bodies_b[0].pos.z()
        );
    }

    #[test]
    fn test_edge_cases_spatial_hash_empty_zero_dt_and_zero_mass_body() {
        // Degenerate fluid block range and NaN vorticity config rejected cleanly.
        assert!(DfsphParticleState::make_fluid_block([0.1, 0.1], [0.0, 0.1], [0.0, 0.1], 0.05, 1000.0).is_err());
        let mut bad_cfg = DfsphConfig::default();
        bad_cfg.vorticity_eps = f64::NAN;
        assert!(DfsphFluidSolverRs::new(bad_cfg).is_err());

        // Negative and extreme coordinates must not overflow or panic in spatial hash.
        let cfg = DfsphConfig {
            enable_boundaries: false,
            gravity: Vec3::ZERO,
            warm_start: true,
            ..Default::default()
        };
        let mut solver = DfsphFluidSolverRs::new(cfg).unwrap();
        let mut state = DfsphParticleState::new(
            vec![
                Vec3::new(-0.02, -0.02, -0.02),
                Vec3::new(-0.02, -0.02, -0.02 + 0.04),
                Vec3::new(-1e12, 1e12, -1e12),
                Vec3::new(1e12, -1e12, 1e12),
            ],
            1000.0,
        );
        let mut bodies = Vec::new();
        solver.compute_density_and_alpha(&mut state, &bodies);
        assert!(state.alpha.iter().all(|v| v.is_finite() && *v > 0.0));
        solver.project_divergence_free(&mut state, &mut bodies, 0.0, 4);
        solver.project_divergence_free(&mut state, &mut bodies, -0.001, 4);
        solver.project_divergence_free(&mut state, &mut bodies, f64::NAN, 4);
        solver.step(&mut state, &mut bodies, Some(0.002), Some(1), false).unwrap();
        assert!(state.is_finite());

        // Empty fluid + zero-mass / zero-inertia / NaN-inertia rigid body.
        let mut empty = DfsphParticleState::new(Vec::new(), 1000.0);
        let mut b_zero = RigidBuoyantBody::sphere(Vec3::new(0.0, 0.0, 0.5), 0.05, 500.0, 0.05);
        b_zero.mass = 0.0;
        let mut b_bad_i = RigidBuoyantBody::box_body(Vec3::new(0.0, 0.0, 0.5), [0.0, 0.05, 0.05], 500.0, 0.05, Some(1));
        b_bad_i.inv_inertia_body = Vec3::new(f64::NAN, f64::INFINITY, -1.0);
        b_bad_i.torque_accum = Vec3::new(1.0, 2.0, 3.0);
        b_bad_i.integrate(Vec3::new(0.0, 0.0, -9.81), 0.0, None);
        b_bad_i.integrate(Vec3::new(0.0, 0.0, -9.81), -0.01, None);
        b_bad_i.integrate(Vec3::new(0.0, 0.0, -9.81), 0.01, None);
        assert!(b_bad_i.ang_vel.x().is_finite() && b_bad_i.ang_vel.y().is_finite() && b_bad_i.ang_vel.z().is_finite());
        assert_eq!(b_bad_i.ang_vel, Vec3::ZERO);

        let mut bodies_e = vec![b_zero, b_bad_i];
        solver.step(&mut empty, &mut bodies_e, Some(0.002), Some(1), true).unwrap();
        assert_eq!(bodies_e[0].pos, Vec3::new(0.0, 0.0, 0.5));
    }

    #[test]
    fn test_torque_free_rotation_conserves_angular_momentum_euler_gyroscopic() {
        let mut body = RigidBuoyantBody {
            pos: Vec3::ZERO,
            quat: Quat::IDENTITY,
            lin_vel: Vec3::ZERO,
            ang_vel: Vec3::new(1.0, 1.0, 0.0),
            mass: 1.0,
            inv_inertia_body: Vec3::new(1.0, 0.5, 1.0 / 3.0), // I = diag(1, 2, 3)
            radius: 0.1,
            volumes: vec![],
            local_pos: vec![],
            force_accum: Vec3::ZERO,
            torque_accum: Vec3::ZERO,
            lin_damping: 0.0,
            ang_damping: 0.0,
        };
        let world_ang_mom = |b: &RigidBuoyantBody| -> Vec3 {
            let r = b.quat.to_mat3();
            let wb = r.transpose().mul_vec(b.ang_vel);
            let lb = Vec3::new(
                wb.x() / b.inv_inertia_body.x(),
                wb.y() / b.inv_inertia_body.y(),
                wb.z() / b.inv_inertia_body.z(),
            );
            r.mul_vec(lb)
        };
        let l0 = world_ang_mom(&body);
        assert!((l0 - Vec3::new(1.0, 2.0, 0.0)).norm() < 1e-12);

        let dt = 0.005;
        body.integrate(Vec3::ZERO, dt, None);
        // Check initial Euler gyroscopic slope: I_z dw_z/dt = (I_x - I_y) w_x w_y = -1 -> dw_z/dt = -1/3.
        let wb1 = body.quat.to_mat3().transpose().mul_vec(body.ang_vel);
        assert!(
            ((wb1.z() / dt) - (-1.0 / 3.0)).abs() < 1e-2,
            "expected initial dw_z/dt ~ -0.3333, got {}",
            wb1.z() / dt
        );

        for _ in 0..400 {
            body.integrate(Vec3::ZERO, dt, None);
            let lt = world_ang_mom(&body);
            assert!(
                (lt - l0).norm() < 1e-12,
                "angular momentum drift: L0={l0:?}, Lt={lt:?}"
            );
        }
    }
}
