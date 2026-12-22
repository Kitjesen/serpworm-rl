//! Pure-Rust Unified Multi-Body World (`UnifiedCpuWorldRs` & Rayon `UnifiedCpuBatchWorldRs`).
//!
//! Combines:
//! - Articulated floating/fixed robots via [`FeatherstoneSolverG<f64>`] (`ABA`/`CRBA`/sparse `L^T D L`),
//! - Dynamic & static free rigid bodies (`Sphere`, `Box`, `Capsule`) and non-convex [`CompoundShapeRs`]
//!   assemblies (hollow cups, L-brackets, multi-part concave hulls),
//! - Coupled multi-body Delassus Projected Gauss-Seidel (PGS) with `condim=3/4/6` (Coulomb +
//!   torsional spin + rolling friction), persistent contact warm-starting, and Baumgarte-free
//!   split-impulse positional penetration recovery,
//! - Zero-overhead Rayon parallel multi-environment batching (`UnifiedCpuBatchWorldRs`).

use std::collections::HashMap;
use std::sync::Arc;

use fg_math::SolRefImp;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::featherstone::{
    ArticulationTreeRs, FeatherstoneConfig, FeatherstoneSolver, FeatherstoneStepDiag,
};

// ============================================================================
// Lightweight FP64 SO(3)/SE(3) Vector & Quaternion Helpers
// ============================================================================

#[inline(always)]
fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline(always)]
fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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
fn v3_norm(a: [f64; 3]) -> f64 {
    v3_dot(a, a).sqrt()
}

#[inline(always)]
fn q4_unit(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        .sqrt()
        .max(1e-15);
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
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
fn q4_rotate_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    q4_rotate([-q[0], -q[1], -q[2], q[3]], v)
}

#[inline(always)]
fn q4_exp_step(q: [f64; 4], omega_w: [f64; 3], dt: f64) -> [f64; 4] {
    let om = v3_scale(omega_w, 0.5 * dt);
    let th2 = v3_dot(om, om);
    let (sinc, c) = if th2 < 1e-16 {
        (1.0 - th2 / 6.0, 1.0 - 0.5 * th2)
    } else {
        let th = th2.sqrt();
        (th.sin() / th, th.cos())
    };
    q4_unit(q4_mul([om[0] * sinc, om[1] * sinc, om[2] * sinc, c], q))
}

#[inline(always)]
fn tangent_basis(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_v = if n[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let t1_raw = v3_cross(ref_v, n);
    let t1_len = v3_norm(t1_raw).max(1e-15);
    let t1 = v3_scale(t1_raw, 1.0 / t1_len);
    let t2 = v3_cross(n, t1);
    (t1, t2)
}

/// Closest point on segment `[a, b]` to point `p`.
#[inline(always)]
fn closest_pt_segment(a: [f64; 3], b: [f64; 3], p: [f64; 3]) -> [f64; 3] {
    let ab = v3_sub(b, a);
    let d2 = v3_dot(ab, ab);
    if d2 < 1e-18 {
        return a;
    }
    let t = (v3_dot(v3_sub(p, a), ab) / d2).clamp(0.0, 1.0);
    v3_add(a, v3_scale(ab, t))
}

/// Closest points `(c1, c2)` between segments `[p1, q1]` and `[p2, q2]`.
fn closest_pts_seg_seg(
    p1: [f64; 3],
    q1: [f64; 3],
    p2: [f64; 3],
    q2: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let d1 = v3_sub(q1, p1);
    let d2 = v3_sub(q2, p2);
    let r = v3_sub(p1, p2);
    let a = v3_dot(d1, d1);
    let e = v3_dot(d2, d2);
    let f = v3_dot(d2, r);
    let (s, t) = if a <= 1e-18 && e <= 1e-18 {
        (0.0, 0.0)
    } else if a <= 1e-18 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = v3_dot(d1, r);
        if e <= 1e-18 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = v3_dot(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-18 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (v3_add(p1, v3_scale(d1, s)), v3_add(p2, v3_scale(d2, t)))
}

// ============================================================================
// Rigid Shapes & Non-Convex Compound Shapes
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PrimitiveShapeRs {
    Sphere { radius: f64 },
    Box { half_extents: [f64; 3] },
    Capsule { radius: f64, half_height: f64 },
}

impl PrimitiveShapeRs {
    pub fn bounding_radius(&self) -> f64 {
        match *self {
            Self::Sphere { radius } => radius,
            Self::Box { half_extents: h } => (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt(),
            Self::Capsule {
                radius,
                half_height,
            } => radius + half_height,
        }
    }

    pub fn volume(&self) -> f64 {
        match *self {
            Self::Sphere { radius } => (4.0 / 3.0) * std::f64::consts::PI * radius.powi(3),
            Self::Box { half_extents: h } => 8.0 * h[0] * h[1] * h[2],
            Self::Capsule {
                radius,
                half_height,
            } => {
                std::f64::consts::PI * radius * radius * (2.0 * half_height + (4.0 / 3.0) * radius)
            }
        }
    }

    pub fn diag_inertia(&self, mass: f64) -> [f64; 3] {
        match *self {
            Self::Sphere { radius } => {
                let i = 0.4 * mass * radius * radius;
                [i, i, i]
            }
            Self::Box { half_extents: h } => {
                let c = mass / 3.0;
                [
                    c * (h[1] * h[1] + h[2] * h[2]),
                    c * (h[0] * h[0] + h[2] * h[2]),
                    c * (h[0] * h[0] + h[1] * h[1]),
                ]
            }
            Self::Capsule {
                radius,
                half_height,
            } => {
                let h = 2.0 * half_height;
                let iz = 0.5 * mass * radius * radius;
                let ix = mass * (0.25 * radius * radius + h * h / 12.0 + 0.4 * radius * radius);
                [ix, ix, iz]
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompoundChildRs {
    pub shape: PrimitiveShapeRs,
    pub local_pos: [f64; 3],
    pub local_quat_xyzw: [f64; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompoundShapeRs {
    pub children: Vec<CompoundChildRs>,
}

impl CompoundShapeRs {
    pub fn new(children: Vec<CompoundChildRs>) -> Self {
        Self { children }
    }

    /// Watertight open-cavity hollow cup composed of a flat floor + polygonal perimeter wall boxes.
    ///
    /// Local origin is centered in XY with bottom outer face at `z = 0.0`, inner cavity floor at
    /// `z = wall_thick`, and open top rim at `z = height`.
    pub fn hollow_cup(radius: f64, height: f64, wall_thick: f64, num_walls: usize) -> Self {
        let n = num_walls.max(6);
        let mut children = Vec::with_capacity(n + 1);
        // Bottom floor slab spanning `z in [0, wall_thick]`
        let floor_half_xy = (radius - 0.1 * wall_thick).max(0.01);
        children.push(CompoundChildRs {
            shape: PrimitiveShapeRs::Box {
                half_extents: [floor_half_xy, floor_half_xy, 0.5 * wall_thick],
            },
            local_pos: [0.0, 0.0, 0.5 * wall_thick],
            local_quat_xyzw: [0.0, 0.0, 0.0, 1.0],
        });

        let wall_h = (height - wall_thick).max(0.01);
        let wall_z = wall_thick + 0.5 * wall_h;
        let dtheta = 2.0 * std::f64::consts::PI / (n as f64);
        let chord_half = radius * (0.5 * dtheta).tan() + 0.25 * wall_thick;
        for k in 0..n {
            let th = (k as f64) * dtheta;
            let (s, c) = th.sin_cos();
            let qz = [0.0, 0.0, (0.5 * th).sin(), (0.5 * th).cos()];
            children.push(CompoundChildRs {
                shape: PrimitiveShapeRs::Box {
                    half_extents: [0.5 * wall_thick, chord_half, 0.5 * wall_h],
                },
                local_pos: [radius * c, radius * s, wall_z],
                local_quat_xyzw: qz,
            });
        }
        Self { children }
    }

    /// Concave L-bracket composed of two orthogonal box arms.
    pub fn l_bracket(arm_len: f64, thickness: f64, width: f64) -> Self {
        let ht = 0.5 * thickness;
        let hw = 0.5 * width;
        let ha = 0.5 * arm_len;
        Self {
            children: vec![
                CompoundChildRs {
                    shape: PrimitiveShapeRs::Box {
                        half_extents: [ha, hw, ht],
                    },
                    local_pos: [ha, 0.0, ht],
                    local_quat_xyzw: [0.0, 0.0, 0.0, 1.0],
                },
                CompoundChildRs {
                    shape: PrimitiveShapeRs::Box {
                        half_extents: [ht, hw, ha],
                    },
                    local_pos: [ht, 0.0, ha + thickness],
                    local_quat_xyzw: [0.0, 0.0, 0.0, 1.0],
                },
            ],
        }
    }

    pub fn bounding_radius(&self) -> f64 {
        self.children
            .iter()
            .map(|c| v3_norm(c.local_pos) + c.shape.bounding_radius())
            .fold(0.0_f64, f64::max)
    }

    pub fn diag_inertia(&self, total_mass: f64) -> [f64; 3] {
        let total_vol: f64 = self
            .children
            .iter()
            .map(|c| c.shape.volume().max(1e-9))
            .sum::<f64>()
            .max(1e-9);
        let mut diag = [0.0_f64; 3];
        for c in &self.children {
            let m = total_mass * (c.shape.volume().max(1e-9) / total_vol);
            let i_loc = c.shape.diag_inertia(m);
            let [x, y, z] = c.local_pos;
            diag[0] += i_loc[0] + m * (y * y + z * z);
            diag[1] += i_loc[1] + m * (x * x + z * z);
            diag[2] += i_loc[2] + m * (x * x + y * y);
        }
        [diag[0].max(1e-6), diag[1].max(1e-6), diag[2].max(1e-6)]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RigidShapeRs {
    Sphere { radius: f64 },
    Box { half_extents: [f64; 3] },
    Capsule { radius: f64, half_height: f64 },
    Compound(CompoundShapeRs),
}

impl RigidShapeRs {
    pub fn bounding_radius(&self) -> f64 {
        match self {
            Self::Sphere { radius } => *radius,
            Self::Box { half_extents } => PrimitiveShapeRs::Box {
                half_extents: *half_extents,
            }
            .bounding_radius(),
            Self::Capsule {
                radius,
                half_height,
            } => radius + half_height,
            Self::Compound(c) => c.bounding_radius(),
        }
    }

    pub fn diag_inertia(&self, mass: f64) -> [f64; 3] {
        match self {
            Self::Sphere { radius } => PrimitiveShapeRs::Sphere { radius: *radius }.diag_inertia(mass),
            Self::Box { half_extents } => PrimitiveShapeRs::Box {
                half_extents: *half_extents,
            }
            .diag_inertia(mass),
            Self::Capsule {
                radius,
                half_height,
            } => PrimitiveShapeRs::Capsule {
                radius: *radius,
                half_height: *half_height,
            }
            .diag_inertia(mass),
            Self::Compound(c) => c.diag_inertia(mass),
        }
    }

    fn visit_primitives<F: FnMut(usize, &PrimitiveShapeRs, [f64; 3], [f64; 4])>(
        &self,
        body_pos: [f64; 3],
        body_quat: [f64; 4],
        mut f: F,
    ) {
        match self {
            Self::Sphere { radius } => {
                f(0, &PrimitiveShapeRs::Sphere { radius: *radius }, body_pos, body_quat);
            }
            Self::Box { half_extents } => {
                f(
                    0,
                    &PrimitiveShapeRs::Box {
                        half_extents: *half_extents,
                    },
                    body_pos,
                    body_quat,
                );
            }
            Self::Capsule {
                radius,
                half_height,
            } => {
                f(
                    0,
                    &PrimitiveShapeRs::Capsule {
                        radius: *radius,
                        half_height: *half_height,
                    },
                    body_pos,
                    body_quat,
                );
            }
            Self::Compound(c) => {
                for (cid, ch) in c.children.iter().enumerate() {
                    let wp = v3_add(body_pos, q4_rotate(body_quat, ch.local_pos));
                    let wq = q4_unit(q4_mul(body_quat, ch.local_quat_xyzw));
                    f(cid, &ch.shape, wp, wq);
                }
            }
        }
    }
}

// ============================================================================
// Dynamic Rigid Body & Unified World Configuration
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamicRigidBodyRs {
    pub name: String,
    pub shape: RigidShapeRs,
    pub fixed: bool,
    pub mass: f64,
    pub inv_mass: f64,
    pub inv_inertia_local: [f64; 3],
    pub mu: f64,
    pub torsional_mu: f64,
    pub rolling_mu: f64,
    pub restitution: f64,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub lin_vel: [f64; 3],
    pub ang_vel: [f64; 3],
    pub contact_force: [f64; 3],
    pub init_pos: [f64; 3],
    pub init_quat: [f64; 4],
}

impl DynamicRigidBodyRs {
    pub fn new(
        name: impl Into<String>,
        shape: RigidShapeRs,
        mass: f64,
        pos: [f64; 3],
        quat: [f64; 4],
        fixed: bool,
    ) -> Self {
        let q = q4_unit(quat);
        let (m, inv_m, inv_i) = if fixed {
            (0.0, 0.0, [0.0; 3])
        } else {
            let m = mass.max(1e-4);
            let i_diag = shape.diag_inertia(m);
            (
                m,
                1.0 / m,
                [
                    1.0 / i_diag[0].max(1e-7),
                    1.0 / i_diag[1].max(1e-7),
                    1.0 / i_diag[2].max(1e-7),
                ],
            )
        };
        Self {
            name: name.into(),
            shape,
            fixed,
            mass: m,
            inv_mass: inv_m,
            inv_inertia_local: inv_i,
            mu: 0.85,
            torsional_mu: 0.02,
            rolling_mu: 0.008,
            restitution: 0.0,
            pos,
            quat: q,
            lin_vel: [0.0; 3],
            ang_vel: [0.0; 3],
            contact_force: [0.0; 3],
            init_pos: pos,
            init_quat: q,
        }
    }

    pub fn with_friction(mut self, mu: f64, torsional_mu: f64, rolling_mu: f64) -> Self {
        self.mu = mu.max(0.0);
        self.torsional_mu = torsional_mu.max(0.0);
        self.rolling_mu = rolling_mu.max(0.0);
        self
    }

    pub fn reset(&mut self) {
        self.pos = self.init_pos;
        self.quat = self.init_quat;
        self.lin_vel = [0.0; 3];
        self.ang_vel = [0.0; 3];
        self.contact_force = [0.0; 3];
    }

    #[inline(always)]
    fn inv_inertia_mul_world(&self, tau_w: [f64; 3]) -> [f64; 3] {
        if self.fixed {
            return [0.0; 3];
        }
        let tau_l = q4_rotate_inv(self.quat, tau_w);
        let dw_l = [
            tau_l[0] * self.inv_inertia_local[0],
            tau_l[1] * self.inv_inertia_local[1],
            tau_l[2] * self.inv_inertia_local[2],
        ];
        q4_rotate(self.quat, dw_l)
    }

    #[inline(always)]
    fn point_vel(&self, p_w: [f64; 3]) -> [f64; 3] {
        v3_add(self.lin_vel, v3_cross(self.ang_vel, v3_sub(p_w, self.pos)))
    }
}

fn default_solimp() -> [f64; 5] {
    [0.9, 0.95, 0.001, 0.5, 2.0]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnifiedWorldConfigRs {
    pub dt: f64,
    pub gravity: [f64; 3],
    pub condim: u8, // 3, 4, or 6
    pub pgs_iters: usize,
    pub erp: f64,
    pub cfm: f64,
    pub warm_start_factor: f64,
    pub split_impulse: bool,
    pub ground_z: f64,
    pub ground_mu: f64,
    pub speculative_margin: f64,
    /// MuJoCo soft-constraint `solref = [timeconst, dampratio]` or direct `[-stiffness, -damping]`.
    /// `[0.0, 0.0]` (default) preserves legacy ERP/CFM behavior.
    #[serde(default)]
    pub solref: [f64; 2],
    /// MuJoCo piecewise-polynomial impedance `solimp = [dmin, dmax, width, midpoint, power]`.
    #[serde(default = "default_solimp")]
    pub solimp: [f64; 5],
    /// Post-PGS zero-regularization tangential refinement iterations (0 disables).
    #[serde(default)]
    pub noslip_iters: usize,
    /// Coupled 4D/6D elliptic friction cone projection when `condim >= 4`.
    #[serde(default)]
    pub elliptic_cone: bool,
    /// Body-pair contact exclusion list `(body_idx_a, body_idx_b)` for `UnifiedCpuWorldRs::bodies`.
    #[serde(default)]
    pub excluded_body_pairs: Vec<(usize, usize)>,
}

impl Default for UnifiedWorldConfigRs {
    fn default() -> Self {
        Self {
            dt: 0.002,
            gravity: [0.0, 0.0, -9.81],
            condim: 4,
            pgs_iters: 24,
            erp: 0.25,
            cfm: 1e-6,
            warm_start_factor: 0.8,
            split_impulse: true,
            ground_z: 0.0,
            ground_mu: 0.9,
            speculative_margin: 0.002,
            solref: [0.0, 0.0],
            solimp: default_solimp(),
            noslip_iters: 0,
            elliptic_cone: false,
            excluded_body_pairs: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct UnifiedStepDiagRs {
    pub num_contacts: usize,
    pub max_penetration_m: f64,
    pub robot_diag: Option<FeatherstoneStepDiag>,
    pub kinetic_energy_j: f64,
}

// ============================================================================
// Primitive Narrowphase Contact Generation (Ground + Pairwise + Robot Links)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct UnifiedContact {
    key: u64,
    /// `None` = static ground or robot link (handled via robot_body_a), `Some(idx)` = rigid body index.
    body_a: Option<usize>,
    body_b: Option<usize>,
    /// Optional articulated robot body index when contact involves the Featherstone robot.
    robot_body_b: Option<usize>,
    point: [f64; 3],
    /// Contact normal pointing from B -> A (pushing A along `+normal`).
    normal: [f64; 3],
    penetration: f64,
    mu: f64,
    torsional_mu: f64,
    rolling_mu: f64,
    restitution: f64,
    /// `[jn, jt1, jt2, j_spin, j_roll1, j_roll2]`
    imp: [f64; 6],
    /// Split-impulse pseudo-normal impulse
    pseudo_jn: f64,
    /// Pre-solve normal relative velocity (captured before warm-start/PGS for `solref`).
    vn_pre: f64,
}

#[inline(always)]
fn contact_key(a: u16, ca: u16, b: u16, cb: u16, feat: u8) -> u64 {
    ((a as u64) << 48)
        | ((ca as u64) << 32)
        | ((b as u64) << 16)
        | ((cb as u64) << 8)
        | (feat as u64)
}

#[allow(clippy::too_many_arguments)]
fn collide_prim_ground(
    body_idx: usize,
    child_idx: usize,
    prim: &PrimitiveShapeRs,
    wp: [f64; 3],
    wq: [f64; 4],
    ground_z: f64,
    margin: f64,
    mu: f64,
    t_mu: f64,
    r_mu: f64,
    rest: f64,
    out: &mut Vec<UnifiedContact>,
) {
    match *prim {
        PrimitiveShapeRs::Sphere { radius } => {
            let gap = (wp[2] - radius) - ground_z;
            if gap <= margin {
                out.push(UnifiedContact {
                    key: contact_key(body_idx as u16, child_idx as u16, 0xFFFF, 0, 0),
                    body_a: Some(body_idx),
                    body_b: None,
                    robot_body_b: None,
                    point: [wp[0], wp[1], ground_z.max(wp[2] - radius)],
                    normal: [0.0, 0.0, 1.0],
                    penetration: -gap,
                    mu,
                    torsional_mu: t_mu,
                    rolling_mu: r_mu,
                    restitution: rest,
                    imp: [0.0; 6],
                    pseudo_jn: 0.0,
                    vn_pre: 0.0,
                });
            }
        }
        PrimitiveShapeRs::Box { half_extents: h } => {
            for feat in 0..8u8 {
                let sx = if (feat & 1) != 0 { h[0] } else { -h[0] };
                let sy = if (feat & 2) != 0 { h[1] } else { -h[1] };
                let sz = if (feat & 4) != 0 { h[2] } else { -h[2] };
                let corner = v3_add(wp, q4_rotate(wq, [sx, sy, sz]));
                let gap = corner[2] - ground_z;
                if gap <= margin {
                    out.push(UnifiedContact {
                        key: contact_key(body_idx as u16, child_idx as u16, 0xFFFF, 0, feat),
                        body_a: Some(body_idx),
                        body_b: None,
                        robot_body_b: None,
                        point: [corner[0], corner[1], ground_z],
                        normal: [0.0, 0.0, 1.0],
                        penetration: -gap,
                        mu,
                        torsional_mu: t_mu,
                        rolling_mu: r_mu,
                        restitution: rest,
                        imp: [0.0; 6],
                        pseudo_jn: 0.0,
                        vn_pre: 0.0,
                    });
                }
            }
        }
        PrimitiveShapeRs::Capsule {
            radius,
            half_height,
        } => {
            for (feat, sign) in [(0u8, -1.0_f64), (1u8, 1.0_f64)] {
                let ep = v3_add(wp, q4_rotate(wq, [0.0, 0.0, sign * half_height]));
                let gap = (ep[2] - radius) - ground_z;
                if gap <= margin {
                    out.push(UnifiedContact {
                        key: contact_key(body_idx as u16, child_idx as u16, 0xFFFF, 0, feat),
                        body_a: Some(body_idx),
                        body_b: None,
                        robot_body_b: None,
                        point: [ep[0], ep[1], ground_z],
                        normal: [0.0, 0.0, 1.0],
                        penetration: -gap,
                        mu,
                        torsional_mu: t_mu,
                        rolling_mu: r_mu,
                        restitution: rest,
                        imp: [0.0; 6],
                        pseudo_jn: 0.0,
                        vn_pre: 0.0,
                    });
                }
            }
        }
    }
}

/// Exact continuous signed distance from world point `pt` to oriented box `(pos_b, quat_b, hb)`.
#[inline]
fn signed_dist_pt_box(pt: [f64; 3], pos_b: [f64; 3], quat_b: [f64; 4], hb: [f64; 3]) -> f64 {
    let rel = q4_rotate_inv(quat_b, v3_sub(pt, pos_b));
    let qx = rel[0].abs() - hb[0];
    let qy = rel[1].abs() - hb[1];
    let qz = rel[2].abs() - hb[2];
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    let oz = qz.max(0.0);
    (ox * ox + oy * oy + oz * oz).sqrt() + qx.max(qy).max(qz).min(0.0)
}

/// 4-step Golden-Section refinement (+ 1 safeguarded parabolic polish step) along capsule segment
/// `[pa, pb]` to locate the deepest point against any continuous SDF `eval_phi` (Wave 15A).
pub fn refine_capsule_sdf_golden<F: FnMut([f64; 3]) -> f64>(
    pa: [f64; 3],
    pb: [f64; 3],
    mut eval_phi: F,
) -> (f64, [f64; 3], f64) {
    const GR: f64 = 0.6180339887498949;
    if !pa.iter().all(|v| v.is_finite()) || !pb.iter().all(|v| v.is_finite()) {
        return (0.0, pa, f64::INFINITY);
    }
    let seg = v3_sub(pb, pa);
    let seg_len2 = v3_dot(seg, seg);
    if !seg_len2.is_finite() || seg_len2 < 1e-24 {
        return (0.0, pa, eval_phi(pa));
    }
    let lerp_pt = |u: f64| {
        let uc = u.clamp(0.0, 1.0);
        v3_add(v3_scale(pa, 1.0 - uc), v3_scale(pb, uc))
    };

    let mut samples = [f64::INFINITY; 5];
    let mut best_idx = 0usize;
    let mut best_phi = f64::INFINITY;
    for (i, s) in samples.iter_mut().enumerate() {
        let u = (i as f64) * 0.25;
        let phi = eval_phi(lerp_pt(u));
        *s = phi;
        if phi.is_finite() && phi < best_phi {
            best_phi = phi;
            best_idx = i;
        }
    }
    let mut best_u = (best_idx as f64) * 0.25;

    let (mut u_lo, mut f_lo, mut u_hi, mut f_hi) = if best_idx == 0 {
        (0.0, samples[0], 0.25, samples[1])
    } else if best_idx == 4 {
        (0.75, samples[3], 1.0, samples[4])
    } else {
        (
            ((best_idx - 1) as f64) * 0.25,
            samples[best_idx - 1],
            ((best_idx + 1) as f64) * 0.25,
            samples[best_idx + 1],
        )
    };

    let mut u1 = (u_hi - GR * (u_hi - u_lo)).clamp(0.0, 1.0);
    let mut u2 = (u_lo + GR * (u_hi - u_lo)).clamp(0.0, 1.0);
    let mut f1 = eval_phi(lerp_pt(u1));
    let mut f2 = eval_phi(lerp_pt(u2));
    if f1.is_finite() && f1 < best_phi {
        best_phi = f1;
        best_u = u1;
    }
    if f2.is_finite() && f2 < best_phi {
        best_phi = f2;
        best_u = u2;
    }

    for _ in 0..4 {
        let go_left = if f1.is_finite() && f2.is_finite() {
            f1 < f2
        } else {
            f1.is_finite()
        };
        if go_left {
            u_hi = u2;
            f_hi = f2;
            u2 = u1;
            f2 = f1;
            u1 = (u_hi - GR * (u_hi - u_lo)).clamp(0.0, 1.0);
            f1 = eval_phi(lerp_pt(u1));
            if f1.is_finite() && f1 < best_phi {
                best_phi = f1;
                best_u = u1;
            }
        } else {
            u_lo = u1;
            f_lo = f1;
            u1 = u2;
            f1 = f2;
            u2 = (u_lo + GR * (u_hi - u_lo)).clamp(0.0, 1.0);
            f2 = eval_phi(lerp_pt(u2));
            if f2.is_finite() && f2 < best_phi {
                best_phi = f2;
                best_u = u2;
            }
        }
    }

    // Single safeguarded parabolic polish step inside the final golden bracket
    let (ul, fl, um, fm, ur, fr) = if f1.is_finite() && (!f2.is_finite() || f1 <= f2) {
        (u_lo, f_lo, u1, f1, u2, f2)
    } else {
        (u1, f1, u2, f2, u_hi, f_hi)
    };
    if fl.is_finite() && fm.is_finite() && fr.is_finite() && ul < um && um < ur {
        let a = um - ul;
        let c = um - ur;
        let da = fm - fl;
        let db = fm - fr;
        let num = a * a * db - c * c * da;
        let den = 2.0 * (a * db - c * da);
        if den.is_finite() && den.abs() > 1e-18 {
            let up = um - num / den;
            if up.is_finite() && up > ul && up < ur {
                let fp = eval_phi(lerp_pt(up));
                if fp.is_finite() && fp < best_phi {
                    best_phi = fp;
                    best_u = up;
                }
            }
        }
    }

    (best_u, lerp_pt(best_u), best_phi)
}

/// Narrowphase contact between primitive A and primitive B; returns `(point, normal_b_to_a, penetration)`.
fn collide_prim_prim(
    pa: &PrimitiveShapeRs,
    pos_a: [f64; 3],
    quat_a: [f64; 4],
    pb: &PrimitiveShapeRs,
    pos_b: [f64; 3],
    quat_b: [f64; 4],
    margin: f64,
) -> Option<([f64; 3], [f64; 3], f64)> {
    match (pa, pb) {
        (
            PrimitiveShapeRs::Sphere { radius: ra },
            PrimitiveShapeRs::Sphere { radius: rb },
        ) => {
            let d = v3_sub(pos_a, pos_b);
            let dist = v3_norm(d);
            let r_sum = ra + rb;
            if dist <= r_sum + margin {
                let n = if dist > 1e-12 {
                    v3_scale(d, 1.0 / dist)
                } else {
                    [0.0, 0.0, 1.0]
                };
                let pt = v3_add(pos_b, v3_scale(n, *rb));
                return Some((pt, n, r_sum - dist));
            }
            None
        }
        (
            PrimitiveShapeRs::Sphere { radius: ra },
            PrimitiveShapeRs::Box { half_extents: hb },
        ) => {
            let rel_b = q4_rotate_inv(quat_b, v3_sub(pos_a, pos_b));
            let clamped = [
                rel_b[0].clamp(-hb[0], hb[0]),
                rel_b[1].clamp(-hb[1], hb[1]),
                rel_b[2].clamp(-hb[2], hb[2]),
            ];
            let diff = v3_sub(rel_b, clamped);
            let dist = v3_norm(diff);
            if dist > 1e-12 {
                if dist <= ra + margin {
                    let n_b = v3_scale(diff, 1.0 / dist);
                    let n_w = q4_rotate(quat_b, n_b);
                    let pt_w = v3_add(pos_b, q4_rotate(quat_b, clamped));
                    return Some((pt_w, n_w, ra - dist));
                }
                None
            } else {
                // Sphere center inside box -> push out along shallowest box face
                let dx = hb[0] - rel_b[0].abs();
                let dy = hb[1] - rel_b[1].abs();
                let dz = hb[2] - rel_b[2].abs();
                let (n_b, depth) = if dx <= dy && dx <= dz {
                    ([if rel_b[0] >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0], dx + ra)
                } else if dy <= dz {
                    ([0.0, if rel_b[1] >= 0.0 { 1.0 } else { -1.0 }, 0.0], dy + ra)
                } else {
                    ([0.0, 0.0, if rel_b[2] >= 0.0 { 1.0 } else { -1.0 }], dz + ra)
                };
                let n_w = q4_rotate(quat_b, n_b);
                Some((pos_a, n_w, depth))
            }
        }
        (PrimitiveShapeRs::Box { .. }, PrimitiveShapeRs::Sphere { .. }) => {
            collide_prim_prim(pb, pos_b, quat_b, pa, pos_a, quat_a, margin)
                .map(|(pt, n, pen)| (pt, v3_scale(n, -1.0), pen))
        }
        (
            PrimitiveShapeRs::Sphere { radius: ra },
            PrimitiveShapeRs::Capsule {
                radius: rb,
                half_height: hhb,
            },
        ) => {
            let axis = q4_rotate(quat_b, [0.0, 0.0, *hhb]);
            let c_b = closest_pt_segment(v3_sub(pos_b, axis), v3_add(pos_b, axis), pos_a);
            let d = v3_sub(pos_a, c_b);
            let dist = v3_norm(d);
            let r_sum = ra + rb;
            if dist <= r_sum + margin {
                let n = if dist > 1e-12 {
                    v3_scale(d, 1.0 / dist)
                } else {
                    [0.0, 0.0, 1.0]
                };
                return Some((v3_add(c_b, v3_scale(n, *rb)), n, r_sum - dist));
            }
            None
        }
        (PrimitiveShapeRs::Capsule { .. }, PrimitiveShapeRs::Sphere { .. }) => {
            collide_prim_prim(pb, pos_b, quat_b, pa, pos_a, quat_a, margin)
                .map(|(pt, n, pen)| (pt, v3_scale(n, -1.0), pen))
        }
        (
            PrimitiveShapeRs::Capsule {
                radius: ra,
                half_height: hha,
            },
            PrimitiveShapeRs::Capsule {
                radius: rb,
                half_height: hhb,
            },
        ) => {
            let ax_a = q4_rotate(quat_a, [0.0, 0.0, *hha]);
            let ax_b = q4_rotate(quat_b, [0.0, 0.0, *hhb]);
            let (ca, cb) = closest_pts_seg_seg(
                v3_sub(pos_a, ax_a),
                v3_add(pos_a, ax_a),
                v3_sub(pos_b, ax_b),
                v3_add(pos_b, ax_b),
            );
            let d = v3_sub(ca, cb);
            let dist = v3_norm(d);
            let r_sum = ra + rb;
            if dist <= r_sum + margin {
                let n = if dist > 1e-12 {
                    v3_scale(d, 1.0 / dist)
                } else {
                    [0.0, 0.0, 1.0]
                };
                return Some((v3_add(cb, v3_scale(n, *rb)), n, r_sum - dist));
            }
            None
        }
        (
            PrimitiveShapeRs::Capsule {
                radius: ra,
                half_height: hha,
            },
            PrimitiveShapeRs::Box { half_extents: hb },
        ) => {
            // 4-step Golden-Section (+ parabolic polish) refinement along capsule segment [pa, pb]
            let ax = q4_rotate(quat_a, [0.0, 0.0, *hha]);
            let pa = v3_sub(pos_a, ax);
            let pb = v3_add(pos_a, ax);
            let (_best_u, best_pt, _best_phi) =
                refine_capsule_sdf_golden(pa, pb, |p| signed_dist_pt_box(p, pos_b, quat_b, *hb));
            let mut best = collide_prim_prim(
                &PrimitiveShapeRs::Sphere { radius: *ra },
                best_pt,
                quat_a,
                &PrimitiveShapeRs::Box { half_extents: *hb },
                pos_b,
                quat_b,
                margin,
            );
            for sp in [pa, pb] {
                if let Some(hit) = collide_prim_prim(
                    &PrimitiveShapeRs::Sphere { radius: *ra },
                    sp,
                    quat_a,
                    &PrimitiveShapeRs::Box { half_extents: *hb },
                    pos_b,
                    quat_b,
                    margin,
                ) {
                    if best.is_none_or(|b| hit.2 > b.2) {
                        best = Some(hit);
                    }
                }
            }
            best
        }
        (PrimitiveShapeRs::Box { .. }, PrimitiveShapeRs::Capsule { .. }) => {
            collide_prim_prim(pb, pos_b, quat_b, pa, pos_a, quat_a, margin)
                .map(|(pt, n, pen)| (pt, v3_scale(n, -1.0), pen))
        }
        (
            PrimitiveShapeRs::Box { half_extents: ha },
            PrimitiveShapeRs::Box { half_extents: hb },
        ) => {
            // Exact 6-face-axis OBB SAT + deepest corner contact point
            let axes_a = [
                q4_rotate(quat_a, [1.0, 0.0, 0.0]),
                q4_rotate(quat_a, [0.0, 1.0, 0.0]),
                q4_rotate(quat_a, [0.0, 0.0, 1.0]),
            ];
            let axes_b = [
                q4_rotate(quat_b, [1.0, 0.0, 0.0]),
                q4_rotate(quat_b, [0.0, 1.0, 0.0]),
                q4_rotate(quat_b, [0.0, 0.0, 1.0]),
            ];
            let d_ba = v3_sub(pos_a, pos_b);
            let mut min_pen = f64::INFINITY;
            let mut best_n = [0.0, 0.0, 1.0];

            for axis in axes_a.iter().chain(axes_b.iter()) {
                let proj_a = ha[0] * v3_dot(*axis, axes_a[0]).abs()
                    + ha[1] * v3_dot(*axis, axes_a[1]).abs()
                    + ha[2] * v3_dot(*axis, axes_a[2]).abs();
                let proj_b = hb[0] * v3_dot(*axis, axes_b[0]).abs()
                    + hb[1] * v3_dot(*axis, axes_b[1]).abs()
                    + hb[2] * v3_dot(*axis, axes_b[2]).abs();
                let dist = v3_dot(d_ba, *axis);
                let pen = (proj_a + proj_b) - dist.abs();
                if pen < -margin {
                    return None;
                }
                if pen < min_pen {
                    min_pen = pen;
                    best_n = if dist >= 0.0 { *axis } else { v3_scale(*axis, -1.0) };
                }
            }

            // Support point of A along -best_n as contact anchor
            let n_in_a = q4_rotate_inv(quat_a, best_n);
            let loc_sup_a = [
                if n_in_a[0] > 0.0 { -ha[0] } else { ha[0] },
                if n_in_a[1] > 0.0 { -ha[1] } else { ha[1] },
                if n_in_a[2] > 0.0 { -ha[2] } else { ha[2] },
            ];
            let pt = v3_add(pos_a, q4_rotate(quat_a, loc_sup_a));
            Some((pt, best_n, min_pen))
        }
    }
}

// ============================================================================
// UnifiedCpuWorldRs & Rayon UnifiedCpuBatchWorldRs
// ============================================================================

/// Pure-Rust unified multi-body world combining an optional articulated [`FeatherstoneSolver`]
/// with dynamic/static free rigid bodies, non-convex [`CompoundShapeRs`], `condim=4/6` friction,
/// persistent contact warm-starting, and split-impulse position recovery.
pub struct UnifiedCpuWorldRs {
    pub cfg: UnifiedWorldConfigRs,
    pub robot: Option<FeatherstoneSolver>,
    pub bodies: Vec<DynamicRigidBodyRs>,
    warm_cache: HashMap<u64, [f64; 6]>,
    contacts: Vec<UnifiedContact>,
    pub step_count: u64,
}

impl Clone for UnifiedCpuWorldRs {
    fn clone(&self) -> Self {
        let robot = self.robot.as_ref().map(|r| {
            let mut nr = FeatherstoneSolver::new(
                Arc::clone(&r.tree),
                Arc::clone(&r.world),
                r.config.clone(),
            )
            .expect("cloning valid FeatherstoneSolver");
            let _ = nr.set_state_f64(&r.q, &r.qd);
            nr.set_targets_f64(&r.act_target);
            nr
        });
        Self {
            cfg: self.cfg.clone(),
            robot,
            bodies: self.bodies.clone(),
            warm_cache: self.warm_cache.clone(),
            contacts: self.contacts.clone(),
            step_count: self.step_count,
        }
    }
}

impl UnifiedCpuWorldRs {
    pub fn new(cfg: UnifiedWorldConfigRs) -> Self {
        Self {
            cfg,
            robot: None,
            bodies: Vec::new(),
            warm_cache: HashMap::new(),
            contacts: Vec::with_capacity(64),
            step_count: 0,
        }
    }

    pub fn with_robot(
        mut self,
        tree: ArticulationTreeRs,
        fs_cfg: Option<FeatherstoneConfig>,
    ) -> Result<Self, String> {
        let mut fc = fs_cfg.unwrap_or_default();
        fc.dt = self.cfg.dt;
        fc.condim = self.cfg.condim as usize;
        fc.pgs_iters = self.cfg.pgs_iters;
        fc.erp = self.cfg.erp;
        fc.warm_start_factor = self.cfg.warm_start_factor;
        fc.split_impulse = self.cfg.split_impulse;
        fc.solref = self.cfg.solref;
        fc.solimp = self.cfg.solimp;
        fc.noslip_iters = self.cfg.noslip_iters;
        fc.elliptic_cone = self.cfg.elliptic_cone;
        self.robot = Some(FeatherstoneSolver::with_flat_ground(Arc::new(tree), fc)?);
        Ok(self)
    }

    pub fn add_body(&mut self, body: DynamicRigidBodyRs) -> usize {
        let idx = self.bodies.len();
        self.bodies.push(body);
        idx
    }

    pub fn body_index(&self, name: &str) -> Option<usize> {
        self.bodies.iter().position(|b| b.name == name)
    }

    pub fn reset(&mut self) {
        if let Some(ref mut r) = self.robot {
            r.reset();
        }
        for b in &mut self.bodies {
            b.reset();
        }
        self.warm_cache.clear();
        self.contacts.clear();
        self.step_count = 0;
    }

    /// Advance the entire unified multi-body world by one timestep `self.cfg.dt`.
    pub fn step(&mut self, robot_targets: Option<&[f64]>) -> Result<UnifiedStepDiagRs, String> {
        let dt = self.cfg.dt;
        let inv_dt = 1.0 / dt.max(1e-9);

        // 1. Advance articulated robot via FeatherstoneSolverG<f64> (if present)
        let robot_diag = if let Some(ref mut r) = self.robot {
            if let Some(t) = robot_targets {
                r.set_targets_f64(t);
            }
            Some(r.step_n(1)?)
        } else {
            None
        };

        // 2. Apply gravity to dynamic free rigid bodies (semi-implicit Euler velocity predict)
        for b in &mut self.bodies {
            b.contact_force = [0.0; 3];
            if !b.fixed {
                b.lin_vel = v3_add(b.lin_vel, v3_scale(self.cfg.gravity, dt));
            }
        }

        // 3. Narrowphase contact generation:
        //    (a) Rigid/Compound vs Ground
        //    (b) Rigid/Compound vs Rigid/Compound
        //    (c) Rigid/Compound vs Robot colliders (two-way momentum impulse exchange)
        self.contacts.clear();
        let nb = self.bodies.len();
        let margin = self.cfg.speculative_margin;

        for i in 0..nb {
            if self.bodies[i].fixed {
                continue;
            }
            let pos_i = self.bodies[i].pos;
            let quat_i = self.bodies[i].quat;
            let mu = self.bodies[i].mu.max(self.cfg.ground_mu);
            let t_mu = self.bodies[i].torsional_mu;
            let r_mu = self.bodies[i].rolling_mu;
            let rest = self.bodies[i].restitution;
            let shape_i = self.bodies[i].shape.clone();
            shape_i.visit_primitives(pos_i, quat_i, |ci, prim, wp, wq| {
                collide_prim_ground(
                    i,
                    ci,
                    prim,
                    wp,
                    wq,
                    self.cfg.ground_z,
                    margin,
                    mu,
                    t_mu,
                    r_mu,
                    rest,
                    &mut self.contacts,
                );
            });
        }

        for i in 0..nb {
            for j in (i + 1)..nb {
                if self.bodies[i].fixed && self.bodies[j].fixed {
                    continue;
                }
                if !self.cfg.excluded_body_pairs.is_empty()
                    && self
                        .cfg
                        .excluded_body_pairs
                        .iter()
                        .any(|&(a, b)| (a == i && b == j) || (a == j && b == i))
                {
                    continue;
                }
                let r_sum = self.bodies[i].shape.bounding_radius()
                    + self.bodies[j].shape.bounding_radius()
                    + margin;
                let dist = v3_norm(v3_sub(self.bodies[i].pos, self.bodies[j].pos));
                if dist > r_sum {
                    continue;
                }
                let mu = self.bodies[i].mu.max(self.bodies[j].mu);
                let t_mu = self.bodies[i].torsional_mu.max(self.bodies[j].torsional_mu);
                let r_mu = self.bodies[i].rolling_mu.max(self.bodies[j].rolling_mu);
                let rest = self.bodies[i].restitution.max(self.bodies[j].restitution);

                let shape_i = self.bodies[i].shape.clone();
                let shape_j = self.bodies[j].shape.clone();
                let pos_i = self.bodies[i].pos;
                let quat_i = self.bodies[i].quat;
                let pos_j = self.bodies[j].pos;
                let quat_j = self.bodies[j].quat;

                shape_i.visit_primitives(pos_i, quat_i, |ci, pi, wpi, wqi| {
                    shape_j.visit_primitives(pos_j, quat_j, |cj, pj, wpj, wqj| {
                        if let Some((pt, n, pen)) =
                            collide_prim_prim(pi, wpi, wqi, pj, wpj, wqj, margin)
                        {
                            self.contacts.push(UnifiedContact {
                                key: contact_key(i as u16, ci as u16, j as u16, cj as u16, 0),
                                body_a: Some(i),
                                body_b: Some(j),
                                robot_body_b: None,
                                point: pt,
                                normal: n,
                                penetration: pen,
                                mu,
                                torsional_mu: t_mu,
                                rolling_mu: r_mu,
                                restitution: rest,
                                imp: [0.0; 6],
                                pseudo_jn: 0.0,
                                vn_pre: 0.0,
                            });
                        }
                    });
                });
            }
        }

        // (c) Dynamic rigid/compound bodies vs articulated robot capsule colliders
        if let Some(ref r) = self.robot {
            let mut x_robot = vec![0.0_f64; r.tree.n_bodies * 7];
            r.write_x_graph_f64(&mut x_robot);
            for i in 0..nb {
                if self.bodies[i].fixed {
                    continue;
                }
                let shape_i = self.bodies[i].shape.clone();
                let pos_i = self.bodies[i].pos;
                let quat_i = self.bodies[i].quat;
                for (cid_r, col) in r.tree.colliders.iter().enumerate() {
                    let rb_id = col.body_id;
                    let base = rb_id * 7;
                    let bp = [x_robot[base], x_robot[base + 1], x_robot[base + 2]];
                    let bq = [
                        x_robot[base + 3],
                        x_robot[base + 4],
                        x_robot[base + 5],
                        x_robot[base + 6],
                    ];
                    let pa_w = v3_add(bp, q4_rotate(bq, col.p_a));
                    let pb_w = v3_add(bp, q4_rotate(bq, col.p_b));
                    let mid = v3_scale(v3_add(pa_w, pb_w), 0.5);
                    let seg = v3_sub(pb_w, pa_w);
                    let seg_len = v3_norm(seg);
                    let cap_prim = if seg_len < 1e-6 {
                        PrimitiveShapeRs::Sphere {
                            radius: col.radius_m,
                        }
                    } else {
                        PrimitiveShapeRs::Capsule {
                            radius: col.radius_m,
                            half_height: 0.5 * seg_len,
                        }
                    };
                    let cap_quat = if seg_len < 1e-6 {
                        [0.0, 0.0, 0.0, 1.0]
                    } else {
                        let d = v3_scale(seg, 1.0 / seg_len);
                        let c_dot = d[2];
                        if c_dot > 1.0 - 1e-12 {
                            [0.0, 0.0, 0.0, 1.0]
                        } else if c_dot < -1.0 + 1e-12 {
                            [1.0, 0.0, 0.0, 0.0]
                        } else {
                            let ax = v3_cross([0.0, 0.0, 1.0], d);
                            let ax_n = v3_norm(ax).max(1e-15);
                            let ang = c_dot.clamp(-1.0, 1.0).acos();
                            let s = (0.5 * ang).sin() / ax_n;
                            q4_unit([ax[0] * s, ax[1] * s, ax[2] * s, (0.5 * ang).cos()])
                        }
                    };
                    let mu = self.bodies[i].mu.max(col.mu);
                    let t_mu = self.bodies[i].torsional_mu;
                    let r_mu = self.bodies[i].rolling_mu;
                    let rest = self.bodies[i].restitution;
                    shape_i.visit_primitives(pos_i, quat_i, |ci, pi, wpi, wqi| {
                        if let Some((pt, n, pen)) =
                            collide_prim_prim(pi, wpi, wqi, &cap_prim, mid, cap_quat, margin)
                        {
                            self.contacts.push(UnifiedContact {
                                key: contact_key(
                                    i as u16,
                                    ci as u16,
                                    0xFE00 | (rb_id as u16),
                                    cid_r as u16,
                                    0,
                                ),
                                body_a: Some(i),
                                body_b: None,
                                robot_body_b: Some(rb_id),
                                point: pt,
                                normal: n,
                                penetration: pen,
                                mu,
                                torsional_mu: t_mu,
                                rolling_mu: r_mu,
                                restitution: rest,
                                imp: [0.0; 6],
                                pseudo_jn: 0.0,
                                vn_pre: 0.0,
                            });
                        }
                    });
                }
            }
        }

        // Snapshot robot world velocities for robot-object relative velocity calculation
        let robot_v_snap: Vec<[f64; 6]> = if let Some(ref r) = self.robot {
            let mut v_flat = vec![0.0_f64; r.tree.n_bodies * 6];
            r.write_v_graph_f64(&mut v_flat);
            (0..r.tree.n_bodies)
                .map(|b| {
                    let o = b * 6;
                    [
                        v_flat[o],
                        v_flat[o + 1],
                        v_flat[o + 2],
                        v_flat[o + 3],
                        v_flat[o + 4],
                        v_flat[o + 5],
                    ]
                })
                .collect()
        } else {
            Vec::new()
        };
        let robot_x_snap: Vec<[f64; 3]> = if let Some(ref r) = self.robot {
            let mut x_flat = vec![0.0_f64; r.tree.n_bodies * 7];
            r.write_x_graph_f64(&mut x_flat);
            (0..r.tree.n_bodies)
                .map(|b| [x_flat[b * 7], x_flat[b * 7 + 1], x_flat[b * 7 + 2]])
                .collect()
        } else {
            Vec::new()
        };

        // Capture pre-solve normal velocity before warm-start/PGS for MuJoCo solref/solimp
        for c in &mut self.contacts {
            let va = match c.body_a {
                Some(ia) => self.bodies[ia].point_vel(c.point),
                None => [0.0; 3],
            };
            let vb = match (c.body_b, c.robot_body_b) {
                (Some(ib), _) => self.bodies[ib].point_vel(c.point),
                (None, Some(rb)) if rb < robot_v_snap.len() => {
                    let vlin = [robot_v_snap[rb][0], robot_v_snap[rb][1], robot_v_snap[rb][2]];
                    let wang = [robot_v_snap[rb][3], robot_v_snap[rb][4], robot_v_snap[rb][5]];
                    let r_arm = v3_sub(c.point, robot_x_snap[rb]);
                    v3_add(vlin, v3_cross(wang, r_arm))
                }
                _ => [0.0; 3],
            };
            c.vn_pre = v3_dot(v3_sub(va, vb), c.normal);
        }

        // 4. Persistent Contact Warm-Starting
        let ws = self.cfg.warm_start_factor.clamp(0.0, 1.0);
        if ws > 0.0 {
            for c in &mut self.contacts {
                if let Some(prev) = self.warm_cache.get(&c.key) {
                    for k in 0..6 {
                        c.imp[k] = prev[k] * ws;
                    }
                    let (t1, t2) = tangent_basis(c.normal);
                    let f_lin = v3_add(
                        v3_scale(c.normal, c.imp[0]),
                        v3_add(v3_scale(t1, c.imp[1]), v3_scale(t2, c.imp[2])),
                    );
                    let f_ang = v3_add(
                        v3_scale(c.normal, c.imp[3]),
                        v3_add(v3_scale(t1, c.imp[4]), v3_scale(t2, c.imp[5])),
                    );
                    apply_impulse_pair(
                        &mut self.bodies,
                        c.body_a,
                        c.body_b,
                        c.point,
                        f_lin,
                        f_ang,
                    );
                }
            }
        }

        // 5. Coupled Velocity PGS Solver (condim = 3, 4, or 6; optional solref/solimp & elliptic cone)
        let condim = self.cfg.condim;
        let erp = if self.cfg.split_impulse {
            0.0
        } else {
            self.cfg.erp
        };
        let cfm = self.cfg.cfm;
        let solref_active = self.cfg.solref[0] != 0.0 || self.cfg.solref[1] != 0.0;
        let sri = SolRefImp::from_mujoco(self.cfg.solref, self.cfg.solimp);
        let elliptic_cone = self.cfg.elliptic_cone;

        for _ in 0..self.cfg.pgs_iters {
            for c in &mut self.contacts {
                let (t1, t2) = tangent_basis(c.normal);

                // Compute relative velocity at contact point
                let (va, wa) = match c.body_a {
                    Some(ia) => (self.bodies[ia].point_vel(c.point), self.bodies[ia].ang_vel),
                    None => ([0.0; 3], [0.0; 3]),
                };
                let (vb, wb) = match (c.body_b, c.robot_body_b) {
                    (Some(ib), _) => (self.bodies[ib].point_vel(c.point), self.bodies[ib].ang_vel),
                    (None, Some(rb)) if rb < robot_v_snap.len() => {
                        let vlin = [robot_v_snap[rb][0], robot_v_snap[rb][1], robot_v_snap[rb][2]];
                        let wang = [robot_v_snap[rb][3], robot_v_snap[rb][4], robot_v_snap[rb][5]];
                        let r_arm = v3_sub(c.point, robot_x_snap[rb]);
                        (v3_add(vlin, v3_cross(wang, r_arm)), wang)
                    }
                    _ => ([0.0; 3], [0.0; 3]),
                };
                let v_rel = v3_sub(va, vb);
                let w_rel = v3_sub(wa, wb);

                // (a) Normal row (legacy ERP/CFM or MuJoCo solref/solimp)
                let k_n_base = eff_mass_lin(&self.bodies, c.body_a, c.body_b, c.point, c.normal);
                let vn = v3_dot(v_rel, c.normal);
                let bounce = if c.restitution > 0.0 && c.vn_pre < -0.5 {
                    -c.restitution * c.vn_pre
                } else {
                    0.0
                };
                let old_jn = c.imp[0];
                let (rhs_n, k_n) = if solref_active && c.penetration >= 0.0 {
                    let [k_imp, b_imp, d_val, _] = sri.kbip(c.penetration, 2.0 * dt);
                    let r_reg = ((1.0 - d_val) / d_val) * k_n_base.max(1e-9) + cfm;
                    let target_n = if self.cfg.split_impulse {
                        bounce
                    } else {
                        let v_sd = (c.vn_pre + dt * k_imp * c.penetration)
                            / (1.0 + dt * b_imp + dt * dt * k_imp);
                        v_sd.max(bounce)
                    };
                    (target_n - vn - r_reg * old_jn, k_n_base + r_reg)
                } else {
                    let baumgarte = if c.penetration > 0.0 {
                        erp * c.penetration * inv_dt
                    } else {
                        c.penetration * inv_dt // speculative gap velocity barrier
                    };
                    (baumgarte + bounce - vn, k_n_base + cfm)
                };
                let djn = rhs_n / k_n;
                let new_jn = (old_jn + djn).max(0.0);
                let delta_n = new_jn - old_jn;
                c.imp[0] = new_jn;
                if delta_n != 0.0 {
                    apply_impulse_pair(
                        &mut self.bodies,
                        c.body_a,
                        c.body_b,
                        c.point,
                        v3_scale(c.normal, delta_n),
                        [0.0; 3],
                    );
                }

                // Clear stale tangential/spin/rolling impulses if the contact separated
                if new_jn <= 0.0 {
                    if c.imp[1] != 0.0
                        || c.imp[2] != 0.0
                        || c.imp[3] != 0.0
                        || c.imp[4] != 0.0
                        || c.imp[5] != 0.0
                    {
                        let f_t = v3_add(v3_scale(t1, -c.imp[1]), v3_scale(t2, -c.imp[2]));
                        let tau_a = v3_add(
                            v3_scale(c.normal, -c.imp[3]),
                            v3_add(v3_scale(t1, -c.imp[4]), v3_scale(t2, -c.imp[5])),
                        );
                        c.imp[1] = 0.0;
                        c.imp[2] = 0.0;
                        c.imp[3] = 0.0;
                        c.imp[4] = 0.0;
                        c.imp[5] = 0.0;
                        apply_impulse_pair(
                            &mut self.bodies,
                            c.body_a,
                            c.body_b,
                            c.point,
                            f_t,
                            tau_a,
                        );
                    }
                    continue;
                }

                if elliptic_cone && condim >= 4 {
                    let (va2, wa2) = match c.body_a {
                        Some(ia) => (self.bodies[ia].point_vel(c.point), self.bodies[ia].ang_vel),
                        None => ([0.0; 3], [0.0; 3]),
                    };
                    let v_rel2 = v3_sub(va2, vb);
                    let w_rel2 = v3_sub(wa2, wb);
                    let mut nt1 = 0.0;
                    let mut nt2 = 0.0;
                    if c.mu > 1e-15 {
                        let kt1 =
                            eff_mass_lin(&self.bodies, c.body_a, c.body_b, c.point, t1) + cfm;
                        let kt2 =
                            eff_mass_lin(&self.bodies, c.body_a, c.body_b, c.point, t2) + cfm;
                        let kt12 =
                            eff_mass_lin_offdiag(&self.bodies, c.body_a, c.body_b, c.point, t1, t2);
                        let (a1, a2) = solve_2x2_unconstrained(
                            kt1,
                            kt12,
                            kt2,
                            v3_dot(v_rel2, t1),
                            v3_dot(v_rel2, t2),
                            c.imp[1],
                            c.imp[2],
                        );
                        nt1 = a1;
                        nt2 = a2;
                    }
                    let mut njs = 0.0;
                    if c.torsional_mu > 1e-15 {
                        let k_spin = eff_mass_ang(&self.bodies, c.body_a, c.body_b, c.normal) + cfm;
                        njs = c.imp[3] - v3_dot(w_rel2, c.normal) / k_spin;
                    }
                    let mut nr1 = 0.0;
                    let mut nr2 = 0.0;
                    if condim >= 6 && c.rolling_mu > 1e-15 {
                        let kr1 = eff_mass_ang(&self.bodies, c.body_a, c.body_b, t1) + cfm;
                        let kr2 = eff_mass_ang(&self.bodies, c.body_a, c.body_b, t2) + cfm;
                        nr1 = c.imp[4] - v3_dot(w_rel2, t1) / kr1;
                        nr2 = c.imp[5] - v3_dot(w_rel2, t2) / kr2;
                    }
                    let c_mu = if c.mu > 1e-15 { c.mu * new_jn } else { 0.0 };
                    let c_t = if c.torsional_mu > 1e-15 {
                        c.torsional_mu * new_jn
                    } else {
                        0.0
                    };
                    let c_r = if condim >= 6 && c.rolling_mu > 1e-15 {
                        c.rolling_mu * new_jn
                    } else {
                        0.0
                    };
                    let proj = project_ellipsoid_kkt_f64(
                        [nt1, nt2, njs, nr1, nr2],
                        [c_mu, c_mu, c_t, c_r, c_r],
                        0.0,
                    );
                    nt1 = proj[0];
                    nt2 = proj[1];
                    njs = proj[2];
                    nr1 = proj[3];
                    nr2 = proj[4];
                    let dt1 = nt1 - c.imp[1];
                    let dt2 = nt2 - c.imp[2];
                    let djs = njs - c.imp[3];
                    let dr1 = nr1 - c.imp[4];
                    let dr2 = nr2 - c.imp[5];
                    c.imp[1] = nt1;
                    c.imp[2] = nt2;
                    c.imp[3] = njs;
                    c.imp[4] = nr1;
                    c.imp[5] = nr2;
                    let f_t = v3_add(v3_scale(t1, dt1), v3_scale(t2, dt2));
                    let tau_a = v3_add(
                        v3_scale(c.normal, djs),
                        v3_add(v3_scale(t1, dr1), v3_scale(t2, dr2)),
                    );
                    apply_impulse_pair(&mut self.bodies, c.body_a, c.body_b, c.point, f_t, tau_a);
                } else {
                    // (b) 2D Coulomb Friction Cone (t1, t2)
                    if new_jn > 0.0 && c.mu > 0.0 {
                        let (va2, _) = match c.body_a {
                            Some(ia) => (self.bodies[ia].point_vel(c.point), self.bodies[ia].ang_vel),
                            None => ([0.0; 3], [0.0; 3]),
                        };
                        let v_rel2 = v3_sub(va2, vb);
                        let kt1 =
                            eff_mass_lin(&self.bodies, c.body_a, c.body_b, c.point, t1) + cfm;
                        let kt2 =
                            eff_mass_lin(&self.bodies, c.body_a, c.body_b, c.point, t2) + cfm;
                        let cand1 = c.imp[1] - v3_dot(v_rel2, t1) / kt1;
                        let cand2 = c.imp[2] - v3_dot(v_rel2, t2) / kt2;
                        let max_t = c.mu * new_jn;
                        let mag = (cand1 * cand1 + cand2 * cand2).sqrt();
                        let (new_t1, new_t2) = if mag > max_t && mag > 1e-15 {
                            let s = max_t / mag;
                            (cand1 * s, cand2 * s)
                        } else {
                            (cand1, cand2)
                        };
                        let dt1 = new_t1 - c.imp[1];
                        let dt2 = new_t2 - c.imp[2];
                        c.imp[1] = new_t1;
                        c.imp[2] = new_t2;
                        let f_t = v3_add(v3_scale(t1, dt1), v3_scale(t2, dt2));
                        apply_impulse_pair(
                            &mut self.bodies,
                            c.body_a,
                            c.body_b,
                            c.point,
                            f_t,
                            [0.0; 3],
                        );
                    }

                    // (c) Torsional Spin Friction (condim >= 4)
                    if condim >= 4 && new_jn > 0.0 && c.torsional_mu > 0.0 {
                        let k_spin = eff_mass_ang(&self.bodies, c.body_a, c.body_b, c.normal) + cfm;
                        let wn = v3_dot(w_rel, c.normal);
                        let lim = c.torsional_mu * new_jn;
                        let new_js = (c.imp[3] - wn / k_spin).clamp(-lim, lim);
                        let djs = new_js - c.imp[3];
                        c.imp[3] = new_js;
                        if djs != 0.0 {
                            apply_impulse_pair(
                                &mut self.bodies,
                                c.body_a,
                                c.body_b,
                                c.point,
                                [0.0; 3],
                                v3_scale(c.normal, djs),
                            );
                        }
                    }

                    // (d) 2D Rolling Resistance (condim >= 6)
                    if condim >= 6 && new_jn > 0.0 && c.rolling_mu > 0.0 {
                        let wa_cur = c.body_a.map_or([0.0; 3], |ia| self.bodies[ia].ang_vel);
                        let w_rel_cur = v3_sub(wa_cur, wb);
                        let kr1 = eff_mass_ang(&self.bodies, c.body_a, c.body_b, t1) + cfm;
                        let kr2 = eff_mass_ang(&self.bodies, c.body_a, c.body_b, t2) + cfm;
                        let c1 = c.imp[4] - v3_dot(w_rel_cur, t1) / kr1;
                        let c2 = c.imp[5] - v3_dot(w_rel_cur, t2) / kr2;
                        let lim = c.rolling_mu * new_jn;
                        let mag = (c1 * c1 + c2 * c2).sqrt();
                        let (nr1, nr2) = if mag > lim && mag > 1e-15 {
                            let s = lim / mag;
                            (c1 * s, c2 * s)
                        } else {
                            (c1, c2)
                        };
                        let dr1 = nr1 - c.imp[4];
                        let dr2 = nr2 - c.imp[5];
                        c.imp[4] = nr1;
                        c.imp[5] = nr2;
                        let tau_r = v3_add(v3_scale(t1, dr1), v3_scale(t2, dr2));
                        apply_impulse_pair(
                            &mut self.bodies,
                            c.body_a,
                            c.body_b,
                            c.point,
                            [0.0; 3],
                            tau_r,
                        );
                    }
                }
            }
        }

        // 5b. Post-PGS zero-regularization tangential no-slip refinement loop
        if self.cfg.noslip_iters > 0 && !self.contacts.is_empty() {
            let n_c = self.contacts.len();
            for it in 0..self.cfg.noslip_iters {
                let mut max_d = 0.0_f64;
                for c_idx in 0..n_c {
                    let ord = if (it & 1) != 0 {
                        n_c - 1 - c_idx
                    } else {
                        c_idx
                    };
                    let c = &mut self.contacts[ord];
                    let jn = c.imp[0];
                    if jn <= 1e-15 {
                        continue;
                    }
                    let (t1, t2) = tangent_basis(c.normal);
                    let (va, wa) = match c.body_a {
                        Some(ia) => (self.bodies[ia].point_vel(c.point), self.bodies[ia].ang_vel),
                        None => ([0.0; 3], [0.0; 3]),
                    };
                    let (vb, wb) = match (c.body_b, c.robot_body_b) {
                        (Some(ib), _) => {
                            (self.bodies[ib].point_vel(c.point), self.bodies[ib].ang_vel)
                        }
                        (None, Some(rb)) if rb < robot_v_snap.len() => {
                            let vlin =
                                [robot_v_snap[rb][0], robot_v_snap[rb][1], robot_v_snap[rb][2]];
                            let wang =
                                [robot_v_snap[rb][3], robot_v_snap[rb][4], robot_v_snap[rb][5]];
                            let r_arm = v3_sub(c.point, robot_x_snap[rb]);
                            (v3_add(vlin, v3_cross(wang, r_arm)), wang)
                        }
                        _ => ([0.0; 3], [0.0; 3]),
                    };
                    let v_rel = v3_sub(va, vb);
                    let w_rel = v3_sub(wa, wb);

                    let mut nt1 = 0.0;
                    let mut nt2 = 0.0;
                    let mut njs = 0.0;
                    let mut nr1 = 0.0;
                    let mut nr2 = 0.0;

                    if c.mu > 1e-15 {
                        let kt1 = eff_mass_lin(&self.bodies, c.body_a, c.body_b, c.point, t1);
                        let kt2 = eff_mass_lin(&self.bodies, c.body_a, c.body_b, c.point, t2);
                        let kt12 =
                            eff_mass_lin_offdiag(&self.bodies, c.body_a, c.body_b, c.point, t1, t2);
                        let (a1, a2) = solve_2x2_unconstrained(
                            kt1,
                            kt12,
                            kt2,
                            v3_dot(v_rel, t1),
                            v3_dot(v_rel, t2),
                            c.imp[1],
                            c.imp[2],
                        );
                        nt1 = a1;
                        nt2 = a2;
                    }
                    if condim >= 4 && c.torsional_mu > 1e-15 {
                        let k_spin = eff_mass_ang(&self.bodies, c.body_a, c.body_b, c.normal);
                        njs = c.imp[3] - v3_dot(w_rel, c.normal) / k_spin;
                    }
                    if condim >= 6 && c.rolling_mu > 1e-15 {
                        let kr1 = eff_mass_ang(&self.bodies, c.body_a, c.body_b, t1);
                        let kr2 = eff_mass_ang(&self.bodies, c.body_a, c.body_b, t2);
                        nr1 = c.imp[4] - v3_dot(w_rel, t1) / kr1;
                        nr2 = c.imp[5] - v3_dot(w_rel, t2) / kr2;
                    }

                    if elliptic_cone && condim >= 4 {
                        let c_mu = if c.mu > 1e-15 { c.mu * jn } else { 0.0 };
                        let c_t = if c.torsional_mu > 1e-15 {
                            c.torsional_mu * jn
                        } else {
                            0.0
                        };
                        let c_r = if condim >= 6 && c.rolling_mu > 1e-15 {
                            c.rolling_mu * jn
                        } else {
                            0.0
                        };
                        let proj = project_ellipsoid_kkt_f64(
                            [nt1, nt2, njs, nr1, nr2],
                            [c_mu, c_mu, c_t, c_r, c_r],
                            0.0,
                        );
                        nt1 = proj[0];
                        nt2 = proj[1];
                        njs = proj[2];
                        nr1 = proj[3];
                        nr2 = proj[4];
                    } else {
                        let max_t = c.mu * jn;
                        let mag = nt1.hypot(nt2);
                        if mag > max_t && mag > 1e-15 {
                            let s = max_t / mag;
                            nt1 *= s;
                            nt2 *= s;
                        }
                        if condim >= 4 {
                            let lim_s = c.torsional_mu * jn;
                            njs = njs.clamp(-lim_s, lim_s);
                        }
                        if condim >= 6 {
                            let lim_r = c.rolling_mu * jn;
                            let mr = nr1.hypot(nr2);
                            if mr > lim_r && mr > 1e-15 {
                                let s = lim_r / mr;
                                nr1 *= s;
                                nr2 *= s;
                            }
                        }
                    }

                    let dt1 = nt1 - c.imp[1];
                    let dt2 = nt2 - c.imp[2];
                    let djs = njs - c.imp[3];
                    let dr1 = nr1 - c.imp[4];
                    let dr2 = nr2 - c.imp[5];
                    max_d = max_d
                        .max(dt1.abs())
                        .max(dt2.abs())
                        .max(djs.abs())
                        .max(dr1.abs())
                        .max(dr2.abs());
                    if dt1 != 0.0 || dt2 != 0.0 || djs != 0.0 || dr1 != 0.0 || dr2 != 0.0 {
                        c.imp[1] = nt1;
                        c.imp[2] = nt2;
                        c.imp[3] = njs;
                        c.imp[4] = nr1;
                        c.imp[5] = nr2;
                        let f_t = v3_add(v3_scale(t1, dt1), v3_scale(t2, dt2));
                        let tau_a = v3_add(
                            v3_scale(c.normal, djs),
                            v3_add(v3_scale(t1, dr1), v3_scale(t2, dr2)),
                        );
                        apply_impulse_pair(
                            &mut self.bodies,
                            c.body_a,
                            c.body_b,
                            c.point,
                            f_t,
                            tau_a,
                        );
                    }
                }
                if max_d < 1e-6 {
                    break;
                }
            }
        }

        // 6. Split-Impulse Positional Recovery Pass (zero artificial bounce velocity!)
        let mut pseudo_v = vec![[0.0_f64; 3]; nb];
        let mut pseudo_w = vec![[0.0_f64; 3]; nb];
        if self.cfg.split_impulse {
            for _ in 0..(self.cfg.pgs_iters / 2).max(6) {
                for c in &mut self.contacts {
                    if c.penetration <= 0.0 {
                        continue;
                    }
                    let pa_v = c.body_a.map_or([0.0; 3], |ia| {
                        v3_add(
                            pseudo_v[ia],
                            v3_cross(pseudo_w[ia], v3_sub(c.point, self.bodies[ia].pos)),
                        )
                    });
                    let pb_v = c.body_b.map_or([0.0; 3], |ib| {
                        v3_add(
                            pseudo_v[ib],
                            v3_cross(pseudo_w[ib], v3_sub(c.point, self.bodies[ib].pos)),
                        )
                    });
                    let pvn = v3_dot(v3_sub(pa_v, pb_v), c.normal);
                    let k_n = eff_mass_lin(&self.bodies, c.body_a, c.body_b, c.point, c.normal) + cfm;
                    let target = self.cfg.erp * c.penetration * inv_dt;
                    let dp = (target - pvn) / k_n;
                    let new_p = (c.pseudo_jn + dp).max(0.0);
                    let delta_p = new_p - c.pseudo_jn;
                    c.pseudo_jn = new_p;
                    if delta_p != 0.0 {
                        let jv = v3_scale(c.normal, delta_p);
                        if let Some(ia) = c.body_a {
                            if !self.bodies[ia].fixed {
                                pseudo_v[ia] = v3_add(pseudo_v[ia], v3_scale(jv, self.bodies[ia].inv_mass));
                                let r = v3_sub(c.point, self.bodies[ia].pos);
                                pseudo_w[ia] = v3_add(
                                    pseudo_w[ia],
                                    self.bodies[ia].inv_inertia_mul_world(v3_cross(r, jv)),
                                );
                            }
                        }
                        if let Some(ib) = c.body_b {
                            if !self.bodies[ib].fixed {
                                let neg_j = v3_scale(jv, -1.0);
                                pseudo_v[ib] = v3_add(pseudo_v[ib], v3_scale(neg_j, self.bodies[ib].inv_mass));
                                let r = v3_sub(c.point, self.bodies[ib].pos);
                                pseudo_w[ib] = v3_add(
                                    pseudo_w[ib],
                                    self.bodies[ib].inv_inertia_mul_world(v3_cross(r, neg_j)),
                                );
                            }
                        }
                    }
                }
            }
        }

        // 7. Integrate Rigid Body Poses + Record Contact Forces & Warm-Start Cache
        self.warm_cache.clear();
        let mut max_pen = 0.0_f64;
        for c in &self.contacts {
            if c.penetration > max_pen {
                max_pen = c.penetration;
            }
            let (t1, t2) = tangent_basis(c.normal);
            let f_w = v3_scale(
                v3_add(
                    v3_scale(c.normal, c.imp[0]),
                    v3_add(v3_scale(t1, c.imp[1]), v3_scale(t2, c.imp[2])),
                ),
                inv_dt,
            );
            if let Some(ia) = c.body_a {
                self.bodies[ia].contact_force = v3_add(self.bodies[ia].contact_force, f_w);
            }
            if let Some(ib) = c.body_b {
                self.bodies[ib].contact_force = v3_sub(self.bodies[ib].contact_force, f_w);
            }
            if c.imp[0] > 0.0 {
                self.warm_cache.insert(c.key, c.imp);
            }
        }

        let mut ke = 0.0_f64;
        for (i, b) in self.bodies.iter_mut().enumerate() {
            if !b.fixed {
                let v_tot = v3_add(b.lin_vel, pseudo_v[i]);
                let w_tot = v3_add(b.ang_vel, pseudo_w[i]);
                b.pos = v3_add(b.pos, v3_scale(v_tot, dt));
                b.quat = q4_exp_step(b.quat, w_tot, dt);

                ke += 0.5 * b.mass * v3_dot(b.lin_vel, b.lin_vel);
                let wl = q4_rotate_inv(b.quat, b.ang_vel);
                for k in 0..3 {
                    if b.inv_inertia_local[k] > 0.0 {
                        ke += 0.5 * (wl[k] * wl[k]) / b.inv_inertia_local[k];
                    }
                }
            }
        }

        self.step_count += 1;
        Ok(UnifiedStepDiagRs {
            num_contacts: self.contacts.len(),
            max_penetration_m: max_pen,
            robot_diag,
            kinetic_energy_j: ke,
        })
    }
}

#[inline(always)]
fn eff_mass_lin(
    bodies: &[DynamicRigidBodyRs],
    body_a: Option<usize>,
    body_b: Option<usize>,
    pt: [f64; 3],
    dir: [f64; 3],
) -> f64 {
    let mut k = 0.0;
    if let Some(ia) = body_a {
        let ba = &bodies[ia];
        if !ba.fixed {
            let r = v3_sub(pt, ba.pos);
            let rn = v3_cross(r, dir);
            k += ba.inv_mass + v3_dot(rn, ba.inv_inertia_mul_world(rn));
        }
    }
    if let Some(ib) = body_b {
        let bb = &bodies[ib];
        if !bb.fixed {
            let r = v3_sub(pt, bb.pos);
            let rn = v3_cross(r, dir);
            k += bb.inv_mass + v3_dot(rn, bb.inv_inertia_mul_world(rn));
        }
    }
    k.max(1e-12)
}

#[inline(always)]
fn eff_mass_lin_offdiag(
    bodies: &[DynamicRigidBodyRs],
    body_a: Option<usize>,
    body_b: Option<usize>,
    pt: [f64; 3],
    d1: [f64; 3],
    d2: [f64; 3],
) -> f64 {
    let mut k = 0.0;
    if let Some(ia) = body_a {
        let ba = &bodies[ia];
        if !ba.fixed {
            let r = v3_sub(pt, ba.pos);
            let rn1 = v3_cross(r, d1);
            let rn2 = v3_cross(r, d2);
            k += ba.inv_mass * v3_dot(d1, d2) + v3_dot(rn1, ba.inv_inertia_mul_world(rn2));
        }
    }
    if let Some(ib) = body_b {
        let bb = &bodies[ib];
        if !bb.fixed {
            let r = v3_sub(pt, bb.pos);
            let rn1 = v3_cross(r, d1);
            let rn2 = v3_cross(r, d2);
            k += bb.inv_mass * v3_dot(d1, d2) + v3_dot(rn1, bb.inv_inertia_mul_world(rn2));
        }
    }
    k
}

#[inline(always)]
fn solve_2x2_unconstrained(
    w11: f64,
    w12: f64,
    w22: f64,
    v1: f64,
    v2: f64,
    l1_old: f64,
    l2_old: f64,
) -> (f64, f64) {
    let det = w11 * w22 - w12 * w12;
    let tr = w11 + w22;
    let thr = (1e-12 * tr * tr).max(1e-24);
    let (dl1, dl2) = if det > thr {
        ((-w22 * v1 + w12 * v2) / det, (w12 * v1 - w11 * v2) / det)
    } else {
        let half_tr = 0.5 * tr;
        let half_df = 0.5 * (w11 - w22);
        let w_max = (half_tr + half_df.hypot(w12)).max(1e-24);
        (-v1 / w_max, -v2 / w_max)
    };
    (l1_old + dl1, l2_old + dl2)
}

/// Exact Euclidean closest-point projection of `a` onto the N-dimensional axis-aligned
/// ellipsoid `sum_i (t_i / c_i)^2 <= 1` via safeguarded 1D KKT secular Newton-bisection.
/// Inactive axes (`c_i <= eps_cap`) are pinned to `0.0`. Scale-invariant in `c_max` so
/// extreme `mu >> mu_spin/mu_roll` ratios preserve tangential impulses without radial throttling.
#[inline]
fn project_ellipsoid_kkt_f64<const N: usize>(
    a: [f64; N],
    c: [f64; N],
    eps_cap: f64,
) -> [f64; N] {
    let mut out = [0.0_f64; N];
    let mut active = [false; N];
    let mut c_max = 0.0_f64;
    for i in 0..N {
        if c[i].is_finite() && c[i] > eps_cap && a[i].is_finite() {
            active[i] = true;
            if c[i] > c_max {
                c_max = c[i];
            }
        }
    }
    if c_max <= 0.0 {
        return out;
    }

    let inv_cmax = 1.0 / c_max;
    let mut u2_sum = 0.0_f64;
    let mut r2_sum = 0.0_f64;
    let mut c_min = 1.0_f64;
    let mut s_lb_axis = 0.0_f64;
    let mut a_hat = [0.0_f64; N];
    let mut ca = [0.0_f64; N];
    let mut c2 = [0.0_f64; N];
    for i in 0..N {
        if !active[i] {
            continue;
        }
        let ch = c[i] * inv_cmax;
        if ch < 1e-150 {
            active[i] = false;
            continue;
        }
        let ah = a[i] * inv_cmax;
        a_hat[i] = ah;
        let u = ah / ch;
        u2_sum += u * u;
        let cai = ch * ah;
        let c2i = ch * ch;
        ca[i] = cai;
        c2[i] = c2i;
        r2_sum += cai * cai;
        if ch < c_min {
            c_min = ch;
        }
        let lb_i = cai.abs() - c2i;
        if lb_i > s_lb_axis {
            s_lb_axis = lb_i;
        }
    }
    if u2_sum <= 1.0 {
        for i in 0..N {
            if active[i] {
                out[i] = a[i];
            }
        }
        return out;
    }

    let r = r2_sum.sqrt();
    let c_min2 = c_min * c_min;
    let mut lo = (r - 1.0).max(s_lb_axis).max(0.0);
    let mut hi = (r - c_min2).max(lo);
    hi = hi * (1.0 + 1e-12) + 1e-15 * r;

    let eval_g_gp = |sv: f64| -> (f64, f64) {
        let mut g = -1.0_f64;
        let mut gp = 0.0_f64;
        for i in 0..N {
            if active[i] {
                let d = c2[i] + sv;
                let q = ca[i] / d;
                let q2 = q * q;
                g += q2;
                gp -= 2.0 * q2 / d;
            }
        }
        (g, gp)
    };

    let (g0, _) = eval_g_gp(lo);
    let mut s = if g0 > 0.0 {
        lo
    } else if g0 < -1e-13 {
        hi = lo;
        lo = 0.0;
        0.5 * hi
    } else {
        lo
    };

    if g0.abs() > 1e-13 {
        for _ in 0..64 {
            let (g, gp) = eval_g_gp(s);
            if g.abs() <= 1e-13 {
                break;
            }
            if g > 0.0 {
                lo = s;
            } else {
                hi = s;
            }
            let span = hi - lo;
            let scale_s = lo.max(hi).max(c_min2).max(1e-30);
            if span <= 1e-14 * scale_s {
                break;
            }
            let s_next = if gp < 0.0 && gp.is_finite() {
                let cand = s - g / gp;
                if cand.is_finite() && cand > lo && cand < hi {
                    cand
                } else {
                    0.5 * (lo + hi)
                }
            } else {
                0.5 * (lo + hi)
            };
            if (s_next - s).abs() <= 1e-14 * s.max(c_min2).max(1e-30) {
                s = s_next;
                break;
            }
            s = s_next;
        }
    }

    for i in 0..N {
        if active[i] {
            out[i] = c_max * (c2[i] * a_hat[i]) / (c2[i] + s);
        }
    }
    out
}

#[inline(always)]
fn eff_mass_ang(
    bodies: &[DynamicRigidBodyRs],
    body_a: Option<usize>,
    body_b: Option<usize>,
    axis: [f64; 3],
) -> f64 {
    let mut k = 0.0;
    if let Some(ia) = body_a {
        let ba = &bodies[ia];
        if !ba.fixed {
            k += v3_dot(axis, ba.inv_inertia_mul_world(axis));
        }
    }
    if let Some(ib) = body_b {
        let bb = &bodies[ib];
        if !bb.fixed {
            k += v3_dot(axis, bb.inv_inertia_mul_world(axis));
        }
    }
    k.max(1e-12)
}

#[inline(always)]
fn apply_impulse_pair(
    bodies: &mut [DynamicRigidBodyRs],
    body_a: Option<usize>,
    body_b: Option<usize>,
    pt: [f64; 3],
    j_lin: [f64; 3],
    j_ang: [f64; 3],
) {
    if let Some(ia) = body_a {
        let ba = &mut bodies[ia];
        if !ba.fixed {
            ba.lin_vel = v3_add(ba.lin_vel, v3_scale(j_lin, ba.inv_mass));
            let tau = v3_add(v3_cross(v3_sub(pt, ba.pos), j_lin), j_ang);
            ba.ang_vel = v3_add(ba.ang_vel, ba.inv_inertia_mul_world(tau));
        }
    }
    if let Some(ib) = body_b {
        let bb = &mut bodies[ib];
        if !bb.fixed {
            let neg_lin = v3_scale(j_lin, -1.0);
            let neg_ang = v3_scale(j_ang, -1.0);
            bb.lin_vel = v3_add(bb.lin_vel, v3_scale(neg_lin, bb.inv_mass));
            let tau = v3_add(v3_cross(v3_sub(pt, bb.pos), neg_lin), neg_ang);
            bb.ang_vel = v3_add(bb.ang_vel, bb.inv_inertia_mul_world(tau));
        }
    }
}

/// Rayon-batched parallel pool of [`UnifiedCpuWorldRs`] environments.
pub struct UnifiedCpuBatchWorldRs {
    pub worlds: Vec<UnifiedCpuWorldRs>,
}

impl UnifiedCpuBatchWorldRs {
    pub fn from_template(template: &UnifiedCpuWorldRs, batch: usize) -> Self {
        let n = batch.max(1);
        let worlds = (0..n).map(|_| template.clone()).collect();
        Self { worlds }
    }

    pub fn batch_size(&self) -> usize {
        self.worlds.len()
    }

    pub fn reset_envs(&mut self, mask: &[bool]) {
        self.worlds
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, w)| {
                if mask.get(i).copied().unwrap_or(false) {
                    w.reset();
                }
            });
    }

    pub fn step_all(
        &mut self,
        robot_targets: Option<&[f64]>,
        substeps: usize,
    ) -> Result<Vec<UnifiedStepDiagRs>, String> {
        let n_sub = substeps.max(1);
        self.worlds
            .par_iter_mut()
            .map(|w| {
                let mut last = UnifiedStepDiagRs::default();
                for _ in 0..n_sub {
                    last = w.step(robot_targets)?;
                }
                Ok(last)
            })
            .collect()
    }
}

// ============================================================================
// Pure-Rust Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::featherstone::build_go2_tree_rs;

    #[test]
    fn test_unified_world_compound_hollow_cup_cavity_and_pour() {
        let cfg = UnifiedWorldConfigRs {
            dt: 0.002,
            condim: 4,
            pgs_iters: 28,
            split_impulse: true,
            warm_start_factor: 0.8,
            ..Default::default()
        };
        let mut world = UnifiedCpuWorldRs::new(cfg);

        // Open hollow cup: radius=0.065m, height=0.10m, wall=0.012m -> inner floor z=0.012m, rim z=0.10m
        let cup = DynamicRigidBodyRs::new(
            "hollow_cup",
            RigidShapeRs::Compound(CompoundShapeRs::hollow_cup(0.065, 0.10, 0.012, 8)),
            0.35,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            false,
        );
        let ball = DynamicRigidBodyRs::new(
            "ball",
            RigidShapeRs::Sphere { radius: 0.020 },
            0.05,
            [0.005, -0.004, 0.12],
            [0.0, 0.0, 0.0, 1.0],
            false,
        );
        let cup_id = world.add_body(cup);
        let ball_id = world.add_body(ball);

        for _ in 0..400 {
            world.step(None).expect("step");
        }
        let bz = world.bodies[ball_id].pos[2];
        let bxy = (world.bodies[ball_id].pos[0].powi(2) + world.bodies[ball_id].pos[1].powi(2))
            .sqrt();
        // Expected inner cavity rest height: floor (0.012) + radius (0.020) = 0.032 m (well below 0.10 m rim!)
        assert!(
            (bz - 0.032).abs() < 0.008,
            "ball must settle inside hollow cup cavity (~0.032m), got z={bz:.4}m"
        );
        assert!(bxy < 0.045, "ball must stay inside cup walls, got r_xy={bxy:.4}m");
        assert!(world.bodies[cup_id].pos[2].abs() < 0.005);
    }

    #[test]
    fn test_unified_world_condim4_torsional_and_condim6_rolling_damping() {
        // Spin a box on ground under condim=3 vs condim=4 -> condim=4 must damp yaw spin!
        let run_spin = |condim: u8| -> f64 {
            let mut w = UnifiedCpuWorldRs::new(UnifiedWorldConfigRs {
                dt: 0.002,
                condim,
                pgs_iters: 20,
                ..Default::default()
            });
            let mut b = DynamicRigidBodyRs::new(
                "spinner",
                RigidShapeRs::Sphere { radius: 0.05 },
                1.0,
                [0.0, 0.0, 0.05],
                [0.0, 0.0, 0.0, 1.0],
                false,
            )
            .with_friction(0.8, 0.08, 0.04);
            b.ang_vel = [0.0, 0.0, 12.0];
            let id = w.add_body(b);
            for _ in 0..150 {
                w.step(None).unwrap();
            }
            w.bodies[id].ang_vel[2].abs()
        };
        let wz_c3 = run_spin(3);
        let wz_c4 = run_spin(4);
        assert!(
            wz_c4 < wz_c3 * 0.5,
            "condim=4 must damp vertical spin (c3={wz_c3:.3}, c4={wz_c4:.3})"
        );

        // Roll a sphere along +X under condim=3 vs condim=6 -> condim=6 must decelerate faster!
        let run_roll = |condim: u8| -> f64 {
            let mut w = UnifiedCpuWorldRs::new(UnifiedWorldConfigRs {
                dt: 0.002,
                condim,
                pgs_iters: 20,
                ..Default::default()
            });
            let mut b = DynamicRigidBodyRs::new(
                "roller",
                RigidShapeRs::Sphere { radius: 0.05 },
                1.0,
                [0.0, 0.0, 0.05],
                [0.0, 0.0, 0.0, 1.0],
                false,
            )
            .with_friction(0.9, 0.02, 0.05);
            b.lin_vel = [1.0, 0.0, 0.0];
            b.ang_vel = [0.0, 20.0, 0.0];
            let id = w.add_body(b);
            for _ in 0..200 {
                w.step(None).unwrap();
            }
            w.bodies[id].lin_vel[0]
        };
        let vx_c3 = run_roll(3);
        let vx_c6 = run_roll(6);
        assert!(
            vx_c6 < vx_c3 - 0.15,
            "condim=6 rolling resistance must slow rolling sphere (c3={vx_c3:.3}, c6={vx_c6:.3})"
        );
    }

    #[test]
    fn test_unified_world_split_impulse_no_bounce_and_go2_rayon_batch() {
        // 1. Deeply overlapping box with split_impulse=true must settle cleanly with near-zero rebound!
        let mut w_si = UnifiedCpuWorldRs::new(UnifiedWorldConfigRs {
            dt: 0.002,
            condim: 4,
            split_impulse: true,
            erp: 0.35,
            ..Default::default()
        });
        let bid = w_si.add_body(DynamicRigidBodyRs::new(
            "box",
            RigidShapeRs::Box {
                half_extents: [0.05, 0.05, 0.05],
            },
            0.5,
            [0.0, 0.0, 0.035], // 15 mm initial penetration into floor z=0
            [0.0, 0.0, 0.0, 1.0],
            false,
        ));
        let mut max_vz = 0.0_f64;
        for _ in 0..80 {
            w_si.step(None).unwrap();
            max_vz = max_vz.max(w_si.bodies[bid].lin_vel[2]);
        }
        assert!(
            max_vz < 0.05,
            "split_impulse must eliminate Baumgarte bounce (max_vz={max_vz:.4})"
        );
        assert!(
            (w_si.bodies[bid].pos[2] - 0.05).abs() < 0.004,
            "box must recover to z=0.05m, got {:.4}",
            w_si.bodies[bid].pos[2]
        );

        // 2. Coupled Go2 articulated robot + dynamic box + L-bracket compound in Rayon batch!
        let mut tmpl = UnifiedCpuWorldRs::new(UnifiedWorldConfigRs {
            dt: 0.004,
            condim: 4,
            pgs_iters: 14,
            ..Default::default()
        })
        .with_robot(build_go2_tree_rs(25.0, 0.5, 1.0), None)
        .expect("go2 unified world");
        tmpl.add_body(DynamicRigidBodyRs::new(
            "crate",
            RigidShapeRs::Box {
                half_extents: [0.06, 0.06, 0.06],
            },
            0.6,
            [0.50, 0.0, 0.10],
            [0.0, 0.0, 0.0, 1.0],
            false,
        ));
        tmpl.add_body(DynamicRigidBodyRs::new(
            "bracket",
            RigidShapeRs::Compound(CompoundShapeRs::l_bracket(0.10, 0.02, 0.04)),
            0.4,
            [0.80, 0.20, 0.05],
            [0.0, 0.0, 0.0, 1.0],
            false,
        ));
        let mut batch = UnifiedCpuBatchWorldRs::from_template(&tmpl, 8);
        let diags = batch.step_all(None, 25).expect("rayon batch step");
        assert_eq!(diags.len(), 8);
        for (i, w) in batch.worlds.iter().enumerate() {
            assert!(
                w.bodies[0].pos.iter().all(|v| v.is_finite()),
                "env {i} body 0 non-finite"
            );
            assert!(
                w.robot.as_ref().unwrap().q.iter().all(|v| v.is_finite()),
                "env {i} robot non-finite"
            );
        }
        // Selective reset on env 0 only
        let mut mask = vec![false; 8];
        mask[0] = true;
        batch.reset_envs(&mask);
        assert_eq!(batch.worlds[0].step_count, 0);
        assert_eq!(batch.worlds[1].step_count, 25);
    }

    #[test]
    fn test_unified_world_solref_solimp_soft_vs_stiff() {
        let run = |solref: [f64; 2], solimp: [f64; 5]| -> f64 {
            let mut w = UnifiedCpuWorldRs::new(UnifiedWorldConfigRs {
                dt: 0.002,
                pgs_iters: 20,
                split_impulse: false,
                solref,
                solimp,
                ..Default::default()
            });
            w.add_body(DynamicRigidBodyRs::new(
                "ball",
                RigidShapeRs::Sphere { radius: 0.05 },
                1.0,
                [0.0, 0.0, 0.06],
                [0.0, 0.0, 0.0, 1.0],
                false,
            ));
            let mut max_pen = 0.0_f64;
            for _ in 0..150 {
                let d = w.step(None).unwrap();
                max_pen = max_pen.max(d.max_penetration_m);
            }
            max_pen
        };

        let pen_stiff = run([0.005, 1.0], [0.95, 0.99, 0.001, 0.5, 2.0]);
        let pen_soft = run([0.08, 1.0], [0.2, 0.4, 0.01, 0.5, 2.0]);
        assert!(
            pen_soft > pen_stiff * 3.0,
            "soft solref/solimp must sink deeper (soft={pen_soft:.5}, stiff={pen_stiff:.5})"
        );
    }

    #[test]
    fn test_unified_world_noslip_reduces_drift() {
        let slope = 0.25_f64;
        let (sn, cs) = slope.sin_cos();
        let run = |noslip_iters: usize| -> f64 {
            let mut w = UnifiedCpuWorldRs::new(UnifiedWorldConfigRs {
                dt: 0.004,
                gravity: [-9.81 * sn, 0.0, -9.81 * cs],
                pgs_iters: 12,
                cfm: 0.25,
                split_impulse: false,
                warm_start_factor: 0.0,
                ground_mu: 1.0,
                noslip_iters,
                ..Default::default()
            });
            let bid = w.add_body(
                DynamicRigidBodyRs::new(
                    "slider",
                    RigidShapeRs::Box {
                        half_extents: [0.10, 0.10, 0.05],
                    },
                    1.0,
                    [0.0, 0.0, 0.05],
                    [0.0, 0.0, 0.0, 1.0],
                    false,
                )
                .with_friction(1.0, 0.0, 0.0),
            );
            for _ in 0..120 {
                w.step(None).unwrap();
            }
            w.bodies[bid].pos[0].abs()
        };

        let drift_plain = run(0);
        let drift_noslip = run(12);
        assert!(
            drift_noslip < drift_plain * 0.25,
            "noslip must suppress CFM tangential drift (plain={drift_plain:.5}m, noslip={drift_noslip:.5}m)"
        );
    }

    #[test]
    fn test_unified_world_excluded_body_pairs() {
        let run = |excluded: Vec<(usize, usize)>| -> f64 {
            let mut w = UnifiedCpuWorldRs::new(UnifiedWorldConfigRs {
                dt: 0.004,
                pgs_iters: 20,
                split_impulse: true,
                excluded_body_pairs: excluded,
                ..Default::default()
            });
            w.add_body(DynamicRigidBodyRs::new(
                "bottom",
                RigidShapeRs::Box {
                    half_extents: [0.15, 0.15, 0.10],
                },
                1.0,
                [0.0, 0.0, 0.10],
                [0.0, 0.0, 0.0, 1.0],
                true,
            ));
            let top_id = w.add_body(DynamicRigidBodyRs::new(
                "top",
                RigidShapeRs::Box {
                    half_extents: [0.15, 0.15, 0.10],
                },
                1.0,
                [0.0, 0.0, 0.30],
                [0.0, 0.0, 0.0, 1.0],
                false,
            ));
            for _ in 0..100 {
                w.step(None).unwrap();
            }
            w.bodies[top_id].pos[2]
        };

        let z_col = run(Vec::new());
        let z_exc = run(vec![(0, 1)]);
        assert!((z_col - 0.30).abs() < 0.015, "non-excluded box must rest at ~0.30m, got {z_col:.4}");
        assert!(z_exc < 0.15, "excluded pair must let upper box pass through, got {z_exc:.4}");
    }

    #[test]
    fn test_unified_world_elliptic_cone_bound() {
        let mut w = UnifiedCpuWorldRs::new(UnifiedWorldConfigRs {
            dt: 0.002,
            condim: 4,
            pgs_iters: 16,
            warm_start_factor: 0.0,
            elliptic_cone: true,
            ground_mu: 0.6,
            ..Default::default()
        });
        let mut b = DynamicRigidBodyRs::new(
            "spinner",
            RigidShapeRs::Sphere { radius: 0.05 },
            1.0,
            [0.0, 0.0, 0.05],
            [0.0, 0.0, 0.0, 1.0],
            false,
        )
        .with_friction(0.6, 0.15, 0.0);
        b.lin_vel = [5.0, 0.0, 0.0];
        b.ang_vel = [0.0, 0.0, 20.0];
        w.add_body(b);
        w.step(None).unwrap();

        let c = w.contacts[0];
        let lt = c.imp[1].hypot(c.imp[2]);
        let ls = c.imp[3];
        let ratio = ((lt / c.mu).powi(2) + (ls / c.torsional_mu).powi(2)).sqrt() / c.imp[0].max(1e-12);
        assert!(
            ratio <= 1.0 + 1e-10,
            "unified_world elliptic_cone violated joint cone bound: ratio={ratio:.6}"
        );
    }

    #[test]
    fn test_unified_world_golden_section_capsule_box_edge_accuracy() {
        let pa = [0.04, 0.0, 0.025];
        let pb = [0.20, 0.0, -0.015];
        let r_cap = 0.020;
        let mid = v3_scale(v3_add(pa, pb), 0.5);
        let seg = v3_sub(pb, pa);
        let len = v3_norm(seg);
        let d = v3_scale(seg, 1.0 / len);
        let ang = d[2].clamp(-1.0, 1.0).acos();
        let cap_quat = [0.0, (0.5 * ang).sin(), 0.0, (0.5 * ang).cos()];

        let cap = PrimitiveShapeRs::Capsule {
            radius: r_cap,
            half_height: 0.5 * len,
        };
        let box_s = PrimitiveShapeRs::Box {
            half_extents: [0.10, 0.50, 0.05],
        };
        let (_pt, _n, pen) =
            collide_prim_prim(&cap, mid, cap_quat, &box_s, [0.0, 0.0, -0.05], [0.0, 0.0, 0.0, 1.0], 0.002)
                .expect("capsule-box edge contact");

        let t_star = 0.0004_f64 / 0.0272_f64;
        let d_exact = ((0.16 * t_star).powi(2) + (0.010 - 0.04 * t_star).powi(2)).sqrt();
        let pen_exact = r_cap - d_exact;
        let err_m = (pen - pen_exact).abs();
        assert!(
            err_m < 5e-5,
            "unified_world Golden-Section capsule-box error {:.4} mm >= 0.05 mm (got={pen:.6}, exact={pen_exact:.6})",
            err_m * 1e3
        );
    }

    #[test]
    fn test_unified_world_elliptic_cone_extreme_aniso_preserves_tangent() {
        let a = [4.0, -2.0, 10.0, 8.0, 99.0];
        let c = [1.0, 0.5, 1e-3, 1e-4, 0.0];
        let t = project_ellipsoid_kkt_f64(a, c, 0.0);
        assert_eq!(t[4], 0.0);
        let q_ell: f64 = (0..4).map(|i| (t[i] / c[i]).powi(2)).sum();
        assert!((q_ell - 1.0).abs() < 1e-12);
        let s_ref = (a[0] - t[0]) / (t[0] / (c[0] * c[0]));
        for i in 0..4 {
            let s_i = (a[i] - t[i]) / (t[i] / (c[i] * c[i]));
            assert!((s_i - s_ref).abs() <= 1e-10 * (1.0 + s_ref));
        }

        let mut w = UnifiedCpuWorldRs::new(UnifiedWorldConfigRs {
            dt: 0.002,
            condim: 6,
            pgs_iters: 16,
            warm_start_factor: 0.0,
            elliptic_cone: true,
            noslip_iters: 4,
            ground_mu: 1.0,
            ..Default::default()
        });
        let mut b = DynamicRigidBodyRs::new(
            "spinner",
            RigidShapeRs::Sphere { radius: 0.05 },
            1.0,
            [0.0, 0.0, 0.05],
            [0.0, 0.0, 0.0, 1.0],
            false,
        )
        .with_friction(1.0, 1e-3, 1e-4);
        b.lin_vel = [5.0, 0.0, 0.0];
        b.ang_vel = [0.0, 50.0, 100.0];
        w.add_body(b);
        w.step(None).unwrap();

        let con = w.contacts[0];
        let lt = con.imp[1].hypot(con.imp[2]);
        let ratio = ((lt / con.mu).powi(2)
            + (con.imp[3] / con.torsional_mu).powi(2)
            + (con.imp[4].hypot(con.imp[5]) / con.rolling_mu).powi(2))
        .sqrt()
            / con.imp[0].max(1e-12);
        assert!(ratio <= 1.0 + 1e-10, "elliptic cone bound violated: {ratio:.6}");
        assert!(
            lt / (con.mu * con.imp[0]) > 0.99,
            "extreme mu >> mu_spin/mu_roll throttled tangent impulse: ratio={:.6}",
            lt / (con.mu * con.imp[0])
        );
    }

    #[test]
    fn test_unified_world_degenerate_capsule_and_nan_sdf() {
        let pa = [0.1, -0.2, 0.3];
        let (u, pt, phi) = refine_capsule_sdf_golden(pa, pa, |p| p[2]);
        assert_eq!(u, 0.0);
        assert_eq!(pt, pa);
        assert!((phi - 0.3).abs() < 1e-15);

        // NaN SDF sample at midpoint must not poison bracket or produce NaN point
        let pb = [0.5, -0.2, 0.3];
        let (u2, pt2, phi2) = refine_capsule_sdf_golden(pa, pb, |p| {
            if (p[0] - 0.3).abs() < 0.02 {
                f64::NAN
            } else {
                (p[0] - 0.22).powi(2)
            }
        });
        assert!(u2.is_finite() && (0.0..=1.0).contains(&u2));
        assert!(pt2.iter().all(|v| v.is_finite()));
        assert!(phi2.is_finite() && phi2 < 0.01);

        // All-NaN SDF returns finite point on segment without panicking
        let (u3, pt3, phi3) = refine_capsule_sdf_golden(pa, pb, |_| f64::NAN);
        assert!((0.0..=1.0).contains(&u3));
        assert!(pt3.iter().all(|v| v.is_finite()));
        assert_eq!(phi3, f64::INFINITY);
    }

    #[test]
    fn test_unified_world_restitution_uses_vn_pre_and_separation_clears_friction() {
        let mut w = UnifiedCpuWorldRs::new(UnifiedWorldConfigRs {
            dt: 0.002,
            pgs_iters: 16,
            split_impulse: true,
            warm_start_factor: 0.0,
            ..Default::default()
        });
        let mut ball = DynamicRigidBodyRs::new(
            "bouncer",
            RigidShapeRs::Sphere { radius: 0.05 },
            1.0,
            [0.0, 0.0, 0.05],
            [0.0, 0.0, 0.0, 1.0],
            false,
        );
        ball.restitution = 0.8;
        ball.lin_vel = [0.0, 0.0, -2.0];
        let id = w.add_body(ball);
        w.step(None).unwrap();
        let vz_after = w.bodies[id].lin_vel[2];
        assert!(
            vz_after > 1.3,
            "restitution=0.8 must survive PGS iterations via vn_pre (got vz={vz_after:.4})"
        );

        // Warm-started sliding contact that lifts off next step must clear stale friction impulses
        let mut w2 = UnifiedCpuWorldRs::new(UnifiedWorldConfigRs {
            dt: 0.002,
            pgs_iters: 12,
            split_impulse: true,
            warm_start_factor: 0.9,
            ..Default::default()
        });
        let mut slider = DynamicRigidBodyRs::new(
            "slider",
            RigidShapeRs::Sphere { radius: 0.05 },
            1.0,
            [0.0, 0.0, 0.05],
            [0.0, 0.0, 0.0, 1.0],
            false,
        );
        slider.lin_vel = [2.0, 0.0, 0.0];
        let sid = w2.add_body(slider);
        w2.step(None).unwrap();
        assert!(
            w2.contacts[0].imp[0] > 0.0
                && w2.contacts[0].imp[1].hypot(w2.contacts[0].imp[2]) > 0.0
        );
        // Strongly upward velocity inside speculative gap separates contact (new_jn == 0)
        w2.bodies[sid].pos[2] = 0.0505;
        w2.bodies[sid].lin_vel = [2.0, 0.0, 5.0];
        w2.step(None).unwrap();
        assert!(!w2.contacts.is_empty());
        assert_eq!(w2.contacts[0].imp[0], 0.0);
        assert_eq!(w2.contacts[0].imp[1], 0.0);
        assert_eq!(w2.contacts[0].imp[2], 0.0);
        assert_eq!(w2.contacts[0].imp[3], 0.0);
        assert_eq!(w2.contacts[0].imp[4], 0.0);
        assert_eq!(w2.contacts[0].imp[5], 0.0);
    }
}
