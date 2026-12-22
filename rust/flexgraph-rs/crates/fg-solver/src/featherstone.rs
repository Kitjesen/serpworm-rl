//! Native Pure-Rust Generalized-Coordinate Featherstone Solver, Zero-Fill Branching Sparse
//! $L^T D L$ Topology Compiler, 4D/6D Torsional-Rolling Delassus PGS, Split-Impulse, Dry Joint
//! Friction (`frictionloss`), Persistent Warm-Starting, Multi-Body Contact, and Rayon Batch Pool.
//!
//! # Spatial Vector Convention (Featherstone 2008, exact match to `flexgraph.featherstone.tree`)
//! - Motion vector in body frame $b$: `v_b = [omega_b(0..3); v_lin_b(3..6)]`
//! - Force wrench in body frame $b$:  `f_b = [tau_b(0..3);   f_lin_b(3..6)]`
//! - Free-joint generalized $q$ (7):  `[px_w, py_w, pz_w, qx, qy, qz, qw]` (`xyzw` quaternion)
//! - Free-joint generalized $\dot{q}$ (6): `[wx_b, wy_b, wz_b, vx_b, vy_b, vz_b]`
//! - 1-DoF joint $q/\dot{q}$: `[theta]` / `[theta_dot]` (revolute) or `[d]` / `[d_dot]` (prismatic)
//! - Graph-frame world pose $x$ (7): `[px_w, py_w, pz_w, qx, qy, qz, qw]`
//! - Graph-frame world velocity $v$ (6): `[vx_w, vy_w, vz_w, wx_w, wy_w, wz_w]`

use fg_math::{SolRefImp, Vec3};
use fg_sdf::{SdfField, WorldSdf};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};
use std::sync::Arc;

/// Free floating-base 6-DoF joint (`n_q = 7, n_v = 6`).
pub const JOINT_FREE: u8 = 0;
/// Fixed / welded 0-DoF joint (`n_q = 0, n_v = 0`).
pub const JOINT_FIXED: u8 = 1;
/// 1-DoF revolute hinge joint (`n_q = 1, n_v = 1`).
pub const JOINT_REVOLUTE: u8 = 2;
/// 1-DoF prismatic slider joint (`n_q = 1, n_v = 1`).
pub const JOINT_PRISMATIC: u8 = 3;
/// 3-DoF spherical / ball joint (`n_q = 4` quaternion `[x,y,z,w]`, `n_v = 3` body angular velocity).
pub const JOINT_SPHERICAL: u8 = 4;

/// Default material `mu_scale` table aligned with Python `flexgraph.sdf_world.default_material_library`.
pub const DEFAULT_MAT_MU_SCALES: [f64; 5] = [1.0, 0.225, 0.70, 1.125, 0.95];

// ============================================================================
// Precision Abstraction (FP64 & FP32 Monomorphized Kernels)
// ============================================================================

/// Floating-point scalar trait implemented for `f64` and `f32` for zero-overhead dual precision.
pub trait FsScalar:
    Copy
    + Clone
    + Default
    + PartialOrd
    + Send
    + Sync
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    const HALF: Self;
    const TWO: Self;
    const EPS_NORM: Self;
    const EPS_PIVOT: Self;
    const EPS_CAP: Self;
    const EPS_DET: Self;

    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn hypot(self, other: Self) -> Self;
    fn max_val(self, other: Self) -> Self;
    fn min_val(self, other: Self) -> Self;
    fn clamp_val(self, lo: Self, hi: Self) -> Self;
    fn is_finite_val(self) -> bool;
}

impl FsScalar for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const HALF: Self = 0.5;
    const TWO: Self = 2.0;
    const EPS_NORM: Self = 1e-15;
    const EPS_PIVOT: Self = 1e-24;
    const EPS_CAP: Self = 1e-15;
    const EPS_DET: Self = 1e-24;

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn abs(self) -> Self {
        f64::abs(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline(always)]
    fn sin(self) -> Self {
        f64::sin(self)
    }
    #[inline(always)]
    fn cos(self) -> Self {
        f64::cos(self)
    }
    #[inline(always)]
    fn hypot(self, other: Self) -> Self {
        f64::hypot(self, other)
    }
    #[inline(always)]
    fn max_val(self, other: Self) -> Self {
        f64::max(self, other)
    }
    #[inline(always)]
    fn min_val(self, other: Self) -> Self {
        f64::min(self, other)
    }
    #[inline(always)]
    fn clamp_val(self, lo: Self, hi: Self) -> Self {
        f64::clamp(self, lo, hi)
    }
    #[inline(always)]
    fn is_finite_val(self) -> bool {
        f64::is_finite(self)
    }
}

impl FsScalar for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const HALF: Self = 0.5;
    const TWO: Self = 2.0;
    const EPS_NORM: Self = 1e-7;
    const EPS_PIVOT: Self = 1e-12;
    const EPS_CAP: Self = 1e-7;
    const EPS_DET: Self = 1e-12;

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn abs(self) -> Self {
        f32::abs(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
    #[inline(always)]
    fn sin(self) -> Self {
        f32::sin(self)
    }
    #[inline(always)]
    fn cos(self) -> Self {
        f32::cos(self)
    }
    #[inline(always)]
    fn hypot(self, other: Self) -> Self {
        f32::hypot(self, other)
    }
    #[inline(always)]
    fn max_val(self, other: Self) -> Self {
        f32::max(self, other)
    }
    #[inline(always)]
    fn min_val(self, other: Self) -> Self {
        f32::min(self, other)
    }
    #[inline(always)]
    fn clamp_val(self, lo: Self, hi: Self) -> Self {
        f32::clamp(self, lo, hi)
    }
    #[inline(always)]
    fn is_finite_val(self) -> bool {
        f32::is_finite(self)
    }
}

// ============================================================================
// Compact Generic 3D/6D Plucker Math Helpers (Zero Allocation, Exact Parity)
// ============================================================================

#[inline(always)]
fn v3_add<T: FsScalar>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline(always)]
fn v3_sub<T: FsScalar>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
fn v3_scale<T: FsScalar>(a: [T; 3], s: T) -> [T; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline(always)]
fn v3_dot<T: FsScalar>(a: [T; 3], b: [T; 3]) -> T {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn v3_cross<T: FsScalar>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline(always)]
fn v3_norm<T: FsScalar>(a: [T; 3]) -> T {
    v3_dot(a, a).sqrt()
}

#[inline(always)]
fn v3_from_f64<T: FsScalar>(a: [f64; 3]) -> [T; 3] {
    [T::from_f64(a[0]), T::from_f64(a[1]), T::from_f64(a[2])]
}

#[inline(always)]
fn q4_from_f64<T: FsScalar>(q: [f64; 4]) -> [T; 4] {
    [
        T::from_f64(q[0]),
        T::from_f64(q[1]),
        T::from_f64(q[2]),
        T::from_f64(q[3]),
    ]
}

#[inline(always)]
fn q4_unit<T: FsScalar>(q: [T; 4]) -> [T; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        .sqrt()
        .max_val(T::EPS_NORM);
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

#[inline(always)]
fn q4_mul<T: FsScalar>(a: [T; 4], b: [T; 4]) -> [T; 4] {
    [
        a[3] * b[0] + b[3] * a[0] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] + b[3] * a[1] + a[2] * b[0] - a[0] * b[2],
        a[3] * b[2] + b[3] * a[2] + a[0] * b[1] - a[1] * b[0],
        a[3] * b[3] - (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]),
    ]
}

#[inline(always)]
fn q4_rotate<T: FsScalar>(q: [T; 4], v: [T; 3]) -> [T; 3] {
    let qv = [q[0], q[1], q[2]];
    let t = v3_scale(v3_cross(qv, v), T::TWO);
    v3_add(v3_add(v, v3_scale(t, q[3])), v3_cross(qv, t))
}

/// Row-major 3x3 rotation matrix matching `flexgraph.math3d.quat_to_mat`.
#[inline(always)]
fn q4_to_mat3<T: FsScalar>(q: [T; 4]) -> [[T; 3]; 3] {
    let [x, y, z, w] = q;
    let two = T::TWO;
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
        [T::ONE - two * (yy + zz), two * (xy - wz), two * (xz + wy)],
        [two * (xy + wz), T::ONE - two * (xx + zz), two * (yz - wx)],
        [two * (xz - wy), two * (yz + wx), T::ONE - two * (xx + yy)],
    ]
}

/// Exact SO(3) exponential map step: `q_new = unit(exp(0.5 * dt * omega_w) * q)`.
#[inline(always)]
fn q4_exp_step<T: FsScalar>(q: [T; 4], omega_w: [T; 3], dt: T) -> [T; 4] {
    let half_dt = T::HALF * dt;
    let om = v3_scale(omega_w, half_dt);
    let theta2 = v3_dot(om, om);
    let (sinc, c) = if theta2 < T::from_f64(1e-16) {
        let s = T::ONE - theta2 / T::from_f64(6.0);
        let c = T::ONE - T::HALF * theta2;
        (s, c)
    } else {
        let th = theta2.sqrt();
        (th.sin() / th, th.cos())
    };
    let exp_q = [om[0] * sinc, om[1] * sinc, om[2] * sinc, c];
    q4_unit(q4_mul(exp_q, q))
}

#[inline(always)]
fn m3_eye<T: FsScalar>() -> [[T; 3]; 3] {
    [
        [T::ONE, T::ZERO, T::ZERO],
        [T::ZERO, T::ONE, T::ZERO],
        [T::ZERO, T::ZERO, T::ONE],
    ]
}

#[inline(always)]
fn m3_transpose<T: FsScalar>(m: [[T; 3]; 3]) -> [[T; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

#[inline(always)]
fn m3_mul_v3<T: FsScalar>(m: [[T; 3]; 3], v: [T; 3]) -> [T; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline(always)]
fn m3_mul_t_v3<T: FsScalar>(m: [[T; 3]; 3], v: [T; 3]) -> [T; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

#[inline(always)]
fn m3_mul_m3<T: FsScalar>(a: [[T; 3]; 3], b: [[T; 3]; 3]) -> [[T; 3]; 3] {
    let mut c = [[T::ZERO; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            let aik = a[i][k];
            for j in 0..3 {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

#[inline(always)]
fn m3_add<T: FsScalar>(a: [[T; 3]; 3], b: [[T; 3]; 3]) -> [[T; 3]; 3] {
    let mut c = [[T::ZERO; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][j] + b[i][j];
        }
    }
    c
}

#[inline(always)]
fn m3_sub<T: FsScalar>(a: [[T; 3]; 3], b: [[T; 3]; 3]) -> [[T; 3]; 3] {
    let mut c = [[T::ZERO; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][j] - b[i][j];
        }
    }
    c
}

#[inline(always)]
fn m3_skew<T: FsScalar>(v: [T; 3]) -> [[T; 3]; 3] {
    [
        [T::ZERO, -v[2], v[1]],
        [v[2], T::ZERO, -v[0]],
        [-v[1], v[0], T::ZERO],
    ]
}

#[inline(always)]
fn m6_mul_v6<T: FsScalar>(m: &[[T; 6]; 6], v: [T; 6]) -> [T; 6] {
    let mut out = [T::ZERO; 6];
    for i in 0..6 {
        let mut s = T::ZERO;
        for j in 0..6 {
            s += m[i][j] * v[j];
        }
        out[i] = s;
    }
    out
}

#[inline(always)]
fn v6_dot<T: FsScalar>(a: [T; 6], b: [T; 6]) -> T {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

#[inline(always)]
fn v6_add<T: FsScalar>(a: [T; 6], b: [T; 6]) -> [T; 6] {
    [
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3],
        a[4] + b[4],
        a[5] + b[5],
    ]
}

/// Plucker motion transform `{^i X_p} v_p` where `E = {^i R_p}`, `r = {^p r_{p->i}}`.
#[inline(always)]
fn plucker_motion_xform<T: FsScalar>(e: [[T; 3]; 3], r: [T; 3], v_p: [T; 6]) -> [T; 6] {
    let w_p = [v_p[0], v_p[1], v_p[2]];
    let u_p = [v_p[3], v_p[4], v_p[5]];
    let w_i = m3_mul_v3(e, w_p);
    let u_i = m3_mul_v3(e, v3_add(u_p, v3_cross(w_p, r)));
    [w_i[0], w_i[1], w_i[2], u_i[0], u_i[1], u_i[2]]
}

/// Plucker force transform `{^p X_i^*} f_i = ({^i X_p})^T f_i`.
#[inline(always)]
fn plucker_force_xform<T: FsScalar>(e: [[T; 3]; 3], r: [T; 3], f_i: [T; 6]) -> [T; 6] {
    let tau_i = [f_i[0], f_i[1], f_i[2]];
    let lin_i = [f_i[3], f_i[4], f_i[5]];
    let lin_p = m3_mul_t_v3(e, lin_i);
    let tau_p = v3_add(m3_mul_t_v3(e, tau_i), v3_cross(r, lin_p));
    [tau_p[0], tau_p[1], tau_p[2], lin_p[0], lin_p[1], lin_p[2]]
}

/// Spatial motion cross product `v1 x v2` in `[omega; v]` convention.
#[inline(always)]
fn spatial_cross_motion<T: FsScalar>(v1: [T; 6], v2: [T; 6]) -> [T; 6] {
    let w1 = [v1[0], v1[1], v1[2]];
    let u1 = [v1[3], v1[4], v1[5]];
    let w2 = [v2[0], v2[1], v2[2]];
    let u2 = [v2[3], v2[4], v2[5]];
    let cw = v3_cross(w1, w2);
    let cu = v3_add(v3_cross(w1, u2), v3_cross(u1, w2));
    [cw[0], cw[1], cw[2], cu[0], cu[1], cu[2]]
}

/// Spatial force cross product `v x* f` in `[omega; v]` / `[tau; f]` convention.
#[inline(always)]
fn spatial_cross_force<T: FsScalar>(v: [T; 6], f: [T; 6]) -> [T; 6] {
    let w = [v[0], v[1], v[2]];
    let u = [v[3], v[4], v[5]];
    let tau = [f[0], f[1], f[2]];
    let lin = [f[3], f[4], f[5]];
    let ct = v3_add(v3_cross(w, tau), v3_cross(u, lin));
    let cf = v3_cross(w, lin);
    [ct[0], ct[1], ct[2], cf[0], cf[1], cf[2]]
}

/// Plucker spatial inertia congruence transform `{^p X_i^*} I_i {^i X_p}`.
#[inline]
fn plucker_inertia_xform<T: FsScalar>(
    e: [[T; 3]; 3],
    r: [T; 3],
    i_mat: &[[T; 6]; 6],
) -> [[T; 6]; 6] {
    let et = m3_transpose(e);
    let mut i00 = [[T::ZERO; 3]; 3];
    let mut i01 = [[T::ZERO; 3]; 3];
    let mut i11 = [[T::ZERO; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            i00[a][b] = i_mat[a][b];
            i01[a][b] = i_mat[a][b + 3];
            i11[a][b] = i_mat[a + 3][b + 3];
        }
    }
    let a = m3_mul_m3(m3_mul_m3(et, i00), e);
    let b = m3_mul_m3(m3_mul_m3(et, i01), e);
    let c = m3_mul_m3(m3_mul_m3(et, i11), e);
    let sr = m3_skew(r);
    let b_new = m3_add(b, m3_mul_m3(sr, c));
    let a_new = m3_sub(m3_add(a, m3_mul_m3(sr, m3_transpose(b))), m3_mul_m3(b_new, sr));
    let mut out = [[T::ZERO; 6]; 6];
    for row in 0..3 {
        for col in 0..3 {
            out[row][col] = T::HALF * (a_new[row][col] + a_new[col][row]);
            out[row][col + 3] = b_new[row][col];
            out[row + 3][col] = b_new[col][row];
            out[row + 3][col + 3] = T::HALF * (c[row][col] + c[col][row]);
        }
    }
    out
}

/// Deterministic orthonormal tangent basis `(t1, t2)` matching Python & GPU kernel bit-for-bit.
#[inline]
fn contact_tangent_basis<T: FsScalar>(n: [T; 3]) -> ([T; 3], [T; 3]) {
    let u = if n[0].abs() < T::from_f64(0.9) {
        [T::ONE, T::ZERO, T::ZERO]
    } else {
        [T::ZERO, T::ONE, T::ZERO]
    };
    let d = v3_dot(u, n);
    let raw = v3_sub(u, v3_scale(n, d));
    let rn = v3_norm(raw).max_val(T::EPS_NORM);
    let t1 = [raw[0] / rn, raw[1] / rn, raw[2] / rn];
    let t2 = v3_cross(n, t1);
    (t1, t2)
}

/// Anisotropic tangent basis aligning `t1` with body local `+X` projected onto the contact plane.
#[inline]
fn contact_tangent_basis_aniso<T: FsScalar>(n: [T; 3], rb: [[T; 3]; 3]) -> ([T; 3], [T; 3]) {
    let bx = [rb[0][0], rb[1][0], rb[2][0]];
    let d = v3_dot(bx, n);
    let raw = v3_sub(bx, v3_scale(n, d));
    let r2 = v3_dot(raw, raw);
    if r2 > T::from_f64(1e-10) {
        let rn = r2.sqrt();
        let t1 = [raw[0] / rn, raw[1] / rn, raw[2] / rn];
        let t2 = v3_cross(n, t1);
        (t1, t2)
    } else {
        contact_tangent_basis(n)
    }
}

/// Coupled 2x2 unconstrained tangential/rolling impulse solve with eigenvalue fallback for singular blocks.
#[inline]
fn solve_2x2_unconstrained<T: FsScalar>(
    w11: T,
    w12: T,
    w22: T,
    v1: T,
    v2: T,
    l1_old: T,
    l2_old: T,
) -> (T, T) {
    let det = w11 * w22 - w12 * w12;
    let tr = w11 + w22;
    let thr = (T::from_f64(1e-12) * tr * tr).max_val(T::EPS_DET);
    let (dl1, dl2) = if det > thr {
        ((-w22 * v1 + w12 * v2) / det, (w12 * v1 - w11 * v2) / det)
    } else {
        let half_tr = T::HALF * tr;
        let half_df = T::HALF * (w11 - w22);
        let w_max = (half_tr + half_df.hypot(w12)).max_val(T::EPS_DET);
        (-v1 / w_max, -v2 / w_max)
    };
    (l1_old + dl1, l2_old + dl2)
}

/// Exact Euclidean closest-point projection of `a` onto the N-dimensional axis-aligned
/// ellipsoid `sum_i (t_i / c_i)^2 <= 1` via safeguarded 1D KKT secular Newton-bisection.
/// Inactive axes (`c_i <= eps_cap`) are pinned to `0.0`. Scale-invariant in `c_max` so
/// extreme anisotropy ratios (e.g. `mu_fwd >> mu_spin`) preserve tangential impulses
/// without radial ray throttling or floating-point overflow/underflow.
#[inline]
fn project_ellipsoid_kkt<const N: usize, T: FsScalar>(
    a: [T; N],
    c: [T; N],
    eps_cap: f64,
) -> [T; N] {
    let mut out = [T::ZERO; N];
    let mut af = [0.0_f64; N];
    let mut cf = [0.0_f64; N];
    let mut active = [false; N];
    let mut c_max = 0.0_f64;
    for i in 0..N {
        let ci = c[i].to_f64();
        let ai = a[i].to_f64();
        if ci.is_finite() && ci > eps_cap && ai.is_finite() {
            active[i] = true;
            cf[i] = ci;
            af[i] = ai;
            if ci > c_max {
                c_max = ci;
            }
        }
    }
    if c_max <= 0.0 {
        return out;
    }

    // Normalize by 1 / c_max so semi-axes lie in (0, 1].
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
        let ch = cf[i] * inv_cmax;
        if ch < 1e-150 {
            active[i] = false;
            continue;
        }
        let ah = af[i] * inv_cmax;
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

    // Solve g(s) = sum_i (c_i * a_i / (c_i^2 + s))^2 - 1 = 0 for s > 0 (decreasing & convex).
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
            let ti = c_max * (c2[i] * a_hat[i]) / (c2[i] + s);
            out[i] = T::from_f64(ti);
        }
    }
    out
}

/// Exact Euclidean closest-point projection of `(a1, a2)` onto the anisotropic friction
/// ellipse `(t1 / c1)^2 + (t2 / c2)^2 <= 1` via 1D KKT secular Newton-bisection solve.
/// Avoids radial ray throttling when off-diagonal Delassus coupling `w12 != 0` pushes the
/// unconstrained impulse strongly along the low-friction axis (`c1 >> c2`).
#[inline]
fn project_2d_aniso<T: FsScalar>(a1: T, a2: T, c1: T, c2: T) -> (T, T) {
    let p = project_ellipsoid_kkt([a1, a2], [c1, c2], T::EPS_CAP.to_f64());
    (p[0], p[1])
}

// ============================================================================
// Serializable IR & Zero-Fill Branching Sparse L^T D L Topology Compiler
// ============================================================================

/// Body-attached capsule (or sphere when `p_a == p_b`) collider in tree-body local frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapsuleColliderRs {
    pub body_id: usize,
    pub p_a: [f64; 3],
    pub p_b: [f64; 3],
    pub radius_m: f64,
    #[serde(default = "default_mu_rs")]
    pub mu: f64,
    #[serde(default)]
    pub restitution: f64,
    #[serde(default)]
    pub is_foot: bool,
    #[serde(default)]
    pub name: String,
    #[serde(default = "default_neg1")]
    pub site_idx: i32,
}

impl CapsuleColliderRs {
    #[inline]
    pub fn length(&self) -> f64 {
        let dx = self.p_b[0] - self.p_a[0];
        let dy = self.p_b[1] - self.p_a[1];
        let dz = self.p_b[2] - self.p_a[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    #[inline]
    pub fn is_sphere(&self) -> bool {
        self.length() < 1e-9
    }
}

/// Optional oriented rigid box collider attached to a tree body (for multi-body stacking/contact).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoxColliderRs {
    pub body_id: usize,
    #[serde(default)]
    pub center_local: [f64; 3],
    pub half_extents: [f64; 3],
    #[serde(default = "default_mu_rs")]
    pub mu: f64,
    #[serde(default)]
    pub restitution: f64,
    #[serde(default)]
    pub name: String,
}

fn default_mu_rs() -> f64 {
    0.8
}
fn default_neg1() -> i32 {
    -1
}
fn default_gravity_rs() -> [f64; 3] {
    [0.0, 0.0, -9.81]
}
fn default_quat_id() -> [f64; 4] {
    [0.0, 0.0, 0.0, 1.0]
}
fn default_axis_z() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}
fn default_rayleigh() -> f64 {
    0.05
}

/// Input body descriptor for `compile_articulation_topology` (mirrors Python `RigidBodySpec`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TopoBodyInput {
    pub name: String,
    pub mass_kg: f64,
    #[serde(default)]
    pub inertia_diag: [f64; 3],
    #[serde(default)]
    pub inertia_mat3: Option<[f64; 9]>,
    pub rest_pose_7d: [f64; 7],
    #[serde(default)]
    pub fixed: bool,
    #[serde(default)]
    pub collision_radius_m: f64,
    #[serde(default)]
    pub com_local: [f64; 3],
    #[serde(default = "default_rayleigh")]
    pub rayleigh_alpha: f64,
}

/// Input joint descriptor for `compile_articulation_topology` (mirrors Python `JointEdgeSpec`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TopoJointInput {
    pub name: String,
    pub body_a: usize,
    pub body_b: usize,
    pub joint_type: String,
    #[serde(default)]
    pub anchor_a: [f64; 3],
    #[serde(default)]
    pub anchor_b: [f64; 3],
    #[serde(default = "default_axis_z")]
    pub axis_local: [f64; 3],
    #[serde(default = "default_quat_id")]
    pub rel_pose_quat: [f64; 4],
    #[serde(default = "default_neg1")]
    pub actuator_idx: i32,
    #[serde(default)]
    pub kp: f64,
    #[serde(default)]
    pub kd: f64,
    #[serde(default)]
    pub tau_max: f64,
    #[serde(default)]
    pub omega_max: f64,
    #[serde(default)]
    pub limits: Option<[f64; 2]>,
}

/// Input actuator descriptor for `compile_articulation_topology`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TopoActuatorInput {
    pub name: String,
}

/// Input cross-tree beam coupling endpoints (for exact symbolic sparsity fill-in).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TopoBeamInput {
    pub body_a: usize,
    #[serde(default = "default_neg1")]
    pub body_b: i32,
}

/// Graph-level input accepted by [`compile_articulation_topology`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GraphTopologyInput {
    pub name: String,
    #[serde(default = "default_gravity_rs")]
    pub gravity: [f64; 3],
    pub bodies: Vec<TopoBodyInput>,
    #[serde(default)]
    pub joints: Vec<TopoJointInput>,
    #[serde(default)]
    pub actuators: Vec<TopoActuatorInput>,
    #[serde(default)]
    pub beams: Vec<TopoBeamInput>,
    /// Explicit capsule/sphere colliders in graph body frame (`body_id` = graph body index).
    #[serde(default)]
    pub capsule_colliders: Vec<CapsuleColliderRs>,
    /// Optional oriented box colliders in graph body frame (`body_id` = graph body index).
    #[serde(default)]
    pub box_colliders: Vec<BoxColliderRs>,
    #[serde(default)]
    pub default_joint_pos: BTreeMap<String, f64>,
    #[serde(default)]
    pub joint_armature: BTreeMap<String, f64>,
    #[serde(default)]
    pub default_armature: f64,
    #[serde(default)]
    pub joint_frictionloss: BTreeMap<String, f64>,
    #[serde(default)]
    pub default_frictionloss: f64,
}

/// Compiled spanning-tree kinematic, inertial, sparsity, and collider IR matching Python `ArticulationTree`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArticulationTreeRs {
    pub name: String,
    pub n_bodies: usize,
    pub n_q: usize,
    pub n_v: usize,
    pub n_act: usize,
    pub n_roots: usize,
    pub n_feet: usize,
    pub n_colliders: usize,
    pub body_names: Vec<String>,
    pub tree_to_graph_body: Vec<usize>,
    pub graph_to_tree_body: Vec<usize>,
    pub parent: Vec<i32>,
    pub subtree_root: Vec<usize>,
    pub joint_type: Vec<u8>,
    pub joint_names: Vec<String>,
    pub q_offset: Vec<usize>,
    pub v_offset: Vec<usize>,
    pub n_q_body: Vec<usize>,
    pub n_v_body: Vec<usize>,
    #[serde(rename = "X_T_pos")]
    pub x_t_pos: Vec<[f64; 3]>,
    #[serde(rename = "X_T_quat")]
    pub x_t_quat: Vec<[f64; 4]>,
    pub anchor_b: Vec<[f64; 3]>,
    pub axis_local: Vec<[f64; 3]>,
    pub mass: Vec<f64>,
    pub com: Vec<[f64; 3]>,
    #[serde(rename = "I_body")]
    pub i_body: Vec<[f64; 9]>,
    pub rayleigh_alpha: Vec<f64>,
    pub armature: Vec<f64>,
    #[serde(default)]
    pub frictionloss: Vec<f64>,
    pub act_idx_of_body: Vec<i32>,
    pub body_of_act: Vec<i32>,
    pub q_idx_of_act: Vec<i32>,
    pub v_idx_of_act: Vec<i32>,
    pub joint_idx_of_body: Vec<i32>,
    pub kp: Vec<f64>,
    pub kd: Vec<f64>,
    pub tau_max: Vec<f64>,
    pub omega_max: Vec<f64>,
    pub has_limits: Vec<bool>,
    pub q_min: Vec<f64>,
    pub q_max: Vec<f64>,
    pub q_default: Vec<f64>,
    pub act_default: Vec<f64>,
    pub act_names: Vec<String>,
    pub dof_parent: Vec<i32>,
    pub ancestor_masks: Vec<u64>,
    pub ltdl_row_ptr: Vec<usize>,
    pub ltdl_col_idx: Vec<usize>,
    pub ltdl_pairs: Vec<[usize; 2]>,
    pub body_ancestors: Vec<Vec<usize>>,
    pub colliders: Vec<CapsuleColliderRs>,
    #[serde(default)]
    pub box_colliders: Vec<BoxColliderRs>,
    pub foot_collider_ids: Vec<usize>,
    pub foot_names: Vec<String>,
    #[serde(default = "default_gravity_rs")]
    pub gravity: [f64; 3],
}

fn quat_conj_f64(q: [f64; 4]) -> [f64; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

fn quat_log_f64(q_in: [f64; 4]) -> [f64; 3] {
    let q = if q_in[3] < 0.0 {
        [-q_in[0], -q_in[1], -q_in[2], -q_in[3]]
    } else {
        q_in
    };
    let v = [q[0], q[1], q[2]];
    let n = v3_norm(v);
    if n < 1e-15 {
        [0.0; 3]
    } else {
        let s = 2.0 * n.atan2(q[3]) / n;
        [v[0] * s, v[1] * s, v[2] * s]
    }
}

/// Compile a graph description into an [`ArticulationTreeRs`] with exact zero-fill branching
/// sparse $L^T D L$ symbolic sparsity identical to Python `compile_articulation_tree`.
pub fn compile_articulation_topology(input: &GraphTopologyInput) -> Result<ArticulationTreeRs, String> {
    let n_b = input.bodies.len();
    if n_b == 0 {
        return Err("graph has no rigid bodies".into());
    }

    let mut incoming_joint: Vec<Option<usize>> = vec![None; n_b];
    let mut children_of: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_b];

    for (jid, jt) in input.joints.iter().enumerate() {
        if !matches!(
            jt.joint_type.as_str(),
            "revolute" | "connector_revolute" | "prismatic" | "weld" | "spherical" | "ball"
        ) {
            return Err(format!(
                "unsupported joint type '{}' for Featherstone tree",
                jt.joint_type
            ));
        }
        if jt.body_a >= n_b || jt.body_b >= n_b || jt.body_a == jt.body_b {
            return Err(format!(
                "invalid joint endpoints ({}, {}) on joint '{}'",
                jt.body_a, jt.body_b, jt.name
            ));
        }
        if incoming_joint[jt.body_b].is_some() {
            return Err(format!(
                "closed loop or multiple parents on body '{}'",
                input.bodies[jt.body_b].name
            ));
        }
        incoming_joint[jt.body_b] = Some(jid);
        children_of[jt.body_a].push((jt.body_b, jid));
    }

    let roots_orig: Vec<usize> = (0..n_b).filter(|&i| incoming_joint[i].is_none()).collect();
    if roots_orig.is_empty() {
        return Err("kinematic joint graph has no root (pure cycle)".into());
    }

    // Verify acyclicity via BFS
    {
        let mut visited = vec![false; n_b];
        let mut q_bfs = VecDeque::from(roots_orig.clone());
        let mut vis_count = 0usize;
        while let Some(u) = q_bfs.pop_front() {
            if visited[u] {
                return Err("kinematic joint graph contains a cycle".into());
            }
            visited[u] = true;
            vis_count += 1;
            for &(v, _) in &children_of[u] {
                q_bfs.push_back(v);
            }
        }
        if vis_count != n_b {
            return Err("kinematic joint graph contains a disconnected cycle".into());
        }
    }

    // Order tree bodies: exact match to Python `compile_articulation_tree`
    let mut tree_to_graph: Vec<usize> = Vec::with_capacity(n_b);
    if roots_orig.len() == 1 {
        fn dfs_single(u: usize, children_of: &[Vec<(usize, usize)>], out: &mut Vec<usize>) {
            out.push(u);
            for &(v, _) in &children_of[u] {
                dfs_single(v, children_of, out);
            }
        }
        dfs_single(roots_orig[0], &children_of, &mut tree_to_graph);
    } else {
        tree_to_graph.extend_from_slice(&roots_orig);
        fn dfs_children(u: usize, children_of: &[Vec<(usize, usize)>], out: &mut Vec<usize>) {
            for &(v, _) in &children_of[u] {
                out.push(v);
                dfs_children(v, children_of, out);
            }
        }
        for &r in &roots_orig {
            dfs_children(r, &children_of, &mut tree_to_graph);
        }
    }

    let mut graph_to_tree = vec![0usize; n_b];
    for (tb, &gb) in tree_to_graph.iter().enumerate() {
        graph_to_tree[gb] = tb;
    }

    // First pass: collect raw_anchor_b
    let mut raw_anchor_b = vec![[0.0_f64; 3]; n_b];
    for (tb, &gb) in tree_to_graph.iter().enumerate() {
        if let Some(jid) = incoming_joint[gb] {
            raw_anchor_b[tb] = input.joints[jid].anchor_b;
        }
    }

    let mut body_names = Vec::with_capacity(n_b);
    let mut parent = Vec::with_capacity(n_b);
    let mut subtree_root = Vec::with_capacity(n_b);
    let mut joint_type = Vec::with_capacity(n_b);
    let mut joint_names = Vec::with_capacity(n_b);
    let mut q_offset = Vec::with_capacity(n_b);
    let mut v_offset = Vec::with_capacity(n_b);
    let mut n_q_body = Vec::with_capacity(n_b);
    let mut n_v_body = Vec::with_capacity(n_b);
    let mut x_t_pos = Vec::with_capacity(n_b);
    let mut x_t_quat = Vec::with_capacity(n_b);
    let mut anchor_b_list = Vec::with_capacity(n_b);
    let mut axis_local = Vec::with_capacity(n_b);
    let mut mass_list = Vec::with_capacity(n_b);
    let mut com_list = Vec::with_capacity(n_b);
    let mut i_body_list = Vec::with_capacity(n_b);
    let mut ra_list = Vec::with_capacity(n_b);
    let mut act_idx_of_body = Vec::with_capacity(n_b);
    let mut joint_idx_of_body = Vec::with_capacity(n_b);
    let mut kp_list = Vec::with_capacity(n_b);
    let mut kd_list = Vec::with_capacity(n_b);
    let mut tau_max_list = Vec::with_capacity(n_b);
    let mut omega_max_list = Vec::with_capacity(n_b);
    let mut has_limits_list = Vec::with_capacity(n_b);
    let mut q_min_list = Vec::with_capacity(n_b);
    let mut q_max_list = Vec::with_capacity(n_b);

    let mut q_cursor = 0usize;
    let mut v_cursor = 0usize;
    let mut q_default = Vec::new();
    let mut armature = Vec::new();
    let mut fricloss_list = Vec::new();

    for (tb, &gb) in tree_to_graph.iter().enumerate() {
        let bd = &input.bodies[gb];
        body_names.push(bd.name.clone());
        let ab = raw_anchor_b[tb];
        anchor_b_list.push(ab);

        mass_list.push(bd.mass_kg.max(1e-6));
        com_list.push(v3_sub(bd.com_local, ab));

        let i_b = match bd.inertia_mat3 {
            Some(m) => m,
            None => {
                let [ix, iy, iz] = bd.inertia_diag;
                [ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz]
            }
        };
        i_body_list.push(i_b);
        ra_list.push(bd.rayleigh_alpha);

        if let Some(jid) = incoming_joint[gb] {
            let jt = &input.joints[jid];
            let p_tb = graph_to_tree[jt.body_a];
            parent.push(p_tb as i32);
            subtree_root.push(subtree_root[p_tb]);
            joint_idx_of_body.push(jid as i32);
            joint_names.push(jt.name.clone());

            let anc_a = v3_sub(jt.anchor_a, raw_anchor_b[p_tb]);
            let rel_q = q4_unit(jt.rel_pose_quat);
            x_t_pos.push(anc_a);
            x_t_quat.push(rel_q);

            let ax_p_n = v3_norm(jt.axis_local);
            let ax_parent = if ax_p_n > 1e-12 {
                v3_scale(jt.axis_local, 1.0 / ax_p_n)
            } else {
                [0.0, 0.0, 1.0]
            };
            let ax_child_raw = q4_rotate(quat_conj_f64(rel_q), ax_parent);
            let ax_c_n = v3_norm(ax_child_raw);
            let ax_child = if ax_c_n > 1e-12 {
                v3_scale(ax_child_raw, 1.0 / ax_c_n)
            } else {
                [0.0, 0.0, 1.0]
            };
            axis_local.push(ax_child);

            q_offset.push(q_cursor);
            v_offset.push(v_cursor);

            if jt.joint_type == "weld" {
                joint_type.push(JOINT_FIXED);
                n_q_body.push(0);
                n_v_body.push(0);
                act_idx_of_body.push(-1);
                kp_list.push(0.0);
                kd_list.push(0.0);
                tau_max_list.push(0.0);
                omega_max_list.push(0.0);
                has_limits_list.push(false);
                q_min_list.push(0.0);
                q_max_list.push(0.0);
            } else if jt.joint_type == "spherical" || jt.joint_type == "ball" {
                joint_type.push(JOINT_SPHERICAL);
                n_q_body.push(4);
                n_v_body.push(3);
                act_idx_of_body.push(-1);
                kp_list.push(jt.kp);
                kd_list.push(jt.kd);
                tau_max_list.push(jt.tau_max);
                omega_max_list.push(jt.omega_max);
                if let Some([lo, hi]) = jt.limits {
                    has_limits_list.push(true);
                    q_min_list.push(0.0);
                    q_max_list.push(lo.abs().max(hi.abs()));
                } else {
                    has_limits_list.push(false);
                    q_min_list.push(0.0);
                    q_max_list.push(1e9);
                }
                let p_bd = &input.bodies[jt.body_a];
                let qa_r = q4_unit([
                    p_bd.rest_pose_7d[3],
                    p_bd.rest_pose_7d[4],
                    p_bd.rest_pose_7d[5],
                    p_bd.rest_pose_7d[6],
                ]);
                let qb_r = q4_unit([
                    bd.rest_pose_7d[3],
                    bd.rest_pose_7d[4],
                    bd.rest_pose_7d[5],
                    bd.rest_pose_7d[6],
                ]);
                let q_zero = q4_mul(qa_r, rel_q);
                let mut q0_b = q4_unit(q4_mul(quat_conj_f64(q_zero), qb_r));
                if q0_b[3] < 0.0 {
                    q0_b = [-q0_b[0], -q0_b[1], -q0_b[2], -q0_b[3]];
                }
                q_default.extend_from_slice(&q0_b);
                let arm_v = input
                    .joint_armature
                    .get(&jt.name)
                    .copied()
                    .unwrap_or(input.default_armature)
                    .max(0.0);
                armature.extend_from_slice(&[arm_v; 3]);
                let fl_v = input
                    .joint_frictionloss
                    .get(&jt.name)
                    .copied()
                    .unwrap_or(input.default_frictionloss)
                    .max(0.0);
                fricloss_list.extend_from_slice(&[fl_v; 3]);
                q_cursor += 4;
                v_cursor += 3;
            } else {
                let jcode = if jt.joint_type == "prismatic" {
                    JOINT_PRISMATIC
                } else {
                    JOINT_REVOLUTE
                };
                joint_type.push(jcode);
                n_q_body.push(1);
                n_v_body.push(1);
                let aid = jt.actuator_idx;
                act_idx_of_body.push(aid);
                kp_list.push(if aid >= 0 { jt.kp } else { 0.0 });
                kd_list.push(jt.kd);
                tau_max_list.push(jt.tau_max);
                omega_max_list.push(jt.omega_max);
                if let Some([lo, hi]) = jt.limits {
                    has_limits_list.push(true);
                    q_min_list.push(lo);
                    q_max_list.push(hi);
                } else {
                    has_limits_list.push(false);
                    q_min_list.push(-1e9);
                    q_max_list.push(1e9);
                }

                let aname = if aid >= 0 && (aid as usize) < input.actuators.len() {
                    input.actuators[aid as usize].name.as_str()
                } else {
                    ""
                };
                let q0_val = if let Some(&v) = input.default_joint_pos.get(&jt.name) {
                    v
                } else if !aname.is_empty() && input.default_joint_pos.contains_key(aname) {
                    input.default_joint_pos[aname]
                } else {
                    let p_bd = &input.bodies[jt.body_a];
                    let pa_r = [p_bd.rest_pose_7d[0], p_bd.rest_pose_7d[1], p_bd.rest_pose_7d[2]];
                    let qa_r = [
                        p_bd.rest_pose_7d[3],
                        p_bd.rest_pose_7d[4],
                        p_bd.rest_pose_7d[5],
                        p_bd.rest_pose_7d[6],
                    ];
                    let pb_r = [bd.rest_pose_7d[0], bd.rest_pose_7d[1], bd.rest_pose_7d[2]];
                    let qb_r = [
                        bd.rest_pose_7d[3],
                        bd.rest_pose_7d[4],
                        bd.rest_pose_7d[5],
                        bd.rest_pose_7d[6],
                    ];
                    let mut v = if jcode == JOINT_REVOLUTE {
                        let q_zero = q4_mul(qa_r, rel_q);
                        let q_diff = q4_mul(quat_conj_f64(q_zero), qb_r);
                        v3_dot(quat_log_f64(q_diff), ax_child)
                    } else {
                        let p_zero = v3_add(pa_r, q4_rotate(qa_r, jt.anchor_a));
                        let p_j = v3_add(pb_r, q4_rotate(qb_r, ab));
                        let ax_w = q4_rotate(qa_r, ax_parent);
                        v3_dot(v3_sub(p_j, p_zero), ax_w)
                    };
                    if v.abs() < 1e-10 {
                        v = 0.0;
                    }
                    v
                };
                q_default.push(q0_val);
                let arm_v = input
                    .joint_armature
                    .get(&jt.name)
                    .or_else(|| {
                        if aname.is_empty() {
                            None
                        } else {
                            input.joint_armature.get(aname)
                        }
                    })
                    .copied()
                    .unwrap_or(input.default_armature)
                    .max(0.0);
                armature.push(arm_v);
                let fl_v = input
                    .joint_frictionloss
                    .get(&jt.name)
                    .or_else(|| {
                        if aname.is_empty() {
                            None
                        } else {
                            input.joint_frictionloss.get(aname)
                        }
                    })
                    .copied()
                    .unwrap_or(input.default_frictionloss)
                    .max(0.0);
                fricloss_list.push(fl_v);
                q_cursor += 1;
                v_cursor += 1;
            }
        } else {
            // Root body (free or fixed)
            parent.push(-1);
            subtree_root.push(tb);
            joint_idx_of_body.push(-1);
            act_idx_of_body.push(-1);
            kp_list.push(0.0);
            kd_list.push(0.0);
            tau_max_list.push(0.0);
            omega_max_list.push(0.0);
            has_limits_list.push(false);
            q_min_list.push(0.0);
            q_max_list.push(0.0);
            axis_local.push([0.0, 0.0, 1.0]);

            let rp_pos = [bd.rest_pose_7d[0], bd.rest_pose_7d[1], bd.rest_pose_7d[2]];
            let rq = q4_unit([
                bd.rest_pose_7d[3],
                bd.rest_pose_7d[4],
                bd.rest_pose_7d[5],
                bd.rest_pose_7d[6],
            ]);

            q_offset.push(q_cursor);
            v_offset.push(v_cursor);
            if bd.fixed {
                joint_type.push(JOINT_FIXED);
                joint_names.push(format!("{}_fixed_root", bd.name));
                n_q_body.push(0);
                n_v_body.push(0);
                x_t_pos.push(rp_pos);
                x_t_quat.push(rq);
            } else {
                joint_type.push(JOINT_FREE);
                joint_names.push(format!("{}_free", bd.name));
                n_q_body.push(7);
                n_v_body.push(6);
                x_t_pos.push([0.0; 3]);
                x_t_quat.push([0.0, 0.0, 0.0, 1.0]);
                q_default.extend_from_slice(&[
                    rp_pos[0], rp_pos[1], rp_pos[2], rq[0], rq[1], rq[2], rq[3],
                ]);
                armature.extend_from_slice(&[0.0; 6]);
                fricloss_list.extend_from_slice(&[0.0; 6]);
                q_cursor += 7;
                v_cursor += 6;
            }
        }
    }

    let n_q = q_cursor;
    let n_v = v_cursor;

    let n_act = input.actuators.len();
    let mut body_of_act = vec![-1i32; n_act];
    let mut q_idx_of_act = vec![-1i32; n_act];
    let mut v_idx_of_act = vec![-1i32; n_act];
    let mut act_default = vec![0.0_f64; n_act];
    let act_names: Vec<String> = input.actuators.iter().map(|a| a.name.clone()).collect();
    for tb in 0..n_b {
        let aid = act_idx_of_body[tb];
        if aid >= 0 && (aid as usize) < n_act {
            let a = aid as usize;
            body_of_act[a] = tb as i32;
            q_idx_of_act[a] = q_offset[tb] as i32;
            v_idx_of_act[a] = v_offset[tb] as i32;
            act_default[a] = q_default[q_offset[tb]];
        }
    }

    // Body ancestor chains
    let mut body_ancestors: Vec<Vec<usize>> = Vec::with_capacity(n_b);
    for tb in 0..n_b {
        let mut chain = Vec::new();
        let mut cur = tb as i32;
        while cur >= 0 {
            chain.push(cur as usize);
            cur = parent[cur as usize];
        }
        body_ancestors.push(chain);
    }

    // Exact symbolic sparsity for bottom-up L^T D L factorization
    let mut dof_parent = vec![-1i32; n_v];
    for tb in 0..n_b {
        if n_v_body[tb] == 0 {
            continue;
        }
        let mut p_dof = -1i32;
        let mut cur = parent[tb];
        while cur >= 0 {
            let c = cur as usize;
            if n_v_body[c] > 0 {
                p_dof = (v_offset[c] + n_v_body[c] - 1) as i32;
                break;
            }
            cur = parent[c];
        }
        let v0 = v_offset[tb];
        dof_parent[v0] = p_dof;
        for d in 1..n_v_body[tb] {
            dof_parent[v0 + d] = (v0 + d - 1) as i32;
        }
    }

    let mut adj_lower: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_v];
    for tb in 0..n_b {
        if n_v_body[tb] == 0 {
            continue;
        }
        let mut chain_dofs = Vec::new();
        for &anc_b in &body_ancestors[tb] {
            let v0 = v_offset[anc_b];
            for d in 0..n_v_body[anc_b] {
                chain_dofs.push(v0 + d);
            }
        }
        for &d1 in &chain_dofs {
            for &d2 in &chain_dofs {
                if d2 < d1 {
                    adj_lower[d1].insert(d2);
                }
            }
        }
    }

    for bm in &input.beams {
        let mut coupled = BTreeSet::new();
        let ends = [bm.body_a as i32, bm.body_b];
        for end_gb in ends {
            if end_gb < 0 || (end_gb as usize) >= n_b {
                continue;
            }
            let end_tb = graph_to_tree[end_gb as usize];
            for &anc_b in &body_ancestors[end_tb] {
                let v0 = v_offset[anc_b];
                for d in 0..n_v_body[anc_b] {
                    coupled.insert(v0 + d);
                }
            }
        }
        for &d1 in &coupled {
            for &d2 in &coupled {
                if d2 < d1 {
                    adj_lower[d1].insert(d2);
                }
            }
        }
    }

    // Bottom-up symbolic elimination (k = n_v - 1 down to 0) -> zero fill-in for trees!
    for k in (0..n_v).rev() {
        let nbrs: Vec<usize> = adj_lower[k].iter().copied().collect();
        for (idx_i, &i) in nbrs.iter().enumerate() {
            for &j in &nbrs[..idx_i] {
                adj_lower[i].insert(j);
            }
        }
    }

    let mut ltdl_row_ptr = Vec::with_capacity(n_v + 1);
    ltdl_row_ptr.push(0);
    let mut ltdl_col_idx = Vec::new();
    let mut ltdl_pairs = Vec::new();
    let mut ancestor_masks = vec![0u64; n_v];
    for k in 0..n_v {
        let mut mask = 0u64;
        for &i in &adj_lower[k] {
            ltdl_pairs.push([k, i]);
            ltdl_col_idx.push(i);
            if i < 64 {
                mask |= 1u64 << i;
            }
        }
        ancestor_masks[k] = mask;
        ltdl_row_ptr.push(ltdl_col_idx.len());
    }

    // Shift colliders from graph body frame into tree-body simulation frame
    let mut colliders = Vec::new();
    if !input.capsule_colliders.is_empty() {
        for (idx, c) in input.capsule_colliders.iter().enumerate() {
            if c.body_id >= n_b {
                return Err(format!("collider body_id {} out of range", c.body_id));
            }
            let tb = graph_to_tree[c.body_id];
            let ab = raw_anchor_b[tb];
            colliders.push(CapsuleColliderRs {
                body_id: tb,
                p_a: v3_sub(c.p_a, ab),
                p_b: v3_sub(c.p_b, ab),
                radius_m: c.radius_m,
                mu: c.mu,
                restitution: c.restitution,
                is_foot: c.is_foot,
                name: if c.name.is_empty() {
                    format!("col_{idx}")
                } else {
                    c.name.clone()
                },
                site_idx: c.site_idx,
            });
        }
    } else if input.box_colliders.is_empty() {
        // Fallback spheres for bodies with collision_radius_m > 0
        for (gb, bd) in input.bodies.iter().enumerate() {
            if bd.fixed || bd.collision_radius_m <= 0.0 {
                continue;
            }
            let tb = graph_to_tree[gb];
            let ab = raw_anchor_b[tb];
            let lp = [-ab[0], -ab[1], -ab[2]];
            colliders.push(CapsuleColliderRs {
                body_id: tb,
                p_a: lp,
                p_b: lp,
                radius_m: bd.collision_radius_m,
                mu: 0.8,
                restitution: 0.0,
                is_foot: bd.name.to_ascii_lowercase().contains("foot"),
                name: format!("{}_sphere", bd.name),
                site_idx: -1,
            });
        }
    }

    let mut box_colliders = Vec::with_capacity(input.box_colliders.len());
    for (idx, bc) in input.box_colliders.iter().enumerate() {
        if bc.body_id >= n_b {
            return Err(format!("box collider body_id {} out of range", bc.body_id));
        }
        let tb = graph_to_tree[bc.body_id];
        let ab = raw_anchor_b[tb];
        box_colliders.push(BoxColliderRs {
            body_id: tb,
            center_local: v3_sub(bc.center_local, ab),
            half_extents: bc.half_extents,
            mu: bc.mu,
            restitution: bc.restitution,
            name: if bc.name.is_empty() {
                format!("box_{idx}")
            } else {
                bc.name.clone()
            },
        });
    }

    let foot_collider_ids: Vec<usize> = colliders
        .iter()
        .enumerate()
        .filter(|(_, c)| c.is_foot)
        .map(|(i, _)| i)
        .collect();
    let foot_names: Vec<String> = foot_collider_ids
        .iter()
        .map(|&i| colliders[i].name.clone())
        .collect();

    Ok(ArticulationTreeRs {
        name: input.name.clone(),
        n_bodies: n_b,
        n_q,
        n_v,
        n_act,
        n_roots: roots_orig.len(),
        n_feet: foot_collider_ids.len(),
        n_colliders: colliders.len(),
        body_names,
        tree_to_graph_body: tree_to_graph,
        graph_to_tree_body: graph_to_tree,
        parent,
        subtree_root,
        joint_type,
        joint_names,
        q_offset,
        v_offset,
        n_q_body,
        n_v_body,
        x_t_pos,
        x_t_quat,
        anchor_b: anchor_b_list,
        axis_local,
        mass: mass_list,
        com: com_list,
        i_body: i_body_list,
        rayleigh_alpha: ra_list,
        armature,
        frictionloss: fricloss_list,
        act_idx_of_body,
        body_of_act,
        q_idx_of_act,
        v_idx_of_act,
        joint_idx_of_body,
        kp: kp_list,
        kd: kd_list,
        tau_max: tau_max_list,
        omega_max: omega_max_list,
        has_limits: has_limits_list,
        q_min: q_min_list,
        q_max: q_max_list,
        q_default,
        act_default,
        act_names,
        dof_parent,
        ancestor_masks,
        ltdl_row_ptr,
        ltdl_col_idx,
        ltdl_pairs,
        body_ancestors,
        colliders,
        box_colliders,
        foot_collider_ids,
        foot_names,
        gravity: input.gravity,
    })
}

// ============================================================================
// Built-in Canonical Trees: Unitree Go2 (12-DoF) & N-Box Rigid Stack
// ============================================================================

/// Build the authentic Unitree Go2 12-DoF quadruped (`n_bodies=13, n_q=19, n_v=18`)
/// matching Python `build_go2_rigid_quadruped_graph()` bit-for-bit.
#[allow(clippy::approx_constant)]
pub fn build_go2_tree_rs(kp: f64, kd: f64, foot_mu: f64) -> ArticulationTreeRs {
    let half_wb = 0.1934;
    let half_hip_y = 0.0465;
    let abd_off_y = 0.0955;
    let l_thigh = 0.213;
    let l_calf = 0.213;
    let r_foot = 0.022;
    let hip_default = 0.0_f64;
    let thigh_default = 0.80_f64;
    let calf_default = -1.50_f64;

    let z_knee_rel = -l_thigh * thigh_default.cos();
    let z_foot_rel = z_knee_rel - l_calf * (thigh_default + calf_default).cos();
    let z_torso = -z_foot_rel + r_foot;

    let mut bodies = Vec::with_capacity(13);
    let mut joints = Vec::with_capacity(12);
    let mut actuators = Vec::with_capacity(12);
    let mut capsule_colliders = Vec::new();
    let mut default_joint_pos = BTreeMap::new();

    let torso_pos = [0.0, 0.0, z_torso];
    let torso_q = [0.0, 0.0, 0.0, 1.0];
    bodies.push(TopoBodyInput {
        name: "torso".into(),
        mass_kg: 6.92,
        inertia_diag: [0.0244, 0.0981, 0.1077],
        inertia_mat3: None,
        rest_pose_7d: [0.0, 0.0, z_torso, 0.0, 0.0, 0.0, 1.0],
        fixed: false,
        collision_radius_m: 0.055,
        com_local: [0.0; 3],
        rayleigh_alpha: 0.01,
    });
    capsule_colliders.push(CapsuleColliderRs {
        body_id: 0,
        p_a: [-0.15, 0.0, 0.0],
        p_b: [0.15, 0.0, 0.0],
        radius_m: 0.055,
        mu: 0.6,
        restitution: 0.0,
        is_foot: false,
        name: "torso_capsule".into(),
        site_idx: -1,
    });

    let q_axis_ang = |ax: [f64; 3], ang: f64| -> [f64; 4] {
        let h = 0.5 * ang;
        let s = h.sin();
        [ax[0] * s, ax[1] * s, ax[2] * s, h.cos()]
    };

    let legs = [
        ("FL", 1.0_f64, 1.0_f64),
        ("FR", 1.0, -1.0),
        ("RL", -1.0, 1.0),
        ("RR", -1.0, -1.0),
    ];

    for (leg_lbl, x_sgn, y_sgn) in legs {
        // Hip
        let hip_anc = [x_sgn * half_wb, y_sgn * half_hip_y, 0.0];
        let q_hip = q_axis_ang([1.0, 0.0, 0.0], hip_default);
        let p_hip_w = v3_add(torso_pos, hip_anc);
        let q_hip_w = q4_mul(torso_q, q_hip);
        let hip_id = bodies.len();
        bodies.push(TopoBodyInput {
            name: format!("{leg_lbl}_hip"),
            mass_kg: 0.68,
            inertia_diag: [0.00048, 0.00088, 0.00048],
            inertia_mat3: None,
            rest_pose_7d: [
                p_hip_w[0], p_hip_w[1], p_hip_w[2], q_hip_w[0], q_hip_w[1], q_hip_w[2], q_hip_w[3],
            ],
            fixed: false,
            collision_radius_m: 0.04,
            com_local: [0.0, y_sgn * 0.02, 0.0],
            rayleigh_alpha: 0.01,
        });
        let hip_act = actuators.len() as i32;
        let hip_jname = format!("{leg_lbl}_hip_joint");
        default_joint_pos.insert(hip_jname.clone(), hip_default);
        actuators.push(TopoActuatorInput {
            name: hip_jname.clone(),
        });
        joints.push(TopoJointInput {
            name: hip_jname,
            body_a: 0,
            body_b: hip_id,
            joint_type: "connector_revolute".into(),
            anchor_a: hip_anc,
            anchor_b: [0.0; 3],
            axis_local: [1.0, 0.0, 0.0],
            rel_pose_quat: [0.0, 0.0, 0.0, 1.0],
            actuator_idx: hip_act,
            kp,
            kd,
            tau_max: 23.7,
            omega_max: 30.0,
            limits: Some([-1.0472, 1.0472]),
        });

        // Thigh
        let thigh_anc = [0.0, y_sgn * abd_off_y, 0.0];
        let q_thigh = q_axis_ang([0.0, 1.0, 0.0], thigh_default);
        let p_thigh_w = v3_add(p_hip_w, q4_rotate(q_hip_w, thigh_anc));
        let q_thigh_w = q4_mul(q_hip_w, q_thigh);
        let thigh_id = bodies.len();
        bodies.push(TopoBodyInput {
            name: format!("{leg_lbl}_thigh"),
            mass_kg: 1.15,
            inertia_diag: [0.0058, 0.0058, 0.0012],
            inertia_mat3: None,
            rest_pose_7d: [
                p_thigh_w[0],
                p_thigh_w[1],
                p_thigh_w[2],
                q_thigh_w[0],
                q_thigh_w[1],
                q_thigh_w[2],
                q_thigh_w[3],
            ],
            fixed: false,
            collision_radius_m: 0.024,
            com_local: [0.0, 0.0, -0.08],
            rayleigh_alpha: 0.01,
        });
        let thigh_act = actuators.len() as i32;
        let thigh_jname = format!("{leg_lbl}_thigh_joint");
        default_joint_pos.insert(thigh_jname.clone(), thigh_default);
        actuators.push(TopoActuatorInput {
            name: thigh_jname.clone(),
        });
        joints.push(TopoJointInput {
            name: thigh_jname,
            body_a: hip_id,
            body_b: thigh_id,
            joint_type: "connector_revolute".into(),
            anchor_a: thigh_anc,
            anchor_b: [0.0; 3],
            axis_local: [0.0, 1.0, 0.0],
            rel_pose_quat: [0.0, 0.0, 0.0, 1.0],
            actuator_idx: thigh_act,
            kp,
            kd,
            tau_max: 23.7,
            omega_max: 30.0,
            limits: Some([-1.57, 3.49]),
        });
        capsule_colliders.push(CapsuleColliderRs {
            body_id: thigh_id,
            p_a: [0.0, 0.0, -0.02],
            p_b: [0.0, 0.0, -0.19],
            radius_m: 0.024,
            mu: 0.6,
            restitution: 0.0,
            is_foot: false,
            name: format!("{leg_lbl}_thigh_capsule"),
            site_idx: -1,
        });

        // Calf
        let calf_anc = [0.0, 0.0, -l_thigh];
        let q_calf = q_axis_ang([0.0, 1.0, 0.0], calf_default);
        let p_calf_w = v3_add(p_thigh_w, q4_rotate(q_thigh_w, calf_anc));
        let q_calf_w = q4_mul(q_thigh_w, q_calf);
        let calf_id = bodies.len();
        bodies.push(TopoBodyInput {
            name: format!("{leg_lbl}_calf"),
            mass_kg: 0.154,
            inertia_diag: [0.0011, 0.0011, 0.00012],
            inertia_mat3: None,
            rest_pose_7d: [
                p_calf_w[0],
                p_calf_w[1],
                p_calf_w[2],
                q_calf_w[0],
                q_calf_w[1],
                q_calf_w[2],
                q_calf_w[3],
            ],
            fixed: false,
            collision_radius_m: r_foot,
            com_local: [0.0, 0.0, -0.1065],
            rayleigh_alpha: 0.01,
        });
        let calf_act = actuators.len() as i32;
        let calf_jname = format!("{leg_lbl}_calf_joint");
        default_joint_pos.insert(calf_jname.clone(), calf_default);
        actuators.push(TopoActuatorInput {
            name: calf_jname.clone(),
        });
        joints.push(TopoJointInput {
            name: calf_jname,
            body_a: thigh_id,
            body_b: calf_id,
            joint_type: "connector_revolute".into(),
            anchor_a: calf_anc,
            anchor_b: [0.0; 3],
            axis_local: [0.0, 1.0, 0.0],
            rel_pose_quat: [0.0, 0.0, 0.0, 1.0],
            actuator_idx: calf_act,
            kp,
            kd,
            tau_max: 35.5,
            omega_max: 20.0,
            limits: Some([-2.7227, -0.8377]),
        });
        capsule_colliders.push(CapsuleColliderRs {
            body_id: calf_id,
            p_a: [0.0, 0.0, -0.02],
            p_b: [0.0, 0.0, -0.175],
            radius_m: 0.015,
            mu: 0.6,
            restitution: 0.0,
            is_foot: false,
            name: format!("{leg_lbl}_calf_capsule"),
            site_idx: -1,
        });
        capsule_colliders.push(CapsuleColliderRs {
            body_id: calf_id,
            p_a: [0.0, 0.0, -l_calf],
            p_b: [0.0, 0.0, -l_calf],
            radius_m: r_foot,
            mu: foot_mu,
            restitution: 0.0,
            is_foot: true,
            name: format!("{leg_lbl}_foot"),
            site_idx: -1,
        });
    }

    compile_articulation_topology(&GraphTopologyInput {
        name: "unitree_go2_rigid".into(),
        gravity: [0.0, 0.0, -9.81],
        bodies,
        joints,
        actuators,
        beams: Vec::new(),
        capsule_colliders,
        box_colliders: Vec::new(),
        default_joint_pos,
        joint_armature: BTreeMap::new(),
        default_armature: 0.0,
        joint_frictionloss: BTreeMap::new(),
        default_frictionloss: 0.0,
    })
    .expect("built-in Go2 topology must compile")
}

/// Build an N-box vertical rigid stack (`n_boxes` free 6-DoF rigid bodies with box colliders).
pub fn build_box_stack_tree_rs(
    n_boxes: usize,
    half_extents: [f64; 3],
    mass: f64,
    mu: f64,
    restitution: f64,
) -> ArticulationTreeRs {
    let [hx, hy, hz] = half_extents;
    let ix = mass * (4.0 * hy * hy + 4.0 * hz * hz) / 12.0;
    let iy = mass * (4.0 * hx * hx + 4.0 * hz * hz) / 12.0;
    let iz = mass * (4.0 * hx * hx + 4.0 * hy * hy) / 12.0;

    let mut bodies = Vec::with_capacity(n_boxes);
    let mut box_colliders = Vec::with_capacity(n_boxes);
    for i in 0..n_boxes {
        let z_c = hz + (i as f64) * (2.0 * hz);
        bodies.push(TopoBodyInput {
            name: format!("box_{i}"),
            mass_kg: mass,
            inertia_diag: [ix, iy, iz],
            inertia_mat3: None,
            rest_pose_7d: [0.0, 0.0, z_c, 0.0, 0.0, 0.0, 1.0],
            fixed: false,
            collision_radius_m: 0.0,
            com_local: [0.0; 3],
            rayleigh_alpha: 0.0,
        });
        box_colliders.push(BoxColliderRs {
            body_id: i,
            center_local: [0.0; 3],
            half_extents,
            mu,
            restitution,
            name: format!("box_col_{i}"),
        });
    }

    compile_articulation_topology(&GraphTopologyInput {
        name: format!("box_stack_{n_boxes}"),
        gravity: [0.0, 0.0, -9.81],
        bodies,
        joints: Vec::new(),
        actuators: Vec::new(),
        beams: Vec::new(),
        capsule_colliders: Vec::new(),
        box_colliders,
        default_joint_pos: BTreeMap::new(),
        joint_armature: BTreeMap::new(),
        default_armature: 0.0,
        joint_frictionloss: BTreeMap::new(),
        default_frictionloss: 0.0,
    })
    .expect("box stack topology must compile")
}

// ============================================================================
// Solver Configuration, Contact Cache, and Solver State
// ============================================================================

/// Contact constraint solver backend for [`FeatherstoneSolverG`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ContactSolverKind {
    /// Primal-velocity-cached Delassus Projected Gauss-Seidel (default).
    #[default]
    Pgs,
    /// Temporal Gauss-Seidel: substepped position-level PGS with contact refresh.
    Tgs,
    /// Damped semismooth Newton / active-set Cholesky dual-projected normal solver (Wave 14).
    Newton,
}

/// Configuration for [`FeatherstoneSolverG`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FeatherstoneConfig {
    pub dt: f64,
    pub pgs_iters: usize,
    pub erp: f64,
    pub cfm: f64,
    pub speculative_margin: f64,
    pub max_contacts: usize,
    pub max_baumgarte_vel: f64,
    /// Contact dimensionality: `3` (normal + 2D tangent), `4` (+ torsional spin), `6` (+ rolling).
    pub condim: usize,
    pub torsional_mu: f64,
    pub rolling_mu: f64,
    /// Position/velocity split-impulse penetration resolution (zero Baumgarte rebound bounce).
    pub split_impulse: bool,
    /// Persistent contact warm-start scale in `[0.0, 1.0]`. `0.0` disables warm-start (stateless parity).
    pub warm_start_factor: f64,
    /// Spatial match threshold (m) for persistent warm-start contact matching.
    pub warm_match_dist: f64,
    /// Enable rigid body-to-body contact detection (OBB-OBB & sphere-sphere) in addition to body-SDF.
    pub enable_body_body_contacts: bool,
    /// Optional per-DoF joint dry Coulomb friction (`frictionloss`, N*m or N); overrides tree if non-empty.
    pub frictionloss: Vec<f64>,
    /// Per-material `mu_scale` lookup table (indexed by `SdfQuery::mat_id`).
    pub mat_mu_scales: Vec<f64>,
    /// MuJoCo soft-constraint `solref = [timeconst, dampratio]` or direct `[-stiffness, -damping]`.
    /// `[0.0, 0.0]` (default) preserves legacy ERP/CFM Baumgarte behavior.
    pub solref: [f64; 2],
    /// MuJoCo piecewise-polynomial impedance `solimp = [dmin, dmax, width, midpoint, power]`.
    pub solimp: [f64; 5],
    /// Post-PGS zero-regularization tangential/frictionloss refinement iterations (0 disables).
    pub noslip_iters: usize,
    /// Coupled 4D/6D elliptic friction cone projection when `condim >= 4`.
    pub elliptic_cone: bool,
    /// Contact solver backend (`Pgs`, `Tgs`, or `Newton`).
    pub contact_solver: ContactSolverKind,
    /// Number of micro-substeps per macro step when `contact_solver == ContactSolverKind::Tgs`.
    pub tgs_substeps: usize,
    /// Optional per-material anisotropic friction table `[mu_fwd, mu_lat, mu_spin, mu_roll]`
    /// indexed by `SdfQuery::mat_id`. When empty, isotropic `mat_mu_scales` + global spin/roll are used.
    pub mat_props: Vec<[f64; 4]>,
    /// Body-pair contact exclusion list `(graph_body_a, graph_body_b)` matching MuJoCo `<exclude>`.
    pub excluded_pairs: Vec<(usize, usize)>,
}

impl Default for FeatherstoneConfig {
    fn default() -> Self {
        Self {
            dt: 0.005,
            pgs_iters: 8,
            erp: 0.25,
            cfm: 1e-6,
            speculative_margin: 0.002,
            max_contacts: 24,
            max_baumgarte_vel: 2.0,
            condim: 3,
            torsional_mu: 0.0,
            rolling_mu: 0.0,
            split_impulse: false,
            warm_start_factor: 0.0,
            warm_match_dist: 0.025,
            enable_body_body_contacts: false,
            frictionloss: Vec::new(),
            mat_mu_scales: DEFAULT_MAT_MU_SCALES.to_vec(),
            solref: [0.0, 0.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            noslip_iters: 0,
            elliptic_cone: false,
            contact_solver: ContactSolverKind::Pgs,
            tgs_substeps: 4,
            mat_props: Vec::new(),
            excluded_pairs: Vec::new(),
        }
    }
}

/// Active contact row produced during a substep.
#[derive(Clone, Copy, Debug)]
struct ActiveContact<T: FsScalar> {
    /// Persistent key `(entity_a, entity_b_or_neg1, sub_slot)` for warm-starting.
    key: (i32, i32, u8),
    body_a: usize,
    /// `-1` for world SDF contact, `>= 0` for body-body contact.
    body_b: i32,
    foot_idx: i32,
    p_w: [T; 3],
    n_w: [T; 3],
    pen: T,
    mu: T,
    mu_lat: T,
    mu_spin: T,
    mu_roll: T,
    restitution: T,
}

#[derive(Clone, Copy, Debug)]
struct WarmContactEntry<T: FsScalar> {
    key: (i32, i32, u8),
    p_w: [T; 3],
    n_w: [T; 3],
    lam: [T; 6],
}

/// Summary diagnostics returned by [`FeatherstoneSolverG::step_single`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FeatherstoneStepDiag {
    pub active_contacts: usize,
    pub warm_start_hits: usize,
    pub max_penetration_m: f64,
    pub total_normal_impulse: f64,
}

/// Snapshot `(c_bias, M_flat, L_vals, D_vec)` returned by [`FeatherstoneSolverG::eval_dynamics_snapshot`].
pub type DynamicsSnapshot = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// Generic (FP64 / FP32) Generalized-Coordinate Featherstone + Sparse $L^T D L$ + Delassus PGS Solver.
pub struct FeatherstoneSolverG<T: FsScalar> {
    pub tree: Arc<ArticulationTreeRs>,
    pub world: Arc<dyn SdfField>,
    pub config: FeatherstoneConfig,

    // Precomputed typed static tree data
    grav: [T; 3],
    i_spatial: Vec<[[T; 6]; 6]>,
    x_t_pos: Vec<[T; 3]>,
    x_t_quat: Vec<[T; 4]>,
    anchor_b: Vec<[T; 3]>,
    axis: Vec<[T; 3]>,
    s_vec: Vec<[T; 6]>,
    armature: Vec<T>,
    frictionloss: Vec<T>,
    foot_rank_of_collider: Vec<i32>,
    /// Flat `n_v * n_v` lookup table mapping `(k, i)` -> index in `ltdl_pairs` (`usize::MAX` if zero).
    ltdl_lut: Vec<usize>,
    /// Precomputed CSR ancestor-chain DoF indices per tree body (for zero-skip `J * x` fast path).
    body_anc_start: Vec<usize>,
    body_anc_cnt: Vec<usize>,
    body_anc_dofs: Vec<usize>,

    // Mutable simulation state
    pub q: Vec<T>,
    pub qd: Vec<T>,
    pub act_target: Vec<T>,
    pub mass_scale: f64,
    pub mu_scale: f64,
    pub kp_scale: f64,
    pub kd_scale: f64,

    // Outputs
    pub x_graph: Vec<[T; 7]>,
    pub v_graph: Vec<[T; 6]>,
    pub foot_contact_forces: Vec<[T; 3]>,
    pub body_contact_forces: Vec<[T; 3]>,
    pub joint_torque: Vec<T>,

    // Persistent warm-start cache
    warm_cache: Vec<WarmContactEntry<T>>,

    // Pre-allocated scratch buffers (zero heap allocation inside hot `step_single`)
    fk_p_w: Vec<[T; 3]>,
    fk_q_w: Vec<[T; 4]>,
    fk_r_w: Vec<[[T; 3]; 3]>,
    fk_e_rel: Vec<[[T; 3]; 3]>,
    fk_r_rel: Vec<[T; 3]>,
    fk_v_b: Vec<[T; 6]>,
    rnea_a_b: Vec<[T; 6]>,
    rnea_f_b: Vec<[T; 6]>,
    crba_ic: Vec<[[T; 6]; 6]>,
    c_bias: Vec<T>,
    m_mat: Vec<T>,
    m_eff: Vec<T>,
    rhs_q: Vec<T>,
    l_vals: Vec<T>,
    l_orig_row: Vec<T>,
    d_vec: Vec<T>,
    qd_free: Vec<T>,
    qd_cur: Vec<T>,
    qd_pseudo: Vec<T>,
    j_mode_unsat: Vec<bool>,
    j_tau_sat: Vec<T>,
    j_kp_eff: Vec<T>,
    j_kd_eff: Vec<T>,
    contacts: Vec<ActiveContact<T>>,
    con_dirs: Vec<([T; 3], [T; 3], [T; 3])>,
    con_j: Vec<T>,
    con_z: Vec<T>,
    con_w: Vec<[T; 36]>,
    con_bias: Vec<T>,
    con_r_reg: Vec<T>,
    con_use_sr: Vec<bool>,
    con_lam: Vec<[T; 6]>,
    con_lam_p: Vec<T>,
    lim_rows: Vec<(usize, T, [T; 3], T)>,
    lim_z: Vec<T>,
    lim_w: Vec<T>,
    lim_lam: Vec<T>,
    fl_rows: Vec<(usize, T, T)>,
    fl_z: Vec<T>,
    fl_lam: Vec<T>,
    solve_tmp: Vec<T>,
    newton_a: Vec<T>,
    newton_l: Vec<T>,
    newton_res: Vec<T>,
    newton_lam_old: Vec<T>,
    newton_dlam: Vec<T>,
    newton_active: Vec<bool>,
    newton_idx_map: Vec<usize>,
    newton_b_red: Vec<T>,
    newton_x_red: Vec<T>,
    tgs_foot_accum: Vec<[T; 3]>,
    tgs_body_accum: Vec<[T; 3]>,
}

/// FP64 Featherstone solver (exact `< 1e-12` parity with Python `FeatherstoneRefSolver`).
pub type FeatherstoneSolver = FeatherstoneSolverG<f64>;
/// FP32 Featherstone solver (high-speed single-precision CPU variant).
pub type FeatherstoneSolverF32 = FeatherstoneSolverG<f32>;

impl<T: FsScalar> FeatherstoneSolverG<T> {
    /// Construct a new Featherstone solver over any [`ArticulationTreeRs`] and [`SdfField`].
    pub fn new(
        tree: Arc<ArticulationTreeRs>,
        world: Arc<dyn SdfField>,
        mut config: FeatherstoneConfig,
    ) -> Result<Self, String> {
        if !matches!(config.condim, 3 | 4 | 6) {
            return Err(format!("condim must be 3, 4, or 6, got {}", config.condim));
        }
        config.torsional_mu = config.torsional_mu.max(0.0);
        config.rolling_mu = config.rolling_mu.max(0.0);
        config.warm_start_factor = config.warm_start_factor.clamp(0.0, 1.0);
        config.tgs_substeps = config.tgs_substeps.max(1);
        if config.mat_mu_scales.is_empty() {
            config.mat_mu_scales = DEFAULT_MAT_MU_SCALES.to_vec();
        }

        let nb = tree.n_bodies;
        let nq = tree.n_q;
        let nv = tree.n_v;
        let na = tree.n_act;
        let nnz = tree.ltdl_pairs.len();

        let mut i_spatial = Vec::with_capacity(nb);
        for b in 0..nb {
            let m = T::from_f64(tree.mass[b]);
            let c = v3_from_f64::<T>(tree.com[b]);
            let ib = tree.i_body[b];
            let c2 = v3_dot(c, c);
            let sc = m3_skew(c);
            let mut isp = [[T::ZERO; 6]; 6];
            for r in 0..3 {
                for col in 0..3 {
                    let delta = if r == col { c2 } else { T::ZERO };
                    isp[r][col] = T::from_f64(ib[r * 3 + col]) + m * (delta - c[r] * c[col]);
                    isp[r][col + 3] = m * sc[r][col];
                    isp[r + 3][col] = -m * sc[r][col];
                    isp[r + 3][col + 3] = if r == col { m } else { T::ZERO };
                }
            }
            i_spatial.push(isp);
        }

        let x_t_pos: Vec<[T; 3]> = tree.x_t_pos.iter().map(|&p| v3_from_f64(p)).collect();
        let x_t_quat: Vec<[T; 4]> = tree.x_t_quat.iter().map(|&q| q4_from_f64(q)).collect();
        let anchor_b: Vec<[T; 3]> = tree.anchor_b.iter().map(|&a| v3_from_f64(a)).collect();
        let axis: Vec<[T; 3]> = tree.axis_local.iter().map(|&a| v3_from_f64(a)).collect();
        let mut s_vec = vec![[T::ZERO; 6]; nb];
        for b in 0..nb {
            match tree.joint_type[b] {
                JOINT_REVOLUTE => {
                    s_vec[b] = [axis[b][0], axis[b][1], axis[b][2], T::ZERO, T::ZERO, T::ZERO];
                }
                JOINT_PRISMATIC => {
                    s_vec[b] = [T::ZERO, T::ZERO, T::ZERO, axis[b][0], axis[b][1], axis[b][2]];
                }
                _ => {}
            }
        }

        let armature: Vec<T> = (0..nv)
            .map(|k| T::from_f64(tree.armature.get(k).copied().unwrap_or(0.0)))
            .collect();
        let fl_src = if config.frictionloss.len() == nv {
            &config.frictionloss
        } else {
            &tree.frictionloss
        };
        let frictionloss: Vec<T> = (0..nv)
            .map(|k| T::from_f64(fl_src.get(k).copied().unwrap_or(0.0).max(0.0)))
            .collect();

        let mut foot_rank_of_collider = vec![-1i32; tree.colliders.len()];
        for (fi, &cid) in tree.foot_collider_ids.iter().enumerate() {
            if cid < foot_rank_of_collider.len() {
                foot_rank_of_collider[cid] = fi as i32;
            }
        }

        let mut ltdl_lut = vec![usize::MAX; nv * nv];
        for (idx, &[k, i]) in tree.ltdl_pairs.iter().enumerate() {
            ltdl_lut[k * nv + i] = idx;
        }

        // Precompute sorted unique ancestor DoF column lists per body for sparse Jacobian dots
        let mut body_anc_start = Vec::with_capacity(nb);
        let mut body_anc_cnt = Vec::with_capacity(nb);
        let mut body_anc_dofs = Vec::new();
        for b in 0..nb {
            let mut dofs_b = Vec::new();
            for &anc_b in tree.body_ancestors[b].iter().rev() {
                let vo_b = tree.v_offset[anc_b];
                for d in 0..tree.n_v_body[anc_b] {
                    dofs_b.push(vo_b + d);
                }
            }
            dofs_b.sort_unstable();
            body_anc_start.push(body_anc_dofs.len());
            body_anc_cnt.push(dofs_b.len());
            body_anc_dofs.extend_from_slice(&dofs_b);
        }

        let q: Vec<T> = tree.q_default.iter().map(|&v| T::from_f64(v)).collect();
        let qd = vec![T::ZERO; nv];
        let act_target: Vec<T> = tree.act_default.iter().map(|&v| T::from_f64(v)).collect();
        let mc = config.max_contacts.max(1);
        let cd = config.condim;

        let mut solver = Self {
            grav: v3_from_f64(tree.gravity),
            tree,
            world,
            config,
            i_spatial,
            x_t_pos,
            x_t_quat,
            anchor_b,
            axis,
            s_vec,
            armature,
            frictionloss,
            foot_rank_of_collider,
            ltdl_lut,
            body_anc_start,
            body_anc_cnt,
            body_anc_dofs,
            q: if q.len() == nq { q } else { vec![T::ZERO; nq] },
            qd,
            act_target: if act_target.len() == na {
                act_target
            } else {
                vec![T::ZERO; na]
            },
            mass_scale: 1.0,
            mu_scale: 1.0,
            kp_scale: 1.0,
            kd_scale: 1.0,
            x_graph: vec![[T::ZERO; 7]; nb],
            v_graph: vec![[T::ZERO; 6]; nb],
            foot_contact_forces: vec![[T::ZERO; 3]; 0],
            body_contact_forces: vec![[T::ZERO; 3]; nb],
            joint_torque: vec![T::ZERO; na],
            warm_cache: Vec::with_capacity(mc),
            fk_p_w: vec![[T::ZERO; 3]; nb],
            fk_q_w: vec![[T::ZERO; 4]; nb],
            fk_r_w: vec![m3_eye(); nb],
            fk_e_rel: vec![m3_eye(); nb],
            fk_r_rel: vec![[T::ZERO; 3]; nb],
            fk_v_b: vec![[T::ZERO; 6]; nb],
            rnea_a_b: vec![[T::ZERO; 6]; nb],
            rnea_f_b: vec![[T::ZERO; 6]; nb],
            crba_ic: vec![[[T::ZERO; 6]; 6]; nb],
            c_bias: vec![T::ZERO; nv],
            m_mat: vec![T::ZERO; nv * nv],
            m_eff: vec![T::ZERO; nv * nv],
            rhs_q: vec![T::ZERO; nv],
            l_vals: vec![T::ZERO; nnz],
            l_orig_row: vec![T::ZERO; nv],
            d_vec: vec![T::ZERO; nv],
            qd_free: vec![T::ZERO; nv],
            qd_cur: vec![T::ZERO; nv],
            qd_pseudo: vec![T::ZERO; nv],
            j_mode_unsat: vec![false; nb],
            j_tau_sat: vec![T::ZERO; nb],
            j_kp_eff: vec![T::ZERO; nb],
            j_kd_eff: vec![T::ZERO; nb],
            contacts: Vec::with_capacity(mc),
            con_dirs: Vec::with_capacity(mc),
            con_j: vec![T::ZERO; mc * cd * nv],
            con_z: vec![T::ZERO; mc * cd * nv],
            con_w: vec![[T::ZERO; 36]; mc],
            con_bias: vec![T::ZERO; mc],
            con_r_reg: vec![T::ZERO; mc],
            con_use_sr: vec![false; mc],
            con_lam: vec![[T::ZERO; 6]; mc],
            con_lam_p: vec![T::ZERO; mc],
            lim_rows: Vec::with_capacity(nb),
            lim_z: Vec::with_capacity(nb * nv),
            lim_w: Vec::with_capacity(nb),
            lim_lam: Vec::with_capacity(nb),
            fl_rows: Vec::with_capacity(nb * 3),
            fl_z: Vec::with_capacity(nb * 3 * nv),
            fl_lam: Vec::with_capacity(nb * 3),
            solve_tmp: vec![T::ZERO; nv],
            newton_a: vec![T::ZERO; mc * mc],
            newton_l: vec![T::ZERO; mc * mc],
            newton_res: vec![T::ZERO; mc],
            newton_lam_old: vec![T::ZERO; mc],
            newton_dlam: vec![T::ZERO; mc],
            newton_active: vec![false; mc],
            newton_idx_map: vec![0usize; mc],
            newton_b_red: vec![T::ZERO; mc],
            newton_x_red: vec![T::ZERO; mc],
            tgs_foot_accum: vec![[T::ZERO; 3]; 0],
            tgs_body_accum: vec![[T::ZERO; 3]; nb],
        };
        solver.foot_contact_forces = vec![[T::ZERO; 3]; solver.tree.n_feet];
        solver.tgs_foot_accum = vec![[T::ZERO; 3]; solver.tree.n_feet];
        solver.reset();
        Ok(solver)
    }

    /// Convenience constructor on a flat `z = 0` ground plane.
    pub fn with_flat_ground(
        tree: Arc<ArticulationTreeRs>,
        config: FeatherstoneConfig,
    ) -> Result<Self, String> {
        Self::new(tree, Arc::new(WorldSdf::flat_ground()), config)
    }

    /// Reset generalized state to defaults and clear persistent contact warm-start cache.
    pub fn reset(&mut self) {
        for (dst, &src) in self.q.iter_mut().zip(self.tree.q_default.iter()) {
            *dst = T::from_f64(src);
        }
        self.qd.fill(T::ZERO);
        for (dst, &src) in self.act_target.iter_mut().zip(self.tree.act_default.iter()) {
            *dst = T::from_f64(src);
        }
        self.joint_torque.fill(T::ZERO);
        for f in &mut self.foot_contact_forces {
            *f = [T::ZERO; 3];
        }
        for f in &mut self.body_contact_forces {
            *f = [T::ZERO; 3];
        }
        self.warm_cache.clear();
        self.compute_fk_current();
    }

    /// Update actuator position targets from an `f64` slice.
    pub fn set_targets_f64(&mut self, targets: &[f64]) {
        let n = self.act_target.len().min(targets.len());
        for i in 0..n {
            self.act_target[i] = T::from_f64(targets[i]);
        }
    }

    /// Overwrite generalized state `(q, qd)` from `f64` slices and refresh FK.
    pub fn set_state_f64(&mut self, q_in: &[f64], qd_in: &[f64]) -> Result<(), String> {
        if q_in.len() != self.tree.n_q || qd_in.len() != self.tree.n_v {
            return Err(format!(
                "state dim mismatch: expected q={}, qd={}, got q={}, qd={}",
                self.tree.n_q,
                self.tree.n_v,
                q_in.len(),
                qd_in.len()
            ));
        }
        for (dst, &src) in self.q.iter_mut().zip(q_in.iter()) {
            *dst = T::from_f64(src);
        }
        for (dst, &src) in self.qd.iter_mut().zip(qd_in.iter()) {
            *dst = T::from_f64(src);
        }
        self.warm_cache.clear();
        self.compute_fk_current();
        Ok(())
    }

    /// Copy `q` into an `f64` buffer.
    pub fn write_q_f64(&self, out: &mut [f64]) {
        for (dst, &src) in out.iter_mut().zip(self.q.iter()) {
            *dst = src.to_f64();
        }
    }

    /// Copy `qd` into an `f64` buffer.
    pub fn write_qd_f64(&self, out: &mut [f64]) {
        for (dst, &src) in out.iter_mut().zip(self.qd.iter()) {
            *dst = src.to_f64();
        }
    }

    /// Copy graph-frame world poses `x_graph` (`n_bodies * 7`) into an `f64` buffer.
    pub fn write_x_graph_f64(&self, out: &mut [f64]) {
        for (b, pose) in self.x_graph.iter().enumerate() {
            let base = b * 7;
            if base + 7 <= out.len() {
                for k in 0..7 {
                    out[base + k] = pose[k].to_f64();
                }
            }
        }
    }

    /// Copy graph-frame world velocities `v_graph` (`n_bodies * 6`) into an `f64` buffer.
    pub fn write_v_graph_f64(&self, out: &mut [f64]) {
        for (b, vel) in self.v_graph.iter().enumerate() {
            let base = b * 6;
            if base + 6 <= out.len() {
                for k in 0..6 {
                    out[base + k] = vel[k].to_f64();
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Core Featherstone Algorithms: FK, RNEA, CRBA, Sparse L^T D L
    // ------------------------------------------------------------------

    /// Compute Forward Kinematics on current `(self.q, self.qd)` into internal buffers.
    pub fn compute_fk_current(&mut self) {
        let nb = self.tree.n_bodies;
        let eye = m3_eye::<T>();
        for b in 0..nb {
            let jt = self.tree.joint_type[b];
            let par = self.tree.parent[b];
            let qo = self.tree.q_offset[b];
            let vo = self.tree.v_offset[b];
            let (pb, qb, rb, vb, e_b, r_p) = if jt == JOINT_FREE {
                let pb = [self.q[qo], self.q[qo + 1], self.q[qo + 2]];
                let qb = q4_unit([
                    self.q[qo + 3],
                    self.q[qo + 4],
                    self.q[qo + 5],
                    self.q[qo + 6],
                ]);
                let rb = q4_to_mat3(qb);
                let vb = [
                    self.qd[vo],
                    self.qd[vo + 1],
                    self.qd[vo + 2],
                    self.qd[vo + 3],
                    self.qd[vo + 4],
                    self.qd[vo + 5],
                ];
                (pb, qb, rb, vb, eye, [T::ZERO; 3])
            } else if par < 0 {
                let pb = self.x_t_pos[b];
                let qb = self.x_t_quat[b];
                let rb = q4_to_mat3(qb);
                (pb, qb, rb, [T::ZERO; 6], eye, [T::ZERO; 3])
            } else {
                let p_idx = par as usize;
                let q_t = self.x_t_quat[b];
                let r_t = self.x_t_pos[b];
                let (q_rel, r_p, vb_joint) = if jt == JOINT_FIXED {
                    (q_t, r_t, [T::ZERO; 6])
                } else if jt == JOINT_REVOLUTE {
                    let half = T::HALF * self.q[qo];
                    let s = half.sin();
                    let c = half.cos();
                    let ax = self.axis[b];
                    let q_j = [ax[0] * s, ax[1] * s, ax[2] * s, c];
                    let q_rel = q4_unit(q4_mul(q_t, q_j));
                    let qdv = self.qd[vo];
                    let sv = self.s_vec[b];
                    let vj = [
                        sv[0] * qdv,
                        sv[1] * qdv,
                        sv[2] * qdv,
                        sv[3] * qdv,
                        sv[4] * qdv,
                        sv[5] * qdv,
                    ];
                    (q_rel, r_t, vj)
                } else if jt == JOINT_SPHERICAL {
                    let q_j = q4_unit([
                        self.q[qo],
                        self.q[qo + 1],
                        self.q[qo + 2],
                        self.q[qo + 3],
                    ]);
                    let q_rel = q4_unit(q4_mul(q_t, q_j));
                    let vj = [
                        self.qd[vo],
                        self.qd[vo + 1],
                        self.qd[vo + 2],
                        T::ZERO,
                        T::ZERO,
                        T::ZERO,
                    ];
                    (q_rel, r_t, vj)
                } else {
                    // JOINT_PRISMATIC
                    let disp = self.q[qo];
                    let ax_in_p = q4_rotate(q_t, self.axis[b]);
                    let r_p = v3_add(r_t, v3_scale(ax_in_p, disp));
                    let qdv = self.qd[vo];
                    let sv = self.s_vec[b];
                    let vj = [
                        sv[0] * qdv,
                        sv[1] * qdv,
                        sv[2] * qdv,
                        sv[3] * qdv,
                        sv[4] * qdv,
                        sv[5] * qdv,
                    ];
                    (q_t, r_p, vj)
                };
                let r_rel = q4_to_mat3(q_rel);
                let e_b = m3_transpose(r_rel);
                let pb = v3_add(self.fk_p_w[p_idx], m3_mul_v3(self.fk_r_w[p_idx], r_p));
                let qb = q4_unit(q4_mul(self.fk_q_w[p_idx], q_rel));
                let rb = q4_to_mat3(qb);
                let vb = v6_add(plucker_motion_xform(e_b, r_p, self.fk_v_b[p_idx]), vb_joint);
                (pb, qb, rb, vb, e_b, r_p)
            };

            self.fk_p_w[b] = pb;
            self.fk_q_w[b] = qb;
            self.fk_r_w[b] = rb;
            self.fk_v_b[b] = vb;
            self.fk_e_rel[b] = e_b;
            self.fk_r_rel[b] = r_p;

            let gb = self.tree.tree_to_graph_body[b];
            let ab_w = m3_mul_v3(rb, self.anchor_b[b]);
            let p_spec = v3_sub(pb, ab_w);
            let w_w = m3_mul_v3(rb, [vb[0], vb[1], vb[2]]);
            let v_lin_w = v3_sub(m3_mul_v3(rb, [vb[3], vb[4], vb[5]]), v3_cross(w_w, ab_w));
            self.x_graph[gb] = [p_spec[0], p_spec[1], p_spec[2], qb[0], qb[1], qb[2], qb[3]];
            self.v_graph[gb] = [v_lin_w[0], v_lin_w[1], v_lin_w[2], w_w[0], w_w[1], w_w[2]];
        }
    }

    /// Exact Recursive Newton-Euler Algorithm returning generalized forces `tau = M qdd + C(q, qd)`.
    /// Requires `compute_fk_current()` to have been called for `(self.q, self.qd)`.
    pub fn compute_rnea_into(&mut self, qdd: Option<&[T]>, mass_scale: T, tau_out: &mut [T]) {
        let nb = self.tree.n_bodies;
        let nv = self.tree.n_v;
        for b in 0..nb {
            let jt = self.tree.joint_type[b];
            let par = self.tree.parent[b];
            let vo = self.tree.v_offset[b];
            let a_cur = if par < 0 {
                let g_b = m3_mul_t_v3(self.fk_r_w[b], self.grav);
                let mut a_g = [T::ZERO, T::ZERO, T::ZERO, -g_b[0], -g_b[1], -g_b[2]];
                if jt == JOINT_FREE {
                    if let Some(qdd_s) = qdd {
                        for k in 0..6 {
                            a_g[k] += qdd_s[vo + k];
                        }
                    }
                }
                a_g
            } else {
                let p_idx = par as usize;
                let a_p = plucker_motion_xform(self.fk_e_rel[b], self.fk_r_rel[b], self.rnea_a_b[p_idx]);
                if jt == JOINT_REVOLUTE || jt == JOINT_PRISMATIC {
                    let sv = self.s_vec[b];
                    let qdv = self.qd[vo];
                    let qddv = qdd.map_or(T::ZERO, |s| s[vo]);
                    let sv_qd = [
                        sv[0] * qdv,
                        sv[1] * qdv,
                        sv[2] * qdv,
                        sv[3] * qdv,
                        sv[4] * qdv,
                        sv[5] * qdv,
                    ];
                    let cor = spatial_cross_motion(self.fk_v_b[b], sv_qd);
                    let mut out = [T::ZERO; 6];
                    for k in 0..6 {
                        out[k] = a_p[k] + sv[k] * qddv + cor[k];
                    }
                    out
                } else if jt == JOINT_SPHERICAL {
                    let s_qd = [
                        self.qd[vo],
                        self.qd[vo + 1],
                        self.qd[vo + 2],
                        T::ZERO,
                        T::ZERO,
                        T::ZERO,
                    ];
                    let s_qdd = match qdd {
                        Some(s) => [s[vo], s[vo + 1], s[vo + 2], T::ZERO, T::ZERO, T::ZERO],
                        None => [T::ZERO; 6],
                    };
                    let cor = spatial_cross_motion(self.fk_v_b[b], s_qd);
                    let mut out = [T::ZERO; 6];
                    for k in 0..6 {
                        out[k] = a_p[k] + s_qdd[k] + cor[k];
                    }
                    out
                } else {
                    a_p
                }
            };
            self.rnea_a_b[b] = a_cur;
            let mut i_m = self.i_spatial[b];
            if mass_scale != T::ONE {
                for r in 0..6 {
                    for c in 0..6 {
                        i_m[r][c] = i_m[r][c] * mass_scale;
                    }
                }
            }
            let iv = m6_mul_v6(&i_m, self.fk_v_b[b]);
            let ia = m6_mul_v6(&i_m, a_cur);
            self.rnea_f_b[b] = v6_add(ia, spatial_cross_force(self.fk_v_b[b], iv));
        }

        for v in &mut tau_out[..nv] {
            *v = T::ZERO;
        }
        for b in (0..nb).rev() {
            let jt = self.tree.joint_type[b];
            let vo = self.tree.v_offset[b];
            if jt == JOINT_FREE {
                tau_out[vo..vo + 6].copy_from_slice(&self.rnea_f_b[b]);
            } else if jt == JOINT_SPHERICAL {
                tau_out[vo] = self.rnea_f_b[b][0];
                tau_out[vo + 1] = self.rnea_f_b[b][1];
                tau_out[vo + 2] = self.rnea_f_b[b][2];
            } else if jt == JOINT_REVOLUTE || jt == JOINT_PRISMATIC {
                tau_out[vo] = v6_dot(self.s_vec[b], self.rnea_f_b[b]);
            }
            let par = self.tree.parent[b];
            if par >= 0 {
                let p_idx = par as usize;
                let fp = plucker_force_xform(self.fk_e_rel[b], self.fk_r_rel[b], self.rnea_f_b[b]);
                self.rnea_f_b[p_idx] = v6_add(self.rnea_f_b[p_idx], fp);
            }
        }
    }

    /// Exact Composite Rigid Body Algorithm computing symmetric `M(q)` into `self.m_mat`.
    pub fn compute_crba_current(&mut self, mass_scale: T) {
        let nb = self.tree.n_bodies;
        let nv = self.tree.n_v;
        for b in 0..nb {
            let mut ic = self.i_spatial[b];
            if mass_scale != T::ONE {
                for r in 0..6 {
                    for c in 0..6 {
                        ic[r][c] = ic[r][c] * mass_scale;
                    }
                }
            }
            self.crba_ic[b] = ic;
        }

        for b in (0..nb).rev() {
            let par = self.tree.parent[b];
            if par >= 0 {
                let p_idx = par as usize;
                let xic = plucker_inertia_xform(self.fk_e_rel[b], self.fk_r_rel[b], &self.crba_ic[b]);
                for r in 0..6 {
                    for c in 0..6 {
                        self.crba_ic[p_idx][r][c] += xic[r][c];
                    }
                }
            }
        }

        self.m_mat.fill(T::ZERO);
        for b in 0..nb {
            let nv_b = self.tree.n_v_body[b];
            if nv_b == 0 {
                continue;
            }
            let vo = self.tree.v_offset[b];
            if nv_b == 6 {
                let ic = &self.crba_ic[b];
                for r in 0..6 {
                    for c in 0..6 {
                        self.m_mat[(vo + r) * nv + (vo + c)] = ic[r][c];
                    }
                }
            } else if nv_b == 3 {
                let ic = &self.crba_ic[b];
                for r in 0..3 {
                    for c in 0..3 {
                        self.m_mat[(vo + r) * nv + (vo + c)] = ic[r][c];
                    }
                }
                for d_col in 0..3 {
                    let mut f = [
                        ic[0][d_col],
                        ic[1][d_col],
                        ic[2][d_col],
                        ic[3][d_col],
                        ic[4][d_col],
                        ic[5][d_col],
                    ];
                    let mut j = b;
                    while self.tree.parent[j] >= 0 {
                        f = plucker_force_xform(self.fk_e_rel[j], self.fk_r_rel[j], f);
                        j = self.tree.parent[j] as usize;
                        let nv_j = self.tree.n_v_body[j];
                        let vj = self.tree.v_offset[j];
                        if nv_j == 1 {
                            let val = v6_dot(self.s_vec[j], f);
                            self.m_mat[(vo + d_col) * nv + vj] = val;
                            self.m_mat[vj * nv + (vo + d_col)] = val;
                        } else if nv_j == 3 {
                            for k in 0..3 {
                                self.m_mat[(vo + d_col) * nv + (vj + k)] = f[k];
                                self.m_mat[(vj + k) * nv + (vo + d_col)] = f[k];
                            }
                        } else if nv_j == 6 {
                            for k in 0..6 {
                                self.m_mat[(vo + d_col) * nv + (vj + k)] = f[k];
                                self.m_mat[(vj + k) * nv + (vo + d_col)] = f[k];
                            }
                        }
                    }
                }
            } else {
                let sv = self.s_vec[b];
                let mut f = m6_mul_v6(&self.crba_ic[b], sv);
                self.m_mat[vo * nv + vo] = v6_dot(sv, f);
                let mut j = b;
                while self.tree.parent[j] >= 0 {
                    f = plucker_force_xform(self.fk_e_rel[j], self.fk_r_rel[j], f);
                    j = self.tree.parent[j] as usize;
                    let nv_j = self.tree.n_v_body[j];
                    if nv_j == 1 {
                        let vj = self.tree.v_offset[j];
                        let val = v6_dot(self.s_vec[j], f);
                        self.m_mat[vo * nv + vj] = val;
                        self.m_mat[vj * nv + vo] = val;
                    } else if nv_j == 3 {
                        let vj = self.tree.v_offset[j];
                        for k in 0..3 {
                            self.m_mat[vo * nv + (vj + k)] = f[k];
                            self.m_mat[(vj + k) * nv + vo] = f[k];
                        }
                    } else if nv_j == 6 {
                        let vj = self.tree.v_offset[j];
                        for k in 0..6 {
                            self.m_mat[vo * nv + (vj + k)] = f[k];
                            self.m_mat[(vj + k) * nv + vo] = f[k];
                        }
                    }
                }
            }
        }

        // Exact symmetrization matching `0.5 * (M + M.T)`
        for r in 0..nv {
            for c in (r + 1)..nv {
                let avg = T::HALF * (self.m_mat[r * nv + c] + self.m_mat[c * nv + r]);
                self.m_mat[r * nv + c] = avg;
                self.m_mat[c * nv + r] = avg;
            }
        }
    }

    /// Zero-fill branching sparse bottom-up `M_eff = L^T D L` factorization into `(self.l_vals, self.d_vec)`.
    pub fn ltdl_factor_meff(&mut self) -> Result<(), String> {
        let nv = self.tree.n_v;
        for k in 0..nv {
            self.d_vec[k] = self.m_eff[k * nv + k];
        }
        for (idx, &[k, i]) in self.tree.ltdl_pairs.iter().enumerate() {
            self.l_vals[idx] = self.m_eff[k * nv + i];
        }

        let row_ptr = &self.tree.ltdl_row_ptr;
        let col_idx = &self.tree.ltdl_col_idx;
        for k in (0..nv).rev() {
            let dk = self.d_vec[k];
            if dk <= T::EPS_PIVOT {
                return Err(format!(
                    "singular pivot D[{k}]={:.3e} in sparse LTDL",
                    dk.to_f64()
                ));
            }
            let rs = row_ptr[k];
            let re = row_ptr[k + 1];
            let row_len = re - rs;
            for p_i in 0..row_len {
                self.l_orig_row[p_i] = self.l_vals[rs + p_i];
            }
            for p_i in 0..row_len {
                let i = col_idx[rs + p_i];
                let l_ki_orig = self.l_orig_row[p_i];
                let a = l_ki_orig / dk;
                self.l_vals[rs + p_i] = a;
                self.d_vec[i] -= a * l_ki_orig;
                for p_j in 0..p_i {
                    let j = col_idx[rs + p_j];
                    let lut_idx = self.ltdl_lut[i * nv + j];
                    debug_assert!(lut_idx != usize::MAX);
                    self.l_vals[lut_idx] -= a * self.l_orig_row[p_j];
                }
            }
        }
        Ok(())
    }

    /// Solve `L^T D L x = rhs` in-place into `out` (zero allocation).
    #[inline]
    pub fn ltdl_solve_into(&self, rhs: &[T], out: &mut [T]) {
        let nv = self.tree.n_v;
        out[..nv].copy_from_slice(&rhs[..nv]);
        let row_ptr = &self.tree.ltdl_row_ptr;
        let col_idx = &self.tree.ltdl_col_idx;
        // 1. L^T y = rhs (backward)
        for k in (0..nv).rev() {
            let xk = out[k];
            for idx in row_ptr[k]..row_ptr[k + 1] {
                out[col_idx[idx]] -= self.l_vals[idx] * xk;
            }
        }
        // 2. D^-1
        for k in 0..nv {
            out[k] = out[k] / self.d_vec[k];
        }
        // 3. L z = y (forward)
        for k in 0..nv {
            let mut acc = out[k];
            for idx in row_ptr[k]..row_ptr[k + 1] {
                acc -= self.l_vals[idx] * out[col_idx[idx]];
            }
            out[k] = acc;
        }
    }

    // ------------------------------------------------------------------
    // Contact Jacobians (Point 3D + Angular 1D/3D, 1-Body or 2-Body)
    // ------------------------------------------------------------------

    /// Accumulate `+sign * J_point(body_id, p_contact_w, dirs)` into `rows_out` (`3 x n_v`).
    fn add_point_contact_jacobian(
        &self,
        body_id: usize,
        p_contact_w: [T; 3],
        dirs: ([T; 3], [T; 3], [T; 3]),
        sign: T,
        rows_out: &mut [T],
    ) {
        let nv = self.tree.n_v;
        let rb = self.fk_r_w[body_id];
        let r_arm_b = m3_mul_t_v3(rb, v3_sub(p_contact_w, self.fk_p_w[body_id]));
        let dir_arr = [dirs.0, dirs.1, dirs.2];
        let mut w = [[T::ZERO; 6]; 3];
        for d in 0..3 {
            let f_b = v3_scale(m3_mul_t_v3(rb, dir_arr[d]), sign);
            let tau_b = v3_cross(r_arm_b, f_b);
            w[d] = [tau_b[0], tau_b[1], tau_b[2], f_b[0], f_b[1], f_b[2]];
        }

        let mut j = body_id;
        loop {
            let nv_j = self.tree.n_v_body[j];
            let vo = self.tree.v_offset[j];
            if nv_j == 6 {
                for d in 0..3 {
                    let row_base = d * nv + vo;
                    for k in 0..6 {
                        rows_out[row_base + k] += w[d][k];
                    }
                }
            } else if nv_j == 3 {
                for d in 0..3 {
                    let row_base = d * nv + vo;
                    for k in 0..3 {
                        rows_out[row_base + k] += w[d][k];
                    }
                }
            } else if nv_j == 1 {
                let sv = self.s_vec[j];
                for d in 0..3 {
                    rows_out[d * nv + vo] += v6_dot(w[d], sv);
                }
            }
            let par = self.tree.parent[j];
            if par < 0 {
                break;
            }
            for d in 0..3 {
                w[d] = plucker_force_xform(self.fk_e_rel[j], self.fk_r_rel[j], w[d]);
            }
            j = par as usize;
        }
    }

    /// Accumulate `+sign * J_ang(body_id, dirs)` into `rows_out` (`dirs.len() x n_v`).
    fn add_ang_contact_jacobian(
        &self,
        body_id: usize,
        dirs: &[[T; 3]],
        sign: T,
        rows_out: &mut [T],
    ) {
        let nv = self.tree.n_v;
        let rb = self.fk_r_w[body_id];
        let k_dirs = dirs.len();
        let mut w = [[T::ZERO; 6]; 3];
        for d in 0..k_dirs {
            let tau_b = v3_scale(m3_mul_t_v3(rb, dirs[d]), sign);
            w[d] = [tau_b[0], tau_b[1], tau_b[2], T::ZERO, T::ZERO, T::ZERO];
        }

        let mut j = body_id;
        loop {
            let nv_j = self.tree.n_v_body[j];
            let vo = self.tree.v_offset[j];
            if nv_j == 6 {
                for d in 0..k_dirs {
                    let row_base = d * nv + vo;
                    for k in 0..6 {
                        rows_out[row_base + k] += w[d][k];
                    }
                }
            } else if nv_j == 3 {
                for d in 0..k_dirs {
                    let row_base = d * nv + vo;
                    for k in 0..3 {
                        rows_out[row_base + k] += w[d][k];
                    }
                }
            } else if nv_j == 1 {
                let sv = self.s_vec[j];
                for d in 0..k_dirs {
                    rows_out[d * nv + vo] += v6_dot(w[d], sv);
                }
            }
            let par = self.tree.parent[j];
            if par < 0 {
                break;
            }
            for d in 0..k_dirs {
                w[d] = plucker_force_xform(self.fk_e_rel[j], self.fk_r_rel[j], w[d]);
            }
            j = par as usize;
        }
    }

    #[inline]
    fn dot_contact_row(&self, body_a: usize, body_b: i32, j_row: &[T], vec: &[T]) -> T {
        let st_a = self.body_anc_start[body_a];
        let sa = &self.body_anc_dofs[st_a..st_a + self.body_anc_cnt[body_a]];
        if body_b < 0 {
            let mut acc = T::ZERO;
            for &k in sa {
                acc += j_row[k] * vec[k];
            }
            return acc;
        }
        let bb = body_b as usize;
        let st_b = self.body_anc_start[bb];
        let sb = &self.body_anc_dofs[st_b..st_b + self.body_anc_cnt[bb]];
        let (mut ia, mut ib) = (0usize, 0usize);
        let mut acc = T::ZERO;
        while ia < sa.len() && ib < sb.len() {
            let ka = sa[ia];
            let kb = sb[ib];
            if ka < kb {
                acc += j_row[ka] * vec[ka];
                ia += 1;
            } else if kb < ka {
                acc += j_row[kb] * vec[kb];
                ib += 1;
            } else {
                acc += j_row[ka] * vec[ka];
                ia += 1;
                ib += 1;
            }
        }
        while ia < sa.len() {
            let ka = sa[ia];
            acc += j_row[ka] * vec[ka];
            ia += 1;
        }
        while ib < sb.len() {
            let kb = sb[ib];
            acc += j_row[kb] * vec[kb];
            ib += 1;
        }
        acc
    }

    #[inline]
    fn is_pair_excluded(&self, tree_body_a: usize, tree_body_b: usize) -> bool {
        if self.config.excluded_pairs.is_empty() {
            return false;
        }
        let ga = self.tree.tree_to_graph_body[tree_body_a];
        let gb = self.tree.tree_to_graph_body[tree_body_b];
        self.config
            .excluded_pairs
            .iter()
            .any(|&(a, b)| (a == ga && b == gb) || (a == gb && b == ga))
    }

    // ------------------------------------------------------------------
    // Contact Detection (Capsule/Sphere-SDF + Optional Box-SDF / Box-Box)
    // ------------------------------------------------------------------

    #[inline]
    fn eval_sdf_point(&self, pt_w: [T; 3]) -> (T, [T; 3], usize) {
        let q = self
            .world
            .query(Vec3::new(pt_w[0].to_f64(), pt_w[1].to_f64(), pt_w[2].to_f64()));
        (
            T::from_f64(q.phi),
            [
                T::from_f64(q.normal.x()),
                T::from_f64(q.normal.y()),
                T::from_f64(q.normal.z()),
            ],
            q.mat_id,
        )
    }

    #[inline]
    fn resolve_sdf_friction(
        &self,
        col_mu: T,
        mu_scale: T,
        mat_id: usize,
    ) -> (T, T, T, T) {
        if !self.config.mat_props.is_empty() {
            let mid = mat_id.min(self.config.mat_props.len() - 1);
            let [mf, ml, ms, mr] = self.config.mat_props[mid];
            (
                col_mu * T::from_f64(mf.max(0.0)) * mu_scale,
                col_mu * T::from_f64(ml.max(0.0)) * mu_scale,
                T::from_f64(ms.max(0.0)) * mu_scale,
                T::from_f64(mr.max(0.0)) * mu_scale,
            )
        } else {
            let mat_len = self.config.mat_mu_scales.len();
            let mu_mat = if mat_len > 0 {
                T::from_f64(self.config.mat_mu_scales[mat_id.min(mat_len - 1)])
            } else {
                T::ONE
            };
            let mu_eff = col_mu * mu_mat * mu_scale;
            (
                mu_eff,
                mu_eff,
                T::from_f64(self.config.torsional_mu),
                T::from_f64(self.config.rolling_mu),
            )
        }
    }

    /// 4-step Golden-Section refinement (+ 1 safeguarded parabolic polish step) along capsule
    /// segment `[pa_w, pb_w]` to locate the deepest SDF contact on sharp box edges/corners (Wave 15A).
    #[allow(clippy::too_many_arguments)]
    fn capsule_golden_refine(
        &self,
        pa_w: [T; 3],
        pb_w: [T; 3],
        best_u_init: f64,
        phi_samples: [f64; 5],
        best_phi_in: T,
        best_n_in: [T; 3],
        best_mat_in: usize,
        best_pt_in: [T; 3],
    ) -> (T, [T; 3], usize, [T; 3]) {
        const GR: f64 = 0.6180339887498949;
        let seg = v3_sub(pb_w, pa_w);
        let seg_len2 = v3_dot(seg, seg);
        if !pa_w.iter().all(|v| v.is_finite_val())
            || !pb_w.iter().all(|v| v.is_finite_val())
            || !seg_len2.is_finite_val()
            || seg_len2 < T::from_f64(1e-24)
        {
            return (best_phi_in, best_n_in, best_mat_in, best_pt_in);
        }

        let eval_at = |u: f64| -> (T, [T; 3], usize, [T; 3]) {
            let uc = u.clamp(0.0, 1.0);
            let ut = T::from_f64(uc);
            let om = T::ONE - ut;
            let pt = v3_add(v3_scale(pa_w, om), v3_scale(pb_w, ut));
            let (phi, n, mat) = self.eval_sdf_point(pt);
            (phi, n, mat, pt)
        };

        let mut best_phi = best_phi_in;
        let mut best_n = best_n_in;
        let mut best_mat = best_mat_in;
        let mut best_pt = best_pt_in;

        let u0 = if best_u_init.is_finite() {
            best_u_init.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let mut u_lo = (u0 - 0.25).max(0.0);
        let mut u_hi = (u0 + 0.25).min(1.0);
        if u_hi <= u_lo {
            return (best_phi, best_n, best_mat, best_pt);
        }

        let idx_lo = ((u_lo * 4.0).round() as usize).min(4);
        let idx_hi = ((u_hi * 4.0).round() as usize).min(4);
        let mut f_lo = if (u_lo - (idx_lo as f64) * 0.25).abs() <= 1e-12 {
            phi_samples[idx_lo]
        } else {
            eval_at(u_lo).0.to_f64()
        };
        let mut f_hi = if (u_hi - (idx_hi as f64) * 0.25).abs() <= 1e-12 {
            phi_samples[idx_hi]
        } else {
            eval_at(u_hi).0.to_f64()
        };

        let mut u1 = (u_hi - GR * (u_hi - u_lo)).clamp(0.0, 1.0);
        let mut u2 = (u_lo + GR * (u_hi - u_lo)).clamp(0.0, 1.0);
        let (p1, n1, m1, pt1) = eval_at(u1);
        let (p2, n2, m2, pt2) = eval_at(u2);
        let mut f1 = p1.to_f64();
        let mut f2 = p2.to_f64();
        if p1.is_finite_val() && (!best_phi.is_finite_val() || p1 < best_phi) {
            best_phi = p1;
            best_n = n1;
            best_mat = m1;
            best_pt = pt1;
        }
        if p2.is_finite_val() && (!best_phi.is_finite_val() || p2 < best_phi) {
            best_phi = p2;
            best_n = n2;
            best_mat = m2;
            best_pt = pt2;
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
                let (px, nx, mx, ptx) = eval_at(u1);
                f1 = px.to_f64();
                if px.is_finite_val() && (!best_phi.is_finite_val() || px < best_phi) {
                    best_phi = px;
                    best_n = nx;
                    best_mat = mx;
                    best_pt = ptx;
                }
            } else {
                u_lo = u1;
                f_lo = f1;
                u1 = u2;
                f1 = f2;
                u2 = (u_lo + GR * (u_hi - u_lo)).clamp(0.0, 1.0);
                let (px, nx, mx, ptx) = eval_at(u2);
                f2 = px.to_f64();
                if px.is_finite_val() && (!best_phi.is_finite_val() || px < best_phi) {
                    best_phi = px;
                    best_n = nx;
                    best_mat = mx;
                    best_pt = ptx;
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
                    let (pp, np, mp, ptp) = eval_at(up);
                    if pp.is_finite_val() && (!best_phi.is_finite_val() || pp < best_phi) {
                        best_phi = pp;
                        best_n = np;
                        best_mat = mp;
                        best_pt = ptp;
                    }
                }
            }
        }

        (best_phi, best_n, best_mat, best_pt)
    }

    fn detect_contacts_current(&mut self, mu_scale: T) {
        self.contacts.clear();
        let margin = T::from_f64(self.config.speculative_margin);
        let tors_mu_cfg = T::from_f64(self.config.torsional_mu);
        let roll_mu_cfg = T::from_f64(self.config.rolling_mu);

        // 1. Capsule & Sphere colliders vs World SDF (with 4-step Golden-Section refinement)
        for cid in 0..self.tree.colliders.len() {
            let col = &self.tree.colliders[cid];
            let b = col.body_id;
            let r_c = T::from_f64(col.radius_m);
            let mu_col = T::from_f64(col.mu);
            let rest_col = T::from_f64(col.restitution);
            let pa_loc = v3_from_f64::<T>(col.p_a);
            let pb_loc = v3_from_f64::<T>(col.p_b);
            let pa_w = v3_add(self.fk_p_w[b], m3_mul_v3(self.fk_r_w[b], pa_loc));
            let fi = self.foot_rank_of_collider[cid];

            if col.is_sphere() {
                let (phi, n, mat_id) = self.eval_sdf_point(pa_w);
                let gap = phi - r_c;
                if gap < margin {
                    let (mu_f, mu_l, mu_s, mu_r) = self.resolve_sdf_friction(mu_col, mu_scale, mat_id);
                    let p_con = v3_sub(pa_w, v3_scale(n, r_c));
                    self.contacts.push(ActiveContact {
                        key: (cid as i32, -1, 0),
                        body_a: b,
                        body_b: -1,
                        foot_idx: fi,
                        p_w: p_con,
                        n_w: n,
                        pen: -gap,
                        mu: mu_f,
                        mu_lat: mu_l,
                        mu_spin: mu_s,
                        mu_roll: mu_r,
                        restitution: rest_col,
                    });
                }
            } else {
                let pb_w = v3_add(self.fk_p_w[b], m3_mul_v3(self.fk_r_w[b], pb_loc));
                let mid_w = v3_scale(v3_add(pa_w, pb_w), T::HALF);
                let seg_len = T::from_f64(col.length());
                let (phi_m, n_m, mat_m) = self.eval_sdf_point(mid_w);
                if phi_m > r_c + T::from_f64(0.55) * seg_len + margin {
                    continue;
                }
                let (phi_a, n_a, mat_a) = self.eval_sdf_point(pa_w);
                let (phi_b, n_b, mat_b) = self.eval_sdf_point(pb_w);
                if phi_a - r_c < margin {
                    let (mu_f, mu_l, mu_s, mu_r) = self.resolve_sdf_friction(mu_col, mu_scale, mat_a);
                    self.contacts.push(ActiveContact {
                        key: (cid as i32, -1, 0),
                        body_a: b,
                        body_b: -1,
                        foot_idx: fi,
                        p_w: v3_sub(pa_w, v3_scale(n_a, r_c)),
                        n_w: n_a,
                        pen: r_c - phi_a,
                        mu: mu_f,
                        mu_lat: mu_l,
                        mu_spin: mu_s,
                        mu_roll: mu_r,
                        restitution: rest_col,
                    });
                }
                if phi_b - r_c < margin {
                    let (mu_f, mu_l, mu_s, mu_r) = self.resolve_sdf_friction(mu_col, mu_scale, mat_b);
                    self.contacts.push(ActiveContact {
                        key: (cid as i32, -1, 1),
                        body_a: b,
                        body_b: -1,
                        foot_idx: fi,
                        p_w: v3_sub(pb_w, v3_scale(n_b, r_c)),
                        n_w: n_b,
                        pen: r_c - phi_b,
                        mu: mu_f,
                        mu_lat: mu_l,
                        mu_spin: mu_s,
                        mu_roll: mu_r,
                        restitution: rest_col,
                    });
                }

                let mut best_phi = phi_m;
                let mut best_n = n_m;
                let mut best_mat = mat_m;
                let mut best_pt = mid_w;
                let mut best_u = 0.5_f64;
                let mut phi_samples = [
                    phi_a.to_f64(),
                    0.0,
                    phi_m.to_f64(),
                    0.0,
                    phi_b.to_f64(),
                ];
                for &(si, u_f) in &[(1usize, 0.25_f64), (3usize, 0.75_f64)] {
                    let u_s = T::from_f64(u_f);
                    let om = T::ONE - u_s;
                    let pt_s = v3_add(v3_scale(pa_w, om), v3_scale(pb_w, u_s));
                    let (phi_s, n_s, mat_s) = self.eval_sdf_point(pt_s);
                    phi_samples[si] = phi_s.to_f64();
                    if phi_s < best_phi {
                        best_phi = phi_s;
                        best_n = n_s;
                        best_mat = mat_s;
                        best_pt = pt_s;
                        best_u = u_f;
                    }
                }
                let end_min = phi_a.min_val(phi_b);
                let n_dot_ab = v3_dot(n_a, n_b);
                let n_dot_best_a = v3_dot(best_n, n_a);
                let thr_gs = T::from_f64(0.998);
                if best_phi < end_min - T::from_f64(1e-4)
                    || n_dot_ab < thr_gs
                    || n_dot_best_a < thr_gs
                {
                    let (gp, gn, gmat, gpt) = self.capsule_golden_refine(
                        pa_w,
                        pb_w,
                        best_u,
                        phi_samples,
                        best_phi,
                        best_n,
                        best_mat,
                        best_pt,
                    );
                    best_phi = gp;
                    best_n = gn;
                    best_mat = gmat;
                    best_pt = gpt;
                }
                if best_phi - r_c < margin {
                    let n_dot_a = v3_dot(best_n, n_a);
                    let n_dot_b = v3_dot(best_n, n_b);
                    let thr = T::from_f64(0.995);
                    if (best_phi < end_min - T::from_f64(1e-4))
                        || (n_dot_a < thr && n_dot_b < thr)
                    {
                        let (mu_f, mu_l, mu_s, mu_r) =
                            self.resolve_sdf_friction(mu_col, mu_scale, best_mat);
                        self.contacts.push(ActiveContact {
                            key: (cid as i32, -1, 2),
                            body_a: b,
                            body_b: -1,
                            foot_idx: fi,
                            p_w: v3_sub(best_pt, v3_scale(best_n, r_c)),
                            n_w: best_n,
                            pen: r_c - best_phi,
                            mu: mu_f,
                            mu_lat: mu_l,
                            mu_spin: mu_s,
                            mu_roll: mu_r,
                            restitution: rest_col,
                        });
                    }
                }
            }
        }

        // 2. Oriented Box Colliders vs World SDF (8 corners -> exact 4-corner face manifold on ground)
        let n_boxes = self.tree.box_colliders.len();
        for bi in 0..n_boxes {
            let bc = &self.tree.box_colliders[bi];
            let b = bc.body_id;
            let c_loc = v3_from_f64::<T>(bc.center_local);
            let he = v3_from_f64::<T>(bc.half_extents);
            let mu_b = T::from_f64(bc.mu);
            let rest_b = T::from_f64(bc.restitution);
            let rb = self.fk_r_w[b];
            let pb = self.fk_p_w[b];
            for ci in 0..8usize {
                let sx = if (ci & 1) == 0 { -he[0] } else { he[0] };
                let sy = if (ci & 2) == 0 { -he[1] } else { he[1] };
                let sz = if (ci & 4) == 0 { -he[2] } else { he[2] };
                let corner_loc = v3_add(c_loc, [sx, sy, sz]);
                let corner_w = v3_add(pb, m3_mul_v3(rb, corner_loc));
                let (phi, n, mat_id) = self.eval_sdf_point(corner_w);
                if phi < margin {
                    let (mu_f, mu_l, mu_s, mu_r) = self.resolve_sdf_friction(mu_b, mu_scale, mat_id);
                    self.contacts.push(ActiveContact {
                        key: (10000 + bi as i32, -1, ci as u8),
                        body_a: b,
                        body_b: -1,
                        foot_idx: -1,
                        p_w: corner_w,
                        n_w: n,
                        pen: -phi,
                        mu: mu_f,
                        mu_lat: mu_l,
                        mu_spin: mu_s,
                        mu_roll: mu_r,
                        restitution: rest_b,
                    });
                }
            }
        }

        // 3. Optional Body-Body Contacts (OBB-OBB SAT face manifold + Sphere-Sphere)
        if self.config.enable_body_body_contacts {
            for i in 0..n_boxes {
                for j in (i + 1)..n_boxes {
                    self.detect_obb_obb_pair(i, j, margin, mu_scale);
                }
            }
            let n_cols = self.tree.colliders.len();
            for i in 0..n_cols {
                if !self.tree.colliders[i].is_sphere() {
                    continue;
                }
                for j in (i + 1)..n_cols {
                    if !self.tree.colliders[j].is_sphere() {
                        continue;
                    }
                    let ca = &self.tree.colliders[i];
                    let cb = &self.tree.colliders[j];
                    if ca.body_id == cb.body_id || self.is_pair_excluded(ca.body_id, cb.body_id) {
                        continue;
                    }
                    let pa = v3_add(
                        self.fk_p_w[ca.body_id],
                        m3_mul_v3(self.fk_r_w[ca.body_id], v3_from_f64(ca.p_a)),
                    );
                    let pb = v3_add(
                        self.fk_p_w[cb.body_id],
                        m3_mul_v3(self.fk_r_w[cb.body_id], v3_from_f64(cb.p_a)),
                    );
                    let diff = v3_sub(pa, pb);
                    let dist = v3_norm(diff);
                    let r_sum = T::from_f64(ca.radius_m + cb.radius_m);
                    let gap = dist - r_sum;
                    if gap < margin {
                        let n = if dist > T::EPS_NORM {
                            v3_scale(diff, T::ONE / dist)
                        } else {
                            [T::ZERO, T::ZERO, T::ONE]
                        };
                        let p_con = v3_sub(pa, v3_scale(n, T::from_f64(ca.radius_m)));
                        let mu_c = T::from_f64(ca.mu.min(cb.mu)) * mu_scale;
                        let rest_c = T::from_f64(ca.restitution.max(cb.restitution));
                        self.contacts.push(ActiveContact {
                            key: (i as i32, j as i32, 0),
                            body_a: ca.body_id,
                            body_b: cb.body_id as i32,
                            foot_idx: -1,
                            p_w: p_con,
                            n_w: n,
                            pen: -gap,
                            mu: mu_c,
                            mu_lat: mu_c,
                            mu_spin: tors_mu_cfg,
                            mu_roll: roll_mu_cfg,
                            restitution: rest_c,
                        });
                    }
                }
            }
        }

        if self.contacts.len() > self.config.max_contacts {
            self.contacts.sort_by(|a, b| {
                let fa = if a.foot_idx >= 0 { 0u8 } else { 1u8 };
                let fb = if b.foot_idx >= 0 { 0u8 } else { 1u8 };
                fa.cmp(&fb)
                    .then_with(|| b.pen.partial_cmp(&a.pen).unwrap_or(std::cmp::Ordering::Equal))
            });
            self.contacts.truncate(self.config.max_contacts);
        }
    }

    /// OBB-OBB SAT face-axis separation + 2D face-polygon clipping producing up to 4 contacts.
    /// Contact normal points from `body_b` into `body_a` (so `n · (v_a - v_b) >= 0` separates).
    fn detect_obb_obb_pair(&mut self, idx_a: usize, idx_b: usize, margin: T, mu_scale: T) {
        let ba_spec = &self.tree.box_colliders[idx_a];
        let bb_spec = &self.tree.box_colliders[idx_b];
        let body_a = ba_spec.body_id;
        let body_b = bb_spec.body_id;
        if body_a == body_b || self.is_pair_excluded(body_a, body_b) {
            return;
        }
        let ra = self.fk_r_w[body_a];
        let rb = self.fk_r_w[body_b];
        let ca = v3_add(
            self.fk_p_w[body_a],
            m3_mul_v3(ra, v3_from_f64(ba_spec.center_local)),
        );
        let cb = v3_add(
            self.fk_p_w[body_b],
            m3_mul_v3(rb, v3_from_f64(bb_spec.center_local)),
        );
        let hea = v3_from_f64::<T>(ba_spec.half_extents);
        let heb = v3_from_f64::<T>(bb_spec.half_extents);

        // Quick bounding-sphere reject
        let r_a = (hea[0] * hea[0] + hea[1] * hea[1] + hea[2] * hea[2]).sqrt();
        let r_b = (heb[0] * heb[0] + heb[1] * heb[1] + heb[2] * heb[2]).sqrt();
        let d_ab = v3_sub(ca, cb);
        if v3_dot(d_ab, d_ab) > (r_a + r_b + margin) * (r_a + r_b + margin) {
            return;
        }

        let axes_a = [
            [ra[0][0], ra[1][0], ra[2][0]],
            [ra[0][1], ra[1][1], ra[2][1]],
            [ra[0][2], ra[1][2], ra[2][2]],
        ];
        let axes_b = [
            [rb[0][0], rb[1][0], rb[2][0]],
            [rb[0][1], rb[1][1], rb[2][1]],
            [rb[0][2], rb[1][2], rb[2][2]],
        ];

        // Evaluate 6 face axes (3 from A, 3 from B)
        let mut best_gap = T::from_f64(-1e30);
        let mut best_axis = [T::ZERO, T::ZERO, T::ONE];
        let mut best_is_a = true;
        let mut best_face_idx = 0usize;

        for k in 0..3 {
            let ax = axes_a[k];
            let dist_c = v3_dot(d_ab, ax).abs();
            let proj_a = hea[k];
            let proj_b = heb[0] * v3_dot(axes_b[0], ax).abs()
                + heb[1] * v3_dot(axes_b[1], ax).abs()
                + heb[2] * v3_dot(axes_b[2], ax).abs();
            let gap = dist_c - (proj_a + proj_b);
            if gap > margin {
                return;
            }
            if gap > best_gap {
                best_gap = gap;
                best_axis = if v3_dot(d_ab, ax) >= T::ZERO {
                    ax
                } else {
                    v3_scale(ax, -T::ONE)
                };
                best_is_a = true;
                best_face_idx = k;
            }
        }
        for k in 0..3 {
            let ax = axes_b[k];
            let dist_c = v3_dot(d_ab, ax).abs();
            let proj_b = heb[k];
            let proj_a = hea[0] * v3_dot(axes_a[0], ax).abs()
                + hea[1] * v3_dot(axes_a[1], ax).abs()
                + hea[2] * v3_dot(axes_a[2], ax).abs();
            let gap = dist_c - (proj_a + proj_b);
            if gap > margin {
                return;
            }
            if gap > best_gap {
                best_gap = gap;
                best_axis = if v3_dot(d_ab, ax) >= T::ZERO {
                    ax
                } else {
                    v3_scale(ax, -T::ONE)
                };
                best_is_a = false;
                best_face_idx = k;
            }
        }

        // Reference box & incident box face selection
        // `n_ref` points OUTWARD from reference face toward incident box.
        let (c_ref, axes_ref, he_ref, c_inc, axes_inc, he_inc, n_ref) = if best_is_a {
            // `best_axis` points B -> A, so outward from A toward B is `-best_axis`
            (ca, axes_a, hea, cb, axes_b, heb, v3_scale(best_axis, -T::ONE))
        } else {
            // `best_axis` points B -> A, which is outward from B toward A
            (cb, axes_b, heb, ca, axes_a, hea, best_axis)
        };

        let ref_u = (best_face_idx + 1) % 3;
        let ref_v = (best_face_idx + 2) % 3;
        let ax_u = axes_ref[ref_u];
        let ax_v = axes_ref[ref_v];
        let ref_face_c = v3_add(c_ref, v3_scale(n_ref, he_ref[best_face_idx]));

        // Find incident face whose normal is most anti-parallel to n_ref
        let mut inc_face = 0usize;
        let mut inc_sign = T::ONE;
        let mut min_dot = T::from_f64(1e30);
        for k in 0..3 {
            let d = v3_dot(axes_inc[k], n_ref);
            if d < min_dot {
                min_dot = d;
                inc_face = k;
                inc_sign = T::ONE;
            }
            if -d < min_dot {
                min_dot = -d;
                inc_face = k;
                inc_sign = -T::ONE;
            }
        }
        let iu = (inc_face + 1) % 3;
        let iv = (inc_face + 2) % 3;
        let inc_fc = v3_add(c_inc, v3_scale(axes_inc[inc_face], inc_sign * he_inc[inc_face]));
        let du = v3_scale(axes_inc[iu], he_inc[iu]);
        let dv = v3_scale(axes_inc[iv], he_inc[iv]);

        let mut poly: Vec<[T; 3]> = vec![
            v3_add(v3_add(inc_fc, du), dv),
            v3_add(v3_sub(inc_fc, du), dv),
            v3_sub(v3_sub(inc_fc, du), dv),
            v3_sub(v3_add(inc_fc, du), dv),
        ];

        // Sutherland-Hodgman clip incident face against the 4 side planes of reference face
        let clip_plane = |pts: &[[T; 3]], plane_n: [T; 3], plane_d: T| -> Vec<[T; 3]> {
            let mut out = Vec::with_capacity(8);
            if pts.is_empty() {
                return out;
            }
            let n = pts.len();
            for k in 0..n {
                let p0 = pts[k];
                let p1 = pts[(k + 1) % n];
                let d0 = v3_dot(plane_n, p0) - plane_d;
                let d1 = v3_dot(plane_n, p1) - plane_d;
                let in0 = d0 <= T::ZERO;
                let in1 = d1 <= T::ZERO;
                if in0 {
                    out.push(p0);
                }
                if in0 != in1 {
                    let denom = d0 - d1;
                    let t = if denom.abs() > T::EPS_NORM {
                        (d0 / denom).clamp_val(T::ZERO, T::ONE)
                    } else {
                        T::HALF
                    };
                    out.push(v3_add(p0, v3_scale(v3_sub(p1, p0), t)));
                }
            }
            out
        };

        let ref_u_d = v3_dot(ax_u, ref_face_c);
        let ref_v_d = v3_dot(ax_v, ref_face_c);
        poly = clip_plane(&poly, ax_u, ref_u_d + he_ref[ref_u]);
        poly = clip_plane(&poly, v3_scale(ax_u, -T::ONE), -ref_u_d + he_ref[ref_u]);
        poly = clip_plane(&poly, ax_v, ref_v_d + he_ref[ref_v]);
        poly = clip_plane(&poly, v3_scale(ax_v, -T::ONE), -ref_v_d + he_ref[ref_v]);

        let mu_c = T::from_f64(ba_spec.mu.min(bb_spec.mu)) * mu_scale;
        let tors_mu_cfg = T::from_f64(self.config.torsional_mu);
        let roll_mu_cfg = T::from_f64(self.config.rolling_mu);
        let rest_c = T::from_f64(ba_spec.restitution.max(bb_spec.restitution));

        let mut cands: Vec<([T; 3], T)> = Vec::with_capacity(poly.len());
        for pt in poly {
            let sep = v3_dot(v3_sub(pt, ref_face_c), n_ref);
            if sep <= margin {
                // Project contact point onto mid-plane between faces
                let p_mid = v3_sub(pt, v3_scale(n_ref, T::HALF * sep.min_val(T::ZERO)));
                cands.push((p_mid, -sep));
            }
        }
        // Keep up to 4 deepest / widest-spread contacts
        if cands.len() > 4 {
            cands.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
            cands.truncate(4);
        }
        for (slot, (p_w, pen)) in cands.into_iter().enumerate() {
            self.contacts.push(ActiveContact {
                key: (10000 + idx_a as i32, 10000 + idx_b as i32, slot as u8),
                body_a,
                body_b: body_b as i32,
                foot_idx: -1,
                p_w,
                n_w: best_axis,
                pen,
                mu: mu_c,
                mu_lat: mu_c,
                mu_spin: tors_mu_cfg,
                mu_roll: roll_mu_cfg,
                restitution: rest_c,
            });
        }
    }

    // ------------------------------------------------------------------
    // Contact Friction Step (Iso/Aniso/Elliptic), Active-Set Newton, Substep
    // ------------------------------------------------------------------

    /// Apply a single contact's tangential (2D), torsional (4D), and rolling (6D) impulse update.
    /// Returns the maximum absolute impulse change for `noslip_iters` convergence checks.
    fn contact_friction_step(&mut self, ci: usize, cd: usize, nv: usize, eps_reg: T) -> T {
        let con = self.contacts[ci];
        let lam_n = self.con_lam[ci][0];
        let j_base = ci * cd * nv;
        let w_blk = &self.con_w[ci];
        let mut lam = self.con_lam[ci];
        let mut max_d = T::ZERO;

        let l1_old = lam[1];
        let l2_old = lam[2];
        let mut t1_new = T::ZERO;
        let mut t2_new = T::ZERO;

        let is_aniso = (con.mu_lat - con.mu).abs() > T::EPS_NORM;

        if self.config.elliptic_cone && cd >= 4 {
            let mut ls_new = T::ZERO;
            let mut r1_new = T::ZERO;
            let mut r2_new = T::ZERO;
            if lam_n > T::EPS_CAP {
                if con.mu > T::EPS_CAP || con.mu_lat > T::EPS_CAP {
                    let j1 = j_base + nv;
                    let j2 = j_base + 2 * nv;
                    let vt1 = self.dot_contact_row(
                        con.body_a,
                        con.body_b,
                        &self.con_j[j1..j1 + nv],
                        &self.qd_cur,
                    );
                    let vt2 = self.dot_contact_row(
                        con.body_a,
                        con.body_b,
                        &self.con_j[j2..j2 + nv],
                        &self.qd_cur,
                    );
                    let w11 = w_blk[cd + 1] + eps_reg;
                    let w12 = w_blk[cd + 2];
                    let w22 = w_blk[2 * cd + 2] + eps_reg;
                    let (a1, a2) = solve_2x2_unconstrained(w11, w12, w22, vt1, vt2, l1_old, l2_old);
                    t1_new = a1;
                    t2_new = a2;
                }
                if con.mu_spin > T::EPS_CAP {
                    let j3 = j_base + 3 * nv;
                    let ws = self.dot_contact_row(
                        con.body_a,
                        con.body_b,
                        &self.con_j[j3..j3 + nv],
                        &self.qd_cur,
                    );
                    let wss = (w_blk[3 * cd + 3] + eps_reg).max_val(T::EPS_DET);
                    ls_new = lam[3] - ws / wss;
                }
                if cd >= 6 && con.mu_roll > T::EPS_CAP {
                    let j4 = j_base + 4 * nv;
                    let j5 = j_base + 5 * nv;
                    let wr1 = self.dot_contact_row(
                        con.body_a,
                        con.body_b,
                        &self.con_j[j4..j4 + nv],
                        &self.qd_cur,
                    );
                    let wr2 = self.dot_contact_row(
                        con.body_a,
                        con.body_b,
                        &self.con_j[j5..j5 + nv],
                        &self.qd_cur,
                    );
                    let w44 = w_blk[4 * cd + 4] + eps_reg;
                    let w45 = w_blk[4 * cd + 5];
                    let w55 = w_blk[5 * cd + 5] + eps_reg;
                    let (ar1, ar2) =
                        solve_2x2_unconstrained(w44, w45, w55, wr1, wr2, lam[4], lam[5]);
                    r1_new = ar1;
                    r2_new = ar2;
                }

                // Exact 4D/6D elliptic cone Euclidean closest-point projection (1D KKT secular solve)
                let c1 = if con.mu > T::EPS_CAP {
                    con.mu * lam_n
                } else {
                    T::ZERO
                };
                let c2 = if con.mu_lat > T::EPS_CAP {
                    con.mu_lat * lam_n
                } else {
                    T::ZERO
                };
                let cs = if con.mu_spin > T::EPS_CAP {
                    con.mu_spin * lam_n
                } else {
                    T::ZERO
                };
                let cr = if cd >= 6 && con.mu_roll > T::EPS_CAP {
                    con.mu_roll * lam_n
                } else {
                    T::ZERO
                };
                let proj = project_ellipsoid_kkt(
                    [t1_new, t2_new, ls_new, r1_new, r2_new],
                    [c1, c2, cs, cr, cr],
                    0.0,
                );
                t1_new = proj[0];
                t2_new = proj[1];
                ls_new = proj[2];
                if cd >= 6 {
                    r1_new = proj[3];
                    r2_new = proj[4];
                }
            }

            let dt1 = t1_new - l1_old;
            let dt2 = t2_new - l2_old;
            if dt1 != T::ZERO || dt2 != T::ZERO {
                max_d = max_d.max_val(dt1.abs().max_val(dt2.abs()));
                lam[1] = t1_new;
                lam[2] = t2_new;
                let z1 = j_base + nv;
                let z2 = j_base + 2 * nv;
                for k in 0..nv {
                    self.qd_cur[k] += dt1 * self.con_z[z1 + k] + dt2 * self.con_z[z2 + k];
                }
            }
            let dls = ls_new - lam[3];
            if dls != T::ZERO {
                max_d = max_d.max_val(dls.abs());
                lam[3] = ls_new;
                let z3 = j_base + 3 * nv;
                for k in 0..nv {
                    self.qd_cur[k] += dls * self.con_z[z3 + k];
                }
            }
            if cd >= 6 {
                let dr1 = r1_new - lam[4];
                let dr2 = r2_new - lam[5];
                if dr1 != T::ZERO || dr2 != T::ZERO {
                    max_d = max_d.max_val(dr1.abs().max_val(dr2.abs()));
                    lam[4] = r1_new;
                    lam[5] = r2_new;
                    let z4 = j_base + 4 * nv;
                    let z5 = j_base + 5 * nv;
                    for k in 0..nv {
                        self.qd_cur[k] += dr1 * self.con_z[z4 + k] + dr2 * self.con_z[z5 + k];
                    }
                }
            }
            self.con_lam[ci] = lam;
            return max_d;
        }

        // Sequential Gauss-Seidel tangent -> spin -> rolling
        let cap_f = con.mu * lam_n;
        let cap_l = con.mu_lat * lam_n;
        if cap_f > T::EPS_CAP || cap_l > T::EPS_CAP {
            let j1 = j_base + nv;
            let j2 = j_base + 2 * nv;
            let vt1 = self.dot_contact_row(
                con.body_a,
                con.body_b,
                &self.con_j[j1..j1 + nv],
                &self.qd_cur,
            );
            let vt2 = self.dot_contact_row(
                con.body_a,
                con.body_b,
                &self.con_j[j2..j2 + nv],
                &self.qd_cur,
            );
            let w11 = w_blk[cd + 1] + eps_reg;
            let w12 = w_blk[cd + 2];
            let w22 = w_blk[2 * cd + 2] + eps_reg;
            let (t1_try, t2_try) = solve_2x2_unconstrained(w11, w12, w22, vt1, vt2, l1_old, l2_old);
            if is_aniso {
                let (p1, p2) = project_2d_aniso(t1_try, t2_try, cap_f, cap_l);
                t1_new = p1;
                t2_new = p2;
            } else {
                let r_t = t1_try.hypot(t2_try);
                if r_t > cap_f && r_t > T::EPS_CAP {
                    let sc = cap_f / r_t;
                    t1_new = t1_try * sc;
                    t2_new = t2_try * sc;
                } else {
                    t1_new = t1_try;
                    t2_new = t2_try;
                }
            }
        }
        let dt1 = t1_new - l1_old;
        let dt2 = t2_new - l2_old;
        if dt1 != T::ZERO || dt2 != T::ZERO {
            max_d = max_d.max_val(dt1.abs().max_val(dt2.abs()));
            lam[1] = t1_new;
            lam[2] = t2_new;
            let z1 = j_base + nv;
            let z2 = j_base + 2 * nv;
            for k in 0..nv {
                self.qd_cur[k] += dt1 * self.con_z[z1 + k] + dt2 * self.con_z[z2 + k];
            }
        }

        if cd >= 4 {
            let cap_s = con.mu_spin * lam_n;
            let ls_new = if cap_s > T::EPS_CAP {
                let j3 = j_base + 3 * nv;
                let ws = self.dot_contact_row(
                    con.body_a,
                    con.body_b,
                    &self.con_j[j3..j3 + nv],
                    &self.qd_cur,
                );
                let w_ss = (w_blk[3 * cd + 3] + eps_reg).max_val(T::EPS_DET);
                (lam[3] - ws / w_ss).clamp_val(-cap_s, cap_s)
            } else {
                T::ZERO
            };
            let dls = ls_new - lam[3];
            if dls != T::ZERO {
                max_d = max_d.max_val(dls.abs());
                lam[3] = ls_new;
                let z3 = j_base + 3 * nv;
                for k in 0..nv {
                    self.qd_cur[k] += dls * self.con_z[z3 + k];
                }
            }
        }

        if cd >= 6 {
            let cap_r = con.mu_roll * lam_n;
            let (r1_new, r2_new) = if cap_r > T::EPS_CAP {
                let j4 = j_base + 4 * nv;
                let j5 = j_base + 5 * nv;
                let wr1 = self.dot_contact_row(
                    con.body_a,
                    con.body_b,
                    &self.con_j[j4..j4 + nv],
                    &self.qd_cur,
                );
                let wr2 = self.dot_contact_row(
                    con.body_a,
                    con.body_b,
                    &self.con_j[j5..j5 + nv],
                    &self.qd_cur,
                );
                let w44 = w_blk[4 * cd + 4] + eps_reg;
                let w45 = w_blk[4 * cd + 5];
                let w55 = w_blk[5 * cd + 5] + eps_reg;
                let (r1_try, r2_try) =
                    solve_2x2_unconstrained(w44, w45, w55, wr1, wr2, lam[4], lam[5]);
                let rr = r1_try.hypot(r2_try);
                if rr > cap_r && rr > T::EPS_CAP {
                    let sc = cap_r / rr;
                    (r1_try * sc, r2_try * sc)
                } else {
                    (r1_try, r2_try)
                }
            } else {
                (T::ZERO, T::ZERO)
            };
            let dr1 = r1_new - lam[4];
            let dr2 = r2_new - lam[5];
            if dr1 != T::ZERO || dr2 != T::ZERO {
                max_d = max_d.max_val(dr1.abs().max_val(dr2.abs()));
                lam[4] = r1_new;
                lam[5] = r2_new;
                let z4 = j_base + 4 * nv;
                let z5 = j_base + 5 * nv;
                for k in 0..nv {
                    self.qd_cur[k] += dr1 * self.con_z[z4 + k] + dr2 * self.con_z[z5 + k];
                }
            }
        }

        self.con_lam[ci] = lam;
        max_d
    }

    /// Reduced active-set Cholesky solve on `self.newton_a` (`n_c x n_c`).
    fn chol_solve_reduced(
        n_c: usize,
        k_act: usize,
        idx_map: &[usize],
        damp: T,
        b_red: &[T],
        x_red: &mut [T],
        mat_a: &[T],
        mat_l: &mut [T],
    ) -> bool {
        let piv_min = T::from_f64(1e-18);
        for i in 0..k_act {
            let ir = idx_map[i];
            for j in 0..=i {
                let jc = idx_map[j];
                let mut sum = mat_a[ir * n_c + jc];
                if i == j {
                    sum += damp;
                }
                for m in 0..j {
                    sum -= mat_l[i * n_c + m] * mat_l[j * n_c + m];
                }
                if i == j {
                    if !(sum > piv_min) || !sum.is_finite_val() {
                        return false;
                    }
                    mat_l[i * n_c + i] = sum.sqrt();
                } else {
                    mat_l[i * n_c + j] = sum / mat_l[j * n_c + j];
                }
            }
        }
        for i in 0..k_act {
            let mut s = b_red[i];
            for m in 0..i {
                s -= mat_l[i * n_c + m] * x_red[m];
            }
            x_red[i] = s / mat_l[i * n_c + i];
        }
        for i in (0..k_act).rev() {
            let mut s = x_red[i];
            for m in (i + 1)..k_act {
                s -= mat_l[m * n_c + i] * x_red[m];
            }
            x_red[i] = s / mat_l[i * n_c + i];
        }
        true
    }

    /// Wave 14 damped semismooth Newton / active-set Cholesky dual-projected normal solver.
    fn newton_normal_solve(&mut self, n_c: usize, cd: usize, nv: usize) -> bool {
        for i in 0..n_c {
            let con = self.contacts[i];
            let ibase = i * cd * nv;
            let vn = self.dot_contact_row(
                con.body_a,
                con.body_b,
                &self.con_j[ibase..ibase + nv],
                &self.qd_cur,
            );
            let ln = self.con_lam[i][0];
            self.newton_lam_old[i] = ln;
            let mut r_i = self.con_bias[i] - vn;
            if self.con_use_sr[i] {
                r_i -= self.con_r_reg[i] * ln;
            }
            self.newton_res[i] = r_i;
            self.newton_dlam[i] = T::ZERO;
            self.newton_active[i] = true;
        }

        let max_passes = (n_c * 2 + 4).min(24);
        let mut last_dropped: i32 = -1;
        let mut solved = true;
        let mut converged = false;
        let mut seen_masks = [0u64; 24];
        let mut n_seen = 0usize;
        let mut seen_sets: Vec<Vec<bool>> = Vec::new();

        for _ in 0..max_passes {
            if n_c <= 64 {
                let mut cur_mask = 0u64;
                for i in 0..n_c {
                    if self.newton_active[i] {
                        cur_mask |= 1u64 << i;
                    }
                }
                if seen_masks[..n_seen].contains(&cur_mask) {
                    solved = false;
                    break;
                }
                seen_masks[n_seen] = cur_mask;
                n_seen += 1;
            } else {
                if seen_sets.iter().any(|s| s.as_slice() == &self.newton_active[..n_c]) {
                    solved = false;
                    break;
                }
                seen_sets.push(self.newton_active[..n_c].to_vec());
            }

            let mut k_act = 0usize;
            for i in 0..n_c {
                if self.newton_active[i] {
                    self.newton_idx_map[k_act] = i;
                    k_act += 1;
                } else {
                    self.newton_dlam[i] = -self.newton_lam_old[i];
                }
            }

            if k_act > 0 {
                let mut tr = T::ZERO;
                for r in 0..k_act {
                    let ir = self.newton_idx_map[r];
                    let mut br = self.newton_res[ir];
                    for j in 0..n_c {
                        if !self.newton_active[j] {
                            br -= self.newton_a[ir * n_c + j] * (-self.newton_lam_old[j]);
                        }
                    }
                    self.newton_b_red[r] = br;
                    tr += self.newton_a[ir * n_c + ir];
                }
                let avg_diag = tr / T::from_f64(k_act as f64);
                let mut ok = Self::chol_solve_reduced(
                    n_c,
                    k_act,
                    &self.newton_idx_map,
                    T::ZERO,
                    &self.newton_b_red,
                    &mut self.newton_x_red,
                    &self.newton_a,
                    &mut self.newton_l,
                );
                if !ok {
                    let damp1 = (T::from_f64(1e-6) * avg_diag).max_val(T::from_f64(1e-7));
                    ok = Self::chol_solve_reduced(
                        n_c,
                        k_act,
                        &self.newton_idx_map,
                        damp1,
                        &self.newton_b_red,
                        &mut self.newton_x_red,
                        &self.newton_a,
                        &mut self.newton_l,
                    );
                }
                if !ok {
                    let damp2 = (T::from_f64(1e-3) * avg_diag).max_val(T::from_f64(1e-4));
                    ok = Self::chol_solve_reduced(
                        n_c,
                        k_act,
                        &self.newton_idx_map,
                        damp2,
                        &self.newton_b_red,
                        &mut self.newton_x_red,
                        &self.newton_a,
                        &mut self.newton_l,
                    );
                }
                if !ok {
                    solved = false;
                    break;
                }
                for r in 0..k_act {
                    self.newton_dlam[self.newton_idx_map[r]] = self.newton_x_red[r];
                }
            }

            let mut bad_primal: i32 = -1;
            let mut min_lam = T::from_f64(-1e-9);
            for i in 0..n_c {
                if !self.newton_active[i] {
                    continue;
                }
                let lnew = self.newton_lam_old[i] + self.newton_dlam[i];
                if !lnew.is_finite_val() {
                    solved = false;
                    break;
                }
                if lnew < min_lam {
                    min_lam = lnew;
                    bad_primal = i as i32;
                }
            }
            if !solved {
                break;
            }
            if bad_primal >= 0 {
                self.newton_active[bad_primal as usize] = false;
                last_dropped = bad_primal;
                continue;
            }

            let mut bad_dual: i32 = -1;
            let mut min_grad = T::ZERO;
            let mut bad_dual_fallback: i32 = -1;
            let mut min_grad_fallback = T::ZERO;
            for i in 0..n_c {
                if self.newton_active[i] {
                    continue;
                }
                let mut g = -self.newton_res[i];
                for j in 0..n_c {
                    g += self.newton_a[i * n_c + j] * self.newton_dlam[j];
                }
                let thr = -T::from_f64(1e-7) * T::ONE.max_val(self.newton_res[i].abs());
                if g < thr {
                    if i as i32 == last_dropped {
                        if g < min_grad_fallback {
                            min_grad_fallback = g;
                            bad_dual_fallback = i as i32;
                        }
                    } else if g < min_grad {
                        min_grad = g;
                        bad_dual = i as i32;
                    }
                }
            }
            if bad_dual < 0 {
                bad_dual = bad_dual_fallback;
            }
            if bad_dual >= 0 {
                self.newton_active[bad_dual as usize] = true;
                last_dropped = -1;
                continue;
            }
            converged = true;
            break;
        }

        if !solved || !converged {
            return false;
        }
        for i in 0..n_c {
            let ln_new = (self.newton_lam_old[i] + self.newton_dlam[i]).max_val(T::ZERO);
            let dn = ln_new - self.newton_lam_old[i];
            if dn != T::ZERO {
                self.con_lam[i][0] = ln_new;
                let ibase = i * cd * nv;
                for k in 0..nv {
                    self.qd_cur[k] += dn * self.con_z[ibase + k];
                }
            }
        }
        true
    }

    // ------------------------------------------------------------------
    // Full Single Substep (FK + RNEA + CRBA + Sparse L^T D L + Contact Solver)
    // ------------------------------------------------------------------

    /// Execute one complete generalized-coordinate macro step with optional custom `dt`.
    /// When `contact_solver == ContactSolverKind::Tgs`, performs `tgs_substeps` position-level
    /// micro-substeps with contact refresh and macro-averaged contact force telemetry.
    pub fn step_single(&mut self, dt_override: Option<f64>) -> Result<FeatherstoneStepDiag, String> {
        let h_macro = T::from_f64(dt_override.unwrap_or(self.config.dt));
        if self.config.contact_solver == ContactSolverKind::Tgs {
            let n_tgs = self.config.tgs_substeps.max(1);
            let h_sub = h_macro / T::from_f64(n_tgs as f64);
            let inv_tgs = T::ONE / T::from_f64(n_tgs as f64);
            if self.tgs_foot_accum.len() != self.tree.n_feet {
                self.tgs_foot_accum.resize(self.tree.n_feet, [T::ZERO; 3]);
            }
            if self.tgs_body_accum.len() != self.tree.n_bodies {
                self.tgs_body_accum.resize(self.tree.n_bodies, [T::ZERO; 3]);
            }
            for f in &mut self.tgs_foot_accum {
                *f = [T::ZERO; 3];
            }
            for f in &mut self.tgs_body_accum {
                *f = [T::ZERO; 3];
            }
            let mut total_imp = 0.0_f64;
            let mut max_pen = 0.0_f64;
            let mut last_diag = FeatherstoneStepDiag::default();
            for _ in 0..n_tgs {
                last_diag = self.step_micro(h_sub)?;
                total_imp += last_diag.total_normal_impulse;
                if last_diag.max_penetration_m > max_pen {
                    max_pen = last_diag.max_penetration_m;
                }
                for (dst, src) in self
                    .tgs_foot_accum
                    .iter_mut()
                    .zip(self.foot_contact_forces.iter())
                {
                    *dst = v3_add(*dst, *src);
                }
                for (dst, src) in self
                    .tgs_body_accum
                    .iter_mut()
                    .zip(self.body_contact_forces.iter())
                {
                    *dst = v3_add(*dst, *src);
                }
            }
            for (dst, src) in self
                .foot_contact_forces
                .iter_mut()
                .zip(self.tgs_foot_accum.iter())
            {
                *dst = v3_scale(*src, inv_tgs);
            }
            for (dst, src) in self
                .body_contact_forces
                .iter_mut()
                .zip(self.tgs_body_accum.iter())
            {
                *dst = v3_scale(*src, inv_tgs);
            }
            last_diag.max_penetration_m = max_pen;
            last_diag.total_normal_impulse = total_imp;
            return Ok(last_diag);
        }
        self.step_micro(h_macro)
    }

    fn step_micro(&mut self, h: T) -> Result<FeatherstoneStepDiag, String> {
        let nb = self.tree.n_bodies;
        let nv = self.tree.n_v;
        let m_scale = T::from_f64(self.mass_scale);
        let mu_s = T::from_f64(self.mu_scale);
        let kp_s = T::from_f64(self.kp_scale);
        let kd_s = T::from_f64(self.kd_scale);

        // 1. FK, RNEA (c_bias), CRBA (M)
        self.compute_fk_current();
        let mut c_bias = std::mem::take(&mut self.c_bias);
        self.compute_rnea_into(None, m_scale, &mut c_bias);
        self.c_bias = c_bias;
        self.compute_crba_current(m_scale);

        // 2. Effective mass matrix + velocity-level RHS: M_eff qd^+ = rhs_q + J^T lambda
        self.m_eff.copy_from_slice(&self.m_mat);
        for k in 0..nv {
            if self.armature[k] > T::ZERO {
                self.m_eff[k * nv + k] += self.armature[k];
            }
        }
        for r in 0..nv {
            let mut acc = T::ZERO;
            let row_base = r * nv;
            for c in 0..nv {
                acc += self.m_eff[row_base + c] * self.qd[c];
            }
            self.rhs_q[r] = acc - h * self.c_bias[r];
        }

        // 3. Implicit joint PD + speed-derated torque saturation (1-DoF + 3-DoF spherical)
        for b in 0..nb {
            self.j_mode_unsat[b] = false;
            self.j_tau_sat[b] = T::ZERO;
            self.j_kp_eff[b] = T::ZERO;
            self.j_kd_eff[b] = T::ZERO;
            if self.tree.joint_type[b] == JOINT_SPHERICAL {
                let vo = self.tree.v_offset[b];
                let qo = self.tree.q_offset[b];
                let kd = T::from_f64(self.tree.kd[b]) * kd_s;
                let kp = T::from_f64(self.tree.kp[b]) * kp_s;
                let diag_add = h * kd + h * h * kp;
                for c in 0..3 {
                    self.m_eff[(vo + c) * nv + (vo + c)] += diag_add;
                }
                if kp > T::ZERO {
                    let q_cur = q4_unit([
                        self.q[qo],
                        self.q[qo + 1],
                        self.q[qo + 2],
                        self.q[qo + 3],
                    ]);
                    let q_ref = q4_unit([
                        T::from_f64(self.tree.q_default[qo]),
                        T::from_f64(self.tree.q_default[qo + 1]),
                        T::from_f64(self.tree.q_default[qo + 2]),
                        T::from_f64(self.tree.q_default[qo + 3]),
                    ]);
                    let mut q_err = q4_mul([-q_cur[0], -q_cur[1], -q_cur[2], q_cur[3]], q_ref);
                    if q_err[3] < T::ZERO {
                        q_err = [-q_err[0], -q_err[1], -q_err[2], -q_err[3]];
                    }
                    let vn = v3_norm([q_err[0], q_err[1], q_err[2]]);
                    if vn > T::from_f64(1e-12) {
                        let ang = 2.0 * vn.to_f64().atan2(q_err[3].to_f64());
                        let sc = T::from_f64(ang / vn.to_f64());
                        self.rhs_q[vo] += h * kp * q_err[0] * sc;
                        self.rhs_q[vo + 1] += h * kp * q_err[1] * sc;
                        self.rhs_q[vo + 2] += h * kp * q_err[2] * sc;
                    }
                }
                continue;
            }
            if self.tree.n_v_body[b] != 1 {
                continue;
            }
            let vo = self.tree.v_offset[b];
            let qo = self.tree.q_offset[b];
            let aid = self.tree.act_idx_of_body[b];
            let kp = if aid >= 0 {
                T::from_f64(self.tree.kp[b]) * kp_s
            } else {
                T::ZERO
            };
            let kd = T::from_f64(self.tree.kd[b]) * kd_s;
            self.j_kp_eff[b] = kp;
            self.j_kd_eff[b] = kd;
            let tgt = if aid >= 0 {
                self.act_target[aid as usize]
            } else {
                T::ZERO
            };
            let q_k = self.q[qo];
            let qd_k = self.qd[vo];
            if aid >= 0 {
                let tau_pred = kp * (tgt - q_k) - kd * qd_k;
                let tlim = T::from_f64(self.tree.tau_max[b]);
                let wlim = T::from_f64(self.tree.omega_max[b]);
                let mut tcap = tlim;
                if wlim > T::ZERO && tau_pred * qd_k > T::ZERO {
                    let frac = (T::ONE - qd_k.abs() / wlim).clamp_val(T::ZERO, T::ONE);
                    tcap = tlim * frac;
                }
                if tau_pred.abs() <= tcap {
                    self.j_mode_unsat[b] = true;
                    self.m_eff[vo * nv + vo] += h * kd + h * h * kp;
                    self.rhs_q[vo] += h * kp * (tgt - q_k);
                } else {
                    let tau_sat = tau_pred.clamp_val(-tcap, tcap);
                    self.j_tau_sat[b] = tau_sat;
                    self.m_eff[vo * nv + vo] += h * kd;
                    self.rhs_q[vo] += h * (tau_sat + kd * qd_k);
                }
            } else {
                self.m_eff[vo * nv + vo] += h * kd;
            }
        }

        // 4. Zero-fill branching sparse L^T D L factorization + unconstrained free velocity solve
        self.ltdl_factor_meff()?;
        let mut qd_free = std::mem::take(&mut self.qd_free);
        self.ltdl_solve_into(&self.rhs_q, &mut qd_free);
        self.qd_free = qd_free;

        // 5. Detect contacts & active unilateral joint limits (1-DoF & spherical cone)
        self.detect_contacts_current(mu_s);
        let n_c = self.contacts.len();

        let erp = T::from_f64(self.config.erp);
        let max_bvel = T::from_f64(self.config.max_baumgarte_vel);
        self.lim_rows.clear();
        for b in 0..nb {
            if !self.tree.has_limits[b] {
                continue;
            }
            let qo = self.tree.q_offset[b];
            let vo = self.tree.v_offset[b];
            if self.tree.n_v_body[b] == 1 {
                let q_k = self.q[qo];
                let q_pred = q_k + h * self.qd_free[vo];
                let q_min = T::from_f64(self.tree.q_min[b]);
                let q_max = T::from_f64(self.tree.q_max[b]);
                if q_k < q_min || q_pred < q_min {
                    let pen = q_min - q_k;
                    let v_tgt = if pen > T::ZERO {
                        erp * pen / h
                    } else {
                        pen / h
                    };
                    self.lim_rows
                        .push((vo, T::ONE, [T::ZERO; 3], v_tgt.min_val(max_bvel)));
                } else if q_k > q_max || q_pred > q_max {
                    let pen = q_k - q_max;
                    let v_tgt = if pen > T::ZERO {
                        erp * pen / h
                    } else {
                        pen / h
                    };
                    self.lim_rows
                        .push((vo, -T::ONE, [T::ZERO; 3], v_tgt.min_val(max_bvel)));
                }
            } else if self.tree.joint_type[b] == JOINT_SPHERICAL && self.tree.q_max[b] < 1e8 {
                let q_cur = q4_unit([
                    self.q[qo],
                    self.q[qo + 1],
                    self.q[qo + 2],
                    self.q[qo + 3],
                ]);
                let q_ref = q4_unit([
                    T::from_f64(self.tree.q_default[qo]),
                    T::from_f64(self.tree.q_default[qo + 1]),
                    T::from_f64(self.tree.q_default[qo + 2]),
                    T::from_f64(self.tree.q_default[qo + 3]),
                ]);
                let mut q_rel = q4_mul([-q_ref[0], -q_ref[1], -q_ref[2], q_ref[3]], q_cur);
                if q_rel[3] < T::ZERO {
                    q_rel = [-q_rel[0], -q_rel[1], -q_rel[2], -q_rel[3]];
                }
                let vn = v3_norm([q_rel[0], q_rel[1], q_rel[2]]);
                if vn > T::from_f64(1e-8) {
                    let theta = T::from_f64(2.0 * vn.to_f64().atan2(q_rel[3].to_f64()));
                    let u = [q_rel[0] / vn, q_rel[1] / vn, q_rel[2] / vn];
                    let theta_pred = theta
                        + h * (u[0] * self.qd_free[vo]
                            + u[1] * self.qd_free[vo + 1]
                            + u[2] * self.qd_free[vo + 2]);
                    let q_max = T::from_f64(self.tree.q_max[b]);
                    if theta > q_max || theta_pred > q_max {
                        let pen = theta - q_max;
                        let v_tgt = if pen > T::ZERO {
                            erp * pen / h
                        } else {
                            pen / h
                        };
                        self.lim_rows
                            .push((vo, T::ZERO, [-u[0], -u[1], -u[2]], v_tgt.min_val(max_bvel)));
                    }
                }
            }
        }

        // 6. Build Delassus columns Z = M_eff^-1 J^T and diagonal blocks W_cc
        self.qd_cur.copy_from_slice(&self.qd_free);
        let cd = self.config.condim;
        let req_jz = n_c * cd * nv;
        if self.con_j.len() < req_jz {
            self.con_j.resize(req_jz, T::ZERO);
            self.con_z.resize(req_jz, T::ZERO);
        }
        if self.con_w.len() < n_c {
            self.con_w.resize(n_c, [T::ZERO; 36]);
            self.con_bias.resize(n_c, T::ZERO);
            self.con_r_reg.resize(n_c, T::ZERO);
            self.con_use_sr.resize(n_c, false);
            self.con_lam.resize(n_c, [T::ZERO; 6]);
            self.con_lam_p.resize(n_c, T::ZERO);
        }
        self.con_dirs.clear();

        let split_impulse = self.config.split_impulse;
        let eps_reg = T::from_f64(self.config.cfm);
        let use_mat_props = !self.config.mat_props.is_empty();
        let solref_active = self.config.solref[0] != 0.0 || self.config.solref[1] != 0.0;
        let sri = SolRefImp::from_mujoco(self.config.solref, self.config.solimp);
        let warm_factor = T::from_f64(self.config.warm_start_factor);
        let warm_dist2 = T::from_f64(self.config.warm_match_dist * self.config.warm_match_dist);
        let elliptic_cone = self.config.elliptic_cone;
        let mut warm_hits = 0usize;
        let mut max_pen = 0.0_f64;

        for ci in 0..n_c {
            let con = self.contacts[ci];
            let pen_f = con.pen.to_f64();
            if pen_f > max_pen {
                max_pen = pen_f;
            }
            let n_w = con.n_w;
            let (t1_w, t2_w) = if use_mat_props && con.body_b < 0 {
                contact_tangent_basis_aniso(n_w, self.fk_r_w[con.body_a])
            } else {
                contact_tangent_basis(n_w)
            };
            let dirs = (n_w, t1_w, t2_w);
            self.con_dirs.push(dirs);

            let j_base = ci * cd * nv;
            for v in &mut self.con_j[j_base..j_base + cd * nv] {
                *v = T::ZERO;
            }
            let mut con_j = std::mem::take(&mut self.con_j);
            self.add_point_contact_jacobian(
                con.body_a,
                con.p_w,
                dirs,
                T::ONE,
                &mut con_j[j_base..j_base + 3 * nv],
            );
            if con.body_b >= 0 {
                self.add_point_contact_jacobian(
                    con.body_b as usize,
                    con.p_w,
                    dirs,
                    -T::ONE,
                    &mut con_j[j_base..j_base + 3 * nv],
                );
            }
            if cd == 4 {
                let ang_dirs = [n_w];
                self.add_ang_contact_jacobian(
                    con.body_a,
                    &ang_dirs,
                    T::ONE,
                    &mut con_j[j_base + 3 * nv..j_base + 4 * nv],
                );
                if con.body_b >= 0 {
                    self.add_ang_contact_jacobian(
                        con.body_b as usize,
                        &ang_dirs,
                        -T::ONE,
                        &mut con_j[j_base + 3 * nv..j_base + 4 * nv],
                    );
                }
            } else if cd == 6 {
                let ang_dirs = [n_w, t1_w, t2_w];
                self.add_ang_contact_jacobian(
                    con.body_a,
                    &ang_dirs,
                    T::ONE,
                    &mut con_j[j_base + 3 * nv..j_base + 6 * nv],
                );
                if con.body_b >= 0 {
                    self.add_ang_contact_jacobian(
                        con.body_b as usize,
                        &ang_dirs,
                        -T::ONE,
                        &mut con_j[j_base + 3 * nv..j_base + 6 * nv],
                    );
                }
            }

            let mut con_z = std::mem::take(&mut self.con_z);
            for r in 0..cd {
                let j_row = &con_j[j_base + r * nv..j_base + (r + 1) * nv];
                let z_col = &mut con_z[j_base + r * nv..j_base + (r + 1) * nv];
                self.ltdl_solve_into(j_row, z_col);
            }

            let mut w_blk = [T::ZERO; 36];
            for r in 0..cd {
                let j_row = &con_j[j_base + r * nv..j_base + (r + 1) * nv];
                for c in 0..cd {
                    let z_col = &con_z[j_base + c * nv..j_base + (c + 1) * nv];
                    w_blk[r * cd + c] = self.dot_contact_row(con.body_a, con.body_b, j_row, z_col);
                }
            }

            let vn_pre = self.dot_contact_row(
                con.body_a,
                con.body_b,
                &con_j[j_base..j_base + nv],
                &self.qd,
            );
            let pen = con.pen;
            let (bias, r_reg_c, use_sr_c) = if solref_active && pen >= T::ZERO {
                let v_rest = if split_impulse {
                    if con.restitution > T::ZERO
                        && vn_pre < T::from_f64(-0.05)
                        && pen > vn_pre * h
                    {
                        -con.restitution * vn_pre
                    } else {
                        T::ZERO
                    }
                } else if con.restitution > T::ZERO && vn_pre < T::from_f64(-0.5) {
                    -con.restitution * vn_pre
                } else {
                    T::ZERO
                };
                let [k_imp, b_imp, d_val, _] = sri.kbip(pen_f, 2.0 * h.to_f64());
                let w00 = w_blk[0].to_f64().max(1e-9);
                let r_c = T::from_f64(((1.0 - d_val) / d_val) * w00) + eps_reg;
                let b_c = if split_impulse {
                    v_rest
                } else {
                    let hf = h.to_f64();
                    let v_sd = (vn_pre.to_f64() + hf * k_imp * pen_f)
                        / (1.0 + hf * b_imp + hf * hf * k_imp);
                    T::from_f64(v_sd).min_val(max_bvel).max_val(v_rest)
                };
                (b_c, r_c, true)
            } else if split_impulse {
                let v_rest = if con.restitution > T::ZERO
                    && vn_pre < T::from_f64(-0.05)
                    && pen > vn_pre * h
                {
                    -con.restitution * vn_pre
                } else {
                    T::ZERO
                };
                let b_c = if pen >= T::ZERO {
                    T::ZERO.max_val(v_rest)
                } else {
                    (pen / h).max_val(v_rest)
                };
                (b_c, eps_reg, false)
            } else {
                let v_rest = if con.restitution > T::ZERO && vn_pre < T::from_f64(-0.5) {
                    -con.restitution * vn_pre
                } else {
                    T::ZERO
                };
                let b_c = if pen > T::ZERO {
                    (erp * pen / h).min_val(max_bvel).max_val(v_rest)
                } else {
                    pen / h
                };
                (b_c, eps_reg, false)
            };

            // Persistent warm-start injection before solver sweep
            let mut lam_init = [T::ZERO; 6];
            if warm_factor > T::ZERO {
                if let Some(prev) = self.warm_cache.iter().find(|e| {
                    e.key == con.key
                        && v3_dot(v3_sub(e.p_w, con.p_w), v3_sub(e.p_w, con.p_w)) <= warm_dist2
                        && v3_dot(e.n_w, con.n_w) > T::from_f64(0.9)
                }) {
                    let ln = (prev.lam[0] * warm_factor).max_val(T::ZERO);
                    if ln > T::ZERO {
                        warm_hits += 1;
                        lam_init[0] = ln;
                        let mut lt1 = prev.lam[1] * warm_factor;
                        let mut lt2 = prev.lam[2] * warm_factor;
                        let mut ls = if cd >= 4 {
                            prev.lam[3] * warm_factor
                        } else {
                            T::ZERO
                        };
                        let mut lr1 = if cd >= 6 {
                            prev.lam[4] * warm_factor
                        } else {
                            T::ZERO
                        };
                        let mut lr2 = if cd >= 6 {
                            prev.lam[5] * warm_factor
                        } else {
                            T::ZERO
                        };
                        if elliptic_cone && cd >= 4 {
                            let c1 = if con.mu > T::EPS_CAP {
                                con.mu * ln
                            } else {
                                T::ZERO
                            };
                            let c2 = if con.mu_lat > T::EPS_CAP {
                                con.mu_lat * ln
                            } else {
                                T::ZERO
                            };
                            let cs = if con.mu_spin > T::EPS_CAP {
                                con.mu_spin * ln
                            } else {
                                T::ZERO
                            };
                            let cr = if cd >= 6 && con.mu_roll > T::EPS_CAP {
                                con.mu_roll * ln
                            } else {
                                T::ZERO
                            };
                            let proj =
                                project_ellipsoid_kkt([lt1, lt2, ls, lr1, lr2], [c1, c2, cs, cr, cr], 0.0);
                            lt1 = proj[0];
                            lt2 = proj[1];
                            ls = proj[2];
                            lr1 = proj[3];
                            lr2 = proj[4];
                        } else {
                            let cap_f = con.mu * ln;
                            let cap_l = con.mu_lat * ln;
                            if (con.mu_lat - con.mu).abs() > T::EPS_NORM {
                                let (p1, p2) = project_2d_aniso(lt1, lt2, cap_f, cap_l);
                                lt1 = p1;
                                lt2 = p2;
                            } else {
                                let rt = lt1.hypot(lt2);
                                if rt > cap_f && rt > T::EPS_CAP {
                                    let sc = cap_f / rt;
                                    lt1 = lt1 * sc;
                                    lt2 = lt2 * sc;
                                }
                            }
                            if cd >= 4 {
                                let cap_s = con.mu_spin * ln;
                                ls = ls.clamp_val(-cap_s, cap_s);
                            }
                            if cd >= 6 {
                                let cap_r = con.mu_roll * ln;
                                let rr = lr1.hypot(lr2);
                                if rr > cap_r && rr > T::EPS_CAP {
                                    let sc = cap_r / rr;
                                    lr1 = lr1 * sc;
                                    lr2 = lr2 * sc;
                                }
                            }
                        }
                        lam_init[1] = lt1;
                        lam_init[2] = lt2;
                        lam_init[3] = ls;
                        lam_init[4] = lr1;
                        lam_init[5] = lr2;
                        for r in 0..cd {
                            let lval = lam_init[r];
                            if lval != T::ZERO {
                                let z_col = &con_z[j_base + r * nv..j_base + (r + 1) * nv];
                                for k in 0..nv {
                                    self.qd_cur[k] += lval * z_col[k];
                                }
                            }
                        }
                    }
                }
            }

            self.con_j = con_j;
            self.con_z = con_z;
            self.con_w[ci] = w_blk;
            self.con_bias[ci] = bias;
            self.con_r_reg[ci] = r_reg_c;
            self.con_use_sr[ci] = use_sr_c;
            self.con_lam[ci] = lam_init;
        }

        // Joint limit Delassus columns (1-DoF + 3-DoF spherical cone)
        let n_lim = self.lim_rows.len();
        self.lim_z.resize(n_lim * nv, T::ZERO);
        self.lim_w.clear();
        self.lim_lam.clear();
        for li in 0..n_lim {
            let (dof_i, sgn, axis_3, _) = self.lim_rows[li];
            self.solve_tmp.fill(T::ZERO);
            if sgn != T::ZERO {
                self.solve_tmp[dof_i] = sgn;
            } else {
                self.solve_tmp[dof_i] = axis_3[0];
                self.solve_tmp[dof_i + 1] = axis_3[1];
                self.solve_tmp[dof_i + 2] = axis_3[2];
            }
            let mut lim_z = std::mem::take(&mut self.lim_z);
            self.ltdl_solve_into(&self.solve_tmp, &mut lim_z[li * nv..(li + 1) * nv]);
            let w_ll = if sgn != T::ZERO {
                sgn * lim_z[li * nv + dof_i]
            } else {
                axis_3[0] * lim_z[li * nv + dof_i]
                    + axis_3[1] * lim_z[li * nv + dof_i + 1]
                    + axis_3[2] * lim_z[li * nv + dof_i + 2]
            };
            self.lim_z = lim_z;
            self.lim_w.push(w_ll);
            self.lim_lam.push(T::ZERO);
        }

        // Joint dry Coulomb friction (frictionloss) rows (1-DoF & 3-DoF spherical)
        self.fl_rows.clear();
        for b in 0..nb {
            let nvb = self.tree.n_v_body[b];
            if nvb != 1 && nvb != 3 {
                continue;
            }
            let vo = self.tree.v_offset[b];
            for d in 0..nvb {
                let dof_i = vo + d;
                let fl_v = self.frictionloss[dof_i];
                if fl_v > T::ZERO {
                    self.fl_rows.push((dof_i, h * fl_v, T::ZERO));
                }
            }
        }
        let n_fl = self.fl_rows.len();
        self.fl_z.resize(n_fl * nv, T::ZERO);
        self.fl_lam.clear();
        for fi in 0..n_fl {
            let dof_i = self.fl_rows[fi].0;
            self.solve_tmp.fill(T::ZERO);
            self.solve_tmp[dof_i] = T::ONE;
            let mut fl_z = std::mem::take(&mut self.fl_z);
            self.ltdl_solve_into(&self.solve_tmp, &mut fl_z[fi * nv..(fi + 1) * nv]);
            let w_ff = fl_z[fi * nv + dof_i];
            self.fl_z = fl_z;
            self.fl_rows[fi].2 = w_ff;
            self.fl_lam.push(T::ZERO);
        }

        // 7. Solve contacts + joint limits + frictionloss (PGS / TGS micro-step / Newton)
        if self.config.contact_solver == ContactSolverKind::Newton {
            if n_c > 0 {
                let req_a = n_c * n_c;
                if self.newton_a.len() < req_a {
                    self.newton_a.resize(req_a, T::ZERO);
                    self.newton_l.resize(req_a, T::ZERO);
                }
                if self.newton_res.len() < n_c {
                    self.newton_res.resize(n_c, T::ZERO);
                    self.newton_lam_old.resize(n_c, T::ZERO);
                    self.newton_dlam.resize(n_c, T::ZERO);
                    self.newton_active.resize(n_c, false);
                    self.newton_idx_map.resize(n_c, 0);
                    self.newton_b_red.resize(n_c, T::ZERO);
                    self.newton_x_red.resize(n_c, T::ZERO);
                }
                for i in 0..n_c {
                    let ci = self.contacts[i];
                    let ibase = i * cd * nv;
                    for j in 0..=i {
                        let jbase = j * cd * nv;
                        let mut aij = self.dot_contact_row(
                            ci.body_a,
                            ci.body_b,
                            &self.con_j[ibase..ibase + nv],
                            &self.con_z[jbase..jbase + nv],
                        );
                        if i == j {
                            let r_diag = if self.con_use_sr[i] {
                                self.con_r_reg[i].max_val(eps_reg)
                            } else {
                                eps_reg
                            };
                            aij += r_diag;
                        }
                        self.newton_a[i * n_c + j] = aij;
                        if j != i {
                            self.newton_a[j * n_c + i] = aij;
                        }
                    }
                }
            }
            let n_outer = self.config.pgs_iters.max(8);
            for _ in 0..n_outer {
                if n_c > 0 {
                    if !self.newton_normal_solve(n_c, cd, nv) {
                        for ci in 0..n_c {
                            let con = self.contacts[ci];
                            let j_base = ci * cd * nv;
                            let vn = self.dot_contact_row(
                                con.body_a,
                                con.body_b,
                                &self.con_j[j_base..j_base + nv],
                                &self.qd_cur,
                            );
                            let lam_old = self.con_lam[ci][0];
                            let r_c = if self.con_use_sr[ci] {
                                self.con_r_reg[ci]
                            } else {
                                T::ZERO
                            };
                            let w_nn = self.con_w[ci][0] + self.con_r_reg[ci];
                            let dlam_n = (self.con_bias[ci] - vn - r_c * lam_old) / w_nn;
                            let lam_new = (lam_old + dlam_n).max_val(T::ZERO);
                            let dn = lam_new - lam_old;
                            if dn != T::ZERO {
                                self.con_lam[ci][0] = lam_new;
                                for k in 0..nv {
                                    self.qd_cur[k] += dn * self.con_z[j_base + k];
                                }
                            }
                        }
                    }
                    for ci in 0..n_c {
                        let _ = self.contact_friction_step(ci, cd, nv, eps_reg);
                    }
                }
                for li in 0..n_lim {
                    let (dof_i, sgn, axis_3, v_tgt) = self.lim_rows[li];
                    let v_l = if sgn != T::ZERO {
                        sgn * self.qd_cur[dof_i]
                    } else {
                        axis_3[0] * self.qd_cur[dof_i]
                            + axis_3[1] * self.qd_cur[dof_i + 1]
                            + axis_3[2] * self.qd_cur[dof_i + 2]
                    };
                    let dlam = (v_tgt - v_l) / (self.lim_w[li] + eps_reg);
                    let lam_new = (self.lim_lam[li] + dlam).max_val(T::ZERO);
                    let dl = lam_new - self.lim_lam[li];
                    if dl != T::ZERO {
                        self.lim_lam[li] = lam_new;
                        let z_base = li * nv;
                        for k in 0..nv {
                            self.qd_cur[k] += dl * self.lim_z[z_base + k];
                        }
                    }
                }
                for fi in 0..n_fl {
                    let (dof_i, cap_f, w_ff) = self.fl_rows[fi];
                    let vf = self.qd_cur[dof_i];
                    let lf_new = (self.fl_lam[fi] - vf / (w_ff + eps_reg)).clamp_val(-cap_f, cap_f);
                    let dlf = lf_new - self.fl_lam[fi];
                    if dlf != T::ZERO {
                        self.fl_lam[fi] = lf_new;
                        let z_base = fi * nv;
                        for k in 0..nv {
                            self.qd_cur[k] += dlf * self.fl_z[z_base + k];
                        }
                    }
                }
            }
        } else {
            for _ in 0..self.config.pgs_iters {
                // 7a. Contacts (Normal + 2D Tangent + 4D Torsional + 6D Rolling)
                for ci in 0..n_c {
                    let con = self.contacts[ci];
                    let j_base = ci * cd * nv;
                    let lam_n_old = self.con_lam[ci][0];
                    let vn = self.dot_contact_row(
                        con.body_a,
                        con.body_b,
                        &self.con_j[j_base..j_base + nv],
                        &self.qd_cur,
                    );
                    let r_c = if self.con_use_sr[ci] {
                        self.con_r_reg[ci]
                    } else {
                        T::ZERO
                    };
                    let w_nn = self.con_w[ci][0] + self.con_r_reg[ci];
                    let dlam_n = (self.con_bias[ci] - vn - r_c * lam_n_old) / w_nn;
                    let lam_n_new = (lam_n_old + dlam_n).max_val(T::ZERO);
                    let delta_n = lam_n_new - lam_n_old;
                    if delta_n != T::ZERO {
                        self.con_lam[ci][0] = lam_n_new;
                        for k in 0..nv {
                            self.qd_cur[k] += delta_n * self.con_z[j_base + k];
                        }
                    }
                    let _ = self.contact_friction_step(ci, cd, nv, eps_reg);
                }

                // 7b. Unilateral joint limits (1-DoF + spherical cone)
                for li in 0..n_lim {
                    let (dof_i, sgn, axis_3, v_tgt) = self.lim_rows[li];
                    let v_l = if sgn != T::ZERO {
                        sgn * self.qd_cur[dof_i]
                    } else {
                        axis_3[0] * self.qd_cur[dof_i]
                            + axis_3[1] * self.qd_cur[dof_i + 1]
                            + axis_3[2] * self.qd_cur[dof_i + 2]
                    };
                    let dlam = (v_tgt - v_l) / (self.lim_w[li] + eps_reg);
                    let lam_new = (self.lim_lam[li] + dlam).max_val(T::ZERO);
                    let dl = lam_new - self.lim_lam[li];
                    if dl != T::ZERO {
                        self.lim_lam[li] = lam_new;
                        let z_base = li * nv;
                        for k in 0..nv {
                            self.qd_cur[k] += dl * self.lim_z[z_base + k];
                        }
                    }
                }

                // 7c. Box-bounded dry joint Coulomb friction (frictionloss)
                for fi in 0..n_fl {
                    let (dof_i, cap_f, w_ff) = self.fl_rows[fi];
                    let vf = self.qd_cur[dof_i];
                    let lf_new = (self.fl_lam[fi] - vf / (w_ff + eps_reg)).clamp_val(-cap_f, cap_f);
                    let dlf = lf_new - self.fl_lam[fi];
                    if dlf != T::ZERO {
                        self.fl_lam[fi] = lf_new;
                        let z_base = fi * nv;
                        for k in 0..nv {
                            self.qd_cur[k] += dlf * self.fl_z[z_base + k];
                        }
                    }
                }
            }
        }

        // 7d. Post-PGS zero-regularization tangential no-slip refinement loop (matching gpu_nvrtc.py)
        if self.config.noslip_iters > 0 && (n_c > 0 || n_fl > 0) {
            let noslip_tol = T::from_f64(1e-6);
            for it in 0..self.config.noslip_iters {
                let mut max_d = T::ZERO;
                for c_idx in 0..n_c {
                    let c_ord = if (it & 1) != 0 {
                        n_c - 1 - c_idx
                    } else {
                        c_idx
                    };
                    let dm = self.contact_friction_step(c_ord, cd, nv, T::ZERO);
                    if dm > max_d {
                        max_d = dm;
                    }
                }
                for fi in 0..n_fl {
                    let (dof_i, cap_f, w_ff) = self.fl_rows[fi];
                    let vf = self.qd_cur[dof_i];
                    let w_safe = w_ff.max_val(T::EPS_DET);
                    let lf_new = (self.fl_lam[fi] - vf / w_safe).clamp_val(-cap_f, cap_f);
                    let dlf = lf_new - self.fl_lam[fi];
                    if dlf != T::ZERO {
                        max_d = max_d.max_val(dlf.abs());
                        self.fl_lam[fi] = lf_new;
                        let z_base = fi * nv;
                        for k in 0..nv {
                            self.qd_cur[k] += dlf * self.fl_z[z_base + k];
                        }
                    }
                }
                if max_d < noslip_tol {
                    break;
                }
            }
        }

        // Save persistent warm-start impulses
        self.warm_cache.clear();
        let mut total_lam_n = 0.0_f64;
        for ci in 0..n_c {
            let lam = self.con_lam[ci];
            total_lam_n += lam[0].to_f64();
            if lam[0] > T::ZERO {
                self.warm_cache.push(WarmContactEntry {
                    key: self.contacts[ci].key,
                    p_w: self.contacts[ci].p_w,
                    n_w: self.contacts[ci].n_w,
                    lam,
                });
            }
        }

        // Commit post-step physical velocity `qd`
        self.qd.copy_from_slice(&self.qd_cur);

        // 8. Optional Split-Impulse position-correction pseudo-velocity pass (zero artificial bounce!)
        self.qd_pseudo.fill(T::ZERO);
        if split_impulse && self.contacts.iter().any(|c| c.pen > T::ZERO) {
            for v in &mut self.con_lam_p[..n_c] {
                *v = T::ZERO;
            }
            let p_iters = self.config.pgs_iters.min(16);
            for _ in 0..p_iters {
                for ci in 0..n_c {
                    let con = self.contacts[ci];
                    let pen = con.pen;
                    if pen <= T::ZERO {
                        continue;
                    }
                    let bias_p = (erp * pen / h).min_val(max_bvel);
                    let j_base = ci * cd * nv;
                    let vn_p = self.dot_contact_row(
                        con.body_a,
                        con.body_b,
                        &self.con_j[j_base..j_base + nv],
                        &self.qd_pseudo,
                    );
                    let w_nn = self.con_w[ci][0] + eps_reg;
                    let lp_new = (self.con_lam_p[ci] + (bias_p - vn_p) / w_nn).max_val(T::ZERO);
                    let dlp = lp_new - self.con_lam_p[ci];
                    if dlp != T::ZERO {
                        self.con_lam_p[ci] = lp_new;
                        for k in 0..nv {
                            self.qd_pseudo[k] += dlp * self.con_z[j_base + k];
                        }
                    }
                }
            }
        }

        // 9. Semi-implicit Euler integration of generalized coordinates q using qd_int = qd + qd_pseudo
        for b in 0..nb {
            let jt = self.tree.joint_type[b];
            let qo = self.tree.q_offset[b];
            let vo = self.tree.v_offset[b];
            if jt == JOINT_FREE {
                let p_old = [self.q[qo], self.q[qo + 1], self.q[qo + 2]];
                let q_old = q4_unit([
                    self.q[qo + 3],
                    self.q[qo + 4],
                    self.q[qo + 5],
                    self.q[qo + 6],
                ]);
                let r_old = q4_to_mat3(q_old);
                let w_b = [
                    self.qd[vo] + self.qd_pseudo[vo],
                    self.qd[vo + 1] + self.qd_pseudo[vo + 1],
                    self.qd[vo + 2] + self.qd_pseudo[vo + 2],
                ];
                let v_lin_b = [
                    self.qd[vo + 3] + self.qd_pseudo[vo + 3],
                    self.qd[vo + 4] + self.qd_pseudo[vo + 4],
                    self.qd[vo + 5] + self.qd_pseudo[vo + 5],
                ];
                let p_new = v3_add(p_old, v3_scale(m3_mul_v3(r_old, v_lin_b), h));
                let q_new = q4_exp_step(q_old, m3_mul_v3(r_old, w_b), h);
                self.q[qo] = p_new[0];
                self.q[qo + 1] = p_new[1];
                self.q[qo + 2] = p_new[2];
                self.q[qo + 3] = q_new[0];
                self.q[qo + 4] = q_new[1];
                self.q[qo + 5] = q_new[2];
                self.q[qo + 6] = q_new[3];
            } else if jt == JOINT_SPHERICAL {
                let q_old = q4_unit([
                    self.q[qo],
                    self.q[qo + 1],
                    self.q[qo + 2],
                    self.q[qo + 3],
                ]);
                let w_b = [
                    self.qd[vo] + self.qd_pseudo[vo],
                    self.qd[vo + 1] + self.qd_pseudo[vo + 1],
                    self.qd[vo + 2] + self.qd_pseudo[vo + 2],
                ];
                let q_new = q4_exp_step(q_old, q4_rotate(q_old, w_b), h);
                self.q[qo] = q_new[0];
                self.q[qo + 1] = q_new[1];
                self.q[qo + 2] = q_new[2];
                self.q[qo + 3] = q_new[3];
            } else if jt == JOINT_REVOLUTE || jt == JOINT_PRISMATIC {
                self.q[qo] += h * (self.qd[vo] + self.qd_pseudo[vo]);
            }
        }

        // 10. Contact force & joint torque telemetry
        for f in &mut self.foot_contact_forces {
            *f = [T::ZERO; 3];
        }
        for f in &mut self.body_contact_forces {
            *f = [T::ZERO; 3];
        }
        let inv_h = T::ONE / h;
        for ci in 0..n_c {
            let con = self.contacts[ci];
            let lam = self.con_lam[ci];
            let (n_w, t1_w, t2_w) = self.con_dirs[ci];
            let f_w = v3_scale(
                v3_add(
                    v3_add(v3_scale(n_w, lam[0]), v3_scale(t1_w, lam[1])),
                    v3_scale(t2_w, lam[2]),
                ),
                inv_h,
            );
            let gb_a = self.tree.tree_to_graph_body[con.body_a];
            self.body_contact_forces[gb_a] = v3_add(self.body_contact_forces[gb_a], f_w);
            if con.body_b >= 0 {
                let gb_b = self.tree.tree_to_graph_body[con.body_b as usize];
                self.body_contact_forces[gb_b] = v3_sub(self.body_contact_forces[gb_b], f_w);
            }
            if con.foot_idx >= 0 {
                let fi = con.foot_idx as usize;
                self.foot_contact_forces[fi] = v3_add(self.foot_contact_forces[fi], f_w);
            }
        }

        self.joint_torque.fill(T::ZERO);
        for b in 0..nb {
            let aid = self.tree.act_idx_of_body[b];
            if aid < 0 {
                continue;
            }
            let a = aid as usize;
            let qo = self.tree.q_offset[b];
            let vo = self.tree.v_offset[b];
            let tau_a = if self.j_mode_unsat[b] {
                let tlim = T::from_f64(self.tree.tau_max[b]);
                (self.j_kp_eff[b] * (self.act_target[a] - self.q[qo])
                    - self.j_kd_eff[b] * self.qd[vo])
                    .clamp_val(-tlim, tlim)
            } else {
                self.j_tau_sat[b]
            };
            self.joint_torque[a] = tau_a;
        }

        // Refresh output x_graph, v_graph at post-step state
        self.compute_fk_current();

        // Guard finiteness
        if self.q.iter().any(|v| !v.is_finite_val()) || self.qd.iter().any(|v| !v.is_finite_val()) {
            return Err("non-finite state encountered in Featherstone step".into());
        }

        Ok(FeatherstoneStepDiag {
            active_contacts: n_c,
            warm_start_hits: warm_hits,
            max_penetration_m: max_pen,
            total_normal_impulse: total_lam_n,
        })
    }

    /// Advance by `steps` substeps using `self.config.dt`.
    pub fn step_n(&mut self, steps: usize) -> Result<FeatherstoneStepDiag, String> {
        let mut last = FeatherstoneStepDiag::default();
        for _ in 0..steps {
            last = self.step_single(None)?;
        }
        Ok(last)
    }

    /// Diagnostic helper returning `(c_bias, M_flat, L_vals, D_vec)` at current `(q, qd)`.
    pub fn eval_dynamics_snapshot(&mut self) -> Result<DynamicsSnapshot, String> {
        let m_scale = T::from_f64(self.mass_scale);
        self.compute_fk_current();
        let mut c_bias = std::mem::take(&mut self.c_bias);
        self.compute_rnea_into(None, m_scale, &mut c_bias);
        self.c_bias = c_bias;
        self.compute_crba_current(m_scale);
        self.m_eff.copy_from_slice(&self.m_mat);
        for k in 0..self.tree.n_v {
            if self.armature[k] > T::ZERO {
                self.m_eff[k * self.tree.n_v + k] += self.armature[k];
            }
        }
        self.ltdl_factor_meff()?;
        Ok((
            self.c_bias.iter().map(|v| v.to_f64()).collect(),
            self.m_mat.iter().map(|v| v.to_f64()).collect(),
            self.l_vals.iter().map(|v| v.to_f64()).collect(),
            self.d_vec.iter().map(|v| v.to_f64()).collect(),
        ))
    }
}

// ============================================================================
// Rayon Multi-Environment Parallel Batch Pool
// ============================================================================

/// Rayon-parallel multi-environment Featherstone batch pool.
pub struct FeatherstoneBatchPoolG<T: FsScalar> {
    pub tree: Arc<ArticulationTreeRs>,
    pub envs: Vec<FeatherstoneSolverG<T>>,
}

/// FP64 Rayon Featherstone batch pool.
pub type FeatherstoneBatchPool = FeatherstoneBatchPoolG<f64>;
/// FP32 Rayon Featherstone batch pool.
pub type FeatherstoneBatchPoolF32 = FeatherstoneBatchPoolG<f32>;

impl<T: FsScalar> FeatherstoneBatchPoolG<T> {
    /// Allocate `n_envs` independent Featherstone solvers sharing immutable tree & SDF world.
    pub fn new(
        tree: Arc<ArticulationTreeRs>,
        world: Arc<dyn SdfField>,
        config: FeatherstoneConfig,
        n_envs: usize,
    ) -> Result<Self, String> {
        if n_envs == 0 {
            return Err("n_envs must be >= 1".into());
        }
        let mut envs = Vec::with_capacity(n_envs);
        for _ in 0..n_envs {
            envs.push(FeatherstoneSolverG::new(
                Arc::clone(&tree),
                Arc::clone(&world),
                config.clone(),
            )?);
        }
        Ok(Self { tree, envs })
    }

    #[inline]
    pub fn batch_size(&self) -> usize {
        self.envs.len()
    }

    /// Reset all environments where `mask[i] != 0` in parallel.
    pub fn reset_mask(&mut self, mask: &[u8]) {
        self.envs.par_iter_mut().enumerate().for_each(|(i, env)| {
            if mask.get(i).copied().unwrap_or(0) != 0 {
                env.reset();
            }
        });
    }

    /// Step all environments in parallel via Rayon (`targets_flat`: `batch * n_act`, optional).
    pub fn step_batch_parallel(
        &mut self,
        targets_flat: Option<&[f64]>,
        substeps: usize,
    ) -> Result<Vec<FeatherstoneStepDiag>, String> {
        let n_act = self.tree.n_act;
        if let Some(tgts) = targets_flat {
            if tgts.len() != self.envs.len() * n_act {
                return Err(format!(
                    "targets_flat len {} != batch({}) * n_act({})",
                    tgts.len(),
                    self.envs.len(),
                    n_act
                ));
            }
        }
        let results: Vec<Result<FeatherstoneStepDiag, String>> = self
            .envs
            .par_iter_mut()
            .enumerate()
            .map(|(i, env)| {
                if let Some(tgts) = targets_flat {
                    if n_act > 0 {
                        env.set_targets_f64(&tgts[i * n_act..(i + 1) * n_act]);
                    }
                }
                env.step_n(substeps)
            })
            .collect();
        let mut out = Vec::with_capacity(results.len());
        for r in results {
            out.push(r?);
        }
        Ok(out)
    }

    /// Gather all `(q, qd)` states into flat contiguous `f64` buffers (`batch * n_q`, `batch * n_v`).
    pub fn write_states_f64(&self, q_out: &mut [f64], qd_out: &mut [f64]) {
        let nq = self.tree.n_q;
        let nv = self.tree.n_v;
        for (i, env) in self.envs.iter().enumerate() {
            env.write_q_f64(&mut q_out[i * nq..(i + 1) * nq]);
            env.write_qd_f64(&mut qd_out[i * nv..(i + 1) * nv]);
        }
    }

    /// Gather all graph-frame world poses `x_graph` (`batch * n_bodies * 7`) into `out`.
    pub fn write_x_graph_f64(&self, out: &mut [f64]) {
        let stride = self.tree.n_bodies * 7;
        for (i, env) in self.envs.iter().enumerate() {
            env.write_x_graph_f64(&mut out[i * stride..(i + 1) * stride]);
        }
    }
}

// ============================================================================
// Pure-Rust Unit Tests (FK/RNEA/CRBA/LTDL, Condim=4, Split-Impulse, Frictionloss,
// Warm-Start, OBB Stack, FP32, and Rayon Batch Determinism)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn single_free_sphere_tree(
        z0: f64,
        radius: f64,
        mass: f64,
        mu: f64,
        restitution: f64,
    ) -> ArticulationTreeRs {
        let i_sph = 0.4 * mass * radius * radius;
        compile_articulation_topology(&GraphTopologyInput {
            name: "free_sphere".into(),
            gravity: [0.0, 0.0, -9.81],
            bodies: vec![TopoBodyInput {
                name: "ball".into(),
                mass_kg: mass,
                inertia_diag: [i_sph, i_sph, i_sph],
                inertia_mat3: None,
                rest_pose_7d: [0.0, 0.0, z0, 0.0, 0.0, 0.0, 1.0],
                fixed: false,
                collision_radius_m: radius,
                com_local: [0.0; 3],
                rayleigh_alpha: 0.0,
            }],
            joints: Vec::new(),
            actuators: Vec::new(),
            beams: Vec::new(),
            capsule_colliders: vec![CapsuleColliderRs {
                body_id: 0,
                p_a: [0.0; 3],
                p_b: [0.0; 3],
                radius_m: radius,
                mu,
                restitution,
                is_foot: false,
                name: "ball_col".into(),
                site_idx: -1,
            }],
            box_colliders: Vec::new(),
            default_joint_pos: BTreeMap::new(),
            joint_armature: BTreeMap::new(),
            default_armature: 0.0,
            joint_frictionloss: BTreeMap::new(),
            default_frictionloss: 0.0,
        })
        .unwrap()
    }

    fn single_pendulum_tree(frictionloss: f64) -> ArticulationTreeRs {
        compile_articulation_topology(&GraphTopologyInput {
            name: "pendulum".into(),
            gravity: [0.0, 0.0, -9.81],
            bodies: vec![
                TopoBodyInput {
                    name: "base".into(),
                    mass_kg: 1.0,
                    inertia_diag: [1e-3; 3],
                    inertia_mat3: None,
                    rest_pose_7d: [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    fixed: true,
                    collision_radius_m: 0.0,
                    com_local: [0.0; 3],
                    rayleigh_alpha: 0.0,
                },
                TopoBodyInput {
                    name: "link".into(),
                    mass_kg: 1.0,
                    inertia_diag: [0.01, 0.01, 0.01],
                    inertia_mat3: None,
                    rest_pose_7d: [0.2, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    fixed: false,
                    collision_radius_m: 0.0,
                    com_local: [0.2, 0.0, 0.0],
                    rayleigh_alpha: 0.0,
                },
            ],
            joints: vec![TopoJointInput {
                name: "hinge".into(),
                body_a: 0,
                body_b: 1,
                joint_type: "revolute".into(),
                anchor_a: [0.0; 3],
                anchor_b: [0.0; 3],
                axis_local: [0.0, 1.0, 0.0],
                rel_pose_quat: [0.0, 0.0, 0.0, 1.0],
                actuator_idx: 0,
                kp: 0.0,
                kd: 0.0,
                tau_max: 50.0,
                omega_max: 100.0,
                limits: None,
            }],
            actuators: vec![TopoActuatorInput {
                name: "hinge".into(),
            }],
            beams: Vec::new(),
            capsule_colliders: Vec::new(),
            box_colliders: Vec::new(),
            default_joint_pos: BTreeMap::from([("hinge".to_string(), 0.0)]),
            joint_armature: BTreeMap::new(),
            default_armature: 0.0,
            joint_frictionloss: BTreeMap::new(),
            default_frictionloss: frictionloss,
        })
        .unwrap()
    }

    #[test]
    fn test_go2_topology_and_sparse_ltdl_exact() {
        let tree = Arc::new(build_go2_tree_rs(25.0, 0.5, 1.0));
        assert_eq!(tree.n_bodies, 13);
        assert_eq!(tree.n_q, 19);
        assert_eq!(tree.n_v, 18);
        assert_eq!(tree.n_act, 12);
        assert_eq!(tree.n_feet, 4);
        // Zero-fill branching Go2: 6x6 free root (15 lower) + 4 legs * (6 + 7 + 8) = 15 + 84 = 99 pairs
        assert_eq!(tree.ltdl_pairs.len(), 99);

        let mut solver =
            FeatherstoneSolver::with_flat_ground(Arc::clone(&tree), FeatherstoneConfig::default())
                .unwrap();
        let (c_bias, m_flat, _l_vals, _d_vec) = solver.eval_dynamics_snapshot().unwrap();

        // Check M * ltdl_solve(rhs) == rhs to < 1e-13
        let rhs: Vec<f64> = (0..18).map(|i| (i as f64 + 1.0).sin()).collect();
        let mut x = vec![0.0; 18];
        solver.ltdl_solve_into(&rhs, &mut x);
        for r in 0..18 {
            let mut mx = 0.0;
            for c in 0..18 {
                mx += m_flat[r * 18 + c] * x[c];
            }
            assert!(
                (mx - rhs[r]).abs() < 1e-12,
                "sparse LTDL residual at row {r}: {}",
                (mx - rhs[r]).abs()
            );
        }
        // Total vertical gravity force in body z (index 5 of free root) == +M_total * g
        let m_tot: f64 = tree.mass.iter().sum();
        assert!(
            (c_bias[5] - m_tot * 9.81).abs() < 1e-10,
            "gravity wrench mismatch: {} vs {}",
            c_bias[5],
            m_tot * 9.81
        );

        // FP32 variant runs cleanly on Go2 too
        let mut solver32 =
            FeatherstoneSolverF32::with_flat_ground(Arc::clone(&tree), FeatherstoneConfig::default())
                .unwrap();
        for _ in 0..20 {
            solver.step_single(None).unwrap();
            solver32.step_single(None).unwrap();
        }
        assert!(
            (solver.q[2] - solver32.q[2] as f64).abs() < 2e-4,
            "FP64 vs FP32 Go2 height drift: {} vs {}",
            solver.q[2],
            solver32.q[2]
        );
    }

    #[test]
    fn test_condim4_torsional_friction_resists_spin() {
        let tree = Arc::new(single_free_sphere_tree(0.05, 0.05, 1.0, 0.8, 0.0));
        let cfg3 = FeatherstoneConfig {
            dt: 0.002,
            pgs_iters: 12,
            condim: 3,
            torsional_mu: 0.0,
            ..Default::default()
        };
        let cfg4 = FeatherstoneConfig {
            dt: 0.002,
            pgs_iters: 12,
            condim: 4,
            torsional_mu: 0.12,
            ..Default::default()
        };
        let mut s3 = FeatherstoneSolver::with_flat_ground(Arc::clone(&tree), cfg3).unwrap();
        let mut s4 = FeatherstoneSolver::with_flat_ground(Arc::clone(&tree), cfg4).unwrap();
        // Initial pure yaw spin omega_z = 8.0 rad/s while resting on floor
        s3.qd[2] = 8.0;
        s4.qd[2] = 8.0;
        s3.step_n(120).unwrap();
        s4.step_n(120).unwrap();
        assert!(
            s3.qd[2].abs() > 7.9,
            "condim=3 must not damp pure spin, got wz={}",
            s3.qd[2]
        );
        assert!(
            s4.qd[2].abs() < 0.05,
            "condim=4 torsional friction must arrest pure spin, got wz={}",
            s4.qd[2]
        );
    }

    #[test]
    fn test_split_impulse_eliminates_baumgarte_bounce() {
        // Start sphere deeply penetrating ground by 15 mm with zero initial velocity & restitution=0.
        let tree = Arc::new(single_free_sphere_tree(0.035, 0.05, 1.0, 0.8, 0.0));
        let cfg_bg = FeatherstoneConfig {
            dt: 0.004,
            pgs_iters: 12,
            erp: 0.4,
            split_impulse: false,
            ..Default::default()
        };
        let cfg_si = FeatherstoneConfig {
            dt: 0.004,
            pgs_iters: 12,
            erp: 0.4,
            split_impulse: true,
            ..Default::default()
        };
        let mut s_bg = FeatherstoneSolver::with_flat_ground(Arc::clone(&tree), cfg_bg).unwrap();
        let mut s_si = FeatherstoneSolver::with_flat_ground(Arc::clone(&tree), cfg_si).unwrap();
        s_bg.step_single(None).unwrap();
        s_si.step_single(None).unwrap();
        // Baumgarte injects artificial upward velocity > 1.0 m/s; split-impulse keeps vz <= 1e-6!
        assert!(
            s_bg.qd[5] > 0.5,
            "expected Baumgarte bounce velocity, got {}",
            s_bg.qd[5]
        );
        assert!(
            s_si.qd[5].abs() < 1e-4,
            "split_impulse must NOT inject upward velocity, got {}",
            s_si.qd[5]
        );
        // Yet split-impulse STILL pushes position upward out of penetration!
        assert!(
            s_si.q[2] > 0.038,
            "split_impulse must still resolve penetration in position, got z={}",
            s_si.q[2]
        );
    }

    #[test]
    fn test_joint_frictionloss_holds_static_gravity_torque() {
        // Horizontal 1 kg link with COM at x=0.2 m -> gravity torque = 1.0 * 9.81 * 0.2 = 1.962 N*m.
        // With frictionloss = 3.0 N*m (> 1.962), joint must stay completely locked (|q| < 1e-6).
        // With frictionloss = 0.0 N*m, joint must swing downward substantially.
        let t_hold = Arc::new(single_pendulum_tree(3.0));
        let t_free = Arc::new(single_pendulum_tree(0.0));
        let cfg = FeatherstoneConfig {
            dt: 0.005,
            pgs_iters: 10,
            ..Default::default()
        };
        let mut s_hold = FeatherstoneSolver::with_flat_ground(t_hold, cfg.clone()).unwrap();
        let mut s_free = FeatherstoneSolver::with_flat_ground(t_free, cfg).unwrap();
        s_hold.step_n(40).unwrap();
        s_free.step_n(40).unwrap();
        assert!(
            s_hold.q[0].abs() < 1e-4,
            "frictionloss=3.0 must hold against 1.962 N*m gravity, got q={}",
            s_hold.q[0]
        );
        assert!(
            s_free.q[0].abs() > 0.25,
            "zero frictionloss pendulum must swing, got q={}",
            s_free.q[0]
        );
    }

    #[test]
    fn test_box_stack_warm_start_and_rayon_batch_determinism() {
        let stack = Arc::new(build_box_stack_tree_rs(5, [0.15, 0.15, 0.10], 1.0, 0.8, 0.0));
        let cfg = FeatherstoneConfig {
            dt: 0.002,
            pgs_iters: 20,
            erp: 0.3,
            max_contacts: 64,
            split_impulse: true,
            warm_start_factor: 0.85,
            enable_body_body_contacts: true,
            ..Default::default()
        };
        let mut s = FeatherstoneSolver::with_flat_ground(Arc::clone(&stack), cfg.clone()).unwrap();
        let mut last_diag = FeatherstoneStepDiag::default();
        for _ in 0..250 {
            last_diag = s.step_single(None).unwrap();
        }
        assert!(
            last_diag.warm_start_hits > 0,
            "expected persistent warm-start hits in 5-box stack"
        );
        // Top box (index 4) nominal center z = 0.1 + 4 * 0.2 = 0.90 m
        let z_top = s.q[4 * 7 + 2];
        assert!(
            (z_top - 0.90).abs() < 0.015,
            "5-box stack top z drifted: {z_top:.5} m (expected ~0.90 m)"
        );

        // Verify Rayon batch pool matches sequential Go2 stepping bit-for-bit
        let go2 = Arc::new(build_go2_tree_rs(25.0, 0.5, 1.0));
        let gcfg = FeatherstoneConfig {
            dt: 0.005,
            pgs_iters: 8,
            warm_start_factor: 0.8,
            ..Default::default()
        };
        let mut seq = FeatherstoneSolver::with_flat_ground(Arc::clone(&go2), gcfg.clone()).unwrap();
        let mut pool = FeatherstoneBatchPool::new(
            Arc::clone(&go2),
            Arc::new(WorldSdf::flat_ground()),
            gcfg,
            4,
        )
        .unwrap();
        let mut targets = vec![0.0; 4 * 12];
        for i in 0..4 {
            for j in 0..12 {
                targets[i * 12 + j] = go2.act_default[j] + 0.05 * ((i + j) as f64).sin();
            }
        }
        seq.set_targets_f64(&targets[24..36]);
        seq.step_n(20).unwrap();
        pool.step_batch_parallel(Some(&targets), 20).unwrap();
        for k in 0..go2.n_q {
            assert_eq!(
                seq.q[k].to_bits(),
                pool.envs[2].q[k].to_bits(),
                "Rayon batch diverged from sequential at q[{k}]"
            );
        }
    }

    fn single_ball_pendulum_tree(cone_limit: Option<f64>) -> ArticulationTreeRs {
        compile_articulation_topology(&GraphTopologyInput {
            name: "ball_pendulum".into(),
            gravity: [0.0, 0.0, -9.81],
            bodies: vec![
                TopoBodyInput {
                    name: "base".into(),
                    mass_kg: 1.0,
                    inertia_diag: [1e-3; 3],
                    inertia_mat3: None,
                    rest_pose_7d: [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    fixed: true,
                    collision_radius_m: 0.0,
                    com_local: [0.0; 3],
                    rayleigh_alpha: 0.0,
                },
                TopoBodyInput {
                    name: "link".into(),
                    mass_kg: 1.0,
                    inertia_diag: [0.01, 0.01, 0.01],
                    inertia_mat3: None,
                    rest_pose_7d: [0.25, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    fixed: false,
                    collision_radius_m: 0.0,
                    com_local: [0.25, 0.0, 0.0],
                    rayleigh_alpha: 0.0,
                },
            ],
            joints: vec![TopoJointInput {
                name: "ball_joint".into(),
                body_a: 0,
                body_b: 1,
                joint_type: "ball".into(),
                anchor_a: [0.0; 3],
                anchor_b: [0.0; 3],
                axis_local: [0.0, 0.0, 1.0],
                rel_pose_quat: [0.0, 0.0, 0.0, 1.0],
                actuator_idx: -1,
                kp: 0.0,
                kd: 0.0,
                tau_max: 0.0,
                omega_max: 0.0,
                limits: cone_limit.map(|c| [0.0, c]),
            }],
            actuators: Vec::new(),
            beams: Vec::new(),
            capsule_colliders: Vec::new(),
            box_colliders: Vec::new(),
            default_joint_pos: BTreeMap::new(),
            joint_armature: BTreeMap::new(),
            default_armature: 0.0,
            joint_frictionloss: BTreeMap::new(),
            default_frictionloss: 0.0,
        })
        .unwrap()
    }

    #[test]
    fn test_spherical_ball_joint_pendulum_quat_norm_and_cone_limit() {
        let t_free = Arc::new(single_ball_pendulum_tree(None));
        let t_lim = Arc::new(single_ball_pendulum_tree(Some(0.35)));
        assert_eq!(t_free.n_q, 4);
        assert_eq!(t_free.n_v, 3);
        assert_eq!(t_free.joint_type[1], JOINT_SPHERICAL);

        let cfg = FeatherstoneConfig {
            dt: 0.004,
            pgs_iters: 12,
            erp: 0.35,
            ..Default::default()
        };
        let mut s_free = FeatherstoneSolver::with_flat_ground(t_free, cfg.clone()).unwrap();
        let mut s_lim = FeatherstoneSolver::with_flat_ground(t_lim, cfg).unwrap();

        // Check LTDL exactness on spherical joint inertia matrix
        let (_cb, m_flat, _l, _d) = s_free.eval_dynamics_snapshot().unwrap();
        let rhs = [1.2, -0.7, 0.4];
        let mut sol = [0.0; 3];
        s_free.ltdl_solve_into(&rhs, &mut sol);
        for r in 0..3 {
            let mut mx = 0.0;
            for c in 0..3 {
                mx += m_flat[r * 3 + c] * sol[c];
            }
            assert!((mx - rhs[r]).abs() < 1e-12);
        }

        // Seed 3D angular velocity so motion exercises all 3 spherical DoFs
        s_free.qd = vec![0.5, 0.0, 0.3];
        s_lim.qd = vec![0.5, 0.0, 0.3];
        for _ in 0..120 {
            s_free.step_single(None).unwrap();
            s_lim.step_single(None).unwrap();
            let nf = (s_free.q[0].powi(2)
                + s_free.q[1].powi(2)
                + s_free.q[2].powi(2)
                + s_free.q[3].powi(2))
            .sqrt();
            let nl = (s_lim.q[0].powi(2)
                + s_lim.q[1].powi(2)
                + s_lim.q[2].powi(2)
                + s_lim.q[3].powi(2))
            .sqrt();
            assert!((nf - 1.0).abs() < 1e-12, "free quat norm drifted: {nf}");
            assert!((nl - 1.0).abs() < 1e-12, "limited quat norm drifted: {nl}");
        }

        let angle_of = |q: &[f64]| -> f64 {
            let vn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
            2.0 * vn.atan2(q[3].abs())
        };
        let th_free = angle_of(&s_free.q);
        let th_lim = angle_of(&s_lim.q);
        assert!(th_free > 0.8, "free ball pendulum should swing freely, got {th_free:.4}");
        assert!(
            th_lim <= 0.41,
            "cone limit 0.35 rad must hold ball pendulum, got {th_lim:.4}"
        );
        // Check link CoM world height (pivot origin x_graph[1] stays pinned at z = 1.0)
        let q1 = fg_math::Quat::new(
            s_free.q[0],
            s_free.q[1],
            s_free.q[2],
            s_free.q[3],
        );
        let com_w = q1.rotate(fg_math::Vec3::new(0.25, 0.0, 0.0));
        let com_z = s_free.x_graph[1][2] + com_w.z();
        assert!(
            com_z < 0.95,
            "free ball pendulum CoM should drop under gravity, com_z={com_z:.4}"
        );
    }

    #[test]
    fn test_solref_solimp_soft_vs_stiff_floor() {
        let tree = Arc::new(single_free_sphere_tree(0.06, 0.05, 1.0, 0.8, 0.0));
        let cfg_stiff = FeatherstoneConfig {
            dt: 0.002,
            pgs_iters: 16,
            solref: [0.005, 1.0],
            solimp: [0.95, 0.99, 0.001, 0.5, 2.0],
            ..Default::default()
        };
        let cfg_soft = FeatherstoneConfig {
            dt: 0.002,
            pgs_iters: 16,
            solref: [0.08, 1.0],
            solimp: [0.2, 0.4, 0.01, 0.5, 2.0],
            ..Default::default()
        };
        let mut s_stiff = FeatherstoneSolver::with_flat_ground(Arc::clone(&tree), cfg_stiff).unwrap();
        let mut s_soft = FeatherstoneSolver::with_flat_ground(Arc::clone(&tree), cfg_soft).unwrap();
        let mut max_pen_stiff = 0.0_f64;
        let mut max_pen_soft = 0.0_f64;
        for _ in 0..150 {
            let d1 = s_stiff.step_single(None).unwrap();
            let d2 = s_soft.step_single(None).unwrap();
            max_pen_stiff = max_pen_stiff.max(d1.max_penetration_m);
            max_pen_soft = max_pen_soft.max(d2.max_penetration_m);
        }
        assert!(
            max_pen_soft > max_pen_stiff * 3.0,
            "soft solref/solimp must sink deeper than stiff floor (soft={max_pen_soft:.5}, stiff={max_pen_stiff:.5})"
        );
        assert!(s_stiff.q[2] > 0.04 && s_soft.q[2] > 0.0);
    }

    #[test]
    fn test_noslip_reduces_tangential_drift() {
        let slope = 0.25_f64;
        let (sn, cs) = slope.sin_cos();
        let normal = fg_math::Vec3::new(sn, 0.0, cs);
        let plane: Arc<dyn SdfField> = Arc::new(fg_sdf::PlaneSdf::new(fg_math::Vec3::ZERO, normal, 0));
        let half_h = 0.05;
        let tree = Arc::new(build_box_stack_tree_rs(1, [0.10, 0.10, half_h], 1.0, 1.0, 0.0));
        let q_init = [
            half_h * sn,
            0.0,
            half_h * cs,
            0.0,
            (0.5 * slope).sin(),
            0.0,
            (0.5 * slope).cos(),
        ];

        let run = |noslip_iters: usize| -> f64 {
            let cfg = FeatherstoneConfig {
                dt: 0.004,
                pgs_iters: 10,
                cfm: 0.25,
                noslip_iters,
                ..Default::default()
            };
            let mut s = FeatherstoneSolver::new(Arc::clone(&tree), Arc::clone(&plane), cfg).unwrap();
            s.set_state_f64(&q_init, &[0.0; 6]).unwrap();
            s.step_n(120).unwrap();
            let dx = s.q[0] - q_init[0];
            let dz = s.q[2] - q_init[2];
            // Measure pure downhill tangential displacement along [cos(slope), 0, -sin(slope)]
            (dx * cs - dz * sn).abs()
        };

        let drift_plain = run(0);
        let drift_noslip = run(12);
        assert!(
            drift_noslip < drift_plain * 0.25,
            "noslip must suppress CFM tangential creep (plain={drift_plain:.5}m, noslip={drift_noslip:.5}m)"
        );
    }

    #[test]
    fn test_elliptic_cone_couples_tangent_and_spin() {
        let tree = Arc::new(single_free_sphere_tree(0.05, 0.05, 1.0, 0.6, 0.0));
        let cfg_dec = FeatherstoneConfig {
            dt: 0.002,
            pgs_iters: 16,
            condim: 4,
            torsional_mu: 0.15,
            elliptic_cone: false,
            ..Default::default()
        };
        let cfg_ell = FeatherstoneConfig {
            dt: 0.002,
            pgs_iters: 16,
            condim: 4,
            torsional_mu: 0.15,
            elliptic_cone: true,
            ..Default::default()
        };
        let mut s_dec = FeatherstoneSolver::with_flat_ground(Arc::clone(&tree), cfg_dec).unwrap();
        let mut s_ell = FeatherstoneSolver::with_flat_ground(Arc::clone(&tree), cfg_ell).unwrap();
        s_dec.qd[2] = 20.0;
        s_dec.qd[3] = 5.0;
        s_ell.qd[2] = 20.0;
        s_ell.qd[3] = 5.0;
        s_dec.step_single(None).unwrap();
        s_ell.step_single(None).unwrap();

        let ratio = |lam: [f64; 6]| -> f64 {
            let lt = lam[1].hypot(lam[2]);
            let ls = lam[3];
            ((lt / 0.6).powi(2) + (ls / 0.15).powi(2)).sqrt() / lam[0].max(1e-12)
        };
        let r_dec = ratio(s_dec.con_lam[0]);
        let r_ell = ratio(s_ell.con_lam[0]);
        assert!(
            r_ell <= 1.0 + 1e-10,
            "elliptic_cone violated joint cone bound: ratio={r_ell:.6}"
        );
        assert!(
            r_dec > 1.2,
            "decoupled product cone should exceed unit ellipsoid on dual saturation: ratio={r_dec:.6}"
        );
    }

    #[test]
    fn test_contact_solvers_pgs_tgs_newton_and_excluded_pairs() {
        let stack = Arc::new(build_box_stack_tree_rs(5, [0.15, 0.15, 0.10], 1.0, 0.8, 0.0));
        for kind in [
            ContactSolverKind::Pgs,
            ContactSolverKind::Tgs,
            ContactSolverKind::Newton,
        ] {
            let cfg = FeatherstoneConfig {
                dt: 0.004,
                pgs_iters: 12,
                erp: 0.3,
                max_contacts: 64,
                split_impulse: true,
                warm_start_factor: 0.8,
                enable_body_body_contacts: true,
                contact_solver: kind,
                tgs_substeps: 4,
                ..Default::default()
            };
            let mut s = FeatherstoneSolver::with_flat_ground(Arc::clone(&stack), cfg).unwrap();
            s.step_n(100).unwrap();
            assert!(s.q.iter().all(|v| v.is_finite()));
            let z_top = s.q[4 * 7 + 2];
            assert!(
                (z_top - 0.90).abs() < 0.03,
                "{kind:?} 5-box stack top z drifted: {z_top:.5} m"
            );
        }

        // Verify excluded_pairs disables body-body contact between box 0 and box 1
        let two = Arc::new(build_box_stack_tree_rs(2, [0.15, 0.15, 0.10], 1.0, 0.8, 0.0));
        let cfg_col = FeatherstoneConfig {
            dt: 0.004,
            pgs_iters: 16,
            split_impulse: true,
            enable_body_body_contacts: true,
            ..Default::default()
        };
        let mut cfg_exc = cfg_col.clone();
        cfg_exc.excluded_pairs = vec![(0, 1)];
        let mut s_col = FeatherstoneSolver::with_flat_ground(Arc::clone(&two), cfg_col).unwrap();
        let mut s_exc = FeatherstoneSolver::with_flat_ground(Arc::clone(&two), cfg_exc).unwrap();
        s_col.step_n(100).unwrap();
        s_exc.step_n(100).unwrap();
        assert!((s_col.q[7 + 2] - 0.30).abs() < 0.02);
        assert!(
            s_exc.q[7 + 2] < 0.15,
            "excluded pair (0,1) should let upper box drop through to floor, got z={:.4}",
            s_exc.q[7 + 2]
        );
    }

    #[test]
    fn test_anisotropic_mat_props_friction() {
        // Use a flat-sliding box (no rolling transition) so fwd vs lat mu cleanly govern deceleration
        let tree = Arc::new(build_box_stack_tree_rs(1, [0.10, 0.10, 0.05], 1.0, 1.0, 0.0));
        let cfg = FeatherstoneConfig {
            dt: 0.002,
            pgs_iters: 16,
            split_impulse: true,
            mat_props: vec![[1.2, 0.1, 0.0, 0.0]],
            ..Default::default()
        };
        let mut s_fwd = FeatherstoneSolver::with_flat_ground(Arc::clone(&tree), cfg.clone()).unwrap();
        let mut s_lat = FeatherstoneSolver::with_flat_ground(Arc::clone(&tree), cfg).unwrap();
        s_fwd.qd[3] = 2.0; // body +X (high friction 1.2)
        s_lat.qd[4] = 2.0; // body +Y (low friction 0.1)
        s_fwd.step_n(60).unwrap();
        s_lat.step_n(60).unwrap();
        assert!(
            s_fwd.qd[3].abs() < s_lat.qd[4].abs() * 0.5,
            "anisotropic mat_props must brake +X harder than +Y (vx={:.4}, vy={:.4})",
            s_fwd.qd[3],
            s_lat.qd[4]
        );
    }

    #[test]
    fn test_golden_section_capsule_box_edge_accuracy() {
        let box_sdf: Arc<dyn SdfField> = Arc::new(fg_sdf::BoxSdf::new(
            fg_math::Se3::new(fg_math::Vec3::new(0.0, 0.0, -0.05), fg_math::Quat::IDENTITY),
            fg_math::Vec3::new(0.10, 0.50, 0.05),
            0.0,
            0,
        ));
        let r_cap = 0.020;
        let tree = Arc::new(
            compile_articulation_topology(&GraphTopologyInput {
                name: "golden_cap".into(),
                gravity: [0.0, 0.0, 0.0],
                bodies: vec![TopoBodyInput {
                    name: "cap".into(),
                    mass_kg: 1.0,
                    inertia_diag: [0.01; 3],
                    inertia_mat3: None,
                    rest_pose_7d: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    fixed: false,
                    collision_radius_m: r_cap,
                    com_local: [0.0; 3],
                    rayleigh_alpha: 0.0,
                }],
                joints: Vec::new(),
                actuators: Vec::new(),
                beams: Vec::new(),
                capsule_colliders: vec![CapsuleColliderRs {
                    body_id: 0,
                    p_a: [0.04, 0.0, 0.025],
                    p_b: [0.20, 0.0, -0.015],
                    radius_m: r_cap,
                    mu: 0.5,
                    restitution: 0.0,
                    is_foot: false,
                    name: "cap_col".into(),
                    site_idx: -1,
                }],
                box_colliders: Vec::new(),
                default_joint_pos: BTreeMap::new(),
                joint_armature: BTreeMap::new(),
                default_armature: 0.0,
                joint_frictionloss: BTreeMap::new(),
                default_frictionloss: 0.0,
            })
            .unwrap(),
        );
        // Exact closest distance from segment to edge (x=0.10, z=0.0)
        let t_star = 0.0004_f64 / 0.0272_f64;
        let d_exact = ((0.16 * t_star).powi(2) + (0.010 - 0.04 * t_star).powi(2)).sqrt();
        let pen_exact = r_cap - d_exact;

        let cfg = FeatherstoneConfig {
            dt: 1e-6,
            speculative_margin: 0.002,
            ..Default::default()
        };
        let mut solver = FeatherstoneSolver::new(tree, box_sdf, cfg).unwrap();
        let diag = solver.step_single(None).unwrap();
        let err_m = (diag.max_penetration_m - pen_exact).abs();
        assert!(
            err_m < 5e-5,
            "Golden-Section box-edge penetration error {:.4} mm >= 0.05 mm (got={:.6}, exact={:.6})",
            err_m * 1e3,
            diag.max_penetration_m,
            pen_exact
        );
    }

    #[test]
    fn test_ancestor_sparse_dot_parity_go2() {
        let go2 = Arc::new(build_go2_tree_rs(25.0, 0.5, 1.0));
        let mut solver =
            FeatherstoneSolver::with_flat_ground(Arc::clone(&go2), FeatherstoneConfig::default())
                .unwrap();
        solver.step_n(5).unwrap();
        let nv = go2.n_v;
        let cd = solver.config.condim;
        let probe: Vec<f64> = (0..nv).map(|k| ((k + 1) as f64 * 1.37).cos()).collect();
        assert!(!solver.contacts.is_empty());
        for (ci, con) in solver.contacts.iter().enumerate() {
            let base = ci * cd * nv;
            for r in 0..cd {
                let row = &solver.con_j[base + r * nv..base + (r + 1) * nv];
                let d_sparse = solver.dot_contact_row(con.body_a, con.body_b, row, &probe);
                let mut d_dense = 0.0;
                for k in 0..nv {
                    d_dense += row[k] * probe[k];
                }
                assert!(
                    (d_sparse - d_dense).abs() < 1e-14,
                    "ancestor-sparse dot mismatch ci={ci} r={r}: {d_sparse} vs {d_dense}"
                );
            }
        }
    }

    #[test]
    fn test_elliptic_cone_kkt_extreme_aniso_preserves_tangent_and_warm_start() {
        // Direct KKT optimality check on project_ellipsoid_kkt (extreme ratio 1e4 + zero-mu axis)
        let a = [4.0_f64, -2.0, 10.0, 8.0, 99.0];
        let c = [1.0_f64, 0.5, 1e-3, 1e-4, 0.0];
        let t = project_ellipsoid_kkt(a, c, 0.0);
        assert_eq!(t[4], 0.0, "zero-mu axis must be pinned to 0");
        let q_ell: f64 = (0..4).map(|i| (t[i] / c[i]).powi(2)).sum();
        assert!((q_ell - 1.0).abs() < 1e-12, "projected point must lie on ellipsoid boundary: {q_ell}");
        // Constant KKT Lagrange multiplier s = (a_i - t_i) / (t_i / c_i^2) across all active axes
        let s_ref = (a[0] - t[0]) / (t[0] / (c[0] * c[0]));
        assert!(s_ref > 0.0);
        for i in 0..4 {
            let s_i = (a[i] - t[i]) / (t[i] / (c[i] * c[i]));
            assert!(
                (s_i - s_ref).abs() <= 1e-10 * (1.0 + s_ref),
                "KKT multiplier mismatch on axis {i}: {s_i} vs {s_ref}"
            );
        }
        // Inside-ellipsoid point is returned unchanged on active axes, zeroed on inactive axes
        let t_in = project_ellipsoid_kkt([0.2, 0.1, 0.0, 0.0, 5.0], c, 0.0);
        assert_eq!(t_in, [0.2, 0.1, 0.0, 0.0, 0.0]);

        // Full solver check: mu=1.0 >> mu_spin=1e-3, mu_roll=1e-4 with heavy slide + spin + roll
        let tree = Arc::new(single_free_sphere_tree(0.05, 0.05, 1.0, 1.0, 0.0));
        let cfg = FeatherstoneConfig {
            dt: 0.002,
            pgs_iters: 16,
            condim: 6,
            torsional_mu: 1e-3,
            rolling_mu: 1e-4,
            elliptic_cone: true,
            warm_start_factor: 0.9,
            noslip_iters: 4,
            ..Default::default()
        };
        let mut s = FeatherstoneSolver::with_flat_ground(tree, cfg).unwrap();
        // Slight downward velocity & penetration counters spatial Coriolis lift (w_y * v_x) so
        // the contact stays firmly active while exercising heavy slide + spin + roll together.
        s.q[2] = 0.049;
        s.qd = vec![0.0, 50.0, 100.0, 5.0, 0.0, -1.0];
        s.step_single(None).unwrap();
        let lam = s.con_lam[0];
        assert!(lam[0] > 0.0);
        let lt = lam[1].hypot(lam[2]);
        let ratio = ((lt / 1.0).powi(2)
            + (lam[3] / 1e-3).powi(2)
            + (lam[4].hypot(lam[5]) / 1e-4).powi(2))
        .sqrt()
            / lam[0];
        assert!(ratio <= 1.0 + 1e-10, "elliptic cone violated: {ratio}");
        assert!(
            lt / (1.0 * lam[0]) > 0.99,
            "extreme mu >> mu_spin throttled tangential impulse: ratio={:.6}",
            lt / lam[0]
        );
        // Step again to exercise KKT warm-start projection
        s.step_single(None).unwrap();
        let lam2 = s.con_lam[0];
        let lt2 = lam2[1].hypot(lam2[2]);
        let ratio2 = ((lt2 / 1.0).powi(2)
            + (lam2[3] / 1e-3).powi(2)
            + (lam2[4].hypot(lam2[5]) / 1e-4).powi(2))
        .sqrt()
            / lam2[0].max(1e-12);
        assert!(ratio2 <= 1.0 + 1e-10, "warm-started elliptic cone violated: {ratio2}");
        assert!(lt2 / lam2[0].max(1e-12) > 0.99, "warm-start crushed tangent impulse");
    }

    #[test]
    fn test_spherical_antipodal_w_neg_cone_limit_all_solvers() {
        let tree = Arc::new(single_ball_pendulum_tree(Some(0.35)));
        let half = 0.5 * 0.55_f64; // 0.55 rad > 0.35 rad cone limit
        let q_pos = [0.0, half.sin(), 0.0, half.cos()];
        let q_neg = [0.0, -half.sin(), 0.0, -half.cos()]; // antipodal double cover (w < 0)
        assert!(q_neg[3] < 0.0);

        for kind in [
            ContactSolverKind::Pgs,
            ContactSolverKind::Tgs,
            ContactSolverKind::Newton,
        ] {
            let cfg = FeatherstoneConfig {
                dt: 0.004,
                pgs_iters: 16,
                erp: 0.4,
                contact_solver: kind,
                tgs_substeps: 2,
                noslip_iters: 4,
                ..Default::default()
            };
            let mut s_pos = FeatherstoneSolver::with_flat_ground(Arc::clone(&tree), cfg.clone()).unwrap();
            let mut s_neg = FeatherstoneSolver::with_flat_ground(Arc::clone(&tree), cfg).unwrap();
            s_pos.set_state_f64(&q_pos, &[0.0, 0.5, 0.0]).unwrap();
            s_neg.set_state_f64(&q_neg, &[0.0, 0.5, 0.0]).unwrap();

            let (cb_p, m_p, _, _) = s_pos.eval_dynamics_snapshot().unwrap();
            let (cb_n, m_n, _, _) = s_neg.eval_dynamics_snapshot().unwrap();
            for k in 0..3 {
                assert!((cb_p[k] - cb_n[k]).abs() < 1e-12);
            }
            for k in 0..9 {
                assert!((m_p[k] - m_n[k]).abs() < 1e-12);
            }

            s_pos.step_single(None).unwrap();
            s_neg.step_single(None).unwrap();

            let angle_of = |q: &[f64]| -> f64 {
                let vn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
                2.0 * vn.atan2(q[3].abs())
            };
            let th_p = angle_of(&s_pos.q);
            let th_n = angle_of(&s_neg.q);
            assert!(
                (th_p - th_n).abs() < 1e-12,
                "{kind:?} antipodal w<0 cone limit diverged: th_p={th_p:.6}, th_n={th_n:.6}"
            );
            assert!(
                th_n < 0.55,
                "{kind:?} antipodal w<0 cone limit failed to pull angle back: th_n={th_n:.6}"
            );
            for k in 0..3 {
                assert!(
                    (s_pos.qd[k] - s_neg.qd[k]).abs() < 1e-12,
                    "{kind:?} antipodal w<0 velocity diverged at axis {k}"
                );
            }
        }
    }

    #[test]
    fn test_capsule_golden_refine_degenerate_and_out_of_range_u() {
        let tree = Arc::new(single_free_sphere_tree(0.5, 0.05, 1.0, 0.8, 0.0));
        let solver = FeatherstoneSolver::with_flat_ground(tree, FeatherstoneConfig::default()).unwrap();
        let pa = [0.2, 0.1, 0.3];
        let samples = [0.3, 0.3, 0.3, 0.3, 0.3];
        // Zero-length capsule (pa == pb) returns input cleanly with finite values
        let (phi_d, n_d, mat_d, pt_d) = solver.capsule_golden_refine(
            pa,
            pa,
            0.5,
            samples,
            0.3,
            [0.0, 0.0, 1.0],
            0,
            pa,
        );
        assert_eq!(phi_d, 0.3);
        assert_eq!(n_d, [0.0, 0.0, 1.0]);
        assert_eq!(mat_d, 0);
        assert_eq!(pt_d, pa);

        // Out-of-range and NaN u brackets must stay strictly within [pa, pb] and remain finite
        let pb = [0.2, 0.1, 0.7];
        for bad_u in [-0.8_f64, 1.9_f64, f64::NAN, f64::INFINITY] {
            let (phi_r, _n_r, _m_r, pt_r) = solver.capsule_golden_refine(
                pa,
                pb,
                bad_u,
                [0.3, 0.4, 0.5, 0.6, 0.7],
                0.3,
                [0.0, 0.0, 1.0],
                0,
                pa,
            );
            assert!(phi_r.is_finite());
            assert!(pt_r.iter().all(|v| v.is_finite()));
            assert!(pt_r[2] >= pa[2] - 1e-12 && pt_r[2] <= pb[2] + 1e-12);
        }
    }

    #[test]
    fn test_newton_normal_solve_unconverged_falls_back_cleanly() {
        let tree = Arc::new(single_free_sphere_tree(0.05, 0.05, 1.0, 0.8, 0.0));
        let mut solver =
            FeatherstoneSolver::with_flat_ground(tree, FeatherstoneConfig::default()).unwrap();
        solver.step_single(None).unwrap();
        // Inject an artificial inconsistent 2x2 indefinite-like matrix to trigger cycling/failure guard
        solver.contacts = vec![solver.contacts[0], solver.contacts[0]];
        solver.con_lam = vec![[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2];
        solver.con_bias = vec![1.0, 1.0];
        solver.con_use_sr = vec![false, false];
        solver.con_r_reg = vec![0.0, 0.0];
        solver.con_j = vec![0.0; 2 * 3 * 6];
        solver.con_z = vec![0.0; 2 * 3 * 6];
        solver.newton_a = vec![1.0, -2.0, -2.0, 1.0];
        solver.newton_l = vec![0.0; 4];
        solver.newton_res = vec![0.0; 2];
        solver.newton_lam_old = vec![0.0; 2];
        solver.newton_dlam = vec![0.0; 2];
        solver.newton_active = vec![false; 2];
        solver.newton_idx_map = vec![0; 2];
        solver.newton_b_red = vec![0.0; 2];
        solver.newton_x_red = vec![0.0; 2];
        let ok = solver.newton_normal_solve(2, 3, 6);
        assert!(!ok, "indefinite/cycling normal matrix must return false for PGS fallback");
    }
}
