//! Analytical Body Jacobians, RNEA, CRBA, Rayon-Batched Differential IK, and Operational Space Control (`control`).
//!
//! Direct pure-Rust FP64 port of `flexgraph.control.diff_ik` matching `ArticulationTreeRs` and
//! `FeatherstoneSolver` spatial vector conventions:
//! - Geometric Jacobian rows `0..3` = world linear velocity `v_lin_w = J_v * qd`
//! - Geometric Jacobian rows `3..6` = world angular velocity `omega_w = J_w * qd`
//! - Quaternions use FlexGraph native `[x, y, z, w]` ordering.
//! - Supports all 5 joint types via numeric codes (`0` free, `1` fixed, `2` revolute,
//!   `3` prismatic, `4` spherical with child-frame body twist and geodesic cone-limit clamping).

use crate::featherstone::ArticulationTreeRs;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const JOINT_FREE_CODE: u8 = 0;
const JOINT_FIXED_CODE: u8 = 1;
const JOINT_REVOLUTE_CODE: u8 = 2;
const JOINT_PRISMATIC_CODE: u8 = 3;
const JOINT_SPHERICAL_CODE: u8 = 4;

// ============================================================================
// Compact Pure-Rust FP64 SO(3) / Plucker Helpers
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
fn v3_unit(a: [f64; 3]) -> [f64; 3] {
    let n = v3_norm(a).max(1e-15);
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
fn q4_conj(q: [f64; 4]) -> [f64; 4] {
    [-q[0], -q[1], -q[2], q[3]]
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

/// Smooth SO(3) quaternion logarithm matching `flexgraph.math3d.stable_logq`.
#[inline]
fn stable_logq(q_in: [f64; 4]) -> [f64; 3] {
    let q = if q_in[3] < 0.0 {
        [-q_in[0], -q_in[1], -q_in[2], -q_in[3]]
    } else {
        q_in
    };
    let v = [q[0], q[1], q[2]];
    let w = q[3];
    let n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let ratio = if n2 < 1e-12 {
        let ws = w.max(1e-8);
        2.0 / ws - 2.0 * n2 / (3.0 * ws * ws * ws) + 2.0 * n2 * n2 / (5.0 * ws * ws * ws * ws * ws)
    } else {
        let n = n2.sqrt();
        2.0 * n.atan2(w) / n
    };
    [v[0] * ratio, v[1] * ratio, v[2] * ratio]
}

/// SO(3) exponential map `exp(0.5 * rotvec)` returning unit `[x, y, z, w]` quaternion.
#[inline]
fn exp_rotvec(rotvec: [f64; 3]) -> [f64; 4] {
    let half = [0.5 * rotvec[0], 0.5 * rotvec[1], 0.5 * rotvec[2]];
    let th2 = half[0] * half[0] + half[1] * half[1] + half[2] * half[2];
    if !th2.is_finite() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let (sinc, c) = if th2 < 1e-16 {
        (1.0 - th2 / 6.0 + th2 * th2 / 120.0, 1.0 - 0.5 * th2)
    } else {
        let th = th2.sqrt();
        (th.sin() / th, th.cos())
    };
    q4_unit([half[0] * sinc, half[1] * sinc, half[2] * sinc, c])
}

#[inline(always)]
fn m3_eye() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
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
fn m3_mul_t_v3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

#[inline(always)]
fn m3_mul_m3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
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
fn m3_add(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][j] + b[i][j];
        }
    }
    c
}

#[inline(always)]
fn m3_sub(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][j] - b[i][j];
        }
    }
    c
}

#[inline(always)]
fn m3_skew(v: [f64; 3]) -> [[f64; 3]; 3] {
    [
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ]
}

#[inline(always)]
fn m6_mul_v6(m: &[[f64; 6]; 6], v: [f64; 6]) -> [f64; 6] {
    let mut out = [0.0; 6];
    for i in 0..6 {
        let mut s = 0.0;
        for j in 0..6 {
            s += m[i][j] * v[j];
        }
        out[i] = s;
    }
    out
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

#[inline(always)]
fn plucker_motion(e: [[f64; 3]; 3], r: [f64; 3], vp: [f64; 6]) -> [f64; 6] {
    let wp = [vp[0], vp[1], vp[2]];
    let up = [vp[3], vp[4], vp[5]];
    let wi = m3_mul_v3(e, wp);
    let ui = m3_mul_v3(e, v3_add(up, v3_cross(wp, r)));
    [wi[0], wi[1], wi[2], ui[0], ui[1], ui[2]]
}

#[inline(always)]
fn plucker_force(e: [[f64; 3]; 3], r: [f64; 3], fi: [f64; 6]) -> [f64; 6] {
    let ti = [fi[0], fi[1], fi[2]];
    let li = [fi[3], fi[4], fi[5]];
    let lp = m3_mul_t_v3(e, li);
    let tp = v3_add(m3_mul_t_v3(e, ti), v3_cross(r, lp));
    [tp[0], tp[1], tp[2], lp[0], lp[1], lp[2]]
}

#[inline(always)]
fn spatial_cross_motion(v1: [f64; 6], v2: [f64; 6]) -> [f64; 6] {
    let w1 = [v1[0], v1[1], v1[2]];
    let u1 = [v1[3], v1[4], v1[5]];
    let w2 = [v2[0], v2[1], v2[2]];
    let u2 = [v2[3], v2[4], v2[5]];
    let cw = v3_cross(w1, w2);
    let cu = v3_add(v3_cross(w1, u2), v3_cross(u1, w2));
    [cw[0], cw[1], cw[2], cu[0], cu[1], cu[2]]
}

#[inline(always)]
fn spatial_cross_force(v: [f64; 6], f: [f64; 6]) -> [f64; 6] {
    let w = [v[0], v[1], v[2]];
    let u = [v[3], v[4], v[5]];
    let tau = [f[0], f[1], f[2]];
    let lin = [f[3], f[4], f[5]];
    let ct = v3_add(v3_cross(w, tau), v3_cross(u, lin));
    let cf = v3_cross(w, lin);
    [ct[0], ct[1], ct[2], cf[0], cf[1], cf[2]]
}

fn plucker_inertia_xform(e: [[f64; 3]; 3], r: [f64; 3], i_mat: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let et = m3_transpose(e);
    let mut i00 = [[0.0; 3]; 3];
    let mut i01 = [[0.0; 3]; 3];
    let mut i11 = [[0.0; 3]; 3];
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
    let mut out = [[0.0; 6]; 6];
    for row in 0..3 {
        for col in 0..3 {
            out[row][col] = 0.5 * (a_new[row][col] + a_new[col][row]);
            out[row][col + 3] = b_new[row][col];
            out[row + 3][col] = b_new[col][row];
            out[row + 3][col + 3] = 0.5 * (c[row][col] + c[col][row]);
        }
    }
    out
}

fn body_spatial_inertia(tree: &ArticulationTreeRs, b: usize, mass_scale: f64) -> [[f64; 6]; 6] {
    let m = tree.mass[b] * mass_scale;
    let c = tree.com[b];
    let ib = tree.i_body[b];
    let sc = m3_skew(c);
    let c2 = v3_dot(c, c);
    let mut isp = [[0.0; 6]; 6];
    for r in 0..3 {
        for col in 0..3 {
            let delta = if r == col { c2 } else { 0.0 };
            isp[r][col] = ib[r * 3 + col] * mass_scale + m * (delta - c[r] * c[col]);
            isp[r][col + 3] = m * sc[r][col];
            isp[r + 3][col] = -m * sc[r][col];
            isp[r + 3][col + 3] = if r == col { m } else { 0.0 };
        }
    }
    isp
}

// ============================================================================
// Pure-Rust Linear Algebra: Dense Cholesky/LU & One-Sided Jacobi SVD
// ============================================================================

/// Solve `A X = B` where `A` is `n x n` row-major, `B` is `n x rhs_cols` row-major.
/// Tries Cholesky first for SPD systems and falls back to partial-pivot Gaussian elimination.
fn solve_linear_multi_rhs(a: &[f64], b: &[f64], n: usize, rhs_cols: usize) -> Result<Vec<f64>, String> {
    if n == 0 || rhs_cols == 0 {
        return Ok(vec![0.0; n * rhs_cols]);
    }
    if let Some(x) = try_cholesky_solve(a, b, n, rhs_cols) {
        return Ok(x);
    }
    lu_partial_pivot_solve(a, b, n, rhs_cols)
}

fn try_cholesky_solve(a: &[f64], b: &[f64], n: usize, rhs_cols: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.5 * (a[i * n + j] + a[j * n + i]);
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    let mut x = b.to_vec();
    for col in 0..rhs_cols {
        // Forward substitution L y = b
        for i in 0..n {
            let mut sum = x[i * rhs_cols + col];
            for k in 0..i {
                sum -= l[i * n + k] * x[k * rhs_cols + col];
            }
            x[i * rhs_cols + col] = sum / l[i * n + i];
        }
        // Backward substitution L^T x = y
        for i in (0..n).rev() {
            let mut sum = x[i * rhs_cols + col];
            for k in (i + 1)..n {
                sum -= l[k * n + i] * x[k * rhs_cols + col];
            }
            x[i * rhs_cols + col] = sum / l[i * n + i];
        }
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

fn lu_partial_pivot_solve(a: &[f64], b: &[f64], n: usize, rhs_cols: usize) -> Result<Vec<f64>, String> {
    let mut m = a.to_vec();
    let mut rhs = b.to_vec();

    for col in 0..n {
        let mut piv_row = col;
        let mut piv_abs = m[col * n + col].abs();
        for r in (col + 1)..n {
            let val = m[r * n + col].abs();
            if val > piv_abs {
                piv_abs = val;
                piv_row = r;
            }
        }
        if !piv_abs.is_finite() || piv_abs < 1e-18 {
            return Err(format!("singular matrix at pivot {col} (|p|={piv_abs:.3e})"));
        }
        if piv_row != col {
            for c in col..n {
                m.swap(col * n + c, piv_row * n + c);
            }
            for c in 0..rhs_cols {
                rhs.swap(col * rhs_cols + c, piv_row * rhs_cols + c);
            }
        }
        let piv = m[col * n + col];
        for r in (col + 1)..n {
            let factor = m[r * n + col] / piv;
            m[r * n + col] = 0.0;
            for c in (col + 1)..n {
                m[r * n + c] -= factor * m[col * n + c];
            }
            for c in 0..rhs_cols {
                rhs[r * rhs_cols + c] -= factor * rhs[col * rhs_cols + c];
            }
        }
    }

    for i in (0..n).rev() {
        let piv = m[i * n + i];
        for c in 0..rhs_cols {
            let mut sum = rhs[i * rhs_cols + c];
            for k in (i + 1)..n {
                sum -= m[i * n + k] * rhs[k * rhs_cols + c];
            }
            rhs[i * rhs_cols + c] = sum / piv;
        }
    }
    if rhs.iter().all(|v| v.is_finite()) {
        Ok(rhs)
    } else {
        Err("non-finite result in linear solve".to_string())
    }
}

/// Thin SVD `A = U diag(S) V^T` computed via One-Sided Jacobi without squaring condition numbers.
struct ThinSvd {
    rows: usize,
    rank: usize,
    u: Vec<f64>, // rows x rank row-major
    s: Vec<f64>, // rank
    v: Vec<f64>, // cols x rank row-major
}

fn one_sided_jacobi_svd_tall(a: &[f64], rows: usize, cols: usize) -> ThinSvd {
    debug_assert!(rows >= cols);
    let mut w = a.to_vec(); // rows x cols, becomes U * diag(S)
    let mut v = vec![0.0; cols * cols];
    for i in 0..cols {
        v[i * cols + i] = 1.0;
    }

    let max_sweeps = 40;
    let tol = 1e-15;
    for _ in 0..max_sweeps {
        let mut converged = true;
        for p in 0..cols {
            for q in (p + 1)..cols {
                let mut alpha = 0.0;
                let mut beta = 0.0;
                let mut gamma = 0.0;
                for r in 0..rows {
                    let wp = w[r * cols + p];
                    let wq = w[r * cols + q];
                    alpha += wp * wp;
                    beta += wq * wq;
                    gamma += wp * wq;
                }
                if !alpha.is_finite() || !beta.is_finite() || !gamma.is_finite() {
                    continue;
                }
                if gamma.abs() <= tol * (alpha.sqrt() * beta.sqrt()) {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let hypot_z = zeta.hypot(1.0);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + hypot_z)
                } else {
                    -1.0 / (-zeta + hypot_z)
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                for r in 0..rows {
                    let wp = w[r * cols + p];
                    let wq = w[r * cols + q];
                    w[r * cols + p] = c * wp - s * wq;
                    w[r * cols + q] = s * wp + c * wq;
                }
                for r in 0..cols {
                    let vp = v[r * cols + p];
                    let vq = v[r * cols + q];
                    v[r * cols + p] = c * vp - s * vq;
                    v[r * cols + q] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut s = vec![0.0; cols];
    let mut u = vec![0.0; rows * cols];
    for c in 0..cols {
        let mut norm2 = 0.0;
        for r in 0..rows {
            let val = w[r * cols + c];
            norm2 += val * val;
        }
        let sigma = norm2.sqrt();
        s[c] = sigma;
        if sigma > 1e-18 {
            let inv = 1.0 / sigma;
            for r in 0..rows {
                u[r * cols + c] = w[r * cols + c] * inv;
            }
        }
    }
    ThinSvd {
        rows,
        rank: cols,
        u,
        s,
        v,
    }
}

fn thin_svd(a: &[f64], rows: usize, cols: usize) -> ThinSvd {
    if rows >= cols {
        one_sided_jacobi_svd_tall(a, rows, cols)
    } else {
        let mut at = vec![0.0; cols * rows];
        for r in 0..rows {
            for c in 0..cols {
                at[c * rows + r] = a[r * cols + c];
            }
        }
        let svd_t = one_sided_jacobi_svd_tall(&at, cols, rows);
        ThinSvd {
            rows,
            rank: svd_t.rank,
            u: svd_t.v,
            s: svd_t.s,
            v: svd_t.u,
        }
    }
}

/// Apply truncated pseudoinverse `J_pinv * dx` and optional nullspace projector `(I - J_pinv J) * e_null`.
fn svd_solve_and_nullspace(
    j_eff: &[f64],
    m: usize,
    nv: usize,
    dx: &[f64],
    e_null: Option<&[f64]>,
    k_val: f64,
    ns_gain: f64,
    cutoff: f64,
    relative: bool,
) -> Vec<f64> {
    let svd = thin_svd(j_eff, m, nv);
    let r = svd.rank;
    let s_max = svd.s.iter().copied().fold(0.0_f64, f64::max);
    let thresh = if relative { cutoff * s_max } else { cutoff };
    let eff_thresh = if s_max.is_finite() && s_max > 0.0 {
        thresh.max(1e-12 * s_max).max(1e-15)
    } else {
        f64::INFINITY
    };

    let mut active = vec![false; r];
    let mut s_inv = vec![0.0; r];
    for k in 0..r {
        if svd.s[k].is_finite() && svd.s[k] > eff_thresh && svd.s[k] > 0.0 {
            let inv = 1.0 / svd.s[k];
            if inv.is_finite() {
                active[k] = true;
                s_inv[k] = inv;
            }
        }
    }

    let mut ut_dx = vec![0.0; r];
    for k in 0..r {
        let mut acc = 0.0;
        for row in 0..svd.rows {
            acc += svd.u[row * r + k] * dx[row];
        }
        ut_dx[k] = acc * s_inv[k];
    }

    let mut dq = vec![0.0; nv];
    for col in 0..nv {
        let mut acc = 0.0;
        for k in 0..r {
            acc += svd.v[col * r + k] * ut_dx[k];
        }
        dq[col] = k_val * acc;
    }

    if ns_gain > 0.0 {
        if let Some(en) = e_null {
            // (I - V_active V_active^T) e_null
            let mut vt_en = vec![0.0; r];
            for k in 0..r {
                if active[k] {
                    let mut acc = 0.0;
                    for col in 0..nv {
                        acc += svd.v[col * r + k] * en[col];
                    }
                    vt_en[k] = acc;
                }
            }
            for col in 0..nv {
                let mut proj = 0.0;
                for k in 0..r {
                    if active[k] {
                        proj += svd.v[col * r + k] * vt_en[k];
                    }
                }
                dq[col] += ns_gain * (en[col] - proj);
            }
        }
    }
    dq
}

// ============================================================================
// Kinematics: FK Chain, Analytical 6 x nv Body Jacobian, RNEA, CRBA
// ============================================================================

fn resolve_body_idx(
    tree: &ArticulationTreeRs,
    body_idx: usize,
    is_graph_body: bool,
) -> Result<usize, String> {
    if body_idx >= tree.n_bodies {
        return Err(format!(
            "body_idx {body_idx} out of range [0, {})",
            tree.n_bodies
        ));
    }
    if is_graph_body {
        if body_idx >= tree.graph_to_tree_body.len() {
            return Err(format!(
                "graph body_idx {body_idx} out of range [0, {})",
                tree.graph_to_tree_body.len()
            ));
        }
        let tb = tree.graph_to_tree_body[body_idx];
        if tb >= tree.n_bodies {
            return Err(format!(
                "mapped tree body_idx {tb} out of range [0, {})",
                tree.n_bodies
            ));
        }
        Ok(tb)
    } else {
        Ok(body_idx)
    }
}

fn fk_chain(
    tree: &ArticulationTreeRs,
    q: &[f64],
    body_tb: usize,
) -> (Vec<usize>, Vec<[f64; 3]>, Vec<[f64; 4]>, Vec<[[f64; 3]; 3]>) {
    let anc = &tree.body_ancestors[body_tb];
    let chain: Vec<usize> = anc.iter().rev().copied().collect();
    let len = chain.len();
    let mut p_list = Vec::with_capacity(len);
    let mut q_list = Vec::with_capacity(len);
    let mut r_list = Vec::with_capacity(len);

    for (k, &b) in chain.iter().enumerate() {
        let jt = tree.joint_type[b];
        let qo = tree.q_offset[b];
        let (pb, qb, rb) = if k == 0 {
            let (p0, q0) = if jt == JOINT_FREE_CODE {
                (
                    [q[qo], q[qo + 1], q[qo + 2]],
                    q4_unit([q[qo + 3], q[qo + 4], q[qo + 5], q[qo + 6]]),
                )
            } else {
                (tree.x_t_pos[b], q4_unit(tree.x_t_quat[b]))
            };
            (p0, q0, q4_to_mat3(q0))
        } else {
            let p_par = p_list[k - 1];
            let q_par = q_list[k - 1];
            let r_par = r_list[k - 1];
            let q_t = q4_unit(tree.x_t_quat[b]);
            let r_t = tree.x_t_pos[b];
            let (q_rel, r_p) = match jt {
                JOINT_FIXED_CODE => (q_t, r_t),
                JOINT_REVOLUTE_CODE => {
                    let half = 0.5 * q[qo];
                    let ax = v3_unit(tree.axis_local[b]);
                    let s = half.sin();
                    let q_j = [ax[0] * s, ax[1] * s, ax[2] * s, half.cos()];
                    (q4_unit(q4_mul(q_t, q_j)), r_t)
                }
                JOINT_PRISMATIC_CODE => {
                    let ax = v3_unit(tree.axis_local[b]);
                    let ax_in_p = q4_rotate(q_t, ax);
                    (q_t, v3_add(r_t, v3_scale(ax_in_p, q[qo])))
                }
                JOINT_SPHERICAL_CODE => {
                    let q_j = q4_unit([q[qo], q[qo + 1], q[qo + 2], q[qo + 3]]);
                    (q4_unit(q4_mul(q_t, q_j)), r_t)
                }
                _ => (q_t, r_t),
            };
            let pb = v3_add(p_par, m3_mul_v3(r_par, r_p));
            let qb = q4_unit(q4_mul(q_par, q_rel));
            let rb = q4_to_mat3(qb);
            (pb, qb, rb)
        };
        p_list.push(pb);
        q_list.push(qb);
        r_list.push(rb);
    }

    (chain, p_list, q_list, r_list)
}

/// Forward kinematics for any body and local offset returning `(p_w, q_w_xyzw)`.
pub fn compute_body_fk(
    tree: &ArticulationTreeRs,
    q: &[f64],
    body_idx: usize,
    local_offset: [f64; 3],
    is_graph_body: bool,
) -> Result<([f64; 3], [f64; 4]), String> {
    if q.len() != tree.n_q {
        return Err(format!("expected q len {}, got {}", tree.n_q, q.len()));
    }
    let tb = resolve_body_idx(tree, body_idx, is_graph_body)?;
    let (_chain, p_list, q_list, r_list) = fk_chain(tree, q, tb);
    let p_sim = *p_list.last().ok_or("empty ancestor chain")?;
    let q_w = *q_list.last().ok_or("empty ancestor chain")?;
    let r_w = *r_list.last().ok_or("empty ancestor chain")?;
    let r_sim = v3_sub(local_offset, tree.anchor_b[tb]);
    let p_w = v3_add(p_sim, m3_mul_v3(r_w, r_sim));
    Ok((p_w, q_w))
}

/// Analytical 6 x `n_v` spatial geometric Jacobian in flat row-major layout.
///
/// Rows `0..3` map `qd` to world linear velocity of the target point `p_w`;
/// rows `3..6` map `qd` to world angular velocity `omega_w`.
/// Supports joint codes `0` (free), `1` (fixed), `2` (revolute), `3` (prismatic), and `4` (spherical).
pub fn compute_body_jacobian(
    tree: &ArticulationTreeRs,
    q: &[f64],
    body_idx: usize,
    local_offset: [f64; 3],
    is_graph_body: bool,
) -> Result<Vec<f64>, String> {
    if q.len() != tree.n_q {
        return Err(format!("expected q len {}, got {}", tree.n_q, q.len()));
    }
    let nv = tree.n_v;
    if nv == 0 {
        return Ok(Vec::new());
    }
    let tb = resolve_body_idx(tree, body_idx, is_graph_body)?;
    let (chain, p_list, _q_list, r_list) = fk_chain(tree, q, tb);
    let p_sim = *p_list.last().ok_or("empty ancestor chain")?;
    let r_end = *r_list.last().ok_or("empty ancestor chain")?;
    let r_sim = v3_sub(local_offset, tree.anchor_b[tb]);
    let p_target = v3_add(p_sim, m3_mul_v3(r_end, r_sim));

    let mut jac = vec![0.0; 6 * nv];
    for (k, &b) in chain.iter().enumerate() {
        let nv_b = tree.n_v_body[b];
        if nv_b == 0 {
            continue;
        }
        let vo = tree.v_offset[b];
        let p_j = p_list[k];
        let r_j = r_list[k];
        let r_jt = v3_sub(p_target, p_j);

        match tree.joint_type[b] {
            JOINT_FREE_CODE => {
                // qd = [wx_b, wy_b, wz_b, vx_b, vy_b, vz_b]
                for c in 0..3 {
                    let col_dir = [r_j[0][c], r_j[1][c], r_j[2][c]];
                    let jv_ang = v3_cross(col_dir, r_jt);
                    for r in 0..3 {
                        jac[r * nv + (vo + c)] = jv_ang[r];
                        jac[(r + 3) * nv + (vo + c)] = col_dir[r];
                        jac[r * nv + (vo + 3 + c)] = col_dir[r];
                    }
                }
            }
            JOINT_SPHERICAL_CODE => {
                // qd = [wx_b, wy_b, wz_b] in child body frame
                for c in 0..3 {
                    let col_dir = [r_j[0][c], r_j[1][c], r_j[2][c]];
                    let jv = v3_cross(col_dir, r_jt);
                    for r in 0..3 {
                        jac[r * nv + (vo + c)] = jv[r];
                        jac[(r + 3) * nv + (vo + c)] = col_dir[r];
                    }
                }
            }
            JOINT_REVOLUTE_CODE => {
                let ax_w = m3_mul_v3(r_j, v3_unit(tree.axis_local[b]));
                let jv = v3_cross(ax_w, r_jt);
                for r in 0..3 {
                    jac[r * nv + vo] = jv[r];
                    jac[(r + 3) * nv + vo] = ax_w[r];
                }
            }
            JOINT_PRISMATIC_CODE => {
                let ax_w = m3_mul_v3(r_j, v3_unit(tree.axis_local[b]));
                for r in 0..3 {
                    jac[r * nv + vo] = ax_w[r];
                }
            }
            _ => {}
        }
    }

    Ok(jac)
}

/// Exact Recursive Newton-Euler Algorithm returning generalized forces `tau = M(q) * qdd + C(q, qd)`.
/// Supports joint codes `0..=4` (including `JOINT_SPHERICAL_CODE = 4`).
pub fn compute_rnea(
    tree: &ArticulationTreeRs,
    q: &[f64],
    qd: Option<&[f64]>,
    qdd: Option<&[f64]>,
    mass_scale: f64,
) -> Result<Vec<f64>, String> {
    if q.len() != tree.n_q {
        return Err(format!("expected q len {}, got {}", tree.n_q, q.len()));
    }
    let nb = tree.n_bodies;
    let nv = tree.n_v;
    if nv == 0 {
        return Ok(Vec::new());
    }
    if let Some(v) = qd {
        if v.len() != nv {
            return Err(format!("expected qd len {nv}, got {}", v.len()));
        }
    }
    if let Some(a) = qdd {
        if a.len() != nv {
            return Err(format!("expected qdd len {nv}, got {}", a.len()));
        }
    }

    let mut q_w = vec![[0.0, 0.0, 0.0, 1.0]; nb];
    let mut e_rel = vec![m3_eye(); nb];
    let mut r_rel = vec![[0.0; 3]; nb];
    let mut v_b = vec![[0.0; 6]; nb];
    let mut a_b = vec![[0.0; 6]; nb];
    let mut f_b = vec![[0.0; 6]; nb];

    let grav = tree.gravity;
    for b in 0..nb {
        let jt = tree.joint_type[b];
        let par = tree.parent[b];
        let qo = tree.q_offset[b];
        let vo = tree.v_offset[b];

        if jt == JOINT_FREE_CODE {
            let qb = q4_unit([q[qo + 3], q[qo + 4], q[qo + 5], q[qo + 6]]);
            let rb = q4_to_mat3(qb);
            let vb = match qd {
                Some(s) => [s[vo], s[vo + 1], s[vo + 2], s[vo + 3], s[vo + 4], s[vo + 5]],
                None => [0.0; 6],
            };
            let g_b = m3_mul_t_v3(rb, grav);
            let mut ab = [0.0, 0.0, 0.0, -g_b[0], -g_b[1], -g_b[2]];
            if let Some(s) = qdd {
                for k in 0..6 {
                    ab[k] += s[vo + k];
                }
            }
            q_w[b] = qb;
            v_b[b] = vb;
            a_b[b] = ab;
        } else if par < 0 {
            let qb = q4_unit(tree.x_t_quat[b]);
            let rb = q4_to_mat3(qb);
            let g_b = m3_mul_t_v3(rb, grav);
            q_w[b] = qb;
            v_b[b] = [0.0; 6];
            a_b[b] = [0.0, 0.0, 0.0, -g_b[0], -g_b[1], -g_b[2]];
        } else {
            let p_idx = par as usize;
            let q_t = q4_unit(tree.x_t_quat[b]);
            let r_t = tree.x_t_pos[b];
            let ax = v3_unit(tree.axis_local[b]);
            let (q_rel, rp, vj, aj) = match jt {
                JOINT_FIXED_CODE => (q_t, r_t, [0.0; 6], [0.0; 6]),
                JOINT_REVOLUTE_CODE => {
                    let half = 0.5 * q[qo];
                    let s = half.sin();
                    let q_j = [ax[0] * s, ax[1] * s, ax[2] * s, half.cos()];
                    let qdv = qd.map_or(0.0, |v| v[vo]);
                    let qddv = qdd.map_or(0.0, |a| a[vo]);
                    (
                        q4_unit(q4_mul(q_t, q_j)),
                        r_t,
                        [ax[0] * qdv, ax[1] * qdv, ax[2] * qdv, 0.0, 0.0, 0.0],
                        [ax[0] * qddv, ax[1] * qddv, ax[2] * qddv, 0.0, 0.0, 0.0],
                    )
                }
                JOINT_PRISMATIC_CODE => {
                    let rp = v3_add(r_t, v3_scale(q4_rotate(q_t, ax), q[qo]));
                    let qdv = qd.map_or(0.0, |v| v[vo]);
                    let qddv = qdd.map_or(0.0, |a| a[vo]);
                    (
                        q_t,
                        rp,
                        [0.0, 0.0, 0.0, ax[0] * qdv, ax[1] * qdv, ax[2] * qdv],
                        [0.0, 0.0, 0.0, ax[0] * qddv, ax[1] * qddv, ax[2] * qddv],
                    )
                }
                JOINT_SPHERICAL_CODE => {
                    let q_j = q4_unit([q[qo], q[qo + 1], q[qo + 2], q[qo + 3]]);
                    let vj = match qd {
                        Some(v) => [v[vo], v[vo + 1], v[vo + 2], 0.0, 0.0, 0.0],
                        None => [0.0; 6],
                    };
                    let aj = match qdd {
                        Some(a) => [a[vo], a[vo + 1], a[vo + 2], 0.0, 0.0, 0.0],
                        None => [0.0; 6],
                    };
                    (q4_unit(q4_mul(q_t, q_j)), r_t, vj, aj)
                }
                _ => (q_t, r_t, [0.0; 6], [0.0; 6]),
            };

            let r_rel_m = q4_to_mat3(q_rel);
            let eb = m3_transpose(r_rel_m);
            let qb = q4_unit(q4_mul(q_w[p_idx], q_rel));
            let vb = v6_add(plucker_motion(eb, rp, v_b[p_idx]), vj);
            let ab = v6_add(
                v6_add(plucker_motion(eb, rp, a_b[p_idx]), aj),
                spatial_cross_motion(vb, vj),
            );
            q_w[b] = qb;
            e_rel[b] = eb;
            r_rel[b] = rp;
            v_b[b] = vb;
            a_b[b] = ab;
        }

        let i_sp = body_spatial_inertia(tree, b, mass_scale);
        let iv = m6_mul_v6(&i_sp, v_b[b]);
        let ia = m6_mul_v6(&i_sp, a_b[b]);
        f_b[b] = v6_add(ia, spatial_cross_force(v_b[b], iv));
    }

    let mut tau = vec![0.0; nv];
    for b in (0..nb).rev() {
        let jt = tree.joint_type[b];
        let vo = tree.v_offset[b];
        let fb = f_b[b];
        match jt {
            JOINT_FREE_CODE => {
                tau[vo..vo + 6].copy_from_slice(&fb);
            }
            JOINT_SPHERICAL_CODE => {
                tau[vo..vo + 3].copy_from_slice(&fb[..3]);
            }
            JOINT_REVOLUTE_CODE => {
                let ax = v3_unit(tree.axis_local[b]);
                tau[vo] = v3_dot(ax, [fb[0], fb[1], fb[2]]);
            }
            JOINT_PRISMATIC_CODE => {
                let ax = v3_unit(tree.axis_local[b]);
                tau[vo] = v3_dot(ax, [fb[3], fb[4], fb[5]]);
            }
            _ => {}
        }
        let par = tree.parent[b];
        if par >= 0 {
            let p_idx = par as usize;
            let fp = plucker_force(e_rel[b], r_rel[b], fb);
            f_b[p_idx] = v6_add(f_b[p_idx], fp);
        }
    }
    Ok(tau)
}

/// Exact Composite Rigid Body Algorithm returning symmetric `M(q)` (`n_v x n_v` row-major).
/// Supports joint codes `0..=4` (including `JOINT_SPHERICAL_CODE = 4`).
pub fn compute_mass_matrix(
    tree: &ArticulationTreeRs,
    q: &[f64],
    mass_scale: f64,
) -> Result<Vec<f64>, String> {
    if q.len() != tree.n_q {
        return Err(format!("expected q len {}, got {}", tree.n_q, q.len()));
    }
    let nb = tree.n_bodies;
    let nv = tree.n_v;
    if nv == 0 {
        return Ok(Vec::new());
    }

    let mut e_rel = vec![m3_eye(); nb];
    let mut r_rel = vec![[0.0; 3]; nb];
    for b in 0..nb {
        let jt = tree.joint_type[b];
        let par = tree.parent[b];
        let qo = tree.q_offset[b];
        if jt == JOINT_FREE_CODE || par < 0 {
            continue;
        }
        let q_t = q4_unit(tree.x_t_quat[b]);
        let r_t = tree.x_t_pos[b];
        let ax = v3_unit(tree.axis_local[b]);
        let (q_rel, rp) = match jt {
            JOINT_FIXED_CODE => (q_t, r_t),
            JOINT_REVOLUTE_CODE => {
                let half = 0.5 * q[qo];
                let s = half.sin();
                (q4_unit(q4_mul(q_t, [ax[0] * s, ax[1] * s, ax[2] * s, half.cos()])), r_t)
            }
            JOINT_PRISMATIC_CODE => (q_t, v3_add(r_t, v3_scale(q4_rotate(q_t, ax), q[qo]))),
            JOINT_SPHERICAL_CODE => {
                let q_j = q4_unit([q[qo], q[qo + 1], q[qo + 2], q[qo + 3]]);
                (q4_unit(q4_mul(q_t, q_j)), r_t)
            }
            _ => (q_t, r_t),
        };
        e_rel[b] = m3_transpose(q4_to_mat3(q_rel));
        r_rel[b] = rp;
    }

    let mut ic: Vec<[[f64; 6]; 6]> = (0..nb)
        .map(|b| body_spatial_inertia(tree, b, mass_scale))
        .collect();
    for b in (0..nb).rev() {
        let par = tree.parent[b];
        if par >= 0 {
            let p_idx = par as usize;
            let xic = plucker_inertia_xform(e_rel[b], r_rel[b], &ic[b]);
            for r in 0..6 {
                for c in 0..6 {
                    ic[p_idx][r][c] += xic[r][c];
                }
            }
        }
    }

    let mut m_mat = vec![0.0; nv * nv];
    for b in 0..nb {
        let jt = tree.joint_type[b];
        let nv_b = tree.n_v_body[b];
        if nv_b == 0 {
            continue;
        }
        let vo = tree.v_offset[b];
        let mut s_cols: Vec<[f64; 6]> = Vec::with_capacity(nv_b);
        match jt {
            JOINT_FREE_CODE => {
                for k in 0..6 {
                    let mut col = [0.0; 6];
                    col[k] = 1.0;
                    s_cols.push(col);
                }
            }
            JOINT_SPHERICAL_CODE => {
                for k in 0..3 {
                    let mut col = [0.0; 6];
                    col[k] = 1.0;
                    s_cols.push(col);
                }
            }
            JOINT_REVOLUTE_CODE => {
                let ax = v3_unit(tree.axis_local[b]);
                s_cols.push([ax[0], ax[1], ax[2], 0.0, 0.0, 0.0]);
            }
            JOINT_PRISMATIC_CODE => {
                let ax = v3_unit(tree.axis_local[b]);
                s_cols.push([0.0, 0.0, 0.0, ax[0], ax[1], ax[2]]);
            }
            _ => continue,
        }

        for (cb, &sc) in s_cols.iter().enumerate() {
            let mut f = m6_mul_v6(&ic[b], sc);
            // Diagonal block entry
            for (rb, &sr) in s_cols.iter().enumerate() {
                let val = sr[0] * f[0]
                    + sr[1] * f[1]
                    + sr[2] * f[2]
                    + sr[3] * f[3]
                    + sr[4] * f[4]
                    + sr[5] * f[5];
                m_mat[(vo + rb) * nv + (vo + cb)] = val;
            }
            let mut j = b;
            while tree.parent[j] >= 0 {
                f = plucker_force(e_rel[j], r_rel[j], f);
                j = tree.parent[j] as usize;
                let vj = tree.v_offset[j];
                match tree.joint_type[j] {
                    JOINT_FREE_CODE => {
                        for k in 0..6 {
                            m_mat[(vo + cb) * nv + (vj + k)] = f[k];
                            m_mat[(vj + k) * nv + (vo + cb)] = f[k];
                        }
                    }
                    JOINT_SPHERICAL_CODE => {
                        for k in 0..3 {
                            m_mat[(vo + cb) * nv + (vj + k)] = f[k];
                            m_mat[(vj + k) * nv + (vo + cb)] = f[k];
                        }
                    }
                    JOINT_REVOLUTE_CODE => {
                        let ax = v3_unit(tree.axis_local[j]);
                        let val = v3_dot(ax, [f[0], f[1], f[2]]);
                        m_mat[(vo + cb) * nv + vj] = val;
                        m_mat[vj * nv + (vo + cb)] = val;
                    }
                    JOINT_PRISMATIC_CODE => {
                        let ax = v3_unit(tree.axis_local[j]);
                        let val = v3_dot(ax, [f[3], f[4], f[5]]);
                        m_mat[(vo + cb) * nv + vj] = val;
                        m_mat[vj * nv + (vo + cb)] = val;
                    }
                    _ => {}
                }
            }
        }
    }

    // Exact symmetrization
    for r in 0..nv {
        for c in (r + 1)..nv {
            let avg = 0.5 * (m_mat[r * nv + c] + m_mat[c * nv + r]);
            m_mat[r * nv + c] = avg;
            m_mat[c * nv + r] = avg;
        }
    }
    Ok(m_mat)
}

// ============================================================================
// Generalized Coordinate Tangent Error & Retraction
// ============================================================================

/// Compute tangent-space displacement `e` moving `q` toward `q_nominal` (`len = n_v`).
pub fn joint_tangent_error(
    tree: &ArticulationTreeRs,
    q: &[f64],
    q_nominal: &[f64],
) -> Result<Vec<f64>, String> {
    if q.len() != tree.n_q || q_nominal.len() != tree.n_q {
        return Err(format!(
            "expected q and q_nominal len {}, got {} and {}",
            tree.n_q,
            q.len(),
            q_nominal.len()
        ));
    }
    let mut e = vec![0.0; tree.n_v];
    for b in 0..tree.n_bodies {
        if tree.n_v_body[b] == 0 {
            continue;
        }
        let qo = tree.q_offset[b];
        let vo = tree.v_offset[b];
        match tree.joint_type[b] {
            JOINT_FREE_CODE => {
                let p_cur = [q[qo], q[qo + 1], q[qo + 2]];
                let q_cur = q4_unit([q[qo + 3], q[qo + 4], q[qo + 5], q[qo + 6]]);
                let p_nom = [q_nominal[qo], q_nominal[qo + 1], q_nominal[qo + 2]];
                let q_nom = q4_unit([
                    q_nominal[qo + 3],
                    q_nominal[qo + 4],
                    q_nominal[qo + 5],
                    q_nominal[qo + 6],
                ]);
                let q_inv = q4_conj(q_cur);
                let e_rot = stable_logq(q4_mul(q_inv, q_nom));
                let e_lin = q4_rotate(q_inv, v3_sub(p_nom, p_cur));
                e[vo..vo + 3].copy_from_slice(&e_rot);
                e[vo + 3..vo + 6].copy_from_slice(&e_lin);
            }
            JOINT_SPHERICAL_CODE => {
                let q_cur = q4_unit([q[qo], q[qo + 1], q[qo + 2], q[qo + 3]]);
                let q_nom = q4_unit([
                    q_nominal[qo],
                    q_nominal[qo + 1],
                    q_nominal[qo + 2],
                    q_nominal[qo + 3],
                ]);
                let e_rot = stable_logq(q4_mul(q4_conj(q_cur), q_nom));
                e[vo..vo + 3].copy_from_slice(&e_rot);
            }
            JOINT_REVOLUTE_CODE | JOINT_PRISMATIC_CODE => {
                e[vo] = q_nominal[qo] - q[qo];
            }
            _ => {}
        }
    }
    Ok(e)
}

/// Retract tangent step `dq` (`n_v`) onto `q` (`n_q`) with 1-DoF bounds & spherical cone clamping.
pub fn integrate_generalized_coords(
    tree: &ArticulationTreeRs,
    q: &[f64],
    dq: &[f64],
) -> Result<Vec<f64>, String> {
    if q.len() != tree.n_q || dq.len() != tree.n_v {
        return Err(format!(
            "expected q len {}, dq len {}, got {} and {}",
            tree.n_q,
            tree.n_v,
            q.len(),
            dq.len()
        ));
    }
    let mut q_new = q.to_vec();
    for b in 0..tree.n_bodies {
        if tree.n_q_body[b] == 0 {
            continue;
        }
        let qo = tree.q_offset[b];
        let vo = tree.v_offset[b];
        match tree.joint_type[b] {
            JOINT_FREE_CODE => {
                let p_old = [q[qo], q[qo + 1], q[qo + 2]];
                let q_old = q4_unit([q[qo + 3], q[qo + 4], q[qo + 5], q[qo + 6]]);
                let dv_ang = [dq[vo], dq[vo + 1], dq[vo + 2]];
                let dv_lin = [dq[vo + 3], dq[vo + 4], dq[vo + 5]];
                let p_next = v3_add(p_old, q4_rotate(q_old, dv_lin));
                let q_next = q4_unit(q4_mul(q_old, exp_rotvec(dv_ang)));
                q_new[qo..qo + 3].copy_from_slice(&p_next);
                q_new[qo + 3..qo + 7].copy_from_slice(&q_next);
            }
            JOINT_SPHERICAL_CODE => {
                let q_old = q4_unit([q[qo], q[qo + 1], q[qo + 2], q[qo + 3]]);
                let dv = [dq[vo], dq[vo + 1], dq[vo + 2]];
                let mut q_next = q4_unit(q4_mul(q_old, exp_rotvec(dv)));
                if tree.has_limits[b] && tree.q_max[b] < 1e8 && qo + 4 <= tree.q_default.len() {
                    let q_ref = q4_unit([
                        tree.q_default[qo],
                        tree.q_default[qo + 1],
                        tree.q_default[qo + 2],
                        tree.q_default[qo + 3],
                    ]);
                    let rotvec = stable_logq(q4_mul(q4_conj(q_ref), q_next));
                    let theta = v3_norm(rotvec);
                    let theta_max = tree.q_max[b].max(0.0);
                    if theta > theta_max {
                        let scale = theta_max / theta.max(1e-12);
                        q_next = q4_unit(q4_mul(q_ref, exp_rotvec(v3_scale(rotvec, scale))));
                    }
                }
                q_new[qo..qo + 4].copy_from_slice(&q_next);
            }
            JOINT_REVOLUTE_CODE | JOINT_PRISMATIC_CODE => {
                let mut val = q[qo] + dq[vo];
                if tree.has_limits[b]
                    && tree.q_min[b].is_finite()
                    && tree.q_max[b].is_finite()
                    && tree.q_min[b] <= tree.q_max[b]
                {
                    val = val.clamp(tree.q_min[b], tree.q_max[b]);
                }
                q_new[qo] = val;
            }
            _ => {}
        }
    }
    Ok(q_new)
}

// ============================================================================
// Differential Inverse Kinematics (Single + Rayon Batch)
// ============================================================================

/// Task command space for IK and Operational Space Control.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum IkCommandType {
    Pose,
    Position,
}

/// Differential IK linear solver backend matching `flexgraph.control.diff_ik`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum IkMethod {
    Dls,
    Pinv,
    Svd,
    Transpose,
}

/// Configuration for single or batched differential inverse kinematics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DiffIkConfig {
    pub command_type: IkCommandType,
    pub ik_method: IkMethod,
    pub lambda_val: f64,
    pub k_val: f64,
    pub min_singular_value: f64,
    pub rcond: f64,
    pub adaptive_transpose: bool,
    pub max_alpha: f64,
    pub nullspace_gain: f64,
    pub pos_gain: f64,
    pub rot_gain: f64,
    pub max_step_norm: Option<f64>,
    pub local_offset: [f64; 3],
    pub is_graph_body: bool,
}

impl Default for DiffIkConfig {
    fn default() -> Self {
        Self {
            command_type: IkCommandType::Pose,
            ik_method: IkMethod::Dls,
            lambda_val: 0.05,
            k_val: 1.0,
            min_singular_value: 1e-5,
            rcond: 1e-4,
            adaptive_transpose: true,
            max_alpha: 2.0,
            nullspace_gain: 0.0,
            pos_gain: 1.0,
            rot_gain: 1.0,
            max_step_norm: None,
            local_offset: [0.0; 3],
            is_graph_body: false,
        }
    }
}

/// Target end-effector position/pose in world frame (`quat_xyzw` ignored in `Position` mode).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiffIkTarget {
    pub pos: [f64; 3],
    pub quat_xyzw: [f64; 4],
}

impl DiffIkTarget {
    #[inline]
    pub fn position(pos: [f64; 3]) -> Self {
        Self {
            pos,
            quat_xyzw: [0.0, 0.0, 0.0, 1.0],
        }
    }

    #[inline]
    pub fn pose(pos: [f64; 3], quat_xyzw: [f64; 4]) -> Self {
        Self { pos, quat_xyzw }
    }
}

/// Output of one differential IK step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiffIkResult {
    pub q_des: Vec<f64>,
    pub dq: Vec<f64>,
    pub pos_err_norm: f64,
    pub rot_err_norm: f64,
}

/// Perform one damped-least-squares / SVD / pinv / transpose differential IK step.
pub fn solve_diff_ik_step(
    tree: &ArticulationTreeRs,
    q: &[f64],
    body_idx: usize,
    target: &DiffIkTarget,
    cfg: &DiffIkConfig,
    q_nominal: Option<&[f64]>,
    joint_mask: Option<&[f64]>,
) -> Result<DiffIkResult, String> {
    let nv = tree.n_v;
    let (p_cur, q_cur) = compute_body_fk(tree, q, body_idx, cfg.local_offset, cfg.is_graph_body)?;
    let j_full = compute_body_jacobian(tree, q, body_idx, cfg.local_offset, cfg.is_graph_body)?;

    let raw_pos_err = v3_sub(target.pos, p_cur);
    let pos_err_norm = v3_norm(raw_pos_err);
    let pos_err = v3_scale(raw_pos_err, cfg.pos_gain);

    let (m, dx, j_task, rot_err_norm): (usize, Vec<f64>, Vec<f64>, f64) = match cfg.command_type {
        IkCommandType::Position => (
            3,
            pos_err.to_vec(),
            j_full[..3 * nv].to_vec(),
            0.0,
        ),
        IkCommandType::Pose => {
            let q_des = q4_unit(target.quat_xyzw);
            let raw_rot_err = stable_logq(q4_mul(q_des, q4_conj(q_cur)));
            let rot_norm = v3_norm(raw_rot_err);
            let rot_err = v3_scale(raw_rot_err, cfg.rot_gain);
            let dx = vec![
                pos_err[0], pos_err[1], pos_err[2], rot_err[0], rot_err[1], rot_err[2],
            ];
            (6, dx, j_full, rot_norm)
        }
    };

    if nv == 0 {
        return Ok(DiffIkResult {
            q_des: q.to_vec(),
            dq: Vec::new(),
            pos_err_norm,
            rot_err_norm,
        });
    }

    if let Some(mask) = joint_mask {
        if mask.len() != nv {
            return Err(format!("joint_mask expected len {nv}, got {}", mask.len()));
        }
    }

    let mut j_eff = j_task;
    if let Some(mask) = joint_mask {
        for r in 0..m {
            for c in 0..nv {
                j_eff[r * nv + c] *= mask[c];
            }
        }
    }

    let e_null: Option<Vec<f64>> = if cfg.nullspace_gain > 0.0 {
        let nom = q_nominal.unwrap_or(&tree.q_default);
        let mut en = joint_tangent_error(tree, q, nom)?;
        if let Some(mask) = joint_mask {
            for c in 0..nv {
                en[c] *= mask[c];
            }
        }
        Some(en)
    } else {
        None
    };

    let mut dq = match cfg.ik_method {
        IkMethod::Dls => {
            if !cfg.lambda_val.is_finite() {
                return Err(format!("lambda_val must be finite, got {}", cfg.lambda_val));
            }
            let lam2 = cfg.lambda_val * cfg.lambda_val;
            let mut a = vec![0.0; m * m];
            for r in 0..m {
                for c in 0..m {
                    let mut sum = 0.0;
                    for k in 0..nv {
                        sum += j_eff[r * nv + k] * j_eff[c * nv + k];
                    }
                    a[r * m + c] = sum + if r == c { lam2 } else { 0.0 };
                }
            }
            if let (true, Some(en)) = (cfg.nullspace_gain > 0.0, e_null.as_deref()) {
                let rhs_cols = 1 + nv;
                let mut rhs = vec![0.0; m * rhs_cols];
                for r in 0..m {
                    rhs[r * rhs_cols] = dx[r];
                    for c in 0..nv {
                        rhs[r * rhs_cols + 1 + c] = j_eff[r * nv + c];
                    }
                }
                let sol = solve_linear_multi_rhs(&a, &rhs, m, rhs_cols)?;
                // Primary term J^T sol_dx
                let mut dq_out = vec![0.0; nv];
                for c in 0..nv {
                    let mut acc = 0.0;
                    for r in 0..m {
                        acc += j_eff[r * nv + c] * sol[r * rhs_cols];
                    }
                    dq_out[c] = acc;
                }
                // Nullspace term (I - J^T A^-1 J) e_null computed as e_null - J^T (sol_J * e_null)
                let mut y = vec![0.0; m];
                for r in 0..m {
                    let mut acc = 0.0;
                    for c in 0..nv {
                        acc += sol[r * rhs_cols + 1 + c] * en[c];
                    }
                    y[r] = acc;
                }
                for c in 0..nv {
                    let mut proj = 0.0;
                    for r in 0..m {
                        proj += j_eff[r * nv + c] * y[r];
                    }
                    dq_out[c] += cfg.nullspace_gain * (en[c] - proj);
                }
                dq_out
            } else {
                let sol = solve_linear_multi_rhs(&a, &dx, m, 1)?;
                let mut dq_out = vec![0.0; nv];
                for c in 0..nv {
                    let mut acc = 0.0;
                    for r in 0..m {
                        acc += j_eff[r * nv + c] * sol[r];
                    }
                    dq_out[c] = acc;
                }
                dq_out
            }
        }
        IkMethod::Svd => svd_solve_and_nullspace(
            &j_eff,
            m,
            nv,
            &dx,
            e_null.as_deref(),
            cfg.k_val,
            cfg.nullspace_gain,
            cfg.min_singular_value,
            false,
        ),
        IkMethod::Pinv => svd_solve_and_nullspace(
            &j_eff,
            m,
            nv,
            &dx,
            e_null.as_deref(),
            cfg.k_val,
            cfg.nullspace_gain,
            cfg.rcond,
            true,
        ),
        IkMethod::Transpose => {
            let mut g = vec![0.0; nv];
            for c in 0..nv {
                let mut acc = 0.0;
                for r in 0..m {
                    acc += j_eff[r * nv + c] * dx[r];
                }
                g[c] = acc;
            }
            let gain = if cfg.adaptive_transpose {
                let g2: f64 = g.iter().map(|v| v * v).sum();
                let mut jg2 = 0.0;
                for r in 0..m {
                    let mut jg_r = 0.0;
                    for c in 0..nv {
                        jg_r += j_eff[r * nv + c] * g[c];
                    }
                    jg2 += jg_r * jg_r;
                }
                let max_a = if cfg.max_alpha.is_finite() {
                    cfg.max_alpha.max(0.0)
                } else {
                    0.0
                };
                let alpha = (g2 / jg2.max(1e-12)).min(max_a);
                cfg.k_val * alpha
            } else {
                cfg.k_val
            };
            let mut dq_out: Vec<f64> = g.iter().map(|v| gain * v).collect();
            if let (true, Some(en)) = (cfg.nullspace_gain > 0.0, e_null.as_deref()) {
                let zero_dx = vec![0.0; m];
                let ns_part = svd_solve_and_nullspace(
                    &j_eff,
                    m,
                    nv,
                    &zero_dx,
                    Some(en),
                    1.0,
                    cfg.nullspace_gain,
                    cfg.rcond,
                    true,
                );
                for c in 0..nv {
                    dq_out[c] += ns_part[c];
                }
            }
            dq_out
        }
    };

    if let Some(mask) = joint_mask {
        for c in 0..nv {
            dq[c] *= mask[c];
        }
    }
    if let Some(max_n) = cfg.max_step_norm {
        let norm = dq.iter().map(|v| v * v).sum::<f64>().sqrt();
        if max_n.is_finite() && max_n >= 0.0 && norm.is_finite() && norm > max_n && norm > 1e-12 {
            let s = max_n / norm;
            for v in &mut dq {
                *v *= s;
            }
        }
    }

    let q_des = integrate_generalized_coords(tree, q, &dq)?;
    Ok(DiffIkResult {
        q_des,
        dq,
        pos_err_norm,
        rot_err_norm,
    })
}

/// Rayon-batched differential IK over `batch = targets.len()` independent configurations.
///
/// `q_batch` must have length `batch * tree.n_q`.
/// `q_nominal_batch` (if provided) accepts length `tree.n_q` (broadcast) or `batch * tree.n_q`.
pub fn solve_diff_ik_batch(
    tree: &ArticulationTreeRs,
    q_batch: &[f64],
    body_idx: usize,
    targets: &[DiffIkTarget],
    cfg: &DiffIkConfig,
    q_nominal_batch: Option<&[f64]>,
    joint_mask: Option<&[f64]>,
) -> Result<Vec<DiffIkResult>, String> {
    let batch = targets.len();
    let nq = tree.n_q;
    if q_batch.len() != batch * nq {
        return Err(format!(
            "q_batch expected len {}, got {}",
            batch * nq,
            q_batch.len()
        ));
    }
    let nom_bcast = match q_nominal_batch {
        None => false,
        Some(nom) if nom.len() == nq => true,
        Some(nom) if nom.len() == batch * nq => false,
        Some(nom) => {
            return Err(format!(
                "q_nominal_batch expected len {nq} or {}, got {}",
                batch * nq,
                nom.len()
            ));
        }
    };

    (0..batch)
        .into_par_iter()
        .map(|b| {
            let q = &q_batch[b * nq..(b + 1) * nq];
            let q_nom = q_nominal_batch.map(|nom| {
                if nom_bcast {
                    &nom[..nq]
                } else {
                    &nom[b * nq..(b + 1) * nq]
                }
            });
            solve_diff_ik_step(tree, q, body_idx, &targets[b], cfg, q_nom, joint_mask)
        })
        .collect()
}

// ============================================================================
// Operational Space Control (Khatib 1987)
// ============================================================================

/// Configuration for Operational Space Control (OSC).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OscConfig {
    pub command_type: IkCommandType,
    pub motion_stiffness: [f64; 3],
    pub motion_damping_ratio: [f64; 3],
    pub rot_stiffness: Option<[f64; 3]>,
    pub rot_damping_ratio: Option<[f64; 3]>,
    pub nullspace_stiffness: f64,
    pub nullspace_damping: f64,
    pub regularization: f64,
    pub inertial_decoupling: bool,
    pub gravity_compensation: bool,
}

impl Default for OscConfig {
    fn default() -> Self {
        Self {
            command_type: IkCommandType::Pose,
            motion_stiffness: [150.0; 3],
            motion_damping_ratio: [1.0; 3],
            rot_stiffness: None,
            rot_damping_ratio: None,
            nullspace_stiffness: 10.0,
            nullspace_damping: 2.0,
            regularization: 1e-6,
            inertial_decoupling: true,
            gravity_compensation: true,
        }
    }
}

/// Output of Operational Space Control containing joint torques and task-space operators.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OscOutput {
    pub tau: Vec<f64>,
    pub lambda: Vec<f64>,
    pub j_bar: Vec<f64>,
    pub n_t: Vec<f64>,
    pub f_task: Vec<f64>,
    pub a_task_des: Vec<f64>,
    pub task_dim: usize,
}

/// Compute dynamically consistent Operational Space Control torque:
/// - `Lambda = inv(J M^-1 J^T + reg * I_m)`
/// - `J_bar  = M^-1 J^T Lambda`
/// - `N_T    = I_nv - J^T J_bar^T`
/// - `tau    = J^T (Lambda a_eff) + N_T tau_null + c_bias`
pub fn compute_osc_torque(
    m_mat: &[f64],
    c_bias: &[f64],
    j_task: &[f64],
    task_dim: usize,
    nv: usize,
    a_task_des: &[f64],
    tau_null: Option<&[f64]>,
    j_dot_qd: Option<&[f64]>,
    cfg: &OscConfig,
) -> Result<OscOutput, String> {
    if m_mat.len() != nv * nv {
        return Err(format!("m_mat expected len {}, got {}", nv * nv, m_mat.len()));
    }
    if c_bias.len() != nv {
        return Err(format!("c_bias expected len {nv}, got {}", c_bias.len()));
    }
    if j_task.len() != task_dim * nv {
        return Err(format!(
            "j_task expected len {}, got {}",
            task_dim * nv,
            j_task.len()
        ));
    }
    if a_task_des.len() != task_dim {
        return Err(format!(
            "a_task_des expected len {task_dim}, got {}",
            a_task_des.len()
        ));
    }
    if let Some(tn) = tau_null {
        if tn.len() != nv {
            return Err(format!("tau_null expected len {nv}, got {}", tn.len()));
        }
    }
    if let Some(jdq) = j_dot_qd {
        if jdq.len() != task_dim {
            return Err(format!("j_dot_qd expected len {task_dim}, got {}", jdq.len()));
        }
    }

    let m = task_dim;
    if nv == 0 || m == 0 {
        return Ok(OscOutput {
            tau: vec![0.0; nv],
            lambda: vec![0.0; m * m],
            j_bar: vec![0.0; nv * m],
            n_t: vec![0.0; nv * nv],
            f_task: vec![0.0; m],
            a_task_des: a_task_des.to_vec(),
            task_dim: m,
        });
    }

    // Solve M * M_inv_JT = J^T (nv x m)
    let mut j_t = vec![0.0; nv * m];
    for r in 0..m {
        for c in 0..nv {
            j_t[c * m + r] = j_task[r * nv + c];
        }
    }
    let m_inv_jt = solve_linear_multi_rhs(m_mat, &j_t, nv, m)?;

    // A_reg = J * M_inv_JT + reg * I_m
    let reg = if cfg.regularization.is_finite() {
        cfg.regularization.max(0.0)
    } else {
        1e-6
    };
    let mut a_reg = vec![0.0; m * m];
    for r in 0..m {
        for c in 0..m {
            let mut sum = 0.0;
            for k in 0..nv {
                sum += j_task[r * nv + k] * m_inv_jt[k * m + c];
            }
            a_reg[r * m + c] = sum + if r == c { reg } else { 0.0 };
        }
    }

    let mut eye_m = vec![0.0; m * m];
    for i in 0..m {
        eye_m[i * m + i] = 1.0;
    }
    let mut lambda = match solve_linear_multi_rhs(&a_reg, &eye_m, m, m) {
        Ok(l) => l,
        Err(_) => {
            if !a_reg.iter().all(|v| v.is_finite()) {
                return Err("non-finite operational-space matrix A_reg".to_string());
            }
            // Damped Tikhonov SVD fallback for singular J M^-1 J^T
            let svd = thin_svd(&a_reg, m, m);
            let s_max = svd.s.iter().copied().fold(0.0_f64, f64::max);
            if !s_max.is_finite() {
                return Err("non-finite singular value in operational-space matrix".to_string());
            }
            let damp = reg.max(1e-4 * s_max.max(1.0));
            let damp2 = damp * damp;
            let r = svd.rank;
            let mut lam_fb = vec![0.0; m * m];
            for i in 0..m {
                for j in 0..m {
                    let mut sum = 0.0;
                    for k in 0..r {
                        let s = svd.s[k];
                        if s > 1e-15 * s_max {
                            let s_inv = s / (s * s + damp2);
                            sum += svd.v[i * r + k] * s_inv * svd.u[j * r + k];
                        }
                    }
                    lam_fb[i * m + j] = sum;
                }
            }
            lam_fb
        }
    };
    // Symmetrize Lambda
    for r in 0..m {
        for c in (r + 1)..m {
            let avg = 0.5 * (lambda[r * m + c] + lambda[c * m + r]);
            lambda[r * m + c] = avg;
            lambda[c * m + r] = avg;
        }
    }

    // J_bar = M_inv_JT * Lambda (nv x m)
    let mut j_bar = vec![0.0; nv * m];
    for r in 0..nv {
        for c in 0..m {
            let mut sum = 0.0;
            for k in 0..m {
                sum += m_inv_jt[r * m + k] * lambda[k * m + c];
            }
            j_bar[r * m + c] = sum;
        }
    }

    // N_T = I_nv - J^T * J_bar^T (nv x nv)
    let mut n_t = vec![0.0; nv * nv];
    for r in 0..nv {
        for c in 0..nv {
            let mut sum = 0.0;
            for k in 0..m {
                sum += j_task[k * nv + r] * j_bar[c * m + k];
            }
            n_t[r * nv + c] = if r == c { 1.0 - sum } else { -sum };
        }
    }

    let mut a_eff = a_task_des.to_vec();
    if let Some(jdq) = j_dot_qd {
        for r in 0..m {
            a_eff[r] -= jdq[r];
        }
    }

    let f_task = if cfg.inertial_decoupling {
        let mut ft = vec![0.0; m];
        for r in 0..m {
            let mut sum = 0.0;
            for c in 0..m {
                sum += lambda[r * m + c] * a_eff[c];
            }
            ft[r] = sum;
        }
        ft
    } else {
        a_eff
    };

    let mut tau = vec![0.0; nv];
    for r in 0..nv {
        let mut task_term = 0.0;
        for k in 0..m {
            task_term += j_task[k * nv + r] * f_task[k];
        }
        tau[r] = task_term;
    }

    if let Some(tn) = tau_null {
        for r in 0..nv {
            let mut ns_term = 0.0;
            for c in 0..nv {
                ns_term += n_t[r * nv + c] * tn[c];
            }
            tau[r] += ns_term;
        }
    }

    if cfg.gravity_compensation {
        for r in 0..nv {
            tau[r] += c_bias[r];
        }
    }

    Ok(OscOutput {
        tau,
        lambda,
        j_bar,
        n_t,
        f_task,
        a_task_des: a_task_des.to_vec(),
        task_dim: m,
    })
}

/// End-to-end Operational Space Control from generalized state `(q, qd)` and target pose/position.
#[allow(clippy::too_many_arguments)]
pub fn compute_osc_torque_from_state(
    tree: &ArticulationTreeRs,
    q: &[f64],
    qd: &[f64],
    body_idx: usize,
    local_offset: [f64; 3],
    is_graph_body: bool,
    target: &DiffIkTarget,
    q_nominal: Option<&[f64]>,
    j_dot_qd: Option<&[f64]>,
    cfg: &OscConfig,
) -> Result<OscOutput, String> {
    let nv = tree.n_v;
    let (p_cur, q_cur) = compute_body_fk(tree, q, body_idx, local_offset, is_graph_body)?;
    let j_full = compute_body_jacobian(tree, q, body_idx, local_offset, is_graph_body)?;
    let m_mat = compute_mass_matrix(tree, q, 1.0)?;
    let c_bias = compute_rnea(tree, q, Some(qd), None, 1.0)?;

    let (m, j_task) = match cfg.command_type {
        IkCommandType::Position => (3, j_full[..3 * nv].to_vec()),
        IkCommandType::Pose => (6, j_full),
    };

    let mut v_cur = vec![0.0; m];
    for r in 0..m {
        let mut s = 0.0;
        for c in 0..nv {
            s += j_task[r * nv + c] * qd[c];
        }
        v_cur[r] = s;
    }

    let e_pos = v3_sub(target.pos, p_cur);
    let mut a_des = Vec::with_capacity(m);
    for k in 0..3 {
        let kp = cfg.motion_stiffness[k];
        let kd = 2.0 * cfg.motion_damping_ratio[k] * kp.max(0.0).sqrt();
        a_des.push(kp * e_pos[k] - kd * v_cur[k]);
    }
    if m == 6 {
        let kp_r = cfg.rot_stiffness.unwrap_or(cfg.motion_stiffness);
        let zr = cfg.rot_damping_ratio.unwrap_or(cfg.motion_damping_ratio);
        let e_rot = stable_logq(q4_mul(q4_unit(target.quat_xyzw), q4_conj(q_cur)));
        for k in 0..3 {
            let kp = kp_r[k];
            let kd = 2.0 * zr[k] * kp.max(0.0).sqrt();
            a_des.push(kp * e_rot[k] - kd * v_cur[3 + k]);
        }
    }

    let mut tau_null = vec![0.0; nv];
    if cfg.nullspace_stiffness > 0.0 {
        let nom = q_nominal.unwrap_or(&tree.q_default);
        let e_q = joint_tangent_error(tree, q, nom)?;
        for c in 0..nv {
            tau_null[c] += cfg.nullspace_stiffness * e_q[c];
        }
    }
    if cfg.nullspace_damping > 0.0 {
        for c in 0..nv {
            tau_null[c] -= cfg.nullspace_damping * qd[c];
        }
    }

    compute_osc_torque(
        &m_mat,
        &c_bias,
        &j_task,
        m,
        nv,
        &a_des,
        Some(&tau_null),
        j_dot_qd,
        cfg,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::featherstone::{
        build_go2_tree_rs, compile_articulation_topology, GraphTopologyInput, TopoActuatorInput,
        TopoBodyInput, TopoJointInput,
    };
    use std::collections::BTreeMap;

    fn build_2link_planar_arm() -> ArticulationTreeRs {
        let input = GraphTopologyInput {
            name: "arm2".into(),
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
                    mass_kg: 1.5,
                    inertia_diag: [0.02, 0.05, 0.05],
                    inertia_mat3: None,
                    rest_pose_7d: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    fixed: false,
                    collision_radius_m: 0.0,
                    com_local: [0.25, 0.0, 0.0],
                    rayleigh_alpha: 0.0,
                },
                TopoBodyInput {
                    name: "link2".into(),
                    mass_kg: 1.0,
                    inertia_diag: [0.01, 0.03, 0.03],
                    inertia_mat3: None,
                    rest_pose_7d: [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    fixed: false,
                    collision_radius_m: 0.0,
                    com_local: [0.2, 0.0, 0.0],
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
                    axis_local: [0.0, 0.0, 1.0],
                    rel_pose_quat: [0.0, 0.0, 0.0, 1.0],
                    actuator_idx: 0,
                    kp: 100.0,
                    kd: 10.0,
                    tau_max: 50.0,
                    omega_max: 10.0,
                    limits: Some([-3.0, 3.0]),
                },
                TopoJointInput {
                    name: "j2".into(),
                    body_a: 1,
                    body_b: 2,
                    joint_type: "revolute".into(),
                    anchor_a: [0.5, 0.0, 0.0],
                    anchor_b: [0.0, 0.0, 0.0],
                    axis_local: [0.0, 0.0, 1.0],
                    rel_pose_quat: [0.0, 0.0, 0.0, 1.0],
                    actuator_idx: 1,
                    kp: 100.0,
                    kd: 10.0,
                    tau_max: 50.0,
                    omega_max: 10.0,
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
        compile_articulation_topology(&input).unwrap()
    }

    fn build_spherical_pendulum() -> ArticulationTreeRs {
        let mut tree = build_2link_planar_arm();
        // Convert joint on body 1 to spherical (code 4) and shift body 2 offsets accordingly.
        let mut q_off = 0usize;
        let mut v_off = 0usize;
        for b in 0..tree.n_bodies {
            if b == 1 {
                tree.joint_type[b] = JOINT_SPHERICAL_CODE;
                tree.n_q_body[b] = 4;
                tree.n_v_body[b] = 3;
                tree.has_limits[b] = true;
                tree.q_min[b] = 0.0;
                tree.q_max[b] = 1.2;
            }
            tree.q_offset[b] = q_off;
            tree.v_offset[b] = v_off;
            q_off += tree.n_q_body[b];
            v_off += tree.n_v_body[b];
        }
        tree.n_q = q_off;
        tree.n_v = v_off;
        tree.q_default = vec![0.0, 0.0, 0.0, 1.0, 0.2];
        tree
    }

    #[test]
    fn test_jacobian_matches_finite_differences_go2_and_spherical() {
        let go2 = build_go2_tree_rs(25.0, 0.5, 0.8);
        let q = go2.q_default.clone();
        let qd: Vec<f64> = (0..go2.n_v).map(|i| 0.17 * ((i as f64) * 1.3 + 0.5).sin()).collect();
        let eps = 1e-7;
        let off = [0.02, -0.01, -0.18];

        // Check FL_calf (body index 3 in Go2 tree)
        let body_idx = 3;
        let (p0, q0) = compute_body_fk(&go2, &q, body_idx, off, false).unwrap();
        let jac = compute_body_jacobian(&go2, &q, body_idx, off, false).unwrap();

        let dq_p: Vec<f64> = qd.iter().map(|v| v * eps).collect();
        let dq_m: Vec<f64> = qd.iter().map(|v| -v * eps).collect();
        let q_p = integrate_generalized_coords(&go2, &q, &dq_p).unwrap();
        let q_m = integrate_generalized_coords(&go2, &q, &dq_m).unwrap();
        let (pp, qp) = compute_body_fk(&go2, &q_p, body_idx, off, false).unwrap();
        let (pm, qm) = compute_body_fk(&go2, &q_m, body_idx, off, false).unwrap();

        let v_fd = v3_scale(v3_sub(pp, pm), 0.5 / eps);
        let w_fd = v3_scale(stable_logq(q4_mul(qp, q4_conj(qm))), 0.5 / eps);
        let _ = q0;
        let _ = p0;

        for r in 0..3 {
            let mut jv = 0.0;
            let mut jw = 0.0;
            for c in 0..go2.n_v {
                jv += jac[r * go2.n_v + c] * qd[c];
                jw += jac[(r + 3) * go2.n_v + c] * qd[c];
            }
            assert!((jv - v_fd[r]).abs() < 1e-6, "lin[{r}]: {jv} vs {v_fd:?}");
            assert!((jw - w_fd[r]).abs() < 1e-6, "ang[{r}]: {jw} vs {w_fd:?}");
        }

        // Check spherical joint Jacobian parity
        let sph = build_spherical_pendulum();
        let qs = vec![0.1, -0.15, 0.2, 0.96, 0.4];
        let q_norm = {
            let u = q4_unit([qs[0], qs[1], qs[2], qs[3]]);
            vec![u[0], u[1], u[2], u[3], qs[4]]
        };
        let qds = vec![0.4, -0.3, 0.25, -0.6];
        let jac_s = compute_body_jacobian(&sph, &q_norm, 2, [0.4, 0.0, 0.0], false).unwrap();
        let sp_p = integrate_generalized_coords(&sph, &q_norm, &qds.iter().map(|v| v * eps).collect::<Vec<_>>()).unwrap();
        let sp_m = integrate_generalized_coords(&sph, &q_norm, &qds.iter().map(|v| -v * eps).collect::<Vec<_>>()).unwrap();
        let (pp, qp) = compute_body_fk(&sph, &sp_p, 2, [0.4, 0.0, 0.0], false).unwrap();
        let (pm, qm) = compute_body_fk(&sph, &sp_m, 2, [0.4, 0.0, 0.0], false).unwrap();
        let v_fd = v3_scale(v3_sub(pp, pm), 0.5 / eps);
        let w_fd = v3_scale(stable_logq(q4_mul(qp, q4_conj(qm))), 0.5 / eps);
        for r in 0..3 {
            let mut jv = 0.0;
            let mut jw = 0.0;
            for c in 0..sph.n_v {
                jv += jac_s[r * sph.n_v + c] * qds[c];
                jw += jac_s[(r + 3) * sph.n_v + c] * qds[c];
            }
            assert!((jv - v_fd[r]).abs() < 1e-6);
            assert!((jw - w_fd[r]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_rnea_matches_mass_matrix_times_qdd_plus_bias() {
        let go2 = build_go2_tree_rs(25.0, 0.5, 0.8);
        let nv = go2.n_v;
        let q = go2.q_default.clone();
        let qd: Vec<f64> = (0..nv).map(|i| 0.23 * ((i as f64) * 0.7).cos()).collect();
        let qdd: Vec<f64> = (0..nv).map(|i| -0.41 * ((i as f64) * 1.1 + 0.3).sin()).collect();

        let tau_full = compute_rnea(&go2, &q, Some(&qd), Some(&qdd), 1.0).unwrap();
        let c_bias = compute_rnea(&go2, &q, Some(&qd), None, 1.0).unwrap();
        let m_mat = compute_mass_matrix(&go2, &q, 1.0).unwrap();

        for r in 0..nv {
            let mut mqdd = 0.0;
            for c in 0..nv {
                mqdd += m_mat[r * nv + c] * qdd[c];
            }
            assert!(
                (tau_full[r] - (mqdd + c_bias[r])).abs() < 1e-11,
                "Go2 RNEA mismatch at dof {r}: {} vs {}",
                tau_full[r],
                mqdd + c_bias[r]
            );
        }

        // Verify spherical-joint tree RNEA == M(q) * qdd + C(q, qd)
        let sph = build_spherical_pendulum();
        let u = q4_unit([0.12, -0.08, 0.15, 0.97]);
        let qs = [u[0], u[1], u[2], u[3], -0.35];
        let qds = [0.2, -0.5, 0.1, 0.7];
        let qdds = [-0.4, 0.3, 0.6, -0.9];
        let tf = compute_rnea(&sph, &qs, Some(&qds), Some(&qdds), 1.0).unwrap();
        let cb = compute_rnea(&sph, &qs, Some(&qds), None, 1.0).unwrap();
        let ms = compute_mass_matrix(&sph, &qs, 1.0).unwrap();
        for r in 0..sph.n_v {
            let mut mqdd = 0.0;
            for c in 0..sph.n_v {
                mqdd += ms[r * sph.n_v + c] * qdds[c];
            }
            assert!((tf[r] - (mqdd + cb[r])).abs() < 1e-11);
        }
    }

    #[test]
    fn test_diff_ik_convergence_2link_and_batch_and_methods() {
        let arm = build_2link_planar_arm();
        let q_target = [0.55, -0.85];
        let off = [0.4, 0.0, 0.0];
        let (p_goal, _) = compute_body_fk(&arm, &q_target, 2, off, false).unwrap();

        for method in [IkMethod::Dls, IkMethod::Pinv, IkMethod::Svd, IkMethod::Transpose] {
            let cfg = DiffIkConfig {
                command_type: IkCommandType::Position,
                ik_method: method,
                lambda_val: 0.02,
                k_val: 0.8,
                local_offset: off,
                ..Default::default()
            };
            let mut q = vec![0.1, -0.2];
            let target = DiffIkTarget::position(p_goal);
            let n_iters = if method == IkMethod::Transpose { 300 } else { 60 };
            for _ in 0..n_iters {
                let res = solve_diff_ik_step(&arm, &q, 2, &target, &cfg, None, None).unwrap();
                q = res.q_des;
            }
            let (p_end, _) = compute_body_fk(&arm, &q, 2, off, false).unwrap();
            let err = v3_norm(v3_sub(p_end, p_goal));
            assert!(err < 1e-4, "method {method:?} failed to converge: err={err}");
        }

        // Batch parity with Rayon
        let cfg = DiffIkConfig {
            command_type: IkCommandType::Position,
            ik_method: IkMethod::Dls,
            lambda_val: 0.05,
            local_offset: off,
            ..Default::default()
        };
        let q_batch = [0.1, -0.2, 0.3, -0.5, -0.2, 0.4];
        let targets = [
            DiffIkTarget::position(p_goal),
            DiffIkTarget::position([0.6, 0.3, 0.0]),
            DiffIkTarget::position([0.4, -0.4, 0.0]),
        ];
        let batch_res = solve_diff_ik_batch(&arm, &q_batch, 2, &targets, &cfg, None, None).unwrap();
        assert_eq!(batch_res.len(), 3);
        for i in 0..3 {
            let single = solve_diff_ik_step(
                &arm,
                &q_batch[i * 2..(i + 1) * 2],
                2,
                &targets[i],
                &cfg,
                None,
                None,
            )
            .unwrap();
            for k in 0..2 {
                assert!((batch_res[i].q_des[k] - single.q_des[k]).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn test_osc_dynamic_consistency_and_nullspace_orthogonality() {
        let arm = build_2link_planar_arm();
        let q = [0.4, -0.7];
        let qd = [0.15, -0.25];
        let off = [0.4, 0.0, 0.0];
        let m_mat = compute_mass_matrix(&arm, &q, 1.0).unwrap();
        let c_bias = compute_rnea(&arm, &q, Some(&qd), None, 1.0).unwrap();
        let j_full = compute_body_jacobian(&arm, &q, 2, off, false).unwrap();
        let j_pos = &j_full[..3 * arm.n_v];
        let a_des = [1.0, -0.5, 0.0];
        let cfg = OscConfig {
            command_type: IkCommandType::Position,
            regularization: 1e-9,
            gravity_compensation: false,
            ..Default::default()
        };

        let out = compute_osc_torque(&m_mat, &c_bias, j_pos, 3, arm.n_v, &a_des, Some(&[5.0, -3.0]), None, &cfg).unwrap();
        assert_eq!(out.task_dim, 3);

        // Verify J_bar is a dynamically consistent inverse: Lambda is symmetric SPD
        for r in 0..3 {
            for c in 0..3 {
                assert!((out.lambda[r * 3 + c] - out.lambda[c * 3 + r]).abs() < 1e-12);
            }
        }

        // Verify nullspace torque produces zero task acceleration: J * M^-1 * N_T * tau_null ~ 0
        let nv = arm.n_v;
        let tau_ns = [5.0, -3.0];
        let mut proj_tau = vec![0.0; nv];
        for r in 0..nv {
            for c in 0..nv {
                proj_tau[r] += out.n_t[r * nv + c] * tau_ns[c];
            }
        }
        let qdd_ns = solve_linear_multi_rhs(&m_mat, &proj_tau, nv, 1).unwrap();
        for r in 0..3 {
            let mut a_ns = 0.0;
            for c in 0..nv {
                a_ns += j_pos[r * nv + c] * qdd_ns[c];
            }
            assert!(a_ns.abs() < 1e-6, "nullspace leaked into task accel[{r}]: {a_ns}");
        }

        // Verify end-to-end helper produces finite torques on Go2
        let go2 = build_go2_tree_rs(25.0, 0.5, 0.8);
        let (p_foot, q_foot) = compute_body_fk(&go2, &go2.q_default, 3, [0.0, 0.0, -0.213], false).unwrap();
        let target = DiffIkTarget::pose([p_foot[0] + 0.02, p_foot[1], p_foot[2] + 0.01], q_foot);
        let osc_go2 = compute_osc_torque_from_state(
            &go2,
            &go2.q_default,
            &vec![0.0; go2.n_v],
            3,
            [0.0, 0.0, -0.213],
            false,
            &target,
            Some(&go2.q_default),
            None,
            &OscConfig::default(),
        )
        .unwrap();
        assert_eq!(osc_go2.tau.len(), go2.n_v);
        assert!(osc_go2.tau.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_edge_cases_spherical_antipodal_bounds_svd_and_singular_osc() {
        // Antipodal spherical joint quaternion tangent error picks shortest geodesic (w < 0).
        let mut sph = build_spherical_pendulum();
        let q_cur = q4_unit([0.1, -0.2, 0.3, 0.92]);
        let q_antipodal = [-q_cur[0], -q_cur[1], -q_cur[2], -q_cur[3]];
        let err_zero = joint_tangent_error(
            &sph,
            &[q_cur[0], q_cur[1], q_cur[2], q_cur[3], 0.0],
            &[q_antipodal[0], q_antipodal[1], q_antipodal[2], q_antipodal[3], 0.0],
        )
        .unwrap();
        assert!(v3_norm([err_zero[0], err_zero[1], err_zero[2]]) < 1e-12);

        let delta = [0.05, -0.04, 0.03];
        let q_near = q4_unit(q4_mul(q_cur, exp_rotvec(delta)));
        let q_near_neg = [-q_near[0], -q_near[1], -q_near[2], -q_near[3]];
        let err_near = joint_tangent_error(
            &sph,
            &[q_cur[0], q_cur[1], q_cur[2], q_cur[3], 0.0],
            &[q_near_neg[0], q_near_neg[1], q_near_neg[2], q_near_neg[3], 0.0],
        )
        .unwrap();
        for k in 0..3 {
            assert!((err_near[k] - delta[k]).abs() < 1e-12);
        }

        // Negative spherical cone limit clamps to q_default rather than flipping sign.
        sph.q_max[1] = -0.5;
        let q_clamped = integrate_generalized_coords(
            &sph,
            &[0.0, 0.0, 0.0, 1.0, 0.0],
            &[0.5, 0.0, 0.0, 0.0],
        )
        .unwrap();
        assert!((q_clamped[3] - 1.0).abs() < 1e-12 && q_clamped[0].abs() < 1e-12);

        // Inverted 1-DoF limits (q_min > q_max) must not panic in f64::clamp.
        let mut arm = build_2link_planar_arm();
        arm.q_min[1] = 2.0;
        arm.q_max[1] = -2.0;
        let q_ok = integrate_generalized_coords(&arm, &[0.0, 0.0], &[0.5, 0.0]).unwrap();
        assert!((q_ok[0] - 0.5).abs() < 1e-12);

        // Out-of-range body_idx returns Err cleanly.
        assert!(compute_body_fk(&arm, &[0.0, 0.0], 99, [0.0; 3], false).is_err());
        assert!(compute_body_fk(&arm, &[0.0, 0.0], 99, [0.0; 3], true).is_err());

        // SVD with min_singular_value = 0.0 on singular Jacobian remains finite.
        let arm_ok = build_2link_planar_arm();
        let cfg_svd = DiffIkConfig {
            command_type: IkCommandType::Position,
            ik_method: IkMethod::Svd,
            min_singular_value: 0.0,
            max_step_norm: Some(-1.0),
            ..Default::default()
        };
        let res_svd = solve_diff_ik_step(
            &arm_ok,
            &[0.0, 0.0], // fully extended singularity
            2,
            &DiffIkTarget::position([0.9, 0.2, 0.0]),
            &cfg_svd,
            None,
            None,
        )
        .unwrap();
        assert!(res_svd.dq.iter().all(|v| v.is_finite()));
        assert!(res_svd.q_des.iter().all(|v| v.is_finite()));

        // Singular DLS with NaN lambda returns Err.
        let mut cfg_dls = DiffIkConfig::default();
        cfg_dls.lambda_val = f64::NAN;
        assert!(solve_diff_ik_step(
            &arm_ok,
            &[0.1, 0.2],
            2,
            &DiffIkTarget::position([0.5, 0.1, 0.0]),
            &cfg_dls,
            None,
            None,
        )
        .is_err());

        // Singular J M^-1 J^T with regularization = 0 falls back cleanly to Tikhonov SVD.
        let m_mat = compute_mass_matrix(&arm_ok, &[0.0, 0.0], 1.0).unwrap();
        let c_bias = vec![0.0; 2];
        let j_zero = vec![0.0; 6];
        let osc_cfg = OscConfig {
            command_type: IkCommandType::Position,
            regularization: 0.0,
            gravity_compensation: false,
            ..Default::default()
        };
        let out_z = compute_osc_torque(&m_mat, &c_bias, &j_zero, 3, 2, &[1.0, 0.0, 0.0], Some(&[2.0, -1.0]), None, &osc_cfg).unwrap();
        assert!(out_z.tau.iter().all(|v| v.is_finite()));
        assert!((out_z.tau[0] - 2.0).abs() < 1e-12 && (out_z.tau[1] - (-1.0)).abs() < 1e-12);
        let j_full = compute_body_jacobian(&arm_ok, &[0.0, 0.0], 2, [0.4, 0.0, 0.0], false).unwrap();
        let out_s = compute_osc_torque(&m_mat, &c_bias, &j_full[..6], 3, 2, &[0.0, 1.0, 0.0], Some(&[1.0, 1.0]), None, &osc_cfg).unwrap();
        assert!(out_s.tau.iter().all(|v| v.is_finite()));
        assert!(out_s.lambda.iter().all(|v| v.is_finite()));
    }
}
