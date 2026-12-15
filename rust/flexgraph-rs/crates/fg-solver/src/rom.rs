//! Pure-Rust FP64 Calibrated 6-DOF Steel-Strip Reduced-Order Model (ROM) Solver (`RomSerpWormWorld`).
//!
//! Replaces the 600 internal spring-steel beam DOFs of a 5-segment (or arbitrary `N`-segment)
//! `SerpWorm-N` robot with an exact physics-preserving 10-plate (`2*N`-plate) implicit Lie-group
//! model:
//!
//! 1. **Exact Static Schur Condensation (`K0_std`)**: Eliminates all `E - 1` interior nodes of a
//!    `CorotationalBeamData` strip at rest via [`CorotationalBeamFactor::factor_and_condense`] into
//!    a strictly SPD `6x6` rest stiffness matrix in the strip midpoint arch frame (`R_sr`).
//! 2. **31-Parameter $\mathbb{Z}_2$-Symmetric Cubic/Quartic Nonlinear Potential (`dU_nl`)**:
//!    Exact FP64 analytical energy, gradient, and `6x6` Hessian matching `steel_rom.py` and
//!    `rom_physics.cu` bit-for-bit, fitted directly in pure Rust against Rayon-parallel converged
//!    16-element FEM equilibria (`R^2 > 0.999` force/moment accuracy).
//! 3. **Analytic 3-Point Strip-Bow SDF Contact**: Evaluates mid-arch (`node E/2`) and quarter-arch
//!    (`nodes E/4, 3E/4`) contact points against any [`WorldSdf`] (flat floor, carpet, Bekker soft
//!    soil, gravel, spline pipe, triangle mesh) with zero internal beam nodes.
//! 4. **Full Actuation & Needle-Clutch ARPC Coupling**: Reuses [`evaluate_actuation_with_masses`]
//!    (eccentric-crank Capstan stick-slip tendons, axial stop-gaps, inter-segment yaw joints with
//!    static friction & DC speed cap) and [`eval_arpc_site_with_mass`] (Option-1 INA drawn-cup
//!    needle-roller clutch wheels) with `N` disjoint stack-allocated `12x12` SPD Cholesky solves
//!    per substep, optional event-triggered tangent reuse, and Rayon multi-core batch stepping
//!    ([`RomBatchPool`]).

use crate::actuation::{advance_tendon_servos, evaluate_actuation_with_masses, ActuationState};
use crate::continuum::{CorotationalBeamData, DerBeamData};
use crate::integrator::{ContactBackend, SolverConfig, SolverError};
#[cfg(feature = "faer-sparse")]
use crate::schur::FaerSparsePattern;
use crate::schur::{CorotationalBeamFactor, RigidSchurFactor, RigidSchurMatrix, SparseBackend};
use crate::world::{
    apply_site_domain_rand, collect_body_collision_pairs, eval_body_pair_contact, FlexGraphWorld,
};
use fg_contact::arpc::eval_bow_sdf_contact;
use fg_contact::{eval_arpc_site_with_mass, eval_sdf_surface_contact, ArpcSiteState};
use fg_ir::schema::{GraphRomSpec, NlBasisKind};
use fg_ir::{
    ContactAttachment, ContactMode, GraphTopologyAnalysis, RigidFlexGraph, SymmetryGroupSpec,
};
use fg_math::{Mat3, Mat6, Quat, Se3, Vec3, Vec6};
use fg_sdf::{
    MaterialLibrary, SdfField, WorldSdf, MAT_ACRYLIC_WALL, MAT_BEKKER_SOFT_SOIL, MAT_CARPET,
    MAT_GRAVEL, MAT_HARD_FLOOR,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Calibration accuracy diagnostics for a fitted [`SteelStripRom`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RomFitStats {
    pub k0_min_eig: f64,
    pub f_rmse_n: f64,
    pub m_rmse_nm: f64,
    pub f_r2: f64,
    pub m_r2: f64,
    pub bow_mae_mm: f64,
    pub bow_q_mae_mm: f64,
    pub n_samples: usize,
}

/// Calibrated universal 1-strip 6-DOF Reduced-Order Model parameters (FP64, JSON-serializable).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SteelStripRom {
    /// Strictly SPD `6x6` rest stiffness in standard `[dx, dy, dz, rx, ry, rz]` frame (`R_sr`).
    pub k0_std: Mat6,
    /// Strictly SPD `6x6` rest stiffness in `[xa = L_rest - dx, yr, zl, tx, by, bz]` coords.
    pub k0_u: Mat6,
    /// 31 $\mathbb{Z}_2$-symmetric cubic & quartic nonlinear potential coefficients.
    pub coef_nl: [f64; 31],
    /// 6 mid-arch (`node E/2`) radial bow height coefficients for `[1, xa, xa^2, xa^3, yr, bz^2]`.
    pub bow_coef: [f64; 6],
    /// 14 quarter-arch (`nodes E/4, 3E/4`) coefficients: `qx[0..4]`, `qy_avg[4..10]`, `qy_diff[10..14]`.
    pub bow_q_coef: [f64; 14],
    /// Front-plate clamp anchor positions in plate 0 local frame (8 strips).
    pub t_p0: [Vec3; 8],
    /// Back-plate clamp anchor positions in plate 1 local frame (8 strips).
    pub t_p1: [Vec3; 8],
    /// Rest strip arch-plane quaternions (`x, y, z, w`) in plate local frame (8 strips).
    pub q_sr: [Quat; 8],
    /// Rest clamp-to-clamp chord length (m).
    pub l_rest: f64,
    /// Half of 8 strips' total mass lumped onto each end plate (kg).
    pub lumped_plate_mass_kg: f64,
    /// Calibration quality metrics.
    #[serde(default)]
    pub fit_stats: RomFitStats,
}

/// Evaluate exact analytical gradient `d(dU_nl)/du` (FP64, zero-allocation) for the 31-term
/// $\mathbb{Z}_2$-symmetric cubic/quartic nonlinear strip potential.
///
/// Monomial ordering matches `serpworm/physics/steel_rom.py` and `rom_physics.cu` bit-for-bit:
/// - `0..10`: degree-3 in-plane `(xa^i * yr^j * bz^k)`, `i=0..=3, j=0..=3-i, k=3-i-j`
/// - `10..25`: degree-4 in-plane `(xa^i * yr^j * bz^k)`, `i=0..=4, j=0..=4-i, k=4-i-j`
/// - `25..31`: out-of-plane quadratic `* xa`: `(0.5*zl^2, zl*tx, zl*by, 0.5*tx^2, tx*by, 0.5*by^2) * xa`.
#[inline]
pub fn eval_1strip_nl_grad(u: Vec6, coef: &[f64; 31]) -> Vec6 {
    let xa = u.0[0];
    let yr = u.0[1];
    let zl = u.0[2];
    let tx = u.0[3];
    let by = u.0[4];
    let bz = u.0[5];

    let xa2 = xa * xa;
    let xa3 = xa2 * xa;
    let yr2 = yr * yr;
    let yr3 = yr2 * yr;
    let bz2 = bz * bz;
    let bz3 = bz2 * bz;

    let mut g0 = 0.0;
    let mut g1 = 0.0;
    let mut g2 = 0.0;
    let mut g3 = 0.0;
    let mut g4 = 0.0;
    let mut g5 = 0.0;

    // Degree 3 in-plane (indices 0..10)
    g5 += coef[0] * 3.0 * bz2;
    g1 += coef[1] * bz2;
    g5 += coef[1] * 2.0 * yr * bz;
    g1 += coef[2] * 2.0 * yr * bz;
    g5 += coef[2] * yr2;
    g1 += coef[3] * 3.0 * yr2;

    g0 += coef[4] * bz2;
    g5 += coef[4] * 2.0 * xa * bz;
    g0 += coef[5] * yr * bz;
    g1 += coef[5] * xa * bz;
    g5 += coef[5] * xa * yr;
    g0 += coef[6] * yr2;
    g1 += coef[6] * 2.0 * xa * yr;

    g0 += coef[7] * 2.0 * xa * bz;
    g5 += coef[7] * xa2;
    g0 += coef[8] * 2.0 * xa * yr;
    g1 += coef[8] * xa2;

    g0 += coef[9] * 3.0 * xa2;

    // Degree 4 in-plane (indices 10..25)
    g5 += coef[10] * 4.0 * bz3;
    g1 += coef[11] * bz3;
    g5 += coef[11] * 3.0 * yr * bz2;
    g1 += coef[12] * 2.0 * yr * bz2;
    g5 += coef[12] * 2.0 * yr2 * bz;
    g1 += coef[13] * 3.0 * yr2 * bz;
    g5 += coef[13] * yr3;
    g1 += coef[14] * 4.0 * yr3;

    g0 += coef[15] * bz3;
    g5 += coef[15] * 3.0 * xa * bz2;
    g0 += coef[16] * yr * bz2;
    g1 += coef[16] * xa * bz2;
    g5 += coef[16] * 2.0 * xa * yr * bz;
    g0 += coef[17] * yr2 * bz;
    g1 += coef[17] * 2.0 * xa * yr * bz;
    g5 += coef[17] * xa * yr2;
    g0 += coef[18] * yr3;
    g1 += coef[18] * 3.0 * xa * yr2;

    g0 += coef[19] * 2.0 * xa * bz2;
    g5 += coef[19] * 2.0 * xa2 * bz;
    g0 += coef[20] * 2.0 * xa * yr * bz;
    g1 += coef[20] * xa2 * bz;
    g5 += coef[20] * xa2 * yr;
    g0 += coef[21] * 2.0 * xa * yr2;
    g1 += coef[21] * 2.0 * xa2 * yr;

    g0 += coef[22] * 3.0 * xa2 * bz;
    g5 += coef[22] * xa3;
    g0 += coef[23] * 3.0 * xa2 * yr;
    g1 += coef[23] * xa3;

    g0 += coef[24] * 4.0 * xa3;

    // Out-of-plane quadratic * xa (indices 25..31)
    g0 += coef[25] * 0.5 * zl * zl;
    g2 += coef[25] * zl * xa;

    g0 += coef[26] * zl * tx;
    g2 += coef[26] * tx * xa;
    g3 += coef[26] * zl * xa;

    g0 += coef[27] * zl * by;
    g2 += coef[27] * by * xa;
    g4 += coef[27] * zl * xa;

    g0 += coef[28] * 0.5 * tx * tx;
    g3 += coef[28] * tx * xa;

    g0 += coef[29] * tx * by;
    g3 += coef[29] * by * xa;
    g4 += coef[29] * tx * xa;

    g0 += coef[30] * 0.5 * by * by;
    g4 += coef[30] * by * xa;

    Vec6([g0, g1, g2, g3, g4, g5])
}

/// Evaluate exact analytical `(energy, gradient, 6x6 symmetric Hessian)` of the 31-parameter
/// nonlinear potential `dU_nl(u)`.
pub fn eval_1strip_nl_energy_grad_hess(u: Vec6, coef: &[f64; 31]) -> (f64, Vec6, Mat6) {
    let xa = u.0[0];
    let yr = u.0[1];
    let zl = u.0[2];
    let tx = u.0[3];
    let by = u.0[4];
    let bz = u.0[5];

    let xa_p = [1.0, xa, xa * xa, xa * xa * xa, xa * xa * xa * xa];
    let yr_p = [1.0, yr, yr * yr, yr * yr * yr, yr * yr * yr * yr];
    let bz_p = [1.0, bz, bz * bz, bz * bz * bz, bz * bz * bz * bz];

    let mut energy = 0.0;
    let mut grad = [0.0; 6];
    let mut hess = [[0.0; 6]; 6];

    let mut idx = 0usize;
    for deg in [3usize, 4usize] {
        for i in 0..=deg {
            for j in 0..=(deg - i) {
                let k = deg - i - j;
                let c = coef[idx];
                idx += 1;
                if c == 0.0 {
                    continue;
                }
                energy += c * xa_p[i] * yr_p[j] * bz_p[k];
                if i > 0 {
                    grad[0] += c * (i as f64) * xa_p[i - 1] * yr_p[j] * bz_p[k];
                }
                if j > 0 {
                    grad[1] += c * (j as f64) * xa_p[i] * yr_p[j - 1] * bz_p[k];
                }
                if k > 0 {
                    grad[5] += c * (k as f64) * xa_p[i] * yr_p[j] * bz_p[k - 1];
                }
                if i >= 2 {
                    hess[0][0] += c * (i * (i - 1)) as f64 * xa_p[i - 2] * yr_p[j] * bz_p[k];
                }
                if j >= 2 {
                    hess[1][1] += c * (j * (j - 1)) as f64 * xa_p[i] * yr_p[j - 2] * bz_p[k];
                }
                if k >= 2 {
                    hess[5][5] += c * (k * (k - 1)) as f64 * xa_p[i] * yr_p[j] * bz_p[k - 2];
                }
                if i >= 1 && j >= 1 {
                    let v = c * (i * j) as f64 * xa_p[i - 1] * yr_p[j - 1] * bz_p[k];
                    hess[0][1] += v;
                    hess[1][0] += v;
                }
                if i >= 1 && k >= 1 {
                    let v = c * (i * k) as f64 * xa_p[i - 1] * yr_p[j] * bz_p[k - 1];
                    hess[0][5] += v;
                    hess[5][0] += v;
                }
                if j >= 1 && k >= 1 {
                    let v = c * (j * k) as f64 * xa_p[i] * yr_p[j - 1] * bz_p[k - 1];
                    hess[1][5] += v;
                    hess[5][1] += v;
                }
            }
        }
    }

    let oop = [zl, tx, by];
    let oop_idx = [2usize, 3usize, 4usize];
    for a in 0..3 {
        for b in a..3 {
            let c = coef[idx];
            idx += 1;
            if c == 0.0 {
                continue;
            }
            let sc = if a == b { 0.5 } else { 1.0 };
            let ia = oop_idx[a];
            let ib = oop_idx[b];
            energy += c * sc * oop[a] * oop[b] * xa;
            grad[0] += c * sc * oop[a] * oop[b];
            if a == b {
                grad[ia] += c * oop[a] * xa;
                hess[0][ia] += c * oop[a];
                hess[ia][0] += c * oop[a];
                hess[ia][ia] += c * xa;
            } else {
                grad[ia] += c * oop[b] * xa;
                grad[ib] += c * oop[a] * xa;
                hess[0][ia] += c * oop[b];
                hess[ia][0] += c * oop[b];
                hess[0][ib] += c * oop[a];
                hess[ib][0] += c * oop[a];
                hess[ia][ib] += c * xa;
                hess[ib][ia] += c * xa;
            }
        }
    }
    debug_assert_eq!(idx, 31);
    (energy, Vec6(grad), Mat6(hess))
}

/// Evaluate exact `6x31` basis gradient matrix `G_nl[row][col] = d(phi_col(u))/du_row`
/// used for nonlinear least-squares ROM calibration.
pub fn eval_1strip_nl_basis_grad(u: Vec6) -> [[f64; 31]; 6] {
    let xa = u.0[0];
    let yr = u.0[1];
    let zl = u.0[2];
    let tx = u.0[3];
    let by = u.0[4];
    let bz = u.0[5];

    let xa_p = [1.0, xa, xa * xa, xa * xa * xa, xa * xa * xa * xa];
    let yr_p = [1.0, yr, yr * yr, yr * yr * yr, yr * yr * yr * yr];
    let bz_p = [1.0, bz, bz * bz, bz * bz * bz, bz * bz * bz * bz];

    let mut mat = [[0.0; 31]; 6];
    let mut col = 0usize;
    for deg in [3usize, 4usize] {
        for i in 0..=deg {
            for j in 0..=(deg - i) {
                let k = deg - i - j;
                if i > 0 {
                    mat[0][col] = (i as f64) * xa_p[i - 1] * yr_p[j] * bz_p[k];
                }
                if j > 0 {
                    mat[1][col] = (j as f64) * xa_p[i] * yr_p[j - 1] * bz_p[k];
                }
                if k > 0 {
                    mat[5][col] = (k as f64) * xa_p[i] * yr_p[j] * bz_p[k - 1];
                }
                col += 1;
            }
        }
    }

    let oop = [zl, tx, by];
    let oop_idx = [2usize, 3usize, 4usize];
    for a in 0..3 {
        for b in a..3 {
            let sc = if a == b { 0.5 } else { 1.0 };
            mat[0][col] = sc * oop[a] * oop[b];
            if a == b {
                mat[oop_idx[a]][col] = oop[a] * xa;
            } else {
                mat[oop_idx[a]][col] = oop[b] * xa;
                mat[oop_idx[b]][col] = oop[a] * xa;
            }
            col += 1;
        }
    }
    debug_assert_eq!(col, 31);
    mat
}

/// Clamp local strip 6-DOF coordinates for nonlinear polynomial evaluation
/// (exact mirror of `rom_physics.cu:763-768`).
#[inline]
pub fn clamp_strip_u6(u: Vec6) -> Vec6 {
    Vec6([
        u.0[0].clamp(-0.015, 0.055),
        u.0[1].clamp(-0.025, 0.025),
        u.0[2].clamp(-0.025, 0.025),
        u.0[3].clamp(-0.55, 0.55),
        u.0[4].clamp(-0.55, 0.55),
        u.0[5].clamp(-0.55, 0.55),
    ])
}

/// Apply `S_flip = diag(-1, 1, 1, 1, 1, 1)` congruence `S_flip * M * S_flip`.
#[inline]
pub(crate) fn apply_s_flip(m: Mat6) -> Mat6 {
    let mut out = m.0;
    for j in 1..6 {
        out[0][j] = -out[0][j];
        out[j][0] = -out[j][0];
    }
    Mat6(out)
}

/// Pure-Rust dense symmetric positive definite Cholesky solver `A x = b` (`N x N`).
fn solve_spd_dense(n: usize, a: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-30 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * y[k];
        }
        y[i] = s / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k * n + i] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    Some(x)
}

/// Linearly interpolate position along `centerline_rest_poses` at normalized fraction `frac in [0, 1]`.
#[inline]
pub(crate) fn sample_chain_at_frac(poses: &[Se3], frac: f64) -> Vec3 {
    let n = poses.len();
    if n == 0 {
        return Vec3::ZERO;
    }
    if n == 1 {
        return poses[0].pos;
    }
    let u = frac.clamp(0.0, 1.0) * ((n - 1) as f64);
    let i0 = (u.floor() as usize).min(n - 1);
    let i1 = (i0 + 1).min(n - 1);
    let alpha = u - (i0 as f64);
    poses[i0].pos * (1.0 - alpha) + poses[i1].pos * alpha
}

/// Extract orthonormal midpoint arch frame `(ex, ey, ez)` with straight-beam fallback.
#[inline]
pub(crate) fn extract_beam_arch_frame(
    p0_c: Vec3,
    p1_c: Vec3,
    mid_pos: Vec3,
    fallback_rot: Mat3,
) -> (Vec3, Mat3, f64) {
    let chord = p1_c - p0_c;
    let chord_len = chord.norm();
    let ex = chord / chord_len.max(1e-12);
    let c_mid = 0.5 * (p0_c + p1_c);
    let bow_raw = mid_pos - c_mid;
    let bow_perp = bow_raw - ex * bow_raw.dot(ex);
    let ey = if bow_perp.norm_sq() >= 1e-18 {
        bow_perp.normalized()
    } else {
        let cand_y = fallback_rot.col(1);
        let proj_y = cand_y - ex * cand_y.dot(ex);
        if proj_y.norm_sq() >= 1e-12 {
            proj_y.normalized()
        } else {
            let ortho = if ex.x().abs() < 0.9 { Vec3::EX } else { Vec3::EZ };
            (ortho - ex * ortho.dot(ex)).normalized()
        }
    };
    let ez = ex.cross(ey).normalized();
    let ey_clean = ez.cross(ex).normalized();
    (c_mid, Mat3::from_cols(ex, ey_clean, ez), chord_len)
}

/// Calibrated strip-bow SDF parameters matching `rom_physics.cu:875-883`.
#[inline]
pub(crate) fn strip_bow_sdf_params(
    mat_id: usize,
    bp: usize,
    materials: &MaterialLibrary,
) -> (f64, f64, Option<f64>) {
    const K_SC_ARR: [f64; 3] = [0.22, 0.34, 0.22];
    let k_scale = K_SC_ARR[bp];
    if mat_id == MAT_ACRYLIC_WALL {
        let c_scale = if bp == 1 { 6.8 / 18.0 } else { 4.4 / 18.0 };
        (k_scale, c_scale, None)
    } else {
        let base_damp = materials.get(mat_id).wall_damping.max(1e-6);
        let target_cg = if bp == 1 { 6.0 } else { 3.5 };
        let c_scale = if mat_id == MAT_HARD_FLOOR {
            target_cg / base_damp
        } else {
            (k_scale * 1.5).min(1.0)
        };
        let mu_ov = Some(materials.get(mat_id).mu.min(0.35));
        (k_scale, c_scale, mu_ov)
    }
}

/// Evaluate one strip-bow SDF contact point using exact calibrated scale/friction.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn eval_calibrated_bow_point(
    p_bp: Vec3,
    v_bp: Vec3,
    bow_radius: f64,
    bp: usize,
    sdf: &dyn SdfField,
    materials: &MaterialLibrary,
    h: f64,
    implicit: bool,
) -> fg_contact::SdfSurfaceContactEval {
    let q_bp = sdf.query(p_bp);
    if q_bp.phi >= bow_radius {
        return fg_contact::SdfSurfaceContactEval {
            active: false,
            normal_force: 0.0,
            force_world: Vec3::ZERO,
            k_tan_3x3: Mat3::ZERO,
            mat_id: q_bp.mat_id,
        };
    }
    let (k_sc, c_sc, mu_ov) = strip_bow_sdf_params(q_bp.mat_id, bp, materials);
    eval_bow_sdf_contact(
        p_bp, v_bp, bow_radius, sdf, materials, h, implicit, k_sc, c_sc, mu_ov,
    )
}

#[inline]
pub(crate) fn is_wall_bow_material(mat_id: usize) -> bool {
    !matches!(
        mat_id,
        MAT_HARD_FLOOR | MAT_BEKKER_SOFT_SOIL | MAT_CARPET | MAT_GRAVEL
    )
}

/// Pure-Rust stack-allocated `12x12` SPD Cholesky factorization `L L^T = A` + in-place solve.
#[inline]
pub(crate) fn chol12_factor_and_solve(
    a: &[[f64; 12]; 12],
    l_out: &mut [[f64; 12]; 12],
    inv_d_out: &mut [f64; 12],
    rhs: &mut [f64; 12],
) -> bool {
    for i in 0..12 {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l_out[i][k] * l_out[j][k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-24 {
                    return false;
                }
                let d = sum.sqrt();
                l_out[i][i] = d;
                inv_d_out[i] = 1.0 / d;
            } else {
                l_out[i][j] = sum * inv_d_out[j];
            }
        }
    }
    chol12_solve_only(l_out, inv_d_out, rhs);
    true
}

/// Forward + backward triangular solve using cached `12x12` Cholesky factor `L` and `1 / diag(L)`.
#[inline]
pub(crate) fn chol12_solve_only(l: &[[f64; 12]; 12], inv_d: &[f64; 12], rhs: &mut [f64; 12]) {
    for i in 0..12 {
        let mut s = rhs[i];
        for k in 0..i {
            s -= l[i][k] * rhs[k];
        }
        rhs[i] = s * inv_d[i];
    }
    for i in (0..12).rev() {
        let mut s = rhs[i];
        for k in (i + 1)..12 {
            s -= l[k][i] * rhs[k];
        }
        rhs[i] = s * inv_d[i];
    }
}

impl SteelStripRom {
    /// Serialize to compact JSON string.
    pub fn to_json_string(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Deserialize from a JSON string (e.g. cached pure-Rust or exported Python ROM).
    pub fn from_json_str(s: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(s)
    }

    /// Compute local 6-DOF displacement `u6`, midpoint arch rotation `R_mid`, and midpoint `P_mid`
    /// for strip `k in 0..8` between end plates `(p0, q0)` and `(p1, q1)`.
    #[inline]
    pub fn strip_kinematics(&self, p0: Se3, p1: Se3, strip_idx: usize) -> (Vec6, Mat3, Vec3) {
        let p0k = p0.pos + p0.rot.rotate(self.t_p0[strip_idx]);
        let p1k = p1.pos + p1.rot.rotate(self.t_p1[strip_idx]);
        let q0k = p0.rot.mul(self.q_sr[strip_idx]);
        let q1k = p1.rot.mul(self.q_sr[strip_idx]);
        let qrel = q0k.conj().mul(q1k);
        let wk = qrel.log();

        let th = wk.norm();
        let sk = if th < 1e-8 {
            0.25 - (th * th) / 384.0
        } else {
            (0.25 * th).sin() / th
        };
        let qhalf = Quat::new(wk.x() * sk, wk.y() * sk, wk.z() * sk, (0.25 * th).cos());
        let qmid = q0k.mul(qhalf).normalized();
        let r_mid = qmid.to_mat3();

        let dk = p1k - p0k;
        let p_mid = 0.5 * (p0k + p1k);
        let ut_raw = r_mid.transpose().mul_vec(dk);
        let u6 = Vec6([
            self.l_rest - ut_raw.x(),
            ut_raw.y(),
            ut_raw.z(),
            wk.x(),
            wk.y(),
            wk.z(),
        ]);
        (u6, r_mid, p_mid)
    }

    /// Evaluate the 3 analytic strip-arch contact points `[quarter_0 (node E/4), mid (node E/2), quarter_1 (node 3E/4)]`
    /// in world coordinates for strip `k`.
    #[inline]
    pub fn bow_world_points(&self, u_clamped: Vec6, r_mid: Mat3, p_mid: Vec3) -> [Vec3; 3] {
        let xa = u_clamped.0[0];
        let yr = u_clamped.0[1];
        let bz = u_clamped.0[5];
        let xa2 = xa * xa;
        let xa3 = xa2 * xa;
        let bz2 = bz * bz;

        let bow_y_mid = self.bow_coef[0]
            + self.bow_coef[1] * xa
            + self.bow_coef[2] * xa2
            + self.bow_coef[3] * xa3
            + self.bow_coef[4] * yr
            + self.bow_coef[5] * bz2;
        let qx = self.bow_q_coef[0]
            + self.bow_q_coef[1] * xa
            + self.bow_q_coef[2] * xa2
            + self.bow_q_coef[3] * bz2;
        let qy_avg = self.bow_q_coef[4]
            + self.bow_q_coef[5] * xa
            + self.bow_q_coef[6] * xa2
            + self.bow_q_coef[7] * xa3
            + self.bow_q_coef[8] * yr
            + self.bow_q_coef[9] * bz2;
        let qy_diff = self.bow_q_coef[10] * yr
            + self.bow_q_coef[11] * bz
            + self.bow_q_coef[12] * (xa * yr)
            + self.bow_q_coef[13] * (xa * bz);

        let ex = r_mid.col(0);
        let ey = r_mid.col(1);
        [
            p_mid + (-qx) * ex + (qy_avg - qy_diff) * ey,
            p_mid + bow_y_mid * ey,
            p_mid + qx * ex + (qy_avg + qy_diff) * ey,
        ]
    }

    /// Extract exact rest-state geometry and strictly SPD `K0_std` (`6x6`) via static Schur
    /// condensation of segment 0 strip 0 (`E`-element `CorotationalBeamData`), matching
    /// `steel_rom.py:196-268`.
    pub fn condense_k0_from_graph(graph: &RigidFlexGraph) -> Result<Self, SolverError> {
        graph.validate().map_err(|e| SolverError::Ir(e.to_string()))?;
        if graph.bodies.len() < 2 || graph.beams.len() < 8 {
            return Err(SolverError::Ir(
                "SerpWorm ROM requires at least 2 rigid plates and 8 spring-steel strips on segment 0"
                    .into(),
            ));
        }
        let analysis = graph.analyze().map_err(|e| SolverError::Ir(e.to_string()))?;
        let total = analysis.indexing.total_nodes;
        let mut rest_poses = vec![Se3::IDENTITY; total];
        for (b, spec) in graph.bodies.iter().enumerate() {
            rest_poses[b] = spec.rest_pose;
        }
        for (s, beam) in graph.beams.iter().enumerate() {
            let map = &analysis.indexing.beam_maps[s];
            for (local_i, &nid) in map.free_node_ids.iter().enumerate() {
                rest_poses[nid] = beam.centerline_rest_poses[local_i + 1];
            }
        }

        let p0_rest = graph.bodies[0].rest_pose;
        let p1_rest = graph.bodies[1].rest_pose;

        let mut t_p0 = [Vec3::ZERO; 8];
        let mut t_p1 = [Vec3::ZERO; 8];
        let mut q_sr = [Quat::IDENTITY; 8];
        let mut r_sr = [Mat3::IDENTITY; 8];
        let mut c_mid_rest = [Vec3::ZERO; 8];
        let mut l_rest_sum = 0.0;
        let mut bow_rest_mid = 0.0;
        let mut qx_rest = 0.0;
        let mut qy_rest = 0.0;

        for k in 0..8 {
            let beam = &graph.beams[k];
            let clamp_b = beam.clamp_b.ok_or_else(|| {
                SolverError::Ir("SerpWorm strip must be clamped-clamped (body_b = Some)".into())
            })?;
            t_p0[k] = beam.clamp_a.pos;
            t_p1[k] = clamp_b.pos;
            let p0_c = p0_rest.transform_point(t_p0[k]);
            let p1_c = p1_rest.transform_point(t_p1[k]);
            let mid_pos = sample_chain_at_frac(&beam.centerline_rest_poses, 0.5);
            let fallback_rot = p0_rest.rot.mul(beam.clamp_a.rot).to_mat3();
            let (c_mid, r_mat, chord_len) =
                extract_beam_arch_frame(p0_c, p1_c, mid_pos, fallback_rot);
            l_rest_sum += chord_len;
            c_mid_rest[k] = c_mid;
            r_sr[k] = r_mat;
            q_sr[k] = Quat::from_mat3(r_mat);

            if k == 0 {
                let ex = r_mat.col(0);
                let ey = r_mat.col(1);
                bow_rest_mid = (mid_pos - c_mid).dot(ey);
                let q4 = sample_chain_at_frac(&beam.centerline_rest_poses, 0.25) - c_mid;
                let q12 = sample_chain_at_frac(&beam.centerline_rest_poses, 0.75) - c_mid;
                qx_rest = 0.5 * (q12.dot(ex) - q4.dot(ex));
                qy_rest = 0.5 * (q4.dot(ey) + q12.dot(ey));
            }
        }
        let l_rest = l_rest_sum / 8.0;

        // Exact static Schur condensation of strip 0 at rest via CorotationalBeamFactor
        let beam0_spec = &graph.beams[0];
        let beam0_map = &analysis.indexing.beam_maps[0];
        let beam0_data = CorotationalBeamData::from_spec(beam0_spec, beam0_map, &rest_poses, false);
        let ev0 = beam0_data.evaluate(beam0_map, &rest_poses, false);
        let n_free = beam0_spec.n_elements.saturating_sub(1);
        let s_bb = if n_free == 0 {
            ev0.elem_k[0].block6(1, 1)
        } else {
            let zero_rhs = vec![Vec6::ZERO; n_free];
            let (_, contrib) = CorotationalBeamFactor::factor_and_condense(
                0,
                0,
                Some(1),
                &ev0.elem_k,
                &[],
                &zero_rhs,
            )?;
            contrib.s_bb
        };

        // Map plate-1 condensed 6x6 stiffness to strip-0 midpoint arch frame R_sr[0]
        let r_p1_m0 = p1_rest.pos - c_mid_rest[0];
        let r0s = r_sr[0];
        let j_m2p1 = Mat6::from_blocks(
            r0s,
            (-r_p1_m0).skew().mul_mat(r0s),
            Mat3::ZERO,
            r0s,
        );
        let k0_std = j_m2p1.transpose().mul_mat(s_bb).mul_mat(j_m2p1).symmetrize();
        let (evals, _) = k0_std.sym_eigen();
        let min_eig = evals.iter().copied().fold(f64::INFINITY, f64::min);
        if !min_eig.is_finite() || min_eig <= 0.0 {
            return Err(SolverError::Ir(
                "Schur-condensed K0_std is not strictly positive definite".into(),
            ));
        }
        let k0_u = apply_s_flip(k0_std);

        // Total physical mass of all 8 strips per segment -> half lumped onto each end plate
        let arc_len: f64 = beam0_spec.resolved_lengths().iter().sum();
        let sec_area = beam0_spec.section.properties().area;
        let strip_mass = arc_len * sec_area * beam0_spec.material.density;
        let lumped_plate_mass_kg = 0.5 * 8.0 * strip_mass;

        let mut bow_coef = [0.0; 6];
        bow_coef[0] = bow_rest_mid;
        let mut bow_q_coef = [0.0; 14];
        bow_q_coef[0] = qx_rest;
        bow_q_coef[4] = qy_rest;

        Ok(Self {
            k0_std,
            k0_u,
            coef_nl: [0.0; 31],
            bow_coef,
            bow_q_coef,
            t_p0,
            t_p1,
            q_sr,
            l_rest,
            lumped_plate_mass_kg,
            fit_stats: RomFitStats {
                k0_min_eig: min_eig,
                ..Default::default()
            },
        })
    }

    /// Full pure-Rust FEM calibration of [`SteelStripRom`]:
    /// 1. Exact static Schur condensation for strictly SPD `K0_std` / `K0_u`.
    /// 2. Rayon-parallel convergence of `n_samples` representative tendon-driven 1-segment
    ///    `E`-element corotational FEM equilibria (axial + unilateral + combined states).
    /// 3. Weighted normal-equations Cholesky fit of the 31-parameter cubic/quartic nonlinear
    ///    potential `coef_nl`, 6-parameter mid-arch bow `bow_coef`, and 14-parameter quarter-arch
    ///    `bow_q_coef`.
    pub fn fit_from_serpworm_graph(
        graph: &RigidFlexGraph,
        n_samples: usize,
    ) -> Result<Self, SolverError> {
        let mut rom = Self::condense_k0_from_graph(graph)?;
        let n_samp = n_samples.max(32);

        // Extract standalone 1-segment graph (segment 0) with body 0 fixed, gravity=0, no contact
        let mut seg_bodies = vec![graph.bodies[0].clone(), graph.bodies[1].clone()];
        seg_bodies[0].id = 0;
        seg_bodies[0].is_fixed = true;
        seg_bodies[1].id = 1;
        seg_bodies[1].is_fixed = false;
        seg_bodies[1].mass = 0.28;
        let base_scale = 0.28 / graph.bodies[1].mass.max(1e-6);
        seg_bodies[1].inertia = graph.bodies[1].inertia * base_scale;

        let mut seg_beams = Vec::with_capacity(8);
        for k in 0..8 {
            let mut b = graph.beams[k].clone();
            b.id = k;
            b.body_a = 0;
            b.body_b = Some(1);
            b.material.rayleigh_beta = 0.005;
            b.interior_node_contact_radius = None;
            b.enable_self_contact = false;
            seg_beams.push(b);
        }

        let mut seg_tendons = Vec::new();
        for t in &graph.tendons {
            if t.waypoints.iter().all(|wp| wp.body_id < 2) {
                let mut tc = t.clone();
                tc.id = seg_tendons.len();
                // Allow fast servo convergence during static calibration
                tc.servo_speed_limit = tc.servo_speed_limit.max(8.2);
                tc.servo_torque_limit = tc.servo_torque_limit.max(2.45);
                tc.capstan_mu_theta = 0.0;
                tc.stick_slip_enabled = false;
                tc.servo_deadband = 0.0;
                seg_tendons.push(tc);
            }
        }

        let mut seg_joints = Vec::new();
        for j in &graph.joints {
            if j.body_a < 2 && j.body_b < 2 {
                let mut jc = j.clone();
                jc.id = seg_joints.len();
                seg_joints.push(jc);
            }
        }

        let seg_graph = RigidFlexGraph {
            name: "serpworm_rom_cal_seg0".into(),
            gravity: Vec3::ZERO,
            bodies: seg_bodies,
            beams: seg_beams,
            tendons: seg_tendons,
            joints: seg_joints,
            contact_sites: Vec::new(),
            symmetry: SymmetryGroupSpec::trivial(),
            solver_hints: graph.solver_hints,
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        };
        let seg_analysis = seg_graph
            .analyze()
            .map_err(|e| SolverError::Ir(e.to_string()))?;
        let total = seg_analysis.indexing.total_nodes;
        let mut rest_poses = vec![Se3::IDENTITY; total];
        for (b, spec) in seg_graph.bodies.iter().enumerate() {
            rest_poses[b] = spec.rest_pose;
        }
        for (s, beam) in seg_graph.beams.iter().enumerate() {
            let map = &seg_analysis.indexing.beam_maps[s];
            for (local_i, &nid) in map.free_node_ids.iter().enumerate() {
                rest_poses[nid] = beam.centerline_rest_poses[local_i + 1];
            }
        }
        let beam_data: Vec<CorotationalBeamData> = seg_graph
            .beams
            .iter()
            .enumerate()
            .map(|(k, spec)| {
                CorotationalBeamData::from_spec(
                    spec,
                    &seg_analysis.indexing.beam_maps[k],
                    &rest_poses,
                    false,
                )
            })
            .collect();

        // Build deterministic diverse tendon target schedule (axial + L-only + R-only + random)
        let n_axial = (n_samp * 3) / 10;
        let n_left = (n_samp * 3) / 20;
        let n_right = (n_samp * 3) / 20;
        let mut targets = Vec::with_capacity(n_samp);
        for i in 0..n_axial {
            let v = 3.05 * (i as f64) / ((n_axial - 1).max(1) as f64);
            targets.push([v, v]);
        }
        for i in 0..n_left {
            let v = 3.05 * ((i + 1) as f64) / (n_left.max(1) as f64);
            targets.push([v, 0.0]);
        }
        for i in 0..n_right {
            let v = 3.05 * ((i + 1) as f64) / (n_right.max(1) as f64);
            targets.push([0.0, v]);
        }
        let mut rng_state: u64 = 0x5EED_C0DE_0000_0007;
        let mut next_u01 = || {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng_state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };
        while targets.len() < n_samp {
            targets.push([3.05 * next_u01(), 3.05 * next_u01()]);
        }

        let n_el = seg_graph.beams[0].n_elements;
        let idx_q4 = n_el / 4;
        let idx_mid = n_el / 2;
        let idx_q12 = (3 * n_el) / 4;

        struct SampleOut {
            u6: [Vec6; 8],
            y_k: [Vec6; 8],
            r_mid: [Mat3; 8],
            p_mid: [Vec3; 8],
            p1_pos: Vec3,
            w1_tot: Vec6,
            bow_y: [f64; 8],
            p4_loc: [Vec3; 8],
            p12_loc: [Vec3; 8],
        }

        let mut base_cfg = SolverConfig::serpworm_kelvin_parity();
        base_cfg.contact = ContactBackend::None;
        base_cfg.use_strain_jacobian = true;
        base_cfg.use_geometric_stiffness = true;
        base_cfg.project_corot_hessian_spd = true;

        let samples: Vec<SampleOut> = targets
            .par_iter()
            .filter_map(|&[tl, tr]| {
                let mut w = FlexGraphWorld::new(
                    seg_graph.clone(),
                    WorldSdf::new(MaterialLibrary::standard()),
                    base_cfg.clone(),
                )
                .ok()?;
                w.set_tendon_targets(&[tl, tr]);

                // Stage 1: Drive plate 1 to damped static equilibrium under tendon tension
                for step in 0..380 {
                    if w.step(0.001).is_err() || w.state.failed {
                        return None;
                    }
                    w.state.vels[1] = w.state.vels[1] * 0.90;
                    if step >= 150 && w.state.vels[1].norm() < 1e-4 {
                        let s0 = w.state.actuation.tendon_servo_pos.first().copied().unwrap_or(0.0);
                        let s1 = w.state.actuation.tendon_servo_pos.get(1).copied().unwrap_or(0.0);
                        if (s0 - tl).abs() < 2e-3 && (s1 - tr).abs() < 2e-3 {
                            break;
                        }
                    }
                }

                // Stage 2: Freeze reached plate 1 pose and relax interior beam nodes to exact equilibrium
                let p1_frozen = w.state.poses[1];
                w.graph.bodies[1].mass = 1e8;
                w.graph.bodies[1].inertia = w.graph.bodies[1].inertia * (1e8 / 0.28);
                for t in &mut w.graph.tendons {
                    t.slack = 1.0;
                }
                for step in 0..160 {
                    w.state.poses[1] = p1_frozen;
                    w.state.vels[1] = Vec6::ZERO;
                    if w.step(0.001).is_err() || w.state.failed {
                        return None;
                    }
                    let mut max_int_v = 0.0_f64;
                    for v in &mut w.state.vels[2..] {
                        *v = *v * 0.85;
                        max_int_v = max_int_v.max(v.norm());
                    }
                    if step >= 40 && max_int_v < 2e-4 {
                        break;
                    }
                }
                w.state.poses[1] = p1_frozen;

                let p0 = w.state.poses[0];
                let p1 = w.state.poses[1];
                let mut u6_arr = [Vec6::ZERO; 8];
                let mut yk_arr = [Vec6::ZERO; 8];
                let mut rmid_arr = [Mat3::IDENTITY; 8];
                let mut pmid_arr = [Vec3::ZERO; 8];
                let mut bow_y = [0.0; 8];
                let mut p4_loc = [Vec3::ZERO; 8];
                let mut p12_loc = [Vec3::ZERO; 8];
                let mut w1_tot = Vec6::ZERO;

                for k in 0..8 {
                    let map = &w.analysis.indexing.beam_maps[k];
                    let ev = beam_data[k].evaluate(map, &w.state.poses, false);
                    let f_end = ev.elem_elastic[n_el - 1];
                    let w1_strip = Vec6([
                        f_end.0[6], f_end.0[7], f_end.0[8], f_end.0[9], f_end.0[10], f_end.0[11],
                    ]);
                    w1_tot += w1_strip;

                    let (u6, r_mid, p_mid) = rom.strip_kinematics(p0, p1, k);
                    let r_p1_to_mid = p1.pos - p_mid;
                    let fk_w = w1_strip.lin();
                    let mk_mid_w = w1_strip.ang() + r_p1_to_mid.cross(fk_w);
                    let r_mid_t = r_mid.transpose();
                    let fk_loc = r_mid_t.mul_vec(fk_w);
                    let mk_loc = r_mid_t.mul_vec(mk_mid_w);
                    let y_k = Vec6([
                        fk_loc.x(),
                        -fk_loc.y(),
                        -fk_loc.z(),
                        -mk_loc.x(),
                        -mk_loc.y(),
                        -mk_loc.z(),
                    ]);

                    let q4_pos = w.state.poses[map.chain_node_ids[idx_q4]].pos;
                    let mid_pos = w.state.poses[map.chain_node_ids[idx_mid]].pos;
                    let q12_pos = w.state.poses[map.chain_node_ids[idx_q12]].pos;
                    bow_y[k] = r_mid_t.mul_vec(mid_pos - p_mid).y();
                    p4_loc[k] = r_mid_t.mul_vec(q4_pos - p_mid);
                    p12_loc[k] = r_mid_t.mul_vec(q12_pos - p_mid);

                    u6_arr[k] = u6;
                    yk_arr[k] = y_k;
                    rmid_arr[k] = r_mid;
                    pmid_arr[k] = p_mid;
                }

                Some(SampleOut {
                    u6: u6_arr,
                    y_k: yk_arr,
                    r_mid: rmid_arr,
                    p_mid: pmid_arr,
                    p1_pos: p1.pos,
                    w1_tot,
                    bow_y,
                    p4_loc,
                    p12_loc,
                })
            })
            .collect();

        if samples.len() < 16 {
            return Err(SolverError::Ir(
                "ROM calibration converged too few FEM equilibrium samples".into(),
            ));
        }

        // Solve 31x31 weighted ridge normal equations for coef_nl
        let wt = [1.0, 1.0, 1.0, 10.0, 10.0, 10.0];
        let mut ata_31 = vec![0.0; 31 * 31];
        let mut atb_31 = vec![0.0; 31];
        for i in 0..31 {
            ata_31[i * 31 + i] = 1e-8;
        }

        // Normal equations for bow_coef (6), qx_coef (4), qy_avg_coef (6), qy_diff_coef (4)
        let mut ata_b = vec![0.0; 36];
        let mut atb_mid = vec![0.0; 6];
        let mut atb_qya = vec![0.0; 6];
        let mut ata_qx = vec![0.0; 16];
        let mut atb_qx = vec![0.0; 4];
        let mut ata_qd = vec![0.0; 16];
        let mut atb_qd = vec![0.0; 4];
        for i in 0..6 {
            ata_b[i * 6 + i] = 1e-12;
        }
        for i in 0..4 {
            ata_qx[i * 4 + i] = 1e-12;
            ata_qd[i * 4 + i] = 1e-12;
        }

        for s in &samples {
            for k in 0..8 {
                let u = s.u6[k];
                let y_lin = rom.k0_u.mul_vec(u);
                let y_res = s.y_k[k] - y_lin;
                let g = eval_1strip_nl_basis_grad(u);

                for r in 0..6 {
                    let wr = wt[r];
                    let yr_w = y_res.0[r] * wr;
                    for c in 0..31 {
                        let g_rc = g[r][c] * wr;
                        if g_rc == 0.0 {
                            continue;
                        }
                        atb_31[c] += g_rc * yr_w;
                        for c2 in c..31 {
                            let g_rc2 = g[r][c2] * wr;
                            if g_rc2 != 0.0 {
                                ata_31[c * 31 + c2] += g_rc * g_rc2;
                            }
                        }
                    }
                }

                // Bow polynomial regressors
                let xa = u.0[0];
                let yr = u.0[1];
                let bz = u.0[5];
                let xb = [1.0, xa, xa * xa, xa * xa * xa, yr, bz * bz];
                let xqx = [1.0, xa, xa * xa, bz * bz];
                let xqd = [yr, bz, xa * yr, xa * bz];

                let qx_t = 0.5 * (s.p12_loc[k].x() - s.p4_loc[k].x());
                let qya_t = 0.5 * (s.p4_loc[k].y() + s.p12_loc[k].y());
                let qyd_t = 0.5 * (s.p12_loc[k].y() - s.p4_loc[k].y());

                for i in 0..6 {
                    atb_mid[i] += xb[i] * s.bow_y[k];
                    atb_qya[i] += xb[i] * qya_t;
                    for j in i..6 {
                        ata_b[i * 6 + j] += xb[i] * xb[j];
                    }
                }
                for i in 0..4 {
                    atb_qx[i] += xqx[i] * qx_t;
                    atb_qd[i] += xqd[i] * qyd_t;
                    for j in i..4 {
                        ata_qx[i * 4 + j] += xqx[i] * xqx[j];
                        ata_qd[i * 4 + j] += xqd[i] * xqd[j];
                    }
                }
            }
        }
        // Symmetrize upper -> lower
        for i in 0..31 {
            for j in (i + 1)..31 {
                ata_31[j * 31 + i] = ata_31[i * 31 + j];
            }
        }
        for i in 0..6 {
            for j in (i + 1)..6 {
                ata_b[j * 6 + i] = ata_b[i * 6 + j];
            }
        }
        for i in 0..4 {
            for j in (i + 1)..4 {
                ata_qx[j * 4 + i] = ata_qx[i * 4 + j];
                ata_qd[j * 4 + i] = ata_qd[i * 4 + j];
            }
        }

        let coef_vec = solve_spd_dense(31, &ata_31, &atb_31)
            .ok_or_else(|| SolverError::Ir("ROM 31x31 normal equations singular".into()))?;
        rom.coef_nl.copy_from_slice(&coef_vec);

        let bow_vec = solve_spd_dense(6, &ata_b, &atb_mid)
            .ok_or_else(|| SolverError::Ir("ROM bow_coef normal equations singular".into()))?;
        rom.bow_coef.copy_from_slice(&bow_vec);
        let qx_vec = solve_spd_dense(4, &ata_qx, &atb_qx)
            .ok_or_else(|| SolverError::Ir("ROM qx_coef normal equations singular".into()))?;
        let qya_vec = solve_spd_dense(6, &ata_b, &atb_qya)
            .ok_or_else(|| SolverError::Ir("ROM qy_avg_coef normal equations singular".into()))?;
        let qyd_vec = solve_spd_dense(4, &ata_qd, &atb_qd)
            .ok_or_else(|| SolverError::Ir("ROM qy_diff_coef normal equations singular".into()))?;
        rom.bow_q_coef[0..4].copy_from_slice(&qx_vec);
        rom.bow_q_coef[4..10].copy_from_slice(&qya_vec);
        rom.bow_q_coef[10..14].copy_from_slice(&qyd_vec);

        // Compute diagnostic accuracy metrics across all converged equilibria
        let mut f_err_sq = 0.0;
        let mut m_err_sq = 0.0;
        let mut f_tot_sq = 0.0;
        let mut m_tot_sq = 0.0;
        let mut bow_abs_sum = 0.0;
        let mut bow_q_abs_sum = 0.0;
        let n_strip_pts = (samples.len() * 8) as f64;

        for s in &samples {
            let mut pred_w1 = Vec6::ZERO;
            for k in 0..8 {
                let u = s.u6[k];
                let pred_y = rom.k0_u.mul_vec(u) + eval_1strip_nl_grad(u, &rom.coef_nl);
                let f_loc = Vec3::new(pred_y.0[0], -pred_y.0[1], -pred_y.0[2]);
                let m_loc = Vec3::new(-pred_y.0[3], -pred_y.0[4], -pred_y.0[5]);
                let fw = s.r_mid[k].mul_vec(f_loc);
                let mw = s.r_mid[k].mul_vec(m_loc);
                let r_p1_mid = s.p1_pos - s.p_mid[k];
                pred_w1 += Vec6::from_parts(fw, mw - r_p1_mid.cross(fw));

                let xa = u.0[0];
                let yr = u.0[1];
                let bz = u.0[5];
                let pred_mid_y = rom.bow_coef[0]
                    + rom.bow_coef[1] * xa
                    + rom.bow_coef[2] * xa * xa
                    + rom.bow_coef[3] * xa * xa * xa
                    + rom.bow_coef[4] * yr
                    + rom.bow_coef[5] * bz * bz;
                bow_abs_sum += (pred_mid_y - s.bow_y[k]).abs();

                let pred_qx = rom.bow_q_coef[0]
                    + rom.bow_q_coef[1] * xa
                    + rom.bow_q_coef[2] * xa * xa
                    + rom.bow_q_coef[3] * bz * bz;
                let pred_qya = rom.bow_q_coef[4]
                    + rom.bow_q_coef[5] * xa
                    + rom.bow_q_coef[6] * xa * xa
                    + rom.bow_q_coef[7] * xa * xa * xa
                    + rom.bow_q_coef[8] * yr
                    + rom.bow_q_coef[9] * bz * bz;
                let pred_qyd = rom.bow_q_coef[10] * yr
                    + rom.bow_q_coef[11] * bz
                    + rom.bow_q_coef[12] * xa * yr
                    + rom.bow_q_coef[13] * xa * bz;
                let qx_t = 0.5 * (s.p12_loc[k].x() - s.p4_loc[k].x());
                bow_q_abs_sum += 0.5
                    * (0.5
                        * ((pred_qya - pred_qyd - s.p4_loc[k].y()).abs()
                            + (pred_qya + pred_qyd - s.p12_loc[k].y()).abs())
                        + (pred_qx - qx_t).abs());
            }
            let err = pred_w1 - s.w1_tot;
            f_err_sq += err.lin().norm_sq();
            m_err_sq += err.ang().norm_sq();
            f_tot_sq += s.w1_tot.lin().norm_sq();
            m_tot_sq += s.w1_tot.ang().norm_sq();
        }
        let n_b = samples.len() as f64;
        rom.fit_stats = RomFitStats {
            k0_min_eig: rom.fit_stats.k0_min_eig,
            f_rmse_n: (f_err_sq / (3.0 * n_b)).sqrt(),
            m_rmse_nm: (m_err_sq / (3.0 * n_b)).sqrt(),
            f_r2: 1.0 - f_err_sq / f_tot_sq.max(1e-12),
            m_r2: 1.0 - m_err_sq / m_tot_sq.max(1e-12),
            bow_mae_mm: (bow_abs_sum / n_strip_pts) * 1000.0,
            bow_q_mae_mm: (bow_q_abs_sum / n_strip_pts) * 1000.0,
            n_samples: samples.len(),
        };
        Ok(rom)
    }
}

/// Configuration for [`RomSerpWormWorld`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RomSerpWormConfig {
    /// Use implicit `6x6` SPD Contact-Schur tangent for wheel ARPC contact.
    #[serde(default = "default_true")]
    pub implicit_contact: bool,
    /// Enable analytic 3-point strip-bow (`nodes E/4, E/2, 3E/4`) contact against `WorldSdf`.
    #[serde(default = "default_true")]
    pub strip_bow_contact: bool,
    /// Enable spherical plate-body shell collision against `WorldSdf` (for pipes/obstacles).
    #[serde(default)]
    pub plate_shell_contact: bool,
    /// Event-triggered tangent reuse interval (`1` = rebuild Cholesky every step; `4` = reuse
    /// cached `12x12` Cholesky factor across up to 4 substeps whenever all wheel contact/ratchet/slip
    /// modes remain unchanged, matching `rom_physics.cu`).
    #[serde(default = "default_tangent_interval")]
    pub tangent_interval: usize,
    /// Optional SPD-projected nonlinear Hessian `H_nl(u)` augmentation inside the `12x12` tangent.
    #[serde(default)]
    pub include_nonlinear_hessian: bool,
    /// Use world-fixed diagonal inertia matching `GPUCore`/`RomCore` (`true`) or exact rotating
    /// world inertia `R I R^T` with gyroscopic torque (`false`).
    #[serde(default = "default_true")]
    pub world_fixed_inertia: bool,
    /// Enable dynamic sphere-sphere collision between non-adjacent rigid bodies (`collision_radius > 0`).
    #[serde(default)]
    pub enable_body_collision: bool,
    /// Normal contact penalty stiffness (N/m) for dynamic rigid-body collisions.
    #[serde(default = "default_rom_body_collision_k")]
    pub body_collision_k: f64,
    /// Normal viscous damping (N*s/m) for dynamic rigid-body collisions.
    #[serde(default = "default_rom_body_collision_c")]
    pub body_collision_c: f64,
    /// Smooth Coulomb friction coefficient for dynamic rigid-body collisions.
    #[serde(default = "default_rom_body_collision_mu")]
    pub body_collision_mu: f64,
}

fn default_rom_body_collision_k() -> f64 {
    2500.0
}

fn default_rom_body_collision_c() -> f64 {
    12.0
}

fn default_rom_body_collision_mu() -> f64 {
    0.40
}

fn default_true() -> bool {
    true
}

fn default_tangent_interval() -> usize {
    1
}

impl Default for RomSerpWormConfig {
    fn default() -> Self {
        Self {
            implicit_contact: true,
            strip_bow_contact: true,
            plate_shell_contact: false,
            tangent_interval: 1,
            include_nonlinear_hessian: false,
            world_fixed_inertia: true,
            enable_body_collision: false,
            body_collision_k: default_rom_body_collision_k(),
            body_collision_c: default_rom_body_collision_c(),
            body_collision_mu: default_rom_body_collision_mu(),
        }
    }
}

/// Per-step diagnostics returned by [`RomSerpWormWorld::step`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RomStepDiag {
    pub step_index: u64,
    pub sim_time: f64,
    pub rebuilt_tangent: bool,
    pub active_wheel_contacts: usize,
    pub active_bow_contacts: usize,
    pub max_quat_norm_err: f64,
    pub failed: bool,
}

/// Dimension metadata returned by [`RomSerpWormWorld::telemetry_dims`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RomTelemetryDims {
    pub n_plates: usize,
    pub n_segments: usize,
    pub n_tendon_servos: usize,
    pub n_tendons: usize,
    pub n_sites: usize,
    pub n_joint_actuators: usize,
    pub n_total_actuators: usize,
}

/// Native pure-Rust FP64 10-plate (`2*N`-plate) Reduced-Order Model world for `SerpWorm-N`.
#[derive(Clone)]
pub struct RomSerpWormWorld {
    pub graph: RigidFlexGraph,
    pub rom: Arc<SteelStripRom>,
    pub sdf: Arc<WorldSdf>,
    pub config: RomSerpWormConfig,
    pub n_segments: usize,
    pub n_plates: usize,
    pub rayleigh_alpha: f64,
    pub rayleigh_beta: f64,
    /// Runtime multiplier on steel-strip ROM stiffness `(K0_std, K0_u, coef_nl)` (default `1.0`).
    pub strip_stiffness_scale: f64,
    /// Runtime multiplier on plate masses and rotational inertias (default `1.0`).
    pub mass_scale: f64,
    /// Effective plate masses including lumped half-strip mass (kg).
    pub plate_masses: Vec<f64>,
    /// Effective plate rotational inertias scaled with lumped plate mass (kg*m^2).
    pub plate_inertias: Vec<Mat3>,
    pub rest_poses: Vec<Se3>,
    pub poses: Vec<Se3>,
    pub vels: Vec<Vec6>,
    pub actuation: ActuationState,
    pub contact_states: Vec<ArpcSiteState>,
    pub contact_normal_forces: Vec<f64>,
    pub contact_slips: Vec<[f64; 2]>,
    pub last_strip_min_z: Vec<f64>,
    pub last_strip_wall_force: Vec<f64>,
    pub last_strip_ground_force: Vec<f64>,
    pub last_plate_wall_force: Vec<f64>,
    pub step_count: u64,
    pub sim_time: f64,
    pub failed: bool,
    pub tendon_actuator_ids: Vec<usize>,
    pub joint_actuator_ids: Vec<usize>,
    /// Maps each slot in `joint_actuator_ids` -> its index inside `graph.joints`.
    pub joint_actuator_joint_indices: Vec<usize>,
    pub(crate) cached_l: Vec<[[f64; 12]; 12]>,
    pub(crate) cached_inv_d: Vec<[f64; 12]>,
    pub(crate) cached_k_loc_std: Vec<[Mat6; 8]>,
    pub(crate) cached_plate_kc: Vec<Mat6>,
    pub(crate) cached_bow_s: Vec<[[f64; 12]; 12]>,
    pub(crate) cache_valid: bool,
    last_cached_dt: f64,
    steps_since_rebuild: usize,
    last_site_regimes: Vec<u8>,
    last_shell_active: Vec<bool>,
    last_bow_masks: Vec<u32>,
    base_site_modes: Vec<ContactMode>,
    base_tendon_stiffness: Vec<f64>,
    base_tendon_slack: Vec<f64>,
    base_joint_kp: Vec<f64>,
    base_joint_kd: Vec<f64>,
}

impl RomSerpWormWorld {
    /// Construct a [`RomSerpWormWorld`] from a SerpWorm `RigidFlexGraph`, pre-calibrated
    /// [`SteelStripRom`], arbitrary [`WorldSdf`], and [`RomSerpWormConfig`].
    pub fn new(
        graph: RigidFlexGraph,
        rom: Arc<SteelStripRom>,
        sdf: WorldSdf,
        config: RomSerpWormConfig,
    ) -> Result<Self, SolverError> {
        graph.validate().map_err(|e| SolverError::Ir(e.to_string()))?;
        let n_plates = graph.bodies.len();
        if n_plates < 2 || !n_plates.is_multiple_of(2) {
            return Err(SolverError::Ir(
                "RomSerpWormWorld requires an even number of rigid plates (2 * n_segments)".into(),
            ));
        }
        let n_segments = n_plates / 2;

        let mut plate_masses = Vec::with_capacity(n_plates);
        let mut plate_inertias = Vec::with_capacity(n_plates);
        let mut rest_poses = Vec::with_capacity(n_plates);
        for b in &graph.bodies {
            let eff_m = b.mass + rom.lumped_plate_mass_kg;
            let scale = eff_m / b.mass.max(1e-9);
            plate_masses.push(eff_m);
            plate_inertias.push(b.inertia * scale);
            rest_poses.push(b.rest_pose);
        }

        let rayleigh_alpha = graph.solver_hints.rayleigh_alpha;
        let rayleigh_beta = graph.solver_hints.rayleigh_beta;
        let actuation = ActuationState::from_specs(&graph.tendons, &graph.joints, &rest_poses);
        let n_sites = graph.contact_sites.len();

        let mut tendon_actuator_ids: Vec<usize> =
            graph.tendons.iter().map(|t| t.actuator_id).collect();
        tendon_actuator_ids.sort_unstable();
        tendon_actuator_ids.dedup();
        let mut joint_actuator_ids: Vec<usize> =
            graph.joints.iter().filter_map(|j| j.actuator_id).collect();
        joint_actuator_ids.sort_unstable();
        joint_actuator_ids.dedup();
        let joint_actuator_joint_indices: Vec<usize> = joint_actuator_ids
            .iter()
            .filter_map(|&aid| graph.joints.iter().position(|j| j.actuator_id == Some(aid)))
            .collect();
        let base_site_modes: Vec<ContactMode> = graph.contact_sites.iter().map(|s| s.mode).collect();
        let base_tendon_stiffness: Vec<f64> = graph.tendons.iter().map(|t| t.stiffness).collect();
        let base_tendon_slack: Vec<f64> = graph.tendons.iter().map(|t| t.slack).collect();
        let base_joint_kp: Vec<f64> = graph.joints.iter().map(|j| j.kp).collect();
        let base_joint_kd: Vec<f64> = graph.joints.iter().map(|j| j.kd).collect();

        Ok(Self {
            graph,
            rom,
            sdf: Arc::new(sdf),
            config,
            n_segments,
            n_plates,
            rayleigh_alpha,
            rayleigh_beta,
            strip_stiffness_scale: 1.0,
            mass_scale: 1.0,
            plate_masses,
            plate_inertias,
            poses: rest_poses.clone(),
            rest_poses,
            vels: vec![Vec6::ZERO; n_plates],
            actuation,
            contact_states: vec![ArpcSiteState::default(); n_sites],
            contact_normal_forces: vec![0.0; n_sites],
            contact_slips: vec![[0.0; 2]; n_sites],
            last_strip_min_z: vec![1.0; n_segments],
            last_strip_wall_force: vec![0.0; n_segments],
            last_strip_ground_force: vec![0.0; n_segments],
            last_plate_wall_force: vec![0.0; n_plates],
            step_count: 0,
            sim_time: 0.0,
            failed: false,
            tendon_actuator_ids,
            joint_actuator_ids,
            joint_actuator_joint_indices,
            cached_l: vec![[[0.0; 12]; 12]; n_segments],
            cached_inv_d: vec![[0.0; 12]; n_segments],
            cached_k_loc_std: vec![[Mat6::ZERO; 8]; n_segments],
            cached_plate_kc: vec![Mat6::ZERO; n_plates],
            cached_bow_s: vec![[[0.0; 12]; 12]; n_segments],
            cache_valid: false,
            last_cached_dt: 0.0,
            steps_since_rebuild: 0,
            last_site_regimes: vec![u8::MAX; n_sites],
            last_shell_active: vec![false; n_plates],
            last_bow_masks: vec![0; n_segments],
            base_site_modes,
            base_tendon_stiffness,
            base_tendon_slack,
            base_joint_kp,
            base_joint_kd,
        })
    }

    /// Construct from a graph, config, world SDF, and optional pre-calibrated ROM (auto-fitting if `None`).
    pub fn from_graph_and_config(
        graph: RigidFlexGraph,
        config: RomSerpWormConfig,
        sdf: WorldSdf,
        rom: Option<Arc<SteelStripRom>>,
        fit_samples: usize,
    ) -> Result<Self, SolverError> {
        let fitted = match rom {
            Some(r) => r,
            None => Arc::new(SteelStripRom::fit_from_serpworm_graph(
                &graph,
                fit_samples.max(32),
            )?),
        };
        Self::new(graph, fitted, sdf, config)
    }

    /// Construct cleanly from serialized JSON `RigidFlexGraph`, optional ROM JSON, and `WorldSdf`.
    pub fn from_json_with_config(
        graph_json: &str,
        config: RomSerpWormConfig,
        sdf: WorldSdf,
        rom: Option<Arc<SteelStripRom>>,
        fit_samples: usize,
    ) -> Result<Self, SolverError> {
        let (graph, _hints) =
            RigidFlexGraph::from_json_with_rom_hints(graph_json).map_err(|e| SolverError::Ir(e.to_string()))?;
        Self::from_graph_and_config(graph, config, sdf, rom, fit_samples)
    }

    /// Directly overwrite rigid plate poses and spatial twists (invalidating cached tangent factors).
    pub fn set_state(&mut self, poses: &[Se3], vels: &[Vec6]) -> Result<(), SolverError> {
        if poses.len() != self.n_plates || vels.len() != self.n_plates {
            return Err(SolverError::Ir(format!(
                "set_state expects {} poses and vels, got ({}, {})",
                self.n_plates,
                poses.len(),
                vels.len()
            )));
        }
        self.poses.clone_from_slice(poses);
        self.vels.clone_from_slice(vels);
        self.failed = false;
        self.cache_valid = false;
        self.last_cached_dt = 0.0;
        self.steps_since_rebuild = 0;
        Ok(())
    }

    /// Update domain-randomization / terrain / pipe parameters dynamically and invalidate cached tangents.
    pub fn set_env_params(
        &mut self,
        wheel_mu: Option<f64>,
        mass_scale: Option<f64>,
        plate_masses: Option<&[f64]>,
        rayleigh_beta: Option<f64>,
        sdf: Option<WorldSdf>,
    ) -> Result<(), SolverError> {
        if let Some(mu) = wheel_mu {
            let m = mu.max(0.0);
            for s in &mut self.graph.contact_sites {
                match &mut s.mode {
                    ContactMode::RatchetWheel { mu_fwd, .. }
                    | ContactMode::AnisotropicScale { mu_fwd, .. } => *mu_fwd = m,
                    ContactMode::IsotropicPad { mu: pad_mu, .. } => *pad_mu = m,
                }
            }
        }
        if let Some(ms) = mass_scale {
            self.mass_scale = ms.max(1e-6);
        }
        if let Some(pm) = plate_masses {
            if pm.len() != self.n_plates {
                return Err(SolverError::Ir(format!(
                    "plate_masses length {} does not match n_plates {}",
                    pm.len(),
                    self.n_plates
                )));
            }
            for (p, &new_m) in pm.iter().enumerate() {
                let m_clean = new_m.max(1e-6);
                let old_m = self.plate_masses[p].max(1e-9);
                self.plate_inertias[p] = self.plate_inertias[p] * (m_clean / old_m);
                self.plate_masses[p] = m_clean;
            }
        }
        if let Some(beta) = rayleigh_beta {
            self.rayleigh_beta = beta.max(0.0);
            self.graph.solver_hints.rayleigh_beta = self.rayleigh_beta;
        }
        if let Some(new_sdf) = sdf {
            self.sdf = Arc::new(new_sdf);
        }
        self.invalidate_cache();
        Ok(())
    }

    /// Apply 9-parameter per-environment domain randomization from baseline snapshots.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_domain_rand_v2(
        &mut self,
        mass_scale: Option<f64>,
        mu_scale: Option<f64>,
        rolling_scale: Option<f64>,
        clutch_drag_nm: Option<f64>,
        beam_stiffness_scale: Option<f64>,
        tendon_stiffness_scale: Option<f64>,
        tendon_slack_delta: Option<f64>,
        joint_kp_scale: Option<f64>,
        joint_kd_scale: Option<f64>,
    ) {
        if let Some(ms) = mass_scale {
            self.mass_scale = ms.max(1e-6);
        }
        apply_site_domain_rand(
            &mut self.graph.contact_sites,
            &self.base_site_modes,
            mu_scale,
            rolling_scale,
            clutch_drag_nm,
        );
        if let Some(bs) = beam_stiffness_scale {
            self.strip_stiffness_scale = bs.max(1e-6);
        }
        if let Some(ts) = tendon_stiffness_scale {
            let s = ts.max(0.0);
            for (ti, ten) in self.graph.tendons.iter_mut().enumerate() {
                ten.stiffness = (self.base_tendon_stiffness[ti] * s).max(0.0);
            }
        }
        if let Some(sd) = tendon_slack_delta {
            if sd.is_finite() {
                for (ti, ten) in self.graph.tendons.iter_mut().enumerate() {
                    ten.slack = self.base_tendon_slack[ti] + sd;
                }
            }
        }
        if let Some(kp_s) = joint_kp_scale {
            let s = kp_s.max(0.0);
            for (ji, jnt) in self.graph.joints.iter_mut().enumerate() {
                jnt.kp = (self.base_joint_kp[ji] * s).max(0.0);
            }
        }
        if let Some(kd_s) = joint_kd_scale {
            let s = kd_s.max(0.0);
            for (ji, jnt) in self.graph.joints.iter_mut().enumerate() {
                jnt.kd = (self.base_joint_kd[ji] * s).max(0.0);
            }
        }
        self.invalidate_cache();
    }

    #[inline]
    pub(crate) fn invalidate_cache(&mut self) {
        self.cache_valid = false;
        self.last_cached_dt = 0.0;
        self.steps_since_rebuild = 0;
        self.last_site_regimes.fill(u8::MAX);
    }

    #[inline]
    pub fn joint_actuator_joint_indices(&self) -> &[usize] {
        &self.joint_actuator_joint_indices
    }

    #[inline]
    pub fn ratchet_play(&self) -> Vec<f64> {
        self.contact_states.iter().map(|s| s.ratchet_play).collect()
    }

    #[inline]
    pub fn plate_wall_force(&self) -> &[f64] {
        &self.last_plate_wall_force
    }

    #[inline]
    pub fn telemetry_dims(&self) -> RomTelemetryDims {
        RomTelemetryDims {
            n_plates: self.n_plates,
            n_segments: self.n_segments,
            n_tendon_servos: self.tendon_actuator_ids.len(),
            n_tendons: self.actuation.tendons.len(),
            n_sites: self.contact_states.len(),
            n_joint_actuators: self.joint_actuator_ids.len(),
            n_total_actuators: self.num_total_actuators(),
        }
    }

    /// Convenience constructor that automatically fits a [`SteelStripRom`] in pure Rust from
    /// `graph` (`n_samples` converged FEM equilibria) and builds the [`RomSerpWormWorld`].
    pub fn from_graph_and_fit(
        graph: RigidFlexGraph,
        sdf: WorldSdf,
        config: RomSerpWormConfig,
        n_samples: usize,
    ) -> Result<Self, SolverError> {
        let rom = Arc::new(SteelStripRom::fit_from_serpworm_graph(&graph, n_samples)?);
        Self::new(graph, rom, sdf, config)
    }

    #[inline]
    pub fn num_tendon_actuators(&self) -> usize {
        self.tendon_actuator_ids.len()
    }

    #[inline]
    pub fn num_joint_actuators(&self) -> usize {
        self.joint_actuator_ids.len()
    }

    #[inline]
    pub fn num_total_actuators(&self) -> usize {
        self.tendon_actuator_ids.len() + self.joint_actuator_ids.len()
    }

    /// Reset all dynamic state cleanly to rest poses and zero velocities.
    pub fn reset(&mut self) {
        self.poses.clone_from(&self.rest_poses);
        self.vels.fill(Vec6::ZERO);
        self.actuation =
            ActuationState::from_specs(&self.graph.tendons, &self.graph.joints, &self.rest_poses);
        for cs in &mut self.contact_states {
            *cs = ArpcSiteState::default();
        }
        self.contact_normal_forces.fill(0.0);
        self.contact_slips.fill([0.0; 2]);
        self.last_strip_min_z.fill(1.0);
        self.last_strip_wall_force.fill(0.0);
        self.last_strip_ground_force.fill(0.0);
        self.last_plate_wall_force.fill(0.0);
        self.step_count = 0;
        self.sim_time = 0.0;
        self.failed = false;
        self.cache_valid = false;
        self.last_cached_dt = 0.0;
        self.steps_since_rebuild = 0;
        self.last_site_regimes.fill(u8::MAX);
        self.last_shell_active.fill(false);
        self.last_bow_masks.fill(0);
    }

    /// Set packed tendon servo targets `[seg0_L, seg0_R, ...]`.
    pub fn set_tendon_targets(&mut self, targets: &[f64]) {
        if targets.len() == self.tendon_actuator_ids.len() {
            for (&aid, &src) in self.tendon_actuator_ids.iter().zip(targets.iter()) {
                self.actuation.tendon_servo_target[aid] = src;
            }
        } else {
            for (dst, &src) in self
                .actuation
                .tendon_servo_target
                .iter_mut()
                .zip(targets.iter())
            {
                *dst = src;
            }
        }
    }

    /// Set packed yaw joint targets `[yaw_0, yaw_1, ...]`.
    pub fn set_joint_targets(&mut self, targets: &[f64]) {
        if targets.len() == self.joint_actuator_ids.len() {
            for (&aid, &src) in self.joint_actuator_ids.iter().zip(targets.iter()) {
                self.actuation.joint_targets[aid] = src;
            }
        } else {
            for (dst, &src) in self
                .actuation
                .joint_targets
                .iter_mut()
                .zip(targets.iter())
            {
                *dst = src;
            }
        }
    }

    /// Set unified targets `[tendon_targets..., joint_targets...]`.
    pub fn set_all_targets(&mut self, targets: &[f64]) {
        let nt = self.tendon_actuator_ids.len();
        let nj = self.joint_actuator_ids.len();
        let split = nt.min(targets.len());
        for (&aid, &src) in self.tendon_actuator_ids.iter().zip(targets[..split].iter()) {
            self.actuation.tendon_servo_target[aid] = src;
        }
        if targets.len() > nt {
            let rem = &targets[nt..];
            let j_cnt = nj.min(rem.len());
            for (&aid, &src) in self.joint_actuator_ids.iter().zip(rem[..j_cnt].iter()) {
                self.actuation.joint_targets[aid] = src;
            }
        }
    }

    /// Advance the ROM simulation by `steps` substeps of duration `dt` (s).
    pub fn step_n(&mut self, steps: usize, dt: f64) -> Result<RomStepDiag, SolverError> {
        let mut last = RomStepDiag {
            step_index: self.step_count,
            sim_time: self.sim_time,
            failed: self.failed,
            ..Default::default()
        };
        for _ in 0..steps {
            last = self.step(dt)?;
            if last.failed {
                break;
            }
        }
        Ok(last)
    }

    /// Advance the 10-plate (`2*N`-plate) implicit FP64 ROM simulation by one timestep `dt` (s).
    pub fn step(&mut self, dt: f64) -> Result<RomStepDiag, SolverError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(SolverError::InvalidDt(dt));
        }

        let n_plates = self.n_plates;
        let n_seg = self.n_segments;
        let h = dt;
        let interval = self.config.tangent_interval.max(1);
        let cache_usable = self.cache_valid
            && (h - self.last_cached_dt).abs() <= 1e-15
            && self.cached_inv_d.iter().all(|row| row.iter().all(|v| v.is_finite()));
        let mut do_rebuild = !cache_usable || self.steps_since_rebuild >= interval;

        // 1. Advance tendon servos & evaluate all tendons, stop-gaps, and yaw joints
        advance_tendon_servos(&self.graph.tendons, &mut self.actuation, h);
        let ms = self.mass_scale.max(1e-6);
        let body_masses: Vec<(f64, bool)> = (0..n_plates)
            .map(|p| (self.plate_masses[p] * ms, self.graph.bodies[p].is_fixed))
            .collect();
        let act_eval = evaluate_actuation_with_masses(
            n_plates,
            &self.graph.tendons,
            &self.graph.joints,
            &self.rest_poses,
            &self.poses,
            &self.vels,
            &mut self.actuation,
            0.0,
            0.0,
            false,
            true,
            true,
            Some(&body_masses),
            h,
        );
        let mut plate_ext = act_eval.body_wrenches;

        // 2. Evaluate all ARPC contact sites (wheels / anisotropic scales / pads)
        let n_sites = self.graph.contact_sites.len();
        let mut site_evals = Vec::with_capacity(n_sites);
        let mut cur_site_regimes = vec![0u8; n_sites];
        let mut next_contact_states = self.contact_states.clone();
        let mut next_contact_normals = vec![0.0; n_sites];
        let mut next_contact_slips = vec![[0.0; 2]; n_sites];
        let mut active_wheel_contacts = 0usize;

        for (si, site) in self.graph.contact_sites.iter().enumerate() {
            if let ContactAttachment::RigidBody { body_id } = site.attachment {
                if body_id >= n_plates {
                    continue;
                }
                let ev = eval_arpc_site_with_mass(
                    site,
                    self.poses[body_id],
                    self.vels[body_id],
                    self.sdf.as_ref(),
                    &self.sdf.materials,
                    &self.contact_states[si],
                    h,
                    self.config.implicit_contact,
                    self.plate_masses[body_id] * ms,
                );
                next_contact_states[si] = ev.next_state;
                next_contact_normals[si] = ev.normal_force;
                next_contact_slips[si] = ev.slip_2d;
                cur_site_regimes[si] = ev.regime_bits;
                if ev.active {
                    active_wheel_contacts += 1;
                }
                site_evals.push((body_id, ev));
            }
        }
        if cur_site_regimes != self.last_site_regimes {
            do_rebuild = true;
        }

        // 2b. Evaluate plate-body shell contact + detect enter/exit BEFORE finalizing `do_rebuild`
        let mut cur_shell_active = vec![false; n_plates];
        let mut shell_evals = Vec::with_capacity(if self.config.plate_shell_contact {
            n_plates
        } else {
            0
        });
        if self.config.plate_shell_contact {
            for p in 0..n_plates {
                let rad = self.graph.bodies[p].collision_radius;
                if rad > 0.0 {
                    let ev = eval_sdf_surface_contact(
                        self.poses[p].pos,
                        self.vels[p].lin(),
                        rad,
                        self.sdf.as_ref(),
                        &self.sdf.materials,
                        h,
                        self.config.implicit_contact,
                        1.0,
                    );
                    cur_shell_active[p] = ev.active;
                    shell_evals.push((p, ev));
                }
            }
        }
        if cur_shell_active != self.last_shell_active {
            do_rebuild = true;
        }

        // 2c. Precompute strip kinematics & evaluate calibrated bow contacts ONCE BEFORE Cholesky
        struct StripPre {
            u6: Vec6,
            u_c: Vec6,
            r_mid: Mat3,
            p_mid: Vec3,
            min_z: f64,
            bow_ev: [(f64, Vec3, Vec3, fg_contact::SdfSurfaceContactEval); 3],
        }
        let mut strip_pre = Vec::with_capacity(n_seg * 8);
        let mut cur_bow_masks = vec![0u32; n_seg];
        for s in 0..n_seg {
            let p0_i = 2 * s;
            let p1_i = 2 * s + 1;
            let pose0 = self.poses[p0_i];
            let pose1 = self.poses[p1_i];
            let v0 = self.vels[p0_i];
            let v1 = self.vels[p1_i];
            let mut mask_s = 0u32;
            const W0_ARR: [f64; 3] = [0.75, 0.50, 0.25];
            let empty_ev = fg_contact::SdfSurfaceContactEval {
                active: false,
                normal_force: 0.0,
                force_world: Vec3::ZERO,
                k_tan_3x3: Mat3::ZERO,
                mat_id: 0,
            };
            for k in 0..8 {
                let (u6, r_mid, p_mid) = self.rom.strip_kinematics(pose0, pose1, k);
                let u_c = clamp_strip_u6(u6);
                let mut min_z = 1.0_f64;
                let mut bow_ev = [
                    (0.75, Vec3::ZERO, Vec3::ZERO, empty_ev),
                    (0.50, Vec3::ZERO, Vec3::ZERO, empty_ev),
                    (0.25, Vec3::ZERO, Vec3::ZERO, empty_ev),
                ];
                if self.config.strip_bow_contact {
                    let pts = self.rom.bow_world_points(u_c, r_mid, p_mid);
                    for bp in 0..3 {
                        let p_bp = pts[bp];
                        let q_bp = self.sdf.query(p_bp);
                        min_z = min_z.min(q_bp.phi);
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
                                self.sdf.as_ref(),
                                &self.sdf.materials,
                                h,
                                self.config.implicit_contact,
                            );
                            if ev_bp.active {
                                mask_s |= 1u32 << (3 * k + bp);
                            }
                            bow_ev[bp] = (w0, r0p, r1p, ev_bp);
                        }
                    }
                }
                strip_pre.push(StripPre {
                    u6,
                    u_c,
                    r_mid,
                    p_mid,
                    min_z,
                    bow_ev,
                });
            }
            cur_bow_masks[s] = mask_s;
        }
        if self.config.strip_bow_contact && cur_bow_masks != self.last_bow_masks {
            do_rebuild = true;
        }

        // Accumulate shell & wheel ARPC wrenches (+ Contact-Schur 6x6 stiffness ONLY when rebuilding)
        let imp_c_final = self.config.implicit_contact && do_rebuild;
        let mut plate_kc = vec![Mat6::ZERO; n_plates];
        let mut next_plate_wall_f = vec![0.0; n_plates];
        for (p, ev) in &shell_evals {
            if ev.active {
                if is_wall_bow_material(ev.mat_id) {
                    next_plate_wall_f[*p] += ev.normal_force;
                }
                plate_ext[*p] += Vec6::from_parts(ev.force_world, Vec3::ZERO);
                if imp_c_final {
                    let mut k6 = Mat6::ZERO;
                    k6.set_block(0, 0, ev.k_tan_3x3);
                    plate_kc[*p] += k6;
                }
            }
        }
        for (body_id, ev) in &site_evals {
            if ev.active {
                if self.config.implicit_contact {
                    plate_ext[*body_id] += ev.wrench;
                    if imp_c_final {
                        plate_kc[*body_id] += ev.k_tan;
                    }
                } else {
                    plate_ext[*body_id] += ev.wrench - ev.wrench_comp;
                }
            }
        }

        // 3. Per-segment 8-strip ROM assembly + analytic 3-point bow contact + 12x12 Cholesky solve
        let ss = self.strip_stiffness_scale.max(1e-6);
        let k_sc = h * (h + self.rayleigh_beta) * ss;
        let damp_sc = -(h + self.rayleigh_beta) * ss;
        let ray_diag = 1.0 + self.rayleigh_alpha * h;
        let ray_m = self.rayleigh_alpha * h;
        let g = self.graph.gravity;
        let mut active_bow_contacts = 0usize;
        let mut seg_failed = false;

        let mut next_vels = self.vels.clone();
        let mut next_poses = self.poses.clone();
        let mut next_min_z = vec![1.0_f64; n_seg];
        let mut next_wall_f = vec![0.0_f64; n_seg];
        let mut next_ground_f = vec![0.0_f64; n_seg];
        let mut next_l = if do_rebuild {
            self.cached_l.clone()
        } else {
            Vec::new()
        };
        let mut next_inv_d = if do_rebuild {
            self.cached_inv_d.clone()
        } else {
            Vec::new()
        };
        let mut next_k_loc_std = if do_rebuild {
            self.cached_k_loc_std.clone()
        } else {
            Vec::new()
        };
        let mut next_bow_s = if do_rebuild {
            vec![[[0.0_f64; 12]; 12]; n_seg]
        } else {
            Vec::new()
        };

        for s in 0..n_seg {
            let p0_i = 2 * s;
            let p1_i = 2 * s + 1;
            let pose0 = self.poses[p0_i];
            let pose1 = self.poses[p1_i];
            let v0 = self.vels[p0_i];
            let v1 = self.vels[p1_i];

            let mut seg_rhs = [0.0_f64; 12];
            let mut seg_s = [[0.0_f64; 12]; 12];
            let mut seg_bow_s = [[0.0_f64; 12]; 12];
            let mut seg_min_z = 1.0_f64;
            let mut seg_wall_f = 0.0_f64;
            let mut seg_ground_f = 0.0_f64;

            for k in 0..8 {
                let pre = &strip_pre[s * 8 + k];
                let u6 = pre.u6;
                let u_c = pre.u_c;
                let r_mid = pre.r_mid;
                let p_mid = pre.p_mid;

                let (g_nl, k_loc_std) = if self.config.include_nonlinear_hessian {
                    if do_rebuild {
                        let (_, gn, hn) = eval_1strip_nl_energy_grad_hess(u_c, &self.rom.coef_nl);
                        let k_u_tot = (self.rom.k0_u + hn).symmetrize();
                        let k_safe = apply_s_flip(k_u_tot).project_spd(1e-6);
                        next_k_loc_std[s][k] = k_safe;
                        (gn, k_safe)
                    } else {
                        (
                            eval_1strip_nl_grad(u_c, &self.rom.coef_nl),
                            self.cached_k_loc_std[s][k],
                        )
                    }
                } else {
                    if do_rebuild {
                        next_k_loc_std[s][k] = self.rom.k0_std;
                    }
                    (eval_1strip_nl_grad(u_c, &self.rom.coef_nl), self.rom.k0_std)
                };

                let y_loc = (self.rom.k0_u.mul_vec(u6) + g_nl) * ss;
                let f_loc = Vec3::new(y_loc.0[0], -y_loc.0[1], -y_loc.0[2]);
                let m_loc = Vec3::new(-y_loc.0[3], -y_loc.0[4], -y_loc.0[5]);
                let fw = r_mid.mul_vec(f_loc);
                let mw = r_mid.mul_vec(m_loc);

                let r0 = p_mid - pose0.pos;
                let r1 = p_mid - pose1.pos;
                let m0 = mw + r0.cross(fw);
                let m1 = mw + r1.cross(fw);

                for i in 0..3 {
                    seg_rhs[i] -= h * fw.0[i];
                    seg_rhs[3 + i] -= h * m0.0[i];
                    seg_rhs[6 + i] += h * fw.0[i];
                    seg_rhs[9 + i] += h * m1.0[i];
                }

                // Analytic 3-point strip-bow contact against arbitrary WorldSdf (nodes E/4, E/2, 3E/4)
                let mut bow_pts_imp: Vec<(f64, Mat3, Vec3, Vec3)> = Vec::new();
                if self.config.strip_bow_contact {
                    seg_min_z = seg_min_z.min(pre.min_z);
                    for &(w0, r0p, r1p, ref ev_bp) in &pre.bow_ev {
                        if ev_bp.active {
                            active_bow_contacts += 1;
                            if is_wall_bow_material(ev_bp.mat_id) {
                                seg_wall_f += ev_bp.normal_force;
                            } else {
                                seg_ground_f += ev_bp.normal_force;
                            }
                            let w1 = 1.0 - w0;
                            let f_bp = ev_bp.force_world;
                            let t0p = r0p.cross(f_bp);
                            let t1p = r1p.cross(f_bp);
                            for i in 0..3 {
                                seg_rhs[i] += w0 * h * f_bp.0[i];
                                seg_rhs[3 + i] += w0 * h * t0p.0[i];
                                seg_rhs[6 + i] += w1 * h * f_bp.0[i];
                                seg_rhs[9 + i] += w1 * h * t1p.0[i];
                            }
                            if imp_c_final && ev_bp.k_tan_3x3.trace() > 0.0 {
                                bow_pts_imp.push((w0, ev_bp.k_tan_3x3, r0p, r1p));
                            }
                        }
                    }
                }

                if do_rebuild {
                    // Rotate k_sc * K_loc_std into world frame and assemble G^T Kw G into seg_s
                    let r6 = Mat6::from_blocks(r_mid, Mat3::ZERO, Mat3::ZERO, r_mid);
                    let kw = r6.mul_mat(k_loc_std * k_sc).mul_mat(r6.transpose());
                    let g0 = Mat6::from_blocks(
                        Mat3::IDENTITY,
                        (-r0).skew(),
                        Mat3::ZERO,
                        Mat3::IDENTITY,
                    );
                    let g1 = Mat6::from_blocks(
                        Mat3::IDENTITY,
                        (-r1).skew(),
                        Mat3::ZERO,
                        Mat3::IDENTITY,
                    );
                    let kw_g0 = kw.mul_mat(g0);
                    let kw_g1 = kw.mul_mat(g1);
                    let s00 = g0.transpose().mul_mat(kw_g0);
                    let s10 = g1.transpose().mul_mat(kw_g0) * (-1.0);
                    let s11 = g1.transpose().mul_mat(kw_g1);

                    for r in 0..6 {
                        for c in 0..=r {
                            seg_s[r][c] += s00.0[r][c];
                            seg_s[6 + r][6 + c] += s11.0[r][c];
                        }
                        for c in 0..6 {
                            seg_s[6 + r][c] += s10.0[r][c];
                        }
                    }
                    // Add implicit bow contact stiffness for all active bow points
                    for &(w0, k_tan_3, r0p, r1p) in &bow_pts_imp {
                        let w1 = 1.0 - w0;
                        let jb0 = Mat6::from_blocks(
                            Mat3::IDENTITY,
                            (-r0p).skew(),
                            Mat3::ZERO,
                            Mat3::ZERO,
                        );
                        let jb1 = Mat6::from_blocks(
                            Mat3::IDENTITY,
                            (-r1p).skew(),
                            Mat3::ZERO,
                            Mat3::ZERO,
                        );
                        let k6 = Mat6::from_blocks(k_tan_3, Mat3::ZERO, Mat3::ZERO, Mat3::ZERO);
                        let b00 = jb0.transpose().mul_mat(k6.mul_mat(jb0)) * (w0 * w0);
                        let b10 = jb1.transpose().mul_mat(k6.mul_mat(jb0)) * (w0 * w1);
                        let b11 = jb1.transpose().mul_mat(k6.mul_mat(jb1)) * (w1 * w1);
                        for r in 0..6 {
                            for c in 0..=r {
                                seg_bow_s[r][c] += b00.0[r][c];
                                seg_bow_s[6 + r][6 + c] += b11.0[r][c];
                            }
                            for c in 0..6 {
                                seg_bow_s[6 + r][c] += b10.0[r][c];
                            }
                        }
                    }
                } else {
                    // Reuse cached Cholesky factor: subtract exact cached strip damping & elastic stiffness
                    let dv_lin = (v1.lin() + v1.ang().cross(r1)) - (v0.lin() + v0.ang().cross(r0));
                    let dv_ang = v1.ang() - v0.ang();
                    let r_t = r_mid.transpose();
                    let dv_loc = Vec6::from_parts(r_t.mul_vec(dv_lin), r_t.mul_vec(dv_ang));
                    let fd_loc = k_loc_std.mul_vec(dv_loc) * damp_sc;
                    let fdw = r_mid.mul_vec(fd_loc.lin());
                    let mdw = r_mid.mul_vec(fd_loc.ang());
                    let cd0 = r0.cross(fdw);
                    let cd1 = r1.cross(fdw);
                    for i in 0..3 {
                        seg_rhs[i] -= h * fdw.0[i];
                        seg_rhs[3 + i] -= h * (mdw.0[i] + cd0.0[i]);
                        seg_rhs[6 + i] += h * fdw.0[i];
                        seg_rhs[9 + i] += h * (mdw.0[i] + cd1.0[i]);
                    }
                }
            }

            if do_rebuild {
                for r in 0..12 {
                    for c in 0..=r {
                        seg_s[r][c] += seg_bow_s[r][c];
                    }
                }
                next_bow_s[s] = seg_bow_s;
            } else if self.config.implicit_contact {
                // Subtract cached implicit contact stiffnesses * v_t for exact velocity-increment form
                let v12 = [
                    v0.0[0], v0.0[1], v0.0[2], v0.0[3], v0.0[4], v0.0[5], v1.0[0], v1.0[1],
                    v1.0[2], v1.0[3], v1.0[4], v1.0[5],
                ];
                let bow_s = &self.cached_bow_s[s];
                for r in 0..12 {
                    let mut sum = 0.0;
                    for c in 0..12 {
                        let sym_entry = if r >= c { bow_s[r][c] } else { bow_s[c][r] };
                        sum += sym_entry * v12[c];
                    }
                    seg_rhs[r] -= sum;
                }
                let kc0 = self.cached_plate_kc[p0_i].mul_vec(v0);
                let kc1 = self.cached_plate_kc[p1_i].mul_vec(v1);
                for c in 0..6 {
                    seg_rhs[c] -= kc0.0[c];
                    seg_rhs[6 + c] -= kc1.0[c];
                }
            }

            next_min_z[s] = seg_min_z;
            next_wall_f[s] = seg_wall_f;
            next_ground_f[s] = seg_ground_f;
            next_plate_wall_f[p0_i] += 0.5 * seg_wall_f;
            next_plate_wall_f[p1_i] += 0.5 * seg_wall_f;

            let m0 = self.plate_masses[p0_i] * ms;
            let m1 = self.plate_masses[p1_i] * ms;
            let i0_w = if self.config.world_fixed_inertia {
                self.plate_inertias[p0_i] * ms
            } else {
                let r = pose0.rot.to_mat3();
                r.mul_mat(self.plate_inertias[p0_i] * ms).mul_mat(r.transpose())
            };
            let i1_w = if self.config.world_fixed_inertia {
                self.plate_inertias[p1_i] * ms
            } else {
                let r = pose1.rot.to_mat3();
                r.mul_mat(self.plate_inertias[p1_i] * ms).mul_mat(r.transpose())
            };

            let gyro0 = if self.config.world_fixed_inertia {
                Vec3::ZERO
            } else {
                v0.ang().cross(i0_w.mul_vec(v0.ang()))
            };
            let gyro1 = if self.config.world_fixed_inertia {
                Vec3::ZERO
            } else {
                v1.ang().cross(i1_w.mul_vec(v1.ang()))
            };

            let mv0_lin = m0 * v0.lin();
            let mv0_ang = i0_w.mul_vec(v0.ang());
            let mv1_lin = m1 * v1.lin();
            let mv1_ang = i1_w.mul_vec(v1.ang());

            if do_rebuild {
                for c in 0..3 {
                    seg_s[c][c] += ray_diag * m0;
                    seg_s[6 + c][6 + c] += ray_diag * m1;
                    seg_rhs[c] += h * plate_ext[p0_i].0[c] + mv0_lin.0[c] + m0 * h * g.0[c];
                    seg_rhs[3 + c] += h * (plate_ext[p0_i].0[3 + c] - gyro0.0[c]) + mv0_ang.0[c];
                    seg_rhs[6 + c] += h * plate_ext[p1_i].0[c] + mv1_lin.0[c] + m1 * h * g.0[c];
                    seg_rhs[9 + c] += h * (plate_ext[p1_i].0[3 + c] - gyro1.0[c]) + mv1_ang.0[c];
                }
                for r in 0..3 {
                    for c in 0..=r {
                        seg_s[3 + r][3 + c] += ray_diag * i0_w.0[r][c];
                        seg_s[9 + r][9 + c] += ray_diag * i1_w.0[r][c];
                    }
                }
                if imp_c_final {
                    for r in 0..6 {
                        for c in 0..=r {
                            seg_s[r][c] += plate_kc[p0_i].0[r][c];
                            seg_s[6 + r][6 + c] += plate_kc[p1_i].0[r][c];
                        }
                    }
                }

                // Handle fixed bodies cleanly if any plate is pinned
                for (local_idx, pid) in [(0usize, p0_i), (6usize, p1_i)] {
                    if self.graph.bodies[pid].is_fixed {
                        for r in 0..6 {
                            for c in 0..12 {
                                seg_s[local_idx + r][c] = 0.0;
                                seg_s[c][local_idx + r] = 0.0;
                            }
                            seg_s[local_idx + r][local_idx + r] = 1.0;
                            seg_rhs[local_idx + r] = 0.0;
                        }
                    }
                }

                if !chol12_factor_and_solve(
                    &seg_s,
                    &mut next_l[s],
                    &mut next_inv_d[s],
                    &mut seg_rhs,
                ) {
                    seg_failed = true;
                    break;
                }
                next_vels[p0_i] = Vec6([
                    seg_rhs[0], seg_rhs[1], seg_rhs[2], seg_rhs[3], seg_rhs[4], seg_rhs[5],
                ]);
                next_vels[p1_i] = Vec6([
                    seg_rhs[6], seg_rhs[7], seg_rhs[8], seg_rhs[9], seg_rhs[10], seg_rhs[11],
                ]);
            } else {
                for c in 0..3 {
                    seg_rhs[c] += h * plate_ext[p0_i].0[c] + m0 * h * g.0[c] - ray_m * mv0_lin.0[c];
                    seg_rhs[3 + c] +=
                        h * (plate_ext[p0_i].0[3 + c] - gyro0.0[c]) - ray_m * mv0_ang.0[c];
                    seg_rhs[6 + c] +=
                        h * plate_ext[p1_i].0[c] + m1 * h * g.0[c] - ray_m * mv1_lin.0[c];
                    seg_rhs[9 + c] +=
                        h * (plate_ext[p1_i].0[3 + c] - gyro1.0[c]) - ray_m * mv1_ang.0[c];
                }
                if !seg_rhs.iter().all(|v| v.is_finite()) {
                    seg_failed = true;
                    break;
                }
                chol12_solve_only(&self.cached_l[s], &self.cached_inv_d[s], &mut seg_rhs);
                if !seg_rhs.iter().all(|v| v.is_finite()) {
                    seg_failed = true;
                    break;
                }
                if !self.graph.bodies[p0_i].is_fixed {
                    for c in 0..6 {
                        next_vels[p0_i].0[c] += seg_rhs[c];
                    }
                }
                if !self.graph.bodies[p1_i].is_fixed {
                    for c in 0..6 {
                        next_vels[p1_i].0[c] += seg_rhs[6 + c];
                    }
                }
            }

            if !self.graph.bodies[p0_i].is_fixed {
                next_poses[p0_i] = pose0.integrate_decoupled(next_vels[p0_i], h);
            }
            if !self.graph.bodies[p1_i].is_fixed {
                next_poses[p1_i] = pose1.integrate_decoupled(next_vels[p1_i], h);
            }
        }

        let mut max_q_err = 0.0_f64;
        let mut all_finite = !seg_failed;
        for p in 0..n_plates {
            let qn = next_poses[p].rot.norm();
            max_q_err = max_q_err.max((qn - 1.0).abs());
            if !next_poses[p].pos.norm_sq().is_finite()
                || !next_vels[p].dot(next_vels[p]).is_finite()
            {
                all_finite = false;
            }
        }
        if !all_finite {
            self.failed = true;
            self.cache_valid = false;
            return Ok(RomStepDiag {
                step_index: self.step_count,
                sim_time: self.sim_time,
                rebuilt_tangent: do_rebuild,
                active_wheel_contacts,
                active_bow_contacts,
                max_quat_norm_err: max_q_err,
                failed: true,
            });
        }

        // Atomic state commit
        self.poses = next_poses;
        self.vels = next_vels;
        self.contact_states = next_contact_states;
        self.contact_normal_forces = next_contact_normals;
        self.contact_slips = next_contact_slips;
        self.last_strip_min_z = next_min_z;
        self.last_strip_wall_force = next_wall_f;
        self.last_strip_ground_force = next_ground_f;
        self.last_plate_wall_force = next_plate_wall_f;
        self.failed = false;

        if do_rebuild {
            self.cached_l = next_l;
            self.cached_inv_d = next_inv_d;
            self.cached_k_loc_std = next_k_loc_std;
            self.cached_plate_kc = plate_kc;
            self.cached_bow_s = next_bow_s;
            self.last_site_regimes = cur_site_regimes;
            self.last_shell_active = cur_shell_active;
            self.last_bow_masks = cur_bow_masks;
            self.cache_valid = true;
            self.last_cached_dt = h;
            self.steps_since_rebuild = 1;
        } else {
            self.steps_since_rebuild += 1;
        }
        self.step_count += 1;
        self.sim_time += h;

        Ok(RomStepDiag {
            step_index: self.step_count,
            sim_time: self.sim_time,
            rebuilt_tangent: do_rebuild,
            active_wheel_contacts,
            active_bow_contacts,
            max_quat_norm_err: max_q_err,
            failed: false,
        })
    }
}

/// Rayon-parallel batch pool of independent [`RomSerpWormWorld`] environments for high-throughput
/// pure-CPU RL training and policy rollouts.
pub struct RomBatchPool {
    pub envs: Vec<RomSerpWormWorld>,
    pool: rayon::ThreadPool,
}

impl RomBatchPool {
    /// Clone `template` into `batch_size` independent ROM worlds backed by a Rayon thread pool.
    /// Pass `num_threads == 0` to use all available logical CPU cores.
    pub fn new(
        template: &RomSerpWormWorld,
        batch_size: usize,
        num_threads: usize,
    ) -> Result<Self, SolverError> {
        if batch_size == 0 {
            return Err(SolverError::Ir(
                "RomBatchPool batch_size must be >= 1".into(),
            ));
        }
        let mut builder = rayon::ThreadPoolBuilder::new();
        if num_threads > 0 {
            builder = builder.num_threads(num_threads);
        }
        let pool = builder
            .build()
            .map_err(|_| SolverError::Ir("failed to build Rayon thread pool".into()))?;
        let envs = (0..batch_size).map(|_| template.clone()).collect();
        Ok(Self { envs, pool })
    }

    #[inline]
    pub fn batch_size(&self) -> usize {
        self.envs.len()
    }

    #[inline]
    pub fn num_plates(&self) -> usize {
        self.envs[0].n_plates
    }

    #[inline]
    pub fn num_actuators(&self) -> usize {
        self.envs[0].num_total_actuators()
    }

    /// Selectively reset environments where `mask[i]` is `true`.
    pub fn reset_mask(&mut self, mask: &[bool]) {
        self.pool.install(|| {
            self.envs
                .par_iter_mut()
                .zip(mask.par_iter())
                .for_each(|(env, &do_reset)| {
                    if do_reset {
                        env.reset();
                    }
                });
        });
    }

    /// Step all environments in parallel by `substeps` steps of `dt`.
    /// Optional `actions` has flat row-major layout `[batch_size * num_actuators]`.
    pub fn step_batch_n(
        &mut self,
        substeps: usize,
        dt: f64,
        actions: Option<&[f64]>,
    ) -> Result<(), SolverError> {
        let n_act = self.num_actuators();
        if let Some(act) = actions {
            if act.len() != self.envs.len() * n_act {
                return Err(SolverError::Ir(
                    "actions slice length must equal batch_size * num_actuators".into(),
                ));
            }
        }
        self.pool.install(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .try_for_each(|(idx, env)| {
                    if let Some(act) = actions {
                        let start = idx * n_act;
                        env.set_all_targets(&act[start..start + n_act]);
                    }
                    env.step_n(substeps, dt).map(|_| ())
                })
        })
    }
}

// ================================================================================================
// Generalized Topology-Agnostic Continuum ROM (`BeamRomPrototype`, `BeamRomEdge`, `GenericRomWorld`)
// ================================================================================================

/// Generalized nonlinear polynomial prototype condensed from an arbitrary beam edge
/// (Corotational Euler-Bernoulli/Timoshenko OR Discrete Elastic Rod, curved or straight,
/// clamped-clamped or free cantilever).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeamRomPrototype {
    pub name: String,
    pub nl_basis: NlBasisKind,
    /// Strictly SPD `6x6` rest condensed stiffness in standard `[dx, dy, dz, rx, ry, rz]` frame.
    pub k0_std: Mat6,
    /// Strictly SPD `6x6` rest condensed stiffness in `[xa = L_rest - dx, yr, zl, tx, by, bz]`.
    pub k0_u: Mat6,
    /// Masked 31-parameter nonlinear residual potential coefficients (`0` when `IsotropicLinear`).
    pub coef_nl: [f64; 31],
    /// Optional 6-param mid-arch bow predictor (`[1, xa, xa^2, xa^3, yr, bz^2]`).
    pub bow_coef: [f64; 6],
    /// Optional 14-param quarter-arch bow predictor (`qx[0..4], qy_avg[4..10], qy_diff[10..14]`).
    pub bow_q_coef: [f64; 14],
    pub enable_bow_contact: bool,
    pub bow_contact_radius_m: f64,
    #[serde(default)]
    pub fit_stats: RomFitStats,
}

impl BeamRomPrototype {
    /// Condense exact rest `6x6` endpoint stiffness `K0_std` for any `BeamEdgeSpec` in `graph`.
    pub fn condense_from_beam(
        graph: &RigidFlexGraph,
        beam_id: usize,
        nl_basis: NlBasisKind,
        enable_bow_contact: bool,
        bow_contact_radius_m: f64,
    ) -> Result<Self, SolverError> {
        graph.validate().map_err(|e| SolverError::Ir(e.to_string()))?;
        let beam = graph
            .beams
            .get(beam_id)
            .ok_or_else(|| SolverError::Ir(format!("beam_id {beam_id} out of bounds")))?;
        let p0_rest = graph.bodies[beam.body_a].rest_pose;
        let p0_c = p0_rest.transform_point(beam.clamp_a.pos);
        let mid_pos = sample_chain_at_frac(&beam.centerline_rest_poses, 0.5);
        let fallback_rot = p0_rest.rot.mul(beam.clamp_a.rot).to_mat3();

        let (p1_rest_pos, p1_c) = match (beam.body_b, beam.clamp_b) {
            (Some(bb), Some(cb)) => (
                graph.bodies[bb].rest_pose.pos,
                graph.bodies[bb].rest_pose.transform_point(cb.pos),
            ),
            (Some(bb), None) => (graph.bodies[bb].rest_pose.pos, graph.bodies[bb].rest_pose.pos),
            (None, _) => {
                let tip = beam.centerline_rest_poses.last().map_or(p0_c, |s| s.pos);
                (tip, tip)
            }
        };

        let (c_mid, r_sr, _chord_len) = extract_beam_arch_frame(p0_c, p1_c, mid_pos, fallback_rot);
        let ex = r_sr.col(0);
        let ey = r_sr.col(1);
        let bow_rest_mid = (mid_pos - c_mid).dot(ey);
        let q4 = sample_chain_at_frac(&beam.centerline_rest_poses, 0.25) - c_mid;
        let q12 = sample_chain_at_frac(&beam.centerline_rest_poses, 0.75) - c_mid;
        let qx_rest = 0.5 * (q12.dot(ex) - q4.dot(ex));
        let qy_rest = 0.5 * (q4.dot(ey) + q12.dot(ey));

        let k0_std = if let Some(bb) = beam.body_b {
            // Standalone 2-body graph isolating `beam` for exact O(E) Schur condensation
            let mut sub_b0 = graph.bodies[beam.body_a].clone();
            sub_b0.id = 0;
            sub_b0.is_fixed = false;
            let mut sub_b1 = graph.bodies[bb].clone();
            sub_b1.id = 1;
            sub_b1.is_fixed = false;
            let mut sub_beam = beam.clone();
            sub_beam.id = 0;
            sub_beam.body_a = 0;
            sub_beam.body_b = Some(1);
            let sub_graph = RigidFlexGraph {
                name: "proto_condense".into(),
                gravity: Vec3::ZERO,
                bodies: vec![sub_b0, sub_b1],
                beams: vec![sub_beam],
                ..RigidFlexGraph::default()
            };
            let analysis = sub_graph
                .analyze()
                .map_err(|e| SolverError::Ir(e.to_string()))?;
            let total = analysis.indexing.total_nodes;
            let mut rest_poses = vec![Se3::IDENTITY; total];
            rest_poses[0] = graph.bodies[beam.body_a].rest_pose;
            rest_poses[1] = graph.bodies[bb].rest_pose;
            let map = &analysis.indexing.beam_maps[0];
            for (li, &nid) in map.free_node_ids.iter().enumerate() {
                rest_poses[nid] = beam.centerline_rest_poses[li + 1];
            }

            let s_bb = match beam.formulation {
                fg_ir::BeamFormulation::CorotationalEulerBernoulli
                | fg_ir::BeamFormulation::CorotationalTimoshenko => {
                    let b_data = CorotationalBeamData::from_spec(
                        &sub_graph.beams[0],
                        map,
                        &rest_poses,
                        false,
                    );
                    let ev = b_data.evaluate(map, &rest_poses, false);
                    let n_free = beam.n_elements.saturating_sub(1);
                    if n_free == 0 {
                        ev.elem_k[0].block6(1, 1)
                    } else {
                        let zero_rhs = vec![Vec6::ZERO; n_free];
                        let (_, contrib) = CorotationalBeamFactor::factor_and_condense(
                            0,
                            0,
                            Some(1),
                            &ev.elem_k,
                            &[],
                            &zero_rhs,
                        )?;
                        contrib.s_bb
                    }
                }
                fg_ir::BeamFormulation::DiscreteElasticRod => {
                    let (der_data, der_state) = DerBeamData::from_spec(&sub_graph.beams[0]);
                    let zero_v = vec![Vec6::ZERO; total];
                    let out = der_data.assemble_and_condense(
                        map,
                        &rest_poses,
                        &zero_v,
                        None,
                        None,
                        &der_state,
                        Vec3::ZERO,
                        &[],
                        &[],
                        1.0,
                        1e-12,
                        1.0,
                        false,
                        true,
                    )?;
                    out.contrib.s_bb
                }
            };
            let r_p1_m = p1_rest_pos - c_mid;
            let j_m2p1 = Mat6::from_blocks(
                r_sr,
                (-r_p1_m).skew().mul_mat(r_sr),
                Mat3::ZERO,
                r_sr,
            );
            j_m2p1
                .transpose()
                .mul_mat(s_bb)
                .mul_mat(j_m2p1)
                .symmetrize()
                .project_spd(1e-9)
        } else {
            // Free cantilever tip (body_b == None): zero inter-body elastic bridge
            Mat6::ZERO
        };

        let (evals, _) = k0_std.sym_eigen();
        let min_eig = evals.iter().copied().fold(f64::INFINITY, f64::min);
        let k0_u = apply_s_flip(k0_std);
        let mut bow_coef = [0.0; 6];
        bow_coef[0] = bow_rest_mid;
        let mut bow_q_coef = [0.0; 14];
        bow_q_coef[0] = qx_rest;
        bow_q_coef[4] = qy_rest;

        Ok(Self {
            name: beam.name.clone(),
            nl_basis,
            k0_std,
            k0_u,
            coef_nl: [0.0; 31],
            bow_coef,
            bow_q_coef,
            enable_bow_contact,
            bow_contact_radius_m,
            fit_stats: RomFitStats {
                k0_min_eig: min_eig,
                ..Default::default()
            },
        })
    }

    /// Fit nonlinear potential `coef_nl` + optional bow polynomials via topology-agnostic
    /// 2-body endpoint wrench sweeps (`n_samples` converged FEM equilibria).
    pub fn fit_from_beam(
        graph: &RigidFlexGraph,
        beam_id: usize,
        nl_basis: NlBasisKind,
        enable_bow_contact: bool,
        bow_contact_radius_m: f64,
        n_samples: usize,
    ) -> Result<Self, SolverError> {
        let mut proto = Self::condense_from_beam(
            graph,
            beam_id,
            nl_basis,
            enable_bow_contact,
            bow_contact_radius_m,
        )?;
        let beam = &graph.beams[beam_id];
        let Some(bb) = beam.body_b else {
            return Ok(proto);
        };
        if nl_basis == NlBasisKind::IsotropicLinear || n_samples == 0 {
            return Ok(proto);
        }

        // Build minimal 2-body FEM sandbox (body 0 fixed, body 1 quasi-statically prescribed via 1e8 mass)
        let mut b0 = graph.bodies[beam.body_a].clone();
        b0.id = 0;
        b0.is_fixed = true;
        let mut b1 = graph.bodies[bb].clone();
        b1.id = 1;
        b1.is_fixed = false;
        b1.mass = 1e8;
        b1.inertia = Mat3::diag([1e5, 1e5, 1e5]);
        let mut sub_beam = beam.clone();
        sub_beam.id = 0;
        sub_beam.body_a = 0;
        sub_beam.body_b = Some(1);
        sub_beam.material.rayleigh_beta = sub_beam.material.rayleigh_beta.max(0.005);
        sub_beam.interior_node_contact_radius = None;
        sub_beam.enable_self_contact = false;

        let sub_graph = RigidFlexGraph {
            name: format!("proto_fit_{}", beam.name),
            gravity: Vec3::ZERO,
            bodies: vec![b0, b1],
            beams: vec![sub_beam],
            ..RigidFlexGraph::default()
        };

        let p0_rest = sub_graph.bodies[0].rest_pose;
        let p1_rest = sub_graph.bodies[1].rest_pose;
        let p0_c = p0_rest.transform_point(beam.clamp_a.pos);
        let p1_c = match beam.clamp_b {
            Some(cb) => p1_rest.transform_point(cb.pos),
            None => p1_rest.pos,
        };
        let mid_rest = sample_chain_at_frac(&beam.centerline_rest_poses, 0.5);
        let (_c_mid, r_sr_0, chord_len) = extract_beam_arch_frame(
            p0_c,
            p1_c,
            mid_rest,
            p0_rest.rot.mul(beam.clamp_a.rot).to_mat3(),
        );
        let q_mid_0 = Quat::from_mat3(r_sr_0);
        let q_sr_a = p0_rest.rot.conj().mul(q_mid_0);
        let q_sr_b = p1_rest.rot.conj().mul(q_mid_0);
        let t_p0 = beam.clamp_a.pos;
        let t_p1 = beam.clamp_b.map_or(Vec3::ZERO, |c| c.pos);

        // Build wrench perturbation schedule scaled to K0 stiffness, chord length & rest bow
        let kx = proto.k0_std.0[0][0].abs().max(1.0);
        let ky = proto.k0_std.0[1][1].abs().max(1.0);
        let kbz = proto.k0_std.0[5][5].abs().max(1e-3);
        let is_arched = proto.bow_coef[0].abs() > 1e-4;
        let ref_dx = if is_arched {
            (0.10 * chord_len).clamp(0.002, 0.025)
        } else {
            (0.005 * chord_len).clamp(0.0002, 0.003)
        };
        let ref_dy = (0.06 * chord_len).clamp(0.001, 0.015);
        let ref_ang = 0.20_f64;

        let n_samp = n_samples.max(48);
        let mut probes = Vec::with_capacity(n_samp);
        let mut rng: u64 = 0x5EED_BEEF_1234_5679;
        let mut rand_s = || -> f64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 11) as f64) / ((1u64 << 53) as f64);
            2.0 * u - 1.0
        };
        for i in 0..n_samp {
            let s = (i as f64) / ((n_samp - 1).max(1) as f64);
            let mode = i % 4;
            let (fx, fy, fz, mx, my, mz) = match mode {
                0 => (-kx * ref_dx * s, 0.0, 0.0, 0.0, 0.0, 0.0),
                1 => (0.0, ky * ref_dy * (2.0 * s - 1.0), 0.0, 0.0, 0.0, kbz * ref_ang * (2.0 * s - 1.0)),
                2 => (
                    -kx * ref_dx * 0.5 * (0.3 + 0.7 * rand_s().abs()),
                    ky * ref_dy * 0.5 * rand_s(),
                    ky * ref_dy * 0.25 * rand_s(),
                    0.0,
                    0.0,
                    kbz * ref_ang * 0.6 * rand_s(),
                ),
                _ => (
                    -kx * ref_dx * 0.6 * rand_s().abs(),
                    ky * ref_dy * 0.6 * rand_s(),
                    ky * ref_dy * 0.3 * rand_s(),
                    kbz * ref_ang * 0.25 * rand_s(),
                    kbz * ref_ang * 0.25 * rand_s(),
                    kbz * ref_ang * 0.6 * rand_s(),
                ),
            };
            probes.push(Vec6([fx, fy, fz, mx, my, mz]));
        }

        struct FitSample {
            u6: Vec6,
            y_k: Vec6,
            r_mid: Mat3,
            p_mid: Vec3,
            p1_pos: Vec3,
            w1_end: Vec6,
            bow_y: f64,
            p4_loc: Vec3,
            p12_loc: Vec3,
        }

        let mut base_cfg = SolverConfig::serpworm_kelvin_parity();
        base_cfg.contact = ContactBackend::None;
        base_cfg.use_strain_jacobian = true;
        base_cfg.use_geometric_stiffness = true;
        base_cfg.project_corot_hessian_spd = true;

        let edge_helper = BeamRomEdge {
            beam_id: 0,
            proto_id: 0,
            body_a: 0,
            body_b: Some(1),
            t_p0,
            t_p1,
            q_sr_a,
            q_sr_b,
            l_rest: chord_len,
            mass_kg: 0.0,
            bow_contact_radius: None,
        };

        let samples: Vec<FitSample> = probes
            .par_iter()
            .filter_map(|&w_loc| {
                let mut sg = sub_graph.clone();
                sg.tendons.clear();
                let mut w = FlexGraphWorld::new(
                    sg,
                    WorldSdf::new(MaterialLibrary::standard()),
                    base_cfg.clone(),
                )
                .ok()?;

                // Quasi-static displacement probing via direct spring-damped relaxation on body 1:
                // divide w_loc in the strip local frame first, then rotate into world frame.
                let dt = 0.001;
                let max_disp = 0.25 * chord_len.max(0.05);
                let disp_loc = Vec3::new(
                    (w_loc.lin().x() / kx).clamp(-max_disp, max_disp),
                    (w_loc.lin().y() / ky).clamp(-max_disp, max_disp),
                    (w_loc.lin().z() / ky).clamp(-max_disp, max_disp),
                );
                let ang_loc = Vec3::new(
                    (w_loc.ang().x() / kbz).clamp(-0.35, 0.35),
                    (w_loc.ang().y() / kbz).clamp(-0.35, 0.35),
                    (w_loc.ang().z() / kbz).clamp(-0.35, 0.35),
                );
                let disp_w = r_sr_0.mul_vec(disp_loc);
                let ang_w = r_sr_0.mul_vec(ang_loc);
                let target_p1 = Se3::new(
                    p1_rest.pos + disp_w,
                    Quat::exp(ang_w).mul(p1_rest.rot).normalized(),
                );
                for st in 0..160 {
                    let frac = ((st + 1) as f64 / 90.0).min(1.0);
                    let interp = Se3::new(
                        p1_rest.pos * (1.0 - frac) + target_p1.pos * frac,
                        p1_rest
                            .rot
                            .mul(Quat::exp(p1_rest.rot.conj().mul(target_p1.rot).log() * frac))
                            .normalized(),
                    );
                    w.state.poses[1] = interp;
                    w.state.vels[1] = Vec6::ZERO;
                    w.step(dt).ok()?;
                    if w.state.failed {
                        return None;
                    }
                    let mut max_v = 0.0_f64;
                    for v in &mut w.state.vels[2..] {
                        *v = *v * 0.85;
                        max_v = max_v.max(v.norm());
                    }
                    if st >= 105 && max_v < 2e-4 {
                        break;
                    }
                }
                w.state.poses[1] = target_p1;
                w.state.vels[1] = Vec6::ZERO;

                let p0 = w.state.poses[0];
                let p1 = w.state.poses[1];
                let map = &w.analysis.indexing.beam_maps[0];
                let w1_end = match &w.beams[0] {
                    crate::world::BeamRuntime::Corotational(b_data) => {
                        let ev = b_data.evaluate(map, &w.state.poses, false);
                        let f_end = ev.elem_elastic[b_data.n_elements - 1];
                        Vec6([
                            f_end.0[6], f_end.0[7], f_end.0[8], f_end.0[9], f_end.0[10], f_end.0[11],
                        ])
                    }
                    crate::world::BeamRuntime::Der(d_data) => {
                        let dst = w.state.der_states[0].as_ref()?;
                        let out = d_data
                            .assemble_and_condense(
                                map,
                                &w.state.poses,
                                &w.state.vels,
                                None,
                                None,
                                dst,
                                Vec3::ZERO,
                                &[],
                                &[],
                                dt,
                                0.0,
                                1.0,
                                false,
                                true,
                            )
                            .ok()?;
                        // `DerBeamData::assemble_and_condense` already returns elastic restoring wrench `-grad_b E`.
                        out.end_b_rhs
                    }
                };

                let (u6, r_mid, p_mid) = edge_helper.kinematics(p0, p1);
                let r_p1_to_mid = p1.pos - p_mid;
                let fk_w = w1_end.lin();
                let mk_mid_w = w1_end.ang() + r_p1_to_mid.cross(fk_w);
                let r_mid_t = r_mid.transpose();
                let fk_loc = r_mid_t.mul_vec(fk_w);
                let mk_loc = r_mid_t.mul_vec(mk_mid_w);
                let y_k = Vec6([
                    fk_loc.x(),
                    -fk_loc.y(),
                    -fk_loc.z(),
                    -mk_loc.x(),
                    -mk_loc.y(),
                    -mk_loc.z(),
                ]);

                let n_c = map.chain_node_ids.len();
                let mut chain_poses = Vec::with_capacity(n_c);
                for &nid in &map.chain_node_ids {
                    chain_poses.push(w.state.poses[nid]);
                }
                let q4_pos = sample_chain_at_frac(&chain_poses, 0.25);
                let mid_pos = sample_chain_at_frac(&chain_poses, 0.50);
                let q12_pos = sample_chain_at_frac(&chain_poses, 0.75);
                Some(FitSample {
                    u6,
                    y_k,
                    r_mid,
                    p_mid,
                    p1_pos: p1.pos,
                    w1_end,
                    bow_y: r_mid_t.mul_vec(mid_pos - p_mid).y(),
                    p4_loc: r_mid_t.mul_vec(q4_pos - p_mid),
                    p12_loc: r_mid_t.mul_vec(q12_pos - p_mid),
                })
            })
            .collect();

        if samples.len() < 8 {
            return Ok(proto);
        }

        // Fit masked 31-parameter nonlinear potential with ridge regularization
        let wt = [1.0, 1.0, 1.0, 10.0, 10.0, 10.0];
        let mut ata_31 = vec![0.0; 31 * 31];
        let mut atb_31 = vec![0.0; 31];
        for i in 0..31 {
            ata_31[i * 31 + i] = 1e-4;
        }
        let mut ata_b = vec![0.0; 36];
        let mut atb_mid = vec![0.0; 6];
        let mut atb_qya = vec![0.0; 6];
        let mut ata_qx = vec![0.0; 16];
        let mut atb_qx = vec![0.0; 4];
        let mut ata_qd = vec![0.0; 16];
        let mut atb_qd = vec![0.0; 4];
        for i in 0..6 {
            ata_b[i * 6 + i] = 1e-9;
        }
        for i in 0..4 {
            ata_qx[i * 4 + i] = 1e-9;
            ata_qd[i * 4 + i] = 1e-9;
        }

        let mask: [f64; 31] = match nl_basis {
            NlBasisKind::Z2Bow31 | NlBasisKind::AxisymmetricCubic => [1.0; 31],
            NlBasisKind::PlanarLeafBending => {
                // Keep axial + planar bending/shear + out-of-plane geometric coupling
                let mut m = [0.0; 31];
                for c in [0, 3, 4, 6, 7, 8, 9, 10, 14, 15, 18, 22, 23, 24, 25, 28, 30] {
                    m[c] = 1.0;
                }
                m
            }
            NlBasisKind::IsotropicLinear => [0.0; 31],
        };

        for s in &samples {
            let u = clamp_strip_u6(s.u6);
            let y_res = s.y_k - proto.k0_u.mul_vec(u);
            let g = eval_1strip_nl_basis_grad(u);
            for r in 0..6 {
                let wr = wt[r];
                let yr_w = y_res.0[r] * wr;
                for c in 0..31 {
                    let g_rc = g[r][c] * wr * mask[c];
                    if g_rc == 0.0 {
                        continue;
                    }
                    atb_31[c] += g_rc * yr_w;
                    for c2 in c..31 {
                        let g_rc2 = g[r][c2] * wr * mask[c2];
                        if g_rc2 != 0.0 {
                            ata_31[c * 31 + c2] += g_rc * g_rc2;
                        }
                    }
                }
            }
            if enable_bow_contact {
                let xa = u.0[0];
                let yr = u.0[1];
                let bz = u.0[5];
                let xb = [1.0, xa, xa * xa, xa * xa * xa, yr, bz * bz];
                let xqx = [1.0, xa, xa * xa, bz * bz];
                let xqd = [yr, bz, xa * yr, xa * bz];
                let qx_t = 0.5 * (s.p12_loc.x() - s.p4_loc.x());
                let qya_t = 0.5 * (s.p4_loc.y() + s.p12_loc.y());
                let qyd_t = 0.5 * (s.p12_loc.y() - s.p4_loc.y());
                for i in 0..6 {
                    atb_mid[i] += xb[i] * s.bow_y;
                    atb_qya[i] += xb[i] * qya_t;
                    for j in i..6 {
                        ata_b[i * 6 + j] += xb[i] * xb[j];
                    }
                }
                for i in 0..4 {
                    atb_qx[i] += xqx[i] * qx_t;
                    atb_qd[i] += xqd[i] * qyd_t;
                    for j in i..4 {
                        ata_qx[i * 4 + j] += xqx[i] * xqx[j];
                        ata_qd[i * 4 + j] += xqd[i] * xqd[j];
                    }
                }
            }
        }
        for i in 0..31 {
            for j in (i + 1)..31 {
                ata_31[j * 31 + i] = ata_31[i * 31 + j];
            }
        }
        if let Some(coef) = solve_spd_dense(31, &ata_31, &atb_31) {
            for i in 0..31 {
                proto.coef_nl[i] = coef[i] * mask[i];
            }
        }
        if enable_bow_contact {
            for i in 0..6 {
                for j in (i + 1)..6 {
                    ata_b[j * 6 + i] = ata_b[i * 6 + j];
                }
            }
            for i in 0..4 {
                for j in (i + 1)..4 {
                    ata_qx[j * 4 + i] = ata_qx[i * 4 + j];
                    ata_qd[j * 4 + i] = ata_qd[i * 4 + j];
                }
            }
            if let Some(bv) = solve_spd_dense(6, &ata_b, &atb_mid) {
                proto.bow_coef.copy_from_slice(&bv);
            }
            if let (Some(qx), Some(qya), Some(qyd)) = (
                solve_spd_dense(4, &ata_qx, &atb_qx),
                solve_spd_dense(6, &ata_b, &atb_qya),
                solve_spd_dense(4, &ata_qd, &atb_qd),
            ) {
                proto.bow_q_coef[0..4].copy_from_slice(&qx);
                proto.bow_q_coef[4..10].copy_from_slice(&qya);
                proto.bow_q_coef[10..14].copy_from_slice(&qyd);
            }
        }

        let mut f_err_sq = 0.0;
        let mut m_err_sq = 0.0;
        let mut f_tot_sq = 0.0;
        let mut m_tot_sq = 0.0;
        for s in &samples {
            let u = clamp_strip_u6(s.u6);
            let pred_y = proto.k0_u.mul_vec(u) + eval_1strip_nl_grad(u, &proto.coef_nl);
            let f_loc = Vec3::new(pred_y.0[0], -pred_y.0[1], -pred_y.0[2]);
            let m_loc = Vec3::new(-pred_y.0[3], -pred_y.0[4], -pred_y.0[5]);
            let fw = s.r_mid.mul_vec(f_loc);
            let mw = s.r_mid.mul_vec(m_loc);
            let r_p1_mid = s.p1_pos - s.p_mid;
            let pred_w1 = Vec6::from_parts(fw, mw - r_p1_mid.cross(fw));
            let err = pred_w1 - s.w1_end;
            f_err_sq += err.lin().norm_sq();
            m_err_sq += err.ang().norm_sq();
            f_tot_sq += s.w1_end.lin().norm_sq();
            m_tot_sq += s.w1_end.ang().norm_sq();
        }
        let nb_f = samples.len() as f64;
        proto.fit_stats.f_rmse_n = (f_err_sq / (3.0 * nb_f)).sqrt();
        proto.fit_stats.m_rmse_nm = (m_err_sq / (3.0 * nb_f)).sqrt();
        proto.fit_stats.f_r2 = 1.0 - f_err_sq / f_tot_sq.max(1e-12);
        proto.fit_stats.m_r2 = 1.0 - m_err_sq / m_tot_sq.max(1e-12);
        proto.fit_stats.n_samples = samples.len();

        // Safeguard: revert polynomial `coef_nl` to zero if under-constrained or degraded fit
        if !proto.fit_stats.f_r2.is_finite()
            || !proto.fit_stats.m_r2.is_finite()
            || proto.fit_stats.f_r2 < 0.25
            || proto.fit_stats.m_r2 < 0.25
        {
            proto.coef_nl = [0.0; 31];
            let mut lin_f_sq = 0.0;
            let mut lin_m_sq = 0.0;
            for s in &samples {
                let u = clamp_strip_u6(s.u6);
                let pred_y = proto.k0_u.mul_vec(u);
                let f_loc = Vec3::new(pred_y.0[0], -pred_y.0[1], -pred_y.0[2]);
                let m_loc = Vec3::new(-pred_y.0[3], -pred_y.0[4], -pred_y.0[5]);
                let fw = s.r_mid.mul_vec(f_loc);
                let mw = s.r_mid.mul_vec(m_loc);
                let r_p1_mid = s.p1_pos - s.p_mid;
                let pred_w1 = Vec6::from_parts(fw, mw - r_p1_mid.cross(fw));
                let err = pred_w1 - s.w1_end;
                lin_f_sq += err.lin().norm_sq();
                lin_m_sq += err.ang().norm_sq();
            }
            proto.fit_stats.f_rmse_n = (lin_f_sq / (3.0 * nb_f)).sqrt();
            proto.fit_stats.m_rmse_nm = (lin_m_sq / (3.0 * nb_f)).sqrt();
            proto.fit_stats.f_r2 = 1.0 - lin_f_sq / f_tot_sq.max(1e-12);
            proto.fit_stats.m_r2 = 1.0 - lin_m_sq / m_tot_sq.max(1e-12);
        }
        Ok(proto)
    }

    #[inline]
    pub fn bow_world_points(&self, u_clamped: Vec6, r_mid: Mat3, p_mid: Vec3) -> [Vec3; 3] {
        let xa = u_clamped.0[0];
        let yr = u_clamped.0[1];
        let bz = u_clamped.0[5];
        let xa2 = xa * xa;
        let xa3 = xa2 * xa;
        let bz2 = bz * bz;
        let bow_y_mid = self.bow_coef[0]
            + self.bow_coef[1] * xa
            + self.bow_coef[2] * xa2
            + self.bow_coef[3] * xa3
            + self.bow_coef[4] * yr
            + self.bow_coef[5] * bz2;
        let qx = self.bow_q_coef[0]
            + self.bow_q_coef[1] * xa
            + self.bow_q_coef[2] * xa2
            + self.bow_q_coef[3] * bz2;
        let qy_avg = self.bow_q_coef[4]
            + self.bow_q_coef[5] * xa
            + self.bow_q_coef[6] * xa2
            + self.bow_q_coef[7] * xa3
            + self.bow_q_coef[8] * yr
            + self.bow_q_coef[9] * bz2;
        let qy_diff = self.bow_q_coef[10] * yr
            + self.bow_q_coef[11] * bz
            + self.bow_q_coef[12] * (xa * yr)
            + self.bow_q_coef[13] * (xa * bz);
        let ex = r_mid.col(0);
        let ey = r_mid.col(1);
        [
            p_mid + (-qx) * ex + (qy_avg - qy_diff) * ey,
            p_mid + bow_y_mid * ey,
            p_mid + qx * ex + (qy_avg + qy_diff) * ey,
        ]
    }
}

/// Instantiated continuum ROM edge connecting `body_a` to optional `body_b` via a shared prototype.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeamRomEdge {
    pub beam_id: usize,
    pub proto_id: usize,
    pub body_a: usize,
    pub body_b: Option<usize>,
    pub t_p0: Vec3,
    pub t_p1: Vec3,
    pub q_sr_a: Quat,
    pub q_sr_b: Quat,
    pub l_rest: f64,
    pub mass_kg: f64,
    pub bow_contact_radius: Option<f64>,
}

impl BeamRomEdge {
    /// Compute local 6-DOF displacement `u6`, midpoint arch rotation `r_mid`, and `p_mid`.
    #[inline]
    pub fn kinematics(&self, p0: Se3, p1: Se3) -> (Vec6, Mat3, Vec3) {
        let p0k = p0.pos + p0.rot.rotate(self.t_p0);
        let p1k = p1.pos + p1.rot.rotate(self.t_p1);
        let q0k = p0.rot.mul(self.q_sr_a);
        let q1k = p1.rot.mul(self.q_sr_b);
        let wk = q0k.conj().mul(q1k).log();
        let th = wk.norm();
        let sk = if th < 1e-8 {
            0.25 - (th * th) / 384.0
        } else {
            (0.25 * th).sin() / th
        };
        let qhalf = Quat::new(wk.x() * sk, wk.y() * sk, wk.z() * sk, (0.25 * th).cos());
        let r_mid = q0k.mul(qhalf).normalized().to_mat3();
        let dk = p1k - p0k;
        let p_mid = 0.5 * (p0k + p1k);
        let ut_raw = r_mid.transpose().mul_vec(dk);
        let u6 = Vec6([
            self.l_rest - ut_raw.x(),
            ut_raw.y(),
            ut_raw.z(),
            wk.x(),
            wk.y(),
            wk.z(),
        ]);
        (u6, r_mid, p_mid)
    }
}

/// Topology-agnostic pure-Rust FP64 Reduced-Order Model simulator powered by `RigidSchurFactor`
/// (`BlockDiagonalPairs`, `TreeChain`, `SparseGeneral`) covering arbitrary rigid-flexible robots.
#[derive(Clone)]
pub struct GenericRomWorld {
    pub graph: RigidFlexGraph,
    pub analysis: GraphTopologyAnalysis,
    pub prototypes: Vec<Arc<BeamRomPrototype>>,
    pub edges: Vec<BeamRomEdge>,
    pub sdf: Arc<WorldSdf>,
    pub materials: MaterialLibrary,
    pub config: RomSerpWormConfig,
    pub rayleigh_alpha: f64,
    pub rayleigh_beta: f64,
    pub strip_stiffness_scale: f64,
    pub mass_scale: f64,
    pub body_masses: Vec<f64>,
    pub body_inertias: Vec<Mat3>,
    pub rest_poses: Vec<Se3>,
    pub poses: Vec<Se3>,
    pub vels: Vec<Vec6>,
    pub actuation: ActuationState,
    pub contact_states: Vec<ArpcSiteState>,
    pub contact_normal_forces: Vec<f64>,
    pub contact_slips: Vec<[f64; 2]>,
    pub last_edge_min_z: Vec<f64>,
    pub last_edge_wall_force: Vec<f64>,
    pub last_edge_ground_force: Vec<f64>,
    pub step_count: u64,
    pub sim_time: f64,
    pub failed: bool,
    pub tendon_actuator_ids: Vec<usize>,
    pub joint_actuator_ids: Vec<usize>,
    pub joint_actuator_joint_indices: Vec<usize>,
    pub(crate) cached_rigid_factor: Option<RigidSchurFactor>,
    pub(crate) cached_edge_k_loc: Vec<Mat6>,
    pub(crate) cached_body_kc: Vec<Mat6>,
    pub(crate) cached_edge_contact_s: Vec<(Mat6, Mat6, Mat6)>,
    pub(crate) cached_joint_blocks: Vec<(usize, usize, Mat6)>,
    pub(crate) cache_valid: bool,
    last_cached_dt: f64,
    steps_since_rebuild: usize,
    last_site_regimes: Vec<u8>,
    last_shell_active: Vec<bool>,
    last_bow_masks: Vec<u8>,
    body_collision_pairs: Vec<(usize, usize)>,
    base_site_modes: Vec<ContactMode>,
    base_tendon_stiffness: Vec<f64>,
    base_tendon_slack: Vec<f64>,
    base_joint_kp: Vec<f64>,
    base_joint_kd: Vec<f64>,
    last_body_col_mask: Vec<bool>,
    #[cfg(feature = "faer-sparse")]
    faer_pattern: Option<FaerSparsePattern>,
}

impl GenericRomWorld {
    /// Construct and condense/fit a topology-agnostic [`GenericRomWorld`] from any `RigidFlexGraph`.
    pub fn from_graph(
        graph: RigidFlexGraph,
        rom_hints: Option<&GraphRomSpec>,
        sdf: WorldSdf,
        config: RomSerpWormConfig,
        fit_samples: usize,
    ) -> Result<Self, SolverError> {
        graph.validate().map_err(|e| SolverError::Ir(e.to_string()))?;
        let analysis = graph.analyze().map_err(|e| SolverError::Ir(e.to_string()))?;
        let spec = match rom_hints {
            Some(h) => {
                graph
                    .validate_rom_hints(h)
                    .map_err(|e| SolverError::Ir(e.to_string()))?;
                if h.bundles.is_empty() {
                    let mut inferred = graph.infer_rom_spec();
                    inferred.default_basis = h.default_basis;
                    inferred.fit_samples = h.fit_samples;
                    for b in &mut inferred.bundles {
                        b.nl_basis = h.default_basis;
                    }
                    inferred
                } else {
                    h.clone()
                }
            }
            None => graph.infer_rom_spec(),
        };

        #[derive(Clone, Copy)]
        struct BeamAssign {
            proto_id: usize,
            enable_bow: bool,
            bow_r: f64,
        }
        let n_beams = graph.beams.len();
        let mut beam_to_bundle: Vec<Option<BeamAssign>> = vec![None; n_beams];
        let mut prototypes = Vec::with_capacity(spec.bundles.len());

        for bundle in &spec.bundles {
            let ids: Vec<usize> = if bundle.beam_ids.is_empty() {
                (0..n_beams).collect()
            } else {
                bundle.beam_ids.clone()
            };
            if ids.is_empty() {
                continue;
            }
            let ns = if bundle.calibration_samples > 0 {
                bundle.calibration_samples
            } else if spec.fit_samples > 0 {
                spec.fit_samples
            } else {
                fit_samples
            };
            let rep = ids[0];
            let proto = Arc::new(BeamRomPrototype::fit_from_beam(
                &graph,
                rep,
                bundle.nl_basis,
                bundle.enable_bow_contact,
                bundle.bow_contact_radius_m,
                ns,
            )?);
            let p_idx = prototypes.len();
            prototypes.push(proto);
            for &bid in &ids {
                beam_to_bundle[bid] = Some(BeamAssign {
                    proto_id: p_idx,
                    enable_bow: bundle.enable_bow_contact,
                    bow_r: bundle.bow_contact_radius_m,
                });
            }
        }

        // Fallback for any beam omitted from explicit bundle hints
        for (bid, slot) in beam_to_bundle.iter_mut().enumerate() {
            if slot.is_none() {
                let rad = graph.beams[bid].interior_node_contact_radius.unwrap_or(0.002);
                let proto = Arc::new(BeamRomPrototype::fit_from_beam(
                    &graph,
                    bid,
                    spec.default_basis,
                    graph.beams[bid].interior_node_contact_radius.is_some(),
                    rad,
                    fit_samples,
                )?);
                let p_idx = prototypes.len();
                prototypes.push(proto);
                *slot = Some(BeamAssign {
                    proto_id: p_idx,
                    enable_bow: graph.beams[bid].interior_node_contact_radius.is_some(),
                    bow_r: rad,
                });
            }
        }

        let mut edges = Vec::with_capacity(n_beams);
        let nb = graph.bodies.len();
        let mut extra_mass = vec![0.0_f64; nb];

        for (bid, beam) in graph.beams.iter().enumerate() {
            let assign = beam_to_bundle[bid].unwrap();
            let proto_id = assign.proto_id;
            let enable_bow = assign.enable_bow;
            let bow_r = assign.bow_r;
            let p0_rest = graph.bodies[beam.body_a].rest_pose;
            let t_p0 = beam.clamp_a.pos;
            let p0_c = p0_rest.transform_point(t_p0);
            let (p1_rest_rot, t_p1, p1_c) = match (beam.body_b, beam.clamp_b) {
                (Some(bb), Some(cb)) => (
                    graph.bodies[bb].rest_pose.rot,
                    cb.pos,
                    graph.bodies[bb].rest_pose.transform_point(cb.pos),
                ),
                (Some(bb), None) => (
                    graph.bodies[bb].rest_pose.rot,
                    Vec3::ZERO,
                    graph.bodies[bb].rest_pose.pos,
                ),
                (None, _) => {
                    let tip = beam.centerline_rest_poses.last().map_or(p0_c, |s| s.pos);
                    (p0_rest.rot, Vec3::ZERO, tip)
                }
            };
            let mid_pos = sample_chain_at_frac(&beam.centerline_rest_poses, 0.5);
            let (_c_mid, r_sr, l_rest) = extract_beam_arch_frame(
                p0_c,
                p1_c,
                mid_pos,
                p0_rest.rot.mul(beam.clamp_a.rot).to_mat3(),
            );
            let q_mid = Quat::from_mat3(r_sr);
            let q_sr_a = p0_rest.rot.conj().mul(q_mid);
            let q_sr_b = p1_rest_rot.conj().mul(q_mid);

            let arc_len: f64 = beam.resolved_lengths().iter().sum();
            let area = beam.section.properties().area;
            let mass_kg = arc_len * area * beam.material.density;
            if let Some(bb) = beam.body_b {
                if !graph.bodies[beam.body_a].is_fixed {
                    extra_mass[beam.body_a] += 0.5 * mass_kg;
                }
                if !graph.bodies[bb].is_fixed {
                    extra_mass[bb] += 0.5 * mass_kg;
                }
            } else if !graph.bodies[beam.body_a].is_fixed {
                extra_mass[beam.body_a] += mass_kg;
            }

            edges.push(BeamRomEdge {
                beam_id: bid,
                proto_id,
                body_a: beam.body_a,
                body_b: beam.body_b,
                t_p0,
                t_p1,
                q_sr_a,
                q_sr_b,
                l_rest,
                mass_kg,
                bow_contact_radius: if enable_bow { Some(bow_r) } else { None },
            });
        }

        let mut body_masses = Vec::with_capacity(nb);
        let mut body_inertias = Vec::with_capacity(nb);
        let mut rest_poses = Vec::with_capacity(nb);
        for (bi, b) in graph.bodies.iter().enumerate() {
            let eff_m = b.mass + extra_mass[bi];
            let scale = if b.mass > 1e-9 { eff_m / b.mass } else { 1.0 };
            body_masses.push(eff_m);
            body_inertias.push(b.inertia * scale);
            rest_poses.push(b.rest_pose);
        }

        let rayleigh_alpha = graph.solver_hints.rayleigh_alpha;
        let rayleigh_beta = graph.solver_hints.rayleigh_beta;
        let actuation = ActuationState::from_specs(&graph.tendons, &graph.joints, &rest_poses);
        let n_sites = graph.contact_sites.len();
        let mut tendon_actuator_ids: Vec<usize> =
            graph.tendons.iter().map(|t| t.actuator_id).collect();
        tendon_actuator_ids.sort_unstable();
        tendon_actuator_ids.dedup();
        let mut joint_actuator_ids: Vec<usize> =
            graph.joints.iter().filter_map(|j| j.actuator_id).collect();
        joint_actuator_ids.sort_unstable();
        joint_actuator_ids.dedup();
        let joint_actuator_joint_indices: Vec<usize> = joint_actuator_ids
            .iter()
            .filter_map(|&aid| graph.joints.iter().position(|j| j.actuator_id == Some(aid)))
            .collect();

        let body_collision_pairs = collect_body_collision_pairs(&graph);
        let n_bcol = body_collision_pairs.len();
        let base_site_modes: Vec<ContactMode> = graph.contact_sites.iter().map(|s| s.mode).collect();
        let base_tendon_stiffness: Vec<f64> = graph.tendons.iter().map(|t| t.stiffness).collect();
        let base_tendon_slack: Vec<f64> = graph.tendons.iter().map(|t| t.slack).collect();
        let base_joint_kp: Vec<f64> = graph.joints.iter().map(|j| j.kp).collect();
        let base_joint_kd: Vec<f64> = graph.joints.iter().map(|j| j.kd).collect();
        #[cfg(feature = "faer-sparse")]
        let faer_pattern = if analysis.route == fg_ir::SchurRoute::SparseGeneral
            && analysis.num_free_bodies > 0
        {
            FaerSparsePattern::from_graph(&graph, &analysis).ok()
        } else {
            None
        };

        Ok(Self {
            graph,
            analysis,
            prototypes,
            edges,
            materials: sdf.materials.clone(),
            sdf: Arc::new(sdf),
            config,
            rayleigh_alpha,
            rayleigh_beta,
            strip_stiffness_scale: 1.0,
            mass_scale: 1.0,
            body_masses,
            body_inertias,
            poses: rest_poses.clone(),
            rest_poses,
            vels: vec![Vec6::ZERO; nb],
            actuation,
            contact_states: vec![ArpcSiteState::default(); n_sites],
            contact_normal_forces: vec![0.0; n_sites],
            contact_slips: vec![[0.0; 2]; n_sites],
            last_edge_min_z: vec![1.0; n_beams],
            last_edge_wall_force: vec![0.0; n_beams],
            last_edge_ground_force: vec![0.0; n_beams],
            step_count: 0,
            sim_time: 0.0,
            failed: false,
            tendon_actuator_ids,
            joint_actuator_ids,
            joint_actuator_joint_indices,
            cached_rigid_factor: None,
            cached_edge_k_loc: vec![Mat6::ZERO; n_beams],
            cached_body_kc: vec![Mat6::ZERO; nb],
            cached_edge_contact_s: vec![(Mat6::ZERO, Mat6::ZERO, Mat6::ZERO); n_beams],
            cached_joint_blocks: Vec::new(),
            cache_valid: false,
            last_cached_dt: 0.0,
            steps_since_rebuild: 0,
            last_site_regimes: vec![u8::MAX; n_sites],
            last_shell_active: vec![false; nb],
            last_bow_masks: vec![0; n_beams],
            body_collision_pairs,
            base_site_modes,
            base_tendon_stiffness,
            base_tendon_slack,
            base_joint_kp,
            base_joint_kd,
            last_body_col_mask: vec![false; n_bcol],
            #[cfg(feature = "faer-sparse")]
            faer_pattern,
        })
    }

    pub fn from_json_with_config(
        graph_json: &str,
        sdf: WorldSdf,
        config: RomSerpWormConfig,
        fit_samples: usize,
    ) -> Result<Self, SolverError> {
        let (graph, hints) =
            RigidFlexGraph::from_json_with_rom_hints(graph_json).map_err(|e| SolverError::Ir(e.to_string()))?;
        Self::from_graph(graph, hints.as_ref(), sdf, config, fit_samples)
    }

    #[inline]
    pub fn num_bodies(&self) -> usize {
        self.graph.bodies.len()
    }

    #[inline]
    pub fn num_total_actuators(&self) -> usize {
        self.tendon_actuator_ids.len() + self.joint_actuator_ids.len()
    }

    pub fn set_all_targets(&mut self, targets: &[f64]) {
        let nt = self.tendon_actuator_ids.len();
        let nj = self.joint_actuator_ids.len();
        let split = nt.min(targets.len());
        for (&aid, &src) in self.tendon_actuator_ids.iter().zip(targets[..split].iter()) {
            self.actuation.tendon_servo_target[aid] = src;
        }
        if targets.len() > nt {
            let rem = &targets[nt..];
            let j_cnt = nj.min(rem.len());
            for (&aid, &src) in self.joint_actuator_ids.iter().zip(rem[..j_cnt].iter()) {
                self.actuation.joint_targets[aid] = src;
            }
        }
    }

    pub fn set_state(&mut self, poses: &[Se3], vels: &[Vec6]) -> Result<(), SolverError> {
        let nb = self.graph.bodies.len();
        if poses.len() != nb || vels.len() != nb {
            return Err(SolverError::Ir(format!(
                "GenericRomWorld::set_state expected {nb} entries"
            )));
        }
        self.poses.clone_from_slice(poses);
        self.vels.clone_from_slice(vels);
        self.failed = false;
        self.cache_valid = false;
        self.last_cached_dt = 0.0;
        self.steps_since_rebuild = 0;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.poses.clone_from(&self.rest_poses);
        self.vels.fill(Vec6::ZERO);
        self.actuation =
            ActuationState::from_specs(&self.graph.tendons, &self.graph.joints, &self.rest_poses);
        for cs in &mut self.contact_states {
            *cs = ArpcSiteState::default();
        }
        self.contact_normal_forces.fill(0.0);
        self.contact_slips.fill([0.0; 2]);
        self.last_edge_min_z.fill(1.0);
        self.last_edge_wall_force.fill(0.0);
        self.last_edge_ground_force.fill(0.0);
        self.step_count = 0;
        self.sim_time = 0.0;
        self.failed = false;
        self.cached_rigid_factor = None;
        self.cache_valid = false;
        self.last_cached_dt = 0.0;
        self.steps_since_rebuild = 0;
        self.last_site_regimes.fill(u8::MAX);
        self.last_shell_active.fill(false);
        self.last_bow_masks.fill(0);
        self.last_body_col_mask.fill(false);
    }

    /// Apply domain-randomization multipliers on mass, friction, rolling resistance, and clutch drag.
    pub fn apply_domain_rand(
        &mut self,
        mass_scale: Option<f64>,
        mu_scale: Option<f64>,
        rolling_scale: Option<f64>,
        clutch_drag_nm: Option<f64>,
    ) {
        self.apply_domain_rand_v2(
            mass_scale,
            mu_scale,
            rolling_scale,
            clutch_drag_nm,
            None,
            None,
            None,
            None,
            None,
        );
    }

    /// Apply full 9-parameter domain randomization from immutable baseline snapshots.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_domain_rand_v2(
        &mut self,
        mass_scale: Option<f64>,
        mu_scale: Option<f64>,
        rolling_scale: Option<f64>,
        clutch_drag_nm: Option<f64>,
        beam_stiffness_scale: Option<f64>,
        tendon_stiffness_scale: Option<f64>,
        tendon_slack_delta: Option<f64>,
        joint_kp_scale: Option<f64>,
        joint_kd_scale: Option<f64>,
    ) {
        if let Some(ms) = mass_scale {
            self.mass_scale = ms.max(1e-6);
        }
        apply_site_domain_rand(
            &mut self.graph.contact_sites,
            &self.base_site_modes,
            mu_scale,
            rolling_scale,
            clutch_drag_nm,
        );
        if let Some(bs) = beam_stiffness_scale {
            self.strip_stiffness_scale = bs.max(1e-6);
        }
        if let Some(ts) = tendon_stiffness_scale {
            let s = ts.max(0.0);
            for (ti, ten) in self.graph.tendons.iter_mut().enumerate() {
                ten.stiffness = (self.base_tendon_stiffness[ti] * s).max(0.0);
            }
        }
        if let Some(sd) = tendon_slack_delta {
            if sd.is_finite() {
                for (ti, ten) in self.graph.tendons.iter_mut().enumerate() {
                    ten.slack = self.base_tendon_slack[ti] + sd;
                }
            }
        }
        if let Some(kp_s) = joint_kp_scale {
            let s = kp_s.max(0.0);
            for (ji, jnt) in self.graph.joints.iter_mut().enumerate() {
                jnt.kp = (self.base_joint_kp[ji] * s).max(0.0);
            }
        }
        if let Some(kd_s) = joint_kd_scale {
            let s = kd_s.max(0.0);
            for (ji, jnt) in self.graph.joints.iter_mut().enumerate() {
                jnt.kd = (self.base_joint_kd[ji] * s).max(0.0);
            }
        }
        self.invalidate_cache();
    }

    #[inline]
    pub(crate) fn invalidate_cache(&mut self) {
        self.cache_valid = false;
        self.last_cached_dt = 0.0;
        self.steps_since_rebuild = 0;
        self.last_site_regimes.fill(u8::MAX);
    }

    pub fn step_n(&mut self, steps: usize, dt: f64) -> Result<RomStepDiag, SolverError> {
        let mut last = RomStepDiag {
            step_index: self.step_count,
            sim_time: self.sim_time,
            failed: self.failed,
            ..Default::default()
        };
        for _ in 0..steps {
            last = self.step(dt)?;
            if last.failed {
                break;
            }
        }
        Ok(last)
    }

    /// Advance the generalized arbitrary-topology ROM simulation by `dt` (s).
    pub fn step(&mut self, dt: f64) -> Result<RomStepDiag, SolverError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(SolverError::InvalidDt(dt));
        }

        let nb = self.graph.bodies.len();
        let n_free = self.analysis.num_free_bodies;
        let h = dt;
        let interval = self.config.tangent_interval.max(1);
        let cache_usable = self.cache_valid
            && (h - self.last_cached_dt).abs() <= 1e-15
            && self.cached_rigid_factor.is_some();
        let mut do_rebuild = !cache_usable || self.steps_since_rebuild >= interval;

        // 1. Advance tendon servos & evaluate tendons + articulated joints (incl. implicit_coupling)
        advance_tendon_servos(&self.graph.tendons, &mut self.actuation, h);
        let ms = self.mass_scale.max(1e-6);
        let b_masses: Vec<(f64, bool)> = (0..nb)
            .map(|b| (self.body_masses[b] * ms, self.graph.bodies[b].is_fixed))
            .collect();
        let act_eval = evaluate_actuation_with_masses(
            nb,
            &self.graph.tendons,
            &self.graph.joints,
            &self.rest_poses,
            &self.poses,
            &self.vels,
            &mut self.actuation,
            if self.config.implicit_contact {
                h * h
            } else {
                0.0
            },
            if self.config.implicit_contact { h } else { 0.0 },
            false,
            true,
            true,
            Some(&b_masses),
            h,
        );
        let mut body_ext = act_eval.body_wrenches;
        if act_eval.implicit_blocks.len() != self.cached_joint_blocks.len() {
            do_rebuild = true;
        }

        // 2. Evaluate rigid & beam-interior contact sites
        let n_sites = self.graph.contact_sites.len();
        let mut next_contact_states = self.contact_states.clone();
        let mut next_contact_normals = vec![0.0; n_sites];
        let mut next_contact_slips = vec![[0.0; 2]; n_sites];
        let mut cur_site_regimes = vec![0u8; n_sites];
        let mut active_wheel_contacts = 0usize;

        let mut rigid_actions = Vec::with_capacity(n_sites);
        let mut beam_int_actions = Vec::new();

        for (si, site) in self.graph.contact_sites.iter().enumerate() {
            match site.attachment {
                ContactAttachment::RigidBody { body_id } if body_id < nb => {
                    let ev = eval_arpc_site_with_mass(
                        site,
                        self.poses[body_id],
                        self.vels[body_id],
                        self.sdf.as_ref(),
                        &self.materials,
                        &self.contact_states[si],
                        h,
                        self.config.implicit_contact,
                        self.body_masses[body_id] * ms,
                    );
                    next_contact_states[si] = ev.next_state;
                    next_contact_normals[si] = ev.normal_force;
                    next_contact_slips[si] = ev.slip_2d;
                    cur_site_regimes[si] = ev.regime_bits;
                    if ev.active {
                        active_wheel_contacts += 1;
                    }
                    rigid_actions.push((body_id, ev));
                }
                ContactAttachment::BeamInteriorNode {
                    beam_id,
                    node_local_idx,
                } if beam_id < self.edges.len() => {
                    let edge = &self.edges[beam_id];
                    let n_el = self.graph.beams[beam_id].n_elements.max(1);
                    let w1 = ((node_local_idx + 1) as f64 / (n_el as f64)).clamp(0.0, 1.0);
                    let w0 = 1.0 - w1;
                    let p0 = self.poses[edge.body_a];
                    let p1 = edge.body_b.map_or(p0, |bb| self.poses[bb]);
                    let v0 = self.vels[edge.body_a];
                    let v1 = edge.body_b.map_or(Vec6::ZERO, |bb| self.vels[bb]);
                    let a_pt = p0.transform_point(edge.t_p0);
                    let b_pt = p1.transform_point(edge.t_p1);
                    let pos = a_pt * w0 + b_pt * w1;
                    let r0p = pos - p0.pos;
                    let r1p = pos - p1.pos;
                    let v_pt =
                        w0 * (v0.lin() + v0.ang().cross(r0p)) + w1 * (v1.lin() + v1.ang().cross(r1p));
                    let ev = eval_sdf_surface_contact(
                        pos,
                        v_pt,
                        site.radius,
                        self.sdf.as_ref(),
                        &self.materials,
                        h,
                        self.config.implicit_contact,
                        1.0,
                    );
                    next_contact_normals[si] = ev.normal_force;
                    cur_site_regimes[si] = u8::from(ev.active);
                    if ev.active {
                        active_wheel_contacts += 1;
                    }
                    beam_int_actions.push((
                        edge.body_a,
                        edge.body_b,
                        w0,
                        ev,
                        r0p,
                        r1p,
                    ));
                }
                _ => {}
            }
        }
        if cur_site_regimes != self.last_site_regimes {
            do_rebuild = true;
        }

        // 2b. Shell contacts
        let mut cur_shell_active = vec![false; nb];
        let mut shell_evals = Vec::new();
        if self.config.plate_shell_contact {
            for b in 0..nb {
                let rad = self.graph.bodies[b].collision_radius;
                if rad > 0.0 {
                    let ev = eval_sdf_surface_contact(
                        self.poses[b].pos,
                        self.vels[b].lin(),
                        rad,
                        self.sdf.as_ref(),
                        &self.materials,
                        h,
                        self.config.implicit_contact,
                        1.0,
                    );
                    cur_shell_active[b] = ev.active;
                    shell_evals.push((b, ev));
                }
            }
        }
        if cur_shell_active != self.last_shell_active {
            do_rebuild = true;
        }

        // 2c. Edge kinematics & optional analytic 3-point bow contact
        struct EdgePre {
            u6: Vec6,
            u_c: Vec6,
            r_mid: Mat3,
            p_mid: Vec3,
            min_z: f64,
            bow_ev: [(f64, Vec3, Vec3, fg_contact::SdfSurfaceContactEval); 3],
        }
        let n_edges = self.edges.len();
        let mut edge_pre = Vec::with_capacity(n_edges);
        let mut cur_bow_masks = vec![0u8; n_edges];
        let empty_ev = fg_contact::SdfSurfaceContactEval {
            active: false,
            normal_force: 0.0,
            force_world: Vec3::ZERO,
            k_tan_3x3: Mat3::ZERO,
            mat_id: 0,
        };
        const W0_ARR: [f64; 3] = [0.75, 0.50, 0.25];

        for (ei, edge) in self.edges.iter().enumerate() {
            let p0 = self.poses[edge.body_a];
            let p1 = edge.body_b.map_or(p0, |bb| self.poses[bb]);
            let (u6, r_mid, p_mid) = edge.kinematics(p0, p1);
            let u_c = clamp_strip_u6(u6);
            let mut min_z = 1.0_f64;
            let mut mask_e = 0u8;
            let mut bow_ev = [
                (0.75, Vec3::ZERO, Vec3::ZERO, empty_ev),
                (0.50, Vec3::ZERO, Vec3::ZERO, empty_ev),
                (0.25, Vec3::ZERO, Vec3::ZERO, empty_ev),
            ];
            if self.config.strip_bow_contact {
                if let (Some(bb), Some(bow_rad)) = (edge.body_b, edge.bow_contact_radius) {
                    let proto = &self.prototypes[edge.proto_id];
                    let pts = proto.bow_world_points(u_c, r_mid, p_mid);
                    let v0 = self.vels[edge.body_a];
                    let v1 = self.vels[bb];
                    for bp in 0..3 {
                        let p_bp = pts[bp];
                        let q_bp = self.sdf.query(p_bp);
                        min_z = min_z.min(q_bp.phi);
                        if q_bp.phi < bow_rad {
                            let w0 = W0_ARR[bp];
                            let w1 = 1.0 - w0;
                            let r0p = p_bp - p0.pos;
                            let r1p = p_bp - p1.pos;
                            let v_bp = w0 * (v0.lin() + v0.ang().cross(r0p))
                                + w1 * (v1.lin() + v1.ang().cross(r1p));
                            let ev_bp = eval_calibrated_bow_point(
                                p_bp,
                                v_bp,
                                bow_rad,
                                bp,
                                self.sdf.as_ref(),
                                &self.materials,
                                h,
                                self.config.implicit_contact,
                            );
                            if ev_bp.active {
                                mask_e |= 1u8 << bp;
                            }
                            bow_ev[bp] = (w0, r0p, r1p, ev_bp);
                        }
                    }
                }
            }
            cur_bow_masks[ei] = mask_e;
            edge_pre.push(EdgePre {
                u6,
                u_c,
                r_mid,
                p_mid,
                min_z,
                bow_ev,
            });
        }
        if self.config.strip_bow_contact && cur_bow_masks != self.last_bow_masks {
            do_rebuild = true;
        }

        // 2d. Dynamic sphere-sphere body-body collision
        let mut cur_body_col_mask = vec![false; self.body_collision_pairs.len()];
        let mut body_col_evals = Vec::new();
        if self.config.enable_body_collision && !self.body_collision_pairs.is_empty() {
            let k_bc = self.config.body_collision_k.max(0.0);
            let c_bc = self.config.body_collision_c.max(0.0);
            let mu_bc = self.config.body_collision_mu.max(0.0);
            for (pi, &(bi, bj)) in self.body_collision_pairs.iter().enumerate() {
                let ev = eval_body_pair_contact(
                    self.poses[bi],
                    self.vels[bi],
                    self.graph.bodies[bi].collision_radius,
                    self.poses[bj],
                    self.vels[bj],
                    self.graph.bodies[bj].collision_radius,
                    k_bc,
                    c_bc,
                    mu_bc,
                );
                if ev.active {
                    cur_body_col_mask[pi] = true;
                    body_col_evals.push((bi, bj, ev));
                }
            }
            if cur_body_col_mask != self.last_body_col_mask {
                do_rebuild = true;
            }
        }

        // Accumulate body contact wrenches & stiffnesses
        let imp_c_final = self.config.implicit_contact && do_rebuild;
        let mut body_kc = vec![Mat6::ZERO; nb];
        let mut next_edge_contact_s = vec![(Mat6::ZERO, Mat6::ZERO, Mat6::ZERO); n_edges];
        for (bi, bj, ev) in &body_col_evals {
            let stab_scale = if self.config.implicit_contact {
                let inv_m_i = if self.graph.bodies[*bi].is_fixed {
                    0.0
                } else {
                    1.0 / (self.body_masses[*bi] * ms).max(1e-12)
                };
                let inv_m_j = if self.graph.bodies[*bj].is_fixed {
                    0.0
                } else {
                    1.0 / (self.body_masses[*bj] * ms).max(1e-12)
                };
                1.0 / (1.0
                    + (self.config.body_collision_k.max(0.0) * h * h
                        + self.config.body_collision_c.max(0.0) * h)
                        * (inv_m_i + inv_m_j))
            } else {
                1.0
            };
            if !self.graph.bodies[*bi].is_fixed {
                body_ext[*bi] += ev.w_i * stab_scale;
            }
            if !self.graph.bodies[*bj].is_fixed {
                body_ext[*bj] += ev.w_j * stab_scale;
            }
        }
        for (b, ev) in &shell_evals {
            if ev.active {
                body_ext[*b] += Vec6::from_parts(ev.force_world, Vec3::ZERO);
                if imp_c_final {
                    let mut k6 = Mat6::ZERO;
                    k6.set_block(0, 0, ev.k_tan_3x3);
                    body_kc[*b] += k6;
                }
            }
        }
        for (bid, ev) in &rigid_actions {
            if ev.active {
                if self.config.implicit_contact {
                    body_ext[*bid] += ev.wrench;
                    if imp_c_final {
                        body_kc[*bid] += ev.k_tan;
                    }
                } else {
                    body_ext[*bid] += ev.wrench - ev.wrench_comp;
                }
            }
        }
        for (ba, bb_opt, w0, ev, r0p, r1p) in &beam_int_actions {
            if ev.active {
                let w1 = 1.0 - *w0;
                let f = ev.force_world;
                body_ext[*ba] += Vec6::from_parts(*w0 * f, *w0 * r0p.cross(f));
                if let Some(bb) = bb_opt {
                    body_ext[*bb] += Vec6::from_parts(w1 * f, w1 * r1p.cross(f));
                }
                if imp_c_final && ev.k_tan_3x3.trace() > 0.0 {
                    let k6 = Mat6::from_blocks(ev.k_tan_3x3, Mat3::ZERO, Mat3::ZERO, Mat3::ZERO);
                    let j0 = Mat6::from_blocks(
                        Mat3::IDENTITY,
                        (-*r0p).skew(),
                        Mat3::ZERO,
                        Mat3::ZERO,
                    );
                    body_kc[*ba] += j0.transpose().mul_mat(k6.mul_mat(j0)) * (*w0 * *w0);
                    if let Some(bb) = bb_opt {
                        let j1 = Mat6::from_blocks(
                            Mat3::IDENTITY,
                            (-*r1p).skew(),
                            Mat3::ZERO,
                            Mat3::ZERO,
                        );
                        body_kc[*bb] += j1.transpose().mul_mat(k6.mul_mat(j1)) * (w1 * w1);
                    }
                }
            }
        }

        // 3. Assemble global RigidSchurMatrix (when rebuilding) or increment RHS (when reusing)
        let ss = self.strip_stiffness_scale.max(1e-6);
        let k_sc = h * (h + self.rayleigh_beta) * ss;
        let damp_sc = -(h + self.rayleigh_beta) * ss;
        let ray_diag = 1.0 + self.rayleigh_alpha * h;
        let ray_m = self.rayleigh_alpha * h;
        let g = self.graph.gravity;
        let mut active_bow_contacts = 0usize;

        let mut rhs_bodies = vec![Vec6::ZERO; nb];
        let mut rigid_mat = if do_rebuild {
            Some(RigidSchurMatrix::zeros(n_free))
        } else {
            None
        };
        let mut next_edge_min_z = vec![1.0_f64; n_edges];
        let mut next_edge_wall_f = vec![0.0_f64; n_edges];
        let mut next_edge_ground_f = vec![0.0_f64; n_edges];
        let mut next_edge_k_loc = if do_rebuild {
            self.cached_edge_k_loc.clone()
        } else {
            Vec::new()
        };

        // Rigid body inertia, gravity, gyro, Rayleigh alpha, and contact RHS
        for b in 0..nb {
            if self.graph.bodies[b].is_fixed {
                continue;
            }
            let mb = self.body_masses[b] * ms;
            let ib_w = if self.config.world_fixed_inertia {
                self.body_inertias[b] * ms
            } else {
                let r = self.poses[b].rot.to_mat3();
                r.mul_mat(self.body_inertias[b] * ms).mul_mat(r.transpose())
            };
            let v = self.vels[b];
            let gyro = if self.config.world_fixed_inertia {
                Vec3::ZERO
            } else {
                v.ang().cross(ib_w.mul_vec(v.ang()))
            };
            let mv_lin = mb * v.lin();
            let mv_ang = ib_w.mul_vec(v.ang());

            if let Some(ref mut rm) = rigid_mat {
                rhs_bodies[b] += Vec6::from_parts(
                    h * body_ext[b].lin() + mv_lin + mb * h * g,
                    h * (body_ext[b].ang() - gyro) + mv_ang,
                );
                if let Some(slot) = self.analysis.body_to_free_slot[b] {
                    let mut m6 = Mat6::from_blocks(
                        Mat3::diag([ray_diag * mb; 3]),
                        Mat3::ZERO,
                        Mat3::ZERO,
                        ib_w * ray_diag,
                    );
                    if imp_c_final {
                        m6 += body_kc[b];
                    }
                    rm.add_block(slot, slot, m6);
                }
            } else {
                rhs_bodies[b] += Vec6::from_parts(
                    h * body_ext[b].lin() + mb * h * g - ray_m * mv_lin,
                    h * (body_ext[b].ang() - gyro) - ray_m * mv_ang,
                );
                if self.config.implicit_contact {
                    rhs_bodies[b] -= self.cached_body_kc[b].mul_vec(v);
                }
            }
        }

        // Scatter implicit joint blocks
        if let Some(ref mut rm) = rigid_mat {
            for &(ba, bb, blk) in &act_eval.implicit_blocks {
                if let (Some(u), Some(v)) = (
                    self.analysis.body_to_free_slot[ba],
                    self.analysis.body_to_free_slot[bb],
                ) {
                    rm.add_block(u, v, blk);
                }
            }
        } else {
            for &(ba, bb, blk) in &self.cached_joint_blocks {
                rhs_bodies[ba] -= blk.mul_vec(self.vels[bb]);
            }
        }

        // Assemble flexible ROM edge elastic forces, bow contacts, and Schur blocks
        let mut rhs_free_extra = vec![Vec6::ZERO; n_free];
        for (ei, edge) in self.edges.iter().enumerate() {
            let Some(bb) = edge.body_b else {
                continue;
            };
            let ba = edge.body_a;
            let pose0 = self.poses[ba];
            let pose1 = self.poses[bb];
            let v0 = self.vels[ba];
            let v1 = self.vels[bb];
            let proto = &self.prototypes[edge.proto_id];
            let pre = &edge_pre[ei];

            let (g_nl, k_loc_std) = if self.config.include_nonlinear_hessian {
                if do_rebuild {
                    let (_, gn, hn) = eval_1strip_nl_energy_grad_hess(pre.u_c, &proto.coef_nl);
                    let k_u_tot = (proto.k0_u + hn).symmetrize();
                    let k_safe = apply_s_flip(k_u_tot).project_spd(1e-6);
                    next_edge_k_loc[ei] = k_safe;
                    (gn, k_safe)
                } else {
                    (
                        eval_1strip_nl_grad(pre.u_c, &proto.coef_nl),
                        self.cached_edge_k_loc[ei],
                    )
                }
            } else {
                if do_rebuild {
                    next_edge_k_loc[ei] = proto.k0_std;
                }
                (eval_1strip_nl_grad(pre.u_c, &proto.coef_nl), proto.k0_std)
            };

            let y_loc = (proto.k0_u.mul_vec(pre.u6) + g_nl) * ss;
            let f_loc = Vec3::new(y_loc.0[0], -y_loc.0[1], -y_loc.0[2]);
            let m_loc = Vec3::new(-y_loc.0[3], -y_loc.0[4], -y_loc.0[5]);
            let fw = pre.r_mid.mul_vec(f_loc);
            let mw = pre.r_mid.mul_vec(m_loc);
            let r0 = pre.p_mid - pose0.pos;
            let r1 = pre.p_mid - pose1.pos;
            rhs_bodies[ba] -= Vec6::from_parts(h * fw, h * (mw + r0.cross(fw)));
            rhs_bodies[bb] += Vec6::from_parts(h * fw, h * (mw + r1.cross(fw)));

            let mut bow_s00 = Mat6::ZERO;
            let mut bow_s10 = Mat6::ZERO;
            let mut bow_s11 = Mat6::ZERO;
            if self.config.strip_bow_contact && edge.bow_contact_radius.is_some() {
                next_edge_min_z[ei] = pre.min_z;
                for &(w0, r0p, r1p, ref ev_bp) in &pre.bow_ev {
                    if ev_bp.active {
                        active_bow_contacts += 1;
                        if is_wall_bow_material(ev_bp.mat_id) {
                            next_edge_wall_f[ei] += ev_bp.normal_force;
                        } else {
                            next_edge_ground_f[ei] += ev_bp.normal_force;
                        }
                        let w1 = 1.0 - w0;
                        let f_bp = ev_bp.force_world;
                        rhs_bodies[ba] += Vec6::from_parts(w0 * h * f_bp, w0 * h * r0p.cross(f_bp));
                        rhs_bodies[bb] += Vec6::from_parts(w1 * h * f_bp, w1 * h * r1p.cross(f_bp));
                        if imp_c_final && ev_bp.k_tan_3x3.trace() > 0.0 {
                            let k6 = Mat6::from_blocks(
                                ev_bp.k_tan_3x3,
                                Mat3::ZERO,
                                Mat3::ZERO,
                                Mat3::ZERO,
                            );
                            let jb0 = Mat6::from_blocks(
                                Mat3::IDENTITY,
                                (-r0p).skew(),
                                Mat3::ZERO,
                                Mat3::ZERO,
                            );
                            let jb1 = Mat6::from_blocks(
                                Mat3::IDENTITY,
                                (-r1p).skew(),
                                Mat3::ZERO,
                                Mat3::ZERO,
                            );
                            bow_s00 += jb0.transpose().mul_mat(k6.mul_mat(jb0)) * (w0 * w0);
                            bow_s10 += jb1.transpose().mul_mat(k6.mul_mat(jb0)) * (w0 * w1);
                            bow_s11 += jb1.transpose().mul_mat(k6.mul_mat(jb1)) * (w1 * w1);
                        }
                    }
                }
            }

            if let Some(ref mut rm) = rigid_mat {
                let r6 = Mat6::from_blocks(pre.r_mid, Mat3::ZERO, Mat3::ZERO, pre.r_mid);
                let kw = r6.mul_mat(k_loc_std * k_sc).mul_mat(r6.transpose());
                let g0 = Mat6::from_blocks(
                    Mat3::IDENTITY,
                    (-r0).skew(),
                    Mat3::ZERO,
                    Mat3::IDENTITY,
                );
                let g1 = Mat6::from_blocks(
                    Mat3::IDENTITY,
                    (-r1).skew(),
                    Mat3::ZERO,
                    Mat3::IDENTITY,
                );
                let kw_g0 = kw.mul_mat(g0);
                let kw_g1 = kw.mul_mat(g1);
                let s00 = g0.transpose().mul_mat(kw_g0) + bow_s00;
                let s10 = g1.transpose().mul_mat(kw_g0) * (-1.0) + bow_s10;
                let s11 = g1.transpose().mul_mat(kw_g1) + bow_s11;
                next_edge_contact_s[ei] = (bow_s00, bow_s10, bow_s11);

                let contrib = crate::schur::BeamSchurContribution {
                    beam_id: edge.beam_id,
                    body_a: ba,
                    body_b: Some(bb),
                    s_aa: s00,
                    s_ab: s10.transpose(),
                    s_ba: s10,
                    s_bb: s11,
                    r_a: Vec6::ZERO,
                    r_b: Vec6::ZERO,
                };
                rm.scatter_beam(&mut rhs_free_extra, &contrib, &self.analysis.body_to_free_slot);
            } else {
                let dv_lin = (v1.lin() + v1.ang().cross(r1)) - (v0.lin() + v0.ang().cross(r0));
                let dv_ang = v1.ang() - v0.ang();
                let r_t = pre.r_mid.transpose();
                let dv_loc = Vec6::from_parts(r_t.mul_vec(dv_lin), r_t.mul_vec(dv_ang));
                let fd_loc = k_loc_std.mul_vec(dv_loc) * damp_sc;
                let fdw = pre.r_mid.mul_vec(fd_loc.lin());
                let mdw = pre.r_mid.mul_vec(fd_loc.ang());
                rhs_bodies[ba] -= Vec6::from_parts(h * fdw, h * (mdw + r0.cross(fdw)));
                rhs_bodies[bb] += Vec6::from_parts(h * fdw, h * (mdw + r1.cross(fdw)));
                if self.config.implicit_contact {
                    let (b00, b10, b11) = self.cached_edge_contact_s[ei];
                    rhs_bodies[ba] -= b00.mul_vec(v0) + b10.transpose().mul_vec(v1);
                    rhs_bodies[bb] -= b10.mul_vec(v0) + b11.mul_vec(v1);
                }
            }
        }

        let mut rhs_free = vec![Vec6::ZERO; n_free];
        for (slot, &b) in self.analysis.free_body_ids.iter().enumerate() {
            rhs_free[slot] = rhs_bodies[b] + rhs_free_extra[slot];
        }
        if rhs_free.iter().any(|r| !r.dot(*r).is_finite()) {
            self.failed = true;
            self.cache_valid = false;
            return Ok(RomStepDiag {
                step_index: self.step_count,
                sim_time: self.sim_time,
                rebuilt_tangent: do_rebuild,
                active_wheel_contacts,
                active_bow_contacts,
                max_quat_norm_err: 0.0,
                failed: true,
            });
        }

        let (used_factor, sol_free) = if let Some(rm) = rigid_mat {
            #[cfg(feature = "faer-sparse")]
            let fac_res = RigidSchurFactor::factorize_with_backend(
                &rm,
                &self.analysis,
                SparseBackend::Auto,
                self.faer_pattern.as_ref(),
            );
            #[cfg(not(feature = "faer-sparse"))]
            let fac_res = RigidSchurFactor::factorize(&rm, &self.analysis);
            match fac_res {
                Ok(fac) => match fac.solve(&rhs_free) {
                    Ok(sol) => (Some(fac), sol),
                    Err(_) => {
                        self.failed = true;
                        self.cache_valid = false;
                        return Ok(RomStepDiag {
                            step_index: self.step_count,
                            sim_time: self.sim_time,
                            rebuilt_tangent: do_rebuild,
                            active_wheel_contacts,
                            active_bow_contacts,
                            max_quat_norm_err: 0.0,
                            failed: true,
                        });
                    }
                },
                Err(_) => {
                    self.failed = true;
                    self.cache_valid = false;
                    return Ok(RomStepDiag {
                        step_index: self.step_count,
                        sim_time: self.sim_time,
                        rebuilt_tangent: do_rebuild,
                        active_wheel_contacts,
                        active_bow_contacts,
                        max_quat_norm_err: 0.0,
                        failed: true,
                    });
                }
            }
        } else {
            let Some(fac) = self.cached_rigid_factor.as_ref() else {
                self.failed = true;
                self.cache_valid = false;
                return Ok(RomStepDiag {
                    step_index: self.step_count,
                    sim_time: self.sim_time,
                    rebuilt_tangent: false,
                    active_wheel_contacts,
                    active_bow_contacts,
                    max_quat_norm_err: 0.0,
                    failed: true,
                });
            };
            match fac.solve(&rhs_free) {
                Ok(sol) => (None, sol),
                Err(_) => {
                    self.failed = true;
                    self.cache_valid = false;
                    return Ok(RomStepDiag {
                        step_index: self.step_count,
                        sim_time: self.sim_time,
                        rebuilt_tangent: false,
                        active_wheel_contacts,
                        active_bow_contacts,
                        max_quat_norm_err: 0.0,
                        failed: true,
                    });
                }
            }
        };

        let mut next_vels = self.vels.clone();
        let mut next_poses = self.poses.clone();
        for (slot, &b) in self.analysis.free_body_ids.iter().enumerate() {
            if do_rebuild {
                next_vels[b] = sol_free[slot];
            } else {
                next_vels[b] += sol_free[slot];
            }
            next_poses[b] = self.poses[b].integrate_decoupled(next_vels[b], h);
        }

        let mut max_q_err = 0.0_f64;
        let mut all_finite = true;
        for b in 0..nb {
            let qn = next_poses[b].rot.norm();
            max_q_err = max_q_err.max((qn - 1.0).abs());
            if !next_poses[b].pos.norm_sq().is_finite()
                || !next_vels[b].dot(next_vels[b]).is_finite()
            {
                all_finite = false;
            }
        }
        if !all_finite {
            self.failed = true;
            self.cache_valid = false;
            return Ok(RomStepDiag {
                step_index: self.step_count,
                sim_time: self.sim_time,
                rebuilt_tangent: do_rebuild,
                active_wheel_contacts,
                active_bow_contacts,
                max_quat_norm_err: max_q_err,
                failed: true,
            });
        }

        // Atomic commit
        self.poses = next_poses;
        self.vels = next_vels;
        self.contact_states = next_contact_states;
        self.contact_normal_forces = next_contact_normals;
        self.contact_slips = next_contact_slips;
        self.last_edge_min_z = next_edge_min_z;
        self.last_edge_wall_force = next_edge_wall_f;
        self.last_edge_ground_force = next_edge_ground_f;
        self.failed = false;

        if do_rebuild {
            self.cached_rigid_factor = used_factor;
            self.cached_edge_k_loc = next_edge_k_loc;
            self.cached_body_kc = body_kc;
            self.cached_edge_contact_s = next_edge_contact_s;
            self.cached_joint_blocks = act_eval.implicit_blocks;
            self.last_site_regimes = cur_site_regimes;
            self.last_shell_active = cur_shell_active;
            self.last_bow_masks = cur_bow_masks;
            self.last_body_col_mask = cur_body_col_mask;
            self.cache_valid = true;
            self.last_cached_dt = h;
            self.steps_since_rebuild = 1;
        } else {
            self.steps_since_rebuild += 1;
        }
        self.step_count += 1;
        self.sim_time += h;

        Ok(RomStepDiag {
            step_index: self.step_count,
            sim_time: self.sim_time,
            rebuilt_tangent: do_rebuild,
            active_wheel_contacts,
            active_bow_contacts,
            max_quat_norm_err: max_q_err,
            failed: false,
        })
    }
}
