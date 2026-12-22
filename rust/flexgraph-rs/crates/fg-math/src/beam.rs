//! Cubic-Hermite corotational 3D beam kinematics, exact analytic strain Jacobian
//! (including midpoint spline-frame derivatives), and heterogeneous 12x12 local
//! stiffness/mass matrices with optional Kirchhoff-Love/Vlasov thin-shell and
//! Timoshenko shear-deformation corrections.
//!
//! Designed for `< 1e-12` FP64 parity with `serpworm.physics.gpu_core` (BeamAdapter lineage).

use crate::lie::{so3_dexp_inv, Quat};
use crate::spatial::plucker_motion_transform;
use crate::vec::{Mat12, Mat3, Vec12, Vec3, Vec6};
use serde::{Deserialize, Serialize};

/// Midpoint corotational frame of a 2-node cubic-Hermite beam element.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorotationalFrame {
    pub center: Vec3,
    pub rot: Quat,
    pub compressed: bool,
}

/// Beam cross-section geometry.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BeamSection {
    /// Thin rectangular ribbon/strip of width `width` (local y) and thickness `thickness` (local z).
    Rectangular { width: f64, thickness: f64 },
    /// Solid circular rod of radius `radius`.
    Circular { radius: f64 },
    /// Hollow circular tube (e.g. surgical catheter).
    HollowCircular {
        outer_radius: f64,
        inner_radius: f64,
    },
    /// Arbitrary cross-section specified directly by geometric moments.
    General {
        area: f64,
        iy: f64,
        iz: f64,
        j_torsion: f64,
        shear_ky: f64,
        shear_kz: f64,
    },
}

/// Resolved section properties `(area, iy, iz, j_torsion, shear_ky, shear_kz, width_for_vlasov)`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SectionProperties {
    pub area: f64,
    pub iy: f64,
    pub iz: f64,
    pub j_torsion: f64,
    pub shear_ky: f64,
    pub shear_kz: f64,
    pub thin_width: Option<f64>,
}

impl BeamSection {
    pub fn properties(&self) -> SectionProperties {
        match *self {
            BeamSection::Rectangular { width, thickness } => {
                let area = width * thickness;
                let iy = width * thickness.powi(3) / 12.0;
                let iz = thickness * width.powi(3) / 12.0;
                // Exact Saint-Venant torsion constant for rectangle (exact match to gpu_core.py when w >= t)
                let (b_long, b_short) = if width >= thickness {
                    (width, thickness)
                } else {
                    (thickness, width)
                };
                let ratio = b_short / b_long.max(1e-15);
                let j_torsion = b_long
                    * b_short.powi(3)
                    * (1.0 / 3.0 - 0.21 * ratio * (1.0 - ratio.powi(4) / 12.0));
                SectionProperties {
                    area,
                    iy,
                    iz,
                    j_torsion,
                    shear_ky: 5.0 / 6.0,
                    shear_kz: 5.0 / 6.0,
                    thin_width: Some(width),
                }
            }
            BeamSection::Circular { radius } => {
                let pi = std::f64::consts::PI;
                let r2 = radius * radius;
                let r4 = r2 * r2;
                let i = 0.25 * pi * r4;
                SectionProperties {
                    area: pi * r2,
                    iy: i,
                    iz: i,
                    j_torsion: 0.5 * pi * r4,
                    shear_ky: 0.9,
                    shear_kz: 0.9,
                    thin_width: None,
                }
            }
            BeamSection::HollowCircular {
                outer_radius,
                inner_radius,
            } => {
                let pi = std::f64::consts::PI;
                let ro2 = outer_radius * outer_radius;
                let ri2 = inner_radius * inner_radius;
                let diff4 = ro2 * ro2 - ri2 * ri2;
                let i = 0.25 * pi * diff4;
                SectionProperties {
                    area: pi * (ro2 - ri2),
                    iy: i,
                    iz: i,
                    j_torsion: 0.5 * pi * diff4,
                    shear_ky: 0.5,
                    shear_kz: 0.5,
                    thin_width: None,
                }
            }
            BeamSection::General {
                area,
                iy,
                iz,
                j_torsion,
                shear_ky,
                shear_kz,
            } => SectionProperties {
                area,
                iy,
                iz,
                j_torsion,
                shear_ky,
                shear_kz,
                thin_width: None,
            },
        }
    }
}

/// Linear isotropic elastic material + Rayleigh damping parameters.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeamMaterial {
    pub youngs_modulus: f64,
    pub poisson_ratio: f64,
    pub density: f64,
    #[serde(default = "default_rayleigh_alpha")]
    pub rayleigh_alpha: f64,
    #[serde(default = "default_rayleigh_beta")]
    pub rayleigh_beta: f64,
}

fn default_rayleigh_alpha() -> f64 {
    0.05
}

fn default_rayleigh_beta() -> f64 {
    0.002
}

impl BeamMaterial {
    /// Spring steel (65Mn / 301) matching `assets/inputs/parameters.json`.
    pub const SPRING_STEEL: Self = Self {
        youngs_modulus: 200e9,
        poisson_ratio: 0.3,
        density: 7850.0,
        rayleigh_alpha: 0.05,
        rayleigh_beta: 0.002,
    };

    /// Superelastic Nitinol (NiTi) for continuum endoscopes/catheters.
    pub const NITINOL: Self = Self {
        youngs_modulus: 60e9,
        poisson_ratio: 0.33,
        density: 6450.0,
        rayleigh_alpha: 0.1,
        rayleigh_beta: 0.003,
    };

    #[inline]
    pub fn shear_modulus(&self) -> f64 {
        self.youngs_modulus / (2.0 * (1.0 + self.poisson_ratio))
    }
}

/// Compute the cubic-Hermite midpoint corotational frame for a 2-node beam element.
/// Exact FP64 port of `midpoint(p, q, L)` in `serpworm.physics.gpu_core`.
pub fn cubic_hermite_midpoint(
    p0: Vec3,
    q0: Quat,
    p3: Vec3,
    q1: Quat,
    length: f64,
) -> CorotationalFrame {
    let t0 = q0.rotate(Vec3::EX);
    let t1 = q1.rotate(Vec3::EX);
    let p1 = p0 + (length / 3.0) * t0;
    let p2 = p3 - (length / 3.0) * t1;
    let center = (p0 + 3.0 * p1 + 3.0 * p2 + p3) * 0.125;
    let tangent_raw = -0.75 * p0 - 0.75 * p1 + 0.75 * p2 + 0.75 * p3;
    let t = tangent_raw.normalized();
    let r0 = q0.align_x_to(t);
    let mut r1 = q1.align_x_to(t);
    if r0.dot(r1) < 0.0 {
        r1 = Quat([-r1.0[0], -r1.0[1], -r1.0[2], -r1.0[3]]);
    }
    let avg = Quat([
        r0.0[0] + r1.0[0],
        r0.0[1] + r1.0[1],
        r0.0[2] + r1.0[2],
        r0.0[3] + r1.0[3],
    ])
    .normalized();
    let r = avg.align_x_to(t);
    let compressed = (p1 - p0).dot(p2 - p1) < 0.0 && (p3 - p0).norm() < 0.4 * length;
    if compressed {
        CorotationalFrame {
            center: 0.5 * (p0 + p3),
            rot: q0,
            compressed: true,
        }
    } else {
        CorotationalFrame {
            center,
            rot: r,
            compressed: false,
        }
    }
}

/// Compute local 12D corotational displacement vector `u = [u0_pos, u0_rot, u1_pos, u1_rot]`
/// and midpoint frame. Set `stable_log = true` for exact identity derivative (analytic Jacobian),
/// or `false` for exact `gpu_core.logq` legacy parity.
pub fn beam_local_strain(
    p0: Vec3,
    q0: Quat,
    p3: Vec3,
    q1: Quat,
    length: f64,
    stable_log: bool,
) -> (Vec12, CorotationalFrame) {
    let frame = cubic_hermite_midpoint(p0, q0, p3, q1, length);
    let inv = frame.rot.conj();
    let dp0 = inv.rotate(p0 - frame.center);
    let dp1 = inv.rotate(p3 - frame.center);
    let dq0 = inv.mul(q0);
    let dq1 = inv.mul(q1);
    let phi0 = if stable_log {
        dq0.log()
    } else {
        dq0.log_legacy()
    };
    let phi1 = if stable_log {
        dq1.log()
    } else {
        dq1.log_legacy()
    };
    let u = Vec12::from_halves(Vec6::from_parts(dp0, phi0), Vec6::from_parts(dp1, phi1));
    (u, frame)
}

/// Construct the 12x12 block-diagonal Plücker transform `T` mapping world endpoint twists
/// (about node origins with clamp offsets `offset0`, `offset1`) into the corotational frame.
/// Exact match to `T` in `serpworm.physics.gpu_core.frames()`.
pub fn beam_frame_transform(frame_rot: Quat, offset0: Vec3, offset1: Vec3) -> Mat12 {
    let rt = frame_rot.to_mat3().transpose();
    let t0 = plucker_motion_transform(rt, offset0);
    let t1 = plucker_motion_transform(rt, offset1);
    Mat12::from_blocks6(t0, crate::vec::Mat6::ZERO, crate::vec::Mat6::ZERO, t1)
}

// --- Internal small fixed-size matrix helpers for exact analytic beam_strain_jacobian ---

type Mat3x12 = [[f64; 12]; 3];
type Mat4x12 = [[f64; 12]; 4];

fn mul_3x3_3x12(a: Mat3, b: &Mat3x12) -> Mat3x12 {
    let mut out = [[0.0; 12]; 3];
    for i in 0..3 {
        for j in 0..12 {
            out[i][j] = a.0[i][0] * b[0][j] + a.0[i][1] * b[1][j] + a.0[i][2] * b[2][j];
        }
    }
    out
}

fn mul_4x3_3x12(a: [[f64; 3]; 4], b: &Mat3x12) -> Mat4x12 {
    let mut out = [[0.0; 12]; 4];
    for i in 0..4 {
        for j in 0..12 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

fn mul_3x4_4x12(a: [[f64; 4]; 3], b: &Mat4x12) -> Mat3x12 {
    let mut out = [[0.0; 12]; 3];
    for i in 0..3 {
        for j in 0..12 {
            out[i][j] =
                a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + a[i][3] * b[3][j];
        }
    }
    out
}

fn mul_4x4_4x12(a: [[f64; 4]; 4], b: &Mat4x12) -> Mat4x12 {
    let mut out = [[0.0; 12]; 4];
    for i in 0..4 {
        for j in 0..12 {
            out[i][j] =
                a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + a[i][3] * b[3][j];
        }
    }
    out
}

fn qmatrix(q: Quat, left: bool) -> [[f64; 4]; 4] {
    let v = q.vec();
    let w = q.w();
    let sign = if left { 1.0 } else { -1.0 };
    let block = Mat3::diag([w, w, w]) + sign * v.skew();
    [
        [block.0[0][0], block.0[0][1], block.0[0][2], v.0[0]],
        [block.0[1][0], block.0[1][1], block.0[1][2], v.0[1]],
        [block.0[2][0], block.0[2][1], block.0[2][2], v.0[2]],
        [-v.0[0], -v.0[1], -v.0[2], w],
    ]
}

fn omega_map(q: Quat) -> [[f64; 4]; 3] {
    let v = q.vec();
    let w = q.w();
    let blk = Mat3::diag([w, w, w]) + v.skew();
    [
        [2.0 * blk.0[0][0], 2.0 * blk.0[0][1], 2.0 * blk.0[0][2], -2.0 * v.0[0]],
        [2.0 * blk.0[1][0], 2.0 * blk.0[1][1], 2.0 * blk.0[1][2], -2.0 * v.0[1]],
        [2.0 * blk.0[2][0], 2.0 * blk.0[2][1], 2.0 * blk.0[2][2], -2.0 * v.0[2]],
    ]
}

fn dq_from_omega_map(q: Quat) -> [[f64; 3]; 4] {
    let v = q.vec();
    let w = q.w();
    let blk = Mat3::diag([w, w, w]) - v.skew();
    [
        [0.5 * blk.0[0][0], 0.5 * blk.0[0][1], 0.5 * blk.0[0][2]],
        [0.5 * blk.0[1][0], 0.5 * blk.0[1][1], 0.5 * blk.0[1][2]],
        [0.5 * blk.0[2][0], 0.5 * blk.0[2][1], 0.5 * blk.0[2][2]],
        [-0.5 * v.0[0], -0.5 * v.0[1], -0.5 * v.0[2]],
    ]
}

fn unit3_d(v: Vec3, dv: &Mat3x12) -> (Vec3, Mat3x12) {
    let n = v.norm();
    let n_safe = n.max(1e-15);
    let u = v / n_safe;
    let proj = if n > 1e-15 {
        Mat3::IDENTITY - u.outer(u)
    } else {
        Mat3::IDENTITY
    };
    let du = mul_3x3_3x12(proj * (1.0 / n_safe), dv);
    (u, du)
}

fn unit4_d(v: [f64; 4], dv: &Mat4x12) -> (Quat, Mat4x12) {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
    let n_safe = n.max(1e-15);
    let u = [v[0] / n_safe, v[1] / n_safe, v[2] / n_safe, v[3] / n_safe];
    let mut du = [[0.0; 12]; 4];
    for i in 0..4 {
        for j in 0..12 {
            let mut sum = 0.0;
            for k in 0..4 {
                let p_ik = (if i == k { 1.0 } else { 0.0 }) - if n > 1e-15 { u[i] * u[k] } else { 0.0 };
                sum += p_ik * dv[k][j];
            }
            du[i][j] = sum / n_safe;
        }
    }
    (Quat(u), du)
}

fn mul_quat_d(a: Quat, da: &Mat4x12, b: Quat, db: &Mat4x12) -> (Quat, Mat4x12) {
    let prod = a.mul(b);
    let qb_r = qmatrix(b, false);
    let qa_l = qmatrix(a, true);
    let p1 = mul_4x4_4x12(qb_r, da);
    let p2 = mul_4x4_4x12(qa_l, db);
    let mut dprod = [[0.0; 12]; 4];
    for i in 0..4 {
        for j in 0..12 {
            dprod[i][j] = p1[i][j] + p2[i][j];
        }
    }
    (prod, dprod)
}

fn align_d(q: Quat, dq: &Mat4x12, t: Vec3, dt: &Mat3x12) -> (Quat, Mat4x12) {
    let a = q.rotate(Vec3::EX);
    let omega_dq = mul_3x4_4x12(omega_map(q), dq);
    let da = mul_3x3_3x12(-a.skew(), &omega_dq);
    let c = a.cross(t);
    let raw = [c.0[0], c.0[1], c.0[2], 1.0 + a.dot(t)];

    let part_a = mul_3x3_3x12(-t.skew(), &da);
    let part_t = mul_3x3_3x12(a.skew(), dt);
    let mut draw = [[0.0; 12]; 4];
    for i in 0..3 {
        for j in 0..12 {
            draw[i][j] = part_a[i][j] + part_t[i][j];
        }
    }
    for j in 0..12 {
        draw[3][j] = t.0[0] * da[0][j]
            + t.0[1] * da[1][j]
            + t.0[2] * da[2][j]
            + a.0[0] * dt[0][j]
            + a.0[1] * dt[1][j]
            + a.0[2] * dt[2][j];
    }
    let (r, dr) = unit4_d(raw, &draw);
    mul_quat_d(r, &dr, q, dq)
}

/// Exact analytic 12x12 strain Jacobian `J = du / d(world endpoint twist)`,
/// including all derivatives of the cubic-Hermite midpoint corotational frame and
/// the $SO(3)$ inverse left Jacobian `dexp^{-1}(phi)`.
///
/// Exact FP64 port of `beam_strain_jacobian(p, q, offset, L)` in `serpworm.physics.gpu_core`.
pub fn beam_strain_jacobian(
    p0: Vec3,
    q0: Quat,
    offset0: Vec3,
    p3: Vec3,
    q1: Quat,
    offset1: Vec3,
    length: f64,
) -> Mat12 {
    // W_0, W_1 (3x12): angular velocity maps for endpoints 0 and 1
    let mut w0 = [[0.0; 12]; 3];
    let mut w1 = [[0.0; 12]; 3];
    for i in 0..3 {
        w0[i][3 + i] = 1.0;
        w1[i][9 + i] = 1.0;
    }

    // P_0, P_1 (3x12): clamp endpoint position velocity maps
    let mut p0_jac = [[0.0; 12]; 3];
    let mut p1_jac = [[0.0; 12]; 3];
    let s0 = -offset0.skew();
    let s1 = -offset1.skew();
    for i in 0..3 {
        p0_jac[i][i] = 1.0;
        p1_jac[i][6 + i] = 1.0;
        for j in 0..3 {
            p0_jac[i][3 + j] = s0.0[i][j];
            p1_jac[i][9 + j] = s1.0[i][j];
        }
    }

    let dq0 = mul_4x3_3x12(dq_from_omega_map(q0), &w0);
    let dq1 = mul_4x3_3x12(dq_from_omega_map(q1), &w1);

    let t0 = q0.rotate(Vec3::EX);
    let t1 = q1.rotate(Vec3::EX);
    let dt0 = mul_3x3_3x12(-t0.skew(), &w0);
    let dt1 = mul_3x3_3x12(-t1.skew(), &w1);

    let p1 = p0 + (length / 3.0) * t0;
    let p2 = p3 - (length / 3.0) * t1;
    let tangent_raw = -0.75 * p0 - 0.75 * p1 + 0.75 * p2 + 0.75 * p3;
    let mut dtr = [[0.0; 12]; 3];
    for i in 0..3 {
        for j in 0..12 {
            dtr[i][j] = 1.5 * (p1_jac[i][j] - p0_jac[i][j])
                - 0.25 * length * (dt0[i][j] + dt1[i][j]);
        }
    }
    let (t, dt) = unit3_d(tangent_raw, &dtr);
    let (r0, dr0) = align_d(q0, &dq0, t, &dt);
    let (r1, dr1) = align_d(q1, &dq1, t, &dt);
    let sign = if r0.dot(r1) < 0.0 { -1.0 } else { 1.0 };

    let sum_r = [
        r0.0[0] + sign * r1.0[0],
        r0.0[1] + sign * r1.0[1],
        r0.0[2] + sign * r1.0[2],
        r0.0[3] + sign * r1.0[3],
    ];
    let mut dsum_r = [[0.0; 12]; 4];
    for i in 0..4 {
        for j in 0..12 {
            dsum_r[i][j] = dr0[i][j] + sign * dr1[i][j];
        }
    }
    let (middle, dmiddle) = unit4_d(sum_r, &dsum_r);
    let (r_align, dr_align) = align_d(middle, &dmiddle, t, &dt);

    let compressed = (p1 - p0).dot(p2 - p1) < 0.0 && (p3 - p0).norm() < 0.4 * length;
    let (r, dr) = if compressed {
        (q0, dq0)
    } else {
        (r_align, dr_align)
    };
    let b_frame = mul_3x4_4x12(omega_map(r), &dr);

    let center = if compressed {
        0.5 * (p0 + p3)
    } else {
        (p0 + 3.0 * p1 + 3.0 * p2 + p3) * 0.125
    };
    let mut c_frame = [[0.0; 12]; 3];
    if compressed {
        for i in 0..3 {
            for j in 0..12 {
                c_frame[i][j] = 0.5 * (p0_jac[i][j] + p1_jac[i][j]);
            }
        }
    } else {
        let term0 = mul_3x3_3x12(-t0.skew(), &w0);
        let term1 = mul_3x3_3x12(t1.skew(), &w1);
        for i in 0..3 {
            for j in 0..12 {
                c_frame[i][j] = 0.5 * (p0_jac[i][j] + p1_jac[i][j])
                    + (length / 8.0) * (term0[i][j] + term1[i][j]);
            }
        }
    }

    let rt = r.to_mat3().transpose();
    let inv_r = r.conj();
    let phi0 = inv_r.mul(q0).log();
    let phi1 = inv_r.mul(q1).log();

    let s_dp0 = (p0 - center).skew();
    let s_dp1 = (p3 - center).skew();
    let sb0 = mul_3x3_3x12(s_dp0, &b_frame);
    let sb1 = mul_3x3_3x12(s_dp1, &b_frame);

    let mut diff_p0 = [[0.0; 12]; 3];
    let mut diff_p1 = [[0.0; 12]; 3];
    let mut diff_w0 = [[0.0; 12]; 3];
    let mut diff_w1 = [[0.0; 12]; 3];
    for i in 0..3 {
        for j in 0..12 {
            diff_p0[i][j] = p0_jac[i][j] - c_frame[i][j] + sb0[i][j];
            diff_p1[i][j] = p1_jac[i][j] - c_frame[i][j] + sb1[i][j];
            diff_w0[i][j] = w0[i][j] - b_frame[i][j];
            diff_w1[i][j] = w1[i][j] - b_frame[i][j];
        }
    }

    let jp0 = mul_3x3_3x12(rt, &diff_p0);
    let jp1 = mul_3x3_3x12(rt, &diff_p1);
    let jr0 = mul_3x3_3x12(so3_dexp_inv(phi0).mul_mat(rt), &diff_w0);
    let jr1 = mul_3x3_3x12(so3_dexp_inv(phi1).mul_mat(rt), &diff_w1);

    let mut out = [[0.0; 12]; 12];
    out[..3].copy_from_slice(&jp0);
    out[3..6].copy_from_slice(&jr0);
    out[6..9].copy_from_slice(&jp1);
    out[9..12].copy_from_slice(&jr1);
    Mat12(out)
}

/// Complete exact tangent evaluation of a 2-node cubic-Hermite corotational beam element
/// on $SE(3) \times SE(3)$, separating material stiffness `k_mat = J^T K_loc J` from
/// exact geometric stiffness `k_geo = sym((dJ^T/dxi) f_loc)`.
#[derive(Copy, Clone, Debug)]
pub struct CorotationalTangentEval {
    pub energy: f64,
    /// Nodal elastic restoring wrench `f_el = -J^T K_loc (u - u_rest)` (world spatial coords).
    pub f_el: Vec12,
    /// Material tangent stiffness `K_mat = J^T K_loc J` (strictly PSD).
    pub k_mat: Mat12,
    /// Exact symmetric geometric stiffness `K_geo` on $SE(3)$ capturing stress-stiffening,
    /// Euler buckling bifurcation, load-rotation, clamp-offset centrifugal moments,
    /// and cubic-Hermite midpoint-frame curvature.
    pub k_geo: Mat12,
    pub frame: CorotationalFrame,
}

// --- Lightweight complex FP64 (`C64`) for exact zero-truncation complex-step VJP derivatives ---

#[derive(Copy, Clone, Debug)]
struct C64(f64, f64);

impl C64 {
    const ZERO: Self = Self(0.0, 0.0);
    const ONE: Self = Self(1.0, 0.0);

    #[inline]
    fn re_only(r: f64) -> Self {
        Self(r, 0.0)
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1)
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1)
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self(self.0 * s, self.1 * s)
    }

    #[inline]
    fn div(self, o: Self) -> Self {
        let d = o.0 * o.0 + o.1 * o.1;
        Self((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }

    /// Principal square root for complex numbers with positive real part (`self.0 > 0`, `|self.1| << self.0`).
    #[inline]
    fn sqrt_pos(self) -> Self {
        let r = self.0.sqrt();
        Self(r, self.1 / (2.0 * r))
    }
}

type CVec3 = [C64; 3];
type CVec4 = [C64; 4];

#[inline]
fn cv3_add(a: CVec3, b: CVec3) -> CVec3 {
    [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])]
}

#[inline]
fn cv3_sub(a: CVec3, b: CVec3) -> CVec3 {
    [a[0].sub(b[0]), a[1].sub(b[1]), a[2].sub(b[2])]
}

#[inline]
fn cv3_scale(a: CVec3, s: f64) -> CVec3 {
    [a[0].scale(s), a[1].scale(s), a[2].scale(s)]
}

#[inline]
fn cv3_scale_c(a: CVec3, s: C64) -> CVec3 {
    [a[0].mul(s), a[1].mul(s), a[2].mul(s)]
}

#[inline]
fn cv3_dot(a: CVec3, b: CVec3) -> C64 {
    a[0].mul(b[0]).add(a[1].mul(b[1])).add(a[2].mul(b[2]))
}

#[inline]
fn cv3_cross(a: CVec3, b: CVec3) -> CVec3 {
    [
        a[1].mul(b[2]).sub(a[2].mul(b[1])),
        a[2].mul(b[0]).sub(a[0].mul(b[2])),
        a[0].mul(b[1]).sub(a[1].mul(b[0])),
    ]
}

#[inline]
fn cv4_add(a: CVec4, b: CVec4) -> CVec4 {
    [
        a[0].add(b[0]),
        a[1].add(b[1]),
        a[2].add(b[2]),
        a[3].add(b[3]),
    ]
}

#[inline]
fn cv4_scale(a: CVec4, s: f64) -> CVec4 {
    [
        a[0].scale(s),
        a[1].scale(s),
        a[2].scale(s),
        a[3].scale(s),
    ]
}

#[inline]
fn cv4_dot(a: CVec4, b: CVec4) -> C64 {
    a[0].mul(b[0])
        .add(a[1].mul(b[1]))
        .add(a[2].mul(b[2]))
        .add(a[3].mul(b[3]))
}

#[inline]
fn cq_mul(a: CVec4, b: CVec4) -> CVec4 {
    let av = [a[0], a[1], a[2]];
    let aw = a[3];
    let bv = [b[0], b[1], b[2]];
    let bw = b[3];
    let cr = cv3_cross(av, bv);
    [
        bv[0].mul(aw).add(av[0].mul(bw)).add(cr[0]),
        bv[1].mul(aw).add(av[1].mul(bw)).add(cr[1]),
        bv[2].mul(aw).add(av[2].mul(bw)).add(cr[2]),
        aw.mul(bw).sub(cv3_dot(av, bv)),
    ]
}

/// Rotate `Vec3::EX` by unit quaternion `q` in `C64`.
#[inline]
fn cq_rot_ex(q: CVec4) -> CVec3 {
    let x = q[0];
    let y = q[1];
    let z = q[2];
    let w = q[3];
    let two = 2.0;
    [
        C64::ONE.sub(y.mul(y).add(z.mul(z)).scale(two)),
        x.mul(y).add(w.mul(z)).scale(two),
        x.mul(z).sub(w.mul(y)).scale(two),
    ]
}

/// Apply `qmatrix(q, left)^T * v` in `C64`.
#[inline]
fn cqmat_t_mul(q: CVec4, left: bool, v: CVec4) -> CVec4 {
    let qv = [q[0], q[1], q[2]];
    let qw = q[3];
    let vv = [v[0], v[1], v[2]];
    let vw = v[3];
    // qmatrix(q, left) = [[qw*I + sign*[qv]_x, qv], [-qv^T, qw]]
    // transpose        = [[qw*I - sign*[qv]_x, -qv], [qv^T, qw]]
    let cr = cv3_cross(qv, vv);
    let sign = if left { -1.0 } else { 1.0 };
    [
        vv[0].mul(qw).add(cr[0].scale(sign)).sub(qv[0].mul(vw)),
        vv[1].mul(qw).add(cr[1].scale(sign)).sub(qv[1].mul(vw)),
        vv[2].mul(qw).add(cr[2].scale(sign)).sub(qv[2].mul(vw)),
        cv3_dot(qv, vv).add(qw.mul(vw)),
    ]
}

/// Apply `omega_map(q)^T * tau` in `C64` (`4x3` matvec).
#[inline]
fn comega_map_t_mul(q: CVec4, tau: CVec3) -> CVec4 {
    let qv = [q[0], q[1], q[2]];
    let qw = q[3];
    // omega_map(q) = [2*(qw*I + [qv]_x), -2*qv]
    // transpose    = [[2*(qw*I - [qv]_x)], [-2*qv^T]]
    let cr = cv3_cross(qv, tau);
    [
        tau[0].mul(qw).sub(cr[0]).scale(2.0),
        tau[1].mul(qw).sub(cr[1]).scale(2.0),
        tau[2].mul(qw).sub(cr[2]).scale(2.0),
        cv3_dot(qv, tau).scale(-2.0),
    ]
}

/// Apply `dq_from_omega_map(q)^T * dq_bar` in `C64` (`3x4` matvec).
#[inline]
fn cdq_from_omega_t_mul(q: CVec4, qb: CVec4) -> CVec3 {
    let qv = [q[0], q[1], q[2]];
    let qw = q[3];
    let bv = [qb[0], qb[1], qb[2]];
    let bw = qb[3];
    // dq_from_omega_map(q) = [[0.5*(qw*I - [qv]_x)], [-0.5*qv^T]]
    // transpose            = [0.5*(qw*I + [qv]_x), -0.5*qv]
    let cr = cv3_cross(qv, bv);
    [
        bv[0].mul(qw).add(cr[0]).sub(qv[0].mul(bw)).scale(0.5),
        bv[1].mul(qw).add(cr[1]).sub(qv[1].mul(bw)).scale(0.5),
        bv[2].mul(qw).add(cr[2]).sub(qv[2].mul(bw)).scale(0.5),
    ]
}

#[inline]
fn cunit3_fwd(v: CVec3) -> (CVec3, C64) {
    let n2 = cv3_dot(v, v);
    if n2.0 > 1e-30 {
        let n = n2.sqrt_pos();
        let inv = C64::ONE.div(n);
        ([v[0].mul(inv), v[1].mul(inv), v[2].mul(inv)], n)
    } else {
        let inv = C64::re_only(1e15);
        ([v[0].mul(inv), v[1].mul(inv), v[2].mul(inv)], C64::re_only(1e-15))
    }
}

#[inline]
fn cunit3_vjp(u: CVec3, n: C64, u_bar: CVec3) -> CVec3 {
    let inv = C64::ONE.div(n);
    if n.0 > 1e-15 {
        let ud = cv3_dot(u, u_bar);
        [
            u_bar[0].sub(u[0].mul(ud)).mul(inv),
            u_bar[1].sub(u[1].mul(ud)).mul(inv),
            u_bar[2].sub(u[2].mul(ud)).mul(inv),
        ]
    } else {
        cv3_scale_c(u_bar, inv)
    }
}

#[inline]
fn cunit4_fwd(v: CVec4) -> (CVec4, C64) {
    let n2 = cv4_dot(v, v);
    if n2.0 > 1e-30 {
        let n = n2.sqrt_pos();
        let inv = C64::ONE.div(n);
        (
            [v[0].mul(inv), v[1].mul(inv), v[2].mul(inv), v[3].mul(inv)],
            n,
        )
    } else {
        let inv = C64::re_only(1e15);
        (
            [v[0].mul(inv), v[1].mul(inv), v[2].mul(inv), v[3].mul(inv)],
            C64::re_only(1e-15),
        )
    }
}

#[inline]
fn cunit4_vjp(u: CVec4, n: C64, u_bar: CVec4) -> CVec4 {
    let inv = C64::ONE.div(n);
    if n.0 > 1e-15 {
        let ud = cv4_dot(u, u_bar);
        [
            u_bar[0].sub(u[0].mul(ud)).mul(inv),
            u_bar[1].sub(u[1].mul(ud)).mul(inv),
            u_bar[2].sub(u[2].mul(ud)).mul(inv),
            u_bar[3].sub(u[3].mul(ud)).mul(inv),
        ]
    } else {
        [
            u_bar[0].mul(inv),
            u_bar[1].mul(inv),
            u_bar[2].mul(inv),
            u_bar[3].mul(inv),
        ]
    }
}

struct AlignCacheC64 {
    q: CVec4,
    t: CVec3,
    a: CVec3,
    r: CVec4,
    raw_n: C64,
    out: CVec4,
}

#[inline]
fn calign_fwd(q: CVec4, t: CVec3) -> AlignCacheC64 {
    let a = cq_rot_ex(q);
    let c = cv3_cross(a, t);
    let raw = [c[0], c[1], c[2], C64::ONE.add(cv3_dot(a, t))];
    let (r, raw_n) = cunit4_fwd(raw);
    let out = cq_mul(r, q);
    AlignCacheC64 {
        q,
        t,
        a,
        r,
        raw_n,
        out,
    }
}

#[inline]
fn calign_vjp(cache: &AlignCacheC64, out_bar: CVec4) -> (CVec4, CVec3) {
    // out = r * q  =>  r_bar = qmatrix(q, false)^T * out_bar,  q_bar_direct = qmatrix(r, true)^T * out_bar
    let r_bar = cqmat_t_mul(cache.q, false, out_bar);
    let q_bar_dir = cqmat_t_mul(cache.r, true, out_bar);
    let raw_bar = cunit4_vjp(cache.r, cache.raw_n, r_bar);
    let raw_v = [raw_bar[0], raw_bar[1], raw_bar[2]];
    let raw_w = raw_bar[3];

    // draw_v = -[t]_x da + [a]_x dt;  draw_w = t^T da + a^T dt
    // => a_bar = [t]_x raw_v + raw_w * t
    //    t_bar = -[a]_x raw_v + raw_w * a = raw_v x a + raw_w * a
    let a_bar = cv3_add(cv3_cross(cache.t, raw_v), cv3_scale_c(cache.t, raw_w));
    let t_bar = cv3_add(cv3_cross(raw_v, cache.a), cv3_scale_c(cache.a, raw_w));

    // da = -[a]_x * omega_map(q) * dq  =>  omega_bar = [a]_x a_bar = a x a_bar
    let omega_bar = cv3_cross(cache.a, a_bar);
    let q_bar_a = comega_map_t_mul(cache.q, omega_bar);
    (cv4_add(q_bar_dir, q_bar_a), t_bar)
}

/// Exact reverse-mode VJP `g_b = B_frame^T * tau_bar` evaluated in `C64` so a single complex-step
/// perturbation along each of the 12 DOFs gives the exact 15-digit derivative `d(B_frame^T * tau_bar)/dxi`.
#[allow(clippy::too_many_arguments)]
fn b_frame_vjp_c64(
    p0: CVec3,
    q0: CVec4,
    off0: CVec3,
    p3: CVec3,
    q1: CVec4,
    off1: CVec3,
    length: f64,
    sign_r0_r1: f64,
    tau_bar: CVec3,
) -> [C64; 12] {
    let t0 = cq_rot_ex(q0);
    let t1 = cq_rot_ex(q1);
    let p_diff = cv3_sub(p3, p0);
    let t_sum = cv3_add(t0, t1);
    let tangent_raw = cv3_sub(cv3_scale(p_diff, 1.5), cv3_scale(t_sum, 0.25 * length));
    let (t, t_n) = cunit3_fwd(tangent_raw);

    let c_r0 = calign_fwd(q0, t);
    let c_r1 = calign_fwd(q1, t);
    let sum_r = cv4_add(c_r0.out, cv4_scale(c_r1.out, sign_r0_r1));
    let (middle, mid_n) = cunit4_fwd(sum_r);
    let c_r = calign_fwd(middle, t);

    // Reverse sweep from `B_frame = omega_map(r) * dr`
    let r_bar = comega_map_t_mul(c_r.out, tau_bar);
    let (mid_bar, t_bar_5) = calign_vjp(&c_r, r_bar);
    let sum_bar = cunit4_vjp(middle, mid_n, mid_bar);
    let r0_bar = sum_bar;
    let r1_bar = cv4_scale(sum_bar, sign_r0_r1);
    let (q0_bar, t_bar_0) = calign_vjp(&c_r0, r0_bar);
    let (q1_bar, t_bar_1) = calign_vjp(&c_r1, r1_bar);

    let t_bar = cv3_add(t_bar_5, cv3_add(t_bar_0, t_bar_1));
    let traw_bar = cunit3_vjp(t, t_n, t_bar);

    let p0_bar = cv3_scale(traw_bar, -1.5);
    let p3_bar = cv3_scale(traw_bar, 1.5);
    let t0_bar = cv3_scale(traw_bar, -0.25 * length);
    let t1_bar = t0_bar;

    // Combine angular adjoints:
    //   dq0 = dq_from_omega_map(q0) * w0
    //   dt0 = -[t0]_x * w0  =>  w0 += [t0]_x * t0_bar = t0 x t0_bar
    //   dp0 = dp_b0 - [off0]_x * w0  =>  w0 += [off0]_x * p0_bar = off0 x p0_bar
    let w0_bar = cv3_add(
        cdq_from_omega_t_mul(q0, q0_bar),
        cv3_add(cv3_cross(t0, t0_bar), cv3_cross(off0, p0_bar)),
    );
    let w1_bar = cv3_add(
        cdq_from_omega_t_mul(q1, q1_bar),
        cv3_add(cv3_cross(t1, t1_bar), cv3_cross(off1, p3_bar)),
    );

    [
        p0_bar[0], p0_bar[1], p0_bar[2], w0_bar[0], w0_bar[1], w0_bar[2], p3_bar[0], p3_bar[1],
        p3_bar[2], w1_bar[0], w1_bar[1], w1_bar[2],
    ]
}

/// Exact analytical `3x3` derivative `d(so3_dexp_inv(phi)^T * m) / d(phi)` for fixed `m in R^3`.
fn so3_dexp_inv_t_deriv(phi: Vec3, m: Vec3) -> Mat3 {
    let theta2 = phi.norm_sq();
    let (c, dc_over_th) = if theta2 < 1e-6 {
        let t4 = theta2 * theta2;
        (
            1.0 / 12.0 + theta2 / 720.0 + t4 / 30240.0,
            1.0 / 360.0 + theta2 / 7560.0 + t4 / 201600.0,
        )
    } else {
        let th = theta2.sqrt();
        let half = 0.5 * th;
        let s = half.sin();
        let co = half.cos();
        let c_val = (1.0 - half * co / s) / theta2;
        let dc_val = (half - s * co) / (2.0 * s * s * theta2 * th) - 2.0 * c_val / theta2;
        (c_val, dc_val)
    };
    let pm = phi.dot(m);
    let phix2_m = pm * phi - theta2 * m;
    -0.5 * m.skew()
        + c * (Mat3::diag([pm, pm, pm]) + phi.outer(m) - 2.0 * m.outer(phi))
        + dc_over_th * phix2_m.outer(phi)
}

/// Evaluate exact elastic energy, restoring wrench, material stiffness `K_mat = J^T K_loc J`,
/// and exact symmetric $SE(3)$ geometric stiffness `K_geo` of a 2-node cubic-Hermite
/// corotational beam element.
///
/// The sum `K_T = K_mat + K_geo` matches the exact second derivative of
/// `E(xi) = 0.5 * (u(xi) - u_rest)^T K_loc (u(xi) - u_rest)` on $SE(3) \times SE(3)$
/// to machine precision, delivering:
/// - exact Euler buckling bifurcation (`det(K_mat + K_geo) = 0` at $P_{\mathrm{cr}}$),
/// - exact axial tension stress-stiffening & compressive softening,
/// - quadratic Newton-Raphson convergence under large 3D bend/twist/compression loads.
#[allow(clippy::too_many_arguments)]
pub fn beam_tangent_stiffness_exact(
    p0: Vec3,
    q0: Quat,
    offset0: Vec3,
    p3: Vec3,
    q1: Quat,
    offset1: Vec3,
    length: f64,
    k_local: &Mat12,
    rest_local: Vec12,
) -> CorotationalTangentEval {
    // 1. Endpoint motion & angular velocity maps
    let mut w0 = [[0.0; 12]; 3];
    let mut w1 = [[0.0; 12]; 3];
    for i in 0..3 {
        w0[i][3 + i] = 1.0;
        w1[i][9 + i] = 1.0;
    }

    let mut p0_jac = [[0.0; 12]; 3];
    let mut p1_jac = [[0.0; 12]; 3];
    let s_off0 = -offset0.skew();
    let s_off1 = -offset1.skew();
    for i in 0..3 {
        p0_jac[i][i] = 1.0;
        p1_jac[i][6 + i] = 1.0;
        for j in 0..3 {
            p0_jac[i][3 + j] = s_off0.0[i][j];
            p1_jac[i][9 + j] = s_off1.0[i][j];
        }
    }

    let dq0 = mul_4x3_3x12(dq_from_omega_map(q0), &w0);
    let dq1 = mul_4x3_3x12(dq_from_omega_map(q1), &w1);

    let t0 = q0.rotate(Vec3::EX);
    let t1 = q1.rotate(Vec3::EX);
    let dt0 = mul_3x3_3x12(-t0.skew(), &w0);
    let dt1 = mul_3x3_3x12(-t1.skew(), &w1);

    let p1 = p0 + (length / 3.0) * t0;
    let p2 = p3 - (length / 3.0) * t1;
    let tangent_raw = -0.75 * p0 - 0.75 * p1 + 0.75 * p2 + 0.75 * p3;
    let mut dtr = [[0.0; 12]; 3];
    for i in 0..3 {
        for j in 0..12 {
            dtr[i][j] = 1.5 * (p1_jac[i][j] - p0_jac[i][j])
                - 0.25 * length * (dt0[i][j] + dt1[i][j]);
        }
    }
    let (t, dt) = unit3_d(tangent_raw, &dtr);
    let (r0, dr0) = align_d(q0, &dq0, t, &dt);
    let (r1, dr1) = align_d(q1, &dq1, t, &dt);
    let sign = if r0.dot(r1) < 0.0 { -1.0 } else { 1.0 };

    let sum_r = [
        r0.0[0] + sign * r1.0[0],
        r0.0[1] + sign * r1.0[1],
        r0.0[2] + sign * r1.0[2],
        r0.0[3] + sign * r1.0[3],
    ];
    let mut dsum_r = [[0.0; 12]; 4];
    for i in 0..4 {
        for j in 0..12 {
            dsum_r[i][j] = dr0[i][j] + sign * dr1[i][j];
        }
    }
    let (middle, dmiddle) = unit4_d(sum_r, &dsum_r);
    let (r_align, dr_align) = align_d(middle, &dmiddle, t, &dt);

    let compressed = (p1 - p0).dot(p2 - p1) < 0.0 && (p3 - p0).norm() < 0.4 * length;
    let (r, dr) = if compressed {
        (q0, dq0)
    } else {
        (r_align, dr_align)
    };
    let b_frame = mul_3x4_4x12(omega_map(r), &dr);

    let center = if compressed {
        0.5 * (p0 + p3)
    } else {
        (p0 + 3.0 * p1 + 3.0 * p2 + p3) * 0.125
    };
    let mut c_frame = [[0.0; 12]; 3];
    if compressed {
        for i in 0..3 {
            for j in 0..12 {
                c_frame[i][j] = 0.5 * (p0_jac[i][j] + p1_jac[i][j]);
            }
        }
    } else {
        let term0 = mul_3x3_3x12(-t0.skew(), &w0);
        let term1 = mul_3x3_3x12(t1.skew(), &w1);
        for i in 0..3 {
            for j in 0..12 {
                c_frame[i][j] = 0.5 * (p0_jac[i][j] + p1_jac[i][j])
                    + (length / 8.0) * (term0[i][j] + term1[i][j]);
            }
        }
    }

    let r_mat = r.to_mat3();
    let rt = r_mat.transpose();
    let inv_r = r.conj();
    let dp0_loc = inv_r.rotate(p0 - center);
    let dp1_loc = inv_r.rotate(p3 - center);
    let phi0 = inv_r.mul(q0).log();
    let phi1 = inv_r.mul(q1).log();
    let u = Vec12::from_halves(Vec6::from_parts(dp0_loc, phi0), Vec6::from_parts(dp1_loc, phi1));
    let du = u - rest_local;
    let f_loc = k_local.mul_vec(du);
    let energy = 0.5 * du.dot(f_loc);

    let a0 = so3_dexp_inv(phi0);
    let a1 = so3_dexp_inv(phi1);

    let dp0_w = p0 - center;
    let dp1_w = p3 - center;
    let sb0 = mul_3x3_3x12(dp0_w.skew(), &b_frame);
    let sb1 = mul_3x3_3x12(dp1_w.skew(), &b_frame);

    let mut diff_p0 = [[0.0; 12]; 3];
    let mut diff_p1 = [[0.0; 12]; 3];
    let mut diff_w0 = [[0.0; 12]; 3];
    let mut diff_w1 = [[0.0; 12]; 3];
    for i in 0..3 {
        for j in 0..12 {
            diff_p0[i][j] = p0_jac[i][j] - c_frame[i][j] + sb0[i][j];
            diff_p1[i][j] = p1_jac[i][j] - c_frame[i][j] + sb1[i][j];
            diff_w0[i][j] = w0[i][j] - b_frame[i][j];
            diff_w1[i][j] = w1[i][j] - b_frame[i][j];
        }
    }

    let jp0 = mul_3x3_3x12(rt, &diff_p0);
    let jp1 = mul_3x3_3x12(rt, &diff_p1);
    let jr0 = mul_3x3_3x12(a0.mul_mat(rt), &diff_w0);
    let jr1 = mul_3x3_3x12(a1.mul_mat(rt), &diff_w1);

    let mut j_rows = [[0.0; 12]; 12];
    j_rows[..3].copy_from_slice(&jp0);
    j_rows[3..6].copy_from_slice(&jr0);
    j_rows[6..9].copy_from_slice(&jp1);
    j_rows[9..12].copy_from_slice(&jr1);
    let j_mat = Mat12(j_rows);

    let f_el = -(j_mat.transpose().mul_vec(f_loc));
    let k_mat = k_local.congruent_transform(&j_mat).symmetrize();

    // 2. Exact analytical geometric stiffness Part 1:
    //    g(xi) = [F0, off0 x F0 + M0, F1, off1 x F1 + M1] + B_frame^T * tau_res
    //    (since n0 + n1 == 0 for any self-equilibrated beam K_local, C_frame^T * (F0 + F1) == 0).
    let n0_loc = f_loc.head().lin();
    let m0_loc = f_loc.head().ang();
    let n1_loc = f_loc.tail().lin();
    let m1_loc = f_loc.tail().ang();

    let f0 = r_mat.mul_vec(n0_loc);
    let f1 = r_mat.mul_vec(n1_loc);
    let m0 = r_mat.mul_vec(a0.transpose().mul_vec(m0_loc));
    let m1 = r_mat.mul_vec(a1.transpose().mul_vec(m1_loc));

    // dF0/dxi = -[F0]_x * B_frame,  dF1/dxi = -[F1]_x * B_frame
    let df0 = mul_3x3_3x12(-f0.skew(), &b_frame);
    let df1 = mul_3x3_3x12(-f1.skew(), &b_frame);

    // dM_a/dxi = -[M_a]_x * B_frame + R * (d(A_a^T m_a)/dphi_a) * J_{r,a}
    let dm0_rot = mul_3x3_3x12(-m0.skew(), &b_frame);
    let dm0_phi = mul_3x3_3x12(r_mat.mul_mat(so3_dexp_inv_t_deriv(phi0, m0_loc)), &jr0);
    let dm1_rot = mul_3x3_3x12(-m1.skew(), &b_frame);
    let dm1_phi = mul_3x3_3x12(r_mat.mul_mat(so3_dexp_inv_t_deriv(phi1, m1_loc)), &jr1);
    let mut dm0 = [[0.0; 12]; 3];
    let mut dm1 = [[0.0; 12]; 3];
    for i in 0..3 {
        for j in 0..12 {
            dm0[i][j] = dm0_rot[i][j] + dm0_phi[i][j];
            dm1[i][j] = dm1_rot[i][j] + dm1_phi[i][j];
        }
    }

    // d(off_a x F_a)/dxi = [F_a]_x [off_a]_x W_a + [off_a]_x dF_a
    let off0_df0 = mul_3x3_3x12(offset0.skew(), &df0);
    let off1_df1 = mul_3x3_3x12(offset1.skew(), &df1);
    let fo0_blk = f0.skew().mul_mat(offset0.skew());
    let fo1_blk = f1.skew().mul_mat(offset1.skew());

    // d(tau_res)/dxi = [F0]_x (P0 - C) - [p0 - c]_x dF0 + [F1]_x (P1 - C) - [p3 - c]_x dF1 - dM0 - dM1
    let mut p0_minus_c = [[0.0; 12]; 3];
    let mut p1_minus_c = [[0.0; 12]; 3];
    for i in 0..3 {
        for j in 0..12 {
            p0_minus_c[i][j] = p0_jac[i][j] - c_frame[i][j];
            p1_minus_c[i][j] = p1_jac[i][j] - c_frame[i][j];
        }
    }
    let t_f0_pc = mul_3x3_3x12(f0.skew(), &p0_minus_c);
    let t_dp0_df0 = mul_3x3_3x12(dp0_w.skew(), &df0);
    let t_f1_pc = mul_3x3_3x12(f1.skew(), &p1_minus_c);
    let t_dp1_df1 = mul_3x3_3x12(dp1_w.skew(), &df1);
    let mut dtau = [[0.0; 12]; 3];
    for i in 0..3 {
        for j in 0..12 {
            dtau[i][j] = t_f0_pc[i][j] - t_dp0_df0[i][j] + t_f1_pc[i][j] - t_dp1_df1[i][j]
                - dm0[i][j]
                - dm1[i][j];
        }
    }

    let mut k_geo_dir = [[0.0; 12]; 12];
    for i in 0..3 {
        for j in 0..12 {
            k_geo_dir[i][j] += df0[i][j];
            k_geo_dir[3 + i][j] += off0_df0[i][j] + dm0[i][j];
            k_geo_dir[6 + i][j] += df1[i][j];
            k_geo_dir[9 + i][j] += off1_df1[i][j] + dm1[i][j];
        }
        for j in 0..3 {
            k_geo_dir[3 + i][3 + j] += fo0_blk.0[i][j];
            k_geo_dir[9 + i][9 + j] += fo1_blk.0[i][j];
        }
    }
    // Add B_frame^T * dtau
    for i in 0..12 {
        let b0 = b_frame[0][i];
        let b1 = b_frame[1][i];
        let b2 = b_frame[2][i];
        for j in 0..12 {
            k_geo_dir[i][j] += b0 * dtau[0][j] + b1 * dtau[1][j] + b2 * dtau[2][j];
        }
    }

    // 3. Exact geometric stiffness Part 2: d(B_frame(xi)^T * tau_res_bar) / dxi
    //    via exact zero-truncation complex-step (`h = 1e-30`) on the reverse-mode VJP.
    //    Skipped cleanly when `compressed == true` (B_frame = W0 constant) or `tau_res == 0`.
    let tau_res = -(dp0_w.cross(f0)) - dp1_w.cross(f1) - m0 - m1;
    if !compressed && tau_res.norm_sq() > 1e-32 {
        let h = 1e-30_f64;
        let inv_h = 1.0 / h;
        let p0_c = [C64::re_only(p0.0[0]), C64::re_only(p0.0[1]), C64::re_only(p0.0[2])];
        let p3_c = [C64::re_only(p3.0[0]), C64::re_only(p3.0[1]), C64::re_only(p3.0[2])];
        let q0_c = [
            C64::re_only(q0.0[0]),
            C64::re_only(q0.0[1]),
            C64::re_only(q0.0[2]),
            C64::re_only(q0.0[3]),
        ];
        let q1_c = [
            C64::re_only(q1.0[0]),
            C64::re_only(q1.0[1]),
            C64::re_only(q1.0[2]),
            C64::re_only(q1.0[3]),
        ];
        let off0_c = [
            C64::re_only(offset0.0[0]),
            C64::re_only(offset0.0[1]),
            C64::re_only(offset0.0[2]),
        ];
        let off1_c = [
            C64::re_only(offset1.0[0]),
            C64::re_only(offset1.0[1]),
            C64::re_only(offset1.0[2]),
        ];
        let tau_c = [
            C64::re_only(tau_res.0[0]),
            C64::re_only(tau_res.0[1]),
            C64::re_only(tau_res.0[2]),
        ];

        for col in 0..12 {
            let mut p0_p = p0_c;
            let mut q0_p = q0_c;
            let mut o0_p = off0_c;
            let mut p3_p = p3_c;
            let mut q1_p = q1_c;
            let mut o1_p = off1_c;
            match col {
                0..=2 => p0_p[col] = C64(p0.0[col], h),
                3..=5 => {
                    let axis = col - 3;
                    let mut dq = [C64::ZERO, C64::ZERO, C64::ZERO, C64::ONE];
                    dq[axis] = C64(0.0, 0.5 * h);
                    q0_p = cq_mul(dq, q0_c);
                    // o0(i*h*e_a) = o0 + i*h*(e_a x o0) + O(h^2)
                    let mut e_ax = [0.0; 3];
                    e_ax[axis] = 1.0;
                    let do0 = Vec3(e_ax).cross(offset0);
                    for k in 0..3 {
                        o0_p[k] = C64(offset0.0[k], h * do0.0[k]);
                        p0_p[k] = C64(p0.0[k], h * do0.0[k]);
                    }
                }
                6..=8 => p3_p[col - 6] = C64(p3.0[col - 6], h),
                9..=11 => {
                    let axis = col - 9;
                    let mut dq = [C64::ZERO, C64::ZERO, C64::ZERO, C64::ONE];
                    dq[axis] = C64(0.0, 0.5 * h);
                    q1_p = cq_mul(dq, q1_c);
                    let mut e_ax = [0.0; 3];
                    e_ax[axis] = 1.0;
                    let do1 = Vec3(e_ax).cross(offset1);
                    for k in 0..3 {
                        o1_p[k] = C64(offset1.0[k], h * do1.0[k]);
                        p3_p[k] = C64(p3.0[k], h * do1.0[k]);
                    }
                }
                _ => unreachable!(),
            }
            let vjp_p = b_frame_vjp_c64(p0_p, q0_p, o0_p, p3_p, q1_p, o1_p, length, sign, tau_c);
            for row in 0..12 {
                k_geo_dir[row][col] += vjp_p[row].1 * inv_h;
            }
        }
    }

    // Symmetrize to obtain the exact exponential-chart energy Hessian d^2 E / d(xi)^2 on SE(3)
    // (eliminates only the Lie-bracket skew commutator +/- 0.5*[g_rot]_x which vanishes identically
    // at equilibrium and guarantees strict symmetry for LDL^T / supernodal sparse Cholesky).
    let k_geo = Mat12(k_geo_dir).symmetrize();

    CorotationalTangentEval {
        energy,
        f_el,
        k_mat,
        k_geo,
        frame: CorotationalFrame {
            center,
            rot: r,
            compressed,
        },
    }
}

/// Compute local 12x12 beam stiffness `K` and consistent mass `M` (including rotary inertia).
///
/// - When `thin_shell_compat == true` on a `Rectangular` section, applies Kirchhoff-Love
///   plate flexural stiffening `E_y = E / (1 - nu^2)` to out-of-plane bending `Iy` and Vlasov
///   restrained-warping torsional stiffening matching `serpworm.physics.gpu_core.local_matrices_torch`.
/// - When `timoshenko_shear == true`, applies exact Przemieniecki shear-deformation factors
///   `Phi_y = 12 E Iz / (G A k_y L^2)` and `Phi_z = 12 E_y Iy / (G A k_z L^2)`.
pub fn local_beam_matrices(
    length: f64,
    section: &BeamSection,
    material: &BeamMaterial,
    thin_shell_compat: bool,
    timoshenko_shear: bool,
) -> (Mat12, Mat12) {
    local_beam_matrices_with_span(
        length,
        section,
        material,
        thin_shell_compat,
        timoshenko_shear,
        None,
    )
}

/// Exact local `12x12` stiffness and lumped mass matrices with optional total beam rest span `L`
/// for Vlasov thin-shell warping torsion scaling.
///
/// Validity predicate: `total_length` is used iff it is `Some(v)` with `v.is_finite() && v > 0.0`;
/// otherwise `l_span` falls back to `0.145` m (shared across Rust and Python `gpu_core.py`).
pub fn local_beam_matrices_with_span(
    length: f64,
    section: &BeamSection,
    material: &BeamMaterial,
    thin_shell_compat: bool,
    timoshenko_shear: bool,
    total_length: Option<f64>,
) -> (Mat12, Mat12) {
    let props = section.properties();
    let l = length;
    let l2 = l * l;
    let l3 = l2 * l;

    let e = material.youngs_modulus;
    let nu = material.poisson_ratio;
    let g = material.shear_modulus();
    let rho = material.density;

    let a = props.area;
    let iy = props.iy;
    let iz = props.iz;
    let l_span = total_length.filter(|&v| v.is_finite() && v > 0.0).unwrap_or(0.145);

    let (e_y, j_eff) = if thin_shell_compat {
        let e_plate = e / (1.0 - nu * nu);
        let j_vlasov = match props.thin_width {
            Some(w) => props.j_torsion * (1.0 + (w * w) / (12.0 * l_span * l_span * (1.0 - nu))),
            None => props.j_torsion,
        };
        (e_plate, j_vlasov)
    } else {
        (e, props.j_torsion)
    };

    let (phi_y, phi_z) = if timoshenko_shear {
        (
            12.0 * e * iz / (g * a * props.shear_ky * l2).max(1e-30),
            12.0 * e_y * iy / (g * a * props.shear_kz * l2).max(1e-30),
        )
    } else {
        (0.0, 0.0)
    };

    let mut k = [[0.0; 12]; 12];
    let kd = [
        e * a / l,
        12.0 * e * iz / (l3 * (1.0 + phi_y)),
        12.0 * e_y * iy / (l3 * (1.0 + phi_z)),
        g * j_eff / l,
        (4.0 + phi_z) * e_y * iy / (l * (1.0 + phi_z)),
        (4.0 + phi_y) * e * iz / (l * (1.0 + phi_y)),
    ];
    let kc = [
        -kd[0],
        -kd[1],
        -kd[2],
        -kd[3],
        (2.0 - phi_z) * e_y * iy / (l * (1.0 + phi_z)),
        (2.0 - phi_y) * e * iz / (l * (1.0 + phi_y)),
    ];
    for idx in 0..6 {
        k[idx][idx] = kd[idx];
        k[idx + 6][idx + 6] = kd[idx];
        k[idx + 6][idx] = kc[idx];
        k[idx][idx + 6] = kc[idx];
    }
    let a42 = -6.0 * e_y * iy / (l2 * (1.0 + phi_z));
    let a51 = 6.0 * e * iz / (l2 * (1.0 + phi_y));
    k[4][2] = a42;
    k[2][4] = a42;
    k[5][1] = a51;
    k[1][5] = a51;
    k[10][8] = -a42;
    k[8][10] = -a42;
    k[11][7] = -a51;
    k[7][11] = -a51;
    k[7][5] = -a51;
    k[5][7] = -a51;
    k[8][4] = -a42;
    k[4][8] = -a42;
    k[10][2] = a42;
    k[2][10] = a42;
    k[11][1] = a51;
    k[1][11] = a51;

    let mut m = [[0.0; 12]; 12];
    let md = [
        1.0 / 3.0,
        13.0 / 35.0 + 6.0 * iz / (5.0 * a * l2),
        13.0 / 35.0 + 6.0 * iy / (5.0 * a * l2),
        (iy + iz) / (3.0 * a),
        l2 / 105.0 + 2.0 * iy / (15.0 * a),
        l2 / 105.0 + 2.0 * iz / (15.0 * a),
    ];
    let mc = [
        1.0 / 6.0,
        9.0 / 70.0 - 6.0 * iz / (5.0 * a * l2),
        9.0 / 70.0 - 6.0 * iy / (5.0 * a * l2),
        (iy + iz) / (6.0 * a),
        -l2 / 140.0 - iy / (30.0 * a),
        -l2 / 140.0 - iz / (30.0 * a),
    ];
    for idx in 0..6 {
        m[idx][idx] = md[idx];
        m[idx + 6][idx + 6] = md[idx];
        m[idx + 6][idx] = mc[idx];
        m[idx][idx + 6] = mc[idx];
    }
    let m42 = -11.0 * l / 210.0 - iy / (10.0 * a * l);
    let m51 = 11.0 * l / 210.0 + iz / (10.0 * a * l);
    m[4][2] = m42;
    m[2][4] = m42;
    m[5][1] = m51;
    m[1][5] = m51;
    m[10][8] = -m42;
    m[8][10] = -m42;
    m[11][7] = -m51;
    m[7][11] = -m51;
    let c15 = 13.0 * l / 420.0 - iz / (10.0 * a * l);
    let c24 = -13.0 * l / 420.0 + iy / (10.0 * a * l);
    m[7][5] = c15;
    m[5][7] = c15;
    m[8][4] = c24;
    m[4][8] = c24;
    m[10][2] = -c24;
    m[2][10] = -c24;
    m[11][1] = -c15;
    m[1][11] = -c15;

    let mass_scale = rho * a * l;
    for row in &mut m {
        for v in row.iter_mut() {
            *v *= mass_scale;
        }
    }

    (Mat12(k), Mat12(m))
}
