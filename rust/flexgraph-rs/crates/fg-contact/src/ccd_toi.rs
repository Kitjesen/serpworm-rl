//! Pure-Rust FP64 Continuous Collision Detection & Time-of-Impact (TOI) solver.
//!
//! Direct CPU port of `flexgraph.collision.ccd_gpu` (`wave_ccd_toi.cu`) with
//! exact analytical closed-form roots for planar/spherical pairs, exact piecewise-quadratic
//! segment-to-AABB distance for capsules vs OBBs, Mirtich/Redon angular-displacement
//! Lipschitz conservative advancement with Keinert empty-interval over-relaxation,
//! safeguarded bisection polish (`tol = 1e-13`), and multi-threaded batch dispatch
//! (`solve_ccd_batch`).
//!
//! Note on naming: all exported items use `Swept*` / `CcdToi*` / `solve_ccd_*` prefixes
//! to avoid colliding with the Additive/Tight-Inclusion CCD helpers in `crate::ccd`.

use fg_math::{Quat, Vec3};
use serde::{Deserialize, Serialize};

const CCD_TOI_EPS_PIVOT: f64 = 1.0e-28;
const CCD_TOI_HIT_EPS: f64 = 1.0e-11;
const CCD_TOI_BISECT_TOL: f64 = 1.0e-13;
const CCD_TOI_BISECT_ITERS: usize = 52;
const CCD_TOI_DEFAULT_MAX_STEPS: usize = 256;
const PARALLEL_BATCH_THRESHOLD: usize = 512;

/// Continuous Collision Detection (TOI) result for a swept query over `t in [0, 1]`.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SweptCcdResult {
    /// Whether contact occurred within `t in [0, 1]`.
    pub hit: bool,
    /// Normalized time of impact in `[0, 1]` (`1.0` on miss).
    pub toi: f64,
    /// World-space contact point on the obstacle / B surface (`Vec3::ZERO` on miss).
    pub point: Vec3,
    /// Outward unit surface normal pointing from obstacle/B toward query/A (`Vec3::ZERO` on miss).
    pub normal: Vec3,
}

impl SweptCcdResult {
    /// Canonical miss result (`hit = false, toi = 1.0, point = 0, normal = 0`).
    #[inline]
    pub const fn miss() -> Self {
        Self {
            hit: false,
            toi: 1.0,
            point: Vec3::ZERO,
            normal: Vec3::ZERO,
        }
    }
}

impl Default for SweptCcdResult {
    #[inline]
    fn default() -> Self {
        Self::miss()
    }
}

/// Polymorphic query descriptor for [`solve_ccd_query`] and [`solve_ccd_batch`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CcdToiQuery {
    SpherePlane {
        a0: Vec3,
        a1: Vec3,
        radius: f64,
        plane_normal: Vec3,
        plane_offset: f64,
    },
    SphereSphere {
        a0: Vec3,
        a1: Vec3,
        ra: f64,
        b0: Vec3,
        b1: Vec3,
        rb: f64,
    },
    SphereBox {
        s0: Vec3,
        s1: Vec3,
        radius: f64,
        bx0: Vec3,
        bq0: Quat,
        bx1: Vec3,
        bq1: Quat,
        half_ext: Vec3,
        max_steps: usize,
    },
    CapsulePlane {
        a0: Vec3,
        b0: Vec3,
        a1: Vec3,
        b1: Vec3,
        radius: f64,
        plane_normal: Vec3,
        plane_offset: f64,
    },
    CapsuleSphere {
        cap_a0: Vec3,
        cap_b0: Vec3,
        cap_a1: Vec3,
        cap_b1: Vec3,
        cap_r: f64,
        sph0: Vec3,
        sph1: Vec3,
        sph_r: f64,
        max_steps: usize,
    },
    CapsuleBox {
        cap_a0: Vec3,
        cap_b0: Vec3,
        cap_a1: Vec3,
        cap_b1: Vec3,
        cap_r: f64,
        bx0: Vec3,
        bq0: Quat,
        bx1: Vec3,
        bq1: Quat,
        half_ext: Vec3,
        max_steps: usize,
    },
    SphereTriangle {
        x0: Vec3,
        x1: Vec3,
        radius: f64,
        a: Vec3,
        b: Vec3,
        c: Vec3,
    },
}

#[inline]
fn is_finite_vec3(v: Vec3) -> bool {
    v.0[0].is_finite() && v.0[1].is_finite() && v.0[2].is_finite()
}

#[inline]
fn safe_dir3(v: Vec3, fallback: Vec3) -> Vec3 {
    let n2 = v.norm_sq();
    if n2.is_finite() && n2 > CCD_TOI_EPS_PIVOT {
        return v * (1.0 / n2.sqrt());
    }
    let fn2 = fallback.norm_sq();
    if fn2.is_finite() && fn2 > CCD_TOI_EPS_PIVOT {
        return fallback * (1.0 / fn2.sqrt());
    }
    Vec3::EZ
}

#[inline]
fn safe_unit_quat(q: Quat) -> Quat {
    let n2 = q.dot(q);
    if !n2.is_finite() || n2 <= CCD_TOI_EPS_PIVOT {
        Quat::IDENTITY
    } else {
        quat_mul_scalar(q, 1.0 / n2.sqrt())
    }
}

#[inline]
fn quat_mul_scalar(q: Quat, s: f64) -> Quat {
    Quat([q.0[0] * s, q.0[1] * s, q.0[2] * s, q.0[3] * s])
}

#[inline]
fn quat_step_left(q0: Quat, omega: Vec3, t: f64) -> Quat {
    Quat::exp(omega * t).mul(q0).normalized()
}

#[inline]
fn normalize_plane(normal: Vec3, offset: f64) -> Option<(Vec3, f64)> {
    if !is_finite_vec3(normal) || !offset.is_finite() {
        return None;
    }
    let n2 = normal.norm_sq();
    if n2 <= CCD_TOI_EPS_PIVOT {
        return None;
    }
    let inv = 1.0 / n2.sqrt();
    Some((normal * inv, offset * inv))
}

#[inline]
fn slab_aabb(
    x0: Vec3,
    d: Vec3,
    bmin: Vec3,
    bmax: Vec3,
    pad: f64,
    t_min: f64,
    t_max: f64,
) -> Option<(f64, f64)> {
    let mut lo = t_min;
    let mut hi = t_max;
    if lo > hi {
        return None;
    }
    for a in 0..3 {
        let amin = bmin.0[a] - pad;
        let amax = bmax.0[a] + pad;
        if d.0[a].abs() <= CCD_TOI_EPS_PIVOT {
            if x0.0[a] < amin || x0.0[a] > amax {
                return None;
            }
        } else {
            let inv = 1.0 / d.0[a];
            let t0 = (amin - x0.0[a]) * inv;
            let t1 = (amax - x0.0[a]) * inv;
            let (t_near, t_far) = if t0 < t1 { (t0, t1) } else { (t1, t0) };
            if t_near > lo {
                lo = t_near;
            }
            if t_far < hi {
                hi = t_far;
            }
            if lo > hi {
                return None;
            }
        }
    }
    Some((lo, hi))
}

/// Local-frame AABB signed distance `(phi, outward_normal)` matching `sdf_box` in `ccd_gpu.py`.
#[inline]
fn sdf_box_local(p: Vec3, h: Vec3) -> (f64, Vec3) {
    let qx = p.0[0].abs() - h.0[0];
    let qy = p.0[1].abs() - h.0[1];
    let qz = p.0[2].abs() - h.0[2];
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    let oz = qz.max(0.0);
    let out_d = (ox * ox + oy * oy + oz * oz).sqrt();
    let in_d = qx.max(qy.max(qz)).min(0.0);
    let phi = out_d + in_d;

    let sx = if p.0[0] >= 0.0 { 1.0 } else { -1.0 };
    let sy = if p.0[1] >= 0.0 { 1.0 } else { -1.0 };
    let sz = if p.0[2] >= 0.0 { 1.0 } else { -1.0 };

    let n = if out_d > 1.0e-12 {
        let inv = 1.0 / out_d;
        Vec3::new(sx * ox * inv, sy * oy * inv, sz * oz * inv)
    } else if qx >= qy && qx >= qz {
        Vec3::new(sx, 0.0, 0.0)
    } else if qy >= qz {
        Vec3::new(0.0, sy, 0.0)
    } else {
        Vec3::new(0.0, 0.0, sz)
    };
    (phi, n)
}

/// Exact closest-point query on triangle `(a, b, c)` matching `ccd_closest_pt_tri` in `ccd_gpu.py`.
#[inline]
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let den = d1 - d3;
        let v = if den > CCD_TOI_EPS_PIVOT { d1 / den } else { 0.0 };
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let den = d2 - d6;
        let w = if den > CCD_TOI_EPS_PIVOT { d2 / den } else { 0.0 };
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let den = (d4 - d3) + (d5 - d6);
        let w = if den > CCD_TOI_EPS_PIVOT {
            (d4 - d3) / den
        } else {
            0.0
        };
        return b + (c - b) * w;
    }
    let sum = va + vb + vc;
    let inv = if sum > CCD_TOI_EPS_PIVOT {
        1.0 / sum
    } else {
        0.0
    };
    a + ab * (vb * inv) + ac * (vc * inv)
}

/// Exact distance from point `p` to segment `[a, b]`, returning `(closest_pt, u, dist)`.
#[inline]
fn closest_point_on_segment(p: Vec3, a: Vec3, b: Vec3) -> (Vec3, f64, f64) {
    let ab = b - a;
    let l2 = ab.norm_sq();
    let u = if l2 > CCD_TOI_EPS_PIVOT {
        ((p - a).dot(ab) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let q = a + ab * u;
    let d = (p - q).norm();
    (q, u, d)
}

/// Exact minimum signed distance between segment `[a, b]` and axis-aligned box `[-h, +h]`.
///
/// Uses the exact face-plane breakpoint partition (`u` where `a_k + u d_k = ±h_k`) so every
/// exterior sub-interval has a single smooth quadratic squared distance `A u^2 + 2 B u + C`.
/// Interior overlapping sub-intervals are sampled densely at breakpoints and symmetry axes.
/// Returns `(phi, u_best, p_loc_best, n_loc_best)`.
fn segment_box_sdf_local(a: Vec3, b: Vec3, h: Vec3) -> (f64, f64, Vec3, Vec3) {
    let d = b - a;
    if d.norm_sq() <= CCD_TOI_EPS_PIVOT {
        let (phi, n) = sdf_box_local(a, h);
        return (phi, 0.0, a, n);
    }

    let mut us = [0.0_f64; 8];
    us[0] = 0.0;
    us[1] = 1.0;
    let mut n_u: usize = 2;

    for k in 0..3 {
        if d.0[k].abs() > 1.0e-15 {
            let inv = 1.0 / d.0[k];
            for sgn in [-1.0_f64, 1.0_f64] {
                let u = (sgn * h.0[k] - a.0[k]) * inv;
                if u > 0.0 && u < 1.0 && n_u < us.len() {
                    us[n_u] = u;
                    n_u += 1;
                }
            }
        }
    }

    // Insertion sort on tiny stack array (max 8 entries).
    for i in 1..n_u {
        let key = us[i];
        let mut j = i;
        while j > 0 && us[j - 1] > key {
            us[j] = us[j - 1];
            j -= 1;
        }
        us[j] = key;
    }

    let mut best_phi = f64::INFINITY;
    let mut best_u = 0.0;
    let mut best_p = a;
    let mut best_n = Vec3::EZ;

    let mut consider = |u: f64| {
        let p = a + d * u;
        let (phi, n) = sdf_box_local(p, h);
        if phi < best_phi {
            best_phi = phi;
            best_u = u;
            best_p = p;
            best_n = n;
        }
    };

    for i in 0..(n_u - 1) {
        let u0 = us[i];
        let u1 = us[i + 1];
        if u1 - u0 <= 1.0e-15 {
            consider(0.5 * (u0 + u1));
            continue;
        }
        let um = 0.5 * (u0 + u1);
        let pm = a + d * um;
        let mut aq = 0.0_f64;
        let mut bq = 0.0_f64;
        let mut outside_any = false;

        for k in 0..3 {
            if pm.0[k] > h.0[k] {
                outside_any = true;
                aq += d.0[k] * d.0[k];
                bq += (a.0[k] - h.0[k]) * d.0[k];
            } else if pm.0[k] < -h.0[k] {
                outside_any = true;
                aq += d.0[k] * d.0[k];
                bq += (a.0[k] + h.0[k]) * d.0[k];
            }
        }

        consider(u0);
        consider(u1);
        if outside_any {
            let u_star = if aq > 1.0e-30 {
                (-bq / aq).clamp(u0, u1)
            } else {
                um
            };
            consider(u_star);
        } else {
            // Segment passes inside box on [u0, u1]; sample midpoint and zero-crossings for deepest point.
            consider(um);
            for k in 0..3 {
                if d.0[k].abs() > 1.0e-15 {
                    let uz = (-a.0[k] / d.0[k]).clamp(u0, u1);
                    consider(uz);
                }
            }
            // Check pairwise |p_j| = |p_k| ridge intersections where interior SDF peaks in depth.
            for j in 0..3 {
                for k in (j + 1)..3 {
                    for sgn in [-1.0_f64, 1.0_f64] {
                        let denom = d.0[j] - sgn * d.0[k];
                        if denom.abs() > 1.0e-15 {
                            let num = sgn * a.0[k] - a.0[j];
                            let ur = num / denom;
                            if ur > u0 && ur < u1 {
                                consider(ur);
                            }
                        }
                    }
                }
            }
        }
    }

    (best_phi, best_u, best_p, best_n)
}

/// Exact closed-form TOI for a linearly moving sphere against a half-space plane
/// defined by `dot(plane_normal, x) = plane_offset` (solid side: `dot(n, x) <= d`).
pub fn swept_sphere_plane(
    a0: Vec3,
    a1: Vec3,
    radius: f64,
    plane_normal: Vec3,
    plane_offset: f64,
) -> SweptCcdResult {
    if !is_finite_vec3(a0) || !is_finite_vec3(a1) || !radius.is_finite() {
        return SweptCcdResult::miss();
    }
    let Some((n, d)) = normalize_plane(plane_normal, plane_offset) else {
        return SweptCcdResult::miss();
    };
    let r = radius.max(0.0);
    let phi0 = n.dot(a0) - d;
    let f0 = phi0 - r;
    if f0 <= 0.0 {
        return SweptCcdResult {
            hit: true,
            toi: 0.0,
            point: a0 - n * phi0,
            normal: n,
        };
    }
    let disp = a1 - a0;
    let vn = n.dot(disp);
    if vn < -CCD_TOI_EPS_PIVOT {
        let t = f0 / (-vn);
        if (0.0..=1.0).contains(&t) {
            let p_hit = a0 + disp * t - n * r;
            return SweptCcdResult {
                hit: true,
                toi: t,
                point: p_hit,
                normal: n,
            };
        }
    }
    SweptCcdResult::miss()
}

/// Exact closed-form analytical quadratic TOI for two linearly moving spheres
/// (matches `ccd_sphere_pair_core` in `ccd_gpu.py`, `< 1e-15` residual).
pub fn swept_sphere_sphere(
    a0: Vec3,
    a1: Vec3,
    ra: f64,
    b0: Vec3,
    b1: Vec3,
    rb: f64,
) -> SweptCcdResult {
    if !is_finite_vec3(a0)
        || !is_finite_vec3(a1)
        || !is_finite_vec3(b0)
        || !is_finite_vec3(b1)
        || !ra.is_finite()
        || !rb.is_finite()
    {
        return SweptCcdResult::miss();
    }

    let va = a1 - a0;
    let vb = b1 - b0;
    let p = a0 - b0;
    let v = va - vb;
    let r_sum = (ra + rb).max(0.0);
    let p2 = p.norm_sq();
    let r2 = r_sum * r_sum;
    let c = p2 - r2;

    if c <= 0.0 {
        let n = safe_dir3(p, -v);
        let pa_s = a0 - n * ra;
        let pb_s = b0 + n * rb;
        return SweptCcdResult {
            hit: true,
            toi: 0.0,
            point: (pa_s + pb_s) * 0.5,
            normal: n,
        };
    }

    let a_q = v.norm_sq();
    let b_q = p.dot(v);
    if a_q <= CCD_TOI_EPS_PIVOT || b_q >= 0.0 {
        return SweptCcdResult::miss();
    }

    // Closest-approach residual avoids catastrophic cancellation for large |p|.
    let t_ca = -b_q / a_q;
    let p_ca = p + v * t_ca;
    let mut disc = a_q * (r2 - p_ca.norm_sq());
    if disc < 0.0 {
        let d_raw = b_q * b_q - a_q * c;
        if d_raw < 0.0 {
            return SweptCcdResult::miss();
        }
        disc = d_raw;
    }

    let q_cit = -b_q + disc.max(0.0).sqrt();
    let mut t_hit = if q_cit > CCD_TOI_EPS_PIVOT {
        c / q_cit
    } else {
        t_ca
    };
    if t_hit < 0.0 {
        t_hit = 0.0;
    }
    if t_hit > 1.0 {
        return SweptCcdResult::miss();
    }

    // Safeguarded Newton polish (1 step hits machine precision).
    let r_vec = p + v * t_hit;
    let f_val = r_vec.norm_sq() - r2;
    let df_val = 2.0 * r_vec.dot(v);
    if df_val < -CCD_TOI_EPS_PIVOT {
        let t_new = (t_hit - f_val / df_val).clamp(0.0, 1.0);
        let r_new = p + v * t_new;
        if (r_new.norm_sq() - r2).abs() <= f_val.abs() {
            t_hit = t_new;
        }
    }

    let ah = a0 + va * t_hit;
    let bh = b0 + vb * t_hit;
    let n = safe_dir3(ah - bh, -v);
    SweptCcdResult {
        hit: true,
        toi: t_hit,
        point: bh + n * rb,
        normal: n,
    }
}

/// Swept sphere vs linearly translating & rotating oriented box (OBB)
/// (matches `ccd_sphere_box_core` in `ccd_gpu.py`: bounding-sphere culling,
/// Mirtich/Redon angular Lipschitz bound, Keinert over-relaxation, and bisection polish).
#[allow(clippy::too_many_arguments)]
pub fn swept_sphere_box(
    s0: Vec3,
    s1: Vec3,
    r_sph: f64,
    bx0: Vec3,
    bq0: Quat,
    bx1: Vec3,
    bq1: Quat,
    half_ext: Vec3,
    max_steps: usize,
) -> SweptCcdResult {
    if !is_finite_vec3(s0)
        || !is_finite_vec3(s1)
        || !is_finite_vec3(bx0)
        || !is_finite_vec3(bx1)
        || !is_finite_vec3(half_ext)
        || !r_sph.is_finite()
    {
        return SweptCcdResult::miss();
    }

    let r_pos = r_sph.max(0.0);
    let h_ext = Vec3::new(
        half_ext.0[0].max(0.0),
        half_ext.0[1].max(0.0),
        half_ext.0[2].max(0.0),
    );
    let vs = s1 - s0;
    let vb = bx1 - bx0;
    let q0 = safe_unit_quat(bq0);
    let mut q1 = safe_unit_quat(bq1);
    if q0.dot(q1) < 0.0 {
        q1 = quat_mul_scalar(q1, -1.0);
    }
    let omega = q1.mul(q0.conj()).log();

    let eval_at = |t: f64| -> (f64, Vec3, Vec3) {
        let sw = s0 + vs * t;
        let bw = bx0 + vb * t;
        let qt = quat_step_left(q0, omega, t);
        let p_loc = qt.inv_rotate(sw - bw);
        let (phi, n_loc) = sdf_box_local(p_loc, h_ext);
        let nw = qt.rotate(n_loc);
        (phi, sw, nw)
    };

    // 1. Check initial penetration at t = 0.
    let (mut phi, mut sw, mut nw) = eval_at(0.0);
    let mut f = phi - r_pos;
    if f <= 0.0 {
        return SweptCcdResult {
            hit: true,
            toi: 0.0,
            point: sw - nw * phi,
            normal: nw,
        };
    }

    // 2. Bounding-sphere quadratic interval culling on [0, 1].
    let r_corner = h_ext.norm();
    let r_bound = r_corner + r_pos + 1.0e-5;
    let p_rel = s0 - bx0;
    let v_rel = vs - vb;
    let a_q = v_rel.norm_sq();
    let b_q = p_rel.dot(v_rel);
    let c_q = p_rel.norm_sq() - r_bound * r_bound;

    let mut t_lo = 0.0_f64;
    let mut t_hi = 1.0_f64;
    if c_q > 0.0 {
        if a_q <= CCD_TOI_EPS_PIVOT || b_q >= 0.0 {
            return SweptCcdResult::miss();
        }
        let t_ca = -b_q / a_q;
        let p_ca = p_rel + v_rel * t_ca;
        let disc = a_q * (r_bound * r_bound - p_ca.norm_sq());
        if disc < 0.0 {
            return SweptCcdResult::miss();
        }
        let sq = disc.sqrt();
        let q_c = -b_q + sq;
        let t_ent = if q_c > CCD_TOI_EPS_PIVOT {
            c_q / q_c
        } else {
            t_ca
        };
        let t_ext = (-b_q + sq) / a_q;
        if t_ent > 1.0 || t_ext < 0.0 {
            return SweptCcdResult::miss();
        }
        t_lo = t_ent.max(0.0);
        t_hi = t_ext.min(1.0);
    } else if a_q > CCD_TOI_EPS_PIVOT {
        let disc = b_q * b_q - a_q * c_q;
        if disc >= 0.0 {
            t_hi = ((-b_q + disc.sqrt()) / a_q).min(1.0);
        }
    }

    let mut t = t_lo;
    if t > 0.0 {
        (phi, sw, nw) = eval_at(t);
        f = phi - r_pos;
        if f <= 0.0 {
            return SweptCcdResult {
                hit: true,
                toi: t,
                point: sw - nw * phi,
                normal: nw,
            };
        }
    }

    // 3. Mirtich/Redon Lipschitz bound + Keinert empty-interval over-relaxation + bisection.
    let d_lin = a_q.sqrt();
    let d_ang = omega.norm();
    let lip = d_lin + d_ang * r_corner;
    if lip <= CCD_TOI_EPS_PIVOT {
        return SweptCcdResult::miss();
    }

    let is_static_rot = d_ang <= 1.0e-12;
    let mut omega_rel = if is_static_rot { 1.0 } else { 1.6 };
    let steps = if max_steps > 0 {
        max_steps
    } else {
        CCD_TOI_DEFAULT_MAX_STEPS
    };

    let bisect = |mut lo: f64, mut hi: f64, mut phi_hi: f64, mut sw_hi: Vec3, mut nw_hi: Vec3| {
        for _ in 0..CCD_TOI_BISECT_ITERS {
            if (hi - lo) <= CCD_TOI_BISECT_TOL {
                break;
            }
            let mid = 0.5 * (lo + hi);
            let (phi_m, sw_m, nw_m) = eval_at(mid);
            if phi_m - r_pos <= 0.0 {
                hi = mid;
                phi_hi = phi_m;
                sw_hi = sw_m;
                nw_hi = nw_m;
            } else {
                lo = mid;
            }
        }
        SweptCcdResult {
            hit: true,
            toi: hi,
            point: sw_hi - nw_hi * phi_hi,
            normal: nw_hi,
        }
    };

    for _ in 0..steps {
        if f <= CCD_TOI_HIT_EPS {
            let dn = v_rel.dot(nw);
            let rate = if is_static_rot && dn < -CCD_TOI_EPS_PIVOT {
                -dn
            } else {
                lip
            };
            let dt_probe = (1.05 * f.max(0.0) / rate.max(CCD_TOI_EPS_PIVOT))
                .max(CCD_TOI_HIT_EPS / lip.max(1.0));
            let t_probe = (t + dt_probe).min(t_hi);
            if t_probe > t {
                let (phi_p, sw_p, nw_p) = eval_at(t_probe);
                if phi_p - r_pos <= 0.0 {
                    return bisect(t, t_probe, phi_p, sw_p, nw_p);
                }
            }
            if t == t_lo && dn > 0.0 {
                if t_probe >= t_hi {
                    break;
                }
                t = t_probe;
                (phi, sw, nw) = eval_at(t);
                f = phi - r_pos;
                continue;
            }
            if is_static_rot && dn > 1.0e-6 * d_lin.max(1.0) {
                return SweptCcdResult::miss();
            }
            return SweptCcdResult {
                hit: true,
                toi: t,
                point: sw - nw * phi,
                normal: nw,
            };
        }

        let rate = if is_static_rot {
            let dn = v_rel.dot(nw);
            if dn >= 0.0 {
                return SweptCcdResult::miss(); // Convex early exit.
            }
            -dn
        } else {
            lip
        };
        let safe_dt = 0.98 * f / rate;
        let mut overrelaxed = omega_rel > 1.0;
        let mut cand_dt = if overrelaxed {
            omega_rel * safe_dt
        } else {
            safe_dt
        };
        let mut t_next = t + cand_dt;
        let mut clamped = false;
        if t_next >= t_hi {
            t_next = t_hi;
            cand_dt = t_next - t;
            clamped = true;
            overrelaxed = false;
        }
        if cand_dt <= 0.0 {
            break;
        }

        let (mut phi_n, mut sw_n, mut nw_n) = eval_at(t_next);
        let mut f_n = phi_n - r_pos;

        if overrelaxed && (f_n <= 0.0 || (f + f_n) < 1.001 * lip * cand_dt) {
            omega_rel = 1.0;
            t_next = t + safe_dt;
            clamped = false;
            if t_next >= t_hi {
                t_next = t_hi;
                clamped = true;
            }
            (phi_n, sw_n, nw_n) = eval_at(t_next);
            f_n = phi_n - r_pos;
        }

        if f_n <= 0.0 {
            return bisect(t, t_next, phi_n, sw_n, nw_n);
        }

        t = t_next;
        phi = phi_n;
        sw = sw_n;
        nw = nw_n;
        f = f_n;
        if clamped {
            break;
        }
    }

    SweptCcdResult::miss()
}

/// Exact closed-form TOI for a linearly swept capsule `(a0..b0) -> (a1..b1)` against a half-space plane.
///
/// Since the plane is a half-space and a capsule is the Minkowski sum of a line segment and a sphere,
/// the minimum distance over `u in [0, 1]` occurs strictly at one of the two endpoints (or both simultaneously).
pub fn swept_capsule_plane(
    a0: Vec3,
    b0: Vec3,
    a1: Vec3,
    b1: Vec3,
    radius: f64,
    plane_normal: Vec3,
    plane_offset: f64,
) -> SweptCcdResult {
    let ha = swept_sphere_plane(a0, a1, radius, plane_normal, plane_offset);
    let hb = swept_sphere_plane(b0, b1, radius, plane_normal, plane_offset);
    match (ha.hit, hb.hit) {
        (false, false) => SweptCcdResult::miss(),
        (true, false) => ha,
        (false, true) => hb,
        (true, true) => {
            if (ha.toi - hb.toi).abs() <= 1.0e-14 {
                if ha.toi == 0.0 {
                    // Pick deeper initial penetration endpoint (or midpoint if equal).
                    if let Some((n, d)) = normalize_plane(plane_normal, plane_offset) {
                        let pa = n.dot(a0) - d;
                        let pb = n.dot(b0) - d;
                        if (pa - pb).abs() <= 1.0e-14 {
                            return SweptCcdResult {
                                hit: true,
                                toi: 0.0,
                                point: (ha.point + hb.point) * 0.5,
                                normal: ha.normal,
                            };
                        } else if pa < pb {
                            return ha;
                        } else {
                            return hb;
                        }
                    }
                }
                SweptCcdResult {
                    hit: true,
                    toi: ha.toi,
                    point: (ha.point + hb.point) * 0.5,
                    normal: ha.normal,
                }
            } else if ha.toi < hb.toi {
                ha
            } else {
                hb
            }
        }
    }
}

/// Swept capsule `(cap_a0..cap_b0) -> (cap_a1..cap_b1)` vs linearly moving sphere `sph0 -> sph1`.
///
/// Exact convex advancement when the capsule translates purely; guaranteed Lipschitz conservative
/// advancement (`lip = max(||v_a||, ||v_b||)`) with bisection polish when the capsule rotates.
#[allow(clippy::too_many_arguments)]
pub fn swept_capsule_sphere(
    cap_a0: Vec3,
    cap_b0: Vec3,
    cap_a1: Vec3,
    cap_b1: Vec3,
    cap_r: f64,
    sph0: Vec3,
    sph1: Vec3,
    sph_r: f64,
    max_steps: usize,
) -> SweptCcdResult {
    if !is_finite_vec3(cap_a0)
        || !is_finite_vec3(cap_b0)
        || !is_finite_vec3(cap_a1)
        || !is_finite_vec3(cap_b1)
        || !is_finite_vec3(sph0)
        || !is_finite_vec3(sph1)
        || !cap_r.is_finite()
        || !sph_r.is_finite()
    {
        return SweptCcdResult::miss();
    }

    let r_cap = cap_r.max(0.0);
    let r_sph = sph_r.max(0.0);
    let r_sum = r_cap + r_sph;
    let va_abs = cap_a1 - cap_a0;
    let vb_abs = cap_b1 - cap_b0;
    let vs_abs = sph1 - sph0;
    let va_rel = va_abs - vs_abs;
    let vb_rel = vb_abs - vs_abs;

    let eval_at = |t: f64| -> (f64, Vec3, Vec3, f64) {
        let ca = cap_a0 + va_abs * t;
        let cb = cap_b0 + vb_abs * t;
        let sp = sph0 + vs_abs * t;
        let (q_seg, u, dist) = closest_point_on_segment(sp, ca, cb);
        let nv = -(va_rel * (1.0 - u) + vb_rel * u);
        let n = safe_dir3(q_seg - sp, nv);
        (dist, q_seg, n, u)
    };

    // 1. Initial overlap check at t = 0.
    let (mut dist, mut q_seg, mut n, mut u) = eval_at(0.0);
    let mut f = dist - r_sum;
    if f <= 0.0 {
        let sp0 = sph0;
        return SweptCcdResult {
            hit: true,
            toi: 0.0,
            point: sp0 + n * r_sph,
            normal: n,
        };
    }

    // 2. Bounding-sphere quadratic interval cull (capsule midpoint + half-length + radii).
    let c0 = (cap_a0 + cap_b0) * 0.5;
    let c1 = (cap_a1 + cap_b1) * 0.5;
    let half_len = 0.5 * (cap_b0 - cap_a0).norm().max((cap_b1 - cap_a1).norm());
    let r_bound = half_len + r_sum + 1.0e-5;
    let p_rel = c0 - sph0;
    let v_mid = (c1 - c0) - vs_abs;
    let a_q = v_mid.norm_sq();
    let b_q = p_rel.dot(v_mid);
    let c_q = p_rel.norm_sq() - r_bound * r_bound;

    let mut t_lo = 0.0_f64;
    let mut t_hi = 1.0_f64;
    if c_q > 0.0 {
        if a_q <= CCD_TOI_EPS_PIVOT || b_q >= 0.0 {
            return SweptCcdResult::miss();
        }
        let t_ca = -b_q / a_q;
        let p_ca = p_rel + v_mid * t_ca;
        let disc = a_q * (r_bound * r_bound - p_ca.norm_sq());
        if disc < 0.0 {
            return SweptCcdResult::miss();
        }
        let sq = disc.sqrt();
        let q_c = -b_q + sq;
        let t_ent = if q_c > CCD_TOI_EPS_PIVOT {
            c_q / q_c
        } else {
            t_ca
        };
        let t_ext = (-b_q + sq) / a_q;
        if t_ent > 1.0 || t_ext < 0.0 {
            return SweptCcdResult::miss();
        }
        t_lo = t_ent.max(0.0);
        t_hi = t_ext.min(1.0);
    }

    let mut t = t_lo;
    if t > 0.0 {
        (dist, q_seg, n, u) = eval_at(t);
        f = dist - r_sum;
        if f <= 0.0 {
            let sp = sph0 + vs_abs * t;
            return SweptCcdResult {
                hit: true,
                toi: t,
                point: sp + n * r_sph,
                normal: n,
            };
        }
    }

    let lip = va_rel.norm().max(vb_rel.norm());
    if lip <= CCD_TOI_EPS_PIVOT {
        return SweptCcdResult::miss();
    }
    let is_pure_trans = (va_rel - vb_rel).norm() <= 1.0e-12;
    let mut omega_rel = if is_pure_trans { 1.0 } else { 1.5 };
    let steps = if max_steps > 0 {
        max_steps
    } else {
        CCD_TOI_DEFAULT_MAX_STEPS
    };

    let bisect = |mut lo: f64, mut hi: f64, mut n_hi: Vec3| {
        for _ in 0..CCD_TOI_BISECT_ITERS {
            if (hi - lo) <= CCD_TOI_BISECT_TOL {
                break;
            }
            let mid = 0.5 * (lo + hi);
            let (dm, _, nm, _) = eval_at(mid);
            if dm - r_sum <= 0.0 {
                hi = mid;
                n_hi = nm;
            } else {
                lo = mid;
            }
        }
        let sp = sph0 + vs_abs * hi;
        SweptCcdResult {
            hit: true,
            toi: hi,
            point: sp + n_hi * r_sph,
            normal: n_hi,
        }
    };

    for _ in 0..steps {
        let v_rel_u = va_rel * (1.0 - u) + vb_rel * u;
        let dn = v_rel_u.dot(n);
        if f <= CCD_TOI_HIT_EPS {
            let rate = if is_pure_trans && dn < -CCD_TOI_EPS_PIVOT {
                -dn
            } else {
                lip
            };
            let dt_probe = (1.05 * f.max(0.0) / rate.max(CCD_TOI_EPS_PIVOT))
                .max(CCD_TOI_HIT_EPS / lip.max(1.0));
            let t_probe = (t + dt_probe).min(t_hi);
            if t_probe > t {
                let (dp, _, np, _) = eval_at(t_probe);
                if dp - r_sum <= 0.0 {
                    return bisect(t, t_probe, np);
                }
            }
            if t == t_lo && dn > 0.0 {
                if t_probe >= t_hi {
                    break;
                }
                t = t_probe;
                (dist, q_seg, n, u) = eval_at(t);
                f = dist - r_sum;
                continue;
            }
            if is_pure_trans && dn > 1.0e-6 * lip.max(1.0) {
                return SweptCcdResult::miss();
            }
            let _ = q_seg;
            let sp = sph0 + vs_abs * t;
            return SweptCcdResult {
                hit: true,
                toi: t,
                point: sp + n * r_sph,
                normal: n,
            };
        }

        let rate = if is_pure_trans {
            if dn >= 0.0 {
                return SweptCcdResult::miss();
            }
            -dn
        } else {
            lip
        };
        let safe_dt = 0.98 * f / rate;
        let mut overrelaxed = omega_rel > 1.0;
        let mut cand_dt = if overrelaxed {
            omega_rel * safe_dt
        } else {
            safe_dt
        };
        let mut t_next = t + cand_dt;
        let mut clamped = false;
        if t_next >= t_hi {
            t_next = t_hi;
            cand_dt = t_next - t;
            clamped = true;
            overrelaxed = false;
        }
        if cand_dt <= 0.0 {
            break;
        }

        let (mut dist_n, mut q_n, mut n_n, mut u_n) = eval_at(t_next);
        let mut f_n = dist_n - r_sum;

        if overrelaxed && (f_n <= 0.0 || (f + f_n) < 1.001 * lip * cand_dt) {
            omega_rel = 1.0;
            t_next = t + safe_dt;
            clamped = false;
            if t_next >= t_hi {
                t_next = t_hi;
                clamped = true;
            }
            (dist_n, q_n, n_n, u_n) = eval_at(t_next);
            f_n = dist_n - r_sum;
        }

        if f_n <= 0.0 {
            return bisect(t, t_next, n_n);
        }

        t = t_next;
        dist = dist_n;
        q_seg = q_n;
        n = n_n;
        u = u_n;
        f = f_n;
        if clamped {
            break;
        }
    }

    let _ = (dist, q_seg);
    SweptCcdResult::miss()
}

/// Swept capsule `(cap_a0..cap_b0) -> (cap_a1..cap_b1)` vs linearly translating & rotating OBB.
///
/// Uses exact piecewise-quadratic segment-to-AABB distance at every query time `t`,
/// conservative Lipschitz bound `max(||va-vb||, ||vb_end-vb||) + ||omega|| * r_corner`,
/// Keinert over-relaxation, and bisection polish (`tol = 1e-13`).
#[allow(clippy::too_many_arguments)]
pub fn swept_capsule_box(
    cap_a0: Vec3,
    cap_b0: Vec3,
    cap_a1: Vec3,
    cap_b1: Vec3,
    cap_r: f64,
    bx0: Vec3,
    bq0: Quat,
    bx1: Vec3,
    bq1: Quat,
    half_ext: Vec3,
    max_steps: usize,
) -> SweptCcdResult {
    if !is_finite_vec3(cap_a0)
        || !is_finite_vec3(cap_b0)
        || !is_finite_vec3(cap_a1)
        || !is_finite_vec3(cap_b1)
        || !is_finite_vec3(bx0)
        || !is_finite_vec3(bx1)
        || !is_finite_vec3(half_ext)
        || !cap_r.is_finite()
    {
        return SweptCcdResult::miss();
    }

    let r_pos = cap_r.max(0.0);
    let h_ext = Vec3::new(
        half_ext.0[0].max(0.0),
        half_ext.0[1].max(0.0),
        half_ext.0[2].max(0.0),
    );
    let va_abs = cap_a1 - cap_a0;
    let vb_abs = cap_b1 - cap_b0;
    let vbox = bx1 - bx0;
    let va_rel = va_abs - vbox;
    let vb_rel = vb_abs - vbox;

    let q0 = safe_unit_quat(bq0);
    let mut q1 = safe_unit_quat(bq1);
    if q0.dot(q1) < 0.0 {
        q1 = quat_mul_scalar(q1, -1.0);
    }
    let omega = q1.mul(q0.conj()).log();

    let eval_at = |t: f64| -> (f64, Vec3, Vec3, f64) {
        let ca = cap_a0 + va_abs * t;
        let cb = cap_b0 + vb_abs * t;
        let bw = bx0 + vbox * t;
        let qt = quat_step_left(q0, omega, t);
        let al = qt.inv_rotate(ca - bw);
        let bl = qt.inv_rotate(cb - bw);
        let (phi, u, p_loc, n_loc) = segment_box_sdf_local(al, bl, h_ext);
        let nw = qt.rotate(n_loc);
        let pt_w = bw + qt.rotate(p_loc - n_loc * phi);
        (phi, pt_w, nw, u)
    };

    // 1. Initial overlap check at t = 0.
    let (mut phi, mut pt_w, mut nw, mut u) = eval_at(0.0);
    let mut f = phi - r_pos;
    if f <= 0.0 {
        return SweptCcdResult {
            hit: true,
            toi: 0.0,
            point: pt_w,
            normal: nw,
        };
    }

    // 2. Bounding-sphere quadratic interval cull.
    let r_corner = h_ext.norm();
    let c0 = (cap_a0 + cap_b0) * 0.5;
    let c1 = (cap_a1 + cap_b1) * 0.5;
    let half_len = 0.5 * (cap_b0 - cap_a0).norm().max((cap_b1 - cap_a1).norm());
    let r_bound = r_corner + half_len + r_pos + 1.0e-5;
    let p_rel = c0 - bx0;
    let v_mid = (c1 - c0) - vbox;
    let a_q = v_mid.norm_sq();
    let b_q = p_rel.dot(v_mid);
    let c_q = p_rel.norm_sq() - r_bound * r_bound;

    let mut t_lo = 0.0_f64;
    let mut t_hi = 1.0_f64;
    if c_q > 0.0 {
        if a_q <= CCD_TOI_EPS_PIVOT || b_q >= 0.0 {
            return SweptCcdResult::miss();
        }
        let t_ca = -b_q / a_q;
        let p_ca = p_rel + v_mid * t_ca;
        let disc = a_q * (r_bound * r_bound - p_ca.norm_sq());
        if disc < 0.0 {
            return SweptCcdResult::miss();
        }
        let sq = disc.sqrt();
        let q_c = -b_q + sq;
        let t_ent = if q_c > CCD_TOI_EPS_PIVOT {
            c_q / q_c
        } else {
            t_ca
        };
        let t_ext = (-b_q + sq) / a_q;
        if t_ent > 1.0 || t_ext < 0.0 {
            return SweptCcdResult::miss();
        }
        t_lo = t_ent.max(0.0);
        t_hi = t_ext.min(1.0);
    }

    let mut t = t_lo;
    if t > 0.0 {
        (phi, pt_w, nw, u) = eval_at(t);
        f = phi - r_pos;
        if f <= 0.0 {
            return SweptCcdResult {
                hit: true,
                toi: t,
                point: pt_w,
                normal: nw,
            };
        }
    }

    // 3. Conservative Lipschitz advancement + Keinert over-relaxation + bisection.
    let d_lin = va_rel.norm().max(vb_rel.norm());
    let d_ang = omega.norm();
    let lip = d_lin + d_ang * r_corner;
    if lip <= CCD_TOI_EPS_PIVOT {
        return SweptCcdResult::miss();
    }

    let is_pure_trans = d_ang <= 1.0e-12 && (va_rel - vb_rel).norm() <= 1.0e-12;
    let mut omega_rel = if is_pure_trans { 1.0 } else { 1.5 };
    let steps = if max_steps > 0 {
        max_steps
    } else {
        CCD_TOI_DEFAULT_MAX_STEPS
    };

    let bisect = |mut lo: f64, mut hi: f64, mut pt_hi: Vec3, mut nw_hi: Vec3| {
        for _ in 0..CCD_TOI_BISECT_ITERS {
            if (hi - lo) <= CCD_TOI_BISECT_TOL {
                break;
            }
            let mid = 0.5 * (lo + hi);
            let (pm, ptm, nwm, _) = eval_at(mid);
            if pm - r_pos <= 0.0 {
                hi = mid;
                pt_hi = ptm;
                nw_hi = nwm;
            } else {
                lo = mid;
            }
        }
        SweptCcdResult {
            hit: true,
            toi: hi,
            point: pt_hi,
            normal: nw_hi,
        }
    };

    for _ in 0..steps {
        let v_rel_u = va_rel * (1.0 - u) + vb_rel * u;
        let dn = v_rel_u.dot(nw);
        if f <= CCD_TOI_HIT_EPS {
            let rate = if is_pure_trans && dn < -CCD_TOI_EPS_PIVOT {
                -dn
            } else {
                lip
            };
            let dt_probe = (1.05 * f.max(0.0) / rate.max(CCD_TOI_EPS_PIVOT))
                .max(CCD_TOI_HIT_EPS / lip.max(1.0));
            let t_probe = (t + dt_probe).min(t_hi);
            if t_probe > t {
                let (phi_p, pt_p, nw_p, _) = eval_at(t_probe);
                if phi_p - r_pos <= 0.0 {
                    return bisect(t, t_probe, pt_p, nw_p);
                }
            }
            if t == t_lo && dn > 0.0 {
                if t_probe >= t_hi {
                    break;
                }
                t = t_probe;
                (phi, pt_w, nw, u) = eval_at(t);
                f = phi - r_pos;
                continue;
            }
            if is_pure_trans && dn > 1.0e-6 * d_lin.max(1.0) {
                return SweptCcdResult::miss();
            }
            return SweptCcdResult {
                hit: true,
                toi: t,
                point: pt_w,
                normal: nw,
            };
        }

        let rate = if is_pure_trans {
            if dn >= 0.0 {
                return SweptCcdResult::miss();
            }
            -dn
        } else {
            lip
        };
        let safe_dt = 0.98 * f / rate;
        let mut overrelaxed = omega_rel > 1.0;
        let mut cand_dt = if overrelaxed {
            omega_rel * safe_dt
        } else {
            safe_dt
        };
        let mut t_next = t + cand_dt;
        let mut clamped = false;
        if t_next >= t_hi {
            t_next = t_hi;
            cand_dt = t_next - t;
            clamped = true;
            overrelaxed = false;
        }
        if cand_dt <= 0.0 {
            break;
        }

        let (mut phi_n, mut pt_n, mut nw_n, mut u_n) = eval_at(t_next);
        let mut f_n = phi_n - r_pos;

        if overrelaxed && (f_n <= 0.0 || (f + f_n) < 1.001 * lip * cand_dt) {
            omega_rel = 1.0;
            t_next = t + safe_dt;
            clamped = false;
            if t_next >= t_hi {
                t_next = t_hi;
                clamped = true;
            }
            (phi_n, pt_n, nw_n, u_n) = eval_at(t_next);
            f_n = phi_n - r_pos;
        }

        if f_n <= 0.0 {
            return bisect(t, t_next, pt_n, nw_n);
        }

        t = t_next;
        phi = phi_n;
        pt_w = pt_n;
        nw = nw_n;
        u = u_n;
        f = f_n;
        if clamped {
            break;
        }
    }

    let _ = phi;
    SweptCcdResult::miss()
}

/// Swept sphere vs static triangle `(a, b, c)` using convex Newton conservative advancement
/// and bisection polish (matches `ccd_sphere_tri_core` in `ccd_gpu.py`).
pub fn swept_sphere_triangle(
    x0: Vec3,
    x1: Vec3,
    r_sph: f64,
    a: Vec3,
    b: Vec3,
    c: Vec3,
) -> SweptCcdResult {
    if !is_finite_vec3(x0)
        || !is_finite_vec3(x1)
        || !is_finite_vec3(a)
        || !is_finite_vec3(b)
        || !is_finite_vec3(c)
        || !r_sph.is_finite()
    {
        return SweptCcdResult::miss();
    }
    let d = x1 - x0;
    let d_len = d.norm();
    let r_pos = r_sph.max(0.0);

    let mut fn_dir = safe_dir3((b - a).cross(c - a), -d);
    if d_len > 1.0e-12 && fn_dir.dot(d) > 0.0 {
        fn_dir = -fn_dir;
    }

    let tri_dist = |t: f64| -> (Vec3, Vec3, f64) {
        let p = x0 + d * t;
        let q = closest_point_on_triangle(p, a, b, c);
        let diff = p - q;
        (q, diff, diff.norm())
    };

    let (q0, diff0, dist0) = tri_dist(0.0);
    if dist0 <= r_pos {
        return SweptCcdResult {
            hit: true,
            toi: 0.0,
            point: q0,
            normal: safe_dir3(diff0, fn_dir),
        };
    }
    if d_len <= CCD_TOI_EPS_PIVOT {
        return SweptCcdResult::miss();
    }

    let tmin_b = Vec3::new(
        a.0[0].min(b.0[0].min(c.0[0])),
        a.0[1].min(b.0[1].min(c.0[1])),
        a.0[2].min(b.0[2].min(c.0[2])),
    );
    let tmax_b = Vec3::new(
        a.0[0].max(b.0[0].max(c.0[0])),
        a.0[1].max(b.0[1].max(c.0[1])),
        a.0[2].max(b.0[2].max(c.0[2])),
    );
    let Some((t_lo, t_hi)) = slab_aabb(x0, d, tmin_b, tmax_b, r_pos + 1.0e-5, 0.0, 1.0) else {
        return SweptCcdResult::miss();
    };

    let mut t = t_lo;
    let (mut q, mut diff, mut dist) = if t > 0.0 {
        let res = tri_dist(t);
        if res.2 <= r_pos {
            return SweptCcdResult {
                hit: true,
                toi: t,
                point: res.0,
                normal: safe_dir3(res.1, fn_dir),
            };
        }
        res
    } else {
        (q0, diff0, dist0)
    };

    let bisect = |mut lo: f64, mut hi: f64, mut q_hi: Vec3, mut d_hi: Vec3| {
        for _ in 0..CCD_TOI_BISECT_ITERS {
            if (hi - lo) <= CCD_TOI_BISECT_TOL {
                break;
            }
            let mid = 0.5 * (lo + hi);
            let (qm, dm, dist_m) = tri_dist(mid);
            if dist_m - r_pos <= 0.0 {
                hi = mid;
                q_hi = qm;
                d_hi = dm;
            } else {
                lo = mid;
            }
        }
        SweptCcdResult {
            hit: true,
            toi: hi,
            point: q_hi,
            normal: safe_dir3(d_hi, fn_dir),
        }
    };

    let mut f = dist - r_pos;
    for _ in 0..128 {
        let n_cur = safe_dir3(diff, fn_dir);
        let dn = d.dot(n_cur);
        if dn >= 0.0 {
            return SweptCcdResult::miss();
        }
        let neg_dn = -dn;

        if f <= CCD_TOI_HIT_EPS {
            let dt_probe = (1.05 * f.max(0.0) / neg_dn.max(1.0e-3 * d_len))
                .max(CCD_TOI_HIT_EPS / d_len.max(1.0));
            let t_probe = (t + dt_probe).min(t_hi);
            if t_probe > t {
                let (qp, dp, dist_p) = tri_dist(t_probe);
                if dist_p - r_pos <= 0.0 {
                    return bisect(t, t_probe, qp, dp);
                }
            }
            return SweptCcdResult {
                hit: true,
                toi: t,
                point: q,
                normal: n_cur,
            };
        }

        let dt_step = 0.999 * f / neg_dn;
        let mut t_next = t + dt_step;
        let mut clamped = false;
        if t_next >= t_hi {
            t_next = t_hi;
            clamped = true;
        }
        let (qn, diff_n, dist_n) = tri_dist(t_next);
        let fn_val = dist_n - r_pos;
        if fn_val <= 0.0 {
            return bisect(t, t_next, qn, diff_n);
        }
        if clamped {
            break;
        }
        t = t_next;
        q = qn;
        diff = diff_n;
        dist = dist_n;
        f = fn_val;
    }

    let _ = dist;
    SweptCcdResult::miss()
}

/// Dispatch a single [`CcdToiQuery`].
#[inline]
pub fn solve_ccd_query(query: &CcdToiQuery) -> SweptCcdResult {
    match *query {
        CcdToiQuery::SpherePlane {
            a0,
            a1,
            radius,
            plane_normal,
            plane_offset,
        } => swept_sphere_plane(a0, a1, radius, plane_normal, plane_offset),
        CcdToiQuery::SphereSphere {
            a0,
            a1,
            ra,
            b0,
            b1,
            rb,
        } => swept_sphere_sphere(a0, a1, ra, b0, b1, rb),
        CcdToiQuery::SphereBox {
            s0,
            s1,
            radius,
            bx0,
            bq0,
            bx1,
            bq1,
            half_ext,
            max_steps,
        } => swept_sphere_box(s0, s1, radius, bx0, bq0, bx1, bq1, half_ext, max_steps),
        CcdToiQuery::CapsulePlane {
            a0,
            b0,
            a1,
            b1,
            radius,
            plane_normal,
            plane_offset,
        } => swept_capsule_plane(a0, b0, a1, b1, radius, plane_normal, plane_offset),
        CcdToiQuery::CapsuleSphere {
            cap_a0,
            cap_b0,
            cap_a1,
            cap_b1,
            cap_r,
            sph0,
            sph1,
            sph_r,
            max_steps,
        } => swept_capsule_sphere(
            cap_a0, cap_b0, cap_a1, cap_b1, cap_r, sph0, sph1, sph_r, max_steps,
        ),
        CcdToiQuery::CapsuleBox {
            cap_a0,
            cap_b0,
            cap_a1,
            cap_b1,
            cap_r,
            bx0,
            bq0,
            bx1,
            bq1,
            half_ext,
            max_steps,
        } => swept_capsule_box(
            cap_a0, cap_b0, cap_a1, cap_b1, cap_r, bx0, bq0, bx1, bq1, half_ext, max_steps,
        ),
        CcdToiQuery::SphereTriangle {
            x0,
            x1,
            radius,
            a,
            b,
            c,
        } => swept_sphere_triangle(x0, x1, radius, a, b, c),
    }
}

/// Evaluate a batch of [`CcdToiQuery`] items in parallel across CPU cores.
///
/// Uses `std::thread::scope` for zero extra crate dependencies when `queries.len() >= 512`,
/// and runs directly on the calling thread for smaller batches.
pub fn solve_ccd_batch(queries: &[CcdToiQuery]) -> Vec<SweptCcdResult> {
    let n = queries.len();
    let mut out = vec![SweptCcdResult::miss(); n];
    if n == 0 {
        return out;
    }
    let n_threads = if n >= PARALLEL_BATCH_THRESHOLD {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(n / 64)
            .max(1)
    } else {
        1
    };
    if n_threads <= 1 {
        for (dst, q) in out.iter_mut().zip(queries.iter()) {
            *dst = solve_ccd_query(q);
        }
        return out;
    }

    let chunk = n.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (dst_chunk, q_chunk) in out.chunks_mut(chunk).zip(queries.chunks(chunk)) {
            s.spawn(move || {
                for (dst, q) in dst_chunk.iter_mut().zip(q_chunk.iter()) {
                    *dst = solve_ccd_query(q);
                }
            });
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_head_on_sphere_sphere_exact_toi() {
        let ra = 0.05;
        let rb = 0.07;
        let a0 = Vec3::new(-1.0, 0.0, 0.0);
        let a1 = Vec3::new(1.0, 0.0, 0.0);
        let b0 = Vec3::new(1.0, 0.0, 0.0);
        let b1 = Vec3::new(-1.0, 0.0, 0.0);
        let res = swept_sphere_sphere(a0, a1, ra, b0, b1, rb);
        let expected_t = (2.0 - (ra + rb)) / 4.0;
        assert!(res.hit);
        assert!(
            (res.toi - expected_t).abs() < 1.0e-12,
            "got {}, expected {}",
            res.toi,
            expected_t
        );
        assert!((res.normal.x() + 1.0).abs() < 1.0e-12);
        let dist = ((a0 + (a1 - a0) * res.toi) - (b0 + (b1 - b0) * res.toi)).norm();
        assert!((dist - (ra + rb)).abs() < 1.0e-12);

        // Grazing miss (lateral offset exceeds ra + rb by 1e-4 m).
        let miss = swept_sphere_sphere(
            Vec3::new(-1.0, ra + rb + 1.0e-4, 0.0),
            Vec3::new(1.0, ra + rb + 1.0e-4, 0.0),
            ra,
            b0,
            b1,
            rb,
        );
        assert!(!miss.hit && miss.toi == 1.0);

        // Initial overlap at t = 0.
        let ov = swept_sphere_sphere(Vec3::ZERO, Vec3::EX, 0.2, Vec3::new(0.1, 0.0, 0.0), Vec3::EX, 0.2);
        assert!(ov.hit && ov.toi == 0.0);
    }

    #[test]
    fn test_fast_bullet_sphere_plane_exact_toi() {
        // Bullet travels 10 m downward across z = 0 in one step (1000x its radius!).
        let r = 0.01;
        let a0 = Vec3::new(0.2, -0.3, 1.0);
        let a1 = Vec3::new(0.2, -0.3, -9.0);
        let res = swept_sphere_plane(a0, a1, r, Vec3::EZ, 0.0);
        let expected_t = (1.0 - r) / 10.0;
        assert!(res.hit);
        assert!(
            (res.toi - expected_t).abs() < 1.0e-12,
            "got {}, expected {}",
            res.toi,
            expected_t
        );
        assert!((res.point.z()).abs() < 1.0e-12);
        assert!((res.normal.z() - 1.0).abs() < 1.0e-12);

        // Non-unit tilted plane normal.
        let n_raw = Vec3::new(0.0, 3.0, 4.0);
        let res_t = swept_sphere_plane(
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::new(0.0, 0.0, -2.0),
            0.1,
            n_raw,
            0.0,
        );
        // Plane dot(n, x) = 0 with unit n = (0, 0.6, 0.8), phi0 = 1.6, vn = -3.2.
        let exp_t = (1.6 - 0.1) / 3.2;
        assert!(res_t.hit && (res_t.toi - exp_t).abs() < 1.0e-12);

        // Parallel / retreating miss.
        let miss = swept_sphere_plane(
            Vec3::new(0.0, 0.0, 0.5),
            Vec3::new(5.0, 0.0, 0.5),
            0.1,
            Vec3::EZ,
            0.0,
        );
        assert!(!miss.hit && miss.toi == 1.0);
    }

    #[test]
    fn test_oblique_capsule_plane_and_miss() {
        // Oblique capsule dropping and pitching so endpoint B hits z = 0 first.
        let r = 0.02;
        let a0 = Vec3::new(-0.3, 0.0, 0.80);
        let b0 = Vec3::new(0.3, 0.0, 0.50);
        let a1 = Vec3::new(-0.3, 0.0, -0.20);
        let b1 = Vec3::new(0.3, 0.0, -0.50);
        let res = swept_capsule_plane(a0, b0, a1, b1, r, Vec3::EZ, 0.0);
        let expected_t = (0.50 - r) / 1.00;
        assert!(res.hit);
        assert!(
            (res.toi - expected_t).abs() < 1.0e-12,
            "got {}, expected {}",
            res.toi,
            expected_t
        );
        assert!((res.point.x() - 0.3).abs() < 1.0e-12);
        assert!(res.point.z().abs() < 1.0e-12);

        // Grazing miss stopping 1e-6 above plane.
        let miss = swept_capsule_plane(
            Vec3::new(-0.3, 0.0, 0.50),
            Vec3::new(0.3, 0.0, 0.25),
            Vec3::new(-0.3, 0.0, r + 1.0e-6),
            Vec3::new(0.3, 0.0, r + 1.0e-6),
            r,
            Vec3::EZ,
            0.0,
        );
        assert!(!miss.hit && miss.toi == 1.0);
    }

    #[test]
    fn test_swept_sphere_box_static_and_rotating() {
        let h = Vec3::new(0.2, 0.1, 0.05);
        let r = 0.02;
        let s0 = Vec3::new(0.0, 0.0, 0.50);
        let s1 = Vec3::new(0.0, 0.0, -0.50);
        let res = swept_sphere_box(
            s0,
            s1,
            r,
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::ZERO,
            Quat::IDENTITY,
            h,
            256,
        );
        let expected_t = (0.50 - h.z() - r) / 1.0;
        assert!(res.hit);
        assert!(
            (res.toi - expected_t).abs() < 1.0e-10,
            "got {}, expected {}",
            res.toi,
            expected_t
        );

        // Rapidly rotating bar sweeping into a stationary sphere at (0.19, 0.04, 0.0).
        let q0 = Quat::IDENTITY;
        let q1 = Quat::from_axis_angle(Vec3::EZ, 1.2);
        let s_pos = Vec3::new(0.18, 0.14, 0.0);
        let rot_hit = swept_sphere_box(
            s_pos,
            s_pos,
            0.01,
            Vec3::ZERO,
            q0,
            Vec3::ZERO,
            q1,
            Vec3::new(0.25, 0.02, 0.05),
            256,
        );
        assert!(rot_hit.hit && rot_hit.toi > 0.0 && rot_hit.toi < 1.0);
        // Verify exact contact residual at rot_hit.toi.
        let omega = q1.mul(q0.conj()).log();
        let qt = quat_step_left(q0, omega, rot_hit.toi);
        let (phi_hit, _) = sdf_box_local(qt.inv_rotate(s_pos), Vec3::new(0.25, 0.02, 0.05));
        assert!((phi_hit - 0.01).abs() < 1.0e-9, "phi_hit - r = {}", phi_hit - 0.01);

        // Miss past the box corner.
        let miss = swept_sphere_box(
            Vec3::new(0.5, 0.0, 0.5),
            Vec3::new(0.5, 0.0, -0.5),
            r,
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::ZERO,
            Quat::IDENTITY,
            h,
            256,
        );
        assert!(!miss.hit && miss.toi == 1.0);
    }

    #[test]
    fn test_capsule_sphere_and_capsule_box_accuracy() {
        // Horizontal capsule falling directly onto a stationary sphere at origin.
        let cap_r = 0.02;
        let sph_r = 0.05;
        let cs = swept_capsule_sphere(
            Vec3::new(-0.3, 0.0, 0.5),
            Vec3::new(0.3, 0.0, 0.5),
            Vec3::new(-0.3, 0.0, -0.5),
            Vec3::new(0.3, 0.0, -0.5),
            cap_r,
            Vec3::ZERO,
            Vec3::ZERO,
            sph_r,
            256,
        );
        let expected_t = (0.5 - (cap_r + sph_r)) / 1.0;
        assert!(cs.hit && (cs.toi - expected_t).abs() < 1.0e-10);

        // Oblique capsule sweeping onto a rotating box.
        let q0 = Quat::IDENTITY;
        let q1 = Quat::from_axis_angle(Vec3::EZ, 0.6);
        let h = Vec3::new(0.2, 0.15, 0.05);
        let cb = swept_capsule_box(
            Vec3::new(-0.2, 0.0, 0.6),
            Vec3::new(0.2, 0.0, 0.3),
            Vec3::new(-0.2, 0.0, -0.4),
            Vec3::new(0.2, 0.0, -0.7),
            cap_r,
            Vec3::ZERO,
            q0,
            Vec3::ZERO,
            q1,
            h,
            256,
        );
        let exp_cb = (0.3 - h.z() - cap_r) / 1.0;
        assert!(
            cb.hit && (cb.toi - exp_cb).abs() < 1.0e-9,
            "cb got {}, expected {}",
            cb.toi,
            exp_cb
        );

        // Thin-box miss.
        let miss = swept_capsule_box(
            Vec3::new(1.0, 0.0, 0.5),
            Vec3::new(1.2, 0.0, 0.5),
            Vec3::new(1.0, 0.0, -0.5),
            Vec3::new(1.2, 0.0, -0.5),
            cap_r,
            Vec3::ZERO,
            q0,
            Vec3::ZERO,
            q1,
            h,
            256,
        );
        assert!(!miss.hit && miss.toi == 1.0);
    }

    #[test]
    fn test_swept_sphere_triangle_and_parallel_batch() {
        let tri_hit = swept_sphere_triangle(
            Vec3::new(0.1, 0.1, 1.0),
            Vec3::new(0.1, 0.1, -1.0),
            0.02,
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        );
        assert!(tri_hit.hit && (tri_hit.toi - 0.49).abs() < 1.0e-10);

        let mut queries = Vec::with_capacity(1024);
        for i in 0..1024 {
            let z0 = 0.2 + 0.001 * (i as f64);
            match i % 4 {
                0 => queries.push(CcdToiQuery::SpherePlane {
                    a0: Vec3::new(0.0, 0.0, z0),
                    a1: Vec3::new(0.0, 0.0, -0.5),
                    radius: 0.02,
                    plane_normal: Vec3::EZ,
                    plane_offset: 0.0,
                }),
                1 => queries.push(CcdToiQuery::SphereSphere {
                    a0: Vec3::new(-z0, 0.0, 0.0),
                    a1: Vec3::new(z0, 0.0, 0.0),
                    ra: 0.05,
                    b0: Vec3::new(z0, 0.0, 0.0),
                    b1: Vec3::new(-z0, 0.0, 0.0),
                    rb: 0.05,
                }),
                2 => queries.push(CcdToiQuery::CapsulePlane {
                    a0: Vec3::new(-0.1, 0.0, z0 + 0.2),
                    b0: Vec3::new(0.1, 0.0, z0),
                    a1: Vec3::new(-0.1, 0.0, -0.2),
                    b1: Vec3::new(0.1, 0.0, -0.4),
                    radius: 0.015,
                    plane_normal: Vec3::EZ,
                    plane_offset: 0.0,
                }),
                _ => queries.push(CcdToiQuery::SphereBox {
                    s0: Vec3::new(0.0, 0.0, z0),
                    s1: Vec3::new(0.0, 0.0, -0.4),
                    radius: 0.01,
                    bx0: Vec3::ZERO,
                    bq0: Quat::IDENTITY,
                    bx1: Vec3::ZERO,
                    bq1: Quat::IDENTITY,
                    half_ext: Vec3::new(0.1, 0.1, 0.05),
                    max_steps: 256,
                }),
            }
        }
        let batch = solve_ccd_batch(&queries);
        assert_eq!(batch.len(), queries.len());
        for (q, b) in queries.iter().zip(batch.iter()) {
            let s = solve_ccd_query(q);
            assert_eq!(s, *b);
        }
    }
}
