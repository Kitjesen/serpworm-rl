//! Pure-Rust FP64 analytical narrowphase collision detection and manifold generation.
//!
//! Direct CPU FP64 port of the analytical geometry kernels in
//! `flexgraph.collision.shapes` and `flexgraph.collision.narrowphase_gpu`:
//! - Shapes: [`NpShape::{Sphere, Box, Capsule, Cylinder, Plane}`] with local `Z` axis
//!   convention for `Capsule` and `Cylinder`.
//! - Exact analytical narrowphase across all shape pairs (`Sphere-Sphere`, `Sphere-Plane`,
//!   `Sphere-Box`, `Sphere-Capsule`, `Sphere-Cylinder`, `Capsule-Plane`, `Capsule-Capsule`,
//!   `Capsule-Box`, `Box-Plane`, `Box-Box` 15-axis SAT + Sutherland-Hodgman 4-point clipping,
//!   `Cylinder-Plane`), plus FP64 GJK+EPA fallback for `Capsule-Cylinder`, `Box-Cylinder`,
//!   and `Cylinder-Cylinder`.
//! - Parallel multi-pair batching ([`detect_manifolds_batch`]) using `std::thread::scope`
//!   and [`CollisionFilter`].
//!
//! # Conventions
//! - Manifold normals always point **from shape A toward shape B**. Swapping `(A, B)` negates
//!   all normals while preserving contact point locations and penetration depths.
//! - `penetration > 0` denotes overlap; `penetration in [-margin, 0]` denotes a speculative
//!   proximity contact within the requested detection `margin`.
//! - Non-finite poses, zero-length/degenerate dimensions, and `NaN` margins safely return
//!   an empty manifold without panicking.

#![allow(clippy::too_many_arguments)]

use crate::filter::{CollisionFilter, PairOverride};
use fg_math::{Mat3, Quat, Se3, Vec3};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Maximum number of contact points stored in an [`NpContactManifold`].
pub const NP_MAX_MANIFOLD_POINTS: usize = 4;

const NP_PARALLEL_THRESHOLD: usize = 256;
const NP_CYL_RIM_SAMPLES: usize = 12;
const NP_POLY_STACK: usize = 16;
const NP_EPA_MAX_VERTS: usize = 64;
const NP_EPA_MAX_FACES: usize = 128;
const NP_EPA_MAX_EDGES: usize = 128;

#[inline]
fn vec3_is_finite(v: Vec3) -> bool {
    v.x().is_finite() && v.y().is_finite() && v.z().is_finite()
}

#[inline]
fn quat_is_finite(q: Quat) -> bool {
    q.0[0].is_finite() && q.0[1].is_finite() && q.0[2].is_finite() && q.0[3].is_finite()
}

#[inline]
fn quat_to_mat3_fast(q: Quat) -> Mat3 {
    let [x, y, z, w] = q.0;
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

#[inline]
fn sanitize_rot_mat3(rot: Quat) -> Mat3 {
    // Normalize only when needed and avoid calling norm() twice (and avoid skew-matrix matmul).
    let n2 = rot.dot(rot);
    let q = if (n2 - 1.0).abs() <= 1e-12 {
        rot
    } else if n2 > 1e-24 {
        let inv = 1.0 / n2.sqrt();
        Quat::new(
            rot.0[0] * inv,
            rot.0[1] * inv,
            rot.0[2] * inv,
            rot.0[3] * inv,
        )
    } else {
        Quat::IDENTITY
    };
    quat_to_mat3_fast(q)
}

#[inline]
fn sanitize_pose(pose: Se3) -> Option<(Vec3, Mat3)> {
    if !vec3_is_finite(pose.pos) || !quat_is_finite(pose.rot) {
        return None;
    }
    Some((pose.pos, sanitize_rot_mat3(pose.rot)))
}

#[inline]
fn axis_vec(k: usize, s: f64) -> Vec3 {
    match k {
        0 => Vec3::new(s, 0.0, 0.0),
        1 => Vec3::new(0.0, s, 0.0),
        _ => Vec3::new(0.0, 0.0, s),
    }
}

#[inline]
fn inv_transform_point(p_origin: Vec3, r: Mat3, world_pt: Vec3) -> Vec3 {
    r.transpose().mul_vec(world_pt - p_origin)
}

#[inline]
fn transform_point(p_origin: Vec3, r: Mat3, local_pt: Vec3) -> Vec3 {
    p_origin + r.mul_vec(local_pt)
}

/// Analytical primitive collision shapes expressed in their own local frame.
///
/// Mirrors `flexgraph.collision.shapes` conventions:
/// - `Capsule` core segment lies along local `Z` from `-half_height` to `+half_height`.
/// - `Cylinder` axis lies along local `Z` from `-half_height` to `+half_height`.
/// - `Plane` satisfies `normal · x = offset` in local frame (`normal` pointing into free space).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum NpShape {
    /// Sphere centered at local origin with `radius > 0`.
    Sphere { radius: f64 },
    /// Axis-aligned box centered at local origin with strictly positive `half_extents`.
    Box { half_extents: Vec3 },
    /// Capsule along local `Z` with `radius > 0` and `half_height >= 0`.
    Capsule { radius: f64, half_height: f64 },
    /// Right circular cylinder along local `Z` with `radius > 0` and `half_height > 0`.
    Cylinder { radius: f64, half_height: f64 },
    /// Infinite half-space plane `normal · x = offset` in local frame.
    Plane { normal: Vec3, offset: f64 },
}

impl NpShape {
    /// Construct a sphere shape.
    #[inline]
    pub const fn sphere(radius: f64) -> Self {
        Self::Sphere { radius }
    }

    /// Construct a box shape from half-extents.
    #[inline]
    pub const fn box_shape(half_extents: Vec3) -> Self {
        Self::Box { half_extents }
    }

    /// Construct a capsule shape aligned with local `Z`.
    #[inline]
    pub const fn capsule(radius: f64, half_height: f64) -> Self {
        Self::Capsule {
            radius,
            half_height,
        }
    }

    /// Construct a cylinder shape aligned with local `Z`.
    #[inline]
    pub const fn cylinder(radius: f64, half_height: f64) -> Self {
        Self::Cylinder {
            radius,
            half_height,
        }
    }

    /// Construct a plane `normal · x = offset` (e.g. `NpShape::plane(Vec3::EZ, 0.0)` for `z = 0`).
    #[inline]
    pub const fn plane(normal: Vec3, offset: f64) -> Self {
        Self::Plane { normal, offset }
    }

    /// Returns `true` when all geometric parameters are finite and non-degenerate.
    pub fn is_valid(&self) -> bool {
        match *self {
            Self::Sphere { radius } => radius.is_finite() && radius > 0.0,
            Self::Box { half_extents: h } => {
                vec3_is_finite(h) && h.x() > 0.0 && h.y() > 0.0 && h.z() > 0.0
            }
            Self::Capsule {
                radius,
                half_height,
            } => radius.is_finite() && radius > 0.0 && half_height.is_finite() && half_height >= 0.0,
            Self::Cylinder {
                radius,
                half_height,
            } => radius.is_finite() && radius > 0.0 && half_height.is_finite() && half_height > 0.0,
            Self::Plane { normal, offset } => {
                vec3_is_finite(normal) && offset.is_finite() && normal.norm_sq() > 1e-24
            }
        }
    }

    /// Bounding sphere radius around the local origin (`None` for infinite `Plane`).
    #[inline]
    pub fn bounding_radius(&self) -> Option<f64> {
        match *self {
            Self::Sphere { radius } => Some(radius),
            Self::Box { half_extents } => Some(half_extents.norm()),
            Self::Capsule {
                radius,
                half_height,
            } => Some(radius + half_height),
            Self::Cylinder {
                radius,
                half_height,
            } => Some(radius.hypot(half_height)),
            Self::Plane { .. } => None,
        }
    }

    /// Exact support point in local frame along `direction` (matching `shapes.py`).
    pub fn support_local(&self, direction: Vec3) -> Vec3 {
        match *self {
            Self::Sphere { radius } => direction.normalized_or(Vec3::EZ) * radius,
            Self::Capsule {
                radius,
                half_height,
            } => {
                let z = if direction.z() >= 0.0 {
                    half_height
                } else {
                    -half_height
                };
                Vec3::new(0.0, 0.0, z) + direction.normalized_or(Vec3::ZERO) * radius
            }
            Self::Box { half_extents: h } => Vec3::new(
                if direction.x() >= 0.0 { h.x() } else { -h.x() },
                if direction.y() >= 0.0 { h.y() } else { -h.y() },
                if direction.z() >= 0.0 { h.z() } else { -h.z() },
            ),
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let rxy = direction.x().hypot(direction.y());
                let z = if direction.z() >= 0.0 {
                    half_height
                } else {
                    -half_height
                };
                if rxy > 1e-12 {
                    Vec3::new(radius * direction.x() / rxy, radius * direction.y() / rxy, z)
                } else {
                    Vec3::new(0.0, 0.0, z)
                }
            }
            Self::Plane { .. } => Vec3::ZERO,
        }
    }

    #[inline]
    fn round_radius(&self) -> f64 {
        match *self {
            Self::Sphere { radius }
            | Self::Capsule {
                radius,
                half_height: _,
            } => radius,
            _ => 0.0,
        }
    }

    #[inline]
    fn support_core_world(&self, p: Vec3, r: Mat3, dir_world: Vec3) -> Vec3 {
        let dl = r.transpose().mul_vec(dir_world);
        let core_l = match *self {
            Self::Sphere { .. } => Vec3::ZERO,
            Self::Capsule { half_height, .. } => Vec3::new(
                0.0,
                0.0,
                if dl.z() >= 0.0 {
                    half_height
                } else {
                    -half_height
                },
            ),
            Self::Box { half_extents: h } => Vec3::new(
                if dl.x() >= 0.0 { h.x() } else { -h.x() },
                if dl.y() >= 0.0 { h.y() } else { -h.y() },
                if dl.z() >= 0.0 { h.z() } else { -h.z() },
            ),
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let rxy = dl.x().hypot(dl.y());
                let z = if dl.z() >= 0.0 {
                    half_height
                } else {
                    -half_height
                };
                if rxy > 1e-12 {
                    Vec3::new(radius * dl.x() / rxy, radius * dl.y() / rxy, z)
                } else {
                    Vec3::new(0.0, 0.0, z)
                }
            }
            Self::Plane { .. } => Vec3::ZERO,
        };
        transform_point(p, r, core_l)
    }

    /// Exact uniform-density `(mass, inertia_3x3)` about the local origin (`None` for `Plane`).
    pub fn mass_properties(&self, density: f64) -> Option<(f64, Mat3)> {
        if !self.is_valid() || !density.is_finite() || density <= 0.0 {
            return None;
        }
        match *self {
            Self::Sphere { radius: r } => {
                let m = density * (4.0 / 3.0) * PI * r * r * r;
                let i = 0.4 * m * r * r;
                Some((m, Mat3::diag([i, i, i])))
            }
            Self::Capsule {
                radius: r,
                half_height,
            } => {
                let h = 2.0 * half_height;
                let m_cyl = density * PI * r * r * h;
                let m_hemi = density * (2.0 / 3.0) * PI * r * r * r;
                let m = m_cyl + 2.0 * m_hemi;
                let izz = 0.5 * m_cyl * r * r + 2.0 * m_hemi * 0.4 * r * r;
                let ixx = m_cyl * (3.0 * r * r + h * h) / 12.0
                    + 2.0 * m_hemi * (0.4 * r * r + 0.25 * h * h + 0.375 * h * r);
                Some((m, Mat3::diag([ixx, ixx, izz])))
            }
            Self::Box { half_extents: h } => {
                let (hx, hy, hz) = (h.x(), h.y(), h.z());
                let m = density * 8.0 * hx * hy * hz;
                Some((
                    m,
                    Mat3::diag([
                        m * (hy * hy + hz * hz) / 3.0,
                        m * (hx * hx + hz * hz) / 3.0,
                        m * (hx * hx + hy * hy) / 3.0,
                    ]),
                ))
            }
            Self::Cylinder {
                radius: r,
                half_height,
            } => {
                let h = 2.0 * half_height;
                let m = density * PI * r * r * h;
                let ixx = m * (3.0 * r * r + h * h) / 12.0;
                Some((m, Mat3::diag([ixx, ixx, 0.5 * m * r * r])))
            }
            Self::Plane { .. } => None,
        }
    }

    /// World-space AABB expanded by `pad` (`None` for infinite `Plane`).
    pub fn world_aabb(&self, pose: Se3, pad: f64) -> Option<(Vec3, Vec3)> {
        if !self.is_valid() || matches!(self, Self::Plane { .. }) {
            return None;
        }
        let (p, r) = sanitize_pose(pose)?;
        let pad_s = if pad.is_finite() { pad.max(0.0) } else { 0.0 };
        let rr = self.round_radius();
        let mut lo = Vec3::ZERO;
        let mut hi = Vec3::ZERO;
        for k in 0..3 {
            let d = axis_vec(k, 1.0);
            hi[k] = self.support_core_world(p, r, d)[k] + rr + pad_s;
            lo[k] = self.support_core_world(p, r, -d)[k] - rr - pad_s;
        }
        Some((lo, hi))
    }
}

/// A single contact point inside an [`NpContactManifold`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NpContactPoint {
    /// World-space contact point (midpoint between surface witness points on A and B).
    pub point: Vec3,
    /// Unit contact normal pointing **from shape A toward shape B**.
    pub normal: Vec3,
    /// Penetration depth (`> 0` overlap; `[-margin, 0]` speculative proximity).
    pub penetration: f64,
}

/// Contact manifold holding up to [`NP_MAX_MANIFOLD_POINTS`] (4) reduced contact points.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NpContactManifold {
    /// Valid entries occupy `points[0..count]`.
    pub points: [NpContactPoint; NP_MAX_MANIFOLD_POINTS],
    /// Number of active contact points (`0..=4`).
    pub count: usize,
}

impl NpContactManifold {
    /// Empty manifold with `count == 0`.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            points: [NpContactPoint {
                point: Vec3::ZERO,
                normal: Vec3::ZERO,
                penetration: 0.0,
            }; NP_MAX_MANIFOLD_POINTS],
            count: 0,
        }
    }

    /// Single-point manifold.
    #[inline]
    pub fn from_single(point: Vec3, normal: Vec3, penetration: f64) -> Self {
        let mut m = Self::empty();
        if vec3_is_finite(point) && vec3_is_finite(normal) && penetration.is_finite() {
            let n = normal.normalized_or(Vec3::EZ);
            m.points[0] = NpContactPoint {
                point,
                normal: n,
                penetration,
            };
            m.count = 1;
        }
        m
    }

    /// Push a contact point if capacity `< 4` and all fields are finite.
    #[inline]
    pub fn push(&mut self, pt: NpContactPoint) {
        if self.count < NP_MAX_MANIFOLD_POINTS
            && vec3_is_finite(pt.point)
            && vec3_is_finite(pt.normal)
            && pt.penetration.is_finite()
        {
            self.points[self.count] = pt;
            self.count += 1;
        }
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn as_slice(&self) -> &[NpContactPoint] {
        &self.points[..self.count]
    }

    /// Return the contact point with maximum penetration depth, if non-empty.
    pub fn deepest(&self) -> Option<&NpContactPoint> {
        self.as_slice().iter().max_by(|a, b| {
            a.penetration
                .partial_cmp(&b.penetration)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    }

    /// Swap A/B roles by negating every contact normal.
    #[inline]
    pub fn flipped(mut self) -> Self {
        for i in 0..self.count {
            self.points[i].normal = -self.points[i].normal;
        }
        self
    }
}

/// Pair descriptor for batched parallel narrowphase queries via [`detect_manifolds_batch`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NpQueryPair {
    pub body_a: u32,
    pub body_b: u32,
    pub shape_a: NpShape,
    pub pose_a: Se3,
    pub shape_b: NpShape,
    pub pose_b: Se3,
}

/// Output entry produced by [`detect_manifolds_batch`] for an active, non-filtered pair.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NpPairResult {
    pub body_a: u32,
    pub body_b: u32,
    pub manifold: NpContactManifold,
    pub override_params: Option<PairOverride>,
}

// ---------------------------------------------------------------------------
// Closest-point & manifold-reduction helpers
// ---------------------------------------------------------------------------

fn closest_pt_seg(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let den = ab.norm_sq();
    let t = if den > 1e-30 {
        ((p - a).dot(ab) / den).clamp(0.0, 1.0)
    } else {
        0.0
    };
    a + ab * t
}

fn closest_seg_seg(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (f64, f64, Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.norm_sq();
    let e = d2.norm_sq();
    let f = d2.dot(r);
    let eps = 1e-24;
    let (mut s, mut t);
    if a <= eps && e <= eps {
        s = 0.0;
        t = 0.0;
    } else if a <= eps {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(r);
        if e <= eps {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let bb = d1.dot(d2);
            let den = a * e - bb * bb;
            s = if den > 1e-18 * a * e {
                ((bb * f - c * e) / den).clamp(0.0, 1.0)
            } else {
                0.0
            };
            t = (bb * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((bb - c) / a).clamp(0.0, 1.0);
            }
        }
    }
    (s, t, p1 + d1 * s, p2 + d2 * t)
}

fn reduce_candidates_to_manifold(cands: &[NpContactPoint]) -> NpContactManifold {
    let mut m = NpContactManifold::empty();
    if cands.is_empty() {
        return m;
    }
    // Deduplicate nearly coincident points with parallel normals, keeping deepest.
    let mut scale_sq = 0.0_f64;
    for i in 1..cands.len() {
        scale_sq = scale_sq.max((cands[i].point - cands[0].point).norm_sq());
    }
    let dup_tol_sq = (1e-10 * scale_sq.max(1e-12)).max(1e-18);
    // Stack-allocated dedup buffer avoids heap allocation across all analytical narrowphase pairs.
    let mut dedup = [NpContactPoint::default(); NP_POLY_STACK];
    let mut cnt = 0usize;
    for &c in cands {
        if !vec3_is_finite(c.point) || !vec3_is_finite(c.normal) || !c.penetration.is_finite() {
            continue;
        }
        let mut merged = false;
        for d in &mut dedup[..cnt] {
            if (c.point - d.point).norm_sq() < dup_tol_sq && c.normal.dot(d.normal) > 0.999 {
                if c.penetration > d.penetration {
                    *d = c;
                }
                merged = true;
                break;
            }
        }
        if !merged && cnt < NP_POLY_STACK {
            dedup[cnt] = c;
            cnt += 1;
        }
    }
    if cnt <= NP_MAX_MANIFOLD_POINTS {
        for &pt in &dedup[..cnt] {
            m.push(pt);
        }
        return m;
    }

    // 1. Deepest point
    let mut i0 = 0usize;
    for i in 1..cnt {
        if dedup[i].penetration > dedup[i0].penetration {
            i0 = i;
        }
    }
    m.push(dedup[i0]);

    // 2. Farthest point from i0
    let mut i1 = None;
    let mut best_d2 = 1e-24;
    for i in 0..cnt {
        let d2 = (dedup[i].point - dedup[i0].point).norm_sq();
        if d2 > best_d2 {
            best_d2 = d2;
            i1 = Some(i);
        }
    }
    let Some(i1) = i1 else {
        return m;
    };
    m.push(dedup[i1]);

    // 3. Point maximizing triangle area with (i0, i1)
    let e01 = dedup[i1].point - dedup[i0].point;
    let mut i2 = None;
    let mut best_a2 = 1e-20 * best_d2 * best_d2;
    for i in 0..cnt {
        let a2 = e01.cross(dedup[i].point - dedup[i0].point).norm_sq();
        if a2 > best_a2 {
            best_a2 = a2;
            i2 = Some(i);
        }
    }
    let Some(i2) = i2 else {
        return m;
    };
    m.push(dedup[i2]);

    // 4. Point maximizing outward quad area relative to triangle (i0, i1, i2)
    let nt = e01
        .cross(dedup[i2].point - dedup[i0].point)
        .normalized_or(Vec3::EZ);
    let mut i3 = None;
    let mut best_sc = 1e-12 * best_d2;
    for i in 0..cnt {
        if i == i0 || i == i1 || i == i2 {
            continue;
        }
        let pi = dedup[i].point;
        let s01 = (dedup[i1].point - dedup[i0].point)
            .cross(pi - dedup[i0].point)
            .dot(nt);
        let s12 = (dedup[i2].point - dedup[i1].point)
            .cross(pi - dedup[i1].point)
            .dot(nt);
        let s20 = (dedup[i0].point - dedup[i2].point)
            .cross(pi - dedup[i2].point)
            .dot(nt);
        let sc = -s01.min(s12).min(s20);
        if sc > best_sc {
            best_sc = sc;
            i3 = Some(i);
        }
    }
    if let Some(i3) = i3 {
        m.push(dedup[i3]);
    }
    m
}

// ---------------------------------------------------------------------------
// Analytical box & polygon clipping helpers
// ---------------------------------------------------------------------------

fn box_face_verts_local(h: Vec3, face: usize) -> [Vec3; 4] {
    let k = face >> 1;
    let sg = if (face & 1) == 1 { -1.0 } else { 1.0 };
    let u = (k + 1) % 3;
    let w = (k + 2) % 3;
    let hk = h[k];
    let hu = h[u];
    let hw = h[w];
    let mut out = [Vec3::ZERO; 4];
    for i in 0..4 {
        let ii = if sg > 0.0 { i } else { 3 - i };
        let su = if ii == 0 || ii == 3 { 1.0 } else { -1.0 };
        let sw = if ii < 2 { 1.0 } else { -1.0 };
        let vk = sg * hk;
        let vu = su * hu;
        let vw = sw * hw;
        let mut v = Vec3::ZERO;
        v[k] = vk;
        v[u] = vu;
        v[w] = vw;
        out[i] = v;
    }
    out
}

fn box_best_face(r: Mat3, dir_world: Vec3) -> (usize, Vec3) {
    let dl = r.transpose().mul_vec(dir_world);
    let ax = dl.x().abs();
    let ay = dl.y().abs();
    let az = dl.z().abs();
    let k = if ax >= ay && ax >= az {
        0
    } else if ay >= az {
        1
    } else {
        2
    };
    let sign_bit = if dl[k] >= 0.0 { 0 } else { 1 };
    let sg = if sign_bit == 0 { 1.0 } else { -1.0 };
    (2 * k + sign_bit, r.col(k) * sg)
}

fn clip_poly_plane_into(
    input: &[Vec3],
    out: &mut [Vec3; NP_POLY_STACK],
    pn: Vec3,
    pd: f64,
    eps_clip: f64,
) -> usize {
    let nin = input.len();
    if nin == 0 {
        return 0;
    }
    if nin == 1 {
        if pn.dot(input[0]) <= pd + eps_clip {
            out[0] = input[0];
            return 1;
        }
        return 0;
    }
    let mut n_out = 0usize;
    let mut prev = input[nin - 1];
    let mut dp = pn.dot(prev) - pd;
    for &cur in input {
        let dc = pn.dot(cur) - pd;
        if dc <= eps_clip {
            if dp > eps_clip {
                let denom = dp - dc;
                let t = if denom.abs() > 1e-30 {
                    ((dp - eps_clip) / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if n_out < NP_POLY_STACK {
                    out[n_out] = prev + (cur - prev) * t;
                    n_out += 1;
                }
            }
            if n_out < NP_POLY_STACK {
                out[n_out] = cur;
                n_out += 1;
            }
        } else if dp <= eps_clip {
            let denom = dp - dc;
            let t = if denom.abs() > 1e-30 {
                ((dp - eps_clip) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if n_out < NP_POLY_STACK {
                out[n_out] = prev + (cur - prev) * t;
                n_out += 1;
            }
        }
        prev = cur;
        dp = dc;
    }
    n_out
}

#[allow(clippy::too_many_arguments)]
fn clip_emit_face_manifold(
    refv: &[Vec3],
    n_ref: Vec3,
    d_ref: f64,
    incv: &[Vec3],
    margin: f64,
    normal_a_to_b: Vec3,
    scale: f64,
) -> NpContactManifold {
    let nref = refv.len();
    if nref < 3 || incv.is_empty() {
        return NpContactManifold::empty();
    }
    let eps_clip = 1e-9 * scale.max(1e-9);
    let mut c = Vec3::ZERO;
    for &v in refv {
        c += v;
    }
    c = c / (nref as f64);

    // Ping-pong fixed-capacity stack buffers eliminate all heap allocations during face clipping.
    let mut buf_a = [Vec3::ZERO; NP_POLY_STACK];
    let mut buf_b = [Vec3::ZERO; NP_POLY_STACK];
    let mut poly_len = incv.len().min(NP_POLY_STACK);
    buf_a[..poly_len].copy_from_slice(&incv[..poly_len]);
    let mut use_a = true;

    for e in 0..nref {
        if poly_len == 0 {
            break;
        }
        let a = refv[e];
        let b = refv[(e + 1) % nref];
        let mut sn = (b - a).cross(n_ref);
        let l2 = sn.norm_sq();
        if l2 < 1e-24 * scale * scale {
            continue;
        }
        sn = sn / l2.sqrt();
        if sn.dot(c - a) > 0.0 {
            sn = -sn;
        }
        let sd = sn.dot(a);
        if use_a {
            poly_len = clip_poly_plane_into(&buf_a[..poly_len], &mut buf_b, sn, sd, eps_clip);
        } else {
            poly_len = clip_poly_plane_into(&buf_b[..poly_len], &mut buf_a, sn, sd, eps_clip);
        }
        use_a = !use_a;
    }

    let poly = if use_a {
        &buf_a[..poly_len]
    } else {
        &buf_b[..poly_len]
    };
    let mut cands = [NpContactPoint::default(); NP_POLY_STACK];
    let mut n_cands = 0usize;
    for &p in poly {
        let depth = d_ref - n_ref.dot(p);
        if depth >= -margin - 1e-12 && n_cands < NP_POLY_STACK {
            cands[n_cands] = NpContactPoint {
                point: p + n_ref * (0.5 * depth),
                normal: normal_a_to_b,
                penetration: depth.max(-margin),
            };
            n_cands += 1;
        }
    }
    reduce_candidates_to_manifold(&cands[..n_cands])
}

// ---------------------------------------------------------------------------
// Analytical pair narrowphase functions
// ---------------------------------------------------------------------------

fn plane_world(p: Vec3, r: Mat3, n_local: Vec3, offset: f64) -> Option<(Vec3, f64)> {
    let len = n_local.norm();
    if len <= 1e-12 {
        return None;
    }
    let n_unit = n_local / len;
    let n_w = r.mul_vec(n_unit);
    let pt_w = transform_point(p, r, n_unit * offset);
    Some((n_w, n_w.dot(pt_w)))
}

fn emit_round_point(c1: Vec3, r1: f64, c2: Vec3, r2: f64, margin: f64, fallback_n: Vec3) -> Option<NpContactPoint> {
    let d = c2 - c1;
    let dist = d.norm();
    let n = if dist > 1e-12 { d / dist } else { fallback_n };
    let pen = r1 + r2 - dist;
    if pen < -margin {
        return None;
    }
    Some(NpContactPoint {
        point: 0.5 * ((c1 + n * r1) + (c2 - n * r2)),
        normal: n,
        penetration: pen,
    })
}

fn sphere_sphere(pa: Vec3, ra: f64, pb: Vec3, rb: f64, margin: f64) -> NpContactManifold {
    let mut m = NpContactManifold::empty();
    if let Some(pt) = emit_round_point(pa, ra, pb, rb, margin, Vec3::EZ) {
        m.push(pt);
    }
    m
}

fn sphere_plane(pc: Vec3, r: f64, np: Vec3, dp: f64, margin: f64) -> NpContactManifold {
    let s = np.dot(pc) - dp - r;
    if s > margin {
        return NpContactManifold::empty();
    }
    // Sphere is A, plane is B => normal points from sphere INTO plane (-np).
    NpContactManifold::from_single(pc - np * (r + 0.5 * s), -np, -s)
}

fn capsule_plane(
    pc: Vec3,
    rc: Mat3,
    r: f64,
    hh: f64,
    np: Vec3,
    dp: f64,
    margin: f64,
) -> NpContactManifold {
    let ax = rc.col(2);
    let (ends, n_ends) = if hh > 1e-12 {
        ([pc - ax * hh, pc + ax * hh], 2usize)
    } else {
        ([pc, pc], 1usize)
    };
    let mut cands = [NpContactPoint::default(); 2];
    let mut n_cands = 0usize;
    for &c in &ends[..n_ends] {
        let s = np.dot(c) - dp - r;
        if s <= margin {
            cands[n_cands] = NpContactPoint {
                point: c - np * (r + 0.5 * s),
                normal: -np,
                penetration: -s,
            };
            n_cands += 1;
        }
    }
    reduce_candidates_to_manifold(&cands[..n_cands])
}

fn box_plane(
    pb: Vec3,
    rb: Mat3,
    h: Vec3,
    np: Vec3,
    dp: f64,
    margin: f64,
) -> NpContactManifold {
    let mut cands = [NpContactPoint::default(); 8];
    let mut n_cands = 0usize;
    for idx in 0..8 {
        let local = Vec3::new(
            if (idx & 1) != 0 { h.x() } else { -h.x() },
            if (idx & 2) != 0 { h.y() } else { -h.y() },
            if (idx & 4) != 0 { h.z() } else { -h.z() },
        );
        let w = transform_point(pb, rb, local);
        let s = np.dot(w) - dp;
        if s <= margin {
            cands[n_cands] = NpContactPoint {
                point: w - np * (0.5 * s),
                normal: -np,
                penetration: -s,
            };
            n_cands += 1;
        }
    }
    reduce_candidates_to_manifold(&cands[..n_cands])
}

fn cylinder_plane(
    pc: Vec3,
    rc: Mat3,
    r: f64,
    hh: f64,
    np: Vec3,
    dp: f64,
    margin: f64,
) -> NpContactManifold {
    let ax = rc.col(2);
    let c = ax.dot(np);
    // Direction perpendicular to cylinder axis pointing most toward the plane (-np).
    let rad_vec = ax * c - np;
    let r_proj = rad_vec.norm();
    let sg = if c <= 0.0 { 1.0 } else { -1.0 };

    if r_proj < 0.05 {
        // Upright or slightly tilted flat cap against plane: sample rim starting at exact deepest angle.
        let (u, v) = if r_proj > 1e-12 {
            let u = rad_vec / r_proj;
            let v = ax.cross(u).normalized_or(rc.col(1));
            (u, v)
        } else {
            (rc.col(0), rc.col(1))
        };
        let cap_center = pc + ax * (sg * hh);
        let mut cands = [NpContactPoint::default(); NP_CYL_RIM_SAMPLES];
        let mut n_cands = 0usize;
        for k in 0..NP_CYL_RIM_SAMPLES {
            let th = 2.0 * PI * (k as f64) / (NP_CYL_RIM_SAMPLES as f64);
            let w = cap_center + (u * th.cos() + v * th.sin()) * r;
            let s = np.dot(w) - dp;
            if s <= margin {
                cands[n_cands] = NpContactPoint {
                    point: w - np * (0.5 * s),
                    normal: -np,
                    penetration: -s,
                };
                n_cands += 1;
            }
        }
        return reduce_candidates_to_manifold(&cands[..n_cands]);
    }

    let rad_dir = rad_vec / r_proj;

    if c.abs() < 0.05 {
        // Cylinder lying horizontally (or nearly so) on its barrel side.
        let mut cands = [NpContactPoint::default(); 2];
        let mut n_cands = 0usize;
        for end_sg in [-1.0_f64, 1.0_f64] {
            let w = pc + ax * (end_sg * hh) + rad_dir * r;
            let s = np.dot(w) - dp;
            if s <= margin {
                cands[n_cands] = NpContactPoint {
                    point: w - np * (0.5 * s),
                    normal: -np,
                    penetration: -s,
                };
                n_cands += 1;
            }
        }
        return reduce_candidates_to_manifold(&cands[..n_cands]);
    }

    // General tilted cylinder: exact analytical deepest rim point.
    let w_deep = pc + ax * (sg * hh) + rad_dir * r;
    let s = np.dot(w_deep) - dp;
    if s > margin {
        return NpContactManifold::empty();
    }
    NpContactManifold::from_single(w_deep - np * (0.5 * s), -np, -s)
}

fn sphere_box_local(
    c_world: Vec3,
    r_sph: f64,
    pb: Vec3,
    rb: Mat3,
    h: Vec3,
    margin: f64,
) -> Option<NpContactPoint> {
    let cl = inv_transform_point(pb, rb, c_world);
    let q = Vec3::new(
        cl.x().clamp(-h.x(), h.x()),
        cl.y().clamp(-h.y(), h.y()),
        cl.z().clamp(-h.z(), h.z()),
    );
    let d = cl - q;
    let d2 = d.norm_sq();
    let (nl_box_to_sph, ql, pen) = if d2 > 1e-24 {
        let dist = d2.sqrt();
        (d / dist, q, r_sph - dist)
    } else {
        let px = h.x() - cl.x().abs();
        let py = h.y() - cl.y().abs();
        let pz = h.z() - cl.z().abs();
        let k = if px <= py && px <= pz {
            0
        } else if py <= pz {
            1
        } else {
            2
        };
        let pk = [px, py, pz][k];
        let sg = if cl[k] >= 0.0 { 1.0 } else { -1.0 };
        let nl = axis_vec(k, sg);
        (nl, cl + nl * pk, r_sph + pk)
    };
    if pen < -margin {
        return None;
    }
    let n_box_to_sph = rb.mul_vec(nl_box_to_sph);
    let pt = 0.5 * (transform_point(pb, rb, ql) + (c_world - n_box_to_sph * r_sph));
    // Returned normal points from sphere (A) toward box (B).
    Some(NpContactPoint {
        point: pt,
        normal: -n_box_to_sph,
        penetration: pen,
    })
}

fn sphere_cylinder(
    c_world: Vec3,
    r_sph: f64,
    pc: Vec3,
    rc: Mat3,
    r_cyl: f64,
    hh_cyl: f64,
    margin: f64,
) -> NpContactManifold {
    let cl = inv_transform_point(pc, rc, c_world);
    let rho = cl.x().hypot(cl.y());
    let (nl_cyl_to_sph, ql, pen) = if rho > r_cyl || cl.z().abs() > hh_cyl {
        let qz = cl.z().clamp(-hh_cyl, hh_cyl);
        let (qx, qy) = if rho > r_cyl {
            let s = r_cyl / rho;
            (cl.x() * s, cl.y() * s)
        } else {
            (cl.x(), cl.y())
        };
        let q = Vec3::new(qx, qy, qz);
        let d = cl - q;
        let dist = d.norm();
        if dist > 1e-15 {
            (d / dist, q, r_sph - dist)
        } else {
            // Exact boundary degenerate fallback.
            let nl = if cl.z().abs() >= hh_cyl {
                axis_vec(2, if cl.z() >= 0.0 { 1.0 } else { -1.0 })
            } else if rho > 1e-12 {
                Vec3::new(cl.x() / rho, cl.y() / rho, 0.0)
            } else {
                Vec3::EX
            };
            (nl, q, r_sph)
        }
    } else {
        let d_cap = hh_cyl - cl.z().abs();
        let d_rad = r_cyl - rho;
        if d_cap <= d_rad {
            let sg = if cl.z() >= 0.0 { 1.0 } else { -1.0 };
            (
                axis_vec(2, sg),
                Vec3::new(cl.x(), cl.y(), sg * hh_cyl),
                r_sph + d_cap,
            )
        } else if rho > 1e-12 {
            let nx = cl.x() / rho;
            let ny = cl.y() / rho;
            (
                Vec3::new(nx, ny, 0.0),
                Vec3::new(r_cyl * nx, r_cyl * ny, cl.z()),
                r_sph + d_rad,
            )
        } else {
            (Vec3::EX, Vec3::new(r_cyl, 0.0, cl.z()), r_sph + r_cyl)
        }
    };
    if pen < -margin {
        return NpContactManifold::empty();
    }
    let n_cyl_to_sph = rc.mul_vec(nl_cyl_to_sph);
    let pt = 0.5 * (transform_point(pc, rc, ql) + (c_world - n_cyl_to_sph * r_sph));
    // Normal points from sphere (A) toward cylinder (B).
    NpContactManifold::from_single(pt, -n_cyl_to_sph, pen)
}

fn round_round(
    pa: Vec3,
    ra_mat: Mat3,
    ra: f64,
    ha: f64,
    pb: Vec3,
    rb_mat: Mat3,
    rb: f64,
    hb: f64,
    margin: f64,
) -> NpContactManifold {
    let ax_a = ra_mat.col(2);
    let ax_b = rb_mat.col(2);
    let p1 = pa - ax_a * ha;
    let q1 = pa + ax_a * ha;
    let p2 = pb - ax_b * hb;
    let q2 = pb + ax_b * hb;
    let fb = (pb - pa).normalized_or(Vec3::EZ);

    // Parallel capsule-capsule: emit 2-point overlap manifold for roll/rest stability.
    if ha > 1e-12 && hb > 1e-12 && ax_a.dot(ax_b).abs() > 0.995 {
        let d1 = q1 - p1;
        let a = d1.norm_sq();
        if a > 1e-24 {
            let u0 = (p2 - p1).dot(d1) / a;
            let u1 = (q2 - p1).dot(d1) / a;
            let lo = u0.min(u1).max(0.0);
            let hi = u0.max(u1).min(1.0);
            if hi - lo > 1e-4 {
                let mut m = NpContactManifold::empty();
                for u in [lo, hi] {
                    let ca = p1 + d1 * u;
                    let cb = closest_pt_seg(ca, p2, q2);
                    if let Some(pt) = emit_round_point(ca, ra, cb, rb, margin, fb) {
                        m.push(pt);
                    }
                }
                if !m.is_empty() {
                    return m;
                }
            }
        }
    }

    let (_, _, c1, c2) = closest_seg_seg(p1, q1, p2, q2);
    let mut m = NpContactManifold::empty();
    if let Some(pt) = emit_round_point(c1, ra, c2, rb, margin, fb) {
        m.push(pt);
    }
    m
}

/// Exact global minimum of squared distance between segment `p0 + t*(p1-p0)` (`t in [0,1]`)
/// and axis-aligned box `[-h, +h]` via convex piecewise-quadratic interval analysis.
fn closest_seg_aabb_param(p0: Vec3, p1: Vec3, h: Vec3) -> f64 {
    let d = p1 - p0;
    let mut breaks = [0.0_f64; 8];
    let mut nb = 2usize;
    breaks[0] = 0.0;
    breaks[1] = 1.0;
    for k in 0..3 {
        if d[k].abs() > 1e-18 {
            for target in [-h[k], h[k]] {
                let t = (target - p0[k]) / d[k];
                if t > 1e-15 && t < 1.0 - 1e-15 && nb < breaks.len() {
                    breaks[nb] = t;
                    nb += 1;
                }
            }
        }
    }
    breaks[..nb].sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let eval_d2 = |t: f64| -> f64 {
        let s = p0 + d * t;
        let mut d2 = 0.0;
        for k in 0..3 {
            let ex = (s[k].abs() - h[k]).max(0.0);
            d2 += ex * ex;
        }
        d2
    };

    let mut best_t = 0.0;
    let mut best_d2 = eval_d2(0.0);
    for i in 0..(nb - 1) {
        let t0 = breaks[i];
        let t1 = breaks[i + 1];
        if t1 - t0 < 1e-15 {
            continue;
        }
        let tm = 0.5 * (t0 + t1);
        let sm = p0 + d * tm;
        let mut a = 0.0;
        let mut b = 0.0;
        for k in 0..3 {
            let off = if sm[k] > h[k] {
                p0[k] - h[k]
            } else if sm[k] < -h[k] {
                p0[k] + h[k]
            } else {
                continue;
            };
            a += d[k] * d[k];
            b += d[k] * off;
        }
        let tc = if a > 1e-24 {
            (-b / a).clamp(t0, t1)
        } else {
            tm
        };
        for cand in [t0, tc, t1] {
            let d2 = eval_d2(cand);
            if d2 < best_d2 {
                best_d2 = d2;
                best_t = cand;
            }
        }
    }
    best_t
}

/// Liang-Barsky clip of segment `[p0, p1]` against axis-aligned box `[-h, +h]`.
fn clip_seg_aabb(p0: Vec3, p1: Vec3, h: Vec3) -> Option<(f64, f64)> {
    let d = p1 - p0;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    for k in 0..3 {
        if d[k].abs() <= 1e-18 {
            if p0[k] < -h[k] || p0[k] > h[k] {
                return None;
            }
        } else {
            let inv = 1.0 / d[k];
            let mut ta = (-h[k] - p0[k]) * inv;
            let mut tb = (h[k] - p0[k]) * inv;
            if ta > tb {
                std::mem::swap(&mut ta, &mut tb);
            }
            t0 = t0.max(ta);
            t1 = t1.min(tb);
            if t0 > t1 {
                return None;
            }
        }
    }
    Some((t0, t1))
}

/// Clip segment `[p0, p1]` against the two tangential slabs of box face `(k, u, w)`.
fn clip_seg_face_rect(p0: Vec3, p1: Vec3, h: Vec3, k: usize) -> Option<(f64, f64)> {
    let d = p1 - p0;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    for axis in 0..3 {
        if axis == k {
            continue;
        }
        if d[axis].abs() <= 1e-18 {
            if p0[axis] < -h[axis] || p0[axis] > h[axis] {
                return None;
            }
        } else {
            let inv = 1.0 / d[axis];
            let mut ta = (-h[axis] - p0[axis]) * inv;
            let mut tb = (h[axis] - p0[axis]) * inv;
            if ta > tb {
                std::mem::swap(&mut ta, &mut tb);
            }
            t0 = t0.max(ta);
            t1 = t1.min(tb);
            if t0 > t1 {
                return None;
            }
        }
    }
    Some((t0, t1))
}

/// Analytical capsule (A) vs box (B) narrowphase returning 1 or 2 contact points.
fn capsule_box(
    pc: Vec3,
    rc: Mat3,
    r_cap: f64,
    hh_cap: f64,
    pb: Vec3,
    rb: Mat3,
    h: Vec3,
    margin: f64,
) -> NpContactManifold {
    if hh_cap <= 1e-12 {
        let mut m = NpContactManifold::empty();
        if let Some(pt) = sphere_box_local(pc, r_cap, pb, rb, h, margin) {
            m.push(pt);
        }
        return m;
    }

    let ax_w = rc.col(2);
    let p0 = inv_transform_point(pb, rb, pc - ax_w * hh_cap);
    let p1 = inv_transform_point(pb, rb, pc + ax_w * hh_cap);
    let d = p1 - p0;
    let d_len = d.norm();
    let d_dir = if d_len > 1e-15 { d / d_len } else { Vec3::EZ };

    // Determine primary face alignment if the capsule lies parallel to a box face.
    let try_parallel_face_clip = |face_k: usize, face_sg: f64, base_pen: f64| -> Option<NpContactManifold> {
        if d_dir[face_k].abs() > 1e-3 {
            return None;
        }
        let (t0, t1) = clip_seg_face_rect(p0, p1, h, face_k)?;
        if (t1 - t0) * d_len < 1e-6 {
            return None;
        }
        let nl = axis_vec(face_k, face_sg);
        let n_box_to_cap = rb.mul_vec(nl);
        let mut m = NpContactManifold::empty();
        for t in [t0, t1] {
            let s_l = p0 + d * t;
            let mut q_l = s_l;
            q_l[face_k] = face_sg * h[face_k];
            let s_w = transform_point(pb, rb, s_l);
            let q_w = transform_point(pb, rb, q_l);
            let pt_w = 0.5 * (q_w + (s_w - n_box_to_cap * r_cap));
            m.push(NpContactPoint {
                point: pt_w,
                normal: -n_box_to_cap,
                penetration: base_pen,
            });
        }
        if !m.is_empty() { Some(m) } else { None }
    };

    let t_star = closest_seg_aabb_param(p0, p1, h);
    let s_star = p0 + d * t_star;
    let q_star = Vec3::new(
        s_star.x().clamp(-h.x(), h.x()),
        s_star.y().clamp(-h.y(), h.y()),
        s_star.z().clamp(-h.z(), h.z()),
    );
    let delta = s_star - q_star;
    let dist_sq = delta.norm_sq();

    if dist_sq > 1e-24 {
        let dist = dist_sq.sqrt();
        let pen = r_cap - dist;
        if pen < -margin {
            return NpContactManifold::empty();
        }
        let nl = delta / dist;
        // If separated/grazing strictly on a box face normal and parallel to it, emit 2-point line contact.
        for k in 0..3 {
            if nl[k].abs() > 1.0 - 1e-6 {
                let sg = if nl[k] >= 0.0 { 1.0 } else { -1.0 };
                if let Some(m) = try_parallel_face_clip(k, sg, pen) {
                    return m;
                }
            }
        }
        let n_box_to_cap = rb.mul_vec(nl);
        let s_w = transform_point(pb, rb, s_star);
        let q_w = transform_point(pb, rb, q_star);
        let pt_w = 0.5 * (q_w + (s_w - n_box_to_cap * r_cap));
        return NpContactManifold::from_single(pt_w, -n_box_to_cap, pen);
    }

    // Core segment intersects or touches the box interior: find globally deepest point inside box.
    let (ti, to) = clip_seg_aabb(p0, p1, h).unwrap_or((t_star, t_star));
    // At most 3 + 3 + 12 = 18 candidate breakpoints -> fixed stack buffer (zero heap alloc).
    let mut ts = [0.0_f64; 24];
    ts[0] = ti;
    ts[1] = to;
    ts[2] = 0.5 * (ti + to);
    let mut n_ts = 3usize;
    // Exact candidate breakpoints for max_t min_k (h_k - |s_k(t)|):
    // center-plane crossings s_k(t) = 0 and pairwise equal-margin crossings.
    for k in 0..3 {
        if d[k].abs() > 1e-18 {
            let t = -p0[k] / d[k];
            if t > ti && t < to && n_ts < ts.len() {
                ts[n_ts] = t;
                n_ts += 1;
            }
        }
    }
    for i in 0..3 {
        for j in (i + 1)..3 {
            for si in [-1.0_f64, 1.0_f64] {
                for sj in [-1.0_f64, 1.0_f64] {
                    // (h_i - si * s_i(t)) == (h_j - sj * s_j(t))
                    let lhs_d = sj * d[j] - si * d[i];
                    if lhs_d.abs() > 1e-18 {
                        let t = ((h[j] - h[i]) + (si * p0[i] - sj * p0[j])) / lhs_d;
                        if t > ti && t < to && n_ts < ts.len() {
                            ts[n_ts] = t;
                            n_ts += 1;
                        }
                    }
                }
            }
        }
    }

    let mut best_depth = -1.0_f64;
    let mut best_s = s_star;
    let mut best_k = 0usize;
    let mut best_sg = 1.0_f64;
    for &t in &ts[..n_ts] {
        let s = p0 + d * t;
        let px = h.x() - s.x().abs();
        let py = h.y() - s.y().abs();
        let pz = h.z() - s.z().abs();
        let k = if px <= py && px <= pz {
            0
        } else if py <= pz {
            1
        } else {
            2
        };
        let depth = [px, py, pz][k];
        if depth > best_depth {
            best_depth = depth;
            best_s = s;
            best_k = k;
            best_sg = if s[k] >= 0.0 { 1.0 } else { -1.0 };
        }
    }
    let best_depth = best_depth.max(0.0);
    let pen = r_cap + best_depth;
    if let Some(m) = try_parallel_face_clip(best_k, best_sg, pen) {
        return m;
    }
    let nl = axis_vec(best_k, best_sg);
    let n_box_to_cap = rb.mul_vec(nl);
    let s_w = transform_point(pb, rb, best_s);
    let q_w = transform_point(pb, rb, best_s + nl * best_depth);
    let pt_w = 0.5 * (q_w + (s_w - n_box_to_cap * r_cap));
    NpContactManifold::from_single(pt_w, -n_box_to_cap, pen)
}

/// Exact 15-axis SAT + Sutherland-Hodgman 4-point reference/incident face clipping for Box-Box.
fn box_box_sat(
    pa: Vec3,
    ra: Mat3,
    ha: Vec3,
    pb: Vec3,
    rb: Mat3,
    hb: Vec3,
    margin: f64,
) -> NpContactManifold {
    let ax = [ra.col(0), ra.col(1), ra.col(2)];
    let bx = [rb.col(0), rb.col(1), rb.col(2)];
    let t = pb - pa;
    let scale = (ha.norm() + hb.norm()).max(1e-6);

    let mut r_abs = [[0.0_f64; 3]; 3];
    let mut ca = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let a = ax[i].dot(bx[j]).abs();
            r_abs[i][j] = a;
            ca[i][j] = a + 1e-12;
        }
    }

    let mut best = f64::MAX;
    let mut btype = -1_i32;
    let mut bi = 0usize;
    let mut bj = 0usize;
    let mut bn = Vec3::EZ;

    // 3 face axes of A
    for i in 0..3 {
        let ra_proj = ha[i];
        let rb_proj = hb.x() * ca[i][0] + hb.y() * ca[i][1] + hb.z() * ca[i][2];
        let d = t.dot(ax[i]);
        let pen = ra_proj + rb_proj - d.abs();
        if pen < -margin {
            return NpContactManifold::empty();
        }
        if pen < best {
            best = pen;
            btype = 0;
            bi = i;
            bn = if d >= 0.0 { ax[i] } else { -ax[i] };
        }
    }

    // 3 face axes of B (tiny tie-break favors A deterministically)
    let tie_face = 1e-9 * scale;
    for j in 0..3 {
        let ra_proj = ha.x() * ca[0][j] + ha.y() * ca[1][j] + ha.z() * ca[2][j];
        let rb_proj = hb[j];
        let d = t.dot(bx[j]);
        let pen = ra_proj + rb_proj - d.abs();
        if pen < -margin {
            return NpContactManifold::empty();
        }
        if pen < best - tie_face {
            best = pen;
            btype = 1;
            bj = j;
            bn = if d >= 0.0 { bx[j] } else { -bx[j] };
        }
    }

    // 9 edge-edge cross axes (reuse r_abs via scalar triple product identity; skips 54 dots).
    let fbest = best;
    let edge_bias = 1e-6 * scale + 1e-3 * fbest.abs();
    for i in 0..3 {
        let i1 = (i + 1) % 3;
        let i2 = (i + 2) % 3;
        for j in 0..3 {
            let l_raw = ax[i].cross(bx[j]);
            let l_len = l_raw.norm();
            if l_len < 1e-6 {
                continue;
            }
            let inv_len = 1.0 / l_len;
            let l_dir = l_raw * inv_len;
            let j1 = (j + 1) % 3;
            let j2 = (j + 2) % 3;
            let ra_proj = (ha[i1] * r_abs[i2][j] + ha[i2] * r_abs[i1][j]) * inv_len;
            let rb_proj = (hb[j1] * r_abs[i][j2] + hb[j2] * r_abs[i][j1]) * inv_len;
            let d = t.dot(l_dir);
            let pen = ra_proj + rb_proj - d.abs();
            if pen < -margin {
                return NpContactManifold::empty();
            }
            if pen < fbest - edge_bias && pen < best {
                best = pen;
                btype = 2;
                bi = i;
                bj = j;
                bn = if d >= 0.0 { l_dir } else { -l_dir };
            }
        }
    }

    // Edge-edge contact
    if btype == 2 {
        let mut p_a = pa;
        let mut p_b = pb;
        for k in 0..3 {
            if k != bi {
                let sg = if bn.dot(ax[k]) >= 0.0 { 1.0 } else { -1.0 };
                p_a += ax[k] * (sg * ha[k]);
            }
            if k != bj {
                let sg = if bn.dot(bx[k]) >= 0.0 { -1.0 } else { 1.0 };
                p_b += bx[k] * (sg * hb[k]);
            }
        }
        let a0 = p_a - ax[bi] * ha[bi];
        let a1 = p_a + ax[bi] * ha[bi];
        let b0 = p_b - bx[bj] * hb[bj];
        let b1 = p_b + bx[bj] * hb[bj];
        let (_, _, c1, c2) = closest_seg_seg(a0, a1, b0, b1);
        return NpContactManifold::from_single(0.5 * (c1 + c2), bn, best);
    }

    // Face-face clipping contact -> up to 4 stable manifold points
    let ref_is_a = btype == 0;
    let (p_ref, r_ref, h_ref, p_inc, r_inc, h_inc, n_ref_dir) = if ref_is_a {
        (pa, ra, ha, pb, rb, hb, bn)
    } else {
        (pb, rb, hb, pa, ra, ha, -bn)
    };
    let (rf, n_ref) = box_best_face(r_ref, n_ref_dir);
    let d_ref = n_ref.dot(p_ref) + h_ref[rf >> 1];
    let refv_l = box_face_verts_local(h_ref, rf);
    let refv_w: [Vec3; 4] = [
        transform_point(p_ref, r_ref, refv_l[0]),
        transform_point(p_ref, r_ref, refv_l[1]),
        transform_point(p_ref, r_ref, refv_l[2]),
        transform_point(p_ref, r_ref, refv_l[3]),
    ];

    let (fi, _) = box_best_face(r_inc, -n_ref);
    let incv_l = box_face_verts_local(h_inc, fi);
    let incv_w: [Vec3; 4] = [
        transform_point(p_inc, r_inc, incv_l[0]),
        transform_point(p_inc, r_inc, incv_l[1]),
        transform_point(p_inc, r_inc, incv_l[2]),
        transform_point(p_inc, r_inc, incv_l[3]),
    ];

    let n_a_to_b = if ref_is_a { n_ref } else { -n_ref };
    let manifold = clip_emit_face_manifold(&refv_w, n_ref, d_ref, &incv_w, margin, n_a_to_b, scale);
    if !manifold.is_empty() {
        return manifold;
    }

    // Fallback: single support midpoint along bn
    let sa = NpShape::box_shape(ha).support_core_world(pa, ra, bn);
    let sb = NpShape::box_shape(hb).support_core_world(pb, rb, -bn);
    NpContactManifold::from_single(0.5 * (sa + sb), bn, best)
}

// ---------------------------------------------------------------------------
// FP64 GJK + EPA fallback (handles Capsule-Cylinder, Box-Cylinder, Cylinder-Cylinder)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Default)]
struct Simplex {
    w: [Vec3; 4],
    a: [Vec3; 4],
    lam: [f64; 4],
    n: usize,
}

impl Simplex {
    #[inline]
    fn set1(&mut self, i: usize) {
        self.w[0] = self.w[i];
        self.a[0] = self.a[i];
        self.lam[0] = 1.0;
        self.n = 1;
    }
    #[inline]
    fn set2(&mut self, i: usize, j: usize, li: f64, lj: f64) {
        let (wi, ai, wj, aj) = (self.w[i], self.a[i], self.w[j], self.a[j]);
        self.w[0] = wi;
        self.a[0] = ai;
        self.w[1] = wj;
        self.a[1] = aj;
        self.lam[0] = li;
        self.lam[1] = lj;
        self.n = 2;
    }
    #[inline]
    fn set3(&mut self, i: usize, j: usize, k: usize, li: f64, lj: f64, lk: f64) {
        let (wi, ai) = (self.w[i], self.a[i]);
        let (wj, aj) = (self.w[j], self.a[j]);
        let (wk, ak) = (self.w[k], self.a[k]);
        self.w[0] = wi;
        self.a[0] = ai;
        self.w[1] = wj;
        self.a[1] = aj;
        self.w[2] = wk;
        self.a[2] = ak;
        self.lam[0] = li;
        self.lam[1] = lj;
        self.lam[2] = lk;
        self.n = 3;
    }
    #[inline]
    fn eval(&self) -> Vec3 {
        let mut v = Vec3::ZERO;
        for i in 0..self.n {
            v += self.w[i] * self.lam[i];
        }
        v
    }
}

fn sx_seg(s: &mut Simplex, i: usize, j: usize) {
    let a = s.w[i];
    let b = s.w[j];
    let ab = b - a;
    let den = ab.norm_sq();
    if den < 1e-30 {
        s.set1(i);
        return;
    }
    let t = -a.dot(ab) / den;
    if t <= 0.0 {
        s.set1(i);
    } else if t >= 1.0 {
        s.set1(j);
    } else {
        s.set2(i, j, 1.0 - t, t);
    }
}

fn sx_tri(s: &mut Simplex, ia: usize, ib: usize, ic: usize) {
    let a = s.w[ia];
    let b = s.w[ib];
    let c = s.w[ic];
    let ab = b - a;
    let ac = c - a;
    let ap = -a;
    let area2 = ab.cross(ac).norm_sq();
    let scale2 = ab.norm_sq().max(ac.norm_sq());
    if area2 <= 1e-18 * scale2 * scale2 {
        let mut t0 = *s;
        sx_seg(&mut t0, ia, ib);
        let d0 = t0.eval().norm_sq();
        let mut t1 = *s;
        sx_seg(&mut t1, ia, ic);
        let d1 = t1.eval().norm_sq();
        let mut t2 = *s;
        sx_seg(&mut t2, ib, ic);
        let d2 = t2.eval().norm_sq();
        *s = if d0 <= d1 && d0 <= d2 {
            t0
        } else if d1 <= d2 {
            t1
        } else {
            t2
        };
        return;
    }
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        s.set1(ia);
        return;
    }
    let bp = -b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        s.set1(ib);
        return;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let den = d1 - d3;
        let v = if den > 1e-30 { d1 / den } else { 0.0 };
        s.set2(ia, ib, 1.0 - v, v);
        return;
    }
    let cp = -c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        s.set1(ic);
        return;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let den = d2 - d6;
        let w = if den > 1e-30 { d2 / den } else { 0.0 };
        s.set2(ia, ic, 1.0 - w, w);
        return;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let den = (d4 - d3) + (d5 - d6);
        let w = if den > 1e-30 { (d4 - d3) / den } else { 0.0 };
        s.set2(ib, ic, 1.0 - w, w);
        return;
    }
    let inv = 1.0 / (va + vb + vc);
    let v = vb * inv;
    let w = vc * inv;
    s.set3(ia, ib, ic, 1.0 - v - w, v, w);
}

fn sx_tet(s: &mut Simplex) -> bool {
    const TET_FACES: [(usize, usize, usize, usize); 4] =
        [(0, 1, 2, 3), (0, 3, 1, 2), (0, 2, 3, 1), (1, 3, 2, 0)];
    let (w0, w1, w2, w3) = (s.w[0], s.w[1], s.w[2], s.w[3]);
    let l2 = (w1 - w0)
        .norm_sq()
        .max((w2 - w0).norm_sq())
        .max((w3 - w0).norm_sq());
    let vol = (w1 - w0).cross(w2 - w0).dot(w3 - w0);
    let degenerate = vol.abs() <= 1e-12 * l2 * l2.sqrt();
    let mut best = f64::MAX;
    let mut best_s = *s;
    let mut any_out = false;
    for (ia, ib, ic, io) in TET_FACES {
        let a = s.w[ia];
        let b = s.w[ib];
        let c = s.w[ic];
        let n = (b - a).cross(c - a);
        let so = n.dot(s.w[io] - a);
        let s0 = n.dot(-a);
        if degenerate || so * s0 < 0.0 {
            any_out = true;
            let mut t = *s;
            sx_tri(&mut t, ia, ib, ic);
            let d = t.eval().norm_sq();
            if d < best {
                best = d;
                best_s = t;
            }
        }
    }
    if !any_out {
        return true;
    }
    *s = best_s;
    false
}

struct GjkResult {
    dist: f64,
    pa: Vec3,
    pb: Vec3,
    overlap: bool,
    simplex: Simplex,
}

fn gjk_core(
    sa: &NpShape,
    pa: Vec3,
    ra: Mat3,
    sb: &NpShape,
    pb: Vec3,
    rb: Mat3,
) -> GjkResult {
    let mut s = Simplex::default();
    let mut v = pa - pb;
    if v.norm_sq() < 1e-24 {
        v = Vec3::EX;
    }
    let mut vv = f64::MAX;
    let mut overlap = false;
    for _ in 0..64 {
        let a = sa.support_core_world(pa, ra, -v);
        let b = sb.support_core_world(pb, rb, v);
        let w = a - b;
        if s.n > 0 {
            let vw = v.dot(w);
            if vv - vw <= 1e-12 * vv + 1e-20 {
                break;
            }
            if (0..s.n).any(|i| (s.w[i] - w).norm_sq() < 1e-22) {
                break;
            }
        }
        let idx = s.n;
        s.w[idx] = w;
        s.a[idx] = a;
        s.lam[idx] = 1.0;
        s.n += 1;
        let inside = match s.n {
            1 => {
                s.lam[0] = 1.0;
                false
            }
            2 => {
                sx_seg(&mut s, 0, 1);
                false
            }
            3 => {
                sx_tri(&mut s, 0, 1, 2);
                false
            }
            _ => sx_tet(&mut s),
        };
        if inside {
            overlap = true;
            vv = 0.0;
            break;
        }
        let nv = s.eval();
        let nvv = nv.norm_sq();
        let no_progress = nvv >= vv;
        v = nv;
        vv = nvv;
        if nvv < 1e-20 {
            overlap = true;
            break;
        }
        if no_progress {
            break;
        }
    }
    let mut wa = Vec3::ZERO;
    let mut pw = Vec3::ZERO;
    for i in 0..s.n {
        wa += s.a[i] * s.lam[i];
        pw += s.w[i] * s.lam[i];
    }
    GjkResult {
        dist: if overlap { 0.0 } else { vv.max(0.0).sqrt() },
        pa: wa,
        pb: wa - pw,
        overlap,
        simplex: s,
    }
}

struct EpaFace {
    v: [usize; 3],
    n: Vec3,
    d: f64,
    alive: bool,
}

#[allow(clippy::too_many_arguments)]
fn epa_core(
    sa: &NpShape,
    pa: Vec3,
    ra: Mat3,
    sb: &NpShape,
    pb: Vec3,
    rb: Mat3,
    s0: &Simplex,
) -> Option<(f64, Vec3, Vec3, Vec3)> {
    let mut verts_w: Vec<Vec3> = Vec::with_capacity(NP_EPA_MAX_VERTS);
    let mut verts_a: Vec<Vec3> = Vec::with_capacity(NP_EPA_MAX_VERTS);
    let try_add = |vw: &mut Vec<Vec3>, va: &mut Vec<Vec3>, dir: Vec3| -> bool {
        if vw.len() >= NP_EPA_MAX_VERTS {
            return false;
        }
        let a = sa.support_core_world(pa, ra, dir);
        let w = a - sb.support_core_world(pb, rb, -dir);
        if vw.iter().any(|&existing| (existing - w).norm_sq() < 1e-20) {
            return false;
        }
        vw.push(w);
        va.push(a);
        true
    };

    for i in 0..s0.n {
        if verts_w.iter().all(|&existing| (existing - s0.w[i]).norm_sq() >= 1e-20) {
            verts_w.push(s0.w[i]);
            verts_a.push(s0.a[i]);
        }
    }
    if verts_w.is_empty() {
        try_add(&mut verts_w, &mut verts_a, Vec3::EX);
    }
    if verts_w.len() == 1 {
        for k in 0..6 {
            if verts_w.len() >= 2 {
                break;
            }
            let sg = if (k & 1) == 1 { -1.0 } else { 1.0 };
            try_add(&mut verts_w, &mut verts_a, axis_vec(k >> 1, sg));
        }
    }
    if verts_w.len() == 2 {
        let dl = verts_w[1] - verts_w[0];
        let ax = dl.x().abs();
        let ay = dl.y().abs();
        let az = dl.z().abs();
        let k = if ax <= ay && ax <= az {
            0
        } else if ay <= az {
            1
        } else {
            2
        };
        let e1 = dl.cross(axis_vec(k, 1.0)).normalized_or(Vec3::EZ);
        let e2 = dl.cross(e1).normalized_or(Vec3::EY);
        let dl2 = dl.norm_sq().max(1e-30);
        for q in 0..8 {
            if verts_w.len() >= 3 {
                break;
            }
            let th = (PI * 0.25) * (q as f64);
            let dir = e1 * th.cos() + e2 * th.sin();
            let nv0 = verts_w.len();
            if try_add(&mut verts_w, &mut verts_a, dir) {
                let off2 = (verts_w[nv0] - verts_w[0]).cross(dl).norm_sq() / dl2;
                if off2 < 1e-18 {
                    verts_w.pop();
                    verts_a.pop();
                }
            }
        }
    }
    if verts_w.len() == 3 {
        let un = (verts_w[1] - verts_w[0])
            .cross(verts_w[2] - verts_w[0])
            .normalized_or(Vec3::EZ);
        for dir in [un, -un] {
            if verts_w.len() >= 4 {
                break;
            }
            let nv0 = verts_w.len();
            if try_add(&mut verts_w, &mut verts_a, dir)
                && un.dot(verts_w[nv0] - verts_w[0]).abs() < 1e-10
            {
                verts_w.pop();
                verts_a.pop();
            }
        }
    }
    if verts_w.len() < 4 {
        return None;
    }
    let vol = (verts_w[1] - verts_w[0])
        .cross(verts_w[2] - verts_w[0])
        .dot(verts_w[3] - verts_w[0]);
    if vol.abs() < 1e-24 {
        return None;
    }
    let inner = (verts_w[0] + verts_w[1] + verts_w[2] + verts_w[3]) * 0.25;
    let mut faces: Vec<EpaFace> = Vec::with_capacity(NP_EPA_MAX_FACES);
    let add_face = |faces: &mut Vec<EpaFace>, vw: &[Vec3], i: usize, j: usize, k: usize| -> bool {
        let mut n = (vw[j] - vw[i]).cross(vw[k] - vw[i]);
        let l2 = n.norm_sq();
        let (jj, kk, fd) = if l2 > 1e-30 {
            n = n / l2.sqrt();
            let (jj, kk) = if n.dot(vw[i] - inner) < 0.0 {
                n = -n;
                (k, j)
            } else {
                (j, k)
            };
            (jj, kk, n.dot(vw[i]))
        } else {
            n = Vec3::ZERO;
            (j, k, f64::MAX)
        };
        let f = EpaFace {
            v: [i, jj, kk],
            n,
            d: fd,
            alive: true,
        };
        if let Some(slot) = faces.iter_mut().find(|x| !x.alive) {
            *slot = f;
            true
        } else if faces.len() < NP_EPA_MAX_FACES {
            faces.push(f);
            true
        } else {
            false
        }
    };
    add_face(&mut faces, &verts_w, 0, 1, 2);
    add_face(&mut faces, &verts_w, 0, 3, 1);
    add_face(&mut faces, &verts_w, 0, 2, 3);
    add_face(&mut faces, &verts_w, 1, 3, 2);

    let mut best_out: Option<(f64, Vec3, Vec3, Vec3)> = None;
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(NP_EPA_MAX_EDGES);
    for _ in 0..96 {
        let mut best_idx = None;
        let mut bd = f64::MAX;
        for (fi, f) in faces.iter().enumerate() {
            if f.alive && f.d < bd {
                bd = f.d;
                best_idx = Some(fi);
            }
        }
        let Some(best_idx) = best_idx else {
            break;
        };
        if bd >= 1e30 {
            break;
        }
        let (i, j, k) = (
            faces[best_idx].v[0],
            faces[best_idx].v[1],
            faces[best_idx].v[2],
        );
        let n = faces[best_idx].n;
        let p_proj = n * bd;
        let v0 = verts_w[j] - verts_w[i];
        let v1 = verts_w[k] - verts_w[i];
        let v2 = p_proj - verts_w[i];
        let d00 = v0.norm_sq();
        let d01 = v0.dot(v1);
        let d11 = v1.norm_sq();
        let d20 = v2.dot(v0);
        let d21 = v2.dot(v1);
        let den = d00 * d11 - d01 * d01;
        let (lv, lw) = if den > 1e-30 {
            ((d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den)
        } else {
            (1.0 / 3.0, 1.0 / 3.0)
        };
        let lu = 1.0 - lv - lw;
        let wa = verts_a[i] * lu + verts_a[j] * lv + verts_a[k] * lw;
        let wb = wa - p_proj;
        best_out = Some((bd.max(0.0), n, wa, wb));

        let a = sa.support_core_world(pa, ra, n);
        let w = a - sb.support_core_world(pb, rb, -n);
        let dw = w.dot(n);
        if dw - bd <= 1e-9 + 1e-8 * bd.abs() {
            break;
        }
        if verts_w.len() >= NP_EPA_MAX_VERTS {
            break;
        }
        if verts_w.iter().any(|&ex| (ex - w).norm_sq() < 1e-22) {
            break;
        }
        let iw = verts_w.len();
        verts_w.push(w);
        verts_a.push(a);

        edges.clear();
        let mut overflow = false;
        for fi in 0..faces.len() {
            if !faces[fi].alive {
                continue;
            }
            if faces[fi].n.dot(w - verts_w[faces[fi].v[0]]) <= 1e-10 && fi != best_idx {
                continue;
            }
            faces[fi].alive = false;
            let fv = faces[fi].v;
            for e in 0..3 {
                let u = fv[e];
                let vv = fv[(e + 1) % 3];
                if let Some(pos) = edges
                    .iter()
                    .position(|&(eu, ev)| (eu == vv && ev == u) || (eu == u && ev == vv))
                {
                    edges.swap_remove(pos);
                } else if edges.len() < NP_EPA_MAX_EDGES {
                    edges.push((u, vv));
                } else {
                    overflow = true;
                    break;
                }
            }
            if overflow {
                break;
            }
        }
        if overflow {
            break;
        }
        for &(eu, ev) in &edges {
            if !add_face(&mut faces, &verts_w, eu, ev, iw) {
                overflow = true;
                break;
            }
        }
        if overflow {
            break;
        }
    }
    best_out
}

fn collide_gjk_epa(
    sa: &NpShape,
    pa: Vec3,
    ra: Mat3,
    sb: &NpShape,
    pb: Vec3,
    rb: Mat3,
    margin: f64,
) -> NpContactManifold {
    let g = gjk_core(sa, pa, ra, sb, pb, rb);
    let rad_a = sa.round_radius();
    let rad_b = sb.round_radius();
    let (n, pen, wa, wb) = if !g.overlap && g.dist > 1e-10 {
        let n = (g.pb - g.pa) / g.dist;
        let sep = g.dist - rad_a - rad_b;
        if sep > margin {
            return NpContactManifold::empty();
        }
        (n, -sep, g.pa + n * rad_a, g.pb - n * rad_b)
    } else if let Some((depth, n, ea, eb)) = epa_core(sa, pa, ra, sb, pb, rb, &g.simplex) {
        (n, depth + rad_a + rad_b, ea + n * rad_a, eb - n * rad_b)
    } else {
        let n = (pb - pa).normalized_or(Vec3::EZ);
        let wa = sa.support_core_world(pa, ra, n) + n * rad_a;
        let wb = sb.support_core_world(pb, rb, -n) - n * rad_b;
        let pen = (wa - wb).dot(n);
        if pen < -margin {
            return NpContactManifold::empty();
        }
        (n, pen, wa, wb)
    };
    NpContactManifold::from_single(0.5 * (wa + wb), n, pen)
}

// ---------------------------------------------------------------------------
// Public narrowphase entry points
// ---------------------------------------------------------------------------

/// Compute a contact manifold of up to 4 points between `shape_a` at `pose_a`
/// and `shape_b` at `pose_b` within speculative proximity distance `margin >= 0`.
///
/// All contact normals point **from shape A toward shape B**. Degenerate shapes,
/// non-finite poses, and `NaN`/`Inf` margins safely return an empty manifold.
pub fn detect_pair_manifold(
    shape_a: &NpShape,
    pose_a: Se3,
    shape_b: &NpShape,
    pose_b: Se3,
    margin: f64,
) -> NpContactManifold {
    if !margin.is_finite()
        || !shape_a.is_valid()
        || !shape_b.is_valid()
        || !vec3_is_finite(pose_a.pos)
        || !quat_is_finite(pose_a.rot)
        || !vec3_is_finite(pose_b.pos)
        || !quat_is_finite(pose_b.rot)
    {
        return NpContactManifold::empty();
    }
    let margin = margin.max(0.0);
    let pa = pose_a.pos;
    let pb = pose_b.pos;
    // Build rotation matrices lazily so sphere poses skip quaternion normalization and Mat3 build.
    let qa = pose_a.rot;
    let qb = pose_b.rot;

    match (*shape_a, *shape_b) {
        (NpShape::Plane { .. }, NpShape::Plane { .. }) => NpContactManifold::empty(),

        // Sphere pairs
        (NpShape::Sphere { radius: r1 }, NpShape::Sphere { radius: r2 }) => {
            sphere_sphere(pa, r1, pb, r2, margin)
        }
        (NpShape::Sphere { radius }, NpShape::Plane { normal, offset }) => {
            let rb = sanitize_rot_mat3(qb);
            let Some((np, dp)) = plane_world(pb, rb, normal, offset) else {
                return NpContactManifold::empty();
            };
            sphere_plane(pa, radius, np, dp, margin)
        }
        (NpShape::Plane { normal, offset }, NpShape::Sphere { radius }) => {
            let ra = sanitize_rot_mat3(qa);
            let Some((np, dp)) = plane_world(pa, ra, normal, offset) else {
                return NpContactManifold::empty();
            };
            sphere_plane(pb, radius, np, dp, margin).flipped()
        }
        (NpShape::Sphere { radius }, NpShape::Box { half_extents }) => {
            let rb = sanitize_rot_mat3(qb);
            let mut m = NpContactManifold::empty();
            if let Some(pt) = sphere_box_local(pa, radius, pb, rb, half_extents, margin) {
                m.push(pt);
            }
            m
        }
        (NpShape::Box { half_extents }, NpShape::Sphere { radius }) => {
            let ra = sanitize_rot_mat3(qa);
            let mut m = NpContactManifold::empty();
            if let Some(pt) = sphere_box_local(pb, radius, pa, ra, half_extents, margin) {
                m.push(pt);
            }
            m.flipped()
        }
        (
            NpShape::Sphere { radius: rs },
            NpShape::Capsule {
                radius: rc,
                half_height: hc,
            },
        ) => {
            let rb = sanitize_rot_mat3(qb);
            round_round(pa, Mat3::IDENTITY, rs, 0.0, pb, rb, rc, hc, margin)
        }
        (
            NpShape::Capsule {
                radius: rc,
                half_height: hc,
            },
            NpShape::Sphere { radius: rs },
        ) => {
            let ra = sanitize_rot_mat3(qa);
            round_round(pa, ra, rc, hc, pb, Mat3::IDENTITY, rs, 0.0, margin)
        }
        (
            NpShape::Sphere { radius: rs },
            NpShape::Cylinder {
                radius: rc,
                half_height: hc,
            },
        ) => {
            let rb = sanitize_rot_mat3(qb);
            sphere_cylinder(pa, rs, pb, rb, rc, hc, margin)
        }
        (
            NpShape::Cylinder {
                radius: rc,
                half_height: hc,
            },
            NpShape::Sphere { radius: rs },
        ) => {
            let ra = sanitize_rot_mat3(qa);
            sphere_cylinder(pb, rs, pa, ra, rc, hc, margin).flipped()
        }

        // Capsule pairs
        (
            NpShape::Capsule {
                radius,
                half_height,
            },
            NpShape::Plane { normal, offset },
        ) => {
            let ra = sanitize_rot_mat3(qa);
            let rb = sanitize_rot_mat3(qb);
            let Some((np, dp)) = plane_world(pb, rb, normal, offset) else {
                return NpContactManifold::empty();
            };
            capsule_plane(pa, ra, radius, half_height, np, dp, margin)
        }
        (
            NpShape::Plane { normal, offset },
            NpShape::Capsule {
                radius,
                half_height,
            },
        ) => {
            let ra = sanitize_rot_mat3(qa);
            let rb = sanitize_rot_mat3(qb);
            let Some((np, dp)) = plane_world(pa, ra, normal, offset) else {
                return NpContactManifold::empty();
            };
            capsule_plane(pb, rb, radius, half_height, np, dp, margin).flipped()
        }
        (
            NpShape::Capsule {
                radius: r1,
                half_height: h1,
            },
            NpShape::Capsule {
                radius: r2,
                half_height: h2,
            },
        ) => {
            let ra = sanitize_rot_mat3(qa);
            let rb = sanitize_rot_mat3(qb);
            round_round(pa, ra, r1, h1, pb, rb, r2, h2, margin)
        }
        (
            NpShape::Capsule {
                radius,
                half_height,
            },
            NpShape::Box { half_extents },
        ) => {
            let ra = sanitize_rot_mat3(qa);
            let rb = sanitize_rot_mat3(qb);
            capsule_box(pa, ra, radius, half_height, pb, rb, half_extents, margin)
        }
        (
            NpShape::Box { half_extents },
            NpShape::Capsule {
                radius,
                half_height,
            },
        ) => {
            let ra = sanitize_rot_mat3(qa);
            let rb = sanitize_rot_mat3(qb);
            capsule_box(pb, rb, radius, half_height, pa, ra, half_extents, margin).flipped()
        }

        // Box pairs
        (NpShape::Box { half_extents }, NpShape::Plane { normal, offset }) => {
            let ra = sanitize_rot_mat3(qa);
            let rb = sanitize_rot_mat3(qb);
            let Some((np, dp)) = plane_world(pb, rb, normal, offset) else {
                return NpContactManifold::empty();
            };
            box_plane(pa, ra, half_extents, np, dp, margin)
        }
        (NpShape::Plane { normal, offset }, NpShape::Box { half_extents }) => {
            let ra = sanitize_rot_mat3(qa);
            let rb = sanitize_rot_mat3(qb);
            let Some((np, dp)) = plane_world(pa, ra, normal, offset) else {
                return NpContactManifold::empty();
            };
            box_plane(pb, rb, half_extents, np, dp, margin).flipped()
        }
        (
            NpShape::Box { half_extents: ha },
            NpShape::Box { half_extents: hb },
        ) => {
            let ra = sanitize_rot_mat3(qa);
            let rb = sanitize_rot_mat3(qb);
            box_box_sat(pa, ra, ha, pb, rb, hb, margin)
        }

        // Cylinder-Plane
        (
            NpShape::Cylinder {
                radius,
                half_height,
            },
            NpShape::Plane { normal, offset },
        ) => {
            let ra = sanitize_rot_mat3(qa);
            let rb = sanitize_rot_mat3(qb);
            let Some((np, dp)) = plane_world(pb, rb, normal, offset) else {
                return NpContactManifold::empty();
            };
            cylinder_plane(pa, ra, radius, half_height, np, dp, margin)
        }
        (
            NpShape::Plane { normal, offset },
            NpShape::Cylinder {
                radius,
                half_height,
            },
        ) => {
            let ra = sanitize_rot_mat3(qa);
            let rb = sanitize_rot_mat3(qb);
            let Some((np, dp)) = plane_world(pa, ra, normal, offset) else {
                return NpContactManifold::empty();
            };
            cylinder_plane(pb, rb, radius, half_height, np, dp, margin).flipped()
        }

        // Remaining convex pairs (Capsule-Cylinder, Box-Cylinder, Cylinder-Cylinder)
        _ => {
            let ra = sanitize_rot_mat3(qa);
            let rb = sanitize_rot_mat3(qb);
            collide_gjk_epa(shape_a, pa, ra, shape_b, pb, rb, margin)
        }
    }
}

#[inline]
fn eval_query_pair(
    pair: &NpQueryPair,
    filter: Option<&CollisionFilter>,
    default_margin: f64,
) -> Option<NpPairResult> {
    let override_params = if let Some(f) = filter {
        let decision = f.evaluate(pair.body_a, pair.body_b);
        if !decision.collides {
            return None;
        }
        decision.override_params
    } else {
        None
    };
    let eff_margin = override_params
        .map(|ov| ov.effective_margin(default_margin))
        .unwrap_or(default_margin);
    let manifold = detect_pair_manifold(
        &pair.shape_a,
        pair.pose_a,
        &pair.shape_b,
        pair.pose_b,
        eff_margin,
    );
    if manifold.is_empty() {
        return None;
    }
    Some(NpPairResult {
        body_a: pair.body_a,
        body_b: pair.body_b,
        manifold,
        override_params,
    })
}

/// Evaluate a batch of narrowphase queries in parallel using `std::thread::scope`,
/// applying an optional [`CollisionFilter`] and per-pair margin overrides.
///
/// Returns only non-filtered pairs that produced at least one contact point,
/// preserving deterministic input order.
pub fn detect_manifolds_batch(
    pairs: &[NpQueryPair],
    filter: Option<&CollisionFilter>,
    margin: f64,
) -> Vec<NpPairResult> {
    if pairs.is_empty() {
        return Vec::new();
    }
    let n_threads = if pairs.len() < NP_PARALLEL_THRESHOLD {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(pairs.len())
            .max(1)
    };
    if n_threads == 1 {
        let mut out = Vec::new();
        for pair in pairs {
            if let Some(res) = eval_query_pair(pair, filter, margin) {
                out.push(res);
            }
        }
        return out;
    }

    let chunk_size = (pairs.len() + n_threads - 1) / n_threads;
    let chunk_results: Vec<Vec<NpPairResult>> = std::thread::scope(|scope| {
        let handles: Vec<_> = pairs
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    let mut local = Vec::new();
                    for pair in chunk {
                        if let Some(res) = eval_query_pair(pair, filter, margin) {
                            local.push(res);
                        }
                    }
                    local
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });

    let total: usize = chunk_results.iter().map(|v| v.len()).sum();
    let mut out = Vec::with_capacity(total);
    for mut local in chunk_results {
        out.append(&mut local);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::CollisionGroupMask;

    fn assert_close(a: f64, b: f64, tol: f64, msg: &str) {
        assert!(
            (a - b).abs() <= tol,
            "{msg}: got {a:.12}, expected {b:.12} (diff {:.3e})",
            (a - b).abs()
        );
    }

    fn assert_vec_close(a: Vec3, b: Vec3, tol: f64, msg: &str) {
        assert!(
            (a - b).norm() <= tol,
            "{msg}: got {:?}, expected {:?} (err {:.3e})",
            a.0,
            b.0,
            (a - b).norm()
        );
    }

    fn assert_symmetry(a: &NpShape, pa: Se3, b: &NpShape, pb: Se3, margin: f64, label: &str) {
        let m_ab = detect_pair_manifold(a, pa, b, pb, margin);
        let m_ba = detect_pair_manifold(b, pb, a, pa, margin);
        assert_eq!(m_ab.len(), m_ba.len(), "{label}: count mismatch");
        for p in m_ab.as_slice() {
            let found = m_ba.as_slice().iter().any(|q| {
                (p.point - q.point).norm() < 1e-8
                    && (p.normal + q.normal).norm() < 1e-8
                    && (p.penetration - q.penetration).abs() < 1e-8
            });
            assert!(
                found,
                "{label}: asymmetric contact p=({:?}, n={:?}, pen={}) vs {:?}",
                p.point.0,
                p.normal.0,
                p.penetration,
                m_ba.as_slice()
            );
        }
    }

    #[test]
    fn test_sphere_all_analytical_pairs_and_symmetry() {
        let id = Se3::IDENTITY;
        let sph = NpShape::sphere(0.5);

        // 1. Sphere-Sphere
        let s2 = NpShape::sphere(0.3);
        let pb = Se3::new(Vec3::new(0.6, 0.0, 0.0), Quat::IDENTITY);
        let m = detect_pair_manifold(&sph, id, &s2, pb, 0.0);
        assert_eq!(m.len(), 1);
        assert_close(m.points[0].penetration, 0.2, 1e-12, "sph-sph pen");
        assert_vec_close(m.points[0].normal, Vec3::EX, 1e-12, "sph-sph n");
        assert_vec_close(m.points[0].point, Vec3::new(0.4, 0.0, 0.0), 1e-12, "sph-sph pt");
        assert_symmetry(&sph, id, &s2, pb, 0.01, "sph-sph");

        // 2. Sphere-Plane
        let plane = NpShape::plane(Vec3::EZ, 0.0);
        let pa = Se3::new(Vec3::new(1.0, -2.0, 0.4), Quat::IDENTITY);
        let m = detect_pair_manifold(&sph, pa, &plane, id, 0.0);
        assert_eq!(m.len(), 1);
        assert_close(m.points[0].penetration, 0.1, 1e-12, "sph-plane pen");
        assert_vec_close(m.points[0].normal, -Vec3::EZ, 1e-12, "sph-plane n");
        assert_vec_close(m.points[0].point, Vec3::new(1.0, -2.0, -0.05), 1e-12, "sph-plane pt");
        assert_symmetry(&sph, pa, &plane, id, 0.0, "sph-plane");

        // 3. Sphere-Box (outside & center-inside)
        let bx = NpShape::box_shape(Vec3::new(1.0, 1.0, 1.0));
        let p_out = Se3::new(Vec3::new(1.3, 0.0, 0.0), Quat::IDENTITY);
        let m = detect_pair_manifold(&sph, p_out, &bx, id, 0.0);
        assert_eq!(m.len(), 1);
        assert_close(m.points[0].penetration, 0.2, 1e-12, "sph-box pen");
        assert_vec_close(m.points[0].normal, -Vec3::EX, 1e-12, "sph-box n");
        assert_symmetry(&sph, p_out, &bx, id, 0.0, "sph-box");

        let p_in = Se3::new(Vec3::new(0.8, 0.0, 0.0), Quat::IDENTITY);
        let m_in = detect_pair_manifold(&sph, p_in, &bx, id, 0.0);
        assert_eq!(m_in.len(), 1);
        assert_close(m_in.points[0].penetration, 0.7, 1e-12, "sph-box inside pen");
        assert_vec_close(m_in.points[0].normal, -Vec3::EX, 1e-12, "sph-box inside n");
        assert_symmetry(&sph, p_in, &bx, id, 0.0, "sph-box inside");

        // 4. Sphere-Capsule
        let cap = NpShape::capsule(0.2, 0.5);
        let p_sc = Se3::new(Vec3::new(0.55, 0.0, 0.3), Quat::IDENTITY);
        let m_sc = detect_pair_manifold(&sph, p_sc, &cap, id, 0.0);
        assert_eq!(m_sc.len(), 1);
        assert_close(m_sc.points[0].penetration, 0.15, 1e-12, "sph-cap pen");
        assert_vec_close(m_sc.points[0].normal, -Vec3::EX, 1e-12, "sph-cap n");
        assert_symmetry(&sph, p_sc, &cap, id, 0.0, "sph-cap");

        // 5. Sphere-Cylinder (barrel, cap, rim, and center-inside)
        let cyl = NpShape::cylinder(0.4, 0.6);
        let p_bar = Se3::new(Vec3::new(0.7, 0.0, 0.1), Quat::IDENTITY);
        let m_bar = detect_pair_manifold(&sph, p_bar, &cyl, id, 0.0);
        assert_eq!(m_bar.len(), 1);
        assert_close(m_bar.points[0].penetration, 0.2, 1e-12, "sph-cyl barrel pen");
        assert_vec_close(m_bar.points[0].normal, -Vec3::EX, 1e-12, "sph-cyl barrel n");
        assert_symmetry(&sph, p_bar, &cyl, id, 0.0, "sph-cyl barrel");

        let p_top = Se3::new(Vec3::new(0.1, 0.0, 0.9), Quat::IDENTITY);
        let m_top = detect_pair_manifold(&sph, p_top, &cyl, id, 0.0);
        assert_eq!(m_top.len(), 1);
        assert_close(m_top.points[0].penetration, 0.2, 1e-12, "sph-cyl cap pen");
        assert_vec_close(m_top.points[0].normal, -Vec3::EZ, 1e-12, "sph-cyl cap n");

        let p_rim = Se3::new(Vec3::new(0.7, 0.0, 1.0), Quat::IDENTITY);
        let m_rim = detect_pair_manifold(&sph, p_rim, &cyl, id, 0.0);
        assert_eq!(m_rim.len(), 1);
        assert_close(m_rim.points[0].penetration, 0.0, 1e-12, "sph-cyl rim touch");
        assert_vec_close(
            m_rim.points[0].normal,
            Vec3::new(-0.6, 0.0, -0.8),
            1e-12,
            "sph-cyl rim n",
        );

        let p_ci = Se3::new(Vec3::new(0.0, 0.0, 0.5), Quat::IDENTITY);
        let m_ci = detect_pair_manifold(&sph, p_ci, &cyl, id, 0.0);
        assert_eq!(m_ci.len(), 1);
        assert_close(m_ci.points[0].penetration, 0.6, 1e-12, "sph-cyl inside pen");
        assert_vec_close(m_ci.points[0].normal, -Vec3::EZ, 1e-12, "sph-cyl inside n");
    }

    #[test]
    fn test_capsule_plane_capsule_and_box_pairs() {
        let id = Se3::IDENTITY;
        let plane = NpShape::plane(Vec3::EZ, 0.0);
        let cap = NpShape::capsule(0.1, 0.4);

        // Horizontal capsule on plane -> 2-point contact
        let q_horiz = Quat::from_axis_angle(Vec3::EY, 0.5 * PI);
        let p_horiz = Se3::new(Vec3::new(0.0, 0.0, 0.08), q_horiz);
        let m_cp = detect_pair_manifold(&cap, p_horiz, &plane, id, 0.0);
        assert_eq!(m_cp.len(), 2);
        for pt in m_cp.as_slice() {
            assert_close(pt.penetration, 0.02, 1e-12, "cap-plane pen");
            assert_vec_close(pt.normal, -Vec3::EZ, 1e-12, "cap-plane n");
        }
        assert_symmetry(&cap, p_horiz, &plane, id, 0.0, "cap-plane");

        // Parallel overlapping capsules -> 2-point contact
        let p_c2 = Se3::new(Vec3::new(0.0, 0.16, 0.0), Quat::IDENTITY);
        let m_cc = detect_pair_manifold(&cap, id, &cap, p_c2, 0.0);
        assert_eq!(m_cc.len(), 2);
        for pt in m_cc.as_slice() {
            assert_close(pt.penetration, 0.04, 1e-12, "cap-cap parallel pen");
            assert_vec_close(pt.normal, Vec3::EY, 1e-12, "cap-cap parallel n");
        }
        assert_symmetry(&cap, id, &cap, p_c2, 0.0, "cap-cap parallel");

        // Skew crossed capsules (A along Z, B along X separated by +0.15 in Y) -> 1-point contact
        let p_cross = Se3::new(Vec3::new(0.0, 0.15, 0.0), q_horiz);
        let m_cr = detect_pair_manifold(&cap, id, &cap, p_cross, 0.0);
        assert_eq!(m_cr.len(), 1);
        assert_close(m_cr.points[0].penetration, 0.05, 1e-12, "cap-cap cross pen");
        assert_vec_close(m_cr.points[0].normal, Vec3::EY, 1e-12, "cap-cap cross n");

        // Capsule-Box: horizontal resting flat on top face -> 2-point contact
        let bx = NpShape::box_shape(Vec3::new(1.0, 1.0, 0.5));
        let p_cb_flat = Se3::new(Vec3::new(0.0, 0.0, 0.57), q_horiz);
        let m_cb = detect_pair_manifold(&cap, p_cb_flat, &bx, id, 0.0);
        assert_eq!(m_cb.len(), 2);
        for pt in m_cb.as_slice() {
            assert_close(pt.penetration, 0.03, 1e-12, "cap-box flat pen");
            assert_vec_close(pt.normal, -Vec3::EZ, 1e-12, "cap-box flat n");
        }
        assert_symmetry(&cap, p_cb_flat, &bx, id, 0.0, "cap-box flat");

        // Capsule-Box: core penetrating top face while horizontal -> 2-point contact
        let p_cb_in = Se3::new(Vec3::new(0.0, 0.0, 0.45), q_horiz);
        let m_cbi = detect_pair_manifold(&cap, p_cb_in, &bx, id, 0.0);
        assert_eq!(m_cbi.len(), 2);
        for pt in m_cbi.as_slice() {
            assert_close(pt.penetration, 0.15, 1e-12, "cap-box core-in pen");
            assert_vec_close(pt.normal, -Vec3::EZ, 1e-12, "cap-box core-in n");
        }

        // Capsule-Box: tilted poking top face -> exact 1-point contact
        let q_tilt = Quat::from_axis_angle(Vec3::EY, 0.25 * PI);
        let p_cb_tilt = Se3::new(Vec3::new(0.0, 0.0, 0.5 + 0.4 * 0.5_f64.sqrt() + 0.06), q_tilt);
        let m_cbt = detect_pair_manifold(&cap, p_cb_tilt, &bx, id, 0.0);
        assert_eq!(m_cbt.len(), 1);
        assert_close(m_cbt.points[0].penetration, 0.04, 1e-12, "cap-box tilt pen");
        assert_vec_close(m_cbt.points[0].normal, -Vec3::EZ, 1e-12, "cap-box tilt n");
    }

    #[test]
    fn test_box_plane_and_box_box_4pt_manifold_stability() {
        let id = Se3::IDENTITY;
        let plane = NpShape::plane(Vec3::EZ, 0.0);
        let bx = NpShape::box_shape(Vec3::new(0.5, 0.5, 0.5));

        // Box resting flat on plane -> exact 4-point corner manifold
        let p_bp = Se3::new(Vec3::new(0.0, 0.0, 0.48), id.rot);
        let m_bp = detect_pair_manifold(&bx, p_bp, &plane, id, 0.0);
        assert_eq!(m_bp.len(), 4);
        for pt in m_bp.as_slice() {
            assert_close(pt.penetration, 0.02, 1e-12, "box-plane pen");
            assert_vec_close(pt.normal, -Vec3::EZ, 1e-12, "box-plane n");
        }
        assert_symmetry(&bx, p_bp, &plane, id, 0.0, "box-plane");

        // Box-Box face-on-face stack -> stable 4-point manifold
        let p_top = Se3::new(Vec3::new(0.05, -0.05, 0.97), Quat::IDENTITY);
        let m_bb = detect_pair_manifold(&bx, id, &bx, p_top, 0.0);
        assert_eq!(m_bb.len(), 4, "box-box face stack must produce 4 clipped points");
        for pt in m_bb.as_slice() {
            assert_close(pt.penetration, 0.03, 1e-12, "box-box pen");
            assert_vec_close(pt.normal, Vec3::EZ, 1e-12, "box-box n");
        }
        assert_symmetry(&bx, id, &bx, p_top, 0.0, "box-box");

        // Check centroid of the 4 clipped points sits at the center of the XY overlap region!
        let mut cx = 0.0;
        let mut cy = 0.0;
        for pt in m_bb.as_slice() {
            cx += pt.point.x();
            cy += pt.point.y();
        }
        assert_close(cx / 4.0, 0.025, 1e-8, "box-box overlap center x");
        assert_close(cy / 4.0, -0.025, 1e-8, "box-box overlap center y");

        // Box-Box rotated 45 deg around Z -> octagonal intersection reduced to 4 wide corners
        let p_rot = Se3::new(
            Vec3::new(0.0, 0.0, 0.98),
            Quat::from_axis_angle(Vec3::EZ, 0.25 * PI),
        );
        let m_rot = detect_pair_manifold(&bx, id, &bx, p_rot, 0.0);
        assert_eq!(m_rot.len(), 4);
        for pt in m_rot.as_slice() {
            assert_close(pt.penetration, 0.02, 1e-12, "box-box rot pen");
            assert_vec_close(pt.normal, Vec3::EZ, 1e-12, "box-box rot n");
        }
    }

    #[test]
    fn test_cylinder_plane_upright_horizontal_and_tilted() {
        let id = Se3::IDENTITY;
        let plane = NpShape::plane(Vec3::EZ, 0.0);
        let cyl = NpShape::cylinder(0.25, 0.5);

        // Upright flat cap on plane -> 4 rim points
        let p_up = Se3::new(Vec3::new(0.0, 0.0, 0.48), Quat::IDENTITY);
        let m_up = detect_pair_manifold(&cyl, p_up, &plane, id, 0.0);
        assert_eq!(m_up.len(), 4);
        for pt in m_up.as_slice() {
            assert_close(pt.penetration, 0.02, 1e-12, "cyl-plane upright pen");
            assert_vec_close(pt.normal, -Vec3::EZ, 1e-12, "cyl-plane upright n");
            assert_close(pt.point.x().hypot(pt.point.y()), 0.25, 1e-12, "rim radius");
        }
        assert_symmetry(&cyl, p_up, &plane, id, 0.0, "cyl-plane upright");

        // Horizontal cylinder lying on its barrel -> 2 line contact points
        let q_h = Quat::from_axis_angle(Vec3::EY, 0.5 * PI);
        let p_h = Se3::new(Vec3::new(0.0, 0.0, 0.22), q_h);
        let m_h = detect_pair_manifold(&cyl, p_h, &plane, id, 0.0);
        assert_eq!(m_h.len(), 2);
        for pt in m_h.as_slice() {
            assert_close(pt.penetration, 0.03, 1e-12, "cyl-plane horiz pen");
            assert_vec_close(pt.normal, -Vec3::EZ, 1e-12, "cyl-plane horiz n");
        }

        // Tilted cylinder by angle theta: exact lowest point height = pz - (r*|sin(th)| + hh*|cos(th)|)
        let theta = 0.55_f64;
        let lowest_offset = 0.25 * theta.sin().abs() + 0.5 * theta.cos().abs();
        let p_tilt = Se3::new(
            Vec3::new(0.0, 0.0, lowest_offset - 0.04),
            Quat::from_axis_angle(Vec3::EY, theta),
        );
        let m_t = detect_pair_manifold(&cyl, p_tilt, &plane, id, 0.0);
        assert_eq!(m_t.len(), 1);
        assert_close(m_t.points[0].penetration, 0.04, 1e-12, "cyl-plane tilt pen");
        assert_vec_close(m_t.points[0].normal, -Vec3::EZ, 1e-12, "cyl-plane tilt n");
        assert_symmetry(&cyl, p_tilt, &plane, id, 0.0, "cyl-plane tilted");

        // Also smoke-test GJK+EPA cylinder-cylinder overlap
        let m_cc = detect_pair_manifold(
            &cyl,
            id,
            &cyl,
            Se3::new(Vec3::new(0.42, 0.0, 0.0), Quat::IDENTITY),
            0.0,
        );
        assert_eq!(m_cc.len(), 1);
        assert_close(m_cc.points[0].penetration, 0.08, 1e-6, "cyl-cyl gjk/epa pen");
        assert_vec_close(m_cc.points[0].normal, Vec3::EX, 1e-4, "cyl-cyl gjk/epa n");
    }

    #[test]
    fn test_degenerate_inputs_and_parallel_batch_with_filter() {
        let id = Se3::IDENTITY;
        let valid_sph = NpShape::sphere(0.2);
        let bad_sph = NpShape::sphere(0.0);
        let neg_box = NpShape::box_shape(Vec3::new(0.1, -0.2, 0.3));
        let zero_plane = NpShape::plane(Vec3::ZERO, 0.0);
        let nan_pose = Se3::new(Vec3::new(f64::NAN, 0.0, 0.0), Quat::IDENTITY);
        let zero_quat_pose = Se3::new(Vec3::new(0.2, 0.0, 0.0), Quat::new(0.0, 0.0, 0.0, 0.0));

        assert!(detect_pair_manifold(&bad_sph, id, &valid_sph, id, 0.0).is_empty());
        assert!(detect_pair_manifold(&neg_box, id, &valid_sph, id, 0.0).is_empty());
        assert!(detect_pair_manifold(&zero_plane, id, &valid_sph, id, 0.0).is_empty());
        assert!(detect_pair_manifold(&valid_sph, nan_pose, &valid_sph, id, 0.0).is_empty());
        assert!(detect_pair_manifold(&valid_sph, id, &valid_sph, id, f64::NAN).is_empty());
        assert!(detect_pair_manifold(&zero_plane, id, &zero_plane, id, 0.0).is_empty());
        // Zero quaternion sanitizes to identity rather than producing NaNs
        let m_zq = detect_pair_manifold(&valid_sph, id, &valid_sph, zero_quat_pose, 0.0);
        assert_eq!(m_zq.len(), 1);
        assert_close(m_zq.points[0].penetration, 0.2, 1e-12, "zero quat fallback");

        // Parallel batch (> NP_PARALLEL_THRESHOLD = 256) with CollisionFilter + margin override
        let mut filter = CollisionFilter::new();
        filter.exclude_pair(0, 1);
        filter.set_mask(10, CollisionGroupMask::new(0b10, 0b10, 0));
        filter.set_mask(11, CollisionGroupMask::new(0b01, 0b01, 0));
        filter.set_pair_override(
            20,
            21,
            PairOverride {
                margin: Some(0.15),
                ..PairOverride::default()
            },
        );

        let mut pairs = Vec::with_capacity(300);
        // Pair 0: excluded despite overlapping
        pairs.push(NpQueryPair {
            body_a: 0,
            body_b: 1,
            shape_a: valid_sph,
            pose_a: id,
            shape_b: valid_sph,
            pose_b: Se3::new(Vec3::new(0.1, 0.0, 0.0), Quat::IDENTITY),
        });
        // Pair 1: bitmask mismatch despite overlapping
        pairs.push(NpQueryPair {
            body_a: 10,
            body_b: 11,
            shape_a: valid_sph,
            pose_a: id,
            shape_b: valid_sph,
            pose_b: Se3::new(Vec3::new(0.1, 0.0, 0.0), Quat::IDENTITY),
        });
        // Pair 2: separated by 0.10 (> default margin 0.0) but inside override margin 0.15!
        pairs.push(NpQueryPair {
            body_a: 20,
            body_b: 21,
            shape_a: valid_sph,
            pose_a: id,
            shape_b: valid_sph,
            pose_b: Se3::new(Vec3::new(0.50, 0.0, 0.0), Quat::IDENTITY),
        });
        for i in 0..297u32 {
            pairs.push(NpQueryPair {
                body_a: 100 + 2 * i,
                body_b: 101 + 2 * i,
                shape_a: valid_sph,
                pose_a: id,
                shape_b: valid_sph,
                pose_b: Se3::new(Vec3::new(if i % 2 == 0 { 0.3 } else { 2.0 }, 0.0, 0.0), Quat::IDENTITY),
            });
        }

        let results = detect_manifolds_batch(&pairs, Some(&filter), 0.0);
        // 1 override pair + 149 overlapping even-indexed pairs (0, 2, ..., 296)
        assert_eq!(results.len(), 1 + 149);
        assert_eq!((results[0].body_a, results[0].body_b), (20, 21));
        assert!(results[0].override_params.is_some());
        assert_close(results[0].manifold.points[0].penetration, -0.10, 1e-12, "override margin pen");
        assert_eq!((results[1].body_a, results[1].body_b), (100, 101));
    }
}
