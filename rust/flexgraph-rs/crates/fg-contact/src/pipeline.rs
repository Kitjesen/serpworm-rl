//! Multi-world CPU broadphase + narrowphase collision pipeline.
//!
//! Partitions finite shapes and infinite [`NpShape::Plane`] half-spaces per
//! `world_id`, runs per-world [`SpatialHashGrid`] broadphase over finite AABBs
//! (with automatic fallback for oversized AABBs so huge shapes never stall or
//! overflow grid coordinates), enforces [`CollisionFilter`] bitmasks, symmetric
//! excludes, and [`PairOverride`] parameters, executes analytical narrowphase
//! via [`detect_pair_manifold`], and emits deterministically sorted
//! [`ContactPointRs`] entries partitioned by `world_ranges`.
//!
//! Multi-world scenes (`n_worlds >= 2`) run in parallel using
//! `std::thread::scope` with disjoint per-world [`SpatialHashGrid`] buffers.

use crate::broadphase::SpatialHashGrid;
use crate::filter::{CollisionFilter, CollisionGroupMask, PairOverride};
use crate::narrowphase::{detect_pair_manifold, NpShape};
use fg_math::{Quat, Se3, Vec3};
use fg_sdf::{
    Aabb, CrossSection, FunnelConfig, GridHeightFieldSdf, HeightFieldInterp, RadiusProfile,
    SdfField, SplineKind, SplineTubeSdf, TubeWallMode, MAT_HARD_FLOOR,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

const DEFAULT_CELL_SIZE: f64 = 0.25;
const MAX_GRID_COORD_CELLS: f64 = 1.0e7;
const MAX_GRID_CELLS_PER_BODY: f64 = 512.0;

#[inline]
fn sanitize_nonneg(x: f64) -> f64 {
    if x.is_finite() {
        x.max(0.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_finite(x: f64, fallback: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        fallback
    }
}

#[inline]
fn vec3_is_finite(v: Vec3) -> bool {
    v.x().is_finite() && v.y().is_finite() && v.z().is_finite()
}

#[inline]
fn quat_is_finite(q: Quat) -> bool {
    q.0[0].is_finite() && q.0[1].is_finite() && q.0[2].is_finite() && q.0[3].is_finite()
}

#[inline]
fn pose_is_finite(p: Se3) -> bool {
    vec3_is_finite(p.pos) && quat_is_finite(p.rot) && p.rot.dot(p.rot).is_finite()
}

#[inline]
fn aabb_is_finite(aabb: Aabb) -> bool {
    vec3_is_finite(aabb.min)
        && vec3_is_finite(aabb.max)
        && aabb.min.x() <= aabb.max.x()
        && aabb.min.y() <= aabb.max.y()
        && aabb.min.z() <= aabb.max.z()
}

#[inline]
fn aabb_fits_grid(aabb_union: Aabb, cell_size: f64) -> bool {
    let inv = 1.0 / cell_size;
    for k in 0..3 {
        if (aabb_union.min[k].abs() * inv) > MAX_GRID_COORD_CELLS
            || (aabb_union.max[k].abs() * inv) > MAX_GRID_COORD_CELLS
        {
            return false;
        }
    }
    let ext = aabb_union.extents();
    let nx = (ext.x() * inv).ceil() + 1.0;
    let ny = (ext.y() * inv).ceil() + 1.0;
    let nz = (ext.z() * inv).ceil() + 1.0;
    let cells = nx * ny * nz;
    cells.is_finite() && cells <= MAX_GRID_CELLS_PER_BODY
}

/// Surface contact material properties assigned to a [`PipelineCollider`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PipelineMaterial {
    /// Forward sliding friction coefficient (`>= 0`).
    pub mu_fwd: f64,
    /// Optional backward sliding friction coefficient (`>= 0`); `None` uses symmetric `mu_fwd`.
    #[serde(default)]
    pub mu_bwd: Option<f64>,
    /// Lateral sliding friction coefficient (`>= 0`).
    pub mu_lat: f64,
    /// Torsional friction coefficient (`>= 0`).
    pub mu_torsion: f64,
    /// Coefficient of restitution (`>= 0`).
    pub restitution: f64,
    /// MuJoCo `solref = [timeconst, dampratio]` or `[-stiffness, -damping]`.
    pub solref: [f64; 2],
    /// MuJoCo `solimp = [dmin, dmax, width, midpoint, power]`.
    pub solimp: [f64; 5],
}

impl Default for PipelineMaterial {
    fn default() -> Self {
        Self {
            mu_fwd: 0.6,
            mu_bwd: None,
            mu_lat: 0.6,
            mu_torsion: 0.01,
            restitution: 0.0,
            solref: [0.02, 1.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
        }
    }
}

/// Collider descriptor registered with a [`CollisionPipeline`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PipelineCollider {
    /// Index into the `body_poses` slice passed to collision queries.
    pub body_id: usize,
    /// Simulation world index (`0..n_worlds`); colliders in different worlds never interact.
    pub world_id: usize,
    /// Analytical collision geometry expressed in the collider's local frame.
    pub shape: NpShape,
    /// Transform from the collider local frame to the owning body frame.
    pub local_pose: Se3,
    /// Collision bitmask and visibility group for this collider.
    pub filter: CollisionGroupMask,
    /// Index into the pipeline's `materials` slice (falls back to default if out of bounds).
    pub material_id: usize,
    /// When `true`, static-static pairs involving another static collider are skipped.
    pub is_static: bool,
    /// Extra speculative detection margin in meters (`>= 0`).
    pub margin: f64,
    /// Optional local-frame forward friction axis projected onto the contact tangent plane.
    #[serde(default)]
    pub friction_axis_local: Option<Vec3>,
}

impl Default for PipelineCollider {
    fn default() -> Self {
        Self {
            body_id: 0,
            world_id: 0,
            shape: NpShape::sphere(0.01),
            local_pose: Se3::IDENTITY,
            filter: CollisionGroupMask::default(),
            material_id: 0,
            is_static: false,
            margin: 0.0,
            friction_axis_local: None,
        }
    }
}

/// Serializable SDF terrain specification attached to a [`CollisionPipeline`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PipelineSdfSpec {
    /// Discrete 2D heightfield `z = z_offset + H(x, y)` stored in `ix * ny + iy` order.
    Heightfield {
        nx: usize,
        ny: usize,
        x_range: [f64; 2],
        y_range: [f64; 2],
        z_offset: f64,
        heights: Vec<f64>,
        bicubic: bool,
    },
    /// 3D circular spline tube representing an interior cavity or solid exterior obstacle.
    SplinePipe {
        control_points: Vec<Vec3>,
        radius: f64,
        radius_end: Option<f64>,
        interior_cavity: bool,
        samples: usize,
    },
}

/// Static SDF terrain collider registered with a [`CollisionPipeline`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PipelineSdfCollider {
    pub world_id: usize,
    pub body_id: usize,
    pub material_id: usize,
    pub margin: f64,
    pub spec: PipelineSdfSpec,
}

impl PipelineSdfCollider {
    /// Validate parameters and build a thread-safe [`SdfField`] instance.
    pub fn to_sdf(&self) -> Result<Arc<dyn SdfField>, String> {
        if !self.margin.is_finite() || self.margin < 0.0 {
            return Err(format!(
                "SDF collider margin must be finite and >= 0, got {}",
                self.margin
            ));
        }
        match &self.spec {
            PipelineSdfSpec::Heightfield {
                nx,
                ny,
                x_range,
                y_range,
                z_offset,
                heights,
                bicubic,
            } => {
                if *nx < 2 || *ny < 2 {
                    return Err(format!(
                        "Heightfield requires nx >= 2 and ny >= 2, got {nx}x{ny}"
                    ));
                }
                if !x_range[0].is_finite()
                    || !x_range[1].is_finite()
                    || x_range[1] <= x_range[0]
                {
                    return Err(format!("Heightfield invalid x_range {x_range:?}"));
                }
                if !y_range[0].is_finite()
                    || !y_range[1].is_finite()
                    || y_range[1] <= y_range[0]
                {
                    return Err(format!("Heightfield invalid y_range {y_range:?}"));
                }
                if !z_offset.is_finite() {
                    return Err(format!("Heightfield z_offset must be finite, got {z_offset}"));
                }
                let expected = nx
                    .checked_mul(*ny)
                    .ok_or_else(|| "Heightfield nx * ny overflow".to_string())?;
                if heights.len() != expected {
                    return Err(format!(
                        "Heightfield heights length {} != nx * ny ({expected})",
                        heights.len()
                    ));
                }
                if heights.iter().any(|h| !h.is_finite()) {
                    return Err("Heightfield heights must all be finite".to_string());
                }
                let interp = if *bicubic {
                    HeightFieldInterp::Bicubic
                } else {
                    HeightFieldInterp::Bilinear
                };
                Ok(Arc::new(GridHeightFieldSdf::from_grid(
                    heights.clone(),
                    *nx,
                    *ny,
                    *x_range,
                    *y_range,
                    *z_offset,
                    interp,
                    MAT_HARD_FLOOR,
                    None,
                )))
            }
            PipelineSdfSpec::SplinePipe {
                control_points,
                radius,
                radius_end,
                interior_cavity,
                samples,
            } => {
                if control_points.len() < 2 {
                    return Err(format!(
                        "SplinePipe requires at least 2 control points, got {}",
                        control_points.len()
                    ));
                }
                if control_points.iter().any(|&p| !vec3_is_finite(p)) {
                    return Err("SplinePipe control_points must all be finite".to_string());
                }
                if !radius.is_finite() || *radius <= 0.0 {
                    return Err(format!("SplinePipe radius must be finite and > 0, got {radius}"));
                }
                let profile = match *radius_end {
                    Some(r_end) => {
                        if !r_end.is_finite() || r_end <= 0.0 {
                            return Err(format!(
                                "SplinePipe radius_end must be finite and > 0, got {r_end}"
                            ));
                        }
                        RadiusProfile::LinearTaper {
                            r_start: *radius,
                            r_end,
                        }
                    }
                    None => RadiusProfile::Constant(*radius),
                };
                if *samples < 4 {
                    return Err(format!(
                        "SplinePipe samples must be >= 4, got {samples}"
                    ));
                }
                let wall_mode = if *interior_cavity {
                    TubeWallMode::InteriorCavity
                } else {
                    TubeWallMode::SolidExterior
                };
                Ok(Arc::new(SplineTubeSdf::new(
                    control_points.clone(),
                    SplineKind::CatmullRom { tension: 0.5 },
                    profile,
                    CrossSection::Circular,
                    wall_mode,
                    FunnelConfig::NONE,
                    MAT_HARD_FLOOR,
                    *samples,
                )))
            }
        }
    }
}

/// Single resolved contact point emitted by [`CollisionPipeline`].
///
/// Invariants:
/// - For primitive-primitive pairs, `collider_a < collider_b`.
/// - For static SDF terrain contacts, `collider_a = colliders.len() + sdf_idx` (side A is the
///   static SDF solid and side B is the dynamic collider).
/// - `normal_a_to_b` points from `collider_a` toward `collider_b`.
/// - `penetration > 0` indicates overlap; `penetration <= 0` indicates speculative proximity.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactPointRs {
    pub world_id: usize,
    pub collider_a: usize,
    pub collider_b: usize,
    pub body_a: usize,
    pub body_b: usize,
    pub is_static_a: bool,
    pub is_static_b: bool,
    pub point_world: Vec3,
    pub normal_a_to_b: Vec3,
    pub penetration: f64,
    pub mu_fwd: f64,
    /// Combined backward sliding friction coefficient (`>= 0`; equals `mu_fwd` when symmetric).
    #[serde(default)]
    pub mu_bwd: f64,
    pub mu_lat: f64,
    pub mu_torsion: f64,
    /// Unit tangent-plane forward axis derived from collider `friction_axis_local`, if valid.
    #[serde(default)]
    pub tangent_hint: Option<Vec3>,
    /// `true` when `tangent_hint` comes from `collider_b` (or `b` is dynamic while `a` is static).
    #[serde(default)]
    pub fwd_on_b: bool,
    pub restitution: f64,
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    pub material_a: usize,
    pub material_b: usize,
}

/// Reusable multi-world contact output buffer populated by [`CollisionPipeline`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ContactsBuffer {
    /// Flat contact array grouped contiguously by `world_id`.
    pub contacts: Vec<ContactPointRs>,
    /// Inclusive-start / exclusive-end `(start, end)` range in `contacts` per `world_id`.
    pub world_ranges: Vec<(usize, usize)>,
    /// Total number of narrowphase pair evaluations performed during the last query.
    pub pair_tests: usize,
}

impl ContactsBuffer {
    /// Create an empty reusable contact buffer.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear all stored contacts, world ranges, and counters while retaining capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.contacts.clear();
        self.world_ranges.clear();
        self.pair_tests = 0;
    }

    /// Return the contiguous slice of contacts belonging to `world_id`.
    #[inline]
    pub fn for_world(&self, world_id: usize) -> &[ContactPointRs] {
        let Some(&(start, end)) = self.world_ranges.get(world_id) else {
            return &[];
        };
        if start <= end && end <= self.contacts.len() {
            &self.contacts[start..end]
        } else {
            &[]
        }
    }

    /// Return the maximum positive finite penetration depth across all contacts (`0.0` if none).
    #[inline]
    pub fn max_penetration(&self) -> f64 {
        self.contacts.iter().fold(0.0_f64, |acc, c| {
            if c.penetration.is_finite() {
                acc.max(c.penetration)
            } else {
                acc
            }
        })
    }
}

struct ActiveCollider {
    collider_id: usize,
    pose_1: Se3,
    aabb_0: Aabb,
    aabb_1: Aabb,
    aabb_union: Aabb,
}

#[derive(Clone)]
struct SdfColliderEntry {
    body_id: usize,
    material_id: usize,
    margin: f64,
    sdf: Arc<dyn SdfField>,
}

struct WorldStepCtx<'a> {
    colliders: &'a [PipelineCollider],
    sdf_colliders: &'a [SdfColliderEntry],
    materials: &'a [PipelineMaterial],
    filter: &'a CollisionFilter,
    world_finite: &'a [Vec<usize>],
    world_planes: &'a [Vec<usize>],
    world_sdfs: &'a [Vec<usize>],
    body_ov_margins: &'a HashMap<u32, f64>,
    poses_0: &'a [Se3],
    poses_1: &'a [Se3],
    swept: bool,
    extra_margin: f64,
    cell_size: f64,
}

#[inline]
fn effective_mask(
    filter: &CollisionFilter,
    body_id: usize,
    collider_mask: CollisionGroupMask,
) -> CollisionGroupMask {
    if collider_mask != CollisionGroupMask::default() {
        return collider_mask;
    }
    match u32::try_from(body_id) {
        Ok(id) => filter.mask_of(id),
        Err(_) => collider_mask,
    }
}

#[inline]
fn evaluate_pair_filter_ids(
    filter: &CollisionFilter,
    body_a: usize,
    col_mask_a: CollisionGroupMask,
    body_b: usize,
    col_mask_b: CollisionGroupMask,
) -> Option<Option<PairOverride>> {
    let mask_a = effective_mask(filter, body_a, col_mask_a);
    let mask_b = effective_mask(filter, body_b, col_mask_b);
    if let (Ok(ba), Ok(bb)) = (u32::try_from(body_a), u32::try_from(body_b)) {
        let decision = filter.evaluate_with_masks(ba, mask_a, bb, mask_b);
        if decision.collides {
            Some(decision.override_params)
        } else {
            None
        }
    } else if mask_a.is_compatible_with(mask_b) {
        Some(None)
    } else {
        None
    }
}

#[inline]
fn evaluate_pair_filter(
    filter: &CollisionFilter,
    col_a: &PipelineCollider,
    col_b: &PipelineCollider,
) -> Option<Option<PairOverride>> {
    evaluate_pair_filter_ids(filter, col_a.body_id, col_a.filter, col_b.body_id, col_b.filter)
}

#[inline]
fn project_tangent_hint(axis_local: Vec3, world_rot: Quat, normal: Vec3) -> Option<Vec3> {
    if !vec3_is_finite(axis_local) || axis_local.norm_sq() <= 1e-24 {
        return None;
    }
    let n_sq = normal.norm_sq();
    if !vec3_is_finite(normal) || n_sq <= 1e-24 {
        return None;
    }
    let n = normal / n_sq.sqrt();
    let axis_w = world_rot.normalized().rotate(axis_local);
    let a_sq = axis_w.norm_sq();
    if !vec3_is_finite(axis_w) || !a_sq.is_finite() || a_sq <= 1e-24 {
        return None;
    }
    let proj = axis_w - n * axis_w.dot(n);
    let p_sq = proj.norm_sq();
    if !p_sq.is_finite() || p_sq <= 1e-12 * a_sq {
        return None;
    }
    Some(proj / p_sq.sqrt())
}

#[inline]
fn resolve_tangent_hint_and_owner(
    axis_a: Option<Vec3>,
    rot_a: Quat,
    is_static_a: bool,
    axis_b: Option<Vec3>,
    rot_b: Quat,
    is_static_b: bool,
    normal_a_to_b: Vec3,
) -> (Option<Vec3>, bool) {
    let hint_a = axis_a.and_then(|ax| project_tangent_hint(ax, rot_a, normal_a_to_b));
    let hint_b = axis_b.and_then(|ax| project_tangent_hint(ax, rot_b, normal_a_to_b));
    if is_static_a && !is_static_b {
        if let Some(hb) = hint_b {
            (Some(hb), true)
        } else if let Some(ha) = hint_a {
            (Some(ha), false)
        } else {
            (None, true)
        }
    } else if !is_static_a && is_static_b {
        if let Some(ha) = hint_a {
            (Some(ha), false)
        } else if let Some(hb) = hint_b {
            (Some(hb), true)
        } else {
            (None, false)
        }
    } else if let Some(ha) = hint_a {
        (Some(ha), false)
    } else if let Some(hb) = hint_b {
        (Some(hb), true)
    } else {
        (None, false)
    }
}

fn combine_material_params(
    mat_a: PipelineMaterial,
    mat_b: PipelineMaterial,
    pair_override: Option<PairOverride>,
) -> (f64, f64, f64, f64, f64, [f64; 2], [f64; 5]) {
    let def = PipelineMaterial::default();
    let mut mu_fwd = (sanitize_nonneg(mat_a.mu_fwd) * sanitize_nonneg(mat_b.mu_fwd)).sqrt();
    let eff_bwd_a = sanitize_nonneg(mat_a.mu_bwd.unwrap_or(mat_a.mu_fwd));
    let eff_bwd_b = sanitize_nonneg(mat_b.mu_bwd.unwrap_or(mat_b.mu_fwd));
    let mut mu_bwd = (eff_bwd_a * eff_bwd_b).sqrt();
    let mut mu_lat = (sanitize_nonneg(mat_a.mu_lat) * sanitize_nonneg(mat_b.mu_lat)).sqrt();
    let mut mu_torsion =
        (sanitize_nonneg(mat_a.mu_torsion) * sanitize_nonneg(mat_b.mu_torsion)).sqrt();
    let restitution = sanitize_nonneg(mat_a.restitution).max(sanitize_nonneg(mat_b.restitution));
    let mut solref = [
        0.5 * (sanitize_finite(mat_a.solref[0], def.solref[0])
            + sanitize_finite(mat_b.solref[0], def.solref[0])),
        0.5 * (sanitize_finite(mat_a.solref[1], def.solref[1])
            + sanitize_finite(mat_b.solref[1], def.solref[1])),
    ];
    let mut solimp = [
        0.5 * (sanitize_finite(mat_a.solimp[0], def.solimp[0])
            + sanitize_finite(mat_b.solimp[0], def.solimp[0])),
        0.5 * (sanitize_finite(mat_a.solimp[1], def.solimp[1])
            + sanitize_finite(mat_b.solimp[1], def.solimp[1])),
        0.5 * (sanitize_finite(mat_a.solimp[2], def.solimp[2])
            + sanitize_finite(mat_b.solimp[2], def.solimp[2])),
        0.5 * (sanitize_finite(mat_a.solimp[3], def.solimp[3])
            + sanitize_finite(mat_b.solimp[3], def.solimp[3])),
        0.5 * (sanitize_finite(mat_a.solimp[4], def.solimp[4])
            + sanitize_finite(mat_b.solimp[4], def.solimp[4])),
    ];

    if let Some(ov) = pair_override {
        if let Some([sliding, torsional, _rolling]) = ov.friction {
            if sliding.is_finite() {
                let s = sliding.max(0.0);
                mu_fwd = s;
                mu_bwd = s;
                mu_lat = s;
            }
            if torsional.is_finite() {
                mu_torsion = torsional.max(0.0);
            }
        } else if ov.condim == Some(1) {
            mu_fwd = 0.0;
            mu_bwd = 0.0;
            mu_lat = 0.0;
            mu_torsion = 0.0;
        }
        if let Some(sr) = ov.solref {
            if sr.iter().all(|v| v.is_finite()) {
                solref = sr;
            }
        }
        if let Some(si) = ov.solimp {
            if si.iter().all(|v| v.is_finite()) {
                solimp = si;
            }
        }
    }

    (mu_fwd, mu_bwd, mu_lat, mu_torsion, restitution, solref, solimp)
}

#[derive(Copy, Clone)]
struct SdfHit {
    point_world: Vec3,
    normal: Vec3,
    pen: f64,
    sample_id: u16,
}

/// Select up to 4 spatially well-spread SDF contacts preserving deepest penetration,
/// widest baseline, largest triangle, and largest exterior quad vertex, then sort by
/// `sample_id` for warm-start slot stability.
fn reduce_sdf_hits_to_manifold(hits: &mut Vec<SdfHit>) {
    if hits.len() <= 4 {
        hits.sort_by_key(|h| h.sample_id);
        return;
    }

    let n = hits.len();
    let mut selected = [0usize; 4];

    // 0: deepest penetration (tie-break smaller sample_id).
    let mut i0 = 0usize;
    for i in 1..n {
        if hits[i].pen > hits[i0].pen
            || (hits[i].pen == hits[i0].pen && hits[i].sample_id < hits[i0].sample_id)
        {
            i0 = i;
        }
    }
    selected[0] = i0;
    let p0 = hits[i0].point_world;

    // 1: farthest point from p0.
    let mut i1 = i0;
    let mut best_d2 = -1.0_f64;
    for i in 0..n {
        if i == i0 {
            continue;
        }
        let d2 = (hits[i].point_world - p0).norm_sq();
        if d2 > best_d2 || (d2 == best_d2 && hits[i].pen > hits[i1].pen) {
            best_d2 = d2;
            i1 = i;
        }
    }
    selected[1] = i1;
    let p1 = hits[i1].point_world;
    let e01 = p1 - p0;

    // 2: largest triangle area with edge (p0, p1).
    let mut i2 = i0;
    let mut best_a2 = -1.0_f64;
    for i in 0..n {
        if i == i0 || i == i1 {
            continue;
        }
        let a2 = e01.cross(hits[i].point_world - p0).norm_sq();
        if a2 > best_a2 || (a2 == best_a2 && hits[i].pen > hits[i2].pen) {
            best_a2 = a2;
            i2 = i;
        }
    }
    selected[2] = i2;
    let p2 = hits[i2].point_world;
    let tri_n = e01.cross(p2 - p0);
    let tri_n2 = tri_n.norm_sq();

    // 3: vertex maximizing exterior quad area beyond triangle (p0, p1, p2),
    // falling back to max minimum distance^2 for degenerate/collinear sets.
    let mut i3 = i0;
    let mut best_ext = -1.0_f64;
    let mut best_min_d2 = -1.0_f64;
    let e12 = p2 - p1;
    let e20 = p0 - p2;
    for i in 0..n {
        if i == i0 || i == i1 || i == i2 {
            continue;
        }
        let p = hits[i].point_world;
        let min_d2 = (p - p0)
            .norm_sq()
            .min((p - p1).norm_sq())
            .min((p - p2).norm_sq());
        let ext = if tri_n2 > 1e-24 {
            let s0 = e01.cross(p - p0).dot(tri_n);
            let s1 = e12.cross(p - p1).dot(tri_n);
            let s2 = e20.cross(p - p2).dot(tri_n);
            (-s0).max(-s1).max(-s2).max(0.0)
        } else {
            0.0
        };
        if ext > best_ext + 1e-18
            || ((ext - best_ext).abs() <= 1e-18
                && (min_d2 > best_min_d2 || (min_d2 == best_min_d2 && hits[i].pen > hits[i3].pen)))
        {
            best_ext = ext;
            best_min_d2 = min_d2;
            i3 = i;
        }
    }
    selected[3] = i3;

    let mut out = [hits[selected[0]], hits[selected[1]], hits[selected[2]], hits[selected[3]]];
    out.sort_by_key(|h| h.sample_id);
    hits.clear();
    hits.extend_from_slice(&out);
}

fn collide_shape_with_sdf(
    shape: NpShape,
    pose: Se3,
    sdf: &dyn SdfField,
    eff_margin: f64,
    hits: &mut Vec<SdfHit>,
) {
    hits.clear();
    let rot = pose.rot.normalized();
    let mut push_sample = |local_pt: Vec3, sample_radius: f64, sample_id: u16| {
        let sample_world = pose.pos + rot.rotate(local_pt);
        if !vec3_is_finite(sample_world) {
            return;
        }
        let q = sdf.query(sample_world);
        let n_sq = q.normal.norm_sq();
        if !q.phi.is_finite() || !vec3_is_finite(q.normal) || !n_sq.is_finite() || n_sq <= 1e-24 {
            return;
        }
        let pen = sample_radius - q.phi;
        if pen.is_finite() && pen >= -eff_margin {
            let normal = q.normal / n_sq.sqrt();
            let point_world = sample_world - normal * q.phi;
            if vec3_is_finite(point_world) {
                hits.push(SdfHit {
                    point_world,
                    normal,
                    pen,
                    sample_id,
                });
            }
        }
    };

    match shape {
        NpShape::Sphere { radius } => {
            push_sample(Vec3::ZERO, radius, 0);
        }
        NpShape::Capsule {
            radius,
            half_height,
        } => {
            push_sample(Vec3::new(0.0, 0.0, -half_height), radius, 0);
            push_sample(Vec3::ZERO, radius, 1);
            push_sample(Vec3::new(0.0, 0.0, half_height), radius, 2);
        }
        NpShape::Cylinder {
            radius,
            half_height,
        } => {
            // Cap centers (0, 1), 16 rim points per cap (2..34), 8 mid-barrel points (34..42).
            push_sample(Vec3::new(0.0, 0.0, -half_height), 0.0, 0);
            push_sample(Vec3::new(0.0, 0.0, half_height), 0.0, 1);
            for (ci, z_sign) in [-1.0_f64, 1.0_f64].into_iter().enumerate() {
                let z = z_sign * half_height;
                let base = 2u16 + (ci as u16) * 16;
                for k in 0..16usize {
                    let ang = (k as f64) * (PI * 0.125);
                    push_sample(
                        Vec3::new(radius * ang.cos(), radius * ang.sin(), z),
                        0.0,
                        base + k as u16,
                    );
                }
            }
            for k in 0..8usize {
                let ang = (k as f64) * (PI * 0.25);
                push_sample(
                    Vec3::new(radius * ang.cos(), radius * ang.sin(), 0.0),
                    0.0,
                    34 + k as u16,
                );
            }
            // Analytical extreme-radial points toward the local surface normal on both caps and mid-barrel.
            let qc = sdf.query(pose.pos);
            let n2 = qc.normal.norm_sq();
            if qc.phi.is_finite() && vec3_is_finite(qc.normal) && n2.is_finite() && n2 > 1e-24 {
                let dl = rot.inv_rotate(-(qc.normal / n2.sqrt()));
                let rxy = dl.x().hypot(dl.y());
                if rxy > 1e-9 {
                    let rx = radius * dl.x() / rxy;
                    let ry = radius * dl.y() / rxy;
                    push_sample(Vec3::new(rx, ry, -half_height), 0.0, 42);
                    push_sample(Vec3::new(rx, ry, 0.0), 0.0, 43);
                    push_sample(Vec3::new(rx, ry, half_height), 0.0, 44);
                }
            }
            reduce_sdf_hits_to_manifold(hits);
        }
        NpShape::Box { half_extents: h } => {
            let (hx, hy, hz) = (h.x(), h.y(), h.z());
            let mut sid = 0u16;
            // 8 corners (0..8).
            for sx in [-1.0_f64, 1.0_f64] {
                for sy in [-1.0_f64, 1.0_f64] {
                    for sz in [-1.0_f64, 1.0_f64] {
                        push_sample(Vec3::new(sx * hx, sy * hy, sz * hz), 0.0, sid);
                        sid += 1;
                    }
                }
            }
            // 6 face centers (8..14).
            for pt in [
                Vec3::new(-hx, 0.0, 0.0),
                Vec3::new(hx, 0.0, 0.0),
                Vec3::new(0.0, -hy, 0.0),
                Vec3::new(0.0, hy, 0.0),
                Vec3::new(0.0, 0.0, -hz),
                Vec3::new(0.0, 0.0, hz),
            ] {
                push_sample(pt, 0.0, sid);
                sid += 1;
            }
            // 12 edge midpoints (14..26).
            for sy in [-1.0_f64, 1.0_f64] {
                for sz in [-1.0_f64, 1.0_f64] {
                    push_sample(Vec3::new(0.0, sy * hy, sz * hz), 0.0, sid);
                    sid += 1;
                }
            }
            for sx in [-1.0_f64, 1.0_f64] {
                for sz in [-1.0_f64, 1.0_f64] {
                    push_sample(Vec3::new(sx * hx, 0.0, sz * hz), 0.0, sid);
                    sid += 1;
                }
            }
            for sx in [-1.0_f64, 1.0_f64] {
                for sy in [-1.0_f64, 1.0_f64] {
                    push_sample(Vec3::new(sx * hx, sy * hy, 0.0), 0.0, sid);
                    sid += 1;
                }
            }
            reduce_sdf_hits_to_manifold(hits);
        }
        NpShape::Plane { .. } => {}
    }
}

#[inline]
fn resolve_world_pose(
    col: &PipelineCollider,
    poses_0: &[Se3],
    poses_1: &[Se3],
) -> Option<(Se3, Se3)> {
    let bp0 = *poses_0.get(col.body_id)?;
    let bp1 = *poses_1.get(col.body_id)?;
    if !pose_is_finite(bp0) || !pose_is_finite(bp1) || !pose_is_finite(col.local_pose) {
        return None;
    }
    let wp0 = bp0.compose(col.local_pose);
    let wp1 = bp1.compose(col.local_pose);
    if !pose_is_finite(wp0) || !pose_is_finite(wp1) {
        return None;
    }
    Some((wp0, wp1))
}

#[inline]
fn canonical_item_pair(ia: usize, ib: usize, active: &[ActiveCollider]) -> (usize, usize) {
    if active[ia].collider_id < active[ib].collider_id {
        (ia, ib)
    } else {
        (ib, ia)
    }
}

fn collide_world(
    world_id: usize,
    grid: &mut SpatialHashGrid,
    ctx: &WorldStepCtx<'_>,
) -> (Vec<ContactPointRs>, usize) {
    let finite_ids = &ctx.world_finite[world_id];
    let plane_ids = &ctx.world_planes[world_id];
    if finite_ids.is_empty() {
        return (Vec::new(), 0);
    }

    let mut active = Vec::with_capacity(finite_ids.len() + plane_ids.len());
    let mut grid_indices = Vec::with_capacity(finite_ids.len());
    let mut oversized_indices = Vec::new();
    let mut plane_indices = Vec::with_capacity(plane_ids.len());

    for &cid in finite_ids {
        let col = &ctx.colliders[cid];
        if !col.shape.is_valid() {
            continue;
        }
        let Some((wp0, wp1)) = resolve_world_pose(col, ctx.poses_0, ctx.poses_1) else {
            continue;
        };
        let ov_pad = u32::try_from(col.body_id)
            .ok()
            .and_then(|id| ctx.body_ov_margins.get(&id).copied())
            .unwrap_or(0.0);
        let pad = sanitize_nonneg(col.margin).max(ov_pad) + ctx.extra_margin;
        let Some((lo0, hi0)) = col.shape.world_aabb(wp0, pad) else {
            continue;
        };
        let aabb_0 = Aabb::new(lo0, hi0);
        if !aabb_is_finite(aabb_0) {
            continue;
        }
        let aabb_1 = if ctx.swept {
            let Some((lo1, hi1)) = col.shape.world_aabb(wp1, pad) else {
                continue;
            };
            let b = Aabb::new(lo1, hi1);
            if !aabb_is_finite(b) {
                continue;
            }
            b
        } else {
            aabb_0
        };
        let aabb_union = if ctx.swept {
            aabb_0.union(aabb_1)
        } else {
            aabb_0
        };

        let idx = active.len();
        active.push(ActiveCollider {
            collider_id: cid,
            pose_1: wp1,
            aabb_0,
            aabb_1,
            aabb_union,
        });
        if aabb_fits_grid(aabb_union, ctx.cell_size) {
            grid_indices.push(idx);
        } else {
            oversized_indices.push(idx);
        }
    }

    if active.is_empty() {
        return (Vec::new(), 0);
    }

    let n_active_finite = active.len();
    for &cid in plane_ids {
        let col = &ctx.colliders[cid];
        if !col.shape.is_valid() {
            continue;
        }
        let Some((_, wp1)) = resolve_world_pose(col, ctx.poses_0, ctx.poses_1) else {
            continue;
        };
        let idx = active.len();
        active.push(ActiveCollider {
            collider_id: cid,
            pose_1: wp1,
            aabb_0: Aabb::EMPTY,
            aabb_1: Aabb::EMPTY,
            aabb_union: Aabb::EMPTY,
        });
        plane_indices.push(idx);
    }

    let mut candidate_pairs = Vec::new();

    // 1. SpatialHashGrid broadphase over grid-sized finite AABBs.
    //    Each collider maps to a disjoint 2-vertex segment `[aabb.min, aabb.max]`
    //    so `SpatialHashGrid` produces exact deduplicated AABB overlap pairs without
    //    sharing endpoints and without inserting infinite planes.
    if grid_indices.len() >= 2 {
        let mut pts0 = Vec::with_capacity(grid_indices.len() * 2);
        let mut segs = Vec::with_capacity(grid_indices.len());
        for (slot, &ai) in grid_indices.iter().enumerate() {
            let b0 = active[ai].aabb_0;
            pts0.push(b0.min);
            pts0.push(b0.max);
            segs.push((2 * slot, 2 * slot + 1));
        }
        let grid_pairs = if ctx.swept {
            let mut pts1 = Vec::with_capacity(grid_indices.len() * 2);
            for &ai in &grid_indices {
                let b1 = active[ai].aabb_1;
                pts1.push(b1.min);
                pts1.push(b1.max);
            }
            grid.find_swept_segment_pairs(&pts0, &pts1, &segs, 0.0)
        } else {
            grid.find_segment_pairs(&pts0, &segs, 0.0)
        };
        candidate_pairs.reserve(grid_pairs.len());
        for (s0, s1) in grid_pairs {
            candidate_pairs.push(canonical_item_pair(
                grid_indices[s0],
                grid_indices[s1],
                &active,
            ));
        }
    }

    // 2. Oversized finite AABBs vs grid-sized and other oversized finite AABBs.
    for (oi, &ia) in oversized_indices.iter().enumerate() {
        let ba = active[ia].aabb_union;
        for &ib in &grid_indices {
            if ba.intersects(active[ib].aabb_union) {
                candidate_pairs.push(canonical_item_pair(ia, ib, &active));
            }
        }
        for &ib in &oversized_indices[(oi + 1)..] {
            if ba.intersects(active[ib].aabb_union) {
                candidate_pairs.push(canonical_item_pair(ia, ib, &active));
            }
        }
    }

    // 3. Infinite planes vs all active finite colliders in this world (never plane-plane).
    for &ip in &plane_indices {
        let cp = &ctx.colliders[active[ip].collider_id];
        for ifin in 0..n_active_finite {
            let cf = &ctx.colliders[active[ifin].collider_id];
            if (cp.is_static && cf.is_static) || cp.body_id == cf.body_id {
                continue;
            }
            candidate_pairs.push(canonical_item_pair(ip, ifin, &active));
        }
    }

    // Deterministic `(collider_a, collider_b)` ordering guarantees that emitting
    // each pair's manifold points in sequence yields exact `(collider_a, collider_b, pt_idx)` order.
    candidate_pairs
        .sort_unstable_by_key(|&(ia, ib)| (active[ia].collider_id, active[ib].collider_id));

    let mut contacts = Vec::new();
    let mut pair_tests = 0usize;

    for (ia, ib) in candidate_pairs {
        let ca = active[ia].collider_id;
        let cb = active[ib].collider_id;
        debug_assert!(ca < cb);
        let col_a = &ctx.colliders[ca];
        let col_b = &ctx.colliders[cb];
        if (col_a.is_static && col_b.is_static) || col_a.body_id == col_b.body_id {
            continue;
        }
        let Some(pair_override) = evaluate_pair_filter(ctx.filter, col_a, col_b) else {
            continue;
        };

        let default_margin = sanitize_nonneg(col_a.margin).max(sanitize_nonneg(col_b.margin));
        let eff_margin = pair_override
            .map_or(default_margin, |ov| ov.effective_margin(default_margin))
            + ctx.extra_margin;

        pair_tests += 1;
        let manifold = detect_pair_manifold(
            &col_a.shape,
            active[ia].pose_1,
            &col_b.shape,
            active[ib].pose_1,
            eff_margin,
        );
        if manifold.is_empty() {
            continue;
        }

        let mat_a = ctx
            .materials
            .get(col_a.material_id)
            .copied()
            .unwrap_or_default();
        let mat_b = ctx
            .materials
            .get(col_b.material_id)
            .copied()
            .unwrap_or_default();
        let (mu_fwd, mu_bwd, mu_lat, mu_torsion, restitution, solref, solimp) =
            combine_material_params(mat_a, mat_b, pair_override);
        let rot_a = active[ia].pose_1.rot;
        let rot_b = active[ib].pose_1.rot;

        for pt in manifold.as_slice() {
            let (tangent_hint, fwd_on_b) = resolve_tangent_hint_and_owner(
                col_a.friction_axis_local,
                rot_a,
                col_a.is_static,
                col_b.friction_axis_local,
                rot_b,
                col_b.is_static,
                pt.normal,
            );
            contacts.push(ContactPointRs {
                world_id,
                collider_a: ca,
                collider_b: cb,
                body_a: col_a.body_id,
                body_b: col_b.body_id,
                is_static_a: col_a.is_static,
                is_static_b: col_b.is_static,
                point_world: pt.point,
                normal_a_to_b: pt.normal,
                penetration: pt.penetration,
                mu_fwd,
                mu_bwd,
                mu_lat,
                mu_torsion,
                tangent_hint,
                fwd_on_b,
                restitution,
                solref,
                solimp,
                material_a: col_a.material_id,
                material_b: col_b.material_id,
            });
        }
    }

    // 4. Static SDF terrain colliders vs dynamic finite colliders in this world.
    let sdf_ids = &ctx.world_sdfs[world_id];
    if !sdf_ids.is_empty() {
        let mut sdf_hits = Vec::with_capacity(18);
        let sdf_base = ctx.colliders.len();
        for &sdf_idx in sdf_ids {
            let sdf_entry = &ctx.sdf_colliders[sdf_idx];
            let sdf_cid = sdf_base + sdf_idx;
            let mat_a = ctx
                .materials
                .get(sdf_entry.material_id)
                .copied()
                .unwrap_or_default();
            for item in &active[..n_active_finite] {
                let col_cid = item.collider_id;
                let col = &ctx.colliders[col_cid];
                if col.is_static || col.body_id == sdf_entry.body_id {
                    continue;
                }
                let Some(pair_override) = evaluate_pair_filter_ids(
                    ctx.filter,
                    sdf_entry.body_id,
                    CollisionGroupMask::default(),
                    col.body_id,
                    col.filter,
                ) else {
                    continue;
                };
                let default_margin =
                    sanitize_nonneg(sdf_entry.margin).max(sanitize_nonneg(col.margin));
                let eff_margin = pair_override
                    .map_or(default_margin, |ov| ov.effective_margin(default_margin))
                    + ctx.extra_margin;
                pair_tests += 1;
                collide_shape_with_sdf(
                    col.shape,
                    item.pose_1,
                    sdf_entry.sdf.as_ref(),
                    eff_margin,
                    &mut sdf_hits,
                );
                if sdf_hits.is_empty() {
                    continue;
                }
                let mat_b = ctx
                    .materials
                    .get(col.material_id)
                    .copied()
                    .unwrap_or_default();
                let (mu_fwd, mu_bwd, mu_lat, mu_torsion, restitution, solref, solimp) =
                    combine_material_params(mat_a, mat_b, pair_override);
                for hit in &sdf_hits {
                    let (tangent_hint, fwd_on_b) = resolve_tangent_hint_and_owner(
                        None,
                        Quat::IDENTITY,
                        true,
                        col.friction_axis_local,
                        item.pose_1.rot,
                        col.is_static,
                        hit.normal,
                    );
                    contacts.push(ContactPointRs {
                        world_id,
                        collider_a: sdf_cid,
                        collider_b: col_cid,
                        body_a: sdf_entry.body_id,
                        body_b: col.body_id,
                        is_static_a: true,
                        is_static_b: col.is_static,
                        point_world: hit.point_world,
                        normal_a_to_b: hit.normal,
                        penetration: hit.pen,
                        mu_fwd,
                        mu_bwd,
                        mu_lat,
                        mu_torsion,
                        tangent_hint,
                        fwd_on_b,
                        restitution,
                        solref,
                        solimp,
                        material_a: sdf_entry.material_id,
                        material_b: col.material_id,
                    });
                }
            }
        }
    }

    (contacts, pair_tests)
}

/// Reusable multi-world CPU collision detection pipeline.
#[derive(Clone)]
pub struct CollisionPipeline {
    n_worlds: usize,
    cell_size: f64,
    filter: CollisionFilter,
    materials: Vec<PipelineMaterial>,
    colliders: Vec<PipelineCollider>,
    sdf_colliders: Vec<SdfColliderEntry>,
    world_finite: Vec<Vec<usize>>,
    world_planes: Vec<Vec<usize>>,
    world_sdfs: Vec<Vec<usize>>,
    body_ov_margins: HashMap<u32, f64>,
    grids: Vec<SpatialHashGrid>,
}

impl std::fmt::Debug for CollisionPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CollisionPipeline")
            .field("n_worlds", &self.n_worlds)
            .field("cell_size", &self.cell_size)
            .field("filter", &self.filter)
            .field("materials", &self.materials)
            .field("colliders", &self.colliders)
            .field("sdf_collider_count", &self.sdf_colliders.len())
            .finish()
    }
}

impl CollisionPipeline {
    /// Construct a collision pipeline partitioned across `n_worlds` isolated worlds.
    ///
    /// Colliders with `world_id >= n_worlds` are safely ignored. Non-finite or
    /// non-positive `cell_size` falls back to `0.25` m.
    pub fn new(
        n_worlds: usize,
        cell_size: f64,
        filter: CollisionFilter,
        materials: Vec<PipelineMaterial>,
        colliders: Vec<PipelineCollider>,
    ) -> Self {
        let cs = if cell_size.is_finite() && cell_size > 0.0 {
            cell_size.max(1e-6)
        } else {
            DEFAULT_CELL_SIZE
        };

        let mut world_finite = vec![Vec::new(); n_worlds];
        let mut world_planes = vec![Vec::new(); n_worlds];
        for (cid, col) in colliders.iter().enumerate() {
            if col.world_id >= n_worlds {
                continue;
            }
            if matches!(col.shape, NpShape::Plane { .. }) {
                world_planes[col.world_id].push(cid);
            } else {
                world_finite[col.world_id].push(cid);
            }
        }

        let mut body_ov_margins = HashMap::new();
        for (&(ba, bb), ov) in filter.pair_overrides() {
            if let Some(m) = ov.margin {
                if m.is_finite() && m > 0.0 {
                    body_ov_margins
                        .entry(ba)
                        .and_modify(|cur: &mut f64| *cur = cur.max(m))
                        .or_insert(m);
                    body_ov_margins
                        .entry(bb)
                        .and_modify(|cur: &mut f64| *cur = cur.max(m))
                        .or_insert(m);
                }
            }
        }

        let grids = (0..n_worlds).map(|_| SpatialHashGrid::new(cs)).collect();

        Self {
            n_worlds,
            cell_size: cs,
            filter,
            materials,
            colliders,
            sdf_colliders: Vec::new(),
            world_finite,
            world_planes,
            world_sdfs: vec![Vec::new(); n_worlds],
            body_ov_margins,
            grids,
        }
    }

    /// Validate and attach serialized static SDF terrain colliders to this pipeline.
    pub fn with_sdf_colliders(mut self, sdfs: Vec<PipelineSdfCollider>) -> Result<Self, String> {
        for spec in sdfs {
            let sdf = spec.to_sdf()?;
            self.add_sdf_field(
                spec.world_id,
                spec.body_id,
                spec.material_id,
                spec.margin,
                sdf,
            );
        }
        Ok(self)
    }

    /// Attach a constructed [`SdfField`] as a static terrain collider.
    ///
    /// Entries with `world_id >= n_worlds` are safely ignored.
    pub fn add_sdf_field(
        &mut self,
        world_id: usize,
        body_id: usize,
        material_id: usize,
        margin: f64,
        sdf: Arc<dyn SdfField>,
    ) {
        if world_id >= self.n_worlds {
            return;
        }
        let sdf_idx = self.sdf_colliders.len();
        self.sdf_colliders.push(SdfColliderEntry {
            body_id,
            material_id,
            margin: sanitize_nonneg(margin),
            sdf,
        });
        self.world_sdfs[world_id].push(sdf_idx);
    }

    /// Number of isolated simulation worlds managed by this pipeline.
    #[inline]
    pub fn n_worlds(&self) -> usize {
        self.n_worlds
    }

    /// Registered colliders in pipeline index order.
    #[inline]
    pub fn colliders(&self) -> &[PipelineCollider] {
        &self.colliders
    }

    /// Registered surface materials.
    #[inline]
    pub fn materials(&self) -> &[PipelineMaterial] {
        &self.materials
    }

    /// Collision filter rules enforced by this pipeline.
    #[inline]
    pub fn filter(&self) -> &CollisionFilter {
        &self.filter
    }

    /// Run discrete collision detection at `body_poses`, overwriting `out`.
    pub fn collide_into(&mut self, body_poses: &[Se3], out: &mut ContactsBuffer) {
        self.run_into(body_poses, body_poses, false, 0.0, out);
    }

    /// Run swept broadphase + speculative narrowphase collision detection from
    /// `poses_0` to `poses_1` with additional proximity margin `extra_margin >= 0`.
    ///
    /// Broadphase unions the start and end AABBs across each world's
    /// [`SpatialHashGrid`], while narrowphase evaluates contact manifolds at
    /// `poses_1` using `effective_pair_margin + extra_margin`.
    pub fn collide_swept_into(
        &mut self,
        poses_0: &[Se3],
        poses_1: &[Se3],
        extra_margin: f64,
        out: &mut ContactsBuffer,
    ) {
        self.run_into(poses_0, poses_1, true, sanitize_nonneg(extra_margin), out);
    }

    fn run_into(
        &mut self,
        poses_0: &[Se3],
        poses_1: &[Se3],
        swept: bool,
        extra_margin: f64,
        out: &mut ContactsBuffer,
    ) {
        out.clear();
        if self.n_worlds == 0 {
            return;
        }

        let ctx = WorldStepCtx {
            colliders: &self.colliders,
            sdf_colliders: &self.sdf_colliders,
            materials: &self.materials,
            filter: &self.filter,
            world_finite: &self.world_finite,
            world_planes: &self.world_planes,
            world_sdfs: &self.world_sdfs,
            body_ov_margins: &self.body_ov_margins,
            poses_0,
            poses_1,
            swept,
            extra_margin,
            cell_size: self.cell_size,
        };

        let n_worlds = self.n_worlds;
        let n_threads = if n_worlds < 2 {
            1
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(n_worlds)
                .max(1)
        };

        out.world_ranges.reserve(n_worlds);
        if n_threads == 1 {
            for (world_id, grid) in self.grids.iter_mut().enumerate() {
                let (mut wc, pt) = collide_world(world_id, grid, &ctx);
                let start = out.contacts.len();
                out.contacts.append(&mut wc);
                let end = out.contacts.len();
                out.world_ranges.push((start, end));
                out.pair_tests += pt;
            }
            return;
        }

        let chunk_size = (n_worlds + n_threads - 1) / n_threads;
        let ctx_ref = &ctx;
        let chunk_outputs: Vec<Vec<(Vec<ContactPointRs>, usize)>> = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .grids
                .chunks_mut(chunk_size)
                .enumerate()
                .map(|(ci, grid_chunk)| {
                    let w_start = ci * chunk_size;
                    scope.spawn(move || {
                        let mut local = Vec::with_capacity(grid_chunk.len());
                        for (offset, grid) in grid_chunk.iter_mut().enumerate() {
                            local.push(collide_world(w_start + offset, grid, ctx_ref));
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

        let total_contacts: usize = chunk_outputs
            .iter()
            .flat_map(|c| c.iter())
            .map(|(wc, _)| wc.len())
            .sum();
        out.contacts.reserve(total_contacts);
        for chunk in chunk_outputs {
            for (mut wc, pt) in chunk {
                let start = out.contacts.len();
                out.contacts.append(&mut wc);
                let end = out.contacts.len();
                out.world_ranges.push((start, end));
                out.pair_tests += pt;
            }
        }
        out.world_ranges
            .resize(n_worlds, (out.contacts.len(), out.contacts.len()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multi_world_isolation() {
        let colliders = vec![
            PipelineCollider {
                body_id: 0,
                world_id: 0,
                shape: NpShape::sphere(0.1),
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 1,
                world_id: 0,
                shape: NpShape::sphere(0.1),
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 2,
                world_id: 1,
                shape: NpShape::sphere(0.1),
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 3,
                world_id: 1,
                shape: NpShape::sphere(0.1),
                ..PipelineCollider::default()
            },
        ];
        // Both worlds overlap identically around the origin.
        let poses = vec![
            Se3::new(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::new(0.15, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::new(0.12, 0.0, 0.0), Quat::IDENTITY),
        ];

        let mut pipe = CollisionPipeline::new(
            2,
            0.25,
            CollisionFilter::new(),
            vec![PipelineMaterial::default()],
            colliders,
        );
        let mut buf = ContactsBuffer::new();
        pipe.collide_into(&poses, &mut buf);

        assert_eq!(pipe.n_worlds(), 2);
        assert_eq!(buf.world_ranges, vec![(0, 1), (1, 2)]);
        assert_eq!(buf.pair_tests, 2);
        assert_eq!(buf.for_world(2).len(), 0);

        let w0 = buf.for_world(0);
        let w1 = buf.for_world(1);
        assert_eq!((w0[0].collider_a, w0[0].collider_b), (0, 1));
        assert_eq!(w0[0].world_id, 0);
        assert!((w0[0].penetration - 0.05).abs() < 1e-12);
        assert_eq!((w1[0].collider_a, w1[0].collider_b), (2, 3));
        assert_eq!(w1[0].world_id, 1);
        assert!((w1[0].penetration - 0.08).abs() < 1e-12);
        assert!((buf.max_penetration() - 0.08).abs() < 1e-12);
    }

    #[test]
    fn test_plane_with_sphere_box_capsule() {
        let colliders = vec![
            PipelineCollider {
                body_id: 0,
                world_id: 0,
                shape: NpShape::plane(Vec3::EZ, 0.0),
                is_static: true,
                ..PipelineCollider::default()
            },
            // Second static plane must be skipped (static-static and plane-plane).
            PipelineCollider {
                body_id: 1,
                world_id: 0,
                shape: NpShape::plane(Vec3::EZ, 0.0),
                is_static: true,
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 2,
                world_id: 0,
                shape: NpShape::sphere(0.05),
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 3,
                world_id: 0,
                shape: NpShape::box_shape(Vec3::new(0.1, 0.1, 0.05)),
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 4,
                world_id: 0,
                shape: NpShape::capsule(0.04, 0.12),
                ..PipelineCollider::default()
            },
        ];
        let poses = vec![
            Se3::IDENTITY,
            Se3::IDENTITY,
            Se3::new(Vec3::new(0.0, 0.0, 0.04), Quat::IDENTITY),
            Se3::new(Vec3::new(1.0, 0.0, 0.04), Quat::IDENTITY),
            Se3::new(
                Vec3::new(2.0, 0.0, 0.03),
                Quat::from_axis_angle(Vec3::EY, std::f64::consts::FRAC_PI_2),
            ),
        ];

        let mut pipe = CollisionPipeline::new(
            1,
            0.2,
            CollisionFilter::new(),
            vec![PipelineMaterial::default()],
            colliders,
        );
        let mut buf = ContactsBuffer::new();
        pipe.collide_into(&poses, &mut buf);

        let cs = buf.for_world(0);
        let sph_cnt = cs
            .iter()
            .filter(|c| c.collider_a == 0 && c.collider_b == 2)
            .count();
        let box_cnt = cs
            .iter()
            .filter(|c| c.collider_a == 0 && c.collider_b == 3)
            .count();
        let cap_cnt = cs
            .iter()
            .filter(|c| c.collider_a == 0 && c.collider_b == 4)
            .count();
        let static_static_cnt = cs
            .iter()
            .filter(|c| c.collider_a == 0 && c.collider_b == 1)
            .count();
        let plane1_cnt = cs.iter().filter(|c| c.collider_a == 1).count();
        assert_eq!(sph_cnt, 1);
        assert_eq!(box_cnt, 4);
        assert_eq!(cap_cnt, 2);
        assert_eq!(plane1_cnt, 7);
        assert_eq!(static_static_cnt, 0);
        assert_eq!(cs.len(), 14);
        assert!(cs.iter().all(|c| c.normal_a_to_b.z() > 0.99));
        assert!((buf.max_penetration() - 0.01).abs() < 1e-12);
    }

    #[test]
    fn test_filter_bitmask_exclude_and_pair_override() {
        let mats = vec![
            PipelineMaterial {
                mu_fwd: 0.4,
                mu_bwd: None,
                mu_lat: 0.9,
                mu_torsion: 0.04,
                restitution: 0.1,
                solref: [0.02, 1.0],
                solimp: [0.8, 0.9, 0.002, 0.5, 2.0],
            },
            PipelineMaterial {
                mu_fwd: 0.9,
                mu_bwd: None,
                mu_lat: 0.4,
                mu_torsion: 0.09,
                restitution: 0.5,
                solref: [0.04, 1.4],
                solimp: [0.9, 0.98, 0.004, 0.5, 2.0],
            },
        ];

        let mut filter = CollisionFilter::new();
        filter.disable_self_collisions = false; // pipeline must still skip same-body pairs
        filter.exclude_pair(1, 2); // symmetric exclusion blocks compatible bodies 1 & 2
        filter.set_mask(4, CollisionGroupMask::new(0b0010, 0b0010, 0));
        let ov = PairOverride {
            condim: Some(6),
            friction: Some([0.85, 0.03, 0.005]),
            solref: Some([0.015, 1.2]),
            solimp: Some([0.92, 0.99, 0.001, 0.4, 2.5]),
            margin: Some(0.03),
            gap: Some(0.002),
        };
        filter.set_pair_override(4, 3, ov); // forces collision across disjoint masks

        // Disjoint masks (3 vs 5) stay blocked without override.
        filter.set_mask(3, CollisionGroupMask::new(0b0001, 0b0001, 0));
        let colliders = vec![
            // Same-body pair (body 0): skipped even with disable_self_collisions == false.
            PipelineCollider {
                body_id: 0,
                world_id: 0,
                shape: NpShape::sphere(0.05),
                material_id: 0,
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 0,
                world_id: 0,
                shape: NpShape::sphere(0.05),
                material_id: 1,
                ..PipelineCollider::default()
            },
            // Compatible pair (body 1 vs 2) -> excluded explicitly.
            PipelineCollider {
                body_id: 1,
                world_id: 0,
                shape: NpShape::sphere(0.05),
                material_id: 0,
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 2,
                world_id: 0,
                shape: NpShape::sphere(0.05),
                material_id: 1,
                ..PipelineCollider::default()
            },
            // Disjoint mask pair (body 3 vs 4) with PairOverride + speculative gap 0.02 < 0.03.
            PipelineCollider {
                body_id: 3,
                world_id: 0,
                shape: NpShape::sphere(0.05),
                material_id: 0,
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 4,
                world_id: 0,
                shape: NpShape::sphere(0.05),
                material_id: 1,
                ..PipelineCollider::default()
            },
            // Disjoint collider mask (body 5) vs body 3 -> blocked.
            PipelineCollider {
                body_id: 5,
                world_id: 0,
                shape: NpShape::sphere(0.05),
                filter: CollisionGroupMask::new(0b0100, 0b0100, 0),
                material_id: 0,
                ..PipelineCollider::default()
            },
            // Standard compatible pair (body 6 vs 7) -> combined material properties.
            PipelineCollider {
                body_id: 6,
                world_id: 0,
                shape: NpShape::sphere(0.05),
                material_id: 0,
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 7,
                world_id: 0,
                shape: NpShape::sphere(0.05),
                material_id: 1,
                ..PipelineCollider::default()
            },
        ];

        let poses = vec![
            Se3::new(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::new(1.05, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::new(2.12, 0.0, 0.0), Quat::IDENTITY), // gap = 0.02 within ov.margin = 0.03
            Se3::new(Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::new(3.0, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::new(3.08, 0.0, 0.0), Quat::IDENTITY),
        ];

        let mut pipe = CollisionPipeline::new(1, 0.25, filter, mats, colliders);
        let mut buf = ContactsBuffer::new();
        pipe.collide_into(&poses, &mut buf);

        let cs = buf.for_world(0);
        assert_eq!(cs.len(), 2);

        // Overridden pair (collider 4 vs 5 -> bodies 3 vs 4)
        let c_ov = &cs[0];
        assert_eq!((c_ov.collider_a, c_ov.collider_b), (4, 5));
        assert!((c_ov.penetration - (-0.02)).abs() < 1e-12);
        assert!((c_ov.mu_fwd - 0.85).abs() < 1e-12);
        assert!((c_ov.mu_lat - 0.85).abs() < 1e-12);
        assert!((c_ov.mu_torsion - 0.03).abs() < 1e-12);
        assert_eq!(c_ov.solref, [0.015, 1.2]);
        assert_eq!(c_ov.solimp, [0.92, 0.99, 0.001, 0.4, 2.5]);
        assert!((c_ov.restitution - 0.5).abs() < 1e-12);

        // Combined material pair (collider 7 vs 8 -> bodies 6 vs 7)
        let c_comb = &cs[1];
        assert_eq!((c_comb.collider_a, c_comb.collider_b), (7, 8));
        assert!((c_comb.mu_fwd - 0.6).abs() < 1e-12);
        assert!((c_comb.mu_lat - 0.6).abs() < 1e-12);
        assert!((c_comb.mu_torsion - 0.06).abs() < 1e-12);
        assert!((c_comb.restitution - 0.5).abs() < 1e-12);
        assert!((c_comb.solref[0] - 0.03).abs() < 1e-12);
        assert!((c_comb.solref[1] - 1.2).abs() < 1e-12);
        assert!((c_comb.solimp[0] - 0.85).abs() < 1e-12);
        assert!((c_comb.solimp[1] - 0.94).abs() < 1e-12);
        assert!((c_comb.solimp[2] - 0.003).abs() < 1e-12);
    }

    #[test]
    fn test_swept_speculative_margin_contact() {
        let colliders = vec![
            PipelineCollider {
                body_id: 0,
                world_id: 0,
                shape: NpShape::plane(Vec3::EZ, 0.0),
                is_static: true,
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 1,
                world_id: 0,
                shape: NpShape::sphere(0.05),
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 2,
                world_id: 0,
                shape: NpShape::sphere(0.05),
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 3,
                world_id: 0,
                shape: NpShape::sphere(0.05),
                ..PipelineCollider::default()
            },
        ];
        let poses_0 = vec![
            Se3::IDENTITY,
            Se3::new(Vec3::new(0.0, 0.0, 0.25), Quat::IDENTITY),
            Se3::new(Vec3::new(1.0, 0.0, 0.50), Quat::IDENTITY),
            Se3::new(Vec3::new(1.40, 0.0, 0.50), Quat::IDENTITY),
        ];
        let poses_1 = vec![
            Se3::IDENTITY,
            Se3::new(Vec3::new(0.0, 0.0, 0.065), Quat::IDENTITY), // gap = 0.015 to plane
            Se3::new(Vec3::new(1.0, 0.0, 0.50), Quat::IDENTITY),
            Se3::new(Vec3::new(1.12, 0.0, 0.50), Quat::IDENTITY), // gap = 0.020 to sphere 2
        ];

        let mut pipe = CollisionPipeline::new(
            1,
            0.08,
            CollisionFilter::new(),
            vec![PipelineMaterial::default()],
            colliders,
        );
        let mut buf = ContactsBuffer::new();

        // Zero margin discrete check sees no contacts.
        pipe.collide_into(&poses_1, &mut buf);
        assert!(buf.contacts.is_empty());

        // Swept speculative margin 0.03 catches both approaching pairs.
        pipe.collide_swept_into(&poses_0, &poses_1, 0.03, &mut buf);
        let cs = buf.for_world(0);
        assert_eq!(cs.len(), 2);
        assert_eq!((cs[0].collider_a, cs[0].collider_b), (0, 1));
        assert!((cs[0].penetration - (-0.015)).abs() < 1e-12);
        assert_eq!((cs[1].collider_a, cs[1].collider_b), (2, 3));
        assert!((cs[1].penetration - (-0.020)).abs() < 1e-12);
        assert_eq!(buf.max_penetration(), 0.0);
    }

    #[test]
    fn test_deterministic_sorting_and_normal_orientation() {
        let colliders = vec![
            PipelineCollider {
                body_id: 0,
                world_id: 0,
                shape: NpShape::box_shape(Vec3::new(0.1, 0.1, 0.1)),
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 1,
                world_id: 0,
                shape: NpShape::box_shape(Vec3::new(0.1, 0.1, 0.1)),
                ..PipelineCollider::default()
            },
            // Reversed X placement relative to collider index order: 2 is to the right of 3.
            PipelineCollider {
                body_id: 2,
                world_id: 0,
                shape: NpShape::box_shape(Vec3::new(0.1, 0.1, 0.1)),
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 3,
                world_id: 0,
                shape: NpShape::box_shape(Vec3::new(0.1, 0.1, 0.1)),
                ..PipelineCollider::default()
            },
        ];
        let poses = vec![
            Se3::new(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::new(0.18, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::new(2.18, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY),
        ];

        let mut pipe = CollisionPipeline::new(
            1,
            0.25,
            CollisionFilter::new(),
            vec![PipelineMaterial::default()],
            colliders,
        );
        let mut buf_a = ContactsBuffer::new();
        let mut buf_b = ContactsBuffer::new();
        pipe.collide_into(&poses, &mut buf_a);
        pipe.collide_into(&poses, &mut buf_b);

        assert_eq!(buf_a, buf_b);
        let cs = buf_a.for_world(0);
        assert!(cs.len() >= 2);
        for w in cs.windows(2) {
            assert!(
                (w[0].collider_a, w[0].collider_b) <= (w[1].collider_a, w[1].collider_b),
                "contacts not sorted deterministically"
            );
        }
        for c in cs {
            assert!(c.collider_a < c.collider_b);
            if (c.collider_a, c.collider_b) == (0, 1) {
                assert!(c.normal_a_to_b.x() > 0.99);
            } else if (c.collider_a, c.collider_b) == (2, 3) {
                assert!(c.normal_a_to_b.x() < -0.99);
            } else {
                panic!("unexpected pair ({}, {})", c.collider_a, c.collider_b);
            }
        }
    }

    #[test]
    fn test_zero_panic_on_nan_and_oob_poses() {
        let colliders = vec![
            // Valid overlapping pair.
            PipelineCollider {
                body_id: 0,
                world_id: 0,
                shape: NpShape::sphere(0.1),
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 1,
                world_id: 0,
                shape: NpShape::sphere(0.1),
                ..PipelineCollider::default()
            },
            // NaN pose collider.
            PipelineCollider {
                body_id: 2,
                world_id: 0,
                shape: NpShape::sphere(0.1),
                ..PipelineCollider::default()
            },
            // Inf pose collider.
            PipelineCollider {
                body_id: 3,
                world_id: 0,
                shape: NpShape::sphere(0.1),
                ..PipelineCollider::default()
            },
            // NaN quaternion collider.
            PipelineCollider {
                body_id: 4,
                world_id: 0,
                shape: NpShape::sphere(0.1),
                ..PipelineCollider::default()
            },
            // Out-of-bounds body_id.
            PipelineCollider {
                body_id: 99,
                world_id: 0,
                shape: NpShape::sphere(0.1),
                ..PipelineCollider::default()
            },
            // Out-of-bounds world_id.
            PipelineCollider {
                body_id: 0,
                world_id: 7,
                shape: NpShape::sphere(0.1),
                ..PipelineCollider::default()
            },
            // Oversized box (exercises non-grid fallback safely without OOM).
            PipelineCollider {
                body_id: 5,
                world_id: 0,
                shape: NpShape::box_shape(Vec3::new(1000.0, 1000.0, 1000.0)),
                ..PipelineCollider::default()
            },
        ];
        let poses = vec![
            Se3::new(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::new(0.15, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::new(f64::NAN, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::new(f64::INFINITY, 0.0, 0.0), Quat::IDENTITY),
            Se3::new(Vec3::ZERO, Quat::new(0.0, f64::NAN, 0.0, 1.0)),
            Se3::new(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY),
        ];

        // Non-finite cell_size falls back safely.
        let mut pipe = CollisionPipeline::new(
            1,
            f64::NAN,
            CollisionFilter::new(),
            vec![],
            colliders,
        );
        let mut buf = ContactsBuffer::new();
        pipe.collide_swept_into(&poses, &poses, f64::NAN, &mut buf);

        let cs = buf.for_world(0);
        assert!(cs.iter().any(|c| (c.collider_a, c.collider_b) == (0, 1)));
        assert!(cs
            .iter()
            .all(|c| c.collider_b != 2 && c.collider_b != 3 && c.collider_b != 4 && c.collider_b != 5));

        // Zero-world pipeline is a safe no-op.
        let mut empty_pipe = CollisionPipeline::new(0, 0.25, CollisionFilter::new(), vec![], vec![]);
        empty_pipe.collide_into(&poses, &mut buf);
        assert!(buf.contacts.is_empty());
        assert!(buf.world_ranges.is_empty());
        assert_eq!(buf.pair_tests, 0);
    }

    #[test]
    fn test_pipeline_heightfield_cylinder_contact() {
        let nx = 21usize;
        let ny = 21usize;
        let x_range = [-1.0, 1.0];
        let y_range = [-1.0, 1.0];
        let z_offset = 0.02;
        let mut heights = Vec::with_capacity(nx * ny);
        for ix in 0..nx {
            let x = x_range[0] + (x_range[1] - x_range[0]) * (ix as f64) / ((nx - 1) as f64);
            for iy in 0..ny {
                let y = y_range[0] + (y_range[1] - y_range[0]) * (iy as f64) / ((ny - 1) as f64);
                heights.push(0.08 * (2.2 * x).sin() + 0.05 * (1.7 * y).cos());
            }
        }
        let sdf_spec = PipelineSdfCollider {
            world_id: 0,
            body_id: 0,
            material_id: 0,
            margin: 0.0,
            spec: PipelineSdfSpec::Heightfield {
                nx,
                ny,
                x_range,
                y_range,
                z_offset,
                heights: heights.clone(),
                bicubic: true,
            },
        };
        let ref_sdf = sdf_spec.to_sdf().expect("valid heightfield SDF");
        let x0 = 0.12;
        let y0 = 0.25;
        let z_surf = GridHeightFieldSdf::from_grid(
            heights,
            nx,
            ny,
            x_range,
            y_range,
            z_offset,
            HeightFieldInterp::Bicubic,
            MAT_HARD_FLOOR,
            None,
        )
        .sample_height_and_normal(x0, y0)
        .0;
        let hh = 0.06;
        let r = 0.05;
        let pose_cyl = Se3::new(Vec3::new(x0, y0, z_surf + hh - 0.015), Quat::IDENTITY);

        let colliders = vec![PipelineCollider {
            body_id: 1,
            world_id: 0,
            shape: NpShape::cylinder(r, hh),
            material_id: 0,
            ..PipelineCollider::default()
        }];
        let poses = vec![Se3::IDENTITY, pose_cyl];
        let mut pipe = CollisionPipeline::new(
            1,
            0.25,
            CollisionFilter::new(),
            vec![PipelineMaterial::default()],
            colliders,
        )
        .with_sdf_colliders(vec![sdf_spec.clone()])
        .expect("attach heightfield SDF");
        let mut buf = ContactsBuffer::new();
        pipe.collide_into(&poses, &mut buf);

        let cs = buf.for_world(0);
        assert!(!cs.is_empty() && cs.len() <= 4);
        assert_eq!(buf.pair_tests, 1);
        for c in cs {
            assert_eq!(c.collider_a, 1);
            assert_eq!(c.collider_b, 0);
            assert_eq!(c.body_a, 0);
            assert_eq!(c.body_b, 1);
            assert!(c.is_static_a && !c.is_static_b && c.fwd_on_b);
            assert!(c.normal_a_to_b.z() > 0.85);
            assert!(
                c.normal_a_to_b.x().abs() > 0.05,
                "expected sloped normal on wavy terrain, got {:?}",
                c.normal_a_to_b
            );
            assert!(
                ref_sdf.query(c.point_world).phi.abs() < 1e-3,
                "contact point must lie on SDF surface"
            );
        }
        // Deepest contact matches exact minimum phi over upgraded 16-pt rim + cap + barrel + extreme-radial samples.
        let mut expected_max_pen = 0.0_f64;
        for k in 0..16 {
            let ang = (k as f64) * (PI * 0.125);
            let pt = pose_cyl.pos + Vec3::new(r * ang.cos(), r * ang.sin(), -hh);
            let q = ref_sdf.query(pt);
            expected_max_pen = expected_max_pen.max(-q.phi);
        }
        expected_max_pen = expected_max_pen.max(-ref_sdf.query(pose_cyl.pos - Vec3::new(0.0, 0.0, hh)).phi);
        let qc = ref_sdf.query(pose_cyl.pos);
        let n2 = qc.normal.norm_sq();
        if qc.phi.is_finite() && n2 > 1e-24 {
            let dl = -(qc.normal / n2.sqrt());
            let rxy = dl.x().hypot(dl.y());
            if rxy > 1e-9 {
                let pt_ext = pose_cyl.pos + Vec3::new(r * dl.x() / rxy, r * dl.y() / rxy, -hh);
                expected_max_pen = expected_max_pen.max(-ref_sdf.query(pt_ext).phi);
            }
        }
        assert!((buf.max_penetration() - expected_max_pen).abs() < 1e-12);

        // JSON round-trip and invalid heightfield validation.
        let json = serde_json::to_string(&sdf_spec).expect("serialize SDF spec");
        let rt: PipelineSdfCollider = serde_json::from_str(&json).expect("deserialize SDF spec");
        assert_eq!(rt, sdf_spec);
        let mut bad = sdf_spec;
        if let PipelineSdfSpec::Heightfield { ref mut nx, .. } = bad.spec {
            *nx = 1;
        }
        assert!(bad.to_sdf().is_err());
    }

    #[test]
    fn test_pipeline_spline_pipe_interior_cavity() {
        let control_points = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::new(0.9, 0.2, 0.0),
            Vec3::new(1.1, 0.6, 0.0),
        ];
        let tube_spec = PipelineSdfCollider {
            world_id: 0,
            body_id: 0,
            material_id: 0,
            margin: 0.0,
            spec: PipelineSdfSpec::SplinePipe {
                control_points,
                radius: 0.12,
                radius_end: None,
                interior_cavity: true,
                samples: 48,
            },
        };
        let tube_sdf = tube_spec.to_sdf().expect("valid spline pipe SDF");
        // Query a point on the curved bend pushed outward toward the outer wall.
        let p_center = Vec3::new(0.85, 0.22, 0.0);
        let q_probe = tube_sdf.query(p_center + Vec3::new(0.05, -0.05, 0.0));
        let outward = -q_probe.normal;
        let sphere_r = 0.03;
        // Shift sphere radially until it penetrates the wall by ~0.015 m.
        let shift = q_probe.phi - (sphere_r - 0.015);
        let sphere_pos = (p_center + Vec3::new(0.05, -0.05, 0.0)) + outward * shift;

        let colliders = vec![
            PipelineCollider {
                body_id: 1,
                world_id: 0,
                shape: NpShape::sphere(sphere_r),
                material_id: 0,
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 2,
                world_id: 0,
                shape: NpShape::cylinder(0.04, 0.05),
                material_id: 0,
                ..PipelineCollider::default()
            },
        ];
        let poses = vec![
            Se3::IDENTITY,
            Se3::new(sphere_pos, Quat::IDENTITY),
            Se3::new(sphere_pos, Quat::IDENTITY),
        ];
        let mut pipe = CollisionPipeline::new(
            1,
            0.25,
            CollisionFilter::new(),
            vec![PipelineMaterial::default()],
            colliders,
        )
        .with_sdf_colliders(vec![tube_spec])
        .expect("attach spline pipe SDF");
        let mut buf = ContactsBuffer::new();
        pipe.collide_into(&poses, &mut buf);

        let cs = buf.for_world(0);
        let sph_cs: Vec<_> = cs
            .iter()
            .filter(|c| c.body_a == 0 && c.body_b == 1)
            .collect();
        let cyl_cs: Vec<_> = cs
            .iter()
            .filter(|c| c.body_a == 0 && c.body_b == 2)
            .collect();
        assert_eq!(sph_cs.len(), 1);
        assert!(!cyl_cs.is_empty() && cyl_cs.len() <= 4);
        assert!(sph_cs[0].penetration > 0.005);
        // Inward cavity normal points back toward centerline (opposite to outward shift).
        assert!(
            sph_cs[0].normal_a_to_b.dot(-outward) > 0.9,
            "expected inward cavity normal, got {:?} vs {:?}",
            sph_cs[0].normal_a_to_b,
            -outward
        );
        assert!(tube_sdf.query(sph_cs[0].point_world).phi.abs() < 1e-10);
        assert!(cyl_cs.iter().all(|c| c.normal_a_to_b.dot(-outward) > 0.8));

        // Centered sphere and cylinder with ample clearance report zero contacts.
        let mut clear_poses = poses;
        clear_poses[1] = Se3::new(Vec3::new(0.25, 0.0, 0.0), Quat::IDENTITY);
        clear_poses[2] = Se3::new(Vec3::new(0.45, 0.0, 0.0), Quat::IDENTITY);
        pipe.collide_into(&clear_poses, &mut buf);
        assert!(buf.contacts.is_empty());

        // Solid exterior tapered pipe constructs and reports outward normals.
        let ext = PipelineSdfCollider {
            world_id: 0,
            body_id: 0,
            material_id: 0,
            margin: 0.0,
            spec: PipelineSdfSpec::SplinePipe {
                control_points: vec![Vec3::ZERO, Vec3::EX],
                radius: 0.05,
                radius_end: Some(0.03),
                interior_cavity: false,
                samples: 16,
            },
        }
        .to_sdf()
        .expect("valid tapered solid exterior pipe");
        assert!(ext.query(Vec3::new(0.5, 0.1, 0.0)).normal.y() > 0.9);
    }

    #[test]
    fn test_pipeline_rotated_friction_axis_and_mu_bwd() {
        let mats = vec![
            PipelineMaterial {
                mu_fwd: 0.5,
                mu_bwd: None,
                mu_lat: 0.5,
                ..PipelineMaterial::default()
            },
            PipelineMaterial {
                mu_fwd: 0.18,
                mu_bwd: Some(0.72),
                mu_lat: 0.5,
                ..PipelineMaterial::default()
            },
        ];
        let colliders = vec![
            PipelineCollider {
                body_id: 0,
                world_id: 0,
                shape: NpShape::plane(Vec3::EZ, 0.0),
                is_static: true,
                material_id: 0,
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 1,
                world_id: 0,
                shape: NpShape::sphere(0.05),
                material_id: 1,
                friction_axis_local: Some(Vec3::EX),
                ..PipelineCollider::default()
            },
            PipelineCollider {
                body_id: 2,
                world_id: 0,
                shape: NpShape::sphere(0.05),
                material_id: 0,
                friction_axis_local: Some(Vec3::EZ), // collinear with plane normal
                ..PipelineCollider::default()
            },
        ];
        let mut pipe =
            CollisionPipeline::new(1, 0.25, CollisionFilter::new(), mats, colliders);
        let mut buf = ContactsBuffer::new();

        // 0 deg yaw -> tangent_hint == +X, mu_fwd == 0.30, mu_bwd == 0.60, fwd_on_b == true.
        let poses_0 = vec![
            Se3::IDENTITY,
            Se3::new(Vec3::new(0.0, 0.0, 0.04), Quat::IDENTITY),
            Se3::new(Vec3::new(1.0, 0.0, 0.04), Quat::IDENTITY),
        ];
        pipe.collide_into(&poses_0, &mut buf);
        let c1_0 = buf
            .for_world(0)
            .iter()
            .find(|c| c.body_b == 1)
            .expect("body 1 contact");
        let h0 = c1_0.tangent_hint.expect("tangent hint at 0 deg");
        assert!((h0 - Vec3::EX).norm() < 1e-12);
        assert!(c1_0.fwd_on_b);
        assert!((c1_0.mu_fwd - 0.30).abs() < 1e-12);
        assert!((c1_0.mu_bwd - 0.60).abs() < 1e-12);

        let c2 = buf
            .for_world(0)
            .iter()
            .find(|c| c.body_b == 2)
            .expect("body 2 contact");
        assert_eq!(c2.tangent_hint, None);
        assert!(c2.fwd_on_b);
        assert!((c2.mu_bwd - c2.mu_fwd).abs() < 1e-15);

        // 90 deg yaw about Z -> tangent_hint == +Y.
        let poses_90 = vec![
            Se3::IDENTITY,
            Se3::new(
                Vec3::new(0.0, 0.0, 0.04),
                Quat::from_axis_angle(Vec3::EZ, std::f64::consts::FRAC_PI_2),
            ),
            Se3::new(Vec3::new(1.0, 0.0, 0.04), Quat::IDENTITY),
        ];
        pipe.collide_into(&poses_90, &mut buf);
        let c1_90 = buf
            .for_world(0)
            .iter()
            .find(|c| c.body_b == 1)
            .expect("body 1 contact at 90 deg");
        let h90 = c1_90.tangent_hint.expect("tangent hint at 90 deg");
        assert!((h90 - Vec3::EY).norm() < 1e-12);
        assert!(c1_90.fwd_on_b);
        assert!((c1_90.mu_bwd - 0.60).abs() < 1e-12);

        // Legacy Wave 1/2 JSON payloads without new fields deserialize safely.
        let legacy_mat: PipelineMaterial =
            serde_json::from_str(r#"{"mu_fwd":0.4,"mu_lat":0.5}"#).expect("legacy mat");
        assert_eq!(legacy_mat.mu_bwd, None);
        let legacy_col: PipelineCollider =
            serde_json::from_str(r#"{"body_id":1,"world_id":0}"#).expect("legacy col");
        assert_eq!(legacy_col.friction_axis_local, None);
    }
}
