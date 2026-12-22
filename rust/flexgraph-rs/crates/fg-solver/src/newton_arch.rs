//! FlexGraph-Newton v5 Core Architecture Contract (`newton_arch`).
//!
//! Provides a unified, flat, strictly validated FP64 scene/state/control/solver
//! architecture spanning rigid multi-body systems, articulated loops, Cosserat
//! cables, and multi-material MLS-MPM continua across multiple worlds:
//! - [`NewtonModelBuilder`] / [`NewtonModel`]: immutable SoA model with automatic
//!   stable per-world entity grouping and body-index remapping.
//! - [`NewtonState`]: flat mutable double-buffered simulation state with momentum,
//!   kinetic-energy, finiteness, and allocation-reusing copy/swap helpers.
//! - [`NewtonControl`] / [`NewtonStepStats`] / [`PhysicsSolver`]: unified control,
//!   diagnostic, and pluggable solver trait contracts.
//! - [`CoupledMultiSolver`]: sequential multi-physics orchestrator sharing a single
//!   [`CollisionPipeline`] and [`ContactsBuffer`] with guaranteed double-buffer
//!   swap parity (final state always lands in `state_0`) and single-step clock advancement.
//! - [`HeterogeneousWorldRunner`]: Rayon-parallel execution of heterogeneous worlds
//!   paired with independent solvers and per-world collision pipelines.
//!
//! # Spatial Vector Convention
//! All [`Vec6`] spatial twists and wrenches follow `fg_math`'s verified
//! `[linear (0..3); angular (3..6)]` layout (see [`vec6_lin_ang`] and [`make_vec6`]).

use crate::mpm_materials::MpmMaterialCfg;
use fg_contact::filter::{CollisionFilter, PairOverride};
use fg_contact::pipeline::{
    CollisionPipeline, ContactsBuffer, PipelineCollider, PipelineMaterial, PipelineSdfCollider,
};
use fg_math::{Mat3, Quat, Se3, Vec3, Vec6};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Maximum number of rigid bodies permitted in a single [`NewtonModel`].
pub const MAX_NEWTON_BODIES: usize = 100_000;

/// Maximum number of MLS-MPM continuum particles permitted in a single [`NewtonModel`].
pub const MAX_NEWTON_PARTICLES: usize = 2_000_000;

/// Minimum allowed cable edge rest length (m) to prevent degenerate rod tangents.
const MIN_CABLE_EDGE_LEN: f64 = 1e-12;

// ============================================================================
// Spatial Vector Layout Helpers
// ============================================================================

/// Unpack an [`fg_math::Vec6`] into `(linear, angular)` 3-vectors.
///
/// Matches `fg_math`'s verified `[linear (0..3); angular (3..6)]` ordering:
/// twists are `[v; omega]` and wrenches are `[f; tau]`.
#[inline]
pub const fn vec6_lin_ang(v: Vec6) -> (Vec3, Vec3) {
    (v.lin(), v.ang())
}

/// Construct an [`fg_math::Vec6`] from `(linear, angular)` 3-vectors.
///
/// Matches `fg_math`'s verified `[linear (0..3); angular (3..6)]` ordering:
/// twists are `[v; omega]` and wrenches are `[f; tau]`.
#[inline]
pub const fn make_vec6(lin: Vec3, ang: Vec3) -> Vec6 {
    Vec6::from_parts(lin, ang)
}

// ============================================================================
// Validation Helpers
// ============================================================================

#[inline]
fn vec3_is_finite(v: Vec3) -> bool {
    v.0[0].is_finite() && v.0[1].is_finite() && v.0[2].is_finite()
}

#[inline]
fn quat_is_finite(q: Quat) -> bool {
    q.0[0].is_finite() && q.0[1].is_finite() && q.0[2].is_finite() && q.0[3].is_finite()
}

#[inline]
fn quat_is_valid_rot(q: Quat) -> bool {
    quat_is_finite(q) && q.dot(q) > 1e-24
}

#[inline]
fn se3_is_finite(p: Se3) -> bool {
    vec3_is_finite(p.pos) && quat_is_finite(p.rot)
}

#[inline]
fn vec6_is_finite(v: Vec6) -> bool {
    v.0.iter().all(|x| x.is_finite())
}

#[inline]
fn mat3_is_finite(m: Mat3) -> bool {
    m.0.iter().flatten().all(|x| x.is_finite())
}

#[inline]
fn canonical_pair_u32(a: u32, b: u32) -> (u32, u32) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

fn validate_solref(solref: [f64; 2], ctx: &str) -> Result<(), String> {
    let [s0, s1] = solref;
    if !s0.is_finite() || !s1.is_finite() {
        return Err(format!("{ctx}: solref must be finite, got {solref:?}"));
    }
    let disabled = s0 == 0.0 && s1 == 0.0;
    let timeconst_mode = s0 > 0.0 && s1 > 0.0;
    let direct_mode = s0 < 0.0 && s1 <= 0.0;
    if disabled || timeconst_mode || direct_mode {
        Ok(())
    } else {
        Err(format!(
            "{ctx}: invalid solref {solref:?} (expected [0,0], [+tc,+dr], or [-k,-b])"
        ))
    }
}

fn validate_solimp(solimp: [f64; 5], ctx: &str) -> Result<(), String> {
    if solimp.iter().any(|v| !v.is_finite()) {
        return Err(format!("{ctx}: solimp must be finite, got {solimp:?}"));
    }
    let [dmin, dmax, width, midpoint, power] = solimp;
    if !(0.0 < dmin && dmin <= dmax && dmax <= 1.0) {
        return Err(format!(
            "{ctx}: solimp requires 0 < dmin <= dmax <= 1, got dmin={dmin}, dmax={dmax}"
        ));
    }
    if width < 0.0 {
        return Err(format!("{ctx}: solimp width must be >= 0, got {width}"));
    }
    if !(0.0 < midpoint && midpoint < 1.0) {
        return Err(format!(
            "{ctx}: solimp midpoint must be in (0, 1), got {midpoint}"
        ));
    }
    if power < 1.0 {
        return Err(format!("{ctx}: solimp power must be >= 1, got {power}"));
    }
    Ok(())
}

fn validate_material(mat: &PipelineMaterial, idx: usize) -> Result<(), String> {
    let ctx = format!("material[{idx}]");
    for (label, v) in [
        ("mu_fwd", mat.mu_fwd),
        ("mu_lat", mat.mu_lat),
        ("mu_torsion", mat.mu_torsion),
    ] {
        if !v.is_finite() || v < 0.0 {
            return Err(format!("{ctx}: {label} must be finite and >= 0, got {v}"));
        }
    }
    if let Some(mu_bwd) = mat.mu_bwd {
        if !mu_bwd.is_finite() || mu_bwd < 0.0 {
            return Err(format!("{ctx}: mu_bwd must be finite and >= 0, got {mu_bwd}"));
        }
    }
    if !mat.restitution.is_finite() || !(0.0..=1.0).contains(&mat.restitution) {
        return Err(format!(
            "{ctx}: restitution must be finite in [0, 1], got {}",
            mat.restitution
        ));
    }
    validate_solref(mat.solref, &ctx)?;
    validate_solimp(mat.solimp, &ctx)?;
    Ok(())
}

fn validate_body_spec(body: &NewtonBodySpec, idx: usize, n_worlds: usize) -> Result<(), String> {
    let ctx = format!("body[{idx}] ('{}')", body.name);
    if body.world_id >= n_worlds {
        return Err(format!(
            "{ctx}: world_id {} >= n_worlds {n_worlds}",
            body.world_id
        ));
    }
    if body.is_static {
        if !body.mass.is_finite() || body.mass < 0.0 {
            return Err(format!(
                "{ctx}: static mass must be finite and >= 0, got {}",
                body.mass
            ));
        }
        for (k, &inertia) in body.i_body.iter().enumerate() {
            if !inertia.is_finite() || inertia < 0.0 {
                return Err(format!(
                    "{ctx}: static i_body[{k}] must be finite and >= 0, got {inertia}"
                ));
            }
        }
    } else {
        if !body.mass.is_finite() || body.mass <= 0.0 {
            return Err(format!(
                "{ctx}: dynamic mass must be finite and > 0, got {}",
                body.mass
            ));
        }
        for (k, &inertia) in body.i_body.iter().enumerate() {
            if !inertia.is_finite() || inertia <= 0.0 {
                return Err(format!(
                    "{ctx}: dynamic i_body[{k}] must be finite and > 0, got {inertia}"
                ));
            }
        }
    }
    if !se3_is_finite(body.initial_pose) || !quat_is_valid_rot(body.initial_pose.rot) {
        return Err(format!("{ctx}: initial_pose must be finite with non-zero rotation"));
    }
    if !vec6_is_finite(body.initial_vel) {
        return Err(format!("{ctx}: initial_vel contains non-finite value"));
    }
    if !body.linear_damping.is_finite() || body.linear_damping < 0.0 {
        return Err(format!(
            "{ctx}: linear_damping must be finite and >= 0, got {}",
            body.linear_damping
        ));
    }
    if !body.angular_damping.is_finite() || body.angular_damping < 0.0 {
        return Err(format!(
            "{ctx}: angular_damping must be finite and >= 0, got {}",
            body.angular_damping
        ));
    }
    Ok(())
}

fn validate_joint_spec(
    joint: &NewtonJointSpec,
    idx: usize,
    n_worlds: usize,
    bodies: &[NewtonBodySpec],
) -> Result<(), String> {
    let ctx = format!("joint[{idx}] ('{}')", joint.name);
    if joint.world_id >= n_worlds {
        return Err(format!(
            "{ctx}: world_id {} >= n_worlds {n_worlds}",
            joint.world_id
        ));
    }
    if joint.body_a >= bodies.len() {
        return Err(format!(
            "{ctx}: body_a {} >= n_bodies {}",
            joint.body_a,
            bodies.len()
        ));
    }
    if bodies[joint.body_a].world_id != joint.world_id {
        return Err(format!(
            "{ctx}: body_a {} belongs to world {}, expected world {}",
            joint.body_a, bodies[joint.body_a].world_id, joint.world_id
        ));
    }
    if let Some(bb) = joint.body_b {
        if bb >= bodies.len() {
            return Err(format!("{ctx}: body_b {bb} >= n_bodies {}", bodies.len()));
        }
        if bb == joint.body_a {
            return Err(format!("{ctx}: body_b cannot equal body_a ({bb})"));
        }
        if bodies[bb].world_id != joint.world_id {
            return Err(format!(
                "{ctx}: body_b {bb} belongs to world {}, expected world {}",
                bodies[bb].world_id, joint.world_id
            ));
        }
    }
    if !vec3_is_finite(joint.local_anchor_a) || !vec3_is_finite(joint.local_anchor_b) {
        return Err(format!("{ctx}: local anchors must be finite"));
    }
    if !vec3_is_finite(joint.local_axis_a) || !vec3_is_finite(joint.local_axis_b) {
        return Err(format!("{ctx}: local axes must be finite"));
    }
    if matches!(
        joint.kind,
        NewtonJointKind::Revolute | NewtonJointKind::Prismatic
    ) && (joint.local_axis_a.norm_sq() <= 1e-24 || joint.local_axis_b.norm_sq() <= 1e-24)
    {
        return Err(format!("{ctx}: Revolute/Prismatic joint requires non-zero axes"));
    }
    if !quat_is_valid_rot(joint.local_rot_a) || !quat_is_valid_rot(joint.local_rot_b) {
        return Err(format!(
            "{ctx}: local_rot_a/local_rot_b must be finite non-zero quaternions"
        ));
    }
    if !joint.target_distance.is_finite() || joint.target_distance < 0.0 {
        return Err(format!(
            "{ctx}: target_distance must be finite and >= 0, got {}",
            joint.target_distance
        ));
    }
    if let Some(lo) = joint.limit_lower {
        if !lo.is_finite() {
            return Err(format!("{ctx}: limit_lower must be finite"));
        }
    }
    if let Some(hi) = joint.limit_upper {
        if !hi.is_finite() {
            return Err(format!("{ctx}: limit_upper must be finite"));
        }
    }
    if let (Some(lo), Some(hi)) = (joint.limit_lower, joint.limit_upper) {
        if lo > hi {
            return Err(format!(
                "{ctx}: limit_lower ({lo}) must be <= limit_upper ({hi})"
            ));
        }
    }
    for (label, v) in [
        ("motor_kp", joint.motor_kp),
        ("motor_kd", joint.motor_kd),
        ("motor_max_force", joint.motor_max_force),
        ("erp", joint.erp),
        ("cfm", joint.cfm),
    ] {
        if !v.is_finite() || v < 0.0 {
            return Err(format!("{ctx}: {label} must be finite and >= 0, got {v}"));
        }
    }
    Ok(())
}

fn validate_collider_spec(
    col: &PipelineCollider,
    idx: usize,
    n_worlds: usize,
    bodies: &[NewtonBodySpec],
    n_materials: usize,
) -> Result<(), String> {
    let ctx = format!("collider[{idx}]");
    if col.world_id >= n_worlds {
        return Err(format!(
            "{ctx}: world_id {} >= n_worlds {n_worlds}",
            col.world_id
        ));
    }
    if col.body_id >= bodies.len() {
        return Err(format!(
            "{ctx}: body_id {} >= n_bodies {}",
            col.body_id,
            bodies.len()
        ));
    }
    if bodies[col.body_id].world_id != col.world_id {
        return Err(format!(
            "{ctx}: body_id {} belongs to world {}, expected world {}",
            col.body_id, bodies[col.body_id].world_id, col.world_id
        ));
    }
    if col.material_id >= n_materials {
        return Err(format!(
            "{ctx}: material_id {} >= n_materials {n_materials}",
            col.material_id
        ));
    }
    if !col.shape.is_valid() {
        return Err(format!("{ctx}: invalid collision shape {:?}", col.shape));
    }
    if !se3_is_finite(col.local_pose) || !quat_is_valid_rot(col.local_pose.rot) {
        return Err(format!("{ctx}: local_pose must be finite with non-zero rotation"));
    }
    if !col.margin.is_finite() || col.margin < 0.0 {
        return Err(format!(
            "{ctx}: margin must be finite and >= 0, got {}",
            col.margin
        ));
    }
    if let Some(ax) = col.friction_axis_local {
        if !vec3_is_finite(ax) {
            return Err(format!("{ctx}: friction_axis_local must be finite"));
        }
    }
    Ok(())
}

fn validate_sdf_terrain(
    sdf: &PipelineSdfCollider,
    idx: usize,
    n_worlds: usize,
    bodies: &[NewtonBodySpec],
    n_materials: usize,
) -> Result<(), String> {
    let ctx = format!("sdf_terrain[{idx}]");
    if sdf.world_id >= n_worlds {
        return Err(format!(
            "{ctx}: world_id {} >= n_worlds {n_worlds}",
            sdf.world_id
        ));
    }
    if sdf.body_id >= bodies.len() {
        return Err(format!(
            "{ctx}: body_id {} >= n_bodies {}",
            sdf.body_id,
            bodies.len()
        ));
    }
    if bodies[sdf.body_id].world_id != sdf.world_id {
        return Err(format!(
            "{ctx}: body_id {} belongs to world {}, expected world {}",
            sdf.body_id, bodies[sdf.body_id].world_id, sdf.world_id
        ));
    }
    if sdf.material_id >= n_materials {
        return Err(format!(
            "{ctx}: material_id {} >= n_materials {n_materials}",
            sdf.material_id
        ));
    }
    if !sdf.margin.is_finite() || sdf.margin < 0.0 {
        return Err(format!(
            "{ctx}: margin must be finite and >= 0, got {}",
            sdf.margin
        ));
    }
    sdf.to_sdf().map_err(|e| format!("{ctx}: {e}"))?;
    Ok(())
}

fn validate_cable_spec(
    cable: &NewtonCableSpec,
    idx: usize,
    n_worlds: usize,
    bodies: &[NewtonBodySpec],
) -> Result<(), String> {
    let ctx = format!("cable[{idx}] ('{}')", cable.name);
    if cable.world_id >= n_worlds {
        return Err(format!(
            "{ctx}: world_id {} >= n_worlds {n_worlds}",
            cable.world_id
        ));
    }
    if cable.vertices.len() < 2 {
        return Err(format!(
            "{ctx}: cable must have at least 2 vertices, got {}",
            cable.vertices.len()
        ));
    }
    for (vi, &v) in cable.vertices.iter().enumerate() {
        if !vec3_is_finite(v) {
            return Err(format!("{ctx}: vertex[{vi}] contains non-finite value"));
        }
    }
    for (ei, pair) in cable.vertices.windows(2).enumerate() {
        let len = (pair[1] - pair[0]).norm();
        if !len.is_finite() || len <= MIN_CABLE_EDGE_LEN {
            return Err(format!(
                "{ctx}: edge[{ei}] length {len} must be finite and > {MIN_CABLE_EDGE_LEN}"
            ));
        }
    }
    if !cable.radius.is_finite() || cable.radius <= 0.0 {
        return Err(format!(
            "{ctx}: radius must be finite and > 0, got {}",
            cable.radius
        ));
    }
    if !cable.density.is_finite() || cable.density <= 0.0 {
        return Err(format!(
            "{ctx}: density must be finite and > 0, got {}",
            cable.density
        ));
    }
    for (label, v) in [
        ("youngs_modulus", cable.youngs_modulus),
        ("shear_modulus", cable.shear_modulus),
        ("damping", cable.damping),
    ] {
        if !v.is_finite() || v < 0.0 {
            return Err(format!("{ctx}: {label} must be finite and >= 0, got {v}"));
        }
    }
    if let Some(scale) = cable.bending_stiffness_scale {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(format!(
                "{ctx}: bending_stiffness_scale must be finite and > 0, got {scale}"
            ));
        }
    }
    for &pv in &cable.pinned_vertices {
        if pv >= cable.vertices.len() {
            return Err(format!(
                "{ctx}: pinned vertex {pv} >= vertex count {}",
                cable.vertices.len()
            ));
        }
    }
    for (ai, &(vi, body_id, anchor)) in cable.body_attachments.iter().enumerate() {
        if vi >= cable.vertices.len() {
            return Err(format!(
                "{ctx}: attachment[{ai}] vertex {vi} >= vertex count {}",
                cable.vertices.len()
            ));
        }
        if body_id >= bodies.len() {
            return Err(format!(
                "{ctx}: attachment[{ai}] body_id {body_id} >= n_bodies {}",
                bodies.len()
            ));
        }
        if bodies[body_id].world_id != cable.world_id {
            return Err(format!(
                "{ctx}: attachment[{ai}] body_id {body_id} belongs to world {}, expected world {}",
                bodies[body_id].world_id, cable.world_id
            ));
        }
        if !vec3_is_finite(anchor) {
            return Err(format!("{ctx}: attachment[{ai}] local anchor must be finite"));
        }
    }
    Ok(())
}

fn validate_mpm_cloud_spec(
    cloud: &NewtonMpmCloudSpec,
    idx: usize,
    n_worlds: usize,
) -> Result<(), String> {
    let ctx = format!("mpm_cloud[{idx}] ('{}')", cloud.name);
    if cloud.world_id >= n_worlds {
        return Err(format!(
            "{ctx}: world_id {} >= n_worlds {n_worlds}",
            cloud.world_id
        ));
    }
    if cloud.volumes.len() != cloud.positions.len() {
        return Err(format!(
            "{ctx}: volumes len {} != positions len {}",
            cloud.volumes.len(),
            cloud.positions.len()
        ));
    }
    if !cloud.density.is_finite() || cloud.density <= 0.0 {
        return Err(format!(
            "{ctx}: density must be finite and > 0, got {}",
            cloud.density
        ));
    }
    for (pi, &p) in cloud.positions.iter().enumerate() {
        if !vec3_is_finite(p) {
            return Err(format!("{ctx}: position[{pi}] contains non-finite value"));
        }
    }
    for (pi, &vol) in cloud.volumes.iter().enumerate() {
        if !vol.is_finite() || vol <= 0.0 {
            return Err(format!(
                "{ctx}: volume[{pi}] must be finite and > 0, got {vol}"
            ));
        }
    }
    cloud
        .material
        .validate()
        .map_err(|e| format!("{ctx}: invalid material: {e}"))?;
    Ok(())
}

fn validate_world_ranges(
    ranges: &[(usize, usize)],
    n_worlds: usize,
    total_len: usize,
    label: &str,
) -> Result<(), String> {
    if ranges.len() != n_worlds {
        return Err(format!(
            "{label}: range count {} != n_worlds {n_worlds}",
            ranges.len()
        ));
    }
    let mut cursor = 0usize;
    for (w, &(start, end)) in ranges.iter().enumerate() {
        if start != cursor || end < start || end > total_len {
            return Err(format!(
                "{label}: invalid contiguous range ({start}, {end}) for world {w} (expected start={cursor}, total={total_len})"
            ));
        }
        cursor = end;
    }
    if cursor != total_len {
        return Err(format!(
            "{label}: ranges cover {cursor} items, expected {total_len}"
        ));
    }
    Ok(())
}

/// Stably partition `items` by `world_of(item)` into contiguous per-world slices,
/// returning `(sorted_items, world_ranges, old_to_new_index_map)`.
fn partition_by_world<T, F>(
    items: Vec<T>,
    n_worlds: usize,
    world_of: F,
) -> (Vec<T>, Vec<(usize, usize)>, Vec<usize>)
where
    F: Fn(&T) -> usize,
{
    let mut counts = vec![0usize; n_worlds];
    for item in &items {
        counts[world_of(item)] += 1;
    }
    let mut ranges = Vec::with_capacity(n_worlds);
    let mut cursors = Vec::with_capacity(n_worlds);
    let mut offset = 0usize;
    for &c in &counts {
        ranges.push((offset, offset + c));
        cursors.push(offset);
        offset += c;
    }
    let mut slots: Vec<Option<T>> = (0..items.len()).map(|_| None).collect();
    let mut old_to_new = vec![0usize; items.len()];
    for (old_idx, item) in items.into_iter().enumerate() {
        let w = world_of(&item);
        let dst = cursors[w];
        cursors[w] += 1;
        old_to_new[old_idx] = dst;
        slots[dst] = Some(item);
    }
    let sorted: Vec<T> = slots
        .into_iter()
        .map(|slot| slot.expect("partition slot must be populated"))
        .collect();
    (sorted, ranges, old_to_new)
}

// ============================================================================
// Scene Specification Types
// ============================================================================

/// Joint constraint topology supported by [`NewtonJointSpec`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NewtonJointKind {
    /// 3-DOF ball-and-socket constraint tying `local_anchor_a` to `local_anchor_b`.
    Spherical,
    /// 1-DOF rotational hinge around aligned `local_axis_a` / `local_axis_b`.
    #[default]
    Revolute,
    /// 1-DOF linear slider along aligned `local_axis_a` / `local_axis_b`.
    Prismatic,
    /// 0-DOF rigid weld locking both translation and relative orientation.
    Fixed,
    /// Bilateral distance constraint maintaining `target_distance` between anchors.
    Distance,
}

/// Specification for a joint constraint linking `body_a` to `body_b` (or world ground).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct NewtonJointSpec {
    pub world_id: usize,
    pub name: String,
    pub kind: NewtonJointKind,
    pub body_a: usize,
    /// Target body index, or `None` to anchor directly to the world ground frame.
    pub body_b: Option<usize>,
    pub local_anchor_a: Vec3,
    pub local_anchor_b: Vec3,
    pub local_axis_a: Vec3,
    pub local_axis_b: Vec3,
    pub local_rot_a: Quat,
    pub local_rot_b: Quat,
    pub target_distance: f64,
    pub limit_lower: Option<f64>,
    pub limit_upper: Option<f64>,
    pub motor_kp: f64,
    pub motor_kd: f64,
    pub motor_max_force: f64,
    pub erp: f64,
    pub cfm: f64,
}

impl Default for NewtonJointSpec {
    fn default() -> Self {
        Self {
            world_id: 0,
            name: String::new(),
            kind: NewtonJointKind::Revolute,
            body_a: 0,
            body_b: None,
            local_anchor_a: Vec3::ZERO,
            local_anchor_b: Vec3::ZERO,
            local_axis_a: Vec3::EZ,
            local_axis_b: Vec3::EZ,
            local_rot_a: Quat::IDENTITY,
            local_rot_b: Quat::IDENTITY,
            target_distance: 0.0,
            limit_lower: None,
            limit_upper: None,
            motor_kp: 0.0,
            motor_kd: 0.0,
            motor_max_force: 0.0,
            erp: 0.2,
            cfm: 0.0,
        }
    }
}

/// Specification for a rigid body (dynamic or static anchor).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct NewtonBodySpec {
    pub world_id: usize,
    pub name: String,
    pub mass: f64,
    /// Principal rotational inertia diagonal `[Ixx, Iyy, Izz]` in the body frame.
    pub i_body: [f64; 3],
    pub initial_pose: Se3,
    /// Initial world-frame spatial twist `[v; omega]` (`[linear (0..3); angular (3..6)]`).
    pub initial_vel: Vec6,
    pub is_static: bool,
    pub linear_damping: f64,
    pub angular_damping: f64,
}

impl Default for NewtonBodySpec {
    fn default() -> Self {
        Self {
            world_id: 0,
            name: String::new(),
            mass: 1.0,
            i_body: [1.0, 1.0, 1.0],
            initial_pose: Se3::IDENTITY,
            initial_vel: Vec6::ZERO,
            is_static: false,
            linear_damping: 0.0,
            angular_damping: 0.0,
        }
    }
}

/// Specification for a Cosserat / elastic cable polyline with optional pins and body attachments.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct NewtonCableSpec {
    pub world_id: usize,
    pub name: String,
    pub vertices: Vec<Vec3>,
    pub radius: f64,
    pub density: f64,
    pub youngs_modulus: f64,
    pub shear_modulus: f64,
    pub damping: f64,
    pub pinned_vertices: Vec<usize>,
    /// Rigid attachments formatted as `(cable_local_vertex_idx, body_id, body_local_anchor)`.
    pub body_attachments: Vec<(usize, usize, Vec3)>,
    /// When `true`, preserve the initial polyline bending angles as rest curvature.
    #[serde(default)]
    pub rest_curvature: bool,
    /// Optional multiplier applied to bending stiffness `EI` while keeping axial `EA` at full `E`.
    /// `None` defaults to `1.0` (isotropic circular rod).
    #[serde(default)]
    pub bending_stiffness_scale: Option<f64>,
}

impl Default for NewtonCableSpec {
    fn default() -> Self {
        Self {
            world_id: 0,
            name: String::new(),
            vertices: Vec::new(),
            radius: 0.005,
            density: 1200.0,
            youngs_modulus: 1.0e7,
            shear_modulus: 3.5e6,
            damping: 0.01,
            pinned_vertices: Vec::new(),
            body_attachments: Vec::new(),
            rest_curvature: false,
            bending_stiffness_scale: None,
        }
    }
}

/// Specification for a homogeneous MLS-MPM continuum particle cloud.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct NewtonMpmCloudSpec {
    pub world_id: usize,
    pub name: String,
    pub positions: Vec<Vec3>,
    pub volumes: Vec<f64>,
    pub density: f64,
    pub material: MpmMaterialCfg,
}

impl Default for NewtonMpmCloudSpec {
    fn default() -> Self {
        Self {
            world_id: 0,
            name: String::new(),
            positions: Vec::new(),
            volumes: Vec::new(),
            density: 1600.0,
            material: MpmMaterialCfg::default(),
        }
    }
}

// ============================================================================
// NewtonModelBuilder & Immutable Flat NewtonModel
// ============================================================================

/// Fluent builder constructing a validated, per-world-contiguous [`NewtonModel`].
///
/// Entities may be inserted in any world order; [`Self::finalize`] stably partitions
/// every entity array into contiguous per-world ranges and remaps all body indices
/// across joints, colliders, cable attachments, exclusions, and pair overrides.
#[derive(Clone, Debug, Default)]
pub struct NewtonModelBuilder {
    world_gravity: Vec<Vec3>,
    materials: Vec<PipelineMaterial>,
    bodies: Vec<NewtonBodySpec>,
    joints: Vec<NewtonJointSpec>,
    colliders: Vec<PipelineCollider>,
    sdf_terrains: Vec<PipelineSdfCollider>,
    cables: Vec<NewtonCableSpec>,
    mpm_clouds: Vec<NewtonMpmCloudSpec>,
    exclude_pairs: Vec<(u32, u32)>,
    pair_overrides: Vec<((u32, u32), PairOverride)>,
}

impl NewtonModelBuilder {
    /// Create an empty model builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a new world with the given gravity vector and return its `world_id`.
    pub fn add_world(&mut self, gravity: Vec3) -> usize {
        let id = self.world_gravity.len();
        self.world_gravity.push(gravity);
        id
    }

    /// Register a collision material and return its `material_id`.
    pub fn add_material(&mut self, mat: PipelineMaterial) -> usize {
        let id = self.materials.len();
        self.materials.push(mat);
        id
    }

    /// Register a rigid body specification and return its pre-finalize `body_id`.
    pub fn add_body(&mut self, spec: NewtonBodySpec) -> usize {
        let id = self.bodies.len();
        self.bodies.push(spec);
        id
    }

    /// Register a joint constraint specification and return its pre-finalize `joint_id`.
    pub fn add_joint(&mut self, spec: NewtonJointSpec) -> usize {
        let id = self.joints.len();
        self.joints.push(spec);
        id
    }

    /// Register a collision primitive attached to a body and return its pre-finalize `collider_id`.
    pub fn add_collider(&mut self, col: PipelineCollider) -> usize {
        let id = self.colliders.len();
        self.colliders.push(col);
        id
    }

    /// Register a static SDF terrain collider attached to a body.
    pub fn add_sdf_terrain(&mut self, sdf: PipelineSdfCollider) {
        self.sdf_terrains.push(sdf);
    }

    /// Register a Cosserat cable specification and return its pre-finalize `cable_id`.
    pub fn add_cable(&mut self, spec: NewtonCableSpec) -> usize {
        let id = self.cables.len();
        self.cables.push(spec);
        id
    }

    /// Register an MLS-MPM particle cloud specification and return its pre-finalize `cloud_id`.
    pub fn add_mpm_cloud(&mut self, spec: NewtonMpmCloudSpec) -> usize {
        let id = self.mpm_clouds.len();
        self.mpm_clouds.push(spec);
        id
    }

    /// Symmetrically exclude `(body_a, body_b)` (using pre-finalize body indices).
    pub fn add_exclude_pair(&mut self, body_a: u32, body_b: u32) -> &mut Self {
        self.exclude_pairs.push((body_a, body_b));
        self
    }

    /// Register an explicit symmetric [`PairOverride`] for `(body_a, body_b)`
    /// (using pre-finalize body indices).
    pub fn add_pair_override(
        &mut self,
        body_a: u32,
        body_b: u32,
        ov: PairOverride,
    ) -> &mut Self {
        self.pair_overrides.push(((body_a, body_b), ov));
        self
    }

    /// Validate all specifications, stably partition entities by world, remap all body
    /// references, and flatten cable and MPM SoA buffers into an immutable [`NewtonModel`].
    pub fn finalize(self) -> Result<NewtonModel, String> {
        let n_worlds = self.world_gravity.len();
        if n_worlds == 0 {
            return Err("NewtonModel requires at least 1 world".to_string());
        }
        for (w, &g) in self.world_gravity.iter().enumerate() {
            if !vec3_is_finite(g) {
                return Err(format!("world[{w}]: gravity contains non-finite value"));
            }
        }
        if self.bodies.len() > MAX_NEWTON_BODIES {
            return Err(format!(
                "body count {} exceeds MAX_NEWTON_BODIES ({MAX_NEWTON_BODIES})",
                self.bodies.len()
            ));
        }

        let mut total_mpm_particles = 0usize;
        for (ci, cloud) in self.mpm_clouds.iter().enumerate() {
            total_mpm_particles = total_mpm_particles
                .checked_add(cloud.positions.len())
                .ok_or_else(|| format!("mpm_cloud[{ci}]: total particle count overflow"))?;
        }
        if total_mpm_particles > MAX_NEWTON_PARTICLES {
            return Err(format!(
                "particle count {total_mpm_particles} exceeds MAX_NEWTON_PARTICLES ({MAX_NEWTON_PARTICLES})"
            ));
        }

        for (mi, mat) in self.materials.iter().enumerate() {
            validate_material(mat, mi)?;
        }
        for (bi, body) in self.bodies.iter().enumerate() {
            validate_body_spec(body, bi, n_worlds)?;
        }
        for (ji, joint) in self.joints.iter().enumerate() {
            validate_joint_spec(joint, ji, n_worlds, &self.bodies)?;
        }
        for (ci, col) in self.colliders.iter().enumerate() {
            validate_collider_spec(col, ci, n_worlds, &self.bodies, self.materials.len())?;
        }
        for (si, sdf) in self.sdf_terrains.iter().enumerate() {
            validate_sdf_terrain(sdf, si, n_worlds, &self.bodies, self.materials.len())?;
        }
        for (ci, cable) in self.cables.iter().enumerate() {
            validate_cable_spec(cable, ci, n_worlds, &self.bodies)?;
        }
        for (ci, cloud) in self.mpm_clouds.iter().enumerate() {
            validate_mpm_cloud_spec(cloud, ci, n_worlds)?;
        }
        for (ei, &(a, b)) in self.exclude_pairs.iter().enumerate() {
            if a as usize >= self.bodies.len() || b as usize >= self.bodies.len() {
                return Err(format!(
                    "exclude_pair[{ei}] ({a}, {b}) exceeds n_bodies {}",
                    self.bodies.len()
                ));
            }
        }
        for (oi, &((a, b), ov)) in self.pair_overrides.iter().enumerate() {
            if a as usize >= self.bodies.len() || b as usize >= self.bodies.len() {
                return Err(format!(
                    "pair_override[{oi}] ({a}, {b}) exceeds n_bodies {}",
                    self.bodies.len()
                ));
            }
            if !ov.is_valid() {
                return Err(format!("pair_override[{oi}] ({a}, {b}) has invalid parameters"));
            }
        }

        // Stably partition every entity array by world_id and remap body references.
        let (bodies, world_body_ranges, body_map) =
            partition_by_world(self.bodies, n_worlds, |b| b.world_id);
        let (mut joints, world_joint_ranges, _) =
            partition_by_world(self.joints, n_worlds, |j| j.world_id);
        let (mut colliders, world_collider_ranges, _) =
            partition_by_world(self.colliders, n_worlds, |c| c.world_id);
        let (mut cables, world_cable_ranges, _) =
            partition_by_world(self.cables, n_worlds, |c| c.world_id);
        let (mpm_clouds, world_mpm_ranges, _) =
            partition_by_world(self.mpm_clouds, n_worlds, |c| c.world_id);

        for joint in &mut joints {
            joint.body_a = body_map[joint.body_a];
            joint.body_b = joint.body_b.map(|bb| body_map[bb]);
        }
        for col in &mut colliders {
            col.body_id = body_map[col.body_id];
        }
        let mut sdf_terrains = self.sdf_terrains;
        for sdf in &mut sdf_terrains {
            sdf.body_id = body_map[sdf.body_id];
        }
        for cable in &mut cables {
            for att in &mut cable.body_attachments {
                att.1 = body_map[att.1];
            }
        }
        let exclude_pairs: Vec<(u32, u32)> = self
            .exclude_pairs
            .into_iter()
            .map(|(a, b)| canonical_pair_u32(body_map[a as usize] as u32, body_map[b as usize] as u32))
            .collect();
        let pair_overrides: Vec<((u32, u32), PairOverride)> = self
            .pair_overrides
            .into_iter()
            .map(|((a, b), ov)| {
                let key =
                    canonical_pair_u32(body_map[a as usize] as u32, body_map[b as usize] as u32);
                (key, ov)
            })
            .collect();

        // Flatten cable SoA buffers with exact lumped half-edge mass conservation.
        let mut cable_vertex_offsets = Vec::with_capacity(cables.len() + 1);
        let mut cable_edge_offsets = Vec::with_capacity(cables.len() + 1);
        let mut cable_init_pos = Vec::new();
        let mut cable_vertex_mass = Vec::new();
        let mut cable_vertex_radius = Vec::new();
        let mut cable_vertex_pinned = Vec::new();
        let mut cable_edge_rest_len = Vec::new();
        let mut cable_edge_pairs = Vec::new();

        cable_vertex_offsets.push(0);
        cable_edge_offsets.push(0);
        for cable in &cables {
            let v_base = cable_init_pos.len();
            let nv = cable.vertices.len();
            let area = PI * cable.radius * cable.radius;
            let linear_density = cable.density * area;

            cable_init_pos.extend_from_slice(&cable.vertices);
            cable_vertex_mass.resize(v_base + nv, 0.0);
            cable_vertex_radius.resize(v_base + nv, cable.radius);
            cable_vertex_pinned.resize(v_base + nv, false);

            for &pv in &cable.pinned_vertices {
                cable_vertex_pinned[v_base + pv] = true;
            }
            for i in 0..(nv - 1) {
                let v0 = v_base + i;
                let v1 = v_base + i + 1;
                let rest_len = (cable.vertices[i + 1] - cable.vertices[i]).norm();
                let half_mass = 0.5 * linear_density * rest_len;
                cable_vertex_mass[v0] += half_mass;
                cable_vertex_mass[v1] += half_mass;
                cable_edge_rest_len.push(rest_len);
                cable_edge_pairs.push((v0, v1));
            }
            cable_vertex_offsets.push(cable_init_pos.len());
            cable_edge_offsets.push(cable_edge_pairs.len());
        }
        let total_cable_vertices = cable_init_pos.len();
        let total_cable_edges = cable_edge_pairs.len();
        let cable_rest_curvature: Vec<bool> = cables.iter().map(|c| c.rest_curvature).collect();

        // Flatten MPM SoA buffers.
        let mut mpm_particle_offsets = Vec::with_capacity(mpm_clouds.len() + 1);
        let mut particle_init_pos = Vec::with_capacity(total_mpm_particles);
        let mut particle_mass = Vec::with_capacity(total_mpm_particles);
        let mut particle_vol = Vec::with_capacity(total_mpm_particles);
        let mut particle_cloud_id = Vec::with_capacity(total_mpm_particles);
        let mut particle_world_id = Vec::with_capacity(total_mpm_particles);

        mpm_particle_offsets.push(0);
        for (cloud_id, cloud) in mpm_clouds.iter().enumerate() {
            for (&pos, &vol) in cloud.positions.iter().zip(cloud.volumes.iter()) {
                particle_init_pos.push(pos);
                particle_vol.push(vol);
                particle_mass.push(cloud.density * vol);
                particle_cloud_id.push(cloud_id);
                particle_world_id.push(cloud.world_id);
            }
            mpm_particle_offsets.push(particle_init_pos.len());
        }

        let model = NewtonModel {
            world_gravity: self.world_gravity,
            world_body_ranges,
            world_joint_ranges,
            world_collider_ranges,
            world_cable_ranges,
            world_mpm_ranges,
            materials: self.materials,
            colliders,
            sdf_terrains,
            exclude_pairs,
            pair_overrides,
            bodies,
            joints,
            cables,
            mpm_clouds,
            cable_vertex_offsets,
            cable_edge_offsets,
            total_cable_vertices,
            total_cable_edges,
            mpm_particle_offsets,
            total_mpm_particles,
            particle_init_pos,
            particle_mass,
            particle_vol,
            particle_cloud_id,
            particle_world_id,
            cable_init_pos,
            cable_vertex_mass,
            cable_vertex_radius,
            cable_vertex_pinned,
            cable_edge_rest_len,
            cable_edge_pairs,
            cable_rest_curvature,
        };
        model.validate()?;
        Ok(model)
    }
}

/// Immutable flat SoA multi-world model uniting rigid bodies, joints, collision
/// geometries, Cosserat cables, and MLS-MPM continua.
///
/// Every `world_*_ranges` vector stores contiguous half-open `(start, end)` slices
/// indexed by `world_id`. CSR offset vectors (`cable_vertex_offsets`,
/// `cable_edge_offsets`, `mpm_particle_offsets`) have length `entity_count + 1`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NewtonModel {
    pub world_gravity: Vec<Vec3>,
    pub world_body_ranges: Vec<(usize, usize)>,
    pub world_joint_ranges: Vec<(usize, usize)>,
    pub world_collider_ranges: Vec<(usize, usize)>,
    pub world_cable_ranges: Vec<(usize, usize)>,
    pub world_mpm_ranges: Vec<(usize, usize)>,
    pub materials: Vec<PipelineMaterial>,
    pub colliders: Vec<PipelineCollider>,
    #[serde(default)]
    pub sdf_terrains: Vec<PipelineSdfCollider>,
    pub exclude_pairs: Vec<(u32, u32)>,
    pub pair_overrides: Vec<((u32, u32), PairOverride)>,
    pub bodies: Vec<NewtonBodySpec>,
    pub joints: Vec<NewtonJointSpec>,
    pub cables: Vec<NewtonCableSpec>,
    pub mpm_clouds: Vec<NewtonMpmCloudSpec>,
    pub cable_vertex_offsets: Vec<usize>,
    pub cable_edge_offsets: Vec<usize>,
    pub total_cable_vertices: usize,
    pub total_cable_edges: usize,
    pub mpm_particle_offsets: Vec<usize>,
    pub total_mpm_particles: usize,
    pub particle_init_pos: Vec<Vec3>,
    pub particle_mass: Vec<f64>,
    pub particle_vol: Vec<f64>,
    pub particle_cloud_id: Vec<usize>,
    pub particle_world_id: Vec<usize>,
    pub cable_init_pos: Vec<Vec3>,
    pub cable_vertex_mass: Vec<f64>,
    pub cable_vertex_radius: Vec<f64>,
    pub cable_vertex_pinned: Vec<bool>,
    pub cable_edge_rest_len: Vec<f64>,
    pub cable_edge_pairs: Vec<(usize, usize)>,
    #[serde(default)]
    pub cable_rest_curvature: Vec<bool>,
}

impl NewtonModel {
    /// Number of independent simulation worlds contained in this model.
    #[inline]
    pub fn n_worlds(&self) -> usize {
        self.world_gravity.len()
    }

    /// Build a [`CollisionPipeline`] configured with this model's materials, colliders,
    /// exclusion pairs, and explicit pair overrides.
    pub fn build_collision_pipeline(&self, cell_size: f64) -> CollisionPipeline {
        let mut filter = CollisionFilter::new();
        for &(a, b) in &self.exclude_pairs {
            filter.exclude_pair(a, b);
        }
        for &((a, b), ov) in &self.pair_overrides {
            filter.set_pair_override(a, b, ov);
        }
        let cs = if cell_size.is_finite() && cell_size > 0.0 {
            cell_size
        } else {
            0.1
        };
        let mut pipe = CollisionPipeline::new(
            self.n_worlds(),
            cs,
            filter,
            self.materials.clone(),
            self.colliders.clone(),
        );
        for spec in &self.sdf_terrains {
            if let Ok(sdf) = spec.to_sdf() {
                pipe.add_sdf_field(
                    spec.world_id,
                    spec.body_id,
                    spec.material_id,
                    spec.margin,
                    sdf,
                );
            }
        }
        pipe
    }

    /// Strictly validate every budget limit, contiguous world partition, entity
    /// reference, material parameter, and flattened SoA buffer length.
    pub fn validate(&self) -> Result<(), String> {
        let n_worlds = self.world_gravity.len();
        if n_worlds == 0 {
            return Err("NewtonModel requires at least 1 world".to_string());
        }
        if self.bodies.len() > MAX_NEWTON_BODIES {
            return Err(format!(
                "body count {} exceeds MAX_NEWTON_BODIES ({MAX_NEWTON_BODIES})",
                self.bodies.len()
            ));
        }
        if self.total_mpm_particles > MAX_NEWTON_PARTICLES {
            return Err(format!(
                "particle count {} exceeds MAX_NEWTON_PARTICLES ({MAX_NEWTON_PARTICLES})",
                self.total_mpm_particles
            ));
        }
        for (w, &g) in self.world_gravity.iter().enumerate() {
            if !vec3_is_finite(g) {
                return Err(format!("world[{w}]: gravity contains non-finite value"));
            }
        }

        validate_world_ranges(
            &self.world_body_ranges,
            n_worlds,
            self.bodies.len(),
            "world_body_ranges",
        )?;
        validate_world_ranges(
            &self.world_joint_ranges,
            n_worlds,
            self.joints.len(),
            "world_joint_ranges",
        )?;
        validate_world_ranges(
            &self.world_collider_ranges,
            n_worlds,
            self.colliders.len(),
            "world_collider_ranges",
        )?;
        validate_world_ranges(
            &self.world_cable_ranges,
            n_worlds,
            self.cables.len(),
            "world_cable_ranges",
        )?;
        validate_world_ranges(
            &self.world_mpm_ranges,
            n_worlds,
            self.mpm_clouds.len(),
            "world_mpm_ranges",
        )?;

        for (mi, mat) in self.materials.iter().enumerate() {
            validate_material(mat, mi)?;
        }
        for (w, &(s, e)) in self.world_body_ranges.iter().enumerate() {
            for bi in s..e {
                if self.bodies[bi].world_id != w {
                    return Err(format!(
                        "body[{bi}] world_id {} does not match range world {w}",
                        self.bodies[bi].world_id
                    ));
                }
                validate_body_spec(&self.bodies[bi], bi, n_worlds)?;
            }
        }
        for (w, &(s, e)) in self.world_joint_ranges.iter().enumerate() {
            for ji in s..e {
                if self.joints[ji].world_id != w {
                    return Err(format!(
                        "joint[{ji}] world_id {} does not match range world {w}",
                        self.joints[ji].world_id
                    ));
                }
                validate_joint_spec(&self.joints[ji], ji, n_worlds, &self.bodies)?;
            }
        }
        for (w, &(s, e)) in self.world_collider_ranges.iter().enumerate() {
            for ci in s..e {
                if self.colliders[ci].world_id != w {
                    return Err(format!(
                        "collider[{ci}] world_id {} does not match range world {w}",
                        self.colliders[ci].world_id
                    ));
                }
                validate_collider_spec(
                    &self.colliders[ci],
                    ci,
                    n_worlds,
                    &self.bodies,
                    self.materials.len(),
                )?;
            }
        }
        for (si, sdf) in self.sdf_terrains.iter().enumerate() {
            validate_sdf_terrain(sdf, si, n_worlds, &self.bodies, self.materials.len())?;
        }
        for (w, &(s, e)) in self.world_cable_ranges.iter().enumerate() {
            for ci in s..e {
                if self.cables[ci].world_id != w {
                    return Err(format!(
                        "cable[{ci}] world_id {} does not match range world {w}",
                        self.cables[ci].world_id
                    ));
                }
                validate_cable_spec(&self.cables[ci], ci, n_worlds, &self.bodies)?;
            }
        }
        for (w, &(s, e)) in self.world_mpm_ranges.iter().enumerate() {
            for ci in s..e {
                if self.mpm_clouds[ci].world_id != w {
                    return Err(format!(
                        "mpm_cloud[{ci}] world_id {} does not match range world {w}",
                        self.mpm_clouds[ci].world_id
                    ));
                }
                validate_mpm_cloud_spec(&self.mpm_clouds[ci], ci, n_worlds)?;
            }
        }

        for (ei, &(a, b)) in self.exclude_pairs.iter().enumerate() {
            if a as usize >= self.bodies.len() || b as usize >= self.bodies.len() {
                return Err(format!(
                    "exclude_pair[{ei}] ({a}, {b}) exceeds n_bodies {}",
                    self.bodies.len()
                ));
            }
        }
        for (oi, &((a, b), ov)) in self.pair_overrides.iter().enumerate() {
            if a as usize >= self.bodies.len() || b as usize >= self.bodies.len() {
                return Err(format!(
                    "pair_override[{oi}] ({a}, {b}) exceeds n_bodies {}",
                    self.bodies.len()
                ));
            }
            if !ov.is_valid() {
                return Err(format!("pair_override[{oi}] ({a}, {b}) has invalid parameters"));
            }
        }

        // Validate cable CSR offsets and SoA buffers.
        if self.cable_vertex_offsets.len() != self.cables.len() + 1
            || self.cable_edge_offsets.len() != self.cables.len() + 1
        {
            return Err("cable CSR offset array length mismatch".to_string());
        }
        if self.cable_vertex_offsets[0] != 0 || self.cable_edge_offsets[0] != 0 {
            return Err("cable CSR offsets must start at 0".to_string());
        }
        for (ci, cable) in self.cables.iter().enumerate() {
            let v_span = self.cable_vertex_offsets[ci + 1]
                .checked_sub(self.cable_vertex_offsets[ci])
                .ok_or_else(|| format!("cable[{ci}]: non-monotonic vertex offset"))?;
            let e_span = self.cable_edge_offsets[ci + 1]
                .checked_sub(self.cable_edge_offsets[ci])
                .ok_or_else(|| format!("cable[{ci}]: non-monotonic edge offset"))?;
            if v_span != cable.vertices.len() || e_span != cable.vertices.len() - 1 {
                return Err(format!("cable[{ci}]: CSR offset span mismatch"));
            }
        }
        if self.cable_vertex_offsets[self.cables.len()] != self.total_cable_vertices
            || self.cable_edge_offsets[self.cables.len()] != self.total_cable_edges
        {
            return Err("cable totals do not match final CSR offsets".to_string());
        }
        if self.cable_init_pos.len() != self.total_cable_vertices
            || self.cable_vertex_mass.len() != self.total_cable_vertices
            || self.cable_vertex_radius.len() != self.total_cable_vertices
            || self.cable_vertex_pinned.len() != self.total_cable_vertices
        {
            return Err("cable vertex SoA length mismatch".to_string());
        }
        if self.cable_edge_rest_len.len() != self.total_cable_edges
            || self.cable_edge_pairs.len() != self.total_cable_edges
        {
            return Err("cable edge SoA length mismatch".to_string());
        }
        if !self.cable_rest_curvature.is_empty()
            && self.cable_rest_curvature.len() != self.cables.len()
        {
            return Err("cable_rest_curvature length mismatch".to_string());
        }
        for (ei, &(v0, v1)) in self.cable_edge_pairs.iter().enumerate() {
            if v0 >= self.total_cable_vertices || v1 >= self.total_cable_vertices {
                return Err(format!("cable_edge_pairs[{ei}] out of bounds"));
            }
            let len = self.cable_edge_rest_len[ei];
            if !len.is_finite() || len <= MIN_CABLE_EDGE_LEN {
                return Err(format!("cable_edge_rest_len[{ei}] invalid: {len}"));
            }
        }
        for (vi, (&m, &r)) in self
            .cable_vertex_mass
            .iter()
            .zip(self.cable_vertex_radius.iter())
            .enumerate()
        {
            if !m.is_finite() || m <= 0.0 || !r.is_finite() || r <= 0.0 {
                return Err(format!("cable vertex[{vi}] invalid mass/radius ({m}, {r})"));
            }
        }

        // Validate MPM CSR offsets and SoA buffers.
        if self.mpm_particle_offsets.len() != self.mpm_clouds.len() + 1 {
            return Err("mpm_particle_offsets length mismatch".to_string());
        }
        if self.mpm_particle_offsets[0] != 0 {
            return Err("mpm_particle_offsets must start at 0".to_string());
        }
        for (ci, cloud) in self.mpm_clouds.iter().enumerate() {
            let p_span = self.mpm_particle_offsets[ci + 1]
                .checked_sub(self.mpm_particle_offsets[ci])
                .ok_or_else(|| format!("mpm_cloud[{ci}]: non-monotonic particle offset"))?;
            if p_span != cloud.positions.len() {
                return Err(format!("mpm_cloud[{ci}]: particle offset span mismatch"));
            }
        }
        if self.mpm_particle_offsets[self.mpm_clouds.len()] != self.total_mpm_particles {
            return Err("total_mpm_particles does not match final CSR offset".to_string());
        }
        if self.particle_init_pos.len() != self.total_mpm_particles
            || self.particle_mass.len() != self.total_mpm_particles
            || self.particle_vol.len() != self.total_mpm_particles
            || self.particle_cloud_id.len() != self.total_mpm_particles
            || self.particle_world_id.len() != self.total_mpm_particles
        {
            return Err("MPM particle SoA length mismatch".to_string());
        }
        for (pi, (&cid, &wid)) in self
            .particle_cloud_id
            .iter()
            .zip(self.particle_world_id.iter())
            .enumerate()
        {
            if cid >= self.mpm_clouds.len() || wid != self.mpm_clouds[cid].world_id {
                return Err(format!(
                    "particle[{pi}] invalid cloud/world id ({cid}, {wid})"
                ));
            }
            if !self.particle_mass[pi].is_finite()
                || self.particle_mass[pi] <= 0.0
                || !self.particle_vol[pi].is_finite()
                || self.particle_vol[pi] <= 0.0
            {
                return Err(format!("particle[{pi}] invalid mass/volume"));
            }
        }

        Ok(())
    }

    /// Extract a self-contained single-world [`NewtonModel`] for `world_id`, remapping
    /// `world_id -> 0` and all body indices to contiguous `0..n_world_bodies`.
    pub fn extract_world_submodel(&self, world_id: usize) -> Result<NewtonModel, String> {
        if world_id >= self.n_worlds() {
            return Err(format!(
                "world_id {world_id} >= n_worlds {}",
                self.n_worlds()
            ));
        }
        let mut builder = NewtonModelBuilder::new();
        builder.add_world(self.world_gravity[world_id]);
        for &mat in &self.materials {
            builder.add_material(mat);
        }

        let (b_start, b_end) = self.world_body_ranges[world_id];
        for b in &self.bodies[b_start..b_end] {
            let mut spec = b.clone();
            spec.world_id = 0;
            builder.add_body(spec);
        }

        let (j_start, j_end) = self.world_joint_ranges[world_id];
        for j in &self.joints[j_start..j_end] {
            let mut spec = j.clone();
            spec.world_id = 0;
            spec.body_a -= b_start;
            spec.body_b = spec.body_b.map(|bb| bb - b_start);
            builder.add_joint(spec);
        }

        let (c_start, c_end) = self.world_collider_ranges[world_id];
        for &c in &self.colliders[c_start..c_end] {
            let mut col = c;
            col.world_id = 0;
            col.body_id -= b_start;
            builder.add_collider(col);
        }
        for sdf in &self.sdf_terrains {
            if sdf.world_id == world_id {
                let mut spec = sdf.clone();
                spec.world_id = 0;
                spec.body_id -= b_start;
                builder.add_sdf_terrain(spec);
            }
        }

        let (cb_start, cb_end) = self.world_cable_ranges[world_id];
        for cb in &self.cables[cb_start..cb_end] {
            let mut spec = cb.clone();
            spec.world_id = 0;
            for att in &mut spec.body_attachments {
                att.1 -= b_start;
            }
            builder.add_cable(spec);
        }

        let (m_start, m_end) = self.world_mpm_ranges[world_id];
        for m in &self.mpm_clouds[m_start..m_end] {
            let mut spec = m.clone();
            spec.world_id = 0;
            builder.add_mpm_cloud(spec);
        }

        for &(a, b) in &self.exclude_pairs {
            let (au, bu) = (a as usize, b as usize);
            if au >= b_start && au < b_end && bu >= b_start && bu < b_end {
                builder.add_exclude_pair((au - b_start) as u32, (bu - b_start) as u32);
            }
        }
        for &((a, b), ov) in &self.pair_overrides {
            let (au, bu) = (a as usize, b as usize);
            if au >= b_start && au < b_end && bu >= b_start && bu < b_end {
                builder.add_pair_override((au - b_start) as u32, (bu - b_start) as u32, ov);
            }
        }

        builder.finalize()
    }
}

// ============================================================================
// Mutable State, Control & Step Diagnostics
// ============================================================================

/// Flat mutable simulation state shared across rigid, cable, and MLS-MPM solvers.
///
/// Designed for zero-allocation double-buffering via [`Self::swap`] and [`Self::copy_from`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct NewtonState {
    pub body_pose: Vec<Se3>,
    /// World-frame spatial velocity `[v; omega]` (`[linear (0..3); angular (3..6)]`).
    pub body_vel: Vec<Vec6>,
    /// Accumulated world-frame external wrench `[f; tau]` (`[linear (0..3); angular (3..6)]`).
    pub body_ext_wrench: Vec<Vec6>,
    pub particle_pos: Vec<Vec3>,
    pub particle_vel: Vec<Vec3>,
    pub particle_f: Vec<Mat3>,
    pub particle_c: Vec<Mat3>,
    pub particle_jp: Vec<f64>,
    pub particle_vc: Vec<f64>,
    pub cable_pos: Vec<Vec3>,
    pub cable_vel: Vec<Vec3>,
    pub cable_edge_quat: Vec<Quat>,
    pub cable_edge_omega: Vec<Vec3>,
    pub time: f64,
    pub step_count: u64,
}

impl NewtonState {
    /// Allocate an initialized state matching all entity counts and rest poses in `model`.
    pub fn allocate_for(model: &NewtonModel) -> Self {
        let nb = model.bodies.len();
        let np = model.total_mpm_particles;
        let ncv = model.total_cable_vertices;
        let nce = model.total_cable_edges;

        let body_pose = model.bodies.iter().map(|b| b.initial_pose).collect();
        let body_vel = model.bodies.iter().map(|b| b.initial_vel).collect();
        let cable_edge_quat = model
            .cable_edge_pairs
            .iter()
            .map(|&(v0, v1)| {
                let tangent =
                    (model.cable_init_pos[v1] - model.cable_init_pos[v0]).normalized_or(Vec3::EX);
                Quat::from_two_unit_vectors(Vec3::EX, tangent)
            })
            .collect();

        Self {
            body_pose,
            body_vel,
            body_ext_wrench: vec![Vec6::ZERO; nb],
            particle_pos: model.particle_init_pos.clone(),
            particle_vel: vec![Vec3::ZERO; np],
            particle_f: vec![Mat3::IDENTITY; np],
            particle_c: vec![Mat3::ZERO; np],
            particle_jp: vec![1.0; np],
            particle_vc: vec![0.0; np],
            cable_pos: model.cable_init_pos.clone(),
            cable_vel: vec![Vec3::ZERO; ncv],
            cable_edge_quat,
            cable_edge_omega: vec![Vec3::ZERO; nce],
            time: 0.0,
            step_count: 0,
        }
    }

    /// Copy all buffers from `other` into `self`, reusing existing heap allocations.
    pub fn copy_from(&mut self, other: &Self) {
        self.body_pose.clone_from(&other.body_pose);
        self.body_vel.clone_from(&other.body_vel);
        self.body_ext_wrench.clone_from(&other.body_ext_wrench);
        self.particle_pos.clone_from(&other.particle_pos);
        self.particle_vel.clone_from(&other.particle_vel);
        self.particle_f.clone_from(&other.particle_f);
        self.particle_c.clone_from(&other.particle_c);
        self.particle_jp.clone_from(&other.particle_jp);
        self.particle_vc.clone_from(&other.particle_vc);
        self.cable_pos.clone_from(&other.cable_pos);
        self.cable_vel.clone_from(&other.cable_vel);
        self.cable_edge_quat.clone_from(&other.cable_edge_quat);
        self.cable_edge_omega.clone_from(&other.cable_edge_omega);
        self.time = other.time;
        self.step_count = other.step_count;
    }

    /// Swap all buffers and simulation counters between `self` and `other` in O(1).
    #[inline]
    pub fn swap(&mut self, other: &mut Self) {
        std::mem::swap(self, other);
    }

    /// Return `true` iff every scalar field across all domains is finite.
    pub fn is_finite(&self) -> bool {
        self.time.is_finite()
            && self.body_pose.iter().all(|&p| se3_is_finite(p))
            && self.body_vel.iter().all(|&v| vec6_is_finite(v))
            && self.body_ext_wrench.iter().all(|&w| vec6_is_finite(w))
            && self.particle_pos.iter().all(|&p| vec3_is_finite(p))
            && self.particle_vel.iter().all(|&v| vec3_is_finite(v))
            && self.particle_f.iter().all(|&f| mat3_is_finite(f))
            && self.particle_c.iter().all(|&c| mat3_is_finite(c))
            && self.particle_jp.iter().all(|v| v.is_finite())
            && self.particle_vc.iter().all(|v| v.is_finite())
            && self.cable_pos.iter().all(|&p| vec3_is_finite(p))
            && self.cable_vel.iter().all(|&v| vec3_is_finite(v))
            && self.cable_edge_quat.iter().all(|&q| quat_is_finite(q))
            && self.cable_edge_omega.iter().all(|&w| vec3_is_finite(w))
    }

    /// Compute total world-frame `(linear_momentum, angular_momentum_about_origin)` across
    /// all dynamic rigid bodies using `fg_math`'s `[linear; angular]` velocity convention.
    pub fn total_rigid_momentum(&self, model: &NewtonModel) -> (Vec3, Vec3) {
        let mut p_lin = Vec3::ZERO;
        let mut l_ang = Vec3::ZERO;
        let n = model
            .bodies
            .len()
            .min(self.body_pose.len())
            .min(self.body_vel.len());
        for i in 0..n {
            let body = &model.bodies[i];
            if body.is_static {
                continue;
            }
            let (v, omega) = vec6_lin_ang(self.body_vel[i]);
            let p_i = v * body.mass;
            let r = self.body_pose[i].rot.to_mat3();
            let i_world = r
                .mul_mat(Mat3::diag(body.i_body))
                .mul_mat(r.transpose());
            p_lin += p_i;
            l_ang += self.body_pose[i].pos.cross(p_i) + i_world.mul_vec(omega);
        }
        (p_lin, l_ang)
    }

    /// Compute total translational plus rotational kinetic energy across all dynamic rigid bodies.
    pub fn total_rigid_kinetic_energy(&self, model: &NewtonModel) -> f64 {
        let mut ke = 0.0;
        let n = model
            .bodies
            .len()
            .min(self.body_pose.len())
            .min(self.body_vel.len());
        for i in 0..n {
            let body = &model.bodies[i];
            if body.is_static {
                continue;
            }
            let (v, omega) = vec6_lin_ang(self.body_vel[i]);
            let omega_b = self.body_pose[i].rot.inv_rotate(omega);
            let ib = body.i_body;
            ke += 0.5 * body.mass * v.norm_sq()
                + 0.5
                    * (ib[0] * omega_b.0[0] * omega_b.0[0]
                        + ib[1] * omega_b.0[1] * omega_b.0[1]
                        + ib[2] * omega_b.0[2] * omega_b.0[2]);
        }
        ke
    }
}

/// Control inputs applied to joints and bodies over a single solver step.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct NewtonControl {
    pub joint_target_pos: Vec<f64>,
    pub joint_target_vel: Vec<f64>,
    pub joint_torque_ff: Vec<f64>,
    /// External world-frame wrenches `[f; tau]` (`[linear (0..3); angular (3..6)]`).
    pub body_wrench_ext: Vec<Vec6>,
}

impl NewtonControl {
    /// Allocate zeroed control buffers sized for `model`.
    pub fn zero_for(model: &NewtonModel) -> Self {
        let nj = model.joints.len();
        let nb = model.bodies.len();
        Self {
            joint_target_pos: vec![0.0; nj],
            joint_target_vel: vec![0.0; nj],
            joint_torque_ff: vec![0.0; nj],
            body_wrench_ext: vec![Vec6::ZERO; nb],
        }
    }
}

/// Unified per-step diagnostics returned by every [`PhysicsSolver`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct NewtonStepStats {
    pub solver_name: String,
    pub substeps: usize,
    pub iterations: usize,
    pub primal_residual: f64,
    pub dual_residual: f64,
    pub n_contacts: usize,
    pub kinetic_energy: f64,
    pub max_penetration: f64,
    pub converged: bool,
}

/// Pluggable multi-physics solver interface operating on immutable [`NewtonModel`]
/// definitions and double-buffered [`NewtonState`] snapshots.
pub trait PhysicsSolver: Send + Sync {
    /// Canonical solver identifier.
    fn name(&self) -> &'static str;

    /// Advance simulation state from `state_in` into `state_out` over step `dt` (s).
    fn step(
        &mut self,
        model: &NewtonModel,
        state_in: &NewtonState,
        state_out: &mut NewtonState,
        control: &NewtonControl,
        contacts: &ContactsBuffer,
        dt: f64,
    ) -> Result<NewtonStepStats, String>;
}

// ============================================================================
// Multi-Solver Coupling & Heterogeneous Parallel Runners
// ============================================================================

/// Sequential coupled multi-physics orchestrator sharing a single [`CollisionPipeline`]
/// and [`ContactsBuffer`] across an ordered list of [`PhysicsSolver`] backends.
pub struct CoupledMultiSolver {
    pub pipeline: CollisionPipeline,
    pub contacts: ContactsBuffer,
    pub solvers: Vec<Box<dyn PhysicsSolver>>,
}

impl CoupledMultiSolver {
    /// Create a new coupled orchestrator with a freshly allocated [`ContactsBuffer`].
    pub fn new(pipeline: CollisionPipeline, solvers: Vec<Box<dyn PhysicsSolver>>) -> Self {
        Self {
            pipeline,
            contacts: ContactsBuffer::new(),
            solvers,
        }
    }

    /// Execute broadphase/narrowphase collision detection once, then step every coupled
    /// solver sequentially while double-buffering between `state_0` and `state_1`.
    ///
    /// Before each sub-solver invocation, `state_1` is seeded from `state_0` so
    /// domain-specialized solvers preserve untouched physical domains. After every
    /// sub-solver returns, buffers are swapped so the final authoritative state
    /// always lands in `state_0` with `time = t_start + dt` and `step_count = step_start + 1`.
    pub fn step_coupled(
        &mut self,
        model: &NewtonModel,
        state_0: &mut NewtonState,
        state_1: &mut NewtonState,
        control: &NewtonControl,
        dt: f64,
    ) -> Result<Vec<NewtonStepStats>, String> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(format!("step_coupled requires finite dt > 0, got {dt}"));
        }
        if state_0.body_pose.len() != model.bodies.len() {
            return Err(format!(
                "state_0 body_pose len {} != model bodies len {}",
                state_0.body_pose.len(),
                model.bodies.len()
            ));
        }

        let t_start = state_0.time;
        let step_start = state_0.step_count;
        self.pipeline.collide_into(&state_0.body_pose, &mut self.contacts);

        let n_detected = self.contacts.contacts.len();
        let max_pen = self.contacts.max_penetration();

        let mut all_stats = Vec::with_capacity(self.solvers.len());
        for solver in &mut self.solvers {
            state_1.copy_from(state_0);
            let mut stats = solver.step(model, state_0, state_1, control, &self.contacts, dt)?;
            if stats.solver_name.is_empty() {
                stats.solver_name = solver.name().to_string();
            }
            if stats.n_contacts == 0 && n_detected > 0 {
                stats.n_contacts = n_detected;
            }
            if stats.max_penetration == 0.0 && max_pen != 0.0 {
                stats.max_penetration = max_pen;
            }
            state_0.swap(state_1);
            all_stats.push(stats);
        }

        // Advance simulation clock exactly once per coupled step regardless of sub-solver count.
        state_0.time = t_start + dt;
        state_0.step_count = step_start + 1;
        Ok(all_stats)
    }
}

/// Parallel runner executing heterogeneous single-world [`NewtonModel`] instances
/// paired with independent [`PhysicsSolver`] backends across Rayon worker threads.
pub struct HeterogeneousWorldRunner {
    pub models: Vec<NewtonModel>,
    pub pipelines: Vec<CollisionPipeline>,
    pub contacts: Vec<ContactsBuffer>,
    pub solvers: Vec<Box<dyn PhysicsSolver>>,
}

impl HeterogeneousWorldRunner {
    /// Construct a runner from matched vectors of independent models and solvers.
    pub fn new(
        models: Vec<NewtonModel>,
        solvers: Vec<Box<dyn PhysicsSolver>>,
        cell_size: f64,
    ) -> Result<Self, String> {
        if models.len() != solvers.len() {
            return Err(format!(
                "models len {} != solvers len {}",
                models.len(),
                solvers.len()
            ));
        }
        let n = models.len();
        let pipelines = models
            .iter()
            .map(|m| m.build_collision_pipeline(cell_size))
            .collect();
        let contacts = (0..n).map(|_| ContactsBuffer::new()).collect();
        Ok(Self {
            models,
            pipelines,
            contacts,
            solvers,
        })
    }

    /// Split a multi-world [`NewtonModel`] into independent per-world submodels and pair
    /// each world `w` with `solvers[w]`.
    pub fn from_multi_world_model(
        model: &NewtonModel,
        solvers: Vec<Box<dyn PhysicsSolver>>,
        cell_size: f64,
    ) -> Result<Self, String> {
        if model.n_worlds() != solvers.len() {
            return Err(format!(
                "model n_worlds {} != solvers len {}",
                model.n_worlds(),
                solvers.len()
            ));
        }
        let mut submodels = Vec::with_capacity(model.n_worlds());
        for w in 0..model.n_worlds() {
            submodels.push(model.extract_world_submodel(w)?);
        }
        Self::new(submodels, solvers, cell_size)
    }

    /// Number of heterogeneous worlds managed by this runner.
    #[inline]
    pub fn n_worlds(&self) -> usize {
        self.models.len()
    }

    /// Step all worlds concurrently via Rayon, updating each world's contact buffer,
    /// solver state, simulation clock, and diagnostics.
    pub fn step_all(
        &mut self,
        states_in: &[NewtonState],
        states_out: &mut [NewtonState],
        controls: &[NewtonControl],
        dt: f64,
    ) -> Result<Vec<NewtonStepStats>, String> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(format!("step_all requires finite dt > 0, got {dt}"));
        }
        let n = self.models.len();
        if self.pipelines.len() != n
            || self.contacts.len() != n
            || self.solvers.len() != n
            || states_in.len() != n
            || states_out.len() != n
            || controls.len() != n
        {
            return Err(format!(
                "world slice length mismatch for n_worlds={n}"
            ));
        }

        self.models
            .par_iter()
            .zip(self.pipelines.par_iter_mut())
            .zip(self.contacts.par_iter_mut())
            .zip(self.solvers.par_iter_mut())
            .zip(states_in.par_iter())
            .zip(states_out.par_iter_mut())
            .zip(controls.par_iter())
            .map(
                |((((((model, pipeline), contacts), solver), s_in), s_out), ctrl)| {
                    pipeline.collide_into(&s_in.body_pose, contacts);
                    let mut stats = solver.step(model, s_in, s_out, ctrl, contacts, dt)?;
                    if stats.solver_name.is_empty() {
                        stats.solver_name = solver.name().to_string();
                    }
                    s_out.time = s_in.time + dt;
                    s_out.step_count = s_in.step_count + 1;
                    Ok(stats)
                },
            )
            .collect()
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use fg_contact::filter::CollisionGroupMask;
    use fg_contact::narrowphase::NpShape;

    fn default_material() -> PipelineMaterial {
        PipelineMaterial {
            mu_fwd: 0.5,
            mu_bwd: None,
            mu_lat: 0.7,
            mu_torsion: 0.05,
            restitution: 0.1,
            solref: [0.02, 1.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
        }
    }

    fn sphere_collider(world_id: usize, body_id: usize, material_id: usize, radius: f64) -> PipelineCollider {
        PipelineCollider {
            body_id,
            world_id,
            shape: NpShape::sphere(radius),
            local_pose: Se3::IDENTITY,
            filter: CollisionGroupMask::default(),
            material_id,
            is_static: false,
            margin: 0.005,
            friction_axis_local: None,
        }
    }

    fn build_two_world_interleaved_model() -> NewtonModel {
        let mut b = NewtonModelBuilder::new();
        let w0 = b.add_world(Vec3::new(0.0, 0.0, -9.81));
        let w1 = b.add_world(Vec3::new(0.0, 0.0, -3.72));
        let mat0 = b.add_material(default_material());

        // Intentionally interleave world 1 and world 0 body insertions.
        let w1_b0 = b.add_body(NewtonBodySpec {
            world_id: w1,
            name: "w1_anchor".to_string(),
            mass: 2.0,
            i_body: [0.02, 0.03, 0.04],
            initial_pose: Se3::new(Vec3::new(0.0, 0.0, 1.0), Quat::IDENTITY),
            ..NewtonBodySpec::default()
        });
        let w0_b0 = b.add_body(NewtonBodySpec {
            world_id: w0,
            name: "loop_0".to_string(),
            mass: 1.0,
            i_body: [0.01, 0.01, 0.01],
            initial_pose: Se3::new(Vec3::new(0.0, 0.0, 0.5), Quat::IDENTITY),
            ..NewtonBodySpec::default()
        });
        let w0_b1 = b.add_body(NewtonBodySpec {
            world_id: w0,
            name: "loop_1".to_string(),
            mass: 1.0,
            i_body: [0.01, 0.01, 0.01],
            initial_pose: Se3::new(Vec3::new(0.5, 0.0, 0.5), Quat::IDENTITY),
            ..NewtonBodySpec::default()
        });
        let w0_b2 = b.add_body(NewtonBodySpec {
            world_id: w0,
            name: "loop_2".to_string(),
            mass: 1.0,
            i_body: [0.01, 0.01, 0.01],
            initial_pose: Se3::new(Vec3::new(0.5, 0.5, 0.5), Quat::IDENTITY),
            ..NewtonBodySpec::default()
        });
        let w0_b3 = b.add_body(NewtonBodySpec {
            world_id: w0,
            name: "loop_3".to_string(),
            mass: 1.0,
            i_body: [0.01, 0.01, 0.01],
            initial_pose: Se3::new(Vec3::new(0.0, 0.5, 0.5), Quat::IDENTITY),
            ..NewtonBodySpec::default()
        });

        // Closed 4-body loop in world 0.
        for (idx, (a, bb)) in [
            (w0_b0, w0_b1),
            (w0_b1, w0_b2),
            (w0_b2, w0_b3),
            (w0_b3, w0_b0),
        ]
        .into_iter()
        .enumerate()
        {
            b.add_joint(NewtonJointSpec {
                world_id: w0,
                name: format!("loop_j{idx}"),
                kind: NewtonJointKind::Revolute,
                body_a: a,
                body_b: Some(bb),
                local_axis_a: Vec3::EZ,
                local_axis_b: Vec3::EZ,
                ..NewtonJointSpec::default()
            });
        }

        // Colliders and filter rules across both worlds using pre-remap indices.
        b.add_collider(sphere_collider(w1, w1_b0, mat0, 0.05));
        b.add_collider(sphere_collider(w0, w0_b0, mat0, 0.05));
        b.add_collider(sphere_collider(w0, w0_b2, mat0, 0.05));
        b.add_exclude_pair(w0_b0 as u32, w0_b1 as u32);
        b.add_pair_override(
            w0_b3 as u32,
            w0_b0 as u32,
            PairOverride {
                condim: Some(3),
                friction: Some([0.4, 0.0, 0.0]),
                ..PairOverride::default()
            },
        );

        // World 1 cable (pinned vertex 0, vertex 2 attached to w1_b0) + MPM cloud.
        b.add_cable(NewtonCableSpec {
            world_id: w1,
            name: "tether".to_string(),
            vertices: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.25, 0.0, 0.0),
                Vec3::new(0.75, 0.0, 0.0),
            ],
            radius: 0.01,
            density: 1000.0,
            pinned_vertices: vec![0],
            body_attachments: vec![(2, w1_b0, Vec3::new(0.0, 0.0, -0.1))],
            ..NewtonCableSpec::default()
        });
        b.add_mpm_cloud(NewtonMpmCloudSpec {
            world_id: w1,
            name: "sand_patch".to_string(),
            positions: vec![
                Vec3::new(0.0, 0.0, 0.02),
                Vec3::new(0.02, 0.0, 0.02),
                Vec3::new(0.0, 0.02, 0.02),
            ],
            volumes: vec![1e-6, 2e-6, 3e-6],
            density: 1800.0,
            material: MpmMaterialCfg::drucker_prager(2.5e5, 0.30, 34.0, 0.0),
        });

        b.finalize().expect("valid two-world model")
    }

    struct MockDomainSolver {
        solver_name: &'static str,
        move_rigid: bool,
        move_cable: bool,
        move_mpm: bool,
        speed: f64,
        corrupt_clock: bool,
    }

    impl PhysicsSolver for MockDomainSolver {
        fn name(&self) -> &'static str {
            self.solver_name
        }

        fn step(
            &mut self,
            model: &NewtonModel,
            state_in: &NewtonState,
            state_out: &mut NewtonState,
            _control: &NewtonControl,
            contacts: &ContactsBuffer,
            dt: f64,
        ) -> Result<NewtonStepStats, String> {
            state_out.copy_from(state_in);
            if self.move_rigid {
                for (pose, body) in state_out.body_pose.iter_mut().zip(&model.bodies) {
                    if !body.is_static {
                        pose.pos.0[0] += self.speed * dt;
                    }
                }
            }
            if self.move_cable {
                for (p, &pinned) in state_out
                    .cable_pos
                    .iter_mut()
                    .zip(&model.cable_vertex_pinned)
                {
                    if !pinned {
                        p.0[1] += self.speed * dt;
                    }
                }
            }
            if self.move_mpm {
                for p in &mut state_out.particle_pos {
                    p.0[2] += self.speed * dt;
                }
            }
            if self.corrupt_clock {
                // Intentionally perturb clock to confirm CoupledMultiSolver & runner own timekeeping.
                state_out.time += 99.0;
                state_out.step_count += 7;
            }
            Ok(NewtonStepStats {
                solver_name: self.solver_name.to_string(),
                substeps: 1,
                iterations: 2,
                n_contacts: contacts.for_world(0).len(),
                kinetic_energy: state_out.total_rigid_kinetic_energy(model),
                max_penetration: contacts.max_penetration(),
                converged: true,
                ..NewtonStepStats::default()
            })
        }
    }

    #[test]
    fn test_vec6_layout_parity() {
        let lin = Vec3::new(1.0, 2.0, 3.0);
        let ang = Vec3::new(4.0, 5.0, 6.0);
        let v = make_vec6(lin, ang);
        assert_eq!(v.0, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(v.lin(), lin);
        assert_eq!(v.ang(), ang);
        assert_eq!(vec6_lin_ang(v), (lin, ang));
    }

    #[test]
    fn test_builder_validation_errors_and_budget() {
        // Zero worlds rejected.
        assert!(NewtonModelBuilder::new().finalize().is_err());

        // Dynamic body with zero mass rejected.
        let mut b = NewtonModelBuilder::new();
        let w = b.add_world(Vec3::ZERO);
        b.add_body(NewtonBodySpec {
            world_id: w,
            mass: 0.0,
            ..NewtonBodySpec::default()
        });
        assert!(b.finalize().is_err());

        // Dynamic body with non-positive inertia rejected.
        let mut b = NewtonModelBuilder::new();
        let w = b.add_world(Vec3::ZERO);
        b.add_body(NewtonBodySpec {
            world_id: w,
            i_body: [1.0, -0.5, 1.0],
            ..NewtonBodySpec::default()
        });
        assert!(b.finalize().is_err());

        // Static body with zero mass/inertia accepted.
        let mut b = NewtonModelBuilder::new();
        let w = b.add_world(Vec3::ZERO);
        b.add_body(NewtonBodySpec {
            world_id: w,
            mass: 0.0,
            i_body: [0.0; 3],
            is_static: true,
            ..NewtonBodySpec::default()
        });
        assert!(b.finalize().is_ok());

        // Cross-world joint and self-joint rejected.
        let mut b = NewtonModelBuilder::new();
        let w0 = b.add_world(Vec3::ZERO);
        let w1 = b.add_world(Vec3::ZERO);
        let a = b.add_body(NewtonBodySpec {
            world_id: w0,
            ..NewtonBodySpec::default()
        });
        let bb = b.add_body(NewtonBodySpec {
            world_id: w1,
            ..NewtonBodySpec::default()
        });
        b.add_joint(NewtonJointSpec {
            world_id: w0,
            body_a: a,
            body_b: Some(bb),
            ..NewtonJointSpec::default()
        });
        assert!(b.finalize().is_err());

        let mut b = NewtonModelBuilder::new();
        let w0 = b.add_world(Vec3::ZERO);
        let a = b.add_body(NewtonBodySpec {
            world_id: w0,
            ..NewtonBodySpec::default()
        });
        b.add_joint(NewtonJointSpec {
            world_id: w0,
            body_a: a,
            body_b: Some(a),
            ..NewtonJointSpec::default()
        });
        assert!(b.finalize().is_err());

        // Invalid material index rejected.
        let mut b = NewtonModelBuilder::new();
        let w0 = b.add_world(Vec3::ZERO);
        let a = b.add_body(NewtonBodySpec {
            world_id: w0,
            ..NewtonBodySpec::default()
        });
        b.add_collider(sphere_collider(w0, a, 0, 0.1));
        assert!(b.finalize().is_err());

        // Invalid cable (< 2 verts) and invalid radius rejected.
        let mut b = NewtonModelBuilder::new();
        let w0 = b.add_world(Vec3::ZERO);
        b.add_cable(NewtonCableSpec {
            world_id: w0,
            vertices: vec![Vec3::ZERO],
            ..NewtonCableSpec::default()
        });
        assert!(b.finalize().is_err());

        let mut b = NewtonModelBuilder::new();
        let w0 = b.add_world(Vec3::ZERO);
        b.add_cable(NewtonCableSpec {
            world_id: w0,
            vertices: vec![Vec3::ZERO, Vec3::EX],
            radius: 0.0,
            ..NewtonCableSpec::default()
        });
        assert!(b.finalize().is_err());

        // Invalid MPM volumes length rejected.
        let mut b = NewtonModelBuilder::new();
        let w0 = b.add_world(Vec3::ZERO);
        b.add_mpm_cloud(NewtonMpmCloudSpec {
            world_id: w0,
            positions: vec![Vec3::ZERO, Vec3::EX],
            volumes: vec![1e-6],
            ..NewtonMpmCloudSpec::default()
        });
        assert!(b.finalize().is_err());

        // Invalid exclude pair / pair override rejected.
        let mut b = NewtonModelBuilder::new();
        let w0 = b.add_world(Vec3::ZERO);
        b.add_body(NewtonBodySpec {
            world_id: w0,
            ..NewtonBodySpec::default()
        });
        b.add_exclude_pair(0, 5);
        assert!(b.finalize().is_err());

        // Exceeding MAX_NEWTON_BODIES budget rejected.
        let mut b = NewtonModelBuilder::new();
        let w0 = b.add_world(Vec3::ZERO);
        for _ in 0..=MAX_NEWTON_BODIES {
            b.add_body(NewtonBodySpec {
                world_id: w0,
                ..NewtonBodySpec::default()
            });
        }
        assert!(b.finalize().is_err());
    }

    #[test]
    fn test_out_of_order_multi_world_remapping_and_submodel() {
        let model = build_two_world_interleaved_model();
        assert_eq!(model.n_worlds(), 2);
        assert_eq!(model.world_body_ranges, vec![(0, 4), (4, 5)]);
        assert_eq!(model.world_joint_ranges, vec![(0, 4), (4, 4)]);
        assert_eq!(model.world_collider_ranges, vec![(0, 2), (2, 3)]);
        assert_eq!(model.world_cable_ranges, vec![(0, 0), (0, 1)]);
        assert_eq!(model.world_mpm_ranges, vec![(0, 0), (0, 1)]);

        // Confirm remapped body indices across joints, colliders, cable attachments, and filters.
        assert_eq!(model.bodies[0].name, "loop_0");
        assert_eq!(model.bodies[3].name, "loop_3");
        assert_eq!(model.bodies[4].name, "w1_anchor");
        assert_eq!(model.joints[3].body_a, 3);
        assert_eq!(model.joints[3].body_b, Some(0));
        assert_eq!(model.colliders[2].body_id, 4);
        assert_eq!(model.cables[0].body_attachments[0].1, 4);
        assert_eq!(model.exclude_pairs, vec![(0, 1)]);
        assert_eq!(model.pair_overrides[0].0, (0, 3));

        // Confirm exact cable lumped mass conservation and MPM particle mass.
        let expected_cable_mass = 1000.0 * PI * 0.01 * 0.01 * 0.75;
        let actual_cable_mass: f64 = model.cable_vertex_mass.iter().sum();
        assert!((actual_cable_mass - expected_cable_mass).abs() < 1e-12);
        assert_eq!(model.cable_vertex_pinned, vec![true, false, false]);
        assert_eq!(model.total_mpm_particles, 3);
        assert!((model.particle_mass[2] - 1800.0 * 3e-6).abs() < 1e-15);

        // Extract standalone single-world submodels and verify local 0-based remapping.
        let sub0 = model.extract_world_submodel(0).expect("submodel 0");
        assert_eq!(sub0.n_worlds(), 1);
        assert_eq!(sub0.bodies.len(), 4);
        assert_eq!(sub0.joints.len(), 4);
        assert_eq!(sub0.colliders.len(), 2);
        assert_eq!(sub0.total_cable_vertices, 0);
        assert_eq!(sub0.total_mpm_particles, 0);
        assert_eq!(sub0.exclude_pairs, vec![(0, 1)]);

        let sub1 = model.extract_world_submodel(1).expect("submodel 1");
        assert_eq!(sub1.n_worlds(), 1);
        assert_eq!(sub1.bodies.len(), 1);
        assert_eq!(sub1.colliders[0].body_id, 0);
        assert_eq!(sub1.cables[0].body_attachments[0].1, 0);
        assert_eq!(sub1.total_mpm_particles, 3);
        assert!(model.extract_world_submodel(2).is_err());

        // Verify JSON serialization round-trip.
        let json = serde_json::to_string(&model).expect("serialize model");
        let rt: NewtonModel = serde_json::from_str(&json).expect("deserialize model");
        rt.validate().expect("round-tripped model valid");
        assert_eq!(rt.world_body_ranges, model.world_body_ranges);
    }

    #[test]
    fn test_state_double_buffer_swap_momentum_and_ke() {
        let mut b = NewtonModelBuilder::new();
        let w = b.add_world(Vec3::ZERO);
        let q = Quat::from_axis_angle(Vec3::EZ, 0.5 * PI);
        b.add_body(NewtonBodySpec {
            world_id: w,
            mass: 2.0,
            i_body: [1.0, 4.0, 3.0],
            initial_pose: Se3::new(Vec3::new(1.0, 0.0, 0.0), q),
            initial_vel: make_vec6(Vec3::new(0.0, 3.0, 0.0), Vec3::new(2.0, 0.0, 0.0)),
            ..NewtonBodySpec::default()
        });
        b.add_body(NewtonBodySpec {
            world_id: w,
            mass: 100.0,
            i_body: [10.0, 10.0, 10.0],
            is_static: true,
            initial_vel: make_vec6(Vec3::new(5.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)),
            ..NewtonBodySpec::default()
        });
        let model = b.finalize().expect("valid model");
        let mut s0 = NewtonState::allocate_for(&model);
        let mut s1 = NewtonState::allocate_for(&model);
        assert!(s0.is_finite());

        // Linear momentum: m * v = (0, 6, 0).
        // Angular momentum: r x (m*v) = (1,0,0)x(0,6,0) = (0,0,6).
        // Rotation by +90 deg about Z maps body Y -> world X, so I_xx_world = I_yy_body = 4.0.
        // Spin inertia term: 4.0 * omega_x = 8.0 -> L = (8, 0, 6).
        let (p_lin, l_ang) = s0.total_rigid_momentum(&model);
        assert!((p_lin - Vec3::new(0.0, 6.0, 0.0)).norm() < 1e-12);
        assert!((l_ang - Vec3::new(8.0, 0.0, 6.0)).norm() < 1e-12);

        // KE = 0.5 * 2 * 9 + 0.5 * 4 * 4 = 9 + 8 = 17 (static body excluded).
        let ke = s0.total_rigid_kinetic_energy(&model);
        assert!((ke - 17.0).abs() < 1e-12);

        // Double-buffer copy/swap and NaN detection.
        s1.body_pose[0].pos = Vec3::new(9.0, 8.0, 7.0);
        s1.time = 1.25;
        s0.swap(&mut s1);
        assert_eq!(s0.body_pose[0].pos, Vec3::new(9.0, 8.0, 7.0));
        assert!((s0.time - 1.25).abs() < 1e-15);
        assert_eq!(s1.body_pose[0].pos, Vec3::new(1.0, 0.0, 0.0));

        s1.copy_from(&s0);
        assert_eq!(s1.body_pose[0].pos, Vec3::new(9.0, 8.0, 7.0));
        s1.particle_pos.push(Vec3::new(f64::NAN, 0.0, 0.0));
        assert!(!s1.is_finite());
    }

    #[test]
    fn test_coupled_multi_solver_time_and_swap_parity() {
        let mut b = NewtonModelBuilder::new();
        let w = b.add_world(Vec3::new(0.0, 0.0, -9.81));
        let mat = b.add_material(default_material());
        let b0 = b.add_body(NewtonBodySpec {
            world_id: w,
            initial_pose: Se3::new(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY),
            ..NewtonBodySpec::default()
        });
        let b1 = b.add_body(NewtonBodySpec {
            world_id: w,
            initial_pose: Se3::new(Vec3::new(0.05, 0.0, 0.0), Quat::IDENTITY),
            ..NewtonBodySpec::default()
        });
        // Overlapping spheres so contact pipeline emits active contacts.
        b.add_collider(sphere_collider(w, b0, mat, 0.06));
        b.add_collider(sphere_collider(w, b1, mat, 0.06));
        b.add_cable(NewtonCableSpec {
            world_id: w,
            vertices: vec![Vec3::ZERO, Vec3::new(0.2, 0.0, 0.0)],
            pinned_vertices: vec![0],
            ..NewtonCableSpec::default()
        });
        b.add_mpm_cloud(NewtonMpmCloudSpec {
            world_id: w,
            positions: vec![Vec3::new(0.0, 0.0, 0.1)],
            volumes: vec![1e-6],
            ..NewtonMpmCloudSpec::default()
        });
        let model = b.finalize().expect("valid coupled model");
        let ctrl = NewtonControl::zero_for(&model);
        let dt = 0.01;

        // Test odd (3) and even (2) solver counts to guarantee swap parity lands in state_0.
        for n_solvers in [1usize, 2, 3] {
            let mut s0 = NewtonState::allocate_for(&model);
            let mut s1 = NewtonState::allocate_for(&model);
            let mut solvers: Vec<Box<dyn PhysicsSolver>> = vec![Box::new(MockDomainSolver {
                solver_name: "rigid",
                move_rigid: true,
                move_cable: false,
                move_mpm: false,
                speed: 2.0,
                corrupt_clock: true,
            })];
            if n_solvers >= 2 {
                solvers.push(Box::new(MockDomainSolver {
                    solver_name: "cable",
                    move_rigid: false,
                    move_cable: true,
                    move_mpm: false,
                    speed: 3.0,
                    corrupt_clock: true,
                }));
            }
            if n_solvers >= 3 {
                solvers.push(Box::new(MockDomainSolver {
                    solver_name: "mpm",
                    move_rigid: false,
                    move_cable: false,
                    move_mpm: true,
                    speed: 4.0,
                    corrupt_clock: true,
                }));
            }

            let mut coupled = CoupledMultiSolver::new(model.build_collision_pipeline(0.2), solvers);
            let stats = coupled
                .step_coupled(&model, &mut s0, &mut s1, &ctrl, dt)
                .expect("coupled step succeeds");
            assert_eq!(stats.len(), n_solvers);
            assert!(stats[0].n_contacts >= 1);
            assert!((s0.time - dt).abs() < 1e-15);
            assert_eq!(s0.step_count, 1);
            assert!((s0.body_pose[0].pos.x() - 0.02).abs() < 1e-12);
            if n_solvers >= 2 {
                assert_eq!(s0.cable_pos[0].y(), 0.0);
                assert!((s0.cable_pos[1].y() - 0.03).abs() < 1e-12);
            }
            if n_solvers >= 3 {
                assert!((s0.particle_pos[0].z() - 0.14).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_heterogeneous_world_runner_parallel() {
        let model = build_two_world_interleaved_model();
        let solvers: Vec<Box<dyn PhysicsSolver>> = vec![
            Box::new(MockDomainSolver {
                solver_name: "rigid_loop_solver",
                move_rigid: true,
                move_cable: false,
                move_mpm: false,
                speed: 1.5,
                corrupt_clock: true,
            }),
            Box::new(MockDomainSolver {
                solver_name: "multiphysics_solver",
                move_rigid: false,
                move_cable: true,
                move_mpm: true,
                speed: 2.5,
                corrupt_clock: true,
            }),
        ];
        let mut runner = HeterogeneousWorldRunner::from_multi_world_model(&model, solvers, 0.2)
            .expect("build runner");
        assert_eq!(runner.n_worlds(), 2);

        let states_in: Vec<NewtonState> = runner
            .models
            .iter()
            .map(NewtonState::allocate_for)
            .collect();
        let mut states_out = states_in.clone();
        let controls: Vec<NewtonControl> = runner
            .models
            .iter()
            .map(NewtonControl::zero_for)
            .collect();

        let stats = runner
            .step_all(&states_in, &mut states_out, &controls, 0.02)
            .expect("parallel step succeeds");
        assert_eq!(stats.len(), 2);
        assert_eq!(stats[0].solver_name, "rigid_loop_solver");
        assert_eq!(stats[1].solver_name, "multiphysics_solver");
        assert!((states_out[0].time - 0.02).abs() < 1e-15);
        assert!((states_out[1].time - 0.02).abs() < 1e-15);
        assert_eq!(states_out[0].step_count, 1);
        assert_eq!(states_out[1].step_count, 1);
        assert!((states_out[0].body_pose[0].pos.x() - 0.03).abs() < 1e-12);
        assert!((states_out[1].cable_pos[1].y() - 0.05).abs() < 1e-12);
        assert!((states_out[1].particle_pos[0].z() - 0.07).abs() < 1e-12);
        assert_eq!(states_out[1].cable_pos[0].y(), 0.0);
    }

    #[test]
    fn test_sdf_terrain_validation_remap_and_rest_curvature() {
        use fg_contact::pipeline::PipelineSdfSpec;

        let mut b = NewtonModelBuilder::new();
        let w0 = b.add_world(Vec3::new(0.0, 0.0, -9.81));
        let w1 = b.add_world(Vec3::new(0.0, 0.0, -9.81));
        let mat0 = b.add_material(default_material());

        // Interleave world 1 and world 0 bodies to exercise body_id remapping on SDF terrains.
        let w1_ground = b.add_body(NewtonBodySpec {
            world_id: w1,
            name: "w1_ground".to_string(),
            mass: 0.0,
            i_body: [0.0; 3],
            is_static: true,
            ..NewtonBodySpec::default()
        });
        let w0_ball = b.add_body(NewtonBodySpec {
            world_id: w0,
            name: "w0_ball".to_string(),
            ..NewtonBodySpec::default()
        });
        let w1_ball = b.add_body(NewtonBodySpec {
            world_id: w1,
            name: "w1_ball".to_string(),
            initial_pose: Se3::new(Vec3::new(0.0, 0.0, 0.03), Quat::IDENTITY),
            ..NewtonBodySpec::default()
        });
        b.add_collider(sphere_collider(w0, w0_ball, mat0, 0.05));
        b.add_collider(sphere_collider(w1, w1_ball, mat0, 0.05));
        b.add_sdf_terrain(PipelineSdfCollider {
            world_id: w1,
            body_id: w1_ground,
            material_id: mat0,
            margin: 0.0,
            spec: PipelineSdfSpec::Heightfield {
                nx: 3,
                ny: 3,
                x_range: [-1.0, 1.0],
                y_range: [-1.0, 1.0],
                z_offset: 0.0,
                heights: vec![0.0; 9],
                bicubic: false,
            },
        });
        b.add_cable(NewtonCableSpec {
            world_id: w1,
            name: "curved_rod".to_string(),
            vertices: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.1, 0.05, 0.0),
                Vec3::new(0.2, 0.0, 0.0),
            ],
            rest_curvature: true,
            ..NewtonCableSpec::default()
        });

        let model = b.finalize().expect("valid model with SDF terrain");
        assert_eq!(model.sdf_terrains.len(), 1);
        assert_eq!(model.sdf_terrains[0].body_id, 1); // remapped after w0_ball at 0
        assert_eq!(model.cable_rest_curvature, vec![true]);
        assert!(model.cables[0].rest_curvature);

        let state = NewtonState::allocate_for(&model);
        let mut pipe = model.build_collision_pipeline(0.25);
        let mut buf = ContactsBuffer::new();
        pipe.collide_into(&state.body_pose, &mut buf);
        let w1_cs = buf.for_world(1);
        assert_eq!(w1_cs.len(), 1);
        assert!(w1_cs[0].penetration > 0.015);
        assert!(w1_cs[0].normal_a_to_b.z() > 0.99);

        let sub1 = model.extract_world_submodel(1).expect("submodel 1");
        assert_eq!(sub1.sdf_terrains.len(), 1);
        assert_eq!(sub1.sdf_terrains[0].world_id, 0);
        assert_eq!(sub1.sdf_terrains[0].body_id, 0);
        assert_eq!(sub1.cable_rest_curvature, vec![true]);

        // Legacy JSON missing new fields deserializes cleanly and validates.
        let mut v = serde_json::to_value(&model).expect("model to json value");
        let obj = v.as_object_mut().expect("json object");
        obj.remove("sdf_terrains");
        obj.remove("cable_rest_curvature");
        let legacy: NewtonModel = serde_json::from_value(v).expect("deserialize legacy model");
        legacy.validate().expect("legacy model valid");
        assert!(legacy.sdf_terrains.is_empty());
        assert!(legacy.cable_rest_curvature.is_empty());

        // Validation rejects mismatched world_id, invalid material_id, and negative margin.
        let mut bad = NewtonModelBuilder::new();
        let bw0 = bad.add_world(Vec3::ZERO);
        let bw1 = bad.add_world(Vec3::ZERO);
        let bmat = bad.add_material(default_material());
        let bg = bad.add_body(NewtonBodySpec {
            world_id: bw0,
            is_static: true,
            mass: 0.0,
            i_body: [0.0; 3],
            ..NewtonBodySpec::default()
        });
        bad.add_sdf_terrain(PipelineSdfCollider {
            world_id: bw1,
            body_id: bg,
            material_id: bmat,
            margin: 0.0,
            spec: PipelineSdfSpec::Heightfield {
                nx: 2,
                ny: 2,
                x_range: [0.0, 1.0],
                y_range: [0.0, 1.0],
                z_offset: 0.0,
                heights: vec![0.0; 4],
                bicubic: false,
            },
        });
        assert!(bad.finalize().is_err());
    }
}
