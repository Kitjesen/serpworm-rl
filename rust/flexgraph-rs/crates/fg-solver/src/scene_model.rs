//! Canonical L0 Flat Scene Data Contract (`scene_model`).
//!
//! Analogous to MuJoCo `mjModel` / `mjData` and Newton `Model` / `State`, providing a single
//! serializable, strictly validated FP64 contract shared across Featherstone, Continuum,
//! Terramech, Muscle, and Sensor subsystems:
//! - [`SceneMaterialRs`]: anisotropic friction, restitution, MuJoCo `solref`/`solimp`, and
//!   optional [`TerramechMaterialCfg`].
//! - [`SceneColliderFilterRs`]: MuJoCo-compatible `contype` / `conaffinity` bitmask filter,
//!   geom group, and material table index.
//! - [`SceneModelRs`]: flat immutable scene description with strict [`SceneModelRs::validate`]
//!   and direct bridge [`SceneModelRs::to_featherstone_config`].
//! - [`SimStateRs`]: flat mutable simulation state with [`SimStateRs::allocate_for_model`],
//!   [`SimStateRs::validate_for_model`], [`SimStateRs::is_finite`], JSON, and lossless
//!   little-endian binary checkpoint round-trips.
//! - [`SolverStepSummaryRs`]: unified cross-solver per-step diagnostics summary.

#![allow(clippy::needless_range_loop)]

use crate::featherstone::{
    ArticulationTreeRs, ContactSolverKind, FeatherstoneConfig, FeatherstoneStepDiag,
};
use crate::muscle::MuscleActuatorCfg;
use crate::sensors::SensorSpecRs;
use crate::terramech::TerramechMaterialCfg;
use serde::{Deserialize, Serialize};

const SIM_STATE_BYTES_MAGIC: [u8; 4] = *b"FGST";
const SIM_STATE_BYTES_VERSION: u32 = 1;

// ============================================================================
// Validation Helpers
// ============================================================================

#[inline]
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

#[inline]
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

fn validate_articulation(tree: &ArticulationTreeRs, idx: usize) -> Result<(), String> {
    let ctx = format!("articulation[{idx}] ('{}')", tree.name);
    let nb = tree.n_bodies;
    let nq = tree.n_q;
    let nv = tree.n_v;
    let na = tree.n_act;

    if nb == 0 {
        return Err(format!("{ctx}: n_bodies must be > 0"));
    }
    if tree.body_names.len() != nb
        || tree.parent.len() != nb
        || tree.joint_type.len() != nb
        || tree.q_offset.len() != nb
        || tree.v_offset.len() != nb
        || tree.n_q_body.len() != nb
        || tree.n_v_body.len() != nb
        || tree.mass.len() != nb
        || tree.com.len() != nb
        || tree.i_body.len() != nb
        || tree.tree_to_graph_body.len() != nb
        || tree.graph_to_tree_body.len() != nb
    {
        return Err(format!("{ctx}: per-body array length mismatch for n_bodies={nb}"));
    }
    if tree.q_default.len() != nq {
        return Err(format!(
            "{ctx}: q_default len {} != n_q {nq}",
            tree.q_default.len()
        ));
    }
    if tree.act_default.len() != na || tree.act_names.len() != na {
        return Err(format!(
            "{ctx}: actuator arrays mismatch for n_act={na} (default={}, names={})",
            tree.act_default.len(),
            tree.act_names.len()
        ));
    }
    if tree.body_of_act.len() != na
        || tree.q_idx_of_act.len() != na
        || tree.v_idx_of_act.len() != na
    {
        return Err(format!("{ctx}: actuator index maps mismatch for n_act={na}"));
    }
    if tree.gravity.iter().any(|v| !v.is_finite()) {
        return Err(format!("{ctx}: gravity contains non-finite value"));
    }
    if tree.q_default.iter().any(|v| !v.is_finite()) {
        return Err(format!("{ctx}: q_default contains non-finite value"));
    }
    if tree.act_default.iter().any(|v| !v.is_finite()) {
        return Err(format!("{ctx}: act_default contains non-finite value"));
    }
    if !tree.armature.is_empty()
        && (tree.armature.len() != nv
            || tree.armature.iter().any(|v| !v.is_finite() || *v < 0.0))
    {
        return Err(format!(
            "{ctx}: armature must be empty or len={nv} with finite values >= 0"
        ));
    }
    if !tree.frictionloss.is_empty()
        && (tree.frictionloss.len() != nv
            || tree.frictionloss.iter().any(|v| !v.is_finite() || *v < 0.0))
    {
        return Err(format!(
            "{ctx}: frictionloss must be empty or len={nv} with finite values >= 0"
        ));
    }

    for b in 0..nb {
        if !tree.mass[b].is_finite() || tree.mass[b] <= 0.0 {
            return Err(format!("{ctx}: body[{b}] mass must be finite and > 0"));
        }
        if tree.com[b].iter().any(|v| !v.is_finite()) {
            return Err(format!("{ctx}: body[{b}] com contains non-finite value"));
        }
        if tree.i_body[b].iter().any(|v| !v.is_finite()) {
            return Err(format!("{ctx}: body[{b}] i_body contains non-finite value"));
        }
        if tree.joint_type[b] > 4 {
            return Err(format!(
                "{ctx}: body[{b}] unknown joint_type {}",
                tree.joint_type[b]
            ));
        }
        let par = tree.parent[b];
        if par < -1 || par >= nb as i32 || par == b as i32 {
            return Err(format!("{ctx}: body[{b}] invalid parent {par}"));
        }
        if tree.q_offset[b] + tree.n_q_body[b] > nq {
            return Err(format!("{ctx}: body[{b}] q slice exceeds n_q={nq}"));
        }
        if tree.v_offset[b] + tree.n_v_body[b] > nv {
            return Err(format!("{ctx}: body[{b}] v slice exceeds n_v={nv}"));
        }
        if tree.tree_to_graph_body[b] >= nb || tree.graph_to_tree_body[b] >= nb {
            return Err(format!("{ctx}: body[{b}] graph/tree mapping out of range"));
        }
    }

    for a in 0..na {
        let b = tree.body_of_act[a];
        if b < -1 || b >= nb as i32 {
            return Err(format!("{ctx}: actuator[{a}] body_of_act={b} out of range"));
        }
        let qi = tree.q_idx_of_act[a];
        if qi < -1 || qi >= nq as i32 {
            return Err(format!("{ctx}: actuator[{a}] q_idx_of_act={qi} out of range"));
        }
        let vi = tree.v_idx_of_act[a];
        if vi < -1 || vi >= nv as i32 {
            return Err(format!("{ctx}: actuator[{a}] v_idx_of_act={vi} out of range"));
        }
    }

    for (ci, col) in tree.colliders.iter().enumerate() {
        if col.body_id >= nb {
            return Err(format!(
                "{ctx}: capsule collider[{ci}] body_id {} >= n_bodies {nb}",
                col.body_id
            ));
        }
        if !col.radius_m.is_finite() || col.radius_m < 0.0 {
            return Err(format!("{ctx}: capsule collider[{ci}] invalid radius"));
        }
        if !col.mu.is_finite() || col.mu < 0.0 {
            return Err(format!("{ctx}: capsule collider[{ci}] invalid mu"));
        }
        if !col.restitution.is_finite() || !(0.0..=1.0).contains(&col.restitution) {
            return Err(format!(
                "{ctx}: capsule collider[{ci}] restitution must be in [0, 1]"
            ));
        }
    }
    for (bi, bc) in tree.box_colliders.iter().enumerate() {
        if bc.body_id >= nb {
            return Err(format!(
                "{ctx}: box collider[{bi}] body_id {} >= n_bodies {nb}",
                bc.body_id
            ));
        }
        if bc.half_extents.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(format!("{ctx}: box collider[{bi}] half_extents must be > 0"));
        }
        if !bc.mu.is_finite() || bc.mu < 0.0 {
            return Err(format!("{ctx}: box collider[{bi}] invalid mu"));
        }
        if !bc.restitution.is_finite() || !(0.0..=1.0).contains(&bc.restitution) {
            return Err(format!(
                "{ctx}: box collider[{bi}] restitution must be in [0, 1]"
            ));
        }
    }
    Ok(())
}

fn validate_muscle(m: &MuscleActuatorCfg, idx: usize) -> Result<(), String> {
    let ctx = format!("muscle[{idx}]");
    let fields = [
        m.range_min,
        m.range_max,
        m.force,
        m.scale,
        m.lmin,
        m.lmax,
        m.vmax,
        m.fpmax,
        m.fvmax,
        m.tau_act,
        m.tau_deact,
        m.tau_smooth,
        m.gear,
        m.lengthrange[0],
        m.lengthrange[1],
        m.acc0,
    ];
    if fields.iter().any(|v| !v.is_finite()) {
        return Err(format!("{ctx}: contains non-finite value"));
    }
    if m.lmin >= m.lmax {
        return Err(format!("{ctx}: lmin ({}) must be < lmax ({})", m.lmin, m.lmax));
    }
    if m.range_min >= m.range_max {
        return Err(format!(
            "{ctx}: range_min ({}) must be < range_max ({})",
            m.range_min, m.range_max
        ));
    }
    if m.lengthrange[0] > m.lengthrange[1] {
        return Err(format!(
            "{ctx}: lengthrange[0] ({}) must be <= lengthrange[1] ({})",
            m.lengthrange[0], m.lengthrange[1]
        ));
    }
    if m.vmax <= 0.0 || m.tau_act <= 0.0 || m.tau_deact <= 0.0 || m.tau_smooth < 0.0 || m.acc0 <= 0.0 {
        return Err(format!("{ctx}: time constants / vmax / acc0 out of range"));
    }
    if m.f0() <= 0.0 {
        return Err(format!("{ctx}: peak isometric force F0 must be > 0"));
    }
    Ok(())
}

// ============================================================================
// Scene Material & Collision Filter
// ============================================================================

/// Canonical L0 contact material descriptor with optional terramechanics constitutive model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SceneMaterialRs {
    pub name: String,
    pub mu_fwd: f64,
    pub mu_lat: f64,
    pub mu_spin: f64,
    pub mu_roll: f64,
    pub restitution: f64,
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    pub terramech: Option<TerramechMaterialCfg>,
}

impl Default for SceneMaterialRs {
    fn default() -> Self {
        Self {
            name: "default".into(),
            mu_fwd: 0.8,
            mu_lat: 0.8,
            mu_spin: 0.0,
            mu_roll: 0.0,
            restitution: 0.0,
            solref: [0.0, 0.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            terramech: None,
        }
    }
}

impl SceneMaterialRs {
    /// Validate friction coefficients, restitution, `solref`/`solimp`, and optional terramech parameters.
    pub fn validate(&self) -> Result<(), String> {
        let ctx = format!("material '{}'", self.name);
        if self.name.trim().is_empty() {
            return Err("material name must be non-empty".into());
        }
        for (label, v) in [
            ("mu_fwd", self.mu_fwd),
            ("mu_lat", self.mu_lat),
            ("mu_spin", self.mu_spin),
            ("mu_roll", self.mu_roll),
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(format!("{ctx}: {label} must be finite and >= 0, got {v}"));
            }
        }
        if !self.restitution.is_finite() || !(0.0..=1.0).contains(&self.restitution) {
            return Err(format!(
                "{ctx}: restitution must be finite in [0, 1], got {}",
                self.restitution
            ));
        }
        validate_solref(self.solref, &ctx)?;
        validate_solimp(self.solimp, &ctx)?;
        if let Some(ref tm) = self.terramech {
            if !tm.is_finite_and_valid() {
                return Err(format!("{ctx}: invalid terramech material parameters"));
            }
        }
        Ok(())
    }

    /// Pack anisotropic friction coefficients `[mu_fwd, mu_lat, mu_spin, mu_roll]`.
    #[inline]
    pub const fn aniso_mu_array(&self) -> [f64; 4] {
        [self.mu_fwd, self.mu_lat, self.mu_spin, self.mu_roll]
    }
}

/// MuJoCo-compatible collision bitmask filter, visibility group, and material assignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SceneColliderFilterRs {
    pub contype: u32,
    pub conaffinity: u32,
    pub group: i32,
    pub material_id: usize,
}

impl Default for SceneColliderFilterRs {
    fn default() -> Self {
        Self {
            contype: 1,
            conaffinity: 1,
            group: 0,
            material_id: 0,
        }
    }
}

impl SceneColliderFilterRs {
    /// MuJoCo symmetric contact-bitmask rule: collides iff either type matches the other's affinity.
    #[inline]
    pub const fn can_collide_with(&self, other: &Self) -> bool {
        (self.contype & other.conaffinity) != 0 || (other.contype & self.conaffinity) != 0
    }

    /// Validate group and material index against `n_materials`.
    pub fn validate(&self, n_materials: usize) -> Result<(), String> {
        if self.group < 0 {
            return Err(format!("collider group must be >= 0, got {}", self.group));
        }
        if self.material_id >= n_materials {
            return Err(format!(
                "collider material_id {} out of range [0, {n_materials})",
                self.material_id
            ));
        }
        Ok(())
    }
}

// ============================================================================
// Canonical L0 SceneModelRs
// ============================================================================

/// Canonical L0 immutable scene model uniting rigid/articulated trees, materials, filters,
/// Hill-type muscles, sensors, and solver defaults.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SceneModelRs {
    pub name: String,
    pub dt: f64,
    pub substeps: usize,
    pub gravity: [f64; 3],
    pub solver_kind: ContactSolverKind,
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    pub noslip_iters: usize,
    pub elliptic_cone: bool,
    pub materials: Vec<SceneMaterialRs>,
    pub collider_filters: Vec<SceneColliderFilterRs>,
    pub exclude_pairs: Vec<(usize, usize)>,
    pub articulations: Vec<ArticulationTreeRs>,
    pub muscles: Vec<MuscleActuatorCfg>,
    pub sensors: Vec<SensorSpecRs>,
    pub metadata_json: String,
}

impl Default for SceneModelRs {
    fn default() -> Self {
        Self {
            name: "unnamed_scene".into(),
            dt: 0.005,
            substeps: 1,
            gravity: [0.0, 0.0, -9.81],
            solver_kind: ContactSolverKind::Pgs,
            solref: [0.0, 0.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            noslip_iters: 0,
            elliptic_cone: false,
            materials: Vec::new(),
            collider_filters: Vec::new(),
            exclude_pairs: Vec::new(),
            articulations: Vec::new(),
            muscles: Vec::new(),
            sensors: Vec::new(),
            metadata_json: "{}".into(),
        }
    }
}

impl SceneModelRs {
    /// Total generalized position coordinate count across all articulations.
    #[inline]
    pub fn total_nq(&self) -> usize {
        self.articulations.iter().map(|t| t.n_q).sum()
    }

    /// Total generalized velocity DoF count across all articulations.
    #[inline]
    pub fn total_nv(&self) -> usize {
        self.articulations.iter().map(|t| t.n_v).sum()
    }

    /// Total actuator command dimension across all articulations.
    #[inline]
    pub fn total_act(&self) -> usize {
        self.articulations.iter().map(|t| t.n_act).sum()
    }

    /// Total rigid body count across all articulations.
    #[inline]
    pub fn total_bodies(&self) -> usize {
        self.articulations.iter().map(|t| t.n_bodies).sum()
    }

    /// Total Hill-type muscle actuator count.
    #[inline]
    pub fn total_muscles(&self) -> usize {
        self.muscles.len()
    }

    /// Total flat `sensor_data` buffer dimension in declaration order.
    #[inline]
    pub fn total_sensor_dim(&self) -> usize {
        self.sensors.iter().map(|s| s.dim).sum()
    }

    /// Total capsule + box collider count across all articulations.
    #[inline]
    pub fn total_colliders(&self) -> usize {
        self.articulations
            .iter()
            .map(|t| t.colliders.len() + t.box_colliders.len())
            .sum()
    }

    /// Symmetric lookup in `exclude_pairs`.
    #[inline]
    pub fn is_pair_excluded(&self, body_a: usize, body_b: usize) -> bool {
        self.exclude_pairs
            .iter()
            .any(|&(a, b)| (a == body_a && b == body_b) || (a == body_b && b == body_a))
    }

    /// Strictly validate every parameter, reference index, articulation, muscle, sensor, and metadata payload.
    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() {
            return Err("scene name must be non-empty".into());
        }
        if !self.dt.is_finite() || self.dt <= 0.0 {
            return Err(format!("scene dt must be finite and > 0, got {}", self.dt));
        }
        if self.substeps < 1 {
            return Err("scene substeps must be >= 1".into());
        }
        if self.gravity.iter().any(|v| !v.is_finite()) {
            return Err(format!("scene gravity must be finite, got {:?}", self.gravity));
        }
        validate_solref(self.solref, "scene")?;
        validate_solimp(self.solimp, "scene")?;

        for (i, mat) in self.materials.iter().enumerate() {
            mat.validate().map_err(|e| format!("materials[{i}]: {e}"))?;
        }
        let n_mats = self.materials.len();
        for (i, cf) in self.collider_filters.iter().enumerate() {
            cf.validate(n_mats)
                .map_err(|e| format!("collider_filters[{i}]: {e}"))?;
        }

        for (i, tree) in self.articulations.iter().enumerate() {
            validate_articulation(tree, i)?;
        }

        let total_bodies = self.total_bodies();
        for (i, &(a, b)) in self.exclude_pairs.iter().enumerate() {
            if a == b {
                return Err(format!("exclude_pairs[{i}] self-pair ({a}, {b}) not allowed"));
            }
            if a >= total_bodies || b >= total_bodies {
                return Err(format!(
                    "exclude_pairs[{i}] ({a}, {b}) out of range for total_bodies={total_bodies}"
                ));
            }
        }

        for (i, m) in self.muscles.iter().enumerate() {
            validate_muscle(m, i)?;
        }

        for (i, s) in self.sensors.iter().enumerate() {
            if s.name.trim().is_empty() {
                return Err(format!("sensors[{i}]: name must be non-empty"));
            }
            if s.kind.trim().is_empty() {
                return Err(format!("sensors[{i}]: kind must be non-empty"));
            }
            if s.dim == 0 {
                return Err(format!("sensors[{i}]: dim must be > 0"));
            }
            if !s.noise.is_finite() || s.noise < 0.0 {
                return Err(format!("sensors[{i}]: noise must be finite and >= 0"));
            }
            if !s.cutoff.is_finite() || s.cutoff < 0.0 {
                return Err(format!("sensors[{i}]: cutoff must be finite and >= 0"));
            }
            if s.local_pos.iter().any(|v| !v.is_finite()) {
                return Err(format!("sensors[{i}]: local_pos contains non-finite value"));
            }
            let qn = s
                .site_quat_xyzw
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt();
            if !qn.is_finite() || qn <= 1e-9 {
                return Err(format!("sensors[{i}]: site_quat_xyzw must be finite and non-zero"));
            }
            if s.body_idx >= 0 && (s.body_idx as usize) >= total_bodies {
                return Err(format!(
                    "sensors[{i}]: body_idx {} >= total_bodies {total_bodies}",
                    s.body_idx
                ));
            }
        }

        if !self.metadata_json.trim().is_empty() {
            serde_json::from_str::<serde_json::Value>(&self.metadata_json)
                .map_err(|e| format!("invalid metadata_json: {e}"))?;
        }

        Ok(())
    }

    /// Convert shared scene solver fields into a [`FeatherstoneConfig`].
    pub fn to_featherstone_config(&self, pgs_iters: usize) -> FeatherstoneConfig {
        let mut cfg = FeatherstoneConfig {
            dt: self.dt,
            pgs_iters,
            solref: self.solref,
            solimp: self.solimp,
            noslip_iters: self.noslip_iters,
            elliptic_cone: self.elliptic_cone,
            contact_solver: self.solver_kind,
            tgs_substeps: self.substeps.max(1),
            excluded_pairs: self.exclude_pairs.clone(),
            ..Default::default()
        };
        if !self.materials.is_empty() {
            cfg.mat_props = self.materials.iter().map(|m| m.aniso_mu_array()).collect();
            cfg.mat_mu_scales = self.materials.iter().map(|m| m.mu_fwd).collect();
        }
        cfg
    }

    /// Serialize to JSON string.
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|e| format!("SceneModelRs serialize failed: {e}"))
    }

    /// Deserialize from JSON string without automatically running `validate()`.
    pub fn from_json(json: &str) -> Result<Self, String> {
        serde_json::from_str(json).map_err(|e| format!("SceneModelRs deserialize failed: {e}"))
    }
}

// ============================================================================
// Canonical L0 SimStateRs
// ============================================================================

/// Flat mutable simulation state corresponding to a [`SceneModelRs`] (analogous to `mjData`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SimStateRs {
    pub q: Vec<f64>,
    pub qd: Vec<f64>,
    pub qdd: Vec<f64>,
    pub ctrl: Vec<f64>,
    pub muscle_act: Vec<f64>,
    pub body_xpos: Vec<[f64; 3]>,
    pub body_xquat: Vec<[f64; 4]>,
    pub body_xvel: Vec<[f64; 6]>,
    pub sensor_data: Vec<f64>,
    pub time: f64,
    pub step_count: u64,
}

impl SimStateRs {
    /// Allocate and zero/default-initialize a flat state matching `model` dimensions.
    pub fn allocate_for_model(model: &SceneModelRs) -> Self {
        let mut q = Vec::with_capacity(model.total_nq());
        let mut ctrl = Vec::with_capacity(model.total_act());
        for tree in &model.articulations {
            if tree.q_default.len() == tree.n_q {
                q.extend_from_slice(&tree.q_default);
            } else {
                q.resize(q.len() + tree.n_q, 0.0);
            }
            if tree.act_default.len() == tree.n_act {
                ctrl.extend_from_slice(&tree.act_default);
            } else {
                ctrl.resize(ctrl.len() + tree.n_act, 0.0);
            }
        }
        let n_v = model.total_nv();
        let n_bodies = model.total_bodies();
        Self {
            q,
            qd: vec![0.0; n_v],
            qdd: vec![0.0; n_v],
            ctrl,
            muscle_act: vec![0.0; model.total_muscles()],
            body_xpos: vec![[0.0; 3]; n_bodies],
            body_xquat: vec![[0.0, 0.0, 0.0, 1.0]; n_bodies],
            body_xvel: vec![[0.0; 6]; n_bodies],
            sensor_data: vec![0.0; model.total_sensor_dim()],
            time: 0.0,
            step_count: 0,
        }
    }

    /// Reset all fields in-place to match `model` default state.
    pub fn reset_to_model(&mut self, model: &SceneModelRs) {
        *self = Self::allocate_for_model(model);
    }

    /// Return `true` iff every floating-point scalar inside the state is finite.
    pub fn is_finite(&self) -> bool {
        self.time.is_finite()
            && self.q.iter().all(|v| v.is_finite())
            && self.qd.iter().all(|v| v.is_finite())
            && self.qdd.iter().all(|v| v.is_finite())
            && self.ctrl.iter().all(|v| v.is_finite())
            && self.muscle_act.iter().all(|v| v.is_finite())
            && self.body_xpos.iter().all(|p| p.iter().all(|v| v.is_finite()))
            && self.body_xquat.iter().all(|q| q.iter().all(|v| v.is_finite()))
            && self.body_xvel.iter().all(|v| v.iter().all(|x| x.is_finite()))
            && self.sensor_data.iter().all(|v| v.is_finite())
    }

    /// Validate buffer lengths, finiteness, activation bounds, and quaternion unit norms against `model`.
    pub fn validate_for_model(&self, model: &SceneModelRs) -> Result<(), String> {
        let exp_nq = model.total_nq();
        let exp_nv = model.total_nv();
        let exp_na = model.total_act();
        let exp_nm = model.total_muscles();
        let exp_nb = model.total_bodies();
        let exp_ns = model.total_sensor_dim();

        if self.q.len() != exp_nq {
            return Err(format!("state q len {} != model total_nq {exp_nq}", self.q.len()));
        }
        if self.qd.len() != exp_nv {
            return Err(format!("state qd len {} != model total_nv {exp_nv}", self.qd.len()));
        }
        if self.qdd.len() != exp_nv {
            return Err(format!("state qdd len {} != model total_nv {exp_nv}", self.qdd.len()));
        }
        if self.ctrl.len() != exp_na {
            return Err(format!(
                "state ctrl len {} != model total_act {exp_na}",
                self.ctrl.len()
            ));
        }
        if self.muscle_act.len() != exp_nm {
            return Err(format!(
                "state muscle_act len {} != model total_muscles {exp_nm}",
                self.muscle_act.len()
            ));
        }
        if self.body_xpos.len() != exp_nb
            || self.body_xquat.len() != exp_nb
            || self.body_xvel.len() != exp_nb
        {
            return Err(format!(
                "state body arrays must have len {exp_nb}, got xpos={}, xquat={}, xvel={}",
                self.body_xpos.len(),
                self.body_xquat.len(),
                self.body_xvel.len()
            ));
        }
        if self.sensor_data.len() != exp_ns {
            return Err(format!(
                "state sensor_data len {} != model total_sensor_dim {exp_ns}",
                self.sensor_data.len()
            ));
        }
        if !self.is_finite() {
            return Err("state contains non-finite values".into());
        }
        if self.time < 0.0 {
            return Err(format!("state time must be >= 0, got {}", self.time));
        }
        for (i, &a) in self.muscle_act.iter().enumerate() {
            if !(0.0..=1.0).contains(&a) {
                return Err(format!("muscle_act[{i}]={a} outside [0, 1]"));
            }
        }
        for (b, q) in self.body_xquat.iter().enumerate() {
            let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            if (n - 1.0).abs() > 1e-3 {
                return Err(format!("body_xquat[{b}] is not unit length (norm={n:.6})"));
            }
        }
        Ok(())
    }

    /// Serialize to JSON string.
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|e| format!("SimStateRs serialize failed: {e}"))
    }

    /// Deserialize from JSON string.
    pub fn from_json(json: &str) -> Result<Self, String> {
        serde_json::from_str(json).map_err(|e| format!("SimStateRs deserialize failed: {e}"))
    }

    /// Lossless flat little-endian binary encoding for fast checkpointing and IPC.
    pub fn to_bytes(&self) -> Vec<u8> {
        let total_f64 = self.q.len()
            + self.qd.len()
            + self.qdd.len()
            + self.ctrl.len()
            + self.muscle_act.len()
            + self.body_xpos.len() * 3
            + self.body_xquat.len() * 4
            + self.body_xvel.len() * 6
            + self.sensor_data.len();
        let header_bytes = 4 + 4 + 8 + 8 + 9 * 8;
        let mut buf = Vec::with_capacity(header_bytes + total_f64 * 8);

        buf.extend_from_slice(&SIM_STATE_BYTES_MAGIC);
        buf.extend_from_slice(&SIM_STATE_BYTES_VERSION.to_le_bytes());
        buf.extend_from_slice(&self.step_count.to_le_bytes());
        buf.extend_from_slice(&self.time.to_le_bytes());

        let counts: [u64; 9] = [
            self.q.len() as u64,
            self.qd.len() as u64,
            self.qdd.len() as u64,
            self.ctrl.len() as u64,
            self.muscle_act.len() as u64,
            self.body_xpos.len() as u64,
            self.body_xquat.len() as u64,
            self.body_xvel.len() as u64,
            self.sensor_data.len() as u64,
        ];
        for c in counts {
            buf.extend_from_slice(&c.to_le_bytes());
        }

        let push_slice = |b: &mut Vec<u8>, s: &[f64]| {
            for &v in s {
                b.extend_from_slice(&v.to_le_bytes());
            }
        };
        push_slice(&mut buf, &self.q);
        push_slice(&mut buf, &self.qd);
        push_slice(&mut buf, &self.qdd);
        push_slice(&mut buf, &self.ctrl);
        push_slice(&mut buf, &self.muscle_act);
        for p in &self.body_xpos {
            push_slice(&mut buf, p);
        }
        for q in &self.body_xquat {
            push_slice(&mut buf, q);
        }
        for v in &self.body_xvel {
            push_slice(&mut buf, v);
        }
        push_slice(&mut buf, &self.sensor_data);
        buf
    }

    /// Decode a flat little-endian binary buffer produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let header_bytes = 4 + 4 + 8 + 8 + 9 * 8;
        if bytes.len() < header_bytes {
            return Err(format!(
                "SimStateRs byte buffer too short: {} < {header_bytes}",
                bytes.len()
            ));
        }
        if bytes[0..4] != SIM_STATE_BYTES_MAGIC {
            return Err("invalid SimStateRs magic header".into());
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != SIM_STATE_BYTES_VERSION {
            return Err(format!("unsupported SimStateRs binary version {version}"));
        }

        let mut cursor = 8usize;
        let read_u64 = |cur: &mut usize| -> Result<u64, String> {
            let end = cur.checked_add(8).ok_or("buffer offset overflow")?;
            let chunk: [u8; 8] = bytes
                .get(*cur..end)
                .ok_or("unexpected EOF reading u64")?
                .try_into()
                .map_err(|_| "slice conversion error")?;
            *cur = end;
            Ok(u64::from_le_bytes(chunk))
        };
        let read_f64 = |cur: &mut usize| -> Result<f64, String> {
            let end = cur.checked_add(8).ok_or("buffer offset overflow")?;
            let chunk: [u8; 8] = bytes
                .get(*cur..end)
                .ok_or("unexpected EOF reading f64")?
                .try_into()
                .map_err(|_| "slice conversion error")?;
            *cur = end;
            Ok(f64::from_le_bytes(chunk))
        };

        let step_count = read_u64(&mut cursor)?;
        let time = read_f64(&mut cursor)?;

        let mut counts = [0usize; 9];
        for c in &mut counts {
            *c = usize::try_from(read_u64(&mut cursor)?)
                .map_err(|_| "section length exceeds platform usize")?;
        }

        let total_f64 = counts[0]
            .checked_add(counts[1])
            .and_then(|s| s.checked_add(counts[2]))
            .and_then(|s| s.checked_add(counts[3]))
            .and_then(|s| s.checked_add(counts[4]))
            .and_then(|s| counts[5].checked_mul(3).and_then(|x| s.checked_add(x)))
            .and_then(|s| counts[6].checked_mul(4).and_then(|x| s.checked_add(x)))
            .and_then(|s| counts[7].checked_mul(6).and_then(|x| s.checked_add(x)))
            .and_then(|s| s.checked_add(counts[8]))
            .ok_or("SimStateRs payload length overflow")?;
        let payload_bytes = total_f64
            .checked_mul(8)
            .ok_or("SimStateRs byte length overflow")?;
        let expected_len = header_bytes
            .checked_add(payload_bytes)
            .ok_or("SimStateRs total length overflow")?;
        if bytes.len() != expected_len {
            return Err(format!(
                "SimStateRs byte length mismatch: expected {expected_len}, got {}",
                bytes.len()
            ));
        }

        let read_vec = |cur: &mut usize, n: usize| -> Result<Vec<f64>, String> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(read_f64(cur)?);
            }
            Ok(v)
        };

        let q = read_vec(&mut cursor, counts[0])?;
        let qd = read_vec(&mut cursor, counts[1])?;
        let qdd = read_vec(&mut cursor, counts[2])?;
        let ctrl = read_vec(&mut cursor, counts[3])?;
        let muscle_act = read_vec(&mut cursor, counts[4])?;

        let mut body_xpos = Vec::with_capacity(counts[5]);
        for _ in 0..counts[5] {
            body_xpos.push([
                read_f64(&mut cursor)?,
                read_f64(&mut cursor)?,
                read_f64(&mut cursor)?,
            ]);
        }
        let mut body_xquat = Vec::with_capacity(counts[6]);
        for _ in 0..counts[6] {
            body_xquat.push([
                read_f64(&mut cursor)?,
                read_f64(&mut cursor)?,
                read_f64(&mut cursor)?,
                read_f64(&mut cursor)?,
            ]);
        }
        let mut body_xvel = Vec::with_capacity(counts[7]);
        for _ in 0..counts[7] {
            body_xvel.push([
                read_f64(&mut cursor)?,
                read_f64(&mut cursor)?,
                read_f64(&mut cursor)?,
                read_f64(&mut cursor)?,
                read_f64(&mut cursor)?,
                read_f64(&mut cursor)?,
            ]);
        }
        let sensor_data = read_vec(&mut cursor, counts[8])?;

        Ok(Self {
            q,
            qd,
            qdd,
            ctrl,
            muscle_act,
            body_xpos,
            body_xquat,
            body_xvel,
            sensor_data,
            time,
            step_count,
        })
    }
}

// ============================================================================
// Unified Cross-Solver Step Summary
// ============================================================================

/// Unified cross-solver step diagnostics returned by L0/L1 solver backends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SolverStepSummaryRs {
    pub step_index: u64,
    pub sim_time: f64,
    pub active_contacts: usize,
    pub max_penetration_m: f64,
    pub residual_inf: f64,
    pub energy_j: f64,
    pub failed: bool,
}

impl SolverStepSummaryRs {
    /// Construct a unified summary from a [`FeatherstoneStepDiag`].
    #[inline]
    pub fn from_featherstone_diag(
        step_index: u64,
        sim_time: f64,
        diag: FeatherstoneStepDiag,
        residual_inf: f64,
        energy_j: f64,
        failed: bool,
    ) -> Self {
        Self {
            step_index,
            sim_time,
            active_contacts: diag.active_contacts,
            max_penetration_m: diag.max_penetration_m,
            residual_inf,
            energy_j,
            failed,
        }
    }

    /// Return `true` iff `!failed` and all scalar diagnostics are finite.
    #[inline]
    pub fn is_healthy(&self) -> bool {
        !self.failed
            && self.sim_time.is_finite()
            && self.max_penetration_m.is_finite()
            && self.residual_inf.is_finite()
            && self.energy_j.is_finite()
    }

    /// Validate finiteness and non-negativity of diagnostic metrics.
    pub fn validate(&self) -> Result<(), String> {
        if !self.sim_time.is_finite() || self.sim_time < 0.0 {
            return Err(format!("sim_time must be finite and >= 0, got {}", self.sim_time));
        }
        if !self.max_penetration_m.is_finite() || self.max_penetration_m < 0.0 {
            return Err(format!(
                "max_penetration_m must be finite and >= 0, got {}",
                self.max_penetration_m
            ));
        }
        if !self.residual_inf.is_finite() || self.residual_inf < 0.0 {
            return Err(format!(
                "residual_inf must be finite and >= 0, got {}",
                self.residual_inf
            ));
        }
        if !self.energy_j.is_finite() {
            return Err(format!("energy_j must be finite, got {}", self.energy_j));
        }
        Ok(())
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::featherstone::build_go2_tree_rs;

    fn build_go2_scene_model() -> SceneModelRs {
        let go2 = build_go2_tree_rs(25.0, 0.5, 0.85);
        let mat_rubber = SceneMaterialRs {
            name: "rubber_foot".into(),
            mu_fwd: 0.95,
            mu_lat: 0.80,
            mu_spin: 0.05,
            mu_roll: 0.01,
            restitution: 0.05,
            solref: [0.02, 1.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            terramech: None,
        };
        let mat_sand = SceneMaterialRs {
            name: "dry_sand".into(),
            mu_fwd: 0.72,
            mu_lat: 0.65,
            mu_spin: 0.02,
            mu_roll: 0.04,
            restitution: 0.0,
            solref: [-4000.0, -80.0],
            solimp: [0.85, 0.95, 0.005, 0.5, 2.0],
            terramech: Some(TerramechMaterialCfg::dry_sand()),
        };

        let mut imu_acc = SensorSpecRs::new("torso_acc", "accelerometer", 3);
        imu_acc.body_idx = 0;
        imu_acc.target_kind = "body".into();
        imu_acc.target_name = "torso".into();

        let mut imu_quat = SensorSpecRs::new("torso_quat", "framequat", 4);
        imu_quat.body_idx = 0;
        imu_quat.target_kind = "body".into();
        imu_quat.target_name = "torso".into();

        let mut jpos = SensorSpecRs::new("fl_hip_pos", "jointpos", 1);
        jpos.joint_idx = 0;
        jpos.target_kind = "joint".into();
        jpos.target_name = "FL_hip_joint".into();

        SceneModelRs {
            name: "go2_terramech_scene".into(),
            dt: 0.002,
            substeps: 2,
            gravity: [0.0, 0.0, -9.81],
            solver_kind: ContactSolverKind::Tgs,
            solref: [0.02, 1.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            noslip_iters: 4,
            elliptic_cone: true,
            materials: vec![mat_rubber, mat_sand],
            collider_filters: vec![
                SceneColliderFilterRs {
                    contype: 0b01,
                    conaffinity: 0b10,
                    group: 0,
                    material_id: 0,
                },
                SceneColliderFilterRs {
                    contype: 0b10,
                    conaffinity: 0b01,
                    group: 1,
                    material_id: 1,
                },
            ],
            exclude_pairs: vec![(0, 1), (0, 4)],
            articulations: vec![go2],
            muscles: vec![MuscleActuatorCfg::default(), MuscleActuatorCfg::default()],
            sensors: vec![imu_acc, imu_quat, jpos],
            metadata_json: r#"{"robot":"go2","terrain":"dry_sand"}"#.into(),
        }
    }

    #[test]
    fn test_go2_scene_model_validate_and_bridge() {
        let model = build_go2_scene_model();
        model.validate().expect("Go2 scene model must validate");

        assert_eq!(model.total_bodies(), 13);
        assert_eq!(model.total_nq(), 19);
        assert_eq!(model.total_nv(), 18);
        assert_eq!(model.total_act(), 12);
        assert_eq!(model.total_muscles(), 2);
        assert_eq!(model.total_sensor_dim(), 8);
        assert!(model.is_pair_excluded(1, 0));
        assert!(!model.is_pair_excluded(2, 3));

        assert!(model.collider_filters[0].can_collide_with(&model.collider_filters[1]));
        let isolated = SceneColliderFilterRs {
            contype: 0b100,
            conaffinity: 0b100,
            group: 0,
            material_id: 0,
        };
        assert!(!model.collider_filters[0].can_collide_with(&isolated));

        let fs_cfg = model.to_featherstone_config(10);
        assert_eq!(fs_cfg.contact_solver, ContactSolverKind::Tgs);
        assert_eq!(fs_cfg.tgs_substeps, 2);
        assert_eq!(fs_cfg.noslip_iters, 4);
        assert!(fs_cfg.elliptic_cone);
        assert_eq!(fs_cfg.mat_props.len(), 2);
        assert_eq!(fs_cfg.excluded_pairs.len(), 2);
    }

    #[test]
    fn test_scene_model_validation_failure_cases() {
        let base = build_go2_scene_model();

        let mut bad_dt = base.clone();
        bad_dt.dt = 0.0;
        assert!(bad_dt.validate().is_err());

        let mut bad_mat_ref = base.clone();
        bad_mat_ref.collider_filters[0].material_id = 99;
        assert!(bad_mat_ref.validate().is_err());

        let mut bad_exclude_self = base.clone();
        bad_exclude_self.exclude_pairs.push((2, 2));
        assert!(bad_exclude_self.validate().is_err());

        let mut bad_exclude_oob = base.clone();
        bad_exclude_oob.exclude_pairs.push((0, 999));
        assert!(bad_exclude_oob.validate().is_err());

        let mut bad_solref = base.clone();
        bad_solref.solref = [0.02, -5.0];
        assert!(bad_solref.validate().is_err());

        let mut bad_solimp = base.clone();
        bad_solimp.solimp = [0.95, 0.90, 0.001, 0.5, 2.0];
        assert!(bad_solimp.validate().is_err());

        let mut bad_terramech = base.clone();
        if let Some(ref mut tm) = bad_terramech.materials[1].terramech {
            tm.phi_deg = 95.0;
        }
        assert!(bad_terramech.validate().is_err());

        let mut bad_sensor = base.clone();
        bad_sensor.sensors[0].body_idx = 42;
        assert!(bad_sensor.validate().is_err());

        let mut bad_meta = base;
        bad_meta.metadata_json = "{not valid json".into();
        assert!(bad_meta.validate().is_err());
    }

    #[test]
    fn test_sim_state_alloc_validate_json_and_bytes_roundtrip() {
        let model = build_go2_scene_model();
        let mut state = SimStateRs::allocate_for_model(&model);
        assert!(state.is_finite());
        state
            .validate_for_model(&model)
            .expect("allocated Go2 state must validate");

        // Perturb fields with realistic non-zero values.
        state.q[0] = 0.25;
        state.qd[6] = -0.75;
        state.qdd[7] = 1.5;
        state.ctrl[2] = -0.9;
        state.muscle_act[0] = 0.42;
        state.body_xpos[0] = [0.1, -0.2, 0.35];
        state.body_xquat[0] = [0.0, 0.0, 0.0, 1.0];
        state.body_xvel[0] = [0.3, -0.1, 0.0, 0.0, 0.05, 0.0];
        state.sensor_data[0] = 0.01;
        state.sensor_data[7] = -1.23;
        state.time = 1.234;
        state.step_count = 617;
        state.validate_for_model(&model).unwrap();

        // JSON round-trip for both SceneModelRs and SimStateRs.
        let model_json = model.to_json().unwrap();
        let model_rt = SceneModelRs::from_json(&model_json).unwrap();
        assert_eq!(model, model_rt);
        model_rt.validate().unwrap();

        let state_json = state.to_json().unwrap();
        let state_rt = SimStateRs::from_json(&state_json).unwrap();
        assert_eq!(state, state_rt);
        assert!(state_rt.is_finite());

        // Lossless binary round-trip for SimStateRs.
        let raw = state.to_bytes();
        let state_bin = SimStateRs::from_bytes(&raw).unwrap();
        assert_eq!(state, state_bin);
        assert!(SimStateRs::from_bytes(&raw[..raw.len() - 4]).is_err());

        // Corrupt state must fail validation and is_finite().
        let mut nan_state = state.clone();
        nan_state.qd[0] = f64::NAN;
        assert!(!nan_state.is_finite());
        assert!(nan_state.validate_for_model(&model).is_err());

        let mut bad_quat = state;
        bad_quat.body_xquat[0] = [0.0, 0.0, 0.0, 2.0];
        assert!(bad_quat.validate_for_model(&model).is_err());
    }

    #[test]
    fn test_solver_step_summary_and_serde_defaults() {
        let diag = FeatherstoneStepDiag {
            active_contacts: 4,
            warm_start_hits: 3,
            max_penetration_m: 0.0012,
            total_normal_impulse: 0.85,
        };
        let summary =
            SolverStepSummaryRs::from_featherstone_diag(12, 0.06, diag, 1.5e-7, 14.2, false);
        assert!(summary.is_healthy());
        summary.validate().unwrap();

        let bad = SolverStepSummaryRs {
            residual_inf: f64::INFINITY,
            ..summary
        };
        assert!(!bad.is_healthy());
        assert!(bad.validate().is_err());

        let def_model: SceneModelRs = serde_json::from_str("{}").unwrap();
        assert_eq!(def_model, SceneModelRs::default());
        let def_state: SimStateRs = serde_json::from_str("{}").unwrap();
        assert_eq!(def_state, SimStateRs::default());
        let def_mat: SceneMaterialRs = serde_json::from_str("{}").unwrap();
        assert_eq!(def_mat, SceneMaterialRs::default());
    }
}
