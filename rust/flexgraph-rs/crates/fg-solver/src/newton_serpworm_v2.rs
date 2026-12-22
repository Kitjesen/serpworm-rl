//! Pillar 6 — Native FlexGraph-Newton v5 Integration for the 6-segment PA12 SerpWorm V2 robot.
//!
//! Couples all three Newton v5 solver backends through [`CoupledMultiSolver`] on a single
//! validated [`NewtonModel`]:
//! - [`KaminoSolverRs`]: maximal-coordinate rigid-body dynamics for the 12 plates, body-frame
//!   asymmetric anisotropic passive ratchet wheels (`Cylinder` with `friction_axis_local = -EX`
//!   and `mu_bwd`), front CY-15A omni ball casters (`Sphere`), optional plate hull core boxes
//!   (`Box`), 5 inter-segment yaw `Revolute` joints (`±35°`), and 6 intra-segment compliant
//!   arch-compression `Prismatic` joints, with torsional friction, material `solref`/`solimp`,
//!   and ADMM warm-starting enabled.
//! - [`VbdUnifiedSolverRs`]: colored VBD elastic steel-strip solver (4 or 8 pre-curved
//!   zero-preload arched strips per segment across 6 segments, `rest_curvature = true`,
//!   equivalent flat-strip bending `EI` and exact steel strip mass) wrapped in a zero-gravity
//!   kinematic-plate adapter that feeds clamped bidirectional attachment reaction wrenches back
//!   to Kamino and collides strips against optional complex terrain/pipe SDFs.
//! - [`ImplicitMpmSolverRs`]: optional matrix-free implicit Newton-PCG MLS-MPM soil/snow bed
//!   (`advance_rigid_poses: false`) providing two-way momentum-conserving wheel/hull coupling
//!   on deformable terrains (`DrySand`, `WetSoil`, `SoftMud`, `SnowPack`).
//!
//! Also provides closed-loop RL stepping ([`NewtonSerpWormV2Rig::step_action`]) with optional
//! actuator lag and ring-buffer delay, 71D proprioceptive observations, forward LiDAR SDF
//! heightmap sampling, zero-copy state slices, and a Rayon-parallel heterogeneous vectorized
//! environment pool ([`NewtonV2BatchEnv`]).

use crate::implicit_mpm::{ImplicitMpmConfig, ImplicitMpmSolverRs};
use crate::kamino::{KaminoConfig, KaminoSolverRs};
use crate::mpm_materials::MpmMaterialCfg;
use crate::newton_arch::{
    make_vec6, CoupledMultiSolver, NewtonBodySpec, NewtonCableSpec, NewtonControl,
    NewtonJointKind, NewtonJointSpec, NewtonModel, NewtonModelBuilder, NewtonMpmCloudSpec,
    NewtonState, NewtonStepStats, PhysicsSolver,
};
use crate::raycast_sensors::{
    sample_lidar_heightmap, sample_lidar_heightmap_from_sdf, LidarHeightmapCfg, SdfRaycastCfg,
};
use crate::vbd_unified::{VbdCableConfig, VbdUnifiedSolverRs};
use fg_contact::narrowphase::NpShape;
use fg_contact::pipeline::{
    ContactsBuffer, PipelineCollider, PipelineMaterial, PipelineSdfCollider, PipelineSdfSpec,
};
use fg_math::{Quat, Se3, Vec3, Vec6};
use fg_robots::serpworm_v2::{SerpWormV2Topology, V2_NUM_PLATES, V2_NUM_SEGMENTS};
use fg_sdf::SdfField;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex};

const N_YAW_JOINTS: usize = V2_NUM_SEGMENTS - 1; // 5
const N_SERVOS: usize = V2_NUM_SEGMENTS * 2; // 12
const WHEEL_HALF_WIDTH_M: f64 = 0.0095;
const GROUND_BODY_ID: usize = 0;
const PLATE_BODY_BASE: usize = 1;
const MAX_MPM_BED_PARTICLES: usize = 20_000;
const DEFAULT_RAMP_SLOPE_DEG: f64 = 10.0;
const MAX_RAMP_SLOPE_DEG: f64 = 45.0;

// Complex SDF terrain defaults and geometric bounds.
const DEFAULT_GRAVEL_AMP_M: f64 = 0.008;
const DEFAULT_GRAVEL_SEED: u64 = 42;
const MAX_GRAVEL_AMP_M: f64 = 0.10;
const GRAVEL_NX: usize = 64;
const GRAVEL_NY: usize = 24;
const GRAVEL_X_RANGE: [f64; 2] = [-2.5, 0.8];
const GRAVEL_Y_RANGE: [f64; 2] = [-0.8, 0.8];
const DEFAULT_PIPE_RADIUS_M: f64 = 0.12;
const MIN_PIPE_RADIUS_M: f64 = 0.092;
const MIN_PIPE_LENGTH_M: f64 = 1.40;
const DEFAULT_PIPE_LENGTH_M: f64 = 2.0;
const MAX_ACTUATOR_DELAY_STEPS: usize = 1024;
const DEFAULT_CURVED_PIPE_BEND_RADIUS_M: f64 = 0.90;
const DEFAULT_CURVED_PIPE_BEND_ANGLE_DEG: f64 = 45.0;
const MAX_PIPE_BEND_ANGLE_DEG: f64 = 180.0;
const PIPE_ENTRY_X_M: f64 = 0.25;
const CURVED_PIPE_STRAIGHT_END_X_M: f64 = -1.25;

// Intra-segment compliant axial bridge matching the real pre-curved V2 steel-strip arch.
// When VBD bidirectional feedback is active, lower stiffness acts purely as a lateral guide
// and compression stop while the VBD strips supply real nonlinear arch elasticity.
const SEG_AXIAL_LIMIT_EXTEND_M: f64 = -0.005;
const SEG_AXIAL_LIMIT_COMPRESS_M: f64 = 0.030;
const SEG_AXIAL_KP_N_M_OPEN: f64 = 1800.0;
const SEG_AXIAL_KP_N_M_VBD_FB: f64 = 200.0;
const SEG_AXIAL_KD_NS_M: f64 = 30.0;
const SEG_AXIAL_MAX_FORCE_N: f64 = 120.0;

// Safety bounds for bidirectional VBD steel-strip attachment wrenches fed back to Kamino.
const MAX_VBD_FEEDBACK_FORCE_N: f64 = 80.0;
const MAX_VBD_FEEDBACK_TORQUE_NM: f64 = 5.0;

// Closed-loop RL action/observation normalization matching `v2_rl_terrain_env.py`.
const DEFAULT_RL_ROPE_AMP_DEG: f64 = 64.0;
const DEFAULT_RL_YAW_AMP_DEG: f64 = 29.0;
const OBS_DQ_TENDON_NORM_RAD_S: f64 = 3.5;
const OBS_YAW_NORM_RAD: f64 = 29.0 * PI / 180.0;
const OBS_DYAW_NORM_RAD_S: f64 = 2.5;
const OBS_V_CMD_NORM_MPS: f64 = 0.25;
const OBS_Y_ERR_NORM_M: f64 = 0.15;

fn default_true() -> bool {
    true
}

fn default_one() -> f64 {
    1.0
}

/// Deterministic SplitMix64 PRNG for dependency-free gravel heightfield synthesis.
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Terrain material and ground-geometry presets calibrated for SerpWorm V2.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum NewtonV2TerrainPreset {
    /// Flat rigid laboratory floor.
    RigidFloor,
    /// Dry granular Drucker-Prager sand bed.
    DrySand,
    /// Cohesive wet Drucker-Prager soil bed.
    WetSoil,
    /// Low-friction soft cohesive Drucker-Prager mud bed.
    SoftMud,
    /// Compactable Stomakhin elastoplastic snow bed.
    SnowPack,
    /// Rigid inclined plane tilted by `slope_deg` (degrees, uphill along `-X`).
    InclinedRamp { slope_deg: f64 },
    /// Smooth deterministic bicubic gravel bump heightfield SDF.
    GravelHeightfield { amplitude_m: f64, seed: u64 },
    /// Straight open-ended interior-cavity circular pipe SDF running along `-X`.
    StraightPipe { radius_m: f64, length_m: f64 },
    /// Interior-cavity circular pipe SDF with a straight entry lumen transitioning into a circular bend.
    CurvedPipe {
        radius_m: f64,
        bend_radius_m: f64,
        bend_angle_deg: f64,
    },
}

impl Default for NewtonV2TerrainPreset {
    fn default() -> Self {
        Self::RigidFloor
    }
}

impl NewtonV2TerrainPreset {
    /// Unified V2 anisotropic friction coefficients `(mu_fwd, mu_lat, mu_caster)`.
    ///
    /// - `mu_fwd`: passive ratchet wheel forward rolling resistance.
    /// - `mu_lat`: passive ratchet wheel lateral keel grip.
    /// - `mu_caster`: isotropic CY-15A front omni ball caster friction.
    #[inline]
    pub fn aniso_mu(self) -> (f64, f64, f64) {
        match self {
            Self::DrySand => (0.095, 0.924, 0.015),
            Self::WetSoil => (0.130, 1.058, 0.015),
            Self::SoftMud => (0.180, 0.609, 0.015),
            Self::RigidFloor
            | Self::InclinedRamp { .. }
            | Self::StraightPipe { .. }
            | Self::CurvedPipe { .. } => (0.085, 1.045, 0.015),
            Self::SnowPack => (0.140, 0.750, 0.015),
            Self::GravelHeightfield { .. } => (0.115, 0.980, 0.015),
        }
    }

    /// MLS-MPM constitutive material for deformable terrains, or `None` for rigid/SDF surfaces.
    pub fn mpm_material(self) -> Option<MpmMaterialCfg> {
        match self {
            Self::DrySand => Some(MpmMaterialCfg::drucker_prager(2.5e5, 0.30, 34.0, 0.0)),
            Self::WetSoil => Some(
                MpmMaterialCfg::drucker_prager(1.8e5, 0.32, 28.0, 0.0).with_cohesion_pa(1500.0),
            ),
            Self::SoftMud => Some(
                MpmMaterialCfg::drucker_prager(8.0e4, 0.38, 16.0, 0.0).with_cohesion_pa(600.0),
            ),
            Self::SnowPack => Some(MpmMaterialCfg::snow(1.4e5, 0.25, 2.5e-2, 7.5e-3, 10.0)),
            Self::RigidFloor
            | Self::InclinedRamp { .. }
            | Self::GravelHeightfield { .. }
            | Self::StraightPipe { .. }
            | Self::CurvedPipe { .. } => None,
        }
    }

    /// Bulk mass density (`kg/m^3`) for deformable MPM beds, or `None` for rigid/SDF surfaces.
    pub fn mpm_density(self) -> Option<f64> {
        match self {
            Self::DrySand => Some(1600.0),
            Self::WetSoil => Some(1800.0),
            Self::SoftMud => Some(1500.0),
            Self::SnowPack => Some(400.0),
            Self::RigidFloor
            | Self::InclinedRamp { .. }
            | Self::GravelHeightfield { .. }
            | Self::StraightPipe { .. }
            | Self::CurvedPipe { .. } => None,
        }
    }

    /// Return `true` when this preset replaces the infinite ground plane with an authoritative SDF collider.
    #[inline]
    fn is_sdf_terrain(self) -> bool {
        matches!(
            self,
            Self::GravelHeightfield { .. } | Self::StraightPipe { .. } | Self::CurvedPipe { .. }
        )
    }

    /// Canonical lowercase identifier for CLI/logging serialization.
    #[inline]
    pub fn name(&self) -> &'static str {
        match self {
            Self::RigidFloor => "rigid_floor",
            Self::DrySand => "dry_sand",
            Self::WetSoil => "wet_soil",
            Self::SoftMud => "soft_mud",
            Self::SnowPack => "snow_pack",
            Self::InclinedRamp { .. } => "inclined_ramp",
            Self::GravelHeightfield { .. } => "gravel_heightfield",
            Self::StraightPipe { .. } => "straight_pipe",
            Self::CurvedPipe { .. } => "curved_pipe",
        }
    }

    /// Parse a terrain preset name case-insensitively.
    ///
    /// Supports `"rigid_floor"`, `"dry_sand"`, `"wet_soil"`, `"soft_mud"`, `"snow_pack"`,
    /// `"inclined_ramp[:deg]"`, `"gravel"` / `"gravel_heightfield[:amp]"`,
    /// `"pipe"` / `"straight_pipe[:radius]"`, and `"curved_pipe[:angle_deg]"`.
    pub fn from_name(s: &str) -> Result<Self, String> {
        let key = s.trim().to_ascii_lowercase();
        match key.as_str() {
            "rigid_floor" | "rigid" | "floor" => Ok(Self::RigidFloor),
            "dry_sand" | "sand" => Ok(Self::DrySand),
            "wet_soil" | "soil" => Ok(Self::WetSoil),
            "soft_mud" | "mud" => Ok(Self::SoftMud),
            "snow_pack" | "snow" => Ok(Self::SnowPack),
            "inclined_ramp" | "ramp" => Ok(Self::InclinedRamp {
                slope_deg: DEFAULT_RAMP_SLOPE_DEG,
            }),
            "gravel" | "gravel_heightfield" => Ok(Self::GravelHeightfield {
                amplitude_m: DEFAULT_GRAVEL_AMP_M,
                seed: DEFAULT_GRAVEL_SEED,
            }),
            "pipe" | "straight_pipe" => Ok(Self::StraightPipe {
                radius_m: DEFAULT_PIPE_RADIUS_M,
                length_m: DEFAULT_PIPE_LENGTH_M,
            }),
            "curved_pipe" => Ok(Self::CurvedPipe {
                radius_m: DEFAULT_PIPE_RADIUS_M,
                bend_radius_m: DEFAULT_CURVED_PIPE_BEND_RADIUS_M,
                bend_angle_deg: DEFAULT_CURVED_PIPE_BEND_ANGLE_DEG,
            }),
            _ => {
                for prefix in ["inclined_ramp:", "inclined_ramp_", "ramp:", "ramp_"] {
                    if let Some(rest) = key.strip_prefix(prefix) {
                        let slope_deg: f64 = rest.parse().map_err(|_| {
                            format!("invalid ramp slope in terrain preset '{s}'")
                        })?;
                        let preset = Self::InclinedRamp { slope_deg };
                        validate_terrain_preset(preset, "terrain preset")?;
                        return Ok(preset);
                    }
                }
                for prefix in ["gravel_heightfield:", "gravel_heightfield_", "gravel:", "gravel_"] {
                    if let Some(rest) = key.strip_prefix(prefix) {
                        let amplitude_m: f64 = rest.parse().map_err(|_| {
                            format!("invalid gravel amplitude in terrain preset '{s}'")
                        })?;
                        let preset = Self::GravelHeightfield {
                            amplitude_m,
                            seed: DEFAULT_GRAVEL_SEED,
                        };
                        validate_terrain_preset(preset, "terrain preset")?;
                        return Ok(preset);
                    }
                }
                for prefix in ["straight_pipe:", "straight_pipe_", "pipe:", "pipe_"] {
                    if let Some(rest) = key.strip_prefix(prefix) {
                        let radius_m: f64 = rest.parse().map_err(|_| {
                            format!("invalid pipe radius in terrain preset '{s}'")
                        })?;
                        let preset = Self::StraightPipe {
                            radius_m,
                            length_m: DEFAULT_PIPE_LENGTH_M,
                        };
                        validate_terrain_preset(preset, "terrain preset")?;
                        return Ok(preset);
                    }
                }
                for prefix in ["curved_pipe:", "curved_pipe_"] {
                    if let Some(rest) = key.strip_prefix(prefix) {
                        let bend_angle_deg: f64 = rest.parse().map_err(|_| {
                            format!("invalid curved pipe bend angle in terrain preset '{s}'")
                        })?;
                        let preset = Self::CurvedPipe {
                            radius_m: DEFAULT_PIPE_RADIUS_M,
                            bend_radius_m: DEFAULT_CURVED_PIPE_BEND_RADIUS_M,
                            bend_angle_deg,
                        };
                        validate_terrain_preset(preset, "terrain preset")?;
                        return Ok(preset);
                    }
                }
                Err(format!(
                    "unknown NewtonV2TerrainPreset '{s}' (expected rigid_floor, dry_sand, wet_soil, soft_mud, snow_pack, inclined_ramp[:deg], gravel_heightfield[:amp], straight_pipe[:radius], or curved_pipe[:angle_deg])"
                ))
            }
        }
    }
}

fn validate_terrain_preset(terrain: NewtonV2TerrainPreset, label: &str) -> Result<(), String> {
    match terrain {
        NewtonV2TerrainPreset::InclinedRamp { slope_deg } => {
            if !slope_deg.is_finite() || slope_deg.abs() > MAX_RAMP_SLOPE_DEG {
                return Err(format!(
                    "{label}: InclinedRamp slope_deg must be finite in [-{MAX_RAMP_SLOPE_DEG}, {MAX_RAMP_SLOPE_DEG}], got {slope_deg}"
                ));
            }
        }
        NewtonV2TerrainPreset::GravelHeightfield { amplitude_m, .. } => {
            if !amplitude_m.is_finite() || !(0.0..=MAX_GRAVEL_AMP_M).contains(&amplitude_m) {
                return Err(format!(
                    "{label}: GravelHeightfield amplitude_m must be finite in [0.0, {MAX_GRAVEL_AMP_M}], got {amplitude_m}"
                ));
            }
        }
        NewtonV2TerrainPreset::StraightPipe { radius_m, length_m } => {
            if !radius_m.is_finite() || radius_m < MIN_PIPE_RADIUS_M {
                return Err(format!(
                    "{label}: StraightPipe radius_m must be finite and >= {MIN_PIPE_RADIUS_M}, got {radius_m}"
                ));
            }
            if !length_m.is_finite() || length_m < MIN_PIPE_LENGTH_M {
                return Err(format!(
                    "{label}: StraightPipe length_m must be finite and >= {MIN_PIPE_LENGTH_M}, got {length_m}"
                ));
            }
        }
        NewtonV2TerrainPreset::CurvedPipe {
            radius_m,
            bend_radius_m,
            bend_angle_deg,
        } => {
            if !radius_m.is_finite() || radius_m < MIN_PIPE_RADIUS_M {
                return Err(format!(
                    "{label}: CurvedPipe radius_m must be finite and >= {MIN_PIPE_RADIUS_M}, got {radius_m}"
                ));
            }
            if !bend_radius_m.is_finite() || bend_radius_m <= radius_m {
                return Err(format!(
                    "{label}: CurvedPipe bend_radius_m ({bend_radius_m}) must be finite and > radius_m ({radius_m})"
                ));
            }
            if !bend_angle_deg.is_finite()
                || bend_angle_deg.abs() <= 0.0
                || bend_angle_deg.abs() > MAX_PIPE_BEND_ANGLE_DEG
            {
                return Err(format!(
                    "{label}: CurvedPipe bend_angle_deg must be finite, non-zero, and within [-{MAX_PIPE_BEND_ANGLE_DEG}, {MAX_PIPE_BEND_ANGLE_DEG}], got {bend_angle_deg}"
                ));
            }
        }
        NewtonV2TerrainPreset::RigidFloor
        | NewtonV2TerrainPreset::DrySand
        | NewtonV2TerrainPreset::WetSoil
        | NewtonV2TerrainPreset::SoftMud
        | NewtonV2TerrainPreset::SnowPack => {}
    }
    Ok(())
}

/// Configuration for building and stepping a native Newton v5 SerpWorm V2 rig.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct NewtonSerpWormV2Config {
    /// Ground surface material and optional inclined ramp or SDF terrain geometry.
    pub terrain: NewtonV2TerrainPreset,
    /// Number of VBD steel strips per segment (`4` or `8`).
    pub strips_per_seg: usize,
    /// Discretized vertices per VBD steel strip (`3..=9`).
    pub nodes_per_strip: usize,
    /// Enable cable-cable segment self-collision in `VbdUnifiedSolverRs`.
    pub enable_strip_self_collision: bool,
    /// Generate a deformable MLS-MPM particle bed beneath the robot when supported by `terrain`.
    pub enable_mpm_bed: bool,
    /// Background MLS-MPM grid spacing `dx` (`m`).
    pub mpm_dx: f64,
    /// Number of vertical particle layers in the MPM bed.
    pub mpm_bed_layers: usize,
    /// Horizontal footprint margin around the robot for the MPM bed (`m`).
    pub mpm_bed_pad_m: f64,
    /// Attach inner plate hull `Box` colliders cleared inside the clamp ring.
    pub include_plate_hulls: bool,
    /// Open-loop peristaltic tendon servo wave amplitude (`deg` around `90°` neutral).
    pub rope_amp_deg: f64,
    /// Open-loop peristaltic and yaw traveling-wave frequency (`Hz`).
    pub wave_freq_hz: f64,
    /// Open-loop inter-segment serpentine yaw wave amplitude (`deg`).
    pub yaw_amp_deg: f64,
    /// Uniform mass and rotational-inertia scaling factor (`> 0`).
    pub mass_scale: f64,
    /// World vertical gravity component (`m/s^2`, typically `-9.81`).
    pub gravity_z: f64,
    /// Nominal outer coupled step size (`s`).
    pub dt: f64,
    /// Feed clamped VBD steel-strip attachment reaction wrenches back into Kamino rigid plates.
    #[serde(default = "default_true")]
    pub enable_vbd_feedback: bool,
    /// Multiplicative gain applied to bidirectional VBD reaction wrenches (`>= 0`).
    #[serde(default = "default_one")]
    pub vbd_feedback_gain: f64,
    /// Enable asymmetric backward ratchet wheel friction (`mu_bwd = 0.85 * mu_lat`).
    #[serde(default = "default_true")]
    pub enable_ratchet_asymmetry: bool,
    /// Optional per-plate terrain material override (length must equal `12` when `Some`).
    #[serde(default)]
    pub plate_terrains: Option<Vec<NewtonV2TerrainPreset>>,
    /// First-order actuator lag time constant (`s`, `0.0` disables lag filtering).
    #[serde(default)]
    pub actuator_lag_tau_s: f64,
    /// Discrete ring-buffer command delay in `step_action` steps (`0` disables delay).
    #[serde(default)]
    pub actuator_delay_steps: usize,
    /// Enable head-mounted forward LiDAR heightmap sensing flag for downstream RL pipelines.
    #[serde(default)]
    pub enable_lidar: bool,
    /// Optional closed-loop RL tendon servo action scale (`deg`); `None` uses `64.0 deg`.
    #[serde(default)]
    pub rl_rope_amp_deg: Option<f64>,
    /// Optional closed-loop RL yaw action scale (`deg`); `None` uses `29.0 deg`.
    #[serde(default)]
    pub rl_yaw_amp_deg: Option<f64>,
}

impl Default for NewtonSerpWormV2Config {
    fn default() -> Self {
        Self {
            terrain: NewtonV2TerrainPreset::RigidFloor,
            strips_per_seg: 4,
            nodes_per_strip: 5,
            enable_strip_self_collision: true,
            enable_mpm_bed: true,
            mpm_dx: 0.025,
            mpm_bed_layers: 2,
            mpm_bed_pad_m: 0.12,
            include_plate_hulls: true,
            rope_amp_deg: 35.0,
            wave_freq_hz: 1.2,
            yaw_amp_deg: 12.0,
            mass_scale: 1.0,
            gravity_z: -9.81,
            dt: 0.004,
            enable_vbd_feedback: true,
            vbd_feedback_gain: 1.0,
            enable_ratchet_asymmetry: true,
            plate_terrains: None,
            actuator_lag_tau_s: 0.0,
            actuator_delay_steps: 0,
            enable_lidar: false,
            rl_rope_amp_deg: None,
            rl_yaw_amp_deg: None,
        }
    }
}

impl NewtonSerpWormV2Config {
    /// Validate all structural, terrain, actuation, and discretization parameters.
    pub fn validate(&self) -> Result<(), String> {
        validate_terrain_preset(self.terrain, "terrain")?;
        if let Some(ref pts) = self.plate_terrains {
            if pts.len() != V2_NUM_PLATES {
                return Err(format!(
                    "plate_terrains must have length {V2_NUM_PLATES}, got {}",
                    pts.len()
                ));
            }
            for (p, &pt) in pts.iter().enumerate() {
                validate_terrain_preset(pt, &format!("plate_terrains[{p}]"))?;
            }
        }
        if self.strips_per_seg != 4 && self.strips_per_seg != 8 {
            return Err(format!(
                "strips_per_seg must be 4 or 8, got {}",
                self.strips_per_seg
            ));
        }
        if !(3..=9).contains(&self.nodes_per_strip) {
            return Err(format!(
                "nodes_per_strip must be in 3..=9, got {}",
                self.nodes_per_strip
            ));
        }
        if !self.mpm_dx.is_finite() || !(0.01..=0.2).contains(&self.mpm_dx) {
            return Err(format!(
                "mpm_dx must be finite in [0.01, 0.2], got {}",
                self.mpm_dx
            ));
        }
        if self.enable_mpm_bed && self.terrain.mpm_material().is_some() {
            if self.mpm_bed_layers == 0 || self.mpm_bed_layers > 6 {
                return Err(format!(
                    "mpm_bed_layers must be in 1..=6 when MPM bed is enabled, got {}",
                    self.mpm_bed_layers
                ));
            }
            if !self.mpm_bed_pad_m.is_finite() || !(0.0..=1.0).contains(&self.mpm_bed_pad_m) {
                return Err(format!(
                    "mpm_bed_pad_m must be finite in [0.0, 1.0], got {}",
                    self.mpm_bed_pad_m
                ));
            }
        }
        if !self.rope_amp_deg.is_finite() || !(0.0..=64.0).contains(&self.rope_amp_deg) {
            return Err(format!(
                "rope_amp_deg must be finite in [0.0, 64.0], got {}",
                self.rope_amp_deg
            ));
        }
        if !self.wave_freq_hz.is_finite() || !(0.0..=20.0).contains(&self.wave_freq_hz) {
            return Err(format!(
                "wave_freq_hz must be finite in [0.0, 20.0], got {}",
                self.wave_freq_hz
            ));
        }
        if !self.yaw_amp_deg.is_finite() || !(0.0..=35.0).contains(&self.yaw_amp_deg) {
            return Err(format!(
                "yaw_amp_deg must be finite in [0.0, 35.0], got {}",
                self.yaw_amp_deg
            ));
        }
        if !self.mass_scale.is_finite() || self.mass_scale <= 0.0 {
            return Err(format!(
                "mass_scale must be finite and > 0, got {}",
                self.mass_scale
            ));
        }
        if !self.gravity_z.is_finite() || self.gravity_z > 0.0 {
            return Err(format!(
                "gravity_z must be finite and <= 0, got {}",
                self.gravity_z
            ));
        }
        if !self.dt.is_finite() || self.dt <= 0.0 {
            return Err(format!("dt must be finite and > 0, got {}", self.dt));
        }
        if !self.vbd_feedback_gain.is_finite() || self.vbd_feedback_gain < 0.0 {
            return Err(format!(
                "vbd_feedback_gain must be finite and >= 0, got {}",
                self.vbd_feedback_gain
            ));
        }
        if !self.actuator_lag_tau_s.is_finite() || self.actuator_lag_tau_s < 0.0 {
            return Err(format!(
                "actuator_lag_tau_s must be finite and >= 0, got {}",
                self.actuator_lag_tau_s
            ));
        }
        if self.actuator_delay_steps > MAX_ACTUATOR_DELAY_STEPS {
            return Err(format!(
                "actuator_delay_steps must be <= {MAX_ACTUATOR_DELAY_STEPS}, got {}",
                self.actuator_delay_steps
            ));
        }
        if let Some(ra) = self.rl_rope_amp_deg {
            if !ra.is_finite() || !(0.0..=64.0).contains(&ra) {
                return Err(format!(
                    "rl_rope_amp_deg must be finite in [0.0, 64.0], got {ra}"
                ));
            }
        }
        if let Some(ya) = self.rl_yaw_amp_deg {
            if !ya.is_finite() || !(0.0..=35.0).contains(&ya) {
                return Err(format!(
                    "rl_yaw_amp_deg must be finite in [0.0, 35.0], got {ya}"
                ));
            }
        }
        Ok(())
    }
}

/// Immutable topology summary returned by [`build_serpworm_v2_newton_model`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NewtonV2TopoSummary {
    /// Number of dynamic rigid robot plates (`12`).
    pub n_plates: usize,
    /// Total number of Kamino joints (`5` inter-segment yaw + `6` intra-segment axial bridges).
    pub n_joints: usize,
    /// Total number of VBD steel-strip cables (`6 * strips_per_seg`).
    pub n_cables: usize,
    /// Total number of discretized VBD steel-strip vertices.
    pub n_cable_verts: usize,
    /// Total number of MLS-MPM continuum particles in the terrain bed.
    pub n_mpm_particles: usize,
    /// Live total robot weight including all plates and steel strips (`N`).
    pub live_weight_n: f64,
}

/// Per-step telemetry snapshot emitted by [`NewtonSerpWormV2Rig`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NewtonV2StepTelemetry {
    /// Current simulation time (`s`).
    pub time: f64,
    /// Mass-weighted robot center-of-mass `x` coordinate (`m`).
    pub com_x: f64,
    /// Net displacement `com_x - initial_com_x` (`m`).
    pub forward_disp_m: f64,
    /// Cumulative average forward speed `forward_disp_m / time` (`m/s`, positive toward head `-X`).
    pub forward_speed_mps: f64,
    /// Instantaneous step forward speed `(prev_com_x - com_x) / dt` (`m/s`, positive toward head `-X`).
    #[serde(default)]
    pub inst_forward_speed_mps: f64,
    /// Mechanical cost of transport (`0.0` when `|forward_disp_m| < 1e-6`).
    pub cot: f64,
    /// Live total robot weight including plates and steel strips (`N`).
    pub live_weight_n: f64,
    /// Maximum positive contact penetration observed during the step (`m`).
    pub max_penetration_m: f64,
    /// Number of broadphase/narrowphase rigid contacts detected in the step.
    pub n_contacts: usize,
    /// Total MLS-MPM bed particle count.
    pub n_mpm_particles: usize,
    /// Total VBD steel-strip vertex count.
    pub n_cable_verts: usize,
    /// Peak per-tendon tension recorded during the step (`N`).
    pub max_tendon_tension_n: f64,
    /// Peak linear reaction force norm reported by the VBD steel-strip attachments (`N`).
    #[serde(default)]
    pub max_vbd_reaction_n: f64,
    /// Cumulative positive tendon chord-difference mechanical work (`J`).
    pub cum_tendon_work_j: f64,
    /// Cumulative positive yaw-motor mechanical work (`J`).
    pub cum_yaw_work_j: f64,
    /// Minimum world `z` coordinate across the 12 robot plates (`m`).
    pub min_plate_z: f64,
    /// `true` iff all rigid, cable, and MPM state buffers remain finite.
    pub is_finite: bool,
    /// Per-sub-solver diagnostics returned by [`CoupledMultiSolver::step_coupled`].
    pub solver_stats: Vec<NewtonStepStats>,
}

/// Wraps [`VbdUnifiedSolverRs`] on a zero-gravity kinematic-plate shadow model so it advances
/// steel strips (attachments, stretch, bending, twist, ground/SDF contact, self-collision) without
/// double-integrating gravity, external wrenches, or rigid-rigid contacts already solved by Kamino,
/// while publishing averaged attachment reaction wrenches for bidirectional feedback.
struct KinematicPlateVbdAdapter {
    inner: VbdUnifiedSolverRs,
    vbd_model: NewtonModel,
    zero_control: NewtonControl,
    empty_contacts: ContactsBuffer,
    shared_wrenches: Arc<Mutex<[Vec6; V2_NUM_PLATES]>>,
    prev_poses: Vec<Se3>,
}

impl KinematicPlateVbdAdapter {
    fn new(
        model: &NewtonModel,
        cfg: VbdCableConfig,
        shared_wrenches: Arc<Mutex<[Vec6; V2_NUM_PLATES]>>,
        terrain_sdf: Option<Arc<dyn SdfField>>,
    ) -> Result<Self, String> {
        let mut vbd_model = model.clone();
        vbd_model.world_gravity = vec![Vec3::ZERO; model.n_worlds()];
        // Keep all rigid plates kinematic inside VBD so Kamino retains exclusive ownership of
        // body poses, velocities, joint constraints, and anisotropic ground friction.
        for body in &mut vbd_model.bodies {
            body.is_static = true;
        }
        // Avoid double flat-ground penalty contact when VBD `enforce_ground` is active.
        if cfg.enforce_ground {
            vbd_model.colliders.clear();
        } else {
            // Retain only infinite ramp planes for cable collision so strip clamp endpoints
            // never generate spurious penalty repulsion against inner plate hull boxes.
            vbd_model
                .colliders
                .retain(|c| matches!(c.shape, NpShape::Plane { .. }));
        }
        let mut plane_counts = vec![0usize; vbd_model.n_worlds()];
        for c in &vbd_model.colliders {
            if c.world_id < plane_counts.len() {
                plane_counts[c.world_id] += 1;
            }
        }
        let mut cursor = 0usize;
        vbd_model.world_collider_ranges = plane_counts
            .into_iter()
            .map(|cnt| {
                let r = (cursor, cursor + cnt);
                cursor += cnt;
                r
            })
            .collect();
        // Strip unused joints, SDF specs (passed directly to VBD), and MPM arrays from the shadow model.
        vbd_model.joints.clear();
        vbd_model.world_joint_ranges = vec![(0, 0); vbd_model.n_worlds()];
        vbd_model.sdf_terrains.clear();
        vbd_model.mpm_clouds.clear();
        vbd_model.world_mpm_ranges = vec![(0, 0); vbd_model.n_worlds()];
        vbd_model.mpm_particle_offsets = vec![0];
        vbd_model.total_mpm_particles = 0;
        vbd_model.particle_init_pos.clear();
        vbd_model.particle_mass.clear();
        vbd_model.particle_vol.clear();
        vbd_model.particle_cloud_id.clear();
        vbd_model.particle_world_id.clear();
        vbd_model.validate()?;

        let prev_poses: Vec<Se3> = model.bodies.iter().map(|b| b.initial_pose).collect();
        let zero_control = NewtonControl::zero_for(&vbd_model);
        let mut inner = VbdUnifiedSolverRs::new(cfg);
        inner.set_terrain_sdf(terrain_sdf);
        Ok(Self {
            inner,
            vbd_model,
            zero_control,
            empty_contacts: ContactsBuffer::new(),
            shared_wrenches,
            prev_poses,
        })
    }
}

impl PhysicsSolver for KinematicPlateVbdAdapter {
    fn name(&self) -> &'static str {
        "vbd_steel_strips"
    }

    fn step(
        &mut self,
        _model: &NewtonModel,
        state_in: &NewtonState,
        state_out: &mut NewtonState,
        _control: &NewtonControl,
        _contacts: &ContactsBuffer,
        dt: f64,
    ) -> Result<NewtonStepStats, String> {
        let stats = self.inner.step_with_kinematic_poses(
            &self.vbd_model,
            state_in,
            state_out,
            &self.zero_control,
            &self.empty_contacts,
            dt,
            Some(&self.prev_poses),
        )?;
        self.prev_poses.clone_from(&state_in.body_pose);
        if let Ok(mut buf) = self.shared_wrenches.lock() {
            let ws = self.inner.last_attachment_wrenches();
            for p in 0..V2_NUM_PLATES {
                buf[p] = ws.get(PLATE_BODY_BASE + p).copied().unwrap_or(Vec6::ZERO);
            }
        }
        Ok(stats)
    }
}

/// Sanitize and bound a VBD reaction wrench before feeding it back to Kamino.
#[inline]
fn clamp_vbd_wrench(w: Vec6) -> Vec6 {
    if !w.0.iter().all(|v| v.is_finite()) {
        return Vec6::ZERO;
    }
    let mut f = w.lin();
    let mut tau = w.ang();
    let fnrm = f.norm();
    if fnrm > MAX_VBD_FEEDBACK_FORCE_N {
        f = f * (MAX_VBD_FEEDBACK_FORCE_N / fnrm);
    }
    let tnrm = tau.norm();
    if tnrm > MAX_VBD_FEEDBACK_TORQUE_NM {
        tau = tau * (MAX_VBD_FEEDBACK_TORQUE_NM / tnrm);
    }
    make_vec6(f, tau)
}

/// Neutral-referenced eccentric crank take-up chord length (`m`).
#[inline]
fn crank_takeup_raw(servo_rad: f64, horn_r: f64, guide_d: f64) -> f64 {
    (guide_d * guide_d + horn_r * horn_r - 2.0 * guide_d * horn_r * servo_rad.cos())
        .max(0.0)
        .sqrt()
}

/// Relative crank retraction from `pi/2` neutral (`0.0` bit-exactly when `servo_rad == pi/2`).
#[inline]
fn crank_takeup_rel(servo_rad: f64, horn_r: f64, guide_d: f64) -> f64 {
    crank_takeup_raw(servo_rad, horn_r, guide_d) - crank_takeup_raw(0.5 * PI, horn_r, guide_d)
}

#[inline]
fn ramp_normal_and_rot(terrain: NewtonV2TerrainPreset) -> (Vec3, Quat) {
    match terrain {
        NewtonV2TerrainPreset::InclinedRamp { slope_deg } => {
            let th = slope_deg.to_radians();
            // Uphill along `-X` (head direction) when `slope_deg > 0`: z = -tan(th) * x.
            let n_g = Vec3::new(th.sin(), 0.0, th.cos()).normalized();
            let q = Quat::from_two_unit_vectors(Vec3::EZ, n_g);
            (n_g, q)
        }
        _ => (Vec3::EZ, Quat::IDENTITY),
    }
}

#[inline]
fn compute_initial_z0(cfg: &NewtonSerpWormV2Config, topo: &SerpWormV2Topology) -> f64 {
    let base_z0 = (-topo.manifest.wheel_bot_z_rel_plate_m)
        .max(-topo.manifest.front_caster_bot_z_rel_plate_m);
    match cfg.terrain {
        // Seat cleanly above the tallest gravel crest (including modest bicubic overshoot).
        NewtonV2TerrainPreset::GravelHeightfield { amplitude_m, .. } => {
            base_z0 + amplitude_m * 1.05 + 0.002
        }
        // Seat wheels/casters ~4 mm inside top of deformable MPM bed so active grid nodes intersect them.
        NewtonV2TerrainPreset::DrySand
        | NewtonV2TerrainPreset::WetSoil
        | NewtonV2TerrainPreset::SoftMud
        | NewtonV2TerrainPreset::SnowPack
            if cfg.enable_mpm_bed =>
        {
            let bed_top_z = (cfg.mpm_bed_layers as f64) * 0.5 * cfg.mpm_dx;
            base_z0 + (bed_top_z - 0.004).max(0.0)
        }
        _ => base_z0,
    }
}

fn build_terrain_sdf_spec(terrain: NewtonV2TerrainPreset) -> Option<PipelineSdfSpec> {
    match terrain {
        NewtonV2TerrainPreset::GravelHeightfield { amplitude_m, seed } => {
            let nx = GRAVEL_NX;
            let ny = GRAVEL_NY;
            let [x0, x1] = GRAVEL_X_RANGE;
            let [y0, y1] = GRAVEL_Y_RANGE;
            let mut rng = SplitMix64::new(seed);
            let mut heights = vec![0.0_f64; nx * ny];
            if amplitude_m > 0.0 {
                // Smooth deterministic rocky gravel bump superposition (Gaussian pebbles + low harmonics).
                let n_bumps = 48usize;
                let mut bumps = Vec::with_capacity(n_bumps);
                for _ in 0..n_bumps {
                    let bx = x0 + (x1 - x0) * rng.next_f64();
                    let by = y0 + (y1 - y0) * rng.next_f64();
                    let sigma = 0.055 + 0.095 * rng.next_f64();
                    let weight = 0.35 + 0.65 * rng.next_f64();
                    bumps.push((bx, by, 1.0 / (2.0 * sigma * sigma), weight));
                }
                let n_waves = 6usize;
                let mut waves = Vec::with_capacity(n_waves);
                for _ in 0..n_waves {
                    let kx = (rng.next_f64() * 2.0 - 1.0) * 14.0;
                    let ky = (rng.next_f64() * 2.0 - 1.0) * 14.0;
                    let phase = rng.next_f64() * 2.0 * PI;
                    let w = 0.08 + 0.12 * rng.next_f64();
                    waves.push((kx, ky, phase, w));
                }
                let mut h_min = f64::INFINITY;
                let mut h_max = f64::NEG_INFINITY;
                for ix in 0..nx {
                    let x = x0 + (x1 - x0) * (ix as f64) / ((nx - 1) as f64);
                    for iy in 0..ny {
                        let y = y0 + (y1 - y0) * (iy as f64) / ((ny - 1) as f64);
                        let mut h = 0.0;
                        for &(bx, by, inv2s2, w) in &bumps {
                            let dx = x - bx;
                            let dy = y - by;
                            let arg = (dx * dx + dy * dy) * inv2s2;
                            if arg < 16.0 {
                                h += w * (-arg).exp();
                            }
                        }
                        for &(kx, ky, phase, w) in &waves {
                            h += w * (kx * x + ky * y + phase).sin();
                        }
                        heights[ix * ny + iy] = h;
                        h_min = h_min.min(h);
                        h_max = h_max.max(h);
                    }
                }
                let span = h_max - h_min;
                if span > 1e-12 {
                    let scale = amplitude_m / span;
                    for h in &mut heights {
                        *h = (*h - h_min) * scale;
                    }
                } else {
                    heights.fill(0.0);
                }
            }
            Some(PipelineSdfSpec::Heightfield {
                nx,
                ny,
                x_range: GRAVEL_X_RANGE,
                y_range: GRAVEL_Y_RANGE,
                z_offset: 0.0,
                heights,
                bicubic: true,
            })
        }
        NewtonV2TerrainPreset::StraightPipe { radius_m, length_m } => {
            // Centerline at z = radius_m places the pipe invert at z = 0.0 so wheels seat with zero drop.
            let z_pipe = radius_m;
            let x_end = PIPE_ENTRY_X_M - length_m;
            let control_points: Vec<Vec3> = (0..4)
                .map(|i| {
                    let u = (i as f64) / 3.0;
                    Vec3::new(PIPE_ENTRY_X_M + (x_end - PIPE_ENTRY_X_M) * u, 0.0, z_pipe)
                })
                .collect();
            Some(PipelineSdfSpec::SplinePipe {
                control_points,
                radius: radius_m,
                radius_end: None,
                interior_cavity: true,
                samples: 32,
            })
        }
        NewtonV2TerrainPreset::CurvedPipe {
            radius_m,
            bend_radius_m,
            bend_angle_deg,
        } => {
            let z_pipe = radius_m;
            let straight_xs = [0.25, -0.10, -0.45, -0.80, -1.10, CURVED_PIPE_STRAIGHT_END_X_M];
            let mut control_points: Vec<Vec3> = straight_xs
                .iter()
                .map(|&x| Vec3::new(x, 0.0, z_pipe))
                .collect();
            let angle_rad = bend_angle_deg.to_radians();
            let abs_ang = angle_rad.abs();
            let sign = if angle_rad < 0.0 { -1.0 } else { 1.0 };
            let n_arc = ((abs_ang * bend_radius_m) / 0.20)
                .ceil()
                .clamp(4.0, 24.0) as usize;
            for k in 1..=n_arc {
                let th = abs_ang * (k as f64) / (n_arc as f64);
                control_points.push(Vec3::new(
                    CURVED_PIPE_STRAIGHT_END_X_M - bend_radius_m * th.sin(),
                    sign * bend_radius_m * (1.0 - th.cos()),
                    z_pipe,
                ));
            }
            Some(PipelineSdfSpec::SplinePipe {
                control_points,
                radius: radius_m,
                radius_end: None,
                interior_cavity: true,
                samples: 48,
            })
        }
        _ => None,
    }
}

fn live_weight_from_model(model: &NewtonModel, gravity_z: f64) -> f64 {
    let m_bodies: f64 = model
        .bodies
        .iter()
        .filter(|b| !b.is_static)
        .map(|b| b.mass)
        .sum();
    let m_cables: f64 = model.cable_vertex_mass.iter().sum();
    (m_bodies + m_cables) * gravity_z.abs()
}

fn compute_com_x(model: &NewtonModel, state: &NewtonState) -> f64 {
    let mut sum_mx = 0.0;
    let mut sum_m = 0.0;
    for (bi, body) in model.bodies.iter().enumerate() {
        if !body.is_static {
            sum_mx += body.mass * state.body_pose[bi].pos.x();
            sum_m += body.mass;
        }
    }
    for (vi, &m) in model.cable_vertex_mass.iter().enumerate() {
        sum_mx += m * state.cable_pos[vi].x();
        sum_m += m;
    }
    if sum_m > 0.0 {
        sum_mx / sum_m
    } else {
        0.0
    }
}

fn compute_com_y(model: &NewtonModel, state: &NewtonState) -> f64 {
    let mut sum_my = 0.0;
    let mut sum_m = 0.0;
    for (bi, body) in model.bodies.iter().enumerate() {
        if !body.is_static {
            sum_my += body.mass * state.body_pose[bi].pos.y();
            sum_m += body.mass;
        }
    }
    for (vi, &m) in model.cable_vertex_mass.iter().enumerate() {
        sum_my += m * state.cable_pos[vi].y();
        sum_m += m;
    }
    if sum_m > 0.0 {
        sum_my / sum_m
    } else {
        0.0
    }
}

fn default_contact_solref() -> [f64; 2] {
    [0.02, 1.0]
}

fn default_contact_solimp() -> [f64; 5] {
    [0.9, 0.95, 0.001, 0.5, 2.0]
}

fn make_wheel_material(
    mu_fwd: f64,
    mu_lat: f64,
    enable_ratchet_asymmetry: bool,
) -> PipelineMaterial {
    let mu_bwd = if enable_ratchet_asymmetry {
        0.85 * mu_lat
    } else {
        mu_fwd
    };
    PipelineMaterial {
        mu_fwd: mu_fwd * mu_fwd,
        mu_bwd: Some(mu_bwd * mu_bwd),
        mu_lat: mu_lat * mu_lat,
        mu_torsion: 0.01 * 0.01,
        restitution: 0.0,
        solref: default_contact_solref(),
        solimp: default_contact_solimp(),
    }
}

fn build_coupled_solver(
    cfg: &NewtonSerpWormV2Config,
    model: &NewtonModel,
    shared_wrenches: Arc<Mutex<[Vec6; V2_NUM_PLATES]>>,
    terrain_sdf: Option<Arc<dyn SdfField>>,
) -> Result<(CoupledMultiSolver, Option<ImplicitMpmSolverRs>), String> {
    // Each explicit tendon sub-tick runs 1 Kamino substep + 1 VBD substep (keeping total 4 substeps
    // per 4 ms macro step while ensuring omega_n * dt_tick << 2.0 explicit tendon stability).
    let kamino = KaminoSolverRs::new(KaminoConfig {
        substeps: 1,
        max_iters: 80,
        rho: 1e-2,
        alpha_overrelax: 1.6,
        tol_primal: 1e-6,
        tol_dual: 1e-6,
        erp: 0.25,
        cfm: 1e-6,
        adaptive_rho: true,
        use_gyroscopic: true,
        enable_torsional_friction: true,
        use_material_solref: true,
        warm_start: true,
    });

    let enforce_flat_ground =
        !matches!(cfg.terrain, NewtonV2TerrainPreset::InclinedRamp { .. })
            && !cfg.terrain.is_sdf_terrain();
    let vbd_adapter = KinematicPlateVbdAdapter::new(
        model,
        VbdCableConfig {
            substeps: 1,
            vbd_iters: 20,
            chebyshev_rho: 0.7,
            contact_k: 1.0e4,
            contact_c: 20.0,
            contact_mu: 0.5,
            self_collision: cfg.enable_strip_self_collision,
            ground_z: 0.0,
            enable_twist: true,
            enforce_ground: enforce_flat_ground,
            max_speed: 50.0,
            attach_k: 2.0e4,
        },
        shared_wrenches,
        terrain_sdf,
    )?;

    let mpm_solver = if model.total_mpm_particles > 0 {
        let (mu_fwd, mu_lat, _) = cfg.terrain.aniso_mu();
        Some(ImplicitMpmSolverRs::new(ImplicitMpmConfig {
            dx: cfg.mpm_dx,
            substeps: 1,
            newton_iters: 2,
            pcg_iters: 16,
            pcg_tol: 1e-5,
            damping: 1.0,
            ground_z: 0.0,
            ground_mu: 0.6,
            rigid_mu: 0.5 * (mu_fwd + mu_lat),
            max_active_nodes: 250_000,
            enforce_ground: true,
            advance_rigid_poses: false,
        }))
    } else {
        None
    };

    Ok((
        CoupledMultiSolver::new(
            model.build_collision_pipeline(0.15),
            vec![Box::new(kamino), Box::new(vbd_adapter)],
        ),
        mpm_solver,
    ))
}

/// Build an immutable, validated single-world [`NewtonModel`] for SerpWorm V2.
pub fn build_serpworm_v2_newton_model(
    cfg: &NewtonSerpWormV2Config,
) -> Result<(NewtonModel, NewtonV2TopoSummary), String> {
    cfg.validate()?;
    let topo = SerpWormV2Topology::load_or_default(None, cfg.dt)
        .map_err(|e| format!("failed to load SerpWorm V2 topology: {e}"))?;

    let mut builder = NewtonModelBuilder::new();
    let world_id = builder.add_world(Vec3::new(0.0, 0.0, cfg.gravity_z));

    let (mu_fwd, mu_lat, mu_caster_base) = cfg.terrain.aniso_mu();
    // Always use unit-friction ground identity so `combine_material_params` (`sqrt(a * b)`)
    // recovers each collider's exact calibrated friction without leaking wheel ratchet onto hulls.
    let mat_ground = builder.add_material(PipelineMaterial {
        mu_fwd: 1.0,
        mu_bwd: Some(1.0),
        mu_lat: 1.0,
        mu_torsion: 1.0,
        restitution: 0.0,
        solref: default_contact_solref(),
        solimp: default_contact_solimp(),
    });
    let mut mat_wheels = [0usize; V2_NUM_PLATES];
    for p in 0..V2_NUM_PLATES {
        let (pf, pl, _) = if let Some(ref pts) = cfg.plate_terrains {
            pts[p].aniso_mu()
        } else {
            (mu_fwd, mu_lat, mu_caster_base)
        };
        mat_wheels[p] =
            builder.add_material(make_wheel_material(pf, pl, cfg.enable_ratchet_asymmetry));
    }
    let caster_mu = if let Some(ref pts) = cfg.plate_terrains {
        pts[11].aniso_mu().2
    } else {
        mu_caster_base
    };
    let mat_caster = builder.add_material(PipelineMaterial {
        mu_fwd: caster_mu * caster_mu,
        mu_bwd: Some(caster_mu * caster_mu),
        mu_lat: caster_mu * caster_mu,
        mu_torsion: 0.005 * 0.005,
        restitution: 0.0,
        solref: default_contact_solref(),
        solimp: default_contact_solimp(),
    });
    let mat_hull = builder.add_material(PipelineMaterial {
        mu_fwd: 0.45 * 0.45,
        mu_bwd: Some(0.45 * 0.45),
        mu_lat: 0.45 * 0.45,
        mu_torsion: 0.01 * 0.01,
        restitution: 0.0,
        solref: default_contact_solref(),
        solimp: default_contact_solimp(),
    });

    // Static ground / ramp / SDF terrain anchor at body index 0.
    let ground_body = builder.add_body(NewtonBodySpec {
        world_id,
        name: "ground".to_string(),
        mass: 0.0,
        i_body: [0.0; 3],
        initial_pose: Se3::IDENTITY,
        is_static: true,
        ..NewtonBodySpec::default()
    });
    debug_assert_eq!(ground_body, GROUND_BODY_ID);

    // Exact spacings and ground-seated plate elevation so lowest wheel/caster bottom clears terrain.
    let intra_spacing_m = topo.params.intra_plate_offset_m + topo.params.strip_chord_m;
    let inter_gap_m = topo.params.inter_gap_m;
    let module_pitch_m = intra_spacing_m + inter_gap_m;
    let z0 = compute_initial_z0(cfg, &topo);

    let (n_g, q_ramp) = ramp_normal_and_rot(cfg.terrain);
    if let Some(spec) = build_terrain_sdf_spec(cfg.terrain) {
        builder.add_sdf_terrain(PipelineSdfCollider {
            world_id,
            body_id: ground_body,
            material_id: mat_ground,
            margin: 0.002,
            spec,
        });
    } else {
        builder.add_collider(PipelineCollider {
            body_id: ground_body,
            world_id,
            shape: NpShape::plane(n_g, 0.0),
            local_pose: Se3::IDENTITY,
            material_id: mat_ground,
            is_static: true,
            margin: 0.002,
            friction_axis_local: None,
            ..PipelineCollider::default()
        });
    }

    let mut plate_pos_flat = [Vec3::ZERO; V2_NUM_PLATES];
    let mut plate_bodies = [0usize; V2_NUM_PLATES];
    for p in 0..V2_NUM_PLATES {
        let seg = p / 2;
        let j = p % 2;
        let pos_flat = Vec3::new(
            -(seg as f64) * module_pitch_m - (j as f64) * intra_spacing_m,
            0.0,
            z0,
        );
        plate_pos_flat[p] = pos_flat;
        let m_p = topo.hw.plate_masses[p] * cfg.mass_scale;
        let com_off = Vec3::from(topo.plate_com_offsets[p]);
        // Body frame is placed directly at the CAD CoM so inertia is unshifted central principal inertia.
        let i_body = [0.0016 * m_p, 0.0009 * m_p, 0.0009 * m_p];
        let bid = builder.add_body(NewtonBodySpec {
            world_id,
            name: format!("plate_{p}"),
            mass: m_p,
            i_body,
            initial_pose: Se3::new(q_ramp.rotate(pos_flat + com_off), q_ramp),
            linear_damping: 0.05,
            angular_damping: 0.05,
            ..NewtonBodySpec::default()
        });
        debug_assert_eq!(bid, PLATE_BODY_BASE + p);
        plate_bodies[p] = bid;
    }

    // Real passive ratchet wheel cylinders on p = 0,2,4,6,8,10 (local cylinder Z rotated to +Y).
    // Local `-EX` points forward toward head plate p=11, aligning exact asymmetric (mu_fwd, mu_bwd, mu_lat).
    let q_wheel = Quat::from_axis_angle(Vec3::EX, 0.5 * PI);
    for p in 0..11 {
        if topo.has_wheel[p] == 0 {
            continue;
        }
        let com_off = Vec3::from(topo.plate_com_offsets[p]);
        for side in 0..2 {
            builder.add_collider(PipelineCollider {
                body_id: plate_bodies[p],
                world_id,
                shape: NpShape::cylinder(topo.hw.wheel_radius, WHEEL_HALF_WIDTH_M),
                local_pose: Se3::new(Vec3::from(topo.mounts[p][side]) - com_off, q_wheel),
                material_id: mat_wheels[p],
                is_static: false,
                margin: 0.002,
                friction_axis_local: Some(Vec3::new(-1.0, 0.0, 0.0)),
                ..PipelineCollider::default()
            });
        }
    }

    // Front twin CY-15A omni ball casters on head plate p = 11 with exact isotropic mu_caster
    // (no body-wide PairOverride so head hull keeps its own isotropic 0.45 friction).
    let com_off_11 = Vec3::from(topo.plate_com_offsets[11]);
    for side in 0..2 {
        builder.add_collider(PipelineCollider {
            body_id: plate_bodies[11],
            world_id,
            shape: NpShape::sphere(topo.manifest.front_caster_radius_m),
            local_pose: Se3::new(Vec3::from(topo.mounts[11][side]) - com_off_11, Quat::IDENTITY),
            material_id: mat_caster,
            is_static: false,
            margin: 0.002,
            friction_axis_local: None,
            ..PipelineCollider::default()
        });
    }

    // Optional inner plate hull Box colliders, sized strictly inside the r=48.5 mm clamp ring.
    if cfg.include_plate_hulls {
        for p in 0..V2_NUM_PLATES {
            let com_off = Vec3::from(topo.plate_com_offsets[p]);
            let (half_extents, center) = if p == 0 {
                (Vec3::new(0.026, 0.036, 0.040), Vec3::new(0.035, 0.0, -0.010))
            } else if p == 11 {
                (
                    Vec3::new(0.050, 0.036, 0.042),
                    Vec3::new(-0.088, 0.0, -0.010),
                )
            } else {
                (Vec3::new(0.009, 0.028, 0.032), Vec3::new(0.0, 0.0, -0.008))
            };
            builder.add_collider(PipelineCollider {
                body_id: plate_bodies[p],
                world_id,
                shape: NpShape::box_shape(half_extents),
                local_pose: Se3::new(center - com_off, Quat::IDENTITY),
                material_id: mat_hull,
                is_static: false,
                margin: 0.002,
                friction_axis_local: None,
                ..PipelineCollider::default()
            });
        }
    }

    // Exclude all adjacent plate pairs from internal hull/wheel self-collisions.
    for p in 0..(V2_NUM_PLATES - 1) {
        builder.add_exclude_pair(plate_bodies[p] as u32, plate_bodies[p + 1] as u32);
    }

    // 5 Kamino inter-segment Revolute yaw joints: (1,2), (3,4), (5,6), (7,8), (9,10).
    let yaw_lim = topo.hw.yaw_hard_limit_deg.to_radians();
    for k in 0..N_YAW_JOINTS {
        let pa = 2 * k + 1;
        let pb = 2 * k + 2;
        let com_a = Vec3::from(topo.plate_com_offsets[pa]);
        let com_b = Vec3::from(topo.plate_com_offsets[pb]);
        builder.add_joint(NewtonJointSpec {
            world_id,
            name: format!("yaw_{k}"),
            kind: NewtonJointKind::Revolute,
            body_a: plate_bodies[pa],
            body_b: Some(plate_bodies[pb]),
            local_anchor_a: Vec3::new(-0.5 * inter_gap_m, 0.0, 0.0) - com_a,
            local_anchor_b: Vec3::new(0.5 * inter_gap_m, 0.0, 0.0) - com_b,
            local_axis_a: Vec3::EZ,
            local_axis_b: Vec3::EZ,
            local_rot_a: Quat::IDENTITY,
            local_rot_b: Quat::IDENTITY,
            limit_lower: Some(-yaw_lim),
            limit_upper: Some(yaw_lim),
            motor_kp: topo.hw.yaw_kp,
            motor_kd: topo.hw.yaw_kd,
            motor_max_force: topo.hw.yaw_torque_limit,
            erp: 0.25,
            cfm: 1e-6,
            ..NewtonJointSpec::default()
        });
    }

    // 6 intra-segment compliant Prismatic axial bridges representing lateral/pitch/roll cage
    // guidance and compression stops while VBD strips supply nonlinear arch elasticity when enabled.
    let seg_axial_kp = if cfg.enable_vbd_feedback {
        SEG_AXIAL_KP_N_M_VBD_FB
    } else {
        SEG_AXIAL_KP_N_M_OPEN
    };
    for seg in 0..V2_NUM_SEGMENTS {
        let pa = 2 * seg;
        let pb = 2 * seg + 1;
        let com_a = Vec3::from(topo.plate_com_offsets[pa]);
        let com_b = Vec3::from(topo.plate_com_offsets[pb]);
        builder.add_joint(NewtonJointSpec {
            world_id,
            name: format!("seg_axial_{seg}"),
            kind: NewtonJointKind::Prismatic,
            body_a: plate_bodies[pa],
            body_b: Some(plate_bodies[pb]),
            local_anchor_a: Vec3::new(-0.5 * intra_spacing_m, 0.0, 0.0) - com_a,
            local_anchor_b: Vec3::new(0.5 * intra_spacing_m, 0.0, 0.0) - com_b,
            local_axis_a: Vec3::EX,
            local_axis_b: Vec3::EX,
            local_rot_a: Quat::IDENTITY,
            local_rot_b: Quat::IDENTITY,
            limit_lower: Some(SEG_AXIAL_LIMIT_EXTEND_M),
            limit_upper: Some(SEG_AXIAL_LIMIT_COMPRESS_M),
            motor_kp: seg_axial_kp * cfg.mass_scale,
            motor_kd: SEG_AXIAL_KD_NS_M * cfg.mass_scale,
            motor_max_force: SEG_AXIAL_MAX_FORCE_N * cfg.mass_scale,
            erp: 0.25,
            cfm: 1e-6,
            ..NewtonJointSpec::default()
        });
    }

    // Intra-segment arched VBD steel strips with zero-preload signed rest curvature, true axial EA,
    // and exact flat-strip equivalent bending EI via `bending_stiffness_scale`.
    let strip_indices: &[usize] = if cfg.strips_per_seg == 8 {
        &[0, 1, 2, 3, 4, 5, 6, 7]
    } else {
        &[0, 2, 4, 6]
    };
    let strip_mult = 8.0 / (cfg.strips_per_seg as f64);
    let w_eff = topo.params.strip_width_m * strip_mult;
    let t_strip = topo.params.strip_thickness_m;
    let area_eff = w_eff * t_strip;
    let eq_radius = (area_eff / PI).sqrt();
    let i_strip = w_eff * t_strip * t_strip * t_strip / 12.0;
    let i_circle = PI * eq_radius.powi(4) * 0.25;
    let e_steel = topo.params.youngs_modulus_pa;
    // Cap VBD axial stretch modulus to avoid Gauss-Seidel membrane locking (<0.17% axial strain at 30 N)
    // while keeping EI = e_axial_vbd * i_circle * bend_scale == exact steel e_steel * i_strip.
    let e_axial_vbd = e_steel.min(2.0e9);
    let bend_scale = (e_steel * i_strip) / (e_axial_vbd * i_circle);
    let g_axial_vbd = e_axial_vbd / (2.0 * (1.0 + topo.params.poisson_ratio));
    let bow = topo.params.stress_free_bow_m;
    let n_nodes = cfg.nodes_per_strip;

    for seg in 0..V2_NUM_SEGMENTS {
        let pa = 2 * seg;
        let pb = 2 * seg + 1;
        let p_front = plate_pos_flat[pa];
        let p_back = plate_pos_flat[pb];
        let com_a = Vec3::from(topo.plate_com_offsets[pa]);
        let com_b = Vec3::from(topo.plate_com_offsets[pb]);
        for &si in strip_indices {
            let f0 = Vec3::from(topo.params.front_clamp_hole_pairs_m[si][0]);
            let f1 = Vec3::from(topo.params.front_clamp_hole_pairs_m[si][1]);
            let b0 = Vec3::from(topo.params.back_clamp_hole_pairs_m[si][0]);
            let b1 = Vec3::from(topo.params.back_clamp_hole_pairs_m[si][1]);
            let front = (f0 + f1) * 0.5;
            let back = (b0 + b1) * 0.5;
            let a_pt = p_front + front;
            let b_pt = p_back + back;
            let radial = Vec3::new(0.0, front.y(), front.z()).normalized();

            let mut vertices = Vec::with_capacity(n_nodes);
            for j in 0..n_nodes {
                let u = (j as f64) / ((n_nodes - 1) as f64);
                let pt_flat = a_pt + (b_pt - a_pt) * u + radial * (4.0 * bow * u * (1.0 - u));
                vertices.push(q_ramp.rotate(pt_flat));
            }
            builder.add_cable(NewtonCableSpec {
                world_id,
                name: format!("seg{seg}_strip{si}"),
                vertices,
                radius: eq_radius,
                density: topo.params.steel_density_kg_m3 * cfg.mass_scale,
                youngs_modulus: e_axial_vbd * cfg.mass_scale,
                shear_modulus: g_axial_vbd * cfg.mass_scale,
                damping: 4.0,
                pinned_vertices: Vec::new(),
                body_attachments: vec![
                    (0, plate_bodies[pa], front - com_a),
                    (n_nodes - 1, plate_bodies[pb], back - com_b),
                ],
                rest_curvature: true,
                bending_stiffness_scale: Some(bend_scale),
            });
        }
    }

    // Optional compact MLS-MPM deformable terrain bed seated cleanly above z = 0.0.
    if cfg.enable_mpm_bed {
        if let (Some(material), Some(density)) =
            (cfg.terrain.mpm_material(), cfg.terrain.mpm_density())
        {
            let x_min = plate_pos_flat[11].x() - 0.145 - cfg.mpm_bed_pad_m;
            let x_max = plate_pos_flat[0].x() + 0.070 + cfg.mpm_bed_pad_m;
            let y_min = -0.068 - cfg.mpm_bed_pad_m;
            let y_max = 0.068 + cfg.mpm_bed_pad_m;
            let p_xy = cfg.mpm_dx;
            let dz = 0.5 * cfg.mpm_dx;
            let nx = ((x_max - x_min) / p_xy).floor().max(0.0) as usize + 1;
            let ny = ((y_max - y_min) / p_xy).floor().max(0.0) as usize + 1;
            let nz = cfg.mpm_bed_layers;
            let total = nx
                .checked_mul(ny)
                .and_then(|v| v.checked_mul(nz))
                .ok_or_else(|| "MPM bed particle count overflow".to_string())?;
            if total > MAX_MPM_BED_PARTICLES {
                return Err(format!(
                    "MPM bed particle count {total} exceeds MAX_MPM_BED_PARTICLES ({MAX_MPM_BED_PARTICLES}); increase mpm_dx or reduce mpm_bed_layers/pad"
                ));
            }
            let vol = p_xy * p_xy * dz;
            let mut positions = Vec::with_capacity(total);
            let volumes = vec![vol; total];
            for iz in 0..nz {
                let z = (iz as f64 + 0.5) * dz;
                for iy in 0..ny {
                    let y = y_min + (iy as f64) * p_xy;
                    for ix in 0..nx {
                        let x = x_min + (ix as f64) * p_xy;
                        positions.push(Vec3::new(x, y, z));
                    }
                }
            }
            builder.add_mpm_cloud(NewtonMpmCloudSpec {
                world_id,
                name: format!("bed_{}", cfg.terrain.name()),
                positions,
                volumes,
                density,
                material,
            });
        }
    }

    let model = builder.finalize()?;
    let live_weight_n = live_weight_from_model(&model, cfg.gravity_z);
    let summary = NewtonV2TopoSummary {
        n_plates: V2_NUM_PLATES,
        n_joints: model.joints.len(),
        n_cables: model.cables.len(),
        n_cable_verts: model.total_cable_vertices,
        n_mpm_particles: model.total_mpm_particles,
        live_weight_n,
    };
    Ok((model, summary))
}

/// Live coupled FlexGraph-Newton v5 simulation rig for SerpWorm V2.
pub struct NewtonSerpWormV2Rig {
    /// Active rig configuration.
    pub cfg: NewtonSerpWormV2Config,
    /// Immutable validated multi-world model (world 0).
    pub model: NewtonModel,
    /// Primary simulation state buffer (authoritative output after each step).
    pub state_0: NewtonState,
    /// Secondary scratch state buffer used for zero-allocation double-buffering.
    pub state_1: NewtonState,
    /// Sequential coupled orchestrator (`Kamino` + `VBD`).
    pub coupled: CoupledMultiSolver,
    /// Static topology counts and live weight summary.
    pub summary: NewtonV2TopoSummary,

    mpm_solver: Option<ImplicitMpmSolverRs>,
    init_state: NewtonState,
    control: NewtonControl,
    shared_vbd_wrenches: Arc<Mutex<[Vec6; V2_NUM_PLATES]>>,
    prev_vbd_wrenches: [Vec6; V2_NUM_PLATES],
    last_max_vbd_reaction_n: f64,
    terrain_sdf: Option<Arc<dyn SdfField>>,

    prev_servo_rad: [f64; N_SERVOS],
    target_servo_rad: [f64; N_SERVOS],
    prev_servo_vel_rad_s: [f64; N_SERVOS],
    prev_yaw_rad: [f64; N_YAW_JOINTS],
    prev_yaw_vel_rad_s: [f64; N_YAW_JOINTS],
    prev_act_17d: [f64; 17],
    filtered_act_17d: [f64; 17],
    act_delay_buf: VecDeque<[f64; 17]>,

    last_max_tendon_tension_n: f64,
    cum_tendon_work_j: f64,
    cum_yaw_work_j: f64,
    initial_com_x: f64,

    // Cached V2 tendon/actuator geometry from `SerpWormV2Topology`.
    anchors: [[f64; 3]; 4],
    guides: [[f64; 3]; 4],
    plate_com_offsets: [[f64; 3]; V2_NUM_PLATES],
    rest_tendon_len: [[f64; 4]; V2_NUM_SEGMENTS],
    horn_r: f64,
    guide_d: f64,
    slack_m: f64,
    k_ten: f64,
    c_ten: f64,
    servo_torque_limit: f64,
    servo_speed_limit: f64,
    servo_min_deg: f64,
    servo_max_deg: f64,
    yaw_kp: f64,
    yaw_kd: f64,
    yaw_torque_limit: f64,
    yaw_hard_limit_deg: f64,
    wheel_bot_z_rel_plate_m: f64,
}

impl NewtonSerpWormV2Rig {
    /// Build the model, allocate double-buffered states, and initialize the coupled Newton v5 solvers.
    pub fn new(cfg: NewtonSerpWormV2Config) -> Result<Self, String> {
        let (model, summary) = build_serpworm_v2_newton_model(&cfg)?;
        let topo = SerpWormV2Topology::load_or_default(None, cfg.dt)
            .map_err(|e| format!("failed to load SerpWorm V2 topology: {e}"))?;

        let state_0 = NewtonState::allocate_for(&model);
        let init_state = state_0.clone();
        let state_1 = NewtonState::allocate_for(&model);
        let control = NewtonControl::zero_for(&model);
        let initial_com_x = compute_com_x(&model, &state_0);

        let mut rest_tendon_len = [[0.0_f64; 4]; V2_NUM_SEGMENTS];
        for seg in 0..V2_NUM_SEGMENTS {
            let pa = PLATE_BODY_BASE + 2 * seg;
            let pb = PLATE_BODY_BASE + 2 * seg + 1;
            let com_a = Vec3::from(topo.plate_com_offsets[2 * seg]);
            let com_b = Vec3::from(topo.plate_com_offsets[2 * seg + 1]);
            for ti in 0..4 {
                let p_a =
                    state_0.body_pose[pa].transform_point(Vec3::from(topo.anchors[ti]) - com_a);
                let p_b =
                    state_0.body_pose[pb].transform_point(Vec3::from(topo.guides[ti]) - com_b);
                rest_tendon_len[seg][ti] = (p_b - p_a).norm();
            }
        }

        let terrain_sdf = match model.sdf_terrains.first() {
            Some(spec) => Some(spec.to_sdf()?),
            None => None,
        };
        let shared_vbd_wrenches = Arc::new(Mutex::new([Vec6::ZERO; V2_NUM_PLATES]));
        let (coupled, mpm_solver) = build_coupled_solver(
            &cfg,
            &model,
            Arc::clone(&shared_vbd_wrenches),
            terrain_sdf.clone(),
        )?;

        let mut act_delay_buf = VecDeque::with_capacity(cfg.actuator_delay_steps + 1);
        act_delay_buf.resize(cfg.actuator_delay_steps, [0.0; 17]);

        Ok(Self {
            cfg,
            model,
            state_0,
            state_1,
            coupled,
            summary,
            mpm_solver,
            init_state,
            control,
            shared_vbd_wrenches,
            prev_vbd_wrenches: [Vec6::ZERO; V2_NUM_PLATES],
            last_max_vbd_reaction_n: 0.0,
            terrain_sdf,
            prev_servo_rad: [0.5 * PI; N_SERVOS],
            target_servo_rad: [0.5 * PI; N_SERVOS],
            prev_servo_vel_rad_s: [0.0; N_SERVOS],
            prev_yaw_rad: [0.0; N_YAW_JOINTS],
            prev_yaw_vel_rad_s: [0.0; N_YAW_JOINTS],
            prev_act_17d: [0.0; 17],
            filtered_act_17d: [0.0; 17],
            act_delay_buf,
            last_max_tendon_tension_n: 0.0,
            cum_tendon_work_j: 0.0,
            cum_yaw_work_j: 0.0,
            initial_com_x,
            anchors: topo.anchors,
            guides: topo.guides,
            plate_com_offsets: topo.plate_com_offsets,
            rest_tendon_len,
            horn_r: topo.hw.horn_r,
            guide_d: topo.hw.guide_d,
            slack_m: topo.hw.slack_m,
            k_ten: topo.hw.k_ten,
            c_ten: topo.hw.c_ten,
            servo_torque_limit: topo.hw.servo_torque_limit,
            servo_speed_limit: topo.hw.servo_speed_limit,
            servo_min_deg: topo.hw.servo_min_deg,
            servo_max_deg: topo.hw.servo_max_deg,
            yaw_kp: topo.hw.yaw_kp,
            yaw_kd: topo.hw.yaw_kd,
            yaw_torque_limit: topo.hw.yaw_torque_limit,
            yaw_hard_limit_deg: topo.hw.yaw_hard_limit_deg,
            wheel_bot_z_rel_plate_m: topo.manifest.wheel_bot_z_rel_plate_m,
        })
    }

    /// Reset simulation state, actuator filters/delay buffers, VBD feedback history, and solvers
    /// back to the initial rest pose saved at construction.
    pub fn reset(&mut self) {
        self.state_0.copy_from(&self.init_state);
        self.state_1.copy_from(&self.init_state);
        self.control.joint_target_pos.fill(0.0);
        self.control.joint_target_vel.fill(0.0);
        self.control.joint_torque_ff.fill(0.0);
        self.control.body_wrench_ext.fill(Vec6::ZERO);
        self.prev_vbd_wrenches = [Vec6::ZERO; V2_NUM_PLATES];
        if let Ok(mut buf) = self.shared_vbd_wrenches.lock() {
            *buf = [Vec6::ZERO; V2_NUM_PLATES];
        }
        self.last_max_vbd_reaction_n = 0.0;
        self.prev_servo_rad = [0.5 * PI; N_SERVOS];
        self.target_servo_rad = [0.5 * PI; N_SERVOS];
        self.prev_servo_vel_rad_s = [0.0; N_SERVOS];
        self.prev_yaw_rad = [0.0; N_YAW_JOINTS];
        self.prev_yaw_vel_rad_s = [0.0; N_YAW_JOINTS];
        self.prev_act_17d = [0.0; 17];
        self.filtered_act_17d = [0.0; 17];
        self.act_delay_buf.clear();
        self.act_delay_buf
            .resize(self.cfg.actuator_delay_steps, [0.0; 17]);
        self.last_max_tendon_tension_n = 0.0;
        self.cum_tendon_work_j = 0.0;
        self.cum_yaw_work_j = 0.0;
        self.initial_com_x = compute_com_x(&self.model, &self.state_0);
        let (coupled, mpm_solver) = build_coupled_solver(
            &self.cfg,
            &self.model,
            Arc::clone(&self.shared_vbd_wrenches),
            self.terrain_sdf.clone(),
        )
        .expect("rebuild validated coupled solver on reset");
        self.coupled = coupled;
        self.mpm_solver = mpm_solver;
    }

    fn read_yaw_angles(&self) -> [f64; N_YAW_JOINTS] {
        let mut out = [0.0_f64; N_YAW_JOINTS];
        for k in 0..N_YAW_JOINTS {
            let pa = PLATE_BODY_BASE + 2 * k + 1;
            let pb = PLATE_BODY_BASE + 2 * k + 2;
            let q_a = self.state_0.body_pose[pa].rot.normalized();
            let q_b = self.state_0.body_pose[pb].rot.normalized();
            let axis_w = q_a.rotate(Vec3::EZ).normalized_or(Vec3::EZ);
            let q_rel = q_b.mul(q_a.conj()).canonical();
            out[k] = 2.0 * axis_w.dot(q_rel.vec()).atan2(q_rel.w());
        }
        out
    }

    fn apply_actuation_and_step(
        &mut self,
        servo_rad_12: &[f64; N_SERVOS],
        yaw_target_5: &[f64; N_YAW_JOINTS],
        dt: f64,
    ) -> Result<NewtonV2StepTelemetry, String> {
        let t_start = self.state_0.time;
        let step_start = self.state_0.step_count;
        let prev_com_x = compute_com_x(&self.model, &self.state_0);
        let yaw_before = self.read_yaw_angles();
        let sv_start = self.prev_servo_rad;

        // Sub-tick explicit tendon actuation at <= 1 ms so omega_n * dt_tick << 2.0.
        let n_ticks = ((dt / 0.001).ceil() as usize).clamp(1, 8);
        let dt_tick = dt / (n_ticks as f64);
        let t_cap_per_tendon = self.servo_torque_limit / (2.0 * self.horn_r.max(1e-6));

        let mut step_max_tension = 0.0_f64;
        let mut max_vbd_f = 0.0_f64;
        let mut last_solver_stats = Vec::new();
        let mut max_penetration_m = 0.0_f64;
        let mut sv_prev_tick = sv_start;

        for tick in 0..n_ticks {
            let alpha = ((tick + 1) as f64) / (n_ticks as f64);
            self.control.joint_target_pos.fill(0.0);
            self.control.joint_target_vel.fill(0.0);
            self.control.joint_torque_ff.fill(0.0);
            self.control.body_wrench_ext.fill(Vec6::ZERO);

            // Apply clamped bidirectional reaction wrenches from the previous VBD sub-tick.
            if self.cfg.enable_vbd_feedback && self.cfg.vbd_feedback_gain > 0.0 {
                let gain = self.cfg.vbd_feedback_gain;
                for p in 0..V2_NUM_PLATES {
                    let w_fb = clamp_vbd_wrench(self.prev_vbd_wrenches[p] * gain);
                    self.control.body_wrench_ext[PLATE_BODY_BASE + p] += w_fb;
                }
            }

            // Peristaltic tendon forces across 6 segments (2 servos/segment, 4 tendons/segment).
            for seg in 0..V2_NUM_SEGMENTS {
                let pa = PLATE_BODY_BASE + 2 * seg;
                let pb = PLATE_BODY_BASE + 2 * seg + 1;
                let com_a = Vec3::from(self.plate_com_offsets[2 * seg]);
                let com_b = Vec3::from(self.plate_com_offsets[2 * seg + 1]);
                let pose_a = self.state_0.body_pose[pa];
                let pose_b = self.state_0.body_pose[pb];
                let vel_a = self.state_0.body_vel[pa];
                let vel_b = self.state_0.body_vel[pb];

                let mut f_sum_a = Vec3::ZERO;
                let mut tau_sum_a = Vec3::ZERO;
                let mut f_sum_b = Vec3::ZERO;
                let mut tau_sum_b = Vec3::ZERO;

                for side in 0..2 {
                    let s_idx = 2 * seg + side;
                    let sv_old = sv_prev_tick[s_idx];
                    let sv_rad = if sv_start[s_idx] == servo_rad_12[s_idx] {
                        sv_start[s_idx]
                    } else {
                        sv_start[s_idx] + (servo_rad_12[s_idx] - sv_start[s_idx]) * alpha
                    };
                    let takeup_old = crank_takeup_rel(sv_old, self.horn_r, self.guide_d);
                    let takeup_new = crank_takeup_rel(sv_rad, self.horn_r, self.guide_d);
                    let d_takeup = (takeup_new.max(0.0) - takeup_old.max(0.0)).max(0.0);
                    sv_prev_tick[s_idx] = sv_rad;

                    for off in 0..2 {
                        let ti = 2 * side + off;
                        let p_a = pose_a.transform_point(Vec3::from(self.anchors[ti]) - com_a);
                        let p_b = pose_b.transform_point(Vec3::from(self.guides[ti]) - com_b);
                        let d_vec = p_b - p_a;
                        let dist = d_vec.norm();
                        if dist <= 1e-9 {
                            continue;
                        }
                        let dir = d_vec / dist;
                        let r_a = p_a - pose_a.pos;
                        let r_b = p_b - pose_b.pos;
                        let v_a = vel_a.lin() + vel_a.ang().cross(r_a);
                        let v_b = vel_b.lin() + vel_b.ang().cross(r_b);
                        let v_rel = (v_b - v_a).dot(dir);

                        let stretch_raw = (dist - self.rest_tendon_len[seg][ti]) + takeup_new;
                        let passive_slack = self.slack_m.abs().max(2.0e-3);
                        let stretch = if takeup_new <= 0.0 {
                            (stretch_raw - passive_slack).max(0.0)
                        } else {
                            stretch_raw
                        };
                        // Slack neutral tendons produce zero spring/damper force; over-extension passively catches.
                        if takeup_new <= 0.0 && stretch <= 0.0 {
                            continue;
                        }
                        let tension = (self.k_ten * stretch + self.c_ten * v_rel)
                            .clamp(0.0, t_cap_per_tendon);
                        if tension <= 0.0 {
                            continue;
                        }
                        step_max_tension = step_max_tension.max(tension);
                        self.cum_tendon_work_j += tension * d_takeup;

                        // Strictly equal-and-opposite internal tendon force/moment pair.
                        let f_on_a = dir * tension;
                        f_sum_a += f_on_a;
                        tau_sum_a += r_a.cross(f_on_a);
                        f_sum_b -= f_on_a;
                        tau_sum_b += r_b.cross(-f_on_a);
                    }
                }

                self.control.body_wrench_ext[pa] += make_vec6(f_sum_a, tau_sum_a);
                self.control.body_wrench_ext[pb] += make_vec6(f_sum_b, tau_sum_b);
            }

            // Inter-segment serpentine yaw targets on the 5 Revolute joints.
            for k in 0..N_YAW_JOINTS {
                self.control.joint_target_pos[k] = yaw_target_5[k];
            }

            let stats_tick = self.coupled.step_coupled(
                &self.model,
                &mut self.state_0,
                &mut self.state_1,
                &self.control,
                dt_tick,
            )?;
            max_penetration_m = stats_tick
                .iter()
                .map(|s| s.max_penetration)
                .fold(
                    max_penetration_m.max(self.coupled.contacts.max_penetration()),
                    f64::max,
                );
            last_solver_stats = stats_tick;

            if let Ok(buf) = self.shared_vbd_wrenches.lock() {
                for p in 0..V2_NUM_PLATES {
                    self.prev_vbd_wrenches[p] = self.prev_vbd_wrenches[p] * 0.5 + buf[p] * 0.5;
                }
            }
            for w in &self.prev_vbd_wrenches {
                let f_norm = w.lin().norm();
                if f_norm.is_finite() {
                    max_vbd_f = max_vbd_f.max(f_norm);
                }
            }
        }

        // Update servo kinematics once per macro step.
        for s_idx in 0..N_SERVOS {
            self.prev_servo_vel_rad_s[s_idx] = (servo_rad_12[s_idx] - sv_start[s_idx]) / dt;
            self.prev_servo_rad[s_idx] = servo_rad_12[s_idx];
        }
        self.last_max_tendon_tension_n = step_max_tension;
        self.last_max_vbd_reaction_n = max_vbd_f;

        // Run optional implicit MPM continuum terrain bed coupling once per macro step.
        if let Some(ref mut mpm) = self.mpm_solver {
            self.state_1.copy_from(&self.state_0);
            let mpm_stats = mpm.step(
                &self.model,
                &self.state_0,
                &mut self.state_1,
                &self.control,
                &self.coupled.contacts,
                dt,
            )?;
            self.state_0.swap(&mut self.state_1);
            max_penetration_m = max_penetration_m.max(mpm_stats.max_penetration);
            last_solver_stats.push(mpm_stats);
        }

        // Guarantee exact single macro-step clock advance.
        self.state_0.time = t_start + dt;
        self.state_0.step_count = step_start + 1;

        // Refresh yaw angles, velocities, and work from post-step state (same frame as head IMU).
        let yaw_after = self.read_yaw_angles();
        for k in 0..N_YAW_JOINTS {
            let yaw_now = yaw_after[k];
            let d_yaw = yaw_now - yaw_before[k];
            let d_yaw_dt = d_yaw / dt;
            let tau_est = (self.yaw_kp * (yaw_target_5[k] - yaw_now) - self.yaw_kd * d_yaw_dt)
                .clamp(-self.yaw_torque_limit, self.yaw_torque_limit);
            self.cum_yaw_work_j += (tau_est * d_yaw).max(0.0);
            self.prev_yaw_vel_rad_s[k] = d_yaw_dt;
            self.prev_yaw_rad[k] = yaw_now;
        }

        let com_x = compute_com_x(&self.model, &self.state_0);
        // Forward locomotion is along `-X` (head plate p=11 direction).
        let forward_disp_m = self.initial_com_x - com_x;
        let forward_speed_mps = forward_disp_m / self.state_0.time.max(1e-9);
        let inst_forward_speed_mps = (prev_com_x - com_x) / dt;
        let total_work = self.cum_tendon_work_j + self.cum_yaw_work_j;
        let cot = if forward_disp_m.abs() < 1e-6 || self.summary.live_weight_n <= 0.0 {
            0.0
        } else {
            total_work / (self.summary.live_weight_n * forward_disp_m.abs())
        };
        let min_plate_z = (PLATE_BODY_BASE..(PLATE_BODY_BASE + V2_NUM_PLATES))
            .map(|bi| self.state_0.body_pose[bi].pos.z())
            .fold(f64::INFINITY, f64::min);
        let max_penetration_m = max_penetration_m.max(0.0);
        let n_contacts = self.coupled.contacts.contacts.len();
        let is_finite = self.state_0.is_finite()
            && com_x.is_finite()
            && cot.is_finite()
            && min_plate_z.is_finite()
            && max_vbd_f.is_finite();

        Ok(NewtonV2StepTelemetry {
            time: self.state_0.time,
            com_x,
            forward_disp_m,
            forward_speed_mps,
            inst_forward_speed_mps,
            cot,
            live_weight_n: self.summary.live_weight_n,
            max_penetration_m,
            n_contacts,
            n_mpm_particles: self.summary.n_mpm_particles,
            n_cable_verts: self.summary.n_cable_verts,
            max_tendon_tension_n: self.last_max_tendon_tension_n,
            max_vbd_reaction_n: max_vbd_f,
            cum_tendon_work_j: self.cum_tendon_work_j,
            cum_yaw_work_j: self.cum_yaw_work_j,
            min_plate_z,
            is_finite,
            solver_stats: last_solver_stats,
        })
    }

    /// Advance the coupled simulation by one open-loop traveling-wave step of duration `dt`.
    pub fn step_open_loop(&mut self, dt: f64) -> Result<NewtonV2StepTelemetry, String> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(format!("step_open_loop requires finite dt > 0, got {dt}"));
        }

        let t_next = self.state_0.time + dt;
        let omega = 2.0 * PI * self.cfg.wave_freq_hz;
        let eff_rope_amp = if self.cfg.rope_amp_deg > 0.0 {
            self.cfg.rope_amp_deg
        } else {
            DEFAULT_RL_ROPE_AMP_DEG
        };
        let eff_yaw_amp = if self.cfg.yaw_amp_deg > 0.0 {
            self.cfg.yaw_amp_deg
        } else {
            DEFAULT_RL_YAW_AMP_DEG
        };

        let max_dtheta = self.servo_speed_limit * dt;
        let mut servo_rad_12 = [0.5 * PI; N_SERVOS];
        for seg in 0..V2_NUM_SEGMENTS {
            let phase = omega * t_next - (seg as f64) * (2.0 * PI / (V2_NUM_SEGMENTS as f64));
            let sv_deg = (90.0 + self.cfg.rope_amp_deg * phase.sin())
                .clamp(self.servo_min_deg, self.servo_max_deg);
            let sv_des = if sv_deg == 90.0 {
                0.5 * PI
            } else {
                sv_deg.to_radians()
            };
            for side in 0..2 {
                let s_idx = 2 * seg + side;
                let prev = self.prev_servo_rad[s_idx];
                servo_rad_12[s_idx] = if sv_des == prev {
                    prev
                } else {
                    prev + (sv_des - prev).clamp(-max_dtheta, max_dtheta)
                };
                self.prev_act_17d[s_idx] = if sv_deg == 90.0 {
                    0.0
                } else {
                    ((sv_deg - 90.0) / eff_rope_amp).clamp(-1.0, 1.0)
                };
            }
        }
        self.target_servo_rad = servo_rad_12;

        let yaw_amp_rad = self.cfg.yaw_amp_deg.to_radians();
        let mut yaw_target_5 = [0.0_f64; N_YAW_JOINTS];
        for k in 0..N_YAW_JOINTS {
            let phase = omega * t_next - (k as f64) * (2.0 * PI / (N_YAW_JOINTS as f64));
            let yt = yaw_amp_rad * phase.sin();
            yaw_target_5[k] = yt;
            self.prev_act_17d[N_SERVOS + k] = (yt / eff_yaw_amp.to_radians()).clamp(-1.0, 1.0);
        }

        self.apply_actuation_and_step(&servo_rad_12, &yaw_target_5, dt)
    }

    /// Advance the coupled simulation by one closed-loop RL action step of duration `dt`.
    ///
    /// - `action_17d[0..12]` in `[-1, 1]`: tendon servo commands (`0.0` maps bit-exactly to `90°`).
    /// - `action_17d[12..17]` in `[-1, 1]`: inter-segment yaw commands (`0.0` maps to `0.0 rad`).
    /// Applies optional ring-buffer delay (`actuator_delay_steps`) and first-order lag (`actuator_lag_tau_s`).
    pub fn step_action(
        &mut self,
        action_17d: &[f64; 17],
        dt: f64,
    ) -> Result<NewtonV2StepTelemetry, String> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(format!("step_action requires finite dt > 0, got {dt}"));
        }

        let mut raw_act = [0.0_f64; 17];
        for i in 0..17 {
            raw_act[i] = if action_17d[i].is_finite() {
                action_17d[i].clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }

        let delayed_act = if self.cfg.actuator_delay_steps == 0 {
            self.act_delay_buf.clear();
            raw_act
        } else {
            self.act_delay_buf.push_back(raw_act);
            let mut out = [0.0_f64; 17];
            while self.act_delay_buf.len() > self.cfg.actuator_delay_steps {
                if let Some(front) = self.act_delay_buf.pop_front() {
                    out = front;
                }
            }
            out
        };

        let act_eff = if self.cfg.actuator_lag_tau_s > 0.0 {
            let alpha = dt / (self.cfg.actuator_lag_tau_s + dt);
            for i in 0..17 {
                self.filtered_act_17d[i] += alpha * (delayed_act[i] - self.filtered_act_17d[i]);
            }
            self.filtered_act_17d
        } else {
            self.filtered_act_17d = delayed_act;
            delayed_act
        };

        let eff_rope_amp = self.cfg.rl_rope_amp_deg.unwrap_or(DEFAULT_RL_ROPE_AMP_DEG);
        let eff_yaw_amp = self.cfg.rl_yaw_amp_deg.unwrap_or(DEFAULT_RL_YAW_AMP_DEG);
        let max_dtheta = self.servo_speed_limit * dt;

        let mut servo_rad_12 = [0.5 * PI; N_SERVOS];
        for s in 0..N_SERVOS {
            self.target_servo_rad[s] = if raw_act[s] == 0.0 {
                0.5 * PI
            } else {
                (90.0 + eff_rope_amp * raw_act[s])
                    .clamp(self.servo_min_deg, self.servo_max_deg)
                    .to_radians()
            };
            let sv_des = if act_eff[s] == 0.0 {
                0.5 * PI
            } else {
                (90.0 + eff_rope_amp * act_eff[s])
                    .clamp(self.servo_min_deg, self.servo_max_deg)
                    .to_radians()
            };
            let prev = self.prev_servo_rad[s];
            servo_rad_12[s] = if sv_des == prev {
                prev
            } else {
                prev + (sv_des - prev).clamp(-max_dtheta, max_dtheta)
            };
        }

        let mut yaw_target_5 = [0.0_f64; N_YAW_JOINTS];
        for k in 0..N_YAW_JOINTS {
            yaw_target_5[k] = (eff_yaw_amp * act_eff[N_SERVOS + k])
                .clamp(-self.yaw_hard_limit_deg, self.yaw_hard_limit_deg)
                .to_radians();
        }

        self.prev_act_17d = raw_act;
        self.apply_actuation_and_step(&servo_rad_12, &yaw_target_5, dt)
    }

    /// Extract the 71D proprioceptive observation matching `v2_rl_terrain_env.py`:
    /// - `0..12`: normalized tendon servo positions `(prev_servo_rad - pi/2) / 0.6`
    /// - `12..24`: normalized tendon servo velocities `(rad/s / 3.5).clamp(-3, 3)`
    /// - `24..36`: tendon tracking error `(target_servo_rad - prev_servo_rad) / 0.6`
    /// - `36..41`: 5 inter-segment yaw angles (`rad`)
    /// - `41..46`: 5 inter-segment yaw angular velocities (`rad/s`)
    /// - `46..49`: head body-frame gyroscope (`rad/s`)
    /// - `49..52`: head body-frame projected gravity vector
    /// - `52..64`: previous tendon actions (12)
    /// - `64..69`: previous yaw actions (5)
    /// - `69..71`: `[v_cmd, y_err]`
    pub fn observation_71d(&self, v_cmd: f64, y_err: f64) -> [f64; 71] {
        let mut obs = [0.0_f64; 71];
        let ten_span = (self.servo_max_deg - 90.0)
            .max(90.0 - self.servo_min_deg)
            .to_radians()
            .max(1e-6);
        for i in 0..N_SERVOS {
            obs[i] = ((self.prev_servo_rad[i] - 0.5 * PI) / ten_span).clamp(-2.0, 2.0);
            obs[12 + i] = (self.prev_servo_vel_rad_s[i] / OBS_DQ_TENDON_NORM_RAD_S).clamp(-3.0, 3.0);
            obs[24 + i] =
                ((self.target_servo_rad[i] - self.prev_servo_rad[i]) / ten_span).clamp(-2.0, 2.0);
            obs[52 + i] = self.prev_act_17d[i];
        }
        for k in 0..N_YAW_JOINTS {
            obs[36 + k] = (self.prev_yaw_rad[k] / OBS_YAW_NORM_RAD).clamp(-2.0, 2.0);
            obs[41 + k] = (self.prev_yaw_vel_rad_s[k] / OBS_DYAW_NORM_RAD_S).clamp(-3.0, 3.0);
            obs[64 + k] = self.prev_act_17d[N_SERVOS + k];
        }
        let head_idx = PLATE_BODY_BASE + 11;
        let q_head = self.state_0.body_pose[head_idx].rot.normalized();
        let head_gyro = q_head.inv_rotate(self.state_0.body_vel[head_idx].ang());
        let head_proj_g = q_head.inv_rotate(Vec3::new(0.0, 0.0, -1.0));
        obs[46] = head_gyro.x();
        obs[47] = head_gyro.y();
        obs[48] = head_gyro.z();
        obs[49] = head_proj_g.x();
        obs[50] = head_proj_g.y();
        obs[51] = head_proj_g.z();
        obs[69] = (v_cmd / OBS_V_CMD_NORM_MPS).clamp(-2.0, 2.0);
        obs[70] = (y_err / OBS_Y_ERR_NORM_M).clamp(-2.0, 2.0);
        for v in &mut obs {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        obs
    }

    /// Sample the noiseless `12 x 8` (`96`-float) head-yaw-aligned forward LiDAR elevation grid.
    ///
    /// Queries the authoritative SDF directly on `GravelHeightfield`, `StraightPipe`, and
    /// `CurvedPipe` (casting rays from `head_pos.z()` inside the pipe lumen for interior cavities),
    /// or evaluates exact analytical plane elevation on flat/MPM/ramp presets.
    pub fn sample_lidar_heightmap(&self) -> Vec<f64> {
        let head_com_pose = self.state_0.body_pose[PLATE_BODY_BASE + 11];
        let head_origin =
            head_com_pose.transform_point(-Vec3::from(self.plate_com_offsets[11]));
        let mut cfg = LidarHeightmapCfg {
            wheel_bot_z_rel_plate_m: self.wheel_bot_z_rel_plate_m,
            range_noise_std: 0.0,
            dropout_prob_far: 0.0,
            ..LidarHeightmapCfg::default()
        };
        if let Some(ref sdf) = self.terrain_sdf {
            if matches!(
                self.cfg.terrain,
                NewtonV2TerrainPreset::StraightPipe { .. }
                    | NewtonV2TerrainPreset::CurvedPipe { .. }
            ) {
                cfg.ray_start_z = 0.0;
            }
            return sample_lidar_heightmap_from_sdf(
                &cfg,
                head_origin,
                head_com_pose.rot,
                sdf.as_ref(),
                &SdfRaycastCfg::default(),
            );
        }

        let (n_g, _) = ramp_normal_and_rot(self.cfg.terrain);
        let slope_x = if n_g.z().abs() > 1e-9 {
            -n_g.x() / n_g.z()
        } else {
            0.0
        };
        let slope_y = if n_g.z().abs() > 1e-9 {
            -n_g.y() / n_g.z()
        } else {
            0.0
        };
        let ground_geom = [
            if slope_x.is_finite() { slope_x } else { 0.0 },
            if slope_y.is_finite() { slope_y } else { 0.0 },
            0.0,
            0.0,
            0.0,
        ];
        sample_lidar_heightmap(
            &cfg,
            head_origin,
            head_com_pose.rot,
            &ground_geom,
            &[0.0; 16],
            None,
            false,
            0,
        )
    }

    /// Zero-copy slice of all body `SE(3)` poses (`ground` at index `0`, plates at `1..=12`).
    #[inline]
    pub fn body_poses_slice(&self) -> &[Se3] {
        &self.state_0.body_pose
    }

    /// Zero-copy slice of all body world-frame spatial twists `[v; omega]`.
    #[inline]
    pub fn body_vels_slice(&self) -> &[Vec6] {
        &self.state_0.body_vel
    }

    /// Zero-copy slice of all VBD steel-strip vertex world positions.
    #[inline]
    pub fn cable_pos_slice(&self) -> &[Vec3] {
        &self.state_0.cable_pos
    }

    /// Zero-copy slice of all MLS-MPM continuum particle world positions.
    #[inline]
    pub fn particle_pos_slice(&self) -> &[Vec3] {
        &self.state_0.particle_pos
    }

    /// Peak linear reaction force norm reported by the VBD steel-strip attachments on the last step (`N`).
    #[inline]
    pub fn last_max_vbd_reaction_n(&self) -> f64 {
        self.last_max_vbd_reaction_n
    }

    /// Execute `steps` consecutive open-loop coupled steps and return the final telemetry snapshot.
    pub fn run_steps(&mut self, steps: usize, dt: f64) -> Result<NewtonV2StepTelemetry, String> {
        if steps == 0 {
            return Err("run_steps requires steps >= 1".to_string());
        }
        let mut last = None;
        for _ in 0..steps {
            last = Some(self.step_open_loop(dt)?);
        }
        last.ok_or_else(|| "run_steps produced no telemetry".to_string())
    }
}

/// Vectorized Rayon-parallel pool of heterogeneous SerpWorm V2 Newton v5 RL environments.
pub struct NewtonV2BatchEnv {
    rigs: Vec<NewtonSerpWormV2Rig>,
}

fn step_batch_one(
    rig: &mut NewtonSerpWormV2Rig,
    action: &[f64; 17],
    dt: f64,
    v_cmd: f64,
    obs_slot: &mut [f64; 71],
    rew_slot: &mut f64,
    done_slot: &mut bool,
    tele_slot: Option<&mut [f64; 8]>,
) -> Result<(), String> {
    let work_before = rig.cum_tendon_work_j + rig.cum_yaw_work_j;
    let tele = rig.step_action(action, dt)?;
    let step_work = (rig.cum_tendon_work_j + rig.cum_yaw_work_j - work_before).max(0.0);
    let step_disp = tele.inst_forward_speed_mps * dt;
    let step_cot = if tele.live_weight_n > 0.0 {
        (step_work / (tele.live_weight_n * step_disp.abs().max(1e-3))).min(50.0)
    } else {
        0.0
    };
    let y_err = -compute_com_y(&rig.model, &rig.state_0);
    *obs_slot = rig.observation_71d(v_cmd, y_err);
    let raw_rew = tele.inst_forward_speed_mps
        - 0.5 * (tele.inst_forward_speed_mps - v_cmd).abs()
        - 0.05 * step_cot
        - 0.2 * tele.max_penetration_m
        - 0.5 * y_err.abs();
    *rew_slot = if raw_rew.is_finite() {
        raw_rew.clamp(-100.0, 100.0)
    } else {
        -10.0
    };
    *done_slot = !tele.is_finite || tele.min_plate_z < -0.15;
    if let Some(t) = tele_slot {
        *t = [
            tele.time,
            tele.com_x,
            tele.forward_disp_m,
            tele.forward_speed_mps,
            tele.cot,
            tele.max_penetration_m,
            tele.max_tendon_tension_n,
            tele.min_plate_z,
        ];
    }
    Ok(())
}

impl NewtonV2BatchEnv {
    /// Construct a batch environment containing one independent rig per configuration.
    pub fn new(configs: Vec<NewtonSerpWormV2Config>) -> Result<Self, String> {
        let rigs = configs
            .into_par_iter()
            .map(NewtonSerpWormV2Rig::new)
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self { rigs })
    }

    /// Number of parallel environments in this batch pool.
    #[inline]
    pub fn n_envs(&self) -> usize {
        self.rigs.len()
    }

    /// Immutable reference to environment `env_idx`, if in bounds.
    #[inline]
    pub fn rig(&self, env_idx: usize) -> Option<&NewtonSerpWormV2Rig> {
        self.rigs.get(env_idx)
    }

    /// Reset all environments where `mask[i]` is `true` concurrently via Rayon.
    pub fn reset_mask(&mut self, mask: &[bool]) -> Result<(), String> {
        if mask.len() != self.rigs.len() {
            return Err(format!(
                "reset_mask len {} != n_envs {}",
                mask.len(),
                self.rigs.len()
            ));
        }
        self.rigs
            .par_iter_mut()
            .zip(mask.par_iter())
            .for_each(|(rig, &do_reset)| {
                if do_reset {
                    rig.reset();
                }
            });
        Ok(())
    }

    /// Populate `obs_out` with live normalized 71D observations across all environments.
    pub fn observe_into(&self, v_cmd: f64, obs_out: &mut [[f64; 71]]) -> Result<(), String> {
        if !v_cmd.is_finite() {
            return Err(format!("observe_into requires finite v_cmd, got {v_cmd}"));
        }
        if obs_out.len() != self.rigs.len() {
            return Err(format!(
                "observe_into len {} != n_envs {}",
                obs_out.len(),
                self.rigs.len()
            ));
        }
        self.rigs
            .par_iter()
            .zip(obs_out.par_iter_mut())
            .for_each(|(rig, slot)| {
                let y_err = -compute_com_y(&rig.model, &rig.state_0);
                *slot = rig.observation_71d(v_cmd, y_err);
            });
        Ok(())
    }

    /// Step all environments concurrently with `actions_17d` and populate flat output buffers.
    ///
    /// `tele_out`, when provided, packs:
    /// `[time, com_x, forward_disp_m, forward_speed_mps, cot, max_penetration_m, max_tendon_tension_n, min_plate_z]`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_into(
        &mut self,
        actions_17d: &[[f64; 17]],
        dt: f64,
        v_cmd: f64,
        obs_out: &mut [[f64; 71]],
        rew_out: &mut [f64],
        done_out: &mut [bool],
        tele_out: Option<&mut [[f64; 8]]>,
    ) -> Result<(), String> {
        let n = self.rigs.len();
        if !dt.is_finite() || dt <= 0.0 {
            return Err(format!("step_batch_into requires finite dt > 0, got {dt}"));
        }
        if !v_cmd.is_finite() {
            return Err(format!("step_batch_into requires finite v_cmd, got {v_cmd}"));
        }
        if actions_17d.len() != n
            || obs_out.len() != n
            || rew_out.len() != n
            || done_out.len() != n
        {
            return Err(format!(
                "step_batch_into slice length mismatch for n_envs={n}"
            ));
        }
        if let Some(tele_slice) = tele_out {
            if tele_slice.len() != n {
                return Err(format!(
                    "step_batch_into tele_out len {} != n_envs {n}",
                    tele_slice.len()
                ));
            }
            self.rigs
                .par_iter_mut()
                .zip(actions_17d.par_iter())
                .zip(obs_out.par_iter_mut())
                .zip(rew_out.par_iter_mut())
                .zip(done_out.par_iter_mut())
                .zip(tele_slice.par_iter_mut())
                .try_for_each(|(((((rig, act), obs), rew), done), tele)| {
                    step_batch_one(rig, act, dt, v_cmd, obs, rew, done, Some(tele))
                })
        } else {
            self.rigs
                .par_iter_mut()
                .zip(actions_17d.par_iter())
                .zip(obs_out.par_iter_mut())
                .zip(rew_out.par_iter_mut())
                .zip(done_out.par_iter_mut())
                .try_for_each(|((((rig, act), obs), rew), done)| {
                    step_batch_one(rig, act, dt, v_cmd, obs, rew, done, None)
                })
        }
    }

    /// Copy render buffers for environment `env_idx` into caller-provided slices when non-empty.
    ///
    /// Layouts:
    /// - `poses_out`: `n_bodies * 7` (`[px, py, pz, qx, qy, qz, qw]`)
    /// - `cable_out`: `n_cable_verts * 3` (`[x, y, z]`)
    /// - `particles_out`: `n_particles * 3` (`[x, y, z]`)
    pub fn copy_render_state(
        &self,
        env_idx: usize,
        poses_out: &mut [f64],
        cable_out: &mut [f64],
        particles_out: &mut [f64],
    ) -> Result<(), String> {
        let rig = self
            .rigs
            .get(env_idx)
            .ok_or_else(|| format!("env_idx {env_idx} out of range (n_envs={})", self.rigs.len()))?;
        if !poses_out.is_empty() {
            let need = rig.state_0.body_pose.len() * 7;
            if poses_out.len() < need {
                return Err(format!("poses_out len {} < required {need}", poses_out.len()));
            }
            for (i, pose) in rig.state_0.body_pose.iter().enumerate() {
                let base = i * 7;
                poses_out[base] = pose.pos.x();
                poses_out[base + 1] = pose.pos.y();
                poses_out[base + 2] = pose.pos.z();
                poses_out[base + 3] = pose.rot.0[0];
                poses_out[base + 4] = pose.rot.0[1];
                poses_out[base + 5] = pose.rot.0[2];
                poses_out[base + 6] = pose.rot.0[3];
            }
        }
        if !cable_out.is_empty() {
            let need = rig.state_0.cable_pos.len() * 3;
            if cable_out.len() < need {
                return Err(format!("cable_out len {} < required {need}", cable_out.len()));
            }
            for (i, p) in rig.state_0.cable_pos.iter().enumerate() {
                let base = i * 3;
                cable_out[base] = p.x();
                cable_out[base + 1] = p.y();
                cable_out[base + 2] = p.z();
            }
        }
        if !particles_out.is_empty() {
            let need = rig.state_0.particle_pos.len() * 3;
            if particles_out.len() < need {
                return Err(format!(
                    "particles_out len {} < required {need}",
                    particles_out.len()
                ));
            }
            for (i, p) in rig.state_0.particle_pos.iter().enumerate() {
                let base = i * 3;
                particles_out[base] = p.x();
                particles_out[base + 1] = p.y();
                particles_out[base + 2] = p.z();
            }
        }
        Ok(())
    }
}

/// Run an arbitrary batch of heterogeneous SerpWorm V2 terrain/morphology configurations in
/// parallel using Rayon.
pub fn run_serpworm_v2_hetero_batch(
    configs: &[NewtonSerpWormV2Config],
    steps: usize,
    dt: f64,
) -> Result<Vec<NewtonV2StepTelemetry>, String> {
    if steps == 0 {
        return Err("run_serpworm_v2_hetero_batch requires steps >= 1".to_string());
    }
    if !dt.is_finite() || dt <= 0.0 {
        return Err(format!(
            "run_serpworm_v2_hetero_batch requires finite dt > 0, got {dt}"
        ));
    }
    configs
        .par_iter()
        .map(|cfg| {
            let mut rig = NewtonSerpWormV2Rig::new(cfg.clone())?;
            rig.run_steps(steps, dt)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_serpworm_v2_newton_neutral_zero_preload() {
        let cfg = NewtonSerpWormV2Config {
            terrain: NewtonV2TerrainPreset::RigidFloor,
            rope_amp_deg: 0.0,
            yaw_amp_deg: 0.0,
            ..NewtonSerpWormV2Config::default()
        };
        let mut rig = NewtonSerpWormV2Rig::new(cfg).expect("build neutral V2 rig");
        assert_eq!(rig.summary.n_plates, V2_NUM_PLATES);
        assert_eq!(rig.summary.n_mpm_particles, 0);
        assert!(
            (rig.summary.live_weight_n - 36.76).abs() < 0.25,
            "unexpected live weight {}",
            rig.summary.live_weight_n
        );
        let tele = rig.run_steps(20, 0.004).expect("run 20 neutral steps");
        assert!(tele.is_finite, "neutral state became non-finite");
        assert_eq!(
            tele.max_tendon_tension_n, 0.0,
            "neutral pose must have exact 0.0 N tendon preload"
        );
        assert!(
            tele.min_plate_z > -0.02,
            "plates sank unexpectedly: min_plate_z={}",
            tele.min_plate_z
        );
    }

    #[test]
    fn test_serpworm_v2_newton_dry_sand_mpm_coupled() {
        let cfg = NewtonSerpWormV2Config {
            terrain: NewtonV2TerrainPreset::DrySand,
            rope_amp_deg: 35.0,
            yaw_amp_deg: 12.0,
            ..NewtonSerpWormV2Config::default()
        };
        let mut rig = NewtonSerpWormV2Rig::new(cfg).expect("build DrySand MPM V2 rig");
        assert!(rig.summary.n_mpm_particles > 0);
        assert!(rig.summary.n_mpm_particles < 4000);
        let tele = rig.run_steps(25, 0.004).expect("run 25 DrySand MPM steps");
        assert!(tele.is_finite, "DrySand MPM state became non-finite");
        assert!(tele.n_mpm_particles > 0);
        assert!(
            tele.min_plate_z > -0.05,
            "plates sank excessively into DrySand: min_plate_z={}",
            tele.min_plate_z
        );
        assert!(
            tele.cot.is_finite() && tele.cot >= 0.0 && tele.cot < 1e4,
            "unbounded cot: {}",
            tele.cot
        );
        assert!(
            tele.cum_tendon_work_j > 0.0,
            "expected positive tendon work when rope_amp_deg > 0, got {}",
            tele.cum_tendon_work_j
        );
    }

    #[test]
    fn test_serpworm_v2_newton_hetero_three_terrains_parallel() {
        let configs = vec![
            NewtonSerpWormV2Config {
                terrain: NewtonV2TerrainPreset::RigidFloor,
                ..NewtonSerpWormV2Config::default()
            },
            NewtonSerpWormV2Config {
                terrain: NewtonV2TerrainPreset::DrySand,
                ..NewtonSerpWormV2Config::default()
            },
            NewtonSerpWormV2Config {
                terrain: NewtonV2TerrainPreset::SoftMud,
                ..NewtonSerpWormV2Config::default()
            },
        ];
        let results =
            run_serpworm_v2_hetero_batch(&configs, 12, 0.004).expect("parallel hetero batch");
        assert_eq!(results.len(), 3);
        for (idx, tele) in results.iter().enumerate() {
            assert!(tele.is_finite, "world {idx} became non-finite");
            assert!(
                tele.min_plate_z > -0.05,
                "world {idx} min_plate_z too low: {}",
                tele.min_plate_z
            );
        }
        assert_eq!(results[0].n_mpm_particles, 0);
        assert!(results[1].n_mpm_particles > 0);
        assert!(results[2].n_mpm_particles > 0);
    }

    #[test]
    fn test_serpworm_v2_closed_loop_vbd_feedback_and_obs_71d() {
        let mut act = [0.0_f64; 17];
        for s in 0..N_SERVOS {
            act[s] = 0.8;
        }
        act[12] = 0.4;
        act[14] = -0.3;

        let mut rig_instant = NewtonSerpWormV2Rig::new(NewtonSerpWormV2Config {
            terrain: NewtonV2TerrainPreset::RigidFloor,
            enable_vbd_feedback: true,
            vbd_feedback_gain: 1.0,
            actuator_lag_tau_s: 0.0,
            actuator_delay_steps: 0,
            ..NewtonSerpWormV2Config::default()
        })
        .expect("build instant closed-loop V2 rig");

        let mut rig_delayed = NewtonSerpWormV2Rig::new(NewtonSerpWormV2Config {
            terrain: NewtonV2TerrainPreset::RigidFloor,
            enable_vbd_feedback: true,
            vbd_feedback_gain: 1.0,
            actuator_lag_tau_s: 0.04,
            actuator_delay_steps: 3,
            ..NewtonSerpWormV2Config::default()
        })
        .expect("build delayed closed-loop V2 rig");

        let tele_i1 = rig_instant
            .step_action(&act, 0.004)
            .expect("instant step 1");
        let tele_d1 = rig_delayed
            .step_action(&act, 0.004)
            .expect("delayed step 1");
        assert!(tele_i1.max_tendon_tension_n > 0.0);
        assert_eq!(
            tele_d1.max_tendon_tension_n, 0.0,
            "ring-buffer delay must hold neutral 90 deg during delay window"
        );
        let obs_i1 = rig_instant.observation_71d(0.12, 0.0);
        let obs_d1 = rig_delayed.observation_71d(0.12, 0.0);
        assert!(obs_i1[0] > 0.0);
        assert_eq!(obs_d1[0], 0.0);

        let mut last_tele = tele_i1;
        for _ in 0..24 {
            last_tele = rig_instant
                .step_action(&act, 0.004)
                .expect("instant contraction step");
            rig_delayed
                .step_action(&act, 0.004)
                .expect("delayed contraction step");
        }
        assert!(last_tele.is_finite);
        assert!(
            rig_instant.last_max_vbd_reaction_n() > 0.0,
            "expected positive VBD steel-strip reaction force under arch contraction"
        );
        assert!(
            (last_tele.max_vbd_reaction_n - rig_instant.last_max_vbd_reaction_n()).abs() < 1e-12
        );

        let obs = rig_instant.observation_71d(0.15, -0.02);
        let obs_d = rig_delayed.observation_71d(0.15, -0.02);
        assert!(obs.iter().all(|v| v.is_finite()));
        assert!(obs_d.iter().all(|v| v.is_finite()));
        assert!(obs_d[0] > 0.0 && obs_d[0] < obs[0]);
        assert!(obs[51] < -0.5, "projected gravity z must point downward");
        assert!((obs[69] - (0.15 / OBS_V_CMD_NORM_MPS)).abs() < 1e-12);
        assert!((obs[70] - (-0.02 / OBS_Y_ERR_NORM_M)).abs() < 1e-12);

        rig_instant.reset();
        assert_eq!(rig_instant.state_0.time, 0.0);
        assert_eq!(rig_instant.last_max_vbd_reaction_n(), 0.0);
        let obs_rst = rig_instant.observation_71d(0.0, 0.0);
        assert!(obs_rst[0..12].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_serpworm_v2_gravel_heightfield_and_curved_pipe() {
        // Invalid narrow pipe radius must fail validation.
        let bad_pipe = NewtonSerpWormV2Config {
            terrain: NewtonV2TerrainPreset::StraightPipe {
                radius_m: 0.05,
                length_m: 2.0,
            },
            ..NewtonSerpWormV2Config::default()
        };
        assert!(bad_pipe.validate().is_err());

        // GravelHeightfield: authoritative SDF (no plane collider), finite motion, varying LiDAR.
        let mut gravel_rig = NewtonSerpWormV2Rig::new(NewtonSerpWormV2Config {
            terrain: NewtonV2TerrainPreset::GravelHeightfield {
                amplitude_m: 0.008,
                seed: 42,
            },
            enable_lidar: true,
            ..NewtonSerpWormV2Config::default()
        })
        .expect("build gravel heightfield rig");
        assert_eq!(gravel_rig.model.sdf_terrains.len(), 1);
        assert!(gravel_rig
            .model
            .colliders
            .iter()
            .all(|c| !matches!(c.shape, NpShape::Plane { .. })));
        let tele_g = gravel_rig
            .run_steps(20, 0.004)
            .expect("step gravel heightfield rig");
        assert!(tele_g.is_finite);
        assert!(tele_g.min_plate_z > -0.05);
        let hm_g = gravel_rig.sample_lidar_heightmap();
        assert_eq!(hm_g.len(), 96);
        assert!(hm_g.iter().all(|v| v.is_finite()));
        let g_min = hm_g.iter().copied().fold(f64::INFINITY, f64::min);
        let g_max = hm_g.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            g_max - g_min > 1e-4,
            "expected non-zero gravel LiDAR height variation, got [{g_min}, {g_max}]"
        );

        // CurvedPipe: authoritative interior cavity SDF, radial containment, varying LiDAR.
        let pipe_r = 0.12;
        let mut pipe_rig = NewtonSerpWormV2Rig::new(NewtonSerpWormV2Config {
            terrain: NewtonV2TerrainPreset::CurvedPipe {
                radius_m: pipe_r,
                bend_radius_m: 0.90,
                bend_angle_deg: 45.0,
            },
            enable_lidar: true,
            ..NewtonSerpWormV2Config::default()
        })
        .expect("build curved pipe rig");
        assert_eq!(pipe_rig.model.sdf_terrains.len(), 1);
        assert!(pipe_rig
            .model
            .colliders
            .iter()
            .all(|c| !matches!(c.shape, NpShape::Plane { .. })));
        let pipe_sdf = pipe_rig.model.sdf_terrains[0]
            .to_sdf()
            .expect("construct curved pipe sdf");
        let tele_p = pipe_rig
            .run_steps(25, 0.004)
            .expect("step curved pipe rig");
        assert!(tele_p.is_finite);
        for p in 0..V2_NUM_PLATES {
            let pos = pipe_rig.body_poses_slice()[PLATE_BODY_BASE + p].pos;
            let q = pipe_sdf.query(pos);
            let radial_est = pipe_r - q.phi;
            assert!(
                radial_est < pipe_r + 0.02,
                "plate {p} escaped curved pipe containment: pos={pos:?}, phi={}, radial_est={radial_est}",
                q.phi
            );
        }
        let hm_p = pipe_rig.sample_lidar_heightmap();
        assert_eq!(hm_p.len(), 96);
        assert!(hm_p.iter().all(|v| v.is_finite()));
        let p_min = hm_p.iter().copied().fold(f64::INFINITY, f64::min);
        let p_max = hm_p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            p_max - p_min > 1e-3,
            "expected non-zero curved pipe LiDAR variation, got [{p_min}, {p_max}]"
        );
    }

    #[test]
    fn test_serpworm_v2_per_plate_hetero_terrain_and_batch_env() {
        let plate_terrains = vec![
            NewtonV2TerrainPreset::DrySand,
            NewtonV2TerrainPreset::DrySand,
            NewtonV2TerrainPreset::WetSoil,
            NewtonV2TerrainPreset::WetSoil,
            NewtonV2TerrainPreset::SoftMud,
            NewtonV2TerrainPreset::SoftMud,
            NewtonV2TerrainPreset::SnowPack,
            NewtonV2TerrainPreset::SnowPack,
            NewtonV2TerrainPreset::RigidFloor,
            NewtonV2TerrainPreset::RigidFloor,
            NewtonV2TerrainPreset::GravelHeightfield {
                amplitude_m: 0.008,
                seed: 7,
            },
            NewtonV2TerrainPreset::RigidFloor,
        ];
        let configs = vec![
            NewtonSerpWormV2Config {
                terrain: NewtonV2TerrainPreset::RigidFloor,
                plate_terrains: Some(plate_terrains),
                ..NewtonSerpWormV2Config::default()
            },
            NewtonSerpWormV2Config {
                terrain: NewtonV2TerrainPreset::DrySand,
                ..NewtonSerpWormV2Config::default()
            },
            NewtonSerpWormV2Config {
                terrain: NewtonV2TerrainPreset::GravelHeightfield {
                    amplitude_m: 0.008,
                    seed: 42,
                },
                ..NewtonSerpWormV2Config::default()
            },
        ];

        let mut env = NewtonV2BatchEnv::new(configs).expect("build NewtonV2BatchEnv");
        assert_eq!(env.n_envs(), 3);
        let rig0 = env.rig(0).expect("rig 0 exists");
        let w0_mat = rig0
            .model
            .colliders
            .iter()
            .find(|c| c.body_id == PLATE_BODY_BASE && matches!(c.shape, NpShape::Cylinder { .. }))
            .expect("plate 0 wheel collider")
            .material_id;
        let w4_mat = rig0
            .model
            .colliders
            .iter()
            .find(|c| {
                c.body_id == PLATE_BODY_BASE + 4 && matches!(c.shape, NpShape::Cylinder { .. })
            })
            .expect("plate 4 wheel collider")
            .material_id;
        assert_ne!(
            w0_mat, w4_mat,
            "per-plate heterogeneous terrain DR must assign distinct wheel materials"
        );

        let mut act = [0.0_f64; 17];
        for s in 0..N_SERVOS {
            act[s] = 0.5;
        }
        let actions = vec![act; 3];
        let mut obs_out = vec![[0.0_f64; 71]; 3];
        let mut rew_out = vec![0.0_f64; 3];
        let mut done_out = vec![false; 3];
        let mut tele_out = vec![[0.0_f64; 8]; 3];

        for _ in 0..10 {
            env.step_batch_into(
                &actions,
                0.004,
                0.15,
                &mut obs_out,
                &mut rew_out,
                &mut done_out,
                Some(&mut tele_out),
            )
            .expect("step batch env");
        }
        for i in 0..3 {
            assert!(obs_out[i].iter().all(|v| v.is_finite()));
            assert!(rew_out[i].is_finite());
            assert!(tele_out[i].iter().all(|v| v.is_finite()));
            assert!(!done_out[i], "env {i} terminated prematurely");
        }

        let rig1 = env.rig(1).expect("rig 1 exists");
        let mut poses = vec![0.0_f64; rig1.body_poses_slice().len() * 7];
        let mut cables = vec![0.0_f64; rig1.cable_pos_slice().len() * 3];
        let mut particles = vec![0.0_f64; rig1.particle_pos_slice().len() * 3];
        assert!(!particles.is_empty());
        env.copy_render_state(1, &mut poses, &mut cables, &mut particles)
            .expect("copy render state");
        assert!(poses.iter().all(|v| v.is_finite()));
        assert!(cables.iter().all(|v| v.is_finite()));
        assert!(particles.iter().all(|v| v.is_finite()));

        env.reset_mask(&[true, false, true]).expect("reset mask");
        assert_eq!(env.rig(0).unwrap().state_0.time, 0.0);
        assert!(env.rig(1).unwrap().state_0.time > 0.0);
        assert_eq!(env.rig(2).unwrap().state_0.time, 0.0);
    }
}
