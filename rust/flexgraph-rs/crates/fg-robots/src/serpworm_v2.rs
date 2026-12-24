//! **[Robot V2 · Canonical 6-Segment Integrated-Head LiDAR (`integrated_head_v2`, 2026-12-04)]**
//! Exact topology and coupling rig (`assets/cad/meshes/integrated_head_v2/` +
//! `flexgraph.engine.integrated_head_v2`).
//!
//! Hardware summary vs V1 (`serpworm.rs`): 6 segments, 12 plates, 48 strips, **17 DoF**
//! (`12` tendon + `5` yaw), **12 mid-span passive ratchet wheels** (`r = 11.5 mm`, 50/50 transfer)
//! + **2 front CY-15A omni ball casters** (`r = 7.9375 mm`, isotropic low friction), `36.76 N`
//! (heavy tail `0.48 kg` + PA12/MID-360/RDK-X5 head `0.68 kg`).
//!
//! Produces exact FP64 machine-precision parity with `GPUCore(count=6, elements_per_strip=8, ...)`
//! and `_init_v2_rig(...)` in Python with zero Python runtime dependency.

use fg_math::{
    beam_local_strain, local_beam_matrices_with_span, BeamMaterial, BeamSection, Mat12, Mat3, Quat,
    Vec3,
};
use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::RobotLoadError;

pub const V2_NUM_SEGMENTS: usize = 6;
pub const V2_NUM_PLATES: usize = 12;
pub const V2_STRIPS_PER_SEG: usize = 8;
pub const V2_NUM_STRIPS: usize = V2_NUM_SEGMENTS * V2_STRIPS_PER_SEG; // 48
pub const V2_ELEMENTS_PER_STRIP: usize = 8;
pub const V2_NODES_PER_STRIP: usize = V2_ELEMENTS_PER_STRIP + 1; // 9
pub const V2_INTERIOR_PER_STRIP: usize = V2_ELEMENTS_PER_STRIP - 1; // 7
pub const V2_TOTAL_NODES: usize = V2_NUM_PLATES + V2_NUM_STRIPS * V2_INTERIOR_PER_STRIP; // 348
pub const V2_NUM_WHEELS: usize = 12;
pub const V2_NUM_STRIP_CAPSULES: usize = V2_NUM_STRIPS * 4; // 192

/// Unshifted rigid-plate base diagonal inertia at nominal reference mass `0.28 kg`
/// (`[0.0016, 0.0009, 0.0009] * 0.28`). Kept for backward compatibility; use
/// [`compute_v2_plate_inertias`] / [`SerpWormV2Topology::plate_inertias`] for authentic per-plate
/// inertia including the parallel-axis theorem for cantilevered head/tail assemblies.
pub const V2_PLATE_INERTIA_DIAG: [f64; 3] = [
    0.0016 * 0.28,
    0.0009 * 0.28,
    0.0009 * 0.28,
];

/// Calibrated cantilevered CoM x-offsets relative to plate origins (`p=0` tail, `p=11` head).
/// Note: `r_y = 0, r_z = 0` are retained until full CAD assembly mass properties are re-measured
/// in plate-local coordinates (battery STLs in `manifest.json` reside in assembly world coords).
pub const V2_TAIL_COM_OFFSET_X_M: f64 = 0.0135;
pub const V2_HEAD_COM_OFFSET_X_M: f64 = -0.0639;

/// Per-plate CoM offsets `[12][3]` (m) relative to each plate frame origin.
pub const V2_PLATE_COM_OFFSETS: [[f64; 3]; V2_NUM_PLATES] = [
    [V2_TAIL_COM_OFFSET_X_M, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [V2_HEAD_COM_OFFSET_X_M, 0.0, 0.0],
];

/// Compute physically grounded per-plate diagonal inertias `[12][3]` (`kg*m^2`) about each
/// plate frame origin using the parallel-axis theorem `I_origin = I_base(m) + m * (||r||^2 I - r r^T)`.
///
/// With nominal `plate_masses`:
/// - `p=0` (`0.48 kg`, `r_x=+0.0135 m`): `I_yy = I_zz = 4.32e-4 + 8.748e-5 = 5.1948e-4 kg*m^2`
/// - `p=1..9` (`0.24 kg`): `[3.84e-4, 2.16e-4, 2.16e-4] kg*m^2`
/// - `p=10` (`0.26 kg`): `[4.16e-4, 2.34e-4, 2.34e-4] kg*m^2`
/// - `p=11` (`0.68 kg`, `r_x=-0.0639 m`): `I_yy = I_zz = 6.12e-4 + 2.7765828e-3 = 3.3885828e-3 kg*m^2`
pub fn compute_v2_plate_inertias(plate_masses: &[f64; V2_NUM_PLATES]) -> [[f64; 3]; V2_NUM_PLATES] {
    let mut out = [[0.0; 3]; V2_NUM_PLATES];
    for p in 0..V2_NUM_PLATES {
        let m = plate_masses[p];
        let [rx, ry, rz] = V2_PLATE_COM_OFFSETS[p];
        out[p] = [
            0.0016 * m + m * (ry * ry + rz * rz),
            0.0009 * m + m * (rx * rx + rz * rz),
            0.0009 * m + m * (rx * rx + ry * ry),
        ];
    }
    out
}

/// Pack a 12x12 local beam matrix into the exact 16-scalar sparse layout expected by `fused_physics.cu`.
#[inline]
pub fn pack_beam_matrix(m: &Mat12) -> [f64; 16] {
    let a = &m.0;
    [
        a[0][0], a[1][1], a[2][2],
        a[3][3], a[4][4], a[5][5],
        a[1][5], a[2][4],
        a[0][6], a[1][7], a[2][8],
        a[3][9], a[4][10], a[5][11],
        a[1][11], a[2][10],
    ]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2ManifestJson {
    #[serde(default = "d_num_seg")]
    pub num_segments: usize,
    #[serde(default = "d_num_plates")]
    pub num_plates: usize,
    #[serde(default = "d_intra")]
    pub intra_spacing_m: f64,
    #[serde(default = "d_inter")]
    pub inter_gap_m: f64,
    #[serde(default = "d_bow")]
    pub stress_free_bow_m: f64,
    #[serde(default = "d_wr")]
    pub wheel_radius_m: f64,
    #[serde(default = "d_wleft")]
    pub wheel_left_rel_seg_mid_w: [f64; 3],
    #[serde(default = "d_wright")]
    pub wheel_right_rel_seg_mid_w: [f64; 3],
    #[serde(default = "d_wbot")]
    pub wheel_bot_z_rel_plate_m: f64,
    #[serde(default = "d_yhalf")]
    pub wheel_track_half_y_m: f64,
    #[serde(default = "d_casters")]
    pub front_casters_rel_p11_m: [[f64; 3]; 2],
    #[serde(default = "d_caster_bot")]
    pub front_caster_bot_z_rel_plate_m: f64,
    #[serde(default = "d_caster_r")]
    pub front_caster_radius_m: f64,
}

fn d_num_seg() -> usize { 6 }
fn d_num_plates() -> usize { 12 }
fn d_intra() -> f64 { 0.086 }
fn d_inter() -> f64 { 0.0745 }
fn d_bow() -> f64 { 0.0237 }
fn d_wr() -> f64 { 0.0115 }
fn d_wleft() -> [f64; 3] { [0.0005, 0.026557, -0.066728] }
fn d_wright() -> [f64; 3] { [0.0005, -0.028404, -0.065962] }
fn d_wbot() -> f64 { -0.07823 }
fn d_yhalf() -> f64 { 0.02748 }
fn d_casters() -> [[f64; 3]; 2] { [[-0.1112, 0.03, -0.070607], [-0.1112, -0.03, -0.070607]] }
fn d_caster_bot() -> f64 { -0.078545 }
fn d_caster_r() -> f64 { 0.0079375 }

impl Default for V2ManifestJson {
    fn default() -> Self {
        Self {
            num_segments: d_num_seg(),
            num_plates: d_num_plates(),
            intra_spacing_m: d_intra(),
            inter_gap_m: d_inter(),
            stress_free_bow_m: d_bow(),
            wheel_radius_m: d_wr(),
            wheel_left_rel_seg_mid_w: d_wleft(),
            wheel_right_rel_seg_mid_w: d_wright(),
            wheel_bot_z_rel_plate_m: d_wbot(),
            wheel_track_half_y_m: d_yhalf(),
            front_casters_rel_p11_m: d_casters(),
            front_caster_bot_z_rel_plate_m: d_caster_bot(),
            front_caster_radius_m: d_caster_r(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2ParametersJson {
    pub strip_count: usize,
    pub elements_per_strip: usize,
    pub strip_width_m: f64,
    pub strip_thickness_m: f64,
    pub youngs_modulus_pa: f64,
    pub poisson_ratio: f64,
    pub steel_density_kg_m3: f64,
    pub stress_free_bow_m: f64,
    #[serde(default = "d_chord")]
    pub strip_chord_m: f64,
    #[serde(default)]
    pub intra_plate_offset_m: f64,
    #[serde(default = "d_inter")]
    pub inter_gap_m: f64,
    #[serde(default)]
    pub odd_plate_z_offset_m: f64,
    #[serde(default = "d_wr")]
    pub wheel_radius_m: f64,
    #[serde(default = "d_custom_wm")]
    pub custom_wheel_mounts_m: [[[f64; 3]; 2]; 2],
    pub front_clamp_hole_pairs_m: [[[f64; 3]; 2]; 8],
    pub back_clamp_hole_pairs_m: [[[f64; 3]; 2]; 8],
}

fn d_chord() -> f64 { 0.086 }
fn d_custom_wm() -> [[[f64; 3]; 2]; 2] {
    [
        [[-0.0425, 0.0275, -0.0663], [-0.0425, -0.0275, -0.0663]],
        [[0.0425, 0.0275, -0.0663], [0.0425, -0.0275, -0.0663]],
    ]
}

const DEFAULT_CLAMP_PAIRS: [[[f64; 3]; 2]; 8] = [
    [[0.0, 0.04289474, 0.02317954], [0.0, 0.04672157, 0.01394075]],
    [[0.0, 0.01394075, 0.04672157], [0.0, 0.02317954, 0.04289474]],
    [[0.0, -0.02317954, 0.04289474], [0.0, -0.01394075, 0.04672157]],
    [[0.0, -0.04672157, 0.01394075], [0.0, -0.04289474, 0.02317954]],
    [[0.0, -0.04289474, -0.02317954], [0.0, -0.04672157, -0.01394075]],
    [[0.0, -0.01394075, -0.04672157], [0.0, -0.02317954, -0.04289474]],
    [[0.0, 0.02317954, -0.04289474], [0.0, 0.01394075, -0.04672157]],
    [[0.0, 0.04672157, -0.01394075], [0.0, 0.04289474, -0.02317954]],
];

impl Default for V2ParametersJson {
    fn default() -> Self {
        Self {
            strip_count: 8,
            elements_per_strip: 8,
            strip_width_m: 0.02,
            strip_thickness_m: 0.00022,
            youngs_modulus_pa: 200_000_000_000.0,
            poisson_ratio: 0.3,
            steel_density_kg_m3: 7850.0,
            stress_free_bow_m: 0.0237,
            strip_chord_m: 0.086,
            intra_plate_offset_m: 0.0,
            inter_gap_m: 0.0745,
            odd_plate_z_offset_m: 0.0,
            wheel_radius_m: 0.0115,
            custom_wheel_mounts_m: d_custom_wm(),
            front_clamp_hole_pairs_m: DEFAULT_CLAMP_PAIRS,
            back_clamp_hole_pairs_m: DEFAULT_CLAMP_PAIRS,
        }
    }
}

/// Complete PA12 v2 hardware parameters matching `_make_v2_hardware` + `v9_needle_clutch('soft_soil')`.
#[derive(Clone, Debug)]
pub struct V2HardwareParams {
    pub dt: f64,
    pub ground_contact: bool,
    pub stop_gap: f64,
    pub crank_mode: bool,
    pub horn_r: f64,
    pub guide_d: f64,
    pub slack_m: f64,
    pub k_ten: f64,
    pub c_ten: f64,
    pub tendon_rest_base: f64,
    pub wheel_radius: f64,
    pub wheel_mu: f64,
    pub yaw_kp: f64,
    pub yaw_kd: f64,
    pub yaw_torque_limit: f64,
    pub yaw_speed_limit: f64,
    pub yaw_hard_limit_deg: f64,
    pub servo_torque_limit: f64,
    pub servo_speed_limit: f64,
    pub servo_neutral_deg: f64,
    pub servo_min_deg: f64,
    pub servo_max_deg: f64,
    pub contact_model_id: i32,
    pub implicit_contact: bool,
    pub ground_kn: f64,
    pub ground_cn: f64,
    pub ground_hc_k: f64,
    pub ground_hc_alpha: f64,
    pub ground_soil_exp: f64,
    pub ground_soil_unload_ratio: f64,
    pub ground_rut_relax_m: f64,
    pub ground_rut_lat_k: f64,
    pub wheel_mu_lat_ratio: f64,
    pub wheel_rolling: f64,
    pub wheel_patch_radius: f64,
    pub wheel_pivot_mu: f64,
    pub ratchet_backlash: f64,
    pub wheel_static_mu_ratio: f64,
    pub tendon_capstan_mu_theta: f64,
    pub yaw_static_friction: f64,
    pub servo_deadband: f64,
    pub wheel_clutch_drag_nm: f64,
    pub wheel_mass_kg: f64,
    pub rayleigh_alpha: f64,
    pub rayleigh_beta: f64,
    pub strip_node_contact: bool,
    pub gravity_z: f64,
    pub plate_masses: [f64; V2_NUM_PLATES],
}

impl Default for V2HardwareParams {
    fn default() -> Self {
        Self {
            dt: 0.0005,
            // Disabled by default: RustV2CoupledEngine couples two-way with MPM/DEM/Grass terrain
            // instead of applying the analytical flat-floor contact model inside fused_physics.
            ground_contact: false,
            stop_gap: 0.048,
            crank_mode: true,
            horn_r: 0.0250,
            guide_d: 0.0360,
            slack_m: -0.004,
            k_ten: 8000.0,
            c_ten: 2.5,
            tendon_rest_base: 0.0860,
            wheel_radius: 0.0115,
            wheel_mu: 0.65,
            yaw_kp: 12.0,
            yaw_kd: 0.15,
            // Elevated sim/RL training limits (1.77 N*m, 6.5 rad/s). For asset-derated deployment
            // limits from assets/cad/meshes/integrated_head_v2/parameters.json (0.5 N*m, 2.0 rad/s),
            // use `V2HardwareParams::derated_asset_defaults()`.
            yaw_torque_limit: 1.77,
            yaw_speed_limit: 6.5,
            yaw_hard_limit_deg: 35.0,
            servo_torque_limit: 1.77,
            servo_speed_limit: 6.5,
            servo_neutral_deg: 90.0,
            servo_min_deg: 26.0,
            servo_max_deg: 154.0,
            contact_model_id: 3, // arpc_soft_soil
            implicit_contact: true,
            ground_kn: 5000.0,
            ground_cn: 8.0,
            ground_hc_k: 1.2e4,
            ground_hc_alpha: 6.0,
            ground_soil_exp: 1.35,
            ground_soil_unload_ratio: 3.5,
            ground_rut_relax_m: 0.030,
            ground_rut_lat_k: 650.0,
            wheel_mu_lat_ratio: 1.30,
            wheel_rolling: 0.190,
            wheel_patch_radius: 0.0100,
            wheel_pivot_mu: 0.80,
            ratchet_backlash: 1.5_f64.to_radians(),
            wheel_static_mu_ratio: 1.15,
            tendon_capstan_mu_theta: 0.18,
            yaw_static_friction: 0.06,
            servo_deadband: 0.5_f64.to_radians(),
            wheel_clutch_drag_nm: 0.0018,
            // Real scale-measured passive ratchet wheel mass (kg); only affects spin inertia I_w = 0.5*m*r^2
            // because plate_masses already include the wheel assemblies (keeps total nominal weight 36.761631 N).
            wheel_mass_kg: 0.0179,
            rayleigh_alpha: 0.05,
            rayleigh_beta: 0.0005,
            strip_node_contact: false,
            gravity_z: -9.81,
            plate_masses: [0.48, 0.24, 0.24, 0.24, 0.24, 0.24, 0.24, 0.24, 0.24, 0.24, 0.26, 0.68],
        }
    }
}

/// Complete host-side PA12 v2 robot topology and packed GPU arrays ready for `RustFusedGpuCore`
/// and `RustV2CoupledEngine`.
#[derive(Clone, Debug)]
pub struct SerpWormV2Topology {
    pub manifest: V2ManifestJson,
    pub params: V2ParametersJson,
    pub hw: V2HardwareParams,

    /// Rest node poses `[348][7]` (`x,y,z, qx,qy,qz,qw`).
    pub rest_x: Vec<[f64; 7]>,
    /// Strip node indices `[48][9]`.
    pub strip_nodes: Vec<[i32; V2_NODES_PER_STRIP]>,
    /// Beam element lengths `[48 * 8]`.
    pub lengths: Vec<f64>,
    /// Element endpoint clamp transforms `[48 * 8 * 2][7]`.
    pub transforms: Vec<[f64; 7]>,
    /// Rest local corotational strains `[48 * 8][12]`.
    pub rest_local: Vec<[f64; 12]>,
    /// Packed 16-scalar beam stiffness `[48 * 8][16]`.
    pub k_pack: Vec<[f64; 16]>,
    /// Packed 16-scalar beam mass `[48 * 8][16]`.
    pub m_pack: Vec<[f64; 16]>,
    /// Packed 16-scalar beam system matrix `(1 + h*alpha)*M + (h*beta + h^2)*K` `[48 * 8][16]`.
    pub a_pack: Vec<[f64; 16]>,
    /// Exact discretized rest arc length per strip `[48]` (m; ~0.1011 m for V2 bow=23.7 mm, chord=86 mm).
    pub strip_arc_lengths: [f64; V2_NUM_STRIPS],
    /// Per-plate CoM offsets `[12][3]` (m) relative to each plate frame origin.
    pub plate_com_offsets: [[f64; 3]; V2_NUM_PLATES],
    /// Per-plate diagonal inertia `[12][3]` (`kg*m^2`) about each plate frame origin (with parallel-axis term).
    pub plate_inertias: [[f64; 3]; V2_NUM_PLATES],
    /// Explicit wheel/caster contact validity mask `[12]` (`1` for active even plates `0,2,4,6,8,10`
    /// and head caster plate `11`; `0` for parked unused odd plates `1,3,5,7,9`).
    pub has_wheel: [i32; V2_NUM_PLATES],

    /// Wheel mounts per plate `[12][2][3]` (even/odd parity repeated across 12 plates).
    pub mounts: [[[f64; 3]; 2]; V2_NUM_PLATES],
    /// Front-plate tendon anchor coordinates `[4][3]`.
    pub anchors: [[f64; 3]; 4],
    /// Back-plate tendon guide coordinates `[4][3]`.
    pub guides: [[f64; 3]; 4],
    /// Back-plate inter-segment yaw connector arm `[-inter_gap_m, 0, 0]`.
    pub connector_arm: [f64; 3],

    // Live strip-mounted wheel & capsule coupling rig
    pub wheel_mid_nids: [i32; V2_NUM_WHEELS],
    pub wheel_seg_ids: [i32; V2_NUM_WHEELS],
    pub delta_w_loc: [[f64; 3]; V2_NUM_WHEELS],
    pub rest_wheel_bot_z: f64,
    pub strip_pa_ids: [i32; V2_NUM_STRIPS],
    pub strip_pb_ids: [i32; V2_NUM_STRIPS],
    pub strip_mid_ids: [[i32; 3]; V2_NUM_STRIPS],
    pub clamp_off_a: [[f32; 3]; V2_NUM_STRIPS],
    pub clamp_off_b: [[f32; 3]; V2_NUM_STRIPS],
    pub sc_oa: [i32; V2_NUM_STRIP_CAPSULES],
    pub sc_ob: [i32; V2_NUM_STRIP_CAPSULES],
    pub sc_u0: [f32; V2_NUM_STRIP_CAPSULES],
    pub sc_u1: [f32; V2_NUM_STRIP_CAPSULES],

    /// Underside head clearance audit points relative to p=11 (`[6][3]`).
    pub head_pts_loc: [[f64; 3]; 6],
    /// Front twin omni ball caster bottom contact probes relative to p=11 (`[2][3]`).
    pub caster_pts_loc: [[f64; 3]; 2],
    /// Underside tail clearance audit points relative to p=0 (`[3][3]`).
    pub tail_pts_loc: [[f64; 3]; 3],
    /// Intermediate plate (p=1..10) structural bottom clearance probe (`[3]`).
    pub mid_hull_bot_loc: [f64; 3],
    /// Grass hull overhang capsules (`p=11` head, `p=0` tail).
    pub grass_cap_a_loc: [[f32; 3]; 2],
    pub grass_cap_b_loc: [[f32; 3]; 2],
    pub grass_cap_r: [f32; 2],
    pub grass_cap_owner: [i32; 2],
}

impl SerpWormV2Topology {
    /// Load `manifest.json` + `parameters.json` from `assets_dir`, or build from embedded defaults.
    pub fn load_or_default(assets_dir: Option<&Path>, dt: f64) -> Result<Self, RobotLoadError> {
        let mut manifest = V2ManifestJson::default();
        let mut params = V2ParametersJson::default();
        if let Some(dir) = assets_dir {
            let m_path = dir.join("manifest.json");
            let p_path = dir.join("parameters.json");
            if m_path.is_file() {
                let txt = std::fs::read_to_string(&m_path)?;
                manifest = serde_json::from_str(&txt)?;
            }
            if p_path.is_file() {
                let txt = std::fs::read_to_string(&p_path)?;
                params = serde_json::from_str(&txt)?;
            }
        } else {
            let candidates = [
                "assets/cad/meshes/integrated_head_v2",
                "serpworm-rl/assets/cad/meshes/integrated_head_v2",
                "../../assets/cad/meshes/integrated_head_v2",
                "../../../assets/cad/meshes/integrated_head_v2",
            ];
            for cand in candidates {
                let d = Path::new(cand);
                if d.join("manifest.json").is_file() && d.join("parameters.json").is_file() {
                    manifest = serde_json::from_str(&std::fs::read_to_string(d.join("manifest.json"))?)?;
                    params = serde_json::from_str(&std::fs::read_to_string(d.join("parameters.json"))?)?;
                    break;
                }
            }
        }
        Ok(Self::from_assets(manifest, params, dt))
    }

    pub fn from_assets(manifest: V2ManifestJson, mut params: V2ParametersJson, dt: f64) -> Self {
        let mut hw = V2HardwareParams::default();
        hw.dt = dt;
        hw.stress_compat_apply(&manifest, &mut params);

        let n_seg = V2_NUM_SEGMENTS;
        let e_cnt = V2_ELEMENTS_PER_STRIP;

        let wheel_mounts = params.custom_wheel_mounts_m;
        let strip_chord_m = params.strip_chord_m;
        let intra_off_m = params.intra_plate_offset_m;
        let inter_gap_m = params.inter_gap_m;
        let odd_z_off_m = params.odd_plate_z_offset_m;
        let wheel_r_m = hw.wheel_radius;
        let intra_spacing_m = intra_off_m + strip_chord_m;
        let module_pitch_m = intra_spacing_m + inter_gap_m;
        let z0 = -wheel_mounts[0][0][2] + wheel_r_m + 0.001;

        let mut poses: Vec<[f64; 7]> = Vec::with_capacity(V2_TOTAL_NODES);
        for i in 0..n_seg {
            for j in 0..2 {
                poses.push([
                    -(i as f64) * module_pitch_m - (j as f64) * intra_spacing_m,
                    0.0,
                    z0 + (j as f64) * odd_z_off_m,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ]);
            }
        }

        let bow = params.stress_free_bow_m;
        let mut strip_nodes = Vec::with_capacity(V2_NUM_STRIPS);
        let mut lengths = Vec::with_capacity(V2_NUM_STRIPS * e_cnt);
        let mut transforms = vec![[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]; V2_NUM_STRIPS * e_cnt * 2];

        for seg in 0..n_seg {
            let p_front = Vec3::new(poses[2 * seg][0], poses[2 * seg][1], poses[2 * seg][2]);
            let p_back = Vec3::new(poses[2 * seg + 1][0], poses[2 * seg + 1][1], poses[2 * seg + 1][2]);
            for strip in 0..8 {
                let sid = seg * 8 + strip;
                let f0 = Vec3::from(params.front_clamp_hole_pairs_m[strip][0]);
                let f1 = Vec3::from(params.front_clamp_hole_pairs_m[strip][1]);
                let b0 = Vec3::from(params.back_clamp_hole_pairs_m[strip][0]);
                let b1 = Vec3::from(params.back_clamp_hole_pairs_m[strip][1]);
                let front = 0.5 * (f0 + f1);
                let back = 0.5 * (b0 + b1);
                let a = p_front + front;
                let b = p_back + back;

                let radial = Vec3::new(0.0, front.y(), front.z()).normalized();
                let side = (f0 - f1).normalized();

                let mut frames = Vec::with_capacity(e_cnt + 1);
                let mut nodes_arr = [0i32; V2_NODES_PER_STRIP];
                for j in 0..=e_cnt {
                    let u = (j as f64) / (e_cnt as f64);
                    let point = a + u * (b - a) + (4.0 * bow * u * (1.0 - u)) * radial;
                    let tangent = (b - a + (4.0 * bow * (1.0 - 2.0 * u)) * radial).normalized();
                    let width_axis = (side - side.dot(tangent) * tangent).normalized();
                    let normal_axis = tangent.cross(width_axis);
                    let r_mat = Mat3([
                        [tangent.x(), width_axis.x(), normal_axis.x()],
                        [tangent.y(), width_axis.y(), normal_axis.y()],
                        [tangent.z(), width_axis.z(), normal_axis.z()],
                    ]);
                    let q = Quat::from_mat3(r_mat);
                    let frame = [point.x(), point.y(), point.z(), q.0[0], q.0[1], q.0[2], q.0[3]];
                    frames.push(frame);
                    if j == 0 {
                        nodes_arr[j] = (2 * seg) as i32;
                    } else if j == e_cnt {
                        nodes_arr[j] = (2 * seg + 1) as i32;
                    } else {
                        nodes_arr[j] = poses.len() as i32;
                        poses.push(frame);
                    }
                }

                for j in 0..e_cnt {
                    let p0 = Vec3::new(frames[j][0], frames[j][1], frames[j][2]);
                    let p1 = Vec3::new(frames[j + 1][0], frames[j + 1][1], frames[j + 1][2]);
                    lengths.push((p1 - p0).norm());
                }

                // transforms[sid, 0, 0] and transforms[sid, E-1, 1]
                let tf0_idx = (sid * e_cnt) * 2;
                transforms[tf0_idx] = [
                    front.x(),
                    front.y(),
                    front.z(),
                    frames[0][3],
                    frames[0][4],
                    frames[0][5],
                    frames[0][6],
                ];
                let tf1_idx = (sid * e_cnt + (e_cnt - 1)) * 2 + 1;
                transforms[tf1_idx] = [
                    back.x(),
                    back.y(),
                    back.z(),
                    frames[e_cnt][3],
                    frames[e_cnt][4],
                    frames[e_cnt][5],
                    frames[e_cnt][6],
                ];
                strip_nodes.push(nodes_arr);
            }
        }
        debug_assert_eq!(poses.len(), V2_TOTAL_NODES);

        let beam_mat = BeamMaterial {
            youngs_modulus: params.youngs_modulus_pa,
            poisson_ratio: params.poisson_ratio,
            density: params.steel_density_kg_m3,
            rayleigh_alpha: hw.rayleigh_alpha,
            rayleigh_beta: hw.rayleigh_beta,
        };
        let beam_sec = BeamSection::Rectangular {
            width: params.strip_width_m,
            thickness: params.strip_thickness_m,
        };

        let mut rest_local = Vec::with_capacity(V2_NUM_STRIPS * e_cnt);
        let mut k_pack = Vec::with_capacity(V2_NUM_STRIPS * e_cnt);
        let mut m_pack = Vec::with_capacity(V2_NUM_STRIPS * e_cnt);
        let mut a_pack = Vec::with_capacity(V2_NUM_STRIPS * e_cnt);

        let h = hw.dt;
        let alpha_m = 1.0 + h * hw.rayleigh_alpha;
        let beta_k = h * hw.rayleigh_beta + h * h;

        let mut strip_arc_lengths = [0.0; V2_NUM_STRIPS];
        for sid in 0..V2_NUM_STRIPS {
            let arc_len: f64 = lengths[sid * e_cnt..(sid + 1) * e_cnt].iter().sum();
            strip_arc_lengths[sid] = arc_len;
            let sn = &strip_nodes[sid];
            for e in 0..e_cnt {
                let n0 = sn[e] as usize;
                let n1 = sn[e + 1] as usize;
                let el_len = lengths[sid * e_cnt + e];
                let tf0 = transforms[(sid * e_cnt + e) * 2];
                let tf1 = transforms[(sid * e_cnt + e) * 2 + 1];

                let xn0 = Vec3::new(poses[n0][0], poses[n0][1], poses[n0][2]);
                let qn0 = Quat([poses[n0][3], poses[n0][4], poses[n0][5], poses[n0][6]]);
                let xn1 = Vec3::new(poses[n1][0], poses[n1][1], poses[n1][2]);
                let qn1 = Quat([poses[n1][3], poses[n1][4], poses[n1][5], poses[n1][6]]);

                let off0 = Vec3::new(tf0[0], tf0[1], tf0[2]);
                let qtf0 = Quat([tf0[3], tf0[4], tf0[5], tf0[6]]);
                let off1 = Vec3::new(tf1[0], tf1[1], tf1[2]);
                let qtf1 = Quat([tf1[3], tf1[4], tf1[5], tf1[6]]);

                let p0 = xn0 + qn0.rotate(off0);
                let q0 = qn0.mul(qtf0);
                let p1 = xn1 + qn1.rotate(off1);
                let q1 = qn1.mul(qtf1);

                let (u_rest, _) = beam_local_strain(p0, q0, p1, q1, el_len, false);
                rest_local.push(u_rest.0);

                // Enable Kirchhoff-Love/Vlasov thin-shell stiffening (with actual V2 strip arc length ~0.10095 m)
                // and Przemieniecki Timoshenko shear deformation (eliminates ~6.6x-11.7x edgewise bending inflation).
                let (k_mat, m_mat) = local_beam_matrices_with_span(
                    el_len,
                    &beam_sec,
                    &beam_mat,
                    true,
                    true,
                    Some(arc_len),
                );
                let mut a_arr = [[0.0; 12]; 12];
                for r in 0..12 {
                    for c in 0..12 {
                        a_arr[r][c] = alpha_m * m_mat.0[r][c] + beta_k * k_mat.0[r][c];
                    }
                }
                let a_mat = Mat12(a_arr);
                k_pack.push(pack_beam_matrix(&k_mat));
                m_pack.push(pack_beam_matrix(&m_mat));
                a_pack.push(pack_beam_matrix(&a_mat));
            }
        }

        let z_mount = manifest.wheel_bot_z_rel_plate_m + hw.wheel_radius;
        let y_half = manifest.wheel_track_half_y_m;
        let mut mounts = [[[0.0; 3]; 2]; V2_NUM_PLATES];
        let mut has_wheel = [0i32; V2_NUM_PLATES];
        for p in 0..11 {
            if p % 2 == 0 {
                mounts[p] = [[-0.0425, y_half, z_mount], [-0.0425, -y_half, z_mount]];
                has_wheel[p] = 1;
            } else {
                // Park unused odd-plate mounts above ground AND disable via has_wheel[p] = 0 so
                // rolled plates never generate phantom contact spikes.
                mounts[p] = [[0.0, y_half, 0.50], [0.0, -y_half, 0.50]];
                has_wheel[p] = 0;
            }
        }
        let fc = manifest.front_casters_rel_p11_m;
        // Exact CY-15A Ø15.875 mm sphere center (z = -0.078545 + 0.0079375 = -0.0706075 m), matched
        // across both external_kernel_v3 (arg 70: caster_radius) and v2_coupled_gpu.rs.
        let z_front = manifest.front_caster_bot_z_rel_plate_m + manifest.front_caster_radius_m;
        mounts[11] = [[fc[0][0], fc[0][1], z_front], [fc[1][0], fc[1][1], z_front]];
        has_wheel[11] = 1;
        let _ = wheel_mounts;

        // Exact `_init_v2_rig` overrides: anchors[:, 0] = -0.004, guides[:, 0] = 0.0.
        // Note: parameters.json raw z (+0.04244/-0.03728 anchors, +0.04139/-0.03832 guides) equals
        // symmetric ±0.039859 m relative to front_plate_center_m[2] (+0.002580) & back_plate_center_m[2]
        // (+0.001535), so odd_plate_z_offset_m=0 uses symmetric ±0.039 m (0.86 mm CAD-remeasure note).
        let anchors = [
            [-0.004, 0.0285, 0.039],
            [-0.004, 0.0285, -0.039],
            [-0.004, -0.0285, 0.039],
            [-0.004, -0.0285, -0.039],
        ];
        let guides = [
            [0.0, 0.0285, 0.039],
            [0.0, 0.0285, -0.039],
            [0.0, -0.0285, 0.039],
            [0.0, -0.0285, -0.039],
        ];
        let connector_arm = [-inter_gap_m, 0.0, 0.0];

        // Wheel mid nodes & local offsets
        let mut wheel_mid_nids = [0i32; V2_NUM_WHEELS];
        let mut wheel_seg_ids = [0i32; V2_NUM_WHEELS];
        let mut delta_w_loc = [[0.0; 3]; V2_NUM_WHEELS];
        let mut w_idx = 0usize;
        for seg in 0..n_seg {
            let seg_mid = [
                0.5 * (poses[2 * seg][0] + poses[2 * seg + 1][0]),
                0.5 * (poses[2 * seg][1] + poses[2 * seg + 1][1]),
                0.5 * (poses[2 * seg][2] + poses[2 * seg + 1][2]),
            ];
            for (side_i, st) in [6usize, 5usize].iter().enumerate() {
                let nid = strip_nodes[8 * seg + st][4];
                let rel = if side_i == 0 {
                    manifest.wheel_left_rel_seg_mid_w
                } else {
                    manifest.wheel_right_rel_seg_mid_w
                };
                wheel_mid_nids[w_idx] = nid;
                wheel_seg_ids[w_idx] = seg as i32;
                delta_w_loc[w_idx] = [
                    (seg_mid[0] + rel[0]) - poses[nid as usize][0],
                    (seg_mid[1] + rel[1]) - poses[nid as usize][1],
                    (seg_mid[2] + rel[2]) - poses[nid as usize][2],
                ];
                w_idx += 1;
            }
        }
        let rest_wheel_bot_z = poses[0][2] + manifest.wheel_bot_z_rel_plate_m;

        // 48 strips & 192 virtual-work strip capsules
        let mut strip_pa_ids = [0i32; V2_NUM_STRIPS];
        let mut strip_pb_ids = [0i32; V2_NUM_STRIPS];
        let mut strip_mid_ids = [[0i32; 3]; V2_NUM_STRIPS];
        let mut clamp_off_a = [[0.0f32; 3]; V2_NUM_STRIPS];
        let mut clamp_off_b = [[0.0f32; 3]; V2_NUM_STRIPS];
        for sid in 0..V2_NUM_STRIPS {
            strip_pa_ids[sid] = strip_nodes[sid][0];
            strip_pb_ids[sid] = strip_nodes[sid][e_cnt];
            strip_mid_ids[sid] = [
                strip_nodes[sid][2],
                strip_nodes[sid][4],
                strip_nodes[sid][6],
            ];
            let tf_a = transforms[(sid * e_cnt) * 2];
            let tf_b = transforms[(sid * e_cnt + (e_cnt - 1)) * 2 + 1];
            clamp_off_a[sid] = [tf_a[0] as f32, tf_a[1] as f32, tf_a[2] as f32];
            clamp_off_b[sid] = [tf_b[0] as f32, tf_b[1] as f32, tf_b[2] as f32];
        }

        let u_vals = [0.0f32, 0.25, 0.50, 0.75, 1.0];
        let mut sc_oa = [0i32; V2_NUM_STRIP_CAPSULES];
        let mut sc_ob = [0i32; V2_NUM_STRIP_CAPSULES];
        let mut sc_u0 = [0.0f32; V2_NUM_STRIP_CAPSULES];
        let mut sc_u1 = [0.0f32; V2_NUM_STRIP_CAPSULES];
        let mut sc_i = 0usize;
        for seg in 0..n_seg {
            let oa = (2 * seg) as i32;
            let ob = (2 * seg + 1) as i32;
            for _ in 0..8 {
                for s_i in 0..4 {
                    sc_oa[sc_i] = oa;
                    sc_ob[sc_i] = ob;
                    sc_u0[sc_i] = u_vals[s_i];
                    sc_u1[sc_i] = u_vals[s_i + 1];
                    sc_i += 1;
                }
            }
        }

        let head_pts_loc = [
            [-0.078, 0.0, -0.055],
            [-0.111, 0.030, -0.044],
            [-0.111, -0.030, -0.044],
            [-0.048, -0.066, -0.0535],
            [-0.048, 0.066, -0.0535],
            [-0.145, 0.0, -0.0347],
        ];
        let tail_pts_loc = [
            [0.040, -0.068, -0.0520],
            [0.040, 0.068, -0.0520],
            [0.070, 0.0, -0.0510],
        ];
        let caster_pts_loc = [
            [fc[0][0], fc[0][1], manifest.front_caster_bot_z_rel_plate_m],
            [fc[1][0], fc[1][1], manifest.front_caster_bot_z_rel_plate_m],
        ];
        let mid_hull_bot_loc = [0.0, 0.0, -0.055];
        let grass_cap_a_loc = [[-0.030f32, 0.0, -0.012], [0.012, 0.0, -0.010]];
        let grass_cap_b_loc = [[-0.125f32, 0.0, -0.004], [0.062, 0.0, -0.010]];
        let grass_cap_r = [0.044f32, 0.044];
        let grass_cap_owner = [11i32, 0];

        let plate_com_offsets = V2_PLATE_COM_OFFSETS;
        let plate_inertias = compute_v2_plate_inertias(&hw.plate_masses);

        Self {
            manifest,
            params,
            hw,
            rest_x: poses,
            strip_nodes,
            lengths,
            transforms,
            rest_local,
            k_pack,
            m_pack,
            a_pack,
            strip_arc_lengths,
            plate_com_offsets,
            plate_inertias,
            has_wheel,
            mounts,
            anchors,
            guides,
            connector_arm,
            wheel_mid_nids,
            wheel_seg_ids,
            delta_w_loc,
            rest_wheel_bot_z,
            strip_pa_ids,
            strip_pb_ids,
            strip_mid_ids,
            clamp_off_a,
            clamp_off_b,
            sc_oa,
            sc_ob,
            sc_u0,
            sc_u1,
            head_pts_loc,
            caster_pts_loc,
            tail_pts_loc,
            mid_hull_bot_loc,
            grass_cap_a_loc,
            grass_cap_b_loc,
            grass_cap_r,
            grass_cap_owner,
        }
    }

    pub fn total_weight_n(&self) -> f64 {
        let m_plates: f64 = self.hw.plate_masses.iter().sum();
        let area = self.params.strip_width_m * self.params.strip_thickness_m;
        let len_tot: f64 = self.lengths.iter().sum();
        let m_strips = area * self.params.steel_density_kg_m3 * len_tot;
        (m_plates + m_strips) * (-self.hw.gravity_z)
    }
}

impl V2HardwareParams {
    /// Conservative asset-derated actuator limits matching
    /// `assets/cad/meshes/integrated_head_v2/parameters.json` (`0.5 N*m`, `2.0 rad/s` tendon,
    /// `0.5 N*m` yaw). Use this for hardware deployment unless an explicit validated override profile
    /// is supplied; `Default` preserves the elevated `1.77 N*m / 6.5 rad/s` sim/RL profile.
    pub fn derated_asset_defaults() -> Self {
        Self {
            yaw_torque_limit: 0.5,
            yaw_speed_limit: 2.0,
            servo_torque_limit: 0.5,
            servo_speed_limit: 2.0,
            ..Self::default()
        }
    }

    fn stress_compat_apply(&mut self, manifest: &V2ManifestJson, params: &mut V2ParametersJson) {
        self.wheel_radius = manifest.wheel_radius_m;
        self.tendon_rest_base = manifest.intra_spacing_m;
        params.strip_width_m = 0.020;
        params.strip_thickness_m = 0.00022;
        params.stress_free_bow_m = manifest.stress_free_bow_m;
        params.strip_chord_m = manifest.intra_spacing_m;
        params.inter_gap_m = manifest.inter_gap_m;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_serpworm_v2_topology_invariants() {
        let topo = SerpWormV2Topology::load_or_default(None, 0.0005).unwrap();
        assert_eq!(topo.rest_x.len(), V2_TOTAL_NODES);
        assert_eq!(topo.strip_nodes.len(), V2_NUM_STRIPS);
        assert_eq!(topo.lengths.len(), V2_NUM_STRIPS * V2_ELEMENTS_PER_STRIP);
        assert_eq!(topo.k_pack.len(), V2_NUM_STRIPS * V2_ELEMENTS_PER_STRIP);
        assert_eq!(topo.rest_local.len(), V2_NUM_STRIPS * V2_ELEMENTS_PER_STRIP);

        for x in &topo.rest_x {
            assert!(x.iter().all(|v| v.is_finite()));
        }
        for k in &topo.k_pack {
            assert!(k[0] > 0.0 && k.iter().all(|v| v.is_finite()));
        }
        for u in &topo.rest_local {
            assert!(u.iter().all(|v| v.is_finite()));
        }

        // Check clamp offset radial norm = 48.5 mm (+/- 0.2 mm)
        for c in &topo.clamp_off_a {
            let r = (c[1] as f64).hypot(c[2] as f64);
            assert!((r - 0.0485).abs() < 2e-4, "unexpected clamp radius {r}");
        }
        // Check weight (~36-38 N for PA12 6-segment assembly)
        let w = topo.total_weight_n();
        assert!(w > 34.0 && w < 42.0, "unexpected total weight {w}");

        // Check 14 active mounts (even plates 0,2,4,6,8,10 + front casters on p=11) and 10 parked odd mounts
        let mut n_active = 0usize;
        let mut n_parked = 0usize;
        for p in 0..V2_NUM_PLATES {
            for side in 0..2 {
                let z = topo.mounts[p][side][2];
                if p == 11 || p % 2 == 0 {
                    assert!(z < 0.0, "plate {p} side {side} should be active underside mount, got z={z}");
                    n_active += 1;
                } else {
                    assert!((z - 0.50).abs() < 1e-12, "odd plate {p} side {side} should be parked at z=0.50, got {z}");
                    n_parked += 1;
                }
            }
        }
        assert_eq!(n_active, 14);
        assert_eq!(n_parked, 10);

        // [P0-3] Parallel-axis head/tail inertia check & unchanged total weight parity
        assert!((topo.plate_inertias[11][1] - 3.3885828e-3).abs() < 1e-9);
        assert!((topo.plate_inertias[11][2] - 3.3885828e-3).abs() < 1e-9);
        assert!((topo.plate_inertias[0][1] - 5.1948e-4).abs() < 1e-9);
        assert!((topo.plate_inertias[1][1] - 2.16e-4).abs() < 1e-9);
        assert!((topo.total_weight_n() - 36.76163096695673).abs() < 1e-6);

        // [P0-4] V2 strip arc length (~0.10095 m) and Timoshenko edgewise shear softening
        let arc0 = topo.strip_arc_lengths[0];
        assert!((arc0 - 0.100948).abs() < 5e-4, "unexpected strip arc length {arc0}");
        let beam_mat = BeamMaterial {
            youngs_modulus: topo.params.youngs_modulus_pa,
            poisson_ratio: topo.params.poisson_ratio,
            density: topo.params.steel_density_kg_m3,
            rayleigh_alpha: topo.hw.rayleigh_alpha,
            rayleigh_beta: topo.hw.rayleigh_beta,
        };
        let beam_sec = BeamSection::Rectangular {
            width: topo.params.strip_width_m,
            thickness: topo.params.strip_thickness_m,
        };
        let (k_eb_0, _) = local_beam_matrices_with_span(
            topo.lengths[0],
            &beam_sec,
            &beam_mat,
            false,
            false,
            Some(arc0),
        );
        // k_pack[0][1] is K[1,1] (edgewise lateral bending); at clamp L_0~14.94 mm, 1+Phi_y ~ 6.59.
        let stiff_ratio_0 = k_eb_0.0[1][1] / topo.k_pack[0][1];
        assert!(stiff_ratio_0 > 6.0 && stiff_ratio_0 < 7.2, "unexpected clamp shear ratio {stiff_ratio_0}");
        let (k_eb_3, _) = local_beam_matrices_with_span(
            topo.lengths[3],
            &beam_sec,
            &beam_mat,
            false,
            false,
            Some(arc0),
        );
        // At crown L_3~10.81 mm, 1+Phi_y ~ 11.68 (mean element L_e~12.62 mm gives 1+Phi_y ~ 8.84).
        let stiff_ratio_3 = k_eb_3.0[1][1] / topo.k_pack[3][1];
        assert!(stiff_ratio_3 > 10.5 && stiff_ratio_3 < 12.8, "unexpected crown shear ratio {stiff_ratio_3}");

        // [P1-2] & [P1-7] Servo travel & real wheel mass alignment
        assert!((topo.hw.servo_min_deg - 26.0).abs() < 1e-12);
        assert!((topo.hw.servo_max_deg - 154.0).abs() < 1e-12);
        assert!((topo.hw.yaw_hard_limit_deg - 35.0).abs() < 1e-12);
        assert!((topo.hw.wheel_mass_kg - 0.0179).abs() < 1e-12);
        assert!((topo.manifest.front_caster_radius_m - 0.0079375).abs() < 1e-12);
        assert!((topo.mounts[11][0][2] - (-0.078545 + 0.0079375)).abs() < 1e-9);
        assert_eq!(topo.has_wheel, [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1]);
        let derated = V2HardwareParams::derated_asset_defaults();
        assert!((derated.servo_torque_limit - 0.5).abs() < 1e-12);
        assert!((derated.servo_speed_limit - 2.0).abs() < 1e-12);
        assert!((derated.yaw_torque_limit - 0.5).abs() < 1e-12);
    }
}
