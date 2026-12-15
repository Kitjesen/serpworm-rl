//! Archetype 9: `QuadrupedFlexSpine` — 12-DoF (or 8-DoF without abduction) articulated
//! quadruped with dual parallel compliant steel leaf-spring spine and $Z_2$ bilateral symmetry.

use fg_ir::{
    BeamEdgeSpec, BeamFormulation, ContactAttachment, ContactMode, ContactSiteSpec, JointEdgeSpec,
    JointType, RigidBodySpec, RigidFlexGraph, SolverHints, SymmetryElement, SymmetryGroupKind,
    SymmetryGroupSpec,
};
use fg_math::{BeamMaterial, BeamSection, Mat3, Quat, Se3, Vec3};
use serde::{Deserialize, Serialize};

/// Configuration for `QuadrupedFlexSpine` (`SchurRoute::TreeChain`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct QuadrupedConfig {
    /// Corotational elements along each of the two parallel leaf-spring spine beams (`>= 2`).
    pub elements_per_spine: usize,
    /// Fore-to-aft spacing between front and rear torso hubs (m).
    pub seg_pitch_m: f64,
    /// Lateral half-track distance from spine centerline to hip joints (m).
    pub track_half_width_m: f64,
    /// Whether to include hip abduction DoFs (12 actuators when `true`, 8 when `false`).
    pub include_abduction: bool,
    /// Preferred integration timestep (s).
    pub preferred_dt: f64,
    /// Ground material profile ID (`0 = MAT_HARD_FLOOR`).
    pub material_profile_id: usize,
}

impl Default for QuadrupedConfig {
    fn default() -> Self {
        Self {
            elements_per_spine: 5,
            seg_pitch_m: 0.18,
            track_half_width_m: 0.08,
            include_abduction: true,
            preferred_dt: 0.001,
            material_profile_id: 0,
        }
    }
}

fn frame_from_x(dir: Vec3) -> Quat {
    let tx = dir.normalized();
    let up = if tx.z().abs() < 0.9 { Vec3::EZ } else { Vec3::EY };
    let ty = up.cross(tx).normalized();
    let tz = tx.cross(ty);
    Quat::from_mat3(Mat3([
        [tx.x(), ty.x(), tz.x()],
        [tx.y(), ty.y(), tz.y()],
        [tx.z(), ty.z(), tz.z()],
    ]))
}

/// Build `Z2` bilateral L-R symmetry over 12 (abduction flips sign under XZ mirror) or 8 actuators.
fn make_quadruped_z2_symmetry(include_abduction: bool) -> SymmetryGroupSpec {
    let (n_act, act_perm, act_sign) = if include_abduction {
        (
            12usize,
            vec![3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8],
            vec![
                -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0,
            ],
        )
    } else {
        (8usize, vec![2, 3, 0, 1, 6, 7, 4, 5], vec![1.0; 8])
    };
    let refl = SymmetryElement {
        name: "lr_mirror".to_string(),
        obs_perm: act_perm.clone(),
        obs_sign: act_sign.clone(),
        act_perm,
        act_sign,
        est_perm: (0..7).collect(),
        est_sign: vec![1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0],
    };
    SymmetryGroupSpec::from_generators(SymmetryGroupKind::Z2Bilateral, n_act, n_act, 7, &[refl], 2)
        .expect("Quadruped Z2 symmetry closure must succeed")
}

/// Build the `QuadrupedFlexSpine` rigid-flexible graph (`SchurRoute::TreeChain`).
pub fn build_quadruped_flex_spine(cfg: &QuadrupedConfig) -> RigidFlexGraph {
    assert!(
        cfg.elements_per_spine >= 2,
        "elements_per_spine must be >= 2"
    );

    let z_torso = 0.145_f64;
    let z_hip = z_torso - 0.015;
    let z_thigh = 0.095_f64;
    let z_shin = 0.042_f64;

    let mut bodies = Vec::new();
    let mut joints = Vec::new();
    let mut contact_sites = Vec::new();
    let mut torso_ids = [0usize; 2];
    let mut next_act_id = 0usize;
    let q_neg_x = Quat::from_mat3(Mat3([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]));

    for (seg_idx, x_t) in [0.0_f64, -cfg.seg_pitch_m].into_iter().enumerate() {
        let tid = bodies.len();
        torso_ids[seg_idx] = tid;
        bodies.push(RigidBodySpec {
            id: tid,
            name: if seg_idx == 0 {
                "torso_front".to_string()
            } else {
                "torso_rear".to_string()
            },
            is_fixed: false,
            mass: 0.45,
            inertia: Mat3::diag([0.0008, 0.0010, 0.0012]),
            com_local: Vec3::ZERO,
            rest_pose: Se3::new(Vec3::new(x_t, 0.0, z_torso), Quat::IDENTITY),
            collision_radius: 0.045,
            rayleigh_alpha: 0.08,
            tags: vec![if seg_idx == 0 {
                "torso_front".to_string()
            } else {
                "torso_rear".to_string()
            }],
        });

        let cid_belly = contact_sites.len();
        contact_sites.push(ContactSiteSpec {
            id: cid_belly,
            name: format!("torso_{seg_idx}_belly_pad"),
            attachment: ContactAttachment::RigidBody { body_id: tid },
            local_pos: Vec3::new(0.0, 0.0, -0.025),
            local_frame: Quat::IDENTITY,
            radius: 0.020,
            patch_radius: 0.020,
            mode: ContactMode::IsotropicPad {
                mu: 0.55,
                pivot_mu: 0.40,
                static_mu_ratio: 1.0,
                sdf_only: false,
            },
            material_profile_id: cfg.material_profile_id,
            solref_imp: None,
        });

        for (side_lbl, y_sgn) in [("L", 1.0_f64), ("R", -1.0_f64)] {
            let y_leg = y_sgn * cfg.track_half_width_m;
            let (hip_parent, hip_anchor) = if cfg.include_abduction {
                let hip_abd_id = bodies.len();
                bodies.push(RigidBodySpec {
                    id: hip_abd_id,
                    name: format!("torso{seg_idx}_hip_{side_lbl}"),
                    is_fixed: false,
                    mass: 0.035,
                    inertia: Mat3::diag([2e-5, 2e-5, 2e-5]),
                    com_local: Vec3::ZERO,
                    rest_pose: Se3::new(Vec3::new(x_t, y_leg, z_hip), Quat::IDENTITY),
                    collision_radius: 0.015,
                    rayleigh_alpha: 0.08,
                    tags: vec![side_lbl.to_string()],
                });
                let abd_act = next_act_id;
                next_act_id += 1;
                let jid = joints.len();
                joints.push(JointEdgeSpec {
                    id: jid,
                    name: format!("hip_abd_joint_{seg_idx}_{side_lbl}"),
                    body_a: tid,
                    body_b: hip_abd_id,
                    joint_type: JointType::Revolute {
                        axis_local_a: Vec3::EX,
                        anchor_a: Vec3::new(0.0, y_leg, z_hip - z_torso),
                        anchor_b: Vec3::ZERO,
                        pos_stiffness: 15_000.0,
                        pos_damping: 20.0,
                        align_stiffness: 40.0,
                        align_damping: 0.30,
                    },
                    actuator_id: Some(abd_act),
                    kp: 16.0,
                    kd: 0.30,
                    torque_limit: 2.4,
                    speed_limit: 7.0,
                    static_friction: 0.02,
                    deadband: 0.0,
                    limits: Some([-0.45, 0.45]),
                    implicit_coupling: true,
                    solref_imp: None,
                });
                (hip_abd_id, Vec3::new(0.0, 0.0, z_thigh - z_hip))
            } else {
                (tid, Vec3::new(0.0, y_leg, z_thigh - z_torso))
            };

            let thigh_id = bodies.len();
            bodies.push(RigidBodySpec {
                id: thigh_id,
                name: format!("torso{seg_idx}_thigh_{side_lbl}"),
                is_fixed: false,
                mass: 0.07,
                inertia: Mat3::diag([0.00006, 0.00008, 0.00004]),
                com_local: Vec3::ZERO,
                rest_pose: Se3::new(Vec3::new(x_t, y_leg, z_thigh), Quat::IDENTITY),
                collision_radius: 0.015,
                rayleigh_alpha: 0.08,
                tags: vec![side_lbl.to_string()],
            });
            let hip_act = next_act_id;
            next_act_id += 1;
            let jid_hip = joints.len();
            joints.push(JointEdgeSpec {
                id: jid_hip,
                name: format!("hip_joint_{seg_idx}_{side_lbl}"),
                body_a: hip_parent,
                body_b: thigh_id,
                joint_type: JointType::Revolute {
                    axis_local_a: Vec3::EY,
                    anchor_a: hip_anchor,
                    anchor_b: Vec3::ZERO,
                    pos_stiffness: 15_000.0,
                    pos_damping: 20.0,
                    align_stiffness: 35.0,
                    align_damping: 0.25,
                },
                actuator_id: Some(hip_act),
                kp: 14.0,
                kd: 0.25,
                torque_limit: 2.4,
                speed_limit: 7.0,
                static_friction: 0.02,
                deadband: 0.0,
                limits: Some([-0.8, 0.8]),
                implicit_coupling: true,
                solref_imp: None,
            });

            let cid_knee = contact_sites.len();
            contact_sites.push(ContactSiteSpec {
                id: cid_knee,
                name: format!("knee_{seg_idx}_{side_lbl}_pad"),
                attachment: ContactAttachment::RigidBody { body_id: thigh_id },
                local_pos: Vec3::new(0.0, 0.0, -0.045),
                local_frame: Quat::IDENTITY,
                radius: 0.012,
                patch_radius: 0.012,
                mode: ContactMode::IsotropicPad {
                    mu: 0.60,
                    pivot_mu: 0.45,
                    static_mu_ratio: 1.0,
                    sdf_only: false,
                },
                material_profile_id: cfg.material_profile_id,
                solref_imp: None,
            });

            let shin_id = bodies.len();
            bodies.push(RigidBodySpec {
                id: shin_id,
                name: format!("torso{seg_idx}_shin_{side_lbl}"),
                is_fixed: false,
                mass: 0.05,
                inertia: Mat3::diag([0.00004, 0.00005, 0.00003]),
                com_local: Vec3::ZERO,
                rest_pose: Se3::new(Vec3::new(x_t, y_leg, z_shin), Quat::IDENTITY),
                collision_radius: 0.012,
                rayleigh_alpha: 0.08,
                tags: vec![side_lbl.to_string()],
            });
            let knee_act = next_act_id;
            next_act_id += 1;
            let jid_knee = joints.len();
            joints.push(JointEdgeSpec {
                id: jid_knee,
                name: format!("knee_joint_{seg_idx}_{side_lbl}"),
                body_a: thigh_id,
                body_b: shin_id,
                joint_type: JointType::Revolute {
                    axis_local_a: Vec3::EY,
                    anchor_a: Vec3::new(0.0, 0.0, z_shin - z_thigh),
                    anchor_b: Vec3::ZERO,
                    pos_stiffness: 14_000.0,
                    pos_damping: 18.0,
                    align_stiffness: 30.0,
                    align_damping: 0.20,
                },
                actuator_id: Some(knee_act),
                kp: 10.0,
                kd: 0.20,
                torque_limit: 1.8,
                speed_limit: 7.0,
                static_friction: 0.015,
                deadband: 0.0,
                limits: Some([-1.0, 1.0]),
                implicit_coupling: true,
                solref_imp: None,
            });

            let cid_foot = contact_sites.len();
            contact_sites.push(ContactSiteSpec {
                id: cid_foot,
                name: format!("foot_{seg_idx}_{side_lbl}"),
                attachment: ContactAttachment::RigidBody { body_id: shin_id },
                local_pos: Vec3::new(0.0, 0.0, -0.028),
                local_frame: q_neg_x,
                radius: 0.012,
                patch_radius: 0.014,
                mode: ContactMode::IsotropicPad {
                    mu: 0.90,
                    pivot_mu: 0.60,
                    static_mu_ratio: 1.12,
                    sdf_only: false,
                },
                material_profile_id: cfg.material_profile_id,
                solref_imp: None,
            });
        }
    }

    // Dual parallel compliant steel leaf-spring spine connecting torso_front -> torso_rear
    let mut beams = Vec::with_capacity(2);
    let ta = torso_ids[0];
    let tb = torso_ids[1];
    let pose_a = bodies[ta].rest_pose;
    let pose_b = bodies[tb].rest_pose;
    let leaf_sec = BeamSection::Rectangular {
        width: 0.018,
        thickness: 0.0008,
    };
    let leaf_mat = BeamMaterial {
        youngs_modulus: 200e9,
        poisson_ratio: 0.3,
        density: 7850.0,
        rayleigh_alpha: 0.08,
        rayleigh_beta: 0.001,
    };

    for (bid, (y_off, lbl)) in [(0.025_f64, "L"), (-0.025_f64, "R")].into_iter().enumerate() {
        let pa = Vec3::new(pose_a.pos.x() - 0.030, y_off, z_torso);
        let pb = Vec3::new(pose_b.pos.x() + 0.030, y_off, z_torso);
        let q_beam = frame_from_x(pb - pa);
        let elem_len = (pb - pa).norm().max(1e-6) / (cfg.elements_per_spine as f64);
        let mut poses = Vec::with_capacity(cfg.elements_per_spine + 1);
        for j in 0..=cfg.elements_per_spine {
            let u = (j as f64) / (cfg.elements_per_spine as f64);
            poses.push(Se3::new(pa + (pb - pa) * u, q_beam));
        }
        let clamp_a = Se3::new(
            pose_a.rot.inv_rotate(pa - pose_a.pos),
            pose_a.rot.conj().mul(q_beam),
        );
        let clamp_b = Se3::new(
            pose_b.rot.inv_rotate(pb - pose_b.pos),
            pose_b.rot.conj().mul(q_beam),
        );
        let mut elem_tfs = vec![[Se3::IDENTITY, Se3::IDENTITY]; cfg.elements_per_spine];
        elem_tfs[0][0] = clamp_a;
        elem_tfs[cfg.elements_per_spine - 1][1] = clamp_b;

        beams.push(BeamEdgeSpec {
            id: bid,
            name: format!("quad_spine_{lbl}"),
            body_a: ta,
            clamp_a,
            body_b: Some(tb),
            clamp_b: Some(clamp_b),
            n_elements: cfg.elements_per_spine,
            formulation: BeamFormulation::CorotationalEulerBernoulli,
            section: leaf_sec,
            material: leaf_mat,
            thin_shell_compat: false,
            prestress_frac: 0.0,
            centerline_rest_poses: poses,
            element_lengths: vec![elem_len; cfg.elements_per_spine],
            element_transforms: Some(elem_tfs),
            interior_node_contact_radius: None,
            enable_self_contact: false,
        });
    }

    RigidFlexGraph {
        name: "quadruped_flex_spine".to_string(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        bodies,
        beams,
        tendons: Vec::new(),
        joints,
        contact_sites,
        symmetry: make_quadruped_z2_symmetry(cfg.include_abduction),
        solver_hints: SolverHints {
            preferred_dt: cfg.preferred_dt,
            rayleigh_alpha: 0.08,
            rayleigh_beta: 0.001,
            force_route: None,
        },
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    }
}
