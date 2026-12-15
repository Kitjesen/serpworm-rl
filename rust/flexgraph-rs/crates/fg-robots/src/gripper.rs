//! Archetype 8: `TendonSoftGripper` — multi-finger compliant elastomer/tendon soft gripper
//! with a prismatic wrist Z-lift (`actuator_id = 0`), cable-driven phalanges (`actuator_id = 1..=F`),
//! optional dynamic grasp object, and $C_3$ radial symmetry.

use fg_ir::{
    BeamEdgeSpec, BeamFormulation, ContactAttachment, ContactMode, ContactSiteSpec, JointEdgeSpec,
    JointType, RigidBodySpec, RigidFlexGraph, SolverHints, SymmetryElement, SymmetryGroupKind,
    SymmetryGroupSpec, TendonDriveMode, TendonEdgeSpec, TendonWaypoint,
};
use fg_math::{BeamMaterial, BeamSection, Mat3, Quat, Se3, Vec3};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Configuration for `TendonSoftGripper` (`SchurRoute::TreeChain`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GripperConfig {
    /// Number of radially arranged compliant fingers (`>= 2`, default `3`).
    pub n_fingers: usize,
    /// Articulated phalanges per finger (`>= 1`, default `2`).
    pub phalanges_per_finger: usize,
    /// Corotational elements per compliant elastomer hinge (`>= 2`, default `3`).
    pub elements_per_hinge: usize,
    /// Total finger reach length (m).
    pub finger_length_m: f64,
    /// Palm mounting radius (m).
    pub palm_radius_m: f64,
    /// Whether to include a free dynamic rigid sphere object on the floor at `x = y = 0`.
    pub dynamic_object: bool,
    /// Radius of the graspable sphere object (m).
    pub object_radius_m: f64,
    /// Mass of the graspable sphere object (kg).
    pub object_mass_kg: f64,
    /// Preferred integration timestep (s).
    pub preferred_dt: f64,
    /// Ground material profile ID (`0 = MAT_HARD_FLOOR`).
    pub material_profile_id: usize,
}

impl Default for GripperConfig {
    fn default() -> Self {
        Self {
            n_fingers: 3,
            phalanges_per_finger: 2,
            elements_per_hinge: 3,
            finger_length_m: 0.09,
            palm_radius_m: 0.032,
            dynamic_object: false,
            object_radius_m: 0.026,
            object_mass_kg: 0.045,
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

/// Cyclic $C_3$ radial symmetry around $+Z$ with invariant leading wrist-lift actuator (`id = 0`).
fn make_c3_radial_gripper_symmetry(n_fingers: usize) -> SymmetryGroupSpec {
    if n_fingers != 3 {
        return SymmetryGroupSpec::default();
    }
    let n_act = 1 + n_fingers;
    let perm = vec![0, 2, 3, 1];
    let r120 = SymmetryElement {
        name: "r120".to_string(),
        obs_perm: perm.clone(),
        obs_sign: vec![1.0; n_act],
        act_perm: perm,
        act_sign: vec![1.0; n_act],
        est_perm: Vec::new(),
        est_sign: Vec::new(),
    };
    SymmetryGroupSpec::from_generators(
        SymmetryGroupKind::Custom("C3_radial_lift1".to_string()),
        n_act,
        n_act,
        0,
        &[r120],
        3,
    )
    .expect("Gripper C3 symmetry closure must succeed")
}

/// Build the `TendonSoftGripper` rigid-flexible graph (`SchurRoute::TreeChain`).
pub fn build_tendon_soft_gripper(cfg: &GripperConfig) -> RigidFlexGraph {
    assert!(cfg.n_fingers >= 2, "n_fingers must be >= 2");
    assert!(
        cfg.phalanges_per_finger >= 1,
        "phalanges_per_finger must be >= 1"
    );
    assert!(
        cfg.elements_per_hinge >= 2,
        "elements_per_hinge must be >= 2"
    );

    let z_mount = 0.30_f64;
    let z_palm = 0.22_f64;

    let mut bodies = vec![
        RigidBodySpec {
            id: 0,
            name: "gantry_base".to_string(),
            is_fixed: true,
            mass: 0.50,
            inertia: Mat3::diag([1e-3, 1e-3, 1e-3]),
            com_local: Vec3::ZERO,
            rest_pose: Se3::new(Vec3::new(0.0, 0.0, z_mount), Quat::IDENTITY),
            collision_radius: 0.03,
            rayleigh_alpha: 0.0,
            tags: Vec::new(),
        },
        RigidBodySpec {
            id: 1,
            name: "palm".to_string(),
            is_fixed: false,
            mass: 0.14,
            inertia: Mat3::diag([8e-5, 8e-5, 1.2e-4]),
            com_local: Vec3::ZERO,
            rest_pose: Se3::new(Vec3::new(0.0, 0.0, z_palm), Quat::IDENTITY),
            collision_radius: cfg.palm_radius_m,
            rayleigh_alpha: 0.12,
            tags: Vec::new(),
        },
    ];

    let joints = vec![JointEdgeSpec {
        id: 0,
        name: "wrist_lift_z".to_string(),
        body_a: 0,
        body_b: 1,
        joint_type: JointType::Prismatic {
            axis_local_a: Vec3::EZ,
            anchor_a: Vec3::new(0.0, 0.0, z_palm - z_mount),
            anchor_b: Vec3::ZERO,
            perp_stiffness: 18_000.0,
            perp_damping: 35.0,
        },
        actuator_id: Some(0),
        kp: 240.0,
        kd: 14.0,
        torque_limit: 18.0,
        speed_limit: 1.5,
        static_friction: 0.0,
        deadband: 0.0,
        limits: Some([-0.08, 0.10]),
        implicit_coupling: true,
        solref_imp: None,
    }];

    let mut beams = Vec::with_capacity(cfg.n_fingers * cfg.phalanges_per_finger);
    let mut tendons = Vec::with_capacity(cfg.n_fingers);
    let mut contact_sites = Vec::with_capacity(
        cfg.n_fingers * cfg.phalanges_per_finger + usize::from(cfg.dynamic_object),
    );
    let seg_len = cfg.finger_length_m / (cfg.phalanges_per_finger as f64);

    let elast_sec = BeamSection::Rectangular {
        width: 0.014,
        thickness: 0.0018,
    };
    let elast_mat = BeamMaterial {
        youngs_modulus: 1.5e7,
        poisson_ratio: 0.42,
        density: 1180.0,
        rayleigh_alpha: 0.14,
        rayleigh_beta: 0.004,
    };

    for f in 0..cfg.n_fingers {
        let theta = 2.0 * PI * (f as f64) / (cfg.n_fingers as f64);
        let (sin_t, cos_t) = theta.sin_cos();
        let d_finger = Vec3::new(0.42 * cos_t, 0.42 * sin_t, -0.907).normalized();
        let q_f = frame_from_x(d_finger);
        let inward_n = Vec3::new(-0.907 * cos_t, -0.907 * sin_t, -0.42).normalized();
        let q_pad = frame_from_x(inward_n);

        let p_root = Vec3::new(
            cfg.palm_radius_m * cos_t,
            cfg.palm_radius_m * sin_t,
            z_palm - 0.010,
        );
        let mut prev_body = 1usize;
        let mut prev_pt = p_root;
        let mut wps = vec![TendonWaypoint {
            body_id: 1,
            local_pos: p_root - Vec3::new(0.0, 0.0, z_palm),
            wrap_angle_rad: 0.0,
        }];
        let mut tot_len = 0.0_f64;

        for ph in 0..cfg.phalanges_per_finger {
            let p_end = p_root + d_finger * ((ph + 1) as f64 * seg_len);
            let b_idx = bodies.len();
            let m_ph = if ph == 0 { 0.014 } else { 0.010 };
            bodies.push(RigidBodySpec {
                id: b_idx,
                name: format!("finger_{f}_ph_{ph}"),
                is_fixed: false,
                mass: m_ph,
                inertia: Mat3::diag([2e-6, 4e-6, 4e-6]),
                com_local: Vec3::ZERO,
                rest_pose: Se3::new(p_end, q_f),
                collision_radius: 0.008,
                rayleigh_alpha: 0.12,
                tags: Vec::new(),
            });

            let pose_a = bodies[prev_body].rest_pose;
            let pose_b = bodies[b_idx].rest_pose;
            let q_beam = frame_from_x(p_end - prev_pt);
            let elem_len = (p_end - prev_pt).norm().max(1e-6) / (cfg.elements_per_hinge as f64);
            let mut poses = Vec::with_capacity(cfg.elements_per_hinge + 1);
            for j in 0..=cfg.elements_per_hinge {
                let u = (j as f64) / (cfg.elements_per_hinge as f64);
                poses.push(Se3::new(prev_pt + (p_end - prev_pt) * u, q_beam));
            }
            let clamp_a = Se3::new(
                pose_a.rot.inv_rotate(prev_pt - pose_a.pos),
                pose_a.rot.conj().mul(q_beam),
            );
            let clamp_b = Se3::new(
                pose_b.rot.inv_rotate(p_end - pose_b.pos),
                pose_b.rot.conj().mul(q_beam),
            );
            let mut elem_tfs = vec![[Se3::IDENTITY, Se3::IDENTITY]; cfg.elements_per_hinge];
            elem_tfs[0][0] = clamp_a;
            elem_tfs[cfg.elements_per_hinge - 1][1] = clamp_b;

            let bid = beams.len();
            beams.push(BeamEdgeSpec {
                id: bid,
                name: format!("finger_{f}_flex_{ph}"),
                body_a: prev_body,
                clamp_a,
                body_b: Some(b_idx),
                clamp_b: Some(clamp_b),
                n_elements: cfg.elements_per_hinge,
                formulation: BeamFormulation::CorotationalEulerBernoulli,
                section: elast_sec,
                material: elast_mat,
                thin_shell_compat: false,
                prestress_frac: 0.0,
                centerline_rest_poses: poses,
                element_lengths: vec![elem_len; cfg.elements_per_hinge],
                element_transforms: Some(elem_tfs),
                interior_node_contact_radius: Some(0.004),
                enable_self_contact: false,
            });

            tot_len += seg_len;
            wps.push(TendonWaypoint {
                body_id: b_idx,
                local_pos: Vec3::new(-0.005, 0.0, 0.005),
                wrap_angle_rad: 0.0,
            });
            let cid = contact_sites.len();
            contact_sites.push(ContactSiteSpec {
                id: cid,
                name: format!("finger_{f}_pad_{ph}"),
                attachment: ContactAttachment::RigidBody { body_id: b_idx },
                local_pos: Vec3::ZERO,
                local_frame: q_pad,
                radius: 0.008,
                patch_radius: 0.006,
                mode: ContactMode::IsotropicPad {
                    mu: 1.10,
                    pivot_mu: 0.60,
                    static_mu_ratio: 1.0,
                    sdf_only: false,
                },
                material_profile_id: cfg.material_profile_id,
                solref_imp: None,
            });

            prev_body = b_idx;
            prev_pt = p_end;
        }

        let act_id = 1 + f;
        tendons.push(TendonEdgeSpec {
            id: f,
            name: format!("finger_{f}_flexor"),
            waypoints: wps,
            actuator_id: act_id,
            drive_mode: TendonDriveMode::Linear,
            rest_length: tot_len,
            slack: 0.0,
            stiffness: 1200.0,
            damping: 1.2,
            capstan_mu_theta: 0.08,
            stick_slip_enabled: true,
            servo_torque_limit: 3.5,
            servo_speed_limit: 0.22,
            servo_deadband: 0.0,
            angle_limits: [0.0, 0.045],
            solref_imp: None,
        });
    }

    if cfg.dynamic_object {
        let r_obj = cfg.object_radius_m;
        let m_obj = cfg.object_mass_kg;
        let i_obj = 0.4 * m_obj * r_obj * r_obj;
        let obj_id = bodies.len();
        bodies.push(RigidBodySpec {
            id: obj_id,
            name: "grasp_object".to_string(),
            is_fixed: false,
            mass: m_obj,
            inertia: Mat3::diag([i_obj, i_obj, i_obj]),
            com_local: Vec3::ZERO,
            rest_pose: Se3::new(Vec3::new(0.0, 0.0, r_obj), Quat::IDENTITY),
            collision_radius: r_obj,
            rayleigh_alpha: 0.10,
            tags: vec!["grasp_object".to_string()],
        });
        let cid_obj = contact_sites.len();
        contact_sites.push(ContactSiteSpec {
            id: cid_obj,
            name: "grasp_object_pad".to_string(),
            attachment: ContactAttachment::RigidBody { body_id: obj_id },
            local_pos: Vec3::ZERO,
            local_frame: Quat::IDENTITY,
            radius: r_obj,
            patch_radius: 0.6 * r_obj,
            mode: ContactMode::IsotropicPad {
                mu: 0.90,
                pivot_mu: 0.60,
                static_mu_ratio: 1.0,
                sdf_only: false,
            },
            material_profile_id: cfg.material_profile_id,
            solref_imp: None,
        });
    }

    RigidFlexGraph {
        name: if cfg.dynamic_object {
            format!("tendon_soft_gripper_dynamic_F{}", cfg.n_fingers)
        } else {
            format!("tendon_soft_gripper_F{}", cfg.n_fingers)
        },
        gravity: Vec3::new(0.0, 0.0, -9.81),
        bodies,
        beams,
        tendons,
        joints,
        contact_sites,
        symmetry: make_c3_radial_gripper_symmetry(cfg.n_fingers),
        solver_hints: SolverHints {
            preferred_dt: cfg.preferred_dt,
            rayleigh_alpha: 0.12,
            rayleigh_beta: 0.004,
            force_route: None,
        },
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    }
}
