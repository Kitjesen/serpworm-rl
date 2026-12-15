//! Integration & numerical physics verification suite for `fg-solver`.

use fg_contact::{BarrierKind, IpcBarrierConfig, LcpSolverConfig, LcpSolverMethod};
#[cfg(feature = "parry-mesh")]
use fg_ir::{ColliderGeometry, MeshColliderSpec};
use fg_ir::{
    BeamEdgeSpec, BeamFormulation, ContactAttachment, ContactMode, ContactSiteSpec, JointEdgeSpec,
    JointType, RigidBodySpec, RigidFlexGraph, SchurRoute, TendonDriveMode, TendonEdgeSpec,
    TendonWaypoint,
};
use fg_math::{BeamMaterial, BeamSection, Mat3, Quat, Se3, SolRefImp, Vec3, Vec6};
use fg_sdf::{
    CrossSection, FunnelConfig, MaterialLibrary, PlaneSdf, RadiusProfile, SdfField, SplineKind,
    SplineTubeSdf, TubeWallMode, WorldSdf, MAT_ACRYLIC_WALL, MAT_HARD_FLOOR,
};
use fg_solver::{ContactBackend, FlexGraphWorld, IntegratorKind, SolverConfig};
use std::sync::Arc;

fn make_body(id: usize, pos: Vec3, is_fixed: bool, mass: f64, inertia_diag: [f64; 3]) -> RigidBodySpec {
    RigidBodySpec {
        id,
        name: format!("body_{id}"),
        is_fixed,
        mass,
        inertia: Mat3::diag(inertia_diag),
        com_local: Vec3::ZERO,
        rest_pose: Se3::new(pos, Quat::IDENTITY),
        collision_radius: 0.015,
        rayleigh_alpha: 0.05,
        tags: Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn make_curved_steel_strip(
    id: usize,
    body_a: usize,
    body_b: usize,
    p_a: Vec3,
    p_b: Vec3,
    n_el: usize,
    bow: f64,
    alpha: f64,
    beta: f64,
) -> BeamEdgeSpec {
    let mut poses = Vec::with_capacity(n_el + 1);
    for i in 0..=n_el {
        let u = i as f64 / n_el as f64;
        let pos = p_a + (p_b - p_a) * u + Vec3::new(0.0, 0.0, 4.0 * bow * u * (1.0 - u));
        let tang = ((p_b - p_a) + Vec3::new(0.0, 0.0, 4.0 * bow * (1.0 - 2.0 * u))).normalized();
        let width_ax = Vec3::EY;
        let norm_ax = tang.cross(width_ax).normalized();
        let q = Quat::from_mat3(Mat3::from_cols(tang, width_ax, norm_ax));
        poses.push(Se3::new(pos, q));
    }
    BeamEdgeSpec {
        id,
        name: format!("strip_{id}"),
        body_a,
        clamp_a: Se3::new(Vec3::ZERO, poses[0].rot),
        body_b: Some(body_b),
        clamp_b: Some(Se3::new(Vec3::ZERO, poses[n_el].rot)),
        n_elements: n_el,
        formulation: BeamFormulation::CorotationalEulerBernoulli,
        section: BeamSection::Rectangular {
            width: 0.016,
            thickness: 0.0002,
        },
        material: BeamMaterial {
            rayleigh_alpha: alpha,
            rayleigh_beta: beta,
            ..BeamMaterial::SPRING_STEEL
        },
        thin_shell_compat: true,
        prestress_frac: 0.0,
        centerline_rest_poses: poses,
        element_lengths: Vec::new(),
        element_transforms: None,
        interior_node_contact_radius: None,
        enable_self_contact: false,
    }
}

#[test]
fn test_free_flight_momentum_and_quat_norm_conservation() {
    // Torque-free anisotropic rigid body tumbling in 3D zero-gravity vacuum + 0 Rayleigh damping
    for integrator in [
        IntegratorKind::DampedNewtonEuler,
        IntegratorKind::NewmarkBeta {
            beta: 0.25,
            gamma: 0.50,
        },
        IntegratorKind::Bdf2,
    ] {
        let mut body = make_body(0, Vec3::new(0.1, -0.2, 0.5), false, 0.45, [0.002, 0.005, 0.009]);
        body.rayleigh_alpha = 0.0;
        let graph = RigidFlexGraph {
            name: "free_tumbler".into(),
            gravity: Vec3::ZERO,
            bodies: vec![body],
            beams: Vec::new(),
            tendons: Vec::new(),
            joints: Vec::new(),
            contact_sites: Vec::new(),
            symmetry: Default::default(),
            solver_hints: Default::default(),
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        };
        let cfg = SolverConfig {
            integrator,
            contact: ContactBackend::None,
            world_fixed_inertia: false,
            use_strain_jacobian: true,
            newton_tol: 1e-11,
            ..SolverConfig::default()
        };
        let mut world = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), cfg).unwrap();
        world.state.vels[0] = Vec6::from_parts(Vec3::new(0.8, -0.4, 0.3), Vec3::new(3.0, -5.0, 2.0));
        let budget0 = world.energy_and_momentum();

        let dt = 0.002;
        let mut max_q_err = 0.0_f64;
        for _ in 0..250 {
            let diag = world.step(dt).expect("free flight step ok");
            max_q_err = max_q_err.max(diag.max_quat_norm_err);
            assert!(
                diag.residual_inf < 1e-10,
                "{integrator:?} residual_inf = {:e}",
                diag.residual_inf
            );
        }
        let budget1 = world.energy_and_momentum();
        let lin_err = (budget1.linear_momentum - budget0.linear_momentum).norm();
        let ang_err = (budget1.angular_momentum - budget0.angular_momentum).norm();

        assert!(
            max_q_err < 1e-13,
            "{integrator:?} quat norm err = {max_q_err:e}"
        );
        assert!(
            lin_err < 1e-12,
            "{integrator:?} linear momentum drift = {lin_err:e}"
        );
        // DampedNewtonEuler uses exact world angular-momentum residual (I_w(q_{n+1}) w_{n+1} - L_n)/dt = 0!
        if matches!(integrator, IntegratorKind::DampedNewtonEuler) {
            assert!(
                ang_err < 1e-11,
                "DampedNewtonEuler angular momentum drift = {ang_err:e}"
            );
        } else {
            assert!(
                ang_err < 5e-4,
                "{integrator:?} 3D tumbling angular momentum drift = {ang_err:e}"
            );
        }
    }
}

#[test]
fn test_damped_newton_large_dt_stiff_corotational_steel_beam() {
    // 200 GPa thin spring-steel arched ribbon connecting two plates driven by tendon at large dt = 2 ms
    let p0 = Vec3::new(0.0, 0.0, 0.15);
    let p1 = Vec3::new(0.12, 0.0, 0.15);
    let strip = make_curved_steel_strip(0, 0, 1, p0, p1, 8, 0.035, 0.05, 0.002);
    let tendon = TendonEdgeSpec {
        id: 0,
        name: "t0".into(),
        actuator_id: 0,
        waypoints: vec![
            TendonWaypoint {
                body_id: 0,
                local_pos: Vec3::new(0.0, 0.02, 0.0),
                wrap_angle_rad: 0.0,
            },
            TendonWaypoint {
                body_id: 1,
                local_pos: Vec3::new(0.0, 0.02, 0.0),
                wrap_angle_rad: 0.0,
            },
        ],
        drive_mode: TendonDriveMode::Linear,
        rest_length: 0.12,
        slack: 0.0,
        stiffness: 1500.0,
        damping: 0.5,
        capstan_mu_theta: 0.0,
        stick_slip_enabled: false,
        servo_torque_limit: 5.0,
        servo_speed_limit: 0.2,
        servo_deadband: 0.0,
        angle_limits: [0.0, 0.04],
        solref_imp: None,
    };

    for integrator in [
        IntegratorKind::DampedNewtonEuler,
        IntegratorKind::NewmarkBeta {
            beta: 0.25,
            gamma: 0.50,
        },
        IntegratorKind::Bdf2,
    ] {
        let graph = RigidFlexGraph {
            name: "stiff_steel_pair".into(),
            gravity: Vec3::ZERO,
            bodies: vec![
                make_body(0, p0, false, 0.28, [4.5e-4, 2.5e-4, 2.5e-4]),
                make_body(1, p1, false, 0.28, [4.5e-4, 2.5e-4, 2.5e-4]),
            ],
            beams: vec![strip.clone()],
            tendons: vec![tendon.clone()],
            joints: Vec::new(),
            contact_sites: Vec::new(),
            symmetry: Default::default(),
            solver_hints: Default::default(),
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        };
        let cfg = SolverConfig {
            integrator,
            contact: ContactBackend::None,
            use_strain_jacobian: true,
            world_fixed_inertia: false,
            newton_max_iters: 30,
            newton_tol: 1e-10,
            ..SolverConfig::default()
        };
        let mut world = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), cfg).unwrap();
        world.set_tendon_targets(&[0.012]);

        let dt = 0.002; // 8x larger than baseline GPUCore dt=0.25ms!
        for step in 0..30 {
            let diag = world.step(dt).expect("stiff steel Newton step ok");
            // On E=200 GPa steel (K_axial ~ 4.3e7 N/m), FP64 1-ULP force floor is ~3e-9 N (rel < 1e-14)
            assert!(
                diag.residual_inf < 1e-8,
                "{integrator:?} step {step}: residual_inf = {:e}",
                diag.residual_inf
            );
            assert!(diag.max_quat_norm_err < 1e-13);
        }
        // Plates must pull closer under tendon retraction!
        let sep_final = (world.state.poses[1].pos - world.state.poses[0].pos).norm();
        assert!(
            sep_final < 0.119,
            "{integrator:?}: expected steel arch compression, sep_final={sep_final}"
        );
    }
}

#[test]
fn test_der_cantilever_catheter_with_capstan_tendon_in_3d_spline_tube() {
    // Fixed-base Nitinol DER cantilever rod with 10 elements + interior SDF contact inside a 3D curved SplineTubeSdf
    let n_el = 10;
    let l_tot = 0.25;
    let dl = l_tot / n_el as f64;
    let poses: Vec<Se3> = (0..=n_el)
        .map(|i| Se3::new(Vec3::new(i as f64 * dl, 0.0, 0.0), Quat::IDENTITY))
        .collect();
    let der_beam = BeamEdgeSpec {
        id: 0,
        name: "nitinol_der".into(),
        body_a: 0,
        clamp_a: Se3::IDENTITY,
        body_b: None, // free cantilever tip!
        clamp_b: None,
        n_elements: n_el,
        formulation: BeamFormulation::DiscreteElasticRod,
        section: BeamSection::HollowCircular {
            outer_radius: 0.0025,
            inner_radius: 0.0015,
        },
        material: BeamMaterial::NITINOL,
        thin_shell_compat: false,
        prestress_frac: 0.0,
        centerline_rest_poses: poses,
        element_lengths: Vec::new(),
        element_transforms: None,
        interior_node_contact_radius: Some(0.0025),
        enable_self_contact: false,
    };

    let graph = RigidFlexGraph {
        name: "der_endoscope".into(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        bodies: vec![make_body(0, Vec3::ZERO, true, 1.0, [1e-2, 1e-2, 1e-2])],
        beams: vec![der_beam],
        tendons: Vec::new(),
        joints: Vec::new(),
        contact_sites: Vec::new(),
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };

    // 3D curved SplineTubeSdf surrounding the catheter
    let ctrl = vec![
        Vec3::new(-0.05, 0.0, 0.0),
        Vec3::new(0.10, 0.0, 0.0),
        Vec3::new(0.25, 0.03, -0.01),
        Vec3::new(0.40, 0.08, -0.02),
    ];
    let tube = SplineTubeSdf::new(
        ctrl,
        SplineKind::CatmullRom { tension: 0.5 },
        RadiusProfile::Constant(0.015),
        CrossSection::Circular,
        TubeWallMode::InteriorCavity,
        FunnelConfig::NONE,
        MAT_ACRYLIC_WALL,
        64,
    );
    let mut sdf = WorldSdf::new(MaterialLibrary::standard());
    sdf.add_unbounded(Arc::new(tube));

    let cfg = SolverConfig {
        integrator: IntegratorKind::LinearlyImplicitEuler,
        contact: ContactBackend::Arpc { implicit: true },
        ..SolverConfig::default()
    };
    let mut world = FlexGraphWorld::new(graph, sdf, cfg).unwrap();
    for _ in 0..80 {
        let diag = world.step(0.001).expect("DER catheter step ok");
        assert!(!diag.failed);
        assert!(diag.max_quat_norm_err < 1e-13);
    }
    // Tip must sag slightly under gravity while remaining strictly inside the 15 mm lumen!
    let tip_id = *world.analysis.indexing.beam_maps[0]
        .free_node_ids
        .last()
        .unwrap();
    let tip_pos = world.state.poses[tip_id].pos;
    assert!(tip_pos.z() < 0.0, "expected gravity sag, tip z={}", tip_pos.z());
    assert!(
        tip_pos.z() > -0.025,
        "catheter tip escaped tube lumen: z={}",
        tip_pos.z()
    );
}

#[test]
fn test_cyclic_tensegrity_6bar_sparse_general_implicit_stepping() {
    // Classic 6-strut cyclic icosahedral tensegrity graph (6 free bodies, 12 cyclic implicit cables, beta_1 = 7)
    let r = 0.08;
    let centers = [
        Vec3::new(r, 0.0, 0.16),
        Vec3::new(-r, 0.0, 0.16),
        Vec3::new(0.0, r, 0.16),
        Vec3::new(0.0, -r, 0.16),
        Vec3::new(0.0, 0.0, 0.16 + r),
        Vec3::new(0.0, 0.0, 0.16 - r),
    ];
    let bodies: Vec<_> = centers
        .iter()
        .enumerate()
        .map(|(i, &p)| make_body(i, p, false, 0.12, [1.5e-4, 1.5e-4, 1.5e-4]))
        .collect();
    let edges = [
        (0, 2), (0, 3), (0, 4), (0, 5),
        (1, 2), (1, 3), (1, 4), (1, 5),
        (2, 4), (2, 5), (3, 4), (3, 5),
    ];
    let joints: Vec<_> = edges
        .iter()
        .enumerate()
        .map(|(id, &(a, b))| {
            let d = (centers[b] - centers[a]).norm();
            JointEdgeSpec {
                id,
                name: format!("cable_{id}"),
                body_a: a,
                body_b: b,
                joint_type: JointType::CableSpring {
                    anchor_a: Vec3::ZERO,
                    anchor_b: Vec3::ZERO,
                    rest_length: d * 0.96, // slight pretension
                    stiffness: 600.0,
                    damping: 2.0,
                    compression_allowed: true,
                },
                actuator_id: None,
                kp: 0.0,
                kd: 0.0,
                torque_limit: 0.0,
                speed_limit: 0.0,
                static_friction: 0.0,
                deadband: 0.0,
                limits: None,
                implicit_coupling: true,
                solref_imp: None,
            }
        })
        .collect();
    let sites: Vec<_> = (0..6)
        .map(|bi| ContactSiteSpec {
            id: bi,
            name: format!("pad_{bi}"),
            attachment: ContactAttachment::RigidBody { body_id: bi },
            local_pos: Vec3::ZERO,
            local_frame: Quat::IDENTITY,
            radius: 0.02,
            patch_radius: 0.008,
            mode: ContactMode::IsotropicPad {
                mu: 0.7,
                pivot_mu: 0.3,
                static_mu_ratio: 1.1,
                sdf_only: false,
            },
            material_profile_id: MAT_HARD_FLOOR,
            solref_imp: None,
        })
        .collect();

    let graph = RigidFlexGraph {
        name: "tensegrity_6bar".into(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        bodies,
        beams: Vec::new(),
        tendons: Vec::new(),
        joints,
        contact_sites: sites,
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };
    let mut world = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), SolverConfig::default()).unwrap();
    assert_eq!(world.analysis.route, SchurRoute::SparseGeneral);
    assert_eq!(world.analysis.cyclomatic_number, 7);

    for _ in 0..100 {
        let diag = world.step(0.001).expect("tensegrity sparse LDL^T step ok");
        assert!(!diag.failed);
        assert!(diag.max_quat_norm_err < 1e-13);
    }
    // Bottom node settled onto ground without falling through z = 0
    assert!(world.state.poses[5].pos.z() > 0.005);
}

#[test]
fn test_delassus_lcp_stick_and_slip_on_inclined_plane() {
    // Sloped plane tilted by 20 degrees (tan 20 deg ~ 0.364)
    let theta = 20.0_f64.to_radians();
    let normal = Vec3::new(theta.sin(), 0.0, theta.cos()).normalized();
    let mut sdf = WorldSdf::new(MaterialLibrary::standard());
    sdf.add_unbounded(Arc::new(PlaneSdf::new(Vec3::ZERO, normal, MAT_HARD_FLOOR)));

    let run_slope = |mu: f64, method: LcpSolverMethod| -> f64 {
        let down = Vec3::new(theta.cos(), 0.0, -theta.sin());
        // 2-foot flat block aligned with the 20-deg slope (prevents rolling, isolates pure stick vs slide!)
        let mut body = make_body(0, normal * 0.0195, false, 0.5, [2e-3, 2e-3, 2e-3]);
        body.rest_pose.rot = Quat::from_axis_angle(Vec3::EY, theta);
        let pos0 = body.rest_pose.pos;
        let graph = RigidFlexGraph {
            name: "slope_block".into(),
            gravity: Vec3::new(0.0, 0.0, -9.81),
            bodies: vec![body],
            beams: Vec::new(),
            tendons: Vec::new(),
            joints: Vec::new(),
            contact_sites: vec![
                ContactSiteSpec {
                    id: 0,
                    name: "foot_front".into(),
                    attachment: ContactAttachment::RigidBody { body_id: 0 },
                    local_pos: Vec3::new(0.04, 0.0, 0.0),
                    local_frame: Quat::IDENTITY,
                    radius: 0.02,
                    patch_radius: 0.0,
                    mode: ContactMode::IsotropicPad {
                        mu,
                        pivot_mu: 0.0,
                        static_mu_ratio: 1.0,
                        sdf_only: false,
                    },
                    material_profile_id: MAT_HARD_FLOOR,
                    solref_imp: None,
                },
                ContactSiteSpec {
                    id: 1,
                    name: "foot_rear".into(),
                    attachment: ContactAttachment::RigidBody { body_id: 0 },
                    local_pos: Vec3::new(-0.04, 0.0, 0.0),
                    local_frame: Quat::IDENTITY,
                    radius: 0.02,
                    patch_radius: 0.0,
                    mode: ContactMode::IsotropicPad {
                        mu,
                        pivot_mu: 0.0,
                        static_mu_ratio: 1.0,
                        sdf_only: false,
                    },
                    material_profile_id: MAT_HARD_FLOOR,
                    solref_imp: None,
                },
            ],
            symmetry: Default::default(),
            solver_hints: Default::default(),
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        };
        let cfg = SolverConfig {
            integrator: IntegratorKind::LinearlyImplicitEuler,
            contact: ContactBackend::DelassusLcp {
                lcp: LcpSolverConfig {
                    method,
                    max_iters: 300,
                    tol: 1e-10,
                    compliance_reg: 1e-6,
                    ..LcpSolverConfig::default()
                },
                dedup_radius: 0.002,
                baumgarte_beta: 0.2,
            },
            ..SolverConfig::default()
        };
        let mut world = FlexGraphWorld::new(graph, WorldSdf::new(MaterialLibrary::standard()), cfg).unwrap();
        world.sdf.add_unbounded(Arc::new(PlaneSdf::new(Vec3::ZERO, normal, MAT_HARD_FLOOR)));

        for step in 0..80 {
            let diag = world.step(0.002).expect("Delassus LCP step ok");
            assert!(
                diag.lcp_residual < 1e-7,
                "mu={mu} method={method:?} step={step} iters={} LCP residual = {:e}",
                diag.lcp_iters,
                diag.lcp_residual
            );
        }
        (world.state.poses[0].pos - pos0).dot(down)
    };

    let disp_stick = run_slope(0.80, LcpSolverMethod::AlartCurnierNewton);
    let disp_slide = run_slope(0.05, LcpSolverMethod::BlockPgs);
    assert!(
        disp_stick.abs() < 1e-3,
        "high-friction block should stick on 20-deg slope: disp={disp_stick}"
    );
    assert!(
        disp_slide > 0.015,
        "low-friction block should slide down 20-deg slope: disp={disp_slide}"
    );
}

#[test]
fn test_ipc_sdf_barrier_and_accd_non_tunneling_impact() {
    // Fast downward projectile body approaching z = 0 under IPC log-barrier + conservative ACCD
    let graph = RigidFlexGraph {
        name: "ipc_drop".into(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        bodies: vec![make_body(0, Vec3::new(0.0, 0.0, 0.04), false, 0.2, [1e-4, 1e-4, 1e-4])],
        beams: Vec::new(),
        tendons: Vec::new(),
        joints: Vec::new(),
        contact_sites: vec![ContactSiteSpec {
            id: 0,
            name: "ball".into(),
            attachment: ContactAttachment::RigidBody { body_id: 0 },
            local_pos: Vec3::ZERO,
            local_frame: Quat::IDENTITY,
            radius: 0.01,
            patch_radius: 0.0,
            mode: ContactMode::IsotropicPad {
                mu: 0.3,
                pivot_mu: 0.0,
                static_mu_ratio: 1.0,
                sdf_only: true,
            },
            material_profile_id: MAT_HARD_FLOOR,
            solref_imp: None,
        }],
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };
    let cfg = SolverConfig {
        integrator: IntegratorKind::DampedNewtonEuler,
        contact: ContactBackend::SdfBarrier {
            barrier: IpcBarrierConfig {
                kind: BarrierKind::IpcLogBarrier,
                stiffness: 5.0e4,
                d_hat: 0.01,
                thickness: 0.01,
                mollifier_eps_x: 1e-5,
            },
            mu: 0.3,
            friction_eps_v: 1e-2,
            use_ccd: true,
        },
        enable_ccd_clamping: true,
        newton_max_iters: 25,
        newton_tol: 1e-8,
        ..SolverConfig::default()
    };
    let mut world = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), cfg).unwrap();
    // Shoot downward fast enough to tunnel through z = 0 in a single 5 ms step without CCD!
    world.state.vels[0] = Vec6::from_parts(Vec3::new(0.0, 0.0, -15.0), Vec3::ZERO);

    for _ in 0..15 {
        let _diag = world.step(0.005).expect("IPC CCD step ok");
        let phi = world.sdf.query(world.state.poses[0].pos).phi;
        assert!(
            phi > 0.01,
            "IPC + ACCD violated zero-interpenetration invariant: phi={phi} <= r=0.01"
        );
    }
}

#[test]
fn test_rayon_batch_stepping_matches_sequential_bit_for_bit() {
    let p0 = Vec3::new(0.0, 0.0, 0.10);
    let p1 = Vec3::new(0.12, 0.0, 0.10);
    let make_world = |target: f64| {
        let strip = make_curved_steel_strip(0, 0, 1, p0, p1, 6, 0.03, 0.05, 0.002);
        let graph = RigidFlexGraph {
            name: "batch_env".into(),
            gravity: Vec3::new(0.0, 0.0, -9.81),
            bodies: vec![
                make_body(0, p0, false, 0.28, [4e-4, 2.5e-4, 2.5e-4]),
                make_body(1, p1, false, 0.28, [4e-4, 2.5e-4, 2.5e-4]),
            ],
            beams: vec![strip],
            tendons: Vec::new(),
            joints: Vec::new(),
            contact_sites: Vec::new(),
            symmetry: Default::default(),
            solver_hints: Default::default(),
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        };
        let mut w = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), SolverConfig::default()).unwrap();
        w.state.vels[0] = Vec6::from_parts(Vec3::new(target, 0.0, 0.0), Vec3::ZERO);
        w
    };

    let targets = [0.05, 0.10, -0.08, 0.12, 0.0, -0.04, 0.07, 0.02];
    let mut seq_worlds: Vec<_> = targets.iter().map(|&t| make_world(t)).collect();
    let mut par_worlds: Vec<_> = targets.iter().map(|&t| make_world(t)).collect();

    for w in &mut seq_worlds {
        w.step_n(20, 0.0005).unwrap();
    }
    FlexGraphWorld::step_batch_n_rayon(&mut par_worlds, 20, 0.0005).unwrap();

    for (sw, pw) in seq_worlds.iter().zip(par_worlds.iter()) {
        assert_eq!(sw.poses_flat(), pw.poses_flat());
        assert_eq!(sw.vels_flat(), pw.vels_flat());
    }
}

#[test]
fn test_der_nonlinear_damped_newton_and_newmark_convergence() {
    // Fixed-base Nitinol DER cantilever rod under gravity solved with DampedNewtonEuler & NewmarkBeta
    for integrator in [
        IntegratorKind::DampedNewtonEuler,
        IntegratorKind::NewmarkBeta {
            beta: 0.25,
            gamma: 0.50,
        },
        IntegratorKind::Bdf2,
    ] {
        let n_el = 6;
        let dl = 0.03;
        let poses: Vec<Se3> = (0..=n_el)
            .map(|i| Se3::new(Vec3::new(i as f64 * dl, 0.0, 0.05), Quat::IDENTITY))
            .collect();
        let der_beam = BeamEdgeSpec {
            id: 0,
            name: "nitinol_newton".into(),
            body_a: 0,
            clamp_a: Se3::IDENTITY,
            body_b: None,
            clamp_b: None,
            n_elements: n_el,
            formulation: BeamFormulation::DiscreteElasticRod,
            section: BeamSection::Circular { radius: 0.0008 },
            material: BeamMaterial {
                rayleigh_alpha: 0.05,
                rayleigh_beta: 1e-4,
                ..BeamMaterial::NITINOL
            },
            thin_shell_compat: false,
            prestress_frac: 0.0,
            centerline_rest_poses: poses,
            element_lengths: Vec::new(),
            element_transforms: None,
            interior_node_contact_radius: None,
            enable_self_contact: false,
        };
        let graph = RigidFlexGraph {
            name: "der_newton_cantilever".into(),
            gravity: Vec3::new(0.0, 0.0, -9.81),
            bodies: vec![make_body(0, Vec3::new(0.0, 0.0, 0.05), true, 1.0, [1e-2; 3])],
            beams: vec![der_beam],
            tendons: Vec::new(),
            joints: Vec::new(),
            contact_sites: Vec::new(),
            symmetry: Default::default(),
            solver_hints: Default::default(),
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        };
        let cfg = SolverConfig {
            integrator,
            contact: ContactBackend::None,
            newton_max_iters: 30,
            newton_tol: 1e-10,
            project_der_hessian_spd: true,
            ..SolverConfig::default()
        };
        let mut world = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), cfg).unwrap();
        let tip_id = *world.analysis.indexing.beam_maps[0].free_node_ids.last().unwrap();
        let mut min_tip_z = 0.05_f64;
        for step in 0..25 {
            let diag = world.step(0.002).expect("DER nonlinear Newton step ok");
            assert!(
                diag.residual_inf < 1e-8,
                "{integrator:?} step {step}: DER residual_inf = {:e}",
                diag.residual_inf
            );
            assert!(diag.max_quat_norm_err < 1e-13);
            min_tip_z = min_tip_z.min(world.state.poses[tip_id].pos.z());
        }
        assert!(
            min_tip_z < 0.049,
            "{integrator:?}: expected DER guidewire tip gravity sag below z=0.049, got min_tip_z={min_tip_z}"
        );
    }
}

#[test]
fn test_serpworm_two_segment_kelvin_and_arpc_parity_locomotion() {
    // Minimal 2-segment (3-plate, 2 arched spring-steel ribbons, 2 yaw-coupled tendons, 2 ratchet wheels)
    // exercising SolverConfig::serpworm_kelvin_parity() and serpworm_arpc_parity() + set_all_targets()
    let build_graph = || {
        let p0 = Vec3::new(0.0, 0.0, 0.0155);
        let p1 = Vec3::new(0.12, 0.0, 0.0155);
        let p2 = Vec3::new(0.24, 0.0, 0.0155);
        let b0 = make_body(0, p0, false, 0.28, [4.5e-4, 2.5e-4, 2.5e-4]);
        let b1 = make_body(1, p1, false, 0.28, [4.5e-4, 2.5e-4, 2.5e-4]);
        let b2 = make_body(2, p2, false, 0.28, [4.5e-4, 2.5e-4, 2.5e-4]);
        let s0 = make_curved_steel_strip(0, 0, 1, p0, p1, 6, 0.035, 0.05, 0.002);
        let s1 = make_curved_steel_strip(1, 1, 2, p1, p2, 6, 0.035, 0.05, 0.002);
        let make_tendon = |id: usize, ba: usize, bb: usize| TendonEdgeSpec {
            id,
            name: format!("tendon_{id}"),
            actuator_id: id,
            waypoints: vec![
                TendonWaypoint {
                    body_id: ba,
                    local_pos: Vec3::ZERO,
                    wrap_angle_rad: 0.0,
                },
                TendonWaypoint {
                    body_id: bb,
                    local_pos: Vec3::ZERO,
                    wrap_angle_rad: 0.0,
                },
            ],
            drive_mode: TendonDriveMode::EccentricCrank {
                horn_radius: 0.018,
                guide_dist: 0.045,
            },
            rest_length: 0.12,
            slack: 0.0,
            stiffness: 1800.0,
            damping: 0.5,
            capstan_mu_theta: 0.12,
            stick_slip_enabled: false,
            servo_torque_limit: 1.8,
            servo_speed_limit: 4.5,
            servo_deadband: 0.005,
            angle_limits: [0.0, 2.5],
            solref_imp: None,
        };
        let make_wheel = |id: usize, body_id: usize| ContactSiteSpec {
            id,
            name: format!("wheel_{id}"),
            attachment: ContactAttachment::RigidBody { body_id },
            local_pos: Vec3::ZERO,
            local_frame: Quat::IDENTITY,
            radius: 0.016,
            patch_radius: 0.006,
            mode: ContactMode::RatchetWheel {
                wheel_mass: 0.025,
                rolling_resistance: 0.015,
                clutch_drag_nm: 0.0,
                mu_fwd: 0.65,
                mu_lat_ratio: 1.0,
                pivot_mu: 0.2,
                static_mu_ratio: 1.1,
                backlash_rad: 0.0,
                axle_axis_local: Vec3::EY,
            },
            material_profile_id: MAT_HARD_FLOOR,
            solref_imp: None,
        };
        RigidFlexGraph {
            name: "serpworm_2seg_smoke".into(),
            gravity: Vec3::new(0.0, 0.0, -9.81),
            bodies: vec![b0, b1, b2],
            beams: vec![s0, s1],
            tendons: vec![make_tendon(0, 0, 1), make_tendon(1, 1, 2)],
            joints: vec![JointEdgeSpec {
                id: 0,
                name: "yaw_0".into(),
                body_a: 0,
                body_b: 1,
                joint_type: JointType::Revolute {
                    axis_local_a: Vec3::EZ,
                    anchor_a: Vec3::new(0.12, 0.0, 0.0),
                    anchor_b: Vec3::ZERO,
                    pos_stiffness: 0.0,
                    pos_damping: 0.0,
                    align_stiffness: 0.0,
                    align_damping: 0.0,
                },
                actuator_id: Some(2),
                kp: 1.2,
                kd: 0.05,
                torque_limit: 0.8,
                speed_limit: 5.0,
                static_friction: 0.01,
                deadband: 0.0,
                limits: Some([-0.6, 0.6]),
                implicit_coupling: false,
                solref_imp: None,
            }],
            contact_sites: vec![make_wheel(0, 0), make_wheel(1, 1), make_wheel(2, 2)],
            symmetry: Default::default(),
            solver_hints: Default::default(),
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        }
    };

    for cfg in [
        SolverConfig::serpworm_kelvin_parity(),
        SolverConfig::serpworm_arpc_parity(),
    ] {
        let mut world = FlexGraphWorld::new(build_graph(), WorldSdf::flat_ground(), cfg).unwrap();
        assert_eq!(world.analysis.route, SchurRoute::TreeChain);
        assert_eq!(world.num_tendon_actuators(), 2);
        assert_eq!(world.num_joint_actuators(), 1);
        assert_eq!(world.num_total_actuators(), 3);

        world.set_all_targets(&[1.2, 0.4, 0.15]);
        for _ in 0..80 {
            let diag = world.step(0.0005).expect("SerpWorm parity step ok");
            assert!(!diag.failed);
            assert!(diag.max_quat_norm_err < 1e-13);
        }
        let budget = world.energy_and_momentum();
        assert!(budget.total_energy.is_finite());
        assert!(world.state.contact_normal_forces.iter().any(|&f| f > 0.1));
    }
}

#[test]
fn test_revolute_non_z_axis_quaternion_double_cover_invariance() {
    // Regression: Revolute joint with non-Z axis must treat q and -q identically (canonical double cover)
    let joint = JointEdgeSpec {
        id: 0,
        name: "pitch_hinge".into(),
        body_a: 0,
        body_b: 1,
        joint_type: JointType::Revolute {
            axis_local_a: Vec3::EY,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            pos_stiffness: 100.0,
            pos_damping: 1.0,
            align_stiffness: 50.0,
            align_damping: 0.5,
        },
        actuator_id: Some(0),
        kp: 10.0,
        kd: 0.2,
        torque_limit: 100.0,
        speed_limit: 0.0,
        static_friction: 0.0,
        deadband: 0.0,
        limits: None,
        implicit_coupling: false,
        solref_imp: None,
    };
    let rest = vec![Se3::IDENTITY, Se3::IDENTITY];
    let vels = vec![Vec6::ZERO, Vec6::ZERO];
    let poses_pos = vec![Se3::IDENTITY, Se3::new(Vec3::ZERO, Quat::IDENTITY)];
    let poses_neg = vec![
        Se3::IDENTITY,
        Se3::new(Vec3::ZERO, Quat::new(0.0, 0.0, 0.0, -1.0)),
    ];

    let mut act_pos = fg_solver::ActuationState::from_specs(&[], std::slice::from_ref(&joint), &rest);
    let mut act_neg = fg_solver::ActuationState::from_specs(&[], std::slice::from_ref(&joint), &rest);
    let ev_pos = fg_solver::evaluate_actuation(
        2,
        &[],
        std::slice::from_ref(&joint),
        &rest,
        &poses_pos,
        &vels,
        &mut act_pos,
        0.0,
        0.0,
        false,
        true,
        false,
    );
    let ev_neg = fg_solver::evaluate_actuation(
        2,
        &[],
        std::slice::from_ref(&joint),
        &rest,
        &poses_neg,
        &vels,
        &mut act_neg,
        0.0,
        0.0,
        false,
        true,
        false,
    );
    assert!(
        act_neg.last_joint_torque[0].abs() < 1e-13,
        "spurious double-cover torque = {}",
        act_neg.last_joint_torque[0]
    );
    assert!((ev_pos.body_wrenches[1] - ev_neg.body_wrenches[1]).max_abs() < 1e-13);
}

#[test]
fn test_damped_newton_and_newmark_with_delassus_lcp_floor_support() {
    // Regression: sphere (r=0.02) dropped onto z=0 under DampedNewtonEuler & NewmarkBeta + DelassusLcp
    for integrator in [
        IntegratorKind::DampedNewtonEuler,
        IntegratorKind::NewmarkBeta {
            beta: 0.25,
            gamma: 0.50,
        },
    ] {
        let graph = RigidFlexGraph {
            name: "lcp_newton_drop".into(),
            gravity: Vec3::new(0.0, 0.0, -9.81),
            bodies: vec![make_body(0, Vec3::new(0.0, 0.0, 0.025), false, 0.4, [1e-3; 3])],
            beams: Vec::new(),
            tendons: Vec::new(),
            joints: Vec::new(),
            contact_sites: vec![ContactSiteSpec {
                id: 0,
                name: "sphere".into(),
                attachment: ContactAttachment::RigidBody { body_id: 0 },
                local_pos: Vec3::ZERO,
                local_frame: Quat::IDENTITY,
                radius: 0.02,
                patch_radius: 0.0,
                mode: ContactMode::IsotropicPad {
                    mu: 0.5,
                    pivot_mu: 0.0,
                    static_mu_ratio: 1.0,
                    sdf_only: false,
                },
                material_profile_id: MAT_HARD_FLOOR,
                solref_imp: None,
            }],
            symmetry: Default::default(),
            solver_hints: Default::default(),
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        };
        let cfg = SolverConfig {
            integrator,
            contact: ContactBackend::DelassusLcp {
                lcp: LcpSolverConfig {
                    method: LcpSolverMethod::AlartCurnierNewton,
                    max_iters: 100,
                    tol: 1e-10,
                    compliance_reg: 1e-6,
                    ..LcpSolverConfig::default()
                },
                dedup_radius: 0.002,
                baumgarte_beta: 0.25,
            },
            ..SolverConfig::default()
        };
        let mut world = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), cfg).unwrap();
        let mut saw_contact = false;
        for step in 0..50 {
            let diag = world.step(0.002).expect("Newton + DelassusLcp step ok");
            assert!(
                diag.lcp_residual < 1e-7,
                "{integrator:?} step {step}: lcp_residual={:e}",
                diag.lcp_residual
            );
            if diag.active_site_contacts > 0 {
                saw_contact = true;
            }
        }
        assert!(saw_contact, "{integrator:?}: expected active LCP floor contact");
        let z_final = world.state.poses[0].pos.z();
        assert!(
            z_final > 0.018 && z_final < 0.022,
            "{integrator:?}: sphere fell through or bounced away from z=0.02, z_final={z_final}"
        );
        assert!(world.state.contact_normal_forces[0] > 1.0);
    }
}

#[test]
fn test_accd_per_point_thickness_heterogeneous_radii() {
    // Regression: wheel (r=0.025, z=0.035) + beam interior node (r=0.002, z=0.015) must NOT freeze ccd_toi=0
    let p0 = Vec3::new(0.0, 0.0, 0.035);
    let p1 = Vec3::new(0.10, 0.0, 0.035);
    let mut poses = Vec::new();
    for i in 0..=4 {
        let u = i as f64 / 4.0;
        // Dip interior nodes down to z = 0.015 (safely above r_beam=0.002, but below r_wheel=0.025!)
        let z = if i == 0 || i == 4 { 0.035 } else { 0.015 };
        poses.push(Se3::new(Vec3::new(u * 0.10, 0.0, z), Quat::IDENTITY));
    }
    let mut strip = make_curved_steel_strip(0, 0, 1, p0, p1, 4, 0.0, 0.05, 0.001);
    strip.centerline_rest_poses = poses;
    strip.interior_node_contact_radius = Some(0.002);

    let graph = RigidFlexGraph {
        name: "heterogeneous_accd".into(),
        gravity: Vec3::ZERO,
        bodies: vec![
            make_body(0, p0, false, 0.3, [1e-3; 3]),
            make_body(1, p1, false, 0.3, [1e-3; 3]),
        ],
        beams: vec![strip],
        tendons: Vec::new(),
        joints: Vec::new(),
        contact_sites: vec![ContactSiteSpec {
            id: 0,
            name: "big_wheel".into(),
            attachment: ContactAttachment::RigidBody { body_id: 0 },
            local_pos: Vec3::ZERO,
            local_frame: Quat::IDENTITY,
            radius: 0.025,
            patch_radius: 0.0,
            mode: ContactMode::IsotropicPad {
                mu: 0.3,
                pivot_mu: 0.0,
                static_mu_ratio: 1.0,
                sdf_only: true,
            },
            material_profile_id: MAT_HARD_FLOOR,
            solref_imp: None,
        }],
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };
    let cfg = SolverConfig {
        integrator: IntegratorKind::DampedNewtonEuler,
        contact: ContactBackend::SdfBarrier {
            barrier: IpcBarrierConfig {
                kind: BarrierKind::IpcLogBarrier,
                stiffness: 1.0e3,
                d_hat: 0.005,
                thickness: 0.001,
                mollifier_eps_x: 1e-5,
            },
            mu: 0.1,
            friction_eps_v: 1e-2,
            use_ccd: true,
        },
        enable_ccd_clamping: true,
        ..SolverConfig::default()
    };
    let mut world = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), cfg).unwrap();
    for v in &mut world.state.vels {
        *v = Vec6::from_parts(Vec3::new(0.5, 0.0, 0.0), Vec3::ZERO);
    }
    let diag = world.step(0.002).expect("heterogeneous ACCD step ok");
    assert!(
        diag.ccd_toi > 0.5,
        "beam node radius was wrongly pooled with wheel radius: ccd_toi={}",
        diag.ccd_toi
    );
    assert!(
        world.state.poses[0].pos.x() > 5e-4,
        "robot froze horizontally due to false ACCD clamp: x={}",
        world.state.poses[0].pos.x()
    );
}

#[test]
fn test_der_free_flight_linear_momentum_conservation() {
    // Regression: 2-body clamped-clamped DER rod in zero-g vacuum must conserve exact linear momentum
    // (including DER end_a_mass and end_b_mass in energy_and_momentum!)
    let n_el = 4;
    let dl = 0.03;
    let poses: Vec<Se3> = (0..=n_el)
        .map(|i| Se3::new(Vec3::new(i as f64 * dl, 0.0, 0.1), Quat::IDENTITY))
        .collect();
    let der_beam = BeamEdgeSpec {
        id: 0,
        name: "der_free_flight".into(),
        body_a: 0,
        clamp_a: Se3::IDENTITY,
        body_b: Some(1),
        clamp_b: Some(Se3::IDENTITY),
        n_elements: n_el,
        formulation: BeamFormulation::DiscreteElasticRod,
        section: BeamSection::Circular { radius: 0.003 },
        material: BeamMaterial {
            rayleigh_alpha: 0.0,
            rayleigh_beta: 0.0,
            ..BeamMaterial::NITINOL
        },
        thin_shell_compat: false,
        prestress_frac: 0.0,
        centerline_rest_poses: poses,
        element_lengths: Vec::new(),
        element_transforms: None,
        interior_node_contact_radius: None,
        enable_self_contact: false,
    };
    let mut b0 = make_body(0, Vec3::new(0.0, 0.0, 0.1), false, 0.15, [5e-4; 3]);
    let mut b1 = make_body(1, Vec3::new(n_el as f64 * dl, 0.0, 0.1), false, 0.15, [5e-4; 3]);
    b0.rayleigh_alpha = 0.0;
    b1.rayleigh_alpha = 0.0;

    let graph = RigidFlexGraph {
        name: "der_2body_momentum".into(),
        gravity: Vec3::ZERO,
        bodies: vec![b0, b1],
        beams: vec![der_beam],
        tendons: Vec::new(),
        joints: Vec::new(),
        contact_sites: Vec::new(),
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };
    let cfg = SolverConfig {
        integrator: IntegratorKind::LinearlyImplicitEuler,
        contact: ContactBackend::None,
        world_fixed_inertia: false,
        ..SolverConfig::default()
    };
    let mut world = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), cfg).unwrap();
    // Give asymmetric initial impulse so the rod translates, rotates, and flexes internally!
    world.state.vels[0] = Vec6::from_parts(Vec3::new(0.4, 0.25, -0.15), Vec3::new(0.0, 0.5, 0.3));
    world.state.vels[1] = Vec6::from_parts(Vec3::new(0.1, -0.2, 0.35), Vec3::new(0.0, -0.4, 0.2));
    let p0 = world.energy_and_momentum().linear_momentum;

    for _ in 0..30 {
        world.step(0.001).expect("DER free-flight step ok");
    }
    let p1 = world.energy_and_momentum().linear_momentum;
    let drift = (p1 - p0).norm();
    assert!(
        drift < 1e-10,
        "DER free-flight linear momentum drift = {drift:e} (p0={p0:?}, p1={p1:?})"
    );
}

#[test]
fn test_clarabel_socp_lcp_inclined_plane_and_stiff_mass_ratio() {
    // 1. 20-degree inclined plane (2-foot flat block aligned with slope to isolate pure stick vs slip):
    //    ClarabelSocp must match AlartCurnierNewton for both stick & slip
    let theta = 20.0_f64.to_radians();
    let normal = Vec3::new(theta.sin(), 0.0, theta.cos()).normalized();
    let slope_down = Vec3::new(theta.cos(), 0.0, -theta.sin()).normalized();

    let run_incline = |mu: f64, method: LcpSolverMethod| -> (Vec3, f64, f64) {
        let mut sdf = WorldSdf::new(MaterialLibrary::standard());
        sdf.add_unbounded(Arc::new(PlaneSdf::new(Vec3::ZERO, normal, MAT_HARD_FLOOR)));
        let r = 0.02;
        let mut body = make_body(0, normal * (r - 5e-4), false, 0.5, [2e-3; 3]);
        body.rest_pose.rot = Quat::from_axis_angle(Vec3::EY, theta);
        let graph = RigidFlexGraph {
            name: "incline_socp".into(),
            gravity: Vec3::new(0.0, 0.0, -9.81),
            bodies: vec![body],
            beams: Vec::new(),
            tendons: Vec::new(),
            joints: Vec::new(),
            contact_sites: vec![
                ContactSiteSpec {
                    id: 0,
                    name: "foot_front".into(),
                    attachment: ContactAttachment::RigidBody { body_id: 0 },
                    local_pos: Vec3::new(0.04, 0.0, 0.0),
                    local_frame: Quat::IDENTITY,
                    radius: r,
                    patch_radius: 0.0,
                    mode: ContactMode::IsotropicPad {
                        mu,
                        pivot_mu: 0.0,
                        static_mu_ratio: 1.0,
                        sdf_only: false,
                    },
                    material_profile_id: MAT_HARD_FLOOR,
                    solref_imp: None,
                },
                ContactSiteSpec {
                    id: 1,
                    name: "foot_rear".into(),
                    attachment: ContactAttachment::RigidBody { body_id: 0 },
                    local_pos: Vec3::new(-0.04, 0.0, 0.0),
                    local_frame: Quat::IDENTITY,
                    radius: r,
                    patch_radius: 0.0,
                    mode: ContactMode::IsotropicPad {
                        mu,
                        pivot_mu: 0.0,
                        static_mu_ratio: 1.0,
                        sdf_only: false,
                    },
                    material_profile_id: MAT_HARD_FLOOR,
                    solref_imp: None,
                },
            ],
            symmetry: Default::default(),
            solver_hints: Default::default(),
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        };
        let cfg = SolverConfig {
            integrator: IntegratorKind::LinearlyImplicitEuler,
            contact: ContactBackend::DelassusLcp {
                lcp: LcpSolverConfig {
                    method,
                    max_iters: 120,
                    tol: 1e-10,
                    compliance_reg: 1e-6,
                    ..LcpSolverConfig::default()
                },
                dedup_radius: 0.002,
                baumgarte_beta: 0.2,
            },
            ..SolverConfig::default()
        };
        let mut world = FlexGraphWorld::new(graph, sdf, cfg).unwrap();
        let mut max_res = 0.0_f64;
        for _ in 0..40 {
            let d = world.step(0.002).expect("ClarabelSocp incline step ok");
            max_res = max_res.max(d.lcp_residual);
        }
        let v_down = world.state.vels[0].lin().dot(slope_down);
        (world.state.poses[0].pos, v_down, max_res)
    };

    // Stick regime (mu = 0.50 > tan 20 deg ≈ 0.364)
    let (p_socp_stick, v_socp_stick, r_stick) =
        run_incline(0.50, LcpSolverMethod::ClarabelSocp);
    let (p_ac_stick, _v_ac_stick, _) =
        run_incline(0.50, LcpSolverMethod::AlartCurnierNewton);
    assert!(r_stick < 1e-6, "ClarabelSocp stick residual = {r_stick:e}");
    assert!(
        v_socp_stick.abs() < 1e-3,
        "ClarabelSocp failed static stick: v_down = {v_socp_stick}"
    );
    assert!(
        (p_socp_stick - p_ac_stick).norm() < 1e-5,
        "ClarabelSocp vs AlartCurnierNewton stick diff = {:e}",
        (p_socp_stick - p_ac_stick).norm()
    );

    // Slip regime (mu = 0.15 < tan 20 deg)
    let (p_socp_slip, v_socp_slip, r_slip) = run_incline(0.15, LcpSolverMethod::ClarabelSocp);
    let (p_ac_slip, v_ac_slip, _) = run_incline(0.15, LcpSolverMethod::AlartCurnierNewton);
    assert!(r_slip < 1e-6, "ClarabelSocp slip residual = {r_slip:e}");
    assert!(
        v_socp_slip > 0.05,
        "ClarabelSocp expected down-slope slip, got v_down = {v_socp_slip}"
    );
    assert!(
        (v_socp_slip - v_ac_slip).abs() < 1e-4 && (p_socp_slip - p_ac_slip).norm() < 1e-4,
        "ClarabelSocp vs AlartCurnierNewton slip mismatch: v=({v_socp_slip}, {v_ac_slip})"
    );

    // 2. High-mass-ratio (1e4:1) stiff coupled 2-body contact system under ClarabelSocp
    let p0 = Vec3::new(0.0, 0.0, 0.0195);
    let p1 = Vec3::new(0.10, 0.0, 0.0195);
    let strip = make_curved_steel_strip(0, 0, 1, p0, p1, 4, 0.015, 0.05, 0.002);
    let graph_heavy = RigidFlexGraph {
        name: "socp_stiff_mass_ratio".into(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        bodies: vec![
            make_body(0, p0, false, 100.0, [1.0; 3]),
            make_body(1, p1, false, 0.01, [1e-4; 3]),
        ],
        beams: vec![strip],
        tendons: Vec::new(),
        joints: Vec::new(),
        contact_sites: vec![
            ContactSiteSpec {
                id: 0,
                name: "heavy_pad".into(),
                attachment: ContactAttachment::RigidBody { body_id: 0 },
                local_pos: Vec3::ZERO,
                local_frame: Quat::IDENTITY,
                radius: 0.02,
                patch_radius: 0.0,
                mode: ContactMode::IsotropicPad {
                    mu: 0.4,
                    pivot_mu: 0.0,
                    static_mu_ratio: 1.0,
                    sdf_only: false,
                },
                material_profile_id: MAT_HARD_FLOOR,
                solref_imp: None,
            },
            ContactSiteSpec {
                id: 1,
                name: "light_pad".into(),
                attachment: ContactAttachment::RigidBody { body_id: 1 },
                local_pos: Vec3::ZERO,
                local_frame: Quat::IDENTITY,
                radius: 0.02,
                patch_radius: 0.0,
                mode: ContactMode::IsotropicPad {
                    mu: 0.4,
                    pivot_mu: 0.0,
                    static_mu_ratio: 1.0,
                    sdf_only: false,
                },
                material_profile_id: MAT_HARD_FLOOR,
                solref_imp: None,
            },
        ],
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };
    let cfg_heavy = SolverConfig {
        integrator: IntegratorKind::LinearlyImplicitEuler,
        contact: ContactBackend::DelassusLcp {
            lcp: LcpSolverConfig {
                method: LcpSolverMethod::ClarabelSocp,
                max_iters: 120,
                tol: 1e-9,
                compliance_reg: 1e-7,
                ..LcpSolverConfig::default()
            },
            dedup_radius: 0.002,
            baumgarte_beta: 0.2,
        },
        ..SolverConfig::default()
    };
    let mut world_heavy = FlexGraphWorld::new(graph_heavy, WorldSdf::flat_ground(), cfg_heavy).unwrap();
    for step in 0..25 {
        let diag = world_heavy.step(0.001).expect("1e4:1 mass ratio SOCP step ok");
        assert!(
            diag.lcp_residual < 1e-6,
            "1e4:1 mass ratio step {step}: lcp_residual={:e}",
            diag.lcp_residual
        );
    }
    assert!(world_heavy.state.poses[0].pos.z() > 0.018);
    assert!(world_heavy.state.poses[1].pos.z() > 0.015);
}

#[cfg(feature = "parry-mesh")]
#[test]
fn test_trimesh_sdf_and_tight_inclusion_ccd_non_tunneling() {
    // 1. Static TriMesh floor slab auto-mounted via `graph.mesh_colliders` (`body_id: None`)
    // Closed unit slab spanning x,y in [-0.5, 0.5], z in [-0.1, 0.0] (outward CCW triangles)
    let verts = vec![
        Vec3::new(-0.5, -0.5, -0.1), // 0
        Vec3::new(0.5, -0.5, -0.1),  // 1
        Vec3::new(0.5, 0.5, -0.1),   // 2
        Vec3::new(-0.5, 0.5, -0.1),  // 3
        Vec3::new(-0.5, -0.5, 0.0),  // 4
        Vec3::new(0.5, -0.5, 0.0),   // 5
        Vec3::new(0.5, 0.5, 0.0),    // 6
        Vec3::new(-0.5, 0.5, 0.0),   // 7
    ];
    let tris = vec![
        [4, 5, 6], [4, 6, 7], // top (+Z)
        [0, 2, 1], [0, 3, 2], // bottom (-Z)
        [0, 1, 5], [0, 5, 4], // front (-Y)
        [2, 3, 7], [2, 7, 6], // back (+Y)
        [1, 2, 6], [1, 6, 5], // right (+X)
        [3, 0, 4], [3, 4, 7], // left (-X)
    ];

    let graph = RigidFlexGraph {
        name: "trimesh_ti_ccd".into(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        bodies: vec![make_body(0, Vec3::new(0.0, 0.0, 0.03), false, 0.15, [1e-4; 3])],
        beams: Vec::new(),
        tendons: Vec::new(),
        joints: Vec::new(),
        contact_sites: vec![ContactSiteSpec {
            id: 0,
            name: "ball".into(),
            attachment: ContactAttachment::RigidBody { body_id: 0 },
            local_pos: Vec3::ZERO,
            local_frame: Quat::IDENTITY,
            radius: 0.01,
            patch_radius: 0.0,
            mode: ContactMode::IsotropicPad {
                mu: 0.2,
                pivot_mu: 0.0,
                static_mu_ratio: 1.0,
                sdf_only: true,
            },
            material_profile_id: MAT_HARD_FLOOR,
            solref_imp: None,
        }],
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: vec![MeshColliderSpec {
            id: 0,
            name: "floor_slab".into(),
            body_id: None,
            local_pose: Se3::IDENTITY,
            geometry: ColliderGeometry::TriMesh {
                vertices: verts,
                indices: tris,
            },
            material_profile_id: MAT_HARD_FLOOR,
            solref_imp: None,
            margin: 0.0,
            collision_group: u32::MAX,
            collision_mask: u32::MAX,
        }],
    };
    let cfg = SolverConfig {
        integrator: IntegratorKind::DampedNewtonEuler,
        contact: ContactBackend::SdfBarrier {
            barrier: IpcBarrierConfig {
                kind: BarrierKind::IpcLogBarrier,
                stiffness: 1.0e4,
                d_hat: 0.008,
                thickness: 0.01,
                mollifier_eps_x: 1e-5,
            },
            mu: 0.1,
            friction_eps_v: 1e-2,
            use_ccd: true,
        },
        enable_ccd_clamping: true,
        use_tight_inclusion_ccd: true,
        newton_max_iters: 30,
        ..SolverConfig::default()
    };
    let mut world =
        FlexGraphWorld::new(graph, WorldSdf::new(MaterialLibrary::standard()), cfg).unwrap();
    // High-speed downward impact (-25 m/s * 0.005 s = -0.125 m >> 0.02 m clearance!)
    world.state.vels[0] = Vec6::from_parts(Vec3::new(0.0, 0.0, -25.0), Vec3::ZERO);
    let mut min_toi = 1.0_f64;
    for _ in 0..8 {
        let diag = world.step(0.005).expect("TriMesh + TI-CCD step ok");
        min_toi = min_toi.min(diag.ccd_toi);
        let z = world.state.poses[0].pos.z();
        let phi = world.sdf.query(world.state.poses[0].pos).phi;
        assert!(
            z > 0.01 && phi > 0.01,
            "Tight Inclusion CCD tunneled through TriMesh slab: z={z}, phi={phi}"
        );
    }
    assert!(min_toi < 1.0, "expected Tight Inclusion CCD clamping (min_toi={min_toi})");

    // 2. Corrugated pipe cavity registered via `register_static_trimesh` + Tight Inclusion CCD
    let pipe = fg_sdf::corrugated_pipe_mesh(
        0.3,
        0.045,
        0.004,
        4.0,
        12,
        12,
        Vec3::ZERO,
        MAT_ACRYLIC_WALL,
    )
    .expect("corrugated pipe mesh ok");
    let graph_pipe = RigidFlexGraph {
        name: "pipe_ti_ccd".into(),
        gravity: Vec3::ZERO,
        bodies: vec![make_body(0, Vec3::new(-0.15, 0.0, 0.0), false, 0.1, [1e-4; 3])],
        beams: Vec::new(),
        tendons: Vec::new(),
        joints: Vec::new(),
        contact_sites: vec![ContactSiteSpec {
            id: 0,
            name: "capsule_probe".into(),
            attachment: ContactAttachment::RigidBody { body_id: 0 },
            local_pos: Vec3::ZERO,
            local_frame: Quat::IDENTITY,
            radius: 0.012,
            patch_radius: 0.0,
            mode: ContactMode::IsotropicPad {
                mu: 0.2,
                pivot_mu: 0.0,
                static_mu_ratio: 1.0,
                sdf_only: true,
            },
            material_profile_id: MAT_ACRYLIC_WALL,
            solref_imp: None,
        }],
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };
    let mut world_pipe = FlexGraphWorld::new(
        graph_pipe,
        WorldSdf::new(MaterialLibrary::standard()),
        SolverConfig {
            integrator: IntegratorKind::DampedNewtonEuler,
            contact: ContactBackend::SdfBarrier {
                barrier: IpcBarrierConfig {
                    kind: BarrierKind::IpcLogBarrier,
                    stiffness: 5.0e3,
                    d_hat: 0.006,
                    thickness: 0.012,
                    mollifier_eps_x: 1e-5,
                },
                mu: 0.1,
                friction_eps_v: 1e-2,
                use_ccd: true,
            },
            enable_ccd_clamping: true,
            use_tight_inclusion_ccd: true,
            newton_max_iters: 25,
            ..SolverConfig::default()
        },
    )
    .unwrap();
    world_pipe.register_static_trimesh(Arc::new(pipe));
    // Launch radially toward pipe wall at +12 m/s (0.036 m/step > 0.029 m wall clearance!)
    world_pipe.state.vels[0] = Vec6::from_parts(Vec3::new(0.0, 12.0, 0.0), Vec3::ZERO);
    for _ in 0..4 {
        world_pipe.step(0.003).expect("Corrugated pipe TI-CCD step ok");
        let phi = world_pipe.sdf.query(world_pipe.state.poses[0].pos).phi;
        assert!(
            phi > 0.012,
            "Particle escaped corrugated pipe wall: phi={phi} <= r=0.012"
        );
    }
}

#[test]
fn test_mujoco_solref_imp_arpc_and_delassus_lcp() {
    let solref_imp = SolRefImp::from_mujoco([0.02, 1.0], [0.9, 0.95, 0.002, 0.5, 2.0]);
    let backends = [
        ContactBackend::Arpc { implicit: true },
        ContactBackend::DelassusLcp {
            lcp: LcpSolverConfig {
                method: LcpSolverMethod::ClarabelSocp,
                max_iters: 120,
                tol: 1e-9,
                compliance_reg: 1e-7,
                ..LcpSolverConfig::default()
            },
            dedup_radius: 0.002,
            baumgarte_beta: 0.2,
        },
    ];

    for contact in backends {
        let graph = RigidFlexGraph {
            name: "mujoco_solref_drop".into(),
            gravity: Vec3::new(0.0, 0.0, -9.81),
            bodies: vec![make_body(0, Vec3::new(0.0, 0.0, 0.023), false, 0.5, [1e-3; 3])],
            beams: Vec::new(),
            tendons: Vec::new(),
            joints: Vec::new(),
            contact_sites: vec![ContactSiteSpec {
                id: 0,
                name: "soft_sphere".into(),
                attachment: ContactAttachment::RigidBody { body_id: 0 },
                local_pos: Vec3::ZERO,
                local_frame: Quat::IDENTITY,
                radius: 0.02,
                patch_radius: 0.004,
                mode: ContactMode::IsotropicPad {
                    mu: 0.5,
                    pivot_mu: 0.05,
                    static_mu_ratio: 1.0,
                    sdf_only: false,
                },
                material_profile_id: MAT_HARD_FLOOR,
                solref_imp: Some(solref_imp),
            }],
            symmetry: Default::default(),
            solver_hints: Default::default(),
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        };
        let cfg = SolverConfig {
            integrator: IntegratorKind::LinearlyImplicitEuler,
            contact: contact.clone(),
            ..SolverConfig::default()
        };
        let mut world = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), cfg).unwrap();
        for _ in 0..80 {
            let diag = world.step(0.002).expect("SolRefImp drop step ok");
            assert!(diag.lcp_residual < 1e-6, "lcp_residual={:e}", diag.lcp_residual);
            assert!(world.state.poses[0].pos.z().is_finite());
        }
        let z = world.state.poses[0].pos.z();
        let vz = world.state.vels[0].lin().z();
        let fn_est = world.state.contact_normal_forces[0];
        assert!(
            z > 0.015 && z < 0.022 && vz.abs() < 0.05,
            "SolRefImp settling failed for {contact:?}: z={z}, vz={vz}, fn={fn_est}"
        );
        assert!(
            fn_est > 2.5 && fn_est < 8.0,
            "SolRefImp expected ~mg=4.905N support for {contact:?}, got fn={fn_est}"
        );
    }

    // Part 2: Exact MuJoCo SolRefImp dynamic damping law via `.with_pre_vel_n(vn)` in FlexGraphWorld!
    // Unit-mass sphere (m=1 kg, g=0, r=0.02) at z=0.018 (gap = -0.002 m), initial vn^- = -1.0 m/s, dt=0.001:
    //   SolRefImp::direct(1000, 0)   -> v_n+ = -0.998 m/s
    //   SolRefImp::direct(1000, 500) -> v_n+ = -0.498 m/s
    for (b_val, expected_vz) in [(0.0_f64, -0.998_f64), (500.0_f64, -0.498_f64)] {
        let sri_direct = SolRefImp::direct(1000.0, b_val);
        for method in [
            LcpSolverMethod::BlockPgs,
            LcpSolverMethod::AlartCurnierNewton,
            LcpSolverMethod::ClarabelSocp,
        ] {
            let mut body = make_body(0, Vec3::new(0.0, 0.0, 0.018), false, 1.0, [1.0; 3]);
            body.rayleigh_alpha = 0.0;
            let graph = RigidFlexGraph {
                name: "solref_dyn_damping".into(),
                gravity: Vec3::ZERO,
                bodies: vec![body],
                beams: Vec::new(),
                tendons: Vec::new(),
                joints: Vec::new(),
                contact_sites: vec![ContactSiteSpec {
                    id: 0,
                    name: "probe".into(),
                    attachment: ContactAttachment::RigidBody { body_id: 0 },
                    local_pos: Vec3::ZERO,
                    local_frame: Quat::IDENTITY,
                    radius: 0.02,
                    patch_radius: 0.0,
                    mode: ContactMode::IsotropicPad {
                        mu: 0.5,
                        pivot_mu: 0.0,
                        static_mu_ratio: 1.0,
                        sdf_only: false,
                    },
                    material_profile_id: MAT_HARD_FLOOR,
                    solref_imp: Some(sri_direct),
                }],
                symmetry: Default::default(),
                solver_hints: Default::default(),
                diff_params: Vec::new(),
                mesh_colliders: Vec::new(),
            };
            let cfg = SolverConfig {
                integrator: IntegratorKind::LinearlyImplicitEuler,
                contact: ContactBackend::DelassusLcp {
                    lcp: LcpSolverConfig {
                        method,
                        max_iters: 120,
                        tol: 1e-11,
                        compliance_reg: 0.0,
                        ..LcpSolverConfig::default()
                    },
                    dedup_radius: 0.0,
                    baumgarte_beta: 0.0,
                },
                ..SolverConfig::default()
            };
            let mut world = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), cfg).unwrap();
            world.state.vels[0] = Vec6::from_parts(Vec3::new(0.0, 0.0, -1.0), Vec3::ZERO);
            let diag = world.step(0.001).expect("SolRefImp dynamic damping step ok");
            assert!(diag.lcp_residual < 1e-8, "{method:?} res={:e}", diag.lcp_residual);
            let vz_post = world.state.vels[0].lin().z();
            assert!(
                (vz_post - expected_vz).abs() < 1e-5,
                "SolRefImp::direct(1000, {b_val}) via {method:?}: expected vz={expected_vz}, got {vz_post}"
            );
        }
    }
}

#[cfg(feature = "parry-mesh")]
#[test]
fn test_corrugated_pipe_mesh_crawler_locomotion() {
    // 2-segment anisotropic-scale flexible continuum worm locomoting along -X inside a 3D
    // corrugated triangle-mesh pipe cavity (`fg_sdf::corrugated_pipe_mesh`, Parry SIMD QBvh +
    // angle-weighted pseudonormals) under both ARPC locomotion and SdfBarrier + Tight Inclusion CCD.
    let pipe_origin = Vec3::new(0.15, 0.0, 0.0);
    let pipe = Arc::new(
        fg_sdf::corrugated_pipe_mesh(
            0.65,
            0.055,
            0.003,
            8.0,
            24,
            16,
            pipe_origin,
            MAT_ACRYLIC_WALL,
        )
        .expect("corrugated_pipe_mesh ok"),
    );

    let build_crawler = |z_init: f64| {
        let p0 = Vec3::new(0.02, 0.0, z_init);
        let p1 = Vec3::new(-0.08, 0.0, z_init);
        let p2 = Vec3::new(-0.18, 0.0, z_init);
        let mut s0 = make_curved_steel_strip(0, 0, 1, p0, p1, 4, 0.015, 0.05, 0.002);
        let mut s1 = make_curved_steel_strip(1, 1, 2, p1, p2, 4, 0.015, 0.05, 0.002);
        s0.interior_node_contact_radius = Some(0.004);
        s1.interior_node_contact_radius = Some(0.004);
        let make_ten = |id: usize, ba: usize, bb: usize| TendonEdgeSpec {
            id,
            name: format!("ten_{id}"),
            actuator_id: id,
            waypoints: vec![
                TendonWaypoint {
                    body_id: ba,
                    local_pos: Vec3::ZERO,
                    wrap_angle_rad: 0.0,
                },
                TendonWaypoint {
                    body_id: bb,
                    local_pos: Vec3::ZERO,
                    wrap_angle_rad: 0.0,
                },
            ],
            drive_mode: TendonDriveMode::Linear,
            rest_length: 0.10,
            slack: 0.0,
            stiffness: 1800.0,
            damping: 0.8,
            capstan_mu_theta: 0.0,
            stick_slip_enabled: false,
            servo_torque_limit: 20.0,
            servo_speed_limit: 0.5,
            servo_deadband: 0.0,
            angle_limits: [0.0, 0.025],
            solref_imp: None,
        };
        let make_scale = |id: usize, body_id: usize| ContactSiteSpec {
            id,
            name: format!("scale_{id}"),
            attachment: ContactAttachment::RigidBody { body_id },
            local_pos: Vec3::ZERO,
            local_frame: Quat::IDENTITY,
            radius: 0.012,
            patch_radius: 0.004,
            mode: ContactMode::AnisotropicScale {
                mu_fwd: 0.12,
                mu_rev: 0.90,
                mu_lat: 0.50,
                pivot_mu: 0.05,
                static_mu_ratio: 1.0,
                fwd_axis_local: Vec3::new(-1.0, 0.0, 0.0),
            },
            material_profile_id: MAT_ACRYLIC_WALL,
            solref_imp: None,
        };
        RigidFlexGraph {
            name: "corrugated_pipe_crawler".into(),
            gravity: Vec3::new(0.0, 0.0, -9.81),
            bodies: vec![
                make_body(0, p0, false, 0.12, [1.5e-4; 3]),
                make_body(1, p1, false, 0.12, [1.5e-4; 3]),
                make_body(2, p2, false, 0.12, [1.5e-4; 3]),
            ],
            beams: vec![s0, s1],
            tendons: vec![make_ten(0, 0, 1), make_ten(1, 1, 2)],
            joints: Vec::new(),
            contact_sites: vec![make_scale(0, 0), make_scale(1, 1), make_scale(2, 2)],
            symmetry: Default::default(),
            solver_hints: Default::default(),
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        }
    };

    // 1. Peristaltic crawling inside corrugated pipe mesh via ARPC
    let mut world = FlexGraphWorld::new(
        build_crawler(-0.036),
        WorldSdf::new(MaterialLibrary::standard()),
        SolverConfig {
            integrator: IntegratorKind::LinearlyImplicitEuler,
            contact: ContactBackend::Arpc { implicit: true },
            use_strain_jacobian: true,
            ..SolverConfig::default()
        },
    )
    .unwrap();
    world.register_static_trimesh(Arc::clone(&pipe));

    let com_x0 = (world.state.poses[0].pos.x()
        + world.state.poses[1].pos.x()
        + world.state.poses[2].pos.x())
        / 3.0;
    let s0 = world.sdf.query(world.state.poses[2].pos).arc_s;

    let dt = 0.002;
    let mut saw_pipe_contact = false;
    for step in 0..160 {
        let t = step as f64 * dt;
        // Traveling peristaltic wave propagating from front (-X) to rear (+X) drives locomotion along -X
        let u_front = 0.011 * (1.0 + (2.0 * std::f64::consts::PI * 5.0 * t).sin());
        let u_rear = 0.011 * (1.0 + (2.0 * std::f64::consts::PI * 5.0 * t - 1.5).sin());
        world.set_tendon_targets(&[u_rear, u_front]);
        let diag = world.step(dt).expect("corrugated pipe locomotion step ok");
        assert!(!diag.failed);
        assert!(diag.max_quat_norm_err < 1e-13);
        if diag.active_site_contacts > 0 {
            saw_pipe_contact = true;
        }
        for bi in 0..3 {
            let q = world.sdf.query(world.state.poses[bi].pos);
            assert!(
                q.phi > 0.0,
                "step {step} body {bi} escaped corrugated pipe cavity: phi={}",
                q.phi
            );
        }
    }
    assert!(saw_pipe_contact, "crawler never contacted corrugated pipe wall");
    let com_x1 = (world.state.poses[0].pos.x()
        + world.state.poses[1].pos.x()
        + world.state.poses[2].pos.x())
        / 3.0;
    let s1 = world.sdf.query(world.state.poses[2].pos).arc_s;
    assert!(
        com_x1 < com_x0 - 0.003 && s1 > s0 + 0.002,
        "expected axial locomotion along -X in corrugated pipe: com_x {com_x0} -> {com_x1}, arc_s {s0} -> {s1}"
    );

    // 2. SdfBarrier + Tight Inclusion Point-Triangle CCD inside the same corrugated pipe mesh
    let mut world_ipc = FlexGraphWorld::new(
        build_crawler(-0.028),
        WorldSdf::new(MaterialLibrary::standard()),
        SolverConfig {
            integrator: IntegratorKind::DampedNewtonEuler,
            contact: ContactBackend::SdfBarrier {
                barrier: IpcBarrierConfig {
                    kind: BarrierKind::IpcLogBarrier,
                    stiffness: 2.0e3,
                    d_hat: 0.006,
                    thickness: 0.012,
                    mollifier_eps_x: 1e-5,
                },
                mu: 0.2,
                friction_eps_v: 1e-2,
                use_ccd: true,
            },
            enable_ccd_clamping: true,
            use_tight_inclusion_ccd: true,
            use_strain_jacobian: true,
            newton_max_iters: 20,
            ..SolverConfig::default()
        },
    )
    .unwrap();
    world_ipc.register_static_trimesh(pipe);
    world_ipc.set_tendon_targets(&[0.012, 0.006]);
    for step in 0..10 {
        let diag = world_ipc
            .step(0.002)
            .expect("corrugated pipe SdfBarrier+TI-CCD step ok");
        assert!(!diag.failed);
        for bi in 0..3 {
            let phi = world_ipc.sdf.query(world_ipc.state.poses[bi].pos).phi;
            assert!(
                phi > 0.012,
                "step {step} body {bi} violated SdfBarrier+TI-CCD pipe clearance: phi={phi}"
            );
        }
    }
}

#[test]
fn test_tight_inclusion_ccd_beam_self_contact_non_tunneling() {
    // Two perpendicular flexible beams approaching each other at high speed along Z:
    // Tight Inclusion Edge-Edge CCD (`use_tight_inclusion_ccd: true`) must clamp `ccd_toi < 1.0`
    // and prevent the beam centerlines from passing through each other!
    let p_a0 = Vec3::new(-0.05, 0.0, 0.045);
    let p_a1 = Vec3::new(0.05, 0.0, 0.045);
    let p_b0 = Vec3::new(0.0, -0.05, 0.025);
    let p_b1 = Vec3::new(0.0, 0.05, 0.025);

    let mut beam_a = make_curved_steel_strip(0, 0, 1, p_a0, p_a1, 2, 0.0, 0.05, 0.002);
    beam_a.enable_self_contact = true;
    // Rotate beam B 90 deg around Z so it runs along Y at z = 0.025
    let mut beam_b = make_curved_steel_strip(1, 2, 3, p_b0, p_b1, 2, 0.0, 0.05, 0.002);
    let q_y = Quat::from_axis_angle(Vec3::EZ, 0.5 * std::f64::consts::PI);
    beam_b.clamp_a = Se3::new(Vec3::ZERO, q_y);
    beam_b.clamp_b = Some(Se3::new(Vec3::ZERO, q_y));
    beam_b.centerline_rest_poses = (0..=2)
        .map(|i| {
            let u = i as f64 / 2.0;
            Se3::new(p_b0 + (p_b1 - p_b0) * u, q_y)
        })
        .collect();
    beam_b.enable_self_contact = true;

    let graph = RigidFlexGraph {
        name: "ti_ccd_beam_self_contact".into(),
        gravity: Vec3::ZERO,
        bodies: vec![
            make_body(0, p_a0, false, 0.2, [1e-3; 3]),
            make_body(1, p_a1, false, 0.2, [1e-3; 3]),
            make_body(2, p_b0, false, 0.2, [1e-3; 3]),
            make_body(3, p_b1, false, 0.2, [1e-3; 3]),
        ],
        beams: vec![beam_a, beam_b],
        tendons: Vec::new(),
        joints: Vec::new(),
        contact_sites: Vec::new(),
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };
    let thickness = 0.004;
    let cfg = SolverConfig {
        integrator: IntegratorKind::DampedNewtonEuler,
        contact: ContactBackend::None,
        use_strain_jacobian: true,
        enable_self_contact: true,
        self_contact_barrier: IpcBarrierConfig {
            kind: BarrierKind::IpcLogBarrier,
            stiffness: 2.0e3,
            d_hat: 0.008,
            thickness,
            mollifier_eps_x: 1e-5,
        },
        self_contact_mu: 0.1,
        enable_ccd_clamping: true,
        use_tight_inclusion_ccd: true,
        newton_max_iters: 20,
        ..SolverConfig::default()
    };
    let mut world = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), cfg).unwrap();

    // High closing speed: top beam moves -5 m/s in Z, bottom moves +5 m/s in Z
    // (0.05 m closing per 5 ms step >> 0.016 m clearance!)
    let mid_a = world.analysis.indexing.beam_maps[0].free_node_ids[0];
    let mid_b = world.analysis.indexing.beam_maps[1].free_node_ids[0];
    for &nid in &[0usize, 1, mid_a] {
        world.state.vels[nid] = Vec6::from_parts(Vec3::new(0.0, 0.0, -5.0), Vec3::ZERO);
    }
    for &nid in &[2usize, 3, mid_b] {
        world.state.vels[nid] = Vec6::from_parts(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
    }

    let mut min_toi = 1.0_f64;
    for step in 0..5 {
        let diag = world.step(0.005).expect("TI-CCD beam self-contact step ok");
        assert!(!diag.failed);
        min_toi = min_toi.min(diag.ccd_toi);
        let z_a = world.state.poses[mid_a].pos.z();
        let z_b = world.state.poses[mid_b].pos.z();
        assert!(
            z_a - z_b > thickness,
            "step {step}: beams tunneled through each other! z_a={z_a}, z_b={z_b}, dz={}",
            z_a - z_b
        );
    }
    assert!(
        min_toi < 1.0,
        "expected Tight Inclusion Edge-Edge CCD clamping (min_toi={min_toi})"
    );
}

#[test]
fn test_tendon_solref_imp_positive_mujoco_timeconst_dampratio_dynamics() {
    // Regression for Bug 4 (#134): Tendon with stiffness=1000, damping=5 and positive MuJoCo
    // SolRefImp([tc, dr], ...) must produce distinct trajectories governed by timeconst & dampratio!
    let run_tendon_rollout = |solref_imp: Option<SolRefImp>| -> f64 {
        let mut b0 = make_body(0, Vec3::ZERO, true, 1.0, [1e-3; 3]);
        let mut b1 = make_body(1, Vec3::new(0.12, 0.0, 0.0), false, 0.5, [1e-3; 3]);
        b0.rayleigh_alpha = 0.0;
        b1.rayleigh_alpha = 0.0;
        let tendon = TendonEdgeSpec {
            id: 0,
            name: "sri_ten".into(),
            actuator_id: 0,
            waypoints: vec![
                TendonWaypoint {
                    body_id: 0,
                    local_pos: Vec3::ZERO,
                    wrap_angle_rad: 0.0,
                },
                TendonWaypoint {
                    body_id: 1,
                    local_pos: Vec3::ZERO,
                    wrap_angle_rad: 0.0,
                },
            ],
            drive_mode: TendonDriveMode::Linear,
            rest_length: 0.10, // initial extension = 0.02 m
            slack: 0.0,
            stiffness: 1000.0,
            damping: 5.0,
            capstan_mu_theta: 0.0,
            stick_slip_enabled: false,
            servo_torque_limit: 50.0,
            servo_speed_limit: 5.0,
            servo_deadband: 0.0,
            angle_limits: [0.0, 0.05],
            solref_imp,
        };
        let graph = RigidFlexGraph {
            name: "tendon_solref_dyn".into(),
            gravity: Vec3::ZERO,
            bodies: vec![b0, b1],
            beams: Vec::new(),
            tendons: vec![tendon],
            joints: Vec::new(),
            contact_sites: Vec::new(),
            symmetry: Default::default(),
            solver_hints: Default::default(),
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        };
        let cfg = SolverConfig {
            integrator: IntegratorKind::LinearlyImplicitEuler,
            contact: ContactBackend::None,
            ..SolverConfig::default()
        };
        let mut world = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), cfg).unwrap();
        world.step(0.001).expect("tendon solref step ok");
        world.state.vels[1].lin().x()
    };

    let vx_none = run_tendon_rollout(None);
    let vx_stiff = run_tendon_rollout(Some(SolRefImp::from_mujoco(
        [0.005, 0.5],
        [0.9, 0.95, 0.002, 0.5, 2.0],
    )));
    let vx_soft = run_tendon_rollout(Some(SolRefImp::from_mujoco(
        [0.5, 5.0],
        [0.9, 0.95, 0.002, 0.5, 2.0],
    )));

    // solref_imp == None must preserve exact base_k=1000: a = -(1000*0.02)/0.5 = -40 => vx = -0.04
    assert!(
        (vx_none - (-0.04)).abs() < 1e-12,
        "solref_imp=None violated exact v1 parity: vx_none={vx_none}"
    );
    // Positive MuJoCo mode: [0.005, 0.5] must pull dramatically faster than [0.5, 5.0]!
    assert!(
        vx_stiff < -1.0 && vx_soft > -0.005 && vx_soft < 0.0,
        "positive SolRefImp did not govern tendon dynamics: vx_stiff={vx_stiff}, vx_soft={vx_soft}"
    );
}

#[test]
fn test_der_anisotropic_rectangular_cantilever_matches_bisshopp_drucker() {
    // Regression for anisotropic rectangular DER bending axes (kappa_1 ~ Iz, kappa_2 ~ Iy)
    // and half-edge boundary Voronoi weights (vl_a = 0.5*l_0) on 65Mn strip (w=16mm, t=0.22mm).
    let run_tip_load = |gravity: Vec3, n_steps: usize| -> f64 {
        let n_el = 10;
        let l_tot = 0.120;
        let dl = l_tot / n_el as f64;
        let force_n = 0.10;
        let tip_mass = force_n / 9.81;
        let poses: Vec<Se3> = (0..=n_el)
            .map(|i| Se3::new(Vec3::new(i as f64 * dl, 0.0, 0.3), Quat::IDENTITY))
            .collect();
        let beam = BeamEdgeSpec {
            id: 0,
            name: "steel_strip_der".into(),
            body_a: 0,
            clamp_a: Se3::IDENTITY,
            body_b: Some(1),
            clamp_b: Some(Se3::IDENTITY),
            n_elements: n_el,
            formulation: BeamFormulation::DiscreteElasticRod,
            section: BeamSection::Rectangular {
                width: 0.016,
                thickness: 0.00022,
            },
            material: BeamMaterial {
                youngs_modulus: 200e9,
                poisson_ratio: 0.30,
                density: 1.0,
                rayleigh_alpha: 12.0,
                rayleigh_beta: 0.02,
            },
            thin_shell_compat: false,
            prestress_frac: 0.0,
            centerline_rest_poses: poses,
            element_lengths: vec![dl; n_el],
            element_transforms: None,
            interior_node_contact_radius: None,
            enable_self_contact: false,
        };
        let b0 = make_body(0, Vec3::new(0.0, 0.0, 0.3), true, 1.0, [1e-2; 3]);
        let mut b1 = make_body(1, Vec3::new(l_tot, 0.0, 0.3), false, tip_mass, [1e-7; 3]);
        b1.rayleigh_alpha = 12.0;
        let graph = RigidFlexGraph {
            name: "der_aniso_cant".into(),
            gravity,
            bodies: vec![b0, b1],
            beams: vec![beam],
            tendons: Vec::new(),
            joints: Vec::new(),
            contact_sites: Vec::new(),
            symmetry: Default::default(),
            solver_hints: Default::default(),
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        };
        let cfg = SolverConfig {
            integrator: IntegratorKind::DampedNewtonEuler,
            contact: ContactBackend::None,
            newton_max_iters: 25,
            newton_tol: 1e-8,
            project_der_hessian_spd: true,
            ..SolverConfig::default()
        };
        let mut world = FlexGraphWorld::new(graph, WorldSdf::new(MaterialLibrary::standard()), cfg).unwrap();
        world.step_n(n_steps, 0.05).expect("DER Newton equilibrium step ok");
        let tip = world.state.poses[1].pos;
        if gravity.z().abs() > 0.0 {
            (0.3 - tip.z()).abs()
        } else {
            tip.y().abs()
        }
    };

    let dz_out = run_tip_load(Vec3::new(0.0, 0.0, -9.81), 45);
    let dy_in = run_tip_load(Vec3::new(0.0, 9.81, 0.0), 10);
    let exact_dz = 0.019720;
    let rel_err_pct = (dz_out - exact_dz).abs() / exact_dz * 100.0;
    let aniso = dz_out / dy_in.max(1e-15);
    assert!(
        rel_err_pct < 1.0,
        "DER rectangular out-of-plane tip deflection error too high: dz_out={dz_out:.6}m vs exact={exact_dz:.6}m ({rel_err_pct:.3}%)"
    );
    assert!(
        aniso > 4000.0,
        "DER rectangular anisotropy ratio Iz/Iy collapsed: dz_out/dy_in={aniso:.1} (expected ~5289)"
    );
}

#[test]
fn test_corotational_k_geo_euler_buckling_and_quadratic_newton() {
    use fg_solver::{CorotationalBeamData, CorotationalBeamFactor};

    // Part A: Exact Euler buckling load P_cr = pi^2 * E * I_y / (4 * L^2) for a fixed-free cantilever!
    // Build a straight 12-element corotational steel cantilever along +x.
    let n_el = 12usize;
    let l_tot = 0.20_f64;
    let dl = l_tot / n_el as f64;
    let w = 0.016_f64;
    let t = 0.0005_f64;
    let sec = BeamSection::Rectangular {
        width: w,
        thickness: t,
    };
    let mat = BeamMaterial::SPRING_STEEL;
    let props = sec.properties();
    let e_iy = mat.youngs_modulus * props.iy;
    let p_cr_exact = std::f64::consts::PI.powi(2) * e_iy / (4.0 * l_tot * l_tot);
    let ea = mat.youngs_modulus * props.area;

    let rest_poses_chain: Vec<Se3> = (0..=n_el)
        .map(|i| Se3::new(Vec3::new(i as f64 * dl, 0.0, 0.0), Quat::IDENTITY))
        .collect();
    let spec = BeamEdgeSpec {
        id: 0,
        name: "euler_col".into(),
        body_a: 0,
        clamp_a: Se3::IDENTITY,
        body_b: None,
        clamp_b: None,
        n_elements: n_el,
        formulation: BeamFormulation::CorotationalEulerBernoulli,
        section: sec,
        material: mat,
        thin_shell_compat: false,
        prestress_frac: 0.0,
        centerline_rest_poses: rest_poses_chain.clone(),
        element_lengths: vec![dl; n_el],
        element_transforms: None,
        interior_node_contact_radius: None,
        enable_self_contact: false,
    };
    let graph = RigidFlexGraph {
        name: "euler_cantilever".into(),
        gravity: Vec3::ZERO,
        bodies: vec![make_body(0, Vec3::ZERO, true, 1.0, [1e-2; 3])],
        beams: vec![spec.clone()],
        tendons: Vec::new(),
        joints: Vec::new(),
        contact_sites: Vec::new(),
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };
    let analysis = graph.analyze().unwrap();
    let map = &analysis.indexing.beam_maps[0];
    let mut rest_all = vec![Se3::IDENTITY; analysis.indexing.total_nodes];
    for (li, &nid) in map.free_node_ids.iter().enumerate() {
        rest_all[nid] = rest_poses_chain[li + 1];
    }
    let data = CorotationalBeamData::from_spec(&spec, map, &rest_all, true);

    // Helper: evaluate tip transverse compliance z_tip / F_z under uniform axial compression P
    // by applying exact axial shortening strain eps = P / EA to every element and solving K_T * u = f_tip_z!
    let tip_stiffness_under_load = |p_load: f64, use_k_geo: bool| -> f64 {
        let eps_ax = p_load / ea;
        let mut poses = rest_all.clone();
        for (li, &nid) in map.free_node_ids.iter().enumerate() {
            let x = ((li + 1) as f64) * dl * (1.0 - eps_ax);
            poses[nid] = Se3::new(Vec3::new(x, 0.0, 0.0), Quat::IDENTITY);
        }
        let ev = data.evaluate_with_options(map, &poses, true, use_k_geo, false);
        let mut rhs = vec![Vec6::ZERO; n_el];
        rhs[n_el - 1] = Vec6::from_parts(Vec3::EZ, Vec3::ZERO); // unit transverse tip force F_z = 1 N
        let zero_k = vec![fg_math::Mat6::ZERO; n_el];
        let (fac, _) = CorotationalBeamFactor::factor_and_condense(
            0,
            0,
            None,
            &ev.elem_k_tan,
            &zero_k,
            &rhs,
        )
        .expect("factor ok away from exact singular point");
        let u_free = fac.back_substitute(Vec6::ZERO, Vec6::ZERO);
        let z_tip = u_free[n_el - 1][2];
        1.0 / z_tip // effective transverse tip stiffness (crosses 0 -> -inf at exact Euler P_cr!)
    };

    let k_zero = tip_stiffness_under_load(0.0, true);
    let k_zero_exact = 3.0 * e_iy / l_tot.powi(3);
    assert!(
        (k_zero - k_zero_exact).abs() / k_zero_exact < 1e-3,
        "unloaded tip stiffness mismatch: got {k_zero:.6} expected {k_zero_exact:.6}"
    );
    // Without K_geo, tip stiffness NEVER drops near P_cr!
    let k_no_geo_at_120pct = tip_stiffness_under_load(1.20 * p_cr_exact, false);
    assert!(
        k_no_geo_at_120pct > 0.95 * k_zero_exact,
        "K_mat-only should miss buckling, got {k_no_geo_at_120pct}"
    );
    // With exact K_geo, tip stiffness is positive below P_cr and flips negative above P_cr!
    let k_below = tip_stiffness_under_load(0.97 * p_cr_exact, true);
    let k_above = tip_stiffness_under_load(1.03 * p_cr_exact, true);
    assert!(
        k_below > 0.0 && k_above < 0.0,
        "Euler buckling bifurcation missed: P_cr={p_cr_exact:.4} N, k(0.97*P_cr)={k_below:.4}, k(1.03*P_cr)={k_above:.4}"
    );
    // Bisect to find exact numerical P_cr
    let mut lo = 0.95 * p_cr_exact;
    let mut hi = 1.05 * p_cr_exact;
    for _ in 0..30 {
        let mid = 0.5 * (lo + hi);
        if tip_stiffness_under_load(mid, true) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let p_cr_num = 0.5 * (lo + hi);
    let p_cr_err_pct = (p_cr_num - p_cr_exact).abs() / p_cr_exact * 100.0;
    assert!(
        p_cr_err_pct < 0.5,
        "Euler buckling load error too high: num={p_cr_num:.6} N vs exact={p_cr_exact:.6} N ({p_cr_err_pct:.3}%)"
    );

    // Part B: Quadratic Newton-Raphson convergence speedup under large-deflection compression
    // (200 GPa arched steel strip pulled cleanly at dt = 3 ms, tol = 1e-10).
    let run_iters = |use_k_geo: bool, project_spd: bool, beta_damp: f64| -> (usize, f64) {
        let p0 = Vec3::new(0.0, 0.0, 0.15);
        let p1 = Vec3::new(0.115, 0.0, 0.15);
        let strip = make_curved_steel_strip(0, 0, 1, p0, p1, 8, 0.032, 0.05, beta_damp);
        let tendon = TendonEdgeSpec {
            id: 0,
            name: "t0".into(),
            actuator_id: 0,
            waypoints: vec![
                TendonWaypoint {
                    body_id: 0,
                    local_pos: Vec3::new(0.0, 0.025, 0.0),
                    wrap_angle_rad: 0.0,
                },
                TendonWaypoint {
                    body_id: 1,
                    local_pos: Vec3::new(0.0, 0.025, 0.0),
                    wrap_angle_rad: 0.0,
                },
            ],
            drive_mode: TendonDriveMode::Linear,
            rest_length: 0.115,
            slack: 0.0,
            stiffness: 1500.0,
            damping: 0.5,
            capstan_mu_theta: 0.0,
            stick_slip_enabled: false,
            servo_torque_limit: 5.0,
            servo_speed_limit: 0.25,
            servo_deadband: 0.0,
            angle_limits: [0.0, 0.035],
            solref_imp: None,
        };
        let graph = RigidFlexGraph {
            name: "newton_kgeo_bench".into(),
            gravity: Vec3::ZERO,
            bodies: vec![
                make_body(0, p0, true, 0.28, [4.5e-4, 2.5e-4, 2.5e-4]),
                make_body(1, p1, false, 0.28, [4.5e-4, 2.5e-4, 2.5e-4]),
            ],
            beams: vec![strip],
            tendons: vec![tendon],
            joints: Vec::new(),
            contact_sites: Vec::new(),
            symmetry: Default::default(),
            solver_hints: Default::default(),
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        };
        let cfg = SolverConfig {
            integrator: IntegratorKind::DampedNewtonEuler,
            contact: ContactBackend::None,
            use_strain_jacobian: true,
            use_geometric_stiffness: use_k_geo,
            project_corot_hessian_spd: project_spd,
            world_fixed_inertia: false,
            newton_max_iters: 40,
            newton_tol: 1e-9,
            ..SolverConfig::default()
        };
        let mut world = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), cfg).unwrap();
        world.set_tendon_targets(&[0.020]);
        let mut total_iters = 0usize;
        let mut max_res = 0.0_f64;
        for _ in 0..20 {
            let diag = world.step(0.003).expect("step ok");
            total_iters += diag.newton_iters;
            max_res = max_res.max(diag.residual_inf);
        }
        (total_iters, max_res)
    };

    // Elastic regime (beta = 0): exact K_mat + K_geo delivers true quadratic Newton speedup!
    let (iters_mat0, res_mat0) = run_iters(false, false, 0.0);
    let (iters_geo0, res_geo0) = run_iters(true, false, 0.0);
    // Damped regime (beta = 0.001): safeguarded K_geo converges cleanly to machine precision!
    let (iters_mat, res_mat) = run_iters(false, false, 0.001);
    let (iters_geo, res_geo) = run_iters(true, false, 0.001);
    let (iters_geo_spd, res_geo_spd) = run_iters(true, true, 0.001);
    println!(
        "[K_geo] P_cr_err={p_cr_err_pct:.4}% | beta=0: K_mat={iters_mat0} ({res_mat0:.2e}) vs K_geo={iters_geo0} ({res_geo0:.2e}) | beta=1e-3: K_mat={iters_mat} ({res_mat:.2e}), K_geo={iters_geo} ({res_geo:.2e}), K_geo+SPD={iters_geo_spd} ({res_geo_spd:.2e})"
    );
    assert!(
        res_geo0 < 1e-8 && res_geo < 1e-8 && res_geo_spd < 1e-8,
        "K_geo Newton residual did not converge: res_geo0={res_geo0:e}, res_geo={res_geo:e}, res_geo_spd={res_geo_spd:e}"
    );
    assert!(
        iters_geo0 < iters_mat0,
        "K_geo must accelerate elastic Newton convergence under large compression: k_geo={iters_geo0} iters vs k_mat={iters_mat0} iters"
    );
}

#[test]
fn test_generalized_alpha_second_order_convergence_on_se3() {
    // Nonlinear 3D rigid body + curved spring-steel strip under gravity & off-axis torque (full SE(3) coupling),
    // starting smoothly from zero velocity (zero initial shock discontinuity at beam clamps).
    let build_world = || {
        let p0 = Vec3::new(0.0, 0.0, 0.30);
        let p1 = Vec3::new(0.12, 0.0, 0.30);
        let strip = make_curved_steel_strip(0, 0, 1, p0, p1, 4, 0.028, 0.0, 0.0);
        let mut b0 = make_body(0, p0, true, 0.30, [5e-4, 3e-4, 4e-4]);
        let mut b1 = make_body(1, p1, false, 0.25, [4e-4, 7e-4, 9e-4]);
        b0.rayleigh_alpha = 0.0;
        b1.rayleigh_alpha = 0.0;
        let graph = RigidFlexGraph {
            name: "gen_alpha_conv".into(),
            gravity: Vec3::new(2.0, -3.5, -9.81),
            bodies: vec![b0, b1],
            beams: vec![strip],
            tendons: Vec::new(),
            joints: Vec::new(),
            contact_sites: Vec::new(),
            symmetry: Default::default(),
            solver_hints: Default::default(),
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        };
        let cfg = SolverConfig {
            integrator: IntegratorKind::GeneralizedAlpha { rho_inf: 0.6 },
            contact: ContactBackend::None,
            use_strain_jacobian: true,
            use_geometric_stiffness: true,
            project_corot_hessian_spd: false,
            world_fixed_inertia: false,
            newton_max_iters: 30,
            newton_tol: 1e-11,
            ..SolverConfig::default()
        };
        FlexGraphWorld::new(graph, WorldSdf::flat_ground(), cfg).unwrap()
    };

    let t_end = 0.016_f64;
    let run_at_steps = |n_steps: usize| -> Se3 {
        let mut w = build_world();
        let dt = t_end / n_steps as f64;
        for _ in 0..n_steps {
            let d = w.step(dt).expect("GeneralizedAlpha step ok");
            assert!(d.residual_inf < 1e-7, "res={:e}", d.residual_inf);
        }
        w.state.poses[1]
    };

    let ref_pose = run_at_steps(512);
    let pose_err = |p: Se3| -> f64 {
        let dp = (p.pos - ref_pose.pos).norm();
        let dr = p.rot.mul(ref_pose.rot.conj()).log().norm();
        dp + dr
    };

    let e16 = pose_err(run_at_steps(16));
    let e32 = pose_err(run_at_steps(32));
    let e64 = pose_err(run_at_steps(64));
    let order_1 = (e16 / e32).log2();
    let order_2 = (e32 / e64).log2();
    println!(
        "[GeneralizedAlpha O(dt^2)] e16={e16:.3e}, e32={e32:.3e}, e64={e64:.3e}, orders=({order_1:.2}, {order_2:.2})"
    );
    assert!(
        order_1 >= 1.85 && order_2 >= 1.90,
        "GeneralizedAlpha must be 2nd-order on SE(3): e16={e16:.3e}, e32={e32:.3e}, e64={e64:.3e}, orders=({order_1:.2}, {order_2:.2})"
    );
}

#[test]
fn test_generalized_alpha_high_frequency_ringing_suppression_and_der() {
    // Part A: Impulse-excited 200 GPa steel arch (high-frequency axial ringing vs physical bounce).
    // Generalized-alpha with rho_inf=0.0 must aggressively damp spurious high-frequency acceleration
    // ringing compared to undamped trapezoidal rho_inf=1.0 while preserving physical motion.
    let run_ringing = |rho_inf: f64| -> (f64, f64) {
        let p0 = Vec3::new(0.0, 0.0, 0.20);
        let p1 = Vec3::new(0.12, 0.0, 0.20);
        let strip = make_curved_steel_strip(0, 0, 1, p0, p1, 6, 0.030, 0.0, 0.0);
        let mut b0 = make_body(0, p0, true, 0.28, [4.5e-4, 2.5e-4, 2.5e-4]);
        let mut b1 = make_body(1, p1, false, 0.28, [4.5e-4, 2.5e-4, 2.5e-4]);
        b0.rayleigh_alpha = 0.0;
        b1.rayleigh_alpha = 0.0;
        let graph = RigidFlexGraph {
            name: "steel_ringing".into(),
            gravity: Vec3::ZERO,
            bodies: vec![b0, b1],
            beams: vec![strip],
            tendons: Vec::new(),
            joints: Vec::new(),
            contact_sites: Vec::new(),
            symmetry: Default::default(),
            solver_hints: Default::default(),
            diff_params: Vec::new(),
            mesh_colliders: Vec::new(),
        };
        let cfg = SolverConfig {
            integrator: IntegratorKind::GeneralizedAlpha { rho_inf },
            contact: ContactBackend::None,
            use_strain_jacobian: true,
            use_geometric_stiffness: true,
            world_fixed_inertia: false,
            newton_max_iters: 40,
            newton_tol: 1e-9,
            ..SolverConfig::default()
        };
        let mut w = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), cfg).unwrap();
        // Give the strip a smooth physical initial velocity field (linearly interpolated along x)
        // plus a crisp 0.5 um axial perturbation on the midpoint node (~30 N >50 kHz steel ringing).
        let free_ids = &w.analysis.indexing.beam_maps[0].free_node_ids;
        let n_el_f = 6.0_f64;
        for (li, &nid) in free_ids.iter().enumerate() {
            let u = (li + 1) as f64 / n_el_f;
            w.state.vels[nid].0[0] = -0.15 * u;
        }
        w.state.vels[1].0[0] = -0.15;
        let mid_nid = free_ids[2];
        w.state.poses[mid_nid].pos.0[0] += 5e-7;

        let dt = 0.001;
        let mut hf_accel_rms_sq = 0.0;
        let n_steps = 40;
        for step in 0..n_steps {
            let d = w.step(dt).expect("ringing step ok");
            assert!(d.residual_inf < 1e-5, "rho={rho_inf} step={step} res={:e}", d.residual_inf);
            if step >= 20 {
                let a_mid = w.state.accels[mid_nid].lin().norm();
                hf_accel_rms_sq += a_mid * a_mid;
            }
        }
        let hf_rms = (hf_accel_rms_sq / 20.0).sqrt();
        let body_disp = (w.state.poses[1].pos.x() - p1.x()).abs();
        (hf_rms, body_disp)
    };

    let (rms_hi, disp_hi) = run_ringing(0.95);
    let (rms_mid, _disp_mid) = run_ringing(0.5);
    let (rms_max_damp, disp_max_damp) = run_ringing(0.0);
    println!(
        "[GeneralizedAlpha HF Ringing] rms(0.95)={rms_hi:.2e}, rms(0.5)={rms_mid:.2e}, rms(0.0)={rms_max_damp:.2e} | disp(0.95)={disp_hi:.6}m, disp(0.0)={disp_max_damp:.6}m"
    );

    assert!(
        rms_max_damp < 0.25 * rms_hi && rms_mid < rms_hi,
        "GeneralizedAlpha must monotonically suppress high-freq ringing: rms(0.95)={rms_hi:.2e}, rms(0.5)={rms_mid:.2e}, rms(0.0)={rms_max_damp:.2e}"
    );
    assert!(
        (disp_max_damp - disp_hi).abs() / disp_hi.max(1e-9) < 0.10,
        "low-frequency physical displacement should be preserved: disp(0.95)={disp_hi:.6} vs disp(0.0)={disp_max_damp:.6}"
    );

    // Part B: Verify GeneralizedAlpha also integrates 3D Discrete Elastic Rods (with twist DOFs) cleanly!
    let n_el = 6;
    let dl = 0.025;
    let poses: Vec<Se3> = (0..=n_el)
        .map(|i| Se3::new(Vec3::new(i as f64 * dl, 0.0, 0.2), Quat::IDENTITY))
        .collect();
    let der = BeamEdgeSpec {
        id: 0,
        name: "der_ga".into(),
        body_a: 0,
        clamp_a: Se3::IDENTITY,
        body_b: None,
        clamp_b: None,
        n_elements: n_el,
        formulation: BeamFormulation::DiscreteElasticRod,
        section: BeamSection::Circular { radius: 0.002 },
        material: BeamMaterial::NITINOL,
        thin_shell_compat: false,
        prestress_frac: 0.0,
        centerline_rest_poses: poses,
        element_lengths: vec![dl; n_el],
        element_transforms: None,
        interior_node_contact_radius: None,
        enable_self_contact: false,
    };
    let graph = RigidFlexGraph {
        name: "der_gen_alpha".into(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        bodies: vec![make_body(0, Vec3::new(0.0, 0.0, 0.2), true, 1.0, [1e-2; 3])],
        beams: vec![der],
        tendons: Vec::new(),
        joints: Vec::new(),
        contact_sites: Vec::new(),
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };
    let mut cfg = SolverConfig::nonlinear_generalized_alpha(0.5);
    cfg.contact = ContactBackend::None;
    let mut w = FlexGraphWorld::new(graph, WorldSdf::flat_ground(), cfg).unwrap();
    // Apply initial twist velocity on edges to exercise aux_der_theta_accels
    if let Some(ref mut dst) = w.state.der_states[0] {
        for v in &mut dst.theta_vel {
            *v = 0.5;
        }
    }
    for _ in 0..25 {
        let d = w.step(0.002).expect("DER GeneralizedAlpha step ok");
        assert!(d.residual_inf < 1e-8 && !d.failed);
    }
    let tip = w.state.poses[*w.analysis.indexing.beam_maps[0].free_node_ids.last().unwrap()].pos;
    // Analytical self-weight cantilever sag of r=2mm L=150mm NiTi rod is ~0.068 mm -> z ~ 0.19993 m
    assert!(
        tip.z() < 0.19998 && tip.z() > 0.1990,
        "DER cantilever gravity sag out of physical range: z={}",
        tip.z()
    );
}

#[test]
fn test_serpworm5_v9_needle_clutch_stepping() {
    use fg_robots::{build_archetype_by_name, build_archetype_default_world};
    let graph = build_archetype_by_name("serpworm_v9_needle").expect("build v9 needle");
    let world_sdf = build_archetype_default_world("serpworm_v9_needle").expect("build v9 world");
    // Verify Option-1 needle clutch drag and 1.5 deg backlash propagated into contact sites
    match graph.contact_sites[0].mode {
        ContactMode::RatchetWheel {
            clutch_drag_nm,
            rolling_resistance,
            backlash_rad,
            mu_fwd,
            ..
        } => {
            assert!((clutch_drag_nm - 0.0018).abs() < 1e-12);
            assert!((rolling_resistance - 0.030).abs() < 1e-12);
            assert!((backlash_rad - 1.5_f64.to_radians()).abs() < 1e-12);
            assert!((mu_fwd - 0.68).abs() < 1e-12);
        }
        other => panic!("expected RatchetWheel, got {other:?}"),
    }

    let mut cfg = SolverConfig::serpworm_arpc_parity();
    cfg.use_geometric_stiffness = true;
    cfg.project_corot_hessian_spd = true;
    let mut world = FlexGraphWorld::new(graph, world_sdf, cfg).expect("world init");

    // Step with gentle peristaltic wave and verify full finite stability + contact grounding
    for k in 0..40 {
        let t = k as f64 * 0.0005;
        let mut targets = vec![0.0; 14];
        for seg in 0..5 {
            let phase = 2.0 * std::f64::consts::PI * (1.2 * t - 0.2 * seg as f64);
            let cmd = 0.55 * (1.0 - phase.cos());
            targets[2 * seg] = cmd;
            targets[2 * seg + 1] = cmd;
        }
        world.set_all_targets(&targets);
        let d = world.step(0.0005).expect("v9 needle step ok");
        assert!(!d.failed && d.residual_inf.is_finite());
    }
    let active_wheels = world
        .state
        .contact_normal_forces
        .iter()
        .filter(|&&fn_i| fn_i > 0.1)
        .count();
    assert!(
        active_wheels >= 10,
        "expected >=10 grounded wheels on v9 needle preset, got {active_wheels}"
    );
}

#[test]
fn test_rom_1strip_nl_potential_grad_hess_fd_exact() {
    use fg_solver::{
        eval_1strip_nl_basis_grad, eval_1strip_nl_energy_grad_hess, eval_1strip_nl_grad,
    };
    let mut coef = [0.0; 31];
    for (i, c) in coef.iter_mut().enumerate() {
        *c = ((i as f64) * 1.37 - 11.5).sin() * 250.0 + ((i % 5) as f64 - 2.0) * 120.0;
    }
    let u = Vec6([0.024, -0.009, 0.006, -0.14, 0.19, -0.22]);
    let (_e0, g_an, h_an) = eval_1strip_nl_energy_grad_hess(u, &coef);
    let g_fast = eval_1strip_nl_grad(u, &coef);
    assert!(
        (g_an - g_fast).norm() < 1e-12,
        "fast grad mismatch: {}",
        (g_an - g_fast).norm()
    );

    // Check basis grad dot coef == g_an
    let bmat = eval_1strip_nl_basis_grad(u);
    for (r, row) in bmat.iter().enumerate() {
        let s: f64 = row.iter().zip(coef.iter()).map(|(&a, &b)| a * b).sum();
        assert!(
            (s - g_an.0[r]).abs() < 1e-12,
            "basis grad row {r} mismatch: {s} vs {}",
            g_an.0[r]
        );
    }

    // Central FD audit for BOTH gradient vs energy AND 6x6 Hessian vs gradient
    let eps = 1e-6;
    for j in 0..6 {
        let mut up = u;
        let mut um = u;
        up.0[j] += eps;
        um.0[j] -= eps;
        let (ep, gp, _) = eval_1strip_nl_energy_grad_hess(up, &coef);
        let (em, gm, _) = eval_1strip_nl_energy_grad_hess(um, &coef);
        let fd_g = (ep - em) / (2.0 * eps);
        let rel_g = (g_an.0[j] - fd_g).abs() / fd_g.abs().max(1.0);
        assert!(
            rel_g < 1e-9,
            "dU/du[{j}] FD mismatch: an={}, fd={fd_g}, rel={rel_g:.3e}",
            g_an.0[j]
        );
        for i in 0..6 {
            let fd_h = (gp.0[i] - gm.0[i]) / (2.0 * eps);
            let rel_h = (h_an.0[i][j] - fd_h).abs() / fd_h.abs().max(1.0);
            assert!(
                rel_h < 1e-8,
                "d2U/du[{i}][{j}] FD mismatch: an={}, fd={fd_h}, rel={rel_h:.3e}",
                h_an.0[i][j]
            );
            assert!(
                (h_an.0[i][j] - h_an.0[j][i]).abs() < 1e-12,
                "Hessian asymmetric at ({i},{j})"
            );
        }
    }
}

#[test]
fn test_pure_rust_rom_calibration_locomotion_and_rayon_throughput() {
    use fg_robots::{build_archetype_by_name, build_archetype_default_world};
    use fg_solver::{RomBatchPool, RomSerpWormConfig, RomSerpWormWorld, SteelStripRom};
    use std::sync::Arc;
    use std::time::Instant;

    let graph = build_archetype_by_name("serpworm_v9_needle").expect("build v9 needle");
    let world_sdf = build_archetype_default_world("serpworm_v9_needle").expect("build v9 world");

    let t_fit = Instant::now();
    let rom = SteelStripRom::fit_from_serpworm_graph(&graph, 64).expect("pure-Rust ROM fit");
    let fit_ms = t_fit.elapsed().as_secs_f64() * 1000.0;
    let st = &rom.fit_stats;
    println!(
        "[Pure-Rust ROM Calibration] n={} in {:.1} ms | k0_min_eig={:.2e} | F_R2={:.5} (RMSE={:.3} N) | M_R2={:.5} (RMSE={:.4} N*m) | bow_MAE={:.3} mm | bow_q_MAE={:.3} mm",
        st.n_samples, fit_ms, st.k0_min_eig, st.f_r2, st.f_rmse_n, st.m_r2, st.m_rmse_nm, st.bow_mae_mm, st.bow_q_mae_mm
    );
    assert!(st.k0_min_eig > 1e-3, "K0_std must be strictly SPD");
    assert!(st.f_r2 > 0.995, "ROM force R^2 too low: {}", st.f_r2);
    assert!(st.m_r2 > 0.990, "ROM moment R^2 too low: {}", st.m_r2);
    assert!(st.bow_mae_mm < 1.5, "mid-arch bow MAE too high: {} mm", st.bow_mae_mm);
    assert!(st.bow_q_mae_mm < 1.5, "quarter-arch bow MAE too high: {} mm", st.bow_q_mae_mm);

    // JSON round-trip check
    let json = rom.to_json_string().expect("serialize ROM");
    let rom2 = SteelStripRom::from_json_str(&json).expect("deserialize ROM");
    assert!((rom.l_rest - rom2.l_rest).abs() < 1e-15);
    assert!((rom.k0_std.0[0][0] - rom2.k0_std.0[0][0]).abs() < 1e-12);

    // Full 5-segment peristaltic forward locomotion verification (v9 needle clutch)
    let cfg = RomSerpWormConfig {
        tangent_interval: 4,
        ..RomSerpWormConfig::default()
    };
    let mut world = RomSerpWormWorld::new(graph, Arc::new(rom), world_sdf, cfg).expect("rom world");
    let x0_head = world.poses[0].pos.x();
    let dt = 0.001;
    let n_steps = 800usize;
    let t_run = Instant::now();
    for k in 0..n_steps {
        let t = k as f64 * dt;
        let mut targets = [0.0; 14];
        for seg in 0..5 {
            let phase = 2.0 * std::f64::consts::PI * (1.2 * t - 0.22 * seg as f64);
            let cmd = 1.15 * (1.0 - phase.cos());
            targets[2 * seg] = cmd;
            targets[2 * seg + 1] = cmd;
        }
        world.set_all_targets(&targets);
        let d = world.step(dt).expect("rom step ok");
        assert!(!d.failed && d.max_quat_norm_err < 1e-12);
    }
    let single_s = t_run.elapsed().as_secs_f64();
    let single_sps = n_steps as f64 / single_s;
    // In SerpWorm's topology frame, axle = +Y and up = +Z => ratchet-free forward axis is up x axle = -X.
    let dx_forward = -(world.poses[0].pos.x() - x0_head);
    println!(
        "[Pure-Rust ROM 5-seg v9 Needle-Clutch] 1-thread: {:.0} steps/s ({:.1} us/step) | 0.8s forward (-X) travel = {:.1} mm",
        single_sps,
        1e6 / single_sps,
        dx_forward * 1000.0
    );
    assert!(
        dx_forward > 0.020,
        "expected positive forward (-X) crawling >20 mm in 0.8s, got {:.2} mm",
        dx_forward * 1000.0
    );

    // Rayon parallel batch throughput check (16 envs x 250 steps = 4000 env-steps)
    world.reset();
    let batch = 16usize;
    let mut pool = RomBatchPool::new(&world, batch, 0).expect("rom batch pool");
    let actions = vec![0.8_f64; batch * pool.num_actuators()];
    let t_batch = Instant::now();
    pool.step_batch_n(250, dt, Some(&actions)).expect("batch step");
    let batch_s = t_batch.elapsed().as_secs_f64();
    let batch_sps = (batch * 250) as f64 / batch_s;
    println!(
        "[Pure-Rust ROM Rayon Batch B={batch}] {:.0} env-steps/s ({:.2} us/env-step)",
        batch_sps,
        1e6 / batch_sps
    );
    assert!(pool.envs.iter().all(|e| !e.failed));
}

#[test]
fn test_rom_adjoint_controls_and_params_match_central_fd_and_online_sysid() {
    use fg_robots::{build_archetype_by_name, build_archetype_default_world};
    use fg_solver::{
        compute_rom_trajectory_adjoint, get_rom_diff_param, rom_online_sysid, set_rom_diff_param,
        PoseTrackingLoss, RomDiffParamKind, RomDiffParamSpec, RomSerpWormConfig, RomSerpWormWorld,
        RomSysIdConfig, SteelStripRom, TrajectoryLoss,
    };
    use std::sync::Arc;

    let graph = build_archetype_by_name("serpworm_v9_needle").expect("build v9 needle");
    let world_sdf = build_archetype_default_world("serpworm_v9_needle").expect("build v9 world");
    let rom = Arc::new(SteelStripRom::fit_from_serpworm_graph(&graph, 48).expect("ROM fit"));
    let cfg = RomSerpWormConfig {
        tangent_interval: 1,
        strip_bow_contact: false,
        ..RomSerpWormConfig::default()
    };
    let mut world = RomSerpWormWorld::new(graph, rom, world_sdf, cfg).expect("rom world");

    // Settle onto ground with active peristaltic motion so wheels are rolling/locked and tendons tense
    let dt = 0.001;
    for k in 0..80 {
        let t = k as f64 * dt;
        let mut cmd = [0.0; 14];
        for seg in 0..5 {
            let phase = 2.0 * std::f64::consts::PI * (2.5 * t - 0.25 * seg as f64);
            let v = 1.2 * (1.0 - phase.cos());
            cmd[2 * seg] = v;
            cmd[2 * seg + 1] = v;
        }
        cmd[10] = 0.25;
        cmd[11] = -0.20;
        world.set_all_targets(&cmd);
        world.step(dt).unwrap();
    }
    let settled = world.clone();

    // 1. Build 14-step control trajectory + shifted target poses
    let n_steps = 14usize;
    let mut controls = Vec::with_capacity(n_steps);
    for k in 0..n_steps {
        let t = (80 + k) as f64 * dt;
        let mut u = vec![0.0; 14];
        for seg in 0..5 {
            let phase = 2.0 * std::f64::consts::PI * (2.5 * t - 0.25 * seg as f64);
            let v = 1.2 * (1.0 - phase.cos());
            u[2 * seg] = v;
            u[2 * seg + 1] = v;
        }
        u[10] = 0.28;
        u[11] = -0.22;
        controls.push(u);
    }

    let mut target_poses = Vec::with_capacity(n_steps + 1);
    let mut w_ref = settled.clone();
    target_poses.push(w_ref.poses.clone());
    for u in &controls {
        w_ref.set_all_targets(u);
        w_ref.step(dt).unwrap();
        let mut shifted = w_ref.poses.clone();
        for p in &mut shifted {
            p.pos += Vec3::new(-0.004, 0.002, 0.001);
        }
        target_poses.push(shifted);
    }
    let loss_fn = PoseTrackingLoss {
        target_poses,
        target_vels: None,
        tracked_nodes: Vec::new(),
        weight_pos: 2000.0,
        weight_rot: 5.0,
        weight_vel: 0.0,
        weight_ctrl: 1e-3,
    };

    let params = vec![
        RomDiffParamSpec::new("strip_k", RomDiffParamKind::StripStiffnessScale, 0.3, 3.0),
        RomDiffParamSpec::new("mass_scale", RomDiffParamKind::MassScale, 0.5, 2.0),
        RomDiffParamSpec::new("tendon_k", RomDiffParamKind::TendonStiffness, 1000.0, 20000.0),
        RomDiffParamSpec::new("wheel_rolling", RomDiffParamKind::WheelRolling, 0.005, 0.30),
        RomDiffParamSpec::new("clutch_drag", RomDiffParamKind::WheelClutchDragNm, 0.0001, 0.015),
    ];

    let mut w_adj = settled.clone();
    let adj = compute_rom_trajectory_adjoint(&mut w_adj, &controls, dt, &loss_fn, &params)
        .expect("rom adjoint ok");
    println!(
        "[Differentiable ROM Adjoint] T={} (196 ctrls + 5 params) | fwd={:.2} ms, bwd={:.2} ms, loss={:.4e}",
        n_steps, adj.forward_ms, adj.backward_ms, adj.loss
    );
    assert!(adj.loss > 0.0 && adj.loss.is_finite());

    let eval_loss_only = |w_init: &RomSerpWormWorld, ctrls: &[Vec<f64>]| -> f64 {
        let mut w = w_init.clone();
        let mut l = 0.0;
        for (k, u) in ctrls.iter().enumerate() {
            l += loss_fn.step_loss_and_grad(k, &w.poses, &w.vels, Some(u)).0;
            w.set_all_targets(u);
            w.step(dt).unwrap();
        }
        l += loss_fn.step_loss_and_grad(ctrls.len(), &w.poses, &w.vels, None).0;
        l
    };

    // Central FD audit on sampled control entries (early & mid horizon, joints + tendons)
    let mut ctrl_errs = Vec::new();
    for &(step_i, act_i) in &[(0usize, 0usize), (0usize, 10usize), (5usize, 10usize)] {
        let eps = 1e-5;
        let mut cp = controls.clone();
        let mut cm = controls.clone();
        cp[step_i][act_i] += eps;
        cm[step_i][act_i] -= eps;
        let fd = (eval_loss_only(&settled, &cp) - eval_loss_only(&settled, &cm)) / (2.0 * eps);
        let an = adj.grad_controls[step_i][act_i];
        let rel = (an - fd).abs() / fd.abs().max(1e-6);
        if rel >= 5e-3 {
            ctrl_errs.push(format!("u[{step_i}][{act_i}] an={an:.6e} fd={fd:.6e} rel={rel:.3e}"));
        }
    }
    assert!(ctrl_errs.is_empty(), "ROM adjoint ctrl mismatches: {:?}", ctrl_errs);

    // Central FD audit on all 5 active physical parameters
    for (pi, sp) in params.iter().enumerate() {
        let cur = get_rom_diff_param(&settled, sp.kind);
        let eps = match sp.kind {
            RomDiffParamKind::WheelClutchDragNm => 1e-6,
            RomDiffParamKind::TendonStiffness => 1e-1,
            _ => 1e-5,
        };
        let mut wp = settled.clone();
        let mut wm = settled.clone();
        set_rom_diff_param(&mut wp, sp.kind, cur + eps);
        set_rom_diff_param(&mut wm, sp.kind, cur - eps);
        let fd = (eval_loss_only(&wp, &controls) - eval_loss_only(&wm, &controls)) / (2.0 * eps);
        let an = adj.grad_params[pi];
        let rel = (an - fd).abs() / fd.abs().max(1e-6);
        println!(
            "  param {:>14}: adj={:+.6e}, fd={:+.6e}, rel_err={:.3e}",
            sp.name, an, fd, rel
        );
        assert!(
            rel < 5e-3,
            "ROM adjoint dL/d({}) mismatch: an={an:.6e}, fd={fd:.6e}, rel={rel:.3e}",
            sp.name
        );
    }

    // 2. Millisecond Online System Identification: recover unknown (strip_k, wheel_rolling, clutch_drag)
    let mut w_true = settled.clone();
    set_rom_diff_param(&mut w_true, RomDiffParamKind::StripStiffnessScale, 1.25);
    set_rom_diff_param(&mut w_true, RomDiffParamKind::WheelRolling, 0.085);
    set_rom_diff_param(&mut w_true, RomDiffParamKind::WheelClutchDragNm, 0.0036);

    let mut obs_poses = Vec::with_capacity(n_steps + 1);
    obs_poses.push(w_true.poses.clone());
    for u in &controls {
        w_true.set_all_targets(u);
        w_true.step(dt).unwrap();
        obs_poses.push(w_true.poses.clone());
    }
    let sysid_loss = PoseTrackingLoss::new(obs_poses, 5000.0, 20.0);
    let sysid_params = vec![
        RomDiffParamSpec::new("strip_k", RomDiffParamKind::StripStiffnessScale, 0.5, 2.0),
        RomDiffParamSpec::new("wheel_rolling", RomDiffParamKind::WheelRolling, 0.005, 0.25),
        RomDiffParamSpec::new("clutch_drag", RomDiffParamKind::WheelClutchDragNm, 0.0002, 0.012),
    ];

    let mut w_est = settled.clone();
    set_rom_diff_param(&mut w_est, RomDiffParamKind::StripStiffnessScale, 0.92);
    set_rom_diff_param(&mut w_est, RomDiffParamKind::WheelRolling, 0.030);
    set_rom_diff_param(&mut w_est, RomDiffParamKind::WheelClutchDragNm, 0.0014);

    let sysid = rom_online_sysid(
        &mut w_est,
        &controls,
        dt,
        &sysid_loss,
        &sysid_params,
        &RomSysIdConfig {
            max_iters: 45,
            lr: 0.08,
            grad_tol: 1e-9,
            rel_loss_tol: 1e-8,
        },
    )
    .expect("rom online sysid ok");

    println!(
        "[ROM Online SysID] {} iters in {:.1} ms | loss: {:.3e} -> {:.3e}",
        sysid.iterations, sysid.elapsed_ms, sysid.initial_loss, sysid.final_loss
    );
    let true_vals = [1.25, 0.085, 0.0036];
    for (i, &tv) in true_vals.iter().enumerate() {
        let rel_err = (sysid.recovered_values[i] - tv).abs() / tv;
        println!(
            "  {:>14}: init={:.5} -> rec={:.5} (true={:.5}, err={:.2}%)",
            sysid.param_names[i],
            sysid.initial_values[i],
            sysid.recovered_values[i],
            tv,
            rel_err * 100.0
        );
    }
    assert!(
        sysid.final_loss < sysid.initial_loss * 1e-3,
        "SysID loss failed to drop >1000x: {} -> {}",
        sysid.initial_loss,
        sysid.final_loss
    );
    assert!(
        (sysid.recovered_values[0] - 1.25).abs() / 1.25 < 0.02,
        "strip_k recovery error > 2%: {}",
        sysid.recovered_values[0]
    );
}

#[test]
fn test_rom_adjoint_bow_wheelmu_solref_mass_and_state_guard() {
    use fg_robots::{build_archetype_by_name, build_archetype_default_world, build_serpworm, SerpWormConfig, SerpWormPreset};
    use fg_solver::{
        compute_rom_trajectory_adjoint, get_rom_diff_param, PoseTrackingLoss, RomDiffParamKind,
        RomDiffParamSpec, RomSerpWormConfig, RomSerpWormWorld, SteelStripRom, TrajectoryLoss,
    };

    // Include positive-mode SolRefImp sites so MassScale exercises both inertia & SolRefImp branches
    let mut g_cfg = SerpWormConfig::from_preset(SerpWormPreset::V9NeedleClutchHard, 3, 12);
    g_cfg.plate_masses_kg = Some(vec![0.25; 6]);
    let mut graph = build_serpworm(&g_cfg, None);
    for site in &mut graph.contact_sites {
        site.solref_imp = Some(SolRefImp::from_mujoco([0.004, 1.0], [0.9, 0.95, 0.001, 0.5, 2.0]));
    }
    let world_sdf = build_archetype_default_world("serpworm_v9_needle").expect("world sdf");
    let rom = Arc::new(SteelStripRom::fit_from_serpworm_graph(&graph, 32).expect("fit"));
    let cfg = RomSerpWormConfig {
        tangent_interval: 3,
        strip_bow_contact: true,
        plate_shell_contact: true,
        include_nonlinear_hessian: true,
        ..RomSerpWormConfig::default()
    };
    let mut world = RomSerpWormWorld::new(graph, rom, world_sdf, cfg).expect("world");

    // Settle while actively pulling tendons so tension & bow deflection engage SDF smoothly
    let dt = 0.001;
    for k in 0..45 {
        let t = k as f64 * dt;
        let cmd: Vec<f64> = (0..world.num_total_actuators())
            .map(|a| if a < 6 { 1.4 + 0.4 * (6.0 * t + a as f64).sin() } else { 0.15 })
            .collect();
        world.set_all_targets(&cmd);
        world.step(dt).unwrap();
    }
    let settled = world.clone();
    assert_ne!(settled.config.tangent_interval, 1);

    let n_steps = 8;
    let controls: Vec<Vec<f64>> = (0..n_steps)
        .map(|k| {
            let t = (45 + k) as f64 * dt;
            (0..world.num_total_actuators())
                .map(|a| if a < 6 { 1.5 + 0.3 * (8.0 * t + a as f64).cos() } else { -0.1 })
                .collect()
        })
        .collect();

    let mut target_poses = Vec::with_capacity(n_steps + 1);
    let mut w_ref = settled.clone();
    target_poses.push(w_ref.poses.clone());
    for u in &controls {
        w_ref.set_all_targets(u);
        w_ref.step(dt).unwrap();
        let shifted = w_ref
            .poses
            .iter()
            .map(|p| Se3::new(p.pos + Vec3::new(-0.002, 0.0015, -0.0005), p.rot))
            .collect();
        target_poses.push(shifted);
    }
    let loss_fn = PoseTrackingLoss {
        target_poses,
        target_vels: None,
        tracked_nodes: Vec::new(),
        weight_pos: 1500.0,
        weight_rot: 4.0,
        weight_vel: 0.0,
        weight_ctrl: 1e-3,
    };

    let params = vec![
        RomDiffParamSpec::new("wheel_mu", RomDiffParamKind::WheelMu, 0.1, 2.0),
        RomDiffParamSpec::new("tendon_k", RomDiffParamKind::TendonStiffness, 500.0, 25000.0),
        RomDiffParamSpec::new("mass_scale", RomDiffParamKind::MassScale, 0.4, 2.5),
        RomDiffParamSpec::new("strip_k", RomDiffParamKind::StripStiffnessScale, 0.3, 3.0),
    ];

    let mut w_adj = settled.clone();
    let adj = compute_rom_trajectory_adjoint(&mut w_adj, &controls, dt, &loss_fn, &params)
        .expect("adjoint ok");

    // Verify caller state + tangent_interval preserved identically on Ok
    assert_eq!(w_adj.step_count, settled.step_count);
    assert_eq!(w_adj.config.tangent_interval, settled.config.tangent_interval);
    for (a, b) in w_adj.poses.iter().zip(settled.poses.iter()) {
        assert!((a.pos - b.pos).norm() < 1e-12);
    }
    assert!(adj.grad_params.iter().all(|v| v.is_finite()));

    let eval_loss = |w0: &RomSerpWormWorld, ctrls: &[Vec<f64>]| -> f64 {
        let mut w = w0.clone();
        w.config.tangent_interval = 1;
        let mut l = 0.0;
        for (k, u) in ctrls.iter().enumerate() {
            l += loss_fn.step_loss_and_grad(k, &w.poses, &w.vels, Some(u)).0;
            w.set_all_targets(u);
            w.step(dt).unwrap();
        }
        l + loss_fn.step_loss_and_grad(ctrls.len(), &w.poses, &w.vels, None).0
    };

    for (pi, sp) in params.iter().enumerate() {
        let cur = get_rom_diff_param(&settled, sp.kind);
        let eps = if sp.kind == RomDiffParamKind::TendonStiffness {
            0.2
        } else {
            1e-5
        };
        let mut wp = settled.clone();
        let mut wm = settled.clone();
        fg_solver::set_rom_diff_param(&mut wp, sp.kind, cur + eps);
        fg_solver::set_rom_diff_param(&mut wm, sp.kind, cur - eps);
        let fd = (eval_loss(&wp, &controls) - eval_loss(&wm, &controls)) / (2.0 * eps);
        let an = adj.grad_params[pi];
        let rel = (an - fd).abs() / fd.abs().max(1e-6);
        assert!(
            rel < 1e-2,
            "ROM param {} bow/SolRef FD mismatch: an={an:.6e}, fd={fd:.6e}, rel={rel:.3e}",
            sp.name
        );
    }

    // Verify caller state preserved on Err
    let err_res = compute_rom_trajectory_adjoint(&mut w_adj, &controls, -0.001, &loss_fn, &params);
    assert!(err_res.is_err());
    assert_eq!(w_adj.step_count, settled.step_count);
    assert_eq!(w_adj.config.tangent_interval, settled.config.tangent_interval);
    let _ = build_archetype_by_name("serpworm_5").unwrap();
}

#[test]
fn test_rom_straight_strip_odd_elements_backlash_and_wall_forces() {
    use fg_robots::{build_serpworm, SerpWormConfig, SerpWormPreset};
    use fg_sdf::{CylinderSdf, WorldSdf};
    use fg_solver::{RomSerpWormConfig, RomSerpWormWorld, SteelStripRom};

    // Straight stress-free strips with odd n_elements = 7 & needle clutch must condense cleanly to SPD K0
    let mut cfg = SerpWormConfig::from_preset(SerpWormPreset::V9NeedleClutchHard, 2, 7);
    cfg.stress_free_bow_m = Some(0.0);
    let graph = build_serpworm(&cfg, None);
    let rom = Arc::new(SteelStripRom::condense_k0_from_graph(&graph).expect("straight condense"));
    assert!(
        rom.fit_stats.k0_min_eig > 0.0,
        "expected positive k0_min_eig, got {}",
        rom.fit_stats.k0_min_eig
    );

    // Pipe + ground terrain exercises plate_shell_contact & strip wall vs ground separation
    let mut sdf = WorldSdf::new(MaterialLibrary::standard());
    sdf.add_unbounded(Arc::new(PlaneSdf::flat_ground(0.0, MAT_HARD_FLOOR)));
    sdf.add_unbounded(Arc::new(CylinderSdf::new(
        Se3::new(
            Vec3::new(0.0, 0.0, 0.025),
            Quat::from_axis_angle(Vec3::EY, std::f64::consts::FRAC_PI_2),
        ),
        0.036,
        None,
        MAT_ACRYLIC_WALL,
        true,
    )));

    let mut world = RomSerpWormWorld::new(
        graph,
        rom,
        sdf,
        RomSerpWormConfig {
            tangent_interval: 4,
            strip_bow_contact: true,
            plate_shell_contact: true,
            ..RomSerpWormConfig::default()
        },
    )
    .expect("pipe rom world");

    let dt = 0.001;
    let mut saw_wall = false;
    let mut saw_ground = false;
    let mut saw_free_roll_regime = false;
    let mut saw_cached_step = false;
    for step in 0..90 {
        let sign = if step < 45 { 1.0 } else { -0.4 };
        let cmds: Vec<f64> = (0..world.num_total_actuators())
            .map(|i| if i < 4 { 1.1 * sign } else { 0.25 * sign })
            .collect();
        world.set_all_targets(&cmds);
        let diag = world.step(dt).unwrap();
        assert!(!diag.failed);
        if !diag.rebuilt_tangent {
            saw_cached_step = true;
        }
        if world.last_strip_wall_force.iter().any(|&f| f > 0.0)
            || world.plate_wall_force().iter().any(|&f| f > 0.0)
        {
            saw_wall = true;
        }
        if world.last_strip_ground_force.iter().any(|&f| f > 0.0) {
            saw_ground = true;
        }
        if world.ratchet_play().iter().any(|&p| p > 0.0) {
            saw_free_roll_regime = true;
        }
    }
    assert!(saw_cached_step, "expected reused Cholesky steps with tangent_interval=4");
    assert!(saw_wall || saw_ground, "expected wall or ground contact force telemetry");
    assert!(saw_free_roll_regime, "expected backlash ratchet_play activation under reverse motion");
    assert_eq!(world.telemetry_dims().n_segments, 2);
}

#[test]
fn test_rom_generic_world_and_adjoint_multi_archetypes() {
    use fg_ir::{DiffParamKind, DiffParamSpec};
    use fg_robots::{build_archetype_by_name, build_archetype_default_world};
    use fg_solver::rom::GenericRomWorld;
    use fg_solver::rom_adjoint::{
        compute_generic_rom_adjoint, generic_rom_online_sysid, get_generic_rom_diff_param,
        set_generic_rom_diff_param,
    };
    use fg_solver::{PoseTrackingLoss, RomSerpWormConfig, RomSysIdConfig, TrajectoryLoss};

    let cases: [(&str, Vec<DiffParamSpec>); 4] = [
        (
            "serpworm_v9_needle",
            vec![
                DiffParamSpec::shared("mu_fwd", DiffParamKind::ContactMuFwd),
                DiffParamSpec::shared("clutch", DiffParamKind::ClutchDragNm),
                DiffParamSpec::shared("rolling", DiffParamKind::RollingResistance),
                DiffParamSpec::shared("alpha", DiffParamKind::RayleighAlpha),
                DiffParamSpec::shared("beta", DiffParamKind::RayleighBeta),
            ],
        ),
        (
            "tendon_endoscope_3d",
            vec![
                DiffParamSpec::shared("youngs", DiffParamKind::BeamYoungsModulus),
                DiffParamSpec::shared("tendon_k", DiffParamKind::TendonStiffness),
                DiffParamSpec::shared("wall_k", DiffParamKind::WallStiffness),
            ],
        ),
        (
            "flexspine_centipede",
            vec![
                DiffParamSpec::shared("youngs", DiffParamKind::BeamYoungsModulus),
                DiffParamSpec::shared("joint_kp", DiffParamKind::JointKp),
                DiffParamSpec::shared("joint_kd", DiffParamKind::JointKd),
            ],
        ),
        (
            "tensegrity_6bar",
            vec![
                DiffParamSpec::shared("joint_kp", DiffParamKind::JointKp),
                DiffParamSpec::shared("mass0", DiffParamKind::BodyMass),
            ],
        ),
    ];

    let dt = 0.001;
    let mut all_errors: Vec<String> = Vec::new();
    for (name, params) in cases {
        let graph = build_archetype_by_name(name).expect("archetype graph");
        let sdf = build_archetype_default_world(name).expect("archetype world");
        let mut gworld =
            GenericRomWorld::from_graph(graph, None, sdf, RomSerpWormConfig::default(), 48)
                .unwrap_or_else(|e| panic!("GenericRomWorld failed for {name}: {e}"));

        // Warmup with archetype-appropriate amplitudes so contacts & actuators settle cleanly
        let n_act = gworld.num_total_actuators();
        let warmup_steps = if name == "serpworm_v9_needle" { 80 } else { 20 };
        let make_cmd = |step_i: usize| -> Vec<f64> {
            let t = (step_i as f64) * dt;
            if name == "serpworm_v9_needle" {
                let mut u = vec![0.0; n_act];
                for seg in 0..5 {
                    let phase = 2.0 * std::f64::consts::PI * (2.5 * t - 0.25 * seg as f64);
                    let v = 1.2 * (1.0 - phase.cos());
                    u[2 * seg] = v;
                    u[2 * seg + 1] = v;
                }
                if n_act >= 12 {
                    u[10] = 0.25;
                    u[11] = -0.20;
                }
                u
            } else if name == "tendon_endoscope_3d" {
                (0..n_act)
                    .map(|a| 0.008 + 0.005 * ((step_i as f64) * 0.2 + a as f64 * 1.1).sin())
                    .collect()
            } else {
                (0..n_act)
                    .map(|a| 0.4 * ((step_i as f64) * 0.25 + a as f64 * 0.5).sin() + 0.3)
                    .collect()
            }
        };

        for step in 0..warmup_steps {
            let cmd = make_cmd(step);
            gworld.set_all_targets(&cmd);
            let d = gworld.step(dt).expect("warmup step ok");
            assert!(
                !d.failed,
                "{name} failed during warmup at step {step}: fit_stats={:?}",
                gworld.prototypes[0].fit_stats
            );
        }
        let settled = gworld.clone();

        let n_steps = 8;
        let controls: Vec<Vec<f64>> = (0..n_steps)
            .map(|k| make_cmd(warmup_steps + k))
            .collect();

        let mut target_poses = Vec::with_capacity(n_steps + 1);
        let mut w_ref = settled.clone();
        target_poses.push(w_ref.poses.clone());
        for u in &controls {
            w_ref.set_all_targets(u);
            w_ref.step(dt).unwrap();
            let shifted = w_ref
                .poses
                .iter()
                .map(|p| Se3::new(p.pos + Vec3::new(0.001, -0.001, 0.0005), p.rot))
                .collect();
            target_poses.push(shifted);
        }
        let loss_fn = PoseTrackingLoss {
            target_poses,
            target_vels: None,
            tracked_nodes: Vec::new(),
            weight_pos: 1000.0,
            weight_rot: 2.0,
            weight_vel: 0.0,
            weight_ctrl: 1e-3,
        };

        let adj = compute_generic_rom_adjoint(&mut gworld, &controls, dt, &loss_fn, &params)
            .unwrap_or_else(|e| panic!("generic adjoint failed for {name}: {e}"));
        assert!(adj.loss.is_finite());

        let eval_loss = |w0: &GenericRomWorld| -> f64 {
            let mut w = w0.clone();
            let mut l = 0.0;
            for (k, u) in controls.iter().enumerate() {
                l += loss_fn.step_loss_and_grad(k, &w.poses, &w.vels, Some(u)).0;
                w.set_all_targets(u);
                w.step(dt).unwrap();
            }
            l + loss_fn.step_loss_and_grad(controls.len(), &w.poses, &w.vels, None).0
        };

        for (pi, sp) in params.iter().enumerate() {
            let cur = get_generic_rom_diff_param(&settled, sp);
            let eps = match sp.kind {
                DiffParamKind::ClutchDragNm => 1e-6,
                _ => 1e-5 * cur.abs().max(1.0),
            };
            let mut wp = settled.clone();
            let mut wm = settled.clone();
            set_generic_rom_diff_param(&mut wp, sp, cur + eps, false);
            set_generic_rom_diff_param(&mut wm, sp, (cur - eps).max(0.0), false);
            let denom = ((cur + eps) - (cur - eps).max(0.0)).max(1e-12);
            let lp = eval_loss(&wp);
            let lm = eval_loss(&wm);
            let fd = (lp - lm) / denom;
            let an = adj.grad_params[pi];
            let rel = (an - fd).abs() / fd.abs().max(an.abs()).max(1e-6);
            println!(
                "  [{name}] {:>10}: an={an:+.6e}, fd={fd:+.6e}, rel={rel:.3e}",
                sp.name
            );
            if rel >= 1.5e-2 {
                all_errors.push(format!("{name}:{} (an={an:.6e}, fd={fd:.6e}, rel={rel:.3e})", sp.name));
            }
        }
    }
    assert!(all_errors.is_empty(), "generic ROM FD mismatches: {:?}", all_errors);

    // Quick GenericRomWorld online SysID check on SerpWorm rolling_resistance after floor settle
    let graph = build_archetype_by_name("serpworm_v9_needle").unwrap();
    let sdf = build_archetype_default_world("serpworm_v9_needle").unwrap();
    let mut w_true =
        GenericRomWorld::from_graph(graph, None, sdf, RomSerpWormConfig::default(), 24).unwrap();
    let dt = 0.001;
    let n_act = w_true.num_total_actuators();
    for k in 0..80 {
        let t = k as f64 * dt;
        let mut cmd = vec![0.0; n_act];
        for seg in 0..5 {
            let ph = 2.0 * std::f64::consts::PI * (2.5 * t - 0.25 * seg as f64);
            let v = 1.2 * (1.0 - ph.cos());
            cmd[2 * seg] = v;
            cmd[2 * seg + 1] = v;
        }
        if n_act >= 12 {
            cmd[10] = 0.20;
            cmd[11] = -0.15;
        }
        w_true.set_all_targets(&cmd);
        w_true.step(dt).unwrap();
    }
    let controls: Vec<Vec<f64>> = (0..15)
        .map(|k| {
            let t = (80 + k) as f64 * dt;
            let mut cmd = vec![0.0; n_act];
            for seg in 0..5 {
                let ph = 2.0 * std::f64::consts::PI * (2.5 * t - 0.25 * seg as f64);
                let v = 1.2 * (1.0 - ph.cos());
                cmd[2 * seg] = v;
                cmd[2 * seg + 1] = v;
            }
            if n_act >= 12 {
                cmd[10] = 0.22;
                cmd[11] = -0.18;
            }
            cmd
        })
        .collect();
    let mut sp_roll = DiffParamSpec::shared("rolling", DiffParamKind::RollingResistance);
    sp_roll.bounds = Some([0.005, 0.25]);
    set_generic_rom_diff_param(&mut w_true, &sp_roll, 0.095, true);
    let settled_start = {
        let mut w_tmp = w_true.clone();
        set_generic_rom_diff_param(&mut w_tmp, &sp_roll, 0.030, true);
        w_tmp
    };
    let mut obs = vec![w_true.poses.clone()];
    for u in &controls {
        w_true.set_all_targets(u);
        w_true.step(dt).unwrap();
        obs.push(w_true.poses.clone());
    }
    let loss = PoseTrackingLoss::new(obs, 5000.0, 20.0);
    let mut w_est = settled_start;
    let res = generic_rom_online_sysid(
        &mut w_est,
        &controls,
        dt,
        &loss,
        &[sp_roll],
        &RomSysIdConfig {
            max_iters: 20,
            lr: 0.1,
            ..RomSysIdConfig::default()
        },
    )
    .expect("generic sysid ok");
    assert!(
        res.final_loss < res.initial_loss * 1e-2,
        "GenericSysID loss failed to drop: {} -> {}",
        res.initial_loss,
        res.final_loss
    );
}

#[test]
fn test_newmark_damped_newton_arpc_cv_and_extended_adjoint_params() {
    use fg_ir::{DiffParamKind, DiffParamSpec};
    use fg_robots::{build_archetype_by_name, build_archetype_default_world};
    use fg_solver::{
        compute_trajectory_adjoint, get_diff_param_value, set_diff_param_value, PoseTrackingLoss,
        TrajectoryLoss,
    };

    // Part A: NewmarkBeta Damped Newton ARPC c_v scaling stability & fast convergence
    // Build a 2-body curved strip + grounded RatchetWheel rolling smoothly under gravity & torque
    let p0 = Vec3::new(0.0, 0.0, 0.025);
    let p1 = Vec3::new(0.10, 0.0, 0.025);
    let mut b0 = make_body(0, p0, true, 0.25, [4e-4, 4e-4, 4e-4]);
    let b1 = make_body(1, p1, false, 0.25, [4e-4, 4e-4, 4e-4]);
    b0.collision_radius = 0.0;
    let strip = make_curved_steel_strip(0, 0, 1, p0, p1, 4, 0.02, 0.02, 0.001);
    let wheel_site = ContactSiteSpec {
        id: 0,
        name: "wheel_nw".into(),
        attachment: ContactAttachment::RigidBody { body_id: 1 },
        local_pos: Vec3::new(0.0, 0.0, -0.012),
        local_frame: Quat::IDENTITY,
        radius: 0.016,
        patch_radius: 0.005,
        mode: ContactMode::RatchetWheel {
            wheel_mass: 0.012,
            rolling_resistance: 0.03,
            clutch_drag_nm: 0.002,
            backlash_rad: 0.02,
            pivot_mu: 0.5,
            mu_fwd: 0.7,
            mu_lat_ratio: 1.0,
            static_mu_ratio: 1.15,
            axle_axis_local: Vec3::EY,
        },
        material_profile_id: MAT_HARD_FLOOR,
        solref_imp: None,
    };
    let graph_nw = RigidFlexGraph {
        name: "newmark_arpc_cv".into(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        bodies: vec![b0, b1],
        beams: vec![strip],
        tendons: Vec::new(),
        joints: Vec::new(),
        contact_sites: vec![wheel_site],
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };
    let mut cfg_nw = SolverConfig::nonlinear_newmark();
    cfg_nw.integrator = IntegratorKind::NewmarkBeta {
        beta: 0.3025,
        gamma: 0.6,
    };
    cfg_nw.project_corot_hessian_spd = true;
    cfg_nw.newton_max_iters = 30;
    cfg_nw.newton_tol = 1e-8;
    let mut w_nw = FlexGraphWorld::new(graph_nw, WorldSdf::flat_ground(), cfg_nw).expect("newmark world");
    let dt_nw = 0.002;
    let mut saw_active_nw = false;
    for _ in 0..12 {
        let d = w_nw.step(dt_nw).expect("newmark step ok");
        assert!(!d.failed);
        if d.active_site_contacts > 0 {
            saw_active_nw = true;
        }
        assert!(d.residual_inf < 1e-7, "Newmark ARPC residual too large: {}", d.residual_inf);
    }
    assert!(saw_active_nw, "expected active RatchetWheel contact during Newmark test");

    // Part B: LinearlyImplicitEuler adjoint FD audit for ClutchDragNm, JointKp, RayleighAlpha
    let make_euler_world = || -> FlexGraphWorld {
        let g = build_archetype_by_name("serpworm_v9_needle").expect("build serpworm");
        let s = build_archetype_default_world("serpworm_v9_needle").expect("build world");
        let c = SolverConfig {
            integrator: IntegratorKind::LinearlyImplicitEuler,
            contact: ContactBackend::Arpc { implicit: true },
            ..SolverConfig::default()
        };
        FlexGraphWorld::new(g, s, c).expect("euler world")
    };
    let mut world = make_euler_world();
    let dt = 0.001;
    // Short warmup so wheels lock/roll & yaw angle changes cleanly
    let warmup_u: Vec<f64> = (0..14).map(|a| if a < 10 { 0.95 } else { 0.15 }).collect();
    for _ in 0..25 {
        world.set_all_targets(&warmup_u);
        world.step(dt).unwrap();
    }
    let state_0 = world.state.clone();

    let controls: Vec<Vec<f64>> = (0..5)
        .map(|_| (0..14).map(|a| if a < 10 { 1.05 } else { 0.02 }).collect())
        .collect();
    let mut targets = vec![state_0.poses.clone()];
    for u in &controls {
        world.set_all_targets(u);
        world.step(dt).unwrap();
        let shifted = world
            .state
            .poses
            .iter()
            .map(|p| Se3::new(p.pos + Vec3::new(0.001, 0.001, -0.0005), p.rot))
            .collect();
        targets.push(shifted);
    }
    world.state = state_0.clone();

    let loss = PoseTrackingLoss {
        target_poses: targets,
        target_vels: None,
        tracked_nodes: Vec::new(),
        weight_pos: 1000.0,
        weight_rot: 4.0,
        weight_vel: 0.0,
        weight_ctrl: 1e-4,
    };
    let params = vec![
        DiffParamSpec::shared("clutch", DiffParamKind::ClutchDragNm),
        DiffParamSpec::shared("joint_kp", DiffParamKind::JointKp),
        DiffParamSpec::shared("alpha", DiffParamKind::RayleighAlpha),
    ];
    let adj = compute_trajectory_adjoint(&mut world, &controls, dt, &params, &loss)
        .expect("adjoint ok");
    world.state = state_0.clone();

    for (pi, sp) in params.iter().enumerate() {
        let cur = get_diff_param_value(&world, sp);
        // RayleighAlpha enters LHS as `(1 + dt * alpha) * M`; scale FD step inversely with `dt`
        // so `dt * eps = 1e-5` stays well above FP64 quantization on stiff steel elements.
        let eps = if sp.kind == DiffParamKind::RayleighAlpha {
            1e-2
        } else {
            1e-5 * cur.abs().max(1.0)
        };
        let vp = cur + eps;
        let vm = (cur - eps).max(0.0);
        let fd = {
            let mut eval_at = |val: f64| -> f64 {
                world.state = state_0.clone();
                set_diff_param_value(&mut world, sp, val, false);
                let mut l = 0.0;
                for (k, u) in controls.iter().enumerate() {
                    l += loss
                        .step_loss_and_grad(k, &world.state.poses, &world.state.vels, Some(u))
                        .0;
                    world.set_all_targets(u);
                    world.step(dt).unwrap();
                }
                l + loss
                    .step_loss_and_grad(
                        controls.len(),
                        &world.state.poses,
                        &world.state.vels,
                        None,
                    )
                    .0
            };
            (eval_at(vp) - eval_at(vm)) / (vp - vm).max(1e-12)
        };
        world.state = state_0.clone();
        set_diff_param_value(&mut world, sp, cur, false);
        let an = adj.grad_params[pi];
        let rel = (an - fd).abs() / fd.abs().max(an.abs()).max(1e-6);
        assert!(
            rel < 5e-3,
            "Extended adjoint param {} mismatch: an={an:.6e}, fd={fd:.6e}, rel={rel:.3e}",
            sp.name
        );
    }
}

#[test]
fn test_unequal_mass_body_collision_exact_momentum_conservation() {
    use fg_solver::rom::{GenericRomWorld, RomSerpWormConfig};

    let mut b0 = make_body(0, Vec3::new(0.0, 0.0, 0.2), false, 0.15, [1e-4, 1e-4, 1e-4]);
    let mut b1 = make_body(1, Vec3::new(0.075, 0.015, 0.2), false, 1.35, [1.5e-3, 1.5e-3, 1.5e-3]);
    b0.collision_radius = 0.04;
    b1.collision_radius = 0.05;
    b0.rayleigh_alpha = 0.0;
    b1.rayleigh_alpha = 0.0;

    let graph = RigidFlexGraph {
        name: "unequal_collision".into(),
        gravity: Vec3::ZERO,
        bodies: vec![b0, b1],
        beams: Vec::new(),
        tendons: Vec::new(),
        joints: Vec::new(),
        contact_sites: Vec::new(),
        symmetry: Default::default(),
        solver_hints: fg_ir::SolverHints {
            rayleigh_alpha: 0.0,
            rayleigh_beta: 0.0,
            ..Default::default()
        },
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };
    let sdf = WorldSdf::new(MaterialLibrary::standard());
    let cfg = SolverConfig {
        integrator: IntegratorKind::LinearlyImplicitEuler,
        enable_body_collision: true,
        body_collision_k: 5000.0,
        body_collision_c: 25.0,
        body_collision_mu: 0.45,
        world_fixed_inertia: false,
        ..SolverConfig::default()
    };

    let mut world = FlexGraphWorld::new(graph.clone(), sdf, cfg).unwrap();
    let v0_init = Vec6::from_parts(Vec3::new(0.7, 0.25, 0.1), Vec3::new(1.0, -2.0, 1.5));
    let v1_init = Vec6::from_parts(Vec3::new(-0.15, -0.05, 0.02), Vec3::new(-0.5, 0.8, -0.4));
    world.state.vels[0] = v0_init;
    world.state.vels[1] = v1_init;

    let em0 = world.energy_and_momentum();
    world.step_n(30, 0.001).unwrap();
    let em1 = world.energy_and_momentum();
    let dp = (em1.linear_momentum - em0.linear_momentum).norm();
    let dl = (em1.angular_momentum - em0.angular_momentum).norm();
    assert!(dp < 1e-13, "Linear momentum drift dp={dp:.3e}");
    assert!(dl < 1e-13, "Angular momentum drift dl={dl:.3e}");

    let rom_cfg = RomSerpWormConfig {
        implicit_contact: true,
        enable_body_collision: true,
        body_collision_k: 5000.0,
        body_collision_c: 25.0,
        body_collision_mu: 0.45,
        world_fixed_inertia: false,
        ..RomSerpWormConfig::default()
    };
    let mut rom = GenericRomWorld::from_graph(
        graph.clone(),
        None,
        WorldSdf::new(MaterialLibrary::standard()),
        rom_cfg,
        8,
    )
    .unwrap();
    let poses_init = rom.rest_poses.clone();
    rom.set_state(&poses_init, &[v0_init, v1_init]).unwrap();
    let rom_mom = |rw: &GenericRomWorld| -> (Vec3, Vec3) {
        let mut p_tot = Vec3::ZERO;
        let mut l_tot = Vec3::ZERO;
        for b in 0..2 {
            let mv = rw.body_masses[b] * rw.vels[b].lin();
            let iw = rw.body_inertias[b].mul_vec(rw.vels[b].ang());
            p_tot += mv;
            l_tot += rw.poses[b].pos.cross(mv) + iw;
        }
        (p_tot, l_tot)
    };
    let (rp0, rl0) = rom_mom(&rom);
    rom.step_n(30, 0.001).unwrap();
    let (rp1, rl1) = rom_mom(&rom);
    let rdp = (rp1 - rp0).norm();
    let rdl = (rl1 - rl0).norm();
    assert!(rdp < 1e-13, "GenericRomWorld linear momentum drift rdp={rdp:.3e}");
    assert!(rdl < 1e-13, "GenericRomWorld angular momentum drift rdl={rdl:.3e}");
}

#[test]
fn test_domain_rand_v2_9_params_affect_beam_tendon_and_joint() {
    // 1. Cantilever beam stiffness scaling
    let p_root = Vec3::new(0.0, 0.0, 0.25);
    let p_tip = Vec3::new(0.15, 0.0, 0.25);
    let mut tip = make_body(1, p_tip, false, 0.05, [1e-4, 1e-4, 1e-4]);
    tip.rayleigh_alpha = 0.05;
    let mut beam = make_curved_steel_strip(0, 0, 1, p_root, p_tip, 3, 0.0, 0.02, 0.001);
    beam.section = BeamSection::Circular { radius: 0.006 };
    beam.material.youngs_modulus = 1.0e8;
    let g_beam = RigidFlexGraph {
        name: "dr_beam".into(),
        gravity: Vec3::new(0.0, 0.0, -9.81),
        bodies: vec![make_body(0, p_root, true, 1.0, [1e-3; 3]), tip],
        beams: vec![beam],
        tendons: Vec::new(),
        joints: Vec::new(),
        contact_sites: Vec::new(),
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };
    let mut w_soft = FlexGraphWorld::new(
        g_beam.clone(),
        WorldSdf::new(MaterialLibrary::standard()),
        SolverConfig::default(),
    )
    .unwrap();
    let mut w_stiff = FlexGraphWorld::new(
        g_beam,
        WorldSdf::new(MaterialLibrary::standard()),
        SolverConfig::default(),
    )
    .unwrap();
    w_soft.apply_domain_rand_v2(None, None, None, None, Some(0.2), None, None, None, None);
    w_stiff.apply_domain_rand_v2(None, None, None, None, Some(5.0), None, None, None, None);
    w_soft.step_n(40, 0.001).unwrap();
    w_stiff.step_n(40, 0.001).unwrap();
    assert!(
        w_stiff.state.poses[1].pos.z() > w_soft.state.poses[1].pos.z() + 1e-4,
        "beam_stiffness_scale should reduce droop: stiff_z={}, soft_z={}",
        w_stiff.state.poses[1].pos.z(),
        w_soft.state.poses[1].pos.z()
    );

    // 2. Tendon stiffness & slack delta scaling
    let g_ten = RigidFlexGraph {
        name: "dr_tendon".into(),
        gravity: Vec3::ZERO,
        bodies: vec![
            make_body(0, Vec3::ZERO, true, 1.0, [1e-3; 3]),
            make_body(1, Vec3::new(0.10, 0.0, 0.2), false, 0.1, [1e-4; 3]),
        ],
        beams: Vec::new(),
        tendons: vec![TendonEdgeSpec {
            id: 0,
            name: "cable".into(),
            waypoints: vec![
                TendonWaypoint {
                    body_id: 0,
                    local_pos: Vec3::new(0.0, 0.0, 0.2),
                    wrap_angle_rad: 0.0,
                },
                TendonWaypoint {
                    body_id: 1,
                    local_pos: Vec3::ZERO,
                    wrap_angle_rad: 0.0,
                },
            ],
            actuator_id: 0,
            drive_mode: TendonDriveMode::Linear,
            rest_length: 0.10,
            slack: 0.0,
            stiffness: 800.0,
            damping: 0.5,
            capstan_mu_theta: 0.0,
            stick_slip_enabled: false,
            servo_torque_limit: 50.0,
            servo_speed_limit: 1.0,
            servo_deadband: 0.0,
            angle_limits: [0.0, 0.05],
            solref_imp: None,
        }],
        joints: Vec::new(),
        contact_sites: Vec::new(),
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };
    let mut wt_tight = FlexGraphWorld::new(
        g_ten.clone(),
        WorldSdf::new(MaterialLibrary::standard()),
        SolverConfig::default(),
    )
    .unwrap();
    let mut wt_loose = FlexGraphWorld::new(
        g_ten,
        WorldSdf::new(MaterialLibrary::standard()),
        SolverConfig::default(),
    )
    .unwrap();
    wt_tight.apply_domain_rand_v2(
        None,
        None,
        None,
        None,
        None,
        Some(3.0),
        Some(-0.01),
        None,
        None,
    );
    wt_loose.apply_domain_rand_v2(
        None,
        None,
        None,
        None,
        None,
        Some(0.25),
        Some(0.02),
        None,
        None,
    );
    wt_tight.step_n(5, 0.001).unwrap();
    wt_loose.step_n(5, 0.001).unwrap();
    assert!(
        wt_tight.state.actuation.tendons[0].tension
            > wt_loose.state.actuation.tendons[0].tension + 5.0
    );

    // 3. Joint kp & kd scaling
    let g_jnt = RigidFlexGraph {
        name: "dr_joint".into(),
        gravity: Vec3::ZERO,
        bodies: vec![
            make_body(0, Vec3::new(0.0, 0.0, 0.2), true, 1.0, [1e-3; 3]),
            make_body(1, Vec3::new(0.10, 0.0, 0.2), false, 0.2, [5e-4; 3]),
        ],
        beams: Vec::new(),
        tendons: Vec::new(),
        joints: vec![JointEdgeSpec {
            id: 0,
            name: "hinge".into(),
            body_a: 0,
            body_b: 1,
            joint_type: JointType::Revolute {
                axis_local_a: Vec3::EZ,
                anchor_a: Vec3::new(0.05, 0.0, 0.0),
                anchor_b: Vec3::new(-0.05, 0.0, 0.0),
                pos_stiffness: 8000.0,
                pos_damping: 20.0,
                align_stiffness: 100.0,
                align_damping: 1.0,
            },
            actuator_id: Some(0),
            kp: 10.0,
            kd: 0.4,
            torque_limit: 20.0,
            speed_limit: 20.0,
            static_friction: 0.0,
            deadband: 0.0,
            limits: None,
            implicit_coupling: false,
            solref_imp: None,
        }],
        contact_sites: Vec::new(),
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };
    let mut wj_hi = FlexGraphWorld::new(
        g_jnt.clone(),
        WorldSdf::new(MaterialLibrary::standard()),
        SolverConfig::default(),
    )
    .unwrap();
    let mut wj_lo = FlexGraphWorld::new(
        g_jnt,
        WorldSdf::new(MaterialLibrary::standard()),
        SolverConfig::default(),
    )
    .unwrap();
    wj_hi.apply_domain_rand_v2(None, None, None, None, None, None, None, Some(5.0), Some(0.1));
    wj_lo.apply_domain_rand_v2(None, None, None, None, None, None, None, Some(0.2), Some(8.0));
    wj_hi.set_all_targets(&[0.5]);
    wj_lo.set_all_targets(&[0.5]);
    wj_hi.step_n(10, 0.001).unwrap();
    wj_lo.step_n(10, 0.001).unwrap();
    assert!(
        wj_hi.state.vels[1].ang().z() > wj_lo.state.vels[1].ang().z() + 0.1,
        "joint_kp_scale/kd_scale must modulate angular drive: hi={}, lo={}",
        wj_hi.state.vels[1].ang().z(),
        wj_lo.state.vels[1].ang().z()
    );
}

#[test]
fn test_der_beam_rom_prototype_fit_positive_stiffness() {
    use fg_ir::schema::NlBasisKind;
    use fg_solver::rom::BeamRomPrototype;

    let n_el = 4usize;
    let p_a = Vec3::new(0.0, 0.0, 0.25);
    let p_b = Vec3::new(0.12, 0.09, 0.25);
    let tang = (p_b - p_a).normalized();
    let side = Vec3::EZ.cross(tang).normalized();
    let norm = tang.cross(side);
    let q_beam = Quat::from_mat3(Mat3::from_cols(tang, side, norm));
    let poses: Vec<Se3> = (0..=n_el)
        .map(|i| Se3::new(p_a + (p_b - p_a) * (i as f64 / n_el as f64), q_beam))
        .collect();
    let graph = RigidFlexGraph {
        name: "der_rom_fit".into(),
        gravity: Vec3::ZERO,
        bodies: vec![
            make_body(0, p_a, true, 0.2, [1e-4; 3]),
            make_body(1, p_b, false, 0.2, [1e-4; 3]),
        ],
        beams: vec![BeamEdgeSpec {
            id: 0,
            name: "der_rod".into(),
            body_a: 0,
            clamp_a: Se3::new(Vec3::ZERO, q_beam),
            body_b: Some(1),
            clamp_b: Some(Se3::new(Vec3::ZERO, q_beam)),
            n_elements: n_el,
            formulation: BeamFormulation::DiscreteElasticRod,
            section: BeamSection::Circular { radius: 0.004 },
            material: BeamMaterial {
                youngs_modulus: 1.5e7,
                poisson_ratio: 0.42,
                density: 1180.0,
                rayleigh_alpha: 0.1,
                rayleigh_beta: 0.002,
            },
            thin_shell_compat: false,
            prestress_frac: 0.0,
            centerline_rest_poses: poses,
            element_lengths: Vec::new(),
            element_transforms: None,
            interior_node_contact_radius: None,
            enable_self_contact: false,
        }],
        tendons: Vec::new(),
        joints: Vec::new(),
        contact_sites: Vec::new(),
        symmetry: Default::default(),
        solver_hints: Default::default(),
        diff_params: Vec::new(),
        mesh_colliders: Vec::new(),
    };

    let proto = BeamRomPrototype::fit_from_beam(
        &graph,
        0,
        NlBasisKind::AxisymmetricCubic,
        false,
        0.004,
        16,
    )
    .unwrap();
    assert!(
        proto.fit_stats.k0_min_eig > 0.0,
        "DER prototype k0_u must be strictly SPD, got min_eig={}",
        proto.fit_stats.k0_min_eig
    );
    for i in 0..6 {
        assert!(
            proto.k0_u.0[i][i] > 0.0 && proto.k0_std.0[i][i] > 0.0,
            "DER prototype diagonal {i} must be positive: k0_u={}, k0_std={}",
            proto.k0_u.0[i][i],
            proto.k0_std.0[i][i]
        );
    }
}

#[test]
fn test_new_archetypes_quadruped_and_gripper_in_world() {
    use fg_robots::{build_archetype_by_name, build_archetype_default_world};

    for (name, body_col) in [
        ("quadruped_flex_spine", false),
        ("tendon_soft_gripper_dynamic", true),
    ] {
        let g = build_archetype_by_name(name).unwrap();
        let w_sdf = build_archetype_default_world(name).unwrap();
        let cfg = SolverConfig {
            enable_body_collision: body_col,
            ..SolverConfig::default()
        };
        let mut world = FlexGraphWorld::new(g, w_sdf, cfg).unwrap();
        let diag = world.step_n(10, 0.001).unwrap();
        assert!(!diag.failed, "step failed on {name}");
        assert!(world.state.poses.iter().all(|p| p.pos.norm_sq().is_finite()));
        assert!(world.state.vels.iter().all(|v| v.dot(*v).is_finite()));
    }
}
