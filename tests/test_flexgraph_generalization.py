"""Wave 2A tests covering P0/P1 solver & contact fixes, SDF CSG primitives, ROM condensation,
URDF/MJCF parsers, 5 new robot archetypes, 3D group equivariance, TaskSpec/DR, and FlexWM PPO.
"""
from __future__ import annotations

import math
from pathlib import Path
import tempfile

import pytest
import torch

from flexgraph import (
    BUILTIN_ARCHETYPES,
    CORE_ARCHETYPES,
    ActuatorMeta,
    BeamEdgeSpec,
    ComposableSDFWorld,
    CondensedBundleRom,
    ContactSiteSpec,
    ContactState,
    CylinderSDF,
    DifferenceSDF,
    DomainRandSpec,
    FiniteGroupEquivariantWrapper,
    FlexGraphEnv,
    FlexGraphPPOTrainer,
    FlexGraphTrainConfig,
    FlexWMConfig,
    GraphSchurSolver,
    GripperGraspTask,
    HeightFieldSDF,
    IntersectionSDF,
    JointEdgeSpec,
    MAT_GRAVEL,
    MultiStageMissionTask,
    PathTrackingTask,
    RigidBodySpec,
    RigidFlexGraph,
    RomGroupSpec,
    SmoothUnionSDF,
    SphereSDF,
    TendonEdgeSpec,
    TipReachTask,
    TokenizedFlexWMActorCritic,
    TokenizedPolicyConfig,
    UnionSDF,
    UniversalSafetyGuard,
    SafetyConfig,
    CapsuleSDF,
    build_archetype,
    build_policy,
    build_quadruped_flex_spine_graph,
    build_rigid_flex_grid_graph,
    build_serpworm_graph,
    build_soft_octopus_arm_graph,
    build_tendon_soft_gripper_graph,
    build_tensegrity_6bar_graph,
    default_material_library,
    eval_anisotropic_patch_contact,
    load_graph_from_mjcf,
    load_graph_from_urdf,
    make_c3_radial_symmetry,
    make_d4_radial_symmetry,
    make_z2xz2_bidirectional_symmetry,
)
from flexgraph.policy import TokenizedHIMDreamWaQ, apply_signed_perm


def test_p0_implicit_contact_eliminates_double_damping():
    """Implicit Schur contact matches fine-dt explicit ground truth instead of 2x over-damping."""
    g = RigidFlexGraph(
        name='drop_block',
        bodies=[
            RigidBodySpec(
                name='blk',
                mass_kg=0.25,
                inertia_diag=(1e-4, 1e-4, 1e-4),
                rest_pose_7d=(0.0, 0.0, 0.0175, 0.0, 0.0, 0.0, 1.0),
            )
        ],
        beams=[],
        contact_sites=[
            ContactSiteSpec(
                name='pad',
                owner_body=0,
                local_pos=(0.0, 0.0, 0.0),
                contact_mode='isotropic_pad',
                radius_m=0.018,
                mu_fwd=0.6,
                mu_rev=0.6,
                mu_lat=0.6,
            )
        ],
        actuators=[],
    )
    w = ComposableSDFWorld([HeightFieldSDF(mat_id=0)])
    # Drop with initial downward & forward velocity
    s_imp = GraphSchurSolver(g, w, batch=1, dt=0.001, implicit_contact=True)
    s_imp.v[:, 0, 0] = 0.20
    s_imp.v[:, 0, 2] = -0.15
    s_imp.step(torch.zeros((1, 0), dtype=torch.float64), steps=40)

    s_ref = GraphSchurSolver(g, w, batch=1, dt=0.0001, implicit_contact=False)
    s_ref.v[:, 0, 0] = 0.20
    s_ref.v[:, 0, 2] = -0.15
    s_ref.step(torch.zeros((1, 0), dtype=torch.float64), steps=400)

    assert torch.isfinite(s_imp.x).all() and torch.isfinite(s_imp.v).all()
    z_err = abs(float(s_imp.x[0, 0, 2].item()) - float(s_ref.x[0, 0, 2].item()))
    vx_err = abs(float(s_imp.v[0, 0, 0].item()) - float(s_ref.v[0, 0, 0].item()))
    assert z_err < 1.5e-3
    assert vx_err < 0.03


def test_p0_axle_parallel_normal_and_clutch_drag():
    """Axle || normal stays orthonormal/finite and Option-1 clutch_drag_nm resists reverse spin."""
    B, M = 1, 1
    pos_b = torch.tensor([[[0.0, 0.0, 0.017]]], dtype=torch.float64)
    vel_site = torch.tensor([[[-0.05, 0.0, 0.0]]], dtype=torch.float64)  # reverse motion
    omega_owner = torch.zeros((B, M, 3), dtype=torch.float64)
    arm_w = torch.zeros((B, M, 3), dtype=torch.float64)
    rim_w = torch.tensor([[[0.0, 0.0, -0.018]]], dtype=torch.float64)
    # Deliberately set axle parallel to world Z surface normal!
    axle_w = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=torch.float64)
    fwd_w = torch.tensor([[[1.0, 0.0, 0.0]]], dtype=torch.float64)
    sdf_q = ComposableSDFWorld([HeightFieldSDF(mat_id=0)]).query(pos_b)
    mat0 = default_material_library()[0]

    pen = (0.018 - sdf_q.phi).clamp_min(0.0)
    mode = torch.tensor([0], dtype=torch.long)
    rad = torch.tensor([0.018], dtype=torch.float64)
    prad = torch.tensor([0.0], dtype=torch.float64)
    mu = torch.tensor([[0.8]], dtype=torch.float64)
    roll = torch.tensor([[0.05]], dtype=torch.float64)
    wmass = torch.tensor([0.018], dtype=torch.float64)
    zero = torch.tensor([[0.0]], dtype=torch.float64)
    ones = torch.tensor([[1.0]], dtype=torch.float64)
    piv = torch.tensor([0.65], dtype=torch.float64)
    hc_k = torch.full((B, M), mat0.hc_k, dtype=torch.float64)
    hc_a = torch.full((B, M), mat0.hc_alpha, dtype=torch.float64)
    s_exp = torch.full((B, M), mat0.soil_exp, dtype=torch.float64)
    u_rat = torch.full((B, M), mat0.unload_ratio, dtype=torch.float64)
    r_rel = torch.full((B, M), mat0.rut_relax_m, dtype=torch.float64)
    r_lat = torch.full((B, M), mat0.rut_lat_k, dtype=torch.float64)

    st_par = ContactState.zeros(B, M, torch.device('cpu'), torch.float64)
    f_par, t_par, _, _, _ = eval_anisotropic_patch_contact(
        pen=pen, normal_w=sdf_q.normal, vel_site=vel_site, omega_owner=omega_owner,
        arm_w=arm_w, rim_w=rim_w, axle_w=axle_w, fwd_hint_w=fwd_w,
        mode_id=mode, radius_m=rad, patch_radius_m=prad,
        mu_fwd=mu, mu_rev=mu, mu_lat=mu, rolling=roll,
        wheel_mass_kg=wmass, backlash_rad=zero, static_mu_ratio=ones, pivot_mu=piv,
        hc_k=hc_k, hc_alpha=hc_a, soil_exp=s_exp, unload_ratio=u_rat,
        rut_relax_m=r_rel, rut_lat_k=r_lat,
        state=st_par, dt=0.001, clutch_drag_nm=torch.tensor([[0.02]], dtype=torch.float64),
    )
    assert torch.isfinite(f_par).all() and torch.isfinite(t_par).all()

    # Now test Option-1 clutch drag deadzone on valid Y axle wheel moving backward
    axle_y = torch.tensor([[[0.0, 1.0, 0.0]]], dtype=torch.float64)
    st_free = ContactState.zeros(B, M, torch.device('cpu'), torch.float64)
    st_clutch = ContactState.zeros(B, M, torch.device('cpu'), torch.float64)
    f_free, _, _, _, st_free = eval_anisotropic_patch_contact(
        pen=pen, normal_w=sdf_q.normal, vel_site=vel_site, omega_owner=omega_owner,
        arm_w=arm_w, rim_w=rim_w, axle_w=axle_y, fwd_hint_w=fwd_w,
        mode_id=mode, radius_m=rad, patch_radius_m=prad,
        mu_fwd=mu, mu_rev=mu, mu_lat=mu, rolling=roll,
        wheel_mass_kg=wmass, backlash_rad=zero, static_mu_ratio=ones, pivot_mu=piv,
        hc_k=hc_k, hc_alpha=hc_a, soil_exp=s_exp, unload_ratio=u_rat,
        rut_relax_m=r_rel, rut_lat_k=r_lat,
        state=st_free, dt=0.001, clutch_drag_nm=torch.tensor([[0.0]], dtype=torch.float64),
    )
    f_clutch, _, _, _, st_clutch = eval_anisotropic_patch_contact(
        pen=pen, normal_w=sdf_q.normal, vel_site=vel_site, omega_owner=omega_owner,
        arm_w=arm_w, rim_w=rim_w, axle_w=axle_y, fwd_hint_w=fwd_w,
        mode_id=mode, radius_m=rad, patch_radius_m=prad,
        mu_fwd=mu, mu_rev=mu, mu_lat=mu, rolling=roll,
        wheel_mass_kg=wmass, backlash_rad=zero, static_mu_ratio=ones, pivot_mu=piv,
        hc_k=hc_k, hc_alpha=hc_a, soil_exp=s_exp, unload_ratio=u_rat,
        rut_relax_m=r_rel, rut_lat_k=r_lat,
        state=st_clutch, dt=0.001, clutch_drag_nm=torch.tensor([[0.20]], dtype=torch.float64),
    )
    # Reverse clutch spin slows down or locks relative to freewheel when clutch drag > 0
    assert torch.isfinite(f_free).all() and torch.isfinite(f_clutch).all()
    assert abs(float(st_clutch.spin[0, 0].item())) <= abs(float(st_free.spin[0, 0].item())) + 1e-9


def test_p0_single_element_beam_and_per_env_failed_mask():
    """n_elem=1 clamped-clamped beam solves cleanly and failed_mask/reset_envs isolate faulty envs."""
    beam_1 = BeamEdgeSpec(
        name='single_elem',
        body_a=0,
        body_b=1,
        clamp_a_7d=(0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0),
        clamp_b_7d=(0.05, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0),
        n_elem=1,
        node_poses_7d=[
            (0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0),
            (0.05, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0),
        ],
        element_lengths_m=[0.05],
        section_type='circle',
        radius_m=0.0015,
        youngs_modulus_pa=1e8,
        density_kg_m3=1200.0,
    )
    g = RigidFlexGraph(
        name='two_body_1elem',
        bodies=[
            RigidBodySpec('base', 0.1, (1e-4, 1e-4, 1e-4), (0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0), fixed=True),
            RigidBodySpec('tip', 0.05, (5e-5, 5e-5, 5e-5), (0.05, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0), fixed=False),
        ],
        beams=[beam_1],
    )
    s = GraphSchurSolver(g, ComposableSDFWorld([HeightFieldSDF()]), batch=2, dt=0.001)
    assert s.D == 2  # zero interior nodes, 1 element directly between bodies
    s.step(torch.zeros((2, 0), dtype=torch.float64), steps=5)
    assert torch.isfinite(s.x).all()
    assert not bool(s.failed_mask.any().item())

    # Corrupt only env 0
    s.v[0, 1, 0] = float('nan')
    s.step(torch.zeros((2, 0), dtype=torch.float64), steps=1)
    assert bool(s.failed_mask[0].item()) and not bool(s.failed_mask[1].item())
    x1_before = s.x[1].clone()
    s.reset_envs(torch.tensor([True, False]))
    assert not bool(s.failed_mask[0].item()) and not bool(s.failed_mask[1].item())
    assert torch.allclose(s.x[1], x1_before)
    assert torch.isfinite(s.x[0]).all()


def test_p1_body_inertia_rotation_timoshenko_and_general_joints():
    """R I R^T tensor rotation, Timoshenko shear, and prismatic/spherical/weld/cable_spring joints work."""
    # Asymmetric rigid rod rotated 45 deg around Z
    sq2 = math.sqrt(0.5)
    g_rot = RigidFlexGraph(
        name='rot_inertia',
        bodies=[
            RigidBodySpec(
                'asym',
                mass_kg=0.2,
                inertia_diag=(1e-5, 1e-3, 1e-3),
                rest_pose_7d=(0.0, 0.0, 0.2, 0.0, 0.0, math.sin(math.pi / 8.0), math.cos(math.pi / 8.0)),
                com_local=(0.01, 0.0, 0.0),
            )
        ],
        beams=[],
    )
    s_rot = GraphSchurSolver(g_rot, ComposableSDFWorld([HeightFieldSDF(z_offset_m=-1.0)]), batch=1, dt=0.001, world_fixed_inertia=False)
    s_rot.v[:, 0, 5] = 2.0  # spin around z -> gyro + rotated inertia coupling
    s_rot.step(torch.zeros((1, 0), dtype=torch.float64), steps=10)
    assert torch.isfinite(s_rot.x).all() and not s_rot.world_fixed_inertia

    # Generalized joints + Timoshenko cantilever
    g_gen = RigidFlexGraph(
        name='general_joints',
        bodies=[
            RigidBodySpec('base', 0.5, (1e-3, 1e-3, 1e-3), (0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0), fixed=True),
            RigidBodySpec('slider', 0.1, (1e-4, 1e-4, 1e-4), (0.05, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0)),
            RigidBodySpec('ball', 0.1, (1e-4, 1e-4, 1e-4), (0.10, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0)),
            RigidBodySpec('cable_end', 0.08, (1e-4, 1e-4, 1e-4), (0.15, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0)),
        ],
        beams=[
            BeamEdgeSpec(
                name='timo',
                body_a=0,
                body_b=-1,
                clamp_a_7d=(0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0),
                clamp_b_7d=(0.0, 0.0, 0.12, 0.0, 0.0, 0.0, 1.0),
                n_elem=3,
                node_poses_7d=[(0.0, 0.0, 0.2 - 0.025 * i, 0.0, sq2, 0.0, sq2) for i in range(4)],
                element_lengths_m=[0.025] * 3,
                section_type='circle',
                radius_m=0.004,
                youngs_modulus_pa=1e7,
                density_kg_m3=1100.0,
                formulation='corotational_timoshenko',
                shear_ky=0.5,
                shear_kz=0.5,
            )
        ],
        joints=[
            JointEdgeSpec('j_prism', 0, 1, joint_type='prismatic', anchor_a=(0.05, 0.0, 0.0), axis_local=(0.0, 0.0, 1.0), actuator_idx=0, limits=(-0.03, 0.03)),
            JointEdgeSpec('j_sph', 1, 2, joint_type='spherical', anchor_a=(0.05, 0.0, 0.0), kp=2.0, kd=0.05),
            JointEdgeSpec('j_weld', 2, 3, joint_type='weld', anchor_a=(0.05, 0.0, 0.0)),
            JointEdgeSpec('j_cable', 0, 3, joint_type='cable_spring', anchor_a=(0.0, 0.0, 0.05), stop_gap_m=0.14, k_stop=500.0, compression_allowed=False),
        ],
        actuators=[ActuatorMeta('slide', 'joint', 0.5, 0.0, -0.02, 0.02)],
    )
    s_gen = GraphSchurSolver(g_gen, ComposableSDFWorld([HeightFieldSDF(z_offset_m=0.0)]), batch=1, dt=0.001)
    s_gen.step(torch.tensor([[0.015]], dtype=torch.float64), steps=15)
    assert torch.isfinite(s_gen.x).all() and abs(float(s_gen.x[0, 1, 2].item()) - 0.2) > 1e-5


def test_sdf_gravel_and_csg_primitives():
    """MAT_GRAVEL + Sphere/Capsule/Cylinder + Union/SmoothUnion/Difference/Intersection work cleanly."""
    mats = default_material_library()
    assert MAT_GRAVEL == 4 and len(mats) >= 5 and mats[MAT_GRAVEL].name == 'gravel'

    sph = SphereSDF(center=(0.0, 0.0, 0.0), radius_m=0.5, mat_id=MAT_GRAVEL)
    cap = CapsuleSDF(point_a=(-0.5, 0.0, 0.0), point_b=(0.5, 0.0, 0.0), radius_m=0.25)
    cyl = CylinderSDF(center=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), radius_m=0.3, half_height_m=0.5)

    pts = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 0.2], [0.0, 0.4, 0.0]]], dtype=torch.float64)
    q_s = sph.query(pts)
    assert abs(float(q_s.phi[0, 0].item()) - 0.5) < 1e-12
    assert float(q_s.phi[0, 1].item()) < 0.0
    assert abs(float(torch.linalg.vector_norm(q_s.normal[0, 0]).item()) - 1.0) < 1e-12
    assert int(q_s.mat_id[0, 0].item()) == MAT_GRAVEL

    assert torch.isfinite(cap.query(pts).phi).all()
    assert torch.isfinite(cyl.query(pts).phi).all()

    u_prim = UnionSDF([sph, cap])
    su_prim = SmoothUnionSDF(sph, cap, smoothness_k=0.1)
    d_prim = DifferenceSDF(sph, cyl)
    i_prim = IntersectionSDF(sph, cyl)

    qu = u_prim.query(pts)
    qsu = su_prim.query(pts)
    qd = d_prim.query(pts)
    qi = i_prim.query(pts)
    assert torch.all(qsu.phi <= qu.phi + 1e-9)
    assert torch.isfinite(qd.phi).all() and torch.isfinite(qi.phi).all()


def test_condensed_bundle_rom_reduction_and_parity():
    """RomGroupSpec eliminates interior DOFs (D == P) and tracks full FE bending closely."""
    g_full = build_serpworm_graph(n_segments=2, elements_per_strip=6)
    g_rom = build_serpworm_graph(n_segments=2, elements_per_strip=6)
    # Condense pair-0 parallel strips (beam indices 0, 1 connecting bodies 0 and 1)
    g_rom.rom_groups = [
        RomGroupSpec(name='pair0', body_a=0, body_b=1, beam_indices=(0, 1), order='poly3_nl')
    ]
    w = ComposableSDFWorld([HeightFieldSDF(mat_id=0)])
    s_full = GraphSchurSolver(g_full, w, batch=1, dt=0.001, implicit_contact=True)
    s_rom = GraphSchurSolver(g_rom, w, batch=1, dt=0.001, implicit_contact=True)

    assert len(s_rom.rom_bundles) == 1
    assert isinstance(s_rom.rom_bundles[0], CondensedBundleRom)
    # 2 interior strips * 5 interior nodes = 10 fewer nodes!
    assert s_rom.D == s_full.D - 10

    act = torch.zeros((1, len(g_full.actuators)), dtype=torch.float64)
    act[:, :2] = torch.tensor([[0.6, 0.2]], dtype=torch.float64)
    s_full.step(act, steps=15)
    s_rom.step(act, steps=15)
    assert torch.isfinite(s_rom.x).all()
    pos_diff = float(torch.linalg.vector_norm(s_rom.x[0, : s_rom.P, :3] - s_full.x[0, : s_full.P, :3]).max().item())
    assert pos_diff < 5e-3


def test_urdf_and_mjcf_parsers_and_rollout():
    """Inline URDF and MJCF strings compile into valid RigidFlexGraphs and run in FlexGraphEnv."""
    urdf = """
    <robot name="mini_arm">
      <fixed_base link="base"/>
      <link name="base">
        <inertial><mass value="1.0"/><inertia ixx="1e-3" iyy="1e-3" izz="1e-3"/></inertial>
      </link>
      <link name="link1">
        <inertial><origin xyz="0.05 0 0"/><mass value="0.2"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4"/></inertial>
        <collision><geometry><sphere radius="0.02"/></geometry></collision>
      </link>
      <joint name="j1" type="revolute">
        <parent link="base"/><child link="link1"/>
        <origin xyz="0 0 0.25" rpy="0 0 0"/><axis xyz="0 1 0"/>
        <limit lower="-1.2" upper="1.2" effort="3.0" velocity="6.0"/>
      </joint>
    </robot>
    """
    g_u = load_graph_from_urdf(urdf)
    assert g_u.bodies[0].fixed and len(g_u.bodies) == 2 and len(g_u.actuators) == 1
    env_u = FlexGraphEnv(g_u, ComposableSDFWorld([HeightFieldSDF()]), batch=1, substeps_per_policy=5)
    tok, glob, mask = env_u.reset()
    _, rew_u, info_u = env_u.step(torch.tensor([[0.2]]))
    assert not info_u['failed'] and torch.isfinite(rew_u).all()

    mjcf = """
    <mujoco model="hopper_pair">
      <worldbody>
        <body name="torso" pos="0 0 0.2">
          <freejoint/>
          <inertial pos="0 0 0" mass="0.4" diaginertia="1e-3 1e-3 1e-3"/>
          <geom type="sphere" size="0.025" pos="0 0 0"/>
          <site name="foot_site" pos="0 0 0"/>
          <body name="leg" pos="0.08 0 0">
            <joint name="hip" type="hinge" axis="0 1 0" range="-45 45"/>
            <inertial pos="0 0 0" mass="0.15" diaginertia="2e-4 2e-4 2e-4"/>
            <geom type="capsule" fromto="0 0 0 0.06 0 0" size="0.015"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position name="hip_act" joint="hip"/>
      </actuator>
    </mujoco>
    """
    g_m = load_graph_from_mjcf(mjcf)
    assert len(g_m.bodies) == 2 and not g_m.bodies[0].fixed and len(g_m.actuators) == 1
    env_m = FlexGraphEnv(g_m, ComposableSDFWorld([HeightFieldSDF()]), batch=1, substeps_per_policy=5)
    env_m.reset()
    _, rew_m, info_m = env_m.step(torch.tensor([[0.1]]))
    assert not info_m['failed'] and torch.isfinite(rew_m).all()


@pytest.mark.parametrize(
    'arch_name,expected_route',
    [
        ('tensegrity_6bar', 'sparse_general'),
        ('soft_octopus_arm', 'tree_chain'),
        ('rigid_flex_grid', 'sparse_general'),
        ('tendon_soft_gripper', 'tree_chain'),
        ('quadruped_flex_spine', 'tree_chain'),
    ],
)
def test_five_new_archetypes_build_and_step(arch_name: str, expected_route: str):
    """All 5 new generic archetypes compile, route properly, and step stably in FlexGraphEnv."""
    assert arch_name in BUILTIN_ARCHETYPES
    g, w = build_archetype(arch_name)
    assert g.analyze_sparsity().recommended_route == expected_route
    assert len(g.actuators) >= 4
    env = FlexGraphEnv(g, w, batch=2, substeps_per_policy=5)
    tok, glob, mask = env.reset()
    assert tok.shape == (2, env.H, env.N_act, 8)
    for _ in range(3):
        act = torch.full((2, env.N_act), 0.1)
        out = env.step_batch(act)
        assert not out.info['failed']
        assert torch.isfinite(out.reward).all()
        assert torch.isfinite(out.info['risk_target']).all()


def test_3d_equivariance_d4_c3_z2xz2_homomorphism():
    """Full 3D glob_rot_mats + spatial tokens yield exact <1e-11 FP64 group equivariance & invariant aux."""
    for group in (
        make_d4_radial_symmetry(n_actuators=4),
        make_c3_radial_symmetry(n_fingers=3, leading_invariant=1),
        make_z2xz2_bidirectional_symmetry(n_segments=2),
    ):
        cfg = TokenizedPolicyConfig(d_tok=11, d_glob=9, d_model=16, n_heads=2, n_attn_layers=1)
        base = TokenizedHIMDreamWaQ(cfg).double().eval()
        wrap = FiniteGroupEquivariantWrapper(
            base,
            group,
            spatial_tok_slice=(8, 11),
            auto_glob_transforms=True,
        ).double().eval()

        N_act = len(group.act_perms[0])
        torch.manual_seed(11)
        tok = torch.randn((2, 16, N_act, 11), dtype=torch.float64)
        glob = torch.randn((2, 16, 9), dtype=torch.float64)
        mask = torch.ones((2, N_act), dtype=torch.bool)
        priv = torch.randn((2, 16), dtype=torch.float64)
        nglob = torch.randn((2, 6), dtype=torch.float64)
        est = torch.randn((2, 7), dtype=torch.float64)

        out0 = wrap(tok, glob, mask)
        val0 = wrap.evaluate_value(tok, glob, mask, priv)
        aux0 = wrap.compute_aux_losses(tok, glob, nglob, est, mask)

        for g_idx in range(group.order):
            tg, gg, mg = wrap.transform_inputs(tok, glob, g_idx, mask)
            out_g = wrap(tg, gg, mg)
            val_g = wrap.evaluate_value(tg, gg, mg, priv)
            expected = apply_signed_perm(
                out0.action_mean, wrap.act_perms[g_idx], wrap.act_signs[g_idx].double(), dim=-1
            )
            assert float((out_g.action_mean - expected).abs().max().item()) < 1e-11
            assert float((val_g - val0).abs().max().item()) < 1e-11

            ng_g = wrap._transform_sens_6d(nglob, g_idx)
            et_g = (
                apply_signed_perm(est, wrap.est_perms[g_idx], wrap.est_signs[g_idx].double(), dim=-1)
                if wrap.est_perms is not None
                else est
            )
            aux_g = wrap.compute_aux_losses(tg, gg, ng_g, et_g, mg)
            # Aux losses evaluate internally in FP32, so group invariance holds to FP32 precision
            assert abs(float(aux_g['total_aux'].item()) - float(aux0['total_aux'].item())) < 2e-6


def test_task_specs_dr_and_flexwm_ppo_training_smoke():
    """PathTracking, GripperGrasp, MultiStageMission, DR, and FlexWM PPO update run end-to-end."""
    # Safety check disable_tilt_check
    guard = UniversalSafetyGuard(SafetyConfig(disable_tilt_check=True, max_tilt_rad=0.1))
    u_safe = guard.filter_action(torch.ones((1, 2)), torch.zeros((1, 2)), torch.tensor([[0.0, 0.0, 1.0]]))
    assert not guard.estop_latched and torch.allclose(u_safe, torch.full((1, 2), 0.5))

    # PathTracking + spatial tokens + DR + MultiStageMission
    g = build_quadruped_flex_spine_graph(elements_per_spine=3)
    w = ComposableSDFWorld([HeightFieldSDF(mat_id=MAT_GRAVEL)])
    pt = PathTrackingTask()
    ms = MultiStageMissionTask(stages=((0.05, 5, TipReachTask()), (1.0, 10, pt)))
    dr = DomainRandSpec(enabled=True, clutch_drag_range=(0.01, 0.05), gyro_noise_std=0.01)
    env = FlexGraphEnv(
        g,
        w,
        batch=2,
        substeps_per_policy=4,
        task_spec=pt,
        dr_spec=dr,
        include_spatial_tokens=True,
    )
    tok, glob, mask = env.reset()
    assert tok.shape == (2, env.H, env.N_act, 11)
    assert glob.shape == (2, env.H, 13)
    out = env.step_batch(torch.zeros((2, env.N_act)))
    assert torch.isfinite(out.reward).all()
    ms.current_stage_task(env)

    # FlexWM model + sequence world-model loss + PPO trainer update
    wm_cfg = FlexWMConfig(d_tok=11, d_glob=9, d_model=16, n_heads=2, n_attn_layers=1, deter_dim=32, stoch_dim=8)
    wm = TokenizedFlexWMActorCritic(wm_cfg)
    t_seq = torch.randn((3, 4, 16, 6, 11))
    g_seq = torch.randn((3, 4, 16, 9))
    a_seq = torch.randn((3, 4, 6))
    r_seq = torch.randn((3, 4))
    rk_seq = torch.rand((3, 4))
    seq_losses = wm.compute_sequence_loss(t_seq, g_seq, a_seq, r_seq, rk_seq)
    assert torch.isfinite(seq_losses['total_wm']) and float(seq_losses['l_vicreg'].item()) >= 0.0
    wm.update_ema()

    with tempfile.TemporaryDirectory() as tmp:
        tcfg = FlexGraphTrainConfig(
            morphologies=('tensegrity_6bar', 'quadruped_flex_spine'),
            schedule='mixture',
            envs_per_morph=2,
            horizon=4,
            rollouts=1,
            epochs=1,
            minibatches=1,
            history_len=8,
            substeps_per_policy=4,
            elements_per_beam=3,
            device='cpu',
            backend='python',
            eval_every=1,
            eval_steps=3,
            save_every=1,
            policy_arch='flexwm',
            include_spatial_tokens=True,
            policy=TokenizedPolicyConfig(d_model=16, n_heads=2, n_attn_layers=1),
        )
        trainer = FlexGraphPPOTrainer(tcfg, out_dir=Path(tmp))
        try:
            summary = trainer.train()
            assert summary['rollouts_completed'] == 1
            assert summary['eval']['aggregate_mean_reward'] == summary['eval']['aggregate_mean_reward']
        finally:
            trainer.close()

    assert len(CORE_ARCHETYPES) == 5 and len(BUILTIN_ARCHETYPES) == 10
