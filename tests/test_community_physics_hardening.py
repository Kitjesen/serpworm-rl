"""Phase-6 Track 1: Community-Critique GPU Contact & Solver Hardening Verification.

Quantitatively verifies all 5 Phase-6 engine upgrades live on CUDA (RTX 5060 `sm_120`):
  1. Persistent GPU contact warm-starting + 10-box tall stack 5 s stability (A/B vs cold-start).
  2. Inclined-plane static friction critical angle (< 0.5 deg error across mu in {0.3, 0.6, 1.0}).
  3. Position/velocity split-impulse: zero Baumgarte bounce, exact analytical restitution,
     deep 5 cm overlap resolution without orbit launch, and FeatherstoneGpuSolver FP64 parity.
  4. MuJoCo-grade 4D torsional (condim=4) 2-finger pinch grasp against off-center torque &
     6D rolling friction cone (condim=6) + FeatherstoneGpuSolver FP64 parity.
  5. Joint dry friction (`frictionloss`) dead-still static hold & exact breakaway acceleration
     in both `UnifiedGpuWorld` and `FeatherstoneGpuSolver` (with FP64 reference parity).
  6. Swept/speculative CCD zero tunneling for high-speed projectiles against 1 cm thin Box
     wall AND 1 cm thin `GpuTriangleBVH` mesh plate (A/B vs `ccd_enabled=False`).
  7. 24-object X-axis SAP broadphase + atomic island sleeping, wake propagation, zero host sync,
     `CUDAGraph` bitwise parity (0.0), selective `reset_envs`, and live RTX 5060 speedup.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from flexgraph.collision.shapes import BoxShape, SphereShape
from flexgraph.engine import UnifiedGpuWorld, WorldBuilder, is_unified_engine_available
from flexgraph.featherstone.gpu_nvrtc import FeatherstoneGpuSolver
from flexgraph.featherstone.tree import FeatherstoneRefSolver, compile_articulation_tree
from flexgraph.graph import ActuatorMeta, ContactSiteSpec, JointEdgeSpec, RigidBodySpec, RigidFlexGraph
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from flexgraph.sensors.bvh import GpuTriangleBVH

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_unified_engine_available()),
    reason='CUDA GPU + Unified NVRTC engine required',
)


def _make_box_mesh(center: tuple[float, float, float], half: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Closed outward-wound triangle mesh for an axis-aligned box."""
    cx, cy, cz = center
    hx, hy, hz = half
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],  # 0
            [cx + hx, cy - hy, cz - hz],  # 1
            [cx + hx, cy + hy, cz - hz],  # 2
            [cx - hx, cy + hy, cz - hz],  # 3
            [cx - hx, cy - hy, cz + hz],  # 4
            [cx + hx, cy - hy, cz + hz],  # 5
            [cx + hx, cy + hy, cz + hz],  # 6
            [cx - hx, cy + hy, cz + hz],  # 7
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 3, 2], [0, 2, 1],  # -Z
            [4, 5, 6], [4, 6, 7],  # +Z
            [0, 4, 7], [0, 7, 3],  # -X
            [1, 2, 6], [1, 6, 5],  # +X
            [0, 1, 5], [0, 5, 4],  # -Y
            [3, 7, 6], [3, 6, 2],  # +Y
        ],
        dtype=np.int32,
    )
    return verts, faces


def _quat_tilt_rad(q_xyzw: torch.Tensor) -> torch.Tensor:
    """Angle [rad] between body local +Z axis and world +Z axis."""
    qx, qy, qz, qw = q_xyzw[..., 0], q_xyzw[..., 1], q_xyzw[..., 2], q_xyzw[..., 3]
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
    return torch.acos(r22.clamp(-1.0, 1.0))


def _make_single_hinge_graph(*, inertia: float = 0.5, kd: float = 0.0, kp: float = 0.0, actuated: bool = False) -> RigidFlexGraph:
    """1-DoF fixed-base revolute joint around world +Z (zero-g frictionloss testbed)."""
    base = RigidBodySpec(
        name='base',
        mass_kg=10.0,
        inertia_diag=(1.0, 1.0, 1.0),
        rest_pose_7d=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        fixed=True,
    )
    arm = RigidBodySpec(
        name='arm',
        mass_kg=1.0,
        inertia_diag=(inertia, inertia, inertia),
        rest_pose_7d=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        fixed=False,
    )
    jt = JointEdgeSpec(
        name='hinge',
        body_a=0,
        body_b=1,
        joint_type='revolute',
        anchor_a=(0.0, 0.0, 0.0),
        anchor_b=(0.0, 0.0, 0.0),
        axis_local=(0.0, 0.0, 1.0),
        actuator_idx=0 if actuated else -1,
        kp=kp,
        kd=kd,
        tau_max=100.0,
        omega_max=0.0,
    )
    acts = (
        [ActuatorMeta(name='hinge', act_type='joint', segment_norm=0.0, side=0.0, min_cmd=-3.14, max_cmd=3.14, body_id=1)]
        if actuated
        else []
    )
    return RigidFlexGraph(name='single_hinge', bodies=[base, arm], beams=[], joints=[jt], actuators=acts)


def _make_free_sphere_graph(*, radius: float = 0.05, mass: float = 1.0, z0: float = 0.5, mu: float = 0.8) -> RigidFlexGraph:
    """Single free-floating sphere RigidFlexGraph for FeatherstoneGpuSolver vs RefSolver parity."""
    I_sp = 0.4 * mass * radius * radius
    body = RigidBodySpec(
        name='ball',
        mass_kg=mass,
        inertia_diag=(I_sp, I_sp, I_sp),
        rest_pose_7d=(0.0, 0.0, z0, 0.0, 0.0, 0.0, 1.0),
        fixed=False,
        collision_radius_m=radius,
    )
    site = ContactSiteSpec(
        name='ball_col',
        owner_body=0,
        local_pos=(0.0, 0.0, 0.0),
        contact_mode='isotropic_pad',
        radius_m=radius,
        mu_fwd=mu,
        mu_rev=mu,
        mu_lat=mu,
    )
    return RigidFlexGraph(name='free_ball', bodies=[body], beams=[], joints=[], contact_sites=[site])


def _make_two_finger_pinch_robot(*, pad_r: float = 0.015, kp: float = 400.0, kd: float = 20.0) -> RigidFlexGraph:
    """Fixed-base 2-finger opposing prismatic gripper pinching along +/-Y at (0, +/-y, 0.50)."""
    base = RigidBodySpec(
        name='gripper_base',
        mass_kg=5.0,
        inertia_diag=(0.1, 0.1, 0.1),
        rest_pose_7d=(0.0, 0.0, 0.50, 0.0, 0.0, 0.0, 1.0),
        fixed=True,
    )
    left = RigidBodySpec(
        name='left_jaw',
        mass_kg=0.4,
        inertia_diag=(1e-3, 1e-3, 1e-3),
        rest_pose_7d=(0.0, 0.032, 0.50, 0.0, 0.0, 0.0, 1.0),
        fixed=False,
        collision_radius_m=pad_r,
    )
    right = RigidBodySpec(
        name='right_jaw',
        mass_kg=0.4,
        inertia_diag=(1e-3, 1e-3, 1e-3),
        rest_pose_7d=(0.0, -0.032, 0.50, 0.0, 0.0, 0.0, 1.0),
        fixed=False,
        collision_radius_m=pad_r,
    )
    j_left = JointEdgeSpec(
        name='j_left',
        body_a=0,
        body_b=1,
        joint_type='prismatic',
        anchor_a=(0.0, 0.032, 0.0),
        anchor_b=(0.0, 0.0, 0.0),
        axis_local=(0.0, -1.0, 0.0),  # +q closes inward toward y=0
        actuator_idx=0,
        limits=(-0.05, 0.05),
        kp=kp,
        kd=kd,
        tau_max=80.0,
        omega_max=0.0,
    )
    j_right = JointEdgeSpec(
        name='j_right',
        body_a=0,
        body_b=2,
        joint_type='prismatic',
        anchor_a=(0.0, -0.032, 0.0),
        anchor_b=(0.0, 0.0, 0.0),
        axis_local=(0.0, 1.0, 0.0),   # +q closes inward toward y=0
        actuator_idx=1,
        limits=(-0.05, 0.05),
        kp=kp,
        kd=kd,
        tau_max=80.0,
        omega_max=0.0,
    )
    sites = [
        ContactSiteSpec(
            name='left_pad', owner_body=1, local_pos=(0.0, 0.0, 0.0),
            contact_mode='isotropic_pad', radius_m=pad_r, mu_fwd=1.0, mu_rev=1.0, mu_lat=1.0,
        ),
        ContactSiteSpec(
            name='right_pad', owner_body=2, local_pos=(0.0, 0.0, 0.0),
            contact_mode='isotropic_pad', radius_m=pad_r, mu_fwd=1.0, mu_rev=1.0, mu_lat=1.0,
        ),
    ]
    acts = [
        ActuatorMeta(name='j_left', act_type='joint', segment_norm=0.0, side=1.0, min_cmd=-0.05, max_cmd=0.05, body_id=1),
        ActuatorMeta(name='j_right', act_type='joint', segment_norm=0.0, side=-1.0, min_cmd=-0.05, max_cmd=0.05, body_id=2),
    ]
    return RigidFlexGraph(
        name='pinch_gripper', bodies=[base, left, right], beams=[], joints=[j_left, j_right],
        contact_sites=sites, actuators=acts,
    )


# ===========================================================================
# Test 1: 10-Box Tall Stack Stability (5 s) + Persistent Warm-Start A/B
# ===========================================================================
def test_1_ten_box_tall_stack_warmstart_and_split_impulse() -> None:
    """10-box tall stack holds upright for 5.0 s with < 1 cm drift; warm-start outperforms cold-start."""
    n_boxes = 10
    hx, hy, hz = 0.15, 0.15, 0.10
    z_top_expected = (2 * n_boxes - 1) * hz  # 1.90 m

    def _build_stack(*, warm: float, pgs_iters: int) -> UnifiedGpuWorld:
        wb = WorldBuilder().set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))
        for i in range(n_boxes):
            wb.add_rigid_object(
                BoxShape((hx, hy, hz)),
                mass=1.0,
                pose=(0.0, 0.0, (2 * i + 1) * hz),
                mu=0.8,
                restitution=0.0,
                name=f'box_{i}',
            )
        return wb.build(
            batch=4,
            dt=0.005,
            max_contacts=96,
            pgs_iters=pgs_iters,
            warm_start_factor=warm,
            split_impulse=True,
            split_impulse_iters=16,
            env_mu=0.8,
        )

    # Full 5.0 s run (1000 steps @ 200 Hz) with persistent warm-start + split-impulse
    w_warm = _build_stack(warm=0.95, pgs_iters=40)
    w_warm.step(steps=1000)
    torch.cuda.synchronize()
    assert w_warm.check_finite()

    p_top = w_warm.obj_x[0, n_boxes - 1, :3].cpu()
    z_err_warm = abs(float(p_top[2].item()) - z_top_expected)
    xy_drift_warm = math.hypot(float(p_top[0].item()), float(p_top[1].item()))
    max_tilt_deg = math.degrees(float(_quat_tilt_rad(w_warm.obj_x[0, :, 3:7]).max().item()))
    max_pen_mm = float(w_warm.max_penetration[0].item()) * 1000.0

    # A/B comparison at lower iteration budget (pgs_iters=16, 2.0 s) isolating warm-start gain
    w_ab_warm = _build_stack(warm=0.95, pgs_iters=16)
    w_ab_cold = _build_stack(warm=0.0, pgs_iters=16)
    w_ab_warm.step(steps=400)
    w_ab_cold.step(steps=400)
    torch.cuda.synchronize()
    z_sag_warm = abs(float(w_ab_warm.obj_x[0, n_boxes - 1, 2].item()) - z_top_expected)
    z_sag_cold = abs(float(w_ab_cold.obj_x[0, n_boxes - 1, 2].item()) - z_top_expected)
    xy_warm_ab = float(torch.linalg.norm(w_ab_warm.obj_x[0, n_boxes - 1, :2]).item())
    xy_cold_ab = float(torch.linalg.norm(w_ab_cold.obj_x[0, n_boxes - 1, :2]).item())

    print(
        f'\n[Test 1 10-Box 5s] warm(40it): z_top={p_top[2].item():.4f}m (|dz|={z_err_warm*1000:.2f}mm), '
        f'xy_drift={xy_drift_warm*1000:.2f}mm, max_tilt={max_tilt_deg:.3f}deg, max_pen={max_pen_mm:.2f}mm'
    )
    print(
        f'[Test 1 Warm A/B ] 16it 2s: warm(|dz|={z_sag_warm*1000:.2f}mm, xy={xy_warm_ab*1000:.2f}mm) '
        f'vs cold(|dz|={z_sag_cold*1000:.2f}mm, xy={xy_cold_ab*1000:.2f}mm)'
    )
    assert z_err_warm < 0.005, f'10-box stack vertical drift too large: {z_err_warm:.4f}m'
    assert xy_drift_warm < 0.015, f'10-box stack horizontal drift too large: {xy_drift_warm:.4f}m'
    assert max_tilt_deg < 2.0, f'10-box stack tilted excessively: {max_tilt_deg:.2f}deg'
    assert z_sag_warm < 0.1 * z_sag_cold, f'Warm-start should drastically reduce stack sag: {z_sag_warm:.5f} vs {z_sag_cold:.5f}'


# ===========================================================================
# Test 2: Inclined-Plane Static Friction Critical Angle (< 0.5 deg error)
# ===========================================================================
def test_2_inclined_plane_static_friction_critical_angle() -> None:
    """Box sticks at theta_c - 0.4 deg and slides at theta_c + 0.4 deg across mu in {0.3, 0.6, 1.0}."""
    g_mag = 9.81
    hz = 0.05

    for mu in (0.3, 0.6, 1.0):
        theta_c_deg = math.degrees(math.atan(mu))
        theta_stick_deg = theta_c_deg - 0.4
        theta_slide_deg = theta_c_deg + 0.4

        def _run_slope(angle_deg: float) -> tuple[float, float]:
            rad = math.radians(angle_deg)
            g_vec = (g_mag * math.sin(rad), 0.0, -g_mag * math.cos(rad))
            w = (
                WorldBuilder()
                .set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=g_vec))
                .set_gravity(g_vec)
                .add_rigid_object(BoxShape((0.10, 0.10, hz)), mass=1.0, pose=(0.0, 0.0, hz), mu=mu, restitution=0.0)
                .build(batch=2, dt=0.005, pgs_iters=24, env_mu=mu, warm_start_factor=0.8, split_impulse=True)
            )
            w.step(steps=200)  # 1.0 s
            torch.cuda.synchronize()
            assert w.check_finite()
            dx = float(w.obj_x[0, 0, 0].item())
            vx = float(w.obj_v[0, 0, 0].item())
            return dx, vx

        dx_stick, vx_stick = _run_slope(theta_stick_deg)
        dx_slide, vx_slide = _run_slope(theta_slide_deg)
        print(
            f'\n[Test 2 Slope mu={mu:.1f}] theta_c={theta_c_deg:.2f}deg | '
            f'stick({theta_stick_deg:.2f}deg): dx={dx_stick*1000:.3f}mm vx={vx_stick:.4f}m/s | '
            f'slide({theta_slide_deg:.2f}deg): dx={dx_slide*1000:.2f}mm vx={vx_slide:.4f}m/s'
        )
        assert abs(dx_stick) < 1e-3 and abs(vx_stick) < 5e-3, f'mu={mu} slipped below critical angle: dx={dx_stick}, vx={vx_stick}'
        assert dx_slide > 0.015 and vx_slide > 0.03, f'mu={mu} failed to slide above critical angle: dx={dx_slide}, vx={vx_slide}'

    # Also verify non-axis-aligned tilted static BoxShape ramp (mu=0.6, standard gravity)
    mu_r = 0.6
    theta_r_c = math.degrees(math.atan(mu_r))
    for label, ang_deg, expect_slide in [('ramp_stick', theta_r_c - 0.4, False), ('ramp_slide', theta_r_c + 0.4, True)]:
        rad = math.radians(ang_deg)
        # Rotate ramp +Y axis by +rad so ramp top normal points (+sin(rad), 0, +cos(rad))
        qy = math.sin(0.5 * rad)
        qw = math.cos(0.5 * rad)
        ramp_hz = 0.05
        # Place box flush on top of ramp at surface center
        dist = ramp_hz + hz
        bx_p = (dist * math.sin(rad), 0.0, 0.5 + dist * math.cos(rad), 0.0, qy, 0.0, qw)
        w_r = (
            WorldBuilder()
            .set_sdf_world(None)
            .add_rigid_object(
                BoxShape((2.0, 0.5, ramp_hz)),
                mass=0.0,
                pose=(0.0, 0.0, 0.5, 0.0, qy, 0.0, qw),
                mu=mu_r,
                fixed=True,
                name='ramp',
            )
            .add_rigid_object(BoxShape((0.08, 0.08, hz)), mass=1.0, pose=bx_p, mu=mu_r, name='slider')
            .build(batch=1, dt=0.005, pgs_iters=32, warm_start_factor=0.8, split_impulse=True)
        )
        p0 = w_r.obj_x[0, 1, :3].clone()
        w_r.step(steps=200)
        torch.cuda.synchronize()
        assert w_r.check_finite()
        dp = w_r.obj_x[0, 1, :3] - p0
        tangent = torch.tensor([math.cos(rad), 0.0, -math.sin(rad)], device=dp.device, dtype=dp.dtype)
        slide_d = float(torch.dot(dp, tangent).item())
        print(f'[Test 2 TiltedBox {label} {ang_deg:.2f}deg] slide_dist={slide_d*1000:.2f}mm')
        if expect_slide:
            assert slide_d > 0.010, f'Tilted ramp failed to slide: {slide_d:.4f}m'
        else:
            assert abs(slide_d) < 2e-3, f'Tilted ramp slipped below theta_c: {slide_d:.4f}m'


# ===========================================================================
# Test 3: Split-Impulse Exact Restitution, Zero Baumgarte Bounce & Deep Overlap
# ===========================================================================
def test_3_split_impulse_exact_restitution_and_deep_overlap() -> None:
    """Verify exact e^2*H rebound, zero artificial bounce on e=0, and calm 5 cm deep overlap recovery."""
    r = 0.05
    H = 1.00

    # Part A: Restitution accuracy for e in {0.0, 0.5, 0.8}
    for e in (0.0, 0.5, 0.8):
        w = (
            WorldBuilder()
            .set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))
            .add_rigid_object(SphereShape(r), mass=1.0, pose=(0.0, 0.0, r + H), mu=0.5, restitution=e)
            .build(batch=1, dt=0.002, env_rest=0.0, split_impulse=True, warm_start_factor=0.8)
        )
        hit = False
        peak_after = 0.0
        for step_i in range(550):  # 1.1 s
            w.step(steps=1)
            z = float(w.obj_x[0, 0, 2].item()) - r
            vz = float(w.obj_v[0, 0, 2].item())
            if not hit and step_i > 50 and (vz >= -0.05 or z <= 0.0005):
                hit = True
            if hit:
                if z > peak_after:
                    peak_after = z
                if e > 0.0 and vz < -0.05 and peak_after > 0.05:
                    break
        assert hit and w.check_finite()
        expected = (e * e) * H
        if e == 0.0:
            print(f'\n[Test 3A Restitution e=0.0] rebound={peak_after*1000:.3f}mm (expected 0.0mm)')
            assert peak_after < 1e-3, f'Inelastic ball bounced {peak_after:.4f}m under split-impulse'
        else:
            rel_err = abs(peak_after - expected) / expected
            print(f'[Test 3A Restitution e={e:.1f}] rebound={peak_after:.4f}m vs analytical={expected:.4f}m (rel_err={rel_err*100:.2f}%)')
            assert rel_err < 0.025, f'Restitution e={e} rebound error too high: {peak_after:.4f} vs {expected:.4f}'

    # Part B: Deep 5 cm initial floor overlap (split_impulse=True vs Baumgarte split_impulse=False)
    hz = 0.10
    z_deep = hz - 0.05  # 5 cm penetration!
    w_si = (
        WorldBuilder()
        .set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))
        .add_rigid_object(BoxShape((0.10, 0.10, hz)), mass=1.0, pose=(0.0, 0.0, z_deep), mu=0.6, restitution=0.0)
        .build(batch=1, dt=0.005, split_impulse=True, erp=0.2, max_baumgarte_vel=5.0)
    )
    w_bg = (
        WorldBuilder()
        .set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))
        .add_rigid_object(BoxShape((0.10, 0.10, hz)), mass=1.0, pose=(0.0, 0.0, z_deep), mu=0.6, restitution=0.0)
        .build(batch=1, dt=0.005, split_impulse=False, erp=0.2, max_baumgarte_vel=5.0)
    )
    max_vz_si, max_z_si = 0.0, z_deep
    max_vz_bg, max_z_bg = 0.0, z_deep
    for _ in range(60):
        w_si.step(steps=1)
        w_bg.step(steps=1)
        max_vz_si = max(max_vz_si, float(w_si.obj_v[0, 0, 2].item()))
        max_z_si = max(max_z_si, float(w_si.obj_x[0, 0, 2].item()))
        max_vz_bg = max(max_vz_bg, float(w_bg.obj_v[0, 0, 2].item()))
        max_z_bg = max(max_z_bg, float(w_bg.obj_x[0, 0, 2].item()))
    z_end_si = float(w_si.obj_x[0, 0, 2].item())
    print(
        f'[Test 3B Deep 5cm] SplitImpulse: z_end={z_end_si:.4f}m, max_z={max_z_si:.4f}m, max_vz={max_vz_si:.4f}m/s | '
        f'Baumgarte: max_z={max_z_bg:.4f}m, max_vz={max_vz_bg:.4f}m/s'
    )
    assert abs(z_end_si - hz) < 1e-3, f'Split-impulse did not resolve deep overlap cleanly: z={z_end_si}'
    assert max_vz_si < 0.05, f'Split-impulse leaked velocity on deep overlap: max_vz={max_vz_si}'
    assert max_z_si - hz < 0.002, f'Split-impulse overshot surface: {max_z_si - hz:.4f}m'
    assert max_vz_bg > 0.5, f'Baumgarte baseline expected upward velocity pop, got {max_vz_bg:.3f}m/s'

    # Part C: FeatherstoneGpuSolver(split_impulse=True) vs FeatherstoneRefSolver FP64 parity
    g_ball = _make_free_sphere_graph(radius=0.05, mass=1.0, z0=0.02, mu=0.6)
    tree = compile_articulation_tree(g_ball)
    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    ref = FeatherstoneRefSolver(tree, world=sdf, dt=0.005, split_impulse=True, device='cpu', dtype=torch.float64)
    gpu = FeatherstoneGpuSolver(tree, world=sdf, batch=2, dt=0.005, split_impulse=True, device='cuda', dtype=torch.float64)
    for _ in range(15):
        ref.step(steps=1)
        gpu.step(steps=1)
    torch.cuda.synchronize()
    q_err = float((gpu.q[0].cpu() - ref.q).abs().max().item())
    qd_err = float((gpu.qd[0].cpu() - ref.qd).abs().max().item())
    print(f'[Test 3C Featherstone SplitImpulse Parity] q_err={q_err:.2e}, qd_err={qd_err:.2e}, vz={float(ref.qd[5]):.5f}')
    assert q_err < 1e-10 and qd_err < 1e-10
    assert abs(float(ref.qd[5].item())) < 1e-3


# ===========================================================================
# Test 4: MuJoCo-Grade 4D Torsional Pinch Grasp & 6D Rolling Friction Cone
# ===========================================================================
def test_4_condim4_torsional_pinch_grasp_and_condim6_rolling() -> None:
    """condim=4 2-finger pinch holds off-center bar against gravity torque where condim=3 rotates; condim=6 halts rolling ball."""
    # Part A: 2-finger pinch grasp on off-center heavy bar (single-point sphere pads!)
    gripper = _make_two_finger_pinch_robot(pad_r=0.015, kp=400.0, kd=20.0)
    bar_shape = BoxShape((0.12, 0.015, 0.02))

    def _run_pinch(condim: int, tmu: float) -> tuple[float, float, float]:
        w = (
            WorldBuilder()
            .set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))
            .add_robot(gripper, condim=condim, torsional_mu=tmu)
            .add_rigid_object(
                bar_shape,
                mass=0.30,
                pose=(0.06, 0.0, 0.50),  # 6 cm off-center -> tau_g = 0.177 N*m around Y!
                mu=1.0,
                restitution=0.0,
                condim=condim,
                torsional_mu=tmu,
                name='bar',
            )
            .build(
                batch=2,
                dt=0.002,
                pgs_iters=32,
                condim=condim,
                torsional_mu=tmu,
                warm_start_factor=0.8,
                split_impulse=True,
            )
        )
        # Squeeze jaws tightly inward (target = +0.04 m -> clamping force ~ 15-20 N each side)
        tgt = torch.tensor([0.04, 0.04], device='cuda', dtype=torch.float32)
        w.step(targets=tgt, steps=250)  # 0.50 s
        torch.cuda.synchronize()
        assert w.check_finite()
        q_bar = w.obj_x[0, 0, 3:7].cpu()
        # Full orientation angle of bar local +X axis from world +X (does not wrap at 90 deg!)
        qx, qy, qz, qw = [float(v) for v in q_bar]
        r_xx = 1.0 - 2.0 * (qy * qy + qz * qz)
        r_zx = 2.0 * (qx * qz - qw * qy)
        pitch_rad = abs(math.atan2(r_zx, r_xx))
        z_bar = float(w.obj_x[0, 0, 2].item())
        wy_bar = float(w.obj_v[0, 0, 4].item())
        return pitch_rad, z_bar, abs(wy_bar)

    pitch_cd3, z_cd3, wy_cd3 = _run_pinch(condim=3, tmu=0.0)
    pitch_cd4, z_cd4, wy_cd4 = _run_pinch(condim=4, tmu=0.025)
    print(
        f'\n[Test 4A Pinch Grasp] condim=3: |pitch|={math.degrees(pitch_cd3):.2f}deg, z={z_cd3:.3f}m, |wy|={wy_cd3:.2f}rad/s | '
        f'condim=4: |pitch|={math.degrees(pitch_cd4):.2f}deg, z={z_cd4:.3f}m, |wy|={wy_cd4:.2f}rad/s'
    )
    assert pitch_cd3 > 0.25, f'condim=3 should rotate under off-center torque, got {pitch_cd3:.3f}rad'
    assert pitch_cd4 < 0.04 and z_cd4 > 0.47, f'condim=4 failed to hold off-center bar: pitch={pitch_cd4:.3f}rad, z={z_cd4:.3f}m'

    # Part B: condim=6 rolling friction cone slows pure-rolling sphere where condim=3 rolls freely
    r_sp = 0.05
    v0 = 1.0
    w0 = v0 / r_sp  # pure rolling without slip!

    def _run_roll(condim: int, rmu: float) -> float:
        w = (
            WorldBuilder()
            .set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))
            .add_rigid_object(
                SphereShape(r_sp),
                mass=1.0,
                pose=(0.0, 0.0, r_sp),
                linear_velocity=(v0, 0.0, 0.0),
                angular_velocity=(0.0, w0, 0.0),
                mu=0.8,
                restitution=0.0,
                condim=condim,
                rolling_mu=rmu,
            )
            .build(batch=1, dt=0.005, condim=condim, rolling_mu=rmu, env_mu=0.8, warm_start_factor=0.8)
        )
        w.step(steps=200)  # 1.0 s
        torch.cuda.synchronize()
        assert w.check_finite()
        return float(w.obj_v[0, 0, 0].item())

    vx_cd3 = _run_roll(condim=3, rmu=0.0)
    vx_cd6 = _run_roll(condim=6, rmu=0.015)
    print(f'[Test 4B Rolling Ball] condim=3: vx(1s)={vx_cd3:.4f}m/s | condim=6 (rmu=0.015m): vx(1s)={vx_cd6:.4f}m/s')
    assert vx_cd3 > 0.95, f'condim=3 pure-rolling sphere unexpectedly slowed to {vx_cd3:.4f}m/s'
    assert vx_cd6 < 0.15, f'condim=6 rolling resistance failed to slow sphere: vx={vx_cd6:.4f}m/s'

    # Part C: FeatherstoneGpuSolver(condim=4 & condim=6) FP64 parity vs FeatherstoneRefSolver
    g_sp = _make_free_sphere_graph(radius=0.05, mass=1.0, z0=0.05, mu=0.8)
    tree = compile_articulation_tree(g_sp)
    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    for cd, tmu, rmu in [(4, 0.03, 0.0), (6, 0.03, 0.015)]:
        ref = FeatherstoneRefSolver(tree, world=sdf, dt=0.005, condim=cd, torsional_mu=tmu, rolling_mu=rmu, device='cpu', dtype=torch.float64)
        gpu = FeatherstoneGpuSolver(tree, world=sdf, batch=2, dt=0.005, condim=cd, torsional_mu=tmu, rolling_mu=rmu, device='cuda', dtype=torch.float64)
        qd0 = torch.tensor([0.0, 12.0, 15.0, 0.6, 0.0, 0.0], dtype=torch.float64)  # spinning + rolling!
        ref.qd.copy_(qd0)
        gpu.qd[:] = qd0.to(device='cuda')
        for _ in range(15):
            ref.step(steps=1)
            gpu.step(steps=1)
        torch.cuda.synchronize()
        q_err = float((gpu.q[0].cpu() - ref.q).abs().max().item())
        qd_err = float((gpu.qd[0].cpu() - ref.qd).abs().max().item())
        print(f'[Test 4C Featherstone condim={cd} Parity] q_err={q_err:.2e}, qd_err={qd_err:.2e}, wz={float(ref.qd[2]):.3f}')
        assert q_err < 1e-10 and qd_err < 1e-10


# ===========================================================================
# Test 5: Joint Dry Friction (`frictionloss`) — Static Hold & Exact Breakaway
# ===========================================================================
def test_5_joint_dry_friction_frictionloss() -> None:
    """Unactuated joint holds dead-still for |tau| < frictionloss and breaks away with a=(tau-fl)/I above it."""
    inertia = 0.5
    fl = 2.0
    g_hinge = _make_single_hinge_graph(inertia=inertia, kd=0.0, kp=0.0)

    # Part A: UnifiedGpuWorld
    w = (
        WorldBuilder()
        .set_gravity((0.0, 0.0, 0.0))
        .set_sdf_world(None)
        .add_robot(g_hinge, frictionloss=fl)
        .build(batch=2, dt=0.005, pgs_iters=16)
    )
    # Env 0: sub-threshold tau = 1.6 Nm (0.8 * fl) -> dead still!
    # Env 1: super-threshold tau = 3.0 Nm (1.5 * fl) -> breaks away at a = (3.0 - 2.0)/0.5 = 2.0 rad/s^2!
    w.tau_ext[0, 0] = 1.6
    w.tau_ext[1, 0] = 3.0
    w.step(steps=100, use_external_forces=True)  # T = 0.50 s
    torch.cuda.synchronize()
    assert w.check_finite()

    q_hold = abs(float(w.q[0, 0].item()))
    qd_hold = abs(float(w.qd[0, 0].item()))
    qd_break = float(w.qd[1, 0].item())
    qd_expected = ((3.0 - fl) / inertia) * 0.50  # 1.000 rad/s
    rel_err = abs(qd_break - qd_expected) / qd_expected

    print(
        f'\n[Test 5A Unified frictionloss={fl}Nm] hold(tau=1.6): |q|={q_hold:.2e}, |qd|={qd_hold:.2e} | '
        f'break(tau=3.0): qd={qd_break:.4f} vs exact={qd_expected:.4f} (rel_err={rel_err*100:.3f}%)'
    )
    assert q_hold < 1e-6 and qd_hold < 1e-6, f'Joint crept below frictionloss: q={q_hold}, qd={qd_hold}'
    assert rel_err < 0.01, f'Breakaway velocity mismatch: {qd_break} vs {qd_expected}'

    # Part B: FeatherstoneGpuSolver vs FeatherstoneRefSolver FP64 parity (actuated PD kp=10 -> tau=1.6 vs 3.5 Nm)
    g_act = _make_single_hinge_graph(inertia=inertia, kd=0.0, kp=10.0, actuated=True)
    tree = compile_articulation_tree(g_act, frictionloss=fl)
    sdf0 = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    ref_hold = FeatherstoneRefSolver(tree, world=sdf0, dt=0.005, device='cpu', dtype=torch.float64)
    ref_brk = FeatherstoneRefSolver(tree, world=sdf0, dt=0.005, device='cpu', dtype=torch.float64)
    gpu = FeatherstoneGpuSolver(tree, world=sdf0, batch=2, dt=0.005, device='cuda', dtype=torch.float64)
    tgt_gpu = torch.tensor([[0.16], [0.35]], device='cuda', dtype=torch.float64)  # 1.6 Nm hold, 3.5 Nm breakaway
    for _ in range(40):
        ref_hold.step(targets=torch.tensor([0.16], dtype=torch.float64), steps=1)
        ref_brk.step(targets=torch.tensor([0.35], dtype=torch.float64), steps=1)
        gpu.step(targets=tgt_gpu, steps=1)
    torch.cuda.synchronize()
    err0 = float((gpu.q[0].cpu() - ref_hold.q).abs().max().item()) + float((gpu.qd[0].cpu() - ref_hold.qd).abs().max().item())
    err1 = float((gpu.q[1].cpu() - ref_brk.q).abs().max().item()) + float((gpu.qd[1].cpu() - ref_brk.qd).abs().max().item())
    print(f'[Test 5B Featherstone frictionloss Parity] hold_q={float(ref_hold.q.abs().item()):.2e}, hold_err={err0:.2e}, break_err={err1:.2e}, qd_break={float(ref_brk.qd.item()):.4f}')
    assert float(ref_hold.q.abs().item()) < 1e-12 and err0 < 1e-12 and err1 < 1e-11
    assert float(ref_brk.qd.item()) > 0.30


# ===========================================================================
# Test 6: Swept/Speculative CCD Zero Tunneling (1 cm Thin Box Wall & BVH Plate)
# ===========================================================================
def test_6_swept_ccd_zero_tunneling_box_and_bvh_plate() -> None:
    """High-speed 60 m/s small sphere & box never tunnel through a 1 cm thin wall (Box & BVH), while ccd=False tunnels."""
    wall_verts, wall_faces = _make_box_mesh((0.0, 0.0, 0.5), (0.005, 1.0, 1.0))  # 1 cm thick plate at x=0
    wall_bvh = GpuTriangleBVH(wall_verts, wall_faces, device='cuda')

    for wall_kind in ('box_wall', 'bvh_plate'):
        for shape_name, shape in [('sphere', SphereShape(0.02)), ('box', BoxShape((0.02, 0.02, 0.02)))]:
            def _run_proj(ccd: bool, rest: float) -> tuple[float, float]:
                wb = WorldBuilder().set_gravity((0.0, 0.0, 0.0)).set_sdf_world(None)
                if wall_kind == 'box_wall':
                    wb.add_rigid_object(
                        BoxShape((0.005, 1.0, 1.0)),
                        mass=0.0,
                        pose=(0.0, 0.0, 0.5),
                        mu=0.5,
                        restitution=rest,
                        fixed=True,
                        name='wall',
                    )
                else:
                    wb.set_triangle_bvh(wall_bvh, mu=0.5, restitution=rest)
                wb.add_rigid_object(
                    shape,
                    mass=0.1,
                    pose=(-0.15, 0.0, 0.5),
                    linear_velocity=(60.0, 0.0, 0.0),  # 0.30 m/step >> 0.01 m wall!
                    mu=0.5,
                    restitution=rest,
                    name='bullet',
                )
                w = wb.build(batch=1, dt=0.005, ccd_enabled=ccd, split_impulse=True, warm_start_factor=0.8)
                idx = w.object_index('bullet')
                max_x = -1e9
                for _ in range(20):
                    w.step(steps=1)
                    x_cur = float(w.obj_x[0, idx, 0].item())
                    if x_cur > max_x:
                        max_x = x_cur
                torch.cuda.synchronize()
                assert w.check_finite()
                return max_x, float(w.obj_x[0, idx, 0].item())

            max_x_ccd0, end_x_ccd0 = _run_proj(ccd=True, rest=0.0)
            max_x_ccd5, end_x_ccd5 = _run_proj(ccd=True, rest=0.5)
            max_x_noccd, end_x_noccd = _run_proj(ccd=False, rest=0.0)
            print(
                f'\n[Test 6 CCD {wall_kind}/{shape_name}] ccd=T(e=0): max_x={max_x_ccd0:.4f}m end={end_x_ccd0:.4f}m | '
                f'ccd=T(e=0.5): max_x={max_x_ccd5:.4f}m end={end_x_ccd5:.4f}m | '
                f'ccd=F: end_x={end_x_noccd:.2f}m (tunneled)'
            )
            assert max_x_ccd0 < 0.0, f'{wall_kind}/{shape_name} tunneled with CCD (e=0): max_x={max_x_ccd0}'
            assert max_x_ccd5 < 0.0 and end_x_ccd5 < -0.20, f'{wall_kind}/{shape_name} failed to bounce on front side'
            assert end_x_noccd > 1.0, f'Expected ccd=False baseline to tunnel through 1 cm wall, got {end_x_noccd}'


# ===========================================================================
# Test 7: 24-Object SAP Broadphase + Island Sleeping + CUDAGraph + Speedup
# ===========================================================================
def test_7_broadphase_sap_island_sleeping_cudagraph_and_speedup() -> None:
    """24-object SAP + atomic island sleeping, wake propagation, zero sync, CUDAGraph parity=0.0, and live speedup."""
    half = 0.06
    # 4 x 3 x 2 = 24 dynamic boxes (> 8 activates X-axis SAP broadphase!)
    def _build_24(*, batch: int, sleep: bool, cuda_graph: bool = False) -> UnifiedGpuWorld:
        wb = WorldBuilder().set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))
        idx = 0
        for layer in range(2):
            z = (2 * layer + 1) * half
            for ix in range(4):
                for iy in range(3):
                    x = (ix - 1.5) * 0.22
                    y = (iy - 1.0) * 0.22
                    wb.add_rigid_object(
                        BoxShape((half, half, half)),
                        mass=0.5,
                        pose=(x, y, z),
                        mu=0.7,
                        restitution=0.0,
                        name=f'b_{idx}',
                    )
                    idx += 1
        return wb.build(
            batch=batch,
            dt=0.005,
            max_contacts=128,
            pgs_iters=20,
            warm_start_factor=0.8,
            split_impulse=True,
            sleep_enabled=sleep,
            sleep_lin_thresh=0.05,
            sleep_ang_thresh=0.10,
            sleep_time_thresh=0.30,
            use_cuda_graph=cuda_graph,
        )

    # Part A: Settling -> Atomic Island Sleep -> External Wrench Transitive Island Wake
    w = _build_24(batch=8, sleep=True)
    w.step(steps=200)  # 1.0 s
    torch.cuda.synchronize()
    assert w.check_finite()
    assert bool(w.obj_asleep.all().item()), f'Expected all 24 boxes asleep, awake={int((w.obj_asleep == 0).sum().item())}'

    # Push bottom box 0 in env 0 -> BOTH box 0 and stacked box 12 must wake atomically!
    w.obj_wrench_ext[0, 0, 0] = 35.0
    w.step(steps=2, use_external_forces=True)
    w.obj_wrench_ext.zero_()
    torch.cuda.synchronize()
    asleep_e0 = w.obj_asleep[0].cpu()
    assert int(asleep_e0[0].item()) == 0, 'Pushed bottom box 0 failed to wake!'
    assert int(asleep_e0[12].item()) == 0, 'Stacked top box 12 failed to wake transitively!'
    # Unperturbed env 1 must remain completely asleep!
    assert bool(w.obj_asleep[1].all().item()), 'Unperturbed env 1 woke spuriously!'

    # Part B: Selective reset_envs clears sleep + warm-start cache on masked envs only
    snap_odd_x = w.obj_x[1::2].clone()
    snap_odd_sleep = w.obj_asleep[1::2].clone()
    even_mask = torch.tensor([i % 2 == 0 for i in range(8)], device='cuda', dtype=torch.bool)
    w.reset_envs(even_mask)
    torch.cuda.synchronize()
    assert int(w.obj_asleep[0::2].sum().item()) == 0, 'reset_envs did not clear sleep state on masked envs'
    assert float((w.obj_x[1::2] - snap_odd_x).abs().max().item()) == 0.0
    assert float((w.obj_asleep[1::2].float() - snap_odd_sleep.float()).abs().max().item()) == 0.0

    # Part C: Zero host sync & CUDAGraph bitwise parity (0.0) with warm-start + island sleep
    w_eager = _build_24(batch=16, sleep=True, cuda_graph=False)
    w_graph = _build_24(batch=16, sleep=True, cuda_graph=True)
    # Prime CUDAGraph capture outside strict sync debug mode, then enforce zero host sync
    w_eager.step(steps=2)
    w_graph.step(steps=2)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode('error')
    try:
        for _ in range(100):
            w_eager.step(steps=2)
            w_graph.step(steps=2)
    finally:
        torch.cuda.set_sync_debug_mode('default')
    torch.cuda.synchronize()
    cg_diff_x = float((w_eager.obj_x - w_graph.obj_x).abs().max().item())
    cg_diff_v = float((w_eager.obj_v - w_graph.obj_v).abs().max().item())
    cg_diff_s = float((w_eager.obj_asleep.float() - w_graph.obj_asleep.float()).abs().max().item())
    assert cg_diff_x == 0.0 and cg_diff_v == 0.0 and cg_diff_s == 0.0, (
        f'CUDAGraph parity mismatch: dx={cg_diff_x}, dv={cg_diff_v}, ds={cg_diff_s}'
    )
    assert bool(w_graph.obj_asleep.all().item())

    # Part D: Live RTX 5060 Throughput Speedup (B=512, 24 settled objects, sleep=True vs sleep=False)
    B_bench = 512
    w_awake = _build_24(batch=B_bench, sleep=False, cuda_graph=True)
    w_sleep = _build_24(batch=B_bench, sleep=True, cuda_graph=True)
    # Settle both scenes for 1.0 s (200 steps) so sleep scene is asleep
    w_awake.step(steps=200)
    w_sleep.step(steps=200)
    torch.cuda.synchronize()
    assert bool(w_sleep.obj_asleep.all().item())

    # Warmup captured graph
    w_awake.step(steps=10)
    w_sleep.step(steps=10)
    torch.cuda.synchronize()

    n_bench_steps = 200
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(n_bench_steps // 10):
        w_awake.step(steps=10)
    ev1.record()
    torch.cuda.synchronize()
    ms_awake = ev0.elapsed_time(ev1)

    ev0.record()
    for _ in range(n_bench_steps // 10):
        w_sleep.step(steps=10)
    ev1.record()
    torch.cuda.synchronize()
    ms_sleep = ev0.elapsed_time(ev1)

    rate_awake = (B_bench * n_bench_steps) / (ms_awake * 1e-3)
    rate_sleep = (B_bench * n_bench_steps) / (ms_sleep * 1e-3)
    speedup = ms_awake / max(ms_sleep, 1e-6)
    print(
        f'\n[Test 7 24-Obj SAP+Sleep B={B_bench}] CUDAGraph parity=0.0 | '
        f'awake={rate_awake:,.0f} env-steps/s ({ms_awake:.1f}ms) | '
        f'asleep={rate_sleep:,.0f} env-steps/s ({ms_sleep:.1f}ms) | speedup={speedup:.2f}x'
    )
    assert speedup > 2.0, f'Expected > 2.0x island-sleeping speedup on 24 settled objects, got {speedup:.2f}x'
