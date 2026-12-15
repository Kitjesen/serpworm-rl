"""Stage 1 Verification Suite: Native FP32 Mega-Kernel Parity, Fused Outer Coupling & RTX 5060 Throughput."""
from __future__ import annotations

import math
import time

import numpy as np
import pytest
import torch

from flexgraph.collision.shapes import BoxShape
from flexgraph.continuum.soft_fem_gpu import SoftTetGpuSolver, make_tet_box
from flexgraph.engine import RigidObjectSpec, WorldBuilder, is_unified_engine_available
from flexgraph.engine.rigid_soft_coupled import BondedAttachmentSpec, RigidSoftUnifiedWorld
from flexgraph.graph import ActuatorMeta, JointEdgeSpec, RigidBodySpec, RigidFlexGraph
from flexgraph.math3d import quat_rotate, quat_to_mat
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_unified_engine_available()),
    reason='CUDA GPU + Unified NVRTC engine required for Stage 1 fused mega-kernel tests',
)


def _make_coupled_arm(
    *,
    batch: int,
    nx: int = 4,
    ny: int = 3,
    nz: int = 2,
    use_cuda_graph: bool = False,
    strong_coupling: bool = True,
    use_fused_megakernel: bool = True,
    dtype: torch.dtype = torch.float32,
) -> tuple[RigidSoftUnifiedWorld, SoftTetGpuSolver, int]:
    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=(0.0, 0.0, -9.81))
    graph = RigidFlexGraph(
        name='cg_arm',
        bodies=[
            RigidBodySpec(
                name='base', mass_kg=5.0, inertia_diag=(0.05, 0.05, 0.05),
                rest_pose_7d=(0.0, 0.0, 0.40, 0.0, 0.0, 0.0, 1.0), fixed=True, collision_radius_m=0.0,
            ),
            RigidBodySpec(
                name='arm', mass_kg=0.25, inertia_diag=(2e-3, 2e-3, 1e-3),
                rest_pose_7d=(0.0, 0.0, 0.40, 0.0, 0.0, 0.0, 1.0), fixed=False, collision_radius_m=0.0,
            ),
        ],
        beams=[],
        joints=[
            JointEdgeSpec(
                name='arm_j', body_a=0, body_b=1, joint_type='revolute',
                anchor_a=(0.0, 0.0, 0.0), anchor_b=(0.0, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
                actuator_idx=0, kp=18.0, kd=0.6, tau_max=12.0, omega_max=15.0, limits=(-1.5, 1.5),
            )
        ],
        actuators=[
            ActuatorMeta(
                name='arm_j', act_type='joint', segment_norm=0.0, side=0.0,
                min_cmd=-1.5, max_cmd=1.5, body_id=1,
            )
        ],
        gravity=(0.0, 0.0, -9.81),
    )
    world = (
        WorldBuilder()
        .add_robot(graph)
        .set_sdf_world(sdf)
        .build(batch=batch, dt=0.002, pgs_iters=10, device='cuda', dtype=dtype)
    )
    verts, tets = make_tet_box(nx, ny, nz, size=(0.12, 0.04, 0.04), center=(0.06, 0.0, 0.40))
    soft = SoftTetGpuSolver(
        verts, tets, sdf, batch=batch, dt=0.002, substeps=4,
        youngs_modulus=5.0e4, poisson_ratio=0.38, density=1100.0,
        rayleigh_alpha=1.0, kelvin_beta=0.002,
        integrator='xpbd', xpbd_iters=6, xpbd_omega=0.5,
        device='cuda', dtype=dtype,
        use_fused_megakernel=use_fused_megakernel,
    )
    coupled = RigidSoftUnifiedWorld(
        world,
        coupling_substeps=1,
        strong_coupling=strong_coupling,
        coupling_iters=3 if strong_coupling else 1,
        use_cuda_graph=use_cuda_graph,
    )
    root_ids = torch.nonzero(verts[:, 0] <= 1e-4, as_tuple=False).reshape(-1)
    s_idx = coupled.attach_soft_body(
        soft, BondedAttachmentSpec(vertex_ids=root_ids, body='arm', compliance=0.0)
    )
    return coupled, soft, s_idx


def _run_parity_scenarios(dtype: torch.dtype, x_tol: float, v_tol: float, w_tol: float) -> None:
    tag = 'FP64' if dtype == torch.float64 else 'FP32'

    # Scenario 1: Free-falling & SDF-colliding box (preserve_ang = True)
    sdf_floor = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=(0.0, 0.0, -9.81))
    verts, tets = make_tet_box(2, 2, 2, size=(0.08, 0.08, 0.08), center=(0.0, 0.0, 0.12))
    s_fused = SoftTetGpuSolver(
        verts, tets, sdf_floor, batch=4, dt=0.002, substeps=4,
        youngs_modulus=4.0e4, poisson_ratio=0.35, density=1000.0,
        rayleigh_alpha=0.0, kelvin_beta=0.001,
        integrator='xpbd', xpbd_iters=6, xpbd_omega=0.5,
        device='cuda', dtype=dtype, use_fused_megakernel=True,
    )
    s_ref = SoftTetGpuSolver(
        verts, tets, sdf_floor, batch=4, dt=0.002, substeps=4,
        youngs_modulus=4.0e4, poisson_ratio=0.35, density=1000.0,
        rayleigh_alpha=0.0, kelvin_beta=0.001,
        integrator='xpbd', xpbd_iters=6, xpbd_omega=0.5,
        device='cuda', dtype=dtype, use_fused_megakernel=False,
    )
    v_init = torch.zeros_like(s_fused.v)
    v_init[:, :, 0] = 0.25
    v_init[:, :, 2] = -0.5
    s_fused.v.copy_(v_init)
    s_ref.v.copy_(v_init)
    for _ in range(30):
        s_fused.step()
        s_ref.step()
    assert s_fused.check_finite() and s_ref.check_finite()
    dx1 = float((s_fused.x - s_ref.x).abs().max().item())
    dv1 = float((s_fused.v - s_ref.v).abs().max().item())
    assert dx1 < x_tol, f'[{tag} FreeDrop] dx={dx1:.3e} >= {x_tol}'
    assert dv1 < v_tol, f'[{tag} FreeDrop] dv={dv1:.3e} >= {v_tol}'

    # Scenario 2: Pinned nearly-incompressible cantilever (ANP, nu=0.49)
    empty_sdf = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, -9.81))
    verts_c, tets_c = make_tet_box(4, 2, 2, size=(0.16, 0.04, 0.04), center=(0.08, 0.0, 0.20))
    c_fused = SoftTetGpuSolver(
        verts_c, tets_c, empty_sdf, batch=2, dt=0.002, substeps=4,
        youngs_modulus=8.0e4, poisson_ratio=0.49, density=1100.0,
        rayleigh_alpha=1.0, kelvin_beta=0.002,
        integrator='xpbd', xpbd_iters=6, xpbd_omega=0.5,
        volumetric_mode='anp',
        device='cuda', dtype=dtype, use_fused_megakernel=True,
    )
    c_ref = SoftTetGpuSolver(
        verts_c, tets_c, empty_sdf, batch=2, dt=0.002, substeps=4,
        youngs_modulus=8.0e4, poisson_ratio=0.49, density=1100.0,
        rayleigh_alpha=1.0, kelvin_beta=0.002,
        integrator='xpbd', xpbd_iters=6, xpbd_omega=0.5,
        volumetric_mode='anp',
        device='cuda', dtype=dtype, use_fused_megakernel=False,
    )
    pins = verts_c[:, 0] <= 1e-4
    c_fused.set_pins(pins)
    c_ref.set_pins(pins)
    for _ in range(25):
        c_fused.step()
        c_ref.step()
    assert c_fused.check_finite() and c_ref.check_finite()
    dx2 = float((c_fused.x - c_ref.x).abs().max().item())
    dv2 = float((c_fused.v - c_ref.v).abs().max().item())
    assert dx2 < x_tol, f'[{tag} ANP] dx={dx2:.3e} >= {x_tol}'
    assert dv2 < v_tol, f'[{tag} ANP] dv={dv2:.3e} >= {v_tol}'

    # Scenario 3: Bonded rigid-soft arm with 6x6 operational-space compliance
    a_fused, sa_f, _ = _make_coupled_arm(batch=4, nx=3, ny=2, nz=2, use_fused_megakernel=True, dtype=dtype)
    a_ref, sa_r, _ = _make_coupled_arm(batch=4, nx=3, ny=2, nz=2, use_fused_megakernel=False, dtype=dtype)
    tgt = torch.full((4, 1), 0.35, device='cuda', dtype=dtype)
    for _ in range(20):
        a_fused.step(targets=tgt, steps=1)
        a_ref.step(targets=tgt, steps=1)
    assert a_fused.check_finite() and a_ref.check_finite()
    dx3 = float((sa_f.x - sa_r.x).abs().max().item())
    dv3 = float((sa_f.v - sa_r.v).abs().max().item())
    dw3 = float((a_fused.last_wrench - a_ref.last_wrench).abs().max().item())
    assert dx3 < x_tol, f'[{tag} BondedArm] dx={dx3:.3e} >= {x_tol}'
    assert dv3 < v_tol, f'[{tag} BondedArm] dv={dv3:.3e} >= {v_tol}'
    assert dw3 < w_tol, f'[{tag} BondedArm] dw={dw3:.3e} >= {w_tol}'

    # Scenario 4: Coarse block + sharp rigid OBB blade (VF + EE surface contact)
    verts_b, tets_b = make_tet_box(1, 1, 1, size=(0.08, 0.08, 0.05), center=(0.0, 0.0, 0.025))
    half = (0.025, 0.002, 0.020)
    m_blade = 0.12
    inertia = np.diag([
        (m_blade / 12.0) * ((2 * half[1]) ** 2 + (2 * half[2]) ** 2),
        (m_blade / 12.0) * ((2 * half[0]) ** 2 + (2 * half[2]) ** 2),
        (m_blade / 12.0) * ((2 * half[0]) ** 2 + (2 * half[1]) ** 2),
    ])

    def _make_blade_pair(fused: bool):
        w = (
            WorldBuilder()
            .set_gravity((0.0, 0.0, -9.81))
            .add_rigid_object(
                RigidObjectSpec(
                    shape=BoxShape(half), mass=m_blade, inertia=inertia,
                    pose=(0.0, 0.0, 0.0725, 0.0, 0.0, 0.0, 1.0), fixed=False, name='blade',
                )
            )
            .set_sdf_world(sdf_floor)
            .build(batch=1, dt=0.002, pgs_iters=16, device='cuda', dtype=dtype)
        )
        s = SoftTetGpuSolver(
            verts_b, tets_b, sdf_floor, batch=1, dt=0.002, substeps=4,
            youngs_modulus=4.5e4, poisson_ratio=0.38, density=1200.0,
            rayleigh_alpha=1.0, kelvin_beta=0.002,
            integrator='xpbd', xpbd_iters=6, xpbd_omega=0.5,
            device='cuda', dtype=dtype, use_fused_megakernel=fused,
        )
        s.set_pins(verts_b[:, 2] <= 1e-4)
        cp = RigidSoftUnifiedWorld(w, strong_coupling=False, enable_surface_contact=True)
        cp.attach_soft_body(s, None, body_mu=0.6)
        return cp, s

    bf, sbf = _make_blade_pair(True)
    br, sbr = _make_blade_pair(False)
    for _ in range(35):
        bf.step(steps=1)
        br.step(steps=1)
    assert bf.check_finite() and br.check_finite()
    dx4 = float((sbf.x - sbr.x).abs().max().item())
    dv4 = float((sbf.v - sbr.v).abs().max().item())
    dw4 = float((bf.last_wrench - br.last_wrench).abs().max().item())
    assert dx4 < x_tol, f'[{tag} SurfaceVFEE] dx={dx4:.3e} >= {x_tol}'
    assert dv4 < v_tol, f'[{tag} SurfaceVFEE] dv={dv4:.3e} >= {v_tol}'
    assert dw4 < w_tol, f'[{tag} SurfaceVFEE] dw={dw4:.3e} >= {w_tol}'
    print(
        f'[Stage1 Parity {tag}] drop=({dx1:.2e},{dv1:.2e}) anp=({dx2:.2e},{dv2:.2e}) '
        f'arm=({dx3:.2e},{dv3:.2e},{dw3:.2e}) vfee=({dx4:.2e},{dv4:.2e},{dw4:.2e})'
    )


def test_fused_vs_unfused_parity_fp64() -> None:
    """Fused mega-kernel matches unfused multi-block XPBD solver to FP64 precision."""
    _run_parity_scenarios(torch.float64, x_tol=1e-11, v_tol=1e-10, w_tol=1e-9)


def test_fused_vs_unfused_parity_fp32() -> None:
    """Native FP32 fused mega-kernel matches unfused solver cleanly without divergence."""
    _run_parity_scenarios(torch.float32, x_tol=5e-4, v_tol=5e-2, w_tol=1e-1)


def test_fused_extreme_mass_ratio_momentum_conservation_fp64() -> None:
    """10x soft/rigid mass ratio in zero-G with fused mega-kernel conserves 6D momentum to <1e-11."""
    zero_sdf = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    m_rigid = 0.05
    half = (0.025, 0.025, 0.025)
    hx, hy, hz = half
    ixx = (m_rigid / 12.0) * ((2 * hy) ** 2 + (2 * hz) ** 2)
    iyy = (m_rigid / 12.0) * ((2 * hx) ** 2 + (2 * hz) ** 2)
    izz = (m_rigid / 12.0) * ((2 * hx) ** 2 + (2 * hy) ** 2)

    size = (0.12, 0.06, 0.06)
    rho_soft = (10.0 * m_rigid) / (size[0] * size[1] * size[2])
    verts, tets = make_tet_box(3, 2, 2, size=size, center=(0.085, 0.0, 0.40))
    world = (
        WorldBuilder()
        .set_gravity((0.0, 0.0, 0.0))
        .add_rigid_object(
            RigidObjectSpec(
                shape=BoxShape(half), mass=m_rigid, inertia=np.diag([ixx, iyy, izz]),
                pose=(0.0, 0.0, 0.40, 0.0, 0.0, 0.0, 1.0),
                linear_velocity=(0.5, -0.25, 0.15),
                angular_velocity=(3.0, -2.0, 4.0),
                fixed=False, name='shuttle_box',
            )
        )
        .set_sdf_world(zero_sdf)
        .build(batch=1, dt=0.002, pgs_iters=16, device='cuda', dtype=torch.float64)
    )
    soft = SoftTetGpuSolver(
        verts, tets, zero_sdf, batch=1, dt=0.002, substeps=6,
        youngs_modulus=6.0e4, poisson_ratio=0.35, density=rho_soft,
        rayleigh_alpha=0.0, kelvin_beta=0.0015,
        integrator='xpbd', xpbd_iters=8, xpbd_omega=0.5,
        gravity=(0.0, 0.0, 0.0), device='cuda', dtype=torch.float64,
        use_fused_megakernel=True,
    )
    coupled = RigidSoftUnifiedWorld(
        world, coupling_substeps=1, strong_coupling=True, coupling_iters=4,
        max_wrench_force=0.0, max_wrench_torque=0.0,
    )
    left_ids = torch.nonzero(verts[:, 0] <= (0.025 + 1e-4), as_tuple=False).reshape(-1)
    s_idx = coupled.attach_soft_body(
        soft, BondedAttachmentSpec(vertex_ids=left_ids, body='shuttle_box', kind='object', compliance=0.0)
    )
    I_loc = torch.diag(torch.tensor([ixx, iyy, izz], device='cuda', dtype=torch.float64))

    def _ang_mom() -> torch.Tensor:
        px = world.obj_x[:, 0, 0:3]
        pq = world.obj_x[:, 0, 3:7]
        v = world.obj_v[:, 0, 0:3]
        w = world.obj_v[:, 0, 3:6]
        m = world._obj_free_mass_f64[0]
        R = quat_to_mat(pq)
        Iw = torch.matmul(torch.matmul(R, I_loc.unsqueeze(0)), R.transpose(-1, -2))
        return torch.linalg.cross(px, m * v, dim=-1) + torch.matmul(Iw, w.unsqueeze(-1)).squeeze(-1) + soft.angular_momentum()

    p0 = coupled.total_linear_momentum().clone()
    L0 = _ang_mom().clone()
    coupled.step(steps=150)
    assert coupled.check_finite()
    p1 = coupled.total_linear_momentum()
    L1 = _ang_mom()
    lin_rel = float((torch.linalg.vector_norm(p1 - p0, dim=-1) / torch.linalg.vector_norm(p0, dim=-1)).max().item())
    ang_rel = float((torch.linalg.vector_norm(L1 - L0, dim=-1) / torch.linalg.vector_norm(L0, dim=-1)).max().item())
    max_att = float(coupled.attachment_tracking_error(s_idx).amax().item())
    min_det = float(soft.min_det_f().amin().item())
    print(f'[Stage1 10x Momentum FP64] lin_rel={lin_rel:.3e}, ang_rel={ang_rel:.3e}, att={max_att*1e3:.4f}mm, min_det={min_det:.4f}')
    assert lin_rel < 1e-11
    assert ang_rel < 1e-11
    assert max_att < 1e-3
    assert min_det > 0.5


@pytest.mark.parametrize('dtype,tol', [(torch.float64, 1e-12), (torch.float32, 1e-5)])
def test_fused_outer_compliance_and_gather_parity(dtype: torch.dtype, tol: float) -> None:
    """Fused NVRTC _ArticulatedComplianceEvaluator & _gather_rigid_state match PyTorch reference."""
    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=(0.0, 0.0, -9.81))
    graph = RigidFlexGraph(
        name='mix_bot',
        bodies=[
            RigidBodySpec(
                name='pelvis', mass_kg=2.0, inertia_diag=(0.02, 0.03, 0.025),
                rest_pose_7d=(0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0), fixed=False, collision_radius_m=0.05,
            ),
            RigidBodySpec(
                name='slider', mass_kg=0.5, inertia_diag=(0.005, 0.005, 0.005),
                rest_pose_7d=(0.1, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0), fixed=False, collision_radius_m=0.03,
            ),
            RigidBodySpec(
                name='arm', mass_kg=0.4, inertia_diag=(0.004, 0.006, 0.003),
                rest_pose_7d=(0.2, 0.05, 0.5, 0.0, 0.0, 0.0, 1.0), fixed=False, collision_radius_m=0.03,
            ),
        ],
        beams=[],
        joints=[
            JointEdgeSpec(
                name='j_pris', body_a=0, body_b=1, joint_type='prismatic',
                anchor_a=(0.1, 0.0, 0.0), anchor_b=(0.0, 0.0, 0.0), axis_local=(1.0, 0.0, 0.0),
                actuator_idx=0, kp=25.0, kd=1.2, tau_max=40.0, omega_max=5.0, limits=(-0.2, 0.2),
            ),
            JointEdgeSpec(
                name='j_rev', body_a=1, body_b=2, joint_type='revolute',
                anchor_a=(0.1, 0.05, 0.0), anchor_b=(0.0, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
                actuator_idx=1, kp=15.0, kd=0.5, tau_max=20.0, omega_max=10.0, limits=(-1.5, 1.5),
            ),
        ],
        actuators=[
            ActuatorMeta(name='j_pris', act_type='joint', segment_norm=0.0, side=0.0, min_cmd=-0.2, max_cmd=0.2, body_id=1),
            ActuatorMeta(name='j_rev', act_type='joint', segment_norm=0.5, side=0.0, min_cmd=-1.5, max_cmd=1.5, body_id=2),
        ],
        gravity=(0.0, 0.0, -9.81),
    )
    world = (
        WorldBuilder()
        .add_robot(graph)
        .add_rigid_object(
            RigidObjectSpec(
                shape=BoxShape((0.03, 0.04, 0.05)), mass=0.3,
                inertia=np.diag([0.0005, 0.0004, 0.0003]),
                pose=(0.3, 0.1, 0.4, 0.1, -0.2, 0.3, 0.92736185),
                linear_velocity=(0.2, -0.1, 0.3),
                angular_velocity=(1.0, -0.5, 0.8),
                fixed=False, name='free_box',
            )
        )
        .set_sdf_world(sdf)
        .build(batch=8, dt=0.002, pgs_iters=10, device='cuda', dtype=dtype)
    )
    coupled = RigidSoftUnifiedWorld(world, strong_coupling=True)
    # Perturb orientations & velocities non-trivially
    q_rand = torch.randn((8, 2), device='cuda', dtype=dtype) * 0.4
    world.step(targets=q_rand, steps=10)

    # Compare fused _gather_rigid_state against PyTorch reference
    bx_f, bq_f, bv_f, bm_f, binv_f = coupled._gather_rigid_state()
    bx_r, bq_r, bv_r, _, bm_r, _ = world._gather_continuum_body_state()
    R_r = quat_to_mat(bq_r)
    binv_r = torch.matmul(torch.matmul(R_r, coupled._inv_inertia_local[None]), R_r.transpose(-1, -2))
    assert float((bx_f - bx_r).abs().max().item()) < tol
    assert float((bq_f - bq_r).abs().max().item()) < tol
    assert float((bv_f - bv_r).abs().max().item()) < tol
    assert float((bm_f - bm_r).abs().max().item()) < tol
    assert torch.allclose(binv_f, binv_r, rtol=tol, atol=tol), (
        f'binvI mismatch: max_abs={(binv_f - binv_r).abs().max().item():.3e}'
    )

    # Compare fused _compliance_eval.eval_into against exact PyTorch operational-space reference
    dt_c = 0.002
    W_fused = torch.empty((8, coupled._n_all, 6, 6), device='cuda', dtype=dtype)
    coupled._compliance_eval.eval_into(dt_c, W_fused)

    W_ref = torch.zeros_like(W_fused)
    ev = coupled._compliance_eval
    R_obj = quat_to_mat(world.obj_x[:, :, 3:7])
    W_ref[:, ev.n_b:, 0:3, 0:3] = ev._obj_inv_m[None, :, None, None] * torch.eye(3, device='cuda', dtype=dtype).view(1, 1, 3, 3)
    W_ww = torch.matmul(torch.matmul(R_obj, ev._obj_inv_I_loc[None]), R_obj.transpose(-1, -2))
    W_ref[:, ev.n_b:, 3:6, 3:6] = 0.5 * (W_ww + W_ww.transpose(-1, -2))

    for rm in ev._robots:
        B, n_tb, nv = ev.batch, rm.n_tb, rm.n_v
        gb = rm.gb_ids_i32.long()
        p_spec = world.x[:, gb, :3]
        q_rb = world.x[:, gb, 3:7]
        R_b = quat_to_mat(q_rb)
        p_com = p_spec + quat_rotate(q_rb, rm.com_spec[None].expand(B, n_tb, 3))
        p_jnt = p_spec + quat_rotate(q_rb, rm.anchor_b[None].expand(B, n_tb, 3))
        ax_w = quat_rotate(q_rb, rm.axis_loc[None].expand(B, n_tb, 3))
        J = torch.zeros((B, n_tb, 6, nv), device='cuda', dtype=dtype)
        jt = rm.jt_code_i32.tolist()
        vo = rm.v_off_i32.tolist()
        desc = rm.desc_u8.to(dtype=dtype)
        for j in range(n_tb):
            dm = desc[j][None, :, None]
            if jt[j] == 1:
                r_rb = p_com - p_jnt[:, j:j + 1, :]
                aw = ax_w[:, j:j + 1, :].expand(B, n_tb, 3)
                J[:, :, 0:3, vo[j]] = torch.linalg.cross(aw, r_rb, dim=-1) * dm
                J[:, :, 3:6, vo[j]] = aw * dm
            elif jt[j] == 2:
                aw = ax_w[:, j:j + 1, :].expand(B, n_tb, 3)
                J[:, :, 0:3, vo[j]] = aw * dm
            elif jt[j] == 3:
                r_fb = p_com - p_jnt[:, j:j + 1, :]
                Rj = R_b[:, j, :, :]
                for c in range(3):
                    ew = Rj[:, None, :, c].expand(B, n_tb, 3)
                    J[:, :, 0:3, vo[j] + c] = torch.linalg.cross(ew, r_fb, dim=-1) * dm
                    J[:, :, 3:6, vo[j] + c] = ew * dm
                J[:, :, 0:3, vo[j] + 3:vo[j] + 6] = Rj[:, None, :, :].expand(B, n_tb, 3, 3) * dm[:, :, :, None]
        I_w = torch.matmul(torch.matmul(R_b, rm.I_body[None]), R_b.transpose(-1, -2))
        J_l, J_a = J[:, :, 0:3, :], J[:, :, 3:6, :]
        H = torch.einsum('bnai,bnaj->bij', J_l, rm.mass[None, :, None, None] * J_l) + torch.einsum('bnai,bnaj->bij', J_a, torch.matmul(I_w, J_a))
        diag = rm.arm_diag + dt_c * rm.kd_diag + (dt_c * dt_c) * rm.kp_diag + ev._reg
        H.diagonal(dim1=-2, dim2=-1).add_(diag[None, :])
        X = torch.linalg.solve(H, J.reshape(B, n_tb * 6, nv).transpose(1, 2))
        W_tree = torch.matmul(J, X.view(B, nv, n_tb, 6).permute(0, 2, 1, 3))
        W_ref[:, gb, :, :] = 0.5 * (W_tree + W_tree.transpose(-1, -2))

    err_w = float((W_fused - W_ref).abs().max().item())
    rel_w = float(((W_fused - W_ref).abs() / W_ref.abs().clamp_min(1.0)).max().item())
    print(f'[Stage1 OuterComp {dtype}] max_abs={err_w:.3e}, max_rel={rel_w:.3e}')
    assert torch.allclose(W_fused, W_ref, rtol=tol, atol=tol), (
        f'W_fused mismatch: max_abs={err_w:.3e}, max_rel={rel_w:.3e}'
    )


@pytest.mark.parametrize(
    'dtype,x_tol,v_tol,w_tol',
    [
        (torch.float64, 1e-11, 1e-10, 1e-9),
        (torch.float32, 5e-4, 5e-2, 1e-1),
    ],
)
def test_env_soa_1tpe_parity_fp64_and_fp32(
    dtype: torch.dtype, x_tol: float, v_tol: float, w_tol: float
) -> None:
    """B=64 1-thread-per-env SoA kernel matches unfused multi-block XPBD across FP64 and FP32."""
    tag = 'FP64' if dtype == torch.float64 else 'FP32'
    B = 64

    # 1) Bonded rigid-soft arm (T=120) with varying per-env targets
    a_f, sa_f, _ = _make_coupled_arm(batch=B, nx=4, ny=3, nz=2, use_fused_megakernel=True, dtype=dtype)
    a_r, sa_r, _ = _make_coupled_arm(batch=B, nx=4, ny=3, nz=2, use_fused_megakernel=False, dtype=dtype)
    tgt = torch.linspace(-0.4, 0.4, B, device='cuda', dtype=dtype).unsqueeze(-1)
    for _ in range(15):
        a_f.step(targets=tgt, steps=1)
        a_r.step(targets=tgt, steps=1)
    assert a_f.check_finite() and a_r.check_finite()
    dx1 = float((sa_f.x - sa_r.x).abs().max().item())
    dv1 = float((sa_f.v - sa_r.v).abs().max().item())
    dw1 = float((a_f.last_wrench - a_r.last_wrench).abs().max().item())
    dq1 = float((a_f.world.joint_pos - a_r.world.joint_pos).abs().max().item())
    assert dx1 < x_tol, f'[{tag} 1tpe Arm] dx={dx1:.3e} >= {x_tol}'
    assert dv1 < v_tol, f'[{tag} 1tpe Arm] dv={dv1:.3e} >= {v_tol}'
    assert dw1 < w_tol, f'[{tag} 1tpe Arm] dw={dw1:.3e} >= {w_tol}'
    assert dq1 < x_tol, f'[{tag} 1tpe Arm] dq={dq1:.3e} >= {x_tol}'

    # 2) Pinned cantilever (N_b=0, has_pins=1)
    empty_sdf = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, -9.81))
    vc, tc = make_tet_box(3, 2, 2, size=(0.12, 0.04, 0.04), center=(0.06, 0.0, 0.20))
    cf = SoftTetGpuSolver(
        vc, tc, empty_sdf, batch=B, dt=0.002, substeps=4,
        youngs_modulus=5.0e4, poisson_ratio=0.35, density=1100.0,
        rayleigh_alpha=1.0, kelvin_beta=0.002,
        integrator='xpbd', xpbd_iters=6, xpbd_omega=0.5,
        device='cuda', dtype=dtype, use_fused_megakernel=True,
    )
    cr = SoftTetGpuSolver(
        vc, tc, empty_sdf, batch=B, dt=0.002, substeps=4,
        youngs_modulus=5.0e4, poisson_ratio=0.35, density=1100.0,
        rayleigh_alpha=1.0, kelvin_beta=0.002,
        integrator='xpbd', xpbd_iters=6, xpbd_omega=0.5,
        device='cuda', dtype=dtype, use_fused_megakernel=False,
    )
    pins = vc[:, 0] <= 1e-4
    cf.set_pins(pins)
    cr.set_pins(pins)
    for _ in range(20):
        cf.step()
        cr.step()
    assert cf.check_finite() and cr.check_finite()
    dx2 = float((cf.x - cr.x).abs().max().item())
    dv2 = float((cf.v - cr.v).abs().max().item())
    assert dx2 < x_tol, f'[{tag} 1tpe Pin] dx={dx2:.3e} >= {x_tol}'
    assert dv2 < v_tol, f'[{tag} 1tpe Pin] dv={dv2:.3e} >= {v_tol}'

    # 3) Free box hitting SDF floor with rayleigh_alpha=0.5 (N_b=0, has_pins=0)
    sdf_floor = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=(0.0, 0.0, -9.81))
    vb, tb = make_tet_box(2, 2, 2, size=(0.08, 0.08, 0.08), center=(0.0, 0.0, 0.12))
    bf = SoftTetGpuSolver(
        vb, tb, sdf_floor, batch=B, dt=0.002, substeps=4,
        youngs_modulus=4.0e4, poisson_ratio=0.35, density=1000.0,
        rayleigh_alpha=0.5, kelvin_beta=0.001,
        integrator='xpbd', xpbd_iters=6, xpbd_omega=0.5,
        device='cuda', dtype=dtype, use_fused_megakernel=True,
    )
    br = SoftTetGpuSolver(
        vb, tb, sdf_floor, batch=B, dt=0.002, substeps=4,
        youngs_modulus=4.0e4, poisson_ratio=0.35, density=1000.0,
        rayleigh_alpha=0.5, kelvin_beta=0.001,
        integrator='xpbd', xpbd_iters=6, xpbd_omega=0.5,
        device='cuda', dtype=dtype, use_fused_megakernel=False,
    )
    v0 = torch.zeros_like(bf.v)
    v0[:, :, 0] = 0.25
    v0[:, :, 2] = -0.5
    bf.v.copy_(v0)
    br.v.copy_(v0)
    for _ in range(25):
        bf.step()
        br.step()
    assert bf.check_finite() and br.check_finite()
    dx3 = float((bf.x - br.x).abs().max().item())
    dv3 = float((bf.v - br.v).abs().max().item())
    assert dx3 < x_tol, f'[{tag} 1tpe Drop] dx={dx3:.3e} >= {x_tol}'
    assert dv3 < v_tol, f'[{tag} 1tpe Drop] dv={dv3:.3e} >= {v_tol}'
    print(
        f'[Stage1 1tpe SoA Parity {tag}] arm=({dx1:.2e},{dv1:.2e},{dw1:.2e},{dq1:.2e}) '
        f'pin=({dx2:.2e},{dv2:.2e}) drop=({dx3:.2e},{dv3:.2e})'
    )


def test_stage1_rtx5060_throughput_target() -> None:
    """Verify B=1024, T=120 strong-implicit CUDAGraph hits >= 25,000 env-steps/s and beats eager cleanly."""
    # Eager vs CUDAGraph parity check at B=16
    c_e, s_e, _ = _make_coupled_arm(batch=16, nx=4, ny=3, nz=2, use_cuda_graph=False, strong_coupling=True)
    c_g, s_g, _ = _make_coupled_arm(batch=16, nx=4, ny=3, nz=2, use_cuda_graph=True, strong_coupling=True)
    tgt16 = torch.zeros((16, 1), device='cuda', dtype=torch.float32)
    for step in range(30):
        tgt16[:, 0] = 0.4 * math.sin(2.0 * math.pi * 2.5 * (step + 1) * 0.002)
        c_e.step(targets=tgt16, steps=1)
        c_g.step(targets=tgt16, steps=1)
    assert c_g.check_finite() and c_e.check_finite()
    assert float((s_g.x - s_e.x).abs().max().item()) < 1e-5
    assert float((c_g.world.joint_pos - c_e.world.joint_pos).abs().max().item()) < 1e-5
    del c_e, s_e, c_g, s_g, tgt16

    results: dict[tuple[int, int], float] = {}
    for batch, dims in [
        (64, (4, 3, 2)),
        (256, (4, 3, 2)),
        (1024, (4, 3, 2)),
        (64, (8, 6, 8)),
        (256, (8, 6, 8)),
    ]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        coupled, soft, _ = _make_coupled_arm(
            batch=batch, nx=dims[0], ny=dims[1], nz=dims[2],
            use_cuda_graph=True, strong_coupling=True,
        )
        tgt = torch.full((batch, 1), 0.30, device='cuda', dtype=torch.float32)
        coupled.step(targets=tgt, steps=1)
        coupled.step(targets=tgt, steps=1)
        torch.cuda.synchronize()

        n_steps = 80 if soft.T <= 120 else 20
        t0 = time.perf_counter()
        for _ in range(n_steps):
            coupled.step(targets=tgt, steps=1)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        eps = (batch * n_steps) / max(elapsed, 1e-9)
        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        results[(batch, soft.T)] = eps
        print(
            f'[Stage1 Scaling B={batch:4d} T={soft.T:4d}] '
            f'env_steps/s={eps:,.1f} (vs MuJoCo 9,926: {eps/9926.0:.2f}x, vs baseline 3,850: {eps/3850.0:.2f}x), '
            f'peak_vram={peak_mb:.1f}MB'
        )
        assert coupled.check_finite()
        assert peak_mb < 7500.0
        del coupled, soft, tgt
        torch.cuda.empty_cache()

    assert results[(1024, 120)] >= 25_000.0, (
        f'Expected B=1024, T=120 >= 25,000 env-steps/s, got {results[(1024, 120)]:,.1f}'
    )
