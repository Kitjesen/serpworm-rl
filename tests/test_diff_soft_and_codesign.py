"""GPU Verification Suite for Differentiable SoftTet FEM, Rigid-Soft Co-Design,
and Unified Coupled Rigid-Soft Robotics (`DiffSoftTetGpuSolver`,
`SoftRigidCoDesignOptimizer`, `RigidSoftUnifiedWorld`,
`RigidSoftPadGripperTask`, `RigidSkeletonSoftTailTask`).
"""
from __future__ import annotations

import math

import pytest
import torch

from flexgraph.collision.shapes import BoxShape
from flexgraph.continuum.diff_soft_gpu import (
    DiffSoftTetGpuSolver,
    SoftRigidCoDesignOptimizer,
    SoftRigidCoDesignResult,
    is_diff_soft_available,
)
from flexgraph.continuum.soft_fem_gpu import SoftTetGpuSolver, make_tet_box
from flexgraph.engine import RigidObjectSpec, WorldBuilder, is_unified_engine_available
from flexgraph.engine.deformable_tasks import DeformableRenderState
from flexgraph.engine.rigid_soft_coupled import (
    BondedAttachmentSpec,
    RigidSkeletonSoftTailCfg,
    RigidSkeletonSoftTailTask,
    RigidSoftPadGripperCfg,
    RigidSoftPadGripperTask,
    RigidSoftUnifiedWorld,
)
from flexgraph.graph import ActuatorMeta, JointEdgeSpec, RigidBodySpec, RigidFlexGraph
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_diff_soft_available() and is_unified_engine_available()),
    reason='CUDA GPU + NVRTC runtime required for differentiable soft FEM & coupled rigid-soft tests',
)


def _assert_grad_parity(
    name: str,
    ana: torch.Tensor,
    fd: torch.Tensor,
    *,
    min_cos: float = 0.9999,
    max_rel_tol: float = 1e-4,
) -> None:
    """Assert exact cosine similarity & relative error parity between analytical VJP and central FD."""
    a = ana.detach().reshape(-1).to(dtype=torch.float64)
    f = fd.detach().reshape(-1).to(dtype=torch.float64)
    assert torch.isfinite(a).all(), f'{name}: non-finite analytical gradient'
    assert torch.isfinite(f).all(), f'{name}: non-finite FD gradient'

    an = float(torch.linalg.vector_norm(a).item())
    fn = float(torch.linalg.vector_norm(f).item())
    assert an > 1e-10 and fn > 1e-10, f'{name}: unexpectedly zero gradient norms ana={an}, fd={fn}'

    cos = float(torch.dot(a, f).item() / (an * fn))
    scale = max(float(f.abs().max().item()), 1e-12)
    mask = f.abs() > (1e-6 * scale)
    if bool(mask.any().item()):
        rel = float(((a[mask] - f[mask]).abs() / f[mask].abs().clamp_min(1e-12)).max().item())
    else:
        rel = 0.0

    assert cos > min_cos, f'{name}: cosine similarity {cos:.8f} <= {min_cos}'
    assert rel < max_rel_tol, f'{name}: max relative error {rel:.3e} >= {max_rel_tol}'


def _central_fd(
    eval_scalar_fn,
    param: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute exact elementwise central finite differences without creating an autograd graph."""
    flat = param.detach().reshape(-1).clone()
    grad_fd = torch.empty_like(flat)
    with torch.no_grad():
        for i in range(flat.numel()):
            orig = float(flat[i].item())
            flat[i] = orig + eps
            lp = float(eval_scalar_fn(flat.view_as(param)).item())
            flat[i] = orig - eps
            lm = float(eval_scalar_fn(flat.view_as(param)).item())
            flat[i] = orig
            grad_fd[i] = (lp - lm) / (2.0 * eps)
    return grad_fd.view_as(param)


# ---------------------------------------------------------------------------
# 1. Exact FP64 Analytical VJP vs Central Finite Differences
# ---------------------------------------------------------------------------
def test_diff_soft_fp64_exact_adjoint_vs_finite_diff() -> None:
    """Verify exact FP64 analytical VJP parity across Stable Neo-Hookean, Kelvin-Voigt,
    smooth curved SDF contact + friction, per-tet e_scale, ext_f, and rigid attachments.
    """
    torch.manual_seed(42)
    verts, tets = make_tet_box(1, 1, 2, size=(0.08, 0.08, 0.10), center=(0.0, 0.0, 0.036))
    world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(
                slope_x=0.10,
                slope_y=-0.05,
                wave_amp_m=0.005,
                wave_kx=12.0,
                wave_ky=10.0,
                z_offset_m=0.0,
            )
        ],
        gravity_m_s2=(0.0, 0.0, -9.81),
    )

    top_ids = torch.nonzero(verts[:, 2] >= 0.080, as_tuple=False).reshape(-1)
    assert int(top_ids.numel()) == 4
    body_ids = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    local_offs = torch.tensor(
        [
            [-0.02, -0.02, 0.015],
            [-0.02, 0.02, -0.010],
            [0.02, -0.015, 0.012],
            [0.015, 0.02, -0.018],
        ],
        dtype=torch.float64,
    )

    solver = DiffSoftTetGpuSolver(
        verts,
        tets,
        world,
        batch=1,
        dt=0.002,
        substeps=3,
        youngs_modulus=3.5e4,
        poisson_ratio=0.33,
        density=1100.0,
        rayleigh_alpha=1.2,
        kelvin_beta=0.003,
        sdf_k=6000.0,
        sdf_c=20.0,
        sdf_mu=0.65,
        sdf_smooth_eps=0.002,
        sdf_v_eps=0.08,
        vertex_radius=0.004,
        k_attach=1.2e4,
        c_attach=12.0,
        attach_vertex_ids=top_ids,
        attach_body_ids=body_ids,
        attach_local_offsets=local_offs,
        device='cuda',
        dtype=torch.float64,
    )

    B, steps, V, T, N_b = 1, 3, solver.V, solver.T, 2
    dev = solver.device

    # Stressed initial deformation (non-identity F + shear) & sliding velocity
    x_init = solver.rest_verts[None].clone()
    x_init[:, :, 0] = x_init[:, :, 0] * 1.04 + 0.06 * x_init[:, :, 2]
    x_init[:, :, 1] = x_init[:, :, 1] * 0.96 - 0.03 * x_init[:, :, 0]
    x_init[:, :, 2] = x_init[:, :, 2] * 1.03

    v_init = torch.zeros((B, V, 3), device=dev, dtype=torch.float64)
    v_init[:, :, 0] = 0.28 + 0.4 * x_init[:, :, 2]
    v_init[:, :, 1] = -0.22 + 0.3 * x_init[:, :, 0]
    v_init[:, :, 2] = -0.14 + 0.25 * x_init[:, :, 1]

    e_init = torch.linspace(0.7, 1.8, T, device=dev, dtype=torch.float64).reshape(1, T).clone()
    ext_init = 0.25 * torch.randn((B, steps, V, 3), device=dev, dtype=torch.float64)

    bx_init = torch.zeros((B, steps, N_b, 3), device=dev, dtype=torch.float64)
    for k in range(steps):
        t_frac = float(k + 1) / float(steps)
        bx_init[0, k, 0] = torch.tensor([-0.02 + 0.008 * t_frac, 0.01 - 0.004 * t_frac, 0.085 + 0.006 * t_frac])
        bx_init[0, k, 1] = torch.tensor([0.025 - 0.005 * t_frac, -0.015 + 0.007 * t_frac, 0.092 - 0.004 * t_frac])

    # Non-identity rotating quaternions (slightly unnormalized to test unit4_bwd too)
    bq_init = torch.tensor([0.05, -0.03, 0.04, 1.02], device=dev, dtype=torch.float64).reshape(1, 1, 1, 4).repeat(
        B, steps, N_b, 1
    )
    for k in range(steps):
        bq_init[0, k, 0, 2] += 0.04 * (k + 1)
        bq_init[0, k, 1, 0] -= 0.035 * (k + 1)

    w_x = torch.randn((B, steps, V, 3), device=dev, dtype=torch.float64)
    w_v = 0.25 * torch.randn((B, steps, V, 3), device=dev, dtype=torch.float64)
    w_w = 0.05 * torch.randn((B, steps, N_b, 6), device=dev, dtype=torch.float64)

    def _loss(x0_p, v0_p, e_p, ext_p, bx_p, bq_p) -> torch.Tensor:
        xt, vt, wt = solver.rollout_diff(
            x0=x0_p,
            v0=v0_p,
            e_scale=e_p,
            ext_f=ext_p,
            body_x=bx_p,
            body_q=bq_p,
            steps=steps,
        )
        return (
            torch.sum(w_x * xt)
            + torch.sum(w_v * vt)
            + torch.sum(w_w * wt)
            + 2.0 * torch.sum((xt - x0_p[:, None, :, :]) ** 2)
        )

    x0_g = x_init.clone().requires_grad_(True)
    v0_g = v_init.clone().requires_grad_(True)
    e_g = e_init.clone().requires_grad_(True)
    ext_g = ext_init.clone().requires_grad_(True)
    bx_g = bx_init.clone().requires_grad_(True)
    bq_g = bq_init.clone().requires_grad_(True)

    loss_val = _loss(x0_g, v0_g, e_g, ext_g, bx_g, bq_g)
    loss_val.backward()

    fd_x0 = _central_fd(lambda p: _loss(p, v_init, e_init, ext_init, bx_init, bq_init), x_init)
    fd_v0 = _central_fd(lambda p: _loss(x_init, p, e_init, ext_init, bx_init, bq_init), v_init)
    fd_e = _central_fd(lambda p: _loss(x_init, v_init, p, ext_init, bx_init, bq_init), e_init)
    fd_ext = _central_fd(lambda p: _loss(x_init, v_init, e_init, p, bx_init, bq_init), ext_init)
    fd_bx = _central_fd(lambda p: _loss(x_init, v_init, e_init, ext_init, p, bq_init), bx_init)
    fd_bq = _central_fd(lambda p: _loss(x_init, v_init, e_init, ext_init, bx_init, p), bq_init)

    _assert_grad_parity('x0', x0_g.grad, fd_x0)
    _assert_grad_parity('v0', v0_g.grad, fd_v0)
    _assert_grad_parity('e_scale', e_g.grad, fd_e)
    _assert_grad_parity('ext_f', ext_g.grad, fd_ext)
    _assert_grad_parity('body_x', bx_g.grad, fd_bx)
    _assert_grad_parity('body_q', bq_g.grad, fd_bq)


def test_diff_soft_fp32_batched_and_step_diff() -> None:
    """Verify FP32 NVRTC compilation, batched B=4 rollout, constant ext_f, and step_diff."""
    verts, tets = make_tet_box(2, 1, 2, size=(0.08, 0.06, 0.08), center=(0.0, 0.0, 0.06))
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    top_ids = torch.nonzero(verts[:, 2] >= 0.095, as_tuple=False).reshape(-1)
    body_ids = torch.zeros((top_ids.numel(),), dtype=torch.int32)
    offs = verts[top_ids] - torch.tensor([0.0, 0.0, 0.10], dtype=verts.dtype)

    solver32 = DiffSoftTetGpuSolver(
        verts,
        tets,
        world,
        batch=4,
        dt=0.002,
        substeps=4,
        youngs_modulus=4.0e4,
        attach_vertex_ids=top_ids,
        attach_body_ids=body_ids,
        attach_local_offsets=offs,
        device='cuda',
        dtype=torch.float32,
    )

    B, V, T = 4, solver32.V, solver32.T
    x0 = solver32.rest_verts[None].expand(B, V, 3).clone().requires_grad_(True)
    v0 = torch.zeros((B, V, 3), device=solver32.device, dtype=torch.float32, requires_grad=True)
    e_scale = torch.ones((T,), device=solver32.device, dtype=torch.float32, requires_grad=True)
    ext_const = torch.full((B, V, 3), 0.05, device=solver32.device, dtype=torch.float32, requires_grad=True)
    bx = torch.tensor([0.0, 0.0, 0.10], device=solver32.device, dtype=torch.float32).reshape(1, 1, 3).expand(B, 1, 3).clone()
    bx.requires_grad_(True)
    bq = torch.tensor([0.0, 0.0, 0.0, 1.0], device=solver32.device, dtype=torch.float32).reshape(1, 1, 4).expand(B, 1, 4).clone()
    bq.requires_grad_(True)

    x1, v1, w1 = solver32.step_diff(x0=x0, v0=v0, e_scale=e_scale, ext_f=ext_const, body_x=bx, body_q=bq)
    assert x1.shape == (B, V, 3) and v1.shape == (B, V, 3) and w1.shape == (B, 1, 6)
    loss = (x1 ** 2).sum() + 0.01 * (w1 ** 2).sum()
    loss.backward()

    for name, t in [('x0', x0), ('v0', v0), ('e_scale', e_scale), ('ext_f', ext_const), ('body_x', bx), ('body_q', bq)]:
        assert t.grad is not None and torch.isfinite(t.grad).all(), f'FP32 grad {name} invalid'
    assert (solver32.min_det_f(x1.detach()) > 0.5).all()


# ---------------------------------------------------------------------------
# 2. Joint Soft-Rigid Co-Design Convergence
# ---------------------------------------------------------------------------
def test_soft_rigid_codesign_optimizer_converges() -> None:
    """Jointly optimize per-tet stiffness e_scale and rigid EE trajectory to deform tip to target."""
    verts, tets = make_tet_box(3, 1, 1, size=(0.12, 0.04, 0.04), center=(0.06, 0.0, 0.10))
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)], gravity_m_s2=(0.0, 0.0, -9.81))

    left_ids = torch.nonzero(verts[:, 0] <= 1e-4, as_tuple=False).reshape(-1)
    tip_ids = torch.nonzero(verts[:, 0] >= (0.12 - 1e-4), as_tuple=False).reshape(-1)
    body_ids = torch.zeros((left_ids.numel(),), dtype=torch.int32)
    bx_rest = torch.tensor([0.0, 0.0, 0.10], dtype=torch.float64)
    local_offs = verts[left_ids] - bx_rest[None, :]

    solver = DiffSoftTetGpuSolver(
        verts,
        tets,
        world,
        batch=1,
        dt=0.004,
        substeps=4,
        youngs_modulus=3.0e4,
        poisson_ratio=0.35,
        density=1050.0,
        rayleigh_alpha=1.5,
        kelvin_beta=0.002,
        k_attach=2.0e4,
        c_attach=20.0,
        attach_vertex_ids=left_ids,
        attach_body_ids=body_ids,
        attach_local_offsets=local_offs,
        device='cuda',
        dtype=torch.float64,
    )

    steps = 8
    init_bx = torch.tensor([0.0, 0.0, 0.10], device=solver.device, dtype=torch.float64).reshape(1, 1, 1, 3).expand(
        1, steps, 1, 3
    ).clone()
    init_bq = torch.tensor([0.0, 0.0, 0.0, 1.0], device=solver.device, dtype=torch.float64).reshape(1, 1, 1, 4).expand(
        1, steps, 1, 4
    ).clone()

    # Target moves the right tip +3.5 cm in X, +2.0 cm in Y, +3.5 cm in Z
    target_tip = verts[tip_ids].to(device=solver.device, dtype=torch.float64) + torch.tensor(
        [0.035, 0.020, 0.035], device=solver.device, dtype=torch.float64
    )

    opt = SoftRigidCoDesignOptimizer(
        solver,
        steps=steps,
        n_bodies=1,
        e_bounds=(0.25, 4.0),
        init_e_scale=1.0,
        init_body_x=init_bx,
        init_body_q=init_bq,
        shared_design=True,
        lr_e=0.25,
        lr_x=0.015,
        lr_q=0.06,
        target_verts=target_tip,
        target_vertex_ids=tip_ids,
        wrench_reg=1e-6,
        smooth_reg=1e-3,
        e_reg=1e-5,
    )

    res: SoftRigidCoDesignResult = opt.run(n_iters=25)
    assert math.isfinite(res.loss_init) and math.isfinite(res.loss_final)
    assert len(res.loss_history) == 25
    assert res.loss_final < 0.5 * res.loss_init, (
        f'Expected >2x loss reduction in <=25 Adam steps: init={res.loss_init:.6e}, final={res.loss_final:.6e}'
    )
    assert float(res.e_scale.min().item()) >= 0.25 and float(res.e_scale.max().item()) <= 4.0
    assert torch.isfinite(res.e_scale).all()
    assert torch.isfinite(res.body_x_traj).all() and torch.isfinite(res.body_q_traj).all()
    q_norms = torch.linalg.vector_norm(res.body_q_traj, dim=-1)
    assert float((q_norms - 1.0).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 3. RigidSoftUnifiedWorld Wrapper & Selective Reset
# ---------------------------------------------------------------------------
def test_rigid_soft_unified_world_smoke_and_selective_reset() -> None:
    """Verify RigidSoftUnifiedWorld render_state, attachment tracking, and masked reset_envs."""
    verts, tets = make_tet_box(2, 2, 2, size=(0.05, 0.05, 0.05), center=(0.0, 0.0, 0.20))
    empty_sdf = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, -9.81))

    arm_graph = RigidFlexGraph(
        name='single_arm',
        bodies=[
            RigidBodySpec(
                name='mount',
                mass_kg=2.0,
                inertia_diag=(0.01, 0.01, 0.01),
                rest_pose_7d=(0.0, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0),
                fixed=True,
                collision_radius_m=0.0,
            ),
            RigidBodySpec(
                name='shuttle',
                mass_kg=0.5,
                inertia_diag=(0.002, 0.002, 0.002),
                rest_pose_7d=(0.0, 0.0, 0.225, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.0,
            ),
        ],
        beams=[],
        joints=[
            JointEdgeSpec(
                name='lift',
                body_a=0,
                body_b=1,
                joint_type='prismatic',
                anchor_a=(0.0, 0.0, -0.075),
                anchor_b=(0.0, 0.0, 0.0),
                axis_local=(0.0, 0.0, 1.0),
                actuator_idx=0,
                kp=800.0,
                kd=40.0,
                tau_max=80.0,
                omega_max=5.0,
                limits=(-0.1, 0.2),
            )
        ],
        actuators=[
            ActuatorMeta(
                name='lift', act_type='joint', segment_norm=0.0, side=0.0,
                min_cmd=-0.1, max_cmd=0.2, body_id=1,
            )
        ],
        gravity=(0.0, 0.0, -9.81),
    )

    B = 4
    w_base = (
        WorldBuilder()
        .add_robot(arm_graph)
        .add_rigid_object(
            RigidObjectSpec(
                shape=BoxShape((0.03, 0.03, 0.03)),
                mass=0.1,
                pose=(0.15, 0.0, 0.20, 0.0, 0.0, 0.0, 1.0),
                fixed=True,
                name='anchor_block',
            )
        )
        .set_sdf_world(empty_sdf)
        .build(batch=B, dt=0.002, pgs_iters=16, device='cuda', dtype=torch.float32)
    )
    soft = SoftTetGpuSolver(
        verts,
        tets,
        empty_sdf,
        batch=B,
        dt=0.002,
        substeps=8,
        youngs_modulus=4.0e4,
        integrator='xpbd',
        xpbd_iters=8,
        xpbd_omega=0.5,
        enable_self_collision=False,
        device='cuda',
        dtype=torch.float32,
    )

    coupled = RigidSoftUnifiedWorld(w_base, coupling_substeps=1)
    top_ids = torch.nonzero(verts[:, 2] >= 0.224, as_tuple=False).reshape(-1)
    s_idx = coupled.attach_soft_body(
        soft,
        BondedAttachmentSpec(vertex_ids=top_ids, body='shuttle', compliance=0.0),
    )
    assert soft.has_rigid_attachments and soft._pin_mask is None

    tgt = torch.full((B, 1), 0.06, device=w_base.device, dtype=torch.float32)
    coupled.step(targets=tgt, steps=25)
    assert coupled.check_finite()
    assert float(coupled.attachment_tracking_error(s_idx).amax().item()) < 0.002

    rs = coupled.render_state()
    assert isinstance(rs, DeformableRenderState)
    assert rs.kind == 'soft_tet'
    assert rs.surface_verts is not None and rs.surface_faces is not None
    assert rs.particle_pos.shape == (B, soft.V, 3)
    assert rs.reaction_wrench.shape == (B, w_base.n_bodies, 6)

    # Selective env reset: reset [0, 2], preserve [1, 3]
    x_before = soft.x.clone()
    coupled.reset_envs([True, False, True, False])
    assert float((soft.x[[0, 2]] - soft.rest_verts[None]).abs().max().item()) < 1e-6
    assert float((soft.x[[1, 3]] - x_before[[1, 3]]).abs().max().item()) < 1e-6


# ---------------------------------------------------------------------------
# 4. Flagship Task A: Articulated Parallel Gripper + Bonded XPBD Silicone Pads
# ---------------------------------------------------------------------------
def test_rigid_soft_pad_gripper_task_grasp_and_lift() -> None:
    """Articulated gripper pinches & lifts a dynamic BoxShape using bonded SoftTet pads (no fake pins)."""
    task = RigidSoftPadGripperTask(RigidSoftPadGripperCfg(batch=4, dtype=torch.float32))
    metrics = task.run_grasp_and_lift(close_steps=80, lift_steps=140, hold_steps=40)

    assert metrics['finite'], f'Non-finite state in gripper task: {metrics}'
    assert not metrics['uses_fake_pins'], 'Pads must NOT use fake vertex pins'
    assert metrics['has_rigid_attachments'], 'Pads must carry active XPBD rigid attachments'
    assert metrics['max_attach_err_m'] < 0.002, (
        f"Bonded pad attachment error exceeded 2 mm: {metrics['max_attach_err_m']*1e3:.3f} mm"
    )
    assert metrics['min_det_f'] > 0.2, f"Pad tet volume collapsed: min_det_f={metrics['min_det_f']}"
    assert metrics['min_lift_m'] > 0.04, (
        f"Box was not lifted cleanly across all B=4 envs: min_lift={metrics['min_lift_m']:.4f} m"
    )
    assert metrics['peak_pad_normal_force_N'] > 0.4, (
        f"Expected meaningful pad squeeze force: peak_N={metrics['peak_pad_normal_force_N']:.4f}"
    )
    assert metrics['pad_left_contact_fy_N'] < -0.2 and metrics['pad_right_contact_fy_N'] > 0.2, (
        f"Expected opposing pinch wrenches: L={metrics['pad_left_contact_fy_N']:.3f}, "
        f"R={metrics['pad_right_contact_fy_N']:.3f}"
    )
    assert metrics['pad_contact_wrench_box_fz_N'] > 0.2, (
        f"Expected upward pad lift friction wrench on box: Fz={metrics['pad_contact_wrench_box_fz_N']:.3f} N"
    )

    rs = task.get_render_state()
    assert isinstance(rs, DeformableRenderState)
    assert rs.particle_pos.shape == (4, task.left_pad.V + task.right_pad.V, 3)


# ---------------------------------------------------------------------------
# 5. Flagship Task B: Articulated Rigid Spine + Bonded XPBD SoftTet Swimmer Tail
# ---------------------------------------------------------------------------
def test_rigid_skeleton_soft_tail_task_traveling_wave_and_torque() -> None:
    """Actuated rigid skeleton bonded to SoftTet caudal fin shows wave bending & reaction torque."""
    task = RigidSkeletonSoftTailTask(RigidSkeletonSoftTailCfg(batch=4, dtype=torch.float32))
    metrics = task.run_swim(steps=360)

    assert metrics['finite'], f'Non-finite state in swimmer tail task: {metrics}'
    assert not metrics['uses_fake_pins'], 'Tail root must NOT use fake vertex pins'
    assert metrics['has_rigid_attachments'], 'Tail root must carry active XPBD rigid attachments'
    assert metrics['max_attach_err_m'] < 0.002, (
        f"Bonded tail attachment error exceeded 2 mm: {metrics['max_attach_err_m']*1e3:.3f} mm"
    )
    assert metrics['min_det_f'] > 0.3, f"Tail tet inversion/collapse: min_det_f={metrics['min_det_f']}"
    assert metrics['max_tip_bend_m'] > 0.003 and metrics['max_tip_bend_m'] > metrics['max_mid_bend_m'], (
        f"Expected flexible tip bending exceeding mid bending: "
        f"mid={metrics['max_mid_bend_m']:.4f} m, tip={metrics['max_tip_bend_m']:.4f} m"
    )
    assert metrics['traveling_wave_lag_steps'] >= 1, (
        f"Expected traveling-wave phase lag down elastic tail: lag={metrics['traveling_wave_lag_steps']} steps"
    )
    assert metrics['reaction_torque_max_Nm'] > 0.005 and metrics['reaction_torque_min_Nm'] < -0.005, (
        f"Expected oscillatory reaction yaw torque onto tail_base: "
        f"[{metrics['reaction_torque_min_Nm']:.4f}, {metrics['reaction_torque_max_Nm']:.4f}] N*m"
    )

    rs = task.get_render_state()
    assert isinstance(rs, DeformableRenderState)
    assert rs.particle_pos.shape == (4, task.tail.V, 3)

    task.reset_envs([True, False, False, True])
    assert task.coupled.check_finite()
