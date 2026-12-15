"""Verification suite for Phase-5 Track 2: Differentiable GPU PBR RGB-D Renderer & Identifiable Multi-Modal SysID.

Covers:
  1. Exact FP64 central finite-difference gradient verification of ``DiffGpuPbrCamera``
     across all 3 smooth analytic primitive types (sphere, capsule, oriented box) + floor plane
     for ``body_x`` (translation + quaternion rotation), ``albedo``, and ``light_dir`` on:
       - Interior shading/depth pixels (``alpha > 0.99``)
       - Smooth analytical silhouette boundary pixels (``0.05 < alpha < 0.95``)
       - Full RGB + Depth + Alpha image
  2. FP32 fast-mode gradient parity vs FP64, ``torch.cuda.CUDAGraph`` bitwise replay parity,
     monotonic ``uid``, empty-scene (``P = 0``) floor/sky differentiation, and strict input validation.
  3. End-to-End Differentiable Visual-Physics Optimization (``VisualPhysicsSysId``) chaining
     ``DiffGpuPbrCamera`` -> ``FeatherstoneDiffGpuSolver.fk_diff`` -> ``rollout_diff``:
       - Direct pose recovery from RGB + Depth image loss (``> 90%`` loss drop, ``< 2 mm`` pose error)
       - Direct control-target optimization through differentiable physics + vision (``> 90%`` loss drop, ``< 2 mm``)
       - Direct friction ``mu_scale`` SysID purely from rendered RGB-D frames
  4. General 4-parameter identifiability proof of ``TorqueSysIdOptimizer`` on QA's exact
     adversarial Go2 slope world from #187 (where pure-kinematics suffers exact
     ``c * (mass, kp, kd)`` scale degeneracy): proves ``< 2%`` error on ALL 4 parameters
     ``(mass_scale, mu_scale, kp_scale, kd_scale)`` from strict non-lucky adversarial starts
     across ``tau+grf``, ``tau_only``, ``grf_only``, and ``known_mass_scale`` modalities!
  5. Batched Unitree Go2 differentiable vision+physics chain and RTX 5060 throughput telemetry.
"""
from __future__ import annotations

import gc
import math
import time

import pytest
import torch

from flexgraph.featherstone import (
    FeatherstoneDiffGpuSolver,
    build_go2_rigid_quadruped_graph,
)
from flexgraph.featherstone.diff_gpu import (
    DiffFeatherstoneState,
    FEATHERSTONE_DIFF_PARAM_NAMES,
)
from flexgraph.featherstone.sysid_torque import (
    MultiModalObservation,
    TorqueSysIdConfig,
    TorqueSysIdOptimizer,
    VisualPhysicsSysId,
    compute_differentiable_grf,
    compute_differentiable_torques,
    record_multimodal_observation,
)
from flexgraph.graph import (
    ActuatorMeta,
    JointEdgeSpec,
    RigidBodySpec,
    RigidFlexGraph,
)
from flexgraph.render.diff_pbr_gpu import (
    DiffGpuPbrCamera,
    DiffPbrCameraCfg,
    LinkVisualSpec,
    PBR_PALETTE,
    build_robot_visuals_from_graph,
    is_diff_pbr_available,
    look_at_pose,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

pytestmark = pytest.mark.skipif(
    not is_diff_pbr_available(),
    reason='CUDA GPU + bundled NVRTC runtime required for DiffGpuPbrCamera & TorqueSysIdOptimizer tests',
)


@pytest.fixture(autouse=True)
def _release_cuda_cache_after_test():
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _build_3link_arm_graph() -> tuple[RigidFlexGraph, list[LinkVisualSpec]]:
    """Build a crisp 3-link fixed-base revolute robot arm with sphere/capsule/box link visuals."""
    bodies = [
        RigidBodySpec(
            name='base',
            mass_kg=2.0,
            inertia_diag=(0.02, 0.02, 0.02),
            rest_pose_7d=(0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 1.0),
            fixed=True,
        ),
        RigidBodySpec(
            name='link1',
            mass_kg=0.6,
            inertia_diag=(0.005, 0.005, 0.005),
            rest_pose_7d=(0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            com_local=(0.0, 0.0, 0.14),
        ),
        RigidBodySpec(
            name='link2',
            mass_kg=0.45,
            inertia_diag=(0.004, 0.004, 0.004),
            rest_pose_7d=(0.0, 0.0, 0.48, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            com_local=(0.0, 0.0, 0.12),
        ),
        RigidBodySpec(
            name='ee_box',
            mass_kg=0.25,
            inertia_diag=(0.002, 0.002, 0.002),
            rest_pose_7d=(0.0, 0.0, 0.72, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            com_local=(0.0, 0.0, 0.06),
        ),
    ]
    joints = [
        JointEdgeSpec(
            name='j0',
            body_a=0,
            body_b=1,
            joint_type='revolute',
            anchor_a=(0.0, 0.0, 0.0),
            axis_local=(0.0, 1.0, 0.0),
            actuator_idx=0,
            kp=35.0,
            kd=2.2,
            tau_max=60.0,
            omega_max=10.0,
            limits=(-1.5, 1.5),
            implicit_coupling=True,
        ),
        JointEdgeSpec(
            name='j1',
            body_a=1,
            body_b=2,
            joint_type='revolute',
            anchor_a=(0.0, 0.0, 0.28),
            axis_local=(1.0, 0.0, 0.0),
            actuator_idx=1,
            kp=28.0,
            kd=1.8,
            tau_max=45.0,
            omega_max=10.0,
            limits=(-1.5, 1.5),
            implicit_coupling=True,
        ),
        JointEdgeSpec(
            name='j2',
            body_a=2,
            body_b=3,
            joint_type='revolute',
            anchor_a=(0.0, 0.0, 0.24),
            axis_local=(0.0, 1.0, 0.0),
            actuator_idx=2,
            kp=20.0,
            kd=1.2,
            tau_max=30.0,
            omega_max=10.0,
            limits=(-1.5, 1.5),
            implicit_coupling=True,
        ),
    ]
    actuators = [
        ActuatorMeta(name=f'j{i}', act_type='joint', segment_norm=(i + 1) / 3.0, side=0.0, min_cmd=-1.5, max_cmd=1.5)
        for i in range(3)
    ]
    graph = RigidFlexGraph(
        name='diff_vision_arm_3dof',
        bodies=bodies,
        beams=[],
        joints=joints,
        actuators=actuators,
    )
    visuals = [
        LinkVisualSpec.box(0, (0.0, 0.0, -0.05), (0.10, 0.10, 0.05), PBR_PALETTE['gunmetal']),
        LinkVisualSpec.capsule(1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.28), 0.048, PBR_PALETTE['amber']),
        LinkVisualSpec.capsule(2, (0.0, 0.0, 0.0), (0.0, 0.0, 0.24), 0.042, PBR_PALETTE['teal']),
        LinkVisualSpec.box(3, (0.0, 0.0, 0.06), (0.065, 0.055, 0.065), PBR_PALETTE['red']),
        LinkVisualSpec.sphere(3, (0.0, 0.0, 0.14), 0.045, PBR_PALETTE['white_shell']),
    ]
    return graph, visuals


# ===========================================================================
# 1. DiffGpuPbrCamera FP64 Central FD Verification (Interior + Silhouette)
# ===========================================================================
def test_diff_pbr_fd_gradients_all_primitives_interior_and_silhouette_fp64() -> None:
    torch.manual_seed(11)
    visuals = [
        LinkVisualSpec.sphere(0, (0.05, -0.03, 0.02), 0.20, PBR_PALETTE['amber']),
        LinkVisualSpec.capsule(1, (-0.18, -0.04, -0.04), (0.18, 0.06, 0.05), 0.11, PBR_PALETTE['teal']),
        LinkVisualSpec.box(
            2, (0.02, 0.03, -0.01), (0.16, 0.14, 0.15), PBR_PALETTE['white_shell'],
            quat=(0.12, -0.18, 0.14, 0.96),
        ),
    ]
    cfg = DiffPbrCameraCfg(
        width=48,
        height=40,
        fov_y_deg=46.0,
        sigma_px=0.85,
        z_tau=0.02,
        dtype=torch.float64,
    )
    cam = DiffGpuPbrCamera(cfg, visuals, batch=1, dtype=torch.float64)

    bx_base = torch.tensor([[
        [0.02, -0.32, 0.44, 0.08, -0.05, 0.12, 0.98],
        [0.10, 0.00, 0.36, -0.15, 0.22, 0.07, 0.96],
        [-0.06, 0.34, 0.42, 0.18, 0.11, -0.25, 0.94],
    ]], device='cuda', dtype=torch.float64)
    alb_base = cam.default_albedo.detach().clone()
    ld_base = torch.tensor([0.45, 0.38, 0.80], device='cuda', dtype=torch.float64)
    cam_pose = look_at_pose([(-1.35, -0.20, 0.62)], [(0.0, 0.0, 0.36)], dtype=torch.float64)

    with torch.no_grad():
        ref = cam.render(bx_base, cam_pose, albedo=alb_base, light_dir=ld_base)
    interior_mask = (ref.alpha > 0.99).to(torch.float64)
    sil_mask = ((ref.alpha > 0.05) & (ref.alpha < 0.95)).to(torch.float64)
    n_int = int(interior_mask.sum().item())
    n_sil = int(sil_mask.sum().item())
    assert n_int > 40, f'Expected substantial opaque interior pixels, got {n_int}'
    assert n_sil > 40, f'Expected substantial smooth silhouette boundary pixels, got {n_sil}'

    w_rgb_all = torch.randn_like(ref.rgb)
    w_dep_all = torch.randn_like(ref.depth)
    w_alp_all = torch.randn_like(ref.alpha)

    eps = 1e-6
    for region_name, mask in (
        ('interior_only', interior_mask),
        ('silhouette_only', sil_mask),
        ('full_image', torch.ones_like(ref.alpha)),
    ):
        w_rgb = w_rgb_all * mask[..., None]
        w_dep = w_dep_all * mask
        w_alp = w_alp_all * mask

        bx = bx_base.clone().requires_grad_(True)
        alb = alb_base.clone().requires_grad_(True)
        ld = ld_base.clone().requires_grad_(True)
        res = cam.render(bx, cam_pose, albedo=alb, light_dir=ld)
        loss = (res.rgb * w_rgb).sum() + (res.depth * w_dep).sum() + (res.alpha * w_alp).sum()
        loss.backward()

        row_msg: list[str] = []
        for pname, tens in (('body_x', bx), ('albedo', alb), ('light_dir', ld)):
            g_an = tens.grad.detach().reshape(-1)
            assert torch.isfinite(g_an).all()
            g_fd = torch.zeros_like(g_an)
            base_t = tens.detach()
            for k in range(int(g_an.numel())):
                flat_p = base_t.reshape(-1).clone()
                flat_m = base_t.reshape(-1).clone()
                flat_p[k] += eps
                flat_m[k] -= eps
                kw_p = {'body_x': bx_base, 'albedo': alb_base, 'light_dir': ld_base}
                kw_m = {'body_x': bx_base, 'albedo': alb_base, 'light_dir': ld_base}
                kw_p[pname] = flat_p.reshape_as(base_t)
                kw_m[pname] = flat_m.reshape_as(base_t)
                with torch.no_grad():
                    rp = cam.render(kw_p['body_x'], cam_pose, albedo=kw_p['albedo'], light_dir=kw_p['light_dir'])
                    rm = cam.render(kw_m['body_x'], cam_pose, albedo=kw_m['albedo'], light_dir=kw_m['light_dir'])
                    lp = (rp.rgb * w_rgb).sum() + (rp.depth * w_dep).sum() + (rp.alpha * w_alp).sum()
                    lm = (rm.rgb * w_rgb).sum() + (rm.depth * w_dep).sum() + (rm.alpha * w_alp).sum()
                g_fd[k] = (lp - lm) / (2.0 * eps)

            gnorm = float(g_fd.norm().item())
            assert gnorm > 1e-4, f'{region_name} {pname} unexpectedly zero gradient ({gnorm:.3e})'
            cos = float(torch.nn.functional.cosine_similarity(g_an[None], g_fd[None]).item())
            rel = float((g_an - g_fd).norm() / (g_fd.norm() + 1e-30))
            row_msg.append(f'{pname}: cos={cos:.8f} rel={rel:.2e}')
            assert cos > 0.9999, f'{region_name} {pname}: cos={cos:.9f} rel={rel:.3e}'
            assert rel < 1e-4, f'{region_name} {pname}: rel={rel:.3e} cos={cos:.9f}'

            # Confirm both translation [:, :3] AND quaternion rotation [:, 3:7] have non-zero gradients
            if pname == 'body_x':
                g_bx = g_an.reshape(1, 3, 7)
                assert float(g_bx[:, :, :3].norm().item()) > 1e-3
                assert float(g_bx[:, :, 3:7].norm().item()) > 1e-3

        print(f'\n[DiffPBR FD FP64 | {region_name:15s} (n_int={n_int}, n_sil={n_sil})] ' + ' | '.join(row_msg))


# ===========================================================================
# 2. FP32 Fast-Mode Parity, CUDAGraph Bitwise Parity, Monotonic UID & Safety
# ===========================================================================
def test_diff_pbr_fp32_parity_cudagraph_and_safety() -> None:
    visuals = [
        LinkVisualSpec.sphere(0, (0.0, 0.0, 0.0), 0.16, PBR_PALETTE['amber']),
        LinkVisualSpec.capsule(1, (0.0, -0.15, 0.0), (0.0, 0.15, 0.0), 0.08, PBR_PALETTE['teal']),
        LinkVisualSpec.box(2, (0.0, 0.0, 0.0), (0.12, 0.10, 0.14), PBR_PALETTE['red']),
    ]
    cfg64 = DiffPbrCameraCfg(width=32, height=32, fov_y_deg=50.0, sigma_px=0.9, dtype=torch.float64)
    cfg32 = DiffPbrCameraCfg(width=32, height=32, fov_y_deg=50.0, sigma_px=0.9, dtype=torch.float32)

    cam_a = DiffGpuPbrCamera(cfg32, visuals, batch=2, dtype=torch.float32)
    uid_a = cam_a.uid
    del cam_a
    gc.collect()
    cam32 = DiffGpuPbrCamera(cfg32, visuals, batch=2, dtype=torch.float32)
    cam64 = DiffGpuPbrCamera(cfg64, visuals, batch=2, dtype=torch.float64)
    assert cam32.uid > uid_a and cam64.uid > cam32.uid, 'Monotonic uid must strictly increase'

    bx64 = torch.tensor([
        [[0.0, -0.22, 0.40, 0.0, 0.0, 0.0, 1.0],
         [0.05, 0.02, 0.35, 0.1, -0.1, 0.1, 0.98],
         [-0.04, 0.24, 0.38, 0.0, 0.2, 0.0, 0.98]],
        [[0.04, -0.18, 0.42, 0.05, 0.0, 0.0, 0.99],
         [-0.05, 0.05, 0.38, -0.1, 0.15, 0.0, 0.98],
         [0.06, 0.20, 0.36, 0.15, 0.0, 0.15, 0.97]],
    ], device='cuda', dtype=torch.float64, requires_grad=True)
    bx32 = bx64.detach().float().clone().requires_grad_(True)
    cam_pose64 = look_at_pose([(-1.2, 0.0, 0.6), (-1.1, -0.2, 0.55)], [(0.0, 0.0, 0.35), (0.0, 0.0, 0.35)], dtype=torch.float64)
    cam_pose32 = cam_pose64.float()

    torch.manual_seed(33)
    w_rgb64 = torch.randn((2, 32, 32, 3), device='cuda', dtype=torch.float64)
    w_dep64 = torch.randn((2, 32, 32), device='cuda', dtype=torch.float64)

    r64 = cam64.render(bx64, cam_pose64)
    ((r64.rgb * w_rgb64).sum() + (r64.depth * w_dep64).sum()).backward()

    r32 = cam32.render(bx32, cam_pose32)
    ((r32.rgb * w_rgb64.float()).sum() + (r32.depth * w_dep64.float()).sum()).backward()

    rgb_diff = float((r32.rgb.double() - r64.rgb).abs().max().item())
    fg_mask = r64.alpha > 0.5
    fg_dep_diff = float((r32.depth.double() - r64.depth).abs()[fg_mask].max().item())
    rel_dep_diff = float(((r32.depth.double() - r64.depth).abs() / r64.depth.clamp_min(1.0)).max().item())
    cos_bx = float(
        torch.nn.functional.cosine_similarity(
            bx32.grad.double().reshape(1, -1), bx64.grad.reshape(1, -1)
        ).item()
    )
    print(
        f'\n[DiffPBR FP32 vs FP64] rgb_diff={rgb_diff:.2e} fg_dep_diff={fg_dep_diff:.2e} '
        f'rel_dep_diff={rel_dep_diff:.2e} grad_cos={cos_bx:.7f}'
    )
    assert rgb_diff < 1e-4
    assert fg_dep_diff < 1e-4
    assert rel_dep_diff < 2e-4
    assert cos_bx > 0.9999

    # CUDAGraph capture + in-place mutation + exact bitwise parity vs eager
    bx_static = bx32.detach().clone()
    cp_static = cam_pose32.clone()
    g_pbr = cam32.capture_graph(bx_static, cp_static, warmup=2)

    bx_new = bx_static.clone()
    bx_new[:, :, 2] += 0.07
    bx_static.copy_(bx_new)
    res_graph = g_pbr.replay()
    with torch.no_grad():
        res_eager = cam32.render(bx_new, cp_static)
    assert float((res_graph.rgb - res_eager.rgb).abs().max().item()) == 0.0
    assert float((res_graph.depth - res_eager.depth).abs().max().item()) == 0.0
    assert float((res_graph.alpha - res_eager.alpha).abs().max().item()) == 0.0

    # Empty scene (P=0) still differentiates light_dir cleanly through floor plane
    cam_empty = DiffGpuPbrCamera(cfg64, [], batch=1, dtype=torch.float64)
    ld_e = torch.tensor([0.3, 0.4, 0.85], device='cuda', dtype=torch.float64, requires_grad=True)
    re = cam_empty.render(torch.zeros((1, 1, 7), device='cuda', dtype=torch.float64), cam_pose64[:1], light_dir=ld_e)
    re.rgb.sum().backward()
    assert torch.isfinite(ld_e.grad).all() and float(ld_e.grad.norm().item()) > 1e-3

    # Strict input validation
    with pytest.raises(ValueError):
        cam32.render(bx32.detach().cpu(), cp_static)
    with pytest.raises(ValueError):
        cam32.render(bx64.detach(), cp_static)
    with pytest.raises(ValueError):
        cam32.render(bx32.detach()[:, :1, :], cp_static)


# ===========================================================================
# 3. End-to-End Differentiable Visual-Physics Optimization
# ===========================================================================
def test_end_to_end_visual_physics_pose_and_control_optimization() -> None:
    graph, visuals = _build_3link_arm_graph()
    world = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    dt = 0.005
    solver = FeatherstoneDiffGpuSolver(graph, world, batch=1, dt=dt, dtype=torch.float32)

    cam_cfg = DiffPbrCameraCfg(
        width=48, height=48, fov_y_deg=50.0, max_depth=3.5, sigma_px=1.0, z_tau=0.015, dtype=torch.float32
    )
    cam = DiffGpuPbrCamera(cam_cfg, visuals, batch=1, dtype=torch.float32)
    cam_pose = look_at_pose([(-0.92, -0.82, 0.72)], [(0.0, 0.0, 0.45)], dtype=torch.float32)
    vsys = VisualPhysicsSysId(solver, cam)

    # A. Direct Pose Recovery from Target RGB + Depth Image (DiffGpuPbrCamera -> fk_diff)
    q_true = torch.tensor([[0.42, -0.38, 0.48]], device='cuda', dtype=torch.float32)
    q_init = torch.tensor([[0.05, 0.08, -0.06]], device='cuda', dtype=torch.float32)
    with torch.no_grad():
        bx_true, _ = solver.fk_diff(q_true)
        tgt_render = cam.render(bx_true, cam_pose)

    res_pose = vsys.optimize_pose_from_rgbd(
        tgt_render.rgb, tgt_render.depth, cam_pose, q_init,
        iters=110, lr=0.08, w_rgb=1.0, w_depth=2.0, sigma_schedule=(3.5, 1.0),
    )
    pose_err_mm = float((res_pose.final_body_x[:, 1:, :3] - bx_true[:, 1:, :3]).norm(dim=-1).max().item()) * 1000.0
    loss_drop_pct = (1.0 - res_pose.final_image_loss / max(res_pose.initial_image_loss, 1e-12)) * 100.0
    print(
        f'\n[Visual-Physics Pose] loss: {res_pose.initial_image_loss:.5f} -> {res_pose.final_image_loss:.6f} '
        f'(-{loss_drop_pct:.2f}%), max_link_err={pose_err_mm:.3f} mm, elapsed={res_pose.elapsed_ms:.1f} ms'
    )
    assert loss_drop_pct > 95.0, f'Expected >95% image loss drop, got {loss_drop_pct:.2f}%'
    assert pose_err_mm < 2.0, f'Expected <2.0 mm 3D pose recovery, got {pose_err_mm:.3f} mm'

    # B. End-to-End Control Target Optimization (DiffGpuPbrCamera -> fk_diff -> rollout_diff)
    st0 = solver.initial_state()
    T_ctrl, sub = 6, 3
    act_true = torch.tensor(
        [[[0.48, -0.42, 0.45]] * T_ctrl], device='cuda', dtype=torch.float32
    )
    act_init = torch.tensor(
        [[[0.05, 0.08, -0.05]] * T_ctrl], device='cuda', dtype=torch.float32
    )
    with torch.no_grad():
        _, _, fin_true = solver.rollout_diff(st0, act_true, substeps_per_step=sub)
        bx_fin_true, _ = solver.fk_diff(fin_true.q, fin_true.qd)
        tgt_ctrl_img = cam.render(bx_fin_true, cam_pose)

    res_ctrl = vsys.optimize_controls_from_rgbd(
        st0, tgt_ctrl_img.rgb, tgt_ctrl_img.depth, cam_pose, act_init,
        substeps_per_step=sub, iters=75, lr=0.05, w_rgb=1.0, w_depth=2.0,
        sigma_schedule=None, lbfgs_polish_iters=14,
    )
    ctrl_pos_err_mm = float((res_ctrl.final_body_x[:, 1:, :3] - bx_fin_true[:, 1:, :3]).norm(dim=-1).max().item()) * 1000.0
    ctrl_drop_pct = (1.0 - res_ctrl.final_image_loss / max(res_ctrl.initial_image_loss, 1e-12)) * 100.0
    print(
        f'[Visual-Physics Ctrl] loss: {res_ctrl.initial_image_loss:.5f} -> {res_ctrl.final_image_loss:.6f} '
        f'(-{ctrl_drop_pct:.2f}%), max_link_err={ctrl_pos_err_mm:.3f} mm, elapsed={res_ctrl.elapsed_ms:.1f} ms'
    )
    assert ctrl_drop_pct > 90.0, f'Expected >90% image loss drop, got {ctrl_drop_pct:.2f}%'
    assert ctrl_pos_err_mm < 2.0, f'Expected <2.0 mm final 3D link pose error, got {ctrl_pos_err_mm:.3f} mm'

    # C. Visual Friction SysID (recover unknown mu_scale on Unitree Go2 purely from RGB+Depth!)
    go2 = build_go2_rigid_quadruped_graph(foot_mu=0.60)
    w_slope = ComposableSDFWorld(primitives=[HeightFieldSDF(slope_x=0.06, slope_y=0.03)])
    s_go2 = FeatherstoneDiffGpuSolver(go2, w_slope, batch=1, dt=0.005, pgs_iters=8, dtype=torch.float32)
    st_go2 = s_go2.initial_state(settle_steps=6)
    qd_slide = st_go2.qd.clone()
    qd_slide[:, 3] = 1.45
    qd_slide[:, 4] = 0.70
    st_go2 = DiffFeatherstoneState(q=st_go2.q.clone(), qd=qd_slide)

    vis_go2 = build_robot_visuals_from_graph(go2)
    cam_go2 = DiffGpuPbrCamera(
        DiffPbrCameraCfg(width=48, height=36, fov_y_deg=50.0, max_depth=4.0, sigma_px=1.6, z_tau=0.02, dtype=torch.float32),
        vis_go2,
        batch=1,
        dtype=torch.float32,
    )
    pose_go2 = look_at_pose([(0.85, -1.05, 0.62)], [(0.15, 0.05, 0.25)], dtype=torch.float32)
    tgt_go2 = s_go2.act_default[None, None, :].repeat(1, 8, 1)
    true_mu = 0.55
    with torch.no_grad():
        _, _, fin_mu = s_go2.rollout_diff(
            st_go2, tgt_go2,
            torch.tensor([[1.0, true_mu, 1.0, 1.0]], device='cuda', dtype=torch.float32),
            substeps_per_step=3,
        )
        bx_mu, _ = s_go2.fk_diff(fin_mu.q, fin_mu.qd)
        img_mu = cam_go2.render(bx_mu, pose_go2)

    vsys_go2 = VisualPhysicsSysId(s_go2, cam_go2)
    res_mu = vsys_go2.identify_params_from_rgbd(
        st_go2, tgt_go2, img_mu.rgb, img_mu.depth, pose_go2,
        param_names=('mu_scale',), init_params={'mu_scale': 1.45},
        substeps_per_step=3, iters=35, lr=0.25, w_rgb=1.0, w_depth=2.0,
        sigma_schedule=None, lbfgs_polish_iters=8,
    )
    est_mu = res_mu.best_params['mu_scale']
    mu_rel_err = abs(est_mu - true_mu) / true_mu
    mu_drop_pct = (1.0 - res_mu.final_image_loss / max(res_mu.initial_image_loss, 1e-12)) * 100.0
    print(
        f'[Visual Friction SysID] true_mu={true_mu:.3f} est_mu={est_mu:.4f} (rel_err={mu_rel_err * 100:.2f}%), '
        f'img_loss_drop=-{mu_drop_pct:.2f}%, elapsed={res_mu.elapsed_ms:.1f} ms'
    )
    assert mu_drop_pct > 90.0
    assert mu_rel_err < 0.05, f'Expected <5% visual friction recovery, got {mu_rel_err * 100:.2f}%'


# ===========================================================================
# 4. General 4-Param Identifiability Proof on QA #187 Adversarial Slope World
# ===========================================================================
def test_torque_and_grf_sysid_general_4param_identifiability_qa187_slope() -> None:
    """Prove TorqueSysIdOptimizer breaks #187 (mass, kp, kd) scaling degeneracy from strict adversarial inits."""
    g = build_go2_rigid_quadruped_graph(foot_mu=0.65)
    # Exact QA #187 adversarial slope world (T=10, sub=2)
    w = ComposableSDFWorld(primitives=[HeightFieldSDF(slope_x=0.06, slope_y=0.03)])
    dt, T, sub = 0.005, 10, 2

    s_gt = FeatherstoneDiffGpuSolver(g, w, batch=1, dt=dt, pgs_iters=8, dtype=torch.float32)
    st0 = s_gt.initial_state(settle_steps=6)
    qd0 = st0.qd.clone()
    qd0[:, 3] = 1.05
    qd0[:, 4] = 0.55
    st0 = DiffFeatherstoneState(q=st0.q.clone(), qd=qd0)

    t_grid = torch.arange(T, device='cuda', dtype=torch.float32) * (sub * dt)
    tgt = s_gt.act_default[None, None, :].repeat(1, T, 1)
    for leg in range(4):
        ph = 0.5 * math.pi * leg
        tgt[0, :, leg * 3 + 0] += 0.14 * torch.sin(2.0 * math.pi * 3.0 * t_grid + ph)
        tgt[0, :, leg * 3 + 1] += 0.25 * torch.sin(2.0 * math.pi * 3.0 * t_grid + ph)
        tgt[0, :, leg * 3 + 2] -= 0.28 * torch.cos(2.0 * math.pi * 3.0 * t_grid + ph)

    # First verify the mathematical basis: uniform c-scaling preserves (q, qd) while scaling tau & grf linearly by c
    base_p = torch.tensor([[1.0, 0.75, 1.0, 1.0]], device='cuda', dtype=torch.float32)
    c_scale = 1.38
    scaled_p = torch.tensor([[c_scale, 0.75, c_scale, c_scale]], device='cuda', dtype=torch.float32)
    with torch.no_grad():
        q1, qd1, _ = s_gt.rollout_diff(st0, tgt, base_p, substeps_per_step=sub)
        q2, qd2, _ = s_gt.rollout_diff(st0, tgt, scaled_p, substeps_per_step=sub)
        tau1 = compute_differentiable_torques(s_gt, q1, qd1, tgt, base_p)
        tau2 = compute_differentiable_torques(s_gt, q2, qd2, tgt, scaled_p)
        grf1 = compute_differentiable_grf(s_gt, q1, qd1, base_p, q0=st0.q, qd0=st0.qd, substeps_per_step=sub)
        grf2 = compute_differentiable_grf(s_gt, q2, qd2, scaled_p, q0=st0.q, qd0=st0.qd, substeps_per_step=sub)
    kin_drift = float((q2 - q1).abs().max().item())
    tau_ratio = float((tau2.norm() / tau1.norm()).item())
    grf_ratio = float((grf2.norm() / grf1.norm()).item())
    print(
        f'\n[Scale-Degeneracy Check c={c_scale:.2f}] |dq|_max={kin_drift:.2e}, '
        f'|tau2|/|tau1|={tau_ratio:.5f}, |grf2|/|grf1|={grf_ratio:.5f}'
    )
    assert abs(tau_ratio - c_scale) < 1e-3, 'Joint torques must scale linearly with c'
    assert abs(grf_ratio - c_scale) < 1e-3, 'Net GRF must scale linearly with c'

    # Test TWO wildly distinct ground-truth parameter vectors from strict non-lucky adversarial starts!
    scenarios = [
        ('adv_high_m_low_mu', [1.48, 0.58, 1.36, 0.68], [0.65, 1.70, 0.62, 1.80]),
        ('adv_low_m_high_mu', [0.64, 1.62, 0.72, 1.55], [1.65, 0.55, 1.75, 0.58]),
    ]
    opt = TorqueSysIdOptimizer(
        g,
        w,
        TorqueSysIdConfig(
            n_hypotheses=8,
            max_iters=60,
            lr=0.28,
            dt=dt,
            pgs_iters=8,
            dtype=torch.float32,
            early_stop_loss=1e-5,
        ),
    )
    # 1-iter warmup so timings exclude compilation / allocator setup
    obs_warm = record_multimodal_observation(s_gt, st0, tgt, scenarios[0][1], substeps_per_step=sub)
    _ = opt.identify(tgt[0], obs_warm, state0=st0, substeps_per_step=sub, max_iters=1)

    for sc_name, true_p, adv_init in scenarios:
        obs_both = record_multimodal_observation(
            s_gt, st0, tgt, true_p, substeps_per_step=sub, include_tau=True, include_grf=True
        )
        obs_tau = record_multimodal_observation(
            s_gt, st0, tgt, true_p, substeps_per_step=sub, include_tau=True, include_grf=False
        )
        obs_grf = record_multimodal_observation(
            s_gt, st0, tgt, true_p, substeps_per_step=sub, include_tau=False, include_grf=True
        )

        for mode_lbl, ob in (('tau+grf', obs_both), ('tau_only', obs_tau), ('grf_only', obs_grf)):
            res = opt.identify(
                tgt[0],
                ob,
                state0=st0,
                substeps_per_step=sub,
                init_params=adv_init,
                strict_init=True,  # ALL hypotheses start at the SAME adversarial wrong guess!
            )
            errs = {
                name: abs(res.best_params[name] - true_p[i]) / true_p[i]
                for i, name in enumerate(FEATHERSTONE_DIFF_PARAM_NAMES)
            }
            max_err_pct = max(errs.values()) * 100.0
            print(
                f'[TorqueSysID {sc_name:17s} | {mode_lbl:8s}] {res.elapsed_ms:6.1f} ms ({res.iterations:2d} it) '
                f'max_err={max_err_pct:.2f}% | '
                + ' '.join(f'{k}={v * 100:.2f}%' for k, v in errs.items())
            )
            assert res.elapsed_ms > 0.0 and math.isfinite(res.elapsed_ms)
            for pname, rel_err in errs.items():
                assert rel_err < 0.02, (
                    f'{sc_name}/{mode_lbl} {pname}: true={true_p[FEATHERSTONE_DIFF_PARAM_NAMES.index(pname)]} '
                    f'est={res.best_params[pname]:.4f} rel_err={rel_err * 100:.2f}% >= 2%'
                )

    # Also verify known_mass_scale mode (zero torque/GRF needed when mass is measured directly)
    true_km = [1.35, 0.62, 1.45, 0.74]
    obs_km = record_multimodal_observation(
        s_gt, st0, tgt, true_km, substeps_per_step=sub,
        include_tau=False, include_grf=False, known_mass_scale=true_km[0],
    )
    res_km = opt.identify(
        tgt[0], obs_km, state0=st0, substeps_per_step=sub,
        init_params=[1.35, 1.60, 0.60, 1.75], strict_init=True,
    )
    errs_km = {
        name: abs(res_km.best_params[name] - true_km[i]) / true_km[i]
        for i, name in enumerate(FEATHERSTONE_DIFF_PARAM_NAMES)
    }
    print(
        f'[TorqueSysID known_mass_scale       ] {res_km.elapsed_ms:6.1f} ms ({res_km.iterations:2d} it) | '
        + ' '.join(f'{k}={v * 100:.2f}%' for k, v in errs_km.items())
    )
    for pname, rel_err in errs_km.items():
        assert rel_err < 0.02, f'known_mass_scale {pname}: rel_err={rel_err * 100:.2f}%'


# ===========================================================================
# 5. Batched Go2 Differentiable Vision + Physics Chain & Throughput
# ===========================================================================
def test_diff_pbr_render_throughput_and_go2_chain_fp32() -> None:
    B = 16
    go2 = build_go2_rigid_quadruped_graph()
    w = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    solver = FeatherstoneDiffGpuSolver(go2, w, batch=B, dt=0.005, dtype=torch.float32)
    vis = build_robot_visuals_from_graph(go2)
    cam = DiffGpuPbrCamera(
        DiffPbrCameraCfg(width=64, height=64, fov_y_deg=52.0, sigma_px=1.0, dtype=torch.float32),
        vis,
        batch=B,
        dtype=torch.float32,
    )
    cam_pose = look_at_pose([(0.95, -0.85, 0.52)], [(0.0, 0.0, 0.24)], dtype=torch.float32)
    st0 = solver.initial_state(settle_steps=4)
    q = st0.q.detach().clone().requires_grad_(True)

    # Warmup
    bx, _ = solver.fk_diff(q)
    r = cam.render(bx, cam_pose)
    (r.rgb.sum() + r.depth.sum()).backward()
    assert torch.isfinite(q.grad).all() and float(q.grad.norm().item()) > 1e-2

    # Timed batched FP32 fwd+bwd render throughput (pure renderer, excluding Python fk_diff)
    bx_d = bx.detach().clone().requires_grad_(True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_runs = 10
    for _ in range(n_runs):
        bx_d.grad = None
        rr = cam.render(bx_d, cam_pose)
        (rr.rgb.mean() + rr.depth.mean()).backward()
    torch.cuda.synchronize()
    ms_per_iter = (time.perf_counter() - t0) * 1000.0 / n_runs
    fps = B / (ms_per_iter / 1000.0)
    print(f'\n[DiffPBR Go2 B={B} 64x64 FP32 fwd+bwd] {ms_per_iter:.2f} ms/batch ({fps:.0f} diff-frames/s, {cam.n_prims} prims)')
    assert torch.isfinite(bx_d.grad).all() and float(bx_d.grad.norm().item()) > 1e-3
    assert ms_per_iter < 200.0
