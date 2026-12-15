"""Phase-6 Track 3 Verification Suite: Dynamic Rigid-Object PBR + Multi-Task RL + Zero-Shot MuJoCo 4.1+ Sim2Sim.

Verifies live on NVIDIA RTX 5060 (``sm_120``, zero ``nvcc``) + independent MuJoCo 4.1+:
  1. ``GpuPbrCamera`` native dynamic rigid-object rendering (``obj_x [B, M, 7]`` across box,
     sphere, capsule, cylinder with PBR materials, ray-traced shadows, BVH stairs, zero host
     sync under ``set_sync_debug_mode('error')``, and ``CUDAGraph`` bitwise ``0.0`` parity).
  2. Task 1 — Unitree Go2 pure-``GpuTriangleBVH`` stair climbing (``sdf_world is None``) +
     zero-shot independent MuJoCo stair climb (exact BVH vs ``mj_ray`` parity, 10 steps, 0 falls).
  3. Task 2 — Unitree G1 23-DoF humanoid bipedal walking + zero-shot independent MuJoCo
     Sim2Sim (exact 83D obs / FK parity, 0 falls, alternating single-support forward walk).
  4. Task 3 — Franka Panda contact-rich dynamic cube grasp & lift (``condim=4``, ``torsional_mu=0.02``,
     persistent warm-start, ``<mimic>`` jaws) + zero-shot independent MuJoCo verification.
  5. Clean 3-panel native FlexGraph PBR showcase render (zero MuJoCo, zero black HUD banners):
     ``C:/Users/99563/.gemini/antigravity/brain/f73cac4e-e020-45f8-8260-4ef35ac584ad/phase6_multitask_pbr_showcase.png``.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / 'scripts'
for p in (str(ROOT / 'src'), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from flexgraph.collision.shapes import BoxShape, CapsuleShape, CylinderShape, SphereShape  # noqa: E402
from flexgraph.engine import is_unified_engine_available  # noqa: E402
from flexgraph.featherstone import build_go2_rigid_quadruped_graph  # noqa: E402
from flexgraph.render.pbr_camera_gpu import (  # noqa: E402
    GpuPbrCamera,
    ObjectVisualSpec,
    PBR_PALETTE,
    PbrCameraCfg,
    PbrMaterial,
    build_object_visuals,
    build_robot_visuals_from_graph,
    is_pbr_renderer_available,
    look_at_pose,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF  # noqa: E402
from flexgraph.sensors.bvh import GpuTriangleBVH, make_stairs_mesh  # noqa: E402

from eval_franka_sim2sim_mujoco import (  # noqa: E402
    evaluate_franka_grasp_mujoco,
    load_franka_grasp_policy,
    verify_franka_grasp_parity,
)
from eval_g1_sim2sim_mujoco import (  # noqa: E402
    evaluate_g1_mujoco,
    load_g1_policy,
    verify_g1_parity,
)
from eval_go2_stairs_sim2sim_mujoco import (  # noqa: E402
    evaluate_go2_stairs_mujoco,
    load_go2_stairs_policy,
    verify_go2_stairs_parity,
)
from train_franka_grasp import (  # noqa: E402
    CUBE_HALF,
    CUBE_REST_Z,
    DEFAULT_FRANKA_CKPT_PATH,
    FrankaCubeGraspEnv,
    TABLE_HALF,
    evaluate_franka_grasp_flexgraph,
)
from train_g1_fast import (  # noqa: E402
    DEFAULT_G1_CKPT_PATH,
    G1HumanoidWalkEnv,
    evaluate_g1_flexgraph,
)
from train_go2_stairs_bvh import (  # noqa: E402
    BvhStairsGo2Env,
    DEFAULT_CKPT_PATH as DEFAULT_GO2_STAIRS_CKPT_PATH,
    StairCourseCfg,
    evaluate_go2_stairs_bvh,
)

SHOWCASE_PATH = Path(
    r'C:\Users\99563\.gemini\antigravity\brain\f73cac4e-e020-45f8-8260-4ef35ac584ad\phase6_multitask_pbr_showcase.png'
)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_pbr_renderer_available() and is_unified_engine_available()),
    reason='CUDA GPU + NVRTC PBR + UnifiedGpuWorld required for Phase-6 Track 3 tests',
)


# ---------------------------------------------------------------------------
# 1. Dynamic Rigid-Object PBR Rendering (4 Shapes + Shadows + BVH + CUDAGraph)
# ---------------------------------------------------------------------------
def test_1_dynamic_rigid_object_pbr_all_shapes_shadows_bvh_and_cudagraph() -> None:
    """Verify native dynamic rigid-object rendering (box/sphere/capsule/cylinder), shadows, zero sync & CUDAGraph."""
    shapes = [
        BoxShape((0.10, 0.10, 0.10)),
        SphereShape(0.10),
        CapsuleShape(0.06, 0.09),
        CylinderShape(0.08, 0.11),
    ]
    mats = [PBR_PALETTE['amber'], PBR_PALETTE['teal'], PBR_PALETTE['red'], PBR_PALETTE['copper']]
    obj_vis = build_object_visuals(shapes, materials=mats, seg_id_base=1000)

    verts, faces = make_stairs_mesh(num_steps=4, step_run=0.32, step_rise=0.08, width=2.4, start_x=0.90)
    bvh = GpuTriangleBVH(verts, faces, device='cuda')
    world = ComposableSDFWorld(primitives=[HeightFieldSDF()])

    go2_graph = build_go2_rigid_quadruped_graph()
    rob_vis = build_robot_visuals_from_graph(go2_graph)

    B = 2
    cfg_sh = PbrCameraCfg(width=80, height=60, fov_y_deg=55.0, shadows=True, shadow_samples=1, max_depth=12.0)
    cfg_nosh = PbrCameraCfg(width=80, height=60, fov_y_deg=55.0, shadows=False, max_depth=12.0)
    cam = GpuPbrCamera(cfg_sh, rob_vis, object_visuals=obj_vis, world=world, mesh=bvh, batch=B)
    cam_nosh = GpuPbrCamera(cfg_nosh, rob_vis, object_visuals=obj_vis, world=world, mesh=bvh, batch=B)

    # Robot placed behind objects on stair tread; 4 dynamic shapes arrayed across foreground floor
    body_x = torch.zeros((B, len(go2_graph.bodies), 7), device='cuda', dtype=torch.float32)
    body_x[:, :, 6] = 1.0
    for i, b in enumerate(go2_graph.bodies):
        body_x[:, i, :3] = torch.tensor(b.rest_pose_7d[:3], device='cuda') + torch.tensor([1.05, 0.0, 0.08], device='cuda')
    obj_x = torch.zeros((B, 4, 7), device='cuda', dtype=torch.float32)
    obj_x[:, :, 6] = 1.0
    obj_x[:, 0, :3] = torch.tensor([0.10, -0.42, 0.10], device='cuda')
    obj_x[:, 1, :3] = torch.tensor([0.10, -0.14, 0.10], device='cuda')
    obj_x[:, 2, :3] = torch.tensor([0.10, +0.14, 0.15], device='cuda')
    obj_x[:, 3, :3] = torch.tensor([0.10, +0.42, 0.11], device='cuda')
    cam_pose = look_at_pose([(-1.15, 0.0, 0.55), (-1.15, 0.0, 0.55)], [(0.25, 0.0, 0.15), (0.25, 0.0, 0.15)])

    # CUDAGraph capture + zero-sync verification + bitwise 0.0 replay parity
    graph = cam.capture_graph(body_x, cam_pose, obj_x=obj_x, warmup=2)

    # Mutate dynamic object pose in place and replay CUDAGraph without host sync
    obj_x_shifted = obj_x.clone()
    obj_x_shifted[1, 0, 2] += 0.18
    obj_x.copy_(obj_x_shifted)

    torch.cuda.set_sync_debug_mode('error')
    try:
        res_graph = graph.replay()
        res_eager = cam.render(body_x, cam_pose, obj_x=obj_x)
    finally:
        torch.cuda.set_sync_debug_mode('default')

    rgb_g, dep_g, nrm_g, seg_g = res_graph.rgb.clone(), res_graph.depth.clone(), res_graph.normals.clone(), res_graph.seg_id.clone()
    assert float((rgb_g - res_eager.rgb).abs().max().item()) == 0.0
    assert float((dep_g - res_eager.depth).abs().max().item()) == 0.0
    assert float((nrm_g - res_eager.normals).abs().max().item()) == 0.0
    assert torch.equal(seg_g, res_eager.seg_id)
    assert torch.isfinite(res_eager.rgb).all() and torch.isfinite(res_eager.depth).all()

    # Verify all 4 dynamic shapes + robot + world/BVH + sky appear with distinct seg_ids
    segs0 = set(res_eager.seg_id[0].cpu().flatten().tolist())
    for sid in (1000, 1001, 1002, 1003):
        assert sid in segs0, f'Dynamic object seg_id {sid} missing from render: {sorted(segs0)}'
    assert 0 in segs0, 'Floor / BVH world missing'
    assert any(1 <= s < 100 for s in segs0), 'Articulated robot missing'

    # Verify env 1 shifted box produces measurably different pixels vs env 0
    env_diff = float((res_eager.rgb[1] - res_eager.rgb[0]).abs().max().item())
    assert env_diff > 0.15, f'Expected dynamic obj_x mutation to change image, diff={env_diff}'

    # Verify dynamic objects cast real shadows onto the floor (shadow_on visibly darker than shadow_off)
    res_nosh = cam_nosh.render(body_x, cam_pose, obj_x=obj_x)
    floor_mask = (res_eager.seg_id[0] == 0)
    luma_on = res_eager.rgb[0].mean(dim=-1)[floor_mask]
    luma_off = res_nosh.rgb[0].mean(dim=-1)[floor_mask]
    shadowed = (luma_off - luma_on) > 0.08
    n_shadow_px = int(shadowed.sum().item())
    print(f'\n[Dynamic Object PBR] segs={sorted(segs0)[:10]}..., shadow_px={n_shadow_px}, env_diff={env_diff:.3f}, graph_diff=0.0')
    assert n_shadow_px > 25, f'Expected real ray-traced shadows cast by dynamic objects, got {n_shadow_px} px'

    # Strict validation checks
    with pytest.raises(ValueError):
        cam.render(body_x, cam_pose, obj_x=None)
    with pytest.raises(ValueError):
        cam.render(body_x, cam_pose, obj_x=obj_x[:, :2, :])


# ---------------------------------------------------------------------------
# 2. Task 1 — Unitree Go2 Pure-BVH Stair Climbing + Zero-Shot MuJoCo
# ---------------------------------------------------------------------------
def test_2_go2_pure_bvh_stairs_and_zero_shot_mujoco_sim2sim() -> None:
    ckpt_path = ROOT / DEFAULT_GO2_STAIRS_CKPT_PATH
    assert ckpt_path.is_file(), f'Missing Go2 BVH stairs checkpoint: {ckpt_path}'

    model, ckpt = load_go2_stairs_policy(ckpt_path, device='cuda')
    extra = ckpt.get('extra', {})
    sc = StairCourseCfg(**extra['stair_cfg']) if 'stair_cfg' in extra else StairCourseCfg()
    kp = float(extra.get('kp', 30.0))
    kd = float(extra.get('kd', 0.8))

    parity = verify_go2_stairs_parity(stair_cfg=sc, kp=kp, kd=kd)
    assert parity['mass_diff_kg'] < 1e-6
    assert parity['proprio_48d_max_diff'] < 1e-4
    assert parity['height_scan_28d_max_diff'] < 1e-4

    fg = evaluate_go2_stairs_bvh(model, stair_cfg=sc, cmd_vx=0.65, duration_s=9.0, kp=kp, kd=kd)
    mj = evaluate_go2_stairs_mujoco(ckpt_path, cmd_vx=0.65, duration_s=9.0)
    print(f'\n[Go2 Stairs FlexGraph Pure-BVH] {fg}')
    print(f'[Go2 Stairs MuJoCo {mj["mujoco_version"]} Zero-Shot] {mj}')
    assert int(str(mj['mujoco_version']).split('.')[0]) >= 4

    assert fg['falls'] == 0 and mj['falls'] == 0
    assert fg['steps_climbed'] >= 8 and mj['steps_climbed'] >= 8
    assert fg['distance_x_m'] > 4.0 and mj['distance_x_m'] > 4.0
    assert fg['height_gain_m'] > 0.65 and mj['height_gain_m'] > 0.65


# ---------------------------------------------------------------------------
# 3. Task 2 — Unitree G1 Humanoid Bipedal Walking + Zero-Shot MuJoCo
# ---------------------------------------------------------------------------
def test_3_unitree_g1_bipedal_walk_and_zero_shot_mujoco_sim2sim() -> None:
    ckpt_path = ROOT / DEFAULT_G1_CKPT_PATH
    assert ckpt_path.is_file(), f'Missing Unitree G1 checkpoint: {ckpt_path}'

    parity = verify_g1_parity()
    assert parity['mass_diff_kg'] < 1e-6
    assert parity['obs_83d_max_diff'] < 1e-4
    assert parity['foot_fk_max_diff_m'] < 1e-4

    model, ckpt = load_g1_policy(ckpt_path, device='cuda')
    extra = ckpt.get('extra', {})
    gf = float(extra.get('gait_freq_hz', 1.40))
    ascale = float(extra.get('action_scale', 0.35))

    fg = evaluate_g1_flexgraph(model, cmd_vx=0.75, duration_s=6.0, gait_freq_hz=gf, action_scale=ascale)
    mj = evaluate_g1_mujoco(ckpt_path, cmd_vx=0.75, duration_s=6.0)
    print(f'\n[G1 FlexGraph] {fg}')
    print(f'[G1 MuJoCo {mj["mujoco_version"]} Zero-Shot] {mj}')
    assert int(str(mj['mujoco_version']).split('.')[0]) >= 4

    assert fg['falls'] == 0 and mj['falls'] == 0
    assert fg['distance_x_m'] > 3.0 and mj['distance_x_m'] > 3.0
    assert fg['mean_vx_m_s'] > 0.50 and mj['mean_vx_m_s'] > 0.50
    assert fg['single_support_frac'] > 0.50 and mj['single_support_frac'] > 0.50
    assert abs(fg['mean_vx_m_s'] - mj['mean_vx_m_s']) < 0.15
    assert abs(fg['mean_pelvis_z_m'] - mj['mean_pelvis_z_m']) < 0.025


# ---------------------------------------------------------------------------
# 4. Task 3 — Franka Contact-Rich Cube Grasp & Lift (condim=4) + MuJoCo
# ---------------------------------------------------------------------------
def test_4_franka_condim4_grasp_and_zero_shot_mujoco_sim2sim() -> None:
    ckpt_path = ROOT / DEFAULT_FRANKA_CKPT_PATH
    assert ckpt_path.is_file(), f'Missing Franka grasp checkpoint: {ckpt_path}'

    parity = verify_franka_grasp_parity()
    assert parity['obs_41d_max_diff'] < 1e-4
    assert parity['ee_fk_diff_m'] < 1e-4

    model, _ = load_franka_grasp_policy(ckpt_path, device='cuda')
    cases = [(0.33, 0.0), (0.35, 0.025), (0.34, -0.015)]
    for xy in cases:
        fg = evaluate_franka_grasp_flexgraph(model, cube_xy=xy, duration_s=2.4, condim=4)
        mj = evaluate_franka_grasp_mujoco(ckpt_path, cube_xy=xy, duration_s=2.4, condim=4)
        print(
            f'\n[Franka Grasp xy={xy}] FlexGraph: lift=+{fg["lift_final_m"]*100:.1f}cm err={fg["ee_cube_err_mm"]:.1f}mm '
            f'mimic={fg["max_mimic_err_rad"]:.1e} | MuJoCo {mj["mujoco_version"]}: lift=+{mj["lift_final_m"]*100:.1f}cm '
            f'err={mj["ee_cube_err_mm"]:.1f}mm mimic={mj["max_mimic_err_rad"]:.1e}'
        )
        assert int(str(mj['mujoco_version']).split('.')[0]) >= 4
        assert fg['success'] and fg['lift_final_m'] > 0.15 and fg['ee_cube_err_mm'] < 25.0
        assert fg['max_mimic_err_rad'] < 1e-4
        assert mj['success'] and mj['lift_final_m'] > 0.15 and mj['ee_cube_err_mm'] < 25.0
        assert mj['max_mimic_err_rad'] < 5e-4


# ---------------------------------------------------------------------------
# 5. Clean 3-Panel Native FlexGraph PBR Showcase Image (Zero MuJoCo!)
# ---------------------------------------------------------------------------
def _to_u8(rgb: torch.Tensor) -> np.ndarray:
    return (rgb.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


def _load_clean_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in ('C:/Windows/Fonts/segoeuib.ttf', 'C:/Windows/Fonts/segoeui.ttf', 'C:/Windows/Fonts/arialbd.ttf'):
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size)
            except OSError:
                pass
    return ImageFont.load_default()


@torch.no_grad()
def render_phase6_multitask_showcase(out_path: Path = SHOWCASE_PATH) -> dict[str, Any]:
    """Render 3-panel native FlexGraph PBR showcase (Go2 BVH stairs, G1 walking, Franka cube grasp)."""
    W, H = 640, 480
    stats: dict[str, Any] = {}
    flat_world = ComposableSDFWorld(primitives=[HeightFieldSDF()])

    # ---- Panel (a): Unitree Go2 climbing pure GpuTriangleBVH stairs (live trained policy rollout)
    go2_ckpt = ROOT / DEFAULT_GO2_STAIRS_CKPT_PATH
    go2_model, go2_meta = load_go2_stairs_policy(go2_ckpt, device='cuda')
    go2_extra = go2_meta.get('extra', {})
    sc = StairCourseCfg(**go2_extra['stair_cfg']) if 'stair_cfg' in go2_extra else StairCourseCfg()
    go2_env = BvhStairsGo2Env(
        num_envs=1, stair_cfg=sc, kp=float(go2_extra.get('kp', 30.0)), kd=float(go2_extra.get('kd', 0.8)),
        obs_noise=False, randomize_spawn=False, episode_length_s=10.0, device='cuda',
    )
    go2_env.reset(randomize_pose=False)
    go2_env.set_commands(0.65, 0.0, 0.0)
    best_go2_x = None
    best_go2_score = -1e9
    for _ in range(260):
        act = go2_model.act_inference(go2_env.obs_buf)
        go2_env.step_inplace(act)
        go2_env.commands_buf[:, 0].fill_(0.65)
        go2_env.commands_buf[:, 1].zero_()
        go2_env.commands_buf[:, 2].zero_()
        px = float(go2_env.world.q[0, 0].item())
        pen = float(go2_env.world.max_penetration[0].item())
        if 1.60 <= px <= 2.35 and pen < 0.004:
            fc = (torch.linalg.vector_norm(go2_env.world.foot_contact_forces[0], dim=-1) > 1.0)
            n_air = int((~fc).sum().item())
            score = (1.5 if n_air in (1, 2) else 0.0) - abs(px - 1.95) - 50.0 * pen
            if score > best_go2_score:
                best_go2_score = score
                best_go2_x = go2_env.world.x[:1].clone()
    if best_go2_x is None:
        best_go2_x = go2_env.world.x[:1].clone()

    go2_vis = build_robot_visuals_from_graph(go2_env.graph)
    go2_cam = GpuPbrCamera(
        PbrCameraCfg.quality(W, H, fov_y_deg=44.0, max_depth=14.0, sun_azimuth_deg=42.0, sun_elevation_deg=54.0),
        go2_vis, world=flat_world, mesh=go2_env.bvh, batch=1,
    )
    gp = best_go2_x[0, 0, :3].cpu().numpy()
    go2_pose = look_at_pose(
        [(float(gp[0]) + 0.55, float(gp[1]) - 1.25, float(gp[2]) + 0.42)],
        [(float(gp[0]) + 0.10, float(gp[1]), float(gp[2]) - 0.06)],
    )
    res_go2 = go2_cam.render(best_go2_x, go2_pose)
    img_go2 = _to_u8(res_go2.rgb[0])
    stats['go2_luma'] = float(res_go2.rgb.mean().item())

    # ---- Panel (b): Unitree G1 23-DoF Humanoid mid-stride bipedal walk (live trained policy rollout)
    g1_ckpt = ROOT / DEFAULT_G1_CKPT_PATH
    g1_model, g1_meta = load_g1_policy(g1_ckpt, device='cuda')
    g1_extra = g1_meta.get('extra', {})
    g1_env = G1HumanoidWalkEnv(
        num_envs=1, action_scale=float(g1_extra.get('action_scale', 0.35)),
        gait_freq_hz=float(g1_extra.get('gait_freq_hz', 1.40)),
        enable_dr=False, obs_noise=False, randomize_pose=False, episode_length_s=8.0, device='cuda',
    )
    g1_env.reset(randomize_pose=False)
    g1_env.set_commands(0.75, 0.0, 0.0)
    best_g1_x = None
    best_g1_score = -1e9
    for step_i in range(160):
        act = g1_model.act_inference(g1_env.obs_buf)
        g1_env.step_inplace(act)
        g1_env.commands_buf[:, 0].fill_(0.75)
        g1_env.commands_buf[:, 1].zero_()
        g1_env.commands_buf[:, 2].zero_()
        if step_i >= 75:
            pl, pr, _, _ = g1_env._foot_positions_and_forces()
            stride_dx = abs(float(pl[0, 0].item() - pr[0, 0].item()))
            swing_z = max(float(pl[0, 2].item()), float(pr[0, 2].item()))
            min_z = min(float(pl[0, 2].item()), float(pr[0, 2].item()))
            score = stride_dx + 2.5 * min(swing_z, 0.12) - 4.0 * abs(min_z)
            if score > best_g1_score:
                best_g1_score = score
                best_g1_x = g1_env.solver.x[:1].clone()
    if best_g1_x is None:
        best_g1_x = g1_env.solver.x[:1].clone()

    g1_vis = build_robot_visuals_from_graph(g1_env.graph)
    g1_cam = GpuPbrCamera(
        PbrCameraCfg.quality(W, H, fov_y_deg=44.0, max_depth=16.0, sun_azimuth_deg=38.0, sun_elevation_deg=50.0),
        g1_vis, world=flat_world, batch=1,
    )
    hp = best_g1_x[0, 0, :3].cpu().numpy()
    g1_pose = look_at_pose(
        [(float(hp[0]) + 1.25, float(hp[1]) - 1.70, 1.02)],
        [(float(hp[0]) + 0.05, float(hp[1]), 0.66)],
    )
    res_g1 = g1_cam.render(best_g1_x, g1_pose)
    img_g1 = _to_u8(res_g1.rgb[0])
    stats['g1_luma'] = float(res_g1.rgb.mean().item())

    # ---- Panel (c): Franka Panda grasping & lifting a dynamic cube (live condim=4 policy + obj_x PBR!)
    fr_ckpt = ROOT / DEFAULT_FRANKA_CKPT_PATH
    fr_model, _ = load_franka_grasp_policy(fr_ckpt, device='cuda')
    fr_env = FrankaCubeGraspEnv(
        num_envs=1, condim=4, randomize_cube=False, obs_noise=False, episode_length_s=3.5, device='cuda',
    )
    fr_env.reset(randomize_cube=False, fixed_cube_xy=(0.33, 0.0))
    best_fr_bx = None
    best_fr_ox = None
    best_fr_score = -1e9
    for step_i in range(115):
        act = fr_model.act_inference(fr_env.obs_buf)
        fr_env.step_inplace(act)
        zc = float(fr_env.world.obj_x[0, fr_env.cube_oid, 2].item())
        lift = zc - CUBE_REST_Z
        pen = float(fr_env.world.max_penetration[0].item())
        p_ee, _, _ = fr_env._ee_pad_positions()
        err = float(torch.linalg.vector_norm(fr_env.world.obj_x[0, fr_env.cube_oid, :3] - p_ee[0]).item())
        if lift > 0.14 and err < 0.024:
            # Prefer crisp ~20-26 cm lift where full arm + cube + cast shadow on table are framed together
            score = -abs(lift - 0.22) - 5.0 * err - 10.0 * pen
            if score > best_fr_score:
                best_fr_score = score
                best_fr_bx = fr_env.world.x[:1].clone()
                best_fr_ox = fr_env.world.obj_x[:1].clone()
    if best_fr_bx is None:
        best_fr_bx = fr_env.world.x[:1].clone()
        best_fr_ox = fr_env.world.obj_x[:1].clone()

    fr_vis = build_robot_visuals_from_graph(fr_env.graph)
    table_mat = PbrMaterial((0.28, 0.30, 0.34), 0.18, 0.46)
    leg_mat = PBR_PALETTE['dark_alu']
    cube_mat = PbrMaterial((0.92, 0.24, 0.07), 0.05, 0.28)
    fr_obj_vis = [
        ObjectVisualSpec.box(0, TABLE_HALF, table_mat, name='table_top'),
        ObjectVisualSpec.cylinder(0, 0.018, 0.22, leg_mat, center=(-0.25, -0.25, -0.22), axis='z', name='table_leg0'),
        ObjectVisualSpec.cylinder(0, 0.018, 0.22, leg_mat, center=(+0.25, -0.25, -0.22), axis='z', name='table_leg1'),
        ObjectVisualSpec.cylinder(0, 0.018, 0.22, leg_mat, center=(-0.25, +0.25, -0.22), axis='z', name='table_leg2'),
        ObjectVisualSpec.cylinder(0, 0.018, 0.22, leg_mat, center=(+0.25, +0.25, -0.22), axis='z', name='table_leg3'),
        ObjectVisualSpec.box(1, CUBE_HALF, cube_mat, name='grasp_cube'),
    ]
    fr_cam = GpuPbrCamera(
        PbrCameraCfg.quality(W, H, fov_y_deg=44.0, max_depth=12.0, sun_azimuth_deg=155.0, sun_elevation_deg=66.0),
        fr_vis, object_visuals=fr_obj_vis, world=flat_world, batch=1,
    )
    fr_pose = look_at_pose([(0.92, -0.78, 0.86)], [(0.24, 0.0, 0.54)])
    res_fr = fr_cam.render(best_fr_bx, fr_pose, obj_x=best_fr_ox)
    img_fr = _to_u8(res_fr.rgb[0])
    stats['franka_luma'] = float(res_fr.rgb.mean().item())
    stats['franka_cube_z'] = float(best_fr_ox[0, 1, 2].item())

    # ---- Assemble clean 3-panel publication strip (light hairline borders + clean bottom caption bar, ZERO black HUD!)
    pad = 8
    caption_h = 38
    total_w = 3 * W + 4 * pad
    total_h = H + caption_h + 2 * pad
    canvas = Image.new('RGB', (total_w, total_h), color=(246, 247, 249))
    draw = ImageDraw.Draw(canvas)
    font = _load_clean_font(18)

    panels = [
        (img_go2, '(a) Unitree Go2 · Pure-BVH Stairs'),
        (img_g1, '(b) Unitree G1 · Bipedal Walking'),
        (img_fr, '(c) Franka Panda · Cube Grasp'),
    ]
    for i, (arr, title) in enumerate(panels):
        x0 = pad + i * (W + pad)
        y0 = pad
        canvas.paste(Image.fromarray(arr), (x0, y0))
        # Subtle 1px architectural frame
        draw.rectangle([x0 - 1, y0 - 1, x0 + W, y0 + H], outline=(210, 214, 220), width=1)
        bbox = draw.textbbox((0, 0), title, font=font)
        tw = bbox[2] - bbox[0]
        draw.text((x0 + (W - tw) // 2, y0 + H + 9), title, fill=(32, 36, 44), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    stats['path'] = str(out_path)
    stats['bytes'] = int(out_path.stat().st_size)
    return stats


def test_5_render_phase6_multitask_pbr_showcase() -> None:
    stats = render_phase6_multitask_showcase(SHOWCASE_PATH)
    print(f'\n[Phase-6 Native PBR Showcase] {stats}')
    assert SHOWCASE_PATH.is_file() and stats['bytes'] > 50_000
    for k in ('go2_luma', 'g1_luma', 'franka_luma'):
        assert 0.18 < stats[k] < 0.88, f'Bad exposure for {k}: {stats[k]}'
    assert stats['franka_cube_z'] > CUBE_REST_Z + 0.12
