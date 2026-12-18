"""Render a minimalist 16:9 background video of 20 parallel 6-segment LiDAR worm robots training.

Clean architectural studio floor, soft lighting, subtle 0.50 m grid lines, zero HUD/text,
zero gaudy colors — designed specifically as a calm PPT / keynote background loop.

Outputs:
  - runs/advisor_keynote_2026/bg_parallel_worms_training.mp4  (1280x720, 25 fps, 8.0 s, H.264)
  - runs/advisor_keynote_2026/bg_parallel_worms_poster.png    (t = 4.0 s full-res frame)
  - runs/advisor_keynote_2026/bg_parallel_worms_qa.png        (1x3 contact sheet: t = 0, 4, 8 s)
"""
from __future__ import annotations

from dataclasses import replace
import faulthandler
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

faulthandler.enable()

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = REPO_ROOT / "src"
for _p in (_SCRIPT_DIR, _SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from flexgraph.engine.integrated_head_v2 import _apply_overhang_gravity_torques, _load_v2_assets
from flexgraph.engine.v2_multiterrain_traversal import _load_policy_with_meta, _pin_4terrain_bench_profiles
from flexgraph.engine.v2_rl_terrain_env import V2_TERRAIN_NAMES_4, V2MultiTerrainRLEnv
from flexgraph.math3d import quat_rotate
from flexgraph.render.mesh_textures import (
    PbrTextureSet,
    TextureAtlas,
    TriangleMeshAsset,
    _height_to_normal,
    _periodic_fbm,
    compute_face_tangents,
    make_matte_rubber_texture,
    make_studio_softbox_hdri,
)
from flexgraph.render import create_pbr_camera
from flexgraph.render.pbr_camera_gpu import (
    DeformableMeshSpec,
    MeshVisualSpec,
    PbrCameraCfg,
    PbrMaterial,
    look_at_pose,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from record_4terrain_interaction import (
    _fill_tendon_and_steel_bands,
    _make_robot_visuals_and_deform_setup,
    make_anodized_black_plate_texture,
)

OUT_DIR = REPO_ROOT / "runs" / "advisor_keynote_2026"
DEFAULT_CKPT = REPO_ROOT / "runs" / "v2_rl_multiterrain_cot_adapt2" / "best.pt"

N_ROWS = 4
N_COLS = 5
N_ROBOTS = N_ROWS * N_COLS  # 20 parallel training worms
COL_SPACING_M = 1.40
ROW_SPACING_M = 0.64

VID_W = 1280
VID_H = 720
VID_FPS = 25
REC_POLICY_STEPS = 134  # 134 * 0.06 s = 8.04 s -> ~402 ticks @ 50 Hz -> keep 200 frames @ 25 fps
TARGET_FRAMES = 200


def _rollout_swarm(dev: torch.device) -> tuple[Any, dict[str, Any], np.ndarray, np.ndarray]:
    print(f"[1/3] Running live {N_ROBOTS}-robot parallel GPU rollout (domain_rand=True, noise=True)...", flush=True)
    model, _ = _load_policy_with_meta(DEFAULT_CKPT, dev)
    manifest, _ = _load_v2_assets()

    env = V2MultiTerrainRLEnv(
        n=N_ROBOTS, device=dev, episode_seconds=16.0, physics_dt_s=0.001,
        yaw_action_limit_deg=29.0, reward_mode="min_cot",
        terrain_names=V2_TERRAIN_NAMES_4, domain_rand=True, noise=True, seed=2026,
    )
    _pin_4terrain_bench_profiles(env)
    env.reset()

    gen = torch.Generator(device=dev).manual_seed(20261216)

    def step_with_noise(noise_std: float, rec_x: list[np.ndarray] | None, rec_q: list[np.ndarray] | None, tick_ctr: list[int]) -> None:
        with torch.no_grad():
            a_det = model.action(env.history)
        a_noisy = (a_det + noise_std * torch.randn(a_det.shape, generator=gen, device=dev, dtype=a_det.dtype)).clamp(-1.0, 1.0)
        tc, yc, uc = env.map_action(a_noisy)
        c = env.core
        env.servo_des.copy_(tc.clamp(env.ten_lo, env.ten_hi))
        env.yaw_des.copy_(yc.clamp(-env.yaw_span, env.yaw_span))
        env.prev_action.copy_(uc)
        com_before = c.x[:, :12, :3].mean(dim=1).clone()
        slip_acc = torch.zeros(N_ROBOTS, device=dev, dtype=env.dtype)
        pow_acc = torch.zeros(N_ROBOTS, device=dev, dtype=env.dtype)
        for _ in range(env.ticks_per_action):
            env._step_actuator_tick(tc, yc)
            c.advance_steps(env.steps_per_tick)
            _apply_overhang_gravity_torques(c, env.sensor_dt)
            if rec_x is not None and rec_q is not None:
                if tick_ctr[0] % 2 == 0 and len(rec_x) < TARGET_FRAMES:
                    rec_x.append(c.x.detach().cpu().numpy().astype(np.float32))
                    rec_q.append(np.degrees(c.servo.detach().cpu().numpy()).astype(np.float32))
                tick_ctr[0] += 1
            slip_acc.add_(torch.linalg.vector_norm(c.last_slip, dim=-1).mean(dim=(1, 2)))
            ten_p = (c.tension.reshape(N_ROBOTS, 12, 2).mean(dim=-1) * env.dq_ten.abs() * 0.0235).sum(dim=-1)
            yaw_p = (c.last_yaw_torque.abs() * env.dq_yaw.abs()).sum(dim=-1)
            pow_acc.add_(ten_p + yaw_p)
            env._compute_sensors_and_targets(update_dq=True)
        com_after = c.x[:, :12, :3].mean(dim=1)
        vx_fwd = -(com_after[:, 0] - com_before[:, 0]) / env.policy_dt
        vy_lat = (com_after[:, 1] - com_before[:, 1]) / env.policy_dt
        env.last_vx.copy_(vx_fwd)
        env.last_vy.copy_(vy_lat)
        env.filt_vel.mul_(0.60).add_(0.40 * torch.stack((vx_fwd, vy_lat, c.v[:, 11, 5]), dim=-1))
        mean_slip = slip_acc / float(env.ticks_per_action)
        env.last_slip_ratio.copy_((mean_slip / (vx_fwd.abs() + 0.06)).clamp(0.0, 2.5))
        env.last_rut_m.copy_(c.soil_sinkage.mean(dim=(1, 2)))
        env.last_power_w.copy_(pow_acc / float(env.ticks_per_action))
        lf, _, _, _ = env._compute_sensors_and_targets(update_dq=False)
        env.history[:, :-1].copy_(env.history[:, 1:].clone())
        env.history[:, -1].copy_(lf)

    # Staggered warmups so every robot starts at a distinct organic gait phase
    warm_ctr = [0]
    for k in range(32):
        # Mix deterministic phase kick per env via extra exploration noise
        step_with_noise(0.24 if k < 20 else 0.16, None, None, warm_ctr)

    rec_x: list[np.ndarray] = []
    rec_q: list[np.ndarray] = []
    tick_ctr = [0]
    t0 = time.perf_counter()
    for _ in range(REC_POLICY_STEPS):
        step_with_noise(0.14, rec_x, rec_q, tick_ctr)
        if len(rec_x) >= TARGET_FRAMES:
            break

    x_seq = np.stack(rec_x[:TARGET_FRAMES], axis=0)  # [T, N, D, 7]
    q_seq = np.stack(rec_q[:TARGET_FRAMES], axis=0)  # [T, N, 12]
    disp = -(x_seq[-1, :, :12, 0].mean(axis=1) - x_seq[0, :, :12, 0].mean(axis=1)) * 100.0
    print(
        f"      Rollout complete in {time.perf_counter() - t0:.1f} s | "
        f"frames={x_seq.shape[0]} | disp range=[{disp.min():.1f}, {disp.max():.1f}] cm (mean={disp.mean():.1f} cm)",
        flush=True,
    )
    return env.core, manifest, x_seq, q_seq


def _render_swarm_video(
    core: Any,
    manifest: dict[str, Any],
    x_seq: np.ndarray,
    q_seq: np.ndarray,
    dev: torch.device,
) -> tuple[Path, Path, Path]:
    print(f"[2/3] Building instanced {N_ROBOTS}-robot calm studio scene...", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    strip_nodes = core.nodes.detach().cpu().numpy().astype(np.int64)
    transforms = core.transforms.detach().cpu().numpy().astype(np.float64)
    anchors = core.anchors.detach().cpu().numpy().astype(np.float64)
    guides = core.guides.detach().cpu().numpy().astype(np.float64)
    mounts = core.mounts.detach().cpu().numpy().astype(np.float64)

    # Minimalist calm architectural textures (soft pale cool-gray matte floor + subtle 0.50 m grid)
    S = 1024
    rng = np.random.default_rng(202607)
    n_streak = _periodic_fbm(S, base_px=128, base_py=16, octaves=3, rng=rng, persistence=0.55)
    n_fine = _periodic_fbm(S, base_px=96, base_py=96, octaves=3, rng=rng, persistence=0.55)
    g_soft = np.clip(rng.normal(0.0, 1.0, (S, S)).astype(np.float32), -2.2, 2.2) * 0.018
    u = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    uu, vv = np.meshgrid(u, u, indexing="xy")

    albedo_r = np.full((S, S, 3), 0.13, dtype=np.float32)
    rough_r = np.full((S, S), 0.44, dtype=np.float32)
    metal_r = np.zeros((S, S), dtype=np.float32)
    height_r = np.zeros((S, S), dtype=np.float32)
    _fill_tendon_and_steel_bands(albedo_r, rough_r, metal_r, height_r, uu, vv, n_streak, g_soft)
    ribbon_tex = PbrTextureSet(
        name="studio_ribbons",
        albedo=np.ascontiguousarray(albedo_r, dtype=np.float32),
        roughness=np.ascontiguousarray(rough_r, dtype=np.float32),
        normal=np.ascontiguousarray(_height_to_normal(height_r, strength=0.60), dtype=np.float32),
        metallic=np.ascontiguousarray(metal_r, dtype=np.float32),
    )

    grain = 0.985 + 0.018 * (n_fine - 0.5) + 0.10 * g_soft
    gx_l = np.minimum(uu * 4.0 % 1.0, 1.0 - (uu * 4.0 % 1.0))
    gy_l = np.minimum(vv * 4.0 % 1.0, 1.0 - (vv * 4.0 % 1.0))
    g_mask = np.clip((0.012 - np.minimum(gx_l, gy_l)) / 0.012, 0.0, 1.0)
    albedo_f = np.clip(
        np.stack([
            0.920 * grain - 0.048 * g_mask,
            0.935 * grain - 0.045 * g_mask,
            0.955 * grain - 0.040 * g_mask,
        ], axis=-1),
        0.72, 0.98,
    ).astype(np.float32)
    floor_tex = PbrTextureSet(
        name="calm_floor",
        albedo=np.ascontiguousarray(albedo_f, dtype=np.float32),
        roughness=np.ascontiguousarray(np.clip(0.68 + 0.05 * g_mask, 0.58, 0.80), dtype=np.float32),
        normal=np.ascontiguousarray(_height_to_normal((0.04 * n_fine - 0.06 * g_mask).astype(np.float32), strength=0.22), dtype=np.float32),
        metallic=np.zeros((S, S), dtype=np.float32),
    )
    atlas = TextureAtlas(
        textures=[make_anodized_black_plate_texture(1024), make_matte_rubber_texture(1024), ribbon_tex, floor_tex],
        tex_size=1024,
    )

    # Wheel pose computation vectorized over all 20 robots
    wheel_mid_nids = [int(strip_nodes[8 * s + st, 4]) for s in range(6) for st in (6, 5)]
    wheel_seg_ids = [s for s in range(6) for _ in (0, 1)]
    mid_t = torch.tensor(wheel_mid_nids, device=dev, dtype=torch.long)
    seg_t = torch.tensor(wheel_seg_ids, device=dev, dtype=torch.long)
    seg_mid_rest = 0.5 * (core.rest[0, 0:12:2, :3] + core.rest[0, 1:12:2, :3])
    w_rel_pair = torch.stack((
        torch.tensor(manifest["wheel_left_rel_seg_mid_w"], device=dev, dtype=core.dtype),
        torch.tensor(manifest["wheel_right_rel_seg_mid_w"], device=dev, dtype=core.dtype),
    ), dim=0)
    delta_w_loc = (seg_mid_rest[seg_t] + w_rel_pair.repeat(6, 1) - core.rest[0, mid_t, :3]).contiguous()

    def _wheel_poses_batch(x_b: np.ndarray) -> np.ndarray:
        xt = torch.from_numpy(x_b).to(device=dev, dtype=core.dtype)  # [N, D, 7]
        qa, qb = xt[:, 0:12:2, 3:7], xt[:, 1:12:2, 3:7]
        dot = (qa * qb).sum(dim=-1, keepdim=True)
        q_seg = qa + torch.where(dot < 0.0, -qb, qb)
        q_seg = q_seg / torch.linalg.vector_norm(q_seg, dim=-1, keepdim=True).clamp_min(1e-9)
        q_w = q_seg[:, seg_t, :]
        p_w = xt[:, mid_t, :3] + quat_rotate(q_w, delta_w_loc[None])
        return torch.cat((p_w.float(), q_w.float()), dim=-1).detach().cpu().numpy()

    # Grid slot assignments (4 rows x 5 cols) anchored at frame-0 CoM of each robot
    slots_xy = np.zeros((N_ROBOTS, 2), dtype=np.float32)
    idx_r = 0
    for r in range(N_ROWS):
        for c_i in range(N_COLS):
            # Mild natural row stagger so grid reads organically as parallel training
            stagger_x = 0.22 * ((r % 2) - 0.5)
            slots_xy[idx_r, 0] = (c_i - 0.5 * (N_COLS - 1)) * COL_SPACING_M + stagger_x
            slots_xy[idx_r, 1] = (r - 0.5 * (N_ROWS - 1)) * ROW_SPACING_M
            idx_r += 1
    xy0 = x_seq[0, :, :12, :2].mean(axis=1)  # [N, 2]
    offsets_xy = slots_xy - xy0  # [N, 2]

    # Single template robot rig (animate_horns=False -> 24 bodies/robot: 12 plates + 12 wheels)
    wp0_all = _wheel_poses_batch(x_seq[0])
    wheel_r = float(manifest.get("wheel_radius_m", 0.0115))
    z_floor = float(np.median(wp0_all[:, :, 2].min(axis=1)) - wheel_r)

    dummy_payload = {
        "robot_model": "integrated_head_v2",
        "num_plates": np.array(12, dtype=np.int32),
        "wheel_poses": wp0_all[0:1],  # omitting q_tendon sets animate_horns=False (24 bodies)
    }
    tpl = _make_robot_visuals_and_deform_setup(
        "integrated_head_v2", dummy_payload, mounts, strip_nodes, transforms, anchors, guides, atlas
    )
    bodies_per = int(tpl["n_bodies"])  # 24
    assert bodies_per == 24
    v_per = int(tpl["rib_uvs"].shape[0])

    # Instance template across all 20 robots (GpuPbrCamera deduplicates shared mesh BVHs automatically)
    all_link_vis = []
    all_mesh_vis = []
    all_faces = []
    all_uvs = []
    for k in range(N_ROBOTS):
        b_off = k * bodies_per
        for lv in tpl["link_vis"]:
            base_seg = int(lv.seg_id) if lv.seg_id is not None else int(lv.body_id) + 1
            all_link_vis.append(replace(lv, body_id=int(lv.body_id) + b_off, seg_id=base_seg + b_off))
        for mv in tpl["mesh_vis"]:
            if mv.owner_kind == "body":
                all_mesh_vis.append(replace(mv, owner_id=int(mv.owner_id) + b_off, seg_id=int(mv.seg_id) + b_off))
            else:
                all_mesh_vis.append(mv)
        all_faces.append(tpl["rib_faces"] + (k * v_per))
        all_uvs.append(tpl["rib_uvs"])

    # Large calm 24m x 24m floor mesh (uv scale 0.5 -> 4 tiles per UV unit => 0.50 m grid lines)
    xs = np.linspace(-12.0, 12.0, 25, dtype=np.float32)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    verts_f = np.stack([gx, gy, np.full_like(gx, z_floor)], axis=-1).reshape(-1, 3).astype(np.float32)
    uvs_f = np.stack([gx * 0.50, gy * 0.50], axis=-1).reshape(-1, 2).astype(np.float32)
    faces_f = []
    for i in range(24):
        for j in range(24):
            a, b, c_i, d_i = i * 25 + j, (i + 1) * 25 + j, (i + 1) * 25 + (j + 1), i * 25 + (j + 1)
            faces_f.extend([(a, b, c_i), (a, c_i, d_i)])
    f_arr = np.ascontiguousarray(faces_f, dtype=np.int32)
    floor_mesh = TriangleMeshAsset(
        name="calm_arena_floor", vertices=verts_f, faces=f_arr, uvs=uvs_f,
        tangents=compute_face_tangents(verts_f, f_arr, uvs_f),
    )
    floor_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.72).with_texture(
        atlas.texture_id("calm_floor"), uv_scale=(1.0, 1.0), normal_strength=0.22
    )
    all_mesh_vis.append(MeshVisualSpec.static(floor_mesh, floor_mat, seg_id=0))

    rib_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.16, roughness=0.40).with_texture(
        atlas.texture_id("studio_ribbons"), uv_scale=(1.0, 1.0), normal_strength=0.58
    )
    deform_spec = DeformableMeshSpec(
        faces=np.concatenate(all_faces, axis=0).astype(np.int32),
        num_vertices=N_ROBOTS * v_per,
        material=rib_mat,
        uvs=np.concatenate(all_uvs, axis=0).astype(np.float32),
        seg_id=2000,
        two_sided=True,
    )
    hdri = make_studio_softbox_hdri(width=256, height=128, intensity=1.18)
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=z_floor - 0.30, mat_id=0)])
    cfg = PbrCameraCfg(
        width=VID_W, height=VID_H, fov_y_deg=32.0, supersample=2,
        shadow_samples=4, ao_samples=4, ao_radius=0.14, sun_angular_deg=4.0,
        sun_azimuth_deg=130.0, sun_elevation_deg=38.0,
        sun_intensity=2.40, sun_color=(1.0, 0.97, 0.93),
        fill_intensity=0.42, fill_color=(0.86, 0.91, 0.98),
        ambient_scale=0.68, exposure=1.08, fog_density=0.025,
    )
    cam = create_pbr_camera(
        cfg, all_link_vis,
        backend="auto",
        mesh_visuals=all_mesh_vis,
        deformable_mesh=deform_spec,
        texture_atlas=atlas,
        hdri=hdri,
        world=world,
        batch=1,
        device=dev,
    )

    body_np = np.zeros((N_ROBOTS * bodies_per, 7), dtype=np.float32)
    rib_np = np.zeros((N_ROBOTS * v_per, 3), dtype=np.float32)
    body_t = torch.empty((1, N_ROBOTS * bodies_per, 7), device=dev, dtype=torch.float32)
    deform_t = torch.empty((1, N_ROBOTS * v_per, 3), device=dev, dtype=torch.float32)

    mp4_path = OUT_DIR / "bg_parallel_worms_training.mp4"
    poster_path = OUT_DIR / "bg_parallel_worms_poster.png"
    qa_path = OUT_DIR / "bg_parallel_worms_qa.png"

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VID_W}x{VID_H}", "-r", str(VID_FPS), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.1",
        "-crf", "21", "-movflags", "+faststart", str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    qa_idx = {0, TARGET_FRAMES // 2, TARGET_FRAMES - 1}
    qa_snaps: list[tuple[int, np.ndarray]] = []
    t0 = time.perf_counter()

    for fi in range(x_seq.shape[0]):
        x_f = x_seq[fi].copy()  # [N, D, 7]
        wp_f = _wheel_poses_batch(x_f)
        x_f[:, :, :2] += offsets_xy[:, None, :]
        wp_f[:, :, :2] += offsets_xy[:, None, :]

        for k in range(N_ROBOTS):
            b0 = k * bodies_per
            body_np[b0 : b0 + 12] = x_f[k, :12]
            body_np[b0 + 12 : b0 + 24] = wp_f[k]
            v0 = k * v_per
            rib_np[v0 : v0 + v_per] = tpl["eval_ribs"](x_f[k], 0)

        body_t[0].copy_(torch.from_numpy(body_np))
        deform_t[0].copy_(torch.from_numpy(rib_np))

        mean_x = float(x_f[:, :12, 0].mean())
        tgt = np.array([mean_x - 0.12, 0.0, z_floor + 0.05], dtype=np.float32)
        eye = tgt + np.array([-3.15, -3.55, 2.55], dtype=np.float32)
        cam_pose = look_at_pose(eye, tgt, device=dev).reshape(1, 7)

        cam.render(body_t, cam_pose, deform_verts=deform_t)
        rgb = cam.rgb_uint8()[0].cpu().numpy()
        proc.stdin.write(rgb.tobytes())

        if fi == TARGET_FRAMES // 2:
            Image.fromarray(rgb, mode="RGB").save(poster_path)
        if fi in qa_idx:
            qa_snaps.append((fi, rgb.copy()))
        if (fi + 1) % 40 == 0 or fi == 0:
            print(f"      Frame {fi + 1}/{x_seq.shape[0]} ({time.perf_counter() - t0:.1f} s elapsed)", flush=True)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (exit {rc})")

    # Build 1x3 contact sheet
    tw, th = 640, 360
    sheet = Image.new("RGB", (3 * tw + 40, th + 50), (242, 245, 249))
    draw = ImageDraw.Draw(sheet)
    for ci, (fi, rgb) in enumerate(qa_snaps):
        im = Image.fromarray(rgb, mode="RGB").resize((tw, th), Image.Resampling.LANCZOS)
        ox = 10 + ci * (tw + 10)
        sheet.paste(im, (ox, 36))
        draw.text((ox + 8, 12), f"t = {fi / VID_FPS:.1f} s (frame {fi})", fill=(15, 23, 42))
    sheet.save(qa_path)
    del cam
    torch.cuda.empty_cache()

    print(
        f"[3/3] Done! Saved {mp4_path.name} ({mp4_path.stat().st_size:,} B) in {time.perf_counter() - t0:.1f} s",
        flush=True,
    )
    return mp4_path, poster_path, qa_path


def main() -> None:
    dev = torch.device("cuda")
    core, manifest, x_seq, q_seq = _rollout_swarm(dev)
    _render_swarm_video(core, manifest, x_seq, q_seq, dev)


if __name__ == "__main__":
    main()
