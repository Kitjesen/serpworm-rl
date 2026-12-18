"""Render two fixed-camera 3D PBR H.264 MP4 videos for Slide 6 Card (B).

Replays the EXACT mutated soil scenario from `p6_v2_online_update_results.json`
without modifying `keynote_s6_v2_online_update.py`, its JSON results, or any `.pptx`:
  - runs/advisor_keynote_2026/s6_vid_stalled.mp4     + s6_poster_stalled.png
  - runs/advisor_keynote_2026/s6_vid_recovered.mp4   + s6_poster_recovered.png
  - runs/advisor_keynote_2026/s6_videos_qa_sheet.png (2x3 contact sheet: t=0, 3, 6 s)
"""
from __future__ import annotations

import faulthandler
import json
import math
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
from flexgraph.engine.v2_multiterrain_traversal import (
    _V2_4TERRAIN_BENCH_PROFILES,
    _load_policy_with_meta,
    _pin_4terrain_bench_profiles,
)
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
from flexgraph.render.pbr_camera_gpu import (
    DeformableMeshSpec,
    MeshVisualSpec,
    PbrCameraCfg,
    PbrMaterial,
    look_at_pose,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from record_4terrain_interaction import (
    _close_camera,
    _fill_tendon_and_steel_bands,
    _grab_rgb_u8,
    _make_pbr_camera,
    _make_robot_visuals_and_deform_setup,
    make_anodized_black_plate_texture,
)

OUT_DIR = REPO_ROOT / "runs" / "advisor_keynote_2026"
RES_JSON = OUT_DIR / "p6_v2_online_update_results.json"
DEFAULT_CKPT = REPO_ROOT / "runs" / "v2_rl_multiterrain_cot_adapt2" / "best.pt"

P_NOM = np.array([0.24, 0.78, 1.00, 1.00], dtype=np.float64)
P_TRUE = np.array([0.36, 0.39, 0.35, 0.68], dtype=np.float64)

VID_W = 800
VID_H = 368
VID_FPS = 25
POST_POLICY_STEPS = 100  # 100 * 0.06 s = 6.00 s (300 sensor ticks @ 50 Hz -> 150 frames @ 25 fps)


def _replay_trajectories(
    theta_nom: list[float],
    theta_upd: list[float],
    dev: torch.device,
) -> tuple[Any, dict[str, Any], dict[str, list[dict[str, np.ndarray]]], dict[str, dict[str, float]]]:
    soil_base = _V2_4TERRAIN_BENCH_PROFILES["soil"]
    model, _ = _load_policy_with_meta(DEFAULT_CKPT, dev)
    manifest, _ = _load_v2_assets()

    env = V2MultiTerrainRLEnv(
        n=1, device=dev, episode_seconds=16.0, physics_dt_s=0.001,
        yaw_action_limit_deg=29.0, reward_mode="min_cot",
        terrain_names=V2_TERRAIN_NAMES_4, domain_rand=False, noise=False, seed=2026,
    )
    _pin_4terrain_bench_profiles(env)

    def apply_p4(p4: np.ndarray) -> torch.Tensor:
        c = env.core
        p = torch.as_tensor(p4, device=dev, dtype=env.dtype)[None, :]
        wr, wm, hck_s, auth = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        m_scale = (1.0 + (0.35 / 0.32) * (1.0 - auth)).clamp(0.70, 1.85)
        c.env_terrain[:, 0] = wr
        c.env_terrain[:, 1] = soil_base[1] * hck_s
        c.env_terrain[:, 2] = soil_base[2]
        c.env_terrain[:, 3] = soil_base[3]
        c.env_terrain[:, 4] = soil_base[4]
        c.wheel_mu[:, 0, 0] = wm
        c.ground_geom[:, 0:2] = 0.0
        c.ground_geom[:, 2] = soil_base[6]
        c.ground_geom[:, 3] = soil_base[7]
        c.ground_geom[:, 4] = soil_base[8]
        c.mass_scale.copy_(m_scale)
        return auth

    def map_plant_actuation(tc_raw: torch.Tensor, yc_raw: torch.Tensor, auth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sag = -0.36 * (1.0 - auth)[:, None]
        ten_eff = (env.ten_neutral + auth[:, None] * (tc_raw - env.ten_neutral) + sag).clamp(env.ten_lo, env.ten_hi)
        yaw_eff = (auth[:, None] * yc_raw).clamp(-env.yaw_span, env.yaw_span)
        return ten_eff, yaw_eff

    def snapshot_env() -> dict[str, torch.Tensor]:
        c = env.core
        snap: dict[str, torch.Tensor] = {}
        for attr in (
            "x", "v", "servo", "target", "yaw", "spin", "angle", "memory",
            "ratchet_play", "soil_sinkage", "tension", "support", "last_slip",
            "last_yaw_torque", "last_yaw_torque_cap",
        ):
            snap[f"core.{attr}"] = getattr(c, attr)[0].clone()
        for attr in (
            "step_count", "prev_action", "prev_ten", "prev_yaw", "dq_ten", "dq_yaw",
            "servo_des", "yaw_des", "prev_com", "filt_vel", "last_vx", "last_vy",
            "last_slip_ratio", "last_rut_m", "last_power_w", "v_cmd", "history",
        ):
            snap[f"env.{attr}"] = getattr(env, attr)[0].clone()
        return snap

    def restore_snapshot(snap: dict[str, torch.Tensor]) -> None:
        c = env.core
        c.failed.fill_(False)
        for k, val in snap.items():
            grp, attr = k.split(".", 1)
            dst = getattr(c if grp == "core" else env, attr)
            dst.copy_(val[None].expand(env.n, *val.shape))

    def step_sim_full(
        tc: torch.Tensor,
        yc: torch.Tensor,
        u_eff: torch.Tensor,
        auth: torch.Tensor,
        rec_list: list[dict[str, np.ndarray]] | None = None,
        tick_counter: list[int] | None = None,
    ) -> None:
        c = env.core
        ten_eff, yaw_eff = map_plant_actuation(tc, yc, auth)
        env.servo_des.copy_(tc.clamp(env.ten_lo, env.ten_hi))
        env.yaw_des.copy_(yc.clamp(-env.yaw_span, env.yaw_span))
        env.prev_action.copy_(u_eff)
        com_before = c.x[:, :12, :3].mean(dim=1).clone()
        slip_acc = torch.zeros(1, device=dev, dtype=env.dtype)
        pow_acc = torch.zeros(1, device=dev, dtype=env.dtype)
        for _ in range(env.ticks_per_action):
            env._step_actuator_tick(ten_eff, yaw_eff)
            c.advance_steps(env.steps_per_tick)
            _apply_overhang_gravity_torques(c, env.sensor_dt)
            if rec_list is not None and tick_counter is not None:
                if tick_counter[0] % 2 == 0:
                    rec_list.append({
                        "x_610": c.x[0].detach().cpu().numpy().astype(np.float32),
                        "q_ten_deg": np.degrees(c.servo[0].detach().cpu().numpy()).astype(np.float32),
                    })
                tick_counter[0] += 1
            slip_mag = torch.linalg.vector_norm(c.last_slip, dim=-1).mean(dim=(1, 2))
            slip_acc.add_(slip_mag)
            ten_p = (c.tension.reshape(1, 12, 2).mean(dim=-1) * env.dq_ten.abs() * 0.0235).sum(dim=-1)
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

    def modulated_rl_cmd(th: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            a = model.action(env.history).to(device=dev, dtype=env.dtype).clamp(-1.0, 1.0)
        u = (env.prev_action + a * (env.delta_step_scale * th[:, 3:4])).clamp(-1.0, 1.0)
        ten_base = env.ten_neutral + u[:, :12] * env.ten_span
        yaw_base = u[:, 12:17] * env.yaw_span
        c = env.core
        seg_mid = c.x[:, :12, :3].reshape(1, 6, 2, 3).mean(dim=2)
        y_err = seg_mid[:, :, 1].mean(dim=1)
        dx_ht = (seg_mid[:, 0, 0] - seg_mid[:, 5, 0]).clamp_min(0.25)
        dy_ht = seg_mid[:, 5, 1] - seg_mid[:, 0, 1]
        psi = torch.atan2(dy_ht, dx_ht)
        steer = (th[:, 5] * (1.5 * y_err + 0.8 * psi)).clamp(-0.20, 0.20)
        ten_cmd = env.ten_neutral + th[:, 0:1] * (ten_base - env.ten_neutral) + th[:, 1:2]
        yaw_cmd = th[:, 2:3] * yaw_base + th[:, 4:5] + steer[:, None]
        return ten_cmd, yaw_cmd, u

    print("[1/3] Replaying exact nominal soil prefix (2.40 s) + 0.48 s mutated ID window...", flush=True)
    env.set_forced_terrain("soil")
    env.reset()
    au_nom = apply_p4(P_NOM)
    n_shift = round(2.40 / env.policy_dt)  # 40 steps
    for _ in range(n_shift):
        with torch.no_grad():
            act = model.action(env.history)
        tc, yc, uc = env.map_action(act)
        step_sim_full(tc, yc, uc, au_nom)

    # Exact 8-step mutated ID window with alternating +-9 deg probing dither
    au_true = apply_p4(P_TRUE)
    seg_alt = torch.tensor([1.0, -1.0] * 6, device=dev, dtype=env.dtype)
    for st_id in range(8):
        with torch.no_grad():
            act = model.action(env.history)
        tc, yc, uc = env.map_action(act)
        if st_id >= 1:
            dither = math.radians(9.0) * math.sin(1.7 * st_id) * seg_alt[None, :]
            tc = (tc + dither).clamp(env.ten_lo, env.ten_hi)
        step_sim_full(tc, yc, uc, au_true)

    snap_after_id = snapshot_env()

    trajs: dict[str, list[dict[str, np.ndarray]]] = {}
    stats: dict[str, dict[str, float]] = {}
    for key, th_list in [("stalled", theta_nom), ("recovered", theta_upd)]:
        restore_snapshot(snap_after_id)
        au_t = apply_p4(P_TRUE)
        th_t = torch.tensor([th_list], device=dev, dtype=torch.float64)
        x_start = float(env.core.x[0, :12, 0].mean().item())
        frames: list[dict[str, np.ndarray]] = []
        tick_ctr = [0]
        for _ in range(POST_POLICY_STEPS):
            tc, yc, uc = modulated_rl_cmd(th_t)
            step_sim_full(tc, yc, uc, au_t, rec_list=frames, tick_counter=tick_ctr)
        x_end = float(env.core.x[0, :12, 0].mean().item())
        dist_cm = -(x_end - x_start) * 100.0
        vx_cms = dist_cm / (POST_POLICY_STEPS * env.policy_dt)
        trajs[key] = frames
        stats[key] = {
            "frames": len(frames),
            "duration_s": round(POST_POLICY_STEPS * env.policy_dt, 2),
            "dist_cm": round(dist_cm, 2),
            "vx_cm_s": round(vx_cms, 2),
        }
        print(f"      Replay [{key}]: {len(frames)} frames, disp={dist_cm:.2f} cm, mean_vx={vx_cms:.2f} cm/s", flush=True)

    return env.core, manifest, trajs, stats


def _render_videos(
    core: Any,
    manifest: dict[str, Any],
    trajs: dict[str, list[dict[str, np.ndarray]]],
    dev: torch.device,
) -> dict[str, dict[str, Any]]:
    print("[2/3] Initializing fixed-camera GpuPbrCamera studio rig...", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    strip_nodes = core.nodes.detach().cpu().numpy().astype(np.int64)
    transforms = core.transforms.detach().cpu().numpy().astype(np.float64)
    anchors = core.anchors.detach().cpu().numpy().astype(np.float64)
    guides = core.guides.detach().cpu().numpy().astype(np.float64)
    mounts = core.mounts.detach().cpu().numpy().astype(np.float64)

    # Studio textures matching s6_posture_*.png (crisp 20 cm tiled floor for unmistakable displacement!)
    S = 1024
    rng = np.random.default_rng(202606)
    n_streak = _periodic_fbm(S, base_px=128, base_py=16, octaves=3, rng=rng, persistence=0.55)
    n_fine = _periodic_fbm(S, base_px=96, base_py=96, octaves=3, rng=rng, persistence=0.55)
    g_soft = np.clip(rng.normal(0.0, 1.0, (S, S)).astype(np.float32), -2.2, 2.2) * 0.028
    u = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    uu, vv = np.meshgrid(u, u, indexing="xy")

    albedo_r = np.full((S, S, 3), 0.12, dtype=np.float32)
    rough_r = np.full((S, S), 0.44, dtype=np.float32)
    metal_r = np.zeros((S, S), dtype=np.float32)
    height_r = np.zeros((S, S), dtype=np.float32)
    _fill_tendon_and_steel_bands(albedo_r, rough_r, metal_r, height_r, uu, vv, n_streak, g_soft)
    ribbon_tex = PbrTextureSet(
        name="studio_ribbons",
        albedo=np.ascontiguousarray(albedo_r, dtype=np.float32),
        roughness=np.ascontiguousarray(rough_r, dtype=np.float32),
        normal=np.ascontiguousarray(_height_to_normal(height_r, strength=0.65), dtype=np.float32),
        metallic=np.ascontiguousarray(metal_r, dtype=np.float32),
    )

    grain = 0.96 + 0.03 * (n_fine - 0.5) + 0.16 * g_soft
    gx_l = np.minimum(uu * 4.0 % 1.0, 1.0 - (uu * 4.0 % 1.0))
    gy_l = np.minimum(vv * 4.0 % 1.0, 1.0 - (vv * 4.0 % 1.0))
    g_mask = np.clip((0.020 - np.minimum(gx_l, gy_l)) / 0.020, 0.0, 1.0)
    albedo_f = np.clip(
        np.stack([0.90 * grain - 0.12 * g_mask, 0.915 * grain - 0.11 * g_mask, 0.935 * grain - 0.10 * g_mask], axis=-1),
        0.50, 0.97,
    ).astype(np.float32)
    floor_tex = PbrTextureSet(
        name="studio_floor",
        albedo=np.ascontiguousarray(albedo_f, dtype=np.float32),
        roughness=np.ascontiguousarray(np.clip(0.55 + 0.08 * g_mask, 0.42, 0.72), dtype=np.float32),
        normal=np.ascontiguousarray(_height_to_normal((0.08 * n_fine - 0.16 * g_mask).astype(np.float32), strength=0.4), dtype=np.float32),
        metallic=np.zeros((S, S), dtype=np.float32),
    )
    atlas = TextureAtlas(
        textures=[make_anodized_black_plate_texture(1024), make_matte_rubber_texture(1024), ribbon_tex, floor_tex],
        tex_size=1024,
    )

    # Shared initial post-ID center so BOTH videos share identical fixed world/camera coordinates
    xy_c0 = trajs["stalled"][0]["x_610"][:12, :2].mean(axis=0, keepdims=True).copy()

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

    def _wheel_poses_from_x(x_np: np.ndarray) -> np.ndarray:
        xt = torch.from_numpy(x_np).to(device=dev, dtype=core.dtype)[None, :, :]
        qa, qb = xt[:, 0:12:2, 3:7], xt[:, 1:12:2, 3:7]
        dot = (qa * qb).sum(dim=-1, keepdim=True)
        q_seg = qa + torch.where(dot < 0.0, -qb, qb)
        q_seg = q_seg / torch.linalg.vector_norm(q_seg, dim=-1, keepdim=True).clamp_min(1e-9)
        q_w = q_seg[:, seg_t, :]
        p_w = xt[:, mid_t, :3] + quat_rotate(q_w, delta_w_loc[None])
        return torch.cat((p_w.float(), q_w.float()), dim=-1)[0].detach().cpu().numpy()

    # Global floor elevation from frame 0 of both trajectories
    wheel_r = float(manifest.get("wheel_radius_m", 0.0115))
    wp0 = _wheel_poses_from_x(trajs["stalled"][0]["x_610"].copy())
    z_floor = float(wp0[:, 2].min() - wheel_r)

    xs = np.linspace(-3.5, 3.5, 29, dtype=np.float32)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    uvs_f = np.stack([gx * 1.25, gy * 1.25], axis=-1).reshape(-1, 2).astype(np.float32)
    faces_f = []
    for i in range(28):
        for j in range(28):
            a, b, c_i, d_i = i * 29 + j, (i + 1) * 29 + j, (i + 1) * 29 + (j + 1), i * 29 + (j + 1)
            faces_f.extend([(a, b, c_i), (a, c_i, d_i)])
    f_arr = np.ascontiguousarray(faces_f, dtype=np.int32)
    verts_f = np.stack([gx, gy, np.full_like(gx, z_floor)], axis=-1).reshape(-1, 3).astype(np.float32)
    floor_mesh = TriangleMeshAsset(
        name="studio_floor_mesh", vertices=verts_f, faces=f_arr, uvs=uvs_f,
        tangents=compute_face_tangents(verts_f, f_arr, uvs_f),
    )

    # Subtle reference starting-line strip at initial head x (flat on studio floor)
    x_head0 = float(trajs["stalled"][0]["x_610"][11, 0] - xy_c0[0, 0]) - 0.14
    line_v = np.array([
        [x_head0 - 0.008, -0.45, z_floor + 0.0005],
        [x_head0 + 0.008, -0.45, z_floor + 0.0005],
        [x_head0 + 0.008,  0.45, z_floor + 0.0005],
        [x_head0 - 0.008,  0.45, z_floor + 0.0005],
    ], dtype=np.float32)
    line_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    line_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    line_mesh = TriangleMeshAsset(
        name="start_line_mesh", vertices=line_v, faces=line_f, uvs=line_uv,
        tangents=compute_face_tangents(line_v, line_f, line_uv),
    )

    # Precompute wheel poses & tendon angles for BOTH trajectories in shared world frame
    all_q_ten = []
    all_wp = []
    offsets: dict[str, int] = {}
    cursor = 0
    for key in ("stalled", "recovered"):
        offsets[key] = cursor
        for fr in trajs[key]:
            wp = _wheel_poses_from_x(fr["x_610"].copy())
            wp[:, :2] -= xy_c0
            all_wp.append(wp)
            all_q_ten.append(fr["q_ten_deg"].copy())
            cursor += 1
    payload_all = {
        "robot_model": "integrated_head_v2",
        "num_plates": np.array(12, dtype=np.int32),
        "q_tendon": np.stack(all_q_ten, axis=0).astype(np.float32),
        "wheel_poses": np.stack(all_wp, axis=0).astype(np.float32),
    }
    rsetup = _make_robot_visuals_and_deform_setup(
        "integrated_head_v2", payload_all, mounts, strip_nodes, transforms, anchors, guides, atlas
    )
    floor_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.55).with_texture(
        atlas.texture_id("studio_floor"), uv_scale=(1.0, 1.0), normal_strength=0.38
    )
    line_mat = PbrMaterial((0.12, 0.24, 0.44), metallic=0.05, roughness=0.60)
    rib_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.18, roughness=0.38).with_texture(
        atlas.texture_id("studio_ribbons"), uv_scale=(1.0, 1.0), normal_strength=0.65
    )
    deform_spec = DeformableMeshSpec(
        faces=rsetup["rib_faces"], num_vertices=int(rsetup["rib_uvs"].shape[0]),
        material=rib_mat, uvs=rsetup["rib_uvs"], seg_id=2000, two_sided=True,
    )
    hdri = make_studio_softbox_hdri(width=256, height=128, intensity=1.22)
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=z_floor - 0.25, mat_id=0)])
    cfg = PbrCameraCfg(
        width=VID_W, height=VID_H, fov_y_deg=26.5, supersample=2,
        shadow_samples=4, ao_samples=4, ao_radius=0.14, sun_angular_deg=3.2,
        sun_azimuth_deg=126.0, sun_elevation_deg=34.0,
        sun_intensity=2.75, sun_color=(1.0, 0.96, 0.90),
        fill_intensity=0.38, fill_color=(0.82, 0.88, 0.98),
        ambient_scale=0.62, exposure=1.06, fog_density=0.0,
    )
    cam = _make_pbr_camera(
        "auto",
        cfg, rsetup["link_vis"],
        mesh_visuals=rsetup["mesh_vis"] + [
            MeshVisualSpec.static(floor_mesh, floor_mat, seg_id=0),
            MeshVisualSpec.static(line_mesh, line_mat, seg_id=1),
        ],
        deformable_mesh=deform_spec, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev,
    )
    # Fixed camera framing covering full robot from t=0 to t=6.0 s (robot crawls toward -X)
    tgt = np.array([-0.20, 0.0, z_floor + 0.062], dtype=np.float32)
    eye = tgt + np.array([-0.82, -1.24, 0.65], dtype=np.float32)
    cam_pose = look_at_pose(eye, tgt, device=dev).reshape(1, 7)

    body_t = torch.zeros((1, rsetup["n_bodies"], 7), device=dev, dtype=torch.float32)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    qa_snaps: dict[str, list[np.ndarray]] = {}
    out_meta: dict[str, dict[str, Any]] = {}

    for key in ("stalled", "recovered"):
        frames = trajs[key]
        mp4_path = OUT_DIR / f"s6_vid_{key}.mp4"
        poster_path = OUT_DIR / f"s6_poster_{key}.png"
        cmd = [
            ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VID_W}x{VID_H}", "-r", str(VID_FPS), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.1",
            "-crf", "20", "-movflags", "+faststart", str(mp4_path),
        ]
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        qa_idx = {0, len(frames) // 2, len(frames) - 1}
        qa_snaps[key] = []
        off = offsets[key]
        for idx, fr in enumerate(frames):
            fi = off + idx
            x_np = fr["x_610"].copy()
            x_np[:, :2] -= xy_c0
            rib_verts = rsetup["eval_ribs"](x_np, fi)
            deform_t = torch.from_numpy(rib_verts[None, :, :]).to(dev)
            rsetup["fill_body_t"](body_t, x_np, fi)
            cam.render(body_t, cam_pose, deform_verts=deform_t)
            rgb = _grab_rgb_u8(cam).copy()
            proc.stdin.write(rgb.tobytes())
            if idx == len(frames) // 2:
                Image.fromarray(rgb, mode="RGB").save(poster_path)
            if idx in qa_idx:
                qa_snaps[key].append(rgb.copy())
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed for {mp4_path} (exit {rc})")
        dt_r = time.perf_counter() - t0
        sz = mp4_path.stat().st_size
        out_meta[key] = {"mp4": str(mp4_path), "poster": str(poster_path), "size_bytes": sz, "render_s": round(dt_r, 1)}
        print(f"      Rendered {mp4_path.name}: {sz:,} B in {dt_r:.1f} s", flush=True)

    # Save 2x3 QA contact sheet
    sheet = Image.new("RGB", (3 * VID_W + 40, 2 * VID_H + 80), (242, 245, 249))
    draw = ImageDraw.Draw(sheet)
    labels_r = [("stalled", "No Update (Stalled)"), ("recovered", "Online Updated (Recovered)")]
    ts_lbl = ["t = 0.0 s", "t = 3.0 s", "t = 6.0 s"]
    for ri, (rk, rlbl) in enumerate(labels_r):
        for ci, rgb in enumerate(qa_snaps[rk]):
            ox = 10 + ci * (VID_W + 10)
            oy = 30 + ri * (VID_H + 40)
            sheet.paste(Image.fromarray(rgb, mode="RGB"), (ox, oy))
            draw.text((ox + 8, oy - 20), f"{rlbl}  |  {ts_lbl[ci]}", fill=(15, 23, 42))
    qa_path = OUT_DIR / "s6_videos_qa_sheet.png"
    sheet.save(qa_path)
    print(f"[3/3] Saved QA sheet -> {qa_path}", flush=True)
    _close_camera(cam)
    del cam
    torch.cuda.empty_cache()
    return out_meta


def main() -> None:
    data = json.loads(RES_JSON.read_text(encoding="utf-8"))
    modes = data["closed_loop_recovery"]["modes"]
    theta_nom = modes["no_update"]["theta"]
    theta_upd = modes["online_updated"]["theta"]

    dev = torch.device("cuda")
    core, manifest, trajs, stats = _replay_trajectories(theta_nom, theta_upd, dev)
    out_meta = _render_videos(core, manifest, trajs, dev)
    print("\n=== SUMMARY ===")
    for k in ("stalled", "recovered"):
        print(f"  {k}: {stats[k]} | {out_meta[k]}")


if __name__ == "__main__":
    main()
