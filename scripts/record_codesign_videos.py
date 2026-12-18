"""Cinema-Grade Parameterized CAD PBR Video Renderer for Phase-11 SerpWorm Co-Design.

Renders a seamless 2-Act 1280x720 30 fps 2x2 SSAA studio showcase video
(``serpworm_codesign_evolution_and_race.mp4``, ZERO black HUD banners, ZERO text overlays)
using FlexGraph's native NVRTC GPU PBR raytracer (``GpuPbrCamera``):

  * **Parameterized Real CAD Morphology ``(alpha_t, alpha_b, alpha_L, alpha_W)``**:
    - Exact binary CAD STLs (``front2_Link.STL``, ``back2_Link.STL``, ``w2-1_Link.STL``)
      instanced via local-space ``GpuTriangleBVH``.
    - All 40 gleaming cold-rolled 65Mn spring-steel ribbons rendered as continuous 3D
      solid-thickness curved metallic blades bolted at exact CAD screw clamps, scaling
      smoothly with strip thickness ``alpha_t``, pre-curved arch bow ``alpha_b``, and
      segment length ``alpha_L``, plus 20 millimeter-exact braided Dyneema tendons.
    - Independent per-wheel rigid body rows + telescoping horizontal aluminum axle arms
      so all 20 CAD rubber wheels, drop struts, and bearings slide smoothly inward/outward
      with ``alpha_W`` with ZERO detachment and ZERO camera rebuilds.
    - Clean visual differentiation with ZERO text clutter:
      * Original Hardware CAD ``(1, 1, 1, 1)``: brushed silver aluminum + violet servos
      * Co-Design Optimal ``(alpha_t*, alpha_b*, alpha_L*, alpha_W*)``: warm champagne-gold
        anodized plates + bronze-titanium rear plates + gleaming 65Mn spring-steel ribbons.

  * **Act 1 (~4 s)**: Smooth studio turntable showcasing real-time continuous morphing
    from Original CAD (silver) -> Co-Design Optimal (champagne-gold) while actively flexing
    all 40 spring-steel ribbons.
  * **Act 2 (~8 s)**: Head-to-head 2-lane side-by-side live race from an identical crimson
    start line (Original CAD Silver vs Co-Design Champagne-Gold), supporting BOTH twin-lane
    Klár-2016 3D golden quartz MPM sand tracks AND clean architectural studio floor tracks.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'src'))
if str(REPO_ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'scripts'))

from flexgraph.render.mesh_textures import (
    make_beveled_box_mesh,
    make_outdoor_daylight_hdri,
    make_studio_softbox_hdri,
)
from flexgraph.render import create_pbr_camera
from flexgraph.render.pbr_camera_gpu import (
    DeformableMeshSpec,
    GpuPbrCamera,
    LinkVisualSpec,
    MeshVisualSpec,
    ParticleCloudVisualSpec,
    PbrCameraCfg,
    PbrMaterial,
    look_at_pose,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from record_serpworm_deformable_videos import (
    DEFAULT_ARTIFACT_DIR,
    MESH_DIR,
    _open_ffmpeg_writer,
    _quat_xyzw_to_mat_batch,
    _save_keyframe_strip,
    load_binary_stl,
)
from record_terramechanics_videos import (
    _resample_grid_bilinear,
    _smooth_hf_2d,
    build_quartz_studio_atlas,
    build_tiled_heightfield_topology,
    compute_sand_uvs,
)


# ---------------------------------------------------------------------------
# Color Palettes (Zero-Text Visual Distinction: Silver CAD vs Champagne-Gold Co-Design)
# ---------------------------------------------------------------------------
SILVER_FRONT_ALB = np.array([0.86, 0.90, 0.96], dtype=np.float32)
SILVER_BACK_ALB = np.array([0.38, 0.42, 0.48], dtype=np.float32)
SILVER_SERVO_ALB = np.array([0.46, 0.22, 0.68], dtype=np.float32)

GOLD_FRONT_ALB = np.array([1.00, 0.72, 0.20], dtype=np.float32)
GOLD_BACK_ALB = np.array([0.66, 0.42, 0.12], dtype=np.float32)
GOLD_SERVO_ALB = np.array([0.10, 0.48, 0.72], dtype=np.float32)


# ---------------------------------------------------------------------------
# Parameterized CAD Visual Builder (30 bodies/robot: 10 plates + 20 sliding wheels)
# ---------------------------------------------------------------------------
def build_parameterized_serpworm_visuals(
    mounts: np.ndarray,
    atlas: Any,
    *,
    body_offset: int = 0,
    style: str = 'silver',
    seg_id_offset: int = 1,
    shared_meshes: dict[str, Any] | None = None,
) -> tuple[list[LinkVisualSpec], list[MeshVisualSpec], list[int], list[int]]:
    """Build 10 CAD plates (bodies ``offset..offset+9``) + 20 independent wheel assemblies
    (bodies ``offset+10..offset+29``) so ``alpha_W`` can vary dynamically without camera rebuilds.

    Returns ``(link_vis, mesh_vis, front_mesh_indices, back_mesh_indices)`` where mesh indices
    are relative to the returned ``mesh_vis`` list (enabling smooth live silver->gold anodizing!).
    """
    alu_tid = atlas.texture_id('brushed_aluminum')
    rub_tid = atlas.texture_id('matte_rubber')

    if shared_meshes is None:
        shared_meshes = {}
    if 'front' not in shared_meshes:
        shared_meshes['front'] = load_binary_stl(MESH_DIR / 'front2_Link.STL', name='plate_front')
    if 'back' not in shared_meshes:
        shared_meshes['back'] = load_binary_stl(MESH_DIR / 'back2_Link.STL', name='plate_back')
    if 'wheel' not in shared_meshes:
        shared_meshes['wheel'] = load_binary_stl(MESH_DIR / 'w2-1_Link.STL', name='wheel_mesh')

    front_mesh = shared_meshes['front']
    back_mesh = shared_meshes['back']
    wheel_mesh = shared_meshes['wheel']

    is_gold = (style == 'gold')
    f_alb = tuple(float(c) for c in (GOLD_FRONT_ALB if is_gold else SILVER_FRONT_ALB))
    b_alb = tuple(float(c) for c in (GOLD_BACK_ALB if is_gold else SILVER_BACK_ALB))
    s_alb = tuple(float(c) for c in (GOLD_SERVO_ALB if is_gold else SILVER_SERVO_ALB))

    m_front = PbrMaterial(f_alb, metallic=0.82 if is_gold else 0.65, roughness=0.20 if is_gold else 0.22).with_texture(
        alu_tid, uv_scale=(1.5, 1.5), normal_strength=0.55, albedo_tint=f_alb,
    )
    m_back = PbrMaterial(b_alb, metallic=0.76 if is_gold else 0.55, roughness=0.24 if is_gold else 0.28).with_texture(
        alu_tid, uv_scale=(1.5, 1.5), normal_strength=0.50, albedo_tint=b_alb,
    )
    m_wheel = PbrMaterial((0.20, 0.21, 0.23), metallic=0.0, roughness=0.78).with_texture(
        rub_tid, uv_scale=(3.0, 3.0), normal_strength=0.85, albedo_tint=(0.24, 0.25, 0.28),
    )
    m_servo = PbrMaterial(s_alb, metallic=0.48, roughness=0.24)
    m_strut = PbrMaterial((0.88, 0.64, 0.22) if is_gold else (0.54, 0.58, 0.64), metallic=0.80, roughness=0.24)
    m_bearing = PbrMaterial((0.84, 0.86, 0.90), metallic=0.92, roughness=0.14)

    link_vis: list[LinkVisualSpec] = []
    mesh_vis: list[MeshVisualSpec] = []
    front_m_idxs: list[int] = []
    back_m_idxs: list[int] = []

    for p in range(10):
        bid = body_offset + p
        seg = seg_id_offset + p
        if p % 2 == 0:
            front_m_idxs.append(len(mesh_vis))
            mesh_vis.append(MeshVisualSpec.for_body(bid, front_mesh, m_front, seg_id=seg))
            link_vis.append(LinkVisualSpec.box(bid, (0.004, 0.0, -0.003), (0.015, 0.0098, 0.0088), m_servo, seg_id=seg))
        else:
            back_m_idxs.append(len(mesh_vis))
            mesh_vis.append(MeshVisualSpec.for_body(bid, back_mesh, m_back, seg_id=seg))
            for sy in (+0.0285, -0.0285):
                link_vis.append(LinkVisualSpec.box(bid, (0.018, sy, 0.0), (0.017, 0.0102, 0.0088), m_servo, seg_id=seg))

        # 2 independent sliding wheel assemblies per plate (body_id = body_offset + 10 + 2*p + s)
        for s in range(2):
            wbid = body_offset + 10 + 2 * p + s
            # Exact CAD bracket leg tip sits 42.5 mm directly above the wheel axle for BOTH front & back plates
            strut_h = 0.0425
            # Wheel body origin sits at the wheel axle; vertical drop strut rises upward flush to CAD leg tip
            link_vis.append(
                LinkVisualSpec.box(wbid, (0.0, 0.0, 0.5 * strut_h), (0.0052, 0.0036, 0.5 * strut_h), m_strut, seg_id=seg)
            )
            mesh_vis.append(MeshVisualSpec.for_body(wbid, wheel_mesh, m_wheel, local_pos=(0.0, 0.0, 0.0), seg_id=seg))
            link_vis.append(LinkVisualSpec.cylinder(wbid, (0.0, 0.0, 0.0), 0.0085, 0.0086, m_bearing, axis='y', seg_id=seg))

    return link_vis, mesh_vis, front_m_idxs, back_m_idxs


def build_robot_body_poses_30(
    x_plates: np.ndarray,  # (10, 7)
    mounts: np.ndarray,    # (10, 2, 3)
    *,
    alpha_W: float = 1.0,
    y_offset: float = 0.0,
) -> np.ndarray:
    """Build ``(30, 7)`` body poses: 10 plates + 20 wheels scaled laterally by ``alpha_W``."""
    out = np.empty((30, 7), dtype=np.float32)
    p_pl = x_plates[:, :3].astype(np.float64).copy()
    p_pl[:, 1] += float(y_offset)
    q_pl = x_plates[:, 3:7].astype(np.float64)
    R_pl = _quat_xyzw_to_mat_batch(q_pl)

    out[:10, :3] = p_pl.astype(np.float32)
    out[:10, 3:7] = q_pl.astype(np.float32)

    for p in range(10):
        for s in range(2):
            loc = mounts[p, s].astype(np.float64).copy()
            loc[1] *= float(alpha_W)
            w_pos = p_pl[p] + R_pl[p] @ loc
            idx = 10 + 2 * p + s
            out[idx, :3] = w_pos.astype(np.float32)
            out[idx, 3:7] = q_pl[p].astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Solid-Thickness 40 Spring-Steel Ribbons + 20 Tendons + 20 Telescoping Wheel Cross-Arms
# ---------------------------------------------------------------------------
def build_solid_ribbons_topology(
    n_robots: int = 1,
    n_strips: int = 40,
    n_nodes: int = 17,
) -> tuple[np.ndarray, np.ndarray]:
    """Static triangle topology & UVs for ``n_robots`` parameterized SerpWorms:

    Per robot:
      * 40 solid-thickness 65Mn spring-steel ribbons (4 vertices/cross-section -> crisp
        top, bottom, and machined side thickness walls: ``40 * 17 * 4 = 2,720`` verts,
        ``40 * 16 * 8 = 5,120`` tris; Band 1 gleaming steel UVs ``u in [0.10, 0.24]``).
      * 20 braided Dyneema tendon cords (3-sided prisms: ``120`` verts, ``120`` tris; Band 0).
      * 20 horizontal aluminum wheel cross-arms connecting CAD plate bracket ``(mx, my_0, -0.064)``
        to shifted wheel drop-strut top ``(mx, my_0 * alpha_W, -0.064)`` (``120`` verts, ``120`` tris; Band 1).
    Total per robot: ``2,960`` vertices, ``5,360`` triangles.
    """
    faces: list[tuple[int, int, int]] = []
    uvs: list[tuple[float, float]] = []

    for _r in range(n_robots):
        # 1. 40 solid-thickness curved spring-steel blades (rectangular cross-section: 4 verts/node)
        for _sid in range(n_strips):
            v_base = len(uvs)
            for e in range(n_nodes):
                vf = 0.04 + 0.92 * (e / max(n_nodes - 1, 1))
                # 0: outer-left, 1: outer-right, 2: inner-right, 3: inner-left
                uvs.append((0.10, vf))
                uvs.append((0.24, vf))
                uvs.append((0.24, vf))
                uvs.append((0.10, vf))
            for e in range(n_nodes - 1):
                a = v_base + 4 * e
                b = a + 4
                for k in range(4):
                    kn = (k + 1) % 4
                    faces.append((a + k, b + k, b + kn))
                    faces.append((a + k, b + kn, a + kn))

        # 2. 20 braided tendon prism cords (Band 0: u in [0.01, 0.06])
        for _ in range(20):
            v_base = len(uvs)
            for k in range(3):
                uvs.append((0.015 + 0.02 * k, 0.05))
            for k in range(3):
                uvs.append((0.015 + 0.02 * k, 0.95))
            for k in range(3):
                kn = (k + 1) % 3
                faces.append((v_base + k, v_base + kn, v_base + 3 + kn))
                faces.append((v_base + k, v_base + 3 + kn, v_base + 3 + k))

        # 3. 20 telescoping aluminum wheel cross-arm bars (Band 1 steel/alu: u in [0.12, 0.22])
        for _ in range(20):
            v_base = len(uvs)
            for k in range(3):
                uvs.append((0.12 + 0.04 * k, 0.10))
            for k in range(3):
                uvs.append((0.12 + 0.04 * k, 0.90))
            for k in range(3):
                kn = (k + 1) % 3
                faces.append((v_base + k, v_base + kn, v_base + 3 + kn))
                faces.append((v_base + k, v_base + 3 + kn, v_base + 3 + k))

    return (
        np.ascontiguousarray(faces, dtype=np.int32),
        np.ascontiguousarray(uvs, dtype=np.float32),
    )


def _add_prism_bar(
    out: np.ndarray,
    v_off: int,
    a: np.ndarray,
    b: np.ndarray,
    radius: float,
) -> int:
    d = b - a
    dl = float(np.linalg.norm(d))
    ex = d / max(dl, 1e-9) if dl > 1e-7 else np.array([0.0, 1.0, 0.0])
    up = np.array([0.0, 0.0, 1.0]) if abs(ex[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u1 = np.cross(up, ex)
    u1 /= max(float(np.linalg.norm(u1)), 1e-9)
    u2 = np.cross(ex, u1)
    for j, ang in enumerate((0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)):
        off = radius * (math.cos(ang) * u1 + math.sin(ang) * u2)
        out[v_off + j] = (a + off).astype(np.float32)
        out[v_off + 3 + j] = (b + off).astype(np.float32)
    return v_off + 6


def compute_solid_ribbons_verts(
    x_row: np.ndarray,        # (610, 7)
    strip_nodes: np.ndarray,  # (40, 17)
    transforms: np.ndarray,   # (40, 16, 2, 7)
    anchors: np.ndarray,      # (4, 3)
    guides: np.ndarray,       # (4, 3)
    mounts: np.ndarray,       # (10, 2, 3)
    *,
    alpha_t: float = 1.0,
    alpha_W: float = 1.0,
    y_offset: float = 0.0,
) -> np.ndarray:
    """Compute exact 3D vertices ``[2960, 3]`` for 40 solid-thickness flexing ribbons, 20 tendons & 20 wheel bars."""
    p_plates = x_row[:10, :3].astype(np.float64).copy()
    p_plates[:, 1] += float(y_offset)
    R_plates = _quat_xyzw_to_mat_batch(x_row[:10, 3:7])

    n_strips, n_pts = strip_nodes.shape
    out = np.empty((n_strips * n_pts * 4 + 20 * 6 + 20 * 6, 3), dtype=np.float32)

    # Visually clear yet true-to-CAD spring-steel blade dimensions scaling smoothly with alpha_t
    half_w = 0.0098 * (0.86 + 0.14 * float(alpha_t))
    half_th = 0.00125 * float(alpha_t)

    v_off = 0
    for sid in range(n_strips):
        nodes = strip_nodes[sid]
        pts = x_row[nodes, :3].astype(np.float64).copy()
        pts[:, 1] += float(y_offset)
        p_front, p_back = int(nodes[0]), int(nodes[-1])
        pts[0] = p_plates[p_front] + R_plates[p_front] @ transforms[sid, 0, 0, :3]
        pts[-1] = p_plates[p_back] + R_plates[p_back] @ transforms[sid, -1, 1, :3]
        seg_center = 0.5 * (p_plates[p_front] + p_plates[p_back])

        tang = np.empty_like(pts)
        tang[0] = pts[1] - pts[0]
        tang[-1] = pts[-1] - pts[-2]
        tang[1:-1] = pts[2:] - pts[:-2]
        ex = tang / np.maximum(np.linalg.norm(tang, axis=-1, keepdims=True), 1e-9)

        rad = pts - seg_center[None, :]
        ez = rad - np.sum(rad * ex, axis=-1, keepdims=True) * ex
        ez_len = np.linalg.norm(ez, axis=-1, keepdims=True)
        ez = np.where(ez_len > 1e-6, ez / np.maximum(ez_len, 1e-9), np.array([[0.0, 0.0, 1.0]]))

        ey = np.cross(ez, ex)
        ey /= np.maximum(np.linalg.norm(ey, axis=-1, keepdims=True), 1e-9)
        for e in range(1, n_pts):
            if float(np.dot(ey[e], ey[e - 1])) < 0.0:
                ey[e] = -ey[e]
                ez[e] = -ez[e]
        # Ensure ez points outward from segment spine
        if float(np.mean(np.sum(ez * rad, axis=-1))) < 0.0:
            ez = -ez
            ey = -ey

        c0 = pts - half_w * ey + half_th * ez
        c1 = pts + half_w * ey + half_th * ez
        c2 = pts + half_w * ey - half_th * ez
        c3 = pts - half_w * ey - half_th * ez
        out[v_off + 0 : v_off + 4 * n_pts : 4] = c0.astype(np.float32)
        out[v_off + 1 : v_off + 4 * n_pts : 4] = c1.astype(np.float32)
        out[v_off + 2 : v_off + 4 * n_pts : 4] = c2.astype(np.float32)
        out[v_off + 3 : v_off + 4 * n_pts : 4] = c3.astype(np.float32)
        v_off += 4 * n_pts

    # 20 exact braided tendons
    for seg in range(5):
        pa, pb = 2 * seg, 2 * seg + 1
        for k in range(4):
            a = p_plates[pa] + R_plates[pa] @ anchors[k]
            b = p_plates[pb] + R_plates[pb] @ guides[k]
            v_off = _add_prism_bar(out, v_off, a, b, radius=0.0014)

    # 20 telescoping horizontal aluminum wheel cross-arms connecting CAD bracket tip -> shifted wheel strut top
    for p in range(10):
        for s in range(2):
            mx, my0, mz = (float(c) for c in mounts[p, s])
            z_tip = mz + 0.0425
            sgn = 1.0 if my0 >= 0.0 else -1.0
            y_a = my0 * min(1.0, float(alpha_W)) - sgn * 0.003
            y_b = my0 * max(1.0, float(alpha_W)) + sgn * 0.003
            p_inner = p_plates[p] + R_plates[p] @ np.array([mx, y_a, z_tip], dtype=np.float64)
            p_outer = p_plates[p] + R_plates[p] @ np.array([mx, y_b, z_tip], dtype=np.float64)
            v_off = _add_prism_bar(out, v_off, p_inner, p_outer, radius=0.0044)

    return out


def _blend_robot_anodizing_gpu(
    cam: GpuPbrCamera,
    front_m_idxs: list[int],
    back_m_idxs: list[int],
    servo_p_idxs: list[int],
    strut_p_idxs: list[int],
    w_gold: float,
) -> None:
    """Smoothly morph CAD plates, servos & wheel struts on GPU from Silver Original CAD -> Champagne-Gold Co-Design."""
    w = float(np.clip(w_gold, 0.0, 1.0))
    f_c = (1.0 - w) * SILVER_FRONT_ALB + w * GOLD_FRONT_ALB
    b_c = (1.0 - w) * SILVER_BACK_ALB + w * GOLD_BACK_ALB
    s_c = (1.0 - w) * SILVER_SERVO_ALB + w * GOLD_SERVO_ALB
    st_c = (1.0 - w) * np.array([0.54, 0.58, 0.64], dtype=np.float32) + w * np.array([0.88, 0.64, 0.22], dtype=np.float32)
    f_met = 0.65 + 0.17 * w
    b_met = 0.55 + 0.21 * w
    ms_view = cam._ms.view(-1, 32)
    f_t = torch.tensor([float(f_c[0]), float(f_c[1]), float(f_c[2]), f_met], device=cam.device, dtype=torch.float32)
    b_t = torch.tensor([float(b_c[0]), float(b_c[1]), float(b_c[2]), b_met], device=cam.device, dtype=torch.float32)
    for idx in front_m_idxs:
        ms_view[idx, 18:22].copy_(f_t)
    for idx in back_m_idxs:
        ms_view[idx, 18:22].copy_(b_t)
    ps_view = cam._ps.view(-1, 28)
    s_t = torch.tensor([float(s_c[0]), float(s_c[1]), float(s_c[2])], device=cam.device, dtype=torch.float32)
    st_t = torch.tensor([float(st_c[0]), float(st_c[1]), float(st_c[2])], device=cam.device, dtype=torch.float32)
    for idx in servo_p_idxs:
        ps_view[idx, 18:21].copy_(s_t)
    for idx in strut_p_idxs:
        ps_view[idx, 18:21].copy_(st_t)


def _morph_x610_smooth(
    x_a: np.ndarray,  # (610, 7)
    x_b: np.ndarray,  # (610, 7)
    w: float,
) -> np.ndarray:
    """Smooth linear+SLERP interpolation between two 610-node robot states (centered on COM X)."""
    t = float(np.clip(w, 0.0, 1.0))
    out = np.empty_like(x_a, dtype=np.float32)
    out[:, :3] = ((1.0 - t) * x_a[:, :3] + t * x_b[:, :3]).astype(np.float32)
    qa = x_a[:, 3:7].astype(np.float64)
    qb = x_b[:, 3:7].astype(np.float64)
    dots = np.sum(qa * qb, axis=-1, keepdims=True)
    qb = np.where(dots < 0.0, -qb, qb)
    q = (1.0 - t) * qa + t * qb
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    out[:, 3:7] = q.astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Act 1 Renderer: Live Continuous Morphology Evolution Turntable (~4 s, 120 frames)
# ---------------------------------------------------------------------------
def render_evolution_frames(
    evo_npz: Path,
    *,
    atlas: Any,
    shared_meshes: dict[str, Any],
    width: int = 1280,
    height: int = 720,
    supersample: int = 2,
    num_frames: int = 120,
    device: str = 'cuda',
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """Render Act 1 (~4 s @ 30 fps): continuous Original CAD -> Co-Design Optimal morphing."""
    dev = torch.device(device)
    d = np.load(evo_npz)

    strip_nodes = np.asarray(d['strip_nodes'], dtype=np.int64)
    transforms = np.asarray(d['transforms'], dtype=np.float64)
    anchors = np.asarray(d['anchors'], dtype=np.float64)
    guides = np.asarray(d['guides'], dtype=np.float64)
    mounts = np.asarray(d['wheel_mounts'] if 'wheel_mounts' in d else d['mounts'], dtype=np.float64)

    # Support Track 2's pre-sequenced continuous frames (`x_610_morph_anim`, `morph_per_frame`) OR checkpoint snapshots
    if 'x_610_morph_anim' in d or 'x_610' in d or 'x' in d:
        xk = 'x_610_morph_anim' if 'x_610_morph_anim' in d else ('x_610' if 'x_610' in d else 'x')
        mk = 'morph_per_frame' if 'morph_per_frame' in d else ('morph_seq' if 'morph_seq' in d else 'morphs')
        x_raw = np.asarray(d[xk], dtype=np.float32)
        if x_raw.ndim == 4:
            x_raw = x_raw[:, 0]
        m_raw = np.asarray(d[mk], dtype=np.float64)
        T_e = int(x_raw.shape[0])
        num_frames = min(num_frames, T_e) if T_e >= 60 else T_e
        idxs = np.linspace(0, T_e - 1, num_frames, dtype=int)
        x_seq = x_raw[idxs].copy()
        m_seq = m_raw[idxs].copy()
        for fi in range(num_frames):
            x_seq[fi, :, 0] -= float(x_seq[fi, :10, 0].mean())
            x_seq[fi, :, 1] -= float(x_seq[fi, :10, 1].mean())
    else:
        ck = 'x_610_checkpoints' if 'x_610_checkpoints' in d else 'x_610_ckpts'
        mck = 'morph_checkpoints' if 'morph_checkpoints' in d else 'morph_ckpts'
        x_ckpts = np.asarray(d[ck], dtype=np.float32)  # (K, Tc, 610, 7)
        m_ckpts = np.asarray(d[mck], dtype=np.float64)  # (K, 4)
        x_ckpts = x_ckpts.copy()
        for k in range(x_ckpts.shape[0]):
            x_ckpts[k, :, :, 0] -= float(x_ckpts[k, 0, :10, 0].mean())
            x_ckpts[k, :, :, 1] -= float(x_ckpts[k, 0, :10, 1].mean())
        K_ck, Tc = x_ckpts.shape[0], x_ckpts.shape[1]
        x_seq = np.empty((num_frames, 610, 7), dtype=np.float32)
        m_seq = np.empty((num_frames, 4), dtype=np.float64)
        for fi in range(num_frames):
            s = np.clip((fi / max(num_frames - 1, 1) - 0.10) / 0.75, 0.0, 1.0)
            s_sm = s * s * (3.0 - 2.0 * s)
            kf = s_sm * (K_ck - 1)
            k0 = min(K_ck - 1, int(math.floor(kf)))
            k1 = min(K_ck - 1, k0 + 1)
            kw = kf - k0
            ci = fi % Tc
            xa = x_ckpts[k0, ci].copy()
            xb = x_ckpts[k1, ci].copy()
            xa[:, 0] -= float(xa[:10, 0].mean())
            xb[:, 0] -= float(xb[:10, 0].mean())
            xa[:, 1] -= float(xa[:10, 1].mean())
            xb[:, 1] -= float(xb[:10, 1].mean())
            x_seq[fi] = _morph_x610_smooth(xa, xb, kw)
            m_seq[fi] = (1.0 - kw) * m_ckpts[k0] + kw * m_ckpts[k1]

    q_tid = atlas.texture_id('serpworm_quartz')
    hdri = make_studio_softbox_hdri(width=256, height=128, intensity=1.22)
    link_vis, mesh_vis, f_idxs, b_idxs = build_parameterized_serpworm_visuals(
        mounts, atlas, body_offset=0, style='silver', shared_meshes=shared_meshes,
    )
    # Identify servo & wheel drop-strut LinkVisualSpec indices for lockstep silver->gold morphing
    servo_p_idxs = [i for i, lv in enumerate(link_vis) if lv.body_id < 10 and lv.shape == 'box']
    strut_p_idxs = [i for i, lv in enumerate(link_vis) if lv.body_id >= 10 and lv.shape == 'box']

    rib_faces, rib_uvs = build_solid_ribbons_topology(n_robots=1)
    rib_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.90, roughness=0.15).with_texture(q_tid)
    deform_spec = DeformableMeshSpec(
        faces=rib_faces, num_vertices=int(rib_uvs.shape[0]),
        material=rib_mat, uvs=rib_uvs, seg_id=2000, two_sided=True,
    )

    # Subtle matte dark-slate architectural display plinth beneath the turntable robot
    alu_tid = atlas.texture_id('brushed_aluminum')
    plinth = make_beveled_box_mesh((0.64, 0.30, 0.012), bevel=0.005, segments=3, uv_scale=1.6)
    m_plinth = PbrMaterial((0.22, 0.24, 0.29), metallic=0.35, roughness=0.38).with_texture(
        alu_tid, uv_scale=(2.0, 2.0), normal_strength=0.4, albedo_tint=(0.24, 0.26, 0.32),
    )
    static_meshes = [MeshVisualSpec.static(plinth, m_plinth, world_pos=(0.0, 0.0, -0.012), seg_id=101)]

    cfg = PbrCameraCfg(
        width=width, height=height, fov_y_deg=36.0, supersample=supersample,
        shadow_samples=4, ao_samples=4, sun_azimuth_deg=-108.0, sun_elevation_deg=42.0,
        sun_intensity=3.25, fill_intensity=0.30, ambient_scale=0.58, exposure=0.98, fog_density=0.002,
    )
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=-0.024, mat_id=0)])
    cam = GpuPbrCamera(
        cfg, link_vis, mesh_visuals=mesh_vis + static_meshes,
        deformable_mesh=deform_spec, texture_atlas=atlas, hdri=hdri,
        world=world, batch=1, device=dev,
    )

    bx_t = torch.zeros((1, 30, 7), device=dev, dtype=torch.float32)
    dv_t = torch.zeros((1, int(rib_uvs.shape[0]), 3), device=dev, dtype=torch.float32)

    key_indices = set(np.linspace(0, max(num_frames - 1, 0), 6, dtype=int).tolist())
    frames: list[np.ndarray] = []
    keyframes: list[np.ndarray] = []

    m_span = max(float(np.linalg.norm(m_seq[-1] - m_seq[0])), 1e-6)
    az0, az1 = math.radians(-124.0), math.radians(-62.0)
    el = math.radians(22.0)
    dist = 1.15
    t0 = time.perf_counter()
    for fi in range(num_frames):
        frac = fi / max(num_frames - 1, 1)
        # Lockstep silver->champagne-gold anodizing tied directly to actual physical morph progress!
        w_gold = float(np.clip(np.linalg.norm(m_seq[fi] - m_seq[0]) / m_span, 0.0, 1.0))
        _blend_robot_anodizing_gpu(cam, f_idxs, b_idxs, servo_p_idxs, strut_p_idxs, w_gold)

        at, _ab, _al, aw = (float(c) for c in m_seq[fi])
        xr = x_seq[fi]
        bx_t[0].copy_(torch.from_numpy(build_robot_body_poses_30(xr[:10], mounts, alpha_W=aw)))
        dv_t[0].copy_(torch.from_numpy(
            compute_solid_ribbons_verts(xr, strip_nodes, transforms, anchors, guides, mounts, alpha_t=at, alpha_W=aw)
        ))

        az = az0 + (az1 - az0) * (0.5 - 0.5 * math.cos(math.pi * frac))
        eye = (dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), 0.11 + dist * math.sin(el))
        cp = look_at_pose(eye, (0.0, 0.0, 0.11), device=dev).reshape(1, 7)
        cam.render(bx_t, cp, deform_verts=dv_t)
        fr = cam.rgb_uint8()[0].cpu().numpy().copy()
        frames.append(fr)
        if fi in key_indices:
            keyframes.append(fr)

    info = {
        'frames': num_frames,
        'morph_start': [round(float(c), 3) for c in m_seq[0]],
        'morph_end': [round(float(c), 3) for c in m_seq[-1]],
        'render_sec': round(time.perf_counter() - t0, 2),
    }
    return frames, keyframes, info


# ---------------------------------------------------------------------------
# Act 2 Renderer: Head-to-Head 2-Lane Side-by-Side Live Race (~8 s, ~240 frames)
# ---------------------------------------------------------------------------
def render_race_frames(
    race_npz: Path,
    *,
    atlas: Any,
    shared_meshes: dict[str, Any],
    width: int = 1280,
    height: int = 720,
    supersample: int = 2,
    device: str = 'cuda',
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """Render Act 2: side-by-side 2-lane race (Original Silver CAD vs Co-Design Champagne-Gold)."""
    dev = torch.device(device)
    d = np.load(race_npz)

    x_base = np.asarray(d['x_610_base'], dtype=np.float32)  # (T, 610, 7)
    x_opt = np.asarray(d['x_610_opt'], dtype=np.float32)    # (T, 610, 7)
    T = min(int(x_base.shape[0]), int(x_opt.shape[0]))
    x_base = x_base[:T]
    x_opt = x_opt[:T]

    m_base = np.asarray(d['morph_base'], dtype=np.float64).reshape(4) if 'morph_base' in d else np.ones(4)
    m_opt = np.asarray(d['morph_opt'], dtype=np.float64).reshape(4) if 'morph_opt' in d else np.ones(4)
    strip_nodes = np.asarray(d['strip_nodes'], dtype=np.int64)
    transforms = np.asarray(d['transforms'], dtype=np.float64)
    anchors = np.asarray(d['anchors'], dtype=np.float64)
    guides = np.asarray(d['guides'], dtype=np.float64)
    mounts = np.asarray(d['wheel_mounts'] if 'wheel_mounts' in d else d['mounts'], dtype=np.float64)

    # Align BOTH robots cleanly nose-to-nose at frame 0 along exact crimson start line!
    # Determine travel sign (+X or -X) from optimal robot displacement
    travel_dx = float(x_opt[-1, :10, 0].mean() - x_opt[0, :10, 0].mean())
    if travel_dx <= 0.0:
        # Moving in -X -> nose is min-X plate (plate 9)
        nose_base0 = float(x_base[0, :10, 0].min())
        nose_opt0 = float(x_opt[0, :10, 0].min())
    else:
        nose_base0 = float(x_base[0, :10, 0].max())
        nose_opt0 = float(x_opt[0, :10, 0].max())
    # Shift x_opt by tiny offset ONLY if initial noses differ by > 1 mm (preserves exact displacement!)
    opt_x_shift = nose_base0 - nose_opt0
    if abs(opt_x_shift) > 1e-4:
        x_opt = x_opt.copy()
        x_opt[:, :, 0] += opt_x_shift
    start_line_x = nose_base0

    # Check whether Track 2 exported twin-lane MPM sand heightfields!
    has_dual_sand = ('sand_hf_base' in d and 'sand_hf_opt' in d)
    # Camera sits on +Y looking toward -Y so -X travel runs naturally LEFT-TO-RIGHT across the frame!
    # Foreground lane (+Y): Champagne-Gold Co-Design Optimal; Parallel far lane (-Y): Original Silver CAD.
    lane_sep = float(d['lane_y_offset']) if 'lane_y_offset' in d else 0.280
    lane_y_opt = +lane_sep
    lane_y_base = -lane_sep

    q_tid = atlas.texture_id('serpworm_quartz')
    oak_tid = atlas.texture_id('oak_wood')
    hdri = make_outdoor_daylight_hdri(256, 128, sun_azimuth_deg=24.0, sun_elevation_deg=18.0, intensity=1.12)

    # 60 bodies total: 0..29 = Original Silver CAD (far lane -Y), 30..59 = Co-Design Champagne-Gold (near lane +Y)
    lv0, mv0, _, _ = build_parameterized_serpworm_visuals(
        mounts, atlas, body_offset=0, style='silver', seg_id_offset=1, shared_meshes=shared_meshes,
    )
    lv1, mv1, _, _ = build_parameterized_serpworm_visuals(
        mounts, atlas, body_offset=30, style='gold', seg_id_offset=21, shared_meshes=shared_meshes,
    )
    link_vis = lv0 + lv1
    mesh_vis = mv0 + mv1

    rib_faces, rib_uvs = build_solid_ribbons_topology(n_robots=2)
    V_ribs = int(rib_uvs.shape[0])
    V_per_rob = V_ribs // 2

    static_meshes: list[MeshVisualSpec] = []
    floor_z = 0.0
    part_spec: ParticleCloudVisualSpec | None = None
    hf_b_raw = hf_o_raw = None
    lg_b_raw = lg_o_raw = None
    nx_r = ny_r = 0
    gx_b = gy_b = gx_o = gy_o = None
    hf_b0 = hf_o0 = None
    sb_x0 = sb_x1 = sb_y0 = sb_y1 = 0.0
    max_loose = 0

    if has_dual_sand:
        hf_b_raw = np.asarray(d['sand_hf_base'], dtype=np.float32)[:T]
        hf_o_raw = np.asarray(d['sand_hf_opt'], dtype=np.float32)[:T]
        sb_key = 'sand_bounds_base' if 'sand_bounds_base' in d else 'sand_bounds'
        sb_arr = np.asarray(d[sb_key], dtype=np.float64)
        if sb_arr.shape == (2, 3):
            sb_x0, sb_y0, sb_z0 = float(sb_arr[0, 0]), float(sb_arr[0, 1]), float(sb_arr[0, 2])
            sb_x1, sb_y1 = float(sb_arr[1, 0]), float(sb_arr[1, 1])
        else:
            sb_f = sb_arr.reshape(-1)
            sb_x0, sb_x1, sb_y0, sb_y1, sb_z0 = float(sb_f[0]), float(sb_f[1]), float(sb_f[2]), float(sb_f[3]), float(sb_f[4])

        by_half = 0.5 * (sb_y1 - sb_y0)
        lane_sep = max(lane_sep, by_half + 0.028)
        lane_y_opt = +lane_sep
        lane_y_base = -lane_sep
        floor_z = sb_z0 - 0.004

        nx_r = min(124, int(hf_b_raw.shape[1]))
        ny_r = min(62, int(hf_b_raw.shape[2]))
        if 'sand_hf_x_base' in d and 'sand_hf_y_base' in d:
            xs_src = np.asarray(d['sand_hf_x_base'], dtype=np.float32)
            ys_src = np.asarray(d['sand_hf_y_base'], dtype=np.float32)
            xs_b = np.linspace(float(xs_src[0]), float(xs_src[-1]), nx_r, dtype=np.float32)
            ys_b = np.linspace(float(ys_src[0]), float(ys_src[-1]), ny_r, dtype=np.float32)
        else:
            xs_b = np.linspace(sb_x0 + 0.004, sb_x1 - 0.004, nx_r, dtype=np.float32)
            ys_b = np.linspace(sb_y0 + 0.003, sb_y1 - 0.003, ny_r, dtype=np.float32)
        gx_b, gy_b = np.meshgrid(xs_b, ys_b + lane_y_base, indexing='ij')
        gx_o, gy_o = np.meshgrid(xs_b + float(opt_x_shift), ys_b + lane_y_opt, indexing='ij')

        hf_faces = build_tiled_heightfield_topology(nx_r, ny_r)
        V_hf = nx_r * ny_r
        hf_b0 = _smooth_hf_2d(_resample_grid_bilinear(hf_b_raw[0], nx_r, ny_r), passes=2)
        hf_o0 = _smooth_hf_2d(_resample_grid_bilinear(hf_o_raw[0], nx_r, ny_r), passes=2)
        uv_b0 = compute_sand_uvs(gx_b, gy_b, np.zeros_like(hf_b0))
        uv_o0 = compute_sand_uvs(gx_o, gy_o, np.zeros_like(hf_o0))

        comb_faces = np.ascontiguousarray(
            np.concatenate([rib_faces, hf_faces + V_ribs, hf_faces + V_ribs + V_hf], axis=0), dtype=np.int32,
        )
        comb_uvs = np.ascontiguousarray(np.concatenate([rib_uvs, uv_b0, uv_o0], axis=0), dtype=np.float32)
        V_tot = V_ribs + 2 * V_hf

        # Beveled oak twin-lane sandbox framing with ONE shared sleek center divider beam!
        bx_mid = 0.5 * (sb_x0 + sb_x1)
        bx_half = 0.5 * (sb_x1 - sb_x0)
        nom_top = float(np.quantile(hf_b_raw[0], 0.85))
        curb_top = nom_top + 0.018
        curb_hh = max(0.020, 0.5 * (curb_top - floor_z))
        curb_cz = floor_z + curb_hh
        div_hy = max(0.014, lane_sep - by_half + 0.004)
        outer_y = lane_sep + by_half + 0.016

        m_oak = PbrMaterial((0.90, 0.85, 0.78), metallic=0.0, roughness=0.54).with_texture(
            oak_tid, uv_scale=(1.8, 1.8), normal_strength=0.90, albedo_tint=(0.90, 0.85, 0.78),
        )
        rail_outer = make_beveled_box_mesh((bx_half + 0.036, 0.018, curb_hh), bevel=0.004, segments=2, uv_scale=2.0)
        rail_center = make_beveled_box_mesh((bx_half + 0.036, div_hy, curb_hh), bevel=0.004, segments=2, uv_scale=2.0)
        rail_end = make_beveled_box_mesh((0.018, outer_y + 0.018, curb_hh), bevel=0.004, segments=2, uv_scale=2.0)
        static_meshes.extend([
            MeshVisualSpec.static(rail_outer, m_oak, world_pos=(bx_mid, +outer_y, curb_cz), seg_id=101),
            MeshVisualSpec.static(rail_outer, m_oak, world_pos=(bx_mid, -outer_y, curb_cz), seg_id=101),
            MeshVisualSpec.static(rail_center, m_oak, world_pos=(bx_mid, 0.0, curb_cz), seg_id=101),
            MeshVisualSpec.static(rail_end, m_oak, world_pos=(bx_mid + bx_half + 0.018, 0.0, curb_cz), seg_id=102),
            MeshVisualSpec.static(rail_end, m_oak, world_pos=(bx_mid - bx_half - 0.018, 0.0, curb_cz), seg_id=102),
        ])

        # Crisp crimson start-gate markers flush on outer oak rails + wide center divider (zero sand clipping!)
        m_red = PbrMaterial((0.90, 0.12, 0.12), metallic=0.1, roughness=0.30)
        cap_out = make_beveled_box_mesh((0.007, 0.020, 0.0035), bevel=0.001, segments=1)
        cap_mid = make_beveled_box_mesh((0.007, div_hy + 0.002, 0.0035), bevel=0.001, segments=1)
        static_meshes.extend([
            MeshVisualSpec.static(cap_out, m_red, world_pos=(start_line_x, +outer_y, curb_top + 0.002), seg_id=105),
            MeshVisualSpec.static(cap_out, m_red, world_pos=(start_line_x, -outer_y, curb_top + 0.002), seg_id=105),
            MeshVisualSpec.static(cap_mid, m_red, world_pos=(start_line_x, 0.0, curb_top + 0.002), seg_id=105),
        ])
        # Subtle 100 mm emerald-teal distance tick marks along the wide center divider (zero text!)
        dir_s = -1.0 if travel_dx <= 0.0 else +1.0
        m_tick = PbrMaterial((0.18, 0.62, 0.50), metallic=0.15, roughness=0.35)
        tick_mid = make_beveled_box_mesh((0.004, div_hy * 0.72, 0.0025), bevel=0.0008, segments=1)
        for k in range(1, 7):
            tx = start_line_x + dir_s * 0.10 * k
            if sb_x0 + 0.04 < tx < sb_x1 - 0.04:
                static_meshes.append(
                    MeshVisualSpec.static(tick_mid, m_tick, world_pos=(tx, 0.0, curb_top + 0.0015), seg_id=106)
                )

        # Keep clean sculpted Klár-2016 heightfield with raking daylight shadows (zero 1-px micro-dot noise)
    else:
        comb_faces = rib_faces
        comb_uvs = rib_uvs
        V_tot = V_ribs
        # Clean studio raceway: crimson start line + subtle 200 mm distance tick bars (zero text!)
        m_red = PbrMaterial((0.88, 0.14, 0.14), metallic=0.1, roughness=0.32)
        m_tick = PbrMaterial((0.28, 0.56, 0.46), metallic=0.2, roughness=0.40)
        m_div = PbrMaterial((0.68, 0.72, 0.78), metallic=0.25, roughness=0.45)
        start_bar = make_beveled_box_mesh((0.006, 0.58, 0.0015), bevel=0.0006, segments=1)
        static_meshes.append(MeshVisualSpec.static(start_bar, m_red, world_pos=(start_line_x, 0.0, 0.0015), seg_id=105))
        dir_s = -1.0 if travel_dx <= 0.0 else +1.0
        tick_bar = make_beveled_box_mesh((0.003, 0.56, 0.0010), bevel=0.0004, segments=1)
        for k in range(1, 10):
            static_meshes.append(
                MeshVisualSpec.static(tick_bar, m_tick, world_pos=(start_line_x + dir_s * 0.20 * k, 0.0, 0.0010), seg_id=106)
            )
        div_bar = make_beveled_box_mesh((1.6, 0.003, 0.0010), bevel=0.0004, segments=1)
        static_meshes.append(MeshVisualSpec.static(div_bar, m_div, world_pos=(start_line_x + dir_s * 0.45, 0.0, 0.0010), seg_id=107))

    comb_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.84).with_texture(q_tid)
    deform_spec = DeformableMeshSpec(
        faces=comb_faces, num_vertices=V_tot,
        material=comb_mat, uvs=comb_uvs, seg_id=2000, two_sided=True,
    )
    cfg = PbrCameraCfg(
        width=width, height=height, fov_y_deg=36.0, supersample=supersample,
        shadow_samples=4, ao_samples=4, sun_azimuth_deg=24.0, sun_elevation_deg=18.0,
        sun_intensity=3.65, sun_color=(1.0, 0.90, 0.74),
        fill_intensity=0.22, fill_color=(0.68, 0.78, 0.96),
        ambient_scale=0.44, exposure=0.98, fog_density=0.0015,
    )
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=floor_z, mat_id=0)])
    cam = create_pbr_camera(
        cfg, link_vis, backend='auto', mesh_visuals=mesh_vis + static_meshes,
        deformable_mesh=deform_spec, particle_visual=part_spec,
        texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev,
    )

    bx_t = torch.zeros((1, 60, 7), device=dev, dtype=torch.float32)
    dv_t = torch.zeros((1, V_tot, 3), device=dev, dtype=torch.float32)
    v_buf = np.empty((V_tot, 3), dtype=np.float32)
    pt_t = torch.full((1, max_loose, 3), float('nan'), device=dev, dtype=torch.float32) if max_loose > 0 else None
    if has_dual_sand and gx_b is not None and gy_b is not None and gx_o is not None and gy_o is not None:
        xy_b = np.stack([gx_b, gy_b], axis=-1).reshape(-1, 2)
        xy_o = np.stack([gx_o, gy_o], axis=-1).reshape(-1, 2)
        V_hf = nx_r * ny_r
    else:
        xy_b = xy_o = None
        V_hf = 0

    at_b, _, _, aw_b = (float(c) for c in m_base)
    at_o, _, _, aw_o = (float(c) for c in m_opt)

    # Smooth broadside-elevated 3/4 side-tracking camera on +Y so -X travel runs cleanly LEFT-TO-RIGHT!
    cam_dx = -0.14 if travel_dx <= 0.0 else +0.14
    cam_dy = +1.28
    cam_dz = 0.78

    x0_mid = 0.5 * (float(x_base[0, :10, 0].mean()) + float(x_opt[0, :10, 0].mean()))
    look_smooth = np.array([x0_mid, 0.0, 0.07], dtype=np.float64)

    key_indices = set(np.linspace(0, max(T - 1, 0), 6, dtype=int).tolist())
    frames: list[np.ndarray] = []
    keyframes: list[np.ndarray] = []

    def _filter_kicked_grains(pts: np.ndarray, hf: np.ndarray, y_off: float, x_lo: float, x_hi: float) -> np.ndarray:
        """Select only genuinely kicked-up micro-grains perched above local displaced berms inside robot span."""
        valid = np.isfinite(pts[:, 0]) & (pts[:, 0] >= x_lo) & (pts[:, 0] <= x_hi)
        p = pts[valid]
        if p.shape[0] == 0:
            return np.empty((0, 3), dtype=np.float32)
        ix = np.clip(((p[:, 0] - sb_x0) / max(sb_x1 - sb_x0, 1e-6) * (nx_r - 1)).astype(np.int32), 0, nx_r - 1)
        iy = np.clip(((p[:, 1] - sb_y0) / max(sb_y1 - sb_y0, 1e-6) * (ny_r - 1)).astype(np.int32), 0, ny_r - 1)
        loc_z = hf[ix, iy]
        # Keep only grains clearly kicked up above the local berm surface (> +2.5 mm)
        keep = p[:, 2] > (loc_z + 0.0025)
        pk = p[keep].copy()
        pk[:, 1] += float(y_off)
        return pk.astype(np.float32)

    t0 = time.perf_counter()
    for fi in range(T):
        xb = x_base[fi]
        xo = x_opt[fi]
        bx_t[0, 0:30].copy_(torch.from_numpy(build_robot_body_poses_30(xb[:10], mounts, alpha_W=aw_b, y_offset=lane_y_base)))
        bx_t[0, 30:60].copy_(torch.from_numpy(build_robot_body_poses_30(xo[:10], mounts, alpha_W=aw_o, y_offset=lane_y_opt)))

        v_buf[0:V_per_rob] = compute_solid_ribbons_verts(
            xb, strip_nodes, transforms, anchors, guides, mounts, alpha_t=at_b, alpha_W=aw_b, y_offset=lane_y_base,
        )
        v_buf[V_per_rob:V_ribs] = compute_solid_ribbons_verts(
            xo, strip_nodes, transforms, anchors, guides, mounts, alpha_t=at_o, alpha_W=aw_o, y_offset=lane_y_opt,
        )

        pt_arg: torch.Tensor | None = None
        if has_dual_sand and hf_b_raw is not None and hf_o_raw is not None and xy_b is not None and xy_o is not None and hf_b0 is not None and hf_o0 is not None:
            hb = _smooth_hf_2d(_resample_grid_bilinear(hf_b_raw[fi], nx_r, ny_r), passes=2)
            ho = _smooth_hf_2d(_resample_grid_bilinear(hf_o_raw[fi], nx_r, ny_r), passes=2)
            v_buf[V_ribs : V_ribs + V_hf, :2] = xy_b
            v_buf[V_ribs : V_ribs + V_hf, 2] = hb.reshape(-1)
            v_buf[V_ribs + V_hf :, :2] = xy_o
            v_buf[V_ribs + V_hf :, 2] = ho.reshape(-1)
            if cam._def_uvs is not None and gx_b is not None and gy_b is not None and gx_o is not None and gy_o is not None:
                cb = np.clip((-(hb - hf_b0) - 0.0008) / 0.0075, 0.0, 1.0)
                co = np.clip((-(ho - hf_o0) - 0.0008) / 0.0075, 0.0, 1.0)
                cam._def_uvs[V_ribs : V_ribs + V_hf].copy_(torch.from_numpy(compute_sand_uvs(gx_b, gy_b, cb)).to(dev))
                cam._def_uvs[V_ribs + V_hf :].copy_(torch.from_numpy(compute_sand_uvs(gx_o, gy_o, co)).to(dev))
            if pt_t is not None and lg_b_raw is not None and lg_o_raw is not None:
                gb = _filter_kicked_grains(lg_b_raw[fi], hb, lane_y_base, float(xb[:10, 0].min()) - 0.06, float(x_base[0, :10, 0].max()) + 0.04)
                go = _filter_kicked_grains(lg_o_raw[fi], ho, lane_y_opt, float(xo[:10, 0].min()) - 0.06, float(x_opt[0, :10, 0].max()) + 0.04)
                if gb.shape[0] > max_loose // 2:
                    gb = gb[:: max(1, gb.shape[0] // (max_loose // 2))][: max_loose // 2]
                if go.shape[0] > max_loose // 2:
                    go = go[:: max(1, go.shape[0] // (max_loose // 2))][: max_loose // 2]
                g_all = np.concatenate([gb, go], axis=0) if (gb.shape[0] + go.shape[0]) > 0 else np.empty((0, 3), dtype=np.float32)
                pt_t.fill_(float('nan'))
                if g_all.shape[0] > 0:
                    n_g = min(int(g_all.shape[0]), max_loose)
                    pt_t[0, :n_g].copy_(torch.from_numpy(g_all[:n_g]))
                pt_arg = pt_t

        dv_t[0].copy_(torch.from_numpy(v_buf))

        # Track midpoint between the two racing robots so BOTH stay comfortably framed as gold pulls ahead!
        xm = 0.45 * float(xb[:10, 0].mean()) + 0.55 * float(xo[:10, 0].mean())
        tgt = np.array([xm, 0.0, 0.07], dtype=np.float64)
        look_smooth = 0.88 * look_smooth + 0.12 * tgt if fi > 0 else tgt
        eye = (float(look_smooth[0] + cam_dx), float(look_smooth[1] + cam_dy), float(look_smooth[2] + cam_dz))
        cp = look_at_pose(eye, tuple(float(c) for c in look_smooth), device=dev).reshape(1, 7)

        cam.render(bx_t, cp, deform_verts=dv_t, particle_pos=pt_arg)
        fr = cam.rgb_uint8()[0].cpu().numpy().copy()
        frames.append(fr)
        if fi in key_indices:
            keyframes.append(fr)

    dist_b = abs(float(x_base[-1, :10, 0].mean() - x_base[0, :10, 0].mean()))
    dist_o = abs(float(x_opt[-1, :10, 0].mean() - x_opt[0, :10, 0].mean()))
    info = {
        'frames': T,
        'has_dual_sand': has_dual_sand,
        'dist_base_m': round(dist_b, 3),
        'dist_opt_m': round(dist_o, 3),
        'morph_base': [round(float(c), 3) for c in m_base],
        'morph_opt': [round(float(c), 3) for c in m_opt],
        'render_sec': round(time.perf_counter() - t0, 2),
    }
    return frames, keyframes, info


# ---------------------------------------------------------------------------
# Full 2-Act Assembler (Act 1 Evolution -> Smooth Crossfade -> Act 2 Race)
# ---------------------------------------------------------------------------
def record_codesign_evolution_and_race(
    evo_npz: Path,
    race_npz: Path,
    out_dir: Path = DEFAULT_ARTIFACT_DIR,
    *,
    width: int = 1280,
    height: int = 720,
    supersample: int = 2,
    fps: int = 30,
    evo_frames: int = 120,
    crossfade_frames: int = 12,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Render & encode ``serpworm_codesign_evolution_and_race.mp4`` + both 6-frame keyframe strips."""
    atlas = build_quartz_studio_atlas(size=1024)
    shared_meshes: dict[str, Any] = {}

    act1_frames, act1_keys, info1 = render_evolution_frames(
        evo_npz, atlas=atlas, shared_meshes=shared_meshes,
        width=width, height=height, supersample=supersample, num_frames=evo_frames, device=device,
    )
    act2_frames, act2_keys, info2 = render_race_frames(
        race_npz, atlas=atlas, shared_meshes=shared_meshes,
        width=width, height=height, supersample=supersample, device=device,
    )

    out_mp4 = out_dir / 'serpworm_codesign_evolution_and_race.mp4'
    evo_kf_png = out_dir / 'serpworm_codesign_evolution_keyframes.png'
    race_kf_png = out_dir / 'serpworm_codesign_race_keyframes.png'

    _save_keyframe_strip(act1_keys, evo_kf_png, cols=3)
    _save_keyframe_strip(act2_keys, race_kf_png, cols=3)

    proc = _open_ffmpeg_writer(out_mp4, width, height, fps)
    assert proc.stdin is not None
    # Act 1
    for fr in act1_frames:
        proc.stdin.write(fr.tobytes())
    # Smooth cross-dissolve (Act 1 final -> Act 2 start)
    last_a = act1_frames[-1].astype(np.float32)
    first_b = act2_frames[0].astype(np.float32)
    for k in range(1, crossfade_frames + 1):
        a = k / float(crossfade_frames + 1)
        blend = np.clip((1.0 - a) * last_a + a * first_b + 0.5, 0.0, 255.0).astype(np.uint8)
        proc.stdin.write(blend.tobytes())
    # Act 2
    for fr in act2_frames:
        proc.stdin.write(fr.tobytes())

    proc.stdin.close()
    err = proc.stderr.read().decode('utf-8', errors='replace') if proc.stderr else ''
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'ffmpeg failed ({rc}): {err[-400:]}')

    total_frames = len(act1_frames) + crossfade_frames + len(act2_frames)
    return {
        'mp4': str(out_mp4),
        'evo_keyframes': str(evo_kf_png),
        'race_keyframes': str(race_kf_png),
        'total_frames': total_frames,
        'duration_s': round(total_frames / float(fps), 2),
        'size_kb': round(out_mp4.stat().st_size / 1024.0, 1),
        'act1': info1,
        'act2': info2,
    }


def _run_self_test(out_png: Path) -> None:
    """Render a 1-frame dual-lane side-by-side self-test (Silver CAD vs Champagne-Gold Co-Design)."""
    from serpworm.physics.gpu_core import GPUCore

    dev = torch.device('cuda')
    core = GPUCore(count=5, batch=1, device=dev)
    x0 = core.x[0].detach().cpu().numpy().astype(np.float32)
    mounts = core.mounts.detach().cpu().numpy()
    sn = core.nodes.detach().cpu().numpy()
    transforms = core.transforms.detach().cpu().numpy()
    anchors = core.anchors.detach().cpu().numpy()
    guides = core.guides.detach().cpu().numpy()

    # Construct visibly distinct Co-Design Optimal preview pose (stretched alpha_L=1.18, wider alpha_W=1.24, thicker alpha_t=1.28)
    x_opt = x0.copy()
    xc = float(x0[:10, 0].mean())
    x_opt[:, 0] = xc + (x0[:, 0] - xc) * 1.18 - 0.16  # slightly ahead
    x_opt[10:, 2] = x0[10:, 2] + 0.010 * ((x0[10:, 2] - 0.13) / 0.08)

    atlas = build_quartz_studio_atlas(size=512)
    q_tid = atlas.texture_id('serpworm_quartz')
    hdri = make_studio_softbox_hdri(256, 128, intensity=1.20)
    shared: dict[str, Any] = {}
    lv0, mv0, _, _ = build_parameterized_serpworm_visuals(mounts, atlas, body_offset=0, style='silver', seg_id_offset=1, shared_meshes=shared)
    lv1, mv1, _, _ = build_parameterized_serpworm_visuals(mounts, atlas, body_offset=30, style='gold', seg_id_offset=21, shared_meshes=shared)
    rib_faces, rib_uvs = build_solid_ribbons_topology(n_robots=2)
    deform_spec = DeformableMeshSpec(
        faces=rib_faces, num_vertices=int(rib_uvs.shape[0]),
        material=PbrMaterial((1, 1, 1), 0.90, 0.15).with_texture(q_tid), uvs=rib_uvs, seg_id=2000, two_sided=True,
    )
    m_red = PbrMaterial((0.88, 0.14, 0.14), 0.1, 0.32)
    start_bar = make_beveled_box_mesh((0.006, 0.56, 0.0015), bevel=0.0005, segments=1)
    static_m = [MeshVisualSpec.static(start_bar, m_red, world_pos=(float(x0[:10, 0].min()), 0.0, 0.0015), seg_id=105)]

    cfg = PbrCameraCfg(width=1280, height=720, fov_y_deg=38.0, supersample=2, shadow_samples=4, ao_samples=4,
                       sun_azimuth_deg=82.0, sun_elevation_deg=32.0, sun_intensity=3.2, ambient_scale=0.52)
    cam = create_pbr_camera(cfg, lv0 + lv1, backend='auto', mesh_visuals=mv0 + mv1 + static_m, deformable_mesh=deform_spec,
                            texture_atlas=atlas, hdri=hdri, world=ComposableSDFWorld([HeightFieldSDF()]), batch=1, device=dev)
    try:
        bx = np.concatenate([
            build_robot_body_poses_30(x0[:10], mounts, alpha_W=1.0, y_offset=+0.26),
            build_robot_body_poses_30(x_opt[:10], mounts, alpha_W=1.24, y_offset=-0.26),
        ], axis=0)
        dv = np.concatenate([
            compute_solid_ribbons_verts(x0, sn, transforms, anchors, guides, mounts, alpha_t=1.0, alpha_W=1.0, y_offset=+0.26),
            compute_solid_ribbons_verts(x_opt, sn, transforms, anchors, guides, mounts, alpha_t=1.28, alpha_W=1.24, y_offset=-0.26),
        ], axis=0)
        cp = look_at_pose((xc + 0.35, -1.18, 0.72), (xc - 0.08, 0.0, 0.10), device=dev).reshape(1, 7)
        bx_gpu = torch.from_numpy(bx).to(dev).unsqueeze(0)
        dv_gpu = torch.from_numpy(dv).to(dev).unsqueeze(0)
        cam.render(bx_gpu, cp, deform_verts=dv_gpu)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cam.render(bx_gpu, cp, deform_verts=dv_gpu)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        out_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(cam.rgb_uint8()[0].cpu().numpy(), mode='RGB').save(out_png)
        print(f'[CoDesign CAD Self-Test] saved={out_png} | 1280x720 2x2 SSAA dual-robot steady-state={ms:.1f} ms')
    finally:
        cam.close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Render Phase-11 Co-Design Morphology Evolution + Race HD Studio Video.')
    ap.add_argument('--evo-npz', type=Path, default=None, help='Path to codesign_evolution_morph.npz')
    ap.add_argument('--race-npz', type=Path, default=None, help='Path to codesign_race_traj.npz')
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_ARTIFACT_DIR)
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--supersample', type=int, default=2)
    ap.add_argument('--self-test-png', type=Path, default=None)
    args = ap.parse_args(argv)

    if args.self_test_png is not None:
        _run_self_test(args.self_test_png)
        return
    if args.evo_npz is None or args.race_npz is None:
        ap.error('Provide both --evo-npz and --race-npz (or --self-test-png)')
    res = record_codesign_evolution_and_race(
        args.evo_npz, args.race_npz, args.out_dir,
        width=args.width, height=args.height, supersample=args.supersample,
    )
    print('[CoDesign Evolution & Race Video]', res)


if __name__ == '__main__':
    main()
