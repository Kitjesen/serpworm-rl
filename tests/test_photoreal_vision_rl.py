"""Phase-7 Track 2 Verification Suite: Photoreal Mesh/Texture/IBL GPU PBR + End-to-End GPU Vision RL.

Verifies on live RTX 5060 CUDA hardware:
  1. Procedural PBR textures (all 8 materials), external PNG loading, ``TextureAtlas``, & ``HdriEnvMap``
  2. Instanced ``TriangleMeshAsset`` BVH raytracing (``MeshVisualSpec`` for body/object/static) with
     barycentric smooth normals, UV texture mapping, ray-traced shadows, zero-rebuild dynamic transforms,
     bitwise-0.0 ``CUDAGraph`` parity, and zero host sync (``set_sync_debug_mode('error')``)
  3. Panoramic HDRI specular/diffuse IBL reflections & 1+1 (2-bounce) indirect diffuse GI color bleeding
  4. RealSense D435i quadratic depth noise, grazing-edge silhouette dropout, and per-env lighting/albedo DR
  5. End-to-end GPU ``64x64`` RGB-D pixel-input Franka Vision RL policy evaluation + blind-image ablation
  6. Photoreal 4-panel native FlexGraph showcase render (``phase7_photoreal_mesh_pbr.png``)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from flexgraph.assets_zoo import load_zoo_robot
from flexgraph.featherstone import FeatherstoneGpuSolver, compile_articulation_tree
from flexgraph.render.mesh_textures import (
    HdriEnvMap,
    PbrTextureSet,
    TextureAtlas,
    TriangleMeshAsset,
    build_default_texture_atlas,
    load_hdri_image,
    load_pbr_texture_from_png,
    make_beveled_box_mesh,
    make_ceramic_mug_mesh,
    make_outdoor_daylight_hdri,
    make_sculpted_go2_shell_mesh,
    make_sculpted_link_mesh,
    make_studio_softbox_hdri,
)
from flexgraph.render.pbr_camera_gpu import (
    CameraSensorNoiseCfg,
    GpuPbrCamera,
    LinkVisualSpec,
    MeshVisualSpec,
    ObjectVisualSpec,
    PBR_PALETTE,
    PbrCameraCfg,
    PbrMaterial,
    build_robot_visuals_from_graph,
    depth_to_colormap,
    is_pbr_renderer_available,
    look_at_pose,
    orbit_pose,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from flexgraph.sensors.bvh import GpuTriangleBVH, make_stairs_mesh

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_pbr_renderer_available()),
    reason='CUDA GPU + NVRTC required for photoreal PBR & Vision RL tests',
)

SHOWCASE_PATH = Path(
    os.environ.get('SERPWORM_ARTIFACT_DIR', str(ROOT / 'runs' / 'test_artifacts'))
) / 'phase7_photoreal_mesh_pbr.png'


def _flat_world(mat_id: int = 0) -> ComposableSDFWorld:
    return ComposableSDFWorld(primitives=[HeightFieldSDF(mat_id=mat_id)])


def _to_pil(rgb_hw3: torch.Tensor) -> Image.Image:
    arr = (rgb_hw3.detach().clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
    return Image.fromarray(arr, mode='RGB')


def _draw_caption(img: Image.Image, text: str) -> Image.Image:
    out = img.copy().convert('RGBA')
    overlay = Image.new('RGBA', out.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    pad_x, pad_y = 12, 7
    bbox = draw.textbbox((0, 0), text)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    box = (12, 12, 12 + tw + 2 * pad_x, 12 + th + 2 * pad_y)
    draw.rounded_rectangle(box, radius=7, fill=(14, 18, 24, 178))
    draw.text((12 + pad_x, 12 + pad_y - 1), text, fill=(244, 247, 252, 255))
    return Image.alpha_composite(out, overlay).convert('RGB')


# ---------------------------------------------------------------------------
# 1. Procedural Textures, External PNG Loader, TextureAtlas & HDRI IBL
# ---------------------------------------------------------------------------
def test_1_procedural_textures_png_loader_and_atlas():
    atlas = build_default_texture_atlas(size=128)
    assert len(atlas) == 8
    expected_names = {
        'brushed_aluminum', 'oak_wood', 'carbon_fiber', 'architectural_concrete',
        'ceramic_tile', 'matte_rubber', 'checkerboard', 'glazed_ceramic',
    }
    assert set(atlas.names) == expected_names
    ar, nm = atlas.to_gpu('cuda')
    assert ar.shape == (8, 128, 128, 4) and nm.shape == (8, 128, 128, 4)
    assert torch.isfinite(ar).all() and torch.isfinite(nm).all()
    # Roughness >= 0.04, normal z > 0, unit normals
    assert float(ar[..., 3].min().item()) >= 0.039
    assert float(nm[..., 2].min().item()) > 0.0
    n_len = torch.linalg.vector_norm(nm[..., :3], dim=-1)
    assert float((n_len - 1.0).abs().max().item()) < 1e-4

    # External PNG round-trip via load_pbr_texture_from_png
    with tempfile.TemporaryDirectory() as td:
        p_alb = Path(td) / 'custom_albedo.png'
        p_rgh = Path(td) / 'custom_rough.png'
        p_nrm = Path(td) / 'custom_normal.png'
        rng = np.random.default_rng(7)
        Image.fromarray(rng.integers(40, 220, size=(64, 64, 3), dtype=np.uint8)).save(p_alb)
        Image.fromarray(np.full((64, 64), 102, dtype=np.uint8)).save(p_rgh)
        nrm_img = np.zeros((64, 64, 3), dtype=np.uint8)
        nrm_img[..., 0] = 128
        nrm_img[..., 1] = 128
        nrm_img[..., 2] = 255
        Image.fromarray(nrm_img).save(p_nrm)

        loaded = load_pbr_texture_from_png(
            p_alb, roughness_path=p_rgh, normal_path=p_nrm, default_metallic=0.3, size=128, name='custom_png'
        )
        assert loaded.name == 'custom_png'
        assert loaded.albedo.shape == (128, 128, 3)
        assert abs(float(loaded.roughness.mean()) - 102.0 / 255.0) < 0.02
        assert abs(float(loaded.normal[..., 2].mean()) - 1.0) < 1e-2
        tid = atlas.add(loaded)
        assert tid == 8 and atlas.texture_id('custom_png') == 8
        ar2, _ = atlas.to_gpu('cuda')
        assert ar2.shape == (9, 128, 128, 4)

        # Equirectangular HDRI image loader + procedural HDRI specular mip hierarchy
        p_sky = Path(td) / 'sky.png'
        sky_arr = np.zeros((64, 128, 3), dtype=np.uint8)
        sky_arr[:32, :, 2] = 220
        sky_arr[8:16, 40:56, :] = 255
        Image.fromarray(sky_arr).save(p_sky)
        h_png = load_hdri_image(p_sky, width=128, height=64)
        assert h_png.env_mips.shape == (3, 64, 128, 3)

    h_studio = make_studio_softbox_hdri(width=128, height=64)
    h_day = make_outdoor_daylight_hdri(width=128, height=64)
    for h in (h_studio, h_day):
        spec_g, irr_g = h.to_gpu('cuda')
        assert spec_g.shape == (3, 64, 128, 3) and irr_g.shape == (32, 64, 3)
        assert torch.isfinite(spec_g).all() and torch.isfinite(irr_g).all()
        # Prefiltered roughness mips strictly smooth peaks: peak(mip0) > peak(mip1) > peak(mip2)
        p0 = float(spec_g[0].max().item())
        p1 = float(spec_g[1].max().item())
        p2 = float(spec_g[2].max().item())
        assert p0 > p1 > p2 > 0.1, f'Expected monotonic HDRI mip smoothing, got {p0:.2f}, {p1:.2f}, {p2:.2f}'
    print(f'[Textures & HDRI] 9 atlas textures + 2 HDRIs verified (studio peaks {h_studio.env_mips[:, :, :, 0].max(axis=(1,2))})')


# ---------------------------------------------------------------------------
# 2. Instanced TriangleMesh BVH + Smooth Normals + UVs + Shadows + CUDAGraph
# ---------------------------------------------------------------------------
def test_2_instanced_triangle_mesh_bvh_uv_textures_shadows_and_cudagraph():
    atlas = build_default_texture_atlas(size=128)
    hdri = make_studio_softbox_hdri(width=128, height=64)

    box_m = make_beveled_box_mesh((0.12, 0.12, 0.04), bevel=0.008, uv_scale=3.0)
    mug_m = make_ceramic_mug_mesh(radius=0.045, height=0.098, radial_segs=36, handle_segs=18)
    go2_m = make_sculpted_go2_shell_mesh(length=0.22, width=0.09, height=0.07)
    lnk_m = make_sculpted_link_mesh(radius_a=0.036, radius_b=0.028, length=0.16)

    m_oak = PbrMaterial((1.0, 1.0, 1.0)).with_texture(atlas.texture_id('oak_wood'), uv_scale=(2.0, 2.0))
    m_mug = PbrMaterial((1.0, 1.0, 1.0)).with_texture(atlas.texture_id('glazed_ceramic'), uv_scale=(1.5, 1.5))
    m_cf = PbrMaterial((1.0, 1.0, 1.0)).with_texture(atlas.texture_id('carbon_fiber'), uv_scale=(2.0, 2.0))
    m_alu = PbrMaterial((1.0, 1.0, 1.0)).with_texture(atlas.texture_id('brushed_aluminum'), uv_scale=(2.0, 2.0))

    mesh_specs = [
        MeshVisualSpec.static(box_m, m_oak, world_pos=(0.0, 0.0, 0.04), seg_id=501),
        MeshVisualSpec.for_object(0, mug_m, m_mug, seg_id=502),
        MeshVisualSpec.for_body(0, go2_m, m_cf, seg_id=503),
        MeshVisualSpec.for_object(1, lnk_m, m_alu, seg_id=504),
    ]

    B = 4
    cfg = PbrCameraCfg(width=128, height=96, fov_y_deg=46.0, shadows=True, shadow_samples=1, fog_density=0.0)
    cam = GpuPbrCamera(
        cfg,
        mesh_visuals=mesh_specs,
        texture_atlas=atlas,
        hdri=hdri,
        world=_flat_world(),
        batch=B,
        device='cuda',
    )
    assert cam.n_mesh_inst == 4

    body_x = torch.zeros((B, 1, 7), device='cuda', dtype=torch.float32)
    body_x[:, 0, :3] = torch.tensor([-0.14, 0.16, 0.10], device='cuda')
    body_x[:, 0, 6] = 1.0

    obj_x = torch.zeros((B, 2, 7), device='cuda', dtype=torch.float32)
    obj_x[:, 0, :3] = torch.tensor([0.02, -0.02, 0.08], device='cuda')  # mug on oak plinth
    obj_x[:, 0, 6] = 1.0
    obj_x[:, 1, :3] = torch.tensor([0.14, -0.15, 0.02], device='cuda')  # sculpted alu link
    obj_x[:, 1, 6] = 1.0
    # Perturb env 1 mug pose to verify per-env dynamic transforms without BVH rebuild
    obj_x[1, 0, 0] = -0.04
    obj_x[1, 0, 1] = 0.06

    cam_pose = look_at_pose((0.55, 0.25, 0.36), (0.0, 0.0, 0.09), device='cuda').expand(B, 7).contiguous()

    # Verify zero host sync AND bitwise 0.0 CUDAGraph parity!
    graph = cam.capture_graph(body_x, cam_pose, obj_x=obj_x, warmup=2)
    torch.cuda.set_sync_debug_mode('error')
    try:
        res_eager = cam.render(body_x, cam_pose, obj_x=obj_x)
        eager_clone = (res_eager.rgb.clone(), res_eager.depth.clone(), res_eager.normals.clone(), res_eager.seg_id.clone())
        res_graph = graph.replay()
        graph_clone = (res_graph.rgb.clone(), res_graph.depth.clone(), res_graph.normals.clone(), res_graph.seg_id.clone())
    finally:
        torch.cuda.set_sync_debug_mode('default')

    for a, b in zip(eager_clone, graph_clone):
        assert float((a - b).abs().max().item()) == 0.0

    rgb, depth, nrm, seg = eager_clone
    assert torch.isfinite(rgb).all() and torch.isfinite(depth).all() and torch.isfinite(nrm).all()
    for sid in (501, 502, 503, 504):
        cnt = int((seg[0] == sid).sum().item())
        assert cnt > 40, f'Expected instanced mesh seg_id={sid} visible (>40 px), got {cnt}'

    # Dynamic transform moved env 1 mug vs env 0 mug without rebuilding BVH
    mug_diff = float((seg[0] == 502).float().sub((seg[1] == 502).float()).abs().mean().item())
    assert mug_diff > 0.005, f'Dynamic mesh instance did not move between env 0 and env 1 (diff={mug_diff})'

    # Textured oak plinth & carbon-fiber shell have genuine spatial texture variation
    oak_rgb = rgb[0][seg[0] == 501]
    assert float(oak_rgb.std().item()) > 0.03, f'Oak UV texture appears flat (std={oak_rgb.std().item():.4f})'

    # Smooth normals on curved ceramic mug: adjacent interior pixels vary smoothly (not zero diff)
    mug_nrm = nrm[0][seg[0] == 502]
    assert float(mug_nrm.std(dim=0).mean().item()) > 0.15

    # Instanced meshes cast real ray-traced shadows onto the floor (shadows=True vs False)
    cam_noshad = GpuPbrCamera(
        PbrCameraCfg(width=128, height=96, fov_y_deg=46.0, shadows=False, fog_density=0.0),
        mesh_visuals=mesh_specs, texture_atlas=atlas, hdri=hdri, world=_flat_world(), batch=1, device='cuda',
    )
    r_ns = cam_noshad.render(body_x[:1], cam_pose[:1], obj_x=obj_x[:1])
    floor_mask = seg[0] == 0
    shadow_dark = (r_ns.rgb[0][floor_mask].mean(dim=-1) - rgb[0][floor_mask].mean(dim=-1))
    n_shad_px = int((shadow_dark > 0.08).sum().item())
    assert n_shad_px > 80, f'Instanced meshes should cast floor shadows, got only {n_shad_px} shadowed px'
    print(f'[Instanced Mesh BVH] 4 textured meshes hit, graph_diff=0.0, zero-sync OK, shadow_px={n_shad_px}')


# ---------------------------------------------------------------------------
# 3. Panoramic HDRI IBL Reflections & 2-Bounce Indirect Diffuse GI
# ---------------------------------------------------------------------------
def test_3_hdri_ibl_reflections_and_two_bounce_gi_color_bleeding():
    # A. HDRI IBL Reflections (zero direct sun/fill -> ALL light comes from HDRI sky dome!)
    h_studio = make_studio_softbox_hdri(width=128, height=64, intensity=1.4)
    h_day = make_outdoor_daylight_hdri(width=128, height=64, intensity=1.2)
    vis_mirror = [LinkVisualSpec.sphere(0, (0.0, 0.0, 0.5), 0.30, PbrMaterial((0.95, 0.95, 0.96), 1.0, 0.05))]
    vis_matte = [LinkVisualSpec.sphere(0, (0.0, 0.0, 0.5), 0.30, PbrMaterial((0.95, 0.95, 0.96), 1.0, 0.80))]

    cfg_ibl = PbrCameraCfg(
        width=96, height=96, fov_y_deg=45.0, shadows=False,
        sun_intensity=0.0, fill_intensity=0.0, ambient_scale=1.0, fog_density=0.0,
    )
    bx = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]], device='cuda', dtype=torch.float32)
    cp = look_at_pose((1.1, 0.0, 0.5), (0.0, 0.0, 0.5), device='cuda')

    c_sm = GpuPbrCamera(cfg_ibl, vis_mirror, hdri=h_studio, batch=1, device='cuda')
    c_dm = GpuPbrCamera(cfg_ibl, vis_mirror, hdri=h_day, batch=1, device='cuda')
    c_sr = GpuPbrCamera(cfg_ibl, vis_matte, hdri=h_studio, batch=1, device='cuda')
    r_sm = c_sm.render(bx, cp)
    r_dm = c_dm.render(bx, cp)
    r_sr = c_sr.render(bx, cp)

    mask = r_sm.seg_id[0] == 1
    assert int(mask.sum().item()) > 1000
    # Studio vs daylight HDRI produce markedly different reflections on mirror chrome sphere
    ibl_diff = float((r_sm.rgb[0][mask] - r_dm.rgb[0][mask]).abs().mean().item())
    assert ibl_diff > 0.08, f'Expected distinct HDRI reflections (studio vs daylight), diff={ibl_diff:.4f}'
    # Mirror sphere exhibits sharper softbox reflection edges (98th-percentile edge gradient) & clear roughness difference
    facing = (
        (r_sm.seg_id[0, 1:-1, 1:-1] == 1)
        & (r_sm.seg_id[0, 1:-1, 2:] == 1)
        & (r_sm.seg_id[0, 2:, 1:-1] == 1)
        & (r_sm.normals[0, 1:-1, 1:-1, 0] > 0.45)
    )
    gx_m = (r_sm.rgb[0, 1:-1, 2:] - r_sm.rgb[0, 1:-1, 1:-1]).abs().mean(dim=-1)[facing]
    gy_m = (r_sm.rgb[0, 2:, 1:-1] - r_sm.rgb[0, 1:-1, 1:-1]).abs().mean(dim=-1)[facing]
    gx_r = (r_sr.rgb[0, 1:-1, 2:] - r_sr.rgb[0, 1:-1, 1:-1]).abs().mean(dim=-1)[facing]
    gy_r = (r_sr.rgb[0, 2:, 1:-1] - r_sr.rgb[0, 1:-1, 1:-1]).abs().mean(dim=-1)[facing]
    grad_mirror = float((gx_m + gy_m).quantile(0.98).item())
    grad_matte = float((gx_r + gy_r).quantile(0.98).item())
    rough_diff = float((r_sm.rgb[0][mask] - r_sr.rgb[0][mask]).abs().mean().item())
    assert rough_diff > 0.06 and grad_mirror > 1.8 * grad_matte, (
        f'Expected sharper mirror HDRI reflections: p98_grad {grad_mirror:.4f} vs {grad_matte:.4f}, diff={rough_diff:.4f}'
    )

    # B. 2-Bounce Indirect Diffuse GI Color Bleeding (sunlit vivid red wall bleeding onto shadowed white sphere!)
    white_mat = PbrMaterial((0.92, 0.92, 0.92), 0.0, 0.90)
    red_mat = PbrMaterial((0.96, 0.03, 0.03), 0.0, 0.85)
    gi_vis = [
        LinkVisualSpec.sphere(0, (0.0, 0.0, 0.45), 0.28, white_mat, seg_id=11),
        # Large sunlit vivid red bounce wall immediately adjacent at y = -0.36
        LinkVisualSpec.box(0, (0.0, -0.44, 0.55), (0.65, 0.04, 0.55), red_mat, seg_id=12),
    ]
    # Sun shines directly onto the red wall (+Y face) from (az=75 deg, el=35 deg)
    base_kw = dict(
        width=96, height=96, fov_y_deg=45.0, shadows=True, shadow_samples=1,
        sun_azimuth_deg=80.0, sun_elevation_deg=32.0, sun_intensity=5.5,
        fill_intensity=0.0, ambient_scale=0.18, fog_density=0.0,
    )
    cam_no_gi = GpuPbrCamera(PbrCameraCfg(**base_kw, indirect_bounces=0), gi_vis, world=_flat_world(), batch=1, device='cuda')
    cam_gi = GpuPbrCamera(
        PbrCameraCfg(**base_kw, indirect_bounces=1, gi_samples=12, gi_intensity=1.0),
        gi_vis, world=_flat_world(), batch=1, device='cuda',
    )
    cp_gi = look_at_pose((1.05, -0.18, 0.42), (0.0, -0.06, 0.42), device='cuda')
    r0 = cam_no_gi.render(bx, cp_gi)
    r1 = cam_gi.render(bx, cp_gi)

    # Examine pixels on the white sphere facing the red wall (normal.y < -0.35)
    sph_red_side = (r0.seg_id[0] == 11) & (r0.normals[0, :, :, 1] < -0.35)
    assert int(sph_red_side.sum().item()) > 100
    rb_diff_0 = float((r0.rgb[0][sph_red_side, 0] - r0.rgb[0][sph_red_side, 2]).mean().item())
    rb_diff_1 = float((r1.rgb[0][sph_red_side, 0] - r1.rgb[0][sph_red_side, 2]).mean().item())
    red_bleed_gain = rb_diff_1 - rb_diff_0
    assert red_bleed_gain > 0.035, (
        f'Expected strong 2-bounce red GI color bleeding onto white sphere: '
        f'R-B went {rb_diff_0:.4f} -> {rb_diff_1:.4f} (gain={red_bleed_gain:.4f})'
    )
    print(
        f'[HDRI IBL + 2-Bounce GI] studio-vs-daylight diff={ibl_diff:.3f}, '
        f'mirror/matte edge-grad={grad_mirror:.4f}/{grad_matte:.4f}, GI red bleed gain=+{red_bleed_gain:.4f}'
    )


# ---------------------------------------------------------------------------
# 4. RealSense D435i Quadratic Depth Noise, Grazing Dropout & Per-Env DR
# ---------------------------------------------------------------------------
def test_4_realsense_d435i_sensor_noise_grazing_dropout_and_dr():
    # Two vertical planes at near (z_cam=0.7m) and far (z_cam=2.2m) + curved sphere for grazing edges
    vis = [
        LinkVisualSpec.box(0, (0.70, -0.25, 0.50), (0.02, 0.22, 0.40), PBR_PALETTE['white_shell'], seg_id=21),
        LinkVisualSpec.box(0, (2.20, +0.45, 0.50), (0.02, 0.55, 0.80), PBR_PALETTE['white_shell'], seg_id=22),
        LinkVisualSpec.sphere(0, (1.10, 0.05, 0.50), 0.22, PBR_PALETTE['teal'], seg_id=23),
    ]
    obj_vis = [ObjectVisualSpec.box(0, (0.08, 0.08, 0.08), PBR_PALETTE['white_shell'], seg_id=31)]
    B = 4
    bx = torch.zeros((B, 1, 7), device='cuda', dtype=torch.float32)
    bx[:, 0, 6] = 1.0
    ox = torch.zeros((B, 1, 7), device='cuda', dtype=torch.float32)
    ox[:, 0, :3] = torch.tensor([0.95, 0.0, 0.25], device='cuda')
    ox[:, 0, 6] = 1.0
    cp = look_at_pose((0.0, 0.0, 0.50), (1.0, 0.0, 0.50), device='cuda').expand(B, 7).contiguous()

    ncfg = CameraSensorNoiseCfg(
        enabled=True,
        depth_noise_base_m=0.001,
        depth_noise_quad=0.006,
        grazing_dropout_cos=0.38,
        grazing_dropout_prob=0.85,
        random_dropout_prob=0.0,
        dropout_value=0.0,
        rgb_shot_noise=0.020,
        rgb_read_noise=0.010,
    )
    cam_clean = GpuPbrCamera(PbrCameraCfg(width=128, height=128, fov_y_deg=55.0), vis, object_visuals=obj_vis, batch=B)
    cam_noisy = GpuPbrCamera(
        PbrCameraCfg(width=128, height=128, fov_y_deg=55.0, noise_cfg=ncfg), vis, object_visuals=obj_vis, batch=B
    )
    seed_t = torch.tensor([100], device='cuda', dtype=torch.int32)
    lg = torch.tensor([
        [1.0, 1.0, 1.0, 1.0],
        [1.5, 1.5, 1.5, 1.3],
        [0.5, 0.5, 0.5, 0.7],
        [1.2, 0.8, 0.8, 1.0],
    ], device='cuda', dtype=torch.float32)
    oa = torch.tensor([
        [[0.9, 0.05, 0.05]],
        [[0.05, 0.9, 0.05]],
        [[0.05, 0.05, 0.9]],
        [[0.9, 0.9, 0.05]],
    ], device='cuda', dtype=torch.float32)

    rc = cam_clean.render(bx, cp, obj_x=ox)
    rn1 = cam_noisy.render(bx, cp, obj_x=ox, noise_seed=seed_t, lighting_gain=lg, obj_albedo=oa)
    d1 = rn1.depth.clone()
    rgb1 = rn1.rgb.clone()

    # Check quadratic depth noise scaling: far plane (2.2m) std >> near plane (0.7m) std
    m_near = (rc.seg_id[0] == 21) & (d1[0] > 0.0)
    m_far = (rc.seg_id[0] == 22) & (d1[0] > 0.0)
    std_near = float((d1[0][m_near] - rc.depth[0][m_near]).std().item())
    std_far = float((d1[0][m_far] - rc.depth[0][m_far]).std().item())
    assert std_near > 0.0015 and std_far > 3.5 * std_near, (
        f'Expected quadratic depth noise scaling: near_std={std_near:.5f}m, far_std={std_far:.5f}m'
    )

    # Check grazing-edge dropout on sphere rim vs center
    sph = rc.seg_id[0] == 23
    # Camera looks along +X -> view direction ~ (-1, 0, 0), so |dot(n, view)| ~ |n.x|
    rim = sph & (rc.normals[0, :, :, 0].abs() < 0.32)
    center = sph & (rc.normals[0, :, :, 0].abs() > 0.75)
    rim_drop_rate = float((d1[0][rim] == 0.0).float().mean().item())
    ctr_drop_rate = float((d1[0][center] == 0.0).float().mean().item())
    assert rim_drop_rate > 0.20 and ctr_drop_rate == 0.0, (
        f'Expected grazing dropout on rim ({rim_drop_rate:.2f}) and 0 on center ({ctr_drop_rate:.2f})'
    )

    # Advancing device noise_seed produces a new realization with zero host sync
    seed_t.add_(1)
    rn2 = cam_noisy.render(bx, cp, obj_x=ox, noise_seed=seed_t, lighting_gain=lg, obj_albedo=oa)
    assert float((rn2.depth[0][m_far] - d1[0][m_far]).abs().mean().item()) > 0.005

    # Per-env lighting_gain DR: env 1 (bright) > env 2 (dark)
    assert float(rgb1[1][m_near].mean().item()) > float(rgb1[2][m_near].mean().item()) + 0.12
    # Per-env obj_albedo DR: env 0 red > blue, env 2 blue > red
    obj_m = rc.seg_id[0] == 31
    assert float(rgb1[0][obj_m, 0].mean().item()) > float(rgb1[0][obj_m, 2].mean().item()) + 0.25
    assert float(rgb1[2][obj_m, 2].mean().item()) > float(rgb1[2][obj_m, 0].mean().item()) + 0.25
    print(
        f'[RealSense D435i Noise & DR] near_std={std_near*1000:.2f}mm far_std={std_far*1000:.2f}mm '
        f'(ratio={std_far/std_near:.1f}x), rim_drop={rim_drop_rate*100:.1f}%, ctr_drop={ctr_drop_rate*100:.1f}%'
    )


# ---------------------------------------------------------------------------
# 5. End-to-End GPU 64x64 RGB-D Pixel-Input Vision RL + Blind-Image Ablation
# ---------------------------------------------------------------------------
def test_5_franka_rgbd_pixel_rl_policy_eval_and_blind_ablation():
    from train_franka_vision_rl import (
        DEFAULT_VISION_CKPT_PATH,
        FrankaVisionReachEnv,
        VisualActorCritic,
        evaluate_vision_policy,
        train_franka_vision_rl,
    )

    ckpt_path = ROOT / DEFAULT_VISION_CKPT_PATH
    if not ckpt_path.is_file():
        train_franka_vision_rl(num_envs=128, updates=100, horizon=24, ckpt_path=ckpt_path, verbose=True)
    assert ckpt_path.is_file()

    ckpt = torch.load(ckpt_path, map_location='cuda', weights_only=False)
    env = FrankaVisionReachEnv(
        num_envs=64,
        img_size=int(ckpt.get('img_size', 64)),
        randomize_visuals=True,
        sensor_noise=True,
        device='cuda',
        seed=123,
    )
    # Confirm observations stay strictly on GPU and actor proprio has ZERO cube coords (29D)
    rgbd, proprio, _ = env.reset(randomize=False)
    assert rgbd.is_cuda and rgbd.shape == (64, 4, 64, 64) and torch.isfinite(rgbd).all()
    assert proprio.is_cuda and proprio.shape == (64, 29)

    policy = VisualActorCritic(
        proprio_dim=int(ckpt['proprio_dim']),
        critic_obs_dim=int(ckpt['critic_obs_dim']),
        action_dim=int(ckpt['action_dim']),
        img_channels=int(ckpt['img_channels']),
        img_size=int(ckpt['img_size']),
    ).to('cuda')
    policy.load_state_dict(ckpt['model_state_dict'])
    policy.eval()

    vis_res = evaluate_vision_policy(env, policy, num_steps=80, blind_pixels=False, success_thresh_m=0.040)
    blind_res = evaluate_vision_policy(env, policy, num_steps=80, blind_pixels=True, success_thresh_m=0.040)
    print(
        f'[Franka RGB-D Vision RL Eval] '
        f'RGB-D: best_succ={vis_res["best_success_rate"]*100:.1f}% final_succ={vis_res["success_rate"]*100:.1f}% '
        f'mean_err={vis_res["mean_final_err_cm"]:.2f}cm median={vis_res["median_final_err_cm"]:.2f}cm | '
        f'Blind: best_succ={blind_res["best_success_rate"]*100:.1f}% final_succ={blind_res["success_rate"]*100:.1f}% '
        f'mean_err={blind_res["mean_final_err_cm"]:.2f}cm'
    )
    assert vis_res['best_success_rate'] >= 0.88, f'Vision RL peak reach success too low: {vis_res}'
    assert vis_res['success_rate'] >= 0.70, f'Vision RL settled success too low: {vis_res}'
    assert vis_res['mean_final_err_cm'] < 3.5, f'Vision RL mean reach error too high: {vis_res}'
    assert vis_res['median_final_err_cm'] < 2.2, f'Vision RL median reach error too high: {vis_res}'
    # Blind-image ablation must collapse sharply, proving pixels genuinely drive closed-loop control
    assert (vis_res['best_success_rate'] - blind_res['best_success_rate']) >= 0.70, (
        f'Blind ablation gap too small: vision={vis_res}, blind={blind_res}'
    )
    assert blind_res['mean_final_err_cm'] > 4.0 * vis_res['mean_final_err_cm'], (
        f'Blind error should exceed 4x vision error: vision={vis_res}, blind={blind_res}'
    )


# ---------------------------------------------------------------------------
# 6. Render Photoreal 4-Panel Native FlexGraph PBR Showcase
# ---------------------------------------------------------------------------
def render_phase7_photoreal_showcase(out_path: Path = SHOWCASE_PATH) -> dict[str, float]:
    """Render museum-grade 4-panel native FlexGraph photoreal showcase (meshes, UV textures, HDRI, 2-bounce GI, RGB-D)."""
    dev = torch.device('cuda')
    atlas = build_default_texture_atlas(size=256)
    h_studio = make_studio_softbox_hdri(width=256, height=128, intensity=1.22)
    h_day = make_outdoor_daylight_hdri(width=256, height=128, sun_azimuth_deg=38.0, sun_elevation_deg=44.0, intensity=1.12)

    alu_tid = atlas.texture_id('brushed_aluminum')
    oak_tid = atlas.texture_id('oak_wood')
    cf_tid = atlas.texture_id('carbon_fiber')
    conc_tid = atlas.texture_id('architectural_concrete')
    glaze_tid = atlas.texture_id('glazed_ceramic')
    rub_tid = atlas.texture_id('matte_rubber')

    PW, PH = 640, 380

    # --- Panel A: Franka Panda Tabletop (Brushed Aluminum Arm + Beveled Oak Wood Table + Hollow Glazed Mug + Cube) ---
    franka_bundle = load_zoo_robot('franka_panda')
    franka_solver = FeatherstoneGpuSolver(franka_bundle.graph, _flat_world(0), batch=1, dt=0.002, device=dev, dtype=torch.float32)
    franka_tree = franka_solver.tree
    q_franka = torch.tensor(
        [[0.12, -0.58, -0.06, -2.02, 0.05, 1.48, 0.85, 0.030, 0.030]], device=dev, dtype=torch.float32
    )
    franka_solver.q.copy_(q_franka)
    franka_solver.qd.zero_()
    franka_solver.sync_fk()

    f_vis = build_robot_visuals_from_graph(franka_bundle.graph, tree=franka_tree)
    for v in f_vis:
        if v.material == PBR_PALETTE['white_shell']:
            v.material = v.material.with_texture(alu_tid, uv_scale=(2.2, 2.2), normal_strength=0.65)
        elif v.material == PBR_PALETTE['rubber']:
            v.material = v.material.with_texture(rub_tid, uv_scale=(4.0, 4.0), normal_strength=0.9)

    table_mesh = make_beveled_box_mesh((0.36, 0.34, 0.022), bevel=0.007, segments=3, uv_scale=1.6, name='oak_tabletop')
    table_leg_mesh = make_beveled_box_mesh((0.025, 0.025, 0.215), bevel=0.004, segments=2, uv_scale=2.0, name='table_leg')
    cube_mesh = make_beveled_box_mesh((0.026, 0.026, 0.026), bevel=0.0045, segments=3, uv_scale=2.0, name='red_cube')
    mug_mesh = make_ceramic_mug_mesh(radius=0.044, height=0.098, wall=0.0055, radial_segs=48, handle_segs=24)
    block_mesh = make_beveled_box_mesh((0.042, 0.028, 0.022), bevel=0.004, segments=3, uv_scale=4.0, name='alu_block')

    m_oak = PbrMaterial((1.0, 1.0, 1.0)).with_texture(oak_tid, uv_scale=(1.35, 1.35), normal_strength=1.05)
    m_leg = PbrMaterial((0.28, 0.29, 0.32)).with_texture(alu_tid, uv_scale=(2.0, 2.0), normal_strength=0.5)
    m_glaze = PbrMaterial((1.0, 1.0, 1.0)).with_texture(glaze_tid, uv_scale=(1.4, 1.4), normal_strength=0.6)
    m_red = PbrMaterial((0.86, 0.07, 0.06), 0.06, 0.24)
    m_alu = PbrMaterial((1.0, 1.0, 1.0)).with_texture(alu_tid, uv_scale=(2.5, 2.5), normal_strength=0.7)

    # Table top at z = 0.452 (center 0.430 + 0.022), legs span z in [0, 0.430]
    tz_top = 0.452
    q_mug = (0.0, 0.0, math.sin(-0.35), math.cos(-0.35))
    q_blk = (0.0, 0.0, math.sin(0.28), math.cos(0.28))
    franka_meshes = [
        MeshVisualSpec.static(table_mesh, m_oak, world_pos=(0.40, 0.0, 0.430), seg_id=101),
        MeshVisualSpec.static(table_leg_mesh, m_leg, world_pos=(0.10, -0.28, 0.215), seg_id=102),
        MeshVisualSpec.static(table_leg_mesh, m_leg, world_pos=(0.10, +0.28, 0.215), seg_id=102),
        MeshVisualSpec.static(table_leg_mesh, m_leg, world_pos=(0.70, -0.28, 0.215), seg_id=102),
        MeshVisualSpec.static(table_leg_mesh, m_leg, world_pos=(0.70, +0.28, 0.215), seg_id=102),
        MeshVisualSpec.static(cube_mesh, m_red, world_pos=(0.38, -0.02, tz_top + 0.026), seg_id=103),
        MeshVisualSpec.static(mug_mesh, m_glaze, world_pos=(0.48, +0.165, tz_top), world_quat=q_mug, seg_id=104),
        MeshVisualSpec.static(block_mesh, m_alu, world_pos=(0.27, +0.175, tz_top + 0.022), world_quat=q_blk, seg_id=105),
    ]
    cfg_a = PbrCameraCfg.photoreal(
        PW, PH, fov_y_deg=40.0, sun_azimuth_deg=42.0, sun_elevation_deg=50.0,
        sun_intensity=2.9, fill_intensity=0.18, ambient_scale=0.60, exposure=0.95,
        fog_density=0.0, indirect_bounces=1, gi_samples=6, gi_intensity=0.90,
    )
    cam_a = GpuPbrCamera(
        cfg_a, f_vis, mesh_visuals=franka_meshes, texture_atlas=atlas, hdri=h_studio,
        world=_flat_world(0), batch=1, device=dev,
    )
    cp_a = look_at_pose((1.05, -0.52, 0.85), (0.37, 0.03, 0.54), device=dev)
    res_a = cam_a.render(franka_solver.x, cp_a)
    img_a = _draw_caption(_to_pil(res_a.rgb[0]), 'Franka · Brushed Aluminum, Oak & Ceramic Mug')

    # --- Panel B: Unitree Go2 Sculpted Carbon-Fiber Shell on Concrete Stairs (Outdoor Daylight HDRI) ---
    go2_bundle = load_zoo_robot('unitree_go2')
    go2_solver = FeatherstoneGpuSolver(go2_bundle.graph, _flat_world(0), batch=1, dt=0.002, device=dev, dtype=torch.float32)
    go2_tree = go2_solver.tree
    stairs_v, stairs_f = make_stairs_mesh(
        num_steps=8, step_run=0.34, step_rise=0.095, width=2.0, start_x=0.45,
    )
    stairs_bvh = GpuTriangleBVH(stairs_v, stairs_f, mat_ids=0, device=dev)

    # Plant Go2 cleanly ascending stairs (front feet on step 3, rear feet on step 2 — ZERO riser clipping!)
    slope = math.atan2(0.095, 0.34)
    q_go2 = go2_solver.q.clone()
    q_go2.zero_()
    q_go2[0, 0] = 1.13   # x centered so front feet ~1.30 (step 3) and rear feet ~0.95 (step 2)
    q_go2[0, 1] = 0.0
    q_go2[0, 2] = 0.56
    # Pitch nose UP by stair slope (-Y rotation)
    q_go2[0, 3] = 0.0
    q_go2[0, 4] = math.sin(-0.5 * slope)
    q_go2[0, 5] = 0.0
    q_go2[0, 6] = math.cos(-0.5 * slope)
    # Balanced symmetric climbing stance matching stair rise cleanly across all 4 feet
    leg_q = [
        0.04, 0.78, -1.56,   # FL
        -0.04, 0.78, -1.56,  # FR
        0.04, 0.72, -1.46,   # RL
        -0.04, 0.72, -1.46,  # RR
    ]
    q_go2[0, 7:19] = torch.tensor(leg_q, device=dev, dtype=torch.float32)
    go2_solver.q.copy_(q_go2)
    go2_solver.qd.zero_()
    go2_solver.sync_fk()
    calf_bids = [i for i, b in enumerate(go2_bundle.graph.bodies) if b.name.endswith('_calf')]
    foot_pts = []
    for cb in calf_bids:
        bp = go2_solver.x[0, cb, :3].cpu().numpy()
        bq = go2_solver.x[0, cb, 3:7].cpu().numpy()
        u = bq[:3]
        lv = np.array([0.0, 0.0, -0.213], dtype=np.float64)
        t_v = 2.0 * np.cross(u, lv)
        fp = bp + lv + bq[3] * t_v + np.cross(u, t_v)
        step_idx = max(0, min(7, int(math.floor((fp[0] - 0.45) / 0.34))))
        step_z = (step_idx + 1) * 0.095 if fp[0] >= 0.45 else 0.0
        foot_pts.append(fp[2] - 0.022 - step_z)
    q_go2[0, 2] -= float(min(foot_pts))
    go2_solver.q.copy_(q_go2)
    go2_solver.sync_fk()

    g_vis_raw = build_robot_visuals_from_graph(go2_bundle.graph, tree=go2_tree)
    torso_bid = next(i for i, b in enumerate(go2_bundle.graph.bodies) if b.name == 'torso')
    g_vis: list[LinkVisualSpec] = []
    for v in g_vis_raw:
        if v.body_id == torso_bid and v.shape == 'box' and v.material == PBR_PALETTE['white_shell']:
            continue
        if v.material == PBR_PALETTE['white_shell']:
            v.material = v.material.with_texture(alu_tid, uv_scale=(2.0, 2.0), normal_strength=0.6)
        elif v.material == PBR_PALETTE['rubber']:
            v.material = v.material.with_texture(rub_tid, uv_scale=(3.0, 3.0), normal_strength=0.9)
        g_vis.append(v)

    go2_shell_mesh = make_sculpted_go2_shell_mesh(length=0.40, width=0.118, height=0.096)
    m_cf = PbrMaterial((1.0, 1.0, 1.0)).with_texture(cf_tid, uv_scale=(1.8, 1.8), normal_strength=1.25)
    go2_meshes = [
        MeshVisualSpec.for_body(torso_bid, go2_shell_mesh, m_cf, local_pos=(0.0, 0.0, 0.015), seg_id=torso_bid + 1),
    ]
    cfg_b = PbrCameraCfg.photoreal(
        PW, PH, fov_y_deg=42.0, sun_azimuth_deg=35.0, sun_elevation_deg=38.0,
        sun_intensity=3.0, fill_intensity=0.20, ambient_scale=0.62, exposure=0.95,
        fog_density=0.005, indirect_bounces=1, gi_samples=6, gi_intensity=0.80,
    )
    cam_b = GpuPbrCamera(
        cfg_b, g_vis, mesh_visuals=go2_meshes, texture_atlas=atlas, hdri=h_day,
        world=_flat_world(0), mesh=stairs_bvh, batch=1, device=dev,
    )
    torso_p = go2_solver.x[0, torso_bid, :3].cpu().numpy()
    # Low heroic 3/4 side-front angle showing stair risers, outdoor daylight HDRI sky, and carbon canopy
    cp_b = look_at_pose(
        (float(torso_p[0]) + 0.72, -0.88, float(torso_p[2]) + 0.16),
        (float(torso_p[0]) + 0.04, 0.0, float(torso_p[2]) - 0.02),
        device=dev,
    )
    res_b = cam_b.render(go2_solver.x, cp_b)
    img_b = _draw_caption(_to_pil(res_b.rgb[0]), 'Go2 · Woven Carbon-Fiber Canopy & Concrete Stairs')

    # --- Panel C: Macro Material & Geometry Turntable (Zero Overlap, HDRI Mirror & Visible 2-Bounce Red GI) ---
    plinth_m = make_beveled_box_mesh((0.36, 0.25, 0.022), bevel=0.007, segments=3, uv_scale=1.8, name='plinth')
    link_m = make_sculpted_link_mesh(radius_a=0.033, radius_b=0.024, length=0.145, radial_segs=36)
    red_wall_m = make_beveled_box_mesh((0.048, 0.048, 0.048), bevel=0.006, segments=3, uv_scale=1.0, name='red_gi_block')
    cf_mini_m = make_sculpted_go2_shell_mesh(length=0.19, width=0.086, height=0.066)

    m_red_gi = PbrMaterial((0.96, 0.03, 0.02), 0.02, 0.65)
    z0 = 0.044  # plinth top
    q_link_flat = (0.0, math.sin(0.5 * 1.5708), 0.0, math.cos(0.5 * 1.5708))
    q_cf_yaw = (0.0, 0.0, math.sin(0.5 * 0.45), math.cos(0.5 * 0.45))
    q_mug_c = (0.0, 0.0, math.sin(0.5 * -0.60), math.cos(0.5 * -0.60))

    # Clean non-overlapping gallery semicircle so EVERY mesh & 2-bounce red GI bleed is unobstructed!
    turntable_meshes = [
        MeshVisualSpec.static(plinth_m, m_oak, world_pos=(0.0, 0.0, 0.022), seg_id=201),
        MeshVisualSpec.static(mug_mesh, m_glaze, world_pos=(-0.20, -0.055, z0), world_quat=q_mug_c, seg_id=202),
        MeshVisualSpec.static(link_m, m_alu, world_pos=(-0.22, +0.115, z0 + 0.034), world_quat=q_link_flat, seg_id=204),
        MeshVisualSpec.static(cf_mini_m, m_cf, world_pos=(+0.05, +0.125, z0 + 0.033), world_quat=q_cf_yaw, seg_id=203),
        MeshVisualSpec.static(red_wall_m, m_red_gi, world_pos=(+0.21, -0.035, z0 + 0.048), seg_id=205),
    ]
    chrome_mat = PbrMaterial((0.96, 0.97, 0.99), 1.0, 0.04)
    matte_white = PbrMaterial((0.93, 0.93, 0.93), 0.0, 0.90)
    turn_vis = [
        LinkVisualSpec.sphere(0, (-0.055, -0.065, z0 + 0.046), 0.046, chrome_mat, seg_id=206),
        LinkVisualSpec.sphere(0, (+0.088, -0.045, z0 + 0.048), 0.048, matte_white, seg_id=207),
    ]
    bx_id = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]], device=dev, dtype=torch.float32)
    cfg_c = PbrCameraCfg.photoreal(
        PW, PH, fov_y_deg=36.0, sun_azimuth_deg=-155.0, sun_elevation_deg=38.0,
        sun_intensity=4.2, fill_intensity=0.14, ambient_scale=0.52, exposure=0.95,
        fog_density=0.0, indirect_bounces=1, gi_samples=8, gi_intensity=1.25,
    )
    cam_c = GpuPbrCamera(
        cfg_c, turn_vis, mesh_visuals=turntable_meshes, texture_atlas=atlas, hdri=h_studio,
        world=_flat_world(0), batch=1, device=dev,
    )
    cp_c = look_at_pose((0.02, -0.58, 0.34), (0.0, 0.01, 0.095), device=dev)
    res_c = cam_c.render(bx_id, cp_c)
    img_c = _draw_caption(_to_pil(res_c.rgb[0]), 'Studio Materials · HDRI Mirror & 2-Bounce GI')

    # --- Panel D: Live Trained Vision-RL Policy Feed (RGB + Realistic RealSense D435i Noisy Depth) ---
    from train_franka_vision_rl import DEFAULT_VISION_CKPT_PATH, FrankaVisionReachEnv, VisualActorCritic

    v_env = FrankaVisionReachEnv(
        num_envs=1, img_size=64, randomize_visuals=False, sensor_noise=True, device=dev, seed=77,
    )
    ckpt_p = ROOT / DEFAULT_VISION_CKPT_PATH
    if ckpt_p.is_file():
        ck = torch.load(ckpt_p, map_location=dev, weights_only=False)
        pol = VisualActorCritic(
            proprio_dim=int(ck['proprio_dim']), critic_obs_dim=int(ck['critic_obs_dim']),
            action_dim=int(ck['action_dim']), img_channels=int(ck['img_channels']), img_size=int(ck['img_size']),
        ).to(dev)
        pol.load_state_dict(ck['model_state_dict'])
        pol.eval()
        rgbd_v, prop_v, _ = v_env.reset(randomize=False)
        with torch.no_grad():
            for _ in range(28):
                a_v = pol.act_inference(rgbd_v, prop_v)
                v_env.step_inplace(a_v, auto_reset=False)
                rgbd_v, prop_v = v_env.rgbd_buf, v_env.proprio_buf

    nc_d = CameraSensorNoiseCfg(
        enabled=True, depth_noise_base_m=0.0020, depth_noise_quad=0.0085,
        grazing_dropout_cos=0.24, grazing_dropout_prob=0.72, random_dropout_prob=0.008,
        dropout_value=0.0, rgb_shot_noise=0.016, rgb_read_noise=0.008,
    )
    cam_d = GpuPbrCamera(
        PbrCameraCfg(width=PW // 2, height=PH, fov_y_deg=50.0, min_depth=0.05, max_depth=3.0, shadows=True, fog_density=0.0, noise_cfg=nc_d),
        v_env.camera.visuals,
        object_visuals=v_env.camera.object_visuals,
        texture_atlas=v_env.atlas,
        hdri=v_env.hdri,
        batch=1,
        device=dev,
    )
    seed_d = torch.tensor([42], device=dev, dtype=torch.int32)
    res_d = cam_d.render(v_env.world.x, v_env.cam_pose, obj_x=v_env.world.obj_x, noise_seed=seed_d)
    d_rgb_pil = _to_pil(res_d.rgb[0])
    d_raw = res_d.depth[0]
    d_cmap = depth_to_colormap(d_raw, d_min=0.45, d_max=1.25)
    invalid = (d_raw <= 0.01) | (d_raw >= 2.95)
    d_cmap = torch.where(invalid[..., None], torch.zeros_like(d_cmap), d_cmap)
    d_dep_pil = _to_pil(d_cmap)
    panel_d = Image.new('RGB', (PW, PH), (18, 20, 24))
    panel_d.paste(d_rgb_pil, (0, 0))
    panel_d.paste(d_dep_pil, (PW // 2, 0))
    ImageDraw.Draw(panel_d).rectangle((PW // 2 - 1, 0, PW // 2 + 1, PH), fill=(26, 30, 38))
    img_d = _draw_caption(panel_d, 'Vision-RL RGB-D · RealSense Depth & Edge Dropout')

    # Compose crisp 2x2 gallery canvas with clean thin separators
    gap = 8
    canvas = Image.new('RGB', (PW * 2 + gap * 3, PH * 2 + gap * 3), (18, 20, 26))
    canvas.paste(img_a, (gap, gap))
    canvas.paste(img_b, (PW + 2 * gap, gap))
    canvas.paste(img_c, (gap, PH + 2 * gap))
    canvas.paste(img_d, (PW + 2 * gap, PH + 2 * gap))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format='PNG', optimize=True)

    stats = {
        'panel_a_luma': float(res_a.rgb[0].mean().item()),
        'panel_b_luma': float(res_b.rgb[0].mean().item()),
        'panel_c_luma': float(res_c.rgb[0].mean().item()),
        'panel_d_luma': float(res_d.rgb[0].mean().item()),
        'panel_d_dropout_frac': float((d_raw <= 0.01).float().mean().item()),
        'bytes': int(out_path.stat().st_size),
    }
    return stats


def test_6_render_phase7_photoreal_mesh_pbr_showcase():
    stats = render_phase7_photoreal_showcase(SHOWCASE_PATH)
    print(f'[Phase-7 Photoreal PBR Showcase] {SHOWCASE_PATH} -> {stats}')
    assert SHOWCASE_PATH.is_file() and stats['bytes'] > 100_000
    for k in ('panel_a_luma', 'panel_b_luma', 'panel_c_luma', 'panel_d_luma'):
        assert 0.15 < stats[k] < 0.90, f'Unexpected exposure for {k}: {stats[k]}'
    assert stats['panel_d_dropout_frac'] > 0.005
