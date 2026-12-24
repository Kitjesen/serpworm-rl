"""Phase-8 Track 2 Tests: Native GPU 3DGS, Optical Visuo-Tactile GelSight, glTF 2.0 (.glb),
Deformable/Particle PBR Rendering, and 4-Panel Multi-Physics Showcase.

Verifies on RTX 5060 (``sm_120``, zero ``nvcc``):
  1. ``GpuGaussianSplatRenderer`` + ``GaussianCloud``: binary & ASCII ``.ply`` round-trip,
     standalone & integrated ``GpuPbrCamera(..., gaussian_cloud=...)`` exact z-buffer occlusion
     (foreground 3DGS occludes robot, robot occludes background 3DGS), floor contact shadow
     modulation, zero host sync, ``CUDAGraph`` bitwise ``0.0`` parity, and live batched FPS.
  2. ``GpuGelSightSensor``: zero-contact baseline, embossed M6 hex-socket bolt BVH + ridge plate
     + ``CompoundShape`` indentation relief, Gaussian elastomer smoothing, 3-LED directional
     photometric RGB contrast, Poisson lateral expansion + tangential slip 2D marker shear field,
     integrated 3D force estimate, zero host sync, ``CUDAGraph`` bitwise ``0.0`` parity, and
     multi-kHz batched FPS (``B=128, 64x64``).
  3. ``gltf_importer`` (``load_glb``, ``load_gltf``, ``export_to_glb``): zero-dependency binary
     ``.glb`` and JSON base64 ``.gltf`` round-trip with node hierarchy TRS + Y-up/Z-up transform,
     embedded PNG PBR textures -> ``PbrTextureSet`` & ``TextureAtlas``, live ``GpuPbrCamera``
     rendering via ``asset.mesh_visuals()``, and concave ``CompoundShape`` collision decomposition.
  4. ``DeformableMeshSpec`` & ``ParticleCloudVisualSpec`` in ``GpuPbrCamera``: live zero-copy
     GPU vertex streaming from ``SoftTetGpuSolver`` / ``ClothShellGpuSolver`` and live 3D DDA
     granular particle streaming from ``MlsMpmSoilGpuSolver``, visible deformation & crater
     dynamics, floor shadows, zero host sync, and ``CUDAGraph`` bitwise ``0.0`` parity.
  5. Renders the 4-panel native FlexGraph Phase-8 showcase PNG:
     ``phase8_multiphysics_3dgs_tactile_showcase.png``.
"""
from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest
import torch

from flexgraph.assets_zoo.gltf_importer import (
    GltfAsset,
    export_to_glb,
    load_glb,
    load_gltf,
)
from flexgraph.assets_zoo import load_zoo_robot
from flexgraph.collision.shapes import BoxShape, CompoundShape, SphereShape
from flexgraph.continuum.granular_gpu import MlsMpmSoilGpuSolver, make_granular_bed
from flexgraph.continuum.soft_fem_gpu import (
    ClothShellGpuSolver,
    SoftTetGpuSolver,
    make_cloth_grid,
    make_tet_box,
)
from flexgraph.featherstone.gpu_nvrtc import FeatherstoneGpuSolver
from flexgraph.render.gaussian_splat_gpu import (
    GaussianCloud,
    GaussianSplatCfg,
    GpuGaussianSplatRenderer,
    is_gaussian_splat_available,
    load_gaussian_ply,
    make_procedural_outdoor_3dgs,
    make_procedural_studio_3dgs,
    save_gaussian_ply,
)
from flexgraph.render.mesh_textures import (
    build_default_texture_atlas,
    make_beveled_box_mesh,
    make_ceramic_mug_mesh,
    make_glazed_ceramic_texture,
    make_oak_wood_texture,
    make_outdoor_daylight_hdri,
    make_sculpted_go2_shell_mesh,
    make_studio_softbox_hdri,
)
from flexgraph.render.pbr_camera_gpu import (
    PBR_PALETTE,
    DeformableMeshSpec,
    GpuPbrCamera,
    LinkVisualSpec,
    MeshVisualSpec,
    ParticleCloudVisualSpec,
    PbrCameraCfg,
    PbrMaterial,
    build_robot_visuals_from_graph,
    is_pbr_renderer_available,
    look_at_pose,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from flexgraph.sensors.visuotactile_gpu import (
    GelSightCfg,
    GpuGelSightSensor,
    TactileTargetSpec,
    is_visuotactile_available,
    make_embossed_bolt_mesh,
    make_tactile_ridge_mesh,
)

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and is_pbr_renderer_available()
        and is_gaussian_splat_available()
        and is_visuotactile_available()
    ),
    reason='CUDA GPU + NVRTC required for Phase-8 3DGS / GelSight / PBR tests',
)

SHOWCASE_PATH = Path(
    os.environ.get('SERPWORM_ARTIFACT_DIR', str(Path(__file__).resolve().parents[1] / 'runs' / 'test_artifacts'))
) / 'phase8_multiphysics_3dgs_tactile_showcase.png'


def _flat_world(material_id: int = 0, z0: float = 0.0) -> ComposableSDFWorld:
    return ComposableSDFWorld(
        primitives=[HeightFieldSDF(z_offset_m=float(z0), mat_id=int(material_id))]
    )


def _to_pil(rgb_t: torch.Tensor) -> Image.Image:
    arr = np.clip(rgb_t.detach().float().cpu().numpy(), 0.0, 1.0)
    return Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), mode='RGB')


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        'C:/Windows/Fonts/segoeui.ttf',
        'C:/Windows/Fonts/arial.ttf',
        'C:/Windows/Fonts/calibri.ttf',
    ):
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _draw_caption(img: Image.Image, text: str) -> Image.Image:
    out = img.copy().convert('RGBA')
    overlay = Image.new('RGBA', out.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_font(16)
    tb = draw.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_x, pad_y = 12, 6
    x0, y0 = 12, 12
    draw.rounded_rectangle(
        (x0, y0, x0 + tw + 2 * pad_x, y0 + th + 2 * pad_y),
        radius=7,
        fill=(14, 18, 24, 185),
        outline=(255, 255, 255, 42),
        width=1,
    )
    draw.text((x0 + pad_x, y0 + pad_y - 1), text, font=font, fill=(244, 247, 252, 255))
    return Image.alpha_composite(out, overlay).convert('RGB')


def _depth_to_inferno(depth_m: np.ndarray, vmax_m: float) -> Image.Image:
    """Clean perceptual inferno-like colormap for tactile relief visualization."""
    t = np.clip(depth_m / max(float(vmax_m), 1e-6), 0.0, 1.0)
    # Piecewise perceptual stops: midnight -> indigo -> magenta -> amber -> warm ivory
    stops = np.array([0.00, 0.22, 0.48, 0.74, 0.92, 1.00], dtype=np.float32)
    cols = np.array(
        [
            [0.03, 0.03, 0.08],
            [0.24, 0.06, 0.40],
            [0.68, 0.17, 0.42],
            [0.95, 0.48, 0.13],
            [0.99, 0.84, 0.34],
            [0.99, 0.98, 0.82],
        ],
        dtype=np.float32,
    )
    rgb = np.zeros(t.shape + (3,), dtype=np.float32)
    for c in range(3):
        rgb[..., c] = np.interp(t, stops, cols[:, c])
    return Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode='RGB')


# ---------------------------------------------------------------------------
# 1. 3D Gaussian Splatting: .ply I/O, Z-Buffer Occlusion, Shadows & CUDAGraph
# ---------------------------------------------------------------------------
def test_1_gaussian_splat_ply_roundtrip_zbuffer_occlusion_and_cudagraph(tmp_path: Path):
    dev = torch.device('cuda')

    # (a) Binary & ASCII .ply round-trip parity on procedural studio & outdoor 3DGS clouds
    studio = make_procedural_studio_3dgs(num_gaussians=6000, seed=42)
    outdoor = make_procedural_outdoor_3dgs(num_gaussians=3000, seed=7)
    assert studio.num_gaussians >= 5000 and outdoor.num_gaussians >= 2500

    bin_path = tmp_path / 'studio_bin.ply'
    asc_path = tmp_path / 'outdoor_asc.ply'
    save_gaussian_ply(studio, bin_path, binary=True)
    save_gaussian_ply(outdoor, asc_path, binary=False)
    studio_rt = load_gaussian_ply(bin_path)
    outdoor_rt = load_gaussian_ply(asc_path)

    assert studio_rt.num_gaussians == studio.num_gaussians
    assert float(np.max(np.abs(studio_rt.means - studio.means))) < 1e-5
    assert float(np.max(np.abs(studio_rt.sh0 - studio.sh0))) < 1e-5
    assert float(np.max(np.abs(studio_rt.scales - studio.scales))) < 1e-5
    assert float(np.max(np.abs(studio_rt.opacities - studio.opacities))) < 1e-4
    assert float(np.max(np.abs(studio_rt.quats - studio.quats))) < 1e-5

    assert outdoor_rt.num_gaussians == outdoor.num_gaussians
    assert float(np.max(np.abs(outdoor_rt.means - outdoor.means))) < 2e-4
    assert float(np.max(np.abs(outdoor_rt.sh0 - outdoor.sh0))) < 2e-4

    # (b) Exact z-buffer occlusion test inside GpuPbrCamera(..., gaussian_cloud=...)
    # Camera at (+1.5, 0, 0.35) looking at (0, 0, 0.35):
    # - Bright BLUE PBR robot sphere at (0.0, 0.0, 0.35), radius=0.22
    # - Foreground bright GREEN 3DGS patch at (+0.75, +0.11, 0.35) blocking left half of robot
    # - Background bright RED 3DGS wall at (-0.85, 0.0, 0.35) behind robot
    # - Neutral grey 3DGS studio floor at z=-0.01 catching the robot's downward sun shadow
    rng = np.random.default_rng(11)
    fg_n, bg_n, flr_n = 280, 900, 1200
    fg_m = np.stack([
        rng.uniform(0.72, 0.78, fg_n),
        rng.uniform(0.04, 0.28, fg_n),
        rng.uniform(0.18, 0.56, fg_n),
    ], axis=-1).astype(np.float32)
    fg_s = np.full((fg_n, 3), 0.028, dtype=np.float32)
    fg_rgb = np.tile(np.array([[0.08, 0.90, 0.14]], dtype=np.float32), (fg_n, 1))

    bg_m = np.stack([
        rng.uniform(-0.88, -0.82, bg_n),
        rng.uniform(-0.85, 0.85, bg_n),
        rng.uniform(0.05, 0.90, bg_n),
    ], axis=-1).astype(np.float32)
    bg_s = np.full((bg_n, 3), 0.055, dtype=np.float32)
    bg_rgb = np.tile(np.array([[0.90, 0.10, 0.10]], dtype=np.float32), (bg_n, 1))

    flr_m = np.stack([
        rng.uniform(-0.9, 1.0, flr_n),
        rng.uniform(-0.9, 0.9, flr_n),
        np.full(flr_n, -0.010, dtype=np.float32),
    ], axis=-1).astype(np.float32)
    flr_s = np.tile(np.array([[0.055, 0.055, 0.008]], dtype=np.float32), (flr_n, 1))
    flr_rgb = np.tile(np.array([[0.72, 0.72, 0.72]], dtype=np.float32), (flr_n, 1))

    means = np.concatenate([fg_m, bg_m, flr_m], axis=0)
    scales = np.concatenate([fg_s, bg_s, flr_s], axis=0)
    quats = np.zeros((means.shape[0], 4), dtype=np.float32)
    quats[:, 3] = 1.0
    opac = np.full((means.shape[0],), 0.96, dtype=np.float32)
    rgb = np.concatenate([fg_rgb, bg_rgb, flr_rgb], axis=0)
    occ_cloud = GaussianCloud.from_rgb(means, scales, quats, opac, rgb, name='occ_test')

    blue_mat = PbrMaterial((0.06, 0.25, 0.96), metallic=0.0, roughness=0.45)
    vis = [LinkVisualSpec.sphere(0, (0.0, 0.0, 0.0), 0.22, blue_mat, seg_id=5)]
    cfg_occ = PbrCameraCfg(
        width=96, height=96, fov_y_deg=50.0, shadow_samples=1,
        sun_azimuth_deg=0.0, sun_elevation_deg=82.0, sun_intensity=3.6, ambient_scale=0.35,
    )
    cam_occ = GpuPbrCamera(
        cfg_occ, vis, gaussian_cloud=occ_cloud, gs_exclude_floor_seg0=True,
        world=_flat_world(0), batch=1, device=dev,
    )
    bx = torch.tensor([[[0.0, 0.0, 0.35, 0.0, 0.0, 0.0, 1.0]]], device=dev, dtype=torch.float32)
    cp = look_at_pose((1.50, 0.0, 0.42), (0.0, 0.0, 0.30), device=dev).reshape(1, 7)

    res = cam_occ.render(bx, cp)
    img = res.rgb[0]
    seg = res.seg_id[0]
    assert torch.isfinite(img).all()

    # Right half of robot sphere (unoccluded by fg patch at +Y -> left of image, so right of image x > 48 is clear!)
    # Verify which image half corresponds to +Y: with camera at +X looking toward -X, +Y is to the RIGHT in robotics/image!
    # Check both halves of seg==5: one half MUST be dominated by green foreground 3DGS, the other by blue PBR robot!
    sphere_l = (seg == 5) & (torch.arange(96, device=dev)[None, :] < 44)
    sphere_r = (seg == 5) & (torch.arange(96, device=dev)[None, :] > 52)
    assert int(sphere_l.sum()) > 100 and int(sphere_r.sum()) > 100
    l_rgb = img[sphere_l].mean(dim=0)
    r_rgb = img[sphere_r].mean(dim=0)
    # Exactly one side is occluded by foreground GREEN 3DGS (G > B + 0.25) and the other shows BLUE PBR robot (B > R + 0.25, B > G + 0.15)
    green_side_ok = (float(l_rgb[1] - l_rgb[2]) > 0.25) or (float(r_rgb[1] - r_rgb[2]) > 0.25)
    blue_side_ok = (float(l_rgb[2] - l_rgb[0]) > 0.25 and float(l_rgb[2] - l_rgb[1]) > 0.15) or (
        float(r_rgb[2] - r_rgb[0]) > 0.25 and float(r_rgb[2] - r_rgb[1]) > 0.15
    )
    assert green_side_ok, f'Foreground 3DGS failed to occlude PBR sphere: L={l_rgb.tolist()} R={r_rgb.tolist()}'
    assert blue_side_ok, f'PBR sphere failed to occlude background RED 3DGS: L={l_rgb.tolist()} R={r_rgb.tolist()}'

    # Background pixels (seg == -1) should show RED 3DGS wall cleanly
    bg_mid = img[30:55, 8:20].mean(dim=(0, 1))
    assert float(bg_mid[0] - bg_mid[2]) > 0.35, f'Background RED 3DGS missing: {bg_mid.tolist()}'

    # Grounded contact shadow on floor underneath sphere vs sunlit floor off to the side
    floor_band = img[66:88, :]
    under_floor = floor_band[:, 40:56].mean(dim=-1).min()
    sunlit_floor = floor_band[:, 6:18].mean()
    assert float(sunlit_floor - under_floor) > 0.10, (
        f'Expected contact shadow on 3DGS floor: under={float(under_floor):.3f} sunlit={float(sunlit_floor):.3f}'
    )

    # (c) Batched B=64 64x64 zero-sync + CUDAGraph parity & throughput benchmark
    B = 64
    cfg_bench = PbrCameraCfg(width=64, height=64, fov_y_deg=52.0, shadow_samples=1)
    cam_b = GpuPbrCamera(
        cfg_bench, vis, gaussian_cloud=studio, gs_exclude_floor_seg0=True,
        world=_flat_world(0), batch=B, device=dev,
    )
    bx_b = bx.expand(B, 1, 7).contiguous()
    cp_b = look_at_pose((1.65, -1.25, 0.72), (0.0, 0.0, 0.30), device=dev).reshape(1, 7).expand(B, 7).contiguous()
    _ = cam_b.render(bx_b, cp_b)
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode('error')
    ref_rgb = cam_b.render(bx_b, cp_b).rgb.clone()
    g = cam_b.capture_graph(bx_b, cp_b)
    rep_rgb = g.replay().rgb.clone()
    torch.cuda.set_sync_debug_mode('default')
    diff = float((ref_rgb - rep_rgb).abs().max().item())
    assert diff == 0.0, f'3DGS+PBR CUDAGraph non-bitwise diff: {diff}'

    # Standalone 3DGS throughput & integrated 3DGS+PBR compositing throughput
    gs_only = GpuGaussianSplatRenderer(studio, GaussianSplatCfg(width=64, height=64), batch=B, device=dev)
    _ = gs_only.render(cp_b)
    g_only = gs_only.capture_graph(cp_b)
    torch.cuda.synchronize()
    n_iter = 40
    t0 = time.perf_counter()
    for _ in range(n_iter):
        g_only.replay()
    torch.cuda.synchronize()
    fps_gs = (B * n_iter) / max(time.perf_counter() - t0, 1e-9)

    t1 = time.perf_counter()
    for _ in range(n_iter):
        g.replay()
    torch.cuda.synchronize()
    fps_comp = (B * n_iter) / max(time.perf_counter() - t1, 1e-9)
    print(
        f'[3DGS RTX 5060] N={studio.num_gaussians} B={B} 64x64 | '
        f'3DGS-only={fps_gs:,.0f} FPS | PBR+3DGS-composited={fps_comp:,.0f} FPS | CUDAGraph diff={diff:.1f}'
    )
    assert fps_gs > 5000.0 and fps_comp > 3000.0


# ---------------------------------------------------------------------------
# 2. Optical Visuo-Tactile GelSight Sensor: Bolt BVH, CompoundShape, Shear & kHz FPS
# ---------------------------------------------------------------------------
def test_2_gelsight_visuotactile_bolt_compound_shear_and_cudagraph():
    dev = torch.device('cuda')
    bolt = make_embossed_bolt_mesh()
    ridge = make_tactile_ridge_mesh()

    # (a) Embossed M6 hex-socket bolt BVH target
    cfg = GelSightCfg(width=64, height=64, marker_rows=7, marker_cols=7, elastomer_sigma_px=1.35)
    B = 128
    sensor = GpuGelSightSensor(cfg, [TactileTargetSpec.from_mesh(0, bolt)], batch=B, device=dev)

    # Sensor pointing downward (-Z) from z = z_s toward bolt top at z = +0.003 m
    # Local sensor +Z is outward gel normal -> rotate 180 deg about X so local +Z points along world -Z!
    q_down = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32)
    s_pose_far = torch.zeros((B, 7), device=dev, dtype=torch.float32)
    s_pose_far[:, 2] = 0.050
    s_pose_far[:, 3:7] = q_down
    obj_x = torch.zeros((B, 1, 7), device=dev, dtype=torch.float32)
    obj_x[:, 0, 6] = 1.0

    # Baseline zero-contact check
    r_far = sensor.sense(s_pose_far, obj_x)
    assert float(r_far.depth.max().item()) == 0.0
    assert float(r_far.marker_disp.abs().max().item()) == 0.0
    assert float(r_far.contact_force_est.abs().max().item()) == 0.0

    # Indented contact: bolt top at z=+0.003 m pressed 1.5 mm into sensor pad surface (z_s = 0.0015 m)
    s_pose_hit = s_pose_far.clone()
    s_pose_hit[:, 2] = 0.0015  # 1.5 mm indentation into bolt top (z=+0.003 m)
    r_hit = sensor.sense(s_pose_hit, obj_x)
    max_d_mm = float(r_hit.depth[0].max().item()) * 1000.0
    fz_n = float(r_hit.contact_force_est[0, 2].item())
    assert 0.8 < max_d_mm < 2.6, f'Unexpected bolt indentation depth: {max_d_mm:.3f} mm'
    assert fz_n > 0.4, f'Expected positive normal tactile force, got {fz_n:.4f} N'

    # Verify recessed hex socket center has strictly LESS indentation depth than surrounding bolt shoulder!
    center_d = float(r_hit.depth[0, 30:34, 30:34].mean().item())
    ring_d = float(r_hit.depth[0, 20:25, 30:34].mean().item())
    assert ring_d > center_d + 0.0005, (
        f'Hex socket relief not resolved: shoulder={ring_d*1000:.2f}mm vs socket={center_d*1000:.2f}mm'
    )

    # Verify authentic 3-LED RGB directional contrast (R, G, B differ strongly along angled bolt walls)
    rgb0 = r_hit.rgb[0]
    rg_diff = float((rgb0[..., 0] - rgb0[..., 1]).abs().max().item())
    rb_diff = float((rgb0[..., 0] - rgb0[..., 2]).abs().max().item())
    assert rg_diff > 0.12 and rb_diff > 0.12, f'3-LED color contrast too weak: rg={rg_diff:.3f}, rb={rb_diff:.3f}'

    # Tangential slip check: apply relative velocity along +X (and -Y in local sensor frame) -> marker_disp shifts!
    # Since sensor is rotated 180 deg around X: local +X = world +X, local +Y = world -Y.
    s_vel = torch.zeros((B, 6), device=dev, dtype=torch.float32)
    o_vel = torch.zeros((B, 1, 6), device=dev, dtype=torch.float32)
    o_vel[:, 0, 0] = +0.04  # object slides +X relative to sensor
    o_vel[:, 0, 1] = +0.02  # object slides +Y world -> -Y local
    r_slip = sensor.sense(s_pose_hit, obj_x, sensor_vel=s_vel, obj_v=o_vel)
    mean_du = float(r_slip.marker_disp[0, 2:5, 2:5, 0].mean().item())
    mean_dv = float(r_slip.marker_disp[0, 2:5, 2:5, 1].mean().item())
    assert abs(mean_du) > 1e-4 and abs(mean_dv) > 5e-5, f'Expected tangential marker shear, got du={mean_du}, dv={mean_dv}'
    # Reversing slip velocity reverses tangential shear sign!
    r_slip_rev = sensor.sense(s_pose_hit, obj_x, sensor_vel=s_vel, obj_v=-o_vel)
    mean_du_rev = float(r_slip_rev.marker_disp[0, 2:5, 2:5, 0].mean().item())
    assert mean_du * mean_du_rev < 0.0, f'Shear did not invert on opposite slip: {mean_du} vs {mean_du_rev}'

    # (b) CompoundShape + Ridge plate verification
    comp = CompoundShape(
        children=(
            (SphereShape(radius=0.0045), (-0.0055, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
            (SphereShape(radius=0.0045), (+0.0055, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
            (BoxShape(half_extents=(0.0020, 0.0070, 0.0020)), (0.0, 0.0, 0.0020), (0.0, 0.0, 0.0, 1.0)),
        )
    )
    s_comp = GpuGelSightSensor(cfg, [TactileTargetSpec(0, comp)], batch=2, device=dev)
    rc = s_comp.sense(s_pose_hit[:2].clone().index_fill(1, torch.tensor([2], device=dev), 0.0028), obj_x[:2])
    assert float(rc.depth[0].max().item()) > 0.0008
    s_ridge = GpuGelSightSensor(cfg, [TactileTargetSpec.from_mesh(0, ridge)], batch=2, device=dev)
    rr = s_ridge.sense(s_pose_hit[:2].clone().index_fill(1, torch.tensor([2], device=dev), 0.0010), obj_x[:2])
    assert float(rr.depth[0].max().item()) > 0.0005

    # (c) Zero-sync CUDAGraph bitwise 0.0 parity & multi-kHz throughput benchmark at B=128 64x64
    _ = sensor.sense(s_pose_hit, obj_x, sensor_vel=s_vel, obj_v=o_vel)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode('error')
    ref = sensor.sense(s_pose_hit, obj_x, sensor_vel=s_vel, obj_v=o_vel)
    ref_rgb = ref.rgb.clone()
    ref_disp = ref.marker_disp.clone()
    g_tac = sensor.capture_graph(s_pose_hit, obj_x, sensor_vel=s_vel, obj_v=o_vel)
    rep = g_tac.replay()
    torch.cuda.set_sync_debug_mode('default')
    diff_rgb = float((ref_rgb - rep.rgb).abs().max().item())
    diff_disp = float((ref_disp - rep.marker_disp).abs().max().item())
    assert diff_rgb == 0.0 and diff_disp == 0.0

    n_iter = 80
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        g_tac.replay()
    torch.cuda.synchronize()
    fps_tac = (B * n_iter) / max(time.perf_counter() - t0, 1e-9)
    print(
        f'[GelSight RTX 5060] B={B} 64x64 bolt BVH | {fps_tac:,.0f} FPS | '
        f'max_d={max_d_mm:.2f}mm Fz={fz_n:.2f}N | CUDAGraph diff={diff_rgb:.1f}'
    )
    assert fps_tac > 25_000.0


# ---------------------------------------------------------------------------
# 3. Binary glTF 2.0 (.glb) & JSON (.gltf) Importer / Exporter + PBR + Collision
# ---------------------------------------------------------------------------
def test_3_gltf_glb_roundtrip_hierarchy_textures_and_collision(tmp_path: Path):
    dev = torch.device('cuda')
    atlas_src = build_default_texture_atlas(size=128)
    mug = make_ceramic_mug_mesh(radius=0.044, height=0.098, wall=0.0055, radial_segs=36, handle_segs=18)
    blk = make_beveled_box_mesh((0.055, 0.035, 0.025), bevel=0.005, segments=2, uv_scale=2.0, name='oak_block')
    # Shift block vertices slightly to sit beside the mug
    blk_shifted = blk.__class__(
        name=blk.name,
        vertices=(blk.vertices + np.array([[0.12, 0.0, 0.025]], dtype=np.float32)),
        faces=blk.faces.copy(),
        normals=blk.normals.copy(),
        uvs=blk.uvs.copy(),
    )

    tex_glaze = make_glazed_ceramic_texture(size=128)
    tex_oak = make_oak_wood_texture(size=128)
    mats = [
        PbrMaterial((1.0, 1.0, 1.0), metallic=0.02, roughness=0.22),
        PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.62),
    ]

    glb_path = tmp_path / 'mug_and_oak.glb'
    t0 = time.perf_counter()
    export_to_glb([mug, blk_shifted], glb_path, materials=mats, textures=[tex_glaze, tex_oak], convert_z_up_to_y_up=True)
    exp_ms = (time.perf_counter() - t0) * 1000.0
    assert glb_path.is_file() and glb_path.stat().st_size > 10_000

    t1 = time.perf_counter()
    asset: GltfAsset = load_glb(glb_path, convert_y_up_to_z_up=True, texture_size=128)
    imp_ms = (time.perf_counter() - t1) * 1000.0
    assert len(asset.primitives) == 2
    assert asset.texture_atlas is not None and len(asset.texture_atlas) == 2

    # Exact vertex round-trip parity through Z-up -> Y-up -> Z-up
    v_err0 = float(np.max(np.abs(asset.primitives[0].mesh.vertices - mug.vertices)))
    v_err1 = float(np.max(np.abs(asset.primitives[1].mesh.vertices - blk_shifted.vertices)))
    assert v_err0 < 1e-5 and v_err1 < 1e-5, f'Vertex roundtrip error too high: {v_err0}, {v_err1}'

    # Embedded PNG texture round-trip correlation > 0.995
    ar_rt, _ = asset.texture_atlas.to_gpu('cpu')
    alb_rt = ar_rt[0, ..., :3].numpy().reshape(-1)
    alb_gt = tex_glaze.albedo.reshape(-1)
    corr = float(np.corrcoef(alb_rt, alb_gt)[0, 1])
    assert corr > 0.995, f'Embedded PNG texture round-trip corr={corr:.5f}'

    # Live PBR rendering straight from imported asset.mesh_visuals() + asset.texture_atlas
    cfg = PbrCameraCfg(width=96, height=96, fov_y_deg=44.0, shadow_samples=1)
    cam = GpuPbrCamera(
        cfg, [], mesh_visuals=asset.mesh_visuals(owner_kind='static', seg_id=50),
        texture_atlas=asset.texture_atlas, world=_flat_world(0), batch=1, device=dev,
    )
    cp = look_at_pose((0.28, -0.22, 0.19), (0.05, 0.0, 0.045), device=dev).reshape(1, 7)
    res = cam.render(None, cp)
    assert torch.isfinite(res.rgb).all()
    assert int((res.seg_id[0] >= 50).sum().item()) > 400

    # Concave decomposition into CompoundShape & convex fallback
    col_concave = asset.to_collision_shape(concave=True, max_parts=8)
    assert isinstance(col_concave, CompoundShape) and len(col_concave.children) >= 2
    col_simple = asset.to_collision_shape(concave=False)
    assert col_simple is not None

    # Also test JSON .gltf with parent-child TRS node hierarchy & base64 data URI!
    tri_pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype='<f4')
    tri_idx = np.array([0, 1, 2], dtype='<u2')
    raw_bin = tri_pos.tobytes() + tri_idx.tobytes()
    b64_uri = 'data:application/octet-stream;base64,' + base64.b64encode(raw_bin).decode('ascii')
    gltf_doc = {
        'asset': {'version': '2.0'},
        'scene': 0,
        'scenes': [{'nodes': [0]}],
        'nodes': [
            {'name': 'parent', 'translation': [0.5, 0.0, 0.0], 'scale': [2.0, 2.0, 2.0], 'children': [1]},
            {'name': 'child', 'translation': [0.0, 0.25, 0.0], 'mesh': 0},
        ],
        'meshes': [{'name': 'tri', 'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1}]}],
        'buffers': [{'uri': b64_uri, 'byteLength': len(raw_bin)}],
        'bufferViews': [
            {'buffer': 0, 'byteOffset': 0, 'byteLength': tri_pos.nbytes},
            {'buffer': 0, 'byteOffset': tri_pos.nbytes, 'byteLength': tri_idx.nbytes},
        ],
        'accessors': [
            {'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3'},
            {'bufferView': 1, 'componentType': 5123, 'count': 3, 'type': 'SCALAR'},
        ],
    }
    gltf_path = tmp_path / 'hierarchy.gltf'
    gltf_path.write_text(json.dumps(gltf_doc), encoding='utf-8')
    h_asset = load_gltf(gltf_path, convert_y_up_to_z_up=False)
    v_h = h_asset.primitives[0].mesh.vertices
    # Parent translation (0.5, 0, 0) + scale 2 * (child translation (0, 0.25, 0) + local pos)
    expected_v0 = np.array([0.5, 0.5, 0.0], dtype=np.float32)
    expected_v1 = np.array([2.5, 0.5, 0.0], dtype=np.float32)
    assert float(np.max(np.abs(v_h[0] - expected_v0))) < 1e-5
    assert float(np.max(np.abs(v_h[1] - expected_v1))) < 1e-5
    print(
        f'[glTF 2.0] .glb size={glb_path.stat().st_size:,}B | exp={exp_ms:.1f}ms imp={imp_ms:.1f}ms | '
        f'v_err={max(v_err0, v_err1):.2e} | tex_corr={corr:.5f} | parts={len(col_concave.children)}'
    )


# ---------------------------------------------------------------------------
# 4. Deformable SoftTet/Cloth Mesh & MPM Particle Cloud PBR Rendering
# ---------------------------------------------------------------------------
def test_4_deformable_mesh_and_particle_cloud_pbr_rendering():
    dev = torch.device('cuda')
    B = 4
    cfg = PbrCameraCfg(width=64, height=64, fov_y_deg=48.0, shadow_samples=1)
    vis = [LinkVisualSpec.sphere(0, (0.0, 0.0, 0.0), 0.045, PbrMaterial((0.2, 0.55, 0.9), 0.1, 0.35), seg_id=1)]
    cp = look_at_pose((0.55, -0.55, 0.38), (0.0, 0.0, 0.08), device=dev).reshape(1, 7).expand(B, 7).contiguous()

    # (a) SoftTet Neo-Hookean sponge compressed by a descending rigid sphere
    v_tet, tets = make_tet_box(4, 4, 4, size=(0.12, 0.12, 0.12), center=(0.0, 0.0, 0.062))
    soft = SoftTetGpuSolver(
        v_tet, tets, _flat_world(0), batch=B, dt=0.002, substeps=8,
        youngs_modulus=18_000.0, poisson_ratio=0.38, density=600.0, device=dev, dtype=torch.float32,
    )
    v_before = soft.surface_verts.clone()
    ind_x = torch.zeros((B, 1, 7), device=dev, dtype=torch.float32)
    ind_x[:, 0, 2] = 0.165
    ind_x[:, 0, 6] = 1.0
    ind_v = torch.zeros((B, 1, 6), device=dev, dtype=torch.float32)
    ind_r = torch.full((B, 1), 0.045, device=dev, dtype=torch.float32)
    ind_m = torch.full((B, 1), 1e6, device=dev, dtype=torch.float32)
    for k in range(35):
        ind_x[:, 0, 2] = 0.165 - 0.055 * (k / 34.0)
        ind_v[:, 0, 2] = -0.35
        soft.step(body_x=ind_x, body_v=ind_v, body_radii=ind_r, body_mass=ind_m)
    v_after = soft.surface_verts.clone()
    assert float((v_after - v_before).abs().max().item()) > 0.015

    d_spec = DeformableMeshSpec(
        faces=soft.surface_faces,
        num_vertices=int(v_before.shape[1]),
        material=PbrMaterial((0.92, 0.42, 0.22), 0.0, 0.72),
        seg_id=2000,
        two_sided=True,
    )
    cam_d = GpuPbrCamera(cfg, vis, deformable_mesh=d_spec, world=_flat_world(0), batch=B, device=dev)
    _ = cam_d.render(ind_x, cp, deform_verts=v_before)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode('error')
    r0 = cam_d.render(ind_x, cp, deform_verts=v_before)
    rgb0 = r0.rgb.clone()
    r1 = cam_d.render(ind_x, cp, deform_verts=v_after)
    rgb1 = r1.rgb.clone()
    g_d = cam_d.capture_graph(ind_x, cp, deform_verts=v_after)
    rgb1_g = g_d.replay().rgb.clone()
    torch.cuda.set_sync_debug_mode('default')
    assert float((rgb1 - rgb1_g).abs().max().item()) == 0.0
    assert float((rgb1 - rgb0).abs().mean().item()) > 0.002
    assert int((r1.seg_id[0] == 2000).sum().item()) > 100

    # (b) MlsMpmSoilGpuSolver sand bed indented by rigid sphere -> ParticleCloudVisualSpec 3D DDA
    p0 = make_granular_bed(x_range=(-0.22, 0.22), y_range=(-0.22, 0.22), z_range=(0.008, 0.072), spacing=0.020)
    mpm = MlsMpmSoilGpuSolver(
        p0, _flat_world(0), batch=B, dt=0.002, substeps=6,
        grid_origin=(-0.30, -0.30, -0.04), grid_dims=(34, 34, 16), dx=0.018,
        friction_angle_deg=34.0, device=dev, dtype=torch.float32,
    )
    p_before = mpm.particle_pos.clone()
    stamp_x = torch.zeros((B, 1, 7), device=dev, dtype=torch.float32)
    stamp_x[:, 0, 2] = 0.115
    stamp_x[:, 0, 6] = 1.0
    stamp_v = torch.zeros((B, 1, 6), device=dev, dtype=torch.float32)
    for k in range(25):
        stamp_x[:, 0, 2] = 0.115 - 0.055 * (k / 24.0)
        stamp_v[:, 0, 2] = -0.45
        mpm.step(body_x=stamp_x, body_v=stamp_v, body_radii=ind_r, body_mass=ind_m)
    p_after = mpm.particle_pos.clone()
    assert float((p_after - p_before).abs().max().item()) > 0.012

    p_spec = ParticleCloudVisualSpec(
        max_particles=int(p0.shape[0]),
        radius=0.013,
        material=PbrMaterial((0.82, 0.70, 0.48), 0.0, 0.88),
        grid_min=(-0.32, -0.32, -0.02),
        grid_max=(0.32, 0.32, 0.20),
        grid_dims=(28, 28, 12),
        color_jitter=0.14,
        seg_id=3000,
    )
    cam_p = GpuPbrCamera(cfg, vis, particle_visual=p_spec, world=_flat_world(0), batch=B, device=dev)
    _ = cam_p.render(stamp_x, cp, particle_pos=p_before)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode('error')
    rp0 = cam_p.render(stamp_x, cp, particle_pos=p_before)
    prgb0 = rp0.rgb.clone()
    rp1 = cam_p.render(stamp_x, cp, particle_pos=p_after)
    prgb1 = rp1.rgb.clone()
    g_p = cam_p.capture_graph(stamp_x, cp, particle_pos=p_after)
    prgb1_g = g_p.replay().rgb.clone()
    torch.cuda.set_sync_debug_mode('default')
    assert float((prgb1 - prgb1_g).abs().max().item()) == 0.0
    assert float((prgb1 - prgb0).abs().mean().item()) > 0.002
    assert int((rp1.seg_id[0] == 3000).sum().item()) > 600
    print(
        f'[Deformable & MPM PBR] SoftTet px={int((r1.seg_id[0]==2000).sum())} diff={float((rgb1-rgb0).abs().mean()):.4f} | '
        f'MPM px={int((rp1.seg_id[0]==3000).sum())} diff={float((prgb1-prgb0).abs().mean()):.4f} | CUDAGraph=0.0'
    )


# ---------------------------------------------------------------------------
# 5. Render 4-Panel Native Phase-8 Showcase (3DGS, GelSight, SoftTet, MPM Sand)
# ---------------------------------------------------------------------------
def render_phase8_multiphysics_3dgs_tactile_showcase(out_path: Path = SHOWCASE_PATH) -> dict[str, float]:
    """Render 4-panel native FlexGraph Phase-8 showcase PNG (1280x800, clean minimal captions)."""
    dev = torch.device('cuda')
    atlas = build_default_texture_atlas(size=256)
    h_studio = make_studio_softbox_hdri(width=256, height=128, intensity=1.18)
    h_day = make_outdoor_daylight_hdri(
        width=256, height=128, sun_azimuth_deg=34.0, sun_elevation_deg=38.0, intensity=1.12,
    )
    alu_tid = atlas.texture_id('brushed_aluminum')
    oak_tid = atlas.texture_id('oak_wood')
    cf_tid = atlas.texture_id('carbon_fiber')
    rub_tid = atlas.texture_id('matte_rubber')

    PW, PH = 640, 400

    # Shared helper to build Go2 textured visuals + sculpted carbon-fiber canopy
    def build_go2_assets():
        bundle = load_zoo_robot('unitree_go2')
        solver = FeatherstoneGpuSolver(bundle.graph, _flat_world(0), batch=1, dt=0.002, device=dev, dtype=torch.float32)
        g_vis_raw = build_robot_visuals_from_graph(bundle.graph, tree=solver.tree)
        torso_bid = next(i for i, b in enumerate(bundle.graph.bodies) if b.name == 'torso')
        g_vis: list[LinkVisualSpec] = []
        for v in g_vis_raw:
            if v.body_id == torso_bid and v.shape == 'box' and v.material == PBR_PALETTE['white_shell']:
                continue
            if v.material == PBR_PALETTE['white_shell']:
                v.material = v.material.with_texture(alu_tid, uv_scale=(2.0, 2.0), normal_strength=0.6)
            elif v.material == PBR_PALETTE['rubber']:
                v.material = v.material.with_texture(rub_tid, uv_scale=(3.0, 3.0), normal_strength=0.9)
            g_vis.append(v)
        shell_mesh = make_sculpted_go2_shell_mesh(length=0.40, width=0.118, height=0.096)
        m_cf = PbrMaterial((1.0, 1.0, 1.0)).with_texture(cf_tid, uv_scale=(1.8, 1.8), normal_strength=1.25)
        meshes = [MeshVisualSpec.for_body(torso_bid, shell_mesh, m_cf, local_pos=(0.0, 0.0, 0.015), seg_id=torso_bid + 1)]
        calf_bids = [i for i, b in enumerate(bundle.graph.bodies) if b.name.endswith('_calf')]
        return bundle, solver, g_vis, meshes, calf_bids

    def _foot_world_positions(solver: FeatherstoneGpuSolver, calf_bids: list[int]) -> np.ndarray:
        pts = []
        for cb in calf_bids:
            bp = solver.x[0, cb, :3].cpu().numpy()
            bq = solver.x[0, cb, 3:7].cpu().numpy()
            u = bq[:3]
            lv = np.array([0.0, 0.0, -0.213], dtype=np.float64)
            tv = 2.0 * np.cross(u, lv)
            fp = bp + lv + bq[3] * tv + np.cross(u, tv)
            pts.append(fp)
        return np.asarray(pts, dtype=np.float64)

    # =========================================================================
    # PANEL A (Top-Left): Go2 Composited Inside Native 3DGS Studio + Shadows
    # =========================================================================
    _, go2_a, g_vis_a, g_meshes_a, calf_a = build_go2_assets()
    q_a = go2_a.q.clone()
    q_a.zero_()
    q_a[0, 0], q_a[0, 1], q_a[0, 2] = 0.05, 0.04, 0.36
    # Slight yaw toward camera (+22 deg) so Go2's dynamic 3/4 silhouette shines
    yaw_a = math.radians(-18.0)
    q_a[0, 5] = math.sin(0.5 * yaw_a)
    q_a[0, 6] = math.cos(0.5 * yaw_a)
    q_a[0, 7:19] = torch.tensor(
        [0.06, 0.72, -1.46, -0.06, 0.78, -1.56, 0.05, 0.78, -1.56, -0.05, 0.72, -1.46],
        device=dev, dtype=torch.float32,
    )
    go2_a.q.copy_(q_a)
    go2_a.qd.zero_()
    go2_a.sync_fk()
    fp_a = _foot_world_positions(go2_a, calf_a)
    q_a[0, 2] -= float(np.min(fp_a[:, 2]) - 0.022)
    go2_a.q.copy_(q_a)
    go2_a.sync_fk()

    cloud_studio = make_procedural_studio_3dgs(num_gaussians=26000, seed=42)
    cfg_a = PbrCameraCfg(
        width=PW, height=PH, fov_y_deg=42.0, supersample=1,
        shadow_samples=4, ao_samples=4, sun_azimuth_deg=36.0, sun_elevation_deg=54.0,
        sun_intensity=3.0, fill_intensity=0.22, ambient_scale=0.62, exposure=0.98, fog_density=0.0,
    )
    cam_a = GpuPbrCamera(
        cfg_a, g_vis_a, mesh_visuals=g_meshes_a, texture_atlas=atlas, hdri=h_studio,
        gaussian_cloud=cloud_studio, gs_exclude_floor_seg0=True,
        world=_flat_world(1), batch=1, device=dev,
    )
    cp_a = look_at_pose((1.06, -0.78, 0.50), (-0.02, 0.04, 0.24), device=dev).reshape(1, 7)
    res_a = cam_a.render(go2_a.x, cp_a)
    img_a = _draw_caption(_to_pil(res_a.rgb[0]), 'Go2 in 3DGS Studio')

    # =========================================================================
    # PANEL B (Top-Right): GelSight 3-LED RGB + 2D Shear Vectors | Depth Relief
    # =========================================================================
    bolt = make_embossed_bolt_mesh()
    tac_cfg = GelSightCfg(
        width=256, height=256, pad_width_m=0.022, pad_height_m=0.022,
        elastomer_sigma_px=2.2, marker_rows=7, marker_cols=7,
        normal_gain=3.2, shear_compliance=0.010, poisson_ratio=0.45, draw_markers=True, marker_radius_px=3.0,
    )
    tac = GpuGelSightSensor(tac_cfg, [TactileTargetSpec.from_mesh(0, bolt)], batch=1, device=dev)
    s_pose_b = torch.tensor([[0.0, 0.0, 0.0014, 1.0, 0.0, 0.0, 0.0]], device=dev, dtype=torch.float32)
    o_pose_b = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]], device=dev, dtype=torch.float32)
    s_vel_b = torch.zeros((1, 6), device=dev, dtype=torch.float32)
    o_vel_b = torch.tensor([[[0.045, -0.022, 0.0, 0.0, 0.0, 0.0]]], device=dev, dtype=torch.float32)
    rt = tac.sense(s_pose_b, o_pose_b, sensor_vel=s_vel_b, obj_v=o_vel_b)

    # Compose crisp side-by-side tactile view inside 640x400 slate card
    img_b = Image.new('RGB', (PW, PH), (16, 19, 25))
    sub_sz = 288
    rgb_tac = _to_pil(rt.rgb[0]).resize((sub_sz, sub_sz), Image.Resampling.LANCZOS)
    dep_np = rt.depth[0].detach().cpu().numpy()
    vmax_m = max(float(dep_np.max()), 0.0016)
    dep_tac = _depth_to_inferno(dep_np, vmax_m).resize((sub_sz, sub_sz), Image.Resampling.LANCZOS)

    # Overlay crisp 2D shear displacement arrows onto the 3-LED photometric RGB sub-image
    draw_t = ImageDraw.Draw(rgb_tac)
    m_pos = rt.marker_pos[0].detach().cpu().numpy()   # [Mr, Mc, 2]
    m_dsp = rt.marker_disp[0].detach().cpu().numpy()  # [Mr, Mc, 2]
    m_base = m_pos - m_dsp
    sx_px = sub_sz / tac_cfg.pad_width_m
    sy_px = sub_sz / tac_cfg.pad_height_m
    arrow_gain = 3.8
    max_arrow_px = 24.0
    for r in range(m_pos.shape[0]):
        for c in range(m_pos.shape[1]):
            u0 = (m_base[r, c, 0] / tac_cfg.pad_width_m + 0.5) * sub_sz
            v0 = (m_base[r, c, 1] / tac_cfg.pad_height_m + 0.5) * sub_sz
            du_px = float(m_dsp[r, c, 0]) * sx_px * arrow_gain
            dv_px = float(m_dsp[r, c, 1]) * sy_px * arrow_gain
            mag = math.hypot(du_px, dv_px)
            if mag > 1.2:
                if mag > max_arrow_px:
                    sc_a = max_arrow_px / mag
                    du_px *= sc_a
                    dv_px *= sc_a
                u1, v1 = u0 + du_px, v0 + dv_px
                draw_t.line((u0, v0, u1, v1), fill=(255, 224, 64), width=2)
                # Arrowhead
                ang = math.atan2(dv_px, du_px)
                ah = 5.5
                p1 = (u1 - ah * math.cos(ang - 0.55), v1 - ah * math.sin(ang - 0.55))
                p2 = (u1 - ah * math.cos(ang + 0.55), v1 - ah * math.sin(ang + 0.55))
                draw_t.polygon([(u1, v1), p1, p2], fill=(255, 224, 64))
            draw_t.ellipse((u0 - 2.3, v0 - 2.3, u0 + 2.3, v0 + 2.3), fill=(64, 232, 255))

    y_off = 68
    x_l, x_r = 22, 330
    img_b.paste(rgb_tac, (x_l, y_off))
    img_b.paste(dep_tac, (x_r, y_off))
    db = ImageDraw.Draw(img_b)
    f_sub = _load_font(14)
    db.rectangle((x_l - 1, y_off - 1, x_l + sub_sz, y_off + sub_sz), outline=(72, 82, 98), width=1)
    db.rectangle((x_r - 1, y_off - 1, x_r + sub_sz, y_off + sub_sz), outline=(72, 82, 98), width=1)
    db.text((x_l, y_off + sub_sz + 10), '3-LED RGB + Marker Shear', font=f_sub, fill=(215, 224, 238))
    db.text((x_r, y_off + sub_sz + 10), f'Depth Relief (0–{vmax_m*1000:.1f} mm)', font=f_sub, fill=(215, 224, 238))
    img_b = _draw_caption(img_b, 'GelSight Tactile Bolt & Shear')

    # =========================================================================
    # PANEL C (Bottom-Left): Franka Grasping Live Neo-Hookean SoftTet Sponge
    # =========================================================================
    f_bundle = load_zoo_robot('franka_panda')
    f_solver = FeatherstoneGpuSolver(f_bundle.graph, _flat_world(0), batch=1, dt=0.002, device=dev, dtype=torch.float32)
    q_f = torch.tensor(
        [[0.0, -0.44, 0.0, -2.18, 0.0, 1.74, 0.7854, 0.030, 0.030]],
        device=dev, dtype=torch.float32,
    )
    f_solver.q.copy_(q_f)
    f_solver.qd.zero_()
    f_solver.sync_fk()

    # Read actual fingertip midpoint from FK so sponge + table align with millimeter precision!
    lf_bid = next(i for i, b in enumerate(f_bundle.graph.bodies) if 'leftfinger' in b.name)
    rf_bid = next(i for i, b in enumerate(f_bundle.graph.bodies) if 'rightfinger' in b.name)
    hand_bid = next(i for i, b in enumerate(f_bundle.graph.bodies) if b.name == 'panda_hand')
    lf_p = f_solver.x[0, lf_bid, :3].cpu().numpy()
    rf_p = f_solver.x[0, rf_bid, :3].cpu().numpy()
    hand_q = f_solver.x[0, hand_bid, 3:7].cpu().numpy()
    mid_xy = 0.5 * (lf_p + rf_p)
    # Finger tips extend ~0.045 m below finger joint origin along hand +Z (pointing down -Z world)
    sponge_h = 0.088
    sponge_w = 0.092
    sponge_z_mid = float(mid_xy[2]) - 0.044
    tz_top = sponge_z_mid - 0.5 * sponge_h - 0.004

    # Simulate Neo-Hookean SoftTet sponge resting on table (z=tz_top) being pinched by two closing OBB jaws!
    v_sp, t_sp = make_tet_box(
        5, 5, 5, size=(sponge_w, sponge_w, sponge_h),
        center=(float(mid_xy[0]), float(mid_xy[1]), tz_top + 0.5 * sponge_h + 0.002),
    )
    table_world = _flat_world(0, z0=tz_top)
    soft_sp = SoftTetGpuSolver(
        v_sp, t_sp, table_world, batch=1, dt=0.002, substeps=10,
        youngs_modulus=14_000.0, poisson_ratio=0.40, density=450.0,
        rayleigh_alpha=2.5, kelvin_beta=0.006, device=dev, dtype=torch.float32,
    )
    # Jaw closing axis = unit vector from rf to lf
    jaw_dir = lf_p - rf_p
    jaw_dir[2] = 0.0
    jn = float(np.linalg.norm(jaw_dir))
    jaw_axis = jaw_dir / max(jn, 1e-6) if jn > 1e-5 else np.array([0.0, 1.0, 0.0])
    jaw_q = torch.tensor([[hand_q[0], hand_q[1], hand_q[2], hand_q[3]]], device=dev, dtype=torch.float32)
    box_q_2 = jaw_q.unsqueeze(1).expand(1, 2, 4).contiguous()
    box_half = torch.tensor([[0.024, 0.012, 0.032], [0.024, 0.012, 0.032]], device=dev, dtype=torch.float32)
    box_owner = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    b_m2 = torch.full((1, 2), 1e6, device=dev, dtype=torch.float32)
    b_r2 = torch.full((1, 2), 0.0, device=dev, dtype=torch.float32)
    b_v2 = torch.zeros((1, 2, 6), device=dev, dtype=torch.float32)

    # Smoothly close jaws from half-gap 0.056 m -> 0.030 m (compressing 92 mm sponge down to ~60 mm with visible bulge!)
    for step_i in range(55):
        frac = min(1.0, step_i / 40.0)
        half_gap = 0.058 * (1.0 - frac) + 0.033 * frac
        c0 = np.array([mid_xy[0], mid_xy[1], sponge_z_mid]) + jaw_axis * (half_gap + 0.012)
        c1 = np.array([mid_xy[0], mid_xy[1], sponge_z_mid]) - jaw_axis * (half_gap + 0.012)
        bp2 = torch.from_numpy(np.asarray([[c0, c1]], dtype=np.float32)).to(dev)
        bx2 = bp2.clone()
        soft_sp.step(
            body_x=bx2, body_v=b_v2, body_radii=b_r2, body_mass=b_m2,
            boxes=(bp2, box_q_2, box_half, box_owner), body_mu=0.85,
        )
    # Match Franka's rendered finger opening tightly to the final pinched jaw width
    q_f[0, 7] = 0.031
    q_f[0, 8] = 0.031
    f_solver.q.copy_(q_f)
    f_solver.sync_fk()

    f_vis = build_robot_visuals_from_graph(f_bundle.graph, tree=f_solver.tree)
    for v in f_vis:
        if v.material == PBR_PALETTE['white_shell']:
            v.material = v.material.with_texture(alu_tid, uv_scale=(2.2, 2.2), normal_strength=0.65)
        elif v.material == PBR_PALETTE['rubber']:
            v.material = v.material.with_texture(rub_tid, uv_scale=(4.0, 4.0), normal_strength=0.9)

    glaze_tid = atlas.texture_id('glazed_ceramic')
    table_mesh = make_beveled_box_mesh((0.36, 0.34, 0.022), bevel=0.007, segments=3, uv_scale=1.6, name='oak_tabletop')
    leg_h = max(0.5 * (tz_top - 0.022), 0.05)
    leg_mesh = make_beveled_box_mesh((0.024, 0.024, leg_h), bevel=0.004, segments=2, uv_scale=2.0, name='table_leg')
    mug_mesh = make_ceramic_mug_mesh(radius=0.042, height=0.094, wall=0.0055, radial_segs=40, handle_segs=20)
    m_oak = PbrMaterial((1.0, 1.0, 1.0)).with_texture(oak_tid, uv_scale=(1.35, 1.35), normal_strength=1.05)
    m_leg = PbrMaterial((0.28, 0.29, 0.32)).with_texture(alu_tid, uv_scale=(2.0, 2.0), normal_strength=0.5)
    m_glaze = PbrMaterial((1.0, 1.0, 1.0)).with_texture(glaze_tid, uv_scale=(1.4, 1.4), normal_strength=0.6)
    tx_c = float(mid_xy[0])
    q_mug = (0.0, 0.0, math.sin(-0.4), math.cos(-0.4))
    f_meshes = [
        MeshVisualSpec.static(table_mesh, m_oak, world_pos=(tx_c, 0.0, tz_top - 0.022), seg_id=101),
        MeshVisualSpec.static(leg_mesh, m_leg, world_pos=(tx_c - 0.29, -0.27, leg_h), seg_id=102),
        MeshVisualSpec.static(leg_mesh, m_leg, world_pos=(tx_c - 0.29, +0.27, leg_h), seg_id=102),
        MeshVisualSpec.static(leg_mesh, m_leg, world_pos=(tx_c + 0.29, -0.27, leg_h), seg_id=102),
        MeshVisualSpec.static(leg_mesh, m_leg, world_pos=(tx_c + 0.29, +0.27, leg_h), seg_id=102),
        MeshVisualSpec.static(mug_mesh, m_glaze, world_pos=(tx_c + 0.09, +0.165, tz_top), world_quat=q_mug, seg_id=104),
    ]
    sp_spec = DeformableMeshSpec(
        faces=soft_sp.surface_faces,
        num_vertices=int(soft_sp.surface_verts.shape[1]),
        material=PbrMaterial((0.94, 0.42, 0.18), metallic=0.0, roughness=0.72),
        seg_id=2000,
        two_sided=True,
    )
    cfg_c = PbrCameraCfg.photoreal(
        PW, PH, fov_y_deg=38.0, sun_azimuth_deg=44.0, sun_elevation_deg=50.0,
        sun_intensity=2.9, fill_intensity=0.20, ambient_scale=0.60, exposure=0.96,
        fog_density=0.0, indirect_bounces=1, gi_samples=4, gi_intensity=0.85,
    )
    cam_c = GpuPbrCamera(
        cfg_c, f_vis, mesh_visuals=f_meshes, deformable_mesh=sp_spec,
        texture_atlas=atlas, hdri=h_studio, world=_flat_world(0), batch=1, device=dev,
    )
    cp_c = look_at_pose(
        (tx_c + 0.43, -0.34, tz_top + 0.24),
        (tx_c + 0.01, 0.02, tz_top + 0.095),
        device=dev,
    ).reshape(1, 7)
    res_c = cam_c.render(f_solver.x, cp_c, deform_verts=soft_sp.surface_verts)
    img_c = _draw_caption(_to_pil(res_c.rgb[0]), 'Franka Grasping Soft Sponge')

    # =========================================================================
    # PANEL D (Bottom-Right): Go2 Walking on Live MPM Granular Sand (Footprints!)
    # =========================================================================
    _, go2_d, g_vis_d, g_meshes_d, calf_d = build_go2_assets()
    sand_p0 = make_granular_bed(
        x_range=(-0.55, 0.85), y_range=(-0.44, 0.44), z_range=(0.008, 0.088),
        spacing=0.016, jitter=0.20, seed=19,
    )
    mpm_d = MlsMpmSoilGpuSolver(
        sand_p0, _flat_world(0), batch=1, dt=0.002, substeps=6,
        grid_origin=(-0.64, -0.52, -0.04), grid_dims=(80, 54, 16), dx=0.020,
        density=1650.0, youngs_modulus=160_000.0, poisson_ratio=0.30,
        friction_angle_deg=35.0, cohesion=30.0, grid_damp=0.35, device=dev, dtype=torch.float32,
    )
    # Stamp 3 staggered stride footprint pairs behind Go2 + 1 active stance pair under Go2's feet!
    stride_prints = [
        [(-0.34, +0.145), (-0.18, -0.145)],
        [(-0.14, +0.145), (+0.02, -0.145)],
        [(+0.06, +0.145), (+0.22, -0.145)],
    ]
    foot_r = torch.full((1, 2), 0.044, device=dev, dtype=torch.float32)
    foot_m = torch.full((1, 2), 1e6, device=dev, dtype=torch.float32)
    fv_down = torch.zeros((1, 2, 6), device=dev, dtype=torch.float32)
    for pair in stride_prints:
        for k in range(20):
            z_f = 0.120 - 0.086 * (k / 19.0)
            fx = torch.tensor([[[pair[0][0], pair[0][1], z_f], [pair[1][0], pair[1][1], z_f]]], device=dev, dtype=torch.float32)
            fv_down[:, :, 2] = -0.65
            mpm_d.step(body_x=fx, body_v=fv_down, body_radii=foot_r, body_mass=foot_m)
        # Lift feet smoothly away leaving plastic craters & displaced rims
        for k in range(6):
            z_f = 0.034 + 0.090 * (k / 5.0)
            fx = torch.tensor([[[pair[0][0], pair[0][1], z_f], [pair[1][0], pair[1][1], z_f]]], device=dev, dtype=torch.float32)
            fv_down[:, :, 2] = +0.55
            mpm_d.step(body_x=fx, body_v=fv_down, body_radii=foot_r, body_mass=foot_m)

    # Pose Go2 mid-trot at x = +0.34 with diagonal stance feet (FL & RR) planted in fresh footprints!
    q_d = go2_d.q.clone()
    q_d.zero_()
    q_d[0, 0], q_d[0, 1], q_d[0, 2] = 0.34, 0.0, 0.38
    q_d[0, 6] = 1.0
    # FL stance, FR slight swing, RL slight swing, RR stance
    q_d[0, 7:19] = torch.tensor(
        [0.05, 0.74, -1.48, -0.05, 0.92, -1.78, 0.05, 0.92, -1.78, -0.05, 0.74, -1.48],
        device=dev, dtype=torch.float32,
    )
    go2_d.q.copy_(q_d)
    go2_d.qd.zero_()
    go2_d.sync_fk()
    fp_d = _foot_world_positions(go2_d, calf_d)
    # Plant lowest stance feet ~3.2 cm into the top of the 8.8 cm sand bed
    q_d[0, 2] -= float(np.min(fp_d[:, 2]) - 0.054)
    go2_d.q.copy_(q_d)
    go2_d.sync_fk()
    fp_d = _foot_world_positions(go2_d, calf_d)

    # Stamp Go2's exact 4 current foot positions into the live MPM sand so stance feet sink organically!
    f4_r = torch.full((1, 4), 0.038, device=dev, dtype=torch.float32)
    f4_m = torch.full((1, 4), 1e6, device=dev, dtype=torch.float32)
    f4_v = torch.zeros((1, 4, 6), device=dev, dtype=torch.float32)
    for k in range(16):
        z_lift = 0.048 * (1.0 - k / 15.0)
        pts4 = fp_d.copy()
        pts4[:, 2] += z_lift
        f4_x = torch.from_numpy(pts4.astype(np.float32)).to(dev).unsqueeze(0)
        f4_v[:, :, 2] = -0.40
        mpm_d.step(body_x=f4_x, body_v=f4_v, body_radii=f4_r, body_mass=f4_m)

    sand_spec = ParticleCloudVisualSpec(
        max_particles=int(sand_p0.shape[0]),
        radius=0.0118,
        material=PbrMaterial((0.78, 0.56, 0.30), metallic=0.0, roughness=0.92),
        grid_min=(-0.62, -0.52, -0.02),
        grid_max=(0.92, 0.52, 0.22),
        grid_dims=(84, 56, 16),
        max_per_cell=32,
        color_jitter=0.16,
        seg_id=3000,
    )
    cfg_d = PbrCameraCfg(
        width=PW, height=PH, fov_y_deg=41.0, supersample=2,
        shadow_samples=4, ao_samples=4, sun_azimuth_deg=14.0, sun_elevation_deg=26.0,
        sun_intensity=3.4, fill_intensity=0.20, ambient_scale=0.52, exposure=0.94, fog_density=0.004,
    )
    cam_d = GpuPbrCamera(
        cfg_d, g_vis_d, mesh_visuals=g_meshes_d, particle_visual=sand_spec,
        texture_atlas=atlas, hdri=h_day, world=_flat_world(0), batch=1, device=dev,
    )
    # Elevate 3/4 rear-side angle so BOTH Go2 trotting forward AND the trail of sunken footprints shine!
    cp_d = look_at_pose((-0.62, -0.72, 0.56), (0.12, 0.0, 0.14), device=dev).reshape(1, 7)
    res_d = cam_d.render(go2_d.x, cp_d, particle_pos=mpm_d.particle_pos)
    img_d = _draw_caption(_to_pil(res_d.rgb[0]), 'Go2 Walking on MPM Sand')

    # Assemble clean 2x2 showcase canvas (1280x800, crisp 2px divider)
    canvas = Image.new('RGB', (PW * 2, PH * 2), (24, 28, 36))
    canvas.paste(img_a, (0, 0))
    canvas.paste(img_b, (PW, 0))
    canvas.paste(img_c, (0, PH))
    canvas.paste(img_d, (PW, PH))
    cd = ImageDraw.Draw(canvas)
    cd.line((PW, 0, PW, PH * 2), fill=(36, 42, 54), width=2)
    cd.line((0, PH, PW * 2, PH), fill=(36, 42, 54), width=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return {
        'panel_a_go2_px': float((res_a.seg_id[0] > 0).sum().item()),
        'panel_b_max_depth_mm': float(vmax_m * 1000.0),
        'panel_c_sponge_px': float((res_c.seg_id[0] == 2000).sum().item()),
        'panel_d_sand_px': float((res_d.seg_id[0] == 3000).sum().item()),
        'panel_d_particles': float(sand_p0.shape[0]),
    }


def test_5_render_phase8_multiphysics_3dgs_tactile_showcase():
    stats = render_phase8_multiphysics_3dgs_tactile_showcase(SHOWCASE_PATH)
    assert SHOWCASE_PATH.is_file() and SHOWCASE_PATH.stat().st_size > 80_000
    assert stats['panel_a_go2_px'] > 8_000
    assert stats['panel_b_max_depth_mm'] > 1.0
    assert stats['panel_c_sponge_px'] > 2_000
    assert stats['panel_d_sand_px'] > 30_000
    print(f'[Phase-8 Showcase] saved={SHOWCASE_PATH} | stats={stats}')
