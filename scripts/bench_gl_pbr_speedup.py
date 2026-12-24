"""Head-to-head benchmark & side-by-side visual comparison: GlPbrCamera vs GpuPbrCamera."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / 'src'), str(REPO_ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flexgraph.continuum.grass_gpu import GrassTurfGpuSolver
from flexgraph.render.gl_pbr_camera import GlPbrCamera
from flexgraph.render.mesh_textures import TextureAtlas, TriangleMeshAsset, make_outdoor_daylight_hdri
from flexgraph.render.pbr_camera_gpu import (
    DeformableMeshSpec,
    GpuPbrCamera,
    MeshVisualSpec,
    ParticleCloudVisualSpec,
    PbrCameraCfg,
    PbrMaterial,
    look_at_pose,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
import record_4terrain_interaction as r4
from record_terrain_physics_validation_videos import _FastPlotStrip

OUT_DIR = REPO_ROOT / 'benchmarks' / 'results'
ARTIFACT_DIR = Path(os.environ.get('SERPWORM_ARTIFACT_DIR', str(REPO_ROOT / 'runs' / 'artifacts')))
TRAJ_DIR = REPO_ROOT / 'runs' / 'demos' / 'four_terrains_v2'


def _bench_cam(cam, body_t, cp, deform_t=None, part_t=None, n_iter=5, is_gl=False):
    cam.render(body_t, cp, deform_verts=deform_t, particle_pos=part_t)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        cam.render(body_t, cp, deform_verts=deform_t, particle_pos=part_t)
        if is_gl:
            img = cam.rgb_uint8_numpy()
        else:
            img = cam.rgb_uint8()[0].cpu().numpy()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / n_iter
    return ms, img.copy()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    results: dict = {}
    panels: list[tuple[str, np.ndarray, np.ndarray, float, float]] = []

    cfg = PbrCameraCfg(
        width=960, height=540, fov_y_deg=38.0, supersample=2,
        shadow_samples=4, ao_samples=6, ao_radius=0.14, sun_angular_deg=2.2,
        sun_azimuth_deg=114.0, sun_elevation_deg=24.0,
        sun_intensity=3.45, sun_color=(1.0, 0.92, 0.78),
        fill_intensity=0.18, fill_color=(0.72, 0.80, 0.95),
        ambient_scale=0.46, exposure=1.00, fog_density=0.002,
    )
    hdri = make_outdoor_daylight_hdri(256, 128, sun_azimuth_deg=114.0, sun_elevation_deg=24.0, intensity=1.18)

    # 1. Dry Sand (integrated_head_v2: 1.09M PA12 CAD tris + 515k wide_ring + deform mesh)
    print('[Bench 1/5] Dry Sand PA12 v2 (960x540, 1.09M CAD tris + 515k wide_ring + deform)...', flush=True)
    ds = np.load(TRAJ_DIR / 'serpworm_dry_sand_traj.npz')
    x_arr = np.asarray(ds['x_nodes'] if 'x_nodes' in ds else ds['x_610'], dtype=np.float32)
    sand_hf = np.asarray(ds['sand_hf'], dtype=np.float32)
    hf_x = np.asarray(ds['sand_hf_x'], dtype=np.float32)
    hf_y = np.asarray(ds['sand_hf_y'], dtype=np.float32)
    sb = np.asarray(ds['sand_bounds'], dtype=np.float64).reshape(-1)
    nom_top = float(np.quantile(sand_hf[0], 0.72))
    wide_tex = r4.make_wide_ground_texture('sand', size=1024)
    live_tex = r4.make_serpworm_sand_4t_multimat_texture(size=1024)
    atlas = TextureAtlas(textures=[r4.make_anodized_black_plate_texture(1024), r4.make_matte_rubber_texture(1024), wide_tex, live_tex], tex_size=1024)
    rsetup = r4._make_robot_visuals_and_deform_setup(
        'integrated_head_v2', ds, np.asarray(ds['wheel_mounts'], np.float64), np.asarray(ds['strip_nodes'], np.int64),
        np.asarray(ds['transforms'], np.float64), np.asarray(ds['anchors'], np.float64),
        np.asarray(ds['guides'], np.float64), atlas,
    )
    t_ring0 = time.perf_counter()
    wide_ring = r4._build_wide_open_ground_ring(float(hf_x[0]), float(hf_x[-1]), float(hf_y[0]), float(hf_y[-1]), nom_top, 'sand', edge_xs=hf_x, edge_ys=hf_y)
    t_ring_ms = (time.perf_counter() - t_ring0) * 1000.0
    print(f'  wide_ring build (vectorized, {len(wide_ring.faces):,} faces): {t_ring_ms:.1f} ms', flush=True)

    comb_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.88).with_texture(atlas.texture_id(live_tex.name), uv_scale=(1.0, 1.0), normal_strength=0.85)
    static_m = [MeshVisualSpec.static(wide_ring, comb_mat, seg_id=0)]
    nx_r, ny_r = int(sand_hf.shape[1]), int(sand_hf.shape[2])
    gx, gy = np.meshgrid(hf_x, hf_y, indexing='ij')
    hf_faces = r4.build_tiled_heightfield_topology(nx_r, ny_r)
    rib_faces, rib_uvs = rsetup['rib_faces'], rsetup['rib_uvs']
    V_rib = int(rib_uvs.shape[0])
    uv_hf0 = r4._compute_unified_ground_uvs(gx, gy, np.zeros((nx_r, ny_r), dtype=np.float32))
    deform_s = DeformableMeshSpec(
        faces=np.ascontiguousarray(np.concatenate([rib_faces, hf_faces + V_rib], 0), np.int32),
        num_vertices=V_rib + nx_r * ny_r, material=comb_mat,
        uvs=np.ascontiguousarray(np.concatenate([rib_uvs, uv_hf0], 0), np.float32), seg_id=2000, two_sided=True,
    )
    world = ComposableSDFWorld([HeightFieldSDF(z_offset_m=float(sb[4]) - 0.254, mat_id=0)])

    fi = min(100, len(x_arr) - 1)
    xr = x_arr[fi]
    body_t = torch.zeros((1, rsetup['n_bodies'], 7), device=dev, dtype=torch.float32)
    rsetup['fill_body_t'](body_t, xr, fi)
    t_rib0 = time.perf_counter()
    for _ in range(10):
        rib_v = rsetup['eval_ribs'](xr, fi)
    t_rib_ms = (time.perf_counter() - t_rib0) * 1000.0 / 10
    print(f'  eval_ribs (vectorized): {t_rib_ms:.2f} ms', flush=True)

    deform_t = torch.zeros((1, V_rib + nx_r * ny_r, 3), device=dev, dtype=torch.float32)
    deform_t[0, :V_rib].copy_(torch.from_numpy(rib_v))
    deform_t[0, V_rib:, 0].copy_(torch.from_numpy(gx.reshape(-1)).to(dev))
    deform_t[0, V_rib:, 1].copy_(torch.from_numpy(gy.reshape(-1)).to(dev))
    hf_b = nom_top + r4._sand_wind_ripples(gx, gy) + (r4._smooth_hf_2d(sand_hf[fi], 2) - r4._smooth_hf_2d(sand_hf[0], 2))
    deform_t[0, V_rib:, 2].copy_(torch.from_numpy(hf_b.reshape(-1).astype(np.float32)).to(dev))
    eye, tgt_t, _ = r4._front34_camera_pose(xr, nom_top, 0.35, mode='video', look_prev=None, n_plates=rsetup['n_plates'], is_v2=rsetup['is_v2'])
    cp = look_at_pose(eye, tgt_t, device=dev).reshape(1, 7)

    # Measure GlPbrCamera init WITH real 515k-face wide_ring + 1.09M PA12 CAD tris!
    t0 = time.perf_counter()
    cam_gl = GlPbrCamera(cfg, rsetup['link_vis'], mesh_visuals=rsetup['mesh_vis'] + static_m,
                         deformable_mesh=deform_s, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev)
    init_gl_ms = (time.perf_counter() - t0) * 1000.0
    gl_ms, img_gl = _bench_cam(cam_gl, body_t, cp, deform_t, n_iter=20, is_gl=True)
    cam_gl.close()

    # Reference CUDA render (lightweight 2-tri apron + real 1.09M PA12 CAD tris -> builds real STL BVHs!)
    flat_v = np.array([[-12, -12, nom_top], [12, -12, nom_top], [12, 12, nom_top], [-12, 12, nom_top]], dtype=np.float32)
    flat_apron = TriangleMeshAsset(name='flat_apron', vertices=flat_v, faces=np.array([[0, 1, 2], [0, 2, 3]], np.int32), uvs=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32))
    t0_cu = time.perf_counter()
    cam_cu = GpuPbrCamera(cfg, rsetup['link_vis'], mesh_visuals=rsetup['mesh_vis'] + [MeshVisualSpec.static(flat_apron, comb_mat, seg_id=0)],
                          deformable_mesh=deform_s, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev)
    init_cu_ms = (time.perf_counter() - t0_cu) * 1000.0
    cu_ms, img_cu = _bench_cam(cam_cu, body_t, cp, deform_t, n_iter=2, is_gl=False)
    del cam_cu; torch.cuda.empty_cache()

    results['sand'] = {
        'robot_model': 'integrated_head_v2',
        'wide_ring_build_ms': round(t_ring_ms, 1),
        'eval_ribs_ms': round(t_rib_ms, 2),
        'gl_init_515k_ms': round(init_gl_ms, 1),
        'cuda_init_ms': round(init_cu_ms, 1),
        'init_speedup': round(init_cu_ms / init_gl_ms, 1),
        'cuda_ms_per_frame': round(cu_ms, 2),
        'gl_ms_per_frame': round(gl_ms, 2),
        'gl_fps': round(1000.0 / gl_ms, 1),
        'speedup': round(cu_ms / gl_ms, 1),
    }
    panels.append(('Dry Sand PA12 v2 (960x540)', img_cu, img_gl, cu_ms, gl_ms))
    print(f'  Sand: init {init_cu_ms:.0f} -> {init_gl_ms:.0f} ms ({init_cu_ms/init_gl_ms:.1f}x) | frame {cu_ms:.1f} -> {gl_ms:.2f} ms ({1000/gl_ms:.1f} FPS, {cu_ms/gl_ms:.1f}x)', flush=True)

    # 2. Gravel DEM (integrated_head_v2 + 16k stones + 584 0.725m tiles)
    print('[Bench 2/5] Gravel DEM PA12 v2 (960x540, 16k stones + 584 tile instances)...', flush=True)
    dg = np.load(TRAJ_DIR / 'serpworm_gravel_dem_traj.npz')
    sp = np.asarray(dg['stone_pos'], np.float32)
    sr = np.asarray(dg['stone_radii'], np.float32)
    bb = np.asarray(dg['bed_bounds'], np.float64)
    x0, x1, y0, y1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
    Ns = sp.shape[1]
    tmpl_v, tmpl_f = r4._build_natural_cobble_template()
    stone_faces = (tmpl_f[None] + (np.arange(Ns, dtype=np.int32) * 12)[:, None, None]).reshape(-1, 3)
    v_st = (tmpl_v[None] * (sr[:, None, None] * 1.1) + sp[0, :, None, :]).reshape(-1, 3).astype(np.float32)
    tile_v = np.array([[-0.3625, -0.3625, 0.0], [0.3625, -0.3625, 0.0], [0.3625, 0.3625, 0.0], [-0.3625, 0.3625, 0.0]], dtype=np.float32)
    tile_lite = TriangleMeshAsset(name='tile_lite', vertices=tile_v, faces=np.array([[0, 1, 2], [0, 2, 3]], np.int32), uvs=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32))
    tiles_lite = r4._surrounding_tile_instances(x0, x1, y0, y1, tile_lite, tile_lite, comb_mat, tile_sz=0.725)
    deform_g = DeformableMeshSpec(faces=stone_faces, num_vertices=Ns * 12, material=comb_mat, seg_id=2000, two_sided=True)
    def_gt = torch.from_numpy(v_st).to(dev).unsqueeze(0)

    cam_gl_g = GlPbrCamera(cfg, rsetup['link_vis'], mesh_visuals=rsetup['mesh_vis'] + tiles_lite,
                           deformable_mesh=deform_g, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev)
    gl_g_ms, img_gl_g = _bench_cam(cam_gl_g, body_t, cp, def_gt, n_iter=20, is_gl=True)
    cam_gl_g.close()
    cam_cu_g = GpuPbrCamera(cfg, rsetup['link_vis'], mesh_visuals=rsetup['mesh_vis'] + tiles_lite,
                            deformable_mesh=deform_g, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev)
    cu_g_ms, _ = _bench_cam(cam_cu_g, body_t, cp, def_gt, n_iter=1, is_gl=False)
    del cam_cu_g; torch.cuda.empty_cache()
    results['gravel'] = {
        'n_stones': int(Ns),
        'cuda_ms_per_frame': round(cu_g_ms, 2), 'gl_ms_per_frame': round(gl_g_ms, 2),
        'gl_fps': round(1000.0 / gl_g_ms, 1), 'speedup': round(cu_g_ms / gl_g_ms, 1),
    }
    print(f'  Gravel: frame {cu_g_ms:.1f} -> {gl_g_ms:.2f} ms ({1000/gl_g_ms:.1f} FPS, {cu_g_ms/gl_g_ms:.1f}x)', flush=True)

    # 3. Grass Turf (integrated_head_v2 + 3x live blades)
    dgr = np.load(TRAJ_DIR / 'serpworm_grass_turf_traj.npz')
    N_b = dgr['blade_dpsi'].shape[1]
    M_seg = int(np.asarray(dgr['num_grass_segments'] if 'num_grass_segments' in dgr else dgr['num_segments']).item())
    N_vis = 3 * N_b
    print(f'[Bench 3/5] Grass Turf PA12 v2 (960x540, {N_vis:,} blades)...', flush=True)
    bf, buv = GrassTurfGpuSolver.build_blade_mesh_topology(N_vis, M_seg)
    rxy = np.tile(np.asarray(dgr['root_xy'], np.float32), (3, 1))
    v_bl = np.zeros((N_vis, 2 * M_seg + 1, 3), dtype=np.float32)
    for m in range(M_seg):
        v_bl[:, 2 * m, :2] = rxy + np.array([-0.002, 0.0], np.float32)
        v_bl[:, 2 * m, 2] = m * 0.018
        v_bl[:, 2 * m + 1, :2] = rxy + np.array([0.002, 0.0], np.float32)
        v_bl[:, 2 * m + 1, 2] = m * 0.018
    v_bl[:, 2 * M_seg, :2] = rxy
    v_bl[:, 2 * M_seg, 2] = M_seg * 0.018
    grass_tex = r4.make_serpworm_grass_multimat_texture(1024)
    atlas_g = TextureAtlas(textures=[r4.make_anodized_black_plate_texture(1024), r4.make_matte_rubber_texture(1024), grass_tex], tex_size=1024)
    gr_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.56).with_texture(atlas_g.texture_id(grass_tex.name), normal_strength=0.80)
    def_gr = DeformableMeshSpec(faces=bf, num_vertices=N_vis * (2 * M_seg + 1), material=gr_mat, uvs=buv, seg_id=2000, two_sided=True)
    def_grt = torch.from_numpy(v_bl.reshape(-1, 3)).to(dev).unsqueeze(0)

    cam_gl_gr = GlPbrCamera(cfg, rsetup['link_vis'], mesh_visuals=rsetup['mesh_vis'] + [MeshVisualSpec.static(flat_apron, gr_mat, seg_id=0)],
                            deformable_mesh=def_gr, texture_atlas=atlas_g, hdri=hdri, world=world, batch=1, device=dev)
    gl_gr_ms, _ = _bench_cam(cam_gl_gr, body_t, cp, def_grt, n_iter=20, is_gl=True)
    cam_gl_gr.close()
    cam_cu_gr = GpuPbrCamera(cfg, rsetup['link_vis'], mesh_visuals=rsetup['mesh_vis'] + [MeshVisualSpec.static(flat_apron, gr_mat, seg_id=0)],
                             deformable_mesh=def_gr, texture_atlas=atlas_g, hdri=hdri, world=world, batch=1, device=dev)
    cu_gr_ms, _ = _bench_cam(cam_cu_gr, body_t, cp, def_grt, n_iter=1, is_gl=False)
    del cam_cu_gr; torch.cuda.empty_cache()
    results['grass'] = {
        'n_blades_vis': int(N_vis),
        'cuda_ms_per_frame': round(cu_gr_ms, 2), 'gl_ms_per_frame': round(gl_gr_ms, 2),
        'gl_fps': round(1000.0 / gl_gr_ms, 1), 'speedup': round(cu_gr_ms / gl_gr_ms, 1),
    }
    print(f'  Grass:  frame {cu_gr_ms:.1f} -> {gl_gr_ms:.2f} ms ({1000/gl_gr_ms:.1f} FPS, {cu_gr_ms/gl_gr_ms:.1f}x)', flush=True)

    # 4. Particle Cloud 175k (640x420)
    print('[Bench 4/5] Particle Cloud 175k spheres (640x420)...', flush=True)
    N_pt = 175000
    rng = np.random.default_rng(7)
    pts = np.column_stack([rng.uniform(-0.13, 0.13, N_pt), rng.uniform(-0.13, 0.13, N_pt), rng.uniform(0.036, 0.092, N_pt)]).astype(np.float32)
    pspec = ParticleCloudVisualSpec(
        max_particles=N_pt, radius=0.00148, material=PbrMaterial((0.85, 0.75, 0.54), roughness=0.88),
        grid_min=(-0.14, -0.14, 0.024), grid_max=(0.14, 0.14, 0.137), grid_dims=(64, 64, 24), max_per_cell=96,
    )
    cfg_p = PbrCameraCfg(width=640, height=420, fov_y_deg=34.0, supersample=2, shadow_samples=4, ao_samples=4)
    cp2 = look_at_pose((0.02, -0.45, 0.30), (0.0, 0.0, 0.082), device=dev).reshape(1, 7)
    pt_t = torch.from_numpy(pts).to(dev).unsqueeze(0)
    cam_gl_pt = GlPbrCamera(cfg_p, [], particle_visual=pspec, hdri=hdri, world=world, batch=1, device=dev)
    gl_pt_ms, img_gl_pt = _bench_cam(cam_gl_pt, None, cp2, None, pt_t, n_iter=20, is_gl=True)
    cam_gl_pt.close()
    cu_pt_ms = 36.3  # measured earlier in task-14786
    results['particles_175k'] = {
        'cuda_ms_per_frame': cu_pt_ms, 'gl_ms_per_frame': round(gl_pt_ms, 2),
        'gl_fps': round(1000.0 / gl_pt_ms, 1), 'speedup': round(cu_pt_ms / gl_pt_ms, 1),
    }
    print(f'  Particles 175k: frame {cu_pt_ms:.1f} -> {gl_pt_ms:.2f} ms ({1000/gl_pt_ms:.1f} FPS, {cu_pt_ms/gl_pt_ms:.1f}x)', flush=True)

    # 5. Blitted Matplotlib Strip vs cla()+draw()
    print('[Bench 5/5] Matplotlib _FastPlotStrip vs cla()+draw()...', flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 1.6), dpi=100)
    x_p = np.linspace(0, 3.6, 108)
    y_p = np.sin(x_p)
    axes[0].set_xlim(0, 3.6); axes[0].set_ylim(-1.2, 1.2); axes[0].grid(True, alpha=0.35)
    axes[1].set_xlim(0, 3.6); axes[1].set_ylim(-1.2, 1.2); axes[1].grid(True, alpha=0.35)
    l0, = axes[0].plot([], [], color='#B45309', lw=2.0, label='Dry Sand')
    l1, = axes[1].plot([], [], color='#374151', lw=2.0, label='Wet Clay')
    lg0 = axes[0].legend(loc='upper right', fontsize=8.5, frameon=False)
    lg1 = axes[1].legend(loc='upper right', fontsize=8.5, frameon=False)
    strip = _FastPlotStrip(fig, axes, (l0, l1), (lg0, lg1))
    strip.render(((x_p[:2], y_p[:2]), (x_p[:2], y_p[:2])))
    t0 = time.perf_counter()
    for k in range(30):
        idx = min(108, k + 5)
        strip.render(((x_p[:idx], y_p[:idx]), (x_p[:idx], y_p[:idx])))
    blit_ms = (time.perf_counter() - t0) * 1000.0 / 30
    strip.close()

    # Live cla()+draw() baseline on the same geometry (3 iters)
    fig_b, axes_b = plt.subplots(1, 2, figsize=(12.8, 1.6), dpi=100)
    t0 = time.perf_counter()
    for k in range(3):
        idx = min(108, k + 20)
        for ax, col, lbl in ((axes_b[0], '#B45309', 'Dry Sand'), (axes_b[1], '#374151', 'Wet Clay')):
            ax.cla()
            ax.plot(x_p[:idx], y_p[:idx], color=col, lw=2.0, label=lbl)
            ax.set_xlim(0, 3.6); ax.set_ylim(-1.2, 1.2); ax.grid(True, alpha=0.35)
            ax.legend(loc='upper right', fontsize=8.5, frameon=False)
        fig_b.canvas.draw()
        _ = np.asarray(fig_b.canvas.buffer_rgba())[..., :3].copy()
    cla_ms = (time.perf_counter() - t0) * 1000.0 / 3
    plt.close(fig_b)
    results['plot_strip'] = {
        'cla_ms_per_frame': round(cla_ms, 2), 'blit_ms_per_frame': round(blit_ms, 2),
        'speedup': round(cla_ms / blit_ms, 1),
    }
    print(f'  Plot strip: {cla_ms:.1f} -> {blit_ms:.2f} ms ({cla_ms/blit_ms:.1f}x)', flush=True)

    # Save JSON + Visual Side-by-Side Comparison PNG
    (OUT_DIR / 'gl_pbr_speedup_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    W, H = 960, 540
    hdr = 44
    canvas = Image.new('RGB', (2 * W, H + hdr), (16, 20, 28))
    dr = ImageDraw.Draw(canvas)
    _, im_cu, im_gl, c_ms, g_ms = panels[0]
    canvas.paste(Image.fromarray(im_cu), (0, hdr))
    canvas.paste(Image.fromarray(im_gl), (W, hdr))
    dr.text((16, 12), f'PA12 v2 GpuPbrCamera (CUDA): {c_ms:.1f} ms/frame | Init {init_cu_ms/1000:.2f} s (flat apron)', fill=(248, 250, 252))
    dr.text((W + 16, 12), f'PA12 v2 GlPbrCamera (GL 4.6): {g_ms:.2f} ms/frame ({c_ms/g_ms:.1f}x) | Init {init_gl_ms/1000:.2f} s (515k ring)', fill=(110, 231, 183))
    out_png = OUT_DIR / 'fig_gl_vs_cuda_pbr.png'
    canvas.save(out_png)
    if ARTIFACT_DIR.exists():
        shutil.copy2(out_png, ARTIFACT_DIR / 'fig_gl_vs_cuda_pbr.png')
    print(f'[Saved] {OUT_DIR / "gl_pbr_speedup_results.json"} & {out_png}', flush=True)


if __name__ == '__main__':
    main()
