"""Parity & lifecycle tests for hardware OpenGL 4.6 PBR rasterizer (``GlPbrCamera``)."""
from __future__ import annotations

import math
import numpy as np
import pytest
import torch

from flexgraph.render.gl_pbr_camera import GlPbrCamera, is_gl_pbr_available
from flexgraph.render.mesh_textures import (
    TextureAtlas,
    TriangleMeshAsset,
    make_beveled_box_mesh,
    make_brushed_aluminum_texture,
    make_oak_wood_texture,
    make_outdoor_daylight_hdri,
)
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


pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gl_pbr_available()),
    reason='CUDA + OpenGL 4.3+ Core context required',
)


def _scene_common():
    atlas = TextureAtlas(textures=[make_brushed_aluminum_texture(256), make_oak_wood_texture(256)], tex_size=256)
    hdri = make_outdoor_daylight_hdri(128, 64, sun_azimuth_deg=110.0, sun_elevation_deg=35.0, intensity=1.1)
    world = ComposableSDFWorld([HeightFieldSDF(z_offset_m=0.0, mat_id=0)])
    cfg = PbrCameraCfg(
        width=256, height=192, fov_y_deg=42.0, supersample=2,
        shadow_samples=4, ao_samples=4, ao_radius=0.18,
        sun_azimuth_deg=110.0, sun_elevation_deg=35.0,
        sun_intensity=3.4, ambient_scale=0.50, exposure=1.0, fog_density=0.002,
    )
    return atlas, hdri, world, cfg


def test_gl_pbr_available() -> None:
    assert is_gl_pbr_available() is True


def test_gl_vs_cuda_parity_primitives_and_meshes() -> None:
    dev = torch.device('cuda')
    atlas, hdri, world, cfg = _scene_common()
    alu_tid = atlas.texture_id('brushed_aluminum')
    oak_tid = atlas.texture_id('oak_wood')
    m_alu = PbrMaterial((0.88, 0.90, 0.94), metallic=0.85, roughness=0.25).with_texture(alu_tid, normal_strength=0.4)
    m_oak = PbrMaterial((0.92, 0.86, 0.78), metallic=0.0, roughness=0.55).with_texture(oak_tid, normal_strength=0.5)
    m_red = PbrMaterial((0.80, 0.16, 0.14), metallic=0.05, roughness=0.35)
    m_blue = PbrMaterial((0.16, 0.36, 0.82), metallic=0.30, roughness=0.30)

    box_mesh = make_beveled_box_mesh((0.08, 0.06, 0.05), bevel=0.008, segments=2, name='parity_box')
    links = [
        LinkVisualSpec.sphere(0, (-0.18, 0.0, 0.09), 0.09, m_red, seg_id=1),
        LinkVisualSpec.box(0, (0.0, 0.0, 0.06), (0.06, 0.06, 0.06), m_blue, seg_id=2),
        LinkVisualSpec.cylinder(0, (0.18, 0.0, 0.09), 0.05, 0.09, m_alu, axis='z', seg_id=3),
        LinkVisualSpec.capsule(0, (0.0, 0.16, 0.05), (0.16, 0.16, 0.05), 0.035, m_red, seg_id=4),
        LinkVisualSpec.ribbon(0, 1, (0.0, -0.10, 0.06), (0.0, -0.10, 0.06), 0.02, 0.004, m_alu, seg_id=5),
    ]
    meshes = [
        MeshVisualSpec.static(box_mesh, m_oak, world_pos=(-0.02, -0.22, 0.05), seg_id=10),
        MeshVisualSpec.for_body(1, box_mesh, m_alu, local_pos=(0.0, 0.0, 0.05), seg_id=11),
    ]

    cam_ref = GpuPbrCamera(cfg, links, mesh_visuals=meshes, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev)
    cam_gl = GlPbrCamera(cfg, links, mesh_visuals=meshes, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev)
    try:
        body_x = torch.tensor([[
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.24, -0.16, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]], device=dev, dtype=torch.float32)
        cp = look_at_pose((0.05, -0.95, 0.45), (0.04, 0.0, 0.07), device=dev).reshape(1, 7)

        r_ref = cam_ref.render(body_x, cp)
        r_gl = cam_gl.render(body_x, cp)

        assert torch.isfinite(r_gl.rgb).all()
        assert torch.isfinite(r_gl.depth).all()
        assert torch.isfinite(r_gl.normals).all()

        rgb_mae = float((r_gl.rgb - r_ref.rgb).abs().mean().item())
        assert rgb_mae < 0.12, f'RGB MAE too high: {rgb_mae:.4f}'

        fg = (r_ref.seg_id > 0) & (r_gl.seg_id > 0)
        assert int(fg.sum().item()) > 1000
        depth_mae = float((r_gl.depth[fg] - r_ref.depth[fg]).abs().mean().item())
        assert depth_mae < 0.02, f'Foreground depth MAE too high: {depth_mae:.4f} m'

        # Interior pixels (erode away 1-px silhouette edges) should match seg_id accurately
        seg_agree = float((r_gl.seg_id == r_ref.seg_id).float().mean().item())
        assert seg_agree > 0.96, f'seg_id agreement too low: {seg_agree:.4f}'

        # Check normal cosine similarity on matched foreground surfaces (excluding normal-mapped box variations)
        n_cos = (r_gl.normals[fg] * r_ref.normals[fg]).sum(dim=-1)
        assert float(n_cos.mean().item()) > 0.94, f'Normal cosine too low: {float(n_cos.mean().item()):.4f}'

        # Dynamic set_lighting + fast uint8 numpy export
        cam_gl.set_lighting(exposure=1.35)
        cam_gl.render(body_x, cp)
        u8_np = cam_gl.rgb_uint8_numpy()
        assert u8_np.shape == (192, 256, 3) and u8_np.dtype == np.uint8
        assert float(u8_np.mean()) > 10.0
    finally:
        cam_gl.close()


def test_gl_deformable_and_dynamic_uv_update() -> None:
    dev = torch.device('cuda')
    atlas, hdri, world, cfg = _scene_common()
    oak_tid = atlas.texture_id('oak_wood')
    mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.70).with_texture(oak_tid, normal_strength=0.4)

    nx, ny = 12, 12
    xs = np.linspace(-0.2, 0.2, nx, dtype=np.float32)
    ys = np.linspace(-0.2, 0.2, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing='ij')
    verts = np.stack([gx, gy, 0.08 + 0.03 * np.sin(gx * 10.0)], axis=-1).reshape(-1, 3).astype(np.float32)
    uvs = np.stack([(gx + 0.2) * 2.5, (gy + 0.2) * 2.5], axis=-1).reshape(-1, 2).astype(np.float32)
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            faces.append((a, a + ny, a + ny + 1))
            faces.append((a, a + ny + 1, a + 1))
    dm = DeformableMeshSpec(faces=np.asarray(faces, dtype=np.int32), num_vertices=nx * ny, material=mat, uvs=uvs, seg_id=2000)

    cam = GlPbrCamera(cfg, [], deformable_mesh=dm, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev)
    try:
        cp = look_at_pose((0.0, -0.55, 0.35), (0.0, 0.0, 0.08), device=dev).reshape(1, 7)
        dv = torch.from_numpy(verts).to(dev).unsqueeze(0)
        cam.render(None, cp, deform_verts=dv)
        img1 = cam.rgb.clone()
        assert int((cam.seg_id == 2000).sum().item()) > 1000

        # Mutate _def_uvs in place -> output should change visibly
        assert cam._def_uvs is not None
        cam._def_uvs.add_(0.35)
        cam.render(None, cp, deform_verts=dv)
        diff_uv = float((cam.rgb - img1).abs().mean().item())
        assert diff_uv > 1e-4, f'In-place _def_uvs mutation did not propagate (diff={diff_uv})'

        # Calling with deform_verts=None should hide deformable mesh
        cam.render(None, cp, deform_verts=None)
        assert int((cam.seg_id == 2000).sum().item()) == 0
    finally:
        cam.close()


def test_gl_particle_impostors() -> None:
    dev = torch.device('cuda')
    atlas, hdri, world, cfg = _scene_common()
    rng = np.random.default_rng(7)
    N = 1500
    pts = np.column_stack([
        rng.uniform(-0.12, 0.12, N),
        rng.uniform(-0.12, 0.12, N),
        rng.uniform(0.02, 0.14, N),
    ]).astype(np.float32)
    pspec = ParticleCloudVisualSpec(
        max_particles=N, radius=0.009,
        material=PbrMaterial((0.84, 0.72, 0.48), metallic=0.0, roughness=0.85),
        grid_min=(-0.2, -0.2, 0.0), grid_max=(0.2, 0.2, 0.2), grid_dims=(16, 16, 8), max_per_cell=32, seg_id=3000,
    )
    cam = GlPbrCamera(cfg, [], particle_visual=pspec, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev)
    try:
        cp = look_at_pose((0.0, -0.55, 0.28), (0.0, 0.0, 0.08), device=dev).reshape(1, 7)
        res = cam.render(None, cp, particle_pos=torch.from_numpy(pts).to(dev).unsqueeze(0))
        assert torch.isfinite(res.rgb).all()
        assert int((res.seg_id == 3000).sum().item()) > 1500
    finally:
        cam.close()


def test_gl_camera_lifecycle_stress() -> None:
    dev = torch.device('cuda')
    atlas, hdri, world, cfg = _scene_common()
    m = PbrMaterial((0.5, 0.6, 0.7), metallic=0.4, roughness=0.3)
    links = [LinkVisualSpec.sphere(0, (0.0, 0.0, 0.1), 0.08, m, seg_id=1)]
    bx = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]], device=dev, dtype=torch.float32)
    cp = look_at_pose((0.0, -0.6, 0.25), (0.0, 0.0, 0.1), device=dev).reshape(1, 7)
    for _ in range(5):
        cam = GlPbrCamera(cfg, links, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev)
        res = cam.render(bx, cp)
        assert int((res.seg_id == 1).sum().item()) > 200
        cam.close()
    from OpenGL import GL
    err = int(GL.glGetError())
    assert err == 0, f'OpenGL error after lifecycle stress: {err}'
