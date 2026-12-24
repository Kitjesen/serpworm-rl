"""Native NVRTC GPU PBR renderer + interactive viewer tests (parity, analytics, shadows, CUDA graph, perf, showcase).

Run: ``pytest -v -s tests/test_gpu_pbr_renderer.py``
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA GPU required')

from flexgraph.featherstone import FeatherstoneGpuSolver  # noqa: E402
from flexgraph.featherstone.tree import (  # noqa: E402
    build_go2_rigid_quadruped_graph,
    build_rigid_humanoid_graph,
)
from flexgraph.graph import build_quadruped_flex_spine_graph, build_serpworm_graph  # noqa: E402
from flexgraph.gpu_nvrtc import FlexGraphGpuSolver  # noqa: E402
from flexgraph.render.pbr_camera_gpu import (  # noqa: E402
    PBR_PALETTE,
    GpuPbrCamera,
    LinkVisualSpec,
    PbrCameraCfg,
    build_robot_visuals_from_graph,
    depth_to_colormap,
    look_at_pose,
)
from flexgraph.sdf_world import (  # noqa: E402
    BoxObstacleSDF,
    ComposableSDFWorld,
    HeightFieldSDF,
    SphereSDF,
)
from flexgraph.sensors.bvh import GpuTriangleBVH, make_stairs_mesh  # noqa: E402
from flexgraph.sensors.raycaster import GpuDepthCamera  # noqa: E402

SHOWCASE_PATH = Path(
    os.environ.get('SERPWORM_ARTIFACT_DIR', str(ROOT / 'runs' / 'test_artifacts'))
) / 'flexgraph_native_pbr_showcase.png'
DEV = torch.device('cuda')
FLAT = lambda: ComposableSDFWorld(primitives=[HeightFieldSDF()])  # noqa: E731


def _poses(rows) -> torch.Tensor:
    return torch.tensor(rows, device=DEV, dtype=torch.float32)


def _identity_bodies(positions) -> torch.Tensor:
    pos = np.asarray(positions, dtype=np.float32)
    q = np.zeros((pos.shape[0], 4), dtype=np.float32)
    q[:, 3] = 1.0
    return torch.from_numpy(np.concatenate([pos, q], axis=-1))[None].to(DEV)


def _project(cam: GpuPbrCamera, cam_pose: torch.Tensor, pt: np.ndarray) -> tuple[float, float, float]:
    """Pixel (px, py) + planar depth of a world point (robotics axes)."""
    p = cam_pose[0].cpu().numpy().astype(np.float64)
    x, y, z, w = p[3:7]
    rm = np.array(
        [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    )
    loc = rm.T @ (np.asarray(pt, dtype=np.float64) - p[:3])
    fx, fy, cx, cy = cam.intrinsics
    return cx - fx * loc[1] / loc[0], cy - fy * loc[2] / loc[0], float(loc[0])


@pytest.fixture(scope='module')
def go2():
    g = build_go2_rigid_quadruped_graph()
    solver = FeatherstoneGpuSolver(g, FLAT(), batch=4)
    return g, solver


# ---------------------------------------------------------------------------
# Depth parity & analytic geometry
# ---------------------------------------------------------------------------
def test_depth_parity_vs_gpu_depth_camera_sdf_world():
    world = ComposableSDFWorld(primitives=[
        HeightFieldSDF(slope_x=0.04),
        BoxObstacleSDF((1.4, 0.3, 0.30), (0.25, 0.25, 0.30), mat_id=1),
        SphereSDF((0.9, -0.7, 0.45), 0.35, mat_id=2),
    ])
    W, H = 48, 32
    cfg = PbrCameraCfg(width=W, height=H, fov_y_deg=70.0, min_depth=0.02, max_depth=12.0)
    cam = GpuPbrCamera(cfg, world=world, batch=3)
    ref = GpuDepthCamera(world, width=W, height=H, fov_y_deg=70.0, min_depth=0.02, max_depth=12.0)
    eyes = [(-0.5, 0.0, 0.8), (0.1, -1.2, 1.0), (0.2, 0.9, 0.6)]
    tgts = [(1.2, 0.2, 0.3), (1.0, -0.5, 0.3), (1.2, 0.3, 0.3)]
    pose = look_at_pose(eyes, tgts)
    res = cam.render(None, pose)
    r = ref.sense(pose)
    both = r.hit_mask
    assert torch.equal(both, res.seg_id >= 0), 'hit masks differ'
    err = (res.depth - r.depth).abs().max().item()
    print(f'\n[depth parity vs GpuDepthCamera] max |dz| = {err:.3e} m over {both.sum().item()} hit px')
    assert err < 1e-3
    nrm_err = ((res.normals - r.normals).abs().amax(dim=-1) * both).max().item()
    assert nrm_err < 1e-3
    assert torch.isfinite(res.rgb).all()


def test_depth_parity_vs_gpu_depth_camera_mesh_bvh():
    verts, faces = make_stairs_mesh(num_steps=5, step_run=0.3, step_rise=0.1, width=1.6, start_x=0.8)
    mesh = GpuTriangleBVH(verts, faces, mat_ids=4, device=DEV)
    world = FLAT()
    W, H = 40, 30
    cfg = PbrCameraCfg(width=W, height=H, fov_y_deg=60.0, max_depth=10.0)
    cam = GpuPbrCamera(cfg, world=world, mesh=mesh, batch=2)
    ref = GpuDepthCamera(world, mesh, width=W, height=H, fov_y_deg=60.0, max_depth=10.0)
    pose = look_at_pose([(-0.4, -0.5, 0.7), (0.2, 0.7, 0.5)], [(1.3, 0.0, 0.3), (1.5, -0.1, 0.2)])
    res = cam.render(None, pose)
    r = ref.sense(pose)
    assert torch.equal(r.hit_mask, res.seg_id >= 0)
    err = (res.depth - r.depth).abs().max().item()
    print(f'[depth parity vs GpuDepthCamera + BVH stairs] max |dz| = {err:.3e} m')
    assert err < 1e-3
    assert (res.seg_id == 0).any()


def _center_hit(visual: LinkVisualSpec, body_pos, *, eye=(0.0, 0.0, 1.0), look=None, nbodies=2):
    cfg = PbrCameraCfg(width=33, height=33, fov_y_deg=40.0, max_depth=20.0, shadow_samples=1)
    cam = GpuPbrCamera(cfg, [visual], world=FLAT(), batch=1)
    pose = look_at_pose([eye], [look if look is not None else (eye[0] + 1.0, eye[1], eye[2])])
    res = cam.render(_identity_bodies(body_pos), pose)
    return res.depth[0, 16, 16].item(), int(res.seg_id[0, 16, 16].item()), res


def test_analytic_primitive_depths_and_segmentation():
    pos = [(0, 0, 0), (3.0, 0.0, 1.0)]
    s2 = math.sqrt(0.5)
    M = PBR_PALETTE['steel']
    cases = {
        'sphere': (LinkVisualSpec.sphere(1, (0, 0, 0), 0.25, M), 2.75),
        'capsule_side': (LinkVisualSpec.capsule(1, (0, -0.5, 0), (0, 0.5, 0), 0.2, M), 2.80),
        'capsule_axis_parallel': (LinkVisualSpec.capsule(1, (-0.5, 0, 0), (0.5, 0, 0), 0.2, M), 2.30),
        'box_rot90': (LinkVisualSpec.box(1, (0, 0, 0), (0.3, 0.4, 0.2), M, quat=(0, 0, s2, s2)), 2.60),
        'cyl_z': (LinkVisualSpec.cylinder(1, (0, 0, 0), 0.3, 0.5, M, axis='z'), 2.70),
        'cyl_x_cap': (LinkVisualSpec.cylinder(1, (0, 0, 0), 0.3, 0.5, M, axis='x'), 2.50),
    }
    for name, (vis, expect) in cases.items():
        d, seg, _ = _center_hit(vis, pos)
        print(f'[analytic {name:>22}] depth={d:.5f} expect={expect:.5f} seg={seg}')
        assert abs(d - expect) < 1e-3, name
        assert seg == 2, name
    # ribbon between two bodies (width axis along world X)
    pos_r = [(3.0, -1.0, 1.0), (3.0, 1.0, 1.0)]
    rib = LinkVisualSpec.ribbon(0, 1, (0, 0, 0), (0, 0, 0), 0.2, 0.02, M, side_axis=(1.0, 0.0, 0.0))
    d, seg, _ = _center_hit(rib, pos_r)
    print(f'[analytic {"ribbon":>22}] depth={d:.5f} expect=2.90000 seg={seg}')
    assert abs(d - 2.9) < 1e-3 and seg == 1


def test_floor_sky_and_seg_ids():
    cfg = PbrCameraCfg(width=33, height=33, fov_y_deg=60.0, max_depth=30.0)
    cam = GpuPbrCamera(cfg, world=FLAT(), batch=2)
    down = look_at_pose([(0.0, 0.0, 1.7)], [(0.0, 0.0, 0.0)], up=(1.0, 0.0, 0.0))
    up = look_at_pose([(0.0, 0.0, 1.0)], [(0.0, 0.0, 5.0)], up=(1.0, 0.0, 0.0))
    res = cam.render(None, torch.cat([down, up], dim=0))
    d_floor = res.depth[0, 16, 16].item()
    print(f'[floor analytic] depth={d_floor:.6f} expect=1.700000')
    assert abs(d_floor - 1.7) < 1e-4
    assert int(res.seg_id[0, 16, 16]) == 0
    assert torch.allclose(res.normals[0, 16, 16], torch.tensor([0.0, 0.0, 1.0], device=DEV), atol=1e-4)
    assert (res.seg_id[1] == -1).all(), 'sky must be segmented -1'
    assert torch.allclose(res.depth[1], torch.full_like(res.depth[1], 30.0))
    assert (res.normals[1] == 0).all()


def test_robot_pose_transforms_are_applied():
    cfg = PbrCameraCfg(width=33, height=33, fov_y_deg=40.0)
    vis = [LinkVisualSpec.sphere(1, (0.5, 0.0, 0.0), 0.2, PBR_PALETTE['steel'])]
    cam = GpuPbrCamera(cfg, vis, world=FLAT(), batch=1)
    eye = (0.0, 0.0, 1.0)
    pose = look_at_pose([eye], [(1.0, 0.0, 1.0)])
    s = math.sqrt(0.5)
    # body at (3, 0, 1) rotated +90 deg about Z: local +X -> world +Y, so the sphere sits at (3, 0.5, 1)
    bx = _poses([[[0, 0, 0, 0, 0, 0, 1], [3.0, 0.0, 1.0, 0, 0, s, s]]])
    res = cam.render(bx, pose)
    assert int(res.seg_id[0, 16, 16]) == -1 or int(res.seg_id[0, 16, 16]) == 0, 'sphere must have left the optical axis'
    px, py, dep = _project(cam, pose, np.array([3.0, 0.5, 1.0]))
    seg = int(res.seg_id[0, int(round(py - 0.5)), int(round(px - 0.5))])
    assert seg == 2
    assert abs(res.depth[0, int(round(py - 0.5)), int(round(px - 0.5))].item() - (dep - 0.2)) < 0.02


# ---------------------------------------------------------------------------
# Lighting
# ---------------------------------------------------------------------------
def test_shadow_contrast_lit_vs_shadowed_floor():
    cfg = PbrCameraCfg(width=128, height=128, fov_y_deg=60.0, sun_azimuth_deg=0.0, sun_elevation_deg=60.0,
                       shadow_samples=1, fog_density=0.0)
    vis = [LinkVisualSpec.sphere(0, (0, 0, 0), 0.3, PBR_PALETTE['steel'])]
    cam = GpuPbrCamera(cfg, vis, world=FLAT(), batch=1)
    bx = _poses([[[0.0, 0.0, 1.0, 0, 0, 0, 1]]])
    s = np.array([math.cos(math.radians(60.0)), 0.0, math.sin(math.radians(60.0))])
    shadow_c = np.array([0.0, 0.0, 1.0]) - s * (1.0 / s[2])
    eye = shadow_c + np.array([0.0, 0.0, 5.0])
    pose = look_at_pose([tuple(eye)], [tuple(shadow_c)], up=(1.0, 0.0, 0.0))
    on = cam.render(bx, pose).rgb.clone()
    cam.set_lighting(shadows=False)
    off = cam.render(bx, pose).rgb.clone()
    cam.set_lighting(shadows=True)
    px, py, _ = _project(cam, pose, shadow_c)
    lit_px, lit_py, _ = _project(cam, pose, shadow_c + np.array([0.0, 1.3, 0.0]))

    def patch(img, x, y):
        x, y = int(round(x - 0.5)), int(round(y - 0.5))
        return img[0, y - 2:y + 3, x - 2:x + 3].mean().item()

    shadowed, unshadowed = patch(on, px, py), patch(off, px, py)
    lit_on, lit_off = patch(on, lit_px, lit_py), patch(off, lit_px, lit_py)
    print(f'[shadow] floor in shadow: on={shadowed:.4f} off={unshadowed:.4f} ratio={shadowed / unshadowed:.3f}; '
          f'lit floor: on={lit_on:.4f} off={lit_off:.4f}')
    assert shadowed < 0.65 * unshadowed, 'shadowed floor must be markedly darker'
    assert abs(lit_on - lit_off) < 1e-6, 'unoccluded floor must be unaffected by shadow rays'
    # soft shadows: cone-jittered rays produce a smooth penumbra strictly between umbra and lit floor
    cam.set_lighting(shadow_samples=16, sun_angular_deg=4.0)
    soft = cam.render(bx, pose).rgb.clone()
    cam.set_lighting(shadow_samples=1, sun_angular_deg=1.5)
    ratio = (on.mean(-1) / off.mean(-1).clamp_min(1e-4)).clamp(0, 1)
    ratio_soft = (soft.mean(-1) / off.mean(-1).clamp_min(1e-4)).clamp(0, 1)
    umbra_r = shadowed / unshadowed
    lo, hi = umbra_r + 0.06, 0.94
    mid_hard = ((ratio > lo) & (ratio < hi)).sum().item()
    mid_soft = ((ratio_soft > lo) & (ratio_soft < hi)).sum().item()
    print(f'[shadow] penumbra pixels ({lo:.2f}..{hi:.2f}) hard={mid_hard} soft={mid_soft}')
    assert mid_soft > mid_hard + 20


def test_ambient_occlusion_darkens_contact_regions():
    cfg = PbrCameraCfg(width=96, height=96, fov_y_deg=45.0, shadows=False, fog_density=0.0, ao_samples=0)
    vis = [LinkVisualSpec.box(0, (0, 0, 0), (0.4, 0.4, 0.3), PBR_PALETTE['white_shell'])]
    cam = GpuPbrCamera(cfg, vis, world=FLAT(), batch=1)
    bx = _poses([[[0.0, 0.0, 0.3, 0, 0, 0, 1]]])
    pose = look_at_pose([(1.4, -1.4, 1.2)], [(0.2, 0.0, 0.2)])
    base = cam.render(bx, pose).rgb.clone()
    cam.cfg.ao_samples, cam.cfg.ao_radius = 12, 0.4
    cam._params = cam._make_params()
    ao = cam.render(bx, pose).rgb.clone()
    cam.cfg.ao_samples = 0
    cam._params = cam._make_params()
    assert (ao <= base + 1e-5).all(), 'AO may only darken'
    print(f'[AO] mean brightness {base.mean().item():.4f} -> {ao.mean().item():.4f}')
    assert ao.mean().item() < base.mean().item() - 1e-4


def test_pbr_output_is_finite_and_not_clipped(go2):
    g, solver = go2
    vis = build_robot_visuals_from_graph(g, tree=solver.tree)
    cam = GpuPbrCamera(PbrCameraCfg.quality(320, 180), vis, world=FLAT(), batch=1)
    pose = look_at_pose([(1.0, -0.9, 0.5)], [(0.0, 0.0, 0.2)])
    res = cam.render(solver.x[:1], pose)
    assert torch.isfinite(res.rgb).all() and torch.isfinite(res.depth).all() and torch.isfinite(res.normals).all()
    sat = (res.rgb >= 0.999).float().mean().item()
    dark = (res.rgb <= 0.001).float().mean().item()
    print(f'[exposure] saturated={sat * 100:.2f}% black={dark * 100:.2f}% mean={res.rgb.mean().item():.3f}')
    assert sat < 0.02 and dark < 0.02


# ---------------------------------------------------------------------------
# Robot integration: segmentation on a real articulated Go2
# ---------------------------------------------------------------------------
def test_go2_segmentation_matches_projected_body_positions(go2):
    g, solver = go2
    vis = build_robot_visuals_from_graph(g, tree=solver.tree)
    cam = GpuPbrCamera(PbrCameraCfg(width=320, height=240, fov_y_deg=50.0), vis, world=FLAT(), batch=1)
    pose = look_at_pose([(0.22, 1.1, 0.16)], [(0.19, 0.14, 0.06)])
    res = cam.render(solver.x[:1], pose)
    x = solver.x[0].cpu().numpy().astype(np.float64)
    names = {b.name: i for i, b in enumerate(g.bodies)}
    ids = set(int(v) for v in res.seg_id.unique().cpu().tolist())
    assert {-1, 0, names['torso'] + 1}.issubset(ids), ids
    assert ids <= set(range(-1, len(g.bodies) + 1))
    # FL foot sphere: center = calf origin + R * (0, 0, -0.213)
    calf = names['FL_calf']
    qx, qy, qz, qw = x[calf, 3:7]
    rm = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                   [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                   [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
    foot = x[calf, :3] + rm @ np.array([0.0, 0.0, -0.213])
    px, py, dep = _project(cam, pose, foot)
    ix, iy = int(px), int(py)
    seg = int(res.seg_id[0, iy, ix])
    d = res.depth[0, iy, ix].item()
    print(f'[go2 seg] FL foot px=({px:.1f},{py:.1f}) seg={seg} (calf+1={calf + 1}) depth={d:.3f} vs {dep - 0.022:.3f}')
    assert seg == calf + 1
    assert abs(d - (dep - 0.022)) < 0.01


def test_flexspine_ribbon_rows_follow_solver_state():
    g = build_quadruped_flex_spine_graph()
    solver = FeatherstoneGpuSolver(g, FLAT(), batch=1)
    vis = build_robot_visuals_from_graph(g, tree=solver.tree)
    ribbons = [v for v in vis if v.shape == 'ribbon']
    assert len(ribbons) == 2 and all(len(r.node_ids) >= 1 for r in ribbons)
    nb = len(g.bodies)
    assert all(nb <= n < solver.x.shape[1] for r in ribbons for n in r.node_ids)
    cam = GpuPbrCamera(PbrCameraCfg(width=160, height=90), vis, world=FLAT(), batch=1)
    pose = look_at_pose([(0.5, -0.6, 0.35)], [(-0.09, 0.0, 0.12)])
    res = cam.render(solver.x[:1], pose)
    assert torch.isfinite(res.rgb).all()
    rid = [int(r.body_id) + 1 for r in ribbons]
    assert any((res.seg_id == i).any() for i in rid)


def test_serpworm_and_humanoid_visual_builders():
    # SerpWorm (FlexGraphGpuSolver + stainless strips + ratchet wheels)
    gw = build_serpworm_graph(n_segments=2, elements_per_strip=8)
    wsolver = FlexGraphGpuSolver(gw, FLAT(), batch=1, dtype=torch.float32)
    wvis = build_robot_visuals_from_graph(gw)
    assert any(v.shape == 'ribbon' for v in wvis)
    wcam = GpuPbrCamera(PbrCameraCfg(width=128, height=96), wvis, world=FLAT(), batch=1)
    c = wsolver.x[0, :len(gw.bodies), :3].mean(0).cpu().tolist()
    wres = wcam.render(wsolver.x[:1], look_at_pose([(c[0] + 0.45, c[1] - 0.45, 0.25)], [(c[0], c[1], 0.10)]))
    assert torch.isfinite(wres.rgb).all() and (wres.seg_id > 0).sum().item() > 100

    # Humanoid (FeatherstoneGpuSolver + arms)
    gh = build_rigid_humanoid_graph(include_arms=True)
    hsolver = FeatherstoneGpuSolver(gh, FLAT(), batch=1)
    hvis = build_robot_visuals_from_graph(gh, tree=hsolver.tree)
    hcam = GpuPbrCamera(PbrCameraCfg(width=128, height=96), hvis, world=FLAT(), batch=1)
    hres = hcam.render(hsolver.x[:1], look_at_pose([(2.0, -1.2, 1.1)], [(0.0, 0.0, 0.8)]))
    assert torch.isfinite(hres.rgb).all() and (hres.seg_id > 0).sum().item() > 100


# ---------------------------------------------------------------------------
# CUDA graph + host sync
# ---------------------------------------------------------------------------
def test_cuda_graph_bitwise_parity_and_zero_host_sync(go2):
    g, solver = go2
    solver.reset()
    vis = build_robot_visuals_from_graph(g, tree=solver.tree)
    B = solver.batch
    cam = GpuPbrCamera(PbrCameraCfg.quality(96, 64), vis, world=FLAT(), batch=B)
    cam_pose = look_at_pose([(1.0, -0.9, 0.5)] * B, [(0.0, 0.0, 0.2)] * B)
    cam.render(solver.x, cam_pose)
    eager = [t.clone() for t in cam.result]
    graph = cam.capture_graph(solver.x, cam_pose)
    out = graph.replay()
    diffs = [(a.float() - b.float()).abs().max().item() for a, b in zip(eager, out)]
    print(f'[cuda graph] replay-vs-eager max diff (rgb, depth, normals, seg) = {diffs}')
    assert all(d == 0.0 for d in diffs)
    # mutate static inputs in place -> replay must track the eager render of the new inputs
    solver.set_root_state(pos=torch.tensor([[0.2, 0.1, 0.36]] * B, device=DEV), quat_xyzw=torch.tensor([[0, 0, 0.2588, 0.9659]] * B, device=DEV))
    cam_pose.copy_(look_at_pose([(0.8, 0.9, 0.6)] * B, [(0.2, 0.1, 0.2)] * B))
    cam.render(solver.x, cam_pose)
    eager2 = [t.clone() for t in cam.result]
    out = graph.replay()
    diffs2 = [(a.float() - b.float()).abs().max().item() for a, b in zip(eager2, out)]
    assert all(d == 0.0 for d in diffs2), diffs2
    assert max((a.float() - b.float()).abs().max().item() for a, b in zip(eager, eager2)) > 0.01, 'inputs must matter'
    # zero host sync during eager render and graph replay
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode('error')
    try:
        for _ in range(3):
            cam.render(solver.x, cam_pose)
            graph.replay()
    finally:
        torch.cuda.set_sync_debug_mode('default')
    torch.cuda.synchronize()
    print('[sync] eager render + CUDAGraph replay ran under set_sync_debug_mode("error")')
    solver.reset()


# ---------------------------------------------------------------------------
# Headless interactive viewer
# ---------------------------------------------------------------------------
def test_headless_viewer_orbit_pan_zoom_keys_and_perturbation(tmp_path):
    from flexgraph.render import FlexGraphViewer

    g = build_go2_rigid_quadruped_graph()
    world = FLAT()
    solver = FeatherstoneGpuSolver(g, world, batch=2)
    ctrl = FeatherstoneGpuSolver(g, world, batch=2)
    cfg = PbrCameraCfg.fast(256, 160)
    v = FlexGraphViewer(g, solver, world=world, cfg=cfg, width=256, height=160, headless=True,
                        target=(0.0, 0.0, 0.2), distance=1.2, steps_per_frame=4)
    frame0 = v.render_frame(overlay=False)
    assert frame0.shape == (160, 256, 3) and frame0.dtype == np.uint8
    # orbit
    yaw0 = v.yaw
    v.on_press(100, 80, 1, False)
    v.on_drag(140, 90)
    v.on_release()
    assert v.yaw != yaw0
    frame1 = v.render_frame(overlay=False)
    assert np.abs(frame1.astype(int) - frame0.astype(int)).mean() > 0.5
    # pan
    t0 = v.target.copy()
    v.on_press(100, 80, 3, False)
    v.on_drag(120, 70)
    v.on_release()
    assert np.linalg.norm(v.target - t0) > 1e-3
    # zoom
    d0 = v.distance
    v.on_scroll(2.0)
    assert v.distance < d0
    v.on_scroll(-2.0)
    assert abs(v.distance - d0) < 1e-9
    # pause / single step / reset
    v.on_key('space')
    assert v.paused
    x_before = solver.x[0, 0, :3].clone()
    v.step_frame()
    assert torch.equal(x_before, solver.x[0, 0, :3]), 'paused viewer must not advance the simulation'
    v.on_key('s')
    v.on_key('space')
    assert not v.paused
    v.on_key('r')
    assert torch.allclose(solver.x[0, 0, :3], ctrl.x[0, 0, :3], atol=1e-6)

    # Shift+click spring perturbation applied to the clicked torso
    v.target = np.array([0.0, 0.0, 0.2])
    v.render_frame(overlay=False)
    torso_pos = solver.x[0, 0, :3].cpu().numpy().astype(np.float64)
    px, py = v.project(torso_pos + np.array([0.0, 0.0, 0.03]))
    v.on_press(px, py, 1, True)
    assert v.perturb_active and v.perturb_body == 0, f'picked body {v.perturb_body}'
    direction = np.array([0.0, 1.0, 0.0])
    tp = v.last_perturb_point if v.last_perturb_point.any() else torso_pos
    tx, ty = v.project(tp + direction * 0.35)
    v.on_drag(tx, ty)
    f_dir_init = 0.0
    for step_i in range(25):
        v.step_frame()
        ctrl.step(None, steps=4)
        if step_i == 0:
            f_dir_init = float(v.last_force @ direction)
    v.on_release()
    assert not v.perturb_active
    dpos = (solver.x[0, 0, :3] - ctrl.x[0, 0, :3]).cpu().numpy().astype(np.float64)
    print(f'[perturb] initial spring force={f_dir_init:.1f} N; torso displaced by {dpos.round(3)} vs unperturbed')
    assert f_dir_init > 1.0, f'initial spring force should pull along +direction, got {f_dir_init}'
    assert float(dpos @ direction) > 0.01, 'torso must be pulled toward the spring target'
    assert abs(solver.x[1, 0, 1].item() - ctrl.x[1, 0, 1].item()) < 1e-4, 'other envs must be untouched'

    mp4 = tmp_path / 'orbit.mp4'
    v.record_mp4(str(mp4), n_frames=6, fps=10, orbit_deg_per_frame=2.0)
    assert mp4.exists() and mp4.stat().st_size > 500


# ---------------------------------------------------------------------------
# Showcase + throughput
# ---------------------------------------------------------------------------
def _to_u8(img: torch.Tensor) -> np.ndarray:
    return (img.clamp(0, 1) * 255.0 + 0.5).byte().cpu().numpy()


def render_showcase(path: Path = SHOWCASE_PATH) -> dict[str, float]:
    from PIL import Image, ImageDraw

    path.parent.mkdir(parents=True, exist_ok=True)
    stats: dict[str, float] = {}
    W, H = 640, 360
    # ---- Go2 + stairs (concrete tiles, BVH mesh)
    verts, faces = make_stairs_mesh(num_steps=6, step_run=0.32, step_rise=0.085, width=2.2, start_x=0.95)
    stairs = GpuTriangleBVH(verts, faces, mat_ids=0, device=DEV)
    world = FLAT()
    g = build_go2_rigid_quadruped_graph()
    solver = FeatherstoneGpuSolver(g, world, batch=1)
    vis = build_robot_visuals_from_graph(g, tree=solver.tree)
    cfg = PbrCameraCfg.quality(W, H, max_depth=12.0)
    cam = GpuPbrCamera(cfg, vis, world=world, mesh=stairs, batch=1)
    pose = look_at_pose([(-0.55, -1.15, 0.48)], [(0.25, 0.0, 0.2)])
    t0 = time.perf_counter()
    res = cam.render(solver.x[:1], pose)
    torch.cuda.synchronize()
    stats['go2_quality_ms'] = (time.perf_counter() - t0) * 1e3
    rgb = _to_u8(res.rgb[0])
    miss = (res.seg_id[0] < 0)
    dep = depth_to_colormap(res.depth[0], 0.5, 4.5)
    dep = torch.where(miss[..., None], torch.full_like(dep, 0.05), dep)
    depth_img = _to_u8(dep)
    nrm = res.normals[0] * 0.5 + 0.5
    nrm = torch.where(miss[..., None], torch.full_like(nrm, 0.07), nrm)
    normal_img = _to_u8(nrm)
    # ---- QuadrupedFlexSpine on grass + crushed gravel path (procedural shaders + spring-steel spine)
    gs = build_quadruped_flex_spine_graph()
    ssolver = FeatherstoneGpuSolver(gs, FLAT(), batch=1)
    sworld = ComposableSDFWorld(primitives=[
        HeightFieldSDF(mat_id=2),
        BoxObstacleSDF((0.0, 0.0, 0.004), (2.5, 0.32, 0.004), mat_id=4),
    ])
    svis = build_robot_visuals_from_graph(gs, tree=ssolver.tree)
    scam = GpuPbrCamera(PbrCameraCfg.quality(W, H, max_depth=12.0), svis, world=sworld, batch=1)
    spose = look_at_pose([(0.26, -0.46, 0.34)], [(-0.09, 0.0, 0.10)])
    sres = scam.render(ssolver.x[:1], spose)
    spine_img = _to_u8(sres.rgb[0])
    # ---- 2x2 composite
    tiles = [(rgb, 'Go2 RGB'), (depth_img, 'Go2 Depth'), (normal_img, 'Go2 Normals'), (spine_img, 'FlexSpine RGB')]
    canvas = Image.new('RGB', (2 * W, 2 * H))
    for i, (img, label) in enumerate(tiles):
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.rectangle([6, 6, 10 + 7 * len(label), 24], fill=(15, 18, 24))
        dr.text((10, 9), label, fill=(245, 245, 245))
        canvas.paste(im, ((i % 2) * W, (i // 2) * H))
    canvas.save(path)
    stats['mean_luma'] = float(res.rgb.mean().item())
    stats['saturated_frac'] = float((res.rgb >= 0.999).float().mean().item())
    return stats


def test_native_pbr_showcase_image():
    stats = render_showcase()
    print(f'[showcase] saved {SHOWCASE_PATH} ({stats})')
    assert SHOWCASE_PATH.exists() and SHOWCASE_PATH.stat().st_size > 20_000
    assert 0.2 < stats['mean_luma'] < 0.85
    assert stats['saturated_frac'] < 0.02


def _bench(cam: GpuPbrCamera, body_x, cam_pose, iters: int, graph=None) -> float:
    fn = (lambda: graph.replay()) if graph is not None else (lambda: cam.render(body_x, cam_pose))
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters


def test_live_throughput_benchmark(go2):
    g, solver = go2
    vis = build_robot_visuals_from_graph(g, tree=solver.tree)
    base = solver.x[:1].contiguous()
    lines = []
    t_start = time.perf_counter()
    for B in (128, 256):
        cam = GpuPbrCamera(PbrCameraCfg.fast(64, 64), vis, world=FLAT(), batch=B)
        bx = base.expand(B, -1, -1).contiguous()
        bx[:, 0, 0] += torch.linspace(-0.3, 0.3, B, device=DEV)
        pose = look_at_pose([(0.9, -0.8, 0.5)] * B, [(0.0, 0.0, 0.2)] * B)
        ms = _bench(cam, bx, pose, 20)
        gr = cam.capture_graph(bx, pose)
        ms_g = _bench(cam, bx, pose, 20, graph=gr)
        lines.append(f'  RL visuomotor B={B:<4d} 64x64 RGB-D: {ms:7.3f} ms/step  -> {B / ms * 1e3:12,.0f} FPS (eager) | '
                     f'{ms_g:7.3f} ms/step -> {B / ms_g * 1e3:12,.0f} FPS (CUDAGraph)')
        assert ms > 0 and math.isfinite(ms)
    pose1 = look_at_pose([(0.9, -0.8, 0.5)], [(0.0, 0.0, 0.2)])
    for name, cfg in (('fast  (1 spp, hard shadow)', PbrCameraCfg.fast(640, 360)),
                      ('quality (2x2 SSAA, soft shadow, AO)', PbrCameraCfg.quality(640, 360))):
        cam = GpuPbrCamera(cfg, vis, world=FLAT(), batch=1)
        ms = _bench(cam, base, pose1, 20)
        lines.append(f'  Interactive B=1 640x360 {name}: {ms:7.3f} ms/frame -> {1e3 / ms:8.1f} FPS')
    print('\n[benchmark RTX 5060 Laptop, NVRTC PBR RGB-D]\n' + '\n'.join(lines))
    print(f'[benchmark] wall {time.perf_counter() - t_start:.1f}s')


if __name__ == '__main__':
    print(render_showcase())
