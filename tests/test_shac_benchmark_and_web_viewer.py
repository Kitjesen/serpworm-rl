"""Tests for Phase-8 Track 4: SHAC vs. PPO Benchmark, Joint Visual-Force Diff-SysID, and Web 3D Live Viewer."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / 'src'
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA GPU required')


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    prev = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = f'{SRC_DIR}{os.pathsep}{prev}' if prev else str(SRC_DIR)
    return env


def _http_get(url: str) -> tuple[int, dict[str, str], bytes]:
    with urllib.request.urlopen(url, timeout=15.0) as resp:
        return int(resp.status), dict(resp.headers.items()), resp.read()


def _http_post_json(url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload or {}).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=data,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        return int(resp.status), json.loads(resp.read().decode('utf-8'))


@requires_cuda
def test_web_viewer_http_api_and_frame_streaming() -> None:
    """Zero-dep FlexGraphWebViewer serves HTML5 UI, live JPEG/PNG/MJPEG frames, orbit camera, and play/pause/step/reset."""
    from flexgraph.featherstone import FeatherstoneGpuSolver, build_go2_rigid_quadruped_graph
    from flexgraph.render.pbr_camera_gpu import PbrCameraCfg
    from flexgraph.render.web_viewer import FlexGraphWebViewer
    from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

    graph = build_go2_rigid_quadruped_graph()
    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    solver = FeatherstoneGpuSolver(graph, sdf, batch=1, dt=0.005, device='cuda', dtype=torch.float32)
    solver.reset()

    with FlexGraphWebViewer(
        graph=graph,
        solver=solver,
        world=sdf,
        cfg=PbrCameraCfg.fast(160, 120),
        width=160,
        height=120,
        host='127.0.0.1',
        port=0,
        paused=True,
        title='FlexGraph Test Viewer',
    ) as web:
        assert web.port > 0
        base = web.url.rstrip('/')

        # 1. HTML5 client page
        st_code, hdrs, html_bytes = _http_get(f'{base}/')
        assert st_code == 200
        assert 'text/html' in hdrs.get('Content-Type', '')
        assert b'<canvas id="viewport"' in html_bytes

        # 2. State JSON
        st_code, _, st_raw = _http_get(f'{base}/api/state')
        assert st_code == 200
        st0 = json.loads(st_raw.decode('utf-8'))
        assert st0['paused'] is True
        assert st0['step_count'] == 0
        assert st0['n_bodies'] == len(graph.bodies)
        assert np.all(np.isfinite(np.asarray(st0['bodies'], dtype=np.float64)))

        # 3. Live PNG & JPEG frame endpoints
        st_code, hdrs_png, png_bytes = _http_get(f'{base}/frame.png')
        assert st_code == 200
        assert png_bytes[:8] == b'\x89PNG\r\n\x1a\n'
        assert len(png_bytes) > 500

        st_code, hdrs_jpg, jpg_bytes = _http_get(f'{base}/frame.jpg')
        assert st_code == 200
        assert jpg_bytes[:2] == b'\xff\xd8' or jpg_bytes[:8] == b'\x89PNG\r\n\x1a\n'
        assert len(jpg_bytes) > 300

        # 4. Orbit camera POST changes camera pose & rendered image
        st_code, cam_res = _http_post_json(f'{base}/api/camera', {'d_yaw_deg': 40.0, 'zoom_factor': 0.85})
        assert st_code == 200
        assert abs(cam_res['camera']['yaw_deg'] - (st0['camera']['yaw_deg'] + 40.0)) < 1e-2
        _, _, png_after_orbit = _http_get(f'{base}/frame.png')
        assert png_after_orbit != png_bytes

        # 5. Step / Play / Bounded MJPEG stream / Pause / Reset
        st_code, st_step = _http_post_json(f'{base}/api/step', {'steps': 4})
        assert st_code == 200 and st_step['step_count'] == 4

        st_code, st_play = _http_post_json(f'{base}/api/play')
        assert st_code == 200 and st_play['paused'] is False

        st_code, hdrs_mjpg, mjpg_bytes = _http_get(f'{base}/stream.mjpg?max_frames=2')
        assert st_code == 200
        assert 'multipart/x-mixed-replace' in hdrs_mjpg.get('Content-Type', '')
        assert mjpg_bytes.count(b'--flexgraphframe') >= 2

        st_code, st_pause = _http_post_json(f'{base}/api/pause')
        assert st_code == 200 and st_pause['paused'] is True
        assert st_pause['step_count'] >= 12  # 4 + 2 frames * 4 steps/frame

        st_code, st_reset = _http_post_json(f'{base}/api/reset')
        assert st_code == 200 and st_reset['step_count'] == 0


@requires_cuda
def test_web_viewer_unified_world_direct() -> None:
    """FlexGraphWebViewer directly wraps UnifiedGpuWorld (robot + dynamic rigid object)."""
    from flexgraph.assets_zoo import load_zoo_robot
    from flexgraph.collision import BoxShape
    from flexgraph.engine import WorldBuilder
    from flexgraph.render.pbr_camera_gpu import PbrCameraCfg
    from flexgraph.render.web_viewer import FlexGraphWebViewer
    from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

    bundle = load_zoo_robot('unitree_go2')
    wb = WorldBuilder().add_robot(bundle, name='go2')
    wb.set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))
    wb.add_rigid_object(BoxShape((0.08, 0.08, 0.08)), mass=1.0, pose=(0.55, 0.0, 0.15, 0, 0, 0, 1), name='crate')
    world = wb.build(batch=1, dt=0.005, device='cuda', pgs_iters=12)
    world.reset()
    try:
        with FlexGraphWebViewer(
            unified_world=world,
            cfg=PbrCameraCfg.fast(128, 96),
            width=128,
            height=96,
            port=0,
            paused=True,
        ) as web:
            base = web.url.rstrip('/')
            _, _, st_raw = _http_get(f'{base}/api/state')
            st = json.loads(st_raw.decode('utf-8'))
            assert st['n_bodies'] >= 13
            assert st['n_objects'] == 1
            _, _, png_bytes = _http_get(f'{base}/frame.png')
            assert png_bytes[:8] == b'\x89PNG\r\n\x1a\n'
            _, st_step = _http_post_json(f'{base}/api/step', {'steps': 5})
            assert st_step['step_count'] == 5
    finally:
        world.close()


@requires_cuda
def test_cli_view_web_flag_nonblocking() -> None:
    """``python -m flexgraph view unitree_go2 --web --port 0 --web-timeout 0.6`` starts & exits cleanly."""
    res = subprocess.run(
        [
            sys.executable, '-m', 'flexgraph', 'view', 'unitree_go2',
            '--web', '--port', '0', '--fast', '--width', '128', '--height', '96',
            '--paused', '--web-timeout', '0.6',
        ],
        cwd=str(REPO_ROOT),
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert 'http://127.0.0.1:' in res.stdout


@requires_cuda
def test_shac_vs_ppo_and_joint_visual_force_sysid_quick(tmp_path: Path) -> None:
    """Verify SHAC beats PPO in sample efficiency, Joint Visual-Force SysID hits <1% err, and Fig 5 renders."""
    from scripts.bench_shac_vs_ppo import (
        plot_shac_vs_ppo_figure,
        run_joint_visual_force_sysid,
        run_shac_vs_ppo_benchmark,
    )

    shac_res = run_shac_vs_ppo_benchmark(
        seeds=(0,),
        batch=64,
        horizon=16,
        shac_iters=18,
        ppo_iters=70,
        target_err_cm=4.5,
    )
    assert shac_res['shac_summary']['all_reached_target'] is True
    assert shac_res['shac_summary']['mean_best_ee_err_cm'] < 4.5
    assert shac_res['sample_efficiency_ratio'] > 1.5

    sysid_res = run_joint_visual_force_sysid(quick=True, seed=77)
    assert sysid_res['all_below_1pct'] is True, f'Joint SysID errors exceeded 1%: {sysid_res["rel_error_pct"]}'
    for key in ('mass_scale', 'mu_scale', 'kp_scale', 'surface_albedo'):
        assert sysid_res['rel_error_pct'][key] < 1.0

    fig_paths = plot_shac_vs_ppo_figure(
        {'shac_vs_ppo': shac_res, 'joint_visual_force_sysid': sysid_res},
        out_dir=tmp_path,
    )
    svg_p = Path(fig_paths['svg'])
    png_p = Path(fig_paths['png'])
    assert svg_p.is_file() and '<svg' in svg_p.read_text(encoding='utf-8')
    assert png_p.is_file() and png_p.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
