"""Tests for Phase-5 Track 4: Declarative ``scene_io``, Unified ``flexgraph`` CLI, Packaging & Lazy Exports."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
from typing import Any

import numpy as np
import pytest
import torch

from flexgraph.scene_io import (
    PRESET_SCENES,
    SCENE_SCHEMA_VERSION,
    CameraSceneCfg,
    ContinuumSceneCfg,
    RigidObjectPlacementCfg,
    RobotPlacementCfg,
    SceneConfig,
    SceneValidationError,
    TerrainSceneCfg,
    build_world_from_scene,
    list_preset_scenes,
    load_scene,
    make_preset_scene,
    save_scene,
    scene_from_dict,
    scene_to_dict,
    validate_scene_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / 'src'
GO2_CKPT = REPO_ROOT / 'runs' / 'go2_fast' / 'go2_fast_policy.pt'

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA GPU required')


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    prev = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = f'{SRC_DIR}{os.pathsep}{prev}' if prev else str(SRC_DIR)
    return env


def _run_cli(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, '-m', 'flexgraph', *args],
        cwd=str(REPO_ROOT),
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=check,
    )


# ---------------------------------------------------------------------------
# 1. SceneConfig JSON / YAML Roundtrip & Strict Schema Validation
# ---------------------------------------------------------------------------
def test_scene_config_json_and_yaml_roundtrip(tmp_path: Path) -> None:
    cfg = SceneConfig(
        name='custom_multiphysics',
        description='Full custom multi-physics scene roundtrip test',
        dt=0.004,
        substeps=2,
        gravity=(0.0, 0.0, -9.81),
        pgs_iters=14,
        robots=[
            RobotPlacementCfg(
                name='go2_a',
                source='zoo',
                asset='unitree_go2',
                position=(0.1, -0.2, 0.35),
                quat_xyzw=(0.0, 0.0, 0.0, 1.0),
                use_equalities=False,
                self_collision=True,
                self_collision_pairs=[(2, 5), (3, 6)],
                use_brushless_actuators=True,
                actuator_cfg={'kp': 28.0, 'kd': 0.7},
                joint_targets={'FL_thigh_joint': 0.8},
            )
        ],
        rigid_objects=[
            RigidObjectPlacementCfg(
                name='box_a',
                shape='box',
                half_extents=(0.05, 0.06, 0.07),
                mass=0.75,
                position=(0.5, 0.1, 0.2),
                mu=0.65,
                restitution=0.15,
                color=(0.9, 0.4, 0.1),
            ),
            RigidObjectPlacementCfg(
                name='hull_b',
                shape='convex_hull',
                hull_points=[
                    (0.0, 0.0, 0.0),
                    (0.1, 0.0, 0.0),
                    (0.0, 0.1, 0.0),
                    (0.0, 0.0, 0.1),
                ],
                mass=0.4,
                position=(-0.3, 0.2, 0.15),
                mu=0.5,
                restitution=0.05,
            ),
        ],
        terrain=TerrainSceneCfg(
            kind='stairs_bvh',
            z_offset=0.0,
            stair_start_x=0.8,
            stair_num_steps=4,
            use_bvh=True,
            extra_boxes=[{'center': [1.5, 0.0, 0.1], 'half_extents': [0.2, 0.3, 0.1], 'mat_id': 1}],
        ),
        continuum=[
            ContinuumSceneCfg(
                kind='sph',
                name='pool',
                x_range=(-0.3, 0.3),
                y_range=(-0.2, 0.2),
                z_range=(0.02, 0.12),
                spacing=0.05,
                density=1000.0,
                substeps=4,
            ),
            ContinuumSceneCfg(
                kind='soft_tet',
                name='squishy_pad',
                tet_divs=(2, 2, 2),
                tet_center=(0.3, 0.3, 0.08),
                tet_size=(0.10, 0.10, 0.08),
                youngs_modulus=4.0e4,
                poisson_ratio=0.35,
            ),
        ],
        camera=CameraSceneCfg(
            enabled=True,
            width=320,
            height=180,
            fov_y_deg=50.0,
            eye=(1.4, -1.2, 0.8),
            target=(0.1, 0.0, 0.25),
            mode='quality',
        ),
        metadata={'author': 'unit_test', 'tags': ['phase5', 'scene_io']},
    )

    json_path = tmp_path / 'scene.json'
    save_scene(cfg, json_path)
    loaded_json = load_scene(json_path)
    assert loaded_json == validate_scene_config(cfg)
    assert loaded_json.version == SCENE_SCHEMA_VERSION
    assert loaded_json.robots[0].self_collision_pairs == [(2, 5), (3, 6)]
    assert loaded_json.rigid_objects[1].shape == 'convex_hull'
    assert loaded_json.continuum[1].tet_divs == (2, 2, 2)

    yaml = pytest.importorskip('yaml')
    assert yaml is not None
    yaml_path = tmp_path / 'scene.yaml'
    save_scene(cfg, yaml_path)
    loaded_yaml = load_scene(yaml_path)
    assert loaded_yaml == loaded_json


@pytest.mark.parametrize('preset_name', PRESET_SCENES)
def test_preset_scenes_json_roundtrip(preset_name: str, tmp_path: Path) -> None:
    assert preset_name in list_preset_scenes()
    cfg = make_preset_scene(preset_name)
    out_file = tmp_path / f'{preset_name}.json'
    save_scene(cfg, out_file)
    reloaded = load_scene(out_file)
    assert reloaded == cfg
    assert reloaded.version == SCENE_SCHEMA_VERSION
    assert len(reloaded.robots) >= 1


def test_scene_schema_validation_rejects_invalid_inputs(tmp_path: Path) -> None:
    base = scene_to_dict(make_preset_scene('fourbar_flat'))

    # 1. Missing version
    d = dict(base)
    d.pop('version')
    with pytest.raises(SceneValidationError, match='version'):
        scene_from_dict(d)

    # 2. Wrong version
    d = dict(base, version='flexgraph_scene_v999')
    with pytest.raises(SceneValidationError, match='version'):
        scene_from_dict(d)

    # 3. Unknown top-level key
    d = dict(base, unknown_extra_key=123)
    with pytest.raises(SceneValidationError, match='unknown schema field'):
        scene_from_dict(d)

    # 4. Unknown nested key
    d = json.loads(json.dumps(base))
    d['terrain']['nonexistent_terrain_opt'] = True
    with pytest.raises(SceneValidationError, match='unknown schema field'):
        scene_from_dict(d)

    # 5. Non-positive dt & NaN
    with pytest.raises(SceneValidationError, match='dt'):
        scene_from_dict(dict(base, dt=0.0))
    with pytest.raises(SceneValidationError, match='dt'):
        scene_from_dict(dict(base, dt=float('nan')))

    # 6. Invalid robot source & zero-norm quaternion
    d = json.loads(json.dumps(base))
    d['robots'][0]['source'] = 'invalid_source'
    with pytest.raises(SceneValidationError, match='source'):
        scene_from_dict(d)

    d = json.loads(json.dumps(base))
    d['robots'][0]['quat_xyzw'] = [0.0, 0.0, 0.0, 0.0]
    with pytest.raises(SceneValidationError, match='quaternion'):
        scene_from_dict(d)

    # 7. Invalid object shape, negative mass, convex_hull < 4 pts
    d = json.loads(json.dumps(base))
    d['rigid_objects'] = [{'name': 'bad', 'shape': 'torus'}]
    with pytest.raises(SceneValidationError, match='shape'):
        scene_from_dict(d)

    d = json.loads(json.dumps(base))
    d['rigid_objects'] = [{'name': 'bad', 'shape': 'box', 'mass': -1.0}]
    with pytest.raises(SceneValidationError, match='mass'):
        scene_from_dict(d)

    d = json.loads(json.dumps(base))
    d['rigid_objects'] = [{'name': 'bad', 'shape': 'convex_hull', 'hull_points': [[0, 0, 0], [1, 0, 0]]}]
    with pytest.raises(SceneValidationError, match='convex_hull'):
        scene_from_dict(d)

    # 8. Invalid terrain / mesh_bvh without mesh_path / inverted continuum range
    d = json.loads(json.dumps(base))
    d['terrain'] = {'kind': 'lava_world'}
    with pytest.raises(SceneValidationError, match='terrain.kind'):
        scene_from_dict(d)

    d = json.loads(json.dumps(base))
    d['terrain'] = {'kind': 'mesh_bvh', 'mesh_path': ''}
    with pytest.raises(SceneValidationError, match='mesh_path'):
        scene_from_dict(d)

    d = json.loads(json.dumps(base))
    d['continuum'] = [{'kind': 'sph', 'x_range': [0.5, -0.5]}]
    with pytest.raises(SceneValidationError, match='x_range'):
        scene_from_dict(d)

    # 9. Invalid camera fov / mode
    d = json.loads(json.dumps(base))
    d['camera'] = {'enabled': True, 'fov_y_deg': 200.0}
    with pytest.raises(SceneValidationError, match='fov_y_deg'):
        scene_from_dict(d)

    # 10. Corrupt JSON file
    bad_json = tmp_path / 'corrupt.json'
    bad_json.write_text('{not valid json', encoding='utf-8')
    with pytest.raises(SceneValidationError, match='Invalid JSON'):
        load_scene(bad_json)


# ---------------------------------------------------------------------------
# 2. Live GPU UnifiedGpuWorld Construction & Stepping from Preset Scenes
# ---------------------------------------------------------------------------
def _assert_world_finite(world: Any, label: str) -> None:
    """Assert every tensor attribute on UnifiedGpuWorld / its state & continuum is finite (0 NaNs)."""
    tensors_checked = 0
    for attr in ('q', 'qd', 'x', 'v', 'obj_pos', 'obj_quat', 'obj_vel', 'obj_linvel', 'obj_angvel'):
        val = getattr(world, attr, None)
        if isinstance(val, torch.Tensor) and val.numel() > 0:
            assert torch.isfinite(val).all().item(), f'{label}: non-finite values in world.{attr}'
            tensors_checked += 1

    st = world.state() if callable(getattr(world, 'state', None)) else getattr(world, 'state', None)
    if st is not None:
        for attr in dir(st):
            if attr.startswith('_'):
                continue
            val = getattr(st, attr, None)
            if isinstance(val, torch.Tensor) and val.numel() > 0:
                assert torch.isfinite(val).all().item(), f'{label}: non-finite values in state.{attr}'
                tensors_checked += 1

    for c in getattr(world, 'continuum_solvers', getattr(world, 'continuum', ())):
        for attr in ('x', 'v'):
            val = getattr(c, attr, None)
            if isinstance(val, torch.Tensor) and val.numel() > 0:
                assert torch.isfinite(val).all().item(), f'{label}: non-finite continuum.{attr}'
                tensors_checked += 1

    assert tensors_checked > 0, f'{label}: no state tensors found on UnifiedGpuWorld'


@requires_cuda
@pytest.mark.parametrize('preset_name', PRESET_SCENES)
def test_preset_scenes_build_and_step_unified_world_on_gpu(preset_name: str, tmp_path: Path) -> None:
    from flexgraph.engine import UnifiedGpuWorld

    # Roundtrip through JSON file and build directly from the file path
    json_path = tmp_path / f'{preset_name}.json'
    save_scene(make_preset_scene(preset_name), json_path)

    world = build_world_from_scene(json_path, batch=2, device='cuda')
    assert isinstance(world, UnifiedGpuWorld)
    world.reset()

    for _ in range(5):
        world.step(steps=2)
    torch.cuda.synchronize()
    assert world.check_finite(), f'{preset_name}: UnifiedGpuWorld reported non-finite state'
    _assert_world_finite(world, preset_name)

    # Verify attached GpuPbrCamera renders live finite RGB+Depth on go2_stairs_box (robot + free box + BVH stairs)
    if preset_name == 'go2_stairs_box':
        assert hasattr(world, 'camera') and world.camera is not None
        res = world.render_camera()
        assert torch.isfinite(res.rgb).all().item()
        assert torch.isfinite(res.depth).all().item()
        assert res.rgb.shape == (2, 90, 160, 3)
        assert float(res.rgb.std().item()) > 0.02

    world.close()


# ---------------------------------------------------------------------------
# 3. Unified CLI Subcommands (`python -m flexgraph ...`)
# ---------------------------------------------------------------------------
def test_cli_list_human_and_json() -> None:
    r_txt = _run_cli('list')
    for name in ('unitree_go2', 'unitree_g1', 'franka_panda', 'allegro_hand', 'fourbar_quadruped', 'serpworm_v9'):
        assert name in r_txt.stdout
    for backend in ('NVRTC', 'Featherstone', 'Collision', 'PBR', 'SPH', 'Rust Deploy'):
        assert backend in r_txt.stdout

    r_json = _run_cli('list', '--json')
    payload = json.loads(r_json.stdout)
    assert len(payload['zoo_robots']) == 6
    assert len(payload['archetypes']) >= 10
    assert set(payload['preset_scenes']) == set(PRESET_SCENES)
    assert payload['backends']['NVRTC'] is True
    assert payload['backends']['Featherstone'] is True
    assert payload['backends']['PBR'] is True


def test_cli_info_robots_and_scene_file(tmp_path: Path) -> None:
    from flexgraph.cli import collect_robot_info

    # Subprocess checks matching CLI invocations
    r_go2 = _run_cli('info', 'unitree_go2', '--json')
    go2 = json.loads(r_go2.stdout)
    assert go2['bodies'] == 13
    assert go2['joints'] == 12
    assert go2['dofs_q'] == 19 and go2['dofs_v'] == 18
    assert go2['constraints'] == 0
    assert go2['colliders'] == 13
    assert go2['total_mass_kg'] > 10.0

    r_franka_txt = _run_cli('info', 'franka_panda')
    assert 'Bodies:' in r_franka_txt.stdout
    assert 'Constraints:' in r_franka_txt.stdout
    assert 'mimic:1' in r_franka_txt.stdout
    assert 'Recommended Solver:' in r_franka_txt.stdout

    # In-process checks for additional Zoo robots and scene file introspection
    franka = collect_robot_info('franka_panda')
    assert franka['bodies'] == 11
    assert franka['joints'] == 10
    assert franka['dofs_q'] == 9 and franka['dofs_v'] == 9
    assert franka['constraints'] == 1
    assert franka['constraint_breakdown'].get('mimic') == 1

    fb = collect_robot_info('fourbar_quadruped')
    assert fb['constraints'] == 4
    assert fb['constraint_breakdown'].get('connect') == 4

    sw = collect_robot_info('serpworm_v9')
    assert sw['bodies'] == 10
    assert sw['beams'] == 40
    assert sw['recommended_solver'].startswith('FlexGraphGpuSolver')

    scene_file = tmp_path / 'go2_stairs_box.json'
    save_scene(make_preset_scene('go2_stairs_box'), scene_file)
    sc_info = collect_robot_info(str(scene_file))
    assert sc_info['kind'] == 'scene'
    assert sc_info['version'] == SCENE_SCHEMA_VERSION
    assert sc_info['recommended_solver'] == 'UnifiedGpuWorld'


@requires_cuda
def test_cli_view_headless_png_zero_mujoco(tmp_path: Path) -> None:
    from PIL import Image

    out_png = tmp_path / 'go2_preview.png'
    r = _run_cli(
        'view', 'unitree_go2',
        '--terrain', 'stairs',
        '--headless',
        '--out', str(out_png),
        '--width', '640',
        '--height', '360',
    )
    assert out_png.is_file()
    assert '640x360' in r.stdout

    img = np.asarray(Image.open(out_png))
    assert img.shape == (360, 640, 3)
    assert img.dtype == np.uint8
    assert float(img.std()) > 10.0, 'Rendered PBR image appears blank/constant'

    # Prove `view` runs with ZERO MuJoCo import
    probe = (
        f"import sys; sys.path.insert(0, {str(SRC_DIR)!r}); "
        "from flexgraph.cli import main; "
        f"rc = main(['view', 'unitree_go2', '--headless', '--out', {str(tmp_path / 'nomj.png')!r}, '--width', '160', '--height', '90']); "
        "assert rc == 0; "
        "assert 'mujoco' not in sys.modules, 'view must not import mujoco!'; "
        "print('ZERO_MUJOCO_OK')"
    )
    res = subprocess.run([sys.executable, '-c', probe], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    assert 'ZERO_MUJOCO_OK' in res.stdout


@requires_cuda
def test_cli_train_go2_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / 'go2_smoke_run'
    r = _run_cli(
        'train', 'unitree_go2',
        '--envs', '16',
        '--iters', '1',
        '--horizon', '8',
        '--no-cuda-graph',
        '--out', str(out_dir),
    )
    assert 'Saved FastGpuPPO checkpoint' in r.stdout
    assert (out_dir / 'go2_fast_policy.pt').is_file()
    assert (out_dir / 'train_summary.json').is_file()


def test_cli_export_rust_and_sim2sim_mujoco(tmp_path: Path) -> None:
    if not GO2_CKPT.is_file():
        pytest.skip(f'Missing trained Go2 checkpoint at {GO2_CKPT}')

    out_swb = tmp_path / 'go2_exported.swb'
    r_exp = _run_cli('export-rust', str(GO2_CKPT), '--out', str(out_swb))
    assert out_swb.is_file()
    assert out_swb.stat().st_size < GO2_CKPT.stat().st_size
    assert 'Exported fast_ppo' in r_exp.stdout
    assert 'Parity check' in r_exp.stdout

    # Run independent MuJoCo 3.5.0 Sim2Sim for BOTH PyTorch .pt AND pure-Rust .swb
    pytest.importorskip('mujoco')
    res_json = tmp_path / 'sim2sim_res.json'
    r_sim = _run_cli(
        'sim2sim', str(GO2_CKPT),
        '--robot', 'unitree_go2',
        '--seconds', '2.0',
        '--rust-swb', str(out_swb),
        '--out-json', str(res_json),
    )
    assert '[PyTorch MuJoCo Sim2Sim]' in r_sim.stdout
    assert '[Pure-Rust MuJoCo Sim2Sim]' in r_sim.stdout
    assert '[Parity PyTorch vs Pure-Rust]' in r_sim.stdout

    data = json.loads(res_json.read_text(encoding='utf-8'))
    assert data['pytorch']['falls'] == 0
    assert data['rust']['falls'] == 0
    assert data['pytorch']['mean_vx'] > 0.5
    assert data['rust']['mean_vx'] > 0.5
    assert data['parity']['mean_vx_diff'] < 1e-3


@requires_cuda
def test_cli_bench_quick() -> None:
    r = _run_cli('bench', '--suite', 'quick')
    out = r.stdout
    assert '| Suite | Workload | Throughput | Latency | Status |' in out
    for suite in ('featherstone', 'collision', 'render', 'fluid', 'rust'):
        assert f'| {suite} |' in out
    assert '| OK |' in out


# ---------------------------------------------------------------------------
# 4. Packaging (`pyproject.toml`) & Top-Level Lazy Export Hygiene
# ---------------------------------------------------------------------------
def test_pyproject_flexgraph_console_script_entrypoint() -> None:
    pyproject_path = REPO_ROOT / 'pyproject.toml'
    data = tomllib.loads(pyproject_path.read_text(encoding='utf-8'))
    scripts = data['project']['scripts']
    assert scripts['flexgraph'] == 'flexgraph.cli:main'
    # Verify existing serpworm entrypoints were not disturbed
    for legacy in ('serpworm-pipeline', 'serpworm-train', 'serpworm-train-flexgraph'):
        assert legacy in scripts


def test_top_level_lazy_exports_and_zero_eager_subpackages() -> None:
    probe = r"""
import sys
sys.path.insert(0, %r)
import flexgraph

lazy_subs = (
    'flexgraph.actuators',
    'flexgraph.assets_zoo',
    'flexgraph.cli',
    'flexgraph.collision',
    'flexgraph.continuum',
    'flexgraph.deploy_rust',
    'flexgraph.engine',
    'flexgraph.featherstone',
    'flexgraph.lab',
    'flexgraph.render',
    'flexgraph.scene_io',
    'flexgraph.sensors',
    'flexgraph.warp',
)
eager = [m for m in lazy_subs if m in sys.modules]
assert eager == [], f'Eager-loaded lazy subpackages on import flexgraph: {eager}'

# Every single symbol listed in flexgraph.__all__ must resolve cleanly!
resolved = 0
for sym in flexgraph.__all__:
    val = getattr(flexgraph, sym)
    assert val is not None, f'flexgraph.{sym} resolved to None'
    resolved += 1

# Explicitly check key Phase-5 exports
for sym in (
    'engine', 'scene_io', 'cli', 'deploy_rust',
    'UnifiedGpuWorld', 'WorldBuilder', 'UnifiedWorldState', 'RigidObjectSpec',
    'DiffGpuPbrCamera', 'TorqueSysIdOptimizer', 'MultiModalObservation',
    'SceneConfig', 'load_scene', 'save_scene', 'build_world_from_scene',
    'export_fast_ppo_to_swb', 'RustMlpPolicyRuntime',
):
    assert sym in flexgraph.__all__, f'Phase-5 export {sym} missing from __all__'
    assert getattr(flexgraph, sym) is not None

print(f'ALL_EXPORTS_OK count={resolved} eager={eager}')
""" % (str(SRC_DIR),)
    res = subprocess.run([sys.executable, '-c', probe], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    assert 'ALL_EXPORTS_OK' in res.stdout
    assert 'eager=[]' in res.stdout
