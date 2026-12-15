"""Tests for Phase-7 Track 4: Built-In 3D Scene Library, CLI scenes/tasks, Lazy Exports, Section D & README Audit."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys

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


@pytest.mark.parametrize('scene_name', ('workbench', 'indoor_apartment', 'outdoor_obstacle_course'))
def test_procedural_scene_geometry_and_usda_export(scene_name: str, tmp_path: Path) -> None:
    """Every built-in procedural 3D scene generates valid watertight meshes, clutter, and standard .usda."""
    from flexgraph.assets_zoo.scenes import build_scene

    sc = build_scene(scene_name)
    assert sc.name == scene_name
    assert len(sc.static_parts) >= 5
    assert len(sc.dynamic_objects) >= 5
    assert len(sc.lights) >= 1
    assert len(sc.cameras) >= 2
    assert len(sc.recommended_robots) >= 2

    verts, faces, mat_ids = sc.merged_static_mesh()
    assert verts.ndim == 2 and verts.shape[1] == 3 and verts.shape[0] >= 48
    assert faces.ndim == 2 and faces.shape[1] == 3 and faces.shape[0] >= 100
    assert mat_ids.shape == (faces.shape[0],)
    assert np.all(np.isfinite(verts))
    assert int(faces.min()) >= 0 and int(faces.max()) < int(verts.shape[0])

    # Export to OpenUSD ASCII (.usda)
    usda_path = tmp_path / f'{scene_name}.usda'
    out = sc.export_usda(usda_path)
    assert out.is_file()
    txt = out.read_text(encoding='utf-8')
    assert '#usda 1.0' in txt
    assert 'UsdPhysicsCollisionAPI' in txt
    assert 'UsdPhysicsRigidBodyAPI' in txt
    assert 'UsdPreviewSurface' in txt

    # If Track 3 OpenUSD importer is available, verify round-trip parse!
    try:
        from flexgraph.assets_zoo import usd_importer  # type: ignore[attr-defined]

        if hasattr(usd_importer, 'load_usda_scene'):
            parsed = usd_importer.load_usda_scene(out)
            assert parsed is not None
    except ImportError:
        pass


@requires_cuda
@pytest.mark.parametrize('scene_name', ('workbench', 'indoor_apartment', 'outdoor_obstacle_course'))
def test_procedural_scenes_build_and_step_unified_world_on_gpu(scene_name: str) -> None:
    """All 3 built-in procedural 3D scenes build and step cleanly in UnifiedGpuWorld with 0 NaNs."""
    from flexgraph.assets_zoo.scenes import build_scene

    sc = build_scene(scene_name)
    world = sc.build_world(batch=2, dt=0.005, device='cuda', pgs_iters=16)
    try:
        world.reset()
        world.step(steps=20)
        torch.cuda.synchronize()
        assert world.check_finite(), f'Non-finite state in procedural scene {scene_name}'
        assert world.n_objects == len(sc.dynamic_objects)
        # Dynamic objects should remain bounded (no explosion / floor escape)
        z_vals = world.obj_x[0, :, 2].detach().cpu().numpy()
        assert np.all(z_vals > -0.25) and np.all(z_vals < 4.0), f'Unexpected object heights in {scene_name}: {z_vals}'
    finally:
        world.close()


def test_cli_scenes_and_tasks_subcommands(tmp_path: Path) -> None:
    """Verify ``python -m flexgraph scenes`` and ``python -m flexgraph tasks`` CLI subcommands."""
    # 1. scenes list (text + JSON)
    r_sc = subprocess.run(
        [sys.executable, '-m', 'flexgraph', 'scenes', '--json'],
        cwd=str(REPO_ROOT), env=_cli_env(), capture_output=True, text=True, check=True,
    )
    sc_data = json.loads(r_sc.stdout)
    names = {s['name'] for s in sc_data['procedural_scenes']}
    assert {'workbench', 'indoor_apartment', 'outdoor_obstacle_course'}.issubset(names)

    # 2. scenes --info + --export-usda
    usda_out = tmp_path / 'wb.usda'
    r_info = subprocess.run(
        [sys.executable, '-m', 'flexgraph', 'scenes', '--info', 'workbench', '--export-usda', str(usda_out), '--json'],
        cwd=str(REPO_ROOT), env=_cli_env(), capture_output=True, text=True, check=True,
    )
    info_data = json.loads(r_info.stdout)
    assert info_data['name'] == 'workbench'
    assert usda_out.is_file() and '#usda 1.0' in usda_out.read_text(encoding='utf-8')

    # 3. tasks list (text + JSON)
    r_tk = subprocess.run(
        [sys.executable, '-m', 'flexgraph', 'tasks', '--json'],
        cwd=str(REPO_ROOT), env=_cli_env(), capture_output=True, text=True, check=True,
    )
    tk_data = json.loads(r_tk.stdout)
    assert isinstance(tk_data['tasks'], list) and len(tk_data['tasks']) >= 4


def test_phase7_lazy_exports_zero_eager_subpackages() -> None:
    """Subprocess ``import flexgraph`` must keep ALL lazy subpackages unloaded and resolve every __all__ symbol."""
    code = (
        'import json, sys, flexgraph\n'
        'lazy = ("actuators","assets_zoo","cli","collision","continuum","deploy_rust",'
        '"engine","featherstone","lab","render","rust_core","scene_io","sensors","warp")\n'
        'eager = [s for s in lazy if f"flexgraph.{s}" in sys.modules]\n'
        'for mod in ("serpworm.rl.codesign", "serpworm.physics.rom_diff_gpu"):\n'
        '    if mod in sys.modules: eager.append(mod)\n'
        'missing = []\n'
        'for sym in flexgraph.__all__:\n'
        '    try:\n'
        '        val = getattr(flexgraph, sym)\n'
        '        if val is None: missing.append(sym)\n'
        '    except Exception as exc:\n'
        '        missing.append(f"{sym}:{type(exc).__name__}")\n'
        'print(json.dumps({"eager": eager, "total": len(flexgraph.__all__), "missing": missing}))\n'
    )
    res = subprocess.run(
        [sys.executable, '-c', code],
        cwd=str(REPO_ROOT), env=_cli_env(), capture_output=True, text=True, check=True,
    )
    out = json.loads(res.stdout.strip().splitlines()[-1])
    assert out['eager'] == [], f'Lazy subpackages loaded eagerly: {out["eager"]}'
    assert out['missing'] == [], f'Unresolved top-level exports: {out["missing"]}'
    assert out['total'] >= 409


def test_readme_structure_and_audit_data_consistency() -> None:
    """Verify top-level README.md is well-structured, clean, and consistent with audit_results.json."""
    readme_p = REPO_ROOT / 'README.md'
    assert readme_p.is_file()
    text = readme_p.read_text(encoding='utf-8')

    # Verify flagship sections exist once Phase-7 README overhaul is written
    for heading in (
        'FlexGraph',
        'Architecture',
        'Capability Matrix',
        'Same-Machine',
        'Sim2Sim',
        'Physics Fidelity',
        'python -m flexgraph audit',
    ):
        assert heading in text, f'README.md missing expected section/command: {heading!r}'

    # Zero internal phase/version-tag clutter or stale MuJoCo 3.5.0 claims in public READMEs
    assert not re.search(r'\bPhase-[0-9]+\b', text), 'README.md should not leak internal Phase-N tags'
    assert '3.5.0' not in text, 'README.md still contains stale MuJoCo 3.5.0 reference'
    sub_readme = (REPO_ROOT / 'src' / 'flexgraph' / 'README.md').read_text(encoding='utf-8')
    assert '3.5.0' not in sub_readme, 'src/flexgraph/README.md still contains stale MuJoCo 3.5.0 reference'

    # Cross-check against live audit_results.json (Sections A, B, C, D, E)
    audit_p = REPO_ROOT / 'benchmarks' / 'results' / 'audit_results.json'
    assert audit_p.is_file()
    data = json.loads(audit_p.read_text(encoding='utf-8'))
    for sec in ('section_a', 'section_b', 'section_c', 'section_d', 'section_e'):
        assert sec in data, f'audit_results.json missing {sec}'
    sec_d = data['section_d']
    assert sec_d['d1_clutter_50obj_nonconvex']['finite'] is True
    assert sec_d['d1_clutter_50obj_nonconvex']['n_compounds'] >= 15
    assert sec_d['d2_photoreal_mesh_pbr']['textured_mesh_ibl_supported'] is True
    assert sec_d['d3_vision_rgbd_rl']['finite'] is True
    assert sec_d['d4_usda_and_allegro']['usda']['usda_importer_available'] is True
    assert sec_d['d4_usda_and_allegro']['allegro_16dof']['finite'] is True

    sec_e = data['section_e']
    assert sec_e['e1_3dgs_compositing']['finite'] is True
    assert sec_e['e2_gelsight_tactile']['finite'] is True
    assert sec_e['e3_deformable_robotics']['franka_soft_tet']['finite'] is True
    assert sec_e['e3_deformable_robotics']['franka_cloth']['finite'] is True
    assert sec_e['e3_deformable_robotics']['go2_mpm_sand']['finite'] is True
    assert sec_e['e4_shac_vs_ppo_and_sysid']['sample_efficiency_ratio'] > 2.0
    assert sec_e['e4_shac_vs_ppo_and_sysid']['joint_sysid_all_below_1pct'] is True
    assert len(sec_e['e5_rust_all4_hil_and_glb']['rust_all4_hil_latency']) == 4

    tex_p = REPO_ROOT / 'benchmarks' / 'results' / 'audit_tables.tex'
    assert tex_p.is_file()
    tex_txt = tex_p.read_text(encoding='utf-8')
    assert 'tab:extended_benchmarks' in tex_txt
    assert 'tab:frontier_benchmarks' in tex_txt
    assert (REPO_ROOT / 'benchmarks' / 'results' / 'fig5_shac_vs_ppo_efficiency.png').is_file()
    assert (REPO_ROOT / 'benchmarks' / 'results' / 'fig6_terramechanics_validation.png').is_file()
    assert (REPO_ROOT / 'benchmarks' / 'results' / 'fig7_codesign_pareto_and_evolution.png').is_file()
    assert (REPO_ROOT / 'benchmarks' / 'results' / 'fig7_codesign_pareto_and_evolution.svg').is_file()

    # Cross-check differentiable co-design results JSON & README sync
    cd_p = REPO_ROOT / 'benchmarks' / 'results' / 'codesign_results.json'
    assert cd_p.is_file()
    cd = json.loads(cd_p.read_text(encoding='utf-8'))
    for reg in ('open_flat', 'curved_pipe', 'soft_sand'):
        assert cd['grad_verification'][reg]['cosine_similarity'] >= 0.999
    assert cd['mpm_cross_validation']['transfer_positive'] is True
    assert 'Co-Design' in text and 'fig1..fig7' in text

    # Verify key live-measured GPU name & MuJoCo version match README
    gpu_name = data['metadata']['gpu_name']
    assert 'RTX 5060' in gpu_name and 'RTX 5060' in text
    assert data['metadata']['mujoco_version'] in text
