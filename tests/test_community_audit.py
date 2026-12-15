"""Tests for Phase-6 Track 4: Community Audit Benchmark Suite, Plotting, LaTeX Tables & CLI ``audit``."""
from __future__ import annotations

import json
import os
from pathlib import Path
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


@requires_cuda
def test_community_audit_quick_end_to_end_and_artifacts(tmp_path: Path) -> None:
    """Run ``python -m flexgraph audit --mode quick`` end-to-end and verify JSON, SVGs, PNGs & LaTeX."""
    from PIL import Image

    out_dir = tmp_path / 'audit_out'
    art_dir = tmp_path / 'art_copy'
    res = subprocess.run(
        [
            sys.executable, '-m', 'flexgraph', 'audit',
            '--mode', 'quick',
            '--sections', 'A,B,C',
            '--out-dir', str(out_dir),
            '--copy-artifact-dir', str(art_dir),
        ],
        cwd=str(REPO_ROOT),
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert 'Section A: Idle vs Full-Contact Transparency' in res.stdout
    assert 'Section B: Same-Machine Cross-Engine' in res.stdout
    assert 'Section C: GPUSimBench Physics Fidelity Audit' in res.stdout

    # 1. Verify audit_results.json schema and numerical validity
    json_path = out_dir / 'audit_results.json'
    assert json_path.is_file()
    data = json.loads(json_path.read_text(encoding='utf-8'))
    assert data['schema'] == 'flexgraph_community_audit_v1'
    assert data['metadata']['mode'] == 'quick'
    assert data['metadata']['mujoco_version'] is not None

    # Section A checks: Idle vs Active + VRAM + Cold vs Warm Compile
    sec_a = data['section_a']
    assert len(sec_a['idle_vs_active']) == 4
    for row in sec_a['idle_vs_active']:
        assert row['idle_substeps_per_s'] > 0
        assert row['active_substeps_per_s'] > 0
        assert row['active_vram_mb'] > 0
        assert row['active_contacts'] > 0
        if 'SerpWorm' not in row['workload']:
            assert row['active_contacts'] > row['idle_contacts']
    assert len(sec_a['compile_times']) >= 3
    for comp in sec_a['compile_times']:
        assert comp['cold_compile_ms'] > 0
        assert comp['warm_cache_ms'] > 0
        assert comp['warm_cache_ms'] < comp['cold_compile_ms'], f'Warm cache not faster than cold compile: {comp}'

    # Section B checks: Same-machine cross-engine head-to-head
    sec_b = data['section_b']
    engines_go2 = {r['engine'] for r in sec_b['go2_quadruped']}
    assert any('FlexGraph GPU' in e for e in engines_go2)
    assert any('MuJoCo' in e for e in engines_go2)
    assert any('PyBullet' in e for e in engines_go2)
    for r in sec_b['go2_quadruped']:
        if 'FlexGraph GPU' in r['engine']:
            assert r['substeps_per_s'] > 0
            assert r['agreement_vs_mujoco']['settle_z_err_mm'] < 15.0
    assert len(sec_b['stack_5box']) >= 5
    if data['metadata'].get('rust_core_available'):
        assert any('FlexGraph Rust CPU' in r['engine'] and r['substeps_per_s'] > 0 for r in sec_b['go2_quadruped'])
        assert any('FlexGraph Rust CPU' in r['engine'] and r['substeps_per_s'] > 0 for r in sec_b['stack_5box'])

    # Section C checks: all 7 GPUSimBench physics fidelity audits populated & finite
    sec_c = data['section_c']
    assert sec_c['c1_stack_10box']['flexgraph']['finite'] is True
    assert sec_c['c1_stack_10box']['flexgraph']['collapsed'] is False
    assert len(sec_c['c2_inclined_plane']['cases']) == 3
    assert sec_c['c2_inclined_plane']['max_abs_err_deg'] < 0.5
    assert len(sec_c['c3_bounce_split_impulse']['split_impulse_drops']) == 3
    assert 'condim3' in sec_c['c4_torsional_pinch'] and 'condim4' in sec_c['c4_torsional_pinch']
    assert 'ccd_on' in sec_c['c5_ccd_tunneling'] and 'ccd_off' in sec_c['c5_ccd_tunneling']
    assert len(sec_c['c6_serpworm_pareto']['points']) == 6
    assert sec_c['c7_gradients']['ift_physics']['act_targets']['cosine'] > 0.9999
    assert sec_c['c7_gradients']['diff_pbr_vision']['body_x']['cosine'] > 0.9999

    # Enforce strict Track 1 physics hardening gates whenever Track 1 features are active
    if sec_c['c3_bounce_split_impulse']['split_impulse_supported']:
        assert sec_c['c3_bounce_split_impulse']['deep_overlap_split_impulse']['peak_launch_vz_m_s'] < 0.25
        assert sec_c['c3_bounce_split_impulse']['deep_overlap_baumgarte']['peak_launch_vz_m_s'] > 0.5
    if sec_c['c4_torsional_pinch']['condim_supported']:
        assert sec_c['c4_torsional_pinch']['condim4']['held'] is True
        assert sec_c['c4_torsional_pinch']['condim3']['spin_angle_deg'] > sec_c['c4_torsional_pinch']['condim4']['spin_angle_deg']
    if sec_c['c5_ccd_tunneling']['ccd_supported']:
        assert sec_c['c5_ccd_tunneling']['ccd_on']['tunneled'] is False
        assert sec_c['c5_ccd_tunneling']['ccd_off']['tunneled'] is True

    # 2. Verify all 4 editable SVGs + 300-DPI PNGs + artifact copies
    for stem in (
        'fig1_scaling_and_vram',
        'fig2_idle_vs_full_contact',
        'fig3_accuracy_speed_pareto',
        'fig4_cross_engine_rtf',
    ):
        svg_p = out_dir / f'{stem}.svg'
        png_p = out_dir / f'{stem}.png'
        art_p = art_dir / f'{stem}.png'
        assert svg_p.is_file() and '<svg' in svg_p.read_text(encoding='utf-8')
        assert png_p.is_file() and art_p.is_file()
        img = np.asarray(Image.open(png_p))
        assert img.ndim == 3 and img.shape[0] >= 800 and img.shape[1] >= 1600
        assert float(img[..., :3].std()) > 10.0, f'{stem}.png looks blank'

    # 3. Verify publication LaTeX tables
    tex_path = out_dir / 'audit_tables.tex'
    assert tex_path.is_file()
    tex = tex_path.read_text(encoding='utf-8')
    assert '\\begin{table}' in tex
    assert '\\toprule' in tex and '\\midrule' in tex and '\\bottomrule' in tex
    assert 'tab:idle_vs_contact_vram' in tex
    assert 'tab:cross_engine_go2' in tex
    assert 'tab:physics_fidelity' in tex


def test_plot_audit_standalone_cli_roundtrip(tmp_path: Path) -> None:
    """Verify ``benchmarks/plot_audit.py`` standalone script regenerates figures and LaTeX cleanly."""
    from benchmarks.plot_audit import main as plot_main

    sample = {
        'schema': 'flexgraph_community_audit_v1',
        'metadata': {
            'mode': 'quick', 'gpu_name': 'TestGPU', 'gpu_vram_total_mb': 8192.0,
            'cpu_logical_cores': 16, 'torch': '2.10.0', 'mujoco_version': '4.1.0',
        },
        'section_a': {
            'scaling_and_vram': {
                'go2_active_trot': [
                    {'batch': 1, 'substeps_per_s': 2e4, 'peak_vram_mb': 4.0},
                    {'batch': 64, 'substeps_per_s': 1e6, 'peak_vram_mb': 8.0},
                ],
                'go2_idle': [
                    {'batch': 1, 'substeps_per_s': 2.5e4, 'peak_vram_mb': 4.0},
                    {'batch': 64, 'substeps_per_s': 1.2e6, 'peak_vram_mb': 8.0},
                ],
            },
            'idle_vs_active': [
                {
                    'workload': 'Unitree Go2', 'batch': 64,
                    'idle_substeps_per_s': 1.2e6, 'active_substeps_per_s': 1.0e6,
                    'active_over_idle_ratio': 0.83, 'idle_contacts': 0.0,
                    'active_contacts': 3.5, 'active_vram_mb': 8.0,
                }
            ],
            'compile_times': [
                {'kernel': 'Featherstone (Go2)', 'cold_compile_ms': 1200.0, 'warm_cache_ms': 18.0, 'speedup': 66.7, 'cubin_kb': 92.0}
            ],
        },
        'section_b': {
            'go2_quadruped': [
                {'engine': 'FlexGraph GPU (B=64)', 'batch': 64, 'substeps_per_s': 1e6, 'rtf': 5000.0, 'mem_mb': 8.0, 'agreement_vs_mujoco': {'settle_z_err_mm': 0.4}},
                {'engine': 'MuJoCo 4.1.0 CPU (1T)', 'batch': 1, 'substeps_per_s': 8000.0, 'rtf': 40.0, 'mem_mb': 1.0},
            ],
            'stack_5box': [
                {'engine': 'FlexGraph GPU (B=64)', 'batch': 64, 'substeps_per_s': 5e5, 'rtf': 2500.0, 'mem_mb': 6.0},
                {'engine': 'MuJoCo 4.1.0 CPU (1T)', 'batch': 1, 'substeps_per_s': 12000.0, 'rtf': 60.0, 'mem_mb': 1.0},
            ],
        },
        'section_c': {
            'c1_stack_10box': {'duration_s': 5.0, 'flexgraph': {'max_xy_drift_mm': 0.2, 'top_z_err_mm': 0.3}, 'mujoco': {'max_xy_drift_mm': 0.1, 'top_z_err_mm': 0.2}},
            'c2_inclined_plane': {
                'cases': [
                    {'mu': 0.3, 'analytic_deg': 16.7, 'flexgraph_deg': 16.8, 'flexgraph_err_deg': 0.1, 'mujoco_deg': 16.7, 'mujoco_err_deg': 0.05},
                    {'mu': 0.6, 'analytic_deg': 30.96, 'flexgraph_deg': 31.1, 'flexgraph_err_deg': 0.14, 'mujoco_deg': 31.0, 'mujoco_err_deg': 0.04},
                    {'mu': 1.0, 'analytic_deg': 45.0, 'flexgraph_deg': 45.1, 'flexgraph_err_deg': 0.1, 'mujoco_deg': 45.0, 'mujoco_err_deg': 0.02},
                ],
                'max_abs_err_deg': 0.14,
            },
            'c3_bounce_split_impulse': {
                'split_impulse_drops': [{'target_e': 0.5, 'effective_e': 0.498}],
                'deep_overlap_split_impulse': {'peak_launch_vz_m_s': 0.02},
                'deep_overlap_baumgarte': {'peak_launch_vz_m_s': 1.85},
            },
            'c4_torsional_pinch': {'condim3': {'spin_angle_deg': 42.0}, 'condim4': {'spin_angle_deg': 0.15}},
            'c5_ccd_tunneling': {'launch_speed_m_s': 25.0, 'ccd_on': {'tunneled': False}, 'ccd_off': {'tunneled': True}},
            'c6_serpworm_pareto': {
                'points': [
                    {'model': 'FP64 FEM E=16 dt=0.5ms K=1 (Ref)', 'kind': 'fem', 'plate_rms_err_mm': 0.0, 'policy_steps_per_s': 12.0, 'speedup_vs_fem_ref': 1.0},
                    {'model': 'FP32 RomHyperCore V2 (SoA)', 'kind': 'rom_hyper', 'plate_rms_err_mm': 1.8, 'policy_steps_per_s': 8500.0, 'speedup_vs_fem_ref': 708.3},
                ]
            },
            'c7_gradients': {
                'ift_physics': {'act_targets': {'cosine': 0.9999999}},
                'diff_pbr_vision': {'body_x': {'cosine': 0.9999998}},
            },
        },
    }
    in_json = tmp_path / 'sample.json'
    in_json.write_text(json.dumps(sample), encoding='utf-8')
    out_dir = tmp_path / 'figs'
    rc = plot_main(['--input', str(in_json), '--out-dir', str(out_dir)])
    assert rc == 0
    assert (out_dir / 'audit_tables.tex').is_file()
    for stem in ('fig1_scaling_and_vram', 'fig2_idle_vs_full_contact', 'fig3_accuracy_speed_pareto', 'fig4_cross_engine_rtf'):
        assert (out_dir / f'{stem}.svg').is_file()
        assert (out_dir / f'{stem}.png').is_file()
