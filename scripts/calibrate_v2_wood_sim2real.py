"""Thin CLI driver for 6-segment ``integrated_head_v2`` (2026-12-04) wood-board Real-to-Sim calibration.

Usage:
    python scripts/calibrate_v2_wood_sim2real.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'src'))

from serpworm.sim2real.dataset import GAIT_FREQ_HZ, GAIT_ORDER, load_real_dataset_v5
from serpworm.sim2real.dynamics_v2 import (
    V2WoodDynamicsConfig,
    run_v2_mc_suite,
    run_v2_wood_calibration,
)
from serpworm.sim2real.metrics import (
    _get_git_sha,
    _recompute_v4_ablation,
    _sha256_file,
    compute_v5_metrics,
)
from serpworm.sim2real.plotting import render_v2_wood_figures

OUT_DIR = REPO_ROOT / 'runs' / 'v2_wood_sim2real'
DS_CACHE_PATH = REPO_ROOT / 'runs' / 'real5seg_sim2real_v5' / 'dataset_cache_v5.npz'
REPORT_PATH = OUT_DIR / 'calibration_report_v2_wood.json'
MC_CACHE_PATH = OUT_DIR / 'mc_rollout_cache_v2_wood.npz'
_env_art = os.environ.get('SERPWORM_ARTIFACT_DIR', '').strip()
ARTIFACT_DIR: Path | None = Path(_env_art) if _env_art else None


def _save_v2_cache(
    cache_path: Path,
    mc_suite: dict[str, dict[str, Any]],
    report: dict[str, Any],
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        'metadata_json': np.array(json.dumps({
            'schema_version': 'v2_wood_1.0',
            'robot_model': 'integrated_head_v2',
            'num_segments': 6,
            'provenance': report['provenance'],
            'n_mc_per_gait': report['n_mc_per_gait'],
            'split_scheme': report['split_scheme'],
        }, ensure_ascii=False))
    }
    for g in GAIT_ORDER:
        mc = mc_suite[g]
        for key in (
            'nom_x', 'nom_y', 'nom_hdg_deg', 'nom_v_fwd_t', 'nom_wz_t', 'nom_wz5_rms', 'nom_wz6_rms',
            'mc_x', 'mc_y', 'mc_hdg_deg', 'mc_v_fwd_t', 'mc_wz_t', 'mc_wz5_rms', 'mc_wz6_rms',
            'mc_v_fwd', 'mc_v_lat', 'mc_yr', 'mc_hdg_1f', 'mc_hdg_0', 'mc_w3_S3',
        ):
            arrays[f'{g}_{key}'] = np.asarray(mc[key], dtype=np.float64)
    np.savez_compressed(cache_path, **arrays)


def _build_v2_report(
    *,
    data: dict[str, Any],
    cal: dict[str, Any],
    metrics: dict[str, dict[str, Any]],
    mc_suite: dict[str, dict[str, Any]],
    n_mc: int,
) -> dict[str, Any]:
    ablation = _recompute_v4_ablation(REPO_ROOT, data)
    v5_rep = REPO_ROOT / 'runs' / 'real5seg_sim2real_v5' / 'calibration_report_v5.json'
    if v5_rep.is_file():
        v5_json = json.loads(v5_rep.read_text(encoding='utf-8'))
        ablation['v5'] = v5_json.get('ablation_heldout_test_split', {}).get('v5', {})
    ablation['v2_wood'] = {
        g: {
            'v_err_pct': metrics[g]['test_v_err_pct'],
            'v_lat_err_pct': metrics[g]['test_v_lat_err_pct'],
            'wz5_mae': metrics[g]['test_wz5_mae'],
            'mc_v_mean': metrics[g]['mc_v_mean'],
            'mc_v_lat_mean': metrics[g]['mc_v_lat_mean'],
            'cov_2d_xy9_pct': metrics[g]['cov_2d_xy9_pct'],
            'cov_2d_y9_v_pct': metrics[g]['cov_2d_y9_v_pct'],
            'cov_3d_xyh9_pct': metrics[g]['cov_3d_xyh9_pct'],
            'energy_dist_xy9_m': metrics[g]['energy_dist_xy9_m'],
        }
        for g in GAIT_ORDER
    }
    for g in GAIT_ORDER:
        s6 = np.asarray(mc_suite[g]['mc_wz6_rms'], dtype=np.float64)
        metrics[g]['mc_wz6_mean'] = s6.mean(axis=0).tolist()
        metrics[g]['mc_wz6_std'] = s6.std(axis=0, ddof=1).tolist()
        metrics[g]['nom_wz6_rms'] = np.asarray(mc_suite[g]['nom_wz6_rms'], dtype=np.float64).tolist()

    params_sha = hashlib.sha256(json.dumps(cal['params15']).encode('utf-8')).hexdigest()[:16]
    max_abs_z = max(
        abs(float(metrics[g]['mc_nom_z'][k]))
        for g in GAIT_ORDER
        for k in ('v_fwd', 'yr', 'y9', 'h9')
    )
    return {
        'calibration_version': 'integrated_head_v2_wood_openloop_1_0',
        'robot_model': 'integrated_head_v2',
        'robot_cad_date': '2026-12-04',
        'num_segments': 6,
        'reference_dataset_segments': 5,
        'provenance': {
            'git_sha': _get_git_sha(REPO_ROOT),
            'script_sha256': _sha256_file(Path(__file__).resolve()),
            'params_sha256': params_sha,
            'zip_fingerprint': data['zip_fingerprint'],
        },
        'command_model': 'pure_openloop_5yaw_sine_A30_A40_dphi60_zero_ramp_zero_replay',
        'friction_model': 'uniform_wood_coulomb_consistent_pivot_eq_mu',
        'observation_model': 'even_plates_marker_odd_plates_imu_s1_s5_plus_s6_head',
        'split_scheme': data['split_scheme'],
        'dataset_exclusion_audit': data['exclusion_audit'],
        'gait_freq_hz': GAIT_FREQ_HZ,
        'n_mc_per_gait': int(n_mc),
        'imu_static_noise': data['imu_static_noise'],
        'calibrated_params': cal,
        'summary_4gait': {
            'mean_test_v_err_pct': float(np.mean([metrics[g]['test_v_err_pct'] for g in GAIT_ORDER])),
            'mean_test_v_lat_err_pct': float(np.mean([metrics[g]['test_v_lat_err_pct'] for g in GAIT_ORDER])),
            'mean_test_wz5_mae': float(np.mean([metrics[g]['test_wz5_mae'] for g in GAIT_ORDER])),
            'mean_cov_2d_xy9_pct': float(np.mean([metrics[g]['cov_2d_xy9_pct'] for g in GAIT_ORDER])),
            'mean_cov_2d_y9_v_pct': float(np.mean([metrics[g]['cov_2d_y9_v_pct'] for g in GAIT_ORDER])),
            'mean_cov_3d_xyh9_pct': float(np.mean([metrics[g]['cov_3d_xyh9_pct'] for g in GAIT_ORDER])),
            'mean_energy_dist_xy9_m': float(np.mean([metrics[g]['energy_dist_xy9_m'] for g in GAIT_ORDER])),
            'max_abs_mc_nom_z': float(max_abs_z),
        },
        'metrics': metrics,
        'ablation_heldout_test_split': ablation,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='Calibrate 6-seg integrated_head_v2 on 81-trial wood dataset.')
    ap.add_argument('--n-mc', type=int, default=64)
    ap.add_argument('--no-audit', action='store_true')
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_real_dataset_v5(cache_path=DS_CACHE_PATH)
    cfg = V2WoodDynamicsConfig(run_identifiability_audit=not args.no_audit)
    cal = run_v2_wood_calibration(data, cfg)
    mc_suite = run_v2_mc_suite(data, cal, n_mc=int(args.n_mc), seed=cfg.seed)
    metrics = compute_v5_metrics(data, mc_suite)
    report = _build_v2_report(data=data, cal=cal, metrics=metrics, mc_suite=mc_suite, n_mc=int(args.n_mc))

    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    _save_v2_cache(MC_CACHE_PATH, mc_suite, report)
    figs = render_v2_wood_figures(
        repo_root=REPO_ROOT,
        data=data,
        mc_suite=mc_suite,
        report=report,
        out_dir=OUT_DIR,
        artifact_dir=ARTIFACT_DIR if (ARTIFACT_DIR is not None and ARTIFACT_DIR.is_dir()) else None,
    )
    print(f'[V2 Wood Done] report={REPORT_PATH}', flush=True)
    print(f"[V2 Wood Summary] {json.dumps(report['summary_4gait'], indent=2)}", flush=True)
    print(f"[V2 Wood Figures] {figs['fig1']} | {figs['fig2']}", flush=True)


if __name__ == '__main__':
    main()
