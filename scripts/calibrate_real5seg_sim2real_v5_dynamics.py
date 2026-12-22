"""Thin CLI entrypoint for v5 True-Dynamics Real-to-Sim digital twin calibration & verification."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'src'))

from serpworm.sim2real import (
    GAIT_ORDER,
    V5DynamicsConfig,
    build_v5_ablation_and_report,
    compute_v5_metrics,
    load_real_dataset_v5,
    render_v5_figures,
    run_v5_calibration,
    run_v5_mc_suite,
    save_v5_cache,
)

DEFAULT_OUT_DIR = REPO_ROOT / 'runs' / 'real5seg_sim2real_v5'
_env_art = os.environ.get('SERPWORM_ARTIFACT_DIR', '').strip()
DEFAULT_ARTIFACT_DIR: Path | None = Path(_env_art) if _env_art else None


def _load_mc_cache(cache_path: Path) -> dict[str, dict[str, np.ndarray]]:
    z = np.load(cache_path, allow_pickle=False)
    out: dict[str, dict[str, np.ndarray]] = {}
    for g in GAIT_ORDER:
        sub: dict[str, Any] = {'gait': g}
        for key in (
            'nom_x', 'nom_y', 'nom_hdg_deg', 'nom_v_fwd_t', 'nom_wz_t', 'nom_wz5_rms',
            'mc_x', 'mc_y', 'mc_hdg_deg', 'mc_v_fwd_t', 'mc_wz_t', 'mc_wz5_rms',
            'mc_v_fwd', 'mc_v_lat', 'mc_yr', 'mc_hdg_1f', 'mc_hdg_0', 'mc_w3_S3',
        ):
            sub[key] = z[f'{g}_{key}'].astype(np.float64)
        sub['n_mc_valid'] = int(sub['mc_x'].shape[0])
        sub['nom_v_fwd'] = float(np.mean(sub['nom_v_fwd_t']))
        sub['nom_v_lat'] = float('nan')
        sub['nom_yr'] = float('nan')
        sub['nom_hdg_1f'] = float('nan')
        sub['nom_hdg_0'] = float(sub['nom_hdg_deg'][0])
        sub['nom_hdg_9s'] = float(sub['nom_hdg_deg'][900])
        sub['nom_x9'] = float(sub['nom_x'][900])
        sub['nom_y9'] = float(sub['nom_y'][900])
        out[g] = sub
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description='V5 true-dynamics Real-to-Sim digital twin calibration')
    parser.add_argument('--zip', dest='zip_path', type=Path, default=None, help='Path to 81-trial real dataset ZIP')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument('--artifact-dir', type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument('--n-mc', type=int, default=64)
    parser.add_argument('--seed', type=int, default=202612215)
    parser.add_argument('--reuse-cal', action='store_true')
    parser.add_argument('--replot-only', action='store_true')
    parser.add_argument('--force-reparse', action='store_true')
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / 'calibration_report_v5.json'
    mc_cache_path = out_dir / 'mc_rollout_cache_v5.npz'
    ds_cache_path = out_dir / 'dataset_cache_v5.npz'

    data = load_real_dataset_v5(
        args.zip_path,
        cache_path=ds_cache_path,
        force_reparse=args.force_reparse,
    )

    if args.replot_only:
        report = json.loads(report_path.read_text(encoding='utf-8'))
        mc_suite = _load_mc_cache(mc_cache_path)
    else:
        if args.reuse_cal and report_path.is_file():
            cal = json.loads(report_path.read_text(encoding='utf-8'))['calibrated_params']
            print(f'[V5 CLI] reused calibrated_params from {report_path}')
        else:
            cfg = V5DynamicsConfig(seed=int(args.seed))
            cal = run_v5_calibration(data, cfg=cfg)

        mc_suite = run_v5_mc_suite(data, cal, n_mc=int(args.n_mc), seed=int(args.seed))
        metrics = compute_v5_metrics(data, mc_suite)
        report = build_v5_ablation_and_report(
            repo_root=REPO_ROOT,
            data=data,
            cal=cal,
            metrics=metrics,
            n_mc=int(args.n_mc),
            script_path=Path(__file__),
        )
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        save_v5_cache(mc_cache_path, mc_suite, report)
        print(f'[V5 CLI] saved {report_path} and {mc_cache_path}')

    figs = render_v5_figures(
        repo_root=REPO_ROOT,
        data=data,
        mc_suite=mc_suite,
        report=report,
        out_dir=out_dir,
        artifact_dir=args.artifact_dir,
    )
    print(f"[V5 CLI] rendered {figs['fig1']} and {figs['fig2']}")


if __name__ == '__main__':
    main()
