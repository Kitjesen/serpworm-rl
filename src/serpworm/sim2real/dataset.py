"""Cached loader, 81->75 exclusion auditor, and anti-leakage splitter for the 5-segment real dataset."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time
from typing import Any
import zipfile

import numpy as np

DEFAULT_ZIP_PATH = (
    Path(__file__).resolve().parents[3] / 'data' / '蛇形实验_81组_20261028-1103.zip'
)
ZIP_ROOT = '蛇形实验_81组_20261028-1103/'
CACHE_SCHEMA_VERSION = 'v5.2'
ENV_DT = 0.01
GAIT_FREQ_HZ = 0.900
GAIT_ORDER: tuple[str, ...] = ('F30', 'F40', 'L30', 'R30')
GAIT_MAP: dict[str, str] = {
    '蛇形直线30°': 'F30',
    '蛇形直线40°': 'F40',
    '蛇形左转30°': 'L30',
    '蛇形右转30°': 'R30',
}
GAIT_COLORS: dict[str, str] = {
    'F30': '#1F6FEB',
    'F40': '#0D9488',
    'L30': '#D97706',
    'R30': '#DC2626',
}


def resolve_dataset_zip(zip_path: str | Path | None = None) -> Path:
    """Resolve dataset ZIP from explicit arg, SERPWORM_REAL81_ZIP env var, or default path."""
    if zip_path is not None:
        return Path(zip_path)
    env_val = os.environ.get('SERPWORM_REAL81_ZIP')
    if env_val:
        return Path(env_val)
    return DEFAULT_ZIP_PATH


def _fast_zip_fingerprint(zip_path: Path) -> dict[str, Any]:
    """Compute size, mtime, and partial+full SHA-256 fingerprint for cache validation."""
    st = zip_path.stat()
    h = hashlib.sha256()
    with zip_path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return {
        'path': str(zip_path.resolve()),
        'size_bytes': int(st.st_size),
        'mtime_ns': int(st.st_mtime_ns),
        'sha256': h.hexdigest(),
    }


def _fit_hdg_1f_slope_phase(hdg_deg: np.ndarray, dt_s: float) -> tuple[float, float, float]:
    """Fit 1f oscillation amplitude (deg), linear yaw rate (deg/s), and phase (deg)."""
    t = np.arange(len(hdg_deg), dtype=np.float64) * dt_s
    w = 2.0 * math.pi * GAIT_FREQ_HZ
    X = np.column_stack([np.sin(w * t), np.cos(w * t), t, np.ones_like(t)])
    coef, *_ = np.linalg.lstsq(X, hdg_deg, rcond=None)
    amp_deg = float(np.hypot(coef[0], coef[1]))
    slope_deg_s = float(coef[2])
    phi0_deg = float(math.degrees(math.atan2(coef[1], coef[0])))
    return amp_deg, slope_deg_s, phi0_deg


def _harmonic_amp(sig: np.ndarray, dt_s: float, freq_hz: float) -> float:
    """Return sinusoidal amplitude at ``freq_hz`` (with DC removal)."""
    if len(sig) < 20 or not np.all(np.isfinite(sig)):
        return float('nan')
    t = np.arange(len(sig), dtype=np.float64) * dt_s
    w = 2.0 * math.pi * freq_hz
    X = np.column_stack([np.sin(w * t), np.cos(w * t), np.ones_like(t)])
    cf, *_ = np.linalg.lstsq(X, sig, rcond=None)
    return float(np.hypot(cf[0], cf[1]))


def _wrap_deg(a: float) -> float:
    return float(((a + 180.0) % 360.0) - 180.0)


def _summarize_subset(trials: list[dict[str, Any]], *, compute_env: bool = False) -> dict[str, Any]:
    if not trials:
        return {'n_trials': 0}

    def _arr(key: str) -> np.ndarray:
        return np.asarray([t[key] for t in trials], dtype=np.float64)

    vf = _arr('v_fwd')
    vl = _arr('v_lat_rms')
    yr = _arr('yaw_rate')
    h1 = _arr('hdg_1f_deg')
    h0 = _arr('hdg_0_deg')
    j3 = _arr('j_delta3')
    w3 = _arr('w3_S3')
    w3_fin = w3[np.isfinite(w3)]

    ph = np.deg2rad(_arr('phi0_deg'))
    phi0_mean = float(math.degrees(math.atan2(float(np.mean(np.sin(ph))), float(np.mean(np.cos(ph))))))

    w5_list = [t['wz5_rms'] for t in trials if np.all(np.isfinite(t['wz5_rms']))]
    w5 = np.asarray(w5_list, dtype=np.float64) if w5_list else np.full((1, 5), np.nan)

    qa_list = [t['q_amp4'] for t in trials if t['q_amp4'] is not None]
    dp_list = [t['q_dphi3'] for t in trials if t['q_dphi3'] is not None]
    qa = np.asarray(qa_list, dtype=np.float64) if qa_list else np.full((1, 4), np.nan)
    dp = np.asarray(dp_list, dtype=np.float64) if dp_list else np.full((1, 3), np.nan)

    x9 = np.asarray([t['x9'] for t in trials if np.isfinite(t['x9'])], dtype=np.float64)
    y9 = np.asarray([t['y9'] for t in trials if np.isfinite(t['y9'])], dtype=np.float64)
    h9 = np.asarray([t['h9'] for t in trials if np.isfinite(t['h9'])], dtype=np.float64)
    xy9_mask = np.isfinite(_arr('x9')) & np.isfinite(_arr('y9')) & np.isfinite(_arr('h9'))

    out: dict[str, Any] = {
        'n_trials': len(trials),
        'n_5imu': len(w5_list),
        'n_9s': int(xy9_mask.sum()),
        'trial_ids': [t['id'] for t in trials],
        'v_fwd_mean': float(vf.mean()),
        'v_fwd_std': float(vf.std(ddof=1)) if len(vf) > 1 else 0.0,
        'v_lat_rms_mean': float(vl.mean()),
        'v_lat_rms_std': float(vl.std(ddof=1)) if len(vl) > 1 else 0.0,
        'yaw_rate_mean': float(yr.mean()),
        'yaw_rate_std': float(yr.std(ddof=1)) if len(yr) > 1 else 0.0,
        'hdg_1f_mean': float(h1.mean()),
        'hdg_1f_std': float(h1.std(ddof=1)) if len(h1) > 1 else 0.0,
        'hdg_0_mean': float(h0.mean()),
        'hdg_0_std': float(h0.std(ddof=1)) if len(h0) > 1 else 0.0,
        'phi0_mean_deg': phi0_mean,
        'j_delta3_mean': j3.mean(axis=0).tolist(),
        'j_delta3_std': (j3.std(axis=0, ddof=1) if len(j3) > 1 else np.zeros(3)).tolist(),
        'wz5_rms_mean': w5.mean(axis=0).tolist(),
        'wz5_rms_std': (w5.std(axis=0, ddof=1) if len(w5) > 1 else np.zeros(5)).tolist(),
        'w3_S3_mean': float(w3_fin.mean()) if len(w3_fin) > 0 else float('nan'),
        'w3_S3_std': float(w3_fin.std(ddof=1)) if len(w3_fin) > 1 else 0.0,
        'q_amp4_mean': qa.mean(axis=0).tolist(),
        'q_dphi3_mean': dp.mean(axis=0).tolist(),
        'x9_mean': float(x9.mean()) if len(x9) else float('nan'),
        'x9_std': float(x9.std(ddof=1)) if len(x9) > 1 else 0.0,
        'y9_mean': float(y9.mean()) if len(y9) else float('nan'),
        'y9_std': float(y9.std(ddof=1)) if len(y9) > 1 else 0.0,
        'hdg_9s_mean': float(h9.mean()) if len(h9) else float('nan'),
        'hdg_9s_std': float(h9.std(ddof=1)) if len(h9) > 1 else 0.0,
    }
    if compute_env:
        full901 = [t for t in trials if len(t['x']) >= 901]
        if full901:
            t_grid = np.arange(901, dtype=np.float64) * ENV_DT
            X = np.stack([t['x'][:901] for t in full901], axis=0)
            Y = np.stack([t['y'][:901] for t in full901], axis=0)
            H = np.stack([t['hdg_deg'][:901] for t in full901], axis=0)
            out['env_t'] = t_grid
            out['env_x_mean'] = X.mean(axis=0)
            out['env_x_std'] = X.std(axis=0, ddof=1) if len(full901) > 1 else np.zeros_like(t_grid)
            out['env_y_mean'] = Y.mean(axis=0)
            out['env_y_std'] = Y.std(axis=0, ddof=1) if len(full901) > 1 else np.zeros_like(t_grid)
            out['env_hdg_mean'] = H.mean(axis=0)
            out['env_hdg_std'] = H.std(axis=0, ddof=1) if len(full901) > 1 else np.zeros_like(t_grid)
    return out


def _serialize_dataset_cache(data: dict[str, Any], cache_path: Path) -> None:
    """Persist parsed trials, exclusion audit, and metadata into a versioned NPZ cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {
        'schema_version': CACHE_SCHEMA_VERSION,
        'zip_fingerprint': data['zip_fingerprint'],
        'imu_static_noise': data['imu_static_noise'],
        'exclusion_audit': data['exclusion_audit'],
        'split_scheme': data['split_scheme'],
        'gaits_meta': {},
    }
    for g in GAIT_ORDER:
        trials_meta = []
        for idx, t in enumerate(data['gaits'][g]['trials']):
            prefix = f'{g}_{idx}'
            arrays[f'{prefix}_t'] = np.asarray(t['t'], dtype=np.float64)
            arrays[f'{prefix}_x'] = np.asarray(t['x'], dtype=np.float64)
            arrays[f'{prefix}_y'] = np.asarray(t['y'], dtype=np.float64)
            arrays[f'{prefix}_hdg_deg'] = np.asarray(t['hdg_deg'], dtype=np.float64)
            arrays[f'{prefix}_v_fwd_t'] = np.asarray(t['v_fwd_t'], dtype=np.float64)
            arrays[f'{prefix}_v_lat_t'] = np.asarray(t['v_lat_t'], dtype=np.float64)
            arrays[f'{prefix}_wz_t'] = np.asarray(t['wz_t'], dtype=np.float64)
            arrays[f'{prefix}_wz_5'] = np.asarray(t['wz_5'], dtype=np.float64)
            trials_meta.append({
                'id': t['id'],
                'imu_session': t['imu_session'],
                'date': t['date'],
                'note': str(t.get('note', '')),
                'cov': float(t['cov']),
                'hdg_0_deg': float(t['hdg_0_deg']),
                'phi0_deg': float(t['phi0_deg']),
                'v_fwd': float(t['v_fwd']),
                'v_lat_rms': float(t['v_lat_rms']),
                'yaw_rate': float(t['yaw_rate']),
                'hdg_1f_deg': float(t['hdg_1f_deg']),
                'x9': float(t['x9']),
                'y9': float(t['y9']),
                'h9': float(t['h9']),
                'j_delta3': [float(v) for v in t['j_delta3']],
                'wz5_rms': [float(v) for v in t['wz5_rms']],
                'w3_S3': float(t['w3_S3']),
                'q_amp4': None if t['q_amp4'] is None else [float(v) for v in t['q_amp4']],
                'q_dphi3': None if t['q_dphi3'] is None else [float(v) for v in t['q_dphi3']],
            })
        meta['gaits_meta'][g] = trials_meta
    arrays['metadata_json'] = np.array(json.dumps(meta, ensure_ascii=False))
    np.savez_compressed(cache_path, **arrays)


def _assemble_dataset_from_trials(
    by_gait: dict[str, list[dict[str, Any]]],
    zip_fingerprint: dict[str, Any],
    imu_static_noise: dict[str, Any],
    exclusion_audit: dict[str, Any],
) -> dict[str, Any]:
    """Apply strict anti-leakage chronological/zero-shot splits and select rep from test_trials ONLY."""
    summary: dict[str, Any] = {}
    for g in GAIT_ORDER:
        # Strict chronological order by IMU session timestamp
        trials = sorted(by_gait[g], key=lambda item: (item['imu_session'], item['id']))
        if g == 'F30':
            train_tr = trials[:10]   # F30-01..11 (100% 2026-10-28)
            test_tr = trials[10:]    # F30-12..20 (9 trials incl. ALL 5 Oct-29 cross-day trials)
            role = 'chrono_train_10_crossday_test_9'
        elif g == 'L30':
            train_tr = trials[:10]   # L30-01..10
            test_tr = trials[10:]    # L30-11..20 (9 chronological held-out trials)
            role = 'chrono_train_10_test_9'
        elif g == 'F40':
            train_tr = trials[:10]   # early Nov-3 trials for multi-amplitude excitation
            test_tr = trials[10:]    # 9 late Nov-3 strictly held-out trials
            role = 'chrono_train_10_test_9'
        else:
            train_tr = []
            test_tr = trials         # 100% zero-shot unseen turning direction
            role = 'zero_shot_unseen_direction'

        # Verify zero leakage
        tr_ids = {t['id'] for t in train_tr}
        te_ids = {t['id'] for t in test_tr}
        assert not (tr_ids & te_ids), f'Train/test overlap in {g}: {tr_ids & te_ids}'

        s_all = _summarize_subset(trials, compute_env=True)
        s_all['role'] = role
        s_all['train'] = _summarize_subset(train_tr, compute_env=False)
        s_all['test'] = _summarize_subset(test_tr, compute_env=True)

        # Temporal drift diagnostics
        vs_all = np.asarray([t['v_fwd'] for t in trials], dtype=np.float64)
        half = max(1, len(trials) // 2)
        corr_v = float(np.corrcoef(np.arange(len(trials)), vs_all)[0, 1]) if len(trials) > 2 else 0.0
        drift: dict[str, Any] = {
            'corr_idx_v': corr_v,
            'first_half_v': float(vs_all[:half].mean()),
            'second_half_v': float(vs_all[half:].mean()),
            'dates': sorted({t['date'] for t in trials}),
        }
        if g == 'F30':
            oct28 = [t['v_fwd'] for t in trials if t['date'] == '20261028']
            oct29 = [t for t in trials if t['date'] == '20261029']
            drift['oct28_n'] = len(oct28)
            drift['oct28_v_mean'] = float(np.mean(oct28)) if oct28 else float('nan')
            drift['oct29_n'] = len(oct29)
            drift['oct29_v_mean'] = float(np.mean([t['v_fwd'] for t in oct29])) if oct29 else float('nan')
            drift['cross_day_oct29_ids'] = [t['id'] for t in oct29]
        s_all['drift'] = drift

        # Representative waveform trial MUST come strictly from held-out test_trials!
        # Keep annotated partial-window trials inside test_trials for stats, but prefer clean CSV notes for plotting.
        cands = [
            x for x in test_tr
            if np.all(np.isfinite(x['wz_t'])) and len(x['x']) >= 901 and not x.get('note', '')
        ]
        if not cands:
            cands = [x for x in test_tr if np.all(np.isfinite(x['wz_t'])) and len(x['x']) >= 901]
        if not cands:
            cands = [x for x in test_tr if np.all(np.isfinite(x['wz_t']))]
        if not cands:
            cands = test_tr
        hi_cov = [x for x in cands if float(x.get('cov', 0.0)) >= 70.0]
        pool = hi_cov if hi_cov else cands
        fin_x9 = [float(x['x9']) for x in test_tr if np.isfinite(x['x9'])]
        fin_y9 = [float(x['y9']) for x in test_tr if np.isfinite(x['y9'])]
        fin_v = [float(x['v_fwd']) for x in test_tr if np.isfinite(x['v_fwd'])]
        med_x9 = float(np.median(fin_x9)) if fin_x9 else 0.0
        med_y9 = float(np.median(fin_y9)) if fin_y9 else 0.0
        med_v = float(np.median(fin_v)) if fin_v else 0.0

        def _med_dist(item: dict[str, Any]) -> float:
            dx = (float(item['x9']) - med_x9) if np.isfinite(item['x9']) else 1e3
            dy = (float(item['y9']) - med_y9) if np.isfinite(item['y9']) else 1e3
            dv = (float(item['v_fwd']) - med_v) / 0.1 if np.isfinite(item['v_fwd']) else 1e3
            return math.hypot(math.hypot(dx, dy), dv)

        rep = min(pool, key=_med_dist)
        assert rep['id'] in te_ids, f'Rep trial {rep["id"]} not in test_trials!'
        s_all['rep'] = rep
        s_all['trials'] = trials
        s_all['train_trials'] = train_tr
        s_all['test_trials'] = test_tr
        summary[g] = s_all

    split_scheme = (
        '30 chrono early train (10 F30 Oct-28 + 10 F40 Nov-3 + 10 L30 Nov-3) / '
        '45 held-out test (9 F30 incl. 5 Oct-29 cross-day + 9 F40 late + 9 L30 late + '
        '18 zero-shot R30 unseen dir)'
    )
    return {
        'schema_version': CACHE_SCHEMA_VERSION,
        'zip_fingerprint': zip_fingerprint,
        'imu_static_noise': imu_static_noise,
        'exclusion_audit': exclusion_audit,
        'split_scheme': split_scheme,
        'gaits': summary,
    }


def _try_load_cache(cache_path: Path, expected_fp: dict[str, Any] | None) -> dict[str, Any] | None:
    if not cache_path.is_file():
        return None
    try:
        z = np.load(cache_path, allow_pickle=False)
        if 'metadata_json' not in z.files:
            return None
        meta = json.loads(str(z['metadata_json'].item()))
        if meta.get('schema_version') != CACHE_SCHEMA_VERSION:
            return None
        fp = meta.get('zip_fingerprint', {})
        if expected_fp is not None and fp.get('sha256') != expected_fp.get('sha256'):
            return None
        by_gait: dict[str, list[dict[str, Any]]] = {g: [] for g in GAIT_ORDER}
        for g in GAIT_ORDER:
            for idx, tm in enumerate(meta['gaits_meta'][g]):
                prefix = f'{g}_{idx}'
                item = dict(tm)
                item['t'] = z[f'{prefix}_t'].astype(np.float64)
                item['x'] = z[f'{prefix}_x'].astype(np.float64)
                item['y'] = z[f'{prefix}_y'].astype(np.float64)
                item['hdg_deg'] = z[f'{prefix}_hdg_deg'].astype(np.float64)
                item['v_fwd_t'] = z[f'{prefix}_v_fwd_t'].astype(np.float64)
                item['v_lat_t'] = z[f'{prefix}_v_lat_t'].astype(np.float64)
                item['wz_t'] = z[f'{prefix}_wz_t'].astype(np.float64)
                item['wz_5'] = z[f'{prefix}_wz_5'].astype(np.float64)
                item['j_delta3'] = np.asarray(item['j_delta3'], dtype=np.float64)
                item['wz5_rms'] = np.asarray(item['wz5_rms'], dtype=np.float64)
                by_gait[g].append(item)
        return _assemble_dataset_from_trials(
            by_gait,
            meta['zip_fingerprint'],
            meta['imu_static_noise'],
            meta['exclusion_audit'],
        )
    except Exception:
        return None


def load_real_dataset_v5(
    zip_path: str | Path | None = None,
    *,
    cache_path: str | Path | None = None,
    force_reparse: bool = False,
) -> dict[str, Any]:
    """Load all 75 candidate real trials + 6-trial exclusion audit with versioned SHA-256 caching."""
    t0 = time.perf_counter()
    zp = resolve_dataset_zip(zip_path)
    cpath = Path(cache_path) if cache_path is not None else None
    if zp.is_file():
        fp = _fast_zip_fingerprint(zp)
        if cpath is not None and not force_reparse:
            cached = _try_load_cache(cpath, fp)
            if cached is not None:
                print(f'[Dataset v5] loaded cached 75 trials in {time.perf_counter() - t0:.2f}s ({cpath.name})')
                return cached
    elif cpath is not None and not force_reparse:
        cached = _try_load_cache(cpath, None)
        if cached is not None:
            print(f'[Dataset v5] loaded cached 75 trials in {time.perf_counter() - t0:.2f}s ({cpath.name})')
            return cached
        raise FileNotFoundError(f'Dataset ZIP not found: {zp}. Set SERPWORM_REAL81_ZIP or pass zip_path.')
    else:
        raise FileNotFoundError(f'Dataset ZIP not found: {zp}. Set SERPWORM_REAL81_ZIP or pass zip_path.')

    by_gait: dict[str, list[dict[str, Any]]] = {g: [] for g in GAIT_ORDER}
    excluded_rows: list[dict[str, Any]] = []
    included_rows: list[dict[str, Any]] = []
    static_acc_stds: list[np.ndarray] = []
    static_gyr_stds: list[np.ndarray] = []
    w = 2.0 * math.pi * GAIT_FREQ_HZ

    with zipfile.ZipFile(zp, 'r') as z:
        rows = list(csv.DictReader(io.StringIO(z.read(ZIP_ROOT + '试次索引.csv').decode('utf-8-sig'))))
        total_rows = len(rows)
        for r in rows:
            tid = r['包内编号']
            gait_zh = r['步态']
            imu_session = r['IMU会话']
            status = r['对齐筛选']
            reason = r.get('说明', '')
            has_table = r.get('有五节对齐表', '')
            align_col = r.get('对齐表', '')
            g = GAIT_MAP.get(gait_zh)
            if status != '候选' or not align_col or g is None:
                excluded_rows.append({
                    'id': tid,
                    'gait': g or gait_zh,
                    'imu_session': imu_session,
                    'status': status,
                    'has_align_table': has_table,
                    'reason': reason or ('无对齐表' if not align_col else '非候选'),
                })
                continue

            cov = float(r['运动段恢复五点同时覆盖_pct'] or 0.0)
            arows = list(csv.DictReader(io.StringIO(z.read(ZIP_ROOT + align_col).decode('utf-8-sig'))))

            seg_t: dict[int, list[float]] = {s: [] for s in range(1, 6)}
            seg_p: dict[int, list[list[float]]] = {s: [] for s in range(1, 6)}
            seg_g: dict[int, list[list[float]]] = {s: [] for s in range(1, 6)}
            seg_a: dict[int, list[list[float]]] = {s: [] for s in range(1, 6)}
            for row in arows:
                s = int(row['frontend_segment'])
                t = float(row['time_s'])
                if row['px_m'] not in ('', 'nan', 'NaN'):
                    seg_t[s].append(t)
                    seg_p[s].append([float(row['px_m']), float(row['py_m'])])
                if row['imu_valid'] == 'True' and row['gx_radps'] not in ('', 'nan'):
                    seg_g[s].append([t, float(row['gx_radps']), float(row['gy_radps']), float(row['gz_radps'])])
                    seg_a[s].append([float(row['ax_mps2']), float(row['ay_mps2']), float(row['az_mps2'])])

            if any(len(seg_t[s]) < 200 for s in range(1, 6)):
                excluded_rows.append({
                    'id': tid, 'gait': g, 'imu_session': imu_session, 'status': '解析排除',
                    'has_align_table': has_table, 'reason': '某体节有效动捕帧不足200',
                })
                continue
            t0_all = max(min(seg_t[s]) for s in range(1, 6))
            t1_all = min(max(seg_t[s]) for s in range(1, 6))
            if t1_all < 5.0:
                excluded_rows.append({
                    'id': tid, 'gait': g, 'imu_session': imu_session, 'status': '解析排除',
                    'has_align_table': has_table, 'reason': '有效重叠时长不足5s',
                })
                continue

            tu = np.arange(max(-2.0, t0_all), t1_all, ENV_DT)
            Pu = np.zeros((len(tu), 5, 2), dtype=np.float64)
            for s in range(1, 6):
                ta = np.asarray(seg_t[s], dtype=np.float64)
                pa = np.asarray(seg_p[s], dtype=np.float64)
                Pu[:, s - 1, 0] = np.interp(tu, ta, pa[:, 0])
                Pu[:, s - 1, 1] = np.interp(tu, ta, pa[:, 1])

            m_rest = (tu >= -1.5) & (tu <= -0.2)
            L_all = Pu[:, 1:, :] - Pu[:, :-1, :]
            ang_all = np.unwrap(np.arctan2(L_all[..., 1], L_all[..., 0]), axis=0)
            j_all = np.rad2deg(ang_all[:, 1:] - ang_all[:, :-1])
            j_rest = np.median(j_all[m_rest], axis=0) if m_rest.sum() > 10 else np.zeros(3)

            com = Pu.mean(axis=1)
            spd_all = np.linalg.norm(np.gradient(com, ENV_DT, axis=0), axis=1)
            act = np.where((tu >= 1.0) & (spd_all > 0.06))[0]
            if len(act) < 300:
                excluded_rows.append({
                    'id': tid, 'gait': g, 'imu_session': imu_session, 'status': '解析排除',
                    'has_align_table': has_table, 'reason': '运动段有效帧不足300',
                })
                continue
            i0 = int(act[0])
            i1 = min(int(act[-1]), i0 + 1000)
            if i1 - i0 < 300:
                excluded_rows.append({
                    'id': tid, 'gait': g, 'imu_session': imu_session, 'status': '解析排除',
                    'has_align_table': has_table, 'reason': '切片窗口不足300帧',
                })
                continue

            hdg_all = ang_all.mean(axis=1)
            hdg_rest = float(np.median(hdg_all[m_rest])) if m_rest.sum() > 10 else float(hdg_all[i0])
            hdg_raw = hdg_all[i0:i1]
            c0, s0 = math.cos(-hdg_rest), math.sin(-hdg_rest)
            dxy = com[i0:i1] - com[i0:i0 + 1]
            x_al = c0 * dxy[:, 0] - s0 * dxy[:, 1]
            y_al = s0 * dxy[:, 0] + c0 * dxy[:, 1]
            hdg_al = hdg_raw - hdg_rest
            hdg_deg = np.rad2deg(hdg_al)

            com_al = np.column_stack([x_al, y_al])
            v_com = np.gradient(com_al, ENV_DT, axis=0)
            ch, sh = np.cos(hdg_al), np.sin(hdg_al)
            v_fwd_t = v_com[:, 0] * ch + v_com[:, 1] * sh
            v_lat_t = -v_com[:, 0] * sh + v_com[:, 1] * ch
            v_fwd = float(np.mean(v_fwd_t))
            v_lat_rms = float(np.sqrt(np.mean(v_lat_t * v_lat_t)))
            hdg_1f_deg, yaw_rate, phi0_deg = _fit_hdg_1f_slope_phase(hdg_deg, ENV_DT)
            j_delta3 = np.mean(j_all[i0:i1] - j_rest[None, :], axis=0)

            x9 = float(x_al[900]) if len(x_al) >= 901 else float('nan')
            y9 = float(y_al[900]) if len(y_al) >= 901 else float('nan')
            h9 = float(hdg_deg[900]) if len(hdg_deg) >= 901 else float('nan')

            tw = np.arange(i1 - i0, dtype=np.float64) * ENV_DT
            X13 = np.column_stack([
                np.sin(w * tw), np.cos(w * tw),
                np.sin(3.0 * w * tw), np.cos(3.0 * w * tw),
                np.ones_like(tw),
            ])

            if len(seg_g[3]) > 250:
                ga3 = np.asarray(seg_g[3], dtype=np.float64)
                aa3 = np.asarray(seg_a[3], dtype=np.float64)
                ms = (ga3[:, 0] >= -1.5) & (ga3[:, 0] <= -0.3)
                if ms.sum() >= 30:
                    static_acc_stds.append(np.std(aa3[ms], axis=0))
                    static_gyr_stds.append(np.std(ga3[ms, 1:4], axis=0))

            wz_t = np.full(i1 - i0, np.nan, dtype=np.float64)
            wz_5 = np.full((i1 - i0, 5), np.nan, dtype=np.float64)
            wz5_rms = np.full(5, np.nan, dtype=np.float64)
            th1_c: list[tuple[float, float]] = []
            for s in range(1, 6):
                if len(seg_g[s]) > 250:
                    ga = np.asarray(seg_g[s], dtype=np.float64)
                    aa = np.asarray(seg_a[s], dtype=np.float64)
                    gdir = aa.mean(axis=0)
                    gn = np.linalg.norm(gdir)
                    if gn > 1e-6:
                        gdir /= gn
                        wzi = np.interp(tu[i0:i1], ga[:, 0], -(ga[:, 1:4] @ gdir))
                        cv = np.gradient(ang_all[i0:i1, min(s - 1, 3)], ENV_DT)
                        if np.std(wzi) > 1e-4 and np.std(cv) > 1e-4 and np.corrcoef(wzi, cv)[0, 1] < 0.0:
                            wzi = -wzi
                        wz_5[:, s - 1] = wzi
                        wz5_rms[s - 1] = float(np.sqrt(np.mean(wzi * wzi)))
                        if s == 3:
                            wz_t = wzi
                        cf13, *_ = np.linalg.lstsq(X13, wzi, rcond=None)
                        th1_c.append((float(cf13[1] / w), float(-cf13[0] / w)))

            q_amp4 = None
            q_dphi3 = None
            if len(th1_c) == 5:
                qa, qp = [], []
                for k in range(4):
                    da1 = th1_c[k + 1][0] - th1_c[k][0]
                    db1 = th1_c[k + 1][1] - th1_c[k][1]
                    qa.append(float(np.rad2deg(np.hypot(da1, db1))))
                    qp.append(float(np.rad2deg(math.atan2(db1, da1))))
                q_amp4 = qa
                q_dphi3 = [_wrap_deg(qp[k + 1] - qp[k]) for k in range(3)]

            w3_s3 = _harmonic_amp(wz_t[:min(901, len(wz_t))], ENV_DT, 3.0 * GAIT_FREQ_HZ)
            by_gait[g].append({
                'id': tid,
                'imu_session': imu_session,
                'date': imu_session[:8],
                'note': reason.strip(),
                'cov': cov,
                't': tw,
                'x': x_al,
                'y': y_al,
                'hdg_deg': hdg_deg,
                'hdg_0_deg': float(hdg_deg[0]),
                'phi0_deg': phi0_deg,
                'v_fwd_t': v_fwd_t,
                'v_lat_t': v_lat_t,
                'v_fwd': v_fwd,
                'v_lat_rms': v_lat_rms,
                'yaw_rate': yaw_rate,
                'hdg_1f_deg': hdg_1f_deg,
                'x9': x9,
                'y9': y9,
                'h9': h9,
                'j_delta3': j_delta3,
                'wz_t': wz_t,
                'wz_5': wz_5,
                'wz5_rms': wz5_rms,
                'w3_S3': w3_s3,
                'q_amp4': q_amp4,
                'q_dphi3': q_dphi3,
            })
            included_rows.append({'id': tid, 'gait': g, 'date': imu_session[:8]})

    imu_static_noise = {
        'n_static_segments': len(static_acc_stds),
        'acc_std_mps2_median': (
            np.median(np.stack(static_acc_stds), axis=0).round(4).tolist()
            if static_acc_stds else [0.4586, 0.1272, 0.1030]
        ),
        'gyr_std_radps_median': (
            np.median(np.stack(static_gyr_stds), axis=0).round(5).tolist()
            if static_gyr_stds else [0.0118, 0.03975, 0.02274]
        ),
    }
    exclusion_audit = {
        'total_index_rows': total_rows,
        'n_included': len(included_rows),
        'n_excluded': len(excluded_rows),
        'excluded_trials': excluded_rows,
        'note': '待复核试次沿用数据集原始对齐筛选结论，不参与标定或评估，全部保留追溯。',
    }
    data = _assemble_dataset_from_trials(by_gait, fp, imu_static_noise, exclusion_audit)
    if cpath is not None:
        _serialize_dataset_cache(data, cpath)

    print(
        f'[Dataset v5] parsed {len(included_rows)}/{total_rows} trials '
        f'({len(excluded_rows)} excluded) in {time.perf_counter() - t0:.2f}s'
    )
    for g in GAIT_ORDER:
        sg = data['gaits'][g]
        print(
            f"  {g}: all={sg['n_trials']:2d} tr={sg['train']['n_trials']:2d} te={sg['test']['n_trials']:2d} "
            f"rep={sg['rep']['id']} (test) | v={sg['v_fwd_mean']:.3f} vl={sg['v_lat_rms_mean']:.3f} "
            f"yr={sg['yaw_rate_mean']:+.2f} h1={sg['hdg_1f_mean']:.2f}° h0={sg['hdg_0_mean']:+.2f}° "
            f"w3S3={sg['w3_S3_mean']:.2f} w5={np.round(sg['wz5_rms_mean'], 2).tolist()} | "
            f"drift_r={sg['drift']['corr_idx_v']:+.3f}"
        )
    return data
