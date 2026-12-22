"""Strict statistical validation, multi-dimensional coverage, CRPS, Energy Distance, and ablation."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from serpworm.sim2real.dataset import ENV_DT, GAIT_FREQ_HZ, GAIT_ORDER

# chi^2_0.95 critical values for 2D & 3D Mahalanobis ellipses/ellipsoids
CHI2_95_2D = 5.991464547107979
CHI2_95_3D = 7.814727903251179


def compute_mahalanobis_coverage_pct(
    sim_pts: np.ndarray,
    real_pts: np.ndarray,
    *,
    chi2_thresh: float | None = None,
    ridge: float = 1e-8,
) -> float:
    """Return % of real_pts inside the 95% Mahalanobis ellipse/ellipsoid of sim_pts."""
    S = np.asarray(sim_pts, dtype=np.float64)
    R = np.asarray(real_pts, dtype=np.float64)
    if S.ndim == 1:
        S = S[:, None]
    if R.ndim == 1:
        R = R[:, None]
    mask_r = np.all(np.isfinite(R), axis=1)
    R = R[mask_r]
    S = S[np.all(np.isfinite(S), axis=1)]
    if len(R) == 0 or len(S) < S.shape[1] + 2:
        return float('nan')
    d = S.shape[1]
    if chi2_thresh is None:
        chi2_thresh = CHI2_95_2D if d == 2 else (CHI2_95_3D if d == 3 else 3.841458820694124)
    mu = S.mean(axis=0)
    cov = np.cov(S.T, ddof=1)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)
    cov = cov + np.eye(d, dtype=np.float64) * max(ridge, 1e-12 * float(np.trace(cov) / max(d, 1)))
    inv_cov = np.linalg.inv(cov)
    diff = R - mu[None, :]
    d2 = np.einsum('ni,ij,nj->n', diff, inv_cov, diff)
    return float(100.0 * np.mean(d2 <= chi2_thresh))


def compute_empirical_crps(sim_samples: np.ndarray, real_obs: np.ndarray) -> float:
    """Empirical CRPS averaged over real observations: E|X-y| - 0.5 E|X-X'|."""
    X = np.asarray(sim_samples, dtype=np.float64)
    Y = np.asarray(real_obs, dtype=np.float64)
    X = X[np.isfinite(X)]
    Y = Y[np.isfinite(Y)]
    if len(X) < 2 or len(Y) == 0:
        return float('nan')
    term1 = float(np.mean(np.abs(X[:, None] - Y[None, :])))
    # Exact O(M log M) pairwise average |X_i - X_j|
    Xs = np.sort(X)
    m = len(Xs)
    idx = np.arange(m, dtype=np.float64)
    term2 = float((2.0 / (m * m)) * np.sum((2.0 * idx - m + 1.0) * Xs))
    return float(term1 - 0.5 * term2)


def compute_2d_energy_distance(sim_xy: np.ndarray, real_xy: np.ndarray) -> float:
    """Empirical Energy Distance D_E(X, Y) = 2 E||X-Y|| - E||X-X'|| - E||Y-Y'|| (m)."""
    X = np.asarray(sim_xy, dtype=np.float64)
    Y = np.asarray(real_xy, dtype=np.float64)
    X = X[np.all(np.isfinite(X), axis=1)]
    Y = Y[np.all(np.isfinite(Y), axis=1)]
    if len(X) < 2 or len(Y) < 2:
        return float('nan')
    d_xy = np.linalg.norm(X[:, None, :] - Y[None, :, :], axis=-1).mean()
    d_xx = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1).mean()
    d_yy = np.linalg.norm(Y[:, None, :] - Y[None, :, :], axis=-1).mean()
    ed_sq = max(0.0, float(2.0 * d_xy - d_xx - d_yy))
    return float(math.sqrt(ed_sq))


def _phase_align_pair(real_sig: np.ndarray, sim_sig: np.ndarray, dt_s: float) -> tuple[float, float]:
    """Circularly phase-align one periodic waveform over <= 1 period and return (r, rmse)."""
    n = min(len(real_sig), len(sim_sig), 901)
    if n < 120:
        return float('nan'), float('nan')
    r_w = real_sig[:n]
    s_w = sim_sig[:n]
    if not (np.all(np.isfinite(r_w)) and np.all(np.isfinite(s_w))):
        return float('nan'), float('nan')
    max_lag = int(round((1.0 / GAIT_FREQ_HZ) / dt_s))
    best_rmse = float('inf')
    best_r = float('nan')
    for lag in range(0, min(max_lag, n // 2)):
        rs = r_w[:n - lag]
        ss = s_w[lag:n]
        rmse = float(np.sqrt(np.mean((rs - ss) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_r = float(np.corrcoef(rs, ss)[0, 1]) if np.std(rs) > 1e-6 and np.std(ss) > 1e-6 else 0.0
    return best_r, best_rmse


def _fast_all_test_waveforms(
    test_trials: list[dict[str, Any]],
    mc_wz_t: np.ndarray,
    mc_v_t: np.ndarray,
) -> dict[str, Any]:
    """Fast phase-aligned (r, RMSE) over ALL held-out test trials x ALL MC draws."""
    wz_rs, wz_rmses = [], []
    v_rs, v_rmses = [], []
    # Match exact 100 Hz grid downsampled 2x (50 Hz) for O(10 ms) exact 1-period lag search
    n_period_50 = int(round((1.0 / GAIT_FREQ_HZ) / (2.0 * ENV_DT)))
    mc_w_50 = mc_wz_t[:, :901:2]
    mc_v_50 = mc_v_t[:, :901:2]
    for tr in test_trials:
        rw_full = tr['wz_t']
        rv_full = tr['v_fwd_t']
        n50 = min(mc_w_50.shape[1], len(rw_full[:901:2]))
        if n50 < n_period_50 + 60:
            continue
        rw = rw_full[:901:2][:n50]
        rv = rv_full[:901:2][:n50]
        has_w = bool(np.all(np.isfinite(rw)))
        has_v = bool(np.all(np.isfinite(rv)))
        if has_w:
            # Find best circular lag per MC draw in one vectorized pass
            best_rmse = np.full(mc_w_50.shape[0], np.inf, dtype=np.float64)
            best_lag = np.zeros(mc_w_50.shape[0], dtype=np.int64)
            for lag in range(n_period_50):
                diff = mc_w_50[:, lag:lag + (n50 - n_period_50)] - rw[None, :n50 - n_period_50]
                rmse = np.sqrt(np.mean(diff * diff, axis=1))
                upd = rmse < best_rmse
                best_rmse[upd] = rmse[upd]
                best_lag[upd] = lag
            for mi in range(mc_w_50.shape[0]):
                lg = int(best_lag[mi])
                ss = mc_w_50[mi, lg:lg + (n50 - n_period_50)]
                rr = rw[:n50 - n_period_50]
                r_val = float(np.corrcoef(rr, ss)[0, 1]) if np.std(rr) > 1e-6 and np.std(ss) > 1e-6 else 0.0
                wz_rs.append(r_val)
                wz_rmses.append(float(best_rmse[mi]))
        if has_v:
            best_rmse = np.full(mc_v_50.shape[0], np.inf, dtype=np.float64)
            best_lag = np.zeros(mc_v_50.shape[0], dtype=np.int64)
            for lag in range(n_period_50):
                diff = mc_v_50[:, lag:lag + (n50 - n_period_50)] - rv[None, :n50 - n_period_50]
                rmse = np.sqrt(np.mean(diff * diff, axis=1))
                upd = rmse < best_rmse
                best_rmse[upd] = rmse[upd]
                best_lag[upd] = lag
            for mi in range(mc_v_50.shape[0]):
                lg = int(best_lag[mi])
                ss = mc_v_50[mi, lg:lg + (n50 - n_period_50)]
                rr = rv[:n50 - n_period_50]
                r_val = float(np.corrcoef(rr, ss)[0, 1]) if np.std(rr) > 1e-6 and np.std(ss) > 1e-6 else 0.0
                v_rs.append(r_val)
                v_rmses.append(float(best_rmse[mi]))
    return {
        'n_pairs_wz': len(wz_rs),
        'wz_r_mean': float(np.mean(wz_rs)) if wz_rs else float('nan'),
        'wz_r_std': float(np.std(wz_rs)) if wz_rs else float('nan'),
        'wz_rmse_mean': float(np.mean(wz_rmses)) if wz_rmses else float('nan'),
        'wz_rmse_std': float(np.std(wz_rmses)) if wz_rmses else float('nan'),
        'v_r_mean': float(np.mean(v_rs)) if v_rs else float('nan'),
        'v_r_std': float(np.std(v_rs)) if v_rs else float('nan'),
        'v_rmse_mean': float(np.mean(v_rmses)) if v_rmses else float('nan'),
        'v_rmse_std': float(np.std(v_rmses)) if v_rmses else float('nan'),
    }


def _safe_ratio(num: float, den: float) -> float:
    return float(num / den) if den > 1e-9 else float('nan')


def _safe_z(mc_mean: float, nom: float, mc_std: float, n_mc: int) -> float:
    se = mc_std / math.sqrt(max(n_mc, 1))
    return float((mc_mean - nom) / se) if se > 1e-9 else 0.0


def compute_v5_metrics(
    data: dict[str, Any],
    mc_suite: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute strict held-out/zero-shot metrics including 2D/3D coverage, CRPS, Energy Dist & centering z."""
    metrics: dict[str, dict[str, Any]] = {}
    for g in GAIT_ORDER:
        sg = data['gaits'][g]
        te_tr = sg['test_trials']
        te = sg['test']
        mc = mc_suite[g]
        n_mc = int(mc['n_mc_valid'])

        real_x9 = np.asarray([t['x9'] for t in te_tr], dtype=np.float64)
        real_y9 = np.asarray([t['y9'] for t in te_tr], dtype=np.float64)
        real_h9 = np.asarray([t['h9'] for t in te_tr], dtype=np.float64)
        real_v = np.asarray([t['v_fwd'] for t in te_tr], dtype=np.float64)
        real_vl = np.asarray([t['v_lat_rms'] for t in te_tr], dtype=np.float64)
        real_yr = np.asarray([t['yaw_rate'] for t in te_tr], dtype=np.float64)
        real_w5 = np.asarray([t['wz5_rms'] for t in te_tr if np.all(np.isfinite(t['wz5_rms']))], dtype=np.float64)

        sim_x9 = mc['mc_x'][:, 900]
        sim_y9 = mc['mc_y'][:, 900]
        sim_h9 = mc['mc_hdg_deg'][:, 900]
        sim_v = mc['mc_v_fwd']
        sim_vl = mc['mc_v_lat']
        sim_yr = mc['mc_yr']
        sim_w5 = mc['mc_wz5_rms']

        # Strictly held-out test means
        rt_v_mean = float(real_v.mean())
        rt_v_std = float(real_v.std(ddof=1)) if len(real_v) > 1 else 0.0
        rt_vl_mean = float(real_vl.mean())
        rt_vl_std = float(real_vl.std(ddof=1)) if len(real_vl) > 1 else 0.0
        rt_yr_mean = float(real_yr.mean())
        rt_yr_std = float(real_yr.std(ddof=1)) if len(real_yr) > 1 else 0.0
        m9 = np.isfinite(real_x9) & np.isfinite(real_y9) & np.isfinite(real_h9)
        rt_x9_std = float(real_x9[m9].std(ddof=1)) if m9.sum() > 1 else 0.0
        rt_y9_std = float(real_y9[m9].std(ddof=1)) if m9.sum() > 1 else 0.0
        rt_h9_std = float(real_h9[m9].std(ddof=1)) if m9.sum() > 1 else 0.0
        rt_w5_mean = real_w5.mean(axis=0) if len(real_w5) else np.full(5, np.nan)

        mc_v_mean, mc_v_std = float(sim_v.mean()), float(sim_v.std(ddof=1))
        mc_vl_mean, mc_vl_std = float(sim_vl.mean()), float(sim_vl.std(ddof=1))
        mc_yr_mean, mc_yr_std = float(sim_yr.mean()), float(sim_yr.std(ddof=1))
        mc_x9_mean, mc_x9_std = float(sim_x9.mean()), float(sim_x9.std(ddof=1))
        mc_y9_mean, mc_y9_std = float(sim_y9.mean()), float(sim_y9.std(ddof=1))
        mc_h9_mean, mc_h9_std = float(sim_h9.mean()), float(sim_h9.std(ddof=1))
        mc_w5_mean = sim_w5.mean(axis=0)
        mc_w5_std = sim_w5.std(axis=0, ddof=1)

        # True multi-dimensional 95% Mahalanobis coverages (plus legacy 1D diagnostic)
        cov_2d_xy9 = compute_mahalanobis_coverage_pct(
            np.column_stack([sim_x9, sim_y9]),
            np.column_stack([real_x9, real_y9]),
            chi2_thresh=CHI2_95_2D,
        )
        cov_3d_xyh9 = compute_mahalanobis_coverage_pct(
            np.column_stack([sim_x9, sim_y9, sim_h9]),
            np.column_stack([real_x9, real_y9, real_h9]),
            chi2_thresh=CHI2_95_3D,
        )
        cov_2d_y9_v = compute_mahalanobis_coverage_pct(
            np.column_stack([sim_y9, sim_v]),
            np.column_stack([real_y9, real_v]),
            chi2_thresh=CHI2_95_2D,
        )
        lo_y, hi_y = mc_y9_mean - 2.0 * mc_y9_std, mc_y9_mean + 2.0 * mc_y9_std
        cov_1d_y9 = float(100.0 * np.mean((real_y9[m9] >= lo_y) & (real_y9[m9] <= hi_y))) if m9.sum() else float('nan')

        # All-held-out x all-MC waveform fidelity (zero cherry-picking)
        wf = _fast_all_test_waveforms(te_tr, mc['mc_wz_t'], mc['mc_v_fwd_t'])
        rep = sg['rep']
        rep_wz_r, rep_wz_rmse = _phase_align_pair(rep['wz_t'], mc['nom_wz_t'], ENV_DT)

        metrics[g] = {
            'role': sg['role'],
            'n_real_all': int(sg['n_trials']),
            'n_real_train': int(sg['train']['n_trials']),
            'n_real_test': int(te['n_trials']),
            'n_real_test_9s': int(m9.sum()),
            'n_mc_valid': n_mc,
            'rep_test_id': rep['id'],
            # Held-out real stats
            'real_test_v_mean': rt_v_mean,
            'real_test_v_std': rt_v_std,
            'real_test_v_lat_mean': rt_vl_mean,
            'real_test_v_lat_std': rt_vl_std,
            'real_test_yr_mean': rt_yr_mean,
            'real_test_yr_std': rt_yr_std,
            'real_test_hdg_1f_mean': float(te['hdg_1f_mean']),
            'real_test_hdg_0_mean': float(te['hdg_0_mean']),
            'real_test_hdg_9s_mean': float(te['hdg_9s_mean']),
            'real_test_hdg_9s_std': rt_h9_std,
            'real_test_x9_mean': float(te['x9_mean']),
            'real_test_x9_std': rt_x9_std,
            'real_test_y9_mean': float(te['y9_mean']),
            'real_test_y9_std': rt_y9_std,
            'real_test_wz5_mean': rt_w5_mean.tolist(),
            'real_test_wz5_std': (real_w5.std(axis=0, ddof=1) if len(real_w5) > 1 else np.zeros(5)).tolist(),
            'real_test_w3_S3_mean': float(te['w3_S3_mean']),
            'real_all_v_mean': float(sg['v_fwd_mean']),
            'real_all_v_lat_mean': float(sg['v_lat_rms_mean']),
            'real_all_yr_mean': float(sg['yaw_rate_mean']),
            'real_all_hdg_1f_mean': float(sg['hdg_1f_mean']),
            'real_all_wz5_mean': sg['wz5_rms_mean'],
            # Nominal & MC stats
            'nom_v': float(mc['nom_v_fwd']),
            'nom_v_lat': float(mc['nom_v_lat']),
            'nom_yr': float(mc['nom_yr']),
            'nom_hdg_1f': float(mc['nom_hdg_1f']),
            'nom_hdg_0': float(mc['nom_hdg_0']),
            'nom_hdg_9s': float(mc['nom_hdg_9s']),
            'nom_x9': float(mc['nom_x9']),
            'nom_y9': float(mc['nom_y9']),
            'nom_w3_S3': float(mc['nom_w3_S3']),
            'mc_v_mean': mc_v_mean,
            'mc_v_std': mc_v_std,
            'mc_v_lat_mean': mc_vl_mean,
            'mc_v_lat_std': mc_vl_std,
            'mc_yr_mean': mc_yr_mean,
            'mc_yr_std': mc_yr_std,
            'mc_hdg_1f_mean': float(mc['mc_hdg_1f'].mean()),
            'mc_hdg_1f_std': float(mc['mc_hdg_1f'].std(ddof=1)),
            'mc_hdg_0_mean': float(mc['mc_hdg_0'].mean()),
            'mc_hdg_9s_mean': mc_h9_mean,
            'mc_hdg_9s_std': mc_h9_std,
            'mc_x9_mean': mc_x9_mean,
            'mc_x9_std': mc_x9_std,
            'mc_y9_mean': mc_y9_mean,
            'mc_y9_std': mc_y9_std,
            'mc_wz5_mean': mc_w5_mean.tolist(),
            'mc_wz5_std': mc_w5_std.tolist(),
            'mc_w3_S3_mean': float(mc['mc_w3_S3'].mean()),
            # Accuracy strictly vs held-out test set
            'nom_v_err_pct': float(100.0 * abs(mc['nom_v_fwd'] - rt_v_mean) / max(abs(rt_v_mean), 1e-9)),
            'test_v_err_pct': float(100.0 * abs(mc_v_mean - rt_v_mean) / max(abs(rt_v_mean), 1e-9)),
            'all_v_err_pct': float(100.0 * abs(mc_v_mean - sg['v_fwd_mean']) / max(abs(sg['v_fwd_mean']), 1e-9)),
            'test_v_lat_err_pct': float(100.0 * abs(mc_vl_mean - rt_vl_mean) / max(abs(rt_vl_mean), 1e-9)),
            'test_yr_err_deg_s': float(abs(mc_yr_mean - rt_yr_mean)),
            'test_hdg_1f_err_deg': float(abs(float(mc['mc_hdg_1f'].mean()) - float(te['hdg_1f_mean']))),
            'test_hdg_9s_err_deg': float(abs(mc_h9_mean - float(te['hdg_9s_mean']))),
            'test_wz5_mae': float(np.mean(np.abs(mc_w5_mean - rt_w5_mean))),
            # Multi-dimensional coverage (truthful!)
            'cov_2d_xy9_pct': cov_2d_xy9,
            'cov_3d_xyh9_pct': cov_3d_xyh9,
            'cov_2d_y9_v_pct': cov_2d_y9_v,
            'cov_1d_y9_pct_diag_only': cov_1d_y9,
            # Dispersion ratios (target ~ 1.0)
            'disp_ratio': {
                'v_fwd': _safe_ratio(mc_v_std, rt_v_std),
                'v_lat': _safe_ratio(mc_vl_std, rt_vl_std),
                'yr': _safe_ratio(mc_yr_std, rt_yr_std),
                'x9': _safe_ratio(mc_x9_std, rt_x9_std),
                'y9': _safe_ratio(mc_y9_std, rt_y9_std),
                'h9': _safe_ratio(mc_h9_std, rt_h9_std),
            },
            # Proper scoring rules
            'crps': {
                'v_fwd': compute_empirical_crps(sim_v, real_v),
                'yr': compute_empirical_crps(sim_yr, real_yr),
                'x9': compute_empirical_crps(sim_x9, real_x9),
                'y9': compute_empirical_crps(sim_y9, real_y9),
                'h9': compute_empirical_crps(sim_h9, real_h9),
            },
            'energy_dist_xy9_m': compute_2d_energy_distance(
                np.column_stack([sim_x9, sim_y9]),
                np.column_stack([real_x9, real_y9]),
            ),
            # MC centering bias check
            'mc_nom_z': {
                'v_fwd': _safe_z(mc_v_mean, float(mc['nom_v_fwd']), mc_v_std, n_mc),
                'yr': _safe_z(mc_yr_mean, float(mc['nom_yr']), mc_yr_std, n_mc),
                'y9': _safe_z(mc_y9_mean, float(mc['nom_y9']), mc_y9_std, n_mc),
                'h9': _safe_z(mc_h9_mean, float(mc['nom_hdg_9s']), mc_h9_std, n_mc),
            },
            # Waveform fidelity across ALL held-out test trials x ALL MC draws
            'wave_all_test': wf,
            'wave_rep_test_wz_r': rep_wz_r,
            'wave_rep_test_wz_rmse': rep_wz_rmse,
        }
    return metrics


def _get_git_sha(repo_root: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=str(repo_root) if repo_root is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return 'unknown'


def _sha256_file(path: Path | None) -> str:
    if path is None or not path.is_file():
        return 'unknown'
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _recompute_v4_ablation(
    repo_root: Path,
    data: dict[str, Any],
) -> dict[str, Any]:
    """Load v2, v3, and v4.1 historical reports and recompute v4.1 true 2D coverage apples-to-apples."""
    ab: dict[str, Any] = {'v2': {}, 'v3': {}, 'v4_1': {}}
    v3_path = repo_root / 'runs' / 'real5seg_sim2real_v3' / 'calibration_report_v3.json'
    v4_path = repo_root / 'runs' / 'real5seg_sim2real_v4' / 'calibration_report_v4.json'
    v4_cache_path = repo_root / 'runs' / 'real5seg_sim2real_v4' / 'mc_rollout_cache_v4.npz'

    if v3_path.is_file():
        v3 = json.loads(v3_path.read_text(encoding='utf-8'))
        for g in GAIT_ORDER:
            mg = v3['metrics'][g]
            rt_v = data['gaits'][g]['test']['v_fwd_mean']
            rt_vl = data['gaits'][g]['test']['v_lat_rms_mean']
            rt_w5 = np.asarray(data['gaits'][g]['test']['wz5_rms_mean'], dtype=np.float64)
            ab['v3'][g] = {
                'v_err_pct': float(100.0 * abs(mg['mc_v_mean'] - rt_v) / max(abs(rt_v), 1e-9)),
                'v_lat_err_pct': float(100.0 * abs(mg['mc_v_lat_mean'] - rt_vl) / max(abs(rt_vl), 1e-9)),
                'wz5_mae': float(np.mean(np.abs(np.asarray(mg['mc_wz5_mean']) - rt_w5))),
                'mc_v_mean': float(mg['mc_v_mean']),
                'mc_v_lat_mean': float(mg['mc_v_lat_mean']),
            }
            ab['v2'][g] = {
                'v_err_pct': float(100.0 * abs(mg['v2_v'] - rt_v) / max(abs(rt_v), 1e-9)),
                'v_lat_err_pct': float(100.0 * abs(mg['v2_v_lat'] - rt_vl) / max(abs(rt_vl), 1e-9)),
                'wz5_mae': float(np.mean(np.abs(np.asarray(mg['v2_wz5']) - rt_w5))),
                'mc_v_mean': float(mg['v2_v']),
                'mc_v_lat_mean': float(mg['v2_v_lat']),
            }

    if v4_path.is_file():
        v4 = json.loads(v4_path.read_text(encoding='utf-8'))
        z4 = np.load(v4_cache_path, allow_pickle=False) if v4_cache_path.is_file() else None
        for g in GAIT_ORDER:
            mg = v4['metrics'][g]
            te_tr = data['gaits'][g]['test_trials']
            rt_v = data['gaits'][g]['test']['v_fwd_mean']
            rt_vl = data['gaits'][g]['test']['v_lat_rms_mean']
            rt_w5 = np.asarray(data['gaits'][g]['test']['wz5_rms_mean'], dtype=np.float64)
            cov_xy9 = float('nan')
            cov_y9_v = float('nan')
            if z4 is not None and f'{g}_mc_x' in z4.files:
                sx = z4[f'{g}_mc_x'][:, 900]
                sy = z4[f'{g}_mc_y'][:, 900]
                rx = np.asarray([t['x9'] for t in te_tr], dtype=np.float64)
                ry = np.asarray([t['y9'] for t in te_tr], dtype=np.float64)
                rv = np.asarray([t['v_fwd'] for t in te_tr], dtype=np.float64)
                sv = sx / 9.0
                cov_xy9 = compute_mahalanobis_coverage_pct(np.column_stack([sx, sy]), np.column_stack([rx, ry]))
                cov_y9_v = compute_mahalanobis_coverage_pct(np.column_stack([sy, sv]), np.column_stack([ry, rv]))
            ab['v4_1'][g] = {
                'v_err_pct': float(100.0 * abs(mg['mc_v_mean'] - rt_v) / max(abs(rt_v), 1e-9)),
                'v_lat_err_pct': float(100.0 * abs(mg['mc_v_lat_mean'] - rt_vl) / max(abs(rt_vl), 1e-9)),
                'wz5_mae': float(np.mean(np.abs(np.asarray(mg['mc_wz5_mean']) - rt_w5))),
                'mc_v_mean': float(mg['mc_v_mean']),
                'mc_v_lat_mean': float(mg['mc_v_lat_mean']),
                'cov_2d_xy9_pct': cov_xy9,
                'cov_2d_y9_v_pct': cov_y9_v,
                'note': 'v4.1 used 29-D replay+3-zone friction trained on odd F30/F40/L30',
            }
    return ab


def build_v5_ablation_and_report(
    *,
    repo_root: Path,
    data: dict[str, Any],
    cal: dict[str, Any],
    metrics: dict[str, dict[str, Any]],
    n_mc: int,
    script_path: Path | None = None,
) -> dict[str, Any]:
    """Assemble full provenance-tracked calibration_report_v5.json dict."""
    ablation = _recompute_v4_ablation(repo_root, data)
    ablation['v5'] = {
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
    params_sha = hashlib.sha256(
        json.dumps(cal.get('params15', cal.get('params14', []))).encode('utf-8')
    ).hexdigest()[:16]
    drift_summary = {g: data['gaits'][g]['drift'] for g in GAIT_ORDER}
    max_abs_z = max(
        abs(float(metrics[g]['mc_nom_z'][k]))
        for g in GAIT_ORDER
        for k in ('v_fwd', 'yr', 'y9', 'h9')
    )
    summary_4gait = {
        'mean_test_v_err_pct': float(np.mean([metrics[g]['test_v_err_pct'] for g in GAIT_ORDER])),
        'mean_test_v_lat_err_pct': float(np.mean([metrics[g]['test_v_lat_err_pct'] for g in GAIT_ORDER])),
        'mean_test_wz5_mae': float(np.mean([metrics[g]['test_wz5_mae'] for g in GAIT_ORDER])),
        'mean_cov_2d_xy9_pct': float(np.mean([metrics[g]['cov_2d_xy9_pct'] for g in GAIT_ORDER])),
        'mean_cov_2d_y9_v_pct': float(np.mean([metrics[g]['cov_2d_y9_v_pct'] for g in GAIT_ORDER])),
        'mean_cov_3d_xyh9_pct': float(np.mean([metrics[g]['cov_3d_xyh9_pct'] for g in GAIT_ORDER])),
        'mean_energy_dist_xy9_m': float(np.mean([metrics[g]['energy_dist_xy9_m'] for g in GAIT_ORDER])),
        'max_abs_mc_nom_z': float(max_abs_z),
    }
    return {
        'calibration_version': 'v5_2_true_dynamics_openloop_wood_board',
        'provenance': {
            'git_sha': _get_git_sha(repo_root),
            'script_sha256': _sha256_file(script_path),
            'params_sha256': params_sha,
            'zip_fingerprint': data['zip_fingerprint'],
        },
        'command_model': 'pure_openloop_sine_A30_A40_dphi60_zero_ramp_zero_replay',
        'friction_model': 'uniform_wood_coulomb_consistent_pivot_eq_mu',
        'observation_model': 'even_plates_vicon_marker_odd_plates_imu_gyro',
        'split_scheme': data['split_scheme'],
        'dataset_exclusion_audit': data['exclusion_audit'],
        'temporal_drift_diagnostics': drift_summary,
        'gait_freq_hz': GAIT_FREQ_HZ,
        'n_mc_per_gait': int(n_mc),
        'imu_static_noise': data['imu_static_noise'],
        'calibrated_params': cal,
        'summary_4gait': summary_4gait,
        'metrics': metrics,
        'ablation_heldout_test_split': ablation,
    }


def save_v5_cache(
    cache_path: Path,
    mc_suite: dict[str, dict[str, Any]],
    report: dict[str, Any],
) -> None:
    """Save versioned MC rollout cache with full provenance metadata."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        'metadata_json': np.array(json.dumps({
            'schema_version': 'v5.2',
            'provenance': report['provenance'],
            'n_mc_per_gait': report['n_mc_per_gait'],
            'split_scheme': report['split_scheme'],
        }, ensure_ascii=False))
    }
    for g in GAIT_ORDER:
        mc = mc_suite[g]
        for key in (
            'nom_x', 'nom_y', 'nom_hdg_deg', 'nom_v_fwd_t', 'nom_wz_t', 'nom_wz5_rms',
            'mc_x', 'mc_y', 'mc_hdg_deg', 'mc_v_fwd_t', 'mc_wz_t', 'mc_wz5_rms',
            'mc_v_fwd', 'mc_v_lat', 'mc_yr', 'mc_hdg_1f', 'mc_hdg_0', 'mc_w3_S3',
        ):
            arrays[f'{g}_{key}'] = np.asarray(mc[key], dtype=np.float64)
    np.savez_compressed(cache_path, **arrays)
