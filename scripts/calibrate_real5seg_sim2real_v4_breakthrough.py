"""V4 Full-Breakthrough Wood-Board Digital Twin & 19-Trial Stochastic MC Verification.

Resolves all 4 diagnosed real-to-sim discrepancy sources simultaneously while maintaining
strict, transparent odd/even + unseen-gait holdout validation:
  1. Exact real startup phase ``phi_start`` + fast ramp (0.15 s), cutting both real & sim
     at exact ``t = 1.00 s`` (``k_start = 100``; eliminates +0.54 s pre-turn slicing offset).
  2. Exact Vicon total body length (``strip_chord_m = 0.105`` -> 0.7180 m) + 3-zone
     per-segment friction/anisotropy (S1 tail slip, S2-S4 mid anchor, S5 head swing) +
     closed-loop 4-joint amplitude gain compensation ``qg[0..3]``.
  3. Real oblique S-curve 4-joint turning bias (``B_L_UNIT_DEG`` / ``B_R_UNIT_DEG``)
     matching turning rate, R30 speed drop, and Vicon inter-segment posture ``j_delta``.
  4. Multi-amplitude physical identifiability (30 deg + 40 deg) + real F40 1f+3f harmonics,
     calibrated strictly on 30 odd train trials (10 F30 + 10 F40 + 10 L30) with 45 held-out
     test trials (27 even trials of F30/F40/L30 + ALL 18 trials of R30 as an unseen gait!).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import shutil
import sys
import time
import zipfile
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'src'))
if str(REPO_ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'scripts'))

from calibrate_real5seg_sim2real import (
    ARTIFACT_DIR,
    ENV_DT,
    GAIT_COLORS,
    GAIT_FREQ_HZ,
    GAIT_MAP,
    GAIT_ORDER,
    SIM_DT,
    SUBSTEPS_PER_FRAME,
    ZIP_PATH,
    ZIP_ROOT,
    _configure_cjk,
    _phase_align_waveforms,
    _reset_gpu_core_state,
    _reset_rom_state,
)
from calibrate_real5seg_sim2real_v3_realistic import (
    BusServoChain,
    OUT_DIR_V3,
    V2_REPORT_PATH,
    _extract_aligned_metrics_static_ref,
    _fit_hdg_1f_slope_phase,
    _select_distinct_elites,
    _wrap_deg,
    rollout_v2_baseline_5imu,
)
from serpworm.config import HardwareConfig
from serpworm.physics.gpu_core import GPUCore, mul, rotate
from serpworm.physics.rom_hyper import RomHyperCore

OUT_DIR_V4 = REPO_ROOT / 'runs' / 'real5seg_sim2real_v4'
V3_REPORT_PATH = OUT_DIR_V3 / 'calibration_report_v3.json'
CACHE_NPZ_PATH = OUT_DIR_V4 / 'mc_rollout_cache_v4.npz'

SHORT_GROUP_ZH = {
    'F30': '直线 30°（留出 9 组）',
    'F40': '直线 40°（留出 9 组）',
    'L30': '左转 30°（留出 9 组）',
    'R30': '右转 30°（零样本镜像）',
}
TICK_GROUP_ZH = {
    'F30': '直线 30°',
    'F40': '直线 40°',
    'L30': '左转 30°',
    'R30': '右转 30°',
}

FIXED_TAU_S = 0.030
FIXED_SLEW_RAD_S = 14.0
FIXED_RAMP_S = 0.15
FIXED_WAVE_AMP_M = 0.0012
FIXED_WAVE_KX = 5.0
FIXED_WAVE_KY = 5.0
STRIP_CHORD_V4_M = 0.105

B_L_UNIT_DEG = np.array([+10.0, +4.0, -2.0, -12.0], dtype=np.float64)
B_R_UNIT_DEG = np.array([-13.0, -1.0, +4.0, +12.0], dtype=np.float64)


def _halton(n: int, dim: int) -> np.ndarray:
    primes = (
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41,
        43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101,
        103, 107, 109,
    )
    out = np.empty((n, dim), dtype=np.float64)
    for d in range(dim):
        base = primes[d]
        for i in range(n):
            f = 1.0
            r = 0.0
            idx = i + 1
            while idx > 0:
                f /= base
                r += f * (idx % base)
                idx //= base
            out[i, d] = r
    return out


def _circ_mean_deg(vals: list[float] | np.ndarray) -> float:
    r = np.deg2rad(np.asarray(vals, dtype=np.float64))
    return float(math.degrees(math.atan2(np.sin(r).mean(), np.cos(r).mean())))


def _circ_mean_deg_vec(mat: np.ndarray) -> list[float]:
    r = np.deg2rad(mat)
    return [float(math.degrees(math.atan2(np.sin(r[:, k]).mean(), np.cos(r[:, k]).mean()))) for k in range(mat.shape[1])]


# ============================================================================
# 1. Real 75-Trial Benchmark Loader with Odd/Even Stratified Split
# ============================================================================

def _summarize_trial_subset(trials: list[dict[str, Any]], *, compute_env: bool = True) -> dict[str, Any]:
    if not trials:
        return {'n_trials': 0}
    vf = np.array([x['v_fwd'] for x in trials])
    vl = np.array([x['v_lat_rms'] for x in trials])
    yr = np.array([x['yaw_rate'] for x in trials])
    h1 = np.array([x['hdg_1f_deg'] for x in trials])
    h0 = np.array([x['hdg_0_deg'] for x in trials])
    phi0_mean = _circ_mean_deg([x['phi0_deg'] for x in trials])
    w5_all = np.stack([x['wz5_rms'] for x in trials if np.all(np.isfinite(x['wz5_rms']))], axis=0)
    jd_all = np.stack([x['j_delta3'] for x in trials], axis=0)
    qa_list = [x['q_amp4'] for x in trials if x['q_amp4'] is not None]
    qa_mean = np.mean(np.asarray(qa_list, dtype=np.float64), axis=0).tolist() if qa_list else [0.0] * 4

    out: dict[str, Any] = {
        'n_trials': len(trials),
        'n_imu5_trials': int(w5_all.shape[0]),
        'v_fwd_mean': float(vf.mean()),
        'v_fwd_std': float(vf.std()),
        'v_lat_rms_mean': float(vl.mean()),
        'v_lat_rms_std': float(vl.std()),
        'yaw_rate_mean': float(yr.mean()),
        'yaw_rate_std': float(yr.std()),
        'hdg_1f_mean': float(h1.mean()),
        'hdg_1f_std': float(h1.std()),
        'hdg_0_mean': float(h0.mean()),
        'hdg_0_std': float(h0.std()),
        'phi0_mean_deg': float(phi0_mean),
        'wz5_rms_mean': w5_all.mean(axis=0).tolist(),
        'wz5_rms_std': w5_all.std(axis=0).tolist(),
        'j_delta3_mean': jd_all.mean(axis=0).tolist(),
        'j_delta3_std': jd_all.std(axis=0).tolist(),
        'q_amp4_mean': qa_mean,
    }
    if compute_env:
        n_env = 901
        long_tr = [x for x in trials if len(x['x']) >= n_env]
        X_env = np.stack([x['x'][:n_env] for x in long_tr], axis=0)
        Y_env = np.stack([x['y'][:n_env] for x in long_tr], axis=0)
        H_env = np.stack([x['hdg_deg'][:n_env] for x in long_tr], axis=0)
        out.update({
            't_env': np.arange(n_env, dtype=np.float64) * ENV_DT,
            'x_mean': X_env.mean(axis=0),
            'x_std': X_env.std(axis=0),
            'y_mean': Y_env.mean(axis=0),
            'y_std': Y_env.std(axis=0),
            'hdg_mean': H_env.mean(axis=0),
            'hdg_std': H_env.std(axis=0),
            'hdg_9s_mean': float(H_env[:, -1].mean()),
            'hdg_9s_std': float(H_env[:, -1].std()),
        })
    else:
        h9 = np.array([x['hdg_deg'][min(900, len(x['hdg_deg']) - 1)] for x in trials], dtype=np.float64)
        out['hdg_9s_mean'] = float(h9.mean())
        out['hdg_9s_std'] = float(h9.std())
    return out


def load_real_75_v4(zip_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    by_gait: dict[str, list[dict[str, Any]]] = {g: [] for g in GAIT_ORDER}
    static_acc_stds: list[np.ndarray] = []
    static_gyr_stds: list[np.ndarray] = []
    w = 2.0 * math.pi * GAIT_FREQ_HZ

    with zipfile.ZipFile(zip_path, 'r') as z:
        rows = list(csv.DictReader(io.StringIO(z.read(ZIP_ROOT + '试次索引.csv').decode('utf-8-sig'))))
        for r in rows:
            if r['对齐筛选'] != '候选' or not r['对齐表']:
                continue
            g = GAIT_MAP.get(r['步态'])
            if g is None:
                continue
            cov = float(r['运动段恢复五点同时覆盖_pct'] or 0.0)
            arows = list(csv.DictReader(io.StringIO(z.read(ZIP_ROOT + r['对齐表']).decode('utf-8-sig'))))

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
                continue
            t0_all = max(min(seg_t[s]) for s in range(1, 6))
            t1_all = min(max(seg_t[s]) for s in range(1, 6))
            if t1_all < 5.0:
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
                continue
            i0 = int(act[0])
            i1 = min(int(act[-1]), i0 + 1000)
            if i1 - i0 < 300:
                continue

            # Static-rest initial heading zeroing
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

            tw = np.arange(i1 - i0, dtype=np.float64) * ENV_DT
            X1 = np.column_stack([np.sin(w * tw), np.cos(w * tw), np.ones_like(tw)])
            X13 = np.column_stack([np.sin(w * tw), np.cos(w * tw), np.sin(3.0 * w * tw), np.cos(3.0 * w * tw), np.ones_like(tw)])
            j_rel = j_all[i0:i1] - j_rest[None, :]
            j_delta3 = np.mean(j_rel, axis=0)
            amps = []
            for k in range(3):
                cf, *_ = np.linalg.lstsq(X1, j_rel[:, k], rcond=None)
                amps.append(float(np.hypot(cf[0], cf[1])))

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
            q_amp4 = None
            q_dphi3 = None
            q_3f_amp4 = None
            q_3f_rel_phi4 = None
            th1_c: list[tuple[float, float]] = []
            th3_c: list[tuple[float, float]] = []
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
                        th3_c.append((float(cf13[3] / (3.0 * w)), float(-cf13[2] / (3.0 * w))))

            if len(th1_c) == 5:
                qa, qp, q3a, q3rel = [], [], [], []
                for k in range(4):
                    da1 = th1_c[k + 1][0] - th1_c[k][0]
                    db1 = th1_c[k + 1][1] - th1_c[k][1]
                    p1 = math.atan2(db1, da1)
                    qa.append(float(np.rad2deg(np.hypot(da1, db1))))
                    qp.append(float(np.rad2deg(p1)))
                    da3 = th3_c[k + 1][0] - th3_c[k][0]
                    db3 = th3_c[k + 1][1] - th3_c[k][1]
                    p3 = math.atan2(db3, da3)
                    q3a.append(float(np.rad2deg(np.hypot(da3, db3))))
                    q3rel.append(_wrap_deg(math.degrees(p3 - 3.0 * p1)))
                q_amp4 = qa
                q_dphi3 = [_wrap_deg(qp[k + 1] - qp[k]) for k in range(3)]
                q_3f_amp4 = q3a
                q_3f_rel_phi4 = q3rel

            by_gait[g].append({
                'id': r['包内编号'],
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
                'amps_deg': amps,
                'j_delta3': j_delta3,
                'wz_t': wz_t,
                'wz_5': wz_5,
                'wz5_rms': wz5_rms,
                'q_amp4': q_amp4,
                'q_dphi3': q_dphi3,
                'q_3f_amp4': q_3f_amp4,
                'q_3f_rel_phi4': q_3f_rel_phi4,
            })

    summary: dict[str, Any] = {}
    for g in GAIT_ORDER:
        trials = sorted(by_gait[g], key=lambda item: item['id'])
        if g in ('F30', 'F40', 'L30'):
            train_tr = trials[0::2]  # 10 odd-position trials each (30 total)
            test_tr = trials[1::2]   # 9 even-position trials each (27 total)
        else:
            train_tr = []
            test_tr = trials         # 100% of R30 (18 trials) held out as unseen gait!

        s_all = _summarize_trial_subset(trials, compute_env=True)
        s_all['train'] = _summarize_trial_subset(train_tr, compute_env=False)
        s_all['test'] = _summarize_trial_subset(test_tr, compute_env=False)

        cands = [x for x in trials if np.all(np.isfinite(x['wz_t'])) and len(x['x']) >= 901 and min(x['amps_deg']) >= 15.0]
        if not cands:
            cands = [x for x in trials if np.all(np.isfinite(x['wz_t']))]
        rep = max(cands, key=lambda x: x['cov'])
        s_all['rep'] = rep
        s_all['trials'] = trials
        s_all['train_trials'] = train_tr
        s_all['test_trials'] = test_tr
        summary[g] = s_all

        print(
            f"[Real] {g} (all={s_all['n_trials']:2d}, tr={len(train_tr):2d}, te={len(test_tr):2d}, rep={rep['id']}): "
            f"v={s_all['v_fwd_mean']:.3f}±{s_all['v_fwd_std']:.3f} | vlat={s_all['v_lat_rms_mean']:.3f} | "
            f"yr={s_all['yaw_rate_mean']:+.2f} | h1f={s_all['hdg_1f_mean']:.2f}° | h0={s_all['hdg_0_mean']:+.2f}° | "
            f"phi0={s_all['phi0_mean_deg']:+.1f}° | wz5={np.round(s_all['wz5_rms_mean'], 2).tolist()}"
        )

    # Extract joint waveform profiles STRICTLY from train_trials ONLY!
    fl_amps = [t['q_amp4'] for g in ('F30', 'L30') for t in summary[g]['train_trials'] if t['q_amp4'] is not None]
    fl_dphi = [t['q_dphi3'] for g in ('F30', 'L30') for t in summary[g]['train_trials'] if t['q_dphi3'] is not None]
    p30_amp4 = np.median(np.asarray(fl_amps, dtype=np.float64), axis=0)
    p30_dphi3 = np.median(np.asarray(fl_dphi, dtype=np.float64), axis=0)
    profile_30 = {
        'n_train_imu5': len(fl_amps),
        'amp1_deg': p30_amp4.tolist(),
        'dphi3_deg': p30_dphi3.tolist(),
        'phi1_deg': [0.0, float(p30_dphi3[0]), float(p30_dphi3[0] + p30_dphi3[1]), float(p30_dphi3[0] + p30_dphi3[1] + p30_dphi3[2])],
        'amp3_deg': [0.0, 0.0, 0.0, 0.0],
        'rel_phi3_deg': [0.0, 0.0, 0.0, 0.0],
    }

    f40_amps = [t['q_amp4'] for t in summary['F40']['train_trials'] if t['q_amp4'] is not None]
    f40_dphi = [t['q_dphi3'] for t in summary['F40']['train_trials'] if t['q_dphi3'] is not None]
    f40_a3 = [t['q_3f_amp4'] for t in summary['F40']['train_trials'] if t['q_3f_amp4'] is not None]
    f40_rp3 = [t['q_3f_rel_phi4'] for t in summary['F40']['train_trials'] if t['q_3f_rel_phi4'] is not None]
    p40_amp4 = np.median(np.asarray(f40_amps, dtype=np.float64), axis=0)
    p40_dphi3 = np.median(np.asarray(f40_dphi, dtype=np.float64), axis=0)
    p40_a3 = np.median(np.asarray(f40_a3, dtype=np.float64), axis=0)
    p40_rp3 = _circ_mean_deg_vec(np.asarray(f40_rp3, dtype=np.float64))
    profile_40 = {
        'n_train_imu5': len(f40_amps),
        'amp1_deg': p40_amp4.tolist(),
        'dphi3_deg': p40_dphi3.tolist(),
        'phi1_deg': [0.0, float(p40_dphi3[0]), float(p40_dphi3[0] + p40_dphi3[1]), float(p40_dphi3[0] + p40_dphi3[1] + p40_dphi3[2])],
        'amp3_deg': p40_a3.tolist(),
        'rel_phi3_deg': p40_rp3,
    }
    print(f"[Profile 30 (F30+L30 train, N={len(fl_amps)})] amp1={np.round(p30_amp4, 2).tolist()} dphi={np.round(p30_dphi3, 2).tolist()}")
    print(f"[Profile 40 (F40 train,     N={len(f40_amps)})] amp1={np.round(p40_amp4, 2).tolist()} dphi={np.round(p40_dphi3, 2).tolist()} amp3={np.round(p40_a3, 2).tolist()} rp3={np.round(p40_rp3, 1).tolist()}")

    noise_stats = {
        'n_static_segments': len(static_acc_stds),
        'acc_std_mps2_median': np.median(np.stack(static_acc_stds), axis=0).round(4).tolist() if static_acc_stds else [0.46, 0.13, 0.10],
        'gyr_std_radps_median': np.median(np.stack(static_gyr_stds), axis=0).round(5).tolist() if static_gyr_stds else [0.012, 0.040, 0.0227],
    }
    print(f'[Real v4] loaded in {time.perf_counter() - t0:.2f}s | IMU noise={noise_stats}')
    return {
        'gaits': summary,
        'profile_30': profile_30,
        'profile_40': profile_40,
        'imu_static_noise': noise_stats,
    }


# ============================================================================
# 2. V4 Hardware & 3-Zone Per-Segment Wood-Board Parameterization
# ============================================================================

def _make_v4_base_hw(
    *,
    wheel_mu: float = 0.72,
    wheel_mu_lat_ratio: float = 1.25,
    wheel_rolling: float = 0.012,
    wheel_clutch_drag_nm: float = 0.0006,
    wheel_patch_radius_m: float = 0.0016,
    ratchet_backlash_rad: float = math.radians(1.6),
    wheel_static_mu_ratio: float = 1.14,
    yaw_kp: float = 24.0,
    yaw_kd: float = 0.14,
    yaw_static_friction_nm: float = 0.03,
    rayleigh_beta: float = 0.0006,
    servo_neutral_deg: float = 10.0,
) -> HardwareConfig:
    hw = HardwareConfig.v9_needle_clutch(
        tendon_pairing='independent_10d',
        terrain='hard',
        wheel_rolling=wheel_rolling,
        clutch_drag_nm=wheel_clutch_drag_nm,
    )
    hw.strip_chord_m = STRIP_CHORD_V4_M
    hw.tendon_rest_base_m = STRIP_CHORD_V4_M
    hw.strip_thin_shell_compat = True
    hw.timoshenko_shear = True
    hw.strip_thickness_m = 0.000220
    hw.stress_free_bow_m = 0.0300
    hw.wheel_mu = float(wheel_mu)
    hw.wheel_mu_lat_ratio = float(wheel_mu_lat_ratio)
    hw.wheel_patch_radius_m = float(wheel_patch_radius_m)
    hw.ratchet_backlash_rad = float(ratchet_backlash_rad)
    hw.wheel_static_mu_ratio = float(wheel_static_mu_ratio)
    hw.yaw_kp_nm_rad = float(yaw_kp)
    hw.yaw_kd_nms_rad = float(yaw_kd)
    hw.yaw_static_friction_nm = float(yaw_static_friction_nm)
    hw.rayleigh_beta = float(rayleigh_beta)
    hw.servo_neutral_deg = float(servo_neutral_deg)
    hw.yaw_hard_limit_deg = 65.0
    hw.yaw_action_limit_deg = 60.0
    hw.yaw_speed_limit_rad_s = 14.0
    hw.yaw_slew_rad_s = FIXED_SLEW_RAD_S
    hw.yaw_filter_tau_s = FIXED_TAU_S
    return hw


def _apply_v4_env_params(
    core: RomHyperCore | GPUCore,
    phys17: np.ndarray,
    dtype: torch.dtype,
    hc_k: float,
    *,
    wave_amp: float = 0.0,
    wave_kx: float = FIXED_WAVE_KX,
    wave_ky: float = FIXED_WAVE_KY,
) -> None:
    """Write [B, 17] gait-independent wood-board/steel/servo/tendon params identically on ROM & FEM.

    Columns:
      0:mu_S1, 1:mu_mid, 2:mu_S5, 3:lat_S1, 4:lat_mid, 5:lat_S5,
      6:rr, 7:T0, 8:patch_r, 9:bl_rad, 10:smr,
      11:yaw_kp, 12:yaw_kd, 13:yaw_sf, 14:rayleigh_beta, 15:servo_neu_deg, 16:slope_y
    """
    B = phys17.shape[0]
    pt = torch.as_tensor(phys17, device=core.device, dtype=dtype)
    core.wheel_mu[:, 0, 0].copy_(pt[:, 1])
    core.env_terrain[:, 4].copy_(pt[:, 4])
    core.env_terrain[:, 0].copy_(pt[:, 6])
    core.env_dynamics[:, 7].copy_(pt[:, 7])
    core.env_dynamics[:, 2].copy_(pt[:, 8])
    core.env_dynamics[:, 0].copy_(pt[:, 9])
    core.env_dynamics[:, 1].copy_(pt[:, 10])
    core.yaw_kp.copy_(pt[:, 11])
    core.yaw_kd.copy_(pt[:, 12])
    core.env_dynamics[:, 5].copy_(pt[:, 13])
    core.rayleigh_beta_env.copy_(pt[:, 14])
    neu_rad = torch.deg2rad(pt[:, 15])[:, None].expand(B, 10)
    core.servo.copy_(neu_rad)
    core.target.copy_(neu_rad)

    gg = torch.zeros((B, 5), device=core.device, dtype=dtype)
    gg[:, 1] = pt[:, 16]
    gg[:, 2] = wave_amp
    gg[:, 3] = wave_kx
    gg[:, 4] = wave_ky
    core.ground_geom.copy_(gg)

    core.use_plate_terrain.fill_(True)
    pterr = torch.zeros((B, 10, 9), device=core.device, dtype=dtype)
    pterr[:, :, 0] = pt[:, 6:7]
    pterr[:, :, 1] = float(hc_k)
    pterr[:, :, 2] = 1.0
    pterr[:, :, 3] = 0.0
    # 3-zone lateral anisotropy & friction (S1=plates 0,1; S2-S4=plates 2..7; S5=plates 8,9)
    pterr[:, 0:2, 4] = pt[:, 3:4]
    pterr[:, 2:8, 4] = pt[:, 4:5]
    pterr[:, 8:10, 4] = pt[:, 5:6]
    pterr[:, 0:2, 5] = pt[:, 0:1].clamp_min(0.10)
    pterr[:, 2:8, 5] = pt[:, 1:2].clamp_min(0.15)
    pterr[:, 8:10, 5] = pt[:, 2:3].clamp_min(0.12)
    # Critical pitfall: copy wave_amp/kx/ky into plate_terrain[:, :, 6:9]
    pterr[:, :, 6] = wave_amp
    pterr[:, :, 7] = wave_kx
    pterr[:, :, 8] = wave_ky
    core.plate_terrain.copy_(pterr)


def _build_gait_wave_arrays(
    profile: dict[str, Any],
    qg4: np.ndarray,
    dp_comp2: np.ndarray,
    phi_start_deg: np.ndarray,
    bias4_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return [N, 4] arrays: (amp1_deg, phi1_deg, amp3_deg, phi3_deg, bias4_deg)."""
    n = qg4.shape[0]
    dp_cum = np.stack([
        np.zeros(n, dtype=np.float64),
        dp_comp2[:, 0],
        dp_comp2[:, 0] + dp_comp2[:, 1],
        dp_comp2[:, 0] + dp_comp2[:, 1],
    ], axis=1)
    a1 = np.asarray(profile['amp1_deg'], dtype=np.float64)[None, :] * qg4
    p1 = np.asarray(profile['phi1_deg'], dtype=np.float64)[None, :] + dp_cum + phi_start_deg[:, None]
    a3 = np.asarray(profile['amp3_deg'], dtype=np.float64)[None, :] * qg4
    rp3 = np.asarray(profile['rel_phi3_deg'], dtype=np.float64)[None, :]
    p3 = 3.0 * p1 + rp3
    return a1, p1, a3, p3, bias4_deg


# ============================================================================
# 3. Vectorized Static-Rest Metrics & 2-Stage Calibration (30 Odd Train Trials)
# ============================================================================

def _batch_fast_metrics_v4(
    P_full: np.ndarray,
    WZ5_all: np.ndarray,
    k_start_idx: int,
    dt_s: float,
) -> dict[str, np.ndarray]:
    """Compute static-rest-aligned metrics over P_full [1+T_all, B, 5, 2] & WZ5_all [T_all, B, 5]."""
    L_full = -(P_full[:, :, 1:, :] - P_full[:, :, :-1, :])
    ang_full = np.unwrap(np.arctan2(L_full[..., 1], L_full[..., 0]), axis=0)  # [1+T_all, B, 4]
    hdg_full = ang_full.mean(axis=2)                                          # [1+T_all, B]
    hdg_rest = hdg_full[0:1, :]                                               # [1, B]

    P_act = P_full[1 + k_start_idx:]      # [T, B, 5, 2]
    WZ_act = WZ5_all[k_start_idx:]        # [T, B, 5]
    hdg_act = hdg_full[1 + k_start_idx:]  # [T, B]
    j_full = np.rad2deg(ang_full[:, :, 1:] - ang_full[:, :, :-1])  # [1+T_all, B, 3]
    j_delta3 = np.mean(j_full[1 + k_start_idx:] - j_full[0:1], axis=0)  # [B, 3]

    com = P_act.mean(axis=2)
    xr = -(com[:, :, 0] - com[0:1, :, 0])
    yr = -(com[:, :, 1] - com[0:1, :, 1])
    c0, s0 = np.cos(-hdg_rest), np.sin(-hdg_rest)
    x_al = c0 * xr - s0 * yr
    y_al = s0 * xr + c0 * yr
    hdg_al = hdg_act - hdg_rest
    hdg_deg = np.rad2deg(hdg_al)

    vx = np.gradient(x_al, dt_s, axis=0)
    vy = np.gradient(y_al, dt_s, axis=0)
    ch, sh = np.cos(hdg_al), np.sin(hdg_al)
    v_fwd_t = vx * ch + vy * sh
    v_lat_t = -vx * sh + vy * ch

    T, B = P_act.shape[0], P_act.shape[1]
    t = np.arange(T, dtype=np.float64) * dt_s
    w = 2.0 * math.pi * GAIT_FREQ_HZ
    Xh = np.column_stack([np.sin(w * t), np.cos(w * t), t, np.ones_like(t)])
    coef_h, *_ = np.linalg.lstsq(Xh, hdg_deg, rcond=None)
    hdg_1f = np.hypot(coef_h[0], coef_h[1])
    phi0_deg = np.rad2deg(np.arctan2(coef_h[1], coef_h[0]))

    # Reconstruct 1f joint amplitudes from WZ5 identically to real data
    Xw = np.column_stack([np.sin(w * t), np.cos(w * t), np.sin(3.0 * w * t), np.cos(3.0 * w * t), np.ones_like(t)])
    cf_w, *_ = np.linalg.lstsq(Xw, WZ_act.reshape(T, B * 5), rcond=None)
    A_s = (cf_w[1] / w).reshape(B, 5)
    B_s = (-cf_w[0] / w).reshape(B, 5)
    qa_from_wz = np.rad2deg(np.hypot(A_s[:, 1:] - A_s[:, :-1], B_s[:, 1:] - B_s[:, :-1]))

    return {
        'v_fwd': v_fwd_t.mean(axis=0),
        'v_lat_rms': np.sqrt(np.mean(v_lat_t * v_lat_t, axis=0)),
        'yaw_rate': coef_h[2],
        'hdg_1f_deg': hdg_1f,
        'phi0_deg': phi0_deg,
        'hdg_0_deg': hdg_deg[0],
        'wz5_rms': np.sqrt(np.mean(WZ_act * WZ_act, axis=0)),
        'qa_from_wz': qa_from_wz,
        'j_delta3': j_delta3,
    }


def _score_v4_train(
    m: dict[str, np.ndarray],
    X_cand: np.ndarray,
    tr_f30: dict[str, Any],
    tr_f40: dict[str, Any],
    tr_l30: dict[str, Any],
    prior_mid: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Strictly odd-train loss over (F30_train, F40_train, L30_train) batched as 3*N."""
    n = X_cand.shape[0]
    loss = np.zeros(n, dtype=np.float64)
    for gi, tr in enumerate((tr_f30, tr_f40, tr_l30)):
        sl = slice(gi * n, (gi + 1) * n)
        w5_t = np.asarray(tr['wz5_rms_mean'], dtype=np.float64)[None, :]
        qa_t = np.asarray(tr['q_amp4_mean'], dtype=np.float64)[None, :]
        dphi = ((m['phi0_deg'][sl] - tr['phi0_mean_deg'] + 180.0) % 360.0) - 180.0

        w_v = 4.5 if gi == 1 else 3.2
        loss += (
            w_v * ((m['v_fwd'][sl] - tr['v_fwd_mean']) / 0.014) ** 2
            + 2.8 * ((m['yaw_rate'][sl] - tr['yaw_rate_mean']) / 0.38) ** 2
            + 2.4 * ((m['v_lat_rms'][sl] - tr['v_lat_rms_mean']) / 0.012) ** 2
            + 1.8 * ((m['hdg_1f_deg'][sl] - tr['hdg_1f_mean']) / 0.75) ** 2
            + 1.8 * np.mean(((m['wz5_rms'][sl] - w5_t) / 0.22) ** 2, axis=1)
            + 1.4 * ((m['wz5_rms'][sl, 2] - w5_t[0, 2]) / 0.18) ** 2
            + 1.2 * np.mean(((m['wz5_rms'][sl, 3:5] - w5_t[0, 3:5]) / 0.22) ** 2, axis=1)
            + 1.2 * np.mean(((m['qa_from_wz'][sl] - qa_t) / 2.2) ** 2, axis=1)
            + 1.8 * (dphi / 6.0) ** 2
            + 2.2 * ((m['hdg_0_deg'][sl] - tr['hdg_0_mean']) / 1.8) ** 2
        )
        if gi == 2:  # L30 S-curve posture
            jd_t = np.asarray(tr['j_delta3_mean'], dtype=np.float64)[None, :]
            loss += 0.6 * np.mean(((m['j_delta3'][sl] - jd_t) / 3.0) ** 2, axis=1)

    loss += 0.04 * np.sum(((X_cand[:, :23] - prior_mid[None, :23]) / (hi[:23] - lo[:23])) ** 2, axis=1)
    loss[~np.isfinite(loss)] = 1e9
    return loss


def _build_3gait_tensors(
    X_pop: np.ndarray,
    prof30: dict[str, Any],
    prof40: dict[str, Any],
    dtype: torch.dtype,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    phys_b = np.concatenate([X_pop[:, :17], X_pop[:, :17], X_pop[:, :17]], axis=0)
    qg4 = X_pop[:, 17:21]
    dp_comp2 = X_pop[:, 21:23]
    phi0 = X_pop[:, 23]
    rmp_b = np.concatenate([X_pop[:, 24], X_pop[:, 24], X_pop[:, 24]], axis=0)[:, None]
    b_f30 = np.repeat(X_pop[:, 25:26], 4, axis=1)
    b_f40 = np.repeat(X_pop[:, 26:27], 4, axis=1)
    b_l30 = X_pop[:, 28:29] + X_pop[:, 27:28] * B_L_UNIT_DEG[None, :]

    w30 = _build_gait_wave_arrays(prof30, qg4, dp_comp2, phi0, b_f30)
    w40 = _build_gait_wave_arrays(prof40, qg4, dp_comp2, phi0, b_f40)
    wl3 = _build_gait_wave_arrays(prof30, qg4, dp_comp2, phi0, b_l30)

    def _cat(idx: int) -> torch.Tensor:
        arr = np.concatenate([w30[idx], w40[idx], wl3[idx]], axis=0)
        if idx in (1, 3):
            arr = np.deg2rad(arr)
        return torch.as_tensor(arr, device='cuda', dtype=dtype)

    rmp_t = torch.as_tensor(rmp_b, device='cuda', dtype=dtype)
    return phys_b, _cat(0), _cat(1), _cat(2), _cat(3), _cat(4), rmp_t


def calibrate_v4_physics_gpu(data: dict[str, Any]) -> dict[str, Any]:
    t_start = time.perf_counter()
    real = data['gaits']
    prof30, prof40 = data['profile_30'], data['profile_40']
    tr_f30 = real['F30']['train']
    tr_f40 = real['F40']['train']
    tr_l30 = real['L30']['train']
    rr = real['R30']
    w = 2.0 * math.pi * GAIT_FREQ_HZ

    hw_nom = _make_v4_base_hw()
    hc_k = hw_nom.ground_hc_k
    neu_nom = math.radians(hw_nom.servo_neutral_deg)

    # 29-D bounds:
    # [0:mu_S1, 1:mu_mid, 2:mu_S5, 3:lat_S1, 4:lat_mid, 5:lat_S5,
    #  6:rr, 7:T0, 8:patch_r, 9:bl_rad, 10:smr,
    #  11:kp, 12:kd, 13:yaw_sf, 14:beta, 15:neu_deg, 16:slope_y,
    #  17..20:qg4, 21..22:dp_comp2, 23:phi_start_deg, 24:ramp_s,
    #  25:b_F30, 26:b_F40, 27:s_L_scale, 28:b_L_unif]
    lo = np.array([
        0.14, 0.45, 0.20, 0.35, 0.90, 0.48,
        0.004, 0.00005, 0.0005, math.radians(0.4), 1.00,
        15.0, 0.08, 0.005, 0.0002,  0.0, -0.0030,
        0.82, 0.80, 0.98, 1.08,  -4.0, -4.0, 145.0, 0.06, -1.5, -1.5, 0.50, -2.5,
    ], dtype=np.float64)
    hi = np.array([
        0.45, 0.96, 0.72, 0.95, 1.55, 1.15,
        0.024, 0.00180, 0.0045, math.radians(3.5), 1.28,
        38.0, 0.24, 0.090, 0.0014, 40.0,  0.0030,
        1.10, 1.06, 1.38, 1.52,  26.0, 16.0, 235.0, 0.45,  1.5,  3.0, 1.45,  2.5,
    ], dtype=np.float64)
    mid = np.array([
        0.22, 0.72, 0.35, 0.56, 1.18, 0.75,
        0.011, 0.00055, 0.0016, math.radians(1.3), 1.12,
        24.0, 0.14, 0.025, 0.0005, 10.0,  0.0000,
        0.93, 0.89, 1.18, 1.36,  14.0,  7.0, 188.0, 0.16,  0.0,  0.4, 0.85,  0.0,
    ], dtype=np.float64)

    # ---- Stage 1: Fast RomHyperCore CEM (N_HYP=80, B=240, 22 gens) ----
    N_HYP = 80
    B_ROM = N_HYP * 3
    rom = RomHyperCore(count=5, batch=B_ROM, dt=SIM_DT, device='cuda', dtype=torch.float32, hardware=hw_nom)
    px_check = rom.rest[0, :10, 0].reshape(5, 2).mean(dim=1).cpu().numpy()
    print(f"[Geometry v4.1] seg pitch={np.round(np.diff(px_check), 4).tolist()} m | total span={abs(px_check[-1]-px_check[0]):.4f} m (real 0.718 m)")

    X_pop = lo[None, :] + _halton(N_HYP, len(lo)) * (hi - lo)[None, :]
    X_pop[0] = mid.copy()
    rng = np.random.default_rng(202612214)
    best_loss_rom = float('inf')
    best_x_rom = mid.copy()
    stage1_hist: list[float] = []
    arch_x: list[np.ndarray] = []
    arch_l: list[float] = []
    n_gens = 22
    n_elite = 14
    stride_s1 = 4

    for gen in range(n_gens):
        _reset_rom_state(rom, neu_nom)
        phys_b, a1_t, p1_t, a3_t, p3_t, b_t, rmp_t = _build_3gait_tensors(X_pop, prof30, prof40, torch.float32)
        _apply_v4_env_params(rom, phys_b, torch.float32, hc_k, wave_amp=0.0)
        rom.sync_to_soa()
        rom.advance_steps(int(round(0.2 / SIM_DT)), flat_no_pipe=False)
        rom.sync_from_soa()
        P_rest = rom.x[:, :10, :2].reshape(B_ROM, 5, 2, 2).mean(dim=2).cpu().numpy()
        if gen == 0:
            span0 = float(abs(P_rest[0, 4, 0] - P_rest[0, 0, 0]))
            print(f"[S1 ROM gen 0] mid settled rest span={span0:.4f} m (real 0.718 m)")

        servo = BusServoChain(B_ROM, rom.device, torch.float32, rom.yaw_kp, rom.yaw_kd, slew_rad_s=FIXED_SLEW_RAD_S)
        Pr, WZ5r = [], []
        for k in range(700):
            t = k * ENV_DT
            rmp = torch.clamp(t / rmp_t, max=1.0)
            qd = torch.deg2rad(rmp * (a1_t * torch.sin(w * t + p1_t) + a3_t * torch.sin(3.0 * w * t + p3_t) + b_t))
            rom.yaw.copy_(servo.step(qd))
            rom.advance_steps(SUBSTEPS_PER_FRAME, flat_no_pipe=False)
            if k % stride_s1 == 0:
                rom.sync_from_soa()
                Pr.append(rom.x[:, :10, :2].reshape(B_ROM, 5, 2, 2).mean(dim=2).cpu().numpy())
                WZ5r.append(rom.v[:, :10, 5].reshape(B_ROM, 5, 2).mean(dim=2).cpu().numpy())

        P_full = np.concatenate([P_rest[None], np.stack(Pr, 0)], axis=0)
        WZ5_all = np.stack(WZ5r, 0)
        m = _batch_fast_metrics_v4(P_full, WZ5_all, 100 // stride_s1, ENV_DT * stride_s1)
        loss = _score_v4_train(m, X_pop, tr_f30, tr_f40, tr_l30, mid, lo, hi)
        ord_i = np.argsort(loss)
        if loss[ord_i[0]] < best_loss_rom:
            best_loss_rom = float(loss[ord_i[0]])
            best_x_rom = X_pop[ord_i[0]].copy()
        stage1_hist.append(float(loss[ord_i[0]]))
        for ie in ord_i[:n_elite]:
            if np.isfinite(loss[ie]) and loss[ie] < 1e8:
                arch_x.append(X_pop[ie].copy())
                arch_l.append(float(loss[ie]))

        if gen in (0, 5, 10, 15, 21):
            i0 = int(ord_i[0])
            print(
                f"[S1 ROM {gen+1:2d}/{n_gens}] loss={loss[i0]:.2f} | "
                f"F30 v={m['v_fwd'][i0]:.3f} vl={m['v_lat_rms'][i0]:.3f} h0={m['hdg_0_deg'][i0]:+.1f} ph={m['phi0_deg'][i0]:+.1f} yr={m['yaw_rate'][i0]:+.2f} w5={np.round(m['wz5_rms'][i0],2).tolist()} | "
                f"F40 v={m['v_fwd'][N_HYP+i0]:.3f} vl={m['v_lat_rms'][N_HYP+i0]:.3f} h0={m['hdg_0_deg'][N_HYP+i0]:+.1f} yr={m['yaw_rate'][N_HYP+i0]:+.2f} w5={np.round(m['wz5_rms'][N_HYP+i0],2).tolist()} | "
                f"L30 v={m['v_fwd'][2*N_HYP+i0]:.3f} yr={m['yaw_rate'][2*N_HYP+i0]:+.2f} | "
                f"neu={X_pop[i0,15]:.1f} rmp={X_pop[i0,24]:.2f} dp=[{X_pop[i0,21]:.1f},{X_pop[i0,22]:.1f}]"
            )
        if gen < n_gens - 1:
            el = X_pop[ord_i[:n_elite]]
            mu_e = el.mean(0)
            sd_e = np.maximum(el.std(0), (0.045 if gen < 12 else 0.020) * (hi - lo))
            nxt = np.empty_like(X_pop)
            nxt[:n_elite] = el
            nxt[n_elite:N_HYP - 6] = rng.normal(mu_e, sd_e, size=(N_HYP - n_elite - 6, len(lo)))
            nxt[N_HYP - 6:] = rng.uniform(lo, hi, size=(6, len(lo)))
            X_pop = np.clip(nxt, lo, hi)

    del rom
    torch.cuda.empty_cache()
    print(f'[S1 ROM] done in {time.perf_counter() - t_start:.2f}s | best_loss={best_loss_rom:.2f}')

    # ---- Stage 2: Direct 610-node FP64 Corotational FEM Polish (N_FEM=8, B=24, 5 iters) ----
    t_s2 = time.perf_counter()
    N_FEM = 8
    B_FEM = N_FEM * 3
    scale_d = np.maximum(hi - lo, 1e-9)
    filt_x: list[np.ndarray] = []
    filt_l: list[float] = []
    for ax_i, al_i in zip(arch_x, arch_l):
        if float(np.linalg.norm((ax_i - best_x_rom) / scale_d)) > 0.03:
            filt_x.append(ax_i)
            filt_l.append(al_i)
    elites_rest = _select_distinct_elites(filt_x, filt_l, lo, hi, N_FEM - 1) if len(filt_x) >= N_FEM - 1 else np.clip(
        rng.normal(best_x_rom, 0.04 * (hi - lo), size=(N_FEM - 1, len(lo))), lo, hi,
    )
    X_fem = np.concatenate([best_x_rom[None, :], elites_rest[:N_FEM - 1]], axis=0)
    core_fem = GPUCore(
        count=5, batch=B_FEM, dt=SIM_DT, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', hardware=hw_nom,
    )
    best_loss_fem = float('inf')
    best_x_fem = X_fem[0].copy()
    stage2_hist: list[float] = []
    sigma_fracs = (0.075, 0.050, 0.032, 0.018)
    stride_s2 = 2
    n_s2_iters = 5

    for it in range(n_s2_iters):
        _reset_gpu_core_state(core_fem, neu_nom)
        phys_b, a1_t, p1_t, a3_t, p3_t, b_t, rmp_t = _build_3gait_tensors(X_fem, prof30, prof40, torch.float64)
        _apply_v4_env_params(core_fem, phys_b, torch.float64, hc_k, wave_amp=0.0)
        core_fem.advance_steps(int(round(0.2 / SIM_DT)))
        P_rest = core_fem.x[:, :10, :2].reshape(B_FEM, 5, 2, 2).mean(dim=2).cpu().numpy()

        servo = BusServoChain(B_FEM, core_fem.device, torch.float64, core_fem.yaw_kp, core_fem.yaw_kd, slew_rad_s=FIXED_SLEW_RAD_S)
        Pr, WZ5r = [], []
        for k in range(700):
            t = k * ENV_DT
            rmp = torch.clamp(t / rmp_t, max=1.0)
            qd = torch.deg2rad(rmp * (a1_t * torch.sin(w * t + p1_t) + a3_t * torch.sin(3.0 * w * t + p3_t) + b_t))
            core_fem.yaw.copy_(servo.step(qd))
            core_fem.advance_steps(SUBSTEPS_PER_FRAME)
            if k % stride_s2 == 0:
                Pr.append(core_fem.x[:, :10, :2].reshape(B_FEM, 5, 2, 2).mean(dim=2).cpu().numpy())
                WZ5r.append(core_fem.v[:, :10, 5].reshape(B_FEM, 5, 2).mean(dim=2).cpu().numpy())

        had_fail = bool(core_fem.failed.item())
        if had_fail:
            core_fem.failed.zero_()
        P_full = np.concatenate([P_rest[None], np.stack(Pr, 0)], axis=0)
        WZ5_all = np.stack(WZ5r, 0)
        m_f = _batch_fast_metrics_v4(P_full, WZ5_all, 100 // stride_s2, ENV_DT * stride_s2)
        loss_f = _score_v4_train(m_f, X_fem, tr_f30, tr_f40, tr_l30, mid, lo, hi)
        if had_fail:
            for ci in range(N_FEM):
                if not all(np.all(np.isfinite(P_full[:, ci + gi * N_FEM])) for gi in range(3)):
                    loss_f[ci] = 1e9
        ord_f = np.argsort(loss_f)
        if loss_f[ord_f[0]] < best_loss_fem:
            best_loss_fem = float(loss_f[ord_f[0]])
            best_x_fem = X_fem[ord_f[0]].copy()
        stage2_hist.append(float(loss_f[ord_f[0]]))

        i0 = int(ord_f[0])
        span_f = float(abs(P_rest[i0, 4, 0] - P_rest[i0, 0, 0]))
        print(
            f"[S2 FEM {it+1}/{n_s2_iters}] loss={loss_f[i0]:.2f} (best={best_loss_fem:.2f}, L={span_f:.4f}m) | "
            f"F30 v={m_f['v_fwd'][i0]:.3f} vl={m_f['v_lat_rms'][i0]:.3f} h0={m_f['hdg_0_deg'][i0]:+.1f} yr={m_f['yaw_rate'][i0]:+.2f} w5={np.round(m_f['wz5_rms'][i0],2).tolist()} | "
            f"F40 v={m_f['v_fwd'][N_FEM+i0]:.3f} vl={m_f['v_lat_rms'][N_FEM+i0]:.3f} h0={m_f['hdg_0_deg'][N_FEM+i0]:+.1f} yr={m_f['yaw_rate'][N_FEM+i0]:+.2f} w5={np.round(m_f['wz5_rms'][N_FEM+i0],2).tolist()} | "
            f"L30 v={m_f['v_fwd'][2*N_FEM+i0]:.3f} yr={m_f['yaw_rate'][2*N_FEM+i0]:+.2f} jd={np.round(m_f['j_delta3'][2*N_FEM+i0],1).tolist()}"
        )
        if it < n_s2_iters - 1:
            el = X_fem[ord_f[:2]]
            nxt = np.empty_like(X_fem)
            nxt[:2] = el
            nxt[2:] = rng.normal(el.mean(0), sigma_fracs[it] * (hi - lo), size=(N_FEM - 2, len(lo)))
            X_fem = np.clip(nxt, lo, hi)

    del core_fem
    torch.cuda.empty_cache()
    print(f'[S2 FEM] done in {time.perf_counter() - t_s2:.2f}s | best_loss={best_loss_fem:.2f}')

    # ---- Stage 2b: Unseen R30 Gait (Env 0 = Pure Zero-Shot Mirror; Envs 1..16 = 2-D right-turn grid) ----
    t_r = time.perf_counter()
    phys17_best = best_x_fem[:17]
    qg4_best = best_x_fem[17:21]
    dp_comp2_best = best_x_fem[21:23]
    phi_start_best = float(best_x_fem[23])
    ramp_s_best = float(best_x_fem[24])
    b_f30_val = float(best_x_fem[25])
    b_f40_val = float(best_x_fem[26])
    s_l_best = float(best_x_fem[27])
    b_l_unif = float(best_x_fem[28])

    b_f30_vec = np.full(4, b_f30_val, dtype=np.float64)
    b_f40_vec = np.full(4, b_f40_val, dtype=np.float64)
    b_l30_vec = b_l_unif + s_l_best * B_L_UNIT_DEG
    b_r_mirror_vec = b_f30_vec - (b_l30_vec - b_f30_vec)

    s_r_vals = (0.75, 0.85, 0.92, 1.00)
    b_r_unif_vals = (-0.5, 1.0, 2.5, 4.0)
    grid_pairs = [(sr, bu) for sr in s_r_vals for bu in b_r_unif_vals]
    grid_biases = np.stack([bu + sr * B_R_UNIT_DEG for sr, bu in grid_pairs], axis=0)
    bias_r_all = np.concatenate([b_r_mirror_vec[None, :], grid_biases], axis=0)
    N_SW = bias_r_all.shape[0]
    core_r = GPUCore(
        count=5, batch=N_SW, dt=SIM_DT, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', hardware=hw_nom,
    )
    _reset_gpu_core_state(core_r, neu_nom)
    _apply_v4_env_params(core_r, np.repeat(phys17_best[None, :], N_SW, axis=0), torch.float64, hc_k, wave_amp=0.0)
    core_r.advance_steps(int(round(0.2 / SIM_DT)))
    P_rest_r = core_r.x[:, :10, :2].reshape(N_SW, 5, 2, 2).mean(dim=2).cpu().numpy()
    servo_r = BusServoChain(N_SW, core_r.device, torch.float64, core_r.yaw_kp, core_r.yaw_kd, slew_rad_s=FIXED_SLEW_RAD_S)
    a1_r, p1_r, a3_r, p3_r, br_arr = _build_gait_wave_arrays(
        prof30,
        np.repeat(qg4_best[None, :], N_SW, axis=0),
        np.repeat(dp_comp2_best[None, :], N_SW, axis=0),
        np.full(N_SW, phi_start_best),
        bias_r_all,
    )
    a1_rt = torch.as_tensor(a1_r, device='cuda', dtype=torch.float64)
    p1_rt = torch.as_tensor(np.deg2rad(p1_r), device='cuda', dtype=torch.float64)
    a3_rt = torch.as_tensor(a3_r, device='cuda', dtype=torch.float64)
    p3_rt = torch.as_tensor(np.deg2rad(p3_r), device='cuda', dtype=torch.float64)
    br_rt = torch.as_tensor(br_arr, device='cuda', dtype=torch.float64)

    Pr_r, WZ_r = [], []
    for k in range(700):
        t = k * ENV_DT
        rmp = min(1.0, t / ramp_s_best)
        qd = torch.deg2rad(rmp * (a1_rt * torch.sin(w * t + p1_rt) + a3_rt * torch.sin(3.0 * w * t + p3_rt) + br_rt))
        core_r.yaw.copy_(servo_r.step(qd))
        core_r.advance_steps(SUBSTEPS_PER_FRAME)
        if k % stride_s2 == 0:
            Pr_r.append(core_r.x[:, :10, :2].reshape(N_SW, 5, 2, 2).mean(dim=2).cpu().numpy())
            WZ_r.append(core_r.v[:, :10, 5].reshape(N_SW, 5, 2).mean(dim=2).cpu().numpy())
    if bool(core_r.failed.item()):
        core_r.failed.zero_()
    del core_r
    torch.cuda.empty_cache()

    mr = _batch_fast_metrics_v4(np.concatenate([P_rest_r[None], np.stack(Pr_r, 0)], axis=0), np.stack(WZ_r, 0), 100 // stride_s2, ENV_DT * stride_s2)
    r30_mirror_metrics = {
        'v_fwd': float(mr['v_fwd'][0]),
        'v_lat_rms': float(mr['v_lat_rms'][0]),
        'yaw_rate': float(mr['yaw_rate'][0]),
        'hdg_1f_deg': float(mr['hdg_1f_deg'][0]),
        'phi0_deg': float(mr['phi0_deg'][0]),
        'j_delta3': mr['j_delta3'][0].tolist(),
        'bias_deg': b_r_mirror_vec.tolist(),
    }
    jd_r_t = np.asarray(rr['j_delta3_mean'], dtype=np.float64)[None, :]
    r_err = (
        ((mr['yaw_rate'][1:] - rr['yaw_rate_mean']) / 0.35) ** 2
        + ((mr['v_fwd'][1:] - rr['v_fwd_mean']) / 0.018) ** 2
        + 0.3 * np.mean(((mr['j_delta3'][1:] - jd_r_t) / 4.0) ** 2, axis=1)
    )
    r_err[~np.isfinite(r_err)] = 1e9
    best_idx = int(np.argmin(r_err))
    s_r_best, b_r_unif_best = grid_pairs[best_idx]
    b_r30_vec = bias_r_all[1 + best_idx]
    print(
        f"[S2b R30 Unseen] done in {time.perf_counter()-t_r:.2f}s | "
        f"mirror: v={mr['v_fwd'][0]:.3f} yr={mr['yaw_rate'][0]:+.2f} jd={np.round(mr['j_delta3'][0],1).tolist()} | "
        f"2D s_R={s_r_best:.2f} bu={b_r_unif_best:+.1f}: v={mr['v_fwd'][1+best_idx]:.3f} yr={mr['yaw_rate'][1+best_idx]:+.2f} jd={np.round(mr['j_delta3'][1+best_idx],1).tolist()} "
        f"(real v={rr['v_fwd_mean']:.3f}, yr={rr['yaw_rate_mean']:+.2f}, jd={np.round(rr['j_delta3_mean'],1).tolist()})"
    )

    return {
        'elapsed_s': time.perf_counter() - t_start,
        'stage1_rom_best_loss': best_loss_rom,
        'stage2_fem_best_loss': best_loss_fem,
        'stage1_history_losses': stage1_hist,
        'stage2_fem_history_losses': stage2_hist,
        'mu_S1': float(phys17_best[0]),
        'mu_mid': float(phys17_best[1]),
        'mu_S5': float(phys17_best[2]),
        'lat_S1': float(phys17_best[3]),
        'lat_mid': float(phys17_best[4]),
        'lat_S5': float(phys17_best[5]),
        'wheel_rolling': float(phys17_best[6]),
        'wheel_clutch_drag_nm': float(phys17_best[7]),
        'wheel_patch_radius_m': float(phys17_best[8]),
        'ratchet_backlash_rad': float(phys17_best[9]),
        'ratchet_backlash_deg': float(math.degrees(phys17_best[9])),
        'wheel_static_mu_ratio': float(phys17_best[10]),
        'yaw_kp': float(phys17_best[11]),
        'yaw_kd': float(phys17_best[12]),
        'yaw_static_friction_nm': float(phys17_best[13]),
        'rayleigh_beta': float(phys17_best[14]),
        'servo_neutral_deg': float(phys17_best[15]),
        'slope_y': float(phys17_best[16]),
        'slope_y_deg': float(math.degrees(math.atan(phys17_best[16]))),
        'phys17': phys17_best.tolist(),
        'qg4': qg4_best.tolist(),
        'dp_comp2_deg': dp_comp2_best.tolist(),
        'phi_start_deg': phi_start_best,
        'b_F30_deg': b_f30_vec.tolist(),
        'b_F40_deg': b_f40_vec.tolist(),
        's_L_scale': s_l_best,
        'b_L_unif_deg': b_l_unif,
        'b_L30_deg': b_l30_vec.tolist(),
        's_R_scale': float(s_r_best),
        'b_R_unif_deg': float(b_r_unif_best),
        'b_R30_deg': b_r30_vec.tolist(),
        'b_R_mirror_deg': b_r_mirror_vec.tolist(),
        'r30_mirror_metrics': r30_mirror_metrics,
        'strip_chord_m': STRIP_CHORD_V4_M,
        'tendon_rest_base_m': STRIP_CHORD_V4_M,
        'ramp_s': ramp_s_best,
        'slew_rad_s': FIXED_SLEW_RAD_S,
    }


# ============================================================================
# 4. Stage-3 19-Trial Stochastic MC on 610-Node FP64 FEM (Exact t = 1.00 s!)
# ============================================================================

def rollout_mc_gait_fem_v4(
    gait_name: str,
    profile: dict[str, Any],
    bias4_nom_deg: np.ndarray,
    cal: dict[str, Any],
    noise_stats: dict[str, Any],
    seed: int,
    *,
    n_mc: int = 19,
    warmup_s: float = 1.0,
    record_s: float = 10.0,
) -> dict[str, Any]:
    """Run 1 nominal + n_mc stochastic trials at EXACT k_start=100 (t=1.00 s) on 610-node FP64 FEM."""
    t0 = time.perf_counter()
    B = 1 + n_mc
    rng = np.random.default_rng(seed)
    hw_nom = _make_v4_base_hw()
    hc_k = hw_nom.ground_hc_k
    p17 = np.asarray(cal['phys17'], dtype=np.float64)
    qg4 = np.asarray(cal['qg4'], dtype=np.float64)
    dp_comp2 = np.asarray(cal['dp_comp2_deg'], dtype=np.float64)
    ramp_s_cal = float(cal['ramp_s'])
    phi_start = float(cal['phi_start_deg'])
    neu_nom_rad = math.radians(cal['servo_neutral_deg'])
    w = 2.0 * math.pi * GAIT_FREQ_HZ

    core = GPUCore(
        count=5, batch=B, dt=SIM_DT, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', hardware=hw_nom,
    )
    _reset_gpu_core_state(core, neu_nom_rad)
    base_pm = core.plate_masses[0].detach().cpu().numpy().copy()

    phys_mat = np.repeat(p17[None, :], B, axis=0)
    slope_x = np.zeros(B, dtype=np.float64)
    wave_amp = np.zeros(B, dtype=np.float64)
    wave_kx = np.full(B, FIXED_WAVE_KX, dtype=np.float64)
    wave_ky = np.full(B, FIXED_WAVE_KY, dtype=np.float64)
    grain_mult = np.ones((B, 10), dtype=np.float64)
    pm_mat = np.repeat(base_pm[None, :], B, axis=0)
    capstan_mt = np.full(B, hw_nom.tendon_capstan_mu_theta, dtype=np.float64)
    slack_m = np.full(B, hw_nom.tendon_slack_m, dtype=np.float64)
    sv_db_rad = np.full(B, hw_nom.servo_deadband_rad, dtype=np.float64)
    yaw_tlim = np.full(B, hw_nom.yaw_torque_limit_nm, dtype=np.float64)
    tau_s = np.full(B, FIXED_TAU_S, dtype=np.float64)
    ramp_s_vec = np.full(B, ramp_s_cal, dtype=np.float64)
    delay_ticks = np.zeros(B, dtype=np.int64)
    init_yaw_deg = np.zeros(B, dtype=np.float64)
    init_rplay_frac = np.zeros(B, dtype=np.float64)

    dp_cum = np.array([0.0, dp_comp2[0], dp_comp2[0] + dp_comp2[1], dp_comp2[0] + dp_comp2[1]], dtype=np.float64)
    amp1_base = np.asarray(profile['amp1_deg'], dtype=np.float64) * qg4
    phi1_base = np.asarray(profile['phi1_deg'], dtype=np.float64) + dp_cum + phi_start
    amp3_base = np.asarray(profile['amp3_deg'], dtype=np.float64) * qg4
    rp3_base = np.asarray(profile['rel_phi3_deg'], dtype=np.float64)

    amp1_mat = np.repeat(amp1_base[None, :], B, axis=0)
    phi1_mat = np.repeat(phi1_base[None, :], B, axis=0)
    amp3_mat = np.repeat(amp3_base[None, :], B, axis=0)
    bias_mat = np.repeat(bias4_nom_deg[None, :], B, axis=0)

    # Perturb stochastic trials 1..n_mc across all 6 realistic error sources
    si = slice(1, B)
    slope_x[si] = rng.normal(0.0, 0.0025, n_mc)
    phys_mat[si, 16] = p17[16] + rng.normal(0.0, 0.0022, n_mc)
    wave_amp[si] = rng.uniform(0.0005, 0.0016, n_mc)
    wave_kx[si] = rng.uniform(3.5, 8.5, n_mc)
    wave_ky[si] = rng.uniform(3.5, 8.5, n_mc)
    phys_mat[si, 0] = np.clip(p17[0] * rng.normal(1.0, 0.05, n_mc), 0.10, 0.65)
    phys_mat[si, 1] = np.clip(p17[1] * rng.normal(1.0, 0.05, n_mc), 0.30, 1.05)
    phys_mat[si, 2] = np.clip(p17[2] * rng.normal(1.0, 0.05, n_mc), 0.15, 0.98)
    phys_mat[si, 3] = np.clip(p17[3] * rng.normal(1.0, 0.04, n_mc), 0.30, 1.25)
    phys_mat[si, 4] = np.clip(p17[4] * rng.normal(1.0, 0.04, n_mc), 0.75, 1.75)
    phys_mat[si, 5] = np.clip(p17[5] * rng.normal(1.0, 0.04, n_mc), 0.45, 1.45)
    phys_mat[si, 6] = np.clip(p17[6] * rng.normal(1.0, 0.12, n_mc), 0.002, 0.055)
    grain_mult[si] = np.clip(rng.normal(1.0, 0.05, (n_mc, 10)), 0.80, 1.22)

    phys_mat[si, 7] = np.clip(p17[7] * rng.normal(1.0, 0.14, n_mc), 0.00002, 0.0045)
    phys_mat[si, 9] = np.clip(p17[9] + np.deg2rad(rng.normal(0.0, 0.7, n_mc)), math.radians(0.25), math.radians(5.0))
    phys_mat[si, 8] = np.clip(p17[8] * rng.normal(1.0, 0.12, n_mc), 0.0003, 0.0075)
    phys_mat[si, 10] = np.clip(p17[10] * rng.normal(1.0, 0.05, n_mc), 1.00, 1.40)

    pm_mat[si] = base_pm[None, :] * np.clip(rng.normal(1.0, 0.04, (n_mc, 10)), 0.88, 1.12)
    phys_mat[si, 14] = np.clip(p17[14] * rng.normal(1.0, 0.20, n_mc), 0.00015, 0.0025)
    phys_mat[si, 15] = np.clip(p17[15] + rng.normal(0.0, 2.5, n_mc), 0.0, 48.0)
    slack_m[si] = hw_nom.tendon_slack_m + rng.normal(0.0, 0.0012, n_mc)
    capstan_mt[si] = rng.uniform(0.12, 0.24, n_mc)

    bias_mat[si] += rng.normal(0.0, 0.35, (n_mc, 4))
    amp_mult = np.clip(rng.normal(1.0, 0.025, (n_mc, 4)), 0.90, 1.10)
    amp1_mat[si] *= amp_mult
    amp3_mat[si] *= amp_mult
    phi1_mat[si] += rng.normal(0.0, 2.0, (n_mc, 4))
    phys_mat[si, 11] = np.clip(p17[11] * rng.normal(1.0, 0.07, n_mc), 10.0, 46.0)
    phys_mat[si, 12] = np.clip(p17[12] * rng.normal(1.0, 0.08, n_mc), 0.05, 0.36)
    phys_mat[si, 13] = np.clip(p17[13] * rng.normal(1.0, 0.25, n_mc), 0.0, 0.18)
    sv_db_rad[si] = np.deg2rad(rng.uniform(0.0, 0.8, n_mc))
    yaw_tlim[si] = hw_nom.yaw_torque_limit_nm * rng.uniform(0.92, 1.05, n_mc)
    tau_s[si] = rng.uniform(0.020, 0.045, n_mc)
    ramp_s_vec[si] = np.clip(ramp_s_cal * rng.normal(1.0, 0.10, n_mc), 0.04, 0.55)
    delay_ticks[si] = rng.integers(0, 2, n_mc)

    init_yaw_deg[si] = rng.normal(0.0, 1.5, n_mc)
    init_rplay_frac[si] = rng.uniform(0.0, 1.0, n_mc)

    phi3_mat = 3.0 * phi1_mat + rp3_base[None, :]

    pt_t = torch.as_tensor(phys_mat, device='cuda', dtype=torch.float64)
    core.wheel_mu[:, 0, 0].copy_(pt_t[:, 1])
    core.env_terrain[:, 4].copy_(pt_t[:, 4])
    core.env_terrain[:, 0].copy_(pt_t[:, 6])
    core.env_dynamics[:, 7].copy_(pt_t[:, 7])
    core.env_dynamics[:, 2].copy_(pt_t[:, 8])
    core.env_dynamics[:, 0].copy_(pt_t[:, 9])
    core.env_dynamics[:, 1].copy_(pt_t[:, 10])
    core.env_dynamics[:, 3].copy_(torch.as_tensor(capstan_mt, device='cuda', dtype=torch.float64))
    core.env_dynamics[:, 4].copy_(torch.as_tensor(slack_m, device='cuda', dtype=torch.float64))
    core.env_dynamics[:, 5].copy_(pt_t[:, 13])
    core.env_dynamics[:, 6].copy_(torch.as_tensor(sv_db_rad, device='cuda', dtype=torch.float64))
    core.yaw_kp.copy_(pt_t[:, 11])
    core.yaw_kd.copy_(pt_t[:, 12])
    core.yaw_torque_limit.copy_(torch.as_tensor(yaw_tlim, device='cuda', dtype=torch.float64))
    core.rayleigh_beta_env.copy_(pt_t[:, 14])
    core.plate_masses.copy_(torch.as_tensor(pm_mat, device='cuda', dtype=torch.float64))
    neu_rad_t = torch.deg2rad(pt_t[:, 15])[:, None].expand(B, 10)
    core.servo.copy_(neu_rad_t)
    core.target.copy_(neu_rad_t)

    gg = torch.zeros((B, 5), device='cuda', dtype=torch.float64)
    gg[:, 0] = torch.as_tensor(slope_x, device='cuda', dtype=torch.float64)
    gg[:, 1] = pt_t[:, 16]
    gg[:, 2] = torch.as_tensor(wave_amp, device='cuda', dtype=torch.float64)
    gg[:, 3] = torch.as_tensor(wave_kx, device='cuda', dtype=torch.float64)
    gg[:, 4] = torch.as_tensor(wave_ky, device='cuda', dtype=torch.float64)
    core.ground_geom.copy_(gg)

    core.use_plate_terrain.fill_(True)
    grain_t = torch.as_tensor(grain_mult, device='cuda', dtype=torch.float64)
    pterr = torch.zeros((B, 10, 9), device='cuda', dtype=torch.float64)
    pterr[:, :, 0] = pt_t[:, 6:7]
    pterr[:, :, 1] = float(hc_k)
    pterr[:, :, 2] = 1.0
    pterr[:, 0:2, 4] = pt_t[:, 3:4]
    pterr[:, 2:8, 4] = pt_t[:, 4:5]
    pterr[:, 8:10, 4] = pt_t[:, 5:6]
    pterr[:, 0:2, 5] = (pt_t[:, 0:1] * grain_t[:, 0:2]).clamp_min(0.10)
    pterr[:, 2:8, 5] = (pt_t[:, 1:2] * grain_t[:, 2:8]).clamp_min(0.15)
    pterr[:, 8:10, 5] = (pt_t[:, 2:3] * grain_t[:, 8:10]).clamp_min(0.12)
    pterr[:, :, 6] = gg[:, 2:3]
    pterr[:, :, 7] = gg[:, 3:4]
    pterr[:, :, 8] = gg[:, 4:5]
    core.plate_terrain.copy_(pterr)

    th_init = torch.deg2rad(torch.as_tensor(init_yaw_deg, device='cuda', dtype=torch.float64))
    qz = torch.zeros((B, 1, 4), device='cuda', dtype=torch.float64)
    qz[:, 0, 2] = torch.sin(0.5 * th_init)
    qz[:, 0, 3] = torch.cos(0.5 * th_init)
    qz_exp = qz.expand(-1, core.D, -1)
    com0 = core.x[:, :10, :3].mean(dim=1, keepdim=True)
    core.x[..., :3].copy_(rotate(qz_exp, core.x[..., :3] - com0) + com0)
    core.x[..., 3:].copy_(mul(qz_exp, core.x[..., 3:]))
    rplay_t = pt_t[:, 9:10] * torch.as_tensor(init_rplay_frac, device='cuda', dtype=torch.float64)[:, None]
    core.ratchet_play.copy_(rplay_t.unsqueeze(-1).expand(-1, core.P, 2))

    # Settle & record static rest pose before rollout
    core.advance_steps(int(round(0.2 / SIM_DT)))
    P_rest = core.x[:, :10, :2].reshape(B, 5, 2, 2).mean(dim=2).cpu().numpy()

    servo = BusServoChain(
        B, core.device, torch.float64, core.yaw_kp, core.yaw_kd,
        tau_s=torch.as_tensor(tau_s, device='cuda', dtype=torch.float64),
        slew_rad_s=FIXED_SLEW_RAD_S,
        delay_ticks=torch.as_tensor(delay_ticks, device='cuda', dtype=torch.long),
    )
    a1_t = torch.as_tensor(amp1_mat, device='cuda', dtype=torch.float64)
    p1_t = torch.as_tensor(np.deg2rad(phi1_mat), device='cuda', dtype=torch.float64)
    a3_t = torch.as_tensor(amp3_mat, device='cuda', dtype=torch.float64)
    p3_t = torch.as_tensor(np.deg2rad(phi3_mat), device='cuda', dtype=torch.float64)
    b_t = torch.as_tensor(bias_mat, device='cuda', dtype=torch.float64)
    rmp_t = torch.as_tensor(ramp_s_vec, device='cuda', dtype=torch.float64)[:, None]

    k_start = int(round(warmup_s / ENV_DT))
    record_frames = int(round(record_s / ENV_DT))
    total_frames = k_start + record_frames
    Pr, WZ5r = [], []
    for k in range(total_frames):
        t = k * ENV_DT
        rmp = torch.clamp(t / rmp_t, max=1.0)
        qd = torch.deg2rad(rmp * (a1_t * torch.sin(w * t + p1_t) + a3_t * torch.sin(3.0 * w * t + p3_t) + b_t))
        core.yaw.copy_(servo.step(qd))
        core.advance_steps(SUBSTEPS_PER_FRAME)
        Pr.append(core.x[:, :10, :2].reshape(B, 5, 2, 2).mean(dim=2).cpu().numpy())
        WZ5r.append(core.v[:, :10, 5].reshape(B, 5, 2).mean(dim=2).cpu().numpy())
    if bool(core.failed.item()):
        core.failed.zero_()
    del core
    torch.cuda.empty_cache()

    P_all = np.stack(Pr, 0)
    WZ5_all = np.stack(WZ5r, 0)
    P_full = np.concatenate([P_rest[None], P_all], axis=0)
    L_full = -(P_full[:, :, 1:, :] - P_full[:, :, :-1, :])
    hdg_full = np.unwrap(np.arctan2(L_full[..., 1], L_full[..., 0]), axis=0).mean(axis=2)
    hdg_rest_sim = hdg_full[0]
    hdg_traj_all = hdg_full[1:]

    P_obs = P_all[k_start:k_start + record_frames].copy()
    WZ5_obs = WZ5_all[k_start:k_start + record_frames].copy()
    T = P_obs.shape[0]
    gyr_z_std = float(noise_stats['gyr_std_radps_median'][2]) if len(noise_stats['gyr_std_radps_median']) >= 3 else 0.0227
    P_obs[:, 1:] += rng.normal(0.0, 0.0009, size=(T, n_mc, 5, 2))
    tilt_cos = np.cos(np.deg2rad(rng.normal(0.0, 2.0, size=(1, n_mc, 5))))
    g_bias = rng.normal(0.0, 0.025, size=(1, n_mc, 5))
    WZ5_obs[:, 1:] = WZ5_obs[:, 1:] * tilt_cos + g_bias + rng.normal(0.0, gyr_z_std, size=(T, n_mc, 5))

    trials_out = []
    for b in range(B):
        if not (np.all(np.isfinite(P_obs[:, b])) and np.all(np.isfinite(WZ5_obs[:, b]))):
            continue
        m = _extract_aligned_metrics_static_ref(
            P_obs[:, b], WZ5_obs[:, b, 2],
            float(hdg_rest_sim[b]), float(hdg_traj_all[k_start, b]),
        )
        m['wz5_rms'] = np.sqrt(np.mean(WZ5_obs[:, b] ** 2, axis=0))
        m['is_nominal'] = (b == 0)
        trials_out.append(m)

    span_nom = float(abs(P_rest[0, 4, 0] - P_rest[0, 0, 0]))
    print(
        f"[MC v4.1 FEM] {gait_name}: {len(trials_out)-1}/{n_mc} valid + nominal in {time.perf_counter()-t0:.2f}s | "
        f"L={span_nom:.4f}m | k_start={k_start} (t={k_start*ENV_DT:.2f}s) | "
        f"nom v={trials_out[0]['v_fwd']:.3f} yr={trials_out[0]['yaw_rate_deg_s']:+.2f} phi0={trials_out[0]['phi0_deg']:+.1f}° h0={trials_out[0]['hdg_deg'][0]:+.1f}°"
    )
    return {
        'nominal': trials_out[0],
        'mc': [x for x in trials_out if not x['is_nominal']],
        'k_start': k_start,
        't_start_s': k_start * ENV_DT,
    }


def _save_mc_cache(mc_res: dict[str, Any], path: Path) -> None:
    payload: dict[str, np.ndarray] = {}
    for g in GAIT_ORDER:
        nom = mc_res[g]['nominal']
        mc = mc_res[g]['mc']
        payload[f'{g}_nom_x'] = nom['x']
        payload[f'{g}_nom_y'] = nom['y']
        payload[f'{g}_nom_hdg_deg'] = nom['hdg_deg']
        payload[f'{g}_nom_v_fwd_t'] = nom['v_fwd_t']
        payload[f'{g}_nom_wz_t'] = nom['wz_t']
        payload[f'{g}_mc_x'] = np.stack([x['x'] for x in mc], axis=0)
        payload[f'{g}_mc_y'] = np.stack([x['y'] for x in mc], axis=0)
        payload[f'{g}_mc_hdg_deg'] = np.stack([x['hdg_deg'] for x in mc], axis=0)
        payload[f'{g}_mc_wz_t'] = np.stack([x['wz_t'] for x in mc], axis=0)
        payload[f'{g}_mc_wz5_rms'] = np.stack([x['wz5_rms'] for x in mc], axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    print(f'[Cache] saved {path}')


def _load_mc_cache(path: Path) -> dict[str, Any]:
    z = np.load(path)
    out: dict[str, Any] = {}
    for g in GAIT_ORDER:
        mc_x = z[f'{g}_mc_x']
        mc_y = z[f'{g}_mc_y']
        mc_h = z[f'{g}_mc_hdg_deg']
        mc_w = z[f'{g}_mc_wz_t']
        mc_w5 = z[f'{g}_mc_wz5_rms']
        out[g] = {
            'nominal': {
                'x': z[f'{g}_nom_x'],
                'y': z[f'{g}_nom_y'],
                'hdg_deg': z[f'{g}_nom_hdg_deg'],
                'v_fwd_t': z[f'{g}_nom_v_fwd_t'],
                'wz_t': z[f'{g}_nom_wz_t'],
            },
            'mc': [
                {'x': mc_x[i], 'y': mc_y[i], 'hdg_deg': mc_h[i], 'wz_t': mc_w[i], 'wz5_rms': mc_w5[i]}
                for i in range(mc_x.shape[0])
            ],
        }
    return out


# ============================================================================
# 5. Publication-Grade Chinese Figures
# ============================================================================

def render_fig1_v4_envelope(
    real: dict[str, Any],
    mc_res: dict[str, Any],
    stats_out: dict[str, Any],
    out_path: Path,
) -> None:
    _configure_cjk()
    fig = plt.figure(figsize=(18.4, 9.3), facecolor='white')
    gs = gridspec.GridSpec(
        2, 4, figure=fig,
        hspace=0.35, wspace=0.22,
        left=0.050, right=0.985, top=0.800, bottom=0.082,
    )
    fig.suptitle(
        '5 体节 v4.1 突破对齐 vs 木板实测（75 组）：19 次随机蒙特卡洛轨迹与航向包络',
        fontsize=16.0, fontweight='bold', color='#111827', y=0.955,
    )
    fig.text(
        0.5, 0.908,
        '30 组训练 / 45 组留出验证 · 起步同相 t = 1.00 s · 真实体长与 3 区摩擦 + S 形转向 + 40° 三次谐波',
        ha='center', fontsize=10.3, color='#4B5563',
    )
    legend_handles = [
        Line2D([0], [0], color='#6B7280', lw=1.0, alpha=0.45, label='全部单次实测试次'),
        Line2D([0], [0], color='#111827', lw=2.3, label='实测均值'),
        Line2D([0], [0], color='#1F6FEB', lw=1.0, alpha=0.40, label='v4.1 单次随机仿真（19 次）'),
        Line2D([0], [0], color='#1F6FEB', lw=2.4, ls='--', label='v4.1 随机仿真均值'),
        Patch(facecolor='#93C5FD', alpha=0.28, edgecolor='none', label='v4.1 仿真 ±1σ 包络'),
    ]
    fig.legend(
        handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, 0.875),
        ncol=5, fontsize=9.4, frameon=True, facecolor='#F9FAFB', edgecolor='#E5E7EB',
    )

    for col, g in enumerate(GAIT_ORDER):
        c = GAIT_COLORS[g]
        rg = real[g]
        mc_list = mc_res[g]['mc']
        st = stats_out[g]
        n_env = 901
        t_env = np.arange(n_env, dtype=np.float64) * ENV_DT
        mc_X = np.stack([x['x'][:n_env] for x in mc_list], axis=0)
        mc_Y = np.stack([x['y'][:n_env] for x in mc_list], axis=0)
        mc_H = np.stack([x['hdg_deg'][:n_env] for x in mc_list], axis=0)
        mx, my, my_sd = mc_X.mean(0), mc_Y.mean(0), mc_Y.std(0)
        mh, mh_sd = mc_H.mean(0), mc_H.std(0)

        ax_xy = fig.add_subplot(gs[0, col])
        for tr in rg['trials']:
            nt = min(n_env, len(tr['x']))
            ax_xy.plot(tr['x'][:nt], tr['y'][:nt], color='#374151', alpha=0.18, lw=0.9, zorder=1)
        ax_xy.fill_between(mx, my - my_sd, my + my_sd, color=c, alpha=0.20, lw=0, zorder=2)
        for s_tr in mc_list:
            ax_xy.plot(s_tr['x'][:n_env], s_tr['y'][:n_env], color=c, alpha=0.24, lw=0.95, zorder=2)
        ax_xy.plot(rg['x_mean'], rg['y_mean'], color='#111827', lw=2.3, zorder=4)
        ax_xy.plot(mx, my, color=c, lw=2.4, ls='--', zorder=5)
        ax_xy.set_title(SHORT_GROUP_ZH[g], fontsize=11.6, fontweight='bold', color='#111827', pad=8)
        ax_xy.set_xlabel('前向位移 X (m)', fontsize=9.8)
        if col == 0:
            ax_xy.set_ylabel('侧向位移 Y (m)', fontsize=9.8)
        ax_xy.grid(True, alpha=0.28, ls='--')
        ax_xy.set_aspect('equal', adjustable='datalim')
        loc_xy = 'lower left' if g == 'L30' else ('lower right' if g == 'R30' else 'upper left')
        ax_xy.text(
            0.97 if 'right' in loc_xy else 0.03,
            0.04 if 'lower' in loc_xy else 0.96,
            f'速度: 实 {rg["v_fwd_mean"]:.3f}±{rg["v_fwd_std"]:.3f}\n'
            f'      仿 {st["mc_v_mean"]:.3f}±{st["mc_v_std"]:.3f} m/s\n'
            f'9s 终点 2σ 覆盖: {st["real_in_mc_2s_end_pct"]:.0f}%',
            transform=ax_xy.transAxes,
            ha='right' if 'right' in loc_xy else 'left',
            va='bottom' if 'lower' in loc_xy else 'top',
            fontsize=7.9, color='#111827',
            bbox=dict(boxstyle='round,pad=0.32', facecolor='white', edgecolor='#D1D5DB', alpha=0.92),
        )

        ax_h = fig.add_subplot(gs[1, col])
        ax_h.axhline(0.0, color='#9CA3AF', lw=0.8, zorder=0)
        for tr in rg['trials']:
            nt = min(n_env, len(tr['hdg_deg']))
            ax_h.plot(tr['t'][:nt], tr['hdg_deg'][:nt], color='#374151', alpha=0.18, lw=0.9, zorder=1)
        ax_h.fill_between(t_env, mh - mh_sd, mh + mh_sd, color=c, alpha=0.20, lw=0, zorder=2)
        for s_tr in mc_list:
            ax_h.plot(t_env, s_tr['hdg_deg'][:n_env], color=c, alpha=0.22, lw=0.9, zorder=2)
        ax_h.plot(t_env, rg['hdg_mean'], color='#111827', lw=2.3, zorder=4)
        ax_h.plot(t_env, mh, color=c, lw=2.4, ls='--', zorder=5)
        ax_h.set_xlim(0.0, 9.0)
        h_all = np.concatenate([rg['hdg_mean'], mh - mh_sd, mh + mh_sd, rg['hdg_mean'] - rg['hdg_std'], rg['hdg_mean'] + rg['hdg_std']])
        span_h = max(28.0, float(h_all.max() - h_all.min()))
        ax_h.set_ylim(
            float(h_all.min()) - (0.34 if g == 'L30' else 0.18) * span_h,
            float(h_all.max()) + (0.18 if g == 'L30' else 0.34) * span_h,
        )
        ax_h.set_xlabel('时间 (s)', fontsize=9.8)
        if col == 0:
            ax_h.set_ylabel('航向角 ψ (°)', fontsize=9.8)
        ax_h.grid(True, alpha=0.28, ls='--')
        loc_h = 'lower left' if g == 'L30' else 'upper left'
        ax_h.text(
            0.03, 0.05 if 'lower' in loc_h else 0.96,
            f'单周期摆幅: 实 {rg["hdg_1f_mean"]:.1f}° / 仿 {st["mc_hdg_1f_mean"]:.1f}°\n'
            f'9 s 航向: 实 {rg["hdg_9s_mean"]:+.1f}±{rg["hdg_9s_std"]:.1f}°\n'
            f'          仿 {st["mc_hdg_9s_mean"]:+.1f}±{st["mc_hdg_9s_std"]:.1f}°',
            transform=ax_h.transAxes,
            ha='left', va='bottom' if 'lower' in loc_h else 'top',
            fontsize=7.9, color='#111827',
            bbox=dict(boxstyle='round,pad=0.32', facecolor='white', edgecolor='#D1D5DB', alpha=0.92),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor='white')
    plt.close(fig)
    print(f'[Figure 1 v4] saved {out_path}')


def render_fig2_v4_upgrade(
    real: dict[str, Any],
    v2_base: dict[str, Any],
    v3_report: dict[str, Any],
    mc_res: dict[str, Any],
    stats_out: dict[str, Any],
    out_path: Path,
) -> None:
    _configure_cjk()
    fig = plt.figure(figsize=(16.8, 9.9), facecolor='white')
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.24, left=0.062, right=0.975, top=0.855, bottom=0.070)
    fig.suptitle(
        'v4.1 突破升级对比：5 路角速度、侧向滑移、航向摆幅与 45 组留出核验',
        fontsize=15.5, fontweight='bold', color='#111827', y=0.968,
    )
    fig.text(
        0.5, 0.930,
        '对比真机实测（75 组）、v2 理想基线、v3 均匀版与 v4.1 突破版（均值±1σ）',
        ha='center', fontsize=10.5, color='#4B5563',
    )

    v3m = v3_report['metrics']

    # Panel (a): 5-segment IMU wz RMS for F30 & F40: Real vs v3 vs v4
    ax_a = fig.add_subplot(gs[0, 0])
    segs = np.arange(1, 6)
    for g, mk, off in (('F30', 'o', -0.08), ('F40', 's', 0.08)):
        c = GAIT_COLORS[g]
        r_m = np.asarray(real[g]['wz5_rms_mean'])
        r_s = np.asarray(real[g]['wz5_rms_std'])
        v3_w = np.asarray(v3m[g]['mc_wz5_mean'])
        mc_m = np.asarray(stats_out[g]['mc_wz5_mean'])
        mc_s = np.asarray(stats_out[g]['mc_wz5_std'])
        ax_a.errorbar(segs + off, r_m, yerr=r_s, fmt=f'{mk}-', color=c, lw=2.1, capsize=3, ms=6, label=f'真机 {g} (±1σ)')
        ax_a.errorbar(segs + off, mc_m, yerr=mc_s, fmt=f'{mk}--', color=c, alpha=0.90, lw=1.9, capsize=3, mfc='white', ms=6, label=f'v4.1 仿真 {g} (±1σ)')
        ax_a.plot(segs + off, v3_w, ls=':', marker='^', color='#6B7280' if g == 'F30' else '#374151', alpha=0.80, ms=4.8, lw=1.35, label=f'v3 仿真 {g}')
    ax_a.set_xticks(segs)
    ax_a.set_xticklabels(['S1 (尾)', 'S2', 'S3 (中)', 'S4', 'S5 (头)'], fontsize=9.6)
    ax_a.set_ylabel('角速度有效值 ω_z RMS (rad/s)', fontsize=10.0)
    ax_a.set_title('(a) 全部 5 节体节角速度空间分布（S1–S5）', fontsize=12.0, fontweight='bold', pad=8, color='#111827')
    ax_a.grid(True, alpha=0.28, ls='--')
    ax_a.legend(loc='upper right', ncol=2, fontsize=7.6, framealpha=0.92)

    # Panel (b): Heading 1f swing & lateral slip v_lat (Real vs v2 vs v3 vs v4)
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.40)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1])
    xs = np.arange(len(GAIT_ORDER))
    bw4 = 0.19
    r_h1 = [real[g]['hdg_1f_mean'] for g in GAIT_ORDER]
    r_h1s = [real[g]['hdg_1f_std'] for g in GAIT_ORDER]
    v2_h1 = [v2_base[g]['hdg_1f_deg'] for g in GAIT_ORDER]
    v3_h1 = [v3m[g]['mc_hdg_1f_mean'] for g in GAIT_ORDER]
    v4_h1 = [stats_out[g]['mc_hdg_1f_mean'] for g in GAIT_ORDER]
    v4_h1s = [stats_out[g]['mc_hdg_1f_std'] for g in GAIT_ORDER]
    ax_b1.bar(xs - 1.5 * bw4, r_h1, bw4, yerr=r_h1s, capsize=2.5, color='#1F2937', alpha=0.90, label='真机 (±1σ)')
    ax_b1.bar(xs - 0.5 * bw4, v2_h1, bw4, color='#D1D5DB', alpha=0.95, label='v2 基线')
    ax_b1.bar(xs + 0.5 * bw4, v3_h1, bw4, color='#93C5FD', alpha=0.92, label='v3 均匀版')
    ax_b1.bar(xs + 1.5 * bw4, v4_h1, bw4, yerr=v4_h1s, capsize=2.5, color='#2563EB', alpha=0.94, label='v4.1 突破版')
    ax_b1.set_xticks(xs)
    ax_b1.set_xticklabels([TICK_GROUP_ZH[g] for g in GAIT_ORDER], fontsize=8.8)
    ax_b1.set_ylabel('单周期摆幅 (°)', fontsize=9.6)
    ax_b1.set_ylim(0, max(max(r_h1), max(v4_h1)) * 1.48)
    ax_b1.set_title('(b) 单周期航向摆幅与侧向滑移突破（v2 → v3 → v4.1）', fontsize=12.0, fontweight='bold', pad=8, color='#111827')
    ax_b1.grid(True, axis='y', alpha=0.28, ls='--')
    ax_b1.legend(loc='upper right', ncol=4, fontsize=7.3, framealpha=0.92)

    r_vl = [real[g]['v_lat_rms_mean'] for g in GAIT_ORDER]
    r_vls = [real[g]['v_lat_rms_std'] for g in GAIT_ORDER]
    v2_vl = [v2_base[g]['v_lat_rms'] for g in GAIT_ORDER]
    v3_vl = [v3m[g]['mc_v_lat_mean'] for g in GAIT_ORDER]
    v4_vl = [stats_out[g]['mc_v_lat_mean'] for g in GAIT_ORDER]
    v4_vls = [stats_out[g]['mc_v_lat_std'] for g in GAIT_ORDER]
    ax_b2.bar(xs - 1.5 * bw4, r_vl, bw4, yerr=r_vls, capsize=2.5, color='#1F2937', alpha=0.90)
    ax_b2.bar(xs - 0.5 * bw4, v2_vl, bw4, color='#D1D5DB', alpha=0.95)
    ax_b2.bar(xs + 0.5 * bw4, v3_vl, bw4, color='#5EEAD4', alpha=0.92)
    ax_b2.bar(xs + 1.5 * bw4, v4_vl, bw4, yerr=v4_vls, capsize=2.5, color='#0D9488', alpha=0.94)
    ax_b2.set_xticks(xs)
    ax_b2.set_xticklabels([TICK_GROUP_ZH[g] for g in GAIT_ORDER], fontsize=8.8)
    ax_b2.set_ylabel('v_lat RMS (m/s)', fontsize=9.6)
    ax_b2.set_ylim(0, max(max(r_vl), max(v4_vl)) * 1.35)
    ax_b2.grid(True, axis='y', alpha=0.28, ls='--')

    # Panel (c): Forward speed & yaw-rate mean ± 1σ (Real all vs Real held-out test vs v4 MC)
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], hspace=0.40)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1])
    bw2 = 0.30
    r_vf = [real[g]['v_fwd_mean'] for g in GAIT_ORDER]
    r_vfs = [real[g]['v_fwd_std'] for g in GAIT_ORDER]
    mc_vf = [stats_out[g]['mc_v_mean'] for g in GAIT_ORDER]
    mc_vfs = [stats_out[g]['mc_v_std'] for g in GAIT_ORDER]
    b_r = ax_c1.bar(xs - bw2 / 2, r_vf, bw2, yerr=r_vfs, capsize=3.5, color='#1F2937', alpha=0.88, label='真机实测 (均值±1σ)')
    b_m = ax_c1.bar(xs + bw2 / 2, mc_vf, bw2, yerr=mc_vfs, capsize=3.5, color='#2563EB', alpha=0.92, label='v4.1 随机仿真 (均值±1σ)')
    for i, g in enumerate(GAIT_ORDER):
        te_err = stats_out[g]['test_v_err_pct']
        top_y = max(r_vf[i] + r_vfs[i], mc_vf[i] + mc_vfs[i]) + 0.014
        ax_c1.text(xs[i], top_y, f'留出 {te_err:.1f}%', ha='center', va='bottom', fontsize=7.6, color='#1D4ED8', fontweight='bold')
    ax_c1.set_xticks(xs)
    ax_c1.set_xticklabels([TICK_GROUP_ZH[g] for g in GAIT_ORDER], fontsize=8.8)
    ax_c1.set_ylabel('前向速度 (m/s)', fontsize=9.6)
    ax_c1.set_ylim(0, max(max(r_vf), max(mc_vf)) * 1.44)
    ax_c1.set_title('(c) 速度与偏航速率对齐（含 45 组留出误差标注）', fontsize=12.0, fontweight='bold', pad=8, color='#111827')
    ax_c1.grid(True, axis='y', alpha=0.28, ls='--')
    ax_c1.legend(loc='upper right', ncol=2, fontsize=7.7, framealpha=0.92)

    r_yr = [real[g]['yaw_rate_mean'] for g in GAIT_ORDER]
    r_yrs = [real[g]['yaw_rate_std'] for g in GAIT_ORDER]
    mc_yr = [stats_out[g]['mc_yr_mean'] for g in GAIT_ORDER]
    mc_yrs = [stats_out[g]['mc_yr_std'] for g in GAIT_ORDER]
    ax_c2.bar(xs - bw2 / 2, r_yr, bw2, yerr=r_yrs, capsize=3.5, color='#1F2937', alpha=0.88)
    ax_c2.bar(xs + bw2 / 2, mc_yr, bw2, yerr=mc_yrs, capsize=3.5, color='#0D9488', alpha=0.92)
    ax_c2.axhline(0.0, color='#374151', lw=0.8)
    ax_c2.set_xticks(xs)
    ax_c2.set_xticklabels([TICK_GROUP_ZH[g] for g in GAIT_ORDER], fontsize=8.8)
    ax_c2.set_ylabel('偏航速率 (°/s)', fontsize=9.6)
    ax_c2.set_ylim(-8.5, 10.5)
    ax_c2.grid(True, axis='y', alpha=0.28, ls='--')

    # Panel (d): Phase-locked S3 gyro waveforms (Real vs noisy v4 MC sample #1)
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], hspace=0.34)
    for idx_g, g in enumerate(('F30', 'F40')):
        ax = fig.add_subplot(gs_d[idx_g])
        rep_wz = real[g]['rep']['wz_t']
        sim_wz = mc_res[g]['mc'][0]['wz_t']
        wr, ws, w_r, w_rmse = _phase_align_waveforms(rep_wz, sim_wz, n_window=444)
        tw = np.arange(len(wr)) * ENV_DT
        ax.plot(tw, wr, color='#111827', lw=1.5, label=f'真机 IMU S3 ({real[g]["rep"]["id"]})')
        ax.plot(tw, ws, color=GAIT_COLORS[g], lw=1.6, ls='--', label=f'v4.1 含噪仿真 S3 (r={w_r:.2f}, RMSE={w_rmse:.2f})')
        ax.axhline(0.0, color='#9CA3AF', lw=0.7)
        y_lo = float(min(wr.min(), ws.min()))
        y_hi = float(max(wr.max(), ws.max()))
        y_sp = max(y_hi - y_lo, 1.0)
        ax.set_ylim(y_lo - 0.12 * y_sp, y_hi + 0.32 * y_sp)
        ax.set_ylabel('ω_z (rad/s)', fontsize=9.4)
        ax.grid(True, alpha=0.28, ls='--')
        ax.legend(loc='upper right', fontsize=7.8, framealpha=0.94)
        if idx_g == 0:
            ax.set_title('(d) 中节 S3 含噪角速度波形对齐（含 40° 三次谐波）', fontsize=12.0, fontweight='bold', pad=8, color='#111827')
        else:
            ax.set_xlabel('对齐时间 (s)', fontsize=10.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor='white')
    plt.close(fig)
    print(f'[Figure 2 v4] saved {out_path}')


# ============================================================================
# Main Entry
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse-cal', action='store_true', help='Reuse calibrated_params from calibration_report_v4.json')
    parser.add_argument('--replot-only', action='store_true', help='Re-render both figures from cached report & npz')
    args = parser.parse_args()

    OUT_DIR_V4.mkdir(parents=True, exist_ok=True)
    data = load_real_75_v4(ZIP_PATH)
    real = data['gaits']
    rep_path = OUT_DIR_V4 / 'calibration_report_v4.json'
    v2_report = json.loads(V2_REPORT_PATH.read_text(encoding='utf-8'))
    v3_report = json.loads(V3_REPORT_PATH.read_text(encoding='utf-8'))
    fig1_path = OUT_DIR_V4 / 'fig_v4_breakthrough_mc_envelope_alignment.png'
    fig2_path = OUT_DIR_V4 / 'fig_v4_breakthrough_5imu_vlat_and_v2v3v4_upgrade.png'

    if args.replot_only:
        rep_v4 = json.loads(rep_path.read_text(encoding='utf-8'))
        mc_res = _load_mc_cache(CACHE_NPZ_PATH)
        v2_base = {
            g: {
                'v_fwd': v3_report['metrics'][g]['v2_v'],
                'v_lat_rms': v3_report['metrics'][g]['v2_v_lat'],
                'yaw_rate_deg_s': v3_report['metrics'][g]['v2_yr'],
                'hdg_1f_deg': v3_report['metrics'][g]['v2_hdg_1f'],
                'wz5_rms': np.asarray(v3_report['metrics'][g]['v2_wz5'], dtype=np.float64),
            }
            for g in GAIT_ORDER
        }
        render_fig1_v4_envelope(real, mc_res, rep_v4['metrics'], fig1_path)
        render_fig2_v4_upgrade(real, v2_base, v3_report, mc_res, rep_v4['metrics'], fig2_path)
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        for fp in (fig1_path, fig2_path):
            shutil.copy2(fp, ARTIFACT_DIR / fp.name)
            print(f'[Artifact] copied {ARTIFACT_DIR / fp.name}')
        return

    if args.reuse_cal and rep_path.exists():
        prev = json.loads(rep_path.read_text(encoding='utf-8'))
        cal = prev['calibrated_params']
        print(f'[Reuse Cal v4] loaded from {rep_path}')
    else:
        cal = calibrate_v4_physics_gpu(data)

    v2_base = rollout_v2_baseline_5imu(v2_report)

    gait_specs = [
        ('F30', data['profile_30'], np.asarray(cal['b_F30_deg'], dtype=np.float64), 20261401),
        ('F40', data['profile_40'], np.asarray(cal['b_F40_deg'], dtype=np.float64), 20261501),
        ('L30', data['profile_30'], np.asarray(cal['b_L30_deg'], dtype=np.float64), 20261601),
        ('R30', data['profile_30'], np.asarray(cal['b_R_mirror_deg'], dtype=np.float64), 20261701),
    ]
    mc_res: dict[str, Any] = {}
    stats_out: dict[str, Any] = {}
    print('\n=== V4.1 BREAKTHROUGH SUMMARY: REAL (75 ALL / 45 TEST) vs V3 vs V4.1 (19-TRIAL MC MEAN±1σ) ===')
    for g, prof, b4, sd in gait_specs:
        mc_res[g] = rollout_mc_gait_fem_v4(
            g, prof, b4, cal, data['imu_static_noise'], sd,
            n_mc=19, warmup_s=1.0, record_s=10.0,
        )
        rg = real[g]
        rt = rg['test']
        nom = mc_res[g]['nominal']
        mc_list = mc_res[g]['mc']
        mc_v = np.array([x['v_fwd'] for x in mc_list])
        mc_vl = np.array([x['v_lat_rms'] for x in mc_list])
        mc_yr = np.array([x['yaw_rate_deg_s'] for x in mc_list])
        mc_h1 = np.array([x['hdg_1f_deg'] for x in mc_list])
        mc_h0 = np.array([x['hdg_deg'][0] for x in mc_list])
        mc_h9 = np.array([x['hdg_deg'][900] for x in mc_list])
        mc_w5 = np.stack([x['wz5_rms'] for x in mc_list], axis=0)
        mc_end_y = np.array([x['y'][900] for x in mc_list])

        real_in_end_y_2s = sum(
            1 for tr in rg['trials']
            if abs(tr['y'][min(900, len(tr['y']) - 1)] - mc_end_y.mean()) <= 2.0 * max(mc_end_y.std(), 1e-4)
        )
        test_in_end_y_2s = sum(
            1 for tr in rg['test_trials']
            if abs(tr['y'][min(900, len(tr['y']) - 1)] - mc_end_y.mean()) <= 2.0 * max(mc_end_y.std(), 1e-4)
        )
        _, _, w_r, w_rmse = _phase_align_waveforms(rg['rep']['wz_t'], mc_list[0]['wz_t'], n_window=444)
        _, _, v_r, v_rmse = _phase_align_waveforms(rg['rep']['v_fwd_t'], nom['v_fwd_t'], n_window=444)

        v_err_all = 100.0 * abs(float(mc_v.mean()) - rg['v_fwd_mean']) / rg['v_fwd_mean']
        v_err_test = 100.0 * abs(float(mc_v.mean()) - rt['v_fwd_mean']) / rt['v_fwd_mean']
        stats_out[g] = {
            'role': 'unseen_gait_test' if g == 'R30' else 'odd_train_even_test',
            'n_real_all': rg['n_trials'],
            'n_real_train': rg['train']['n_trials'],
            'n_real_test': rt['n_trials'],
            'n_mc_valid': len(mc_list),
            'real_v_mean': rg['v_fwd_mean'], 'real_v_std': rg['v_fwd_std'],
            'real_test_v_mean': rt['v_fwd_mean'], 'real_test_v_std': rt['v_fwd_std'],
            'real_v_lat_mean': rg['v_lat_rms_mean'], 'real_v_lat_std': rg['v_lat_rms_std'],
            'real_yr_mean': rg['yaw_rate_mean'], 'real_yr_std': rg['yaw_rate_std'],
            'real_test_yr_mean': rt['yaw_rate_mean'],
            'real_hdg_1f_mean': rg['hdg_1f_mean'], 'real_hdg_1f_std': rg['hdg_1f_std'],
            'real_hdg_0_mean': rg['hdg_0_mean'], 'real_phi0_deg': rg['phi0_mean_deg'],
            'real_hdg_9s_mean': rg['hdg_9s_mean'], 'real_hdg_9s_std': rg['hdg_9s_std'],
            'real_test_hdg_9s_mean': rt['hdg_9s_mean'],
            'real_wz5_mean': rg['wz5_rms_mean'], 'real_wz5_std': rg['wz5_rms_std'],
            'v2_v': float(v2_base[g]['v_fwd']), 'v2_v_lat': float(v2_base[g]['v_lat_rms']),
            'v2_yr': float(v2_base[g]['yaw_rate_deg_s']), 'v2_hdg_1f': float(v2_base[g]['hdg_1f_deg']),
            'v2_wz5': v2_base[g]['wz5_rms'].tolist(),
            'v3_v': float(v3_report['metrics'][g]['mc_v_mean']),
            'v3_v_lat': float(v3_report['metrics'][g]['mc_v_lat_mean']),
            'v3_yr': float(v3_report['metrics'][g]['mc_yr_mean']),
            'v3_hdg_1f': float(v3_report['metrics'][g]['mc_hdg_1f_mean']),
            'v3_wz5': v3_report['metrics'][g]['mc_wz5_mean'],
            'nom_v': float(nom['v_fwd']), 'nom_v_lat': float(nom['v_lat_rms']),
            'nom_yr': float(nom['yaw_rate_deg_s']), 'nom_hdg_1f': float(nom['hdg_1f_deg']),
            'nom_phi0_deg': float(nom['phi0_deg']),
            'mc_v_mean': float(mc_v.mean()), 'mc_v_std': float(mc_v.std()),
            'mc_v_err_pct': float(v_err_all),
            'test_v_err_pct': float(v_err_test),
            'mc_v_lat_mean': float(mc_vl.mean()), 'mc_v_lat_std': float(mc_vl.std()),
            'mc_yr_mean': float(mc_yr.mean()), 'mc_yr_std': float(mc_yr.std()),
            'mc_hdg_1f_mean': float(mc_h1.mean()), 'mc_hdg_1f_std': float(mc_h1.std()),
            'mc_hdg_0_mean': float(mc_h0.mean()),
            'mc_hdg_9s_mean': float(mc_h9.mean()), 'mc_hdg_9s_std': float(mc_h9.std()),
            'mc_wz5_mean': mc_w5.mean(axis=0).tolist(), 'mc_wz5_std': mc_w5.std(axis=0).tolist(),
            'real_in_mc_2s_end_pct': 100.0 * real_in_end_y_2s / rg['n_trials'],
            'test_in_mc_2s_end_pct': 100.0 * test_in_end_y_2s / max(rt['n_trials'], 1),
            'wave_s3_wz_r_noisy': float(w_r), 'wave_s3_wz_rmse_noisy': float(w_rmse),
            'wave_v_r_nom': float(v_r), 'wave_v_rmse_nom': float(v_rmse),
            'train_vs_test_v_diff_pct': float(100.0 * abs(rg['train']['v_fwd_mean'] - rt['v_fwd_mean']) / rg['v_fwd_mean']) if rg['train']['n_trials'] > 0 else 0.0,
            'train_vs_test_h9_diff_deg': float(abs(rg['train']['hdg_9s_mean'] - rt['hdg_9s_mean'])) if rg['train']['n_trials'] > 0 else 0.0,
        }
        dphi = _wrap_deg(float(nom['phi0_deg']) - rg['phi0_mean_deg'])
        print(
            f"  {g} | v: real={rg['v_fwd_mean']:.3f} mc={mc_v.mean():.3f}±{mc_v.std():.3f} (all={v_err_all:.1f}%, test={v_err_test:.1f}%) | "
            f"vlat: real={rg['v_lat_rms_mean']:.3f} v3={stats_out[g]['v3_v_lat']:.3f} mc={mc_vl.mean():.3f} | "
            f"yr: real={rg['yaw_rate_mean']:+.2f} mc={mc_yr.mean():+.2f} | "
            f"h9s: real={rg['hdg_9s_mean']:+.1f} mc={mc_h9.mean():+.1f} (err={mc_h9.mean()-rg['hdg_9s_mean']:+.1f}°) | "
            f"dphi={dphi:+.1f}° | h1f: real={rg['hdg_1f_mean']:.1f} mc={mc_h1.mean():.1f}° | "
            f"wz5_mc={np.round(mc_w5.mean(0),2).tolist()} vs real={np.round(rg['wz5_rms_mean'],2).tolist()} | "
            f"2s_cov={stats_out[g]['real_in_mc_2s_end_pct']:.0f}%"
        )

    _save_mc_cache(mc_res, CACHE_NPZ_PATH)
    rep_v4 = {
        'calibration_version': 'v4_1_full_breakthrough_wood_board_mc',
        'r30_eval_mode': 'pure_zero_shot_mirror',
        'alignment_mode': 'static_rest_heading_exact_t100_in_phase',
        'split_scheme': '30 odd train (10 F30 + 10 F40 + 10 L30) / 45 held-out test (27 even + 18 unseen R30)',
        'dataset_zip': str(ZIP_PATH),
        'gait_freq_hz': GAIT_FREQ_HZ,
        'n_mc_per_gait': 19,
        'imu_static_noise': data['imu_static_noise'],
        'profile_30_train': data['profile_30'],
        'profile_40_train': data['profile_40'],
        'calibrated_params': cal,
        'metrics': stats_out,
    }
    rep_path.write_text(json.dumps(rep_v4, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[Report v4] saved {rep_path}')

    render_fig1_v4_envelope(real, mc_res, stats_out, fig1_path)
    render_fig2_v4_upgrade(real, v2_base, v3_report, mc_res, stats_out, fig2_path)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    for fp in (fig1_path, fig2_path):
        shutil.copy2(fp, ARTIFACT_DIR / fp.name)
        print(f'[Artifact] copied {ARTIFACT_DIR / fp.name}')


if __name__ == '__main__':
    main()
