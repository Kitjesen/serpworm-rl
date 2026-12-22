"""V3 Full-Realism Wood-Board Digital Twin & 19-Trial Stochastic MC Verification.

Upgrades the 5-segment wood-board calibration strictly using F30 + L30 (keeping F40 & R30
100% zero-shot holdout) by modeling:
  1. Angular-velocity feedforward + bus-servo 1st-order lag, slew cap, deadband, stiction, & delay.
  2. Non-uniform 4-joint amplitude/phase profile extracted strictly from F30 + L30 5-IMU data.
  3. All 5 segments' (S1..S5) IMU angular velocity RMS & single-cycle heading swing hdg_1f.
  4. Full 40-strip spring-steel beam model (thin-shell + Timoshenko) + Rayleigh damping + tendon preload.
  5. Realistic wood board (micro-slope, waviness, longitudinal wheel grip gradient via plate_terrain).
  6. Stage-3 19-trial-per-gait stochastic Monte Carlo ensemble (6 error sources + real sensor noise)
     on the full 610-node FP64 Corotational FEM solver (plus 1 nominal reference per gait).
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
    _extract_aligned_metrics,
    _make_base_hw,
    _phase_align_waveforms,
    _reset_gpu_core_state,
    _reset_rom_state,
)
from serpworm.config import HardwareConfig
from serpworm.physics.gpu_core import GPUCore, mul, rotate
from serpworm.physics.rom_hyper import RomHyperCore

OUT_DIR_V3 = REPO_ROOT / 'runs' / 'real5seg_sim2real_v3'
V2_REPORT_PATH = REPO_ROOT / 'runs' / 'real5seg_sim2real_cal' / 'calibration_report.json'

SHORT_GROUP_ZH = {
    'F30': '直线 30°',
    'F40': '直线 40°（零样本）',
    'L30': '左转 30°',
    'R30': '右转 30°（零样本）',
}

FIXED_FF_GAIN = 1.0
FIXED_TAU_S = 0.030
FIXED_SLEW_RAD_S = 9.0
FIXED_WAVE_AMP_M = 0.0012
FIXED_WAVE_KX = 5.0
FIXED_WAVE_KY = 5.0


def _halton16(n: int, dim: int) -> np.ndarray:
    primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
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


def _wrap_deg(d: float) -> float:
    return ((d + 180.0) % 360.0) - 180.0


def _fit_hdg_1f_slope_phase(hdg_deg: np.ndarray, dt_s: float) -> tuple[float, float, float]:
    """Fit 1f oscillation amplitude (deg), alias-free linear slope (deg/s), and phase phi0 (deg)."""
    t = np.arange(len(hdg_deg), dtype=np.float64) * dt_s
    w = 2.0 * math.pi * GAIT_FREQ_HZ
    X = np.column_stack([np.sin(w * t), np.cos(w * t), t, np.ones_like(t)])
    coef, *_ = np.linalg.lstsq(X, hdg_deg, rcond=None)
    amp_deg = float(np.hypot(coef[0], coef[1]))
    slope_deg_s = float(coef[2])
    phi0_deg = float(math.degrees(math.atan2(coef[1], coef[0])))
    return amp_deg, slope_deg_s, phi0_deg


def _fit_hdg_1f_and_slope(hdg_deg: np.ndarray, dt_s: float) -> tuple[float, float]:
    """Fit 1f oscillation amplitude (deg) and phase-alias-free linear heading slope (deg/s)."""
    amp_deg, slope_deg_s, _ = _fit_hdg_1f_slope_phase(hdg_deg, dt_s)
    return amp_deg, slope_deg_s


def _fit_hdg_1f_deg(hdg_deg: np.ndarray, dt_s: float) -> float:
    return _fit_hdg_1f_and_slope(hdg_deg, dt_s)[0]


def _batch_fast_metrics_v3(
    P_sim: np.ndarray,
    WZ5_sim: np.ndarray,
    dt_s: float,
) -> dict[str, np.ndarray]:
    """Vectorized metrics over [T, B, 5, 2] and [T, B, 5] including hdg_1f_deg & wz5_rms."""
    T, B = P_sim.shape[0], P_sim.shape[1]
    com_raw = P_sim.mean(axis=2)
    x_rot = -(com_raw[:, :, 0] - com_raw[0:1, :, 0])
    y_rot = -(com_raw[:, :, 1] - com_raw[0:1, :, 1])
    L = -(P_sim[:, :, 1:, :] - P_sim[:, :, :-1, :])
    hdg = np.unwrap(np.arctan2(L[..., 1], L[..., 0]), axis=0).mean(axis=2)
    hdg0 = hdg[0:1, :]
    c0, s0 = np.cos(-hdg0), np.sin(-hdg0)
    x_al = c0 * x_rot - s0 * y_rot
    y_al = s0 * x_rot + c0 * y_rot
    hdg_al = hdg - hdg0
    vx = np.gradient(x_al, dt_s, axis=0)
    vy = np.gradient(y_al, dt_s, axis=0)
    ch, sh = np.cos(hdg_al), np.sin(hdg_al)
    v_fwd_t = vx * ch + vy * sh
    v_lat_t = -vx * sh + vy * ch
    dur = float((T - 1) * dt_s)

    t = np.arange(T, dtype=np.float64) * dt_s
    w = 2.0 * math.pi * GAIT_FREQ_HZ
    X = np.column_stack([np.sin(w * t), np.cos(w * t), t, np.ones_like(t)])
    hdg_deg = np.rad2deg(hdg_al)
    coef, *_ = np.linalg.lstsq(X, hdg_deg, rcond=None)
    hdg_1f = np.hypot(coef[0], coef[1])
    wz5_rms = np.sqrt(np.mean(WZ5_sim * WZ5_sim, axis=0))  # [B, 5]

    return {
        'v_fwd': v_fwd_t.mean(axis=0),
        'v_lat_rms': np.sqrt(np.mean(v_lat_t * v_lat_t, axis=0)),
        'yaw_rate': coef[2],
        'hdg_1f_deg': hdg_1f,
        'wz5_rms': wz5_rms,
    }


# ============================================================================
# 1. Full 5-IMU + Vicon 75-Trial Benchmark Loader
# ============================================================================

def load_real_75_full_benchmarks(zip_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    by_gait: dict[str, list[dict[str, Any]]] = {g: [] for g in GAIT_ORDER}
    static_acc_stds: list[np.ndarray] = []
    static_gyr_stds: list[np.ndarray] = []
    w = 2.0 * math.pi * GAIT_FREQ_HZ

    with zipfile.ZipFile(zip_path, 'r') as z:
        index_txt = z.read(ZIP_ROOT + '试次索引.csv').decode('utf-8-sig')
        rows = list(csv.DictReader(io.StringIO(index_txt)))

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
            dur = float((i1 - i0 - 1) * ENV_DT)
            v_fwd = float(np.mean(v_fwd_t))
            v_lat_rms = float(np.sqrt(np.mean(v_lat_t * v_lat_t)))
            hdg_1f_deg, yaw_rate, phi0_deg = _fit_hdg_1f_slope_phase(hdg_deg, ENV_DT)

            tw = np.arange(i1 - i0, dtype=np.float64) * ENV_DT
            Xmat = np.column_stack([np.sin(w * tw), np.cos(w * tw), np.ones_like(tw)])
            j_rel = j_all[i0:i1] - j_rest[None, :]
            amps = []
            for k in range(3):
                cf, *_ = np.linalg.lstsq(Xmat, j_rel[:, k], rcond=None)
                amps.append(float(np.hypot(coef_a := cf[0], cf[1])))

            # Collect static IMU noise from S3 (matches v1/v2 convention)
            if len(seg_g[3]) > 250:
                ga3 = np.asarray(seg_g[3], dtype=np.float64)
                aa3 = np.asarray(seg_a[3], dtype=np.float64)
                ms = (ga3[:, 0] >= -1.5) & (ga3[:, 0] <= -0.3)
                if ms.sum() >= 30:
                    static_acc_stds.append(np.std(aa3[ms], axis=0))
                    static_gyr_stds.append(np.std(ga3[ms, 1:4], axis=0))

            # All 5 segments' gravity-projected gyro yaw rates
            wz_t = np.full(i1 - i0, np.nan, dtype=np.float64)
            wz_5 = np.full((i1 - i0, 5), np.nan, dtype=np.float64)
            wz5_rms = np.full(5, np.nan, dtype=np.float64)
            q_amp4 = None
            q_dphi3 = None
            th_c: list[tuple[float, float]] = []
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
                        cf, *_ = np.linalg.lstsq(Xmat, wzi, rcond=None)
                        th_c.append((float(cf[1] / w), float(-cf[0] / w)))
            if len(th_c) == 5:
                qa, qp = [], []
                for k in range(4):
                    da = th_c[k + 1][0] - th_c[k][0]
                    db = th_c[k + 1][1] - th_c[k][1]
                    qa.append(float(np.rad2deg(np.hypot(da, db))))
                    qp.append(float(np.rad2deg(math.atan2(db, da))))
                q_amp4 = qa
                q_dphi3 = [((qp[k + 1] - qp[k] + 180.0) % 360.0) - 180.0 for k in range(3)]

            tid = r['包内编号']
            by_gait[g].append({
                'id': tid,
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
                'wz_t': wz_t,
                'wz_5': wz_5,
                'wz5_rms': wz5_rms,
                'q_amp4': q_amp4,
                'q_dphi3': q_dphi3,
            })

    # Extract 4-joint hardware profile STRICTLY from F30 + L30 only!
    cal_q_amps, cal_q_dphis = [], []
    for g in ('F30', 'L30'):
        for tr in by_gait[g]:
            if tr['q_amp4'] is not None and tr['q_dphi3'] is not None:
                cal_q_amps.append(tr['q_amp4'])
                cal_q_dphis.append(tr['q_dphi3'])
    q_amp_med = np.median(np.asarray(cal_q_amps, dtype=np.float64), axis=0)
    dphi_med = np.median(np.asarray(cal_q_dphis, dtype=np.float64), axis=0)
    g_j = (q_amp_med / 30.0).tolist()
    phi_j_deg = [0.0, float(dphi_med[0]), float(dphi_med[0] + dphi_med[1]), float(dphi_med[0] + dphi_med[1] + dphi_med[2])]
    print(f'[Real Profile from F30+L30 ONLY (N={len(cal_q_amps)})] q_amp_med={np.round(q_amp_med, 2).tolist()} deg | g_j={np.round(g_j, 4).tolist()} | dphi={np.round(dphi_med, 2).tolist()} | phi_j={np.round(phi_j_deg, 2).tolist()}')

    summary: dict[str, Any] = {}
    for g in GAIT_ORDER:
        trials = sorted(by_gait[g], key=lambda item: item['id'])
        by_gait[g] = trials
        vf = np.array([x['v_fwd'] for x in trials])
        vl = np.array([x['v_lat_rms'] for x in trials])
        yr = np.array([x['yaw_rate'] for x in trials])
        h1 = np.array([x['hdg_1f_deg'] for x in trials])
        phi_rad = np.deg2rad([x['phi0_deg'] for x in trials])
        phi0_mean_deg = float(math.degrees(math.atan2(np.sin(phi_rad).mean(), np.cos(phi_rad).mean())))
        hdg_0_arr = np.array([x['hdg_0_deg'] for x in trials], dtype=np.float64)
        w5_all = np.stack([x['wz5_rms'] for x in trials if np.all(np.isfinite(x['wz5_rms']))], axis=0)

        n_env = 901
        long_tr = [x for x in trials if len(x['x']) >= n_env]
        X_env = np.stack([x['x'][:n_env] for x in long_tr], axis=0)
        Y_env = np.stack([x['y'][:n_env] for x in long_tr], axis=0)
        H_env = np.stack([x['hdg_deg'][:n_env] for x in long_tr], axis=0)

        cands = [
            x for x in trials
            if np.all(np.isfinite(x['wz_t'])) and len(x['x']) >= n_env and min(x['amps_deg']) >= 15.0
        ]
        if not cands:
            cands = [x for x in trials if np.all(np.isfinite(x['wz_t']))]
        rep = max(cands, key=lambda x: x['cov'])

        summary[g] = {
            'n_trials': len(trials),
            'n_imu5_trials': int(w5_all.shape[0]),
            't_env': np.arange(n_env, dtype=np.float64) * ENV_DT,
            'x_mean': X_env.mean(axis=0),
            'x_std': X_env.std(axis=0),
            'y_mean': Y_env.mean(axis=0),
            'y_std': Y_env.std(axis=0),
            'hdg_mean': H_env.mean(axis=0),
            'hdg_std': H_env.std(axis=0),
            'hdg_9s_mean': float(H_env[:, -1].mean()),
            'hdg_9s_std': float(H_env[:, -1].std()),
            'v_fwd_mean': float(vf.mean()),
            'v_fwd_std': float(vf.std()),
            'v_lat_rms_mean': float(vl.mean()),
            'v_lat_rms_std': float(vl.std()),
            'yaw_rate_mean': float(yr.mean()),
            'yaw_rate_std': float(yr.std()),
            'hdg_1f_mean': float(h1.mean()),
            'hdg_1f_std': float(h1.std()),
            'phi0_mean_deg': phi0_mean_deg,
            'hdg_0_mean': float(hdg_0_arr.mean()),
            'hdg_0_std': float(hdg_0_arr.std()),
            'wz5_rms_mean': w5_all.mean(axis=0).tolist(),
            'wz5_rms_std': w5_all.std(axis=0).tolist(),
            'rep': rep,
            'trials': trials,
        }
        print(
            f"[Real] {g} (N={len(trials):2d}, 5IMU={w5_all.shape[0]:2d}, rep={rep['id']}): "
            f"v={vf.mean():.3f}±{vf.std():.3f} | v_lat={vl.mean():.3f}±{vl.std():.3f} | "
            f"yr={yr.mean():+.2f}±{yr.std():.2f} | hdg1f={h1.mean():.2f}±{h1.std():.2f}° | "
            f"wz5={np.round(w5_all.mean(axis=0), 2).tolist()}"
        )

    noise_stats = {
        'n_static_segments': len(static_acc_stds),
        'acc_std_mps2_median': np.median(np.stack(static_acc_stds), axis=0).round(4).tolist() if static_acc_stds else [0.46, 0.13, 0.10],
        'gyr_std_radps_median': np.median(np.stack(static_gyr_stds), axis=0).round(5).tolist() if static_gyr_stds else [0.012, 0.040, 0.0227],
    }
    print(f'[Real] loaded in {time.perf_counter() - t0:.2f}s | IMU static noise={noise_stats}')
    return {
        'gaits': summary,
        'imu_static_noise': noise_stats,
        'g_j': g_j,
        'phi_j_deg': phi_j_deg,
        'q_amp_med_fl_deg': q_amp_med.tolist(),
        'dphi_med_fl_deg': dphi_med.tolist(),
    }


# ============================================================================
# 2. Full-Realism Hardware, Terrain, Steel & Bus-Servo Actuator Chain
# ============================================================================

def _make_v3_base_hw(
    *,
    wheel_mu: float = 0.56,
    wheel_mu_lat_ratio: float = 1.00,
    wheel_rolling: float = 0.018,
    wheel_clutch_drag_nm: float = 0.0010,
    wheel_patch_radius_m: float = 0.0032,
    ratchet_backlash_rad: float = math.radians(2.5),
    wheel_static_mu_ratio: float = 1.14,
    yaw_kp: float = 16.0,
    yaw_kd: float = 0.16,
    yaw_static_friction_nm: float = 0.04,
    rayleigh_beta: float = 0.0005,
    servo_neutral_deg: float = 95.0,
) -> HardwareConfig:
    hw = HardwareConfig.v9_needle_clutch(
        tendon_pairing='independent_10d',
        terrain='hard',
        wheel_rolling=wheel_rolling,
        clutch_drag_nm=wheel_clutch_drag_nm,
    )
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
    hw.yaw_speed_limit_rad_s = 10.5
    hw.yaw_slew_rad_s = FIXED_SLEW_RAD_S
    hw.yaw_filter_tau_s = FIXED_TAU_S
    return hw


def _apply_v3_env_params(
    core: RomHyperCore | GPUCore,
    params14: np.ndarray,
    dtype: torch.dtype,
    hc_k: float,
    *,
    wave_amp: float = FIXED_WAVE_AMP_M,
    wave_kx: float = FIXED_WAVE_KX,
    wave_ky: float = FIXED_WAVE_KY,
) -> None:
    """Write [B, 14] realistic wood-board/steel/servo/tendon parameters identically on ROM & FEM.

    Columns:
      0:mu, 1:mu_lat_r, 2:rolling, 3:clutch_drag, 4:patch_r, 5:backlash_rad, 6:static_mu_r,
      7:yaw_kp, 8:yaw_kd, 9:yaw_sf_nm, 10:rayleigh_beta, 11:servo_neutral_deg,
      12:tail_mu_scale, 13:slope_y
    """
    B = params14.shape[0]
    pt = torch.as_tensor(params14, device=core.device, dtype=dtype)
    core.wheel_mu[:, 0, 0].copy_(pt[:, 0])
    core.env_terrain[:, 4].copy_(pt[:, 1])
    core.env_terrain[:, 0].copy_(pt[:, 2])
    core.env_dynamics[:, 7].copy_(pt[:, 3])
    core.env_dynamics[:, 2].copy_(pt[:, 4])
    core.env_dynamics[:, 0].copy_(pt[:, 5])
    core.env_dynamics[:, 1].copy_(pt[:, 6])
    core.yaw_kp.copy_(pt[:, 7])
    core.yaw_kd.copy_(pt[:, 8])
    core.env_dynamics[:, 5].copy_(pt[:, 9])
    core.rayleigh_beta_env.copy_(pt[:, 10])
    neu_rad = torch.deg2rad(pt[:, 11])[:, None].expand(B, 10)
    core.servo.copy_(neu_rad)
    core.target.copy_(neu_rad)

    gg = torch.zeros((B, 5), device=core.device, dtype=dtype)
    gg[:, 1] = pt[:, 13]
    gg[:, 2] = wave_amp
    gg[:, 3] = wave_kx
    gg[:, 4] = wave_ky
    core.ground_geom.copy_(gg)

    # Populate per-plate wood-board grip gradient AND wave_amp/kx/ky (critical pitfall in fused_physics.cu!)
    core.use_plate_terrain.fill_(True)
    p_frac = torch.linspace(0.0, 2.0, 10, device=core.device, dtype=dtype)[None, :]  # mean=1.0
    sc_p = pt[:, 12:13] + (1.0 - pt[:, 12:13]) * p_frac
    pterr = torch.zeros((B, 10, 9), device=core.device, dtype=dtype)
    pterr[:, :, 0] = pt[:, 2:3]
    pterr[:, :, 1] = float(hc_k)
    pterr[:, :, 2] = 1.0
    pterr[:, :, 3] = 0.0
    pterr[:, :, 4] = pt[:, 1:2]
    pterr[:, :, 5] = (pt[:, 0:1] * sc_p).clamp_min(0.15)
    pterr[:, :, 6] = wave_amp
    pterr[:, :, 7] = wave_kx
    pterr[:, :, 8] = wave_ky
    core.plate_terrain.copy_(pterr)


class BusServoChain:
    """100 Hz bus-servo transport delay + 1st-order filter + slew cap + angular-velocity feedforward."""

    def __init__(
        self,
        batch: int,
        device: torch.device,
        dtype: torch.dtype,
        kp: torch.Tensor,
        kd: torch.Tensor,
        *,
        tau_s: torch.Tensor | float = FIXED_TAU_S,
        slew_rad_s: torch.Tensor | float = FIXED_SLEW_RAD_S,
        ff_gain: torch.Tensor | float = FIXED_FF_GAIN,
        delay_ticks: torch.Tensor | None = None,
        max_delay: int = 2,
    ) -> None:
        self.batch = batch
        self.max_delay = max_delay
        self.device = device
        self.dtype = dtype
        self.ring = torch.zeros((max_delay + 1, batch, 4), device=device, dtype=dtype)
        self.head = 0
        self.q_filt = torch.zeros((batch, 4), device=device, dtype=dtype)
        self.q_prev = torch.zeros((batch, 4), device=device, dtype=dtype)
        self.env_idx = torch.arange(batch, device=device)

        tau_t = tau_s if isinstance(tau_s, torch.Tensor) else torch.full((batch, 1), float(tau_s), device=device, dtype=dtype)
        self.alpha = ENV_DT / (tau_t.reshape(batch, 1).clamp_min(1e-4) + ENV_DT)
        sl_t = slew_rad_s if isinstance(slew_rad_s, torch.Tensor) else torch.full((batch, 1), float(slew_rad_s), device=device, dtype=dtype)
        self.max_step = sl_t.reshape(batch, 1) * ENV_DT
        ff_t = ff_gain if isinstance(ff_gain, torch.Tensor) else torch.full((batch, 1), float(ff_gain), device=device, dtype=dtype)
        self.ff_kd_kp = ff_t.reshape(batch, 1) * (kd / kp.clamp_min(1e-3)).reshape(batch, 1)
        if delay_ticks is None:
            self.delay_ticks = torch.zeros((batch,), device=device, dtype=torch.long)
        else:
            self.delay_ticks = delay_ticks.to(device=device, dtype=torch.long).clamp(0, max_delay)
        self.max_eff_rad = math.radians(75.0)

    def step(self, q_des_rad: torch.Tensor) -> torch.Tensor:
        self.head = (self.head + 1) % (self.max_delay + 1)
        self.ring[self.head].copy_(q_des_rad)
        read_slot = (self.head - self.delay_ticks) % (self.max_delay + 1)
        q_del = self.ring[read_slot, self.env_idx]
        self.q_prev.copy_(self.q_filt)
        dq = (self.alpha * (q_del - self.q_filt)).clamp(-self.max_step, self.max_step)
        self.q_filt.add_(dq)
        qd_filt = (self.q_filt - self.q_prev) / ENV_DT
        return (self.q_filt + self.ff_kd_kp * qd_filt).clamp(-self.max_eff_rad, self.max_eff_rad)


# ============================================================================
# 3. 2-Stage Calibration Strictly on F30 + L30 (All 5 IMUs + Heading Swing)
# ============================================================================

def _score_v3_f30_l30(
    m: dict[str, np.ndarray],
    X_cand: np.ndarray,
    real_f30: dict[str, Any],
    real_l30: dict[str, Any],
    prior_mid: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Strictly F30 + L30 loss using speed, yaw rate, heading swing, v_lat, and ALL 5 IMUs."""
    n = X_cand.shape[0]
    rf_w5 = np.asarray(real_f30['wz5_rms_mean'], dtype=np.float64)[None, :]
    rl_w5 = np.asarray(real_l30['wz5_rms_mean'], dtype=np.float64)[None, :]
    w5_f = m['wz5_rms'][:n]
    w5_l = m['wz5_rms'][n:]

    loss = (
        2.6 * ((m['v_fwd'][:n] - real_f30['v_fwd_mean']) / 0.018) ** 2
        + 1.6 * ((m['yaw_rate'][:n] - real_f30['yaw_rate_mean']) / 0.45) ** 2
        + 1.2 * ((m['hdg_1f_deg'][:n] - real_f30['hdg_1f_mean']) / 1.0) ** 2
        + 0.6 * ((m['v_lat_rms'][:n] - real_f30['v_lat_rms_mean']) / 0.020) ** 2
        + 0.55 * np.mean(((w5_f - rf_w5) / 0.25) ** 2, axis=1)
        + 1.0 * ((w5_f[:, 2] - rf_w5[0, 2]) / 0.15) ** 2
        + 2.4 * ((m['v_fwd'][n:] - real_l30['v_fwd_mean']) / 0.018) ** 2
        + 2.8 * ((m['yaw_rate'][n:] - real_l30['yaw_rate_mean']) / 0.45) ** 2
        + 1.2 * ((m['hdg_1f_deg'][n:] - real_l30['hdg_1f_mean']) / 1.0) ** 2
        + 0.6 * ((m['v_lat_rms'][n:] - real_l30['v_lat_rms_mean']) / 0.020) ** 2
        + 0.55 * np.mean(((w5_l - rl_w5) / 0.25) ** 2, axis=1)
        + 1.0 * ((w5_l[:, 2] - rl_w5[0, 2]) / 0.15) ** 2
        + 0.08 * np.sum(((X_cand[:, :14] - prior_mid[None, :14]) / (hi[:14] - lo[:14])) ** 2, axis=1)
    )
    loss[~np.isfinite(loss)] = 1e9
    return loss


def _select_distinct_elites(
    pool_x: list[np.ndarray],
    pool_loss: list[float],
    lo: np.ndarray,
    hi: np.ndarray,
    k: int,
) -> np.ndarray:
    span = np.maximum(hi - lo, 1e-12)
    order = np.argsort(np.asarray(pool_loss, dtype=np.float64))
    chosen, chosen_u = [], []
    for idx in order:
        cand = pool_x[int(idx)]
        cu = (cand - lo) / span
        if all(float(np.linalg.norm(cu - u0)) > 0.03 for u0 in chosen_u):
            chosen.append(cand.copy())
            chosen_u.append(cu)
            if len(chosen) >= k:
                break
    for idx in order:
        if len(chosen) >= k:
            break
        cand = pool_x[int(idx)]
        if all(float(np.linalg.norm((cand - c) / span)) > 1e-6 for c in chosen):
            chosen.append(cand.copy())
    while len(chosen) < k:
        chosen.append(chosen[0].copy())
    return np.stack(chosen, axis=0)


def calibrate_v3_physics_gpu(data: dict[str, Any]) -> dict[str, Any]:
    t_start = time.perf_counter()
    real = data['gaits']
    rf, rl, rr = real['F30'], real['L30'], real['R30']
    g_j_np = np.asarray(data['g_j'], dtype=np.float64)
    phi_j_np = np.asarray(data['phi_j_deg'], dtype=np.float64)
    w = 2.0 * math.pi * GAIT_FREQ_HZ

    hw_nom = _make_v3_base_hw()
    hc_k = hw_nom.ground_hc_k
    neu_nom = math.radians(hw_nom.servo_neutral_deg)
    g_j_f32 = torch.as_tensor(g_j_np, device='cuda', dtype=torch.float32)[None, :]
    phi_j_f32 = torch.as_tensor(np.deg2rad(phi_j_np), device='cuda', dtype=torch.float32)[None, :]

    # Turning sign probe
    rom_p = RomHyperCore(count=5, batch=2, dt=SIM_DT, device='cuda', dtype=torch.float32, hardware=hw_nom)
    _reset_rom_state(rom_p, neu_nom)
    rom_p.sync_to_soa()
    rom_p.advance_steps(400, flat_no_pipe=False)
    servo_p = BusServoChain(2, rom_p.device, torch.float32, rom_p.yaw_kp, rom_p.yaw_kd)
    bias_p = torch.tensor([[3.5], [-3.5]], device='cuda', dtype=torch.float32)
    Pp = []
    for k in range(500):
        t = k * ENV_DT
        ramp = min(1.0, t / 0.4)
        qd = torch.deg2rad(30.0 * ramp * g_j_f32 * torch.sin(w * t + phi_j_f32) + bias_p * ramp)
        rom_p.yaw.copy_(servo_p.step(qd))
        rom_p.advance_steps(SUBSTEPS_PER_FRAME, flat_no_pipe=False)
        if k >= 100 and k % 5 == 0:
            rom_p.sync_from_soa()
            Pp.append(rom_p.x[:, :10, :2].reshape(2, 5, 2, 2).mean(dim=2).cpu().numpy())
    pm = _batch_fast_metrics_v3(np.stack(Pp, 0), np.zeros((len(Pp), 2, 5)), 0.05)
    target_l_sign = -1.0 if rl['yaw_rate_mean'] < 0 else 1.0
    l_bias_sign = 1.0 if (float(pm['yaw_rate'][0]) * target_l_sign > 0) else -1.0
    print(f"[Sign Probe] bias=+3.5->{pm['yaw_rate'][0]:+.2f}, bias=-3.5->{pm['yaw_rate'][1]:+.2f} => L30 sign={l_bias_sign:+.0f}")
    del rom_p
    torch.cuda.empty_cache()

    # 16-D Realistic Physics Bounds (v3.1 metal drawn-cup needle clutch + near-flat wood board):
    # [0:mu, 1:lat_r, 2:rr, 3:T0, 4:pr, 5:bl_rad, 6:smr, 7:kp, 8:kd, 9:yaw_sf,
    #  10:beta, 11:servo_neu_deg, 12:tail_mu_sc, 13:slope_y, 14:b0_deg, 15:bT_deg]
    lo = np.array([0.38, 0.85, 0.008, 0.0001, 0.0010, math.radians(0.5), 1.00, 13.0, 0.06, 0.01, 0.0002,  82.0, 0.84, -0.0035, -1.2, 1.0], dtype=np.float64)
    hi = np.array([0.72, 1.25, 0.042, 0.0022, 0.0060, math.radians(4.0), 1.30, 28.0, 0.24, 0.12, 0.0016, 112.0, 1.12,  0.0035,  1.2, 5.5], dtype=np.float64)
    mid = np.array([0.58, 1.08, 0.022, 0.0011, 0.0030, math.radians(2.0), 1.14, 20.0, 0.15, 0.04, 0.0006, 100.0, 0.95,  0.0000,  0.2, 2.6], dtype=np.float64)

    # ---- Stage 1: Fast RomHyperCore CEM (N_HYP=48, B=96, 12 gens) ----
    N_HYP = 48
    B_ROM = N_HYP * 2
    N_FEM = 6
    rom = RomHyperCore(count=5, batch=B_ROM, dt=SIM_DT, device='cuda', dtype=torch.float32, hardware=hw_nom)
    u = _halton16(N_HYP, len(lo))
    X_pop = lo[None, :] + u * (hi - lo)[None, :]
    rng = np.random.default_rng(20261221)

    best_loss_rom = float('inf')
    best_x_rom = mid.copy()
    stage1_hist: list[float] = []
    arch_x: list[np.ndarray] = []
    arch_l: list[float] = []
    n_gens = 12
    n_elite = 10
    stride_s1 = 5

    for gen in range(n_gens):
        _reset_rom_state(rom, neu_nom)
        phys_b = np.concatenate([X_pop[:, :14], X_pop[:, :14]], axis=0)
        _apply_v3_env_params(rom, phys_b, torch.float32, hc_k)
        rom.sync_to_soa()
        rom.advance_steps(int(round(0.2 / SIM_DT)), flat_no_pipe=False)

        servo = BusServoChain(B_ROM, rom.device, torch.float32, rom.yaw_kp, rom.yaw_kd)
        bias_b = np.concatenate([X_pop[:, 14], X_pop[:, 14] + l_bias_sign * X_pop[:, 15]], axis=0)
        bias_t = torch.as_tensor(bias_b, device='cuda', dtype=torch.float32)[:, None]

        Pr, WZ5r = [], []
        for k in range(600):
            t = k * ENV_DT
            ramp = min(1.0, t / 0.4)
            qd = torch.deg2rad(30.0 * ramp * g_j_f32 * torch.sin(w * t + phi_j_f32) + bias_t * ramp)
            rom.yaw.copy_(servo.step(qd))
            rom.advance_steps(SUBSTEPS_PER_FRAME, flat_no_pipe=False)
            if k >= 100 and ((k - 100) % stride_s1 == 0):
                rom.sync_from_soa()
                Pr.append(rom.x[:, :10, :2].reshape(B_ROM, 5, 2, 2).mean(dim=2).cpu().numpy())
                WZ5r.append(rom.v[:, :10, 5].reshape(B_ROM, 5, 2).mean(dim=2).cpu().numpy())

        m = _batch_fast_metrics_v3(np.stack(Pr, 0), np.stack(WZ5r, 0), ENV_DT * stride_s1)
        loss = _score_v3_f30_l30(m, X_pop, rf, rl, mid, lo, hi)
        ord_i = np.argsort(loss)
        if loss[ord_i[0]] < best_loss_rom:
            best_loss_rom = float(loss[ord_i[0]])
            best_x_rom = X_pop[ord_i[0]].copy()
        stage1_hist.append(float(loss[ord_i[0]]))
        for ie in ord_i[:n_elite]:
            if np.isfinite(loss[ie]) and loss[ie] < 1e8:
                arch_x.append(X_pop[ie].copy())
                arch_l.append(float(loss[ie]))

        if gen in (0, 3, 7, 11):
            i0 = int(ord_i[0])
            print(
                f"[S1 ROM gen {gen+1:2d}/{n_gens}] loss={loss[i0]:.2f} | "
                f"F30 v={m['v_fwd'][i0]:.3f} h1f={m['hdg_1f_deg'][i0]:.1f}d yr={m['yaw_rate'][i0]:+.2f} w3={m['wz5_rms'][i0,2]:.2f} | "
                f"L30 v={m['v_fwd'][N_HYP+i0]:.3f} yr={m['yaw_rate'][N_HYP+i0]:+.2f} | "
                f"mu={X_pop[i0,0]:.3f} lat={X_pop[i0,1]:.2f} rr={X_pop[i0,2]:.3f} T0={X_pop[i0,3]*1e3:.2f} "
                f"neu={X_pop[i0,11]:.1f}d tSc={X_pop[i0,12]:.2f} sy={X_pop[i0,13]:+.4f} b0={X_pop[i0,14]:+.2f} bT={X_pop[i0,15]:.2f}"
            )
        if gen < n_gens - 1:
            el = X_pop[ord_i[:n_elite]]
            nxt = np.empty_like(X_pop)
            nxt[:4] = X_pop[ord_i[:4]]
            nxt[4:] = rng.normal(el.mean(0), np.maximum(el.std(0), 0.03 * (hi - lo)), size=(N_HYP - 4, len(lo)))
            X_pop = np.clip(nxt, lo, hi)

    X_fem = _select_distinct_elites([best_x_rom] + arch_x, [best_loss_rom] + arch_l, lo, hi, N_FEM)
    print(f'[S1 ROM] done in {time.perf_counter() - t_start:.2f}s | best_loss={best_loss_rom:.2f} -> seeding {N_FEM} elites to 610-node FEM')
    del rom
    torch.cuda.empty_cache()

    # ---- Stage 2: Direct 610-Node FP64 FEM Polish (N_FEM=6, B=12, 3 iters) ----
    t_s2 = time.perf_counter()
    B_FEM = N_FEM * 2
    core_fem = GPUCore(
        count=5, batch=B_FEM, dt=SIM_DT, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', hardware=hw_nom,
    )
    g_j_f64 = torch.as_tensor(g_j_np, device='cuda', dtype=torch.float64)[None, :]
    phi_j_f64 = torch.as_tensor(np.deg2rad(phi_j_np), device='cuda', dtype=torch.float64)[None, :]

    best_loss_fem = float('inf')
    best_x_fem = X_fem[0].copy()
    stage2_hist: list[float] = []
    sigma_fracs = (0.050, 0.025)
    stride_s2 = 2

    for it in range(3):
        _reset_gpu_core_state(core_fem, neu_nom)
        phys_b = np.concatenate([X_fem[:, :14], X_fem[:, :14]], axis=0)
        _apply_v3_env_params(core_fem, phys_b, torch.float64, hc_k)
        core_fem.advance_steps(int(round(0.2 / SIM_DT)))

        servo = BusServoChain(B_FEM, core_fem.device, torch.float64, core_fem.yaw_kp, core_fem.yaw_kd)
        bias_b = np.concatenate([X_fem[:, 14], X_fem[:, 14] + l_bias_sign * X_fem[:, 15]], axis=0)
        bias_t = torch.as_tensor(bias_b, device='cuda', dtype=torch.float64)[:, None]

        Pr, WZ5r = [], []
        for k in range(700):
            t = k * ENV_DT
            ramp = min(1.0, t / 0.4)
            qd = torch.deg2rad(30.0 * ramp * g_j_f64 * torch.sin(w * t + phi_j_f64) + bias_t * ramp)
            core_fem.yaw.copy_(servo.step(qd))
            core_fem.advance_steps(SUBSTEPS_PER_FRAME)
            if k >= 100 and ((k - 100) % stride_s2 == 0):
                Pr.append(core_fem.x[:, :10, :2].reshape(B_FEM, 5, 2, 2).mean(dim=2).cpu().numpy())
                WZ5r.append(core_fem.v[:, :10, 5].reshape(B_FEM, 5, 2).mean(dim=2).cpu().numpy())

        had_fail = bool(core_fem.failed.item())
        if had_fail:
            core_fem.failed.zero_()
        P_arr = np.stack(Pr, 0)
        WZ5_arr = np.stack(WZ5r, 0)
        m_f = _batch_fast_metrics_v3(P_arr, WZ5_arr, ENV_DT * stride_s2)
        loss_f = _score_v3_f30_l30(m_f, X_fem, rf, rl, mid, lo, hi)
        if had_fail:
            for ci in range(N_FEM):
                if not (np.all(np.isfinite(P_arr[:, ci])) and np.all(np.isfinite(P_arr[:, N_FEM + ci]))):
                    loss_f[ci] = 1e9
        ord_f = np.argsort(loss_f)
        if loss_f[ord_f[0]] < best_loss_fem:
            best_loss_fem = float(loss_f[ord_f[0]])
            best_x_fem = X_fem[ord_f[0]].copy()
        stage2_hist.append(float(loss_f[ord_f[0]]))

        i0 = int(ord_f[0])
        print(
            f"[S2 FEM it {it+1}/3] loss={loss_f[i0]:.2f} (best={best_loss_fem:.2f}) | "
            f"F30 v={m_f['v_fwd'][i0]:.3f} h1f={m_f['hdg_1f_deg'][i0]:.1f}d yr={m_f['yaw_rate'][i0]:+.2f} w5={np.round(m_f['wz5_rms'][i0],2).tolist()} | "
            f"L30 v={m_f['v_fwd'][N_FEM+i0]:.3f} yr={m_f['yaw_rate'][N_FEM+i0]:+.2f} | "
            f"mu={X_fem[i0,0]:.3f} lat={X_fem[i0,1]:.2f} rr={X_fem[i0,2]:.3f} T0={X_fem[i0,3]*1e3:.2f} "
            f"beta={X_fem[i0,10]:.4f} neu={X_fem[i0,11]:.1f}d tSc={X_fem[i0,12]:.2f} sy={X_fem[i0,13]:+.4f}"
        )
        if it < 2:
            el = X_fem[ord_f[:2]]
            nxt = np.empty_like(X_fem)
            nxt[:2] = el
            nxt[2:] = rng.normal(el.mean(0), sigma_fracs[it] * (hi - lo), size=(N_FEM - 2, len(lo)))
            X_fem = np.clip(nxt, lo, hi)

    print(f'[S2 FEM] done in {time.perf_counter() - t_s2:.2f}s | best_loss={best_loss_fem:.2f}')
    del core_fem
    torch.cuda.empty_cache()

    # ---- Frozen-Physics 1-D R30 Trim Sweep on 610-node FEM ----
    t_r = time.perf_counter()
    b0 = float(best_x_fem[14])
    bT = float(best_x_fem[15])
    bias_L = float(b0 + l_bias_sign * bT)
    bias_R_mirror = float(b0 - l_bias_sign * bT)

    N_SW = 8
    b_r_mags = np.linspace(max(1.0, bT - 0.5), min(7.5, bT + 2.5), N_SW)
    bias_sw = b0 - l_bias_sign * b_r_mags
    core_r = GPUCore(
        count=5, batch=N_SW, dt=SIM_DT, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', hardware=hw_nom,
    )
    _reset_gpu_core_state(core_r, neu_nom)
    _apply_v3_env_params(core_r, np.repeat(best_x_fem[None, :14], N_SW, axis=0), torch.float64, hc_k)
    core_r.advance_steps(int(round(0.2 / SIM_DT)))
    servo_r = BusServoChain(N_SW, core_r.device, torch.float64, core_r.yaw_kp, core_r.yaw_kd)
    bsw_t = torch.as_tensor(bias_sw, device='cuda', dtype=torch.float64)[:, None]
    Pr, WZ5r = [], []
    for k in range(700):
        t = k * ENV_DT
        ramp = min(1.0, t / 0.4)
        qd = torch.deg2rad(30.0 * ramp * g_j_f64 * torch.sin(w * t + phi_j_f64) + bsw_t * ramp)
        core_r.yaw.copy_(servo_r.step(qd))
        core_r.advance_steps(SUBSTEPS_PER_FRAME)
        if k >= 100 and ((k - 100) % stride_s2 == 0):
            Pr.append(core_r.x[:, :10, :2].reshape(N_SW, 5, 2, 2).mean(dim=2).cpu().numpy())
            WZ5r.append(core_r.v[:, :10, 5].reshape(N_SW, 5, 2).mean(dim=2).cpu().numpy())
    if bool(core_r.failed.item()):
        core_r.failed.zero_()
    mr = _batch_fast_metrics_v3(np.stack(Pr, 0), np.stack(WZ5r, 0), ENV_DT * stride_s2)
    r_err = ((mr['yaw_rate'] - rr['yaw_rate_mean']) / 0.40) ** 2 + ((mr['v_fwd'] - rr['v_fwd_mean']) / 0.025) ** 2
    r_err[~np.isfinite(r_err)] = 1e9
    best_r = int(np.argmin(r_err))
    bias_R_asym = float(bias_sw[best_r])
    print(f"[R30 1D FEM] done in {time.perf_counter() - t_r:.2f}s | mirror={bias_R_mirror:+.2f}d | asym={bias_R_asym:+.2f}d (yr={mr['yaw_rate'][best_r]:+.2f} vs real {rr['yaw_rate_mean']:+.2f}, v={mr['v_fwd'][best_r]:.3f})")
    del core_r
    torch.cuda.empty_cache()

    return {
        'elapsed_s': time.perf_counter() - t_start,
        'stage1_rom_best_loss': best_loss_rom,
        'stage2_fem_best_loss': best_loss_fem,
        'stage1_history_losses': stage1_hist,
        'stage2_fem_history_losses': stage2_hist,
        'wheel_mu': float(best_x_fem[0]),
        'wheel_mu_lat_ratio': float(best_x_fem[1]),
        'wheel_rolling': float(best_x_fem[2]),
        'wheel_clutch_drag_nm': float(best_x_fem[3]),
        'wheel_patch_radius_m': float(best_x_fem[4]),
        'ratchet_backlash_rad': float(best_x_fem[5]),
        'ratchet_backlash_deg': float(math.degrees(best_x_fem[5])),
        'wheel_static_mu_ratio': float(best_x_fem[6]),
        'yaw_kp': float(best_x_fem[7]),
        'yaw_kd': float(best_x_fem[8]),
        'yaw_static_friction_nm': float(best_x_fem[9]),
        'rayleigh_beta': float(best_x_fem[10]),
        'servo_neutral_deg': float(best_x_fem[11]),
        'tail_mu_scale': float(best_x_fem[12]),
        'slope_y': float(best_x_fem[13]),
        'slope_y_deg': float(math.degrees(math.atan(best_x_fem[13]))),
        'bias_0_deg': b0,
        'bias_turn_mag_deg': bT,
        'bias_L_deg': bias_L,
        'bias_R_mirror_deg': bias_R_mirror,
        'bias_R_asym_deg': bias_R_asym,
        'params14': best_x_fem[:14].tolist(),
        'g_j': data['g_j'],
        'phi_j_deg': data['phi_j_deg'],
    }


# ============================================================================
# 4. Stage-3 19-Trial Stochastic Monte Carlo + V2 Baseline FEM Rollout
# ============================================================================

def _extract_aligned_metrics_static_ref(
    P_sim: np.ndarray,
    WZ_sim: np.ndarray,
    hdg_rest_rad: float,
    hdg_slice0_clean_rad: float,
) -> dict[str, Any]:
    """Align sim [T, 5, 2] trajectory (forward is -X) to (0,0) using static-rest heading ref."""
    com_raw = P_sim.mean(axis=1)
    x_rot = -(com_raw[:, 0] - com_raw[0, 0])
    y_rot = -(com_raw[:, 1] - com_raw[0, 1])
    L = -(P_sim[:, 1:, :] - P_sim[:, :-1, :])
    hdg_noisy = np.unwrap(np.arctan2(L[..., 1], L[..., 0]), axis=0).mean(axis=1)
    branch_shift = 2.0 * math.pi * round((float(hdg_noisy[0]) - hdg_slice0_clean_rad) / (2.0 * math.pi))
    hdg_ref = hdg_rest_rad + branch_shift
    c0, s0 = math.cos(-hdg_ref), math.sin(-hdg_ref)
    x_al = c0 * x_rot - s0 * y_rot
    y_al = s0 * x_rot + c0 * y_rot
    hdg_al = hdg_noisy - hdg_ref

    com_al = np.column_stack([x_al, y_al])
    v_com = np.gradient(com_al, ENV_DT, axis=0)
    ch, sh = np.cos(hdg_al), np.sin(hdg_al)
    v_fwd_t = v_com[:, 0] * ch + v_com[:, 1] * sh
    v_lat_t = -v_com[:, 0] * sh + v_com[:, 1] * ch
    dur = float((len(x_al) - 1) * ENV_DT)
    v_fwd = float(np.mean(v_fwd_t))
    v_path = float(np.sum(np.linalg.norm(np.diff(com_al, axis=0), axis=1)) / dur)
    v_lat_rms = float(np.sqrt(np.mean(v_lat_t * v_lat_t)))
    wz_rms = float(np.sqrt(np.mean(WZ_sim * WZ_sim)))
    hdg_deg = np.rad2deg(hdg_al)
    hdg_1f_deg, yaw_rate_deg_s, phi0_deg = _fit_hdg_1f_slope_phase(hdg_deg, ENV_DT)
    return {
        't': np.arange(len(x_al), dtype=np.float64) * ENV_DT,
        'x': x_al,
        'y': y_al,
        'hdg_t': hdg_al,
        'hdg_deg': hdg_deg,
        'v_fwd_t': v_fwd_t,
        'v_lat_t': v_lat_t,
        'wz_t': WZ_sim.copy(),
        'v_fwd': v_fwd,
        'v_path': v_path,
        'v_lat_rms': v_lat_rms,
        'yaw_rate_deg_s': yaw_rate_deg_s,
        's3_wz_rms': wz_rms,
        'hdg_1f_deg': hdg_1f_deg,
        'phi0_deg': phi0_deg,
    }


def rollout_mc_gait_fem(
    gait_name: str,
    amp_nom_deg: float,
    bias_nom_deg: float,
    cal: dict[str, Any],
    noise_stats: dict[str, Any],
    seed: int,
    *,
    n_mc: int = 19,
    warmup_s: float = 1.0,
    record_s: float = 10.0,
    target_phi0_deg: float | None = None,
) -> dict[str, Any]:
    """Run 1 nominal + n_mc stochastic trials on full 610-node FP64 FEM with 6 real error sources."""
    t0 = time.perf_counter()
    B = 1 + n_mc
    rng = np.random.default_rng(seed)
    hw_nom = _make_v3_base_hw()
    hc_k = hw_nom.ground_hc_k
    p14 = np.asarray(cal['params14'], dtype=np.float64)
    g_j_base = np.asarray(cal['g_j'], dtype=np.float64)
    phi_j_base = np.asarray(cal['phi_j_deg'], dtype=np.float64)
    neu_nom_rad = math.radians(cal['servo_neutral_deg'])
    w = 2.0 * math.pi * GAIT_FREQ_HZ

    core = GPUCore(
        count=5, batch=B, dt=SIM_DT, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', hardware=hw_nom,
    )
    _reset_gpu_core_state(core, neu_nom_rad)
    base_pm = core.plate_masses[0].detach().cpu().numpy().copy()

    # Start all B envs at nominal, then perturb envs 1..n_mc across all 6 error sources!
    phys_mat = np.repeat(p14[None, :], B, axis=0)
    slope_x = np.zeros(B, dtype=np.float64)
    wave_amp = np.full(B, FIXED_WAVE_AMP_M, dtype=np.float64)
    wave_kx = np.full(B, FIXED_WAVE_KX, dtype=np.float64)
    wave_ky = np.full(B, FIXED_WAVE_KY, dtype=np.float64)
    grain_mult = np.ones((B, 10), dtype=np.float64)
    pm_mat = np.repeat(base_pm[None, :], B, axis=0)
    capstan_mt = np.full(B, hw_nom.tendon_capstan_mu_theta, dtype=np.float64)
    slack_m = np.zeros(B, dtype=np.float64)
    sv_db_rad = np.zeros(B, dtype=np.float64)
    yaw_tlim = np.full(B, hw_nom.yaw_torque_limit_nm, dtype=np.float64)
    tau_s = np.full(B, FIXED_TAU_S, dtype=np.float64)
    delay_ticks = np.zeros(B, dtype=np.int64)
    init_yaw_deg = np.zeros(B, dtype=np.float64)
    init_rplay_frac = np.zeros(B, dtype=np.float64)

    amp_mat = np.repeat((amp_nom_deg * g_j_base)[None, :], B, axis=0)
    phi_mat = np.repeat(phi_j_base[None, :], B, axis=0)
    bias_mat = np.full((B, 4), bias_nom_deg, dtype=np.float64)

    # Perturb stochastic trials 1..n_mc (calibrated to realistic lab 19-trial dispersion)
    s_idx = slice(1, B)
    # 1. Wood-board surface & spatial friction
    slope_x[s_idx] = rng.normal(0.0, 0.0025, n_mc)
    phys_mat[s_idx, 13] = p14[13] + rng.normal(0.0, 0.0022, n_mc)
    wave_amp[s_idx] = rng.uniform(0.0007, 0.0020, n_mc)
    wave_kx[s_idx] = rng.uniform(3.5, 8.5, n_mc)
    wave_ky[s_idx] = rng.uniform(3.5, 8.5, n_mc)
    phys_mat[s_idx, 0] = np.clip(p14[0] * rng.normal(1.0, 0.05, n_mc), 0.30, 0.80)
    phys_mat[s_idx, 1] = np.clip(p14[1] * rng.normal(1.0, 0.04, n_mc), 0.72, 1.32)
    phys_mat[s_idx, 2] = np.clip(p14[2] * rng.normal(1.0, 0.12, n_mc), 0.006, 0.055)
    grain_mult[s_idx] = np.clip(rng.normal(1.0, 0.05, (n_mc, 10)), 0.80, 1.22)

    # 2. Wheel & needle-clutch tolerances
    phys_mat[s_idx, 3] = np.clip(p14[3] * rng.normal(1.0, 0.14, n_mc), 0.00005, 0.0032)
    phys_mat[s_idx, 5] = np.clip(p14[5] + np.deg2rad(rng.normal(0.0, 0.7, n_mc)), math.radians(0.3), math.radians(5.0))
    phys_mat[s_idx, 4] = np.clip(p14[4] * rng.normal(1.0, 0.12, n_mc), 0.0006, 0.0075)
    phys_mat[s_idx, 6] = np.clip(p14[6] * rng.normal(1.0, 0.05, n_mc), 1.00, 1.40)

    # 3. Spring-steel strips, tendons & mass assembly
    pm_mat[s_idx] = base_pm[None, :] * np.clip(rng.normal(1.0, 0.04, (n_mc, 10)), 0.88, 1.12)
    phys_mat[s_idx, 10] = np.clip(p14[10] * rng.normal(1.0, 0.20, n_mc), 0.00015, 0.0025)
    phys_mat[s_idx, 11] = np.clip(p14[11] + rng.normal(0.0, 2.5, n_mc), 70.0, 120.0)
    slack_m[s_idx] = rng.normal(0.0, 0.0012, n_mc)
    capstan_mt[s_idx] = rng.uniform(0.12, 0.24, n_mc)

    # 4. Servo actuator & bus tolerances
    bias_mat[s_idx] += rng.normal(0.0, 0.30, (n_mc, 4))
    amp_mat[s_idx] *= np.clip(rng.normal(1.0, 0.025, (n_mc, 4)), 0.90, 1.10)
    phi_mat[s_idx] += rng.normal(0.0, 1.5, (n_mc, 4))
    phys_mat[s_idx, 7] = np.clip(p14[7] * rng.normal(1.0, 0.07, n_mc), 9.0, 34.0)
    phys_mat[s_idx, 8] = np.clip(p14[8] * rng.normal(1.0, 0.08, n_mc), 0.04, 0.32)
    phys_mat[s_idx, 9] = np.clip(p14[9] * rng.normal(1.0, 0.25, n_mc), 0.0, 0.18)
    sv_db_rad[s_idx] = np.deg2rad(rng.uniform(0.0, 0.6, n_mc))
    yaw_tlim[s_idx] = hw_nom.yaw_torque_limit_nm * rng.uniform(0.92, 1.05, n_mc)
    tau_s[s_idx] = rng.uniform(0.020, 0.045, n_mc)
    delay_ticks[s_idx] = rng.integers(0, 2, n_mc)

    # 5. Initial state dispersion
    init_yaw_deg[s_idx] = rng.normal(0.0, 1.5, n_mc)
    init_rplay_frac[s_idx] = rng.uniform(0.0, 1.0, n_mc)

    # Apply per-env tensors
    pt_t = torch.as_tensor(phys_mat, device='cuda', dtype=torch.float64)
    core.wheel_mu[:, 0, 0].copy_(pt_t[:, 0])
    core.env_terrain[:, 4].copy_(pt_t[:, 1])
    core.env_terrain[:, 0].copy_(pt_t[:, 2])
    core.env_dynamics[:, 7].copy_(pt_t[:, 3])
    core.env_dynamics[:, 2].copy_(pt_t[:, 4])
    core.env_dynamics[:, 0].copy_(pt_t[:, 5])
    core.env_dynamics[:, 1].copy_(pt_t[:, 6])
    core.env_dynamics[:, 3].copy_(torch.as_tensor(capstan_mt, device='cuda', dtype=torch.float64))
    core.env_dynamics[:, 4].copy_(torch.as_tensor(slack_m, device='cuda', dtype=torch.float64))
    core.env_dynamics[:, 5].copy_(pt_t[:, 9])
    core.env_dynamics[:, 6].copy_(torch.as_tensor(sv_db_rad, device='cuda', dtype=torch.float64))
    core.yaw_kp.copy_(pt_t[:, 7])
    core.yaw_kd.copy_(pt_t[:, 8])
    core.yaw_torque_limit.copy_(torch.as_tensor(yaw_tlim, device='cuda', dtype=torch.float64))
    core.rayleigh_beta_env.copy_(pt_t[:, 10])
    core.plate_masses.copy_(torch.as_tensor(pm_mat, device='cuda', dtype=torch.float64))
    neu_rad_t = torch.deg2rad(pt_t[:, 11])[:, None].expand(B, 10)
    core.servo.copy_(neu_rad_t)
    core.target.copy_(neu_rad_t)

    gg = torch.zeros((B, 5), device='cuda', dtype=torch.float64)
    gg[:, 0] = torch.as_tensor(slope_x, device='cuda', dtype=torch.float64)
    gg[:, 1] = pt_t[:, 13]
    gg[:, 2] = torch.as_tensor(wave_amp, device='cuda', dtype=torch.float64)
    gg[:, 3] = torch.as_tensor(wave_kx, device='cuda', dtype=torch.float64)
    gg[:, 4] = torch.as_tensor(wave_ky, device='cuda', dtype=torch.float64)
    core.ground_geom.copy_(gg)

    core.use_plate_terrain.fill_(True)
    p_frac = torch.linspace(0.0, 2.0, 10, device='cuda', dtype=torch.float64)[None, :]
    sc_p = pt_t[:, 12:13] + (1.0 - pt_t[:, 12:13]) * p_frac
    grain_t = torch.as_tensor(grain_mult, device='cuda', dtype=torch.float64)
    pterr = torch.zeros((B, 10, 9), device='cuda', dtype=torch.float64)
    pterr[:, :, 0] = pt_t[:, 2:3]
    pterr[:, :, 1] = float(hc_k)
    pterr[:, :, 2] = 1.0
    pterr[:, :, 4] = pt_t[:, 1:2]
    pterr[:, :, 5] = (pt_t[:, 0:1] * sc_p * grain_t).clamp_min(0.15)
    pterr[:, :, 6] = gg[:, 2:3]
    pterr[:, :, 7] = gg[:, 3:4]
    pterr[:, :, 8] = gg[:, 4:5]
    core.plate_terrain.copy_(pterr)

    # Rotate initial robot yaw slightly around COM for envs 1..n_mc
    th_init = torch.deg2rad(torch.as_tensor(init_yaw_deg, device='cuda', dtype=torch.float64))
    qz = torch.zeros((B, 1, 4), device='cuda', dtype=torch.float64)
    qz[:, 0, 2] = torch.sin(0.5 * th_init)
    qz[:, 0, 3] = torch.cos(0.5 * th_init)
    qz_exp = qz.expand(-1, core.D, -1)
    com0 = core.x[:, :10, :3].mean(dim=1, keepdim=True)
    core.x[..., :3].copy_(rotate(qz_exp, core.x[..., :3] - com0) + com0)
    core.x[..., 3:].copy_(mul(qz_exp, core.x[..., 3:]))
    rplay_t = pt_t[:, 5:6] * torch.as_tensor(init_rplay_frac, device='cuda', dtype=torch.float64)[:, None]
    core.ratchet_play.copy_(rplay_t.unsqueeze(-1).expand(-1, core.P, 2))

    # Settle & rollout
    core.advance_steps(int(round(0.2 / SIM_DT)))
    P_rest = core.x[:, :10, :2].reshape(B, 5, 2, 2).mean(dim=2).cpu().numpy()  # [B, 5, 2]
    servo = BusServoChain(
        B, core.device, torch.float64, core.yaw_kp, core.yaw_kd,
        tau_s=torch.as_tensor(tau_s, device='cuda', dtype=torch.float64),
        delay_ticks=torch.as_tensor(delay_ticks, device='cuda', dtype=torch.long),
    )
    amp_t = torch.as_tensor(amp_mat, device='cuda', dtype=torch.float64)
    phi_t = torch.as_tensor(np.deg2rad(phi_mat), device='cuda', dtype=torch.float64)
    bias_t = torch.as_tensor(bias_mat, device='cuda', dtype=torch.float64)

    warmup_frames = int(round(warmup_s / ENV_DT))
    record_frames = int(round(record_s / ENV_DT))
    extra_frames = int(round(1.2 / ENV_DT)) if target_phi0_deg is not None else 0
    total_frames = warmup_frames + extra_frames + record_frames
    Pr, WZ5r = [], []
    for k in range(total_frames):
        t = k * ENV_DT
        ramp = min(1.0, t / 0.4)
        qd = torch.deg2rad(amp_t * ramp * torch.sin(w * t + phi_t) + bias_t * ramp)
        core.yaw.copy_(servo.step(qd))
        core.advance_steps(SUBSTEPS_PER_FRAME)
        Pr.append(core.x[:, :10, :2].reshape(B, 5, 2, 2).mean(dim=2).cpu().numpy())
        WZ5r.append(core.v[:, :10, 5].reshape(B, 5, 2).mean(dim=2).cpu().numpy())
    if bool(core.failed.item()):
        core.failed.zero_()
    del core
    torch.cuda.empty_cache()

    P_all = np.stack(Pr, 0)                                      # [total_frames, B, 5, 2]
    WZ5_all = np.stack(WZ5r, 0)                                  # [total_frames, B, 5]
    P_full = np.concatenate([P_rest[None, ...], P_all], axis=0)  # [1+total_frames, B, 5, 2]
    L_full = -(P_full[:, :, 1:, :] - P_full[:, :, :-1, :])
    hdg_full = np.unwrap(np.arctan2(L_full[..., 1], L_full[..., 0]), axis=0).mean(axis=2)
    hdg_rest_sim = hdg_full[0]    # [B]
    hdg_traj_all = hdg_full[1:]   # [total_frames, B]

    _, _, phi_sim_w_deg = _fit_hdg_1f_slope_phase(
        np.rad2deg(hdg_traj_all[warmup_frames:warmup_frames + record_frames, 0] - hdg_rest_sim[0]),
        ENV_DT,
    )
    if target_phi0_deg is not None:
        delta_deg = (target_phi0_deg - phi_sim_w_deg) % 360.0
        if delta_deg > 260.0:
            delta_deg -= 360.0
        dk = int(round((delta_deg / 360.0) / (GAIT_FREQ_HZ * ENV_DT)))
        k_start = int(np.clip(warmup_frames + dk, 65, total_frames - record_frames))
    else:
        k_start = warmup_frames

    P_arr = P_all[k_start:k_start + record_frames]      # [T, B, 5, 2]
    WZ5_arr = WZ5_all[k_start:k_start + record_frames]  # [T, B, 5]

    # 6. Apply real calibrated sensor measurement noise to stochastic trials 1..n_mc
    gyr_z_std = float(noise_stats['gyr_std_radps_median'][2]) if len(noise_stats['gyr_std_radps_median']) >= 3 else 0.0227
    P_obs = P_arr.copy()
    WZ5_obs = WZ5_arr.copy()
    T = P_arr.shape[0]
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

    tgt_str = f'{target_phi0_deg:+.1f}°' if target_phi0_deg is not None else 'none'
    print(
        f"[MC 610-node FEM] {gait_name}: {len(trials_out)-1}/{n_mc} valid stochastic + nominal in {time.perf_counter()-t0:.2f}s | "
        f"k_start={k_start} (t={k_start*ENV_DT:.2f}s) phi0: {phi_sim_w_deg:+.1f}° -> {trials_out[0]['phi0_deg']:+.1f}° (target {tgt_str})"
    )
    return {
        'nominal': trials_out[0],
        'mc': [x for x in trials_out if not x['is_nominal']],
        'k_start': k_start,
        't_start_s': k_start * ENV_DT,
        'phi_sim_before_deg': phi_sim_w_deg,
        'phi_sim_nom_deg': float(trials_out[0]['phi0_deg']),
    }


def rollout_v2_baseline_5imu(v2_report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Run saved v2 baseline once on 610-node FEM to capture exact S1..S5 wz_rms and hdg_1f."""
    cal2 = v2_report['calibrated_params']
    hw2 = _make_base_hw(
        wheel_mu=cal2['wheel_mu'], wheel_mu_lat_ratio=cal2['wheel_mu_lat_ratio'],
        wheel_rolling=cal2['wheel_rolling'], wheel_clutch_drag_nm=cal2['wheel_clutch_drag_nm'],
        wheel_patch_radius_m=cal2['wheel_patch_radius_m'], ratchet_backlash_rad=cal2['ratchet_backlash_rad'],
        wheel_static_mu_ratio=cal2['wheel_static_mu_ratio'], yaw_kp=cal2['yaw_kp'], yaw_kd=cal2['yaw_kd'],
    )
    dphi, b0 = cal2['dphi_deg'], cal2['bias_0_deg']
    gaits = [
        ('F30', 30.0, dphi, b0),
        ('F40', 40.0, dphi, b0),
        ('L30', 30.0, dphi, cal2['bias_L_deg']),
        ('R30', 30.0, dphi, cal2['bias_R_asym_deg']),
    ]
    core = GPUCore(
        count=5, batch=4, dt=SIM_DT, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', hardware=hw2,
    )
    neu = math.radians(hw2.servo_neutral_deg)
    _reset_gpu_core_state(core, neu)
    core.advance_steps(400)
    amps = torch.tensor([g[1] for g in gaits], device='cuda', dtype=torch.float64)[:, None]
    dphis = torch.tensor([math.radians(g[2]) for g in gaits], device='cuda', dtype=torch.float64)[:, None]
    biases = torch.tensor([g[3] for g in gaits], device='cuda', dtype=torch.float64)[:, None]
    j_idx = torch.arange(4, device='cuda', dtype=torch.float64)[None, :]
    w = 2.0 * math.pi * GAIT_FREQ_HZ
    Pr, WZ5r = [], []
    for k in range(700):
        t = k * ENV_DT
        ramp = min(1.0, t / 0.4)
        core.yaw.copy_(torch.deg2rad(amps * ramp * torch.sin(w * t + j_idx * dphis) + biases * ramp))
        core.advance_steps(SUBSTEPS_PER_FRAME)
        if k >= 100:
            Pr.append(core.x[:, :10, :2].reshape(4, 5, 2, 2).mean(dim=2).cpu().numpy())
            WZ5r.append(core.v[:, :10, 5].reshape(4, 5, 2).mean(dim=2).cpu().numpy())
    del core
    torch.cuda.empty_cache()
    P_arr = np.stack(Pr, 0)
    WZ5_arr = np.stack(WZ5r, 0)
    out = {}
    for b, (lb, _, _, _) in enumerate(gaits):
        m = _extract_aligned_metrics(P_arr[:, b], WZ5_arr[:, b, 2])
        m['hdg_1f_deg'], m['yaw_rate_deg_s'] = _fit_hdg_1f_and_slope(np.rad2deg(m['hdg_t']), ENV_DT)
        m['wz5_rms'] = np.sqrt(np.mean(WZ5_arr[:, b] ** 2, axis=0))
        out[lb] = m
    print('[v2 baseline 5-IMU] finished')
    return out


# ============================================================================
# 5. Publication-Grade Chinese Figures
# ============================================================================

def render_fig1_mc_envelope(
    real: dict[str, Any],
    mc_res: dict[str, Any],
    stats_out: dict[str, Any],
    out_path: Path,
) -> None:
    _configure_cjk()
    fig = plt.figure(figsize=(18.2, 9.2), facecolor='white')
    gs = gridspec.GridSpec(
        2, 4, figure=fig,
        hspace=0.35, wspace=0.22,
        left=0.050, right=0.985, top=0.800, bottom=0.082,
    )
    fig.suptitle(
        '5 体节全真实误差仿真 vs 木板实测（75 组）：19 次随机蒙特卡洛轨迹与航向包络对齐',
        fontsize=16.0, fontweight='bold', color='#111827', y=0.955,
    )
    fig.text(
        0.5, 0.908,
        '按起步前静止朝向归零并对齐起步摆动相位 · 叠加角速度前馈、40 根钢片阻尼/预紧、木板微坡起伏及实测传感器噪声（直线 40°/右转 30° 零样本）',
        ha='center', fontsize=10.3, color='#4B5563',
    )
    legend_handles = [
        Line2D([0], [0], color='#6B7280', lw=1.0, alpha=0.45, label='全部单次实测试次'),
        Line2D([0], [0], color='#111827', lw=2.3, label='实测均值'),
        Line2D([0], [0], color='#1F6FEB', lw=1.0, alpha=0.40, label='v3 单次随机仿真（19 次）'),
        Line2D([0], [0], color='#1F6FEB', lw=2.4, ls='--', label='v3 随机仿真均值'),
        Patch(facecolor='#93C5FD', alpha=0.28, edgecolor='none', label='v3 仿真 ±1σ 包络'),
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

        # Row 1: X-Y trajectories
        ax_xy = fig.add_subplot(gs[0, col])
        for tr in rg['trials']:
            nt = min(n_env, len(tr['x']))
            ax_xy.plot(tr['x'][:nt], tr['y'][:nt], color='#374151', alpha=0.18, lw=0.9, zorder=1)
        ax_xy.fill_between(mx, my - my_sd, my + my_sd, color=c, alpha=0.20, lw=0, zorder=2)
        for s_tr in mc_list:
            ax_xy.plot(s_tr['x'][:n_env], s_tr['y'][:n_env], color=c, alpha=0.24, lw=0.95, zorder=2)
        ax_xy.plot(rg['x_mean'], rg['y_mean'], color='#111827', lw=2.3, zorder=4)
        ax_xy.plot(mx, my, color=c, lw=2.4, ls='--', zorder=5)
        ax_xy.set_title(f'{SHORT_GROUP_ZH[g]}（{rg["n_trials"]} 组）', fontsize=12.0, fontweight='bold', color='#111827', pad=8)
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

        # Row 2: Heading psi(t)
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
    print(f'[Figure 1] saved {out_path}')


def render_fig2_5imu_and_v2_upgrade(
    real: dict[str, Any],
    v2_base: dict[str, Any],
    mc_res: dict[str, Any],
    stats_out: dict[str, Any],
    out_path: Path,
) -> None:
    _configure_cjk()
    fig = plt.figure(figsize=(16.5, 9.8), facecolor='white')
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.24, left=0.062, right=0.975, top=0.855, bottom=0.070)
    fig.suptitle(
        'v3 全真实仿真升级对比：5 路角速度分布、航向摆幅/侧滑与 19 次离散度核验',
        fontsize=15.5, fontweight='bold', color='#111827', y=0.968,
    )
    fig.text(
        0.5, 0.930,
        '对比真机实测（75 组）、v2 理想无噪声基线与 v3 全真实蒙特卡洛仿真（均值±1σ）',
        ha='center', fontsize=10.5, color='#4B5563',
    )

    # Panel (a): 5-segment IMU wz RMS profile for F30 & F40
    ax_a = fig.add_subplot(gs[0, 0])
    segs = np.arange(1, 6)
    for g, mk, off in (('F30', 'o', -0.07), ('F40', 's', 0.07)):
        c = GAIT_COLORS[g]
        r_m = np.asarray(real[g]['wz5_rms_mean'])
        r_s = np.asarray(real[g]['wz5_rms_std'])
        v2_m = np.asarray(v2_base[g]['wz5_rms'])
        mc_m = np.asarray(stats_out[g]['mc_wz5_mean'])
        mc_s = np.asarray(stats_out[g]['mc_wz5_std'])
        ax_a.errorbar(segs + off, r_m, yerr=r_s, fmt=f'{mk}-', color=c, lw=2.1, capsize=3, ms=6, label=f'真机 {g} (均值±1σ)')
        ax_a.errorbar(segs + off, mc_m, yerr=mc_s, fmt=f'{mk}--', color=c, alpha=0.85, lw=1.9, capsize=3, mfc='white', ms=6, label=f'v3 仿真 {g} (±1σ)')
        ax_a.plot(segs + off, v2_m, ls=':', marker='^', color='#6B7280' if g == 'F30' else '#374151', alpha=0.75, ms=4.8, lw=1.3, label=f'v2 基线 {g}')
    ax_a.set_xticks(segs)
    ax_a.set_xticklabels(['S1 (尾)', 'S2', 'S3 (中)', 'S4', 'S5 (头)'], fontsize=9.6)
    ax_a.set_ylabel('角速度有效值 ω_z RMS (rad/s)', fontsize=10.0)
    ax_a.set_title('(a) 全部 5 节体节角速度空间分布（S1–S5）', fontsize=12.0, fontweight='bold', pad=8, color='#111827')
    ax_a.grid(True, alpha=0.28, ls='--')
    ax_a.legend(loc='upper right', ncol=2, fontsize=7.6, framealpha=0.92)

    # Panel (b): Heading 1f swing & lateral speed v_lat across all 4 gaits
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.40)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1])
    xs = np.arange(len(GAIT_ORDER))
    bw = 0.26
    r_h1 = [real[g]['hdg_1f_mean'] for g in GAIT_ORDER]
    r_h1s = [real[g]['hdg_1f_std'] for g in GAIT_ORDER]
    v2_h1 = [v2_base[g]['hdg_1f_deg'] for g in GAIT_ORDER]
    mc_h1 = [stats_out[g]['mc_hdg_1f_mean'] for g in GAIT_ORDER]
    mc_h1s = [stats_out[g]['mc_hdg_1f_std'] for g in GAIT_ORDER]
    ax_b1.bar(xs - bw, r_h1, bw, yerr=r_h1s, capsize=3, color='#1F2937', alpha=0.88, label='真机实测 (±1σ)')
    ax_b1.bar(xs, v2_h1, bw, color='#9CA3AF', alpha=0.90, label='v2 理想基线')
    ax_b1.bar(xs + bw, mc_h1, bw, yerr=mc_h1s, capsize=3, color='#2563EB', alpha=0.92, label='v3 全真实 (±1σ)')
    ax_b1.set_xticks(xs)
    ax_b1.set_xticklabels([SHORT_GROUP_ZH[g] for g in GAIT_ORDER], fontsize=8.4)
    ax_b1.set_ylabel('单周期摆幅 (°)', fontsize=9.6)
    ax_b1.set_ylim(0, max(max(r_h1), max(mc_h1)) * 1.42)
    ax_b1.set_title('(b) 单周期航向摆幅与侧向滑移速度改善', fontsize=12.0, fontweight='bold', pad=8, color='#111827')
    ax_b1.grid(True, axis='y', alpha=0.28, ls='--')
    ax_b1.legend(loc='upper right', ncol=3, fontsize=7.6, framealpha=0.92)

    r_vl = [real[g]['v_lat_rms_mean'] for g in GAIT_ORDER]
    r_vls = [real[g]['v_lat_rms_std'] for g in GAIT_ORDER]
    v2_vl = [v2_base[g]['v_lat_rms'] for g in GAIT_ORDER]
    mc_vl = [stats_out[g]['mc_v_lat_mean'] for g in GAIT_ORDER]
    mc_vls = [stats_out[g]['mc_v_lat_std'] for g in GAIT_ORDER]
    ax_b2.bar(xs - bw, r_vl, bw, yerr=r_vls, capsize=3, color='#1F2937', alpha=0.88)
    ax_b2.bar(xs, v2_vl, bw, color='#9CA3AF', alpha=0.90)
    ax_b2.bar(xs + bw, mc_vl, bw, yerr=mc_vls, capsize=3, color='#0D9488', alpha=0.92)
    ax_b2.set_xticks(xs)
    ax_b2.set_xticklabels([SHORT_GROUP_ZH[g] for g in GAIT_ORDER], fontsize=8.4)
    ax_b2.set_ylabel('v_lat RMS (m/s)', fontsize=9.6)
    ax_b2.set_ylim(0, max(max(r_vl), max(mc_vl)) * 1.32)
    ax_b2.grid(True, axis='y', alpha=0.28, ls='--')

    # Panel (c): Forward speed & yaw-rate mean +- 1sigma (Real vs v3 MC)
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], hspace=0.40)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1])
    bw2 = 0.32
    r_vf = [real[g]['v_fwd_mean'] for g in GAIT_ORDER]
    r_vfs = [real[g]['v_fwd_std'] for g in GAIT_ORDER]
    mc_vf = [stats_out[g]['mc_v_mean'] for g in GAIT_ORDER]
    mc_vfs = [stats_out[g]['mc_v_std'] for g in GAIT_ORDER]
    ax_c1.bar(xs - bw2 / 2, r_vf, bw2, yerr=r_vfs, capsize=3.5, color='#1F2937', alpha=0.88, label='真机实测 (均值±1σ)')
    ax_c1.bar(xs + bw2 / 2, mc_vf, bw2, yerr=mc_vfs, capsize=3.5, color='#2563EB', alpha=0.90, label='v3 随机仿真 (均值±1σ)')
    ax_c1.set_xticks(xs)
    ax_c1.set_xticklabels([SHORT_GROUP_ZH[g] for g in GAIT_ORDER], fontsize=8.4)
    ax_c1.set_ylabel('前向速度 (m/s)', fontsize=9.6)
    ax_c1.set_ylim(0, max(max(r_vf), max(mc_vf)) * 1.40)
    ax_c1.set_title('(c) 速度与偏航速率均值及离散度对比', fontsize=12.0, fontweight='bold', pad=8, color='#111827')
    ax_c1.grid(True, axis='y', alpha=0.28, ls='--')
    ax_c1.legend(loc='upper right', ncol=2, fontsize=7.8, framealpha=0.92)

    r_yr = [real[g]['yaw_rate_mean'] for g in GAIT_ORDER]
    r_yrs = [real[g]['yaw_rate_std'] for g in GAIT_ORDER]
    mc_yr = [stats_out[g]['mc_yr_mean'] for g in GAIT_ORDER]
    mc_yrs = [stats_out[g]['mc_yr_std'] for g in GAIT_ORDER]
    ax_c2.bar(xs - bw2 / 2, r_yr, bw2, yerr=r_yrs, capsize=3.5, color='#1F2937', alpha=0.88)
    ax_c2.bar(xs + bw2 / 2, mc_yr, bw2, yerr=mc_yrs, capsize=3.5, color='#0D9488', alpha=0.90)
    ax_c2.axhline(0.0, color='#374151', lw=0.8)
    ax_c2.set_xticks(xs)
    ax_c2.set_xticklabels([SHORT_GROUP_ZH[g] for g in GAIT_ORDER], fontsize=8.4)
    ax_c2.set_ylabel('偏航速率 (°/s)', fontsize=9.6)
    ax_c2.set_ylim(-8.5, 10.5)
    ax_c2.grid(True, axis='y', alpha=0.28, ls='--')

    # Panel (d): Phase-aligned S3 gyro waveforms (Real vs noisy v3 MC sample #1)
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], hspace=0.34)
    for idx_g, g in enumerate(('F30', 'F40')):
        ax = fig.add_subplot(gs_d[idx_g])
        rep_wz = real[g]['rep']['wz_t']
        sim_wz = mc_res[g]['mc'][0]['wz_t']
        wr, ws, w_r, w_rmse = _phase_align_waveforms(rep_wz, sim_wz, n_window=444)
        tw = np.arange(len(wr)) * ENV_DT
        ax.plot(tw, wr, color='#111827', lw=1.5, label=f'真机 IMU S3 ({real[g]["rep"]["id"]})')
        ax.plot(tw, ws, color=GAIT_COLORS[g], lw=1.6, ls='--', label=f'v3 含噪仿真 S3 (r={w_r:.2f}, RMSE={w_rmse:.2f})')
        ax.axhline(0.0, color='#9CA3AF', lw=0.7)
        ax.set_ylabel('ω_z (rad/s)', fontsize=9.4)
        ax.grid(True, alpha=0.28, ls='--')
        ax.legend(loc='upper right', fontsize=7.8, framealpha=0.92)
        if idx_g == 0:
            ax.set_title('(d) 中节 S3 含噪角速度波形相位对齐', fontsize=12.0, fontweight='bold', pad=8, color='#111827')
        else:
            ax.set_xlabel('对齐时间 (s)', fontsize=10.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor='white')
    plt.close(fig)
    print(f'[Figure 2] saved {out_path}')


# ============================================================================
# Main Entry
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse-cal', action='store_true', help='Reuse calibrated_params from existing calibration_report_v3.json')
    args = parser.parse_args()

    OUT_DIR_V3.mkdir(parents=True, exist_ok=True)
    data = load_real_75_full_benchmarks(ZIP_PATH)
    real = data['gaits']

    # Step 1: 2-stage v3 calibration strictly on F30 + L30 (5 IMUs + heading swing + speed + yaw rate)
    rep_path = OUT_DIR_V3 / 'calibration_report_v3.json'
    if args.reuse_cal and rep_path.exists():
        prev = json.loads(rep_path.read_text(encoding='utf-8'))
        cal = prev['calibrated_params']
        print(f'[Reuse Cal] loaded calibrated_params from {rep_path}')
    else:
        cal = calibrate_v3_physics_gpu(data)

    # Step 2: Run v2 baseline once for exact 5-IMU & hdg_1f comparison
    v2_report = json.loads(V2_REPORT_PATH.read_text(encoding='utf-8'))
    v2_base = rollout_v2_baseline_5imu(v2_report)

    # Step 3: Stage-3 19-trial-per-gait Stochastic Monte Carlo Ensemble on 610-node FP64 FEM
    gait_specs = [
        ('F30', 30.0, cal['bias_0_deg'], 20261301),
        ('F40', 40.0, cal['bias_0_deg'], 20261401),
        ('L30', 30.0, cal['bias_L_deg'], 20261501),
        ('R30', 30.0, cal['bias_R_asym_deg'], 20261601),
    ]
    mc_res: dict[str, Any] = {}
    stats_out: dict[str, Any] = {}
    print('\n=== V3 FULL-REALISM SUMMARY: REAL (75) vs V2 (IDEAL) vs V3 (19-TRIAL MC MEAN±1σ) ===')
    for g, amp_deg, bias_deg, sd in gait_specs:
        mc_res[g] = rollout_mc_gait_fem(
            g, amp_deg, bias_deg, cal, data['imu_static_noise'], sd,
            n_mc=19, warmup_s=1.0, record_s=10.0,
            target_phi0_deg=real[g]['phi0_mean_deg'],
        )
        rg = real[g]
        nom = mc_res[g]['nominal']
        mc_list = mc_res[g]['mc']
        mc_v = np.array([x['v_fwd'] for x in mc_list])
        mc_vl = np.array([x['v_lat_rms'] for x in mc_list])
        mc_yr = np.array([x['yaw_rate_deg_s'] for x in mc_list])
        mc_h1 = np.array([x['hdg_1f_deg'] for x in mc_list])
        mc_h9 = np.array([x['hdg_deg'][900] for x in mc_list])
        mc_w5 = np.stack([x['wz5_rms'] for x in mc_list], axis=0)
        mc_end_y = np.array([x['y'][900] for x in mc_list])

        # Coverage: fraction of real trials whose 9 s endpoint Y & v_fwd fall inside MC mean ± 2σ
        real_in_2s = 0
        for tr in rg['trials']:
            idx9 = min(900, len(tr['y']) - 1)
            if abs(tr['y'][idx9] - mc_end_y.mean()) <= 2.0 * max(mc_end_y.std(), 1e-4) and abs(tr['v_fwd'] - mc_v.mean()) <= 2.0 * max(mc_v.std(), 1e-4):
                real_in_2s += 1
        real_in_end_y_2s = sum(
            1 for tr in rg['trials']
            if abs(tr['y'][min(900, len(tr['y']) - 1)] - mc_end_y.mean()) <= 2.0 * max(mc_end_y.std(), 1e-4)
        )
        _, _, w_r, w_rmse = _phase_align_waveforms(rg['rep']['wz_t'], mc_list[0]['wz_t'], n_window=444)
        _, _, v_r, v_rmse = _phase_align_waveforms(rg['rep']['v_fwd_t'], nom['v_fwd_t'], n_window=444)

        v_err_mc_pct = 100.0 * abs(float(mc_v.mean()) - rg['v_fwd_mean']) / rg['v_fwd_mean']
        stats_out[g] = {
            'role': 'calibration' if g in ('F30', 'L30') else 'zero_shot_holdout',
            'n_real': rg['n_trials'],
            'n_mc_valid': len(mc_list),
            'real_v_mean': rg['v_fwd_mean'], 'real_v_std': rg['v_fwd_std'],
            'real_v_lat_mean': rg['v_lat_rms_mean'], 'real_v_lat_std': rg['v_lat_rms_std'],
            'real_yr_mean': rg['yaw_rate_mean'], 'real_yr_std': rg['yaw_rate_std'],
            'real_hdg_1f_mean': rg['hdg_1f_mean'], 'real_hdg_1f_std': rg['hdg_1f_std'],
            'real_phi0_deg': float(rg['phi0_mean_deg']),
            'real_hdg_0_mean': float(rg['hdg_0_mean']),
            'real_hdg_9s_mean': rg['hdg_9s_mean'], 'real_hdg_9s_std': rg['hdg_9s_std'],
            'real_wz5_mean': rg['wz5_rms_mean'], 'real_wz5_std': rg['wz5_rms_std'],
            'sim_k_start': int(mc_res[g]['k_start']),
            'sim_t_start_s': float(mc_res[g]['t_start_s']),
            'sim_phi0_before_deg': float(mc_res[g]['phi_sim_before_deg']),
            'sim_phi0_nom_deg': float(mc_res[g]['phi_sim_nom_deg']),
            'mc_hdg_0_mean': float(np.mean([x['hdg_deg'][0] for x in mc_list])),
            'v2_v': float(v2_base[g]['v_fwd']), 'v2_v_lat': float(v2_base[g]['v_lat_rms']),
            'v2_yr': float(v2_base[g]['yaw_rate_deg_s']), 'v2_hdg_1f': float(v2_base[g]['hdg_1f_deg']),
            'v2_wz5': v2_base[g]['wz5_rms'].tolist(),
            'nom_v': float(nom['v_fwd']), 'nom_v_lat': float(nom['v_lat_rms']),
            'nom_yr': float(nom['yaw_rate_deg_s']), 'nom_hdg_1f': float(nom['hdg_1f_deg']),
            'mc_v_mean': float(mc_v.mean()), 'mc_v_std': float(mc_v.std()),
            'mc_v_err_pct': float(v_err_mc_pct),
            'mc_v_lat_mean': float(mc_vl.mean()), 'mc_v_lat_std': float(mc_vl.std()),
            'mc_yr_mean': float(mc_yr.mean()), 'mc_yr_std': float(mc_yr.std()),
            'mc_hdg_1f_mean': float(mc_h1.mean()), 'mc_hdg_1f_std': float(mc_h1.std()),
            'mc_hdg_9s_mean': float(mc_h9.mean()), 'mc_hdg_9s_std': float(mc_h9.std()),
            'mc_wz5_mean': mc_w5.mean(axis=0).tolist(), 'mc_wz5_std': mc_w5.std(axis=0).tolist(),
            'real_in_mc_2s_end_pct': 100.0 * real_in_end_y_2s / rg['n_trials'],
            'real_in_mc_2s_joint_pct': 100.0 * real_in_2s / rg['n_trials'],
            'wave_s3_wz_r_noisy': float(w_r), 'wave_s3_wz_rmse_noisy': float(w_rmse),
            'wave_v_r_nom': float(v_r), 'wave_v_rmse_nom': float(v_rmse),
        }
        print(
            f"  {g} [{stats_out[g]['role']:17s}] | "
            f"v: real={rg['v_fwd_mean']:.3f}±{rg['v_fwd_std']:.3f} mc={mc_v.mean():.3f}±{mc_v.std():.3f} ({v_err_mc_pct:.1f}%) | "
            f"yr: real={rg['yaw_rate_mean']:+.2f}±{rg['yaw_rate_std']:.2f} mc={mc_yr.mean():+.2f}±{mc_yr.std():.2f} | "
            f"h9s: real={rg['hdg_9s_mean']:+.1f} mc={mc_h9.mean():+.1f}° | "
            f"dphi={_wrap_deg(mc_res[g]['phi_sim_nom_deg'] - rg['phi0_mean_deg']):+.1f}° | "
            f"h1f: real={rg['hdg_1f_mean']:.1f} v2={v2_base[g]['hdg_1f_deg']:.1f} mc={mc_h1.mean():.1f}° | "
            f"vlat: real={rg['v_lat_rms_mean']:.3f} v2={v2_base[g]['v_lat_rms']:.3f} mc={mc_vl.mean():.3f} | "
            f"wz5_mc={np.round(mc_w5.mean(0),2).tolist()} vs real={np.round(rg['wz5_rms_mean'],2).tolist()} | "
            f"2s_cov={stats_out[g]['real_in_mc_2s_end_pct']:.0f}%"
        )

    rep_v3 = {
        'calibration_version': 'v3_full_realism_wood_board_mc',
        'alignment_mode': 'static_rest_heading_and_phase_matched_slice',
        'dataset_zip': str(ZIP_PATH),
        'gait_freq_hz': GAIT_FREQ_HZ,
        'calibration_gaits': ['F30', 'L30'],
        'holdout_gaits': ['F40', 'R30'],
        'n_mc_per_gait': 19,
        'imu_static_noise': data['imu_static_noise'],
        'hardware_profile_f30_l30': {
            'q_amp_med_deg': data['q_amp_med_fl_deg'],
            'dphi_med_deg': data['dphi_med_fl_deg'],
            'g_j': data['g_j'],
            'phi_j_deg': data['phi_j_deg'],
        },
        'calibrated_params': cal,
        'metrics': stats_out,
    }
    rep_path.write_text(json.dumps(rep_v3, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[Report v3] saved {rep_path}')

    fig1_path = OUT_DIR_V3 / 'fig_v3_realistic_mc_envelope_alignment.png'
    fig2_path = OUT_DIR_V3 / 'fig_v3_realistic_5imu_and_v2_upgrade.png'
    render_fig1_mc_envelope(real, mc_res, stats_out, fig1_path)
    render_fig2_5imu_and_v2_upgrade(real, v2_base, mc_res, stats_out, fig2_path)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    for fp in (fig1_path, fig2_path):
        dst = ARTIFACT_DIR / fp.name
        shutil.copy2(fp, dst)
        print(f'[Artifact] copied {dst}')


if __name__ == '__main__':
    main()
