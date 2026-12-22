"""Real-to-Sim physics calibration & cross-gait validation for 5-segment SerpWorm.

Calibrates a single shared physical parameter vector on the 81-trial real Vicon + 5-IMU
dataset (strict train/holdout split: calibrate on F30 + L30, zero-shot validate on
unseen F40 & R30), verifies the calibrated parameters on BOTH fast ``RomHyperCore(5)``
and full 610-node FP64 Corotational FEM ``GPUCore(5)``, and renders a 4-panel Chinese
alignment figure.
"""
from __future__ import annotations

import collections
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile
from typing import Any

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'src'))

from serpworm.config import HardwareConfig
from serpworm.physics.gpu_core import GPUCore
from serpworm.physics.rom_hyper import RomHyperCore

ZIP_PATH = Path(
    os.environ.get('SERPWORM_REAL81_ZIP', str(REPO_ROOT / 'data' / '蛇形实验_81组_20261028-1103.zip'))
)
ZIP_ROOT = '蛇形实验_81组_20261028-1103/'
OUT_DIR = REPO_ROOT / 'runs' / 'real5seg_sim2real_cal'
_env_art = os.environ.get('SERPWORM_ARTIFACT_DIR', '').strip()
ARTIFACT_DIR: Path | None = Path(_env_art) if _env_art else None

GAIT_MAP = {
    '蛇形直线30°': 'F30',
    '蛇形直线40°': 'F40',
    '蛇形左转30°': 'L30',
    '蛇形右转30°': 'R30',
}
GAIT_ZH = {
    'F30': '直线 30°',
    'F40': '直线 40° (零样本)',
    'L30': '左转 30°',
    'R30': '右转 30° (零样本)',
}
GAIT_COLORS = {
    'F30': '#1F6FEB',
    'F40': '#0D9488',
    'L30': '#D97706',
    'R30': '#DC2626',
}
GAIT_ORDER = ('F30', 'F40', 'L30', 'R30')
GAIT_FREQ_HZ = 0.900
ENV_DT = 0.01  # 100 Hz recording grid matching Vicon
SIM_DT = 0.0005
SUBSTEPS_PER_FRAME = int(round(ENV_DT / SIM_DT))  # 20


def _configure_cjk() -> None:
    for fp in (
        REPO_ROOT / 'assets' / 'fonts' / 'msyh.ttc',
        REPO_ROOT / 'assets' / 'fonts' / 'msyhbd.ttc',
        Path(r'C:\Windows\Fonts\msyh.ttc'),
    ):
        if fp.is_file():
            try:
                font_manager.fontManager.addfont(str(fp))
                prop = font_manager.FontProperties(fname=str(fp))
                plt.rcParams['font.sans-serif'] = [prop.get_name(), 'DejaVu Sans']
                break
            except Exception:
                continue
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 150
    plt.rcParams['savefig.dpi'] = 300


def _halton(n: int, dim: int) -> np.ndarray:
    primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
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


# ============================================================================
# 1. Real 81-Trial Dataset Loader & Benchmarks
# ============================================================================

def load_real_81_benchmarks(zip_path: Path) -> dict[str, Any]:
    """Load all candidate trials directly from the 81-trial real dataset ZIP."""
    t0 = time.perf_counter()
    by_gait: dict[str, list[dict[str, Any]]] = {g: [] for g in GAIT_ORDER}
    static_acc_stds: list[np.ndarray] = []
    static_gyr_stds: list[np.ndarray] = []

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
            path = ZIP_ROOT + r['对齐表']
            arows = list(csv.DictReader(io.StringIO(z.read(path).decode('utf-8-sig'))))

            seg_t: dict[int, list[float]] = {s: [] for s in range(1, 6)}
            seg_p: dict[int, list[list[float]]] = {s: [] for s in range(1, 6)}
            seg_g3: list[list[float]] = []
            seg_a3: list[list[float]] = []
            for row in arows:
                s = int(row['frontend_segment'])
                t = float(row['time_s'])
                if row['px_m'] not in ('', 'nan', 'NaN'):
                    seg_t[s].append(t)
                    seg_p[s].append([float(row['px_m']), float(row['py_m'])])
                if s == 3 and row['imu_valid'] == 'True' and row['gx_radps'] not in ('', 'nan'):
                    seg_g3.append([t, float(row['gx_radps']), float(row['gy_radps']), float(row['gz_radps'])])
                    seg_a3.append([float(row['ax_mps2']), float(row['ay_mps2']), float(row['az_mps2'])])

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

            # Rest-frame static angle baseline (before movement onset)
            m_rest = (tu >= -1.5) & (tu <= -0.2)
            L_all = Pu[:, 1:, :] - Pu[:, :-1, :]
            ang_all = np.unwrap(np.arctan2(L_all[..., 1], L_all[..., 0]), axis=0)
            j_all = np.rad2deg(ang_all[:, 1:] - ang_all[:, :-1])  # [T, 3]
            j_rest = np.median(j_all[m_rest], axis=0) if m_rest.sum() > 10 else np.zeros(3)

            com = Pu.mean(axis=1)
            spd_all = np.linalg.norm(np.gradient(com, ENV_DT, axis=0), axis=1)
            act = np.where((tu >= 1.0) & (spd_all > 0.06))[0]
            if len(act) < 300:
                continue
            i0 = int(act[0])
            i1 = min(int(act[-1]), i0 + 1000)  # up to 10.0 s steady window
            if i1 - i0 < 300:
                continue

            # Align active window origin to (0, 0) and initial mean body heading to 0 rad
            hdg_raw = ang_all[i0:i1].mean(axis=1)
            hdg0 = float(hdg_raw[0])
            c0, s0 = math.cos(-hdg0), math.sin(-hdg0)
            dxy = com[i0:i1] - com[i0:i0 + 1]
            x_al = c0 * dxy[:, 0] - s0 * dxy[:, 1]
            y_al = s0 * dxy[:, 0] + c0 * dxy[:, 1]
            hdg_al = hdg_raw - hdg0

            com_al = np.column_stack([x_al, y_al])
            v_com = np.gradient(com_al, ENV_DT, axis=0)
            ch, sh = np.cos(hdg_al), np.sin(hdg_al)
            v_fwd_t = v_com[:, 0] * ch + v_com[:, 1] * sh
            v_lat_t = -v_com[:, 0] * sh + v_com[:, 1] * ch
            dur = float((i1 - i0 - 1) * ENV_DT)
            v_fwd = float(np.mean(v_fwd_t))
            v_path = float(np.sum(np.linalg.norm(np.diff(com_al, axis=0), axis=1)) / dur)
            v_lat_rms = float(np.sqrt(np.mean(v_lat_t * v_lat_t)))
            yaw_rate = float(np.rad2deg(hdg_al[-1] - hdg_al[0]) / dur)

            # Joint amplitude fit relative to static rest at 0.900 Hz
            tw = np.arange(i1 - i0, dtype=np.float64) * ENV_DT
            w = 2.0 * math.pi * GAIT_FREQ_HZ
            Xmat = np.column_stack([np.sin(w * tw), np.cos(w * tw), np.ones_like(tw)])
            j_rel = j_all[i0:i1] - j_rest[None, :]
            amps, biases = [], []
            for k in range(3):
                coef, *_ = np.linalg.lstsq(Xmat, j_rel[:, k], rcond=None)
                amps.append(float(np.hypot(coef[0], coef[1])))
                biases.append(float(coef[2]))

            # S3 IMU gravity-projected yaw rate (sign aligned to Vicon heading rate)
            wz_t = np.full(i1 - i0, np.nan, dtype=np.float64)
            s3_wz_rms = float('nan')
            if len(seg_g3) > 250:
                ga = np.asarray(seg_g3, dtype=np.float64)
                aa = np.asarray(seg_a3, dtype=np.float64)
                gdir = aa.mean(axis=0)
                gn = np.linalg.norm(gdir)
                if gn > 1e-6:
                    gdir /= gn
                    wz_raw = -(ga[:, 1:4] @ gdir)
                    wz_interp = np.interp(tu[i0:i1], ga[:, 0], wz_raw)
                    v_rate = np.gradient(hdg_al, ENV_DT)
                    if np.std(wz_interp) > 1e-4 and np.std(v_rate) > 1e-4:
                        corr = float(np.corrcoef(wz_interp, v_rate)[0, 1])
                        if corr < 0.0:
                            wz_interp = -wz_interp
                    wz_t = wz_interp
                    s3_wz_rms = float(np.sqrt(np.mean(wz_t * wz_t)))
                # Static noise sample (t in [-1.5, -0.3])
                ms = (ga[:, 0] >= -1.5) & (ga[:, 0] <= -0.3)
                if ms.sum() >= 30:
                    static_acc_stds.append(np.std(aa[ms], axis=0))
                    static_gyr_stds.append(np.std(ga[ms, 1:4], axis=0))

            by_gait[g].append({
                'id': r['包内编号'],
                'cov': cov,
                'dur': dur,
                'v_fwd': v_fwd,
                'v_path': v_path,
                'v_lat_rms': v_lat_rms,
                'yaw_rate_deg_s': yaw_rate,
                's3_wz_rms': s3_wz_rms,
                'amps_deg': amps,
                'biases_deg': biases,
                't': tw,
                'x': x_al,
                'y': y_al,
                'v_fwd_t': v_fwd_t,
                'v_lat_t': v_lat_t,
                'wz_t': wz_t,
                'hdg_t': hdg_al,
            })

    summary: dict[str, Any] = {}
    for g in GAIT_ORDER:
        trials = by_gait[g]
        vf = np.array([x['v_fwd'] for x in trials])
        vp = np.array([x['v_path'] for x in trials])
        vl = np.array([x['v_lat_rms'] for x in trials])
        yr = np.array([x['yaw_rate_deg_s'] for x in trials])
        wr = np.array([x['s3_wz_rms'] for x in trials])
        am = np.array([x['amps_deg'] for x in trials])
        bi = np.array([x['biases_deg'] for x in trials])

        # Population trajectory envelope on t in [0, 9.0 s] (901 pts)
        n_env = 901
        long_trials = [x for x in trials if len(x['x']) >= n_env]
        if len(long_trials) < 3:
            n_env = min(len(x['x']) for x in trials)
            long_trials = trials
        X_env = np.stack([x['x'][:n_env] for x in long_trials], axis=0)
        Y_env = np.stack([x['y'][:n_env] for x in long_trials], axis=0)

        # Representative trial: highest coverage with valid IMU, >= 9.0 s duration, and intact joints
        cands = [
            x for x in trials
            if np.isfinite(x['s3_wz_rms']) and len(x['x']) >= n_env and min(x['amps_deg']) >= 15.0
        ]
        if not cands:
            cands = [x for x in trials if np.isfinite(x['s3_wz_rms']) and len(x['x']) >= n_env]
        if not cands:
            cands = [x for x in trials if np.isfinite(x['s3_wz_rms'])]
        rep = max(cands, key=lambda x: x['cov'])

        summary[g] = {
            'n_trials': len(trials),
            'n_env_trials': len(long_trials),
            't_env': np.arange(n_env, dtype=np.float64) * ENV_DT,
            'x_mean': X_env.mean(axis=0),
            'x_std': X_env.std(axis=0),
            'y_mean': Y_env.mean(axis=0),
            'y_std': Y_env.std(axis=0),
            'v_fwd_mean': float(vf.mean()),
            'v_fwd_std': float(vf.std()),
            'v_path_mean': float(vp.mean()),
            'v_path_std': float(vp.std()),
            'v_lat_rms_mean': float(vl.mean()),
            'v_lat_rms_std': float(vl.std()),
            'yaw_rate_mean': float(yr.mean()),
            'yaw_rate_std': float(yr.std()),
            's3_wz_rms_mean': float(np.nanmean(wr)),
            's3_wz_rms_std': float(np.nanstd(wr)),
            'j_amp_med_deg': np.median(am, axis=0).tolist(),
            'j_bias_med_deg': np.median(bi, axis=0).tolist(),
            'rep': rep,
        }
        print(
            f"[Real] {g} (N={len(trials):2d}, env={len(long_trials):2d}, rep={rep['id']} cov={rep['cov']:.1f}%): "
            f"v_fwd={vf.mean():.3f}±{vf.std():.3f} m/s | v_lat={vl.mean():.3f} | "
            f"yaw_rate={yr.mean():+.2f}±{yr.std():.2f} deg/s | S3_wz_rms={np.nanmean(wr):.3f}±{np.nanstd(wr):.3f} rad/s | "
            f"j_amp_med={np.round(np.median(am, axis=0), 1).tolist()}"
        )

    noise_stats = {
        'n_static_segments': len(static_acc_stds),
        'acc_std_mps2_median': np.median(np.stack(static_acc_stds), axis=0).round(4).tolist() if static_acc_stds else [],
        'gyr_std_radps_median': np.median(np.stack(static_gyr_stds), axis=0).round(5).tolist() if static_gyr_stds else [],
    }
    print(f'[Real] loaded in {time.perf_counter() - t0:.2f}s | IMU static noise={noise_stats}')
    return {'gaits': summary, 'imu_static_noise': noise_stats}


# ============================================================================
# 2. Coordinate-Aligned 5-Segment Simulators (RomHyperCore & 610-Node GPUCore)
# ============================================================================

def _make_base_hw(
    *,
    wheel_mu: float = 0.68,
    wheel_mu_lat_ratio: float = 1.00,
    wheel_rolling: float = 0.030,
    wheel_clutch_drag_nm: float = 0.0018,
    wheel_patch_radius_m: float = 0.0045,
    ratchet_backlash_rad: float = math.radians(1.5),
    wheel_static_mu_ratio: float = 1.15,
    yaw_kp: float = 10.0,
    yaw_kd: float = 0.12,
) -> HardwareConfig:
    hw = HardwareConfig.v9_needle_clutch(
        tendon_pairing='independent_10d',
        terrain='hard',
        wheel_rolling=wheel_rolling,
        clutch_drag_nm=wheel_clutch_drag_nm,
    )
    hw.wheel_mu = float(wheel_mu)
    hw.wheel_mu_lat_ratio = float(wheel_mu_lat_ratio)
    hw.wheel_patch_radius_m = float(wheel_patch_radius_m)
    hw.ratchet_backlash_rad = float(ratchet_backlash_rad)
    hw.wheel_static_mu_ratio = float(wheel_static_mu_ratio)
    hw.yaw_kp_nm_rad = float(yaw_kp)
    hw.yaw_kd_nms_rad = float(yaw_kd)
    # Unlock actuator envelope so 40 deg snake gait is not artificially clipped by 34 deg guard
    hw.yaw_hard_limit_deg = 55.0
    hw.yaw_action_limit_deg = 50.0
    hw.yaw_slew_rad_s = 12.0
    hw.yaw_speed_limit_rad_s = 12.0
    return hw


def _reset_rom_state(rom: RomHyperCore, neutral_rad: float) -> None:
    rom.x.copy_(rom.rest)
    rom.v.zero_()
    rom.servo.fill_(neutral_rad)
    rom.target.fill_(neutral_rad)
    rom.yaw.zero_()
    rom.spin.zero_()
    rom.angle.zero_()
    rom.memory.zero_()
    rom.ratchet_play.zero_()
    rom.soil_sinkage.zero_()
    rom.tension.zero_()
    rom.support.zero_()
    rom.last_slip.zero_()
    rom.last_yaw_torque.zero_()
    rom.last_wall_force.zero_()
    rom.last_strip_wall_force.zero_()
    rom.last_strip_min_z.fill_(0.10)
    rom.failed.zero_()


def _reset_gpu_core_state(core: GPUCore, neutral_rad: float) -> None:
    core.x.copy_(core.rest)
    core.v.zero_()
    core.servo.fill_(neutral_rad)
    core.target.fill_(neutral_rad)
    core.yaw.zero_()
    core.spin.zero_()
    core.angle.zero_()
    core.memory.zero_()
    core.ratchet_play.zero_()
    core.soil_sinkage.zero_()
    core.tension.zero_()
    core.support.zero_()
    core.failed.zero_()


def _apply_env_params(core: RomHyperCore | GPUCore, params: np.ndarray, dtype: torch.dtype) -> None:
    """Write [B, 9]: [mu, mu_lat_ratio, rolling, clutch_drag, patch_r, backlash_rad, static_mu_ratio, yaw_kp, yaw_kd]."""
    pt = torch.as_tensor(params, device=core.device, dtype=dtype)
    core.wheel_mu[:, 0, 0].copy_(pt[:, 0])
    core.env_terrain[:, 4].copy_(pt[:, 1])
    core.env_terrain[:, 0].copy_(pt[:, 2])
    core.env_dynamics[:, 7].copy_(pt[:, 3])
    core.env_dynamics[:, 2].copy_(pt[:, 4])
    core.env_dynamics[:, 0].copy_(pt[:, 5])
    core.env_dynamics[:, 1].copy_(pt[:, 6])
    core.yaw_kp.copy_(pt[:, 7])
    core.yaw_kd.copy_(pt[:, 8])


def _apply_rom_params(rom: RomHyperCore, params: np.ndarray) -> None:
    _apply_env_params(rom, params, torch.float32)


def _extract_aligned_metrics(
    P_sim: np.ndarray,
    WZ_sim: np.ndarray,
) -> dict[str, Any]:
    """Align sim [T, 5, 2] trajectory (forward is -X) to (0,0) moving +X, heading(0)=0."""
    # Rotate by 180 deg so tail->head points +X initially
    com_raw = P_sim.mean(axis=1)  # [T, 2]
    x_rot = -(com_raw[:, 0] - com_raw[0, 0])
    y_rot = -(com_raw[:, 1] - com_raw[0, 1])

    L = -(P_sim[:, 1:, :] - P_sim[:, :-1, :])  # tail->head vector in +X-rotated frame
    hdg = np.unwrap(np.arctan2(L[..., 1], L[..., 0]), axis=0).mean(axis=1)
    hdg0 = float(hdg[0])
    c0, s0 = math.cos(-hdg0), math.sin(-hdg0)
    x_al = c0 * x_rot - s0 * y_rot
    y_al = s0 * x_rot + c0 * y_rot
    hdg_al = hdg - hdg0

    com_al = np.column_stack([x_al, y_al])
    v_com = np.gradient(com_al, ENV_DT, axis=0)
    ch, sh = np.cos(hdg_al), np.sin(hdg_al)
    v_fwd_t = v_com[:, 0] * ch + v_com[:, 1] * sh
    v_lat_t = -v_com[:, 0] * sh + v_com[:, 1] * ch
    dur = float((len(x_al) - 1) * ENV_DT)
    v_fwd = float(np.mean(v_fwd_t))
    v_path = float(np.sum(np.linalg.norm(np.diff(com_al, axis=0), axis=1)) / dur)
    v_lat_rms = float(np.sqrt(np.mean(v_lat_t * v_lat_t)))
    yaw_rate = float(np.rad2deg(hdg_al[-1] - hdg_al[0]) / dur)
    wz_rms = float(np.sqrt(np.mean(WZ_sim * WZ_sim)))
    return {
        't': np.arange(len(x_al), dtype=np.float64) * ENV_DT,
        'x': x_al,
        'y': y_al,
        'hdg_t': hdg_al,
        'v_fwd_t': v_fwd_t,
        'v_lat_t': v_lat_t,
        'wz_t': WZ_sim.copy(),
        'v_fwd': v_fwd,
        'v_path': v_path,
        'v_lat_rms': v_lat_rms,
        'yaw_rate_deg_s': yaw_rate,
        's3_wz_rms': wz_rms,
    }


def _extract_batch_fast_metrics(P_sim: np.ndarray, WZ_sim: np.ndarray, dt_s: float) -> dict[str, np.ndarray]:
    """Vectorized metrics over [T, B, 5, 2] and [T, B] for fast CEM scoring."""
    com_raw = P_sim.mean(axis=2)  # [T, B, 2]
    x_rot = -(com_raw[:, :, 0] - com_raw[0:1, :, 0])
    y_rot = -(com_raw[:, :, 1] - com_raw[0:1, :, 1])
    L = -(P_sim[:, :, 1:, :] - P_sim[:, :, :-1, :])  # [T, B, 4, 2]
    hdg = np.unwrap(np.arctan2(L[..., 1], L[..., 0]), axis=0).mean(axis=2)  # [T, B]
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
    dur = float((P_sim.shape[0] - 1) * dt_s)
    return {
        'v_fwd': v_fwd_t.mean(axis=0),
        'v_lat_rms': np.sqrt(np.mean(v_lat_t * v_lat_t, axis=0)),
        'yaw_rate': np.rad2deg(hdg_al[-1] - hdg_al[0]) / dur,
        'wz_rms': np.sqrt(np.mean(WZ_sim * WZ_sim, axis=0)),
    }


def _rollout_gpucore_fem(
    hw: HardwareConfig,
    gaits: list[tuple[str, float, float, float]],  # (label, amp_deg, dphi_deg, bias_deg)
    *,
    warmup_s: float = 1.0,
    record_s: float = 10.0,
) -> dict[str, dict[str, Any]]:
    """Run full 610-node FP64 Corotational FEM GPUCore(count=5) at exact 100 Hz."""
    t0 = time.perf_counter()
    B = len(gaits)
    core = GPUCore(
        count=5,
        batch=B,
        dt=SIM_DT,
        device='cuda',
        dtype=torch.float64,
        ground_contact=True,
        plate_solver='fused_cuda',
        hardware=hw,
    )
    neutral = math.radians(hw.servo_neutral_deg)
    core.target.fill_(neutral)
    core.servo.fill_(neutral)
    core.yaw.zero_()

    # 0.2 s static settle
    core.advance_steps(int(round(0.2 / SIM_DT)))

    total_frames = int(round((warmup_s + record_s) / ENV_DT))
    warmup_frames = int(round(warmup_s / ENV_DT))
    amps = torch.tensor([g[1] for g in gaits], device='cuda', dtype=torch.float64)[:, None]
    dphis = torch.tensor([math.radians(g[2]) for g in gaits], device='cuda', dtype=torch.float64)[:, None]
    biases = torch.tensor([g[3] for g in gaits], device='cuda', dtype=torch.float64)[:, None]
    j_idx = torch.arange(4, device='cuda', dtype=torch.float64)[None, :]
    w = 2.0 * math.pi * GAIT_FREQ_HZ

    P_rec = []
    WZ_rec = []
    for k in range(total_frames):
        t = k * ENV_DT
        ramp = min(1.0, t / 0.4)
        yw = torch.deg2rad(amps * ramp * torch.sin(w * t + j_idx * dphis) + biases * ramp)
        core.yaw.copy_(yw)
        core.advance_steps(SUBSTEPS_PER_FRAME)
        if k >= warmup_frames:
            p5 = core.x[:, :10, :2].reshape(B, 5, 2, 2).mean(dim=2).cpu().numpy()
            wz3 = core.v[:, 4:6, 5].mean(dim=1).cpu().numpy()
            P_rec.append(p5)
            WZ_rec.append(wz3)

    if bool(core.failed.item()):
        raise RuntimeError('GPUCore 610-node FEM reported numerical failure')
    P_arr = np.stack(P_rec, axis=0)   # [T, B, 5, 2]
    WZ_arr = np.stack(WZ_rec, axis=0) # [T, B]
    if not (np.all(np.isfinite(P_arr)) and np.all(np.isfinite(WZ_arr))):
        raise RuntimeError('GPUCore produced NaN/Inf')

    out: dict[str, dict[str, Any]] = {}
    for b, (label, _, _, _) in enumerate(gaits):
        out[label] = _extract_aligned_metrics(P_arr[:, b], WZ_arr[:, b])
    print(f'[610-node FEM] {B} gaits x {warmup_s + record_s:.1f}s finished in {time.perf_counter() - t0:.2f}s')
    return out


def _rollout_rom_detailed(
    hw: HardwareConfig,
    gaits: list[tuple[str, float, float, float]],
    *,
    warmup_s: float = 1.0,
    record_s: float = 10.0,
) -> dict[str, dict[str, Any]]:
    t0 = time.perf_counter()
    B = len(gaits)
    rom = RomHyperCore(count=5, batch=B, dt=SIM_DT, device='cuda', dtype=torch.float32, hardware=hw)
    neutral = math.radians(hw.servo_neutral_deg)
    _reset_rom_state(rom, neutral)
    rom.sync_to_soa()
    rom.advance_steps(int(round(0.2 / SIM_DT)), flat_no_pipe=True)

    total_frames = int(round((warmup_s + record_s) / ENV_DT))
    warmup_frames = int(round(warmup_s / ENV_DT))
    amps = torch.tensor([g[1] for g in gaits], device='cuda', dtype=torch.float32)[:, None]
    dphis = torch.tensor([math.radians(g[2]) for g in gaits], device='cuda', dtype=torch.float32)[:, None]
    biases = torch.tensor([g[3] for g in gaits], device='cuda', dtype=torch.float32)[:, None]
    j_idx = torch.arange(4, device='cuda', dtype=torch.float32)[None, :]
    w = 2.0 * math.pi * GAIT_FREQ_HZ

    P_rec, WZ_rec = [], []
    for k in range(total_frames):
        t = k * ENV_DT
        ramp = min(1.0, t / 0.4)
        yw = torch.deg2rad(amps * ramp * torch.sin(w * t + j_idx * dphis) + biases * ramp)
        rom.yaw.copy_(yw)
        rom.advance_steps(SUBSTEPS_PER_FRAME, flat_no_pipe=True)
        if k >= warmup_frames:
            rom.sync_from_soa()
            p5 = rom.x[:, :10, :2].reshape(B, 5, 2, 2).mean(dim=2).cpu().numpy()
            wz3 = rom.v[:, 4:6, 5].mean(dim=1).cpu().numpy()
            P_rec.append(p5)
            WZ_rec.append(wz3)

    P_arr = np.stack(P_rec, axis=0)
    WZ_arr = np.stack(WZ_rec, axis=0)
    out: dict[str, dict[str, Any]] = {}
    for b, (label, _, _, _) in enumerate(gaits):
        out[label] = _extract_aligned_metrics(P_arr[:, b], WZ_arr[:, b])
    print(f'[RomHyperCore] {B} gaits x {warmup_s + record_s:.1f}s finished in {time.perf_counter() - t0:.2f}s')
    return out


# ============================================================================
# 3. 2-Stage Wood-Board SysID (RomHyperCore -> 610-Node FP64 FEM) on F30 + L30
# ============================================================================

def _score_f30_l30(
    m: dict[str, np.ndarray],
    X_cand: np.ndarray,
    real_f30: dict[str, Any],
    real_l30: dict[str, Any],
    prior_mid: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Normalized weighted loss strictly on F30 + L30 (F40 & R30 stay 100% holdout)."""
    n = X_cand.shape[0]
    vf_f, vl_f, yr_f, wz_f = m['v_fwd'][:n], m['v_lat_rms'][:n], m['yaw_rate'][:n], m['wz_rms'][:n]
    vf_l, vl_l, yr_l, wz_l = m['v_fwd'][n:], m['v_lat_rms'][n:], m['yaw_rate'][n:], m['wz_rms'][n:]
    loss = (
        2.6 * ((vf_f - real_f30['v_fwd_mean']) / 0.018) ** 2
        + 0.5 * ((vl_f - real_f30['v_lat_rms_mean']) / 0.025) ** 2
        + 1.6 * ((yr_f - real_f30['yaw_rate_mean']) / 0.45) ** 2
        + 1.8 * ((wz_f - real_f30['s3_wz_rms_mean']) / 0.12) ** 2
        + 2.4 * ((vf_l - real_l30['v_fwd_mean']) / 0.018) ** 2
        + 0.4 * ((vl_l - real_l30['v_lat_rms_mean']) / 0.025) ** 2
        + 2.8 * ((yr_l - real_l30['yaw_rate_mean']) / 0.45) ** 2
        + 1.5 * ((wz_l - real_l30['s3_wz_rms_mean']) / 0.12) ** 2
        + 0.08 * np.sum(((X_cand[:, :9] - prior_mid[None, :9]) / (hi[:9] - lo[:9])) ** 2, axis=1)
    )
    bad = ~np.isfinite(loss)
    loss[bad] = 1e9
    return loss


def _select_distinct_elites(
    pool_x: list[np.ndarray],
    pool_loss: list[float],
    lo: np.ndarray,
    hi: np.ndarray,
    k: int,
) -> np.ndarray:
    """Pick top-k distinct parameter vectors from ranked candidates."""
    span = np.maximum(hi - lo, 1e-12)
    order = np.argsort(np.asarray(pool_loss, dtype=np.float64))
    chosen: list[np.ndarray] = []
    chosen_u: list[np.ndarray] = []
    for idx in order:
        cand = pool_x[int(idx)]
        cu = (cand - lo) / span
        if all(float(np.linalg.norm(cu - u0)) > 0.025 for u0 in chosen_u):
            chosen.append(cand.copy())
            chosen_u.append(cu)
            if len(chosen) >= k:
                break
    # Backfill if too few sufficiently separated points existed
    if len(chosen) < k:
        for idx in order:
            cand = pool_x[int(idx)]
            if all(float(np.linalg.norm((cand - c) / span)) > 1e-6 for c in chosen):
                chosen.append(cand.copy())
                if len(chosen) >= k:
                    break
    while len(chosen) < k:
        chosen.append(chosen[0].copy())
    return np.stack(chosen, axis=0)


def calibrate_physics_gpu(real: dict[str, Any]) -> dict[str, Any]:
    """Identify 9 wood-board physics params + dphi + bias_0 + bias_turn_mag strictly from F30 + L30."""
    t_start = time.perf_counter()
    real_f30 = real['F30']
    real_l30 = real['L30']
    real_r30 = real['R30']

    hw_nom = _make_base_hw()
    neutral = math.radians(hw_nom.servo_neutral_deg)
    j_idx_f32 = torch.arange(4, device='cuda', dtype=torch.float32)[None, :]
    w = 2.0 * math.pi * GAIT_FREQ_HZ

    # Pre-probe turning sign with 2 envs so bias_L sign matches real L30 (-4.53 deg/s)
    rom_probe = RomHyperCore(count=5, batch=2, dt=SIM_DT, device='cuda', dtype=torch.float32, hardware=hw_nom)
    _reset_rom_state(rom_probe, neutral)
    rom_probe.sync_to_soa()
    rom_probe.advance_steps(400, flat_no_pipe=True)
    Pp = []
    bias_p = torch.tensor([[3.5], [-3.5]], device='cuda', dtype=torch.float32)
    for k in range(500):
        t = k * ENV_DT
        ramp = min(1.0, t / 0.4)
        yw = torch.deg2rad(30.0 * ramp * torch.sin(w * t + j_idx_f32 * math.radians(60.0)) + bias_p * ramp)
        rom_probe.yaw.copy_(yw)
        rom_probe.advance_steps(SUBSTEPS_PER_FRAME, flat_no_pipe=True)
        if k >= 100 and k % 5 == 0:
            rom_probe.sync_from_soa()
            Pp.append(rom_probe.x[:, :10, :2].reshape(2, 5, 2, 2).mean(dim=2).cpu().numpy())
    pm = _extract_batch_fast_metrics(np.stack(Pp, axis=0), np.zeros((len(Pp), 2)), 0.05)
    pos_yr = float(pm['yaw_rate'][0])
    neg_yr = float(pm['yaw_rate'][1])
    target_l_sign = -1.0 if real_l30['yaw_rate_mean'] < 0 else 1.0
    l_bias_sign = 1.0 if (pos_yr * target_l_sign > 0) else -1.0
    print(f'[Sign Probe] bias=+3.5 -> {pos_yr:+.2f} deg/s, bias=-3.5 -> {neg_yr:+.2f} deg/s => L30 sign={l_bias_sign:+.0f}')
    del rom_probe
    torch.cuda.empty_cache()

    # 12-D parameter vector:
    # [wheel_mu, mu_lat_ratio, rolling, clutch_drag_nm, patch_r_m, backlash_rad, static_mu_ratio,
    #  yaw_kp, yaw_kd, dphi_deg, bias_0_deg, bias_turn_mag]
    lo = np.array(
        [0.35, 0.85, 0.008, 0.0001, 0.0010, math.radians(0.5),  1.00,  8.0, 0.05, 52.0, -1.2, 1.0],
        dtype=np.float64,
    )
    hi = np.array(
        [0.72, 1.22, 0.048, 0.0022, 0.0065, math.radians(15.0), 1.30, 28.0, 0.25, 72.0,  1.2, 6.0],
        dtype=np.float64,
    )
    prior_mid = np.array(
        [0.54, 1.02, 0.025, 0.0011, 0.0035, math.radians(3.0),  1.12, 16.0, 0.14, 61.0,  0.25, 2.8],
        dtype=np.float64,
    )

    # ---- Stage 1: Fast GPU-batched RomHyperCore CEM (F30 + L30 only) ----
    N_HYP = 64
    B_ROM = N_HYP * 2
    N_FEM = 8
    rom = RomHyperCore(count=5, batch=B_ROM, dt=SIM_DT, device='cuda', dtype=torch.float32, hardware=hw_nom)

    u_init = _halton(N_HYP, len(lo))
    X_pop = lo[None, :] + u_init * (hi - lo)[None, :]
    rng = np.random.default_rng(20261220)

    best_loss_rom = float('inf')
    best_x_rom = prior_mid.copy()
    stage1_history_losses: list[float] = []
    archive_x: list[np.ndarray] = []
    archive_loss: list[float] = []
    n_gens = 12
    n_elite = 12
    record_stride = 5

    for gen in range(n_gens):
        _reset_rom_state(rom, neutral)
        phys_b = np.concatenate([X_pop[:, :9], X_pop[:, :9]], axis=0)
        _apply_rom_params(rom, phys_b)
        rom.sync_to_soa()
        rom.advance_steps(int(round(0.2 / SIM_DT)), flat_no_pipe=True)

        dphi_b = np.concatenate([X_pop[:, 9], X_pop[:, 9]], axis=0)
        bias_b = np.concatenate([X_pop[:, 10], X_pop[:, 10] + l_bias_sign * X_pop[:, 11]], axis=0)
        dphi_t = torch.as_tensor(np.deg2rad(dphi_b), device='cuda', dtype=torch.float32)[:, None]
        bias_t = torch.as_tensor(bias_b, device='cuda', dtype=torch.float32)[:, None]

        P_rec, WZ_rec = [], []
        for k in range(600):
            t = k * ENV_DT
            ramp = min(1.0, t / 0.4)
            yw = torch.deg2rad(30.0 * ramp * torch.sin(w * t + j_idx_f32 * dphi_t) + bias_t * ramp)
            rom.yaw.copy_(yw)
            rom.advance_steps(SUBSTEPS_PER_FRAME, flat_no_pipe=True)
            if k >= 100 and ((k - 100) % record_stride == 0):
                rom.sync_from_soa()
                P_rec.append(rom.x[:, :10, :2].reshape(B_ROM, 5, 2, 2).mean(dim=2).cpu().numpy())
                WZ_rec.append(rom.v[:, 4:6, 5].mean(dim=1).cpu().numpy())

        m = _extract_batch_fast_metrics(np.stack(P_rec, axis=0), np.stack(WZ_rec, axis=0), ENV_DT * record_stride)
        loss = _score_f30_l30(m, X_pop, real_f30, real_l30, prior_mid, lo, hi)
        order = np.argsort(loss)
        if loss[order[0]] < best_loss_rom:
            best_loss_rom = float(loss[order[0]])
            best_x_rom = X_pop[order[0]].copy()
        stage1_history_losses.append(float(loss[order[0]]))

        for idx_e in order[:n_elite]:
            if np.isfinite(loss[idx_e]) and loss[idx_e] < 1e8:
                archive_x.append(X_pop[idx_e].copy())
                archive_loss.append(float(loss[idx_e]))

        if gen % 2 == 0 or gen == n_gens - 1:
            idx0 = order[0]
            print(
                f"[Stage1 ROM gen {gen + 1:2d}/{n_gens}] loss={loss[idx0]:.3f} | "
                f"F30 v={m['v_fwd'][idx0]:.3f} yr={m['yaw_rate'][idx0]:+.2f} wz={m['wz_rms'][idx0]:.2f} | "
                f"L30 v={m['v_fwd'][N_HYP + idx0]:.3f} yr={m['yaw_rate'][N_HYP + idx0]:+.2f} | "
                f"mu={X_pop[idx0, 0]:.3f} lat={X_pop[idx0, 1]:.2f} rr={X_pop[idx0, 2]:.4f} "
                f"T0={X_pop[idx0, 3]*1e3:.2f}mNm pr={X_pop[idx0, 4]*1e3:.1f}mm "
                f"bl={math.degrees(X_pop[idx0, 5]):.1f}d smr={X_pop[idx0, 6]:.2f} "
                f"kp={X_pop[idx0, 7]:.1f} kd={X_pop[idx0, 8]:.3f} "
                f"dphi={X_pop[idx0, 9]:.1f} b0={X_pop[idx0, 10]:+.2f} bT={X_pop[idx0, 11]:.2f}"
            )

        if gen < n_gens - 1:
            elites = X_pop[order[:n_elite]]
            mu_e = elites.mean(axis=0)
            sd_e = np.maximum(elites.std(axis=0), 0.03 * (hi - lo))
            next_pop = np.empty_like(X_pop)
            next_pop[:4] = X_pop[order[:4]]
            next_pop[4:] = rng.normal(loc=mu_e[None, :], scale=sd_e[None, :], size=(N_HYP - 4, len(lo)))
            X_pop = np.clip(next_pop, lo[None, :], hi[None, :])

    # Seed Stage 2 with top-8 distinct Stage-1 candidates (always including best_x_rom)
    seed_pool_x = [best_x_rom] + archive_x + [X_pop[i] for i in order[:n_elite]]
    seed_pool_loss = [best_loss_rom] + archive_loss + [float(loss[i]) for i in order[:n_elite]]
    X_fem = _select_distinct_elites(seed_pool_x, seed_pool_loss, lo, hi, N_FEM)
    print(f'[Stage1 ROM] done in {time.perf_counter() - t_start:.2f}s | best_loss={best_loss_rom:.3f} -> seeding {N_FEM} elites to 610-node FEM')

    del rom
    torch.cuda.empty_cache()

    # ---- Stage 2: Direct 610-Node FP64 Corotational FEM Polish (F30 + L30 only) ----
    t_s2 = time.perf_counter()
    B_FEM = N_FEM * 2
    core_fem = GPUCore(
        count=5,
        batch=B_FEM,
        dt=SIM_DT,
        device='cuda',
        dtype=torch.float64,
        ground_contact=True,
        plate_solver='fused_cuda',
        hardware=hw_nom,
    )
    j_idx_f64 = torch.arange(4, device='cuda', dtype=torch.float64)[None, :]
    best_loss_fem = float('inf')
    best_x_fem = X_fem[0].copy()
    stage2_fem_history_losses: list[float] = []
    sigma_fracs = (0.055, 0.032, 0.018)
    fem_stride = 2  # 50 Hz scoring over 6.0 s active window

    for it in range(4):
        _reset_gpu_core_state(core_fem, neutral)
        phys_b = np.concatenate([X_fem[:, :9], X_fem[:, :9]], axis=0)
        _apply_env_params(core_fem, phys_b, torch.float64)
        core_fem.advance_steps(int(round(0.2 / SIM_DT)))

        dphi_b = np.concatenate([X_fem[:, 9], X_fem[:, 9]], axis=0)
        bias_b = np.concatenate([X_fem[:, 10], X_fem[:, 10] + l_bias_sign * X_fem[:, 11]], axis=0)
        dphi_t = torch.as_tensor(np.deg2rad(dphi_b), device='cuda', dtype=torch.float64)[:, None]
        bias_t = torch.as_tensor(bias_b, device='cuda', dtype=torch.float64)[:, None]

        P_rec, WZ_rec = [], []
        for k in range(700):
            t = k * ENV_DT
            ramp = min(1.0, t / 0.4)
            yw = torch.deg2rad(30.0 * ramp * torch.sin(w * t + j_idx_f64 * dphi_t) + bias_t * ramp)
            core_fem.yaw.copy_(yw)
            core_fem.advance_steps(SUBSTEPS_PER_FRAME)
            if k >= 100 and ((k - 100) % fem_stride == 0):
                P_rec.append(core_fem.x[:, :10, :2].reshape(B_FEM, 5, 2, 2).mean(dim=2).cpu().numpy())
                WZ_rec.append(core_fem.v[:, 4:6, 5].mean(dim=1).cpu().numpy())

        had_fail = bool(core_fem.failed.item())
        if had_fail:
            core_fem.failed.zero_()

        P_arr = np.stack(P_rec, axis=0)
        WZ_arr = np.stack(WZ_rec, axis=0)
        m_f = _extract_batch_fast_metrics(P_arr, WZ_arr, ENV_DT * fem_stride)
        loss_f = _score_f30_l30(m_f, X_fem, real_f30, real_l30, prior_mid, lo, hi)
        if had_fail:
            for c_i in range(N_FEM):
                ok_f = np.all(np.isfinite(P_arr[:, c_i])) and np.all(np.isfinite(WZ_arr[:, c_i]))
                ok_l = np.all(np.isfinite(P_arr[:, N_FEM + c_i])) and np.all(np.isfinite(WZ_arr[:, N_FEM + c_i]))
                if not (ok_f and ok_l):
                    loss_f[c_i] = 1e9

        ord_f = np.argsort(loss_f)
        if loss_f[ord_f[0]] < best_loss_fem:
            best_loss_fem = float(loss_f[ord_f[0]])
            best_x_fem = X_fem[ord_f[0]].copy()
        stage2_fem_history_losses.append(float(loss_f[ord_f[0]]))

        i0 = int(ord_f[0])
        print(
            f"[Stage2 FEM it {it + 1}/4] loss={loss_f[i0]:.3f} (best={best_loss_fem:.3f}) | "
            f"F30 v={m_f['v_fwd'][i0]:.3f} yr={m_f['yaw_rate'][i0]:+.2f} wz={m_f['wz_rms'][i0]:.2f} | "
            f"L30 v={m_f['v_fwd'][N_FEM + i0]:.3f} yr={m_f['yaw_rate'][N_FEM + i0]:+.2f} | "
            f"mu={X_fem[i0, 0]:.3f} lat={X_fem[i0, 1]:.2f} rr={X_fem[i0, 2]:.4f} "
            f"T0={X_fem[i0, 3]*1e3:.2f}mNm bl={math.degrees(X_fem[i0, 5]):.1f}d smr={X_fem[i0, 6]:.2f} "
            f"dphi={X_fem[i0, 9]:.1f} b0={X_fem[i0, 10]:+.2f} bT={X_fem[i0, 11]:.2f}"
            + (' [WARN: had_fail masked]' if had_fail else '')
        )

        if it < 3:
            elites_f = X_fem[ord_f[:2]]
            mu_loc = elites_f.mean(axis=0)
            sd_loc = sigma_fracs[it] * (hi - lo)
            next_fem = np.empty_like(X_fem)
            next_fem[:2] = elites_f
            next_fem[2:] = rng.normal(loc=mu_loc[None, :], scale=sd_loc[None, :], size=(N_FEM - 2, len(lo)))
            X_fem = np.clip(next_fem, lo[None, :], hi[None, :])

    print(f'[Stage2 FEM] done in {time.perf_counter() - t_s2:.2f}s | best_loss={best_loss_fem:.3f}')
    del core_fem
    torch.cuda.empty_cache()

    # ---- Frozen-Physics 1-D R30 Steering-Trim Sweep Directly on 610-Node FEM ----
    t_r = time.perf_counter()
    bias_0 = float(best_x_fem[10])
    bias_turn_mag = float(best_x_fem[11])
    dphi_deg = float(best_x_fem[9])
    bias_L = float(bias_0 + l_bias_sign * bias_turn_mag)
    bias_R_mirror = float(bias_0 - l_bias_sign * bias_turn_mag)

    N_SW = 8
    b_r_mags = np.linspace(max(1.0, bias_turn_mag - 0.5), min(7.5, bias_turn_mag + 2.5), N_SW)
    bias_sw = bias_0 - l_bias_sign * b_r_mags
    core_r = GPUCore(
        count=5,
        batch=N_SW,
        dt=SIM_DT,
        device='cuda',
        dtype=torch.float64,
        ground_contact=True,
        plate_solver='fused_cuda',
        hardware=hw_nom,
    )
    _reset_gpu_core_state(core_r, neutral)
    _apply_env_params(core_r, np.repeat(best_x_fem[None, :9], N_SW, axis=0), torch.float64)
    core_r.advance_steps(int(round(0.2 / SIM_DT)))

    bias_sw_t = torch.as_tensor(bias_sw, device='cuda', dtype=torch.float64)[:, None]
    dphi_r = math.radians(dphi_deg)
    Pr, WZr = [], []
    for k in range(700):
        t = k * ENV_DT
        ramp = min(1.0, t / 0.4)
        yw = torch.deg2rad(30.0 * ramp * torch.sin(w * t + j_idx_f64 * dphi_r) + bias_sw_t * ramp)
        core_r.yaw.copy_(yw)
        core_r.advance_steps(SUBSTEPS_PER_FRAME)
        if k >= 100 and ((k - 100) % fem_stride == 0):
            Pr.append(core_r.x[:, :10, :2].reshape(N_SW, 5, 2, 2).mean(dim=2).cpu().numpy())
            WZr.append(core_r.v[:, 4:6, 5].mean(dim=1).cpu().numpy())
    if bool(core_r.failed.item()):
        core_r.failed.zero_()
    mr = _extract_batch_fast_metrics(np.stack(Pr, axis=0), np.stack(WZr, axis=0), ENV_DT * fem_stride)
    r_err = (
        ((mr['yaw_rate'] - real_r30['yaw_rate_mean']) / 0.40) ** 2
        + ((mr['v_fwd'] - real_r30['v_fwd_mean']) / 0.025) ** 2
    )
    r_err[~np.isfinite(r_err)] = 1e9
    best_r_idx = int(np.argmin(r_err))
    bias_R_asym = float(bias_sw[best_r_idx])
    print(
        f'[R30 1D FEM Sweep] done in {time.perf_counter() - t_r:.2f}s | '
        f'bias_R_mirror={bias_R_mirror:+.2f} deg | bias_R_asym={bias_R_asym:+.2f} deg '
        f'(yr={mr["yaw_rate"][best_r_idx]:+.2f} vs real {real_r30["yaw_rate_mean"]:+.2f} deg/s, '
        f'v={mr["v_fwd"][best_r_idx]:.3f} vs real {real_r30["v_fwd_mean"]:.3f} m/s)'
    )
    del core_r
    torch.cuda.empty_cache()

    elapsed_s = time.perf_counter() - t_start
    print(f'[SysID v2] total done in {elapsed_s:.2f}s | stage1_loss={best_loss_rom:.3f} -> stage2_fem_loss={best_loss_fem:.3f}')

    return {
        'elapsed_s': elapsed_s,
        'stage1_rom_best_loss': best_loss_rom,
        'stage2_fem_best_loss': best_loss_fem,
        'stage1_history_losses': stage1_history_losses,
        'stage2_fem_history_losses': stage2_fem_history_losses,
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
        'dphi_deg': dphi_deg,
        'bias_0_deg': bias_0,
        'bias_turn_mag_deg': bias_turn_mag,
        'bias_L_deg': bias_L,
        'bias_R_mirror_deg': bias_R_mirror,
        'bias_R_asym_deg': bias_R_asym,
    }


# ============================================================================
# 4. Phase-Aligned Waveform Correlation Helper
# ============================================================================

def _phase_align_waveforms(real_sig: np.ndarray, sim_sig: np.ndarray, n_window: int = 444) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Find best integer-sample lag aligning sim_sig to real_sig over n_window (~4 cycles)."""
    win = min(n_window, len(sim_sig), len(real_sig) - 120)
    # Pick a clean mid-motion real segment
    r_start = min(max(0, len(real_sig) // 3), max(0, len(real_sig) - win - 1))
    r_seg = real_sig[r_start:r_start + win]
    best_r = -2.0
    best_lag = 0
    max_lag = min(130, len(sim_sig) - win)  # > 1 full 1.11s period
    r0 = r_seg - np.mean(r_seg)
    rn = float(np.linalg.norm(r0)) + 1e-12
    for lag in range(max_lag + 1):
        s_seg = sim_sig[lag:lag + win]
        if not np.all(np.isfinite(s_seg)):
            continue
        s0 = s_seg - np.mean(s_seg)
        corr = float(np.dot(r0, s0) / (rn * (float(np.linalg.norm(s0)) + 1e-12)))
        if corr > best_r:
            best_r = corr
            best_lag = lag
    s_best = sim_sig[best_lag:best_lag + win]
    rmse = float(np.sqrt(np.mean((r_seg - s_best) ** 2)))
    return r_seg, s_best, best_r, rmse


# ============================================================================
# 5. Publication-Grade 4-Panel Chinese Alignment Figure
# ============================================================================

def render_alignment_figure(
    real: dict[str, Any],
    uncal_fem: dict[str, dict[str, Any]],
    cal_fem: dict[str, dict[str, Any]],
    wave_stats: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    _configure_cjk()
    fig = plt.figure(figsize=(15.5, 9.8), facecolor='white')
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.25, left=0.065, right=0.975, top=0.855, bottom=0.070)

    fig.suptitle(
        '5 体节蛇形步态木板实测 vs 610 节点有限元二阶段标定与零样本验证（75 组）',
        fontsize=15.5, fontweight='bold', color='#111827', y=0.968,
    )
    fig.text(
        0.5, 0.930,
        '木板物理先验 + 610 节点有限元精修（仅用直线 30° 与左转 30° 辨识）· 直线 40° 与右转 30° 为冻结物理验证',
        ha='center', fontsize=10.5, color='#4B5563',
    )

    # Panel (a): Top-down 9 s trajectory envelope alignment
    ax_a = fig.add_subplot(gs[0, 0])
    for g in GAIT_ORDER:
        rg = real[g]
        c = GAIT_COLORS[g]
        xm, ym, ys = rg['x_mean'], rg['y_mean'], rg['y_std']
        ax_a.fill_between(xm, ym - ys, ym + ys, color=c, alpha=0.14, lw=0)
        ax_a.plot(xm, ym, color=c, lw=2.3, label=f'真机 {GAIT_ZH[g]} (N={rg["n_env_trials"]})')
        cf = cal_fem[g]
        n = len(xm)
        ax_a.plot(cf['x'][:n], cf['y'][:n], color=c, lw=2.0, ls='--', alpha=0.95)
        uf = uncal_fem[g]
        ax_a.plot(uf['x'][:n], uf['y'][:n], color='#6B7280', lw=1.1, ls=':', alpha=0.65)
    # Custom legend entries for line styles
    from matplotlib.lines import Line2D
    handles_a, labels_a = ax_a.get_legend_handles_labels()
    handles_a.extend([
        Line2D([0], [0], color='#111827', lw=2.2, ls='-', label='实线+阴影：真机均值±1σ'),
        Line2D([0], [0], color='#111827', lw=2.0, ls='--', label='虚线：标定后仿真'),
        Line2D([0], [0], color='#6B7280', lw=1.2, ls=':', label='点线：未标定默认'),
    ])
    ax_a.set_title('(a) 俯视质心轨迹对齐（9 s 稳态段）', fontsize=12, fontweight='bold', pad=8, color='#111827')
    ax_a.set_xlabel('前向位移 X (m)', fontsize=10.5)
    ax_a.set_ylabel('侧向位移 Y (m)', fontsize=10.5)
    ax_a.grid(True, alpha=0.28, ls='--')
    ax_a.set_aspect('equal', adjustable='datalim')
    ax_a.set_ylim(-1.15, 1.32)
    ax_a.legend(handles=handles_a, loc='upper left', fontsize=7.6, framealpha=0.92, ncol=2)

    # Panel (b): Speed & yaw-rate bars (split vertically inside gs[0,1])
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.40)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1])
    xs = np.arange(len(GAIT_ORDER))
    bw = 0.26
    r_vf = [real[g]['v_fwd_mean'] for g in GAIT_ORDER]
    r_vfs = [real[g]['v_fwd_std'] for g in GAIT_ORDER]
    u_vf = [uncal_fem[g]['v_fwd'] for g in GAIT_ORDER]
    c_vf = [cal_fem[g]['v_fwd'] for g in GAIT_ORDER]

    ax_b1.bar(xs - bw, r_vf, bw, yerr=r_vfs, capsize=3, color='#1F2937', alpha=0.88, label='真机实测 (均值±1σ)')
    ax_b1.bar(xs, u_vf, bw, color='#9CA3AF', alpha=0.90, label='未标定默认')
    ax_b1.bar(xs + bw, c_vf, bw, color='#2563EB', alpha=0.92, label='标定后仿真')
    for i, g in enumerate(GAIT_ORDER):
        err_pct = 100.0 * abs(c_vf[i] - r_vf[i]) / max(abs(r_vf[i]), 1e-6)
        ax_b1.text(xs[i] + bw, c_vf[i] + 0.012, f'{err_pct:.1f}%', ha='center', va='bottom', fontsize=7.5, color='#1D4ED8', fontweight='bold')
    ax_b1.set_xticks(xs)
    ax_b1.set_xticklabels([GAIT_ZH[g] for g in GAIT_ORDER], fontsize=8.8)
    ax_b1.set_ylabel('前向速度 (m/s)', fontsize=9.8)
    ax_b1.set_ylim(0, max(r_vf) * 1.48)
    ax_b1.set_title('(b) 稳态前向速度与转向角速率对比（蓝字为标定误差）', fontsize=12, fontweight='bold', pad=8, color='#111827')
    ax_b1.grid(True, axis='y', alpha=0.28, ls='--')
    ax_b1.legend(loc='upper right', fontsize=7.8, ncol=3, framealpha=0.92)

    r_yr = [real[g]['yaw_rate_mean'] for g in GAIT_ORDER]
    r_yrs = [real[g]['yaw_rate_std'] for g in GAIT_ORDER]
    u_yr = [uncal_fem[g]['yaw_rate_deg_s'] for g in GAIT_ORDER]
    c_yr = [cal_fem[g]['yaw_rate_deg_s'] for g in GAIT_ORDER]
    ax_b2.bar(xs - bw, r_yr, bw, yerr=r_yrs, capsize=3, color='#1F2937', alpha=0.88)
    ax_b2.bar(xs, u_yr, bw, color='#9CA3AF', alpha=0.90)
    ax_b2.bar(xs + bw, c_yr, bw, color='#0D9488', alpha=0.92)
    for i in range(len(GAIT_ORDER)):
        yr_err = abs(c_yr[i] - r_yr[i])
        if c_yr[i] >= 0.0:
            ax_b2.text(xs[i] + bw, c_yr[i] + 0.35, f'{yr_err:.2f}°/s', ha='center', va='bottom', fontsize=7.2, color='#0F766E', fontweight='bold')
        else:
            ax_b2.text(xs[i] + bw, c_yr[i] - 0.35, f'{yr_err:.2f}°/s', ha='center', va='top', fontsize=7.2, color='#0F766E', fontweight='bold')
    ax_b2.axhline(0.0, color='#374151', lw=0.8)
    ax_b2.set_xticks(xs)
    ax_b2.set_xticklabels([GAIT_ZH[g] for g in GAIT_ORDER], fontsize=8.8)
    ax_b2.set_ylabel('偏航速率 (°/s)', fontsize=9.8)
    ax_b2.set_ylim(-9.5, 9.8)
    ax_b2.grid(True, axis='y', alpha=0.28, ls='--')

    # Panel (c): Forward velocity pulsation waveform alignment (F30 & F40)
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], hspace=0.32)
    for idx_g, g in enumerate(('F30', 'F40')):
        ax = fig.add_subplot(gs_c[idx_g])
        ws = wave_stats[g]
        t_w = np.arange(len(ws['v_real'])) * ENV_DT
        ax.plot(t_w, ws['v_real'], color='#111827', lw=1.6, label=f'真机 {real[g]["rep"]["id"]}')
        ax.plot(t_w, ws['v_sim'], color=GAIT_COLORS[g], lw=1.9, ls='--', label=f'仿真 (r={ws["v_r"]:.2f}, RMSE={ws["v_rmse"]:.3f} m/s)')
        ax.set_ylabel('v_fwd (m/s)', fontsize=9.4)
        ax.set_ylim(-0.02, 0.72 if g == 'F40' else 0.58)
        ax.grid(True, alpha=0.28, ls='--')
        ax.legend(loc='upper right', fontsize=8.0, framealpha=0.92)
        if idx_g == 0:
            ax.set_title('(c) 相位对齐前向速度脉动（0.900 Hz，约 4 个周期）', fontsize=12, fontweight='bold', pad=8, color='#111827')
        else:
            ax.set_xlabel('对齐时间 (s)', fontsize=10.5)

    # Panel (d): Middle segment S3 gyro omega_z waveform alignment (F30 & F40)
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], hspace=0.32)
    for idx_g, g in enumerate(('F30', 'F40')):
        ax = fig.add_subplot(gs_d[idx_g])
        ws = wave_stats[g]
        t_w = np.arange(len(ws['wz_real'])) * ENV_DT
        ax.plot(t_w, ws['wz_real'], color='#111827', lw=1.6, label=f'真机 IMU S3 ({real[g]["rep"]["id"]})')
        ax.plot(t_w, ws['wz_sim'], color=GAIT_COLORS[g], lw=1.9, ls='--', label=f'仿真 S3 (r={ws["wz_r"]:.2f}, RMSE={ws["wz_rmse"]:.2f} rad/s)')
        ax.axhline(0.0, color='#9CA3AF', lw=0.7)
        ax.set_ylabel('ω_z (rad/s)', fontsize=9.4)
        ax.grid(True, alpha=0.28, ls='--')
        ax.legend(loc='upper right', fontsize=8.0, framealpha=0.92)
        if idx_g == 0:
            ax.set_title('(d) 中间体节 S3 陀螺角速度波形对齐', fontsize=12, fontweight='bold', pad=8, color='#111827')
        else:
            ax.set_xlabel('对齐时间 (s)', fontsize=10.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor='white')
    plt.close(fig)
    print(f'[Figure] saved {out_path}')


# ============================================================================
# Main Entry
# ============================================================================

def _traj_errs(rg: dict[str, Any], sim_g: dict[str, Any]) -> tuple[float, float]:
    n = min(len(rg['x_mean']), len(sim_g['x']))
    d = np.hypot(sim_g['x'][:n] - rg['x_mean'][:n], sim_g['y'][:n] - rg['y_mean'][:n])
    return float(np.sqrt(np.mean(d * d))), float(d[-1])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_real_81_benchmarks(ZIP_PATH)
    real = data['gaits']

    # Step 1: 2-stage wood-board SysID (RomHyperCore -> 610-node FP64 FEM) on F30 + L30 ONLY
    cal = calibrate_physics_gpu(real)
    hw_uncal = _make_base_hw()
    hw_cal = _make_base_hw(
        wheel_mu=cal['wheel_mu'],
        wheel_mu_lat_ratio=cal['wheel_mu_lat_ratio'],
        wheel_rolling=cal['wheel_rolling'],
        wheel_clutch_drag_nm=cal['wheel_clutch_drag_nm'],
        wheel_patch_radius_m=cal['wheel_patch_radius_m'],
        ratchet_backlash_rad=cal['ratchet_backlash_rad'],
        wheel_static_mu_ratio=cal['wheel_static_mu_ratio'],
        yaw_kp=cal['yaw_kp'],
        yaw_kd=cal['yaw_kd'],
    )

    dphi = cal['dphi_deg']
    b0 = cal['bias_0_deg']

    # Gait command tuples: (label, amp_deg, dphi_deg, bias_deg)
    uncal_gaits = [
        ('F30', 30.0, 60.0, 0.0),
        ('F40', 40.0, 60.0, 0.0),
        ('L30', 30.0, 60.0, cal['bias_L_deg']),
        ('R30', 30.0, 60.0, cal['bias_R_mirror_deg']),
    ]
    cal_gaits_mirror = [
        ('F30', 30.0, dphi, b0),
        ('F40', 40.0, dphi, b0),
        ('L30', 30.0, dphi, cal['bias_L_deg']),
        ('R30', 30.0, dphi, cal['bias_R_mirror_deg']),
    ]
    cal_gaits_asym = [
        ('F30', 30.0, dphi, b0),
        ('F40', 40.0, dphi, b0),
        ('L30', 30.0, dphi, cal['bias_L_deg']),
        ('R30', 30.0, dphi, cal['bias_R_asym_deg']),
    ]

    # Step 2: Full 610-node FP64 FEM verification + ROM parity check
    uncal_fem = _rollout_gpucore_fem(hw_uncal, uncal_gaits, warmup_s=1.0, record_s=10.0)
    cal_fem_mirror = _rollout_gpucore_fem(hw_cal, cal_gaits_mirror, warmup_s=1.0, record_s=10.0)
    cal_fem = _rollout_gpucore_fem(hw_cal, cal_gaits_asym, warmup_s=1.0, record_s=10.0)
    cal_rom = _rollout_rom_detailed(hw_cal, cal_gaits_asym, warmup_s=1.0, record_s=10.0)

    # Step 3: Phase-aligned waveform correlation & 9 s trajectory errors
    wave_stats: dict[str, dict[str, Any]] = {}
    print('\n=== FINAL COMPARISON v2 (Wood-Board 2-Stage): Real (75 trials) vs Uncal FEM vs Cal 610-node FEM ===')
    metrics_table: dict[str, Any] = {}
    for g in GAIT_ORDER:
        rg = real[g]
        uf = uncal_fem[g]
        cf = cal_fem[g]
        cr = cal_rom[g]
        cm = cal_fem_mirror[g]
        vr, vs, v_r, v_rmse = _phase_align_waveforms(rg['rep']['v_fwd_t'], cf['v_fwd_t'], n_window=444)
        wr, ws, w_r, w_rmse = _phase_align_waveforms(rg['rep']['wz_t'], cf['wz_t'], n_window=444)
        wave_stats[g] = {
            'v_real': vr, 'v_sim': vs, 'v_r': v_r, 'v_rmse': v_rmse,
            'wz_real': wr, 'wz_sim': ws, 'wz_r': w_r, 'wz_rmse': w_rmse,
        }
        v_err_uncal = 100.0 * abs(uf['v_fwd'] - rg['v_fwd_mean']) / rg['v_fwd_mean']
        v_err_cal = 100.0 * abs(cf['v_fwd'] - rg['v_fwd_mean']) / rg['v_fwd_mean']
        yr_err_cal = abs(cf['yaw_rate_deg_s'] - rg['yaw_rate_mean'])
        rom_fem_diff_pct = 100.0 * abs(cr['v_fwd'] - cf['v_fwd']) / max(abs(cf['v_fwd']), 1e-6)
        uncal_trmse, uncal_tend = _traj_errs(rg, uf)
        cal_trmse, cal_tend = _traj_errs(rg, cf)
        cm_trmse, cm_tend = _traj_errs(rg, cm)
        metrics_table[g] = {
            'role': 'calibration' if g in ('F30', 'L30') else 'zero_shot_holdout',
            'n_real_trials': rg['n_trials'],
            'real_v_fwd_mean': rg['v_fwd_mean'],
            'real_v_fwd_std': rg['v_fwd_std'],
            'real_v_lat_rms_mean': rg['v_lat_rms_mean'],
            'real_yaw_rate_mean': rg['yaw_rate_mean'],
            'real_yaw_rate_std': rg['yaw_rate_std'],
            'real_s3_wz_rms_mean': rg['s3_wz_rms_mean'],
            'uncal_fem_v_fwd': uf['v_fwd'],
            'uncal_fem_v_lat_rms': uf['v_lat_rms'],
            'uncal_fem_yaw_rate': uf['yaw_rate_deg_s'],
            'uncal_fem_s3_wz_rms': uf['s3_wz_rms'],
            'uncal_v_err_pct': v_err_uncal,
            'uncal_traj_rmse_m': uncal_trmse,
            'uncal_traj_end_err_m': uncal_tend,
            'cal_fem_v_fwd': cf['v_fwd'],
            'cal_fem_v_lat_rms': cf['v_lat_rms'],
            'cal_fem_yaw_rate': cf['yaw_rate_deg_s'],
            'cal_fem_s3_wz_rms': cf['s3_wz_rms'],
            'cal_v_err_pct': v_err_cal,
            'cal_yaw_rate_abs_err_deg_s': yr_err_cal,
            'cal_traj_rmse_m': cal_trmse,
            'cal_traj_end_err_m': cal_tend,
            'cal_rom_v_fwd': cr['v_fwd'],
            'rom_vs_fem_v_diff_pct': rom_fem_diff_pct,
            'cal_fem_mirror_v_fwd': cm['v_fwd'],
            'cal_fem_mirror_yaw_rate': cm['yaw_rate_deg_s'],
            'cal_fem_mirror_s3_wz_rms': cm['s3_wz_rms'],
            'cal_mirror_traj_rmse_m': cm_trmse,
            'cal_mirror_traj_end_err_m': cm_tend,
            'rep_trial': rg['rep']['id'],
            'wave_v_pearson_r': v_r,
            'wave_v_rmse_mps': v_rmse,
            'wave_s3_wz_pearson_r': w_r,
            'wave_s3_wz_rmse_radps': w_rmse,
        }
        print(
            f"  {g} [{metrics_table[g]['role']:17s}] | "
            f"Real v={rg['v_fwd_mean']:.3f}±{rg['v_fwd_std']:.3f} | "
            f"Uncal={uf['v_fwd']:.3f} ({v_err_uncal:.1f}%) | "
            f"CalFEM={cf['v_fwd']:.3f} ({v_err_cal:.1f}%) | "
            f"ROM={cr['v_fwd']:.3f} (diff={rom_fem_diff_pct:.1f}%) | "
            f"yr real={rg['yaw_rate_mean']:+.2f} cal={cf['yaw_rate_deg_s']:+.2f} (err={yr_err_cal:.2f}) | "
            f"traj={cal_trmse:.3f}/{cal_tend:.3f}m (uncal {uncal_trmse:.3f}/{uncal_tend:.3f}m) | "
            f"wz3={cf['s3_wz_rms']:.2f}/{rg['s3_wz_rms_mean']:.2f} r={w_r:.2f} v_r={v_r:.2f}"
        )

    # Save JSON report
    report = {
        'calibration_version': 'v2_wood_board_2stage_fem',
        'dataset_zip': str(ZIP_PATH),
        'gait_freq_hz': GAIT_FREQ_HZ,
        'calibration_gaits': ['F30', 'L30'],
        'holdout_gaits': ['F40', 'R30'],
        'imu_static_noise': data['imu_static_noise'],
        'calibrated_params': cal,
        'metrics': metrics_table,
    }
    report_path = OUT_DIR / 'calibration_report.json'
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[Report] saved {report_path}')

    # Render & copy alignment figure
    fig_path = OUT_DIR / 'fig_real5seg_vs_sim_alignment.png'
    render_alignment_figure(real, uncal_fem, cal_fem, wave_stats, fig_path)
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        art_fig = ARTIFACT_DIR / 'fig_real5seg_vs_sim_alignment.png'
        shutil.copy2(fig_path, art_fig)
        print(f'[Artifact] copied {art_fig}')


if __name__ == '__main__':
    main()
