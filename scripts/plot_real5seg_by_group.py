"""Per-group & per-trial alignment plots across all 75 real 5-segment wood-board trials.

Uses the frozen v2 wood-board 610-node FEM calibrated parameters from
``runs/real5seg_sim2real_cal/calibration_report.json`` (no re-optimization) to:
  1. Export ``per_trial_alignment_75.csv`` and ``per_trial_alignment_75_summary.json``.
  2. Render ``fig_real5seg_group_trajectories_and_heading.png`` (2x4 grouped X-Y & heading).
  3. Render ``fig_real5seg_all75_per_trial_metrics.png`` (3x4 all-75 per-trial metrics).
"""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
import shutil
import sys
import zipfile
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'src'))
if str(REPO_ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'scripts'))

from calibrate_real5seg_sim2real import (
    ARTIFACT_DIR,
    ENV_DT,
    GAIT_COLORS,
    GAIT_MAP,
    GAIT_ORDER,
    GAIT_ZH,
    OUT_DIR,
    ZIP_PATH,
    ZIP_ROOT,
    _configure_cjk,
    _make_base_hw,
    _phase_align_waveforms,
    _rollout_gpucore_fem,
)

SHORT_GROUP_ZH = {
    'F30': '直线 30°',
    'F40': '直线 40°（零样本）',
    'L30': '左转 30°',
    'R30': '右转 30°（零样本）',
}


def load_all_75_trials(zip_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load all 75 individual candidate trials matching calibrate_real5seg_sim2real.py."""
    by_gait: dict[str, list[dict[str, Any]]] = {g: [] for g in GAIT_ORDER}
    with zipfile.ZipFile(zip_path, 'r') as z:
        rows = list(csv.DictReader(io.StringIO(z.read(ZIP_ROOT + '试次索引.csv').decode('utf-8-sig'))))
        for r in rows:
            if r['对齐筛选'] != '候选' or not r['对齐表']:
                continue
            g = GAIT_MAP.get(r['步态'])
            if g is None:
                continue
            arows = list(csv.DictReader(io.StringIO(z.read(ZIP_ROOT + r['对齐表']).decode('utf-8-sig'))))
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

            L_all = Pu[:, 1:, :] - Pu[:, :-1, :]
            ang_all = np.unwrap(np.arctan2(L_all[..., 1], L_all[..., 0]), axis=0)
            com = Pu.mean(axis=1)
            spd_all = np.linalg.norm(np.gradient(com, ENV_DT, axis=0), axis=1)
            act = np.where((tu >= 1.0) & (spd_all > 0.06))[0]
            if len(act) < 300:
                continue
            i0 = int(act[0])
            i1 = min(int(act[-1]), i0 + 1000)
            if i1 - i0 < 300:
                continue

            hdg_raw = ang_all[i0:i1].mean(axis=1)
            hdg0 = float(hdg_raw[0])
            c0, s0 = math.cos(-hdg0), math.sin(-hdg0)
            dxy = com[i0:i1] - com[i0:i0 + 1]
            x_al = c0 * dxy[:, 0] - s0 * dxy[:, 1]
            y_al = s0 * dxy[:, 0] + c0 * dxy[:, 1]
            hdg_al = hdg_raw - hdg0
            hdg_deg = np.rad2deg(hdg_al)

            com_al = np.column_stack([x_al, y_al])
            v_com = np.gradient(com_al, ENV_DT, axis=0)
            v_fwd_t = v_com[:, 0] * np.cos(hdg_al) + v_com[:, 1] * np.sin(hdg_al)
            dur = float((i1 - i0 - 1) * ENV_DT)

            wz_t = np.full(i1 - i0, np.nan, dtype=np.float64)
            if len(seg_g3) > 250:
                ga = np.asarray(seg_g3, dtype=np.float64)
                aa = np.asarray(seg_a3, dtype=np.float64)
                gdir = aa.mean(axis=0)
                gn = np.linalg.norm(gdir)
                if gn > 1e-6:
                    gdir /= gn
                    wzi = np.interp(tu[i0:i1], ga[:, 0], -(ga[:, 1:4] @ gdir))
                    v_rate = np.gradient(hdg_al, ENV_DT)
                    if np.std(wzi) > 1e-4 and np.std(v_rate) > 1e-4 and np.corrcoef(wzi, v_rate)[0, 1] < 0.0:
                        wzi = -wzi
                    wz_t = wzi

            tid = r['包内编号']
            short_num = tid.split('-')[-1] if '-' in tid else tid
            idx_9s = min(900, len(hdg_deg) - 1)
            by_gait[g].append({
                'id': tid,
                'short_num': short_num,
                't': np.arange(len(x_al), dtype=np.float64) * ENV_DT,
                'x': x_al,
                'y': y_al,
                'hdg_deg': hdg_deg,
                'v_fwd_t': v_fwd_t,
                'wz_t': wz_t,
                'v_fwd': float(np.mean(v_fwd_t)),
                'yaw_rate': float(np.rad2deg(hdg_al[-1] - hdg_al[0]) / dur),
                'hdg_end_9s_deg': float(hdg_deg[idx_9s]),
            })

    for g in GAIT_ORDER:
        by_gait[g].sort(key=lambda item: item['id'])
    return by_gait


def compute_metrics_and_save(
    by_gait: dict[str, list[dict[str, Any]]],
    sim: dict[str, dict[str, Any]],
    csv_path: Path,
    json_path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    records_by_gait: dict[str, list[dict[str, Any]]] = {g: [] for g in GAIT_ORDER}
    all_rows: list[dict[str, Any]] = []

    for g in GAIT_ORDER:
        sg = sim[g]
        sim_hdg_deg = np.rad2deg(sg['hdg_t'])
        role = 'calibration' if g in ('F30', 'L30') else 'zero_shot_holdout'
        for tr in by_gait[g]:
            n_end = min(900, len(tr['x']) - 1, len(sg['x']) - 1)
            n_len = n_end + 1
            v_err_pct = 100.0 * abs(sg['v_fwd'] - tr['v_fwd']) / max(abs(tr['v_fwd']), 1e-6)
            yr_err = float(sg['yaw_rate_deg_s'] - tr['yaw_rate'])
            hdg_sim_9s = float(sim_hdg_deg[n_end])
            hdg_real_9s = float(tr['hdg_deg'][n_end])
            hdg_err_9s = hdg_sim_9s - hdg_real_9s
            traj_rmse = float(np.sqrt(np.mean((sg['x'][:n_len] - tr['x'][:n_len]) ** 2 + (sg['y'][:n_len] - tr['y'][:n_len]) ** 2)))
            _, _, v_r, _ = _phase_align_waveforms(tr['v_fwd_t'], sg['v_fwd_t'], n_window=444)
            wz_r = float('nan')
            if np.all(np.isfinite(tr['wz_t'])):
                _, _, wz_r, _ = _phase_align_waveforms(tr['wz_t'], sg['wz_t'], n_window=444)

            rec = {
                'trial_id': tr['id'],
                'short_num': tr['short_num'],
                'gait': g,
                'role': role,
                'v_real_mps': tr['v_fwd'],
                'v_sim_mps': float(sg['v_fwd']),
                'v_err_pct': float(v_err_pct),
                'yaw_rate_real_deg_s': tr['yaw_rate'],
                'yaw_rate_sim_deg_s': float(sg['yaw_rate_deg_s']),
                'yaw_rate_err_deg_s': float(yr_err),
                'hdg_9s_real_deg': hdg_real_9s,
                'hdg_9s_sim_deg': hdg_sim_9s,
                'hdg_9s_err_deg': float(hdg_err_9s),
                'traj_9s_rmse_m': traj_rmse,
                'v_wave_r': float(v_r),
                's3_wz_wave_r': float(wz_r),
            }
            records_by_gait[g].append(rec)
            all_rows.append(rec)

    csv_cols = [
        'trial_id', 'gait', 'role',
        'v_real_mps', 'v_sim_mps', 'v_err_pct',
        'yaw_rate_real_deg_s', 'yaw_rate_sim_deg_s', 'yaw_rate_err_deg_s',
        'hdg_9s_real_deg', 'hdg_9s_sim_deg', 'hdg_9s_err_deg',
        'traj_9s_rmse_m', 'v_wave_r', 's3_wz_wave_r',
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols)
        writer.writeheader()
        for row in all_rows:
            out_r = {}
            for k in csv_cols:
                val = row[k]
                if isinstance(val, float):
                    out_r[k] = '' if not np.isfinite(val) else f'{val:.6f}'
                else:
                    out_r[k] = val
            writer.writerow(out_r)

    summary_gaits: dict[str, Any] = {}
    for g in GAIT_ORDER:
        recs = records_by_gait[g]
        v_err = np.array([r['v_err_pct'] for r in recs])
        yr_real = np.array([r['yaw_rate_real_deg_s'] for r in recs])
        yr_abs = np.abs(np.array([r['yaw_rate_err_deg_s'] for r in recs]))
        hdg_real = np.array([r['hdg_9s_real_deg'] for r in recs])
        hdg_sim = float(np.rad2deg(sim[g]['hdg_t'][900]))
        hdg_abs = np.abs(np.array([r['hdg_9s_err_deg'] for r in recs]))
        trmse = np.array([r['traj_9s_rmse_m'] for r in recs])
        vrs = np.array([r['v_wave_r'] for r in recs])
        wzrs = np.array([r['s3_wz_wave_r'] for r in recs if np.isfinite(r['s3_wz_wave_r'])])
        if g == 'L30':
            sign_ok = int(np.sum(yr_real < 0.0))
        elif g == 'R30':
            sign_ok = int(np.sum(yr_real > 0.0))
        else:
            sign_ok = int(np.sum(np.abs(yr_real) <= 3.0))

        summary_gaits[g] = {
            'n_trials': len(recs),
            'n_valid_s3_imu': int(len(wzrs)),
            'direction_sign_ok_count': sign_ok,
            'hdg_9s_real_mean_deg': float(hdg_real.mean()),
            'hdg_9s_real_std_deg': float(hdg_real.std()),
            'hdg_9s_sim_deg': hdg_sim,
            'hdg_9s_abs_err_med_deg': float(np.median(hdg_abs)),
            'hdg_9s_err_le_10deg': int(np.sum(hdg_abs <= 10.0)),
            'hdg_9s_err_le_15deg': int(np.sum(hdg_abs <= 15.0)),
            'yaw_rate_real_mean_deg_s': float(yr_real.mean()),
            'yaw_rate_real_std_deg_s': float(yr_real.std()),
            'yaw_rate_sim_deg_s': float(sim[g]['yaw_rate_deg_s']),
            'yaw_rate_abs_err_med_deg_s': float(np.median(yr_abs)),
            'yaw_rate_err_le_1p0': int(np.sum(yr_abs <= 1.0)),
            'yaw_rate_err_le_1p5': int(np.sum(yr_abs <= 1.5)),
            'v_err_med_pct': float(np.median(v_err)),
            'v_err_le_10pct': int(np.sum(v_err <= 10.0)),
            'traj_9s_rmse_med_m': float(np.median(trmse)),
            'v_wave_r_med': float(np.median(vrs)),
            'v_wave_r_ge_0p70': int(np.sum(vrs >= 0.70)),
            's3_wz_wave_r_med': float(np.median(wzrs)),
            's3_wz_wave_r_min': float(np.min(wzrs)),
            's3_wz_wave_r_ge_0p85': int(np.sum(wzrs >= 0.85)),
        }

    all_yr_abs = np.abs(np.array([r['yaw_rate_err_deg_s'] for r in all_rows]))
    all_hdg_abs = np.abs(np.array([r['hdg_9s_err_deg'] for r in all_rows]))
    all_v_err = np.array([r['v_err_pct'] for r in all_rows])
    all_wzr = np.array([r['s3_wz_wave_r'] for r in all_rows if np.isfinite(r['s3_wz_wave_r'])])

    summary = {
        'total_trials': len(all_rows),
        'total_valid_s3_imu': int(len(all_wzr)),
        'overall_yaw_rate_err_le_1p0': int(np.sum(all_yr_abs <= 1.0)),
        'overall_yaw_rate_err_le_1p5': int(np.sum(all_yr_abs <= 1.5)),
        'overall_hdg_9s_err_le_10deg': int(np.sum(all_hdg_abs <= 10.0)),
        'overall_hdg_9s_err_le_15deg': int(np.sum(all_hdg_abs <= 15.0)),
        'overall_v_err_le_10pct': int(np.sum(all_v_err <= 10.0)),
        'overall_s3_wz_r_ge_0p85': int(np.sum(all_wzr >= 0.85)),
        'r30_mirror_yaw_rate_deg_s': float(sim['R30_mirror']['yaw_rate_deg_s']),
        'r30_mirror_hdg_9s_deg': float(np.rad2deg(sim['R30_mirror']['hdg_t'][900])),
        'by_gait': summary_gaits,
    }
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    return records_by_gait, summary


def render_figure1_group_trajectories_and_heading(
    by_gait: dict[str, list[dict[str, Any]]],
    sim: dict[str, dict[str, Any]],
    summary: dict[str, Any],
    out_path: Path,
) -> None:
    _configure_cjk()
    fig = plt.figure(figsize=(18.2, 8.8), facecolor='white')
    gs = gridspec.GridSpec(
        2, 4, figure=fig,
        hspace=0.34, wspace=0.22,
        left=0.050, right=0.985, top=0.805, bottom=0.085,
    )

    fig.suptitle(
        '5 体节木板实验按步态分组对齐：全部 75 组单次轨迹与航向方向验证',
        fontsize=16.5, fontweight='bold', color='#111827', y=0.955,
    )
    fig.text(
        0.5, 0.908,
        '浅色细线为全部单次实测试次 · 深色实线为实测均值 · 彩色虚线为统一木板参数仿真（直线 40° 与右转 30° 为零样本验证）',
        ha='center', fontsize=10.8, color='#4B5563',
    )

    legend_handles = [
        Line2D([0], [0], color='#6B7280', lw=1.2, alpha=0.55, label='全部单次实测试次'),
        Line2D([0], [0], color='#111827', lw=2.3, label='实测均值（带方向箭头）'),
        Line2D([0], [0], color='#1F6FEB', lw=2.4, ls='--', label='统一木板参数仿真（带方向箭头）'),
        Line2D([0], [0], color='#991B1B', lw=1.8, ls=':', label='右转纯镜像参考'),
    ]
    fig.legend(
        handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, 0.875),
        ncol=4, fontsize=9.8, frameon=True, facecolor='#F9FAFB', edgecolor='#E5E7EB',
    )

    for col, g in enumerate(GAIT_ORDER):
        c = GAIT_COLORS[g]
        trials = by_gait[g]
        sg = sim[g]
        st = summary['by_gait'][g]

        n_env = 901
        long_tr = [tr for tr in trials if len(tr['x']) >= n_env]
        if len(long_tr) < 3:
            n_env = min(len(tr['x']) for tr in trials)
            long_tr = trials
        t_env = np.arange(n_env, dtype=np.float64) * ENV_DT
        X_mat = np.stack([tr['x'][:n_env] for tr in long_tr], axis=0)
        Y_mat = np.stack([tr['y'][:n_env] for tr in long_tr], axis=0)
        H_mat = np.stack([tr['hdg_deg'][:n_env] for tr in long_tr], axis=0)
        xm, ym, hm = X_mat.mean(axis=0), Y_mat.mean(axis=0), H_mat.mean(axis=0)
        sim_x, sim_y = sg['x'][:n_env], sg['y'][:n_env]
        sim_h = np.rad2deg(sg['hdg_t'][:n_env])

        # Row 1: Top-down 9 s COM trajectory with direction arrows
        ax_xy = fig.add_subplot(gs[0, col])
        all_xs, all_ys = [sim_x], [sim_y]
        for tr in trials:
            nt = min(n_env, len(tr['x']))
            ax_xy.plot(tr['x'][:nt], tr['y'][:nt], color=c, alpha=0.25, lw=1.0, zorder=1)
            all_xs.append(tr['x'][:nt])
            all_ys.append(tr['y'][:nt])
        ax_xy.plot(xm, ym, color='#111827', lw=2.3, zorder=3)
        ax_xy.plot(sim_x, sim_y, color=c, lw=2.5, ls='--', zorder=4)
        ax_xy.scatter([0.0], [0.0], color='#111827', s=28, zorder=5)

        arrow_len = 0.28
        hr = math.radians(float(hm[-1]))
        hs = math.radians(float(sim_h[-1]))
        r_tip = (float(xm[-1]) + arrow_len * math.cos(hr), float(ym[-1]) + arrow_len * math.sin(hr))
        s_tip = (float(sim_x[-1]) + arrow_len * math.cos(hs), float(sim_y[-1]) + arrow_len * math.sin(hs))
        ax_xy.annotate(
            '', xy=r_tip, xytext=(float(xm[-1]), float(ym[-1])),
            arrowprops=dict(arrowstyle='-|>,head_width=0.28,head_length=0.45', color='#111827', lw=2.0),
            zorder=6,
        )
        ax_xy.annotate(
            '', xy=s_tip, xytext=(float(sim_x[-1]), float(sim_y[-1])),
            arrowprops=dict(arrowstyle='-|>,head_width=0.28,head_length=0.45', color=c, lw=2.0),
            zorder=6,
        )

        x_cat = np.concatenate(all_xs + [np.array([r_tip[0], s_tip[0]])])
        y_cat = np.concatenate(all_ys + [np.array([r_tip[1], s_tip[1]])])
        x_pad = max(0.18, 0.08 * (x_cat.max() - x_cat.min()))
        y_pad = max(0.22, 0.14 * (y_cat.max() - y_cat.min()))
        ax_xy.set_xlim(x_cat.min() - x_pad * 0.5, x_cat.max() + x_pad)
        ax_xy.set_ylim(y_cat.min() - y_pad, y_cat.max() + y_pad)
        ax_xy.set_aspect('equal', adjustable='datalim')
        ax_xy.set_title(f'{SHORT_GROUP_ZH[g]}（{st["n_trials"]} 组）', fontsize=12.0, fontweight='bold', color='#111827', pad=8)
        ax_xy.set_xlabel('前向位移 X (m)', fontsize=9.8)
        if col == 0:
            ax_xy.set_ylabel('侧向位移 Y (m)', fontsize=9.8)
        ax_xy.grid(True, alpha=0.28, ls='--')
        info_xy = f'轨迹 RMSE 中位: {st["traj_9s_rmse_med_m"]:.3f} m\n速度误差中位: {st["v_err_med_pct"]:.1f}%'
        loc_xy = 'upper left' if g != 'R30' else 'lower right'
        x_txt = 0.03 if 'left' in loc_xy else 0.97
        y_txt = 0.96 if 'upper' in loc_xy else 0.04
        ha_txt = 'left' if 'left' in loc_xy else 'right'
        va_txt = 'top' if 'upper' in loc_xy else 'bottom'
        ax_xy.text(
            x_txt, y_txt, info_xy, transform=ax_xy.transAxes,
            ha=ha_txt, va=va_txt, fontsize=8.3, color='#111827',
            bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#D1D5DB', alpha=0.92),
        )

        # Row 2: Heading angle psi(t) over 0-9 s
        ax_h = fig.add_subplot(gs[1, col])
        ax_h.axhline(0.0, color='#9CA3AF', lw=0.9, zorder=0)
        h_vals = [sim_h]
        for tr in trials:
            nt = min(n_env, len(tr['hdg_deg']))
            ax_h.plot(tr['t'][:nt], tr['hdg_deg'][:nt], color=c, alpha=0.28, lw=1.0, zorder=1)
            h_vals.append(tr['hdg_deg'][:nt])
        ax_h.plot(t_env, hm, color='#111827', lw=2.3, zorder=3)
        ax_h.plot(t_env, sim_h, color=c, lw=2.5, ls='--', zorder=4)
        if g == 'R30':
            sim_hm = np.rad2deg(sim['R30_mirror']['hdg_t'][:n_env])
            ax_h.plot(t_env, sim_hm, color='#991B1B', lw=1.8, ls=':', zorder=3)
            h_vals.append(sim_hm)

        h_cat = np.concatenate(h_vals)
        h_span = max(24.0, float(h_cat.max() - h_cat.min()))
        y_lo = min(-8.0, float(h_cat.min()) - 0.14 * h_span)
        y_hi = max(8.0, float(h_cat.max()) + (0.28 if g == 'F40' else 0.22) * h_span)
        if g == 'L30':
            y_lo = float(h_cat.min()) - 0.22 * h_span
            y_hi = max(6.0, float(h_cat.max()) + 0.14 * h_span)
        ax_h.set_xlim(0.0, float(t_env[-1]))
        ax_h.set_ylim(y_lo, y_hi)
        ax_h.set_xlabel('时间 (s)', fontsize=9.8)
        if col == 0:
            ax_h.set_ylabel('航向角 ψ (°)', fontsize=9.8)
        ax_h.grid(True, alpha=0.28, ls='--')

        info_h = (
            f'9 s 航向: 真机 {st["hdg_9s_real_mean_deg"]:+.1f}° / 仿真 {st["hdg_9s_sim_deg"]:+.1f}°\n'
            f'偏航率中位误差: {st["yaw_rate_abs_err_med_deg_s"]:.2f}°/s '
            f'({st["yaw_rate_err_le_1p5"]}/{st["n_trials"]} ≤1.5°/s)'
        )
        loc_h = 'lower left' if g == 'L30' else 'upper left'
        yh_txt = 0.05 if 'lower' in loc_h else 0.96
        vah_txt = 'bottom' if 'lower' in loc_h else 'top'
        ax_h.text(
            0.03, yh_txt, info_h, transform=ax_h.transAxes,
            ha='left', va=vah_txt, fontsize=8.1, color='#111827',
            bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#D1D5DB', alpha=0.92),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor='white')
    plt.close(fig)
    print(f'[Figure 1] saved {out_path}')


def render_figure2_all75_per_trial_metrics(
    records_by_gait: dict[str, list[dict[str, Any]]],
    sim: dict[str, dict[str, Any]],
    summary: dict[str, Any],
    out_path: Path,
) -> None:
    _configure_cjk()
    fig = plt.figure(figsize=(18.2, 10.4), facecolor='white')
    gs = gridspec.GridSpec(
        3, 4, figure=fig,
        hspace=0.30, wspace=0.20,
        left=0.052, right=0.985, top=0.820, bottom=0.070,
    )

    fig.suptitle(
        '全部 75 组单次实测试次逐组核验：偏航方向、前向速度与陀螺波形',
        fontsize=16.5, fontweight='bold', color='#111827', y=0.958,
    )
    fig.text(
        0.5, 0.916,
        '每个点对应单次实测试次编号 · 虚线为单一固定参数仿真值 · 浅色带为误差容差区间',
        ha='center', fontsize=10.8, color='#4B5563',
    )

    legend_handles = [
        Line2D([0], [0], color='#1F2937', marker='o', ls='None', ms=6.2, label='单次实测（偏航速率 / 前向速度）'),
        Line2D([0], [0], color='#2563EB', lw=1.9, ls='--', label='固定参数仿真值'),
        Patch(facecolor='#93C5FD', alpha=0.28, edgecolor='none', label='容差带（±1.5°/s 或 ±10%）'),
        Line2D([0], [0], color='#0D9488', marker='o', ls='None', ms=6.0, label='S3 陀螺波形 r'),
        Line2D([0], [0], color='#EA580C', marker='^', mfc='none', ls='None', ms=6.2, mew=1.4, label='前向速度脉动 r'),
    ]
    fig.legend(
        handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, 0.883),
        ncol=5, fontsize=9.2, frameon=True, facecolor='#F9FAFB', edgecolor='#E5E7EB',
    )

    outlier_labels = {'F30-16', 'L30-01', 'R30-14'}

    for col, g in enumerate(GAIT_ORDER):
        c = GAIT_COLORS[g]
        recs = records_by_gait[g]
        st = summary['by_gait'][g]
        xs = np.arange(len(recs))
        x_labels = [r['short_num'] for r in recs]

        # Row 1: Yaw rate per trial
        ax_yr = fig.add_subplot(gs[0, col])
        yr_vals = np.array([r['yaw_rate_real_deg_s'] for r in recs])
        yr_sim = float(sim[g]['yaw_rate_deg_s'])
        ax_yr.axhspan(yr_sim - 1.5, yr_sim + 1.5, color=c, alpha=0.14, lw=0, zorder=0)
        ax_yr.axhline(yr_sim, color=c, lw=1.8, ls='--', zorder=1)
        ax_yr.vlines(xs, yr_sim, yr_vals, color=c, alpha=0.35, lw=1.0, zorder=2)
        ax_yr.scatter(xs, yr_vals, color=c, edgecolors='#111827', linewidths=0.5, s=30, zorder=3)
        ax_yr.axhline(0.0, color='#9CA3AF', lw=0.7, zorder=0)
        lo_yr = min(float(yr_vals.min()), yr_sim - 1.5)
        hi_yr = max(float(yr_vals.max()), yr_sim + 1.5)
        pad_yr = max(0.8, 0.20 * (hi_yr - lo_yr))
        ax_yr.set_ylim(lo_yr - pad_yr * 0.65, hi_yr + pad_yr * 1.15)
        ax_yr.set_xlim(-0.7, len(recs) - 0.3)
        ax_yr.set_xticks(xs)
        ax_yr.set_xticklabels(x_labels, fontsize=7.2)
        ax_yr.set_title(f'{SHORT_GROUP_ZH[g]}（{st["n_trials"]} 组）', fontsize=12.0, fontweight='bold', color='#111827', pad=8)
        if col == 0:
            ax_yr.set_ylabel('偏航速率 (°/s)', fontsize=9.8)
        ax_yr.grid(True, axis='y', alpha=0.28, ls='--')
        ax_yr.text(
            0.03, 0.94,
            f'{st["yaw_rate_err_le_1p5"]}/{st["n_trials"]} 在 ±1.5°/s 内（仿真 {yr_sim:+.2f}°/s）',
            transform=ax_yr.transAxes, ha='left', va='top', fontsize=8.0, color='#111827',
            bbox=dict(boxstyle='round,pad=0.28', facecolor='white', edgecolor='#D1D5DB', alpha=0.92),
        )

        # Row 2: Forward speed per trial
        ax_v = fig.add_subplot(gs[1, col])
        v_vals = np.array([r['v_real_mps'] for r in recs])
        v_sim = float(sim[g]['v_fwd'])
        ax_v.axhspan(v_sim * 0.90, v_sim * 1.10, color=c, alpha=0.14, lw=0, zorder=0)
        ax_v.axhline(v_sim, color=c, lw=1.8, ls='--', zorder=1)
        ax_v.vlines(xs, v_sim, v_vals, color=c, alpha=0.35, lw=1.0, zorder=2)
        ax_v.scatter(xs, v_vals, color=c, edgecolors='#111827', linewidths=0.5, s=30, zorder=3)
        for i, r in enumerate(recs):
            if r['trial_id'] in outlier_labels:
                dy_pts = -9 if r['v_real_mps'] < v_sim else 8
                ha_o = 'left' if i < 2 else ('right' if i > len(recs) - 3 else 'center')
                ax_v.annotate(
                    f"{r['trial_id']}\n{r['v_real_mps']:.3f}",
                    xy=(i, r['v_real_mps']), xytext=(0, dy_pts),
                    textcoords='offset points', ha=ha_o,
                    va='top' if dy_pts < 0 else 'bottom',
                    fontsize=6.8, color='#991B1B', fontweight='bold',
                )
        lo_v = min(float(v_vals.min()), v_sim * 0.90)
        hi_v = max(float(v_vals.max()), v_sim * 1.10)
        pad_v = max(0.03, 0.24 * (hi_v - lo_v))
        y_lo_v = max(0.05, lo_v - pad_v * (1.45 if g == 'R30' else 1.10)) if g in ('F30', 'L30', 'R30') else max(0.15, lo_v - pad_v * 0.70)
        ax_v.set_ylim(y_lo_v, hi_v + pad_v * 1.05)
        ax_v.set_xlim(-0.7, len(recs) - 0.3)
        ax_v.set_xticks(xs)
        ax_v.set_xticklabels(x_labels, fontsize=7.2)
        if col == 0:
            ax_v.set_ylabel('前向速度 (m/s)', fontsize=9.8)
        ax_v.grid(True, axis='y', alpha=0.28, ls='--')
        ax_v.text(
            0.03, 0.94,
            f'{st["v_err_le_10pct"]}/{st["n_trials"]} 在 ±10% 内（仿真 {v_sim:.3f} m/s）',
            transform=ax_v.transAxes, ha='left', va='top', fontsize=8.0, color='#111827',
            bbox=dict(boxstyle='round,pad=0.28', facecolor='white', edgecolor='#D1D5DB', alpha=0.92),
        )

        # Row 3: Waveform correlations (S3 gyro r & v_fwd pulsation r)
        ax_r = fig.add_subplot(gs[2, col])
        wzr_vals = np.array([r['s3_wz_wave_r'] for r in recs])
        vr_vals = np.array([r['v_wave_r'] for r in recs])
        ax_r.axhline(0.85, color='#0D9488', lw=1.4, ls='--', alpha=0.80, zorder=0)
        ax_r.scatter(xs, vr_vals, facecolors='none', edgecolors='#EA580C', marker='^', linewidths=1.3, s=30, zorder=2)
        ok_w = np.isfinite(wzr_vals)
        ax_r.scatter(xs[ok_w], wzr_vals[ok_w], color='#0D9488', edgecolors='#111827', linewidths=0.45, s=30, zorder=3)
        ax_r.set_ylim(0.45, 1.03)
        ax_r.set_xlim(-0.7, len(recs) - 0.3)
        ax_r.set_xticks(xs)
        ax_r.set_xticklabels(x_labels, fontsize=7.2)
        ax_r.set_xlabel('实测试次编号', fontsize=9.8)
        if col == 0:
            ax_r.set_ylabel('波形相关系数 r', fontsize=9.8)
        ax_r.grid(True, axis='y', alpha=0.28, ls='--')
        ax_r.text(
            0.03, 0.06,
            f'S3 陀螺 {st["s3_wz_wave_r_ge_0p85"]}/{st["n_valid_s3_imu"]} ≥ 0.85（中位 {st["s3_wz_wave_r_med"]:.2f}）\n'
            f'速度脉动 {st["v_wave_r_ge_0p70"]}/{st["n_trials"]} ≥ 0.70（中位 {st["v_wave_r_med"]:.2f}）',
            transform=ax_r.transAxes, ha='left', va='bottom', fontsize=7.8, color='#111827',
            bbox=dict(boxstyle='round,pad=0.28', facecolor='white', edgecolor='#D1D5DB', alpha=0.92),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor='white')
    plt.close(fig)
    print(f'[Figure 2] saved {out_path}')


def main() -> None:
    report_path = OUT_DIR / 'calibration_report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    cal = report['calibrated_params']

    by_gait = load_all_75_trials(ZIP_PATH)
    for g in GAIT_ORDER:
        print(f'[Loaded] {g}: {len(by_gait[g])} trials ({by_gait[g][0]["id"]} .. {by_gait[g][-1]["id"]})')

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
    gaits = [
        ('F30', 30.0, dphi, b0),
        ('F40', 40.0, dphi, b0),
        ('L30', 30.0, dphi, cal['bias_L_deg']),
        ('R30', 30.0, dphi, cal['bias_R_asym_deg']),
        ('R30_mirror', 30.0, dphi, cal['bias_R_mirror_deg']),
    ]
    sim = _rollout_gpucore_fem(hw_cal, gaits, warmup_s=1.0, record_s=10.0)

    csv_path = OUT_DIR / 'per_trial_alignment_75.csv'
    json_path = OUT_DIR / 'per_trial_alignment_75_summary.json'
    records_by_gait, summary = compute_metrics_and_save(by_gait, sim, csv_path, json_path)
    print(f'[CSV] saved {csv_path}')
    print(f'[Summary] saved {json_path}')

    fig1_path = OUT_DIR / 'fig_real5seg_group_trajectories_and_heading.png'
    fig2_path = OUT_DIR / 'fig_real5seg_all75_per_trial_metrics.png'
    render_figure1_group_trajectories_and_heading(by_gait, sim, summary, fig1_path)
    render_figure2_all75_per_trial_metrics(records_by_gait, sim, summary, fig2_path)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    for fp in (fig1_path, fig2_path):
        dst = ARTIFACT_DIR / fp.name
        shutil.copy2(fp, dst)
        print(f'[Artifact] copied {dst}')

    print('\n=== DIRECTION & ALIGNMENT SUMMARY (ALL 75 TRIALS) ===')
    for g in GAIT_ORDER:
        st = summary['by_gait'][g]
        print(
            f"  {g} (N={st['n_trials']}): dir_sign_ok={st['direction_sign_ok_count']}/{st['n_trials']} | "
            f"hdg_9s real={st['hdg_9s_real_mean_deg']:+.1f}±{st['hdg_9s_real_std_deg']:.1f}° sim={st['hdg_9s_sim_deg']:+.1f}° "
            f"(med_err={st['hdg_9s_abs_err_med_deg']:.1f}°, <=10°:{st['hdg_9s_err_le_10deg']}/{st['n_trials']}, <=15°:{st['hdg_9s_err_le_15deg']}/{st['n_trials']}) | "
            f"yr_med_err={st['yaw_rate_abs_err_med_deg_s']:.2f}°/s (<=1.5:{st['yaw_rate_err_le_1p5']}/{st['n_trials']}) | "
            f"v<=10%:{st['v_err_le_10pct']}/{st['n_trials']} | S3>=0.85:{st['s3_wz_wave_r_ge_0p85']}/{st['n_valid_s3_imu']}"
        )
    print(f"  R30 mirror reference: yr={summary['r30_mirror_yaw_rate_deg_s']:+.2f}°/s, hdg_9s={summary['r30_mirror_hdg_9s_deg']:+.1f}°")


if __name__ == '__main__':
    main()
