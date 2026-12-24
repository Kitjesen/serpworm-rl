"""Generate 17-DOF Joint Spatiotemporal Heatmaps & Terrain-Adaptation Figures.

Produces two publication-grade Chinese figures from real RL vs Fixed-Gait evaluation data:
  1. ``fig_rl_joint_heatmaps.png`` — 17-DOF (12 tendon + 5 yaw) spatiotemporal heatmaps
     across the 15 s continuous 4-terrain traversal (RL vs Fixed baseline) + synchronized
     sliding-window gait frequency, stroke amplitude, and forward speed adaptation curves.
  2. ``fig_rl_terrain_adaptation_comparison.png`` — Isolated 4-terrain speed/slip/CoT bars,
     online proprioceptive terrain-resistance / slip estimation tracking, and 2D PCA of
     hidden terrain latent representations.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
from typing import Any

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from flexgraph.engine.v2_rl_terrain_env import compute_gait_metrics

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = Path(
    os.environ.get('SERPWORM_ARTIFACT_DIR', str(REPO_ROOT / 'runs' / 'artifacts'))
)

TERRAIN_ORDER = ('sand', 'soil', 'gravel', 'grass')
TERRAIN_ZH = {
    'sand': '干燥沙地',
    'soil': '湿润黏土',
    'gravel': '离散石子',
    'grass': '弹性草地',
}
TERRAIN_COLORS = {
    'sand': '#E69F00',
    'soil': '#8C564B',
    'gravel': '#5C6F84',
    'grass': '#2E9E5B',
}
TERRAIN_BG = {
    'sand': '#FDF3DF',
    'soil': '#F3ECE9',
    'gravel': '#EDF1F5',
    'grass': '#E7F6EC',
}


def _configure_cjk_matplotlib() -> None:
    font_cands = [
        REPO_ROOT / 'assets' / 'fonts' / 'msyh.ttc',
        REPO_ROOT / 'assets' / 'fonts' / 'msyhbd.ttc',
        Path(r'C:\Windows\Fonts\msyh.ttc'),
        Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
        Path('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'),
    ]
    for fp in font_cands:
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


def _sliding_gait_curves(q_ten_deg: np.ndarray, t: np.ndarray, win_s: float = 3.2) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth Hann-windowed zero-padded spectral frequency (Hz) & stroke amplitude (deg)."""
    dt = float(np.median(np.diff(t)))
    half_w = max(8, int(round(0.5 * win_s / max(dt, 1e-4))))
    T = len(t)
    freqs = np.zeros(T, dtype=np.float32)
    amps = np.zeros(T, dtype=np.float32)
    n_fft = 2048
    fft_freqs = np.fft.rfftfreq(n_fft, d=float(dt))
    valid = (fft_freqs >= 0.25) & (fft_freqs <= 2.50)
    for i in range(T):
        i0 = max(0, i - half_w)
        i1 = min(T, i + half_w + 1)
        seg = q_ten_deg[i0:i1]
        if seg.shape[0] < 8:
            continue
        sig = seg - seg.mean(axis=0, keepdims=True)
        amps[i] = float(np.sqrt(2.0 * np.mean(sig * sig)))
        win = np.hanning(sig.shape[0])[:, None]
        spec = np.abs(np.fft.rfft(sig * win, n=n_fft, axis=0)).mean(axis=1)
        freqs[i] = float(fft_freqs[valid][int(np.argmax(spec[valid]))])
    return freqs, amps


def _find_transition_times(t: np.ndarray, tid: np.ndarray) -> list[tuple[float, int, int]]:
    edges: list[tuple[float, int, int]] = []
    for k in range(len(TERRAIN_ORDER)):
        # Record first frame where active terrain ID reaches zone >= k+1
        idx = np.flatnonzero(tid >= k + 1)
        if len(idx) > 0:
            i = int(idx[0])
            if i > 0:
                edges.append((float(t[i]), int(tid[i - 1]), int(tid[i])))
    return edges


def _shade_zones(ax: Any, t: np.ndarray, tid: np.ndarray, *, label_top: bool = False) -> None:
    edges = _find_transition_times(t, tid)
    pts = [0.0] + [e[0] for e in edges] + [float(t[-1])]
    for z in range(len(pts) - 1):
        t0, t1 = pts[z], pts[z + 1]
        if t1 <= t0 + 0.05:
            continue
        i_mid = int(np.searchsorted(t, 0.5 * (t0 + t1)))
        z_id = int(tid[min(i_mid, len(tid) - 1)])
        z_key = TERRAIN_ORDER[z_id]
        ax.axvspan(t0, t1, color=TERRAIN_BG[z_key], alpha=0.72, zorder=0)
        if label_top:
            ax.text(
                0.5 * (t0 + t1), 0.96, TERRAIN_ZH[z_key],
                transform=ax.get_xaxis_transform(), ha='center', va='top',
                fontsize=10.5, fontweight='bold', color='#1F2937',
                bbox=dict(boxstyle='round,pad=0.22', fc=TERRAIN_COLORS[z_key], ec='none', alpha=0.25),
            )
    for t_b, _, _ in edges:
        ax.axvline(t_b, color='#111827', linestyle='--', linewidth=1.35, alpha=0.85, zorder=5)


def _smooth_1d(arr: np.ndarray, win_frames: int) -> np.ndarray:
    """Edge-normalized boxcar moving average without boundary droop."""
    x = np.asarray(arr, dtype=np.float64)
    if x.size == 0 or int(win_frames) <= 1:
        return x.astype(np.float32, copy=True)
    w = max(1, int(win_frames))
    kernel = np.ones(w, dtype=np.float64)
    num = np.convolve(x, kernel, mode='same')
    den = np.convolve(np.ones_like(x), kernel, mode='same')
    return (num / np.maximum(den, 1e-12)).astype(np.float32)


def _sliding_cot(traj: dict[str, np.ndarray], win_s: float = 1.5, cap: float = 15.0) -> np.ndarray:
    """Compute sliding-window Cost of Transport across the trajectory timeline."""
    t = traj['t']
    dt = float(np.median(np.diff(t))) if len(t) > 1 else (1.0 / 30.0)
    w = max(9, int(round(float(win_s) / max(dt, 1e-4))))
    p_s = _smooth_1d(traj['power_w'], w).astype(np.float64)
    v_s = _smooth_1d(traj['vx_fwd'], w).astype(np.float64)
    return np.clip(p_s / (36.76 * np.maximum(v_s, 0.02)), 0.0, float(cap)).astype(np.float32)


def _compute_joint_activation(traj: dict[str, np.ndarray], win_s: float = 0.6) -> dict[str, np.ndarray]:
    """Compute normalized 17-DOF joint activation (%) curves and per-joint matrix."""
    t = traj['t']
    dt = float(np.median(np.diff(t))) if len(t) > 1 else (1.0 / 30.0)
    w = max(5, int(round(float(win_s) / max(dt, 1e-4))))
    ten_act = np.clip(np.abs(traj['q_tendon'].astype(np.float32) - 90.0) / 64.0, 0.0, 1.0) * 100.0
    yaw_act = np.clip(np.abs(traj['q_yaw'].astype(np.float32)) / 24.0, 0.0, 1.0) * 100.0
    mat17 = np.concatenate([ten_act, yaw_act], axis=1).astype(np.float32)
    return {
        'mat17': mat17,
        'ten_pct': _smooth_1d(ten_act.mean(axis=1), w),
        'yaw_pct': _smooth_1d(yaw_act.mean(axis=1), w),
        'tot_pct': _smooth_1d(mat17.mean(axis=1), w),
    }


def export_video_synced_csv(
    rl_traj: dict[str, np.ndarray],
    fx_traj: dict[str, np.ndarray],
    out_csv: Path,
    *,
    nonrl_traj: dict[str, np.ndarray] | None = None,
    rigid_traj: dict[str, np.ndarray] | None = None,
) -> None:
    """Export 1:1 30 fps video-aligned CoT & joint-activation waveform table."""
    t = rl_traj['t']
    tid = rl_traj['terrain_id']
    T = int(len(t))
    freq_rl, amp_rl = _sliding_gait_curves(rl_traj['q_tendon'], t, win_s=3.2)
    cot_rl = _sliding_cot(rl_traj)
    act_rl = _compute_joint_activation(rl_traj)
    cot_fx = _sliding_cot(fx_traj)
    act_fx = _compute_joint_activation(fx_traj)

    cot_nr = _sliding_cot(nonrl_traj) if nonrl_traj is not None else None
    act_nr = _compute_joint_activation(nonrl_traj) if nonrl_traj is not None else None
    cot_rg = _sliding_cot(rigid_traj) if rigid_traj is not None else None
    act_rg = _compute_joint_activation(rigid_traj) if rigid_traj is not None else None

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    header = [
        'frame', 't_s', 'terrain_id', 'terrain_name',
        'rl_vx_cm_s', 'rl_power_w', 'rl_cot',
        'rl_tendon_act_pct', 'rl_yaw_act_pct', 'rl_total_act_pct',
        'rl_freq_hz', 'rl_amp_deg',
        'nonrl_vx_cm_s', 'nonrl_cot', 'nonrl_total_act_pct',
        'rigid_rl_vx_cm_s', 'rigid_rl_cot', 'rigid_rl_total_act_pct',
        'fixed_vx_cm_s', 'fixed_cot', 'fixed_total_act_pct',
    ]
    with out_csv.open('w', newline='', encoding='utf-8-sig') as fh:
        wtr = csv.writer(fh)
        wtr.writerow(header)
        for fi in range(T):
            zi = int(max(0, min(len(TERRAIN_ORDER) - 1, int(tid[fi]))))
            row: list[Any] = [
                fi,
                f'{float(t[fi]):.4f}',
                zi,
                TERRAIN_ZH[TERRAIN_ORDER[zi]],
                f'{float(rl_traj["vx_fwd"][fi]) * 100.0:.3f}',
                f'{float(rl_traj["power_w"][fi]):.3f}',
                f'{float(cot_rl[fi]):.4f}',
                f'{float(act_rl["ten_pct"][fi]):.3f}',
                f'{float(act_rl["yaw_pct"][fi]):.3f}',
                f'{float(act_rl["tot_pct"][fi]):.3f}',
                f'{float(freq_rl[fi]):.4f}',
                f'{float(amp_rl[fi]):.3f}',
            ]
            if nonrl_traj is not None and cot_nr is not None and act_nr is not None:
                row.extend([
                    f'{float(nonrl_traj["vx_fwd"][fi]) * 100.0:.3f}',
                    f'{float(cot_nr[fi]):.4f}',
                    f'{float(act_nr["tot_pct"][fi]):.3f}',
                ])
            else:
                row.extend(['', '', ''])
            if rigid_traj is not None and cot_rg is not None and act_rg is not None:
                row.extend([
                    f'{float(rigid_traj["vx_fwd"][fi]) * 100.0:.3f}',
                    f'{float(cot_rg[fi]):.4f}',
                    f'{float(act_rg["tot_pct"][fi]):.3f}',
                ])
            else:
                row.extend(['', '', ''])
            row.extend([
                f'{float(fx_traj["vx_fwd"][fi]) * 100.0:.3f}',
                f'{float(cot_fx[fi]):.4f}',
                f'{float(act_fx["tot_pct"][fi]):.3f}',
            ])
            wtr.writerow(row)


def plot_video_synced_cot_activation(
    rl_traj: dict[str, np.ndarray],
    fx_traj: dict[str, np.ndarray],
    out_path: Path,
    *,
    nonrl_traj: dict[str, np.ndarray] | None = None,
    rigid_traj: dict[str, np.ndarray] | None = None,
) -> None:
    """Render 1:1 30 fps video-aligned CoT & 17-DOF joint activation waveform figure."""
    t = rl_traj['t']
    tid_rl = rl_traj['terrain_id']
    edges_rl = _find_transition_times(t, tid_rl)
    t_end = float(t[-1])

    cot_rl = _sliding_cot(rl_traj)
    cot_fx = _sliding_cot(fx_traj)
    cot_nr = _sliding_cot(nonrl_traj) if nonrl_traj is not None else None
    cot_rg = _sliding_cot(rigid_traj) if rigid_traj is not None else None
    act_rl = _compute_joint_activation(rl_traj)
    act_fx = _compute_joint_activation(fx_traj)

    fig = plt.figure(figsize=(16.0, 10.8), facecolor='#FFFFFF')
    gs = gridspec.GridSpec(
        4, 2,
        height_ratios=[0.28, 1.05, 1.05, 1.48],
        width_ratios=[1.0, 0.020],
        hspace=0.28,
        wspace=0.022,
        left=0.072, right=0.905, top=0.922, bottom=0.062,
    )
    fig.suptitle(
        f'六节刚柔耦合机器人 {t_end:.0f} s 连续穿越：视频逐帧同步能耗 CoT 与 17 自由度关节激活度波形',
        fontsize=15.0, fontweight='bold', color='#0F172A', y=0.968,
    )

    x_ticks = np.arange(0.0, t_end + 0.01, 2.0)

    # Row 0: Exact Video Timeline Terrain Ribbon with Crossing Timestamps
    ax_bar = fig.add_subplot(gs[0, 0])
    pts = [0.0] + [e[0] for e in edges_rl] + [t_end]
    for z in range(len(pts) - 1):
        t0, t1 = pts[z], pts[z + 1]
        i_mid = min(len(tid_rl) - 1, int(np.searchsorted(t, 0.5 * (t0 + t1))))
        z_key = TERRAIN_ORDER[int(tid_rl[i_mid])]
        ax_bar.barh(0, t1 - t0, left=t0, height=0.82, color=TERRAIN_COLORS[z_key], alpha=0.90, edgecolor='white', lw=1.4)
        span_lbl = f'{TERRAIN_ZH[z_key]} ({t0:.1f}–{t1:.1f} s)'
        ax_bar.text(0.5 * (t0 + t1), 0.0, span_lbl, ha='center', va='center', color='white', fontsize=10.0, fontweight='bold')
    ax_bar.set_xlim(0.0, t_end)
    ax_bar.set_ylim(-0.5, 0.5)
    ax_bar.axis('off')

    # Row 1: Video-Synchronized Cost of Transport (CoT) Waveforms Across All 4 Controllers
    ax_cot = fig.add_subplot(gs[1, 0])
    _shade_zones(ax_cot, t, tid_rl, label_top=False)
    ax_cot.plot(t, cot_rl, color='#2563EB', lw=2.4, label='全动力学自适应 RL', zorder=4)
    cot_pool = [cot_rl]
    if cot_nr is not None:
        ax_cot.plot(t, cot_nr, color='#059669', lw=1.9, label='非 RL 规则自适应', zorder=3)
        cot_pool.append(cot_nr)
    if cot_rg is not None:
        ax_cot.plot(t, cot_rg, color='#F59E0B', lw=1.8, ls=':', label='无地面动力学 RL', zorder=3)
        cot_pool.append(cot_rg)
    ax_cot.plot(t, cot_fx, color='#64748B', lw=1.7, ls='--', label='固定开环步态', zorder=2)
    cot_pool.append(cot_fx)
    cot_stack = np.concatenate(cot_pool)
    cot_top = max(5.5, min(10.5, float(np.percentile(cot_stack, 98)) * 1.18))
    for t_b, _, _ in edges_rl:
        ax_cot.text(
            t_b + 0.15, 0.22, f't={t_b:.1f}s',
            ha='left', va='bottom', fontsize=8.4, fontweight='bold', color='#111827',
            bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='#CBD5E1', alpha=0.88),
        )
    ax_cot.set_title('(A) 视频同步单位搬运能耗（CoT）连续波形对比（1.5 s 滑动窗口，越低越省能）', loc='left', fontsize=11.3, fontweight='bold', color='#1E293B', pad=5)
    ax_cot.set_ylabel('单位搬运能耗 CoT', fontsize=10.5, fontweight='bold', color='#0F172A')
    ax_cot.set_xlim(0.0, t_end)
    ax_cot.set_ylim(0.0, cot_top)
    ax_cot.set_xticks(x_ticks)
    ax_cot.set_xticklabels([])
    ax_cot.grid(True, ls=':', alpha=0.48)
    ax_cot.legend(loc='upper left', ncol=4, fontsize=9.0, frameon=True, facecolor='white', framealpha=0.92)

    # Row 2: 17-DOF Joint Activation Curves + Synchronized RL Forward Speed
    ax_act = fig.add_subplot(gs[2, 0])
    _shade_zones(ax_act, t, tid_rl, label_top=False)
    la1, = ax_act.plot(t, act_rl['ten_pct'], color='#DC2626', lw=2.2, label='12 路绳驱激活度 (%)')
    la2, = ax_act.plot(t, act_rl['yaw_pct'], color='#7C3AED', lw=2.1, label='5 路偏航激活度 (%)')
    la3, = ax_act.plot(t, act_rl['tot_pct'], color='#0F172A', lw=2.0, ls='-', label='17 自由度综合激活度 (%)')
    la4, = ax_act.plot(t, act_fx['tot_pct'], color='#94A3B8', lw=1.6, ls='--', label='固定开环综合激活度 (%)')
    ax_act.set_title('(B) 17 自由度关节激活度与推进速度视频同步波形（绳驱行程 / 偏航摆动归一化占空比）', loc='left', fontsize=11.3, fontweight='bold', color='#1E293B', pad=5)
    ax_act.set_ylabel('关节激活度 (%)', fontsize=10.5, fontweight='bold', color='#991B1B')
    ax_act.set_xlim(0.0, t_end)
    act_top = max(68.0, float(np.max(act_rl['ten_pct'])) * 1.24)
    ax_act.set_ylim(0.0, min(105.0, act_top))
    ax_act.set_xticks(x_ticks)
    ax_act.set_xticklabels([])
    ax_act.grid(True, ls=':', alpha=0.48)

    ax_act_r = ax_act.twinx()
    vx_s = _smooth_1d(rl_traj['vx_fwd'] * 100.0, max(7, int(round(0.5 / max(float(np.median(np.diff(t))), 1e-4)))))
    la5, = ax_act_r.plot(t, vx_s, color='#2563EB', lw=1.9, alpha=0.88, label='全动力学 RL 前向速度 (cm/s)')
    ax_act_r.set_ylabel('前向推进速度 (cm/s)', fontsize=10.2, fontweight='bold', color='#1E40AF')
    ax_act_r.set_ylim(0.0, max(32.0, float(np.max(vx_s)) * 1.28))

    act_lines = [la1, la2, la3, la4, la5]
    ax_act.legend(act_lines, [ln.get_label() for ln in act_lines], loc='upper left', ncol=3, fontsize=8.6, frameon=True, facecolor='white', framealpha=0.92)

    # Row 3: 17-DOF Per-Joint Activation Heatmap Synced Frame-for-Frame to 30 fps Video
    ax_hm = fig.add_subplot(gs[3, 0])
    mat_hm = act_rl['mat17'].T  # [17, T]
    im_hm = ax_hm.imshow(
        mat_hm, aspect='auto', origin='upper', cmap='YlOrRd',
        vmin=0.0, vmax=100.0, extent=[0.0, t_end, 16.5, -0.5],
    )
    ax_hm.axhline(11.5, color='#0F172A', lw=1.6, ls='-')
    for t_b, _, _ in edges_rl:
        ax_hm.axvline(t_b, color='#0F172A', lw=1.4, ls='--')
    hm_labels = [f'S{s+1}-{"左" if lr == 0 else "右"}' for s in range(6) for lr in range(2)] + [f'偏航Y{j+1}' for j in range(5)]
    ax_hm.set_yticks(range(17))
    ax_hm.set_yticklabels(hm_labels, fontsize=8.0)
    ax_hm.set_xticks(x_ticks)
    ax_hm.set_xticklabels([f'{xv:.0f}' for xv in x_ticks], fontsize=9.5)
    ax_hm.set_xlim(0.0, t_end)
    ax_hm.set_xlabel('视频同步时间 (s)（30 fps，共 960 帧）', fontsize=11.0, fontweight='bold')
    ax_hm.set_title('(C) 17 自由度逐关节归一化激活度时空热力图（S1–S6 绳驱 + Y1–Y5 偏航，逐帧对应视频动作）', loc='left', fontsize=11.3, fontweight='bold', color='#1E293B', pad=5)

    cax_hm = fig.add_subplot(gs[3, 1])
    cb_hm = plt.colorbar(im_hm, cax=cax_hm)
    cb_hm.set_label('关节激活度 (%)', fontsize=10.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_joint_heatmaps(
    rl_traj: dict[str, np.ndarray],
    fx_traj: dict[str, np.ndarray],
    out_path: Path,
    *,
    nonrl_traj: dict[str, np.ndarray] | None = None,
    rigid_traj: dict[str, np.ndarray] | None = None,
) -> None:
    t = rl_traj['t']
    tid_rl = rl_traj['terrain_id']
    edges_rl = _find_transition_times(t, tid_rl)

    q_ten_rl = rl_traj['q_tendon'].T - 90.0  # [12, T] offset from neutral 90 deg
    q_yaw_rl = rl_traj['q_yaw'].T            # [5, T] deg

    heatmap_specs: list[tuple[str, np.ndarray, np.ndarray]] = [
        ('(A) 全动力学自适应 RL 策略（跨地形自动切换频率、波幅与节间偏航协同）', q_ten_rl, q_yaw_rl),
    ]
    if nonrl_traj is not None:
        heatmap_specs.append((
            '(B) 非 RL 规则自适应 CPG（基于滑移与负载闭环调频调幅，缺跨模态地形表征）',
            nonrl_traj['q_tendon'].T - 90.0,
            nonrl_traj['q_yaw'].T,
        ))
    if rigid_traj is not None:
        heatmap_specs.append((
            '(C) 无地面动力学 RL 策略（仅刚性平地训练，零样本迁移至松软/颗粒地形步态失配）',
            rigid_traj['q_tendon'].T - 90.0,
            rigid_traj['q_yaw'].T,
        ))
    elif nonrl_traj is None:
        heatmap_specs.append((
            '(B) 固定开环行波步态基准（无感知自适应，全地形保持恒定节律波纹）',
            fx_traj['q_tendon'].T - 90.0,
            fx_traj['q_yaw'].T,
        ))

    n_hm = len(heatmap_specs)
    h_ratios = [0.30] + [0.90, 0.40] * n_hm + [1.22]
    n_rows = len(h_ratios)
    fig_h = 4.2 + 3.0 * n_hm
    fig = plt.figure(figsize=(15.6, fig_h), facecolor='#FFFFFF')
    gs = gridspec.GridSpec(
        n_rows, 2,
        height_ratios=h_ratios,
        width_ratios=[1.0, 0.022],
        hspace=0.25,
        wspace=0.025,
        left=0.075, right=0.915, top=0.935, bottom=0.052,
    )

    fig.suptitle(
        '六节刚柔耦合机器人连续穿越四类宽幅地形：17自由度关节时空热力图与四策略步态对比',
        fontsize=15.5, fontweight='bold', color='#0F172A', y=0.978,
    )

    # Row 0: Continuous terrain ribbon banner matching RL traversal timestamps
    ax_bar = fig.add_subplot(gs[0, 0])
    pts = [0.0] + [e[0] for e in edges_rl] + [float(t[-1])]
    for z in range(len(pts) - 1):
        t0, t1 = pts[z], pts[z + 1]
        i_mid = min(len(tid_rl) - 1, int(np.searchsorted(t, 0.5 * (t0 + t1))))
        z_key = TERRAIN_ORDER[int(tid_rl[i_mid])]
        ax_bar.barh(0, t1 - t0, left=t0, height=0.82, color=TERRAIN_COLORS[z_key], alpha=0.88, edgecolor='white', lw=1.2)
        ax_bar.text(0.5 * (t0 + t1), 0.0, TERRAIN_ZH[z_key], ha='center', va='center', color='white', fontsize=11, fontweight='bold')
    ax_bar.set_xlim(float(t[0]), float(t[-1]))
    ax_bar.set_ylim(-0.5, 0.5)
    ax_bar.axis('off')

    ten_labels = [f'S{s+1}-{"左" if lr == 0 else "右"}' for s in range(6) for lr in range(2)]
    yaw_labels = [f'偏航Y{j+1}' for j in range(5)]

    v_ten = max(55.0, float(np.percentile(np.abs(q_ten_rl), 99.0)))
    v_yaw = max(12.0, float(np.percentile(np.abs(q_yaw_rl), 99.5)))

    for idx_hm, (title, ten_mat, yaw_mat) in enumerate(heatmap_specs):
        row_ten = 1 + 2 * idx_hm
        row_yaw = row_ten + 1
        ax_t = fig.add_subplot(gs[row_ten, 0])
        im_t = ax_t.imshow(
            ten_mat, aspect='auto', origin='upper', cmap='RdYlBu_r',
            vmin=-v_ten, vmax=v_ten, extent=[float(t[0]), float(t[-1]), 11.5, -0.5],
        )
        for t_b, _, _ in edges_rl:
            ax_t.axvline(t_b, color='#111827', ls='--', lw=1.4)
        ax_t.set_yticks(range(12))
        ax_t.set_yticklabels(ten_labels, fontsize=8.0)
        ax_t.set_xticks([])
        ax_t.set_title(title, loc='left', fontsize=11.4, fontweight='bold', color='#1E293B', pad=5)

        ax_y = fig.add_subplot(gs[row_yaw, 0])
        im_y = ax_y.imshow(
            yaw_mat, aspect='auto', origin='upper', cmap='PiYG',
            vmin=-v_yaw, vmax=v_yaw, extent=[float(t[0]), float(t[-1]), 4.5, -0.5],
        )
        for t_b, _, _ in edges_rl:
            ax_y.axvline(t_b, color='#111827', ls='--', lw=1.4)
        ax_y.set_yticks(range(5))
        ax_y.set_yticklabels(yaw_labels, fontsize=8.0)
        ax_y.set_xticks([])

        if idx_hm == 0:
            cax_t = fig.add_subplot(gs[row_ten, 1])
            cb_t = plt.colorbar(im_t, cax=cax_t)
            cb_t.set_label('绳驱偏置角 (°)', fontsize=9.5)
            cax_y = fig.add_subplot(gs[row_yaw, 1])
            cb_y = plt.colorbar(im_y, cax=cax_y)
            cb_y.set_label('偏航角 (°)', fontsize=9.5)

    # Bottom Row: Synchronized 4-controller speed + RL frequency & amplitude curves
    ax_c = fig.add_subplot(gs[n_rows - 1, 0])
    _shade_zones(ax_c, t, tid_rl, label_top=False)
    vx_rl_cm = rl_traj['vx_fwd'] * 100.0
    vx_fx_cm = fx_traj['vx_fwd'] * 100.0
    freq_rl, amp_rl = _sliding_gait_curves(rl_traj['q_tendon'], t, win_s=3.2)

    lines = []
    l1, = ax_c.plot(t, vx_rl_cm, color='#2563EB', lw=2.3, label='全动力学自适应 RL 速度 (cm/s)')
    lines.append(l1)
    y_min_v = float(np.min(vx_rl_cm))
    y_max_v = float(np.max(vx_rl_cm))
    if nonrl_traj is not None:
        vx_nr_cm = nonrl_traj['vx_fwd'] * 100.0
        l_nr, = ax_c.plot(t, vx_nr_cm, color='#059669', lw=1.85, label='非 RL 规则自适应速度 (cm/s)')
        lines.append(l_nr)
        y_min_v = min(y_min_v, float(np.min(vx_nr_cm)))
        y_max_v = max(y_max_v, float(np.max(vx_nr_cm)))
    if rigid_traj is not None:
        vx_rg_cm = rigid_traj['vx_fwd'] * 100.0
        l_rg, = ax_c.plot(t, vx_rg_cm, color='#F59E0B', lw=1.75, ls=':', label='无地面动力学 RL 速度 (cm/s)')
        lines.append(l_rg)
        y_min_v = min(y_min_v, float(np.min(vx_rg_cm)))
        y_max_v = max(y_max_v, float(np.max(vx_rg_cm)))
    l2, = ax_c.plot(t, vx_fx_cm, color='#64748B', lw=1.7, ls='--', label='固定开环步态速度 (cm/s)')
    lines.append(l2)

    bottom_title = f'({"ABCD"[min(n_hm, 3)]}) 四策略连续推进速度对比及全动力学 RL 步态频幅演化'
    ax_c.set_title(bottom_title, loc='left', fontsize=11.4, fontweight='bold', color='#1E293B', pad=5)
    ax_c.set_ylabel('前向速度 (cm/s)', fontsize=10.5, color='#1E3A8A', fontweight='bold')
    ax_c.set_xlabel('连续穿越时间 (s)', fontsize=11, fontweight='bold')
    ax_c.set_xlim(float(t[0]), float(t[-1]))
    ax_c.set_ylim(min(-4.0, y_min_v - 3.0), y_max_v * 1.38)
    ax_c.grid(True, ls=':', alpha=0.45)

    ax_c2 = ax_c.twinx()
    l3, = ax_c2.plot(t, freq_rl, color='#DC2626', lw=1.9, label='RL 主步态频率 (Hz)')
    l4, = ax_c2.plot(t, amp_rl / 30.0, color='#9333EA', lw=1.7, ls='-.', label='RL 绳驱摆幅 / 30°')
    lines.extend([l3, l4])
    ax_c2.set_ylabel('频率 (Hz) / 归一化摆幅', fontsize=10.0, color='#991B1B', fontweight='bold')
    ax_c2.set_ylim(0.15, max(3.1, float(np.max(amp_rl / 30.0)) * 1.42))

    labels = [ln.get_label() for ln in lines]
    ax_c.legend(lines, labels, loc='upper left', ncol=3, fontsize=8.6, frameon=True, facecolor='white', framealpha=0.90)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_terrain_adaptation_comparison(
    rl_traj: dict[str, np.ndarray],
    summary: dict[str, Any],
    out_path: Path,
) -> None:
    policies: list[tuple[str, str, dict[str, Any], float | None]] = [
        ('全动力学自适应 RL', '#2563EB', summary['rl_pure_4terrain']['per_terrain'], summary.get('rl_traversal_dist_m')),
    ]
    if summary.get('nonrl_adaptive_pure_4terrain'):
        policies.append((
            '非 RL 规则自适应', '#059669',
            summary['nonrl_adaptive_pure_4terrain']['per_terrain'],
            summary.get('nonrl_adaptive_traversal_dist_m'),
        ))
    if summary.get('rigid_rl_pure_4terrain'):
        policies.append((
            '无地面动力学 RL', '#F59E0B',
            summary['rigid_rl_pure_4terrain']['per_terrain'],
            summary.get('rigid_rl_traversal_dist_m'),
        ))
    policies.append((
        '固定开环步态', '#94A3B8',
        summary['fixed_pure_4terrain']['per_terrain'],
        summary.get('fixed_traversal_dist_m'),
    ))

    fig = plt.figure(figsize=(15.8, 10.6), facecolor='#FFFFFF')
    gs = gridspec.GridSpec(
        2, 2, wspace=0.26, hspace=0.33,
        left=0.065, right=0.945, top=0.895, bottom=0.075,
    )
    dur_s = float(summary.get('duration_s', 32.0))
    fig.suptitle(
        f'多地形适应性与动力学消融对比（{dur_s:.0f} s 宽幅连续穿越与本体在线辨识）',
        fontsize=15.0, fontweight='bold', color='#0F172A', y=0.96,
    )

    x = np.arange(len(TERRAIN_ORDER))
    n_pol = len(policies)
    w = min(0.28, 0.78 / max(1, n_pol))

    # (A) Grouped Speed Comparison
    ax1 = fig.add_subplot(gs[0, 0])
    vmax_all = 1.0
    for idx_p, (pname, pcol, pmap, _) in enumerate(policies):
        vals = [float(pmap[k]['vx_cm_s']) for k in TERRAIN_ORDER]
        vmax_all = max(vmax_all, max(vals))
        off = (idx_p - 0.5 * (n_pol - 1)) * w
        bars = ax1.bar(x + off, vals, width=w, color=pcol, label=pname)
        for rect in bars:
            h_v = rect.get_height()
            ax1.text(
                rect.get_x() + rect.get_width() * 0.5, max(0.3, h_v + 0.35),
                f'{h_v:.1f}', ha='center', va='bottom', fontsize=7.6,
                color='#1E293B', fontweight='bold' if idx_p == 0 else 'normal',
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels([TERRAIN_ZH[k] for k in TERRAIN_ORDER], fontsize=10.5)
    ax1.set_ylabel('稳定前向推进速度 (cm/s)', fontsize=10.5, fontweight='bold')
    ax1.set_title('(A) 四类地形稳定速度对比（全动力学 vs 无动力学 vs 非 RL）', fontsize=11.5, fontweight='bold', pad=8)
    ax1.set_ylim(0, vmax_all * 1.28)
    ax1.grid(True, axis='y', ls=':', alpha=0.5)
    ax1.legend(loc='upper left', ncol=2, fontsize=8.4, frameon=True, facecolor='white', framealpha=0.90)

    # (B) Grouped Cost of Transport (CoT) + Total Traversal Distance Summary
    ax2_bar = fig.add_subplot(gs[0, 1])
    cot_cap = 12.0
    cot_max = 1.0
    dist_parts = []
    for idx_p, (pname, pcol, pmap, dist_m) in enumerate(policies):
        raw_cots = [float(pmap[k]['cot']) for k in TERRAIN_ORDER]
        disp_cots = [min(c, cot_cap) for c in raw_cots]
        cot_max = max(cot_max, max(disp_cots))
        off = (idx_p - 0.5 * (n_pol - 1)) * w
        bars = ax2_bar.bar(x + off, disp_cots, width=w, color=pcol, label=pname)
        for rect, raw_c in zip(bars, raw_cots):
            h_v = rect.get_height()
            lbl_c = f'{raw_c:.1f}' if raw_c >= 10.0 else f'{raw_c:.2f}'
            ax2_bar.text(
                rect.get_x() + rect.get_width() * 0.5, h_v + 0.15,
                lbl_c, ha='center', va='bottom', fontsize=7.4,
                color='#1E293B', fontweight='bold' if idx_p == 0 else 'normal',
            )
        if dist_m is not None:
            short_names = {
                '全动力学自适应 RL': '全动力学 RL',
                '非 RL 规则自适应': '非 RL 自适应',
                '无地面动力学 RL': '无动力学 RL',
                '固定开环步态': '固定开环',
            }
            dist_parts.append(f'{short_names.get(pname, pname)} {dist_m:.2f}m')
    ax2_bar.set_xticks(x)
    ax2_bar.set_xticklabels([TERRAIN_ZH[k] for k in TERRAIN_ORDER], fontsize=10.5)
    ax2_bar.set_ylabel('单位搬运能耗 CoT（越低越省能）', fontsize=10.5, fontweight='bold')
    ax2_bar.set_title('(B) 四类地形单位搬运能耗与连续穿越总里程', fontsize=11.5, fontweight='bold', pad=8)
    ax2_bar.set_ylim(0, cot_max * 1.32)
    ax2_bar.grid(True, axis='y', ls=':', alpha=0.5)
    if dist_parts:
        ax2_bar.text(
            0.50, 0.96, f'{dur_s:.0f}s 总里程：' + ' | '.join(dist_parts),
            transform=ax2_bar.transAxes, ha='center', va='top', fontsize=8.6,
            fontweight='bold', color='#0F172A',
            bbox=dict(boxstyle='round,pad=0.3', fc='#F8FAFC', ec='#CBD5E1', alpha=0.92),
        )

    # (C) Online Proprioceptive Terrain Drag & Slip Estimation Tracking
    ax2 = fig.add_subplot(gs[1, 0])
    t = rl_traj['t']
    tid = rl_traj['terrain_id']
    _shade_zones(ax2, t, tid, label_top=True)
    ep = rl_traj['est_pred']
    et = rl_traj['est_target']
    drag_true = et[:, 5] * 0.30
    drag_pred = ep[:, 5] * 0.30
    slip_true = et[:, 6] * 120.0
    slip_pred = ep[:, 6] * 120.0

    ax2.plot(t, drag_true, color='#0F172A', lw=2.0, ls='--', label='真实地面滚阻系数')
    ax2.plot(t, drag_pred, color='#DC2626', lw=2.2, label='本体网络在线估计阻力')
    ax2.set_ylabel('等效滚阻系数 C_rr', fontsize=10.5, color='#991B1B', fontweight='bold')
    ax2.set_xlabel('连续穿越时间 (s)', fontsize=10.5, fontweight='bold')
    ax2.set_xlim(float(t[0]), float(t[-1]))
    ax2.set_ylim(0.0, 0.42)
    ax2.grid(True, ls=':', alpha=0.45)

    ax2r = ax2.twinx()
    ax2r.plot(t, slip_true, color='#0284C7', lw=1.4, ls=':', alpha=0.85, label='真实滑移率 (%)')
    ax2r.plot(t, slip_pred, color='#059669', lw=1.7, alpha=0.88, label='在线估计滑移 (%)')
    ax2r.set_ylabel('轮地滑移指标 (%)', fontsize=10.0, color='#065F46')
    ax2r.set_ylim(0.0, max(35.0, float(np.percentile(slip_true, 98)) * 1.65))

    ax2.set_title('(C) 零外部标签纯本体在线地形阻力与滑移辨识', fontsize=11.5, fontweight='bold', pad=8)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(
        h1 + h2, l1 + l2, loc='upper left', bbox_to_anchor=(0.01, 0.865),
        ncol=2, fontsize=8.0, frameon=True, facecolor='white', framealpha=0.90,
    )

    # (D) 2D PCA Latent Trajectory Colored by Active Terrain
    ax3 = fig.add_subplot(gs[1, 1])
    Z = rl_traj['latent_z'].astype(np.float64)
    Zc = Z - Z.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Zc, full_matrices=False)
    Z2 = Zc @ vt[:2].T
    ax3.plot(Z2[:, 0], Z2[:, 1], color='#94A3B8', lw=1.0, alpha=0.55, zorder=1)
    for zi, zkey in enumerate(TERRAIN_ORDER):
        m = tid == zi
        if np.any(m):
            ax3.scatter(Z2[m, 0], Z2[m, 1], s=18, color=TERRAIN_COLORS[zkey], alpha=0.78, label=TERRAIN_ZH[zkey], zorder=2)
            cen = Z2[m].mean(axis=0)
            ax3.scatter([cen[0]], [cen[1]], s=120, color=TERRAIN_COLORS[zkey], edgecolor='#111827', lw=1.5, marker='*', zorder=4)
    ax3.set_xlabel('地形隐空间主成分 PC1', fontsize=10.5, fontweight='bold')
    ax3.set_ylabel('地形隐空间主成分 PC2', fontsize=10.5, fontweight='bold')
    ax3.set_title('(D) 本体隐状态流形自然聚簇与切换轨迹', fontsize=11.5, fontweight='bold', pad=8)
    ax3.grid(True, ls=':', alpha=0.45)
    ax3.legend(loc='best', fontsize=9.0, frameon=True, facecolor='white', framealpha=0.90)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_all_plots(traj_dir: Path, copy_artifact_dir: Path | None = ARTIFACT_DIR) -> dict[str, Path]:
    _configure_cjk_matplotlib()
    rl_traj = dict(np.load(traj_dir / 'v2_rl_traversal_traj.npz'))
    fx_traj = dict(np.load(traj_dir / 'v2_fixed_traversal_traj.npz'))
    nonrl_p = traj_dir / 'v2_nonrl_adaptive_traversal_traj.npz'
    rigid_p = traj_dir / 'v2_rigid_rl_traversal_traj.npz'
    nonrl_traj = dict(np.load(nonrl_p)) if nonrl_p.is_file() else None
    rigid_traj = dict(np.load(rigid_p)) if rigid_p.is_file() else None
    summary = json.loads((traj_dir / 'v2_rl_adaptation_summary.json').read_text(encoding='utf-8'))

    p_hm = traj_dir / 'fig_rl_joint_heatmaps.png'
    p_cmp = traj_dir / 'fig_rl_terrain_adaptation_comparison.png'
    p_sync = traj_dir / 'fig_video_synced_cot_activation.png'
    p_csv = traj_dir / 'video_synced_waveforms_30fps.csv'
    plot_joint_heatmaps(rl_traj, fx_traj, p_hm, nonrl_traj=nonrl_traj, rigid_traj=rigid_traj)
    plot_terrain_adaptation_comparison(rl_traj, summary, p_cmp)
    plot_video_synced_cot_activation(rl_traj, fx_traj, p_sync, nonrl_traj=nonrl_traj, rigid_traj=rigid_traj)
    export_video_synced_csv(rl_traj, fx_traj, p_csv, nonrl_traj=nonrl_traj, rigid_traj=rigid_traj)

    if copy_artifact_dir is not None:
        copy_artifact_dir.mkdir(parents=True, exist_ok=True)
        for src in (p_hm, p_cmp, p_sync, p_csv):
            if src.is_file():
                shutil.copy2(src, copy_artifact_dir / src.name)
    print(f'[Plots Saved] -> {p_hm}, {p_cmp}, {p_sync}, {p_csv}', flush=True)
    return {'heatmaps': p_hm, 'comparison': p_cmp, 'video_synced': p_sync, 'synced_csv': p_csv}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--traj-dir', type=str, default='runs/demos/rl_multiterrain')
    ap.add_argument('--no-copy-artifact', action='store_true')
    args = ap.parse_args()
    generate_all_plots(
        Path(args.traj_dir),
        copy_artifact_dir=None if args.no_copy_artifact else ARTIFACT_DIR,
    )


if __name__ == '__main__':
    main()
