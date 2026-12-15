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
import json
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
    r'C:\Users\99563\.gemini\antigravity\brain\af2331aa-fed3-417b-91eb-a819ea61cc1e'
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


def plot_joint_heatmaps(
    rl_traj: dict[str, np.ndarray],
    fx_traj: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    t = rl_traj['t']
    tid_rl = rl_traj['terrain_id']
    edges_rl = _find_transition_times(t, tid_rl)

    q_ten_rl = rl_traj['q_tendon'].T - 90.0  # [12, T] offset from neutral 90 deg
    q_yaw_rl = rl_traj['q_yaw'].T            # [5, T] deg
    q_ten_fx = fx_traj['q_tendon'].T - 90.0
    q_yaw_fx = fx_traj['q_yaw'].T

    fig = plt.figure(figsize=(15.5, 11.2), facecolor='#FFFFFF')
    gs = gridspec.GridSpec(
        6, 2,
        height_ratios=[0.32, 1.0, 0.44, 1.0, 0.44, 1.15],
        width_ratios=[1.0, 0.022],
        hspace=0.22,
        wspace=0.02,
        left=0.075, right=0.92, top=0.92, bottom=0.06,
    )

    fig.suptitle(
        '六节刚柔耦合机器人连续穿越四类地形：17自由度关节时空热力图与自适应步态对比',
        fontsize=15.5, fontweight='bold', color='#0F172A', y=0.975,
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

    def _draw_panel(row_ten: int, row_yaw: int, ten_mat: np.ndarray, yaw_mat: np.ndarray, title: str, show_cb: bool) -> None:
        ax_t = fig.add_subplot(gs[row_ten, 0])
        im_t = ax_t.imshow(
            ten_mat, aspect='auto', origin='upper', cmap='RdYlBu_r',
            vmin=-v_ten, vmax=v_ten, extent=[float(t[0]), float(t[-1]), 11.5, -0.5],
        )
        for t_b, _, _ in edges_rl:
            ax_t.axvline(t_b, color='#111827', ls='--', lw=1.4)
        ax_t.set_yticks(range(12))
        ax_t.set_yticklabels(ten_labels, fontsize=8.2)
        ax_t.set_xticks([])
        ax_t.set_title(title, loc='left', fontsize=11.8, fontweight='bold', color='#1E293B', pad=5)

        ax_y = fig.add_subplot(gs[row_yaw, 0])
        im_y = ax_y.imshow(
            yaw_mat, aspect='auto', origin='upper', cmap='PiYG',
            vmin=-v_yaw, vmax=v_yaw, extent=[float(t[0]), float(t[-1]), 4.5, -0.5],
        )
        for t_b, _, _ in edges_rl:
            ax_y.axvline(t_b, color='#111827', ls='--', lw=1.4)
        ax_y.set_yticks(range(5))
        ax_y.set_yticklabels(yaw_labels, fontsize=8.2)
        ax_y.set_xticks([])

        if show_cb:
            cax_t = fig.add_subplot(gs[row_ten, 1])
            cb_t = plt.colorbar(im_t, cax=cax_t)
            cb_t.set_label('绳驱偏置角 (°)', fontsize=9.5)
            cax_y = fig.add_subplot(gs[row_yaw, 1])
            cb_y = plt.colorbar(im_y, cax=cax_y)
            cb_y.set_label('偏航角 (°)', fontsize=9.5)

    _draw_panel(1, 2, q_ten_rl, q_yaw_rl, '(A) 纯本体强化学习自适应策略（跨地形自动切换频率、波幅与节间偏航协同）', True)
    _draw_panel(3, 4, q_ten_fx, q_yaw_fx, '(B) 固定开环行波步态基准（无感知自适应，全地形保持恒定节律波纹）', False)

    # Row 5: Synchronized speed + frequency + amplitude curves
    ax_c = fig.add_subplot(gs[5, 0])
    _shade_zones(ax_c, t, tid_rl, label_top=False)
    vx_rl_cm = rl_traj['vx_fwd'] * 100.0
    vx_fx_cm = fx_traj['vx_fwd'] * 100.0
    freq_rl, amp_rl = _sliding_gait_curves(rl_traj['q_tendon'], t, win_s=3.2)

    l1, = ax_c.plot(t, vx_rl_cm, color='#2563EB', lw=2.3, label='RL 前向速度 (cm/s)')
    l2, = ax_c.plot(t, vx_fx_cm, color='#64748B', lw=1.8, ls='--', label='固定步态速度 (cm/s)')
    ax_c.set_ylabel('前向速度 (cm/s)', fontsize=10.5, color='#1E3A8A', fontweight='bold')
    ax_c.set_xlabel('连续穿越时间 (s)', fontsize=11, fontweight='bold')
    ax_c.set_xlim(float(t[0]), float(t[-1]))
    ax_c.set_ylim(min(-4.0, float(np.min(vx_rl_cm)) - 3.0), float(np.max(vx_rl_cm)) * 1.24)
    ax_c.grid(True, ls=':', alpha=0.45)

    ax_c2 = ax_c.twinx()
    l3, = ax_c2.plot(t, freq_rl, color='#DC2626', lw=2.0, label='RL 主步态频率 (Hz)')
    l4, = ax_c2.plot(t, amp_rl / 30.0, color='#D97706', lw=1.8, ls='-.', label='RL 绳驱摆幅 / 30°')
    ax_c2.set_ylabel('频率 (Hz) / 归一化摆幅', fontsize=10.2, color='#991B1B', fontweight='bold')
    ax_c2.set_ylim(0.15, max(2.8, float(np.max(amp_rl / 30.0)) * 1.30))

    lines = [l1, l2, l3, l4]
    labels = [ln.get_label() for ln in lines]
    ax_c.legend(lines, labels, loc='upper left', ncol=4, fontsize=9.0, frameon=True, facecolor='white', framealpha=0.88)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_terrain_adaptation_comparison(
    rl_traj: dict[str, np.ndarray],
    summary: dict[str, Any],
    out_path: Path,
) -> None:
    rl_4t = summary['rl_pure_4terrain']['per_terrain']
    fx_4t = summary['fixed_pure_4terrain']['per_terrain']

    fig = plt.figure(figsize=(16.0, 5.8), facecolor='#FFFFFF')
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.25, 1.0], wspace=0.28, left=0.055, right=0.97, top=0.84, bottom=0.14)
    fig.suptitle(
        '多地形适应性验证：RL 效能提升、在线本体地形辨识与隐状态表征聚类',
        fontsize=14.5, fontweight='bold', color='#0F172A', y=0.955,
    )

    # 1. Grouped Speed + Slip Comparison
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(TERRAIN_ORDER))
    w = 0.34
    v_rl = [rl_4t[k]['vx_cm_s'] for k in TERRAIN_ORDER]
    v_fx = [fx_4t[k]['vx_cm_s'] for k in TERRAIN_ORDER]
    b1 = ax1.bar(x - 0.5 * w, v_rl, width=w, color='#2563EB', label='自适应 RL 策略')
    b2 = ax1.bar(x + 0.5 * w, v_fx, width=w, color='#94A3B8', label='固定开环步态')
    for rect in b1:
        ax1.text(rect.get_x() + rect.get_width() * 0.5, rect.get_height() + 0.35, f'{rect.get_height():.1f}', ha='center', va='bottom', fontsize=8.5, color='#1E40AF', fontweight='bold')
    for rect in b2:
        ax1.text(rect.get_x() + rect.get_width() * 0.5, rect.get_height() + 0.35, f'{rect.get_height():.1f}', ha='center', va='bottom', fontsize=8.5, color='#475569')
    ax1.set_xticks(x)
    ax1.set_xticklabels([TERRAIN_ZH[k] for k in TERRAIN_ORDER], fontsize=10)
    ax1.set_ylabel('稳定前向推进速度 (cm/s)', fontsize=10.5, fontweight='bold')
    ax1.set_title('(A) 四类地形稳定速度对比', fontsize=11.5, fontweight='bold', pad=8)
    ax1.set_ylim(0, max(max(v_rl), max(v_fx)) * 1.22)
    ax1.grid(True, axis='y', ls=':', alpha=0.5)
    ax1.legend(loc='upper left', fontsize=9)

    # 2. Online Proprioceptive Terrain Drag & Slip Estimation Tracking
    ax2 = fig.add_subplot(gs[0, 1])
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
    ax2.set_ylim(0.0, 0.34)
    ax2.grid(True, ls=':', alpha=0.45)

    ax2r = ax2.twinx()
    ax2r.plot(t, slip_true, color='#0284C7', lw=1.4, ls=':', alpha=0.85, label='真实滑移率 (%)')
    ax2r.plot(t, slip_pred, color='#059669', lw=1.7, alpha=0.88, label='在线估计滑移 (%)')
    ax2r.set_ylabel('轮地滑移指标 (%)', fontsize=10.0, color='#065F46')
    ax2r.set_ylim(0.0, max(35.0, float(np.percentile(slip_true, 98)) * 1.4))

    ax2.set_title('(B) 零外部标签纯本体在线地形辨识', fontsize=11.5, fontweight='bold', pad=8)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc='lower left', ncol=2, fontsize=8.0, frameon=True, facecolor='white', framealpha=0.88)

    # 3. 2D PCA Latent Trajectory Colored by Active Terrain
    ax3 = fig.add_subplot(gs[0, 2])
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
            ax3.scatter([cen[0]], [cen[1]], s=110, color=TERRAIN_COLORS[zkey], edgecolor='#111827', lw=1.5, marker='*', zorder=4)
    ax3.set_xlabel('地形隐空间主成分 PC1', fontsize=10.5, fontweight='bold')
    ax3.set_ylabel('地形隐空间主成分 PC2', fontsize=10.5, fontweight='bold')
    ax3.set_title('(C) 本体隐状态流形自然聚簇与切换轨迹', fontsize=11.5, fontweight='bold', pad=8)
    ax3.grid(True, ls=':', alpha=0.45)
    ax3.legend(loc='best', fontsize=8.8, frameon=True, facecolor='white', framealpha=0.90)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_all_plots(traj_dir: Path, copy_artifact_dir: Path | None = ARTIFACT_DIR) -> dict[str, Path]:
    _configure_cjk_matplotlib()
    rl_traj = dict(np.load(traj_dir / 'v2_rl_traversal_traj.npz'))
    fx_traj = dict(np.load(traj_dir / 'v2_fixed_traversal_traj.npz'))
    summary = json.loads((traj_dir / 'v2_rl_adaptation_summary.json').read_text(encoding='utf-8'))

    p_hm = traj_dir / 'fig_rl_joint_heatmaps.png'
    p_cmp = traj_dir / 'fig_rl_terrain_adaptation_comparison.png'
    plot_joint_heatmaps(rl_traj, fx_traj, p_hm)
    plot_terrain_adaptation_comparison(rl_traj, summary, p_cmp)

    if copy_artifact_dir is not None:
        copy_artifact_dir.mkdir(parents=True, exist_ok=True)
        for src in (p_hm, p_cmp):
            if src.is_file():
                shutil.copy2(src, copy_artifact_dir / src.name)
    print(f'[Plots Saved] -> {p_hm} & {p_cmp}', flush=True)
    return {'heatmaps': p_hm, 'comparison': p_cmp}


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
