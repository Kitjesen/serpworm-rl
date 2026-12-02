#!/usr/bin/env python3
"""Generate publication-grade 4-panel Morandi-pastel 300 DPI evaluation figure for FlexWM 1.0 s prediction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor('#FFFFFF')
    ax.grid(True, color='#E6EBF1', linewidth=0.8, linestyle='-', zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#CBD5E1')
    ax.spines['bottom'].set_color('#CBD5E1')
    ax.tick_params(colors='#334155', labelsize=9.5)


def plot_flexwm_1s(bench_dir: Path, out_png: Path) -> None:
    summary = json.loads((bench_dir / 'flexwm_1s_summary.json').read_text(encoding='utf-8'))
    npz = np.load(bench_dir / 'flexwm_1s_showcase.npz', allow_pickle=True)

    rows = summary['held_out_per_horizon']
    t_h = np.array([r['horizon_s'] for r in rows], dtype=np.float64)
    ol_vx = np.array([r['ol_vx_mae_mm_s'] for r in rows], dtype=np.float64)
    cl_vx = np.array([r['cl_vx_mae_mm_s'] for r in rows], dtype=np.float64)
    pers_vx = np.array([r['persist_vx_mae_mm_s'] for r in rows], dtype=np.float64)
    cmd_vx = np.array([r['cmd_vx_mae_mm_s'] for r in rows], dtype=np.float64)

    ol_r2 = np.array([r['ol_vx_r2'] for r in rows], dtype=np.float64)
    cl_r2 = np.array([r['cl_vx_r2'] for r in rows], dtype=np.float64)
    cos_z = np.array([r['ol_latent_cos'] for r in rows], dtype=np.float64)
    ol_wf = np.array([r['ol_wall_force_mae_n'] for r in rows], dtype=np.float64)
    cl_wf = np.array([r['cl_wall_force_mae_n'] for r in rows], dtype=np.float64)
    pers_wf = np.array([r['persist_wall_force_mae_n'] for r in rows], dtype=np.float64)

    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # Morandi pastel scientific palette
    c_ol = '#3E7B73'      # Muted deep sage
    c_cl = '#4C729B'      # Muted slate blue
    c_cmd = '#C79652'     # Warm muted ochre
    c_pers = '#B86B5E'    # Muted terracotta
    c_plum = '#7F6A93'    # Muted plum
    c_ink = '#1E293B'     # Deep slate ink
    c_fan = '#5B8FB9'     # Soft steel blue fan
    c_fan_w = '#C97B63'   # Soft clay fan

    fig = plt.figure(figsize=(14.8, 10.0), dpi=300, facecolor='#F8FAFC')
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.22, left=0.065, right=0.955, top=0.855, bottom=0.072)

    lat = summary['cpu_latency_1thread']
    params_k = summary['param_summary']['deploy_params'] / 1000.0
    fig.suptitle(
        "FlexWM 本体世界模型未来 1.0 s 预测实测（40 钢片全物理 Held-out 验证）",
        fontsize=15.5, fontweight='bold', color=c_ink, y=0.965,
    )
    fig.text(
        0.5, 0.920,
        f"无视觉/无力传感纯本体输入 · 可部署参数 {params_k:.1f}K · 单线程 CPU 推理 {lat['flexwm_deploy_kp2']['p50_ms']:.2f} ms (部署) / {lat['flexwm_imagine_1s_cl']['p50_ms']:.2f} ms (1.0 s 全闭环推演)",
        ha='center', fontsize=10.2, color='#475569',
    )

    # ------------------------------------------------------------------
    # Panel A: Forward velocity prediction MAE vs horizon (0.1s .. 1.0s)
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax1)
    ax1.plot(t_h, pers_vx, marker='s', markersize=5.0, lw=2.0, ls='--', color=c_pers, label='零阶保持基线（当前值外推）', zorder=3)
    ax1.plot(t_h, cmd_vx, marker='^', markersize=5.0, lw=2.0, ls=':', color=c_cmd, label='指令基线（假设完美跟踪）', zorder=3)
    ax1.plot(t_h, cl_vx, marker='o', markersize=5.5, lw=2.5, color=c_cl, label='FlexWM 闭环自想象（零未来动作/观测）', zorder=4)
    ax1.plot(t_h, ol_vx, marker='D', markersize=5.2, lw=2.6, color=c_ol, label='FlexWM 开环推演（给定候选动作序列）', zorder=5)
    ax1.fill_between(t_h, ol_vx, cl_vx, color='#A8C5D6', alpha=0.22, zorder=2)

    for idx_pt in (0, 4, len(t_h) - 1):
        ax1.annotate(f'{ol_vx[idx_pt]:.1f}', (t_h[idx_pt], ol_vx[idx_pt]), textcoords='offset points',
                     xytext=(0, -14), ha='center', fontsize=8.8, fontweight='bold', color=c_ol)
        ax1.annotate(f'{cl_vx[idx_pt]:.1f}', (t_h[idx_pt], cl_vx[idx_pt]), textcoords='offset points',
                     xytext=(0, 7), ha='center', fontsize=8.8, fontweight='bold', color=c_cl)
    ax1.annotate(f'{pers_vx[-1]:.1f}', (t_h[-1], pers_vx[-1]), textcoords='offset points',
                 xytext=(-6, 6), ha='right', fontsize=8.6, color=c_pers)

    ax1.set_title('A. 未来 0.1 s → 1.0 s 前向速度预测误差（MAE）', fontsize=11.8, fontweight='bold', color=c_ink, pad=10)
    ax1.set_xlabel('未来预测步长（秒）', fontsize=10.2, color='#334155')
    ax1.set_ylabel('前向速度 MAE（mm/s）', fontsize=10.2, color='#334155')
    ax1.set_xticks(t_h)
    ax1.set_ylim(0, max(float(pers_vx.max()), float(cmd_vx.max())) * 1.18)
    ax1.legend(loc='upper left', frameon=True, facecolor='#FFFFFF', edgecolor='#E2E8F0', fontsize=8.5)

    # ------------------------------------------------------------------
    # Panel B: R², Latent Cosine Alignment, & Wall Contact Force MAE
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2)
    l1, = ax2.plot(t_h, cos_z, marker='o', markersize=5.0, lw=2.3, color=c_plum, label='潜空间余弦对齐 Cos(z_pred, z_EMA)')
    l2, = ax2.plot(t_h, ol_r2, marker='D', markersize=5.0, lw=2.4, color=c_ol, label='开环速度 R²')
    l3, = ax2.plot(t_h, cl_r2, marker='o', markersize=5.0, lw=2.3, color=c_cl, label='闭环自想象速度 R²')
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel('对齐度 Cos / 解释方差 R²', fontsize=10.2, color='#334155')
    ax2.set_xlabel('未来预测步长（秒）', fontsize=10.2, color='#334155')
    ax2.set_xticks(t_h)

    ax2_r = ax2.twinx()
    ax2_r.spines['top'].set_visible(False)
    ax2_r.spines['right'].set_color('#CBD5E1')
    ax2_r.tick_params(colors=c_pers, labelsize=9.2)
    l4, = ax2_r.plot(t_h, ol_wf, marker='^', markersize=4.8, lw=1.9, ls='--', color='#D48B59', label='开环管壁接触力 MAE (N)')
    l5, = ax2_r.plot(t_h, pers_wf, marker='x', markersize=5.0, lw=1.6, ls=':', color=c_pers, label='保持基线接触力 MAE (N)')
    ax2_r.set_ylabel('管壁接触力 MAE（N，右轴）', fontsize=10.0, color=c_pers)
    ax2_r.set_ylim(0.0, max(float(pers_wf.max()), float(cl_wf.max())) * 1.45)

    ax2.annotate(f'Cos={cos_z[-1]:.3f}', (t_h[-1], cos_z[-1]), textcoords='offset points',
                 xytext=(-6, 6), ha='right', fontsize=8.6, fontweight='bold', color=c_plum)
    ax2.annotate(f'R²={ol_r2[-1]:.2f}', (t_h[-1], ol_r2[-1]), textcoords='offset points',
                 xytext=(-4, -14), ha='right', fontsize=8.6, fontweight='bold', color=c_ol)
    ax2.annotate(f'R²={cl_r2[-1]:.2f}', (t_h[-1], cl_r2[-1]), textcoords='offset points',
                 xytext=(-4, -14), ha='right', fontsize=8.6, fontweight='bold', color=c_cl)

    lines = [l1, l2, l3, l4, l5]
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc='lower left', frameon=True, facecolor='#FFFFFF', edgecolor='#E2E8F0', fontsize=8.1, ncol=2)
    ax2.set_title('B. 1.0 s 潜空间稳定性、速度 R² 与管壁接触力预测', fontsize=11.8, fontweight='bold', color=c_ink, pad=10)

    # ------------------------------------------------------------------
    # Panel C: Real Trajectory vs 1.0 s Imagined Fans — Dynamic Step Track
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[1, 0])
    _style_ax(ax3)
    gt_est = npz['gt_est']          # [T, 4, 7]
    gt_risk = npz['gt_risk']        # [T, 4, 3]
    gt_cmd = npz['gt_cmd']          # [T, 4, 3]
    launch_steps = npz['launch_steps']
    ol_fans_est = npz['ol_fans_est']
    cl_fans_est = npz['cl_fans_est']
    cl_fans_risk = npz['cl_fans_risk']
    ol_fans_risk = npz['ol_fans_risk']
    vx_scale = float(npz['vx_scale_mm_s'])
    t_all = np.arange(gt_est.shape[0]) * 0.1

    sc = 0  # open_dynamic_step
    gt_vx_sc = gt_est[:, sc, 0] * vx_scale
    cmd_vx_sc = gt_cmd[:, sc, 0] * vx_scale
    ax3.plot(t_all, cmd_vx_sc, lw=1.4, ls='--', color=c_cmd, alpha=0.85, label='目标速度指令')
    ax3.plot(t_all, gt_vx_sc, lw=2.3, color=c_ink, label='真实物理前向速度', zorder=4)

    for li, t_idx in enumerate(launch_steps):
        if t_idx < 15 or t_idx > 145:
            continue
        ts_fan = (t_idx + np.arange(0, cl_fans_est.shape[2] + 1)) * 0.1
        # Anchor at t_idx true state so fan growth over 1.0 s is crystal clear
        cl_seg = np.concatenate([[gt_vx_sc[t_idx]], cl_fans_est[li, sc, :, 0] * vx_scale])
        ol_seg = np.concatenate([[gt_vx_sc[t_idx]], ol_fans_est[li, sc, :, 0] * vx_scale])
        ax3.plot(ts_fan, cl_seg, lw=1.7, color=c_fan, alpha=0.82,
                 label='FlexWM 1.0 s 闭环预测扇面' if li == 0 else None, zorder=3)
        ax3.scatter(ts_fan[-1], cl_seg[-1], s=18, color=c_fan, edgecolors='#FFFFFF', linewidths=0.5, zorder=5)
        ax3.plot(ts_fan, ol_seg, lw=1.2, ls=':', color=c_ol, alpha=0.75,
                 label='FlexWM 1.0 s 开环预测扇面' if li == 0 else None, zorder=3)

    ax3.axvline(3.5, color='#94A3B8', ls=':', lw=1.0)
    ax3.axvline(7.5, color='#94A3B8', ls=':', lw=1.0)
    ax3.axvline(11.5, color='#94A3B8', ls=':', lw=1.0)
    ax3.text(1.75, 178, '直行 75', ha='center', fontsize=8.3, color='#64748B')
    ax3.text(5.5, 178, '加速 150', ha='center', fontsize=8.3, color='#64748B')
    ax3.text(9.5, 178, '左转 +0.20', ha='center', fontsize=8.3, color='#64748B')
    ax3.text(13.6, 178, '右转 -0.20', ha='center', fontsize=8.3, color='#64748B')

    ax3.set_title('C. 实测轨迹对比：动态变速与左右转向（每 1 s 发射 1.0 s 预测扇面）', fontsize=11.5, fontweight='bold', color=c_ink, pad=10)
    ax3.set_xlabel('仿真时间（秒）', fontsize=10.2, color='#334155')
    ax3.set_ylabel('前向速度 vx（mm/s）', fontsize=10.2, color='#334155')
    ax3.set_xlim(1.0, 15.8)
    ax3.set_ylim(20, 192)
    ax3.legend(loc='lower right', frameon=True, facecolor='#FFFFFF', edgecolor='#E2E8F0', fontsize=8.3, ncol=2)

    # ------------------------------------------------------------------
    # Panel D: Real Pipe Wall Contact Surge Anticipation (Bend90 / L-Duct)
    # ------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 1])
    _style_ax(ax4)
    # Pick whichever pipe track (1: bend90_pipe or 2: right_angle_L_duct) has richer wall force dynamics
    wf1 = gt_risk[:, 1, 0] * 4.0
    wf2 = gt_risk[:, 2, 0] * 4.0
    sc_p = 1 if float(wf1.max()) >= float(wf2.max()) else 2
    pipe_title_tag = '90° 弯管' if sc_p == 1 else '直角 L 管'
    gt_wf_p = gt_risk[:, sc_p, 0] * 4.0
    gt_vx_p = gt_est[:, sc_p, 0] * vx_scale

    ax4.fill_between(t_all, 0, gt_wf_p, color='#E2B8A8', alpha=0.25, zorder=1)
    ax4.plot(t_all, gt_wf_p, lw=2.3, color=c_ink, label=f'真实管壁接触力（{pipe_title_tag}）', zorder=4)
    for li, t_idx in enumerate(launch_steps):
        if t_idx < 15 or t_idx > 145:
            continue
        ts_fan = (t_idx + np.arange(0, cl_fans_risk.shape[2] + 1)) * 0.1
        cl_wseg = np.concatenate([[gt_wf_p[t_idx]], cl_fans_risk[li, sc_p, :, 0] * 4.0])
        ol_wseg = np.concatenate([[gt_wf_p[t_idx]], ol_fans_risk[li, sc_p, :, 0] * 4.0])
        ax4.plot(ts_fan, cl_wseg, lw=1.7, color=c_fan_w, alpha=0.85,
                 label='FlexWM 1.0 s 闭环风险预测' if li == 0 else None, zorder=3)
        ax4.scatter(ts_fan[-1], cl_wseg[-1], s=18, color=c_fan_w, edgecolors='#FFFFFF', linewidths=0.5, zorder=5)
        ax4.plot(ts_fan, ol_wseg, lw=1.2, ls=':', color=c_ol, alpha=0.78,
                 label='FlexWM 1.0 s 开环风险预测' if li == 0 else None, zorder=3)

    ax4.set_title(f'D. 零视觉入管预警：{pipe_title_tag} 未来 1.0 s 管壁挤压风险预测', fontsize=11.5, fontweight='bold', color=c_ink, pad=10)
    ax4.set_xlabel('仿真时间（秒）', fontsize=10.2, color='#334155')
    ax4.set_ylabel('等效管壁接触力（N）', fontsize=10.2, color='#334155')
    ax4.set_xlim(1.0, 15.8)
    ax4.set_ylim(-0.08, max(2.2, float(gt_wf_p.max()) * 1.25))
    ax4.legend(loc='upper left', frameon=True, facecolor='#FFFFFF', edgecolor='#E2E8F0', fontsize=8.4)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f'Saved FlexWM 1.0s figure to {out_png}')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--bench-dir', type=Path, default=Path('runs/flexwm_1s_bench'))
    p.add_argument('--out', type=Path, default=Path('runs/flexwm_1s_bench/flexwm_1s_prediction_eval.png'))
    args = p.parse_args()
    plot_flexwm_1s(args.bench_dir, args.out)


if __name__ == '__main__':
    main()
