"""Build auditorium-grade 32.0 s synchronized Slide 5 demo video (960x880 @ 30 fps).

Pairs the clean 960x540 simulation video:
  runs/demos/rl_multiterrain/multiterrain_rl_traversal_32s.mp4
with an animated 960x340 real-time telemetry waveform console driven 1:1 by:
  runs/demos/rl_multiterrain/video_synced_waveforms_30fps.csv

Outputs (strictly inside runs/advisor_keynote_2026/):
  - s5_synced_demo_32s.mp4      (960x880, 960 frames @ 30 fps, H.264 yuv420p)
  - s5_synced_poster.png        (frame 564, t = 18.8 s, crossing into 3D gravel)
  - s5_sync_check_t03.png       (frame 89,  t = 3.0 s, dry sand)
  - s5_sync_check_t12.png       (frame 359, t = 12.0 s, wet clay)
  - s5_sync_check_t22.png       (frame 659, t = 22.0 s, discrete gravel)
  - s5_sync_check_t30.png       (frame 899, t = 30.0 s, elastic grass)
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_MP4 = REPO_ROOT / "runs" / "demos" / "rl_multiterrain" / "multiterrain_rl_traversal_32s.mp4"
SRC_CSV = REPO_ROOT / "runs" / "demos" / "rl_multiterrain" / "video_synced_waveforms_30fps.csv"
OUT_DIR = REPO_ROOT / "runs" / "advisor_keynote_2026"

OUT_MP4 = OUT_DIR / "s5_synced_demo_32s.mp4"
OUT_POSTER = OUT_DIR / "s5_synced_poster.png"
SPOT_CHECKS: dict[int, Path] = {
    89: OUT_DIR / "s5_sync_check_t03.png",
    359: OUT_DIR / "s5_sync_check_t12.png",
    659: OUT_DIR / "s5_sync_check_t22.png",
    899: OUT_DIR / "s5_sync_check_t30.png",
}

VID_W, VID_H = 960, 540
PANEL_W, PANEL_H = 960, 340
TOTAL_W, TOTAL_H = 960, 880
PLOT_Y_OFFSET = 68
PLOT_H = PANEL_H - PLOT_Y_OFFSET  # 272 px
FPS = 30
EXPECTED_FRAMES = 960

# Theme palette (matching mentor PPT #002060 Navy & #178FA1 Teal)
HEX_NAVY = "#002060"
HEX_TEAL = "#178FA1"
HEX_TEAL_DARK = "#0D7A8C"
HEX_AMBER = "#D97706"
HEX_CRIMSON = "#B8322E"
HEX_PURPLE = "#6D28D9"
HEX_GRAY = "#64748B"
HEX_SLATE = "#1E293B"
HEX_BORDER = "#CBD5E1"

RGB_NAVY = (0, 32, 96)
RGB_TEAL = (23, 143, 161)
RGB_TEAL_DARK = (13, 122, 140)
RGB_AMBER = (217, 119, 6)
RGB_CRIMSON = (184, 50, 46)
RGB_PURPLE = (109, 40, 217)
RGB_GRAY = (100, 116, 139)
RGB_WHITE = (255, 255, 255)

TERRAIN_SPECS = [
    (0, "干燥沙地 0–6.1 s", 0.0, 6.0667, "#FFF9EB"),
    (1, "湿润黏土 6.1–17.9 s", 6.0667, 17.9000, "#FAF4EE"),
    (2, "离散砾石 17.9–27.7 s", 17.9000, 27.7000, "#F1F5FA"),
    (3, "弹性草地 27.7–32.0 s", 27.7000, 32.0000, "#EFFAF3"),
]


def _load_pil_font(size_px: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size_px)
    return ImageFont.load_default()


def load_telemetry_csv(csv_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                {
                    "frame": int(r["frame"]),
                    "t_s": float(r["t_s"]),
                    "terrain_id": int(r["terrain_id"]),
                    "terrain_name": r["terrain_name"].strip(),
                    "rl_vx_cm_s": float(r["rl_vx_cm_s"]),
                    "rl_cot": float(r["rl_cot"]),
                    "nonrl_cot": float(r["nonrl_cot"]),
                    "rigid_rl_cot": float(r["rigid_rl_cot"]),
                    "fixed_cot": float(r["fixed_cot"]),
                    "rl_tendon_act_pct": float(r["rl_tendon_act_pct"]),
                    "rl_yaw_act_pct": float(r["rl_yaw_act_pct"]),
                    "rl_total_act_pct": float(r["rl_total_act_pct"]),
                }
            )
    if len(rows) != EXPECTED_FRAMES:
        raise ValueError(f"Expected {EXPECTED_FRAMES} CSV rows, got {len(rows)}")
    return rows


def render_static_waveforms(rows: list[dict[str, Any]]) -> tuple[Image.Image, dict[str, Any]]:
    """Render static dual-subplot waveform canvas once at 2x SSAA and return exact pixel transforms."""
    scale = 2
    dpi = 100 * scale
    fig_w_in = PANEL_W / 100.0        # 9.60 in
    fig_h_in = PLOT_H / 100.0         # 2.72 in

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    t = np.array([r["t_s"] for r in rows], dtype=np.float64)
    rl_cot = np.array([r["rl_cot"] for r in rows], dtype=np.float64)
    rigid_cot = np.array([r["rigid_rl_cot"] for r in rows], dtype=np.float64)
    nonrl_cot = np.array([r["nonrl_cot"] for r in rows], dtype=np.float64)
    fixed_cot = np.array([r["fixed_cot"] for r in rows], dtype=np.float64)

    tendon_act = np.array([r["rl_tendon_act_pct"] for r in rows], dtype=np.float64)
    yaw_act = np.array([r["rl_yaw_act_pct"] for r in rows], dtype=np.float64)
    vx_cms = np.clip(np.array([r["rl_vx_cm_s"] for r in rows], dtype=np.float64), 0.0, None)

    fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=dpi, facecolor="#FFFFFF")

    # Exact normalized axes boxes [left, bottom, width, height] inside 960 x 272:
    # Left=58px (0.0604), Right=904px -> width=846px (0.88125), leaving 56px on right for speed axis
    left_n = 58.0 / PANEL_W
    width_n = 846.0 / PANEL_W
    ax1 = fig.add_axes([left_n, 0.575, width_n, 0.320])
    ax2 = fig.add_axes([left_n, 0.125, width_n, 0.330])
    ax2_r = ax2.twinx()

    for ax in (ax1, ax2):
        ax.set_xlim(0.0, 32.0)
        ax.set_facecolor("#FFFFFF")
        for _, _, t0, t1, bg_hex in TERRAIN_SPECS:
            ax.axvspan(t0, t1, color=bg_hex, alpha=0.95, zorder=0, lw=0)
        for tb in (6.0667, 17.9000, 27.7000):
            ax.axvline(tb, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=1)
        ax.grid(axis="y", color="#E2E8F0", linestyle="-", linewidth=0.9, zorder=1)
        ax.spines["top"].set_color("#DCE5EE")
        ax.spines["bottom"].set_color("#94A3B8")
        ax.spines["left"].set_color("#94A3B8")
        ax.spines["right"].set_color("#DCE5EE")

    # --- Subplot 1: Cost of Transport (CoT) ---
    ax1.plot(t, fixed_cot, color=HEX_GRAY, linestyle="--", linewidth=1.7, label="固定开环步态", zorder=2)
    ax1.plot(t, nonrl_cot, color=HEX_TEAL, linestyle="-", linewidth=1.9, label="启发式规则自适应", zorder=3)
    ax1.plot(t, rigid_cot, color=HEX_AMBER, linestyle=":", linewidth=2.2, label="刚性地面基线", zorder=4)
    ax1.plot(t, rl_cot, color=HEX_NAVY, linestyle="-", linewidth=2.7, label="地形耦合自适应", zorder=5)

    ax1.set_ylim(0.0, 13.0)
    ax1.set_yticks([0, 4, 8, 12])
    ax1.tick_params(axis="y", labelsize=13, colors=HEX_SLATE, length=3, pad=4)
    ax1.tick_params(axis="x", bottom=False, labelbottom=False)

    # Subplot 1 title (left) + legend (right) strictly above top spine (zero curve overlap!)
    ax1.text(
        0.0,
        1.06,
        "运输代价 CoT",
        transform=ax1.transAxes,
        fontsize=13.5,
        fontweight="bold",
        color=HEX_NAVY,
        va="bottom",
        ha="left",
    )
    leg1_handles = [
        Line2D([0], [0], color=HEX_NAVY, lw=2.8, linestyle="-", label="地形耦合自适应"),
        Line2D([0], [0], color=HEX_AMBER, lw=2.3, linestyle=":", label="刚性地面基线"),
        Line2D([0], [0], color=HEX_TEAL, lw=2.0, linestyle="-", label="启发式规则自适应"),
        Line2D([0], [0], color=HEX_GRAY, lw=1.8, linestyle="--", label="固定开环步态"),
    ]
    leg1 = ax1.legend(
        handles=leg1_handles,
        loc="lower right",
        bbox_to_anchor=(1.048, 1.01),
        ncol=4,
        frameon=False,
        fontsize=13,
        handlelength=1.55,
        handletextpad=0.38,
        columnspacing=0.95,
        borderaxespad=0.0,
    )
    for txt in leg1.get_texts():
        txt.set_color(HEX_SLATE)

    # --- Subplot 2: 17-DoF Joint Activation (%) + Speed secondary curve ---
    ax2_r.fill_between(t, 0.0, vx_cms, color=HEX_TEAL, alpha=0.13, zorder=1)
    ax2_r.plot(t, vx_cms, color=HEX_TEAL_DARK, linestyle="-.", linewidth=1.5, alpha=0.85, zorder=2)
    ax2_r.set_ylim(0.0, 50.0)
    ax2_r.set_yticks([0, 20, 40])
    ax2_r.tick_params(axis="y", labelsize=13, colors=HEX_TEAL_DARK, length=3, pad=4)
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["left"].set_visible(False)
    ax2_r.spines["bottom"].set_visible(False)
    ax2_r.spines["right"].set_color(HEX_TEAL)

    ax2.plot(t, yaw_act, color=HEX_PURPLE, linestyle="-", linewidth=2.1, zorder=4)
    ax2.plot(t, tendon_act, color=HEX_CRIMSON, linestyle="-", linewidth=2.5, zorder=5)
    ax2.set_ylim(0.0, 92.0)
    ax2.set_yticks([0, 40, 80])
    ax2.tick_params(axis="y", labelsize=13, colors=HEX_SLATE, length=3, pad=4)

    xticks = [0, 4, 8, 12, 16, 20, 24, 28, 32]
    ax2.set_xticks(xticks)
    ax2.set_xticklabels([f"{x} s" for x in xticks], fontsize=13, color=HEX_SLATE, fontweight="bold")
    ax2.tick_params(axis="x", length=3, pad=3, colors="#64748B")

    ax2.text(
        0.0,
        1.06,
        "17 自由度驱动激活度 (%)",
        transform=ax2.transAxes,
        fontsize=13.5,
        fontweight="bold",
        color=HEX_NAVY,
        va="bottom",
        ha="left",
    )
    leg2_handles = [
        Line2D([0], [0], color=HEX_CRIMSON, lw=2.6, linestyle="-", label="12 路绳驱激活度"),
        Line2D([0], [0], color=HEX_PURPLE, lw=2.2, linestyle="-", label="5 路蛇摆偏航激活度"),
        Line2D([0], [0], color=HEX_TEAL_DARK, lw=1.7, linestyle="-.", label="前向推进速度 (cm/s, 右轴)"),
    ]
    leg2 = ax2.legend(
        handles=leg2_handles,
        loc="lower right",
        bbox_to_anchor=(1.048, 1.01),
        ncol=3,
        frameon=False,
        fontsize=13,
        handlelength=1.35,
        handletextpad=0.35,
        columnspacing=0.72,
        borderaxespad=0.0,
    )
    for txt in leg2.get_texts():
        txt.set_color(HEX_SLATE)

    fig.canvas.draw()
    w_hi, h_hi = fig.canvas.get_width_height()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h_hi, w_hi, 4)
    plot_img_hi = Image.fromarray(rgba[:, :, :3], mode="RGB")
    plot_img = plot_img_hi.resize((PANEL_W, PLOT_H), resample=Image.Resampling.LANCZOS)

    # Extract exact data -> pixel coordinates in the 960x340 panel coordinate system
    def to_panel_xy(ax_obj: Any, x_arr: np.ndarray, y_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts_disp = ax_obj.transData.transform(np.column_stack([x_arr, y_arr]))
        x_px = pts_disp[:, 0] / scale
        y_px = PLOT_Y_OFFSET + (h_hi - pts_disp[:, 1]) / scale
        return x_px, y_px

    x_px, y_rl_cot = to_panel_xy(ax1, t, rl_cot)
    _, y_rigid_cot = to_panel_xy(ax1, t, rigid_cot)
    _, y_nonrl_cot = to_panel_xy(ax1, t, nonrl_cot)
    _, y_fixed_cot = to_panel_xy(ax1, t, fixed_cot)

    _, y_tendon = to_panel_xy(ax2, t, tendon_act)
    _, y_yaw = to_panel_xy(ax2, t, yaw_act)
    _, y_vx = to_panel_xy(ax2_r, t, vx_cms)

    b1 = ax1.bbox
    b2 = ax2.bbox
    geom = {
        "x_left": int(round(b1.x0 / scale)),
        "x_right": int(round(b1.x1 / scale)),
        "ax1_top": int(round(PLOT_Y_OFFSET + (h_hi - b1.y1) / scale)),
        "ax1_bot": int(round(PLOT_Y_OFFSET + (h_hi - b1.y0) / scale)),
        "ax2_top": int(round(PLOT_Y_OFFSET + (h_hi - b2.y1) / scale)),
        "ax2_bot": int(round(PLOT_Y_OFFSET + (h_hi - b2.y0) / scale)),
        "x_px": x_px,
        "y_rl_cot": y_rl_cot,
        "y_rigid_cot": y_rigid_cot,
        "y_nonrl_cot": y_nonrl_cot,
        "y_fixed_cot": y_fixed_cot,
        "y_tendon": y_tendon,
        "y_yaw": y_yaw,
        "y_vx": y_vx,
    }
    plt.close(fig)
    return plot_img, geom


def build_terrain_base_panels(
    plot_img: Image.Image,
    font_ribbon_active: ImageFont.FreeTypeFont,
    font_ribbon_idle: ImageFont.FreeTypeFont,
    font_label: ImageFont.FreeTypeFont,
) -> tuple[dict[int, np.ndarray], list[tuple[int, int, int, int]]]:
    """Pre-render 4 base 960x340 RGB panels (one per active terrain) with static labels & ribbon."""
    pill_boxes: list[tuple[int, int, int, int]] = []
    margin_x = 12
    gap_x = 8
    pill_w = (PANEL_W - 2 * margin_x - 3 * gap_x) // 4  # 228 px
    pill_y0, pill_y1 = 6, 34

    for idx in range(4):
        x0 = margin_x + idx * (pill_w + gap_x)
        x1 = x0 + pill_w if idx < 3 else (PANEL_W - margin_x)
        pill_boxes.append((x0, pill_y0, x1, pill_y1))

    bases: dict[int, np.ndarray] = {}
    for active_tid in range(4):
        panel = Image.new("RGB", (PANEL_W, PANEL_H), (255, 255, 255))
        panel.paste(plot_img, (0, PLOT_Y_OFFSET))
        draw = ImageDraw.Draw(panel)

        # Top theme divider separating 3D video from white telemetry card
        draw.rectangle([0, 0, PANEL_W - 1, 1], fill=RGB_NAVY)
        draw.rectangle([0, 2, PANEL_W - 1, 3], fill=RGB_TEAL)

        # Row 1: 4-Terrain Ribbon
        for tid, label_text, _, _, _ in TERRAIN_SPECS:
            x0, y0, x1, y1 = pill_boxes[tid]
            cx = (x0 + x1) // 2
            cy = (y0 + y1) // 2
            if tid == active_tid:
                draw.rounded_rectangle([x0, y0, x1, y1], radius=6, fill=RGB_NAVY, outline=RGB_TEAL, width=2)
                # Glowing active dot on left of active pill
                draw.ellipse([x0 + 9, cy - 5, x0 + 17, cy + 3], fill=(56, 224, 242))
                draw.text((cx + 6, cy - 2), label_text, fill=RGB_WHITE, font=font_ribbon_active, anchor="mm")
            elif tid < active_tid:
                draw.rounded_rectangle([x0, y0, x1, y1], radius=6, fill=(238, 244, 248), outline=(186, 206, 220), width=1)
                draw.text((cx, cy), label_text, fill=(51, 65, 85), font=font_ribbon_idle, anchor="mm")
            else:
                draw.rounded_rectangle([x0, y0, x1, y1], radius=6, fill=(244, 247, 250), outline=(212, 222, 232), width=1)
                draw.text((cx, cy), label_text, fill=(100, 116, 139), font=font_ribbon_idle, anchor="mm")

        # Row 2: Live Digital Readout Console strip (static background + labels + dividers)
        r_y0, r_y1 = 38, 66
        r_cy = (r_y0 + r_y1) // 2
        draw.rounded_rectangle(
            [margin_x, r_y0, PANEL_W - margin_x, r_y1],
            radius=6,
            fill=(242, 246, 250),
            outline=(208, 221, 232),
            width=1,
        )
        for div_x in (228, 494, 730):
            draw.line([(div_x, r_y0 + 5), (div_x, r_y1 - 5)], fill=(180, 194, 208), width=2)

        # Fixed column labels (values rendered dynamically per frame at fixed anchors)
        draw.text((24, r_cy), "当前时间", fill=(51, 65, 85), font=font_label, anchor="lm")
        draw.text((242, r_cy), "推进速度", fill=(51, 65, 85), font=font_label, anchor="lm")
        draw.text((508, r_cy), "运输代价 CoT", fill=(51, 65, 85), font=font_label, anchor="lm")
        draw.text((744, r_cy), "综合激活度", fill=(51, 65, 85), font=font_label, anchor="lm")

        bases[active_tid] = np.asarray(panel, dtype=np.uint8)

    return bases, pill_boxes


def _draw_glow_dot(
    draw_rgba: ImageDraw.ImageDraw,
    x: float,
    y: float,
    rgb: tuple[int, int, int],
    core_r: float = 4.2,
    halo_r: float = 9.0,
    halo_alpha: int = 72,
) -> None:
    ix, iy = float(x), float(y)
    draw_rgba.ellipse(
        [ix - halo_r, iy - halo_r, ix + halo_r, iy + halo_r],
        fill=(rgb[0], rgb[1], rgb[2], halo_alpha),
    )
    ring_r = core_r + 1.6
    draw_rgba.ellipse(
        [ix - ring_r, iy - ring_r, ix + ring_r, iy + ring_r],
        fill=(255, 255, 255, 245),
    )
    draw_rgba.ellipse(
        [ix - core_r, iy - core_r, ix + core_r, iy + core_r],
        fill=(rgb[0], rgb[1], rgb[2], 255),
    )


def render_telemetry_frame(
    idx: int,
    row: dict[str, Any],
    bases: dict[int, np.ndarray],
    pill_boxes: list[tuple[int, int, int, int]],
    geom: dict[str, Any],
    font_val: ImageFont.FreeTypeFont,
) -> np.ndarray:
    """Compose dynamic playhead, glowing markers, terrain progress, and digital readouts for frame idx."""
    tid = row["terrain_id"]
    panel_arr = bases[tid].copy()

    x_play = float(geom["x_px"][idx])
    ix_play = int(round(x_play))
    x_right = geom["x_right"]

    # Soft veil over future not-yet-traversed plot columns so traversed history pops crisply
    if ix_play + 1 < x_right:
        s1_top, s1_bot = geom["ax1_top"] + 1, geom["ax1_bot"] - 1
        s2_top, s2_bot = geom["ax2_top"] + 1, geom["ax2_bot"] - 1
        region1 = panel_arr[s1_top:s1_bot, ix_play + 1 : x_right].astype(np.uint16)
        panel_arr[s1_top:s1_bot, ix_play + 1 : x_right] = ((region1 * 3 + 255) >> 2).astype(np.uint8)
        region2 = panel_arr[s2_top:s2_bot, ix_play + 1 : x_right].astype(np.uint16)
        panel_arr[s2_top:s2_bot, ix_play + 1 : x_right] = ((region2 * 3 + 255) >> 2).astype(np.uint8)

    panel_img = Image.fromarray(panel_arr, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (PANEL_W, PANEL_H), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    # Active terrain bottom progress bar inside active pill
    _, _, t0, t1, _ = TERRAIN_SPECS[tid]
    prog = float(np.clip((row["t_s"] - t0) / max(t1 - t0, 1e-6), 0.0, 1.0))
    px0, py0, px1, py1 = pill_boxes[tid]
    prog_x1 = int(round(px0 + 4 + prog * (px1 - px0 - 8)))
    if prog_x1 > px0 + 4:
        odraw.rectangle([px0 + 4, py1 - 3, prog_x1, py1 - 2], fill=(56, 224, 242, 235))

    # Fixed-anchor digital numeric values (zero horizontal jitter across 960 frames)
    r_cy = 52
    vx_disp = row["rl_vx_cm_s"]
    odraw.text((216, r_cy), f"t = {row['t_s']:04.1f} s", fill=(*RGB_NAVY, 255), font=font_val, anchor="rm")
    odraw.text((482, r_cy), f"{vx_disp:4.1f} cm/s", fill=(*RGB_TEAL_DARK, 255), font=font_val, anchor="rm")
    odraw.text((716, r_cy), f"{row['rl_cot']:.2f}", fill=(*RGB_NAVY, 255), font=font_val, anchor="rm")
    odraw.text((934, r_cy), f"{row['rl_total_act_pct']:.0f}%", fill=(*RGB_CRIMSON, 255), font=font_val, anchor="rm")

    # Vertical animated playhead glow + crisp hairline across both subplots
    ax1_top, ax1_bot = geom["ax1_top"], geom["ax1_bot"]
    ax2_top, ax2_bot = geom["ax2_top"], geom["ax2_bot"]
    for y_top, y_bot in ((ax1_top, ax1_bot), (ax2_top, ax2_bot)):
        odraw.rectangle([ix_play - 3, y_top, ix_play + 3, y_bot], fill=(23, 143, 161, 48))
        odraw.line([(ix_play, y_top), (ix_play, y_bot)], fill=(0, 32, 96, 225), width=2)

    # Small playhead pointer triangle at top of Subplot 1 & Subplot 2
    for y_top in (ax1_top, ax2_top):
        odraw.polygon(
            [(ix_play - 5, y_top), (ix_play + 5, y_top), (ix_play, y_top + 6)],
            fill=(0, 32, 96, 245),
        )

    # Glowing marker dots on Subplot 1 (CoT)
    _draw_glow_dot(odraw, x_play, geom["y_fixed_cot"][idx], RGB_GRAY, core_r=2.8, halo_r=5.5, halo_alpha=45)
    _draw_glow_dot(odraw, x_play, geom["y_nonrl_cot"][idx], RGB_TEAL, core_r=3.0, halo_r=6.0, halo_alpha=55)
    _draw_glow_dot(odraw, x_play, geom["y_rigid_cot"][idx], RGB_AMBER, core_r=3.2, halo_r=6.5, halo_alpha=60)
    _draw_glow_dot(odraw, x_play, geom["y_rl_cot"][idx], RGB_NAVY, core_r=4.6, halo_r=10.0, halo_alpha=85)

    # Glowing marker dots on Subplot 2 (17-DoF Activation + Speed)
    _draw_glow_dot(odraw, x_play, geom["y_vx"][idx], RGB_TEAL_DARK, core_r=3.0, halo_r=6.0, halo_alpha=55)
    _draw_glow_dot(odraw, x_play, geom["y_yaw"][idx], RGB_PURPLE, core_r=3.9, halo_r=8.5, halo_alpha=75)
    _draw_glow_dot(odraw, x_play, geom["y_tendon"][idx], RGB_CRIMSON, core_r=4.3, halo_r=9.5, halo_alpha=82)

    composed = Image.alpha_composite(panel_img, overlay).convert("RGB")
    return np.asarray(composed, dtype=np.uint8)


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = load_telemetry_csv(SRC_CSV)
    plot_img, geom = render_static_waveforms(rows)

    font_ribbon_active = _load_pil_font(15, bold=True)
    font_ribbon_idle = _load_pil_font(15, bold=False)
    font_label = _load_pil_font(15, bold=True)
    font_val = _load_pil_font(17, bold=True)

    bases, pill_boxes = build_terrain_base_panels(
        plot_img=plot_img,
        font_ribbon_active=font_ribbon_active,
        font_ribbon_idle=font_ribbon_idle,
        font_label=font_label,
    )

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    decode_cmd = [
        ffmpeg_exe,
        "-v",
        "error",
        "-i",
        str(SRC_MP4),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    encode_cmd = [
        ffmpeg_exe,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{TOTAL_W}x{TOTAL_H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-maxrate",
        "6200k",
        "-bufsize",
        "12400k",
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        str(OUT_MP4),
    ]

    frame_bytes_in = VID_W * VID_H * 3
    full_frame = np.zeros((TOTAL_H, TOTAL_W, 3), dtype=np.uint8)

    dec_proc = subprocess.Popen(decode_cmd, stdout=subprocess.PIPE)
    enc_proc = subprocess.Popen(encode_cmd, stdin=subprocess.PIPE)

    assert dec_proc.stdout is not None
    assert enc_proc.stdin is not None

    frames_written = 0
    try:
        for idx, row in enumerate(rows):
            raw = dec_proc.stdout.read(frame_bytes_in)
            if len(raw) != frame_bytes_in:
                raise RuntimeError(f"Short read at frame {idx}: got {len(raw)} bytes, expected {frame_bytes_in}")

            sim_rgb = np.frombuffer(raw, dtype=np.uint8).reshape((VID_H, VID_W, 3))
            panel_rgb = render_telemetry_frame(
                idx=idx,
                row=row,
                bases=bases,
                pill_boxes=pill_boxes,
                geom=geom,
                font_val=font_val,
            )

            full_frame[:VID_H, :, :] = sim_rgb
            full_frame[VID_H:, :, :] = panel_rgb

            enc_proc.stdin.write(full_frame.tobytes())
            frames_written += 1

            if idx == 564:
                Image.fromarray(full_frame, mode="RGB").save(OUT_POSTER, format="PNG")
            if idx in SPOT_CHECKS:
                Image.fromarray(full_frame, mode="RGB").save(SPOT_CHECKS[idx], format="PNG")
    finally:
        dec_proc.stdout.close()
        enc_proc.stdin.close()
        dec_rc = dec_proc.wait()
        enc_rc = enc_proc.wait()

    if dec_rc != 0 or enc_rc != 0:
        raise RuntimeError(f"FFmpeg pipeline exited non-zero: decode={dec_rc}, encode={enc_rc}")

    elapsed = time.perf_counter() - t_start
    size_mb = OUT_MP4.stat().st_size / (1024.0 * 1024.0)
    print(
        f"SUCCESS: {OUT_MP4} | frames={frames_written} | duration={frames_written / FPS:.2f}s "
        f"| fps={FPS} | res={TOTAL_W}x{TOTAL_H} | size={size_mb:.2f} MB | elapsed={elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
