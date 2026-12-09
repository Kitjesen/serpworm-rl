"""Export thesis-ready clean 3D videos (no HUD bars), individual editable 2D vector figures
(SVG/PDF/600-DPI PNG + CSV, zero gridlines), and Word/LaTeX three-line tables.

Usage:
    python scripts/export_thesis_path_assets.py --tag flexwm --out runs/thesis_assets/path_tracking
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from serpworm.physics.pipe_geometry import (
    PIPE_TYPE_L_DUCT,
    PIPE_TYPE_UTURN,
    PIPE_TYPE_Z_DUCT,
    build_pipe_mujoco_geoms,
)
from serpworm.probes.render_mujoco import (
    MESH_DIR,
    SEG_STEEL_RGBA,
    TENDON_RGBA,
    _quat_xyzw_to_mat,
    _quat_xyzw_to_wxyz,
)

PATH_RGBA = np.array([1.00, 0.72, 0.08, 0.92], dtype=np.float32)
TRAIL_RGBA = np.array([0.08, 0.86, 0.95, 0.88], dtype=np.float32)
GOAL_RGBA = np.array([0.16, 0.84, 0.42, 0.92], dtype=np.float32)

def _maybe_copy(src: Path, preview_dir: Path | None, dst_name: str) -> None:
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, preview_dir / dst_name)

SCENARIO_META = [
    ("open_scurve", "01_open_scurve", "开阔地 S 型预设轨迹", False, False, dict(az=115.0, el=-58.0, pad=0.50)),
    ("open_uturn", "02_open_uturn", "开阔地 180° U 型掉头", False, False, dict(az=118.0, el=-58.0, pad=0.50)),
    ("open_z_path", "03_open_z_path", "开阔地双直角 Z 型路径", False, False, dict(az=116.0, el=-58.0, pad=0.50)),
    ("open_figure8", "04_open_figure8", "开阔地 8 字形闭环轨迹", True, False, dict(az=118.0, el=-62.0, pad=0.55)),
    ("guided_L90_left", "05_guided_L90_left", "路径引导 90° 左转直角管", False, True, dict(az=116.0, el=-54.0, pad=0.42)),
    ("guided_Z2L_off15mm", "06_guided_Z2L_off15mm", "路径引导偏心 Z 管 (+15 mm)", False, True, dict(az=118.0, el=-56.0, pad=0.42)),
    ("guided_L90_right", "07_guided_L90_right", "路径引导 90° 右转直角管", False, True, dict(az=64.0, el=-54.0, pad=0.42)),
    ("guided_Z2L_left", "08_guided_Z2L_left", "路径引导左转 Z 管", False, True, dict(az=118.0, el=-56.0, pad=0.42)),
    ("guided_Z2L_right", "09_guided_Z2L_right", "路径引导右转 Z 管", False, True, dict(az=62.0, el=-56.0, pad=0.42)),
    ("guided_uturn_180", "10_guided_uturn_180", "路径引导 180° U 型弯管", False, True, dict(az=118.0, el=-56.0, pad=0.45)),
]


def _add_capsule_ribbon(
    scene: mujoco.MjvScene,
    pts_xy: np.ndarray,
    z_m: float,
    radius_m: float,
    rgba: np.ndarray,
    stride: int = 3,
    closed: bool = False,
) -> None:
    m = pts_xy.shape[0]
    if m < 2:
        return
    idxs = list(range(0, m, max(1, stride)))
    if idxs[-1] != m - 1:
        idxs.append(m - 1)
    n_seg = len(idxs) if closed else len(idxs) - 1
    for j in range(n_seg):
        if scene.ngeom >= scene.maxgeom:
            return
        i0 = idxs[j]
        i1 = idxs[(j + 1) % len(idxs)]
        a = np.array([float(pts_xy[i0, 0]), float(pts_xy[i0, 1]), z_m], dtype=np.float64)
        b = np.array([float(pts_xy[i1, 0]), float(pts_xy[i1, 1]), z_m], dtype=np.float64)
        if float(np.linalg.norm(b - a)) < 1e-4:
            continue
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g, int(mujoco.mjtGeom.mjGEOM_CAPSULE),
            np.zeros(3), np.zeros(3), np.eye(3).reshape(9), rgba,
        )
        mujoco.mjv_connector(g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), radius_m, a, b)
        g.matid = -1
        g.shininess = 0.2
        g.specular = 0.15
        scene.ngeom += 1


def _add_robot_strips(
    scene: mujoco.MjvScene,
    x_row: np.ndarray,
    an: np.ndarray,
    gu: np.ndarray,
) -> None:
    R_plates = [_quat_xyzw_to_mat(x_row[p, 3:7]) for p in range(10)]
    p_plates = x_row[:10, :3].astype(np.float64)
    angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    for seg in range(5):
        pa, pb = 2 * seg, 2 * seg + 1
        rgba = SEG_STEEL_RGBA[seg]
        p_a, p_b = p_plates[pa], p_plates[pb]
        R_a, R_b = R_plates[pa], R_plates[pb]
        gap = float(np.linalg.norm(p_b - p_a))
        bow = max(0.045, min(0.115, 0.098 - 0.55 * (gap - 0.10)))
        for ang in angles:
            cy, cz = math.cos(ang), math.sin(ang)
            a0 = p_a + R_a @ np.array([0.0, 0.046 * cy, 0.046 * cz])
            a1 = p_b + R_b @ np.array([0.0, 0.046 * cy, 0.046 * cz])
            mid_base = 0.5 * (a0 + a1)
            n_out = 0.5 * (R_a @ np.array([0.0, cy, cz]) + R_b @ np.array([0.0, cy, cz]))
            n_out /= max(float(np.linalg.norm(n_out)), 1e-9)
            apex = mid_base + (bow - 0.046) * n_out
            pts_arc = [a0, 0.5 * (a0 + apex) + 0.008 * n_out, apex, 0.5 * (a1 + apex) + 0.008 * n_out, a1]
            for k in range(len(pts_arc) - 1):
                if scene.ngeom >= scene.maxgeom:
                    return
                g = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), np.zeros(3), np.zeros(3), np.eye(3).reshape(9), rgba)
                mujoco.mjv_connector(g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), 0.0038, pts_arc[k], pts_arc[k + 1])
                g.matid = -1
                g.shininess = 0.90
                g.specular = 0.95
                scene.ngeom += 1

    for seg in range(5):
        pa, pb = 2 * seg, 2 * seg + 1
        for k in range(4):
            if scene.ngeom >= scene.maxgeom:
                return
            pt_a = p_plates[pa] + R_plates[pa] @ an[k]
            pt_b = p_plates[pb] + R_plates[pb] @ gu[k]
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom], int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                np.zeros(3), np.zeros(3), np.eye(3).reshape(9), TENDON_RGBA,
            )
            mujoco.mjv_connector(scene.geoms[scene.ngeom], int(mujoco.mjtGeom.mjGEOM_CAPSULE), 0.0014, pt_a, pt_b)
            scene.ngeom += 1


def build_panel_model(pc: np.ndarray, mn: np.ndarray, pw: int, ph: int):
    mesh_dir = MESH_DIR.resolve().as_posix()
    bodies = []
    for p in range(10):
        mesh_name = "plate_front" if p % 2 == 0 else "plate_back"
        mat_name = "mat_plate_front" if p % 2 == 0 else "mat_plate_back"
        w_geoms = []
        for s in range(2):
            mx, my, mz = mn[p, s]
            w_geoms.append(f'<geom type="mesh" mesh="wheel_mesh" pos="{mx:.5f} {my:.5f} {mz:.5f}" material="mat_wheel" contype="0" conaffinity="0"/>')
        servo_g = (
            '<geom type="box" pos="0.018 0.0 0.0" size="0.016 0.036 0.0085" material="mat_servo_purple" contype="0" conaffinity="0"/>'
            if p % 2 == 1
            else '<geom type="box" pos="0.004 0 -0.003" size="0.015 0.0098 0.0088" material="mat_servo_purple" contype="0" conaffinity="0"/>'
        )
        bodies.append(
            f'    <body name="p{p}" mocap="true" pos="0 0 0.13">\n'
            f'      <geom type="mesh" mesh="{mesh_name}" material="{mat_name}" contype="0" conaffinity="0"/>\n'
            f'      {servo_g}\n' + "\n".join(f"      {g}" for g in w_geoms) + "\n    </body>"
        )
    pipe_xml = build_pipe_mujoco_geoms(pc.tolist()) if int(round(float(pc[0]))) > 0 else ""
    xml = f"""<mujoco model="clean_panel">
  <compiler angle="radian" meshdir="{mesh_dir}" autolimits="true"/>
  <visual>
    <global offwidth="{pw}" offheight="{ph}" fovy="39"/>
    <quality shadowsize="2048" offsamples="4"/>
    <map znear="0.05" zfar="30.0" shadowclip="6.0"/>
    <headlight ambient="0.28 0.29 0.31" diffuse="0.08 0.08 0.08" specular="0 0 0"/>
    <rgba haze="0.82 0.85 0.89 1"/>
  </visual>
  <asset>
    <mesh name="plate_front" file="front2_Link.STL"/>
    <mesh name="plate_back"  file="back2_Link.STL"/>
    <mesh name="wheel_mesh"  file="w2-1_Link.STL"/>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1="0.82 0.85 0.90" rgb2="0.93 0.94 0.96" width="512" height="512"/>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.79 0.82 0.86" rgb2="0.74 0.77 0.81" width="512" height="512"/>
    <material name="mat_floor" texture="grid_tex" texrepeat="2 2" texuniform="true" reflectance="0.0" shininess="0.04" specular="0.03"/>
    <material name="mat_acrylic_tube" rgba="0.70 0.85 0.96 0.17" specular="0.96" shininess="0.95" reflectance="0.06"/>
    <material name="mat_acrylic_rim"  rgba="0.76 0.89 0.99 0.34" specular="0.98" shininess="0.96" reflectance="0.10"/>
    <material name="mat_alu_ring"     rgba="0.58 0.64 0.71 1.0"  specular="0.76" shininess="0.72" reflectance="0.14"/>
    <material name="mat_plate_front"  rgba="0.78 0.82 0.87 0.84" specular="0.85" shininess="0.80" reflectance="0.10"/>
    <material name="mat_plate_back"   rgba="0.32 0.36 0.42 1.0"  specular="0.65" shininess="0.60" reflectance="0.08"/>
    <material name="mat_servo_purple" rgba="0.44 0.23 0.64 1.0"  specular="0.82" shininess="0.78" reflectance="0.12"/>
    <material name="mat_wheel"        rgba="0.14 0.15 0.17 1.0"  specular="0.22" shininess="0.20"/>
  </asset>
  <worldbody>
    <light name="key"  directional="true" pos="0 0 7.0" dir="0.30 0.36 -0.88" diffuse="0.56 0.55 0.54" specular="0.90 0.90 0.88" castshadow="true"/>
    <light name="rim"  directional="true" pos="0 0 5.5" dir="-0.50 -0.32 -0.80" diffuse="0.18 0.20 0.23" specular="0.82 0.84 0.88" castshadow="false"/>
    <light name="fill" directional="true" pos="0 0 5.0" dir="-0.20 0.60 -0.76" diffuse="0.16 0.18 0.20" specular="0.18 0.18 0.20" castshadow="false"/>
    <geom name="floor" type="plane" pos="0 0 0" size="18 18 0.1" material="mat_floor"/>
{chr(10).join(bodies)}
{pipe_xml}
  </worldbody>
</mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height=ph, width=pw)
    if r.scene.maxgeom < 6000:
        r._scene = mujoco.MjvScene(m, maxgeom=8000)
    mids = [m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"p{p}")] for p in range(10)]
    return m, d, r, mids


def _draw_pipe_walls_2d(ax, pspec: np.ndarray) -> None:
    pt = int(round(float(pspec[0])))
    if pt <= 0:
        return
    y0, r_in, x_en, x_b, R_b, _ang, sgn, L_ex = (
        float(pspec[1]), float(pspec[2]), float(pspec[3]), float(pspec[4]),
        float(pspec[5]), float(pspec[6]), 1.0 if pspec[7] >= 0 else -1.0, float(pspec[8]),
    )
    kw = dict(color="#64748b", lw=1.2, ls="-", alpha=0.85, zorder=2)
    if pt == PIPE_TYPE_L_DUCT:
        # Outer & inner walls of 90-deg square duct
        ox = [x_en, x_b - r_in, x_b - r_in]
        oy = [y0 - sgn * r_in, y0 - sgn * r_in, y0 + sgn * L_ex]
        ix = [x_en, x_b + r_in, x_b + r_in]
        iy = [y0 + sgn * r_in, y0 + sgn * r_in, y0 + sgn * L_ex]
        ax.plot(ox, oy, label="管道内壁", **kw)
        ax.plot(ix, iy, **kw)
    elif pt == PIPE_TYPE_Z_DUCT:
        L_mid = max(R_b, 0.50)
        # Wall 1 (starts outer side of bend 1, becomes inner side of bend 2)
        w1x = [x_en, x_b - r_in, x_b - r_in, x_b - L_ex]
        w1y = [y0 - sgn * r_in, y0 - sgn * r_in, y0 + sgn * (L_mid - r_in), y0 + sgn * (L_mid - r_in)]
        # Wall 2 (starts inner side of bend 1, becomes outer side of bend 2)
        w2x = [x_en, x_b + r_in, x_b + r_in, x_b - L_ex]
        w2y = [y0 + sgn * r_in, y0 + sgn * r_in, y0 + sgn * (L_mid + r_in), y0 + sgn * (L_mid + r_in)]
        ax.plot(w1x, w1y, label="管道内壁", **kw)
        ax.plot(w2x, w2y, **kw)
    elif pt == PIPE_TYPE_UTURN:
        cy = y0 + sgn * R_b
        a = np.linspace(0.0, math.pi, 90)
        for dr, lbl in ((+r_in, "管道内壁"), (-r_in, None)):
            Rr = R_b + dr
            xs = np.concatenate(([x_en, x_b], x_b - Rr * np.sin(a), [x_b + L_ex]))
            ys = np.concatenate(([y0 - sgn * dr, y0 - sgn * dr], cy - sgn * Rr * np.cos(a), [y0 + sgn * (2 * R_b + dr)]))
            ax.plot(xs, ys, label=lbl, **kw)


def export_individual_2d_figures(npz: dict, out_dir: Path) -> None:
    fig_dir = out_dir / "figures_2d"
    csv_dir = out_dir / "data_csv"
    fig_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.sans-serif": ["SimSun", "Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "svg.fonttype": "none",      # Keep text editable in Illustrator/Inkscape/Visio/PPT!
        "pdf.fonttype": 42,          # Embed TrueType fonts (editable text in PDF!)
        "ps.fonttype": 42,
        "axes.linewidth": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "font.size": 10.5,
    })

    names = [str(n) for n in npz["track_names"]]
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    x_all = npz["x"]
    wp_all = npz["path_waypoints"]
    wlen = npz["path_lengths"]
    pspecs = npz["pipe_specs"]
    cte_all = npz["cte_m"]
    vx_all = npz["vx_mm_s"]
    wl_all = npz["wall_n"]
    T = x_all.shape[0]
    t_arr = np.arange(T) * (1.0 / float(npz["fps"]))

    for key, stem, _cn_title, is_closed, is_pipe, _ccfg in SCENARIO_META:
        if key not in name_to_idx:
            continue
        idx = name_to_idx[key]
        wp = wp_all[idx, :int(wlen[idx])]
        hw_w = 0.68 if is_pipe else 0.35
        body_xy = hw_w * x_all[:, idx, 9, :2] + (1.0 - hw_w) * x_all[:, idx, 4:6, :2].mean(axis=1)
        wp_plot = np.vstack((wp, wp[0:1])) if is_closed else wp

        # Export raw CSVs (reference polyline + actual time-series) for Origin/MATLAB/Excel
        with (csv_dir / f"{stem}_ref_path.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["ref_x_m", "ref_y_m"])
            for pt_xy in wp_plot:
                w.writerow([f"{pt_xy[0]:.6f}", f"{pt_xy[1]:.6f}"])
        with (csv_dir / f"{stem}_actual_traj.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "actual_x_m", "actual_y_m", "head_x_m", "head_y_m", "cte_mm", "vx_mm_s", "wall_n"])
            for k in range(T):
                w.writerow([
                    f"{t_arr[k]:.2f}", f"{body_xy[k, 0]:.6f}", f"{body_xy[k, 1]:.6f}",
                    f"{x_all[k, idx, 9, 0]:.6f}", f"{x_all[k, idx, 9, 1]:.6f}",
                    f"{cte_all[k, idx] * 1000.0:.3f}", f"{vx_all[k, idx]:.3f}", f"{wl_all[k, idx]:.3f}",
                ])

        # Individual publication-grade 2D figure (ZERO gridlines, ZERO embedded title, editable SVG/PDF + 600 DPI PNG)
        fig, ax = plt.subplots(figsize=(5.4, 4.2), dpi=300)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        ax.grid(False)

        if is_pipe:
            _draw_pipe_walls_2d(ax, pspecs[idx])
        ax.plot(wp_plot[:, 0], wp_plot[:, 1], "--", color="#d97706", lw=2.0, label="预设轨迹", zorder=3)
        ax.plot(body_xy[:, 0], body_xy[:, 1], "-", color="#0284c7", lw=2.0, label="实际轨迹", zorder=4)
        ax.scatter([wp[0, 0]], [wp[0, 1]], c="#16a34a", s=46, edgecolors="white", linewidths=0.6, zorder=6, label="起点")
        if not is_closed:
            ax.scatter([wp[-1, 0]], [wp[-1, 1]], c="#dc2626", marker="*", s=95, zorder=6, label="终点")
        # Final robot skeleton
        ax.plot(x_all[-1, idx, :10, 0], x_all[-1, idx, :10, 1], "o-", color="#1e293b", lw=1.8, ms=3.0, zorder=5, label="末态机身")

        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.10)
        ax.set_xlabel("X / m", fontsize=11)
        ax.set_ylabel("Y / m", fontsize=11)
        ax.tick_params(top=True, right=True, labelsize=9.5)
        ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=0.92, fontsize=8.8, loc="best")
        fig.tight_layout(pad=0.6)

        fig.savefig(fig_dir / f"{stem}.svg")
        fig.savefig(fig_dir / f"{stem}.pdf")
        fig.savefig(fig_dir / f"{stem}.png", dpi=600)
        plt.close(fig)


def render_clean_videos(npz: dict, out_dir: Path, preview_dir: Path | None = None) -> None:
    vid_dir = out_dir / "videos"
    kf_dir = out_dir / "keyframes"
    vid_dir.mkdir(parents=True, exist_ok=True)
    kf_dir.mkdir(parents=True, exist_ok=True)

    names = [str(n) for n in npz["track_names"]]
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    x_all = npz["x"]
    wp_all = npz["path_waypoints"]
    wlen = npz["path_lengths"]
    pspecs = npz["pipe_specs"]
    mn, an, gu = npz["mounts"], npz["anchors"], npz["guides"]
    T = x_all.shape[0]
    fps = int(npz["fps"])

    # Featured 6 scenarios: individual clean MP4s (640x480) + 1 clean 2x3 grid MP4/GIF (ZERO black bars/text!)
    featured = SCENARIO_META[:6]
    pw, ph = 640, 420
    gap = 6
    gw, gh = 3 * pw + 2 * gap, 2 * ph + gap

    built, cams, wps, trails, procs = [], [], [], [], []
    for key, stem, _cn, is_closed, is_pipe, ccfg in featured:
        tidx = name_to_idx[key]
        wp = wp_all[tidx, :int(wlen[tidx])]
        wps.append(wp)
        hw_w = 0.68 if is_pipe else 0.35
        trails.append(hw_w * x_all[:, tidx, 9, :2] + (1.0 - hw_w) * x_all[:, tidx, 4:6, :2].mean(axis=1))
        built.append(build_panel_model(pspecs[tidx], mn, pw, ph))

        xmin = min(float(wp[:, 0].min()), float(x_all[0, tidx, :10, 0].min()))
        xmax = max(float(wp[:, 0].max()), float(x_all[0, tidx, :10, 0].max()))
        ymin = min(float(wp[:, 1].min()), float(x_all[0, tidx, :10, 1].min()))
        ymax = max(float(wp[:, 1].max()), float(x_all[0, tidx, :10, 1].max()))
        span = max(xmax - xmin, ymax - ymin) + ccfg["pad"]
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:] = [0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.08]
        c.azimuth = ccfg["az"]
        c.elevation = ccfg["el"]
        c.distance = max(2.10, 1.30 * span)
        cams.append(c)

        procs.append(subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{pw}x{ph}", "-pix_fmt", "rgb24", "-r", str(fps),
                "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
                str(vid_dir / f"{stem}_clean.mp4"),
            ],
            stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
        ))

    grid_mp4 = vid_dir / "grid_6panel_clean.mp4"
    grid_gif = vid_dir / "grid_6panel_clean.gif"
    grid_proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{gw}x{gh}", "-pix_fmt", "rgb24", "-r", str(fps),
            "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-preset", "fast",
            str(grid_mp4),
        ],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )

    pbuf = np.empty((ph, pw, 3), dtype=np.uint8)
    grid_snap = None
    for fi in range(T):
        grid_canvas = Image.new("RGB", (gw, gh), (255, 255, 255))
        for pi, (key, stem, _cn, is_closed, is_pipe, _ccfg) in enumerate(featured):
            tidx = name_to_idx[key]
            m, d, r, mids = built[pi]
            xr = x_all[fi, tidx]
            for p_i in range(10):
                d.mocap_pos[mids[p_i]] = xr[p_i, :3].astype(np.float64)
                d.mocap_quat[mids[p_i]] = _quat_xyzw_to_wxyz(xr[p_i, 3:7])
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cams[pi])
            _add_capsule_ribbon(r.scene, wps[pi], z_m=0.009, radius_m=0.0095, rgba=PATH_RGBA, stride=4, closed=is_closed)
            if fi >= 2:
                _add_capsule_ribbon(r.scene, trails[pi][: fi + 1], z_m=0.004, radius_m=0.0065, rgba=TRAIL_RGBA, stride=2, closed=False)
            if (not is_closed) and (not is_pipe) and r.scene.ngeom < r.scene.maxgeom:
                g = r.scene.geoms[r.scene.ngeom]
                gpos = np.array([float(wps[pi][-1, 0]), float(wps[pi][-1, 1]), 0.015], dtype=np.float64)
                mujoco.mjv_initGeom(g, int(mujoco.mjtGeom.mjGEOM_CYLINDER), np.array([0.055, 0.006, 0.0]), gpos, np.eye(3).reshape(9), GOAL_RGBA)
                g.matid = -1
                r.scene.ngeom += 1
            _add_robot_strips(r.scene, xr, an, gu)
            rgb = r.render(out=pbuf)

            # Write clean individual frame (ZERO text / black overlay!)
            procs[pi].stdin.write(rgb.tobytes())
            if fi == T - 1:
                Image.fromarray(rgb).save(kf_dir / f"{stem}_clean.png")

            row_i, col_i = pi // 3, pi % 3
            grid_canvas.paste(Image.fromarray(rgb), (col_i * (pw + gap), row_i * (ph + gap)))

        if fi == T - 1:
            grid_snap = grid_canvas.copy()
        grid_proc.stdin.write(np.asarray(grid_canvas).tobytes())

    for p in procs + [grid_proc]:
        p.stdin.close()
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited {rc}")
    for _m, _d, r, _mids in built:
        r.close()

    if grid_snap is not None:
        grid_snap.save(kf_dir / "grid_6panel_clean.png")

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(grid_mp4),
            "-vf", "setpts=0.45*PTS,fps=10,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
            str(grid_gif),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    _maybe_copy(grid_mp4, preview_dir, "path_tracking_clean_6panel.mp4")
    _maybe_copy(grid_gif, preview_dir, "path_tracking_clean_6panel.gif")
    _maybe_copy(kf_dir / "grid_6panel_clean.png", preview_dir, "path_tracking_clean_6panel.png")


def export_thesis_tables(summary: dict, out_dir: Path) -> None:
    tbl_dir = out_dir / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    cn_map = {m[0]: m[2] for m in SCENARIO_META}
    rows = summary["results"]

    # 1. CSV (directly openable in Excel / Word)
    with (tbl_dir / "table_path_tracking.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["测试场景", "路径长度(mm)", "完成进度(%)", "管内穿通(%)", "到点锁停", "均横向偏差(mm)", "最大横向偏差(mm)", "均航向误差(°)", "平均前向速度(mm/s)", "平均壁面接触力(N)", "是否失稳"])
        for r in rows:
            w.writerow([
                cn_map.get(r["track"], r["track"]),
                r["path_len_mm"],
                r["progress_pct"],
                r.get("pipe_head_arc_pct", "-"),
                "是" if r["arrived"] else "-",
                r["mean_cte_mm"],
                r["max_cte_mm"],
                r["mean_heading_err_deg"],
                r["mean_vx_mm_s"],
                f"{r['mean_wall_n']:.2f}",
                "是" if r["failed"] else "否",
            ])

    # 2. LaTeX booktabs three-line table
    tex_lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{预设轨迹与管道路径引导闭环跟踪性能统计（34\,s 连续评测）}",
        r"  \label{tab:path_tracking_eval}",
        r"  \resizebox{\textwidth}{!}{%",
        r"  \begin{tabular}{lccccccc}",
        r"    \toprule",
        r"    测试场景 & 进度 / 穿通率 (\%) & 到点锁停 & 均横向偏差 (mm) & 最大偏差 (mm) & 均航向误差 ($^\circ$) & 均速 (mm/s) & 均壁力 (N) \\",
        r"    \midrule",
    ]
    for r in rows:
        nm = cn_map.get(r["track"], r["track"]).replace("%", r"\%")
        prog = f"{r['pipe_head_arc_pct']:.1f}" if "pipe_head_arc_pct" in r else f"{r['progress_pct']:.1f}"
        arr = "是" if r["arrived"] else "--"
        tex_lines.append(
            f"    {nm} & {prog} & {arr} & {r['mean_cte_mm']:.1f} & {r['max_cte_mm']:.1f} & "
            f"{r['mean_heading_err_deg']:.1f} & {r['mean_vx_mm_s']:.1f} & {r['mean_wall_n']:.2f} \\\\"
        )
    tex_lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}}",
        r"\end{table}",
    ])
    (tbl_dir / "table_path_tracking.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="flexwm")
    ap.add_argument("--demo-dir", type=Path, default=REPO_ROOT / "runs" / "demos" / "path_tracking_demo")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "thesis_assets" / "path_tracking")
    ap.add_argument("--preview-dir", type=Path, default=None)
    args = ap.parse_args()

    npz = dict(np.load(args.demo_dir / f"{args.tag}_eval_path_traj.npz", allow_pickle=True))
    summary = json.loads((args.demo_dir / f"{args.tag}_eval_path_summary.json").read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)

    export_individual_2d_figures(npz, args.out)
    export_thesis_tables(summary, args.out)
    render_clean_videos(npz, args.out, preview_dir=args.preview_dir)

    _maybe_copy(args.out / "figures_2d" / "02_open_uturn.png", args.preview_dir, "thesis_2d_02_open_uturn.png")
    _maybe_copy(args.out / "figures_2d" / "06_guided_Z2L_off15mm.png", args.preview_dir, "thesis_2d_06_guided_Z2L_off15mm.png")
    print(f"Exported thesis assets to: {args.out}")


if __name__ == "__main__":
    main()
