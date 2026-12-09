"""Export photorealistic industrial + outdoor studio 3D videos (zero black bars/text),
individual editable 2D vector thesis figures (SVG/PDF/600 DPI PNG + CSV, zero gridlines),
and Word/LaTeX three-line tables (Plan A vs Plan B + realistic field disturbances).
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
    PIPE_TYPE_BEND90,
    PIPE_TYPE_STRAIGHT,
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

def _maybe_copy(src: Path, preview_dir: Path | None, dst_name: str) -> None:
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, preview_dir / dst_name)

PATH_RGBA = np.array([0.96, 0.68, 0.06, 0.94], dtype=np.float32)
TRAIL_GUIDED_RGBA = np.array([0.04, 0.78, 0.92, 0.90], dtype=np.float32)
TRAIL_BLIND_RGBA = np.array([0.88, 0.24, 0.58, 0.94], dtype=np.float32)
GOAL_RGBA = np.array([0.14, 0.78, 0.38, 0.92], dtype=np.float32)


def _fbm_noise(size: int, seed: int, octaves: tuple[tuple[int, float], ...]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    w_sum = 0.0
    for grid, weight in octaves:
        coarse = rng.random((grid, grid), dtype=np.float32)
        im = Image.fromarray((coarse * 255.0).astype(np.uint8), mode="L").resize(
            (size, size), resample=Image.Resampling.BICUBIC
        )
        acc += (np.asarray(im, dtype=np.float32) / 255.0) * weight
        w_sum += weight
    return acc / max(w_sum, 1e-6)


def ensure_industrial_textures(tex_dir: Path) -> dict[str, Path]:
    tex_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "concrete": tex_dir / "industrial_concrete.png",
        "gravel": tex_dir / "outdoor_gravel.png",
        "grass": tex_dir / "outdoor_grass.png",
        "ramp": tex_dir / "concrete_ramp.png",
    }
    S = 512

    # 1. Brushed industrial workshop concrete floor (warm mid-tone gray slabs + crisp expansion joints)
    n = _fbm_noise(S, 101, ((8, 0.45), (32, 0.30), (128, 0.25)))
    rng = np.random.default_rng(102)
    speck = (rng.random((S, S)) > 0.95).astype(np.float32) * (-0.07) + (rng.random((S, S)) > 0.98).astype(np.float32) * 0.04
    base = np.stack([
        0.61 + 0.09 * (n - 0.5) + speck,
        0.60 + 0.09 * (n - 0.5) + speck,
        0.58 + 0.09 * (n - 0.5) + speck,
    ], axis=-1)
    base[:S // 2, :S // 2] *= 1.028
    base[S // 2:, S // 2:] *= 0.972
    seam = np.zeros((S, S), dtype=bool)
    for pos in (0, 1, 2, S // 2 - 1, S // 2, S // 2 + 1, S - 1):
        seam[pos, :] = True
        seam[:, pos] = True
    base[seam] = np.array([0.41, 0.42, 0.43], dtype=np.float32)
    Image.fromarray(np.clip(base * 255, 0, 255).astype(np.uint8)).save(paths["concrete"])

    # 2. Realistic outdoor crushed gravel & packed earth
    ng = _fbm_noise(S, 203, ((8, 0.35), (32, 0.30), (96, 0.20), (256, 0.15)))
    rng_g = np.random.default_rng(204)
    peb_hi = (rng_g.random((S, S)) > 0.90).astype(np.float32) * 0.12
    peb_lo = (rng_g.random((S, S)) > 0.90).astype(np.float32) * (-0.13)
    grv = np.stack([
        0.52 + 0.14 * (ng - 0.5) + peb_hi + peb_lo,
        0.48 + 0.13 * (ng - 0.5) + 0.9 * peb_hi + peb_lo,
        0.42 + 0.12 * (ng - 0.5) + 0.8 * peb_hi + peb_lo,
    ], axis=-1)
    Image.fromarray(np.clip(grv * 255, 0, 255).astype(np.uint8)).save(paths["gravel"])

    # 3. Realistic outdoor grass / turf
    ngr = _fbm_noise(S, 305, ((8, 0.40), (32, 0.35), (128, 0.25)))
    rng_gr = np.random.default_rng(306)
    blade = rng_gr.normal(0.0, 0.04, (S, S)).astype(np.float32)
    grass = np.stack([
        0.34 + 0.09 * (ngr - 0.5) + 0.6 * blade,
        0.49 + 0.12 * (ngr - 0.5) + 1.0 * blade,
        0.28 + 0.07 * (ngr - 0.5) + 0.5 * blade,
    ], axis=-1)
    Image.fromarray(np.clip(grass * 255, 0, 255).astype(np.uint8)).save(paths["grass"])

    # 4. Brushed concrete ramp with subtle amber edge safety stripe
    nr = _fbm_noise(S, 407, ((6, 0.45), (24, 0.30), (96, 0.25)))
    ramp = np.stack([
        0.56 + 0.10 * (nr - 0.5),
        0.55 + 0.10 * (nr - 0.5),
        0.53 + 0.10 * (nr - 0.5),
    ], axis=-1)
    ramp[:14, :] = np.array([0.82, 0.62, 0.14], dtype=np.float32)
    ramp[-14:, :] = np.array([0.82, 0.62, 0.14], dtype=np.float32)
    Image.fromarray(np.clip(ramp * 255, 0, 255).astype(np.uint8)).save(paths["ramp"])
    return paths


def _industrial_furniture_xml(scenario: str, pc: np.ndarray, uphill_deg: float) -> str:
    """Visual-only (contype=0) industrial pipe saddles, flanges, oil patch, ramp, and gravel yard."""
    lines: list[str] = []
    pt = int(round(float(pc[0])))

    def _saddle(x: float, y: float, z: float = 0.0, rot_z: float = 0.0) -> str:
        c, s = math.cos(rot_z), math.sin(rot_z)
        # Compact cast-concrete pier + steel baseplate right beneath pipe walls (does not block camera!)
        return (
            f'    <geom type="box" pos="{x:.4f} {y:.4f} {z + 0.008:.4f}" '
            f'euler="0 0 {rot_z:.4f}" size="0.038 0.165 0.008" material="mat_steel_dark" contype="0" conaffinity="0"/>\n'
            f'    <geom type="box" pos="{x:.4f} {y + 0.145 * c:.4f} {z + 0.045:.4f}" '
            f'euler="0 0 {rot_z:.4f}" size="0.026 0.022 0.045" material="mat_saddle" contype="0" conaffinity="0"/>\n'
            f'    <geom type="box" pos="{x:.4f} {y - 0.145 * c:.4f} {z + 0.045:.4f}" '
            f'euler="0 0 {rot_z:.4f}" size="0.026 0.022 0.045" material="mat_saddle" contype="0" conaffinity="0"/>'
        )

    if scenario == "oil_slick_bend90" and pt == PIPE_TYPE_BEND90:
        y0, r_in, x_en, x_b, R_b, sgn = float(pc[1]), float(pc[2]), float(pc[3]), float(pc[4]), float(pc[5]), (1.0 if pc[7] >= 0 else -1.0)
        cy = y0 + sgn * R_b
        # Glossy dark-amber oil slick film inside the mid-bend zone s in [0.55, 1.35] m
        L_in = max(0.0, x_en - x_b)
        for s_val in np.linspace(0.56, 1.24, 18):
            a = max(0.0, min(0.5 * math.pi, (s_val - L_in) / R_b))
            ox = x_b - R_b * math.sin(a)
            oy = cy - sgn * R_b * math.cos(a)
            lines.append(
                f'    <geom type="cylinder" pos="{ox:.4f} {oy:.4f} 0.0025" size="{r_in * 0.88:.4f} 0.0022" '
                f'material="mat_oil_slick" contype="0" conaffinity="0"/>'
            )
        lines.append(_saddle(x_en - 0.08, y0))
        lines.append(_saddle(x_b - R_b, cy + sgn * 0.75, rot_z=0.5 * math.pi))

    elif scenario == "blackout_Z2L_off15mm" and pt == PIPE_TYPE_Z_DUCT:
        y0, r_in, x_en, x_b, L_mid, sgn = float(pc[1]), float(pc[2]), float(pc[3]), float(pc[4]), max(float(pc[5]), 0.50), (1.0 if pc[7] >= 0 else -1.0)
        # Industrial steel flange collars at entry & exit + opaque dark-steel inspection strip on far top edge
        lines.append(_saddle(x_en - 0.05, y0))
        lines.append(_saddle(x_b - 0.65, y0 + sgn * L_mid))
        # Subtle safety-yellow industrial floor boundary stripe marking vision-occluded pipe zone
        lines.append(
            f'    <geom type="box" pos="{x_en + 0.02:.4f} {y0:.4f} 0.0018" size="0.014 0.34 0.0015" '
            f'material="mat_safety_amber" contype="0" conaffinity="0"/>'
        )
        lines.append(
            f'    <geom type="box" pos="{x_b - float(pc[8]) - 0.02:.4f} {y0 + sgn * L_mid:.4f} 0.0018" size="0.014 0.34 0.0015" '
            f'material="mat_safety_amber" contype="0" conaffinity="0"/>'
        )

    elif scenario == "pipe_to_gravel_soil" and pt == PIPE_TYPE_STRAIGHT:
        x_en, x_ex, y0 = float(pc[3]), float(pc[4]), float(pc[1])
        lines.append(_saddle(x_en - 0.12, y0))
        lines.append(_saddle(x_ex + 0.12, y0))
        # Realistic outdoor gravel yard starting right at the pipe exit x = x_ex!
        lines.append(
            f'    <geom type="box" pos="{x_ex - 2.40:.4f} 0.0 0.0012" size="2.40 3.20 0.0012" '
            f'material="mat_gravel" contype="0" conaffinity="0"/>'
        )
        # Concrete curb transition border at x = x_ex
        lines.append(
            f'    <geom type="box" pos="{x_ex:.4f} 0.0 0.004" size="0.025 3.20 0.004" '
            f'material="mat_saddle" contype="0" conaffinity="0"/>'
        )
        # Far-side decorative gravel pebbles & grass verge (outside robot lane |y| > 0.30)
        rng = np.random.default_rng(77)
        for _ in range(42):
            px = float(rng.uniform(x_ex - 2.6, x_ex - 0.08))
            py = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.28, 1.35))
            pr = float(rng.uniform(0.015, 0.042))
            lines.append(
                f'    <geom type="ellipsoid" pos="{px:.3f} {py:.3f} {0.45*pr:.3f}" '
                f'size="{pr:.3f} {0.82*pr:.3f} {0.50*pr:.3f}" material="mat_pebble" contype="0" conaffinity="0"/>'
            )

    elif scenario == "uphill_6deg_ramp":
        # Visual concrete ramp aligned with z = -tan(theta) * x (tilted around +Y by +theta)
        th = math.radians(float(uphill_deg))
        xc = -1.70
        zc = -math.tan(th) * xc
        lines.append(
            f'    <geom type="box" pos="{xc:.4f} 0.0 {zc - 0.018:.4f}" euler="0 {th:.5f} 0" '
            f'size="2.35 0.68 0.018" material="mat_ramp" contype="0" conaffinity="0"/>'
        )
        # Far-side brushed steel safety guardrail & concrete piers (zero camera occlusion!)
        for xp in (-0.6, -1.35, -2.10, -2.85, -3.55):
            zp = -math.tan(th) * xp
            h_pier = max(0.02, 0.5 * (zp - 0.02))
            lines.append(
                f'    <geom type="box" pos="{xp:.3f} 0.0 {h_pier:.4f}" size="0.06 0.62 {h_pier:.4f}" '
                f'material="mat_saddle" contype="0" conaffinity="0"/>'
            )
            lines.append(
                f'    <geom type="cylinder" pos="{xp:.3f} 0.64 {zp + 0.14:.4f}" size="0.014 0.14" '
                f'material="mat_alu_ring" contype="0" conaffinity="0"/>'
            )
        lines.append(
            f'    <geom type="box" pos="{xc:.4f} 0.64 {zc + 0.27:.4f}" euler="0 {th:.5f} 0" '
            f'size="1.55 0.016 0.016" material="mat_alu_ring" contype="0" conaffinity="0"/>'
        )

    else:
        # Open industrial test bay: subtle workshop floor perimeter border (far side only, zero occlusion)
        lines.append(
            '    <geom type="box" pos="-1.8 1.95 0.025" size="2.8 0.04 0.025" material="mat_safety_amber" contype="0" conaffinity="0"/>'
        )
    return "\n".join(lines)


def _add_capsule_ribbon(
    scene: mujoco.MjvScene,
    pts_xyz: np.ndarray,
    radius_m: float,
    rgba: np.ndarray,
    stride: int = 3,
) -> None:
    m = pts_xyz.shape[0]
    if m < 2:
        return
    idxs = list(range(0, m, max(1, stride)))
    if idxs[-1] != m - 1:
        idxs.append(m - 1)
    for j in range(len(idxs) - 1):
        if scene.ngeom >= scene.maxgeom:
            return
        a = pts_xyz[idxs[j]].astype(np.float64)
        b = pts_xyz[idxs[j + 1]].astype(np.float64)
        if float(np.linalg.norm(b - a)) < 1e-4:
            continue
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), np.zeros(3), np.zeros(3), np.eye(3).reshape(9), rgba)
        mujoco.mjv_connector(g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), radius_m, a, b)
        g.matid = -1
        g.shininess = 0.20
        g.specular = 0.15
        scene.ngeom += 1


def _add_robot_strips(scene: mujoco.MjvScene, x_row: np.ndarray, an: np.ndarray, gu: np.ndarray) -> None:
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


def build_realistic_panel_model(
    scenario: str,
    pc: np.ndarray,
    mn: np.ndarray,
    tex: dict[str, Path],
    uphill_deg: float,
    pw: int,
    ph: int,
):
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

    furniture_xml = _industrial_furniture_xml(scenario, pc, uphill_deg)

    xml = f"""<mujoco model="realistic_field_{scenario}">
  <compiler angle="radian" meshdir="{mesh_dir}" autolimits="true"/>
  <visual>
    <global offwidth="{pw}" offheight="{ph}" fovy="38"/>
    <quality shadowsize="2048" offsamples="4"/>
    <map znear="0.05" zfar="35.0" shadowclip="7.0"/>
    <headlight ambient="0.22 0.24 0.27" diffuse="0.22 0.23 0.25" specular="0.10 0.10 0.12"/>
    <rgba haze="0.62 0.70 0.78 1"/>
  </visual>
  <asset>
    <mesh name="plate_front" file="front2_Link.STL"/>
    <mesh name="plate_back"  file="back2_Link.STL"/>
    <mesh name="wheel_mesh"  file="w2-1_Link.STL"/>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1="0.76 0.84 0.93" rgb2="0.46 0.58 0.74" width="512" height="512"/>
    <texture name="concrete_tex" type="2d" file="{tex['concrete'].resolve().as_posix()}"/>
    <texture name="gravel_tex"   type="2d" file="{tex['gravel'].resolve().as_posix()}"/>
    <texture name="grass_tex"    type="2d" file="{tex['grass'].resolve().as_posix()}"/>
    <texture name="ramp_tex"     type="2d" file="{tex['ramp'].resolve().as_posix()}"/>
    <material name="mat_floor"        texture="concrete_tex" texrepeat="2 2" texuniform="true" reflectance="0.07" shininess="0.10" specular="0.08"/>
    <material name="mat_gravel"       texture="gravel_tex"   texrepeat="2 2" texuniform="true" reflectance="0.0"  shininess="0.03" specular="0.02"/>
    <material name="mat_grass"        texture="grass_tex"    texrepeat="3 3" texuniform="true" reflectance="0.0"  shininess="0.03" specular="0.02"/>
    <material name="mat_ramp"         texture="ramp_tex"     texrepeat="2 1" texuniform="true" reflectance="0.04" shininess="0.08" specular="0.06"/>
    <material name="mat_acrylic_tube" rgba="0.72 0.86 0.96 0.20" specular="0.96" shininess="0.95" reflectance="0.08"/>
    <material name="mat_acrylic_rim"  rgba="0.78 0.90 0.99 0.38" specular="0.98" shininess="0.96" reflectance="0.12"/>
    <material name="mat_alu_ring"     rgba="0.54 0.60 0.67 1.0"  specular="0.78" shininess="0.74" reflectance="0.16"/>
    <material name="mat_saddle"       rgba="0.44 0.46 0.49 1.0"  specular="0.22" shininess="0.18"/>
    <material name="mat_steel_dark"   rgba="0.24 0.27 0.31 1.0"  specular="0.65" shininess="0.60"/>
    <material name="mat_safety_amber" rgba="0.88 0.62 0.12 1.0"  specular="0.30" shininess="0.25"/>
    <material name="mat_oil_slick"    rgba="0.13 0.16 0.12 0.62" specular="0.98" shininess="0.96" reflectance="0.22"/>
    <material name="mat_pebble"       rgba="0.48 0.45 0.40 1.0"  specular="0.12" shininess="0.10"/>
    <material name="mat_plate_front"  rgba="0.80 0.84 0.89 0.86" specular="0.85" shininess="0.80" reflectance="0.10"/>
    <material name="mat_plate_back"   rgba="0.30 0.34 0.40 1.0"  specular="0.65" shininess="0.60" reflectance="0.08"/>
    <material name="mat_servo_purple" rgba="0.44 0.23 0.64 1.0"  specular="0.82" shininess="0.78" reflectance="0.12"/>
    <material name="mat_wheel"        rgba="0.14 0.15 0.17 1.0"  specular="0.22" shininess="0.20"/>
  </asset>
  <worldbody>
    <light name="sun_key"  directional="true" pos="3.5 -6.5 9.5" dir="-0.32 0.56 -0.76" diffuse="0.68 0.66 0.62" specular="0.75 0.74 0.70" castshadow="true"/>
    <light name="sky_fill" directional="true" pos="-5.0 5.5 6.0" dir="0.45 -0.48 -0.75" diffuse="0.18 0.22 0.28" specular="0.18 0.20 0.24" castshadow="false"/>
    <geom name="floor" type="plane" pos="0 0 0" size="22 22 0.1" material="mat_floor"/>
{furniture_xml}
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


def _set_thesis_mpl_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["SimSun", "Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "font.size": 10.5,
    })


def export_field_2d_figures(npz: dict, out_dir: Path) -> None:
    _set_thesis_mpl_style()
    fig_dir = out_dir / "figures_2d"
    csv_dir = out_dir / "data_csv"
    fig_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    x_all = npz["x"]
    wp_all = npz["path_waypoints"]
    wlen = npz["path_lengths"]
    pspecs = npz["pipe_specs"]
    vx_all = npz["vx_mm_s"]
    evx_all = npz["est_vx_mm_s"]
    wl_all = npz["wall_n"]
    sl_all = npz["slip_mm_s"]
    mu_all = npz["mu_eff"]
    bo_all = npz["blackout"]
    ip_all = npz["in_pipe"]
    cte_all = npz["cte_m"]
    T = x_all.shape[0]
    t = np.arange(T) * (1.0 / float(npz["fps"]))

    # Save CSV for every scenario
    for i, nm in enumerate(npz["track_names"]):
        nm_s = str(nm)
        with (csv_dir / f"{i+1:02d}_{nm_s}.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "head_x_m", "head_y_m", "head_z_m", "cte_mm", "vx_mm_s", "est_vx_mm_s", "wall_n", "slip_mm_s", "mu_eff", "blackout", "in_pipe"])
            for k in range(T):
                w.writerow([
                    f"{t[k]:.2f}", f"{x_all[k, i, 9, 0]:.6f}", f"{x_all[k, i, 9, 1]:.6f}", f"{x_all[k, i, 9, 2]:.6f}",
                    f"{cte_all[k, i]*1000:.3f}", f"{vx_all[k, i]:.3f}", f"{evx_all[k, i]:.3f}",
                    f"{wl_all[k, i]:.3f}", f"{sl_all[k, i]:.3f}", f"{mu_all[k, i]:.3f}", int(bo_all[k, i]), int(ip_all[k, i]),
                ])

    def _save_fig(fig, stem: str) -> None:
        fig.savefig(fig_dir / f"{stem}.svg")
        fig.savefig(fig_dir / f"{stem}.pdf")
        fig.savefig(fig_dir / f"{stem}.png", dpi=600)
        plt.close(fig)

    # 1 & 2: Noisy + 100ms delay open-floor XY plots
    for idx, stem in ((0, "01_noisy_delay_scurve"), (1, "02_noisy_delay_uturn")):
        wp = wp_all[idx, :int(wlen[idx])]
        body = 0.35 * x_all[:, idx, 9, :2] + 0.65 * x_all[:, idx, 4:6, :2].mean(axis=1)
        fig, ax = plt.subplots(figsize=(5.4, 4.2), dpi=300)
        ax.grid(False)
        ax.plot(wp[:, 0], wp[:, 1], "--", color="#d97706", lw=2.0, label="预设轨迹")
        ax.plot(body[:, 0], body[:, 1], "-", color="#0284c7", lw=2.0, label="实测轨迹（噪声+延迟）")
        ax.scatter([wp[0, 0]], [wp[0, 1]], c="#16a34a", s=46, zorder=6, label="起点")
        ax.scatter([wp[-1, 0]], [wp[-1, 1]], c="#dc2626", marker="*", s=95, zorder=6, label="终点")
        ax.plot(x_all[-1, idx, :10, 0], x_all[-1, idx, :10, 1], "o-", color="#1e293b", lw=1.8, ms=3.0, zorder=5, label="末态机身")
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.10)
        ax.set_xlabel("X / m", fontsize=11)
        ax.set_ylabel("Y / m", fontsize=11)
        ax.tick_params(top=True, right=True)
        ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.8, loc="best")
        fig.tight_layout(pad=0.6)
        _save_fig(fig, stem)

    # 3: Vision Blackout Handover in off-center (+15 mm) Z-duct (2D XY showing guided vs blind handover!)
    idx = 2
    wp = wp_all[idx, :int(wlen[idx])]
    body = 0.68 * x_all[:, idx, 9, :2] + 0.32 * x_all[:, idx, 4:6, :2].mean(axis=1)
    pc = pspecs[idx]
    y0, r_in, x_en, x_b, L_mid, sgn, L_ex = float(pc[1]), float(pc[2]), float(pc[3]), float(pc[4]), max(float(pc[5]), 0.50), (1.0 if pc[7] >= 0 else -1.0), float(pc[8])
    fig, ax = plt.subplots(figsize=(5.6, 4.3), dpi=300)
    ax.grid(False)
    w1x = [x_en, x_b - r_in, x_b - r_in, x_b - L_ex]
    w1y = [y0 - sgn * r_in, y0 - sgn * r_in, y0 + sgn * (L_mid - r_in), y0 + sgn * (L_mid - r_in)]
    w2x = [x_en, x_b + r_in, x_b + r_in, x_b - L_ex]
    w2y = [y0 + sgn * r_in, y0 + sgn * r_in, y0 + sgn * (L_mid + r_in), y0 + sgn * (L_mid + r_in)]
    ax.plot(w1x, w1y, "-", color="#64748b", lw=1.3, label="管道内壁")
    ax.plot(w2x, w2y, "-", color="#64748b", lw=1.3)
    ax.plot(wp[:, 0], wp[:, 1], "--", color="#d97706", lw=1.8, label="预设中心线")
    bo_m = bo_all[:, idx]
    guided_pts = body.copy(); guided_pts[bo_m] = np.nan
    blind_pts = body.copy(); blind_pts[~bo_m] = np.nan
    ax.plot(guided_pts[:, 0], guided_pts[:, 1], "-", color="#0284c7", lw=2.2, label="视觉引导段")
    ax.plot(blind_pts[:, 0], blind_pts[:, 1], "-", color="#db2777", lw=2.4, label="定位断联·纯本体盲穿段")
    ax.plot(x_all[-1, idx, :10, 0], x_all[-1, idx, :10, 1], "o-", color="#1e293b", lw=1.8, ms=3.0, zorder=5, label="末态机身")
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.10)
    ax.set_xlabel("X / m", fontsize=11)
    ax.set_ylabel("Y / m", fontsize=11)
    ax.tick_params(top=True, right=True)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.4, loc="best")
    fig.tight_layout(pad=0.6)
    _save_fig(fig, "03_blackout_Z2L_off15mm")

    # 4: Oil-slick friction drop inside 90-deg bend (2 stacked subplots: velocity + slip/wall, zero grid!)
    idx = 3
    oil_m = mu_all[:, idx] < (mu_all[0, idx] - 0.1)
    oil_t = t[oil_m]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 4.8), dpi=300, sharex=True)
    for a in (ax1, ax2):
        a.grid(False)
        a.tick_params(top=True, right=True)
        if len(oil_t) > 1:
            a.axvspan(float(oil_t[0]), float(oil_t[-1]), color="#fef3c7", alpha=0.85, zorder=0, label="油污低摩擦区 (μ=0.25)" if a is ax1 else None)
    ax1.plot(t, vx_all[:, idx], "-", color="#0284c7", lw=1.8, label="实际前向速度")
    ax1.plot(t, evx_all[:, idx], "--", color="#d97706", lw=1.6, label="世界模型估计速度")
    ax1.set_ylabel("速度 / (mm/s)", fontsize=10.5)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5, loc="best")
    ax2.plot(t, sl_all[:, idx], "-", color="#dc2626", lw=1.7, label="轮地滑移速度")
    ax2.set_ylabel("滑移 / (mm/s)", fontsize=10.5)
    ax2.set_xlabel("时间 / s", fontsize=10.5)
    ax2b = ax2.twinx()
    ax2b.plot(t, wl_all[:, idx], "--", color="#475569", lw=1.5, label="壁面接触力")
    ax2b.set_ylabel("壁力 / N", fontsize=10.5)
    ax2b.tick_params(direction="in")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2b.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5, loc="upper right")
    fig.tight_layout(pad=0.6)
    _save_fig(fig, "04_oil_slick_bend90_response")

    # 5: Uphill +6 deg inclined pipe climb (elevation + speed & wall force)
    idx = 4
    z_climb = (x_all[:, idx, :10, 2].mean(axis=1) - x_all[0, idx, :10, 2].mean()) * 1000.0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 4.6), dpi=300, sharex=True)
    for a in (ax1, ax2):
        a.grid(False); a.tick_params(top=True, right=True)
    ax1.plot(t, z_climb, "-", color="#16a34a", lw=2.0, label="机身爬升高度 ΔZ")
    ax1.set_ylabel("爬升高度 / mm", fontsize=10.5)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.8, loc="upper left")
    ax2.plot(t, vx_all[:, idx], "-", color="#0284c7", lw=1.8, label="实际前向速度")
    ax2.plot(t, evx_all[:, idx], "--", color="#d97706", lw=1.5, label="估计前向速度")
    ax2.set_ylabel("速度 / (mm/s)", fontsize=10.5)
    ax2.set_xlabel("时间 / s", fontsize=10.5)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.8, loc="best")
    fig.tight_layout(pad=0.6)
    _save_fig(fig, "05_uphill_6deg_ramp_climb")

    # 6: Concrete -> Industrial Pipe -> Outdoor Rough Gravel transition
    idx = 5
    ip_m = ip_all[:, idx]
    t_in = t[ip_m]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 4.6), dpi=300, sharex=True)
    for a in (ax1, ax2):
        a.grid(False); a.tick_params(top=True, right=True)
        if len(t_in) > 1:
            a.axvspan(float(t_in[0]), float(t_in[-1]), color="#e0f2fe", alpha=0.80, zorder=0, label="工业直管段" if a is ax1 else None)
            a.axvspan(float(t_in[-1]), float(t[-1]), color="#f3e8d8", alpha=0.80, zorder=0, label="户外起伏碎石段" if a is ax1 else None)
    ax1.plot(t, vx_all[:, idx], "-", color="#0284c7", lw=1.8, label="实际前向速度")
    ax1.plot(t, evx_all[:, idx], "--", color="#d97706", lw=1.5, label="世界模型估计速度")
    ax1.set_ylabel("速度 / (mm/s)", fontsize=10.5)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.2, loc="best")
    ax2.plot(t, wl_all[:, idx], "-", color="#475569", lw=1.7, label="管壁接触力")
    ax2.set_ylabel("壁力 / N", fontsize=10.5)
    ax2.set_xlabel("时间 / s", fontsize=10.5)
    ax2b = ax2.twinx()
    ax2b.plot(t, sl_all[:, idx], "--", color="#dc2626", lw=1.5, label="轮地滑移速度")
    ax2b.set_ylabel("滑移 / (mm/s)", fontsize=10.5)
    ax2b.tick_params(direction="in")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2b.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5, loc="upper right")
    fig.tight_layout(pad=0.6)
    _save_fig(fig, "06_pipe_to_gravel_transition")


def render_realistic_videos(npz: dict, out_dir: Path, preview_dir: Path | None = None) -> None:
    vid_dir = out_dir / "videos"
    kf_dir = out_dir / "keyframes"
    tex_dir = out_dir / "_textures"
    vid_dir.mkdir(parents=True, exist_ok=True)
    kf_dir.mkdir(parents=True, exist_ok=True)
    tex = ensure_industrial_textures(tex_dir)

    names = [str(n) for n in npz["track_names"]]
    x_all = npz["x"]
    wp_all = npz["path_waypoints"]
    wlen = npz["path_lengths"]
    pspecs = npz["pipe_specs"]
    bo_all = npz["blackout"]
    mn, an, gu = npz["mounts"], npz["anchors"], npz["guides"]
    uphill_deg = float(npz["uphill_deg"])
    T = x_all.shape[0]
    fps = int(npz["fps"])

    cam_presets = {
        "noisy_delay_scurve":   dict(az=115.0, el=-55.0, pad=0.45),
        "noisy_delay_uturn":    dict(az=118.0, el=-56.0, pad=0.45),
        "blackout_Z2L_off15mm": dict(az=118.0, el=-54.0, pad=0.40),
        "oil_slick_bend90":     dict(az=116.0, el=-50.0, pad=0.40),
        "uphill_6deg_ramp":     dict(az=114.0, el=-22.0, pad=0.55),  # low side oblique angle shows 6-deg incline clearly!
        "pipe_to_gravel_soil":  dict(az=118.0, el=-36.0, pad=0.50),
    }

    pw, ph = 640, 420
    gap = 6
    gw, gh = 3 * pw + 2 * gap, 2 * ph + gap

    built, cams, wp_xyzs, trail_xyzs, procs = [], [], [], [], []
    slope_tan = math.tan(math.radians(uphill_deg))
    for i, nm in enumerate(names):
        wp = wp_all[i, :int(wlen[i])]
        if nm == "uphill_6deg_ramp":
            z_wp = -slope_tan * wp[:, 0] + 0.012
        else:
            z_wp = np.full((wp.shape[0],), 0.010, dtype=np.float64)
        wp_xyzs.append(np.column_stack((wp[:, 0], wp[:, 1], z_wp)))

        is_pipe = int(round(float(pspecs[i, 0]))) > 0
        hw_w = 0.68 if is_pipe else 0.35
        txy = hw_w * x_all[:, i, 9, :2] + (1.0 - hw_w) * x_all[:, i, 4:6, :2].mean(axis=1)
        if nm == "uphill_6deg_ramp":
            tz = -slope_tan * txy[:, 0] + 0.006
        else:
            tz = np.full((T,), 0.005, dtype=np.float64)
        trail_xyzs.append(np.column_stack((txy[:, 0], txy[:, 1], tz)))

        built.append(build_realistic_panel_model(nm, pspecs[i], mn, tex, uphill_deg, pw, ph))

        xmin = min(float(wp[:, 0].min()), float(x_all[0, i, :10, 0].min()))
        xmax = max(float(wp[:, 0].max()), float(x_all[0, i, :10, 0].max()))
        ymin = min(float(wp[:, 1].min()), float(x_all[0, i, :10, 1].min()))
        ymax = max(float(wp[:, 1].max()), float(x_all[0, i, :10, 1].max()))
        ccfg = cam_presets[nm]
        span = max(xmax - xmin, ymax - ymin) + ccfg["pad"]
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        z_look = (-slope_tan * 0.5 * (xmin + xmax) + 0.14) if nm == "uphill_6deg_ramp" else 0.08
        c.lookat[:] = [0.5 * (xmin + xmax), 0.5 * (ymin + ymax), z_look]
        c.azimuth = ccfg["az"]
        c.elevation = ccfg["el"]
        c.distance = max(2.25, 1.28 * span)
        cams.append(c)

        procs.append(subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{pw}x{ph}", "-pix_fmt", "rgb24", "-r", str(fps),
                "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
                str(vid_dir / f"{i+1:02d}_{nm}_clean.mp4"),
            ],
            stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
        ))

    grid_mp4 = vid_dir / "realistic_field_6panel_clean.mp4"
    grid_gif = vid_dir / "realistic_field_6panel_clean.gif"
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
        for i, nm in enumerate(names):
            m, d, r, mids = built[i]
            xr = x_all[fi, i]
            for p_i in range(10):
                d.mocap_pos[mids[p_i]] = xr[p_i, :3].astype(np.float64)
                d.mocap_quat[mids[p_i]] = _quat_xyzw_to_wxyz(xr[p_i, 3:7])
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cams[i])

            # 1. Preset reference centerline (amber-gold)
            _add_capsule_ribbon(r.scene, wp_xyzs[i], radius_m=0.0085, rgba=PATH_RGBA, stride=4)
            # 2. Actual robot trail (splits cyan guided vs magenta blind-handover on scenario 2!)
            if fi >= 2:
                if nm == "blackout_Z2L_off15mm":
                    bo_sub = bo_all[: fi + 1, i]
                    tr_sub = trail_xyzs[i][: fi + 1]
                    # Draw contiguous guided / blind runs cleanly
                    s_run = 0
                    while s_run < len(bo_sub) - 1:
                        flag = bool(bo_sub[s_run])
                        e_run = s_run + 1
                        while e_run < len(bo_sub) and bool(bo_sub[e_run]) == flag:
                            e_run += 1
                        col = TRAIL_BLIND_RGBA if flag else TRAIL_GUIDED_RGBA
                        _add_capsule_ribbon(r.scene, tr_sub[s_run : min(len(bo_sub), e_run + 1)], radius_m=0.0068, rgba=col, stride=2)
                        s_run = e_run
                else:
                    _add_capsule_ribbon(r.scene, trail_xyzs[i][: fi + 1], radius_m=0.0065, rgba=TRAIL_GUIDED_RGBA, stride=2)
            # 3. Goal marker for open-floor scenarios
            if i in (0, 1) and r.scene.ngeom < r.scene.maxgeom:
                g = r.scene.geoms[r.scene.ngeom]
                gpos = np.array([float(wp_xyzs[i][-1, 0]), float(wp_xyzs[i][-1, 1]), 0.014], dtype=np.float64)
                mujoco.mjv_initGeom(g, int(mujoco.mjtGeom.mjGEOM_CYLINDER), np.array([0.055, 0.006, 0.0]), gpos, np.eye(3).reshape(9), GOAL_RGBA)
                g.matid = -1
                r.scene.ngeom += 1
            # 4. Robot flexible steel strips + tendons
            _add_robot_strips(r.scene, xr, an, gu)

            rgb = r.render(out=pbuf)
            procs[i].stdin.write(rgb.tobytes())
            if fi == T - 1:
                Image.fromarray(rgb).save(kf_dir / f"{i+1:02d}_{nm}_clean.png")
            row_i, col_i = i // 3, i % 3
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
        grid_snap.save(kf_dir / "realistic_field_6panel_clean.png")

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(grid_mp4),
            "-vf", "setpts=0.45*PTS,fps=10,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
            str(grid_gif),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    _maybe_copy(grid_mp4, preview_dir, "realistic_field_6panel_clean.mp4")
    _maybe_copy(grid_gif, preview_dir, "realistic_field_6panel_clean.gif")
    _maybe_copy(kf_dir / "realistic_field_6panel_clean.png", preview_dir, "realistic_field_6panel_clean.png")


def export_tables(
    field_sum: dict,
    planA_path: dict | None,
    planB_path: dict | None,
    out_dir: Path,
) -> None:
    tbl_dir = out_dir / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    cn_field = {
        "noisy_delay_scurve": "开阔地 S 弯（±12 mm / 3° 噪声 + 100 ms 延迟）",
        "noisy_delay_uturn": "开阔地 180° U 弯（±12 mm / 3° 噪声 + 100 ms 延迟）",
        "blackout_Z2L_off15mm": "偏心 Z 管进管定位断联容错（自动切纯本体）",
        "oil_slick_bend90": "90° 弯管油污低摩擦突变（μ: 0.68→0.25）",
        "uphill_6deg_ramp": "+6° 上坡工业混凝土斜坡爬行",
        "pipe_to_gravel_soil": "工业直管出管无缝切换户外碎石地形",
    }
    with (tbl_dir / "table_realistic_field.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["真实扰动测试场景", "进度/穿通率(%)", "均横向偏差(mm)", "均航向误差(°)", "均速(mm/s)", "估速MAE(mm/s)", "均壁力(N)", "均滑移(mm/s)", "关键工况指标", "是否失稳"])
        for r in field_sum["results"]:
            prog = r.get("pipe_head_arc_pct", r["progress_pct"])
            extra = "-"
            if "blackout_pct" in r:
                extra = f"断联盲穿占比 {r['blackout_pct']}%"
            elif "oil_zone_vx_mm_s" in r:
                extra = f"油污区均速 {r['oil_zone_vx_mm_s']} mm/s / 滑移 {r['oil_zone_slip_mm_s']}"
            elif "climb_height_mm" in r:
                extra = f"累计爬升 +{r['climb_height_mm']} mm"
            elif "post_pipe_gravel_vx_mm_s" in r:
                extra = f"出管碎石均速 {r['post_pipe_gravel_vx_mm_s']} mm/s"
            w.writerow([
                cn_field.get(r["track"], r["track"]), prog, r["mean_cte_mm"], r["mean_heading_err_deg"],
                r["mean_vx_mm_s"], r["est_vx_mae_mm_s"], f"{r['mean_wall_n']:.2f}", r["mean_slip_mm_s"],
                extra, "是" if r["failed"] else "否",
            ])

    tex = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{真实工业管道与户外非结构化扰动工况鲁棒性评测（34\,s）}",
        r"  \label{tab:realistic_field_eval}",
        r"  \resizebox{\textwidth}{!}{%",
        r"  \begin{tabular}{lccccccc}",
        r"    \toprule",
        r"    真实扰动场景 & 进度/穿通 (\%) & 均偏差 (mm) & 均速 (mm/s) & 估速 MAE (mm/s) & 均壁力 (N) & 均滑移 (mm/s) & 失稳 \\",
        r"    \midrule",
    ]
    for r in field_sum["results"]:
        nm = cn_field.get(r["track"], r["track"]).replace("%", r"\%").replace("μ", r"$\mu$")
        prog = r.get("pipe_head_arc_pct", r["progress_pct"])
        tex.append(
            f"    {nm} & {prog:.1f} & {r['mean_cte_mm']:.1f} & {r['mean_vx_mm_s']:.1f} & "
            f"{r['est_vx_mae_mm_s']:.1f} & {r['mean_wall_n']:.2f} & {r['mean_slip_mm_s']:.1f} & {'是' if r['failed'] else '否'} \\\\"
        )
    tex.extend([r"    \bottomrule", r"  \end{tabular}}", r"\end{table}"])
    (tbl_dir / "table_realistic_field.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # Optional Plan A vs Plan B ablation table
    if planA_path is not None and planB_path is not None:
        with (tbl_dir / "table_planA_vs_planB.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["测试场景", "方案A 进度/穿通(%)", "方案B 进度/穿通(%)", "方案A 均偏差(mm)", "方案B 均偏差(mm)", "方案A 均速(mm/s)", "方案B 均速(mm/s)", "方案A 均壁力(N)", "方案B 均壁力(N)"])
            for ra, rb in zip(planA_path["results"], planB_path["results"]):
                pa = ra.get("pipe_head_arc_pct", ra["progress_pct"])
                pb = rb.get("pipe_head_arc_pct", rb["progress_pct"])
                w.writerow([ra["track"], pa, pb, ra["mean_cte_mm"], rb["mean_cte_mm"], ra["mean_vx_mm_s"], rb["mean_vx_mm_s"], f"{ra['mean_wall_n']:.2f}", f"{rb['mean_wall_n']:.2f}"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--field-dir", type=Path, default=REPO_ROOT / "runs" / "demos" / "realistic_field")
    ap.add_argument("--tag", default="planB")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "thesis_assets" / "realistic_field")
    ap.add_argument("--preview-dir", type=Path, default=None)
    args = ap.parse_args()

    npz = dict(np.load(args.field_dir / f"{args.tag}_eval_field_traj.npz", allow_pickle=True))
    field_sum = json.loads((args.field_dir / f"{args.tag}_eval_field_summary.json").read_text(encoding="utf-8"))
    pA_f = args.field_dir / "planA_path_summary.json"
    pB_f = args.field_dir / "planB_path_summary.json"
    planA_path = json.loads(pA_f.read_text(encoding="utf-8")) if pA_f.is_file() else None
    planB_path = json.loads(pB_f.read_text(encoding="utf-8")) if pB_f.is_file() else None

    args.out.mkdir(parents=True, exist_ok=True)
    export_field_2d_figures(npz, args.out)
    export_tables(field_sum, planA_path, planB_path, args.out)
    render_realistic_videos(npz, args.out, preview_dir=args.preview_dir)

    _maybe_copy(args.out / "figures_2d" / "03_blackout_Z2L_off15mm.png", args.preview_dir, "field_2d_03_blackout_Z2L.png")
    _maybe_copy(args.out / "figures_2d" / "04_oil_slick_bend90_response.png", args.preview_dir, "field_2d_04_oil_slick.png")
    _maybe_copy(args.out / "figures_2d" / "06_pipe_to_gravel_transition.png", args.preview_dir, "field_2d_06_pipe_to_gravel.png")
    print(f"Exported realistic field thesis suite -> {args.out}")


if __name__ == "__main__":
    main()
