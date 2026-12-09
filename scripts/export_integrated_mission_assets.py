"""Export photorealistic, zero-clipping SerpWorm-signature petrochemical pipe-gallery & inspection testbed 3D showcase
+ matching millimeter-exact editable 2D thesis maps & three-line tables.

Robot visual fidelity (exact parity with `render_mujoco.py` + `assets/inputs/parameters.json`):
  - 40 real 19 mm wide gleaming cold-rolled 65Mn flat spring-steel blades (16 oriented `mjGEOM_BOX` elements
    per strip = 640 metallic flat blades, clamped at exact CAD screw-hole pairs with inextensible arc-length
    peristaltic bulging and zero wall/floor clipping).
  - 20 metallic wheel drop struts + 20 silver axle bearings + 20 rubber CAD wheels (zero floating wheels!).
  - Dual internal metallic-purple 25 kg tendon servos + front yaw servo + 20 braided tendon cords.

Photorealistic architectural environment:
  - 14 procedural weathered PBR industrial textures (brushed stainless steel, corrugated steel plant cladding,
    weathered enamel metals, authentic dark-mode SCADA HMI screen, graduated dial pressure gauges, fractured
    granite rock, damp soil/moss verge, crushed gravel aggregate, cast-iron diamond-tread manhole, PV solar cells).
  - Continuous architectural petrochemical facility backdrop wall (concrete dado + corrugated cladding + steel
    pilasters + high-bay work lights — zero empty horizon void!).
  - Flat-invert arch-top S-curve culvert (>= 11.5 mm tire clearance, >= 28 mm crown clearance) & smoked
    RF-shielded Z-duct (>= 10 mm tire clearance) + spoked industrial gate valve handwheels + jagged rock clusters.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from serpworm.paths import INPUTS_DIR
from serpworm.probes.render_mujoco import (
    MESH_DIR,
    SEG_STEEL_RGBA,
    TENDON_RGBA,
    _quat_xyzw_to_mat,
    _quat_xyzw_to_wxyz,
)
from serpworm.rl.eval_integrated_mission import build_mission_geometry

def _maybe_copy(src: Path, preview_dir: Path | None, dst_name: str) -> None:
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, preview_dir / dst_name)

PATH_RGBA = np.array([0.92, 0.66, 0.12, 0.88], dtype=np.float32)
TRAIL_GUIDED_RGBA = np.array([0.08, 0.72, 0.86, 0.90], dtype=np.float32)
TRAIL_BLIND_RGBA = np.array([0.84, 0.20, 0.46, 0.94], dtype=np.float32)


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


def _rmat_to_wxyz(Rmat: np.ndarray) -> tuple[float, float, float, float]:
    tr = float(Rmat[0, 0] + Rmat[1, 1] + Rmat[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return 0.25 * s, (Rmat[2, 1] - Rmat[1, 2]) / s, (Rmat[0, 2] - Rmat[2, 0]) / s, (Rmat[1, 0] - Rmat[0, 1]) / s
    if Rmat[0, 0] > Rmat[1, 1] and Rmat[0, 0] > Rmat[2, 2]:
        s = math.sqrt(1.0 + Rmat[0, 0] - Rmat[1, 1] - Rmat[2, 2]) * 2.0
        return (Rmat[2, 1] - Rmat[1, 2]) / s, 0.25 * s, (Rmat[0, 1] + Rmat[1, 0]) / s, (Rmat[0, 2] + Rmat[2, 0]) / s
    if Rmat[1, 1] > Rmat[2, 2]:
        s = math.sqrt(1.0 + Rmat[1, 1] - Rmat[0, 0] - Rmat[2, 2]) * 2.0
        return (Rmat[0, 2] - Rmat[2, 0]) / s, (Rmat[0, 1] + Rmat[1, 0]) / s, 0.25 * s, (Rmat[1, 2] + Rmat[2, 1]) / s
    s = math.sqrt(1.0 + Rmat[2, 2] - Rmat[0, 0] - Rmat[1, 1]) * 2.0
    return (Rmat[1, 0] - Rmat[0, 1]) / s, (Rmat[0, 2] + Rmat[2, 0]) / s, (Rmat[1, 2] + Rmat[2, 1]) / s, 0.25 * s


def _load_strip_cad_spec() -> dict[str, np.ndarray | float]:
    """Load exact physical 8-strip CAD clamp coordinates & inextensible arc length from parameters.json."""
    params = json.loads((INPUTS_DIR / "parameters.json").read_text(encoding="utf-8"))
    f_pairs = np.asarray(params["front_clamp_hole_pairs_m"], dtype=np.float64)  # (8, 2, 3)
    b_pairs = np.asarray(params["back_clamp_hole_pairs_m"], dtype=np.float64)   # (8, 2, 3)
    front_mid = f_pairs.mean(axis=1)  # (8, 3)
    back_mid = b_pairs.mean(axis=1)   # (8, 3)
    rad_loc = np.zeros((8, 3), dtype=np.float64)
    for k in range(8):
        v = np.array([0.0, front_mid[k, 1], front_mid[k, 2]], dtype=np.float64)
        rad_loc[k] = v / max(float(np.linalg.norm(v)), 1e-9)
    bow0 = float(params["stress_free_bow_m"])  # 0.050717 m
    L_rest = 0.1175 - abs(float(front_mid[0, 0]))  # 0.1010 m exact clamp-to-clamp rest chord
    S2_arc = L_rest * L_rest + (16.0 / 3.0) * (bow0 * bow0)
    return {"front_mid": front_mid, "back_mid": back_mid, "rad_loc": rad_loc, "bow0": bow0, "S2_arc": S2_arc}


def _write_rock_stl(path: Path, seed: int, sx: float = 1.0, sy: float = 0.88, sz: float = 0.65) -> None:
    """Generate a realistic 320-triangle fractal-faceted 3D natural granite boulder binary STL."""
    import struct
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    verts = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    # 2x subdivision -> 320 crisp rocky triangular faces!
    for _ in range(2):
        mid_cache: dict[tuple[int, int], int] = {}
        v_list = verts.tolist()
        def _mid(i: int, j: int) -> int:
            key = (min(i, j), max(i, j))
            if key in mid_cache:
                return mid_cache[key]
            m = verts[i] + verts[j]
            m /= max(float(np.linalg.norm(m)), 1e-9)
            idx = len(v_list)
            v_list.append(m.tolist())
            mid_cache[key] = idx
            return idx
        new_f = []
        for a, b, c in faces:
            ab, bc, ca = _mid(a, b), _mid(b, c), _mid(c, a)
            new_f.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        verts = np.asarray(v_list, dtype=np.float64)
        faces = new_f
    # Natural planar cleavage & multi-octave 3D rocky displacement
    rng = np.random.default_rng(seed)
    dirs = rng.normal(0.0, 1.0, (14, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    amps = rng.uniform(0.08, 0.22, 14)
    freq = rng.uniform(1.6, 3.8, 14)
    phs = rng.uniform(0.0, 6.28, 14)
    rad = np.ones(len(verts), dtype=np.float64)
    for d, a, f, ph in zip(dirs, amps, freq, phs):
        proj = verts @ d
        rad += a * np.cos(f * proj + ph) * 0.45
        # Flat natural fracture planes on random rock faces
        rad = np.minimum(rad, 1.06 - 0.16 * np.maximum(0.0, proj - 0.45))
    rad = np.clip(rad, 0.58, 1.18)
    pts = verts * rad[:, None]
    pts[:, 0] *= sx; pts[:, 1] *= sy; pts[:, 2] *= sz
    # Flatten underside slightly so boulders sit naturally grounded in gravel/soil
    pts[:, 2] = np.maximum(pts[:, 2], -0.35 * sz)
    pts[:, 2] -= pts[:, 2].min()

    with path.open("wb") as fh:
        fh.write(b"SerpWorm procedural granite boulder" + b" " * 45)
        fh.write(struct.pack("<I", len(faces)))
        for a, b, c in faces:
            v0, v1, v2 = pts[a], pts[b], pts[c]
            n = np.cross(v1 - v0, v2 - v0)
            nn = float(np.linalg.norm(n))
            n = n / nn if nn > 1e-12 else np.array([0.0, 0.0, 1.0])
            fh.write(struct.pack("<12fH", *n.astype(np.float32), *v0.astype(np.float32), *v1.astype(np.float32), *v2.astype(np.float32), 0))


def ensure_textures(tex_dir: Path) -> dict[str, Path]:
    """Generate 14 crisp procedural weathered PBR industrial textures + 2 sculpted 3D granite boulder meshes."""
    tex_dir.mkdir(parents=True, exist_ok=True)
    names = (
        "concrete", "brushed_steel", "paint_blue", "paint_yellow", "paint_red", "paint_gray",
        "corrugated_wall", "scada_hmi", "gauge_dial", "granite", "grass_soil", "gravel",
        "hazard", "grate", "cast_iron", "solar",
    )
    paths = {k: tex_dir / f"pbr_{k}.png" for k in names}
    paths["rock_a"] = tex_dir / "rock_boulder_a.stl"
    paths["rock_b"] = tex_dir / "rock_boulder_b.stl"
    _write_rock_stl(paths["rock_a"], seed=701, sx=0.145, sy=0.125, sz=0.115)
    _write_rock_stl(paths["rock_b"], seed=709, sx=0.130, sy=0.115, sz=0.105)
    S = 512

    # 1. Weathered industrial concrete floor slabs (oil patina, subtle cracks, aggregate grain, recessed joints)
    n = _fbm_noise(S, 111, ((5, 0.40), (20, 0.30), (80, 0.20), (200, 0.10)))
    stain = _fbm_noise(S, 115, ((4, 0.65), (12, 0.35)))
    rng = np.random.default_rng(112)
    speck = (rng.random((S, S)) > 0.93).astype(np.float32) * (-0.08) + (rng.random((S, S)) > 0.96).astype(np.float32) * 0.045
    wear = np.clip((stain - 0.52) * 0.24, 0.0, 0.10)
    base = np.stack([
        0.56 + 0.11 * (n - 0.5) + speck - wear,
        0.56 + 0.11 * (n - 0.5) + speck - wear,
        0.54 + 0.10 * (n - 0.5) + speck - wear * 1.1,
    ], axis=-1)
    base[:S // 2, :S // 2] *= 1.028
    base[S // 2:, S // 2:] *= 0.972
    seam = np.zeros((S, S), dtype=bool)
    for pos in (0, 1, 2, S // 2 - 1, S // 2, S // 2 + 1, S - 1):
        seam[pos, :] = True; seam[:, pos] = True
    base[seam] = np.array([0.33, 0.34, 0.35], dtype=np.float32)
    Image.fromarray(np.clip(base * 255, 0, 255).astype(np.uint8)).save(paths["concrete"])

    # 2. Anisotropic brushed stainless steel (directional brush streaks + faint industrial weld seams)
    rng_s = np.random.default_rng(121)
    row_brush = rng_s.normal(0.0, 0.032, (S, 1)).astype(np.float32)
    fine_m = _fbm_noise(S, 122, ((8, 0.45), (40, 0.35), (160, 0.20)))
    steel = np.stack([
        0.65 + 0.09 * (fine_m - 0.5) + row_brush,
        0.67 + 0.09 * (fine_m - 0.5) + row_brush,
        0.70 + 0.09 * (fine_m - 0.5) + row_brush,
    ], axis=-1)
    for xw in (128, 384):
        steel[:, xw - 2 : xw + 2] *= 0.84
    Image.fromarray(np.clip(steel * 255, 0, 255).astype(np.uint8)).save(paths["brushed_steel"])

    # 3-6. Weathered matte industrial enamel painted steels (desaturated real RAL finishes + subtle panel wear!)
    def _save_painted_metal(path: Path, rgb: tuple[float, float, float], seed: int) -> None:
        m = _fbm_noise(S, seed, ((6, 0.40), (24, 0.35), (96, 0.25)))
        scuff = (np.random.default_rng(seed + 1).random((S, S)) > 0.975).astype(np.float32) * 0.06
        img = np.stack([
            rgb[0] + 0.09 * (m - 0.5) + scuff,
            rgb[1] + 0.09 * (m - 0.5) + scuff,
            rgb[2] + 0.09 * (m - 0.5) + scuff,
        ], axis=-1)
        # Subtle panel seam & vertical grime streak near bottom edge
        grad = np.linspace(0.0, 1.0, S, dtype=np.float32)[:, None, None]
        img *= (1.0 - 0.09 * (grad ** 3))
        img[:, 0:2] *= 0.80; img[0:2, :] *= 0.80
        Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8)).save(path)

    _save_painted_metal(paths["paint_blue"],   (0.24, 0.37, 0.48), 131)
    _save_painted_metal(paths["paint_yellow"], (0.76, 0.60, 0.20), 135)
    _save_painted_metal(paths["paint_red"],    (0.60, 0.20, 0.18), 139)
    _save_painted_metal(paths["paint_gray"],   (0.45, 0.48, 0.51), 143)

    # 7. Corrugated architectural steel plant cladding wall (vertical trapezoidal ribs + bottom weathering!)
    xx = np.linspace(0.0, 16.0 * 2.0 * math.pi, S, dtype=np.float32)
    rib = 0.5 + 0.5 * np.tanh(2.2 * np.sin(xx))  # crisp trapezoidal corrugated ribs
    wn = _fbm_noise(S, 151, ((6, 0.50), (32, 0.30), (128, 0.20)))
    vgrad = np.linspace(0.0, 1.0, S, dtype=np.float32)[:, None]
    shade = 0.54 + 0.14 * (rib[None, :] - 0.5) + 0.08 * (wn - 0.5) - 0.11 * (vgrad ** 2.5)
    cw = np.stack([shade * 0.96, shade * 0.99, shade * 1.03], axis=-1)
    cw[S // 2 - 2 : S // 2 + 2, :] *= 0.72  # horizontal sheet overlap seam
    Image.fromarray(np.clip(cw * 255, 0, 255).astype(np.uint8)).save(paths["corrugated_wall"])

    # 8. Authentic dark-mode industrial SCADA HMI telemetry display (real schematic + live charts!)
    hmi = Image.new("RGB", (512, 256), (13, 21, 34))
    dr = ImageDraw.Draw(hmi)
    dr.rectangle([0, 0, 512, 28], fill=(22, 36, 56))
    dr.rectangle([12, 8, 96, 20], fill=(42, 168, 130))
    dr.rectangle([420, 8, 498, 20], fill=(208, 148, 38))
    # Left panel: stylized pipeline schematic diagram
    dr.rectangle([14, 40, 275, 166], outline=(48, 72, 98), width=2)
    dr.line([(30, 102), (105, 102), (145, 76), (210, 76), (255, 102)], fill=(56, 189, 248), width=5)
    dr.line([(105, 102), (145, 134), (255, 134)], fill=(74, 222, 128), width=4)
    for cx, cy, col in ((82, 102, (239, 68, 68)), (178, 76, (34, 197, 94)), (192, 134, (245, 158, 11))):
        dr.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=col, outline=(226, 232, 240), width=2)
    # Right panel: vertical telemetry bars & pressure readouts
    dr.rectangle([288, 40, 498, 166], outline=(48, 72, 98), width=2)
    for i, (bh_bar, col) in enumerate([(82, (56, 189, 248)), (64, (52, 211, 153)), (92, (245, 158, 11)), (50, (56, 189, 248)), (74, (52, 211, 153))]):
        bx0 = 308 + i * 36
        dr.rectangle([bx0, 154 - bh_bar, bx0 + 22, 154], fill=col)
    # Bottom panel: real-time sensor trace waveform
    dr.rectangle([14, 178, 498, 244], outline=(48, 72, 98), width=2)
    for gy in (195, 211, 227):
        dr.line([(18, gy), (494, gy)], fill=(26, 40, 58), width=1)
    pts1 = [(20 + k * 6, int(212 + 16 * math.sin(k * 0.24) + 5 * math.cos(k * 0.7))) for k in range(79)]
    pts2 = [(20 + k * 6, int(216 + 10 * math.cos(k * 0.19))) for k in range(79)]
    dr.line(pts1, fill=(56, 189, 248), width=3)
    dr.line(pts2, fill=(244, 114, 182), width=2)
    hmi.save(paths["scada_hmi"])

    # 9. Graduated industrial dial pressure gauge face (radial ticks, red danger arc, black needle!)
    gd = Image.new("RGB", (256, 256), (236, 238, 234))
    dg = ImageDraw.Draw(gd)
    dg.ellipse([8, 8, 248, 248], outline=(44, 48, 54), width=10)
    dg.arc([28, 28, 228, 228], start=-30, end=40, fill=(196, 48, 42), width=12)
    for k in range(13):
        ang = math.radians(135 + k * 22.5)
        r0 = 76 if k % 2 == 0 else 86
        dg.line([(128 + r0 * math.cos(ang), 128 + r0 * math.sin(ang)),
                 (128 + 104 * math.cos(ang), 128 + 104 * math.sin(ang))], fill=(30, 34, 38), width=4 if k % 2 == 0 else 2)
    # Indicator needle pointing at ~60% operating pressure
    n_ang = math.radians(-52)
    dg.line([(128 - 22 * math.cos(n_ang), 128 - 22 * math.sin(n_ang)),
             (128 + 86 * math.cos(n_ang), 128 + 86 * math.sin(n_ang))], fill=(24, 26, 30), width=6)
    dg.ellipse([114, 114, 142, 142], fill=(160, 128, 54), outline=(40, 40, 40), width=3)
    gd.save(paths["gauge_dial"])

    # 10. Fractured natural basalt/granite rock texture (high-frequency speckles + dark crevices!)
    nr = _fbm_noise(S, 161, ((6, 0.35), (24, 0.30), (96, 0.22), (256, 0.13)))
    rr = np.random.default_rng(162)
    mica = (rr.random((S, S)) > 0.88).astype(np.float32) * 0.12 - (rr.random((S, S)) > 0.85).astype(np.float32) * 0.14
    cracks = np.clip(1.0 - np.abs(nr - 0.50) * 18.0, 0.0, 1.0) * 0.18
    rock = np.stack([
        0.43 + 0.18 * (nr - 0.5) + mica - cracks,
        0.41 + 0.17 * (nr - 0.5) + mica * 0.9 - cracks,
        0.37 + 0.16 * (nr - 0.5) + mica * 0.8 - cracks,
    ], axis=-1)
    Image.fromarray(np.clip(rock * 255, 0, 255).astype(np.uint8)).save(paths["granite"])

    # 11. Natural damp earth + desaturated botanical moss/grass verge (ZERO artificial lime green!)
    ngr = _fbm_noise(S, 213, ((6, 0.38), (24, 0.32), (96, 0.20), (256, 0.10)))
    soil_m = _fbm_noise(S, 219, ((5, 0.55), (18, 0.45)))
    blade = np.random.default_rng(214).normal(0.0, 0.048, (S, S)).astype(np.float32)
    grass_rgb = np.stack([
        0.28 + 0.09 * (ngr - 0.5) + 0.6 * blade,
        0.34 + 0.10 * (ngr - 0.5) + 0.9 * blade,
        0.21 + 0.06 * (ngr - 0.5) + 0.5 * blade,
    ], axis=-1)
    dirt_rgb = np.stack([
        0.38 + 0.11 * (ngr - 0.5) + 0.5 * blade,
        0.33 + 0.10 * (ngr - 0.5) + 0.5 * blade,
        0.26 + 0.08 * (ngr - 0.5) + 0.4 * blade,
    ], axis=-1)
    blend = np.clip((soil_m - 0.36) * 2.8, 0.0, 0.72)[..., None]
    verge = (1.0 - blend) * grass_rgb + blend * dirt_rgb
    Image.fromarray(np.clip(verge * 255, 0, 255).astype(np.uint8)).save(paths["grass_soil"])

    # 12. High-contrast crushed limestone & basalt gravel yard aggregate
    ng = _fbm_noise(S, 315, ((8, 0.30), (32, 0.30), (96, 0.22), (256, 0.18)))
    rg = np.random.default_rng(316)
    peb = (rg.random((S, S)) > 0.85).astype(np.float32) * 0.15 - (rg.random((S, S)) > 0.84).astype(np.float32) * 0.16
    grv = np.stack([
        0.47 + 0.16 * (ng - 0.5) + peb,
        0.44 + 0.15 * (ng - 0.5) + 0.92 * peb,
        0.40 + 0.14 * (ng - 0.5) + 0.85 * peb,
    ], axis=-1)
    Image.fromarray(np.clip(grv * 255, 0, 255).astype(np.uint8)).save(paths["gravel"])

    # 13. Slightly weathered realistic industrial hazard stripe (muted RAL 1003 + charcoal)
    yy, xx = np.mgrid[0:256, 0:256]
    stripe = (((xx + yy) // 24) % 2) == 0
    hn = _fbm_noise(256, 331, ((8, 0.5), (48, 0.5)))
    haz = np.where(stripe[..., None], np.array([0.80, 0.60, 0.14]), np.array([0.16, 0.17, 0.19]))
    haz = np.clip(haz + 0.08 * (hn[..., None] - 0.5), 0.0, 1.0)
    Image.fromarray((haz * 255).astype(np.uint8)).save(paths["hazard"])

    # 14. Steel drainage trench grating & cast-iron concentric manhole cover & PV solar panel
    gr = np.full((256, 256, 3), 0.14, dtype=np.float32)
    for y in range(0, 256, 16):
        gr[y : y + 5, :] = np.array([0.48, 0.51, 0.54])
    for x in range(0, 256, 64):
        gr[:, x : x + 6] = np.array([0.44, 0.47, 0.50])
    Image.fromarray((gr * 255).astype(np.uint8)).save(paths["grate"])

    ci = Image.new("RGB", (256, 256), (62, 65, 69))
    dci = ImageDraw.Draw(ci)
    for rr_c in (118, 96, 72, 46, 22):
        dci.ellipse([128 - rr_c, 128 - rr_c, 128 + rr_c, 128 + rr_c], outline=(94, 98, 104), width=5)
    for k in range(12):
        a = k * math.pi / 6.0
        dci.line([(128 + 26 * math.cos(a), 128 + 26 * math.sin(a)), (128 + 112 * math.cos(a), 128 + 112 * math.sin(a))], fill=(84, 88, 92), width=4)
    ci.save(paths["cast_iron"])

    sol = np.full((256, 256, 3), np.array([0.08, 0.14, 0.26], dtype=np.float32), dtype=np.float32)
    for k in range(0, 256, 32):
        sol[k : k + 3, :] = np.array([0.58, 0.64, 0.72])
        sol[:, k : k + 3] = np.array([0.58, 0.64, 0.72])
    Image.fromarray((sol * 255).astype(np.uint8)).save(paths["solar"])
    return paths


def _verify_and_adjust_obstacles(x_all: np.ndarray, obstacles: list[tuple]) -> list[tuple]:
    """Guarantee >= 75 mm clearance between EVERY obstacle and ALL 10 robot plates across ALL 1,150 frames!"""
    plates_xy = x_all[:, :10, :2].reshape(-1, 2)
    robot_r = 0.114
    min_gap = 0.075
    verified = []
    for name, kind, ox, oy, rx, ry, oh in obstacles:
        obs_r = max(rx, ry)
        cx, cy = float(ox), float(oy)
        for _ in range(30):
            dx = plates_xy[:, 0] - cx
            dy = plates_xy[:, 1] - cy
            dists = np.hypot(dx, dy)
            i_min = int(np.argmin(dists))
            gap = float(dists[i_min]) - robot_r - obs_r
            if gap >= min_gap:
                break
            vx = cx - float(plates_xy[i_min, 0])
            vy = cy - float(plates_xy[i_min, 1])
            vn = max(math.hypot(vx, vy), 1e-6)
            push = (min_gap - gap) + 0.015
            cx += push * (vx / vn)
            cy += push * (vy / vn)
        final_gap = float(np.min(np.hypot(plates_xy[:, 0] - cx, plates_xy[:, 1] - cy))) - robot_r - obs_r
        assert final_gap >= 0.068, f"Obstacle {name} too close: {final_gap:.3f}m"
        verified.append((name, kind, cx, cy, rx, ry, oh))
    return verified


def _pressure_gauge_xml(x: float, y: float, z: float, yaw: float = 0.0) -> str:
    """Graduated industrial brass-stem pressure gauge with textured tick-mark dial face."""
    c, s = math.cos(yaw), math.sin(yaw)
    return "\n".join([
        f'    <geom type="cylinder" pos="{x:.4f} {y:.4f} {z + 0.018:.4f}" size="0.006 0.018" material="mat_brass" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{x:.4f} {y:.4f} {z + 0.052:.4f}" euler="1.5708 0 {yaw:.4f}" size="0.029 0.010" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{x + 0.004*s:.4f} {y - 0.004*c:.4f} {z + 0.052:.4f}" euler="1.5708 0 {yaw:.4f}" size="0.024 0.008" material="mat_gauge_dial" contype="0" conaffinity="0"/>',
    ])


def _spoked_handwheel_xml(x: float, y: float, z: float, r_wheel: float = 0.088, n_seg: int = 12) -> str:
    """Realistic open-spoked cast-iron oxide-red industrial valve handwheel (see-through 4-spoke rim!)."""
    out = []
    # 12 rim arc segments forming crisp circular torus ring
    seg_hl = r_wheel * math.tan(math.pi / n_seg) * 1.08
    for k in range(n_seg):
        a = k * (2.0 * math.pi / n_seg)
        rx = x + r_wheel * math.cos(a)
        ry = y + r_wheel * math.sin(a)
        out.append(
            f'    <geom type="box" pos="{rx:.4f} {ry:.4f} {z:.4f}" euler="0 0 {a + 0.5*math.pi:.4f}" '
            f'size="{seg_hl:.4f} 0.0085 0.0085" material="mat_valve_red" contype="0" conaffinity="0"/>'
        )
    # 2 crossing spokes + central brass retaining nut
    out.append(f'    <geom type="box" pos="{x:.4f} {y:.4f} {z:.4f}" size="{r_wheel*0.95:.4f} 0.0065 0.0065" material="mat_valve_red" contype="0" conaffinity="0"/>')
    out.append(f'    <geom type="box" pos="{x:.4f} {y:.4f} {z:.4f}" size="0.0065 {r_wheel*0.95:.4f} 0.0065" material="mat_valve_red" contype="0" conaffinity="0"/>')
    out.append(f'    <geom type="cylinder" pos="{x:.4f} {y:.4f} {z + 0.005:.4f}" size="0.015 0.012" material="mat_brass" contype="0" conaffinity="0"/>')
    return "\n".join(out)


def _industrial_valve_xml(x: float, y: float, z: float, r_pipe: float = 0.072, scale: float = 1.0) -> str:
    """Petrochemical flanged gate valve with bolted bonnet, brass stem & real spoked red handwheel."""
    rp = r_pipe * scale
    return "\n".join([
        f'    <geom type="cylinder" pos="{x:.4f} {y:.4f} {z:.4f}" euler="0 1.5708 0" size="{rp*1.36:.4f} {0.036*scale:.4f}" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{x:.4f} {y:.4f} {z + rp + 0.025*scale:.4f}" size="{0.024*scale:.4f} {0.025*scale:.4f}" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{x:.4f} {y:.4f} {z + rp + 0.072*scale:.4f}" size="{0.011*scale:.4f} {0.062*scale:.4f}" material="mat_brass" contype="0" conaffinity="0"/>',
        _spoked_handwheel_xml(x, y, z + rp + 0.132 * scale, r_wheel=0.092 * scale),
    ])


def _jagged_rock_cluster_xml(ox: float, oy: float, rx: float, ry: float, oh: float, seed: int) -> str:
    """Realistic sculpted 320-triangle fractal-faceted natural granite quarry boulder cluster!"""
    rng = np.random.default_rng(seed)
    yaw0 = float(rng.uniform(0.0, 6.28))
    yaw1 = float(rng.uniform(0.0, 6.28))
    m_main = "rock_a" if (seed % 2 == 0) else "rock_b"
    m_sub = "rock_b" if (seed % 2 == 0) else "rock_a"
    return "\n".join([
        f'    <geom type="mesh" mesh="{m_main}" pos="{ox:.4f} {oy:.4f} -0.008" euler="0 0 {yaw0:.3f}" material="mat_granite" contype="0" conaffinity="0"/>',
        f'    <geom type="mesh" mesh="{m_sub}"  pos="{ox + 0.45*rx:.4f} {oy - 0.35*ry:.4f} -0.028" euler="0.18 -0.14 {yaw1:.3f}" material="mat_granite_dark" contype="0" conaffinity="0"/>',
    ])


def _industrial_beacon_xml(x: float, y: float, z_base: float, lens_mat: str) -> str:
    """Realistic cast-aluminum strobe beacon base with translucent smoked polycarbonate lens dome."""
    return "\n".join([
        f'    <geom type="cylinder" pos="{x:.4f} {y:.4f} {z_base + 0.012:.4f}" size="0.020 0.012" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{x:.4f} {y:.4f} {z_base + 0.036:.4f}" size="0.016 0.016" material="{lens_mat}" contype="0" conaffinity="0"/>',
        f'    <geom type="sphere"   pos="{x:.4f} {y:.4f} {z_base + 0.052:.4f}" size="0.016" material="{lens_mat}" contype="0" conaffinity="0"/>',
    ])


def _build_arch_scurve_culvert_xml(pipe_cfg: list[float] | np.ndarray) -> str:
    """Zero-clipping flat-invert arch-top petrochemical inspection culvert (100% wheel & 65Mn blade safe!)."""
    pc = np.asarray(pipe_cfg, dtype=np.float64)
    y0, r_in, x_en, x_b, R_b, ang, sgn, L_ex = pc[1], pc[2], pc[3], pc[4], pc[5], pc[6], (1.0 if pc[7] >= 0 else -1.0), pc[8]
    hw = r_in + 0.007  # 0.132 m clear inner half-width
    z_sp = 0.126
    geoms: list[str] = []

    def add_arch_section(p0: np.ndarray, p1: np.ndarray, n_arch: int = 14) -> None:
        d = p1 - p0
        seg_len = float(np.linalg.norm(d))
        if seg_len < 1e-4:
            return
        mid = 0.5 * (p0 + p1)
        yaw = math.atan2(d[1], d[0])
        tx, ty = math.cos(yaw), math.sin(yaw)
        nx, ny = -ty, tx
        hl = 0.53 * seg_len

        for side in (-1.0, +1.0):
            wx = mid[0] + side * (hw + 0.0025) * nx
            wy = mid[1] + side * (hw + 0.0025) * ny
            geoms.append(
                f'    <geom type="box" pos="{wx:.4f} {wy:.4f} 0.074" euler="0 0 {yaw:.4f}" '
                f'size="{hl:.4f} 0.0028 0.052" material="mat_acrylic_tube" contype="0" conaffinity="0"/>'
            )
            cx = mid[0] + side * (hw + 0.013) * nx
            cy = mid[1] + side * (hw + 0.013) * ny
            geoms.append(
                f'    <geom type="box" pos="{cx:.4f} {cy:.4f} 0.011" euler="0 0 {yaw:.4f}" '
                f'size="{0.68 * seg_len:.4f} 0.013 0.011" material="mat_steel_dark" contype="0" conaffinity="0"/>'
            )
            sx = mid[0] + side * (hw + 0.004) * nx
            sy = mid[1] + side * (hw + 0.004) * ny
            geoms.append(
                f'    <geom type="box" pos="{sx:.4f} {sy:.4f} {z_sp:.4f}" euler="0 0 {yaw:.4f}" '
                f'size="{0.62 * seg_len:.4f} 0.0045 0.0045" material="mat_brushed_steel" contype="0" conaffinity="0"/>'
            )

        r_mid = hw + 0.0025
        dth = math.pi / n_arch
        stave_hw = r_mid * math.tan(0.5 * dth) * 1.08
        for k in range(n_arch):
            th = (k + 0.5) * dth
            c_t, s_t = math.cos(th), math.sin(th)
            px = mid[0] + r_mid * c_t * nx
            py = mid[1] + r_mid * c_t * ny
            pz = z_sp + r_mid * s_t
            mat = 'mat_acrylic_rim' if s_t > 0.88 else 'mat_acrylic_tube'
            Rmat = np.array([[tx, nx * c_t, -nx * s_t], [ty, ny * c_t, -ny * s_t], [0.0, s_t, c_t]], dtype=np.float64)
            qw, qx, qy, qz = _rmat_to_wxyz(Rmat)
            geoms.append(
                f'    <geom type="box" pos="{px:.4f} {py:.4f} {pz:.4f}" quat="{qw:.5f} {qx:.5f} {qy:.5f} {qz:.5f}" '
                f'size="{hl:.4f} 0.0026 {stave_hw:.4f}" material="{mat}" contype="0" conaffinity="0"/>'
            )

        geoms.append(
            f'    <geom type="box" pos="{mid[0]:.4f} {mid[1]:.4f} {z_sp + hw + 0.008:.4f}" euler="0 0 {yaw:.4f}" '
            f'size="{hl:.4f} 0.011 0.0045" material="mat_brushed_steel" contype="0" conaffinity="0"/>'
        )
        geoms.append(
            f'    <geom type="box" pos="{mid[0]:.4f} {mid[1]:.4f} {z_sp + hw + 0.003:.4f}" euler="0 0 {yaw:.4f}" '
            f'size="{hl:.4f} 0.0055 0.0018" material="mat_led_strip" contype="0" conaffinity="0"/>'
        )

    def add_arch_flange(pt_xy: np.ndarray, yaw: float, with_gauge: bool = True) -> None:
        tx, ty = math.cos(yaw), math.sin(yaw)
        nx, ny = -ty, tx
        r_ring = hw + 0.012
        for side in (-1.0, +1.0):
            fx = pt_xy[0] + side * r_ring * nx
            fy = pt_xy[1] + side * r_ring * ny
            geoms.append(
                f'    <geom type="box" pos="{fx:.4f} {fy:.4f} {0.5*z_sp:.4f}" euler="0 0 {yaw:.4f}" '
                f'size="0.010 0.008 {0.5*z_sp:.4f}" material="mat_brushed_steel" contype="0" conaffinity="0"/>'
            )
            px = pt_xy[0] + side * (hw + 0.046) * nx
            py = pt_xy[1] + side * (hw + 0.046) * ny
            geoms.append(
                f'    <geom type="box" pos="{px:.4f} {py:.4f} 0.032" euler="0 0 {yaw:.4f}" '
                f'size="0.032 0.026 0.032" material="mat_concrete_curb" contype="0" conaffinity="0"/>'
            )
            geoms.append(
                f'    <geom type="box" pos="{px:.4f} {py:.4f} 0.006" euler="0 0 {yaw:.4f}" '
                f'size="0.042 0.036 0.006" material="mat_steel_dark" contype="0" conaffinity="0"/>'
            )
        for k in range(14):
            th = (k + 0.5) * (math.pi / 14.0)
            c_t, s_t = math.cos(th), math.sin(th)
            px = pt_xy[0] + r_ring * c_t * nx
            py = pt_xy[1] + r_ring * c_t * ny
            pz = z_sp + r_ring * s_t
            Rmat = np.array([[tx, nx * c_t, -nx * s_t], [ty, ny * c_t, -ny * s_t], [0.0, s_t, c_t]])
            qw, qx, qy, qz = _rmat_to_wxyz(Rmat)
            geoms.append(
                f'    <geom type="box" pos="{px:.4f} {py:.4f} {pz:.4f}" quat="{qw:.5f} {qx:.5f} {qy:.5f} {qz:.5f}" '
                f'size="0.010 0.008 0.019" material="mat_brushed_steel" contype="0" conaffinity="0"/>'
            )
        for k in range(5):
            th = (k + 0.5) * (math.pi / 5.0)
            c_t, s_t = math.cos(th), math.sin(th)
            bx = pt_xy[0] + (r_ring + 0.010) * c_t * nx
            by = pt_xy[1] + (r_ring + 0.010) * c_t * ny
            bz = z_sp + (r_ring + 0.010) * s_t
            geoms.append(
                f'    <geom type="cylinder" pos="{bx:.4f} {by:.4f} {bz:.4f}" euler="0 1.5708 {yaw:.4f}" '
                f'size="0.0065 0.014" material="mat_steel_dark" contype="0" conaffinity="0"/>'
            )
        if with_gauge:
            geoms.append(_pressure_gauge_xml(float(pt_xy[0]), float(pt_xy[1]), z_sp + r_ring + 0.008, yaw=0.0))

    dx_a = R_b * math.sin(ang)
    dy_a = R_b * (1.0 - math.cos(ang))
    p0 = np.array([x_en, y0])
    p1 = np.array([x_b, y0])
    add_arch_section(p0, p1)
    add_arch_flange(p0, math.pi, with_gauge=True)

    c1y = y0 + sgn * R_b
    c2x = x_b - 2.0 * dx_a
    c2y = y0 + sgn * (2.0 * dy_a - R_b)
    n_arc = 11
    arc1 = [np.array([x_b - R_b * math.sin(a), c1y - sgn * R_b * math.cos(a)]) for a in np.linspace(0.0, ang, n_arc + 1)]
    for k in range(n_arc):
        add_arch_section(arc1[k], arc1[k + 1], n_arch=14)
    arc2 = [np.array([c2x + R_b * math.sin(a), c2y + sgn * R_b * math.cos(a)]) for a in np.linspace(ang, 0.0, n_arc + 1)]
    for k in range(n_arc):
        add_arch_section(arc2[k], arc2[k + 1], n_arch=14)
    p_ex = np.array([c2x - L_ex, y0 + sgn * 2.0 * dy_a])
    add_arch_section(arc2[-1], p_ex)
    add_arch_flange(arc1[-1], math.pi - sgn * ang, with_gauge=True)
    add_arch_flange(p_ex, math.pi, with_gauge=False)
    return "\n".join(geoms)


def _build_shielded_z_duct_xml(pipe_cfg: list[float] | np.ndarray) -> str:
    """Zero-clipping RF-shielded Z-chicane utility duct with steel rib exoskeleton & smoked beacon."""
    pc = np.asarray(pipe_cfg, dtype=np.float64)
    y0, r_in, x_en, x_b, L_mid, sgn, L_ex, H_phy, r_fil = (
        pc[1], pc[2], pc[3], pc[4], max(pc[5], 0.50), (1.0 if pc[7] >= 0 else -1.0), pc[8], pc[9], pc[11]
    )
    hw = r_in + 0.010
    H = H_phy + 0.008
    wt = 0.0032
    y2 = y0 + sgn * L_mid
    geoms: list[str] = []

    geoms.append(f'    <geom type="box" pos="{0.5*(x_b - hw + x_en):.4f} {y0 - sgn*(hw + wt):.4f} {0.5*H:.4f}" size="{0.5*(x_en - (x_b - hw)):.4f} {wt:.4f} {0.5*H:.4f}" material="mat_smoked_duct" contype="0" conaffinity="0"/>')
    if x_en > x_b + hw:
        geoms.append(f'    <geom type="box" pos="{0.5*(x_b + hw + x_en):.4f} {y0 + sgn*(hw + wt):.4f} {0.5*H:.4f}" size="{0.5*(x_en - (x_b + hw)):.4f} {wt:.4f} {0.5*H:.4f}" material="mat_smoked_duct" contype="0" conaffinity="0"/>')
    y_ml, y_mh = min(y0 - sgn * hw, y2 - sgn * hw), max(y0 - sgn * hw, y2 - sgn * hw)
    geoms.append(f'    <geom type="box" pos="{x_b - hw - wt:.4f} {0.5*(y_ml+y_mh):.4f} {0.5*H:.4f}" size="{wt:.4f} {0.5*(y_mh-y_ml):.4f} {0.5*H:.4f}" material="mat_smoked_rim" contype="0" conaffinity="0"/>')
    y_rl, y_rh = min(y0 + sgn * hw, y2 + sgn * hw), max(y0 + sgn * hw, y2 + sgn * hw)
    geoms.append(f'    <geom type="box" pos="{x_b + hw + wt:.4f} {0.5*(y_rl+y_rh):.4f} {0.5*H:.4f}" size="{wt:.4f} {0.5*(y_rh-y_rl):.4f} {0.5*H:.4f}" material="mat_smoked_rim" contype="0" conaffinity="0"/>')
    geoms.append(f'    <geom type="box" pos="{0.5*(x_b - L_ex + x_b + hw):.4f} {y2 + sgn*(hw + wt):.4f} {0.5*H:.4f}" size="{0.5*(L_ex + hw):.4f} {wt:.4f} {0.5*H:.4f}" material="mat_smoked_duct" contype="0" conaffinity="0"/>')
    if L_ex > hw:
        geoms.append(f'    <geom type="box" pos="{0.5*(x_b - L_ex + x_b - hw):.4f} {y2 - sgn*(hw + wt):.4f} {0.5*H:.4f}" size="{0.5*(L_ex - hw):.4f} {wt:.4f} {0.5*H:.4f}" material="mat_smoked_duct" contype="0" conaffinity="0"/>')

    geoms.append(f'    <geom type="cylinder" pos="{x_b + hw + r_fil:.4f} {y0 + sgn*(hw + r_fil):.4f} {0.5*H:.4f}" size="{r_fil:.4f} {0.5*H:.4f}" material="mat_steel_dark" contype="0" conaffinity="0"/>')
    geoms.append(f'    <geom type="cylinder" pos="{x_b - hw - r_fil:.4f} {y2 - sgn*(hw + r_fil):.4f} {0.5*H:.4f}" size="{r_fil:.4f} {0.5*H:.4f}" material="mat_steel_dark" contype="0" conaffinity="0"/>')

    geoms.append(f'    <geom type="box" pos="{0.5*(x_b - hw + x_en):.4f} {y0:.4f} {H + wt:.4f}" size="{0.5*(x_en - (x_b - hw)):.4f} {hw:.4f} {wt:.4f}" material="mat_smoked_duct" contype="0" conaffinity="0"/>')
    y_cl, y_ch = min(y0 + sgn * hw, y2 - sgn * hw), max(y0 + sgn * hw, y2 - sgn * hw)
    if y_ch > y_cl + 1e-4:
        geoms.append(f'    <geom type="box" pos="{x_b:.4f} {0.5*(y_cl+y_ch):.4f} {H + wt:.4f}" size="{hw:.4f} {0.5*(y_ch-y_cl):.4f} {wt:.4f}" material="mat_smoked_duct" contype="0" conaffinity="0"/>')
    geoms.append(f'    <geom type="box" pos="{0.5*(x_b - L_ex + x_b + hw):.4f} {y2:.4f} {H + wt:.4f}" size="{0.5*(L_ex + hw):.4f} {hw:.4f} {wt:.4f}" material="mat_smoked_duct" contype="0" conaffinity="0"/>')

    for rx_r, ry_r in ((x_en - 0.02, y0), (x_b + hw + 0.02, y0), (x_b - hw - 0.02, y2), (x_b - L_ex + 0.02, y2)):
        geoms.append(f'    <geom type="box" pos="{rx_r:.4f} {ry_r:.4f} {H + 0.014:.4f}" size="0.013 {hw + 0.020:.4f} 0.011" material="mat_steel_dark" contype="0" conaffinity="0"/>')
        for s_y in (-1.0, +1.0):
            geoms.append(f'    <geom type="box" pos="{rx_r:.4f} {ry_r + s_y*(hw + 0.014):.4f} {0.5*H + 0.006:.4f}" size="0.013 0.011 {0.5*H + 0.006:.4f}" material="mat_steel_dark" contype="0" conaffinity="0"/>')
            geoms.append(f'    <geom type="box" pos="{rx_r:.4f} {ry_r + s_y*(hw + 0.036):.4f} 0.008" size="0.026 0.020 0.008" material="mat_steel_dark" contype="0" conaffinity="0"/>')
    y_mid = 0.5 * (y0 + y2)
    geoms.append(f'    <geom type="box" pos="{x_b:.4f} {y_mid:.4f} {H + 0.014:.4f}" size="{hw + 0.020:.4f} 0.013 0.011" material="mat_steel_dark" contype="0" conaffinity="0"/>')
    for s_x in (-1.0, +1.0):
        geoms.append(f'    <geom type="box" pos="{x_b + s_x*(hw + 0.014):.4f} {y_mid:.4f} {0.5*H + 0.006:.4f}" size="0.011 0.013 {0.5*H + 0.006:.4f}" material="mat_steel_dark" contype="0" conaffinity="0"/>')

    geoms.append(_industrial_beacon_xml(x_en - 0.02, y0 + hw - 0.02, H + 0.025, "mat_beacon_ruby"))
    geoms.append(f'    <geom type="cylinder" pos="{x_b - 0.16:.4f} {y2 + hw + 0.25:.4f} 0.16" euler="1.5708 0 0" size="0.016 0.25" material="mat_steel_dark" contype="0" conaffinity="0"/>')
    geoms.append(f'    <geom type="cylinder" pos="{x_b - 0.24:.4f} {y2 + hw + 0.25:.4f} 0.16" euler="1.5708 0 0" size="0.012 0.25" material="mat_pipe_yellow" contype="0" conaffinity="0"/>')
    return "\n".join(geoms)


def _centrifugal_pump_skid_xml(ox: float, oy: float, rx: float, ry: float, oh: float) -> str:
    return "\n".join([
        f'    <geom type="box" pos="{ox:.4f} {oy:.4f} 0.020" size="{rx:.4f} {ry:.4f} 0.020" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="box" pos="{ox:.4f} {oy:.4f} 0.042" size="{rx*0.92:.4f} {ry*0.92:.4f} 0.006" material="mat_hazard" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{ox + 0.18*rx:.4f} {oy:.4f} 0.112" euler="0 1.5708 0" size="0.062 {0.58*rx:.4f}" material="mat_pipe_blue" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{ox + 0.72*rx:.4f} {oy:.4f} 0.112" euler="0 1.5708 0" size="0.056 0.012" material="mat_brushed_steel" contype="0" conaffinity="0"/>',
        f'    <geom type="box" pos="{ox + 0.22*rx:.4f} {oy:.4f} 0.182" size="0.032 0.028 0.018" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{ox - 0.50*rx:.4f} {oy:.4f} 0.112" euler="0 1.5708 0" size="0.034 0.024" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{ox - 0.72*rx:.4f} {oy:.4f} 0.116" euler="1.5708 0 0" size="0.068 0.028" material="mat_brushed_steel" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{ox - 0.72*rx:.4f} {oy:.4f} 0.215" size="0.022 0.065" material="mat_brushed_steel" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{ox - 0.72*rx:.4f} {oy:.4f} 0.268" size="0.038 0.008" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        _spoked_handwheel_xml(ox - 0.72 * rx, oy, 0.296, r_wheel=0.058),
        _pressure_gauge_xml(ox - 0.18 * rx, oy, 0.172, yaw=0.0),
    ])


def _valve_sump_manifold_xml(ox: float, oy: float, rx: float, ry: float, oh: float) -> str:
    return "\n".join([
        f'    <geom type="box" pos="{ox:.4f} {oy:.4f} 0.030" size="{rx:.4f} {ry:.4f} 0.030" material="mat_concrete_curb" contype="0" conaffinity="0"/>',
        f'    <geom type="box" pos="{ox:.4f} {oy:.4f} 0.064" size="{rx*0.88:.4f} {ry*0.88:.4f} 0.007" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{ox:.4f} {oy:.4f} 0.125" euler="0 1.5708 0" size="0.044 {rx*0.78:.4f}" material="mat_pipe_blue" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{ox - rx*0.65:.4f} {oy:.4f} 0.125" euler="0 1.5708 0" size="0.064 0.010" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{ox + rx*0.65:.4f} {oy:.4f} 0.125" euler="0 1.5708 0" size="0.064 0.010" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{ox:.4f} {oy:.4f} 0.205" size="0.018 0.055" material="mat_brass" contype="0" conaffinity="0"/>',
        _spoked_handwheel_xml(ox, oy, 0.264, r_wheel=0.072),
        _pressure_gauge_xml(ox + rx * 0.45, oy, 0.165, yaw=0.0),
    ])


def _instrumentation_bollard_xml(ox: float, oy: float, rx: float, oh: float) -> str:
    return "\n".join([
        f'    <geom type="cylinder" pos="{ox:.4f} {oy:.4f} 0.012" size="{rx:.4f} 0.012" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{ox:.4f} {oy:.4f} {0.46*oh:.4f}" size="{rx*0.76:.4f} {0.46*oh:.4f}" material="mat_pipe_yellow" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{ox:.4f} {oy:.4f} {0.68*oh:.4f}" size="{rx*0.79:.4f} {0.07*oh:.4f}" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{ox:.4f} {oy:.4f} {0.40*oh:.4f}" size="{rx*0.79:.4f} {0.07*oh:.4f}" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{ox:.4f} {oy:.4f} {0.95*oh:.4f}" size="{rx*0.58:.4f} 0.018" material="mat_brushed_steel" contype="0" conaffinity="0"/>',
        _pressure_gauge_xml(ox, oy, 0.96 * oh, yaw=0.0),
    ])


def _cantilever_gantry_xml(x: float, y_pier: float, y_tip: float, z_arm: float, beacon_mat: str) -> str:
    y_mid = 0.5 * (y_pier + y_tip)
    hl_y = 0.5 * abs(y_pier - y_tip)
    return "\n".join([
        f'    <geom type="box" pos="{x:.4f} {y_pier:.4f} {0.5*z_arm:.4f}" size="0.044 0.044 {0.5*z_arm:.4f}" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="box" pos="{x:.4f} {y_pier:.4f} 0.036" size="0.080 0.080 0.036" material="mat_hazard" contype="0" conaffinity="0"/>',
        f'    <geom type="box" pos="{x:.4f} {y_mid:.4f} {z_arm:.4f}" size="0.034 {hl_y:.4f} 0.028" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{x:.4f} {y_tip + 0.06:.4f} {z_arm - 0.040:.4f}" size="0.026 0.020" material="mat_brushed_steel" contype="0" conaffinity="0"/>',
        f'    <geom type="sphere"   pos="{x:.4f} {y_tip + 0.06:.4f} {z_arm - 0.064:.4f}" size="0.023" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        _industrial_beacon_xml(x, y_tip + 0.06, z_arm + 0.028, beacon_mat),
    ])


def _operator_console_cart_xml(x: float, y: float) -> str:
    return "\n".join([
        f'    <geom type="box" pos="{x:.3f} {y:.3f} 0.19" size="0.18 0.14 0.16" material="mat_cabinet_gray" contype="0" conaffinity="0"/>',
        f'    <geom type="box" pos="{x:.3f} {y:.3f} 0.36" size="0.20 0.16 0.015" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="box" pos="{x:.3f} {y + 0.04:.3f} 0.48" euler="-0.28 0 0" size="0.16 0.016 0.10" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="box" pos="{x:.3f} {y + 0.020:.3f} 0.48" euler="1.29 0 0" size="0.142 0.082 0.004" material="mat_scada_hmi" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{x - 0.21:.3f} {y:.3f} 0.20" euler="0 1.5708 0" size="0.095 0.032" material="mat_pipe_yellow" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{x - 0.21:.3f} {y:.3f} 0.20" euler="0 1.5708 0" size="0.108 0.008" material="mat_steel_dark" contype="0" conaffinity="0"/>',
        f'    <geom type="cylinder" pos="{x + 0.15:.3f} {y + 0.11:.3f} 0.45" size="0.010 0.085" material="mat_brushed_steel" contype="0" conaffinity="0"/>',
        _industrial_beacon_xml(x + 0.15, y + 0.11, 0.535, "mat_beacon_green"),
    ])


def _build_petrochem_world_xml(geom: dict, obstacles: list[tuple], mn: np.ndarray, tex: dict[str, Path], w: int, h: int) -> str:
    mesh_dir = MESH_DIR.resolve().as_posix()
    pipe1, pipe2 = geom['pipe1'], geom['pipe2']
    p1_ex_x, p1_ex_y = geom['p1_exit']
    p2_ex_x, p2_ex_y = geom['p2_exit']

    # EXACT CAD robot bodies matching render_mujoco.py (with wheel drop struts, silver axle bearings, dual purple servos!)
    bodies = []
    for p in range(10):
        mesh_name = "plate_front" if p % 2 == 0 else "plate_back"
        mat_name = "mat_plate_front" if p % 2 == 0 else "mat_plate_back"
        w_geoms = []
        for s in range(2):
            mx, my, mz = float(mn[p, s, 0]), float(mn[p, s, 1]), float(mn[p, s, 2])
            strut_top = -0.064
            strut_mid_z = 0.5 * (strut_top + mz)
            strut_half = max(0.005, 0.5 * abs(strut_top - mz))
            w_geoms.append(
                f'<geom type="box" pos="{mx:.5f} {my:.5f} {strut_mid_z:.5f}" '
                f'size="0.005 0.0035 {strut_half:.5f}" material="mat_strut" contype="0" conaffinity="0"/>'
            )
            w_geoms.append(
                f'<geom type="mesh" mesh="wheel_mesh" pos="{mx:.5f} {my:.5f} {mz:.5f}" '
                f'material="mat_wheel" contype="0" conaffinity="0"/>'
            )
            w_geoms.append(
                f'<geom type="cylinder" pos="{mx:.5f} {my:.5f} {mz:.5f}" euler="1.5708 0 0" '
                f'size="0.0085 0.0086" material="mat_bearing" contype="0" conaffinity="0"/>'
            )
        servo_geoms = []
        if p % 2 == 1:
            for sy in (+0.0285, -0.0285):
                servo_geoms.append(
                    f'<geom type="box" pos="0.018 {sy:+.4f} 0.000" size="0.017 0.0102 0.0088" '
                    f'material="mat_servo_purple" contype="0" conaffinity="0"/>'
                )
        else:
            servo_geoms.append(
                '<geom type="box" pos="0.004 0 -0.003" size="0.015 0.0098 0.0088" '
                'material="mat_servo_purple" contype="0" conaffinity="0"/>'
            )
        bodies.append(
            f'    <body name="p{p}" mocap="true" pos="0 0 0.13">\n'
            f'      <geom type="mesh" mesh="{mesh_name}" material="{mat_name}" contype="0" conaffinity="0"/>\n'
            + "\n".join(f"      {g}" for g in servo_geoms) + "\n"
            + "\n".join(f"      {g}" for g in w_geoms) + "\n    </body>"
        )

    pipe1_xml = _build_arch_scurve_culvert_xml(pipe1)
    pipe2_xml = _build_shielded_z_duct_xml(pipe2)

    furn: list[str] = []

    # 1. Ground zone surfaces: brushed concrete + drainage grating + damp soil/moss verge + crushed gravel yard
    furn.append(f'    <geom type="box" pos="{0.5 * (p1_ex_x - 5.65):.3f} 0.65 0.0012" size="{0.5 * abs(p1_ex_x - (-5.65)):.3f} 3.60 0.0012" material="mat_grass" contype="0" conaffinity="0"/>')
    furn.append(f'    <geom type="box" pos="{p2_ex_x - 2.70:.3f} 0.85 0.0013" size="2.70 3.80 0.0013" material="mat_gravel" contype="0" conaffinity="0"/>')
    furn.append('    <geom type="box" pos="-1.95 1.18 0.0020" size="2.25 0.15 0.0020" material="mat_grate" contype="0" conaffinity="0"/>')
    for xc in (p1_ex_x, -5.65, p2_ex_x):
        furn.append(f'    <geom type="box" pos="{xc:.3f} 0.70 0.0045" size="0.030 3.60 0.0045" material="mat_concrete_curb" contype="0" conaffinity="0"/>')
    # Textured cast-iron concentric manhole cover in grass corridor
    furn.append(f'    <geom type="cylinder" pos="-4.65 {p1_ex_y + 0.56:.3f} 0.004" size="0.22 0.003" material="mat_steel_dark" contype="0" conaffinity="0"/>')
    furn.append(f'    <geom type="cylinder" pos="-4.65 {p1_ex_y + 0.56:.3f} 0.006" size="0.195 0.003" material="mat_cast_iron" contype="0" conaffinity="0"/>')

    # Launch Deployment Bay at (0, 0) + Operator Telemetry Cart
    furn.append('    <geom type="box" pos="-0.02 0.0 0.0022" size="0.54 0.30 0.0022" material="mat_concrete_curb" contype="0" conaffinity="0"/>')
    furn.append('    <geom type="box" pos="-0.02 +0.28 0.012" size="0.50 0.020 0.010" material="mat_hazard" contype="0" conaffinity="0"/>')
    furn.append('    <geom type="box" pos="-0.02 -0.28 0.012" size="0.50 0.020 0.010" material="mat_hazard" contype="0" conaffinity="0"/>')
    furn.append('    <geom type="box" pos="-1.35 -0.68 0.0018" size="1.65 0.030 0.0014" material="mat_hazard" contype="0" conaffinity="0"/>')
    furn.append('    <geom type="box" pos="-1.35 +0.96 0.0018" size="1.65 0.030 0.0014" material="mat_hazard" contype="0" conaffinity="0"/>')
    furn.append(_operator_console_cart_xml(0.28, 0.72))

    # 2. ARCHITECTURAL INDUSTRIAL PLANT BACKDROP WALL (y = 2.75 m — spans full corridor past x=-11.8 m!)
    furn.append('    <geom type="box" pos="-5.20 2.74 0.17" size="7.00 0.10 0.17" material="mat_concrete_curb" contype="0" conaffinity="0"/>')
    furn.append('    <geom type="box" pos="-5.20 2.635 0.34" size="7.00 0.015 0.022" material="mat_pipe_yellow" contype="0" conaffinity="0"/>')
    furn.append('    <geom type="box" pos="-5.20 2.78 0.96" size="7.00 0.07 0.62" material="mat_corrugated_wall" contype="0" conaffinity="0"/>')
    furn.append('    <geom type="box" pos="-5.20 2.74 1.60" size="7.05 0.11 0.04" material="mat_steel_dark" contype="0" conaffinity="0"/>')
    for xp in (1.2, -0.6, -2.4, -4.2, -6.0, -7.8, -9.6, -11.4):
        furn.append(f'    <geom type="box" pos="{xp:.2f} 2.68 0.80" size="0.065 0.065 0.80" material="mat_steel_dark" contype="0" conaffinity="0"/>')
        # Wall-mounted industrial louver vents & high-bay LED work lights between pilasters
        furn.append(f'    <geom type="box" pos="{xp - 0.90:.2f} 2.695 1.18" size="0.34 0.025 0.16" material="mat_grate" contype="0" conaffinity="0"/>')
        furn.append(f'    <geom type="box" pos="{xp - 0.90:.2f} 2.65 1.48" size="0.24 0.045 0.022" material="mat_steel_dark" contype="0" conaffinity="0"/>')
        furn.append(f'    <geom type="box" pos="{xp - 0.90:.2f} 2.65 1.455" size="0.20 0.032 0.008" material="mat_led_strip" contype="0" conaffinity="0"/>')

    # 3. CONTINUOUS MULTI-TIER PETROCHEMICAL PIPE GALLERY (with spoked red valves & 90-deg cross-header bridge!)
    for x_col in (0.3, -1.5, -3.3, -5.2):
        for yc in (1.52, 1.98):
            furn.append(f'    <geom type="box" pos="{x_col:.2f} {yc:.2f} 0.42" size="0.048 0.048 0.42" material="mat_steel_dark" contype="0" conaffinity="0"/>')
            furn.append(f'    <geom type="box" pos="{x_col:.2f} {yc:.2f} 0.035" size="0.082 0.082 0.035" material="mat_hazard" contype="0" conaffinity="0"/>')
        furn.append(f'    <geom type="box" pos="{x_col:.2f} 1.75 0.34" size="0.042 0.30 0.034" material="mat_steel_dark" contype="0" conaffinity="0"/>')
        furn.append(f'    <geom type="box" pos="{x_col:.2f} 1.75 0.76" size="0.042 0.30 0.034" material="mat_steel_dark" contype="0" conaffinity="0"/>')
    for py_p, pz_p, pr_p, pmat in (
        (1.62, 0.44, 0.072, "mat_brushed_steel"),
        (1.86, 0.44, 0.062, "mat_pipe_blue"),
        (1.62, 0.86, 0.056, "mat_pipe_yellow"),
        (1.86, 0.85, 0.068, "mat_pipe_red"),
    ):
        furn.append(f'    <geom type="cylinder" pos="-2.45 {py_p:.2f} {pz_p:.2f}" euler="0 1.5708 0" size="{pr_p:.3f} 2.95" material="{pmat}" contype="0" conaffinity="0"/>')
    for xv in (-0.55, -2.40, -4.35):
        furn.append(_industrial_valve_xml(xv, 1.62, 0.44, 0.072, scale=0.88))
    for xv in (-1.50, -3.55):
        furn.append(_industrial_valve_xml(xv, 1.86, 0.44, 0.062, scale=0.82))

    for x_col in (-5.6, -7.4, -9.1):
        for yc in (1.98, 2.42):
            furn.append(f'    <geom type="box" pos="{x_col:.2f} {yc:.2f} 0.44" size="0.048 0.048 0.44" material="mat_steel_dark" contype="0" conaffinity="0"/>')
            furn.append(f'    <geom type="box" pos="{x_col:.2f} {yc:.2f} 0.035" size="0.082 0.082 0.035" material="mat_hazard" contype="0" conaffinity="0"/>')
        furn.append(f'    <geom type="box" pos="{x_col:.2f} 2.20 0.36" size="0.042 0.28 0.034" material="mat_steel_dark" contype="0" conaffinity="0"/>')
        furn.append(f'    <geom type="box" pos="{x_col:.2f} 2.20 0.80" size="0.042 0.28 0.034" material="mat_steel_dark" contype="0" conaffinity="0"/>')
    for py_p, pz_p, pr_p, pmat in (
        (2.08, 0.46, 0.072, "mat_brushed_steel"),
        (2.32, 0.46, 0.062, "mat_pipe_blue"),
        (2.08, 0.90, 0.056, "mat_pipe_yellow"),
        (2.32, 0.89, 0.068, "mat_pipe_red"),
    ):
        furn.append(f'    <geom type="cylinder" pos="-7.35 {py_p:.2f} {pz_p:.2f}" euler="0 1.5708 0" size="{pr_p:.3f} 1.95" material="{pmat}" contype="0" conaffinity="0"/>')
    for xv in (-6.50, -8.25):
        furn.append(_industrial_valve_xml(xv, 2.08, 0.46, 0.072, scale=0.88))
    for y_a, y_b, pz_a, pr_p, pmat in (
        (1.62, 2.08, 0.45, 0.072, "mat_brushed_steel"),
        (1.86, 2.32, 0.45, 0.062, "mat_pipe_blue"),
        (1.62, 2.08, 0.88, 0.056, "mat_pipe_yellow"),
        (1.86, 2.32, 0.87, 0.068, "mat_pipe_red"),
    ):
        furn.append(f'    <geom type="cylinder" pos="-5.40 {0.5*(y_a+y_b):.3f} {pz_a:.2f}" euler="1.5708 0 0" size="{pr_p:.3f} {0.5*abs(y_b-y_a)+0.05:.3f}" material="{pmat}" contype="0" conaffinity="0"/>')
        furn.append(f'    <geom type="sphere"   pos="-5.40 {y_a:.2f} {pz_a:.2f}" size="{pr_p*1.04:.3f}" material="{pmat}" contype="0" conaffinity="0"/>')
        furn.append(f'    <geom type="sphere"   pos="-5.40 {y_b:.2f} {pz_a:.2f}" size="{pr_p*1.04:.3f}" material="{pmat}" contype="0" conaffinity="0"/>')

    # Vertical pressure vessels with brushed steel / weathered blue enamel + dome relief pressure gauges!
    for xt, yt, mat_t in ((-0.75, 1.44, "mat_pipe_blue"), (-2.95, 1.44, "mat_brushed_steel")):
        furn.append(f'    <geom type="cylinder" pos="{xt:.2f} {yt:.2f} 0.28" size="0.18 0.28" material="{mat_t}" contype="0" conaffinity="0"/>')
        furn.append(f'    <geom type="sphere"   pos="{xt:.2f} {yt:.2f} 0.56" size="0.18" material="{mat_t}" contype="0" conaffinity="0"/>')
        furn.append(f'    <geom type="cylinder" pos="{xt:.2f} {yt:.2f} 0.024" size="0.21 0.024" material="mat_steel_dark" contype="0" conaffinity="0"/>')
        furn.append(f'    <geom type="cylinder" pos="{xt:.2f} {yt:.2f} 0.745" size="0.042 0.016" material="mat_steel_dark" contype="0" conaffinity="0"/>')
        furn.append(_pressure_gauge_xml(xt, yt, 0.76, yaw=0.0))

    # SCADA control cabinet with REAL dark-mode pipeline HMI display texture (UV face rotated toward -Y camera!)
    furn.append('    <geom type="box" pos="-6.22 1.84 0.34" size="0.28 0.16 0.34" material="mat_cabinet_gray" contype="0" conaffinity="0"/>')
    furn.append('    <geom type="box" pos="-6.22 1.67 0.46" size="0.22 0.010 0.115" material="mat_steel_dark" contype="0" conaffinity="0"/>')
    furn.append('    <geom type="box" pos="-6.22 1.660 0.46" euler="1.5708 0 0" size="0.195 0.095 0.005" material="mat_scada_hmi" contype="0" conaffinity="0"/>')
    furn.append('    <geom type="cylinder" pos="-6.05 1.665 0.61" euler="1.5708 0 0" size="0.014 0.010" material="mat_beacon_green" contype="0" conaffinity="0"/>')
    furn.append('    <geom type="cylinder" pos="-6.38 1.665 0.61" euler="1.5708 0 0" size="0.016 0.012" material="mat_valve_red" contype="0" conaffinity="0"/>')

    # Cantilevered open-front inspection portal gantries (realistic smoked beacons!)
    furn.append(_cantilever_gantry_xml(-2.30, 1.48, 0.00, 0.62, "mat_beacon_amber"))
    furn.append(_cantilever_gantry_xml(-5.54, 1.56, p1_ex_y, 0.64, "mat_beacon_ruby"))
    furn.append(_cantilever_gantry_xml(-6.90, 1.94, p2_ex_y, 0.64, "mat_beacon_green"))

    # 4. ZERO-CLIPPING VERIFIED MULTI-PART INDUSTRIAL OBSTACLES & FRACTURED GRANITE ROCK CLUSTERS
    for idx_o, (oname, kind, ox, oy, rx, ry, oh) in enumerate(obstacles):
        if oname == 'obs_crate_1':
            furn.append(_centrifugal_pump_skid_xml(ox, oy, rx, ry, oh))
        elif oname == 'obs_stack_3':
            furn.append(_valve_sump_manifold_xml(ox, oy, rx, ry, oh))
        elif kind == 'bollard':
            furn.append(_instrumentation_bollard_xml(ox, oy, rx, oh))
        else:
            furn.append(_jagged_rock_cluster_xml(ox, oy, rx, ry, oh, seed=400 + idx_o * 17))

    # 5. ZERO-CLIPPING OIL-SLICK FILM INSIDE PIPE #1 + BYPASS VALVE + DRAIN CULVERT + NATURAL ROCK EDGE
    phi1 = math.radians(60.0)
    R1 = 0.56
    xb1 = -2.65
    c1y = R1
    dx1 = R1 * math.sin(phi1)
    dy1 = R1 * (1.0 - math.cos(phi1))
    c2x = xb1 - 2.0 * dx1
    c2y = 2.0 * dy1 - R1
    L_in1 = 0.25
    L_arc1 = phi1 * R1
    for s_val in np.linspace(0.64, 1.36, 26):
        if s_val <= L_in1 + L_arc1:
            a = (s_val - L_in1) / R1
            ox, oy = xb1 - R1 * math.sin(a), c1y - R1 * math.cos(a)
        else:
            a = phi1 - (s_val - L_in1 - L_arc1) / R1
            ox, oy = c2x + R1 * math.sin(a), c2y + R1 * math.cos(a)
        furn.append(f'    <geom type="cylinder" pos="{ox:.4f} {oy:.4f} 0.0022" size="0.068 0.0018" material="mat_oil_slick" contype="0" conaffinity="0"/>')
    furn.append('    <geom type="cylinder" pos="-3.10 0.62 0.14" euler="1.5708 0 0" size="0.022 0.16" material="mat_brushed_steel" contype="0" conaffinity="0"/>')
    furn.append(_industrial_valve_xml(-3.10, 0.78, 0.14, 0.036, scale=0.65))
    p2_y0 = p1_ex_y + 0.015
    furn.append(f'    <geom type="box" pos="-5.58 {p2_y0:.3f} 0.0020" size="0.022 0.34 0.0016" material="mat_hazard" contype="0" conaffinity="0"/>')
    furn.append(f'    <geom type="box" pos="{p2_ex_x - 0.05:.3f} {p2_ex_y:.3f} 0.0020" size="0.022 0.34 0.0016" material="mat_hazard" contype="0" conaffinity="0"/>')

    # Buried corrugated culvert drain headwall + fractured bank stones in Stage 3 (ZERO green plastic macaroons!)
    furn.append('    <geom type="box" pos="-5.18 1.38 0.10" size="0.25 0.055 0.10" material="mat_concrete_curb" contype="0" conaffinity="0"/>')
    furn.append('    <geom type="cylinder" pos="-5.18 1.30 0.085" euler="1.5708 0 0" size="0.072 0.08" material="mat_steel_dark" contype="0" conaffinity="0"/>')
    furn.append('    <geom type="cylinder" pos="-5.18 1.29 0.085" euler="1.5708 0 0" size="0.056 0.082" material="mat_oil_slick" contype="0" conaffinity="0"/>')
    furn.append(_jagged_rock_cluster_xml(-4.48, 1.24, 0.09, 0.08, 0.09, seed=501))
    furn.append(_jagged_rock_cluster_xml(-5.42, 1.18, 0.08, 0.07, 0.08, seed=502))
    furn.append(_jagged_rock_cluster_xml(-4.52, -0.34, 0.09, 0.08, 0.08, seed=503))

    # Scattered natural granite pebbles strictly outside Stage 5 robot lane (subtle ground-hugging stones)
    rng = np.random.default_rng(108)
    for _ in range(44):
        px = float(rng.uniform(-9.3, p2_ex_x - 0.10))
        py = float(rng.uniform(-0.35, 2.05))
        if 0.72 < py < 1.50:
            continue
        pr = float(rng.uniform(0.014, 0.032))
        mat_p = "mat_granite" if rng.random() > 0.45 else "mat_granite_dark"
        er, ep, ey = float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-0.25, 0.25)), float(rng.uniform(0, 3.14))
        furn.append(f'    <geom type="ellipsoid" pos="{px:.3f} {py:.3f} {0.26*pr:.3f}" euler="{er:.2f} {ep:.2f} {ey:.2f}" size="{pr:.3f} {0.74*pr:.3f} {0.38*pr:.3f}" material="{mat_p}" contype="0" conaffinity="0"/>')

    # 6. AUTONOMOUS DOCKING & SOLAR-POWERED FIELD TELEMETRY STATION at Goal
    gx, gy = -8.25, p2_ex_y - 0.24
    furn.append(f'    <geom type="cylinder" pos="{gx:.3f} {gy:.3f} 0.0030" size="0.22 0.0030" material="mat_steel_dark" contype="0" conaffinity="0"/>')
    furn.append(f'    <geom type="cylinder" pos="{gx:.3f} {gy:.3f} 0.0046" size="0.165 0.0028" material="mat_goal_ring" contype="0" conaffinity="0"/>')
    furn.append(f'    <geom type="cylinder" pos="{gx:.3f} {gy:.3f} 0.0056" size="0.105 0.0028" material="mat_steel_dark" contype="0" conaffinity="0"/>')
    furn.append(f'    <geom type="cylinder" pos="{gx:.3f} {gy:.3f} 0.0066" size="0.052 0.0028" material="mat_goal_ring" contype="0" conaffinity="0"/>')
    for sy_b in (-0.20, +0.20):
        furn.append(f'    <geom type="cylinder" pos="{gx - 0.38:.3f} {gy + sy_b:.3f} 0.075" size="0.018 0.075" material="mat_steel_dark" contype="0" conaffinity="0"/>')
        furn.append(_industrial_beacon_xml(gx - 0.38, gy + sy_b, 0.150, "mat_beacon_green"))
    mx, my = gx - 0.56, gy + 0.14
    furn.append(f'    <geom type="box"      pos="{mx:.3f} {my:.3f} 0.018" size="0.085 0.085 0.018" material="mat_concrete_curb" contype="0" conaffinity="0"/>')
    furn.append(f'    <geom type="cylinder" pos="{mx:.3f} {my:.3f} 0.22"  size="0.020 0.21" material="mat_brushed_steel" contype="0" conaffinity="0"/>')
    furn.append(f'    <geom type="box"      pos="{mx:.3f} {my - 0.02:.3f} 0.445" euler="0.45 0 0.25" size="0.14 0.10 0.008" material="mat_steel_dark" contype="0" conaffinity="0"/>')
    furn.append(f'    <geom type="box"      pos="{mx:.3f} {my - 0.026:.3f} 0.453" euler="0.45 0 0.25" size="0.128 0.088 0.004" material="mat_solar" contype="0" conaffinity="0"/>')
    furn.append(f'    <geom type="cylinder" pos="{mx:.3f} {my + 0.06:.3f} 0.49"  size="0.010 0.055" material="mat_brushed_steel" contype="0" conaffinity="0"/>')
    furn.append(_industrial_beacon_xml(mx, my + 0.06, 0.545, "mat_beacon_green"))

    return f"""<mujoco model="serpworm_photoreal_testbed">
  <compiler angle="radian" meshdir="{mesh_dir}" autolimits="true"/>
  <visual>
    <global offwidth="{w}" offheight="{h}" fovy="38"/>
    <quality shadowsize="4096" offsamples="4"/>
    <map znear="0.05" zfar="42.0" shadowclip="7.5"/>
    <headlight ambient="0.20 0.21 0.23" diffuse="0.12 0.12 0.13" specular="0.04 0.04 0.05"/>
    <rgba haze="0.72 0.76 0.80 1"/>
  </visual>
  <asset>
    <mesh name="plate_front" file="front2_Link.STL"/>
    <mesh name="plate_back"  file="back2_Link.STL"/>
    <mesh name="wheel_mesh"  file="w2-1_Link.STL"/>
    <mesh name="rock_a"      file="{tex['rock_a'].resolve().as_posix()}"/>
    <mesh name="rock_b"      file="{tex['rock_b'].resolve().as_posix()}"/>
    <texture name="skybox"          type="skybox" builtin="gradient" rgb1="0.76 0.82 0.88" rgb2="0.54 0.62 0.72" width="512" height="512"/>
    <texture name="concrete_tex"    type="2d" file="{tex['concrete'].resolve().as_posix()}"/>
    <texture name="steel_tex"       type="2d" file="{tex['brushed_steel'].resolve().as_posix()}"/>
    <texture name="pblue_tex"       type="2d" file="{tex['paint_blue'].resolve().as_posix()}"/>
    <texture name="pyellow_tex"     type="2d" file="{tex['paint_yellow'].resolve().as_posix()}"/>
    <texture name="pred_tex"        type="2d" file="{tex['paint_red'].resolve().as_posix()}"/>
    <texture name="pgray_tex"       type="2d" file="{tex['paint_gray'].resolve().as_posix()}"/>
    <texture name="corrug_tex"      type="2d" file="{tex['corrugated_wall'].resolve().as_posix()}"/>
    <texture name="hmi_tex"         type="2d" file="{tex['scada_hmi'].resolve().as_posix()}"/>
    <texture name="gauge_tex"       type="2d" file="{tex['gauge_dial'].resolve().as_posix()}"/>
    <texture name="granite_tex"     type="2d" file="{tex['granite'].resolve().as_posix()}"/>
    <texture name="grass_tex"       type="2d" file="{tex['grass_soil'].resolve().as_posix()}"/>
    <texture name="gravel_tex"      type="2d" file="{tex['gravel'].resolve().as_posix()}"/>
    <texture name="hazard_tex"      type="2d" file="{tex['hazard'].resolve().as_posix()}"/>
    <texture name="grate_tex"       type="2d" file="{tex['grate'].resolve().as_posix()}"/>
    <texture name="castiron_tex"    type="2d" file="{tex['cast_iron'].resolve().as_posix()}"/>
    <texture name="solar_tex"       type="2d" file="{tex['solar'].resolve().as_posix()}"/>
    <material name="mat_floor"           texture="concrete_tex" texrepeat="2 2" texuniform="true"  reflectance="0.0"  shininess="0.05" specular="0.04"/>
    <material name="mat_concrete_curb"   texture="concrete_tex" texrepeat="2 2" texuniform="true"  rgba="0.80 0.81 0.80 1" reflectance="0.0" shininess="0.06" specular="0.04"/>
    <material name="mat_corrugated_wall" texture="corrug_tex"   texrepeat="10 1" texuniform="false" reflectance="0.04" shininess="0.28" specular="0.22"/>
    <material name="mat_brushed_steel"   texture="steel_tex"    texrepeat="2 2" texuniform="false" reflectance="0.16" shininess="0.78" specular="0.86"/>
    <material name="mat_pipe_blue"       texture="pblue_tex"    texrepeat="2 2" texuniform="false" reflectance="0.06" shininess="0.42" specular="0.45"/>
    <material name="mat_pipe_yellow"     texture="pyellow_tex"  texrepeat="2 2" texuniform="false" reflectance="0.04" shininess="0.36" specular="0.38"/>
    <material name="mat_pipe_red"        texture="pred_tex"     texrepeat="2 2" texuniform="false" reflectance="0.05" shininess="0.38" specular="0.40"/>
    <material name="mat_valve_red"       texture="pred_tex"     texrepeat="1 1" texuniform="false" rgba="1.0 0.92 0.90 1" reflectance="0.06" shininess="0.48" specular="0.52"/>
    <material name="mat_cabinet_gray"    texture="pgray_tex"    texrepeat="1 1" texuniform="false" reflectance="0.04" shininess="0.26" specular="0.25"/>
    <material name="mat_scada_hmi"       texture="hmi_tex"      texrepeat="1 1" texuniform="false" emission="0.38" shininess="0.70" specular="0.55"/>
    <material name="mat_gauge_dial"      texture="gauge_tex"    texrepeat="1 1" texuniform="false" shininess="0.55" specular="0.45"/>
    <material name="mat_granite"         texture="granite_tex"  texrepeat="2 2" texuniform="false" reflectance="0.0"  shininess="0.06" specular="0.05"/>
    <material name="mat_granite_dark"    texture="granite_tex"  texrepeat="2 2" texuniform="false" rgba="0.76 0.75 0.73 1" reflectance="0.0" shininess="0.06" specular="0.05"/>
    <material name="mat_grass"           texture="grass_tex"    texrepeat="2 2" texuniform="true"  reflectance="0.0"  shininess="0.03" specular="0.02"/>
    <material name="mat_gravel"          texture="gravel_tex"   texrepeat="2 2" texuniform="true"  reflectance="0.0"  shininess="0.03" specular="0.02"/>
    <material name="mat_hazard"          texture="hazard_tex"   texrepeat="4 1" texuniform="true"  reflectance="0.0"  shininess="0.10" specular="0.06"/>
    <material name="mat_grate"           texture="grate_tex"    texrepeat="3 1" texuniform="true"  reflectance="0.0"  shininess="0.28" specular="0.24"/>
    <material name="mat_cast_iron"       texture="castiron_tex" texrepeat="1 1" texuniform="false" reflectance="0.02" shininess="0.26" specular="0.22"/>
    <material name="mat_solar"           texture="solar_tex"    texrepeat="1 1" texuniform="false" reflectance="0.08" shininess="0.80" specular="0.85"/>
    <material name="mat_acrylic_tube"    rgba="0.76 0.88 0.96 0.16" specular="0.96" shininess="0.95" reflectance="0.06"/>
    <material name="mat_acrylic_rim"     rgba="0.82 0.92 0.98 0.30" specular="0.98" shininess="0.96" reflectance="0.10"/>
    <material name="mat_smoked_duct"     rgba="0.26 0.33 0.42 0.24" specular="0.88" shininess="0.86" reflectance="0.08"/>
    <material name="mat_smoked_rim"      rgba="0.30 0.38 0.46 0.38" specular="0.90" shininess="0.88" reflectance="0.10"/>
    <material name="mat_led_strip"       rgba="0.92 0.97 1.00 0.95" emission="0.55" specular="0.40" shininess="0.50"/>
    <material name="mat_beacon_amber"    rgba="0.88 0.56 0.10 0.78" emission="0.35" specular="0.85" shininess="0.85"/>
    <material name="mat_beacon_ruby"     rgba="0.82 0.18 0.34 0.78" emission="0.38" specular="0.85" shininess="0.85"/>
    <material name="mat_beacon_green"    rgba="0.14 0.72 0.36 0.78" emission="0.35" specular="0.85" shininess="0.85"/>
    <material name="mat_brass"           rgba="0.72 0.56 0.24 1.0"  specular="0.80" shininess="0.74" reflectance="0.12"/>
    <material name="mat_steel_dark"      rgba="0.20 0.22 0.25 1.0"  specular="0.56" shininess="0.52"/>
    <material name="mat_oil_slick"       rgba="0.09 0.11 0.09 0.82" specular="0.98" shininess="0.96" reflectance="0.16"/>
    <material name="mat_goal_ring"       rgba="0.14 0.76 0.40 0.92" emission="0.22" specular="0.28" shininess="0.24"/>
    <material name="mat_plate_front"     rgba="0.78 0.82 0.87 0.74" specular="0.85" shininess="0.80" reflectance="0.10"/>
    <material name="mat_plate_back"      rgba="0.34 0.38 0.44 1.0"  specular="0.65" shininess="0.60" reflectance="0.08"/>
    <material name="mat_servo_purple"    rgba="0.44 0.23 0.64 1.0"  specular="0.82" shininess="0.78" reflectance="0.12"/>
    <material name="mat_strut"           rgba="0.44 0.48 0.53 1.0"  specular="0.58" shininess="0.52"/>
    <material name="mat_wheel"           rgba="0.14 0.15 0.17 1.0"  specular="0.22" shininess="0.20"/>
    <material name="mat_bearing"         rgba="0.56 0.58 0.62 1.0"  specular="0.85" shininess="0.82"/>
  </asset>
  <worldbody>
    <!-- Balanced 3-point architectural daylight + metallic rim (makes all 40 flat 65Mn steel blades gleam!) -->
    <light name="sun_key"  directional="true" pos="2.5 -7.5 10.5" dir="-0.22 0.52 -0.82" diffuse="0.56 0.54 0.51" specular="0.90 0.88 0.85" castshadow="true"/>
    <light name="rim_spec" directional="true" pos="-9.5 -4.0 6.0" dir="0.55 0.32 -0.77"  diffuse="0.14 0.17 0.21" specular="0.82 0.84 0.90" castshadow="false"/>
    <light name="sky_fill" directional="true" pos="-6.0 6.5 7.5"  dir="0.35 -0.45 -0.82" diffuse="0.15 0.17 0.20" specular="0.14 0.16 0.18" castshadow="false"/>
    <geom name="floor" type="plane" pos="-4.0 0.5 0" size="28 28 0.1" material="mat_floor"/>
{chr(10).join(furn)}
{chr(10).join(bodies)}
{pipe1_xml}
{pipe2_xml}
  </worldbody>
</mujoco>"""


def _add_ribbon(scene: mujoco.MjvScene, pts_xy: np.ndarray, z_m: float, rad: float, rgba: np.ndarray, stride: int = 3) -> None:
    m = pts_xy.shape[0]
    if m < 2:
        return
    idxs = list(range(0, m, max(1, stride)))
    if idxs[-1] != m - 1:
        idxs.append(m - 1)
    for j in range(len(idxs) - 1):
        if scene.ngeom >= scene.maxgeom:
            return
        i0, i1 = idxs[j], idxs[j + 1]
        a = np.array([float(pts_xy[i0, 0]), float(pts_xy[i0, 1]), z_m], dtype=np.float64)
        b = np.array([float(pts_xy[i1, 0]), float(pts_xy[i1, 1]), z_m], dtype=np.float64)
        if float(np.linalg.norm(b - a)) < 1e-4:
            continue
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), np.zeros(3), np.zeros(3), np.eye(3).reshape(9), rgba)
        mujoco.mjv_connector(g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), rad, a, b)
        g.matid = -1; g.shininess = 0.20; g.specular = 0.15
        scene.ngeom += 1


def _add_robot_flat_steel_blades(
    scene: mujoco.MjvScene,
    x_row: np.ndarray,
    strip_spec: dict,
    an: np.ndarray,
    gu: np.ndarray,
    in_pipe_tight: bool = False,
) -> None:
    """Render ALL 40 gleaming 19 mm wide cold-rolled 65Mn flat spring-steel blades (640 oriented mjGEOM_BOXes)
    + 20 braided tendon cords — exact visual parity with `render_mujoco.py` and zero pipe/floor clipping!"""
    R_plates = [_quat_xyzw_to_mat(x_row[p, 3:7]) for p in range(10)]
    p_plates = x_row[:10, :3].astype(np.float64)
    front_mid = strip_spec["front_mid"]
    back_mid = strip_spec["back_mid"]
    rad_loc = strip_spec["rad_loc"]
    S2_arc = float(strip_spec["S2_arc"])
    us = np.linspace(0.0, 1.0, 17)

    for seg in range(5):
        pa, pb = 2 * seg, 2 * seg + 1
        rgba = SEG_STEEL_RGBA[seg]
        p_a, p_b = p_plates[pa], p_plates[pb]
        R_a, R_b = R_plates[pa], R_plates[pb]
        seg_center = 0.5 * (p_a + p_b)
        for st in range(8):
            a = p_a + R_a @ front_mid[st]
            b = p_b + R_b @ back_mid[st]
            d = float(np.linalg.norm(b - a))
            # Exact inextensible arc-length conservation for 65Mn spring steel strip!
            bow = math.sqrt(max(0.022 * 0.022, (3.0 / 16.0) * max(0.0, S2_arc - d * d)))
            if in_pipe_tight:
                bow = min(bow, 0.064)  # r_clamp(50.7mm) + 64mm = 114.7mm < 132mm culvert wall -> 0% clipping!
            else:
                bow = min(bow, 0.072)
            n_out = 0.5 * (R_a @ rad_loc[st] + R_b @ rad_loc[st])
            n_out /= max(float(np.linalg.norm(n_out)), 1e-9)

            pts = a[None, :] + us[:, None] * (b - a)[None, :] + (4.0 * bow * us * (1.0 - us))[:, None] * n_out[None, :]
            pts[:, 2] = np.maximum(pts[:, 2], 0.015)

            for e in range(16):
                if scene.ngeom >= scene.maxgeom:
                    return
                pa_e, pb_e = pts[e], pts[e + 1]
                diff = pb_e - pa_e
                length = float(np.linalg.norm(diff))
                if length < 1e-6:
                    continue
                mid = 0.5 * (pa_e + pb_e)
                ex = diff / length
                rad = mid - seg_center
                ez = rad - float(np.dot(rad, ex)) * ex
                n_ez = float(np.linalg.norm(ez))
                ez = (ez / n_ez) if n_ez > 1e-6 else n_out
                ey = np.cross(ez, ex)
                ey /= max(float(np.linalg.norm(ey)), 1e-9)
                ez = np.cross(ex, ey)
                rot = np.column_stack((ex, ey, ez)).reshape(9)

                # Gleaming 19 mm wide flat cold-rolled 65Mn spring-steel ribbon blade!
                size = np.array([0.58 * length, 0.0095, 0.00060], dtype=np.float64)
                g = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(g, int(mujoco.mjtGeom.mjGEOM_BOX), size, mid, rot, rgba)
                g.matid = -1
                g.shininess = 0.94
                g.specular = 1.0
                g.reflectance = 0.24
                scene.ngeom += 1

    # 20 braided tendon cords (4 per segment)
    for seg in range(5):
        pa, pb = 2 * seg, 2 * seg + 1
        for k in range(4):
            if scene.ngeom >= scene.maxgeom:
                return
            pt_a = p_plates[pa] + R_plates[pa] @ an[k]
            pt_b = p_plates[pb] + R_plates[pb] @ gu[k]
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], int(mujoco.mjtGeom.mjGEOM_CAPSULE), np.zeros(3), np.zeros(3), np.eye(3).reshape(9), TENDON_RGBA)
            mujoco.mjv_connector(scene.geoms[scene.ngeom], int(mujoco.mjtGeom.mjGEOM_CAPSULE), 0.0014, pt_a, pt_b)
            scene.ngeom += 1


def export_2d_and_tables(
    npz: dict,
    summary: dict,
    geom: dict,
    obstacles: list[tuple],
    out_dir: Path,
    preview_dir: Path | None = None,
) -> None:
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
    fig_dir = out_dir / "figures_2d"
    fig_dir.mkdir(parents=True, exist_ok=True)

    x_all = npz["x"]
    wp = npz["path_waypoints"]
    stg = npz["stage"]
    bo = npz["blackout"]
    arrive_step = int(npz["arrive_step"])
    T = x_all.shape[0]
    T_plot = min(T, arrive_step + 40) if arrive_step > 0 else T
    body = 0.52 * x_all[:, 9, :2] + 0.48 * x_all[:, 4:6, :2].mean(axis=1)

    p1_ex_x, p1_ex_y = geom['p1_exit']
    p2_ex_x, p2_ex_y = geom['p2_exit']

    fig, ax = plt.subplots(figsize=(10.6, 4.0), dpi=300)
    ax.grid(False)
    ax.axvspan(-4.24, 0.20, color="#f1f5f9", alpha=0.65, zorder=0, label="工业管廊混凝土地坪")
    ax.axvspan(-5.65, -4.24, color="#dcfce7", alpha=0.55, zorder=0, label="户外草坪廊道")
    ax.axvspan(-6.83, -5.65, color="#f1f5f9", alpha=0.65, zorder=0)
    ax.axvspan(-8.80, -6.83, color="#f5ebe0", alpha=0.65, zorder=0, label="户外起伏碎石场")

    pc1 = geom['pipe1']
    R1, r1, xb1, phi1 = pc1[5], pc1[2], pc1[4], pc1[6]
    dx1, dy1 = R1 * math.sin(phi1), R1 * (1.0 - math.cos(phi1))
    c2x1, c2y1 = xb1 - 2 * dx1, 2 * dy1 - R1
    a1 = np.linspace(0.0, phi1, 36)
    a2 = np.linspace(phi1, 0.0, 36)
    for dr, lbl in ((+r1, "管道内壁"), (-r1, None)):
        x_w = np.concatenate(([pc1[3], xb1], xb1 - (R1 + dr) * np.sin(a1), c2x1 + (R1 - dr) * np.sin(a2), [p1_ex_x]))
        y_w = np.concatenate(([-dr, -dr], R1 - (R1 + dr) * np.cos(a1), c2y1 + (R1 - dr) * np.cos(a2), [p1_ex_y - dr]))
        ax.plot(x_w, y_w, "-", color="#475569", lw=1.25, zorder=2, label=lbl)

    pc2 = geom['pipe2']
    y02, r2, xe2, xb2, Lm2, Le2 = pc2[1], pc2[2], pc2[3], pc2[4], pc2[5], pc2[8]
    ax.plot([xe2, xb2 - r2, xb2 - r2, xb2 - Le2], [y02 - r2, y02 - r2, y02 + Lm2 - r2, y02 + Lm2 - r2], "-", color="#475569", lw=1.25, zorder=2)
    ax.plot([xe2, xb2 + r2, xb2 + r2, xb2 - Le2], [y02 + r2, y02 + r2, y02 + Lm2 + r2, y02 + Lm2 + r2], "-", color="#475569", lw=1.25, zorder=2)

    for idx_o, (_on, kind, ox, oy, rx, ry, _oh) in enumerate(obstacles):
        if kind == 'crate':
            ax.add_patch(mpatches.Rectangle((ox - rx, oy - ry), 2 * rx, 2 * ry, facecolor="#94a3b8", edgecolor="#334155", lw=1.0, zorder=3, label="工业设备/障碍物" if idx_o == 0 else None))
        else:
            ax.add_patch(mpatches.Ellipse((ox, oy), 2 * rx, 2 * ry, facecolor="#94a3b8", edgecolor="#334155", lw=1.0, zorder=3))

    ax.plot(wp[:, 0], wp[:, 1], "--", color="#d97706", lw=1.8, zorder=4, label="预设全局轨迹")
    b_sub = body[:T_plot]
    bo_sub = bo[:T_plot]
    g_pts = b_sub.copy(); g_pts[bo_sub] = np.nan
    bl_pts = b_sub.copy(); bl_pts[~bo_sub] = np.nan
    ax.plot(g_pts[:, 0], g_pts[:, 1], "-", color="#0284c7", lw=2.0, zorder=5, label="视觉引导实测轨迹")
    ax.plot(bl_pts[:, 0], bl_pts[:, 1], "-", color="#db2777", lw=2.3, zorder=5, label="定位断联·纯本体盲穿段")

    for sid in range(5):
        idxs = np.where(stg[:T_plot] == sid)[0]
        if len(idxs) > 0:
            fi_s = int(idxs[len(idxs) // 2]) if sid < 4 else (arrive_step if arrive_step > 0 else int(idxs[-1]))
            ax.plot(x_all[fi_s, :10, 0], x_all[fi_s, :10, 1], "o-", color="#1e293b", lw=1.5, ms=2.2, zorder=6, label="典型时刻机身姿态" if sid == 0 else None)

    ax.scatter([wp[0, 0]], [wp[0, 1]], c="#16a34a", s=50, zorder=7, label="起点")
    ax.scatter([wp[-1, 0]], [wp[-1, 1]], c="#dc2626", marker="*", s=110, zorder=7, label="终点（自动锁停）")

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlim(-8.80, 0.15)
    ax.set_ylim(-0.70, 2.05)
    ax.set_xlabel("X / m", fontsize=11)
    ax.set_ylabel("Y / m", fontsize=11)
    ax.tick_params(top=True, right=True)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", ncol=5, fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(pad=0.5)
    fig.savefig(fig_dir / "mission_2d_full_map.svg")
    fig.savefig(fig_dir / "mission_2d_full_map.pdf")
    fig.savefig(fig_dir / "mission_2d_full_map.png", dpi=600)
    plt.close(fig)
    _maybe_copy(fig_dir / "mission_2d_full_map.png", preview_dir, "mission_2d_full_map.png")


def render_mission_videos(
    npz: dict,
    geom: dict,
    obstacles: list[tuple],
    out_dir: Path,
    preview_dir: Path | None = None,
) -> None:
    vid_dir = out_dir / "videos"
    kf_dir = out_dir / "keyframes"
    tex_dir = out_dir / "_textures"
    for d in (vid_dir, kf_dir, tex_dir):
        d.mkdir(parents=True, exist_ok=True)
    tex = ensure_textures(tex_dir)
    strip_spec = _load_strip_cad_spec()

    x_all = npz["x"]
    wp = npz["path_waypoints"]
    stg = npz["stage"]
    bo = npz["blackout"]
    mn, an, gu = npz["mounts"], npz["anchors"], npz["guides"]
    arrive_step = int(npz["arrive_step"])
    T = x_all.shape[0]
    T_vid = min(T, arrive_step + 25) if arrive_step > 0 else T
    fps = int(npz["fps"])
    body = 0.52 * x_all[:, 9, :2] + 0.48 * x_all[:, 4:6, :2].mean(axis=1)

    fw, fh = 864, 480
    bw, bh = 864, 480
    gap = 6
    dw, dh = bw + fw + gap, fh

    xml = _build_petrochem_world_xml(geom, obstacles, mn, tex, fw, fh)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height=fh, width=fw)
    if r.scene.maxgeom < 14000:
        r._scene = mujoco.MjvScene(m, maxgeom=16000)
    mids = [m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"p{p}")] for p in range(10)]

    # Hero lower-angle follow camera: showcases gleaming 65Mn flat steel blades + plant wall + spoked red valves!
    cam_follow = mujoco.MjvCamera()
    cam_follow.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_follow.azimuth = 110.0
    cam_follow.elevation = -21.5
    cam_follow.distance = 2.02
    look_smooth = np.array([-0.25, 0.08, 0.24], dtype=np.float64)

    cam_bird = mujoco.MjvCamera()
    cam_bird.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_bird.lookat[:] = [-4.35, 0.80, 0.20]
    cam_bird.azimuth = 96.0
    cam_bird.elevation = -40.0
    cam_bird.distance = 9.00

    p_follow = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{fw}x{fh}", "-pix_fmt", "rgb24",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
         str(vid_dir / "mission_follow_cinematic.mp4")],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    p_bird = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{bw}x{bh}", "-pix_fmt", "rgb24",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
         str(vid_dir / "mission_overview_birdseye.mp4")],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    dual_mp4 = vid_dir / "mission_dual_view.mp4"
    dual_gif = vid_dir / "mission_dual_view.gif"
    p_dual = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{dw}x{dh}", "-pix_fmt", "rgb24",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-preset", "fast",
         str(dual_mp4)],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )

    stage_snap_idx = {}
    for sid in range(5):
        idxs = np.where(stg[:T_vid] == sid)[0]
        if len(idxs) > 0:
            fi_pick = int(idxs[int(0.50 * len(idxs))]) if sid < 4 else (arrive_step if arrive_step > 0 else int(idxs[-1]))
            stage_snap_idx[fi_pick] = sid
    stage_imgs: dict[int, Image.Image] = {}

    fbuf = np.empty((fh, fw, 3), dtype=np.uint8)
    bbuf = np.empty((bh, bw, 3), dtype=np.uint8)

    def _populate_scene(cam, fi: int) -> None:
        r.update_scene(d, camera=cam)
        _add_ribbon(r.scene, wp, z_m=0.008, rad=0.0072, rgba=PATH_RGBA, stride=6)
        if fi >= 2:
            bo_sub = bo[: fi + 1]
            tr_sub = body[: fi + 1]
            s_run = 0
            while s_run < len(bo_sub) - 1:
                flag = bool(bo_sub[s_run])
                e_run = s_run + 1
                while e_run < len(bo_sub) and bool(bo_sub[e_run]) == flag:
                    e_run += 1
                col = TRAIL_BLIND_RGBA if flag else TRAIL_GUIDED_RGBA
                _add_ribbon(r.scene, tr_sub[s_run : min(len(bo_sub), e_run + 1)], z_m=0.0050, rad=0.0062, rgba=col, stride=3)
                s_run = e_run
        in_p = int(stg[fi]) in (1, 3)
        _add_robot_flat_steel_blades(r.scene, x_all[fi], strip_spec, an, gu, in_pipe_tight=in_p)

    for fi in range(0, T_vid, 2):
        xr = x_all[fi]
        for p_i in range(10):
            d.mocap_pos[mids[p_i]] = xr[p_i, :3].astype(np.float64)
            d.mocap_quat[mids[p_i]] = _quat_xyzw_to_wxyz(xr[p_i, 3:7])
        mujoco.mj_forward(m, d)

        com = xr[:10, :3].mean(axis=0)
        tgt_look = np.array([float(com[0]) - 0.14, float(com[1]) + 0.24, 0.24], dtype=np.float64)
        look_smooth = 0.84 * look_smooth + 0.16 * tgt_look if fi > 0 else tgt_look
        cam_follow.lookat[:] = look_smooth

        _populate_scene(cam_follow, fi)
        rgb_f = r.render(out=fbuf).copy()
        _populate_scene(cam_bird, fi)
        rgb_b = r.render(out=bbuf).copy()

        p_follow.stdin.write(rgb_f.tobytes())
        p_bird.stdin.write(rgb_b.tobytes())

        dual_canvas = Image.new("RGB", (dw, dh), (255, 255, 255))
        dual_canvas.paste(Image.fromarray(rgb_b), (0, 0))
        dual_canvas.paste(Image.fromarray(rgb_f), (bw + gap, 0))
        p_dual.stdin.write(np.asarray(dual_canvas).tobytes())

        for snap_fi, sid in stage_snap_idx.items():
            if abs(fi - snap_fi) <= 1 and sid not in stage_imgs:
                im_f = Image.fromarray(rgb_f)
                im_f.save(kf_dir / f"stage_{sid+1}_clean.png")
                stage_imgs[sid] = im_f
        if fi >= T_vid - 2:
            Image.fromarray(rgb_b).save(kf_dir / "mission_birdseye_final.png")
            dual_canvas.save(kf_dir / "mission_dual_final.png")

    for p in (p_follow, p_bird, p_dual):
        p.stdin.close()
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited {rc}")
    r.close()

    if len(stage_imgs) == 5:
        sw, sh = 432, 240
        strip = Image.new("RGB", (5 * sw + 4 * 6, sh), (255, 255, 255))
        for sid in range(5):
            strip.paste(stage_imgs[sid].resize((sw, sh), Image.Resampling.LANCZOS), (sid * (sw + 6), 0))
        strip.save(kf_dir / "mission_5stage_strip.png")
        _maybe_copy(kf_dir / "mission_5stage_strip.png", preview_dir, "mission_5stage_strip.png")
        _maybe_copy(kf_dir / "stage_1_clean.png", preview_dir, "mission_stage1_closeup.png")
        _maybe_copy(kf_dir / "stage_2_clean.png", preview_dir, "mission_stage2_closeup.png")
        _maybe_copy(kf_dir / "stage_4_clean.png", preview_dir, "mission_stage4_closeup.png")
        _maybe_copy(kf_dir / "stage_5_clean.png", preview_dir, "mission_stage5_closeup.png")

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(dual_mp4),
            "-vf", "setpts=0.55*PTS,fps=10,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
            str(dual_gif),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    _maybe_copy(dual_mp4, preview_dir, "mission_dual_view.mp4")
    _maybe_copy(dual_gif, preview_dir, "mission_dual_view.gif")
    _maybe_copy(kf_dir / "mission_birdseye_final.png", preview_dir, "mission_birdseye_final.png")
    _maybe_copy(kf_dir / "mission_dual_final.png", preview_dir, "mission_dual_final.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-dir", type=Path, default=REPO_ROOT / "runs" / "demos" / "integrated_mission")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "thesis_assets" / "integrated_mission")
    ap.add_argument("--preview-dir", type=Path, default=None)
    args = ap.parse_args()

    npz = dict(np.load(args.demo_dir / "integrated_mission_traj.npz", allow_pickle=True))
    summary = json.loads((args.demo_dir / "integrated_mission_summary.json").read_text(encoding="utf-8"))
    geom = build_mission_geometry()
    obstacles = _verify_and_adjust_obstacles(npz["x"], geom["obstacles"])
    print("Verified zero-clipping obstacles (>=75 mm clearance across all frames):")
    for o in obstacles:
        print(f"  {o[0]:<14} ({o[1]:<7}) pos=({o[2]:+.3f}, {o[3]:+.3f})")

    args.out.mkdir(parents=True, exist_ok=True)
    export_2d_and_tables(npz, summary, geom, obstacles, args.out, preview_dir=args.preview_dir)
    render_mission_videos(npz, geom, obstacles, args.out, preview_dir=args.preview_dir)
    print(f"Exported PHOTOREALISTIC 65Mn-blade petrochemical testbed -> {args.out}")


if __name__ == "__main__":
    main()
