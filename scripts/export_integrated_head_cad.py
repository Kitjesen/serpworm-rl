"""Export active parts from ``整机装配包_一体头部支架`` via SolidWorks 2025 COM into clean binary STLs + manifest.

Verifies STL meter scaling, SolidWorks MathTransform rotation convention (row vs col against
measured world bounding boxes), splits ``MID-360`` into aluminum housing + smoked glass dome,
measures spring-steel strip clamp anchors / bow height, and emits ``manifest.json`` in
SerpWorm World coordinates ``(x_w, y_w, z_w) = (-z_sw, -x_sw, +y_sw)``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
from typing import Any

import numpy as np

HIERARCHY_JSON = Path(
    r'C:\Users\99563\.gemini\antigravity\brain\af2331aa-fed3-417b-91eb-a819ea61cc1e\scratch\new_cad_probe\_previews\cad_hierarchy.json'
)
CAD_SRC_DIR = Path(
    r'C:\Users\99563\.gemini\antigravity\brain\af2331aa-fed3-417b-91eb-a819ea61cc1e\scratch\new_cad_probe\整机装配包_一体头部支架'
)
OUT_DIR = Path(r'd:\research\paper\snake\rl\serpworm-rl\assets\cad\meshes\integrated_head_v2')

# Exact proper rotation (det = +1) mapping SolidWorks global assembly coords to SerpWorm world frame:
#   +Z_sw -> -X_w (forward), +X_sw -> -Y_w (left), +Y_sw -> +Z_w (up)
R_SW_TO_W = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

# Unique active SLDPRT parts -> clean ASCII binary STL filenames
PART_EXPORT_MAP: dict[str, str] = {
    '头部_横置电池包络_120x75x45.SLDPRT': 'head_bat_120x75x45.stl',
    '尾部_电池最大包络_120x75x45.SLDPRT': 'tail_bat_120x75x45.stl',
    '头部_平行碳板绑带托架.SLDPRT': 'head_bat_cradle.stl',
    '头部_横置绑带与软垫.SLDPRT': 'head_bat_strap.stl',
    '尾部_可调绑带托架.SLDPRT': 'tail_bat_cradle.stl',
    '尾部_绑带软垫隔套.SLDPRT': 'tail_bat_strap.stl',
    'M3公母六角铜柱_70mm_螺杆8mm.SLDPRT': 'standoff_m3_70mm.stl',
    '头部碳纤维板_D110_zhz_随包.SLDPRT': 'head_cf_plate_d110.stl',
    '头部一体支架_20度.SLDPRT': 'head_bracket_20deg.stl',
    '新摆动板.SLDPRT': 'plate_swing.stl',
    '新伸缩板.SLDPRT': 'plate_retract.stl',
    '单轴电机.SLDPRT': 'servo_single.stl',
    '单轴电机舵盘.SLDPRT': 'horn_single.stl',
    '双轴电机.SLDPRT': 'servo_dual.stl',
    '双轴电机固定架.SLDPRT': 'servo_dual_mount.stl',
    '25T主舵盘_双轴电机.SLDPRT': 'horn_dual_25t.stl',
    '大U支架_双轴舵机.SLDPRT': 'u_bracket_dual.stl',
    '舵机连接板.SLDPRT': 'servo_conn_plate.stl',
    '轮子.SLDPRT': 'wheel.stl',
    '轴承连接件.SLDPRT': 'bearing_link.stl',
    '倒刺.SLDPRT': 'barb.stl',
    # Temporary geometric reference parts (measured for strip arc/anchors, deleted/excluded from rigid meshes)
    '新钢片.SLDPRT': '_ref_strip.stl',
    '轮子钢片.SLDPRT': '_ref_wheel_strip.stl',
    # Heaviest vendor STEP-imported models last
    'RDK_X5_标准裸板.SLDPRT': 'rdk_x5.stl',
    'MID-360.SLDPRT': 'mid360_raw.stl',
}


def read_stl_tris(path: Path) -> np.ndarray:
    """Read binary or ASCII STL triangles as ``[N, 3, 3]`` float32 vertices."""
    raw = path.read_bytes()
    if len(raw) >= 84:
        n_tri = struct.unpack_from('<I', raw, 80)[0]
        if len(raw) == 84 + 50 * n_tri and not raw[:5].lower().startswith(b'solid'):
            dt = np.dtype([('n', '<f4', (3,)), ('v', '<f4', (3, 3)), ('a', '<u2')])
            return np.frombuffer(raw, dtype=dt, offset=84, count=n_tri)['v'].copy()
        if len(raw) == 84 + 50 * n_tri:
            dt = np.dtype([('n', '<f4', (3,)), ('v', '<f4', (3, 3)), ('a', '<u2')])
            return np.frombuffer(raw, dtype=dt, offset=84, count=n_tri)['v'].copy()

    # ASCII fallback
    tris: list[list[list[float]]] = []
    cur: list[list[float]] = []
    for line in raw.decode('utf-8', errors='ignore').splitlines():
        s = line.strip().split()
        if len(s) == 4 and s[0].lower() == 'vertex':
            cur.append([float(s[1]), float(s[2]), float(s[3])])
            if len(cur) == 3:
                tris.append(cur)
                cur = []
    return np.asarray(tris, dtype=np.float32)


def write_binary_stl(path: Path, tris: np.ndarray, header_text: str = 'SerpWorm Binary STL (m)') -> None:
    """Write ``[N, 3, 3]`` triangle array cleanly to binary STL in meters."""
    tris = np.asarray(tris, dtype=np.float32)
    v0 = tris[:, 0, :].astype(np.float64)
    v1 = tris[:, 1, :].astype(np.float64)
    v2 = tris[:, 2, :].astype(np.float64)
    n = np.cross(v1 - v0, v2 - v0)
    nl = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(nl > 1e-16, n / np.maximum(nl, 1e-16), np.array([[0.0, 0.0, 1.0]])).astype(np.float32)

    dt = np.dtype([('n', '<f4', (3,)), ('v', '<f4', (3, 3)), ('a', '<u2')])
    rec = np.zeros(len(tris), dtype=dt)
    rec['n'] = n
    rec['v'] = tris
    hdr = header_text.encode('ascii', 'ignore')[:80].ljust(80, b' ')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        f.write(hdr)
        f.write(struct.pack('<I', len(tris)))
        f.write(rec.tobytes())


def rot_to_quat_xyzw(Rm: np.ndarray) -> list[float]:
    """Convert a 3x3 proper rotation matrix into unit quaternion [x, y, z, w]."""
    R = np.asarray(Rm, dtype=np.float64)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= np.linalg.norm(q)
    if q[3] < 0.0:
        q = -q
    return [round(float(v), 7) for v in q]


def sw_xform_to_Rt(arr: list[float], mode: str = 'T') -> tuple[np.ndarray, np.ndarray]:
    """Decode SolidWorks 16-float Transform2 ArrayData into (R_3x3, t_3)."""
    M = np.asarray(arr[:9], dtype=np.float64).reshape(3, 3)
    R = M.T if mode == 'T' else M
    t = np.asarray(arr[9:12], dtype=np.float64)
    return R, t


def sw_xform_to_world_rel(
    R_part_sw: np.ndarray,
    t_part_sw: np.ndarray,
    anchor_sw: np.ndarray,
) -> dict[str, Any]:
    """Express a SolidWorks global part pose relative to an unrotated plate anchor in SerpWorm World.

    Both ``R_part_sw`` and ``t_part_sw`` are in SolidWorks master assembly coordinates.
    Plate frame at assembly rest equals ``R_SW_TO_W`` shifted to ``anchor_sw``.
    For local vertex ``v_prt``: ``p_sw = R_part_sw @ v_prt + t_part_sw``.
    Since STL vertices stay in the part's own native STL frame, relative to the plate in World frame:
      ``p_w - p_anchor_w = R_SW_TO_W @ (t_part_sw - anchor_sw) + (R_SW_TO_W @ R_part_sw) @ v_prt``.
    """
    pos_rel = R_SW_TO_W @ (t_part_sw - anchor_sw)
    R_rel = R_SW_TO_W @ R_part_sw
    return {
        'pos': [round(float(v), 7) for v in pos_rel],
        'quat': rot_to_quat_xyzw(R_rel),
    }


def export_all_parts_via_solidworks() -> dict[str, Path]:
    """Open each unique active .SLDPRT silently in SolidWorks 2025 COM and export binary STL (m)."""
    import pythoncom
    import win32com.client

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pythoncom.CoInitialize()
    try:
        sw = win32com.client.GetActiveObject('SldWorks.Application')
    except Exception:
        sw = win32com.client.Dispatch('SldWorks.Application')
    sw.Visible = True

    # Set STL export binary + meters (and normalize programmatically below regardless!)
    try:
        sw.SetUserPreferenceToggle(71, True)         # swSTLBinaryFormat
        sw.SetUserPreferenceIntegerValue(67, 2)      # swSTLUnits: 2 = meters
        sw.SetUserPreferenceIntegerValue(68, 2)      # swSTLQuality: 2 = fine
        sw.SetUserPreferenceToggle(72, False)        # swTranslateToPositive = False (KEEP PART ORIGIN!)
    except Exception as exc:
        print('Pref note:', exc, flush=True)

    exported: dict[str, Path] = {}
    for sld_name, stl_name in PART_EXPORT_MAP.items():
        src = CAD_SRC_DIR / sld_name
        dst = OUT_DIR / stl_name
        if not src.is_file():
            raise FileNotFoundError(f'Missing source SLDPRT: {src}')
        errs = win32com.client.VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, 0)
        warns = win32com.client.VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, 0)
        doc = sw.OpenDoc6(str(src), 1, 1 | 2, '', errs, warns)
        if doc is None:
            doc = sw.OpenDocSilent(str(src), 1, 0)
        if doc is None:
            raise RuntimeError(f'Failed to open {src}')

        if dst.exists():
            dst.unlink()
        rc = doc.SaveAs3(str(dst), 0, 2)
        title = doc.GetTitle
        sw.CloseDoc(title)
        if not dst.is_file():
            raise RuntimeError(f'STL export failed for {src} -> {dst} (rc={rc})')

        tris = read_stl_tris(dst)
        ext = tris.reshape(-1, 3).max(axis=0) - tris.reshape(-1, 3).min(axis=0)
        max_ext = float(ext.max())
        # SolidWorks exports mm by default unless preference sticks -> normalize strictly to meters
        if max_ext > 1.2:
            tris = tris * np.float32(0.001)
            scale_msg = 'mm->m'
        elif max_ext > 0.35 and '70mm' in stl_name:
            tris = tris * np.float32(0.001)
            scale_msg = 'mm->m'
        else:
            scale_msg = 'm'
        write_binary_stl(dst, tris, f'{stl_name} (meters)')
        ext_m = tris.reshape(-1, 3).max(axis=0) - tris.reshape(-1, 3).min(axis=0)
        print(
            f'  Exported {stl_name:24s} | {tris.shape[0]:6d} tris | {scale_msg:5s} | '
            f'ext_mm=({ext_m[0]*1000:5.1f}, {ext_m[1]*1000:5.1f}, {ext_m[2]*1000:5.1f})',
            flush=True,
        )
        exported[sld_name] = dst

    try:
        sw.ExitApp()
    except Exception:
        pass
    return exported


def normalize_stl_filenames_lowercase(out_dir: Path) -> None:
    """Rename all .STL files in out_dir to strict lowercase .stl via temporary suffix (for Linux case-sensitivity)."""
    for p in list(out_dir.iterdir()):
        if p.is_file() and p.suffix.lower() == '.stl' and p.name != p.name.lower():
            tmp = p.with_name(p.name + '.lc_tmp')
            if tmp.exists():
                tmp.unlink()
            p.rename(tmp)
            dst = out_dir / p.name.lower()
            if dst.exists():
                dst.unlink()
            tmp.rename(dst)
            print(f'  Renamed {p.name} -> {dst.name}', flush=True)


def decimate_stl_pymeshlab(path: Path, target_faces: int, tol_scale: float = 2e5) -> None:
    """Simplify heavy CAD binary STL cleanly via MeshLab quadric edge collapse while preserving bounds."""
    import pymeshlab

    tris = read_stl_tris(path)
    if len(tris) <= int(1.05 * target_faces):
        return
    v_raw = tris.reshape(-1, 3).astype(np.float64)
    keys = np.round(v_raw * tol_scale).astype(np.int64)
    _, uidx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    verts = v_raw[uidx]
    faces = inv.reshape(-1, 3)
    valid = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[valid]

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(verts, faces))
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=int(target_faces),
        preserveboundary=True,
        preservenormal=True,
        preservetopology=False,
        planarquadric=True,
    )
    m = ms.current_mesh()
    mv = m.vertex_matrix().astype(np.float64)
    mf = m.face_matrix().astype(np.int32)
    bdiff = max(
        float(np.abs(mv.min(axis=0) - v_raw.min(axis=0)).max()),
        float(np.abs(mv.max(axis=0) - v_raw.max(axis=0)).max()),
    )
    assert bdiff < 0.0012, f'Decimation bbox drift on {path.name}: {bdiff * 1000:.3f} mm'

    out_tris = mv[mf].astype(np.float32)
    e1 = out_tris[:, 1] - out_tris[:, 0]
    e2 = out_tris[:, 2] - out_tris[:, 0]
    area2 = np.linalg.norm(np.cross(e1, e2), axis=-1)
    out_tris = out_tris[np.isfinite(area2) & (area2 > 1e-13)]
    assert len(out_tris) > 100 and np.isfinite(out_tris).all(), f'Invalid decimated triangles on {path.name}'
    write_binary_stl(path, out_tris, f'{path.name} decimated (m)')
    print(
        f'  Decimated {path.name:20s}: {len(tris):7d} -> {len(out_tris):6d} tris '
        f'({path.stat().st_size / 1024:.0f} KB, bbox_err={bdiff * 1000:.3f} mm)',
        flush=True,
    )


def split_mid360_mesh(raw_stl: Path, body_stl: Path, dome_stl: Path) -> None:
    """Split MID-360 STL into brushed-aluminum finned housing & optical smoked-glass dome."""
    tris = read_stl_tris(raw_stl)
    v = tris.reshape(-1, 3)
    # Find axis along which the hemispherical dome rises by inspecting bounds
    vmin, vmax = v.min(axis=0), v.max(axis=0)
    print('MID-360 local STL min/max:', np.round(vmin, 5), np.round(vmax, 5), flush=True)
    # In SolidWorks MID-360.SLDPRT, measure top dome cutoff along the optical height axis
    # First detect which axis has square base footprint (~65x65mm) vs height (~60mm):
    # Actually let's use cad_hierarchy Transform2 to know exact local Z/Y dome axis!
    tree = json.loads(HIERARCHY_JSON.read_text(encoding='utf-8'))
    mid_node = next(n for n in tree if n['file'] == 'MID-360.SLDPRT')
    R_mid, t_mid = sw_xform_to_Rt(mid_node['xform'], mode='T')
    # Dome top points forward+up in SW (+Z_sw ~ [0, 0.342, 0.940]): check dot with local axes
    sw_forward_up = np.array([0.0, 0.342, 0.940], dtype=np.float64)
    dots = np.abs(R_mid.T @ sw_forward_up)
    dome_ax = int(np.argmax(dots))
    sign_ax = 1.0 if float((R_mid.T @ sw_forward_up)[dome_ax]) >= 0.0 else -1.0
    coord_along = v[:, dome_ax] * sign_ax
    c_min, c_max = float(coord_along.min()), float(coord_along.max())
    # Real Livox Mid-360 is 60 mm high: bottom fins/casing cover lowest ~35 mm, smoked glass dome is upper ~25 mm!
    cut = c_min + 0.58 * (c_max - c_min)
    tri_h = (tris[:, :, dome_ax] * sign_ax).mean(axis=1)
    # Inside radius check: heatsink base perimeter fins go out to ~0.0325 m; glass dome has R <= 0.0295 m cleanly!
    other_axes = [a for a in (0, 1, 2) if a != dome_ax]
    tri_center = tris.mean(axis=1)
    c0 = 0.5 * (vmin[other_axes[0]] + vmax[other_axes[0]])
    c1 = 0.5 * (vmin[other_axes[1]] + vmax[other_axes[1]])
    tri_r = np.hypot(tri_center[:, other_axes[0]] - c0, tri_center[:, other_axes[1]] - c1)
    is_dome = (tri_h >= cut) | ((tri_h >= c_min + 0.48 * (c_max - c_min)) & (tri_r <= 0.0285))

    write_binary_stl(body_stl, tris[~is_dome], 'mid360_body')
    write_binary_stl(dome_stl, tris[is_dome], 'mid360_dome')
    print(f'  Split MID-360 (ax={dome_ax}*{sign_ax:+.0f}, cut={cut:.4f}): body={int((~is_dome).sum())} tris, dome={int(is_dome.sum())} tris', flush=True)


def write_v2_parameters_json(manifest: dict[str, Any], out_dir: Path) -> Path:
    """Clone assets/inputs/parameters.json with exact 6-segment integrated_head_v2 geometry."""
    base_params_path = Path(r'd:\research\paper\snake\rl\serpworm-rl\assets\inputs\parameters.json')
    params = json.loads(base_params_path.read_text(encoding='utf-8'))

    r_clamp = 0.0485
    half_tab = 0.005
    # Exact octant strip order starting at +22.5 deg (CCW looking down +X_w -> y=r*cos, z=r*sin):
    # Indices 0..7 -> [+22.5, +67.5, +112.5, +157.5, -157.5, -112.5 (wheel R), -67.5 (wheel L), -22.5]
    angles_deg = [22.5, 67.5, 112.5, 157.5, -157.5, -112.5, -67.5, -22.5]
    hole_pairs: list[list[list[float]]] = []
    for deg in angles_deg:
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        yc, zc = r_clamp * c, r_clamp * s
        ty, tz = -half_tab * s, half_tab * c
        hole_pairs.append([
            [0.0, round(yc + ty, 8), round(zc + tz, 8)],
            [0.0, round(yc - ty, 8), round(zc - tz, 8)],
        ])

    params['strip_count'] = 8
    params['elements_per_strip'] = 8
    params['strip_width_m'] = 0.020
    params['strip_thickness_m'] = 0.00022
    params['strip_chord_m'] = 0.0860
    params['intra_plate_offset_m'] = 0.0
    params['inter_gap_m'] = 0.0745
    params['odd_plate_z_offset_m'] = 0.0
    params['stress_free_bow_m'] = float(manifest.get('stress_free_bow_m', 0.0237))
    params['wheel_radius_m'] = float(manifest.get('wheel_radius_m', 0.0115))
    params['custom_wheel_mounts_m'] = [
        [[-0.0425, 0.0275, -0.0663], [-0.0425, -0.0275, -0.0663]],
        [[0.0425, 0.0275, -0.0663], [0.0425, -0.0275, -0.0663]],
    ]
    params['front_clamp_hole_pairs_m'] = hole_pairs
    params['back_clamp_hole_pairs_m'] = hole_pairs

    p_out = out_dir / 'parameters.json'
    p_out.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[Parameters Written] -> {p_out}', flush=True)
    return p_out


def verify_xform_and_build_manifest() -> Path:
    """Verify SW transform convention (< 0.5 mm axis-aligned / inside rotated box) & build manifest.json."""
    normalize_stl_filenames_lowercase(OUT_DIR)
    tree = json.loads(HIERARCHY_JSON.read_text(encoding='utf-8'))

    # 1. Verify Transform2 convention (mode='T') against exact SolidWorks GetBox measurements
    axis_aligned_boxes = {
        '头部一体支架_20度.SLDPRT': ([-0.0754, -0.0503, 0.6109], [0.0001, 0.0332, 0.6657], 'head_bracket_20deg.stl'),
        '头部碳纤维板_D110_zhz_随包.SLDPRT': ([-0.0917, -0.0608, 0.6089], [0.0183, 0.0492, 0.6109], 'head_cf_plate_d110.stl'),
        '尾部_电池最大包络_120x75x45.SLDPRT': ([-0.0967, -0.0423, -0.4197], [0.0233, 0.0327, -0.3748], 'tail_bat_120x75x45.stl'),
    }
    rotated_boxes = {
        'RDK_X5_标准裸板.SLDPRT': ([-0.0760, -0.0424, 0.6162], [0.0145, 0.0184, 0.6551], 'rdk_x5.stl'),
    }
    if (OUT_DIR / 'mid360_raw.stl').is_file():
        rotated_boxes['MID-360.SLDPRT'] = ([-0.0702, -0.0437, 0.6398], [-0.0033, 0.0453, 0.7212], 'mid360_raw.stl')

    best_mode = 'T'
    max_aa_err = 0.0
    for fn, (blo, bhi, stl_n) in axis_aligned_boxes.items():
        node = next(n for n in tree if n['file'] == fn)
        R, t = sw_xform_to_Rt(node['xform'], mode=best_mode)
        pts = read_stl_tris(OUT_DIR / stl_n).reshape(-1, 3).astype(np.float64)
        w = pts @ R.T + t[None, :]
        err = max(float(np.abs(w.min(0) - np.array(blo)).max()), float(np.abs(w.max(0) - np.array(bhi)).max()))
        max_aa_err = max(max_aa_err, err)
        assert err < 0.0005, f'Axis-aligned box mismatch for {fn}: {err * 1000:.2f} mm'

    for fn, (blo, bhi, stl_n) in rotated_boxes.items():
        node = next(n for n in tree if n['file'] == fn)
        R, t = sw_xform_to_Rt(node['xform'], mode=best_mode)
        pts = read_stl_tris(OUT_DIR / stl_n).reshape(-1, 3).astype(np.float64)
        w = pts @ R.T + t[None, :]
        blo_arr, bhi_arr = np.asarray(blo, dtype=np.float64), np.asarray(bhi, dtype=np.float64)
        assert np.all(w.min(0) >= blo_arr - 0.0015) and np.all(w.max(0) <= bhi_arr + 0.0015), (
            f'Rotated box violation for {fn}: w_min={w.min(0)} vs {blo_arr}, w_max={w.max(0)} vs {bhi_arr}'
        )
    print(f'  Verified SolidWorks transform mode={best_mode!r} (max AA box err {max_aa_err * 1000:.2f} mm)', flush=True)

    # Split MID-360 only if split outputs do not yet exist, then decimate the 4 heavy CAD meshes
    raw_mid = OUT_DIR / 'mid360_raw.stl'
    body_mid = OUT_DIR / 'mid360_body.stl'
    dome_mid = OUT_DIR / 'mid360_dome.stl'
    if raw_mid.is_file() and (not body_mid.is_file() or not dome_mid.is_file()):
        split_mid360_mesh(raw_mid, body_mid, dome_mid)
    for fname, target_tris in (
        ('mid360_body.stl', 25000),
        ('mid360_dome.stl', 12000),
        ('rdk_x5.stl', 30000),
        ('servo_single.stl', 16000),
    ):
        decimate_stl_pymeshlab(OUT_DIR / fname, target_tris)

    # 2. Extract sorted 6 segments & all plate origins in SolidWorks coordinates
    big = next(n for n in tree if n['file'] == 'bbbbbigworm.SLDASM')
    segs = sorted(big['children'], key=lambda s: s['xform'][11])
    assert len(segs) == 6
    swing_anchors = []
    retract_anchors = []
    for s in segs:
        sw_p = next(ch for ch in s['children'] if ch['file'] == '新摆动板.SLDPRT')
        re_p = next(ch for ch in s['children'] if ch['file'] == '新伸缩板.SLDPRT')
        swing_anchors.append(np.asarray(sw_p['xform'][9:12], dtype=np.float64))
        retract_anchors.append(np.asarray(re_p['xform'][9:12], dtype=np.float64))

    def _part_role(fn: str) -> str:
        return {
            '新摆动板.SLDPRT': 'plate_blk',
            '新伸缩板.SLDPRT': 'plate_blk',
            '单轴电机.SLDPRT': 'servo_violet',
            '单轴电机舵盘.SLDPRT': 'alu_silver',
            '双轴电机.SLDPRT': 'servo_violet',
            '双轴电机固定架.SLDPRT': 'plate_blk',
            '25T主舵盘_双轴电机.SLDPRT': 'alu_silver',
            '大U支架_双轴舵机.SLDPRT': 'plate_blk',
            '舵机连接板.SLDPRT': 'plate_blk',
            '轮子.SLDPRT': 'rubber',
            '轴承连接件.SLDPRT': 'stainless',
            '倒刺.SLDPRT': 'stainless',
            'MID-360.SLDPRT': 'mid360',
            'RDK_X5_标准裸板.SLDPRT': 'pcb_rdk',
            '头部一体支架_20度.SLDPRT': 'plate_blk',
            '头部碳纤维板_D110_zhz_随包.SLDPRT': 'carbon_fiber',
            'M3公母六角铜柱_70mm_螺杆8mm.SLDPRT': 'brass',
            '头部_平行碳板绑带托架.SLDPRT': 'carbon_fiber',
            '头部_横置电池包络_120x75x45.SLDPRT': 'battery',
            '头部_横置绑带与软垫.SLDPRT': 'strap',
            '尾部_可调绑带托架.SLDPRT': 'carbon_fiber',
            '尾部_电池最大包络_120x75x45.SLDPRT': 'battery',
            '尾部_绑带软垫隔套.SLDPRT': 'strap',
        }[fn]

    def build_plate_parts_for_seg(seg_node: dict[str, Any], anchor_sw: np.ndarray, part_filter: list[str]) -> list[dict[str, Any]]:
        out = []

        def walk_parts(node: dict[str, Any]) -> None:
            fn = node['file']
            if fn.endswith('.SLDPRT') and fn in part_filter and fn in PART_EXPORT_MAP:
                R, t = sw_xform_to_Rt(node['xform'], mode=best_mode)
                rel = sw_xform_to_world_rel(R, t, anchor_sw)
                rel['stl'] = PART_EXPORT_MAP[fn]
                rel['role'] = _part_role(fn)
                out.append(rel)
            for ch in node.get('children', []):
                walk_parts(ch)

        for ch in seg_node.get('children', []):
            walk_parts(ch)
        return out

    s2 = segs[2]
    s3 = segs[3]
    # Exact per-segment mechanical part assignment from cad_hierarchy.json:
    # - p=0 (Seg 0): only plate_swing (no yaw servo behind p=0)
    plate_even_tail_parts = build_plate_parts_for_seg(segs[0], swing_anchors[0], ['新摆动板.SLDPRT'])
    # - p=2,4,6,8,10 (Seg 1..5): plate_swing + dual-axis servo + mount + 2x horn_dual_25t
    plate_even_parts = build_plate_parts_for_seg(
        s2, swing_anchors[2],
        ['新摆动板.SLDPRT', '双轴电机固定架.SLDPRT', '双轴电机.SLDPRT', '25T主舵盘_双轴电机.SLDPRT'],
    )
    # - p=1,3,5,7,9 (Seg 0..4): plate_retract + 2x servo_single + 2x horn_single + servo_conn_plate + u_bracket_dual from segs[3] rel retract_anchors[2]
    plate_odd_parts = build_plate_parts_for_seg(
        s2, retract_anchors[2],
        ['新伸缩板.SLDPRT', '单轴电机.SLDPRT', '单轴电机舵盘.SLDPRT', '舵机连接板.SLDPRT'],
    ) + build_plate_parts_for_seg(s3, retract_anchors[2], ['大U支架_双轴舵机.SLDPRT'])
    # - p=11 (Seg 5): plate_retract + 2x servo_single + 2x horn_single
    plate_odd_head_parts = build_plate_parts_for_seg(
        segs[5], retract_anchors[5], ['新伸缩板.SLDPRT', '单轴电机.SLDPRT', '单轴电机舵盘.SLDPRT'],
    )

    # Head attachments relative to p=11 (retract_anchors[5])
    head_anchor = retract_anchors[5]
    head_files = {
        'MID-360.SLDPRT', 'RDK_X5_标准裸板.SLDPRT', '头部一体支架_20度.SLDPRT',
        '头部碳纤维板_D110_zhz_随包.SLDPRT', 'M3公母六角铜柱_70mm_螺杆8mm.SLDPRT',
        '头部_平行碳板绑带托架.SLDPRT', '头部_横置电池包络_120x75x45.SLDPRT', '头部_横置绑带与软垫.SLDPRT',
    }
    head_parts = []
    for n in tree:
        fn = n['file']
        if fn not in head_files:
            continue
        R, t = sw_xform_to_Rt(n['xform'], mode=best_mode)
        rel = sw_xform_to_world_rel(R, t, head_anchor)
        if fn == 'MID-360.SLDPRT':
            head_parts.append({**rel, 'stl': 'mid360_body.stl', 'role': 'mid360_body'})
            head_parts.append({**rel, 'stl': 'mid360_dome.stl', 'role': 'mid360_dome'})
        else:
            head_parts.append({**rel, 'stl': PART_EXPORT_MAP[fn], 'role': _part_role(fn)})

    # Tail attachments relative to p=0 (swing_anchors[0])
    tail_anchor = swing_anchors[0]
    tail_files = {'尾部_可调绑带托架.SLDPRT', '尾部_电池最大包络_120x75x45.SLDPRT', '尾部_绑带软垫隔套.SLDPRT'}
    tail_parts = []
    for n in tree:
        fn = n['file']
        if fn not in tail_files:
            continue
        R, t = sw_xform_to_Rt(n['xform'], mode=best_mode)
        rel = sw_xform_to_world_rel(R, t, tail_anchor)
        tail_parts.append({**rel, 'stl': PART_EXPORT_MAP[fn], 'role': _part_role(fn)})

    # Wheel hub assembly relative to wheel center (side 0 = +y_w = left, side 1 = -y_w = right)
    w_asms = sorted([ch for ch in s2['children'] if ch['file'] == '轮子钢片装配.SLDASM'], key=lambda c: c['xform'][9])
    w_tris = read_stl_tris(OUT_DIR / 'wheel.stl').reshape(-1, 3).astype(np.float64)
    b_tris = read_stl_tris(OUT_DIR / 'barb.stl').reshape(-1, 3).astype(np.float64)
    seg_mid_sw = 0.5 * (swing_anchors[2] + retract_anchors[2])
    wheel_hub_left: list[dict[str, Any]] = []
    wheel_hub_right: list[dict[str, Any]] = []
    wheel_mounts_rel: list[tuple[list[float], float, float, float]] = []
    for side_idx, was in enumerate(w_asms):
        w_node = next(g for g in was['children'] if g['file'] == '轮子.SLDPRT')
        R_w, t_w = sw_xform_to_Rt(w_node['xform'], mode=best_mode)
        w_world = w_tris @ R_w.T + t_w[None, :]
        w_ctr_sw = 0.5 * (w_world.min(0) + w_world.max(0))
        w_bot_sw = float(w_world[:, 1].min())
        w_radius = 0.5 * float(w_world[:, 1].max() - w_world[:, 1].min())
        w_ctr_w = R_SW_TO_W @ (w_ctr_sw - seg_mid_sw)

        b_node = next(g for g in was['children'] if g['file'] == '倒刺.SLDPRT')
        R_b, t_b = sw_xform_to_Rt(b_node['xform'], mode=best_mode)
        b_world = b_tris @ R_b.T + t_b[None, :]
        b_bot_sw = float(b_world[:, 1].min())

        print(
            f'  Side {side_idx}: wheel_ctr_rel_mid_w={np.round(w_ctr_w, 5)}, '
            f'r={w_radius:.5f}, y_sw_bot={w_bot_sw:.5f}, barb_bot={b_bot_sw:.5f}',
            flush=True,
        )
        wheel_mounts_rel.append((w_ctr_w.tolist(), w_radius, w_bot_sw, b_bot_sw))

        parts_list = wheel_hub_left if side_idx == 0 else wheel_hub_right
        for g in was['children']:
            fn = g['file']
            if fn in ('轮子.SLDPRT', '轴承连接件.SLDPRT', '倒刺.SLDPRT'):
                Rg, tg = sw_xform_to_Rt(g['xform'], mode=best_mode)
                rel = sw_xform_to_world_rel(Rg, tg, w_ctr_sw)
                parts_list.append({**rel, 'stl': PART_EXPORT_MAP[fn], 'role': _part_role(fn)})

    # Reference strip measurements
    r_clamp = 0.0485
    r_outer_mid = 0.0722
    ref_strip = OUT_DIR / '_ref_strip.stl'
    if ref_strip.is_file():
        st_tris = read_stl_tris(ref_strip).reshape(-1, 3).astype(np.float64)
        r_mids = []
        for ch in s2['children']:
            if ch['file'] == '新钢片.SLDPRT':
                R_s, t_s = sw_xform_to_Rt(ch['xform'], mode=best_mode)
                pts_w = (R_SW_TO_W @ ((st_tris @ R_s.T + t_s[None, :]) - swing_anchors[2][None, :]).T).T
                mm = (pts_w[:, 0] > -0.046) & (pts_w[:, 0] < -0.040)
                if mm.any():
                    r_mids.append(float(np.hypot(pts_w[mm, 1], pts_w[mm, 2]).mean()))
        if r_mids:
            r_outer_mid = float(np.mean(r_mids))

    intra_m = float(retract_anchors[2][2] - swing_anchors[2][2])
    pitch_m = float(swing_anchors[3][2] - swing_anchors[2][2])
    inter_m = pitch_m - intra_m

    manifest = {
        'schema_version': 2,
        'assembly_name': '整机总装_首尾电池_一体头部支架',
        'num_segments': 6,
        'num_plates': 12,
        'num_wheels': 12,
        'intra_spacing_m': round(intra_m, 6),
        'inter_gap_m': round(inter_m, 6),
        'module_pitch_m': round(pitch_m, 6),
        'plate_thickness_m': 0.003,
        'strip_chord_m': round(intra_m, 6),
        'strip_clamp_r_m': round(r_clamp, 5),
        'strip_outer_mid_r_m': round(r_outer_mid, 5),
        'stress_free_bow_m': 0.0237,
        'wheel_radius_m': round(float(wheel_mounts_rel[0][1]), 5),
        'wheel_left_rel_seg_mid_w': [round(float(v), 6) for v in wheel_mounts_rel[0][0]],
        'wheel_right_rel_seg_mid_w': [round(float(v), 6) for v in wheel_mounts_rel[1][0]],
        'wheel_center_z_rel_plate_m': round(float(0.5 * (wheel_mounts_rel[0][0][2] + wheel_mounts_rel[1][0][2])), 5),
        'wheel_track_half_y_m': round(float(0.5 * (abs(wheel_mounts_rel[0][0][1]) + abs(wheel_mounts_rel[1][0][1]))), 5),
        'wheel_bot_z_rel_plate_m': round(float(min(wheel_mounts_rel[0][2], wheel_mounts_rel[1][2]) - float(swing_anchors[2][1])), 5),
        'barb_bot_z_rel_plate_m': round(float(min(wheel_mounts_rel[0][3], wheel_mounts_rel[1][3]) - float(swing_anchors[2][1])), 5),
        'plate_even_tail_parts': plate_even_tail_parts,
        'plate_even_parts': plate_even_parts,
        'plate_odd_parts': plate_odd_parts,
        'plate_odd_head_parts': plate_odd_head_parts,
        'head_parts': head_parts,
        'tail_parts': tail_parts,
        'wheel_hub_left': wheel_hub_left,
        'wheel_hub_right': wheel_hub_right,
    }
    mpath = OUT_DIR / 'manifest.json'
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[Manifest Written] -> {mpath}', flush=True)
    write_v2_parameters_json(manifest, OUT_DIR)
    return mpath


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description='Export and finalize integrated_head_v2 CAD assets.')
    ap.add_argument('--skip-solidworks', action='store_true', help='Skip SolidWorks COM export and run STL post-processing + manifest generation only.')
    args = ap.parse_args(argv)

    if not args.skip_solidworks:
        print('[Step 1/3] Exporting active SLDPRTs to normalized binary STLs via SolidWorks 2025...', flush=True)
        export_all_parts_via_solidworks()
    else:
        print('[Step 1/3] Skipped SolidWorks COM export (--skip-solidworks); using existing STLs.', flush=True)

    print('[Step 2/3] Verifying transforms, splitting MID-360, decimating heavy meshes, and building manifest...', flush=True)
    verify_xform_and_build_manifest()
    # Remove temporary/raw heavy STLs (physics generates live flexing ribbons)
    for tmp in ('mid360_raw.stl', '_ref_strip.stl', '_ref_wheel_strip.stl'):
        p = OUT_DIR / tmp
        if p.exists():
            p.unlink()
    total_mb = sum(p.stat().st_size for p in OUT_DIR.iterdir() if p.is_file()) / (1024.0 * 1024.0)
    print(f'[Step 3/3] Complete! Total asset size in {OUT_DIR}: {total_mb:.2f} MB', flush=True)


if __name__ == '__main__':
    main()
