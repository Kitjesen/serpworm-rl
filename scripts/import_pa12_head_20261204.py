#!/usr/bin/env python3
"""Import the 2026-12-04 PA12 integrated head STEP assembly into SerpWorm-RL meshes.

Uses the package's flush ``短档 + 1 mm 调高垫`` caster stack (omitting only the
removable 9.50 mm spacer ``RF6_可拆调高隔块_9.50mm_孔距6mm`` and shifting the
1 mm shim, CY-15A adapter, CY-15A omni ball casters, and their mounting screws
upward by +9.50 mm in ``z_w``) so the CY-15A ball bottoms sit at ``-78.545 mm``,
coplanar within 0.315 mm of the body support wheels (``-78.23 mm``).
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import pymeshlab
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GeomAbs import GeomAbs_Sphere
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool

ROOT = Path(__file__).resolve().parents[1]
MESH_DIR = ROOT / "assets" / "cad" / "meshes" / "integrated_head_v2"
MANIFEST_PATH = MESH_DIR / "manifest.json"
DEFAULT_STEP = Path(
    r"C:\Users\99563\.gemini\antigravity\brain\3a346e3c-5493-4b39-9b37-61c8a3028201"
    r"\scratch\pa12_20261204\六节机器人_PA12一体打印头架\STEP"
    r"\头部总成_一体打印头架_含地瓜派X5与MID360.STEP"
)

SPACER_SHIFT_Z_M = 0.0095  # Remove 9.50 mm spacer -> shift lower stack +9.50 mm up

# Verified STEP instance names inside NAUO15 (一体打印头架_长档)
PA12_BRACKET_INSTS = {"NAUO16"}
BRASS_STANDOFF_INSTS = {"NAUO17", "NAUO18", "NAUO19", "NAUO20"}
OMIT_SPACER_INSTS = {"NAUO21", "NAUO22"}
SHIM_ADAPTER_INSTS = {"NAUO23", "NAUO24", "NAUO25", "NAUO26"}
CASTER_INSTS = {"NAUO27", "NAUO28"}
CASTER_SCREW_INSTS = {f"NAUO{i}" for i in range(29, 37)}
UPPER_SCREW_INSTS = {f"NAUO{i}" for i in range(37, 49)}


def get_label_name(lbl: TDF_Label) -> str:
    attr = TDataStd_Name()
    if lbl.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return ""


def sw_mm_to_serpworm_m(pts_mm: np.ndarray) -> np.ndarray:
    """Convert SolidWorks STEP mm coordinates to SerpWorm p=11 local meters."""
    out = np.empty_like(pts_mm, dtype=np.float64)
    out[:, 0] = (-(pts_mm[:, 2] - 607.15) - 79.2) * 1e-3
    out[:, 1] = -(pts_mm[:, 0] + 36.72) * 1e-3
    out[:, 2] = (pts_mm[:, 1] + 5.77) * 1e-3
    return out


def tessellate_shape(
    shape,
    linear_deflection_mm: float = 0.08,
    angular_deflection_rad: float = 0.35,
    split_spheres: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Tessellate an OCP TopoDS_Shape into (N, 3, 3) triangle arrays in SerpWorm meters."""
    BRepMesh_IncrementalMesh(shape, linear_deflection_mm, False, angular_deflection_rad, True)
    main_tris: list[np.ndarray] = []
    sphere_tris: list[np.ndarray] = []

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        exp.Next()
        loc = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(face, loc)
        if poly is None or poly.NbTriangles() == 0:
            continue

        is_sphere_ball = False
        if split_spheres:
            surf = BRepAdaptor_Surface(face)
            if surf.GetType() == GeomAbs_Sphere:
                r_mm = float(surf.Sphere().Radius())
                if 6.5 <= r_mm <= 9.0:
                    is_sphere_ball = True

        trsf = loc.Transformation()
        n_nodes = poly.NbNodes()
        pts_mm = np.empty((n_nodes, 3), dtype=np.float64)
        for i in range(1, n_nodes + 1):
            p = poly.Node(i).Transformed(trsf)
            pts_mm[i - 1, 0] = p.X()
            pts_mm[i - 1, 1] = p.Y()
            pts_mm[i - 1, 2] = p.Z()
        pts_m = sw_mm_to_serpworm_m(pts_mm)

        n_tris = poly.NbTriangles()
        tris = np.empty((n_tris, 3), dtype=np.int32)
        rev = face.Orientation() == TopAbs_REVERSED
        for i in range(1, n_tris + 1):
            n1, n2, n3 = poly.Triangle(i).Get()
            if rev:
                tris[i - 1] = (n1 - 1, n3 - 1, n2 - 1)
            else:
                tris[i - 1] = (n1 - 1, n2 - 1, n3 - 1)

        tri_coords = pts_m[tris]
        if is_sphere_ball:
            sphere_tris.append(tri_coords)
        else:
            main_tris.append(tri_coords)

    return main_tris, sphere_tris


def decimate_if_needed(tri_coords: np.ndarray, max_tris: int) -> np.ndarray:
    """Reduce triangle count via pymeshlab quadric edge collapse if above ``max_tris``."""
    if len(tri_coords) <= max_tris:
        return tri_coords.astype(np.float32)

    pts = tri_coords.reshape(-1, 3)
    # Deduplicate vertices up to 1e-6 m before quadric edge collapse for clean manifold decimation
    qpts = np.round(pts * 1e6).astype(np.int64)
    _, uniq_idx, inv = np.unique(qpts, axis=0, return_index=True, return_inverse=True)
    verts = pts[uniq_idx].astype(np.float64)
    faces = inv.reshape(-1, 3).astype(np.int32)

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=verts, face_matrix=faces), "part")
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=int(max_tris),
        preservenormal=True,
        preservetopology=True,
        planarquadric=True,
    )
    m = ms.current_mesh()
    out_verts = np.asarray(m.vertex_matrix(), dtype=np.float32)
    out_faces = np.asarray(m.face_matrix(), dtype=np.int32)
    return out_verts[out_faces]


def write_binary_stl(path: Path, tri_coords: np.ndarray, header_text: str) -> dict:
    """Write ``(N, 3, 3)`` float32 triangles to binary STL and return summary stats."""
    tris = np.asarray(tri_coords, dtype=np.float32)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or len(tris) == 0:
        raise ValueError(f"Empty or invalid triangles for {path}: shape={tris.shape}")
    if not np.all(np.isfinite(tris)):
        raise ValueError(f"Non-finite coordinates in {path}")

    v0 = tris[:, 0]
    v1 = tris[:, 1]
    v2 = tris[:, 2]
    norms = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(norms, axis=1, keepdims=True)
    norms = np.where(lens > 1e-12, norms / np.maximum(lens, 1e-12), 0.0).astype(np.float32)

    rec = np.empty(
        len(tris),
        dtype=[
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ],
    )
    rec["normal"] = norms
    rec["v0"] = v0
    rec["v1"] = v1
    rec["v2"] = v2
    rec["attr"] = 0

    hdr = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b" ")
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", len(tris)))
        f.write(rec.tobytes())

    flat = tris.reshape(-1, 3)
    return {
        "tri_count": int(len(tris)),
        "bbox_min": [round(float(x), 6) for x in flat.min(axis=0)],
        "bbox_max": [round(float(x), 6) for x in flat.max(axis=0)],
    }


def read_binary_stl_info(path: Path) -> dict:
    """Read triangle count and bounding box from an existing binary STL."""
    data = path.read_bytes()
    n_tris = struct.unpack_from("<I", data, 80)[0]
    rec = np.frombuffer(
        data,
        offset=84,
        count=n_tris,
        dtype=[
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ],
    )
    pts = np.concatenate([rec["v0"], rec["v1"], rec["v2"]], axis=0)
    return {
        "tri_count": int(n_tris),
        "bbox_min": [round(float(x), 6) for x in pts.min(axis=0)],
        "bbox_max": [round(float(x), 6) for x in pts.max(axis=0)],
    }


def main(step_path: Path = DEFAULT_STEP, manifest_only: bool = False) -> None:
    specs = [
        ("pa12_head_bracket.stl", "pa12_head_bracket", "pa12_nylon", 45000),
        ("head_m2_standoffs.stl", "head_m2_standoffs", "brass", 12000),
        ("cy15a_shims_adapters.stl", "cy15a_shims_adapters", "spacer_blk", 16000),
        ("cy15a_roller_housing.stl", "cy15a_roller_housing", "cy15a_housing", 20000),
        ("cy15a_roller_ball.stl", "cy15a_roller_ball", "cy15a_ball", 10000),
        ("head_fasteners_pa12.stl", "head_fasteners_pa12", "stainless", 25000),
    ]

    if manifest_only:
        infos = {}
        for fname, bkey, role, _ in specs:
            stl_path = MESH_DIR / fname
            if not stl_path.exists():
                raise FileNotFoundError(f"Missing STL for --manifest-only: {stl_path}")
            infos[bkey] = read_binary_stl_info(stl_path)
    else:
        if not step_path.exists():
            raise FileNotFoundError(f"STEP file not found: {step_path}")
        print(f"Reading STEP assembly: {step_path}")

        doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
        reader = STEPCAFControl_Reader()
        reader.SetNameMode(True)
        status = reader.ReadFile(str(step_path))
        if status != 1:
            raise RuntimeError(f"STEPCAFControl_Reader.ReadFile failed with status={status}")
        reader.Transfer(doc)
        st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

        buckets: dict[str, list[np.ndarray]] = {
            "pa12_head_bracket": [],
            "head_m2_standoffs": [],
            "cy15a_shims_adapters": [],
            "cy15a_roller_housing": [],
            "cy15a_roller_ball": [],
            "head_fasteners_pa12": [],
        }

        roots = TDF_LabelSequence()
        st.GetFreeShapes(roots)
        found_asm = False
        for i in range(1, roots.Length() + 1):
            rl = roots.Value(i)
            comps = TDF_LabelSequence()
            st.GetComponents_s(rl, comps, False)
            for j in range(1, comps.Length() + 1):
                cl = comps.Value(j)
                cname = get_label_name(cl)
                ref = TDF_Label()
                st.GetReferredShape_s(cl, ref)
                if cname != "NAUO15" and "一体打印头架" not in get_label_name(ref):
                    continue
                found_asm = True
                parent_loc = st.GetLocation_s(cl)
                sub = TDF_LabelSequence()
                st.GetComponents_s(ref, sub, False)
                for k in range(1, sub.Length() + 1):
                    scl = sub.Value(k)
                    sname = get_label_name(scl)
                    if sname in OMIT_SPACER_INSTS:
                        print(f"  [OMIT] {sname}")
                        continue
                    sref = TDF_Label()
                    st.GetReferredShape_s(scl, sref)
                    comb_loc = parent_loc.Multiplied(st.GetLocation_s(scl))
                    sshp = st.GetShape_s(sref).Located(comb_loc)

                    is_caster = sname in CASTER_INSTS
                    fine = 0.05 if is_caster else 0.08
                    main_t, sph_t = tessellate_shape(
                        sshp,
                        linear_deflection_mm=fine,
                        angular_deflection_rad=0.25 if is_caster else 0.35,
                        split_spheres=is_caster,
                    )

                    dz = 0.0
                    if sname in (SHIM_ADAPTER_INSTS | CASTER_INSTS | CASTER_SCREW_INSTS):
                        dz = SPACER_SHIFT_Z_M

                    def _shift(lst: list[np.ndarray]) -> list[np.ndarray]:
                        if dz == 0.0:
                            return lst
                        out_lst = []
                        for arr in lst:
                            a = arr.copy()
                            a[:, :, 2] += dz
                            out_lst.append(a)
                        return out_lst

                    main_t = _shift(main_t)
                    sph_t = _shift(sph_t)

                    if sname in PA12_BRACKET_INSTS:
                        buckets["pa12_head_bracket"].extend(main_t)
                    elif sname in BRASS_STANDOFF_INSTS:
                        buckets["head_m2_standoffs"].extend(main_t)
                    elif sname in SHIM_ADAPTER_INSTS:
                        buckets["cy15a_shims_adapters"].extend(main_t)
                    elif is_caster:
                        buckets["cy15a_roller_housing"].extend(main_t)
                        buckets["cy15a_roller_ball"].extend(sph_t)
                    elif sname in (CASTER_SCREW_INSTS | UPPER_SCREW_INSTS):
                        buckets["head_fasteners_pa12"].extend(main_t)
                    else:
                        raise RuntimeError(
                            f"Unclassified PA12 sub-instance: {sname} -> {get_label_name(sref)}"
                        )

        if not found_asm:
            raise RuntimeError("Could not find PA12 head sub-assembly NAUO15 in STEP file.")

        infos = {}
        for fname, bkey, role, max_tris in specs:
            raw = np.concatenate(buckets[bkey], axis=0)
            dec = decimate_if_needed(raw, max_tris=max_tris)
            info = write_binary_stl(MESH_DIR / fname, dec, f"PA12_20261204:{fname}")
            infos[bkey] = info
            print(
                f"  [WRITE] {fname:26s} role={role:14s} tris={len(raw):6d} -> {info['tri_count']:6d} "
                f"z=[{info['bbox_min'][2]*1e3:+.3f}, {info['bbox_max'][2]*1e3:+.3f}] mm"
            )

    new_entries: list[dict] = []
    for fname, bkey, role, _ in specs:
        info = infos[bkey]
        new_entries.append(
            {
                "pos": [0.0, 0.0, 0.0],
                "quat": [0.0, 0.0, 0.0, 1.0],
                "stl": fname,
                "role": role,
                "tri_count": info["tri_count"],
                "bbox_min": info["bbox_min"],
                "bbox_max": info["bbox_max"],
            }
        )

    # Validate key clearances
    ball_entry = next(e for e in new_entries if e["stl"] == "cy15a_roller_ball.stl")
    bracket_entry = next(e for e in new_entries if e["stl"] == "pa12_head_bracket.stl")
    ball_min_z_mm = ball_entry["bbox_min"][2] * 1e3
    bracket_min_z_mm = bracket_entry["bbox_min"][2] * 1e3
    assert abs(ball_min_z_mm - (-78.545)) < 0.4, f"Unexpected ball min Z: {ball_min_z_mm:.3f} mm"
    assert bracket_min_z_mm > -46.0, f"Unexpected bracket min Z: {bracket_min_z_mm:.3f} mm"

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["assembly_name"] = "六节机器人总装_PA12一体打印头架_20261204"
    manifest["head_spacer_mode"] = "short_plus_1mm_shim"
    manifest["front_casters_rel_p11_m"] = [
        [-0.11120, 0.03000, -0.070607],
        [-0.11120, -0.03000, -0.070607],
    ]
    manifest["front_caster_radius_m"] = 0.0079375
    manifest["front_caster_bot_z_rel_plate_m"] = -0.078545

    old_head_parts = manifest["head_parts"]
    new_stl_names = {e["stl"] for e in new_entries}
    updated_head_parts = []
    inserted_pa12 = False
    for part in old_head_parts:
        stl_name = part["stl"]
        if stl_name == "head_bracket_20deg.stl":
            if not inserted_pa12:
                updated_head_parts.extend(new_entries)
                inserted_pa12 = True
            continue
        if stl_name == "rdk_x5.stl":
            part = dict(part)
            part["pos"] = [-0.09711, -0.0055, -0.00804]
        if stl_name in new_stl_names:
            continue
        updated_head_parts.append(part)
    if not inserted_pa12:
        updated_head_parts.extend(new_entries)
    manifest["head_parts"] = updated_head_parts

    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Updated manifest: {MANIFEST_PATH}")
    print(f"Verified CY-15A ball min Z = {ball_min_z_mm:.3f} mm (target -78.545 mm, body wheels -78.230 mm)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=Path, default=DEFAULT_STEP)
    ap.add_argument("--manifest-only", action="store_true")
    args = ap.parse_args()
    main(step_path=args.step, manifest_only=args.manifest_only)
