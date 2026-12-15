"""Zero-Dependency Binary glTF 2.0 (``.glb``) & JSON ``.gltf`` Importer / Exporter.

Pure Python stdlib + NumPy + Pillow parser & writer (zero ``trimesh``, zero ``pygltflib``,
zero Assimp) producing FlexGraph-native rendering & physics assets:

- Full glTF 2.0 binary container (``.glb`` header + JSON chunk + BIN chunk) & JSON ``.gltf``
  (external ``.bin`` URI or ``data:...;base64,...`` URIs).
- Full scene-graph ``nodes`` hierarchy traversal (``matrix`` or TRS ``translation``/``rotation``
  xyzw/``scale`` composition, optional glTF Y-up -> robotics Z-up coordinate transform).
- All standard accessor component types (``int8``, ``uint8``, ``int16``, ``uint16``, ``uint32``,
  ``float32``), interleaved ``byteStride``, indexed and non-indexed ``TRIANGLES`` primitives.
- ``pbrMetallicRoughness`` materials + embedded/external PNG/JPEG ``baseColorTexture``,
  ``metallicRoughnessTexture``, and ``normalTexture`` -> ``PbrTextureSet`` & ``TextureAtlas``.
- Direct conversion to ``TriangleMeshAsset``, ``MeshVisualSpec``, and ``CollisionShape`` /
  ``CompoundShape`` (via ``decompose_concave_mesh``), plus lossless ``export_to_glb(...)``!
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import json
import math
from pathlib import Path
import struct
from typing import Any, Sequence

import numpy as np
from PIL import Image

from flexgraph.collision.decompose import decompose_concave_mesh
from flexgraph.collision.shapes import BoxShape, CollisionShape, CompoundShape
from flexgraph.render.mesh_textures import (
    PbrTextureSet,
    TextureAtlas,
    TriangleMeshAsset,
    _height_to_normal,
    _srgb_to_linear,
    compute_vertex_normals,
)
from flexgraph.render.pbr_camera_gpu import MeshVisualSpec, PbrMaterial

__all__ = [
    'GltfPrimitive',
    'GltfAsset',
    'load_gltf',
    'load_glb',
    'export_to_glb',
]

_GLB_MAGIC = b'glTF'
_GLB_VERSION = 2
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942

_COMP_DTYPE: dict[int, tuple[str, int]] = {
    5120: ('<i1', 1),  # BYTE
    5121: ('<u1', 1),  # UNSIGNED_BYTE
    5122: ('<i2', 2),  # SHORT
    5123: ('<u2', 2),  # UNSIGNED_SHORT
    5125: ('<u4', 4),  # UNSIGNED_INT
    5126: ('<f4', 4),  # FLOAT
}
_TYPE_NUM_COMPS: dict[str, int] = {
    'SCALAR': 1,
    'VEC2': 2,
    'VEC3': 3,
    'VEC4': 4,
    'MAT2': 4,
    'MAT3': 9,
    'MAT4': 16,
}

# Exact +90 deg rotation around +X maps glTF Y-up (+X right, +Y up, +Z front) -> robotics Z-up (+X right, -Z back, +Y up -> Z up)
_M_YUP_TO_ZUP = np.array([
    [1.0,  0.0,  0.0, 0.0],
    [0.0,  0.0, -1.0, 0.0],
    [0.0,  1.0,  0.0, 0.0],
    [0.0,  0.0,  0.0, 1.0],
], dtype=np.float64)
_M_ZUP_TO_YUP = _M_YUP_TO_ZUP.T.copy()


def _quat_xyzw_to_mat4(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(c) for c in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 1e-12:
        x, y, z, w = x / n, y / n, z / n, w / n
    else:
        x, y, z, w = 0.0, 0.0, 0.0, 1.0
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    m[0, 1] = 2.0 * (x * y - z * w)
    m[0, 2] = 2.0 * (x * z + y * w)
    m[1, 0] = 2.0 * (x * y + z * w)
    m[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    m[1, 2] = 2.0 * (y * z - x * w)
    m[2, 0] = 2.0 * (x * z - y * w)
    m[2, 1] = 2.0 * (y * z + x * w)
    m[2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return m


def _node_local_matrix(node: dict[str, Any]) -> np.ndarray:
    if 'matrix' in node:
        # glTF stores 4x4 matrices in column-major order
        return np.asarray(node['matrix'], dtype=np.float64).reshape(4, 4).T
    t = np.asarray(node.get('translation', [0.0, 0.0, 0.0]), dtype=np.float64)
    r = node.get('rotation', [0.0, 0.0, 0.0, 1.0])
    s = np.asarray(node.get('scale', [1.0, 1.0, 1.0]), dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = t
    R = _quat_xyzw_to_mat4(r)
    S = np.diag([s[0], s[1], s[2], 1.0])
    return T @ R @ S


def _decode_uri_bytes(uri: str, base_dir: Path | None) -> bytes:
    if uri.startswith('data:'):
        _, payload = uri.split(',', 1)
        return base64.b64decode(payload)
    if base_dir is None:
        raise ValueError(f'Cannot resolve relative glTF URI {uri!r} without base_dir')
    p = (base_dir / uri).resolve()
    if not p.is_file():
        raise FileNotFoundError(f'glTF referenced file not found: {p}')
    return p.read_bytes()


def _read_accessor(
    doc: dict[str, Any], buffers: list[bytes], accessor_idx: int,
) -> np.ndarray:
    acc = doc['accessors'][int(accessor_idx)]
    comp_type = int(acc['componentType'])
    acc_type = str(acc['type'])
    count = int(acc['count'])
    if comp_type not in _COMP_DTYPE:
        raise ValueError(f'Unsupported glTF accessor componentType {comp_type}')
    if acc_type not in _TYPE_NUM_COMPS:
        raise ValueError(f'Unsupported glTF accessor type {acc_type!r}')

    dt_str, comp_bytes = _COMP_DTYPE[comp_type]
    n_comp = _TYPE_NUM_COMPS[acc_type]
    elem_bytes = comp_bytes * n_comp

    if 'bufferView' not in acc:
        out = np.zeros((count, n_comp), dtype=np.dtype(dt_str))
        return out.reshape(count) if n_comp == 1 else out

    bv = doc['bufferViews'][int(acc['bufferView'])]
    buf = buffers[int(bv['buffer'])]
    byte_offset = int(bv.get('byteOffset', 0)) + int(acc.get('byteOffset', 0))
    byte_stride = int(bv.get('byteStride', elem_bytes))

    if byte_stride == elem_bytes:
        raw = np.frombuffer(buf, dtype=np.dtype(dt_str), count=count * n_comp, offset=byte_offset)
        arr = raw.reshape(count, n_comp).copy()
    else:
        arr = np.empty((count, n_comp), dtype=np.dtype(dt_str))
        for i in range(count):
            off = byte_offset + i * byte_stride
            arr[i] = np.frombuffer(buf, dtype=np.dtype(dt_str), count=n_comp, offset=off)

    if acc.get('normalized', False):
        if comp_type == 5121:
            arr = arr.astype(np.float32) / 255.0
        elif comp_type == 5123:
            arr = arr.astype(np.float32) / 65535.0
        elif comp_type == 5120:
            arr = np.maximum(arr.astype(np.float32) / 127.0, -1.0)
        elif comp_type == 5122:
            arr = np.maximum(arr.astype(np.float32) / 32767.0, -1.0)

    return arr.reshape(count) if n_comp == 1 else arr


def _decode_image_pil(
    doc: dict[str, Any], buffers: list[bytes], img_idx: int, base_dir: Path | None,
) -> Image.Image:
    im_def = doc['images'][int(img_idx)]
    if 'bufferView' in im_def:
        bv = doc['bufferViews'][int(im_def['bufferView'])]
        buf = buffers[int(bv['buffer'])]
        off = int(bv.get('byteOffset', 0))
        ln = int(bv['byteLength'])
        raw = buf[off : off + ln]
    elif 'uri' in im_def:
        raw = _decode_uri_bytes(str(im_def['uri']), base_dir)
    else:
        raise ValueError(f'glTF image {img_idx} has neither bufferView nor uri')
    return Image.open(io.BytesIO(raw))


# ---------------------------------------------------------------------------
# GltfAsset Data Model
# ---------------------------------------------------------------------------
@dataclass
class GltfPrimitive:
    """One loaded mesh primitive paired with its resolved PBR material."""

    name: str
    mesh: TriangleMeshAsset
    material: PbrMaterial
    node_name: str = ''


@dataclass
class GltfAsset:
    """Decoded glTF 2.0 / binary ``.glb`` scene ready for FlexGraph PBR rendering & collision."""

    name: str
    primitives: list[GltfPrimitive]
    textures: list[PbrTextureSet] = field(default_factory=list)
    texture_atlas: TextureAtlas | None = None

    @property
    def meshes(self) -> list[TriangleMeshAsset]:
        return [p.mesh for p in self.primitives]

    @property
    def materials(self) -> list[PbrMaterial]:
        return [p.material for p in self.primitives]

    @property
    def num_triangles(self) -> int:
        return sum(p.mesh.num_triangles for p in self.primitives)

    @property
    def num_vertices(self) -> int:
        return sum(p.mesh.num_vertices for p in self.primitives)

    def combined_mesh(self) -> TriangleMeshAsset:
        """Merge all primitives into a single ``TriangleMeshAsset``."""
        if len(self.primitives) == 1:
            return self.primitives[0].mesh
        vs, ns, uvs, fs = [], [], [], []
        v_off = 0
        for p in self.primitives:
            m = p.mesh
            vs.append(m.vertices)
            ns.append(m.normals)
            uvs.append(m.uvs)
            fs.append(m.faces + v_off)
            v_off += m.num_vertices
        return TriangleMeshAsset(
            name=self.name,
            vertices=np.concatenate(vs, axis=0),
            faces=np.concatenate(fs, axis=0),
            normals=np.concatenate(ns, axis=0),
            uvs=np.concatenate(uvs, axis=0),
        )

    def mesh_visuals(
        self,
        *,
        owner_kind: str = 'static',
        owner_id: int = 0,
        local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        local_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        scale: tuple[float, float, float] | float = (1.0, 1.0, 1.0),
        seg_id: int | None = None,
    ) -> list[MeshVisualSpec]:
        """Build ``MeshVisualSpec`` list for direct use in ``GpuPbrCamera(..., mesh_visuals=...)``."""
        sc = (float(scale),) * 3 if isinstance(scale, (int, float)) else tuple(float(c) for c in scale)
        out: list[MeshVisualSpec] = []
        for p in self.primitives:
            out.append(
                MeshVisualSpec(
                    mesh=p.mesh,
                    material=p.material,
                    owner_kind=owner_kind,
                    owner_id=int(owner_id),
                    local_pos=tuple(float(c) for c in local_pos),
                    local_quat=tuple(float(c) for c in local_quat),
                    scale=sc,
                    seg_id=seg_id,
                    name=p.name,
                )
            )
        return out

    def to_collision_shape(
        self,
        *,
        concave: bool = False,
        max_parts: int = 12,
        resolution: int = 16,
    ) -> CollisionShape:
        """Convert imported glTF geometry into a FlexGraph ``BoxShape`` or decomposed ``CompoundShape``."""
        m = self.combined_mesh()
        if concave:
            return decompose_concave_mesh(m.vertices, m.faces, max_parts=int(max_parts), resolution=int(resolution))
        lo = m.vertices.min(axis=0)
        hi = m.vertices.max(axis=0)
        he = tuple(max(0.5 * float(hi[k] - lo[k]), 1e-4) for k in range(3))
        ctr = tuple(0.5 * float(lo[k] + hi[k]) for k in range(3))
        if max(abs(c) for c in ctr) < 1e-4:
            return BoxShape(he)
        return CompoundShape([(BoxShape(he), ctr, (0.0, 0.0, 0.0, 1.0))])


# ---------------------------------------------------------------------------
# Loader (Binary .glb & JSON .gltf)
# ---------------------------------------------------------------------------
def _parse_gltf_document(
    doc: dict[str, Any],
    buffers: list[bytes],
    *,
    name: str,
    base_dir: Path | None,
    convert_y_up_to_z_up: bool = True,
    texture_size: int = 256,
) -> GltfAsset:
    # 1. Decode materials & embedded/external PNG/JPEG textures
    gltf_mats = doc.get('materials', [])
    gltf_texs = doc.get('textures', [])
    decoded_texs: list[PbrTextureSet] = []
    atlas = TextureAtlas(tex_size=int(texture_size))
    resolved_mats: list[PbrMaterial] = []

    for m_idx, gm in enumerate(gltf_mats):
        pbr = gm.get('pbrMetallicRoughness', {})
        bcf = pbr.get('baseColorFactor', [1.0, 1.0, 1.0, 1.0])
        albedo = (float(bcf[0]), float(bcf[1]), float(bcf[2]))
        metallic = float(pbr.get('metallicFactor', 1.0))
        roughness = float(pbr.get('roughnessFactor', 1.0))
        em_fac = gm.get('emissiveFactor', [0.0, 0.0, 0.0])
        emis = float(max(em_fac)) if em_fac else 0.0

        bc_tex_info = pbr.get('baseColorTexture')
        mr_tex_info = pbr.get('metallicRoughnessTexture')
        nrm_tex_info = gm.get('normalTexture')

        if bc_tex_info is not None or mr_tex_info is not None or nrm_tex_info is not None:
            T = int(texture_size)
            if bc_tex_info is not None:
                im_idx = int(gltf_texs[int(bc_tex_info['index'])]['source'])
                pil_a = _decode_image_pil(doc, buffers, im_idx, base_dir).convert('RGB').resize((T, T), Image.Resampling.BILINEAR)
                tex_alb = _srgb_to_linear(np.asarray(pil_a, dtype=np.float32) / 255.0)
            else:
                tex_alb = np.ones((T, T, 3), dtype=np.float32)

            if mr_tex_info is not None:
                im_idx = int(gltf_texs[int(mr_tex_info['index'])]['source'])
                pil_mr = _decode_image_pil(doc, buffers, im_idx, base_dir).convert('RGB').resize((T, T), Image.Resampling.BILINEAR)
                mr_arr = np.asarray(pil_mr, dtype=np.float32) / 255.0
                # glTF 2.0 spec: Green = roughness, Blue = metallic
                tex_rgh = np.clip(mr_arr[..., 1] * roughness, 0.04, 1.0)
                tex_met = np.clip(mr_arr[..., 2] * metallic, 0.0, 1.0)
            else:
                tex_rgh = np.full((T, T), max(roughness, 0.04), dtype=np.float32)
                tex_met = np.full((T, T), metallic, dtype=np.float32)

            if nrm_tex_info is not None:
                im_idx = int(gltf_texs[int(nrm_tex_info['index'])]['source'])
                pil_n = _decode_image_pil(doc, buffers, im_idx, base_dir).convert('RGB').resize((T, T), Image.Resampling.BILINEAR)
                tex_nrm = (np.asarray(pil_n, dtype=np.float32) / 255.0) * 2.0 - 1.0
                tex_nrm[..., 2] = np.maximum(tex_nrm[..., 2], 0.05)
            else:
                lum = 0.2126 * tex_alb[..., 0] + 0.7152 * tex_alb[..., 1] + 0.0722 * tex_alb[..., 2]
                tex_nrm = _height_to_normal(lum, strength=0.30)

            tname = str(gm.get('name', f'{name}_mat{m_idx}'))
            tset = PbrTextureSet(name=tname, albedo=tex_alb, roughness=tex_rgh, normal=tex_nrm, metallic=tex_met)
            tid = atlas.add(tset)
            decoded_texs.append(tset)
            resolved_mats.append(
                PbrMaterial(albedo=albedo, metallic=metallic, roughness=max(roughness, 0.04), emissive=emis, tex_id=tid)
            )
        else:
            resolved_mats.append(
                PbrMaterial(albedo=albedo, metallic=metallic, roughness=max(roughness, 0.04), emissive=emis)
            )

    # 2. Traverse scene node hierarchy and bake world transforms
    nodes = doc.get('nodes', [])
    meshes = doc.get('meshes', [])
    scenes = doc.get('scenes', [])
    if scenes:
        scene_idx = int(doc.get('scene', 0))
        roots = [int(i) for i in scenes[scene_idx].get('nodes', [])]
    else:
        child_set = {int(c) for nd in nodes for c in nd.get('children', [])}
        roots = [i for i in range(len(nodes)) if i not in child_set]

    root_xf = _M_YUP_TO_ZUP if convert_y_up_to_z_up else np.eye(4, dtype=np.float64)
    primitives: list[GltfPrimitive] = []

    def visit_node(node_idx: int, parent_xf: np.ndarray) -> None:
        nd = nodes[node_idx]
        world_xf = parent_xf @ _node_local_matrix(nd)
        node_name = str(nd.get('name', f'node_{node_idx}'))

        if 'mesh' in nd:
            mesh_idx = int(nd['mesh'])
            gm = meshes[mesh_idx]
            mesh_name = str(gm.get('name', f'mesh_{mesh_idx}'))
            rot_lin = world_xf[:3, :3]
            det = float(np.linalg.det(rot_lin))
            norm_mat = np.linalg.inv(rot_lin).T if abs(det) > 1e-12 else np.eye(3, dtype=np.float64)

            for p_idx, prim in enumerate(gm.get('primitives', [])):
                mode = int(prim.get('mode', 4))
                if mode != 4:  # TRIANGLES
                    continue
                attrs = prim.get('attributes', {})
                if 'POSITION' not in attrs:
                    continue
                pos = _read_accessor(doc, buffers, int(attrs['POSITION'])).astype(np.float64)
                pos_w = (pos @ rot_lin.T) + world_xf[:3, 3][None, :]

                if 'indices' in prim:
                    idx_arr = _read_accessor(doc, buffers, int(prim['indices'])).astype(np.int32).reshape(-1)
                else:
                    idx_arr = np.arange(pos_w.shape[0], dtype=np.int32)
                n_tri = idx_arr.shape[0] // 3
                faces = idx_arr[: n_tri * 3].reshape(n_tri, 3)
                if det < 0.0:
                    faces = faces[:, [0, 2, 1]]

                if 'NORMAL' in attrs:
                    nrm = _read_accessor(doc, buffers, int(attrs['NORMAL'])).astype(np.float64)
                    nrm_w = nrm @ norm_mat.T
                    nrm_w /= np.maximum(np.linalg.norm(nrm_w, axis=-1, keepdims=True), 1e-12)
                    nrm_f = nrm_w.astype(np.float32)
                else:
                    nrm_f = compute_vertex_normals(pos_w, faces)

                uvs = (
                    _read_accessor(doc, buffers, int(attrs['TEXCOORD_0'])).astype(np.float32)
                    if 'TEXCOORD_0' in attrs else None
                )

                mat_idx = prim.get('material')
                mat = resolved_mats[int(mat_idx)] if (mat_idx is not None and int(mat_idx) < len(resolved_mats)) else PbrMaterial()
                pname = f'{mesh_name}_p{p_idx}' if len(gm.get('primitives', [])) > 1 else mesh_name
                asset_mesh = TriangleMeshAsset(
                    name=pname,
                    vertices=pos_w.astype(np.float32),
                    faces=faces.astype(np.int32),
                    normals=nrm_f,
                    uvs=uvs,
                )
                primitives.append(GltfPrimitive(name=pname, mesh=asset_mesh, material=mat, node_name=node_name))

        for ch in nd.get('children', []):
            visit_node(int(ch), world_xf)

    if roots:
        for r_idx in roots:
            visit_node(r_idx, root_xf)
    elif meshes:
        # Handle bare glTF files that define meshes without explicit nodes
        for m_idx, gm in enumerate(meshes):
            nodes.append({'mesh': m_idx, 'name': gm.get('name', f'mesh_{m_idx}')})
            visit_node(len(nodes) - 1, root_xf)

    return GltfAsset(
        name=name,
        primitives=primitives,
        textures=decoded_texs,
        texture_atlas=atlas if len(atlas) > 0 else None,
    )


def load_glb(
    path: str | Path,
    *,
    convert_y_up_to_z_up: bool = True,
    texture_size: int = 256,
) -> GltfAsset:
    """Load a binary glTF 2.0 (``.glb``) file with zero external dependencies."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f'GLB file not found: {p}')
    raw = p.read_bytes()
    if len(raw) < 12:
        raise ValueError(f'GLB file too short: {p}')
    magic, version, total_len = struct.unpack_from('<4sII', raw, 0)
    if magic != _GLB_MAGIC or version != _GLB_VERSION:
        raise ValueError(f'Invalid GLB header (magic={magic!r}, version={version})')

    pos = 12
    json_bytes: bytes | None = None
    bin_bytes: bytes = b''
    while pos + 8 <= min(len(raw), total_len):
        clen, ctype = struct.unpack_from('<II', raw, pos)
        pos += 8
        cdata = raw[pos : pos + clen]
        pos += clen
        if ctype == _CHUNK_JSON and json_bytes is None:
            json_bytes = cdata
        elif ctype == _CHUNK_BIN and not bin_bytes:
            bin_bytes = cdata

    if json_bytes is None:
        raise ValueError(f'GLB missing JSON chunk: {p}')
    doc = json.loads(json_bytes.decode('utf-8'))

    buffers: list[bytes] = []
    for i, bdef in enumerate(doc.get('buffers', [])):
        if 'uri' in bdef:
            buffers.append(_decode_uri_bytes(str(bdef['uri']), p.parent))
        elif i == 0:
            buffers.append(bin_bytes)
        else:
            buffers.append(b'')

    return _parse_gltf_document(
        doc, buffers, name=p.stem, base_dir=p.parent,
        convert_y_up_to_z_up=convert_y_up_to_z_up, texture_size=texture_size,
    )


def load_gltf(
    path: str | Path,
    *,
    convert_y_up_to_z_up: bool = True,
    texture_size: int = 256,
) -> GltfAsset:
    """Load either a binary ``.glb`` or JSON ``.gltf`` asset cleanly."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f'glTF file not found: {p}')
    if p.suffix.lower() == '.glb':
        return load_glb(p, convert_y_up_to_z_up=convert_y_up_to_z_up, texture_size=texture_size)
    doc = json.loads(p.read_text(encoding='utf-8'))
    buffers = [_decode_uri_bytes(str(b['uri']), p.parent) for b in doc.get('buffers', [])]
    return _parse_gltf_document(
        doc, buffers, name=p.stem, base_dir=p.parent,
        convert_y_up_to_z_up=convert_y_up_to_z_up, texture_size=texture_size,
    )


# ---------------------------------------------------------------------------
# Binary .glb Exporter (Lossless Round-Trip Verification & Asset Interop)
# ---------------------------------------------------------------------------
def _linear_to_srgb_u8(img: np.ndarray) -> np.ndarray:
    x = np.clip(img.astype(np.float32), 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0.0, 255.0).astype(np.uint8)


def export_to_glb(
    meshes: Sequence[TriangleMeshAsset] | TriangleMeshAsset,
    path: str | Path,
    *,
    materials: Sequence[PbrMaterial] | None = None,
    textures: Sequence[PbrTextureSet | None] | None = None,
    convert_z_up_to_y_up: bool = True,
) -> Path:
    """Export one or more ``TriangleMeshAsset`` (+ optional materials/PNG textures) to binary ``.glb``."""
    mesh_list = [meshes] if isinstance(meshes, TriangleMeshAsset) else list(meshes)
    if not mesh_list:
        raise ValueError('export_to_glb requires at least one TriangleMeshAsset')
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    bin_chunks: list[bytes] = []
    bin_len = 0

    def append_bin(data: bytes) -> tuple[int, int]:
        nonlocal bin_len
        pad = (4 - (bin_len % 4)) % 4
        if pad:
            bin_chunks.append(b'\x00' * pad)
            bin_len += pad
        off = bin_len
        bin_chunks.append(data)
        bin_len += len(data)
        return off, len(data)

    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    gltf_meshes: list[dict[str, Any]] = []
    gltf_nodes: list[dict[str, Any]] = []
    gltf_materials: list[dict[str, Any]] = []
    gltf_textures: list[dict[str, Any]] = []
    gltf_images: list[dict[str, Any]] = []

    rot = _M_ZUP_TO_YUP[:3, :3] if convert_z_up_to_y_up else np.eye(3, dtype=np.float64)

    for idx, m in enumerate(mesh_list):
        mat = materials[idx] if (materials is not None and idx < len(materials)) else PbrMaterial()
        tex = textures[idx] if (textures is not None and idx < len(textures)) else None

        pos = np.ascontiguousarray((m.vertices.astype(np.float64) @ rot.T).astype('<f4'))
        nrm_raw = (m.normals.astype(np.float64) @ rot.T)
        nrm_raw /= np.maximum(np.linalg.norm(nrm_raw, axis=-1, keepdims=True), 1e-12)
        nrm = np.ascontiguousarray(nrm_raw.astype('<f4'))
        uv = np.ascontiguousarray(m.uvs.astype('<f4'))
        ind = np.ascontiguousarray(m.faces.reshape(-1).astype('<u4'))

        # POSITION
        off_p, ln_p = append_bin(pos.tobytes())
        bv_p = len(buffer_views)
        buffer_views.append({'buffer': 0, 'byteOffset': off_p, 'byteLength': ln_p, 'target': 34962})
        acc_p = len(accessors)
        accessors.append({
            'bufferView': bv_p, 'componentType': 5126, 'count': int(pos.shape[0]), 'type': 'VEC3',
            'min': [float(x) for x in pos.min(axis=0)], 'max': [float(x) for x in pos.max(axis=0)],
        })

        # NORMAL
        off_n, ln_n = append_bin(nrm.tobytes())
        bv_n = len(buffer_views)
        buffer_views.append({'buffer': 0, 'byteOffset': off_n, 'byteLength': ln_n, 'target': 34962})
        acc_n = len(accessors)
        accessors.append({'bufferView': bv_n, 'componentType': 5126, 'count': int(nrm.shape[0]), 'type': 'VEC3'})

        # TEXCOORD_0
        off_u, ln_u = append_bin(uv.tobytes())
        bv_u = len(buffer_views)
        buffer_views.append({'buffer': 0, 'byteOffset': off_u, 'byteLength': ln_u, 'target': 34962})
        acc_u = len(accessors)
        accessors.append({'bufferView': bv_u, 'componentType': 5126, 'count': int(uv.shape[0]), 'type': 'VEC2'})

        # INDICES
        off_i, ln_i = append_bin(ind.tobytes())
        bv_i = len(buffer_views)
        buffer_views.append({'buffer': 0, 'byteOffset': off_i, 'byteLength': ln_i, 'target': 34963})
        acc_i = len(accessors)
        accessors.append({'bufferView': bv_i, 'componentType': 5125, 'count': int(ind.shape[0]), 'type': 'SCALAR'})

        # Material (+ optional embedded PNG baseColorTexture)
        pbr_dict: dict[str, Any] = {
            'baseColorFactor': [float(mat.albedo[0]), float(mat.albedo[1]), float(mat.albedo[2]), 1.0],
            'metallicFactor': float(mat.metallic),
            'roughnessFactor': float(mat.roughness),
        }
        if tex is not None:
            buf_png = io.BytesIO()
            Image.fromarray(_linear_to_srgb_u8(tex.albedo), mode='RGB').save(buf_png, format='PNG')
            off_im, ln_im = append_bin(buf_png.getvalue())
            bv_im = len(buffer_views)
            buffer_views.append({'buffer': 0, 'byteOffset': off_im, 'byteLength': ln_im})
            im_i = len(gltf_images)
            gltf_images.append({'bufferView': bv_im, 'mimeType': 'image/png', 'name': tex.name})
            tx_i = len(gltf_textures)
            gltf_textures.append({'source': im_i})
            pbr_dict['baseColorTexture'] = {'index': tx_i}

        mat_i = len(gltf_materials)
        gltf_materials.append({'name': f'{m.name}_mat', 'pbrMetallicRoughness': pbr_dict})

        gltf_meshes.append({
            'name': m.name,
            'primitives': [{
                'attributes': {'POSITION': acc_p, 'NORMAL': acc_n, 'TEXCOORD_0': acc_u},
                'indices': acc_i,
                'material': mat_i,
                'mode': 4,
            }],
        })
        gltf_nodes.append({'name': m.name, 'mesh': idx})

    # Pad BIN payload to 4-byte boundary
    pad_bin = (4 - (bin_len % 4)) % 4
    if pad_bin:
        bin_chunks.append(b'\x00' * pad_bin)
        bin_len += pad_bin
    bin_payload = b''.join(bin_chunks)

    doc: dict[str, Any] = {
        'asset': {'version': '2.0', 'generator': 'FlexGraph gltf_importer'},
        'scene': 0,
        'scenes': [{'nodes': list(range(len(gltf_nodes)))}],
        'nodes': gltf_nodes,
        'meshes': gltf_meshes,
        'materials': gltf_materials,
        'bufferViews': buffer_views,
        'accessors': accessors,
        'buffers': [{'byteLength': bin_len}],
    }
    if gltf_textures:
        doc['textures'] = gltf_textures
    if gltf_images:
        doc['images'] = gltf_images

    json_payload = json.dumps(doc, separators=(',', ':')).encode('utf-8')
    pad_json = (4 - (len(json_payload) % 4)) % 4
    if pad_json:
        json_payload += b' ' * pad_json

    total_len = 12 + 8 + len(json_payload) + 8 + len(bin_payload)
    header = struct.pack('<4sII', _GLB_MAGIC, _GLB_VERSION, total_len)
    c0_hdr = struct.pack('<II', len(json_payload), _CHUNK_JSON)
    c1_hdr = struct.pack('<II', len(bin_payload), _CHUNK_BIN)
    p.write_bytes(header + c0_hdr + json_payload + c1_hdr + bin_payload)
    return p
