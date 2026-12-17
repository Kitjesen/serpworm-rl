"""Native zero-``nvcc`` NVRTC batched GPU PBR RGB-D camera (``flexgraph.render``).

``GpuPbrCamera`` renders ``B`` parallel environments in one fused NVRTC ``sm_120`` launch triple
(prim transform -> per-env bounding sphere -> 1-thread-per-pixel path) straight into persistent
PyTorch CUDA tensors (``rgb [B,H,W,3]``, ``depth [B,H,W]``, ``normals [B,H,W,3]``,
``seg_id [B,H,W]``): zero MuJoCo, zero OpenGL, zero host copies, zero host syncs, and fully
``torch.cuda.CUDAGraph`` capturable (all per-call inputs are device tensors, all constants are
baked once at construction with monotonic UIDs, never raw ``data_ptr()`` caches).

Scene = robot link visuals (analytic ray-sphere / capsule / oriented-box / cylinder / beam-ribbon
segments posed from ``body_x [B, D, 7]``) + ``ComposableSDFWorld`` terrain (exact analytic
primitives + Lipschitz sphere tracing, procedural tile / concrete / grass / gravel / carpet
shaders) + optional ``GpuTriangleBVH`` static meshes (stairs, pipes). Lighting: sun with hard or
cone-jittered soft shadow rays, fill light, hemisphere ambient with ray-traced ambient occlusion,
Cook-Torrance GGX + Schlick-Fresnel + Smith geometry, Fresnel-weighted sky-gradient
image-based specular, distance haze, and ACES filmic tone mapping.

Segmentation convention: ``-1`` sky, ``0`` static world (terrain / mesh), ``body_id + 1`` for robot
link visuals (or the explicit ``LinkVisualSpec.seg_id``).
"""
from __future__ import annotations

import ctypes
import hashlib
import itertools
import math
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple, Sequence

import numpy as np
import torch

from flexgraph.render.mesh_textures import (
    HdriEnvMap,
    PbrTextureSet,
    TextureAtlas,
    TriangleMeshAsset,
)
from flexgraph.sdf_world import ComposableSDFWorld
from flexgraph.sensors.bvh import GpuTriangleBVH
from flexgraph.sensors.raycaster import _emit_sdf_ray_world, _generate_raycaster_cuda_source
from serpworm.physics.rom_nvrtc import NvrtcModule, is_nvrtc_available

__all__ = [
    'PbrMaterial',
    'LinkVisualSpec',
    'ObjectVisualSpec',
    'MeshVisualSpec',
    'DeformableMeshSpec',
    'ParticleCloudVisualSpec',
    'CameraSensorNoiseCfg',
    'PbrCameraCfg',
    'PbrRenderResult',
    'PbrGraph',
    'GpuPbrCamera',
    'PBR_PALETTE',
    'TextureAtlas',
    'HdriEnvMap',
    'TriangleMeshAsset',
    'PbrTextureSet',
    'look_at_pose',
    'orbit_pose',
    'build_robot_visuals_from_graph',
    'build_object_visuals',
    'depth_to_colormap',
    'is_pbr_renderer_available',
]

_NEXT_PBR_UID = itertools.count(1)
_PBR_MODULE_CACHE: dict[str, NvrtcModule] = {}
_PS_STRIDE = 28
_PW_STRIDE = 16
_MS_STRIDE = 32
_MW_STRIDE = 16
_SHAPE_CODES = {'sphere': 0, 'capsule': 1, 'box': 2, 'cylinder': 3, 'segbox': 4}


def is_pbr_renderer_available() -> bool:
    return bool(is_nvrtc_available())


# ---------------------------------------------------------------------------
# Materials & visual specs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PbrMaterial:
    """Metallic-roughness PBR surface (linear albedo) with optional 2D ``TextureAtlas`` binding."""

    albedo: tuple[float, float, float] = (0.8, 0.8, 0.8)
    metallic: float = 0.0
    roughness: float = 0.5
    emissive: float = 0.0
    tex_id: int = -1
    uv_scale: tuple[float, float] = (1.0, 1.0)
    normal_strength: float = 1.0
    alpha: float = 1.0

    def with_texture(
        self,
        tex_id: int,
        *,
        uv_scale: tuple[float, float] = (1.0, 1.0),
        normal_strength: float = 1.0,
        albedo_tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> 'PbrMaterial':
        return replace(
            self,
            albedo=albedo_tint,
            tex_id=int(tex_id),
            uv_scale=(float(uv_scale[0]), float(uv_scale[1])),
            normal_strength=float(normal_strength),
        )


PBR_PALETTE: dict[str, PbrMaterial] = {
    'white_shell': PbrMaterial((0.86, 0.87, 0.88), 0.0, 0.32),
    'gunmetal': PbrMaterial((0.11, 0.12, 0.14), 0.85, 0.34),
    'dark_alu': PbrMaterial((0.07, 0.075, 0.085), 0.7, 0.45),
    'amber': PbrMaterial((0.95, 0.48, 0.06), 0.1, 0.38),
    'rubber': PbrMaterial((0.018, 0.018, 0.02), 0.0, 0.88),
    'steel': PbrMaterial((0.78, 0.79, 0.81), 1.0, 0.26),
    'stainless': PbrMaterial((0.80, 0.81, 0.82), 1.0, 0.20),
    'spring_steel': PbrMaterial((0.62, 0.66, 0.72), 1.0, 0.30),
    'copper': PbrMaterial((0.95, 0.60, 0.38), 1.0, 0.30),
    'lidar': PbrMaterial((0.04, 0.35, 0.55), 0.2, 0.15, 0.6),
    'teal': PbrMaterial((0.05, 0.55, 0.62), 0.2, 0.35),
    'red': PbrMaterial((0.75, 0.08, 0.06), 0.1, 0.40),
    'plate_blue': PbrMaterial((0.10, 0.22, 0.55), 0.55, 0.38),
    'skin': PbrMaterial((0.85, 0.62, 0.50), 0.0, 0.55),
}


@dataclass
class LinkVisualSpec:
    """One visual primitive rigidly attached to a pose row ``body_id`` of ``body_x [B, D, 7]``.

    shape: ``'sphere'`` (center ``local_pos``, ``radius``), ``'capsule'`` (``local_pos`` -> ``local_pos_b``,
    ``radius``), ``'box'`` (center ``local_pos``, ``half_extents``, orientation ``local_quat`` xyzw),
    ``'cylinder'`` (center ``local_pos``, axis = ``local_quat`` * +Z, ``radius``, ``half_height``) or
    ``'ribbon'`` (thin strip polyline ``local_pos`` on ``body_id`` -> optional interior pose rows ``node_ids``
    -> ``local_pos_b`` on ``body_id_b``; each segment is an oriented ``width x thickness`` box whose width
    direction is ``side_axis`` expressed in the frame of the segment's first endpoint).
    """

    body_id: int
    shape: str
    material: PbrMaterial = field(default_factory=PbrMaterial)
    local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    local_pos_b: tuple[float, float, float] | None = None
    local_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    radius: float = 0.02
    half_extents: tuple[float, float, float] = (0.02, 0.02, 0.02)
    half_height: float = 0.02
    body_id_b: int = -1
    node_ids: tuple[int, ...] = ()
    width: float = 0.016
    thickness: float = 0.001
    side_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    side_axes: tuple[tuple[float, float, float], ...] | None = None  # optional per-segment-start side axes
    seg_id: int | None = None
    name: str = ''

    @staticmethod
    def sphere(body_id: int, center, radius: float, material: PbrMaterial, **kw: Any) -> 'LinkVisualSpec':
        return LinkVisualSpec(body_id, 'sphere', material, tuple(center), radius=float(radius), **kw)

    @staticmethod
    def capsule(body_id: int, p_a, p_b, radius: float, material: PbrMaterial, **kw: Any) -> 'LinkVisualSpec':
        return LinkVisualSpec(body_id, 'capsule', material, tuple(p_a), tuple(p_b), radius=float(radius), **kw)

    @staticmethod
    def box(body_id: int, center, half_extents, material: PbrMaterial, quat=(0.0, 0.0, 0.0, 1.0), **kw: Any) -> 'LinkVisualSpec':
        return LinkVisualSpec(
            body_id, 'box', material, tuple(center), local_quat=tuple(quat),
            half_extents=tuple(float(h) for h in half_extents), **kw,
        )

    @staticmethod
    def cylinder(
        body_id: int, center, radius: float, half_height: float, material: PbrMaterial,
        axis: str = 'z', **kw: Any,
    ) -> 'LinkVisualSpec':
        s = math.sqrt(0.5)
        quat = {'z': (0.0, 0.0, 0.0, 1.0), 'x': (0.0, s, 0.0, s), 'y': (-s, 0.0, 0.0, s)}[axis]
        return LinkVisualSpec(
            body_id, 'cylinder', material, tuple(center), local_quat=quat,
            radius=float(radius), half_height=float(half_height), **kw,
        )

    @staticmethod
    def ribbon(
        body_a: int, body_b: int, p_a, p_b, width: float, thickness: float, material: PbrMaterial,
        node_ids: Sequence[int] = (), side_axis=(0.0, 1.0, 0.0), **kw: Any,
    ) -> 'LinkVisualSpec':
        return LinkVisualSpec(
            body_a, 'ribbon', material, tuple(p_a), tuple(p_b) if p_b is not None else None,
            body_id_b=int(body_b), node_ids=tuple(int(n) for n in node_ids),
            width=float(width), thickness=float(thickness), side_axis=tuple(side_axis), **kw,
        )


@dataclass
class ObjectVisualSpec:
    """One visual primitive rigidly attached to dynamic object row ``object_id`` of ``obj_x [B, M, 7]``.

    Supports ``'sphere'``, ``'capsule'``, ``'box'``, and ``'cylinder'`` with per-object PBR materials
    and full ray-traced shadow casting / receiving alongside robots, SDF worlds, and ``GpuTriangleBVH``.
    """

    object_id: int
    shape: str
    material: PbrMaterial = field(default_factory=PbrMaterial)
    local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    local_pos_b: tuple[float, float, float] | None = None
    local_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    radius: float = 0.05
    half_extents: tuple[float, float, float] = (0.05, 0.05, 0.05)
    half_height: float = 0.05
    seg_id: int | None = None
    name: str = ''

    @staticmethod
    def sphere(
        object_id: int, radius: float, material: PbrMaterial, center=(0.0, 0.0, 0.0), **kw: Any,
    ) -> 'ObjectVisualSpec':
        return ObjectVisualSpec(object_id, 'sphere', material, tuple(center), radius=float(radius), **kw)

    @staticmethod
    def capsule(
        object_id: int, radius: float, half_height: float, material: PbrMaterial,
        center=(0.0, 0.0, 0.0), axis: str = 'z', **kw: Any,
    ) -> 'ObjectVisualSpec':
        cx, cy, cz = (float(c) for c in center)
        hh = float(half_height)
        if axis == 'x':
            pa, pb = (cx - hh, cy, cz), (cx + hh, cy, cz)
        elif axis == 'y':
            pa, pb = (cx, cy - hh, cz), (cx, cy + hh, cz)
        else:
            pa, pb = (cx, cy, cz - hh), (cx, cy, cz + hh)
        return ObjectVisualSpec(
            object_id, 'capsule', material, pa, pb, radius=float(radius), half_height=hh, **kw,
        )

    @staticmethod
    def box(
        object_id: int, half_extents, material: PbrMaterial,
        center=(0.0, 0.0, 0.0), quat=(0.0, 0.0, 0.0, 1.0), **kw: Any,
    ) -> 'ObjectVisualSpec':
        return ObjectVisualSpec(
            object_id, 'box', material, tuple(center), local_quat=tuple(quat),
            half_extents=tuple(float(h) for h in half_extents), **kw,
        )

    @staticmethod
    def cylinder(
        object_id: int, radius: float, half_height: float, material: PbrMaterial,
        center=(0.0, 0.0, 0.0), axis: str = 'z', **kw: Any,
    ) -> 'ObjectVisualSpec':
        s = math.sqrt(0.5)
        quat = {'z': (0.0, 0.0, 0.0, 1.0), 'x': (0.0, s, 0.0, s), 'y': (-s, 0.0, 0.0, s)}[axis]
        return ObjectVisualSpec(
            object_id, 'cylinder', material, tuple(center), local_quat=quat,
            radius=float(radius), half_height=float(half_height), **kw,
        )

    @staticmethod
    def from_collision_shape(
        object_id: int, shape: Any, material: PbrMaterial, *, seg_id: int | None = None, name: str = '',
    ) -> 'ObjectVisualSpec':
        """Convert a ``CollisionShape`` (``SphereShape``, ``CapsuleShape``, ``BoxShape``, ``CylinderShape``) to visual."""
        cls_name = type(shape).__name__
        tid = int(getattr(shape, 'type_id', -1))
        if cls_name == 'SphereShape' or tid == 0:
            return ObjectVisualSpec.sphere(object_id, float(shape.radius), material, seg_id=seg_id, name=name)
        if cls_name == 'CapsuleShape' or tid == 1:
            return ObjectVisualSpec.capsule(
                object_id, float(shape.radius), float(shape.half_height), material, axis='z', seg_id=seg_id, name=name,
            )
        if cls_name == 'BoxShape' or tid == 2:
            he = tuple(float(h) for h in shape.half_extents)
            return ObjectVisualSpec.box(object_id, he, material, seg_id=seg_id, name=name)
        if cls_name == 'CylinderShape' or tid == 3:
            return ObjectVisualSpec.cylinder(
                object_id, float(shape.radius), float(shape.half_height), material, axis='z', seg_id=seg_id, name=name,
            )
        # Fallback for convex hulls / custom shapes via local AABB
        if hasattr(shape, 'local_aabb'):
            lo, hi = shape.local_aabb()
            ctr = tuple(0.5 * (float(lo[k]) + float(hi[k])) for k in range(3))
            he = tuple(max(0.5 * (float(hi[k]) - float(lo[k])), 1e-4) for k in range(3))
            return ObjectVisualSpec.box(object_id, he, material, center=ctr, seg_id=seg_id, name=name)
        raise TypeError(f'Unsupported collision shape for ObjectVisualSpec: {type(shape).__name__}')

    def to_link_visual(self, seg_id_base: int = 1000) -> LinkVisualSpec:
        seg = int(self.seg_id) if self.seg_id is not None else int(seg_id_base) + int(self.object_id)
        return LinkVisualSpec(
            body_id=int(self.object_id),
            shape=self.shape,
            material=self.material,
            local_pos=self.local_pos,
            local_pos_b=self.local_pos_b,
            local_quat=self.local_quat,
            radius=self.radius,
            half_extents=self.half_extents,
            half_height=self.half_height,
            seg_id=seg,
            name=self.name,
        )


def build_object_visuals(
    objects: Sequence[Any],
    *,
    materials: Sequence[PbrMaterial] | dict[int | str, PbrMaterial] | None = None,
    seg_id_base: int = 1000,
) -> list[ObjectVisualSpec]:
    """Convert ``ObjectVisualSpec``, ``LinkVisualSpec``, ``RigidObjectSpec``, or ``CollisionShape`` items to visuals."""
    default_mats = (
        PBR_PALETTE['amber'],
        PBR_PALETTE['teal'],
        PBR_PALETTE['red'],
        PBR_PALETTE['plate_blue'],
        PBR_PALETTE['copper'],
        PBR_PALETTE['white_shell'],
    )
    out: list[ObjectVisualSpec] = []
    for idx, item in enumerate(objects):
        if isinstance(item, ObjectVisualSpec):
            if item.seg_id is None:
                out.append(replace(item, seg_id=int(seg_id_base) + int(item.object_id)))
            else:
                out.append(item)
            continue
        if isinstance(item, LinkVisualSpec):
            if item.shape == 'ribbon':
                raise ValueError('ribbon visuals are only supported for articulated robots, not free rigid objects')
            seg = int(item.seg_id) if item.seg_id is not None else int(seg_id_base) + int(item.body_id)
            out.append(
                ObjectVisualSpec(
                    object_id=int(item.body_id),
                    shape=item.shape,
                    material=item.material,
                    local_pos=item.local_pos,
                    local_pos_b=item.local_pos_b,
                    local_quat=item.local_quat,
                    radius=item.radius,
                    half_extents=item.half_extents,
                    half_height=item.half_height,
                    seg_id=seg,
                    name=item.name,
                )
            )
            continue
        nm = str(getattr(item, 'name', ''))
        shape = getattr(item, 'shape', item)
        if isinstance(materials, dict):
            mat = materials.get(nm, materials.get(idx, default_mats[idx % len(default_mats)]))
        elif materials is not None and idx < len(materials):
            mat = materials[idx]
        else:
            mat = PBR_PALETTE['gunmetal'] if bool(getattr(item, 'fixed', False)) else default_mats[idx % len(default_mats)]
        out.append(
            ObjectVisualSpec.from_collision_shape(
                idx, shape, mat, seg_id=int(seg_id_base) + idx, name=nm,
            )
        )
    return out


@dataclass
class MeshVisualSpec:
    """UV-mapped smooth-normal ``TriangleMeshAsset`` attached to a robot link, rigid object, or static pose.

    Ray-traced via local-space ``GpuTriangleBVH`` instancing with inverse ray transforms (zero per-frame
    BVH rebuilds even when robot links or dynamic objects move every step).
    """

    mesh: TriangleMeshAsset
    material: PbrMaterial = field(default_factory=PbrMaterial)
    owner_kind: str = 'static'  # 'body' (body_x) | 'object' (obj_x) | 'static' (fixed world pose)
    owner_id: int = 0
    local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    local_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)  # xyzw
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    seg_id: int | None = None
    name: str = ''

    @staticmethod
    def for_body(
        body_id: int,
        mesh: TriangleMeshAsset,
        material: PbrMaterial = PbrMaterial(),
        *,
        local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        local_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        scale: tuple[float, float, float] | float = (1.0, 1.0, 1.0),
        seg_id: int | None = None,
        name: str = '',
    ) -> 'MeshVisualSpec':
        sc = (float(scale),) * 3 if isinstance(scale, (int, float)) else tuple(float(c) for c in scale)
        return MeshVisualSpec(
            mesh=mesh, material=material, owner_kind='body', owner_id=int(body_id),
            local_pos=tuple(float(c) for c in local_pos), local_quat=tuple(float(c) for c in local_quat),
            scale=sc, seg_id=seg_id, name=name or mesh.name,
        )

    @staticmethod
    def for_object(
        object_id: int,
        mesh: TriangleMeshAsset,
        material: PbrMaterial = PbrMaterial(),
        *,
        local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        local_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        scale: tuple[float, float, float] | float = (1.0, 1.0, 1.0),
        seg_id: int | None = None,
        name: str = '',
    ) -> 'MeshVisualSpec':
        sc = (float(scale),) * 3 if isinstance(scale, (int, float)) else tuple(float(c) for c in scale)
        return MeshVisualSpec(
            mesh=mesh, material=material, owner_kind='object', owner_id=int(object_id),
            local_pos=tuple(float(c) for c in local_pos), local_quat=tuple(float(c) for c in local_quat),
            scale=sc, seg_id=seg_id, name=name or mesh.name,
        )

    @staticmethod
    def static(
        mesh: TriangleMeshAsset,
        material: PbrMaterial = PbrMaterial(),
        *,
        world_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        world_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        scale: tuple[float, float, float] | float = (1.0, 1.0, 1.0),
        seg_id: int = 0,
        name: str = '',
    ) -> 'MeshVisualSpec':
        sc = (float(scale),) * 3 if isinstance(scale, (int, float)) else tuple(float(c) for c in scale)
        return MeshVisualSpec(
            mesh=mesh, material=material, owner_kind='static', owner_id=0,
            local_pos=tuple(float(c) for c in world_pos), local_quat=tuple(float(c) for c in world_quat),
            scale=sc, seg_id=int(seg_id), name=name or mesh.name,
        )


def _expand_visuals(visuals: Sequence[LinkVisualSpec]) -> np.ndarray:
    """Flatten visual specs into the static ``[P, 28]`` primitive table consumed by the device kernels."""
    rows: list[list[float]] = []

    def base_row(code: int, ia: int, ib: int, seg: int, mat: PbrMaterial) -> list[float]:
        r = [0.0] * _PS_STRIDE
        r[0], r[1], r[2], r[3] = float(code), float(ia), float(ib), float(seg)
        r[18:21] = [float(c) for c in mat.albedo]
        r[21], r[22], r[23] = float(mat.metallic), float(mat.roughness), float(mat.emissive)
        r[24] = float(mat.tex_id)
        r[25] = float(mat.uv_scale[0])
        r[26] = float(mat.uv_scale[1])
        r[27] = float(mat.normal_strength)
        return r

    for v in visuals:
        seg = int(v.seg_id) if v.seg_id is not None else int(v.body_id) + 1
        shape = v.shape
        if shape == 'sphere':
            r = base_row(0, v.body_id, -1, seg, v.material)
            r[4:7] = list(v.local_pos)
            r[10] = float(v.radius)
            rows.append(r)
        elif shape == 'capsule':
            r = base_row(1, v.body_id, -1, seg, v.material)
            r[4:7] = list(v.local_pos)
            r[7:10] = list(v.local_pos_b if v.local_pos_b is not None else v.local_pos)
            r[10] = float(v.radius)
            rows.append(r)
        elif shape == 'box':
            r = base_row(2, v.body_id, -1, seg, v.material)
            r[4:7] = list(v.local_pos)
            r[11:14] = list(v.half_extents)
            r[14:18] = list(v.local_quat)
            rows.append(r)
        elif shape == 'cylinder':
            r = base_row(3, v.body_id, -1, seg, v.material)
            r[4:7] = list(v.local_pos)
            r[10] = float(v.radius)
            r[11] = float(v.half_height)
            r[14:18] = list(v.local_quat)
            rows.append(r)
        elif shape == 'ribbon':
            pts: list[tuple[int, tuple[float, float, float]]] = [(int(v.body_id), tuple(v.local_pos))]
            for n in v.node_ids:
                pts.append((int(n), (0.0, 0.0, 0.0)))
            if v.body_id_b >= 0 and v.local_pos_b is not None:
                pts.append((int(v.body_id_b), tuple(v.local_pos_b)))
            for k in range(len(pts) - 1):
                (ia, pa), (ib, pb) = pts[k], pts[k + 1]
                r = base_row(4, ia, ib, seg, v.material)
                r[4:7] = list(pa)
                r[7:10] = list(pb)
                r[11] = 0.5 * float(v.width)
                r[12] = 0.5 * float(v.thickness)
                sa = v.side_axes[k] if (v.side_axes is not None and k < len(v.side_axes)) else v.side_axis
                r[14:17] = [float(c) for c in sa]
                rows.append(r)
        else:
            raise ValueError(f'unknown visual shape {shape!r}')
    if not rows:
        return np.zeros((0, _PS_STRIDE), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


# ---------------------------------------------------------------------------
# Config / outputs
# ---------------------------------------------------------------------------
@dataclass
class CameraSensorNoiseCfg:
    """RealSense D435i-inspired realistic depth + RGB sensor noise & grazing-edge dropout config."""

    enabled: bool = True
    depth_noise_base_m: float = 0.0015   # floor range std (m)
    depth_noise_quad: float = 0.0045     # stereo quadratic range noise: sigma = base + quad * z^2
    grazing_dropout_cos: float = 0.22    # drop depth when |dot(normal, view)| < threshold
    grazing_dropout_prob: float = 0.65   # peak dropout probability at grazing silhouette edges
    random_dropout_prob: float = 0.008   # sparse invalid stereo matching holes
    dropout_value: float = 0.0           # RealSense invalid pixel convention (0.0 m)
    rgb_shot_noise: float = 0.015        # signal-dependent photon shot noise std
    rgb_read_noise: float = 0.008        # additive sensor read noise std


@dataclass
class PbrCameraCfg:
    """Pinhole PBR camera + lighting + optional GI/sensor-noise configuration."""

    width: int = 64
    height: int = 64
    fov_y_deg: float = 60.0
    min_depth: float = 0.01
    max_depth: float = 30.0
    convention: str = 'robotics'  # 'robotics' (+X fwd, +Y left, +Z up) | 'opencv' | 'opengl'
    supersample: int = 1          # N x N sub-pixel grid for color only (depth/normal/seg stay exact at pixel center)
    shadows: bool = True
    shadow_samples: int = 1       # 1 = hard shadow ray, >1 = cone-jittered soft shadows
    ao_samples: int = 0           # hemisphere ambient-occlusion rays
    ao_radius: float = 0.3
    sun_azimuth_deg: float = 35.0
    sun_elevation_deg: float = 52.0
    sun_intensity: float = 3.4
    sun_color: tuple[float, float, float] = (1.0, 0.95, 0.86)
    sun_angular_deg: float = 1.5  # sun disc half-angle (soft-shadow penumbra)
    fill_azimuth_deg: float = 215.0
    fill_elevation_deg: float = 25.0
    fill_intensity: float = 0.30
    fill_color: tuple[float, float, float] = (0.60, 0.72, 1.0)
    sky_zenith: tuple[float, float, float] = (0.16, 0.34, 0.78)
    sky_horizon: tuple[float, float, float] = (0.60, 0.70, 0.84)
    ground_color: tuple[float, float, float] = (0.16, 0.15, 0.14)
    ambient_scale: float = 0.65
    exposure: float = 1.0
    fog_density: float = 0.010
    sdf_max_steps: int = 256
    sdf_hit_eps: float = 2e-6
    bvh_two_sided: bool = True
    indirect_bounces: int = 0     # 0 = fast direct + IBL (RL speed); 1 = 1+1 (2-bounce) diffuse GI
    gi_samples: int = 4           # cosine-hemisphere indirect bounce rays when indirect_bounces >= 1
    gi_intensity: float = 0.85    # indirect diffuse bounce energy multiplier
    noise_cfg: CameraSensorNoiseCfg | None = None

    @classmethod
    def fast(cls, width: int = 64, height: int = 64, **kw: Any) -> 'PbrCameraCfg':
        """RL visuomotor preset: hard shadows, no AO, 1 sample / pixel."""
        return cls(width=width, height=height, **kw)

    @classmethod
    def quality(cls, width: int = 640, height: int = 360, **kw: Any) -> 'PbrCameraCfg':
        """Presentation preset: 2x2 SSAA, 4-ray soft shadows, 6-ray hemisphere AO."""
        base = dict(supersample=2, shadow_samples=4, ao_samples=6, sun_angular_deg=2.2)
        base.update(kw)
        return cls(width=width, height=height, **base)

    @classmethod
    def photoreal(cls, width: int = 640, height: int = 360, **kw: Any) -> 'PbrCameraCfg':
        """Photoreal showcase preset: 2x2 SSAA, soft area shadows, hemisphere AO, 2-bounce diffuse GI."""
        base = dict(
            supersample=2, shadow_samples=4, ao_samples=6, sun_angular_deg=2.8,
            indirect_bounces=1, gi_samples=6, gi_intensity=0.85,
        )
        base.update(kw)
        return cls(width=width, height=height, **base)

    def env_vector(self) -> list[float]:
        def unit_dir(az: float, el: float) -> tuple[float, float, float]:
            a, e = math.radians(az), math.radians(el)
            return (math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))

        sd = unit_dir(self.sun_azimuth_deg, self.sun_elevation_deg)
        fd = unit_dir(self.fill_azimuth_deg, self.fill_elevation_deg)
        v = [0.0] * 32
        v[0:3] = list(sd)
        v[3:6] = [self.sun_intensity * c for c in self.sun_color]
        v[6] = math.tan(math.radians(max(self.sun_angular_deg, 0.0)))
        v[7:10] = list(self.sky_zenith)
        v[10:13] = list(self.sky_horizon)
        v[13:16] = list(self.ground_color)
        v[16] = float(self.ambient_scale)
        v[17] = float(self.exposure)
        v[18:21] = list(fd)
        v[21:24] = [self.fill_intensity * c for c in self.fill_color]
        v[24] = float(self.fog_density)
        return v


class PbrRenderResult(NamedTuple):
    rgb: torch.Tensor      # [B, H, W, 3] float32 in [0, 1] (sRGB display-referred)
    depth: torch.Tensor    # [B, H, W] float32 planar z-depth (m), ``max_depth`` on miss
    normals: torch.Tensor  # [B, H, W, 3] float32 world unit normals ((0,0,0) on miss)
    seg_id: torch.Tensor   # [B, H, W] int32 (-1 sky, 0 static world, body_id + 1 robot link)


@dataclass
class DeformableMeshSpec:
    """Dynamic GPU-deforming triangle surface (``SoftTetGpuSolver`` / ``ClothShellGpuSolver``).

    Topology ``faces [F, 3]`` is fixed at camera init; live vertex positions ``deform_verts [B, V, 3]``
    are streamed zero-copy on GPU every ``render()`` call with smooth normal recomputation and
    chunked AABB refitting (zero CPU round-trip, zero host sync, ``CUDAGraph``-safe).
    """

    faces: np.ndarray | torch.Tensor
    num_vertices: int
    material: PbrMaterial = field(default_factory=PbrMaterial)
    uvs: np.ndarray | torch.Tensor | None = None
    seg_id: int = 2000
    two_sided: bool = True
    name: str = 'deformable_mesh'


@dataclass
class ParticleCloudVisualSpec:
    """Dynamic GPU instanced particle cloud (``MlsMpmSoilGpuSolver`` / ``SphFluidGpuSolver``).

    Live particle positions ``particle_pos [B, Np, 3]`` are binned into a GPU 3D uniform spatial
    grid and ray-traced via exact 3D Amanatides-Woo DDA with full GGX shading and shadows.
    """

    max_particles: int
    radius: float = 0.012
    material: PbrMaterial = field(default_factory=lambda: PbrMaterial((0.76, 0.64, 0.44), 0.0, 0.86))
    grid_min: tuple[float, float, float] = (-1.0, -1.0, -0.05)
    grid_max: tuple[float, float, float] = (3.0, 1.0, 0.35)
    grid_dims: tuple[int, int, int] = (48, 32, 12)
    max_per_cell: int = 24
    color_jitter: float = 0.08
    seg_id: int = 3000
    name: str = 'particles'


@dataclass
class PbrGraph:
    """Captured ``torch.cuda.CUDAGraph`` of one render; mutate the static inputs in place and ``replay()``."""

    graph: torch.cuda.CUDAGraph
    result: PbrRenderResult
    body_x: torch.Tensor | None
    cam_pose: torch.Tensor
    obj_x: torch.Tensor | None = None
    noise_seed: torch.Tensor | None = None
    lighting_gain: torch.Tensor | None = None
    obj_albedo: torch.Tensor | None = None
    deform_verts: torch.Tensor | None = None
    particle_pos: torch.Tensor | None = None

    def replay(self) -> PbrRenderResult:
        self.graph.replay()
        return self.result


# ---------------------------------------------------------------------------
# Camera pose helpers (robotics convention: +X forward, +Y left, +Z up)
# ---------------------------------------------------------------------------
def _rotmat_to_quat_xyzw(Rm: torch.Tensor) -> torch.Tensor:
    """Batched ``[..., 3, 3]`` rotation matrix -> ``[..., 4]`` xyzw quaternion (Shepperd, branch-free)."""
    m00, m01, m02 = Rm[..., 0, 0], Rm[..., 0, 1], Rm[..., 0, 2]
    m10, m11, m12 = Rm[..., 1, 0], Rm[..., 1, 1], Rm[..., 1, 2]
    m20, m21, m22 = Rm[..., 2, 0], Rm[..., 2, 1], Rm[..., 2, 2]
    tr = m00 + m11 + m22
    cands = torch.stack(
        [
            torch.stack([m21 - m12, m02 - m20, m10 - m01, 1.0 + tr], dim=-1),
            torch.stack([1.0 + m00 - m11 - m22, m01 + m10, m02 + m20, m21 - m12], dim=-1),
            torch.stack([m01 + m10, 1.0 - m00 + m11 - m22, m12 + m21, m02 - m20], dim=-1),
            torch.stack([m02 + m20, m12 + m21, 1.0 - m00 - m11 + m22, m10 - m01], dim=-1),
        ],
        dim=-2,
    )  # [..., 4, 4]
    diag = torch.stack([1.0 + tr, 1.0 + m00 - m11 - m22, 1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22], dim=-1)
    which = diag.argmax(dim=-1)
    q = torch.gather(cands, -2, which[..., None, None].expand(*which.shape, 1, 4)).squeeze(-2)
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def look_at_pose(
    eye: Any, target: Any, up: Any = (0.0, 0.0, 1.0), *, device: str | torch.device = 'cuda',
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build ``[B, 7]`` camera poses (pos, quat xyzw) looking from ``eye`` to ``target`` (+X optical axis)."""
    e = torch.as_tensor(eye, device=device, dtype=dtype)
    t = torch.as_tensor(target, device=device, dtype=dtype)
    u = torch.as_tensor(up, device=device, dtype=dtype)
    if e.ndim == 1:
        e = e[None]
    t = t.expand_as(e) if t.ndim == 1 else t
    u = u.expand_as(e) if u.ndim == 1 else u
    f = t - e
    f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    left = torch.cross(u, f, dim=-1)
    ln = left.norm(dim=-1, keepdim=True)
    alt = torch.cross(torch.tensor([1.0, 0.0, 0.0], device=e.device, dtype=dtype).expand_as(f), f, dim=-1)
    left = torch.where(ln < 1e-6, alt, left)
    left = left / left.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    upv = torch.cross(f, left, dim=-1)
    Rm = torch.stack([f, left, upv], dim=-1)  # columns = camera axes in world
    q = _rotmat_to_quat_xyzw(Rm)
    return torch.cat([e, q], dim=-1).contiguous()


def orbit_pose(
    target: Any, distance: float, yaw: float, pitch: float, *, device: str | torch.device = 'cuda',
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Orbit camera around ``target``: ``yaw`` about +Z (rad), ``pitch`` elevation above the horizon (rad)."""
    t = torch.as_tensor(target, device=device, dtype=dtype)
    if t.ndim == 1:
        t = t[None]
    off = torch.tensor(
        [math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)],
        device=t.device, dtype=dtype,
    ) * float(distance)
    return look_at_pose(t + off, t, device=device, dtype=dtype)


def depth_to_colormap(depth: torch.Tensor, d_min: float = 0.0, d_max: float | None = None) -> torch.Tensor:
    """Turbo-like colormap of a depth image ``[..., H, W]`` -> ``[..., H, W, 3]`` in [0, 1] (torch, no sync)."""
    if d_max is None:
        d_max = float(depth.max().item())
    t = ((depth - d_min) / max(d_max - d_min, 1e-6)).clamp(0.0, 1.0)
    # Polynomial turbo approximation (Mikhailov)
    r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))))
    g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))))
    b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))
    return torch.stack([r, g, b], dim=-1).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# CUDA Device Code (appended after the shared SDF + BVH raycaster module source)
# ---------------------------------------------------------------------------
PBR_DEVICE_CUH = r"""
struct PbrParams {
    int B, H, W, P;
    int ss, n_shadow, n_ao, conv;
    int sdf_steps, bvh_two_sided, shadows_on, Po;
    int Pm, n_tex, tex_size, has_hdri;
    int hdri_w, hdri_h, irr_w, irr_h;
    int indirect_bounces, gi_samples, noise_on, has_light_gain;
    int has_obj_albedo, def_V, def_F, def_chunks;
    int def_two_sided, def_seg, pt_N, pt_gx;
    int pt_gy, pt_gz, pt_max_cell, pt_seg;
    int prim_chunks, oprim_chunks, mesh_chunks, pad_i1;
    float fx, fy, cx, cy;
    float min_depth, max_depth, slant_max, ao_radius;
    float sdf_eps, hdri_intensity, gi_intensity, depth_noise_base;
    float depth_noise_quad, grazing_cos, grazing_prob, rand_drop_prob;
    float dropout_val, rgb_shot_noise, rgb_read_noise, pt_rad;
    float pt_jitter, pt_min_x, pt_min_y, pt_min_z;
    float pt_max_x, pt_max_y, pt_max_z, pad_f1;
};

struct PV3 { float x, y, z; };
__device__ __forceinline__ PV3 pv(float x, float y, float z) { PV3 r; r.x = x; r.y = y; r.z = z; return r; }
__device__ __forceinline__ PV3 operator+(PV3 a, PV3 b) { return pv(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ PV3 operator-(PV3 a, PV3 b) { return pv(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ PV3 operator*(PV3 a, float s) { return pv(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ PV3 operator*(float s, PV3 a) { return pv(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ PV3 operator*(PV3 a, PV3 b) { return pv(a.x * b.x, a.y * b.y, a.z * b.z); }
__device__ __forceinline__ float pdot(PV3 a, PV3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ PV3 pcross(PV3 a, PV3 b) {
    return pv(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float plen(PV3 a) { return sqrtf(pdot(a, a)); }
__device__ __forceinline__ PV3 pnorm(PV3 a) {
    float l = plen(a);
    float il = (l > 1e-20f) ? (1.0f / l) : 0.0f;
    return a * il;
}
__device__ __forceinline__ float psat(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }
__device__ __forceinline__ float pfract(float x) { return x - floorf(x); }
__device__ __forceinline__ float pmixf(float a, float b, float t) { return a + (b - a) * t; }
__device__ __forceinline__ PV3 pmix(PV3 a, PV3 b, float t) { return a + (b - a) * t; }
__device__ __forceinline__ float psmooth(float e0, float e1, float x) {
    float t = psat((x - e0) / fmaxf(e1 - e0, 1e-9f));
    return t * t * (3.0f - 2.0f * t);
}
__device__ __forceinline__ PV3 pload3(const float* p) { return pv(p[0], p[1], p[2]); }

// ----- quaternions (xyzw) -----
__device__ __forceinline__ PV3 pq_rot(const float* q, PV3 v) {
    PV3 u = pv(q[0], q[1], q[2]);
    PV3 t = pcross(u, v) * 2.0f;
    return v + t * q[3] + pcross(u, t);
}
__device__ __forceinline__ PV3 pq_rot_inv(const float* q, PV3 v) {
    PV3 u = pv(-q[0], -q[1], -q[2]);
    PV3 t = pcross(u, v) * 2.0f;
    return v + t * q[3] + pcross(u, t);
}
__device__ __forceinline__ void pq_mul(const float* a, const float* b, float* o) {
    o[0] = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
    o[1] = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
    o[2] = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
    o[3] = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
}
__device__ __forceinline__ void pq_normalize(float* q) {
    float n = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n > 1e-12f && isfinite(n)) {
        float inv = 1.0f / n;
        q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv;
    } else {
        q[0] = 0.0f; q[1] = 0.0f; q[2] = 0.0f; q[3] = 1.0f;
    }
}
__device__ __forceinline__ void pbr_load_pose(
    const float* bx, long long off, long long scs, PV3& p, float* q
) {
    p = pv(bx[off], bx[off + scs], bx[off + 2 * scs]);
    q[0] = bx[off + 3 * scs]; q[1] = bx[off + 4 * scs]; q[2] = bx[off + 5 * scs]; q[3] = bx[off + 6 * scs];
    pq_normalize(q);
}

// ----- hashing / noise / PCG32 -----
__device__ __forceinline__ unsigned int pbr_h2(int x, int y) {
    unsigned int h = (unsigned int)x * 374761393u + (unsigned int)y * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}
__device__ __forceinline__ float pbr_hf(int x, int y) {
    return (float)(pbr_h2(x, y) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}
__device__ __forceinline__ float pbr_vnoise(float x, float y) {
    float fx0 = floorf(x), fy0 = floorf(y);
    int ix = (int)fx0, iy = (int)fy0;
    float fx = x - fx0, fy = y - fy0;
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    float a = pbr_hf(ix, iy), b = pbr_hf(ix + 1, iy);
    float c = pbr_hf(ix, iy + 1), d = pbr_hf(ix + 1, iy + 1);
    return pmixf(pmixf(a, b, fx), pmixf(c, d, fx), fy);
}
__device__ __forceinline__ float pbr_fbm(float x, float y, int oct) {
    float s = 0.0f, a = 0.5f, norm = 0.0f;
    for (int i = 0; i < oct; ++i) {
        s += a * pbr_vnoise(x, y);
        norm += a;
        x = x * 2.03f + 17.1f; y = y * 2.03f - 9.7f;
        a *= 0.5f;
    }
    return s / norm;
}
__device__ __forceinline__ float pbr_ign(float x, float y) {
    return pfract(52.9829189f * pfract(0.06711056f * x + 0.00583715f * y));
}
__device__ __forceinline__ unsigned int pbr_pcg_next(unsigned int& state) {
    state = state * 747796405u + 2891336453u;
    unsigned int word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
__device__ __forceinline__ float pbr_pcg_f(unsigned int& state) {
    return (float)(pbr_pcg_next(state) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}
__device__ __forceinline__ float pbr_pcg_gauss(unsigned int& state) {
    float u1 = fmaxf(pbr_pcg_f(state), 1e-7f);
    float u2 = pbr_pcg_f(state);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}
__device__ __forceinline__ void pbr_basis(PV3 n, PV3& t, PV3& b) {
    float sg = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (sg + n.z);
    float bb = n.x * n.y * a;
    t = pv(1.0f + sg * n.x * n.x * a, sg * bb, -sg * n.x);
    b = pv(bb, sg + n.y * n.y * a, -n.y);
}

// ----- ray / primitive intersection (return t >= 0 or -1) -----
__device__ __forceinline__ float pbr_ray_sphere(PV3 o, PV3 d, PV3 c, float r, float tmin, float tmax) {
    PV3 oc = o - c;
    float b = pdot(oc, d);
    float cc = pdot(oc, oc) - r * r;
    float h = b * b - cc;
    if (h < 0.0f) return -1.0f;
    h = sqrtf(h);
    float t = -b - h;
    if (t < tmin) t = -b + h;
    return (t >= tmin && t <= tmax) ? t : -1.0f;
}
__device__ __forceinline__ float pbr_ray_capsule(PV3 o, PV3 d, PV3 a, PV3 b, float r, float tmin, float tmax) {
    float best = -1.0f;
    PV3 ba = b - a;
    PV3 oa = o - a;
    float baba = pdot(ba, ba);
    float bard = pdot(ba, d);
    float baoa = pdot(ba, oa);
    float rdoa = pdot(d, oa);
    float oaoa = pdot(oa, oa);
    float qa = baba - bard * bard;
    if (baba > 1e-14f && qa > 1e-9f * baba) {
        float qb = baba * rdoa - baoa * bard;
        float qc = baba * oaoa - baoa * baoa - r * r * baba;
        float h = qb * qb - qa * qc;
        if (h >= 0.0f) {
            float t = (-qb - sqrtf(h)) / qa;
            float y = baoa + t * bard;
            if (t >= tmin && t <= tmax && y > 0.0f && y < baba) best = t;
        }
    }
    float t0 = pbr_ray_sphere(o, d, a, r, tmin, tmax);
    if (t0 >= 0.0f && (best < 0.0f || t0 < best)) best = t0;
    float t1 = pbr_ray_sphere(o, d, b, r, tmin, tmax);
    if (t1 >= 0.0f && (best < 0.0f || t1 < best)) best = t1;
    return best;
}
__device__ __forceinline__ bool pbr_slab(float lo, float ld, float h, float& tn, float& tf) {
    if (fabsf(ld) < 1e-12f) {
        return fabsf(lo) <= h;
    }
    float inv = 1.0f / ld;
    float t0 = (-h - lo) * inv;
    float t1 = (h - lo) * inv;
    if (t0 > t1) { float s = t0; t0 = t1; t1 = s; }
    tn = fmaxf(tn, t0);
    tf = fminf(tf, t1);
    return true;
}
__device__ __forceinline__ float pbr_ray_obb(const float* w, PV3 o, PV3 d, float tmin, float tmax) {
    PV3 c = pload3(w);
    PV3 u = pload3(w + 3), v = pload3(w + 6), ww = pload3(w + 9);
    PV3 oc = o - c;
    float tn = -1e30f, tf = 1e30f;
    if (!pbr_slab(pdot(oc, u), pdot(d, u), w[12], tn, tf)) return -1.0f;
    if (!pbr_slab(pdot(oc, v), pdot(d, v), w[13], tn, tf)) return -1.0f;
    if (!pbr_slab(pdot(oc, ww), pdot(d, ww), w[14], tn, tf)) return -1.0f;
    if (tn > tf) return -1.0f;
    float t = (tn >= tmin) ? tn : tf;
    return (t >= tmin && t <= tmax) ? t : -1.0f;
}
__device__ __forceinline__ float pbr_cyl_cap(
    float oa, float da, PV3 ocp, PV3 dp, float sgn_hh, float r, float tmin, float tmax, float best
) {
    if (fabsf(da) < 1e-9f) return best;
    float t = (sgn_hh - oa) / da;
    if (t >= tmin && t <= tmax && (best < 0.0f || t < best)) {
        PV3 q = ocp + dp * t;
        if (pdot(q, q) <= r * r) return t;
    }
    return best;
}
__device__ __forceinline__ float pbr_ray_cyl(const float* w, PV3 o, PV3 d, float tmin, float tmax) {
    PV3 c = pload3(w);
    PV3 ax = pload3(w + 3);
    float hh = w[12], r = w[15];
    PV3 oc = o - c;
    float oa = pdot(oc, ax), da = pdot(d, ax);
    PV3 ocp = oc - ax * oa;
    PV3 dp = d - ax * da;
    float qa = pdot(dp, dp);
    float qb = pdot(ocp, dp);
    float qc = pdot(ocp, ocp) - r * r;
    float best = -1.0f;
    if (qa > 1e-12f) {
        float h = qb * qb - qa * qc;
        if (h >= 0.0f) {
            float t = (-qb - sqrtf(h)) / qa;
            float y = oa + t * da;
            if (t >= tmin && t <= tmax && fabsf(y) <= hh) best = t;
        }
    }
    best = pbr_cyl_cap(oa, da, ocp, dp, -hh, r, tmin, tmax, best);
    best = pbr_cyl_cap(oa, da, ocp, dp, hh, r, tmin, tmax, best);
    return best;
}
__device__ __forceinline__ float pbr_prim_t(const float* w, int type, PV3 o, PV3 d, float tmin, float tmax) {
    if (type == 0) return pbr_ray_sphere(o, d, pload3(w), w[15], tmin, tmax);
    if (type == 1) return pbr_ray_capsule(o, d, pload3(w), pload3(w + 3), w[15], tmin, tmax);
    if (type == 3) return pbr_ray_cyl(w, o, d, tmin, tmax);
    return pbr_ray_obb(w, o, d, tmin, tmax);
}
__device__ __forceinline__ PV3 pbr_prim_normal(const float* w, int type, PV3 p) {
    if (type == 0) {
        return pnorm(p - pload3(w));
    }
    if (type == 1) {
        PV3 a = pload3(w), b = pload3(w + 3);
        PV3 ba = b - a;
        float baba = pdot(ba, ba);
        float h = (baba > 1e-14f) ? psat(pdot(p - a, ba) / baba) : 0.0f;
        return pnorm(p - (a + ba * h));
    }
    if (type == 3) {
        PV3 c = pload3(w), ax = pload3(w + 3);
        PV3 rel = p - c;
        float y = pdot(rel, ax);
        PV3 rad = rel - ax * y;
        float rr = plen(rad);
        float cap_k = fabsf(y) / fmaxf(w[12], 1e-9f);
        float rad_k = rr / fmaxf(w[15], 1e-9f);
        if (cap_k >= rad_k) return ax * ((y >= 0.0f) ? 1.0f : -1.0f);
        return pnorm(rad);
    }
    PV3 c = pload3(w);
    PV3 u = pload3(w + 3), v = pload3(w + 6), ww = pload3(w + 9);
    PV3 rel = p - c;
    float lu = pdot(rel, u) / fmaxf(w[12], 1e-9f);
    float lv = pdot(rel, v) / fmaxf(w[13], 1e-9f);
    float lw = pdot(rel, ww) / fmaxf(w[14], 1e-9f);
    float au = fabsf(lu), av = fabsf(lv), aw = fabsf(lw);
    if (au >= av && au >= aw) return u * ((lu >= 0.0f) ? 1.0f : -1.0f);
    if (av >= aw) return v * ((lv >= 0.0f) ? 1.0f : -1.0f);
    return ww * ((lw >= 0.0f) ? 1.0f : -1.0f);
}
__device__ __forceinline__ void pbr_prim_uv_basis(
    const float* w, int type, PV3 p, PV3 n, float& out_u, float& out_v, PV3& tu, PV3& tv
) {
    if (type == 0) {
        PV3 rel = pnorm(p - pload3(w));
        out_u = 0.5f + atan2f(rel.y, rel.x) * 0.15915494309f;
        out_v = acosf(fminf(fmaxf(rel.z, -1.0f), 1.0f)) * 0.31830988618f;
        pbr_basis(n, tu, tv);
        return;
    }
    if (type == 1) {
        PV3 a = pload3(w), b = pload3(w + 3);
        PV3 ba = b - a;
        float L = fmaxf(plen(ba), 1e-6f);
        PV3 ax = ba * (1.0f / L);
        PV3 bx0, by0;
        pbr_basis(ax, bx0, by0);
        PV3 rel = p - a;
        float z = pdot(rel, ax);
        float rx = pdot(rel, bx0);
        float ry = pdot(rel, by0);
        out_u = 0.5f + atan2f(ry, rx) * 0.15915494309f;
        out_v = z / fmaxf(L, 0.05f);
        tu = pnorm(by0 * rx - bx0 * ry);
        if (plen(tu) < 1e-5f) pbr_basis(n, tu, tv);
        else tv = pnorm(pcross(n, tu));
        return;
    }
    if (type == 3) {
        PV3 c = pload3(w), ax = pload3(w + 3);
        PV3 bx0, by0;
        pbr_basis(ax, bx0, by0);
        PV3 rel = p - c;
        float y = pdot(rel, ax);
        float rx = pdot(rel, bx0), ry = pdot(rel, by0);
        if (fabsf(pdot(n, ax)) > 0.7f) {
            float r_inv = 0.5f / fmaxf(w[15], 1e-4f);
            out_u = 0.5f + rx * r_inv;
            out_v = 0.5f + ry * r_inv;
            tu = bx0;
            tv = by0;
        } else {
            out_u = 0.5f + atan2f(ry, rx) * 0.15915494309f;
            out_v = (y + w[12]) / fmaxf(2.0f * w[12], 1e-4f);
            tu = pnorm(by0 * rx - bx0 * ry);
            tv = ax;
        }
        return;
    }
    PV3 c = pload3(w);
    PV3 u = pload3(w + 3), v = pload3(w + 6), ww = pload3(w + 9);
    PV3 rel = p - c;
    float lu = pdot(rel, u), lv = pdot(rel, v), lw = pdot(rel, ww);
    float nu = fabsf(pdot(n, u)), nv = fabsf(pdot(n, v)), nw = fabsf(pdot(n, ww));
    if (nw >= nu && nw >= nv) {
        out_u = lu + w[12]; out_v = lv + w[13]; tu = u; tv = v;
    } else if (nu >= nv) {
        out_u = lv + w[13]; out_v = lw + w[14]; tu = v; tv = ww;
    } else {
        out_u = lu + w[12]; out_v = lw + w[14]; tu = u; tv = ww;
    }
}

// ----- scene + hit POD structs -----
struct PbrScene {
    const float* pw;
    const float* ps;
    int P;
    int has_robot;
    float bs_x, bs_y, bs_z, bs_r;
    const float* prim_chunk_aabb;
    int prim_chunks;
    const float* opw;
    const float* ops;
    int Po;
    int has_obj;
    float obs_x, obs_y, obs_z, obs_r;
    const float* oprim_chunk_aabb;
    int oprim_chunks;
    const float* mw;
    const float* ms;
    int Pm;
    int has_mesh_inst;
    float mbs_x, mbs_y, mbs_z, mbs_r;
    const float* mesh_chunk_aabb;
    int mesh_chunks;
    const int4* mbvh_nodes;
    const int4* mbvh_tris;
    const float* mbvh_attr;
    const float* tex_ar;
    const float* tex_nm;
    int n_tex;
    int tex_size;
    const float* hdri_spec;
    const float* hdri_irr;
    int has_hdri;
    int hdri_w, hdri_h, irr_w, irr_h;
    float hdri_intensity;
    float lg_r, lg_g, lg_b, lg_exp;
    const float* obj_albedo;
    const float* sdf_buf;
    const int4* bvh_nodes;
    const int4* bvh_tris;
    int sdf_steps;
    float sdf_eps;
    int bvh_two_sided;
#if FG_HAS_DEFORM
    const float* def_tris;
    const float* def_chunk_aabb;
    const float* def_aabb;
    const float* def_mat;
    int def_F, def_chunks, def_two_sided, def_seg;
#endif
#if FG_HAS_PARTICLES
    const float* pt_pos;
    const int* pt_cell_cnt;
    const int* pt_cell_ids;
    const float* pt_mat;
    int pt_N, pt_gx, pt_gy, pt_gz, pt_max_cell, pt_seg;
    float pt_rad, pt_jitter;
    float pt_min_x, pt_min_y, pt_min_z, pt_max_x, pt_max_y, pt_max_z;
#endif
};
struct PbrHit {
    float t;
    float nx, ny, nz;
#if FG_HAS_MESH_INST || FG_HAS_NOISE || FG_HAS_DEFORM
    float gnx, gny, gnz;
#endif
#if FG_HAS_MESH_INST || FG_HAS_DEFORM
    float u, v;
#endif
#if FG_HAS_MESH_INST
    float tx, ty, tz;
    float tsign;
#endif
    int kind;   // 0 none, 1 robot, 2 sdf, 3 static bvh, 4 object, 5 inst mesh, 6 deform mesh, 7 particles
    int prim;
    int mat;
    int seg;
};

__device__ __forceinline__ bool pbr_aabb_hit(
    float bx0, float by0, float bz0, float bx1, float by1, float bz1,
    PV3 o, PV3 d, float tmin, float tmax, float& te, float& tx
) {
    float tn = tmin, tf = tmax;
    float inv_x = (fabsf(d.x) > 1e-12f) ? (1.0f / d.x) : ((d.x < 0.0f) ? -1e12f : 1e12f);
    float t0 = (bx0 - o.x) * inv_x, t1 = (bx1 - o.x) * inv_x;
    if (t0 > t1) { float s = t0; t0 = t1; t1 = s; }
    tn = fmaxf(tn, t0); tf = fminf(tf, t1);
    float inv_y = (fabsf(d.y) > 1e-12f) ? (1.0f / d.y) : ((d.y < 0.0f) ? -1e12f : 1e12f);
    t0 = (by0 - o.y) * inv_y; t1 = (by1 - o.y) * inv_y;
    if (t0 > t1) { float s = t0; t0 = t1; t1 = s; }
    tn = fmaxf(tn, t0); tf = fminf(tf, t1);
    float inv_z = (fabsf(d.z) > 1e-12f) ? (1.0f / d.z) : ((d.z < 0.0f) ? -1e12f : 1e12f);
    t0 = (bz0 - o.z) * inv_z; t1 = (bz1 - o.z) * inv_z;
    if (t0 > t1) { float s = t0; t0 = t1; t1 = s; }
    tn = fmaxf(tn, t0); tf = fminf(tf, t1);
    te = tn; tx = tf;
    return (tf >= tn) && (tn <= tmax) && (tf >= tmin);
}

__device__ __forceinline__ bool pbr_sphere_hit(
    float bx, float by, float bz, float br, PV3 o, PV3 d, float tmin, float tbest
) {
    PV3 oc = o - pv(bx, by, bz);
    float b = pdot(oc, d);
    float cc = pdot(oc, oc) - br * br;
    float h = b * b - cc;
    if (h < 0.0f) return false;
    h = sqrtf(h);
    if (-b + h < tmin) return false;
    if (-b - h > tbest) return false;
    return true;
}
__device__ __forceinline__ bool pbr_prim_list_trace(
    const float* pw, const float* ps, int count,
    float bx, float by, float bz, float br,
    const float* chunk_aabb, int n_chunks,
    PV3 o, PV3 d, float tmin, float& tbest, int& pbest, bool any_hit
) {
    if (count <= 0 || pw == nullptr || ps == nullptr) return false;
    if (!pbr_sphere_hit(bx, by, bz, br, o, d, tmin, tbest)) return false;
    bool hit = false;
    if (count > 16 && n_chunks > 0 && chunk_aabb != nullptr) {
        for (int c = 0; c < n_chunks; ++c) {
            const float* ca = chunk_aabb + c * 6;
            float te, tx;
            if (!pbr_aabb_hit(ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], o, d, tmin, tbest, te, tx)) continue;
            int p0 = c * 8;
            int p1 = (p0 + 8 < count) ? (p0 + 8) : count;
            for (int p = p0; p < p1; ++p) {
                const float* w = pw + p * 16;
                int type = (int)ps[p * 28];
                float t = pbr_prim_t(w, type, o, d, tmin, tbest);
                if (t >= 0.0f && t < tbest) {
                    tbest = t;
                    pbest = p;
                    hit = true;
                    if (any_hit) return true;
                }
            }
        }
        return hit;
    }
    for (int p = 0; p < count; ++p) {
        const float* w = pw + p * 16;
        int type = (int)ps[p * 28];
        float t = pbr_prim_t(w, type, o, d, tmin, tbest);
        if (t >= 0.0f && t < tbest) {
            tbest = t;
            pbest = p;
            hit = true;
            if (any_hit) return true;
        }
    }
    return hit;
}
__device__ __forceinline__ void pbr_trace(
    const PbrScene& sc, PV3 o, PV3 d, float tmin, float tmax, PbrHit& h
) {
    h.t = tmax; h.nx = 0.0f; h.ny = 0.0f; h.nz = 0.0f;
#if FG_HAS_MESH_INST || FG_HAS_NOISE || FG_HAS_DEFORM
    h.gnx = 0.0f; h.gny = 0.0f; h.gnz = 0.0f;
#endif
#if FG_HAS_MESH_INST || FG_HAS_DEFORM
    h.u = 0.0f; h.v = 0.0f;
#endif
#if FG_HAS_MESH_INST
    h.tx = 1.0f; h.ty = 0.0f; h.tz = 0.0f; h.tsign = 1.0f;
#endif
    h.kind = 0; h.prim = -1; h.mat = -1; h.seg = -1;
    float tb = tmax;
    int pb = -1;
    if (sc.has_robot != 0 && pbr_prim_list_trace(
            sc.pw, sc.ps, sc.P, sc.bs_x, sc.bs_y, sc.bs_z, sc.bs_r,
            sc.prim_chunk_aabb, sc.prim_chunks, o, d, tmin, tb, pb, false)) {
        const float* w = sc.pw + pb * 16;
        int type = (int)sc.ps[pb * 28];
        PV3 p = o + d * tb;
        PV3 n = pbr_prim_normal(w, type, p);
        h.t = tb; h.kind = 1; h.prim = pb;
        h.nx = n.x; h.ny = n.y; h.nz = n.z;
#if FG_HAS_MESH_INST || FG_HAS_NOISE || FG_HAS_DEFORM
        h.gnx = n.x; h.gny = n.y; h.gnz = n.z;
#endif
        h.seg = (int)sc.ps[pb * 28 + 3];
    }
    if (sc.has_obj != 0) {
        float to = h.t;
        int ob = -1;
        if (pbr_prim_list_trace(
                sc.opw, sc.ops, sc.Po, sc.obs_x, sc.obs_y, sc.obs_z, sc.obs_r,
                sc.oprim_chunk_aabb, sc.oprim_chunks, o, d, tmin, to, ob, false)) {
            const float* w = sc.opw + ob * 16;
            int type = (int)sc.ops[ob * 28];
            PV3 p = o + d * to;
            PV3 n = pbr_prim_normal(w, type, p);
            h.t = to; h.kind = 4; h.prim = ob;
            h.nx = n.x; h.ny = n.y; h.nz = n.z;
#if FG_HAS_MESH_INST || FG_HAS_NOISE || FG_HAS_DEFORM
            h.gnx = n.x; h.gny = n.y; h.gnz = n.z;
#endif
            h.seg = (int)sc.ops[ob * 28 + 3];
        }
    }
#if FG_HAS_BVH && FG_HAS_MESH_INST
    if (sc.has_mesh_inst != 0 && sc.mbvh_nodes != nullptr &&
        pbr_sphere_hit(sc.mbs_x, sc.mbs_y, sc.mbs_z, sc.mbs_r, o, d, tmin, h.t)) {
        const bool use_mchunks = (sc.Pm > 8 && sc.mesh_chunks > 0 && sc.mesh_chunk_aabb != nullptr);
        const int n_mc = use_mchunks ? sc.mesh_chunks : 1;
        for (int mc = 0; mc < n_mc; ++mc) {
            if (use_mchunks) {
                const float* ca = sc.mesh_chunk_aabb + mc * 6;
                float te_m, tx_m;
                if (!pbr_aabb_hit(ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], o, d, tmin, h.t, te_m, tx_m)) continue;
            }
            const int m0 = use_mchunks ? (mc * 8) : 0;
            const int m1 = use_mchunks ? ((m0 + 8 < sc.Pm) ? (m0 + 8) : sc.Pm) : sc.Pm;
            for (int m = m0; m < m1; ++m) {
                const float* mw = sc.mw + m * 16;
                if (!pbr_sphere_hit(mw[10], mw[11], mw[12], mw[13], o, d, tmin, h.t)) continue;
                const float* ms = sc.ms + m * 32;
                PV3 pw = pload3(mw);
                const float* qw = mw + 3;
                PV3 isc = pload3(mw + 7);
                PV3 ol = pq_rot_inv(qw, o - pw) * isc;
                PV3 dl_un = pq_rot_inv(qw, d) * isc;
                float dlen = plen(dl_un);
                if (dlen < 1e-12f) continue;
                float inv_dlen = 1.0f / dlen;
                PV3 dl = dl_un * inv_dlen;
                int node_off = (int)ms[2];
                int tri_off = (int)ms[3];
                BvhHit bh = bvh_trace_ray(
                    ol.x, ol.y, ol.z, dl.x, dl.y, dl.z,
                    tmin * dlen, h.t * dlen,
                    sc.mbvh_nodes + (size_t)node_off * 2,
                    sc.mbvh_tris + (size_t)tri_off * 3,
                    sc.bvh_two_sided, 1
                );
                if (bh.hit != 0) {
                    float tw = bh.t * inv_dlen;
                    if (tw >= tmin && tw < h.t) {
                        const float* a = sc.mbvh_attr + (size_t)(tri_off + bh.tri_id) * 28;
                        PV3 pl = ol + dl * bh.t;
                        PV3 v0 = pload3(a);
                        PV3 e1 = pload3(a + 3);
                        PV3 e2 = pload3(a + 6);
                        PV3 vp = pl - v0;
                        float d00 = pdot(e1, e1);
                        float d01 = pdot(e1, e2);
                        float d11 = pdot(e2, e2);
                        float d20 = pdot(vp, e1);
                        float d21 = pdot(vp, e2);
                        float denom = d00 * d11 - d01 * d01;
                        float bu = 0.0f, bv = 0.0f;
                        if (fabsf(denom) > 1e-20f) {
                            float inv_d = 1.0f / denom;
                            bu = (d11 * d20 - d01 * d21) * inv_d;
                            bv = (d00 * d21 - d01 * d20) * inv_d;
                        }
                        bu = psat(bu); bv = psat(bv);
                        if (bu + bv > 1.0f) { float s = 1.0f / (bu + bv); bu *= s; bv *= s; }
                        float bw = 1.0f - bu - bv;
                        PV3 nl = pnorm(pload3(a + 9) * bw + pload3(a + 12) * bu + pload3(a + 15) * bv);
                        PV3 ngl = pv(bh.normal[0], bh.normal[1], bh.normal[2]);
                        if (pdot(nl, ngl) < 0.0f) nl = nl * -1.0f;
                        PV3 nw = pnorm(pq_rot(qw, nl * isc));
                        PV3 ngw = pnorm(pq_rot(qw, ngl * isc));
                        if (pdot(ngw, d) > 0.0f) ngw = ngw * -1.0f;
                        if (pdot(nw, ngw) < 0.0f) nw = nw * -1.0f;
                        PV3 sc_v = pload3(ms + 11);
                        PV3 tanw = pq_rot(qw, pload3(a + 24) * sc_v);
                        tanw = tanw - nw * pdot(tanw, nw);
                        float tl = plen(tanw);
                        if (tl > 1e-6f) {
                            tanw = tanw * (1.0f / tl);
                        } else {
                            PV3 tb_dummy;
                            pbr_basis(nw, tanw, tb_dummy);
                        }
                        h.t = tw; h.kind = 5; h.prim = m; h.mat = bh.mat_id;
                        h.seg = (int)ms[28];
                        h.nx = nw.x; h.ny = nw.y; h.nz = nw.z;
                        h.gnx = ngw.x; h.gny = ngw.y; h.gnz = ngw.z;
                        h.u = a[18] * bw + a[20] * bu + a[22] * bv;
                        h.v = a[19] * bw + a[21] * bu + a[23] * bv;
                        h.tx = tanw.x; h.ty = tanw.y; h.tz = tanw.z;
                        h.tsign = a[27];
                    }
                }
            }
        }
    }
#endif
#if FG_HAS_BVH
    if (sc.bvh_nodes != nullptr) {
        BvhHit bh = bvh_trace_ray(
            o.x, o.y, o.z, d.x, d.y, d.z, tmin, h.t,
            sc.bvh_nodes, sc.bvh_tris, sc.bvh_two_sided, 1
        );
        if (bh.hit != 0 && bh.t < h.t) {
            h.t = bh.t; h.kind = 3; h.prim = bh.tri_id; h.mat = bh.mat_id; h.seg = 0;
            h.nx = bh.normal[0]; h.ny = bh.normal[1]; h.nz = bh.normal[2];
#if FG_HAS_MESH_INST || FG_HAS_NOISE || FG_HAS_DEFORM
            h.gnx = h.nx; h.gny = h.ny; h.gnz = h.nz;
#endif
        }
    }
#endif
#if FG_HAS_DEFORM
    if (sc.def_F > 0 && sc.def_tris != nullptr && sc.def_aabb != nullptr) {
        float te_m, tx_m;
        if (pbr_aabb_hit(sc.def_aabb[0], sc.def_aabb[1], sc.def_aabb[2], sc.def_aabb[3], sc.def_aabb[4], sc.def_aabb[5], o, d, tmin, h.t, te_m, tx_m)) {
            for (int c = 0; c < sc.def_chunks; ++c) {
                const float* ca = sc.def_chunk_aabb + c * 6;
                float te_c, tx_c;
                if (!pbr_aabb_hit(ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], o, d, tmin, h.t, te_c, tx_c)) continue;
                int f0 = c * 16;
                int f1 = (f0 + 16 < sc.def_F) ? (f0 + 16) : sc.def_F;
                for (int f = f0; f < f1; ++f) {
                    const float* tr = sc.def_tris + (size_t)f * 24;
                    PV3 v0 = pload3(tr), e1 = pload3(tr + 3), e2 = pload3(tr + 6);
                    PV3 pv_t = pcross(d, e2);
                    float det = pdot(e1, pv_t);
                    bool ok = (sc.def_two_sided != 0) ? (fabsf(det) > 1e-14f) : (det > 1e-14f);
                    if (!ok) continue;
                    float inv_det = 1.0f / det;
                    PV3 tv_t = o - v0;
                    float bu = pdot(tv_t, pv_t) * inv_det;
                    if (bu < -1e-5f || bu > 1.0f + 1e-5f) continue;
                    PV3 qv_t = pcross(tv_t, e1);
                    float bv = pdot(d, qv_t) * inv_det;
                    if (bv < -1e-5f || (bu + bv) > 1.0f + 1e-5f) continue;
                    float th = pdot(e2, qv_t) * inv_det;
                    if (th >= tmin && th < h.t) {
                        bu = psat(bu); bv = psat(bv);
                        if (bu + bv > 1.0f) { float s_b = 1.0f / (bu + bv); bu *= s_b; bv *= s_b; }
                        float bw = 1.0f - bu - bv;
                        PV3 gn = pnorm(pcross(e1, e2));
                        if (pdot(gn, d) > 0.0f) gn = gn * -1.0f;
                        PV3 sn = pnorm(pload3(tr + 9) * bw + pload3(tr + 12) * bu + pload3(tr + 15) * bv);
                        if (pdot(sn, gn) < 0.0f) sn = sn * -1.0f;
                        h.t = th; h.kind = 6; h.prim = f; h.mat = 0; h.seg = sc.def_seg;
                        h.nx = sn.x; h.ny = sn.y; h.nz = sn.z;
                        h.gnx = gn.x; h.gny = gn.y; h.gnz = gn.z;
                        h.u = tr[18] * bw + tr[20] * bu + tr[22] * bv;
                        h.v = tr[19] * bw + tr[21] * bu + tr[23] * bv;
                    }
                }
            }
        }
    }
#endif
#if FG_HAS_PARTICLES
    if (sc.pt_N > 0 && sc.pt_pos != nullptr && sc.pt_cell_cnt != nullptr) {
        float te, tx;
        if (pbr_aabb_hit(sc.pt_min_x, sc.pt_min_y, sc.pt_min_z, sc.pt_max_x, sc.pt_max_y, sc.pt_max_z, o, d, tmin, h.t, te, tx)) {
            float sx_g = (sc.pt_max_x - sc.pt_min_x) / (float)sc.pt_gx;
            float sy_g = (sc.pt_max_y - sc.pt_min_y) / (float)sc.pt_gy;
            float sz_g = (sc.pt_max_z - sc.pt_min_z) / (float)sc.pt_gz;
            PV3 p_en = o + d * (te + 1e-5f);
            int ix = min(max((int)floorf((p_en.x - sc.pt_min_x) / sx_g), 0), sc.pt_gx - 1);
            int iy = min(max((int)floorf((p_en.y - sc.pt_min_y) / sy_g), 0), sc.pt_gy - 1);
            int iz = min(max((int)floorf((p_en.z - sc.pt_min_z) / sz_g), 0), sc.pt_gz - 1);
            int step_x = (d.x >= 0.0f) ? 1 : -1;
            int step_y = (d.y >= 0.0f) ? 1 : -1;
            int step_z = (d.z >= 0.0f) ? 1 : -1;
            float tdx = (fabsf(d.x) > 1e-12f) ? fabsf(sx_g / d.x) : 1e30f;
            float tdy = (fabsf(d.y) > 1e-12f) ? fabsf(sy_g / d.y) : 1e30f;
            float tdz = (fabsf(d.z) > 1e-12f) ? fabsf(sz_g / d.z) : 1e30f;
            float nx_b = sc.pt_min_x + (float)(ix + (step_x > 0 ? 1 : 0)) * sx_g;
            float ny_b = sc.pt_min_y + (float)(iy + (step_y > 0 ? 1 : 0)) * sy_g;
            float nz_b = sc.pt_min_z + (float)(iz + (step_z > 0 ? 1 : 0)) * sz_g;
            float tmx = (fabsf(d.x) > 1e-12f) ? ((nx_b - o.x) / d.x) : 1e30f;
            float tmy = (fabsf(d.y) > 1e-12f) ? ((ny_b - o.y) / d.y) : 1e30f;
            float tmz = (fabsf(d.z) > 1e-12f) ? ((nz_b - o.z) / d.z) : 1e30f;
            int max_steps = sc.pt_gx + sc.pt_gy + sc.pt_gz + 4;
            float t_cur = te;
            for (int st = 0; st < max_steps; ++st) {
                if (t_cur > h.t || t_cur > tx) break;
                int cid = (iz * sc.pt_gy + iy) * sc.pt_gx + ix;
                int cnt = sc.pt_cell_cnt[cid];
                if (cnt > sc.pt_max_cell) cnt = sc.pt_max_cell;
                const int* ids = sc.pt_cell_ids + (size_t)cid * sc.pt_max_cell;
                for (int k = 0; k < cnt; ++k) {
                    int pid = ids[k];
                    PV3 pc = pload3(sc.pt_pos + (size_t)pid * 3);
                    float th = pbr_ray_sphere(o, d, pc, sc.pt_rad, tmin, h.t);
                    if (th >= 0.0f && th < h.t) {
                        PV3 nh = pnorm((o + d * th) - pc);
                        h.t = th; h.kind = 7; h.prim = pid; h.mat = 0; h.seg = sc.pt_seg;
                        h.nx = nh.x; h.ny = nh.y; h.nz = nh.z;
#if FG_HAS_MESH_INST || FG_HAS_NOISE || FG_HAS_DEFORM
                        h.gnx = nh.x; h.gny = nh.y; h.gnz = nh.z;
#endif
                    }
                }
                if (tmx <= tmy && tmx <= tmz) { t_cur = tmx; tmx += tdx; ix += step_x; if (ix < 0 || ix >= sc.pt_gx) break; }
                else if (tmy <= tmz) { t_cur = tmy; tmy += tdy; iy += step_y; if (iy < 0 || iy >= sc.pt_gy) break; }
                else { t_cur = tmz; tmz += tdz; iz += step_z; if (iz < 0 || iz >= sc.pt_gz) break; }
            }
        }
    }
#endif
#if FG_HAS_SDF
    {
        SdfRayHit sh = sdf_trace_world(
            o.x, o.y, o.z, d.x, d.y, d.z, tmin, h.t,
            sc.sdf_steps, sc.sdf_eps, 0, sc.sdf_buf
        );
        if (sh.hit != 0 && sh.t < h.t) {
            h.t = sh.t; h.kind = 2; h.prim = -1; h.mat = sh.mat_id; h.seg = 0;
            h.nx = sh.normal[0]; h.ny = sh.normal[1]; h.nz = sh.normal[2];
#if FG_HAS_MESH_INST || FG_HAS_NOISE || FG_HAS_DEFORM
            h.gnx = h.nx; h.gny = h.ny; h.gnz = h.nz;
#endif
        }
    }
#endif
}
__device__ __forceinline__ bool pbr_occluded(const PbrScene& sc, PV3 o, PV3 d, float tmax) {
    float tb = tmax;
    int pb = -1;
    if (sc.has_robot != 0 && pbr_prim_list_trace(
            sc.pw, sc.ps, sc.P, sc.bs_x, sc.bs_y, sc.bs_z, sc.bs_r,
            sc.prim_chunk_aabb, sc.prim_chunks, o, d, 0.0f, tb, pb, true)) {
        return true;
    }
    if (sc.has_obj != 0) {
        float to = tmax;
        int ob = -1;
        if (pbr_prim_list_trace(
                sc.opw, sc.ops, sc.Po, sc.obs_x, sc.obs_y, sc.obs_z, sc.obs_r,
                sc.oprim_chunk_aabb, sc.oprim_chunks, o, d, 0.0f, to, ob, true)) {
            return true;
        }
    }
#if FG_HAS_BVH && FG_HAS_MESH_INST
    if (sc.has_mesh_inst != 0 && sc.mbvh_nodes != nullptr &&
        pbr_sphere_hit(sc.mbs_x, sc.mbs_y, sc.mbs_z, sc.mbs_r, o, d, 0.0f, tmax)) {
        const bool use_mchunks = (sc.Pm > 8 && sc.mesh_chunks > 0 && sc.mesh_chunk_aabb != nullptr);
        const int n_mc = use_mchunks ? sc.mesh_chunks : 1;
        for (int mc = 0; mc < n_mc; ++mc) {
            if (use_mchunks) {
                const float* ca = sc.mesh_chunk_aabb + mc * 6;
                float te_m, tx_m;
                if (!pbr_aabb_hit(ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], o, d, 0.0f, tmax, te_m, tx_m)) continue;
            }
            const int m0 = use_mchunks ? (mc * 8) : 0;
            const int m1 = use_mchunks ? ((m0 + 8 < sc.Pm) ? (m0 + 8) : sc.Pm) : sc.Pm;
            for (int m = m0; m < m1; ++m) {
                const float* mw = sc.mw + m * 16;
                if (!pbr_sphere_hit(mw[10], mw[11], mw[12], mw[13], o, d, 0.0f, tmax)) continue;
                const float* ms = sc.ms + m * 32;
                PV3 pw = pload3(mw);
                const float* qw = mw + 3;
                PV3 isc = pload3(mw + 7);
                PV3 ol = pq_rot_inv(qw, o - pw) * isc;
                PV3 dl_un = pq_rot_inv(qw, d) * isc;
                float dlen = plen(dl_un);
                if (dlen < 1e-12f) continue;
                PV3 dl = dl_un * (1.0f / dlen);
                int node_off = (int)ms[2];
                int tri_off = (int)ms[3];
                BvhHit bh = bvh_trace_ray(
                    ol.x, ol.y, ol.z, dl.x, dl.y, dl.z,
                    0.0f, tmax * dlen,
                    sc.mbvh_nodes + (size_t)node_off * 2,
                    sc.mbvh_tris + (size_t)tri_off * 3,
                    sc.bvh_two_sided, 1
                );
                if (bh.hit != 0) return true;
            }
        }
    }
#endif
#if FG_HAS_BVH
    if (sc.bvh_nodes != nullptr) {
        BvhHit bh = bvh_trace_ray(
            o.x, o.y, o.z, d.x, d.y, d.z, 0.0f, tmax, sc.bvh_nodes, sc.bvh_tris, sc.bvh_two_sided, 1
        );
        if (bh.hit != 0) return true;
    }
#endif
#if FG_HAS_DEFORM
    if (sc.def_F > 0 && sc.def_tris != nullptr && sc.def_aabb != nullptr) {
        float te_m, tx_m;
        if (pbr_aabb_hit(sc.def_aabb[0], sc.def_aabb[1], sc.def_aabb[2], sc.def_aabb[3], sc.def_aabb[4], sc.def_aabb[5], o, d, 0.0f, tmax, te_m, tx_m)) {
            for (int c = 0; c < sc.def_chunks; ++c) {
                const float* ca = sc.def_chunk_aabb + c * 6;
                float te_c, tx_c;
                if (!pbr_aabb_hit(ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], o, d, 0.0f, tmax, te_c, tx_c)) continue;
                int f0 = c * 16;
                int f1 = (f0 + 16 < sc.def_F) ? (f0 + 16) : sc.def_F;
                for (int f = f0; f < f1; ++f) {
                    const float* tr = sc.def_tris + (size_t)f * 24;
                    PV3 v0 = pload3(tr), e1 = pload3(tr + 3), e2 = pload3(tr + 6);
                    PV3 pv_t = pcross(d, e2);
                    float det = pdot(e1, pv_t);
                    bool ok = (sc.def_two_sided != 0) ? (fabsf(det) > 1e-14f) : (det > 1e-14f);
                    if (!ok) continue;
                    float inv_det = 1.0f / det;
                    PV3 tv_t = o - v0;
                    float bu = pdot(tv_t, pv_t) * inv_det;
                    if (bu < -1e-5f || bu > 1.0f + 1e-5f) continue;
                    PV3 qv_t = pcross(tv_t, e1);
                    float bv = pdot(d, qv_t) * inv_det;
                    if (bv < -1e-5f || (bu + bv) > 1.0f + 1e-5f) continue;
                    float th = pdot(e2, qv_t) * inv_det;
                    if (th >= 0.0f && th <= tmax) return true;
                }
            }
        }
    }
#endif
#if FG_HAS_PARTICLES
    if (sc.pt_N > 0 && sc.pt_pos != nullptr && sc.pt_cell_cnt != nullptr) {
        float te, tx;
        if (pbr_aabb_hit(sc.pt_min_x, sc.pt_min_y, sc.pt_min_z, sc.pt_max_x, sc.pt_max_y, sc.pt_max_z, o, d, 0.0f, tmax, te, tx)) {
            float sx_g = (sc.pt_max_x - sc.pt_min_x) / (float)sc.pt_gx;
            float sy_g = (sc.pt_max_y - sc.pt_min_y) / (float)sc.pt_gy;
            float sz_g = (sc.pt_max_z - sc.pt_min_z) / (float)sc.pt_gz;
            PV3 p_en = o + d * (te + 1e-5f);
            int ix = min(max((int)floorf((p_en.x - sc.pt_min_x) / sx_g), 0), sc.pt_gx - 1);
            int iy = min(max((int)floorf((p_en.y - sc.pt_min_y) / sy_g), 0), sc.pt_gy - 1);
            int iz = min(max((int)floorf((p_en.z - sc.pt_min_z) / sz_g), 0), sc.pt_gz - 1);
            int step_x = (d.x >= 0.0f) ? 1 : -1;
            int step_y = (d.y >= 0.0f) ? 1 : -1;
            int step_z = (d.z >= 0.0f) ? 1 : -1;
            float tdx = (fabsf(d.x) > 1e-12f) ? fabsf(sx_g / d.x) : 1e30f;
            float tdy = (fabsf(d.y) > 1e-12f) ? fabsf(sy_g / d.y) : 1e30f;
            float tdz = (fabsf(d.z) > 1e-12f) ? fabsf(sz_g / d.z) : 1e30f;
            float nx_b = sc.pt_min_x + (float)(ix + (step_x > 0 ? 1 : 0)) * sx_g;
            float ny_b = sc.pt_min_y + (float)(iy + (step_y > 0 ? 1 : 0)) * sy_g;
            float nz_b = sc.pt_min_z + (float)(iz + (step_z > 0 ? 1 : 0)) * sz_g;
            float tmx = (fabsf(d.x) > 1e-12f) ? ((nx_b - o.x) / d.x) : 1e30f;
            float tmy = (fabsf(d.y) > 1e-12f) ? ((ny_b - o.y) / d.y) : 1e30f;
            float tmz = (fabsf(d.z) > 1e-12f) ? ((nz_b - o.z) / d.z) : 1e30f;
            int max_steps = sc.pt_gx + sc.pt_gy + sc.pt_gz + 4;
            float t_cur = te;
            for (int st = 0; st < max_steps; ++st) {
                if (t_cur > tmax || t_cur > tx) break;
                int cid = (iz * sc.pt_gy + iy) * sc.pt_gx + ix;
                int cnt = sc.pt_cell_cnt[cid];
                if (cnt > sc.pt_max_cell) cnt = sc.pt_max_cell;
                const int* ids = sc.pt_cell_ids + (size_t)cid * sc.pt_max_cell;
                for (int k = 0; k < cnt; ++k) {
                    PV3 pc = pload3(sc.pt_pos + (size_t)ids[k] * 3);
                    if (pbr_ray_sphere(o, d, pc, sc.pt_rad, 0.0f, tmax) >= 0.0f) return true;
                }
                if (tmx <= tmy && tmx <= tmz) { t_cur = tmx; tmx += tdx; ix += step_x; if (ix < 0 || ix >= sc.pt_gx) break; }
                else if (tmy <= tmz) { t_cur = tmy; tmy += tdy; iy += step_y; if (iy < 0 || iy >= sc.pt_gy) break; }
                else { t_cur = tmz; tmz += tdz; iz += step_z; if (iz < 0 || iz >= sc.pt_gz) break; }
            }
        }
    }
#endif
#if FG_HAS_SDF
    {
        SdfRayHit sh = sdf_trace_world(
            o.x, o.y, o.z, d.x, d.y, d.z, 0.0f, tmax, sc.sdf_steps, sc.sdf_eps, 0, sc.sdf_buf
        );
        if (sh.hit != 0) return true;
    }
#endif
    return false;
}

// ----- 2D texture atlas & HDRI equirectangular samplers -----
__device__ __forceinline__ void pbr_sample_atlas(
    const PbrScene& sc, int tex_id, float u, float v,
    PV3& out_alb, float& out_rough, PV3& out_tn, float& out_metal
) {
    int T = sc.tex_size;
    float uu = pfract(u) * (float)T - 0.5f;
    float vv = pfract(v) * (float)T - 0.5f;
    int x0 = (int)floorf(uu);
    int y0 = (int)floorf(vv);
    float fx = uu - (float)x0;
    float fy = vv - (float)y0;
    x0 = ((x0 % T) + T) % T;
    y0 = ((y0 % T) + T) % T;
    int x1 = (x0 + 1) % T;
    int y1 = (y0 + 1) % T;

    size_t base = (size_t)tex_id * (size_t)T * (size_t)T;
    const float* ar00 = sc.tex_ar + (base + (size_t)y0 * T + x0) * 4;
    const float* ar10 = sc.tex_ar + (base + (size_t)y0 * T + x1) * 4;
    const float* ar01 = sc.tex_ar + (base + (size_t)y1 * T + x0) * 4;
    const float* ar11 = sc.tex_ar + (base + (size_t)y1 * T + x1) * 4;

    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    out_alb = pv(
        ar00[0] * w00 + ar10[0] * w10 + ar01[0] * w01 + ar11[0] * w11,
        ar00[1] * w00 + ar10[1] * w10 + ar01[1] * w01 + ar11[1] * w11,
        ar00[2] * w00 + ar10[2] * w10 + ar01[2] * w01 + ar11[2] * w11
    );
    out_rough = ar00[3] * w00 + ar10[3] * w10 + ar01[3] * w01 + ar11[3] * w11;

    const float* nm00 = sc.tex_nm + (base + (size_t)y0 * T + x0) * 4;
    const float* nm10 = sc.tex_nm + (base + (size_t)y0 * T + x1) * 4;
    const float* nm01 = sc.tex_nm + (base + (size_t)y1 * T + x0) * 4;
    const float* nm11 = sc.tex_nm + (base + (size_t)y1 * T + x1) * 4;

    out_tn = pnorm(pv(
        nm00[0] * w00 + nm10[0] * w10 + nm01[0] * w01 + nm11[0] * w11,
        nm00[1] * w00 + nm10[1] * w10 + nm01[1] * w01 + nm11[1] * w11,
        nm00[2] * w00 + nm10[2] * w10 + nm01[2] * w01 + nm11[2] * w11
    ));
    out_metal = nm00[3] * w00 + nm10[3] * w10 + nm01[3] * w01 + nm11[3] * w11;
}

__device__ __forceinline__ PV3 pbr_sample_equirect(const float* buf, int W, int H, PV3 d) {
    float u = 0.5f + atan2f(d.y, d.x) * 0.15915494309f;
    float v = acosf(fminf(fmaxf(d.z, -1.0f), 1.0f)) * 0.31830988618f;
    float uu = pfract(u) * (float)W - 0.5f;
    float vv = psat(v) * (float)(H - 1);
    int x0 = (int)floorf(uu);
    int y0 = (int)floorf(vv);
    float fx = uu - (float)x0;
    float fy = vv - (float)y0;
    x0 = ((x0 % W) + W) % W;
    int x1 = (x0 + 1) % W;
    y0 = y0 < 0 ? 0 : (y0 >= H ? (H - 1) : y0);
    int y1 = (y0 + 1 < H) ? (y0 + 1) : (H - 1);
    const float* c00 = buf + ((size_t)y0 * W + x0) * 3;
    const float* c10 = buf + ((size_t)y0 * W + x1) * 3;
    const float* c01 = buf + ((size_t)y1 * W + x0) * 3;
    const float* c11 = buf + ((size_t)y1 * W + x1) * 3;
    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;
    return pv(
        c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
        c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
        c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11
    );
}
__device__ __forceinline__ PV3 pbr_hdri_spec(const PbrScene& sc, PV3 d, float rough) {
    size_t plane = (size_t)sc.hdri_w * (size_t)sc.hdri_h * 3;
    float mf = psat(rough) * 2.0f;
    PV3 c;
    if (mf <= 1.0f) {
        PV3 c0 = pbr_sample_equirect(sc.hdri_spec, sc.hdri_w, sc.hdri_h, d);
        PV3 c1 = pbr_sample_equirect(sc.hdri_spec + plane, sc.hdri_w, sc.hdri_h, d);
        c = pmix(c0, c1, mf);
    } else {
        PV3 c1 = pbr_sample_equirect(sc.hdri_spec + plane, sc.hdri_w, sc.hdri_h, d);
        PV3 c2 = pbr_sample_equirect(sc.hdri_spec + plane * 2, sc.hdri_w, sc.hdri_h, d);
        c = pmix(c1, c2, mf - 1.0f);
    }
    return c * sc.hdri_intensity;
}
__device__ __forceinline__ PV3 pbr_hdri_irr(const PbrScene& sc, PV3 n) {
    return pbr_sample_equirect(sc.hdri_irr, sc.irr_w, sc.irr_h, n) * sc.hdri_intensity;
}

// ----- sky / tone mapping -----
__device__ __forceinline__ PV3 pbr_sky(const float* env, PV3 d, bool with_sun) {
    PV3 zen = pload3(env + 7), hor = pload3(env + 10), gro = pload3(env + 13);
    PV3 c;
    if (d.z >= 0.0f) {
        c = pmix(hor, zen, sqrtf(psat(d.z)));
    } else {
        c = pmix(hor, gro, psmooth(0.0f, 0.35f, -d.z));
    }
    if (with_sun) {
        PV3 sd = pload3(env);
        float cosang = psat(pdot(d, sd));
        float ah = atanf(fmaxf(env[6], 0.012f));
        float ang = acosf(cosang);
        float disc = 1.0f - psmooth(ah, ah * 1.25f, ang);
        float glow = powf(cosang, 48.0f) * 0.20f;
        c = c + pload3(env + 3) * (disc * 0.9f + glow);
    }
    return c;
}
__device__ __forceinline__ float pbr_aces1(float x) {
    float v = (x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f);
    return psat(v);
}
__device__ __forceinline__ PV3 pbr_tonemap(PV3 c, float exposure) {
    c = c * exposure;
    return pv(pbr_aces1(fmaxf(c.x, 0.0f)), pbr_aces1(fmaxf(c.y, 0.0f)), pbr_aces1(fmaxf(c.z, 0.0f)));
}
__device__ __forceinline__ float pbr_srgb1(float x) {
    x = psat(x);
    return (x <= 0.0031308f) ? (12.92f * x) : (1.055f * powf(x, 1.0f / 2.4f) - 0.055f);
}

// ----- procedural terrain & unified surface evaluation -----
struct PbrSurf {
    PV3 albedo;
    PV3 n;
    float metallic;
    float rough;
    float emis;
};
__device__ __forceinline__ float pbr_fade(float fw, float scale) {
    return 1.0f - psmooth(0.25f * scale, 0.9f * scale, fw);
}
__device__ __forceinline__ void pbr_planar_uv(PV3 p, PV3 n, float& u, float& v, PV3& tu, PV3& tv) {
    float ax = fabsf(n.x), ay = fabsf(n.y), az = fabsf(n.z);
    if (az >= ax && az >= ay) { u = p.x; v = p.y; tu = pv(1.0f, 0.0f, 0.0f); tv = pv(0.0f, 1.0f, 0.0f); }
    else if (ax >= ay) { u = p.y; v = p.z; tu = pv(0.0f, 1.0f, 0.0f); tv = pv(0.0f, 0.0f, 1.0f); }
    else { u = p.x; v = p.z; tu = pv(1.0f, 0.0f, 0.0f); tv = pv(0.0f, 0.0f, 1.0f); }
}
__device__ __forceinline__ float pbr_gravel_voronoi(float u, float v, float& tone, float& edge_dist) {
    const float cs = 0.028f;
    float gu = u / cs, gv = v / cs;
    int ci = (int)floorf(gu), cj = (int)floorf(gv);
    float d1 = 1e9f, d2 = 1e9f;
    int bi = ci, bj = cj;
    for (int dj = -1; dj <= 1; ++dj) {
        for (int di = -1; di <= 1; ++di) {
            int ni = ci + di, nj = cj + dj;
            float px = (float)ni + 0.15f + 0.70f * pbr_hf(ni, nj);
            float py = (float)nj + 0.15f + 0.70f * pbr_hf(ni + 101, nj - 37);
            float dx = gu - px, dy = gv - py;
            float d = sqrtf(dx * dx + dy * dy);
            if (d < d1) {
                d2 = d1; d1 = d; bi = ni; bj = nj;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    edge_dist = psat((d2 - d1) * 1.4f);
    tone = 0.20f + 0.24f * pbr_hf(bi + 7, bj + 3);
    float dome = psat(1.0f - 0.55f * d1) * psmooth(0.0f, 0.28f, edge_dist);
    return dome;
}
__device__ __forceinline__ void pbr_terrain(int mat, PV3 p, PV3 n, float fw, PbrSurf& s) {
    float u, v;
    PV3 tu, tv;
    pbr_planar_uv(p, n, u, v, tu, tv);
    s.n = n;
    s.metallic = 0.0f;
    s.emis = 0.0f;
    if (mat == 4) {
        float tone, edge;
        float h0 = pbr_gravel_voronoi(u, v, tone, edge);
        float e = 0.0025f;
        float tdummy, edummy;
        float hu = pbr_gravel_voronoi(u + e, v, tdummy, edummy);
        float hv = pbr_gravel_voronoi(u, v + e, tdummy, edummy);
        float fade = pbr_fade(fw, 0.028f);
        float k = 0.65f * fade;
        PV3 nn = n - tu * ((hu - h0) / e * 0.006f * k) - tv * ((hv - h0) / e * 0.006f * k);
        s.n = pnorm(nn);
        float grain = pmixf(0.5f, pbr_fbm(u * 120.0f, v * 120.0f, 2), fade);
        float macro = pbr_fbm(u * 3.5f, v * 3.5f, 3);
        float crevice = pmixf(0.65f, 0.42f + 0.58f * h0, fade);
        float t = pmixf(0.30f, tone, fade) * (0.78f + 0.44f * grain) * (0.85f + 0.30f * macro) * crevice;
        float warm = pbr_hf((int)floorf(u / 0.028f) + 19, (int)floorf(v / 0.028f) - 13);
        s.albedo = pv(t * (1.00f + 0.08f * warm), t * 0.96f, t * (0.90f - 0.06f * warm));
        s.rough = 0.88f;
    } else if (mat == 2) {
        float fade = pbr_fade(fw, 0.03f);
        float g = pbr_fbm(u * 0.9f, v * 0.9f, 4);
        float blade = pbr_fbm(u * 55.0f, v * 55.0f, 2);
        blade = pmixf(0.5f, blade, fade);
        PV3 dark = pv(0.045f, 0.12f, 0.025f), light = pv(0.20f, 0.33f, 0.065f);
        PV3 col = pmix(dark, light, g) * (0.65f + 0.7f * blade);
        float dirt = psmooth(0.60f, 0.72f, pbr_fbm(u * 0.35f + 31.0f, v * 0.35f - 7.0f, 3));
        col = pmix(col, pv(0.19f, 0.125f, 0.065f) * (0.8f + 0.4f * blade), dirt);
        s.albedo = col;
        s.rough = 0.93f;
    } else if (mat == 3) {
        float fade = pbr_fade(fw, 0.005f);
        float weave = pmixf(0.5f, pbr_vnoise(u * 220.0f, v * 220.0f), fade);
        float T = 0.60f;
        float fu = u / T - floorf(u / T), fv = v / T - floorf(v / T);
        float ee = fminf(fminf(fu, 1.0f - fu), fminf(fv, 1.0f - fv)) * T;
        float seam = 1.0f - psmooth(0.002f, 0.006f, ee);
        int ci = (int)floorf(u / T), cj = (int)floorf(v / T);
        float tile_var = (((ci + cj) & 1) != 0) ? 1.04f : 0.96f;
        PV3 base = pv(0.14f, 0.17f, 0.22f) * tile_var;
        base = base * (0.86f + 0.28f * weave) * (0.90f + 0.20f * pbr_fbm(u * 2.5f, v * 2.5f, 3));
        s.albedo = pmix(base, pv(0.08f, 0.09f, 0.12f), seam * 0.5f);
        s.rough = 0.95f;
    } else if (mat == 1) {
        float T = 0.5f;
        float fu = u / T - floorf(u / T), fv = v / T - floorf(v / T);
        float e = fminf(fminf(fu, 1.0f - fu), fminf(fv, 1.0f - fv)) * T;
        float aa = fmaxf(fw, 1e-4f);
        float seam = 1.0f - psmooth(0.003f - aa, 0.003f + aa, e);
        s.albedo = pmix(pv(0.55f, 0.74f, 0.86f), pv(0.10f, 0.14f, 0.18f), seam);
        s.rough = pmixf(0.10f, 0.5f, seam);
    } else {
        const float T = 0.5f;
        float uu = u / T, vv = v / T;
        float cu = floorf(uu), cv = floorf(vv);
        float fu = uu - cu, fv = vv - cv;
        float e = fminf(fminf(fu, 1.0f - fu), fminf(fv, 1.0f - fv)) * T;
        float gw = 0.0045f;
        float aa = fmaxf(fw, 1e-4f);
        float grout = 1.0f - psmooth(gw - aa, gw + aa, e);
        int ci = (int)cu, cj = (int)cv;
        float ch = pbr_hf(ci, cj);
        float chk = (((ci + cj) & 1) != 0) ? 0.018f : -0.018f;
        float tone = 0.31f + 0.06f * ch + chk;
        float fade1 = pbr_fade(fw, 0.08f);
        float fade2 = pbr_fade(fw, 0.012f);
        float mott = (pbr_fbm(u * 2.5f, v * 2.5f, 3) - 0.5f) * 0.12f * fade1
                   + (pbr_fbm(u * 38.0f, v * 38.0f, 2) - 0.5f) * 0.10f * fade2;
        float g = tone + mott;
        PV3 tile = pv(g * 1.02f, g * 1.0f, g * 0.96f);
        s.albedo = pmix(tile, pv(0.085f, 0.082f, 0.08f), grout);
        s.rough = pmixf(0.72f + 0.12f * ch, 0.95f, grout);
    }
}

__device__ __forceinline__ void pbr_eval_surface(
    const PbrScene& sc, const PbrParams& P, PV3 pos, PV3 d, const PbrHit& h, PV3& ng_out, PbrSurf& s
) {
#if FG_HAS_MESH_INST || FG_HAS_NOISE || FG_HAS_DEFORM
    PV3 ng = pv(h.gnx, h.gny, h.gnz);
#else
    PV3 ng = pv(h.nx, h.ny, h.nz);
#endif
    if (pdot(ng, d) > 0.0f) ng = ng * -1.0f;
    ng_out = ng;
    if (h.kind == 1 || h.kind == 4) {
        const float* ps = (h.kind == 1) ? (sc.ps + h.prim * 28) : (sc.ops + h.prim * 28);
        PV3 base_alb = pv(ps[18], ps[19], ps[20]);
        if (h.kind == 4 && sc.obj_albedo != nullptr) {
            base_alb = pload3(sc.obj_albedo + h.prim * 3);
        }
        s.albedo = base_alb;
        s.metallic = ps[21];
        s.rough = fmaxf(ps[22], 0.04f);
        s.emis = ps[23];
        s.n = ng;
#if FG_HAS_TEX
        int tex_id = (int)ps[24];
        if (tex_id >= 0 && tex_id < sc.n_tex && sc.tex_ar != nullptr && sc.tex_size > 0) {
            const float* w = (h.kind == 1) ? (sc.pw + h.prim * 16) : (sc.opw + h.prim * 16);
            int type = (int)ps[0];
            float pu, pv_c;
            PV3 tu, tv;
            pbr_prim_uv_basis(w, type, pos, ng, pu, pv_c, tu, tv);
            PV3 talb, ttn;
            float trgh, tmet;
            pbr_sample_atlas(sc, tex_id, pu * ps[25], pv_c * ps[26], talb, trgh, ttn, tmet);
            s.albedo = base_alb * talb;
            s.rough = fmaxf(trgh, 0.04f);
            s.metallic = tmet;
            float ns = ps[27];
            PV3 sn = pnorm(tu * (ttn.x * ns) + tv * (ttn.y * ns) + ng * fmaxf(ttn.z, 0.05f));
            s.n = (pdot(sn, ng) > 0.0f) ? sn : ng;
        }
#endif
#if FG_HAS_MESH_INST
    } else if (h.kind == 5) {
        const float* ms = sc.ms + h.prim * 32;
        PV3 base_alb = pv(ms[18], ms[19], ms[20]);
        PV3 sn = pv(h.nx, h.ny, h.nz);
        if (pdot(sn, ng) < 0.0f) sn = sn * -1.0f;
        s.albedo = base_alb;
        s.metallic = ms[21];
        s.rough = fmaxf(ms[22], 0.04f);
        s.emis = ms[23];
        s.n = sn;
#if FG_HAS_TEX
        int tex_id = (int)ms[24];
        if (tex_id >= 0 && tex_id < sc.n_tex && sc.tex_ar != nullptr && sc.tex_size > 0) {
            PV3 talb, ttn;
            float trgh, tmet;
            pbr_sample_atlas(sc, tex_id, h.u * ms[25], h.v * ms[26], talb, trgh, ttn, tmet);
            s.albedo = base_alb * talb;
            s.rough = fmaxf(trgh, 0.04f);
            s.metallic = tmet;
            float ns = ms[27];
            PV3 T = pv(h.tx, h.ty, h.tz);
            PV3 B = pnorm(pcross(sn, T)) * h.tsign;
            PV3 pn = pnorm(T * (ttn.x * ns) + B * (ttn.y * ns) + sn * fmaxf(ttn.z, 0.05f));
            s.n = (pdot(pn, ng) > 0.0f) ? pn : sn;
        }
#endif
#endif
#if FG_HAS_DEFORM
    } else if (h.kind == 6) {
        const float* dm = sc.def_mat;
        PV3 base_alb = pv(dm[0], dm[1], dm[2]);
        PV3 sn = pv(h.nx, h.ny, h.nz);
        if (pdot(sn, ng) < 0.0f) sn = sn * -1.0f;
        s.albedo = base_alb;
        s.metallic = dm[3];
        s.rough = fmaxf(dm[4], 0.04f);
        s.emis = dm[5];
        s.n = sn;
#if FG_HAS_TEX
        int tex_id = (int)dm[6];
        if (tex_id >= 0 && tex_id < sc.n_tex && sc.tex_ar != nullptr && sc.tex_size > 0) {
            PV3 talb, ttn;
            float trgh, tmet;
            pbr_sample_atlas(sc, tex_id, h.u * dm[7], h.v * dm[8], talb, trgh, ttn, tmet);
            s.albedo = base_alb * talb;
            s.rough = fmaxf(trgh, 0.04f);
            s.metallic = tmet;
            float ns = dm[9];
            if (ns > 1e-4f) {
                PV3 ref = (fabsf(sn.x) < 0.9f) ? pv(1.0f, 0.0f, 0.0f) : pv(0.0f, 1.0f, 0.0f);
                PV3 T = pnorm(pcross(sn, ref));
                PV3 B = pcross(sn, T);
                PV3 pn = pnorm(T * (ttn.x * ns) + B * (ttn.y * ns) + sn * fmaxf(ttn.z, 0.05f));
                s.n = (pdot(pn, ng) > 0.0f) ? pn : sn;
            }
        }
#endif
#endif
#if FG_HAS_PARTICLES
    } else if (h.kind == 7) {
        const float* pm = sc.pt_mat;
        float jv = 1.0f + sc.pt_jitter * (pbr_hf(h.prim, 17) - 0.5f) * 2.0f;
        s.albedo = pv(psat(pm[0] * jv), psat(pm[1] * jv), psat(pm[2] * jv));
        s.metallic = pm[3];
        s.rough = fmaxf(pm[4], 0.04f);
        s.emis = pm[5];
        s.n = ng;
#endif
    } else {
        float cosv = fmaxf(fabsf(pdot(ng, d)), 0.12f);
        float fw = h.t * (1.0f / P.fy) / cosv;
        pbr_terrain(h.mat, pos, ng, fw, s);
        if (pdot(s.n, ng) < 0.0f) s.n = ng;
    }
}

// ----- Cook-Torrance GGX -----
__device__ __forceinline__ PV3 pbr_brdf(
    PV3 n, PV3 v, PV3 l, PV3 albedo, float metallic, float rough, PV3 radiance
) {
    float NdL = pdot(n, l);
    if (NdL <= 0.0f) return pv(0.0f, 0.0f, 0.0f);
    PV3 hv = pnorm(v + l);
    float NdH = psat(pdot(n, hv));
    float NdV = fmaxf(pdot(n, v), 1e-3f);
    float VdH = psat(pdot(v, hv));
    float a = fmaxf(rough * rough, 0.003f);
    float a2 = a * a;
    float dd = NdH * NdH * (a2 - 1.0f) + 1.0f;
    float D = a2 / (3.14159265f * dd * dd);
    float k = (rough + 1.0f) * (rough + 1.0f) * 0.125f;
    float G = (NdL / (NdL * (1.0f - k) + k)) * (NdV / (NdV * (1.0f - k) + k));
    PV3 F0 = pmix(pv(0.04f, 0.04f, 0.04f), albedo, metallic);
    float fr = 1.0f - VdH;
    float fr2 = fr * fr;
    float fr5 = fr2 * fr2 * fr;
    PV3 F = F0 + (pv(1.0f, 1.0f, 1.0f) - F0) * fr5;
    PV3 spec = F * (D * G / (4.0f * NdL * NdV));
    PV3 kd = (pv(1.0f, 1.0f, 1.0f) - F) * (1.0f - metallic);
    PV3 diff = kd * albedo * (1.0f / 3.14159265f);
    return (diff + spec) * radiance * NdL;
}

__device__ __forceinline__ float pbr_visibility(
    const PbrScene& sc, const PbrParams& P, const float* env, PV3 pos, PV3 ng, PV3 L, float rx, float ry, float t_hit
) {
    if (P.shadows_on == 0) return 1.0f;
    int N = P.n_shadow < 1 ? 1 : P.n_shadow;
    float bias = 0.002f + 0.0002f * t_hit;
    PV3 org = pos + ng * bias;
    float tan_half = env[6];
    PV3 T, Bv;
    pbr_basis(L, T, Bv);
    float vis = 0.0f;
    for (int i = 0; i < N; ++i) {
        PV3 dir = L;
        if (N > 1 && tan_half > 0.0f) {
            float u1 = pfract((float)i * 0.61803399f + rx);
            float u2 = pfract((float)i * 0.75487767f + ry);
            float rr = sqrtf(u1) * tan_half;
            float ph = 6.2831853f * u2;
            dir = pnorm(L + T * (rr * cosf(ph)) + Bv * (rr * sinf(ph)));
        }
        if (!pbr_occluded(sc, org, dir, 80.0f)) vis += 1.0f;
    }
    return vis / (float)N;
}
__device__ __forceinline__ float pbr_ambient_occlusion(
    const PbrScene& sc, const PbrParams& P, PV3 pos, PV3 ng, float rx, float ry, float t_hit
) {
    int N = P.n_ao;
    if (N <= 0) return 1.0f;
    float bias = 0.002f + 0.0002f * t_hit;
    PV3 org = pos + ng * bias;
    PV3 T, Bv;
    pbr_basis(ng, T, Bv);
    float occ = 0.0f;
    for (int i = 0; i < N; ++i) {
        float u1 = pfract((float)i * 0.61803399f + rx);
        float u2 = pfract((float)i * 0.75487767f + ry);
        float rr = sqrtf(u1);
        float ph = 6.2831853f * u2;
        PV3 dir = T * (rr * cosf(ph)) + Bv * (rr * sinf(ph)) + ng * sqrtf(fmaxf(1.0f - u1, 0.0f));
        PbrHit h;
        pbr_trace(sc, org, dir, 0.0f, P.ao_radius, h);
        if (h.kind != 0) occ += 1.0f - h.t / P.ao_radius;
    }
    return 1.0f - occ / (float)N;
}

// Non-recursive 2nd-bounce diffuse radiance evaluator (zero recursion, __noinline__ prevents register spill)
#if FG_HAS_GI
__device__ __noinline__ PV3 pbr_shade_bounce(
    const PbrScene& sc, const PbrParams& P, const float* env, PV3 o, PV3 d, const PbrHit& h
) {
    PV3 pos = o + d * h.t;
    PV3 ng;
    PbrSurf s;
    pbr_eval_surface(sc, P, pos, d, h, ng, s);
    PV3 lg = pv(sc.lg_r, sc.lg_g, sc.lg_b);
    PV3 sd = pload3(env);
    PV3 sun_rad = pload3(env + 3) * lg;
    float NdL = psat(pdot(s.n, sd));
    float vis = 0.0f;
    if (NdL > 0.0f && pdot(ng, sd) > -0.05f) {
        if (P.shadows_on == 0 || !pbr_occluded(sc, pos + ng * (0.003f + 0.0003f * h.t), sd, 60.0f)) {
            vis = 1.0f;
        }
    }
    PV3 direct = s.albedo * (1.0f - s.metallic) * (1.0f / 3.14159265f) * (
        sun_rad * (NdL * vis) + pload3(env + 21) * lg * psat(pdot(s.n, pload3(env + 18)))
    );
    PV3 irr;
#if FG_HAS_HDRI
    if (sc.has_hdri != 0 && sc.hdri_irr != nullptr) {
        irr = pbr_hdri_irr(sc, s.n) * env[16] * lg;
    } else
#endif
    {
        PV3 zen = pload3(env + 7), hor = pload3(env + 10), gro = pload3(env + 13);
        PV3 sky_hemi = hor * 0.55f + zen * 0.45f;
        irr = pmix(gro * 0.8f, sky_hemi, 0.5f + 0.5f * s.n.z) * env[16] * lg;
    }
    return direct + s.albedo * irr * (0.65f * (1.0f - s.metallic)) + s.albedo * s.emis;
}
#endif

// Returns linear display-referred (tone-mapped, pre-gamma) color
__device__ __forceinline__ PV3 pbr_shade(
    const PbrScene& sc, const PbrParams& P, const float* env, PV3 o, PV3 d, const PbrHit& h, float rx, float ry
) {
    float expo = env[17] * sc.lg_exp;
    PV3 lg = pv(sc.lg_r, sc.lg_g, sc.lg_b);
    if (h.kind == 0) {
        PV3 sky_c;
#if FG_HAS_HDRI
        if (sc.has_hdri != 0 && sc.hdri_spec != nullptr) {
            sky_c = pbr_hdri_spec(sc, d, 0.0f) * lg;
        } else
#endif
        {
            sky_c = pbr_sky(env, d, true) * lg;
        }
        return pbr_tonemap(sky_c, expo);
    }
    PV3 pos = o + d * h.t;
    PV3 v = d * -1.0f;
    PV3 ng;
    PbrSurf s;
    pbr_eval_surface(sc, P, pos, d, h, ng, s);

    PV3 n = s.n;
    PV3 sd = pload3(env);
    PV3 sun_rad = pload3(env + 3) * lg;
    float NdLs = pdot(n, sd);
    float vis = 0.0f;
    if (NdLs > 0.0f && pdot(ng, sd) > -0.05f) {
        vis = pbr_visibility(sc, P, env, pos, ng, sd, rx, ry, h.t);
    }
    PV3 col = pbr_brdf(n, v, sd, s.albedo, s.metallic, s.rough, sun_rad * vis);
    col = col + pbr_brdf(n, v, pload3(env + 18), s.albedo, s.metallic, s.rough, pload3(env + 21) * lg);

    float ao = pbr_ambient_occlusion(sc, P, pos, ng, ry, rx, h.t);
    PV3 irr;
#if FG_HAS_HDRI
    if (sc.has_hdri != 0 && sc.hdri_irr != nullptr) {
        irr = pbr_hdri_irr(sc, n) * env[16] * lg;
    } else
#endif
    {
        PV3 zen = pload3(env + 7), hor = pload3(env + 10), gro = pload3(env + 13);
        PV3 sky_hemi = hor * 0.55f + zen * 0.45f;
        irr = pmix(gro * 0.8f, sky_hemi, 0.5f + 0.5f * n.z) * env[16] * lg;
    }
    float NdV = fmaxf(pdot(n, v), 1e-3f);
    PV3 F0 = pmix(pv(0.04f, 0.04f, 0.04f), s.albedo, s.metallic);
    // Karis analytic split-sum environment BRDF
    float rr_ = s.rough;
    float c0x = -1.0f * rr_ + 1.0f, c0y = -0.0275f * rr_ + 0.0425f, c0z = -0.572f * rr_ + 1.04f, c0w = 0.022f * rr_ - 0.04f;
    float a004 = fminf(c0x * c0x, exp2f(-9.28f * NdV)) * c0x + c0y;
    float ab_x = -1.04f * a004 + c0z;
    float ab_y = 1.04f * a004 + c0w;
    PV3 spec_col = F0 * ab_x + pv(ab_y, ab_y, ab_y);
    PV3 rdir = d - n * (2.0f * pdot(d, n));
    PV3 env_spec;
#if FG_HAS_HDRI
    if (sc.has_hdri != 0 && sc.hdri_spec != nullptr) {
        env_spec = pbr_hdri_spec(sc, rdir, s.rough) * lg;
    } else
#endif
    {
        env_spec = pmix(pbr_sky(env, rdir, false) * lg, irr, psat(s.rough * s.rough * 1.3f));
    }
    float so = psat(powf(NdV + ao, exp2f(-16.0f * s.rough - 1.0f)) - 1.0f + ao);
    PV3 amb = s.albedo * irr * (ao * (1.0f - s.metallic)) + env_spec * spec_col * so;
    col = col + amb + s.albedo * s.emis;

#if FG_HAS_GI
    // Optional 1+1 (2-bounce) cosine-hemisphere indirect diffuse GI
    if (P.indirect_bounces > 0 && P.gi_samples > 0 && s.metallic < 0.98f) {
        int Ng = P.gi_samples;
        float bias = 0.0025f + 0.00025f * h.t;
        PV3 org = pos + ng * bias;
        PV3 T, Bv;
        pbr_basis(ng, T, Bv);
        PV3 gi_acc = pv(0.0f, 0.0f, 0.0f);
        for (int g = 0; g < Ng; ++g) {
            float u1 = pfract((float)g * 0.75487767f + rx * 0.91f + 0.13f);
            float u2 = pfract((float)g * 0.56984029f + ry * 0.87f + 0.29f);
            float rr = sqrtf(u1);
            float ph = 6.2831853f * u2;
            PV3 bdir = pnorm(T * (rr * cosf(ph)) + Bv * (rr * sinf(ph)) + ng * sqrtf(fmaxf(1.0f - u1, 0.0f)));
            PbrHit hb;
            pbr_trace(sc, org, bdir, 0.0f, 4.5f, hb);
            if (hb.kind != 0) {
                gi_acc = gi_acc + pbr_shade_bounce(sc, P, env, org, bdir, hb);
            }
        }
        col = col + gi_acc * (P.gi_intensity * (1.0f - s.metallic) / (float)Ng) * s.albedo;
    }
#endif

    if (env[24] > 0.0f) {
        float fog = 1.0f - expf(-env[24] * h.t);
        PV3 fog_c;
#if FG_HAS_HDRI
        if (sc.has_hdri != 0 && sc.hdri_irr != nullptr) {
            fog_c = pbr_hdri_irr(sc, pv(d.x, d.y, 0.05f)) * lg;
        } else
#endif
        {
            fog_c = pmix(pload3(env + 10), pload3(env + 7), 0.15f) * lg;
        }
        col = pmix(col, fog_c, fog);
    }
    return pbr_tonemap(col, expo);
}

__device__ __forceinline__ PV3 pbr_cam_dir(const PbrParams& P, const float* q, float px, float py, float& cos_theta) {
    float xn = (px - P.cx) / P.fx;
    float yn = (py - P.cy) / P.fy;
    PV3 lv;
    if (P.conv == 0) lv = pv(1.0f, -xn, -yn);
    else if (P.conv == 1) lv = pv(xn, yn, 1.0f);
    else lv = pv(xn, -yn, -1.0f);
    float ln = plen(lv);
    cos_theta = 1.0f / ln;
    return pnorm(pq_rot(q, lv * (1.0f / ln)));
}

extern "C" __global__ void pbr_xform_kernel(
    PbrParams P, int D, long long sbs, long long sds, long long scs,
    const float* __restrict__ bx, const float* __restrict__ ps, float* __restrict__ pw
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.B * P.P) return;
    int b = idx / P.P;
    int p = idx - b * P.P;
    const float* s = ps + p * 28;
    float* w = pw + (size_t)idx * 16;
    int type = (int)s[0];
    int ia = (int)s[1];
    int ib = (int)s[2];
    PV3 pa;
    float qa[4];
    pbr_load_pose(bx, (long long)b * sbs + (long long)ia * sds, scs, pa, qa);
    for (int k = 0; k < 16; ++k) w[k] = 0.0f;
    if (type == 0) {
        PV3 c = pa + pq_rot(qa, pload3(s + 4));
        w[0] = c.x; w[1] = c.y; w[2] = c.z; w[15] = s[10];
    } else if (type == 1) {
        PV3 a = pa + pq_rot(qa, pload3(s + 4));
        PV3 bb = pa + pq_rot(qa, pload3(s + 7));
        w[0] = a.x; w[1] = a.y; w[2] = a.z;
        w[3] = bb.x; w[4] = bb.y; w[5] = bb.z;
        w[15] = s[10];
    } else if (type == 2 || type == 3) {
        PV3 c = pa + pq_rot(qa, pload3(s + 4));
        float ql[4] = {s[14], s[15], s[16], s[17]};
        pq_normalize(ql);
        float qw[4];
        pq_mul(qa, ql, qw);
        pq_normalize(qw);
        w[0] = c.x; w[1] = c.y; w[2] = c.z;
        if (type == 2) {
            PV3 u = pq_rot(qw, pv(1.0f, 0.0f, 0.0f));
            PV3 v = pq_rot(qw, pv(0.0f, 1.0f, 0.0f));
            PV3 ww = pq_rot(qw, pv(0.0f, 0.0f, 1.0f));
            w[3] = u.x; w[4] = u.y; w[5] = u.z;
            w[6] = v.x; w[7] = v.y; w[8] = v.z;
            w[9] = ww.x; w[10] = ww.y; w[11] = ww.z;
            w[12] = s[11]; w[13] = s[12]; w[14] = s[13];
        } else {
            PV3 ax = pq_rot(qw, pv(0.0f, 0.0f, 1.0f));
            w[3] = ax.x; w[4] = ax.y; w[5] = ax.z;
            w[12] = s[11];
            w[15] = s[10];
        }
    } else {
        PV3 pb;
        float qb[4];
        pbr_load_pose(bx, (long long)b * sbs + (long long)ib * sds, scs, pb, qb);
        PV3 p0 = pa + pq_rot(qa, pload3(s + 4));
        PV3 p1 = pb + pq_rot(qb, pload3(s + 7));
        PV3 e = p1 - p0;
        float len = plen(e);
        PV3 u = (len > 1e-9f) ? (e * (1.0f / len)) : pv(1.0f, 0.0f, 0.0f);
        PV3 side = pq_rot(qa, pload3(s + 14));
        side = side - u * pdot(side, u);
        if (plen(side) < 1e-6f) {
            PV3 alt = (fabsf(u.z) < 0.9f) ? pv(0.0f, 0.0f, 1.0f) : pv(1.0f, 0.0f, 0.0f);
            side = pcross(alt, u);
        }
        PV3 v = pnorm(side);
        PV3 ww = pcross(u, v);
        PV3 c = (p0 + p1) * 0.5f;
        w[0] = c.x; w[1] = c.y; w[2] = c.z;
        w[3] = u.x; w[4] = u.y; w[5] = u.z;
        w[6] = v.x; w[7] = v.y; w[8] = v.z;
        w[9] = ww.x; w[10] = ww.y; w[11] = ww.z;
        w[12] = 0.5f * len * 1.04f + 1e-5f;
        w[13] = s[11];
        w[14] = s[12];
    }
}

extern "C" __global__ void pbr_bound_kernel(
    PbrParams P, const float* __restrict__ ps, const float* __restrict__ pw, float* __restrict__ bs
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= P.B) return;
    float mn[3] = {1e30f, 1e30f, 1e30f};
    float mx[3] = {-1e30f, -1e30f, -1e30f};
    for (int pass = 0; pass < 2; ++pass) {
        float cx = 0.5f * (mn[0] + mx[0]), cy = 0.5f * (mn[1] + mx[1]), cz = 0.5f * (mn[2] + mx[2]);
        float rmax = 0.0f;
        for (int p = 0; p < P.P; ++p) {
            const float* w = pw + ((size_t)b * P.P + p) * 16;
            int type = (int)ps[p * 28];
            PV3 c;
            float rr;
            if (type == 0) { c = pload3(w); rr = w[15]; }
            else if (type == 1) {
                PV3 a = pload3(w), bb = pload3(w + 3);
                c = (a + bb) * 0.5f;
                rr = 0.5f * plen(bb - a) + w[15];
            } else if (type == 3) {
                c = pload3(w);
                rr = sqrtf(w[12] * w[12] + w[15] * w[15]);
            } else {
                c = pload3(w);
                rr = sqrtf(w[12] * w[12] + w[13] * w[13] + w[14] * w[14]);
            }
            if (pass == 0) {
                mn[0] = fminf(mn[0], c.x - rr); mx[0] = fmaxf(mx[0], c.x + rr);
                mn[1] = fminf(mn[1], c.y - rr); mx[1] = fmaxf(mx[1], c.y + rr);
                mn[2] = fminf(mn[2], c.z - rr); mx[2] = fmaxf(mx[2], c.z + rr);
            } else {
                float dd = plen(c - pv(cx, cy, cz)) + rr;
                rmax = fmaxf(rmax, dd);
            }
        }
        if (pass == 1) {
            if (!isfinite(rmax) || !isfinite(cx) || !isfinite(cy) || !isfinite(cz)) { cx = 0.0f; cy = 0.0f; cz = 0.0f; rmax = 1e6f; }
            bs[b * 4 + 0] = cx; bs[b * 4 + 1] = cy; bs[b * 4 + 2] = cz; bs[b * 4 + 3] = rmax * 1.002f + 1e-4f;
        }
    }
}

extern "C" __global__ void pbr_mesh_xform_kernel(
    PbrParams P,
    int D, long long sbs, long long sds, long long scs, const float* __restrict__ bx,
    int M, long long obs_b, long long obs_m, long long obs_c, const float* __restrict__ ox,
    const float* __restrict__ ms, float* __restrict__ mw
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.B * P.Pm) return;
    int b = idx / P.Pm;
    int m = idx - b * P.Pm;
    const float* s = ms + m * 32;
    float* w = mw + (size_t)idx * 16;
    int owner_kind = (int)s[0];
    int owner_id = (int)s[1];

    PV3 lp = pload3(s + 4);
    float lq[4] = {s[7], s[8], s[9], s[10]};
    pq_normalize(lq);

    PV3 pw = lp;
    float qw[4] = {lq[0], lq[1], lq[2], lq[3]};
    if (owner_kind == 0 && bx != nullptr) {
        PV3 pa;
        float qa[4];
        pbr_load_pose(bx, (long long)b * sbs + (long long)owner_id * sds, scs, pa, qa);
        pw = pa + pq_rot(qa, lp);
        pq_mul(qa, lq, qw);
        pq_normalize(qw);
    } else if (owner_kind == 1 && ox != nullptr) {
        PV3 pa;
        float qa[4];
        pbr_load_pose(ox, (long long)b * obs_b + (long long)owner_id * obs_m, obs_c, pa, qa);
        pw = pa + pq_rot(qa, lp);
        pq_mul(qa, lq, qw);
        pq_normalize(qw);
    }

    float sx = fmaxf(fabsf(s[11]), 1e-5f);
    float sy = fmaxf(fabsf(s[12]), 1e-5f);
    float sz = fmaxf(fabsf(s[13]), 1e-5f);
    PV3 sc_v = pv(sx, sy, sz);
    PV3 lbc = pload3(s + 14);
    float lbr = s[17];
    PV3 wbc = pw + pq_rot(qw, lbc * sc_v);
    float smax = fmaxf(sx, fmaxf(sy, sz));

    w[0] = pw.x; w[1] = pw.y; w[2] = pw.z;
    w[3] = qw[0]; w[4] = qw[1]; w[5] = qw[2]; w[6] = qw[3];
    w[7] = 1.0f / sx; w[8] = 1.0f / sy; w[9] = 1.0f / sz;
    w[10] = wbc.x; w[11] = wbc.y; w[12] = wbc.z;
    w[13] = lbr * smax * 1.005f + 1e-4f;
    w[14] = 0.0f; w[15] = 0.0f;
}

extern "C" __global__ void pbr_mesh_bound_kernel(
    PbrParams P, const float* __restrict__ mw, float* __restrict__ mbs
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= P.B) return;
    float mn[3] = {1e30f, 1e30f, 1e30f};
    float mx[3] = {-1e30f, -1e30f, -1e30f};
    for (int pass = 0; pass < 2; ++pass) {
        float cx = 0.5f * (mn[0] + mx[0]), cy = 0.5f * (mn[1] + mx[1]), cz = 0.5f * (mn[2] + mx[2]);
        float rmax = 0.0f;
        for (int m = 0; m < P.Pm; ++m) {
            const float* w = mw + ((size_t)b * P.Pm + m) * 16;
            PV3 c = pv(w[10], w[11], w[12]);
            float rr = w[13];
            if (pass == 0) {
                mn[0] = fminf(mn[0], c.x - rr); mx[0] = fmaxf(mx[0], c.x + rr);
                mn[1] = fminf(mn[1], c.y - rr); mx[1] = fmaxf(mx[1], c.y + rr);
                mn[2] = fminf(mn[2], c.z - rr); mx[2] = fmaxf(mx[2], c.z + rr);
            } else {
                float dd = plen(c - pv(cx, cy, cz)) + rr;
                rmax = fmaxf(rmax, dd);
            }
        }
        if (pass == 1) {
            if (!isfinite(rmax) || !isfinite(cx) || !isfinite(cy) || !isfinite(cz)) { cx = 0.0f; cy = 0.0f; cz = 0.0f; rmax = 1e6f; }
            mbs[b * 4 + 0] = cx; mbs[b * 4 + 1] = cy; mbs[b * 4 + 2] = cz; mbs[b * 4 + 3] = rmax * 1.002f + 1e-4f;
        }
    }
}

extern "C" __global__ void pbr_prim_chunk_bounds_kernel(
    PbrParams P, int n_chunks, const float* __restrict__ ps, const float* __restrict__ pw,
    float* __restrict__ chunk_aabb
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.B * n_chunks) return;
    int b = idx / n_chunks;
    int c = idx - b * n_chunks;
    int p0 = c * 8;
    int p1 = (p0 + 8 < P.P) ? (p0 + 8) : P.P;
    float mn0 = 1e30f, mn1 = 1e30f, mn2 = 1e30f;
    float mx0 = -1e30f, mx1 = -1e30f, mx2 = -1e30f;
    for (int p = p0; p < p1; ++p) {
        const float* w = pw + ((size_t)b * P.P + p) * 16;
        int type = (int)ps[p * 28];
        PV3 ctr;
        float rr;
        if (type == 0) { ctr = pload3(w); rr = w[15]; }
        else if (type == 1) {
            PV3 a = pload3(w), bb = pload3(w + 3);
            ctr = (a + bb) * 0.5f;
            rr = 0.5f * plen(bb - a) + w[15];
        } else if (type == 3) {
            ctr = pload3(w);
            rr = sqrtf(w[12] * w[12] + w[15] * w[15]);
        } else {
            ctr = pload3(w);
            rr = sqrtf(w[12] * w[12] + w[13] * w[13] + w[14] * w[14]);
        }
        mn0 = fminf(mn0, ctr.x - rr); mx0 = fmaxf(mx0, ctr.x + rr);
        mn1 = fminf(mn1, ctr.y - rr); mx1 = fmaxf(mx1, ctr.y + rr);
        mn2 = fminf(mn2, ctr.z - rr); mx2 = fmaxf(mx2, ctr.z + rr);
    }
    if (!isfinite(mn0) || !isfinite(mx0) || !isfinite(mn1) || !isfinite(mx1) || !isfinite(mn2) || !isfinite(mx2)) {
        mn0 = mn1 = mn2 = -1e6f; mx0 = mx1 = mx2 = 1e6f;
    }
    float* out = chunk_aabb + (size_t)idx * 6;
    out[0] = mn0 - 1e-4f; out[1] = mn1 - 1e-4f; out[2] = mn2 - 1e-4f;
    out[3] = mx0 + 1e-4f; out[4] = mx1 + 1e-4f; out[5] = mx2 + 1e-4f;
}

extern "C" __global__ void pbr_mesh_chunk_bounds_kernel(
    PbrParams P, int n_chunks, const float* __restrict__ mw, float* __restrict__ chunk_aabb
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.B * n_chunks) return;
    int b = idx / n_chunks;
    int c = idx - b * n_chunks;
    int m0 = c * 8;
    int m1 = (m0 + 8 < P.Pm) ? (m0 + 8) : P.Pm;
    float mn0 = 1e30f, mn1 = 1e30f, mn2 = 1e30f;
    float mx0 = -1e30f, mx1 = -1e30f, mx2 = -1e30f;
    for (int m = m0; m < m1; ++m) {
        const float* w = mw + ((size_t)b * P.Pm + m) * 16;
        PV3 ctr = pv(w[10], w[11], w[12]);
        float rr = w[13];
        mn0 = fminf(mn0, ctr.x - rr); mx0 = fmaxf(mx0, ctr.x + rr);
        mn1 = fminf(mn1, ctr.y - rr); mx1 = fmaxf(mx1, ctr.y + rr);
        mn2 = fminf(mn2, ctr.z - rr); mx2 = fmaxf(mx2, ctr.z + rr);
    }
    if (!isfinite(mn0) || !isfinite(mx0) || !isfinite(mn1) || !isfinite(mx1) || !isfinite(mn2) || !isfinite(mx2)) {
        mn0 = mn1 = mn2 = -1e6f; mx0 = mx1 = mx2 = 1e6f;
    }
    float* out = chunk_aabb + (size_t)idx * 6;
    out[0] = mn0 - 1e-4f; out[1] = mn1 - 1e-4f; out[2] = mn2 - 1e-4f;
    out[3] = mx0 + 1e-4f; out[4] = mx1 + 1e-4f; out[5] = mx2 + 1e-4f;
}

#if FG_HAS_DEFORM
extern "C" __global__ void pbr_deform_accum_nrm_kernel(
    PbrParams P,
    const float* __restrict__ verts,
    const int* __restrict__ faces,
    int* __restrict__ vnrm
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.B * P.def_F) return;
    int b = idx / P.def_F;
    int f = idx - b * P.def_F;
    int i0 = faces[f * 3 + 0], i1 = faces[f * 3 + 1], i2 = faces[f * 3 + 2];
    const float* vb = verts + (size_t)b * P.def_V * 3;
    PV3 v0 = pload3(vb + (size_t)i0 * 3);
    PV3 v1 = pload3(vb + (size_t)i1 * 3);
    PV3 v2 = pload3(vb + (size_t)i2 * 3);
    PV3 cr = pcross(v1 - v0, v2 - v0);
    float cl = plen(cr);
    if (cl <= 1e-18f) return;
    float s = 131072.0f / cl;
    int nx = (int)lrintf(cr.x * s);
    int ny = (int)lrintf(cr.y * s);
    int nz = (int)lrintf(cr.z * s);
    int* nb = vnrm + (size_t)b * P.def_V * 3;
    atomicAdd(&nb[(size_t)i0 * 3 + 0], nx); atomicAdd(&nb[(size_t)i0 * 3 + 1], ny); atomicAdd(&nb[(size_t)i0 * 3 + 2], nz);
    atomicAdd(&nb[(size_t)i1 * 3 + 0], nx); atomicAdd(&nb[(size_t)i1 * 3 + 1], ny); atomicAdd(&nb[(size_t)i1 * 3 + 2], nz);
    atomicAdd(&nb[(size_t)i2 * 3 + 0], nx); atomicAdd(&nb[(size_t)i2 * 3 + 1], ny); atomicAdd(&nb[(size_t)i2 * 3 + 2], nz);
}

extern "C" __global__ void pbr_deform_pack_kernel(
    PbrParams P,
    const float* __restrict__ verts,
    const int* __restrict__ faces,
    const int* __restrict__ vnrm,
    const float* __restrict__ uvs,
    int has_uv,
    float* __restrict__ def_tris
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.B * P.def_F) return;
    int b = idx / P.def_F;
    int f = idx - b * P.def_F;
    int i0 = faces[f * 3 + 0], i1 = faces[f * 3 + 1], i2 = faces[f * 3 + 2];
    const float* vb = verts + (size_t)b * P.def_V * 3;
    const int* nb = vnrm + (size_t)b * P.def_V * 3;
    PV3 v0 = pload3(vb + (size_t)i0 * 3);
    PV3 v1 = pload3(vb + (size_t)i1 * 3);
    PV3 v2 = pload3(vb + (size_t)i2 * 3);
    PV3 e1 = v1 - v0, e2 = v2 - v0;
    PV3 fn = pnorm(pcross(e1, e2));
    PV3 n0 = pv((float)nb[(size_t)i0 * 3 + 0], (float)nb[(size_t)i0 * 3 + 1], (float)nb[(size_t)i0 * 3 + 2]);
    PV3 n1 = pv((float)nb[(size_t)i1 * 3 + 0], (float)nb[(size_t)i1 * 3 + 1], (float)nb[(size_t)i1 * 3 + 2]);
    PV3 n2 = pv((float)nb[(size_t)i2 * 3 + 0], (float)nb[(size_t)i2 * 3 + 1], (float)nb[(size_t)i2 * 3 + 2]);
    n0 = (plen(n0) > 1.0f) ? pnorm(n0) : fn;
    n1 = (plen(n1) > 1.0f) ? pnorm(n1) : fn;
    n2 = (plen(n2) > 1.0f) ? pnorm(n2) : fn;
    float* out = def_tris + (size_t)idx * 24;
    out[0] = v0.x; out[1] = v0.y; out[2] = v0.z;
    out[3] = e1.x; out[4] = e1.y; out[5] = e1.z;
    out[6] = e2.x; out[7] = e2.y; out[8] = e2.z;
    out[9] = n0.x; out[10] = n0.y; out[11] = n0.z;
    out[12] = n1.x; out[13] = n1.y; out[14] = n1.z;
    out[15] = n2.x; out[16] = n2.y; out[17] = n2.z;
    if (has_uv != 0 && uvs != nullptr) {
        out[18] = uvs[i0 * 2 + 0]; out[19] = uvs[i0 * 2 + 1];
        out[20] = uvs[i1 * 2 + 0]; out[21] = uvs[i1 * 2 + 1];
        out[22] = uvs[i2 * 2 + 0]; out[23] = uvs[i2 * 2 + 1];
    } else {
        out[18] = 0.0f; out[19] = 0.0f; out[20] = 1.0f; out[21] = 0.0f; out[22] = 0.0f; out[23] = 1.0f;
    }
}

extern "C" __global__ void pbr_deform_chunk_bounds_kernel(
    PbrParams P,
    const float* __restrict__ def_tris,
    float* __restrict__ chunk_aabb
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.B * P.def_chunks) return;
    int b = idx / P.def_chunks;
    int c = idx - b * P.def_chunks;
    int f0 = c * 16;
    int f1 = (f0 + 16 < P.def_F) ? (f0 + 16) : P.def_F;
    float mn0 = 1e30f, mn1 = 1e30f, mn2 = 1e30f;
    float mx0 = -1e30f, mx1 = -1e30f, mx2 = -1e30f;
    for (int f = f0; f < f1; ++f) {
        const float* tr = def_tris + ((size_t)b * P.def_F + f) * 24;
        float x0 = tr[0], y0 = tr[1], z0 = tr[2];
        float x1 = x0 + tr[3], y1 = y0 + tr[4], z1 = z0 + tr[5];
        float x2 = x0 + tr[6], y2 = y0 + tr[7], z2 = z0 + tr[8];
        mn0 = fminf(mn0, fminf(x0, fminf(x1, x2)));
        mn1 = fminf(mn1, fminf(y0, fminf(y1, y2)));
        mn2 = fminf(mn2, fminf(z0, fminf(z1, z2)));
        mx0 = fmaxf(mx0, fmaxf(x0, fmaxf(x1, x2)));
        mx1 = fmaxf(mx1, fmaxf(y0, fmaxf(y1, y2)));
        mx2 = fmaxf(mx2, fmaxf(z0, fmaxf(z1, z2)));
    }
    float* out = chunk_aabb + (size_t)idx * 6;
    out[0] = mn0 - 1e-4f; out[1] = mn1 - 1e-4f; out[2] = mn2 - 1e-4f;
    out[3] = mx0 + 1e-4f; out[4] = mx1 + 1e-4f; out[5] = mx2 + 1e-4f;
}

extern "C" __global__ void pbr_deform_mesh_bounds_kernel(
    PbrParams P,
    const float* __restrict__ chunk_aabb,
    float* __restrict__ mesh_aabb
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= P.B) return;
    float mn0 = 1e30f, mn1 = 1e30f, mn2 = 1e30f;
    float mx0 = -1e30f, mx1 = -1e30f, mx2 = -1e30f;
    for (int c = 0; c < P.def_chunks; ++c) {
        const float* ca = chunk_aabb + ((size_t)b * P.def_chunks + c) * 6;
        mn0 = fminf(mn0, ca[0]); mn1 = fminf(mn1, ca[1]); mn2 = fminf(mn2, ca[2]);
        mx0 = fmaxf(mx0, ca[3]); mx1 = fmaxf(mx1, ca[4]); mx2 = fmaxf(mx2, ca[5]);
    }
    float* out = mesh_aabb + (size_t)b * 6;
    out[0] = mn0; out[1] = mn1; out[2] = mn2;
    out[3] = mx0; out[4] = mx1; out[5] = mx2;
}
#endif

#if FG_HAS_PARTICLES
extern "C" __global__ void pbr_particle_bin_kernel(
    PbrParams P,
    const float* __restrict__ pt_pos,
    int* __restrict__ cell_cnt,
    int* __restrict__ cell_ids
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.B * P.pt_N) return;
    int b = idx / P.pt_N;
    int p = idx - b * P.pt_N;
    const float* pp = pt_pos + (size_t)idx * 3;
    float px = pp[0], py = pp[1], pz = pp[2];
    if (!isfinite(px) || !isfinite(py) || !isfinite(pz)) return;
    float r = P.pt_rad;
    float inv_dx = (float)P.pt_gx / fmaxf(P.pt_max_x - P.pt_min_x, 1e-5f);
    float inv_dy = (float)P.pt_gy / fmaxf(P.pt_max_y - P.pt_min_y, 1e-5f);
    float inv_dz = (float)P.pt_gz / fmaxf(P.pt_max_z - P.pt_min_z, 1e-5f);
    int x0 = (int)floorf((px - r - P.pt_min_x) * inv_dx);
    int x1 = (int)floorf((px + r - P.pt_min_x) * inv_dx);
    int y0 = (int)floorf((py - r - P.pt_min_y) * inv_dy);
    int y1 = (int)floorf((py + r - P.pt_min_y) * inv_dy);
    int z0 = (int)floorf((pz - r - P.pt_min_z) * inv_dz);
    int z1 = (int)floorf((pz + r - P.pt_min_z) * inv_dz);
    if (x1 < 0 || x0 >= P.pt_gx || y1 < 0 || y0 >= P.pt_gy || z1 < 0 || z0 >= P.pt_gz) return;
    x0 = max(x0, 0); x1 = min(x1, P.pt_gx - 1);
    y0 = max(y0, 0); y1 = min(y1, P.pt_gy - 1);
    z0 = max(z0, 0); z1 = min(z1, P.pt_gz - 1);
    size_t n_cells = (size_t)P.pt_gx * (size_t)P.pt_gy * (size_t)P.pt_gz;
    int* cnt_b = cell_cnt + (size_t)b * n_cells;
    int* ids_b = cell_ids + (size_t)b * n_cells * (size_t)P.pt_max_cell;
    for (int iz = z0; iz <= z1; ++iz) {
        for (int iy = y0; iy <= y1; ++iy) {
            for (int ix = x0; ix <= x1; ++ix) {
                int cid = (iz * P.pt_gy + iy) * P.pt_gx + ix;
                int slot = atomicAdd(&cnt_b[cid], 1);
                if (slot < P.pt_max_cell) {
                    ids_b[(size_t)cid * P.pt_max_cell + slot] = p;
                }
            }
        }
    }
}
#endif

extern "C" __global__ void pbr_render_kernel(
    PbrParams P,
    const float* __restrict__ cam, const float* __restrict__ env,
    const float* __restrict__ ps, const float* __restrict__ pw, const float* __restrict__ bs,
    const float* __restrict__ prim_chunk_aabb,
    const float* __restrict__ ops, const float* __restrict__ opw, const float* __restrict__ obs,
    const float* __restrict__ oprim_chunk_aabb,
    const float* __restrict__ ms, const float* __restrict__ mw, const float* __restrict__ mbs,
    const float* __restrict__ mesh_chunk_aabb,
    const int4* __restrict__ mbvh_nodes, const int4* __restrict__ mbvh_tris, const float* __restrict__ mbvh_attr,
    const float* __restrict__ tex_ar, const float* __restrict__ tex_nm,
    const float* __restrict__ hdri_spec, const float* __restrict__ hdri_irr,
    const float* __restrict__ sdf_buf, const int4* __restrict__ bvh_nodes, const int4* __restrict__ bvh_tris,
    const unsigned int* __restrict__ noise_seed, const float* __restrict__ light_gain,
    const float* __restrict__ obj_albedo,
    const float* __restrict__ def_tris, const float* __restrict__ def_chunk_aabb,
    const float* __restrict__ def_aabb, const float* __restrict__ def_mat,
    const float* __restrict__ pt_pos, const int* __restrict__ pt_cell_cnt,
    const int* __restrict__ pt_cell_ids, const float* __restrict__ pt_mat,
    float* __restrict__ out_rgb, float* __restrict__ out_depth, float* __restrict__ out_nrm,
    int* __restrict__ out_seg
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = P.H * P.W;
    if (idx >= P.B * HW) return;
    int b = idx / HW;
    int rem = idx - b * HW;
    int py = rem / P.W;
    int px = rem - py * P.W;

    PbrScene sc;
    sc.pw = (P.P > 0 && pw != nullptr) ? (pw + (size_t)b * P.P * 16) : nullptr;
    sc.ps = ps;
    sc.P = P.P;
    sc.has_robot = (P.P > 0 && pw != nullptr) ? 1 : 0;
    sc.bs_x = (P.P > 0 && bs != nullptr) ? bs[b * 4 + 0] : 0.0f;
    sc.bs_y = (P.P > 0 && bs != nullptr) ? bs[b * 4 + 1] : 0.0f;
    sc.bs_z = (P.P > 0 && bs != nullptr) ? bs[b * 4 + 2] : 0.0f;
    sc.bs_r = (P.P > 0 && bs != nullptr) ? bs[b * 4 + 3] : 0.0f;
    sc.prim_chunk_aabb = (P.prim_chunks > 0 && prim_chunk_aabb != nullptr)
        ? (prim_chunk_aabb + (size_t)b * P.prim_chunks * 6) : nullptr;
    sc.prim_chunks = P.prim_chunks;
    sc.opw = (P.Po > 0 && opw != nullptr) ? (opw + (size_t)b * P.Po * 16) : nullptr;
    sc.ops = ops;
    sc.Po = P.Po;
    sc.has_obj = (P.Po > 0 && opw != nullptr) ? 1 : 0;
    sc.obs_x = (P.Po > 0 && obs != nullptr) ? obs[b * 4 + 0] : 0.0f;
    sc.obs_y = (P.Po > 0 && obs != nullptr) ? obs[b * 4 + 1] : 0.0f;
    sc.obs_z = (P.Po > 0 && obs != nullptr) ? obs[b * 4 + 2] : 0.0f;
    sc.obs_r = (P.Po > 0 && obs != nullptr) ? obs[b * 4 + 3] : 0.0f;
    sc.oprim_chunk_aabb = (P.oprim_chunks > 0 && oprim_chunk_aabb != nullptr)
        ? (oprim_chunk_aabb + (size_t)b * P.oprim_chunks * 6) : nullptr;
    sc.oprim_chunks = P.oprim_chunks;
    sc.mw = (P.Pm > 0 && mw != nullptr) ? (mw + (size_t)b * P.Pm * 16) : nullptr;
    sc.ms = ms;
    sc.Pm = P.Pm;
    sc.has_mesh_inst = (P.Pm > 0 && mw != nullptr) ? 1 : 0;
    sc.mbs_x = (P.Pm > 0 && mbs != nullptr) ? mbs[b * 4 + 0] : 0.0f;
    sc.mbs_y = (P.Pm > 0 && mbs != nullptr) ? mbs[b * 4 + 1] : 0.0f;
    sc.mbs_z = (P.Pm > 0 && mbs != nullptr) ? mbs[b * 4 + 2] : 0.0f;
    sc.mbs_r = (P.Pm > 0 && mbs != nullptr) ? mbs[b * 4 + 3] : 0.0f;
    sc.mesh_chunk_aabb = (P.mesh_chunks > 0 && mesh_chunk_aabb != nullptr)
        ? (mesh_chunk_aabb + (size_t)b * P.mesh_chunks * 6) : nullptr;
    sc.mesh_chunks = P.mesh_chunks;
    sc.mbvh_nodes = mbvh_nodes;
    sc.mbvh_tris = mbvh_tris;
    sc.mbvh_attr = mbvh_attr;
    sc.tex_ar = tex_ar;
    sc.tex_nm = tex_nm;
    sc.n_tex = P.n_tex;
    sc.tex_size = P.tex_size;
    sc.hdri_spec = hdri_spec;
    sc.hdri_irr = hdri_irr;
    sc.has_hdri = P.has_hdri;
    sc.hdri_w = P.hdri_w;
    sc.hdri_h = P.hdri_h;
    sc.irr_w = P.irr_w;
    sc.irr_h = P.irr_h;
    sc.hdri_intensity = P.hdri_intensity;
    if (P.has_light_gain != 0 && light_gain != nullptr) {
        sc.lg_r = light_gain[b * 4 + 0];
        sc.lg_g = light_gain[b * 4 + 1];
        sc.lg_b = light_gain[b * 4 + 2];
        sc.lg_exp = light_gain[b * 4 + 3];
    } else {
        sc.lg_r = 1.0f; sc.lg_g = 1.0f; sc.lg_b = 1.0f; sc.lg_exp = 1.0f;
    }
    sc.obj_albedo = (P.has_obj_albedo != 0 && obj_albedo != nullptr && P.Po > 0)
        ? (obj_albedo + (size_t)b * P.Po * 3) : nullptr;
    sc.sdf_buf = sdf_buf;
    sc.bvh_nodes = bvh_nodes;
    sc.bvh_tris = bvh_tris;
    sc.sdf_steps = P.sdf_steps;
    sc.sdf_eps = P.sdf_eps;
    sc.bvh_two_sided = P.bvh_two_sided;
#if FG_HAS_DEFORM
    sc.def_tris = (P.def_F > 0 && def_tris != nullptr) ? (def_tris + (size_t)b * P.def_F * 24) : nullptr;
    sc.def_chunk_aabb = (P.def_chunks > 0 && def_chunk_aabb != nullptr) ? (def_chunk_aabb + (size_t)b * P.def_chunks * 6) : nullptr;
    sc.def_aabb = (def_aabb != nullptr) ? (def_aabb + (size_t)b * 6) : nullptr;
    sc.def_mat = def_mat;
    sc.def_F = P.def_F;
    sc.def_chunks = P.def_chunks;
    sc.def_two_sided = P.def_two_sided;
    sc.def_seg = P.def_seg;
#endif
#if FG_HAS_PARTICLES
    size_t pt_cells = (size_t)P.pt_gx * (size_t)P.pt_gy * (size_t)P.pt_gz;
    sc.pt_pos = (P.pt_N > 0 && pt_pos != nullptr) ? (pt_pos + (size_t)b * P.pt_N * 3) : nullptr;
    sc.pt_cell_cnt = (pt_cells > 0 && pt_cell_cnt != nullptr) ? (pt_cell_cnt + (size_t)b * pt_cells) : nullptr;
    sc.pt_cell_ids = (pt_cells > 0 && pt_cell_ids != nullptr) ? (pt_cell_ids + (size_t)b * pt_cells * (size_t)P.pt_max_cell) : nullptr;
    sc.pt_mat = pt_mat;
    sc.pt_N = P.pt_N;
    sc.pt_gx = P.pt_gx; sc.pt_gy = P.pt_gy; sc.pt_gz = P.pt_gz;
    sc.pt_max_cell = P.pt_max_cell;
    sc.pt_seg = P.pt_seg;
    sc.pt_rad = P.pt_rad;
    sc.pt_jitter = P.pt_jitter;
    sc.pt_min_x = P.pt_min_x; sc.pt_min_y = P.pt_min_y; sc.pt_min_z = P.pt_min_z;
    sc.pt_max_x = P.pt_max_x; sc.pt_max_y = P.pt_max_y; sc.pt_max_z = P.pt_max_z;
#endif

    const float* cp = cam + b * 7;
    PV3 o = pload3(cp);
    float q[4] = {cp[3], cp[4], cp[5], cp[6]};
    pq_normalize(q);

    float rx = pbr_ign((float)px, (float)py);
    float ry = pbr_ign((float)px + 5.588238f, (float)py + 11.37f);

    float cos0;
    PV3 d0 = pbr_cam_dir(P, q, (float)px + 0.5f, (float)py + 0.5f, cos0);
    PbrHit h0;
    pbr_trace(sc, o, d0, P.min_depth, P.slant_max, h0);
    float depth_pl = h0.t * cos0;
    bool valid = (h0.kind != 0) && (depth_pl >= P.min_depth) && (depth_pl <= P.max_depth);

    float depth_out = valid ? depth_pl : P.max_depth;
    out_nrm[idx * 3 + 0] = valid ? h0.nx : 0.0f;
    out_nrm[idx * 3 + 1] = valid ? h0.ny : 0.0f;
    out_nrm[idx * 3 + 2] = valid ? h0.nz : 0.0f;
    out_seg[idx] = valid ? h0.seg : -1;

    PV3 acc = pv(0.0f, 0.0f, 0.0f);
    int ss = P.ss < 1 ? 1 : P.ss;
    if (ss == 1) {
        acc = pbr_shade(sc, P, env, o, d0, h0, rx, ry);
    } else {
        for (int j = 0; j < ss; ++j) {
            for (int i = 0; i < ss; ++i) {
                float ox = ((float)i + 0.5f) / (float)ss - 0.5f;
                float oy = ((float)j + 0.5f) / (float)ss - 0.5f;
                float cs;
                PV3 d = pbr_cam_dir(P, q, (float)px + 0.5f + ox, (float)py + 0.5f + oy, cs);
                PbrHit h;
                pbr_trace(sc, o, d, P.min_depth, P.slant_max, h);
                float rxi = pfract(rx + 0.37f * (float)(i + ss * j));
                float ryi = pfract(ry + 0.61f * (float)(i + ss * j));
                acc = acc + pbr_shade(sc, P, env, o, d, h, rxi, ryi);
            }
        }
        acc = acc * (1.0f / (float)(ss * ss));
    }

    float sr = pbr_srgb1(acc.x);
    float sg = pbr_srgb1(acc.y);
    float sb = pbr_srgb1(acc.z);

#if FG_HAS_NOISE
    if (P.noise_on != 0) {
        unsigned int seed0 = (noise_seed != nullptr) ? noise_seed[0] : 0u;
        unsigned int rng = seed0 * 1664525u + (unsigned int)idx * 1013904223u + (unsigned int)b * 374761393u + 13u;
        pbr_pcg_next(rng);
        if (valid) {
            PV3 gn = pv(h0.gnx, h0.gny, h0.gnz);
            float abs_cos = fabsf(pdot(gn, d0));
            bool dropped = false;
            if (abs_cos < P.grazing_cos && P.grazing_prob > 0.0f) {
                float p_drop = P.grazing_prob * (1.0f - abs_cos / fmaxf(P.grazing_cos, 1e-4f));
                if (pbr_pcg_f(rng) < p_drop) {
                    depth_out = P.dropout_val;
                    dropped = true;
                }
            }
            if (!dropped && P.rand_drop_prob > 0.0f && pbr_pcg_f(rng) < P.rand_drop_prob) {
                depth_out = P.dropout_val;
                dropped = true;
            }
            if (!dropped) {
                float sigma_z = P.depth_noise_base + P.depth_noise_quad * depth_pl * depth_pl;
                float nz = depth_pl + pbr_pcg_gauss(rng) * sigma_z;
                depth_out = fminf(fmaxf(nz, P.min_depth), P.max_depth);
            }
        }
        if (P.rgb_shot_noise > 0.0f || P.rgb_read_noise > 0.0f) {
            float sr_std = sqrtf(fmaxf(sr, 0.01f)) * P.rgb_shot_noise + P.rgb_read_noise;
            float sg_std = sqrtf(fmaxf(sg, 0.01f)) * P.rgb_shot_noise + P.rgb_read_noise;
            float sb_std = sqrtf(fmaxf(sb, 0.01f)) * P.rgb_shot_noise + P.rgb_read_noise;
            sr = psat(sr + pbr_pcg_gauss(rng) * sr_std);
            sg = psat(sg + pbr_pcg_gauss(rng) * sg_std);
            sb = psat(sb + pbr_pcg_gauss(rng) * sb_std);
        }
    }
#endif

    out_depth[idx] = depth_out;
    out_rgb[idx * 3 + 0] = sr;
    out_rgb[idx * 3 + 1] = sg;
    out_rgb[idx * 3 + 2] = sb;
}
"""


class _PbrParams(ctypes.Structure):
    _fields_ = [
        ('B', ctypes.c_int), ('H', ctypes.c_int), ('W', ctypes.c_int), ('P', ctypes.c_int),
        ('ss', ctypes.c_int), ('n_shadow', ctypes.c_int), ('n_ao', ctypes.c_int), ('conv', ctypes.c_int),
        ('sdf_steps', ctypes.c_int), ('bvh_two_sided', ctypes.c_int), ('shadows_on', ctypes.c_int),
        ('Po', ctypes.c_int),
        ('Pm', ctypes.c_int), ('n_tex', ctypes.c_int), ('tex_size', ctypes.c_int), ('has_hdri', ctypes.c_int),
        ('hdri_w', ctypes.c_int), ('hdri_h', ctypes.c_int), ('irr_w', ctypes.c_int), ('irr_h', ctypes.c_int),
        ('indirect_bounces', ctypes.c_int), ('gi_samples', ctypes.c_int), ('noise_on', ctypes.c_int),
        ('has_light_gain', ctypes.c_int),
        ('has_obj_albedo', ctypes.c_int), ('def_V', ctypes.c_int), ('def_F', ctypes.c_int), ('def_chunks', ctypes.c_int),
        ('def_two_sided', ctypes.c_int), ('def_seg', ctypes.c_int), ('pt_N', ctypes.c_int), ('pt_gx', ctypes.c_int),
        ('pt_gy', ctypes.c_int), ('pt_gz', ctypes.c_int), ('pt_max_cell', ctypes.c_int), ('pt_seg', ctypes.c_int),
        ('prim_chunks', ctypes.c_int), ('oprim_chunks', ctypes.c_int), ('mesh_chunks', ctypes.c_int), ('pad_i1', ctypes.c_int),
        ('fx', ctypes.c_float), ('fy', ctypes.c_float), ('cx', ctypes.c_float), ('cy', ctypes.c_float),
        ('min_depth', ctypes.c_float), ('max_depth', ctypes.c_float), ('slant_max', ctypes.c_float),
        ('ao_radius', ctypes.c_float),
        ('sdf_eps', ctypes.c_float), ('hdri_intensity', ctypes.c_float), ('gi_intensity', ctypes.c_float),
        ('depth_noise_base', ctypes.c_float),
        ('depth_noise_quad', ctypes.c_float), ('grazing_cos', ctypes.c_float), ('grazing_prob', ctypes.c_float),
        ('rand_drop_prob', ctypes.c_float),
        ('dropout_val', ctypes.c_float), ('rgb_shot_noise', ctypes.c_float), ('rgb_read_noise', ctypes.c_float),
        ('pt_rad', ctypes.c_float),
        ('pt_jitter', ctypes.c_float), ('pt_min_x', ctypes.c_float), ('pt_min_y', ctypes.c_float),
        ('pt_min_z', ctypes.c_float),
        ('pt_max_x', ctypes.c_float), ('pt_max_y', ctypes.c_float), ('pt_max_z', ctypes.c_float),
        ('pad_f1', ctypes.c_float),
    ]


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None or t.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def _get_pbr_module(source: str, tag: str) -> NvrtcModule:
    key = f'{tag}_{hashlib.sha256(source.encode("utf-8")).hexdigest()[:14]}'
    mod = _PBR_MODULE_CACHE.get(key)
    if mod is None:
        mod = NvrtcModule(source, f'fg_pbr_{tag}', extra_opts=(), use_cache=True)
        _PBR_MODULE_CACHE[key] = mod
    return mod


# ---------------------------------------------------------------------------
# GpuPbrCamera
# ---------------------------------------------------------------------------
class GpuPbrCamera:
    """Batched native NVRTC PBR RGB-D camera over robot links, objects, instanced UV meshes, SDF terrain & BVH.

    ``render(body_x, cam_pose, *, obj_x=None, noise_seed=None, lighting_gain=None, obj_albedo=None)`` ->
    ``PbrRenderResult`` views of persistent output buffers (overwritten by the next call; clone to keep).
    Supports 2D ``TextureAtlas`` sampling, panoramic ``HdriEnvMap`` specular/diffuse IBL, 1+1 (2-bounce)
    indirect diffuse GI, per-link/object instanced ``MeshVisualSpec`` raytracing (zero per-frame BVH rebuilds),
    and realistic RealSense D435i sensor noise + grazing-edge dropout with zero host sync and full
    ``torch.cuda.CUDAGraph`` capturability.
    """

    BLOCK_THREADS: int = 64

    def __init__(
        self,
        cfg: PbrCameraCfg | None = None,
        visuals: Sequence[LinkVisualSpec] = (),
        *,
        object_visuals: Sequence[Any] = (),
        mesh_visuals: Sequence[MeshVisualSpec] = (),
        deformable_mesh: DeformableMeshSpec | None = None,
        particle_visual: ParticleCloudVisualSpec | None = None,
        gaussian_cloud: Any | None = None,
        gs_exclude_floor_seg0: bool = True,
        texture_atlas: TextureAtlas | None = None,
        hdri: HdriEnvMap | None = None,
        world: ComposableSDFWorld | None = None,
        mesh: GpuTriangleBVH | None = None,
        batch: int = 1,
        device: str | torch.device = 'cuda',
        obj_seg_id_base: int = 1000,
    ) -> None:
        if not is_pbr_renderer_available():
            raise RuntimeError('CUDA GPU + bundled NVRTC runtime required for GpuPbrCamera')
        self.cfg = cfg if cfg is not None else PbrCameraCfg()
        cfg = self.cfg
        if cfg.convention not in ('robotics', 'opencv', 'opengl'):
            raise ValueError(f'unsupported camera convention {cfg.convention!r}')
        self.uid: int = next(_NEXT_PBR_UID)
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        self.batch = int(batch)
        self.height = int(cfg.height)
        self.width = int(cfg.width)
        self.world = world
        self.mesh = mesh.to(self.device) if mesh is not None else None
        self.visuals: list[LinkVisualSpec] = list(visuals)
        self.object_visuals: list[ObjectVisualSpec] = build_object_visuals(
            object_visuals, seg_id_base=int(obj_seg_id_base),
        )
        self.mesh_visuals: list[MeshVisualSpec] = list(mesh_visuals)
        self.deformable_mesh: DeformableMeshSpec | None = deformable_mesh
        self.particle_visual: ParticleCloudVisualSpec | None = particle_visual
        self.gaussian_cloud: Any | None = gaussian_cloud
        self.gs_exclude_floor_seg0: bool = bool(gs_exclude_floor_seg0)
        self.texture_atlas: TextureAtlas | None = texture_atlas
        self.hdri: HdriEnvMap | None = hdri

        ps_np = _expand_visuals(self.visuals)
        self.n_prims: int = int(ps_np.shape[0])
        self.max_node_index: int = int(max(ps_np[:, 1].max(), ps_np[:, 2].max())) if self.n_prims else -1

        obj_link_specs = [ov.to_link_visual(seg_id_base=int(obj_seg_id_base)) for ov in self.object_visuals]
        ops_np = _expand_visuals(obj_link_specs)
        self.n_obj_prims: int = int(ops_np.shape[0])
        self.max_object_index: int = int(ops_np[:, 1].max()) if self.n_obj_prims else -1

        dev = self.device
        self._ps = torch.from_numpy(ps_np.reshape(-1)).to(dev) if self.n_prims else torch.zeros(1, device=dev)
        self._pw = torch.zeros(max(self.batch * self.n_prims, 1) * _PW_STRIDE, device=dev, dtype=torch.float32)
        self._bs = torch.zeros(self.batch * 4, device=dev, dtype=torch.float32)
        self._prim_chunks = (self.n_prims + 7) // 8 if self.n_prims > 16 else 0
        self._prim_chunk_aabb: torch.Tensor | None = (
            torch.zeros((self.batch, self._prim_chunks, 6), device=dev, dtype=torch.float32)
            if self._prim_chunks > 0 else None
        )
        self._ops = torch.from_numpy(ops_np.reshape(-1)).to(dev) if self.n_obj_prims else torch.zeros(1, device=dev)
        self._opw = torch.zeros(max(self.batch * self.n_obj_prims, 1) * _PW_STRIDE, device=dev, dtype=torch.float32)
        self._obs = torch.zeros(self.batch * 4, device=dev, dtype=torch.float32)
        self._oprim_chunks = (self.n_obj_prims + 7) // 8 if self.n_obj_prims > 16 else 0
        self._oprim_chunk_aabb: torch.Tensor | None = (
            torch.zeros((self.batch, self._oprim_chunks, 6), device=dev, dtype=torch.float32)
            if self._oprim_chunks > 0 else None
        )

        # Deduplicated instanced TriangleMeshAsset BVH bank (zero per-frame BVH rebuild!)
        self.n_mesh_inst: int = len(self.mesh_visuals)
        self._mesh_needs_body: bool = False
        self._mesh_max_body_idx: int = -1
        self._mesh_needs_obj: bool = False
        self._mesh_max_obj_idx: int = -1
        if self.n_mesh_inst > 0:
            unique_bank: dict[int, tuple[int, int, tuple[float, float, float], float]] = {}
            nodes_list: list[torch.Tensor] = []
            tris_list: list[torch.Tensor] = []
            attr_list: list[np.ndarray] = []
            cur_node_off = 0
            cur_tri_off = 0
            ms_rows: list[list[float]] = []
            kind_map = {'body': 0, 'object': 1, 'static': 2}
            for mv in self.mesh_visuals:
                if mv.owner_kind not in kind_map:
                    raise ValueError(f'MeshVisualSpec.owner_kind must be body/object/static, got {mv.owner_kind!r}')
                kc = kind_map[mv.owner_kind]
                if kc == 0:
                    self._mesh_needs_body = True
                    self._mesh_max_body_idx = max(self._mesh_max_body_idx, int(mv.owner_id))
                elif kc == 1:
                    self._mesh_needs_obj = True
                    self._mesh_max_obj_idx = max(self._mesh_max_obj_idx, int(mv.owner_id))
                muid = mv.mesh.uid
                if muid not in unique_bank:
                    bvh = mv.mesh.build_bvh(device=dev)
                    bs_c, bs_r = mv.mesh.bounding_sphere()
                    unique_bank[muid] = (cur_node_off, cur_tri_off, bs_c, bs_r)
                    nodes_list.append(bvh.nodes_gpu)
                    tris_list.append(bvh.tris_gpu)
                    attr_list.append(mv.mesh.pack_tri_attrs())
                    cur_node_off += int(bvh.num_nodes)
                    cur_tri_off += int(bvh.num_triangles)
                node_off, tri_off, bs_c, bs_r = unique_bank[muid]
                if mv.seg_id is not None:
                    seg = int(mv.seg_id)
                elif kc == 0:
                    seg = int(mv.owner_id) + 1
                elif kc == 1:
                    seg = int(obj_seg_id_base) + int(mv.owner_id)
                else:
                    seg = 0
                mat = mv.material
                r = [0.0] * _MS_STRIDE
                r[0], r[1], r[2], r[3] = float(kc), float(mv.owner_id), float(node_off), float(tri_off)
                r[4:7] = [float(c) for c in mv.local_pos]
                r[7:11] = [float(c) for c in mv.local_quat]
                r[11:14] = [float(c) for c in mv.scale]
                r[14:17] = [float(c) for c in bs_c]
                r[17] = float(bs_r)
                r[18:21] = [float(c) for c in mat.albedo]
                r[21], r[22], r[23] = float(mat.metallic), float(mat.roughness), float(mat.emissive)
                r[24] = float(mat.tex_id)
                r[25], r[26] = float(mat.uv_scale[0]), float(mat.uv_scale[1])
                r[27] = float(mat.normal_strength)
                r[28] = float(seg)
                ms_rows.append(r)
            self._mbvh_nodes: torch.Tensor | None = torch.cat(nodes_list, dim=0).contiguous()
            self._mbvh_tris: torch.Tensor | None = torch.cat(tris_list, dim=0).contiguous()
            self._mbvh_attr: torch.Tensor | None = torch.from_numpy(
                np.concatenate(attr_list, axis=0).astype(np.float32, copy=False)
            ).to(dev).contiguous()
            self._ms = torch.from_numpy(np.asarray(ms_rows, dtype=np.float32).reshape(-1)).to(dev).contiguous()
            self._mw = torch.zeros(self.batch * self.n_mesh_inst * _MW_STRIDE, device=dev, dtype=torch.float32)
            self._mbs = torch.zeros(self.batch * 4, device=dev, dtype=torch.float32)
            self._mesh_chunks = (self.n_mesh_inst + 7) // 8 if self.n_mesh_inst > 8 else 0
            self._mesh_chunk_aabb: torch.Tensor | None = (
                torch.zeros((self.batch, self._mesh_chunks, 6), device=dev, dtype=torch.float32)
                if self._mesh_chunks > 0 else None
            )
        else:
            self._mbvh_nodes = None
            self._mbvh_tris = None
            self._mbvh_attr = None
            self._ms = torch.zeros(1, device=dev, dtype=torch.float32)
            self._mw = torch.zeros(1, device=dev, dtype=torch.float32)
            self._mbs = torch.zeros(self.batch * 4, device=dev, dtype=torch.float32)
            self._mesh_chunks = 0
            self._mesh_chunk_aabb = None

        # Optional 2D TextureAtlas GPU buffers
        if self.texture_atlas is not None and len(self.texture_atlas) > 0:
            self._tex_ar: torch.Tensor | None
            self._tex_nm: torch.Tensor | None
            self._tex_ar, self._tex_nm = self.texture_atlas.to_gpu(dev)
            self.n_textures: int = len(self.texture_atlas)
            self.tex_size: int = int(self.texture_atlas.tex_size)
        else:
            self._tex_ar = None
            self._tex_nm = None
            self.n_textures = 0
            self.tex_size = 0

        # Optional panoramic HDRI IBL GPU buffers
        if self.hdri is not None:
            self._hdri_spec: torch.Tensor | None
            self._hdri_irr: torch.Tensor | None
            self._hdri_spec, self._hdri_irr = self.hdri.to_gpu(dev)
            self.has_hdri: bool = True
        else:
            self._hdri_spec = None
            self._hdri_irr = None
            self.has_hdri = False

        # Optional GPU deformable mesh (SoftTet / Cloth) buffers (zero-copy per-frame vertex updates!)
        if self.deformable_mesh is not None:
            dm = self.deformable_mesh
            f_t = (
                dm.faces.to(device=dev, dtype=torch.int32).contiguous()
                if isinstance(dm.faces, torch.Tensor)
                else torch.from_numpy(np.ascontiguousarray(dm.faces, dtype=np.int32)).to(dev).contiguous()
            )
            self._def_faces: torch.Tensor | None = f_t.reshape(-1, 3)
            self._def_F: int = int(self._def_faces.shape[0])
            self._def_V: int = int(dm.num_vertices)
            self._def_chunks: int = max(1, (self._def_F + 15) // 16)
            if dm.uvs is not None:
                uv_t = (
                    dm.uvs.to(device=dev, dtype=torch.float32).contiguous()
                    if isinstance(dm.uvs, torch.Tensor)
                    else torch.from_numpy(np.ascontiguousarray(dm.uvs, dtype=np.float32)).to(dev).contiguous()
                )
                self._def_uvs: torch.Tensor | None = uv_t.reshape(self._def_V, 2)
            else:
                self._def_uvs = None
            m = dm.material
            self._def_mat: torch.Tensor | None = torch.tensor(
                [m.albedo[0], m.albedo[1], m.albedo[2], m.metallic, m.roughness, m.emissive,
                 float(m.tex_id), m.uv_scale[0], m.uv_scale[1], m.normal_strength, float(dm.seg_id), 0.0],
                device=dev, dtype=torch.float32,
            )
            self._def_vnrm: torch.Tensor | None = torch.zeros((self.batch, self._def_V, 3), device=dev, dtype=torch.int32)
            self._def_tris: torch.Tensor | None = torch.zeros((self.batch, self._def_F, 24), device=dev, dtype=torch.float32)
            self._def_chunk_aabb: torch.Tensor | None = torch.zeros((self.batch, self._def_chunks, 6), device=dev, dtype=torch.float32)
            self._def_aabb: torch.Tensor | None = torch.zeros((self.batch, 6), device=dev, dtype=torch.float32)
            self.has_deform: bool = True
        else:
            self._def_faces = None
            self._def_F = 0
            self._def_V = 0
            self._def_chunks = 0
            self._def_uvs = None
            self._def_mat = None
            self._def_vnrm = None
            self._def_tris = None
            self._def_chunk_aabb = None
            self._def_aabb = None
            self.has_deform = False

        # Optional GPU instanced particle cloud (SPH water / MPM sand) 3D DDA grid buffers
        if self.particle_visual is not None:
            pv = self.particle_visual
            gx, gy, gz = (max(int(c), 1) for c in pv.grid_dims)
            mpc = max(int(pv.max_per_cell), 1)
            n_cells = gx * gy * gz
            self._pt_cell_cnt: torch.Tensor | None = torch.zeros((self.batch, n_cells), device=dev, dtype=torch.int32)
            self._pt_cell_ids: torch.Tensor | None = torch.zeros((self.batch, n_cells, mpc), device=dev, dtype=torch.int32)
            pm = pv.material
            self._pt_mat: torch.Tensor | None = torch.tensor(
                [pm.albedo[0], pm.albedo[1], pm.albedo[2], pm.metallic, pm.roughness, pm.emissive],
                device=dev, dtype=torch.float32,
            )
            self.has_particles: bool = True
        else:
            self._pt_cell_cnt = None
            self._pt_cell_ids = None
            self._pt_mat = None
            self.has_particles = False

        # Optional integrated 3D Gaussian Splatting background compositor
        if self.gaussian_cloud is not None:
            from flexgraph.render.gaussian_splat_gpu import GaussianSplatCfg, GpuGaussianSplatRenderer

            gs_cfg = GaussianSplatCfg(
                width=self.width,
                height=self.height,
                fov_y_deg=float(cfg.fov_y_deg),
                min_depth=float(cfg.min_depth),
                max_depth=float(cfg.max_depth),
                convention=str(cfg.convention),
            )
            self._gs_renderer: Any | None = GpuGaussianSplatRenderer(
                self.gaussian_cloud, gs_cfg, batch=self.batch, device=dev,
            )
        else:
            self._gs_renderer = None

        self._env = torch.tensor(cfg.env_vector(), device=dev, dtype=torch.float32)

        self.has_sdf = (world is not None) and (len(world.primitives) > 0)
        self.has_bvh = (self.mesh is not None) or (self.n_mesh_inst > 0)
        if self.has_sdf and world is not None:
            sdf_code, sdf_vals = _emit_sdf_ray_world(world)
            self._sdf_buf: torch.Tensor | None = torch.tensor(sdf_vals, device=dev, dtype=torch.float32).contiguous()
        else:
            sdf_code, self._sdf_buf = '', None
        base = _generate_raycaster_cuda_source(
            use_fp64=False, has_sdf=self.has_sdf, has_bvh=self.has_bvh, sdf_code=sdf_code
        )
        has_mesh_inst = self.n_mesh_inst > 0
        has_tex = self.n_textures > 0
        has_gi = (int(cfg.indirect_bounces) > 0) and (int(cfg.gi_samples) > 0)
        has_noise = (cfg.noise_cfg is not None) and bool(cfg.noise_cfg.enabled)
        feature_defs = (
            f'#define FG_HAS_MESH_INST {1 if has_mesh_inst else 0}\n'
            f'#define FG_HAS_TEX {1 if has_tex else 0}\n'
            f'#define FG_HAS_HDRI {1 if self.has_hdri else 0}\n'
            f'#define FG_HAS_GI {1 if has_gi else 0}\n'
            f'#define FG_HAS_NOISE {1 if has_noise else 0}\n'
            f'#define FG_HAS_DEFORM {1 if self.has_deform else 0}\n'
            f'#define FG_HAS_PARTICLES {1 if self.has_particles else 0}\n'
        )
        src = base + '\n' + feature_defs + PBR_DEVICE_CUH
        tag = (
            f'{"s" if self.has_sdf else ""}{"b" if self.has_bvh else ""}'
            f'{"m" if has_mesh_inst else ""}{"t" if has_tex else ""}'
            f'{"h" if self.has_hdri else ""}{"g" if has_gi else ""}{"n" if has_noise else ""}'
            f'{"d" if self.has_deform else ""}{"p" if self.has_particles else ""}'
        )
        self._mod = _get_pbr_module(src, tag)
        warm_fns = [
            'pbr_xform_kernel', 'pbr_bound_kernel', 'pbr_prim_chunk_bounds_kernel',
            'pbr_mesh_xform_kernel', 'pbr_mesh_bound_kernel', 'pbr_mesh_chunk_bounds_kernel',
            'pbr_render_kernel',
        ]
        if self.has_deform:
            warm_fns.extend([
                'pbr_deform_accum_nrm_kernel', 'pbr_deform_pack_kernel',
                'pbr_deform_chunk_bounds_kernel', 'pbr_deform_mesh_bounds_kernel',
            ])
        if self.has_particles:
            warm_fns.append('pbr_particle_bin_kernel')
        for fn in warm_fns:
            self._mod.func(fn)

        B, H, W = self.batch, self.height, self.width
        self.rgb = torch.zeros((B, H, W, 3), device=dev, dtype=torch.float32)
        self.depth = torch.zeros((B, H, W), device=dev, dtype=torch.float32)
        self.normals = torch.zeros((B, H, W, 3), device=dev, dtype=torch.float32)
        self.seg_id = torch.zeros((B, H, W), device=dev, dtype=torch.int32)
        self.result = PbrRenderResult(self.rgb, self.depth, self.normals, self.seg_id)

        fy = 0.5 * H / math.tan(0.5 * math.radians(cfg.fov_y_deg))
        self.fy = fy
        self.fx = fy
        self.cx = 0.5 * W
        self.cy = 0.5 * H
        xs = np.array([0.0, W - 1.0, 0.0, W - 1.0]) + 0.5
        ys = np.array([0.0, 0.0, H - 1.0, H - 1.0]) + 0.5
        min_cos = float(np.min(1.0 / np.sqrt(1.0 + ((xs - self.cx) / self.fx) ** 2 + ((ys - self.cy) / self.fy) ** 2)))
        self.slant_max = float(cfg.max_depth / max(min_cos, 1e-4))
        self._params = self._make_params()
        self._obj_params = self._make_params(prim_override=self.n_obj_prims)

    # -- internals -----------------------------------------------------
    def _make_params(self, *, prim_override: int | None = None) -> _PbrParams:
        cfg = self.cfg
        p = _PbrParams()
        p.B, p.H, p.W = self.batch, self.height, self.width
        p.P = self.n_prims if prim_override is None else int(prim_override)
        p.Po = self.n_obj_prims
        p.Pm = self.n_mesh_inst
        p.n_tex = self.n_textures
        p.tex_size = self.tex_size
        p.has_hdri = 1 if self.has_hdri else 0
        if self.hdri is not None:
            p.hdri_w = self.hdri.width
            p.hdri_h = self.hdri.height
            p.irr_w = self.hdri.irr_width
            p.irr_h = self.hdri.irr_height
            p.hdri_intensity = float(self.hdri.intensity)
        else:
            p.hdri_w = p.hdri_h = p.irr_w = p.irr_h = 0
            p.hdri_intensity = 1.0
        p.ss = max(int(cfg.supersample), 1)
        p.n_shadow = max(int(cfg.shadow_samples), 1)
        p.n_ao = max(int(cfg.ao_samples), 0)
        p.conv = {'robotics': 0, 'opencv': 1, 'opengl': 2}[cfg.convention]
        p.sdf_steps = int(cfg.sdf_max_steps)
        p.bvh_two_sided = 1 if cfg.bvh_two_sided else 0
        p.shadows_on = 1 if cfg.shadows else 0
        p.indirect_bounces = max(int(cfg.indirect_bounces), 0)
        p.gi_samples = max(int(cfg.gi_samples), 0)
        p.gi_intensity = float(cfg.gi_intensity)
        nc = cfg.noise_cfg
        if nc is not None and nc.enabled:
            p.noise_on = 1
            p.depth_noise_base = float(nc.depth_noise_base_m)
            p.depth_noise_quad = float(nc.depth_noise_quad)
            p.grazing_cos = float(nc.grazing_dropout_cos)
            p.grazing_prob = float(nc.grazing_dropout_prob)
            p.rand_drop_prob = float(nc.random_dropout_prob)
            p.dropout_val = float(nc.dropout_value)
            p.rgb_shot_noise = float(nc.rgb_shot_noise)
            p.rgb_read_noise = float(nc.rgb_read_noise)
        else:
            p.noise_on = 0
            p.depth_noise_base = 0.0
            p.depth_noise_quad = 0.0
            p.grazing_cos = 0.0
            p.grazing_prob = 0.0
            p.rand_drop_prob = 0.0
            p.dropout_val = 0.0
            p.rgb_shot_noise = 0.0
            p.rgb_read_noise = 0.0
        p.has_light_gain = 0
        p.has_obj_albedo = 0
        p.def_V = self._def_V
        p.def_F = self._def_F
        p.def_chunks = self._def_chunks
        p.def_two_sided = 1 if (self.deformable_mesh is not None and self.deformable_mesh.two_sided) else 0
        p.def_seg = int(self.deformable_mesh.seg_id) if self.deformable_mesh is not None else 2000
        if self.particle_visual is not None:
            pv = self.particle_visual
            p.pt_N = 0
            p.pt_gx, p.pt_gy, p.pt_gz = (max(int(c), 1) for c in pv.grid_dims)
            p.pt_max_cell = max(int(pv.max_per_cell), 1)
            p.pt_seg = int(pv.seg_id)
            p.pt_rad = float(pv.radius)
            p.pt_jitter = float(pv.color_jitter)
            p.pt_min_x, p.pt_min_y, p.pt_min_z = (float(c) for c in pv.grid_min)
            p.pt_max_x, p.pt_max_y, p.pt_max_z = (float(c) for c in pv.grid_max)
        else:
            p.pt_N = p.pt_gx = p.pt_gy = p.pt_gz = p.pt_max_cell = 0
            p.pt_seg = 3000
            p.pt_rad = p.pt_jitter = 0.0
            p.pt_min_x = p.pt_min_y = p.pt_min_z = 0.0
            p.pt_max_x = p.pt_max_y = p.pt_max_z = 0.0
        p.prim_chunks = self._prim_chunks
        p.oprim_chunks = self._oprim_chunks
        p.mesh_chunks = self._mesh_chunks
        p.pad_i1 = 0
        p.fx, p.fy, p.cx, p.cy = self.fx, self.fy, self.cx, self.cy
        p.min_depth, p.max_depth, p.slant_max = float(cfg.min_depth), float(cfg.max_depth), self.slant_max
        p.ao_radius = float(cfg.ao_radius)
        p.sdf_eps = float(cfg.sdf_hit_eps)
        return p

    def set_lighting(self, **kwargs: Any) -> None:
        """Update lighting fields of the config in place (device env vector is overwritten; graph-safe)."""
        for k, v in kwargs.items():
            if not hasattr(self.cfg, k):
                raise AttributeError(f'PbrCameraCfg has no field {k!r}')
            setattr(self.cfg, k, v)
        self._env.copy_(torch.tensor(self.cfg.env_vector(), dtype=torch.float32))
        self._params = self._make_params()
        self._obj_params = self._make_params(prim_override=self.n_obj_prims)

    @property
    def intrinsics(self) -> tuple[float, float, float, float]:
        return (self.fx, self.fy, self.cx, self.cy)

    # -- public API ----------------------------------------------------
    def render(
        self,
        body_x: torch.Tensor | None,
        cam_pose: torch.Tensor,
        *,
        obj_x: torch.Tensor | None = None,
        noise_seed: torch.Tensor | None = None,
        lighting_gain: torch.Tensor | None = None,
        obj_albedo: torch.Tensor | None = None,
        deform_verts: torch.Tensor | None = None,
        particle_pos: torch.Tensor | None = None,
        readback: str = 'full',
        rgb_only: bool = False,
    ) -> PbrRenderResult:
        """Render all ``B`` environments (robots + objects + UV meshes + SDF + BVH). Zero host sync; graph-safe."""
        _ = (readback, rgb_only)
        B = self.batch
        if cam_pose.shape != (B, 7):
            raise ValueError(f'cam_pose must have shape ({B}, 7), got {tuple(cam_pose.shape)}')
        cam = (
            cam_pose
            if (cam_pose.device == self.device and cam_pose.dtype == torch.float32 and cam_pose.is_contiguous())
            else cam_pose.to(device=self.device, dtype=torch.float32).contiguous()
        )
        blk = self.BLOCK_THREADS
        P = self.n_prims
        Po = self.n_obj_prims
        Pm = self.n_mesh_inst

        bx: torch.Tensor | None = None
        D, sbs, sds, scs = 0, 0, 0, 0
        if P > 0 or self._mesh_needs_body:
            if body_x is None:
                raise ValueError('body_x [B, D, 7] is required when robot visuals or body meshes are present')
            if body_x.ndim != 3 or body_x.shape[0] != B or body_x.shape[2] != 7:
                raise ValueError(f'body_x must have shape ({B}, D, 7), got {tuple(body_x.shape)}')
            max_need = max(self.max_node_index, self._mesh_max_body_idx)
            if max_need >= body_x.shape[1]:
                raise ValueError(
                    f'visuals reference pose row {max_need} but body_x has only {body_x.shape[1]} rows'
                )
            bx = (
                body_x
                if (body_x.device == self.device and body_x.dtype == torch.float32)
                else body_x.to(device=self.device, dtype=torch.float32)
            )
            sbs, sds, scs = (int(s) for s in bx.stride())
            D = int(bx.shape[1])
        if P > 0 and bx is not None:
            self._mod.launch(
                'pbr_xform_kernel', ((B * P + blk - 1) // blk, 1, 1), (blk, 1, 1),
                [self._params, ctypes.c_int(D), ctypes.c_longlong(sbs), ctypes.c_longlong(sds),
                 ctypes.c_longlong(scs), _ptr(bx), _ptr(self._ps), _ptr(self._pw)],
            )
            self._mod.launch(
                'pbr_bound_kernel', ((B + blk - 1) // blk, 1, 1), (blk, 1, 1),
                [self._params, _ptr(self._ps), _ptr(self._pw), _ptr(self._bs)],
            )
            if self._prim_chunks > 0 and self._prim_chunk_aabb is not None:
                n_pc = B * self._prim_chunks
                self._mod.launch(
                    'pbr_prim_chunk_bounds_kernel', ((n_pc + blk - 1) // blk, 1, 1), (blk, 1, 1),
                    [self._params, ctypes.c_int(self._prim_chunks), _ptr(self._ps), _ptr(self._pw), _ptr(self._prim_chunk_aabb)],
                )

        ox: torch.Tensor | None = None
        M, obs_b, obs_m, obs_c = 0, 0, 0, 0
        if Po > 0 or self._mesh_needs_obj:
            if obj_x is None:
                raise ValueError('obj_x [B, M, 7] is required when object_visuals or object meshes are present')
            if obj_x.ndim != 3 or obj_x.shape[0] != B or obj_x.shape[2] != 7:
                raise ValueError(f'obj_x must have shape ({B}, M, 7), got {tuple(obj_x.shape)}')
            max_obj_need = max(self.max_object_index, self._mesh_max_obj_idx)
            if max_obj_need >= obj_x.shape[1]:
                raise ValueError(
                    f'object visuals reference object {max_obj_need} but obj_x has only {obj_x.shape[1]} rows'
                )
            ox = (
                obj_x
                if (obj_x.device == self.device and obj_x.dtype == torch.float32)
                else obj_x.to(device=self.device, dtype=torch.float32)
            )
            obs_b, obs_m, obs_c = (int(s) for s in ox.stride())
            M = int(ox.shape[1])
        if Po > 0 and ox is not None:
            self._mod.launch(
                'pbr_xform_kernel', ((B * Po + blk - 1) // blk, 1, 1), (blk, 1, 1),
                [self._obj_params, ctypes.c_int(M), ctypes.c_longlong(obs_b), ctypes.c_longlong(obs_m),
                 ctypes.c_longlong(obs_c), _ptr(ox), _ptr(self._ops), _ptr(self._opw)],
            )
            self._mod.launch(
                'pbr_bound_kernel', ((B + blk - 1) // blk, 1, 1), (blk, 1, 1),
                [self._obj_params, _ptr(self._ops), _ptr(self._opw), _ptr(self._obs)],
            )
            if self._oprim_chunks > 0 and self._oprim_chunk_aabb is not None:
                n_oc = B * self._oprim_chunks
                self._mod.launch(
                    'pbr_prim_chunk_bounds_kernel', ((n_oc + blk - 1) // blk, 1, 1), (blk, 1, 1),
                    [self._obj_params, ctypes.c_int(self._oprim_chunks), _ptr(self._ops), _ptr(self._opw), _ptr(self._oprim_chunk_aabb)],
                )

        if Pm > 0:
            self._mod.launch(
                'pbr_mesh_xform_kernel', ((B * Pm + blk - 1) // blk, 1, 1), (blk, 1, 1),
                [self._params,
                 ctypes.c_int(D), ctypes.c_longlong(sbs), ctypes.c_longlong(sds), ctypes.c_longlong(scs), _ptr(bx),
                 ctypes.c_int(M), ctypes.c_longlong(obs_b), ctypes.c_longlong(obs_m), ctypes.c_longlong(obs_c), _ptr(ox),
                 _ptr(self._ms), _ptr(self._mw)],
            )
            self._mod.launch(
                'pbr_mesh_bound_kernel', ((B + blk - 1) // blk, 1, 1), (blk, 1, 1),
                [self._params, _ptr(self._mw), _ptr(self._mbs)],
            )
            if self._mesh_chunks > 0 and self._mesh_chunk_aabb is not None:
                n_mc = B * self._mesh_chunks
                self._mod.launch(
                    'pbr_mesh_chunk_bounds_kernel', ((n_mc + blk - 1) // blk, 1, 1), (blk, 1, 1),
                    [self._params, ctypes.c_int(self._mesh_chunks), _ptr(self._mw), _ptr(self._mesh_chunk_aabb)],
                )

        ns_t: torch.Tensor | None = None
        if noise_seed is not None:
            ns_t = (
                noise_seed
                if (noise_seed.device == self.device and noise_seed.dtype == torch.int32 and noise_seed.is_contiguous())
                else noise_seed.to(device=self.device, dtype=torch.int32).contiguous()
            )
        lg_t: torch.Tensor | None = None
        if lighting_gain is not None:
            if lighting_gain.shape != (B, 4):
                raise ValueError(f'lighting_gain must have shape ({B}, 4), got {tuple(lighting_gain.shape)}')
            lg_t = (
                lighting_gain
                if (lighting_gain.device == self.device and lighting_gain.dtype == torch.float32 and lighting_gain.is_contiguous())
                else lighting_gain.to(device=self.device, dtype=torch.float32).contiguous()
            )
        oa_t: torch.Tensor | None = None
        if obj_albedo is not None:
            if Po > 0 and obj_albedo.shape != (B, Po, 3):
                raise ValueError(f'obj_albedo must have shape ({B}, {Po}, 3), got {tuple(obj_albedo.shape)}')
            oa_t = (
                obj_albedo
                if (obj_albedo.device == self.device and obj_albedo.dtype == torch.float32 and obj_albedo.is_contiguous())
                else obj_albedo.to(device=self.device, dtype=torch.float32).contiguous()
            )

        self._params.has_light_gain = 1 if lg_t is not None else 0
        self._params.has_obj_albedo = 1 if oa_t is not None else 0

        # Zero-copy GPU deformable mesh normal + chunk AABB update
        if self.has_deform and deform_verts is not None and self._def_faces is not None:
            dv = deform_verts
            if dv.ndim == 2:
                dv = dv[None].expand(B, -1, -1)
            if dv.shape != (B, self._def_V, 3):
                raise ValueError(f'deform_verts must have shape ({B}, {self._def_V}, 3), got {tuple(dv.shape)}')
            dv = dv if (dv.device == self.device and dv.dtype == torch.float32 and dv.is_contiguous()) else dv.to(device=self.device, dtype=torch.float32).contiguous()
            assert self._def_vnrm is not None and self._def_tris is not None and self._def_chunk_aabb is not None and self._def_aabb is not None
            self._def_vnrm.zero_()
            n_bf = B * self._def_F
            self._mod.launch(
                'pbr_deform_accum_nrm_kernel', ((n_bf + blk - 1) // blk, 1, 1), (blk, 1, 1),
                [self._params, _ptr(dv), _ptr(self._def_faces), _ptr(self._def_vnrm)],
            )
            self._mod.launch(
                'pbr_deform_pack_kernel', ((n_bf + blk - 1) // blk, 1, 1), (blk, 1, 1),
                [self._params, _ptr(dv), _ptr(self._def_faces), _ptr(self._def_vnrm),
                 _ptr(self._def_uvs), ctypes.c_int(1 if self._def_uvs is not None else 0), _ptr(self._def_tris)],
            )
            n_bc = B * self._def_chunks
            self._mod.launch(
                'pbr_deform_chunk_bounds_kernel', ((n_bc + blk - 1) // blk, 1, 1), (blk, 1, 1),
                [self._params, _ptr(self._def_tris), _ptr(self._def_chunk_aabb)],
            )
            self._mod.launch(
                'pbr_deform_mesh_bounds_kernel', ((B + blk - 1) // blk, 1, 1), (blk, 1, 1),
                [self._params, _ptr(self._def_chunk_aabb), _ptr(self._def_aabb)],
            )
            self._params.def_F = self._def_F
        else:
            self._params.def_F = 0

        # Zero-copy GPU instanced particle 3D grid binning
        pt_t: torch.Tensor | None = None
        if self.has_particles and particle_pos is not None and self.particle_visual is not None:
            pp = particle_pos
            if pp.ndim == 2:
                pp = pp[None].expand(B, -1, -1)
            if pp.ndim != 3 or pp.shape[0] != B or pp.shape[2] != 3:
                raise ValueError(f'particle_pos must have shape ({B}, Np, 3), got {tuple(pp.shape)}')
            pt_n = min(int(pp.shape[1]), int(self.particle_visual.max_particles))
            pt_t = pp[:, :pt_n, :]
            if not (pt_t.device == self.device and pt_t.dtype == torch.float32 and pt_t.is_contiguous()):
                pt_t = pt_t.to(device=self.device, dtype=torch.float32).contiguous()
            self._params.pt_N = pt_n
            assert self._pt_cell_cnt is not None and self._pt_cell_ids is not None
            self._pt_cell_cnt.zero_()
            if pt_n > 0:
                self._mod.launch(
                    'pbr_particle_bin_kernel', ((B * pt_n + blk - 1) // blk, 1, 1), (blk, 1, 1),
                    [self._params, _ptr(pt_t), _ptr(self._pt_cell_cnt), _ptr(self._pt_cell_ids)],
                )
        else:
            self._params.pt_N = 0

        total = B * self.height * self.width
        bvh_nodes = self.mesh.nodes_gpu if self.mesh is not None else None
        bvh_tris = self.mesh.tris_gpu if self.mesh is not None else None
        self._mod.launch(
            'pbr_render_kernel', ((total + blk - 1) // blk, 1, 1), (blk, 1, 1),
            [self._params, _ptr(cam), _ptr(self._env),
             _ptr(self._ps), _ptr(self._pw) if P > 0 else ctypes.c_void_p(0),
             _ptr(self._bs) if P > 0 else ctypes.c_void_p(0),
             _ptr(self._prim_chunk_aabb),
             _ptr(self._ops), _ptr(self._opw) if Po > 0 else ctypes.c_void_p(0),
             _ptr(self._obs) if Po > 0 else ctypes.c_void_p(0),
             _ptr(self._oprim_chunk_aabb),
             _ptr(self._ms) if Pm > 0 else ctypes.c_void_p(0),
             _ptr(self._mw) if Pm > 0 else ctypes.c_void_p(0),
             _ptr(self._mbs) if Pm > 0 else ctypes.c_void_p(0),
             _ptr(self._mesh_chunk_aabb),
             _ptr(self._mbvh_nodes), _ptr(self._mbvh_tris), _ptr(self._mbvh_attr),
             _ptr(self._tex_ar), _ptr(self._tex_nm),
             _ptr(self._hdri_spec), _ptr(self._hdri_irr),
             _ptr(self._sdf_buf), _ptr(bvh_nodes), _ptr(bvh_tris),
             _ptr(ns_t), _ptr(lg_t), _ptr(oa_t),
             _ptr(self._def_tris), _ptr(self._def_chunk_aabb), _ptr(self._def_aabb), _ptr(self._def_mat),
             _ptr(pt_t), _ptr(self._pt_cell_cnt), _ptr(self._pt_cell_ids), _ptr(self._pt_mat),
             _ptr(self.rgb), _ptr(self.depth), _ptr(self.normals), _ptr(self.seg_id)],
        )
        if self._gs_renderer is not None:
            shadow_mask: torch.Tensor | None = None
            if self.gs_exclude_floor_seg0 and self.has_sdf and self.cfg.shadows:
                # Derive soft robot contact shadow attenuation cleanly from PBR floor brightness
                flr_mask = self.seg_id == 0
                luma = self.rgb.mean(dim=-1)
                # Normalize against sunlit floor; suppress minor tile/grout dips (>0.82 -> 1.0)
                lit_ref = (luma * flr_mask.float()).amax(dim=(1, 2), keepdim=True).clamp_min(0.35)
                ratio = (luma / lit_ref).clamp(0.0, 1.0)
                sh_est = 0.40 + 0.60 * ((ratio - 0.52) / 0.30).clamp(0.0, 1.0)
                shadow_mask = torch.where(flr_mask, sh_est, torch.ones_like(sh_est))
            gs_res = self._gs_renderer.composite_with_pbr(
                self.result, cam, shadow_mask=shadow_mask, exclude_floor_seg0=self.gs_exclude_floor_seg0,
            )
            self.rgb.copy_(gs_res.rgb)
            self.depth.copy_(gs_res.depth)
        return self.result

    def close(self) -> None:
        """No-op for API parity with ``GlPbrCamera``."""
        return None

    def __enter__(self) -> 'GpuPbrCamera':
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def rgb_uint8(self) -> torch.Tensor:
        """``[B, H, W, 3]`` uint8 view of the latest RGB (device op, no sync)."""
        return (self.rgb * 255.0 + 0.5).clamp_(0.0, 255.0).to(torch.uint8)

    def rgb_uint8_numpy(self, batch_idx: int = 0, *, copy: bool = True) -> np.ndarray:
        """Host ``[H, W, 3] uint8`` image (fresh copy; ``copy`` kept for ``GlPbrCamera`` parity)."""
        arr = self.rgb_uint8()[int(batch_idx)].cpu().numpy()
        return arr.copy() if copy else arr

    def rgb_nv12(self) -> torch.Tensor:
        """Convert latest sRGB ``self.rgb [B, H, W, 3]`` to BT.709 limited-range NV12 ``[B, H*3//2, W] uint8``."""
        B, H, W, _ = self.rgb.shape
        if (H & 1) != 0 or (W & 1) != 0:
            raise ValueError(f'rgb_nv12 requires even height and width, got ({H}, {W})')
        r = self.rgb[..., 0]
        g = self.rgb[..., 1]
        b = self.rgb[..., 2]
        y = (16.0 + 219.0 * (0.2126 * r + 0.7152 * g + 0.0722 * b)).add_(0.5).clamp_(0.0, 255.0).to(torch.uint8)
        rgb2 = self.rgb.view(B, H // 2, 2, W // 2, 2, 3).mean(dim=(2, 4))
        r2, g2, b2 = rgb2[..., 0], rgb2[..., 1], rgb2[..., 2]
        cb = (128.0 + 224.0 * (-0.114572 * r2 - 0.385428 * g2 + 0.500000 * b2)).add_(0.5).clamp_(0.0, 255.0).to(torch.uint8)
        cr = (128.0 + 224.0 * (0.500000 * r2 - 0.454153 * g2 - 0.045847 * b2)).add_(0.5).clamp_(0.0, 255.0).to(torch.uint8)
        uv = torch.stack((cb, cr), dim=-1).view(B, H // 2, W)
        return torch.cat((y, uv), dim=1).contiguous()

    def capture_graph(
        self,
        body_x: torch.Tensor | None,
        cam_pose: torch.Tensor,
        *,
        obj_x: torch.Tensor | None = None,
        noise_seed: torch.Tensor | None = None,
        lighting_gain: torch.Tensor | None = None,
        obj_albedo: torch.Tensor | None = None,
        deform_verts: torch.Tensor | None = None,
        particle_pos: torch.Tensor | None = None,
        warmup: int = 2,
    ) -> PbrGraph:
        """Capture one render into a ``torch.cuda.CUDAGraph``; update the static inputs in place then ``replay()``."""
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(max(int(warmup), 0)):
                self.render(
                    body_x, cam_pose, obj_x=obj_x, noise_seed=noise_seed,
                    lighting_gain=lighting_gain, obj_albedo=obj_albedo,
                    deform_verts=deform_verts, particle_pos=particle_pos,
                )
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            res = self.render(
                body_x, cam_pose, obj_x=obj_x, noise_seed=noise_seed,
                lighting_gain=lighting_gain, obj_albedo=obj_albedo,
                deform_verts=deform_verts, particle_pos=particle_pos,
            )
        return PbrGraph(
            graph=graph, result=res, body_x=body_x, cam_pose=cam_pose,
            obj_x=obj_x, noise_seed=noise_seed, lighting_gain=lighting_gain, obj_albedo=obj_albedo,
            deform_verts=deform_verts, particle_pos=particle_pos,
        )

    def unproject(self, cam_pose: torch.Tensor, depth: torch.Tensor | None = None) -> torch.Tensor:
        """World points ``[B, H, W, 3]`` of the (latest) planar depth image (robotics convention only)."""
        d = self.depth if depth is None else depth
        H, W = self.height, self.width
        us = torch.arange(W, device=self.device, dtype=torch.float32) + 0.5
        vs = torch.arange(H, device=self.device, dtype=torch.float32) + 0.5
        vv, uu = torch.meshgrid(vs, us, indexing='ij')
        xn, yn = (uu - self.cx) / self.fx, (vv - self.cy) / self.fy
        if self.cfg.convention == 'robotics':
            loc = torch.stack((torch.ones_like(xn), -xn, -yn), dim=-1)
        elif self.cfg.convention == 'opencv':
            loc = torch.stack((xn, yn, torch.ones_like(xn)), dim=-1)
        else:
            loc = torch.stack((xn, -yn, -torch.ones_like(xn)), dim=-1)
        # planar depth is the optical-axis component: scale so that axis component equals depth
        axis_comp = {'robotics': 0, 'opencv': 2, 'opengl': 2}[self.cfg.convention]
        pts = loc[None] * (d[..., None] / loc[..., axis_comp][None, ..., None].abs())
        q = cam_pose[:, 3:7]
        q = q / q.norm(dim=-1, keepdim=True)
        qv = q[:, None, None, :3].expand(-1, H, W, -1)
        qw = q[:, None, None, 3:4]
        t = 2.0 * torch.cross(qv, pts, dim=-1)
        rot = pts + qw * t + torch.cross(qv, t, dim=-1)
        return cam_pose[:, None, None, :3] + rot


# ---------------------------------------------------------------------------
# Auto visual builders
# ---------------------------------------------------------------------------
def _quat_rot_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = q[:3]
    t = 2.0 * np.cross(u, v)
    return v + q[3] * t + np.cross(u, t)


def _quat_conj_np(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _beam_ribbons(
    graph: Any, *, tree: Any = None, max_segments: int = 8, material: PbrMaterial | None = None,
    width_axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> list[LinkVisualSpec]:
    """One ``ribbon`` visual per beam, following the solver's global pose-row layout (bodies, then interior nodes)."""
    mat = material or PBR_PALETTE['spring_steel']
    P = len(graph.bodies)
    rom_beams: set[int] = set()
    for rg in getattr(graph, 'rom_groups', ()):
        if getattr(rg, 'enabled', False) and rg.body_a >= 0 and rg.body_b >= 0 and rg.beam_indices:
            rom_beams.update(int(i) for i in rg.beam_indices)

    def body_row(b: int) -> int:
        # solver ``x`` rows are always in graph body order (the tree permutation is internal)
        return int(b)

    out: list[LinkVisualSpec] = []
    next_row = P
    ey = np.asarray(width_axis, dtype=np.float64)
    for sid, beam in enumerate(graph.beams):
        if sid in rom_beams and tree is None:
            continue
        n_e = int(beam.n_elem)
        n_int = (n_e - 1) if beam.body_b >= 0 else n_e
        if tree is not None and sid < len(tree.beams):
            first = int(tree.beams[sid].graph_int_node_start)
        else:
            first = next_row
        next_row += n_int
        if beam.body_a < 0:
            continue
        ca = np.asarray(beam.clamp_a_7d, dtype=np.float64)
        la = ca[:3]
        stride = max(1, int(math.ceil(n_e / max_segments)))
        keep = [j for j in range(1, n_int + 1) if (j % stride == 0) and (j < n_e or beam.body_b < 0)]
        node_rows = tuple(first + (j - 1) for j in keep)
        # clamp_a_7d / clamp_b_7d are already in body-local coordinates
        side_axes: list[tuple[float, float, float]] = []
        wa = _quat_rot_np(ca[3:7], ey)
        side_axes.append(tuple(float(c) for c in wa))
        for _ in keep:
            side_axes.append(tuple(float(c) for c in ey))
        if beam.body_b >= 0:
            cb = np.asarray(beam.clamp_b_7d, dtype=np.float64)
            lb = cb[:3]
            body_b = body_row(beam.body_b)
            p_b = tuple(float(c) for c in lb)
        else:
            body_b, p_b = -1, None
        out.append(
            LinkVisualSpec.ribbon(
                body_row(beam.body_a), body_b, tuple(float(c) for c in la), p_b,
                float(beam.width_m) if beam.section_type == 'rect' else 2.0 * float(beam.radius_m),
                max(float(beam.thickness_m) if beam.section_type == 'rect' else 2.0 * float(beam.radius_m), 1.2e-3),
                mat, node_ids=node_rows, side_axis=side_axes[0],
                side_axes=tuple(side_axes), name=str(beam.name),
            )
        )
    return out


def _go2_visuals(graph: Any, bid: dict[str, int]) -> list[LinkVisualSpec]:
    P = PBR_PALETTE
    V: list[LinkVisualSpec] = []
    t = bid['torso']
    V.append(LinkVisualSpec.box(t, (0.0, 0.0, 0.012), (0.182, 0.052, 0.040), P['white_shell']))
    V.append(LinkVisualSpec.box(t, (0.0, 0.0, -0.034), (0.150, 0.046, 0.026), P['gunmetal']))
    V.append(LinkVisualSpec.box(t, (-0.01, 0.0, 0.0535), (0.12, 0.034, 0.0045), P['dark_alu']))
    V.append(LinkVisualSpec.box(t, (0.0, 0.0, 0.0), (0.186, 0.0535, 0.006), P['amber']))
    V.append(LinkVisualSpec.box(t, (0.198, 0.0, 0.004), (0.024, 0.044, 0.030), P['gunmetal']))
    V.append(LinkVisualSpec.sphere(t, (0.226, 0.0, 0.020), 0.017, P['lidar']))
    V.append(LinkVisualSpec.cylinder(t, (0.226, 0.0, -0.012), 0.012, 0.012, P['dark_alu'], axis='x'))
    for leg in ('FL', 'FR', 'RL', 'RR'):
        hip, thigh, calf = bid[f'{leg}_hip'], bid[f'{leg}_thigh'], bid[f'{leg}_calf']
        side = 1.0 if leg.endswith('L') else -1.0
        V.append(LinkVisualSpec.cylinder(hip, (0.0, 0.0, 0.0), 0.043, 0.036, P['gunmetal'], axis='x'))
        V.append(LinkVisualSpec.cylinder(hip, (0.0, side * 0.030, 0.0), 0.030, 0.030, P['white_shell'], axis='y'))
        V.append(LinkVisualSpec.cylinder(thigh, (0.0, side * 0.012, 0.0), 0.046, 0.021, P['gunmetal'], axis='y'))
        V.append(LinkVisualSpec.cylinder(thigh, (0.0, side * 0.012, 0.0), 0.022, 0.0235, P['amber'], axis='y'))
        V.append(LinkVisualSpec.capsule(thigh, (0.0, 0.0, -0.030), (0.0, 0.0, -0.186), 0.025, P['white_shell']))
        V.append(LinkVisualSpec.cylinder(calf, (0.0, 0.0, 0.0), 0.027, 0.020, P['gunmetal'], axis='y'))
        V.append(LinkVisualSpec.cylinder(calf, (0.0, 0.0, 0.0), 0.012, 0.022, P['amber'], axis='y'))
        V.append(LinkVisualSpec.capsule(calf, (0.0, 0.0, -0.020), (0.0, 0.0, -0.190), 0.0135, P['dark_alu']))
        V.append(LinkVisualSpec.sphere(calf, (0.0, 0.0, -0.213), 0.022, P['rubber']))
    return V


def _spine_visuals(graph: Any, bid: dict[str, int]) -> list[LinkVisualSpec]:
    P = PBR_PALETTE
    V: list[LinkVisualSpec] = []
    for nm in ('torso_front', 'torso_rear'):
        t = bid[nm]
        V.append(LinkVisualSpec.box(t, (0.0, 0.0, 0.0), (0.048, 0.062, 0.028), P['white_shell']))
        V.append(LinkVisualSpec.box(t, (0.0, 0.0, 0.019), (0.042, 0.054, 0.0080), P['gunmetal']))
        V.append(LinkVisualSpec.box(t, (0.0, 0.0, -0.013), (0.050, 0.064, 0.0045), P['amber']))
        sign = 1.0 if nm == 'torso_front' else -1.0
        V.append(LinkVisualSpec.cylinder(t, (sign * 0.052, 0.0, 0.0), 0.016, 0.030, P['dark_alu'], axis='y'))
    for seg in (0, 1):
        for sd in ('L', 'R'):
            side = 1.0 if sd == 'L' else -1.0
            thigh, shin = bid[f'torso{seg}_thigh_{sd}'], bid[f'torso{seg}_shin_{sd}']
            if f'torso{seg}_hip_{sd}' in bid:
                hip = bid[f'torso{seg}_hip_{sd}']
                V.append(LinkVisualSpec.sphere(hip, (0.0, 0.0, 0.0), 0.0175, P['gunmetal']))
                V.append(LinkVisualSpec.capsule(hip, (0.0, 0.0, 0.0), (0.0, 0.0, -0.035), 0.0095, P['dark_alu']))
            V.append(LinkVisualSpec.cylinder(thigh, (0.0, side * 0.006, 0.0), 0.021, 0.014, P['gunmetal'], axis='y'))
            V.append(LinkVisualSpec.capsule(thigh, (0.0, 0.0, -0.004), (0.0, 0.0, -0.049), 0.0125, P['white_shell']))
            V.append(LinkVisualSpec.cylinder(shin, (0.0, 0.0, 0.0), 0.0145, 0.013, P['amber'], axis='y'))
            V.append(LinkVisualSpec.capsule(shin, (0.0, 0.0, -0.004), (0.0, 0.0, -0.022), 0.0100, P['dark_alu']))
            V.append(LinkVisualSpec.sphere(shin, (0.0, 0.0, -0.028), 0.0125, P['rubber']))
    return V


def _serpworm_visuals(graph: Any, bid: dict[str, int]) -> list[LinkVisualSpec]:
    P = PBR_PALETTE
    V: list[LinkVisualSpec] = []
    plate_names = [b.name for b in graph.bodies]
    for i, nm in enumerate(plate_names):
        pid = bid[nm]
        x_off = -0.008 if (i % 2 == 0) else 0.0
        V.append(LinkVisualSpec.cylinder(pid, (x_off, 0.0, 0.002), 0.053, 0.006, P['plate_blue'], axis='x'))
        V.append(LinkVisualSpec.cylinder(pid, (x_off, 0.0, 0.002), 0.026, 0.009, P['gunmetal'], axis='x'))
        V.append(LinkVisualSpec.cylinder(pid, (x_off, 0.0, 0.002), 0.011, 0.011, P['amber'], axis='x'))
    wheels_by_body: dict[int, list[tuple[float, float, float]]] = {}
    for cs in graph.contact_sites:
        pid = bid[plate_names[cs.owner_body]]
        lp = tuple(float(c) for c in cs.local_pos)
        wheels_by_body.setdefault(pid, []).append(lp)
        ax = np.asarray(cs.axle_local, dtype=np.float64)
        axis = 'y' if abs(ax[1]) >= max(abs(ax[0]), abs(ax[2])) else ('x' if abs(ax[0]) >= abs(ax[2]) else 'z')
        # Wheel mount strut descending from bulkhead ring to axle
        V.append(LinkVisualSpec.capsule(pid, (lp[0], lp[1] * 0.65, -0.044), lp, 0.0065, P['dark_alu']))
        V.append(LinkVisualSpec.cylinder(pid, lp, float(cs.radius_m), 0.0075, P['stainless'], axis=axis))
        V.append(LinkVisualSpec.cylinder(pid, lp, float(cs.radius_m) * 0.45, 0.0092, P['dark_alu'], axis=axis))
    for pid, wps in wheels_by_body.items():
        if len(wps) >= 2:
            V.append(LinkVisualSpec.capsule(pid, wps[0], wps[1], 0.005, P['gunmetal']))
    return V


def _humanoid_visuals(graph: Any, bid: dict[str, int]) -> list[LinkVisualSpec]:
    P = PBR_PALETTE
    V: list[LinkVisualSpec] = []
    caps = graph.metadata.get('capsule_colliders', []) if getattr(graph, 'metadata', None) else []
    is_g1 = ('torso_link' in bid) and ('left_hip_pitch_link' in bid)
    if is_g1:
        # Cohesive, zero-gap articulated Unitree G1 humanoid visuals
        p = bid['pelvis']
        V.append(LinkVisualSpec.box(p, (0.0, 0.0, -0.048), (0.070, 0.112, 0.056), P['gunmetal']))
        V.append(LinkVisualSpec.box(p, (0.0, 0.0, -0.004), (0.074, 0.116, 0.012), P['amber']))
        V.append(LinkVisualSpec.cylinder(p, (-0.004, 0.0, 0.024), 0.054, 0.032, P['dark_alu'], axis='z'))
        t = bid['torso_link']
        V.append(LinkVisualSpec.box(t, (0.0, 0.0, 0.150), (0.090, 0.138, 0.148), P['white_shell']))
        V.append(LinkVisualSpec.box(t, (0.0, 0.0, 0.155), (0.096, 0.094, 0.092), P['gunmetal']))
        V.append(LinkVisualSpec.box(t, (0.0, 0.0, 0.068), (0.096, 0.142, 0.010), P['amber']))
        V.append(LinkVisualSpec.cylinder(t, (0.0, 0.0, 0.312), 0.036, 0.026, P['dark_alu'], axis='z'))
        V.append(LinkVisualSpec.sphere(t, (0.0, 0.0, 0.402), 0.082, P['white_shell']))
        V.append(LinkVisualSpec.box(t, (0.064, 0.0, 0.406), (0.030, 0.058, 0.024), P['lidar']))

        for side, s in (('left', 1.0), ('right', -1.0)):
            # Pelvis -> hip pitch bridge
            V.append(LinkVisualSpec.capsule(p, (0.0, s * 0.055, -0.060), (0.0, s * 0.064, -0.103), 0.036, P['dark_alu']))
            hp = bid[f'{side}_hip_pitch_link']
            V.append(LinkVisualSpec.cylinder(hp, (0.0, 0.0, 0.0), 0.044, 0.030, P['gunmetal'], axis='y'))
            V.append(LinkVisualSpec.capsule(hp, (0.0, 0.0, 0.0), (0.0, s * 0.052, -0.0305), 0.036, P['white_shell']))
            hr = bid[f'{side}_hip_roll_link']
            V.append(LinkVisualSpec.cylinder(hr, (0.0, 0.0, 0.0), 0.045, 0.034, P['gunmetal'], axis='x'))
            V.append(LinkVisualSpec.cylinder(hr, (0.0, 0.0, 0.0), 0.022, 0.036, P['amber'], axis='x'))
            V.append(LinkVisualSpec.capsule(hr, (0.0, 0.0, 0.0), (0.025, 0.0, -0.124), 0.044, P['white_shell']))
            hy = bid[f'{side}_hip_yaw_link']
            V.append(LinkVisualSpec.cylinder(hy, (0.0, 0.0, 0.0), 0.043, 0.024, P['dark_alu'], axis='z'))
            V.append(LinkVisualSpec.capsule(hy, (0.0, 0.0, 0.0), (-0.078, s * 0.002, -0.177), 0.046, P['white_shell']))
            kn = bid[f'{side}_knee_link']
            V.append(LinkVisualSpec.cylinder(kn, (0.0, 0.0, 0.0), 0.044, 0.034, P['gunmetal'], axis='y'))
            V.append(LinkVisualSpec.cylinder(kn, (0.0, 0.0, 0.0), 0.020, 0.036, P['amber'], axis='y'))
            V.append(LinkVisualSpec.capsule(kn, (0.0, 0.0, 0.0), (0.0, 0.0, -0.300), 0.037, P['dark_alu']))
            ap = bid[f'{side}_ankle_pitch_link']
            V.append(LinkVisualSpec.cylinder(ap, (0.0, 0.0, 0.0), 0.030, 0.026, P['gunmetal'], axis='y'))
            ar = bid[f'{side}_ankle_roll_link']
            V.append(LinkVisualSpec.box(ar, (0.035, 0.0, -0.014), (0.088, 0.038, 0.016), P['dark_alu']))
            V.append(LinkVisualSpec.box(ar, (0.035, 0.0, -0.029), (0.090, 0.040, 0.006), P['rubber']))

            # Torso -> shoulder -> upper arm -> elbow -> forearm/hand
            V.append(LinkVisualSpec.capsule(t, (0.0, s * 0.085, 0.245), (0.004, s * 0.100, 0.248), 0.036, P['dark_alu']))
            sp = bid[f'{side}_shoulder_pitch_link']
            V.append(LinkVisualSpec.cylinder(sp, (0.0, 0.0, 0.0), 0.040, 0.026, P['gunmetal'], axis='y'))
            V.append(LinkVisualSpec.cylinder(sp, (0.0, 0.0, 0.0), 0.018, 0.028, P['amber'], axis='y'))
            V.append(LinkVisualSpec.capsule(sp, (0.0, 0.0, 0.0), (0.0, s * 0.038, -0.014), 0.030, P['white_shell']))
            sr = bid[f'{side}_shoulder_roll_link']
            V.append(LinkVisualSpec.cylinder(sr, (0.0, 0.0, 0.0), 0.036, 0.024, P['gunmetal'], axis='x'))
            V.append(LinkVisualSpec.capsule(sr, (0.0, 0.0, 0.0), (0.0, s * 0.006, -0.103), 0.030, P['white_shell']))
            sy = bid[f'{side}_shoulder_yaw_link']
            V.append(LinkVisualSpec.capsule(sy, (0.0, 0.0, 0.0), (0.016, 0.0, -0.081), 0.029, P['white_shell']))
            el = bid[f'{side}_elbow_link']
            V.append(LinkVisualSpec.cylinder(el, (0.0, 0.0, 0.0), 0.032, 0.026, P['gunmetal'], axis='y'))
            V.append(LinkVisualSpec.capsule(el, (0.0, 0.0, 0.0), (0.100, s * 0.002, -0.008), 0.027, P['white_shell']))
            wr = bid[f'{side}_wrist_roll_link']
            V.append(LinkVisualSpec.capsule(wr, (0.0, 0.0, 0.0), (0.140, 0.0, 0.0), 0.028, P['dark_alu']))
            V.append(LinkVisualSpec.sphere(wr, (0.152, 0.0, 0.0), 0.030, P['gunmetal']))
        return V

    have_body = set()
    if 'pelvis' in bid:
        p = bid['pelvis']
        have_body.add(p)
        V.append(LinkVisualSpec.box(p, (0.0, 0.0, 0.0), (0.065, 0.115, 0.055), P['gunmetal']))
        V.append(LinkVisualSpec.box(p, (0.0, 0.0, 0.035), (0.068, 0.118, 0.012), P['amber']))
    if 'torso' in bid:
        t = bid['torso']
        have_body.add(t)
        V.append(LinkVisualSpec.box(t, (0.0, 0.0, 0.16), (0.090, 0.145, 0.165), P['white_shell']))
        V.append(LinkVisualSpec.box(t, (0.0, 0.0, 0.16), (0.095, 0.105, 0.095), P['gunmetal']))
        V.append(LinkVisualSpec.box(t, (0.0, 0.0, 0.08), (0.096, 0.148, 0.010), P['amber']))
        V.append(LinkVisualSpec.sphere(t, (0.0, 0.0, 0.41), 0.085, P['white_shell']))
        V.append(LinkVisualSpec.box(t, (0.065, 0.0, 0.415), (0.032, 0.060, 0.028), P['lidar']))
    for c in caps:
        get = (lambda k, c=c: c[k] if isinstance(c, dict) else getattr(c, k))
        body = int(get('body_id'))
        bname = graph.bodies[body].name.lower() if body < len(graph.bodies) else ''
        if body in have_body and not bool(get('is_foot')):
            continue
        r = float(get('radius_m'))
        pa, pb = tuple(get('p_a')), tuple(get('p_b'))
        foot = bool(get('is_foot'))
        mat = P['rubber'] if foot else (P['white_shell'] if 'thigh' in bname or 'arm' in bname else P['dark_alu'])
        if np.linalg.norm(np.asarray(pa) - np.asarray(pb)) < 1e-9:
            V.append(LinkVisualSpec.sphere(body, pa, r, mat))
        else:
            V.append(LinkVisualSpec.capsule(body, pa, pb, r, mat))
            V.append(LinkVisualSpec.cylinder(body, pa, r * 1.15, r * 0.9, P['gunmetal'], axis='y'))
        have_body.add(body)
    for i, b in enumerate(graph.bodies):
        if i in have_body:
            continue
        V.append(LinkVisualSpec.sphere(i, tuple(b.com_local), max(float(b.collision_radius_m), 0.02), P['gunmetal']))
    return V


def _franka_visuals(graph: Any, bid: dict[str, int]) -> list[LinkVisualSpec]:
    """Authentic pearl-white / gunmetal Franka Emika Panda arm + parallel gripper visuals."""
    P = PBR_PALETTE
    V: list[LinkVisualSpec] = []
    if 'panda_link0' in bid:
        b = bid['panda_link0']
        V.append(LinkVisualSpec.cylinder(b, (0.0, 0.0, 0.04), 0.088, 0.040, P['gunmetal'], axis='z'))
        V.append(LinkVisualSpec.cylinder(b, (0.0, 0.0, 0.12), 0.068, 0.055, P['white_shell'], axis='z'))
    if 'panda_link1' in bid:
        b = bid['panda_link1']
        V.append(LinkVisualSpec.capsule(b, (0.0, 0.0, -0.175), (0.0, 0.0, 0.0), 0.060, P['white_shell']))
        V.append(LinkVisualSpec.cylinder(b, (0.0, 0.0, 0.0), 0.064, 0.028, P['gunmetal'], axis='y'))
    if 'panda_link2' in bid:
        b = bid['panda_link2']
        V.append(LinkVisualSpec.capsule(b, (0.0, -0.14, 0.0), (0.0, 0.0, 0.0), 0.054, P['white_shell']))
        V.append(LinkVisualSpec.cylinder(b, (0.0, -0.14, 0.0), 0.057, 0.018, P['amber'], axis='y'))
    if 'panda_link3' in bid:
        b = bid['panda_link3']
        V.append(LinkVisualSpec.capsule(b, (0.0, 0.0, -0.15), (0.0, 0.0, 0.0), 0.052, P['white_shell']))
        V.append(LinkVisualSpec.capsule(b, (0.0, 0.0, 0.0), (0.0825, 0.0, 0.0), 0.048, P['white_shell']))
        V.append(LinkVisualSpec.cylinder(b, (0.0825, 0.0, 0.0), 0.054, 0.028, P['gunmetal'], axis='y'))
    if 'panda_link4' in bid:
        b = bid['panda_link4']
        V.append(LinkVisualSpec.capsule(b, (0.0, 0.0, 0.0), (0.0, 0.14, 0.0), 0.048, P['white_shell']))
        V.append(LinkVisualSpec.capsule(b, (0.0, 0.14, 0.0), (-0.0825, 0.16, 0.0), 0.046, P['white_shell']))
    if 'panda_link5' in bid:
        b = bid['panda_link5']
        V.append(LinkVisualSpec.capsule(b, (0.0, 0.0, -0.22), (0.0, 0.0, 0.0), 0.044, P['white_shell']))
        V.append(LinkVisualSpec.cylinder(b, (0.0, 0.0, 0.0), 0.048, 0.024, P['gunmetal'], axis='y'))
    if 'panda_link6' in bid:
        b = bid['panda_link6']
        V.append(LinkVisualSpec.capsule(b, (0.0, 0.0, 0.0), (0.088, 0.0, 0.0), 0.042, P['white_shell']))
        V.append(LinkVisualSpec.cylinder(b, (0.088, 0.0, 0.0), 0.044, 0.018, P['amber'], axis='z'))
    if 'panda_link7' in bid:
        b = bid['panda_link7']
        V.append(LinkVisualSpec.cylinder(b, (0.0, 0.0, 0.05), 0.042, 0.045, P['gunmetal'], axis='z'))
    if 'panda_hand' in bid:
        b = bid['panda_hand']
        V.append(LinkVisualSpec.box(b, (0.0, 0.0, 0.032), (0.024, 0.098, 0.028), P['white_shell']))
        V.append(LinkVisualSpec.box(b, (0.0, 0.0, 0.056), (0.020, 0.095, 0.008), P['gunmetal']))
    for nm in ('panda_leftfinger', 'panda_rightfinger'):
        if nm in bid:
            b = bid[nm]
            V.append(LinkVisualSpec.box(b, (0.0, 0.0, 0.024), (0.0095, 0.0095, 0.024), P['dark_alu']))
            V.append(LinkVisualSpec.box(b, (0.0, 0.0, 0.038), (0.010, 0.010, 0.010), P['rubber']))
    return V


def _generic_visuals(graph: Any, bid: dict[str, int]) -> list[LinkVisualSpec]:
    P = PBR_PALETTE
    V: list[LinkVisualSpec] = []
    caps = graph.metadata.get('capsule_colliders', []) if getattr(graph, 'metadata', None) else []
    have_body = set()
    for c in caps:
        get = (lambda k, c=c: c[k] if isinstance(c, dict) else getattr(c, k))
        body = int(get('body_id'))
        have_body.add(body)
        r = float(get('radius_m'))
        pa, pb = tuple(get('p_a')), tuple(get('p_b'))
        foot = bool(get('is_foot'))
        mat = P['rubber'] if foot else (P['white_shell'] if r > 0.03 else P['gunmetal'])
        if np.linalg.norm(np.asarray(pa) - np.asarray(pb)) < 1e-9:
            V.append(LinkVisualSpec.sphere(body, pa, r, mat))
        else:
            V.append(LinkVisualSpec.capsule(body, pa, pb, r, mat))
    palette = [P['white_shell'], P['gunmetal'], P['amber'], P['teal']]
    for i, b in enumerate(graph.bodies):
        if i in have_body:
            continue
        V.append(LinkVisualSpec.sphere(i, tuple(b.com_local), max(float(b.collision_radius_m), 0.01), palette[i % 4]))
    for cs in graph.contact_sites:
        if cs.contact_mode == 'ratchet_wheel':
            V.append(LinkVisualSpec.cylinder(
                cs.owner_body, tuple(cs.local_pos), float(cs.radius_m), 0.007, P['stainless'], axis='y',
            ))
    return V


def build_robot_visuals_from_graph(
    graph: Any, *, tree: Any = None, ribbon_max_segments: int = 8, include_beams: bool = True,
) -> list[LinkVisualSpec]:
    """Clean realistic PBR visuals for a ``RigidFlexGraph``.

    Archetype dispatch (``graph.metadata['archetype']`` / ``graph.name``): Go2 (white shell / gunmetal / amber),
    ``quadruped_flex_spine`` (brushed spring-steel leaf-spring ribbons), SerpWorm (stainless strip ribbons +
    stainless ratchet wheels), humanoid / generic (capsule colliders -> capsules, feet -> rubber spheres).
    ``tree`` (``solver.tree``) supplies the interior beam-node pose rows of ``FeatherstoneGpuSolver.x``
    (rows are always graph body order, then interior beam nodes).
    """
    arche = str((graph.metadata or {}).get('archetype', '')) if getattr(graph, 'metadata', None) else ''
    name = str(getattr(graph, 'name', ''))
    bid = {b.name: i for i, b in enumerate(graph.bodies)}
    if 'go2' in arche or 'go2' in name:
        vis = _go2_visuals(graph, bid)
    elif 'flex_spine' in arche or 'flex_spine' in name:
        vis = _spine_visuals(graph, bid)
    elif 'serpworm' in arche or 'serpworm' in name:
        vis = _serpworm_visuals(graph, bid)
    elif 'panda' in arche or 'panda' in name or 'franka' in arche or 'franka' in name:
        vis = _franka_visuals(graph, bid)
    elif 'humanoid' in arche or 'humanoid' in name or 'g1' in arche or 'g1' in name:
        vis = _humanoid_visuals(graph, bid)
    else:
        vis = _generic_visuals(graph, bid)
    if include_beams and getattr(graph, 'beams', None):
        mat = PBR_PALETTE['stainless'] if 'serpworm' in (arche + name) else PBR_PALETTE['spring_steel']
        vis = vis + _beam_ribbons(graph, tree=tree, max_segments=ribbon_max_segments, material=mat)
    return vis
