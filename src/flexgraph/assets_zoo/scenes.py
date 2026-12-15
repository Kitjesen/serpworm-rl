"""Built-In Procedural 3D Scene Library for FlexGraph (``flexgraph.assets_zoo.scenes``).

Provides three ready-to-simulate industrial, indoor, and outdoor 3D scenes with zero
external asset dependencies:

  1. ``workbench`` (``build_workbench_scene``) — industrial assembly table, enclosure walls,
     tool rack, concave open-top hollow parts bin, stacked workpieces & hardware clutter.
  2. ``indoor_apartment`` (``build_indoor_apartment_scene``) — tiled room, doorway walls,
     multi-step staircase + landing, dining table & chairs, and movable household objects.
  3. ``outdoor_obstacle_course`` (``build_outdoor_obstacle_course_scene``) — up/down ramps,
     stepped stairs, rubble boulder field, narrow balance bridge, corrugated pipe rig, and
     movable obstacle debris.

Each scene returns a :class:`ProceduralSceneSpec` containing static triangle-mesh parts
(compilable directly into :class:`~flexgraph.sensors.bvh.GpuTriangleBVH`), dynamic free
rigid objects (:class:`~flexgraph.collision.shapes.CollisionShape`), lighting, camera
presets, recommended robot spawn poses, one-call ``WorldBuilder`` / ``UnifiedGpuWorld``
construction, and OpenUSD ``.usda`` export.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from flexgraph.collision.shapes import (
    BoxShape,
    CapsuleShape,
    CollisionShape,
    ConvexHullShape,
    CylinderShape,
    SphereShape,
    make_octahedron_hull,
)

__all__ = [
    'BUILTIN_SCENES',
    'SceneLightSpec',
    'SceneCameraPreset',
    'SceneStaticMeshPart',
    'SceneDynamicObject',
    'ProceduralSceneSpec',
    'build_workbench_scene',
    'build_indoor_apartment_scene',
    'build_outdoor_obstacle_course_scene',
    'list_scenes',
    'build_scene',
    'load_scene_asset',
    'scene_info',
]

BUILTIN_SCENES: tuple[str, ...] = (
    'workbench',
    'indoor_apartment',
    'outdoor_obstacle_course',
)


# ---------------------------------------------------------------------------
# Scene Specification Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SceneLightSpec:
    """Directional or ambient studio/environment light descriptor."""

    name: str
    kind: str = 'directional'  # 'directional' | 'ambient' | 'point'
    direction: tuple[float, float, float] = (0.45, -0.35, 0.82)
    color: tuple[float, float, float] = (1.0, 0.98, 0.94)
    intensity: float = 1.0
    ambient_color: tuple[float, float, float] = (0.28, 0.31, 0.36)


@dataclass(frozen=True)
class SceneCameraPreset:
    """Named camera look-at preset for headless PBR renders or viewer startup."""

    name: str
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    fov_deg: float = 55.0
    width: int = 640
    height: int = 360


def _as_np(arr: Any, dtype: Any) -> np.ndarray:
    if hasattr(arr, 'detach'):
        arr = arr.detach().cpu().numpy()
    return np.ascontiguousarray(arr, dtype=dtype)


@dataclass
class SceneStaticMeshPart:
    """Static watertight triangle mesh component compiled into the scene BVH."""

    name: str
    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray     # (F, 3) int32
    mat_id: int = 0
    color: tuple[float, float, float] = (0.72, 0.74, 0.78)
    roughness: float = 0.55
    metallic: float = 0.0
    mu: float = 0.8
    restitution: float = 0.0

    def __post_init__(self) -> None:
        self.vertices = _as_np(self.vertices, np.float32)
        self.faces = _as_np(self.faces, np.int32)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or self.vertices.shape[0] < 3:
            raise ValueError(f'Part {self.name!r}: invalid vertices shape {self.vertices.shape}')
        if self.faces.ndim != 2 or self.faces.shape[1] != 3 or self.faces.shape[0] < 1:
            raise ValueError(f'Part {self.name!r}: invalid faces shape {self.faces.shape}')
        if not np.all(np.isfinite(self.vertices)):
            raise ValueError(f'Part {self.name!r}: vertices contain NaN/Inf')


@dataclass
class SceneDynamicObject:
    """Dynamic (or fixed) free rigid body placed inside a procedural scene."""

    name: str
    shape: CollisionShape
    mass: float
    pose: tuple[float, float, float, float, float, float, float]
    mu: float = 0.75
    restitution: float = 0.05
    color: tuple[float, float, float] = (0.85, 0.45, 0.15)
    roughness: float = 0.45
    metallic: float = 0.05
    fixed: bool = False
    condim: int | None = None
    torsional_mu: float | None = None


@dataclass
class ProceduralSceneSpec:
    """Complete procedural 3D environment with static BVH, dynamic clutter, lights & cameras."""

    name: str
    category: str
    description: str
    static_parts: list[SceneStaticMeshPart]
    dynamic_objects: list[SceneDynamicObject]
    lights: list[SceneLightSpec]
    cameras: list[SceneCameraPreset]
    recommended_robots: tuple[str, ...]
    robot_spawn_poses: dict[str, tuple[float, float, float, float, float, float, float]] = field(default_factory=dict)
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    metadata: dict[str, Any] = field(default_factory=dict)

    def merged_static_mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Merge all static parts into ``(vertices [V,3] f32, faces [F,3] i32, mat_ids [F] i32)``."""
        if not self.static_parts:
            raise ValueError(f'Scene {self.name!r} has no static mesh parts')
        v_list: list[np.ndarray] = []
        f_list: list[np.ndarray] = []
        m_list: list[np.ndarray] = []
        v_off = 0
        for part in self.static_parts:
            v_list.append(part.vertices)
            f_list.append(part.faces + v_off)
            m_list.append(np.full((part.faces.shape[0],), int(part.mat_id), dtype=np.int32))
            v_off += int(part.vertices.shape[0])
        return (
            np.ascontiguousarray(np.concatenate(v_list, axis=0), dtype=np.float32),
            np.ascontiguousarray(np.concatenate(f_list, axis=0), dtype=np.int32),
            np.ascontiguousarray(np.concatenate(m_list, axis=0), dtype=np.int32),
        )

    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Return world-space ``(bounds_min, bounds_max)`` across all static mesh vertices."""
        verts, _, _ = self.merged_static_mesh()
        bmin = verts.min(axis=0)
        bmax = verts.max(axis=0)
        return (
            (round(float(bmin[0]), 4), round(float(bmin[1]), 4), round(float(bmin[2]), 4)),
            (round(float(bmax[0]), 4), round(float(bmax[1]), 4), round(float(bmax[2]), 4)),
        )

    def build_bvh(self, device: str | Any = 'cuda') -> Any:
        """Build a :class:`~flexgraph.sensors.bvh.GpuTriangleBVH` for the static environment."""
        from flexgraph.sensors.bvh import GpuTriangleBVH

        verts, faces, mat_ids = self.merged_static_mesh()
        return GpuTriangleBVH(verts, faces, mat_ids=mat_ids, device=device)

    def populate_world_builder(
        self,
        builder: Any | None = None,
        *,
        include_static_bvh: bool = True,
        include_dynamic_objects: bool = True,
        robot: Any | None = None,
        robot_name: str | None = None,
        device: str | Any = 'cuda',
    ) -> Any:
        """Populate a :class:`~flexgraph.engine.WorldBuilder` with this scene."""
        from flexgraph.engine import WorldBuilder

        wb = WorldBuilder() if builder is None else builder
        wb.set_gravity(self.gravity)

        if include_static_bvh and self.static_parts:
            bvh = self.build_bvh(device=device)
            wb.set_triangle_bvh(bvh, mu=0.8, restitution=0.0)

        if robot is not None:
            r_obj = robot
            r_label = robot_name or ''
            if isinstance(robot, str):
                from flexgraph.assets_zoo import load_zoo_robot

                r_obj = load_zoo_robot(robot)
                r_label = robot_name or robot
            spawn = self.robot_spawn_poses.get(r_label)
            wb.add_robot(r_obj, name=r_label or 'robot', root_pose=spawn)

        if include_dynamic_objects:
            for obj in self.dynamic_objects:
                extra: dict[str, Any] = {}
                if obj.condim is not None:
                    extra['condim'] = int(obj.condim)
                if obj.torsional_mu is not None:
                    extra['torsional_mu'] = float(obj.torsional_mu)
                wb.add_rigid_object(
                    obj.shape,
                    mass=obj.mass,
                    pose=obj.pose,
                    mu=obj.mu,
                    restitution=obj.restitution,
                    fixed=obj.fixed,
                    name=obj.name,
                    **extra,
                )
        return wb

    def build_world(
        self,
        *,
        batch: int = 1,
        dt: float = 0.005,
        device: str | Any = 'cuda',
        robot: Any | None = None,
        robot_name: str | None = None,
        include_dynamic_objects: bool = True,
        **build_kwargs: Any,
    ) -> Any:
        """Build a ready-to-step :class:`~flexgraph.engine.UnifiedGpuWorld` from this scene."""
        wb = self.populate_world_builder(
            include_static_bvh=True,
            include_dynamic_objects=include_dynamic_objects,
            robot=robot,
            robot_name=robot_name,
            device=device,
        )
        defaults: dict[str, Any] = {
            'batch': int(batch),
            'dt': float(dt),
            'device': device,
            'max_contacts': max(96, len(self.dynamic_objects) * 16),
            'pgs_iters': 24,
            'split_impulse': True,
            'warm_start_factor': 0.8,
        }
        defaults.update(build_kwargs)
        return wb.build(**defaults)

    def export_usda(self, path: str | Path) -> Path:
        """Export this scene to standard OpenUSD ASCII (``.usda``).

        Delegates to ``flexgraph.assets_zoo.usd_importer.export_to_usda`` if available and
        compatible, and otherwise writes a clean, standard ``UsdPhysics`` + ``UsdPreviewSurface``
        ``.usda`` file directly.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from flexgraph.assets_zoo import usd_importer  # type: ignore[attr-defined]

            fn = getattr(usd_importer, 'export_to_usda', None)
            if callable(fn):
                res = fn(self, out_path)
                if out_path.is_file() and out_path.stat().st_size > 0:
                    return Path(res) if res is not None else out_path
        except Exception:
            pass
        text = _serialize_scene_to_usda_text(self)
        out_path.write_text(text, encoding='utf-8')
        return out_path

    def summary(self) -> dict[str, Any]:
        """Return a concise JSON-serializable summary dictionary of this scene."""
        verts, faces, _ = self.merged_static_mesh()
        bmin, bmax = self.bounds()
        return {
            'name': self.name,
            'category': self.category,
            'description': self.description,
            'num_static_parts': len(self.static_parts),
            'static_part_names': [p.name for p in self.static_parts],
            'num_static_vertices': int(verts.shape[0]),
            'num_static_triangles': int(faces.shape[0]),
            'num_dynamic_objects': len(self.dynamic_objects),
            'dynamic_object_names': [o.name for o in self.dynamic_objects],
            'num_lights': len(self.lights),
            'cameras': [c.name for c in self.cameras],
            'recommended_robots': list(self.recommended_robots),
            'bounds_min': list(bmin),
            'bounds_max': list(bmax),
        }


# ---------------------------------------------------------------------------
# Procedural Watertight Mesh Primitives (Pure NumPy, Outward-Wound Triangles)
# ---------------------------------------------------------------------------
def _box_mesh(
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = [float(v) for v in center]
    hx, hy, hz = [float(v) for v in half_extents]
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],  # 0
            [cx + hx, cy - hy, cz - hz],  # 1
            [cx + hx, cy + hy, cz - hz],  # 2
            [cx - hx, cy + hy, cz - hz],  # 3
            [cx - hx, cy - hy, cz + hz],  # 4
            [cx + hx, cy - hy, cz + hz],  # 5
            [cx + hx, cy + hy, cz + hz],  # 6
            [cx - hx, cy + hy, cz + hz],  # 7
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 3, 2], [0, 2, 1],  # -Z
            [4, 5, 6], [4, 6, 7],  # +Z
            [0, 4, 7], [0, 7, 3],  # -X
            [1, 2, 6], [1, 6, 5],  # +X
            [0, 1, 5], [0, 5, 4],  # -Y
            [3, 7, 6], [3, 6, 2],  # +Y
        ],
        dtype=np.int32,
    )
    return verts, faces


def _merge_meshes(parts: Sequence[tuple[Any, Any]]) -> tuple[np.ndarray, np.ndarray]:
    vs: list[np.ndarray] = []
    fs: list[np.ndarray] = []
    off = 0
    for v, f in parts:
        v32 = _as_np(v, np.float32)
        f32 = _as_np(f, np.int32) + off
        vs.append(v32)
        fs.append(f32)
        off += int(v32.shape[0])
    return np.ascontiguousarray(np.concatenate(vs, axis=0)), np.ascontiguousarray(np.concatenate(fs, axis=0))


def _wedge_ramp_mesh(
    x_start: float,
    x_end: float,
    y_center: float,
    width: float,
    z_start: float,
    z_end: float,
    base_z: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed watertight ramp/wedge prism from ``(x_start, z_start)`` to ``(x_end, z_end)``."""
    y0 = y_center - 0.5 * width
    y1 = y_center + 0.5 * width
    zb = float(base_z)
    # 8 vertices (degenerates gracefully to a wedge if z_start == base_z or z_end == base_z; offset by 1e-4 to keep non-zero face area)
    zs = max(float(z_start), zb + 0.004)
    ze = max(float(z_end), zb + 0.004)
    verts = np.array(
        [
            [x_start, y0, zb],  # 0
            [x_end,   y0, zb],  # 1
            [x_end,   y1, zb],  # 2
            [x_start, y1, zb],  # 3
            [x_start, y0, zs],  # 4
            [x_end,   y0, ze],  # 5
            [x_end,   y1, ze],  # 6
            [x_start, y1, zs],  # 7
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 3, 2], [0, 2, 1],  # bottom
            [4, 5, 6], [4, 6, 7],  # sloped top
            [0, 4, 7], [0, 7, 3],  # -X
            [1, 2, 6], [1, 6, 5],  # +X
            [0, 1, 5], [0, 5, 4],  # -Y
            [3, 7, 6], [3, 6, 2],  # +Y
        ],
        dtype=np.int32,
    )
    return verts, faces


def _table_mesh(
    cx: float,
    cy: float,
    top_z: float,
    length_x: float,
    width_y: float,
    top_thick: float = 0.05,
    leg_half: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    parts: list[tuple[np.ndarray, np.ndarray]] = []
    parts.append(_box_mesh((cx, cy, top_z - 0.5 * top_thick), (0.5 * length_x, 0.5 * width_y, 0.5 * top_thick)))
    leg_h = max(top_z - top_thick, 0.05)
    lx = 0.5 * length_x - leg_half - 0.03
    ly = 0.5 * width_y - leg_half - 0.03
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            parts.append(_box_mesh((cx + sx * lx, cy + sy * ly, 0.5 * leg_h), (leg_half, leg_half, 0.5 * leg_h)))
    return _merge_meshes(parts)


def _chair_mesh(
    cx: float,
    cy: float,
    facing_x: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a compact watertight dining chair (seat at z=0.45 m, backrest up to 0.90 m)."""
    seat_w = 0.42
    seat_z = 0.45
    seat_t = 0.035
    parts: list[tuple[np.ndarray, np.ndarray]] = [
        _box_mesh((cx, cy, seat_z - 0.5 * seat_t), (0.5 * seat_w, 0.5 * seat_w, 0.5 * seat_t)),
    ]
    leg_h = seat_z - seat_t
    leg_r = 0.02
    off = 0.5 * seat_w - leg_r - 0.015
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            parts.append(_box_mesh((cx + sx * off, cy + sy * off, 0.5 * leg_h), (leg_r, leg_r, 0.5 * leg_h)))
    # Backrest opposite facing_x
    bx = cx - math.copysign(0.5 * seat_w - 0.02, facing_x)
    parts.append(_box_mesh((bx, cy, seat_z + 0.225), (0.02, 0.5 * seat_w, 0.225)))
    return _merge_meshes(parts)


def _hollow_bin_mesh(
    cx: float,
    cy: float,
    base_z: float,
    inner_hx: float = 0.11,
    inner_hy: float = 0.11,
    inner_h: float = 0.08,
    wall_t: float = 0.012,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a true concave open-top hollow parts bin (bottom floor + 4 thin side walls)."""
    ox = inner_hx + wall_t
    oy = inner_hy + wall_t
    parts = [
        # Bottom slab
        _box_mesh((cx, cy, base_z + 0.5 * wall_t), (ox, oy, 0.5 * wall_t)),
        # +X and -X walls
        _box_mesh((cx + inner_hx + 0.5 * wall_t, cy, base_z + wall_t + 0.5 * inner_h), (0.5 * wall_t, oy, 0.5 * inner_h)),
        _box_mesh((cx - inner_hx - 0.5 * wall_t, cy, base_z + wall_t + 0.5 * inner_h), (0.5 * wall_t, oy, 0.5 * inner_h)),
        # +Y and -Y walls
        _box_mesh((cx, cy + inner_hy + 0.5 * wall_t, base_z + wall_t + 0.5 * inner_h), (inner_hx, 0.5 * wall_t, 0.5 * inner_h)),
        _box_mesh((cx, cy - inner_hy - 0.5 * wall_t, base_z + wall_t + 0.5 * inner_h), (inner_hx, 0.5 * wall_t, 0.5 * inner_h)),
    ]
    return _merge_meshes(parts)


# ---------------------------------------------------------------------------
# Built-In Procedural 3D Scenes
# ---------------------------------------------------------------------------
def build_workbench_scene(*, seed: int = 0) -> ProceduralSceneSpec:
    """Build an industrial assembly workbench scene (table, walls, tool rack, hollow parts bin & clutter)."""
    rng = np.random.default_rng(int(seed))
    table_z = 0.75

    # Static architectural + workbench BVH geometry
    floor_v, floor_f = _box_mesh((0.35, 0.0, -0.025), (2.2, 2.2, 0.025))
    back_wall_v, back_wall_f = _box_mesh((-0.50, 0.0, 1.10), (0.04, 2.2, 1.10))
    side_wall_v, side_wall_f = _box_mesh((0.35, 1.60, 1.10), (2.2, 0.04, 1.10))
    table_v, table_f = _table_mesh(cx=0.35, cy=0.0, top_z=table_z, length_x=1.20, width_y=1.00, top_thick=0.05)

    # Pegboard tool rack along back edge of workbench (x = -0.22)
    rack_v, rack_f = _merge_meshes([
        _box_mesh((-0.22, 0.0, table_z + 0.28), (0.015, 0.46, 0.28)),
        _box_mesh((-0.17, 0.0, table_z + 0.36), (0.055, 0.44, 0.012)),  # top shelf
        _box_mesh((-0.18, -0.22, table_z + 0.20), (0.04, 0.01, 0.01)),  # hook peg 1
        _box_mesh((-0.18, 0.22, table_z + 0.20), (0.04, 0.01, 0.01)),   # hook peg 2
    ])

    # Concave open-top hollow parts bin sitting flush on the tabletop at (0.58, -0.26, table_z)
    bin_cx, bin_cy = 0.58, -0.26
    bin_v, bin_f = _hollow_bin_mesh(bin_cx, bin_cy, base_z=table_z, inner_hx=0.10, inner_hy=0.10, inner_h=0.075, wall_t=0.012)

    static_parts = [
        SceneStaticMeshPart('concrete_floor', floor_v, floor_f, mat_id=0, color=(0.56, 0.58, 0.60), roughness=0.78),
        SceneStaticMeshPart('rear_wall', back_wall_v, back_wall_f, mat_id=1, color=(0.82, 0.84, 0.86), roughness=0.85),
        SceneStaticMeshPart('side_wall', side_wall_v, side_wall_f, mat_id=1, color=(0.80, 0.82, 0.84), roughness=0.85),
        SceneStaticMeshPart('assembly_workbench', table_v, table_f, mat_id=2, color=(0.62, 0.47, 0.32), roughness=0.52),
        SceneStaticMeshPart('tool_rack', rack_v, rack_f, mat_id=3, color=(0.30, 0.34, 0.40), roughness=0.38, metallic=0.75),
        SceneStaticMeshPart('hollow_parts_bin', bin_v, bin_f, mat_id=4, color=(0.16, 0.44, 0.68), roughness=0.42),
    ]

    # Dynamic workpieces & hardware clutter (strictly non-overlapping!)
    j_xy = float(rng.uniform(-0.015, 0.015))
    hz_b = 0.024
    bin_floor_z = table_z + 0.012
    dynamic_objects = [
        # 3 stacked workpieces on tabletop right side
        SceneDynamicObject(
            name='workpiece_base',
            shape=BoxShape((0.032, 0.032, hz_b)),
            mass=0.28,
            pose=(0.48 + j_xy, 0.16, table_z + hz_b + 0.001, 0.0, 0.0, 0.0, 1.0),
            mu=0.85,
            color=(0.86, 0.36, 0.14),
            condim=4,
            torsional_mu=0.02,
        ),
        SceneDynamicObject(
            name='workpiece_mid',
            shape=BoxShape((0.026, 0.026, hz_b)),
            mass=0.22,
            pose=(0.48 + j_xy, 0.16, table_z + 3.0 * hz_b + 0.002, 0.0, 0.0, 0.0, 1.0),
            mu=0.85,
            color=(0.18, 0.64, 0.56),
            condim=4,
            torsional_mu=0.02,
        ),
        SceneDynamicObject(
            name='workpiece_top',
            shape=BoxShape((0.022, 0.022, 0.022)),
            mass=0.16,
            pose=(0.48 + j_xy, 0.16, table_z + 4.0 * hz_b + 0.022 + 0.003, 0.0, 0.0, 0.0, 1.0),
            mu=0.85,
            color=(0.90, 0.72, 0.16),
            condim=4,
            torsional_mu=0.02,
        ),
        # Precision steel pins (upright cylinders on tabletop)
        SceneDynamicObject(
            name='steel_pin_0',
            shape=CylinderShape(radius=0.016, half_height=0.038),
            mass=0.18,
            pose=(0.38, 0.02, table_z + 0.039, 0.0, 0.0, 0.0, 1.0),
            mu=0.70,
            color=(0.74, 0.77, 0.80),
            roughness=0.24,
            metallic=0.88,
        ),
        SceneDynamicObject(
            name='steel_pin_1',
            shape=CylinderShape(radius=0.016, half_height=0.038),
            mass=0.18,
            pose=(0.38, -0.06, table_z + 0.039, 0.0, 0.0, 0.0, 1.0),
            mu=0.70,
            color=(0.74, 0.77, 0.80),
            roughness=0.24,
            metallic=0.88,
        ),
        # Hardware items resting INSIDE the concave hollow parts bin cavity
        SceneDynamicObject(
            name='bin_bearing_ball',
            shape=SphereShape(0.020),
            mass=0.12,
            pose=(bin_cx - 0.03, bin_cy - 0.02, bin_floor_z + 0.022, 0.0, 0.0, 0.0, 1.0),
            mu=0.60,
            color=(0.82, 0.84, 0.88),
            roughness=0.18,
            metallic=0.92,
        ),
        SceneDynamicObject(
            name='bin_hex_nut',
            shape=BoxShape((0.018, 0.018, 0.014)),
            mass=0.10,
            pose=(bin_cx + 0.035, bin_cy + 0.03, bin_floor_z + 0.016, 0.0, 0.0, 0.0, 1.0),
            mu=0.75,
            color=(0.84, 0.56, 0.14),
            roughness=0.32,
            metallic=0.75,
        ),
        # Tool handle capsule resting horizontally on left tabletop
        SceneDynamicObject(
            name='tool_handle',
            shape=CapsuleShape(radius=0.015, half_height=0.055),
            mass=0.20,
            pose=(0.64, 0.30, table_z + 0.016, 0.0, 0.70710678, 0.0, 0.70710678),
            mu=0.75,
            color=(0.78, 0.20, 0.20),
            roughness=0.50,
        ),
    ]

    lights = [
        SceneLightSpec('overhead_key', 'directional', (0.35, -0.45, 0.82), (1.0, 0.98, 0.95), 1.15),
        SceneLightSpec('shop_fill', 'ambient', (0.0, 0.0, 1.0), (0.34, 0.37, 0.42), 0.40),
    ]
    cameras = [
        SceneCameraPreset('overview', eye=(1.55, -1.15, 1.55), target=(0.40, 0.0, 0.84), fov_deg=52.0),
        SceneCameraPreset('tabletop_closeup', eye=(1.05, -0.58, 1.14), target=(0.48, -0.02, 0.80), fov_deg=48.0),
        SceneCameraPreset('bin_inspection', eye=(0.95, -0.68, 1.08), target=(bin_cx, bin_cy, 0.79), fov_deg=45.0),
    ]

    return ProceduralSceneSpec(
        name='workbench',
        category='industrial',
        description='Industrial assembly workbench with enclosure walls, tool rack, hollow parts bin, stacked workpieces, and precision hardware.',
        static_parts=static_parts,
        dynamic_objects=dynamic_objects,
        lights=lights,
        cameras=cameras,
        recommended_robots=('franka_panda', 'allegro_hand'),
        robot_spawn_poses={
            'franka_panda': (0.0, 0.0, table_z, 0.0, 0.0, 0.0, 1.0),
            'allegro_hand': (0.32, 0.0, table_z + 0.25, 0.0, 0.0, 0.0, 1.0),
        },
        metadata={'table_height_m': table_z, 'bin_center_xy': [bin_cx, bin_cy]},
    )


def build_indoor_apartment_scene(*, seed: int = 0) -> ProceduralSceneSpec:
    """Build an indoor apartment scene (tiled room, doorway walls, stairs, dining table & chairs)."""
    from flexgraph.sensors.bvh import make_stairs_mesh

    _ = int(seed)
    # Main tiled room floor (8 m x 6 m, centered at x=2.0, y=0.0)
    floor_v, floor_f = _box_mesh((2.0, 0.0, -0.04), (4.2, 3.2, 0.04))

    # Perimeter walls (height 2.4 m)
    west_w_v, west_w_f = _box_mesh((-2.15, 0.0, 1.20), (0.05, 3.2, 1.20))
    north_w_v, north_w_f = _box_mesh((2.0, 3.15, 1.20), (4.2, 0.05, 1.20))
    south_w_v, south_w_f = _box_mesh((2.0, -3.15, 1.20), (4.2, 0.05, 1.20))

    # Interior partition wall at x=1.40 with a 1.10 m wide walk-through doorway centered at y=0.0
    door_wall_v, door_wall_f = _merge_meshes([
        _box_mesh((1.40, 1.85, 1.20), (0.06, 1.30, 1.20)),   # left jamb (+Y)
        _box_mesh((1.40, -1.85, 1.20), (0.06, 1.30, 1.20)),  # right jamb (-Y)
        _box_mesh((1.40, 0.0, 2.20), (0.06, 0.55, 0.20)),    # top lintel (clearance 2.0 m)
    ])

    # Multi-step indoor staircase on the far side of the doorway (x = 2.40 .. 4.20, y = -1.60 .. -0.20)
    st_v_raw, st_f_raw = make_stairs_mesh(
        num_steps=6, step_run=0.30, step_rise=0.08, width=1.40, start_x=2.40, base_z=0.0,
    )
    st_v = _as_np(st_v_raw, np.float32).copy()
    st_f = _as_np(st_f_raw, np.int32)
    st_v[:, 1] -= 0.90  # shift staircase into y in [-1.60, -0.20]
    landing_v, landing_f = _box_mesh((4.75, -0.90, 0.24), (0.55, 0.70, 0.24))
    stair_all_v, stair_all_f = _merge_meshes([(st_v, st_f), (landing_v, landing_f)])

    # Dining table & 2 chairs in the living area (x = 3.20, y = +1.35)
    tbl_z = 0.74
    table_v, table_f = _table_mesh(cx=3.20, cy=1.35, top_z=tbl_z, length_x=1.20, width_y=0.80, top_thick=0.045)
    chair1_v, chair1_f = _chair_mesh(cx=2.35, cy=1.35, facing_x=+1.0)
    chair2_v, chair2_f = _chair_mesh(cx=4.05, cy=1.35, facing_x=-1.0)
    chairs_v, chairs_f = _merge_meshes([(chair1_v, chair1_f), (chair2_v, chair2_f)])

    static_parts = [
        SceneStaticMeshPart('tiled_floor', floor_v, floor_f, mat_id=0, color=(0.76, 0.74, 0.70), roughness=0.58),
        SceneStaticMeshPart('west_wall', west_w_v, west_w_f, mat_id=1, color=(0.90, 0.89, 0.86), roughness=0.88),
        SceneStaticMeshPart('north_wall', north_w_v, north_w_f, mat_id=1, color=(0.88, 0.87, 0.84), roughness=0.88),
        SceneStaticMeshPart('south_wall', south_w_v, south_w_f, mat_id=1, color=(0.88, 0.87, 0.84), roughness=0.88),
        SceneStaticMeshPart('doorway_partition', door_wall_v, door_wall_f, mat_id=1, color=(0.86, 0.84, 0.80), roughness=0.84),
        SceneStaticMeshPart('indoor_staircase', stair_all_v, stair_all_f, mat_id=2, color=(0.64, 0.52, 0.40), roughness=0.55),
        SceneStaticMeshPart('dining_table', table_v, table_f, mat_id=2, color=(0.55, 0.39, 0.25), roughness=0.48),
        SceneStaticMeshPart('dining_chairs', chairs_v, chairs_f, mat_id=3, color=(0.35, 0.38, 0.44), roughness=0.62),
    ]

    dynamic_objects = [
        # Parcel box on floor near entrance
        SceneDynamicObject(
            name='parcel_box',
            shape=BoxShape((0.14, 0.12, 0.10)),
            mass=1.2,
            pose=(0.55, -0.75, 0.102, 0.0, 0.0, 0.0, 1.0),
            mu=0.75,
            color=(0.72, 0.56, 0.36),
        ),
        # Play ball on living room floor
        SceneDynamicObject(
            name='floor_ball',
            shape=SphereShape(0.095),
            mass=0.45,
            pose=(0.65, 0.90, 0.097, 0.0, 0.0, 0.0, 1.0),
            mu=0.65,
            restitution=0.55,
            color=(0.86, 0.32, 0.16),
        ),
        # Ottoman footstool cube
        SceneDynamicObject(
            name='ottoman_cube',
            shape=BoxShape((0.18, 0.18, 0.16)),
            mass=2.5,
            pose=(-0.60, 1.45, 0.162, 0.0, 0.0, 0.0, 1.0),
            mu=0.80,
            color=(0.24, 0.48, 0.54),
        ),
        # Dining tabletop mug + book + fruit sphere
        SceneDynamicObject(
            name='table_mug',
            shape=CylinderShape(radius=0.040, half_height=0.052),
            mass=0.32,
            pose=(3.05, 1.25, tbl_z + 0.053, 0.0, 0.0, 0.0, 1.0),
            mu=0.75,
            color=(0.92, 0.90, 0.86),
            roughness=0.25,
        ),
        SceneDynamicObject(
            name='table_book',
            shape=BoxShape((0.11, 0.08, 0.018)),
            mass=0.55,
            pose=(3.35, 1.45, tbl_z + 0.020, 0.0, 0.0, 0.0, 1.0),
            mu=0.75,
            color=(0.18, 0.34, 0.62),
        ),
        SceneDynamicObject(
            name='table_fruit',
            shape=SphereShape(0.038),
            mass=0.18,
            pose=(3.18, 1.52, tbl_z + 0.040, 0.0, 0.0, 0.0, 1.0),
            mu=0.65,
            color=(0.88, 0.24, 0.18),
        ),
    ]

    lights = [
        SceneLightSpec('window_sun', 'directional', (0.55, -0.25, 0.79), (1.0, 0.96, 0.90), 1.10),
        SceneLightSpec('ceiling_bounce', 'ambient', (0.0, 0.0, 1.0), (0.36, 0.36, 0.38), 0.45),
    ]
    cameras = [
        SceneCameraPreset('room_overview', eye=(-1.60, -2.50, 2.15), target=(2.10, 0.20, 0.45), fov_deg=58.0),
        SceneCameraPreset('staircase_approach', eye=(1.60, -2.35, 1.25), target=(3.20, -0.90, 0.30), fov_deg=54.0),
        SceneCameraPreset('doorway_chase', eye=(-0.95, -0.45, 0.72), target=(1.40, 0.0, 0.40), fov_deg=56.0),
    ]

    return ProceduralSceneSpec(
        name='indoor_apartment',
        category='indoor',
        description='Indoor apartment with tiled floor, doorway partition, 6-step staircase with landing, dining table & chairs, and movable household clutter.',
        static_parts=static_parts,
        dynamic_objects=dynamic_objects,
        lights=lights,
        cameras=cameras,
        recommended_robots=('unitree_go2', 'unitree_g1', 'franka_panda'),
        robot_spawn_poses={
            'unitree_go2': (0.0, 0.0, 0.36, 0.0, 0.0, 0.0, 1.0),
            'unitree_g1': (0.0, 0.0, 0.80, 0.0, 0.0, 0.0, 1.0),
            'franka_panda': (2.85, 1.35, tbl_z, 0.0, 0.0, 0.0, 1.0),
        },
        metadata={'doorway_x_m': 1.40, 'doorway_width_m': 1.10, 'table_height_m': tbl_z},
    )


def build_outdoor_obstacle_course_scene(*, seed: int = 0) -> ProceduralSceneSpec:
    """Build an outdoor obstacle course (ramps, stairs, boulder rubble, narrow balance bridge & pipe rig)."""
    from flexgraph.sensors.bvh import make_corrugated_pipe_mesh, make_rubble_field_mesh, make_stairs_mesh

    rng = np.random.default_rng(int(seed))

    # Base ground slab covering the full course (x in [-1.5, 13.5], y in [-3.0, 3.0])
    ground_v, ground_f = _box_mesh((6.0, 0.0, -0.05), (7.6, 3.2, 0.05))

    # Section 1: Up-ramp (1.4 m -> 2.8 m, rise 0.28 m), plateau (2.8 -> 3.6 m), down-ramp (3.6 -> 5.0 m)
    ramp_v, ramp_f = _merge_meshes([
        _wedge_ramp_mesh(1.40, 2.80, y_center=0.0, width=1.60, z_start=0.0, z_end=0.28, base_z=0.0),
        _box_mesh((3.20, 0.0, 0.14), (0.40, 0.80, 0.14)),
        _wedge_ramp_mesh(3.60, 5.00, y_center=0.0, width=1.60, z_start=0.28, z_end=0.0, base_z=0.0),
    ])

    # Section 2: Stepped outdoor concrete stairs (x = 5.60 .. 7.52, rise 0.08 m x 6 = 0.48 m) + down-ramp back to 0
    st_v, st_f = make_stairs_mesh(
        num_steps=6, step_run=0.32, step_rise=0.08, width=1.60, start_x=5.60, base_z=0.0,
    )
    st_down_v, st_down_f = _wedge_ramp_mesh(7.52, 8.92, y_center=0.0, width=1.60, z_start=0.48, z_end=0.0, base_z=0.0)
    stairs_v, stairs_f = _merge_meshes([(st_v, st_f), (st_down_v, st_down_f)])

    # Section 3: Boulder rubble field alongside/past stairs (x in [1.5, 5.0], y in [1.35, 2.55])
    rub_v, rub_f = make_rubble_field_mesh(
        size_x=3.5,
        size_y=1.2,
        nx=20,
        ny=10,
        height_scale=0.11,
        seed=int(seed) + 7,
        center=(3.25, 1.95, 0.0),
    )

    # Section 4: Narrow elevated balance bridge (x in [9.4, 12.6], y = 0.0, width 0.44 m, height 0.22 m)
    bridge_v, bridge_f = _merge_meshes([
        _wedge_ramp_mesh(9.40, 10.00, y_center=0.0, width=0.44, z_start=0.0, z_end=0.22, base_z=0.0),
        _box_mesh((11.00, 0.0, 0.11), (1.00, 0.22, 0.11)),
        _wedge_ramp_mesh(12.00, 12.60, y_center=0.0, width=0.44, z_start=0.22, z_end=0.0, base_z=0.0),
    ])

    # Section 5: Corrugated pipe inspection rig along south lane (y = -1.85, x = 1.60 .. 3.60)
    pipe_v, pipe_f = make_corrugated_pipe_mesh(
        length=2.0,
        radius_m=0.14,
        corrugation_amp_m=0.012,
        corrugation_freq=14.0,
        n_axial=36,
        n_radial=16,
        start_x=1.60,
        center_yz=(-1.85, 0.16),
        inward_normals=True,
    )

    static_parts = [
        SceneStaticMeshPart('outdoor_ground', ground_v, ground_f, mat_id=0, color=(0.54, 0.56, 0.50), roughness=0.86),
        SceneStaticMeshPart('slope_ramps', ramp_v, ramp_f, mat_id=1, color=(0.66, 0.65, 0.62), roughness=0.72),
        SceneStaticMeshPart('concrete_stairs', stairs_v, stairs_f, mat_id=1, color=(0.62, 0.63, 0.66), roughness=0.74),
        SceneStaticMeshPart('boulder_rubble', rub_v, rub_f, mat_id=2, color=(0.52, 0.46, 0.40), roughness=0.88),
        SceneStaticMeshPart('balance_bridge', bridge_v, bridge_f, mat_id=3, color=(0.76, 0.54, 0.22), roughness=0.58),
        SceneStaticMeshPart('corrugated_pipe_rig', pipe_v, pipe_f, mat_id=4, color=(0.24, 0.48, 0.72), roughness=0.35, metallic=0.20),
    ]

    # Movable dynamic debris / loose stepping blocks (strictly separated)
    dynamic_objects: list[SceneDynamicObject] = []
    debris_coords = [
        (0.85, -0.55),
        (1.05, 0.60),
        (5.25, -0.45),
        (5.30, 0.55),
        (9.10, -0.60),
        (9.15, 0.65),
    ]
    for i, (dx, dy) in enumerate(debris_coords):
        jx = float(rng.uniform(-0.04, 0.04))
        jy = float(rng.uniform(-0.04, 0.04))
        if i % 3 == 0:
            dynamic_objects.append(
                SceneDynamicObject(
                    name=f'rubble_block_{i}',
                    shape=BoxShape((0.08, 0.07, 0.05)),
                    mass=0.85,
                    pose=(dx + jx, dy + jy, 0.052, 0.0, 0.0, 0.0, 1.0),
                    mu=0.85,
                    color=(0.58, 0.52, 0.46),
                )
            )
        elif i % 3 == 1:
            dynamic_objects.append(
                SceneDynamicObject(
                    name=f'rubble_rock_{i}',
                    shape=make_octahedron_hull(0.075),
                    mass=0.75,
                    pose=(dx + jx, dy + jy, 0.078, 0.0, 0.0, 0.0, 1.0),
                    mu=0.85,
                    color=(0.48, 0.45, 0.42),
                )
            )
        else:
            dynamic_objects.append(
                SceneDynamicObject(
                    name=f'timber_log_{i}',
                    shape=CapsuleShape(radius=0.045, half_height=0.14),
                    mass=1.10,
                    pose=(dx + jx, dy + jy, 0.048, 0.0, 0.70710678, 0.0, 0.70710678),
                    mu=0.80,
                    color=(0.56, 0.38, 0.22),
                )
            )

    lights = [
        SceneLightSpec('daylight_sun', 'directional', (0.48, -0.40, 0.78), (1.0, 0.97, 0.91), 1.25),
        SceneLightSpec('sky_dome', 'ambient', (0.0, 0.0, 1.0), (0.38, 0.46, 0.58), 0.50),
    ]
    cameras = [
        SceneCameraPreset('course_aerial', eye=(5.50, -6.20, 4.40), target=(5.80, 0.0, 0.25), fov_deg=54.0),
        SceneCameraPreset('stairs_and_bridge', eye=(8.40, -3.40, 1.85), target=(8.80, 0.0, 0.28), fov_deg=52.0),
        SceneCameraPreset('rubble_chase', eye=(0.20, -2.10, 1.35), target=(3.20, 0.60, 0.18), fov_deg=55.0),
    ]

    return ProceduralSceneSpec(
        name='outdoor_obstacle_course',
        category='outdoor',
        description='Outdoor locomotion obstacle course featuring up/down ramps, 6-step concrete stairs, boulder rubble field, narrow balance bridge, corrugated pipe rig, and dynamic debris.',
        static_parts=static_parts,
        dynamic_objects=dynamic_objects,
        lights=lights,
        cameras=cameras,
        recommended_robots=('unitree_go2', 'unitree_g1', 'serpworm'),
        robot_spawn_poses={
            'unitree_go2': (0.0, 0.0, 0.36, 0.0, 0.0, 0.0, 1.0),
            'unitree_g1': (0.0, 0.0, 0.80, 0.0, 0.0, 0.0, 1.0),
            'serpworm': (1.65, -1.85, 0.16, 0.0, 0.0, 0.0, 1.0),
        },
        metadata={'course_length_m': 12.6, 'bridge_width_m': 0.44},
    )


# ---------------------------------------------------------------------------
# Built-In OpenUSD ASCII (.usda) Serializer Fallback
# ---------------------------------------------------------------------------
def _fmt_vec3(v: Sequence[float]) -> str:
    return f'({float(v[0]):.6f}, {float(v[1]):.6f}, {float(v[2]):.6f})'


def _fmt_quat_wxyz(q_xyzw: Sequence[float]) -> str:
    return f'({float(q_xyzw[3]):.6f}, {float(q_xyzw[0]):.6f}, {float(q_xyzw[1]):.6f}, {float(q_xyzw[2]):.6f})'


def _sanitize_usd_ident(name: str) -> str:
    out = ''.join(ch if (ch.isalnum() or ch == '_') else '_' for ch in str(name))
    if not out or out[0].isdigit():
        out = f'p_{out}'
    return out


def _serialize_scene_to_usda_text(scene: ProceduralSceneSpec) -> str:
    """Serialize a :class:`ProceduralSceneSpec` into standard OpenUSD ASCII (``.usda``)."""
    lines: list[str] = [
        '#usda 1.0',
        '(',
        f'    defaultPrim = "{_sanitize_usd_ident(scene.name)}"',
        '    metersPerUnit = 1',
        '    upAxis = "Z"',
        ')',
        '',
        f'def Xform "{_sanitize_usd_ident(scene.name)}"',
        '{',
        '    def Scope "Looks"',
        '    {',
    ]

    # Emit UsdPreviewSurface material per static part & dynamic object
    mat_idx = 0
    static_mats: list[str] = []
    for part in scene.static_parts:
        mname = f'Mat_{mat_idx}_{_sanitize_usd_ident(part.name)}'
        static_mats.append(mname)
        mat_idx += 1
        lines.extend([
            f'        def Material "{mname}"',
            '        {',
            f'            token outputs:surface.connect = </{_sanitize_usd_ident(scene.name)}/Looks/{mname}/Shader.outputs:surface>',
            '            def Shader "Shader"',
            '            {',
            '                uniform token info:id = "UsdPreviewSurface"',
            f'                color3f inputs:diffuseColor = {_fmt_vec3(part.color)}',
            f'                float inputs:metallic = {float(part.metallic):.4f}',
            f'                float inputs:roughness = {float(part.roughness):.4f}',
            '                token outputs:surface',
            '            }',
            '        }',
        ])
    lines.append('    }')
    lines.append('')
    lines.append('    def Xform "StaticGeometry"')
    lines.append('    {')

    for part, mname in zip(scene.static_parts, static_mats):
        pname = _sanitize_usd_ident(part.name)
        pts_str = ', '.join(_fmt_vec3(p) for p in part.vertices)
        fvc_str = ', '.join(['3'] * int(part.faces.shape[0]))
        fvi_str = ', '.join(str(int(idx)) for idx in part.faces.reshape(-1))
        lines.extend([
            f'        def Mesh "{pname}" (',
            '            prepend apiSchemas = ["UsdPhysicsCollisionAPI"]',
            '        )',
            '        {',
            f'            int[] faceVertexCounts = [{fvc_str}]',
            f'            int[] faceVertexIndices = [{fvi_str}]',
            f'            point3f[] points = [{pts_str}]',
            f'            rel material:binding = </{_sanitize_usd_ident(scene.name)}/Looks/{mname}>',
            '        }',
        ])
    lines.append('    }')
    lines.append('')
    lines.append('    def Xform "DynamicObjects"')
    lines.append('    {')

    for obj in scene.dynamic_objects:
        oname = _sanitize_usd_ident(obj.name)
        pos = obj.pose[:3]
        quat = obj.pose[3:7]
        apis = ['"UsdPhysicsCollisionAPI"']
        if not obj.fixed and obj.mass > 0.0:
            apis.insert(0, '"UsdPhysicsRigidBodyAPI"')
            apis.append('"UsdPhysicsMassAPI"')
        api_str = ', '.join(apis)
        sh = obj.shape
        if isinstance(sh, BoxShape):
            hx, hy, hz = [float(v) for v in sh.half_extents]
            prim_type = 'Cube'
            geom_lines = [
                '            double size = 2.0',
                f'            float3 xformOp:scale = ({hx:.6f}, {hy:.6f}, {hz:.6f})',
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]',
            ]
        elif isinstance(sh, SphereShape):
            prim_type = 'Sphere'
            geom_lines = [
                f'            double radius = {float(sh.radius):.6f}',
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
            ]
        elif isinstance(sh, CylinderShape):
            prim_type = 'Cylinder'
            geom_lines = [
                f'            double radius = {float(sh.radius):.6f}',
                f'            double height = {2.0 * float(sh.half_height):.6f}',
                '            uniform token axis = "Z"',
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
            ]
        elif isinstance(sh, CapsuleShape):
            prim_type = 'Capsule'
            geom_lines = [
                f'            double radius = {float(sh.radius):.6f}',
                f'            double height = {2.0 * float(sh.half_height):.6f}',
                '            uniform token axis = "Z"',
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
            ]
        elif isinstance(sh, ConvexHullShape):
            prim_type = 'Mesh'
            pts_str = ', '.join(_fmt_vec3(p) for p in sh.vertices)
            faces_list = [list(f) for f in sh.faces]
            fvc_str = ', '.join(str(len(f)) for f in faces_list)
            fvi_str = ', '.join(str(int(idx)) for f in faces_list for idx in f)
            geom_lines = [
                f'            int[] faceVertexCounts = [{fvc_str}]',
                f'            int[] faceVertexIndices = [{fvi_str}]',
                f'            point3f[] points = [{pts_str}]',
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
            ]
        else:
            prim_type = 'Sphere'
            geom_lines = [
                '            double radius = 0.05',
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
            ]

        lines.extend([
            f'        def {prim_type} "{oname}" (',
            f'            prepend apiSchemas = [{api_str}]',
            '        )',
            '        {',
            f'            double3 xformOp:translate = {_fmt_vec3(pos)}',
            f'            quatf xformOp:orient = {_fmt_quat_wxyz(quat)}',
            f'            float physics:mass = {float(obj.mass):.6f}',
            *geom_lines,
            '        }',
        ])

    lines.append('    }')
    lines.append('}')
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------
# Registry & Lookup Helpers
# ---------------------------------------------------------------------------
_SCENE_BUILDERS = {
    'workbench': build_workbench_scene,
    'indoor_apartment': build_indoor_apartment_scene,
    'outdoor_obstacle_course': build_outdoor_obstacle_course_scene,
}


def list_scenes() -> list[str]:
    """Return all built-in procedural 3D scene names."""
    return list(BUILTIN_SCENES)


def build_scene(name: str, **kwargs: Any) -> ProceduralSceneSpec:
    """Build a named procedural 3D scene from :data:`BUILTIN_SCENES`."""
    key = str(name).strip().lower()
    if key not in _SCENE_BUILDERS:
        raise KeyError(f'Unknown procedural scene {name!r}; available: {list(BUILTIN_SCENES)}')
    return _SCENE_BUILDERS[key](**kwargs)


load_scene_asset = build_scene


def scene_info(name: str) -> dict[str, Any]:
    """Return metadata & geometry summary for a named procedural 3D scene."""
    return build_scene(name).summary()
