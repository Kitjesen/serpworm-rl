"""Declarative JSON/YAML Scene Serialization and ``UnifiedGpuWorld`` Builder (``flexgraph.scene_io``).

Provides a strictly validated, versioned dataclass schema (``version == "flexgraph_scene_v1"``)
for multi-physics FlexGraph scenes combining:

* Articulated robots (from ``assets_zoo``, industrial URDF/MJCF files, or built-in archetypes)
  with optional bilateral loop/mimic equalities, self-collision, and 2nd-order brushless actuators,
* Dynamic free rigid objects (``box``, ``sphere``, ``capsule``, ``cylinder``, ``convex_hull``),
* Terrain worlds (``ComposableSDFWorld`` analytical terrain and/or ``GpuTriangleBVH`` triangle meshes),
* Optional two-way coupled continuum media (SPH fluid, MLS-MPM soil, DEM granular, Neo-Hookean SoftTet, cloth),
* Optional native NVRTC ``GpuPbrCamera`` rendering attachment.

Public API:
  * Schema dataclasses: ``SceneConfig``, ``RobotPlacementCfg``, ``RigidObjectPlacementCfg``,
    ``TerrainSceneCfg``, ``ContinuumSceneCfg``, ``CameraSceneCfg``
  * Serialization & validation: ``save_scene``, ``load_scene``, ``scene_to_dict``,
    ``scene_from_dict``, ``validate_scene_config``, ``SceneValidationError``
  * World construction & presets: ``build_world_from_scene``, ``make_preset_scene``,
    ``list_preset_scenes``, ``PRESET_SCENES``
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

__all__ = [
    'SCENE_SCHEMA_VERSION',
    'PRESET_SCENES',
    'SceneValidationError',
    'RobotPlacementCfg',
    'RigidObjectPlacementCfg',
    'TerrainSceneCfg',
    'ContinuumSceneCfg',
    'CameraSceneCfg',
    'SceneConfig',
    'list_preset_scenes',
    'make_preset_scene',
    'validate_scene_config',
    'scene_to_dict',
    'scene_from_dict',
    'save_scene',
    'load_scene',
    'build_world_from_scene',
    'build_unified_world',
]

SCENE_SCHEMA_VERSION: str = 'flexgraph_scene_v1'

_VALID_ROBOT_SOURCES = frozenset(('zoo', 'urdf', 'mjcf', 'archetype'))
_VALID_OBJECT_SHAPES = frozenset(('box', 'sphere', 'capsule', 'cylinder', 'convex_hull'))
_VALID_TERRAIN_KINDS = frozenset((
    'flat',
    'rough',
    'stairs',
    'stairs_bvh',
    'box_table',
    'fluid_tank',
    'pipe_bvh',
    'mesh_bvh',
    'none',
))
_VALID_CONTINUUM_KINDS = frozenset(('sph', 'mpm_soil', 'dem', 'soft_tet', 'cloth'))
_VALID_CAMERA_MODES = frozenset(('fast', 'quality'))


class SceneValidationError(ValueError):
    """Raised when a declarative scene configuration violates the ``flexgraph_scene_v1`` schema."""


# ---------------------------------------------------------------------------
# Dataclass Schema
# ---------------------------------------------------------------------------
@dataclass
class RobotPlacementCfg:
    """Articulated robot placement and physics/actuator options."""

    name: str = 'robot'
    source: str = 'zoo'  # 'zoo' | 'urdf' | 'mjcf' | 'archetype'
    asset: str = 'unitree_go2'
    position: tuple[float, float, float] | None = None
    quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    fixed_base: bool | None = None
    use_equalities: bool = True
    self_collision: bool = False
    self_collision_pairs: list[tuple[int, int]] = field(default_factory=list)
    use_brushless_actuators: bool = False
    actuator_cfg: dict[str, Any] = field(default_factory=dict)
    joint_targets: dict[str, float] = field(default_factory=dict)
    load_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class RigidObjectPlacementCfg:
    """Dynamic or static free rigid body object specification."""

    name: str = 'box_0'
    shape: str = 'box'  # 'box' | 'sphere' | 'capsule' | 'cylinder' | 'convex_hull'
    half_extents: tuple[float, float, float] = (0.06, 0.06, 0.06)
    radius: float = 0.05
    half_height: float = 0.05
    hull_points: list[tuple[float, float, float]] = field(default_factory=list)
    mass: float = 1.0
    position: tuple[float, float, float] = (0.55, 0.0, 0.08)
    quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    mu: float = 0.7
    restitution: float = 0.1
    fixed: bool = False
    color: tuple[float, float, float] = (0.85, 0.45, 0.15)


@dataclass
class TerrainSceneCfg:
    """Analytical SDF and/or triangle-mesh BVH terrain specification."""

    kind: str = 'flat'
    z_offset: float = 0.0
    slope_x: float = 0.0
    slope_y: float = 0.0
    rough_amp_m: float = 0.03
    rough_kx: float = 3.2
    rough_ky: float = 2.8
    stair_start_x: float = 0.70
    stair_width_x: float = 0.30
    stair_height_z: float = 0.075
    stair_num_steps: int = 5
    stair_width_y: float = 2.4
    table_center: tuple[float, float, float] = (0.50, 0.0, 0.20)
    table_half_extents: tuple[float, float, float] = (0.35, 0.45, 0.20)
    tank_x_range: tuple[float, float] = (-0.65, 0.65)
    tank_y_range: tuple[float, float] = (-0.50, 0.50)
    tank_wall_height: float = 0.60
    mesh_path: str = ''
    mesh_scale: float = 1.0
    extra_boxes: list[dict[str, Any]] = field(default_factory=list)
    use_bvh: bool = False


@dataclass
class ContinuumSceneCfg:
    """Coupled multi-physics continuum medium (SPH fluid, MLS-MPM soil, DEM, SoftTet, cloth)."""

    kind: str = 'sph'  # 'sph' | 'mpm_soil' | 'dem' | 'soft_tet' | 'cloth'
    name: str = 'continuum_0'
    x_range: tuple[float, float] = (-0.30, 0.30)
    y_range: tuple[float, float] = (-0.25, 0.25)
    z_range: tuple[float, float] = (0.03, 0.15)
    spacing: float = 0.06
    density: float = 1000.0
    youngs_modulus: float = 5.0e4
    poisson_ratio: float = 0.35
    tet_divs: tuple[int, int, int] = (3, 3, 3)
    tet_center: tuple[float, float, float] = (0.45, 0.0, 0.14)
    tet_size: tuple[float, float, float] = (0.12, 0.12, 0.12)
    substeps: int = 4
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class CameraSceneCfg:
    """Optional native NVRTC ``GpuPbrCamera`` configuration attached to the built world."""

    enabled: bool = False
    width: int = 320
    height: int = 180
    fov_y_deg: float = 48.0
    eye: tuple[float, float, float] = (1.5, -1.35, 0.85)
    target: tuple[float, float, float] = (0.0, 0.0, 0.25)
    mode: str = 'fast'  # 'fast' | 'quality'


@dataclass
class SceneConfig:
    """Top-level declarative FlexGraph multi-physics scene configuration."""

    version: str = SCENE_SCHEMA_VERSION
    name: str = 'flexgraph_scene'
    description: str = ''
    dt: float = 0.005
    substeps: int = 1
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    pgs_iters: int = 12
    robots: list[RobotPlacementCfg] = field(default_factory=list)
    rigid_objects: list[RigidObjectPlacementCfg] = field(default_factory=list)
    terrain: TerrainSceneCfg = field(default_factory=TerrainSceneCfg)
    continuum: list[ContinuumSceneCfg] = field(default_factory=list)
    camera: CameraSceneCfg = field(default_factory=CameraSceneCfg)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Strict Validation & Conversion Helpers
# ---------------------------------------------------------------------------
def _check_finite_float(val: Any, path: str, *, positive: bool = False, non_negative: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SceneValidationError(f'{path}: expected finite number, got {type(val).__name__}')
    f = float(val)
    if not math.isfinite(f):
        raise SceneValidationError(f'{path}: value must be finite, got {val!r}')
    if positive and f <= 0.0:
        raise SceneValidationError(f'{path}: must be > 0, got {f}')
    if non_negative and f < 0.0:
        raise SceneValidationError(f'{path}: must be >= 0, got {f}')
    return f


def _check_int(val: Any, path: str, *, min_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise SceneValidationError(f'{path}: expected integer, got {type(val).__name__}')
    if min_val is not None and val < min_val:
        raise SceneValidationError(f'{path}: must be >= {min_val}, got {val}')
    return int(val)


def _check_bool(val: Any, path: str) -> bool:
    if not isinstance(val, bool):
        raise SceneValidationError(f'{path}: expected boolean, got {type(val).__name__}')
    return bool(val)


def _check_vec(
    val: Any,
    n: int,
    path: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
) -> tuple[float, ...]:
    if not isinstance(val, (list, tuple)) or len(val) != n:
        raise SceneValidationError(f'{path}: expected {n}-element sequence, got {val!r}')
    return tuple(
        _check_finite_float(v, f'{path}[{i}]', positive=positive, non_negative=non_negative)
        for i, v in enumerate(val)
    )


def _check_quat(val: Any, path: str) -> tuple[float, float, float, float]:
    q = _check_vec(val, 4, path)
    norm = math.sqrt(sum(c * c for c in q))
    if norm < 1e-8:
        raise SceneValidationError(f'{path}: quaternion has near-zero norm ({norm})')
    return (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm)


def _check_range2(val: Any, path: str) -> tuple[float, float]:
    r = _check_vec(val, 2, path)
    if r[1] <= r[0]:
        raise SceneValidationError(f'{path}: upper bound must exceed lower bound, got {r}')
    return (r[0], r[1])


def _check_unknown_keys(raw: Mapping[str, Any], allowed: frozenset[str], path: str) -> None:
    extra = sorted(set(raw.keys()) - allowed)
    if extra:
        raise SceneValidationError(f'{path}: unknown schema field(s): {extra}')


def _field_names(dc_cls: type) -> frozenset[str]:
    return frozenset(f.name for f in fields(dc_cls))


_ROBOT_FIELDS = _field_names(RobotPlacementCfg)
_OBJ_FIELDS = _field_names(RigidObjectPlacementCfg)
_TERRAIN_FIELDS = _field_names(TerrainSceneCfg)
_CONT_FIELDS = _field_names(ContinuumSceneCfg)
_CAM_FIELDS = _field_names(CameraSceneCfg)
_SCENE_FIELDS = _field_names(SceneConfig)


def _parse_robot(raw: Any, idx: int) -> RobotPlacementCfg:
    p = f'robots[{idx}]'
    if isinstance(raw, RobotPlacementCfg):
        d = scene_to_dict(raw)
    elif isinstance(raw, Mapping):
        _check_unknown_keys(raw, _ROBOT_FIELDS, p)
        d = dict(raw)
    else:
        raise SceneValidationError(f'{p}: expected mapping or RobotPlacementCfg')

    name = str(d.get('name', f'robot_{idx}')).strip()
    if not name:
        raise SceneValidationError(f'{p}.name: must be non-empty')
    source = str(d.get('source', 'zoo')).strip().lower()
    if source not in _VALID_ROBOT_SOURCES:
        raise SceneValidationError(f'{p}.source: invalid {source!r}; expected one of {sorted(_VALID_ROBOT_SOURCES)}')
    asset = str(d.get('asset', '')).strip()
    if not asset:
        raise SceneValidationError(f'{p}.asset: must be non-empty')

    pos_raw = d.get('position', None)
    pos = None if pos_raw is None else _check_vec(pos_raw, 3, f'{p}.position')
    quat = _check_quat(d.get('quat_xyzw', (0.0, 0.0, 0.0, 1.0)), f'{p}.quat_xyzw')

    fb_raw = d.get('fixed_base', None)
    fixed_base = None if fb_raw is None else _check_bool(fb_raw, f'{p}.fixed_base')
    use_eq = _check_bool(d.get('use_equalities', True), f'{p}.use_equalities')
    self_col = _check_bool(d.get('self_collision', False), f'{p}.self_collision')

    pairs_raw = d.get('self_collision_pairs', [])
    if not isinstance(pairs_raw, (list, tuple)):
        raise SceneValidationError(f'{p}.self_collision_pairs: expected list of [a, b] pairs')
    pairs: list[tuple[int, int]] = []
    for k, pair in enumerate(pairs_raw):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise SceneValidationError(f'{p}.self_collision_pairs[{k}]: expected 2-int pair')
        a = _check_int(pair[0], f'{p}.self_collision_pairs[{k}][0]', min_val=0)
        b = _check_int(pair[1], f'{p}.self_collision_pairs[{k}][1]', min_val=0)
        pairs.append((a, b))

    use_bldc = _check_bool(d.get('use_brushless_actuators', False), f'{p}.use_brushless_actuators')
    act_cfg = d.get('actuator_cfg', {})
    if not isinstance(act_cfg, Mapping):
        raise SceneValidationError(f'{p}.actuator_cfg: expected mapping')
    j_tgts_raw = d.get('joint_targets', {})
    if not isinstance(j_tgts_raw, Mapping):
        raise SceneValidationError(f'{p}.joint_targets: expected mapping')
    j_tgts = {str(k): _check_finite_float(v, f'{p}.joint_targets[{k!r}]') for k, v in j_tgts_raw.items()}
    load_kw = d.get('load_kwargs', {})
    if not isinstance(load_kw, Mapping):
        raise SceneValidationError(f'{p}.load_kwargs: expected mapping')

    return RobotPlacementCfg(
        name=name,
        source=source,
        asset=asset,
        position=pos,  # type: ignore[arg-type]
        quat_xyzw=quat,
        fixed_base=fixed_base,
        use_equalities=use_eq,
        self_collision=self_col,
        self_collision_pairs=pairs,
        use_brushless_actuators=use_bldc,
        actuator_cfg=dict(act_cfg),
        joint_targets=j_tgts,
        load_kwargs=dict(load_kw),
    )


def _parse_object(raw: Any, idx: int) -> RigidObjectPlacementCfg:
    p = f'rigid_objects[{idx}]'
    if isinstance(raw, RigidObjectPlacementCfg):
        d = scene_to_dict(raw)
    elif isinstance(raw, Mapping):
        _check_unknown_keys(raw, _OBJ_FIELDS, p)
        d = dict(raw)
    else:
        raise SceneValidationError(f'{p}: expected mapping or RigidObjectPlacementCfg')

    name = str(d.get('name', f'object_{idx}')).strip()
    if not name:
        raise SceneValidationError(f'{p}.name: must be non-empty')
    shape = str(d.get('shape', 'box')).strip().lower()
    if shape not in _VALID_OBJECT_SHAPES:
        raise SceneValidationError(f'{p}.shape: invalid {shape!r}; expected one of {sorted(_VALID_OBJECT_SHAPES)}')

    he = _check_vec(d.get('half_extents', (0.06, 0.06, 0.06)), 3, f'{p}.half_extents', positive=True)
    radius = _check_finite_float(d.get('radius', 0.05), f'{p}.radius', positive=True)
    half_h = _check_finite_float(d.get('half_height', 0.05), f'{p}.half_height', positive=True)

    hp_raw = d.get('hull_points', [])
    if not isinstance(hp_raw, (list, tuple)):
        raise SceneValidationError(f'{p}.hull_points: expected list of 3D points')
    hull_pts = [tuple(_check_vec(pt, 3, f'{p}.hull_points[{k}]')) for k, pt in enumerate(hp_raw)]
    if shape == 'convex_hull' and len(hull_pts) < 4:
        raise SceneValidationError(f'{p}.hull_points: convex_hull requires at least 4 points, got {len(hull_pts)}')

    mass = _check_finite_float(d.get('mass', 1.0), f'{p}.mass', positive=True)
    pos = _check_vec(d.get('position', (0.55, 0.0, 0.08)), 3, f'{p}.position')
    quat = _check_quat(d.get('quat_xyzw', (0.0, 0.0, 0.0, 1.0)), f'{p}.quat_xyzw')
    mu = _check_finite_float(d.get('mu', 0.7), f'{p}.mu', non_negative=True)
    rest = _check_finite_float(d.get('restitution', 0.1), f'{p}.restitution', non_negative=True)
    if rest > 1.0:
        raise SceneValidationError(f'{p}.restitution: must be <= 1.0, got {rest}')
    fixed = _check_bool(d.get('fixed', False), f'{p}.fixed')
    color = _check_vec(d.get('color', (0.85, 0.45, 0.15)), 3, f'{p}.color', non_negative=True)

    return RigidObjectPlacementCfg(
        name=name,
        shape=shape,
        half_extents=he,  # type: ignore[arg-type]
        radius=radius,
        half_height=half_h,
        hull_points=hull_pts,  # type: ignore[arg-type]
        mass=mass,
        position=pos,  # type: ignore[arg-type]
        quat_xyzw=quat,
        mu=mu,
        restitution=rest,
        fixed=fixed,
        color=color,  # type: ignore[arg-type]
    )


def _parse_terrain(raw: Any) -> TerrainSceneCfg:
    p = 'terrain'
    if isinstance(raw, TerrainSceneCfg):
        d = scene_to_dict(raw)
    elif isinstance(raw, Mapping):
        _check_unknown_keys(raw, _TERRAIN_FIELDS, p)
        d = dict(raw)
    else:
        raise SceneValidationError(f'{p}: expected mapping or TerrainSceneCfg')

    kind = str(d.get('kind', 'flat')).strip().lower()
    if kind not in _VALID_TERRAIN_KINDS:
        raise SceneValidationError(f'{p}.kind: invalid {kind!r}; expected one of {sorted(_VALID_TERRAIN_KINDS)}')

    mesh_path = str(d.get('mesh_path', '')).strip()
    if kind == 'mesh_bvh' and not mesh_path:
        raise SceneValidationError(f'{p}.mesh_path: required when terrain.kind == "mesh_bvh"')

    extra_boxes_raw = d.get('extra_boxes', [])
    if not isinstance(extra_boxes_raw, (list, tuple)):
        raise SceneValidationError(f'{p}.extra_boxes: expected list of box dicts')
    extra_boxes: list[dict[str, Any]] = []
    for k, bx in enumerate(extra_boxes_raw):
        if not isinstance(bx, Mapping):
            raise SceneValidationError(f'{p}.extra_boxes[{k}]: expected mapping')
        _check_unknown_keys(bx, frozenset(('center', 'half_extents', 'mat_id')), f'{p}.extra_boxes[{k}]')
        ctr = list(_check_vec(bx.get('center', (0.0, 0.0, 0.0)), 3, f'{p}.extra_boxes[{k}].center'))
        he = list(_check_vec(bx.get('half_extents', (0.1, 0.1, 0.1)), 3, f'{p}.extra_boxes[{k}].half_extents', positive=True))
        mat_id = _check_int(bx.get('mat_id', 0), f'{p}.extra_boxes[{k}].mat_id', min_val=0)
        extra_boxes.append({'center': ctr, 'half_extents': he, 'mat_id': mat_id})

    return TerrainSceneCfg(
        kind=kind,
        z_offset=_check_finite_float(d.get('z_offset', 0.0), f'{p}.z_offset'),
        slope_x=_check_finite_float(d.get('slope_x', 0.0), f'{p}.slope_x'),
        slope_y=_check_finite_float(d.get('slope_y', 0.0), f'{p}.slope_y'),
        rough_amp_m=_check_finite_float(d.get('rough_amp_m', 0.03), f'{p}.rough_amp_m', non_negative=True),
        rough_kx=_check_finite_float(d.get('rough_kx', 3.2), f'{p}.rough_kx', non_negative=True),
        rough_ky=_check_finite_float(d.get('rough_ky', 2.8), f'{p}.rough_ky', non_negative=True),
        stair_start_x=_check_finite_float(d.get('stair_start_x', 0.70), f'{p}.stair_start_x'),
        stair_width_x=_check_finite_float(d.get('stair_width_x', 0.30), f'{p}.stair_width_x', positive=True),
        stair_height_z=_check_finite_float(d.get('stair_height_z', 0.075), f'{p}.stair_height_z', positive=True),
        stair_num_steps=_check_int(d.get('stair_num_steps', 5), f'{p}.stair_num_steps', min_val=1),
        stair_width_y=_check_finite_float(d.get('stair_width_y', 2.4), f'{p}.stair_width_y', positive=True),
        table_center=_check_vec(d.get('table_center', (0.50, 0.0, 0.20)), 3, f'{p}.table_center'),  # type: ignore[arg-type]
        table_half_extents=_check_vec(d.get('table_half_extents', (0.35, 0.45, 0.20)), 3, f'{p}.table_half_extents', positive=True),  # type: ignore[arg-type]
        tank_x_range=_check_range2(d.get('tank_x_range', (-0.65, 0.65)), f'{p}.tank_x_range'),
        tank_y_range=_check_range2(d.get('tank_y_range', (-0.50, 0.50)), f'{p}.tank_y_range'),
        tank_wall_height=_check_finite_float(d.get('tank_wall_height', 0.60), f'{p}.tank_wall_height', positive=True),
        mesh_path=mesh_path,
        mesh_scale=_check_finite_float(d.get('mesh_scale', 1.0), f'{p}.mesh_scale', positive=True),
        extra_boxes=extra_boxes,
        use_bvh=_check_bool(d.get('use_bvh', False), f'{p}.use_bvh'),
    )


def _parse_continuum(raw: Any, idx: int) -> ContinuumSceneCfg:
    p = f'continuum[{idx}]'
    if isinstance(raw, ContinuumSceneCfg):
        d = scene_to_dict(raw)
    elif isinstance(raw, Mapping):
        _check_unknown_keys(raw, _CONT_FIELDS, p)
        d = dict(raw)
    else:
        raise SceneValidationError(f'{p}: expected mapping or ContinuumSceneCfg')

    kind = str(d.get('kind', 'sph')).strip().lower()
    if kind not in _VALID_CONTINUUM_KINDS:
        raise SceneValidationError(f'{p}.kind: invalid {kind!r}; expected one of {sorted(_VALID_CONTINUUM_KINDS)}')
    name = str(d.get('name', f'continuum_{idx}')).strip()
    if not name:
        raise SceneValidationError(f'{p}.name: must be non-empty')

    nu = _check_finite_float(d.get('poisson_ratio', 0.35), f'{p}.poisson_ratio')
    if not (-0.99 < nu < 0.499):
        raise SceneValidationError(f'{p}.poisson_ratio: must be in (-0.99, 0.499), got {nu}')

    divs_raw = d.get('tet_divs', (3, 3, 3))
    if not isinstance(divs_raw, (list, tuple)) or len(divs_raw) != 3:
        raise SceneValidationError(f'{p}.tet_divs: expected 3-int tuple')
    tet_divs = (
        _check_int(divs_raw[0], f'{p}.tet_divs[0]', min_val=1),
        _check_int(divs_raw[1], f'{p}.tet_divs[1]', min_val=1),
        _check_int(divs_raw[2], f'{p}.tet_divs[2]', min_val=1),
    )

    extra = d.get('extra', {})
    if not isinstance(extra, Mapping):
        raise SceneValidationError(f'{p}.extra: expected mapping')

    return ContinuumSceneCfg(
        kind=kind,
        name=name,
        x_range=_check_range2(d.get('x_range', (-0.30, 0.30)), f'{p}.x_range'),
        y_range=_check_range2(d.get('y_range', (-0.25, 0.25)), f'{p}.y_range'),
        z_range=_check_range2(d.get('z_range', (0.03, 0.15)), f'{p}.z_range'),
        spacing=_check_finite_float(d.get('spacing', 0.06), f'{p}.spacing', positive=True),
        density=_check_finite_float(d.get('density', 1000.0), f'{p}.density', positive=True),
        youngs_modulus=_check_finite_float(d.get('youngs_modulus', 5.0e4), f'{p}.youngs_modulus', positive=True),
        poisson_ratio=nu,
        tet_divs=tet_divs,
        tet_center=_check_vec(d.get('tet_center', (0.45, 0.0, 0.14)), 3, f'{p}.tet_center'),  # type: ignore[arg-type]
        tet_size=_check_vec(d.get('tet_size', (0.12, 0.12, 0.12)), 3, f'{p}.tet_size', positive=True),  # type: ignore[arg-type]
        substeps=_check_int(d.get('substeps', 4), f'{p}.substeps', min_val=1),
        extra=dict(extra),
    )


def _parse_camera(raw: Any) -> CameraSceneCfg:
    p = 'camera'
    if isinstance(raw, CameraSceneCfg):
        d = scene_to_dict(raw)
    elif isinstance(raw, Mapping):
        _check_unknown_keys(raw, _CAM_FIELDS, p)
        d = dict(raw)
    else:
        raise SceneValidationError(f'{p}: expected mapping or CameraSceneCfg')

    fov = _check_finite_float(d.get('fov_y_deg', 48.0), f'{p}.fov_y_deg', positive=True)
    if fov >= 179.0:
        raise SceneValidationError(f'{p}.fov_y_deg: must be < 179.0, got {fov}')
    mode = str(d.get('mode', 'fast')).strip().lower()
    if mode not in _VALID_CAMERA_MODES:
        raise SceneValidationError(f'{p}.mode: invalid {mode!r}; expected one of {sorted(_VALID_CAMERA_MODES)}')

    return CameraSceneCfg(
        enabled=_check_bool(d.get('enabled', False), f'{p}.enabled'),
        width=_check_int(d.get('width', 320), f'{p}.width', min_val=8),
        height=_check_int(d.get('height', 180), f'{p}.height', min_val=8),
        fov_y_deg=fov,
        eye=_check_vec(d.get('eye', (1.5, -1.35, 0.85)), 3, f'{p}.eye'),  # type: ignore[arg-type]
        target=_check_vec(d.get('target', (0.0, 0.0, 0.25)), 3, f'{p}.target'),  # type: ignore[arg-type]
        mode=mode,
    )


def _to_plain(obj: Any) -> Any:
    """Recursively convert dataclasses and tuples into JSON/YAML-safe primitives."""
    if hasattr(obj, '__dataclass_fields__'):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, tuple):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, list):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    return obj


def scene_to_dict(cfg: Any) -> dict[str, Any]:
    """Serialize a ``SceneConfig`` (or nested scene dataclass) to a plain JSON/YAML-safe dictionary."""
    if isinstance(cfg, SceneConfig):
        validate_scene_config(cfg)
    out = _to_plain(cfg)
    if not isinstance(out, dict):
        raise SceneValidationError(f'Expected dataclass or mapping, got {type(cfg).__name__}')
    return out


def scene_from_dict(data: Mapping[str, Any]) -> SceneConfig:
    """Validate and deserialize a dictionary into a ``SceneConfig``."""
    if not isinstance(data, Mapping):
        raise SceneValidationError(f'Scene root must be a mapping, got {type(data).__name__}')
    _check_unknown_keys(data, _SCENE_FIELDS, 'scene')

    version = data.get('version', None)
    if version != SCENE_SCHEMA_VERSION:
        raise SceneValidationError(
            f'scene.version: unsupported or missing schema version {version!r} '
            f'(expected {SCENE_SCHEMA_VERSION!r})'
        )

    name = str(data.get('name', 'flexgraph_scene')).strip()
    if not name:
        raise SceneValidationError('scene.name: must be non-empty')
    desc = str(data.get('description', ''))
    dt = _check_finite_float(data.get('dt', 0.005), 'scene.dt', positive=True)
    substeps = _check_int(data.get('substeps', 1), 'scene.substeps', min_val=1)
    gravity = _check_vec(data.get('gravity', (0.0, 0.0, -9.81)), 3, 'scene.gravity')
    pgs_iters = _check_int(data.get('pgs_iters', 12), 'scene.pgs_iters', min_val=1)

    robots_raw = data.get('robots', [])
    if not isinstance(robots_raw, (list, tuple)):
        raise SceneValidationError('scene.robots: expected list')
    robots = [_parse_robot(r, i) for i, r in enumerate(robots_raw)]

    objs_raw = data.get('rigid_objects', [])
    if not isinstance(objs_raw, (list, tuple)):
        raise SceneValidationError('scene.rigid_objects: expected list')
    objs = [_parse_object(o, i) for i, o in enumerate(objs_raw)]

    terrain = _parse_terrain(data.get('terrain', {}))

    cont_raw = data.get('continuum', [])
    if not isinstance(cont_raw, (list, tuple)):
        raise SceneValidationError('scene.continuum: expected list')
    continuum = [_parse_continuum(c, i) for i, c in enumerate(cont_raw)]

    camera = _parse_camera(data.get('camera', {}))

    meta = data.get('metadata', {})
    if not isinstance(meta, Mapping):
        raise SceneValidationError('scene.metadata: expected mapping')

    return SceneConfig(
        version=SCENE_SCHEMA_VERSION,
        name=name,
        description=desc,
        dt=dt,
        substeps=substeps,
        gravity=gravity,  # type: ignore[arg-type]
        pgs_iters=pgs_iters,
        robots=robots,
        rigid_objects=objs,
        terrain=terrain,
        continuum=continuum,
        camera=camera,
        metadata=dict(meta),
    )


def validate_scene_config(cfg: SceneConfig | Mapping[str, Any]) -> SceneConfig:
    """Strictly validate a ``SceneConfig`` or raw dict and return a normalized ``SceneConfig``."""
    if isinstance(cfg, SceneConfig):
        return scene_from_dict(_to_plain(cfg))
    return scene_from_dict(cfg)


# ---------------------------------------------------------------------------
# JSON / YAML Persistence
# ---------------------------------------------------------------------------
def _detect_format(path: Path, fmt: str | None) -> str:
    if fmt is not None:
        key = fmt.strip().lower()
        if key in ('json', 'yaml', 'yml'):
            return 'yaml' if key == 'yml' else key
        raise ValueError(f'Unsupported scene format {fmt!r}; expected "json" or "yaml"')
    ext = path.suffix.lower()
    if ext in ('.yaml', '.yml'):
        return 'yaml'
    return 'json'


def save_scene(cfg: SceneConfig, path: str | Path, *, fmt: str | None = None) -> Path:
    """Validate and save a ``SceneConfig`` to a JSON or YAML file."""
    valid = validate_scene_config(cfg)
    payload = _to_plain(valid)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    kind = _detect_format(target, fmt)

    if kind == 'yaml':
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover
            raise ImportError('PyYAML is required to save YAML scenes (pip install pyyaml)') from exc
        text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    else:
        text = json.dumps(payload, indent=2, allow_nan=False) + '\n'

    tmp = target.with_suffix(target.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(target)
    return target


def load_scene(path: str | Path, *, fmt: str | None = None) -> SceneConfig:
    """Load and strictly validate a ``SceneConfig`` from a JSON or YAML file."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f'Scene file not found: {src}')
    kind = _detect_format(src, fmt)
    text = src.read_text(encoding='utf-8')

    if kind == 'yaml':
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover
            raise ImportError('PyYAML is required to load YAML scenes (pip install pyyaml)') from exc
        raw = yaml.safe_load(text)
    else:
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SceneValidationError(f'Invalid JSON in {src}: {exc}') from exc

    if not isinstance(raw, Mapping):
        raise SceneValidationError(f'{src}: top-level scene document must be a mapping')
    return scene_from_dict(raw)


# ---------------------------------------------------------------------------
# Built-in Preset Scenes
# ---------------------------------------------------------------------------
PRESET_SCENES: tuple[str, ...] = (
    'go2_stairs_box',
    'franka_table_grasp',
    'fourbar_flat',
    'go2_fluid_tank',
)


def list_preset_scenes() -> list[str]:
    """Return the names of all built-in declarative preset scenes."""
    return list(PRESET_SCENES)


def make_preset_scene(name: str) -> SceneConfig:
    """Construct a ready-to-build preset ``SceneConfig`` by name.

    Available presets:
      * ``go2_stairs_box``: Unitree Go2 + triangle-mesh BVH stairs + dynamic free rigid box + camera
      * ``franka_table_grasp``: Franka Panda with ``<mimic>`` gripper + tabletop + graspable cube
      * ``fourbar_flat``: Closed-loop 4-bar parallel-leg quadruped + 2nd-order brushless actuators
      * ``go2_fluid_tank``: Unitree Go2 + watertight SDF tank + two-way coupled 3D SPH fluid + floating box
    """
    key = str(name).strip().lower()
    if key == 'go2_stairs_box':
        return SceneConfig(
            name='go2_stairs_box',
            description='Unitree Go2 facing triangle-mesh BVH stairs with a dynamic free rigid box',
            dt=0.005,
            substeps=1,
            pgs_iters=12,
            robots=[
                RobotPlacementCfg(
                    name='go2',
                    source='zoo',
                    asset='unitree_go2',
                    use_equalities=False,
                    self_collision=False,
                )
            ],
            rigid_objects=[
                RigidObjectPlacementCfg(
                    name='crate_box',
                    shape='box',
                    half_extents=(0.06, 0.06, 0.06),
                    mass=0.8,
                    position=(0.48, 0.0, 0.07),
                    mu=0.6,
                    restitution=0.1,
                    color=(0.90, 0.48, 0.12),
                )
            ],
            terrain=TerrainSceneCfg(
                kind='stairs_bvh',
                z_offset=0.0,
                stair_start_x=0.80,
                stair_width_x=0.30,
                stair_height_z=0.07,
                stair_num_steps=5,
                stair_width_y=2.2,
                use_bvh=True,
            ),
            camera=CameraSceneCfg(
                enabled=True,
                width=160,
                height=90,
                fov_y_deg=48.0,
                eye=(1.45, -1.25, 0.85),
                target=(0.30, 0.0, 0.25),
                mode='fast',
            ),
        )

    if key == 'franka_table_grasp':
        return SceneConfig(
            name='franka_table_grasp',
            description='Franka Panda arm + mimic parallel gripper grasping a free dynamic box on a tabletop',
            dt=0.002,
            substeps=1,
            pgs_iters=16,
            robots=[
                RobotPlacementCfg(
                    name='franka',
                    source='zoo',
                    asset='franka_panda',
                    use_equalities=True,
                    self_collision=False,
                )
            ],
            rigid_objects=[
                RigidObjectPlacementCfg(
                    name='grasp_cube',
                    shape='box',
                    half_extents=(0.024, 0.024, 0.024),
                    mass=0.25,
                    position=(0.45, 0.0, 0.425),
                    mu=0.95,
                    restitution=0.02,
                    color=(0.82, 0.18, 0.15),
                )
            ],
            terrain=TerrainSceneCfg(
                kind='box_table',
                z_offset=0.0,
                table_center=(0.50, 0.0, 0.20),
                table_half_extents=(0.30, 0.40, 0.20),
            ),
            camera=CameraSceneCfg(
                enabled=False,
                width=320,
                height=180,
                eye=(1.25, -0.95, 0.95),
                target=(0.35, 0.0, 0.42),
                mode='fast',
            ),
        )

    if key == 'fourbar_flat':
        return SceneConfig(
            name='fourbar_flat',
            description='Closed-loop 4-bar parallel-leg quadruped on flat terrain with 2nd-order brushless actuators',
            dt=0.002,
            substeps=1,
            pgs_iters=16,
            robots=[
                RobotPlacementCfg(
                    name='fourbar',
                    source='zoo',
                    asset='fourbar_quadruped',
                    use_equalities=True,
                    self_collision=False,
                    use_brushless_actuators=True,
                    actuator_cfg={'kp': 30.0, 'kd': 0.8},
                )
            ],
            terrain=TerrainSceneCfg(kind='flat', z_offset=0.0),
            camera=CameraSceneCfg(
                enabled=False,
                width=320,
                height=180,
                eye=(1.1, -1.0, 0.65),
                target=(0.0, 0.0, 0.25),
                mode='fast',
            ),
        )

    if key == 'go2_fluid_tank':
        return SceneConfig(
            name='go2_fluid_tank',
            description='Unitree Go2 in a watertight SDF tank with two-way coupled 3D SPH fluid and floating box',
            dt=0.004,
            substeps=1,
            pgs_iters=12,
            robots=[
                RobotPlacementCfg(
                    name='go2',
                    source='zoo',
                    asset='unitree_go2',
                    use_equalities=False,
                    self_collision=False,
                )
            ],
            rigid_objects=[
                RigidObjectPlacementCfg(
                    name='float_box',
                    shape='box',
                    half_extents=(0.055, 0.055, 0.055),
                    mass=0.20,
                    position=(0.35, 0.18, 0.14),
                    mu=0.5,
                    restitution=0.05,
                    color=(0.15, 0.65, 0.85),
                )
            ],
            terrain=TerrainSceneCfg(
                kind='fluid_tank',
                z_offset=0.0,
                tank_x_range=(-0.70, 0.70),
                tank_y_range=(-0.55, 0.55),
                tank_wall_height=0.65,
            ),
            continuum=[
                ContinuumSceneCfg(
                    kind='sph',
                    name='water_pool',
                    x_range=(-0.45, 0.45),
                    y_range=(-0.35, 0.35),
                    z_range=(0.03, 0.15),
                    spacing=0.06,
                    density=1000.0,
                    substeps=4,
                )
            ],
            camera=CameraSceneCfg(
                enabled=False,
                width=320,
                height=180,
                eye=(1.5, -1.3, 0.9),
                target=(0.0, 0.0, 0.25),
                mode='fast',
            ),
        )

    raise KeyError(f'Unknown preset scene {name!r}; available presets: {list(PRESET_SCENES)}')


# ---------------------------------------------------------------------------
# Runtime Builders (Lazy Imports of Heavy GPU Engines)
# ---------------------------------------------------------------------------
def _translate_graph_root(graph: Any, target_pos: tuple[float, float, float]) -> None:
    """Shift all body and beam rest poses so body 0 sits at ``target_pos``."""
    if not getattr(graph, 'bodies', None):
        return
    p0 = graph.bodies[0].rest_pose_7d[:3]
    dx = float(target_pos[0]) - float(p0[0])
    dy = float(target_pos[1]) - float(p0[1])
    dz = float(target_pos[2]) - float(p0[2])
    if abs(dx) < 1e-12 and abs(dy) < 1e-12 and abs(dz) < 1e-12:
        return
    for b in graph.bodies:
        rp = b.rest_pose_7d
        b.rest_pose_7d = (float(rp[0]) + dx, float(rp[1]) + dy, float(rp[2]) + dz, rp[3], rp[4], rp[5], rp[6])
    for bm in getattr(graph, 'beams', ()):
        if getattr(bm, 'node_poses_7d', None):
            bm.node_poses_7d = [
                (float(p[0]) + dx, float(p[1]) + dy, float(p[2]) + dz, p[3], p[4], p[5], p[6])
                for p in bm.node_poses_7d
            ]


def _load_robot_entry(rcfg: RobotPlacementCfg, *, apply_root_pose: bool = True) -> tuple[Any, list[Any]]:
    """Load ``(RigidFlexGraph, equalities)`` for a ``RobotPlacementCfg``."""
    src = rcfg.source
    kw = dict(rcfg.load_kwargs)
    equalities: list[Any] = []

    if src == 'zoo':
        from flexgraph.assets_zoo import load_zoo_robot

        bundle = load_zoo_robot(rcfg.asset, **kw)
        graph = bundle.graph
        if rcfg.use_equalities:
            equalities = bundle.equality_specs()
    elif src == 'urdf':
        from flexgraph.assets_zoo import load_industrial_urdf

        if rcfg.fixed_base is not None:
            kw.setdefault('fixed_base', rcfg.fixed_base)
        bundle = load_industrial_urdf(rcfg.asset, **kw)
        graph = bundle.graph
        if rcfg.use_equalities:
            equalities = bundle.equality_specs()
    elif src == 'mjcf':
        from flexgraph.assets_zoo import load_industrial_mjcf

        bundle = load_industrial_mjcf(rcfg.asset, **kw)
        graph = bundle.graph
        if rcfg.use_equalities:
            equalities = bundle.equality_specs()
    elif src == 'archetype':
        from flexgraph.trainer import build_archetype

        graph, _ = build_archetype(rcfg.asset, **kw)
    else:
        raise SceneValidationError(f'Unsupported robot source {src!r}')

    if apply_root_pose and rcfg.position is not None:
        _translate_graph_root(graph, rcfg.position)

    if rcfg.joint_targets:
        dpos = dict(graph.metadata.get('default_joint_pos', {}))
        dpos.update(rcfg.joint_targets)
        graph.metadata['default_joint_pos'] = dpos

    return graph, equalities


def _build_terrain(
    tcfg: TerrainSceneCfg,
    gravity: tuple[float, float, float],
    device: Any,
) -> tuple[Any, Any | None]:
    """Construct ``(ComposableSDFWorld, optional GpuTriangleBVH)`` from ``TerrainSceneCfg``."""
    from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, HeightFieldSDF

    prims: list[Any] = []
    bvh: Any | None = None
    kind = tcfg.kind

    if kind == 'flat':
        prims.append(HeightFieldSDF(z_offset_m=tcfg.z_offset, slope_x=tcfg.slope_x, slope_y=tcfg.slope_y))
    elif kind == 'rough':
        prims.append(
            HeightFieldSDF(
                z_offset_m=tcfg.z_offset,
                slope_x=tcfg.slope_x,
                slope_y=tcfg.slope_y,
                wave_amp_m=tcfg.rough_amp_m,
                wave_kx=tcfg.rough_kx,
                wave_ky=tcfg.rough_ky,
            )
        )
    elif kind == 'stairs':
        prims.append(HeightFieldSDF(z_offset_m=tcfg.z_offset))
        x0 = tcfg.stair_start_x
        sw = tcfg.stair_width_x
        sh = tcfg.stair_height_z
        hy = 0.5 * tcfg.stair_width_y
        for i in range(tcfg.stair_num_steps):
            xc = x0 + (i + 0.5) * sw
            htop = (i + 1) * sh
            prims.append(
                BoxObstacleSDF(
                    center=(xc, 0.0, tcfg.z_offset + 0.5 * htop),
                    half_extents=(0.5 * sw, hy, 0.5 * htop),
                )
            )
        if tcfg.use_bvh:
            from flexgraph.sensors.bvh import GpuTriangleBVH, make_stairs_mesh

            verts, faces = make_stairs_mesh(
                num_steps=tcfg.stair_num_steps,
                step_run=tcfg.stair_width_x,
                step_rise=tcfg.stair_height_z,
                width=tcfg.stair_width_y,
                start_x=tcfg.stair_start_x,
                base_z=tcfg.z_offset,
            )
            bvh = GpuTriangleBVH(verts, faces, device=device)
    elif kind == 'stairs_bvh':
        from flexgraph.sensors.bvh import GpuTriangleBVH, make_stairs_mesh

        prims.append(HeightFieldSDF(z_offset_m=tcfg.z_offset))
        verts, faces = make_stairs_mesh(
            num_steps=tcfg.stair_num_steps,
            step_run=tcfg.stair_width_x,
            step_rise=tcfg.stair_height_z,
            width=tcfg.stair_width_y,
            start_x=tcfg.stair_start_x,
            base_z=tcfg.z_offset,
        )
        bvh = GpuTriangleBVH(verts, faces, device=device)
    elif kind == 'box_table':
        prims.append(HeightFieldSDF(z_offset_m=tcfg.z_offset))
        prims.append(BoxObstacleSDF(center=tcfg.table_center, half_extents=tcfg.table_half_extents))
    elif kind == 'fluid_tank':
        from flexgraph.continuum.fluid_sph_gpu import make_fluid_tank_world

        tank = make_fluid_tank_world(
            tcfg.tank_x_range,
            tcfg.tank_y_range,
            z_min=tcfg.z_offset,
            wall_height=tcfg.tank_wall_height,
            gravity=gravity,
        )
        prims.extend(tank.primitives)
    elif kind == 'pipe_bvh':
        from flexgraph.sensors.bvh import GpuTriangleBVH, make_corrugated_pipe_mesh

        prims.append(HeightFieldSDF(z_offset_m=tcfg.z_offset))
        verts, faces = make_corrugated_pipe_mesh()
        bvh = GpuTriangleBVH(verts, faces, device=device)
    elif kind == 'mesh_bvh':
        from flexgraph.assets_zoo import load_mesh_file
        from flexgraph.sensors.bvh import GpuTriangleBVH

        prims.append(HeightFieldSDF(z_offset_m=tcfg.z_offset))
        mdata = load_mesh_file(tcfg.mesh_path, scale=tcfg.mesh_scale, fit=False)
        bvh = GpuTriangleBVH(mdata.vertices, mdata.faces, device=device)
    elif kind == 'none':
        pass
    else:
        raise SceneValidationError(f'Unsupported terrain kind {kind!r}')

    for bx in tcfg.extra_boxes:
        prims.append(
            BoxObstacleSDF(
                center=tuple(float(v) for v in bx['center']),
                half_extents=tuple(float(v) for v in bx['half_extents']),
                mat_id=int(bx.get('mat_id', 0)),
            )
        )

    sdf_world = ComposableSDFWorld(primitives=prims, gravity_m_s2=gravity)
    return sdf_world, bvh


def _build_collision_shape(ocfg: RigidObjectPlacementCfg) -> Any:
    from flexgraph.collision import (
        BoxShape,
        CapsuleShape,
        CylinderShape,
        SphereShape,
        make_convex_hull_from_points,
    )

    if ocfg.shape == 'box':
        return BoxShape(ocfg.half_extents)
    if ocfg.shape == 'sphere':
        return SphereShape(ocfg.radius)
    if ocfg.shape == 'capsule':
        return CapsuleShape(ocfg.radius, ocfg.half_height)
    if ocfg.shape == 'cylinder':
        return CylinderShape(ocfg.radius, ocfg.half_height)
    if ocfg.shape == 'convex_hull':
        return make_convex_hull_from_points(ocfg.hull_points)
    raise SceneValidationError(f'Unsupported collision shape {ocfg.shape!r}')


def _build_continuum_solver(
    ccfg: ContinuumSceneCfg,
    sdf_world: Any,
    *,
    batch: int,
    dt: float,
    gravity: tuple[float, float, float],
    device: Any,
) -> Any:
    import torch

    kind = ccfg.kind
    extra = dict(ccfg.extra)
    if kind == 'sph':
        from flexgraph.continuum.fluid_sph_gpu import SphFluidGpuSolver, make_fluid_block

        pts = make_fluid_block(ccfg.x_range, ccfg.y_range, ccfg.z_range, ccfg.spacing, dtype=torch.float32)
        return SphFluidGpuSolver(
            pts,
            sdf_world,
            batch=batch,
            spacing=ccfg.spacing,
            rest_density=ccfg.density,
            dt=dt,
            substeps=ccfg.substeps,
            gravity=gravity,
            device=device,
            dtype=torch.float32,
            **extra,
        )
    if kind == 'mpm_soil':
        from flexgraph.continuum.granular_gpu import MlsMpmSoilGpuSolver, make_granular_bed

        pts = make_granular_bed(ccfg.x_range, ccfg.y_range, ccfg.z_range, ccfg.spacing, dtype=torch.float32)
        return MlsMpmSoilGpuSolver(
            pts,
            sdf_world,
            batch=batch,
            dt=dt,
            substeps=ccfg.substeps,
            density=ccfg.density,
            youngs_modulus=ccfg.youngs_modulus,
            poisson_ratio=ccfg.poisson_ratio,
            gravity=gravity,
            device=device,
            dtype=torch.float32,
            **extra,
        )
    if kind == 'dem':
        from flexgraph.continuum.granular_gpu import GranularDemGpuSolver, make_granular_bed

        pts = make_granular_bed(ccfg.x_range, ccfg.y_range, ccfg.z_range, ccfg.spacing, dtype=torch.float32)
        return GranularDemGpuSolver(
            pts,
            sdf_world,
            batch=batch,
            dt=dt,
            substeps=ccfg.substeps,
            radii=0.45 * ccfg.spacing,
            density=ccfg.density,
            gravity=gravity,
            device=device,
            dtype=torch.float32,
            **extra,
        )
    if kind == 'soft_tet':
        from flexgraph.continuum.soft_fem_gpu import SoftTetGpuSolver, make_tet_box

        verts, tets = make_tet_box(
            ccfg.tet_divs[0],
            ccfg.tet_divs[1],
            ccfg.tet_divs[2],
            size=ccfg.tet_size,
            center=ccfg.tet_center,
            dtype=torch.float64,
        )
        return SoftTetGpuSolver(
            verts,
            tets,
            sdf_world,
            batch=batch,
            dt=dt,
            substeps=ccfg.substeps,
            youngs_modulus=ccfg.youngs_modulus,
            poisson_ratio=ccfg.poisson_ratio,
            density=ccfg.density,
            gravity=gravity,
            device=device,
            dtype=torch.float32,
            **extra,
        )
    if kind == 'cloth':
        from flexgraph.continuum.soft_fem_gpu import ClothShellGpuSolver, make_cloth_grid

        verts, tris = make_cloth_grid(
            ccfg.tet_divs[0],
            ccfg.tet_divs[1],
            size=(ccfg.tet_size[0], ccfg.tet_size[1]),
            z=ccfg.tet_center[2],
        )
        return ClothShellGpuSolver(
            verts,
            tris,
            sdf_world,
            batch=batch,
            dt=dt,
            substeps=ccfg.substeps,
            gravity=gravity,
            device=device,
            dtype=torch.float32,
            **extra,
        )
    raise SceneValidationError(f'Unsupported continuum kind {kind!r}')


def _attach_camera(
    world: Any,
    cfg: SceneConfig,
    robot_graphs: list[Any],
    sdf_world: Any,
    bvh: Any | None,
    *,
    batch: int,
    device: Any,
) -> Any:
    """Build and attach a native NVRTC ``GpuPbrCamera`` to ``world``."""
    import torch

    from flexgraph.render import (
        GpuPbrCamera,
        LinkVisualSpec,
        PbrCameraCfg,
        PbrMaterial,
        build_robot_visuals_from_graph,
        look_at_pose,
    )

    visuals: list[Any] = []
    body_offset = 0
    robot_entries = getattr(world, 'robot_entries', ())
    for r_idx, graph in enumerate(robot_graphs):
        tree = None
        if r_idx < len(robot_entries):
            tree = getattr(robot_entries[r_idx], '_compiled_tree', None)
        elif r_idx == 0 and hasattr(world, 'tree'):
            tree = world.tree
        r_vis = build_robot_visuals_from_graph(graph, tree=tree)
        if body_offset > 0:
            for v in r_vis:
                v.body_id = int(v.body_id) + body_offset
                if int(v.body_id_b) >= 0:
                    v.body_id_b = int(v.body_id_b) + body_offset
                if v.node_ids:
                    v.node_ids = tuple(int(n) + body_offset for n in v.node_ids)
        visuals.extend(r_vis)
        body_offset += len(graph.bodies)

    for obj_i, ocfg in enumerate(cfg.rigid_objects):
        mat = PbrMaterial(albedo=ocfg.color, metallic=0.1, roughness=0.45)
        bid = body_offset + obj_i
        if ocfg.shape == 'sphere':
            visuals.append(LinkVisualSpec(body_id=bid, shape='sphere', material=mat, radius=ocfg.radius))
        elif ocfg.shape == 'capsule':
            visuals.append(
                LinkVisualSpec(
                    body_id=bid,
                    shape='capsule',
                    material=mat,
                    local_pos=(0.0, 0.0, -ocfg.half_height),
                    local_pos_b=(0.0, 0.0, ocfg.half_height),
                    radius=ocfg.radius,
                )
            )
        elif ocfg.shape == 'cylinder':
            visuals.append(
                LinkVisualSpec(
                    body_id=bid,
                    shape='cylinder',
                    material=mat,
                    radius=ocfg.radius,
                    half_height=ocfg.half_height,
                )
            )
        else:
            visuals.append(
                LinkVisualSpec(body_id=bid, shape='box', material=mat, half_extents=ocfg.half_extents)
            )

    ccfg = cfg.camera
    cam_cfg = (
        PbrCameraCfg.quality(ccfg.width, ccfg.height, fov_y_deg=ccfg.fov_y_deg)
        if ccfg.mode == 'quality'
        else PbrCameraCfg.fast(ccfg.width, ccfg.height, fov_y_deg=ccfg.fov_y_deg)
    )
    cam = GpuPbrCamera(cam_cfg, visuals, world=sdf_world, mesh=bvh, batch=batch, device=device)
    cam_pose = look_at_pose(ccfg.eye, ccfg.target, device=device)

    def _render_camera(camera_pose: Any = None) -> Any:
        pose = cam_pose.expand(world.batch, 7).contiguous() if camera_pose is None else camera_pose
        if getattr(world, 'n_objects', 0) > 0 and hasattr(world, 'obj_x') and world.obj_x.shape[1] > 0:
            if world.n_bodies > 0:
                all_x = torch.cat((world.x, world.obj_x), dim=1).contiguous()
            else:
                all_x = world.obj_x
        else:
            all_x = world.x
        return cam.render(all_x, pose)

    world.camera = cam
    world.camera_pose = cam_pose
    world.render_camera = _render_camera
    return cam


def build_world_from_scene(
    cfg: SceneConfig | Mapping[str, Any] | str | Path,
    *,
    batch: int = 1,
    device: str | Any = 'cuda',
    build_camera: bool | None = None,
) -> Any:
    """Construct a ready-to-step ``UnifiedGpuWorld`` from a ``SceneConfig``, file path, or preset name.

    Parameters
    ----------
    cfg:
        A ``SceneConfig`` instance, a validated dict, a path to a ``.json``/``.yaml`` scene file,
        or a preset name from :data:`PRESET_SCENES`.
    batch:
        Number of parallel GPU environments (``B >= 1``).
    device:
        Target CUDA device (default ``'cuda'``).
    build_camera:
        Override ``cfg.camera.enabled`` when ``True`` or ``False``. When enabled, attaches
        ``world.camera`` (``GpuPbrCamera``), ``world.camera_pose``, and ``world.render_camera()``.
    """
    if isinstance(cfg, (str, Path)):
        s = str(cfg)
        if s.lower() in PRESET_SCENES and not Path(s).is_file():
            scene = make_preset_scene(s)
        else:
            scene = load_scene(s)
    else:
        scene = validate_scene_config(cfg)

    if int(batch) < 1:
        raise ValueError(f'batch must be >= 1, got {batch}')

    from flexgraph.engine import WorldBuilder

    builder = WorldBuilder()
    builder.set_gravity(scene.gravity)
    sdf_world, bvh = _build_terrain(scene.terrain, scene.gravity, device)
    builder.set_sdf_world(sdf_world)
    if bvh is not None:
        builder.set_triangle_bvh(bvh)

    robot_graphs: list[Any] = []
    for rcfg in scene.robots:
        graph, equalities = _load_robot_entry(rcfg, apply_root_pose=False)
        robot_graphs.append(graph)

        actuator_obj = None
        if rcfg.use_brushless_actuators:
            from flexgraph.actuators import ActuatorElectroMechCfg

            actuator_obj = ActuatorElectroMechCfg(**rcfg.actuator_cfg)

        sc_arg: Any = rcfg.self_collision_pairs if rcfg.self_collision_pairs else bool(rcfg.self_collision)
        root_pose = (
            (*rcfg.position, *rcfg.quat_xyzw)
            if rcfg.position is not None
            else None
        )
        builder.add_robot(
            graph,
            name=rcfg.name,
            equalities=equalities if rcfg.use_equalities else [],
            actuator_cfg=actuator_obj,
            self_collision=sc_arg,
            root_pose=root_pose,
        )

    for ocfg in scene.rigid_objects:
        shape = _build_collision_shape(ocfg)
        pose_7d = (
            ocfg.position[0],
            ocfg.position[1],
            ocfg.position[2],
            ocfg.quat_xyzw[0],
            ocfg.quat_xyzw[1],
            ocfg.quat_xyzw[2],
            ocfg.quat_xyzw[3],
        )
        builder.add_rigid_object(
            shape,
            mass=float(ocfg.mass),
            pose=pose_7d,
            mu=float(ocfg.mu),
            restitution=float(ocfg.restitution),
            name=ocfg.name,
            fixed=bool(ocfg.fixed),
        )

    for ccfg in scene.continuum:
        c_solver = _build_continuum_solver(
            ccfg,
            sdf_world,
            batch=int(batch),
            dt=scene.dt,
            gravity=scene.gravity,
            device=device,
        )
        builder.add_continuum(c_solver)

    world = builder.build(
        batch=int(batch),
        dt=float(scene.dt),
        pgs_iters=int(scene.pgs_iters),
        device=device,
    )
    world.scene_config = scene

    want_cam = scene.camera.enabled if build_camera is None else bool(build_camera)
    if want_cam:
        _attach_camera(world, scene, robot_graphs, sdf_world, bvh, batch=int(batch), device=device)

    return world


build_unified_world = build_world_from_scene
