"""High-Level Newton-Style Unified GPU Multi-Body & Multi-Physics World Runtime.

Provides:
  * ``RigidObjectSpec`` / ``RobotEntrySpec`` — declarative entity specifications.
  * ``WorldBuilder`` — fluent scene composer combining articulated robots (with bilateral
    equalities, self-collision, hybrid beams & 2nd-order BLDC actuators), arbitrary dynamic
    free rigid objects, ``ComposableSDFWorld`` terrain, ``GpuTriangleBVH`` triangle meshes,
    and GPU continuum solvers (``SphFluidGpuSolver``, ``MlsMpmSoilGpuSolver``,
    ``GranularDemGpuSolver``, ``SoftTetGpuSolver``, ``ClothShellGpuSolver``).
  * ``UnifiedWorldState`` — structured zero-copy view of all GPU simulation tensors.
  * ``UnifiedGpuWorld`` — unified GPU stepper with zero host sync, ``CUDAGraph`` capture,
    selective ``reset_envs``, per-env NaN isolation, 2nd-order FOC actuator integration, and
    exact Newton's 3rd law two-way continuum coupling.
"""
from __future__ import annotations

import ctypes
import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from flexgraph.actuators.electro_mech import ActuatorElectroMechCfg, BrushlessActuatorModel
from flexgraph.collision.shapes import (
    BoxShape,
    CapsuleShape,
    CollisionShape,
    CompoundShape,
    ConvexHullShape,
    CylinderShape,
    SphereShape,
    TriangleMeshShape,
)
from flexgraph.continuum.fluid_sph_gpu import (
    RigidBoundaryCloud,
    SphFluidGpuSolver,
    sample_box_boundary_particles,
    sample_sphere_boundary_particles,
)
from flexgraph.engine.coupled_kernel import (
    CompiledUnifiedModule,
    CompiledUnifiedScene,
    RobotSlice,
    compile_unified_module,
    compile_unified_scene,
    is_unified_kernel_available,
)
from flexgraph.featherstone.constraints import EqualityConstraintSpec, equalities_from_graph
from flexgraph.featherstone.tree import ArticulationTree, compile_articulation_tree
from flexgraph.graph import RigidFlexGraph
from flexgraph.math3d import quat_rotate, quat_to_mat
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from flexgraph.sensors.bvh import GpuTriangleBVH

__all__ = [
    'UnifiedGpuWorld',
    'WorldBuilder',
    'UnifiedWorldState',
    'RigidObjectSpec',
    'RobotEntrySpec',
    'is_unified_engine_available',
]

_GRAPH_UID_COUNTER = itertools.count(1)


def is_unified_engine_available() -> bool:
    """Return True when the unified CUDA/NVRTC multi-body engine is available."""
    return bool(is_unified_kernel_available())


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None or t.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def _normalize_pose7(pose: Sequence[float]) -> tuple[float, float, float, float, float, float, float]:
    p = [float(v) for v in pose]
    if len(p) == 3:
        return (p[0], p[1], p[2], 0.0, 0.0, 0.0, 1.0)
    if len(p) == 7:
        qx, qy, qz, qw = p[3], p[4], p[5], p[6]
        n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if n < 1e-12:
            qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
        else:
            qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
        return (p[0], p[1], p[2], qx, qy, qz, qw)
    raise ValueError(f'pose must have length 3 (xyz) or 7 (xyz + xyzw), got {len(p)}')


# ---------------------------------------------------------------------------
# Declarative Entity Specs & World State
# ---------------------------------------------------------------------------
@dataclass
class RigidObjectSpec:
    """Declarative specification for a dynamic or static free rigid object in ``UnifiedGpuWorld``."""

    shape: CollisionShape
    mass: float | None = None
    pose: tuple[float, ...] = (0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0)
    mu: float = 0.6
    restitution: float = 0.0
    density: float = 1000.0
    inertia: np.ndarray | Sequence[float] | None = None
    linear_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    fixed: bool = False
    linear_damping: float = 0.0
    angular_damping: float = 0.0
    condim: int | None = None
    torsional_mu: float | None = None
    rolling_mu: float | None = None
    name: str = ''

    # Derived mass-inertia properties populated in __post_init__
    inverse_mass: float = field(init=False, repr=False)
    inertia_mat3: np.ndarray = field(init=False, repr=False)
    inverse_inertia: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.shape, TriangleMeshShape):
            raise TypeError(
                'TriangleMeshShape is a static mesh collider; pass it to WorldBuilder.set_triangle_bvh() '
                'or add_triangle_bvh() instead of add_rigid_object().'
            )
        self.pose = _normalize_pose7(self.pose)
        self.linear_velocity = tuple(float(v) for v in self.linear_velocity)  # type: ignore[assignment]
        self.angular_velocity = tuple(float(v) for v in self.angular_velocity)  # type: ignore[assignment]
        if len(self.linear_velocity) != 3 or len(self.angular_velocity) != 3:
            raise ValueError('linear_velocity and angular_velocity must have length 3')
        self.mu = float(self.mu)
        self.restitution = float(self.restitution)
        self.density = float(self.density)
        self.fixed = bool(self.fixed)
        self.linear_damping = float(self.linear_damping)
        self.angular_damping = float(self.angular_damping)
        if self.condim is not None:
            self.condim = int(self.condim)
            if self.condim not in (3, 4, 6):
                raise ValueError(f'condim must be 3, 4, or 6, got {self.condim}')
        if self.torsional_mu is not None:
            self.torsional_mu = max(float(self.torsional_mu), 0.0)
        if self.rolling_mu is not None:
            self.rolling_mu = max(float(self.rolling_mu), 0.0)

        if self.fixed or (self.mass is not None and float(self.mass) <= 0.0):
            self.fixed = True
            self.mass = 0.0
            self.inverse_mass = 0.0
            self.inertia_mat3 = np.zeros((3, 3), dtype=np.float64)
            self.inverse_inertia = np.zeros((3, 3), dtype=np.float64)
            return

        if self.mass is None:
            m_val, I_auto = self.shape.mass_properties(density=self.density)
            self.mass = float(m_val)
        else:
            self.mass = float(self.mass)
            m_unit, I_unit = self.shape.mass_properties(density=1.0)
            scale = self.mass / max(float(m_unit), 1e-18)
            I_auto = I_unit * scale

        if self.inertia is None:
            I_mat = np.asarray(I_auto, dtype=np.float64).reshape(3, 3)
        else:
            I_arr = np.asarray(self.inertia, dtype=np.float64)
            if I_arr.shape == (3,):
                I_mat = np.diag(I_arr)
            elif I_arr.shape == (3, 3):
                I_mat = I_arr.copy()
            elif I_arr.size == 9:
                I_mat = I_arr.reshape(3, 3).copy()
            else:
                raise ValueError(f'inertia must have shape (3,) or (3, 3), got {I_arr.shape}')
        I_mat = 0.5 * (I_mat + I_mat.T)
        self.inertia_mat3 = I_mat
        self.inverse_mass = 1.0 / max(self.mass, 1e-18)
        self.inverse_inertia = np.linalg.inv(I_mat)
        self.inverse_inertia = 0.5 * (self.inverse_inertia + self.inverse_inertia.T)


@dataclass
class RobotEntrySpec:
    """Declarative specification for an articulated robot added to ``WorldBuilder``."""

    robot: RigidFlexGraph | ArticulationTree | Any
    name: str = ''
    equalities: Sequence[EqualityConstraintSpec] | None = None
    actuator_cfg: ActuatorElectroMechCfg | None = None
    actuator_backend: str = 'nvrtc'
    add_actuator_armature: bool = True
    self_collision: bool | Sequence[tuple[int | str, int | str]] = False
    root_pose: tuple[float, ...] | None = None
    use_box_colliders: bool = True
    condim: int | None = None
    torsional_mu: float | None = None
    rolling_mu: float | None = None
    frictionloss: float | Sequence[float] | dict[str, float] | None = None
    contact_excludes: Sequence[tuple[int | str, int | str]] | None = None

    _compiled_tree: ArticulationTree = field(init=False, repr=False)
    _resolved_equalities: list[EqualityConstraintSpec] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.root_pose is not None:
            rp = tuple(float(v) for v in self.root_pose)
            if len(rp) not in (3, 7):
                raise ValueError(f'root_pose must have length 3 or 7, got {len(rp)}')
            self.root_pose = rp
        if self.condim is not None:
            self.condim = int(self.condim)
            if self.condim not in (3, 4, 6):
                raise ValueError(f'condim must be 3, 4, or 6, got {self.condim}')
        if self.torsional_mu is not None:
            self.torsional_mu = max(float(self.torsional_mu), 0.0)
        if self.rolling_mu is not None:
            self.rolling_mu = max(float(self.rolling_mu), 0.0)

        src = self.robot
        bundle_eqs: list[EqualityConstraintSpec] = []
        if isinstance(src, ArticulationTree):
            tree = src
            graph = src.source_graph
        elif isinstance(src, RigidFlexGraph):
            graph = src
            tree = compile_articulation_tree(graph, frictionloss=self.frictionloss, allow_tendons=True)
        elif hasattr(src, 'graph') and isinstance(src.graph, RigidFlexGraph):
            # Duck-typed AssetBundle from flexgraph.assets_zoo
            graph = src.graph
            tree = compile_articulation_tree(graph, frictionloss=self.frictionloss, allow_tendons=True)
            if hasattr(src, 'equality_specs') and callable(src.equality_specs):
                bundle_eqs = list(src.equality_specs())
            if self.contact_excludes is None and hasattr(src, 'metadata') and isinstance(src.metadata, dict):
                excl_m = src.metadata.get('contact_excludes')
                if excl_m:
                    self.contact_excludes = list(excl_m)
        else:
            raise TypeError(
                f'add_robot expects RigidFlexGraph, ArticulationTree, or AssetBundle, got {type(src).__name__}'
            )

        self._compiled_tree = tree
        if not self.name:
            self.name = tree.name or (graph.name if graph is not None else '')

        if self.equalities is not None:
            self._resolved_equalities = list(self.equalities)
        elif bundle_eqs:
            self._resolved_equalities = bundle_eqs
        elif graph is not None:
            self._resolved_equalities = list(equalities_from_graph(graph))
        else:
            self._resolved_equalities = []


@dataclass
class _ContinuumEntry:
    solver: Any
    body_mu: float = 0.5
    body_restitution: float = 0.0
    body_k: float | None = None
    body_c: float | None = None
    substeps: int | None = None
    auto_rigid_cloud: bool = True


@dataclass
class UnifiedWorldState:
    """Zero-copy structured view of all live GPU state tensors in ``UnifiedGpuWorld``."""

    q: torch.Tensor
    qd: torch.Tensor
    x: torch.Tensor
    v: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    joint_torque: torch.Tensor
    body_contact_forces: torch.Tensor
    foot_contact_forces: torch.Tensor
    eq_violation: torch.Tensor
    eq_force: torch.Tensor
    obj_x: torch.Tensor
    obj_v: torch.Tensor
    obj_contact_forces: torch.Tensor
    beam_x: torch.Tensor
    beam_v: torch.Tensor
    n_active_contacts: torch.Tensor
    max_penetration: torch.Tensor
    failed_mask: torch.Tensor
    act_target: torch.Tensor
    step_count: int
    obj_asleep: torch.Tensor | None = None
    ten_state: torch.Tensor | None = None
    ten_tensions: torch.Tensor | None = None
    tendon_target: torch.Tensor | None = None


# ---------------------------------------------------------------------------
# Continuum Rigid-Body Sampling Helpers
# ---------------------------------------------------------------------------
def _sample_shape_sph_particles(
    shape: CollisionShape,
    spacing: float,
    body_idx: int,
    dtype: torch.dtype,
    local_pos: Sequence[float] | None = None,
    local_R: Sequence[float] | None = None,
) -> RigidBoundaryCloud:
    sp = float(spacing)
    if isinstance(shape, BoxShape):
        cloud = sample_box_boundary_particles(
            shape.half_extents, sp, body_idx=body_idx, shell_layers=2, dtype=torch.float64
        )
        pts = cloud.local_pos
        vols = cloud.volumes
    elif isinstance(shape, SphereShape):
        cloud = sample_sphere_boundary_particles(shape.radius, sp, body_idx=body_idx, dtype=torch.float64)
        pts = cloud.local_pos
        vols = cloud.volumes
    elif isinstance(shape, CapsuleShape):
        r = float(shape.radius)
        hh = float(shape.half_height)
        nx = max(2, int(round(2.0 * r / sp)))
        nz = max(2, int(round(2.0 * (hh + r) / sp)))
        xs = -r + (torch.arange(nx, dtype=torch.float64) + 0.5) * (2.0 * r / nx)
        zs = -(hh + r) + (torch.arange(nz, dtype=torch.float64) + 0.5) * (2.0 * (hh + r) / nz)
        gx, gy, gz = torch.meshgrid(xs, xs, zs, indexing='ij')
        cand = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)
        z_clamped = cand[:, 2].clamp(-hh, hh)
        d2 = cand[:, 0] ** 2 + cand[:, 1] ** 2 + (cand[:, 2] - z_clamped) ** 2
        pts = cand[d2 <= r * r + 1e-12]
        if pts.shape[0] == 0:
            pts = torch.zeros((1, 3), dtype=torch.float64)
        true_vol = math.pi * r * r * (2.0 * hh) + (4.0 / 3.0) * math.pi * (r ** 3)
        vols = torch.full((pts.shape[0],), true_vol / float(pts.shape[0]), dtype=torch.float64)
    elif isinstance(shape, CylinderShape):
        r = float(shape.radius)
        hh = float(shape.half_height)
        nx = max(2, int(round(2.0 * r / sp)))
        nz = max(2, int(round(2.0 * hh / sp)))
        xs = -r + (torch.arange(nx, dtype=torch.float64) + 0.5) * (2.0 * r / nx)
        zs = -hh + (torch.arange(nz, dtype=torch.float64) + 0.5) * (2.0 * hh / nz)
        gx, gy, gz = torch.meshgrid(xs, xs, zs, indexing='ij')
        cand = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)
        pts = cand[(cand[:, 0] ** 2 + cand[:, 1] ** 2) <= r * r + 1e-12]
        if pts.shape[0] == 0:
            pts = torch.zeros((1, 3), dtype=torch.float64)
        true_vol = 2.0 * math.pi * r * r * hh
        vols = torch.full((pts.shape[0],), true_vol / float(pts.shape[0]), dtype=torch.float64)
    elif isinstance(shape, ConvexHullShape):
        lo, hi = shape.local_aabb()
        ext = np.maximum(hi - lo, sp)
        nx = max(2, int(round(float(ext[0]) / sp)))
        ny = max(2, int(round(float(ext[1]) / sp)))
        nz = max(2, int(round(float(ext[2]) / sp)))
        xs = float(lo[0]) + (torch.arange(nx, dtype=torch.float64) + 0.5) * (float(ext[0]) / nx)
        ys = float(lo[1]) + (torch.arange(ny, dtype=torch.float64) + 0.5) * (float(ext[1]) / ny)
        zs = float(lo[2]) + (torch.arange(nz, dtype=torch.float64) + 0.5) * (float(ext[2]) / nz)
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing='ij')
        cand = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)
        planes = torch.as_tensor(shape.planes, dtype=torch.float64)
        signed = cand @ planes[:, :3].T - planes[:, 3][None, :]
        pts = cand[(signed <= 1e-9).all(dim=-1)]
        if pts.shape[0] == 0:
            pts = torch.zeros((1, 3), dtype=torch.float64)
        true_vol = float(shape.mass_properties(density=1.0)[0])
        vols = torch.full((pts.shape[0],), true_vol / float(pts.shape[0]), dtype=torch.float64)
    elif isinstance(shape, CompoundShape):
        sub_pts: list[torch.Tensor] = []
        sub_vols: list[torch.Tensor] = []
        for (c_sh, c_pos, _), R_c in zip(shape.children, shape.child_rotations()):
            sc = _sample_shape_sph_particles(
                c_sh,
                sp,
                body_idx=body_idx,
                dtype=torch.float64,
                local_pos=c_pos,
                local_R=R_c.reshape(9).tolist(),
            )
            sub_pts.append(sc.local_pos)
            sub_vols.append(sc.volumes)
        if sub_pts:
            pts = torch.cat(sub_pts, dim=0)
            vols = torch.cat(sub_vols, dim=0)
        else:
            pts = torch.zeros((1, 3), dtype=torch.float64)
            vols = torch.full((1,), sp ** 3, dtype=torch.float64)
    else:
        r = max(float(shape.bounding_radius), sp)
        cloud = sample_sphere_boundary_particles(r, sp, body_idx=body_idx, dtype=torch.float64)
        pts = cloud.local_pos
        vols = cloud.volumes

    if local_R is not None:
        R_t = torch.tensor(local_R, dtype=torch.float64).reshape(3, 3)
        pts = pts @ R_t.T
    if local_pos is not None:
        p_t = torch.tensor(local_pos, dtype=torch.float64).reshape(1, 3)
        pts = pts + p_t

    owner = torch.full((pts.shape[0],), int(body_idx), dtype=torch.int32)
    return RigidBoundaryCloud(
        local_pos=pts.to(dtype=dtype).contiguous(),
        volumes=vols.to(dtype=dtype).contiguous(),
        owner=owner,
    )


def _build_auto_sph_cloud(
    scene: CompiledUnifiedScene,
    spacing: float,
    dtype: torch.dtype,
) -> RigidBoundaryCloud | None:
    parts_pos: list[torch.Tensor] = []
    parts_vol: list[torch.Tensor] = []
    parts_own: list[torch.Tensor] = []

    # 1. Articulated robot link colliders (transformed to COM-relative local frame of owning graph body)
    for col in scene.rcols:
        tb = col.body_id
        gb = scene.tree_to_graph[tb]
        cm = scene.com[tb]
        rel_pos = (col.local_pos[0] - cm[0], col.local_pos[1] - cm[1], col.local_pos[2] - cm[2])
        c = _sample_shape_sph_particles(
            col.shape, spacing, body_idx=gb, dtype=dtype, local_pos=rel_pos, local_R=col.local_R
        )
        parts_pos.append(c.local_pos)
        parts_vol.append(c.volumes)
        parts_own.append(c.owner)

    # 2. Free rigid objects (body index = N_bodies + obj_idx, already centered at COM)
    nb = scene.n_bodies
    for o_i, obj in enumerate(scene.objects):
        c = _sample_shape_sph_particles(obj.shape, spacing, body_idx=nb + o_i, dtype=dtype)
        parts_pos.append(c.local_pos)
        parts_vol.append(c.volumes)
        parts_own.append(c.owner)

    if not parts_pos:
        return None
    return RigidBoundaryCloud(
        local_pos=torch.cat(parts_pos, dim=0).contiguous(),
        volumes=torch.cat(parts_vol, dim=0).contiguous(),
        owner=torch.cat(parts_own, dim=0).contiguous(),
    )


# ---------------------------------------------------------------------------
# Fluent Declarative WorldBuilder
# ---------------------------------------------------------------------------
class WorldBuilder:
    """Fluent builder composing articulated robots, free objects, terrains & continuum into ``UnifiedGpuWorld``."""

    def __init__(self) -> None:
        self._robots: list[RobotEntrySpec] = []
        self._objects: list[RigidObjectSpec] = []
        self._sdf_world: ComposableSDFWorld | None = None
        self._sdf_explicit: bool = False
        self._bvhs: list[tuple[Any, float, float]] = []
        self._continuum: list[_ContinuumEntry] = []
        self._gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
        self._gravity_explicit: bool = False

    def set_gravity(self, gravity: Sequence[float]) -> WorldBuilder:
        g = tuple(float(v) for v in gravity)
        if len(g) != 3:
            raise ValueError(f'gravity must have 3 elements, got {len(g)}')
        self._gravity = g  # type: ignore[assignment]
        self._gravity_explicit = True
        return self

    def add_robot(
        self,
        graph: RigidFlexGraph | ArticulationTree | Any,
        *,
        name: str = '',
        equalities: Sequence[EqualityConstraintSpec] | None = None,
        actuator_cfg: ActuatorElectroMechCfg | None = None,
        actuator_backend: str = 'nvrtc',
        add_actuator_armature: bool = True,
        self_collision: bool | Sequence[tuple[int | str, int | str]] = False,
        root_pose: Sequence[float] | None = None,
        use_box_colliders: bool = True,
        condim: int | None = None,
        torsional_mu: float | None = None,
        rolling_mu: float | None = None,
        frictionloss: float | Sequence[float] | dict[str, float] | None = None,
    ) -> WorldBuilder:
        """Add an articulated robot (``RigidFlexGraph``, ``ArticulationTree``, or ``AssetBundle``)."""
        if isinstance(graph, RobotEntrySpec):
            self._robots.append(graph)
            return self
        self._robots.append(
            RobotEntrySpec(
                robot=graph,
                name=name,
                equalities=equalities,
                actuator_cfg=actuator_cfg,
                actuator_backend=actuator_backend,
                add_actuator_armature=add_actuator_armature,
                self_collision=self_collision,
                root_pose=tuple(float(v) for v in root_pose) if root_pose is not None else None,
                use_box_colliders=use_box_colliders,
                condim=condim,
                torsional_mu=torsional_mu,
                rolling_mu=rolling_mu,
                frictionloss=frictionloss,
            )
        )
        return self

    def add_rigid_object(
        self,
        shape: CollisionShape | RigidObjectSpec,
        mass: float | None = None,
        pose: Sequence[float] = (0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0),
        mu: float = 0.6,
        restitution: float = 0.0,
        *,
        name: str = '',
        density: float = 1000.0,
        inertia: np.ndarray | Sequence[float] | None = None,
        linear_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        angular_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        fixed: bool = False,
        linear_damping: float = 0.0,
        angular_damping: float = 0.0,
        condim: int | None = None,
        torsional_mu: float | None = None,
        rolling_mu: float | None = None,
    ) -> WorldBuilder:
        """Add a dynamic or static free rigid object (``RigidObjectSpec`` or ``CollisionShape``)."""
        if isinstance(shape, RigidObjectSpec):
            self._objects.append(shape)
            return self
        self._objects.append(
            RigidObjectSpec(
                shape=shape,
                mass=mass,
                pose=tuple(float(v) for v in pose),
                mu=mu,
                restitution=restitution,
                density=density,
                inertia=inertia,
                linear_velocity=tuple(float(v) for v in linear_velocity),  # type: ignore[arg-type]
                angular_velocity=tuple(float(v) for v in angular_velocity),  # type: ignore[arg-type]
                fixed=fixed,
                linear_damping=linear_damping,
                angular_damping=angular_damping,
                condim=condim,
                torsional_mu=torsional_mu,
                rolling_mu=rolling_mu,
                name=name,
            )
        )
        return self

    def set_sdf_world(self, sdf_world: ComposableSDFWorld | None) -> WorldBuilder:
        """Set or clear the analytical ``ComposableSDFWorld`` terrain/obstacles."""
        self._sdf_world = sdf_world
        self._sdf_explicit = True
        return self

    def set_triangle_bvh(
        self,
        bvh: GpuTriangleBVH | TriangleMeshShape | tuple[Any, Any] | None,
        *,
        mu: float = 0.8,
        restitution: float = 0.0,
    ) -> WorldBuilder:
        """Replace the static triangle-mesh BVH terrain/obstacle list with a single BVH (or clear if None)."""
        self._bvhs.clear()
        if bvh is not None:
            self.add_triangle_bvh(bvh, mu=mu, restitution=restitution)
        return self

    def add_triangle_bvh(
        self,
        bvh: GpuTriangleBVH | TriangleMeshShape | tuple[Any, Any],
        *,
        mu: float = 0.8,
        restitution: float = 0.0,
    ) -> WorldBuilder:
        """Append a ``GpuTriangleBVH`` (or ``TriangleMeshShape`` / ``(verts, faces)``) static mesh."""
        self._bvhs.append((bvh, float(mu), float(restitution)))
        return self

    def add_continuum(
        self,
        solver: Any,
        *,
        body_mu: float = 0.5,
        body_restitution: float = 0.0,
        body_k: float | None = None,
        body_c: float | None = None,
        substeps: int | None = None,
        auto_rigid_cloud: bool = True,
    ) -> WorldBuilder:
        """Attach a GPU continuum solver (SPH fluid, MLS-MPM soil, DEM gravel, Neo-Hookean tet, cloth)."""
        if not hasattr(solver, 'step'):
            raise TypeError(f'Continuum solver must provide .step(), got {type(solver).__name__}')
        self._continuum.append(
            _ContinuumEntry(
                solver=solver,
                body_mu=float(body_mu),
                body_restitution=float(body_restitution),
                body_k=float(body_k) if body_k is not None else None,
                body_c=float(body_c) if body_c is not None else None,
                substeps=int(substeps) if substeps is not None else None,
                auto_rigid_cloud=bool(auto_rigid_cloud),
            )
        )
        return self

    def build(
        self,
        *,
        batch: int = 1,
        dt: float = 0.005,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
        max_contacts: int | None = None,
        max_robot_contacts: int = 32,
        pgs_iters: int = 24,
        proj_iters: int = 6,
        erp: float = 0.2,
        cfm: float = 1e-6,
        speculative_margin: float = 0.002,
        max_baumgarte_vel: float = 1.5,
        env_mu: float = 0.8,
        env_rest: float = 0.0,
        condim: int = 3,
        torsional_mu: float = 0.005,
        rolling_mu: float = 0.0005,
        warm_start_factor: float = 0.8,
        split_impulse: bool = True,
        split_impulse_iters: int = 16,
        ccd_enabled: bool = True,
        sleep_enabled: bool = False,
        sleep_lin_thresh: float = 0.05,
        sleep_ang_thresh: float = 0.10,
        sleep_time_thresh: float = 0.35,
        continuum_coupling_substeps: int = 1,
        use_cuda_graph: bool = False,
        workspace_mb: int = 256,
        enable_beam_contact: bool = True,
        enable_beam_self_contact: bool | None = None,
        beam_contact_k: float = 4000.0,
        beam_contact_c: float = 20.0,
        beam_contact_mu: float = 0.5,
        noslip_iters: int = 0,
        noslip_tol: float = 1e-6,
        solref: tuple[float, float] | None = None,
        solimp: Sequence[float] | None = None,
        coupled_elliptic_cone: bool = False,
        fast_math: bool = False,
    ) -> UnifiedGpuWorld:
        """Compile the unified CUDA kernel and instantiate ``UnifiedGpuWorld`` on GPU."""
        if not self._robots and not self._objects and not self._continuum:
            raise ValueError('WorldBuilder requires at least one robot, rigid object, or continuum solver')

        dev = torch.device(device)
        if dev.type != 'cuda':
            raise ValueError(f'UnifiedGpuWorld requires a CUDA device, got {dev}')

        # Resolve BVH objects on target CUDA device
        resolved_bvhs: list[tuple[GpuTriangleBVH, float, float]] = []
        for raw_bvh, mu_b, rest_b in self._bvhs:
            if isinstance(raw_bvh, GpuTriangleBVH):
                resolved_bvhs.append((raw_bvh, mu_b, rest_b))
            elif isinstance(raw_bvh, TriangleMeshShape):
                bvh_obj = raw_bvh.to_bvh(device=dev) if hasattr(raw_bvh, 'to_bvh') else GpuTriangleBVH(
                    raw_bvh.vertices, raw_bvh.faces, device=dev
                )
                resolved_bvhs.append((bvh_obj, mu_b, rest_b))
            elif isinstance(raw_bvh, tuple) and len(raw_bvh) == 2:
                resolved_bvhs.append((GpuTriangleBVH(raw_bvh[0], raw_bvh[1], device=dev), mu_b, rest_b))
            else:
                raise TypeError(f'Unsupported BVH object: {type(raw_bvh).__name__}')

        # Resolve SDF world & gravity defaults cleanly
        sdf_world = self._sdf_world
        if not self._sdf_explicit:
            if resolved_bvhs:
                # Pure triangle-mesh BVH mode: zero hidden SDF ground plane!
                sdf_world = None
            elif self._continuum and hasattr(self._continuum[0].solver, 'world'):
                sdf_world = self._continuum[0].solver.world
            else:
                sdf_world = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=self._gravity)

        if self._gravity_explicit:
            gravity = self._gravity
        elif sdf_world is not None and hasattr(sdf_world, 'gravity_m_s2'):
            gravity = tuple(float(v) for v in sdf_world.gravity_m_s2)  # type: ignore[assignment]
        elif self._continuum and hasattr(self._continuum[0].solver, 'gravity'):
            gravity = tuple(float(v) for v in self._continuum[0].solver.gravity)  # type: ignore[assignment]
        else:
            gravity = self._gravity

        resolved_max_contacts = (
            int(max_contacts)
            if max_contacts is not None
            else max(64, 6 * len(self._objects) + 4 * len(self._robots))
        )

        return UnifiedGpuWorld(
            robot_entries=list(self._robots),
            object_specs=list(self._objects),
            sdf_world=sdf_world,
            bvhs=resolved_bvhs,
            continuum_entries=list(self._continuum),
            gravity=gravity,
            batch=int(batch),
            dt=float(dt),
            device=dev,
            dtype=dtype,
            max_contacts=resolved_max_contacts,
            max_robot_contacts=int(max_robot_contacts),
            pgs_iters=int(pgs_iters),
            proj_iters=int(proj_iters),
            erp=float(erp),
            cfm=float(cfm),
            speculative_margin=float(speculative_margin),
            max_baumgarte_vel=float(max_baumgarte_vel),
            env_mu=float(env_mu),
            env_rest=float(env_rest),
            condim=int(condim),
            torsional_mu=float(torsional_mu),
            rolling_mu=float(rolling_mu),
            warm_start_factor=float(warm_start_factor),
            split_impulse=bool(split_impulse),
            split_impulse_iters=int(split_impulse_iters),
            ccd_enabled=bool(ccd_enabled),
            sleep_enabled=bool(sleep_enabled),
            sleep_lin_thresh=float(sleep_lin_thresh),
            sleep_ang_thresh=float(sleep_ang_thresh),
            sleep_time_thresh=float(sleep_time_thresh),
            continuum_coupling_substeps=int(continuum_coupling_substeps),
            use_cuda_graph=bool(use_cuda_graph),
            workspace_mb=int(workspace_mb),
            enable_beam_contact=bool(enable_beam_contact),
            enable_beam_self_contact=enable_beam_self_contact,
            beam_contact_k=float(beam_contact_k),
            beam_contact_c=float(beam_contact_c),
            beam_contact_mu=float(beam_contact_mu),
            noslip_iters=int(noslip_iters),
            noslip_tol=float(noslip_tol),
            solref=solref,
            solimp=solimp,
            coupled_elliptic_cone=bool(coupled_elliptic_cone),
            fast_math=bool(fast_math),
        )


# ---------------------------------------------------------------------------
# Unified GPU Multi-Body + Multi-Physics World Runtime
# ---------------------------------------------------------------------------
class UnifiedGpuWorld:
    """Unified NVRTC GPU world runtime coupling robots, free objects, BVH/SDF, actuators & continuum."""

    BLOCK_THREADS: int = 64

    def __init__(
        self,
        *,
        robot_entries: Sequence[RobotEntrySpec],
        object_specs: Sequence[RigidObjectSpec],
        sdf_world: ComposableSDFWorld | None,
        bvhs: Sequence[tuple[GpuTriangleBVH, float, float]],
        continuum_entries: Sequence[_ContinuumEntry],
        gravity: tuple[float, float, float],
        batch: int,
        dt: float,
        device: torch.device,
        dtype: torch.dtype,
        max_contacts: int,
        max_robot_contacts: int,
        pgs_iters: int,
        proj_iters: int,
        erp: float,
        cfm: float,
        speculative_margin: float,
        max_baumgarte_vel: float,
        env_mu: float,
        env_rest: float,
        condim: int = 3,
        torsional_mu: float = 0.005,
        rolling_mu: float = 0.0005,
        warm_start_factor: float = 0.8,
        split_impulse: bool = True,
        split_impulse_iters: int = 16,
        ccd_enabled: bool = True,
        sleep_enabled: bool = False,
        sleep_lin_thresh: float = 0.05,
        sleep_ang_thresh: float = 0.10,
        sleep_time_thresh: float = 0.35,
        continuum_coupling_substeps: int = 1,
        use_cuda_graph: bool = False,
        workspace_mb: int = 256,
        enable_beam_contact: bool = True,
        enable_beam_self_contact: bool | None = None,
        beam_contact_k: float = 4000.0,
        beam_contact_c: float = 20.0,
        beam_contact_mu: float = 0.5,
        noslip_iters: int = 0,
        noslip_tol: float = 1e-6,
        solref: tuple[float, float] | None = None,
        solimp: Sequence[float] | None = None,
        coupled_elliptic_cone: bool = False,
        fast_math: bool = False,
    ) -> None:
        if batch < 1:
            raise ValueError(f'batch must be >= 1, got {batch}')
        if dt <= 0.0:
            raise ValueError(f'dt must be > 0, got {dt}')
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')
        if int(condim) not in (3, 4, 6):
            raise ValueError(f'condim must be 3, 4, or 6, got {condim}')

        self.batch = int(batch)
        self.dt = float(dt)
        self.device = torch.device(device)
        self.dtype = dtype
        self.gravity = gravity
        self.sdf_world = sdf_world
        self.bvhs = [b[0] for b in bvhs]
        self.robot_entries = list(robot_entries)
        self.object_specs = list(object_specs)
        self._continuum_entries = list(continuum_entries)
        self.continuum_solvers: list[Any] = [c.solver for c in self._continuum_entries]
        self.continuum_coupling_substeps = max(1, int(continuum_coupling_substeps))
        self.use_cuda_graph = bool(use_cuda_graph)
        self._c_scalar = ctypes.c_double if dtype == torch.float64 else ctypes.c_float

        self.max_contacts = max(int(max_contacts), 1)
        self.warm_start_factor = max(float(warm_start_factor), 0.0)
        self.split_impulse = bool(split_impulse)
        self.split_impulse_iters = max(int(split_impulse_iters), 1)
        self.ccd_enabled = bool(ccd_enabled)
        self.sleep_enabled = bool(sleep_enabled)
        self.torsional_mu = max(float(torsional_mu), 0.0)
        self.rolling_mu = max(float(rolling_mu), 0.0)
        self.noslip_iters = max(int(noslip_iters), 0)
        self.noslip_tol = max(float(noslip_tol), 1e-12)
        self.coupled_elliptic_cone = bool(coupled_elliptic_cone)
        self.fast_math = bool(fast_math)

        resolved_solref: tuple[float, float] | None = None
        if solref is not None:
            sr_t = tuple(float(v) for v in solref)
            if len(sr_t) != 2:
                raise ValueError(f'solref must have 2 elements (timeconst, dampratio), got {len(sr_t)}')
            resolved_solref = (sr_t[0], sr_t[1])

        resolved_solimp: tuple[float, float, float, float, float] | None = None
        if solimp is not None or resolved_solref is not None:
            defaults_si = (0.9, 0.95, 0.001, 0.5, 2.0)
            si_list = [float(v) for v in (solimp if solimp is not None else defaults_si)]
            if len(si_list) > 5 or len(si_list) < 1:
                raise ValueError(f'solimp must have 1 to 5 elements, got {len(si_list)}')
            while len(si_list) < 5:
                si_list.append(defaults_si[len(si_list)])
            resolved_solimp = (si_list[0], si_list[1], si_list[2], si_list[3], si_list[4])
        self.solref = resolved_solref
        self.solimp = resolved_solimp

        # Validate batch size across continuum solvers
        for c_ent in self._continuum_entries:
            if int(c_ent.solver.batch) != self.batch:
                raise ValueError(
                    f'Continuum solver {type(c_ent.solver).__name__} batch={c_ent.solver.batch} '
                    f'does not match world batch={self.batch}'
                )

        # Compile unified scene IR & NVRTC CUDA module
        self.scene: CompiledUnifiedScene = compile_unified_scene(
            robot_entries=self.robot_entries,
            object_specs=self.object_specs,
            sdf_world=sdf_world,
            bvhs=bvhs,
            gravity=gravity,
            default_condim=int(condim),
            default_torsional_mu=self.torsional_mu,
            default_rolling_mu=self.rolling_mu,
            enable_beam_contact=bool(enable_beam_contact),
            enable_beam_self_contact=enable_beam_self_contact,
            beam_contact_k=float(beam_contact_k),
            beam_contact_c=float(beam_contact_c),
            beam_contact_mu=float(beam_contact_mu),
        )
        self.condim = int(self.scene.scene_condim)
        self._compiled: CompiledUnifiedModule = compile_unified_module(
            self.scene,
            dt=self.dt,
            device=self.device,
            dtype=self.dtype,
            max_contacts=self.max_contacts,
            max_robot_contacts=max_robot_contacts,
            pgs_iters=pgs_iters,
            proj_iters=proj_iters,
            erp=erp,
            cfm=cfm,
            speculative_margin=speculative_margin,
            max_baumgarte_vel=max_baumgarte_vel,
            env_mu=env_mu,
            env_rest=env_rest,
            env_torsional_mu=self.torsional_mu,
            env_rolling_mu=self.rolling_mu,
            condim=self.condim,
            warm_start_factor=self.warm_start_factor,
            split_impulse=self.split_impulse,
            split_impulse_iters=self.split_impulse_iters,
            ccd_enabled=self.ccd_enabled,
            sleep_enabled=self.sleep_enabled,
            sleep_lin_thresh=float(sleep_lin_thresh),
            sleep_ang_thresh=float(sleep_ang_thresh),
            sleep_time_thresh=float(sleep_time_thresh),
            enable_beam_contact=bool(enable_beam_contact),
            enable_beam_self_contact=enable_beam_self_contact,
            beam_contact_k=float(beam_contact_k),
            beam_contact_c=float(beam_contact_c),
            beam_contact_mu=float(beam_contact_mu),
            noslip_iters=self.noslip_iters,
            noslip_tol=self.noslip_tol,
            solref=self.solref,
            solimp=self.solimp,
            coupled_elliptic_cone=self.coupled_elliptic_cone,
            fast_math=self.fast_math,
        )
        self._mod = self._compiled.mod
        self.topology_hash = self._compiled.topology_hash

        # Dimensions
        B = self.batch
        dev = self.device
        dt_t = self.dtype
        self.n_robots = len(self.scene.robots)
        self.n_bodies = self.scene.n_bodies
        self.n_q = self.scene.n_q
        self.n_v = self.scene.n_v
        self.n_act = self.scene.n_act
        self.n_feet = self.scene.n_feet
        self.n_eq_rows = self.scene.n_eq_rows
        self.n_objects = len(self.scene.objects)
        self.n_beam_int = self.scene.n_beam_int
        self.n_tendons = self.scene.n_tendons
        self.robot_slices: list[RobotSlice] = list(self.scene.robots)

        # Allocate persistent GPU state buffers (exact user shapes; empty shapes safely backed by ptr=0)
        self.q = torch.zeros((B, self.n_q), device=dev, dtype=dt_t)
        self.qd = torch.zeros((B, self.n_v), device=dev, dtype=dt_t)
        self.x = torch.zeros((B, self.n_bodies, 7), device=dev, dtype=dt_t)
        self.v = torch.zeros((B, self.n_bodies, 6), device=dev, dtype=dt_t)
        self.act_target = torch.zeros((B, self.n_act), device=dev, dtype=dt_t)
        self.joint_pos = torch.zeros((B, self.n_act), device=dev, dtype=dt_t)
        self.joint_vel = torch.zeros((B, self.n_act), device=dev, dtype=dt_t)
        self.joint_torque = torch.zeros((B, self.n_act), device=dev, dtype=dt_t)
        self.body_contact_forces = torch.zeros((B, self.n_bodies, 3), device=dev, dtype=dt_t)
        self.foot_contact_forces = torch.zeros((B, self.n_feet, 3), device=dev, dtype=dt_t)
        self.eq_violation = torch.zeros((B, self.n_eq_rows), device=dev, dtype=dt_t)
        self.eq_force = torch.zeros((B, self.n_eq_rows), device=dev, dtype=dt_t)
        self.obj_x = torch.zeros((B, self.n_objects, 7), device=dev, dtype=dt_t)
        self.obj_v = torch.zeros((B, self.n_objects, 6), device=dev, dtype=dt_t)
        self.obj_contact_forces = torch.zeros((B, self.n_objects, 3), device=dev, dtype=dt_t)
        self.beam_x = torch.zeros((B, max(self.n_beam_int, 1), 7), device=dev, dtype=dt_t)
        self.beam_v = torch.zeros((B, max(self.n_beam_int, 1), 6), device=dev, dtype=dt_t)
        self.ten_state = torch.zeros((B, self.n_tendons), device=dev, dtype=dt_t)
        self.ten_tensions = torch.zeros((B, self.n_tendons), device=dev, dtype=dt_t)
        self.tendon_target = torch.zeros((B, self.n_tendons), device=dev, dtype=dt_t)
        mapped_tids: list[int] = []
        mapped_aids: list[int] = []
        for t_idx in range(self.n_tendons):
            aid_t = int(self.scene.ten_meta_i[t_idx * 5 + 2])
            if aid_t >= 0:
                mapped_tids.append(t_idx)
                mapped_aids.append(aid_t)
        self._ten_act_tids = (
            torch.tensor(mapped_tids, device=dev, dtype=torch.long)
            if mapped_tids
            else torch.zeros((0,), device=dev, dtype=torch.long)
        )
        self._ten_act_aids = (
            torch.tensor(mapped_aids, device=dev, dtype=torch.long)
            if mapped_aids
            else torch.zeros((0,), device=dev, dtype=torch.long)
        )
        self.n_active_contacts = torch.zeros((B,), device=dev, dtype=torch.int32)
        self.max_penetration = torch.zeros((B,), device=dev, dtype=dt_t)
        self.failed_mask = torch.zeros((B,), device=dev, dtype=torch.uint8)

        # Persistent GPU contact warm-start cache & free-object island sleeping state (zero host sync, CUDAGraph-safe)
        self._con_cache_cnt = torch.zeros((B,), device=dev, dtype=torch.int32)
        self._con_cache_key = torch.zeros((B, self.max_contacts), device=dev, dtype=torch.int32)
        self._con_cache_data = torch.zeros((B, self.max_contacts, 9), device=dev, dtype=dt_t)
        nobj_alloc = max(self.n_objects, 1)
        self._obj_sleep_t = torch.zeros((B, nobj_alloc), device=dev, dtype=dt_t)
        self._obj_asleep_buf = torch.zeros((B, nobj_alloc), device=dev, dtype=torch.uint8)
        self.obj_asleep = self._obj_asleep_buf[:, : self.n_objects]

        # External force/torque buffers (mutated by user, 2nd-order actuators, or continuum coupler)
        self.tau_ext = torch.zeros((B, self.n_v), device=dev, dtype=dt_t)
        self.body_wrench_ext = torch.zeros((B, self.n_bodies, 6), device=dev, dtype=dt_t)
        self.obj_wrench_ext = torch.zeros((B, self.n_objects, 6), device=dev, dtype=dt_t)

        # Internal scratch buffers for combined actuator / continuum contributions (zero host sync!)
        self._tau_work = torch.zeros((B, self.n_v), device=dev, dtype=dt_t)
        self._bw_work = torch.zeros((B, self.n_bodies, 6), device=dev, dtype=dt_t)
        self._ow_work = torch.zeros((B, self.n_objects, 6), device=dev, dtype=dt_t)
        self.last_continuum_wrench: torch.Tensor | None = None

        # Chunked SoA GPU workspace capped cleanly to workspace_mb
        elem_bytes = 8 if dtype == torch.float64 else 4
        ws_reals = max(self._compiled.ws_reals, 1)
        bytes_per_env = ws_reals * elem_bytes
        cap_bytes = max(int(workspace_mb), 16) * 1024 * 1024
        self._ws_chunk = min(B, max(1, cap_bytes // max(bytes_per_env, 1)))
        self._ws = torch.empty((ws_reals, self._ws_chunk), device=dev, dtype=dt_t)

        # Instantiate 2nd-order BrushlessActuatorModels for robots with actuator_cfg
        self._actuators: dict[int, BrushlessActuatorModel] = {}
        self._act_v_indices: dict[int, torch.Tensor] = {}
        for r_idx, (entry, rsl) in enumerate(zip(self.robot_entries, self.robot_slices)):
            if entry.actuator_cfg is not None and rsl.act_count > 0:
                model = BrushlessActuatorModel(
                    entry.actuator_cfg,
                    n_act=rsl.act_count,
                    batch=B,
                    device=dev,
                    dtype=dt_t,
                    backend=entry.actuator_backend,
                )
                self._actuators[r_idx] = model
                v_idxs = [self.scene.v_idx_of_act[a] for a in range(rsl.act_start, rsl.act_start + rsl.act_count)]
                self._act_v_indices[r_idx] = torch.tensor(v_idxs, device=dev, dtype=torch.long)

        # Precompute unified body tables for continuum coupling & momentum diagnostics
        self._n_all_bodies = self.n_bodies + self.n_objects
        self._robot_com_local = torch.tensor(
            self.scene.body_com_spec_graph or [(0.0, 0.0, 0.0)], device=dev, dtype=dt_t
        ).reshape(max(self.n_bodies, 1), 3)
        robot_masses = [0.0 if fx else float(m) for fx, m in zip(self.scene.body_fixed_graph, self.scene.body_mass_graph)]
        obj_masses = [0.0 if o.fixed else float(o.mass) for o in self.scene.objects]
        all_masses = robot_masses + obj_masses
        self._all_body_mass = (
            torch.tensor(all_masses, device=dev, dtype=dt_t)[None, :].expand(B, -1).contiguous()
            if all_masses
            else torch.zeros((B, 0), device=dev, dtype=dt_t)
        )
        self._robot_free_mass_f64 = (
            torch.tensor(robot_masses, device=dev, dtype=torch.float64)
            if robot_masses
            else torch.zeros((0,), device=dev, dtype=torch.float64)
        )
        self._obj_free_mass_f64 = (
            torch.tensor(obj_masses, device=dev, dtype=torch.float64)
            if obj_masses
            else torch.zeros((0,), device=dev, dtype=torch.float64)
        )
        inv_i_locs: list[np.ndarray] = []
        for gb in range(self.n_bodies):
            tb = self.scene.graph_to_tree[gb]
            if self.scene.body_fixed_graph[gb] or float(self.scene.mass[tb]) <= 0.0:
                inv_i_locs.append(np.zeros((3, 3), dtype=np.float64))
            else:
                I_mat = np.asarray(self.scene.I_body[tb], dtype=np.float64).reshape(3, 3)
                I_sym = 0.5 * (I_mat + I_mat.T)
                evals, evecs = np.linalg.eigh(I_sym)
                inv_evals = np.where(evals > 1e-12, 1.0 / evals, 0.0)
                inv_i_locs.append((evecs * inv_evals) @ evecs.T)
        for obj in self.scene.objects:
            if obj.fixed or obj.inv_mass <= 0.0:
                inv_i_locs.append(np.zeros((3, 3), dtype=np.float64))
            else:
                inv_i_locs.append(np.asarray(obj.inv_inertia, dtype=np.float64).reshape(3, 3))
        self._all_body_inv_inertia_local = (
            torch.tensor(np.stack(inv_i_locs, axis=0), device=dev, dtype=dt_t)
            if inv_i_locs
            else torch.zeros((0, 3, 3), device=dev, dtype=dt_t)
        )
        self._setup_continuum_colliders()

        # CUDAGraph cache keyed strictly by monotonic instance UID + (steps, dt, flags) — NEVER raw data_ptr!
        self._instance_uid = next(_GRAPH_UID_COUNTER)
        self._graphs: dict[tuple[int, int, float, bool, bool, bool], torch.cuda.CUDAGraph] = {}
        self.step_count: int = 0

        # Perform initial full reset
        self.reset()

    # ------------------------------------------------------------------
    # Continuum Geometry & Auto-Boundary Setup
    # ------------------------------------------------------------------
    def _setup_continuum_colliders(self) -> None:
        dev = self.device
        dt_t = self.dtype
        N_all = self._n_all_bodies
        if not self._continuum_entries or N_all == 0:
            self._cont_body_radii = torch.zeros((N_all,), device=dev, dtype=dt_t)
            self._cont_cap_pa: torch.Tensor | None = None
            self._cont_cap_pb: torch.Tensor | None = None
            self._cont_cap_r: torch.Tensor | None = None
            self._cont_cap_own: torch.Tensor | None = None
            return

        body_r = [0.0] * N_all
        cap_pa: list[tuple[float, float, float]] = []
        cap_pb: list[tuple[float, float, float]] = []
        cap_r: list[float] = []
        cap_own: list[int] = []

        # Robot link colliders in COM-relative local coordinates
        robot_has_col = [False] * self.n_bodies
        for col in self.scene.rcols:
            tb = col.body_id
            gb = self.scene.tree_to_graph[tb]
            cm = self.scene.com[tb]
            robot_has_col[gb] = True
            if col.kind == 1:
                pa = (col.p_a[0] - cm[0], col.p_a[1] - cm[1], col.p_a[2] - cm[2])
                pb = (col.p_b[0] - cm[0], col.p_b[1] - cm[1], col.p_b[2] - cm[2])
                cap_pa.append(pa)
                cap_pb.append(pb)
                cap_r.append(float(col.radius))
                cap_own.append(gb)
            elif col.kind == 2:
                # Box link collider -> inscribed sphere at collider center
                lp = (col.local_pos[0] - cm[0], col.local_pos[1] - cm[1], col.local_pos[2] - cm[2])
                rad = max(min(col.box_half), 1e-4)
                cap_pa.append(lp)
                cap_pb.append(lp)
                cap_r.append(float(rad))
                cap_own.append(gb)
            else:
                lp = (col.local_pos[0] - cm[0], col.local_pos[1] - cm[1], col.local_pos[2] - cm[2])
                cap_pa.append(lp)
                cap_pb.append(lp)
                cap_r.append(float(col.radius))
                cap_own.append(gb)

        # Fallback sphere radius for robot bodies with no explicit colliders
        for rsl in self.robot_slices:
            g = rsl.tree.source_graph
            if g is None:
                continue
            for local_gb, bspec in enumerate(g.bodies):
                gb = rsl.graph_body_start + local_gb
                if not robot_has_col[gb]:
                    body_r[gb] = float(bspec.collision_radius_m)

        # Free rigid objects -> spheres / capsules / 8-corner inscribed spheres for boxes
        for o_i, obj in enumerate(self.scene.objects):
            owner = self.n_bodies + o_i
            sh = obj.shape
            if isinstance(sh, SphereShape):
                body_r[owner] = float(sh.radius)
            elif isinstance(sh, CapsuleShape):
                cap_pa.append((0.0, 0.0, -float(sh.half_height)))
                cap_pb.append((0.0, 0.0, float(sh.half_height)))
                cap_r.append(float(sh.radius))
                cap_own.append(owner)
            elif isinstance(sh, BoxShape):
                hx, hy, hz = sh.half_extents
                r_in = min(hx, hy, hz)
                body_r[owner] = float(r_in)
                rc = max(0.5 * r_in, 1e-4)
                ox, oy, oz = max(hx - rc, 0.0), max(hy - rc, 0.0), max(hz - rc, 0.0)
                if ox > 1e-5 or oy > 1e-5 or oz > 1e-5:
                    for sx in (-1.0, 1.0):
                        for sy in (-1.0, 1.0):
                            for sz in (-1.0, 1.0):
                                pt = (sx * ox, sy * oy, sz * oz)
                                cap_pa.append(pt)
                                cap_pb.append(pt)
                                cap_r.append(float(rc))
                                cap_own.append(owner)
            elif isinstance(sh, CylinderShape):
                cap_pa.append((0.0, 0.0, -max(float(sh.half_height) - float(sh.radius), 0.0)))
                cap_pb.append((0.0, 0.0, max(float(sh.half_height) - float(sh.radius), 0.0)))
                cap_r.append(float(sh.radius))
                cap_own.append(owner)
            elif isinstance(sh, CompoundShape):
                for (c_sh, c_pos, _), R_c in zip(sh.children, sh.child_rotations()):
                    cp = np.asarray(c_pos, dtype=np.float64)
                    if isinstance(c_sh, SphereShape):
                        pt = (float(cp[0]), float(cp[1]), float(cp[2]))
                        cap_pa.append(pt)
                        cap_pb.append(pt)
                        cap_r.append(float(c_sh.radius))
                        cap_own.append(owner)
                    elif isinstance(c_sh, CapsuleShape):
                        ax = R_c[:, 2] * float(c_sh.half_height)
                        p0, p1 = cp - ax, cp + ax
                        cap_pa.append((float(p0[0]), float(p0[1]), float(p0[2])))
                        cap_pb.append((float(p1[0]), float(p1[1]), float(p1[2])))
                        cap_r.append(float(c_sh.radius))
                        cap_own.append(owner)
                    elif isinstance(c_sh, BoxShape):
                        hx, hy, hz = c_sh.half_extents
                        rc = max(min(hx, hy, hz), 1e-4)
                        pt = (float(cp[0]), float(cp[1]), float(cp[2]))
                        cap_pa.append(pt)
                        cap_pb.append(pt)
                        cap_r.append(float(rc))
                        cap_own.append(owner)
                    else:
                        pt = (float(cp[0]), float(cp[1]), float(cp[2]))
                        cap_pa.append(pt)
                        cap_pb.append(pt)
                        cap_r.append(max(0.5 * float(c_sh.bounding_radius), 1e-4))
                        cap_own.append(owner)
            else:
                body_r[owner] = 0.75 * float(sh.bounding_radius)

        self._cont_body_radii = torch.tensor(body_r, device=dev, dtype=dt_t).contiguous()
        if cap_own:
            self._cont_cap_pa = torch.tensor(cap_pa, device=dev, dtype=dt_t).contiguous()
            self._cont_cap_pb = torch.tensor(cap_pb, device=dev, dtype=dt_t).contiguous()
            self._cont_cap_r = torch.tensor(cap_r, device=dev, dtype=dt_t).contiguous()
            self._cont_cap_own = torch.tensor(cap_own, device=dev, dtype=torch.int32).contiguous()
        else:
            self._cont_cap_pa = None
            self._cont_cap_pb = None
            self._cont_cap_r = None
            self._cont_cap_own = None

        # Auto-generate unified RigidBoundaryCloud for SPH fluid solvers that don't have one yet
        for c_ent in self._continuum_entries:
            if isinstance(c_ent.solver, SphFluidGpuSolver) and c_ent.auto_rigid_cloud and c_ent.solver.N_rb == 0:
                cloud = _build_auto_sph_cloud(self.scene, c_ent.solver.spacing, c_ent.solver.dtype)
                if cloud is not None:
                    c_ent.solver.set_rigid_boundary_cloud(cloud)

    def _gather_continuum_body_state(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ]:
        """Gather unified world COM poses, quats, twists, radii, masses & capsules (zero host sync)."""
        B = self.batch
        bx_parts: list[torch.Tensor] = []
        bq_parts: list[torch.Tensor] = []
        bv_parts: list[torch.Tensor] = []

        if self.n_bodies > 0:
            q_rb = self.x[:, :, 3:7]
            com_w = quat_rotate(q_rb, self._robot_com_local[None, :, :].expand(B, -1, -1))
            p_com = self.x[:, :, :3] + com_w
            w_rb = self.v[:, :, 3:6]
            v_com = self.v[:, :, :3] + torch.linalg.cross(w_rb, com_w, dim=-1)
            bx_parts.append(p_com)
            bq_parts.append(q_rb)
            bv_parts.append(torch.cat((v_com, w_rb), dim=-1))

        if self.n_objects > 0:
            bx_parts.append(self.obj_x[:, :, :3])
            bq_parts.append(self.obj_x[:, :, 3:7])
            bv_parts.append(self.obj_v)

        bx = torch.cat(bx_parts, dim=1).contiguous() if len(bx_parts) > 1 else bx_parts[0].contiguous()
        bq = torch.cat(bq_parts, dim=1).contiguous() if len(bq_parts) > 1 else bq_parts[0].contiguous()
        bv = torch.cat(bv_parts, dim=1).contiguous() if len(bv_parts) > 1 else bv_parts[0].contiguous()

        capsules = None
        if self._cont_cap_own is not None:
            assert self._cont_cap_pa is not None and self._cont_cap_pb is not None and self._cont_cap_r is not None
            own_l = self._cont_cap_own.long()
            ox = bx[:, own_l, :]
            oq = bq[:, own_l, :]
            pa_w = ox + quat_rotate(oq, self._cont_cap_pa[None, :, :].expand(B, -1, -1))
            pb_w = ox + quat_rotate(oq, self._cont_cap_pb[None, :, :].expand(B, -1, -1))
            capsules = (pa_w.contiguous(), pb_w.contiguous(), self._cont_cap_r, self._cont_cap_own)

        return bx, bq, bv, self._cont_body_radii, self._all_body_mass, capsules

    # ------------------------------------------------------------------
    # Low-Level Kernel Launchers (Zero Host Sync)
    # ------------------------------------------------------------------
    def _launch_step_chunked(
        self,
        n_steps: int,
        h: float,
        *,
        tau_buf: torch.Tensor | None,
        bw_buf: torch.Tensor | None,
        ow_buf: torch.Tensor | None,
    ) -> None:
        c = self._compiled
        st = c.shape_tabs
        mt = c.mesh_tabs
        cs = self._c_scalar
        use_tau = 1 if (tau_buf is not None and self.n_v > 0) else 0
        use_bw = 1 if (bw_buf is not None and self.n_bodies > 0) else 0
        use_ow = 1 if (ow_buf is not None and self.n_objects > 0) else 0

        for offset in range(0, self.batch, self._ws_chunk):
            wsB = min(self._ws_chunk, self.batch - offset)
            blocks = (wsB + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            self._mod.launch(
                'uf_step_kernel',
                (blocks, 1, 1),
                (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch),
                    ctypes.c_int(offset),
                    ctypes.c_int(wsB),
                    ctypes.c_int(n_steps),
                    cs(h),
                    cs(self.dt),
                    ctypes.c_int(use_tau),
                    ctypes.c_int(use_bw),
                    ctypes.c_int(use_ow),
                    _ptr(c.sdf_buf),
                    _ptr(c.mat_mu),
                    _ptr(st.si),
                    _ptr(st.sf),
                    _ptr(st.hmeta),
                    _ptr(st.hverts),
                    _ptr(st.hplanes),
                    _ptr(st.hfaces),
                    _ptr(st.hfidx),
                    _ptr(st.csid),
                    _ptr(st.cxf),
                    _ptr(mt.nodes_ptr),
                    _ptr(mt.tris_ptr),
                    _ptr(mt.aabb),
                    _ptr(c.bvh_mu),
                    _ptr(c.bvh_rest),
                    _ptr(c.beam_meta_i),
                    _ptr(c.beam_static_f),
                    _ptr(c.elem_static_f),
                    _ptr(self.beam_x),
                    _ptr(self.beam_v),
                    _ptr(self.ten_state),
                    _ptr(self.tendon_target),
                    _ptr(self.ten_tensions),
                    _ptr(self.q),
                    _ptr(self.qd),
                    _ptr(self.act_target),
                    _ptr(tau_buf),
                    _ptr(bw_buf),
                    _ptr(self.obj_x),
                    _ptr(self.obj_v),
                    _ptr(ow_buf),
                    _ptr(self.x),
                    _ptr(self.v),
                    _ptr(self.joint_pos),
                    _ptr(self.joint_vel),
                    _ptr(self.joint_torque),
                    _ptr(self.body_contact_forces),
                    _ptr(self.foot_contact_forces),
                    _ptr(self.obj_contact_forces),
                    _ptr(self.eq_violation),
                    _ptr(self.eq_force),
                    _ptr(self.n_active_contacts),
                    _ptr(self.max_penetration),
                    _ptr(self.failed_mask),
                    _ptr(self._con_cache_cnt),
                    _ptr(self._con_cache_key),
                    _ptr(self._con_cache_data),
                    _ptr(self._obj_sleep_t),
                    _ptr(self._obj_asleep_buf),
                    _ptr(self._ws),
                ],
            )

    def sync_fk(self) -> None:
        """Recompute world robot poses ``x``, twists ``v``, ``joint_pos/vel`` & ``eq_violation`` from ``q, qd``."""
        if self.n_bodies == 0:
            return
        for offset in range(0, self.batch, self._ws_chunk):
            wsB = min(self._ws_chunk, self.batch - offset)
            blocks = (wsB + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            self._mod.launch(
                'uf_fk_kernel',
                (blocks, 1, 1),
                (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch),
                    ctypes.c_int(offset),
                    ctypes.c_int(wsB),
                    _ptr(self.q),
                    _ptr(self.qd),
                    _ptr(self.x),
                    _ptr(self.v),
                    _ptr(self.joint_pos),
                    _ptr(self.joint_vel),
                    _ptr(self.eq_violation),
                    _ptr(self._ws),
                ],
            )

    def reset(self) -> None:
        """Reset all environments, actuators, external wrenches & attached continuum solvers."""
        self.reset_envs(None)
        for c_ent in self._continuum_entries:
            if hasattr(c_ent.solver, 'reset'):
                c_ent.solver.reset()
        self.tau_ext.zero_()
        self.body_wrench_ext.zero_()
        self.obj_wrench_ext.zero_()
        self.step_count = 0

    def reset_envs(self, env_mask: torch.Tensor | Sequence[bool] | None) -> None:
        """Zero-sync selective reset of environments where ``env_mask`` is True (or all if ``None``)."""
        mask_u8: torch.Tensor | None = None
        mask_bool: torch.Tensor | None = None
        if env_mask is not None:
            mask_bool = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(self.batch)
            mask_u8 = mask_bool.to(dtype=torch.uint8).contiguous()

        c = self._compiled
        for offset in range(0, self.batch, self._ws_chunk):
            wsB = min(self._ws_chunk, self.batch - offset)
            blocks = (wsB + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            self._mod.launch(
                'uf_reset_kernel',
                (blocks, 1, 1),
                (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch),
                    ctypes.c_int(offset),
                    ctypes.c_int(wsB),
                    _ptr(mask_u8),
                    _ptr(c.beam_rest_int),
                    _ptr(self.beam_x),
                    _ptr(self.beam_v),
                    _ptr(self.ten_state),
                    _ptr(self.tendon_target),
                    _ptr(self.ten_tensions),
                    _ptr(self.q),
                    _ptr(self.qd),
                    _ptr(self.act_target),
                    _ptr(self.obj_x),
                    _ptr(self.obj_v),
                    _ptr(self.x),
                    _ptr(self.v),
                    _ptr(self.joint_pos),
                    _ptr(self.joint_vel),
                    _ptr(self.joint_torque),
                    _ptr(self.body_contact_forces),
                    _ptr(self.foot_contact_forces),
                    _ptr(self.obj_contact_forces),
                    _ptr(self.eq_violation),
                    _ptr(self.eq_force),
                    _ptr(self.n_active_contacts),
                    _ptr(self.max_penetration),
                    _ptr(self.failed_mask),
                    _ptr(self._con_cache_cnt),
                    _ptr(self._obj_sleep_t),
                    _ptr(self._obj_asleep_buf),
                    _ptr(self._ws),
                ],
            )

        for act in self._actuators.values():
            act.reset(env_mask=mask_bool)

        if mask_bool is not None:
            m2 = mask_bool[:, None]
            m3 = mask_bool[:, None, None]
            if self.n_v > 0:
                self.tau_ext.masked_fill_(m2, 0.0)
            if self.n_bodies > 0:
                self.body_wrench_ext.masked_fill_(m3, 0.0)
            if self.n_objects > 0:
                self.obj_wrench_ext.masked_fill_(m3, 0.0)

    # ------------------------------------------------------------------
    # Stepping Core (Multi-Body + 2nd-Order Actuators + Continuum + CUDAGraph)
    # ------------------------------------------------------------------
    def _run_coupled_body_step(
        self,
        steps: int,
        dt_step: float,
        use_ext_tau: bool,
        use_ext_bw: bool,
        use_ext_ow: bool,
    ) -> None:
        has_act = bool(self._actuators)
        has_cont = bool(self._continuum_entries)

        if not has_act and not has_cont:
            self._launch_step_chunked(
                steps,
                dt_step,
                tau_buf=self.tau_ext if use_ext_tau else None,
                bw_buf=self.body_wrench_ext if use_ext_bw else None,
                ow_buf=self.obj_wrench_ext if use_ext_ow else None,
            )
            return

        n_coup = self.continuum_coupling_substeps if has_cont else 1
        dt_c = dt_step / float(n_coup)

        for _ in range(steps):
            for _ in range(n_coup):
                # 1. Step 2nd-order BrushlessActuatorModels -> scatter FOC torques into _tau_work
                tau_arg: torch.Tensor | None = self.tau_ext if use_ext_tau else None
                if has_act:
                    if use_ext_tau:
                        self._tau_work.copy_(self.tau_ext)
                    else:
                        self._tau_work.zero_()
                    for r_idx, act_model in self._actuators.items():
                        rsl = self.robot_slices[r_idx]
                        a0, a1 = rsl.act_start, rsl.act_start + rsl.act_count
                        q_a = self.joint_pos[:, a0:a1].contiguous()
                        qd_a = self.joint_vel[:, a0:a1].contiguous()
                        q_des = self.act_target[:, a0:a1].contiguous()
                        tau_out, _ = act_model.step(q_a, qd_a, q_des, dt_c)
                        self._tau_work.index_add_(1, self._act_v_indices[r_idx], tau_out)
                    tau_arg = self._tau_work

                # 2. Step attached GPU continuum solvers -> accumulate exact Newton 3rd law wrenches
                bw_arg: torch.Tensor | None = self.body_wrench_ext if use_ext_bw else None
                ow_arg: torch.Tensor | None = self.obj_wrench_ext if use_ext_ow else None
                if has_cont and self._n_all_bodies > 0:
                    bx, bq, bv, br, bm, caps = self._gather_continuum_body_state()
                    b_inv_I: torch.Tensor | None = None
                    if any(bool(getattr(c_ent.solver, 'has_rigid_attachments', False)) for c_ent in self._continuum_entries):
                        Rw = quat_to_mat(bq)
                        b_inv_I = torch.einsum(
                            'bnij,njk,bnlk->bnil', Rw, self._all_body_inv_inertia_local, Rw
                        ).contiguous()
                    w_tot = torch.zeros((self.batch, self._n_all_bodies, 6), device=self.device, dtype=self.dtype)
                    for c_ent in self._continuum_entries:
                        sol = c_ent.solver
                        if isinstance(sol, SphFluidGpuSolver):
                            w_c = sol.step(
                                dt=dt_c,
                                substeps=c_ent.substeps,
                                body_x=bx.to(dtype=sol.dtype),
                                body_q=bq.to(dtype=sol.dtype),
                                body_v=bv.to(dtype=sol.dtype),
                                body_mass=bm.to(dtype=sol.dtype),
                                integrate_bodies=False,
                            )
                        else:
                            ns = (
                                c_ent.substeps
                                if c_ent.substeps is not None
                                else max(1, int(round(getattr(sol, 'substeps', 1) * dt_c / max(getattr(sol, 'dt', dt_c), 1e-9))))
                            )
                            caps_cast = None
                            if caps is not None:
                                caps_cast = (
                                    caps[0].to(dtype=sol.dtype),
                                    caps[1].to(dtype=sol.dtype),
                                    caps[2].to(dtype=sol.dtype),
                                    caps[3],
                                )
                            step_kwargs: dict[str, Any] = dict(
                                dt=dt_c,
                                substeps=ns,
                                body_x=bx.to(dtype=sol.dtype),
                                body_v=bv.to(dtype=sol.dtype),
                                body_radii=br.to(dtype=sol.dtype),
                                body_mass=bm.to(dtype=sol.dtype),
                                capsules=caps_cast,
                                body_mu=c_ent.body_mu,
                                body_restitution=c_ent.body_restitution,
                                body_k=c_ent.body_k,
                                body_c=c_ent.body_c,
                            )
                            if bool(getattr(sol, 'has_rigid_attachments', False)) and b_inv_I is not None:
                                step_kwargs['body_q'] = bq.to(dtype=sol.dtype)
                                step_kwargs['body_inv_inertia'] = b_inv_I.to(dtype=sol.dtype)
                            w_c = sol.step(**step_kwargs)
                        if w_c is not None:
                            w_tot.add_(w_c.to(dtype=self.dtype))

                    self.last_continuum_wrench = w_tot
                    if self.n_bodies > 0:
                        if use_ext_bw:
                            self._bw_work.copy_(self.body_wrench_ext)
                            self._bw_work.add_(w_tot[:, : self.n_bodies, :])
                        else:
                            self._bw_work.copy_(w_tot[:, : self.n_bodies, :])
                        bw_arg = self._bw_work
                    if self.n_objects > 0:
                        if use_ext_ow:
                            self._ow_work.copy_(self.obj_wrench_ext)
                            self._ow_work.add_(w_tot[:, self.n_bodies :, :])
                        else:
                            self._ow_work.copy_(w_tot[:, self.n_bodies :, :])
                        ow_arg = self._ow_work
                elif has_cont:
                    for c_ent in self._continuum_entries:
                        c_ent.solver.step(dt=dt_c, substeps=c_ent.substeps)

                # 3. Advance coupled multi-body + free-object + equality + BVH/SDF NVRTC kernel
                self._launch_step_chunked(
                    1,
                    dt_c,
                    tau_buf=tau_arg,
                    bw_buf=bw_arg,
                    ow_buf=ow_arg,
                )

    def _snapshot_for_graph(self) -> dict[str, Any]:
        snap: dict[str, Any] = {
            'q': self.q.clone(),
            'qd': self.qd.clone(),
            'x': self.x.clone(),
            'v': self.v.clone(),
            'joint_pos': self.joint_pos.clone(),
            'joint_vel': self.joint_vel.clone(),
            'joint_torque': self.joint_torque.clone(),
            'body_f': self.body_contact_forces.clone(),
            'foot_f': self.foot_contact_forces.clone(),
            'eqC': self.eq_violation.clone(),
            'eqF': self.eq_force.clone(),
            'obj_x': self.obj_x.clone(),
            'obj_v': self.obj_v.clone(),
            'obj_f': self.obj_contact_forces.clone(),
            'beam_x': self.beam_x.clone(),
            'beam_v': self.beam_v.clone(),
            'ten_state': self.ten_state.clone(),
            'ten_tensions': self.ten_tensions.clone(),
            'nc': self.n_active_contacts.clone(),
            'mpen': self.max_penetration.clone(),
            'failed': self.failed_mask.clone(),
            'cc_cnt': self._con_cache_cnt.clone(),
            'cc_key': self._con_cache_key.clone(),
            'cc_data': self._con_cache_data.clone(),
            'sleep_t': self._obj_sleep_t.clone(),
            'asleep': self._obj_asleep_buf.clone(),
            'acts': {},
        }
        for r_idx, m in self._actuators.items():
            snap['acts'][r_idx] = (
                m.i_q.clone(),
                m.di_q.clone(),
                m.omega_m.clone(),
                m.gear_play.clone(),
                m.temp.clone(),
                m.soc.clone(),
                m.v_bus.clone(),
                m.i_bus.clone(),
                m.tau_out.clone(),
                m.tau_motor.clone(),
                m.p_elec.clone(),
                m.derate.clone(),
                m.r_wind.clone(),
                m.i_ref.clone(),
                m.engaged.clone(),
            )
        return snap

    def _restore_from_snapshot(self, snap: dict[str, Any]) -> None:
        for dst, key in (
            (self.q, 'q'),
            (self.qd, 'qd'),
            (self.x, 'x'),
            (self.v, 'v'),
            (self.joint_pos, 'joint_pos'),
            (self.joint_vel, 'joint_vel'),
            (self.joint_torque, 'joint_torque'),
            (self.body_contact_forces, 'body_f'),
            (self.foot_contact_forces, 'foot_f'),
            (self.eq_violation, 'eqC'),
            (self.eq_force, 'eqF'),
            (self.obj_x, 'obj_x'),
            (self.obj_v, 'obj_v'),
            (self.obj_contact_forces, 'obj_f'),
            (self.beam_x, 'beam_x'),
            (self.beam_v, 'beam_v'),
            (self.ten_state, 'ten_state'),
            (self.ten_tensions, 'ten_tensions'),
            (self.n_active_contacts, 'nc'),
            (self.max_penetration, 'mpen'),
            (self.failed_mask, 'failed'),
            (self._con_cache_cnt, 'cc_cnt'),
            (self._con_cache_key, 'cc_key'),
            (self._con_cache_data, 'cc_data'),
            (self._obj_sleep_t, 'sleep_t'),
            (self._obj_asleep_buf, 'asleep'),
        ):
            if dst.numel() > 0:
                dst.copy_(snap[key])
        for r_idx, tup in snap['acts'].items():
            m = self._actuators[r_idx]
            for dst, src in zip(
                (
                    m.i_q, m.di_q, m.omega_m, m.gear_play, m.temp, m.soc, m.v_bus, m.i_bus,
                    m.tau_out, m.tau_motor, m.p_elec, m.derate, m.r_wind, m.i_ref, m.engaged,
                ),
                tup,
            ):
                if dst.numel() > 0:
                    dst.copy_(src)

    def step(
        self,
        targets: torch.Tensor | Sequence[float] | None = None,
        *,
        steps: int = 1,
        dt: float | None = None,
        use_external_forces: bool = False,
        tendon_targets: torch.Tensor | Sequence[float] | None = None,
    ) -> UnifiedWorldState:
        """Advance the entire unified world by ``steps`` steps of ``dt`` (zero host sync on steady path)."""
        n_steps = int(steps)
        if n_steps <= 0:
            return self.state
        dt_step = float(self.dt if dt is None else dt)

        if targets is not None and self.n_act > 0:
            self.set_act_targets(targets)
            if tendon_targets is None and self._ten_act_tids.numel() > 0:
                self.tendon_target.index_copy_(
                    1, self._ten_act_tids, self.act_target.index_select(1, self._ten_act_aids)
                )
        if tendon_targets is not None and self.n_tendons > 0:
            self.set_tendon_targets(tendon_targets)

        use_tau = bool(use_external_forces and self.n_v > 0)
        use_bw = bool(use_external_forces and self.n_bodies > 0)
        use_ow = bool(use_external_forces and self.n_objects > 0)

        if self.use_cuda_graph and not self._continuum_entries:
            key = (self._instance_uid, n_steps, dt_step, use_tau, use_bw, use_ow)
            g = self._graphs.get(key)
            if g is None:
                snap = self._snapshot_for_graph()
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    self._run_coupled_body_step(n_steps, dt_step, use_tau, use_bw, use_ow)
                torch.cuda.current_stream(self.device).wait_stream(stream)
                self._restore_from_snapshot(snap)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._run_coupled_body_step(n_steps, dt_step, use_tau, use_bw, use_ow)
                self._restore_from_snapshot(snap)
                self._graphs[key] = g
            g.replay()
        else:
            self._run_coupled_body_step(n_steps, dt_step, use_tau, use_bw, use_ow)

        self.step_count += n_steps
        return self.state

    # ------------------------------------------------------------------
    # State Setters, Accessors & Diagnostics
    # ------------------------------------------------------------------
    @property
    def state(self) -> UnifiedWorldState:
        """Zero-copy structured view of all live GPU state tensors."""
        return UnifiedWorldState(
            q=self.q,
            qd=self.qd,
            x=self.x,
            v=self.v,
            joint_pos=self.joint_pos,
            joint_vel=self.joint_vel,
            joint_torque=self.joint_torque,
            body_contact_forces=self.body_contact_forces,
            foot_contact_forces=self.foot_contact_forces,
            eq_violation=self.eq_violation,
            eq_force=self.eq_force,
            obj_x=self.obj_x,
            obj_v=self.obj_v,
            obj_contact_forces=self.obj_contact_forces,
            beam_x=self.beam_x[:, : self.n_beam_int, :],
            beam_v=self.beam_v[:, : self.n_beam_int, :],
            n_active_contacts=self.n_active_contacts,
            max_penetration=self.max_penetration,
            failed_mask=self.failed_mask,
            act_target=self.act_target,
            step_count=self.step_count,
            obj_asleep=self.obj_asleep,
            ten_state=self.ten_state,
            ten_tensions=self.ten_tensions,
            tendon_target=self.tendon_target,
        )

    def _copy_targets_into(
        self, dst: torch.Tensor, n_cols: int, targets: torch.Tensor | Sequence[float], label: str
    ) -> None:
        if n_cols == 0:
            return
        if isinstance(targets, torch.Tensor) and targets.device == self.device and targets.dtype == self.dtype:
            t = targets
        else:
            t = torch.as_tensor(targets, device=self.device, dtype=self.dtype)
        if t.ndim == 1:
            if t.shape[0] != n_cols:
                raise ValueError(f'Expected {label} length {n_cols}, got {t.shape[0]}')
            dst.copy_(t[None, :].expand(self.batch, n_cols))
        elif t.ndim == 2:
            if tuple(t.shape) != (self.batch, n_cols):
                raise ValueError(f'Expected {label} shape {(self.batch, n_cols)}, got {tuple(t.shape)}')
            dst.copy_(t)
        else:
            raise ValueError(f'{label} must be 1D or 2D, got shape {tuple(t.shape)}')

    def set_act_targets(self, targets: torch.Tensor | Sequence[float]) -> None:
        """Copy actuated joint targets into ``self.act_target`` (zero sync when already a GPU tensor)."""
        self._copy_targets_into(self.act_target, self.n_act, targets, 'targets')

    def set_tendon_targets(self, targets: torch.Tensor | Sequence[float]) -> None:
        """Copy tendon actuator targets into ``self.tendon_target`` (zero sync when already a GPU tensor)."""
        self._copy_targets_into(self.tendon_target, self.n_tendons, targets, 'tendon_targets')

    def set_robot_state(
        self,
        *,
        q: torch.Tensor | Sequence[float] | None = None,
        qd: torch.Tensor | Sequence[float] | None = None,
        robot: int | str = 0,
        env_idx: int | slice | None = None,
        sync_fk: bool = True,
    ) -> None:
        """Set generalized coordinates ``q`` and/or velocities ``qd`` for a robot and optionally sync FK."""
        rsl = self._resolve_robot(robot)
        es = slice(None) if env_idx is None else env_idx
        if q is not None:
            qt = torch.as_tensor(q, device=self.device, dtype=self.dtype)
            self.q[es, rsl.q_start : rsl.q_start + rsl.q_count] = qt
            self._con_cache_cnt[es] = 0
        if qd is not None:
            qdt = torch.as_tensor(qd, device=self.device, dtype=self.dtype)
            self.qd[es, rsl.v_start : rsl.v_start + rsl.v_count] = qdt
        if sync_fk:
            self.sync_fk()

    def set_object_state(
        self,
        obj: int | str,
        *,
        pose: torch.Tensor | Sequence[float] | None = None,
        velocity: torch.Tensor | Sequence[float] | None = None,
        env_idx: int | slice | None = None,
    ) -> None:
        """Set world pose (3D pos or 7D xyzw pose) and/or 6D twist ``[vx,vy,vz,wx,wy,wz]`` of a free object."""
        oi = self.object_index(obj)
        es = slice(None) if env_idx is None else env_idx
        if pose is not None:
            pt = torch.as_tensor(pose, device=self.device, dtype=self.dtype)
            if pt.shape[-1] == 3:
                self.obj_x[es, oi, :3] = pt
            elif pt.shape[-1] == 7:
                self.obj_x[es, oi, :] = pt
            else:
                raise ValueError(f'pose last dim must be 3 or 7, got {pt.shape[-1]}')
            self._con_cache_cnt[es] = 0
        if velocity is not None:
            vt = torch.as_tensor(velocity, device=self.device, dtype=self.dtype)
            if vt.shape[-1] == 3:
                self.obj_v[es, oi, :3] = vt
            elif vt.shape[-1] == 6:
                self.obj_v[es, oi, :] = vt
            else:
                raise ValueError(f'velocity last dim must be 3 or 6, got {vt.shape[-1]}')
        if pose is not None or velocity is not None:
            self._obj_sleep_t[es, oi] = 0.0
            self._obj_asleep_buf[es, oi] = 0

    def clear_external_forces(self) -> None:
        """Zero external generalized torques and external body/object wrenches."""
        self.tau_ext.zero_()
        self.body_wrench_ext.zero_()
        self.obj_wrench_ext.zero_()

    def _resolve_robot(self, robot: int | str) -> RobotSlice:
        if isinstance(robot, int):
            return self.robot_slices[robot]
        for rsl in self.robot_slices:
            if rsl.name == robot:
                return rsl
        raise KeyError(f'Unknown robot {robot!r}; available: {[r.name for r in self.robot_slices]}')

    def body_index(self, name: str, *, robot: int | str | None = None) -> int:
        """Return global graph-body index into ``world.x`` / ``world.v`` for a robot link name."""
        slices = [self._resolve_robot(robot)] if robot is not None else self.robot_slices
        for rsl in slices:
            if name in rsl.graph_body_names:
                return rsl.graph_body_start + rsl.graph_body_names.index(name)
        raise KeyError(f'Unknown robot body {name!r}')

    def joint_index(self, name: str, *, robot: int | str | None = None) -> int:
        """Return global actuator index into ``world.act_target`` / ``world.joint_pos`` for an actuated joint."""
        slices = [self._resolve_robot(robot)] if robot is not None else self.robot_slices
        for rsl in slices:
            if name in rsl.act_names:
                return rsl.act_start + rsl.act_names.index(name)
        raise KeyError(f'Unknown actuated joint {name!r}')

    def tendon_index(self, name: str, *, robot: int | str | None = None) -> int:
        """Return global tendon index into ``world.ten_state`` / ``world.ten_tensions`` / ``world.tendon_target``."""
        slices = [self._resolve_robot(robot)] if robot is not None else self.robot_slices
        for rsl in slices:
            if name in rsl.tendon_names:
                return rsl.tendon_start + rsl.tendon_names.index(name)
        raise KeyError(f'Unknown tendon {name!r}')

    def object_index(self, obj: int | str) -> int:
        """Return free rigid object index into ``world.obj_x`` / ``world.obj_v``."""
        if isinstance(obj, int):
            if 0 <= obj < self.n_objects:
                return obj
            raise IndexError(f'object index {obj} out of range [0, {self.n_objects})')
        for o in self.scene.objects:
            if o.name == obj:
                return o.obj_idx
        raise KeyError(f'Unknown rigid object {obj!r}; available: {[o.name for o in self.scene.objects]}')

    def actuator_model(self, robot: int | str = 0) -> BrushlessActuatorModel | None:
        """Return the ``BrushlessActuatorModel`` attached to ``robot`` (or ``None`` if using built-in PD)."""
        rsl = self._resolve_robot(robot)
        return self._actuators.get(rsl.robot_idx)

    def actuator_telemetry(self, robot: int | str = 0) -> dict[str, torch.Tensor]:
        """Return live thermal/battery/current/torque telemetry from ``robot``'s ``BrushlessActuatorModel``."""
        m = self.actuator_model(robot)
        return m.telemetry() if m is not None else {}

    def constraint_violation(self) -> torch.Tensor:
        """Return max absolute bilateral equality violation ``[B]`` per environment."""
        if self.n_eq_rows == 0:
            return torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        return self.eq_violation.abs().amax(dim=-1)

    def total_linear_momentum(self) -> torch.Tensor:
        """Exact FP64 total linear momentum ``[B, 3]`` across robots, free objects & all continuum solvers."""
        p_tot = torch.zeros((self.batch, 3), device=self.device, dtype=torch.float64)
        if self.n_bodies > 0:
            q_rb = self.x[:, :, 3:7].to(dtype=torch.float64)
            com_l = self._robot_com_local.to(dtype=torch.float64)[None, :, :].expand(self.batch, -1, -1)
            com_w = quat_rotate(q_rb, com_l)
            v_rb = self.v[:, :, :3].to(dtype=torch.float64)
            w_rb = self.v[:, :, 3:6].to(dtype=torch.float64)
            v_com = v_rb + torch.linalg.cross(w_rb, com_w, dim=-1)
            p_tot.add_((self._robot_free_mass_f64[None, :, None] * v_com).sum(dim=1))
        if self.n_objects > 0:
            v_obj = self.obj_v[:, :, :3].to(dtype=torch.float64)
            p_tot.add_((self._obj_free_mass_f64[None, :, None] * v_obj).sum(dim=1))
        for sol in self.continuum_solvers:
            if hasattr(sol, 'linear_momentum'):
                p_tot.add_(sol.linear_momentum().to(dtype=torch.float64))
        return p_tot

    def check_finite(self) -> bool:
        """Return True iff zero envs failed and all multi-body, actuator & continuum tensors are finite."""
        if bool((self.failed_mask != 0).any().item()):
            return False
        for t in (self.q, self.qd, self.x, self.v, self.obj_x, self.obj_v):
            if t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
                return False
        if self.n_beam_int > 0:
            if not bool(torch.isfinite(self.beam_x[:, : self.n_beam_int, :]).all().item()):
                return False
        if self.n_tendons > 0:
            if not (
                bool(torch.isfinite(self.ten_state).all().item())
                and bool(torch.isfinite(self.ten_tensions).all().item())
            ):
                return False
        for m in self._actuators.values():
            if not (bool(torch.isfinite(m.tau_out).all().item()) and bool(torch.isfinite(m.temp).all().item())):
                return False
        for sol in self.continuum_solvers:
            if hasattr(sol, 'check_finite') and not bool(sol.check_finite()):
                return False
        return True

    def close(self) -> None:
        """Release cached CUDAGraphs."""
        self._graphs.clear()
