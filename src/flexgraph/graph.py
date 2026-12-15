"""Declarative Rigid-Flexible Graph IR (``RigidFlexGraph``), Parsers, Sparsity Analyzer, and Presets.

Represents any rigid-flexible hybrid or continuum robot as a typed bipartite multigraph:
    G = (V_rigid, E_beam, E_tendon, E_joint, C_site, G_sym)

Supports JSON/URDF/MJCF loading, automatic rigid-graph sparsity routing
(``block_diagonal_pairs`` | ``tree_chain`` | ``sparse_general``), fixed bases,
free cantilever beams (``body_b = -1``), condensed ROM subassemblies (``RomGroupSpec``),
and heterogeneous robot presets (SerpWorm, BristleWorm, TendonEndoscope, FlexSpine,
Tensegrity-6Bar, SoftOctopusArm-DER, RigidFlexGrid, TendonSoftGripper, QuadrupedFlexSpine).
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from flexgraph.math3d import compute_section_properties, mat_to_quat_np


@dataclass
class RigidBodySpec:
    name: str
    mass_kg: float
    inertia_diag: tuple[float, float, float]
    rest_pose_7d: tuple[float, float, float, float, float, float, float]
    fixed: bool = False
    collision_radius_m: float = 0.04
    inertia_mat3: tuple[float, ...] | None = None
    com_local: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rayleigh_alpha: float = 0.05
    tags: tuple[str, ...] = ()


@dataclass
class BeamEdgeSpec:
    name: str
    body_a: int
    body_b: int  # -1 indicates free cantilever endpoint
    clamp_a_7d: tuple[float, float, float, float, float, float, float]
    clamp_b_7d: tuple[float, float, float, float, float, float, float]
    n_elem: int
    node_poses_7d: list[tuple[float, float, float, float, float, float, float]]  # length = n_elem + 1
    element_lengths_m: list[float]  # length = n_elem
    section_type: str = 'rect'  # 'rect' | 'circle' | 'custom'
    width_m: float = 0.016
    thickness_m: float = 0.00022
    radius_m: float = 0.0012
    area_m2: float | None = None
    iy_m4: float | None = None
    iz_m4: float | None = None
    j_m4: float | None = None
    youngs_modulus_pa: float = 200e9
    poisson_ratio: float = 0.3
    density_kg_m3: float = 7850.0
    rayleigh_alpha: float = 0.05
    rayleigh_beta: float = 0.002
    prestress_frac: float = 0.0
    thin_shell_compat: bool = False
    enable_node_contact: bool = False
    contact_node_radius_m: float = 0.002
    formulation: str = 'corotational_euler_bernoulli'  # 'corotational_euler_bernoulli' | 'corotational_timoshenko' | 'discrete_elastic_rod'
    shear_ky: float = 5.0 / 6.0
    shear_kz: float = 5.0 / 6.0
    enable_self_contact: bool = False


@dataclass
class TendonEdgeSpec:
    name: str
    waypoints: list[tuple[int, tuple[float, float, float]]]  # [(body_idx, local_xyz), ...] length >= 2
    actuator_idx: int
    drive_mode: str = 'crank'  # 'crank' | 'legacy_wrap' | 'capstan' | 'linear'
    rest_length_m: float = 0.101
    horn_radius_m: float = 0.025
    guide_dist_m: float = 0.036
    slack_m: float = 0.0114
    stiffness_n_m: float = 8000.0
    damping_ns_m: float = 2.5
    capstan_mu_theta: float = 0.0
    torque_limit_nm: float = 2.45
    speed_limit_rad_s: float = 6.0
    deadband_rad: float = 0.0
    stick_slip_enabled: bool = False
    angle_limits: tuple[float, float] = (0.0, math.pi)
    wrap_angles: tuple[float, ...] | None = None
    solref_imp: dict[str, float] | None = None


@dataclass
class JointEdgeSpec:
    name: str
    body_a: int
    body_b: int
    joint_type: str = 'revolute'  # 'revolute'|'connector_revolute'|'prismatic'|'spherical'|'weld'|'stop_gap'|'cable_spring'
    anchor_a: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis_local: tuple[float, float, float] = (0.0, 0.0, 1.0)
    actuator_idx: int = -1  # -1 = passive constraint
    kp: float = 12.0
    kd: float = 0.25
    k_pos: float = 10000.0
    c_pos: float = 10.0
    k_align: float = 20.0
    c_align: float = 0.1
    tau_max: float = 2.45
    omega_max: float = 6.0
    tau_static_fric: float = 0.0
    stop_gap_m: float = 0.075
    k_stop: float = 50000.0
    implicit_coupling: bool = False
    anchor_b: tuple[float, float, float] = (0.0, 0.0, 0.0)
    deadband: float = 0.0
    limits: tuple[float, float] | None = None
    rel_pose_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    compression_allowed: bool = False
    solref_imp: dict[str, float] | None = None


@dataclass
class ContactSiteSpec:
    name: str
    owner_body: int  # rigid body index (or beam interior owner when attachment_kind='beam_interior')
    local_pos: tuple[float, float, float]
    contact_mode: str = 'ratchet_wheel'  # 'ratchet_wheel' | 'anisotropic_scale' | 'isotropic_pad'
    radius_m: float = 0.018
    patch_radius_m: float = 0.0
    mu_fwd: float = 0.80
    mu_rev: float = 0.80
    mu_lat: float = 0.80
    rolling: float = 0.06
    wheel_mass_kg: float = 0.0179
    backlash_rad: float = 0.0
    static_mu_ratio: float = 1.0
    pivot_mu: float = 0.65
    axle_local: tuple[float, float, float] = (0.0, 1.0, 0.0)
    fwd_local: tuple[float, float, float] = (1.0, 0.0, 0.0)
    clutch_drag_nm: float = 0.0
    sdf_only: bool = False
    material_profile_id: int = 0
    local_frame_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    attachment_kind: str = 'rigid_body'  # 'rigid_body' | 'beam_interior'
    beam_idx: int = -1
    node_local_idx: int = 0
    solref_imp: dict[str, float] | None = None


@dataclass
class ActuatorMeta:
    name: str
    act_type: str  # 'tendon' | 'joint'
    segment_norm: float  # normalized position along body [0, 1]
    side: float  # -1 right, 0 center, +1 left (or radial tag)
    min_cmd: float
    max_cmd: float
    anchor_local: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis_local: tuple[float, float, float] = (0.0, 0.0, 1.0)
    body_id: int = -1
    dof_role: str = 'position'


@dataclass
class SymmetryGroupSpec:
    name: str
    act_perms: list[list[int]]
    act_signs: list[list[float]]
    est_perms: list[list[int]] = field(default_factory=list)
    est_signs: list[list[float]] = field(default_factory=list)
    obs_perms: list[list[int]] = field(default_factory=list)
    obs_signs: list[list[float]] = field(default_factory=list)
    glob_rot_mats: list[list[list[float]]] = field(default_factory=list)
    glob_signs: list[list[float]] = field(default_factory=list)

    @property
    def order(self) -> int:
        return len(self.act_perms)


@dataclass
class DiffParamSpec:
    name: str
    kind: str
    target_ids: tuple[int, ...] = ()
    bounds: tuple[float, float] | None = None
    scale: float = 1.0


@dataclass
class RomGroupSpec:
    """Declarative static-condensation ROM bundle specification over a parallel 2-body beam group."""

    name: str
    body_a: int
    body_b: int
    beam_indices: tuple[int, ...]
    order: str = 'poly3_nl'  # 'linear_k0' | 'poly3_nl'
    contact_sample_uv: tuple[float, ...] = (0.25, 0.5, 0.75)
    bow_radius_m: float = 0.002
    symmetry: str = 'none'
    fit_samples: int = 32
    enabled: bool = True
    boundary_body_ids: tuple[int, ...] = ()


@dataclass
class MeshColliderSpec:
    name: str
    body_id: int
    geom_type: str = 'sphere'  # 'sphere' | 'capsule' | 'cylinder' | 'box' | 'trimesh'
    dims: tuple[float, ...] = (0.02,)
    local_pose_7d: tuple[float, float, float, float, float, float, float] = (
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0
    )


@dataclass
class SparsityAnalysis:
    n_bodies: int
    n_free_bodies: int
    n_fixed_bodies: int
    n_beams: int
    n_beam_interior_nodes: int
    n_cantilever_beams: int
    total_dofs: int
    components: list[list[int]]
    is_acyclic: bool
    recommended_route: str  # 'block_diagonal_pairs' | 'tree_chain' | 'sparse_general'
    beam_elem_buckets: dict[int, list[int]]


@dataclass
class RigidFlexGraph:
    name: str
    bodies: list[RigidBodySpec]
    beams: list[BeamEdgeSpec]
    tendons: list[TendonEdgeSpec] = field(default_factory=list)
    joints: list[JointEdgeSpec] = field(default_factory=list)
    contact_sites: list[ContactSiteSpec] = field(default_factory=list)
    actuators: list[ActuatorMeta] = field(default_factory=list)
    symmetry: SymmetryGroupSpec | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    diff_params: list[DiffParamSpec] = field(default_factory=list)
    rom_groups: list[RomGroupSpec] = field(default_factory=list)
    mesh_colliders: list[MeshColliderSpec] = field(default_factory=list)

    def analyze_sparsity(self) -> SparsityAnalysis:
        """Analyze bipartite rigid coupling graph G_R and determine optimal Schur routing."""
        n_b = len(self.bodies)
        adj: list[set[int]] = [set() for _ in range(n_b)]
        edge_set: set[tuple[int, int]] = set()
        buckets: dict[int, list[int]] = {}
        n_cant = 0
        n_int = 0

        for sid, b in enumerate(self.beams):
            buckets.setdefault(int(b.n_elem), []).append(sid)
            n_int += int(b.n_elem) - 1 if b.body_b >= 0 else int(b.n_elem)
            if b.body_b < 0:
                n_cant += 1
            else:
                u, v = int(b.body_a), int(b.body_b)
                if u != v and (not self.bodies[u].fixed) and (not self.bodies[v].fixed):
                    adj[u].add(v)
                    adj[v].add(u)
                    edge_set.add((min(u, v), max(u, v)))

        for jt in self.joints:
            if jt.implicit_coupling:
                u, v = int(jt.body_a), int(jt.body_b)
                if u != v and (not self.bodies[u].fixed) and (not self.bodies[v].fixed):
                    adj[u].add(v)
                    adj[v].add(u)
                    edge_set.add((min(u, v), max(u, v)))

        visited = [False] * n_b
        components: list[list[int]] = []
        free_bodies = [i for i, bd in enumerate(self.bodies) if not bd.fixed]
        for i in free_bodies:
            if visited[i]:
                continue
            comp = []
            q = deque([i])
            visited[i] = True
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nxt in sorted(adj[cur]):
                    if not visited[nxt]:
                        visited[nxt] = True
                        q.append(nxt)
            components.append(sorted(comp))

        # A simple undirected graph with V vertices, E edges, C components is a forest iff E == V - C
        is_acyclic = len(edge_set) == (len(free_bodies) - len(components))
        all_pairs = bool(components) and all(len(c) == 2 and c[1] == c[0] + 1 for c in components)
        if all_pairs and n_cant == 0 and len(free_bodies) == n_b:
            route = 'block_diagonal_pairs'
        elif is_acyclic:
            route = 'tree_chain'
        else:
            route = 'sparse_general'

        return SparsityAnalysis(
            n_bodies=n_b,
            n_free_bodies=len(free_bodies),
            n_fixed_bodies=n_b - len(free_bodies),
            n_beams=len(self.beams),
            n_beam_interior_nodes=n_int,
            n_cantilever_beams=n_cant,
            total_dofs=6 * (len(free_bodies) + n_int),
            components=components,
            is_acyclic=is_acyclic,
            recommended_route=route,
            beam_elem_buckets=buckets,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'RigidFlexGraph':
        sym_raw = d.get('symmetry')
        sym = SymmetryGroupSpec(**sym_raw) if sym_raw else None
        return cls(
            name=d['name'],
            bodies=[
                RigidBodySpec(
                    **{
                        **x,
                        'inertia_diag': tuple(x['inertia_diag']),
                        'rest_pose_7d': tuple(x['rest_pose_7d']),
                        'inertia_mat3': tuple(x['inertia_mat3']) if x.get('inertia_mat3') is not None else None,
                        'com_local': tuple(x.get('com_local', (0.0, 0.0, 0.0))),
                        'tags': tuple(x.get('tags', ())),
                    }
                )
                for x in d['bodies']
            ],
            beams=[
                BeamEdgeSpec(
                    **{
                        **x,
                        'clamp_a_7d': tuple(x['clamp_a_7d']),
                        'clamp_b_7d': tuple(x['clamp_b_7d']),
                        'node_poses_7d': [tuple(p) for p in x['node_poses_7d']],
                        'element_lengths_m': list(x['element_lengths_m']),
                    }
                )
                for x in d['beams']
            ],
            tendons=[
                TendonEdgeSpec(
                    **{
                        **x,
                        'waypoints': [(int(w[0]), tuple(w[1])) for w in x['waypoints']],
                        'angle_limits': tuple(x.get('angle_limits', (0.0, math.pi))),
                        'wrap_angles': tuple(x['wrap_angles']) if x.get('wrap_angles') is not None else None,
                    }
                )
                for x in d.get('tendons', [])
            ],
            joints=[
                JointEdgeSpec(
                    **{
                        **x,
                        'anchor_a': tuple(x.get('anchor_a', (0.0, 0.0, 0.0))),
                        'axis_local': tuple(x.get('axis_local', (0.0, 0.0, 1.0))),
                        'anchor_b': tuple(x.get('anchor_b', (0.0, 0.0, 0.0))),
                        'limits': tuple(x['limits']) if x.get('limits') is not None else None,
                        'rel_pose_quat': tuple(x.get('rel_pose_quat', (0.0, 0.0, 0.0, 1.0))),
                    }
                )
                for x in d.get('joints', [])
            ],
            contact_sites=[
                ContactSiteSpec(
                    **{
                        **x,
                        'local_pos': tuple(x['local_pos']),
                        'axle_local': tuple(x.get('axle_local', (0.0, 1.0, 0.0))),
                        'fwd_local': tuple(x.get('fwd_local', (1.0, 0.0, 0.0))),
                        'local_frame_quat': tuple(x.get('local_frame_quat', (0.0, 0.0, 0.0, 1.0))),
                    }
                )
                for x in d.get('contact_sites', [])
            ],
            actuators=[
                ActuatorMeta(
                    **{
                        **x,
                        'anchor_local': tuple(x.get('anchor_local', (0.0, 0.0, 0.0))),
                        'axis_local': tuple(x.get('axis_local', (0.0, 0.0, 1.0))),
                    }
                )
                for x in d.get('actuators', [])
            ],
            symmetry=sym,
            metadata=dict(d.get('metadata', {})),
            gravity=tuple(d.get('gravity', (0.0, 0.0, -9.81))),
            diff_params=[
                DiffParamSpec(
                    **{
                        **x,
                        'target_ids': tuple(x.get('target_ids', ())),
                        'bounds': tuple(x['bounds']) if x.get('bounds') is not None else None,
                    }
                )
                for x in d.get('diff_params', [])
            ],
            rom_groups=[
                RomGroupSpec(
                    **{
                        **x,
                        'beam_indices': tuple(x['beam_indices']),
                        'contact_sample_uv': tuple(x.get('contact_sample_uv', (0.25, 0.5, 0.75))),
                        'boundary_body_ids': tuple(x.get('boundary_body_ids', ())),
                    }
                )
                for x in d.get('rom_groups', [])
            ],
            mesh_colliders=[
                MeshColliderSpec(
                    **{
                        **x,
                        'dims': tuple(x.get('dims', (0.02,))),
                        'local_pose_7d': tuple(x.get('local_pose_7d', (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))),
                    }
                )
                for x in d.get('mesh_colliders', [])
            ],
        )

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding='utf-8')
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> 'RigidFlexGraph':
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))

    @classmethod
    def from_urdf(cls, xml_or_path: str | Path, **kwargs: Any) -> 'RigidFlexGraph':
        """Parse standard ROS URDF or URDF-Flex XML (string or file path) into a ``RigidFlexGraph``."""
        return load_graph_from_urdf(xml_or_path, **kwargs)

    @classmethod
    def from_mjcf(cls, xml_or_path: str | Path, **kwargs: Any) -> 'RigidFlexGraph':
        """Parse MuJoCo MJCF XML subset (string or file path) into a ``RigidFlexGraph``."""
        return load_graph_from_mjcf(xml_or_path, **kwargs)


# ---------------------------------------------------------------------------
# Symmetry Group Generators (Z2, Z2xZ2, C3, C4, D4)
# ---------------------------------------------------------------------------
def _rot3_x(angle: float) -> list[list[float]]:
    c, s = math.cos(angle), math.sin(angle)
    return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]


def _rot3_z(angle: float) -> list[list[float]]:
    c, s = math.cos(angle), math.sin(angle)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def make_z2_bilateral_symmetry(n_segments: int) -> SymmetryGroupSpec:
    """Left-right reflection Z2 for N-segment modular snake-worm (2N tendons + (N-1) yaw)."""
    n_t = 2 * n_segments
    n_y = max(0, n_segments - 1)
    n_a = n_t + n_y
    id_p = list(range(n_a))
    id_s = [1.0] * n_a
    ref_p = []
    ref_s = []
    for seg in range(n_segments):
        ref_p.extend([2 * seg + 1, 2 * seg])
        ref_s.extend([1.0, 1.0])
    for j in range(n_y):
        ref_p.append(n_t + j)
        ref_s.append(-1.0)
    est_id_p = list(range(7))
    est_id_s = [1.0] * 7
    est_ref_s = [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0]
    r_id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    r_lr = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
    return SymmetryGroupSpec(
        name=f'Z2_bilateral_N{n_segments}',
        act_perms=[id_p, ref_p],
        act_signs=[id_s, ref_s],
        est_perms=[est_id_p, est_id_p],
        est_signs=[est_id_s, est_ref_s],
        glob_rot_mats=[r_id, r_lr],
        glob_signs=[[1.0] * 9, [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0]],
    )


def make_d4_radial_symmetry(n_actuators: int = 4, *, axis: str = 'x') -> SymmetryGroupSpec:
    """Dihedral D4 symmetry (8 elements: 4 rotations x 2 reflections) for 4-tendon radial continuum arm."""
    if n_actuators != 4:
        raise ValueError('D4 radial symmetry expects 4 actuators [+Y, +Z, -Y, -Z]')
    perms = [
        [0, 1, 2, 3],  # e
        [1, 2, 3, 0],  # r90
        [2, 3, 0, 1],  # r180
        [3, 0, 1, 2],  # r270
        [2, 1, 0, 3],  # reflect Y
        [0, 3, 2, 1],  # reflect Z
        [1, 0, 3, 2],  # reflect Y=Z
        [3, 2, 1, 0],  # reflect Y=-Z
    ]
    signs = [[1.0, 1.0, 1.0, 1.0] for _ in perms]
    if axis == 'x':
        # index_select pull-back P_1=[1,2,3,0] maps +Z -> +Y, so contravariant space op is R_x(-pi/2)
        rot_fn = _rot3_x
        mats = [
            rot_fn(0.0),
            rot_fn(-0.5 * math.pi),
            rot_fn(-math.pi),
            rot_fn(-1.5 * math.pi),
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],   # reflect Y
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],   # reflect Z
            [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],    # reflect Y=Z
            [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]],  # reflect Y=-Z
        ]
    else:
        rot_fn = _rot3_z
        mats = [
            rot_fn(0.0),
            rot_fn(-0.5 * math.pi),
            rot_fn(-math.pi),
            rot_fn(-1.5 * math.pi),
            [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        ]
    return SymmetryGroupSpec(name='D4_radial_4tendon', act_perms=perms, act_signs=signs, glob_rot_mats=mats)


def make_c3_radial_symmetry(n_fingers: int = 3, *, leading_invariant: int = 0) -> SymmetryGroupSpec:
    """Cyclic C_n radial symmetry around +Z (e.g. 3-finger gripper with optional invariant wrist lift)."""
    perms = []
    signs = []
    mats = []
    tot = leading_invariant + n_fingers
    for k in range(n_fingers):
        p = list(range(leading_invariant)) + [leading_invariant + ((i + k) % n_fingers) for i in range(n_fingers)]
        perms.append(p)
        signs.append([1.0] * tot)
        mats.append(_rot3_z(-2.0 * math.pi * k / float(n_fingers)))
    return SymmetryGroupSpec(
        name=f'C{n_fingers}_radial_lift{leading_invariant}',
        act_perms=perms,
        act_signs=signs,
        glob_rot_mats=mats,
    )


def make_z2xz2_bidirectional_symmetry(n_segments: int) -> SymmetryGroupSpec:
    """Klein four-group Z2 x Z2 (4 elements: identity, L-R mirror, F-B reverse, both) for reversible worms."""
    n_t = 2 * n_segments
    n_y = max(0, n_segments - 1)
    n_a = n_t + n_y
    g_id = (list(range(n_a)), [1.0] * n_a)
    p_lr = [2 * s + (1 - k) for s in range(n_segments) for k in range(2)] + [n_t + j for j in range(n_y)]
    s_lr = [1.0] * n_t + [-1.0] * n_y
    p_fb = [2 * (n_segments - 1 - s) + (1 - k) for s in range(n_segments) for k in range(2)] + [
        n_t + (n_y - 1 - j) for j in range(n_y)
    ]
    s_fb = [1.0] * n_t + [1.0] * n_y
    p_both = [p_lr[i] for i in p_fb]
    s_both = [s_lr[p_fb[i]] * s_fb[i] for i in range(n_a)]
    mats = [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ]
    return SymmetryGroupSpec(
        name=f'Z2xZ2_bidirectional_N{n_segments}',
        act_perms=[g_id[0], p_lr, p_fb, p_both],
        act_signs=[g_id[1], s_lr, s_fb, s_both],
        glob_rot_mats=mats,
    )


# ---------------------------------------------------------------------------
# Archetype 1: Exact 1:1 SerpWorm-N Builder (Parity-Exact with serpworm.GPUCore)
# ---------------------------------------------------------------------------
def build_serpworm_graph(
    n_segments: int = 5,
    elements_per_strip: int = 16,
    hardware: Any = None,
    parameters_path: Path | None = None,
) -> RigidFlexGraph:
    """Build exact RigidFlexGraph for N-segment pre-curved steel-strip SerpWorm (N >= 1).

    Matches ``serpworm.physics.topology.build_topology`` & ``GPUCore`` geometry, inertia,
    tendon anchors/guides, connector arms, and wheel mounts bit-for-bit.
    """
    from serpworm.paths import INPUTS_DIR
    from serpworm.physics.topology import WHEEL_DROP_M, WHEEL_HOLES_M, WHEEL_RADIUS_M, build_topology

    p_path = parameters_path or (INPUTS_DIR / 'parameters.json')
    params = json.loads(Path(p_path).read_text(encoding='utf-8'))
    if hardware is not None:
        if getattr(hardware, 'strip_width_m', None) is not None:
            params['strip_width_m'] = float(hardware.strip_width_m)
        if getattr(hardware, 'strip_thickness_m', None) is not None:
            params['strip_thickness_m'] = float(hardware.strip_thickness_m)
        if getattr(hardware, 'stress_free_bow_m', None) is not None:
            params['stress_free_bow_m'] = float(hardware.strip_free_bow_m if hasattr(hardware, 'strip_free_bow_m') else hardware.stress_free_bow_m)

    raw = build_topology(count=n_segments, elements_per_strip=elements_per_strip, parameters=params)
    rest = raw['rest']
    strip_nodes = raw['strip_nodes']
    transforms = raw['transforms']
    lengths = raw['lengths'].reshape(8 * n_segments, elements_per_strip)
    anchors = raw['anchors'].copy()
    guides = raw['guides'].copy()
    wheel_mounts = raw['wheel_mounts']

    # Hardware overrides (exact match to GPUCore.__init__)
    plate_masses_cfg = getattr(hardware, 'plate_masses_kg', None) if hardware is not None else None
    if plate_masses_cfg is not None and len(plate_masses_cfg) >= 2 * n_segments:
        plate_masses = [float(plate_masses_cfg[i]) for i in range(2 * n_segments)]
    else:
        plate_masses = [0.28] * (2 * n_segments)

    w_mu = float(getattr(hardware, 'wheel_mu', 0.8)) if hardware is not None else 0.8
    w_roll = float(getattr(hardware, 'wheel_rolling', 0.06)) if hardware is not None else 0.06
    w_mass = float(getattr(hardware, 'wheel_mass_kg', 0.009)) if hardware is not None else 0.009
    w_mu_lat = w_mu * (float(getattr(hardware, 'wheel_mu_lat_ratio', 1.0)) if hardware is not None else 1.0)
    w_patch_r = float(getattr(hardware, 'wheel_patch_radius_m', 0.0)) if hardware is not None else 0.0
    w_piv_mu = float(getattr(hardware, 'wheel_pivot_mu', 0.65)) if hardware is not None else 0.65
    w_backlash = float(getattr(hardware, 'ratchet_backlash_rad', 0.0)) if hardware is not None else 0.0
    w_stat_r = float(getattr(hardware, 'wheel_static_mu_ratio', 1.0)) if hardware is not None else 1.0
    w_clutch = float(getattr(hardware, 'wheel_clutch_drag_nm', 0.0)) if hardware is not None else 0.0

    r_alpha = float(getattr(hardware, 'rayleigh_alpha', 0.05)) if hardware is not None else 0.05
    r_beta = float(getattr(hardware, 'rayleigh_beta', 0.002)) if hardware is not None else 0.002
    thin_shell = bool(getattr(hardware, 'strip_thin_shell_compat', False)) if hardware is not None else False
    prestress = float(getattr(hardware, 'strip_prestress_frac', 0.0)) if hardware is not None else 0.0
    strip_con = bool(getattr(hardware, 'strip_node_contact', False)) if hardware is not None else False

    crank_mode = 'crank' if (hardware is not None and getattr(hardware, 'tendon_model', 'legacy_wrap') == 'crank_calibrated') else 'legacy_wrap'
    horn_r = float(getattr(hardware, 'tendon_horn_radius_m', 0.0235)) if hardware is not None else 0.0235
    guide_d = float(getattr(hardware, 'tendon_guide_dist_m', 0.035)) if hardware is not None else 0.035
    slack = float(getattr(hardware, 'tendon_slack_m', 0.0)) if hardware is not None else 0.0
    t_k = float(getattr(hardware, 'tendon_stiffness_n_m', 2000.0)) if hardware is not None else 2000.0
    t_c = float(getattr(hardware, 'tendon_damping_ns_m', 0.5)) if hardware is not None else 0.5
    t_y = float(getattr(hardware, 'tendon_y_m', 0.0285)) if hardware is not None else 0.0285
    cap_mt = float(getattr(hardware, 'tendon_capstan_mu_theta', 0.0)) if hardware is not None else 0.0
    sv_tlim = float(getattr(hardware, 'servo_torque_limit_nm', 0.5)) if hardware is not None else 0.5
    sv_slim = float(getattr(hardware, 'servo_speed_limit_rad_s', 2.0)) if hardware is not None else 2.0
    sv_db = float(getattr(hardware, 'servo_deadband_rad', 0.0)) if hardware is not None else 0.0
    stop_gap = float(getattr(hardware, 'plate_stop_gap_m', 0.075)) if hardware is not None else 0.075

    y_kp = float(getattr(hardware, 'yaw_kp_nm_rad', 2.0)) if hardware is not None else 2.0
    y_kd = float(getattr(hardware, 'yaw_kd_nms_rad', 0.03)) if hardware is not None else 0.03
    y_tlim = float(getattr(hardware, 'yaw_torque_limit_nm', 0.5)) if hardware is not None else 0.5
    y_slim = float(getattr(hardware, 'yaw_speed_limit_rad_s', -1.0)) if hardware is not None else -1.0
    y_sf = float(getattr(hardware, 'yaw_static_friction_nm', 0.0)) if hardware is not None else 0.0

    if abs(t_y - 0.0285) > 1e-9:
        anchors[:, 1] = np.array([t_y, t_y, -t_y, -t_y], dtype=np.float64)
        guides[:, 1] = anchors[:, 1]

    bodies: list[RigidBodySpec] = []
    base_inert = np.array([0.0016, 0.0009, 0.0009], dtype=np.float64) * 0.28
    for p in range(2 * n_segments):
        m_kg = plate_masses[p]
        inert = tuple((base_inert * (m_kg / 0.28)).tolist())
        bodies.append(
            RigidBodySpec(
                name=f'plate_{p}',
                mass_kg=m_kg,
                inertia_diag=inert,
                rest_pose_7d=tuple(rest[p].tolist()),
                fixed=False,
                collision_radius_m=0.055,
            )
        )

    beams: list[BeamEdgeSpec] = []
    for sid in range(8 * n_segments):
        seg = sid // 8
        nds = strip_nodes[sid]
        poses_7d = [tuple(rest[int(nid)].tolist()) for nid in nds]
        beams.append(
            BeamEdgeSpec(
                name=f'seg{seg}_strip{sid % 8}',
                body_a=2 * seg,
                body_b=2 * seg + 1,
                clamp_a_7d=tuple(transforms[sid, 0, 0].tolist()),
                clamp_b_7d=tuple(transforms[sid, -1, 1].tolist()),
                n_elem=elements_per_strip,
                node_poses_7d=poses_7d,
                element_lengths_m=lengths[sid].tolist(),
                section_type='rect',
                width_m=float(params['strip_width_m']),
                thickness_m=float(params['strip_thickness_m']),
                youngs_modulus_pa=float(params['youngs_modulus_pa']),
                poisson_ratio=float(params['poisson_ratio']),
                density_kg_m3=float(params['steel_density_kg_m3']),
                rayleigh_alpha=r_alpha,
                rayleigh_beta=r_beta,
                prestress_frac=prestress,
                thin_shell_compat=thin_shell,
                enable_node_contact=strip_con,
                contact_node_radius_m=0.002,
            )
        )

    tendons: list[TendonEdgeSpec] = []
    actuators: list[ActuatorMeta] = []
    for seg in range(n_segments):
        seg_norm = seg / max(n_segments - 1, 1)
        for side_i, side_lbl in enumerate(('left', 'right')):
            act_id = 2 * seg + side_i
            actuators.append(
                ActuatorMeta(
                    name=f'seg{seg}_tendon_{side_lbl}',
                    act_type='tendon',
                    segment_norm=seg_norm,
                    side=+1.0 if side_i == 0 else -1.0,
                    min_cmd=0.0,
                    max_cmd=math.pi,
                    anchor_local=tuple(anchors[2 * side_i].tolist()),
                    axis_local=(0.0, +1.0 if side_i == 0 else -1.0, 0.0),
                    body_id=2 * seg,
                )
            )
            for k_pair in range(2):
                k = 2 * side_i + k_pair
                tendons.append(
                    TendonEdgeSpec(
                        name=f'seg{seg}_tendon_{side_lbl}_{k_pair}',
                        waypoints=[(2 * seg, tuple(anchors[k].tolist())), (2 * seg + 1, tuple(guides[k].tolist()))],
                        actuator_idx=act_id,
                        drive_mode=crank_mode,
                        rest_length_m=0.101,
                        horn_radius_m=horn_r,
                        guide_dist_m=guide_d,
                        slack_m=slack,
                        stiffness_n_m=t_k,
                        damping_ns_m=t_c,
                        capstan_mu_theta=cap_mt,
                        torque_limit_nm=sv_tlim,
                        speed_limit_rad_s=sv_slim,
                        deadband_rad=sv_db,
                    )
                )

    joints: list[JointEdgeSpec] = []
    for seg in range(n_segments):
        joints.append(
            JointEdgeSpec(
                name=f'seg{seg}_stop_gap',
                body_a=2 * seg,
                body_b=2 * seg + 1,
                joint_type='stop_gap',
                stop_gap_m=stop_gap,
                k_stop=50000.0,
            )
        )
    for j in range(max(0, n_segments - 1)):
        act_id = 2 * n_segments + j
        actuators.append(
            ActuatorMeta(
                name=f'yaw_{j}',
                act_type='joint',
                segment_norm=(j + 0.5) / max(n_segments - 1, 1),
                side=0.0,
                min_cmd=-0.75,
                max_cmd=+0.75,
                anchor_local=(-0.058, 0.0, -0.0010452742534),
                axis_local=(0.0, 0.0, 1.0),
                body_id=2 * j + 1,
            )
        )
        joints.append(
            JointEdgeSpec(
                name=f'inter_seg_yaw_{j}',
                body_a=2 * j + 1,
                body_b=2 * j + 2,
                joint_type='connector_revolute',
                anchor_a=(-0.058, 0.0, -0.0010452742534),
                axis_local=(0.0, 0.0, 1.0),
                actuator_idx=act_id,
                kp=y_kp,
                kd=y_kd,
                k_pos=10000.0,
                c_pos=10.0,
                k_align=20.0,
                c_align=0.1,
                tau_max=y_tlim,
                omega_max=y_slim,
                tau_static_fric=y_sf,
            )
        )

    contact_sites: list[ContactSiteSpec] = []
    for p in range(2 * n_segments):
        for s in range(2):
            pos = tuple(wheel_mounts[p % 2, s].tolist())
            contact_sites.append(
                ContactSiteSpec(
                    name=f'plate_{p}_wheel_{s}',
                    owner_body=p,
                    local_pos=pos,
                    contact_mode='ratchet_wheel',
                    radius_m=float(WHEEL_RADIUS_M),
                    patch_radius_m=w_patch_r,
                    mu_fwd=w_mu,
                    mu_rev=w_mu,
                    mu_lat=w_mu_lat,
                    rolling=w_roll,
                    wheel_mass_kg=w_mass,
                    backlash_rad=w_backlash,
                    static_mu_ratio=w_stat_r,
                    pivot_mu=w_piv_mu,
                    clutch_drag_nm=w_clutch,
                )
            )

    return RigidFlexGraph(
        name=f'serpworm_N{n_segments}',
        bodies=bodies,
        beams=beams,
        tendons=tendons,
        joints=joints,
        contact_sites=contact_sites,
        actuators=actuators,
        symmetry=make_z2_bilateral_symmetry(n_segments),
        metadata={'archetype': 'serpworm', 'n_segments': n_segments, 'elements_per_strip': elements_per_strip},
    )


# ---------------------------------------------------------------------------
# Archetype 2: Wheelless Anisotropic-Scale / Bristle Earthworm-Snake Crawler
# ---------------------------------------------------------------------------
def build_bristle_worm_graph(
    n_segments: int = 5,
    elements_per_strip: int = 10,
    mu_fwd: float = 0.14,
    mu_rev: float = 0.88,
    mu_lat: float = 0.92,
) -> RigidFlexGraph:
    """Wheelless limbless crawler replacing passive wheels with anisotropic ventral scales / bristles."""
    g = build_serpworm_graph(n_segments=n_segments, elements_per_strip=elements_per_strip)
    g.name = f'bristle_worm_N{n_segments}'
    g.symmetry = make_z2xz2_bidirectional_symmetry(n_segments)
    new_sites: list[ContactSiteSpec] = []
    for idx, site in enumerate(g.contact_sites):
        new_sites.append(
            ContactSiteSpec(
                name=f'scale_pad_{idx}',
                owner_body=site.owner_body,
                local_pos=(site.local_pos[0], site.local_pos[1], site.local_pos[2] - 0.008),
                contact_mode='anisotropic_scale',
                radius_m=0.010,
                patch_radius_m=0.014,
                mu_fwd=mu_fwd,
                mu_rev=mu_rev,
                mu_lat=mu_lat,
                rolling=0.0,
                wheel_mass_kg=0.0,
                backlash_rad=0.0,
                static_mu_ratio=1.15,
                pivot_mu=0.50,
                # Robot crawls along -X (matching SerpWorm wheel fwd = cross(+Z, +Y) = -X and HeightFieldSDF arc_s = -x)
                fwd_local=(-1.0, 0.0, 0.0),
            )
        )
    g.contact_sites = new_sites
    g.metadata['archetype'] = 'bristle_worm'
    return g


# ---------------------------------------------------------------------------
# Archetype 3: Fixed-Base 3D 4-Tendon Continuum Surgical Endoscope / Arm
# ---------------------------------------------------------------------------
def build_tendon_endoscope_graph(
    n_sections: int = 4,
    elements_per_section: int = 8,
    section_length_m: float = 0.060,
    disc_radius_m: float = 0.012,
    backbone_radius_m: float = 0.0014,
    free_cantilever_tip: bool = False,
) -> RigidFlexGraph:
    """3D fixed-base tendon-driven continuum manipulator / endoscope with nitinol rod & 4 routing tendons."""
    bodies: list[RigidBodySpec] = []
    n_discs = n_sections if free_cantilever_tip else (n_sections + 1)
    for i in range(n_discs):
        x_pos = i * section_length_m
        m_disc = 0.012 if i > 0 else 0.100
        I_disc = 0.5 * m_disc * disc_radius_m**2
        bodies.append(
            RigidBodySpec(
                name='base_fixed' if i == 0 else f'spacer_disc_{i}',
                mass_kg=m_disc,
                inertia_diag=(I_disc, 0.5 * I_disc, 0.5 * I_disc),
                rest_pose_7d=(x_pos, 0.0, 0.12, 0.0, 0.0, 0.0, 1.0),
                fixed=(i == 0),
                collision_radius_m=disc_radius_m,
            )
        )

    beams: list[BeamEdgeSpec] = []
    for s in range(n_sections):
        x0 = s * section_length_m
        x1 = (s + 1) * section_length_m
        us = np.linspace(0.0, 1.0, elements_per_section + 1)
        poses = [(float(x0 + u * (x1 - x0)), 0.0, 0.12, 0.0, 0.0, 0.0, 1.0) for u in us]
        lens = [section_length_m / elements_per_section] * elements_per_section
        is_cant = free_cantilever_tip and (s == n_sections - 1)
        beams.append(
            BeamEdgeSpec(
                name=f'nitinol_backbone_{s}',
                body_a=s,
                body_b=-1 if is_cant else (s + 1),
                clamp_a_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
                clamp_b_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
                n_elem=elements_per_section,
                node_poses_7d=poses,
                element_lengths_m=lens,
                section_type='circle',
                radius_m=backbone_radius_m,
                youngs_modulus_pa=65e9,  # Nitinol superelastic modulus
                poisson_ratio=0.33,
                density_kg_m3=6450.0,
                rayleigh_alpha=0.10,
                rayleigh_beta=0.001,
                enable_node_contact=True,
                contact_node_radius_m=disc_radius_m * 0.5,
            )
        )

    # 4 full-length multi-waypoint routing tendons (+Y, +Z, -Y, -Z) with D4 symmetry
    tendon_offsets = [
        ('t_pos_y', (0.0, +0.009, 0.0), +1.0, (0.0, +1.0, 0.0)),
        ('t_pos_z', (0.0, 0.0, +0.009), +0.5, (0.0, 0.0, +1.0)),
        ('t_neg_y', (0.0, -0.009, 0.0), -1.0, (0.0, -1.0, 0.0)),
        ('t_neg_z', (0.0, 0.0, -0.009), -0.5, (0.0, 0.0, -1.0)),
    ]
    tendons: list[TendonEdgeSpec] = []
    actuators: list[ActuatorMeta] = []
    total_len = (n_discs - 1) * section_length_m
    for idx, (tname, off, side_v, ax_v) in enumerate(tendon_offsets):
        actuators.append(
            ActuatorMeta(
                name=tname,
                act_type='tendon',
                segment_norm=1.0,
                side=side_v,
                min_cmd=0.0,
                max_cmd=0.025,
                anchor_local=off,
                axis_local=ax_v,
                body_id=0,
            )
        )
        tendons.append(
            TendonEdgeSpec(
                name=tname,
                waypoints=[(b_i, off) for b_i in range(n_discs)],
                actuator_idx=idx,
                drive_mode='linear',
                rest_length_m=total_len,
                slack_m=0.0,
                stiffness_n_m=3000.0,
                damping_ns_m=1.2,
                capstan_mu_theta=0.12,
                torque_limit_nm=2.0,
                speed_limit_rad_s=0.15,
            )
        )

    contact_sites = [
        ContactSiteSpec(
            name=f'disc_{i}_rim',
            owner_body=i,
            local_pos=(0.0, 0.0, 0.0),
            contact_mode='isotropic_pad',
            radius_m=disc_radius_m,
            patch_radius_m=0.004,
            mu_fwd=0.22,
            mu_rev=0.22,
            mu_lat=0.22,
            pivot_mu=0.25,
        )
        for i in range(1, n_discs)
    ]

    return RigidFlexGraph(
        name=f'tendon_endoscope_3d_S{n_sections}',
        bodies=bodies,
        beams=beams,
        tendons=tendons,
        joints=[],
        contact_sites=contact_sites,
        actuators=actuators,
        symmetry=make_d4_radial_symmetry(4),
        metadata={'archetype': 'tendon_endoscope_3d', 'n_sections': n_sections},
    )


# ---------------------------------------------------------------------------
# Archetype 4: Compliant-Spine Multi-Segment Articulated Crawler (Leaf-Spring Spine + Legs)
# ---------------------------------------------------------------------------
def build_flexspine_crawler_graph(
    n_segments: int = 3,
    elements_per_spine: int = 8,
    seg_pitch_m: float = 0.14,
) -> RigidFlexGraph:
    """Rigid torso segments joined by dual parallel steel leaf-spring spine beams + revolute leg feet."""
    bodies: list[RigidBodySpec] = []
    contact_sites: list[ContactSiteSpec] = []
    joints: list[JointEdgeSpec] = []
    actuators: list[ActuatorMeta] = []

    z_body = 0.075
    for s in range(n_segments):
        x_s = -s * seg_pitch_m
        b_idx = len(bodies)
        bodies.append(
            RigidBodySpec(
                name=f'torso_{s}',
                mass_kg=0.35,
                inertia_diag=(0.0005, 0.0006, 0.0008),
                rest_pose_7d=(x_s, 0.0, z_body, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.04,
            )
        )
        # Left & right rigid leg links attached via revolute hip joints
        for side_i, y_sgn in enumerate((+1.0, -1.0)):
            leg_idx = len(bodies)
            bodies.append(
                RigidBodySpec(
                    name=f'torso_{s}_leg_{"L" if side_i == 0 else "R"}',
                    mass_kg=0.06,
                    inertia_diag=(0.00008, 0.00008, 0.00005),
                    rest_pose_7d=(x_s, y_sgn * 0.065, z_body - 0.030, 0.0, 0.0, 0.0, 1.0),
                    fixed=False,
                    collision_radius_m=0.015,
                )
            )
            act_id = len(actuators)
            actuators.append(
                ActuatorMeta(
                    name=f'hip_{s}_{"L" if side_i == 0 else "R"}',
                    act_type='joint',
                    segment_norm=s / max(n_segments - 1, 1),
                    side=y_sgn,
                    min_cmd=-0.6,
                    max_cmd=+0.6,
                )
            )
            joints.append(
                JointEdgeSpec(
                    name=f'hip_joint_{s}_{side_i}',
                    body_a=b_idx,
                    body_b=leg_idx,
                    joint_type='connector_revolute',
                    anchor_a=(0.0, y_sgn * 0.065, -0.030),
                    axis_local=(0.0, 1.0, 0.0),
                    actuator_idx=act_id,
                    kp=8.0,
                    kd=0.15,
                    k_pos=12000.0,
                    c_pos=15.0,
                    k_align=25.0,
                    c_align=0.15,
                    tau_max=1.8,
                    omega_max=6.0,
                    tau_static_fric=0.02,
                    implicit_coupling=True,
                )
            )
            contact_sites.append(
                ContactSiteSpec(
                    name=f'foot_{s}_{side_i}',
                    owner_body=leg_idx,
                    local_pos=(0.0, 0.0, -0.032),
                    contact_mode='isotropic_pad',
                    radius_m=0.012,
                    patch_radius_m=0.012,
                    mu_fwd=0.85,
                    mu_rev=0.85,
                    mu_lat=0.85,
                    static_mu_ratio=1.12,
                    pivot_mu=0.55,
                )
            )

    # Dual parallel compliant steel leaf-spring beams connecting consecutive torso bodies (indices 0, 3, 6, ...)
    beams: list[BeamEdgeSpec] = []
    torso_ids = [3 * s for s in range(n_segments)]
    for s in range(n_segments - 1):
        ta, tb = torso_ids[s], torso_ids[s + 1]
        xa, xb = bodies[ta].rest_pose_7d[0], bodies[tb].rest_pose_7d[0]
        for y_off, lbl in ((+0.020, 'L'), (-0.020, 'R')):
            a_pt = np.array([xa - 0.025, y_off, z_body], dtype=np.float64)
            b_pt = np.array([xb + 0.025, y_off, z_body], dtype=np.float64)
            us = np.linspace(0.0, 1.0, elements_per_spine + 1)
            poses = []
            for u in us:
                pt = a_pt + u * (b_pt - a_pt)
                # Beam local +X points from body_a toward body_b (-world X)
                q = mat_to_quat_np(np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64))
                poses.append((*pt.tolist(), *q.tolist()))
            seg_len = float(np.linalg.norm(b_pt - a_pt)) / elements_per_spine
            beams.append(
                BeamEdgeSpec(
                    name=f'spine_{s}_{lbl}',
                    body_a=ta,
                    body_b=tb,
                    clamp_a_7d=(-0.025, y_off, 0.0, *poses[0][3:]),
                    clamp_b_7d=(+0.025, y_off, 0.0, *poses[-1][3:]),
                    n_elem=elements_per_spine,
                    node_poses_7d=poses,
                    element_lengths_m=[seg_len] * elements_per_spine,
                    section_type='rect',
                    width_m=0.018,
                    thickness_m=0.0006,
                    youngs_modulus_pa=200e9,
                    poisson_ratio=0.3,
                    density_kg_m3=7850.0,
                    rayleigh_alpha=0.08,
                    rayleigh_beta=0.001,
                )
            )

    n_a = len(actuators)
    id_p = list(range(n_a))
    id_s = [1.0] * n_a
    ref_p = [2 * s + (1 - k) for s in range(n_segments) for k in range(2)]
    ref_s = [1.0] * n_a
    est_id_p = list(range(7))
    sym = SymmetryGroupSpec(
        name=f'Z2_bilateral_flexspine_N{n_segments}',
        act_perms=[id_p, ref_p],
        act_signs=[id_s, ref_s],
        est_perms=[est_id_p, est_id_p],
        est_signs=[[1.0] * 7, [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0]],
        glob_rot_mats=[[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]],
        glob_signs=[[1.0] * 9, [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0]],
    )

    return RigidFlexGraph(
        name=f'flexspine_crawler_N{n_segments}',
        bodies=bodies,
        beams=beams,
        tendons=[],
        joints=joints,
        contact_sites=contact_sites,
        actuators=actuators,
        symmetry=sym,
        metadata={'archetype': 'flexspine_crawler', 'n_segments': n_segments},
    )


# ---------------------------------------------------------------------------
# Helpers Shared by XML Parsers & Parametric Preset Builders
# ---------------------------------------------------------------------------
def _frame_along_dir_np(direction: np.ndarray) -> np.ndarray:
    """Return quaternion [x, y, z, w] whose local +X axis aligns with ``direction``."""
    tx = np.asarray(direction, dtype=np.float64)
    n = float(np.linalg.norm(tx))
    tx = tx / n if n > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    helper = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(tx[2]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ty = np.cross(helper, tx)
    ty /= max(float(np.linalg.norm(ty)), 1e-12)
    tz = np.cross(tx, ty)
    R = np.column_stack((tx, ty, tz))
    return mat_to_quat_np(R)


def _quat_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx, by, bz, bw = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    q = np.array(
        [
            aw * bx + bw * ax + ay * bz - az * by,
            aw * by + bw * ay + az * bx - ax * bz,
            aw * bz + bw * az + ax * by - ay * bx,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )
    q /= max(float(np.linalg.norm(q)), 1e-15)
    return q


def _quat_rotate_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = q[:3]
    t = 2.0 * np.cross(qv, v)
    return v + q[3] * t + np.cross(qv, t)


def _quat_conj_np(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _quat_from_rpy_np(roll: float, pitch: float, yaw: float) -> np.ndarray:
    def _ax(ax: np.ndarray, ang: float) -> np.ndarray:
        s, c = math.sin(0.5 * ang), math.cos(0.5 * ang)
        return np.array([ax[0] * s, ax[1] * s, ax[2] * s, c], dtype=np.float64)

    qx = _ax(np.array([1.0, 0.0, 0.0]), roll)
    qy = _ax(np.array([0.0, 1.0, 0.0]), pitch)
    qz = _ax(np.array([0.0, 0.0, 1.0]), yaw)
    return _quat_mul_np(_quat_mul_np(qz, qy), qx)


def _quat_to_mat3_np(q: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _make_straight_beam(
    name: str,
    body_a: int,
    body_b: int,
    p_a_world: np.ndarray,
    p_b_world: np.ndarray,
    body_a_pose: tuple[float, ...],
    body_b_pose: tuple[float, ...] | None,
    n_elem: int,
    *,
    section_type: str = 'circle',
    width_m: float = 0.016,
    thickness_m: float = 0.0006,
    radius_m: float = 0.002,
    youngs_modulus_pa: float = 200e9,
    poisson_ratio: float = 0.3,
    density_kg_m3: float = 7850.0,
    rayleigh_alpha: float = 0.08,
    rayleigh_beta: float = 0.002,
    formulation: str = 'corotational_euler_bernoulli',
    prestress_frac: float = 0.0,
    enable_node_contact: bool = False,
    contact_node_radius_m: float = 0.002,
    enable_self_contact: bool = False,
) -> BeamEdgeSpec:
    pa = np.asarray(p_a_world, dtype=np.float64)
    pb = np.asarray(p_b_world, dtype=np.float64)
    q_beam = _frame_along_dir_np(pb - pa)
    us = np.linspace(0.0, 1.0, n_elem + 1)
    poses = [(*(pa + u * (pb - pa)).tolist(), *q_beam.tolist()) for u in us]
    seg_len = max(float(np.linalg.norm(pb - pa)) / max(n_elem, 1), 1e-6)

    qa_body = np.asarray(body_a_pose[3:], dtype=np.float64)
    pa_body = np.asarray(body_a_pose[:3], dtype=np.float64)
    la = _quat_rotate_np(_quat_conj_np(qa_body), pa - pa_body)
    q_ca = _quat_mul_np(_quat_conj_np(qa_body), q_beam)
    clamp_a = (*la.tolist(), *q_ca.tolist())

    if body_b >= 0 and body_b_pose is not None:
        qb_body = np.asarray(body_b_pose[3:], dtype=np.float64)
        pb_body = np.asarray(body_b_pose[:3], dtype=np.float64)
        lb = _quat_rotate_np(_quat_conj_np(qb_body), pb - pb_body)
        q_cb = _quat_mul_np(_quat_conj_np(qb_body), q_beam)
        clamp_b = (*lb.tolist(), *q_cb.tolist())
    else:
        clamp_b = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    return BeamEdgeSpec(
        name=name,
        body_a=body_a,
        body_b=body_b,
        clamp_a_7d=clamp_a,
        clamp_b_7d=clamp_b,
        n_elem=n_elem,
        node_poses_7d=poses,
        element_lengths_m=[seg_len] * n_elem,
        section_type=section_type,
        width_m=width_m,
        thickness_m=thickness_m,
        radius_m=radius_m,
        youngs_modulus_pa=youngs_modulus_pa,
        poisson_ratio=poisson_ratio,
        density_kg_m3=density_kg_m3,
        rayleigh_alpha=rayleigh_alpha,
        rayleigh_beta=rayleigh_beta,
        prestress_frac=prestress_frac,
        enable_node_contact=enable_node_contact,
        contact_node_radius_m=contact_node_radius_m,
        formulation=formulation,
        enable_self_contact=enable_self_contact,
    )


# ---------------------------------------------------------------------------
# Archetype 5: Cyclic 6-Strut Icosahedral Tensegrity (SparseGeneral)
# ---------------------------------------------------------------------------
def build_tensegrity_6bar_graph(
    strut_length_m: float = 0.22,
    elements_per_cable: int = 3,
    prestress_strain: float = 0.06,
    strut_mass_kg: float = 0.14,
) -> RigidFlexGraph:
    """Build classic closed-loop K_{2,2,2} 6-strut icosahedral tensegrity ball (beta_1 = 7)."""
    a = 0.5 * float(strut_length_m)
    b = 0.25 * float(strut_length_m)
    r_strut = 0.008
    end_r = 0.012
    z_lift = a + end_r + 0.002

    # 3 orthogonal parallel strut pairs centered at z_lift: (X, Y, Z) directions
    strut_defs = [
        ('strut_x0', np.array([0.0, +b, z_lift]), np.array([1.0, 0.0, 0.0])),
        ('strut_x1', np.array([0.0, -b, z_lift]), np.array([1.0, 0.0, 0.0])),
        ('strut_y0', np.array([z_zero := 0.0, 0.0, z_lift + b]), np.array([0.0, 1.0, 0.0])),
        ('strut_y1', np.array([0.0, 0.0, z_lift - b]), np.array([0.0, 1.0, 0.0])),
        ('strut_z0', np.array([+b, 0.0, z_lift]), np.array([0.0, 0.0, 1.0])),
        ('strut_z1', np.array([-b, 0.0, z_lift]), np.array([0.0, 0.0, 1.0])),
    ]
    del z_zero
    I_trans = strut_mass_kg * (strut_length_m**2 / 12.0 + 0.25 * r_strut**2)
    I_ax = 0.5 * strut_mass_kg * r_strut**2

    bodies: list[RigidBodySpec] = []
    endpoints: list[tuple[int, np.ndarray, np.ndarray]] = []  # (body_id, local_pos, world_pos)
    contact_sites: list[ContactSiteSpec] = []
    for i, (sname, com, axis) in enumerate(strut_defs):
        q = _frame_along_dir_np(axis)
        bodies.append(
            RigidBodySpec(
                name=sname,
                mass_kg=strut_mass_kg,
                inertia_diag=(I_ax, I_trans, I_trans),
                rest_pose_7d=(*com.tolist(), *q.tolist()),
                fixed=False,
                collision_radius_m=end_r,
                rayleigh_alpha=0.10,
            )
        )
        for sign_lbl, sgn in (('p', +1.0), ('m', -1.0)):
            loc = np.array([sgn * a, 0.0, 0.0], dtype=np.float64)
            wpos = com + sgn * a * axis
            endpoints.append((i, loc, wpos))
            contact_sites.append(
                ContactSiteSpec(
                    name=f'{sname}_{sign_lbl}_cap',
                    owner_body=i,
                    local_pos=tuple(loc.tolist()),
                    contact_mode='isotropic_pad',
                    radius_m=end_r,
                    patch_radius_m=0.008,
                    mu_fwd=0.85,
                    mu_rev=0.85,
                    mu_lat=0.85,
                    static_mu_ratio=1.10,
                    pivot_mu=0.50,
                )
            )

    # Connect every endpoint to the 4 nearest non-self, non-parallel endpoints (exact 24 icosahedral cables)
    beams: list[BeamEdgeSpec] = []
    tendons: list[TendonEdgeSpec] = []
    actuators: list[ActuatorMeta] = []
    seen_pairs: set[tuple[int, int]] = set()
    d_cable = math.sqrt(6.0) * b
    for idx_a, (ba, la, wa) in enumerate(endpoints):
        cand = []
        for idx_b, (bb, lb, wb) in enumerate(endpoints):
            if ba // 2 == bb // 2:
                continue  # skip same strut and parallel twin
            dist = float(np.linalg.norm(wb - wa))
            cand.append((dist, idx_b, bb, lb, wb))
        cand.sort(key=lambda t: t[0])
        for dist, idx_b, bb, lb, wb in cand[:4]:
            key = (min(idx_a, idx_b), max(idx_a, idx_b))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            cid = len(beams)
            beams.append(
                _make_straight_beam(
                    f'cable_{cid}',
                    ba,
                    bb,
                    wa,
                    wb,
                    bodies[ba].rest_pose_7d,
                    bodies[bb].rest_pose_7d,
                    elements_per_cable,
                    section_type='circle',
                    radius_m=0.0022,
                    youngs_modulus_pa=2.5e6,
                    poisson_ratio=0.45,
                    density_kg_m3=1100.0,
                    rayleigh_alpha=0.12,
                    rayleigh_beta=0.003,
                    prestress_frac=prestress_strain,
                )
            )
            actuators.append(
                ActuatorMeta(
                    name=f'cable_ten_{cid}',
                    act_type='tendon',
                    segment_norm=cid / 23.0,
                    side=0.0,
                    min_cmd=-0.015,
                    max_cmd=0.025,
                    anchor_local=tuple(la.tolist()),
                    axis_local=tuple(((wb - wa) / max(dist, 1e-9)).tolist()),
                    body_id=ba,
                )
            )
            tendons.append(
                TendonEdgeSpec(
                    name=f'cable_tendon_{cid}',
                    waypoints=[(ba, tuple(la.tolist())), (bb, tuple(lb.tolist()))],
                    actuator_idx=cid,
                    drive_mode='linear',
                    rest_length_m=d_cable * (1.0 - prestress_strain),
                    slack_m=0.0,
                    stiffness_n_m=600.0,
                    damping_ns_m=1.8,
                    torque_limit_nm=3.0,
                    speed_limit_rad_s=0.35,
                )
            )

    return RigidFlexGraph(
        name='tensegrity_6bar',
        bodies=bodies,
        beams=beams,
        tendons=tendons,
        joints=[],
        contact_sites=contact_sites,
        actuators=actuators,
        symmetry=None,
        metadata={'archetype': 'tensegrity_6bar'},
    )


# ---------------------------------------------------------------------------
# Archetype 6: Tapered 3D Cosserat/DER Soft Octopus Arm (TreeChain, D4)
# ---------------------------------------------------------------------------
def build_soft_octopus_arm_graph(
    n_sections: int = 4,
    elements_per_section: int = 5,
    total_length_m: float = 0.24,
    base_radius_m: float = 0.012,
    tip_radius_m: float = 0.004,
    free_cantilever_tip: bool = True,
) -> RigidFlexGraph:
    """Build tapered silicone Cosserat/DER 3D continuum arm with 4 tapered tendons & D4 symmetry."""
    n_discs = n_sections if free_cantilever_tip else (n_sections + 1)
    sec_len = float(total_length_m) / float(n_sections)
    bodies: list[RigidBodySpec] = []
    for i in range(n_discs):
        u = i / max(n_sections, 1)
        r_i = base_radius_m + u * (tip_radius_m - base_radius_m)
        m_i = 0.12 if i == 0 else max(0.003, 0.010 * (r_i / max(base_radius_m, 1e-6)) ** 2)
        I_i = 0.5 * m_i * r_i**2
        bodies.append(
            RigidBodySpec(
                name='arm_base' if i == 0 else f'arm_ring_{i}',
                mass_kg=m_i,
                inertia_diag=(I_i, 0.5 * I_i, 0.5 * I_i),
                rest_pose_7d=(i * sec_len, 0.0, 0.16, 0.0, 0.0, 0.0, 1.0),
                fixed=(i == 0),
                collision_radius_m=r_i,
                rayleigh_alpha=0.14,
            )
        )

    beams: list[BeamEdgeSpec] = []
    for s in range(n_sections):
        u_mid = (s + 0.5) / float(n_sections)
        r_s = base_radius_m + u_mid * (tip_radius_m - base_radius_m)
        is_cant = free_cantilever_tip and (s == n_sections - 1)
        p_a = np.array([s * sec_len, 0.0, 0.16], dtype=np.float64)
        p_b = np.array([(s + 1) * sec_len, 0.0, 0.16], dtype=np.float64)
        beams.append(
            _make_straight_beam(
                f'octopus_der_sec_{s}',
                s,
                -1 if is_cant else (s + 1),
                p_a,
                p_b,
                bodies[s].rest_pose_7d,
                None if is_cant else bodies[s + 1].rest_pose_7d,
                elements_per_section,
                section_type='circle',
                radius_m=r_s,
                youngs_modulus_pa=4.0e6,  # Shore-A reinforced silicone elastomer
                poisson_ratio=0.45,
                density_kg_m3=1150.0,
                rayleigh_alpha=0.14,
                rayleigh_beta=0.004,
                formulation='discrete_elastic_rod',
                enable_node_contact=True,
                contact_node_radius_m=r_s,
            )
        )

    dirs = [
        ('arm_pos_y', (0.0, +1.0, 0.0), +1.0),
        ('arm_pos_z', (0.0, 0.0, +1.0), +0.5),
        ('arm_neg_y', (0.0, -1.0, 0.0), -1.0),
        ('arm_neg_z', (0.0, 0.0, -1.0), -0.5),
    ]
    tendons: list[TendonEdgeSpec] = []
    actuators: list[ActuatorMeta] = []
    for idx, (tname, ax, side_v) in enumerate(dirs):
        wps = []
        tot_len = 0.0
        prev_wp = None
        for b_i in range(n_discs):
            u = b_i / max(n_sections, 1)
            r_b = 0.85 * (base_radius_m + u * (tip_radius_m - base_radius_m))
            lp = (0.0, r_b * ax[1], r_b * ax[2])
            wp_w = np.array([bodies[b_i].rest_pose_7d[0], lp[1], bodies[b_i].rest_pose_7d[2] + lp[2]])
            if prev_wp is not None:
                tot_len += float(np.linalg.norm(wp_w - prev_wp))
            prev_wp = wp_w
            wps.append((b_i, lp))
        actuators.append(
            ActuatorMeta(
                name=tname,
                act_type='tendon',
                segment_norm=1.0,
                side=side_v,
                min_cmd=0.0,
                max_cmd=0.030,
                anchor_local=wps[0][1],
                axis_local=ax,
                body_id=0,
            )
        )
        tendons.append(
            TendonEdgeSpec(
                name=tname,
                waypoints=wps,
                actuator_idx=idx,
                drive_mode='linear',
                rest_length_m=tot_len,
                slack_m=0.0,
                stiffness_n_m=800.0,
                damping_ns_m=0.8,
                capstan_mu_theta=0.10,
                torque_limit_nm=1.5,
                speed_limit_rad_s=0.18,
            )
        )

    contact_sites = [
        ContactSiteSpec(
            name=f'arm_ring_pad_{i}',
            owner_body=i,
            local_pos=(0.0, 0.0, 0.0),
            contact_mode='isotropic_pad',
            radius_m=bodies[i].collision_radius_m,
            patch_radius_m=0.003,
            mu_fwd=0.45,
            mu_rev=0.45,
            mu_lat=0.45,
            pivot_mu=0.30,
        )
        for i in range(1, n_discs)
    ]

    return RigidFlexGraph(
        name=f'soft_octopus_arm_S{n_sections}',
        bodies=bodies,
        beams=beams,
        tendons=tendons,
        joints=[],
        contact_sites=contact_sites,
        actuators=actuators,
        symmetry=make_d4_radial_symmetry(4, axis='x'),
        metadata={'archetype': 'soft_octopus_arm', 'n_sections': n_sections},
    )


# ---------------------------------------------------------------------------
# Archetype 7: Cyclic MxN Rigid-Flexible Metamaterial Grid (SparseGeneral)
# ---------------------------------------------------------------------------
def build_rigid_flex_grid_graph(
    rows: int = 3,
    cols: int = 3,
    elements_per_beam: int = 3,
    pitch_m: float = 0.10,
    pin_corners: bool = False,
) -> RigidFlexGraph:
    """Build cyclic M x N rigid-flexible metamaterial lattice (beta_1 > 0 -> SparseGeneral)."""
    z0 = 0.025
    bodies: list[RigidBodySpec] = []
    contact_sites: list[ContactSiteSpec] = []
    for r in range(rows):
        for c in range(cols):
            bid = r * cols + c
            is_corner = (r in (0, rows - 1)) and (c in (0, cols - 1))
            pinned = pin_corners and is_corner
            bodies.append(
                RigidBodySpec(
                    name=f'hub_{r}_{c}',
                    mass_kg=0.10,
                    inertia_diag=(4e-5, 4e-5, 6e-5),
                    rest_pose_7d=(r * pitch_m, c * pitch_m, z0, 0.0, 0.0, 0.0, 1.0),
                    fixed=pinned,
                    collision_radius_m=0.018,
                    rayleigh_alpha=0.25,
                )
            )
            if not pinned:
                contact_sites.append(
                    ContactSiteSpec(
                        name=f'hub_pad_{r}_{c}',
                        owner_body=bid,
                        local_pos=(0.0, 0.0, -0.010),
                        contact_mode='isotropic_pad',
                        radius_m=0.015,
                        patch_radius_m=0.008,
                        mu_fwd=0.75,
                        mu_rev=0.75,
                        mu_lat=0.75,
                    )
                )

    beams: list[BeamEdgeSpec] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            p_u = np.array(bodies[u].rest_pose_7d[:3], dtype=np.float64)
            if c + 1 < cols:
                v = r * cols + (c + 1)
                p_v = np.array(bodies[v].rest_pose_7d[:3], dtype=np.float64)
                beams.append(
                    _make_straight_beam(
                        f'h_strut_{r}_{c}', u, v, p_u, p_v, bodies[u].rest_pose_7d, bodies[v].rest_pose_7d,
                        elements_per_beam, section_type='rect', width_m=0.012, thickness_m=0.0012,
                        youngs_modulus_pa=2.0e8, poisson_ratio=0.35, density_kg_m3=1400.0,
                        rayleigh_alpha=0.25, rayleigh_beta=0.005,
                    )
                )
            if r + 1 < rows:
                v = (r + 1) * cols + c
                p_v = np.array(bodies[v].rest_pose_7d[:3], dtype=np.float64)
                beams.append(
                    _make_straight_beam(
                        f'v_strut_{r}_{c}', u, v, p_u, p_v, bodies[u].rest_pose_7d, bodies[v].rest_pose_7d,
                        elements_per_beam, section_type='rect', width_m=0.012, thickness_m=0.0012,
                        youngs_modulus_pa=2.0e8, poisson_ratio=0.35, density_kg_m3=1400.0,
                        rayleigh_alpha=0.25, rayleigh_beta=0.005,
                    )
                )

    # 4 perimeter linear spanning tendons along +X/-X/+Y/-Y edges
    edge_specs = [
        ('edge_top_x', [(r * cols + 0) for r in range(rows)], -1.0, (1.0, 0.0, 0.0)),
        ('edge_bot_x', [(r * cols + (cols - 1)) for r in range(rows)], +1.0, (1.0, 0.0, 0.0)),
        ('edge_left_y', [(0 * cols + c) for c in range(cols)], -0.5, (0.0, 1.0, 0.0)),
        ('edge_right_y', [((rows - 1) * cols + c) for c in range(cols)], +0.5, (0.0, 1.0, 0.0)),
    ]
    tendons: list[TendonEdgeSpec] = []
    actuators: list[ActuatorMeta] = []
    for idx, (tname, node_seq, side_v, ax) in enumerate(edge_specs):
        tot_len = (len(node_seq) - 1) * pitch_m
        actuators.append(
            ActuatorMeta(
                name=tname,
                act_type='tendon',
                segment_norm=0.5,
                side=side_v,
                min_cmd=0.0,
                max_cmd=0.012,
                axis_local=ax,
                body_id=node_seq[0],
            )
        )
        tendons.append(
            TendonEdgeSpec(
                name=tname,
                waypoints=[(bid, (0.0, 0.0, 0.002)) for bid in node_seq],
                actuator_idx=idx,
                drive_mode='linear',
                rest_length_m=tot_len,
                slack_m=0.0,
                stiffness_n_m=600.0,
                damping_ns_m=2.0,
                torque_limit_nm=2.5,
                speed_limit_rad_s=0.15,
            )
        )

    return RigidFlexGraph(
        name=f'rigid_flex_grid_{rows}x{cols}',
        bodies=bodies,
        beams=beams,
        tendons=tendons,
        joints=[],
        contact_sites=contact_sites,
        actuators=actuators,
        symmetry=None,
        metadata={'archetype': 'rigid_flex_grid', 'rows': rows, 'cols': cols},
    )


# ---------------------------------------------------------------------------
# Archetype 8: Tendon Soft Gripper + Prismatic Wrist Lift (C3 / D4 Symmetry)
# ---------------------------------------------------------------------------
def build_tendon_soft_gripper_graph(
    n_fingers: int = 3,
    phalanges_per_finger: int = 2,
    elements_per_hinge: int = 3,
    finger_length_m: float = 0.09,
    palm_radius_m: float = 0.032,
    dynamic_object: bool = False,
    object_radius_m: float = 0.026,
    object_mass_kg: float = 0.045,
) -> RigidFlexGraph:
    """Build multi-finger compliant elastomer/tendon soft gripper with prismatic wrist Z-lift."""
    z_mount = 0.30
    z_palm = 0.22
    bodies: list[RigidBodySpec] = [
        RigidBodySpec(
            name='gantry_base',
            mass_kg=0.50,
            inertia_diag=(1e-3, 1e-3, 1e-3),
            rest_pose_7d=(0.0, 0.0, z_mount, 0.0, 0.0, 0.0, 1.0),
            fixed=True,
            collision_radius_m=0.03,
        ),
        RigidBodySpec(
            name='palm',
            mass_kg=0.14,
            inertia_diag=(8e-5, 8e-5, 1.2e-4),
            rest_pose_7d=(0.0, 0.0, z_palm, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=palm_radius_m,
            rayleigh_alpha=0.12,
        ),
    ]
    joints: list[JointEdgeSpec] = [
        JointEdgeSpec(
            name='wrist_lift_z',
            body_a=0,
            body_b=1,
            joint_type='prismatic',
            anchor_a=(0.0, 0.0, z_palm - z_mount),
            anchor_b=(0.0, 0.0, 0.0),
            axis_local=(0.0, 0.0, 1.0),
            actuator_idx=0,
            kp=240.0,
            kd=14.0,
            k_pos=18000.0,
            c_pos=35.0,
            k_align=120.0,
            c_align=1.2,
            tau_max=18.0,
            omega_max=1.5,
            limits=(-0.155, 0.10),
            implicit_coupling=True,
        )
    ]
    actuators: list[ActuatorMeta] = [
        ActuatorMeta(
            name='wrist_lift',
            act_type='joint',
            segment_norm=0.0,
            side=0.0,
            min_cmd=-0.145,
            max_cmd=+0.08,
            anchor_local=(0.0, 0.0, -0.08),
            axis_local=(0.0, 0.0, 1.0),
            body_id=1,
            dof_role='prismatic',
        )
    ]

    beams: list[BeamEdgeSpec] = []
    tendons: list[TendonEdgeSpec] = []
    contact_sites: list[ContactSiteSpec] = []
    seg_len = float(finger_length_m) / float(phalanges_per_finger)

    for f in range(n_fingers):
        theta = 2.0 * math.pi * f / float(n_fingers)
        u_r = np.array([math.cos(theta), math.sin(theta), 0.0], dtype=np.float64)
        # Fingers flare outward at 25 deg and reach downward (-Z)
        d_finger = np.array([0.42 * math.cos(theta), 0.42 * math.sin(theta), -0.907], dtype=np.float64)
        d_finger /= float(np.linalg.norm(d_finger))
        q_f = _frame_along_dir_np(d_finger)
        inward_n = np.array([-0.907 * math.cos(theta), -0.907 * math.sin(theta), -0.42], dtype=np.float64)

        p_root = np.array([palm_radius_m * u_r[0], palm_radius_m * u_r[1], z_palm - 0.010], dtype=np.float64)
        prev_body = 1
        prev_pt = p_root
        wps: list[tuple[int, tuple[float, float, float]]] = [(1, tuple((p_root - np.array([0.0, 0.0, z_palm])).tolist()))]
        tot_len = 0.0

        for ph in range(phalanges_per_finger):
            p_end = p_root + (ph + 1) * seg_len * d_finger
            b_idx = len(bodies)
            m_ph = 0.014 if ph == 0 else 0.010
            bodies.append(
                RigidBodySpec(
                    name=f'finger_{f}_ph_{ph}',
                    mass_kg=m_ph,
                    inertia_diag=(2e-6, 4e-6, 4e-6),
                    rest_pose_7d=(*p_end.tolist(), *q_f.tolist()),
                    fixed=False,
                    collision_radius_m=0.008,
                    rayleigh_alpha=0.12,
                )
            )
            beams.append(
                _make_straight_beam(
                    f'finger_{f}_flex_{ph}',
                    prev_body,
                    b_idx,
                    prev_pt,
                    p_end,
                    bodies[prev_body].rest_pose_7d,
                    bodies[b_idx].rest_pose_7d,
                    elements_per_hinge,
                    section_type='rect',
                    width_m=0.014,
                    thickness_m=0.0018,
                    youngs_modulus_pa=1.5e7,
                    poisson_ratio=0.42,
                    density_kg_m3=1180.0,
                    rayleigh_alpha=0.14,
                    rayleigh_beta=0.004,
                    enable_node_contact=True,
                    contact_node_radius_m=0.004,
                )
            )
            tot_len += seg_len
            wps.append((b_idx, (-0.005, 0.0, 0.005)))
            contact_sites.append(
                ContactSiteSpec(
                    name=f'finger_{f}_pad_{ph}',
                    owner_body=b_idx,
                    local_pos=(0.0, 0.0, 0.0),
                    contact_mode='isotropic_pad',
                    radius_m=0.008,
                    patch_radius_m=0.006,
                    mu_fwd=1.10,
                    mu_rev=1.10,
                    mu_lat=1.10,
                    pivot_mu=0.60,
                    fwd_local=tuple(inward_n.tolist()),
                )
            )
            prev_body = b_idx
            prev_pt = p_end

        act_id = len(actuators)
        actuators.append(
            ActuatorMeta(
                name=f'finger_{f}_tendon',
                act_type='tendon',
                segment_norm=1.0,
                side=0.0 if n_fingers == 3 else (math.sin(theta) if abs(math.sin(theta)) > 1e-3 else (0.5 if math.cos(theta) > 0 else -0.5)),
                min_cmd=0.0,
                max_cmd=0.045,
                anchor_local=wps[0][1],
                axis_local=tuple(d_finger.tolist()),
                body_id=1,
            )
        )
        tendons.append(
            TendonEdgeSpec(
                name=f'finger_{f}_flexor',
                waypoints=wps,
                actuator_idx=act_id,
                drive_mode='linear',
                rest_length_m=tot_len,
                slack_m=0.0,
                stiffness_n_m=1200.0,
                damping_ns_m=1.2,
                capstan_mu_theta=0.08,
                torque_limit_nm=3.5,
                speed_limit_rad_s=0.22,
            )
        )

    if dynamic_object:
        r_obj = float(object_radius_m)
        m_obj = float(object_mass_kg)
        i_obj = 0.4 * m_obj * r_obj * r_obj
        obj_id = len(bodies)
        bodies.append(
            RigidBodySpec(
                name='grasp_object',
                mass_kg=m_obj,
                inertia_diag=(i_obj, i_obj, i_obj),
                rest_pose_7d=(0.0, 0.0, r_obj, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=r_obj,
                rayleigh_alpha=0.10,
                tags=('grasp_object',),
            )
        )
        contact_sites.append(
            ContactSiteSpec(
                name='grasp_object_pad',
                owner_body=obj_id,
                local_pos=(0.0, 0.0, 0.0),
                contact_mode='isotropic_pad',
                radius_m=r_obj,
                patch_radius_m=0.6 * r_obj,
                mu_fwd=0.90,
                mu_rev=0.90,
                mu_lat=0.90,
                pivot_mu=0.60,
            )
        )

    sym = make_c3_radial_symmetry(n_fingers, leading_invariant=1) if n_fingers == 3 else None
    return RigidFlexGraph(
        name=f'tendon_soft_gripper_F{n_fingers}',
        bodies=bodies,
        beams=beams,
        tendons=tendons,
        joints=joints,
        contact_sites=contact_sites,
        actuators=actuators,
        symmetry=sym,
        metadata={
            'archetype': 'tendon_soft_gripper',
            'n_fingers': n_fingers,
            'dynamic_object': bool(dynamic_object),
        },
    )


# ---------------------------------------------------------------------------
# Archetype 9: Quadruped with Dual Leaf-Spring Flexible Spine (TreeChain, Z2)
# ---------------------------------------------------------------------------
def build_quadruped_flex_spine_graph(
    elements_per_spine: int = 5,
    seg_pitch_m: float = 0.18,
    track_half_width_m: float = 0.08,
    include_abduction: bool = True,
) -> RigidFlexGraph:
    """Build 12-DoF (or legacy 8-DoF) articulated quadruped with compliant leaf-spring spine and Z2 symmetry."""
    z_torso = 0.145
    z_hip = z_torso - 0.015
    z_thigh = 0.095
    z_shin = 0.042
    bodies: list[RigidBodySpec] = []
    joints: list[JointEdgeSpec] = []
    actuators: list[ActuatorMeta] = []
    contact_sites: list[ContactSiteSpec] = []
    torso_ids: list[int] = []

    for seg_idx, x_t in enumerate((0.0, -float(seg_pitch_m))):
        tid = len(bodies)
        torso_ids.append(tid)
        bodies.append(
            RigidBodySpec(
                name='torso_front' if seg_idx == 0 else 'torso_rear',
                mass_kg=0.45,
                inertia_diag=(0.0008, 0.0010, 0.0012),
                rest_pose_7d=(x_t, 0.0, z_torso, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.045,
                rayleigh_alpha=0.08,
            )
        )
        contact_sites.append(
            ContactSiteSpec(
                name=f'torso_{seg_idx}_belly_pad',
                owner_body=tid,
                local_pos=(0.0, 0.0, -0.025),
                contact_mode='isotropic_pad',
                radius_m=0.020,
                patch_radius_m=0.020,
                mu_fwd=0.55,
                mu_rev=0.55,
                mu_lat=0.55,
                pivot_mu=0.40,
            )
        )
        for side_lbl, y_sgn in (('L', +1.0), ('R', -1.0)):
            y_leg = y_sgn * float(track_half_width_m)
            if include_abduction:
                hip_abd_id = len(bodies)
                bodies.append(
                    RigidBodySpec(
                        name=f'torso{seg_idx}_hip_{side_lbl}',
                        mass_kg=0.035,
                        inertia_diag=(2e-5, 2e-5, 2e-5),
                        rest_pose_7d=(x_t, y_leg, z_hip, 0.0, 0.0, 0.0, 1.0),
                        fixed=False,
                        collision_radius_m=0.015,
                        rayleigh_alpha=0.08,
                    )
                )
                abd_act = len(actuators)
                actuators.append(
                    ActuatorMeta(
                        name=f'abd_{seg_idx}_{side_lbl}',
                        act_type='joint',
                        segment_norm=0.25 if seg_idx == 0 else 0.65,
                        side=y_sgn,
                        min_cmd=-0.35,
                        max_cmd=+0.35,
                        anchor_local=(0.0, y_leg, z_hip - z_torso),
                        axis_local=(1.0, 0.0, 0.0),
                        body_id=tid,
                    )
                )
                joints.append(
                    JointEdgeSpec(
                        name=f'hip_abd_joint_{seg_idx}_{side_lbl}',
                        body_a=tid,
                        body_b=hip_abd_id,
                        joint_type='connector_revolute',
                        anchor_a=(0.0, y_leg, z_hip - z_torso),
                        anchor_b=(0.0, 0.0, 0.0),
                        axis_local=(1.0, 0.0, 0.0),
                        actuator_idx=abd_act,
                        kp=16.0,
                        kd=0.30,
                        k_pos=15000.0,
                        c_pos=20.0,
                        k_align=40.0,
                        c_align=0.30,
                        tau_max=2.4,
                        omega_max=7.0,
                        tau_static_fric=0.02,
                        limits=(-0.45, 0.45),
                        implicit_coupling=True,
                    )
                )
                hip_parent = hip_abd_id
                hip_anchor = (0.0, 0.0, z_thigh - z_hip)
            else:
                hip_parent = tid
                hip_anchor = (0.0, y_leg, z_thigh - z_torso)

            thigh_id = len(bodies)
            bodies.append(
                RigidBodySpec(
                    name=f'torso{seg_idx}_thigh_{side_lbl}',
                    mass_kg=0.07,
                    inertia_diag=(0.00006, 0.00008, 0.00004),
                    rest_pose_7d=(x_t, y_leg, z_thigh, 0.0, 0.0, 0.0, 1.0),
                    fixed=False,
                    collision_radius_m=0.015,
                    rayleigh_alpha=0.08,
                )
            )
            hip_act = len(actuators)
            actuators.append(
                ActuatorMeta(
                    name=f'hip_{seg_idx}_{side_lbl}',
                    act_type='joint',
                    segment_norm=0.30 if seg_idx == 0 else 0.70,
                    side=y_sgn,
                    min_cmd=-0.65,
                    max_cmd=+0.65,
                    anchor_local=hip_anchor,
                    axis_local=(0.0, 1.0, 0.0),
                    body_id=hip_parent,
                )
            )
            joints.append(
                JointEdgeSpec(
                    name=f'hip_joint_{seg_idx}_{side_lbl}',
                    body_a=hip_parent,
                    body_b=thigh_id,
                    joint_type='connector_revolute',
                    anchor_a=hip_anchor,
                    anchor_b=(0.0, 0.0, 0.0),
                    axis_local=(0.0, 1.0, 0.0),
                    actuator_idx=hip_act,
                    kp=14.0,
                    kd=0.25,
                    k_pos=15000.0,
                    c_pos=20.0,
                    k_align=35.0,
                    c_align=0.25,
                    tau_max=2.4,
                    omega_max=7.0,
                    tau_static_fric=0.02,
                    limits=(-0.8, 0.8),
                    implicit_coupling=True,
                )
            )
            contact_sites.append(
                ContactSiteSpec(
                    name=f'knee_{seg_idx}_{side_lbl}_pad',
                    owner_body=thigh_id,
                    local_pos=(0.0, 0.0, -0.045),
                    contact_mode='isotropic_pad',
                    radius_m=0.012,
                    patch_radius_m=0.012,
                    mu_fwd=0.60,
                    mu_rev=0.60,
                    mu_lat=0.60,
                    pivot_mu=0.45,
                )
            )

            shin_id = len(bodies)
            bodies.append(
                RigidBodySpec(
                    name=f'torso{seg_idx}_shin_{side_lbl}',
                    mass_kg=0.05,
                    inertia_diag=(0.00004, 0.00005, 0.00003),
                    rest_pose_7d=(x_t, y_leg, z_shin, 0.0, 0.0, 0.0, 1.0),
                    fixed=False,
                    collision_radius_m=0.012,
                    rayleigh_alpha=0.08,
                )
            )
            knee_act = len(actuators)
            actuators.append(
                ActuatorMeta(
                    name=f'knee_{seg_idx}_{side_lbl}',
                    act_type='joint',
                    segment_norm=0.35 if seg_idx == 0 else 0.75,
                    side=y_sgn,
                    min_cmd=-0.35,
                    max_cmd=+1.15,
                    anchor_local=(0.0, 0.0, z_shin - z_thigh),
                    axis_local=(0.0, 1.0, 0.0),
                    body_id=thigh_id,
                )
            )
            joints.append(
                JointEdgeSpec(
                    name=f'knee_joint_{seg_idx}_{side_lbl}',
                    body_a=thigh_id,
                    body_b=shin_id,
                    joint_type='connector_revolute',
                    anchor_a=(0.0, 0.0, z_shin - z_thigh),
                    anchor_b=(0.0, 0.0, 0.0),
                    axis_local=(0.0, 1.0, 0.0),
                    actuator_idx=knee_act,
                    kp=10.0,
                    kd=0.20,
                    k_pos=14000.0,
                    c_pos=18.0,
                    k_align=30.0,
                    c_align=0.20,
                    tau_max=1.8,
                    omega_max=7.0,
                    tau_static_fric=0.015,
                    limits=(-0.45, 1.25),
                    implicit_coupling=True,
                )
            )
            contact_sites.append(
                ContactSiteSpec(
                    name=f'foot_{seg_idx}_{side_lbl}',
                    owner_body=shin_id,
                    local_pos=(0.0, 0.0, -0.028),
                    contact_mode='isotropic_pad',
                    radius_m=0.012,
                    patch_radius_m=0.014,
                    mu_fwd=0.90,
                    mu_rev=0.90,
                    mu_lat=0.90,
                    static_mu_ratio=1.12,
                    pivot_mu=0.60,
                    fwd_local=(-1.0, 0.0, 0.0),
                )
            )

    # Dual parallel compliant steel leaf-spring spine connecting torso_front -> torso_rear
    beams: list[BeamEdgeSpec] = []
    ta, tb = torso_ids[0], torso_ids[1]
    xa, xb = bodies[ta].rest_pose_7d[0], bodies[tb].rest_pose_7d[0]
    for y_off, lbl in ((+0.025, 'L'), (-0.025, 'R')):
        a_pt = np.array([xa - 0.030, y_off, z_torso], dtype=np.float64)
        b_pt = np.array([xb + 0.030, y_off, z_torso], dtype=np.float64)
        beams.append(
            _make_straight_beam(
                f'quad_spine_{lbl}',
                ta,
                tb,
                a_pt,
                b_pt,
                bodies[ta].rest_pose_7d,
                bodies[tb].rest_pose_7d,
                elements_per_spine,
                section_type='rect',
                width_m=0.018,
                thickness_m=0.0008,
                youngs_modulus_pa=200e9,
                poisson_ratio=0.3,
                density_kg_m3=7850.0,
                rayleigh_alpha=0.08,
                rayleigh_beta=0.001,
            )
        )

    # Z2 bilateral L-R symmetry over 12 (abd flips sign under XZ reflection) or 8 actuators
    if include_abduction:
        id_p = list(range(12))
        ref_p = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
        id_s = [1.0] * 12
        ref_s = [-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0]
    else:
        id_p = list(range(8))
        ref_p = [2, 3, 0, 1, 6, 7, 4, 5]
        id_s = [1.0] * 8
        ref_s = [1.0] * 8
    sym = SymmetryGroupSpec(
        name='Z2_bilateral_quadruped_flexspine',
        act_perms=[id_p, ref_p],
        act_signs=[id_s, ref_s],
        est_perms=[list(range(7)), list(range(7))],
        est_signs=[[1.0] * 7, [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0]],
        glob_rot_mats=[
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        ],
        glob_signs=[[1.0] * 9, [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0]],
    )
    return RigidFlexGraph(
        name='quadruped_flex_spine',
        bodies=bodies,
        beams=beams,
        tendons=[],
        joints=joints,
        contact_sites=contact_sites,
        actuators=actuators,
        symmetry=sym,
        metadata={'archetype': 'quadruped_flex_spine', 'include_abduction': bool(include_abduction)},
    )


# ---------------------------------------------------------------------------
# Pure-Python URDF / URDF-Flex and MuJoCo MJCF Loaders
# ---------------------------------------------------------------------------
def _read_xml_root(xml_or_path: str | Path) -> ET.Element:
    if isinstance(xml_or_path, Path) or (
        isinstance(xml_or_path, str) and not xml_or_path.lstrip().startswith('<')
    ):
        text = Path(xml_or_path).read_text(encoding='utf-8')
    else:
        text = str(xml_or_path)
    return ET.fromstring(text)


def _parse_vec_f(s: str | None, default: tuple[float, ...]) -> np.ndarray:
    if not s:
        return np.asarray(default, dtype=np.float64)
    vals = [float(tok) for tok in s.replace(',', ' ').split() if tok]
    return np.asarray(vals, dtype=np.float64) if vals else np.asarray(default, dtype=np.float64)


def load_graph_from_urdf(xml_or_path: str | Path) -> RigidFlexGraph:
    """Parse standard ROS URDF (or URDF-Flex with ``<fixed_base>/<beam>/<tendon>``) into ``RigidFlexGraph``."""
    root = _read_xml_root(xml_or_path)
    name = root.attrib.get('name', 'urdf_robot')
    fixed_links = {el.attrib.get('link', '') for el in root.findall('fixed_base') if el.attrib.get('link')}

    link_names: list[str] = []
    link_map: dict[str, int] = {}
    link_specs: list[
        tuple[str, float, tuple[float, float, float], tuple[float, ...] | None, np.ndarray, bool, float, np.ndarray, np.ndarray]
    ] = []
    link_geoms: list[list[tuple[str, tuple[float, ...], np.ndarray, np.ndarray]]] = []

    for lnode in root.findall('link'):
        lname = lnode.attrib.get('name', f'link_{len(link_names)}')
        idx = len(link_names)
        link_names.append(lname)
        link_map[lname] = idx
        xyz = _parse_vec_f(lnode.attrib.get('xyz'), (0.0, 0.0, 0.0))
        rpy = _parse_vec_f(lnode.attrib.get('rpy'), (0.0, 0.0, 0.0))
        mass = 0.1
        idiag = (1e-4, 1e-4, 1e-4)
        imat3 = None
        com_loc = np.zeros(3, dtype=np.float64)
        inert = lnode.find('inertial')
        if inert is not None:
            orig = inert.find('origin')
            in_rpy = np.zeros(3, dtype=np.float64)
            if orig is not None:
                com_loc = _parse_vec_f(orig.attrib.get('xyz'), (0.0, 0.0, 0.0))
                in_rpy = _parse_vec_f(orig.attrib.get('rpy'), (0.0, 0.0, 0.0))
            mnode = inert.find('mass')
            if mnode is not None:
                mass = max(float(mnode.attrib.get('value', '0.1')), 1e-4)
            inode = inert.find('inertia')
            if inode is not None:
                ixx = float(inode.attrib.get('ixx', '1e-4'))
                ixy = float(inode.attrib.get('ixy', '0.0'))
                ixz = float(inode.attrib.get('ixz', '0.0'))
                iyy = float(inode.attrib.get('iyy', '1e-4'))
                iyz = float(inode.attrib.get('iyz', '0.0'))
                izz = float(inode.attrib.get('izz', '1e-4'))
                I_mat = np.array(
                    [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
                    dtype=np.float64,
                )
                if float(np.linalg.norm(in_rpy)) > 1e-12:
                    R_in = _quat_to_mat3_np(_quat_from_rpy_np(*in_rpy.tolist()))
                    I_mat = R_in @ I_mat @ R_in.T
                idiag = (
                    max(float(I_mat[0, 0]), 1e-8),
                    max(float(I_mat[1, 1]), 1e-8),
                    max(float(I_mat[2, 2]), 1e-8),
                )
                off_diag = abs(float(I_mat[0, 1])) + abs(float(I_mat[0, 2])) + abs(float(I_mat[1, 2]))
                if off_diag > 1e-12:
                    imat3 = tuple(float(v) for v in I_mat.reshape(9))
        rad = 0.02
        geoms: list[tuple[str, tuple[float, ...], np.ndarray, np.ndarray]] = []
        for col in lnode.findall('collision'):
            g_el = col.find('geometry')
            if g_el is None:
                continue
            orig_c = col.find('origin')
            c_xyz = _parse_vec_f(orig_c.attrib.get('xyz') if orig_c is not None else None, (0.0, 0.0, 0.0))
            c_rpy = _parse_vec_f(orig_c.attrib.get('rpy') if orig_c is not None else None, (0.0, 0.0, 0.0))
            c_quat = _quat_from_rpy_np(*c_rpy.tolist())
            if g_el.find('sphere') is not None:
                r = float(g_el.find('sphere').attrib.get('radius', '0.02'))
                rad = max(rad, r)
                geoms.append(('sphere', (r,), c_xyz, c_quat))
            elif g_el.find('capsule') is not None:
                cap = g_el.find('capsule')
                r = float(cap.attrib.get('radius', '0.02'))
                half_l = 0.5 * float(cap.attrib.get('length', '0.1'))
                rad = max(rad, r)
                geoms.append(('capsule', (r, half_l), c_xyz, c_quat))
            elif g_el.find('cylinder') is not None:
                cyl = g_el.find('cylinder')
                r = float(cyl.attrib.get('radius', '0.02'))
                half_l = 0.5 * float(cyl.attrib.get('length', '0.1'))
                rad = max(rad, r)
                geoms.append(('cylinder', (r, half_l), c_xyz, c_quat))
            elif g_el.find('box') is not None:
                dims = tuple(_parse_vec_f(g_el.find('box').attrib.get('size'), (0.04, 0.04, 0.04)).tolist())
                half_ext = (0.5 * dims[0], 0.5 * dims[1], 0.5 * dims[2])
                rad = max(rad, min(half_ext))
                geoms.append(('box', half_ext, c_xyz, c_quat))
            elif g_el.find('mesh') is not None:
                mesh_el = g_el.find('mesh')
                sc = _parse_vec_f(mesh_el.attrib.get('scale'), (1.0, 1.0, 1.0))
                r = max(0.025 * float(np.max(np.abs(sc))), 0.005)
                rad = max(rad, r)
                geoms.append(('sphere', (r,), c_xyz, c_quat))
        is_fixed = (lname in fixed_links) or (lname.lower() in ('world', 'base_fixed'))
        link_specs.append((lname, mass, idiag, imat3, com_loc, is_fixed, rad, xyz, rpy))
        link_geoms.append(geoms)

    # Propagate world poses down joint tree
    world_pos = [spec[7].copy() for spec in link_specs]
    world_quat = [_quat_from_rpy_np(*spec[8].tolist()) for spec in link_specs]
    children_edges: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
    parsed_joints: list[ET.Element] = root.findall('joint')
    has_parent: set[int] = set()
    for jnode in parsed_joints:
        pn = jnode.find('parent')
        cn = jnode.find('child')
        if pn is None or cn is None:
            continue
        pa_i = link_map[pn.attrib['link']]
        ch_i = link_map[cn.attrib['link']]
        has_parent.add(ch_i)
        orig = jnode.find('origin')
        jxyz = _parse_vec_f(orig.attrib.get('xyz') if orig is not None else None, (0.0, 0.0, 0.0))
        jrpy = _parse_vec_f(orig.attrib.get('rpy') if orig is not None else None, (0.0, 0.0, 0.0))
        jq = _quat_from_rpy_np(*jrpy.tolist())
        children_edges.setdefault(pa_i, []).append((ch_i, jxyz, jq))

    roots = [i for i in range(len(link_specs)) if i not in has_parent]
    q_bfs = deque(roots)
    visited = set(roots)
    while q_bfs:
        u = q_bfs.popleft()
        for v, jxyz, jq in children_edges.get(u, ()):
            if v in visited:
                continue
            visited.add(v)
            world_pos[v] = world_pos[u] + _quat_rotate_np(world_quat[u], jxyz)
            world_quat[v] = _quat_mul_np(world_quat[u], jq)
            q_bfs.append(v)

    bodies: list[RigidBodySpec] = []
    for i, (lname, mass, idiag, imat3, com_loc, is_fix, rad, _, _) in enumerate(link_specs):
        bodies.append(
            RigidBodySpec(
                name=lname,
                mass_kg=mass,
                inertia_diag=idiag,
                rest_pose_7d=(*world_pos[i].tolist(), *world_quat[i].tolist()),
                fixed=is_fix,
                collision_radius_m=rad,
                inertia_mat3=imat3,
                com_local=tuple(float(v) for v in com_loc),
            )
        )

    joints: list[JointEdgeSpec] = []
    actuators: list[ActuatorMeta] = []
    for jnode in parsed_joints:
        pn = jnode.find('parent')
        cn = jnode.find('child')
        if pn is None or cn is None:
            continue
        jname = jnode.attrib.get('name', f'joint_{len(joints)}')
        jtype_str = jnode.attrib.get('type', 'revolute').lower()
        if jtype_str == 'floating':
            # 6-DoF floating body: leave unconstrained in parent/world space
            continue
        ba = link_map[pn.attrib['link']]
        bb = link_map[cn.attrib['link']]
        orig = jnode.find('origin')
        anchor = _parse_vec_f(orig.attrib.get('xyz') if orig is not None else None, (0.0, 0.0, 0.0))
        jrpy = _parse_vec_f(orig.attrib.get('rpy') if orig is not None else None, (0.0, 0.0, 0.0))
        jq = _quat_from_rpy_np(*jrpy.tolist())
        ax_el = jnode.find('axis')
        axis = _parse_vec_f(ax_el.attrib.get('xyz') if ax_el is not None else None, (0.0, 0.0, 1.0))
        ax_n = float(np.linalg.norm(axis))
        if ax_n > 1e-12:
            axis = axis / ax_n
        # URDF <axis> is defined in the joint frame -> rotate by joint origin rpy into parent link frame
        axis = _quat_rotate_np(jq, axis)
        lim_el = jnode.find('limit')
        lo_lim = float(lim_el.attrib.get('lower', '-1.57')) if lim_el is not None else -1.57
        hi_lim = float(lim_el.attrib.get('upper', '1.57')) if lim_el is not None else 1.57
        effort = float(lim_el.attrib.get('effort', '8.0')) if lim_el is not None else 8.0
        vel_lim = float(lim_el.attrib.get('velocity', '8.0')) if lim_el is not None else 8.0

        if jtype_str == 'fixed':
            joints.append(
                JointEdgeSpec(
                    name=jname,
                    body_a=ba,
                    body_b=bb,
                    joint_type='weld',
                    anchor_a=tuple(anchor.tolist()),
                    anchor_b=(0.0, 0.0, 0.0),
                    k_pos=20000.0,
                    c_pos=30.0,
                    k_align=200.0,
                    c_align=2.0,
                    rel_pose_quat=tuple(jq.tolist()),
                    implicit_coupling=True,
                )
            )
            continue

        mapped = 'prismatic' if jtype_str == 'prismatic' else 'connector_revolute'
        act_idx = len(actuators)
        actuators.append(
            ActuatorMeta(
                name=jname,
                act_type='joint',
                segment_norm=len(actuators) / max(len(parsed_joints), 1),
                side=0.0,
                min_cmd=lo_lim,
                max_cmd=hi_lim,
                anchor_local=tuple(anchor.tolist()),
                axis_local=tuple(axis.tolist()),
                body_id=ba,
                dof_role='prismatic' if mapped == 'prismatic' else 'revolute',
            )
        )
        joints.append(
            JointEdgeSpec(
                name=jname,
                body_a=ba,
                body_b=bb,
                joint_type=mapped,
                anchor_a=tuple(anchor.tolist()),
                anchor_b=(0.0, 0.0, 0.0),
                axis_local=tuple(axis.tolist()),
                actuator_idx=act_idx,
                kp=30.0 if mapped == 'prismatic' else 15.0,
                kd=2.0 if mapped == 'prismatic' else 0.3,
                k_pos=15000.0,
                c_pos=25.0,
                k_align=40.0,
                c_align=0.3,
                tau_max=effort,
                omega_max=vel_lim,
                limits=None if jtype_str == 'continuous' else (lo_lim, hi_lim),
                rel_pose_quat=tuple(jq.tolist()),
                implicit_coupling=True,
            )
        )

    # Optional URDF-Flex <beam> tags
    beams: list[BeamEdgeSpec] = []
    for bnode in root.findall('beam'):
        bname = bnode.attrib.get('name', f'beam_{len(beams)}')
        ba = link_map[bnode.attrib['body_a']]
        bb = link_map[bnode.attrib['body_b']] if bnode.attrib.get('body_b') else -1
        n_elem = int(bnode.attrib.get('n_elem', '4'))
        ca = _parse_vec_f(bnode.attrib.get('clamp_a'), (0.0, 0.0, 0.0))
        pa_w = world_pos[ba] + _quat_rotate_np(world_quat[ba], ca)
        if bb >= 0:
            cb = _parse_vec_f(bnode.attrib.get('clamp_b'), (0.0, 0.0, 0.0))
            pb_w = world_pos[bb] + _quat_rotate_np(world_quat[bb], cb)
        else:
            blen = float(bnode.attrib.get('length', '0.08'))
            bdir = _parse_vec_f(bnode.attrib.get('dir'), (1.0, 0.0, 0.0))
            bdir = bdir / max(float(np.linalg.norm(bdir)), 1e-12)
            pb_w = pa_w + blen * _quat_rotate_np(world_quat[ba], bdir)
        sec = bnode.attrib.get('section', 'circle')
        r_b = float(bnode.attrib.get('radius', '0.002'))
        E_b = float(bnode.attrib.get('E', '200e9'))
        nu_b = float(bnode.attrib.get('nu', '0.3'))
        rho_b = float(bnode.attrib.get('rho', '7850.0'))
        form = bnode.attrib.get('formulation', 'corotational_euler_bernoulli')
        if form in ('der', 'cosserat'):
            form = 'discrete_elastic_rod'
        elif form == 'timoshenko':
            form = 'corotational_timoshenko'
        elif form in ('corotational', 'euler_bernoulli'):
            form = 'corotational_euler_bernoulli'
        beams.append(
            _make_straight_beam(
                bname, ba, bb, pa_w, pb_w, bodies[ba].rest_pose_7d, None if bb < 0 else bodies[bb].rest_pose_7d,
                n_elem, section_type='rect' if sec in ('rect', 'rectangular') else 'circle',
                width_m=float(bnode.attrib.get('width', '0.015')),
                thickness_m=float(bnode.attrib.get('thickness', '0.001')),
                radius_m=r_b,
                youngs_modulus_pa=E_b,
                poisson_ratio=nu_b,
                density_kg_m3=rho_b,
                formulation=form,
            )
        )

    contact_sites: list[ContactSiteSpec] = []
    mesh_colliders: list[MeshColliderSpec] = []
    for i, geoms in enumerate(link_geoms):
        if bodies[i].fixed:
            continue
        for k_g, (gk, dims, c_xyz, c_quat) in enumerate(geoms):
            if gk in ('capsule', 'cylinder'):
                r_c, half_l = float(dims[0]), float(dims[1])
                axis_offset = _quat_rotate_np(c_quat, np.array([0.0, 0.0, half_l], dtype=np.float64))
                endpoints = (c_xyz - axis_offset, c_xyz + axis_offset)
                for end_i, ep in enumerate(endpoints):
                    contact_sites.append(
                        ContactSiteSpec(
                            name=f'{bodies[i].name}_col_{k_g}_{end_i}',
                            owner_body=i,
                            local_pos=tuple(ep.tolist()),
                            contact_mode='isotropic_pad',
                            radius_m=r_c,
                            patch_radius_m=0.5 * r_c,
                            mu_fwd=0.80,
                            mu_rev=0.80,
                            mu_lat=0.80,
                        )
                    )
                mesh_colliders.append(
                    MeshColliderSpec(
                        name=f'{bodies[i].name}_mc_{k_g}',
                        body_id=i,
                        geom_type=gk,
                        dims=(r_c, half_l),
                        local_pose_7d=(*c_xyz.tolist(), *c_quat.tolist()),
                    )
                )
            elif gk == 'box':
                r_c = float(min(dims))
                contact_sites.append(
                    ContactSiteSpec(
                        name=f'{bodies[i].name}_col_{k_g}',
                        owner_body=i,
                        local_pos=tuple(c_xyz.tolist()),
                        contact_mode='isotropic_pad',
                        radius_m=r_c,
                        patch_radius_m=0.5 * r_c,
                        mu_fwd=0.80,
                        mu_rev=0.80,
                        mu_lat=0.80,
                    )
                )
                mesh_colliders.append(
                    MeshColliderSpec(
                        name=f'{bodies[i].name}_mc_{k_g}',
                        body_id=i,
                        geom_type='box',
                        dims=dims,
                        local_pose_7d=(*c_xyz.tolist(), *c_quat.tolist()),
                    )
                )
            else:
                r_c = float(dims[0])
                contact_sites.append(
                    ContactSiteSpec(
                        name=f'{bodies[i].name}_col_{k_g}',
                        owner_body=i,
                        local_pos=tuple(c_xyz.tolist()),
                        contact_mode='isotropic_pad',
                        radius_m=r_c,
                        patch_radius_m=0.5 * r_c,
                        mu_fwd=0.80,
                        mu_rev=0.80,
                        mu_lat=0.80,
                    )
                )

    return RigidFlexGraph(
        name=name,
        bodies=bodies,
        beams=beams,
        tendons=[],
        joints=joints,
        contact_sites=contact_sites,
        actuators=actuators,
        mesh_colliders=mesh_colliders,
        metadata={'source': 'urdf'},
    )


def load_graph_from_mjcf(xml_or_path: str | Path) -> RigidFlexGraph:
    """Parse MuJoCo MJCF XML subset (``<default>``, ``<body>``, ``<joint>``, ``<geom>``, ``<tendon>``, ``<actuator>``)."""
    root = _read_xml_root(xml_or_path)
    name = root.attrib.get('model', 'mjcf_model')
    comp = root.find('compiler')
    angle_scale = 1.0 if (comp is not None and comp.attrib.get('angle', 'degree') == 'radian') else (math.pi / 180.0)
    opt = root.find('option')
    grav = tuple(_parse_vec_f(opt.attrib.get('gravity') if opt is not None else None, (0.0, 0.0, -9.81)).tolist())

    # Parse recursive <default> attribute hierarchy (root + named childclass blocks)
    default_classes: dict[str, dict[str, dict[str, str]]] = {}

    def _collect_defaults(dnode: ET.Element, parent_cfg: dict[str, dict[str, str]]) -> None:
        cfg = {tag: dict(attrs) for tag, attrs in parent_cfg.items()}
        for child in dnode:
            if child.tag != 'default':
                merged = cfg.setdefault(child.tag, {})
                merged.update(child.attrib)
        cname = dnode.attrib.get('class', '__root__')
        default_classes[cname] = cfg
        for sub in dnode.findall('default'):
            _collect_defaults(sub, cfg)

    top_def = root.find('default')
    if top_def is not None:
        _collect_defaults(top_def, {})

    def _merged_attrs(el: ET.Element, cur_class: str | None, tag_override: str | None = None) -> dict[str, str]:
        tag = tag_override or el.tag
        out: dict[str, str] = {}
        root_cfg = default_classes.get('__root__', {}).get(tag)
        if root_cfg:
            out.update(root_cfg)
        if cur_class and cur_class in default_classes:
            cls_cfg = default_classes[cur_class].get(tag)
            if cls_cfg:
                out.update(cls_cfg)
        explicit_cls = el.attrib.get('class')
        if explicit_cls and explicit_cls in default_classes:
            ec_cfg = default_classes[explicit_cls].get(tag)
            if ec_cfg:
                out.update(ec_cfg)
        out.update(el.attrib)
        return out

    def _geom_mass_inertia(gtype: str, size: np.ndarray, ga: dict[str, str]) -> tuple[float, np.ndarray]:
        density = max(float(ga.get('density', '1000.0')), 0.0)
        if gtype == 'sphere':
            r = float(size[0])
            vol = (4.0 / 3.0) * math.pi * r**3
            m = max(float(ga['mass']), 0.0) if 'mass' in ga else max(density * vol, 0.0)
            i_val = 0.4 * m * r * r
            return m, np.array([i_val, i_val, i_val], dtype=np.float64)
        if gtype in ('capsule', 'cylinder'):
            r = float(size[0])
            half_h = float(size[1]) if len(size) > 1 else r
            vol = math.pi * r * r * (2.0 * half_h) + ((4.0 / 3.0) * math.pi * r**3 if gtype == 'capsule' else 0.0)
            m = max(float(ga['mass']), 0.0) if 'mass' in ga else max(density * vol, 0.0)
            l_tot = 2.0 * half_h + (2.0 * r if gtype == 'capsule' else 0.0)
            i_perp = m * (3.0 * r * r + l_tot * l_tot) / 12.0
            i_ax = 0.5 * m * r * r
            return m, np.array([i_perp, i_perp, i_ax], dtype=np.float64)
        if gtype == 'box':
            hx = float(size[0])
            hy = float(size[1]) if len(size) > 1 else hx
            hz = float(size[2]) if len(size) > 2 else hx
            vol = 8.0 * hx * hy * hz
            m = max(float(ga['mass']), 0.0) if 'mass' in ga else max(density * vol, 0.0)
            return m, np.array([m * (hy**2 + hz**2) / 3.0, m * (hx**2 + hz**2) / 3.0, m * (hx**2 + hy**2) / 3.0], dtype=np.float64)
        return 0.0, np.zeros(3, dtype=np.float64)

    bodies: list[RigidBodySpec] = []
    body_map: dict[str, int] = {}
    joints: list[JointEdgeSpec] = []
    joint_map: dict[str, int] = {}
    actuators: list[ActuatorMeta] = []
    contact_sites: list[ContactSiteSpec] = []
    mesh_colliders: list[MeshColliderSpec] = []
    sites_xyz: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}

    def _walk_body(
        bnode: ET.Element,
        parent_idx: int | None,
        p_pos: np.ndarray,
        p_quat: np.ndarray,
        cur_class: str | None = None,
    ) -> None:
        next_class = bnode.attrib.get('childclass', cur_class)
        geom_class = bnode.attrib.get('childclass', cur_class)
        bname = bnode.attrib.get('name', f'body_{len(bodies)}')
        lpos = _parse_vec_f(bnode.attrib.get('pos'), (0.0, 0.0, 0.0))
        if 'quat' in bnode.attrib:
            wxyz = _parse_vec_f(bnode.attrib.get('quat'), (1.0, 0.0, 0.0, 0.0))
            lquat = np.array([wxyz[1], wxyz[2], wxyz[3], wxyz[0]], dtype=np.float64)
            lquat /= max(float(np.linalg.norm(lquat)), 1e-15)
        elif 'euler' in bnode.attrib:
            eu = _parse_vec_f(bnode.attrib.get('euler'), (0.0, 0.0, 0.0)) * angle_scale
            lquat = _quat_from_rpy_np(float(eu[0]), float(eu[1]), float(eu[2]))
        else:
            lquat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

        wpos = p_pos + _quat_rotate_np(p_quat, lpos)
        wquat = _quat_mul_np(p_quat, lquat)
        is_free = (bnode.find('freejoint') is not None) or any(
            j.attrib.get('type') == 'free' for j in bnode.findall('joint')
        )

        # Parse colliding vs visual geoms first (needed both for sites and geom-inferred inertia)
        parsed_geoms: list[tuple[dict[str, str], str, np.ndarray, np.ndarray, np.ndarray, bool, float]] = []
        col_rad = 0.02
        has_col_rad = False
        for gnode in bnode.findall('geom'):
            ga = _merged_attrs(gnode, geom_class, 'geom')
            gtype = ga.get('type', 'sphere').lower()
            size = _parse_vec_f(ga.get('size'), (0.02,))
            gpos = _parse_vec_f(ga.get('pos'), (0.0, 0.0, 0.0))
            if 'fromto' in ga:
                ft = _parse_vec_f(ga.get('fromto'), (0.0, 0.0, 0.0, 0.0, 0.0, -0.1))
                delta_ft = ft[3:] - ft[:3]
                half_ft = 0.5 * float(np.linalg.norm(delta_ft))
                gpos = 0.5 * (ft[:3] + ft[3:])
                if size.size < 2:
                    size = np.array([float(size[0]), half_ft], dtype=np.float64)
                c_pts = [ft[:3], ft[3:]]
            elif gtype in ('capsule', 'cylinder'):
                half_h = float(size[1]) if len(size) > 1 else 0.05
                c_pts = [gpos - np.array([0.0, 0.0, half_h]), gpos + np.array([0.0, 0.0, half_h])]
            else:
                c_pts = [gpos]
            contype = int(float(ga.get('contype', '1')))
            conaffinity = int(float(ga.get('conaffinity', '1')))
            collides = (contype != 0) and (conaffinity != 0)
            fr = _parse_vec_f(ga.get('friction'), (0.80, 0.005, 0.0001))
            mu_g = float(fr[0])
            r_site = float(min(size[:3])) if gtype == 'box' and size.size >= 3 else float(size[0])
            if collides:
                col_rad = max(col_rad, r_site) if has_col_rad else r_site
                has_col_rad = True
            for cp in c_pts:
                parsed_geoms.append((ga, gtype, size, cp, gpos, collides, mu_g))

        mass = 0.25
        idiag = (5e-4, 5e-4, 5e-4)
        imat3 = None
        com_loc = np.zeros(3, dtype=np.float64)
        in_el = bnode.find('inertial')
        if in_el is not None:
            com_loc = _parse_vec_f(in_el.attrib.get('pos'), (0.0, 0.0, 0.0))
            mass = max(float(in_el.attrib.get('mass', '0.25')), 1e-4)
            if 'fullinertia' in in_el.attrib:
                fi = _parse_vec_f(in_el.attrib.get('fullinertia'), (5e-4, 5e-4, 5e-4, 0.0, 0.0, 0.0))
                ixx, iyy, izz = max(float(fi[0]), 1e-8), max(float(fi[1]), 1e-8), max(float(fi[2]), 1e-8)
                ixy = float(fi[3]) if fi.size > 3 else 0.0
                ixz = float(fi[4]) if fi.size > 4 else 0.0
                iyz = float(fi[5]) if fi.size > 5 else 0.0
                idiag = (ixx, iyy, izz)
                imat3 = (ixx, ixy, ixz, ixy, iyy, iyz, ixz, iyz, izz)
            else:
                d = _parse_vec_f(in_el.attrib.get('diaginertia'), (5e-4, 5e-4, 5e-4))
                idiag = (max(float(d[0]), 1e-8), max(float(d[1]), 1e-8), max(float(d[2]), 1e-8))
        else:
            # Infer mass and inertia from geoms using MuJoCo density + parallel-axis theorem
            src_geoms: list[tuple[dict[str, str], str, np.ndarray, np.ndarray]] = []
            seen_g: set[int] = set()
            for gnode in bnode.findall('geom'):
                gid_obj = id(gnode)
                if gid_obj in seen_g:
                    continue
                seen_g.add(gid_obj)
                ga = _merged_attrs(gnode, geom_class, 'geom')
                gtype = ga.get('type', 'sphere').lower()
                size = _parse_vec_f(ga.get('size'), (0.02,))
                gpos = _parse_vec_f(ga.get('pos'), (0.0, 0.0, 0.0))
                if 'fromto' in ga:
                    ft = _parse_vec_f(ga.get('fromto'), (0.0, 0.0, 0.0, 0.0, 0.0, -0.1))
                    gpos = 0.5 * (ft[:3] + ft[3:])
                    if size.size < 2:
                        size = np.array([float(size[0]), 0.5 * float(np.linalg.norm(ft[3:] - ft[:3]))], dtype=np.float64)
                src_geoms.append((ga, gtype, size, gpos))
            m_items = []
            for ga, gtype, size, gpos in src_geoms:
                m_g, i_g = _geom_mass_inertia(gtype, size, ga)
                if m_g > 0.0:
                    m_items.append((m_g, i_g, gpos))
            if m_items:
                m_tot = sum(it[0] for it in m_items)
                com_loc = sum((it[0] * it[2] for it in m_items), np.zeros(3, dtype=np.float64)) / m_tot
                i_tot = np.zeros(3, dtype=np.float64)
                for m_g, i_g, gpos in m_items:
                    d_c = gpos - com_loc
                    i_tot += i_g + m_g * np.array(
                        [d_c[1] ** 2 + d_c[2] ** 2, d_c[0] ** 2 + d_c[2] ** 2, d_c[0] ** 2 + d_c[1] ** 2],
                        dtype=np.float64,
                    )
                mass = max(float(m_tot), 1e-4)
                idiag = (max(float(i_tot[0]), 1e-8), max(float(i_tot[1]), 1e-8), max(float(i_tot[2]), 1e-8))

        bid = len(bodies)
        body_map[bname] = bid
        child_joints = [j for j in bnode.findall('joint') if _merged_attrs(j, geom_class, 'joint').get('type') != 'free']
        is_fixed = (parent_idx is None) and (not is_free) and (not child_joints)
        bodies.append(
            RigidBodySpec(
                name=bname,
                mass_kg=mass,
                inertia_diag=idiag,
                rest_pose_7d=(*wpos.tolist(), *wquat.tolist()),
                fixed=is_fixed,
                collision_radius_m=col_rad,
                inertia_mat3=imat3,
                com_local=tuple(float(v) for v in com_loc),
            )
        )

        for snode in bnode.findall('site'):
            sa = _merged_attrs(snode, geom_class, 'site')
            sname = sa.get('name')
            if sname:
                sloc = _parse_vec_f(sa.get('pos'), (0.0, 0.0, 0.0))
                sw = wpos + _quat_rotate_np(wquat, sloc)
                sites_xyz[sname] = (bid, sloc, sw)

        for k_c, (ga, gtype, size, cp, _gpos, collides, mu_g) in enumerate(parsed_geoms):
            if not collides:
                continue
            r_site = float(min(size[:3])) if gtype == 'box' and size.size >= 3 else float(size[0])
            contact_sites.append(
                ContactSiteSpec(
                    name=f'{bname}_{ga.get("name", gtype)}_{k_c}',
                    owner_body=bid,
                    local_pos=tuple(cp.tolist()),
                    contact_mode='isotropic_pad',
                    radius_m=r_site,
                    patch_radius_m=0.5 * r_site,
                    mu_fwd=mu_g,
                    mu_rev=mu_g,
                    mu_lat=mu_g,
                )
            )
        if has_col_rad:
            # Add MeshCollider entries once per unique geom element
            for g_i, gnode in enumerate(bnode.findall('geom')):
                ga = _merged_attrs(gnode, geom_class, 'geom')
                if int(float(ga.get('contype', '1'))) == 0 or int(float(ga.get('conaffinity', '1'))) == 0:
                    continue
                gtype = ga.get('type', 'sphere').lower()
                size = _parse_vec_f(ga.get('size'), (0.02,))
                gpos = _parse_vec_f(ga.get('pos'), (0.0, 0.0, 0.0))
                if gtype == 'box' and size.size >= 3:
                    mesh_colliders.append(
                        MeshColliderSpec(
                            name=f'{bname}_{ga.get("name", "box")}_mc_{g_i}',
                            body_id=bid,
                            geom_type='box',
                            dims=(float(size[0]), float(size[1]), float(size[2])),
                            local_pose_7d=(*gpos.tolist(), 0.0, 0.0, 0.0, 1.0),
                        )
                    )

        if not is_free:
            eff_parent = parent_idx
            if eff_parent is None and child_joints:
                if 'world' not in body_map:
                    w_id = len(bodies)
                    body_map['world'] = w_id
                    bodies.append(
                        RigidBodySpec(
                            name='world',
                            mass_kg=1.0,
                            inertia_diag=(1e-2, 1e-2, 1e-2),
                            rest_pose_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
                            fixed=True,
                            collision_radius_m=0.01,
                        )
                    )
                eff_parent = body_map['world']
            if eff_parent is not None:
                for jnode in child_joints:
                    ja = _merged_attrs(jnode, geom_class, 'joint')
                    jname = ja.get('name', f'joint_{len(joints)}')
                    jtype_m = ja.get('type', 'hinge').lower()
                    axis = _parse_vec_f(ja.get('axis'), (0.0, 0.0, 1.0))
                    axis /= max(float(np.linalg.norm(axis)), 1e-12)
                    # Rotate child-body-frame joint axis into parent-body frame
                    axis_a = _quat_rotate_np(lquat, axis)
                    jpos = _parse_vec_f(ja.get('pos'), (0.0, 0.0, 0.0))
                    anchor_a = lpos + _quat_rotate_np(lquat, jpos)
                    lim = None
                    if 'range' in ja:
                        rv = _parse_vec_f(ja.get('range'), (-90.0, 90.0))
                        sc = 1.0 if jtype_m == 'slide' else angle_scale
                        lim = (float(rv[0] * sc), float(rv[1] * sc))
                    mapped = 'prismatic' if jtype_m == 'slide' else ('spherical' if jtype_m == 'ball' else 'connector_revolute')
                    jid = len(joints)
                    joint_map[jname] = jid
                    joints.append(
                        JointEdgeSpec(
                            name=jname,
                            body_a=eff_parent,
                            body_b=bid,
                            joint_type=mapped,
                            anchor_a=tuple(anchor_a.tolist()),
                            anchor_b=tuple(jpos.tolist()),
                            axis_local=tuple(axis_a.tolist()),
                            actuator_idx=-1,
                            kp=15.0,
                            kd=float(ja.get('damping', '0.3')),
                            k_pos=15000.0,
                            c_pos=25.0,
                            k_align=40.0,
                            c_align=0.3,
                            tau_max=10.0,
                            omega_max=8.0,
                            limits=lim,
                            rel_pose_quat=tuple(lquat.tolist()),
                            implicit_coupling=True,
                        )
                    )

        for child in bnode.findall('body'):
            _walk_body(child, bid, wpos, wquat, next_class)

    wb = root.find('worldbody')
    if wb is not None:
        for top_b in wb.findall('body'):
            _walk_body(top_b, None, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), None)

    tendons: list[TendonEdgeSpec] = []
    tendon_map: dict[str, int] = {}
    tnode = root.find('tendon')
    if tnode is not None:
        for sp in tnode.findall('spatial'):
            ta = _merged_attrs(sp, None, 'tendon')
            tname = ta.get('name', f'tendon_{len(tendons)}')
            wps = [sites_xyz[el.attrib['site']] for el in sp.findall('site') if el.attrib.get('site') in sites_xyz]
            if len(wps) >= 2:
                aid = len(actuators)
                actuators.append(ActuatorMeta(name=tname, act_type='tendon', segment_norm=1.0, side=0.0, min_cmd=-0.1, max_cmd=0.1))
                tot_l = sum(
                    float(np.linalg.norm(wps[k + 1][2] - wps[k][2]))
                    for k in range(len(wps) - 1)
                )
                tid = len(tendons)
                tendon_map[tname] = tid
                tendons.append(
                    TendonEdgeSpec(
                        name=tname,
                        waypoints=[(b_i, tuple(lp.tolist())) for b_i, lp, _ in wps],
                        actuator_idx=aid,
                        drive_mode='linear',
                        rest_length_m=tot_l,
                        slack_m=0.0,
                        stiffness_n_m=float(ta.get('stiffness', '1000.0')),
                        damping_ns_m=float(ta.get('damping', '1.0')),
                    )
                )

    anode = root.find('actuator')
    if anode is not None:
        for act in anode:
            aa = _merged_attrs(act, None, act.tag)
            jref = aa.get('joint')
            tref = aa.get('tendon')
            if jref and jref in joint_map:
                jt = joints[joint_map[jref]]
                if jt.actuator_idx < 0:
                    jt.actuator_idx = len(actuators)
                    lo, hi = jt.limits if jt.limits is not None else (-1.5, 1.5)
                    actuators.append(
                        ActuatorMeta(
                            name=aa.get('name', jref),
                            act_type='joint',
                            segment_norm=len(actuators) / max(len(joints), 1),
                            side=0.0,
                            min_cmd=lo,
                            max_cmd=hi,
                            anchor_local=jt.anchor_a,
                            axis_local=jt.axis_local,
                            body_id=jt.body_a,
                            dof_role='prismatic' if jt.joint_type == 'prismatic' else 'revolute',
                        )
                    )
                if 'kp' in aa:
                    jt.kp = float(aa['kp'])
                if 'kv' in aa:
                    jt.kd = float(aa['kv'])
                if 'forcerange' in aa:
                    fr = _parse_vec_f(aa['forcerange'], (-10.0, 10.0))
                    jt.tau_max = float(np.max(np.abs(fr)))
            elif tref and tref in tendon_map:
                tid = tendon_map[tref]
                if 'forcerange' in aa:
                    fr = _parse_vec_f(aa['forcerange'], (-5.0, 5.0))
                    tendons[tid].torque_limit_nm = float(np.max(np.abs(fr)))

    return RigidFlexGraph(
        name=name,
        bodies=bodies,
        beams=[],
        tendons=tendons,
        joints=joints,
        contact_sites=contact_sites,
        actuators=actuators,
        mesh_colliders=mesh_colliders,
        gravity=grav,
        metadata={'source': 'mjcf'},
    )
