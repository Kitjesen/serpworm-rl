"""Built-in standard robotics asset zoo (zero external downloads).

Six iconic benchmarks, each defined once as a compact kinematic/inertial specification and emitted as
real URDF / MJCF text (``export_zoo_urdf`` / ``export_zoo_mjcf``). ``load_zoo_robot`` parses that text with the
industrial importers, so the zoo exercises exactly the same code path as vendor files.

========================  ======================================================  =====  =====
name                      description                                              n_act  n_v
========================  ======================================================  =====  =====
``unitree_go2``           12-DoF rigid quadruped (floating base)                    12     18
``unitree_g1``            23-DoF humanoid: 2x6 legs + waist yaw + 2x5 arms          23     29
``franka_panda``          7-DoF arm + 2-finger gripper (``<mimic>`` finger 2)        8      9
``allegro_hand``          16-DoF 4-finger anthropomorphic hand                      16     16
``fourbar_quadruped``     closed-loop 4-bar parallel-leg quadruped (``connect``)     8     22
``serpworm_v9``           5-segment / 40-strip rigid-flexible SerpWorm graph         -      -
========================  ======================================================  =====  =====

Kinematic chains, joint limits, torque limits and link masses follow the public vendor descriptions; link
inertia tensors are derived from link bounding boxes / capsules about the vendor COM (Panda uses the published
full inertia tensors including off-diagonal products).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Sequence

import numpy as np

from flexgraph.assets_zoo.importers import (
    AssetBundle,
    _mat_to_quat,
    _mat_to_rpy,
    _min_rotation_z_to,
    _quat_to_mat,
    load_industrial_mjcf,
    load_industrial_urdf,
)
from flexgraph.graph import RigidFlexGraph

__all__ = [
    'ZOO_ROBOTS',
    'export_zoo_mjcf',
    'export_zoo_urdf',
    'list_zoo_robots',
    'load_zoo_robot',
    'zoo_info',
]


# ---------------------------------------------------------------------------
# Compact spec + inertia helpers
# ---------------------------------------------------------------------------
@dataclass
class _ZGeom:
    kind: str  # sphere | capsule | box
    name: str
    a: tuple[float, float, float]  # sphere/box centre, capsule p_a
    b: tuple[float, float, float] | None = None  # capsule p_b
    size: tuple[float, ...] = (0.02,)  # sphere/capsule radius, or box half extents
    mu: float = 0.8


@dataclass
class _ZLink:
    name: str
    mass: float
    com: tuple[float, float, float]
    I: np.ndarray  # 3x3 about COM in the link frame
    geoms: list[_ZGeom] = field(default_factory=list)


@dataclass
class _ZJoint:
    name: str
    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    kind: str = 'revolute'  # revolute | prismatic | continuous | fixed
    lower: float = 0.0
    upper: float = 0.0
    effort: float = 100.0
    velocity: float = 30.0
    damping: float = 0.0
    armature: float = 0.0
    kp: float | None = None
    kd: float | None = None
    default: float = 0.0
    mimic: tuple[str, float, float] | None = None
    passive: bool = False


@dataclass
class _ZSpec:
    name: str
    floating: bool
    links: list[_ZLink] = field(default_factory=list)
    joints: list[_ZJoint] = field(default_factory=list)
    loops: list[dict[str, Any]] = field(default_factory=list)
    root_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    timestep: float = 0.005
    importer_opts: dict[str, Any] = field(default_factory=dict)

    @property
    def root(self) -> str:
        return self.links[0].name


def _box_I(m: float, dims: Sequence[float]) -> np.ndarray:
    x, y, z = (float(v) for v in dims)
    return np.diag([m * (y * y + z * z) / 12.0, m * (x * x + z * z) / 12.0, m * (x * x + y * y) / 12.0])


def _cap_I(m: float, r: float, length: float, axis: int = 2) -> np.ndarray:
    """Solid cylinder-ish inertia of a capsule of cylinder length ``length`` along ``axis``."""
    i_ax = 0.5 * m * r * r
    i_pp = m * (3.0 * r * r + (length + 2.0 * r) ** 2 * 0.5) / 12.0
    d = [i_pp, i_pp, i_pp]
    d[axis] = i_ax
    return np.diag(d)


def _sym(xx: float, xy: float, xz: float, yy: float, yz: float, zz: float) -> np.ndarray:
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=np.float64)


def _fmt(vals: Sequence[float]) -> str:
    return ' '.join(f'{float(v):.15g}' for v in vals)


# ---------------------------------------------------------------------------
# XML emitters
# ---------------------------------------------------------------------------
def _emit_urdf(spec: _ZSpec) -> str:
    out = [f'<?xml version="1.0"?>', f'<robot name="{spec.name}">']
    if not spec.floating:
        out.append(f'  <fixed_base link="{spec.root}"/>')
    for ln in spec.links:
        out.append(f'  <link name="{ln.name}">')
        I = ln.I
        out.append('    <inertial>')
        out.append(f'      <origin xyz="{_fmt(ln.com)}" rpy="0 0 0"/>')
        out.append(f'      <mass value="{ln.mass:.15g}"/>')
        out.append(
            f'      <inertia ixx="{I[0,0]:.15g}" ixy="{I[0,1]:.15g}" ixz="{I[0,2]:.15g}" '
            f'iyy="{I[1,1]:.15g}" iyz="{I[1,2]:.15g}" izz="{I[2,2]:.15g}"/>'
        )
        out.append('    </inertial>')
        for g in ln.geoms:
            out.append(f'    <collision name="{g.name}" mu="{g.mu:.6g}">')
            if g.kind == 'sphere':
                out.append(f'      <origin xyz="{_fmt(g.a)}" rpy="0 0 0"/>')
                out.append(f'      <geometry><sphere radius="{g.size[0]:.15g}"/></geometry>')
            elif g.kind == 'capsule':
                pa, pb = np.asarray(g.a), np.asarray(g.b)
                c = 0.5 * (pa + pb)
                rpy = _mat_to_rpy(_min_rotation_z_to(pb - pa))
                out.append(f'      <origin xyz="{_fmt(c)}" rpy="{_fmt(rpy)}"/>')
                out.append(
                    f'      <geometry><capsule radius="{g.size[0]:.15g}" length="{float(np.linalg.norm(pb - pa)):.15g}"/></geometry>'
                )
            else:
                out.append(f'      <origin xyz="{_fmt(g.a)}" rpy="0 0 0"/>')
                out.append(f'      <geometry><box size="{_fmt([2.0 * s for s in g.size])}"/></geometry>')
            out.append('    </collision>')
        out.append('  </link>')
    for j in spec.joints:
        out.append(f'  <joint name="{j.name}" type="{j.kind}">')
        out.append(f'    <parent link="{j.parent}"/>')
        out.append(f'    <child link="{j.child}"/>')
        out.append(f'    <origin xyz="{_fmt(j.xyz)}" rpy="{_fmt(j.rpy)}"/>')
        if j.kind != 'fixed':
            out.append(f'    <axis xyz="{_fmt(j.axis)}"/>')
            if j.kind == 'continuous':
                out.append(f'    <limit effort="{j.effort:.15g}" velocity="{j.velocity:.15g}"/>')
            else:
                out.append(
                    f'    <limit lower="{j.lower:.15g}" upper="{j.upper:.15g}" effort="{j.effort:.15g}" velocity="{j.velocity:.15g}"/>'
                )
            dyn = f'damping="{j.damping:.15g}" armature="{j.armature:.15g}"'
            if j.kp is not None:
                dyn += f' kp="{j.kp:.15g}"'
            if j.kd is not None:
                dyn += f' kd="{j.kd:.15g}"'
            if j.passive:
                dyn += ' passive="true"'
            out.append(f'    <dynamics {dyn}/>')
            if j.mimic is not None:
                out.append(
                    f'    <mimic joint="{j.mimic[0]}" multiplier="{j.mimic[1]:.15g}" offset="{j.mimic[2]:.15g}"/>'
                )
        out.append('  </joint>')
    for lp in spec.loops:
        out.append(f'  <loop_joint name="{lp["name"]}" type="{lp["kind"]}">')
        out.append(f'    <link1 link="{lp["link1"]}" xyz="{_fmt(lp["xyz1"])}"/>')
        out.append(f'    <link2 link="{lp["link2"]}" xyz="{_fmt(lp["xyz2"])}"/>')
        out.append('  </loop_joint>')
    out.append('  <default_pose>')
    for j in spec.joints:
        if j.kind != 'fixed' and abs(j.default) > 0.0:
            out.append(f'    <joint name="{j.name}" value="{j.default:.15g}"/>')
    out.append('  </default_pose>')
    out.append('</robot>')
    return '\n'.join(out) + '\n'


def _emit_mjcf(spec: _ZSpec, root_height: float | None = None) -> str:
    children: dict[str, list[_ZJoint]] = {}
    for j in spec.joints:
        children.setdefault(j.parent, []).append(j)
    links = {ln.name: ln for ln in spec.links}
    out = [f'<mujoco model="{spec.name}">']
    out.append('  <compiler angle="radian" eulerseq="XYZ"/>')
    out.append(f'  <option timestep="{spec.timestep:g}" gravity="0 0 -9.81"/>')
    out.append('  <worldbody>')

    def body_xml(lname: str, j: _ZJoint | None, ind: int) -> None:
        ln = links[lname]
        pad = '  ' * ind
        if j is None:
            pos = list(spec.root_xyz)
            if spec.floating:
                pos[2] = float(root_height) if root_height is not None else pos[2]
            out.append(f'{pad}<body name="{lname}" pos="{_fmt(pos)}">')
            if spec.floating:
                out.append(f'{pad}  <freejoint name="{lname}_free"/>')
        else:
            out.append(f'{pad}<body name="{lname}" pos="{_fmt(j.xyz)}" euler="{_fmt(j.rpy)}">')
            if j.kind != 'fixed':
                typ = 'slide' if j.kind == 'prismatic' else 'hinge'
                rng = '' if j.kind == 'continuous' else f' range="{j.lower:.15g} {j.upper:.15g}"'
                out.append(
                    f'{pad}  <joint name="{j.name}" type="{typ}" axis="{_fmt(j.axis)}"{rng} '
                    f'damping="{j.damping:.15g}" armature="{j.armature:.15g}"/>'
                )
        I = ln.I
        out.append(
            f'{pad}  <inertial pos="{_fmt(ln.com)}" mass="{ln.mass:.15g}" '
            f'fullinertia="{I[0,0]:.15g} {I[1,1]:.15g} {I[2,2]:.15g} {I[0,1]:.15g} {I[0,2]:.15g} {I[1,2]:.15g}"/>'
        )
        for g in ln.geoms:
            fr = f'friction="{g.mu:.6g} 0.005 0.0001"'
            if g.kind == 'sphere':
                out.append(f'{pad}  <geom name="{g.name}" type="sphere" size="{g.size[0]:.15g}" pos="{_fmt(g.a)}" {fr}/>')
            elif g.kind == 'capsule':
                out.append(
                    f'{pad}  <geom name="{g.name}" type="capsule" size="{g.size[0]:.15g}" '
                    f'fromto="{_fmt(g.a)} {_fmt(g.b)}" {fr}/>'
                )
            else:
                out.append(f'{pad}  <geom name="{g.name}" type="box" size="{_fmt(g.size)}" pos="{_fmt(g.a)}" {fr}/>')
        for cj in children.get(lname, []):
            body_xml(cj.child, cj, ind + 1)
        out.append(f'{pad}</body>')

    body_xml(spec.root, None, 2)
    out.append('  </worldbody>')
    eq: list[str] = []
    for j in spec.joints:
        if j.mimic is not None:
            eq.append(
                f'    <joint name="mimic_{j.name}" joint1="{j.name}" joint2="{j.mimic[0]}" '
                f'polycoef="{j.mimic[2]:.15g} {j.mimic[1]:.15g} 0 0 0"/>'
            )
    for lp in spec.loops:
        eq.append(f'    <connect name="{lp["name"]}" body1="{lp["link1"]}" body2="{lp["link2"]}" anchor="{_fmt(lp["xyz1"])}"/>')
    if eq:
        out.append('  <equality>')
        out.extend(eq)
        out.append('  </equality>')
    mimic_f = {j.name for j in spec.joints if j.mimic is not None}
    acts = [j for j in spec.joints if j.kind != 'fixed' and not j.passive and j.name not in mimic_f]
    out.append('  <actuator>')
    for j in acts:
        kp = j.kp if j.kp is not None else 25.0
        kv = j.kd if j.kd is not None else 0.5
        cr = f' ctrlrange="{j.lower:.15g} {j.upper:.15g}"' if j.kind != 'continuous' else ''
        out.append(
            f'    <position name="{j.name}" joint="{j.name}" kp="{kp:.15g}" kv="{kv:.15g}" '
            f'forcerange="{-j.effort:.15g} {j.effort:.15g}"{cr}/>'
        )
    out.append('  </actuator>')
    qpos: list[float] = []
    if spec.floating:
        h = float(root_height) if root_height is not None else spec.root_xyz[2]
        qpos += [spec.root_xyz[0], spec.root_xyz[1], h, 1.0, 0.0, 0.0, 0.0]
    qpos += [j.default for j in spec.joints if j.kind != 'fixed']
    out.append(f'  <keyframe><key name="home" qpos="{_fmt(qpos)}"/></keyframe>')
    out.append('</mujoco>')
    return '\n'.join(out) + '\n'


# ---------------------------------------------------------------------------
# Robot 1: Unitree Go2 (derived from the shipped rigid-quadruped archetype so trained policies stay valid)
# ---------------------------------------------------------------------------
def _spec_from_graph(graph: RigidFlexGraph, floating: bool) -> _ZSpec:
    caps = graph.metadata.get('capsule_colliders', [])
    by_body: dict[int, list[_ZGeom]] = {}
    for c in caps:
        pa, pb = tuple(c['p_a']), tuple(c.get('p_b', c['p_a']))
        if np.linalg.norm(np.subtract(pa, pb)) < 1e-9:
            g = _ZGeom('sphere', c['name'], pa, None, (float(c['radius_m']),), float(c.get('mu', 0.8)))
        else:
            g = _ZGeom('capsule', c['name'], pa, pb, (float(c['radius_m']),), float(c.get('mu', 0.8)))
        by_body.setdefault(int(c['body_id']), []).append(g)
    spec = _ZSpec(name=graph.name, floating=floating)
    for i, b in enumerate(graph.bodies):
        I = np.asarray(b.inertia_mat3, dtype=np.float64).reshape(3, 3) if b.inertia_mat3 else np.diag(b.inertia_diag)
        spec.links.append(_ZLink(b.name, float(b.mass_kg), tuple(b.com_local), I, by_body.get(i, [])))
    dpos = graph.metadata.get('default_joint_pos', {})
    for jt in graph.joints:
        Rr = _quat_to_mat(jt.rel_pose_quat)
        ax = Rr.T @ np.asarray(jt.axis_local)
        lo, hi = jt.limits if jt.limits is not None else (-math.pi, math.pi)
        spec.joints.append(
            _ZJoint(
                name=jt.name, parent=graph.bodies[jt.body_a].name, child=graph.bodies[jt.body_b].name,
                xyz=tuple(jt.anchor_a), rpy=_mat_to_rpy(Rr), axis=tuple(float(v) for v in ax),
                kind='revolute' if jt.limits is not None else 'continuous', lower=float(lo), upper=float(hi),
                effort=float(jt.tau_max), velocity=float(jt.omega_max), kp=float(jt.kp), kd=float(jt.kd),
                default=float(dpos.get(jt.name, 0.0)),
            )
        )
    return spec


def _spec_go2(**kw: Any) -> _ZSpec:
    from flexgraph.featherstone import build_go2_rigid_quadruped_graph

    kw.pop('kp_scale', None)
    g = build_go2_rigid_quadruped_graph(**kw)
    return _spec_from_graph(g, floating=True)


# ---------------------------------------------------------------------------
# Robot 2: Unitree G1 (23-DoF)
# ---------------------------------------------------------------------------
def _spec_g1(kp_scale: float = 1.0, **_: Any) -> _ZSpec:
    sp = _ZSpec(name='unitree_g1', floating=True, root_xyz=(0.0, 0.0, 0.8), timestep=0.005)
    sp.importer_opts = {'default_armature': 0.01}

    def link(name, m, com, dims, geoms=()):
        sp.links.append(_ZLink(name, m, tuple(com), _box_I(m, dims), list(geoms)))

    link('pelvis', 3.813, (0.0, 0.0, -0.07605), (0.12, 0.25, 0.15),
         [_ZGeom('capsule', 'pelvis_cap', (0.0, -0.075, -0.05), (0.0, 0.075, -0.05), (0.075,), 0.8)])
    pose = {'hip_pitch': -0.1, 'knee': 0.3, 'ankle_pitch': -0.2}
    gains = {'hip_pitch': (100.0, 2.0), 'hip_roll': (100.0, 2.0), 'hip_yaw': (100.0, 2.0),
             'knee': (150.0, 4.0), 'ankle_pitch': (40.0, 2.0), 'ankle_roll': (40.0, 2.0)}
    for side, s in (('left', 1.0), ('right', -1.0)):
        def lj(nm, par, ch, xyz, rpy, axis, lo, hi, eff, vel, kp, kd, default=0.0):
            if s < 0 and axis != (0.0, 1.0, 0.0):  # mirror roll / yaw limits
                lo, hi = -hi, -lo
            sp.joints.append(
                _ZJoint(f'{side}_{nm}_joint', par, ch, (xyz[0], s * xyz[1], xyz[2]),
                        (s * rpy[0], rpy[1], s * rpy[2]), axis, 'revolute', lo, hi, eff, vel,
                        damping=0.1, armature=0.01, kp=kp * kp_scale, kd=kd, default=default)
            )

        def ll(nm, m, com, dims, geoms=()):
            link(f'{side}_{nm}_link', m, (com[0], s * com[1], com[2]), dims, geoms)

        P = 'pelvis'
        ll('hip_pitch', 1.35, (0.002741, 0.047791, -0.02606), (0.08, 0.08, 0.12))
        lj('hip_pitch', P, f'{side}_hip_pitch_link', (0, 0.064452, -0.1027), (0, 0, 0), (0.0, 1.0, 0.0),
           -2.5307, 2.8798, 88.0, 32.0, *gains['hip_pitch'], default=pose['hip_pitch'])
        ll('hip_roll', 1.52, (0.029812, -0.001045, -0.087934), (0.10, 0.10, 0.15))
        lj('hip_roll', f'{side}_hip_pitch_link', f'{side}_hip_roll_link', (0, 0.052, -0.030465),
           (0, -0.1749, 0), (1.0, 0.0, 0.0), -0.5236, 2.9671, 139.0, 20.0, *gains['hip_roll'])
        ll('hip_yaw', 1.702, (-0.057709, -0.010981, -0.15078), (0.10, 0.10, 0.25),
           [_ZGeom('capsule', f'{side}_thigh_cap', (0.0, 0.0, -0.02), (-0.075, 0.0, -0.15), (0.05,), 0.8)])
        lj('hip_yaw', f'{side}_hip_roll_link', f'{side}_hip_yaw_link', (0.025001, 0, -0.12412),
           (0, 0, 0), (0.0, 0.0, 1.0), -2.7576, 2.7576, 88.0, 32.0, *gains['hip_yaw'])
        ll('knee', 1.932, (0.005457, 0.003964, -0.12074), (0.08, 0.08, 0.30),
           [_ZGeom('capsule', f'{side}_shank_cap', (0.0, 0.0, -0.03), (0.0, 0.0, -0.26), (0.04,), 0.8)])
        lj('knee', f'{side}_hip_yaw_link', f'{side}_knee_link', (-0.078273, 0.0021489, -0.17734),
           (0, 0.1749, 0), (0.0, 1.0, 0.0), -0.087267, 2.8798, 139.0, 20.0, *gains['knee'], default=pose['knee'])
        ll('ankle_pitch', 0.074, (-0.007269, 0.0, 0.011137), (0.04, 0.04, 0.04))
        lj('ankle_pitch', f'{side}_knee_link', f'{side}_ankle_pitch_link', (0, -9.4445e-05, -0.30001),
           (0, 0, 0), (0.0, 1.0, 0.0), -0.87267, 0.5236, 50.0, 37.0, *gains['ankle_pitch'], default=pose['ankle_pitch'])
        feet = [
            _ZGeom('sphere', f'{side}_foot_{k}', (px, s * py, -0.03), None, (0.005,), 1.0)
            for k, (px, py) in enumerate(((-0.05, 0.025), (-0.05, -0.025), (0.12, 0.03), (0.12, -0.03)))
        ]
        ll('ankle_roll', 0.608, (0.026505, 0.0, -0.016425), (0.20, 0.09, 0.04), feet)
        lj('ankle_roll', f'{side}_ankle_pitch_link', f'{side}_ankle_roll_link', (0, 0, -0.017558),
           (0, 0, 0), (1.0, 0.0, 0.0), -0.2618, 0.2618, 50.0, 37.0, *gains['ankle_roll'])

    link('torso_link', 7.818, (0.002, 0.0, 0.13), (0.14, 0.28, 0.30),
         [_ZGeom('capsule', 'torso_cap', (0.0, 0.0, 0.04), (0.0, 0.0, 0.26), (0.10,), 0.8)])
    sp.joints.append(_ZJoint('waist_yaw_joint', 'pelvis', 'torso_link', (-0.0039635, 0.0, 0.044), (0, 0, 0),
                             (0.0, 0.0, 1.0), 'revolute', -2.618, 2.618, 88.0, 32.0, 0.1, 0.01, 100.0 * kp_scale, 2.0))
    arm_pose = {'shoulder_pitch': 0.3, 'shoulder_roll': 0.25, 'elbow': 0.97, 'wrist_roll': 0.15}
    for side, s in (('left', 1.0), ('right', -1.0)):
        def aj(nm, par, ch, xyz, rpy, axis, lo, hi, kp, kd, default=0.0, eff=25.0, vel=37.0):
            if s < 0 and axis != (0.0, 1.0, 0.0):
                lo, hi = -hi, -lo
            sp.joints.append(
                _ZJoint(f'{side}_{nm}_joint', par, ch, (xyz[0], s * xyz[1], xyz[2]),
                        (s * rpy[0], rpy[1], s * rpy[2]), axis, 'revolute', lo, hi, eff, vel,
                        damping=0.1, armature=0.01, kp=kp * kp_scale, kd=kd, default=default)
            )

        def al(nm, m, com, dims, geoms=()):
            link(f'{side}_{nm}_link', m, (com[0], s * com[1], com[2]), dims, geoms)

        al('shoulder_pitch', 0.718, (0.0, 0.035892, -0.011628), (0.06, 0.06, 0.09))
        aj('shoulder_pitch', 'torso_link', f'{side}_shoulder_pitch_link', (0.0039563, 0.10022, 0.24778),
           (0.27931, 5.4949e-05, -0.00019159), (0.0, 1.0, 0.0), -3.0892, 2.6704, 40.0, 1.0,
           default=arm_pose['shoulder_pitch'])
        al('shoulder_roll', 0.643, (-0.000227, 0.00727, -0.063243), (0.06, 0.06, 0.12))
        aj('shoulder_roll', f'{side}_shoulder_pitch_link', f'{side}_shoulder_roll_link', (0, 0.038, -0.013831),
           (-0.27925, 0, 0), (1.0, 0.0, 0.0), -1.5882, 2.2515, 40.0, 1.0, default=s * arm_pose['shoulder_roll'])
        al('shoulder_yaw', 0.734, (0.010773, -0.002949, -0.072009), (0.06, 0.06, 0.12))
        aj('shoulder_yaw', f'{side}_shoulder_roll_link', f'{side}_shoulder_yaw_link', (0, 0.00624, -0.1032),
           (0, 0, 0), (0.0, 0.0, 1.0), -2.618, 2.618, 40.0, 1.0)
        al('elbow', 0.6, (0.064956, 0.004454, -0.010062), (0.12, 0.06, 0.06),
           [_ZGeom('capsule', f'{side}_forearm_cap', (0.0, 0.0, 0.0), (0.09, s * 0.003, -0.008), (0.03,), 0.8)])
        aj('elbow', f'{side}_shoulder_yaw_link', f'{side}_elbow_link', (0.015783, 0, -0.080518), (0, 0, 0),
           (0.0, 1.0, 0.0), -1.0472, 2.0944, 40.0, 1.0, default=arm_pose['elbow'])
        al('wrist_roll', 0.485, (0.0708244, 0.000191745, -0.00161742), (0.18, 0.06, 0.06),
           [_ZGeom('capsule', f'{side}_hand_cap', (0.03, 0.0, 0.0), (0.16, 0.0, 0.0), (0.035,), 0.8)])
        aj('wrist_roll', f'{side}_elbow_link', f'{side}_wrist_roll_link', (0.1, 0.00188791, -0.00805686), (0, 0, 0),
           (1.0, 0.0, 0.0), -1.972222054, 1.972222054, 20.0, 0.5, default=arm_pose['wrist_roll'], eff=25.0)
    return sp


# ---------------------------------------------------------------------------
# Robot 3: Franka Emika Panda + parallel gripper (finger 2 mimics finger 1)
# ---------------------------------------------------------------------------
def _spec_panda(**_: Any) -> _ZSpec:
    sp = _ZSpec(name='franka_panda', floating=False, root_xyz=(0.0, 0.0, 0.0), timestep=0.002)
    sp.importer_opts = {'default_armature': 0.05}
    L = sp.links
    L.append(_ZLink('panda_link0', 0.629769, (-0.041018, -0.00014, 0.049974),
                    _sym(0.00315, 8.2904e-7, 0.00015, 0.00388, 8.2299e-6, 0.004285)))
    L.append(_ZLink('panda_link1', 4.970684, (3.875e-3, 2.081e-3, -0.1750),
                    _sym(0.70337, -0.000139, 0.006772, 0.70661, 0.019169, 0.0091170),
                    [_ZGeom('capsule', 'panda_link1_cap', (0.0, 0.0, -0.16), (0.0, 0.0, 0.0), (0.065,), 0.8)]))
    L.append(_ZLink('panda_link2', 0.646926, (-3.141e-3, -2.872e-2, 3.495e-3),
                    _sym(0.0079620, -0.003925, 0.010254, 0.028110, 0.000704, 0.025995),
                    [_ZGeom('capsule', 'panda_link2_cap', (0.0, -0.1, 0.0), (0.0, 0.0, 0.0), (0.06,), 0.8)]))
    L.append(_ZLink('panda_link3', 3.228604, (2.7518e-2, 3.9252e-2, -6.6502e-2),
                    _sym(0.037242, -0.004761, -0.011396, 0.036155, -0.012805, 0.010830),
                    [_ZGeom('capsule', 'panda_link3_cap', (0.0, 0.0, -0.12), (0.0, 0.0, 0.0), (0.055,), 0.8)]))
    L.append(_ZLink('panda_link4', 3.587895, (-5.317e-2, 1.04419e-1, 2.7454e-2),
                    _sym(0.025853, 0.007796, -0.001332, 0.019552, 0.008641, 0.028323),
                    [_ZGeom('capsule', 'panda_link4_cap', (0.0, 0.07, 0.0), (-0.05, 0.12, 0.0), (0.055,), 0.8)]))
    L.append(_ZLink('panda_link5', 1.225946, (-1.1953e-2, 4.1065e-2, -3.8437e-2),
                    _sym(0.035549, -0.002117, -0.004037, 0.029474, 0.000229, 0.008627),
                    [_ZGeom('capsule', 'panda_link5_cap', (0.0, 0.0, -0.2), (0.0, 0.0, 0.0), (0.045,), 0.8)]))
    L.append(_ZLink('panda_link6', 1.666555, (6.0149e-2, -1.4117e-2, -1.0517e-2),
                    _sym(0.0019637, 0.000109, -0.001158, 0.0043035, 0.000341, 0.005433),
                    [_ZGeom('capsule', 'panda_link6_cap', (0.0, 0.0, 0.0), (0.08, 0.0, 0.0), (0.045,), 0.8)]))
    L.append(_ZLink('panda_link7', 0.735522, (1.0517e-2, -4.252e-3, 6.1597e-2),
                    _sym(0.012516, -0.000428, -0.001196, 0.010027, -0.000741, 0.004815),
                    [_ZGeom('capsule', 'panda_link7_cap', (0.0, 0.0, 0.0), (0.0, 0.0, 0.08), (0.04,), 0.8)]))
    L.append(_ZLink('panda_hand', 0.73, (-0.01, 0.0, 0.03), _sym(0.001, 0.0, 0.0, 0.0025, 0.0, 0.0017),
                    [_ZGeom('box', 'panda_hand_box', (0.0, 0.0, 0.04), None, (0.02, 0.1, 0.03), 0.8)]))
    for nm in ('panda_leftfinger', 'panda_rightfinger'):
        L.append(_ZLink(nm, 0.015, (0.0, 0.0, 0.0258), _sym(2.3749e-6, 0.0, 0.0, 2.3749e-6, 0.0, 7.5e-7),
                        [_ZGeom('box', f'{nm}_pad', (0.0, 0.0, 0.0258), None, (0.0095, 0.0095, 0.0125), 1.0)]))
    hp = math.pi / 2
    arm_q = (0.0, -0.785398163397, 0.0, -2.35619449019, 0.0, 1.57079632679, 0.785398163397)
    tab = [
        ('panda_joint1', 'panda_link0', 'panda_link1', (0, 0, 0.333), (0, 0, 0), -2.8973, 2.8973, 87.0, 2.175, 600.0, 50.0),
        ('panda_joint2', 'panda_link1', 'panda_link2', (0, 0, 0), (-hp, 0, 0), -1.7628, 1.7628, 87.0, 2.175, 600.0, 50.0),
        ('panda_joint3', 'panda_link2', 'panda_link3', (0, -0.316, 0), (hp, 0, 0), -2.8973, 2.8973, 87.0, 2.175, 600.0, 50.0),
        ('panda_joint4', 'panda_link3', 'panda_link4', (0.0825, 0, 0), (hp, 0, 0), -3.0718, -0.0698, 87.0, 2.175, 600.0, 20.0),
        ('panda_joint5', 'panda_link4', 'panda_link5', (-0.0825, 0.384, 0), (-hp, 0, 0), -2.8973, 2.8973, 12.0, 2.61, 250.0, 20.0),
        ('panda_joint6', 'panda_link5', 'panda_link6', (0, 0, 0), (hp, 0, 0), -0.0175, 3.7525, 12.0, 2.61, 150.0, 20.0),
        ('panda_joint7', 'panda_link6', 'panda_link7', (0.088, 0, 0), (hp, 0, 0), -2.8973, 2.8973, 12.0, 2.61, 50.0, 10.0),
    ]
    for (nm, par, ch, xyz, rpy, lo, hi, eff, vel, kp, kd), q0 in zip(tab, arm_q):
        sp.joints.append(_ZJoint(nm, par, ch, xyz, rpy, (0.0, 0.0, 1.0), 'revolute', lo, hi, eff, vel,
                                 damping=0.5, armature=0.05, kp=kp, kd=kd, default=q0))
    sp.joints.append(_ZJoint('panda_joint8', 'panda_link7', 'panda_hand', (0, 0, 0.107), (0, 0, -math.pi / 4),
                             kind='fixed'))
    sp.joints.append(_ZJoint('panda_finger_joint1', 'panda_hand', 'panda_leftfinger', (0, 0, 0.0584), (0, 0, 0),
                             (0.0, 1.0, 0.0), 'prismatic', 0.0, 0.04, 20.0, 0.2, damping=1.0, armature=0.0,
                             kp=800.0, kd=40.0, default=0.04))
    sp.joints.append(_ZJoint('panda_finger_joint2', 'panda_hand', 'panda_rightfinger', (0, 0, 0.0584), (0, 0, 0),
                             (0.0, -1.0, 0.0), 'prismatic', 0.0, 0.04, 20.0, 0.2, damping=1.0, armature=0.0,
                             kp=800.0, kd=40.0, default=0.04, mimic=('panda_finger_joint1', 1.0, 0.0)))
    return sp


# ---------------------------------------------------------------------------
# Robot 4: Allegro hand (16 DoF)
# ---------------------------------------------------------------------------
def _spec_allegro(**_: Any) -> _ZSpec:
    sp = _ZSpec(name='allegro_hand', floating=False, root_xyz=(0.0, 0.0, 0.15), timestep=0.002)
    sp.importer_opts = {'default_armature': 0.002}
    sp.links.append(_ZLink('palm', 0.4154, (0.0, 0.0, 0.0475), _box_I(0.4154, (0.10, 0.11, 0.095))))

    def finger(tag: str, nm: str, base_xyz, base_rpy, ids, lens, masses, lims, abd_axis=(1.0, 0.0, 0.0)):
        # ids: 4 joint ids; lens: (l1, l2, l3, tip); masses: 4; lims: 4 (lo, hi)
        names = [f'link_{i}.0' for i in ids]
        for k in range(4):
            geoms = []
            m = masses[k]
            ln = lens[k - 1] if k > 0 else 0.0164
            if k > 0:
                geoms.append(_ZGeom('capsule', f'{tag}_seg{k}', (0.0, 0.0, 0.003), (0.0, 0.0, ln - 0.003), (0.0095,), 0.8))
            if k == 3:
                geoms.append(_ZGeom('sphere', f'{tag}_tip', (0.0, 0.0, lens[3]), None, (0.0105,), 1.0))
            sp.links.append(_ZLink(names[k], m, (0.0, 0.0, 0.5 * ln), _box_I(m, (0.02, 0.02, max(ln, 0.01))), geoms))
        jn = [f'joint_{i}.0' for i in ids]
        origin = [base_xyz, (0.0, 0.0, 0.0164), (0.0, 0.0, lens[0]), (0.0, 0.0, lens[1])]
        rpy = [base_rpy, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
        axes = [abd_axis, (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
        parents = ['palm', names[0], names[1], names[2]]
        for k in range(4):
            sp.joints.append(_ZJoint(jn[k], parents[k], names[k], origin[k], rpy[k], axes[k], 'revolute',
                                     lims[k][0], lims[k][1], 0.7, 6.0, damping=0.03, armature=0.002,
                                     kp=3.0, kd=0.1))

    finger('index', 'index', (0.0, 0.0435, -0.001542), (0.0872665, 0.0, 0.0), (0, 1, 2, 3),
           (0.054, 0.0384, 0.0267, 0.0267), (0.0119, 0.065, 0.0355, 0.0264),
           ((-0.47, 0.47), (-0.196, 1.61), (-0.174, 1.709), (-0.227, 1.618)))
    finger('middle', 'middle', (0.0, 0.0, 0.0007), (0.0, 0.0, 0.0), (4, 5, 6, 7),
           (0.054, 0.0384, 0.0267, 0.0267), (0.0119, 0.065, 0.0355, 0.0264),
           ((-0.47, 0.47), (-0.196, 1.61), (-0.174, 1.709), (-0.227, 1.618)))
    finger('ring', 'ring', (0.0, -0.0435, -0.001542), (-0.0872665, 0.0, 0.0), (8, 9, 10, 11),
           (0.054, 0.0384, 0.0267, 0.0267), (0.0119, 0.065, 0.0355, 0.0264),
           ((-0.47, 0.47), (-0.196, 1.61), (-0.174, 1.709), (-0.227, 1.618)))
    # thumb: different axis layout
    tn = ['link_12.0', 'link_13.0', 'link_14.0', 'link_15.0']
    tm = (0.0176, 0.0119, 0.038, 0.0388)
    tl = (0.0164, 0.0177, 0.0514, 0.0423)
    for k in range(4):
        geoms = []
        if k >= 2:
            geoms.append(_ZGeom('capsule', f'thumb_seg{k}', (0.0, 0.0, 0.003), (0.0, 0.0, tl[k] - 0.004), (0.0105,), 0.8))
        if k == 3:
            geoms.append(_ZGeom('sphere', 'thumb_tip', (0.0, 0.0, tl[3]), None, (0.0115,), 1.0))
        sp.links.append(_ZLink(tn[k], tm[k], (0.0, 0.0, 0.5 * tl[k]), _box_I(tm[k], (0.02, 0.02, max(tl[k], 0.01))), geoms))
    tj = [
        ('joint_12.0', 'palm', tn[0], (-0.0182, 0.019333, -0.045987), (0.0, -1.65806278939, -1.5707963259), (-1.0, 0.0, 0.0), -0.363, 1.396),
        ('joint_13.0', tn[0], tn[1], (-0.027, 0.005, 0.0399), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -0.205, 1.263),
        ('joint_14.0', tn[1], tn[2], (0.0, 0.0, 0.0177), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -0.289, 1.744),
        ('joint_15.0', tn[2], tn[3], (0.0, 0.0, 0.0514), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -0.262, 1.819),
    ]
    for nm, par, ch, xyz, rpy, ax, lo, hi in tj:
        sp.joints.append(_ZJoint(nm, par, ch, xyz, rpy, ax, 'revolute', lo, hi, 0.7, 6.0, damping=0.03,
                                 armature=0.002, kp=3.0, kd=0.1))
    return sp


# ---------------------------------------------------------------------------
# Robot 5: closed-loop 4-bar parallel-leg quadruped
# ---------------------------------------------------------------------------
def _spec_fourbar(**_: Any) -> _ZSpec:
    sp = _ZSpec(name='fourbar_quadruped', floating=True, root_xyz=(0.0, 0.0, 0.35), timestep=0.002)
    sp.importer_opts = {'default_armature': 0.004}
    L1, L2 = 0.20, 0.21
    th_h, th_k = 0.7, -1.4
    s_shin = np.array([0.0, 0.0, -0.06])  # coupler attachment on the shin
    p_rod = np.array([-0.045, 0.0, 0.0])  # rod hinge on the abduction link (hip frame, x-z plane)

    def ry(a: float) -> np.ndarray:
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

    K = ry(th_h) @ np.array([0.0, 0.0, -L1])
    S = K + ry(th_h + th_k) @ s_shin
    d = S - p_rod
    L_rod = float(np.hypot(d[0], d[2]))
    phi = math.atan2(-d[0], -d[2])
    sp.links.append(_ZLink('torso', 3.2, (0.0, 0.0, 0.0), _box_I(3.2, (0.36, 0.16, 0.08)),
                           [_ZGeom('capsule', 'torso_cap', (-0.12, 0.0, 0.0), (0.12, 0.0, 0.0), (0.06,), 0.6)]))
    for tag, sx, sy in (('FL', 1.0, 1.0), ('FR', 1.0, -1.0), ('RL', -1.0, 1.0), ('RR', -1.0, -1.0)):
        abd, thigh, shin, rod = f'{tag}_abd', f'{tag}_thigh', f'{tag}_shin', f'{tag}_rod'
        sp.links.append(_ZLink(abd, 0.25, (0.0, sy * 0.02, 0.0), _box_I(0.25, (0.06, 0.08, 0.06))))
        sp.links.append(_ZLink(thigh, 0.18, (0.0, 0.0, -0.5 * L1), _cap_I(0.18, 0.015, L1 - 0.03),
                               [_ZGeom('capsule', f'{tag}_thigh_cap', (0.0, 0.0, -0.01), (0.0, 0.0, -L1 + 0.01), (0.015,), 0.6)]))
        sp.links.append(_ZLink(shin, 0.10, (0.0, 0.0, -0.5 * L2), _cap_I(0.10, 0.012, L2 - 0.03),
                               [_ZGeom('capsule', f'{tag}_shank_cap', (0.0, 0.0, -0.03), (0.0, 0.0, -L2 + 0.03), (0.012,), 0.6),
                                _ZGeom('sphere', f'{tag}_foot', (0.0, 0.0, -L2), None, (0.016,), 1.0)]))
        sp.links.append(_ZLink(rod, 0.03, (0.0, 0.0, -0.5 * L_rod), _cap_I(0.03, 0.006, L_rod - 0.012)))
        sp.joints.append(_ZJoint(f'{tag}_abd_joint', 'torso', abd, (sx * 0.15, sy * 0.09, 0.0), (0, 0, 0),
                                 (1.0, 0.0, 0.0), 'revolute', -0.5, 0.5, 15.0, 20.0, damping=0.05, armature=0.004,
                                 kp=30.0, kd=0.8))
        sp.joints.append(_ZJoint(f'{tag}_hip_joint', abd, thigh, (0.0, sy * 0.04, 0.0), (0, 0, 0),
                                 (0.0, 1.0, 0.0), 'revolute', -1.2, 1.9, 15.0, 20.0, damping=0.05, armature=0.004,
                                 kp=30.0, kd=0.8, default=th_h))
        sp.joints.append(_ZJoint(f'{tag}_knee_joint', thigh, shin, (0.0, 0.0, -L1), (0, 0, 0),
                                 (0.0, 1.0, 0.0), 'revolute', -3.0, 0.0, 15.0, 20.0, damping=0.02, armature=0.001,
                                 default=th_k, passive=True))
        sp.joints.append(_ZJoint(f'{tag}_rod_joint', abd, rod, (p_rod[0], sy * 0.04, p_rod[2]), (0, 0, 0),
                                 (0.0, 1.0, 0.0), 'revolute', -2.5, 2.5, 15.0, 20.0, damping=0.02, armature=0.001,
                                 default=phi, passive=True))
        sp.loops.append({'name': f'{tag}_fourbar_loop', 'kind': 'connect', 'link1': rod, 'xyz1': (0.0, 0.0, -L_rod),
                         'link2': shin, 'xyz2': tuple(float(v) for v in s_shin)})
    return sp


# ---------------------------------------------------------------------------
# Robot 6: SerpWorm V9 (native rigid-flexible graph) + URDF-Flex / MJCF skeleton writers
# ---------------------------------------------------------------------------
def _graph_to_urdf_flex(graph: RigidFlexGraph) -> str:
    out = ['<?xml version="1.0"?>', f'<robot name="{graph.name}">']
    for b in graph.bodies:
        rpy = _mat_to_rpy(_quat_to_mat(b.rest_pose_7d[3:7]))
        I = np.asarray(b.inertia_mat3, dtype=np.float64).reshape(3, 3) if b.inertia_mat3 else np.diag(b.inertia_diag)
        out.append(f'  <link name="{b.name}" xyz="{_fmt(b.rest_pose_7d[:3])}" rpy="{_fmt(rpy)}">')
        out.append('    <inertial>')
        out.append(f'      <origin xyz="{_fmt(b.com_local)}" rpy="0 0 0"/>')
        out.append(f'      <mass value="{b.mass_kg:.15g}"/>')
        out.append(
            f'      <inertia ixx="{I[0,0]:.15g}" ixy="{I[0,1]:.15g}" ixz="{I[0,2]:.15g}" '
            f'iyy="{I[1,1]:.15g}" iyz="{I[1,2]:.15g}" izz="{I[2,2]:.15g}"/>'
        )
        out.append('    </inertial>')
        out.append('  </link>')
    for bm in graph.beams:
        ba = graph.bodies[bm.body_a].name
        attrs = (
            f'name="{bm.name}" body_a="{ba}" clamp_a="{_fmt(bm.clamp_a_7d[:3])}" n_elem="{bm.n_elem}" '
            f'section="{"rect" if bm.section_type == "rect" else "circle"}" width="{bm.width_m:.15g}" '
            f'thickness="{bm.thickness_m:.15g}" radius="{bm.radius_m:.15g}" E="{bm.youngs_modulus_pa:.15g}" '
            f'nu="{bm.poisson_ratio:.15g}" rho="{bm.density_kg_m3:.15g}" formulation="{bm.formulation}"'
        )
        if bm.body_b >= 0:
            attrs += f' body_b="{graph.bodies[bm.body_b].name}" clamp_b="{_fmt(bm.clamp_b_7d[:3])}"'
        else:
            attrs += f' length="{sum(bm.element_lengths_m):.15g}"'
        flat = [v for p in bm.node_poses_7d for v in p]
        attrs += f' node_poses="{_fmt(flat)}"'
        out.append(f'  <beam {attrs}/>')
    out.append('</robot>')
    return '\n'.join(out) + '\n'


def _graph_to_mjcf_skeleton(graph: RigidFlexGraph) -> str:
    sites_of: dict[int, list[tuple[str, tuple[float, ...]]]] = {}
    for tdn in graph.tendons:
        for k, (bi, lp) in enumerate(tdn.waypoints):
            sites_of.setdefault(int(bi), []).append((f'{tdn.name}_wp{k}', tuple(lp)))
    out = [f'<mujoco model="{graph.name}">', '  <compiler angle="radian"/>', '  <worldbody>']
    for i, b in enumerate(graph.bodies):
        I = np.asarray(b.inertia_mat3, dtype=np.float64).reshape(3, 3) if b.inertia_mat3 else np.diag(b.inertia_diag)
        pos, q = b.rest_pose_7d[:3], b.rest_pose_7d[3:7]
        quat = f'{q[3]:.15g} {q[0]:.15g} {q[1]:.15g} {q[2]:.15g}'
        out.append(f'    <body name="{b.name}" pos="{_fmt(pos)}" quat="{quat}">')
        if not b.fixed:
            out.append(f'      <freejoint name="{b.name}_free"/>')
        out.append(
            f'      <inertial pos="{_fmt(b.com_local)}" mass="{b.mass_kg:.15g}" '
            f'fullinertia="{I[0,0]:.15g} {I[1,1]:.15g} {I[2,2]:.15g} {I[0,1]:.15g} {I[0,2]:.15g} {I[1,2]:.15g}"/>'
        )
        for cs in graph.contact_sites:
            if int(cs.owner_body) == i:
                out.append(
                    f'      <geom name="{cs.name}" type="sphere" size="{cs.radius_m:.15g}" pos="{_fmt(cs.local_pos)}" '
                    f'friction="{cs.mu_fwd:.6g} 0.005 0.0001"/>'
                )
        for nm, lp in sites_of.get(i, []):
            out.append(f'      <site name="{nm}" pos="{_fmt(lp)}"/>')
        out.append('    </body>')
    out.append('  </worldbody>')
    if graph.tendons:
        out.append('  <tendon>')
        for tdn in graph.tendons:
            sites = ''.join(f'<site site="{tdn.name}_wp{k}"/>' for k in range(len(tdn.waypoints)))
            out.append(f'    <spatial name="{tdn.name}" stiffness="{tdn.stiffness_n_m:.15g}" damping="{tdn.damping_ns_m:.15g}">{sites}</spatial>')
        out.append('  </tendon>')
    out.append(f'  <!-- {len(graph.beams)} flexible strips are carried by the URDF-Flex export -->')
    out.append('</mujoco>')
    return '\n'.join(out) + '\n'


def _serpworm_graph(**kw: Any) -> RigidFlexGraph:
    from flexgraph.graph import build_serpworm_graph

    kw.setdefault('n_segments', 5)
    kw.setdefault('elements_per_strip', 16)
    return build_serpworm_graph(**kw)


# ---------------------------------------------------------------------------
# Registry & public API
# ---------------------------------------------------------------------------
ZOO_ROBOTS: dict[str, dict[str, Any]] = {
    'unitree_go2': {'builder': _spec_go2, 'n_dof': 12, 'solver': 'featherstone', 'description': '12-DoF rigid quadruped'},
    'unitree_g1': {'builder': _spec_g1, 'n_dof': 23, 'solver': 'featherstone', 'description': '23-DoF humanoid'},
    'franka_panda': {'builder': _spec_panda, 'n_dof': 9, 'solver': 'featherstone', 'description': '7-DoF arm + mimic gripper'},
    'allegro_hand': {'builder': _spec_allegro, 'n_dof': 16, 'solver': 'featherstone', 'description': '16-DoF dexterous hand'},
    'fourbar_quadruped': {'builder': _spec_fourbar, 'n_dof': 16, 'solver': 'featherstone', 'description': 'closed-loop 4-bar quadruped'},
    'serpworm_v9': {'builder': None, 'n_dof': 0, 'solver': 'flexgraph', 'description': '5-segment 40-strip SerpWorm'},
}

_SPEC_KWARGS = ('kp', 'kd', 'foot_mu', 'foot_radius_m', 'hip_default', 'thigh_default', 'calf_default', 'z_clearance_m', 'kp_scale')
_IMPORT_KWARGS = (
    'default_kp', 'default_kd', 'kp_prismatic', 'kd_prismatic', 'default_armature', 'default_effort',
    'default_velocity', 'mesh_collision', 'collision_mu', 'settle_on_ground', 'root_pos', 'ground_clearance',
    'min_mass', 'joint_gains', 'default_joint_pos',
)


def list_zoo_robots() -> list[str]:
    return list(ZOO_ROBOTS)


def zoo_info(name: str) -> dict[str, Any]:
    _check(name)
    e = ZOO_ROBOTS[name]
    return {k: v for k, v in e.items() if k != 'builder'}


def _check(name: str) -> None:
    if name not in ZOO_ROBOTS:
        raise KeyError(f'unknown zoo robot {name!r}; available: {list_zoo_robots()}')


def _spec(name: str, **kw: Any) -> _ZSpec:
    return ZOO_ROBOTS[name]['builder'](**{k: v for k, v in kw.items() if k in _SPEC_KWARGS})


def export_zoo_urdf(name: str, **kw: Any) -> str:
    """URDF (URDF-Flex for ``serpworm_v9``) text of a zoo robot."""
    _check(name)
    if name == 'serpworm_v9':
        return _graph_to_urdf_flex(_serpworm_graph(**kw))
    return _emit_urdf(_spec(name, **kw))


def _settled_root_height(name: str, **kw: Any) -> float | None:
    spec = _spec(name, **kw)
    if not spec.floating:
        return None
    b = load_industrial_urdf(_emit_urdf(spec), fixed_base=False, **spec.importer_opts)
    return float(b.graph.bodies[0].rest_pose_7d[2])


def export_zoo_mjcf(name: str, **kw: Any) -> str:
    """MJCF text of a zoo robot (rigid skeleton + tendons for ``serpworm_v9``)."""
    _check(name)
    if name == 'serpworm_v9':
        return _graph_to_mjcf_skeleton(_serpworm_graph(**kw))
    return _emit_mjcf(_spec(name, **kw), root_height=_settled_root_height(name, **kw))


def load_zoo_robot(name: str, *, via: str = 'urdf', **kwargs: Any) -> AssetBundle:
    """Load a zoo robot as an :class:`AssetBundle`.

    ``via`` selects the text path (``'urdf'`` or ``'mjcf'``) parsed by the industrial importers. Keyword
    arguments are routed to the robot builder (e.g. ``kp``/``kd`` for Go2, ``n_segments`` for SerpWorm) or to the
    importer (e.g. ``default_armature``, ``settle_on_ground``).
    """
    _check(name)
    if name == 'serpworm_v9':
        graph = _serpworm_graph(**{k: v for k, v in kwargs.items() if k not in _IMPORT_KWARGS})
        graph.metadata.setdefault('source', 'native')
        return AssetBundle(
            graph=graph,
            metadata={'source': 'native', 'robot': name, 'n_strips': len(graph.beams), 'warnings': []},
        )
    spec = _spec(name, **kwargs)
    iopts = dict(spec.importer_opts)
    iopts.update({k: v for k, v in kwargs.items() if k in _IMPORT_KWARGS})
    if via == 'urdf':
        bundle = load_industrial_urdf(_emit_urdf(spec), fixed_base=not spec.floating,
                                      **({'root_pos': spec.root_xyz} if not spec.floating else {}), **iopts)
    elif via == 'mjcf':
        iopts.setdefault('settle_on_ground', True if spec.floating else None)
        bundle = load_industrial_mjcf(_emit_mjcf(spec, root_height=_settled_root_height(name, **kwargs)), **iopts)
    else:
        raise ValueError("via must be 'urdf' or 'mjcf'")
    bundle.metadata['robot'] = name
    bundle.graph.metadata['archetype'] = name
    if name == 'unitree_go2':
        from flexgraph.featherstone import build_go2_rigid_quadruped_graph

        ref = build_go2_rigid_quadruped_graph(
            **{k: v for k, v in kwargs.items() if k in _SPEC_KWARGS and k != 'kp_scale'}
        )
        bundle.graph.symmetry = ref.symmetry
    return bundle
