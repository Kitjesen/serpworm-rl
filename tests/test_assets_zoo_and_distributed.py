"""Verification suite for Phase-4 Track 4:
1. Industrial URDF/MJCF importers (ASCII/binary STL & OBJ meshes, bounding capsules & convex hulls,
   exact off-diagonal 3x3 inertia principal-axis preservation, MJCF orientation encodings,
   URDF <mimic> & <mesh>, MJCF <equality> / <tendon> / <sensor>).
2. Built-in 6-robot Standard Robotics Asset Zoo (URDF/MJCF round-trip + GPU stepping on RTX 5060).
3. Multi-GPU / Multi-rank DistributedFastPPO & exact parallel Welford sync_running_norm.
4. Top-level lazy export hygiene (zero eager subpackages on ``import flexgraph``).
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch
from torch import nn

from flexgraph.assets_zoo import (
    AssetBundle,
    EqualityDescriptor,
    MeshData,
    SensorSpec,
    TendonSpec,
    ZOO_ROBOTS,
    convex_hull_vertices,
    diagonalize_inertia,
    export_zoo_mjcf,
    export_zoo_urdf,
    fit_bounding_capsule,
    graph_forward_kinematics,
    inertia_from_principal,
    list_zoo_robots,
    load_industrial_mjcf,
    load_industrial_urdf,
    load_mesh_file,
    load_zoo_robot,
    mesh_mass_properties,
    parse_mjcf_orientation,
    write_obj,
    write_stl_ascii,
    write_stl_binary,
)
from flexgraph.featherstone import (
    FeatherstoneGpuSolver,
    compile_articulation_tree,
    is_featherstone_compatible,
    is_featherstone_gpu_available,
)
from flexgraph.gpu_nvrtc import FlexGraphGpuSolver, is_gpu_nvrtc_available
from flexgraph.lab.distributed import (
    DistributedConfig,
    DistributedFastPPO,
    LocalMultiRankGroup,
    distributed_norm_update,
    launch_distributed,
    make_local_groups,
    merge_moments,
    shard_seed,
    sync_gradients,
    sync_running_norm,
)
from flexgraph.lab.fast_ppo import FastGpuPPO, FastPPOConfig, FastRunningNorm

requires_fs_gpu = pytest.mark.skipif(
    not is_featherstone_gpu_available(),
    reason='CUDA GPU + NVRTC required for FeatherstoneGpuSolver',
)
requires_fg_gpu = pytest.mark.skipif(
    not is_gpu_nvrtc_available(),
    reason='CUDA GPU + NVRTC required for FlexGraphGpuSolver',
)


# ---------------------------------------------------------------------------
# 1. Pure-Python Mesh Importer (ASCII STL, Binary STL, Wavefront OBJ)
# ---------------------------------------------------------------------------
def _make_box_mesh(hx: float = 0.12, hy: float = 0.04, hz: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    V = np.array(
        [
            [-hx, -hy, -hz], [+hx, -hy, -hz], [+hx, +hy, -hz], [-hx, +hy, -hz],
            [-hx, -hy, +hz], [+hx, -hy, +hz], [+hx, +hy, +hz], [-hx, +hy, +hz],
        ],
        dtype=np.float64,
    )
    F = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -z
            [4, 5, 6], [4, 6, 7],  # +z
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [0, 4, 7], [0, 7, 3],  # -x
            [1, 2, 6], [1, 6, 5],  # +x
        ],
        dtype=np.int64,
    )
    return V, F


def _point_to_segment_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-18:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip(((pts - a) @ ab) / denom, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=1)


def test_mesh_parsers_ascii_binary_stl_and_obj(tmp_path: Path) -> None:
    hx, hy, hz = 0.15, 0.05, 0.03
    V, F = _make_box_mesh(hx, hy, hz)
    expected_vol = 8.0 * hx * hy * hz

    p_ascii = write_stl_ascii(tmp_path / 'box_ascii.stl', V, F, name='box')
    p_bin = write_stl_binary(tmp_path / 'box_bin.stl', V, F)
    p_obj = write_obj(tmp_path / 'box.obj', V, F)

    # Also write an OBJ using quad faces, comments, v/vt/vn indices, and negative indices
    p_quad = tmp_path / 'box_quad.obj'
    quad_lines = ['# quad cube with normals'] + [f'v {v[0]} {v[1]} {v[2]}' for v in V] + [
        'vn 0 0 1',
        'f 1//1 3//1 2//1',
        'f 1//1 4//1 3//1',
        'f 5/1/1 6/1/1 7/1/1 8/1/1',  # quad -> 2 triangles
        'f -8 -7 -3 -4',  # negative indices
        'f 3 4 8 7',
        'f 1 5 8 4',
        'f 2 3 7 6',
    ]
    p_quad.write_text('\n'.join(quad_lines) + '\n', encoding='utf-8')

    for pth in (p_ascii, p_bin, p_obj, p_quad):
        md = load_mesh_file(pth)
        verts, faces = md  # unpackable as (vertices, faces)
        assert verts.shape == (8, 3)
        assert faces.shape == (12, 3)
        assert math.isclose(md.volume(), expected_vol, rel_tol=1e-5, abs_tol=1e-9)
        assert md.capsule is not None
        pa, pb, rad = md.capsule
        dists = _point_to_segment_dist(verts, pa, pb)
        assert float(dists.max()) <= rad + 1e-9, f'capsule failed to enclose mesh {pth.name}'
        assert md.hull_vertices is not None and md.hull_vertices.shape[0] == 8

    # Scaling check + polyhedral inertia accuracy vs exact box formula
    md_scaled = load_mesh_file(p_bin, scale=(2.0, 1.0, 0.5))
    m, com, I = mesh_mass_properties(md_scaled.vertices, md_scaled.faces, density=1000.0)
    assert math.isclose(m, 1000.0 * expected_vol * (2.0 * 1.0 * 0.5), rel_tol=1e-5)
    assert float(np.linalg.norm(com)) < 1e-7
    lx, ly, lz = 2 * (2 * hx), 2 * hy, 2 * (0.5 * hz)
    I_exact = np.diag([m * (ly**2 + lz**2) / 12, m * (lx**2 + lz**2) / 12, m * (lx**2 + ly**2) / 12])
    assert float(np.max(np.abs(I - I_exact))) < 1e-6


# ---------------------------------------------------------------------------
# 2. Off-Diagonal 3x3 Inertia Tensor Diagonalization & Preservation
# ---------------------------------------------------------------------------
def test_off_diagonal_inertia_principal_axes_urdf_and_mjcf() -> None:
    I_orig = np.array(
        [[0.042, 0.0085, -0.0041], [0.0085, 0.031, 0.0063], [-0.0041, 0.0063, 0.055]],
        dtype=np.float64,
    )
    I_diag, R = diagonalize_inertia(I_orig)
    assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-12)
    assert float(np.max(np.abs(R.T @ R - np.eye(3)))) < 1e-12
    I_rec = inertia_from_principal(I_diag, R)
    assert float(np.max(np.abs(I_rec - I_orig))) < 1e-12

    # URDF with BOTH off-diagonal products AND rotated <inertial><origin rpy="..."/>
    rpy = (0.35, -0.42, 0.61)
    c_r, s_r = math.cos(rpy[0]), math.sin(rpy[0])
    c_p, s_p = math.cos(rpy[1]), math.sin(rpy[1])
    c_y, s_y = math.cos(rpy[2]), math.sin(rpy[2])
    Rx = np.array([[1, 0, 0], [0, c_r, -s_r], [0, s_r, c_r]])
    Ry = np.array([[c_p, 0, s_p], [0, 1, 0], [-s_p, 0, c_p]])
    Rz = np.array([[c_y, -s_y, 0], [s_y, c_y, 0], [0, 0, 1]])
    R_in = Rz @ Ry @ Rx
    I_body_expected = R_in @ I_orig @ R_in.T

    urdf = f"""<robot name="inert_test">
      <link name="base">
        <inertial>
          <origin xyz="0.02 -0.01 0.05" rpy="{rpy[0]} {rpy[1]} {rpy[2]}"/>
          <mass value="3.5"/>
          <inertia ixx="{I_orig[0,0]}" ixy="{I_orig[0,1]}" ixz="{I_orig[0,2]}"
                   iyy="{I_orig[1,1]}" iyz="{I_orig[1,2]}" izz="{I_orig[2,2]}"/>
        </inertial>
        <collision><geometry><sphere radius="0.05"/></geometry></collision>
      </link>
    </robot>"""
    ub = load_industrial_urdf(urdf, fixed_base=False, settle_on_ground=False)
    I_body_urdf = np.array(ub.graph.bodies[0].inertia_mat3, dtype=np.float64).reshape(3, 3)
    assert float(np.max(np.abs(I_body_urdf - I_body_expected))) < 1e-12
    frame_info = ub.metadata['inertia_frames']['base']
    I_from_meta = inertia_from_principal(frame_info['principal'], np.array(frame_info['R']).reshape(3, 3))
    assert float(np.max(np.abs(I_from_meta - I_body_expected))) < 1e-12
    tree = ub.compile_tree()
    assert float(np.max(np.abs(np.array(tree.I_body[0]).reshape(3, 3) - I_body_expected))) < 1e-12

    # MJCF with fullinertia + inertial euler rotation
    mjcf = f"""<mujoco model="inert_mj">
      <compiler angle="radian" eulerseq="XYZ"/>
      <worldbody>
        <body name="base" pos="0 0 0.5">
          <freejoint/>
          <inertial pos="0.02 -0.01 0.05" euler="{rpy[0]} {rpy[1]} {rpy[2]}" mass="3.5"
                    fullinertia="{I_orig[0,0]} {I_orig[1,1]} {I_orig[2,2]} {I_orig[0,1]} {I_orig[0,2]} {I_orig[1,2]}"/>
          <geom type="sphere" size="0.05"/>
        </body>
      </worldbody>
    </mujoco>"""
    mb = load_industrial_mjcf(mjcf)
    I_body_mjcf = np.array(mb.graph.bodies[0].inertia_mat3, dtype=np.float64).reshape(3, 3)
    assert float(np.max(np.abs(I_body_mjcf - I_body_expected))) < 1e-12


# ---------------------------------------------------------------------------
# 3. MJCF Orientations / Equalities / Tendons / Sensors + URDF <mimic> & <mesh>
# ---------------------------------------------------------------------------
def test_mjcf_orientations_equalities_tendons_sensors(tmp_path: Path) -> None:
    # Verify all 5 MJCF orientation encodings analytically
    R_q = parse_mjcf_orientation({'quat': f'{math.cos(math.pi/4)} 0 0 {math.sin(math.pi/4)}'})
    assert R_q is not None and float(np.max(np.abs(R_q @ np.array([1, 0, 0]) - np.array([0, 1, 0])))) < 1e-12

    R_aa = parse_mjcf_orientation({'axisangle': '0 1 0 90'}, degrees=True)
    assert R_aa is not None and float(np.max(np.abs(R_aa @ np.array([0, 0, 1]) - np.array([1, 0, 0])))) < 1e-12

    R_eu = parse_mjcf_orientation({'euler': '90 0 0'}, degrees=True, eulerseq='xyz')
    assert R_eu is not None and float(np.max(np.abs(R_eu @ np.array([0, 1, 0]) - np.array([0, 0, 1])))) < 1e-12

    R_xy = parse_mjcf_orientation({'xyaxes': '0 1 0 -1 0 0'})
    assert R_xy is not None and float(np.max(np.abs(R_xy @ np.array([1, 0, 0]) - np.array([0, 1, 0])))) < 1e-12

    R_z = parse_mjcf_orientation({'zaxis': '1 0 0'})
    assert R_z is not None and float(np.max(np.abs(R_z @ np.array([0, 0, 1]) - np.array([1, 0, 0])))) < 1e-12

    V, F = _make_box_mesh(0.06, 0.03, 0.02)
    write_stl_binary(tmp_path / 'link_mesh.stl', V, F)

    mjcf = """<mujoco model="full_mjcf_features">
      <compiler angle="degree" eulerseq="xyz"/>
      <asset>
        <mesh name="arm_mesh" file="link_mesh.stl" scale="1 1 1"/>
      </asset>
      <worldbody>
        <body name="base" pos="0 0 0.5" xyaxes="0 1 0 -1 0 0">
          <freejoint/>
          <geom name="g_base" type="box" size="0.1 0.1 0.05" mass="2.0"/>
          <site name="imu_site" pos="0 0 0.05"/>
          <site name="touch_site" pos="0 0 -0.05"/>
          <body name="arm_a" pos="0.15 0 0" zaxis="1 0 0">
            <joint name="j_a" type="hinge" axis="0 1 0" range="-90 90" damping="0.2" armature="0.01"/>
            <geom name="g_a" type="mesh" mesh="arm_mesh" mass="0.5"/>
            <site name="tip_a" pos="0 0 0.1"/>
          </body>
          <body name="arm_b" pos="-0.15 0 0" euler="0 0 180">
            <joint name="j_b" type="hinge" axis="0 1 0" range="-90 90" damping="0.2" armature="0.01"/>
            <geom name="g_b" type="capsule" fromto="0 0 0 0 0 -0.15" size="0.02" mass="0.4"/>
            <site name="tip_b" pos="0 0 -0.15"/>
          </body>
        </body>
      </worldbody>
      <equality>
        <connect name="eq_conn" body1="arm_a" body2="arm_b" anchor="0 0 0.1"/>
        <weld name="eq_weld" body1="base" body2="arm_a"/>
        <joint name="eq_mimic" joint1="j_b" joint2="j_a" polycoef="0.05 -1.0 0 0 0"/>
        <distance name="eq_dist" geom1="g_a" geom2="g_b" distance="0.25"/>
      </equality>
      <tendon>
        <spatial name="cable_1" stiffness="500" damping="2.0">
          <site site="imu_site"/><site site="tip_a"/><site site="tip_b"/>
        </spatial>
        <fixed name="coupled_ab" stiffness="100">
          <joint joint="j_a" coef="1.0"/><joint joint="j_b" coef="-0.5"/>
        </fixed>
      </tendon>
      <sensor>
        <accelerometer name="s_acc" site="imu_site"/>
        <gyro name="s_gyro" site="imu_site"/>
        <touch name="s_touch" site="touch_site"/>
        <framepos name="s_fpos" objtype="site" objname="tip_a"/>
        <jointpos name="s_jpos" joint="j_a"/>
        <jointvel name="s_jvel" joint="j_b"/>
      </sensor>
      <actuator>
        <position name="act_a" joint="j_a" kp="40" kv="1.0" forcerange="-20 20"/>
      </actuator>
    </mujoco>"""

    bundle = load_industrial_mjcf(mjcf, mesh_dir=tmp_path)
    assert 'arm_mesh' in bundle.meshes
    assert bundle.meshes['arm_mesh'].n_faces == 12
    assert bundle.is_featherstone_compatible()

    eq_by_kind = {e.kind: e for e in bundle.equalities}
    assert {'connect', 'weld', 'mimic', 'distance'} <= set(eq_by_kind)
    assert math.isclose(eq_by_kind['mimic'].multiplier, -1.0)
    assert math.isclose(eq_by_kind['mimic'].offset, 0.05)
    assert eq_by_kind['mimic'].joint_a_name == 'j_a'
    assert eq_by_kind['mimic'].joint_b_name == 'j_b'
    assert math.isclose(eq_by_kind['distance'].distance, 0.25)

    # Verify compatibility with EqualityConstraintSpec from flexgraph.featherstone.constraints
    from flexgraph.featherstone.constraints import EqualityConstraintSpec, equalities_from_graph

    specs = bundle.equality_specs()
    assert len(specs) == 4 and all(isinstance(s, EqualityConstraintSpec) for s in specs)
    graph_specs = equalities_from_graph(bundle.graph)
    assert len(graph_specs) == 4 and all(isinstance(s, EqualityConstraintSpec) for s in graph_specs)

    t_by_kind = {t.kind: t for t in bundle.tendons}
    assert 'spatial' in t_by_kind and len(t_by_kind['spatial'].waypoints) == 3
    assert t_by_kind['spatial'].rest_length_m > 0.0
    assert 'fixed' in t_by_kind and len(t_by_kind['fixed'].joints) == 2

    s_by_kind = {s.kind: s for s in bundle.sensors}
    assert {'accelerometer', 'gyro', 'touch', 'framepos', 'jointpos', 'jointvel'} == set(s_by_kind)
    assert s_by_kind['accelerometer'].dim == 3
    assert s_by_kind['gyro'].dim == 3
    assert s_by_kind['touch'].dim == 1
    assert s_by_kind['framepos'].dim == 3 and s_by_kind['framepos'].body_idx == 1
    assert s_by_kind['jointpos'].dim == 1 and s_by_kind['jointpos'].joint_idx == 0
    assert s_by_kind['jointvel'].dim == 1 and s_by_kind['jointvel'].joint_idx == 1


def test_urdf_mimic_and_mesh_parsing(tmp_path: Path) -> None:
    V, F = _make_box_mesh(0.08, 0.02, 0.02)
    write_obj(tmp_path / 'finger.obj', V, F)
    write_stl_ascii(tmp_path / 'palm.stl', V, F)

    urdf = """<robot name="mesh_mimic_gripper">
      <link name="palm">
        <inertial><mass value="0.5"/><inertia ixx="1e-3" ixy="0" ixz="0" iyy="1e-3" iyz="0" izz="1e-3"/></inertial>
        <visual><geometry><mesh filename="package://pkg/meshes/palm.stl"/></geometry></visual>
        <collision><geometry><mesh filename="palm.stl" scale="1.2 1.0 1.0"/></geometry></collision>
      </link>
      <link name="finger_l">
        <inertial><mass value="0.05"/><inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"/></inertial>
        <collision><geometry><mesh filename="finger.obj"/></geometry></collision>
      </link>
      <link name="finger_r">
        <inertial><mass value="0.05"/><inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"/></inertial>
        <collision><geometry><mesh filename="finger.obj"/></geometry></collision>
      </link>
      <joint name="j_left" type="prismatic">
        <parent link="palm"/><child link="finger_l"/>
        <origin xyz="0 0.03 0.05"/><axis xyz="0 1 0"/>
        <limit lower="0.0" upper="0.04" effort="20" velocity="0.2"/>
      </joint>
      <joint name="j_right" type="prismatic">
        <parent link="palm"/><child link="finger_r"/>
        <origin xyz="0 -0.03 0.05"/><axis xyz="0 -1 0"/>
        <limit lower="0.0" upper="0.04" effort="20" velocity="0.2"/>
        <mimic joint="j_left" multiplier="1.0" offset="0.0"/>
      </joint>
    </robot>"""

    bundle = load_industrial_urdf(urdf, mesh_dir=tmp_path, fixed_base=True)
    assert len(bundle.meshes) >= 2
    assert any(k.endswith('finger.obj') for k in bundle.meshes)
    assert any(k.endswith('palm.stl') for k in bundle.meshes)
    assert len(bundle.graph.actuators) == 1
    assert len(bundle.equalities) == 1
    eq = bundle.equalities[0]
    assert eq.kind == 'mimic' and eq.joint_a_name == 'j_left' and eq.joint_b_name == 'j_right'
    assert eq.multiplier == 1.0 and eq.offset == 0.0
    # Fitted capsule colliders exist for the two movable mesh fingers
    assert len(bundle.graph.metadata['capsule_colliders']) >= 2
    assert bundle.is_featherstone_compatible()


# ---------------------------------------------------------------------------
# 4. Built-in 6-Robot Standard Robotics Asset Zoo + Live GPU Stepping
# ---------------------------------------------------------------------------
def test_zoo_registry_urdf_mjcf_roundtrip_and_constraints() -> None:
    expected = ['unitree_go2', 'unitree_g1', 'franka_panda', 'allegro_hand', 'fourbar_quadruped', 'serpworm_v9']
    assert list_zoo_robots() == expected

    dof_specs = {
        'unitree_go2': (19, 18, 12, 0),
        'unitree_g1': (30, 29, 23, 0),
        'franka_panda': (9, 9, 8, 1),
        'allegro_hand': (16, 16, 16, 0),
        'fourbar_quadruped': (23, 22, 8, 4),
    }
    for name, (nq, nv, nact, neq) in dof_specs.items():
        u_xml = export_zoo_urdf(name)
        m_xml = export_zoo_mjcf(name)
        assert ET.fromstring(u_xml).tag == 'robot'
        assert ET.fromstring(m_xml).tag == 'mujoco'

        bu = load_zoo_robot(name, via='urdf')
        bm = load_zoo_robot(name, via='mjcf')
        tu = bu.compile_tree()
        tm = bm.compile_tree()
        assert (tu.n_q, tu.n_v, tu.n_act, len(bu.equalities)) == (nq, nv, nact, neq), name
        assert (tm.n_q, tm.n_v, tm.n_act, len(bm.equalities)) == (nq, nv, nact, neq), name
        # URDF and MJCF rest-pose FK match to sub-millimeter
        pu, _ = graph_forward_kinematics(bu.graph)
        pm, _ = graph_forward_kinematics(bm.graph)
        assert float(np.max(np.abs(pu - pm))) < 1e-9, f'{name} URDF/MJCF FK mismatch'

    # Franka Panda preserves off-diagonal inertias and <mimic> parallel gripper
    panda = load_zoo_robot('franka_panda')
    assert panda.equalities[0].kind == 'mimic'
    assert panda.equalities[0].joint_a_name == 'panda_finger_joint1'
    assert panda.equalities[0].joint_b_name == 'panda_finger_joint2'
    assert any(b.inertia_mat3 is not None for b in panda.graph.bodies)

    # Four-bar quadruped emits 4 <connect> equalities closed to machine precision at default pose
    fb = load_zoo_robot('fourbar_quadruped')
    assert len(fb.equalities) == 4 and all(e.kind == 'connect' for e in fb.equalities)
    P, Q = graph_forward_kinematics(fb.graph)
    from flexgraph.assets_zoo.importers import _quat_to_mat

    for e in fb.equalities:
        pa = P[e.body_a] + _quat_to_mat(Q[e.body_a]) @ np.array(e.anchor_a)
        pb = P[e.body_b] + _quat_to_mat(Q[e.body_b]) @ np.array(e.anchor_b)
        assert float(np.linalg.norm(pa - pb)) < 1e-12, f'4-bar loop {e.name} open at rest'

    # SerpWorm v9 exports valid URDF-Flex + MJCF skeleton and builds 5 segments / 40 strips
    sw = load_zoo_robot('serpworm_v9')
    assert len(sw.graph.bodies) == 10
    assert len(sw.graph.beams) == 40
    assert len(sw.graph.actuators) == 14
    assert ET.fromstring(export_zoo_urdf('serpworm_v9')).tag == 'robot'
    assert ET.fromstring(export_zoo_mjcf('serpworm_v9')).tag == 'mujoco'


@requires_fs_gpu
@pytest.mark.parametrize(
    'name,nq,nv,nact',
    [
        ('unitree_go2', 19, 18, 12),
        ('unitree_g1', 30, 29, 23),
        ('franka_panda', 9, 9, 8),
        ('allegro_hand', 16, 16, 16),
        ('fourbar_quadruped', 23, 22, 8),
    ],
)
def test_zoo_rigid_robots_step_on_featherstone_gpu(name: str, nq: int, nv: int, nact: int) -> None:
    bundle = load_zoo_robot(name, via='urdf')
    solver = FeatherstoneGpuSolver(bundle.graph, batch=4, dt=0.005, device='cuda', dtype=torch.float32)
    assert (solver.n_q, solver.n_v, solver.n_act) == (nq, nv, nact)
    targets = torch.tensor(solver.tree.act_default, device='cuda', dtype=torch.float32)[None, :].expand(4, -1).contiguous()
    for _ in range(10):
        solver.step(targets=targets, steps=2)
    assert not torch.isnan(solver.q).any().item(), f'{name} NaN in q'
    assert not torch.isnan(solver.qd).any().item(), f'{name} NaN in qd'
    assert not solver.failed_mask.any().item(), f'{name} solver failed'


@requires_fg_gpu
def test_zoo_serpworm_v9_steps_on_flexgraph_gpu() -> None:
    bundle = load_zoo_robot('serpworm_v9')
    assert len(bundle.graph.beams) == 40 and len(bundle.graph.bodies) == 10
    solver = FlexGraphGpuSolver(bundle.graph, batch=2, dt=0.001, device='cuda', dtype=torch.float32)
    solver.step(steps=5)
    assert not torch.isnan(solver.x).any().item()
    assert not torch.isnan(solver.v).any().item()


# ---------------------------------------------------------------------------
# 5. Multi-GPU / Multi-Rank DistributedFastPPO & Exact Parallel Welford
# ---------------------------------------------------------------------------
class _SyntheticVecEnv:
    """Minimal zero-sync vectorized env for deterministic multi-rank PPO testing."""

    def __init__(self, num_envs: int, obs_dim: int, act_dim: int, device: str, seed: int) -> None:
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.critic_obs_dim = obs_dim
        self.action_dim = act_dim
        self.device = torch.device(device)
        self._gen = torch.Generator(device=self.device).manual_seed(seed)
        self.obs_buf = torch.zeros((num_envs, obs_dim), device=self.device)
        self.critic_obs_buf = torch.zeros((num_envs, obs_dim), device=self.device)
        self.rew_buf = torch.zeros((num_envs,), device=self.device)
        self.term_buf = torch.zeros((num_envs,), device=self.device, dtype=torch.bool)
        self.trunc_buf = torch.zeros((num_envs,), device=self.device, dtype=torch.bool)

    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.obs_buf.normal_(generator=self._gen)
        self.critic_obs_buf.copy_(self.obs_buf)
        return self.obs_buf, self.critic_obs_buf

    def step_inplace(self, actions: torch.Tensor) -> None:
        noise = torch.randn(self.obs_buf.shape, device=self.device, generator=self._gen) * 0.25
        self.obs_buf.mul_(0.85).add_(noise)
        self.critic_obs_buf.copy_(self.obs_buf)
        self.rew_buf.copy_(-(actions.square().sum(dim=-1)) - 0.1 * self.obs_buf.square().sum(dim=-1))
        self.term_buf.zero_()
        self.trunc_buf.zero_()


def _ddp_worker_fn(rank: int, world_size: int, group: LocalMultiRankGroup | None, device: str) -> dict:
    # A. Exact parallel Welford sync_running_norm with unequal per-rank batch sizes and distinct means
    gen = torch.Generator().manual_seed(500 + rank * 77)
    x_shard = torch.randn(40 + 24 * rank, 8, generator=gen) * (1.0 + 0.5 * rank) + (3.0 * rank - 1.0)
    norm = FastRunningNorm(8, eps=1e-4, min_var=0.0).to(device)
    prior = (float(norm.count.item()), norm.mean.detach().cpu().clone(), norm.var.detach().cpu().clone())
    norm.update(x_shard.to(device))
    sync_running_norm(norm, group=group, prior=prior)

    # B. Also verify distributed_norm_update directly from a shared baseline
    norm2 = FastRunningNorm(8, eps=1e-4, min_var=0.0).to(device)
    distributed_norm_update(norm2, x_shard.to(device), group=group)

    # C. Full DistributedFastPPO multi-rank training iteration (distinct initial weights -> broadcast -> grad all-reduce)
    ppo_cfg = FastPPOConfig(
        horizon=8,
        epochs=2,
        num_minibatches=2,
        actor_hidden_dims=(32, 32),
        critic_hidden_dims=(32, 32),
        use_cuda_graph=False,
        amp_bf16=False,
        symmetry_aug=False,
        seed=123 + rank * 999,  # intentionally distinct BEFORE DistributedFastPPO broadcasts rank 0!
    )

    def _make_trainer(_rk: int, _ws: int, rk_seed: int) -> FastGpuPPO:
        env = _SyntheticVecEnv(8, 8, 4, device=device, seed=rk_seed)
        return FastGpuPPO(env, ppo_cfg)

    ddp = DistributedFastPPO(
        _make_trainer,
        DistributedConfig(backend='local', world_size=world_size, rank=rank, seed=42),
        group=group,
    )
    div_init = ddp.max_param_divergence()
    metrics = ddp.train_iteration()
    div_after = ddp.max_param_divergence()
    flat_w = torch.cat([p.detach().cpu().reshape(-1) for p in ddp.model.parameters()])
    obs_m = ddp.model.obs_norm.mean.detach().cpu().clone()
    obs_v = ddp.model.obs_norm.var.detach().cpu().clone()
    ddp.close()

    return {
        'rank': rank,
        'rank_seed': ddp.rank_seed,
        'x_shard': x_shard,
        'norm_mean': norm.mean.detach().cpu(),
        'norm_var': norm.var.detach().cpu(),
        'norm_count': float(norm.count.item()),
        'norm2_mean': norm2.mean.detach().cpu(),
        'norm2_var': norm2.var.detach().cpu(),
        'div_init': div_init,
        'div_after': div_after,
        'weights': flat_w,
        'obs_mean': obs_m,
        'obs_var': obs_v,
        'metrics': metrics,
    }


@pytest.mark.parametrize(
    'device',
    ['cpu'] + (['cuda'] if torch.cuda.is_available() else []),
)
def test_distributed_fast_ppo_and_parallel_welford_two_workers(device: str) -> None:
    results = launch_distributed(_ddp_worker_fn, world_size=2, args=(device,), backend='local')
    r0, r1 = results[0], results[1]

    # Deterministic per-rank seed sharding: seed + rank * 10007
    assert r0['rank_seed'] == shard_seed(42, 0) == 42
    assert r1['rank_seed'] == shard_seed(42, 1) == 42 + 10007

    # Exact single-batch Welford parity (< 1e-6) for BOTH sync_running_norm and distributed_norm_update
    x_cat = torch.cat([r0['x_shard'], r1['x_shard']], dim=0)
    ref = FastRunningNorm(8, eps=1e-4, min_var=0.0)
    ref.update(x_cat)

    for rk in (r0, r1):
        assert abs(rk['norm_count'] - float(ref.count.item())) < 1e-4
        assert float((rk['norm_mean'] - ref.mean).abs().max()) < 1e-6
        assert float((rk['norm_var'] - ref.var).abs().max()) < 1e-6
        assert float((rk['norm2_mean'] - ref.mean).abs().max()) < 1e-6
        assert float((rk['norm2_var'] - ref.var).abs().max()) < 1e-6

    # Bit-identical synced policy weights & running obs normalizers across ranks
    assert r0['div_init'] == 0.0 and r1['div_init'] == 0.0
    assert r0['div_after'] == 0.0 and r1['div_after'] == 0.0
    assert float((r0['weights'] - r1['weights']).abs().max()) == 0.0
    assert float((r0['obs_mean'] - r1['obs_mean']).abs().max()) == 0.0
    assert float((r0['obs_var'] - r1['obs_var']).abs().max()) == 0.0
    assert r0['metrics']['world_size'] == 2.0
    assert r0['metrics']['total_steps'] == 2.0 * (8 * 8)


def test_distributed_single_rank_fallback_and_generic_actor_critic() -> None:
    # Single-rank zero-overhead fallback
    env = _SyntheticVecEnv(4, 6, 3, device='cpu', seed=7)
    ppo = FastGpuPPO(env, FastPPOConfig(horizon=4, epochs=1, num_minibatches=1, use_cuda_graph=False, amp_bf16=False, symmetry_aug=False))
    ddp = DistributedFastPPO(ppo, DistributedConfig(world_size=1, rank=0, seed=7))
    assert not ddp.is_distributed
    assert ddp.max_param_divergence() == 0.0
    m = ddp.train_iteration()
    assert m['total_steps'] == 16.0
    ddp.close()

    # Generic PyTorch nn.Module ActorCritic gradient averaging across 2 ranks
    groups = make_local_groups(2)

    def _generic_worker(rk: int, _ws: int, grp: LocalMultiRankGroup) -> torch.Tensor:
        torch.manual_seed(10 + rk)
        model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2))
        opt = torch.optim.SGD(model.parameters(), lr=0.1)

        class _Holder:
            def __init__(self, m: nn.Module, o: torch.optim.Optimizer) -> None:
                self.model = m
                self.optimizer = o

        wrap = DistributedFastPPO(_Holder(model, opt), DistributedConfig(world_size=2, rank=rk), group=grp)
        x = torch.full((4, 4), float(rk + 1))
        loss = wrap.model(x).square().mean()
        wrap.step_optimizer(loss, max_grad_norm=1.0)
        assert wrap.max_param_divergence() == 0.0
        return torch.cat([p.detach().reshape(-1) for p in wrap.model.parameters()])

    import threading

    out: list[torch.Tensor | None] = [None, None]
    ts = [threading.Thread(target=lambda r=r: out.__setitem__(r, _generic_worker(r, 2, groups[r]))) for r in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=30.0)
    assert out[0] is not None and out[1] is not None
    assert float((out[0] - out[1]).abs().max()) == 0.0


# ---------------------------------------------------------------------------
# 6. Top-Level Lazy Subpackage Hygiene & Phase-4 Exports
# ---------------------------------------------------------------------------
def test_top_level_lazy_subpackages_and_phase4_exports() -> None:
    repo_src = str(Path(__file__).resolve().parents[1] / 'src')
    # Verify `import flexgraph` loads ZERO lazy subpackages, and all Phase-4 exports resolve cleanly
    probe = r"""
import os, sys
sys.path.insert(0, %r)
import flexgraph

lazy_subs = (
    'flexgraph.actuators',
    'flexgraph.assets_zoo',
    'flexgraph.collision',
    'flexgraph.continuum',
    'flexgraph.featherstone',
    'flexgraph.lab',
    'flexgraph.render',
    'flexgraph.sensors',
    'flexgraph.warp',
)
eager = [m for m in lazy_subs if m in sys.modules]
assert eager == [], f'Unexpected eager subpackages on import flexgraph: {eager}'

# Resolve Phase-4 submodules and exported symbols lazily
for sym in (
    'assets_zoo', 'collision', 'actuators', 'render',
    'AssetBundle', 'EqualityDescriptor', 'MeshData', 'SensorSpec', 'TendonSpec',
    'ZOO_ROBOTS', 'list_zoo_robots', 'load_zoo_robot', 'export_zoo_urdf', 'export_zoo_mjcf',
    'load_industrial_urdf', 'load_industrial_mjcf', 'load_mesh_file', 'diagonalize_inertia',
    'DistributedConfig', 'DistributedFastPPO', 'LocalMultiRankGroup', 'sync_running_norm',
    'distributed_norm_update', 'sync_gradients',
    'GpuNarrowphaseEngine', 'GpuRigidStackSolver', 'BoxShape', 'ConvexHullShape', 'TriangleMeshShape',
    'ActuatorElectroMechCfg', 'BrushlessActuatorModel',
    'EqualityConstraintSpec', 'ConstrainedFeatherstoneGpuSolver',
    'GpuPbrCamera', 'PbrCameraCfg', 'PbrMaterial', 'FlexGraphViewer',
):
    assert sym in flexgraph.__all__, f'{sym} missing from flexgraph.__all__'
    val = getattr(flexgraph, sym)
    assert val is not None, f'flexgraph.{sym} resolved to None'

# Also verify optional fluid_sph_gpu exports when present on disk
if os.path.exists(os.path.join(%r, 'flexgraph', 'continuum', 'fluid_sph_gpu.py')):
    for sym in ('SphFluidGpuSolver', 'AeroHydroModel'):
        assert sym in flexgraph.__all__
        assert getattr(flexgraph, sym) is not None

print('PHASE4_LAZY_OK')
""" % (repo_src, repo_src)
    res = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, check=True)
    assert 'PHASE4_LAZY_OK' in res.stdout


# ---------------------------------------------------------------------------
# 7. MuJoCo 4.1+ Zoo MJCF Compilation, <flexcomp> / sidesite & mujoco.batch
# ---------------------------------------------------------------------------
def test_mujoco_41_zoo_mjcf_compile_flexcomp_and_batch() -> None:
    mujoco = pytest.importorskip('mujoco')
    import mujoco.batch as mj_batch

    mj_ver = str(mujoco.__version__)
    assert int(mj_ver.split('.')[0]) >= 4, f'Expected MuJoCo 4.x, got {mj_ver}'

    # 1. Every exported zoo robot MJCF compiles and steps cleanly in MuJoCo 4.1+
    for name in list_zoo_robots():
        xml = export_zoo_mjcf(name)
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        for _ in range(10):
            mujoco.mj_step(m, d)
        assert np.all(np.isfinite(d.qpos)), f'{name} non-finite qpos in MuJoCo {mj_ver}'
        assert np.all(np.isfinite(d.qvel)), f'{name} non-finite qvel in MuJoCo {mj_ver}'

    # 2. Verify MuJoCo 4.1+ native mujoco.batch.Batch parallel stepping on unitree_go2
    go2_m = mujoco.MjModel.from_xml_string(export_zoo_mjcf('unitree_go2'))
    batch = mj_batch.Batch(go2_m, nsim=8, nthread=4, persistent=True)
    batch.reset()
    for _ in range(20):
        batch.step()
    for i in range(8):
        di = batch.get_data(i)
        assert np.all(np.isfinite(di.qpos)) and np.all(np.isfinite(di.qvel))

    # 3. Importer handles MuJoCo 4.1+ <flexcomp>, deprecated <composite> warning, & tendon sidesite
    mjcf_41 = """<mujoco model="mj41_features">
      <compiler angle="radian"/>
      <worldbody>
        <flexcomp name="soft_pad" type="grid" count="3 3 2" spacing="0.02 0.02 0.02" dim="3" radius="0.004" mass="0.2" pos="0 0 0.2"/>
        <composite type="grid" count="2 2 1"/>
        <body name="base" pos="0 0 0.5">
          <freejoint/>
          <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
          <geom name="wrap_cyl" type="cylinder" size="0.02 0.05"/>
          <site name="s0" pos="-0.05 0 0"/>
          <site name="s1" pos="0.05 0 0"/>
          <site name="s_side" pos="0 0.04 0"/>
        </body>
      </worldbody>
      <tendon>
        <spatial name="wrap_t" width="0.002">
          <site site="s0"/>
          <geom geom="wrap_cyl" sidesite="s_side"/>
          <site site="s1"/>
        </spatial>
      </tendon>
    </mujoco>"""
    bundle = load_industrial_mjcf(mjcf_41)
    assert bundle.metadata['n_flexcomps'] == 1
    assert bundle.metadata['flexcomps'][0]['name'] == 'soft_pad'
    assert bundle.metadata['flexcomps'][0]['type'] == 'grid'
    assert bundle.metadata['flexcomps'][0]['count'] == [3, 3, 2]
    warns = ' | '.join(bundle.metadata.get('warnings', ()))
    assert 'deprecated MJCF <composite>' in warns
    assert 'sidesite=' in warns
    print(f'\n[MuJoCo {mj_ver} Zoo + Batch + <flexcomp> Audit] 6/6 zoo MJCFs + Batch(8, 4T) + flexcomp OK')
