"""End-to-end verification for Track 4: URDF/MJCF -> Featherstone routing & ``flexgraph.lab`` integration."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch

import flexgraph
from flexgraph.featherstone import (
    ArticulationTree,
    FeatherstoneGpuSolver,
    FeatherstoneRefSolver,
    build_go2_rigid_quadruped_graph,
    build_rigid_humanoid_graph,
    compile_articulation_tree,
    is_featherstone_compatible,
    is_featherstone_gpu_available,
)
from flexgraph.gpu_nvrtc import FlexGraphGpuSolver, is_gpu_nvrtc_available
from flexgraph.graph import (
    build_quadruped_flex_spine_graph,
    build_serpworm_graph,
    build_tendon_soft_gripper_graph,
    build_tensegrity_6bar_graph,
    load_graph_from_mjcf,
    load_graph_from_urdf,
)
import flexgraph.lab as fgl
from flexgraph.lab import (
    ArticulationCfg,
    Go2RigidQuadrupedEnv,
    Go2RigidQuadrupedEnvCfg,
    InitStateCfg,
    InteractiveScene,
    InteractiveSceneCfg,
    QuadrupedFlexSpineEnv,
    QuadrupedFlexSpineEnvCfg,
    RigidHumanoidEnv,
    RigidHumanoidEnvCfg,
    RslRlVecEnvWrapper,
    SimulationCfg,
    SimulationContext,
    TerrainCfg,
    configclass,
    push_by_setting_velocity,
    reset_joints_by_offset,
    reset_root_state_uniform,
)
from flexgraph.rust_backend import RustGraphSolverBackend, create_solver

_FS_GPU_OK = is_featherstone_gpu_available()
_GPU_OK = is_gpu_nvrtc_available()


# ---------------------------------------------------------------------------
# Realistic Multi-Leg Quadruped URDF & MJCF Fixtures
# ---------------------------------------------------------------------------
def _make_quadruped_urdf_xml() -> str:
    """Realistic 12-DoF 4-leg quadruped ROS URDF with torso box, thigh/calf capsules, and rubber sphere feet."""
    z_torso = 0.34
    half_wb = 0.19
    half_hip_y = 0.05
    abd_y = 0.08
    l_thigh = 0.16
    l_calf = 0.16
    r_foot = 0.02

    lines = [
        '<robot name="urdf_quadruped_12dof">',
        f'  <link name="torso" xyz="0 0 {z_torso:.4f}" rpy="0 0 0">',
        '    <inertial>',
        '      <origin xyz="0 0 0" rpy="0 0 0"/>',
        '      <mass value="3.6"/>',
        '      <inertia ixx="0.018" ixy="0" ixz="0" iyy="0.055" iyz="0" izz="0.062"/>',
        '    </inertial>',
        '    <collision>',
        '      <origin xyz="0 0 0" rpy="0 0 0"/>',
        '      <geometry><box size="0.34 0.16 0.09"/></geometry>',
        '    </collision>',
        '  </link>',
    ]
    legs = (
        ('FL', +1.0, +1.0),
        ('FR', +1.0, -1.0),
        ('RL', -1.0, +1.0),
        ('RR', -1.0, -1.0),
    )
    for lbl, xs, ys in legs:
        lines.extend([
            f'  <link name="{lbl}_hip">',
            '    <inertial>',
            f'      <origin xyz="0 {ys * 0.02:.3f} 0" rpy="0 0 0"/>',
            '      <mass value="0.35"/>',
            '      <inertia ixx="0.0004" ixy="0" ixz="0" iyy="0.0005" iyz="0" izz="0.0004"/>',
            '    </inertial>',
            '  </link>',
            f'  <joint name="{lbl}_hip_joint" type="revolute">',
            '    <parent link="torso"/>',
            f'    <child link="{lbl}_hip"/>',
            f'    <origin xyz="{xs * half_wb:.4f} {ys * half_hip_y:.4f} 0" rpy="0 0 0"/>',
            '    <axis xyz="1 0 0"/>',
            '    <limit lower="-0.8" upper="0.8" effort="24.0" velocity="20.0"/>',
            '  </joint>',
            f'  <link name="{lbl}_thigh">',
            '    <inertial>',
            f'      <origin xyz="0 0 {-0.5 * l_thigh:.4f}" rpy="0 0 0"/>',
            '      <mass value="0.55"/>',
            '      <inertia ixx="0.0022" ixy="0" ixz="0" iyy="0.0022" iyz="0" izz="0.0006"/>',
            '    </inertial>',
            '    <collision>',
            f'      <origin xyz="0 0 {-0.5 * l_thigh:.4f}" rpy="0 0 0"/>',
            f'      <geometry><capsule radius="0.018" length="{l_thigh - 0.04:.4f}"/></geometry>',
            '    </collision>',
            '  </link>',
            f'  <joint name="{lbl}_thigh_joint" type="revolute">',
            f'    <parent link="{lbl}_hip"/>',
            f'    <child link="{lbl}_thigh"/>',
            f'    <origin xyz="0 {ys * abd_y:.4f} 0" rpy="0 0 0"/>',
            '    <axis xyz="0 1 0"/>',
            '    <limit lower="-1.4" upper="1.8" effort="24.0" velocity="20.0"/>',
            '  </joint>',
            f'  <link name="{lbl}_calf">',
            '    <inertial>',
            f'      <origin xyz="0 0 {-0.5 * l_calf:.4f}" rpy="0 0 0"/>',
            '      <mass value="0.22"/>',
            '      <inertia ixx="0.0009" ixy="0" ixz="0" iyy="0.0009" iyz="0" izz="0.0002"/>',
            '    </inertial>',
            '    <collision>',
            f'      <origin xyz="0 0 {-l_calf:.4f}" rpy="0 0 0"/>',
            f'      <geometry><sphere radius="{r_foot:.4f}"/></geometry>',
            '    </collision>',
            '  </link>',
            f'  <joint name="{lbl}_calf_joint" type="revolute">',
            f'    <parent link="{lbl}_thigh"/>',
            f'    <child link="{lbl}_calf"/>',
            f'    <origin xyz="0 0 {-l_thigh:.4f}" rpy="0 0 0"/>',
            '    <axis xyz="0 1 0"/>',
            '    <limit lower="-2.2" upper="1.2" effort="32.0" velocity="20.0"/>',
            '  </joint>',
        ])
    lines.append('</robot>')
    return '\n'.join(lines)


def _make_quadruped_mjcf_xml() -> str:
    """Realistic 12-DoF 4-leg quadruped MuJoCo MJCF with freejoint, hinge joints, geoms, and position actuators."""
    z_torso = 0.34
    half_wb = 0.19
    half_hip_y = 0.05
    abd_y = 0.08
    l_thigh = 0.16
    l_calf = 0.16
    r_foot = 0.02

    legs = (
        ('FL', +1.0, +1.0),
        ('FR', +1.0, -1.0),
        ('RL', -1.0, +1.0),
        ('RR', -1.0, -1.0),
    )
    body_blocks: list[str] = []
    act_blocks: list[str] = []
    for lbl, xs, ys in legs:
        body_blocks.append(
            f"""
        <body name="{lbl}_hip" pos="{xs * half_wb:.4f} {ys * half_hip_y:.4f} 0">
          <inertial pos="0 {ys * 0.02:.3f} 0" mass="0.35" diaginertia="0.0004 0.0005 0.0004"/>
          <joint name="{lbl}_hip_joint" type="hinge" axis="1 0 0" range="-0.8 0.8" damping="0.6"/>
          <body name="{lbl}_thigh" pos="0 {ys * abd_y:.4f} 0">
            <inertial pos="0 0 {-0.5 * l_thigh:.4f}" mass="0.55" diaginertia="0.0022 0.0022 0.0006"/>
            <joint name="{lbl}_thigh_joint" type="hinge" axis="0 1 0" range="-1.4 1.8" damping="0.6"/>
            <geom name="{lbl}_thigh_geom" type="capsule" fromto="0 0 -0.02 0 0 {-l_thigh + 0.02:.4f}" size="0.018" friction="0.7 0.005 0.0001"/>
            <body name="{lbl}_calf" pos="0 0 {-l_thigh:.4f}">
              <inertial pos="0 0 {-0.5 * l_calf:.4f}" mass="0.22" diaginertia="0.0009 0.0009 0.0002"/>
              <joint name="{lbl}_calf_joint" type="hinge" axis="0 1 0" range="-2.2 1.2" damping="0.6"/>
              <geom name="{lbl}_foot_geom" type="sphere" pos="0 0 {-l_calf:.4f}" size="{r_foot:.4f}" friction="1.0 0.005 0.0001"/>
            </body>
          </body>
        </body>"""
        )
        act_blocks.extend([
            f'    <position name="{lbl}_hip_act" joint="{lbl}_hip_joint" kp="30.0" kv="0.8" forcerange="-24 24"/>',
            f'    <position name="{lbl}_thigh_act" joint="{lbl}_thigh_joint" kp="30.0" kv="0.8" forcerange="-24 24"/>',
            f'    <position name="{lbl}_calf_act" joint="{lbl}_calf_joint" kp="30.0" kv="0.8" forcerange="-32 32"/>',
        ])

    return (
        '<mujoco model="mjcf_quadruped_12dof">\n'
        '  <compiler angle="radian"/>\n'
        '  <option gravity="0 0 -9.81"/>\n'
        '  <worldbody>\n'
        f'    <body name="torso" pos="0 0 {z_torso:.4f}">\n'
        '      <freejoint name="root"/>\n'
        '      <inertial pos="0 0 0" mass="3.6" diaginertia="0.018 0.055 0.062"/>\n'
        '      <geom name="torso_box" type="box" size="0.17 0.08 0.045" friction="0.6 0.005 0.0001"/>\n'
        + ''.join(body_blocks)
        + '\n    </body>\n'
        '  </worldbody>\n'
        '  <actuator>\n'
        + '\n'.join(act_blocks)
        + '\n  </actuator>\n'
        '</mujoco>'
    )


def _make_closed_loop_urdf_xml() -> str:
    """Synthetic closed-loop URDF (body_c has 2 parents) that must fall back to maximal-coordinate GPU."""
    return """<robot name="closed_loop_4bar">
      <link name="base" xyz="0 0 0.2"><inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01"/></inertial></link>
      <link name="link_a" xyz="0.1 0 0.2"><inertial><mass value="0.2"/><inertia ixx="0.001" iyy="0.001" izz="0.001"/></inertial></link>
      <link name="link_b" xyz="-0.1 0 0.2"><inertial><mass value="0.2"/><inertia ixx="0.001" iyy="0.001" izz="0.001"/></inertial></link>
      <link name="link_c" xyz="0 0 0.1"><inertial><mass value="0.2"/><inertia ixx="0.001" iyy="0.001" izz="0.001"/></inertial></link>
      <joint name="j1" type="revolute"><parent link="base"/><child link="link_a"/><origin xyz="0.1 0 0"/><axis xyz="0 1 0"/></joint>
      <joint name="j2" type="revolute"><parent link="base"/><child link="link_b"/><origin xyz="-0.1 0 0"/><axis xyz="0 1 0"/></joint>
      <joint name="j3" type="revolute"><parent link="link_a"/><child link="link_c"/><origin xyz="-0.1 0 -0.1"/><axis xyz="0 1 0"/></joint>
      <joint name="j4" type="revolute"><parent link="link_b"/><child link="link_c"/><origin xyz="0.1 0 -0.1"/><axis xyz="0 1 0"/></joint>
    </robot>"""


# ---------------------------------------------------------------------------
# 1. URDF & MJCF Quadrupeds Directly Into FeatherstoneGpuSolver (dt = 5 ms)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not _FS_GPU_OK, reason='CUDA + NVRTC required for FeatherstoneGpuSolver')
def test_urdf_quadruped_to_featherstone_gpu_stand_and_step(tmp_path: Path) -> None:
    urdf_xml = _make_quadruped_urdf_xml()
    g = load_graph_from_urdf(urdf_xml)
    ok, reason = is_featherstone_compatible(g)
    assert ok, f'Expected URDF quadruped to be Featherstone-compatible, got: {reason}'
    tree = compile_articulation_tree(g)
    assert isinstance(tree, ArticulationTree)
    assert tree.n_bodies == 13
    assert tree.n_q == 19
    assert tree.n_v == 18
    assert tree.n_act == 12

    # Increase joint PD slightly via solver graph for crisp standing under 5ms stepping
    for jt in g.joints:
        jt.kp = 30.0
        jt.kd = 0.8

    solver = create_solver(g, backend='auto_gpu', batch=16, dt=0.005, device='cuda', dtype=torch.float32)
    assert isinstance(solver, FeatherstoneGpuSolver)
    assert solver.active_backend == 'featherstone_gpu_nvrtc'

    # Stand quietly for 0.30s (60 substeps @ 5ms)
    stand_tgt = torch.zeros((16, 12), device='cuda', dtype=torch.float32)
    for _ in range(15):
        solver.step(stand_tgt, steps=4)
    assert not bool(solver.failed_mask.any().item())
    assert torch.isfinite(solver.x).all() and torch.isfinite(solver.v).all()
    torso_z = float(solver.x[:, 0, 2].mean().item())
    assert 0.25 <= torso_z <= 0.40, f'Unexpected URDF quadruped standing height z={torso_z:.4f}'
    total_fz = float(solver.body_contact_forces[:, :, 2].sum(dim=-1).mean().item())
    assert total_fz > 30.0, f'Expected ground support reaction on URDF quadruped feet, got Fz={total_fz:.2f}'

    # Sinusoidal diagonal stepping for 0.30s (60 substeps @ 5ms)
    for k in range(15):
        phase = 2.0 * math.pi * (k / 10.0)
        s = math.sin(phase)
        tgt = torch.zeros((16, 12), device='cuda', dtype=torch.float32)
        # Alternate FL/RR vs FR/RL thigh & knee flexion
        for leg_i, sgn in enumerate((+1.0, -1.0, -1.0, +1.0)):
            tgt[:, leg_i * 3 + 1] = 0.22 * sgn * s
            tgt[:, leg_i * 3 + 2] = -0.35 * max(0.0, sgn * s)
        solver.step(tgt, steps=4)
    assert not bool(solver.failed_mask.any().item())
    assert torch.isfinite(solver.x).all() and torch.isfinite(solver.joint_pos).all()
    assert float(solver.x[:, 0, 2].min().item()) > 0.20
    solver.close()

    # Also verify loading from URDF file path through ArticulationCfg + InteractiveScene(backend='featherstone')
    urdf_file = tmp_path / 'quadruped.urdf'
    urdf_file.write_text(urdf_xml, encoding='utf-8')

    @configclass
    class _UrdfSceneCfg(InteractiveSceneCfg):
        num_envs: int = 4
        robot: ArticulationCfg = ArticulationCfg(urdf_path=str(urdf_file), root_body_name='torso')

    scene = InteractiveScene(
        _UrdfSceneCfg(),
        sim_cfg=SimulationCfg(dt=0.005, device='cuda', backend='featherstone', physics_dtype='float32', use_cuda_graph=False),
    )
    assert isinstance(scene.sim.solver, FeatherstoneGpuSolver)
    scene.reset()
    scene.sim.step(substeps=8)
    scene.update(0.04)
    assert torch.isfinite(scene['robot'].data.root_pos_w).all()
    scene.close()


@pytest.mark.skipif(not _FS_GPU_OK, reason='CUDA + NVRTC required for FeatherstoneGpuSolver')
def test_mjcf_quadruped_to_featherstone_gpu_stand_and_step(tmp_path: Path) -> None:
    mjcf_xml = _make_quadruped_mjcf_xml()
    g = load_graph_from_mjcf(mjcf_xml)
    ok, reason = is_featherstone_compatible(g)
    assert ok, f'Expected MJCF quadruped to be Featherstone-compatible, got: {reason}'
    tree = compile_articulation_tree(g)
    assert tree.n_bodies == 13
    assert tree.n_q == 19
    assert tree.n_v == 18
    assert tree.n_act == 12

    solver = create_solver(g, backend='featherstone', batch=16, dt=0.005, device='cuda', dtype=torch.float32)
    assert isinstance(solver, FeatherstoneGpuSolver)

    stand_tgt = torch.zeros((16, 12), device='cuda', dtype=torch.float32)
    for _ in range(15):
        solver.step(stand_tgt, steps=4)
    assert not bool(solver.failed_mask.any().item())
    assert torch.isfinite(solver.x).all() and torch.isfinite(solver.v).all()
    torso_z = float(solver.x[:, 0, 2].mean().item())
    assert 0.25 <= torso_z <= 0.40, f'Unexpected MJCF quadruped standing height z={torso_z:.4f}'
    total_fz = float(solver.body_contact_forces[:, :, 2].sum(dim=-1).mean().item())
    assert total_fz > 30.0, f'Expected ground support reaction on MJCF quadruped feet, got Fz={total_fz:.2f}'

    # Sinusoidal diagonal stepping for 0.30s
    for k in range(15):
        phase = 2.0 * math.pi * (k / 10.0)
        s = math.sin(phase)
        tgt = torch.zeros((16, 12), device='cuda', dtype=torch.float32)
        for leg_i, sgn in enumerate((+1.0, -1.0, -1.0, +1.0)):
            tgt[:, leg_i * 3 + 1] = 0.22 * sgn * s
            tgt[:, leg_i * 3 + 2] = -0.35 * max(0.0, sgn * s)
        solver.step(tgt, steps=4)
    assert not bool(solver.failed_mask.any().item())
    assert torch.isfinite(solver.x).all()
    assert float(solver.x[:, 0, 2].min().item()) > 0.20
    solver.close()

    # Also verify MJCF file path via ArticulationCfg + SimulationContext(backend='auto_gpu')
    mjcf_file = tmp_path / 'quadruped.xml'
    mjcf_file.write_text(mjcf_xml, encoding='utf-8')

    @configclass
    class _MjcfSceneCfg(InteractiveSceneCfg):
        num_envs: int = 4
        robot: ArticulationCfg = ArticulationCfg(mjcf_path=str(mjcf_file), root_body_name='torso')

    scene = InteractiveScene(
        _MjcfSceneCfg(),
        sim_cfg=SimulationCfg(dt=0.005, device='cuda', backend='auto_gpu', physics_dtype='float32', use_cuda_graph=False),
    )
    assert isinstance(scene.sim.solver, FeatherstoneGpuSolver)
    scene.reset()
    scene.sim.step(substeps=8)
    scene.update(0.04)
    assert torch.isfinite(scene['robot'].data.root_pos_w).all()
    scene.close()


# ---------------------------------------------------------------------------
# 2. create_solver(..., backend='auto_gpu' | 'featherstone' | 'auto') Routing
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not (_FS_GPU_OK and _GPU_OK), reason='CUDA + NVRTC required for auto_gpu routing tests')
def test_create_solver_auto_gpu_and_fallback_routing() -> None:
    # 1. Articulated rigid trees -> FeatherstoneGpuSolver
    go2_g = build_go2_rigid_quadruped_graph()
    s_go2 = create_solver(go2_g, backend='auto_gpu', batch=4, dt=0.005, device='cuda', dtype=torch.float32)
    assert isinstance(s_go2, FeatherstoneGpuSolver)
    s_go2.step(steps=4)
    assert torch.isfinite(s_go2.x).all()
    s_go2.close()

    hum_g = build_rigid_humanoid_graph()
    s_hum = create_solver(hum_g, backend='auto_gpu', batch=4, dt=0.005, device='cuda', dtype=torch.float32)
    assert isinstance(s_hum, FeatherstoneGpuSolver)
    s_hum.step(steps=4)
    assert torch.isfinite(s_hum.x).all()
    s_hum.close()

    # 2. Hybrid tree + dual leaf-spring beams -> FeatherstoneGpuSolver (24-DoF hybrid!)
    qfs_g = build_quadruped_flex_spine_graph(elements_per_spine=4)
    s_qfs = create_solver(qfs_g, backend='auto_gpu', batch=4, dt=0.002, device='cuda', dtype=torch.float32)
    assert isinstance(s_qfs, FeatherstoneGpuSolver)
    assert s_qfs.tree.has_beams and s_qfs.n_v == 24
    s_qfs.step(steps=4)
    assert torch.isfinite(s_qfs.x).all()
    s_qfs.close()

    # 3. Tendon-driven / closed-loop topologies -> clean fallback to FlexGraphGpuSolver!
    for ineligible_g in (
        build_serpworm_graph(n_segments=2, elements_per_strip=4),
        build_tensegrity_6bar_graph(elements_per_cable=2),
        build_tendon_soft_gripper_graph(elements_per_hinge=2),
        load_graph_from_urdf(_make_closed_loop_urdf_xml()),
    ):
        s_fb = create_solver(ineligible_g, backend='auto_gpu', batch=2, dt=0.001, device='cuda', dtype=torch.float32)
        assert isinstance(s_fb, FlexGraphGpuSolver), f'Expected FlexGraphGpuSolver fallback for {ineligible_g.name}'
        s_fb.step(steps=2)
        assert torch.isfinite(s_fb.x).all()
        s_fb.close()

    # 4. Featherstone CPU reference routing via backend='featherstone_ref'
    s_ref = create_solver(go2_g, backend='featherstone_ref', dt=0.005, device='cpu', dtype=torch.float64)
    assert isinstance(s_ref, FeatherstoneRefSolver)
    s_ref.step(steps=2)
    assert torch.isfinite(s_ref.x).all()

    # 5. Legacy backend='auto' preserves RustGraphSolverBackend contract
    s_legacy = create_solver(build_serpworm_graph(n_segments=2, elements_per_strip=4), backend='auto', batch=1, dt=0.001)
    assert isinstance(s_legacy, RustGraphSolverBackend)
    s_legacy.close()


# ---------------------------------------------------------------------------
# 3. Go2RigidQuadrupedEnv (flat / rough / stairs) + DR + Pushes + RslRlVecEnvWrapper
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not _FS_GPU_OK, reason='CUDA + NVRTC required for Go2RigidQuadrupedEnv')
@pytest.mark.parametrize('terrain_kind', ['flat', 'rough', 'stairs'])
def test_go2_rigid_quadruped_env_terrains_and_sensors(terrain_kind: str) -> None:
    env = Go2RigidQuadrupedEnv(terrain=terrain_kind, num_envs=8)
    assert isinstance(env.sim.solver, FeatherstoneGpuSolver)
    assert env.sim.active_backend == 'featherstone_gpu_nvrtc'
    assert env.physics_dt == pytest.approx(0.005)
    assert env.cfg.decimation == 4
    assert env.step_dt == pytest.approx(0.020)

    obs, _ = env.reset()
    assert obs['policy'].shape == (8, 68)
    assert torch.isfinite(obs['policy']).all()

    zero_act = torch.zeros((8, 12), device=env.device, dtype=torch.float32)
    for _ in range(25):
        obs, rew, term, trunc, extras = env.step(zero_act)
        assert torch.isfinite(obs['policy']).all()
        assert torch.isfinite(rew).all()

    robot = env.scene['robot']
    feet_sens = env.scene['contact_forces']
    undesired_sens = env.scene['undesired_contact_forces']
    scanner = env.scene['height_scanner']

    assert not bool(env.sim.failed_mask.any().item())
    assert feet_sens.data.net_forces_w.shape == (8, 4, 3)
    assert scanner.data.height_grid.shape == (8, 5, 4)
    assert bool(scanner.data.hit_mask.all())

    if terrain_kind == 'flat':
        z_mean = float(robot.data.root_pos_w[:, 2].mean().item())
        assert 0.22 <= z_mean <= 0.36, f'Go2 flat standing height out of range: {z_mean:.4f}'
        cos_tilt = float((-robot.data.projected_gravity_b[:, 2]).min().item())
        assert cos_tilt > math.cos(math.radians(10.0)), f'Go2 tilted on flat floor: cos_tilt={cos_tilt:.4f}'
        foot_fz = float(feet_sens.data.normal_force_magnitudes.sum(dim=-1).mean().item())
        assert foot_fz > 100.0, f'Expected ~145 N total foot support on Go2, got {foot_fz:.2f} N'
        assert float(undesired_sens.data.normal_force_magnitudes.max().item()) < 1e-3

    # Verify RslRlVecEnvWrapper end-to-end on flat terrain
    if terrain_kind == 'flat':
        vec = RslRlVecEnvWrapper(env, clip_actions=4.0)
        assert vec.num_envs == 8
        assert vec.num_obs == 68
        assert vec.num_actions == 12
        pol, info = vec.get_observations()
        assert pol.shape == (8, 68) and 'observations' in info
        for _ in range(5):
            pol, rew, dones, ex = vec.step(torch.zeros((8, 12), device=vec.device))
            assert pol.shape == (8, 68) and rew.shape == (8,) and dones.shape == (8,)
            assert torch.isfinite(pol).all() and torch.isfinite(rew).all()
            assert 'time_outs' in ex
        vec.close()
    else:
        env.close()


@pytest.mark.skipif(not _FS_GPU_OK, reason='CUDA + NVRTC required for Featherstone EventManager bridge tests')
def test_featherstone_event_manager_dr_push_and_state_resets() -> None:
    cfg = Go2RigidQuadrupedEnvCfg()
    cfg.scene.num_envs = 8
    cfg.sim = cfg.sim.replace(use_cuda_graph=False)
    env = Go2RigidQuadrupedEnv(cfg)
    env.reset()

    solver: FeatherstoneGpuSolver = env.sim.solver
    # 1. Verify randomize_flexgraph_physics populated per-env DR scales on GPU
    assert float((solver.st_dr_mass_scale[:8] - 1.0).abs().max().item()) > 1e-4
    assert float((solver.st_dr_mu_scale[:8] - 1.0).abs().max().item()) > 1e-4
    assert float((solver.st_dr_kp_scale[:8] - 1.0).abs().max().item()) > 1e-4
    assert float((solver.st_dr_kd_scale[:8] - 1.0).abs().max().item()) > 1e-4

    # 2. Verify push_by_setting_velocity actually propagates into Featherstone qd and moves the pushed env!
    x0_before = env.scene['robot'].data.root_pos_w[:, 0].clone()
    push_by_setting_velocity(
        env,
        torch.tensor([0, 2], device=env.device, dtype=torch.long),
        velocity_range={'x': (1.5, 1.5), 'y': (0.0, 0.0)},
    )
    env.step(torch.zeros((8, 12), device=env.device, dtype=torch.float32))
    dx = env.scene['robot'].data.root_pos_w[:, 0] - x0_before
    assert float(dx[0].item()) > 0.015, f'Expected pushed env 0 to move +X, got dx={float(dx[0].item()):.5f}'
    assert float(dx[2].item()) > 0.015, f'Expected pushed env 2 to move +X, got dx={float(dx[2].item()):.5f}'
    assert abs(float(dx[1].item())) < 0.005, f'Unpushed env 1 should stay still, got dx={float(dx[1].item()):.5f}'

    # 3. Verify reset_root_state_uniform and reset_joints_by_offset propagate into Featherstone (q, qd)!
    reset_root_state_uniform(
        env,
        torch.tensor([3], device=env.device, dtype=torch.long),
        pose_range={'x': (0.5, 0.5), 'z': (0.05, 0.05)},
    )
    reset_joints_by_offset(
        env,
        torch.tensor([3], device=env.device, dtype=torch.long),
        position_range=(0.10, 0.10),
    )
    env.sim.step(substeps=1)
    assert abs(float(solver.x[3, 0, 0].item()) - 0.5) < 0.02
    assert float(solver.x[3, 0, 2].item()) > 0.35
    assert abs(float(solver.joint_pos[3, 0].item()) - 0.10) < 0.03

    # 4. Verify reset_envs on a sibling env preserves pending external edits on unreset envs!
    x4_before = env.scene['robot'].data.root_pos_w[4, 0].clone()
    push_by_setting_velocity(
        env,
        torch.tensor([4], device=env.device, dtype=torch.long),
        velocity_range={'x': (1.5, 1.5), 'y': (0.0, 0.0)},
    )
    env.sim.reset_envs([5])
    env.step(torch.zeros((8, 12), device=env.device, dtype=torch.float32))
    dx4 = float((env.scene['robot'].data.root_pos_w[4, 0] - x4_before).item())
    assert dx4 > 0.015, f'Expected env 4 push to survive sibling reset_envs([5]), got dx4={dx4:.5f}'
    env.close()


# ---------------------------------------------------------------------------
# 4. RigidHumanoidEnv (12-DoF & 18-DoF) + RslRlVecEnvWrapper
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not _FS_GPU_OK, reason='CUDA + NVRTC required for RigidHumanoidEnv')
@pytest.mark.parametrize('include_arms', [False, True])
def test_rigid_humanoid_env_end_to_end(include_arms: bool) -> None:
    env = RigidHumanoidEnv(include_arms=include_arms, num_envs=8)
    assert isinstance(env.sim.solver, FeatherstoneGpuSolver)
    assert env.sim.active_backend == 'featherstone_gpu_nvrtc'
    assert env.physics_dt == pytest.approx(0.005)
    assert env.cfg.decimation == 4

    exp_act = 18 if include_arms else 12
    assert env.action_manager.total_action_dim == exp_act

    vec = RslRlVecEnvWrapper(env, clip_actions=4.0)
    pol, _ = vec.reset()
    assert pol.shape[0] == 8 and torch.isfinite(pol).all()

    for _ in range(15):
        pol, rew, dones, ex = vec.step(torch.zeros((8, exp_act), device=vec.device))
        assert torch.isfinite(pol).all()
        assert torch.isfinite(rew).all()
        assert 'time_outs' in ex
    assert not bool(env.sim.failed_mask.any().item())
    vec.close()


# ---------------------------------------------------------------------------
# 5. Hybrid QuadrupedFlexSpineEnv(backend='featherstone') End-to-End
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not _FS_GPU_OK, reason='CUDA + NVRTC required for hybrid QuadrupedFlexSpineEnv')
@pytest.mark.parametrize('dt,dec', [(0.001, 10), (0.005, 4)])
def test_quadruped_flex_spine_env_featherstone_hybrid(dt: float, dec: int) -> None:
    env = QuadrupedFlexSpineEnv(backend='featherstone', num_envs=8, dt=dt, decimation=dec)
    assert isinstance(env.sim.solver, FeatherstoneGpuSolver)
    assert env.sim.solver.tree.has_beams
    assert env.sim.solver.n_v == 24
    assert env.sim.solver.n_beams == 2

    vec = RslRlVecEnvWrapper(env, clip_actions=2.0)
    assert vec.num_obs == 60
    assert vec.num_actions == 12
    pol, _ = vec.reset()
    assert pol.shape == (8, 60) and torch.isfinite(pol).all()

    act = torch.zeros((8, 12), device=vec.device, dtype=torch.float32)
    for _ in range(10):
        pol, rew, dones, ex = vec.step(act)
        assert pol.shape == (8, 60)
        assert torch.isfinite(pol).all()
        assert torch.isfinite(rew).all()

    robot = env.scene['robot']
    assert robot.data.beam_node_pos_w.shape[0] == 8
    assert robot.data.beam_node_pos_w.shape[1] > 0
    assert torch.isfinite(robot.data.beam_node_pos_w).all()
    assert not bool(env.sim.failed_mask.any().item())
    vec.close()


# ---------------------------------------------------------------------------
# 6. Exports & Backward-Compatibility Checks
# ---------------------------------------------------------------------------
def test_core_featherstone_and_lab_exports() -> None:
    for sym in (
        'FeatherstoneGpuSolver',
        'FeatherstoneRefSolver',
        'FeatherstoneDiffGpuSolver',
        'ArticulationTree',
        'compile_articulation_tree',
        'build_go2_rigid_quadruped_graph',
        'build_rigid_humanoid_graph',
        'Go2RigidQuadrupedEnv',
        'Go2RigidQuadrupedEnvCfg',
        'RigidHumanoidEnv',
        'RigidHumanoidEnvCfg',
        'FusedGo2QuadrupedEnv',
        'FastGpuPPO',
        'FlexGraphGpuSolver',
        'create_solver',
        'load_graph_from_urdf',
        'load_graph_from_mjcf',
    ):
        assert hasattr(flexgraph, sym), f'Missing top-level export flexgraph.{sym}'
        assert sym in flexgraph.__all__, f'Missing flexgraph.__all__ entry {sym!r}'

    for sym in (
        'Go2RigidQuadrupedEnv',
        'Go2RigidQuadrupedEnvCfg',
        'RigidHumanoidEnv',
        'RigidHumanoidEnvCfg',
        'FusedGo2QuadrupedEnv',
        'FastGpuPPO',
        'QuadrupedFlexSpineEnv',
        'QuadrupedFlexSpineEnvCfg',
        'SerpWormLocomotionEnv',
        'DynamicSoftGripperEnv',
        'RslRlVecEnvWrapper',
        'SimulationContext',
    ):
        assert hasattr(fgl, sym), f'Missing lab export flexgraph.lab.{sym}'
        assert sym in fgl.__all__, f'Missing flexgraph.lab.__all__ entry {sym!r}'

    # Verify plain `import flexgraph` preserves lazy subpackage loading (Phase-2 invariant)
    probe = (
        "import sys, flexgraph; "
        "eager = [m for m in ('flexgraph.warp','flexgraph.sensors','flexgraph.continuum','flexgraph.featherstone','flexgraph.lab') if m in sys.modules]; "
        "assert eager == [], f'Unexpected eager subpackages: {eager}'; "
        "from flexgraph import FeatherstoneGpuSolver, FeatherstoneDiffGpuSolver, Go2RigidQuadrupedEnv, FusedGo2QuadrupedEnv, FastGpuPPO; "
        "print('LAZY_OK')"
    )
    res = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, check=True)
    assert 'LAZY_OK' in res.stdout
