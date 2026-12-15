"""Comprehensive verification suite for ``flexgraph.lab`` (IsaacLab-on-FlexGraph)."""
from __future__ import annotations

import argparse
import sys
import time

import pytest
import torch

from flexgraph.diff_gpu import is_diff_gpu_available
from flexgraph.gpu_nvrtc import is_gpu_nvrtc_available
from flexgraph.graph import build_quadruped_flex_spine_graph, build_serpworm_graph
import flexgraph.lab as fgl
from flexgraph.lab import (
    AppLauncher,
    ArticulationCfg,
    ContactSensorCfg,
    DeformableObjectCfg,
    DeltaActuatorActionCfg,
    DifferentiableEnvWrapper,
    DirectRLEnv,
    DirectRLEnvCfg,
    DynamicSoftGripperEnv,
    DynamicSoftGripperEnvCfg,
    EventManager,
    EventTermCfg,
    GridPatternCfg,
    InitStateCfg,
    InteractiveScene,
    InteractiveSceneCfg,
    JointPositionActionCfg,
    MISSING,
    ManagerBasedRLEnv,
    ManagerBasedRLEnvCfg,
    ObservationGroupCfg,
    ObservationManager,
    ObservationTermCfg,
    QuadrupedFlexSpineEnv,
    QuadrupedFlexSpineEnvCfg,
    RayCasterCfg,
    RewardManager,
    RewardTermCfg,
    RigidObjectCfg,
    RslRlVecEnvWrapper,
    SceneEntityCfg,
    SerpWormLocomotionEnv,
    SerpWormLocomotionEnvCfg,
    SimulationCfg,
    SimulationContext,
    TendonPullActionCfg,
    TerminationManager,
    TerminationTermCfg,
    TerrainCfg,
    UniformVelocityCommandCfg,
    configclass,
    install_isaaclab_compat_shim,
    push_by_setting_velocity,
    randomize_flexgraph_physics,
)

_GPU_OK = is_gpu_nvrtc_available()
_DIFF_GPU_OK = is_diff_gpu_available()


# ---------------------------------------------------------------------------
# 1. @configclass, MISSING & AppLauncher
# ---------------------------------------------------------------------------
def test_configclass_mutable_defaults_missing_replace_and_to_dict() -> None:
    @configclass
    class SubCfg:
        items: list[int] = [1, 2]
        name: str = MISSING

    @configclass
    class ParentCfg:
        sub: SubCfg = SubCfg(name='alpha')
        mapping: dict[str, float] = {'k': 1.5}
        count: int = 3

    a = ParentCfg()
    b = ParentCfg()
    a.sub.items.append(99)
    a.mapping['x'] = 2.0
    assert b.sub.items == [1, 2]
    assert 'x' not in b.mapping

    c = b.replace(count=7, **{'sub.name': 'beta'})
    assert c.count == 7 and c.sub.name == 'beta'
    assert b.count == 3 and b.sub.name == 'alpha'

    plain = c.to_dict()
    assert plain == {'sub': {'items': [1, 2], 'name': 'beta'}, 'mapping': {'k': 1.5}, 'count': 7}

    req_unset = SubCfg()
    assert req_unset.name is MISSING
    with pytest.raises(ValueError, match='MISSING'):
        req_unset.validate()


def test_app_launcher() -> None:
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(['--headless', '--device', 'cpu', '--physics-dtype', 'float64'])
    launcher = AppLauncher(args)
    assert launcher.headless is True
    assert launcher.device == 'cpu'
    assert launcher.physics_dtype == 'float64'
    assert launcher.app.is_running() is True
    launcher.app.update()
    launcher.app.close()
    assert launcher.app.is_running() is False


# ---------------------------------------------------------------------------
# 2. TerrainCfg + SimulationContext
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    'terrain_type',
    ['flat', 'slope', 'sinusoid', 'stairs', 'rubble', 'corrugated_pipe', 'spline_tube'],
)
def test_terrain_cfg_builds_sdf_worlds(terrain_type: str) -> None:
    tcfg = TerrainCfg(terrain_type=terrain_type)
    world, _bvh = tcfg.build(device='cpu', dtype=torch.float64)
    pts = torch.tensor([[[0.2, 0.0, 0.05]]], dtype=torch.float64)
    q = world.query(pts)
    assert q.phi.shape == (1, 1)
    assert torch.isfinite(q.phi).all()
    assert torch.isfinite(q.normal).all()


@pytest.mark.skipif(not _GPU_OK, reason='CUDA + NVRTC required for GPU Terrain BVH & SimulationContext')
def test_terrain_cfg_bvh_and_sim_context_gpu_fp32_fp64() -> None:
    for ttype in ('stairs', 'rubble', 'corrugated_pipe'):
        w, bvh = TerrainCfg(terrain_type=ttype, build_mesh_bvh=True).build(device='cuda', dtype=torch.float32)
        assert len(w.primitives) >= 1
        assert bvh is not None and bvh.num_triangles > 0

    g = build_serpworm_graph(n_segments=2, elements_per_strip=4)
    for dt_str, t_dt in (('float32', torch.float32), ('float64', torch.float64)):
        sim = SimulationContext(
            SimulationCfg(dt=0.001, device='cuda', backend='gpu_nvrtc', physics_dtype=dt_str, use_cuda_graph=False),
            graph=g,
            num_envs=4,
        )
        assert sim.dtype == t_dt
        assert sim.device.type == 'cuda'
        sim.reset()
        sim.step(substeps=3)
        assert torch.isfinite(sim.x).all()
        sim.close()


# ---------------------------------------------------------------------------
# 3. Articulation, RigidObject, DeformableObject & ContactSensor / RayCaster
# ---------------------------------------------------------------------------
def test_articulation_rigid_object_and_contact_sensor_cpu() -> None:
    @configclass
    class TestSceneCfg(InteractiveSceneCfg):
        num_envs: int = 2
        robot: ArticulationCfg = ArticulationCfg(
            archetype='tendon_soft_gripper',
            elements_per_beam=3,
            dynamic_object=True,
            root_body_name='palm',
            init_state=InitStateCfg(joint_pos={'wrist_lift': -0.02}),
        )
        grasp_object: RigidObjectCfg = RigidObjectCfg(body_name='grasp_object', mass_kg=0.05)
        extra_block: RigidObjectCfg = RigidObjectCfg(
            body_name='extra_block',
            spawn_if_missing=True,
            radius_m=0.02,
            mass_kg=0.03,
            init_state=InitStateCfg(pos=(0.3, 0.0, 0.03)),
        )
        deform_beams: DeformableObjectCfg = DeformableObjectCfg(solver_type='beam_nodes')
        finger_contacts: ContactSensorCfg = ContactSensorCfg(
            prim_path='{ENV_REGEX_NS}/Robot/finger_.*',
            filter_prim_paths_expr=('grasp_object',),
            history_length=2,
        )
        all_contacts: ContactSensorCfg = ContactSensorCfg(
            prim_path='{ENV_REGEX_NS}/Robot/.*',
            history_length=2,
            track_air_time=True,
        )

    sim_cfg = SimulationCfg(dt=0.001, device='cpu', backend='python', physics_dtype='float64')
    scene = InteractiveScene(TestSceneCfg(), sim_cfg=sim_cfg)
    robot = scene['robot']
    obj = scene['grasp_object']
    extra = scene['extra_block']
    deform = scene['deform_beams']
    f_sens = scene['finger_contacts']
    a_sens = scene['all_contacts']

    assert robot.num_joints == 4
    assert robot.data.root_quat_w.shape == (2, 4)
    assert robot.data.root_quat_xyzw.shape == (2, 4)
    assert torch.allclose(robot.data.root_quat_w[:, 0], torch.ones(2, dtype=torch.float64), atol=1e-6)
    assert robot.data.beam_node_pos_w.shape[0] == 2
    assert robot.data.beam_node_pos_w.shape[1] > 0
    assert deform.data.nodal_pos_w.shape[:2] == robot.data.beam_node_pos_w.shape[:2]
    assert obj.data.root_pos_w.shape == (2, 3)
    assert extra.data.root_pos_w.shape == (2, 3)

    # Verify SoA-safe pose/vel write mutates underlying solver buffers
    new_obj_state = obj.data.default_root_state[1:2].clone()
    new_obj_state[:, 2] = 0.06
    new_obj_state[:, 7] = 0.25
    obj.write_root_state_to_sim(new_obj_state, env_ids=[1])
    assert abs(float(scene.sim.x[1, obj.body_idx, 2].item()) - 0.06) < 1e-6
    assert abs(float(scene.sim.v[1, obj.body_idx, 0].item()) - 0.25) < 1e-6
    assert abs(float(scene.sim.v[0, obj.body_idx, 0].item())) < 1e-9

    # Inject synthetic last_body_col_force and verify ContactSensor picks it up
    scene.sim.solver.last_body_col_force = torch.zeros((2, scene.sim.P, 3), dtype=torch.float64)
    scene.sim.solver.last_body_col_force[:, 2, 2] = 3.5
    scene.sim.solver.last_site_normal[:, 0] = 2.0
    a_sens.update(0.01)
    assert a_sens.data.net_forces_w_history.shape == (2, 2, scene.sim.P, 3)
    assert float(a_sens.data.body_col_forces_w[:, 2, 2].min().item()) == pytest.approx(3.5)
    assert bool(a_sens.compute_first_contact(0.01)[:, 2].all())
    assert f_sens.data.net_forces_w.shape == (2, 6, 3)

    scene.reset()
    scene.close()


@pytest.mark.skipif(not _GPU_OK, reason='CUDA + NVRTC required for SoftTetGpuSolver & GpuHeightScanner')
def test_deformable_soft_tet_and_raycaster_gpu() -> None:
    @configclass
    class ContinuumSceneCfg(InteractiveSceneCfg):
        num_envs: int = 2
        robot: ArticulationCfg = ArticulationCfg(archetype='quadruped_flex_spine', elements_per_beam=4)
        soft_cube: DeformableObjectCfg = DeformableObjectCfg(
            solver_type='tet_fem',
            box_divs=(2, 2, 2),
            box_size=(0.05, 0.05, 0.05),
            center=(0.0, 0.0, 0.04),
            substeps=4,
            couple_with_robot=True,
        )
        scanner: RayCasterCfg = RayCasterCfg(
            prim_path='{ENV_REGEX_NS}/Robot/torso_front',
            pattern_cfg=GridPatternCfg(resolution=0.15, size=(0.30, 0.30)),
            ray_alignment='yaw',
        )

    sim_cfg = SimulationCfg(
        dt=0.001,
        device='cuda',
        backend='gpu_nvrtc',
        physics_dtype='float32',
        use_cuda_graph=False,
        terrain=TerrainCfg(terrain_type='sinusoid', wave_amp_m=0.02, wave_kx=4.0, wave_ky=4.0),
    )
    scene = InteractiveScene(ContinuumSceneCfg(), sim_cfg=sim_cfg)
    assert scene.sim.multi_physics_world is not None
    soft = scene['soft_cube']
    scanner = scene['scanner']

    scene.reset()
    scene.sim.step(substeps=4)
    scene.update(0.004)
    assert torch.isfinite(soft.data.nodal_pos_w).all()
    assert soft.data.nodal_pos_w.shape[0] == 2
    assert scanner.data.height_grid.shape == (2, 3, 3)
    assert scanner.data.ray_hits_w.shape == (2, 9, 3)
    assert bool(scanner.data.hit_mask.all())
    scene.close()


# ---------------------------------------------------------------------------
# 4. DirectRLEnv + 6 Managers + Showcase Tasks + RslRlVecEnvWrapper
# ---------------------------------------------------------------------------
def test_direct_rl_env_and_all_managers_cpu() -> None:
    @configclass
    class SimpleDirectCfg(DirectRLEnvCfg):
        decimation: int = 4
        episode_length_s: float = 0.2
        action_space: int = 8
        observation_space: int = 14
        sim: SimulationCfg = SimulationCfg(dt=0.001, device='cpu', backend='python', physics_dtype='float64')
        scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=2)

    class SimpleDirectEnv(DirectRLEnv):
        def _setup_scene(self) -> None:
            @configclass
            class _S(InteractiveSceneCfg):
                num_envs: int = self.cfg.scene.num_envs
                robot: ArticulationCfg = ArticulationCfg(archetype='serpworm_N3', elements_per_beam=4)

            self.scene = InteractiveScene(_S(), sim_cfg=self.cfg.sim)
            self.robot = self.scene['robot']

        def _apply_action(self) -> None:
            lims = self.robot.data.soft_joint_pos_limits
            mid = 0.5 * (lims[..., 0] + lims[..., 1])
            half = 0.5 * (lims[..., 1] - lims[..., 0])
            self.robot.set_joint_position_target(mid + 0.3 * self.actions.to(dtype=self.dtype) * half)

        def _get_observations(self) -> dict[str, torch.Tensor]:
            obs = torch.cat((self.robot.data.root_lin_vel_b, self.robot.data.projected_gravity_b, self.robot.data.joint_pos), dim=-1).float()
            return {'policy': obs}

        def _get_rewards(self) -> torch.Tensor:
            return -self.robot.data.root_lin_vel_b[:, 0].float()

    env = SimpleDirectEnv(SimpleDirectCfg())
    obs, _ = env.reset()
    assert obs['policy'].shape == (2, 14)
    obs2, rew, term, trunc, _ = env.step(torch.zeros((2, 8)))
    assert obs2['policy'].shape == (2, 14)
    assert rew.shape == (2,) and term.dtype == torch.bool and trunc.dtype == torch.bool
    env.close()

    # Manager-based SerpWorm smoke on CPU testing Observation/Reward/Termination/Event/Action/Command managers + RslRlVecEnvWrapper
    sw_cfg = SerpWormLocomotionEnvCfg()
    sw_cfg.scene.num_envs = 2
    sw_cfg.scene.robot.elements_per_beam = 4
    sw_cfg.sim = SimulationCfg(dt=0.001, device='cpu', backend='python', physics_dtype='float64')
    sw_cfg.decimation = 4
    sw_cfg.observations.policy.base_lin_vel.history_length = 2
    sw_cfg.observations.policy.base_lin_vel.noise = ('gaussian', 0.01)
    sw_cfg.actions.actuators.latency_steps_range = (0, 1)
    sw_cfg.actions.actuators.noise_std = 0.01

    sw_env = SerpWormLocomotionEnv(sw_cfg)
    assert sw_env.observation_manager.group_obs_flat_dim('policy') == 51  # 3*2 + 3+3+3+8+8+8+12
    vec = RslRlVecEnvWrapper(sw_env)
    pol_obs, obs_info = vec.get_observations()
    assert pol_obs.shape == (2, 51)
    assert 'observations' in obs_info
    for _ in range(3):
        pol_obs, rew, dones, extras = vec.step(torch.full((2, vec.num_actions), 0.2))
        assert pol_obs.shape == (2, 51)
        assert rew.shape == (2,) and dones.shape == (2,)
        assert 'time_outs' in extras
    vec.close()


def test_dynamic_soft_gripper_env_cpu_contact() -> None:
    cfg = DynamicSoftGripperEnvCfg()
    cfg.scene.num_envs = 2
    cfg.sim = SimulationCfg(
        dt=0.001,
        device='cpu',
        backend='python',
        physics_dtype='float64',
        enable_body_collision=True,
    )
    cfg.decimation = 5
    env = DynamicSoftGripperEnv(cfg)
    obs, _ = env.reset()
    assert env.action_manager.total_action_dim == 4
    assert obs['policy'].shape[0] == 2

    # Descend wrist (-1.0) and pull fingers closed (+1.0)
    act = torch.tensor([[-1.0, 1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0]], dtype=torch.float32)
    for _ in range(12):
        obs, rew, term, trunc, _ = env.step(act)
        assert torch.isfinite(obs['policy']).all()
        assert torch.isfinite(rew).all()

    f_sens = env.scene['finger_object_contacts']
    assert f_sens.data.net_forces_w.shape == (2, 6, 3)
    env.close()


@pytest.mark.skipif(not _GPU_OK, reason='CUDA + NVRTC required for B=1024 GPU showcase tests')
def test_three_showcase_envs_and_quadruped_b1024_gpu_throughput() -> None:
    # 1. Quadruped B=1024 FP32 GPU throughput smoke
    q_cfg = QuadrupedFlexSpineEnvCfg()
    q_cfg.scene.num_envs = 1024
    q_cfg.decimation = 10
    q_env = QuadrupedFlexSpineEnv(q_cfg)
    obs, _ = q_env.reset()
    assert obs['policy'].shape == (1024, 60)

    act = torch.zeros((1024, q_env.action_manager.total_action_dim), device=q_env.device, dtype=torch.float32)
    # Warm up CUDA graph capture
    q_env.step(act)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    n_rl_steps = 10
    for _ in range(n_rl_steps):
        obs, rew, term, trunc, _ = q_env.step(act)
    torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)
    sps = (1024 * n_rl_steps * q_cfg.decimation) / elapsed
    print(f'\n[QuadrupedFlexSpine B=1024 FP32] RL step rate={1024 * n_rl_steps / elapsed:.0f} steps/s, physics={sps:.0f} substeps/s')
    assert torch.isfinite(obs['policy']).all()
    assert torch.isfinite(rew).all()
    q_env.close()

    # 2. SerpWorm GPU smoke
    s_cfg = SerpWormLocomotionEnvCfg()
    s_cfg.scene.num_envs = 16
    s_env = SerpWormLocomotionEnv(s_cfg)
    s_obs, _ = s_env.reset()
    assert s_obs['policy'].shape == (16, 48)
    s_obs, s_rew, _, _, _ = s_env.step(torch.ones((16, 8), device=s_env.device) * 0.2)
    assert torch.isfinite(s_obs['policy']).all() and torch.isfinite(s_rew).all()
    s_env.close()

    # 3. DynamicSoftGripper GPU smoke
    g_cfg = DynamicSoftGripperEnvCfg()
    g_cfg.scene.num_envs = 16
    g_env = DynamicSoftGripperEnv(g_cfg)
    g_obs, _ = g_env.reset()
    g_obs, g_rew, _, _, _ = g_env.step(torch.tensor([[-1.0, 1.0, 1.0, 1.0]], device=g_env.device).expand(16, 4))
    assert torch.isfinite(g_obs['policy']).all() and torch.isfinite(g_rew).all()
    g_env.close()


# ---------------------------------------------------------------------------
# 5. DifferentiableEnvWrapper Exact Autograd Gradients
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not _DIFF_GPU_OK, reason='CUDA + NVRTC required for DifferentiableEnvWrapper')
def test_differentiable_env_wrapper_exact_autograd() -> None:
    cfg = QuadrupedFlexSpineEnvCfg()
    cfg.scene.num_envs = 2
    cfg.scene.robot.elements_per_beam = 3
    cfg.decimation = 3
    # Use flat ground without RayCaster/event clutter or keep full cfg directly
    diff_env = DifferentiableEnvWrapper(cfg, physics_dtype='float32')
    obs0, st0 = diff_env.reset_diff(requires_grad_params=True)
    assert obs0['policy'].shape[0] == 2

    act = torch.full(
        (2, diff_env.num_actions),
        0.25,
        device=diff_env.device,
        dtype=torch.float32,
        requires_grad=True,
    )
    obs1, rew1, term1, trunc1, _ = diff_env.step_diff(act)
    obs2, rew2, _, _, _ = diff_env.step_diff(act)
    loss = -(rew1.sum() + rew2.sum()) + 0.05 * obs2['policy'][:, :12].square().sum()
    loss.backward()

    assert act.grad is not None
    assert torch.isfinite(act.grad).all()
    assert float(act.grad.abs().max().item()) > 1e-6

    dp = diff_env.sim.diff_params
    assert dp is not None and dp.grad is not None
    assert torch.isfinite(dp.grad).all()
    assert float(dp.grad.abs().max().item()) > 1e-6
    diff_env.close()


# ---------------------------------------------------------------------------
# 6. isaaclab.* Compatibility Shim
# ---------------------------------------------------------------------------
def test_isaaclab_compat_shim_imports_and_runs() -> None:
    installed = install_isaaclab_compat_shim(force=True)
    assert 'isaaclab' in installed
    assert 'isaaclab.envs.mdp' in sys.modules

    from isaaclab.app import AppLauncher as ShimAppLauncher
    from isaaclab.assets import ArticulationCfg as ShimArtCfg
    from isaaclab.envs import ManagerBasedRLEnv as ShimEnv, ManagerBasedRLEnvCfg as ShimEnvCfg
    from isaaclab.envs import mdp as shim_mdp
    from isaaclab.managers import (
        ObsGroup as ShimObsGroup,
        ObsTerm as ShimObsTerm,
        RewTerm as ShimRewTerm,
        DoneTerm as ShimDoneTerm,
    )
    from isaaclab.scene import InteractiveSceneCfg as ShimSceneCfg
    from isaaclab.sim import SimulationCfg as ShimSimCfg
    from isaaclab.utils import configclass as shim_cc

    assert ShimAppLauncher is AppLauncher

    @shim_cc
    class ShimTaskScene(ShimSceneCfg):
        num_envs: int = 2
        robot: ShimArtCfg = ShimArtCfg(archetype='serpworm_N3', elements_per_beam=4)

    @shim_cc
    class ShimTaskObs:
        @shim_cc
        class Policy(ShimObsGroup):
            jpos = ShimObsTerm(func=shim_mdp.joint_pos_rel)
            grav = ShimObsTerm(func=shim_mdp.projected_gravity)

        policy: Policy = Policy()

    @shim_cc
    class ShimTaskActions:
        act = shim_mdp.DeltaActuatorActionCfg(asset_name='robot', scale=0.3)

    @shim_cc
    class ShimTaskRewards:
        fwd = ShimRewTerm(func=shim_mdp.serpentine_forward_progress, weight=1.0)

    @shim_cc
    class ShimTaskDones:
        tout = ShimDoneTerm(func=shim_mdp.time_out, time_out=True)

    @shim_cc
    class ShimTaskCfg(ShimEnvCfg):
        scene: ShimTaskScene = ShimTaskScene()
        sim: ShimSimCfg = ShimSimCfg(dt=0.001, device='cpu', backend='python', physics_dtype='float64')
        observations: ShimTaskObs = ShimTaskObs()
        actions: ShimTaskActions = ShimTaskActions()
        rewards: ShimTaskRewards = ShimTaskRewards()
        terminations: ShimTaskDones = ShimTaskDones()
        decimation: int = 2
        episode_length_s: float = 0.2

    env = ShimEnv(ShimTaskCfg())
    obs, _ = env.reset()
    assert obs['policy'].shape == (2, 11)
    obs2, rew, _, _, _ = env.step(torch.zeros((2, 8)))
    assert obs2['policy'].shape == (2, 11) and rew.shape == (2,)
    env.close()
