"""Phase-7 Track 3 Tests: OpenUSD (``.usda``) Importer, Unified Task Suite & Ecosystem Wrappers."""
from __future__ import annotations

import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from flexgraph.assets_zoo.robots import load_zoo_robot
from flexgraph.assets_zoo.usd_importer import (
    UsdLightSpec,
    UsdMaterialSpec,
    UsdMeshAsset,
    UsdSceneSpec,
    export_to_usda,
    load_usda_robot,
    load_usda_scene,
    parse_usda,
)
from flexgraph.engine import WorldBuilder, is_unified_engine_available
from flexgraph.featherstone import compile_articulation_tree
from flexgraph.lab.fast_ppo import AsymmetricActorCritic
from flexgraph.lab.suite import (
    AllegroInHandCubeCfg,
    AllegroInHandCubeEnv,
    FrankaStack2Cfg,
    FrankaStack2Env,
    Go2RoughTerrainCfg,
    Go2RoughTerrainEnv,
    RoughTerrainArenaCfg,
    TERRAIN_STAGE_NAMES,
    build_rough_terrain_arena_mesh,
    get_task_cfg,
    get_task_spec,
    list_tasks,
    make_task,
    rough_terrain_height_at_xy_torch,
)
from flexgraph.lab.wrappers import (
    GymnasiumVecEnvWrapper,
    RslRlVecEnvWrapper,
    UnitreeRslRlCompatWrapper,
)

_HAS_CUDA_UNIFIED = bool(torch.cuda.is_available() and is_unified_engine_available())
_GPU_REQUIRED = pytest.mark.skipif(not _HAS_CUDA_UNIFIED, reason='Requires CUDA GPU + UnifiedGpuWorld')


# ============================================================================
# 1. OpenUSD (.usda) Parser, Importer & Round-Trip Exporter Tests
# ============================================================================

_SAMPLE_MULTI_PRIM_USDA = """#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 0.01
)

def PhysicsScene "PhysicsScene"
{
    vector3f physics:gravityDirection = (0, -1, 0)
    float physics:gravityMagnitude = 981.0
}

def Xform "World"
{
    def Scope "Looks"
    {
        def Material "MetalOrange"
        {
            float physics:staticFriction = 0.9
            float physics:dynamicFriction = 0.85
            float physics:restitution = 0.1
            def Shader "PreviewSurface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.95, 0.42, 0.12)
                float inputs:metallic = 0.35
                float inputs:roughness = 0.28
                float inputs:opacity = 1.0
            }
        }
    }

    def DistantLight "KeySun"
    {
        color3f inputs:color = (1.0, 0.97, 0.92)
        float inputs:intensity = 3.0
        float3 xformOp:rotateXYZ = (-40, 25, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }

    def SphereLight "FillLamp"
    {
        color3f inputs:color = (0.8, 0.9, 1.0)
        float inputs:intensity = 1.2
        double3 xformOp:translate = (100, 200, 150)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Cube "TableTop" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 100
        double3 xformOp:translate = (0, 25, 0)
        float3 xformOp:scale = (1.4, 0.5, 0.9)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        rel material:binding = </World/Looks/MetalOrange>
    }

    def Sphere "DynSphere" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI", "PhysicsMassAPI"]
    )
    {
        double radius = 5.0
        float physics:mass = 0.30
        double3 xformOp:translate = (0, 90, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Capsule "DynCapsule" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
    )
    {
        double radius = 3.0
        double height = 14.0
        token axis = "Y"
        double3 xformOp:translate = (25, 95, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Cylinder "StaticPillar" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double radius = 6.0
        double height = 40.0
        token axis = "Y"
        double3 xformOp:translate = (-45, 20, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Mesh "QuadRamp" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-60, 0, -60), (60, 0, -60), (60, 18, 60), (-60, 18, 60)]
        normal3f[] normals = [(0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 1, 0)]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)]
        rel material:binding = </World/Looks/MetalOrange>
    }

    def Xform "TwoLinkBot" (
        prepend apiSchemas = ["PhysicsArticulationRootAPI"]
    )
    {
        def Xform "Base" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
        )
        {
            bool physics:kinematicEnabled = true
            float physics:mass = 2.0
            double3 xformOp:translate = (80, 50, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
            def Cube "BaseCol" (prepend apiSchemas = ["PhysicsCollisionAPI"])
            {
                double size = 10
            }
        }

        def Xform "Arm" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
        )
        {
            float physics:mass = 0.8
            double3 xformOp:translate = (80, 65, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
            def Capsule "ArmCol" (prepend apiSchemas = ["PhysicsCollisionAPI"])
            {
                double radius = 2.5
                double height = 20.0
                token axis = "Y"
            }
        }

        def PhysicsRevoluteJoint "ShoulderJoint" (
            prepend apiSchemas = ["PhysicsDriveAPI:angular"]
        )
        {
            rel physics:body0 = </World/TwoLinkBot/Base>
            rel physics:body1 = </World/TwoLinkBot/Arm>
            uniform token physics:axis = "Z"
            point3f physics:localPos0 = (0, 10, 0)
            point3f physics:localPos1 = (0, -5, 0)
            float physics:lowerLimit = -90
            float physics:upperLimit = 90
            float drive:angular:physics:stiffness = 20.0
            float drive:angular:physics:damping = 0.5
            float drive:angular:physics:maxForce = 15.0
        }
    }
}
"""


def test_usda_parser_and_scene_extraction() -> None:
    stage = parse_usda(_SAMPLE_MULTI_PRIM_USDA)
    assert stage.up_axis == 'Y'
    assert math.isclose(stage.meters_per_unit, 0.01, rel_tol=1e-6)
    assert stage.default_prim == 'World'

    scene = load_usda_scene(_SAMPLE_MULTI_PRIM_USDA)
    assert isinstance(scene, UsdSceneSpec)
    assert scene.metadata['source_up_axis'] == 'Y'
    assert math.isclose(scene.metadata['source_meters_per_unit'], 0.01, rel_tol=1e-6)
    # Gravity converted from Y-up (-981 cm/s^2) to Z-up (-9.81 m/s^2)
    assert math.isclose(scene.gravity[2], -9.81, abs_tol=1e-3)

    # Materials & lights
    assert '/World/Looks/MetalOrange' in scene.materials
    mat = scene.materials['/World/Looks/MetalOrange']
    assert isinstance(mat, UsdMaterialSpec)
    assert math.isclose(mat.metallic, 0.35, abs_tol=1e-5)
    assert math.isclose(mat.roughness, 0.28, abs_tol=1e-5)
    assert math.isclose(mat.dynamic_friction, 0.85, abs_tol=1e-5)
    assert len(scene.lights) == 2
    assert {lt.kind for lt in scene.lights} == {'DistantLight', 'SphereLight'}

    # Static mesh quad triangulated to 2 triangles + normals + UVs preserved
    assert len(scene.static_meshes) == 1
    ramp = scene.static_meshes[0]
    assert isinstance(ramp, UsdMeshAsset)
    assert ramp.vertices.shape == (4, 3)
    assert ramp.faces.shape == (2, 3)
    assert ramp.normals is not None and ramp.normals.shape == (4, 3)
    assert ramp.uvs is not None and ramp.uvs.shape == (4, 2)
    # Y-up cm (60, 18, 60) -> Z-up m: z = 0.18 m
    assert math.isclose(float(ramp.vertices[:, 2].max()), 0.18, abs_tol=1e-5)

    # Rigid objects (2 dynamic + 2 static) & 1 articulated robot
    assert len(scene.rigid_objects) == 4
    by_name = {ro.name: ro for ro in scene.rigid_objects}
    assert by_name['DynSphere'].fixed is False
    assert math.isclose(by_name['DynSphere'].pose[2], 0.90, abs_tol=1e-5)
    assert math.isclose(by_name['DynSphere'].mass, 0.30, abs_tol=1e-5)
    assert by_name['TableTop'].fixed is True
    assert math.isclose(by_name['TableTop'].pose[2], 0.25, abs_tol=1e-5)
    assert len(scene.robots) == 1
    assert len(scene.robots[0].graph.bodies) == 2
    assert len(scene.robots[0].graph.joints) == 1


@_GPU_REQUIRED
def test_usda_robot_and_scene_roundtrip_gpu_simulation(tmp_path: Path) -> None:
    # 1. Round-trip zoo robots (including Franka mimic equality) via file on disk -> UnifiedGpuWorld
    for robot_name, exp_eq in (('unitree_go2', 0), ('franka_panda', 1), ('allegro_hand', 0)):
        orig = load_zoo_robot(robot_name)
        orig_tree = compile_articulation_tree(orig.graph)
        usda_path = tmp_path / f'{robot_name}.usda'
        text = export_to_usda(orig, path=usda_path)
        assert usda_path.exists() and '#usda 1.0' in text

        reloaded = load_usda_robot(usda_path)
        rt_tree = compile_articulation_tree(reloaded.graph)
        assert len(reloaded.graph.bodies) == len(orig.graph.bodies)
        assert rt_tree.n_v == orig_tree.n_v
        assert rt_tree.n_act == orig_tree.n_act
        assert len(reloaded.equalities) == exp_eq

        world = WorldBuilder().add_robot(reloaded).build(batch=4, dt=0.004, device='cuda:0')
        for _ in range(8):
            world.step(targets=torch.zeros((4, rt_tree.n_act), device='cuda:0'))
        assert torch.isfinite(world.q).all() and torch.isfinite(world.qd).all()

    # 2. Full scene -> to_world_builder() -> UnifiedGpuWorld live step + round-trip export
    scene = load_usda_scene(_SAMPLE_MULTI_PRIM_USDA)
    world = scene.to_world_builder(device='cuda:0').build(batch=4, dt=0.004, device='cuda:0')
    z0_ball = float(world.obj_x[0, world.object_index('DynSphere'), 2].item())
    for _ in range(25):
        world.step()
    z1_ball = float(world.obj_x[0, world.object_index('DynSphere'), 2].item())
    assert torch.isfinite(world.obj_x).all()
    assert z1_ball < z0_ball - 0.01  # Dynamic sphere genuinely fell under gravity

    # Round-trip scene export -> reload preserves all components
    rt_usda = export_to_usda(scene, path=tmp_path / 'scene_rt.usda')
    scene2 = load_usda_scene(rt_usda)
    assert len(scene2.robots) == len(scene.robots)
    assert len(scene2.rigid_objects) == len(scene.rigid_objects)
    assert len(scene2.static_meshes) == len(scene.static_meshes)
    assert len(scene2.materials) == len(scene.materials)
    assert len(scene2.lights) == len(scene.lights)


# ============================================================================
# 2. Unified Task Registry & Flagship Environments Tests
# ============================================================================

def test_task_registry_metadata_and_cpu_tasks() -> None:
    tasks = list_tasks()
    for required in (
        'FlexGraph-Allegro-Cube-v0',
        'FlexGraph-Go2-RoughTerrain-v0',
        'FlexGraph-Franka-Stack2-v0',
        'FlexGraph-Go2-Flat-v0',
        'FlexGraph-Go2-Stairs-v0',
        'FlexGraph-Humanoid-Walk-v0',
        'FlexGraph-SerpWorm-Crawl-v0',
        'FlexGraph-SoftGripper-Grasp-v0',
    ):
        assert required in tasks
        spec = get_task_spec(required)
        assert spec.obs_dim > 0 and spec.action_dim > 0
        cfg = get_task_cfg(required, num_envs=4)
        assert cfg is not None

    with pytest.raises(KeyError):
        get_task_spec('FlexGraph-DoesNotExist-v99')

    # Smoke-test CPU showcase task through make_task
    sw_env = make_task('FlexGraph-SerpWorm-Crawl-v0', num_envs=2, device='cpu')
    obs, _ = sw_env.reset()
    assert 'policy' in obs and obs['policy'].shape[0] == 2
    sw_env.close()


@_GPU_REQUIRED
def test_go2_rough_terrain_5stage_bvh_and_curriculum_mechanics() -> None:
    arena = RoughTerrainArenaCfg()
    verts, faces = build_rough_terrain_arena_mesh(arena)
    assert verts.ndim == 2 and verts.shape[1] == 3 and verts.shape[0] > 500
    assert faces.ndim == 2 and faces.shape[1] == 3 and faces.shape[0] > 800
    assert torch.isfinite(verts).all()

    # Verify each of the 5 stages has distinct geometry
    xs = torch.linspace(1.0, 5.0, 32)
    hs = []
    for lvl in range(len(TERRAIN_STAGE_NAMES)):
        lv_t = torch.full_like(xs, lvl, dtype=torch.int32)
        ys = torch.full_like(xs, lvl * arena.lane_spacing_y)
        hs.append(rough_terrain_height_at_xy_torch(xs, ys, lv_t, arena))
    assert float(hs[0].abs().max()) == 0.0                # Flat
    assert float(hs[1].max() - hs[1].min()) > 0.25        # Slopes
    assert float(hs[2].max()) > 0.03                      # Rough boulders
    assert float(hs[3].max()) > 0.45                      # Stairs
    # Narrow bridge: deck > 0.20 m while off-deck trench < -0.10 m
    y_deck = torch.tensor([4.0 * arena.lane_spacing_y])
    y_trench = torch.tensor([4.0 * arena.lane_spacing_y + 1.0])
    x_mid = torch.tensor([3.0])
    lv4 = torch.tensor([4], dtype=torch.int32)
    assert float(rough_terrain_height_at_xy_torch(x_mid, y_deck, lv4, arena)) > 0.20
    assert float(rough_terrain_height_at_xy_torch(x_mid, y_trench, lv4, arena)) < -0.10

    # Pure BVH check + automatic curriculum promotion & demotion test
    env = make_task('FlexGraph-Go2-RoughTerrain-v0', num_envs=8, device='cuda', episode_length_s=0.4)
    assert env.world.sdf_world is None, 'Go2RoughTerrainEnv must run on pure GpuTriangleBVH!'
    env.set_terrain_levels(torch.tensor([0, 0, 2, 2, 1, 3, 4, 0], device=env.device, dtype=torch.int32))
    env.reset(randomize_pose=False)
    # Simulate env 0..1 traveling >= promote_dist_m on truncation (level 0 -> 1)
    env.world.q[0:2, 0] = env.spawn_x_buf[0:2] + env.cfg.promote_dist_m + 0.5
    # Force truncation on next step
    env.episode_len_buf[0:2] = env.max_episode_len - 1
    env.step_inplace(torch.zeros((8, 12), device=env.device))
    assert int(env.terrain_level[0].item()) == 1
    assert int(env.terrain_level[1].item()) == 1
    assert env.get_log_metrics()['terrain/promotions'] >= 2.0


@_GPU_REQUIRED
def test_franka_stack2_condim4_and_mimic_constraint() -> None:
    env: FrankaStack2Env = make_task('FlexGraph-Franka-Stack2-v0', num_envs=8, device='cuda')
    obs, cobs = env.reset(seed=7)
    assert obs.shape == (8, 51) and cobs.shape == (8, 60)
    # Two cubes must not overlap initially
    pa = env.world.obj_x[:, env.cube_a_oid, :2]
    pb = env.world.obj_x[:, env.cube_b_oid, :2]
    sep = torch.linalg.vector_norm(pa - pb, dim=-1)
    assert float(sep.min().item()) > 0.07

    # Step 20 control steps closing jaws and verify mimic constraint holds tightly
    act = torch.zeros((8, 8), device=env.device)
    act[:, 7] = -0.6
    for _ in range(20):
        env.step_inplace(act)
    assert torch.isfinite(env.obs_buf).all()
    assert float(env.world.constraint_violation().max().item()) < 5e-3


# ============================================================================
# 3. Drop-In Ecosystem Wrapper Tests (Gymnasium / RSL-RL / Unitree-RSL-RL)
# ============================================================================

@_GPU_REQUIRED
def test_ecosystem_wrappers_gymnasium_rslrl_and_unitree_compat() -> None:
    # Short episode length so auto-reset fires within a few steps and populates final_observation!
    env = make_task('FlexGraph-Allegro-Cube-v0', num_envs=8, device='cuda', episode_length_s=0.10)

    # 1. GymnasiumVecEnvWrapper (NumPy mode + VectorEnv subclass + final_observation)
    genv = GymnasiumVecEnvWrapper(env, as_numpy=True, clip_actions=1.0)
    assert isinstance(genv, gym.vector.VectorEnv)
    assert genv.single_observation_space.shape == (81,)
    assert genv.single_action_space.shape == (16,)
    assert genv.observation_space.shape == (8, 81)
    assert genv.action_space.shape == (8, 16)

    obs_np, info0 = genv.reset(seed=11)
    assert isinstance(obs_np, np.ndarray) and obs_np.shape == (8, 81) and obs_np.dtype == np.float32
    assert 'critic_observation' in info0

    saw_final_obs = False
    for _ in range(8):
        o, r, term, trunc, infos = genv.step(np.zeros((8, 16), dtype=np.float32))
        assert isinstance(o, np.ndarray) and o.shape == (8, 81)
        assert isinstance(r, np.ndarray) and r.shape == (8,)
        assert term.dtype == bool and trunc.dtype == bool
        if (term | trunc).any():
            assert 'final_observation' in infos and '_final_observation' in infos
            mask = infos['_final_observation']
            assert mask.shape == (8,) and mask.any()
            for idx in np.flatnonzero(mask):
                fo = infos['final_observation'][int(idx)]
                assert isinstance(fo, np.ndarray) and fo.shape == (81,) and np.all(np.isfinite(fo))
            saw_final_obs = True
    assert saw_final_obs, 'Expected auto-reset to populate infos["final_observation"]'

    # 2. GymnasiumVecEnvWrapper (zero-copy GPU tensor mode)
    genv_gpu = GymnasiumVecEnvWrapper(env, as_numpy=False)
    o_gpu, _ = genv_gpu.reset(seed=12)
    assert torch.is_tensor(o_gpu) and o_gpu.is_cuda and o_gpu.shape == (8, 81)
    o_gpu2, r_gpu, t_gpu, tr_gpu, _ = genv_gpu.step(torch.zeros((8, 16), device='cuda'))
    assert torch.is_tensor(o_gpu2) and o_gpu2.is_cuda and r_gpu.is_cuda

    # 3. RslRlVecEnvWrapper on suite GPU env
    renv = RslRlVecEnvWrapper(env, clip_actions=1.0)
    ro, rex = renv.get_observations()
    assert ro.shape == (8, 81) and renv.num_obs == 81 and renv.num_privileged_obs == 93 and renv.num_actions == 16
    assert renv.get_privileged_observations() is not None
    ro2, rr, rd, rex2 = renv.step(torch.zeros((8, 16), device='cuda'))
    assert ro2.shape == (8, 81) and rr.shape == (8,) and rd.shape == (8,) and 'time_outs' in rex2

    # 4. UnitreeRslRlCompatWrapper (rsl_rl v2 AND legacy v1 modes)
    uenv_v2 = UnitreeRslRlCompatWrapper(env, clip_actions=1.0, rsl_rl_v2=True)
    assert uenv_v2.num_obs == 81 and uenv_v2.num_privileged_obs == 93 and uenv_v2.num_actions == 16
    uo, uex = uenv_v2.get_observations()
    assert uo is uenv_v2.obs_buf and uenv_v2.get_privileged_observations() is uenv_v2.privileged_obs_buf
    uo2, ur, ud, uex2 = uenv_v2.step(torch.zeros((8, 16), device='cuda'))
    assert uo2.shape == (8, 81) and ur is uenv_v2.rew_buf and ud is uenv_v2.reset_buf
    assert isinstance(uex2['log'], dict) and 'step_reward_mean' in uex2['log']

    uenv_v1 = UnitreeRslRlCompatWrapper(env, clip_actions=1.0, rsl_rl_v2=False)
    o1 = uenv_v1.get_observations()
    assert torch.is_tensor(o1) and o1.shape == (8, 81)
    o1_s, p1_s, r1_s, d1_s, ex1_s = uenv_v1.step(torch.zeros((8, 16), device='cuda'))
    assert o1_s.shape == (8, 81) and p1_s is not None and p1_s.shape == (8, 93) and 'log' in ex1_s


# ============================================================================
# 4. Live Trained Policy Verification (Allegro In-Hand + Go2 5-Stage Curriculum)
# ============================================================================

@_GPU_REQUIRED
def test_trained_allegro_inhand_policy_live_eval() -> None:
    ckpt_path = Path('runs/allegro_inhand/allegro_inhand_policy.pt')
    assert ckpt_path.exists(), f'Trained Allegro checkpoint missing at {ckpt_path}'
    ckpt = torch.load(ckpt_path, map_location='cuda', weights_only=False)

    model = AsymmetricActorCritic(
        obs_dim=int(ckpt['obs_dim']),
        critic_obs_dim=int(ckpt['critic_obs_dim']),
        action_dim=int(ckpt['action_dim']),
        actor_hidden_dims=tuple(ckpt['actor_hidden_dims']),
        critic_hidden_dims=tuple(ckpt['critic_hidden_dims']),
        activation=str(ckpt['activation']),
    ).to('cuda')
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    from scripts.train_allegro_inhand import evaluate_allegro_inhand

    base = evaluate_allegro_inhand(None, num_envs=8, duration_s=5.0, seed=123, device='cuda')
    pol = evaluate_allegro_inhand(model, num_envs=8, duration_s=5.0, seed=123, device='cuda')
    print(f'\n[Allegro Live 5s Eval] baseline={base}\n[Allegro Live 5s Eval] policy={pol}')

    # Zero drops over sustained 5.0 s multi-env rollout AND clear orientation tracking improvement!
    assert pol['drops'] == 0, f"Expected 0 drops, got {pol['drops']}"
    assert pol['best_first_goal_err_rad'] < base['best_first_goal_err_rad'] - 0.15, (
        f"Trained policy did not improve orientation error: policy={pol['best_first_goal_err_rad']:.3f} vs base={base['best_first_goal_err_rad']:.3f}"
    )


@_GPU_REQUIRED
def test_trained_go2_rough_terrain_curriculum_live_eval() -> None:
    ckpt_path = Path('runs/go2_rough_terrain/go2_rough_terrain_policy.pt')
    assert ckpt_path.exists(), f'Trained Go2 rough-terrain checkpoint missing at {ckpt_path}'
    ckpt = torch.load(ckpt_path, map_location='cuda', weights_only=False)

    model = AsymmetricActorCritic(
        obs_dim=int(ckpt['obs_dim']),
        critic_obs_dim=int(ckpt['critic_obs_dim']),
        action_dim=int(ckpt['action_dim']),
        actor_hidden_dims=tuple(ckpt['actor_hidden_dims']),
        critic_hidden_dims=tuple(ckpt['critic_hidden_dims']),
        activation=str(ckpt['activation']),
    ).to('cuda')
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Check recorded curriculum progression during training
    ftm = ckpt['final_train_metrics']
    assert ftm['terrain/max_level_ever'] >= 2.0, f'Expected curriculum progression >= L2, got {ftm}'
    assert ftm['terrain/promotions'] >= 50.0, f'Expected automatic promotions, got {ftm}'

    from scripts.train_go2_terrain_curriculum import evaluate_go2_rough_terrain

    ev = evaluate_go2_rough_terrain(model, envs_per_level=2, duration_s=6.0, cmd_vx=0.70, device='cuda')
    print(f'\n[Go2 Rough Terrain Live 6s 5-Stage Eval] {ev}')
    assert ev['overall_survival_rate'] >= 0.60, f'Low multi-terrain survival: {ev}'
    assert ev['overall_mean_dist_x_m'] >= 2.0, f'Low forward traversal across terrains: {ev}'
