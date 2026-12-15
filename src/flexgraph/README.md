# `flexgraph` — Unified NVRTC Multi-Physics Robotics Platform

Zero-`nvcc` GPU robotics simulation, differentiable physics & rendering, morphology-agnostic RL, and pure-Rust onboard deployment platform.

## Unified Architecture

```mermaid
flowchart TB
    CLI["flexgraph CLI & Declarative scene_io (JSON/YAML)"] --> World["UnifiedGpuWorld / WorldBuilder (engine/)"]
    Assets["Asset Zoo & Industrial URDF/MJCF/STL/OBJ (assets_zoo/)"] --> World
    World --> FS["Featherstone + Loop/Mimic Constraints (featherstone/)"]
    World --> Col["GJK/EPA/SAT Narrowphase & BVH Mesh Collision (collision/, sensors/)"]
    World --> Act["2nd-Order Brushless FOC / Thermal / Battery Actuators (actuators/)"]
    World --> Cont["Two-Way Continuum: SPH Fluid / MLS-MPM Soil / DEM / SoftTet / Cloth (continuum/)"]
    World --> Render["Native NVRTC PBR RGB-D & DiffGpuPbrCamera (render/)"]
    FS & Render --> Diff["Differentiable Physics, Visual-Physics & Torque SysID (diff_gpu, sysid_torque)"]
    World --> RL["FastGpuPPO (CUDAGraph), Multi-GPU DDP & IsaacLab API (lab/, trainer.py)"]
    RL --> Deploy["Zero-Dep Pure-Rust Runtime .swb & MuJoCo Sim2Sim (deploy_rust.py)"]
```

## Module Layout

| Module | Layer | Responsibility |
| :--- | :---: | :--- |
| [`math3d.py`](math3d.py) | Math | FP64 SO(3)/SE(3) quaternions, midpoint spline corotational frames, 12×12 heterogeneous beam stiffness & mass |
| [`graph.py`](graph.py) | IR | Declarative `RigidFlexGraph` IR, URDF/MJCF/JSON parsers, sparsity router, finite-group symmetries ($\mathbb{Z}_2$, $\mathbb{Z}_2\times\mathbb{Z}_2$, $C_3$, $D_4$), 9 flexible robot builders |
| [`sdf_world.py`](sdf_world.py) | Terrain | `ComposableSDFWorld` (`HeightFieldSDF`, `SplineTubeSDF`, `BoxObstacleSDF`, `VoxelGridSDF`, `SphereSDF`, `CapsuleSDF`, `CylinderSDF`, CSG ops) + 5-material library |
| [`contact.py`](contact.py) | Contact | Unified FP64 `AnisotropicPatchContact` (`ratchet_wheel`, `anisotropic_scale`, `isotropic_pad`) and $C^2$ self-contact |
| [`solver.py`](solver.py) | CPU Ref | Lossless FP64 `GraphSchurSolver`, `CondensedBundleRom`, generalized joints, per-env resets |
| [`gpu_nvrtc.py`](gpu_nvrtc.py) | GPU Core | Zero-`nvcc` arbitrary-topology NVRTC GPU solver (`FlexGraphGpuSolver`, FP64/FP32) |
| [`featherstone/`](featherstone/) | Articulated | Spanning-tree ABA/CRBA `FeatherstoneGpuSolver`, bilateral loop/mimic `ConstrainedFeatherstoneGpuSolver`, `FeatherstoneDiffGpuSolver`, and identifiable torque/GRF `TorqueSysIdOptimizer` |
| [`collision/`](collision/) | Collision | NVRTC GJK/EPA + Box-Box SAT + BVH triangle-mesh `GpuNarrowphaseEngine` and `GpuRigidStackSolver` |
| [`actuators/`](actuators/) | Actuators | Batched GPU 2nd-order brushless FOC + gearbox backlash/Stribeck + winding thermal + LiPo battery `BrushlessActuatorModel` |
| [`continuum/`](continuum/) | Continuum | NVRTC 3D WCSPH fluid & aero/hydro (`SphFluidGpuSolver`, `AeroHydroModel`), Drucker–Prager MLS-MPM soil (`MlsMpmSoilGpuSolver`), 3D DEM (`GranularDemGpuSolver`), Neo-Hookean Tet FEM (`SoftTetGpuSolver`), thin-shell cloth (`ClothShellGpuSolver`) |
| [`engine/`](engine/) | Unified | Newton-style `UnifiedGpuWorld` & `WorldBuilder`, coupled deformable robotics (`deformable_tasks.py`: SoftTet/Cloth/MPM, `serpworm_deformable.py`: SerpWorm on MPM sand & SoftTet squeeze) |
| [`sensors/`](sensors/) | Sensors | NVRTC SAH-BVH (`GpuTriangleBVH`) + SDF hybrid `GpuRayCaster`, `GpuHeightScanner`, `GpuLidar3D`, `GpuDepthCamera`, `GpuTactileSkin`, optical visuo-tactile `GpuGelSightSensor` |
| [`render/`](render/) | Rendering | Zero-MuJoCo NVRTC batched `GpuPbrCamera` (textured meshes, HDRI IBL, 2-bounce GI, deformable/particle PBR), native `GpuGaussianSplatRenderer` (3DGS), differentiable `DiffGpuPbrCamera`, desktop `FlexGraphViewer`, and browser `FlexGraphWebViewer` |
| [`assets_zoo/`](assets_zoo/) | Assets | Industrial URDF/MJCF/STL/OBJ, OpenUSD `.usda` (`usd_importer.py`), Binary glTF 2.0 `.glb` (`gltf_importer.py`), procedural 3D scenes (`scenes.py`), and 6-robot Zoo (`unitree_go2`, `unitree_g1`, `franka_panda`, `allegro_hand`, `fourbar_quadruped`, `serpworm_v9`) |
| [`warp/`](warp/) | DSL | Zero-`nvcc` Python-to-NVRTC `@fg_kernel` / `@fg_func` compiler with source-to-source reverse autodiff & CUDA Graphs |
| [`diff_gpu.py`](diff_gpu.py) / [`diff_trainer.py`](diff_trainer.py) | Diff RL | Differentiable NVRTC adjoint solver (`FlexGraphDiffGpuSolver`), `UniversalShacTrainer`, `UniversalGpuSysId` |
| [`policy.py`](policy.py) / [`env.py`](env.py) / [`trainer.py`](trainer.py) | Multi-Morph RL | `TokenizedHIMDreamWaQ`, `TokenizedFlexWMActorCritic`, `FiniteGroupEquivariantWrapper`, `FlexGraphEnv`, `FlexGraphPPOTrainer` |
| [`lab/`](lab/) | IsaacLab RL | Native IsaacLab-compatible API, unified 8-task suite (`suite.py`), `GymnasiumVecEnvWrapper` / `RslRlVecEnvWrapper` / `UnitreeRslRlCompatWrapper`, `FusedGo2QuadrupedEnv`, CUDAGraph `FastGpuPPO`, multi-GPU `DistributedFastPPO` |
| [`rust_core.py`](rust_core.py) / [`deploy_rust.py`](deploy_rust.py) | Rust Core & Deploy | Pure-Rust FP64 `ctypes` C-ABI (`RustFeatherstoneSolver`), universal `.swb` exporter (`export_robot_preset_to_swb`), `RustMlpPolicyRuntime`, real-time UDP HIL (`RustHilUdpServer`), standalone zero-Python `fg-cli` |
| [`scene_io.py`](scene_io.py) | Scene IO | Versioned JSON/YAML `SceneConfig` schema (`flexgraph_scene_v1`), strict validation, 4 preset scenes, `build_world_from_scene()` |
| [`cli.py`](cli.py) / [`__main__.py`](__main__.py) | CLI | Unified `flexgraph` / `python -m flexgraph` developer CLI (`list`, `info`, `scenes`, `tasks`, `view`, `train`, `sim2sim`, `export-rust`, `bench`, `audit`) |

## Unified CLI

```bash
# List all 6 Zoo robots, built-in archetypes, preset scenes, and live GPU/Rust backends
python -m flexgraph list

# Inspect bodies, joints, DoFs, constraints, colliders, mass, and recommended solver
python -m flexgraph info unitree_go2
python -m flexgraph info franka_panda

# Render a native NVRTC PBR preview (headless PNG or MP4) or launch Browser 3D Live Viewer
python -m flexgraph view unitree_go2 --terrain stairs --headless --out preview.png --width 640 --height 360
python -m flexgraph view unitree_go2 --web --port 8765

# Discover procedural 3D scenes (with OpenUSD .usda export) and registered RL tasks
python -m flexgraph scenes
python -m flexgraph tasks

# Train Go2 with CUDAGraph FastGpuPPO or flexible archetypes with FlexGraphPPOTrainer
python -m flexgraph train unitree_go2 --envs 4096 --iters 100 --out runs/go2_cli

# Export a trained checkpoint to a zero-dependency pure-Rust .swb binary with parity check
python -m flexgraph export-rust runs/go2_fast/go2_fast_policy.pt --out runs/go2_fast/go2.swb

# Run independent MuJoCo 4.1.0 Sim2Sim (PyTorch .pt and/or pure-Rust .swb)
python -m flexgraph sim2sim runs/go2_fast/go2_fast_policy.pt --rust-swb runs/go2_fast/go2.swb --seconds 6.0

# Run GPU & Rust microbenchmarks or full community audit (Sections A-E)
python -m flexgraph bench --suite quick
python -m flexgraph audit --sections A,B,C,D,E --mode full --out-dir benchmarks/results
```

## Declarative Scene Serialization (`scene_io`)

```python
from flexgraph.scene_io import (
    build_world_from_scene,
    load_scene,
    make_preset_scene,
    save_scene,
)

# Build, save, reload, and step a coupled multi-physics GPU world
cfg = make_preset_scene('go2_stairs_box')  # also: franka_table_grasp, fourbar_flat, go2_fluid_tank
save_scene(cfg, 'scene.json')
world = build_world_from_scene(load_scene('scene.json'), batch=4, device='cuda')
world.step(steps=4)
```

## Verification

```bash
pytest tests/test_flexgraph_cli_and_scene_io.py tests/test_unified_engine.py tests/test_diff_pbr_and_sysid.py tests/test_universal_rust_deploy.py -v
```
