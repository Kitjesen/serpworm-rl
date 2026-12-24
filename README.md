# FlexGraph & SerpWorm-RL

**Zero-`nvcc` Multi-Physics GPU Robotics Simulator, Differentiable Physics/Rendering, Pure-Rust Core, and Sim2Sim RL Platform.**

FlexGraph unifies articulated rigid-body dynamics (Featherstone ABA/CRBA + closed-loop constraints + `<mimic>` couplings), dynamic non-convex compound & triangle-BVH contacts, corotational FEM / reduced-order rigid-flexible beams (SerpWorm), coupled two-way deformable robotics (Neo-Hookean `SoftTet`, `ClothShell`, Drucker-Prager `MlsMpmSoil`, `GranularDem`, `SphFluid`), photorealistic GPU PBR raytracing (`TriangleMesh` + `TextureAtlas` + HDRI IBL + 2-bounce GI + native GPU 3D Gaussian Splatting + optical visuo-tactile `GpuGelSightSensor` + browser `FlexGraphWebViewer`), exact implicit-differentiation (IFT) physics & differentiable vision gradients (SHAC + Joint Visual-Force SysID), a standalone zero-Python pure-Rust FP64 physics workspace (`rust/flexgraph-rs`: `fg-solver` / `fg-ffi` / `fg-rl` / `fg-bench` / `fg-cli`) bound via zero-dependency `ctypes` C-ABI, and zero-dependency `.swb` + real-time UDP HIL Rust policy deployment (`rust/serpworm-deploy-rs`) — all compiled directly to GPU machine code via NVRTC with **no CUDA Toolkit (`nvcc`), no Omniverse, and no OpenGL required**.

---

## Architecture

```mermaid
flowchart TB
    subgraph Inputs["Assets, Scenes & Standards"]
        ZOO["Assets Zoo\n(Go2, G1, Franka, Allegro, FourBar, SerpWorm)"]
        IO["Importers & Scene I/O\n(URDF, MJCF, OpenUSD .usda, Binary glTF 2.0 .glb, JSON/YAML, 3D Scenes)"]
    end

    subgraph Solvers["Unified Multi-Physics Backends (Zero-nvcc NVRTC + Pure Rust)"]
        ENG["UnifiedGpuWorld (Single Coupled NVRTC Kernel)\nFeatherstone ABA + Rigid Objects + Compound Non-Convex + GpuTriangleBVH"]
        CONT["Two-Way Deformable & Continuum\nCorotational FEM / RomHyperCore, SoftTet, ClothShell, MlsMpmSoil, SphFluid"]
        DIFF["Differentiable Physics & Vision\nFeatherstoneDiffGpuSolver (IFT) + DiffGpuPbrCamera + SHAC + Joint Diff-SysID"]
        RUST["Pure-Rust FP64 Engine (rust/flexgraph-rs + rust/serpworm-deploy-rs)\nZero-Dep ctypes C-ABI + fg-cli (Zero-Python) + .swb + Real-Time UDP HIL"]
    end

    subgraph SensorsRL["Sensors, Rendering & RL Ecosystem"]
        PBR["Native NVRTC Perception & Viewing\nGpuPbrCamera (Mesh/IBL/GI/Deformable) + 3DGS + GelSight Tactile + Web 3D Viewer"]
        LAB["Unified Task Suite (8 Tasks) & RL\nFastGpuPPO, VisualActorCritic (RGB-D), Gymnasium / rsl_rl / IsaacLab Wrappers"]
        CLI["Unified CLI (python -m flexgraph)\nlist | info | scenes | tasks | view | train | sim2sim | export-rust | bench | audit"]
    end

    ZOO --> ENG
    IO --> ENG
    ENG <--> CONT
    ENG --> PBR
    ENG --> DIFF
    ZOO --> RUST
    PBR --> LAB
    ENG --> LAB
    LAB --> RUST
    CLI --> ENG
    CLI --> LAB
    CLI --> RUST
```

| Module | Scope | Key Primitives |
| :--- | :--- | :--- |
| `flexgraph.engine` | Single-kernel multi-body + terrain + deformable tasks | `UnifiedGpuWorld`, `WorldBuilder`, `FrankaSoftGraspTask`, `FrankaClothLiftTask`, `Go2MpmSandWalkTask`, `SerpWormMpmSandTask`, `SerpWormFullBearingSandTask`, `SerpWormSoftSqueezeTask`, `run_terramechanics_calibration_suite` |
| `flexgraph.featherstone` | GPU articulated dynamics & IFT gradients | `FeatherstoneGpuSolver`, `FeatherstoneDiffGpuSolver`, `TorqueSysIdOptimizer`, `<mimic>` & loop constraints |
| `flexgraph.collision` | Convex, non-convex compound & swept-CCD narrowphase | `CompoundShape`, `decompose_concave_mesh`, GJK/EPA, `condim=4` torsional friction, split-impulse |
| `flexgraph.continuum` | Two-way coupled soft bodies, cloth, granular & fluids | `SphFluidGpuSolver`, `MlsMpmSoilGpuSolver`, `SoftTetGpuSolver`, `GranularDemGpuSolver`, `ClothShellGpuSolver` |
| `flexgraph.render` | Zero-OpenGL NVRTC PBR, 3DGS, Diff-PBR & Web 3D Viewer | `GpuPbrCamera`, `DiffGpuPbrCamera`, `GpuGaussianSplatRenderer`, `GaussianCloud`, `DeformableMeshSpec`, `ParticleCloudVisualSpec`, `FlexGraphWebViewer` |
| `flexgraph.sensors` | GPU raycasting, triangle-BVH & optical visuo-tactile | `GpuTriangleBVH`, `GpuHeightScanner`, `GpuGelSightSensor`, `GelSightCfg`, `TactileTargetSpec` |
| `flexgraph.assets_zoo` | Built-in robots, importers & procedural 3D scenes | `load_zoo_robot`, URDF/MJCF/`usd_importer` (`.usda`)/`gltf_importer` (`.glb`/`.gltf`), `workbench` / `indoor_apartment` / `outdoor_obstacle_course` |
| `flexgraph.lab` | Vectorized RL tasks, PPO & drop-in ecosystem wrappers | `make_task` (8 registered tasks), `FastGpuPPO`, `GymnasiumVecEnvWrapper`, `RslRlVecEnvWrapper`, `UnitreeRslRlCompatWrapper` |
| `flexgraph.rust_core` / `deploy_rust` | Standalone Rust FP64 physics (`ctypes` C-ABI), `.swb`, UDP HIL & `fg-cli` | `RustFeatherstoneSolver`, `RustFeatherstoneBatchSolver`, `RustNvrtcRuntime`, `export_robot_preset_to_swb`, `RustMlpPolicyRuntime`, `RustHilUdpServer`, `find_fg_cli` |
| `serpworm` | 5-segment steel-strip rigid-flexible worm framework & differentiable co-design | 610-node FP64 Corotational FEM (`GPUCore`), `RomHyperCore` V2, `DiffRomHyperGpu` (10D IFT), `SerpWormCoDesignOptimizer`, `FlexWM` |

---

## Capability Matrix

Honest engineering comparison of shipped capabilities (no unmeasured cross-GPU throughput extrapolations):

| Capability | FlexGraph | Isaac Lab (PhysX 5) | MuJoCo 4.1 / MJX | Genesis |
| :--- | :---: | :---: | :---: | :---: |
| **Zero-`nvcc` / Zero-Omniverse install** | **Yes** (`pip` + NVRTC) | No (Omniverse/Kit) | Yes (CPU / JAX) | Partial (Taichi/CUDA) |
| **Batched GPU articulated + rigid contacts** | **Yes** (`B=4,096` 44.8 MB; `B=16,384` 179.7 MB) | Yes (PhysX GPU) | Yes (MJX / Warp) | Yes (Taichi) |
| **Dynamic non-convex Compound + auto-decomp** | **Yes** (pure-NumPy) | Yes (VHACD/SDF) | Convex hulls | Yes (CoACD/SDF) |
| **Static triangle-mesh BVH terrain (`GpuTriangleBVH`)** | **Yes** | Yes | Yes (CPU) / Limited MJX | Yes |
| **`condim=4` torsional friction + split-impulse + CCD** | **Yes** | Yes | Elliptic/Pyramidal | Partial |
| **Corotational FEM beams + ROM rigid-flexible** | **Yes** (SerpWorm) | No | Flexcomp (CPU) | FEM/MPM/SPH |
| **Two-way SoftTet + Cloth + MPM Sand + SPH Fluid** | **Yes** (`5.9e-16–8.6e-16` FP64 / `3.5e-7` FP32 MPM tire & strip conservation) | Partial (PhysX PBD) | No | Yes |
| **Zero-CPU-copy GPU PBR + 3DGS + Optical GelSight Tactile** | **Yes** (3DGS `38k` / GelSight `281 kHz`) | Yes (RTX Hydra) | MJX Warp 3DGS / EGL | LuisaRender |
| **Analytical IFT physics + Diff-PBR + SHAC (`5.6x` faster)** | **Yes** (`cos=1.00000000` interior; `q0` kink noted) | No | MJX autodiff (no IFT) | Diff physics |
| **OpenUSD `.usda` + Binary glTF 2.0 `.glb` + URDF + MJCF** | **Yes** (zero Omniverse) | Native USD (Omniverse) | MJCF / URDF | URDF / MJCF / USD |
| **Zero-Python Pure-Rust core + UDP HIL + `.swb` deploy** | **Yes** (`fg-cli`, `serpworm-rt`, `sensor_age` watchdog) | No | C++ CPU (`mujoco`) | No |
| **Drop-in `gymnasium` + `rsl_rl` + `unitree_rl_gym` wrappers** | **Yes** | Yes | Via wrappers | Via wrappers |
| **Known current boundaries** | OpenUSD `.usdc` needs `usdcat`; single-GPU tested; `dx=11.5 mm` loose-sand MPM still has XY startup settling variance (Z cliff eliminated, `4/4` Co-Design ranking invariant); 14-servo 115.2k UART `<=25 Hz` (natively co-designed; `1 Mbps` for `50+ Hz`) | Heavy multi-GB Kit stack & VRAM | CPU single-node or JAX compile overhead | Heavy Taichi JIT & VRAM |

---

## Same-Machine Benchmarks

All measurements below were collected **live on the exact same machine** (`benchmarks/results/audit_results.json`, reproducible via `python -m flexgraph audit`):

- **Machine**: NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120`, 8 GB VRAM, CUDA 12.8, PyTorch `2.10.0+cu128`, **zero `nvcc`**), 8-core / 16-thread AMD CPU, 31.1 GB RAM, Windows 11, MuJoCo `4.1.0`, PyBullet `3.2.7`.

### 1. Cross-Engine Head-to-Head (`dt = 5 ms`)

| Benchmark | Engine | Batch $B$ | Substeps/s | RTF | Mem (MB) | Settle $\Delta z$ vs. MuJoCo |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Unitree Go2 (18 DoF)** | **FlexGraph GPU (NVRTC, `pgs=8`)** | 4,096 | **13,052,354** | **65,261.8x** | 44.8 | 5.30 mm |
| Unitree Go2 (18 DoF) | FlexGraph GPU (NVRTC, `pgs=10`) | 1 | 6,372 | 31.9x | 0.2 | 5.32 mm |
| Unitree Go2 (18 DoF) | **FlexGraph Rust CPU (16T Rayon, f64)** | 64 | **201,414** | **1,007.1x** | 1.0 | 5.32 mm |
| Unitree Go2 (18 DoF) | FlexGraph Rust CPU (1T, f64) | 1 | 22,100 | 110.5x | 0.5 | 5.32 mm |
| Unitree Go2 (18 DoF) | MuJoCo 4.1.0 CPU (16T Rollout, B=16) | 16 | 417,541 | 2,087.7x | 51.8 | Ref. |
| Unitree Go2 (18 DoF) | MuJoCo 4.1.0 CPU (1T) | 1 | 33,121 | 165.6x | 0.5 | Ref. |
| Unitree Go2 (18 DoF) | PyBullet CPU (1T) | 1 | 5,743 | 28.7x | 0.5 | 11.67 mm |
| **5-Box Active Stack** | **FlexGraph GPU (NVRTC)** | 1,024 | **1,162,366** | **5,811.8x** | 18.6 | `top_z=0.4499 m` |
| 5-Box Active Stack | FlexGraph Rust CPU (16T Rayon, f64) | 16 | 55,127 | 275.6x | 4.8 | `top_z=0.4499 m` |
| 5-Box Active Stack | FlexGraph Rust CPU (1T, f64) | 1 | 5,711 | 28.6x | 0.5 | `top_z=0.4499 m` |
| 5-Box Active Stack | MuJoCo 4.1.0 CPU (16T Batch, B=64) | 64 | 302,265 | 1,511.3x | 12.8 | `top_z=0.4494 m` |
| 5-Box Active Stack | MuJoCo 4.1.0 CPU (1T) | 1 | 23,004 | 115.0x | 1.0 | `top_z=0.4494 m` |
| 5-Box Active Stack | PyBullet CPU (1T) | 1 | 4,054 | 20.3x | 1.0 | `top_z=0.4499 m` |

> **Audit Methodology Transparency**: Every row in `audit_results.json` explicitly tags `mem_source` (`measured_torch_peak` for GPU VRAM — `44.81 MB` at `B=4,096` and `179.73 MB` at `B=16,384` — vs. `measured_rss_delta` / `estimated_*` for CPU rows). Go2 `B=4,096` reports trajectory agreement measured at the exact matched `pgs_iters=8` solver setting (`5.30 mm` settle Z err, `6.20 mm` active Z RMS, `0.0343 rad` joint RMS vs. MuJoCo 4.1.0). On MuJoCo 4.1.0 we benchmark both `mujoco.rollout.Rollout(nthread=16)` and `mujoco.batch.Batch(nsim=16|64, nthread=16, persistent=True)` and report the fastest configuration (`Rollout B=16`: `417.5k` on Go2; `Batch B=64`: `302.3k` on 5-Box). Even against MuJoCo 4.1.0's fastest 16-thread native backend, FlexGraph GPU delivers **31.3x** higher throughput on Go2.

> **Pure-Rust `fg-bench` vs. Rapier3D (`f64`, same 16T CPU)**: `rust/flexgraph-rs` (`fg-solver`/`fg-bench`) runs Unitree Go2 12-DoF at **39,798 sps** (1T) / **233,108 env-sps** (`B=16`) — **10.1x–13.5x faster** than Rapier3D (`2,943` / `23,014` sps), with **0.01 mm** 5-box stack sag vs. Rapier3D's `7.22 mm`.

### 2. Idle vs. Full-Contact Transparency & NVRTC Compile Cache

| Workload | Batch $B$ | Idle (M sub/s) | Active Contact (M sub/s) | Active/Idle | Contacts (I / A) | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| Unitree Go2 (Featherstone) | 4,096 | 20.96 | 11.80 | 0.56x | 0.0 / 2.8 | 44.8 MB |
| Franka Panda + `<mimic>` Gripper | 1,024 | 8.50 | 4.35 | 0.51x | 0.0 / 4.0 | 30.4 MB |
| 5-Box Rigid Stack | 1,024 | 22.57 | 0.95 | 0.04x | 0.0 / 20.0 | 18.6 MB |
| SerpWorm 8-Curved-Pipes (ROM) | 4,096 | 19.65 | 7.99 | 0.41x | 20.0 / 17.7 | 147.9 MB |

*Cold NVRTC compilation is disk-cached to binary CUBINs on first run (`107x–354x` warm speedup): Featherstone Go2 `22.80 s -> 213.0 ms`, Unified Go2+Box+BVH `49.46 s -> 139.8 ms`, `GpuPbrCamera` `8.60 s -> 25.8 ms`, `RomHyperCore` `122.41 s -> 358.9 ms`.*

### 3. Extended Multi-Physics, Photoreal Vision, OpenUSD & Dexterous Benchmarks

| Workload (Live RTX 5060, `section_d`) | Configuration | Measured Throughput | Peak VRAM | Verification |
| :--- | :--- | ---: | ---: | :--- |
| **50-Obj Mixed Non-Convex Clutter** | 15 Compounds + 35 Convex + 4 walls, `B=128`, CG | **20,605 env-steps/s** (`1.03M` obj/s) | 12.2 MB | `181` contacts/env, 0 NaN, 0 tunnel |
| **50-Obj Mixed Non-Convex Clutter** | 12,800 dynamic objs (`B=256`, CG) | **40,569 env-steps/s** (`2.03M` obj/s) | 24.4 MB | 0 NaN, 0 tunnel, `0.0` CG parity |
| **Textured `TriangleMesh` + HDRI IBL PBR** | `B=128`, `64x64`, CUDAGraph | **101,157 FPS** (`1.27 ms/step`) | 35.3 MB | Carbon-fiber Go2 + ceramic mug |
| **Textured `TriangleMesh` + HDRI IBL PBR** | `B=256`, `64x64`, CUDAGraph | **81,840 FPS** (`3.13 ms/step`) | 50.8 MB | Quality `640x360`: **312.6 FPS** (`25.3 MB`) |
| **Zero-Copy GPU RGB-D Vision RL Rollout** | Franka + `64x64x4` RGB-D + CNN (`B=128`) | **26,552 pol/s** (`106.2k` sub/s) | 52.8 MB | Zero CPU image round-trip |
| **Allegro Hand 16-DoF + Cube (`condim=4`)** | `UnifiedGpuWorld`, `B=1024`, `dt=4 ms`, CG | **4,964,187 sub/s** (`19,857x` RTF) | 53.2 MB | `1.24M` pol/s, 0 NaN |
| **OpenUSD `.usda` Scene Import** | `workbench.usda` (`16.6 KB`, zero Omniverse) | **44.80 ms** parse (`19.04 ms` export) | CPU | Lossless physics + material round-trip |

### 4. Frontier Multi-Physics, 3DGS, Visuo-Tactile, SHAC-vs-PPO, Binary glTF 2.0 & Pure-Rust HIL (`section_e`)

| Workload (Live RTX 5060 / 16T CPU) | Configuration | Measured Result | Peak VRAM / Size | Key Verification |
| :--- | :--- | ---: | ---: | :--- |
| **Native GPU 3DGS + PBR Compositing** | `N=6,000` splats, `B=64`, `64x64`, CG | **17,275 FPS** (`38,416` 3DGS-only) | 55.2 MB | Exact z-buffer occlusion, `0.0` CG parity |
| **Optical Visuo-Tactile `GpuGelSightSensor`** | Embossed M6 hex bolt, `B=128`, `64x64`, CG | **281,270 FPS** (**281.3 kHz**) | 34.2 MB | `2.00 mm` relief, `Fz=4.62 N`, 3-LED RGB + shear |
| **Franka + SoftTet Sponge Two-Way** | Neo-Hookean 3D tets (`B=16`) | **905 env-steps/s** | 1.0 MB | `+241 mm` lift, `39.9%` pinch compress, `min_detF=0.432` |
| **Franka + Cloth Sheet Two-Way** | Friction-only pinch (`B=16`) | **730 env-steps/s** | 0.7 MB | `+353 mm` peak lift, `133 mm` catenary drape, 0 NaN |
| **Go2 + MPM Drucker-Prager Sand** | `20,874` particles/env (`B=8`, trot policy) | **794 env-steps/s** | 32.9 MB | `+1.102 m` walk, `33.5 mm` permanent sunken footprints |
| **SerpWorm 40-Strip + MPM Sand & Soft Squeeze** | `SerpWormMpmSandTask` (`38,796` grains) / `SerpWormSoftSqueezeTask` | **`+0.579 m` / `+0.638 m` crawl** | 610-node 30 fps | `13.9 mm` sand ruts; `14.8/11.6 mm` soft-wall defl (`min_detF=0.383`) + `169 mm` cloth |
| **100% Pure-MPM Full-Bearing SerpWorm (V9)** | `SerpWormFullBearingSandTask` (`ground_contact=False`, V9 `26.86 N`, `393k` Klár-2016 `vc` grains, loose dry quartz `E=75 kPa, phi=31 deg`, continuous-particle circular CAD tires + 160-capsule virtual-work strips) | **`+0.413 m` open-loop** / **`+0.229 m` closed-loop** (`3.29` CoT) | 393k grains | **`0.14%`** weight err (`26.90 / 26.86 N`, zero floor); twin ruts **`-3.60/-3.73 mm`** (min `-4.12`), berm `+2.28 mm`, `up_z=0.99996`, `0` SVD/`vc`/force clamps |
| **Analytical SHAC vs. Model-Free PPO** | Franka 7-DoF 3D Reach (`3` seeds, `<=3.5 cm`) | **18.4k vs. 102.4k steps** (**5.56x**) | 8.22s vs. 47.81s | **5.82x** faster wall-clock (`fig5_shac_vs_ppo_efficiency`) |
| **Joint Visual + Force Diff-SysID (Go2)** | Noisy `48x48` RGB-D + torques + GRF | **0.135% max rel err** (`67.7 s`) | -- | Mass `0.006%`, $\mu$ `0.026%`, $k_p$ `0.007%`, Albedo `0.135%` |
| **Binary glTF 2.0 `.glb` Import** | `123.6 KB` mug+oak + 2 embedded PNGs | **30.4 ms** import (`119.9 ms` export) | CPU | `v_err=0.0`, texture corr `0.99997` |
| **Pure-Rust `.swb` 1T Latency (All 4 Robots)** | `go2_flat` / `go2_stairs` / `g1_walk` / `franka_grasp` | **16.7 / 4.8 / 17.8 / 4.1 us** (`p50`) | `207–825 KB` | `1.43e-6` parity vs. PyTorch; 4/4 live MuJoCo 4.1.0 HIL |
| **Pure-Rust UDP HIL Bridge (`hil_udp.rs`)** | 500 Hz binary CRC32 UDP + live MuJoCo 4.1.0 Go2 + `sensor_age` timeout watchdog | **31.0 us** server `p50` (`47.7 us` `p99`) | 0 external crates | `0` falls, `2.475 m` in `2.5 s`, `126/126` pkts; UART budget validated (`31.6 ms` @ 115.2k vs. `3.64 ms` @ 1 Mbps) |
| **Standalone Zero-Python `fg-cli`** | `rust/flexgraph-rs/crates/fg-cli` (`B=16`) | **213.5k** Go2 / **101.0k** Unified env/s | Zero Python | NVRTC `sm_120` probe `4.44e-16` err; `0` clippy warnings |

---

## Zero-Shot Sim2Sim & Live RL Verification

Every policy below was trained inside FlexGraph on the single RTX 5060 Laptop GPU and evaluated with live closed-loop rollouts — including **zero-shot transfer into independent MuJoCo 4.1.0** with no fine-tuning or hyperparameter retuning:

| Task | FlexGraph Training & Eval | Independent Verification / Ablation |
| :--- | :--- | :--- |
| **Unitree Go2 Flat Trot** (`4` velocity commands, `6.0 s`) | `0` falls, `96.5%` diag trot sync, `obs_48d` parity `4.47e-8` | **MuJoCo 4.1.0 Zero-Shot**: PyTorch `4/4` cmds (`0` falls, `6.08 m`, `1.036 m/s`, `96.5%` sync); **Pure-Rust `.swb` HIL**: `0` falls, `6.081 m`, `1.035 m/s` |
| **Unitree Go2 Pure-BVH 10-Step Stairs** (`8 x 32 cm`) | `10/10` steps, `0` falls, `6.535 m`, `0.702 m/s` | **MuJoCo 4.1.0 Zero-Shot**: PyTorch `10/10` steps (`0` falls, `6.312 m` in `8 s` / `6.807 m` in `9 s`, `0.713 m/s`, `+0.944 m`); **Pure-Rust `.swb` HIL**: `10/10`, `0` falls, `6.346 m`, `+0.945 m` |
| **Unitree G1 23-DoF Humanoid Walk** (`6.0 s`) | `0` falls, `4.301 m`, `0.874 m/s`, `pelvis_z=0.7810 m` | **MuJoCo 4.1.0 Zero-Shot**: PyTorch `0` falls, `4.046 m` (`0.817 m/s`, `91.2%` SS @ `cmd 0.70`) / `4.252 m` (`0.859 m/s` @ `0.75`); **Pure-Rust `.swb` HIL**: `0` falls, `3.483 m`, `0.860 m/s` |
| **Franka Panda 8-DoF Cube Grasp & Lift** (`condim=4`, `<mimic>`) | `5/5` poses lifted (`+24.5..32.0 cm`), `mimic=0.0` | **MuJoCo 4.1.0 Zero-Shot**: PyTorch `5/5` lifts (`+29.2..30.4 cm`, `mimic<=5.38e-5`); **Pure-Rust `.swb` HIL**: `3/3` lifts (`+29.4..30.4 cm`, `ee_err=14.9–18.7 mm`) |
| **Unitree Go2 5-Stage Rough-Terrain Curriculum** (pure `GpuTriangleBVH`, `sdf_world=None`) | Auto-climbed `L0 -> lvl_mean=3.60/4.00` (`363/512` on L4 Narrow Bridge) in `7m39s` | **8 s 5-Stage Eval (20 envs)**: **100% (20/20)** survival, `6.305 m` mean dist across Flat / Slopes / Boulders / Stairs / Narrow Bridge |
| **Allegro Hand 16-DoF In-Hand Cube** (`condim=4`) | `6.0 s` eval (`16` envs): **0/16 drops (100% survival)**, `14` goals (`0.875/env`), `best_err=0.302 rad` (`-77.6%` vs. `1.348 rad` init) | **Cradle-Hold Baseline**: `0` goals, `best_err=0.916 rad` (`-67.0%` lower error by trained policy; `1.65` mean tips in contact) |
| **Franka Panda End-to-End `64x64` RGB-D Vision RL** (zero GT cube coords, D435i noise + DR) | `3,946` pixel-RL SPS (`545.8 MB` VRAM, `228 s`): **96.1% best / 75.4% final succ** (`1.39 cm` median err; 64-env: `96.9% / 71.9%`, `1.26 cm`) | **Blind-Image Ablation** (zeroed RGB-D, identical proprio): **0.0% success**, `20.78 cm` mean error |

---

## Physics Fidelity & Differentiability Scorecard

All 7 GPUSimBench-style fidelity checks (`section_c` in `audit_results.json`) plus non-convex & photoreal optics proofs:

| Check | Test Protocol | Measured Result |
| :--- | :--- | :--- |
| **C1: 10-Box Tall Stack (5.0 s)** | `0.30x0.30x0.20 m`, $\mu=0.8$, flush stack | FlexGraph: **12.77 mm** XY drift / **0.28 mm** top-Z err / **0.17 mm** max pen (MuJoCo 4.1.0 elliptic: `0.00 / 6.10 mm`; PyBullet: `11.78 / 2.85 mm`) |
| **C2: Static Friction Critical Angle** | Inclined plane sweep $\mu \in \{0.3, 0.6, 1.0\}$ | Max $|\hat{\theta}_c - \arctan\mu| =$ **0.077 deg** (MuJoCo elliptic: `0.371 deg`) |
| **C3: Restitution & Split-Impulse** | $e \in \{0.0, 0.5, 0.8\}$ drop + 20 mm deep overlap | $e=0.5 \to e_\mathrm{eff}=0.499$, $e=0.8 \to 0.801$; deep-overlap launch **0.00 m/s** (Split) vs. `2.00 m/s` (Baumgarte) |
| **C4: Torsional Pinch Hold** | Single-point sphere pinch under pure spin torque | `condim=3`: **142.3 deg** slip vs. `condim=4`: **0.00 deg** held |
| **C5: Swept Continuous Collision (CCD)** | `60 m/s` sphere vs. `1 cm` wall (`0.30 m/step`) | `CCD ON`: **0 tunneling** vs. `CCD OFF`: tunneled |
| **C6: SerpWorm ROM vs. 610-Node FEM** | Open-loop locomotion accuracy-speed Pareto | `RomHyperCore V2`: **4.09 mm** plate RMS err at **1,322x** speedup (`221,865` pol/s, `32.7 MB` VRAM) |
| **C7: Analytical Gradients vs. FP64 FD** | Contact-active Go2 IFT (settled interior + `q0` boundary check) + `DiffGpuPbrCamera` | Settled interior **all 4 inputs** `cos=1.00000000` (`act_targets` `1.49e-7`, `q0` `3.29e-8`, `qd0` `1.01e-6`, `diff_params` `2.13e-7`); unsettled `p=0` ERP boundary kink `q0` `cos=0.9256`; DiffPBR `body_x` `cos=1.00000000` (`4.89e-8`) |
| **Non-Convex Cavity & Auto-Decomp** | Hollow cup ball drop + concave L-bracket hook | Ball settles `68 mm` below cup rim (`z=0.0320 m`), pours out on tilt; L-bracket/U-channel/cup decomposed in `3–122 ms` |
| **Photoreal IBL, 2-Bounce GI & D435i** | Studio vs. daylight HDRI, Cornell bleed, depth noise | 2-bounce red GI bleed **+0.453** sRGB (`R-B`); D435i `7.8x` quadratic depth noise & `92.9%` grazing dropout |
| **Granular Angle of Repose (Drucker-Prager)** | Column collapse sweep $\phi \in \{28^\circ, 34^\circ, 40^\circ\}$ (`59.5k` grains, `E=250 kPa`) + `194k`-grain pier avalanche | Measured $\hat{\theta} = [28.85^\circ, 31.88^\circ, 34.65^\circ]$, monotonic, **MAE = 2.78 deg**; `194,325`-grain avalanche: `107.4 mm` apex, `281.0 mm` runout (`13,823` grains past pier) |
| **Bekker-Wong Plate Sinkage** | Rigid plate (`b=60 mm`, `127.0k` grains), $p \in [5.2, 17.2]$ kPa | Monotonic sinkage `20.23–60.54 mm`; power law $p = k z^n$: **$k = 241.6$ kPa/m$^n$**, **$n = 0.947$**, **$R^2 = 0.9810$** |
| **Anisotropic Ratchet Drawbar & Conservation** | Directional `box_aniso_mu=(0.08, 0.85, 0.75)` + continuous-particle circular CAD tire & 160-capsule virtual-work strip conservation | Locked backward bite vs. free-rolling drag: **8.54x** mean (**10.22x** peak @ `s=0.50`); Klár-2016 `vc` MPM conservation — Circular tire: **FP64** `lin=8.57e-16` / `ang=1.92e-15`, **FP32** `3.51e-7` / `1.30e-6`; 160-capsule virtual-work strips: **FP64** `5.85e-16` / `2.37e-15`, **FP32** `3.60e-7` / `2.52e-6` |
| **MF-TR FEM Directional VJP Gradients** | 4D V9 CAD scales $(\alpha_t, \alpha_b, \alpha_L, \alpha_W)$ vs. Central FD across 3 regimes | Open Flat `cos=1.000000` (`0.24%`), Curved Pipe `cos=0.999999` (`0.25%`), Soft Sand `cos=0.999974` (`1.95%`) |

### Multi-Fidelity Trust-Region Morphology + Control Co-Design (`codesign_results.json`, `fig7`)

Unified V9 hardware baseline (`SerpWormMorphologySpec`: `0.220 mm` 65Mn strip thickness, `30.00 mm` pre-bent bow, `101.0 mm` strip chord, `123.52 mm` wheel track, asymmetric 10-plate + parabolic arc-length steel mass `2.7385 kg` / `26.8645 N`). Every baseline and MF-TR variant is evaluated on the identical unified objective (exact eccentric-crank tendon + yaw shaft work, true curved-pipe arc-length progress, real hardware servo deadband & gearbox stiction, sandy cross-slope roll terrain) across **3 seeds (`42, 43, 44`)**, followed by **native 25 Hz + 40 ms UART delay + ±4 ms jitter Co-Design**, independent **610-node FP64 Corotational Beam FEM (`GPUCore`)** verification, zero-shot **393k-grain pure-MPM Klár-2016 loose-sand** (`ground_contact=False`) cross-validation, and a **2×2 Morphology × Controller factorial matrix**:

| Regime / Variant | Morphology $(\alpha_t, \alpha_b, \alpha_L, \alpha_W)$ | Speed (mm/s) | CoT | Wall Pen. | Objective / Notes (3-Seed Mean ± SD) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **All-Terrain: Default V9 CAD Gait** | `(1.000, 1.000, 1.000, 1.000)` | 74.5 | 4.758 | 1.210 | `loss=-0.570` (`25 Hz+UART`: `-0.182`) |
| **All-Terrain: Fixed-CAD PPO (`freq`-learned)** | `(1.000, 1.000, 1.000, 1.000)` | 76.2 ± 0.7 | 4.780 ± 0.041 | 1.180 ± 0.012 | `loss=-0.614 ± 0.025` (`freq 1.574 Hz`; 3/3 seeds beat default; `25 Hz+UART`: `-0.262`) |
| **All-Terrain: Fixed-CAD True SHAC (Critic)** | `(1.000, 1.000, 1.000, 1.000)` | 96.0 ± 7.6 | 4.302 ± 0.299 | 1.126 ± 0.126 | `loss=-1.192 ± 0.175` (`25 Hz+UART`: `-0.915`) |
| **All-Terrain: Fixed-CAD Diff-BPTT** | `(1.000, 1.000, 1.000, 1.000)` | 99.4 ± 3.2 | 3.735 ± 0.073 | 0.867 ± 0.011 | `loss=-1.455 ± 0.086` (`25 Hz+UART`: `-1.082`) |
| **All-Terrain: MF-TR Co-Design (FEM VJP + TR)** | `(0.670, 0.814, 0.875, 0.894)` | 104.3 ± 4.0 | **1.825 ± 0.136** | **0.355 ± 0.035** | **`loss=-2.066 ± 0.120`** (`best -2.226`, **`12/12`** FEM TR accepted; **-51.1% CoT**, **-59.1% wall** vs. Diff-BPTT; `25 Hz+UART`: `-2.000`) |
| **All-Terrain: CMA-ES Co-Design (Black-Box)** | `(0.764, 0.864, 1.038, 0.914)` | **122.2 ± 10.1** | **1.732 ± 0.343** | 0.598 ± 0.126 | **`loss=-2.431 ± 0.222`** (`pop=16` global search; higher speed, `1.68x` higher wall pen. & `1.85x` higher seed SD than MF-TR) |
| **All-Terrain: MF-TR 25 Hz + UART Delay/Jitter** | `(0.675, 0.743, 0.921, 0.917)` | **112.6** | **1.831** | **0.673** | **`TR_acc=4/4`**, **`loss=-2.166`** under `25 Hz + 40 ms delay + ±4 ms jitter` (beats 50 Hz-trained MF-TR `-2.000`, Diff-BPTT `-1.082`, SHAC `-0.915`) |
| **Curved Pipe: MF-TR Specialist** | `(0.704, 0.688, 0.876, 0.922)` | 94.7 | **2.677** | **0.533** | **`TR_acc=4/4`**, **-60.2% wall** (`1.338->0.533`), **-3.7% CoT** vs. Fixed Diff-BPTT (`loss=-1.680` vs. `-2.055` aggressive wall-pushing / Default `+0.068`); 610-node FEM `-15.2%` CoT |
| **Soft Sand: MF-TR Specialist** | `(0.755, 1.205, 1.017, 0.761)` | 64.9 | **1.744** | 0.000 | **`TR_acc=3/4`**, **-63.0% CoT (`2.70x`)**, `loss=-1.198 vs -0.646`; **610-node FP64 FEM**: **-62.9% CoT** (`5.198->1.931`) |

**2×2 Morphology ($M$) × Controller ($C$) Factorial Cross-Validation (`factorial_2x2_validation`)** — isolates physical morphology gains from policy gains across three independent physics/hardware regimes:

| Validation Regime | `M0_C0` (V9 + Base) | `M0_C1` (V9 + Opt Pol) | `M1_C0` (Opt Morph + Base) | `M1_C1` (Full Co-Design) | Isolated Main Effects |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **393k Pure-MPM Loose Sand** (`ground_contact=False`) | `9.0 mm/s`, CoT `40.93`, `0.053 m` | `26.4 mm/s`, CoT `15.27`, `0.155 m` | `14.2 mm/s`, CoT `8.11`, `0.084 m` | **`38.9 mm/s` (`+332.9%`), CoT `3.29` (`-92.0%`), `0.229 m`** | **Morphology `-79.3%` CoT**, Controller `-61.1%` CoT; `Fz` err `0.14–0.16%`, `0` SVD/`vc`/strip clamps across all 4 cells |
| **610-Node FP64 Beam FEM** (`soft_sand`, `1.8 s`) | `66.3 mm/s`, CoT `5.20` | `64.5 mm/s`, CoT `5.83` | **`67.0 mm/s`, CoT `1.75` (`-66.3%`)** | `64.5 mm/s`, CoT `1.93` (`-62.9%`, belly `38.1 mm`) | Morphology alone drives `-66.3%` CoT reduction without policy retuning |
| **25 Hz + 40 ms UART Delay + ±4 ms Jitter** (`all_terrain`) | `loss=-1.082` (`96.9 mm/s`, wall `1.75`) | `loss=-1.198` (`99.5 mm/s`, wall `1.80`) | `loss=-1.720` (`97.2 mm/s`, wall `0.64`) | **`loss=-2.166` (`112.6 mm/s`, CoT `1.83`, wall `0.67`)** | **Morphology `-0.803`**, Controller `-0.281` (+ super-additive synergy) |

> **MPM Diagnostics & Grid-Resolution Verification (`mpm_cliff_diagnosis.json`)**: Replacing Eulerian grid-level wheel contact with continuous Lagrangian particle circular-CAD-wheel contact (`R_arc = hx = 18.5 mm`) and 160-capsule dual-owner virtual-work steel-strip coupling eliminated the legacy `-5.6 mm` discrete Z grid-layer velocity cliff: across the closed-loop 4-branch causal fork (`t_fork=2.5 s -> 6.0 s`, `mf_tr_sand_specialist.pt`), `Sand Opt` accelerates smoothly to `54.0 mm/s` late speed (`228.6 mm`, `com_z_drop = 0.61 mm`, `Fz` err `0.03%`) with Branch D (`+0.5*dx` vertical grid shift) differing by only `+0.30 mm` in Z (`126.46` vs. `126.16 mm`; V9 Base `-0.40 mm`), and `0` SVD/`vc`/force/torque/dv/strip clamps across all branches. Across the closed-loop 2×2 XY half-cell grid-phase sweep (`3.5 s`), `MF-TR Sand Opt` beats `V9 Base` on **`4 / 4`** shifts by **`1.98x–3.12x`** (`89–173 mm` vs. `45–61 mm`, `Fz` err `0.25–0.32%`; remaining spread reflects initial B-spline grain settling at `dx=11.5 mm` in `E=75 kPa` loose sand).

> **Real-Hardware Serial Bus Budget (`hardware_io.py`)**: One full half-duplex FashionStar 14-servo write+query cycle requires `14 × 26 B × 10 bits = 3,640 bits` (`31.60 ms` minimum wire time / `31.65 Hz` max at `115,200 bps`; `3.64 ms` / `274.7 Hz` at `1,000,000 bps`). Consequently, `25 Hz` (`40 ms` tick) is the verified single-bus 115.2k rate (`robust_25hz_uart` natively co-designs morphology + policy under `25 Hz + 40 ms` 1-tick observation delay + `±4 ms` bus jitter to `loss=-2.166`), while `50 Hz` deployment requires `1 Mbps` or dual UART buses.

Generated SVG/PNG figures (`benchmarks/results/fig1..fig7.{svg,png}`) and publication-ready `booktabs` tables (`benchmarks/results/audit_tables.tex`, 7 tables) are produced directly from `audit_results.json`, `shac_vs_ppo_results.json`, `terramechanics_validation.json`, and `codesign_results.json`.

---

## Installation & Quick Start

Requires Python >= 3.10 and PyTorch >= 2.8 with CUDA runtime libraries (no `nvcc` compiler needed).

```bash
git clone https://github.com/Kitjesen/serpworm-rl.git
cd serpworm-rl
python -m pip install -e ".[dev,viz]"
# Optional: MuJoCo 4.1+ Sim2Sim verification & PyBullet cross-engine baseline
python -m pip install "mujoco>=4.1.0" pybullet pillow
```

### 1-Command CLI Workflows

```bash
# Discover robots, procedural 3D scenes, registered RL tasks, and active backends
python -m flexgraph list
python -m flexgraph scenes
python -m flexgraph tasks
python -m flexgraph info unitree_go2

# Render a headless PBR preview or launch the zero-dependency Browser 3D Live Viewer
python -m flexgraph view unitree_go2 --terrain stairs --headless --out preview.png
python -m flexgraph view unitree_go2 --web --port 8765

# Export a built-in procedural 3D scene to standard OpenUSD (.usda)
python -m flexgraph scenes --info workbench --export-usda workbench.usda

# Run analytical-gradient SHAC vs. PPO benchmark & Joint Visual-Force Diff-SysID (Fig 5)
python scripts/bench_shac_vs_ppo.py --mode full --out-dir benchmarks/results

# Regenerate Drucker-Prager MLS-MPM terramechanics calibration figure (Fig 6)
python benchmarks/plot_terramechanics.py --input benchmarks/results/terramechanics_validation.json --out-dir benchmarks/results

# Run differentiable SerpWorm morphology + control co-design & regenerate Fig 7
python scripts/run_serpworm_codesign.py
python benchmarks/plot_codesign.py --input benchmarks/results/codesign_results.json --out-dir benchmarks/results

# Train GPU RL policies (or launch flagship scripts for Vision RL / Allegro / Rough Terrain)
python -m flexgraph train unitree_go2 --envs 4096 --iters 100 --out runs/go2_fast
python scripts/train_go2_terrain_curriculum.py --num-envs 512 --iters 200
python scripts/train_allegro_inhand.py --num-envs 512 --iters 250
python scripts/train_franka_vision_rl.py --num-envs 256 --updates 220

# Export any trained checkpoint to zero-dependency Rust (.swb) & run MuJoCo Sim2Sim
python -m flexgraph export-rust runs/go2_fast/go2_fast_policy.pt --out runs/go2_fast/go2.swb
python -m flexgraph sim2sim runs/go2_fast/go2_fast_policy.pt --robot unitree_go2 --seconds 6.0

# Run standalone zero-Python Rust CLI (info, multi-body bench, NVRTC probe, RL self-check/train, .swb deploy bench)
./rust/flexgraph-rs/target/release/fg-cli info
./rust/flexgraph-rs/target/release/fg-cli bench --mode all --batch 16 --steps 60
./rust/flexgraph-rs/target/release/fg-cli rl-check --gpu
./rust/flexgraph-rs/target/release/fg-cli rl-train --env go2 --arch mlp --envs 8 --horizon 16 --rollouts 3 --out rust/flexgraph-rs/target/go2.swb

# Reproduce the complete community benchmark & physics fidelity audit (Sections A-E + 7 LaTeX tables)
python -m flexgraph audit --sections A,B,C,D,E --mode full --out-dir benchmarks/results
```

### Python SDK Snippet

```python
import flexgraph

# 1. Unified Task Suite + Gymnasium / rsl_rl drop-in wrapper
env = flexgraph.make_task("FlexGraph-Allegro-Cube-v0", num_envs=256)
gym_env = flexgraph.GymnasiumVecEnvWrapper(env, as_numpy=False)  # zero-copy GPU tensors

# 2. Procedural 3D Scene -> UnifiedGpuWorld + OpenUSD (.usda)
scene = flexgraph.build_scene("workbench")
scene.export_usda("workbench.usda")
world = scene.build_world(batch=64, device="cuda")
world.reset()
world.step(steps=20)
```

### SerpWorm-RL Rigid-Flexible Locomotion

```bash
# Train 5-segment steel-strip rigid-flexible worm with FlexWM + RomHyperCore
python scripts/train_autonomous.py \
  --out runs/serpworm_train \
  --hardware-preset v9_needle_clutch --arch flexwm --diverse-v8 --include-q-err \
  --envs 4096 --horizon 48 --rollouts 350 --plate-solver rom_cuda --symmetry-aug --amp

python -m serpworm.rl.eval_path_tracking --ckpt runs/serpworm_train/latest.pt --out runs/eval/path_tracking
```

---

## Repository Layout

```text
serpworm-rl/
├── src/flexgraph/     # Unified GPU multi-physics, non-convex collision, PBR/Diff-PBR, OpenUSD, task suite & CLI
├── src/serpworm/      # 5-segment rigid-flexible worm FEM/ROM solvers, FlexWM RL & evaluation
├── rust/              # Standalone pure-Rust FP64 physics (flexgraph-rs: fg-solver/fg-ffi/fg-rl/fg-bench/fg-cli, ctypes C-ABI) & .swb + UDP HIL runtime (serpworm-deploy-rs)
├── benchmarks/        # Reproducible community audit suite, figure generator & LaTeX tables
├── scripts/           # Flagship RL training, zero-shot MuJoCo Sim2Sim & deployment scripts
├── tests/             # GPU/CPU physics, vision, OpenUSD, CLI, Sim2Sim & regression test suites
├── assets/            # Robot URDF/MJCF models & geometry assets
└── docs/              # Design notes, experimental records & V1/V2 robot specs (docs/ROBOT_VERSIONS.zh-CN.md)
```

---

## Acknowledgments

The 3D corotational beam formulation builds on [SOFA BeamAdapter](https://github.com/sofa-framework/BeamAdapter) (LGPL-2.1 license in [`archive/reference/BeamAdapter/LICENSE.md`](archive/reference/BeamAdapter/LICENSE.md)); worm CPG and soft-body locomotion modeling builds on [Liu et al. (2022)](https://arxiv.org/pdf/2207.04899) and [Gasoto et al. (2019)](https://arxiv.org/pdf/1904.02833).
