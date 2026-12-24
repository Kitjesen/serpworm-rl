# 全量零 Python Rust 迁移路线图

本文档记录 `serpworm-rl` 当前代码构成与分四波次完成**零 Python**（含求解器、环境、标定、渲染与 PPO 神经网络训练）的迁移路线。

## 一、迁移基线（已实测）

| 模块语言 | 文件数 | 代码行数（LOC） | 当前覆盖范围 |
| :--- | ---: | ---: | :--- |
| **Rust (`rust/`)** | 122 `.rs` | 189,577 | 接触/SDF/IR/拓扑/Featherstone/VBD/Kamino/MPM/Newton v5、FFI、CLI、V2 3D 耦合与 PBR 渲染、`.swb` AVX2 部署运行时 |
| **Rust CUDA (`rust/.../kernels/`)** | 19 `.cu/.cuh` | 26,278 | MPM、DEM、草地、VBD、Kamino、V2 耦合、策略推理、PBR 光栅/光追 |
| **Python (`src/`)** | 176 `.py` | 215,944 | `RomHyperV2` 6 节训练壳、`V2ThesisEnv`、`sim2real` 木板标定、PPO/HIM/FlexWM 训练与出图、以及与 Rust 重复的旧求解器副本 |
| **Python CUDA (`src/.../csrc/`)** | 5 `.cu/.cuh` | 17,850 | `rom_physics.cu`、`rom_hyper_v2.cu`、`rom_hyper_adjoint.cu`、`fused_physics.cu`、`flexgraph_common.cuh` |

## 二、四波次零 Python 迁移计划

| 波次 | 交付目标 | 关键产物 | 状态 |
| :--- | :--- | :--- | :--- |
| **Wave 1** | **纯 Rust 零 `nvcc` 强化学习训练闭环**（CPU + NVRTC GPU 算子 + `.swb` 导出） | `crates/fg-rl`（`rng` / `nn` / `cuda_nn` + `rl_nn.cu` / `swb_writer` / `env` / `ppo`）、`fg-cli rl-check`、`fg-cli rl-train` | **已完成** |
| **Wave 2** | **6 节 Track B 训练与真机木板标定全量迁入 Rust** | `fg-solver` 原生 `RomHyperV2` 6 节 GPU 驱动（拼接 `rom_physics.cu` + `rom_hyper_v2.cu`）、`V2ThesisEnv` 10 工况/8 管道/5 地形/5 轴 DR/3 阶段课程、`HIM-DreamWaQ` + `FlexWM`、`fg-cli sim2real` | 待启动 |
| **Wave 3** | **通用多物理与多机器人渲染/任务迁入 Rust** | `UnifiedGpuWorld`、通用 `GpuPbrCamera` / `3DGS` / `GelSight`、`FlexGraphLab`（`Go2` / `G1` / `Franka` / `Allegro`） | 待启动 |
| **Wave 4** | **退役重复 Python 源码** | 经 CLI 数值一致性与回归门控验证后，移除 `src/flexgraph/` 与 `src/serpworm/` 中的冗余求解器、环境与训练实现 | 待启动 |

## 三、Wave 1 验收结果

- **单测与构建**：`cargo test --release -p fg-rl -- --test-threads=1` 3/3 通过；`cargo build --release -p fg-cli` 零警告通过。
- **`fg-cli rl-check --gpu --json`**：`all_ok=true`
  - 数值梯度最大相对误差：Linear `7.53e-4`、LayerNorm `2.22e-3`、CausalConv1d `2.20e-3`、EstNet `1.43e-4`
  - SWB1 往返最大绝对误差：MLP `2.33e-9`、EstNet `2.61e-8`
  - NVRTC GPU 对齐（`RTX 5060 Laptop GPU`, `sm_120`）：最大误差 `<= 3.81e-6`（AdamW `0.0`）
  - Toy PPO 收敛：奖励 `-3.2121 -> -2.1033`
- **端到端 `rl-train -> deploy-bench`**（`x86_64-avx2+fma-panel8`）：
  - `go2` + `mlp`：`swb_verified=true`，推理 `p50 = 0.8 us`（`1.25 MHz`）
  - `v2_6seg` + `estnet`：`swb_verified=true`，推理 `p50 = 65.8 us`（`15.2 kHz`）
