# SerpWorm-RL & FlexGraph (`v0.0.2`)

面向刚柔耦合连续体与仿生机器人的 **FP64 / ROM CUDA 物理仿真、纯本体与路径引导世界模型强化学习、多形态通用控制与 HIL 部署** 框架。

## 架构概览

| 模块 | 路径 | 核心内容 |
| :--- | :--- | :--- |
| **SerpWorm-RL** | [`src/serpworm/`](src/serpworm/) | 五体节预弯钢片机器人 FP64 `fused_cuda` 与 6-DOF 钢带降阶 `rom_cuda` 仿真、金属单向滚针离合器标定、FlexWM 1.0 s 世界模型 + Soft-MoE + 缓存 PPO、精确 $\mathbb{Z}_2$ 等变、路径跟踪（上层 `PathTracker` 与原生 69D 路径条件策略）及 TorchScript / HIL 部署 |
| **FlexGraph Python** | [`src/flexgraph/`](src/flexgraph/) | 声明式刚柔多图 IR、可组合 3D SDF 环境、形态无关 `TokenizedHIMDreamWaQ`、有限群等变封装与多形态 PPO（见 [`src/flexgraph/README.md`](src/flexgraph/README.md)） |
| **FlexGraph-RS** | [`rust/flexgraph-rs/`](rust/flexgraph-rs/) | 8-Crate 纯 Rust FP64 引擎：协同旋转梁 + DER 杆、C-IPC / SOCP 接触、URDF/MJCF 导入、伴随可微与 36 符号 C-ABI（见 [`rust/flexgraph-rs/README.md`](rust/flexgraph-rs/README.md)） |

## 实测亮点

| 项目 | 核心指标 |
| :--- | :--- |
| **实机台架标定** | UTM 0–45 mm 压缩峰值 `42.681 vs 42.707 N`（`R²=0.999857`）；双激光偏心曲柄位移误差 `≤ 0.42 mm` |
| **GPU 融合核 & ROM 加速** | FP64 `fused_cuda`（RTX 5090, `B=1024, dt=1 ms`）达 `4,745.9 sps`（`E=16, 153×`）/ `9,383.3 sps`（`E=8, 303×`），误差 `≤ 4.84×10⁻¹² m`；标定 `rom_cuda` 6-DOF 降阶核进一步提速训练 |
| **FlexWM 预测与部署** | 单线程 CPU 推理 `p50 = 0.846 ms`（`p95 = 0.888 ms`）；1.0 s 预测 `OL vx MAE = 13.01 mm/s (R²=0.704)` |
| **纯本体自主运动与路径跟踪** | 12 工况直行 `MAE = 4.03 mm/s (R²=0.9878)`、$\mathbb{Z}_2$ 降不对称 `2.6×–18×`；10 场景预设路径跟踪零失稳（开阔地均横向偏差 `7.6 mm`，直角/Z 管接触壁力 `0.31–0.95 N`） |
| **真实扰动与连贯综合任务** | 6 类扰动（定位噪声/100 ms 延迟、进管定位断联盲穿、油污低摩擦、+6° 爬坡、管出碎石）与 8.87 m 五赛段一镜到底任务均 `100%` 零失稳完赛（全程均横向偏差 `17.5 mm`） |
| **FlexGraph-RS (Rust)** | 对 `GPUCore` 误差 `≤ 3.425×10⁻¹² m`；SerpWorm-5 `46.8×`（`1,064 steps/s`）；Endoscope `22,192 steps/s` |

## 安装

需要 Python ≥ 3.10、PyTorch ≥ 2.8（GPU 训练建议配置 CUDA `nvcc` + `ninja`；Rust 引擎可选）。

```bash
python -m pip install -e ".[dev,viz]"
# 可选：启用 CUDA JIT / MuJoCo 渲染 / Rust fg-ffi 动态库
python -m pip install ninja mujoco pillow
cargo build --release --manifest-path rust/flexgraph-rs/Cargo.toml -p fg-ffi
```

## 快速开始

```bash
# 1. 核心回归测试（Windows CPU 建议先设 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1）
pytest -q tests/test_package_smoke.py tests/test_contact_model.py tests/test_world_model.py tests/test_path_tracker.py tests/test_flexgraph.py

# 2. FlexWM 1.0 s 世界模型训练（支持 --plate-solver rom_cuda 或 fused_cuda，可选 --include-path-obs 开启 69D 路径条件训练）
python scripts/train_autonomous.py \
  --out runs/flexwm_train \
  --hardware-preset v9_needle_clutch --arch flexwm --diverse-v8 --include-q-err \
  --envs 4096 --horizon 48 --rollouts 350 --plate-solver rom_cuda --symmetry-aug --amp

# 3. 路径跟踪 / 真实扰动 / 8.87 m 五赛段综合任务评测
python -m serpworm.rl.eval_path_tracking --ckpt runs/flexwm_train/latest.pt --out runs/demos/path_tracking
python -m serpworm.rl.eval_realistic_field --ckpt runs/flexwm_train/latest.pt --out runs/demos/realistic_field
python -m serpworm.rl.eval_integrated_mission --ckpt runs/flexwm_train/latest.pt --out runs/demos/integrated_mission

# 4. FlexGraph 多形态训练 / TorchScript 导出与 HIL 干跑
python scripts/train_flexgraph.py --morphologies all --device cuda --backend auto --envs 128 --rollouts 120 --amp-bf16 --out-dir runs/flexgraph_multi
python scripts/export_deploy_policy.py --checkpoint runs/flexwm_train/latest.pt --out-dir runs/flexwm_train/deploy_export
```

## 目录与文档

```text
serpworm-rl/
├── src/          # serpworm (主线包) · flexgraph (Python 框架) · flexgraph_rs (Rust 绑定)
├── rust/         # flexgraph-rs 8-Crate 纯 Rust 物理引擎
├── scripts/      # 训练、评测、基准、部署与论文素材导出脚本
├── tests/        # 24 个 pytest 单元与数值等价测试模块
├── docs/         # 论文基准/理论文档 (paper/) 与历史设计文档
├── assets/       # 拓扑参数 (inputs/) · CAD/URDF (cad/) · 演示素材 (media/)
└── legacy/ archive/  # 早期实验脚本与历史归档
```

**详细索引**：[文档总览](docs/README.md) · [论文基准表](docs/paper/BENCHMARK_TABLES.md) · [脚本目录](scripts/README.md) · [FlexGraph Python](src/flexgraph/README.md) · [FlexGraph-RS](rust/flexgraph-rs/README.md) · [资产说明](assets/README.md) · [历史归档](archive/README.md)

## 致谢

3D 协同旋转梁参考 [SOFA BeamAdapter](https://github.com/sofa-framework/BeamAdapter)（LGPL-2.1 见 [`archive/reference/BeamAdapter/LICENSE.md`](archive/reference/BeamAdapter/LICENSE.md)）；CPG 与软体蛇仿真参考 [Liu et al. (2022)](https://arxiv.org/pdf/2207.04899) 与 [Gasoto et al. (2019)](https://arxiv.org/pdf/1904.02833)。
