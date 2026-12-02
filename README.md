# SerpWorm-RL & FlexGraph (`v0.9.1`)

面向刚柔耦合连续体与仿生机器人的 **FP64 物理仿真、纯本体世界模型强化学习、多形态通用控制与 HIL 部署** 框架。

## 架构概览

| 模块 | 路径 | 核心内容 |
| :--- | :--- | :--- |
| **SerpWorm-RL (`v9.1`)** | [`src/serpworm/`](src/serpworm/) | 五体节预弯钢片机器人 FP64 `fused_cuda` 仿真、金属单向滚针离合器标定（`v9_needle_clutch`）、FlexWM 1.0 s 世界模型 + Soft-MoE + 缓存 PPO、精确 $\mathbb{Z}_2$ 等变与 TorchScript / HIL 部署 |
| **FlexGraph Python** | [`src/flexgraph/`](src/flexgraph/) | 声明式刚柔多图 IR、可组合 3D SDF 环境、形态无关 `TokenizedHIMDreamWaQ`、有限群等变封装与多形态 PPO（见 [`src/flexgraph/README.md`](src/flexgraph/README.md)） |
| **FlexGraph-RS v2** | [`rust/flexgraph-rs/`](rust/flexgraph-rs/) | 8-Crate 纯 Rust FP64 引擎：协同旋转梁 + DER 杆、C-IPC / SOCP 接触、URDF/MJCF 导入、伴随可微与 36 符号 C-ABI（见 [`rust/flexgraph-rs/README.md`](rust/flexgraph-rs/README.md)） |

## 实测亮点

| 项目 | 核心指标 |
| :--- | :--- |
| **实机台架标定** | UTM 0–45 mm 压缩峰值 `42.681 vs 42.707 N`（`R²=0.999857`）；双激光偏心曲柄位移误差 `≤ 0.42 mm` |
| **GPU 融合核 (`fused_cuda`)** | RTX 5090 (`B=1024, dt=1 ms`) 达 `4,745.9 sps`（`E=16, 153×`）/ `9,383.3 sps`（`E=8, 303×`）；FP64 误差 `≤ 4.84×10⁻¹² m` |
| **FlexWM v9.1 部署与预测** | 单线程 CPU 推理 `p50 = 0.846 ms`（`p95 = 0.888 ms`）；1.0 s 预测 `OL vx MAE = 13.01 mm/s (R²=0.704)` |
| **纯本体自主跟踪** | `v8` 12 工况直行 `MAE = 4.03 mm/s (R²=0.9878)`、$\mathbb{Z}_2$ 降不对称 `2.6×–18×`；`v7.1` `MAE = 2.74 mm/s`、`0/24` 失败 |
| **FlexGraph-RS v2 (Rust)** | 对 `GPUCore` 误差 `≤ 3.425×10⁻¹² m`；SerpWorm-5 `46.8×`（`1,064 steps/s`）；Endoscope `22,192 steps/s` |

## 安装

需要 Python ≥ 3.10、PyTorch ≥ 2.8（GPU 训练建议配置 CUDA `nvcc` + `ninja`；Rust 引擎可选）。

```bash
python -m pip install -e ".[dev,viz]"
# 可选：启用 fused_cuda JIT / MuJoCo 渲染 / Rust fg-ffi 动态库
python -m pip install ninja mujoco pillow
cargo build --release --manifest-path rust/flexgraph-rs/Cargo.toml -p fg-ffi
```

## 快速开始

```bash
# 1. 核心回归测试（Windows CPU 建议先设 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1）
pytest -q tests/test_package_smoke.py tests/test_contact_model.py tests/test_world_model.py tests/test_flexgraph.py

# 2. v9.1 金属滚针离合器 + FlexWM 1.0s 世界模型训练 (GPU)
python scripts/train_autonomous.py \
  --out runs/v91_needle_flexwm_4096 \
  --hardware-preset v9_needle_clutch --arch flexwm --diverse-v8 --include-q-err \
  --envs 4096 --horizon 48 --rollouts 300 --plate-solver fused_cuda --symmetry-aug --amp

# 3. 1.0 s 世界模型预测基准 / FlexGraph 多形态训练 / TorchScript 导出与 HIL 干跑
python scripts/bench_flexwm_1s.py --policy-ckpt runs/v8_diverse_4096/latest.pt --hardware-preset v9_needle_clutch --out runs/flexwm_1s_bench
python scripts/train_flexgraph.py --morphologies all --device cuda --backend auto --envs 128 --rollouts 120 --amp-bf16 --out-dir runs/flexgraph_multi_v1
python scripts/export_deploy_policy.py --checkpoint runs/v8_diverse_4096/latest.pt --out-dir runs/v8_diverse_4096/deploy_export
```

## 目录与文档

```text
serpworm-rl/
├── src/          # serpworm (主线包) · flexgraph (Python 框架) · flexgraph_rs (Rust 绑定)
├── rust/         # flexgraph-rs 8-Crate 纯 Rust 物理引擎
├── scripts/      # 训练、评测、基准、部署与演示/论文脚本 (37 个入口)
├── tests/        # 22 个 pytest 单元与数值等价测试模块
├── docs/         # 论文基准/理论文档 (paper/) 与早期 v1–v5 历史归档
├── assets/       # 拓扑参数 (inputs/) · CAD/URDF (cad/) · 演示视频 (media/)
└── legacy/ archive/  # 早期 v1–v3 脚本与历史实验归档
```

**详细索引**：[文档总览](docs/README.md) · [论文基准表](docs/paper/BENCHMARK_TABLES.md) · [脚本目录](scripts/README.md) · [FlexGraph Python](src/flexgraph/README.md) · [FlexGraph-RS v2](rust/flexgraph-rs/README.md) · [资产说明](assets/README.md) · [历史归档](archive/README.md)

## 致谢

3D 协同旋转梁参考 [SOFA BeamAdapter](https://github.com/sofa-framework/BeamAdapter)（LGPL-2.1 见 [`archive/reference/BeamAdapter/LICENSE.md`](archive/reference/BeamAdapter/LICENSE.md)）；CPG 与软体蛇仿真参考 [Liu et al. (2022)](https://arxiv.org/pdf/2207.04899) 与 [Gasoto et al. (2019)](https://arxiv.org/pdf/1904.02833)。
