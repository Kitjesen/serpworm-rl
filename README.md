# SerpWorm-RL & FlexGraph (`v0.9.1`)

面向刚柔耦合连续体与模块化仿生机器人的全栈 **FP64 物理仿真、纯本体世界模型强化学习、形态无关通用控制与硬件在环部署** 代码库。

---

## 三层软件架构

| 层级 | 目录 | 核心能力 |
| :--- | :--- | :--- |
| **SerpWorm-RL (`v9.1`)** | [`src/serpworm/`](src/serpworm/) | 五体节预弯弹簧钢片机器人（5 体节 / 40 根钢片 / 10 拉绳 / 4 偏航 / 20 单向轮）的无损 FP64 `fused_cuda` 仿真、金属单向滚针离合器标定（`v9_needle_clutch`）、**FlexWM v9.1**（1.0 s 潜空间世界模型 + 4-Expert Soft-MoE + 缓存 PPO）、HIM-DreamWaQ + 鞍点安全精确 $\mathbb{Z}_2$ 等变与 TorchScript / HIL 部署 |
| **FlexGraph Python** | [`src/flexgraph/`](src/flexgraph/) | 声明式二分多图 IR（`RigidFlexGraph`）、可组合 3D SDF 世界、统一各向异性接触、形态无关 `TokenizedHIMDreamWaQ`、有限群精确 Reynolds 等变、多形态 PPO 训练器与自动回退 Rust FFI 桥接（详见 [`src/flexgraph/README.md`](src/flexgraph/README.md)） |
| **FlexGraph-RS v2** | [`rust/flexgraph-rs/`](rust/flexgraph-rs/)<br>[`src/flexgraph_rs/`](src/flexgraph_rs/) | 8-Crate 纯 Rust FP64 物理引擎：3D 协同旋转梁 + DER/Cosserat 杆、C-IPC / Tight-Inclusion CCD、Compliance LCP + Clarabel SOCP、`faer` 稀疏求解、URDF/MJCF 导入、伴随可微与 36 个 C-ABI 符号 |

---

## 核心特性（v9.1 主线）

- **无损 FP64 刚柔耦合物理 (`gpu_core.py`, `fused_physics.cu`, `wheel_stiction.py`)**
  - 3D 协同旋转欧拉-伯努利梁 + 6×6 Block-Thomas / Schur 消元，与 PyTorch 参考实现 `segment_lu` 200 步位置偏差 `≤ 4.84×10⁻¹² m`（v9 滚针离合器） / `≤ 4.35×10⁻¹⁰ m`（全 ARPC）。
  - **Option-1 金属单向滚针离合器预设 (`HardwareConfig.v9_needle_clutch`)**：显式建模轴承常预载阻力 $T_0 = 1.8\text{ mN}\cdot\text{m}$（`env_dynamics[:, 7]`，默认 `0.0` 保持旧版 `v5_realistic` 0-ULP 兼容）、$1.5^\circ$ 背隙、轻载失速/空转停转，以及配套双质量斜坡 OLS 辨识（`fit_two_mass_tilt_clutch`）。
  - 真实偏心曲柄力臂 + 导孔 Capstan 摩擦 + 舵机静态 $I^2R$ 铜损焦耳热功耗、600 节点钢片碰撞接触与 10 类管道/自然地形工况（`--diverse-v8`）。
- **FlexWM v9.1 纯本体世界模型策略 (`world_model.py`, `train_autonomous.py`, `policy_runtime.py`)**
  - 仅依赖关节编码器、软件 `q_err` 与机身 IMU，无需外部视觉或定位。
  - 1.0 s（`K=10 @ 10 Hz`）无解码器 CDP-RSSM + EMA/VICReg；部署期 `K_plan=2`（0.2 s）前瞻 + 4 帧原始观测直连 + 零初始化 `tanh(wm_gate)` 门控 + 4-Expert Soft-MoE（FP32 路由、负载均衡与 $\mathbb{Z}_2$ 镜像不变正则）；缓存世界模型特征使 PPO 更新提速 3–4×。
  - 零 `TracerWarning` 冻结 TorchScript 导出（`DeployableFlexWMActor`）与 $O(1)$ 风险缩放护栏（`SafetyGuard.compute_risk_scale`）。

---

## 关键实测汇总

| 维度 | 对象 / 配置 | 实测指标 |
| :--- | :--- | :--- |
| **UTM 轴向压缩标定** | 0–45 mm 5 周期实机 vs FP64 协同旋转梁 | 峰值 `42.681 vs 42.707 N`（`-0.06%`），`RMSE = 0.1384 N`，`R² = 0.999857` |
| **双激光台架标定** | Exp 126–128 单体节偏心曲柄拉绳 | 双侧伸缩与左右偏转中心位移误差 `≤ 0.42 mm` |
| **GPU 融合核吞吐** | RTX 5090, `B=1024, dt=1.0 ms`, 隐式 ARPC | `E=16`: `4,745.9 sps`（`153.18×`, `3.39 GB`）；`E=8`: `9,383.3 sps`（`302.86×`, `1.72 GB`） |
| **FlexWM v9.1 推理与预测** | 单线程 Linux CPU (`B=1, K_plan=2`) / 1.0 s 预测 | 推理 **`p50 = 0.846 ms`（`p95 = 0.888 ms`）**；1.0 s `OL vx MAE = 13.01 mm/s (R²=0.704)`，`CL vx MAE = 17.40 mm/s` |
| **v8 / v7.1 纯本体跟踪** | `v8_diverse_4096`（12 工况） / `v71_Lduct_4096`（24 扫频） | v8 直行 `MAE = 4.03 mm/s (R²=0.9878)`、转弯 `R²=0.9810`、$\mathbb{Z}_2$ 降不对称 `2.6×–18×`；v7.1 直行 `MAE = 2.74 mm/s (R²=0.9946)`、`0/24` 失败 |
| **FlexGraph-RS v2** | 纯 Rust FP64 + Rayon 多核引擎 | 对 `GPUCore` 偏差 `≤ 3.425×10⁻¹² m`；SerpWorm-5 `46.82×`（`1,064 env-steps/s`）；Endoscope `22,192 env-steps/s`；`83/83` Cargo + `9/9` FFI 通过 |

---

## 环境与安装

- **基础要求**：Python ≥ 3.10、PyTorch ≥ 2.8（GPU 训练建议配置 CUDA Toolkit `nvcc` + `ninja` 自动编译 `fused_physics.cu`）。
- **可选组件**：`mujoco>=3.2` / `pillow` / `ffmpeg`（3D 渲染）；Rust 2021（编译 `rust/flexgraph-rs/`）。

```bash
# 安装 Python 包与测试/可视化依赖
python -m pip install -e ".[dev,viz]"

# 可选：启用 fused_cuda JIT 编译与 MuJoCo 渲染
python -m pip install ninja mujoco pillow

# 可选：编译 FlexGraph-RS v2 动态库 (fg-ffi)
cargo build --release --manifest-path rust/flexgraph-rs/Cargo.toml -p fg-ffi
```

---

## 快速开始

### 1. 回归测试与内核验证

```bash
# 核心包、滚针离合器物理、FlexWM 与 FlexGraph 回归
pytest -q tests/test_package_smoke.py tests/test_contact_model.py tests/test_world_model.py tests/test_flexgraph.py tests/test_flexgraph_rs.py

# 完整 Python 回归套件（Windows CPU 建议先设置 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1）
pytest -q

# FlexGraph-RS v2 全部 Cargo 测试
cargo test --workspace --manifest-path rust/flexgraph-rs/Cargo.toml

# FP64 fused_cuda 一致性与吞吐基准
python scripts/benchmark_cuda_kernel.py --batch 2048 --dt 0.0005 --substeps 200 --iters 5
```

### 2. SerpWorm-RL v9.1（滚针离合器 + FlexWM）训练与 1.0 s 预测基准

```bash
# v9.1 金属单向滚针离合器 + FlexWM 1.0s 世界模型训练 (GPU, fused_cuda)
python scripts/train_autonomous.py \
  --out runs/v91_needle_flexwm_4096 \
  --hardware-preset v9_needle_clutch \
  --arch flexwm --diverse-v8 --include-q-err \
  --envs 4096 --horizon 48 --rollouts 300 \
  --plate-solver fused_cuda --symmetry-aug --amp

# FlexWM 1.0 s 预测误差与单线程 CPU 延迟基准
python scripts/bench_flexwm_1s.py \
  --policy-ckpt runs/v8_diverse_4096/latest.pt \
  --hardware-preset v9_needle_clutch \
  --out runs/flexwm_1s_bench

# 多速度/转弯/阶跃指令跟踪扫频评测 (Raw vs 鞍点安全 Z2 vs Naive Z2)
python scripts/eval_tracking_sweep.py \
  --checkpoints runs/v8_diverse_4096/latest.pt \
  --modes raw,z2,z2_naive \
  --device cuda --plate-solver fused_cuda \
  --out-dir runs/tracking_eval
```

### 3. FlexGraph 多形态训练与 TorchScript / HIL 部署

```bash
# FlexGraph 多形态通用 RL 训练
python scripts/train_flexgraph.py \
  --morphologies all --schedule round_robin \
  --device cuda --backend auto \
  --envs 128 --horizon 24 --rollouts 120 \
  --amp-bf16 --out-dir runs/flexgraph_multi_v1

# 导出冻结 TorchScript 策略 (.ts) 并运行 200 步 HIL 干跑验证
python scripts/export_deploy_policy.py \
  --checkpoint runs/v8_diverse_4096/latest.pt \
  --out-dir runs/v8_diverse_4096/deploy_export

python scripts/run_hil_dryrun.py \
  --checkpoint runs/v8_diverse_4096/latest.pt \
  --out-dir runs/deploy_hil_dryrun --steps 200
```

---

## 目录结构

```text
serpworm-rl/
├── pyproject.toml                   # 包配置 (v0.9.1)、依赖与 CLI 入口
├── requirements.txt                 # 最小运行依赖
├── src/
│   ├── serpworm/                    # SerpWorm-RL 主线包 (physics / envs / rl / deploy / probes)
│   │   ├── config.py                # HardwareConfig (v5_realistic, v9_needle_clutch) & DomainRandConfig
│   │   ├── physics/                 # gpu_core.py, fused_cuda.py, csrc/fused_physics.cu, wheel_stiction.py, pipe_geometry.py
│   │   ├── envs/                    # autonomous_env.py (v6–v9.1), unified_env.py (v5), rewards.py
│   │   ├── rl/                      # world_model.py (FlexWM v9.1), him_dreamwaq.py, models.py, train_autonomous.py, eval_autonomous.py
│   │   └── deploy/                  # policy_runtime.py (TorchScript / SafetyGuard), hardware_io.py, sysid_toolkit.py
│   ├── flexgraph/                   # FlexGraph Python 通用刚柔耦合 RL 框架
│   └── flexgraph_rs/                # FlexGraph-RS v2 Python FFI 绑定与一致性校验
├── rust/flexgraph-rs/               # FlexGraph-RS v2 8-Crate 纯 Rust 引擎
├── scripts/                         # 训练、评测、基准、部署与演示/论文脚本 (见 scripts/README.md)
├── tests/                           # 22 个 pytest 单元与数值回归测试模块
├── docs/                            # 论文文档与历史架构记录索引 (见 docs/README.md)
├── assets/                          # 参数化拓扑输入 (inputs/)、CAD/URDF (cad/) 与媒体 (media/)
├── legacy/                          # 归档的早期 v1–v3 脚本 (见 legacy/README.md)
└── archive/                         # 历史实验快照、日志与 BeamAdapter 许可参考
```

---

## 文档索引

- **总文档与论文索引**：[`docs/README.md`](docs/README.md)（含 [`docs/paper/`](docs/paper/BENCHMARK_TABLES.md) 全部 6 篇基准/理论/架构文档与早期 v1–v5 历史设计归档）
- **脚本目录索引**：[`scripts/README.md`](scripts/README.md)
- **FlexGraph Python 模块说明**：[`src/flexgraph/README.md`](src/flexgraph/README.md)
- **FlexGraph-RS v2 Rust 引擎说明**：[`rust/flexgraph-rs/README.md`](rust/flexgraph-rs/README.md)
- **拓扑、CAD 与媒体资产说明**：[`assets/README.md`](assets/README.md)（含 [CAD / URDF](assets/cad/README.zh-CN.md)）
- **历史脚本与实验归档**：[`legacy/README.md`](legacy/README.md) · [`archive/README.md`](archive/README.md)

---

## 来源与致谢

- 3D 协同旋转梁参考 [SOFA BeamAdapter](https://github.com/sofa-framework/BeamAdapter)（LGPL-2.1 许可保留于 [`archive/reference/BeamAdapter/LICENSE.md`](archive/reference/BeamAdapter/LICENSE.md)）。
- CPG 对照参考 [Liu, Onal, Fu (2022)](https://arxiv.org/pdf/2207.04899)；软体蛇耦合仿真参考 [Gasoto et al. (2019)](https://arxiv.org/pdf/1904.02833)。
