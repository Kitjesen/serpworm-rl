# SerpWorm-RL

刚柔耦合五体节钢片蠕动机器人的 GPU 物理仿真、世界模型强化学习与真机部署框架。

## 主要功能

- **刚柔耦合仿真**：提供高精度协同旋转梁 CUDA 求解器（`fused_cuda`）、6-DOF 钢带降阶加速核（`rom_cuda`）以及可选纯 Rust 物理后端。
- **强化学习控制**：支持纯本体闭环运动、世界模型前瞻预测（FlexWM）、精确 $\mathbb{Z}_2$ 左右对称增强，以及开阔地与多类管道的预设路径跟踪。
- **评测与部署**：内置多地形/管网与扰动评测套件，支持一键导出 TorchScript 模型与 HIL 硬件在环部署。

## 安装

需要 Python ≥ 3.10、PyTorch ≥ 2.8（GPU 训练需配置 CUDA `nvcc` 与 `ninja`）。

```bash
git clone https://github.com/Kitjesen/serpworm-rl.git
cd serpworm-rl
python -m pip install -e ".[dev,viz]"

# 可选：启用 CUDA JIT 编译与 MuJoCo 可视化渲染
python -m pip install ninja mujoco pillow
```

## 快速开始

```bash
# 运行核心测试
pytest -q tests/test_package_smoke.py tests/test_contact_model.py tests/test_world_model.py tests/test_path_tracker.py

# 启动 GPU 并行训练
python scripts/train_autonomous.py \
  --out runs/serpworm_train \
  --hardware-preset v9_needle_clutch --arch flexwm --diverse-v8 --include-q-err \
  --envs 4096 --horizon 48 --rollouts 350 --plate-solver rom_cuda --symmetry-aug --amp

# 运行路径跟踪与综合场景评测
python -m serpworm.rl.eval_path_tracking --ckpt runs/serpworm_train/latest.pt --out runs/eval/path_tracking
python -m serpworm.rl.eval_integrated_mission --ckpt runs/serpworm_train/latest.pt --out runs/eval/integrated_mission

# 导出部署模型
python scripts/export_deploy_policy.py --checkpoint runs/serpworm_train/latest.pt --out-dir runs/serpworm_train/deploy
```

## 目录结构

```text
serpworm-rl/
├── src/          # 核心仿真、控制、强化学习与部署源码
├── scripts/      # 训练、评测、导出与可视化入口脚本
├── tests/        # 单元测试与数值一致性验证
├── assets/       # 机器人拓扑参数与 CAD/URDF 模型
├── rust/         # 可选 Rust 刚柔物理求解器
└── docs/         # 设计文档与实验记录
```

更多说明见 [文档目录](docs/README.md) 与 [脚本说明](scripts/README.md)。

## 致谢

3D 协同旋转梁实现参考 [SOFA BeamAdapter](https://github.com/sofa-framework/BeamAdapter)（LGPL-2.1 见 [`archive/reference/BeamAdapter/LICENSE.md`](archive/reference/BeamAdapter/LICENSE.md)）；CPG 与软体蛇建模参考 [Liu et al. (2022)](https://arxiv.org/pdf/2207.04899) 与 [Gasoto et al. (2019)](https://arxiv.org/pdf/1904.02833)。
