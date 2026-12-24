# 文档索引 (`docs/`)

本目录分为**当前论文与架构技术文档 (`docs/paper/`)**与**早期 v1–v5 研发演进归档 (`docs/*.zh-CN.md`)**两部分。

## 1. 核心技术与论文文档 (`docs/paper/`)

| 文档 | 内容 |
| :--- | :--- |
| [ROBOT_VERSIONS.zh-CN.md](ROBOT_VERSIONS.zh-CN.md) | V1（5 节 14 DoF 旧样机）与 V2（6 节 17 DoF 一体头）差异总表及轮子接触模型分层 |
| [RUST_MIGRATION_ROADMAP.zh-CN.md](RUST_MIGRATION_ROADMAP.zh-CN.md) | 全量零 Python Rust 迁移基线与四波次路线图 |
| [BENCHMARK_TABLES.md](paper/BENCHMARK_TABLES.md) | 已验证的物理标定、吞吐、跟踪与 5 轴域随机化基准表（Markdown + LaTeX） |
| [FLEXGRAPH_RS_THEORY_AND_DESIGN.md](paper/FLEXGRAPH_RS_THEORY_AND_DESIGN.md) | FlexGraph-RS v2 理论基础、DER/协同旋转梁与求解器架构设计 |
| [GENERIC_RIGIDFLEX_ARCHITECTURE_RFC.md](paper/GENERIC_RIGIDFLEX_ARCHITECTURE_RFC.md) | 通用刚柔耦合多形态框架架构 RFC |
| [METHODOLOGY_AND_RELATED_WORK.md](paper/METHODOLOGY_AND_RELATED_WORK.md) | 物理建模、纯本体 RL 方法论与相关工作综述 |
| [LITERATURE_INSIGHTS_AND_ROADMAP.md](paper/LITERATURE_INSIGHTS_AND_ROADMAP.md) | 文献调研洞察、差距分析与技术演进路线图 |
| [GITHUB_ECOSYSTEM_INTEGRATION.md](paper/GITHUB_ECOSYSTEM_INTEGRATION.md) | 开源仿真与优化生态集成审计 |

## 2. 早期 v1–v5 阶段设计记录（历史归档）

以下文档记录了 2026 年 10 月从 SOFA 迁移至独立 GPU 物理核心与 v1–v5 早期控制的演进过程，仅作历史溯源；当前 `v0.9.1` 实现请以根目录 [README.md](../README.md) 与 `src/serpworm/` 源码为准。

| 文档 | 主题 |
| :--- | :--- |
| [ARCHITECTURE.zh-CN.md](ARCHITECTURE.zh-CN.md) | 早期物理、控制与学习架构边界（v1–v3 迁移期） |
| [GPU_MIGRATION.zh-CN.md](GPU_MIGRATION.zh-CN.md) | 从 SOFA 迁移至独立 PyTorch/CUDA 仿真器的边界与验证 |
| [STEEL_DYNAMICS_ACCELERATION_REVIEW.zh-CN.md](STEEL_DYNAMICS_ACCELERATION_REVIEW.zh-CN.md) | 预弯钢片动力学与 Schur 块求解加速调研及取舍 |
| [REWARD_ABLATION.zh-CN.md](REWARD_ABLATION.zh-CN.md) | 早期速度跟踪与奖励函数消融实验记录 |
| [WAVE_GATE_V5.zh-CN.md](WAVE_GATE_V5.zh-CN.md) | v5 大幅固定波门控与直接 PPO 设计记录 |
