# 五体节 CAD 装配与历史 SOFA 参考 (`assets/cad/single_segment/`)

本目录保留从早期 SOFA 参考会话同步的五体节 CAD 装配几何定义、静态审计数据及只读参考环境脚本；当前主线 GPU 物理仿真请使用 [`src/serpworm/physics/gpu_core.py`](../../../src/serpworm/physics/gpu_core.py) 与 [`assets/inputs/`](../../inputs/)。

## 目录文件

| 文件 | 说明 |
| :--- | :--- |
| [`cad_assembly.py`](cad_assembly.py) | 五体节隔板、钢片夹持孔、绳索锚点与下置轮架几何装配定义 |
| [`cad_assembly.json`](cad_assembly.json) | 导出的 CAD 装配参数与刚体相对变换快照 |
| [`cad_assembly_static_audit.json`](cad_assembly_static_audit.json) | 静态装配干涉与孔位几何审计结果 |
| [`cad_assembly_validation.json`](cad_assembly_validation.json) | 隔板间距与连接位置校验记录 |
| [`sofa_worm_env.py`](sofa_worm_env.py) | 历史 SOFA + BeamAdapter 耦合刚体/梁离线参考环境 |

## 历史 SOFA 参考模型配置摘要

| 项目 | 配置 |
| :--- | :--- |
| 体节／隔板 | 5／10 |
| 钢片 | 每体节 8 片，总计 40 片（宽 16 mm、厚 0.15 mm、$E = 200\text{ GPa}$） |
| 离散 | 历史 SOFA 快照默认每片 8 个梁单元（9 节点）；当前主线 GPU 默认 16 单元 |
| 绳索 | 每体节 4 条只承拉弹性绳 |
| 驱动 | 10 路体节收绳 + 4 路节间偏航 |

更多 CAD / URDF 网格说明见上级目录 [`assets/cad/README.zh-CN.md`](../README.zh-CN.md)。
