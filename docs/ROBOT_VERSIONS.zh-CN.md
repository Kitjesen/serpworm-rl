# 两代机器人版本与轮子物理模型说明

本文档集中标记仓库内两套机器人构型的硬件/动力学差异，以及清理旧版后现存的轮子接触物理模型分层。

## 一、两代机器人硬件与仿真差异总表

| 维度 | V1 五节旧样机 (`v1_5seg`) | V2 六节一体头激光雷达样机 (`v2_6seg_integrated_head`) |
| :--- | :--- | :--- |
| **版本标识与定位** | `v1_5seg`：81 组木板实机数据采集样机、单节台架与共设计基准 | `v2_6seg_integrated_head`（`integrated_head_v2`, 2026-12-04）：PA12 一体头总装、Track B 论文与多地形主线 |
| **体节 / 隔板 / 钢片** | 5 节 / 10 板 / 40 根（标称 `16×0.15 mm` → UTM 标定 `0.22 mm`，弓高 `30.0 mm`，弦长 `101.0 mm` / 木板标定 `114.0 mm`） | 6 节 / 12 板 / 48 根（`20×0.22 mm`，弓高 `23.7 mm`，弦长 `86.0 mm`，节间连杆 `74.5 mm`，节距 `160.5 mm`，外径半径 `72.2 mm`） |
| **驱动自由度** | 14 DoF（10 路绳驱 `independent_10d` 或 5 路配对 `paired_5d` + 4 路偏航） | 17 DoF（12 路独立绳驱 `independent_12d` + 5 路偏航） |
| **被动棘轮构型** | **20 个板下棘轮**（每板左右各 1），半径 **`18.0 mm`**，轮距 `123.52 mm`（`±61.76 mm`），单轮实测 `17.9 g`（早期 `legacy_v5` 为 `9.0 g`） | **12 个跨中棘轮**（每节跨中左右各 1，载荷 50/50 传递至前后板），半径 **`11.5 mm`**，半宽 `9.5 mm`，半轮距 `27.48 mm`，轮底 `-78.23 mm`，单轮 `17.9 g` |
| **前部万向球轮** | **无** | **2 个 CY-15A 万向球轮**（位于头板 `P11` 下方），半径 **`7.9375 mm`**（Ø15.875 mm），球底 `-78.545 mm`，各向同性低摩擦（`μ ≈ 0.015`、`C_rr ≈ 0.005`），双向自由滚动无棘轮单向锁止 |
| **整机质量与重心** | 约 `2.76 kg`（`26.86–27.04 N`，各板 `0.146–0.289 kg`） | 约 `3.75 kg`（`36.76 N`，重尾 `p0=0.48 kg, x=+13.5 mm` + 重头 `p11=0.68 kg, x=-63.9 mm`，含 PA12 头架、Livox MID-360 与 RDK X5） |
| **典型动力学差异** | 尾部较轻且无前万向轮，蛇形起步甩尾幅度更大，以 14 DoF 基准为主 | 重尾锚定 + 头部万向球轮使蛇形起步质心横向摆动相位与 V1 不同；依靠 17 DoF 蛇+蠕协同越障与转向 |
| **资产目录** | `assets/inputs/`、`assets/cad/meshes/longworm2/` | `assets/cad/meshes/integrated_head_v2/` |
| **对应源码模块** | [serpworm.rs](../rust/flexgraph-rs/crates/fg-robots/src/serpworm.rs)、[config.py](../src/serpworm/config.py) | [serpworm_v2.rs](../rust/flexgraph-rs/crates/fg-robots/src/serpworm_v2.rs)、[integrated_head_v2.py](../src/flexgraph/engine/integrated_head_v2.py)、[thesis_v2/spec.py](../src/serpworm/thesis_v2/spec.py) |
| **预设名 (`HardwareConfig`)** | `ds3218_default`、`bench_exp128_calibrated`、`v5_realistic`、`v9_needle_clutch`、`v5_wood_calibrated`、`legacy_v5` | `v2_wood_calibrated`（以及 `integrated_head_v2._make_v2_hardware`） |

代码内可通过 `HardwareConfig.robot_version`（`'v1_5seg'` 或 `'v2_6seg_integrated_head'`）与 `serpworm.config.ROBOT_VERSION_SPECS` 直接区分两代构型。

---

## 二、轮子物理接触模型分层（已清理旧版）

| 状态 | 模型名称 | 用途与实现位置 |
| :--- | :--- | :--- |
| **活跃（主线解析地形 / RL）** | **ARPC** (`arpc_hard` / `arpc_carpet` / `arpc_soft_soil`) | Hunt-Crossley/Bekker 弹塑性车辙 + 滚针离合器拖曳力矩 $T_0$ + 棘轮空程 + Stribeck 椭圆各向异性 + 枢轴阻力矩 + 隐式 Contact-Schur 切线；实现见 [wheel_stiction.py](../src/serpworm/physics/wheel_stiction.py)、[fused_physics.cu](../src/serpworm/physics/csrc/fused_physics.cu)、[rom_hyper_v2.cu](../src/serpworm/physics/csrc/rom_hyper_v2.cu)、[arpc.rs](../rust/flexgraph-rs/crates/fg-contact/src/arpc.rs) |
| **活跃（3D 连续介质地形）** | **3D 圆形轮胎/OBB + 三向各向异性摩擦** | `V2_TERRAIN_ANISO_MU (mu_fwd, mu_bwd, mu_lat)`，直接与 MPM 沙/土/泥、DEM 碎石、Cosserat 草叶双向动量耦合；见 [integrated_head_v2.py](../src/flexgraph/engine/integrated_head_v2.py)、[v2_coupling.cu](../rust/flexgraph-rs/crates/fg-solver/kernels/v2_coupling.cu) |
| **活跃（Newton v5 引擎）** | **Kamino 非对称摩擦锥** | 刚体 `Cylinder` 轮（`mu_fwd / mu_bwd / mu_lat`）+ 头部各向同性 `Sphere` 万向球轮（不显式积分轮自转）；见 [newton_serpworm_v2.rs](../rust/flexgraph-rs/crates/fg-solver/src/newton_serpworm_v2.rs) |
| **仅限消融对照（已标记弃用）** | `contact_model='kelvin'` / `NormalContactModel::KelvinVoigt` | 显式线性法向弹簧阻尼基线，仅保留供论文与回归单测对比 ARPC 消除触地力尖峰；不用于新训练与主线仿真 |
| **已移除** | `old_contact` / `legacy_rolling` / `legacy_wheel_contact` | 早期未耦合零速静摩擦的 v1 显式滚阻旧轮，已从 Python 与 Rust 源码删除 |
