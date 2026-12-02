# FlexGraph-RS v2 (`rust/flexgraph-rs/`)

纯 Rust FP64 8-Crate 刚柔耦合与连续体物理引擎，通过 36 个 C-ABI 符号（`fg-ffi`）向 Python [`src/flexgraph_rs/`](../../src/flexgraph_rs/) 与 [`src/flexgraph/rust_backend.py`](../../src/flexgraph/rust_backend.py) 提供零拷贝批量仿真后端。

## Crate 结构

| Crate | 职责 |
| :--- | :--- |
| `fg-math` | FP64 李群 $SO(3)/SE(3)$、空间代数、3D 协同旋转欧拉-伯努利梁与 DER / Cosserat 杆矩阵 |
| `fg-ir` | 声明式 `RigidFlexGraph` 图 IR 与稀疏消元树分析 |
| `fg-sdf` | BVH / CSG、变截面 3D 样条管腔、高度场与体素 SDF |
| `fg-contact` | C-IPC、Tight-Inclusion CCD、Compliance LCP + Clarabel SOCP 与 ARPC 各向异性面接触 |
| `fg-robots` | 内置多形态机器人构型生成器与 ROS URDF / MJCF 导入 |
| `fg-solver` | 并行 6×6 Block-Thomas、树型/$LDL^\top$、`faer` 稀疏求解器与 IFT 伴随可微 |
| `fg-ffi` | 36 个 v2 C-ABI 符号与 Rayon 并行批量环境池 |
| `fg-bench` | 精度一致性与多线程吞吐基准 |

## 编译与测试

```bash
# 编译发布版动态库 (供 Python fg_ffi 自动加载)
cargo build --release --manifest-path rust/flexgraph-rs/Cargo.toml -p fg-ffi

# 运行全工作空间测试
cargo test --workspace --manifest-path rust/flexgraph-rs/Cargo.toml

# 运行 Python FFI 与精度等价测试
pytest -q tests/test_flexgraph_rs.py
```

理论与架构细节见 [`docs/paper/FLEXGRAPH_RS_THEORY_AND_DESIGN.md`](../../docs/paper/FLEXGRAPH_RS_THEORY_AND_DESIGN.md)。
