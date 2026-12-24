# `scripts/` 目录索引

按职责分层管理：顶层保留训练、评测、标定、基准与渲染入口，演示与论文出图分别位于 `demos/` 与 `paper/` 子目录。

## 1. Track B（6 节 `integrated_head_v2`）与实机木板标定

| 脚本 | 职责 |
| :--- | :--- |
| `calibrate_v2_wood_sim2real.py` | 6 节 `integrated_head_v2` 木板 Real-to-Sim 标定入口 |
| `calibrate_real5seg_sim2real_v5_dynamics.py` | 5 节真机动力学 v5 Real-to-Sim 标定与验证入口 |
| `record_v2_wood_sim2real_video.py` / `record_v5_wood_sim2real_video.py` | 6 节与 5 节木板 Real-to-Sim 对比视频渲染 |
| `bench_v2_track_b_backends.py` | 6 节 `rom_hyper` 与 `fused_cuda` 吞吐及一致性基准 |
| `thesis_step1_audit.py` | 论文阶段审计脚本 |

## 2. SerpWorm 主线训练、评测与部署

| 脚本 | 职责 |
| :--- | :--- |
| `train_autonomous.py` / `eval_autonomous.py` | 纯本体自主多管道/多地形训练与确定性评测 |
| `eval_tracking_sweep.py` | 多速度、转向与阶跃指令跟踪扫频评测 |
| `bench_flexwm_1s.py` / `plot_flexwm_1s_eval.py` | FlexWM 1.0 s 预测基准、CPU 延迟测试与诊断出图 |
| `train_unified.py` / `eval_unified.py` | 三模态统一训练与确定性评测 |
| `train_ppo.py` / `evaluate.py` / `pretrain_actor.py` / `run_pipeline.py` | 单模式 PPO 训练、行为克隆预热与流水线入口 |
| `export_deploy_policy.py` / `run_hil_dryrun.py` | 导出冻结 TorchScript (`.ts`) 部署包与 HIL 干跑校验 |
| `export_integrated_mission_assets.py` / `export_realistic_thesis_suite.py` / `export_thesis_path_assets.py` | 综合任务、写实场景与路径跟踪导出工具 |

## 3. 多机器人 RL 与 MuJoCo Sim2Sim

- **训练**：`train_flexgraph.py`、`train_allegro_inhand.py`、`train_franka_grasp.py`、`train_franka_vision_rl.py`、`train_g1_fast.py`、`train_go2_fast.py`、`train_go2_stairs_bvh.py`、`train_go2_terrain_curriculum.py`
- **跨引擎评测**：`eval_franka_sim2sim_mujoco.py`、`eval_g1_sim2sim_mujoco.py`、`eval_go2_sim2sim_mujoco.py`、`eval_go2_stairs_sim2sim_mujoco.py`

## 4. 多地形物理、共设计与渲染

- **物理验证与共设计**：`prove_4terrain_terramechanics.py`、`run_serpworm_codesign.py`、`diagnose_mpm_cliff.py`、`plot_rl_terrain_adaptation.py`
- **视频与渲染**：`record_4terrain_interaction.py`、`record_codesign_videos.py`、`record_multiterrain_rl_video.py`、`record_serpworm_deformable_videos.py`、`record_terrain_physics_validation_videos.py`、`record_terramechanics_videos.py`、`render_mujoco.py`、`render_topology_3d.py`

## 5. 基准、台架标定、CAD 导入与诊断

- **性能与对标**：`benchmark_cuda_kernel.py`、`benchmark_gpu_migration.py`、`bench_cross_engine_terrain_vv.py`、`bench_gl_pbr_speedup.py`、`bench_route_a_arena.py`、`bench_rust_gpu_speedup.py`、`bench_shac_vs_ppo.py`、`bench_v2_online_dynamics_update.py`
- **台架标定与 CAD**：`bench_dual_laser.py`、`bench_utm_compression.py`、`export_integrated_head_cad.py`、`import_pa12_head_20261204.py`
- **诊断与回归**：`audit_saved_wave.py`、`audit_wheel_geometry.py`、`probe_fixed_waves.py`、`probe_policy_distribution.py`、`validate_local.py`

## 6. 演示脚本 (`scripts/demos/`)

- `demo_capstan_1seg_formal.py` / `demo_capstan_1seg_pipe.py`
- `demo_contact_comparison.py` / `demo_pipe_showcase.py` / `demo_flexgraph_summary.py`
- `render_bench_126_128_real_vs_sim.py` / `render_training_arena_3d.py` / `render_v8_new_scenes_preview.py`

## 7. 论文图表 (`scripts/paper/`)

- `analyze_phase_diagram_cot.py` / `bench_physics_engines_comparison.py` / `build_academic_ppt.py` / `generate_nc_arch_figure.py` / `generate_paper_figures.py`

> 可选环境变量：`SERPWORM_ARTIFACT_DIR`（图片/视频输出目录，默认 `runs/artifacts` 或 `runs/test_artifacts`）、`SERPWORM_CAD_PROBE_DIR`、`SERPWORM_PA12_STEP`、`MUJOCO_STUDIO_VIDEO_SCRIPTS`。
