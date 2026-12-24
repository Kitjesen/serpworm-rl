//! `fg-cli`: Standalone Zero-Python FlexGraph Pure-Rust CLI.
//!
//! Subcommands:
//! - `fg-cli info [--json]`
//! - `fg-cli bench [--mode go2|unified|compound|all] [--batch N] [--steps S] [--json]`
//! - `fg-cli nvrtc-check [--n N] [--json]`
//! - `fg-cli wave-check [--fp64] [--json]`
//! - `fg-cli wave-bench [--mode terramech|vbd|dfsph|cosserat|muscle|ccd|all] [--iters N] [--json]`
//! - `fg-cli deploy-bench --model <path.swb> [--iters N] [--warmup N] [--json]`
//! - `fg-cli parity-v2 [--steps N] [--ground-contact] [--assets-dir <dir>] [--json]`
//! - `fg-cli v2-sim --terrain <sand|soil|mud|gravel|grass|all> [--duration S] [--fps F] [--policy <path.swb>] [--assets-dir <dir>] [--out-dir <dir>] [--save-traj] [--json]`
//! - `fg-cli load-scene <path> [--json]`
//! - `fg-cli core-check [--json]`
//! - `fg-cli core-bench [--iters N] [--json]`
//! - `fg-cli newton-check [--fp64] [--json]`
//! - `fg-cli newton-bench [--iters N] [--json]`
//! - `fg-cli newton-v2-check [--terrain sand|soil|mud|snow|rigid|ramp|all] [--steps N] [--json]`
//! - `fg-cli newton-sysid-check [--json]`
//! - `fg-cli newton-v3-check [--json]`
//! - `fg-cli newton-gpu-bench [--n-particles N] [--n-cables N] [--iters N] [--fp64|--fp32] [--json]`
//! - `fg-cli newton-gpu-full-bench [--n-worlds N] [--n-particles N] [--n-cables N] [--iters N] [--fp64|--fp32] [--json]`
//! - `fg-cli newton-v4-check [--n-particles N] [--n-cables N] [--iters N] [--fp64|--fp32] [--json]`
//! - `fg-cli rl-check [--gpu] [--json]`
//! - `fg-cli rl-train --env toy|go2|v2_6seg --arch mlp|estnet --envs N --horizon H --rollouts R --out <path.swb> [--seed S] [--json]`

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::ptr;
use std::sync::Arc;
use std::time::Instant;

use fg_contact::{
    decompose_mesh_into_convex_parts, detect_manifolds_batch, segment_segment_distance,
    solve_ccd_batch, CcdToiQuery, CollisionFilter, CollisionGroupMask, CollisionPipeline,
    ContactsBuffer, MeshDecompConfig, NpQueryPair, NpShape, PipelineCollider, PipelineMaterial,
    PipelineSdfCollider, PipelineSdfSpec,
};
use fg_math::{Mat3, Quat, Se3, Vec3};
use fg_rl::{
    run_rl_selftest, train_estnet_ppo, train_mlp_ppo, v2_71d_mirror_tables, write_estnet_swb,
    write_mlp_swb, Activation, EstNetActorCritic, EstNetSwbExportConfig, Go2VecRlEnv,
    MlpActorCritic, MlpSwbExportConfig, NewtonV2VecRlEnv, PpoConfig, PpoTrainReport,
    SwbWriteStats, TargetReachVecEnv, VecRlEnv,
};
use fg_robots::{
    gltf_to_rigid_flex_graph, load_gltf_file, load_graph_from_path, load_usda_file,
    usda_to_rigid_flex_graph, GltfGraphOptions, SerpWormV2Topology, UsdaGraphOptions,
    V2_NUM_PLATES, V2_NUM_SEGMENTS,
};
use fg_solver::{
    build_go2_tree_rs, compile_articulation_topology, compute_newton_trajectory_grad,
    compute_rnea, eval_mpm_stress_return, eval_visuotactile_pad_mesh, identify_torque_dynamics,
    kamino_active_set_ift_grad, lame_from_e_nu, make_box_mesh, make_straight_rod, make_vec6,
    muscle_fl, muscle_fp, muscle_fv, probe_nvrtc_cuda, rollout_newton, run_newton_gpu_benchmark,
    run_serpworm_v2_hetero_batch, sample_lidar_heightmap_batch, vec6_lin_ang, ArticulationTreeRs,
    CompoundShapeRs, CosseratRodConfig, CosseratRodSolverRs, CoupledMultiSolver,
    DeformableTerrainConfig, DeformableTerrainRs, DfsphConfig, DfsphFluidSolverRs,
    DfsphParticleState, DynamicRigidBodyRs, ElectroMechActuatorCfg, ElectroMechModel,
    ElectroMechState, FeatherstoneBatchPool, FeatherstoneConfig, FeatherstoneSolver,
    GraphTopologyInput, ImplicitMpmConfig, ImplicitMpmSolverRs, KaminoConfig, KaminoSolverRs,
    LidarHeightmapCfg, MpmMaterialCfg, MuscleActuatorCfg, MuscleActuatorModel, NewtonBodySpec,
    NewtonCableSpec, NewtonControl, NewtonDiffParam, NewtonJointKind, NewtonJointSpec,
    NewtonModel, NewtonModelBuilder, NewtonMpmCloudSpec, NewtonSerpWormV2Config,
    NewtonSerpWormV2Rig, NewtonSolverSpec, NewtonState, NewtonSysIdConfig, NewtonSysIdOptimizer,
    NewtonTrajectoryLoss, NewtonV2StepTelemetry, NewtonV2TerrainPreset, NvrtcCudaRuntime,
    PhysicsSolver, RigidBuoyantBody, RigidShapeRs, RustCcdGpu, RustCosseratRodGpu,
    RustDeformableTerrainGpu, RustFusedGpuCore, RustImplicitMpmGpu, RustV2CoupledEngine,
    RustVbdCableGpu, RustVbdTetGpu, SceneColliderFilterRs, SceneMaterialRs, SceneModelRs,
    SimStateRs, TactileMotion, TerramechContactBody, TopoActuatorInput, TopoBodyInput,
    TopoJointInput, TorqueSysIdConfig, TorqueTrajectorySample, TriMeshBvh, UnifiedCpuBatchWorldRs,
    UnifiedCpuWorldRs, UnifiedWorldConfigRs, V2CommandSource, V2PolicySource, V2RenderConfig,
    V2TerrainConfig, V2TerrainKind, V2TerrainSummary, VbdCableConfig, VbdTetConfig, VbdTetMesh,
    VbdTetSolverRs, VbdUnifiedSolverRs, VisuotactileCfg, TERRAMECH_PRESETS,
};
use fg_solver::newton_diff::{kamino_active_set_adjoint_vjp, NewtonSeriesLoss};
use fg_solver::newton_gpu_coupled::run_newton_gpu_full_benchmark;
use serde::Serialize;
use serpworm_deploy_rs::{
    simd_backend_name, MlpRuntime, ModelType, SerpWormRuntime, SwbArchive, V2PolicyController,
};

fn usage() -> ! {
    eprintln!(
        "fg-cli — Standalone Zero-Python FlexGraph Rust Runtime & Benchmark CLI\n\
         \n\
         USAGE:\n\
           fg-cli info         [--json]\n\
           fg-cli bench        [--mode go2|unified|compound|all] [--batch N] [--steps S] [--json]\n\
           fg-cli nvrtc-check  [--n N] [--json]\n\
           fg-cli wave-check   [--fp64] [--json]\n\
           fg-cli wave-bench   [--mode terramech|vbd|dfsph|cosserat|muscle|ccd|all] [--iters N] [--json]\n\
           fg-cli deploy-bench [--model] <path.swb> [--iters N] [--warmup N] [--json]\n\
           fg-cli parity-v2    [--steps N] [--ground-contact] [--assets-dir <dir>] [--json]\n\
           fg-cli v2-sim       --terrain <sand|soil|mud|gravel|grass|all> [--duration 5.0] [--fps 30] [--policy <path.swb>] [--cmd vx,wz] [--path scurve|straight|uturn|circle|figure8|z_path] [--assets-dir <dir>] [--out-dir <dir>] [--save-traj] [--render-mp4] [--render-keyframes] [--render-width 1280] [--render-height 720] [--json]\n\
           fg-cli load-scene   <path> [--json]\n\
           fg-cli core-check   [--json]\n\
           fg-cli core-bench   [--iters N] [--json]\n\
           fg-cli newton-check [--fp64] [--json]\n\
           fg-cli newton-bench [--iters N] [--json]\n\
           fg-cli newton-v2-check [--terrain sand|soil|mud|snow|rigid|ramp|all] [--steps N] [--json]\n\
           fg-cli newton-sysid-check [--json]\n\
           fg-cli newton-v3-check [--json]\n\
           fg-cli newton-gpu-bench [--n-particles N] [--n-cables N] [--iters N] [--fp64|--fp32] [--json]\n\
           fg-cli newton-gpu-full-bench [--n-worlds N] [--n-particles N] [--n-cables N] [--iters N] [--fp64|--fp32] [--json]\n\
           fg-cli newton-v4-check [--n-particles N] [--n-cables N] [--iters N] [--fp64|--fp32] [--json]\n\
           fg-cli rl-check     [--gpu] [--json]\n\
           fg-cli rl-train     --env toy|go2|v2_6seg --arch mlp|estnet --envs N --horizon H --rollouts R --out <path.swb> [--seed S] [--json]\n"
    );
    process::exit(2);
}

#[derive(Serialize)]
struct InfoReport {
    crate_version: String,
    os: String,
    arch: String,
    rayon_threads: usize,
    deploy_simd: String,
    zero_python: bool,
    features: Vec<String>,
    nvrtc_cuda_available: bool,
    gpu_name: Option<String>,
    gpu_arch_sm: Option<String>,
    nvrtc_version: Option<String>,
    nvrtc_error: Option<String>,
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let json_out = args.iter().any(|a| a == "--json");
    let probe = probe_nvrtc_cuda(&[]);
    let (avail, gpu_name, arch_sm, nv_ver, nv_err) = match probe {
        Ok(info) => (
            true,
            Some(info.device_name),
            Some(info.arch_sm),
            Some(format!("{}.{}", info.nvrtc_major, info.nvrtc_minor)),
            None,
        ),
        Err(e) => (false, None, None, None, Some(e)),
    };
    let report = InfoReport {
        crate_version: env!("CARGO_PKG_VERSION").to_string(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        rayon_threads: rayon::current_num_threads(),
        deploy_simd: simd_backend_name().to_string(),
        zero_python: true,
        features: vec![
            "FeatherstoneSolverG (FP64/FP32, sparse L^T D L)".into(),
            "UnifiedCpuWorldRs (Robot + Free Rigids + CompoundShapeRs + condim=4/6 + WarmStart + SplitImpulse + Rayon)".into(),
            "NvrtcCudaRuntime (Zero-nvcc dynamic nvcuda/nvrtc CUBIN compile + SHA-256 cache)".into(),
            "serpworm-deploy-rs (Zero-dep SWB1 AVX2+FMA inference + UDP HIL bridge)".into(),
        ],
        nvrtc_cuda_available: avail,
        gpu_name,
        gpu_arch_sm: arch_sm,
        nvrtc_version: nv_ver,
        nvrtc_error: nv_err,
    };

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "fg-cli v{} | os={}/{} | rayon_threads={} | simd={} | zero_python=true",
            report.crate_version, report.os, report.arch, report.rayon_threads, report.deploy_simd
        );
        if report.nvrtc_cuda_available {
            println!(
                "  GPU/NVRTC: {} ({}), NVRTC {}",
                report.gpu_name.as_deref().unwrap_or("?"),
                report.gpu_arch_sm.as_deref().unwrap_or("?"),
                report.nvrtc_version.as_deref().unwrap_or("?"),
            );
        } else {
            println!(
                "  GPU/NVRTC: unavailable ({})",
                report.nvrtc_error.as_deref().unwrap_or("none")
            );
        }
    }
    Ok(())
}

#[derive(Serialize)]
struct BenchEntry {
    mode: String,
    batch: usize,
    steps: usize,
    dt_s: f64,
    elapsed_ms: f64,
    env_steps_per_s: f64,
    realtime_factor: f64,
    note: String,
}

fn bench_go2(batch: usize, steps: usize) -> Result<BenchEntry, String> {
    let dt = 0.005;
    let tree = Arc::new(build_go2_tree_rs(25.0, 0.5, 1.0));
    let cfg = FeatherstoneConfig {
        dt,
        condim: 4,
        pgs_iters: 12,
        ..Default::default()
    };
    let proto = FeatherstoneSolver::with_flat_ground(Arc::clone(&tree), cfg.clone())?;
    let mut pool = FeatherstoneBatchPool::new(tree, Arc::clone(&proto.world), cfg, batch)?;
    // Warmup
    pool.step_batch_parallel(None, 5)?;
    let t0 = Instant::now();
    pool.step_batch_parallel(None, steps)?;
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let total_steps = (batch * steps) as f64;
    let sps = total_steps / elapsed_s;
    let rtf = sps * dt;
    let z0 = pool.envs[0].q[2];
    Ok(BenchEntry {
        mode: "go2".into(),
        batch,
        steps,
        dt_s: dt,
        elapsed_ms: elapsed_s * 1e3,
        env_steps_per_s: sps,
        realtime_factor: rtf,
        note: format!("Go2 18-DoF FeatherstoneBatchPool, env0 z={z0:.3}m"),
    })
}

fn bench_unified(batch: usize, steps: usize) -> Result<BenchEntry, String> {
    let dt = 0.004;
    let mut tmpl = UnifiedCpuWorldRs::new(UnifiedWorldConfigRs {
        dt,
        condim: 4,
        pgs_iters: 14,
        split_impulse: true,
        warm_start_factor: 0.8,
        ..Default::default()
    })
    .with_robot(build_go2_tree_rs(25.0, 0.5, 1.0), None)?;
    tmpl.add_body(DynamicRigidBodyRs::new(
        "box_crate",
        RigidShapeRs::Box {
            half_extents: [0.06, 0.06, 0.06],
        },
        0.5,
        [0.45, 0.0, 0.12],
        [0.0, 0.0, 0.0, 1.0],
        false,
    ));
    tmpl.add_body(DynamicRigidBodyRs::new(
        "l_bracket",
        RigidShapeRs::Compound(CompoundShapeRs::l_bracket(0.10, 0.02, 0.04)),
        0.35,
        [0.75, 0.15, 0.06],
        [0.0, 0.0, 0.0, 1.0],
        false,
    ));

    let mut pool = UnifiedCpuBatchWorldRs::from_template(&tmpl, batch);
    pool.step_all(None, 5)?;
    let t0 = Instant::now();
    let diags = pool.step_all(None, steps)?;
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let total_steps = (batch * steps) as f64;
    let sps = total_steps / elapsed_s;
    let max_pen_mm = diags
        .iter()
        .map(|d| d.max_penetration_m * 1e3)
        .fold(0.0_f64, f64::max);
    Ok(BenchEntry {
        mode: "unified".into(),
        batch,
        steps,
        dt_s: dt,
        elapsed_ms: elapsed_s * 1e3,
        env_steps_per_s: sps,
        realtime_factor: sps * dt,
        note: format!("Go2 + Box + L-Bracket Compound (condim=4, split-impulse), max_pen={max_pen_mm:.2}mm"),
    })
}

fn bench_compound(batch: usize, steps: usize) -> Result<BenchEntry, String> {
    let dt = 0.002;
    let mut tmpl = UnifiedCpuWorldRs::new(UnifiedWorldConfigRs {
        dt,
        condim: 6,
        pgs_iters: 20,
        split_impulse: true,
        warm_start_factor: 0.8,
        ..Default::default()
    });
    tmpl.add_body(DynamicRigidBodyRs::new(
        "hollow_cup",
        RigidShapeRs::Compound(CompoundShapeRs::hollow_cup(0.065, 0.10, 0.012, 8)),
        0.35,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        false,
    ));
    let ball_id = tmpl.add_body(DynamicRigidBodyRs::new(
        "cavity_ball",
        RigidShapeRs::Sphere { radius: 0.020 },
        0.05,
        [0.004, -0.003, 0.11],
        [0.0, 0.0, 0.0, 1.0],
        false,
    ));

    let mut pool = UnifiedCpuBatchWorldRs::from_template(&tmpl, batch);
    let t0 = Instant::now();
    pool.step_all(None, steps)?;
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let total_steps = (batch * steps) as f64;
    let sps = total_steps / elapsed_s;
    let bz = pool.worlds[0].bodies[ball_id].pos[2];
    Ok(BenchEntry {
        mode: "compound".into(),
        batch,
        steps,
        dt_s: dt,
        elapsed_ms: elapsed_s * 1e3,
        env_steps_per_s: sps,
        realtime_factor: sps * dt,
        note: format!("Hollow-Cup Compound + Cavity Ball (condim=6), ball_z={bz:.4}m"),
    })
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut mode = "all".to_string();
    let mut batch: usize = 32;
    let mut steps: usize = 100;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                mode = args.get(i).ok_or("missing --mode value")?.clone();
            }
            "--batch" => {
                i += 1;
                batch = args
                    .get(i)
                    .ok_or("missing --batch value")?
                    .parse()
                    .map_err(|_| "invalid --batch")?;
            }
            "--steps" => {
                i += 1;
                steps = args
                    .get(i)
                    .ok_or("missing --steps value")?
                    .parse()
                    .map_err(|_| "invalid --steps")?;
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    let mut entries = Vec::new();
    match mode.as_str() {
        "go2" => entries.push(bench_go2(batch, steps)?),
        "unified" => entries.push(bench_unified(batch, steps)?),
        "compound" => entries.push(bench_compound(batch, steps)?),
        "all" => {
            entries.push(bench_go2(batch, steps)?);
            entries.push(bench_unified(batch, steps)?);
            entries.push(bench_compound(batch, steps)?);
        }
        other => return Err(format!("unknown --mode '{other}' (expected go2|unified|compound|all)")),
    }

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&entries).map_err(|e| e.to_string())?
        );
    } else {
        for e in &entries {
            println!(
                "fg-cli bench [{}] B={} steps={} | {:.1} ms | {:.0} env-steps/s ({:.1}x RTF) | {}",
                e.mode, e.batch, e.steps, e.elapsed_ms, e.env_steps_per_s, e.realtime_factor, e.note
            );
        }
    }
    Ok(())
}

fn cmd_nvrtc_check(args: &[String]) -> Result<(), String> {
    let mut n: usize = 16384;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--n" => {
                i += 1;
                n = args
                    .get(i)
                    .ok_or("missing --n value")?
                    .parse()
                    .map_err(|_| "invalid --n")?;
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    let rt = NvrtcCudaRuntime::init(0, &[])?;
    let report = rt.run_saxpy_selftest(n, None)?;
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "fg-cli nvrtc-check | GPU={} ({}) | NVRTC {}.{} | cubin={} ({} B) | cold={:.2}ms cached={:.3}ms exec={:.3}ms | max_err={:.2e}",
            report.device.device_name,
            report.device.arch_sm,
            report.device.nvrtc_major,
            report.device.nvrtc_minor,
            report.is_cubin,
            report.binary_bytes,
            report.cold_compile_ms,
            report.cached_compile_ms,
            report.kernel_exec_ms,
            report.max_abs_err
        );
    }
    Ok(())
}

#[derive(Serialize)]
struct DeployBenchReport {
    model_type: String,
    robot_name: String,
    obs_dim: usize,
    act_dim: usize,
    params: usize,
    file_bytes: usize,
    simd: String,
    iters: usize,
    min_us: f64,
    mean_us: f64,
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
    p99_9_us: f64,
    max_us: f64,
    p50_hz: f64,
}

fn cmd_deploy_bench(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        usage();
    }
    let mut path_opt: Option<String> = None;
    let mut iters: usize = 5000;
    let mut warmup: usize = 300;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                path_opt = Some(args.get(i).ok_or("missing --model value")?.clone());
            }
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .ok_or("missing --iters value")?
                    .parse()
                    .map_err(|_| "invalid --iters")?;
            }
            "--warmup" => {
                i += 1;
                warmup = args
                    .get(i)
                    .ok_or("missing --warmup value")?
                    .parse()
                    .map_err(|_| "invalid --warmup")?;
            }
            "--json" => json_out = true,
            other if !other.starts_with("--") && path_opt.is_none() => {
                path_opt = Some(other.to_string());
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    let path = path_opt.ok_or("missing --model <path.swb>")?;
    let archive = SwbArchive::from_file(&path)?;

    let report = if archive.meta.model_type == ModelType::MlpActor {
        let mut rt = MlpRuntime::from_archive(archive)?;
        let st = rt.bench_inference(iters, warmup);
        DeployBenchReport {
            model_type: "mlp_actor".into(),
            robot_name: rt.meta.robot_name.clone(),
            obs_dim: rt.model.obs_dim,
            act_dim: rt.model.act_dim,
            params: rt.total_params,
            file_bytes: rt.file_bytes,
            simd: simd_backend_name().into(),
            iters: st.iters,
            min_us: st.min_us,
            mean_us: st.mean_us,
            p50_us: st.p50_us,
            p95_us: st.p95_us,
            p99_us: st.p99_us,
            p99_9_us: st.p99_9_us,
            max_us: st.max_us,
            p50_hz: if st.p50_us > 0.0 { 1e6 / st.p50_us } else { 0.0 },
        }
    } else if archive.meta.action_size == 17 {
        let total_params = archive.total_params();
        let file_bytes = archive.file_bytes;
        let mut ctrl = V2PolicyController::from_archive(archive)?;
        let st = ctrl.bench_inference(iters, warmup);
        DeployBenchReport {
            model_type: ctrl.meta.model_type.as_str().into(),
            robot_name: "integrated_head_v2".into(),
            obs_dim: ctrl.meta.frame_size * ctrl.meta.history_len,
            act_dim: ctrl.meta.action_size,
            params: total_params,
            file_bytes,
            simd: simd_backend_name().into(),
            iters: st.iters,
            min_us: st.min_us,
            mean_us: st.mean_us,
            p50_us: st.p50_us,
            p95_us: st.p95_us,
            p99_us: st.p99_us,
            p99_9_us: st.p99_9_us,
            max_us: st.max_us,
            p50_hz: if st.p50_us > 0.0 { 1e6 / st.p50_us } else { 0.0 },
        }
    } else {
        let mut rt = SerpWormRuntime::from_archive(archive, true, false)?;
        let st = rt.bench_inference(iters, warmup);
        DeployBenchReport {
            model_type: rt.meta.model_type.as_str().into(),
            robot_name: "serpworm".into(),
            obs_dim: rt.meta.frame_size * rt.meta.history_len,
            act_dim: rt.meta.action_size,
            params: rt.total_params,
            file_bytes: rt.file_bytes,
            simd: simd_backend_name().into(),
            iters: st.iters,
            min_us: st.min_us,
            mean_us: st.mean_us,
            p50_us: st.p50_us,
            p95_us: st.p95_us,
            p99_us: st.p99_us,
            p99_9_us: st.p99_9_us,
            max_us: st.max_us,
            p50_hz: if st.p50_us > 0.0 { 1e6 / st.p50_us } else { 0.0 },
        }
    };

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "fg-cli deploy-bench | robot={} ({}D->{}D, {} params, {} B, {}) | p50={:.2}us p95={:.2}us p99={:.2}us p99.9={:.2}us ({:.0} Hz)",
            report.robot_name,
            report.obs_dim,
            report.act_dim,
            report.params,
            report.file_bytes,
            report.simd,
            report.p50_us,
            report.p95_us,
            report.p99_us,
            report.p99_9_us,
            report.p50_hz
        );
    }
    Ok(())
}

#[derive(Serialize)]
struct ParityV2Report {
    steps: usize,
    ground_contact: bool,
    dt_s: f64,
    weight_n: f64,
    plate_masses_sum_kg: f64,
    target_12: Vec<f64>,
    yaw_5: Vec<f64>,
    x: Vec<f64>,
    v: Vec<f64>,
    tension: Vec<f64>,
}

fn auto_resolve_v2_assets(explicit: Option<&str>) -> Option<PathBuf> {
    if let Some(s) = explicit {
        let p = PathBuf::from(s);
        if p.exists() {
            return Some(p);
        }
    }
    for cand in [
        "assets/cad/meshes/integrated_head_v2",
        "serpworm-rl/assets/cad/meshes/integrated_head_v2",
        "../assets/cad/meshes/integrated_head_v2",
        "../../assets/cad/meshes/integrated_head_v2",
    ] {
        let p = PathBuf::from(cand);
        if p.join("parameters.json").is_file() {
            return Some(p);
        }
    }
    None
}

fn cmd_parity_v2(args: &[String]) -> Result<(), String> {
    let mut steps: usize = 20;
    let mut ground_contact = false;
    let mut assets_opt: Option<String> = None;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--steps" => {
                i += 1;
                steps = args
                    .get(i)
                    .ok_or("missing --steps value")?
                    .parse()
                    .map_err(|_| "invalid --steps")?;
            }
            "--ground-contact" => ground_contact = true,
            "--assets-dir" => {
                i += 1;
                assets_opt = Some(
                    args.get(i)
                        .ok_or("missing --assets-dir value")?
                        .to_string(),
                );
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    let rt = Arc::new(NvrtcCudaRuntime::init(0, &[])?);
    let assets_dir = auto_resolve_v2_assets(assets_opt.as_deref());
    let topo = SerpWormV2Topology::load_or_default(assets_dir.as_deref(), 0.0005)
        .map_err(|e| e.to_string())?;
    let plate_masses_sum_kg: f64 = topo.hw.plate_masses.iter().sum();

    let mut core = RustFusedGpuCore::new(Arc::clone(&rt), topo, 1, ground_contact)?;
    let mut target = vec![0.0_f64; V2_NUM_PLATES];
    for s in 0..V2_NUM_SEGMENTS {
        let rad = (90.0 + 35.0 * ((s as f64) * 0.7 + 0.3).sin()).to_radians();
        target[2 * s] = rad;
        target[2 * s + 1] = rad;
    }
    let mut yaw = vec![0.0_f64; V2_NUM_SEGMENTS - 1];
    for (j, y) in yaw.iter_mut().enumerate() {
        *y = 0.18 * ((j as f64) * 0.9 - 0.5).cos();
    }

    unsafe {
        core.upload_targets_async(&target, &yaw, ptr::null_mut())?;
        core.step_captured_on_stream(steps, ptr::null_mut())?;
        rt.synchronize_stream(ptr::null_mut())?;
    }

    let x = core.download_full_x()?;
    let v = core.download_full_v()?;
    let tension = core.download_tension()?;

    let report = ParityV2Report {
        steps,
        ground_contact,
        dt_s: 0.0005,
        weight_n: core.weight_n,
        plate_masses_sum_kg,
        target_12: target,
        yaw_5: yaw,
        x,
        v,
        tension,
    };

    if json_out {
        println!(
            "{}",
            serde_json::to_string(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "fg-cli parity-v2 | steps={} ground_contact={} weight_n={:.12} p0_x={:.12} p11_z={:.12} failed={}",
            steps,
            ground_contact,
            report.weight_n,
            report.x[0],
            report.x[11 * 7 + 2],
            core.is_failed()?
        );
    }
    Ok(())
}

#[derive(Serialize)]
struct V2SimBatchReport {
    total_wall_time_s: f64,
    zero_python: bool,
    policy_path: Option<String>,
    summaries: Vec<V2TerrainSummary>,
}

fn cmd_v2_sim(args: &[String]) -> Result<(), String> {
    let mut terrain_arg = String::from("all");
    let mut duration_s = 5.0_f64;
    let mut fps = 30.0_f64;
    let mut policy_opt: Option<String> = None;
    let mut assets_opt: Option<String> = None;
    let mut out_dir_opt: Option<String> = None;
    let mut cmd_opt: Option<[f64; 3]> = None;
    let mut path_opt: Option<String> = None;
    let mut save_traj = false;
    let mut render_mp4 = false;
    let mut render_keyframes = false;
    let mut render_width: u32 = 1280;
    let mut render_height: u32 = 720;
    let mut json_out = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--terrain" => {
                i += 1;
                terrain_arg = args
                    .get(i)
                    .ok_or("missing --terrain value")?
                    .to_string();
            }
            "--duration" => {
                i += 1;
                duration_s = args
                    .get(i)
                    .ok_or("missing --duration value")?
                    .parse()
                    .map_err(|_| "invalid --duration")?;
            }
            "--fps" => {
                i += 1;
                fps = args
                    .get(i)
                    .ok_or("missing --fps value")?
                    .parse()
                    .map_err(|_| "invalid --fps")?;
            }
            "--policy" => {
                i += 1;
                policy_opt = Some(args.get(i).ok_or("missing --policy value")?.to_string());
            }
            "--cmd" => {
                i += 1;
                let spec = args.get(i).ok_or("missing --cmd value")?;
                let parts: Vec<&str> = spec.split(',').collect();
                if parts.len() < 2 || parts.len() > 3 {
                    return Err("invalid --cmd format (expected vx,wz[,stop])".to_string());
                }
                let vx: f64 = parts[0].trim().parse().map_err(|_| "invalid --cmd vx")?;
                let wz: f64 = parts[1].trim().parse().map_err(|_| "invalid --cmd wz")?;
                let st: f64 = if parts.len() == 3 {
                    parts[2].trim().parse().map_err(|_| "invalid --cmd stop")?
                } else {
                    0.0
                };
                cmd_opt = Some([vx, wz, st]);
            }
            "--path" => {
                i += 1;
                path_opt = Some(args.get(i).ok_or("missing --path value")?.to_string());
            }
            "--assets-dir" => {
                i += 1;
                assets_opt = Some(
                    args.get(i)
                        .ok_or("missing --assets-dir value")?
                        .to_string(),
                );
            }
            "--out-dir" => {
                i += 1;
                out_dir_opt = Some(
                    args.get(i)
                        .ok_or("missing --out-dir value")?
                        .to_string(),
                );
            }
            "--save-traj" => save_traj = true,
            "--render-mp4" => render_mp4 = true,
            "--render-keyframes" => render_keyframes = true,
            "--render-width" => {
                i += 1;
                render_width = args
                    .get(i)
                    .ok_or("missing --render-width value")?
                    .parse()
                    .map_err(|_| "invalid --render-width")?;
            }
            "--render-height" => {
                i += 1;
                render_height = args
                    .get(i)
                    .ok_or("missing --render-height value")?
                    .parse()
                    .map_err(|_| "invalid --render-height")?;
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    let terrains: Vec<V2TerrainKind> = if terrain_arg.trim().eq_ignore_ascii_case("all") {
        vec![
            V2TerrainKind::Sand,
            V2TerrainKind::Soil,
            V2TerrainKind::Mud,
            V2TerrainKind::Gravel,
            V2TerrainKind::Grass,
        ]
    } else {
        let mut out = Vec::new();
        for tok in terrain_arg.split(',') {
            out.push(V2TerrainKind::from_name(tok)?);
        }
        out
    };

    let policy_src = match &policy_opt {
        Some(p) if !p.trim().is_empty() => V2PolicySource::SwbFile(PathBuf::from(p)),
        _ => V2PolicySource::OpenLoop,
    };
    let assets_dir = auto_resolve_v2_assets(assets_opt.as_deref());
    let out_dir = out_dir_opt.map(PathBuf::from);
    if let Some(dir) = &out_dir {
        fs::create_dir_all(dir).map_err(|e| format!("create out-dir: {e}"))?;
    }

    let rt = Arc::new(NvrtcCudaRuntime::init(0, &[])?);
    let t_total = Instant::now();
    let mut summaries = Vec::with_capacity(terrains.len());

    let cmd_source = if let Some(pname) = &path_opt {
        V2CommandSource::PathFollow {
            path_name: pname.clone(),
            amplitude_m: 0.16,
            length_m: 1.60,
            radius_m: 0.55,
        }
    } else if let Some([vx, wz, st]) = cmd_opt {
        V2CommandSource::ConstantCmd {
            vx_cmd: vx,
            wz_cmd: wz,
            stop_flag: st,
        }
    } else {
        V2CommandSource::Default
    };

    for kind in terrains {
        let cfg = V2TerrainConfig::preset(kind);
        let mut engine = RustV2CoupledEngine::new(
            Arc::clone(&rt),
            assets_dir.as_deref(),
            cfg,
            &policy_src,
            duration_s + 0.5,
        )?;
        engine.set_command_source(cmd_source.clone())?;
        let render_cfg = if render_mp4 || render_keyframes {
            let dir = out_dir.clone().unwrap_or_else(|| PathBuf::from("."));
            let stem = match &path_opt {
                Some(pn) => format!("v2_{}_{}", kind.as_str(), pn.trim().to_ascii_lowercase()),
                None => format!("v2_{}", kind.as_str()),
            };
            Some(V2RenderConfig {
                width: render_width,
                height: render_height,
                mp4_path: render_mp4.then(|| dir.join(format!("{stem}.mp4"))),
                keyframe_prefix: render_keyframes.then(|| dir.join(format!("{stem}_kf"))),
                show_hud: true,
                shadow_res: 1024,
            })
        } else {
            None
        };
        let summary = engine.run_episode_with_render(duration_s, fps, save_traj, render_cfg)?;
        if let Some(dir) = &out_dir {
            let sum_path = dir.join(format!("v2_{}_summary.json", kind.as_str()));
            let json_txt = serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?;
            fs::write(&sum_path, json_txt).map_err(|e| e.to_string())?;
            if save_traj {
                let traj_path = dir.join(format!("v2_{}.fgtraj", kind.as_str()));
                engine.export_fgtraj(&traj_path)?;
            }
        }
        if !json_out {
            let path_msg = if let Some(pt) = &summary.path_tracking {
                format!(
                    " | path={} cte={:.2}cm prog={:.1}%",
                    pt.path_name, pt.path_cte_mean_cm, pt.path_progress_pct
                )
            } else {
                String::new()
            };
            println!(
                "[Rust v2-sim] {:6} | dist={:.4}m | up_z={:.4} | fz_err={:.4} | clr=({:.1},{:.1})mm | cot={:.2} | dv_clamp={} | wall={:.2}s | finite={}{}",
                summary.terrain_type,
                summary.forward_distance_m,
                summary.mean_up_z,
                summary.fz_rel_err,
                summary.min_head_clearance_mm,
                summary.min_tail_clearance_mm,
                summary.cot,
                summary.clamp_stats.n_dv_clamped as usize,
                summary.wall_time_s,
                summary.finite,
                path_msg
            );
        }
        summaries.push(summary);
    }

    let total_wall = t_total.elapsed().as_secs_f64();
    let report = V2SimBatchReport {
        total_wall_time_s: total_wall,
        zero_python: true,
        policy_path: policy_opt,
        summaries,
    };

    if let Some(dir) = &out_dir {
        let all_path = dir.join("serpworm_v2_rust_summaries.json");
        let all_txt = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        fs::write(&all_path, all_txt).map_err(|e| e.to_string())?;
    }

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "fg-cli v2-sim finished {} terrains in {:.2}s (zero_python=true)",
            report.summaries.len(),
            total_wall
        );
    }
    Ok(())
}

#[derive(Serialize)]
struct WaveCheckReport {
    zero_python: bool,
    muscle_peak_fl: f64,
    muscle_rest_fv: f64,
    muscle_rest_fp: f64,
    mpm_rest_max_abs: f64,
    terramech_presets: usize,
    terramech_normal_force_n: f64,
    ccd_sphere_plane_toi: f64,
    gpu_fp64: bool,
    gpu_kernels_compiled: bool,
    gpu_compile_ms: f64,
    gpu_error: Option<String>,
}

fn cmd_wave_check(args: &[String]) -> Result<(), String> {
    let json_out = args.iter().any(|a| a == "--json");
    let fp64 = args.iter().any(|a| a == "--fp64");

    // CPU Wave checks
    let fl = muscle_fl(1.0, 0.5, 1.6);
    let fv = muscle_fv(0.0, 1.2);
    let fp = muscle_fp(1.0, 1.6, 1.3);
    let mpm_ev = eval_mpm_stress_return(
        &MpmMaterialCfg::drucker_prager(1e5, 0.3, 30.0, 0.0),
        fg_math::Mat3::IDENTITY,
        fg_math::Mat3::ZERO,
        0.0,
    );
    let mut ter = DeformableTerrainRs::new(DeformableTerrainConfig::default(), None)?;
    let body = TerramechContactBody::new(
        fg_math::Vec3::new(0.0, 0.0, 0.025),
        fg_math::Vec3::new(0.1, 0.0, 0.0),
        0.04,
        0.03,
    );
    let ter_res = ter.step_contacts(&[body], 0.002, true, 0);
    let fn_ter = ter_res.contact(0, 0).normal_force;
    let ccd_r = fg_contact::swept_sphere_plane(
        fg_math::Vec3::new(0.0, 0.0, 1.0),
        fg_math::Vec3::new(0.0, 0.0, -1.0),
        0.1,
        fg_math::Vec3::EZ,
        0.0,
    );

    // GPU Wave NVRTC compile check across all 4 standalone .cu mega-kernels
    let t0 = Instant::now();
    let gpu_res = (|| -> Result<(), String> {
        let _ccd = RustCcdGpu::new(fp64, 0, &[])?;
        let _ter = RustDeformableTerrainGpu::new(fp64, 0, &[])?;
        let _vbd = RustVbdTetGpu::new(fp64, 0, &[])?;
        let _rod = RustCosseratRodGpu::new(fp64, 0, &[])?;
        Ok(())
    })();
    let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
    let (gpu_ok, gpu_err) = match gpu_res {
        Ok(()) => (true, None),
        Err(e) => (false, Some(e)),
    };

    let report = WaveCheckReport {
        zero_python: true,
        muscle_peak_fl: fl,
        muscle_rest_fv: fv,
        muscle_rest_fp: fp,
        mpm_rest_max_abs: mpm_ev.tau.max_abs(),
        terramech_presets: TERRAMECH_PRESETS.len(),
        terramech_normal_force_n: fn_ter,
        ccd_sphere_plane_toi: ccd_r.toi,
        gpu_fp64: fp64,
        gpu_kernels_compiled: gpu_ok,
        gpu_compile_ms: gpu_ms,
        gpu_error: gpu_err,
    };

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "fg-cli wave-check | muscle=({:.3},{:.3},{:.3}) | mpm_rest={:.1e} | terramech=({} presets, Fn={:.2}N) | ccd_toi={:.6} | gpu_4kernels={} ({:.1}ms, fp64={})",
            report.muscle_peak_fl,
            report.muscle_rest_fv,
            report.muscle_rest_fp,
            report.mpm_rest_max_abs,
            report.terramech_presets,
            report.terramech_normal_force_n,
            report.ccd_sphere_plane_toi,
            report.gpu_kernels_compiled,
            report.gpu_compile_ms,
            report.gpu_fp64,
        );
        if let Some(err) = &report.gpu_error {
            println!("  gpu_error: {err}");
        }
    }
    Ok(())
}

#[derive(Serialize)]
struct WaveBenchEntry {
    mode: String,
    iters: usize,
    elapsed_ms: f64,
    steps_per_s: f64,
    us_per_step: f64,
    note: String,
}

fn wave_bench_terramech(iters: usize) -> Result<WaveBenchEntry, String> {
    let cfg = DeformableTerrainConfig {
        nx: 64,
        ny: 64,
        batch: 8,
        ..Default::default()
    };
    let mut ter = DeformableTerrainRs::new(cfg, None)?;
    let bodies_per_env: Vec<Vec<TerramechContactBody>> = (0..8)
        .map(|e| {
            let phase = (e as f64) * 0.25;
            (0..4)
                .map(|m| {
                    TerramechContactBody::new(
                        Vec3::new(0.1 * (m as f64) - 0.15, 0.08 * phase.sin(), 0.015),
                        Vec3::new(0.12, 0.02 * phase.cos(), -0.02),
                        0.04,
                        0.04,
                    )
                })
                .collect()
        })
        .collect();
    let _ = ter.step_contacts_batched(&bodies_per_env, 0.002, true, 1);
    let t0 = Instant::now();
    let mut fn_acc = 0.0_f64;
    for _ in 0..iters {
        let res = ter.step_contacts_batched(&bodies_per_env, 0.002, true, 1);
        fn_acc += res.contact(0, 0).normal_force;
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let sps = (iters as f64) / elapsed_s;
    let us = elapsed_s * 1e6 / (iters.max(1) as f64);
    Ok(WaveBenchEntry {
        mode: "terramech".into(),
        iters,
        elapsed_ms: elapsed_s * 1e3,
        steps_per_s: sps,
        us_per_step: us,
        note: format!("64x64 B=8 M=4 avalanche=1, fn_sum={fn_acc:.1}N"),
    })
}

fn wave_bench_vbd(iters: usize) -> Result<WaveBenchEntry, String> {
    let cfg = VbdTetConfig::default();
    let mesh = VbdTetMesh::make_tet_box(
        3,
        3,
        3,
        [0.12, 0.12, 0.12],
        Vec3::new(-0.06, -0.06, 0.05),
        cfg.density,
    )?;
    let mut solver = VbdTetSolverRs::new(mesh, cfg)?;
    solver.step(Some(0.002), None, Some(4))?;
    let t0 = Instant::now();
    for _ in 0..iters {
        solver.step(Some(0.002), None, Some(4))?;
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let sps = (iters as f64) / elapsed_s;
    let us = elapsed_s * 1e6 / (iters.max(1) as f64);
    Ok(WaveBenchEntry {
        mode: "vbd".into(),
        iters,
        elapsed_ms: elapsed_s * 1e3,
        steps_per_s: sps,
        us_per_step: us,
        note: format!(
            "3x3x3 box (64v/135t) sub=4, min_z={:.4}m min_detF={:.3}",
            solver.min_z(),
            solver.min_det_f()
        ),
    })
}

fn wave_bench_dfsph(iters: usize) -> Result<WaveBenchEntry, String> {
    let cfg = DfsphConfig {
        spacing: 0.04,
        support_radius: 0.08,
        ..Default::default()
    };
    let mut state = DfsphParticleState::make_fluid_block(
        [0.0, 0.24],
        [0.0, 0.24],
        [0.0, 0.16],
        cfg.spacing,
        cfg.rest_density,
    )?;
    let mut bodies = vec![RigidBuoyantBody::sphere(
        Vec3::new(0.12, 0.12, 0.20),
        0.04,
        500.0,
        cfg.spacing,
    )];
    let mut solver = DfsphFluidSolverRs::new(cfg)?;
    let n_particles = state.len();
    solver.step(&mut state, &mut bodies, Some(0.002), Some(1), true)?;
    let t0 = Instant::now();
    for _ in 0..iters {
        solver.step(&mut state, &mut bodies, Some(0.002), Some(1), true)?;
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let sps = (iters as f64) / elapsed_s;
    let us = elapsed_s * 1e6 / (iters.max(1) as f64);
    Ok(WaveBenchEntry {
        mode: "dfsph".into(),
        iters,
        elapsed_ms: elapsed_s * 1e3,
        steps_per_s: sps,
        us_per_step: us,
        note: format!("N={n_particles} particles + buoyant sphere, body_z={:.4}m", bodies[0].pos.z()),
    })
}

fn wave_bench_cosserat(iters: usize) -> Result<WaveBenchEntry, String> {
    let cfg = CosseratRodConfig::default();
    let (pos, quat, rlen) = make_straight_rod(17, 0.5, Vec3::EX, Vec3::new(0.0, 0.0, 0.5), 0.0)?;
    let solver = CosseratRodSolverRs::new(pos, Some(quat), Some(rlen), cfg)?;
    let mut state = solver.initial_state();
    let mut nm = vec![false; solver.n_nodes];
    nm[0] = true;
    let mut em = vec![false; solver.n_elems];
    em[0] = true;
    state.set_pins(Some(&nm), None, Some(&em), None)?;
    solver.step(&mut state, Some(0.002), None, None, Some(4))?;
    let t0 = Instant::now();
    for _ in 0..iters {
        solver.step(&mut state, Some(0.002), None, None, Some(4))?;
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let sps = (iters as f64) / elapsed_s;
    let us = elapsed_s * 1e6 / (iters.max(1) as f64);
    Ok(WaveBenchEntry {
        mode: "cosserat".into(),
        iters,
        elapsed_ms: elapsed_s * 1e3,
        steps_per_s: sps,
        us_per_step: us,
        note: format!("17-node cantilever sub=4, tip_z={:.4}m", state.x[solver.n_nodes - 1].z()),
    })
}

fn wave_bench_muscle(iters: usize) -> Result<WaveBenchEntry, String> {
    let n_muscles = 64usize;
    let batch = 64usize;
    let total = n_muscles * batch;
    let mut model = MuscleActuatorModel::uniform(MuscleActuatorCfg::default(), n_muscles, batch)?;
    let length: Vec<f64> = (0..total)
        .map(|k| -0.5 + ((k % 100) as f64) * 0.01)
        .collect();
    let vel: Vec<f64> = (0..total)
        .map(|k| -0.3 + ((k % 60) as f64) * 0.01)
        .collect();
    let ctrl: Vec<f64> = (0..total)
        .map(|k| 0.1 + ((k % 90) as f64) * 0.01)
        .collect();
    let mut tau_out = vec![0.0_f64; total];
    model.step_batch(&length, &vel, &ctrl, 0.002, &mut tau_out)?;
    let t0 = Instant::now();
    let mut tau_sum = 0.0_f64;
    for _ in 0..iters {
        model.step_batch(&length, &vel, &ctrl, 0.002, &mut tau_out)?;
        tau_sum += tau_out[0];
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let sps = (iters as f64) / elapsed_s;
    let us = elapsed_s * 1e6 / (iters.max(1) as f64);
    Ok(WaveBenchEntry {
        mode: "muscle".into(),
        iters,
        elapsed_ms: elapsed_s * 1e3,
        steps_per_s: sps,
        us_per_step: us,
        note: format!("64x64=4096 Hill muscles, tau0_sum={tau_sum:.1}N"),
    })
}

fn wave_bench_ccd(iters: usize) -> Result<WaveBenchEntry, String> {
    let n_queries = 1024usize;
    let queries: Vec<CcdToiQuery> = (0..n_queries)
        .map(|k| {
            let s = (k as f64) * 0.001;
            match k % 3 {
                0 => CcdToiQuery::SpherePlane {
                    a0: Vec3::new(0.0, s, 1.0),
                    a1: Vec3::new(0.0, s, -1.0),
                    radius: 0.15,
                    plane_normal: Vec3::EZ,
                    plane_offset: 0.0,
                },
                1 => CcdToiQuery::SphereSphere {
                    a0: Vec3::new(-1.0, s, 0.0),
                    a1: Vec3::new(1.0, s, 0.0),
                    ra: 0.2,
                    b0: Vec3::new(1.0, s, 0.0),
                    b1: Vec3::new(-1.0, s, 0.0),
                    rb: 0.25,
                },
                _ => CcdToiQuery::SphereBox {
                    s0: Vec3::new(0.0, 0.0, 1.0 + 0.1 * s.sin()),
                    s1: Vec3::new(0.0, 0.0, -0.5),
                    radius: 0.1,
                    bx0: Vec3::ZERO,
                    bq0: Quat::IDENTITY,
                    bx1: Vec3::ZERO,
                    bq1: Quat::from_axis_angle(Vec3::EZ, 0.25),
                    half_ext: Vec3::new(0.3, 0.3, 0.2),
                    max_steps: 64,
                },
            }
        })
        .collect();
    let _ = solve_ccd_batch(&queries);
    let t0 = Instant::now();
    let mut hits = 0usize;
    for _ in 0..iters {
        let res = solve_ccd_batch(&queries);
        hits += res.iter().filter(|r| r.hit).count();
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let sps = (iters as f64) / elapsed_s;
    let us = elapsed_s * 1e6 / (iters.max(1) as f64);
    Ok(WaveBenchEntry {
        mode: "ccd".into(),
        iters,
        elapsed_ms: elapsed_s * 1e3,
        steps_per_s: sps,
        us_per_step: us,
        note: format!("{n_queries} mixed TOI queries/iter, hits={hits}"),
    })
}

fn cmd_wave_bench(args: &[String]) -> Result<(), String> {
    let mut mode = "all".to_string();
    let mut iters: usize = 50;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                mode = args.get(i).ok_or("missing --mode value")?.clone();
            }
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .ok_or("missing --iters value")?
                    .parse()
                    .map_err(|_| "invalid --iters")?;
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    if iters == 0 {
        return Err("--iters must be >= 1".to_string());
    }

    let mut entries = Vec::new();
    match mode.as_str() {
        "terramech" => entries.push(wave_bench_terramech(iters)?),
        "vbd" => entries.push(wave_bench_vbd(iters)?),
        "dfsph" => entries.push(wave_bench_dfsph(iters)?),
        "cosserat" => entries.push(wave_bench_cosserat(iters)?),
        "muscle" => entries.push(wave_bench_muscle(iters)?),
        "ccd" => entries.push(wave_bench_ccd(iters)?),
        "all" => {
            entries.push(wave_bench_terramech(iters)?);
            entries.push(wave_bench_vbd(iters)?);
            entries.push(wave_bench_dfsph(iters)?);
            entries.push(wave_bench_cosserat(iters)?);
            entries.push(wave_bench_muscle(iters)?);
            entries.push(wave_bench_ccd(iters)?);
        }
        other => {
            return Err(format!(
                "unknown --mode '{other}' (expected terramech|vbd|dfsph|cosserat|muscle|ccd|all)"
            ))
        }
    }

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&entries).map_err(|e| e.to_string())?
        );
    } else {
        for e in &entries {
            println!(
                "fg-cli wave-bench [{}] iters={} | {:.2} ms | {:.1} steps/s ({:.1} us/step) | {}",
                e.mode, e.iters, e.elapsed_ms, e.steps_per_s, e.us_per_step, e.note
            );
        }
    }
    Ok(())
}

fn build_2link_arm_and_samples(
    n_samples: usize,
    v_eps: f64,
) -> Result<(ArticulationTreeRs, Vec<TorqueTrajectorySample>, f64), String> {
    let input = GraphTopologyInput {
        name: "arm2_vertical".into(),
        gravity: [0.0, 0.0, -9.81],
        bodies: vec![
            TopoBodyInput {
                name: "base".into(),
                mass_kg: 1.0,
                inertia_diag: [0.01, 0.01, 0.01],
                inertia_mat3: None,
                rest_pose_7d: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                fixed: true,
                collision_radius_m: 0.0,
                com_local: [0.0; 3],
                rayleigh_alpha: 0.0,
            },
            TopoBodyInput {
                name: "link1".into(),
                mass_kg: 2.2,
                inertia_diag: [0.02, 0.08, 0.08],
                inertia_mat3: None,
                rest_pose_7d: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                fixed: false,
                collision_radius_m: 0.0,
                com_local: [0.22, 0.0, 0.0],
                rayleigh_alpha: 0.0,
            },
            TopoBodyInput {
                name: "link2".into(),
                mass_kg: 1.4,
                inertia_diag: [0.01, 0.04, 0.04],
                inertia_mat3: None,
                rest_pose_7d: [0.45, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                fixed: false,
                collision_radius_m: 0.0,
                com_local: [0.18, 0.0, 0.0],
                rayleigh_alpha: 0.0,
            },
        ],
        joints: vec![
            TopoJointInput {
                name: "j1".into(),
                body_a: 0,
                body_b: 1,
                joint_type: "revolute".into(),
                anchor_a: [0.0, 0.0, 0.0],
                anchor_b: [0.0, 0.0, 0.0],
                axis_local: [0.0, 1.0, 0.0],
                rel_pose_quat: [0.0, 0.0, 0.0, 1.0],
                actuator_idx: 0,
                kp: 80.0,
                kd: 4.0,
                tau_max: 50.0,
                omega_max: 12.0,
                limits: Some([-3.0, 3.0]),
            },
            TopoJointInput {
                name: "j2".into(),
                body_a: 1,
                body_b: 2,
                joint_type: "revolute".into(),
                anchor_a: [0.45, 0.0, 0.0],
                anchor_b: [0.0, 0.0, 0.0],
                axis_local: [0.0, 1.0, 0.0],
                rel_pose_quat: [0.0, 0.0, 0.0, 1.0],
                actuator_idx: 1,
                kp: 60.0,
                kd: 3.0,
                tau_max: 40.0,
                omega_max: 12.0,
                limits: Some([-2.8, 2.8]),
            },
        ],
        actuators: vec![
            TopoActuatorInput { name: "j1".into() },
            TopoActuatorInput { name: "j2".into() },
        ],
        beams: Vec::new(),
        capsule_colliders: Vec::new(),
        box_colliders: Vec::new(),
        default_joint_pos: BTreeMap::new(),
        joint_armature: BTreeMap::new(),
        default_armature: 0.0,
        joint_frictionloss: BTreeMap::new(),
        default_frictionloss: 0.0,
    };
    let tree = compile_articulation_topology(&input)?;
    let true_ms = 1.28;
    let true_arm = [0.18, 0.11];
    let true_dmp = [0.85, 0.52];
    let true_frc = [1.10, 0.75];
    let dt = 0.015;
    let mut samples = Vec::with_capacity(n_samples);
    for t in 0..n_samples {
        let ts = t as f64 * dt;
        let q = vec![
            0.7 * (1.1 * ts).sin() + 0.35 * (2.9 * ts + 0.4).cos(),
            0.8 * (1.7 * ts + 0.7).sin() + 0.30 * (3.7 * ts - 0.5).cos(),
        ];
        let qd = vec![
            0.7 * 1.1 * (1.1 * ts).cos() - 0.35 * 2.9 * (2.9 * ts + 0.4).sin(),
            0.8 * 1.7 * (1.7 * ts + 0.7).cos() - 0.30 * 3.7 * (3.7 * ts - 0.5).sin(),
        ];
        let qdd = vec![
            -0.7 * 1.1 * 1.1 * (1.1 * ts).sin() - 0.35 * 2.9 * 2.9 * (2.9 * ts + 0.4).cos(),
            -0.8 * 1.7 * 1.7 * (1.7 * ts + 0.7).sin() - 0.30 * 3.7 * 3.7 * (3.7 * ts - 0.5).cos(),
        ];
        let mut tau = compute_rnea(&tree, &q, Some(&qd), Some(&qdd), true_ms)?;
        for j in 0..tree.n_v {
            tau[j] +=
                true_arm[j] * qdd[j] + true_dmp[j] * qd[j] + true_frc[j] * (qd[j] / v_eps).tanh();
        }
        samples.push(TorqueTrajectorySample {
            q,
            qd,
            qdd,
            tau_meas: tau,
        });
    }
    Ok((tree, samples, true_ms))
}

#[derive(Serialize)]
struct LoadSceneReport {
    zero_python: bool,
    path: String,
    format: String,
    name: String,
    bodies: usize,
    joints: usize,
    beams: usize,
    tendons: usize,
    colliders: usize,
    contact_sites: usize,
    actuators: usize,
    load_time_ms: f64,
}

fn cmd_load_scene(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        usage();
    }
    let mut path_opt: Option<String> = None;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_out = true,
            other if !other.starts_with("--") && path_opt.is_none() => {
                path_opt = Some(other.to_string());
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    let path_str = path_opt.ok_or("missing scene <path>")?;
    let path = PathBuf::from(&path_str);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let t0 = Instant::now();
    let (format, graph) = match ext.as_str() {
        "gltf" | "glb" => {
            let asset = load_gltf_file(&path).map_err(|e| e.to_string())?;
            let g = gltf_to_rigid_flex_graph(&asset, &GltfGraphOptions::default())
                .map_err(|e| e.to_string())?;
            (ext.clone(), g)
        }
        "usda" | "usdc" | "usdz" => {
            let asset = load_usda_file(&path).map_err(|e| e.to_string())?;
            let g = usda_to_rigid_flex_graph(&asset, &UsdaGraphOptions::default())
                .map_err(|e| e.to_string())?;
            ("usda".to_string(), g)
        }
        "xml" | "mjcf" | "urdf" | "json" | "yaml" | "yml" => {
            let g = load_graph_from_path(&path).map_err(|e| e.to_string())?;
            let fmt = if ext == "yml" {
                "yaml".to_string()
            } else {
                ext.clone()
            };
            (fmt, g)
        }
        _ => {
            return Err(format!(
                "unsupported scene extension '.{ext}' (expected .gltf|.glb|.usda|.xml|.mjcf|.urdf|.json|.yaml|.yml)"
            ));
        }
    };
    let load_time_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut act_ids = BTreeSet::new();
    for j in &graph.joints {
        if let Some(aid) = j.actuator_id {
            act_ids.insert(aid);
        }
    }
    for t in &graph.tendons {
        act_ids.insert(t.actuator_id);
    }

    let report = LoadSceneReport {
        zero_python: true,
        path: path_str,
        format,
        name: graph.name,
        bodies: graph.bodies.len(),
        joints: graph.joints.len(),
        beams: graph.beams.len(),
        tendons: graph.tendons.len(),
        colliders: graph.mesh_colliders.len(),
        contact_sites: graph.contact_sites.len(),
        actuators: act_ids.len(),
        load_time_ms,
    };

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "fg-cli load-scene | fmt={} name={} | bodies={} joints={} beams={} tendons={} colliders={} contact_sites={} actuators={} | load={:.3}ms",
            report.format,
            report.name,
            report.bodies,
            report.joints,
            report.beams,
            report.tendons,
            report.colliders,
            report.contact_sites,
            report.actuators,
            report.load_time_ms
        );
    }
    Ok(())
}

#[derive(Serialize)]
struct CoreCheckReport {
    zero_python: bool,
    all_ok: bool,
    scene_fgst_ok: bool,
    scene_fgst_bytes: usize,
    scene_bodies: usize,
    scene_nq: usize,
    scene_nv: usize,
    narrowphase_ok: bool,
    narrowphase_active_pairs: usize,
    box_box_pts: usize,
    cyl_plane_pts: usize,
    mesh_decomp_ok: bool,
    mesh_decomp_parts: usize,
    mesh_decomp_vol_rel_err: f64,
    electromech_ok: bool,
    electromech_stall_nm: f64,
    electromech_peak_tau_nm: f64,
    electromech_temp_rise_c: f64,
    bvh_ok: bool,
    bvh_hit_dist: f64,
    lidar_ok: bool,
    lidar_cells: usize,
    visuotactile_ok: bool,
    visuotactile_max_depth_mm: f64,
    visuotactile_normal_n: f64,
    visuotactile_slip_ratio: f64,
    sysid_ok: bool,
    sysid_converged: bool,
    sysid_r2: f64,
    sysid_mass_scale_rel_err: f64,
}

fn cmd_core_check(args: &[String]) -> Result<(), String> {
    let mut json_out = false;
    for a in args {
        match a.as_str() {
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
    }

    // 1. SceneModelRs + SimStateRs (FGST binary round-trip)
    let go2_tree = build_go2_tree_rs(25.0, 0.5, 1.0);
    let scene_model = SceneModelRs {
        name: "core_check_go2".into(),
        materials: vec![SceneMaterialRs::default()],
        collider_filters: vec![SceneColliderFilterRs::default()],
        articulations: vec![go2_tree],
        ..Default::default()
    };
    scene_model.validate()?;
    let mut state = SimStateRs::allocate_for_model(&scene_model);
    state.step_count = 7;
    state.time = 0.035;
    if !state.qd.is_empty() {
        state.qd[0] = 0.25;
    }
    state.validate_for_model(&scene_model)?;
    let fgst_bytes = state.to_bytes();
    let decoded = SimStateRs::from_bytes(&fgst_bytes)?;
    decoded.validate_for_model(&scene_model)?;
    let scene_fgst_ok = fgst_bytes.len() >= 4 && &fgst_bytes[0..4] == b"FGST" && decoded == state;

    // 2. CollisionFilter + Narrowphase (Box-Box 4pt + Cylinder-Plane 4pt)
    let mut filter = CollisionFilter::new();
    filter.exclude_pair(10, 11);
    filter.set_mask(20, CollisionGroupMask::new(0b10, 0b10, 0));
    filter.set_mask(21, CollisionGroupMask::new(0b01, 0b01, 0));
    let bx = NpShape::box_shape(Vec3::new(0.5, 0.5, 0.5));
    let cyl = NpShape::cylinder(0.25, 0.5);
    let plane = NpShape::plane(Vec3::EZ, 0.0);
    let box_top = Se3::new(Vec3::new(0.05, -0.05, 0.97), Quat::IDENTITY);
    let pairs = [
        NpQueryPair {
            body_a: 0,
            body_b: 1,
            shape_a: bx,
            pose_a: Se3::IDENTITY,
            shape_b: bx,
            pose_b: box_top,
        },
        NpQueryPair {
            body_a: 2,
            body_b: 3,
            shape_a: cyl,
            pose_a: Se3::new(Vec3::new(0.0, 0.0, 0.48), Quat::IDENTITY),
            shape_b: plane,
            pose_b: Se3::IDENTITY,
        },
        NpQueryPair {
            body_a: 10,
            body_b: 11,
            shape_a: bx,
            pose_a: Se3::IDENTITY,
            shape_b: bx,
            pose_b: box_top,
        },
        NpQueryPair {
            body_a: 20,
            body_b: 21,
            shape_a: bx,
            pose_a: Se3::IDENTITY,
            shape_b: bx,
            pose_b: box_top,
        },
    ];
    let np_res = detect_manifolds_batch(&pairs, Some(&filter), 0.0);
    let box_box_pts = np_res
        .iter()
        .find(|r| (r.body_a, r.body_b) == (0, 1))
        .map_or(0, |r| r.manifold.len());
    let cyl_plane_pts = np_res
        .iter()
        .find(|r| (r.body_a, r.body_b) == (2, 3))
        .map_or(0, |r| r.manifold.len());
    let narrowphase_ok = np_res.len() == 2 && box_box_pts == 4 && cyl_plane_pts == 4;

    // 3. MeshDecomp (box mesh)
    let box_he = Vec3::new(0.2, 0.15, 0.1);
    let (decomp_v, decomp_f) = make_box_mesh(Vec3::ZERO, box_he);
    let decomp_cfg = MeshDecompConfig {
        max_parts: 8,
        resolution: 8,
        ..MeshDecompConfig::default()
    };
    let parts = decompose_mesh_into_convex_parts(&decomp_v, &decomp_f, &decomp_cfg);
    let exact_vol = 8.0 * box_he.x() * box_he.y() * box_he.z();
    let decomp_vol: f64 = parts.iter().map(|p| p.volume).sum();
    let mesh_decomp_vol_rel_err = (decomp_vol - exact_vol).abs() / exact_vol;
    let mesh_decomp_ok = !parts.is_empty() && mesh_decomp_vol_rel_err < 1e-2;

    // 4. ElectroMech (stall torque & thermal heating + derating)
    let em_cfg = ElectroMechActuatorCfg::default();
    let em_model = ElectroMechModel::new(em_cfg.clone());
    let mut em_state = em_model.reset_state();
    let v_bus0 = em_state.v_bus;
    let temp0 = em_state.temp;
    let em_stall_nm = em_cfg.stall_torque(v_bus0, temp0);
    let em_stall_tmax = em_cfg.stall_torque(v_bus0, em_cfg.t_max);
    let mut em_peak_tau_nm = 0.0_f64;
    for _ in 0..200 {
        let out = em_model.step(&mut em_state, 0.0, 0.0, 2.0, 0.0, 0.0, 0.005);
        if out.tau_out.abs() > em_peak_tau_nm {
            em_peak_tau_nm = out.tau_out.abs();
        }
    }
    let em_temp_rise_c = em_state.temp - temp0;
    let electromech_ok = em_stall_nm > 10.0
        && em_stall_tmax.abs() < 1e-12
        && em_peak_tau_nm > 0.5 * em_stall_nm
        && em_peak_tau_nm <= em_stall_nm * 1.05
        && em_temp_rise_c > 0.1
        && em_state.is_finite();

    // 5. TriMeshBvh + LidarHeightmap + Visuotactile
    let (bvh_v, bvh_f) = make_box_mesh(Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.5, 0.5, 0.5));
    let bvh = TriMeshBvh::build(&bvh_v, &bvh_f);
    let bvh_hit = bvh.raycast_single(Vec3::new(-1.0, 0.0, 0.0), Vec3::EX, 0.0, 10.0);
    let bvh_ok = bvh_hit.hit && (bvh_hit.dist - 1.5).abs() < 1e-10;

    let lidar_cfg = LidarHeightmapCfg::default();
    let lidar_poses = [(Vec3::new(0.0, 0.0, 0.12), Quat::IDENTITY)];
    let lidar_ground = [[0.0_f64; 5]];
    let lidar_obs = [[0.0_f64; 16]];
    let hm = sample_lidar_heightmap_batch(
        &lidar_cfg,
        &lidar_poses,
        &lidar_ground,
        &lidar_obs,
        None,
        false,
        42,
    );
    let expected_h =
        (-(0.12 + lidar_cfg.wheel_bot_z_rel_plate_m)).clamp(lidar_cfg.h_min, lidar_cfg.h_max);
    let lidar_ok = hm.len() == lidar_cfg.rows * lidar_cfg.cols
        && hm.iter().all(|&v| v.is_finite() && (v - expected_h).abs() < 1e-12);

    let vt_cfg = VisuotactileCfg {
        width: 32,
        height: 32,
        marker_rows: 5,
        marker_cols: 5,
        ..VisuotactileCfg::default()
    };
    let (ind_v, ind_f) =
        make_box_mesh(Vec3::new(0.0, 0.0, 0.0085), Vec3::new(0.008, 0.008, 0.010));
    let ind_bvh = TriMeshBvh::build(&ind_v, &ind_f);
    let vt_motion = TactileMotion {
        obj_pos: Vec3::new(0.0, 0.0, 0.0085),
        obj_lin_vel: Vec3::new(0.05, 0.0, 0.0),
        ..TactileMotion::default()
    };
    let vt = eval_visuotactile_pad_mesh(&vt_cfg, Vec3::ZERO, Quat::IDENTITY, &vt_motion, &ind_bvh);
    let visuotactile_ok = vt.max_depth > 0.0010
        && vt.total_normal_force > 0.0
        && vt.total_shear_force[0] > 0.0
        && vt.slip_ratio > 0.0;

    // 6. TorqueSysId (2-link recovery R^2)
    let sysid_cfg = TorqueSysIdConfig::default();
    let (arm_tree, arm_samples, true_ms) = build_2link_arm_and_samples(160, sysid_cfg.v_eps)?;
    let sysid_res = identify_torque_dynamics(&arm_tree, &arm_samples, &sysid_cfg)?;
    let sysid_mass_scale_rel_err = (sysid_res.mass_scale - true_ms).abs() / true_ms;
    let sysid_ok = sysid_res.converged && sysid_res.r2_score > 0.999 && sysid_mass_scale_rel_err < 1e-2;

    let all_ok = scene_fgst_ok
        && narrowphase_ok
        && mesh_decomp_ok
        && electromech_ok
        && bvh_ok
        && lidar_ok
        && visuotactile_ok
        && sysid_ok;

    let report = CoreCheckReport {
        zero_python: true,
        all_ok,
        scene_fgst_ok,
        scene_fgst_bytes: fgst_bytes.len(),
        scene_bodies: scene_model.total_bodies(),
        scene_nq: scene_model.total_nq(),
        scene_nv: scene_model.total_nv(),
        narrowphase_ok,
        narrowphase_active_pairs: np_res.len(),
        box_box_pts,
        cyl_plane_pts,
        mesh_decomp_ok,
        mesh_decomp_parts: parts.len(),
        mesh_decomp_vol_rel_err,
        electromech_ok,
        electromech_stall_nm: em_stall_nm,
        electromech_peak_tau_nm: em_peak_tau_nm,
        electromech_temp_rise_c: em_temp_rise_c,
        bvh_ok,
        bvh_hit_dist: bvh_hit.dist,
        lidar_ok,
        lidar_cells: hm.len(),
        visuotactile_ok,
        visuotactile_max_depth_mm: vt.max_depth * 1e3,
        visuotactile_normal_n: vt.total_normal_force,
        visuotactile_slip_ratio: vt.slip_ratio,
        sysid_ok,
        sysid_converged: sysid_res.converged,
        sysid_r2: sysid_res.r2_score,
        sysid_mass_scale_rel_err,
    };

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "fg-cli core-check | all_ok={} | fgst={} ({}B, {}b/{}q/{}v) | np={} (bb={}pt cp={}pt) | decomp={} ({}p err={:.2e}) | em={} (stall={:.2}Nm peak={:.2}Nm dT={:.2}C) | bvh={} (d={:.4}m) | lidar={} ({}c) | tactile={} (z={:.2}mm Fz={:.2}N slip={:.3}) | sysid={} (R2={:.6} ms_err={:.2e})",
            report.all_ok,
            report.scene_fgst_ok,
            report.scene_fgst_bytes,
            report.scene_bodies,
            report.scene_nq,
            report.scene_nv,
            report.narrowphase_ok,
            report.box_box_pts,
            report.cyl_plane_pts,
            report.mesh_decomp_ok,
            report.mesh_decomp_parts,
            report.mesh_decomp_vol_rel_err,
            report.electromech_ok,
            report.electromech_stall_nm,
            report.electromech_peak_tau_nm,
            report.electromech_temp_rise_c,
            report.bvh_ok,
            report.bvh_hit_dist,
            report.lidar_ok,
            report.lidar_cells,
            report.visuotactile_ok,
            report.visuotactile_max_depth_mm,
            report.visuotactile_normal_n,
            report.visuotactile_slip_ratio,
            report.sysid_ok,
            report.sysid_r2,
            report.sysid_mass_scale_rel_err,
        );
    }
    if !all_ok {
        return Err("one or more core-check validations failed".to_string());
    }
    Ok(())
}

#[derive(Serialize)]
struct CoreBenchEntry {
    mode: String,
    iters: usize,
    items_per_iter: usize,
    elapsed_ms: f64,
    us_per_iter: f64,
    items_per_s: f64,
    unit: String,
    note: String,
}

#[inline]
fn bench_splitmix_u01(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn core_bench_narrowphase(iters: usize) -> CoreBenchEntry {
    let n_pairs = 512usize;
    let mut filter = CollisionFilter::new();
    let bx = NpShape::box_shape(Vec3::new(0.25, 0.25, 0.25));
    let sph = NpShape::sphere(0.22);
    let cap = NpShape::capsule(0.12, 0.25);
    let q_tilt = Quat::from_axis_angle(Vec3::new(0.2, 0.8, 0.1).normalized(), 0.35);

    let mut pairs = Vec::with_capacity(n_pairs);
    for k in 0..n_pairs {
        let ba = (2 * k) as u32;
        let bb = ba + 1;
        if k % 16 == 0 {
            filter.exclude_pair(ba, bb);
        } else if k % 17 == 0 {
            filter.set_mask(ba, CollisionGroupMask::new(0b10, 0b10, 0));
            filter.set_mask(bb, CollisionGroupMask::new(0b01, 0b01, 0));
        }
        let overlap = if k % 2 == 0 { 0.42 } else { 0.65 };
        let (shape_a, shape_b) = match k % 3 {
            0 => (bx, bx),
            1 => (sph, bx),
            _ => (cap, sph),
        };
        pairs.push(NpQueryPair {
            body_a: ba,
            body_b: bb,
            shape_a,
            pose_a: Se3::IDENTITY,
            shape_b,
            pose_b: Se3::new(Vec3::new(overlap, 0.02 * ((k % 5) as f64 - 2.0), 0.0), q_tilt),
        });
    }

    let _ = detect_manifolds_batch(&pairs, Some(&filter), 0.005);
    let t0 = Instant::now();
    let mut pts_acc = 0usize;
    for _ in 0..iters {
        let res = detect_manifolds_batch(&pairs, Some(&filter), 0.005);
        pts_acc += res.iter().map(|r| r.manifold.len()).sum::<usize>();
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    CoreBenchEntry {
        mode: "narrowphase".into(),
        iters,
        items_per_iter: n_pairs,
        elapsed_ms: elapsed_s * 1e3,
        us_per_iter: elapsed_s * 1e6 / iters as f64,
        items_per_s: (n_pairs * iters) as f64 / elapsed_s,
        unit: "pairs/s".into(),
        note: format!("512 Box/Sphere/Capsule pairs + CollisionFilter, total_pts={pts_acc}"),
    }
}

fn core_bench_bvh(iters: usize) -> CoreBenchEntry {
    // 12x12 bumpy terrain grid -> 288 triangles
    let nx = 12usize;
    let ny = 12usize;
    let mut verts = Vec::with_capacity((nx + 1) * (ny + 1));
    for ix in 0..=nx {
        let x = -2.0 + 4.0 * ix as f64 / nx as f64;
        for iy in 0..=ny {
            let y = -2.0 + 4.0 * iy as f64 / ny as f64;
            let z = 0.25 * (2.3 * x).sin() * (1.7 * y).cos() + 0.1 * x;
            verts.push(Vec3::new(x, y, z));
        }
    }
    let stride = ny + 1;
    let mut faces = Vec::with_capacity(2 * nx * ny);
    for ix in 0..nx {
        for iy in 0..ny {
            let v00 = ix * stride + iy;
            let v10 = (ix + 1) * stride + iy;
            let v11 = (ix + 1) * stride + (iy + 1);
            let v01 = ix * stride + (iy + 1);
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
        }
    }
    let bvh = TriMeshBvh::build(&verts, &faces);

    let n_rays = 4096usize;
    let mut origins = Vec::with_capacity(n_rays);
    let mut dirs = Vec::with_capacity(n_rays);
    let mut seed = 0x1234_5678_9ABC_DEF0_u64;
    for _ in 0..n_rays {
        let ox = -2.5 + 5.0 * bench_splitmix_u01(&mut seed);
        let oy = -2.5 + 5.0 * bench_splitmix_u01(&mut seed);
        let oz = 1.0 + 2.0 * bench_splitmix_u01(&mut seed);
        let dx = -0.6 + 1.2 * bench_splitmix_u01(&mut seed);
        let dy = -0.6 + 1.2 * bench_splitmix_u01(&mut seed);
        origins.push(Vec3::new(ox, oy, oz));
        dirs.push(Vec3::new(dx, dy, -1.0).normalized());
    }

    let _ = bvh.raycast_batch(&origins, &dirs, 0.0, 20.0);
    let t0 = Instant::now();
    let mut hits_acc = 0usize;
    for _ in 0..iters {
        let hits = bvh.raycast_batch(&origins, &dirs, 0.0, 20.0);
        hits_acc += hits.iter().filter(|h| h.hit).count();
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    CoreBenchEntry {
        mode: "bvh".into(),
        iters,
        items_per_iter: n_rays,
        elapsed_ms: elapsed_s * 1e3,
        us_per_iter: elapsed_s * 1e6 / iters as f64,
        items_per_s: (n_rays * iters) as f64 / elapsed_s,
        unit: "rays/s".into(),
        note: format!("4096 rays vs {} tris (SAH depth={}), total_hits={hits_acc}", bvh.num_triangles(), bvh.max_depth()),
    }
}

fn core_bench_electromech(iters: usize) -> CoreBenchEntry {
    let n_ch = 1024usize;
    let model = ElectroMechModel::new(ElectroMechActuatorCfg::default());
    let mut states: Vec<ElectroMechState> = vec![model.reset_state(); n_ch];
    let q: Vec<f64> = (0..n_ch).map(|k| 0.1 * ((k as f64) * 0.07).sin()).collect();
    let qd: Vec<f64> = (0..n_ch).map(|k| 0.5 * ((k as f64) * 0.11).cos()).collect();
    let q_des: Vec<f64> = (0..n_ch).map(|k| 0.6 * ((k as f64) * 0.05).sin()).collect();

    let _ = model.step_batch(&mut states, &q, &qd, &q_des, None, None, 0.002);
    let t0 = Instant::now();
    let mut tau_acc = 0.0_f64;
    for _ in 0..iters {
        let outs = model.step_batch(&mut states, &q, &qd, &q_des, None, None, 0.002);
        tau_acc += outs[0].tau_out;
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    CoreBenchEntry {
        mode: "electromech".into(),
        iters,
        items_per_iter: n_ch,
        elapsed_ms: elapsed_s * 1e3,
        us_per_iter: elapsed_s * 1e6 / iters as f64,
        items_per_s: (n_ch * iters) as f64 / elapsed_s,
        unit: "ch-steps/s".into(),
        note: format!("1024 BLDC channels Rayon step_batch, tau0_sum={tau_acc:.1}Nm"),
    }
}

fn core_bench_sysid(iters: usize) -> Result<CoreBenchEntry, String> {
    let cfg = TorqueSysIdConfig::default();
    let n_samples = 200usize;
    let (tree, samples, _) = build_2link_arm_and_samples(n_samples, cfg.v_eps)?;
    let _ = identify_torque_dynamics(&tree, &samples, &cfg)?;
    let t0 = Instant::now();
    let mut r2_acc = 0.0_f64;
    for _ in 0..iters {
        let res = identify_torque_dynamics(&tree, &samples, &cfg)?;
        r2_acc += res.r2_score;
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    Ok(CoreBenchEntry {
        mode: "sysid".into(),
        iters,
        items_per_iter: 1,
        elapsed_ms: elapsed_s * 1e3,
        us_per_iter: elapsed_s * 1e6 / iters as f64,
        items_per_s: iters as f64 / elapsed_s,
        unit: "fits/s".into(),
        note: format!("2-link arm ({n_samples} samples/fit), mean_r2={:.6}", r2_acc / iters as f64),
    })
}

fn cmd_core_bench(args: &[String]) -> Result<(), String> {
    let mut iters: usize = 50;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .ok_or("missing --iters value")?
                    .parse()
                    .map_err(|_| "invalid --iters")?;
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    if iters == 0 {
        return Err("--iters must be >= 1".to_string());
    }

    let entries = vec![
        core_bench_narrowphase(iters),
        core_bench_bvh(iters),
        core_bench_electromech(iters),
        core_bench_sysid(iters)?,
    ];

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&entries).map_err(|e| e.to_string())?
        );
    } else {
        for e in &entries {
            println!(
                "fg-cli core-bench [{}] iters={} | {:.2} ms | {:.1} {} ({:.1} us/iter) | {}",
                e.mode, e.iters, e.elapsed_ms, e.items_per_s, e.unit, e.us_per_iter, e.note
            );
        }
    }
    Ok(())
}

#[derive(Serialize)]
struct NewtonCheckReport {
    zero_python: bool,
    fp64: bool,
    all_ok: bool,
    pipeline_ok: bool,
    pipeline_pair_tests: usize,
    pipeline_plane_pen_m: f64,
    kamino_ok: bool,
    kamino_loop_err_m: f64,
    kamino_loop_swing_m: f64,
    kamino_ang_mom_drift: f64,
    kamino_ke_drift: f64,
    implicit_mpm_ok: bool,
    implicit_mpm_cfl: f64,
    implicit_mpm_lin_mom_err: f64,
    implicit_mpm_ang_mom_err: f64,
    implicit_mpm_gpu_status: String,
    vbd_cable_ok: bool,
    vbd_cantilever_rel_err: f64,
    vbd_self_col_min_ratio: f64,
    vbd_cable_gpu_status: String,
    coupled_hetero_ok: bool,
    coupled_hetero_steps: u64,
    coupled_hetero_time_err_s: f64,
    gpu_error: Option<String>,
}

fn build_kamino_four_bar_model() -> Result<(NewtonModel, usize), String> {
    let mut builder = NewtonModelBuilder::new();
    let w = builder.add_world(Vec3::new(0.0, 0.0, -9.81));

    let l1 = 0.30_f64;
    let l2 = 0.40_f64;
    let c = 60.0_f64.to_radians().cos();
    let s = 60.0_f64.to_radians().sin();
    let o2 = Vec3::new(0.0, 0.0, 0.0);
    let a = Vec3::new(l1 * c, 0.0, -l1 * s);
    let b = Vec3::new(l2 + l1 * c, 0.0, -l1 * s);
    let o4 = Vec3::new(l2, 0.0, 0.0);

    let ground = builder.add_body(NewtonBodySpec {
        world_id: w,
        name: "ground".to_string(),
        mass: 0.0,
        i_body: [0.0; 3],
        is_static: true,
        ..NewtonBodySpec::default()
    });
    let crank = builder.add_body(NewtonBodySpec {
        world_id: w,
        name: "crank".to_string(),
        mass: 1.0,
        i_body: [0.01, 0.01, 0.01],
        initial_pose: Se3::new((o2 + a) * 0.5, Quat::IDENTITY),
        linear_damping: 0.01,
        angular_damping: 0.01,
        ..NewtonBodySpec::default()
    });
    let coupler = builder.add_body(NewtonBodySpec {
        world_id: w,
        name: "coupler".to_string(),
        mass: 1.0,
        i_body: [0.01, 0.01, 0.01],
        initial_pose: Se3::new((a + b) * 0.5, Quat::IDENTITY),
        linear_damping: 0.01,
        angular_damping: 0.01,
        ..NewtonBodySpec::default()
    });
    let rocker = builder.add_body(NewtonBodySpec {
        world_id: w,
        name: "rocker".to_string(),
        mass: 1.0,
        i_body: [0.01, 0.01, 0.01],
        initial_pose: Se3::new((b + o4) * 0.5, Quat::IDENTITY),
        linear_damping: 0.01,
        angular_damping: 0.01,
        ..NewtonBodySpec::default()
    });

    let half_crank = (a - o2) * 0.5;
    let half_coupler = (b - a) * 0.5;
    let half_rocker = (o4 - b) * 0.5;

    builder.add_joint(NewtonJointSpec {
        world_id: w,
        name: "j_o2".to_string(),
        kind: NewtonJointKind::Revolute,
        body_a: ground,
        body_b: Some(crank),
        local_anchor_a: o2,
        local_anchor_b: -half_crank,
        local_axis_a: Vec3::EY,
        local_axis_b: Vec3::EY,
        ..NewtonJointSpec::default()
    });
    builder.add_joint(NewtonJointSpec {
        world_id: w,
        name: "j_a".to_string(),
        kind: NewtonJointKind::Revolute,
        body_a: crank,
        body_b: Some(coupler),
        local_anchor_a: half_crank,
        local_anchor_b: -half_coupler,
        local_axis_a: Vec3::EY,
        local_axis_b: Vec3::EY,
        ..NewtonJointSpec::default()
    });
    builder.add_joint(NewtonJointSpec {
        world_id: w,
        name: "j_b".to_string(),
        kind: NewtonJointKind::Revolute,
        body_a: coupler,
        body_b: Some(rocker),
        local_anchor_a: half_coupler,
        local_anchor_b: -half_rocker,
        local_axis_a: Vec3::EY,
        local_axis_b: Vec3::EY,
        ..NewtonJointSpec::default()
    });
    builder.add_joint(NewtonJointSpec {
        world_id: w,
        name: "j_o4".to_string(),
        kind: NewtonJointKind::Revolute,
        body_a: rocker,
        body_b: Some(ground),
        local_anchor_a: half_rocker,
        local_anchor_b: o4,
        local_axis_a: Vec3::EY,
        local_axis_b: Vec3::EY,
        ..NewtonJointSpec::default()
    });

    let model = builder.finalize()?;
    Ok((model, coupler))
}

fn build_implicit_mpm_column_model(e: f64, nu: f64, rho: f64) -> Result<NewtonModel, String> {
    let mut positions = Vec::with_capacity(3 * 3 * 8);
    for ix in 0..3 {
        for iy in 0..3 {
            for iz in 0..8 {
                positions.push(Vec3::new(
                    0.02 + f64::from(ix) * 0.01,
                    0.02 + f64::from(iy) * 0.01,
                    0.02 + f64::from(iz) * 0.01,
                ));
            }
        }
    }
    let n = positions.len();
    let mut builder = NewtonModelBuilder::new();
    let w = builder.add_world(Vec3::new(0.0, 0.0, -9.81));
    builder.add_material(PipelineMaterial::default());
    builder.add_mpm_cloud(NewtonMpmCloudSpec {
        world_id: w,
        name: "stiff_column".to_string(),
        positions,
        volumes: vec![0.01_f64.powi(3); n],
        density: rho,
        material: MpmMaterialCfg::drucker_prager(e, nu, 32.0, 0.005),
    });
    builder.finalize()
}

fn build_vbd_cantilever_model() -> Result<NewtonModel, String> {
    let l_tot = 0.5_f64;
    let n_seg = 16usize;
    let h = l_tot / (n_seg as f64);
    let r = 0.005_f64;
    let e_mod = 2.0e9_f64;
    let rho = 1200.0_f64;
    let verts: Vec<Vec3> = (0..=n_seg)
        .map(|i| Vec3::new((i as f64) * h, 0.0, 1.0))
        .collect();
    let mut builder = NewtonModelBuilder::new();
    let w = builder.add_world(Vec3::new(0.0, 0.0, -9.81));
    builder.add_cable(NewtonCableSpec {
        world_id: w,
        name: "cantilever".to_string(),
        vertices: verts,
        radius: r,
        density: rho,
        youngs_modulus: e_mod,
        shear_modulus: e_mod / 2.6,
        damping: 60.0,
        pinned_vertices: vec![0, 1],
        body_attachments: Vec::new(),
        rest_curvature: false,
        bending_stiffness_scale: None,
    });
    builder.finalize()
}

fn build_coupled_hetero_model() -> Result<NewtonModel, String> {
    let mut builder = NewtonModelBuilder::new();
    let w0 = builder.add_world(Vec3::new(0.0, 0.0, -9.81));
    let w1 = builder.add_world(Vec3::new(0.0, 0.0, -9.81));
    let mat0 = builder.add_material(PipelineMaterial::default());

    // World 0: rigid pendulum with static ground plane and revolute joint.
    let w0_ground = builder.add_body(NewtonBodySpec {
        world_id: w0,
        name: "w0_ground".to_string(),
        mass: 0.0,
        i_body: [0.0; 3],
        is_static: true,
        ..NewtonBodySpec::default()
    });
    let w0_pend = builder.add_body(NewtonBodySpec {
        world_id: w0,
        name: "w0_pendulum".to_string(),
        mass: 1.0,
        i_body: [0.01, 0.01, 0.01],
        initial_pose: Se3::new(Vec3::new(0.3, 0.0, 0.5), Quat::IDENTITY),
        linear_damping: 0.05,
        angular_damping: 0.05,
        ..NewtonBodySpec::default()
    });
    builder.add_joint(NewtonJointSpec {
        world_id: w0,
        name: "w0_hinge".to_string(),
        kind: NewtonJointKind::Revolute,
        body_a: w0_ground,
        body_b: Some(w0_pend),
        local_anchor_a: Vec3::new(0.0, 0.0, 0.5),
        local_anchor_b: Vec3::new(-0.3, 0.0, 0.0),
        local_axis_a: Vec3::EY,
        local_axis_b: Vec3::EY,
        ..NewtonJointSpec::default()
    });
    builder.add_collider(PipelineCollider {
        body_id: w0_ground,
        world_id: w0,
        shape: NpShape::plane(Vec3::EZ, 0.0),
        material_id: mat0,
        is_static: true,
        margin: 0.005,
        ..PipelineCollider::default()
    });
    builder.add_collider(PipelineCollider {
        body_id: w0_pend,
        world_id: w0,
        shape: NpShape::sphere(0.05),
        material_id: mat0,
        margin: 0.005,
        ..PipelineCollider::default()
    });

    // World 1: rigid sphere suspended by a VBD cable and interacting with an MPM cloud.
    let w1_ground = builder.add_body(NewtonBodySpec {
        world_id: w1,
        name: "w1_ground".to_string(),
        mass: 0.0,
        i_body: [0.0; 3],
        is_static: true,
        ..NewtonBodySpec::default()
    });
    let sph_mass = 1.0_f64;
    let sph_r = 0.05_f64;
    let sph_i = 0.4 * sph_mass * sph_r * sph_r;
    let w1_sphere = builder.add_body(NewtonBodySpec {
        world_id: w1,
        name: "w1_sphere".to_string(),
        mass: sph_mass,
        i_body: [sph_i; 3],
        initial_pose: Se3::new(Vec3::new(0.10, 0.0, 0.09), Quat::IDENTITY),
        linear_damping: 4.0,
        angular_damping: 2.0,
        ..NewtonBodySpec::default()
    });
    builder.add_collider(PipelineCollider {
        body_id: w1_ground,
        world_id: w1,
        shape: NpShape::plane(Vec3::EZ, 0.0),
        material_id: mat0,
        is_static: true,
        margin: 0.005,
        ..PipelineCollider::default()
    });
    builder.add_collider(PipelineCollider {
        body_id: w1_sphere,
        world_id: w1,
        shape: NpShape::sphere(sph_r),
        material_id: mat0,
        is_static: false,
        margin: 0.0,
        ..PipelineCollider::default()
    });

    let cable_r = 0.005_f64;
    let n_seg = 8usize;
    let anchor_z = sph_r + cable_r;
    let tip_z = 0.09 + anchor_z;
    let verts: Vec<Vec3> = (0..=n_seg)
        .map(|i| Vec3::new(0.10, 0.0, tip_z + ((n_seg - i) as f64) * 0.05))
        .collect();
    builder.add_cable(NewtonCableSpec {
        world_id: w1,
        name: "w1_tether".to_string(),
        vertices: verts,
        radius: cable_r,
        density: 1200.0,
        youngs_modulus: 2.0e7,
        shear_modulus: 8.0e6,
        damping: 4.0,
        pinned_vertices: vec![0],
        body_attachments: vec![(n_seg, w1_sphere, Vec3::new(0.0, 0.0, anchor_z))],
        rest_curvature: false,
        bending_stiffness_scale: None,
    });

    let mut positions = Vec::with_capacity(27);
    for ix in 0..3 {
        for iy in 0..3 {
            for iz in 0..3 {
                positions.push(Vec3::new(
                    0.08 + f64::from(ix) * 0.02,
                    -0.02 + f64::from(iy) * 0.02,
                    0.02 + f64::from(iz) * 0.02,
                ));
            }
        }
    }
    builder.add_mpm_cloud(NewtonMpmCloudSpec {
        world_id: w1,
        name: "w1_sand".to_string(),
        positions,
        volumes: vec![0.01_f64.powi(3); 27],
        density: 1600.0,
        material: MpmMaterialCfg::drucker_prager(2.0e5, 0.25, 32.0, 0.005),
    });

    builder.finalize()
}

fn build_coupled_hetero_solvers() -> Vec<Box<dyn PhysicsSolver>> {
    vec![
        Box::new(KaminoSolverRs::new(KaminoConfig::default())),
        Box::new(VbdUnifiedSolverRs::new(VbdCableConfig {
            substeps: 4,
            vbd_iters: 20,
            chebyshev_rho: 0.7,
            self_collision: false,
            enforce_ground: true,
            ground_z: 0.0,
            enable_twist: true,
            attach_k: 5.0e5,
            ..VbdCableConfig::default()
        })),
        Box::new(ImplicitMpmSolverRs::new(ImplicitMpmConfig {
            dx: 0.02,
            substeps: 1,
            newton_iters: 2,
            pcg_iters: 20,
            pcg_tol: 1e-6,
            damping: 0.5,
            ground_z: 0.0,
            ground_mu: 0.6,
            rigid_mu: 0.5,
            max_active_nodes: 500_000,
            enforce_ground: true,
            advance_rigid_poses: false,
        })),
    ]
}

fn check_pipeline() -> (bool, usize, f64) {
    // 1. 2-world isolation check
    let iso_colliders = vec![
        PipelineCollider {
            body_id: 0,
            world_id: 0,
            shape: NpShape::sphere(0.1),
            ..PipelineCollider::default()
        },
        PipelineCollider {
            body_id: 1,
            world_id: 0,
            shape: NpShape::sphere(0.1),
            ..PipelineCollider::default()
        },
        PipelineCollider {
            body_id: 2,
            world_id: 1,
            shape: NpShape::sphere(0.1),
            ..PipelineCollider::default()
        },
        PipelineCollider {
            body_id: 3,
            world_id: 1,
            shape: NpShape::sphere(0.1),
            ..PipelineCollider::default()
        },
    ];
    let iso_poses = [
        Se3::new(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY),
        Se3::new(Vec3::new(0.15, 0.0, 0.0), Quat::IDENTITY),
        Se3::new(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY),
        Se3::new(Vec3::new(0.12, 0.0, 0.0), Quat::IDENTITY),
    ];
    let mut iso_pipe = CollisionPipeline::new(
        2,
        0.25,
        CollisionFilter::new(),
        vec![PipelineMaterial::default()],
        iso_colliders,
    );
    let mut iso_buf = ContactsBuffer::new();
    iso_pipe.collide_into(&iso_poses, &mut iso_buf);
    let w0 = iso_buf.for_world(0);
    let w1 = iso_buf.for_world(1);
    let iso_ok = iso_buf.world_ranges == [(0, 1), (1, 2)]
        && iso_buf.pair_tests == 2
        && iso_buf.for_world(2).is_empty()
        && w0.len() == 1
        && w0[0].world_id == 0
        && (w0[0].collider_a, w0[0].collider_b) == (0, 1)
        && (w0[0].penetration - 0.05).abs() < 1e-12
        && w1.len() == 1
        && w1[0].world_id == 1
        && (w1[0].collider_a, w1[0].collider_b) == (2, 3)
        && (w1[0].penetration - 0.08).abs() < 1e-12;

    // 2. Plane/sphere contact check (second static plane must be skipped)
    let ps_colliders = vec![
        PipelineCollider {
            body_id: 0,
            world_id: 0,
            shape: NpShape::plane(Vec3::EZ, 0.0),
            is_static: true,
            ..PipelineCollider::default()
        },
        PipelineCollider {
            body_id: 1,
            world_id: 0,
            shape: NpShape::plane(Vec3::EZ, 0.0),
            is_static: true,
            ..PipelineCollider::default()
        },
        PipelineCollider {
            body_id: 2,
            world_id: 0,
            shape: NpShape::sphere(0.05),
            ..PipelineCollider::default()
        },
    ];
    let ps_poses = [
        Se3::IDENTITY,
        Se3::IDENTITY,
        Se3::new(Vec3::new(0.0, 0.0, 0.04), Quat::IDENTITY),
    ];
    let mut ps_pipe = CollisionPipeline::new(
        1,
        0.2,
        CollisionFilter::new(),
        vec![PipelineMaterial::default()],
        ps_colliders,
    );
    let mut ps_buf = ContactsBuffer::new();
    ps_pipe.collide_into(&ps_poses, &mut ps_buf);
    let ps_cs = ps_buf.for_world(0);
    let plane_pen = ps_cs.first().map_or(0.0, |c| c.penetration);
    let plane_sphere_ok = ps_cs.len() == 2
        && ps_buf.pair_tests == 2
        && (ps_cs[0].collider_a, ps_cs[0].collider_b) == (0, 2)
        && (ps_cs[1].collider_a, ps_cs[1].collider_b) == (1, 2)
        && ps_cs[0].normal_a_to_b.z() > 0.99
        && ps_cs[1].normal_a_to_b.z() > 0.99
        && (plane_pen - 0.01).abs() < 1e-12;

    (iso_ok && plane_sphere_ok, iso_buf.pair_tests, plane_pen)
}

fn check_kamino() -> Result<(bool, f64, f64, f64, f64), String> {
    // 1. Closed 4-bar planar linkage loop closure
    let (loop_model, coupler) = build_kamino_four_bar_model()?;
    let mut s0 = NewtonState::allocate_for(&loop_model);
    let mut s1 = NewtonState::allocate_for(&loop_model);
    let ctrl = NewtonControl::zero_for(&loop_model);
    let empty_contacts = ContactsBuffer::new();
    let mut loop_solver = KaminoSolverRs::new(KaminoConfig::default());

    let init_coupler_x = s0.body_pose[coupler].pos.x();
    let mut max_anchor_err = 0.0_f64;
    let mut max_swing_dx = 0.0_f64;
    let mut loop_finite = true;
    for _ in 0..400 {
        let stats = loop_solver.step(&loop_model, &s0, &mut s1, &ctrl, &empty_contacts, 0.005)?;
        loop_finite &= stats.kinetic_energy.is_finite();
        s0.swap(&mut s1);
        loop_finite &= s0.is_finite();
        for j in &loop_model.joints {
            if let Some(bb) = j.body_b {
                let pa = s0.body_pose[j.body_a].transform_point(j.local_anchor_a);
                let pb = s0.body_pose[bb].transform_point(j.local_anchor_b);
                max_anchor_err = max_anchor_err.max((pb - pa).norm());
            }
        }
        max_swing_dx = max_swing_dx.max((s0.body_pose[coupler].pos.x() - init_coupler_x).abs());
    }
    let loop_ok = loop_finite && max_swing_dx > 0.1 && max_anchor_err < 1e-4;

    // 2. Torque-free asymmetric body angular momentum conservation
    let mut gb = NewtonModelBuilder::new();
    let gw = gb.add_world(Vec3::ZERO);
    gb.add_body(NewtonBodySpec {
        world_id: gw,
        name: "asymmetric_top".to_string(),
        mass: 1.0,
        i_body: [1.0, 2.0, 3.0],
        initial_pose: Se3::IDENTITY,
        initial_vel: make_vec6(Vec3::ZERO, Vec3::new(1.0, 1.0, 0.5)),
        linear_damping: 0.0,
        angular_damping: 0.0,
        ..NewtonBodySpec::default()
    });
    let top_model = gb.finalize()?;
    let mut t0 = NewtonState::allocate_for(&top_model);
    let mut t1 = NewtonState::allocate_for(&top_model);
    let top_ctrl = NewtonControl::zero_for(&top_model);
    let mut gyro_solver = KaminoSolverRs::new(KaminoConfig {
        use_gyroscopic: true,
        ..KaminoConfig::default()
    });

    let (_, l0) = t0.total_rigid_momentum(&top_model);
    let l0_norm = l0.norm();
    let ke0 = t0.total_rigid_kinetic_energy(&top_model);
    for _ in 0..200 {
        gyro_solver.step(&top_model, &t0, &mut t1, &top_ctrl, &empty_contacts, 0.01)?;
        t0.swap(&mut t1);
    }
    let (_, l_end) = t0.total_rigid_momentum(&top_model);
    let ke_end = t0.total_rigid_kinetic_energy(&top_model);
    let rel_l_err = if l0_norm > 0.0 {
        (l_end.norm() - l0_norm).abs() / l0_norm
    } else {
        f64::INFINITY
    };
    let rel_ke_err = if ke0 > 0.0 {
        (ke_end - ke0).abs() / ke0
    } else {
        f64::INFINITY
    };
    let rot_angle = t0.body_pose[0].rot.log().norm();
    let gyro_ok = t0.is_finite() && rot_angle > 0.5 && rel_l_err < 1e-5 && rel_ke_err < 1e-5;

    Ok((
        loop_ok && gyro_ok,
        max_anchor_err,
        max_swing_dx,
        rel_l_err,
        rel_ke_err,
    ))
}

type ImplicitMpmCheckOut = (bool, f64, f64, f64, &'static str, Option<String>);

fn check_implicit_mpm(
    cuda_rt: Option<&Arc<NvrtcCudaRuntime>>,
    fp64: bool,
) -> Result<ImplicitMpmCheckOut, String> {
    // 1. Stiff column CFL > 4 stability (20 steps)
    let e = 5.0e5_f64;
    let nu = 0.25_f64;
    let rho = 1600.0_f64;
    let dx = 0.02_f64;
    let dt = 0.005_f64;
    let (mu, lam) = lame_from_e_nu(e, nu);
    let c_p = ((lam + 2.0 * mu) / rho).sqrt();
    let cfl = c_p * dt / dx;

    let col_model = build_implicit_mpm_column_model(e, nu, rho)?;
    let mut s_in = NewtonState::allocate_for(&col_model);
    let mut s_out = NewtonState::allocate_for(&col_model);
    let ctrl = NewtonControl::zero_for(&col_model);
    let contacts = ContactsBuffer::new();
    let mut col_solver = ImplicitMpmSolverRs::new(ImplicitMpmConfig {
        dx,
        substeps: 1,
        newton_iters: 3,
        pcg_iters: 25,
        pcg_tol: 1e-6,
        damping: 0.5,
        ground_z: 0.0,
        ground_mu: 0.6,
        rigid_mu: 0.5,
        max_active_nodes: 500_000,
        enforce_ground: true,
        advance_rigid_poses: false,
    });
    let mut col_res_finite = true;
    for _ in 0..20 {
        let stats = col_solver.step(&col_model, &s_in, &mut s_out, &ctrl, &contacts, dt)?;
        col_res_finite &= stats.primal_residual.is_finite();
        s_in.swap(&mut s_out);
    }
    let min_z = s_in
        .particle_pos
        .iter()
        .map(|p| p.z())
        .fold(f64::INFINITY, f64::min);
    let max_z = s_in
        .particle_pos
        .iter()
        .map(|p| p.z())
        .fold(f64::NEG_INFINITY, f64::max);
    let col_ok =
        cfl > 4.0 && col_res_finite && s_in.is_finite() && min_z >= -1e-9 && max_z > 0.02 && max_z < 0.25;

    // 2. Zero-G rigid-sphere / MPM 2-way momentum conservation
    let m_body = 2.0_f64;
    let radius = 0.06_f64;
    let inertia = 0.4 * m_body * radius * radius;
    let mut mb = NewtonModelBuilder::new();
    let mw = mb.add_world(Vec3::ZERO);
    let mat_id = mb.add_material(PipelineMaterial::default());
    let body_id = mb.add_body(NewtonBodySpec {
        world_id: mw,
        name: "sphere".to_string(),
        mass: m_body,
        i_body: [inertia; 3],
        initial_pose: Se3::new(Vec3::ZERO, Quat::IDENTITY),
        initial_vel: make_vec6(Vec3::ZERO, Vec3::ZERO),
        is_static: false,
        linear_damping: 0.0,
        angular_damping: 0.0,
    });
    mb.add_collider(PipelineCollider {
        body_id,
        world_id: mw,
        shape: NpShape::sphere(radius),
        local_pose: Se3::IDENTITY,
        filter: CollisionGroupMask::default(),
        material_id: mat_id,
        is_static: false,
        margin: 0.0,
        friction_axis_local: None,
    });
    let mut positions = Vec::with_capacity(27);
    for ix in 0..3 {
        for iy in 0..3 {
            for iz in 0..3 {
                positions.push(Vec3::new(
                    0.025 + f64::from(ix) * 0.01,
                    0.020 + f64::from(iy) * 0.008,
                    -0.010 + f64::from(iz) * 0.008,
                ));
            }
        }
    }
    mb.add_mpm_cloud(NewtonMpmCloudSpec {
        world_id: mw,
        name: "cluster".to_string(),
        positions,
        volumes: vec![0.01_f64.powi(3); 27],
        density: 1200.0,
        material: MpmMaterialCfg::corotated(5.0e4, 0.30),
    });
    let mom_model = mb.finalize()?;
    let mut ms_in = NewtonState::allocate_for(&mom_model);
    let mut ms_out = NewtonState::allocate_for(&mom_model);
    for v in &mut ms_in.particle_vel {
        *v = Vec3::new(-2.0, 0.35, -0.15);
    }
    let m_ctrl = NewtonControl::zero_for(&mom_model);
    let mut mom_solver = ImplicitMpmSolverRs::new(ImplicitMpmConfig {
        dx: 0.02,
        substeps: 1,
        newton_iters: 2,
        pcg_iters: 25,
        pcg_tol: 1e-8,
        damping: 0.0,
        ground_z: -10.0,
        ground_mu: 0.0,
        rigid_mu: 0.5,
        max_active_nodes: 500_000,
        enforce_ground: false,
        advance_rigid_poses: false,
    });
    let (p_before, l_before) = mom_solver.total_momentum(&mom_model, &ms_in);
    let mom_stats = mom_solver.step(&mom_model, &ms_in, &mut ms_out, &m_ctrl, &contacts, 0.002)?;
    let (p_after, l_after) = mom_solver.total_momentum(&mom_model, &ms_out);
    let (vb_out, wb_out) = vec6_lin_ang(ms_out.body_vel[0]);
    let lin_mom_err = (p_after - p_before).norm();
    let ang_mom_err = (l_after - l_before).norm();
    let mom_ok = mom_stats.n_contacts > 0
        && vb_out.norm() > 1e-4
        && wb_out.norm() > 1e-4
        && lin_mom_err < 1e-10
        && ang_mom_err < 1e-10;

    // 3. Optional GPU RustImplicitMpmGpu compile/step check
    let (gpu_ok, gpu_status, gpu_err) = match cuda_rt {
        None => (true, "skipped", None),
        Some(rt) => {
            let res = (|| -> Result<(), String> {
                let mut pos = Vec::with_capacity(64);
                for ix in 0..4 {
                    for iy in 0..4 {
                        for iz in 0..4 {
                            pos.push(Vec3::new(
                                0.08 + f64::from(ix) * 0.015,
                                0.08 + f64::from(iy) * 0.015,
                                0.04 + f64::from(iz) * 0.015,
                            ));
                        }
                    }
                }
                let n = pos.len();
                let vel = vec![Vec3::ZERO; n];
                let f = vec![Mat3::IDENTITY; n];
                let c = vec![Mat3::ZERO; n];
                let vc = vec![0.0_f64; n];
                let mass = vec![1600.0 * 0.015_f64.powi(3); n];
                let vol = vec![0.015_f64.powi(3); n];

                let gpu = RustImplicitMpmGpu::new(Arc::clone(rt), fp64, n, [16, 16, 16], dx)?;
                gpu.upload_particles(&pos, &vel, &f, &c, &vc, &mass, &vol)?;
                let gpu_cfg = ImplicitMpmConfig {
                    dx,
                    substeps: 1,
                    newton_iters: 2,
                    pcg_iters: 20,
                    pcg_tol: 1e-6,
                    damping: 0.5,
                    ground_z: 0.0,
                    ground_mu: 0.6,
                    rigid_mu: 0.5,
                    max_active_nodes: 500_000,
                    enforce_ground: true,
                    advance_rigid_poses: false,
                };
                let mat = MpmMaterialCfg::drucker_prager(e, nu, 32.0, 0.005);
                for _ in 0..5 {
                    let _ = gpu.step(&gpu_cfg, &mat, Vec3::new(0.0, 0.0, -9.81), 0.005)?;
                }
                let mut out_pos = vec![Vec3::ZERO; n];
                let mut out_vel = vec![Vec3::ZERO; n];
                let mut out_f = vec![Mat3::IDENTITY; n];
                let mut out_c = vec![Mat3::ZERO; n];
                let mut out_vc = vec![0.0_f64; n];
                let mut out_jp = vec![1.0_f64; n];
                gpu.download_particles(
                    &mut out_pos,
                    &mut out_vel,
                    &mut out_f,
                    &mut out_c,
                    &mut out_vc,
                    &mut out_jp,
                )?;
                let z_tol = if fp64 { -1e-9 } else { -1e-6 };
                for idx in 0..n {
                    if !out_pos[idx].x().is_finite()
                        || !out_pos[idx].y().is_finite()
                        || !out_pos[idx].z().is_finite()
                        || out_pos[idx].z() < z_tol
                        || !out_vel[idx].x().is_finite()
                        || !out_vel[idx].y().is_finite()
                        || !out_vel[idx].z().is_finite()
                        || !out_jp[idx].is_finite()
                        || out_jp[idx] <= 0.0
                    {
                        return Err(format!("implicit_mpm GPU non-finite/invalid particle {idx}"));
                    }
                }
                Ok(())
            })();
            match res {
                Ok(()) => (true, "ok", None),
                Err(err) => (false, "fail", Some(format!("implicit_mpm_gpu: {err}"))),
            }
        }
    };

    Ok((
        col_ok && mom_ok && gpu_ok,
        cfl,
        lin_mom_err,
        ang_mom_err,
        gpu_status,
        gpu_err,
    ))
}

fn check_vbd_cable(
    cuda_rt: Option<&Arc<NvrtcCudaRuntime>>,
    fp64: bool,
) -> Result<(bool, f64, f64, &'static str, Option<String>), String> {
    // 1. Euler-Bernoulli cantilever tip deflection (E = 2e9 Pa, < 5% error)
    let l_tot = 0.5_f64;
    let n_seg = 16usize;
    let h = l_tot / (n_seg as f64);
    let r = 0.005_f64;
    let e_mod = 2.0e9_f64;
    let rho = 1200.0_f64;
    let g = 9.81_f64;
    let cant_model = build_vbd_cantilever_model()?;
    let mut s_in = NewtonState::allocate_for(&cant_model);
    let mut s_out = NewtonState::allocate_for(&cant_model);
    let ctrl = NewtonControl::zero_for(&cant_model);
    let contacts = ContactsBuffer::new();
    let mut cant_solver = VbdUnifiedSolverRs::new(VbdCableConfig {
        substeps: 4,
        vbd_iters: 40,
        chebyshev_rho: 0.8,
        self_collision: false,
        enforce_ground: false,
        enable_twist: false,
        ..VbdCableConfig::default()
    });
    let mut cant_conv = true;
    for _ in 0..150 {
        let stats = cant_solver.step(&cant_model, &s_in, &mut s_out, &ctrl, &contacts, 0.002)?;
        cant_conv &= stats.converged;
        s_in.swap(&mut s_out);
    }
    let area = std::f64::consts::PI * r * r;
    let i_area = std::f64::consts::PI * r * r * r * r * 0.25;
    let q = rho * area * g;
    let l_eff = ((n_seg as f64) - 0.5) * h;
    let w_ana = q * l_eff.powi(4) / (8.0 * e_mod * i_area);
    let w_sim = 1.0 - s_in.cable_pos[n_seg].z();
    let cant_rel_err = (w_sim - w_ana).abs() / w_ana;
    let cant_ok = cant_conv && cant_rel_err < 0.05;

    // 2. Cable-cable self-collision separation (>= 0.85 * (r_a + r_b))
    let sc_r = 0.01_f64;
    let sc_n = 6usize;
    let cable_a_verts: Vec<Vec3> = (0..=sc_n)
        .map(|k| Vec3::new(-0.3 + 0.6 * (k as f64) / (sc_n as f64), 0.0, 0.515))
        .collect();
    let cable_b_verts: Vec<Vec3> = (0..=sc_n)
        .map(|k| Vec3::new(0.0, -0.3 + 0.6 * (k as f64) / (sc_n as f64), 0.485))
        .collect();
    let mut sb = NewtonModelBuilder::new();
    let sw = sb.add_world(Vec3::new(0.0, 0.0, -25.0));
    sb.add_cable(NewtonCableSpec {
        world_id: sw,
        name: "cable_x".to_string(),
        vertices: cable_a_verts,
        radius: sc_r,
        density: 1200.0,
        youngs_modulus: 2.0e7,
        shear_modulus: 8.0e6,
        damping: 6.0,
        pinned_vertices: Vec::new(),
        body_attachments: Vec::new(),
        rest_curvature: false,
        bending_stiffness_scale: None,
    });
    sb.add_cable(NewtonCableSpec {
        world_id: sw,
        name: "cable_y".to_string(),
        vertices: cable_b_verts,
        radius: sc_r,
        density: 1200.0,
        youngs_modulus: 2.0e7,
        shear_modulus: 8.0e6,
        damping: 6.0,
        pinned_vertices: vec![0, sc_n],
        body_attachments: Vec::new(),
        rest_curvature: false,
        bending_stiffness_scale: None,
    });
    let sc_model = sb.finalize()?;
    let mut sc_in = NewtonState::allocate_for(&sc_model);
    let mut sc_out = NewtonState::allocate_for(&sc_model);
    let sc_ctrl = NewtonControl::zero_for(&sc_model);
    let mut sc_solver = VbdUnifiedSolverRs::new(VbdCableConfig {
        substeps: 8,
        vbd_iters: 25,
        chebyshev_rho: 0.7,
        contact_k: 2.0e4,
        contact_c: 40.0,
        contact_mu: 0.4,
        self_collision: true,
        enforce_ground: false,
        enable_twist: true,
        ..VbdCableConfig::default()
    });
    let r_sum = 2.0 * sc_r;
    let mut min_dist_seen = f64::INFINITY;
    let mut sc_conv = true;
    for _ in 0..120 {
        let stats = sc_solver.step(&sc_model, &sc_in, &mut sc_out, &sc_ctrl, &contacts, 0.002)?;
        sc_conv &= stats.converged;
        sc_in.swap(&mut sc_out);
        for ea in 0..sc_n {
            let (a0, a1) = sc_model.cable_edge_pairs[ea];
            for eb in sc_n..(2 * sc_n) {
                let (b0, b1) = sc_model.cable_edge_pairs[eb];
                let d = segment_segment_distance(
                    sc_in.cable_pos[a0],
                    sc_in.cable_pos[a1],
                    sc_in.cable_pos[b0],
                    sc_in.cable_pos[b1],
                )
                .dist;
                if d < min_dist_seen {
                    min_dist_seen = d;
                }
            }
        }
    }
    let sep_ratio = min_dist_seen / r_sum;
    let sc_ok = sc_conv
        && min_dist_seen < 1.15 * r_sum
        && min_dist_seen >= 0.85 * r_sum
        && sc_in.cable_pos[sc_n / 2].z() > sc_in.cable_pos[sc_n + 1 + sc_n / 2].z();

    // 3. Optional GPU RustVbdCableGpu compile/step check
    let (gpu_ok, gpu_status, gpu_err) = match cuda_rt {
        None => (true, "skipped", None),
        Some(rt) => {
            let res = (|| -> Result<(), String> {
                let gn = 12usize;
                let gh = 0.5 / (gn as f64);
                let gverts: Vec<Vec3> = (0..=gn)
                    .map(|k| Vec3::new((k as f64) * gh, 0.0, 0.5))
                    .collect();
                let mut gb = NewtonModelBuilder::new();
                let gw = gb.add_world(Vec3::new(0.0, 0.0, -9.81));
                gb.add_cable(NewtonCableSpec {
                    world_id: gw,
                    name: "gpu_cable".to_string(),
                    vertices: gverts,
                    radius: 0.005,
                    density: 1200.0,
                    youngs_modulus: 2.0e7,
                    shear_modulus: 8.0e6,
                    damping: 2.0,
                    pinned_vertices: vec![0, 1],
                    body_attachments: Vec::new(),
                    rest_curvature: false,
                    bending_stiffness_scale: None,
                });
                let g_model = gb.finalize()?;
                let mut g_state = NewtonState::allocate_for(&g_model);
                let gpu_cfg = VbdCableConfig {
                    substeps: 4,
                    vbd_iters: 16,
                    chebyshev_rho: 0.7,
                    enforce_ground: true,
                    ground_z: 0.0,
                    ..VbdCableConfig::default()
                };
                let mut gpu = RustVbdCableGpu::new(Arc::clone(rt), gpu_cfg, fp64)?;
                gpu.upload_model(&g_model, &g_state)?;
                for _ in 0..5 {
                    gpu.step_gpu(Vec3::new(0.0, 0.0, -9.81), 0.002, 2.0)?;
                }
                gpu.download_state(&mut g_state)?;
                let pin_tol = if fp64 { 1e-12 } else { 1e-6 };
                for (idx, p) in g_state.cable_pos.iter().enumerate() {
                    if !p.x().is_finite() || !p.y().is_finite() || !p.z().is_finite() {
                        return Err(format!("vbd_cable GPU non-finite vertex {idx}"));
                    }
                }
                if g_state.cable_pos[gn].z() >= 0.5 {
                    return Err("vbd_cable GPU free tip did not sag under gravity".to_string());
                }
                if (g_state.cable_pos[0] - g_model.cable_init_pos[0]).norm() >= pin_tol {
                    return Err("vbd_cable GPU pinned root drifted".to_string());
                }
                Ok(())
            })();
            match res {
                Ok(()) => (true, "ok", None),
                Err(err) => (false, "fail", Some(format!("vbd_cable_gpu: {err}"))),
            }
        }
    };

    Ok((
        cant_ok && sc_ok && gpu_ok,
        cant_rel_err,
        sep_ratio,
        gpu_status,
        gpu_err,
    ))
}

fn check_coupled_hetero() -> Result<(bool, u64, f64), String> {
    let model = build_coupled_hetero_model()?;
    let mut s0 = NewtonState::allocate_for(&model);
    let mut s1 = NewtonState::allocate_for(&model);
    let ctrl = NewtonControl::zero_for(&model);
    let mut coupled = CoupledMultiSolver::new(
        model.build_collision_pipeline(0.25),
        build_coupled_hetero_solvers(),
    );
    let dt = 0.002_f64;
    let n_steps = 10u64;
    let mut stats_ok = true;
    for _ in 0..n_steps {
        let stats = coupled.step_coupled(&model, &mut s0, &mut s1, &ctrl, dt)?;
        stats_ok &= stats.len() == 3;
    }
    let expected_t = (n_steps as f64) * dt;
    let time_err = (s0.time - expected_t).abs();
    let ok = stats_ok && s0.is_finite() && s0.step_count == n_steps && time_err < 1e-12;
    Ok((ok, s0.step_count, time_err))
}

fn cmd_newton_check(args: &[String]) -> Result<(), String> {
    let mut json_out = false;
    let mut fp64 = false;
    for arg in args {
        match arg.as_str() {
            "--json" => json_out = true,
            "--fp64" => fp64 = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
    }

    let cuda_init = NvrtcCudaRuntime::init(0, &[]).map(Arc::new);
    let (cuda_opt, mut gpu_notes): (Option<Arc<NvrtcCudaRuntime>>, Vec<String>) = match cuda_init {
        Ok(rt) => (Some(rt), Vec::new()),
        Err(e) => (None, vec![format!("CUDA unavailable (skipped GPU checks): {e}")]),
    };

    let (pipeline_ok, pipeline_pair_tests, pipeline_plane_pen_m) = check_pipeline();
    let (kamino_ok, kamino_loop_err_m, kamino_loop_swing_m, kamino_ang_mom_drift, kamino_ke_drift) =
        check_kamino()?;
    let (
        implicit_mpm_ok,
        implicit_mpm_cfl,
        implicit_mpm_lin_mom_err,
        implicit_mpm_ang_mom_err,
        implicit_mpm_gpu_status,
        mpm_gpu_err,
    ) = check_implicit_mpm(cuda_opt.as_ref(), fp64)?;
    if let Some(err) = mpm_gpu_err {
        gpu_notes.push(err);
    }
    let (
        vbd_cable_ok,
        vbd_cantilever_rel_err,
        vbd_self_col_min_ratio,
        vbd_cable_gpu_status,
        vbd_gpu_err,
    ) = check_vbd_cable(cuda_opt.as_ref(), fp64)?;
    if let Some(err) = vbd_gpu_err {
        gpu_notes.push(err);
    }
    let (coupled_hetero_ok, coupled_hetero_steps, coupled_hetero_time_err_s) =
        check_coupled_hetero()?;

    let all_ok = pipeline_ok && kamino_ok && implicit_mpm_ok && vbd_cable_ok && coupled_hetero_ok;
    let gpu_error = if gpu_notes.is_empty() {
        None
    } else {
        Some(gpu_notes.join("; "))
    };

    let report = NewtonCheckReport {
        zero_python: true,
        fp64,
        all_ok,
        pipeline_ok,
        pipeline_pair_tests,
        pipeline_plane_pen_m,
        kamino_ok,
        kamino_loop_err_m,
        kamino_loop_swing_m,
        kamino_ang_mom_drift,
        kamino_ke_drift,
        implicit_mpm_ok,
        implicit_mpm_cfl,
        implicit_mpm_lin_mom_err,
        implicit_mpm_ang_mom_err,
        implicit_mpm_gpu_status: implicit_mpm_gpu_status.to_string(),
        vbd_cable_ok,
        vbd_cantilever_rel_err,
        vbd_self_col_min_ratio,
        vbd_cable_gpu_status: vbd_cable_gpu_status.to_string(),
        coupled_hetero_ok,
        coupled_hetero_steps,
        coupled_hetero_time_err_s,
        gpu_error,
    };

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "fg-cli newton-check | all_ok={} (fp64={}) | pipeline={} (pairs={} pen={:.4}m) | kamino={} (loop={:.2e}m swing={:.3}m L_drift={:.2e} KE_drift={:.2e}) | implicit_mpm={} (cfl={:.2} p_err={:.2e} L_err={:.2e} gpu={}) | vbd_cable={} (cant_err={:.2}% sep_ratio={:.3} gpu={}) | coupled_hetero={} (steps={} t_err={:.2e})",
            report.all_ok,
            report.fp64,
            report.pipeline_ok,
            report.pipeline_pair_tests,
            report.pipeline_plane_pen_m,
            report.kamino_ok,
            report.kamino_loop_err_m,
            report.kamino_loop_swing_m,
            report.kamino_ang_mom_drift,
            report.kamino_ke_drift,
            report.implicit_mpm_ok,
            report.implicit_mpm_cfl,
            report.implicit_mpm_lin_mom_err,
            report.implicit_mpm_ang_mom_err,
            report.implicit_mpm_gpu_status,
            report.vbd_cable_ok,
            report.vbd_cantilever_rel_err * 100.0,
            report.vbd_self_col_min_ratio,
            report.vbd_cable_gpu_status,
            report.coupled_hetero_ok,
            report.coupled_hetero_steps,
            report.coupled_hetero_time_err_s,
        );
        if let Some(err) = &report.gpu_error {
            println!("  gpu_note: {err}");
        }
    }
    if !all_ok {
        return Err("one or more newton-check validations failed".to_string());
    }
    Ok(())
}

#[derive(Serialize)]
struct NewtonBenchEntry {
    mode: String,
    iters: usize,
    elapsed_ms: f64,
    steps_per_s: f64,
    us_per_iter: f64,
    note: String,
}

fn newton_bench_pipeline(iters: usize) -> NewtonBenchEntry {
    let n_worlds = 2usize;
    let spheres_per_world = 64usize;
    let mut colliders = Vec::with_capacity(n_worlds * (1 + spheres_per_world));
    let mut poses = Vec::with_capacity(n_worlds * (1 + spheres_per_world));
    let mut next_body = 0usize;
    for w in 0..n_worlds {
        colliders.push(PipelineCollider {
            body_id: next_body,
            world_id: w,
            shape: NpShape::plane(Vec3::EZ, 0.0),
            is_static: true,
            ..PipelineCollider::default()
        });
        poses.push(Se3::IDENTITY);
        next_body += 1;
        for ix in 0..4 {
            for iy in 0..4 {
                for iz in 0..4 {
                    colliders.push(PipelineCollider {
                        body_id: next_body,
                        world_id: w,
                        shape: NpShape::sphere(0.06),
                        ..PipelineCollider::default()
                    });
                    poses.push(Se3::new(
                        Vec3::new(
                            f64::from(ix) * 0.11,
                            f64::from(iy) * 0.11,
                            0.05 + f64::from(iz) * 0.11,
                        ),
                        Quat::IDENTITY,
                    ));
                    next_body += 1;
                }
            }
        }
    }
    let mut pipe = CollisionPipeline::new(
        n_worlds,
        0.25,
        CollisionFilter::new(),
        vec![PipelineMaterial::default()],
        colliders,
    );
    let mut buf = ContactsBuffer::new();
    pipe.collide_into(&poses, &mut buf);
    let t0 = Instant::now();
    let mut contacts_acc = 0usize;
    for _ in 0..iters {
        pipe.collide_into(&poses, &mut buf);
        contacts_acc += buf.contacts.len();
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    NewtonBenchEntry {
        mode: "pipeline".into(),
        iters,
        elapsed_ms: elapsed_s * 1e3,
        steps_per_s: (iters as f64) / elapsed_s,
        us_per_iter: elapsed_s * 1e6 / (iters as f64),
        note: format!(
            "2 worlds x (plane + 64 spheres), avg_contacts={:.1}",
            (contacts_acc as f64) / (iters as f64)
        ),
    }
}

fn newton_bench_kamino(iters: usize) -> Result<NewtonBenchEntry, String> {
    let (model, _) = build_kamino_four_bar_model()?;
    let mut s0 = NewtonState::allocate_for(&model);
    let mut s1 = NewtonState::allocate_for(&model);
    let ctrl = NewtonControl::zero_for(&model);
    let contacts = ContactsBuffer::new();
    let mut solver = KaminoSolverRs::new(KaminoConfig::default());
    let _ = solver.step(&model, &s0, &mut s1, &ctrl, &contacts, 0.005)?;
    s0.swap(&mut s1);
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = solver.step(&model, &s0, &mut s1, &ctrl, &contacts, 0.005)?;
        s0.swap(&mut s1);
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    Ok(NewtonBenchEntry {
        mode: "kamino".into(),
        iters,
        elapsed_ms: elapsed_s * 1e3,
        steps_per_s: (iters as f64) / elapsed_s,
        us_per_iter: elapsed_s * 1e6 / (iters as f64),
        note: format!("4-bar closed-loop (4 bodies, 4 rev joints), t={:.3}s", s0.time),
    })
}

fn newton_bench_implicit_mpm(iters: usize) -> Result<NewtonBenchEntry, String> {
    let model = build_implicit_mpm_column_model(5.0e5, 0.25, 1600.0)?;
    let mut s0 = NewtonState::allocate_for(&model);
    let mut s1 = NewtonState::allocate_for(&model);
    let ctrl = NewtonControl::zero_for(&model);
    let contacts = ContactsBuffer::new();
    let mut solver = ImplicitMpmSolverRs::new(ImplicitMpmConfig {
        dx: 0.02,
        substeps: 1,
        newton_iters: 3,
        pcg_iters: 25,
        pcg_tol: 1e-6,
        damping: 0.5,
        ground_z: 0.0,
        ground_mu: 0.6,
        rigid_mu: 0.5,
        max_active_nodes: 500_000,
        enforce_ground: true,
        advance_rigid_poses: false,
    });
    let _ = solver.step(&model, &s0, &mut s1, &ctrl, &contacts, 0.005)?;
    s0.swap(&mut s1);
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = solver.step(&model, &s0, &mut s1, &ctrl, &contacts, 0.005)?;
        s0.swap(&mut s1);
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    Ok(NewtonBenchEntry {
        mode: "implicit_mpm".into(),
        iters,
        elapsed_ms: elapsed_s * 1e3,
        steps_per_s: (iters as f64) / elapsed_s,
        us_per_iter: elapsed_s * 1e6 / (iters as f64),
        note: format!("72-particle stiff column (CFL>4), t={:.3}s", s0.time),
    })
}

fn newton_bench_vbd_cable(iters: usize) -> Result<NewtonBenchEntry, String> {
    let model = build_vbd_cantilever_model()?;
    let mut s0 = NewtonState::allocate_for(&model);
    let mut s1 = NewtonState::allocate_for(&model);
    let ctrl = NewtonControl::zero_for(&model);
    let contacts = ContactsBuffer::new();
    let mut solver = VbdUnifiedSolverRs::new(VbdCableConfig {
        substeps: 4,
        vbd_iters: 40,
        chebyshev_rho: 0.8,
        self_collision: false,
        enforce_ground: false,
        enable_twist: false,
        ..VbdCableConfig::default()
    });
    let _ = solver.step(&model, &s0, &mut s1, &ctrl, &contacts, 0.002)?;
    s0.swap(&mut s1);
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = solver.step(&model, &s0, &mut s1, &ctrl, &contacts, 0.002)?;
        s0.swap(&mut s1);
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    Ok(NewtonBenchEntry {
        mode: "vbd_cable".into(),
        iters,
        elapsed_ms: elapsed_s * 1e3,
        steps_per_s: (iters as f64) / elapsed_s,
        us_per_iter: elapsed_s * 1e6 / (iters as f64),
        note: format!(
            "16-seg cantilever sub=4 iters=40, tip_z={:.4}m",
            s0.cable_pos[16].z()
        ),
    })
}

fn newton_bench_coupled_hetero(iters: usize) -> Result<NewtonBenchEntry, String> {
    let model = build_coupled_hetero_model()?;
    let mut s0 = NewtonState::allocate_for(&model);
    let mut s1 = NewtonState::allocate_for(&model);
    let ctrl = NewtonControl::zero_for(&model);
    let mut coupled = CoupledMultiSolver::new(
        model.build_collision_pipeline(0.25),
        build_coupled_hetero_solvers(),
    );
    let _ = coupled.step_coupled(&model, &mut s0, &mut s1, &ctrl, 0.002)?;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = coupled.step_coupled(&model, &mut s0, &mut s1, &ctrl, 0.002)?;
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    Ok(NewtonBenchEntry {
        mode: "coupled_hetero".into(),
        iters,
        elapsed_ms: elapsed_s * 1e3,
        steps_per_s: (iters as f64) / elapsed_s,
        us_per_iter: elapsed_s * 1e6 / (iters as f64),
        note: format!(
            "2-world Kamino+VBD+ImplicitMPM, t={:.3}s steps={}",
            s0.time, s0.step_count
        ),
    })
}

fn cmd_newton_bench(args: &[String]) -> Result<(), String> {
    let mut iters: usize = 20;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .ok_or("missing --iters value")?
                    .parse()
                    .map_err(|_| "invalid --iters")?;
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    if iters == 0 {
        return Err("--iters must be >= 1".to_string());
    }

    let entries = vec![
        newton_bench_pipeline(iters),
        newton_bench_kamino(iters)?,
        newton_bench_implicit_mpm(iters)?,
        newton_bench_vbd_cable(iters)?,
        newton_bench_coupled_hetero(iters)?,
    ];

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&entries).map_err(|e| e.to_string())?
        );
    } else {
        for e in &entries {
            println!(
                "fg-cli newton-bench [{}] iters={} | {:.2} ms | {:.1} steps/s ({:.1} us/iter) | {}",
                e.mode, e.iters, e.elapsed_ms, e.steps_per_s, e.us_per_iter, e.note
            );
        }
    }
    Ok(())
}

#[derive(Serialize)]
struct NewtonV2TerrainCheck {
    terrain: String,
    ok: bool,
    steps: usize,
    time_s: f64,
    elapsed_ms: f64,
    forward_disp_m: f64,
    forward_speed_mps: f64,
    cot: f64,
    live_weight_n: f64,
    min_plate_z: f64,
    max_penetration_m: f64,
    max_tendon_tension_n: f64,
    cum_tendon_work_j: f64,
    n_contacts: usize,
    n_cable_verts: usize,
    n_mpm_particles: usize,
    is_finite: bool,
}

#[derive(Serialize)]
struct NewtonV2NeutralCheck {
    ok: bool,
    max_tendon_tension_n: f64,
    min_plate_z: f64,
    live_weight_n: f64,
    is_finite: bool,
}

#[derive(Serialize)]
struct NewtonV2HeteroBatchCheck {
    ok: bool,
    terrains: Vec<String>,
    elapsed_ms: f64,
    all_finite: bool,
    min_plate_z: f64,
}

#[derive(Serialize)]
struct NewtonV2CheckReport {
    zero_python: bool,
    steps: usize,
    all_ok: bool,
    neutral_check: NewtonV2NeutralCheck,
    terrains: Vec<NewtonV2TerrainCheck>,
    hetero_batch: Option<NewtonV2HeteroBatchCheck>,
}

fn format_v2_terrain_label(preset: NewtonV2TerrainPreset) -> String {
    match preset {
        NewtonV2TerrainPreset::InclinedRamp { slope_deg } => {
            format!("inclined_ramp:{slope_deg:.1}")
        }
        other => other.name().to_string(),
    }
}

fn v2_tele_is_ok(tele: &NewtonV2StepTelemetry) -> bool {
    tele.is_finite
        && tele.min_plate_z.is_finite()
        && tele.min_plate_z > -0.06
        && tele.cot.is_finite()
        && tele.cot >= 0.0
        && tele.cot < 1e4
}

fn cmd_newton_v2_check(args: &[String]) -> Result<(), String> {
    let mut terrain_arg = "all".to_string();
    let mut steps: usize = 20;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--terrain" => {
                i += 1;
                terrain_arg = args.get(i).ok_or("missing --terrain value")?.clone();
            }
            "--steps" => {
                i += 1;
                steps = args
                    .get(i)
                    .ok_or("missing --steps value")?
                    .parse()
                    .map_err(|_| "invalid --steps")?;
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    if steps == 0 {
        return Err("--steps must be >= 1".to_string());
    }

    let is_all = terrain_arg.trim().eq_ignore_ascii_case("all");
    let presets = if is_all {
        vec![
            NewtonV2TerrainPreset::RigidFloor,
            NewtonV2TerrainPreset::DrySand,
            NewtonV2TerrainPreset::WetSoil,
            NewtonV2TerrainPreset::SoftMud,
            NewtonV2TerrainPreset::SnowPack,
        ]
    } else {
        vec![NewtonV2TerrainPreset::from_name(&terrain_arg)?]
    };

    let dt = NewtonSerpWormV2Config::default().dt;

    let neutral_cfg = NewtonSerpWormV2Config {
        terrain: NewtonV2TerrainPreset::RigidFloor,
        rope_amp_deg: 0.0,
        yaw_amp_deg: 0.0,
        ..NewtonSerpWormV2Config::default()
    };
    let mut neutral_rig = NewtonSerpWormV2Rig::new(neutral_cfg)?;
    let neutral_tele = neutral_rig.run_steps(steps, dt)?;
    let neutral_check = NewtonV2NeutralCheck {
        ok: v2_tele_is_ok(&neutral_tele) && neutral_tele.max_tendon_tension_n == 0.0,
        max_tendon_tension_n: neutral_tele.max_tendon_tension_n,
        min_plate_z: neutral_tele.min_plate_z,
        live_weight_n: neutral_tele.live_weight_n,
        is_finite: neutral_tele.is_finite,
    };

    let mut terrain_checks = Vec::with_capacity(presets.len());
    for preset in presets {
        let cfg = NewtonSerpWormV2Config {
            terrain: preset,
            ..NewtonSerpWormV2Config::default()
        };
        let t0 = Instant::now();
        let mut rig = NewtonSerpWormV2Rig::new(cfg)?;
        let tele = rig.run_steps(steps, dt)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        terrain_checks.push(NewtonV2TerrainCheck {
            terrain: format_v2_terrain_label(preset),
            ok: v2_tele_is_ok(&tele),
            steps,
            time_s: tele.time,
            elapsed_ms,
            forward_disp_m: tele.forward_disp_m,
            forward_speed_mps: tele.forward_speed_mps,
            cot: tele.cot,
            live_weight_n: tele.live_weight_n,
            min_plate_z: tele.min_plate_z,
            max_penetration_m: tele.max_penetration_m,
            max_tendon_tension_n: tele.max_tendon_tension_n,
            cum_tendon_work_j: tele.cum_tendon_work_j,
            n_contacts: tele.n_contacts,
            n_cable_verts: tele.n_cable_verts,
            n_mpm_particles: tele.n_mpm_particles,
            is_finite: tele.is_finite,
        });
    }

    let hetero_batch = if is_all {
        let hetero_presets = [
            NewtonV2TerrainPreset::RigidFloor,
            NewtonV2TerrainPreset::DrySand,
            NewtonV2TerrainPreset::SoftMud,
        ];
        let hetero_cfgs: Vec<NewtonSerpWormV2Config> = hetero_presets
            .iter()
            .map(|&terrain| NewtonSerpWormV2Config {
                terrain,
                ..NewtonSerpWormV2Config::default()
            })
            .collect();
        let t0 = Instant::now();
        let res = run_serpworm_v2_hetero_batch(&hetero_cfgs, steps, dt)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let all_finite = res.iter().all(|t| t.is_finite);
        let min_plate_z = res
            .iter()
            .map(|t| t.min_plate_z)
            .fold(f64::INFINITY, f64::min);
        let mpm_split_ok = res.len() == 3
            && res[0].n_mpm_particles == 0
            && res[1].n_mpm_particles > 0
            && res[2].n_mpm_particles > 0;
        let ok = mpm_split_ok && res.iter().all(v2_tele_is_ok);
        Some(NewtonV2HeteroBatchCheck {
            ok,
            terrains: hetero_presets
                .iter()
                .map(|&p| format_v2_terrain_label(p))
                .collect(),
            elapsed_ms,
            all_finite,
            min_plate_z,
        })
    } else {
        None
    };

    let all_ok = neutral_check.ok
        && terrain_checks.iter().all(|c| c.ok)
        && hetero_batch.as_ref().is_none_or(|h| h.ok);

    let report = NewtonV2CheckReport {
        zero_python: true,
        steps,
        all_ok,
        neutral_check,
        terrains: terrain_checks,
        hetero_batch,
    };

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "fg-cli newton-v2-check | steps={} | all_ok={}",
            report.steps, report.all_ok
        );
        println!(
            "  [neutral_90deg] ok={} tension={:.4}N min_z={:.4}m weight={:.2}N finite={}",
            report.neutral_check.ok,
            report.neutral_check.max_tendon_tension_n,
            report.neutral_check.min_plate_z,
            report.neutral_check.live_weight_n,
            report.neutral_check.is_finite
        );
        for t in &report.terrains {
            println!(
                "  [{}] ok={} t={:.3}s disp={:.4}m spd={:.4}m/s cot={:.3} min_z={:.4}m pen={:.4}m tension={:.2}N mpm={} cables={} ({:.1}ms)",
                t.terrain,
                t.ok,
                t.time_s,
                t.forward_disp_m,
                t.forward_speed_mps,
                t.cot,
                t.min_plate_z,
                t.max_penetration_m,
                t.max_tendon_tension_n,
                t.n_mpm_particles,
                t.n_cable_verts,
                t.elapsed_ms
            );
        }
        if let Some(h) = &report.hetero_batch {
            println!(
                "  [hetero_batch] ok={} terrains={} all_finite={} min_z={:.4}m ({:.1}ms)",
                h.ok,
                h.terrains.join(","),
                h.all_finite,
                h.min_plate_z,
                h.elapsed_ms
            );
        }
    }
    if !all_ok {
        return Err("one or more newton-v2-check validations failed".to_string());
    }
    Ok(())
}

#[derive(Serialize)]
struct NewtonIftCheckResult {
    ok: bool,
    ramp_max_rel_err: f64,
    hinge_max_rel_err: f64,
    max_rel_err: f64,
    active_contacts: usize,
    active_motors: usize,
    elapsed_ms: f64,
}

#[derive(Serialize)]
struct NewtonParamSysIdCheck {
    name: String,
    ok: bool,
    true_value: f64,
    init_value: f64,
    recovered_value: f64,
    rel_err: f64,
    initial_loss: f64,
    final_loss: f64,
    loss_drop_pct: f64,
    iters_run: usize,
    converged: bool,
    elapsed_ms: f64,
}

#[derive(Serialize)]
struct NewtonSysIdCheckReport {
    zero_python: bool,
    all_ok: bool,
    kamino_ift: NewtonIftCheckResult,
    vbd_cable_e: NewtonParamSysIdCheck,
    mpm_sand_e: NewtonParamSysIdCheck,
}

fn sysid_box_inertia(mass: f64, half_extents: Vec3) -> [f64; 3] {
    let (hx, hy, hz) = (half_extents.x(), half_extents.y(), half_extents.z());
    [
        mass * (hy * hy + hz * hz) / 3.0,
        mass * (hx * hx + hz * hz) / 3.0,
        mass * (hx * hx + hy * hy) / 3.0,
    ]
}

fn sysid_mpm_com(state: &NewtonState, model: &NewtonModel) -> Option<Vec3> {
    let n = model.total_mpm_particles.min(state.particle_pos.len());
    if n == 0 {
        return None;
    }
    let mut sum_pos = Vec3::ZERO;
    let mut sum_mass = 0.0_f64;
    for p in 0..n {
        let mp = model.particle_mass.get(p).copied().unwrap_or(0.0);
        if mp.is_finite() && mp > 0.0 {
            sum_pos += state.particle_pos[p] * mp;
            sum_mass += mp;
        }
    }
    if sum_mass > 0.0 {
        Some(sum_pos / sum_mass)
    } else {
        let mean = state.particle_pos[..n]
            .iter()
            .fold(Vec3::ZERO, |acc, &p| acc + p)
            / (n as f64);
        Some(mean)
    }
}

fn check_kamino_ift_vs_fd() -> Result<NewtonIftCheckResult, String> {
    let t0 = Instant::now();
    let g = 9.81_f64;
    let slope_rad = 25.0_f64.to_radians();
    let q_slope = Quat::from_axis_angle(Vec3::EX, -slope_rad);
    let normal = q_slope.rotate(Vec3::EZ);
    let downhill = q_slope.rotate(Vec3::EY);
    let half_extents = Vec3::new(0.30, 0.20, 0.10);
    let mass = 2.0_f64;

    let mut b_ramp = NewtonModelBuilder::new();
    let w = b_ramp.add_world(Vec3::new(0.0, 0.0, -g));
    let mat = b_ramp.add_material(PipelineMaterial {
        mu_fwd: 0.15,
        mu_lat: 0.25,
        restitution: 0.0,
        ..PipelineMaterial::default()
    });
    let plane = b_ramp.add_body(NewtonBodySpec {
        world_id: w,
        name: "ramp".to_string(),
        mass: 0.0,
        i_body: [0.0; 3],
        initial_pose: Se3::new(Vec3::ZERO, q_slope),
        is_static: true,
        ..NewtonBodySpec::default()
    });
    let slider = b_ramp.add_body(NewtonBodySpec {
        world_id: w,
        name: "slider".to_string(),
        mass,
        i_body: sysid_box_inertia(mass, half_extents),
        initial_pose: Se3::new(normal * (half_extents.z() - 0.0005), q_slope),
        initial_vel: make_vec6(downhill * 0.25 + Vec3::EX * 0.05, Vec3::ZERO),
        ..NewtonBodySpec::default()
    });
    b_ramp.add_collider(PipelineCollider {
        body_id: plane,
        world_id: w,
        shape: NpShape::plane(Vec3::EZ, 0.0),
        material_id: mat,
        is_static: true,
        margin: 0.005,
        ..PipelineCollider::default()
    });
    b_ramp.add_collider(PipelineCollider {
        body_id: slider,
        world_id: w,
        shape: NpShape::box_shape(half_extents),
        material_id: mat,
        margin: 0.005,
        ..PipelineCollider::default()
    });
    let ramp_model = b_ramp.finalize()?;
    let ramp_state = NewtonState::allocate_for(&ramp_model);
    let ramp_ctrl = NewtonControl::zero_for(&ramp_model);
    let mut ramp_pipeline = ramp_model.build_collision_pipeline(0.5);
    let mut ramp_contacts = ContactsBuffer::new();
    ramp_pipeline.collide_into(&ramp_state.body_pose, &mut ramp_contacts);

    let kamino_cfg = KaminoConfig {
        substeps: 2,
        max_iters: 300,
        tol_primal: 1e-11,
        tol_dual: 1e-11,
        adaptive_rho: true,
        erp: 0.2,
        cfm: 1e-8,
        use_gyroscopic: true,
        ..KaminoConfig::default()
    };
    let ramp_loss = NewtonTrajectoryLoss {
        body_pos_targets: vec![(slider, Vec3::ZERO)],
        body_vel_targets: vec![(slider, Vec3::ZERO)],
        w_body_pos: 1.0,
        w_body_vel: 1.0,
        ..NewtonTrajectoryLoss::default()
    };
    let ramp_params = vec![
        NewtonDiffParam::MaterialMuFwd { material_id: mat },
        NewtonDiffParam::MaterialMuLat { material_id: mat },
        NewtonDiffParam::BodyMass { body_id: slider },
    ];
    let dt_ramp = 0.01_f64;

    let ift_ramp = kamino_active_set_ift_grad(
        &ramp_model,
        &ramp_state,
        &ramp_ctrl,
        &ramp_contacts,
        &kamino_cfg,
        &ramp_params,
        &ramp_loss,
        dt_ramp,
    )?;
    let ramp_spec = NewtonSolverSpec {
        cell_size: 0.5,
        kamino: Some(kamino_cfg.clone()),
        ..NewtonSolverSpec::default()
    };
    let (fd_ramp_loss, fd_ramp_grads) = compute_newton_trajectory_grad(
        &ramp_model,
        &ramp_state,
        &[ramp_ctrl],
        &ramp_spec,
        &ramp_params,
        &ramp_loss,
        dt_ramp,
        1,
        1e-4,
    )?;
    let mut ramp_max_rel_err = 0.0_f64;
    let mut ramp_grads_ok = ift_ramp.active_contacts >= 1
        && (ift_ramp.loss - fd_ramp_loss).abs() < 1e-10
        && ift_ramp.grads.len() == fd_ramp_grads.len();
    for ((param, &g_ift), &g_fd) in ramp_params
        .iter()
        .zip(ift_ramp.grads.iter())
        .zip(fd_ramp_grads.iter())
    {
        if !g_ift.is_finite() || !g_fd.is_finite() {
            ramp_grads_ok = false;
            continue;
        }
        if matches!(param, NewtonDiffParam::BodyMass { .. }) && g_fd.abs() <= 1e-6 {
            // Galileo equivalence: flat sliding under uniform gravity has dL/dm ≈ 0.
            if (g_ift - g_fd).abs() >= 1e-6 {
                ramp_grads_ok = false;
            }
            continue;
        }
        if g_fd.abs() <= 1e-6 {
            ramp_grads_ok = false;
            continue;
        }
        let rel = (g_ift - g_fd).abs() / g_fd.abs().max(1e-12);
        ramp_max_rel_err = ramp_max_rel_err.max(rel);
    }

    let mut b_hinge = NewtonModelBuilder::new();
    let wh = b_hinge.add_world(Vec3::new(0.0, 0.0, -g));
    let ground = b_hinge.add_body(NewtonBodySpec {
        world_id: wh,
        name: "ground".to_string(),
        mass: 0.0,
        i_body: [0.0; 3],
        is_static: true,
        ..NewtonBodySpec::default()
    });
    let arm = b_hinge.add_body(NewtonBodySpec {
        world_id: wh,
        name: "arm".to_string(),
        mass: 1.0,
        i_body: [0.05, 0.05, 0.05],
        initial_pose: Se3::new(Vec3::new(0.25, 0.0, 0.0), Quat::IDENTITY),
        ..NewtonBodySpec::default()
    });
    let hinge = b_hinge.add_joint(NewtonJointSpec {
        world_id: wh,
        name: "motor_hinge".to_string(),
        kind: NewtonJointKind::Revolute,
        body_a: ground,
        body_b: Some(arm),
        local_anchor_a: Vec3::ZERO,
        local_anchor_b: Vec3::new(-0.25, 0.0, 0.0),
        local_axis_a: Vec3::EY,
        local_axis_b: Vec3::EY,
        motor_kp: 20.0,
        motor_kd: 2.0,
        motor_max_force: 50.0,
        ..NewtonJointSpec::default()
    });
    let hinge_model = b_hinge.finalize()?;
    let hinge_state = NewtonState::allocate_for(&hinge_model);
    let mut hinge_ctrl = NewtonControl::zero_for(&hinge_model);
    hinge_ctrl.joint_target_pos[hinge] = 0.6;
    let empty_contacts = ContactsBuffer::new();
    let hinge_loss = NewtonTrajectoryLoss {
        body_pos_targets: vec![(arm, Vec3::new(0.0, 0.0, -0.25))],
        body_vel_targets: vec![(arm, Vec3::ZERO)],
        w_body_pos: 1.0,
        w_body_vel: 1.0,
        ..NewtonTrajectoryLoss::default()
    };
    let hinge_params = vec![
        NewtonDiffParam::JointMotorKp { joint_id: hinge },
        NewtonDiffParam::JointMotorKd { joint_id: hinge },
        NewtonDiffParam::BodyMass { body_id: arm },
    ];
    let dt_hinge = 0.01_f64;

    let ift_hinge = kamino_active_set_ift_grad(
        &hinge_model,
        &hinge_state,
        &hinge_ctrl,
        &empty_contacts,
        &kamino_cfg,
        &hinge_params,
        &hinge_loss,
        dt_hinge,
    )?;
    let hinge_spec = NewtonSolverSpec {
        cell_size: 0.5,
        kamino: Some(kamino_cfg),
        ..NewtonSolverSpec::default()
    };
    let (fd_hinge_loss, fd_hinge_grads) = compute_newton_trajectory_grad(
        &hinge_model,
        &hinge_state,
        &[hinge_ctrl],
        &hinge_spec,
        &hinge_params,
        &hinge_loss,
        dt_hinge,
        1,
        1e-4,
    )?;
    let mut hinge_max_rel_err = 0.0_f64;
    let mut hinge_grads_ok = ift_hinge.active_motors == 1
        && (ift_hinge.loss - fd_hinge_loss).abs() < 1e-10
        && ift_hinge.grads.len() == fd_hinge_grads.len();
    for (&g_ift, &g_fd) in ift_hinge.grads.iter().zip(fd_hinge_grads.iter()) {
        if !g_ift.is_finite() || !g_fd.is_finite() || g_fd.abs() <= 1e-6 {
            hinge_grads_ok = false;
            continue;
        }
        let rel = (g_ift - g_fd).abs() / g_fd.abs().max(1e-12);
        hinge_max_rel_err = hinge_max_rel_err.max(rel);
    }

    let max_rel_err = ramp_max_rel_err.max(hinge_max_rel_err);
    let ok = ramp_grads_ok && hinge_grads_ok && max_rel_err.is_finite() && max_rel_err < 1e-4;
    Ok(NewtonIftCheckResult {
        ok,
        ramp_max_rel_err,
        hinge_max_rel_err,
        max_rel_err,
        active_contacts: ift_ramp.active_contacts,
        active_motors: ift_hinge.active_motors,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

fn check_vbd_cable_sysid() -> Result<NewtonParamSysIdCheck, String> {
    let t0 = Instant::now();
    let l_tot = 0.5_f64;
    let n_seg = 10usize;
    let h = l_tot / (n_seg as f64);
    let e_true = 2.0e9_f64;
    let e_init = 1.0e9_f64;
    let verts: Vec<Vec3> = (0..=n_seg)
        .map(|i| Vec3::new((i as f64) * h, 0.0, 1.0))
        .collect();

    let build_model = |e_mod: f64| -> Result<NewtonModel, String> {
        let mut b = NewtonModelBuilder::new();
        let w = b.add_world(Vec3::new(0.0, 0.0, -9.81));
        b.add_cable(NewtonCableSpec {
            world_id: w,
            name: "cantilever".to_string(),
            vertices: verts.clone(),
            radius: 0.005,
            density: 1200.0,
            youngs_modulus: e_mod,
            shear_modulus: e_true / 2.6,
            damping: 40.0,
            pinned_vertices: vec![0, 1],
            body_attachments: Vec::new(),
            rest_curvature: false,
            bending_stiffness_scale: None,
        });
        b.finalize()
    };

    let solver_spec = NewtonSolverSpec {
        cell_size: 0.25,
        vbd_cable: Some(VbdCableConfig {
            substeps: 4,
            vbd_iters: 40,
            chebyshev_rho: 0.8,
            self_collision: false,
            enforce_ground: false,
            enable_twist: false,
            ..VbdCableConfig::default()
        }),
        ..NewtonSolverSpec::default()
    };
    let dt = 0.002_f64;
    let steps = 40usize;

    let true_model = build_model(e_true)?;
    let init_state = NewtonState::allocate_for(&true_model);
    let true_final = rollout_newton(&true_model, &init_state, &[], &solver_spec, dt, steps)?;
    let tip_ref = true_final.cable_pos[n_seg];

    let base_model = build_model(e_init)?;
    let params = vec![NewtonDiffParam::CableYoungsModulus { cable_id: 0 }];
    let targets = NewtonTrajectoryLoss {
        cable_pos_targets: vec![(n_seg, tip_ref)],
        w_cable_pos: 1.0e4,
        ..NewtonTrajectoryLoss::default()
    };
    let fit_cfg = NewtonSysIdConfig {
        lr: 0.15,
        max_iters: 30,
        fd_eps: 1e-3,
        param_bounds: vec![(1.0e8, 2.0e10)],
        use_log_space: true,
        tol_loss: 1e-10,
        ..NewtonSysIdConfig::default()
    };

    let res = NewtonSysIdOptimizer::fit(
        &base_model,
        &init_state,
        &[],
        &solver_spec,
        &params,
        &targets,
        dt,
        steps,
        &fit_cfg,
    )?;
    let recovered = res.recovered_params[0];
    let rel_err = (recovered - e_true).abs() / e_true;
    let loss_drop_pct = if res.initial_loss > 0.0 {
        (1.0 - res.final_loss / res.initial_loss) * 100.0
    } else {
        0.0
    };
    let ok = res.initial_loss > 0.0
        && res.final_loss < 0.01 * res.initial_loss
        && rel_err.is_finite()
        && rel_err < 0.02;

    Ok(NewtonParamSysIdCheck {
        name: "vbd_cable_E".to_string(),
        ok,
        true_value: e_true,
        init_value: e_init,
        recovered_value: recovered,
        rel_err,
        initial_loss: res.initial_loss,
        final_loss: res.final_loss,
        loss_drop_pct,
        iters_run: res.iters_run,
        converged: res.converged,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

fn check_mpm_sand_sysid() -> Result<NewtonParamSysIdCheck, String> {
    let t0 = Instant::now();
    let e_true = 4.0e5_f64;
    let e_init = 2.0e5_f64;
    let nu = 0.25_f64;
    let rho = 1800.0_f64;
    let dx = 0.04_f64;
    let spacing = 0.02_f64;

    let mut positions = Vec::with_capacity(24);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..6 {
                positions.push(Vec3::new(
                    0.03 + f64::from(ix) * spacing,
                    0.03 + f64::from(iy) * spacing,
                    0.01 + f64::from(iz) * spacing,
                ));
            }
        }
    }
    let vol_each = spacing.powi(3);

    let build_model = |e_mod: f64| -> Result<NewtonModel, String> {
        let mut b = NewtonModelBuilder::new();
        let w = b.add_world(Vec3::new(0.0, 0.0, -9.81));
        b.add_mpm_cloud(NewtonMpmCloudSpec {
            world_id: w,
            name: "sand_bed".to_string(),
            positions: positions.clone(),
            volumes: vec![vol_each; positions.len()],
            density: rho,
            material: MpmMaterialCfg::drucker_prager(e_mod, nu, 32.0, 0.005),
        });
        b.finalize()
    };

    let solver_spec = NewtonSolverSpec {
        cell_size: 0.25,
        implicit_mpm: Some(ImplicitMpmConfig {
            dx,
            substeps: 1,
            newton_iters: 4,
            pcg_iters: 40,
            pcg_tol: 1e-10,
            damping: 140.0,
            ground_z: 0.0,
            ground_mu: 0.6,
            enforce_ground: true,
            advance_rigid_poses: false,
            ..ImplicitMpmConfig::default()
        }),
        ..NewtonSolverSpec::default()
    };
    let dt = 0.004_f64;
    let steps = 12usize;

    let true_model = build_model(e_true)?;
    let init_state = NewtonState::allocate_for(&true_model);
    let true_final = rollout_newton(&true_model, &init_state, &[], &solver_spec, dt, steps)?;
    let com_ref =
        sysid_mpm_com(&true_final, &true_model).ok_or("empty MPM sand cloud in sysid check")?;

    let base_model = build_model(e_init)?;
    let params = vec![NewtonDiffParam::MpmYoungsModulus { cloud_id: 0 }];
    let targets = NewtonTrajectoryLoss {
        mpm_com_target: Some(com_ref),
        w_mpm_com: 1.0e8,
        ..NewtonTrajectoryLoss::default()
    };
    let fit_cfg = NewtonSysIdConfig {
        lr: 0.15,
        max_iters: 30,
        fd_eps: 1e-3,
        param_bounds: vec![(5.0e4, 2.0e6)],
        use_log_space: true,
        tol_loss: 1e-10,
        ..NewtonSysIdConfig::default()
    };

    let res = NewtonSysIdOptimizer::fit(
        &base_model,
        &init_state,
        &[],
        &solver_spec,
        &params,
        &targets,
        dt,
        steps,
        &fit_cfg,
    )?;
    let recovered = res.recovered_params[0];
    let rel_err = (recovered - e_true).abs() / e_true;
    let loss_drop_pct = if res.initial_loss > 0.0 {
        (1.0 - res.final_loss / res.initial_loss) * 100.0
    } else {
        0.0
    };
    let ok = res.initial_loss > 0.0
        && res.final_loss < 0.05 * res.initial_loss
        && rel_err.is_finite()
        && rel_err < 0.05;

    Ok(NewtonParamSysIdCheck {
        name: "mpm_sand_E".to_string(),
        ok,
        true_value: e_true,
        init_value: e_init,
        recovered_value: recovered,
        rel_err,
        initial_loss: res.initial_loss,
        final_loss: res.final_loss,
        loss_drop_pct,
        iters_run: res.iters_run,
        converged: res.converged,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

fn cmd_newton_sysid_check(args: &[String]) -> Result<(), String> {
    let mut json_out = false;
    for arg in args {
        match arg.as_str() {
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
    }

    let kamino_ift = check_kamino_ift_vs_fd()?;
    let vbd_cable_e = check_vbd_cable_sysid()?;
    let mpm_sand_e = check_mpm_sand_sysid()?;
    let all_ok = kamino_ift.ok && vbd_cable_e.ok && mpm_sand_e.ok;

    let report = NewtonSysIdCheckReport {
        zero_python: true,
        all_ok,
        kamino_ift,
        vbd_cable_e,
        mpm_sand_e,
    };

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!("fg-cli newton-sysid-check | all_ok={}", report.all_ok);
        println!(
            "  [kamino_ift]  ok={} max_rel_err={:.3e} (ramp={:.3e} contacts={} | hinge={:.3e} motors={}) ({:.1}ms)",
            report.kamino_ift.ok,
            report.kamino_ift.max_rel_err,
            report.kamino_ift.ramp_max_rel_err,
            report.kamino_ift.active_contacts,
            report.kamino_ift.hinge_max_rel_err,
            report.kamino_ift.active_motors,
            report.kamino_ift.elapsed_ms
        );
        for c in [&report.vbd_cable_e, &report.mpm_sand_e] {
            println!(
                "  [{}] ok={} init={:.3e} -> rec={:.4e} (true={:.3e} rel_err={:.3}%) loss_drop={:.2}% iters={} ({:.1}ms)",
                c.name,
                c.ok,
                c.init_value,
                c.recovered_value,
                c.true_value,
                c.rel_err * 100.0,
                c.loss_drop_pct,
                c.iters_run,
                c.elapsed_ms
            );
        }
    }
    if !all_ok {
        return Err("one or more newton-sysid-check validations failed".to_string());
    }
    Ok(())
}

fn cmd_newton_gpu_bench(args: &[String]) -> Result<(), String> {
    let mut n_particles: usize = 512;
    let mut n_cables: usize = 32;
    let mut iters: usize = 20;
    let mut fp64 = true;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--n-particles" => {
                i += 1;
                n_particles = args
                    .get(i)
                    .ok_or("missing --n-particles value")?
                    .parse()
                    .map_err(|_| "invalid --n-particles")?;
            }
            "--n-cables" => {
                i += 1;
                n_cables = args
                    .get(i)
                    .ok_or("missing --n-cables value")?
                    .parse()
                    .map_err(|_| "invalid --n-cables")?;
            }
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .ok_or("missing --iters value")?
                    .parse()
                    .map_err(|_| "invalid --iters")?;
            }
            "--fp64" => fp64 = true,
            "--fp32" => fp64 = false,
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    if n_particles == 0 {
        return Err("--n-particles must be >= 1".to_string());
    }
    if n_cables == 0 {
        return Err("--n-cables must be >= 1".to_string());
    }
    if iters == 0 {
        return Err("--iters must be >= 1".to_string());
    }

    let report = run_newton_gpu_benchmark(n_particles, n_cables, iters, fp64)?;
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "fg-cli newton-gpu-bench | gpu_available={} fp64={} all_ok={}",
            report.gpu_available, report.fp64, report.all_ok
        );
        println!(
            "  mpm: n={} steps/s={:.1} lin_err={:.3e} ang_err={:.3e} graph_speedup={:.2}x",
            report.mpm_particles,
            report.mpm_steps_per_s,
            report.mpm_momentum_lin_err,
            report.mpm_momentum_ang_err,
            report.mpm_graph_speedup
        );
        println!(
            "  vbd: cables={} verts={} eager={:.1}/s graph={:.1}/s speedup={:.2}x max_diff={:.3e}",
            report.vbd_cables,
            report.vbd_verts,
            report.vbd_eager_steps_per_s,
            report.vbd_graph_steps_per_s,
            report.vbd_graph_speedup,
            report.vbd_graph_max_diff
        );
        if !report.note.is_empty() {
            println!("  note: {}", report.note);
        }
    }
    if !report.all_ok {
        return Err("newton-gpu-bench validation failed".to_string());
    }
    Ok(())
}

#[derive(Serialize)]
struct V3RatchetCheck {
    ok: bool,
    min_fwd_bwd_ratio: f64,
    min_fwd_lat_ratio: f64,
    elapsed_ms: f64,
}

#[derive(Serialize)]
struct V3SolrefWsCheck {
    ok: bool,
    wz_off: f64,
    wz_on: f64,
    pen_stiff_m: f64,
    pen_soft_m: f64,
    iters_cold: usize,
    iters_warm: usize,
    elapsed_ms: f64,
}

#[derive(Serialize)]
struct V3SdfPipeCheck {
    ok: bool,
    hf_contacts: usize,
    hf_max_pen_m: f64,
    pipe_contacts: usize,
    pipe_inward_dot: f64,
    elapsed_ms: f64,
}

#[derive(Serialize)]
struct V3V2ClosedCheck {
    ok: bool,
    neutral_tension_n: f64,
    max_vbd_reaction_n: f64,
    obs_finite: bool,
    gravel_lidar_span_m: f64,
    pipe_max_radial_m: f64,
    pipe_limit_m: f64,
    elapsed_ms: f64,
}

#[derive(Serialize)]
struct V3AdjointVjpCheck {
    ok: bool,
    max_ift_rel_err: f64,
    max_fd_rel_err: f64,
    max_ctrl_rel_err: f64,
    active_contacts: usize,
    active_motors: usize,
    elapsed_ms: f64,
}

#[derive(Serialize)]
struct NewtonV3CheckReport {
    zero_python: bool,
    all_ok: bool,
    ratchet: V3RatchetCheck,
    solref_ws: V3SolrefWsCheck,
    sdf_pipe: V3SdfPipeCheck,
    v2_closed: V3V2ClosedCheck,
    adjoint_vjp: V3AdjointVjpCheck,
}

fn check_v3_ratchet() -> Result<V3RatchetCheck, String> {
    let t0 = Instant::now();
    let g = 9.81_f64;
    let half_extents = Vec3::new(0.20, 0.15, 0.08);
    let mass = 1.5_f64;
    let axis_local = Vec3::new(-1.0, 0.0, 0.0);

    let run_push = |yaw: f64, dir_world: Vec3| -> Result<Vec3, String> {
        let mut builder = NewtonModelBuilder::new();
        let w = builder.add_world(Vec3::new(0.0, 0.0, -g));
        let mat = builder.add_material(PipelineMaterial {
            mu_fwd: 0.08,
            mu_bwd: Some(0.90),
            mu_lat: 1.0,
            restitution: 0.0,
            ..PipelineMaterial::default()
        });
        let q_yaw = Quat::from_axis_angle(Vec3::EZ, yaw);
        let start_pos = Vec3::new(0.0, 0.0, half_extents.z());

        let ground = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "ground".to_string(),
            mass: 0.0,
            i_body: [0.0; 3],
            is_static: true,
            ..NewtonBodySpec::default()
        });
        let slider = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "slider".to_string(),
            mass,
            i_body: sysid_box_inertia(mass, half_extents),
            initial_pose: Se3::new(start_pos, q_yaw),
            initial_vel: make_vec6(dir_world * 2.0, Vec3::ZERO),
            linear_damping: 0.0,
            angular_damping: 0.0,
            ..NewtonBodySpec::default()
        });
        builder.add_collider(PipelineCollider {
            body_id: ground,
            world_id: w,
            shape: NpShape::plane(Vec3::EZ, 0.0),
            material_id: mat,
            is_static: true,
            margin: 0.005,
            ..PipelineCollider::default()
        });
        builder.add_collider(PipelineCollider {
            body_id: slider,
            world_id: w,
            shape: NpShape::box_shape(half_extents),
            material_id: mat,
            margin: 0.005,
            friction_axis_local: Some(axis_local),
            ..PipelineCollider::default()
        });

        let model = builder.finalize()?;
        let mut pipeline = model.build_collision_pipeline(0.5);
        let mut contacts = ContactsBuffer::new();
        let mut s0 = NewtonState::allocate_for(&model);
        let mut s1 = NewtonState::allocate_for(&model);
        let ctrl = NewtonControl::zero_for(&model);
        let mut solver = KaminoSolverRs::new(KaminoConfig::default());

        for _ in 0..120 {
            pipeline.collide_into(&s0.body_pose, &mut contacts);
            solver.step(&model, &s0, &mut s1, &ctrl, &contacts, 0.005)?;
            s0.swap(&mut s1);
        }
        Ok(s0.body_pose[slider].pos - start_pos)
    };

    let mut min_fwd_bwd = f64::INFINITY;
    let mut min_fwd_lat = f64::INFINITY;
    let mut ok = true;
    for yaw in [0.0_f64, std::f64::consts::FRAC_PI_2] {
        let q = Quat::from_axis_angle(Vec3::EZ, yaw);
        let fwd_world = q.rotate(axis_local).normalized();
        let bwd_world = Vec3::new(-fwd_world.x(), -fwd_world.y(), -fwd_world.z());
        let lat_world = Vec3::EZ.cross(fwd_world).normalized();
        let d_fwd = run_push(yaw, fwd_world)?.dot(fwd_world);
        let d_bwd = run_push(yaw, bwd_world)?.dot(bwd_world);
        let d_lat = run_push(yaw, lat_world)?.dot(lat_world);
        if !d_fwd.is_finite()
            || !d_bwd.is_finite()
            || !d_lat.is_finite()
            || d_fwd <= 0.0
            || d_bwd <= 0.0
            || d_lat <= 0.0
        {
            ok = false;
            continue;
        }
        let r_bwd = d_fwd / d_bwd;
        let r_lat = d_fwd / d_lat;
        min_fwd_bwd = min_fwd_bwd.min(r_bwd);
        min_fwd_lat = min_fwd_lat.min(r_lat);
        ok &= r_bwd > 1.5 && r_lat > 1.5;
    }

    Ok(V3RatchetCheck {
        ok: ok && min_fwd_bwd.is_finite() && min_fwd_lat.is_finite(),
        min_fwd_bwd_ratio: if min_fwd_bwd.is_finite() {
            min_fwd_bwd
        } else {
            0.0
        },
        min_fwd_lat_ratio: if min_fwd_lat.is_finite() {
            min_fwd_lat
        } else {
            0.0
        },
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

fn check_v3_solref_ws() -> Result<V3SolrefWsCheck, String> {
    let t0 = Instant::now();

    let run_spin = |enable_torsion: bool| -> Result<f64, String> {
        let mut builder = NewtonModelBuilder::new();
        let w = builder.add_world(Vec3::new(0.0, 0.0, -9.81));
        let mat = builder.add_material(PipelineMaterial {
            mu_fwd: 0.5,
            mu_lat: 0.5,
            mu_torsion: 0.2,
            restitution: 0.0,
            ..PipelineMaterial::default()
        });
        let r = 0.1_f64;
        let mass = 1.0_f64;
        let i_sph = 0.4 * mass * r * r;
        let ground = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "ground".to_string(),
            mass: 0.0,
            i_body: [0.0; 3],
            is_static: true,
            ..NewtonBodySpec::default()
        });
        let sphere = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "spinner".to_string(),
            mass,
            i_body: [i_sph; 3],
            initial_pose: Se3::new(Vec3::new(0.0, 0.0, r), Quat::IDENTITY),
            initial_vel: make_vec6(Vec3::ZERO, Vec3::new(0.0, 0.0, 10.0)),
            linear_damping: 0.0,
            angular_damping: 0.0,
            ..NewtonBodySpec::default()
        });
        builder.add_collider(PipelineCollider {
            body_id: ground,
            world_id: w,
            shape: NpShape::plane(Vec3::EZ, 0.0),
            material_id: mat,
            is_static: true,
            margin: 0.005,
            ..PipelineCollider::default()
        });
        builder.add_collider(PipelineCollider {
            body_id: sphere,
            world_id: w,
            shape: NpShape::sphere(r),
            material_id: mat,
            margin: 0.005,
            ..PipelineCollider::default()
        });

        let model = builder.finalize()?;
        let mut pipeline = model.build_collision_pipeline(0.5);
        let mut contacts = ContactsBuffer::new();
        let mut s0 = NewtonState::allocate_for(&model);
        let mut s1 = NewtonState::allocate_for(&model);
        let ctrl = NewtonControl::zero_for(&model);
        let mut solver = KaminoSolverRs::new(KaminoConfig {
            enable_torsional_friction: enable_torsion,
            ..KaminoConfig::default()
        });
        for _ in 0..40 {
            pipeline.collide_into(&s0.body_pose, &mut contacts);
            solver.step(&model, &s0, &mut s1, &ctrl, &contacts, 0.005)?;
            s0.swap(&mut s1);
        }
        Ok(s0.body_vel[sphere].ang().z())
    };
    let wz_off = run_spin(false)?;
    let wz_on = run_spin(true)?;

    let run_settle = |solref: [f64; 2]| -> Result<f64, String> {
        let mut builder = NewtonModelBuilder::new();
        let w = builder.add_world(Vec3::new(0.0, 0.0, -9.81));
        let mat = builder.add_material(PipelineMaterial {
            mu_fwd: 0.6,
            mu_lat: 0.6,
            restitution: 0.0,
            solref,
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            ..PipelineMaterial::default()
        });
        let he = Vec3::new(0.15, 0.15, 0.10);
        let mass = 1.0_f64;
        let ground = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "ground".to_string(),
            mass: 0.0,
            i_body: [0.0; 3],
            is_static: true,
            ..NewtonBodySpec::default()
        });
        let blk = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "block".to_string(),
            mass,
            i_body: sysid_box_inertia(mass, he),
            initial_pose: Se3::new(Vec3::new(0.0, 0.0, he.z()), Quat::IDENTITY),
            ..NewtonBodySpec::default()
        });
        builder.add_collider(PipelineCollider {
            body_id: ground,
            world_id: w,
            shape: NpShape::plane(Vec3::EZ, 0.0),
            material_id: mat,
            is_static: true,
            margin: 0.005,
            ..PipelineCollider::default()
        });
        builder.add_collider(PipelineCollider {
            body_id: blk,
            world_id: w,
            shape: NpShape::box_shape(he),
            material_id: mat,
            margin: 0.005,
            ..PipelineCollider::default()
        });

        let model = builder.finalize()?;
        let mut pipeline = model.build_collision_pipeline(0.5);
        let mut contacts = ContactsBuffer::new();
        let mut s0 = NewtonState::allocate_for(&model);
        let mut s1 = NewtonState::allocate_for(&model);
        let ctrl = NewtonControl::zero_for(&model);
        let mut solver = KaminoSolverRs::new(KaminoConfig {
            use_material_solref: true,
            ..KaminoConfig::default()
        });
        for _ in 0..200 {
            pipeline.collide_into(&s0.body_pose, &mut contacts);
            solver.step(&model, &s0, &mut s1, &ctrl, &contacts, 0.005)?;
            s0.swap(&mut s1);
        }
        Ok(he.z() - s0.body_pose[blk].pos.z())
    };
    let pen_stiff_m = run_settle([0.005, 1.0])?;
    let pen_soft_m = run_settle([0.08, 1.0])?;

    let run_stack = |warm_start: bool| -> Result<(usize, bool), String> {
        let mut builder = NewtonModelBuilder::new();
        let w = builder.add_world(Vec3::new(0.0, 0.0, -9.81));
        let mat = builder.add_material(PipelineMaterial::default());
        let h1 = Vec3::new(0.25, 0.25, 0.25);
        let h2 = Vec3::new(0.20, 0.20, 0.20);
        let ground = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "ground".to_string(),
            mass: 0.0,
            i_body: [0.0; 3],
            is_static: true,
            ..NewtonBodySpec::default()
        });
        let box1 = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "box1".to_string(),
            mass: 2.0,
            i_body: sysid_box_inertia(2.0, h1),
            initial_pose: Se3::new(Vec3::new(0.0, 0.0, h1.z()), Quat::IDENTITY),
            ..NewtonBodySpec::default()
        });
        let box2 = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "box2".to_string(),
            mass: 1.0,
            i_body: sysid_box_inertia(1.0, h2),
            initial_pose: Se3::new(Vec3::new(0.0, 0.0, 2.0 * h1.z() + h2.z()), Quat::IDENTITY),
            ..NewtonBodySpec::default()
        });
        builder.add_collider(PipelineCollider {
            body_id: ground,
            world_id: w,
            shape: NpShape::plane(Vec3::EZ, 0.0),
            material_id: mat,
            is_static: true,
            margin: 0.005,
            ..PipelineCollider::default()
        });
        builder.add_collider(PipelineCollider {
            body_id: box1,
            world_id: w,
            shape: NpShape::box_shape(h1),
            material_id: mat,
            margin: 0.005,
            ..PipelineCollider::default()
        });
        builder.add_collider(PipelineCollider {
            body_id: box2,
            world_id: w,
            shape: NpShape::box_shape(h2),
            material_id: mat,
            margin: 0.005,
            ..PipelineCollider::default()
        });

        let model = builder.finalize()?;
        let mut pipeline = model.build_collision_pipeline(0.5);
        let mut contacts = ContactsBuffer::new();
        let mut s0 = NewtonState::allocate_for(&model);
        let mut s1 = NewtonState::allocate_for(&model);
        let ctrl = NewtonControl::zero_for(&model);
        let mut solver = KaminoSolverRs::new(KaminoConfig {
            max_iters: 200,
            tol_primal: 1e-8,
            tol_dual: 1e-8,
            warm_start,
            ..KaminoConfig::default()
        });
        let mut total_iters = 0usize;
        let mut all_conv = true;
        for step in 0..150 {
            pipeline.collide_into(&s0.body_pose, &mut contacts);
            let stats = solver.step(&model, &s0, &mut s1, &ctrl, &contacts, 0.005)?;
            all_conv &= stats.converged;
            if step >= 20 {
                total_iters += stats.iterations;
            }
            s0.swap(&mut s1);
        }
        Ok((total_iters, all_conv))
    };
    let (iters_cold, cold_conv) = run_stack(false)?;
    let (iters_warm, warm_conv) = run_stack(true)?;

    let ok = wz_off.is_finite()
        && wz_on.is_finite()
        && wz_on.abs() < wz_off.abs()
        && pen_stiff_m.is_finite()
        && pen_soft_m.is_finite()
        && pen_soft_m > pen_stiff_m
        && cold_conv
        && warm_conv
        && iters_warm < iters_cold;

    Ok(V3SolrefWsCheck {
        ok,
        wz_off,
        wz_on,
        pen_stiff_m,
        pen_soft_m,
        iters_cold,
        iters_warm,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

fn check_v3_sdf_pipe() -> Result<V3SdfPipeCheck, String> {
    let t0 = Instant::now();

    let nx = 21usize;
    let ny = 21usize;
    let x_range = [-1.0, 1.0];
    let y_range = [-1.0, 1.0];
    let z_offset = 0.02;
    let mut heights = Vec::with_capacity(nx * ny);
    for ix in 0..nx {
        let x = x_range[0] + (x_range[1] - x_range[0]) * (ix as f64) / ((nx - 1) as f64);
        for iy in 0..ny {
            let y = y_range[0] + (y_range[1] - y_range[0]) * (iy as f64) / ((ny - 1) as f64);
            heights.push(0.08 * (2.2 * x).sin() + 0.05 * (1.7 * y).cos());
        }
    }
    let hf_spec = PipelineSdfCollider {
        world_id: 0,
        body_id: 0,
        material_id: 0,
        margin: 0.0,
        spec: PipelineSdfSpec::Heightfield {
            nx,
            ny,
            x_range,
            y_range,
            z_offset,
            heights: heights.clone(),
            bicubic: true,
        },
    };
    let ix0 = 11usize;
    let iy0 = 12usize;
    let x0 = x_range[0] + (x_range[1] - x_range[0]) * (ix0 as f64) / ((nx - 1) as f64);
    let y0 = y_range[0] + (y_range[1] - y_range[0]) * (iy0 as f64) / ((ny - 1) as f64);
    let z_surf = z_offset + heights[ix0 * ny + iy0];
    let r_cyl = 0.05;
    let hh_cyl = 0.06;
    let mut hf_pipe = CollisionPipeline::new(
        1,
        0.25,
        CollisionFilter::new(),
        vec![PipelineMaterial::default()],
        vec![PipelineCollider {
            body_id: 1,
            world_id: 0,
            shape: NpShape::cylinder(r_cyl, hh_cyl),
            material_id: 0,
            ..PipelineCollider::default()
        }],
    )
    .with_sdf_colliders(vec![hf_spec])?;
    let mut hf_buf = ContactsBuffer::new();
    hf_pipe.collide_into(
        &[
            Se3::IDENTITY,
            Se3::new(Vec3::new(x0, y0, z_surf + hh_cyl - 0.015), Quat::IDENTITY),
        ],
        &mut hf_buf,
    );
    let hf_cs = hf_buf.for_world(0);
    let hf_contacts = hf_cs.len();
    let hf_max_pen_m = hf_buf.max_penetration();
    let hf_ok = !hf_cs.is_empty()
        && hf_max_pen_m > 0.0
        && hf_cs
            .iter()
            .all(|c| c.normal_a_to_b.z() > 0.85 && c.penetration > 0.0);

    let tube_spec = PipelineSdfCollider {
        world_id: 0,
        body_id: 0,
        material_id: 0,
        margin: 0.0,
        spec: PipelineSdfSpec::SplinePipe {
            control_points: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.5, 0.0, 0.0),
                Vec3::new(0.9, 0.2, 0.0),
                Vec3::new(1.1, 0.6, 0.0),
            ],
            radius: 0.12,
            radius_end: None,
            interior_cavity: true,
            samples: 48,
        },
    };
    let tube_sdf = tube_spec.to_sdf()?;
    let probe = Vec3::new(0.90, 0.17, 0.0);
    let q_probe = tube_sdf.query(probe);
    let inward = q_probe.normal;
    let outward = Vec3::new(-inward.x(), -inward.y(), -inward.z());
    let sphere_r = 0.03;
    let sphere_pos = probe + outward * (q_probe.phi - (sphere_r - 0.015));

    let mut tube_pipe = CollisionPipeline::new(
        1,
        0.25,
        CollisionFilter::new(),
        vec![PipelineMaterial::default()],
        vec![PipelineCollider {
            body_id: 1,
            world_id: 0,
            shape: NpShape::sphere(sphere_r),
            material_id: 0,
            ..PipelineCollider::default()
        }],
    )
    .with_sdf_colliders(vec![tube_spec])?;
    let mut tube_buf = ContactsBuffer::new();
    tube_pipe.collide_into(
        &[Se3::IDENTITY, Se3::new(sphere_pos, Quat::IDENTITY)],
        &mut tube_buf,
    );
    let pipe_cs = tube_buf.for_world(0);
    let pipe_contacts = pipe_cs.len();
    let pipe_inward_dot = pipe_cs
        .first()
        .map_or(0.0, |c| c.normal_a_to_b.dot(inward));
    let pipe_ok = pipe_contacts == 1
        && pipe_cs[0].penetration > 0.005
        && pipe_inward_dot > 0.9;

    Ok(V3SdfPipeCheck {
        ok: hf_ok && pipe_ok,
        hf_contacts,
        hf_max_pen_m,
        pipe_contacts,
        pipe_inward_dot,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

fn check_v3_v2_closed() -> Result<V3V2ClosedCheck, String> {
    let t0 = Instant::now();

    let mut rig = NewtonSerpWormV2Rig::new(NewtonSerpWormV2Config {
        terrain: NewtonV2TerrainPreset::RigidFloor,
        enable_vbd_feedback: true,
        ..NewtonSerpWormV2Config::default()
    })?;
    let neutral_tele = rig.step_action(&[0.0; 17], 0.004)?;
    let neutral_tension_n = neutral_tele.max_tendon_tension_n;

    rig.reset();
    let mut act = [0.0_f64; 17];
    for slot in act.iter_mut().take(12) {
        *slot = 0.8;
    }
    act[12] = 0.4;
    act[14] = -0.3;
    let mut act_ok = neutral_tele.is_finite && neutral_tension_n == 0.0;
    for _ in 0..25 {
        let tele = rig.step_action(&act, 0.004)?;
        act_ok &= tele.is_finite;
    }
    let max_vbd_reaction_n = rig.last_max_vbd_reaction_n();
    let obs = rig.observation_71d(0.15, -0.02);
    let obs_finite = obs.iter().all(|v| v.is_finite());
    act_ok &= max_vbd_reaction_n > 0.0 && obs_finite;

    let mut gravel_rig = NewtonSerpWormV2Rig::new(NewtonSerpWormV2Config {
        terrain: NewtonV2TerrainPreset::GravelHeightfield {
            amplitude_m: 0.008,
            seed: 42,
        },
        enable_lidar: true,
        ..NewtonSerpWormV2Config::default()
    })?;
    let tele_g = gravel_rig.run_steps(20, 0.004)?;
    let hm_g = gravel_rig.sample_lidar_heightmap();
    let g_min = hm_g.iter().copied().fold(f64::INFINITY, f64::min);
    let g_max = hm_g.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let gravel_lidar_span_m = if g_min.is_finite() && g_max.is_finite() {
        g_max - g_min
    } else {
        0.0
    };
    let gravel_ok = tele_g.is_finite
        && hm_g.len() == 96
        && hm_g.iter().all(|v| v.is_finite())
        && gravel_lidar_span_m > 0.0;

    let pipe_r = 0.12;
    let pipe_limit_m = pipe_r + 0.02;
    let mut pipe_rig = NewtonSerpWormV2Rig::new(NewtonSerpWormV2Config {
        terrain: NewtonV2TerrainPreset::CurvedPipe {
            radius_m: pipe_r,
            bend_radius_m: 0.90,
            bend_angle_deg: 45.0,
        },
        enable_lidar: true,
        ..NewtonSerpWormV2Config::default()
    })?;
    let pipe_sdf = pipe_rig.model.sdf_terrains[0].to_sdf()?;
    let tele_p = pipe_rig.run_steps(25, 0.004)?;
    let mut pipe_max_radial_m = 0.0_f64;
    let mut pipe_ok = tele_p.is_finite && pipe_rig.model.sdf_terrains.len() == 1;
    for p in 0..V2_NUM_PLATES {
        let pos = pipe_rig.body_poses_slice()[1 + p].pos;
        let radial_est = pipe_r - pipe_sdf.query(pos).phi;
        if !radial_est.is_finite() {
            pipe_ok = false;
            continue;
        }
        pipe_max_radial_m = pipe_max_radial_m.max(radial_est);
    }
    pipe_ok &= pipe_max_radial_m < pipe_limit_m;

    Ok(V3V2ClosedCheck {
        ok: act_ok && gravel_ok && pipe_ok,
        neutral_tension_n,
        max_vbd_reaction_n,
        obs_finite,
        gravel_lidar_span_m,
        pipe_max_radial_m,
        pipe_limit_m,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

fn check_v3_adjoint_vjp() -> Result<V3AdjointVjpCheck, String> {
    let t0 = Instant::now();
    let g = 9.81_f64;
    let kamino_cfg = KaminoConfig {
        substeps: 2,
        max_iters: 400,
        tol_primal: 1e-12,
        tol_dual: 1e-12,
        adaptive_rho: true,
        erp: 0.2,
        cfm: 1e-8,
        use_gyroscopic: true,
        warm_start: false,
        ..KaminoConfig::default()
    };
    let cell_size = 0.5_f64;
    let solver_spec = NewtonSolverSpec {
        cell_size,
        kamino: Some(kamino_cfg.clone()),
        ..NewtonSolverSpec::default()
    };
    let eps_fd = 1e-4_f64;

    let mut max_ift_rel_err = 0.0_f64;
    let mut max_fd_rel_err = 0.0_f64;
    let mut max_ctrl_rel_err = 0.0_f64;
    let mut ok = true;

    let slope_rad = 25.0_f64.to_radians();
    let q_slope = Quat::from_axis_angle(Vec3::EX, -slope_rad);
    let normal = q_slope.rotate(Vec3::EZ);
    let downhill = q_slope.rotate(Vec3::EY);
    let half_extents = Vec3::new(0.30, 0.20, 0.10);
    let mass = 2.0_f64;

    let mut b_ramp = NewtonModelBuilder::new();
    let wr = b_ramp.add_world(Vec3::new(0.0, 0.0, -g));
    let mat = b_ramp.add_material(PipelineMaterial {
        mu_fwd: 0.15,
        mu_lat: 0.25,
        restitution: 0.0,
        ..PipelineMaterial::default()
    });
    let plane = b_ramp.add_body(NewtonBodySpec {
        world_id: wr,
        name: "ramp".to_string(),
        mass: 0.0,
        i_body: [0.0; 3],
        initial_pose: Se3::new(Vec3::ZERO, q_slope),
        is_static: true,
        ..NewtonBodySpec::default()
    });
    let slider = b_ramp.add_body(NewtonBodySpec {
        world_id: wr,
        name: "slider".to_string(),
        mass,
        i_body: sysid_box_inertia(mass, half_extents),
        initial_pose: Se3::new(normal * (half_extents.z() - 0.0005), q_slope),
        initial_vel: make_vec6(downhill * 0.25 + Vec3::EX * 0.05, Vec3::ZERO),
        ..NewtonBodySpec::default()
    });
    b_ramp.add_collider(PipelineCollider {
        body_id: plane,
        world_id: wr,
        shape: NpShape::plane(Vec3::EZ, 0.0),
        material_id: mat,
        is_static: true,
        margin: 0.005,
        ..PipelineCollider::default()
    });
    b_ramp.add_collider(PipelineCollider {
        body_id: slider,
        world_id: wr,
        shape: NpShape::box_shape(half_extents),
        material_id: mat,
        margin: 0.005,
        ..PipelineCollider::default()
    });
    let ramp_model = b_ramp.finalize()?;
    let ramp_state = NewtonState::allocate_for(&ramp_model);
    let mut ramp_ctrl = NewtonControl::zero_for(&ramp_model);
    ramp_ctrl.body_wrench_ext[slider] = make_vec6(
        Vec3::new(0.2, 0.3, -0.1),
        Vec3::new(0.05, -0.04, 0.03),
    );
    let mut ramp_pipeline = ramp_model.build_collision_pipeline(cell_size);
    let mut ramp_contacts = ContactsBuffer::new();
    ramp_pipeline.collide_into(&ramp_state.body_pose, &mut ramp_contacts);

    let ramp_loss = NewtonTrajectoryLoss {
        body_pos_targets: vec![(slider, Vec3::new(0.02, -0.03, 0.05))],
        body_vel_targets: vec![(slider, Vec3::new(0.0, 0.1, 0.0))],
        w_body_pos: 1.0,
        w_body_vel: 1.0,
        ..NewtonTrajectoryLoss::default()
    };
    let ramp_params = vec![
        NewtonDiffParam::MaterialMuFwd { material_id: mat },
        NewtonDiffParam::MaterialMuLat { material_id: mat },
        NewtonDiffParam::BodyMass { body_id: slider },
    ];
    let dt_ramp = 0.01_f64;

    let ift_ramp = kamino_active_set_ift_grad(
        &ramp_model,
        &ramp_state,
        &ramp_ctrl,
        &ramp_contacts,
        &kamino_cfg,
        &ramp_params,
        &ramp_loss,
        dt_ramp,
    )?;
    let vjp_ramp = kamino_active_set_adjoint_vjp(
        &ramp_model,
        &ramp_state,
        std::slice::from_ref(&ramp_ctrl),
        &kamino_cfg,
        cell_size,
        dt_ramp,
        1,
        &ramp_loss,
        &ramp_params,
    )?;
    let (_, fd_ramp_grads) = compute_newton_trajectory_grad(
        &ramp_model,
        &ramp_state,
        std::slice::from_ref(&ramp_ctrl),
        &solver_spec,
        &ramp_params,
        &ramp_loss,
        dt_ramp,
        1,
        1e-4,
    )?;
    ok &= vjp_ramp.active_contacts_last_step >= 1
        && (vjp_ramp.loss - ift_ramp.loss).abs() < 1e-10;
    for (i, param) in ramp_params.iter().enumerate() {
        let g_vjp = vjp_ramp.d_params[i];
        let g_ift = ift_ramp.grads[i];
        let g_fd = fd_ramp_grads[i];
        if !g_vjp.is_finite() || !g_ift.is_finite() || !g_fd.is_finite() {
            ok = false;
            continue;
        }
        let ift_rel = (g_vjp - g_ift).abs() / g_ift.abs().max(1e-12);
        max_ift_rel_err = max_ift_rel_err.max(ift_rel);
        ok &= ift_rel < 1e-8;
        if matches!(param, NewtonDiffParam::BodyMass { .. }) && g_fd.abs() <= 1e-6 {
            ok &= (g_vjp - g_fd).abs() < 1e-6;
        } else if g_fd.abs() <= 1e-6 {
            ok = false;
        } else {
            let fd_rel = (g_vjp - g_fd).abs() / g_fd.abs().max(1e-12);
            max_fd_rel_err = max_fd_rel_err.max(fd_rel);
            ok &= fd_rel < 1e-4;
        }
    }
    for c in 0..6 {
        let mut cp = ramp_ctrl.clone();
        let mut cm = ramp_ctrl.clone();
        cp.body_wrench_ext[slider][c] += eps_fd;
        cm.body_wrench_ext[slider][c] -= eps_fd;
        let sp = rollout_newton(&ramp_model, &ramp_state, &[cp], &solver_spec, dt_ramp, 1)?;
        let sm = rollout_newton(&ramp_model, &ramp_state, &[cm], &solver_spec, dt_ramp, 1)?;
        let g_fd = (ramp_loss.evaluate(&sp, &ramp_model) - ramp_loss.evaluate(&sm, &ramp_model))
            / (2.0 * eps_fd);
        let g_vjp = vjp_ramp.d_body_wrench_ext[0][slider][c];
        if !g_vjp.is_finite() || !g_fd.is_finite() {
            ok = false;
        } else {
            let err = (g_vjp - g_fd).abs();
            let tol = 1e-7 + 1e-4 * g_fd.abs();
            if g_fd.abs() > 1e-6 {
                max_ctrl_rel_err = max_ctrl_rel_err.max(err / g_fd.abs());
            }
            ok &= err <= tol;
        }
    }

    let mut b_hinge = NewtonModelBuilder::new();
    let wh = b_hinge.add_world(Vec3::new(0.0, 0.0, -g));
    let ground = b_hinge.add_body(NewtonBodySpec {
        world_id: wh,
        name: "ground".to_string(),
        mass: 0.0,
        i_body: [0.0; 3],
        is_static: true,
        ..NewtonBodySpec::default()
    });
    let arm = b_hinge.add_body(NewtonBodySpec {
        world_id: wh,
        name: "arm".to_string(),
        mass: 1.0,
        i_body: [0.05, 0.05, 0.05],
        initial_pose: Se3::new(Vec3::new(0.25, 0.0, 0.0), Quat::IDENTITY),
        ..NewtonBodySpec::default()
    });
    let hinge = b_hinge.add_joint(NewtonJointSpec {
        world_id: wh,
        name: "motor_hinge".to_string(),
        kind: NewtonJointKind::Revolute,
        body_a: ground,
        body_b: Some(arm),
        local_anchor_a: Vec3::ZERO,
        local_anchor_b: Vec3::new(-0.25, 0.0, 0.0),
        local_axis_a: Vec3::EY,
        local_axis_b: Vec3::EY,
        motor_kp: 20.0,
        motor_kd: 2.0,
        motor_max_force: 50.0,
        ..NewtonJointSpec::default()
    });
    let hinge_model = b_hinge.finalize()?;
    let hinge_state = NewtonState::allocate_for(&hinge_model);
    let mut hinge_ctrl = NewtonControl::zero_for(&hinge_model);
    hinge_ctrl.joint_target_pos[hinge] = 0.6;
    let empty_contacts = ContactsBuffer::new();
    let hinge_loss = NewtonTrajectoryLoss {
        body_pos_targets: vec![(arm, Vec3::new(0.0, 0.0, -0.25))],
        body_vel_targets: vec![(arm, Vec3::ZERO)],
        w_body_pos: 1.0,
        w_body_vel: 1.0,
        ..NewtonTrajectoryLoss::default()
    };
    let hinge_params = vec![
        NewtonDiffParam::JointMotorKp { joint_id: hinge },
        NewtonDiffParam::JointMotorKd { joint_id: hinge },
        NewtonDiffParam::BodyMass { body_id: arm },
    ];
    let dt_hinge = 0.01_f64;

    let ift_hinge = kamino_active_set_ift_grad(
        &hinge_model,
        &hinge_state,
        &hinge_ctrl,
        &empty_contacts,
        &kamino_cfg,
        &hinge_params,
        &hinge_loss,
        dt_hinge,
    )?;
    let vjp_hinge = kamino_active_set_adjoint_vjp(
        &hinge_model,
        &hinge_state,
        std::slice::from_ref(&hinge_ctrl),
        &kamino_cfg,
        cell_size,
        dt_hinge,
        1,
        &hinge_loss,
        &hinge_params,
    )?;
    let (_, fd_hinge_grads) = compute_newton_trajectory_grad(
        &hinge_model,
        &hinge_state,
        std::slice::from_ref(&hinge_ctrl),
        &solver_spec,
        &hinge_params,
        &hinge_loss,
        dt_hinge,
        1,
        1e-4,
    )?;
    ok &= vjp_hinge.active_motors_last_step == 1
        && (vjp_hinge.loss - ift_hinge.loss).abs() < 1e-10;
    for ((&g_vjp, &g_ift), &g_fd) in vjp_hinge
        .d_params
        .iter()
        .zip(ift_hinge.grads.iter())
        .zip(fd_hinge_grads.iter())
        .take(hinge_params.len())
    {
        if !g_vjp.is_finite() || !g_ift.is_finite() || !g_fd.is_finite() || g_fd.abs() <= 1e-6 {
            ok = false;
            continue;
        }
        let ift_rel = (g_vjp - g_ift).abs() / g_ift.abs().max(1e-12);
        let fd_rel = (g_vjp - g_fd).abs() / g_fd.abs().max(1e-12);
        max_ift_rel_err = max_ift_rel_err.max(ift_rel);
        max_fd_rel_err = max_fd_rel_err.max(fd_rel);
        ok &= ift_rel < 1e-8 && fd_rel < 1e-4;
    }

    let mut ctrls_3 = vec![hinge_ctrl.clone(), hinge_ctrl.clone(), hinge_ctrl];
    ctrls_3[0].joint_target_pos[hinge] = 0.5;
    ctrls_3[1].joint_target_pos[hinge] = 0.7;
    ctrls_3[2].joint_target_pos[hinge] = 0.4;
    let vjp_3 = kamino_active_set_adjoint_vjp(
        &hinge_model,
        &hinge_state,
        &ctrls_3,
        &kamino_cfg,
        cell_size,
        dt_hinge,
        3,
        &hinge_loss,
        &hinge_params,
    )?;
    for s in 0..3 {
        let mut cp = ctrls_3.clone();
        let mut cm = ctrls_3.clone();
        cp[s].joint_target_pos[hinge] += eps_fd;
        cm[s].joint_target_pos[hinge] -= eps_fd;
        let sp = rollout_newton(&hinge_model, &hinge_state, &cp, &solver_spec, dt_hinge, 3)?;
        let sm = rollout_newton(&hinge_model, &hinge_state, &cm, &solver_spec, dt_hinge, 3)?;
        let g_fd = (hinge_loss.evaluate(&sp, &hinge_model) - hinge_loss.evaluate(&sm, &hinge_model))
            / (2.0 * eps_fd);
        let g_vjp = vjp_3.d_joint_target_pos[s][hinge];
        if !g_vjp.is_finite() || !g_fd.is_finite() || g_fd.abs() <= 1e-6 {
            ok = false;
        } else {
            let rel = (g_vjp - g_fd).abs() / g_fd.abs();
            max_ctrl_rel_err = max_ctrl_rel_err.max(rel);
            ok &= rel < 1e-4;
        }
    }
    let (_, fd_3_params) = compute_newton_trajectory_grad(
        &hinge_model,
        &hinge_state,
        &ctrls_3,
        &solver_spec,
        &hinge_params,
        &hinge_loss,
        dt_hinge,
        3,
        1e-4,
    )?;
    for (&g_vjp, &g_fd) in vjp_3
        .d_params
        .iter()
        .zip(fd_3_params.iter())
        .take(hinge_params.len())
    {
        if !g_vjp.is_finite() || !g_fd.is_finite() || g_fd.abs() <= 1e-6 {
            ok = false;
        } else {
            let rel = (g_vjp - g_fd).abs() / g_fd.abs().max(1e-12);
            max_fd_rel_err = max_fd_rel_err.max(rel);
            ok &= rel < 1e-4;
        }
    }

    Ok(V3AdjointVjpCheck {
        ok,
        max_ift_rel_err,
        max_fd_rel_err,
        max_ctrl_rel_err,
        active_contacts: vjp_ramp.active_contacts_last_step,
        active_motors: vjp_hinge.active_motors_last_step,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

fn cmd_newton_v3_check(args: &[String]) -> Result<(), String> {
    let mut json_out = false;
    for arg in args {
        match arg.as_str() {
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
    }

    let ratchet = check_v3_ratchet()?;
    let solref_ws = check_v3_solref_ws()?;
    let sdf_pipe = check_v3_sdf_pipe()?;
    let v2_closed = check_v3_v2_closed()?;
    let adjoint_vjp = check_v3_adjoint_vjp()?;
    let all_ok = ratchet.ok && solref_ws.ok && sdf_pipe.ok && v2_closed.ok && adjoint_vjp.ok;

    let report = NewtonV3CheckReport {
        zero_python: true,
        all_ok,
        ratchet,
        solref_ws,
        sdf_pipe,
        v2_closed,
        adjoint_vjp,
    };

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "  [ratchet]     ok={} min_fwd_bwd={:.2}x min_fwd_lat={:.2}x ({:.1}ms)",
            report.ratchet.ok,
            report.ratchet.min_fwd_bwd_ratio,
            report.ratchet.min_fwd_lat_ratio,
            report.ratchet.elapsed_ms
        );
        println!(
            "  [solref_ws]   ok={} wz={:.3}->{:.3} pen={:.2e}->{:.2e}m iters={}->{} ({:.1}ms)",
            report.solref_ws.ok,
            report.solref_ws.wz_off,
            report.solref_ws.wz_on,
            report.solref_ws.pen_stiff_m,
            report.solref_ws.pen_soft_m,
            report.solref_ws.iters_cold,
            report.solref_ws.iters_warm,
            report.solref_ws.elapsed_ms
        );
        println!(
            "  [sdf_pipe]    ok={} hf_c={} hf_pen={:.4}m pipe_c={} inward_dot={:.3} ({:.1}ms)",
            report.sdf_pipe.ok,
            report.sdf_pipe.hf_contacts,
            report.sdf_pipe.hf_max_pen_m,
            report.sdf_pipe.pipe_contacts,
            report.sdf_pipe.pipe_inward_dot,
            report.sdf_pipe.elapsed_ms
        );
        println!(
            "  [v2_closed]   ok={} neutral_T={:.1}N vbd_F={:.2}N obs_fin={} gravel_span={:.4}m pipe_r={:.4}/{:.4}m ({:.1}ms)",
            report.v2_closed.ok,
            report.v2_closed.neutral_tension_n,
            report.v2_closed.max_vbd_reaction_n,
            report.v2_closed.obs_finite,
            report.v2_closed.gravel_lidar_span_m,
            report.v2_closed.pipe_max_radial_m,
            report.v2_closed.pipe_limit_m,
            report.v2_closed.elapsed_ms
        );
        println!(
            "  [adjoint_vjp] ok={} ift_rel={:.3e} fd_rel={:.3e} ctrl_rel={:.3e} c={} m={} ({:.1}ms)",
            report.adjoint_vjp.ok,
            report.adjoint_vjp.max_ift_rel_err,
            report.adjoint_vjp.max_fd_rel_err,
            report.adjoint_vjp.max_ctrl_rel_err,
            report.adjoint_vjp.active_contacts,
            report.adjoint_vjp.active_motors,
            report.adjoint_vjp.elapsed_ms
        );
        println!("fg-cli newton-v3-check | all_ok={}", report.all_ok);
    }
    if !all_ok {
        return Err("one or more newton-v3-check validations failed".to_string());
    }
    Ok(())
}

fn cmd_newton_gpu_full_bench(args: &[String]) -> Result<(), String> {
    let mut n_worlds: usize = 4096;
    let mut n_particles: usize = 512;
    let mut n_cables: usize = 32;
    let mut iters: usize = 20;
    let mut fp64 = true;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--n-worlds" => {
                i += 1;
                n_worlds = args
                    .get(i)
                    .ok_or("missing --n-worlds value")?
                    .parse()
                    .map_err(|_| "invalid --n-worlds")?;
            }
            "--n-particles" => {
                i += 1;
                n_particles = args
                    .get(i)
                    .ok_or("missing --n-particles value")?
                    .parse()
                    .map_err(|_| "invalid --n-particles")?;
            }
            "--n-cables" => {
                i += 1;
                n_cables = args
                    .get(i)
                    .ok_or("missing --n-cables value")?
                    .parse()
                    .map_err(|_| "invalid --n-cables")?;
            }
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .ok_or("missing --iters value")?
                    .parse()
                    .map_err(|_| "invalid --iters")?;
            }
            "--fp64" => fp64 = true,
            "--fp32" => fp64 = false,
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    if n_worlds == 0 {
        return Err("--n-worlds must be >= 1".to_string());
    }
    if n_particles == 0 {
        return Err("--n-particles must be >= 1".to_string());
    }
    if n_cables == 0 {
        return Err("--n-cables must be >= 1".to_string());
    }
    if iters == 0 {
        return Err("--iters must be >= 1".to_string());
    }

    let report = run_newton_gpu_full_benchmark(n_worlds, n_particles, n_cables, iters, fp64)?;
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "fg-cli newton-gpu-full-bench | fp64={} n_worlds={} n_particles={} n_cables={} iters={} all_ok={}",
            report.fp64, report.n_worlds, report.n_particles, report.n_cables, report.iters, report.all_ok
        );
        println!(
            "  kamino: eager={:.1}/s graph={:.1}/s speedup={:.2}x parity={:.3e} ratchet_ok={}",
            report.kamino_eager_world_steps_per_sec,
            report.kamino_graph_world_steps_per_sec,
            report.kamino_graph_speedup,
            report.kamino_max_parity_diff,
            report.ratchet_asym_ok
        );
        println!(
            "  mpm_general: steps/s={:.1} lin_err={:.3e} ang_err={:.3e} ok={}",
            report.mpm_general_steps_per_sec,
            report.mpm_general_lin_err,
            report.mpm_general_ang_err,
            report.mpm_general_ok
        );
        println!("  vbd_graph: steps/s={:.1}", report.vbd_graph_steps_per_sec);
        println!("  unified: steps/s={:.1}", report.unified_steps_per_sec);
    }
    if !report.all_ok {
        return Err("newton-gpu-full-bench validation failed".to_string());
    }
    Ok(())
}

#[derive(Serialize)]
struct V4SeriesSysIdCheck {
    ok: bool,
    initial_loss: f64,
    final_loss: f64,
    loss_drop_pct: f64,
    mu_true: f64,
    mu_init: f64,
    mu_recovered: f64,
    mu_rel_err: f64,
    kp_true: f64,
    kp_init: f64,
    kp_recovered: f64,
    kp_rel_err: f64,
    iters: usize,
    converged: bool,
    elapsed_ms: f64,
}

#[derive(Serialize)]
struct NewtonV4CheckReport {
    zero_python: bool,
    all_ok: bool,
    gpu_v4: fg_solver::newton_gpu_v4::NewtonGpuV4Report,
    series_sysid: V4SeriesSysIdCheck,
}

fn check_v4_series_sysid() -> Result<V4SeriesSysIdCheck, String> {
    let t0 = Instant::now();
    let g = 9.81_f64;
    let mu_true = 0.35_f64;
    let mu_init = 0.15_f64;
    let kp_true = 30.0_f64;
    let kp_init = 12.0_f64;
    let half_extents = Vec3::new(0.15, 0.15, 0.10);

    let build_model = |mu_val: f64, kp_val: f64| -> Result<NewtonModel, String> {
        let mut b = NewtonModelBuilder::new();
        let w = b.add_world(Vec3::new(0.0, 0.0, -g));
        let mat = b.add_material(PipelineMaterial {
            mu_fwd: mu_val,
            mu_lat: mu_val,
            restitution: 0.0,
            ..PipelineMaterial::default()
        });
        let ground = b.add_body(NewtonBodySpec {
            world_id: w,
            name: "ground".to_string(),
            mass: 0.0,
            i_body: [0.0; 3],
            is_static: true,
            ..NewtonBodySpec::default()
        });
        let slider = b.add_body(NewtonBodySpec {
            world_id: w,
            name: "slider".to_string(),
            mass: 1.0,
            i_body: sysid_box_inertia(1.0, half_extents),
            // Slide along +EY so Kamino's default t1 = EX x EZ = -EY engages mu_fwd directly.
            initial_pose: Se3::new(
                Vec3::new(0.0, 0.0, half_extents.z() - 0.0005),
                Quat::IDENTITY,
            ),
            initial_vel: make_vec6(Vec3::new(0.0, 1.5, 0.0), Vec3::ZERO),
            ..NewtonBodySpec::default()
        });
        b.add_collider(PipelineCollider {
            body_id: ground,
            world_id: w,
            shape: NpShape::plane(Vec3::EZ, 0.0),
            material_id: mat,
            is_static: true,
            margin: 0.005,
            ..PipelineCollider::default()
        });
        b.add_collider(PipelineCollider {
            body_id: slider,
            world_id: w,
            shape: NpShape::box_shape(half_extents),
            material_id: mat,
            margin: 0.005,
            ..PipelineCollider::default()
        });
        let arm = b.add_body(NewtonBodySpec {
            world_id: w,
            name: "arm".to_string(),
            mass: 1.0,
            i_body: [0.05, 0.05, 0.05],
            initial_pose: Se3::new(Vec3::new(0.25, 0.0, 1.0), Quat::IDENTITY),
            ..NewtonBodySpec::default()
        });
        b.add_joint(NewtonJointSpec {
            world_id: w,
            name: "motor_hinge".to_string(),
            kind: NewtonJointKind::Revolute,
            body_a: ground,
            body_b: Some(arm),
            local_anchor_a: Vec3::new(0.0, 0.0, 1.0),
            local_anchor_b: Vec3::new(-0.25, 0.0, 0.0),
            local_axis_a: Vec3::EY,
            local_axis_b: Vec3::EY,
            motor_kp: kp_val,
            motor_kd: 2.0,
            motor_max_force: 80.0,
            ..NewtonJointSpec::default()
        });
        b.finalize()
    };

    let kamino_cfg = KaminoConfig {
        substeps: 2,
        max_iters: 200,
        tol_primal: 1e-10,
        tol_dual: 1e-10,
        adaptive_rho: true,
        erp: 0.2,
        cfm: 1e-8,
        use_gyroscopic: true,
        ..KaminoConfig::default()
    };
    let solver_spec = NewtonSolverSpec {
        cell_size: 0.5,
        kamino: Some(kamino_cfg),
        ..NewtonSolverSpec::default()
    };
    let dt = 0.01_f64;
    let checkpoint_steps = [5usize, 10, 15, 20];

    let true_model = build_model(mu_true, kp_true)?;
    let init_state = NewtonState::allocate_for(&true_model);
    let mut ctrl = NewtonControl::zero_for(&true_model);
    ctrl.joint_target_pos[0] = 0.8;

    let mut coupled = solver_spec.build_coupled_solver(&true_model)?;
    let mut s0 = init_state.clone();
    let mut s1 = init_state.clone();
    let mut checkpoints = Vec::with_capacity(checkpoint_steps.len());
    let slider_id = 1usize;
    let arm_id = 2usize;
    for step in 1..=20 {
        coupled.step_coupled(&true_model, &mut s0, &mut s1, &ctrl, dt)?;
        if checkpoint_steps.contains(&step) {
            let (v_slider, _) = vec6_lin_ang(s0.body_vel[slider_id]);
            let (v_arm, _) = vec6_lin_ang(s0.body_vel[arm_id]);
            checkpoints.push((
                step,
                NewtonTrajectoryLoss {
                    body_pos_targets: vec![
                        (slider_id, s0.body_pose[slider_id].pos),
                        (arm_id, s0.body_pose[arm_id].pos),
                    ],
                    body_vel_targets: vec![(slider_id, v_slider), (arm_id, v_arm)],
                    w_body_pos: 100.0,
                    w_body_vel: 10.0,
                    ..NewtonTrajectoryLoss::default()
                },
            ));
        }
    }
    let series_loss = NewtonSeriesLoss { checkpoints };

    let base_model = build_model(mu_init, kp_init)?;
    let params = vec![
        NewtonDiffParam::MaterialMuFwd { material_id: 0 },
        NewtonDiffParam::JointMotorKp { joint_id: 0 },
    ];
    let fit_cfg = NewtonSysIdConfig {
        lr: 0.15,
        max_iters: 50,
        fd_eps: 1e-4,
        param_bounds: vec![(0.01, 2.0), (1.0, 200.0)],
        use_log_space: true,
        tol_loss: 1e-12,
        ..NewtonSysIdConfig::default()
    };

    let res = NewtonSysIdOptimizer::fit_series(
        &base_model,
        &init_state,
        std::slice::from_ref(&ctrl),
        &solver_spec,
        &params,
        &series_loss,
        dt,
        &fit_cfg,
    )?;

    let mu_recovered = res.recovered_params[0];
    let kp_recovered = res.recovered_params[1];
    let mu_rel_err = (mu_recovered - mu_true).abs() / mu_true;
    let kp_rel_err = (kp_recovered - kp_true).abs() / kp_true;
    let loss_drop_pct = if res.initial_loss > 0.0 {
        (1.0 - res.final_loss / res.initial_loss) * 100.0
    } else {
        0.0
    };
    let ok = res.initial_loss > 0.0
        && res.final_loss < 0.01 * res.initial_loss
        && mu_rel_err.is_finite()
        && kp_rel_err.is_finite()
        && mu_rel_err < 0.01
        && kp_rel_err < 0.01;

    Ok(V4SeriesSysIdCheck {
        ok,
        initial_loss: res.initial_loss,
        final_loss: res.final_loss,
        loss_drop_pct,
        mu_true,
        mu_init,
        mu_recovered,
        mu_rel_err,
        kp_true,
        kp_init,
        kp_recovered,
        kp_rel_err,
        iters: res.iters_run,
        converged: res.converged,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

fn cmd_newton_v4_check(args: &[String]) -> Result<(), String> {
    let mut n_particles: usize = 512;
    let mut n_cables: usize = 16;
    let mut iters: usize = 20;
    let mut fp64 = true;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--n-particles" => {
                i += 1;
                n_particles = args
                    .get(i)
                    .ok_or("missing --n-particles value")?
                    .parse()
                    .map_err(|_| "invalid --n-particles")?;
            }
            "--n-cables" => {
                i += 1;
                n_cables = args
                    .get(i)
                    .ok_or("missing --n-cables value")?
                    .parse()
                    .map_err(|_| "invalid --n-cables")?;
            }
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .ok_or("missing --iters value")?
                    .parse()
                    .map_err(|_| "invalid --iters")?;
            }
            "--fp64" => fp64 = true,
            "--fp32" => fp64 = false,
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    if n_particles == 0 {
        return Err("--n-particles must be >= 1".to_string());
    }
    if n_cables == 0 {
        return Err("--n-cables must be >= 1".to_string());
    }
    if iters == 0 {
        return Err("--iters must be >= 1".to_string());
    }

    let gpu_v4 =
        fg_solver::newton_gpu_v4::run_newton_gpu_v4_benchmark(n_particles, n_cables, iters, fp64)?;
    let series_sysid = check_v4_series_sysid()?;
    let all_ok = gpu_v4.all_ok && series_sysid.ok;

    let report = NewtonV4CheckReport {
        zero_python: true,
        all_ok,
        gpu_v4,
        series_sysid,
    };

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "  [sparse_mpm]   ok={} steps/s={:.1} lin_err={:.3e} ang_err={:.3e} active_nodes={} overflow={} graph_parity={:.3e}",
            report.gpu_v4.sparse_mpm_ok,
            report.gpu_v4.sparse_mpm_steps_per_sec,
            report.gpu_v4.sparse_lin_err,
            report.gpu_v4.sparse_ang_err,
            report.gpu_v4.sparse_active_nodes,
            report.gpu_v4.sparse_overflow,
            report.gpu_v4.sparse_graph_parity
        );
        println!(
            "  [vram_loop]    ok={} steps/s={:.1} eager={:.1} speedup={:.2}x parity={:.3e} host_bytes={} tension_n={:.3} susp_z={:.4} free_z={:.4} mpm_dv={:.3e}",
            report.gpu_v4.vram_loop_ok,
            report.gpu_v4.loop_steps_per_sec,
            report.gpu_v4.loop_eager_steps_per_sec,
            report.gpu_v4.loop_graph_speedup,
            report.gpu_v4.loop_graph_parity,
            report.gpu_v4.host_bytes_per_step,
            report.gpu_v4.cable_tension_n,
            report.gpu_v4.suspended_z,
            report.gpu_v4.freefall_z,
            report.gpu_v4.mpm_dv_norm
        );
        println!(
            "  [series_sysid] ok={} loss_drop={:.2}% mu_rel_err={:.3e} kp_rel_err={:.3e} iters={} ({:.1}ms)",
            report.series_sysid.ok,
            report.series_sysid.loss_drop_pct,
            report.series_sysid.mu_rel_err,
            report.series_sysid.kp_rel_err,
            report.series_sysid.iters,
            report.series_sysid.elapsed_ms
        );
        println!("fg-cli newton-v4-check | all_ok={}", report.all_ok);
    }
    if !all_ok {
        return Err("one or more newton-v4-check validations failed".to_string());
    }
    Ok(())
}

#[derive(Serialize)]
struct RlTrainCliReport {
    zero_python: bool,
    env: String,
    arch: String,
    out_path: String,
    swb_verified: bool,
    swb_stats: SwbWriteStats,
    train_report: PpoTrainReport,
}

fn cmd_rl_check(args: &[String]) -> Result<(), String> {
    let mut check_gpu = false;
    let mut json_out = false;
    for a in args {
        match a.as_str() {
            "--gpu" => check_gpu = true,
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
    }
    let report = run_rl_selftest(check_gpu)?;
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "  [fd]     lin={:.3e} ln={:.3e} conv1d={:.3e} estnet={:.3e}",
            report.linear_fd_max_rel_err,
            report.layernorm_fd_max_rel_err,
            report.conv1d_fd_max_rel_err,
            report.estnet_fd_max_rel_err
        );
        println!(
            "  [swb]    mlp={:.3e} estnet={:.3e}",
            report.mlp_swb_max_abs_err, report.estnet_swb_max_abs_err
        );
        println!(
            "  [ppo]    toy_reward {:.4} -> {:.4} (improved={})",
            report.ppo_toy_first_reward, report.ppo_toy_last_reward, report.ppo_toy_improved
        );
        if let Some(ref g) = report.gpu_parity {
            let lin_err = g
                .linear_fwd_max_err
                .max(g.linear_bwd_dx_max_err)
                .max(g.linear_bwd_dw_max_err)
                .max(g.linear_bwd_db_max_err);
            let silu_err = g.silu_fwd_max_err.max(g.silu_bwd_max_err);
            let ln_err = g
                .layernorm_fwd_max_err
                .max(g.layernorm_bwd_dx_max_err)
                .max(g.layernorm_bwd_dg_max_err)
                .max(g.layernorm_bwd_db_max_err);
            println!(
                "  [gpu]    ok={} device={} sm={} linear_err={:.3e} silu_err={:.3e} ln_err={:.3e} adamw_err={:.3e}",
                g.all_ok, g.gpu_name, g.arch_sm, lin_err, silu_err, ln_err, g.adamw_max_err
            );
        }
        println!("fg-cli rl-check | all_ok={}", report.all_ok);
    }
    if !report.all_ok {
        return Err("one or more rl-check validations failed".to_string());
    }
    Ok(())
}

fn cmd_rl_train(args: &[String]) -> Result<(), String> {
    let mut env_name = "toy".to_string();
    let mut arch_name = "mlp".to_string();
    let mut n_envs: usize = 16;
    let mut horizon: usize = 16;
    let mut rollouts: usize = 5;
    let mut seed: u64 = 42;
    let mut out_path: Option<PathBuf> = None;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--env" => {
                i += 1;
                env_name = args.get(i).ok_or("missing --env value")?.clone();
            }
            "--arch" => {
                i += 1;
                arch_name = args.get(i).ok_or("missing --arch value")?.clone();
            }
            "--envs" => {
                i += 1;
                n_envs = args
                    .get(i)
                    .ok_or("missing --envs value")?
                    .parse()
                    .map_err(|_| "invalid --envs")?;
            }
            "--horizon" => {
                i += 1;
                horizon = args
                    .get(i)
                    .ok_or("missing --horizon value")?
                    .parse()
                    .map_err(|_| "invalid --horizon")?;
            }
            "--rollouts" => {
                i += 1;
                rollouts = args
                    .get(i)
                    .ok_or("missing --rollouts value")?
                    .parse()
                    .map_err(|_| "invalid --rollouts")?;
            }
            "--seed" => {
                i += 1;
                seed = args
                    .get(i)
                    .ok_or("missing --seed value")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("missing --out value")?));
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    if n_envs == 0 || horizon == 0 || rollouts == 0 {
        return Err("--envs, --horizon, and --rollouts must all be >= 1".to_string());
    }
    let out_file = out_path.ok_or("missing required --out <path.swb>")?;
    let total_batch = n_envs * horizon;
    let minibatch_size = total_batch.clamp(4, 128);
    let ppo_cfg = PpoConfig {
        horizon,
        rollouts,
        epochs: 2,
        minibatch_size,
        seed,
        ..Default::default()
    };

    let (train_report, swb_stats) = match (env_name.as_str(), arch_name.as_str()) {
        ("toy", "mlp") => {
            let mut env = TargetReachVecEnv::new(n_envs, 4, 40, seed);
            let mut model = MlpActorCritic::new(
                env.obs_dim(),
                env.critic_obs_dim(),
                env.act_dim(),
                vec![32, 32],
                Activation::Tanh,
                true,
                0.6,
                seed,
            );
            let rep = train_mlp_ppo(&mut env, &mut model, &ppo_cfg)?;
            let swb = write_mlp_swb(
                &model,
                &MlpSwbExportConfig::for_generic("target_reach_toy", env.act_dim()),
                &out_file,
            )?;
            (rep, swb)
        }
        ("go2", "mlp") => {
            let mut env = Go2VecRlEnv::new(n_envs, 100)?;
            let mut model = MlpActorCritic::new(
                env.obs_dim(),
                env.critic_obs_dim(),
                env.act_dim(),
                vec![64, 64],
                Activation::Elu(1.0),
                false,
                0.5,
                seed,
            );
            let rep = train_mlp_ppo(&mut env, &mut model, &ppo_cfg)?;
            let mut exp = MlpSwbExportConfig::for_go2(env.act_dim());
            exp.q_default = env.q_default();
            let swb = write_mlp_swb(&model, &exp, &out_file)?;
            (rep, swb)
        }
        ("v2_6seg", "mlp") => {
            let mut env =
                NewtonV2VecRlEnv::new(n_envs, NewtonV2TerrainPreset::RigidFloor, 0.02, 100)?;
            let mut model = MlpActorCritic::new(
                env.obs_dim(),
                env.critic_obs_dim(),
                env.act_dim(),
                vec![128, 128],
                Activation::Elu(1.0),
                true,
                0.5,
                seed,
            );
            let rep = train_mlp_ppo(&mut env, &mut model, &ppo_cfg)?;
            let swb = write_mlp_swb(
                &model,
                &MlpSwbExportConfig::for_generic("serpworm_v2_6seg", env.act_dim()),
                &out_file,
            )?;
            (rep, swb)
        }
        ("v2_6seg", "estnet") => {
            let mut env =
                NewtonV2VecRlEnv::new(n_envs, NewtonV2TerrainPreset::RigidFloor, 0.02, 100)?;
            let mut model = EstNetActorCritic::default_v2(
                env.obs_dim(),
                24,
                env.act_dim(),
                env.est_dim(),
                env.critic_obs_dim(),
                seed,
            );
            let (op, os, ap, asgn) = v2_71d_mirror_tables();
            let rep =
                train_estnet_ppo(&mut env, &mut model, &ppo_cfg, Some((&op, &os)), Some((&ap, &asgn)))?;
            let swb = write_estnet_swb(&model, &EstNetSwbExportConfig::default(), &out_file)?;
            (rep, swb)
        }
        (e, a) => {
            return Err(format!(
                "unsupported (--env '{e}', --arch '{a}'); supported: (toy, mlp), (go2, mlp), (v2_6seg, mlp|estnet)"
            ));
        }
    };

    let _arc = SwbArchive::from_file(&out_file)?;
    let report = RlTrainCliReport {
        zero_python: true,
        env: env_name,
        arch: arch_name,
        out_path: out_file.display().to_string(),
        swb_verified: true,
        swb_stats,
        train_report,
    };

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "fg-cli rl-train | env={} arch={} envs={} horizon={} rollouts={} steps={} params={} reward {:.4}->{:.4} ({:.1} steps/s) out={} ({} bytes, crc=0x{:08x})",
            report.env,
            report.arch,
            report.train_report.n_envs,
            report.train_report.horizon,
            report.train_report.rollouts,
            report.train_report.total_env_steps,
            report.train_report.total_params,
            report.train_report.first_reward,
            report.train_report.last_reward,
            report.train_report.env_steps_per_s,
            report.out_path,
            report.swb_stats.file_bytes,
            report.swb_stats.crc32,
        );
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    let res = match args[0].as_str() {
        "info" => cmd_info(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "nvrtc-check" => cmd_nvrtc_check(&args[1..]),
        "wave-check" => cmd_wave_check(&args[1..]),
        "wave-bench" => cmd_wave_bench(&args[1..]),
        "deploy-bench" => cmd_deploy_bench(&args[1..]),
        "parity-v2" => cmd_parity_v2(&args[1..]),
        "v2-sim" => cmd_v2_sim(&args[1..]),
        "load-scene" => cmd_load_scene(&args[1..]),
        "core-check" => cmd_core_check(&args[1..]),
        "core-bench" => cmd_core_bench(&args[1..]),
        "newton-check" => cmd_newton_check(&args[1..]),
        "newton-bench" => cmd_newton_bench(&args[1..]),
        "newton-v2-check" => cmd_newton_v2_check(&args[1..]),
        "newton-sysid-check" => cmd_newton_sysid_check(&args[1..]),
        "newton-v3-check" => cmd_newton_v3_check(&args[1..]),
        "newton-gpu-bench" => cmd_newton_gpu_bench(&args[1..]),
        "newton-gpu-full-bench" => cmd_newton_gpu_full_bench(&args[1..]),
        "newton-v4-check" => cmd_newton_v4_check(&args[1..]),
        "rl-check" => cmd_rl_check(&args[1..]),
        "rl-train" => cmd_rl_train(&args[1..]),
        _ => usage(),
    };
    if let Err(e) = res {
        eprintln!("fg-cli error: {e}");
        process::exit(1);
    }
}
