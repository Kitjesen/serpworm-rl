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

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::ptr;
use std::sync::Arc;
use std::time::Instant;

use fg_contact::{
    decompose_mesh_into_convex_parts, detect_manifolds_batch, solve_ccd_batch, CcdToiQuery,
    CollisionFilter, CollisionGroupMask, MeshDecompConfig, NpQueryPair, NpShape,
};
use fg_math::{Quat, Se3, Vec3};
use fg_robots::{
    gltf_to_rigid_flex_graph, load_gltf_file, load_graph_from_path, load_usda_file,
    usda_to_rigid_flex_graph, GltfGraphOptions, SerpWormV2Topology, UsdaGraphOptions,
    V2_NUM_PLATES, V2_NUM_SEGMENTS,
};
use fg_solver::{
    build_go2_tree_rs, compile_articulation_topology, compute_rnea, eval_mpm_stress_return,
    eval_visuotactile_pad_mesh, identify_torque_dynamics, make_box_mesh, make_straight_rod,
    muscle_fl, muscle_fp, muscle_fv, probe_nvrtc_cuda, sample_lidar_heightmap_batch,
    ArticulationTreeRs, CompoundShapeRs, CosseratRodConfig, CosseratRodSolverRs,
    DeformableTerrainConfig, DeformableTerrainRs, DfsphConfig, DfsphFluidSolverRs,
    DfsphParticleState, DynamicRigidBodyRs, ElectroMechActuatorCfg, ElectroMechModel,
    ElectroMechState, FeatherstoneBatchPool, FeatherstoneConfig, FeatherstoneSolver,
    GraphTopologyInput, LidarHeightmapCfg, MpmMaterialCfg, MuscleActuatorCfg, MuscleActuatorModel,
    NvrtcCudaRuntime, RigidBuoyantBody, RigidShapeRs, RustCcdGpu, RustCosseratRodGpu,
    RustDeformableTerrainGpu, RustFusedGpuCore, RustV2CoupledEngine, RustVbdTetGpu,
    SceneColliderFilterRs, SceneMaterialRs, SceneModelRs, SimStateRs, TactileMotion,
    TerramechContactBody, TopoActuatorInput, TopoBodyInput, TopoJointInput, TorqueSysIdConfig,
    TorqueTrajectorySample, TriMeshBvh, UnifiedCpuBatchWorldRs, UnifiedCpuWorldRs,
    UnifiedWorldConfigRs, V2CommandSource, V2PolicySource, V2RenderConfig, V2TerrainConfig,
    V2TerrainKind, V2TerrainSummary, VbdTetConfig, VbdTetMesh, VbdTetSolverRs, VisuotactileCfg,
    TERRAMECH_PRESETS,
};
use serde::Serialize;
use serpworm_deploy_rs::{
    simd_backend_name, MlpRuntime, ModelType, SerpWormRuntime, SwbArchive,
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
           fg-cli core-bench   [--iters N] [--json]\n"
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
        _ => usage(),
    };
    if let Err(e) = res {
        eprintln!("fg-cli error: {e}");
        process::exit(1);
    }
}
