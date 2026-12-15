//! `fg-cli`: Standalone Zero-Python FlexGraph Pure-Rust CLI.
//!
//! Subcommands:
//! - `fg-cli info [--json]`
//! - `fg-cli bench [--mode go2|unified|compound|all] [--batch N] [--steps S] [--json]`
//! - `fg-cli nvrtc-check [--n N] [--json]`
//! - `fg-cli deploy-bench --model <path.swb> [--iters N] [--warmup N] [--json]`

use std::env;
use std::process;
use std::sync::Arc;
use std::time::Instant;

use fg_solver::{
    build_go2_tree_rs, probe_nvrtc_cuda, CompoundShapeRs, DynamicRigidBodyRs, FeatherstoneBatchPool,
    FeatherstoneConfig, FeatherstoneSolver, NvrtcCudaRuntime, RigidShapeRs, UnifiedCpuBatchWorldRs,
    UnifiedCpuWorldRs, UnifiedWorldConfigRs,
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
           fg-cli deploy-bench [--model] <path.swb> [--iters N] [--warmup N] [--json]\n"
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

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    let res = match args[0].as_str() {
        "info" => cmd_info(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "nvrtc-check" => cmd_nvrtc_check(&args[1..]),
        "deploy-bench" => cmd_deploy_bench(&args[1..]),
        _ => usage(),
    };
    if let Err(e) = res {
        eprintln!("fg-cli error: {e}");
        process::exit(1);
    }
}
