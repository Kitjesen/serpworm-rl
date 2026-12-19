//! `serpworm-rt`: Zero-dependency pure-Rust CLI for benchmarking, verifying, and running
//! closed-loop HIL mock trials with exported `.swb` SerpWorm policies.

use std::env;
use std::fs;
use std::process;

use serpworm_deploy_rs::{
    simd_backend_name, HilUdpServer, MlpRuntime, MockLoopbackBus, ModelType, SerpWormRuntime,
    SwbArchive, TendonPairing, V2PolicyController,
};

fn usage() -> ! {
    eprintln!(
        "serpworm-rt — Zero-Dependency Pure-Rust Universal FlexGraph/SerpWorm Onboard Runtime\n\
         \n\
         USAGE:\n\
           serpworm-rt bench    [--model] <model.swb> [--iters N] [--warmup N] [--json]\n\
           serpworm-rt verify   [--model] <model.swb> [--obs <f32.bin>] [--ref-action <f32.bin>] [--tol 1e-5]\n\
           serpworm-rt run-mock <model.swb> [--cycles N] [--vx M_S] [--wz RAD_S] [--inject-tilt-at C] [--inject-timeout-at C]\n\
           serpworm-rt hil-udp  [--model] <model.swb> [--bind 127.0.0.1:15000] [--max-packets N]\n"
    );
    process::exit(2);
}

fn read_f32_le_file(path: &str) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read '{path}': {e}"))?;
    if bytes.len() % 4 != 0 {
        return Err(format!("file '{path}' byte length {} is not a multiple of 4", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        usage();
    }
    let mut path_opt: Option<String> = None;
    let mut iters: usize = 5000;
    let mut warmup: usize = 200;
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
    let path = path_opt.ok_or("missing model .swb path")?;

    let archive = SwbArchive::from_file(&path)?;
    if archive.meta.model_type == ModelType::MlpActor {
        let mut rt = MlpRuntime::from_archive(archive)?;
        let stats = rt.bench_inference(iters, warmup);
        let hz = if stats.p50_us > 0.0 { 1e6 / stats.p50_us } else { 0.0 };
        if json_out {
            println!(
                "{{\"model_type\":\"mlp_actor\",\"robot_name\":\"{}\",\"obs_dim\":{},\"frame_size\":{},\"history_len\":1,\"act_dim\":{},\"action_size\":{},\"activation\":\"{}\",\"params\":{},\"file_bytes\":{},\"simd\":\"{}\",\"iters\":{},\"min_us\":{:.3},\"mean_us\":{:.3},\"p50_us\":{:.3},\"p95_us\":{:.3},\"p99_us\":{:.3},\"p99_9_us\":{:.3},\"max_us\":{:.3},\"p50_hz\":{:.1}}}",
                rt.meta.robot_name,
                rt.model.obs_dim,
                rt.model.obs_dim,
                rt.model.act_dim,
                rt.model.act_dim,
                rt.model.activation.as_str(),
                rt.total_params,
                rt.file_bytes,
                simd_backend_name(),
                stats.iters,
                stats.min_us,
                stats.mean_us,
                stats.p50_us,
                stats.p95_us,
                stats.p99_us,
                stats.p99_9_us,
                stats.max_us,
                hz,
            );
        } else {
            println!(
                "serpworm-rt bench | model=mlp_actor robot={} ({}D -> {:?} -> {}D, {}) | params={} | file={} B | simd={}",
                rt.meta.robot_name,
                rt.model.obs_dim,
                rt.model.layer_dims,
                rt.model.act_dim,
                rt.model.activation.as_str(),
                rt.total_params,
                rt.file_bytes,
                simd_backend_name(),
            );
            println!(
                "  iters={}  min={:.2} us  mean={:.2} us  p50={:.2} us  p95={:.2} us  p99={:.2} us  p99.9={:.2} us  max={:.2} us  ({:.0} Hz @ p50)",
                stats.iters,
                stats.min_us,
                stats.mean_us,
                stats.p50_us,
                stats.p95_us,
                stats.p99_us,
                stats.p99_9_us,
                stats.max_us,
                hz,
            );
        }
        return Ok(());
    }

    if archive.meta.action_size == 17
        || archive.meta.tendon_pairing == TendonPairing::Independent12d
    {
        let total_params = archive.total_params();
        let file_bytes = archive.file_bytes;
        let mut rt = V2PolicyController::from_archive(archive)?;
        let stats = rt.bench_inference(iters, warmup);
        let hz = if stats.p50_us > 0.0 {
            1e6 / stats.p50_us
        } else {
            0.0
        };
        if json_out {
            println!(
                "{{\"model_type\":\"{}\",\"frame_size\":{},\"history_len\":{},\"action_size\":{},\"plan_horizon\":{},\"params\":{},\"file_bytes\":{},\"simd\":\"{}\",\"iters\":{},\"min_us\":{:.3},\"mean_us\":{:.3},\"p50_us\":{:.3},\"p95_us\":{:.3},\"p99_us\":{:.3},\"p99_9_us\":{:.3},\"max_us\":{:.3},\"p50_hz\":{:.1}}}",
                rt.meta.model_type.as_str(),
                rt.meta.frame_size,
                rt.meta.history_len,
                rt.meta.action_size,
                rt.meta.plan_horizon,
                total_params,
                file_bytes,
                simd_backend_name(),
                stats.iters,
                stats.min_us,
                stats.mean_us,
                stats.p50_us,
                stats.p95_us,
                stats.p99_us,
                stats.p99_9_us,
                stats.max_us,
                hz,
            );
        } else {
            println!(
                "serpworm-rt bench | model={} ({}D x H={}, K_plan={}) | params={} | file={} B | simd={}",
                rt.meta.model_type.as_str(),
                rt.meta.frame_size,
                rt.meta.history_len,
                rt.meta.plan_horizon,
                total_params,
                file_bytes,
                simd_backend_name(),
            );
            println!(
                "  iters={}  min={:.2} us  mean={:.2} us  p50={:.2} us  p95={:.2} us  p99={:.2} us  p99.9={:.2} us  max={:.2} us  ({:.0} Hz @ p50)",
                stats.iters,
                stats.min_us,
                stats.mean_us,
                stats.p50_us,
                stats.p95_us,
                stats.p99_us,
                stats.p99_9_us,
                stats.max_us,
                hz,
            );
        }
        return Ok(());
    }

    let mut rt = SerpWormRuntime::from_archive(archive, true, false)?;
    let stats = rt.bench_inference(iters, warmup);
    let hz = if stats.p50_us > 0.0 { 1e6 / stats.p50_us } else { 0.0 };

    if json_out {
        println!(
            "{{\"model_type\":\"{}\",\"frame_size\":{},\"history_len\":{},\"action_size\":{},\"plan_horizon\":{},\"params\":{},\"file_bytes\":{},\"simd\":\"{}\",\"iters\":{},\"min_us\":{:.3},\"mean_us\":{:.3},\"p50_us\":{:.3},\"p95_us\":{:.3},\"p99_us\":{:.3},\"p99_9_us\":{:.3},\"max_us\":{:.3},\"p50_hz\":{:.1}}}",
            rt.meta.model_type.as_str(),
            rt.meta.frame_size,
            rt.meta.history_len,
            rt.meta.action_size,
            rt.meta.plan_horizon,
            rt.total_params,
            rt.file_bytes,
            simd_backend_name(),
            stats.iters,
            stats.min_us,
            stats.mean_us,
            stats.p50_us,
            stats.p95_us,
            stats.p99_us,
            stats.p99_9_us,
            stats.max_us,
            hz,
        );
    } else {
        println!(
            "serpworm-rt bench | model={} ({}D x H={}, K_plan={}) | params={} | file={} B | simd={}",
            rt.meta.model_type.as_str(),
            rt.meta.frame_size,
            rt.meta.history_len,
            rt.meta.plan_horizon,
            rt.total_params,
            rt.file_bytes,
            simd_backend_name(),
        );
        println!(
            "  iters={}  min={:.2} us  mean={:.2} us  p50={:.2} us  p95={:.2} us  p99={:.2} us  p99.9={:.2} us  max={:.2} us  ({:.0} Hz @ p50)",
            stats.iters,
            stats.min_us,
            stats.mean_us,
            stats.p50_us,
            stats.p95_us,
            stats.p99_us,
            stats.p99_9_us,
            stats.max_us,
            hz,
        );
    }
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        usage();
    }
    let mut path_opt: Option<String> = None;
    let mut obs_path: Option<String> = None;
    let mut ref_act_path: Option<String> = None;
    let mut tol: f32 = 1e-5;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                path_opt = Some(args.get(i).ok_or("missing --model value")?.clone());
            }
            "--obs" => {
                i += 1;
                obs_path = Some(args.get(i).ok_or("missing --obs value")?.clone());
            }
            "--ref-action" => {
                i += 1;
                ref_act_path = Some(args.get(i).ok_or("missing --ref-action value")?.clone());
            }
            "--tol" => {
                i += 1;
                tol = args
                    .get(i)
                    .ok_or("missing --tol value")?
                    .parse()
                    .map_err(|_| "invalid --tol")?;
            }
            other if !other.starts_with("--") && path_opt.is_none() => {
                path_opt = Some(other.to_string());
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    let path = path_opt.ok_or("missing model .swb path")?;

    let archive = SwbArchive::from_file(&path)?;
    let crc = archive.crc32;
    let n_tensors = archive.tensors.len();
    let n_params = archive.total_params();

    if archive.meta.model_type == ModelType::MlpActor {
        let mut rt = MlpRuntime::from_archive(archive)?;
        let obs = match obs_path {
            Some(p) => read_f32_le_file(&p)?,
            None => vec![0.0f32; rt.model.obs_dim],
        };
        let mut action = vec![0.0f32; rt.model.act_dim];
        rt.infer(&obs, &mut action)?;
        for &v in &action {
            if !v.is_finite() {
                return Err("non-finite action produced during verify".to_string());
            }
        }
        let mut max_diff_str = String::from("n/a");
        if let Some(rp) = ref_act_path {
            let ref_act = read_f32_le_file(&rp)?;
            if ref_act.len() != action.len() {
                return Err(format!(
                    "ref action length {} != model act_dim {}",
                    ref_act.len(),
                    action.len()
                ));
            }
            let mut max_diff = 0.0f32;
            for (a, b) in action.iter().zip(ref_act.iter()) {
                max_diff = max_diff.max((a - b).abs());
            }
            max_diff_str = format!("{max_diff:.3e}");
            if max_diff >= tol {
                return Err(format!(
                    "action parity failed: max_abs_diff={max_diff:.3e} >= tol={tol:.3e}"
                ));
            }
        }
        println!(
            "OK | model=mlp_actor | robot={} | {}D->{}D | tensors={} | params={} | crc32=0x{:08X} | max_abs_diff={}",
            rt.meta.robot_name,
            rt.model.obs_dim,
            rt.model.act_dim,
            n_tensors,
            n_params,
            crc,
            max_diff_str
        );
        return Ok(());
    }

    if archive.meta.action_size == 17
        || archive.meta.tendon_pairing == TendonPairing::Independent12d
    {
        let mut rt = V2PolicyController::from_archive(archive)?;
        let obs = match obs_path {
            Some(p) => read_f32_le_file(&p)?,
            None => vec![0.0f32; rt.meta.history_len * rt.meta.frame_size],
        };
        let (action, est_opt) = rt.infer_raw(&obs)?;
        for &v in &action {
            if !v.is_finite() {
                return Err("non-finite action produced during verify".to_string());
            }
        }
        if let Some(est) = &est_opt {
            for &v in est {
                if !v.is_finite() {
                    return Err("non-finite est produced during verify".to_string());
                }
            }
        }
        let mut max_diff_str = String::from("n/a");
        if let Some(rp) = ref_act_path {
            let ref_act = read_f32_le_file(&rp)?;
            if ref_act.len() != action.len() {
                return Err(format!(
                    "ref action length {} != model action_size {}",
                    ref_act.len(),
                    action.len()
                ));
            }
            let mut max_diff = 0.0f32;
            for (a, b) in action.iter().zip(ref_act.iter()) {
                let d = (a - b).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
            max_diff_str = format!("{max_diff:.3e}");
            if max_diff >= tol {
                return Err(format!(
                    "action parity failed: max_abs_diff={max_diff:.3e} >= tol={tol:.3e}"
                ));
            }
        }
        println!(
            "OK | model={} | {}D x H={} | tensors={} | params={} | crc32=0x{:08X} | max_abs_diff={}",
            rt.meta.model_type.as_str(),
            rt.meta.frame_size,
            rt.meta.history_len,
            n_tensors,
            n_params,
            crc,
            max_diff_str
        );
        return Ok(());
    }

    let mut rt = SerpWormRuntime::from_archive(archive, true, false)?;

    let obs = match obs_path {
        Some(p) => read_f32_le_file(&p)?,
        None => vec![0.0f32; rt.meta.history_len * rt.meta.frame_size],
    };
    let out = rt.infer_raw(&obs)?;
    for &v in &out.action[..out.action_len] {
        if !v.is_finite() {
            return Err("non-finite action produced during verify".to_string());
        }
    }
    for &v in &out.est[..out.est_len] {
        if !v.is_finite() {
            return Err("non-finite est produced during verify".to_string());
        }
    }
    for &v in &out.risk[..out.risk_len] {
        if !v.is_finite() {
            return Err("non-finite risk produced during verify".to_string());
        }
    }

    let mut max_diff_str = String::from("n/a");
    if let Some(rp) = ref_act_path {
        let ref_act = read_f32_le_file(&rp)?;
        if ref_act.len() != out.action_len {
            return Err(format!(
                "ref action length {} != model action_size {}",
                ref_act.len(),
                out.action_len
            ));
        }
        let mut max_diff = 0.0f32;
        for (a, b) in out.action[..out.action_len].iter().zip(ref_act.iter()) {
            let d = (a - b).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        max_diff_str = format!("{max_diff:.3e}");
        if max_diff >= tol {
            return Err(format!(
                "action parity failed: max_abs_diff={max_diff:.3e} >= tol={tol:.3e}"
            ));
        }
    }

    println!(
        "OK | model={} | {}D x H={} | tensors={} | params={} | crc32=0x{:08X} | max_abs_diff={}",
        rt.meta.model_type.as_str(),
        rt.meta.frame_size,
        rt.meta.history_len,
        n_tensors,
        n_params,
        crc,
        max_diff_str
    );
    Ok(())
}

fn cmd_run_mock(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        usage();
    }
    let path = &args[0];
    let mut cycles: usize = 30;
    let mut vx: f64 = 0.10;
    let mut wz: f64 = 0.0;
    let mut inject_tilt_at: Option<usize> = None;
    let mut inject_timeout_at: Option<usize> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--cycles" => {
                i += 1;
                cycles = args
                    .get(i)
                    .ok_or("missing --cycles")?
                    .parse()
                    .map_err(|_| "invalid --cycles")?;
            }
            "--vx" => {
                i += 1;
                vx = args
                    .get(i)
                    .ok_or("missing --vx")?
                    .parse()
                    .map_err(|_| "invalid --vx")?;
            }
            "--wz" => {
                i += 1;
                wz = args
                    .get(i)
                    .ok_or("missing --wz")?
                    .parse()
                    .map_err(|_| "invalid --wz")?;
            }
            "--inject-tilt-at" => {
                i += 1;
                inject_tilt_at = Some(
                    args.get(i)
                        .ok_or("missing --inject-tilt-at")?
                        .parse()
                        .map_err(|_| "invalid --inject-tilt-at")?,
                );
            }
            "--inject-timeout-at" => {
                i += 1;
                inject_timeout_at = Some(
                    args.get(i)
                        .ok_or("missing --inject-timeout-at")?
                        .parse()
                        .map_err(|_| "invalid --inject-timeout-at")?,
                );
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    let mut rt = SerpWormRuntime::from_swb_file(path, true, false)?;
    let mut bus = MockLoopbackBus::from_hardware(&rt.meta.hardware, rt.meta.sensor_dt_s);
    let mut last_sensor = None;
    let mut pol_sum_us = 0.0f64;
    let mut pol_max_us = 0.0f64;
    let mut estop_cycles = 0usize;
    let mut last_faults = 0u32;

    for c in 0..cycles {
        if inject_tilt_at == Some(c) {
            bus.inject_tilt_deg(60.0);
        }
        if inject_timeout_at == Some(c) {
            bus.inject_bus_timeout(true);
        }
        let cyc = rt
            .run_policy_cycle(&mut bus, [vx, wz, 0.0], None, None, last_sensor)
            .map_err(|e| e.to_string())?;
        pol_sum_us += cyc.policy.latency_us;
        if cyc.policy.latency_us > pol_max_us {
            pol_max_us = cyc.policy.latency_us;
        }
        if cyc.last_tick.safety.estop_active {
            estop_cycles += 1;
        }
        last_faults = cyc.last_tick.safety.faults;
        last_sensor = Some(cyc.last_sensor);
    }

    let mean_us = if cycles > 0 { pol_sum_us / cycles as f64 } else { 0.0 };
    println!(
        "serpworm-rt run-mock | model={} | cycles={} | tx_pkts={} | rx_pkts={} | estop_cycles={} | last_faults=0x{:X} | policy_mean={:.2} us | policy_max={:.2} us",
        rt.meta.model_type.as_str(),
        cycles,
        bus.packets_tx,
        bus.packets_rx,
        estop_cycles,
        last_faults,
        mean_us,
        pol_max_us,
    );
    Ok(())
}

fn cmd_hil_udp(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        usage();
    }
    let mut path_opt: Option<String> = None;
    let mut bind_addr = "127.0.0.1:15000".to_string();
    let mut max_packets: Option<u64> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                path_opt = Some(args.get(i).ok_or("missing --model value")?.clone());
            }
            "--bind" => {
                i += 1;
                bind_addr = args.get(i).ok_or("missing --bind value")?.clone();
            }
            "--max-packets" => {
                i += 1;
                max_packets = Some(
                    args.get(i)
                        .ok_or("missing --max-packets value")?
                        .parse()
                        .map_err(|_| "invalid --max-packets")?,
                );
            }
            other if !other.starts_with("--") && path_opt.is_none() => {
                path_opt = Some(other.to_string());
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    let path = path_opt.ok_or("missing model .swb path")?;
    let mut srv = HilUdpServer::start_from_swb(&path, &bind_addr, max_packets)?;
    println!(
        "serpworm-rt hil-udp | listening={} | model={} | max_packets={:?}",
        srv.local_addr(),
        path,
        max_packets
    );
    if let Some(lim) = max_packets {
        loop {
            let st = srv.stats();
            if st.packets_rx >= lim {
                println!(
                    "serpworm-rt hil-udp | served={} crc_err={} seq_gaps={} faults={} p50={:.2}us p99={:.2}us",
                    st.packets_rx, st.crc_errors, st.seq_gaps, st.watchdog_faults, st.p50_proc_us, st.p99_proc_us
                );
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        srv.stop();
    } else {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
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
        "bench" => cmd_bench(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        "run-mock" => cmd_run_mock(&args[1..]),
        "hil-udp" => cmd_hil_udp(&args[1..]),
        _ => usage(),
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        process::exit(1);
    }
}
