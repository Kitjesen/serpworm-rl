"""Phase-8/9 Track 3 Tests: All-4-Robot Pure-Rust MuJoCo 4.1+ HIL, Real-Time UDP HIL Bridge & Standalone fg-cli."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pytest
import torch

from flexgraph.deploy_rust import (
    GenericSafetyFault,
    ROBOT_CHECKPOINT_DEFAULTS,
    RustHilUdpClient,
    RustHilUdpServer,
    RustMlpPolicyRuntime,
    benchmark_rust_swb,
    export_robot_preset_to_swb,
    find_fg_cli,
    read_swb_header,
    run_rust_mujoco_hil,
)
from flexgraph.lab.fast_ppo import AsymmetricActorCritic


def _load_pytorch_actor_from_ckpt(ckpt_path: Path) -> AsymmetricActorCritic:
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ck.get('cfg', {})
    model = AsymmetricActorCritic(
        obs_dim=int(ck['obs_dim']),
        critic_obs_dim=int(ck['critic_obs_dim']),
        action_dim=int(ck['action_dim']),
        actor_hidden_dims=tuple(cfg.get('actor_hidden_dims', (512, 256, 128))),
        critic_hidden_dims=tuple(cfg.get('critic_hidden_dims', (512, 256, 128))),
        activation=str(cfg.get('activation', 'elu')),
        normalize_obs=bool(cfg.get('normalize_obs', True)),
        obs_clip=float(cfg.get('obs_clip', 10.0)),
    )
    model.load_state_dict(ck['model'])
    model.eval()
    return model


# ============================================================================
# 1. All-4-Robot SWB Export, <1e-5 Numerical Parity & Quiet Latency (p50..p99.9)
# ============================================================================

def test_all_4_robots_swb_export_parity_and_latency(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    summary: dict[str, dict[str, float | int | str]] = {}

    for preset, meta in ROBOT_CHECKPOINT_DEFAULTS.items():
        ckpt_path = Path(meta['checkpoint'])
        assert ckpt_path.exists(), f'Missing checkpoint for {preset}: {ckpt_path}'

        swb_path = tmp_path / f'{preset}.swb'
        exp = export_robot_preset_to_swb(preset, swb_path)
        hdr = read_swb_header(swb_path, verify_crc=True)
        assert hdr['crc_ok'] is True
        assert exp['obs_dim'] == meta['obs_dim']
        assert exp['act_dim'] == meta['act_dim']
        assert swb_path.stat().st_size < ckpt_path.stat().st_size

        pt_model = _load_pytorch_actor_from_ckpt(ckpt_path)
        max_diff = 0.0
        with RustMlpPolicyRuntime(swb_path) as rt:
            assert rt.obs_dim == meta['obs_dim']
            assert rt.act_dim == meta['act_dim']
            for k in range(32):
                if k == 0:
                    obs = np.zeros(rt.obs_dim, dtype=np.float32)
                elif k == 1:
                    obs = np.linspace(-2.0, 2.0, rt.obs_dim, dtype=np.float32)
                else:
                    obs = rng.normal(0.0, 1.5, size=rt.obs_dim).astype(np.float32)
                with torch.no_grad():
                    ref = pt_model.act_inference(torch.from_numpy(obs)[None, :])[0].numpy()
                got = rt.infer(obs)
                diff = float(np.max(np.abs(got - ref)))
                max_diff = max(max_diff, diff)

            bench = rt.bench_us(iters=4000, warmup=300)

        assert max_diff < 1e-5, f'{preset}: Rust vs PyTorch max_abs_diff={max_diff:.2e} >= 1e-5'
        assert bench['p50_us'] < 45.0, f'{preset}: slow p50={bench["p50_us"]:.2f} us'
        assert bench['p99_9_us'] >= bench['p99_us'] >= bench['p95_us'] >= bench['p50_us'] > 0.0

        summary[preset] = {
            'obs_dim': rt.obs_dim,
            'act_dim': rt.act_dim,
            'pt_bytes': ckpt_path.stat().st_size,
            'swb_bytes': swb_path.stat().st_size,
            'max_abs_diff': max_diff,
            'p50_us': round(bench['p50_us'], 3),
            'p95_us': round(bench['p95_us'], 3),
            'p99_us': round(bench['p99_us'], 3),
            'p99_9_us': round(bench['p99_9_us'], 3),
        }

    print(f'\n[All-4-Robot Pure-Rust Parity & Latency]\n{json.dumps(summary, indent=2)}')


# ============================================================================
# 2. All-4-Robot Live Pure-Rust Inference inside Independent MuJoCo 4.1+
# ============================================================================

def test_all_4_robots_live_pure_rust_mujoco_hil(tmp_path: Path) -> None:
    mujoco = pytest.importorskip('mujoco')
    mj_ver = str(mujoco.__version__)
    assert int(mj_ver.split('.')[0]) >= 4, f'Expected MuJoCo 4.x, got {mj_ver}'
    results: dict[str, object] = {}

    # 1. Unitree Go2 Flat Trot (6.0 s, cmd_vx = 1.0 m/s, 0 falls!)
    go2_flat_swb = tmp_path / 'go2_flat.swb'
    export_robot_preset_to_swb('go2_flat', go2_flat_swb)
    r_go2_flat = run_rust_mujoco_hil('go2_flat', go2_flat_swb, duration_s=6.0, cmd_vx=1.0)
    results['go2_flat'] = r_go2_flat
    assert r_go2_flat['falls'] == 0, f'Go2 flat fell: {r_go2_flat}'
    assert r_go2_flat['mean_vx_m_s'] > 0.85, f'Go2 flat low vx: {r_go2_flat}'
    assert r_go2_flat['distance_x_m'] > 4.5, f'Go2 flat short dist: {r_go2_flat}'

    # 2. Unitree Go2 Pure-BVH Stairs (8.0 s, cmd_vx = 0.65 m/s, 0 falls, 10/10 stairs!)
    go2_stairs_swb = tmp_path / 'go2_stairs.swb'
    export_robot_preset_to_swb('go2_stairs', go2_stairs_swb)
    r_go2_stairs = run_rust_mujoco_hil('go2_stairs', go2_stairs_swb, duration_s=8.0, cmd_vx=0.65)
    results['go2_stairs'] = r_go2_stairs
    assert r_go2_stairs['falls'] == 0, f'Go2 stairs fell: {r_go2_stairs}'
    assert r_go2_stairs['steps_climbed'] == 10, f'Expected 10/10 stairs climbed: {r_go2_stairs}'
    assert r_go2_stairs['height_gain_m'] > 0.70, f'Low height gain: {r_go2_stairs}'

    # 3. Unitree G1 23-DoF Humanoid Walking (6.0 s, cmd_vx = 0.70 m/s, 0 falls!)
    g1_swb = tmp_path / 'g1_walk.swb'
    export_robot_preset_to_swb('g1_walk', g1_swb)
    r_g1 = run_rust_mujoco_hil('g1_walk', g1_swb, duration_s=6.0, cmd_vx=0.70)
    results['g1_walk'] = r_g1
    assert r_g1['falls'] == 0, f'G1 fell: {r_g1}'
    assert r_g1['distance_x_m'] > 2.5, f'G1 short walk dist: {r_g1}'
    assert r_g1['mean_vx_m_s'] > 0.45, f'G1 low vx: {r_g1}'

    # 4. Franka Panda Cube Grasp & Lift (3/3 workspace positions, condim=4, <mimic>!)
    franka_swb = tmp_path / 'franka_grasp.swb'
    export_robot_preset_to_swb('franka_grasp', franka_swb)
    franka_cases = [(0.33, 0.0), (0.35, 0.025), (0.32, -0.010)]
    r_franka_list = [
        run_rust_mujoco_hil('franka_grasp', franka_swb, duration_s=2.4, cube_xy=xy)
        for xy in franka_cases
    ]
    results['franka_grasp'] = r_franka_list
    assert all(r['success'] for r in r_franka_list), f'Franka failed lift: {r_franka_list}'
    for r in r_franka_list:
        assert r['mujoco_version'] == mj_ver
        assert r['lift_final_m'] > 0.14
        assert r['ee_cube_err_mm'] < 25.0
        assert r['max_mimic_err_rad'] < 5e-3
    assert r_go2_flat['mujoco_version'] == mj_ver
    assert r_go2_stairs['mujoco_version'] == mj_ver
    assert r_g1['mujoco_version'] == mj_ver

    print(f'\n[All-4-Robot Pure-Rust MuJoCo {mj_ver} HIL Results]\n{json.dumps(results, indent=2)}')


# ============================================================================
# 3. Real-Time 500 Hz Localhost UDP HIL Bridge (CRC32 + Watchdog + Jitter + Live MuJoCo)
# ============================================================================

def test_realtime_udp_hil_500hz_loopback_and_live_mujoco(tmp_path: Path) -> None:
    go2_swb = tmp_path / 'go2_flat_udp.swb'
    export_robot_preset_to_swb('go2_flat', go2_swb)

    with RustMlpPolicyRuntime(go2_swb) as ref_rt, RustHilUdpServer(go2_swb, bind_addr='127.0.0.1:0') as srv:
        assert srv.port > 0
        with RustHilUdpClient('127.0.0.1', srv.port, timeout_s=0.5) as cli:
            # 1. Ping & Reset
            p_rep = cli.ping()
            assert p_rep.status_code == 0
            q_init = ref_rt.q_default.copy()
            ref_rt.reset(q_init=q_init, timestamp_s=0.0)
            r_rep = cli.reset(q_init=q_init, sim_timestamp_s=0.0)
            assert r_rep.status_code == 0

            # 2. 250-packet 500 Hz real-time guarded UDP loop (2 ms pacing)
            rng = np.random.default_rng(77)
            rtts_us: list[float] = []
            proc_us: list[float] = []
            max_act_diff = 0.0
            max_tau_diff = 0.0
            t_next = time.perf_counter()
            for k in range(250):
                obs = rng.normal(0.0, 0.25, size=48).astype(np.float32)
                qm = q_init + rng.normal(0.0, 0.02, size=12)
                qdm = rng.normal(0.0, 0.1, size=12)
                sim_t = (k + 1) * 0.002

                ref_step = ref_rt.step_guarded(
                    obs, qm, qdm, proj_g_z=-1.0, timestamp_s=sim_t, dt_s=0.002, now_s=sim_t, bus_ok=True
                )
                udp_rep = cli.step_guarded(
                    obs, qm, qdm, proj_g_z=-1.0, sim_timestamp_s=sim_t, dt_s=0.002, bus_ok=True
                )
                assert udp_rep.status_code == 0
                assert udp_rep.ok and not udp_rep.estop_active
                assert udp_rep.safety_faults == ref_step.safety.faults
                hard_mask = (
                    GenericSafetyFault.JOINT_LIMIT
                    | GenericSafetyFault.TILT
                    | GenericSafetyFault.BUS_TIMEOUT
                    | GenericSafetyFault.NONFINITE
                    | GenericSafetyFault.MANUAL_ESTOP
                )
                assert (udp_rep.safety_faults & hard_mask) == GenericSafetyFault.NONE
                max_act_diff = max(max_act_diff, float(np.max(np.abs(udp_rep.raw_action - ref_step.raw_action))))
                max_tau_diff = max(max_tau_diff, float(np.max(np.abs(udp_rep.tau_cmd - ref_step.tau_cmd))))
                rtts_us.append(udp_rep.rtt_us)
                proc_us.append(udp_rep.server_proc_us)

                # Pace to ~500 Hz (2 ms)
                t_next += 0.002
                rem = t_next - time.perf_counter()
                if rem > 0.0003:
                    time.sleep(rem - 0.0002)

            assert max_act_diff < 1e-6, f'UDP vs ctypes raw_action diff={max_act_diff}'
            assert max_tau_diff < 1e-5, f'UDP vs ctypes tau_cmd diff={max_tau_diff}'
            assert srv.stats()['seq_gaps'] == 0, 'Expected zero sequence gaps during 500 Hz stream'

            # 3. CRC tamper detection (flip 1 bit -> status_code == 1 CRC_ERR, producing 1 detected seq gap)
            good_pkt, _, _ = cli._encode_packet(4)
            tampered = bytearray(good_pkt)
            tampered[9] ^= 0x08
            bad_rep = cli.send_raw(bytes(tampered))
            assert bad_rep.status_code == 1

            # 4. Tilt watchdog fault + estop clear recovery
            tilt_rep = cli.step_guarded(
                np.zeros(48, dtype=np.float32), q_init, np.zeros(12),
                proj_g_z=-0.1, sim_timestamp_s=0.504, dt_s=0.002, bus_ok=True,
            )
            assert tilt_rep.status_code == 0
            assert GenericSafetyFault.TILT in tilt_rep.safety_faults
            assert tilt_rep.estop_active is True

            rec_rep = cli.step_guarded(
                np.zeros(48, dtype=np.float32), q_init, np.zeros(12),
                proj_g_z=-1.0, sim_timestamp_s=0.506, dt_s=0.002, bus_ok=True, clear_estop=True,
            )
            assert rec_rep.status_code == 0 and rec_rep.ok and not rec_rep.estop_active

        st = srv.stats()
        rtt_arr = np.asarray(rtts_us, dtype=np.float64)
        jitter_us = float(np.std(rtt_arr))
        print(
            f'\n[UDP HIL 500Hz Loopback] rx={st["packets_rx"]} tx={st["packets_tx"]} '
            f'crc_err={st["crc_errors"]} seq_gaps={st["seq_gaps"]} faults={st["watchdog_faults"]} '
            f'srv_p50={st["p50_proc_us"]:.2f}us srv_p99={st["p99_proc_us"]:.2f}us '
            f'rtt_p50={np.percentile(rtt_arr, 50):.1f}us rtt_p99={np.percentile(rtt_arr, 99):.1f}us jitter={jitter_us:.1f}us'
        )
        assert st['packets_rx'] == 255
        assert st['packets_tx'] == 255
        assert st['crc_errors'] == 1
        assert st['seq_gaps'] == 1  # 0 gaps in 500 Hz stream + 1 gap caused by CRC-dropped tamper packet
        assert st['watchdog_faults'] >= 1
        assert float(np.percentile(rtt_arr, 50)) < 1000.0

    # 5. Live MuJoCo 4.1+ Go2 Trot driven end-to-end over the Rust UDP HIL bridge!
    r_udp_mj = run_rust_mujoco_hil('go2_flat', go2_swb, use_udp=True, duration_s=2.5, cmd_vx=1.0)
    print(f'[UDP HIL Live MuJoCo Go2 Trot] {json.dumps(r_udp_mj, indent=2)}')
    assert r_udp_mj['falls'] == 0
    assert r_udp_mj['distance_x_m'] > 1.5
    assert r_udp_mj['udp_server_stats']['crc_errors'] == 0


# ============================================================================
# 4. Standalone Zero-Python Rust CLI (`fg-cli info | bench | nvrtc-check | deploy-bench`)
# ============================================================================

def test_standalone_zero_python_fg_cli_all_subcommands(tmp_path: Path) -> None:
    fg_cli = find_fg_cli()
    assert fg_cli.exists()

    # Strip PYTHONPATH so fg-cli runs strictly standalone with zero Python imports
    clean_env = {k: v for k, v in os.environ.items() if k.upper() != 'PYTHONPATH'}

    # 1. fg-cli info --json
    p_info = subprocess.run([str(fg_cli), 'info', '--json'], capture_output=True, text=True, check=True, env=clean_env)
    info = json.loads(p_info.stdout)
    assert info['zero_python'] is True
    assert info['rayon_threads'] >= 1
    assert 'avx2' in info['deploy_simd'] or 'scalar' in info['deploy_simd']

    # 2. fg-cli bench --mode all --batch 16 --steps 60 --json
    p_bench = subprocess.run(
        [str(fg_cli), 'bench', '--mode', 'all', '--batch', '16', '--steps', '60', '--json'],
        capture_output=True, text=True, check=True, env=clean_env,
    )
    benches = json.loads(p_bench.stdout)
    assert {b['mode'] for b in benches} == {'go2', 'unified', 'compound'}
    for b in benches:
        assert b['env_steps_per_s'] > 200.0, f'Unexpected slow fg-cli bench: {b}'

    # 3. fg-cli nvrtc-check --n 16384 --json (live GPU CUBIN compile + kernel exec, zero Python!)
    nv_report = None
    if info.get('nvrtc_cuda_available'):
        p_nv = subprocess.run(
            [str(fg_cli), 'nvrtc-check', '--n', '16384', '--json'],
            capture_output=True, text=True, check=True, env=clean_env,
        )
        nv_report = json.loads(p_nv.stdout)
        assert nv_report['max_abs_err'] < 1e-12
        assert nv_report['second_cache_hit'] is True
        assert nv_report['binary_bytes'] > 64

    # 4. fg-cli deploy-bench --model <go2.swb> --iters 2000 --json
    go2_swb = tmp_path / 'go2_cli.swb'
    export_robot_preset_to_swb('go2_flat', go2_swb)
    p_db = subprocess.run(
        [str(fg_cli), 'deploy-bench', '--model', str(go2_swb), '--iters', '2000', '--warmup', '200', '--json'],
        capture_output=True, text=True, check=True, env=clean_env,
    )
    db = json.loads(p_db.stdout)
    assert db['obs_dim'] == 48 and db['act_dim'] == 12
    assert db['p50_us'] < 40.0 and db['p99_9_us'] >= db['p99_us']

    # Also verify serpworm-rt bench --json reports p99_9_us
    cli_bench = benchmark_rust_swb(go2_swb, iters=2000, warmup=200, use_cli=True)
    assert 'p99_9_us' in cli_bench and cli_bench['p99_9_us'] >= cli_bench['p99_us']

    print(
        f'\n[fg-cli Standalone Zero-Python Verification]\n'
        f'  info={json.dumps(info)}\n'
        f'  bench={json.dumps(benches)}\n'
        f'  nvrtc={json.dumps(nv_report)}\n'
        f'  deploy_bench={json.dumps(db)}'
    )
