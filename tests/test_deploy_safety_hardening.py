"""Sprint 1B: Deployment safety hardening, serial wire-time, packaging & UDP watchdog tests."""
from __future__ import annotations

import math
from pathlib import Path
import struct
import time
import tomllib

import numpy as np
import pytest
import torch
from torch import nn

from flexgraph.deploy_rust import (
    GenericSafetyConfig,
    GenericSafetyFault,
    RustHilUdpClient,
    RustHilUdpServer,
    export_fast_ppo_to_swb,
)
from serpworm.deploy.hardware_io import (
    FS_CMD_QUERY_ANGLE,
    FS_CYCLE_BYTES_PER_SERVO,
    FS_RESP_HEADER,
    FashionStarConfig,
    FashionStarSerialBridge,
    encode_fs_packet,
    estimate_serial_cycle_ms,
    validate_serial_control_rate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Serial Bus Wire-Time Math & Strict Hardware Enforcement (F08)
# ---------------------------------------------------------------------------

def test_serial_wire_time_math_and_packet_sizes() -> None:
    # Verify actual wire frame sizes match the deterministic cycle budget (12 + 6 + 8 = 26 B)
    bridge = FashionStarSerialBridge(FashionStarConfig(dry_run=True))
    set_pkt = bridge.build_set_angle_packet(0, 0.5 * math.pi)
    qry_pkt = bridge.build_query_angle_packet(0)
    resp_pkt = encode_fs_packet(FS_CMD_QUERY_ANGLE, struct.pack('<Bh', 0, 900), header=FS_RESP_HEADER)
    assert len(set_pkt) == 12
    assert len(qry_pkt) == 6
    assert len(resp_pkt) == 8
    assert len(set_pkt) + len(qry_pkt) + len(resp_pkt) == FS_CYCLE_BYTES_PER_SERVO == 26

    # 14 servos @ 115200 bps (8N1 = 10 bits/B) -> 31.5972 ms (~31.60 ms, 31.65 Hz max)
    wire_115k = estimate_serial_cycle_ms(n_servos=14, baudrate=115200)
    assert wire_115k == pytest.approx(14 * 26 * 10.0 / 115200 * 1000.0, rel=1e-12)
    assert wire_115k == pytest.approx(31.5972222222, abs=1e-5)
    assert (1000.0 / wire_115k) == pytest.approx(31.64835, abs=1e-4)

    # 14 servos @ 1_000_000 bps -> 3.64 ms (274.73 Hz max)
    wire_1m = estimate_serial_cycle_ms(n_servos=14, baudrate=1_000_000)
    assert wire_1m == pytest.approx(3.64, abs=1e-9)
    assert (1000.0 / wire_1m) == pytest.approx(274.72527, abs=1e-4)

    # Dual bus @ 115200 bps halves wire time to 15.80 ms (< 20 ms -> 50 Hz feasible)
    wire_dual = estimate_serial_cycle_ms(n_servos=14, baudrate=115200, n_buses=2)
    assert wire_dual == pytest.approx(wire_115k * 0.5, rel=1e-12)
    assert wire_dual < 20.0

    # Non-strict validation at 115200 bps: 50 Hz infeasible, 25 Hz feasible with ~8.40 ms headroom
    ok_50, min_50, head_50, rec_50 = validate_serial_control_rate(50.0, n_servos=14, baudrate=115200)
    assert ok_50 is False
    assert min_50 == pytest.approx(wire_115k, rel=1e-12)
    assert head_50 == pytest.approx(20.0 - wire_115k, abs=1e-6)
    assert '25 Hz' in rec_50 and '1_000_000 bps' in rec_50

    ok_25, min_25, head_25, _ = validate_serial_control_rate(25.0, n_servos=14, baudrate=115200)
    assert ok_25 is True
    assert min_25 == pytest.approx(wire_115k, rel=1e-12)
    assert head_25 == pytest.approx(40.0 - wire_115k, abs=1e-6)
    assert head_25 == pytest.approx(8.4027778, abs=1e-4)

    # 1_000_000 bps makes 50 Hz feasible with 16.36 ms headroom
    ok_1m, min_1m, head_1m, _ = validate_serial_control_rate(50.0, n_servos=14, baudrate=1_000_000)
    assert ok_1m is True
    assert min_1m == pytest.approx(3.64, abs=1e-9)
    assert head_1m == pytest.approx(16.36, abs=1e-9)


def test_strict_hardware_forbids_dry_run_and_infeasible_rate() -> None:
    # 1. strict_hardware=True forbids dry_run=True
    with pytest.raises(ValueError, match='strict_hardware'):
        FashionStarConfig(strict_hardware=True, dry_run=True)

    # 2. strict_hardware=True raises ValueError on 50 Hz @ 115200 bps with wire-time math
    strict_115k = FashionStarSerialBridge(
        FashionStarConfig(servo_baudrate=115200, strict_hardware=True)
    )
    assert strict_115k.estimate_serial_cycle_ms() == pytest.approx(31.5972222222, abs=1e-5)
    with pytest.raises(ValueError, match=r'31\.60 ms.*25 Hz.*1_000_000 bps'):
        strict_115k.validate_control_rate(50.0)

    # 25 Hz @ 115200 bps succeeds even in strict mode
    ok_25, _, head_25, _ = strict_115k.validate_control_rate(25.0)
    assert ok_25 is True and head_25 == pytest.approx(8.4027778, abs=1e-4)

    # 50 Hz @ 1_000_000 bps succeeds in strict mode
    strict_1m = FashionStarSerialBridge(
        FashionStarConfig(servo_baudrate=1_000_000, strict_hardware=True)
    )
    ok_50, min_50, head_50, _ = strict_1m.validate_control_rate(50.0)
    assert ok_50 is True and min_50 == pytest.approx(3.64, abs=1e-9) and head_50 == pytest.approx(16.36, abs=1e-9)

    # Passing infeasible control_hz directly with strict_hardware=True fails fast in __init__
    with pytest.raises(ValueError, match='31.60 ms'):
        FashionStarSerialBridge(
            FashionStarConfig(servo_baudrate=115200, strict_hardware=True, control_hz=50.0)
        )

    # 3. strict_hardware=True / allow_dry_run_fallback=False NEVER silently fall back to dry-run
    with pytest.raises(RuntimeError):
        strict_115k.connect()
    assert strict_115k.is_dry_run is False

    bad_port_bridge = FashionStarSerialBridge(
        FashionStarConfig(servo_port='__nonexistent_serial_port_1b__', strict_hardware=True)
    )
    with pytest.raises(RuntimeError):
        bad_port_bridge.connect()
    assert bad_port_bridge.is_dry_run is False

    # 4. NEVER return bus_ok=True without an open real serial connection when fallback disabled
    no_fallback_dry = FashionStarSerialBridge(
        FashionStarConfig(servo_port=None, dry_run=True, allow_dry_run_fallback=False)
    )
    no_fallback_dry.connect()
    assert no_fallback_dry.read_sensors().bus_ok is False
    with pytest.raises(RuntimeError):
        no_fallback_dry.write_targets(np.full(10, 0.5 * math.pi), np.zeros(4))

    # Strict bridge with manually forced _connected=True but no open serial still reports bus_ok=False
    strict_1m._connected = True
    assert strict_1m.read_sensors().bus_ok is False

    # 5. Real open serial stub returns bus_ok=True in strict_hardware mode
    class _FakeOpenSerial:
        def __init__(self) -> None:
            self.is_open = True
            self._rx_queue: list[bytes] = []

        def write(self, data: bytes) -> int:
            # Respond to QUERY_ANGLE packets with valid 8B response frames
            if len(data) == 6 and data[2] == FS_CMD_QUERY_ANGLE:
                sid = data[4]
                raw_ang = 900 if sid < 10 else 0
                self._rx_queue.append(
                    encode_fs_packet(FS_CMD_QUERY_ANGLE, struct.pack('<Bh', sid, raw_ang), header=FS_RESP_HEADER)
                )
            return len(data)

        def read(self, size: int) -> bytes:
            return self._rx_queue.pop(0)[:size] if self._rx_queue else b''

        def close(self) -> None:
            self.is_open = False

    strict_1m._servo_ser = _FakeOpenSerial()
    strict_1m.is_dry_run = False
    reading = strict_1m.read_sensors()
    assert reading.bus_ok is True
    assert np.allclose(reading.servo_rad, 0.5 * math.pi, atol=1e-3)
    assert np.allclose(reading.yaw_rad, 0.0, atol=1e-3)

    # 6. Backward compatibility: default allow_dry_run_fallback=True still succeeds in dry-run
    default_bridge = FashionStarSerialBridge(FashionStarConfig(servo_port=None))
    with default_bridge:
        assert default_bridge.is_dry_run is True
        assert default_bridge.read_sensors().bus_ok is True


# ---------------------------------------------------------------------------
# 2. Packaging: pyproject.toml includes flexgraph csrc/*.cuh & header exists
# ---------------------------------------------------------------------------

def test_pyproject_includes_flexgraph_csrc_headers() -> None:
    pyproject_path = REPO_ROOT / 'pyproject.toml'
    assert pyproject_path.exists()
    data = tomllib.loads(pyproject_path.read_text(encoding='utf-8'))
    pkg_data = data['tool']['setuptools']['package-data']
    assert 'serpworm.physics' in pkg_data
    assert 'csrc/*.cu' in pkg_data['serpworm.physics']
    assert 'flexgraph' in pkg_data
    assert 'csrc/*.cuh' in pkg_data['flexgraph']
    assert 'csrc/*.cu' in pkg_data['flexgraph']
    assert 'kernels/*.cuh' in pkg_data['flexgraph']
    assert 'kernels/*.cu' in pkg_data['flexgraph']

    from flexgraph.shared_kernels import (
        get_kernel_inventory,
        get_kernel_normalized_sha256,
        get_kernel_path,
        get_kernel_raw_sha256,
        list_shared_kernels,
        load_common_cuh,
        load_kernel_source,
        normalize_kernel_source,
    )

    cuh_path = get_kernel_path('flexgraph_common.cuh')
    assert cuh_path.exists(), f'Missing canonical CUDA header: {cuh_path}'
    cuh_src = load_common_cuh()
    assert len(cuh_src) > 0
    assert '\r' not in normalize_kernel_source(cuh_src)

    # Raw-file SHA-256 and LF-normalized source SHA-256 are exposed separately.
    inv = get_kernel_inventory()
    kernels = list_shared_kernels()
    assert 'flexgraph_common.cuh' in kernels and 'wave_terramech.cu' in kernels
    for name in kernels:
        src = load_kernel_source(name)
        assert len(src) > 0
        entry = inv[name]
        assert entry['raw_file_sha256'] == get_kernel_raw_sha256(name)
        assert entry['normalized_source_sha256'] == get_kernel_normalized_sha256(name)
        assert entry['sha256'] == entry['raw_file_sha256']

    legacy_cuh = REPO_ROOT / 'src' / 'flexgraph' / 'csrc' / 'flexgraph_common.cuh'
    if legacy_cuh.exists():
        import hashlib
        legacy_norm = normalize_kernel_source(legacy_cuh.read_text(encoding='utf-8'))
        legacy_sha = hashlib.sha256(legacy_norm.encode('utf-8')).hexdigest()
        assert legacy_sha == get_kernel_normalized_sha256('flexgraph_common.cuh')


# ---------------------------------------------------------------------------
# 3. Rust HIL UDP Watchdog: Stale Packet, Backward Timestamp & Stream Stall
# ---------------------------------------------------------------------------

def test_rust_hil_udp_stale_packet_and_stream_stall_watchdog(tmp_path: Path) -> None:
    torch.manual_seed(2026)
    obs_dim, act_dim = 16, 4
    actor = nn.Sequential(
        nn.Linear(obs_dim, 32),
        nn.ELU(),
        nn.Linear(32, act_dim),
    ).eval()

    swb_path = tmp_path / 'watchdog_mlp.swb'
    safety_cfg = GenericSafetyConfig(
        q_min=-2.5,
        q_max=2.5,
        kp=25.0,
        kd=0.5,
        tau_max=30.0,
        min_upright_cos=0.5,
        bus_timeout_s=0.05,
        hard_timeout_s=0.40,
        timeout_mode='hold_last_safe',
        neutral_ramp_rate_rad_s=2.0,
    )
    export_fast_ppo_to_swb(
        actor,
        swb_path,
        robot_name='watchdog_unit_bot',
        q_default=[0.0] * act_dim,
        action_scale=0.35,
        safety_cfg=safety_cfg,
        policy_dt_s=0.002,
        sensor_dt_s=0.002,
    )

    with RustHilUdpServer(swb_path, bind_addr='127.0.0.1:0') as srv:
        with RustHilUdpClient('127.0.0.1', srv.port, timeout_s=0.5) as cli:
            q_zero = np.zeros(act_dim, dtype=np.float64)
            qd_zero = np.zeros(act_dim, dtype=np.float64)
            obs_a = np.full(obs_dim, 1.5, dtype=np.float32)
            obs_b = np.full(obs_dim, -2.0, dtype=np.float32)

            assert cli.reset(q_init=q_zero, sim_timestamp_s=0.0).status_code == 0

            # Fresh baseline step -> normal mode, establishes safe-hold target
            rep_ok = cli.step_guarded(
                obs_a, q_zero, qd_zero, proj_g_z=-1.0, sim_timestamp_s=0.010, dt_s=0.002, bus_ok=True
            )
            assert rep_ok.status_code == 0
            assert rep_ok.ok is True
            assert rep_ok.safety_faults == GenericSafetyFault.NONE
            assert rep_ok.safety_mode == 0  # Normal
            q_safe_hold = rep_ok.q_target.copy()

            # Stall past bus_timeout_s (50 ms) -> server timeout watchdog accounts fault
            time.sleep(0.095)
            st_stalled = srv.stats()
            assert st_stalled['watchdog_faults'] >= 1

            # Send stale packet with old sim_timestamp_s -> must trip BUS_TIMEOUT and hold last safe target
            rep_stale = cli.step_guarded(
                obs_b, q_zero, qd_zero, proj_g_z=-1.0, sim_timestamp_s=0.012, dt_s=0.002, bus_ok=True
            )
            assert rep_stale.status_code == 0
            assert rep_stale.ok is False
            assert GenericSafetyFault.BUS_TIMEOUT in rep_stale.safety_faults
            assert rep_stale.safety_mode == 1  # HoldLastSafe
            assert np.allclose(rep_stale.q_target, q_safe_hold, atol=1e-9)

            # Recover with fresh current-clock timestamp
            rep_rec = cli.step_guarded(
                obs_b, q_zero, qd_zero, proj_g_z=-1.0, sim_timestamp_s=0.250, dt_s=0.002, bus_ok=True
            )
            assert rep_rec.status_code == 0
            assert rep_rec.ok is True
            assert rep_rec.safety_faults == GenericSafetyFault.NONE
            assert rep_rec.safety_mode == 0  # Normal
            q_rec_hold = rep_rec.q_target.copy()

            # Strictly backward timestamp -> must trip BUS_TIMEOUT and hold last safe target
            rep_back = cli.step_guarded(
                obs_a, q_zero, qd_zero, proj_g_z=-1.0, sim_timestamp_s=0.245, dt_s=0.002, bus_ok=True
            )
            assert rep_back.status_code == 0
            assert rep_back.ok is False
            assert GenericSafetyFault.BUS_TIMEOUT in rep_back.safety_faults
            assert rep_back.safety_mode == 1  # HoldLastSafe
            assert np.allclose(rep_back.q_target, q_rec_hold, atol=1e-9)
