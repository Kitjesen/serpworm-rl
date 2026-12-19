//! Zero-dependency pure-Rust Real-Time UDP Hardware-in-the-Loop (HIL) State -> Action Bridge.
//!
//! Uses only `std::net::UdpSocket`, `std::thread`, and `crate::crc::crc32_ieee` (0 external crates).
//! Runs zero-allocation binary UDP request/reply packet framing (`FGH1`) over localhost or LAN with
//! IEEE CRC32 integrity verification, monotonic sequence tracking, `GenericSafetyGuard` watchdog
//! enforcement, and microsecond server-side & round-trip jitter telemetry.

use std::net::{SocketAddr, UdpSocket};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::crc::crc32_ieee;
use crate::runtime::MlpRuntime;
use crate::safety::{safety_fault, SafetyMode, V2SensorReading, MAX_MLP_ACT_DIM};
use crate::swb::{ModelType, SwbArchive, TendonPairing};
use crate::v2_controller::V2PolicyController;

enum HilBackend {
    Mlp(Box<MlpRuntime>),
    V2(Box<V2PolicyController>),
}

impl HilBackend {
    #[inline]
    fn act_dim(&self) -> usize {
        match self {
            HilBackend::Mlp(rt) => rt.model.act_dim,
            HilBackend::V2(_) => 17,
        }
    }

    #[inline]
    fn obs_dim(&self) -> usize {
        match self {
            HilBackend::Mlp(rt) => rt.model.obs_dim,
            HilBackend::V2(v2) => v2.meta.history_len * v2.meta.frame_size,
        }
    }

    #[inline]
    fn bus_timeout_s(&self) -> f64 {
        match self {
            HilBackend::Mlp(rt) => rt.safety.cfg.bus_timeout_s,
            HilBackend::V2(v2) => v2.safety.cfg.bus_timeout_s,
        }
    }

    #[inline]
    fn clear_estop(&mut self) {
        match self {
            HilBackend::Mlp(rt) => rt.safety.clear_estop(),
            HilBackend::V2(v2) => v2.clear_estop(),
        }
    }

    #[inline]
    fn trigger_manual_estop(&mut self) {
        match self {
            HilBackend::Mlp(rt) => rt.safety.trigger_manual_estop(),
            HilBackend::V2(v2) => v2.trigger_manual_estop(),
        }
    }

    #[inline]
    fn estop_latched(&self) -> bool {
        match self {
            HilBackend::Mlp(rt) => rt.safety.estop_latched,
            HilBackend::V2(v2) => v2.safety.estop_latched,
        }
    }

    #[inline]
    fn latched_faults(&self) -> u32 {
        match self {
            HilBackend::Mlp(rt) => rt.safety.latched_faults,
            HilBackend::V2(v2) => v2.safety.latched_faults,
        }
    }
}

pub const HIL_MAGIC: [u8; 4] = *b"FGH1";
pub const HIL_VERSION: u8 = 1;
pub const HIL_REQ_HEADER_BYTES: usize = 48;
pub const HIL_REP_HEADER_BYTES: usize = 32;
pub const HIL_MAX_UDP_BYTES: usize = 8192;
pub const HIL_MAX_OBS_DIM: usize = 1792;

#[cfg(windows)]
fn wait_udp_readable(sock: &UdpSocket, timeout_us: i32) {
    use std::os::windows::io::AsRawSocket;
    #[repr(C)]
    struct WinFdSet {
        fd_count: u32,
        fd_array: [usize; 64],
    }
    #[repr(C)]
    struct WinTimeVal {
        tv_sec: i32,
        tv_usec: i32,
    }
    #[link(name = "ws2_32")]
    extern "system" {
        fn select(
            nfds: i32,
            readfds: *mut WinFdSet,
            writefds: *mut WinFdSet,
            exceptfds: *mut WinFdSet,
            timeout: *const WinTimeVal,
        ) -> i32;
    }
    let mut readfds = WinFdSet {
        fd_count: 1,
        fd_array: [0usize; 64],
    };
    readfds.fd_array[0] = sock.as_raw_socket() as usize;
    let tv = WinTimeVal {
        tv_sec: timeout_us / 1_000_000,
        tv_usec: timeout_us % 1_000_000,
    };
    unsafe {
        let _ = select(
            0,
            &mut readfds,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &tv,
        );
    }
}

pub mod hil_req_flags {
    pub const BUS_OK: u16 = 1 << 0;
    pub const MANUAL_ESTOP: u16 = 1 << 1;
    pub const CLEAR_ESTOP: u16 = 1 << 2;
}

pub mod hil_status {
    pub const OK: u8 = 0;
    pub const CRC_ERR: u8 = 1;
    pub const DIM_ERR: u8 = 2;
    pub const MALFORMED: u8 = 3;
    pub const RUNTIME_ERR: u8 = 4;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum HilPacketKind {
    StepGuarded = 1,
    InferOnly = 2,
    Reset = 3,
    Ping = 4,
}

impl HilPacketKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::StepGuarded),
            2 => Some(Self::InferOnly),
            3 => Some(Self::Reset),
            4 => Some(Self::Ping),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HilRequestPacket {
    pub kind: HilPacketKind,
    pub flags: u16,
    pub seq_id: u32,
    pub client_send_ns: u64,
    pub sim_timestamp_s: f64,
    pub dt_s: f64,
    pub proj_g_z: f64,
    pub obs: Vec<f32>,
    pub q_meas: Vec<f64>,
    pub qd_meas: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct HilReplyPacket {
    pub status_code: u8,
    pub safety_mode: u8,
    pub safety_flags: u8, // bit0 = ok, bit1 = estop_active
    pub seq_id: u32,
    pub client_send_ns: u64,
    pub server_proc_us: f32,
    pub safety_faults: u32,
    pub raw_action: Vec<f32>,
    pub q_target: Vec<f64>,
    pub tau_cmd: Vec<f64>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct HilServerStats {
    pub packets_rx: u64,
    pub packets_tx: u64,
    pub crc_errors: u64,
    pub malformed_packets: u64,
    pub seq_gaps: u64,
    pub watchdog_faults: u64,
    pub timeout_trips: u64,
    pub stale_packets: u64,
    pub min_proc_us: f64,
    pub mean_proc_us: f64,
    pub p50_proc_us: f64,
    pub p99_proc_us: f64,
    pub max_proc_us: f64,
}

/// Encode a `HilRequestPacket` into `out_buf` with trailing IEEE CRC32.
pub fn encode_hil_request(req: &HilRequestPacket, out_buf: &mut [u8]) -> Result<usize, String> {
    let obs_dim = req.obs.len();
    let act_dim = if req.kind == HilPacketKind::StepGuarded {
        if req.q_meas.len() != req.qd_meas.len() {
            return Err(format!(
                "q_meas len {} != qd_meas len {}",
                req.q_meas.len(),
                req.qd_meas.len()
            ));
        }
        req.q_meas.len()
    } else if req.kind == HilPacketKind::Reset {
        req.q_meas.len()
    } else {
        0
    };
    if obs_dim > HIL_MAX_OBS_DIM || act_dim > MAX_MLP_ACT_DIM {
        return Err(format!(
            "HIL packet dims exceed limits: obs={obs_dim} (max {HIL_MAX_OBS_DIM}), act={act_dim} (max {MAX_MLP_ACT_DIM})"
        ));
    }

    let payload_bytes = match req.kind {
        HilPacketKind::StepGuarded => obs_dim * 4 + act_dim * 16,
        HilPacketKind::InferOnly => obs_dim * 4,
        HilPacketKind::Reset => act_dim * 8,
        HilPacketKind::Ping => 0,
    };
    let total = HIL_REQ_HEADER_BYTES + payload_bytes + 4;
    if total > HIL_MAX_UDP_BYTES {
        return Err(format!(
            "HIL packet size {total} B exceeds HIL_MAX_UDP_BYTES ({HIL_MAX_UDP_BYTES})"
        ));
    }
    if out_buf.len() < total {
        return Err(format!(
            "request buffer too small: need {total} B, have {} B",
            out_buf.len()
        ));
    }

    out_buf[0..4].copy_from_slice(&HIL_MAGIC);
    out_buf[4] = HIL_VERSION;
    out_buf[5] = req.kind as u8;
    out_buf[6..8].copy_from_slice(&req.flags.to_le_bytes());
    out_buf[8..12].copy_from_slice(&req.seq_id.to_le_bytes());
    out_buf[12..20].copy_from_slice(&req.client_send_ns.to_le_bytes());
    out_buf[20..28].copy_from_slice(&req.sim_timestamp_s.to_le_bytes());
    out_buf[28..36].copy_from_slice(&req.dt_s.to_le_bytes());
    out_buf[36..44].copy_from_slice(&req.proj_g_z.to_le_bytes());
    out_buf[44..46].copy_from_slice(&(obs_dim as u16).to_le_bytes());
    out_buf[46..48].copy_from_slice(&(act_dim as u16).to_le_bytes());

    let mut cur = HIL_REQ_HEADER_BYTES;
    if matches!(req.kind, HilPacketKind::StepGuarded | HilPacketKind::InferOnly) {
        for &v in &req.obs {
            out_buf[cur..cur + 4].copy_from_slice(&v.to_le_bytes());
            cur += 4;
        }
    }
    if matches!(req.kind, HilPacketKind::StepGuarded | HilPacketKind::Reset) {
        for &v in &req.q_meas[..act_dim] {
            out_buf[cur..cur + 8].copy_from_slice(&v.to_le_bytes());
            cur += 8;
        }
    }
    if req.kind == HilPacketKind::StepGuarded {
        for &v in &req.qd_meas[..act_dim] {
            out_buf[cur..cur + 8].copy_from_slice(&v.to_le_bytes());
            cur += 8;
        }
    }

    let crc = crc32_ieee(&out_buf[..cur]);
    out_buf[cur..cur + 4].copy_from_slice(&crc.to_le_bytes());
    Ok(cur + 4)
}

#[derive(Debug, Clone, Copy)]
struct ParsedReqHeader {
    kind: HilPacketKind,
    flags: u16,
    seq_id: u32,
    client_send_ns: u64,
    sim_timestamp_s: f64,
    dt_s: f64,
    proj_g_z: f64,
    obs_dim: usize,
    act_dim: usize,
}

fn parse_req_header_and_verify_crc(
    bytes: &[u8],
) -> Result<ParsedReqHeader, (u8, u32, u64, String)> {
    if bytes.len() < HIL_REQ_HEADER_BYTES + 4 {
        return Err((
            hil_status::MALFORMED,
            0,
            0,
            format!("short packet ({} B)", bytes.len()),
        ));
    }
    if bytes[0..4] != HIL_MAGIC || bytes[4] != HIL_VERSION {
        return Err((
            hil_status::MALFORMED,
            0,
            0,
            "invalid HIL magic or version".to_string(),
        ));
    }
    let seq_id = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let client_send_ns = u64::from_le_bytes([
        bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
    ]);

    let body_len = bytes.len() - 4;
    let stored_crc = u32::from_le_bytes([
        bytes[body_len],
        bytes[body_len + 1],
        bytes[body_len + 2],
        bytes[body_len + 3],
    ]);
    let computed_crc = crc32_ieee(&bytes[..body_len]);
    if stored_crc != computed_crc {
        return Err((
            hil_status::CRC_ERR,
            seq_id,
            client_send_ns,
            format!("CRC32 mismatch: stored=0x{stored_crc:08X} computed=0x{computed_crc:08X}"),
        ));
    }

    let kind = match HilPacketKind::from_u8(bytes[5]) {
        Some(k) => k,
        None => {
            return Err((
                hil_status::MALFORMED,
                seq_id,
                client_send_ns,
                format!("unknown packet kind {}", bytes[5]),
            ))
        }
    };
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    let sim_timestamp_s = f64::from_le_bytes([
        bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27],
    ]);
    let dt_s = f64::from_le_bytes([
        bytes[28], bytes[29], bytes[30], bytes[31], bytes[32], bytes[33], bytes[34], bytes[35],
    ]);
    let proj_g_z = f64::from_le_bytes([
        bytes[36], bytes[37], bytes[38], bytes[39], bytes[40], bytes[41], bytes[42], bytes[43],
    ]);
    let obs_dim = u16::from_le_bytes([bytes[44], bytes[45]]) as usize;
    let act_dim = u16::from_le_bytes([bytes[46], bytes[47]]) as usize;

    let expected_payload = match kind {
        HilPacketKind::StepGuarded => obs_dim * 4 + act_dim * 16,
        HilPacketKind::InferOnly => obs_dim * 4,
        HilPacketKind::Reset => act_dim * 8,
        HilPacketKind::Ping => 0,
    };
    if body_len != HIL_REQ_HEADER_BYTES + expected_payload {
        return Err((
            hil_status::MALFORMED,
            seq_id,
            client_send_ns,
            format!(
                "length mismatch: body={body_len}, expected {}",
                HIL_REQ_HEADER_BYTES + expected_payload
            ),
        ));
    }

    Ok(ParsedReqHeader {
        kind,
        flags,
        seq_id,
        client_send_ns,
        sim_timestamp_s,
        dt_s,
        proj_g_z,
        obs_dim,
        act_dim,
    })
}

/// Encode a reply directly into a pre-allocated buffer (zero heap allocations).
#[allow(clippy::too_many_arguments)]
fn encode_hil_reply_raw(
    status_code: u8,
    safety_mode: u8,
    safety_flags: u8,
    seq_id: u32,
    client_send_ns: u64,
    server_proc_us: f32,
    safety_faults: u32,
    raw_action: &[f32],
    q_target: &[f64],
    tau_cmd: &[f64],
    out_buf: &mut [u8],
) -> usize {
    let act_dim = raw_action.len();
    out_buf[0..4].copy_from_slice(&HIL_MAGIC);
    out_buf[4] = HIL_VERSION;
    out_buf[5] = status_code;
    out_buf[6] = safety_mode;
    out_buf[7] = safety_flags;
    out_buf[8..12].copy_from_slice(&seq_id.to_le_bytes());
    out_buf[12..20].copy_from_slice(&client_send_ns.to_le_bytes());
    out_buf[20..24].copy_from_slice(&server_proc_us.to_le_bytes());
    out_buf[24..28].copy_from_slice(&safety_faults.to_le_bytes());
    out_buf[28..30].copy_from_slice(&(act_dim as u16).to_le_bytes());
    out_buf[30..32].copy_from_slice(&0u16.to_le_bytes());

    let mut cur = HIL_REP_HEADER_BYTES;
    for &v in raw_action {
        out_buf[cur..cur + 4].copy_from_slice(&v.to_le_bytes());
        cur += 4;
    }
    for &v in &q_target[..act_dim] {
        out_buf[cur..cur + 8].copy_from_slice(&v.to_le_bytes());
        cur += 8;
    }
    for &v in &tau_cmd[..act_dim] {
        out_buf[cur..cur + 8].copy_from_slice(&v.to_le_bytes());
        cur += 8;
    }
    let crc = crc32_ieee(&out_buf[..cur]);
    out_buf[cur..cur + 4].copy_from_slice(&crc.to_le_bytes());
    cur + 4
}

/// Decode and CRC32-verify a `HilReplyPacket`.
pub fn decode_hil_reply(bytes: &[u8]) -> Result<HilReplyPacket, String> {
    if bytes.len() < HIL_REP_HEADER_BYTES + 4 {
        return Err(format!("short reply ({} B)", bytes.len()));
    }
    if bytes[0..4] != HIL_MAGIC || bytes[4] != HIL_VERSION {
        return Err("invalid reply magic or version".to_string());
    }
    let body_len = bytes.len() - 4;
    let stored_crc = u32::from_le_bytes([
        bytes[body_len],
        bytes[body_len + 1],
        bytes[body_len + 2],
        bytes[body_len + 3],
    ]);
    let computed_crc = crc32_ieee(&bytes[..body_len]);
    if stored_crc != computed_crc {
        return Err(format!(
            "reply CRC32 mismatch: stored=0x{stored_crc:08X} computed=0x{computed_crc:08X}"
        ));
    }

    let status_code = bytes[5];
    let safety_mode = bytes[6];
    let safety_flags = bytes[7];
    let seq_id = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let client_send_ns = u64::from_le_bytes([
        bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
    ]);
    let server_proc_us = f32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    let safety_faults = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    let act_dim = u16::from_le_bytes([bytes[28], bytes[29]]) as usize;

    let expected_body = HIL_REP_HEADER_BYTES + act_dim * 20;
    if body_len != expected_body {
        return Err(format!(
            "reply length mismatch: got {body_len}, expected {expected_body}"
        ));
    }

    let mut cur = HIL_REP_HEADER_BYTES;
    let mut raw_action = Vec::with_capacity(act_dim);
    for _ in 0..act_dim {
        raw_action.push(f32::from_le_bytes([
            bytes[cur],
            bytes[cur + 1],
            bytes[cur + 2],
            bytes[cur + 3],
        ]));
        cur += 4;
    }
    let mut q_target = Vec::with_capacity(act_dim);
    for _ in 0..act_dim {
        q_target.push(f64::from_le_bytes([
            bytes[cur],
            bytes[cur + 1],
            bytes[cur + 2],
            bytes[cur + 3],
            bytes[cur + 4],
            bytes[cur + 5],
            bytes[cur + 6],
            bytes[cur + 7],
        ]));
        cur += 8;
    }
    let mut tau_cmd = Vec::with_capacity(act_dim);
    for _ in 0..act_dim {
        tau_cmd.push(f64::from_le_bytes([
            bytes[cur],
            bytes[cur + 1],
            bytes[cur + 2],
            bytes[cur + 3],
            bytes[cur + 4],
            bytes[cur + 5],
            bytes[cur + 6],
            bytes[cur + 7],
        ]));
        cur += 8;
    }

    Ok(HilReplyPacket {
        status_code,
        safety_mode,
        safety_flags,
        seq_id,
        client_send_ns,
        server_proc_us,
        safety_faults,
        raw_action,
        q_target,
        tau_cmd,
    })
}

struct SharedTelemetry {
    packets_rx: u64,
    packets_tx: u64,
    crc_errors: u64,
    malformed_packets: u64,
    seq_gaps: u64,
    watchdog_faults: u64,
    timeout_trips: u64,
    stale_packets: u64,
    proc_sum_us: f64,
    proc_count: u64,
    proc_min_us: f64,
    proc_max_us: f64,
    ring_us: Vec<f64>,
    ring_cursor: usize,
}

impl SharedTelemetry {
    fn new() -> Self {
        Self {
            packets_rx: 0,
            packets_tx: 0,
            crc_errors: 0,
            malformed_packets: 0,
            seq_gaps: 0,
            watchdog_faults: 0,
            timeout_trips: 0,
            stale_packets: 0,
            proc_sum_us: 0.0,
            proc_count: 0,
            proc_min_us: f64::INFINITY,
            proc_max_us: 0.0,
            ring_us: Vec::with_capacity(4096),
            ring_cursor: 0,
        }
    }

    fn record_proc(&mut self, us: f64) {
        self.proc_sum_us += us;
        self.proc_count += 1;
        if us < self.proc_min_us {
            self.proc_min_us = us;
        }
        if us > self.proc_max_us {
            self.proc_max_us = us;
        }
        if self.ring_us.len() < 4096 {
            self.ring_us.push(us);
        } else {
            self.ring_us[self.ring_cursor] = us;
            self.ring_cursor = (self.ring_cursor + 1) & 4095;
        }
    }

    fn snapshot(&self) -> HilServerStats {
        let mut sorted = self.ring_us.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let pct = |p: f64| -> f64 {
            if sorted.is_empty() {
                0.0
            } else {
                let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
                sorted[idx.min(sorted.len() - 1)]
            }
        };
        HilServerStats {
            packets_rx: self.packets_rx,
            packets_tx: self.packets_tx,
            crc_errors: self.crc_errors,
            malformed_packets: self.malformed_packets,
            seq_gaps: self.seq_gaps,
            watchdog_faults: self.watchdog_faults,
            timeout_trips: self.timeout_trips,
            stale_packets: self.stale_packets,
            min_proc_us: if self.proc_count > 0 {
                self.proc_min_us
            } else {
                0.0
            },
            mean_proc_us: if self.proc_count > 0 {
                self.proc_sum_us / (self.proc_count as f64)
            } else {
                0.0
            },
            p50_proc_us: pct(0.50),
            p99_proc_us: pct(0.99),
            max_proc_us: self.proc_max_us,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct StreamClock {
    origin_sim_s: f64,
    origin_rx: Instant,
    last_sim_ts: f64,
    max_seen_sim_ts: f64,
    last_rx: Instant,
}

#[derive(Debug, Clone, Copy)]
struct LastStepSnapshot {
    q_meas: [f64; MAX_MLP_ACT_DIM],
    qd_meas: [f64; MAX_MLP_ACT_DIM],
    proj_g_z: f64,
    sim_ts: f64,
    act_dim: usize,
}

/// Real-time background UDP HIL server wrapping an [`MlpRuntime`].
pub struct HilUdpServer {
    local_addr: SocketAddr,
    stop_flag: Arc<AtomicBool>,
    telemetry: Arc<Mutex<SharedTelemetry>>,
    worker: Option<JoinHandle<()>>,
}

impl HilUdpServer {
    /// Load `.swb` model and start serving binary UDP state->action packets on `bind_addr`
    /// (e.g. `"127.0.0.1:0"` for an ephemeral port).
    pub fn start_from_swb(
        swb_path: impl AsRef<Path>,
        bind_addr: &str,
        max_packets: Option<u64>,
    ) -> Result<Self, String> {
        let archive = SwbArchive::from_file(swb_path)?;
        if archive.meta.model_type == ModelType::MlpActor {
            let rt = MlpRuntime::from_archive(archive)?;
            Self::start_with_runtime(rt, bind_addr, max_packets)
        } else if archive.meta.action_size == 17
            || archive.meta.tendon_pairing == TendonPairing::Independent12d
        {
            let ctrl = V2PolicyController::from_archive(archive)?;
            Self::start_with_v2_controller(ctrl, bind_addr, max_packets)
        } else {
            Err("HilUdpServer supports MlpActor and 17-DOF PA12 v2 SWB archives".to_string())
        }
    }

    /// Start serving binary UDP state->action packets using a 17-DOF [`V2PolicyController`].
    pub fn start_with_v2_controller(
        ctrl: V2PolicyController,
        bind_addr: &str,
        max_packets: Option<u64>,
    ) -> Result<Self, String> {
        Self::start_with_backend(HilBackend::V2(Box::new(ctrl)), bind_addr, max_packets)
    }

    /// Start serving binary UDP state->action packets using an already-loaded [`MlpRuntime`].
    pub fn start_with_runtime(
        rt: MlpRuntime,
        bind_addr: &str,
        max_packets: Option<u64>,
    ) -> Result<Self, String> {
        Self::start_with_backend(HilBackend::Mlp(Box::new(rt)), bind_addr, max_packets)
    }

    fn start_with_backend(
        mut backend: HilBackend,
        bind_addr: &str,
        max_packets: Option<u64>,
    ) -> Result<Self, String> {
        let sock = UdpSocket::bind(bind_addr)
            .map_err(|e| format!("failed to bind UDP socket '{bind_addr}': {e}"))?;
        let local_addr = sock
            .local_addr()
            .map_err(|e| format!("failed to query UDP local_addr: {e}"))?;
        #[cfg(windows)]
        sock.set_nonblocking(true)
            .map_err(|e| format!("failed to set UDP nonblocking mode: {e}"))?;
        #[cfg(not(windows))]
        sock.set_read_timeout(Some(Duration::from_millis(5)))
            .map_err(|e| format!("failed to set UDP read timeout: {e}"))?;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let telemetry = Arc::new(Mutex::new(SharedTelemetry::new()));

        let stop_w = Arc::clone(&stop_flag);
        let tel_w = Arc::clone(&telemetry);

        let worker = thread::spawn(move || {
            let mut rx_buf = [0u8; HIL_MAX_UDP_BYTES];
            let mut tx_buf = [0u8; HIL_MAX_UDP_BYTES];
            let mut obs_scratch = vec![0.0f32; HIL_MAX_OBS_DIM.max(backend.obs_dim())];
            let mut q_scratch = [0.0f64; MAX_MLP_ACT_DIM];
            let mut qd_scratch = [0.0f64; MAX_MLP_ACT_DIM];
            let mut act_f32_scratch = [0.0f32; MAX_MLP_ACT_DIM];
            let mut q_tgt_scratch = [0.0f64; MAX_MLP_ACT_DIM];
            let mut tau_scratch = [0.0f64; MAX_MLP_ACT_DIM];

            let mut last_seq: Option<u32> = None;
            let mut served: u64 = 0;
            let mut stream_clock: Option<StreamClock> = None;
            let mut last_step_snap: Option<LastStepSnapshot> = None;
            let mut stream_timed_out = false;
            let mut last_timeout_tick = Instant::now();
            let zero_q_des = [0.0f64; MAX_MLP_ACT_DIM];

            while !stop_w.load(Ordering::Relaxed) {
                if let Some(limit) = max_packets {
                    if served >= limit {
                        break;
                    }
                }
                let (n, peer) = match sock.recv_from(&mut rx_buf) {
                    Ok(v) => v,
                    Err(e)
                        if matches!(
                            e.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                        ) || matches!(e.raw_os_error(), Some(10060) | Some(10035)) =>
                    {
                        if let Some(ref clk) = stream_clock {
                            let idle_s = clk.last_rx.elapsed().as_secs_f64();
                            if idle_s > backend.bus_timeout_s() {
                                let now_inst = Instant::now();
                                let now_s = (clk.origin_sim_s
                                    + now_inst.duration_since(clk.origin_rx).as_secs_f64())
                                .max(clk.max_seen_sim_ts);
                                if let Some(ref snap) = last_step_snap {
                                    let n_act = snap.act_dim;
                                    let step_dt = now_inst
                                        .duration_since(last_timeout_tick)
                                        .as_secs_f64()
                                        .clamp(1e-4, 0.1);
                                    match &mut backend {
                                        HilBackend::Mlp(rt) => {
                                            let _ = rt.safety.filter_and_compute_pd(
                                                &zero_q_des[..n_act],
                                                &snap.q_meas[..n_act],
                                                &snap.qd_meas[..n_act],
                                                snap.proj_g_z,
                                                snap.sim_ts,
                                                step_dt,
                                                Some(now_s),
                                                false,
                                                false,
                                                &mut q_tgt_scratch[..n_act],
                                                &mut tau_scratch[..n_act],
                                            );
                                        }
                                        HilBackend::V2(v2) => {
                                            let mut s = V2SensorReading::default();
                                            s.servo_rad.copy_from_slice(&snap.q_meas[..12]);
                                            s.yaw_rad.copy_from_slice(&snap.q_meas[12..17]);
                                            s.proj_g = [0.0, 0.0, snap.proj_g_z];
                                            s.timestamp_s = snap.sim_ts;
                                            s.bus_ok = false;
                                            let _ = v2.step_hardware_tick(&s, step_dt, Some(now_s));
                                        }
                                    }
                                }
                                last_timeout_tick = now_inst;
                                if !stream_timed_out {
                                    stream_timed_out = true;
                                    if let Ok(mut g) = tel_w.lock() {
                                        g.timeout_trips += 1;
                                        g.watchdog_faults += 1;
                                    }
                                }
                            }
                        }
                        #[cfg(windows)]
                        wait_udp_readable(&sock, 5_000);
                        continue;
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            std::io::ErrorKind::ConnectionReset
                                | std::io::ErrorKind::ConnectionAborted
                                | std::io::ErrorKind::Interrupted
                        ) || matches!(
                            e.raw_os_error(),
                            Some(10054) | Some(10053) | Some(10052) | Some(10004)
                        ) =>
                    {
                        continue;
                    }
                    Err(e) => {
                        eprintln!(
                            "HilUdpServer recv_from fatal error: {e} (raw={:?})",
                            e.raw_os_error()
                        );
                        break;
                    }
                };

                let t_rx = Instant::now();
                served += 1;

                let hdr = match parse_req_header_and_verify_crc(&rx_buf[..n]) {
                    Ok(h) => h,
                    Err((code, seq_id, send_ns, _msg)) => {
                        let proc_us = t_rx.elapsed().as_secs_f64() * 1e6;
                        let n_tx = encode_hil_reply_raw(
                            code,
                            SafetyMode::HoldLastSafe as u8,
                            0,
                            seq_id,
                            send_ns,
                            proc_us as f32,
                            safety_fault::NONFINITE,
                            &[],
                            &[],
                            &[],
                            &mut tx_buf,
                        );
                        if let Ok(mut g) = tel_w.lock() {
                            g.packets_rx += 1;
                            g.packets_tx += 1;
                            if code == hil_status::CRC_ERR {
                                g.crc_errors += 1;
                            } else {
                                g.malformed_packets += 1;
                            }
                            g.record_proc(proc_us);
                        }
                        if sock.send_to(&tx_buf[..n_tx], peer).is_err() {
                            if let Ok(mut g) = tel_w.lock() {
                                g.packets_tx = g.packets_tx.saturating_sub(1);
                            }
                        }
                        continue;
                    }
                };

                let mut seq_gap = false;
                if let Some(prev) = last_seq {
                    if hdr.seq_id != prev.wrapping_add(1) && hdr.kind != HilPacketKind::Reset {
                        seq_gap = true;
                    }
                }
                last_seq = Some(hdr.seq_id);

                let req_clear = (hdr.flags & hil_req_flags::CLEAR_ESTOP) != 0;
                let req_estop = (hdr.flags & hil_req_flags::MANUAL_ESTOP) != 0;
                if req_clear && !req_estop {
                    backend.clear_estop();
                }
                if req_estop && hdr.kind != HilPacketKind::Reset {
                    backend.trigger_manual_estop();
                }

                let mut status_code = hil_status::OK;
                let mut safety_mode = SafetyMode::Normal as u8;
                let mut safety_flags = 1u8;
                let mut safety_faults = 0u32;
                let mut out_act_len = 0usize;
                let mut stale_packet = false;

                match hdr.kind {
                    HilPacketKind::Ping => {
                        out_act_len = 0;
                        let estop = backend.estop_latched();
                        safety_faults = backend.latched_faults();
                        safety_flags = if estop { 2 } else { 1 };
                        safety_mode = if estop {
                            SafetyMode::SoftNeutralRamp as u8
                        } else {
                            SafetyMode::Normal as u8
                        };
                    }
                    HilPacketKind::Reset => {
                        let act_dim = backend.act_dim();
                        if hdr.act_dim == act_dim {
                            let mut cur = HIL_REQ_HEADER_BYTES;
                            for i in 0..act_dim {
                                q_scratch[i] = f64::from_le_bytes([
                                    rx_buf[cur],
                                    rx_buf[cur + 1],
                                    rx_buf[cur + 2],
                                    rx_buf[cur + 3],
                                    rx_buf[cur + 4],
                                    rx_buf[cur + 5],
                                    rx_buf[cur + 6],
                                    rx_buf[cur + 7],
                                ]);
                                cur += 8;
                            }
                            match &mut backend {
                                HilBackend::Mlp(rt) => {
                                    rt.reset(Some(&q_scratch[..act_dim]), Some(hdr.sim_timestamp_s));
                                }
                                HilBackend::V2(v2) => {
                                    let mut s = V2SensorReading::default();
                                    s.servo_rad.copy_from_slice(&q_scratch[..12]);
                                    s.yaw_rad.copy_from_slice(&q_scratch[12..17]);
                                    s.timestamp_s = hdr.sim_timestamp_s;
                                    v2.reset_from_hardware(&s, 0.0);
                                }
                            }
                        } else {
                            match &mut backend {
                                HilBackend::Mlp(rt) => rt.reset(None, Some(hdr.sim_timestamp_s)),
                                HilBackend::V2(v2) => {
                                    let mut s = V2SensorReading::default();
                                    s.timestamp_s = hdr.sim_timestamp_s;
                                    v2.reset_from_hardware(&s, 0.0);
                                }
                            }
                        }
                        // Process manual E-stop AFTER reset handling so Reset never clears it.
                        if req_estop {
                            backend.trigger_manual_estop();
                        }
                        let estop = backend.estop_latched();
                        safety_faults = backend.latched_faults();
                        safety_flags = if estop { 2 } else { 1 };
                        safety_mode = if estop {
                            SafetyMode::SoftNeutralRamp as u8
                        } else {
                            SafetyMode::Normal as u8
                        };
                        last_seq = Some(hdr.seq_id);
                        stream_clock = None;
                        last_step_snap = None;
                        stream_timed_out = false;
                        last_timeout_tick = t_rx;
                    }
                    HilPacketKind::InferOnly => {
                        let obs_dim = backend.obs_dim();
                        let act_dim = backend.act_dim();
                        if hdr.obs_dim != obs_dim {
                            status_code = hil_status::DIM_ERR;
                        } else {
                            let mut cur = HIL_REQ_HEADER_BYTES;
                            for i in 0..obs_dim {
                                obs_scratch[i] = f32::from_le_bytes([
                                    rx_buf[cur],
                                    rx_buf[cur + 1],
                                    rx_buf[cur + 2],
                                    rx_buf[cur + 3],
                                ]);
                                cur += 4;
                            }
                            match &mut backend {
                                HilBackend::Mlp(rt) => {
                                    if rt
                                        .infer(&obs_scratch[..obs_dim], &mut act_f32_scratch[..act_dim])
                                        .is_ok()
                                    {
                                        let clip = rt.meta.action_clip;
                                        for i in 0..act_dim {
                                            let a = act_f32_scratch[i] as f64;
                                            let ac = if clip > 0.0 && a.is_finite() {
                                                a.clamp(-clip, clip)
                                            } else {
                                                a
                                            };
                                            q_tgt_scratch[i] =
                                                rt.meta.q_default[i] + rt.meta.action_scale[i] * ac;
                                            tau_scratch[i] = 0.0;
                                        }
                                        out_act_len = act_dim;
                                    } else {
                                        status_code = hil_status::RUNTIME_ERR;
                                        safety_faults = rt.safety.latched_faults;
                                        safety_flags = if rt.safety.estop_latched { 2 } else { 0 };
                                        safety_mode = if rt.safety.estop_latched {
                                            SafetyMode::SoftNeutralRamp as u8
                                        } else {
                                            SafetyMode::HoldLastSafe as u8
                                        };
                                    }
                                }
                                HilBackend::V2(v2) => {
                                    if let Ok((act, _)) = v2.infer_raw(&obs_scratch[..obs_dim]) {
                                        act_f32_scratch[..17].copy_from_slice(&act);
                                        for i in 0..12 {
                                            q_tgt_scratch[i] = (v2.ten_neutral
                                                + (act[i] as f64).clamp(-1.0, 1.0) * v2.ten_span)
                                                .clamp(v2.ten_lo, v2.ten_hi);
                                            tau_scratch[i] = 0.0;
                                        }
                                        for j in 0..5 {
                                            q_tgt_scratch[12 + j] =
                                                ((act[12 + j] as f64).clamp(-1.0, 1.0) * v2.yaw_span)
                                                    .clamp(-v2.yaw_span, v2.yaw_span);
                                            tau_scratch[12 + j] = 0.0;
                                        }
                                        out_act_len = 17;
                                    } else {
                                        status_code = hil_status::RUNTIME_ERR;
                                        safety_faults = v2.safety.latched_faults;
                                        safety_flags = if v2.safety.estop_latched { 2 } else { 0 };
                                        safety_mode = if v2.safety.estop_latched {
                                            SafetyMode::SoftNeutralRamp as u8
                                        } else {
                                            SafetyMode::HoldLastSafe as u8
                                        };
                                    }
                                }
                            }
                        }
                    }
                    HilPacketKind::StepGuarded => {
                        let expected_obs_dim = backend.obs_dim();
                        let act_dim = backend.act_dim();
                        let v2_obs_ok = matches!(backend, HilBackend::V2(_))
                            && matches!(hdr.obs_dim, 0 | 3 | 6 | 9)
                            || hdr.obs_dim == expected_obs_dim;
                        let dim_ok = match backend {
                            HilBackend::Mlp(_) => {
                                hdr.obs_dim == expected_obs_dim && hdr.act_dim == act_dim
                            }
                            HilBackend::V2(_) => v2_obs_ok && hdr.act_dim == act_dim,
                        };
                        if !dim_ok {
                            status_code = hil_status::DIM_ERR;
                        } else {
                            let n_obs = hdr.obs_dim;
                            let mut cur = HIL_REQ_HEADER_BYTES;
                            for i in 0..n_obs {
                                obs_scratch[i] = f32::from_le_bytes([
                                    rx_buf[cur],
                                    rx_buf[cur + 1],
                                    rx_buf[cur + 2],
                                    rx_buf[cur + 3],
                                ]);
                                cur += 4;
                            }
                            for i in 0..act_dim {
                                q_scratch[i] = f64::from_le_bytes([
                                    rx_buf[cur],
                                    rx_buf[cur + 1],
                                    rx_buf[cur + 2],
                                    rx_buf[cur + 3],
                                    rx_buf[cur + 4],
                                    rx_buf[cur + 5],
                                    rx_buf[cur + 6],
                                    rx_buf[cur + 7],
                                ]);
                                cur += 8;
                            }
                            for i in 0..act_dim {
                                qd_scratch[i] = f64::from_le_bytes([
                                    rx_buf[cur],
                                    rx_buf[cur + 1],
                                    rx_buf[cur + 2],
                                    rx_buf[cur + 3],
                                    rx_buf[cur + 4],
                                    rx_buf[cur + 5],
                                    rx_buf[cur + 6],
                                    rx_buf[cur + 7],
                                ]);
                                cur += 8;
                            }
                            let mut bus_ok = (hdr.flags & hil_req_flags::BUS_OK) != 0;
                            let dt_opt = if hdr.dt_s > 0.0 && hdr.dt_s.is_finite() {
                                Some(hdr.dt_s)
                            } else {
                                None
                            };
                            let sim_ts = hdr.sim_timestamp_s;
                            let (now_opt, backward_ts) = if sim_ts.is_finite() {
                                match stream_clock {
                                    Some(ref clk) => {
                                        let host_now_s = clk.origin_sim_s
                                            + t_rx.duration_since(clk.origin_rx).as_secs_f64();
                                        let effective_now_s = host_now_s.max(clk.max_seen_sim_ts);
                                        let is_backward = sim_ts < clk.last_sim_ts - 1e-12;
                                        (Some(effective_now_s), is_backward)
                                    }
                                    None => (Some(sim_ts), false),
                                }
                            } else {
                                (None, false)
                            };
                            if backward_ts {
                                bus_ok = false;
                            }
                            let mut step_ok = false;
                            let mut step_faults = 0u32;
                            match &mut backend {
                                HilBackend::Mlp(rt) => {
                                    match rt.step_guarded(
                                        &obs_scratch[..n_obs],
                                        &q_scratch[..act_dim],
                                        &qd_scratch[..act_dim],
                                        hdr.proj_g_z,
                                        sim_ts,
                                        dt_opt,
                                        now_opt,
                                        bus_ok,
                                    ) {
                                        Ok(step) => {
                                            for i in 0..act_dim {
                                                act_f32_scratch[i] = step.raw_action[i] as f32;
                                                q_tgt_scratch[i] = step.q_target[i];
                                                tau_scratch[i] = step.tau_cmd[i];
                                            }
                                            out_act_len = act_dim;
                                            safety_mode = step.safety.mode as u8;
                                            safety_flags = (if step.safety.ok { 1 } else { 0 })
                                                | (if step.safety.estop_active { 2 } else { 0 });
                                            safety_faults = step.safety.faults;
                                            step_faults = step.safety.faults;
                                            step_ok = true;
                                        }
                                        Err(_) => {
                                            status_code = hil_status::RUNTIME_ERR;
                                        }
                                    }
                                }
                                HilBackend::V2(v2) => {
                                    let mut s = V2SensorReading::default();
                                    s.servo_rad.copy_from_slice(&q_scratch[..12]);
                                    s.yaw_rad.copy_from_slice(&q_scratch[12..17]);
                                    s.timestamp_s = sim_ts;
                                    s.bus_ok = bus_ok;
                                    let mut cmd_err = false;
                                    if n_obs == 9 {
                                        s.gyro_rad_s = [
                                            obs_scratch[0] as f64,
                                            obs_scratch[1] as f64,
                                            obs_scratch[2] as f64,
                                        ];
                                        s.proj_g = [
                                            obs_scratch[3] as f64,
                                            obs_scratch[4] as f64,
                                            obs_scratch[5] as f64,
                                        ];
                                        if v2.try_set_command(
                                            obs_scratch[6] as f64,
                                            obs_scratch[7] as f64,
                                            obs_scratch[8] as f64,
                                        )
                                        .is_err()
                                        {
                                            cmd_err = true;
                                        }
                                    } else if n_obs == 6 {
                                        s.gyro_rad_s = [
                                            obs_scratch[0] as f64,
                                            obs_scratch[1] as f64,
                                            obs_scratch[2] as f64,
                                        ];
                                        s.proj_g = [
                                            obs_scratch[3] as f64,
                                            obs_scratch[4] as f64,
                                            obs_scratch[5] as f64,
                                        ];
                                    } else if n_obs == 3 {
                                        if v2.try_set_command(
                                            obs_scratch[0] as f64,
                                            obs_scratch[1] as f64,
                                            obs_scratch[2] as f64,
                                        )
                                        .is_err()
                                        {
                                            cmd_err = true;
                                        }
                                        let lat = (1.0 - hdr.proj_g_z * hdr.proj_g_z).max(0.0).sqrt();
                                        s.proj_g = [0.0, lat, hdr.proj_g_z];
                                    } else {
                                        let lat = (1.0 - hdr.proj_g_z * hdr.proj_g_z).max(0.0).sqrt();
                                        s.proj_g = [0.0, lat, hdr.proj_g_z];
                                    }
                                    if cmd_err {
                                        status_code = hil_status::RUNTIME_ERR;
                                        safety_faults = v2.safety.latched_faults;
                                        safety_flags = if v2.safety.estop_latched { 2 } else { 0 };
                                        safety_mode = if v2.safety.estop_latched {
                                            SafetyMode::SoftNeutralRamp as u8
                                        } else {
                                            SafetyMode::HoldLastSafe as u8
                                        };
                                    } else {
                                        let dt_v2 = dt_opt.unwrap_or(v2.sensor_dt_s);
                                        let (sc, yc, st) = v2.step_hardware_tick(&s, dt_v2, now_opt);
                                        for i in 0..17 {
                                            act_f32_scratch[i] = v2.prev_action[i] as f32;
                                            tau_scratch[i] = 0.0;
                                        }
                                        q_tgt_scratch[..12].copy_from_slice(&sc);
                                        q_tgt_scratch[12..17].copy_from_slice(&yc);
                                        out_act_len = 17;
                                        safety_mode = st.mode as u8;
                                        safety_flags = (if st.ok { 1 } else { 0 })
                                            | (if st.estop_active { 2 } else { 0 });
                                        safety_faults = st.faults;
                                        step_faults = st.faults;
                                        step_ok = true;
                                    }
                                }
                            }
                            if step_ok {
                                let timed_out_step = (step_faults & safety_fault::BUS_TIMEOUT) != 0;
                                if timed_out_step || backward_ts {
                                    stale_packet = true;
                                }
                                if sim_ts.is_finite() && !backward_ts && !timed_out_step {
                                    match stream_clock {
                                        Some(ref mut clk) => {
                                            let host_now_s = clk.origin_sim_s
                                                + t_rx.duration_since(clk.origin_rx).as_secs_f64();
                                            if sim_ts > host_now_s {
                                                clk.origin_sim_s = sim_ts;
                                                clk.origin_rx = t_rx;
                                            }
                                            clk.last_sim_ts = sim_ts;
                                            if sim_ts > clk.max_seen_sim_ts {
                                                clk.max_seen_sim_ts = sim_ts;
                                            }
                                            clk.last_rx = t_rx;
                                        }
                                        None => {
                                            stream_clock = Some(StreamClock {
                                                origin_sim_s: sim_ts,
                                                origin_rx: t_rx,
                                                last_sim_ts: sim_ts,
                                                max_seen_sim_ts: sim_ts,
                                                last_rx: t_rx,
                                            });
                                        }
                                    }
                                    if q_scratch[..act_dim].iter().all(|v| v.is_finite())
                                        && qd_scratch[..act_dim].iter().all(|v| v.is_finite())
                                        && hdr.proj_g_z.is_finite()
                                    {
                                        last_step_snap = Some(LastStepSnapshot {
                                            q_meas: q_scratch,
                                            qd_meas: qd_scratch,
                                            proj_g_z: hdr.proj_g_z,
                                            sim_ts,
                                            act_dim,
                                        });
                                    }
                                    stream_timed_out = false;
                                    last_timeout_tick = t_rx;
                                }
                            }
                        }
                    }
                }

                let proc_us = t_rx.elapsed().as_secs_f64() * 1e6;
                let n_tx = encode_hil_reply_raw(
                    status_code,
                    safety_mode,
                    safety_flags,
                    hdr.seq_id,
                    hdr.client_send_ns,
                    proc_us as f32,
                    safety_faults,
                    &act_f32_scratch[..out_act_len],
                    &q_tgt_scratch[..out_act_len],
                    &tau_scratch[..out_act_len],
                    &mut tx_buf,
                );
                if let Ok(mut g) = tel_w.lock() {
                    g.packets_rx += 1;
                    g.packets_tx += 1;
                    if seq_gap {
                        g.seq_gaps += 1;
                    }
                    if safety_faults != 0 {
                        g.watchdog_faults += 1;
                    }
                    if stale_packet {
                        g.stale_packets += 1;
                    }
                    g.record_proc(proc_us);
                }
                if sock.send_to(&tx_buf[..n_tx], peer).is_err() {
                    if let Ok(mut g) = tel_w.lock() {
                        g.packets_tx = g.packets_tx.saturating_sub(1);
                    }
                }
            }
        });

        Ok(Self {
            local_addr,
            stop_flag,
            telemetry,
            worker: Some(worker),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn port(&self) -> u16 {
        self.local_addr.port()
    }

    pub fn stats(&self) -> HilServerStats {
        self.telemetry
            .lock()
            .map(|g| g.snapshot())
            .unwrap_or_default()
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl Drop for HilUdpServer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Pure-Rust UDP HIL client for closed-loop real-time tests and hardware bridges.
pub struct HilUdpClient {
    sock: UdpSocket,
    server_addr: SocketAddr,
    t_epoch: Instant,
    next_seq: u32,
    tx_buf: [u8; HIL_MAX_UDP_BYTES],
    rx_buf: [u8; HIL_MAX_UDP_BYTES],
}

impl HilUdpClient {
    pub fn connect(server_addr: SocketAddr, timeout: Duration) -> Result<Self, String> {
        let sock = UdpSocket::bind("127.0.0.1:0")
            .map_err(|e| format!("failed to bind UDP client socket: {e}"))?;
        sock.set_read_timeout(Some(timeout))
            .map_err(|e| format!("failed to set UDP client timeout: {e}"))?;
        Ok(Self {
            sock,
            server_addr,
            t_epoch: Instant::now(),
            next_seq: 1,
            tx_buf: [0u8; HIL_MAX_UDP_BYTES],
            rx_buf: [0u8; HIL_MAX_UDP_BYTES],
        })
    }

    pub fn exchange(
        &mut self,
        mut req: HilRequestPacket,
    ) -> Result<(HilReplyPacket, f64), String> {
        if req.seq_id == 0 {
            req.seq_id = self.next_seq;
            self.next_seq = self.next_seq.wrapping_add(1).max(1);
        } else {
            self.next_seq = req.seq_id.wrapping_add(1).max(1);
        }
        let send_ns = self.t_epoch.elapsed().as_nanos() as u64;
        req.client_send_ns = send_ns;

        let n_tx = encode_hil_request(&req, &mut self.tx_buf)?;
        self.sock
            .send_to(&self.tx_buf[..n_tx], self.server_addr)
            .map_err(|e| format!("UDP send failed: {e}"))?;

        let (n_rx, _) = self
            .sock
            .recv_from(&mut self.rx_buf)
            .map_err(|e| format!("UDP recv failed: {e}"))?;
        let rtt_us = (self.t_epoch.elapsed().as_nanos() as u64).saturating_sub(send_ns) as f64
            * 1e-3;
        let rep = decode_hil_reply(&self.rx_buf[..n_rx])?;
        Ok((rep, rtt_us))
    }

    pub fn send_raw_and_recv(&mut self, raw: &[u8]) -> Result<HilReplyPacket, String> {
        self.sock
            .send_to(raw, self.server_addr)
            .map_err(|e| format!("UDP send failed: {e}"))?;
        let (n_rx, _) = self
            .sock
            .recv_from(&mut self.rx_buf)
            .map_err(|e| format!("UDP recv failed: {e}"))?;
        decode_hil_reply(&self.rx_buf[..n_rx])
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::swb::SwbArchive;

    fn make_synthetic_swb_bytes(obs_dim: usize, act_dim: usize) -> Vec<u8> {
        make_synthetic_swb_bytes_with_timeout(
            obs_dim,
            act_dim,
            0.1,
            0.5,
            "soft_neutral_ramp",
        )
    }

    fn make_synthetic_swb_bytes_with_timeout(
        obs_dim: usize,
        act_dim: usize,
        bus_timeout_s: f64,
        hard_timeout_s: f64,
        timeout_mode: &str,
    ) -> Vec<u8> {
        let h0 = 32usize;
        let mut weights = Vec::<u8>::new();
        let mut append_f32 = |vals: &[f32]| -> (usize, usize) {
            while !weights.len().is_multiple_of(16) {
                weights.push(0);
            }
            let off = weights.len();
            for &v in vals {
                weights.extend_from_slice(&v.to_le_bytes());
            }
            (off, vals.len() * 4)
        };

        let w0: Vec<f32> = (0..h0 * obs_dim)
            .map(|i| ((i as f32) * 0.13).sin() * 0.08)
            .collect();
        let b0 = vec![0.01f32; h0];
        let w1: Vec<f32> = (0..act_dim * h0)
            .map(|i| ((i as f32) * 0.19).cos() * 0.08)
            .collect();
        let b1 = vec![0.0f32; act_dim];
        let (o_w0, l_w0) = append_f32(&w0);
        let (o_b0, l_b0) = append_f32(&b0);
        let (o_w1, l_w1) = append_f32(&w1);
        let (o_b1, l_b1) = append_f32(&b1);

        let q_def = vec![0.0f64; act_dim];
        let a_sc = vec![0.25f64; act_dim];
        let q_min = vec![-2.5f64; act_dim];
        let q_max = vec![2.5f64; act_dim];
        let kp = vec![30.0f64; act_dim];
        let kd = vec![0.8f64; act_dim];
        let tau = vec![25.0f64; act_dim];
        let fmt_arr = |v: &[f64]| -> String {
            let s: Vec<String> = v.iter().map(|x| format!("{x:.4}")).collect();
            format!("[{}]", s.join(","))
        };
        let header_json = format!(
            "{{\"format\":\"serpworm_swb_v1\",\"model_type\":\"mlp_actor\",\"robot_name\":\"test_go2\",\
             \"obs_dim\":{obs_dim},\"frame_size\":{obs_dim},\"history_len\":1,\"act_dim\":{act_dim},\"action_size\":{act_dim},\
             \"obs_clip\":10.0,\"policy_dt_s\":0.002,\"sensor_dt_s\":0.002,\
             \"arch\":{{\"arch\":\"mlp_actor\",\"activation\":\"elu\",\"elu_alpha\":1.0,\
             \"hidden_dims\":[{h0}],\"layer_dims\":[{h0},{act_dim}],\"normalize_obs\":false,\"output_tanh\":false,\
             \"action_clip\":5.0,\"action_scale\":{},\"q_default\":{},\
             \"kp\":{},\"kd\":{},\"tau_max\":{},\"omega_max\":{}}},\
             \"generic_safety\":{{\"q_default\":{},\"q_min\":{},\"q_max\":{},\"qd_max\":{},\"kp\":{},\"kd\":{},\"tau_max\":{},\"omega_max\":{},\
             \"min_upright_cos\":0.5,\"bus_timeout_s\":{bus_timeout_s},\"hard_timeout_s\":{hard_timeout_s},\
             \"timeout_mode\":\"{timeout_mode}\",\"neutral_ramp_rate_rad_s\":2.0,\
             \"estop_on_joint_limit\":true,\"estop_on_tilt\":true,\"estop_on_vel_limit\":false,\"clamp_q_target\":true}},\
             \"tensors\":[\
             {{\"name\":\"mlp.0.weight\",\"shape\":[{h0},{obs_dim}],\"offset\":{o_w0},\"numel\":{}}},\
             {{\"name\":\"mlp.0.bias\",\"shape\":[{h0}],\"offset\":{o_b0},\"numel\":{h0}}},\
             {{\"name\":\"mlp.1.weight\",\"shape\":[{act_dim},{h0}],\"offset\":{o_w1},\"numel\":{}}},\
             {{\"name\":\"mlp.1.bias\",\"shape\":[{act_dim}],\"offset\":{o_b1},\"numel\":{act_dim}}}]}}",
            fmt_arr(&a_sc),
            fmt_arr(&q_def),
            fmt_arr(&kp),
            fmt_arr(&kd),
            fmt_arr(&tau),
            fmt_arr(&q_def),
            fmt_arr(&q_def),
            fmt_arr(&q_min),
            fmt_arr(&q_max),
            fmt_arr(&q_def),
            fmt_arr(&kp),
            fmt_arr(&kd),
            fmt_arr(&tau),
            fmt_arr(&q_def),
            h0 * obs_dim,
            act_dim * h0,
        );
        let _ = (l_w0, l_b0, l_w1, l_b1);

        let hj = header_json.as_bytes();
        let weights_offset = ((32 + hj.len() + 63) & !63) as u64;
        let weights_len = weights.len() as u64;
        let mut raw = Vec::with_capacity(weights_offset as usize + weights.len() + 4);
        raw.extend_from_slice(b"SWB1");
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&(hj.len() as u32).to_le_bytes());
        raw.extend_from_slice(&weights_offset.to_le_bytes());
        raw.extend_from_slice(&weights_len.to_le_bytes());
        raw.extend_from_slice(hj);
        while raw.len() < weights_offset as usize {
            raw.push(0);
        }
        raw.extend_from_slice(&weights);
        let crc = crc32_ieee(&raw);
        raw.extend_from_slice(&crc.to_le_bytes());
        raw
    }

    #[test]
    fn test_hil_udp_500hz_loopback_crc_and_watchdog() {
        let raw = make_synthetic_swb_bytes(48, 12);
        let archive = SwbArchive::from_bytes(&raw).expect("synthetic SWB parse");
        let rt = MlpRuntime::from_archive(archive).expect("MlpRuntime");
        let mut srv =
            HilUdpServer::start_with_runtime(rt, "127.0.0.1:0", None).expect("UDP server start");
        let mut cli = HilUdpClient::connect(srv.local_addr(), Duration::from_millis(1000))
            .expect("UDP client connect");

        // 1. Reset packet
        let (rep0, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::Reset,
                flags: hil_req_flags::BUS_OK,
                seq_id: 1,
                client_send_ns: 0,
                sim_timestamp_s: 0.0,
                dt_s: 0.002,
                proj_g_z: -1.0,
                obs: vec![],
                q_meas: vec![0.0; 12],
                qd_meas: vec![],
            })
            .expect("reset exchange");
        assert_eq!(rep0.status_code, hil_status::OK);

        // 2. 100 consecutive 500 Hz guarded steps over localhost UDP
        let mut obs = vec![0.0f32; 48];
        let q = vec![0.0f64; 12];
        let qd = vec![0.0f64; 12];
        let mut rtts = Vec::with_capacity(100);
        for k in 0..100u32 {
            obs[(k as usize) % 48] = ((k as f32) * 0.1).sin() * 0.2;
            let (rep, rtt_us) = cli
                .exchange(HilRequestPacket {
                    kind: HilPacketKind::StepGuarded,
                    flags: hil_req_flags::BUS_OK,
                    seq_id: 0,
                    client_send_ns: 0,
                    sim_timestamp_s: (k as f64 + 1.0) * 0.002,
                    dt_s: 0.002,
                    proj_g_z: -1.0,
                    obs: obs.clone(),
                    q_meas: q.clone(),
                    qd_meas: qd.clone(),
                })
                .expect("step exchange");
            assert_eq!(rep.status_code, hil_status::OK);
            assert_eq!(rep.raw_action.len(), 12);
            assert_eq!(rep.safety_faults, 0);
            assert!(rep.tau_cmd.iter().all(|v| v.is_finite()));
            rtts.push(rtt_us);
        }

        // 3. Tamper 1 bit -> server must detect CRC_ERR
        let mut bad_buf = [0u8; 256];
        let n_bad = encode_hil_request(
            &HilRequestPacket {
                kind: HilPacketKind::Ping,
                flags: hil_req_flags::BUS_OK,
                seq_id: 999,
                client_send_ns: 12345,
                sim_timestamp_s: 0.0,
                dt_s: 0.002,
                proj_g_z: -1.0,
                obs: vec![],
                q_meas: vec![],
                qd_meas: vec![],
            },
            &mut bad_buf,
        )
        .unwrap();
        bad_buf[10] ^= 0x01;
        let rep_bad = cli.send_raw_and_recv(&bad_buf[..n_bad]).expect("bad crc reply");
        assert_eq!(rep_bad.status_code, hil_status::CRC_ERR);

        // 4. Tilt fault injection -> watchdog trips TILT & estop_active
        let (rep_tilt, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::StepGuarded,
                flags: hil_req_flags::BUS_OK,
                seq_id: 0,
                client_send_ns: 0,
                sim_timestamp_s: 0.204,
                dt_s: 0.002,
                proj_g_z: -0.1, // > 80 deg tilt!
                obs,
                q_meas: q,
                qd_meas: qd,
            })
            .expect("tilt exchange");
        assert_eq!(rep_tilt.status_code, hil_status::OK);
        assert_ne!(rep_tilt.safety_faults & safety_fault::TILT, 0);
        assert_ne!(rep_tilt.safety_flags & 2, 0); // estop_active

        let st = srv.stats();
        assert_eq!(st.packets_rx, 103);
        assert_eq!(st.packets_tx, 103);
        assert_eq!(st.crc_errors, 1);
        assert!(st.watchdog_faults >= 1);
        assert!(st.mean_proc_us < 2000.0);
        srv.stop();
    }

    #[test]
    fn test_hil_udp_stale_and_backward_packet_trips_watchdog() {
        let raw = make_synthetic_swb_bytes_with_timeout(48, 12, 0.05, 0.40, "hold_last_safe");
        let archive = SwbArchive::from_bytes(&raw).expect("synthetic SWB parse");
        let rt = MlpRuntime::from_archive(archive).expect("MlpRuntime");
        let mut srv =
            HilUdpServer::start_with_runtime(rt, "127.0.0.1:0", None).expect("UDP server start");
        let mut cli = HilUdpClient::connect(srv.local_addr(), Duration::from_millis(1000))
            .expect("UDP client connect");

        let (rep_reset, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::Reset,
                flags: hil_req_flags::BUS_OK,
                seq_id: 1,
                client_send_ns: 0,
                sim_timestamp_s: 0.0,
                dt_s: 0.002,
                proj_g_z: -1.0,
                obs: vec![],
                q_meas: vec![0.0; 12],
                qd_meas: vec![],
            })
            .expect("reset");
        assert_eq!(rep_reset.status_code, hil_status::OK);

        // 1. Fresh baseline step establishes non-zero last_safe_q target
        let obs_a = vec![1.0f32; 48];
        let q = vec![0.0f64; 12];
        let qd = vec![0.0f64; 12];
        let (rep_fresh, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::StepGuarded,
                flags: hil_req_flags::BUS_OK,
                seq_id: 0,
                client_send_ns: 0,
                sim_timestamp_s: 0.010,
                dt_s: 0.002,
                proj_g_z: -1.0,
                obs: obs_a.clone(),
                q_meas: q.clone(),
                qd_meas: qd.clone(),
            })
            .expect("fresh step");
        assert_eq!(rep_fresh.status_code, hil_status::OK);
        assert_eq!(rep_fresh.safety_faults, safety_fault::NONE);
        assert_eq!(rep_fresh.safety_mode, SafetyMode::Normal as u8);
        assert_eq!(rep_fresh.safety_flags & 1, 1);
        let q_safe_hold = rep_fresh.q_target.clone();

        // 2. Sleep longer than bus_timeout_s (50 ms) then send a stale packet whose sim_timestamp_s
        //    is far behind host elapsed clock, with opposite obs -> must trip BUS_TIMEOUT & hold last safe!
        thread::sleep(Duration::from_millis(90));
        let obs_b = vec![-2.5f32; 48];
        let (rep_stale, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::StepGuarded,
                flags: hil_req_flags::BUS_OK,
                seq_id: 0,
                client_send_ns: 0,
                sim_timestamp_s: 0.012, // ~88 ms older than host-elapsed ~0.100 s
                dt_s: 0.002,
                proj_g_z: -1.0,
                obs: obs_b.clone(),
                q_meas: q.clone(),
                qd_meas: qd.clone(),
            })
            .expect("stale step");
        assert_eq!(rep_stale.status_code, hil_status::OK);
        assert_ne!(rep_stale.safety_faults & safety_fault::BUS_TIMEOUT, 0);
        assert_eq!(rep_stale.safety_flags & 1, 0); // !ok
        assert_eq!(rep_stale.safety_mode, SafetyMode::HoldLastSafe as u8);
        for (got, expected) in rep_stale.q_target.iter().zip(q_safe_hold.iter()) {
            assert!(
                (got - expected).abs() < 1e-9,
                "stale packet must hold last safe target: got={got} expected={expected}"
            );
        }

        // 3. Send fresh current-clock packet to recover, then send a strictly backward timestamp
        let (rep_rec, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::StepGuarded,
                flags: hil_req_flags::BUS_OK,
                seq_id: 0,
                client_send_ns: 0,
                sim_timestamp_s: 0.250,
                dt_s: 0.002,
                proj_g_z: -1.0,
                obs: obs_b,
                q_meas: q.clone(),
                qd_meas: qd.clone(),
            })
            .expect("recovery step");
        assert_eq!(rep_rec.safety_faults, safety_fault::NONE);
        assert_eq!(rep_rec.safety_mode, SafetyMode::Normal as u8);
        let q_rec_hold = rep_rec.q_target.clone();

        let (rep_back, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::StepGuarded,
                flags: hil_req_flags::BUS_OK,
                seq_id: 0,
                client_send_ns: 0,
                sim_timestamp_s: 0.246, // backward relative to last_sim_ts=0.250
                dt_s: 0.002,
                proj_g_z: -1.0,
                obs: obs_a,
                q_meas: q,
                qd_meas: qd,
            })
            .expect("backward step");
        assert_ne!(rep_back.safety_faults & safety_fault::BUS_TIMEOUT, 0);
        assert_eq!(rep_back.safety_flags & 1, 0);
        assert_eq!(rep_back.safety_mode, SafetyMode::HoldLastSafe as u8);
        for (got, expected) in rep_back.q_target.iter().zip(q_rec_hold.iter()) {
            assert!((got - expected).abs() < 1e-9);
        }

        let st = srv.stats();
        assert!(st.stale_packets >= 2, "expected >=2 stale packets, got {}", st.stale_packets);
        assert!(st.watchdog_faults >= 2, "expected >=2 watchdog faults, got {}", st.watchdog_faults);
        srv.stop();
    }

    #[test]
    fn test_hil_udp_active_stream_stall_trips_timeout_accounting() {
        let raw = make_synthetic_swb_bytes_with_timeout(48, 12, 0.05, 0.20, "soft_neutral_ramp");
        let archive = SwbArchive::from_bytes(&raw).expect("synthetic SWB parse");
        let rt = MlpRuntime::from_archive(archive).expect("MlpRuntime");
        let mut srv =
            HilUdpServer::start_with_runtime(rt, "127.0.0.1:0", None).expect("UDP server start");
        let mut cli = HilUdpClient::connect(srv.local_addr(), Duration::from_millis(1000))
            .expect("UDP client connect");

        // Before any StepGuarded packet, idle server must not trip timeout_trips
        thread::sleep(Duration::from_millis(75));
        let st_idle = srv.stats();
        assert_eq!(st_idle.timeout_trips, 0);
        assert_eq!(st_idle.watchdog_faults, 0);

        // Start active StepGuarded stream
        let obs = vec![0.5f32; 48];
        let q = vec![0.0f64; 12];
        let qd = vec![0.0f64; 12];
        let (rep0, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::StepGuarded,
                flags: hil_req_flags::BUS_OK,
                seq_id: 1,
                client_send_ns: 0,
                sim_timestamp_s: 0.010,
                dt_s: 0.002,
                proj_g_z: -1.0,
                obs: obs.clone(),
                q_meas: q.clone(),
                qd_meas: qd.clone(),
            })
            .expect("first active step");
        assert_eq!(rep0.safety_faults, safety_fault::NONE);
        assert_eq!(srv.stats().timeout_trips, 0);

        // Stall active stream past bus_timeout_s (50 ms) with zero packets sent
        thread::sleep(Duration::from_millis(110));
        let st_stall1 = srv.stats();
        assert_eq!(st_stall1.timeout_trips, 1, "expected exactly 1 timeout trip per stall episode");
        assert!(st_stall1.watchdog_faults >= 1);

        // Remaining stalled does not spam duplicate trips for the same episode
        thread::sleep(Duration::from_millis(60));
        assert_eq!(srv.stats().timeout_trips, 1);

        // Recover with a fresh packet at current elapsed time, then stall a second time
        let (rep_rec, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::StepGuarded,
                flags: hil_req_flags::BUS_OK,
                seq_id: 2,
                client_send_ns: 0,
                sim_timestamp_s: 0.250,
                dt_s: 0.002,
                proj_g_z: -1.0,
                obs,
                q_meas: q,
                qd_meas: qd,
            })
            .expect("recovery step");
        assert_eq!(rep_rec.safety_faults, safety_fault::NONE);

        thread::sleep(Duration::from_millis(110));
        let st_stall2 = srv.stats();
        assert_eq!(st_stall2.timeout_trips, 2, "second stall episode should increment timeout_trips to 2");
        assert!(st_stall2.watchdog_faults >= 2);
        srv.stop();
    }

    pub(crate) fn make_synthetic_v2_swb_bytes(frame_size: usize, history_len: usize) -> Vec<u8> {
        let act_dim = 17usize;
        let est_size = 7usize;
        let est_c1 = 16usize;
        let est_c2 = 12usize;
        let act_c1 = 16usize;
        let act_c2 = 12usize;
        let est_h1 = 24usize;
        let est_h2 = 16usize;
        let act_h1 = 24usize;
        let act_h2 = 16usize;

        let t1 = ((history_len + 1) / 2).max(1);
        let t2 = ((t1 + 1) / 2).max(1);
        let est_enc_dim = est_c2 * t2 + frame_size;
        let act_enc_dim = act_c2 * t2 + frame_size + est_size;

        let mut weights = Vec::<u8>::new();
        let mut entries = Vec::<String>::new();
        let mut push_t = |name: &str, shape: &[usize], fill: f32| {
            while !weights.len().is_multiple_of(16) {
                weights.push(0);
            }
            let off = weights.len();
            let numel: usize = shape.iter().product();
            for i in 0..numel {
                let v = if name == "obs_inv_std" {
                    1.0f32
                } else if fill != 0.0 {
                    fill * ((i as f32) * 0.13 + 0.1).sin()
                } else {
                    0.0f32
                };
                weights.extend_from_slice(&v.to_le_bytes());
            }
            let shape_s = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            entries.push(format!(
                r#"{{"name":"{name}","shape":[{shape_s}],"offset":{off},"numel":{numel}}}"#
            ));
        };

        push_t("obs_mean", &[frame_size], 0.0);
        push_t("obs_inv_std", &[frame_size], 1.0);
        push_t("est_tcn.0.weight", &[est_c1, frame_size, 3], 0.03);
        push_t("est_tcn.0.bias", &[est_c1], 0.0);
        push_t("est_tcn.2.weight", &[est_c2, est_c1, 3], 0.03);
        push_t("est_tcn.2.bias", &[est_c2], 0.0);
        push_t("est_mlp.0.weight", &[est_h1, est_enc_dim], 0.03);
        push_t("est_mlp.0.bias", &[est_h1], 0.0);
        push_t("est_mlp.1.weight", &[est_h1], 1.0);
        push_t("est_mlp.1.bias", &[est_h1], 0.0);
        push_t("est_mlp.3.weight", &[est_h2, est_h1], 0.03);
        push_t("est_mlp.3.bias", &[est_h2], 0.0);
        push_t("est_mlp.4.weight", &[est_h2], 1.0);
        push_t("est_mlp.4.bias", &[est_h2], 0.0);
        push_t("est_mlp.6.weight", &[est_size, est_h2], 0.03);
        push_t("est_mlp.6.bias", &[est_size], 0.0);

        push_t("actor_tcn.0.weight", &[act_c1, frame_size, 3], 0.03);
        push_t("actor_tcn.0.bias", &[act_c1], 0.0);
        push_t("actor_tcn.2.weight", &[act_c2, act_c1, 3], 0.03);
        push_t("actor_tcn.2.bias", &[act_c2], 0.0);
        push_t("actor_mlp.0.weight", &[act_h1, act_enc_dim], 0.03);
        push_t("actor_mlp.0.bias", &[act_h1], 0.0);
        push_t("actor_mlp.1.weight", &[act_h1], 1.0);
        push_t("actor_mlp.1.bias", &[act_h1], 0.0);
        push_t("actor_mlp.3.weight", &[act_h2, act_h1], 0.03);
        push_t("actor_mlp.3.bias", &[act_h2], 0.0);
        push_t("actor_mlp.4.weight", &[act_h2], 1.0);
        push_t("actor_mlp.4.bias", &[act_h2], 0.0);
        push_t("actor_mlp.6.weight", &[act_dim, act_h2], 0.05);
        push_t("actor_mlp.6.bias", &[act_dim], 0.01);

        let hdr_json = format!(
            r#"{{"format":"serpworm_swb_v1","model_type":"autonomous_est","source_schema":"v2_estnet_72d","tendon_pairing":"independent_12d","action_mode":"delta","delta_step_scale":0.45,"frame_flip":[1.0,1.0,1.0],"frame_size":{frame_size},"history_len":{history_len},"action_size":{act_dim},"est_size":{est_size},"risk_size":0,"include_q_err":true,"mean_bound":3.0,"obs_clip":10.0,"policy_dt_s":0.06,"sensor_dt_s":0.02,"vx_max_mm_s":250.0,"wz_max_rad_s":0.32,"vx_scale_floor":0.05,"dq_ema_alpha":0.35,"arch":{{"est_tcn_c1":{est_c1},"est_tcn_c2":{est_c2},"actor_tcn_c1":{act_c1},"actor_tcn_c2":{act_c2},"est_mlp_h1":{est_h1},"est_mlp_h2":{est_h2},"actor_mlp_h1":{act_h1},"actor_mlp_h2":{act_h2}}},"hardware":{{"servo_min_deg":26.0,"servo_max_deg":154.0,"servo_neutral_deg":90.0,"servo_filter_tau_s":0.045,"servo_slew_rad_s":6.0,"servo_speed_limit_rad_s":8.2,"yaw_action_limit_deg":29.0,"yaw_hard_limit_deg":35.0,"yaw_filter_tau_s":0.05,"yaw_slew_rad_s":5.0,"yaw_speed_limit_rad_s":8.2,"min_upright_cos":0.35}},"safety":{{"yaw_hard_limit_deg":35.0,"servo_min_deg":26.0,"servo_max_deg":154.0,"servo_neutral_deg":90.0,"min_upright_cos":0.35,"bus_timeout_s":0.08,"hard_timeout_s":0.25,"timeout_mode":"soft_neutral_ramp","neutral_ramp_rate_rad_s":1.5,"estop_on_joint_limit":true,"estop_on_tilt":true}},"tensors":[{}]}}"#,
            entries.join(",")
        );
        let hj = hdr_json.as_bytes();
        let weights_offset = ((32 + hj.len() + 63) & !63) as u64;
        let weights_len = weights.len() as u64;
        let mut raw = Vec::with_capacity(weights_offset as usize + weights.len() + 4);
        raw.extend_from_slice(b"SWB1");
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&(hj.len() as u32).to_le_bytes());
        raw.extend_from_slice(&weights_offset.to_le_bytes());
        raw.extend_from_slice(&weights_len.to_le_bytes());
        raw.extend_from_slice(hj);
        while raw.len() < weights_offset as usize {
            raw.push(0);
        }
        raw.extend_from_slice(&weights);
        let crc = crc32_ieee(&raw);
        raw.extend_from_slice(&crc.to_le_bytes());
        raw
    }

    #[test]
    fn test_hil_udp_v2_controller_roundtrip_and_tilt_estop() {
        let raw = make_synthetic_v2_swb_bytes(72, 16);
        let archive = SwbArchive::from_bytes(&raw).expect("synthetic v2 SWB parse");
        let ctrl = V2PolicyController::from_archive(archive).expect("V2PolicyController");
        let mut srv = HilUdpServer::start_with_v2_controller(ctrl, "127.0.0.1:0", None)
            .expect("v2 UDP server start");
        let mut cli = HilUdpClient::connect(srv.local_addr(), Duration::from_millis(1000))
            .expect("UDP client connect");

        let mut q17 = vec![std::f64::consts::FRAC_PI_2; 12];
        q17.extend_from_slice(&[0.0; 5]);
        let qd17 = vec![0.0f64; 17];

        // 1. Reset
        let (rep_rst, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::Reset,
                flags: hil_req_flags::BUS_OK,
                seq_id: 1,
                client_send_ns: 0,
                sim_timestamp_s: 0.0,
                dt_s: 0.02,
                proj_g_z: -1.0,
                obs: vec![],
                q_meas: q17.clone(),
                qd_meas: vec![],
            })
            .expect("v2 reset");
        assert_eq!(rep_rst.status_code, hil_status::OK);

        // 2. StepGuarded with n_obs=9 (gyro3 + proj_g3 + cmd3) and act_dim=17
        let obs9 = vec![0.0f32, 0.0, 0.0, 0.0, 0.0, -1.0, 0.18, 0.05, 0.0];
        let (rep_step, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::StepGuarded,
                flags: hil_req_flags::BUS_OK,
                seq_id: 0,
                client_send_ns: 0,
                sim_timestamp_s: 0.02,
                dt_s: 0.02,
                proj_g_z: -1.0,
                obs: obs9,
                q_meas: q17.clone(),
                qd_meas: qd17.clone(),
            })
            .expect("v2 step");
        assert_eq!(rep_step.status_code, hil_status::OK);
        assert_eq!(rep_step.q_target.len(), 17);
        assert_eq!(rep_step.safety_faults, safety_fault::NONE);
        assert!(rep_step.q_target.iter().all(|v| v.is_finite()));

        // 3. InferOnly with full flattened history (16 * 72 = 1152)
        let obs_hist = vec![0.0f32; 16 * 72];
        let (rep_inf, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::InferOnly,
                flags: hil_req_flags::BUS_OK,
                seq_id: 0,
                client_send_ns: 0,
                sim_timestamp_s: 0.04,
                dt_s: 0.02,
                proj_g_z: -1.0,
                obs: obs_hist,
                q_meas: vec![],
                qd_meas: vec![],
            })
            .expect("v2 infer only");
        assert_eq!(rep_inf.status_code, hil_status::OK);
        assert_eq!(rep_inf.q_target.len(), 17);

        // 4. Tilt fault injection via n_obs=6 proj_g_z = -0.1
        let (rep_tilt, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::StepGuarded,
                flags: hil_req_flags::BUS_OK,
                seq_id: 0,
                client_send_ns: 0,
                sim_timestamp_s: 0.06,
                dt_s: 0.02,
                proj_g_z: -0.1,
                obs: vec![0.0f32, 0.0, 0.0, 0.0, 0.0, -0.1],
                q_meas: q17,
                qd_meas: qd17,
            })
            .expect("v2 tilt step");
        assert_eq!(rep_tilt.status_code, hil_status::OK);
        assert_ne!(rep_tilt.safety_faults & safety_fault::TILT, 0);
        assert_ne!(rep_tilt.safety_flags & 2, 0);
        srv.stop();
    }

    #[test]
    fn test_hil_udp_reset_preserves_manual_estop() {
        let raw = make_synthetic_v2_swb_bytes(72, 16);
        let archive = SwbArchive::from_bytes(&raw).expect("synthetic v2 SWB parse");
        let ctrl = V2PolicyController::from_archive(archive).expect("V2PolicyController");
        let mut srv = HilUdpServer::start_with_v2_controller(ctrl, "127.0.0.1:0", None)
            .expect("v2 UDP server start");
        let mut cli = HilUdpClient::connect(srv.local_addr(), Duration::from_millis(1000))
            .expect("UDP client connect");

        let mut q17 = vec![std::f64::consts::FRAC_PI_2; 12];
        q17.extend_from_slice(&[0.0; 5]);
        let qd17 = vec![0.0f64; 17];

        // Reset carrying MANUAL_ESTOP (and even CLEAR_ESTOP simultaneously) must stay latched
        let (rep_rst, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::Reset,
                flags: hil_req_flags::BUS_OK
                    | hil_req_flags::CLEAR_ESTOP
                    | hil_req_flags::MANUAL_ESTOP,
                seq_id: 1,
                client_send_ns: 0,
                sim_timestamp_s: 0.0,
                dt_s: 0.02,
                proj_g_z: -1.0,
                obs: vec![],
                q_meas: q17.clone(),
                qd_meas: vec![],
            })
            .expect("reset with manual estop");
        assert_eq!(rep_rst.status_code, hil_status::OK);
        assert_ne!(rep_rst.safety_flags & 2, 0);
        assert_ne!(rep_rst.safety_faults & safety_fault::MANUAL_ESTOP, 0);

        // Healthy upright StepGuarded tick must remain E-stopped until explicit CLEAR_ESTOP
        let upright_obs6 = vec![0.0f32, 0.0, 0.0, 0.0, 0.0, -1.0];
        let (rep_step, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::StepGuarded,
                flags: hil_req_flags::BUS_OK,
                seq_id: 0,
                client_send_ns: 0,
                sim_timestamp_s: 0.02,
                dt_s: 0.02,
                proj_g_z: -1.0,
                obs: upright_obs6.clone(),
                q_meas: q17.clone(),
                qd_meas: qd17.clone(),
            })
            .expect("step while estopped");
        assert_eq!(rep_step.safety_flags & 1, 0);
        assert_ne!(rep_step.safety_flags & 2, 0);
        assert_eq!(rep_step.safety_faults, safety_fault::MANUAL_ESTOP);

        // Advance host clock past 20 ms so sim_timestamp_s=0.04 is not in the future relative to server receive clock
        thread::sleep(Duration::from_millis(25));

        // Explicit CLEAR_ESTOP permits normal actuation
        let (rep_clr, _) = cli
            .exchange(HilRequestPacket {
                kind: HilPacketKind::StepGuarded,
                flags: hil_req_flags::BUS_OK | hil_req_flags::CLEAR_ESTOP,
                seq_id: 0,
                client_send_ns: 0,
                sim_timestamp_s: 0.04,
                dt_s: 0.02,
                proj_g_z: -1.0,
                obs: upright_obs6,
                q_meas: q17,
                qd_meas: qd17,
            })
            .expect("step after clear estop");
        assert_eq!(rep_clr.safety_flags & 1, 1);
        assert_eq!(rep_clr.safety_flags & 2, 0);
        assert_eq!(rep_clr.safety_faults, safety_fault::NONE);
        srv.stop();
    }
}
