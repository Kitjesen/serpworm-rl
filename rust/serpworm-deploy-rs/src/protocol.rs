//! Hardware bus abstraction (`HardwareBus` trait), wire-ready binary serial/CAN packet codec
//! (`SerpWormPacket` with CRC16-CCITT), and deterministic `MockLoopbackBus`.

use crate::crc::crc16_ccitt;
use crate::safety::SensorReading;
use crate::swb::HardwareConfig;

pub const PACKET_SYNC_0: u8 = 0xAA;
pub const PACKET_SYNC_1: u8 = 0x55;
pub const PACKET_VERSION: u8 = 0x01;
pub const PACKET_HEADER_LEN: usize = 8; // sync(2) + ver(1) + type(1) + seq(2) + len(2)
pub const PACKET_CRC_LEN: usize = 2;
pub const MAX_PACKET_BYTES: usize = 256;

pub const MSG_ACTUATOR_TARGET: u8 = 0x01;
pub const MSG_SENSOR_FRAME: u8 = 0x02;
pub const MSG_ESTOP: u8 = 0x03;
pub const MSG_HEARTBEAT: u8 = 0x04;
pub const MSG_V2_SENSOR: u8 = 11;
pub const MSG_V2_COMMAND: u8 = 12;

pub const ACTUATOR_PAYLOAD_LEN: usize = 10 * 4 + 4 * 4 + 4; // 60 bytes
pub const SENSOR_PAYLOAD_LEN: usize = 10 * 4 + 4 * 4 + 3 * 4 + 3 * 4 + 8 + 1; // 89 bytes
pub const ESTOP_PAYLOAD_LEN: usize = 4 + 2; // 6 bytes
pub const HEARTBEAT_PAYLOAD_LEN: usize = 8 + 4 + 4; // 16 bytes
pub const V2_SENSOR_PAYLOAD_LEN: usize = 12 * 4 + 5 * 4 + 3 * 4 + 3 * 4 + 8 + 1; // 101 bytes
pub const V2_COMMAND_PAYLOAD_LEN: usize = 12 * 4 + 5 * 4 + 4 + 1 + 1; // 74 bytes

#[derive(Debug, Clone, PartialEq)]
pub enum ProtocolError {
    BufferTooSmall { needed: usize, actual: usize },
    BadSync(u8, u8),
    UnsupportedVersion(u8),
    UnknownMsgType(u8),
    InvalidPayloadLen { msg_type: u8, expected: usize, actual: usize },
    CrcMismatch { expected: u16, actual: u16 },
}

impl std::fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum PacketPayload {
    ActuatorTarget {
        servo_rad: [f32; 10],
        yaw_rad: [f32; 4],
        flags: u32,
    },
    SensorFrame {
        servo_rad: [f32; 10],
        yaw_rad: [f32; 4],
        gyro_rad_s: [f32; 3],
        proj_g: [f32; 3],
        timestamp_s: f64,
        bus_ok: bool,
    },
    EmergencyStop {
        fault_mask: u32,
        damping_mw: u16,
    },
    Heartbeat {
        timestamp_us: u64,
        status_flags: u32,
        cycle_count: u32,
    },
    V2Sensor {
        servo_rad: [f32; 12],
        yaw_rad: [f32; 5],
        gyro_rad_s: [f32; 3],
        proj_g: [f32; 3],
        timestamp_s: f64,
        bus_ok: bool,
    },
    V2Command {
        servo_rad: [f32; 12],
        yaw_rad: [f32; 5],
        safety_faults: u32,
        safety_mode: u8,
        estop_active: bool,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct SerpWormPacket {
    pub seq: u16,
    pub payload: PacketPayload,
}

impl SerpWormPacket {
    pub fn actuator_target(seq: u16, servo_rad: &[f64; 10], yaw_rad: &[f64; 4], flags: u32) -> Self {
        let mut s = [0.0f32; 10];
        let mut y = [0.0f32; 4];
        for i in 0..10 {
            s[i] = servo_rad[i] as f32;
        }
        for i in 0..4 {
            y[i] = yaw_rad[i] as f32;
        }
        Self {
            seq,
            payload: PacketPayload::ActuatorTarget {
                servo_rad: s,
                yaw_rad: y,
                flags,
            },
        }
    }

    pub fn sensor_frame(seq: u16, sensor: &SensorReading) -> Self {
        let mut s = [0.0f32; 10];
        let mut y = [0.0f32; 4];
        let mut g = [0.0f32; 3];
        let mut pg = [0.0f32; 3];
        for i in 0..10 {
            s[i] = sensor.servo_rad[i] as f32;
        }
        for i in 0..4 {
            y[i] = sensor.yaw_rad[i] as f32;
        }
        for i in 0..3 {
            g[i] = sensor.gyro_rad_s[i] as f32;
            pg[i] = sensor.proj_g[i] as f32;
        }
        Self {
            seq,
            payload: PacketPayload::SensorFrame {
                servo_rad: s,
                yaw_rad: y,
                gyro_rad_s: g,
                proj_g: pg,
                timestamp_s: sensor.timestamp_s,
                bus_ok: sensor.bus_ok,
            },
        }
    }

    pub fn emergency_stop(seq: u16, fault_mask: u32, damping_mw: u16) -> Self {
        Self {
            seq,
            payload: PacketPayload::EmergencyStop {
                fault_mask,
                damping_mw,
            },
        }
    }

    pub fn heartbeat(seq: u16, timestamp_us: u64, status_flags: u32, cycle_count: u32) -> Self {
        Self {
            seq,
            payload: PacketPayload::Heartbeat {
                timestamp_us,
                status_flags,
                cycle_count,
            },
        }
    }

    pub fn v2_sensor(
        seq: u16,
        servo_rad: &[f64; 12],
        yaw_rad: &[f64; 5],
        gyro_rad_s: &[f64; 3],
        proj_g: &[f64; 3],
        timestamp_s: f64,
        bus_ok: bool,
    ) -> Self {
        let mut s = [0.0f32; 12];
        let mut y = [0.0f32; 5];
        let mut g = [0.0f32; 3];
        let mut pg = [0.0f32; 3];
        for i in 0..12 {
            s[i] = servo_rad[i] as f32;
        }
        for i in 0..5 {
            y[i] = yaw_rad[i] as f32;
        }
        for i in 0..3 {
            g[i] = gyro_rad_s[i] as f32;
            pg[i] = proj_g[i] as f32;
        }
        Self {
            seq,
            payload: PacketPayload::V2Sensor {
                servo_rad: s,
                yaw_rad: y,
                gyro_rad_s: g,
                proj_g: pg,
                timestamp_s,
                bus_ok,
            },
        }
    }

    pub fn v2_command(
        seq: u16,
        servo_rad: &[f64; 12],
        yaw_rad: &[f64; 5],
        safety_faults: u32,
        safety_mode: u8,
        estop_active: bool,
    ) -> Self {
        let mut s = [0.0f32; 12];
        let mut y = [0.0f32; 5];
        for i in 0..12 {
            s[i] = servo_rad[i] as f32;
        }
        for i in 0..5 {
            y[i] = yaw_rad[i] as f32;
        }
        Self {
            seq,
            payload: PacketPayload::V2Command {
                servo_rad: s,
                yaw_rad: y,
                safety_faults,
                safety_mode,
                estop_active,
            },
        }
    }

    /// Zero-allocation wire encode into caller-provided buffer with CRC16-CCITT trailer.
    pub fn encode_into(&self, buf: &mut [u8]) -> Result<usize, ProtocolError> {
        let (msg_type, payload_len) = match &self.payload {
            PacketPayload::ActuatorTarget { .. } => (MSG_ACTUATOR_TARGET, ACTUATOR_PAYLOAD_LEN),
            PacketPayload::SensorFrame { .. } => (MSG_SENSOR_FRAME, SENSOR_PAYLOAD_LEN),
            PacketPayload::EmergencyStop { .. } => (MSG_ESTOP, ESTOP_PAYLOAD_LEN),
            PacketPayload::Heartbeat { .. } => (MSG_HEARTBEAT, HEARTBEAT_PAYLOAD_LEN),
            PacketPayload::V2Sensor { .. } => (MSG_V2_SENSOR, V2_SENSOR_PAYLOAD_LEN),
            PacketPayload::V2Command { .. } => (MSG_V2_COMMAND, V2_COMMAND_PAYLOAD_LEN),
        };
        let total_len = PACKET_HEADER_LEN + payload_len + PACKET_CRC_LEN;
        if buf.len() < total_len {
            return Err(ProtocolError::BufferTooSmall {
                needed: total_len,
                actual: buf.len(),
            });
        }
        buf[0] = PACKET_SYNC_0;
        buf[1] = PACKET_SYNC_1;
        buf[2] = PACKET_VERSION;
        buf[3] = msg_type;
        buf[4..6].copy_from_slice(&self.seq.to_le_bytes());
        buf[6..8].copy_from_slice(&(payload_len as u16).to_le_bytes());

        let mut pos = PACKET_HEADER_LEN;
        match &self.payload {
            PacketPayload::ActuatorTarget {
                servo_rad,
                yaw_rad,
                flags,
            } => {
                for &v in servo_rad {
                    buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                    pos += 4;
                }
                for &v in yaw_rad {
                    buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                    pos += 4;
                }
                buf[pos..pos + 4].copy_from_slice(&flags.to_le_bytes());
                pos += 4;
            }
            PacketPayload::SensorFrame {
                servo_rad,
                yaw_rad,
                gyro_rad_s,
                proj_g,
                timestamp_s,
                bus_ok,
            } => {
                for &v in servo_rad {
                    buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                    pos += 4;
                }
                for &v in yaw_rad {
                    buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                    pos += 4;
                }
                for &v in gyro_rad_s {
                    buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                    pos += 4;
                }
                for &v in proj_g {
                    buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                    pos += 4;
                }
                buf[pos..pos + 8].copy_from_slice(&timestamp_s.to_le_bytes());
                pos += 8;
                buf[pos] = if *bus_ok { 1 } else { 0 };
                pos += 1;
            }
            PacketPayload::EmergencyStop {
                fault_mask,
                damping_mw,
            } => {
                buf[pos..pos + 4].copy_from_slice(&fault_mask.to_le_bytes());
                pos += 4;
                buf[pos..pos + 2].copy_from_slice(&damping_mw.to_le_bytes());
                pos += 2;
            }
            PacketPayload::Heartbeat {
                timestamp_us,
                status_flags,
                cycle_count,
            } => {
                buf[pos..pos + 8].copy_from_slice(&timestamp_us.to_le_bytes());
                pos += 8;
                buf[pos..pos + 4].copy_from_slice(&status_flags.to_le_bytes());
                pos += 4;
                buf[pos..pos + 4].copy_from_slice(&cycle_count.to_le_bytes());
                pos += 4;
            }
            PacketPayload::V2Sensor {
                servo_rad,
                yaw_rad,
                gyro_rad_s,
                proj_g,
                timestamp_s,
                bus_ok,
            } => {
                for &v in servo_rad {
                    buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                    pos += 4;
                }
                for &v in yaw_rad {
                    buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                    pos += 4;
                }
                for &v in gyro_rad_s {
                    buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                    pos += 4;
                }
                for &v in proj_g {
                    buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                    pos += 4;
                }
                buf[pos..pos + 8].copy_from_slice(&timestamp_s.to_le_bytes());
                pos += 8;
                buf[pos] = if *bus_ok { 1 } else { 0 };
                pos += 1;
            }
            PacketPayload::V2Command {
                servo_rad,
                yaw_rad,
                safety_faults,
                safety_mode,
                estop_active,
            } => {
                for &v in servo_rad {
                    buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                    pos += 4;
                }
                for &v in yaw_rad {
                    buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                    pos += 4;
                }
                buf[pos..pos + 4].copy_from_slice(&safety_faults.to_le_bytes());
                pos += 4;
                buf[pos] = *safety_mode;
                pos += 1;
                buf[pos] = if *estop_active { 1 } else { 0 };
                pos += 1;
            }
        }
        debug_assert_eq!(pos, PACKET_HEADER_LEN + payload_len);
        let crc = crc16_ccitt(&buf[..pos]);
        buf[pos..pos + 2].copy_from_slice(&crc.to_le_bytes());
        Ok(total_len)
    }

    /// Decode and CRC16-verify a `SerpWormPacket`; returns `(packet, bytes_consumed)`.
    pub fn decode(buf: &[u8]) -> Result<(Self, usize), ProtocolError> {
        if buf.len() < PACKET_HEADER_LEN + PACKET_CRC_LEN {
            return Err(ProtocolError::BufferTooSmall {
                needed: PACKET_HEADER_LEN + PACKET_CRC_LEN,
                actual: buf.len(),
            });
        }
        if buf[0] != PACKET_SYNC_0 || buf[1] != PACKET_SYNC_1 {
            return Err(ProtocolError::BadSync(buf[0], buf[1]));
        }
        if buf[2] != PACKET_VERSION {
            return Err(ProtocolError::UnsupportedVersion(buf[2]));
        }
        let msg_type = buf[3];
        let seq = u16::from_le_bytes([buf[4], buf[5]]);
        let payload_len = u16::from_le_bytes([buf[6], buf[7]]) as usize;
        let expected_len = match msg_type {
            MSG_ACTUATOR_TARGET => ACTUATOR_PAYLOAD_LEN,
            MSG_SENSOR_FRAME => SENSOR_PAYLOAD_LEN,
            MSG_ESTOP => ESTOP_PAYLOAD_LEN,
            MSG_HEARTBEAT => HEARTBEAT_PAYLOAD_LEN,
            MSG_V2_SENSOR => V2_SENSOR_PAYLOAD_LEN,
            MSG_V2_COMMAND => V2_COMMAND_PAYLOAD_LEN,
            other => return Err(ProtocolError::UnknownMsgType(other)),
        };
        if payload_len != expected_len {
            return Err(ProtocolError::InvalidPayloadLen {
                msg_type,
                expected: expected_len,
                actual: payload_len,
            });
        }
        let total_len = PACKET_HEADER_LEN + payload_len + PACKET_CRC_LEN;
        if buf.len() < total_len {
            return Err(ProtocolError::BufferTooSmall {
                needed: total_len,
                actual: buf.len(),
            });
        }

        let crc_off = PACKET_HEADER_LEN + payload_len;
        let stored_crc = u16::from_le_bytes([buf[crc_off], buf[crc_off + 1]]);
        let computed_crc = crc16_ccitt(&buf[..crc_off]);
        if stored_crc != computed_crc {
            return Err(ProtocolError::CrcMismatch {
                expected: computed_crc,
                actual: stored_crc,
            });
        }

        let p = &buf[PACKET_HEADER_LEN..crc_off];
        let mut pos = 0usize;
        let read_f32 = |data: &[u8], off: &mut usize| -> f32 {
            let v = f32::from_le_bytes(data[*off..*off + 4].try_into().unwrap());
            *off += 4;
            v
        };
        let payload = match msg_type {
            MSG_ACTUATOR_TARGET => {
                if payload_len != ACTUATOR_PAYLOAD_LEN {
                    return Err(ProtocolError::InvalidPayloadLen {
                        msg_type,
                        expected: ACTUATOR_PAYLOAD_LEN,
                        actual: payload_len,
                    });
                }
                let mut servo_rad = [0.0f32; 10];
                let mut yaw_rad = [0.0f32; 4];
                for item in &mut servo_rad {
                    *item = read_f32(p, &mut pos);
                }
                for item in &mut yaw_rad {
                    *item = read_f32(p, &mut pos);
                }
                let flags = u32::from_le_bytes(p[pos..pos + 4].try_into().unwrap());
                PacketPayload::ActuatorTarget {
                    servo_rad,
                    yaw_rad,
                    flags,
                }
            }
            MSG_SENSOR_FRAME => {
                if payload_len != SENSOR_PAYLOAD_LEN {
                    return Err(ProtocolError::InvalidPayloadLen {
                        msg_type,
                        expected: SENSOR_PAYLOAD_LEN,
                        actual: payload_len,
                    });
                }
                let mut servo_rad = [0.0f32; 10];
                let mut yaw_rad = [0.0f32; 4];
                let mut gyro_rad_s = [0.0f32; 3];
                let mut proj_g = [0.0f32; 3];
                for item in &mut servo_rad {
                    *item = read_f32(p, &mut pos);
                }
                for item in &mut yaw_rad {
                    *item = read_f32(p, &mut pos);
                }
                for item in &mut gyro_rad_s {
                    *item = read_f32(p, &mut pos);
                }
                for item in &mut proj_g {
                    *item = read_f32(p, &mut pos);
                }
                let timestamp_s = f64::from_le_bytes(p[pos..pos + 8].try_into().unwrap());
                pos += 8;
                let bus_ok = p[pos] != 0;
                PacketPayload::SensorFrame {
                    servo_rad,
                    yaw_rad,
                    gyro_rad_s,
                    proj_g,
                    timestamp_s,
                    bus_ok,
                }
            }
            MSG_ESTOP => {
                if payload_len != ESTOP_PAYLOAD_LEN {
                    return Err(ProtocolError::InvalidPayloadLen {
                        msg_type,
                        expected: ESTOP_PAYLOAD_LEN,
                        actual: payload_len,
                    });
                }
                let fault_mask = u32::from_le_bytes(p[0..4].try_into().unwrap());
                let damping_mw = u16::from_le_bytes(p[4..6].try_into().unwrap());
                PacketPayload::EmergencyStop {
                    fault_mask,
                    damping_mw,
                }
            }
            MSG_HEARTBEAT => {
                if payload_len != HEARTBEAT_PAYLOAD_LEN {
                    return Err(ProtocolError::InvalidPayloadLen {
                        msg_type,
                        expected: HEARTBEAT_PAYLOAD_LEN,
                        actual: payload_len,
                    });
                }
                let timestamp_us = u64::from_le_bytes(p[0..8].try_into().unwrap());
                let status_flags = u32::from_le_bytes(p[8..12].try_into().unwrap());
                let cycle_count = u32::from_le_bytes(p[12..16].try_into().unwrap());
                PacketPayload::Heartbeat {
                    timestamp_us,
                    status_flags,
                    cycle_count,
                }
            }
            MSG_V2_SENSOR => {
                if payload_len != V2_SENSOR_PAYLOAD_LEN {
                    return Err(ProtocolError::InvalidPayloadLen {
                        msg_type,
                        expected: V2_SENSOR_PAYLOAD_LEN,
                        actual: payload_len,
                    });
                }
                let mut servo_rad = [0.0f32; 12];
                let mut yaw_rad = [0.0f32; 5];
                let mut gyro_rad_s = [0.0f32; 3];
                let mut proj_g = [0.0f32; 3];
                for item in &mut servo_rad {
                    *item = read_f32(p, &mut pos);
                }
                for item in &mut yaw_rad {
                    *item = read_f32(p, &mut pos);
                }
                for item in &mut gyro_rad_s {
                    *item = read_f32(p, &mut pos);
                }
                for item in &mut proj_g {
                    *item = read_f32(p, &mut pos);
                }
                let timestamp_s = f64::from_le_bytes(p[pos..pos + 8].try_into().unwrap());
                pos += 8;
                let bus_ok = p[pos] != 0;
                PacketPayload::V2Sensor {
                    servo_rad,
                    yaw_rad,
                    gyro_rad_s,
                    proj_g,
                    timestamp_s,
                    bus_ok,
                }
            }
            MSG_V2_COMMAND => {
                if payload_len != V2_COMMAND_PAYLOAD_LEN {
                    return Err(ProtocolError::InvalidPayloadLen {
                        msg_type,
                        expected: V2_COMMAND_PAYLOAD_LEN,
                        actual: payload_len,
                    });
                }
                let mut servo_rad = [0.0f32; 12];
                let mut yaw_rad = [0.0f32; 5];
                for item in &mut servo_rad {
                    *item = read_f32(p, &mut pos);
                }
                for item in &mut yaw_rad {
                    *item = read_f32(p, &mut pos);
                }
                let safety_faults = u32::from_le_bytes(p[pos..pos + 4].try_into().unwrap());
                pos += 4;
                let safety_mode = p[pos];
                let estop_active = p[pos + 1] != 0;
                PacketPayload::V2Command {
                    servo_rad,
                    yaw_rad,
                    safety_faults,
                    safety_mode,
                    estop_active,
                }
            }
            other => return Err(ProtocolError::UnknownMsgType(other)),
        };

        Ok((Self { seq, payload }, total_len))
    }
}

#[derive(Debug, Clone)]
pub enum BusError {
    Protocol(String),
    Io(String),
}

impl std::fmt::Display for BusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BusError::Protocol(s) => write!(f, "bus protocol error: {s}"),
            BusError::Io(s) => write!(f, "bus I/O error: {s}"),
        }
    }
}

/// Abstract onboard actuator/sensor bus interface (serial UART, CAN-FD, or HIL mock).
pub trait HardwareBus {
    fn read_sensors(&mut self) -> Result<SensorReading, BusError>;
    fn write_targets(&mut self, servo_rad: &[f64; 10], yaw_rad: &[f64; 4]) -> Result<(), BusError>;
    fn emergency_stop(&mut self) -> Result<(), BusError>;
}

/// Deterministic first-order servo/yaw HIL loopback bus that round-trips every TX command and
/// RX sensor reading through the real `SerpWormPacket` CRC16-CCITT binary wire codec.
#[derive(Debug, Clone)]
pub struct MockLoopbackBus {
    dt_s: f64,
    servo_tau_s: f64,
    yaw_tau_s: f64,
    servo_speed_limit: f64,
    yaw_speed_limit: f64,
    servo_min_rad: f64,
    servo_max_rad: f64,
    servo_neutral_rad: f64,
    yaw_hard_limit_rad: f64,

    servo_pos: [f64; 10],
    yaw_pos: [f64; 4],
    prev_yaw_pos: [f64; 4],
    t_s: f64,
    seq: u16,
    tx_buf: [u8; MAX_PACKET_BYTES],
    rx_buf: [u8; MAX_PACKET_BYTES],
    pub packets_tx: u64,
    pub packets_rx: u64,
    pub estop_count: u64,
    pub estop_active: bool,

    injected_tilt_rad: f64,
    injected_bus_timeout: bool,
    injected_yaw_override: Option<(usize, f64)>,
}

impl MockLoopbackBus {
    pub fn from_hardware(hw: &HardwareConfig, dt_s: f64) -> Self {
        let neutral = hw.servo_neutral_rad();
        Self {
            dt_s,
            servo_tau_s: hw.servo_filter_tau_s,
            yaw_tau_s: hw.yaw_filter_tau_s,
            servo_speed_limit: hw.servo_speed_limit_rad_s,
            yaw_speed_limit: hw.yaw_speed_limit_rad_s,
            servo_min_rad: hw.servo_min_rad(),
            servo_max_rad: hw.servo_max_rad(),
            servo_neutral_rad: neutral,
            yaw_hard_limit_rad: hw.yaw_hard_limit_rad(),
            servo_pos: [neutral; 10],
            yaw_pos: [0.0; 4],
            prev_yaw_pos: [0.0; 4],
            t_s: 0.0,
            seq: 0,
            tx_buf: [0u8; MAX_PACKET_BYTES],
            rx_buf: [0u8; MAX_PACKET_BYTES],
            packets_tx: 0,
            packets_rx: 0,
            estop_count: 0,
            estop_active: false,
            injected_tilt_rad: 0.0,
            injected_bus_timeout: false,
            injected_yaw_override: None,
        }
    }

    pub fn inject_tilt_deg(&mut self, deg: f64) {
        self.injected_tilt_rad = deg.to_radians();
    }

    pub fn inject_bus_timeout(&mut self, active: bool) {
        self.injected_bus_timeout = active;
    }

    pub fn inject_yaw_override(&mut self, idx: usize, angle_rad: f64) {
        self.injected_yaw_override = Some((idx.min(3), angle_rad));
    }

    pub fn clear_faults(&mut self) {
        self.injected_tilt_rad = 0.0;
        self.injected_bus_timeout = false;
        self.injected_yaw_override = None;
    }

    pub fn reset(&mut self) {
        self.servo_pos = [self.servo_neutral_rad; 10];
        self.yaw_pos = [0.0; 4];
        self.prev_yaw_pos = [0.0; 4];
        self.t_s = 0.0;
        self.estop_active = false;
        self.estop_count = 0;
        self.clear_faults();
    }

    fn step_plant(&mut self, target_servo: &[f32; 10], target_yaw: &[f32; 4]) {
        self.prev_yaw_pos = self.yaw_pos;
        let dt = self.dt_s;
        let s_alpha = 1.0 - (-dt / self.servo_tau_s.max(1e-4)).exp();
        let y_alpha = 1.0 - (-dt / self.yaw_tau_s.max(1e-4)).exp();
        let s_max_step = self.servo_speed_limit * dt;
        let y_max_step = self.yaw_speed_limit * dt;
        for i in 0..10 {
            let ds = (s_alpha * (target_servo[i] as f64 - self.servo_pos[i]))
                .clamp(-s_max_step, s_max_step);
            self.servo_pos[i] = (self.servo_pos[i] + ds).clamp(self.servo_min_rad, self.servo_max_rad);
        }
        let y_lim = self.yaw_hard_limit_rad * 1.2;
        for i in 0..4 {
            let dy =
                (y_alpha * (target_yaw[i] as f64 - self.yaw_pos[i])).clamp(-y_max_step, y_max_step);
            self.yaw_pos[i] = (self.yaw_pos[i] + dy).clamp(-y_lim, y_lim);
        }
        self.t_s += dt;
    }
}

impl HardwareBus for MockLoopbackBus {
    fn write_targets(&mut self, servo_rad: &[f64; 10], yaw_rad: &[f64; 4]) -> Result<(), BusError> {
        let pkt = SerpWormPacket::actuator_target(self.seq, servo_rad, yaw_rad, 0);
        self.seq = self.seq.wrapping_add(1);
        let n = pkt
            .encode_into(&mut self.tx_buf)
            .map_err(|e| BusError::Protocol(e.to_string()))?;
        let (decoded, consumed) = SerpWormPacket::decode(&self.tx_buf[..n])
            .map_err(|e| BusError::Protocol(e.to_string()))?;
        debug_assert_eq!(n, consumed);
        self.packets_tx += 1;

        match decoded.payload {
            PacketPayload::ActuatorTarget {
                servo_rad: s,
                yaw_rad: y,
                ..
            } => {
                if !self.estop_active {
                    self.step_plant(&s, &y);
                } else {
                    self.t_s += self.dt_s;
                }
                Ok(())
            }
            _ => Err(BusError::Protocol("unexpected loopback packet type".to_string())),
        }
    }

    fn read_sensors(&mut self) -> Result<SensorReading, BusError> {
        let dt = self.dt_s.max(1e-4);
        let mut yaw_vel = [0.0f64; 4];
        for i in 0..4 {
            yaw_vel[i] = (self.yaw_pos[i] - self.prev_yaw_pos[i]) / dt;
        }
        let wz = 0.25 * (yaw_vel[1] + yaw_vel[2]);
        let wx = 0.02 * (2.0 * std::f64::consts::PI * 0.8 * self.t_s).sin();
        let wy = 0.02 * (2.0 * std::f64::consts::PI * 0.8 * self.t_s).cos();
        let proj_g = [
            0.0,
            -self.injected_tilt_rad.sin(),
            -self.injected_tilt_rad.cos(),
        ];
        let mut yaw_meas = self.yaw_pos;
        if let Some((idx, val)) = self.injected_yaw_override {
            yaw_meas[idx] = val;
        }
        let raw_reading = SensorReading {
            servo_rad: self.servo_pos,
            yaw_rad: yaw_meas,
            gyro_rad_s: [wx, wy, wz],
            proj_g,
            timestamp_s: self.t_s,
            bus_ok: !self.injected_bus_timeout,
        };

        // Round-trip through real binary wire codec + CRC16 verification
        let pkt = SerpWormPacket::sensor_frame(self.seq, &raw_reading);
        self.seq = self.seq.wrapping_add(1);
        let n = pkt
            .encode_into(&mut self.rx_buf)
            .map_err(|e| BusError::Protocol(e.to_string()))?;
        let (decoded, _) = SerpWormPacket::decode(&self.rx_buf[..n])
            .map_err(|e| BusError::Protocol(e.to_string()))?;
        self.packets_rx += 1;

        match decoded.payload {
            PacketPayload::SensorFrame {
                servo_rad,
                yaw_rad,
                gyro_rad_s,
                proj_g,
                timestamp_s,
                bus_ok,
            } => {
                let mut s = [0.0f64; 10];
                let mut y = [0.0f64; 4];
                let mut g = [0.0f64; 3];
                let mut pg = [0.0f64; 3];
                for i in 0..10 {
                    s[i] = servo_rad[i] as f64;
                }
                for i in 0..4 {
                    y[i] = yaw_rad[i] as f64;
                }
                for i in 0..3 {
                    g[i] = gyro_rad_s[i] as f64;
                    pg[i] = proj_g[i] as f64;
                }
                Ok(SensorReading {
                    servo_rad: s,
                    yaw_rad: y,
                    gyro_rad_s: g,
                    proj_g: pg,
                    timestamp_s,
                    bus_ok,
                })
            }
            _ => Err(BusError::Protocol("unexpected sensor packet type".to_string())),
        }
    }

    fn emergency_stop(&mut self) -> Result<(), BusError> {
        let pkt = SerpWormPacket::emergency_stop(self.seq, 0xFFFF, 600);
        self.seq = self.seq.wrapping_add(1);
        let n = pkt
            .encode_into(&mut self.tx_buf)
            .map_err(|e| BusError::Protocol(e.to_string()))?;
        let _ = SerpWormPacket::decode(&self.tx_buf[..n])
            .map_err(|e| BusError::Protocol(e.to_string()))?;
        self.packets_tx += 1;
        self.estop_active = true;
        self.estop_count += 1;
        self.t_s += self.dt_s;
        Ok(())
    }
}
