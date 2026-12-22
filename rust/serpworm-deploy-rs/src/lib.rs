//! `serpworm-deploy-rs`: Zero-dependency pure-Rust onboard deployment runtime for SerpWorm policies.
//!
//! Supports `ProprioceptiveEstimatorActorCritic` (`EstNet`, 51D/55D/65D/69D),
//! `ProprioWorldModelActorCritic` (`FlexWM` v9.0/v9.1 with `K_plan` anticipation & 4-Expert Soft-MoE),
//! and `TemporalActorCritic` (`v3`/`v5`), with bit-compatible FP32 SIMD kernels, exact `SafetyGuard`,
//! CRC16-CCITT binary serial/CAN wire codec, `HardwareBus` abstraction, and C-ABI (`cdylib`).

#![allow(clippy::needless_range_loop)]

pub mod crc;
pub mod ffi;
pub mod hil_udp;
pub mod json;
pub mod kernels;
pub mod model;
pub mod path_tracker;
pub mod protocol;
pub mod runtime;
pub mod safety;
pub mod swb;
pub mod v2_controller;

pub use hil_udp::{
    decode_hil_reply, encode_hil_request, hil_req_flags, hil_status, HilPacketKind,
    HilReplyPacket, HilRequestPacket, HilServerStats, HilUdpClient, HilUdpServer, HIL_MAGIC,
    HIL_VERSION,
};
pub use kernels::{has_avx2_fma, simd_backend_name};
pub use model::{InferOutput, InferenceWorkspace, MlpActorModel, MlpWorkspace, PolicyModel};
pub use path_tracker::{
    make_circle_path, make_figure8_path, make_scurve_path, make_straight_path, make_uturn_path,
    make_z_path, path_from_waypoints, path_from_waypoints_rounded, robot_pose_2d_12,
    robot_pose_2d_12_ex, round_polyline_corners, wrap_pi, PathDiag, PathTracker,
    PathTrackerConfig, PresetPath,
};
pub use protocol::{
    BusError, HardwareBus, MockLoopbackBus, PacketPayload, ProtocolError, SerpWormPacket,
    MAX_PACKET_BYTES,
};
pub use runtime::{
    BenchStats, CycleOutput, MlpRuntime, MlpStepOutput, PolicyStepOutput, SerpWormRuntime,
    ServoTickOutput,
};
pub use safety::{
    safety_fault, GenericSafetyConfig, GenericSafetyGuard, GenericSafetyStatus, SafetyConfig,
    SafetyGuard, SafetyMode, SafetyStatus, SensorReading, TimeoutMode, V2SafetyConfig,
    V2SafetyGuard, V2SafetyStatus, V2SensorReading, MAX_MLP_ACT_DIM, MAX_MLP_OBS_DIM,
};
pub use swb::{
    ActionMode, HardwareConfig, MlpActivation, MlpMetadata, ModelType, SwbArchive, SwbMetadata,
    TendonPairing,
};
pub use v2_controller::{compute_actual_yaws_12, quat_xyzw_to_mat3, V2PolicyController};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crc::crc32_ieee;
    use crate::kernels::{
        causal_conv1d_panel8_silu, causal_left_pad, causal_out_len, gru_cell_panel8,
        layer_norm_affine_inplace, linear_panel8, pack_conv1d_panel8, pack_linear_panel8, pad8,
        sigmoid_f32, silu_f32,
    };

    #[test]
    fn test_kernels_linear_layernorm_conv_gru() {
        // Linear panel8 GEMV vs naive reference
        let w: Vec<f32> = (0..13 * 19).map(|i| ((i as f32) * 0.17).sin() * 0.3).collect();
        let mut b: Vec<f32> = (0..13).map(|i| (i as f32) * 0.05 - 0.2).collect();
        let x: Vec<f32> = (0..19).map(|i| ((i as f32) * 0.29).cos()).collect();
        let (w_panel, _) = pack_linear_panel8(&w, 13, 19);
        let mut b_pad = b.clone();
        b_pad.resize(pad8(13), 0.0);
        let mut y = vec![0.0f32; 13];
        linear_panel8(&w_panel, &b_pad, &x, 13, 19, &mut y);
        for r in 0..13 {
            let mut ref_v = b[r];
            for c in 0..19 {
                ref_v += w[r * 19 + c] * x[c];
            }
            assert!((y[r] - ref_v).abs() < 1e-5, "row {r}: {} vs {ref_v}", y[r]);
        }
        b.clear();

        // LayerNorm affine
        let mut ln_x = vec![1.0f32, 2.0, 3.0, 4.0];
        layer_norm_affine_inplace(&mut ln_x, &[1.0; 4], &[0.0; 4]);
        let mean: f32 = ln_x.iter().sum::<f32>() / 4.0;
        let var: f32 = ln_x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-6);
        assert!((var - 1.0).abs() < 1e-4);

        // Causal Conv1d right-aligned vs standard left-pad
        assert_eq!(causal_left_pad(16, 3, 2, false), 2);
        assert_eq!(causal_left_pad(16, 3, 2, true), 1);
        assert_eq!(causal_left_pad(16, 5, 2, true), 3);
        assert_eq!(causal_out_len(16, 3, 2, false), 8);
        assert_eq!(causal_out_len(16, 3, 2, true), 8);
        assert_eq!(causal_out_len(16, 5, 2, true), 8);

        // Conv1d numerical check against naive triple loop (both t_out=4 and non-multiple channels)
        let (t_in, c_in, c_out, k, s) = (8, 5, 11, 3, 2);
        let x_tm: Vec<f32> = (0..t_in * c_in).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let w_pt: Vec<f32> = (0..c_out * c_in * k).map(|i| ((i as f32) * 0.23).sin() * 0.4).collect();
        let bias: Vec<f32> = (0..c_out).map(|i| (i as f32) * 0.03).collect();
        let mut bias_pad = bias.clone();
        bias_pad.resize(pad8(c_out), 0.0);
        let (w_panel_c, _) = pack_conv1d_panel8(&w_pt, c_out, c_in, k);
        let t_out = causal_out_len(t_in, k, s, true);
        let mut scratch = vec![0.0f32; t_out * k * c_in];
        let mut out_cm = vec![0.0f32; c_out * t_out];
        causal_conv1d_panel8_silu(
            &x_tm,
            t_in,
            c_in,
            &w_panel_c,
            &bias_pad,
            c_out,
            k,
            s,
            true,
            true,
            &mut scratch,
            &mut out_cm,
        );
        let lp = causal_left_pad(t_in, k, s, true);
        for co in 0..c_out {
            for to in 0..t_out {
                let mut acc = bias[co];
                for ci in 0..c_in {
                    for ki in 0..k {
                        let p = to * s + ki;
                        let xv = if p < lp { 0.0 } else { x_tm[(p - lp) * c_in + ci] };
                        acc += w_pt[(co * c_in + ci) * k + ki] * xv;
                    }
                }
                let expected = silu_f32(acc);
                let got = out_cm[co * t_out + to];
                assert!((got - expected).abs() < 1e-5, "conv ({co},{to}): {got} vs {expected}");
            }
        }

        // GRUCell single step check
        let (in_d, hid_d) = (4, 3);
        let gx = [0.2f32, -0.3, 0.5, 0.1];
        let gh = [0.1f32, -0.2, 0.4];
        let w_ih: Vec<f32> = (0..3 * hid_d * in_d).map(|i| ((i as f32) * 0.19).sin() * 0.3).collect();
        let mut b_ih: Vec<f32> = (0..3 * hid_d).map(|i| (i as f32) * 0.02).collect();
        let w_hh: Vec<f32> = (0..3 * hid_d * hid_d).map(|i| ((i as f32) * 0.31).cos() * 0.3).collect();
        let mut b_hh: Vec<f32> = (0..3 * hid_d).map(|i| -(i as f32) * 0.01).collect();
        let (w_ih_p, _) = pack_linear_panel8(&w_ih, 3 * hid_d, in_d);
        let (w_hh_p, _) = pack_linear_panel8(&w_hh, 3 * hid_d, hid_d);
        b_ih.resize(pad8(3 * hid_d), 0.0);
        b_hh.resize(pad8(3 * hid_d), 0.0);
        let mut gi_s = vec![0.0f32; 3 * hid_d];
        let mut gh_s = vec![0.0f32; 3 * hid_d];
        let mut h_next = vec![0.0f32; hid_d];
        gru_cell_panel8(&gx, &gh, &w_ih_p, &b_ih, &w_hh_p, &b_hh, in_d, hid_d, &mut gi_s, &mut gh_s, &mut h_next);
        for i in 0..hid_d {
            let r = sigmoid_f32(gi_s[i] + gh_s[i]);
            let z = sigmoid_f32(gi_s[hid_d + i] + gh_s[hid_d + i]);
            let n = (gi_s[2 * hid_d + i] + r * gh_s[2 * hid_d + i]).tanh();
            let expected = (1.0 - z) * n + z * gh[i];
            assert!((h_next[i] - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn test_wire_protocol_roundtrip_and_crc_tamper() {
        let mut buf = [0u8; MAX_PACKET_BYTES];
        let sensor = SensorReading {
            servo_rad: [1.5; 10],
            yaw_rad: [0.1, -0.2, 0.05, -0.05],
            gyro_rad_s: [0.01, -0.02, 0.15],
            proj_g: [0.0, 0.0, -1.0],
            timestamp_s: 12.34,
            bus_ok: true,
        };
        let pkt = SerpWormPacket::sensor_frame(42, &sensor);
        let n = pkt.encode_into(&mut buf).unwrap();
        let (decoded, consumed) = SerpWormPacket::decode(&buf[..n]).unwrap();
        assert_eq!(n, consumed);
        assert_eq!(decoded, pkt);

        // Corrupt 1 bit in payload -> CRC16 must reject
        buf[12] ^= 0x04;
        assert!(matches!(
            SerpWormPacket::decode(&buf[..n]),
            Err(ProtocolError::CrcMismatch { .. })
        ));

        // Round-trip all remaining wire packet types (ActuatorTarget, EmergencyStop, Heartbeat)
        let p_act = SerpWormPacket::actuator_target(7, &[1.2; 10], &[0.1, -0.1, 0.2, -0.2], 0x03);
        let n_act = p_act.encode_into(&mut buf).unwrap();
        assert_eq!(SerpWormPacket::decode(&buf[..n_act]).unwrap(), (p_act, n_act));

        let p_es = SerpWormPacket::emergency_stop(8, safety_fault::TILT, 600);
        let n_es = p_es.encode_into(&mut buf).unwrap();
        assert_eq!(SerpWormPacket::decode(&buf[..n_es]).unwrap(), (p_es, n_es));

        let p_hb = SerpWormPacket::heartbeat(9, 1_234_567, 0, 100);
        let n_hb = p_hb.encode_into(&mut buf).unwrap();
        assert_eq!(SerpWormPacket::decode(&buf[..n_hb]).unwrap(), (p_hb, n_hb));
    }

    #[test]
    fn test_safety_guard_fault_triggers() {
        let mut sg = SafetyGuard::new(SafetyConfig {
            timeout_mode: TimeoutMode::HoldLastSafe,
            risk_damping_enabled: true,
            risk_damping_threshold: 0.60,
            risk_damping_min_scale: 0.40,
            ..SafetyConfig::default()
        });
        let s0 = SensorReading::default();
        sg.reset(None, None, Some(0.0));

        // 1. Normal tick with out-of-range command -> clamped, still ok
        let (_, _, st) = sg.filter_targets(&[10.0; 10], &[0.0; 4], &s0, 0.02, Some(0.02), None);
        assert!(st.ok);
        assert_ne!(st.faults & safety_fault::COMMAND_CLAMPED, 0);

        // 2. Bus timeout within hard_timeout -> hold_last_safe
        let mut s_to = s0;
        s_to.timestamp_s = 0.0;
        let (_, _, st_to) = sg.filter_targets(&[1.5; 10], &[0.0; 4], &s_to, 0.02, Some(0.12), None);
        assert!(!st_to.ok);
        assert!(!st_to.estop_active);
        assert_eq!(st_to.mode, SafetyMode::HoldLastSafe);
        assert_ne!(st_to.faults & safety_fault::BUS_TIMEOUT, 0);

        // 3. Tilt E-stop latches
        let mut s_tilt = s0;
        s_tilt.timestamp_s = 0.14;
        s_tilt.proj_g = [0.0, -0.866, -0.5]; // 60 deg tilt -> upright_cos = 0.5 < 0.7
        let (_, _, st_tilt) = sg.filter_targets(&[1.5; 10], &[0.0; 4], &s_tilt, 0.02, Some(0.14), None);
        assert!(st_tilt.estop_active);
        assert_ne!(st_tilt.faults & safety_fault::TILT, 0);
        assert_eq!(st_tilt.mode, SafetyMode::SoftNeutralRamp);

        // 4. Risk damping multiplier exact check
        assert!((sg.compute_risk_scale(Some(&[0.2, 0.1, 0.3])) - 1.0).abs() < 1e-12);
        let expected = 1.0 - ((0.9 - 0.6) / 0.4) * 0.6;
        assert!((sg.compute_risk_scale(Some(&[0.9, 0.1, 0.3])) - expected).abs() < 1e-12);
    }

    #[test]
    fn test_swb_crc_rejection() {
        let mut fake = Vec::new();
        fake.extend_from_slice(b"SWB1");
        fake.extend_from_slice(&1u32.to_le_bytes());
        fake.extend_from_slice(&0u32.to_le_bytes());
        let hdr = b"{}";
        fake.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
        fake.extend_from_slice(&64u64.to_le_bytes());
        fake.extend_from_slice(&0u64.to_le_bytes());
        fake.extend_from_slice(hdr);
        fake.resize(64, 0);
        let crc = crc32_ieee(&fake);
        fake.extend_from_slice(&(crc ^ 0x1).to_le_bytes());
        let err = SwbArchive::from_bytes(&fake).unwrap_err();
        assert!(err.contains("CRC32 mismatch"), "unexpected err: {err}");
    }

    #[test]
    fn test_malformed_swb_dimension_and_overflow_rejection() {
        let build_swb_with_json = |json_str: &str, weights_len: usize| -> Vec<u8> {
            let hdr = json_str.as_bytes();
            let w_off = ((32 + hdr.len() + 63) & !63) as u64;
            let mut buf = Vec::new();
            buf.extend_from_slice(b"SWB1");
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
            buf.extend_from_slice(&w_off.to_le_bytes());
            buf.extend_from_slice(&(weights_len as u64).to_le_bytes());
            buf.extend_from_slice(hdr);
            buf.resize(w_off as usize + weights_len, 0);
            let crc = crc32_ieee(&buf);
            buf.extend_from_slice(&crc.to_le_bytes());
            buf
        };

        let base_tail = r#""include_q_err":false,"tendon_pairing":"independent_10d","action_mode":"delta","delta_step_scale":0.5,"obs_clip":10.0,"policy_dt_s":0.1,"sensor_dt_s":0.02,"vx_max_mm_s":175.0,"wz_max_rad_s":0.26,"vx_scale_floor":0.05,"dq_ema_alpha":0.35,"frame_flip":[-1.0,-1.0,1.0],"hardware":{"servo_min_deg":0,"servo_max_deg":180,"servo_neutral_deg":90,"servo_filter_tau_s":0.06,"servo_slew_rad_s":8.2,"yaw_action_limit_deg":29,"yaw_hard_limit_deg":34,"yaw_filter_tau_s":0.06,"yaw_slew_rad_s":4.5,"min_upright_cos":0.7},"safety":{"yaw_hard_limit_deg":34,"servo_min_deg":0,"servo_max_deg":180,"servo_neutral_deg":90,"min_upright_cos":0.7,"bus_timeout_s":0.08,"hard_timeout_s":0.25,"timeout_mode":"soft_neutral_ramp","neutral_ramp_rate_rad_s":1.5,"estop_on_joint_limit":true,"estop_on_tilt":true},"arch":{}"#;

        // 1. history_len == 0 rejected cleanly
        let j1 = format!(
            r#"{{"model_type":"autonomous_est","source_schema":"t","frame_size":51,"history_len":0,"action_size":14,"est_size":7,"mean_bound":4.0,{base_tail},"tensors":[]}}"#
        );
        let a1 = SwbArchive::from_bytes(&build_swb_with_json(&j1, 0)).unwrap();
        assert!(PolicyModel::from_swb(&a1).unwrap_err().contains("history_len"));

        // 2. action_size > MAX_ACTION_DIM rejected cleanly
        let j2 = format!(
            r#"{{"model_type":"autonomous_est","source_schema":"t","frame_size":51,"history_len":8,"action_size":99,"est_size":7,"mean_bound":4.0,{base_tail},"tensors":[]}}"#
        );
        let a2 = SwbArchive::from_bytes(&build_swb_with_json(&j2, 0)).unwrap();
        assert!(PolicyModel::from_swb(&a2).unwrap_err().contains("action_size"));

        // 3. mean_bound <= 0.0 rejected cleanly
        let j3 = format!(
            r#"{{"model_type":"autonomous_est","source_schema":"t","frame_size":51,"history_len":8,"action_size":14,"est_size":7,"mean_bound":0.0,{base_tail},"tensors":[]}}"#
        );
        let a3 = SwbArchive::from_bytes(&build_swb_with_json(&j3, 0)).unwrap();
        assert!(PolicyModel::from_swb(&a3).unwrap_err().contains("mean_bound"));

        // 4. Tensor offset + byte_len out of bounds / huge offset rejected cleanly without panic
        let j4 = format!(
            r#"{{"model_type":"autonomous_est","source_schema":"t","frame_size":51,"history_len":8,"action_size":14,"est_size":7,"mean_bound":4.0,{base_tail},"tensors":[{{"name":"x","shape":[4],"offset":9007199254740988,"numel":4}}]}}"#
        );
        let err4 = SwbArchive::from_bytes(&build_swb_with_json(&j4, 16)).unwrap_err();
        assert!(err4.contains("out of bounds") || err4.contains("overflow"), "unexpected err4: {err4}");
    }

    #[test]
    fn test_generic_safety_guard_and_pd_clamp() {
        let mut cfg = GenericSafetyConfig::default_for_dof(4);
        cfg.q_default[..4].copy_from_slice(&[0.0, 0.8, -1.5, 0.0]);
        cfg.q_min[..4].copy_from_slice(&[-1.0, -1.5, -2.7, -1.0]);
        cfg.q_max[..4].copy_from_slice(&[1.0, 3.0, -0.8, 1.0]);
        cfg.kp[..4].copy_from_slice(&[25.0, 25.0, 25.0, 25.0]);
        cfg.kd[..4].copy_from_slice(&[0.5, 0.5, 0.5, 0.5]);
        cfg.tau_max[..4].copy_from_slice(&[20.0, 20.0, 20.0, 20.0]);
        cfg.omega_max[..4].copy_from_slice(&[10.0, 10.0, 10.0, 10.0]);
        cfg.timeout_mode = TimeoutMode::HoldLastSafe;
        cfg.bus_timeout_s = 0.08;
        cfg.hard_timeout_s = 0.20;
        cfg.min_upright_cos = 0.5;

        let mut guard = GenericSafetyGuard::new(cfg);
        guard.reset(Some(&[0.0, 0.8, -1.5, 0.0]), Some(0.0));
        let mut qt = [0.0f64; 4];
        let mut tau = [0.0f64; 4];

        // 1. Nominal + speed-derated PD torque check
        let st = guard.filter_and_compute_pd(
            &[0.5, 1.0, -1.2, 0.0],
            &[0.0, 0.8, -1.5, 0.0],
            &[5.0, 0.0, 0.0, 0.0],
            -1.0,
            0.02,
            0.02,
            Some(0.02),
            true,
            false,
            &mut qt,
            &mut tau,
        );
        assert!(st.ok);
        // dof 0: tau_pd = 25*(0.5) - 0.5*5 = 10.0; tcap = 20*(1 - 5/10) = 10.0 -> 10.0
        assert!((tau[0] - 10.0).abs() < 1e-6);

        // 2. Timeout within hard_timeout -> HoldLastSafe
        let st_to = guard.filter_and_compute_pd(
            &[0.9, 1.2, -1.1, 0.2],
            &[0.0, 0.8, -1.5, 0.0],
            &[0.0; 4],
            -1.0,
            0.02,
            0.02,
            Some(0.14),
            true,
            false,
            &mut qt,
            &mut tau,
        );
        assert!(!st_to.ok);
        assert!(!st_to.estop_active);
        assert_eq!(st_to.mode, SafetyMode::HoldLastSafe);
        assert_ne!(st_to.faults & safety_fault::BUS_TIMEOUT, 0);
        assert!((qt[0] - 0.5).abs() < 1e-9);

        // 3. Tilt E-stop latches
        let st_tilt = guard.filter_and_compute_pd(
            &[0.0, 0.8, -1.5, 0.0],
            &[0.0, 0.8, -1.5, 0.0],
            &[0.0; 4],
            -0.3, // upright_cos = 0.3 < 0.5
            0.16,
            0.02,
            Some(0.16),
            true,
            false,
            &mut qt,
            &mut tau,
        );
        assert!(st_tilt.estop_active);
        assert_ne!(st_tilt.faults & safety_fault::TILT, 0);
        assert_eq!(st_tilt.mode, SafetyMode::SoftNeutralRamp);

        // 4. Clear, then joint limit fault
        guard.clear_estop();
        let st_jl = guard.filter_and_compute_pd(
            &[0.0, 0.8, -1.5, 0.0],
            &[1.25, 0.8, -1.5, 0.0], // exceeds q_max[0] = 1.0
            &[0.0; 4],
            -1.0,
            0.18,
            0.02,
            Some(0.18),
            true,
            false,
            &mut qt,
            &mut tau,
        );
        assert!(st_jl.estop_active);
        assert_ne!(st_jl.faults & safety_fault::JOINT_LIMIT, 0);
        assert!((st_jl.max_joint_excess_rad - 0.25).abs() < 1e-9);

        // 5. Clear, then non-finite trap zeroes torque safely
        guard.clear_estop();
        let st_nf = guard.filter_and_compute_pd(
            &[0.0, 0.8, -1.5, 0.0],
            &[f64::NAN, 0.8, -1.5, 0.0],
            &[0.0; 4],
            -1.0,
            0.20,
            0.02,
            Some(0.20),
            true,
            false,
            &mut qt,
            &mut tau,
        );
        assert!(st_nf.estop_active);
        assert_ne!(st_nf.faults & safety_fault::NONFINITE, 0);
        assert!(tau.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_mlp_actor_swb_roundtrip_and_numeric_ref() {
        // Build a synthetic 2-layer MLP SWB1 in memory (obs=6 -> hidden=10 -> act=3, ELU + norm)
        let obs_dim = 6usize;
        let hid_dim = 10usize;
        let act_dim = 3usize;
        let obs_mean: Vec<f32> = (0..obs_dim).map(|i| (i as f32) * 0.1 - 0.2).collect();
        let obs_inv_std: Vec<f32> = (0..obs_dim).map(|i| 0.8 + (i as f32) * 0.15).collect();
        let w0: Vec<f32> = (0..hid_dim * obs_dim)
            .map(|i| ((i as f32) * 0.21).sin() * 0.4)
            .collect();
        let b0: Vec<f32> = (0..hid_dim).map(|i| (i as f32) * 0.05 - 0.25).collect();
        let w1: Vec<f32> = (0..act_dim * hid_dim)
            .map(|i| ((i as f32) * 0.37).cos() * 0.3)
            .collect();
        let b1: Vec<f32> = vec![0.1, -0.2, 0.05];

        let mut blob: Vec<u8> = Vec::new();
        let mut manifest_entries: Vec<String> = Vec::new();
        let mut push_tensor = |name: &str, shape: &[usize], data: &[f32]| {
            while !blob.len().is_multiple_of(16) {
                blob.push(0);
            }
            let off = blob.len();
            for &v in data {
                blob.extend_from_slice(&v.to_le_bytes());
            }
            let shape_s = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            manifest_entries.push(format!(
                r#"{{"name":"{name}","shape":[{shape_s}],"offset":{off},"numel":{}}}"#,
                data.len()
            ));
        };
        push_tensor("obs_mean", &[obs_dim], &obs_mean);
        push_tensor("obs_inv_std", &[obs_dim], &obs_inv_std);
        push_tensor("mlp.0.weight", &[hid_dim, obs_dim], &w0);
        push_tensor("mlp.0.bias", &[hid_dim], &b0);
        push_tensor("mlp.1.weight", &[act_dim, hid_dim], &w1);
        push_tensor("mlp.1.bias", &[act_dim], &b1);

        let hdr_json = format!(
            r#"{{"format":"serpworm_swb_v1","model_type":"mlp_actor","robot_name":"unit_test_bot","obs_dim":{obs_dim},"act_dim":{act_dim},"obs_clip":10.0,"policy_dt_s":0.02,"sensor_dt_s":0.005,"arch":{{"arch":"mlp_actor","activation":"elu","elu_alpha":1.0,"layer_dims":[{hid_dim},{act_dim}],"normalize_obs":true,"output_tanh":false,"action_clip":5.0,"action_scale":0.3,"q_default":[0.1,0.2,-0.3]}},"tensors":[{}]}}"#,
            manifest_entries.join(",")
        );
        let hdr_bytes = hdr_json.as_bytes();
        let w_off = ((32 + hdr_bytes.len() + 63) & !63) as u64;
        let mut raw = Vec::new();
        raw.extend_from_slice(b"SWB1");
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
        raw.extend_from_slice(&w_off.to_le_bytes());
        raw.extend_from_slice(&(blob.len() as u64).to_le_bytes());
        raw.extend_from_slice(hdr_bytes);
        raw.resize(w_off as usize, 0);
        raw.extend_from_slice(&blob);
        let crc = crc32_ieee(&raw);
        raw.extend_from_slice(&crc.to_le_bytes());

        let archive = SwbArchive::from_bytes(&raw).unwrap();
        let mut rt = MlpRuntime::from_archive(archive).unwrap();

        let obs = [0.5f32, -1.2, 0.3, 2.1, -0.7, 0.9];
        let mut got = [0.0f32; 3];
        rt.infer(&obs, &mut got).unwrap();

        // Naive reference forward
        let mut xn = [0.0f32; 6];
        for i in 0..obs_dim {
            xn[i] = ((obs[i] - obs_mean[i]) * obs_inv_std[i]).clamp(-10.0, 10.0);
        }
        let mut h = [0.0f32; 10];
        for r in 0..hid_dim {
            let mut acc = b0[r];
            for c in 0..obs_dim {
                acc += w0[r * obs_dim + c] * xn[c];
            }
            h[r] = if acc > 0.0 { acc } else { acc.exp_m1() };
        }
        for r in 0..act_dim {
            let mut acc = b1[r];
            for c in 0..hid_dim {
                acc += w1[r * hid_dim + c] * h[c];
            }
            assert!(
                (got[r] - acc).abs() < 1e-5,
                "mlp out[{r}]: got={} expected={acc}",
                got[r]
            );
        }
    }

    #[test]
    fn test_json_and_swb_reject_nonfinite_numbers() {
        assert!(crate::json::parse_json(r#"{"x": NaN}"#).is_err());
        assert!(crate::json::parse_json(r#"{"x": 1e999}"#).is_err());
        assert!(crate::json::parse_json(r#"{"x": -1e999}"#).is_err());

        // Flip a float32 weight inside synthetic SWB payload to NaN and re-sign CRC32
        let mut raw = crate::hil_udp::tests::make_synthetic_v2_swb_bytes(72, 16);
        let n = raw.len();
        let off_w = n - 12;
        raw[off_w..off_w + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let crc = crc32_ieee(&raw[..n - 4]);
        raw[n - 4..n].copy_from_slice(&crc.to_le_bytes());
        let archive = SwbArchive::from_bytes(&raw).expect("valid container CRC");
        assert!(PolicyModel::from_swb(&archive).is_err());
    }

    #[test]
    fn test_v2_protocol_roundtrip_and_decode_order() {
        let servo = [1.57f64; 12];
        let yaw = [0.1f64, -0.1, 0.2, -0.2, 0.05];
        let pkt_s = SerpWormPacket::v2_sensor(
            7,
            &servo,
            &yaw,
            &[0.01, -0.02, 0.03],
            &[0.0, 0.0, -1.0],
            1.25,
            true,
        );
        let mut buf = [0u8; MAX_PACKET_BYTES];
        let len_s = pkt_s.encode_into(&mut buf).unwrap();
        let (dec_s, used_s) = SerpWormPacket::decode(&buf[..len_s]).unwrap();
        assert_eq!(used_s, len_s);
        assert_eq!(dec_s, pkt_s);

        let pkt_c = SerpWormPacket::v2_command(8, &servo, &yaw, safety_fault::BUS_TIMEOUT, 1, true);
        let len_c = pkt_c.encode_into(&mut buf).unwrap();
        let (dec_c, used_c) = SerpWormPacket::decode(&buf[..len_c]).unwrap();
        assert_eq!(used_c, len_c);
        assert_eq!(dec_c, pkt_c);

        // Unknown message type must report UnknownMsgType even if slice stops right after header+crc
        let mut bad_type = [0u8; 10];
        bad_type[0] = crate::protocol::PACKET_SYNC_0;
        bad_type[1] = crate::protocol::PACKET_SYNC_1;
        bad_type[2] = crate::protocol::PACKET_VERSION;
        bad_type[3] = 0xFE;
        assert!(matches!(
            SerpWormPacket::decode(&bad_type),
            Err(ProtocolError::UnknownMsgType(0xFE))
        ));

        // Known message type with declared length != expected must report InvalidPayloadLen before BufferTooSmall
        let mut bad_len = [0u8; 10];
        bad_len[0] = crate::protocol::PACKET_SYNC_0;
        bad_len[1] = crate::protocol::PACKET_SYNC_1;
        bad_len[2] = crate::protocol::PACKET_VERSION;
        bad_len[3] = crate::protocol::MSG_V2_SENSOR;
        bad_len[6..8].copy_from_slice(&50u16.to_le_bytes());
        assert!(matches!(
            SerpWormPacket::decode(&bad_len),
            Err(ProtocolError::InvalidPayloadLen { .. })
        ));
    }

    #[test]
    fn test_v2_safety_and_controller_homing_nan_tilt_timeout() {
        let raw = crate::hil_udp::tests::make_synthetic_v2_swb_bytes(72, 16);
        let archive = SwbArchive::from_bytes(&raw).expect("synthetic v2 SWB");
        let mut ctrl = V2PolicyController::from_archive(archive).expect("V2PolicyController");
        ctrl.safety.cfg = V2SafetyConfig::pa12_v2_default();

        let mut init_s = V2SensorReading::default();
        init_s.servo_rad = [1.1f64; 12];
        init_s.yaw_rad = [0.2f64; 5];
        init_s.timestamp_s = 0.0;
        ctrl.reset_from_hardware(&init_s, 1.0);

        // Soft-start at t=0.0 blends very close to initial hardware pose (scale ~ 0)
        let (s0, y0, st0) = ctrl.step_hardware_tick(&init_s, 0.02, Some(0.0));
        assert!(st0.ok && !st0.estop_active);
        assert!(st0.soft_start_scale < 1e-6);
        assert!((s0[0] - 1.1).abs() < 1e-3 && (y0[0] - 0.2).abs() < 1e-3);

        // Mid-ramp at t=0.5s gives ~50% blend scale
        let mut s_mid = init_s;
        s_mid.timestamp_s = 0.50;
        let (_, _, st_mid) = ctrl.step_hardware_tick(&s_mid, 0.02, Some(0.50));
        assert!(st_mid.ok && (st_mid.soft_start_scale - 0.5).abs() < 1e-6);

        // Hard timeout > 0.25s latches estop when pa12_v2_default() is active
        let (_, _, st_to) = ctrl.step_hardware_tick(&s_mid, 0.02, Some(0.85));
        assert!(st_to.estop_active);
        assert_ne!(st_to.faults & safety_fault::BUS_TIMEOUT, 0);

        // Clear E-stop & verify NaN trap latches NONFINITE
        ctrl.clear_estop();
        let mut s_nan = s_mid;
        s_nan.servo_rad[0] = f64::NAN;
        s_nan.timestamp_s = 0.90;
        let (_, _, st_nan) = ctrl.step_hardware_tick(&s_nan, 0.02, Some(0.90));
        assert!(st_nan.estop_active);
        assert_ne!(st_nan.faults & safety_fault::NONFINITE, 0);

        // Clear & verify tilt E-stop
        ctrl.clear_estop();
        let mut s_tilt = s_mid;
        s_tilt.proj_g = [0.0, 0.95, -0.1];
        s_tilt.timestamp_s = 0.92;
        let (_, _, st_tilt) = ctrl.step_hardware_tick(&s_tilt, 0.02, Some(0.92));
        assert!(st_tilt.estop_active);
        assert_ne!(st_tilt.faults & safety_fault::TILT, 0);
    }
}
