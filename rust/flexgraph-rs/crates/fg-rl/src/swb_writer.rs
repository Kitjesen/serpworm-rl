//! Pure-Rust SWB1 compact binary exporter producing archives byte-compatible with
//! `serpworm-deploy-rs::{SwbArchive, MlpRuntime, SerpWormRuntime}`.

use std::fs;
use std::path::Path;

use serde::Serialize;
use serde_json::{json, Value};
use serpworm_deploy_rs::crc::crc32_ieee;
use serpworm_deploy_rs::swb::{SWB_FIXED_HEADER_SIZE, SWB_MAGIC, SWB_VERSION};

use crate::nn::{EstNetActorCritic, MlpActorCritic};

const HEADER_ALIGN: usize = 64;
const TENSOR_ALIGN: usize = 16;

#[inline]
fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

#[derive(Clone, Debug, Serialize)]
pub struct SwbWriteStats {
    pub path: Option<String>,
    pub model_type: String,
    pub total_params: usize,
    pub file_bytes: usize,
    pub crc32: u32,
}

#[derive(Clone, Debug)]
pub struct MlpSwbExportConfig {
    pub robot_name: String,
    pub source_schema: String,
    pub policy_dt_s: f64,
    pub sensor_dt_s: f64,
    pub action_scale: Vec<f64>,
    pub q_default: Vec<f64>,
    pub normalize_obs: bool,
    pub obs_clip: f32,
}

impl MlpSwbExportConfig {
    pub fn for_go2(act_dim: usize) -> Self {
        Self {
            robot_name: "unitree_go2".into(),
            source_schema: "fg_rl_go2_mlp_v1".into(),
            policy_dt_s: 0.02,
            sensor_dt_s: 0.005,
            action_scale: vec![0.25; act_dim],
            q_default: vec![0.0; act_dim],
            normalize_obs: true,
            obs_clip: 10.0,
        }
    }

    pub fn for_generic(robot_name: &str, act_dim: usize) -> Self {
        Self {
            robot_name: robot_name.to_string(),
            source_schema: "fg_rl_mlp_v1".into(),
            policy_dt_s: 0.02,
            sensor_dt_s: 0.005,
            action_scale: vec![0.25; act_dim],
            q_default: vec![0.0; act_dim],
            normalize_obs: true,
            obs_clip: 10.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EstNetSwbExportConfig {
    pub source_schema: String,
    pub tendon_pairing: String,
    pub action_mode: String,
    pub delta_step_scale: f64,
    pub policy_dt_s: f64,
    pub sensor_dt_s: f64,
    pub vx_max_mm_s: f64,
    pub wz_max_rad_s: f64,
    pub vx_scale_floor: f64,
    pub dq_ema_alpha: f64,
    pub include_q_err: bool,
    pub include_path_obs: bool,
    pub cmd_dim: usize,
    pub servo_min_deg: f64,
    pub servo_max_deg: f64,
    pub servo_neutral_deg: f64,
    pub servo_filter_tau_s: f64,
    pub servo_slew_rad_s: f64,
    pub servo_speed_limit_rad_s: f64,
    pub yaw_action_limit_deg: f64,
    pub yaw_hard_limit_deg: f64,
    pub yaw_filter_tau_s: f64,
    pub yaw_slew_rad_s: f64,
    pub yaw_speed_limit_rad_s: f64,
    pub min_upright_cos: f64,
}

impl Default for EstNetSwbExportConfig {
    fn default() -> Self {
        Self {
            source_schema: "fg_rl_v2_estnet_v1".into(),
            tendon_pairing: "independent_12d".into(),
            action_mode: "delta".into(),
            delta_step_scale: 0.45,
            policy_dt_s: 0.06,
            sensor_dt_s: 0.02,
            vx_max_mm_s: 240.0,
            wz_max_rad_s: 0.28,
            vx_scale_floor: 0.12,
            dq_ema_alpha: 0.35,
            include_q_err: true,
            include_path_obs: false,
            cmd_dim: 2,
            servo_min_deg: 26.0,
            servo_max_deg: 154.0,
            servo_neutral_deg: 90.0,
            servo_filter_tau_s: 0.045,
            servo_slew_rad_s: 6.0,
            servo_speed_limit_rad_s: 6.5,
            yaw_action_limit_deg: 29.0,
            yaw_hard_limit_deg: 35.0,
            yaw_filter_tau_s: 0.050,
            yaw_slew_rad_s: 5.0,
            yaw_speed_limit_rad_s: 6.5,
            min_upright_cos: 0.35,
        }
    }
}

struct TensorPacker {
    entries: Vec<Value>,
    blob: Vec<u8>,
    total_params: usize,
}

impl TensorPacker {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            blob: Vec::new(),
            total_params: 0,
        }
    }

    fn push(&mut self, name: &str, shape: &[usize], data: &[f32]) -> Result<(), String> {
        let numel: usize = shape.iter().product();
        if numel != data.len() {
            return Err(format!(
                "tensor '{name}' shape product {numel} != data len {}",
                data.len()
            ));
        }
        let aligned = align_up(self.blob.len(), TENSOR_ALIGN);
        self.blob.resize(aligned, 0);
        let offset = self.blob.len();
        for &val in data {
            if !val.is_finite() {
                return Err(format!("non-finite weight in tensor '{name}'"));
            }
            self.blob.extend_from_slice(&val.to_le_bytes());
        }
        self.total_params += numel;
        self.entries.push(json!({
            "name": name,
            "shape": shape,
            "offset": offset,
            "numel": numel,
        }));
        Ok(())
    }

    fn push_conv(&mut self, prefix: &str, c: &crate::nn::CausalConv1d) -> Result<(), String> {
        self.push(
            &format!("{prefix}.weight"),
            &[c.c_out, c.c_in, c.kernel],
            &c.weight,
        )?;
        self.push(&format!("{prefix}.bias"), &[c.c_out], &c.bias)
    }

    fn push_lin(&mut self, prefix: &str, l: &crate::nn::Linear) -> Result<(), String> {
        self.push(
            &format!("{prefix}.weight"),
            &[l.out_dim, l.in_dim],
            &l.weight,
        )?;
        self.push(&format!("{prefix}.bias"), &[l.out_dim], &l.bias)
    }

    fn push_ln(&mut self, prefix: &str, ln: &crate::nn::LayerNorm) -> Result<(), String> {
        self.push(&format!("{prefix}.weight"), &[ln.dim], &ln.gamma)?;
        self.push(&format!("{prefix}.bias"), &[ln.dim], &ln.beta)
    }
}

fn assemble_swb(
    mut header: Value,
    packer: TensorPacker,
) -> Result<(Vec<u8>, SwbWriteStats), String> {
    let model_type = header["model_type"]
        .as_str()
        .unwrap_or("unknown")
        .to_string();
    header["tensors"] = Value::Array(packer.entries);
    let json_bytes = serde_json::to_vec(&header).map_err(|e| format!("JSON encode error: {e}"))?;
    let json_len = json_bytes.len();
    let weights_offset = align_up(SWB_FIXED_HEADER_SIZE + json_len, HEADER_ALIGN);
    let weights_len = packer.blob.len();

    let mut out = Vec::with_capacity(weights_offset + weights_len + 4);
    out.extend_from_slice(SWB_MAGIC);
    out.extend_from_slice(&SWB_VERSION.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // flags
    out.extend_from_slice(&(json_len as u32).to_le_bytes());
    out.extend_from_slice(&(weights_offset as u64).to_le_bytes());
    out.extend_from_slice(&(weights_len as u64).to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.resize(weights_offset, 0);
    out.extend_from_slice(&packer.blob);
    let crc = crc32_ieee(&out);
    out.extend_from_slice(&crc.to_le_bytes());

    let stats = SwbWriteStats {
        path: None,
        model_type,
        total_params: packer.total_params,
        file_bytes: out.len(),
        crc32: crc,
    };
    Ok((out, stats))
}

pub fn encode_mlp_swb(
    model: &MlpActorCritic,
    cfg: &MlpSwbExportConfig,
) -> Result<(Vec<u8>, SwbWriteStats), String> {
    let mut packer = TensorPacker::new();
    if cfg.normalize_obs {
        packer.push("obs_mean", &[model.obs_dim], &model.obs_norm.mean)?;
        packer.push("obs_inv_std", &[model.obs_dim], &model.obs_norm.inv_std())?;
    }
    for (idx, layer) in model.actor_layers.iter().enumerate() {
        packer.push(
            &format!("mlp.{idx}.weight"),
            &[layer.out_dim, layer.in_dim],
            &layer.weight,
        )?;
        packer.push(&format!("mlp.{idx}.bias"), &[layer.out_dim], &layer.bias)?;
    }

    let header = json!({
        "model_type": "mlp_actor",
        "robot_name": cfg.robot_name,
        "source_schema": cfg.source_schema,
        "obs_dim": model.obs_dim,
        "act_dim": model.act_dim,
        "policy_dt_s": cfg.policy_dt_s,
        "sensor_dt_s": cfg.sensor_dt_s,
        "obs_clip": cfg.obs_clip as f64,
        "arch": {
            "obs_dim": model.obs_dim,
            "act_dim": model.act_dim,
            "layer_dims": model.actor_layer_dims(),
            "activation": model.activation.as_str(),
            "elu_alpha": model.activation.elu_alpha() as f64,
            "normalize_obs": cfg.normalize_obs,
            "obs_clip": cfg.obs_clip as f64,
            "output_tanh": model.output_tanh,
            "action_clip": 0.0,
            "action_scale": cfg.action_scale,
            "q_default": cfg.q_default,
        },
        "generic_safety": {
            "q_default": cfg.q_default,
            "min_upright_cos": 0.35,
            "bus_timeout_s": 0.15,
            "hard_timeout_s": 0.50,
            "timeout_mode": "soft_neutral_ramp",
            "neutral_ramp_rate_rad_s": 1.0,
            "estop_on_joint_limit": false,
            "estop_on_tilt": true,
            "estop_on_vel_limit": false,
            "clamp_q_target": true,
            "estop_damping_only": false,
        }
    });
    assemble_swb(header, packer)
}

pub fn write_mlp_swb(
    model: &MlpActorCritic,
    cfg: &MlpSwbExportConfig,
    path: impl AsRef<Path>,
) -> Result<SwbWriteStats, String> {
    let (bytes, mut stats) = encode_mlp_swb(model, cfg)?;
    let p = path.as_ref();
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
        }
    }
    fs::write(p, &bytes).map_err(|e| format!("write '{}' failed: {e}", p.display()))?;
    stats.path = Some(p.display().to_string());
    Ok(stats)
}

pub fn encode_estnet_swb(
    model: &EstNetActorCritic,
    cfg: &EstNetSwbExportConfig,
) -> Result<(Vec<u8>, SwbWriteStats), String> {
    let mut packer = TensorPacker::new();
    packer.push("obs_mean", &[model.frame_size], &model.obs_norm.mean)?;
    packer.push(
        "obs_inv_std",
        &[model.frame_size],
        &model.obs_norm.inv_std(),
    )?;

    packer.push_conv("est_tcn.0", &model.est_tcn_0)?;
    packer.push_conv("est_tcn.2", &model.est_tcn_2)?;
    packer.push_lin("est_mlp.0", &model.est_fc0)?;
    packer.push_ln("est_mlp.1", &model.est_ln1)?;
    packer.push_lin("est_mlp.3", &model.est_fc3)?;
    packer.push_ln("est_mlp.4", &model.est_ln4)?;
    packer.push_lin("est_mlp.6", &model.est_fc6)?;

    packer.push_conv("actor_tcn.0", &model.act_tcn_0)?;
    packer.push_conv("actor_tcn.2", &model.act_tcn_2)?;
    packer.push_lin("actor_mlp.0", &model.act_fc0)?;
    packer.push_ln("actor_mlp.1", &model.act_ln1)?;
    packer.push_lin("actor_mlp.3", &model.act_fc3)?;
    packer.push_ln("actor_mlp.4", &model.act_ln4)?;
    packer.push_lin("actor_mlp.6", &model.act_fc6)?;

    let ten_count = match cfg.tendon_pairing.as_str() {
        "paired_5d" => 5usize,
        "independent_12d" => 12usize,
        _ => 10usize,
    };
    let yaw_count = model.act_dim.saturating_sub(ten_count);
    let ten_scale = 64.0_f64.to_radians();
    let yaw_scale = cfg.yaw_action_limit_deg.to_radians();
    let mut angle_scale = vec![ten_scale; ten_count.min(model.act_dim)];
    angle_scale.extend(std::iter::repeat_n(yaw_scale, yaw_count));

    let header = json!({
        "model_type": "autonomous_est",
        "source_schema": cfg.source_schema,
        "frame_size": model.frame_size,
        "history_len": model.history_len,
        "action_size": model.act_dim,
        "est_size": model.est_dim,
        "risk_size": 0,
        "include_q_err": cfg.include_q_err,
        "include_path_obs": cfg.include_path_obs,
        "cmd_dim": cfg.cmd_dim,
        "tendon_pairing": cfg.tendon_pairing,
        "action_mode": cfg.action_mode,
        "delta_step_scale": cfg.delta_step_scale,
        "mean_bound": model.mean_bound as f64,
        "obs_clip": model.obs_norm.clip as f64,
        "plan_horizon": 0,
        "policy_dt_s": cfg.policy_dt_s,
        "sensor_dt_s": cfg.sensor_dt_s,
        "vx_max_mm_s": cfg.vx_max_mm_s,
        "wz_max_rad_s": cfg.wz_max_rad_s,
        "vx_scale_floor": cfg.vx_scale_floor,
        "dq_ema_alpha": cfg.dq_ema_alpha,
        "frame_flip": [1.0, 1.0, 1.0],
        "angle_scale": angle_scale,
        "hardware": {
            "servo_min_deg": cfg.servo_min_deg,
            "servo_max_deg": cfg.servo_max_deg,
            "servo_neutral_deg": cfg.servo_neutral_deg,
            "servo_filter_tau_s": cfg.servo_filter_tau_s,
            "servo_slew_rad_s": cfg.servo_slew_rad_s,
            "servo_speed_limit_rad_s": cfg.servo_speed_limit_rad_s,
            "yaw_action_limit_deg": cfg.yaw_action_limit_deg,
            "yaw_hard_limit_deg": cfg.yaw_hard_limit_deg,
            "yaw_filter_tau_s": cfg.yaw_filter_tau_s,
            "yaw_slew_rad_s": cfg.yaw_slew_rad_s,
            "yaw_speed_limit_rad_s": cfg.yaw_speed_limit_rad_s,
            "min_upright_cos": cfg.min_upright_cos,
        },
        "safety": {
            "yaw_hard_limit_deg": cfg.yaw_hard_limit_deg,
            "servo_min_deg": cfg.servo_min_deg,
            "servo_max_deg": cfg.servo_max_deg,
            "servo_neutral_deg": cfg.servo_neutral_deg,
            "min_upright_cos": cfg.min_upright_cos,
            "bus_timeout_s": 0.15,
            "hard_timeout_s": 0.50,
            "timeout_mode": "soft_neutral_ramp",
            "neutral_ramp_rate_rad_s": 1.0,
            "estop_on_joint_limit": false,
            "estop_on_tilt": true,
            "risk_damping_enabled": false,
            "risk_damping_threshold": 0.65,
            "risk_damping_min_scale": 0.45,
        },
        "arch": {
            "est_tcn_c1": model.est_c1,
            "est_tcn_c2": model.est_c2,
            "actor_tcn_c1": model.act_c1,
            "actor_tcn_c2": model.act_c2,
            "est_mlp_h1": model.est_h1,
            "est_mlp_h2": model.est_h2,
            "actor_mlp_h1": model.act_h1,
            "actor_mlp_h2": model.act_h2,
        }
    });
    assemble_swb(header, packer)
}

pub fn write_estnet_swb(
    model: &EstNetActorCritic,
    cfg: &EstNetSwbExportConfig,
    path: impl AsRef<Path>,
) -> Result<SwbWriteStats, String> {
    let (bytes, mut stats) = encode_estnet_swb(model, cfg)?;
    let p = path.as_ref();
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
        }
    }
    fs::write(p, &bytes).map_err(|e| format!("write '{}' failed: {e}", p.display()))?;
    stats.path = Some(p.display().to_string());
    Ok(stats)
}
