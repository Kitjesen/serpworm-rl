//! SWB1 compact binary model format reader and integrity verifier.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::crc::crc32_ieee;
use crate::json::{parse_json, JsonValue};
use crate::safety::{
    GenericSafetyConfig, SafetyConfig, TimeoutMode, MAX_MLP_ACT_DIM, MAX_MLP_OBS_DIM,
};

pub const SWB_MAGIC: &[u8; 4] = b"SWB1";
pub const SWB_VERSION: u32 = 1;
pub const SWB_FIXED_HEADER_SIZE: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelType {
    AutonomousEst,
    AutonomousFlexWm,
    UnifiedTemporal,
    MlpActor,
}

impl ModelType {
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelType::AutonomousEst => "autonomous_est",
            ModelType::AutonomousFlexWm => "autonomous_flexwm",
            ModelType::UnifiedTemporal => "unified_temporal",
            ModelType::MlpActor => "mlp_actor",
        }
    }

    pub fn id(&self) -> u32 {
        match self {
            ModelType::AutonomousEst => 0,
            ModelType::AutonomousFlexWm => 1,
            ModelType::UnifiedTemporal => 2,
            ModelType::MlpActor => 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlpActivation {
    Elu = 0,
    Silu = 1,
    Tanh = 2,
    Relu = 3,
    Identity = 4,
}

impl MlpActivation {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "elu" => Ok(MlpActivation::Elu),
            "silu" | "swish" => Ok(MlpActivation::Silu),
            "tanh" => Ok(MlpActivation::Tanh),
            "relu" => Ok(MlpActivation::Relu),
            "identity" | "linear" | "none" => Ok(MlpActivation::Identity),
            other => Err(format!("unsupported MLP activation '{other}'")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            MlpActivation::Elu => "elu",
            MlpActivation::Silu => "silu",
            MlpActivation::Tanh => "tanh",
            MlpActivation::Relu => "relu",
            MlpActivation::Identity => "identity",
        }
    }

    pub fn id(&self) -> u32 {
        *self as u32
    }
}

#[derive(Debug, Clone)]
pub struct MlpMetadata {
    pub robot_name: String,
    pub obs_dim: usize,
    pub act_dim: usize,
    pub layer_dims: Vec<usize>,
    pub activation: MlpActivation,
    pub elu_alpha: f32,
    pub normalize_obs: bool,
    pub obs_clip: f32,
    pub output_tanh: bool,
    pub action_clip: f64,
    pub action_scale: Vec<f64>,
    pub q_default: Vec<f64>,
    pub policy_dt_s: f64,
    pub sensor_dt_s: f64,
    pub safety: GenericSafetyConfig,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionMode {
    Delta,
    Absolute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TendonPairing {
    Paired5d,
    Independent10d,
    Independent12d,
}

impl TendonPairing {
    #[inline]
    pub fn tendon_action_size(&self) -> usize {
        match self {
            TendonPairing::Paired5d => 5,
            TendonPairing::Independent10d => 10,
            TendonPairing::Independent12d => 12,
        }
    }

    #[inline]
    pub fn action_size(&self) -> usize {
        match self {
            TendonPairing::Paired5d => 9,
            TendonPairing::Independent10d => 14,
            TendonPairing::Independent12d => 17,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HardwareConfig {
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
    pub tendon_pairing: TendonPairing,
}

impl HardwareConfig {
    #[inline]
    pub fn servo_min_rad(&self) -> f64 {
        self.servo_min_deg.to_radians()
    }
    #[inline]
    pub fn servo_max_rad(&self) -> f64 {
        self.servo_max_deg.to_radians()
    }
    #[inline]
    pub fn servo_neutral_rad(&self) -> f64 {
        self.servo_neutral_deg.to_radians()
    }
    #[inline]
    pub fn yaw_action_limit_rad(&self) -> f64 {
        self.yaw_action_limit_deg.to_radians()
    }
    #[inline]
    pub fn yaw_hard_limit_rad(&self) -> f64 {
        self.yaw_hard_limit_deg.to_radians()
    }
}

#[derive(Debug, Clone)]
pub struct SwbMetadata {
    pub model_type: ModelType,
    pub source_schema: String,
    pub frame_size: usize,
    pub history_len: usize,
    pub action_size: usize,
    pub est_size: usize,
    pub risk_size: usize,
    pub include_q_err: bool,
    pub include_path_obs: bool,
    pub cmd_dim: usize,
    pub tendon_pairing: TendonPairing,
    pub action_mode: ActionMode,
    pub delta_step_scale: f64,
    pub mean_bound: f32,
    pub obs_clip: f32,
    pub plan_horizon: usize,
    pub policy_dt_s: f64,
    pub sensor_dt_s: f64,
    pub vx_max_mm_s: f64,
    pub wz_max_rad_s: f64,
    pub vx_scale_floor: f64,
    pub dq_ema_alpha: f64,
    pub frame_flip: [f64; 3],
    pub angle_scale: Vec<f64>,
    pub hardware: HardwareConfig,
    pub safety: SafetyConfig,
    pub arch: JsonValue,
    pub mlp: Option<MlpMetadata>,
}

fn fill_dof_array_opt(
    obj: &JsonValue,
    key: &str,
    n: usize,
    dst: &mut [f64; MAX_MLP_ACT_DIM],
) -> Result<(), String> {
    if let Some(val) = obj.get_opt(key) {
        match val {
            JsonValue::Number(scalar) => {
                if !scalar.is_finite() {
                    return Err(format!("non-finite scalar '{key}'"));
                }
                for item in dst.iter_mut().take(n) {
                    *item = *scalar;
                }
            }
            JsonValue::Array(arr) => {
                if arr.len() != n {
                    return Err(format!("'{key}' length {} != act_dim {n}", arr.len()));
                }
                for (i, item) in arr.iter().enumerate() {
                    let v = item.as_f64()?;
                    if !v.is_finite() {
                        return Err(format!("non-finite entry in '{key}[{i}]'"));
                    }
                    dst[i] = v;
                }
            }
            JsonValue::Null => {}
            _ => return Err(format!("expected number or array for '{key}'")),
        }
    }
    Ok(())
}

fn parse_mlp_metadata(root: &JsonValue) -> Result<SwbMetadata, String> {
    let arch = root.get("arch")?;
    let obs_dim = root
        .get_opt("obs_dim")
        .and_then(|v| v.as_usize().ok())
        .or_else(|| root.get_opt("frame_size").and_then(|v| v.as_usize().ok()))
        .ok_or_else(|| "missing 'obs_dim' or 'frame_size' for mlp_actor".to_string())?;
    let act_dim = root
        .get_opt("act_dim")
        .and_then(|v| v.as_usize().ok())
        .or_else(|| root.get_opt("action_size").and_then(|v| v.as_usize().ok()))
        .ok_or_else(|| "missing 'act_dim' or 'action_size' for mlp_actor".to_string())?;
    if obs_dim == 0 || obs_dim > MAX_MLP_OBS_DIM {
        return Err(format!(
            "invalid mlp_actor obs_dim {obs_dim} (expected 1..={MAX_MLP_OBS_DIM})"
        ));
    }
    if act_dim == 0 || act_dim > MAX_MLP_ACT_DIM {
        return Err(format!(
            "invalid mlp_actor act_dim {act_dim} (expected 1..={MAX_MLP_ACT_DIM})"
        ));
    }

    let layer_dims = if let Some(ld) = arch.get_opt("layer_dims") {
        let arr = ld.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(item.as_usize()?);
        }
        out
    } else if let Some(hd) = arch.get_opt("hidden_dims") {
        let arr = hd.as_array()?;
        let mut out = Vec::with_capacity(arr.len() + 1);
        for item in arr {
            out.push(item.as_usize()?);
        }
        out.push(act_dim);
        out
    } else {
        return Err("missing 'arch.layer_dims' or 'arch.hidden_dims' for mlp_actor".to_string());
    };
    if layer_dims.is_empty() || *layer_dims.last().unwrap() != act_dim {
        return Err(format!(
            "invalid mlp_actor layer_dims {:?}: must be non-empty and end with act_dim ({act_dim})",
            layer_dims
        ));
    }

    let act_name = arch
        .get_opt("activation")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("elu");
    let activation = MlpActivation::from_str_name(act_name)?;
    let elu_alpha = arch.get_f64_or("elu_alpha", 1.0) as f32;
    let normalize_obs = arch.get_bool_or("normalize_obs", true);
    let obs_clip = root.get_f64_or("obs_clip", arch.get_f64_or("obs_clip", 10.0)) as f32;
    let output_tanh = arch.get_bool_or("output_tanh", false);
    let action_clip = arch.get_f64_or("action_clip", 0.0);
    let policy_dt_s = root.get_f64_or("policy_dt_s", 0.02);
    let sensor_dt_s = root.get_f64_or("sensor_dt_s", 0.005);
    if !(policy_dt_s.is_finite()
        && policy_dt_s > 0.0
        && sensor_dt_s.is_finite()
        && sensor_dt_s > 0.0
        && obs_clip.is_finite()
        && obs_clip > 0.0)
    {
        return Err(format!(
            "invalid MLP timing/clip parameter(s): policy_dt_s={policy_dt_s}, sensor_dt_s={sensor_dt_s}, obs_clip={obs_clip}"
        ));
    }

    let mut action_scale_arr = [0.25f64; MAX_MLP_ACT_DIM];
    fill_dof_array_opt(arch, "action_scale", act_dim, &mut action_scale_arr)?;
    let action_scale = action_scale_arr[..act_dim].to_vec();

    let mut q_default_arr = [0.0f64; MAX_MLP_ACT_DIM];
    fill_dof_array_opt(arch, "q_default", act_dim, &mut q_default_arr)?;
    let q_default = q_default_arr[..act_dim].to_vec();

    let mut g_safety = GenericSafetyConfig::default_for_dof(act_dim);
    g_safety.q_default = q_default_arr;
    // Allow PD parameters from arch or generic_safety (generic_safety takes precedence if present)
    fill_dof_array_opt(arch, "kp", act_dim, &mut g_safety.kp)?;
    fill_dof_array_opt(arch, "kd", act_dim, &mut g_safety.kd)?;
    fill_dof_array_opt(arch, "tau_max", act_dim, &mut g_safety.tau_max)?;
    fill_dof_array_opt(arch, "omega_max", act_dim, &mut g_safety.omega_max)?;

    if let Some(saf) = root.get_opt("generic_safety").or_else(|| root.get_opt("safety")) {
        if saf.as_object().is_ok() {
            fill_dof_array_opt(saf, "q_default", act_dim, &mut g_safety.q_default)?;
            fill_dof_array_opt(saf, "q_min", act_dim, &mut g_safety.q_min)?;
            fill_dof_array_opt(saf, "q_max", act_dim, &mut g_safety.q_max)?;
            fill_dof_array_opt(saf, "qd_max", act_dim, &mut g_safety.qd_max)?;
            fill_dof_array_opt(saf, "kp", act_dim, &mut g_safety.kp)?;
            fill_dof_array_opt(saf, "kd", act_dim, &mut g_safety.kd)?;
            fill_dof_array_opt(saf, "tau_max", act_dim, &mut g_safety.tau_max)?;
            fill_dof_array_opt(saf, "omega_max", act_dim, &mut g_safety.omega_max)?;
            g_safety.min_upright_cos = saf.get_f64_or("min_upright_cos", g_safety.min_upright_cos);
            g_safety.bus_timeout_s = saf.get_f64_or("bus_timeout_s", g_safety.bus_timeout_s);
            g_safety.hard_timeout_s = saf.get_f64_or("hard_timeout_s", g_safety.hard_timeout_s);
            if let Some(tm) = saf.get_opt("timeout_mode").and_then(|v| v.as_str().ok()) {
                g_safety.timeout_mode = match tm {
                    "hold_last_safe" => TimeoutMode::HoldLastSafe,
                    "soft_neutral_ramp" => TimeoutMode::SoftNeutralRamp,
                    other => return Err(format!("unsupported generic_safety timeout_mode '{other}'")),
                };
            }
            g_safety.neutral_ramp_rate_rad_s = saf.get_f64_or(
                "neutral_ramp_rate_rad_s",
                g_safety.neutral_ramp_rate_rad_s,
            );
            g_safety.estop_on_joint_limit =
                saf.get_bool_or("estop_on_joint_limit", g_safety.estop_on_joint_limit);
            g_safety.estop_on_tilt = saf.get_bool_or("estop_on_tilt", g_safety.estop_on_tilt);
            g_safety.estop_on_vel_limit =
                saf.get_bool_or("estop_on_vel_limit", g_safety.estop_on_vel_limit);
            g_safety.clamp_q_target = saf.get_bool_or("clamp_q_target", g_safety.clamp_q_target);
            g_safety.estop_damping_only =
                saf.get_bool_or("estop_damping_only", g_safety.estop_damping_only);
        }
    }

    for i in 0..act_dim {
        if g_safety.q_min[i] > g_safety.q_max[i] {
            return Err(format!(
                "invalid generic_safety joint limits at dof {i}: q_min ({}) > q_max ({})",
                g_safety.q_min[i], g_safety.q_max[i]
            ));
        }
    }

    let robot_name = root
        .get_opt("robot_name")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("generic_robot")
        .to_string();
    let source_schema = root
        .get_opt("source_schema")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("flexgraph_fast_ppo_v1")
        .to_string();

    let mlp_meta = MlpMetadata {
        robot_name,
        obs_dim,
        act_dim,
        layer_dims,
        activation,
        elu_alpha,
        normalize_obs,
        obs_clip,
        output_tanh,
        action_clip,
        action_scale,
        q_default,
        policy_dt_s,
        sensor_dt_s,
        safety: g_safety,
    };

    let default_hw = HardwareConfig {
        servo_min_deg: 0.0,
        servo_max_deg: 180.0,
        servo_neutral_deg: 90.0,
        servo_filter_tau_s: 0.06,
        servo_slew_rad_s: 8.2,
        servo_speed_limit_rad_s: 8.2,
        yaw_action_limit_deg: 29.0,
        yaw_hard_limit_deg: 34.0,
        yaw_filter_tau_s: 0.06,
        yaw_slew_rad_s: 4.5,
        yaw_speed_limit_rad_s: 8.2,
        min_upright_cos: 0.7,
        tendon_pairing: TendonPairing::Independent10d,
    };

    Ok(SwbMetadata {
        model_type: ModelType::MlpActor,
        source_schema,
        frame_size: obs_dim,
        history_len: 1,
        action_size: act_dim,
        est_size: 0,
        risk_size: 0,
        include_q_err: false,
        include_path_obs: false,
        cmd_dim: 0,
        tendon_pairing: TendonPairing::Independent10d,
        action_mode: ActionMode::Absolute,
        delta_step_scale: 1.0,
        mean_bound: 0.0,
        obs_clip,
        plan_horizon: 0,
        policy_dt_s,
        sensor_dt_s,
        vx_max_mm_s: 0.0,
        wz_max_rad_s: 0.0,
        vx_scale_floor: 0.0,
        dq_ema_alpha: 0.0,
        frame_flip: [1.0, 1.0, 1.0],
        angle_scale: vec![1.0; 14],
        hardware: default_hw,
        safety: SafetyConfig::default(),
        arch: arch.clone(),
        mlp: Some(mlp_meta),
    })
}

#[derive(Debug, Clone)]
pub struct TensorEntry {
    pub shape: Vec<usize>,
    pub offset: usize,
    pub numel: usize,
}

#[derive(Debug, Clone)]
pub struct SwbArchive {
    pub meta: SwbMetadata,
    pub crc32: u32,
    pub file_bytes: usize,
    pub tensors: BTreeMap<String, TensorEntry>,
    pub weights_blob: Vec<u8>,
}

impl SwbArchive {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = fs::read(path.as_ref())
            .map_err(|e| format!("failed to read SWB file '{}': {e}", path.as_ref().display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < SWB_FIXED_HEADER_SIZE + 4 {
            return Err(format!("SWB file too short ({} bytes)", raw.len()));
        }
        if &raw[0..4] != SWB_MAGIC {
            return Err(format!("invalid SWB magic: {:?}", &raw[0..4]));
        }
        let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        if version != SWB_VERSION {
            return Err(format!("unsupported SWB version {version} (expected {SWB_VERSION})"));
        }
        let _flags = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        let header_json_len = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let weights_offset = u64::from_le_bytes(raw[16..24].try_into().unwrap()) as usize;
        let weights_len = u64::from_le_bytes(raw[24..32].try_into().unwrap()) as usize;

        let expected_total = weights_offset
            .checked_add(weights_len)
            .and_then(|n| n.checked_add(4))
            .ok_or_else(|| "SWB size overflow".to_string())?;
        if raw.len() != expected_total {
            return Err(format!(
                "SWB length mismatch: got {} bytes, header expects {expected_total}",
                raw.len()
            ));
        }
        if SWB_FIXED_HEADER_SIZE
            .checked_add(header_json_len)
            .is_none_or(|end| end > weights_offset)
        {
            return Err("SWB header JSON overlaps weights section".to_string());
        }

        let stored_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
        let computed_crc = crc32_ieee(&raw[..raw.len() - 4]);
        if stored_crc != computed_crc {
            return Err(format!(
                "SWB CRC32 mismatch: stored=0x{stored_crc:08X}, computed=0x{computed_crc:08X}"
            ));
        }

        let json_str = std::str::from_utf8(
            &raw[SWB_FIXED_HEADER_SIZE..SWB_FIXED_HEADER_SIZE + header_json_len],
        )
        .map_err(|e| format!("invalid UTF-8 in SWB header: {e}"))?;
        let root = parse_json(json_str)?;

        let model_type = match root.get_str("model_type")? {
            "autonomous_est" => ModelType::AutonomousEst,
            "autonomous_flexwm" => ModelType::AutonomousFlexWm,
            "unified_temporal" => ModelType::UnifiedTemporal,
            "mlp_actor" => ModelType::MlpActor,
            other => return Err(format!("unsupported model_type '{other}'")),
        };

        let meta = if model_type == ModelType::MlpActor {
            parse_mlp_metadata(&root)?
        } else {
            let tendon_pairing = match root.get_str("tendon_pairing")? {
                "paired_5d" => TendonPairing::Paired5d,
                "independent_10d" => TendonPairing::Independent10d,
                "independent_12d" => TendonPairing::Independent12d,
                other => return Err(format!("unsupported tendon_pairing '{other}'")),
            };
            let action_mode = match root.get_str("action_mode")? {
                "delta" => ActionMode::Delta,
                "absolute" => ActionMode::Absolute,
                other => return Err(format!("unsupported action_mode '{other}'")),
            };

            let frame_flip_vec = root.get_f64_vec("frame_flip")?;
            if frame_flip_vec.len() != 3 {
                return Err(format!("expected 3D frame_flip, got {}", frame_flip_vec.len()));
            }
            let frame_flip = [frame_flip_vec[0], frame_flip_vec[1], frame_flip_vec[2]];

            let hw_json = root.get("hardware")?;
            let hw = HardwareConfig {
                servo_min_deg: hw_json.get_f64("servo_min_deg")?,
                servo_max_deg: hw_json.get_f64("servo_max_deg")?,
                servo_neutral_deg: hw_json.get_f64("servo_neutral_deg")?,
                servo_filter_tau_s: hw_json.get_f64("servo_filter_tau_s")?,
                servo_slew_rad_s: hw_json.get_f64("servo_slew_rad_s")?,
                servo_speed_limit_rad_s: hw_json.get_f64_or("servo_speed_limit_rad_s", 8.2),
                yaw_action_limit_deg: hw_json.get_f64("yaw_action_limit_deg")?,
                yaw_hard_limit_deg: hw_json.get_f64("yaw_hard_limit_deg")?,
                yaw_filter_tau_s: hw_json.get_f64("yaw_filter_tau_s")?,
                yaw_slew_rad_s: hw_json.get_f64("yaw_slew_rad_s")?,
                yaw_speed_limit_rad_s: hw_json.get_f64_or("yaw_speed_limit_rad_s", 8.2),
                min_upright_cos: hw_json.get_f64("min_upright_cos")?,
                tendon_pairing,
            };

            let frame_size = root.get_usize("frame_size")?;
            let history_len = root.get_usize("history_len")?;
            let action_size = root.get_usize("action_size")?;
            let est_size = root.get_usize("est_size")?;
            let risk_size = root.get_usize_or("risk_size", 0);

            let angle_scale = if let Ok(v) = root.get_f64_vec("angle_scale") {
                if v.is_empty() || v.len() > crate::model::MAX_ACTION_DIM {
                    return Err(format!(
                        "invalid angle_scale length {} (expected 1..={})",
                        v.len(),
                        crate::model::MAX_ACTION_DIM
                    ));
                }
                v
            } else if action_size == 17 {
                let s_sc = 64.0_f64.to_radians();
                let y_sc = hw.yaw_action_limit_rad().max(1e-3);
                let mut v = vec![s_sc; 12];
                v.extend(std::iter::repeat_n(y_sc, 5));
                v
            } else {
                let s_sc = hw.servo_max_rad().max(1e-3);
                let y_sc = hw.yaw_action_limit_rad().max(1e-3);
                let mut v = vec![s_sc; 10];
                v.extend(std::iter::repeat_n(y_sc, 4));
                v
            };

            let saf_json = root.get("safety")?;
            let timeout_mode = match saf_json.get_str("timeout_mode")? {
                "hold_last_safe" => TimeoutMode::HoldLastSafe,
                "soft_neutral_ramp" => TimeoutMode::SoftNeutralRamp,
                other => return Err(format!("unsupported timeout_mode '{other}'")),
            };
            let safety = SafetyConfig {
                yaw_hard_limit_deg: saf_json.get_f64("yaw_hard_limit_deg")?,
                servo_min_deg: saf_json.get_f64("servo_min_deg")?,
                servo_max_deg: saf_json.get_f64("servo_max_deg")?,
                servo_neutral_deg: saf_json.get_f64("servo_neutral_deg")?,
                min_upright_cos: saf_json.get_f64("min_upright_cos")?,
                bus_timeout_s: saf_json.get_f64("bus_timeout_s")?,
                hard_timeout_s: saf_json.get_f64("hard_timeout_s")?,
                timeout_mode,
                neutral_ramp_rate_rad_s: saf_json.get_f64("neutral_ramp_rate_rad_s")?,
                estop_on_joint_limit: saf_json.get_bool("estop_on_joint_limit")?,
                estop_on_tilt: saf_json.get_bool("estop_on_tilt")?,
                risk_damping_enabled: saf_json.get_bool_or("risk_damping_enabled", false),
                risk_damping_threshold: saf_json.get_f64_or("risk_damping_threshold", 0.65),
                risk_damping_min_scale: saf_json.get_f64_or("risk_damping_min_scale", 0.45),
            };

            let include_path_obs = root.get_bool_or("include_path_obs", frame_size == 55 || frame_size == 69);
            let default_cmd_dim = if frame_size == 71 {
                2
            } else if include_path_obs {
                7
            } else {
                3
            };
            let cmd_dim = root.get_usize_or("cmd_dim", default_cmd_dim);

            let policy_dt_s = root.get_f64("policy_dt_s")?;
            let sensor_dt_s = root.get_f64("sensor_dt_s")?;
            let delta_step_scale = root.get_f64("delta_step_scale")?;
            let obs_clip = root.get_f64_or("obs_clip", 10.0) as f32;
            let vx_max_mm_s = root.get_f64("vx_max_mm_s")?;
            let wz_max_rad_s = root.get_f64("wz_max_rad_s")?;
            let vx_scale_floor = root.get_f64("vx_scale_floor")?;
            let dq_ema_alpha = root.get_f64("dq_ema_alpha")?;
            let vx_scale = vx_scale_floor.max(vx_max_mm_s * 1e-3);
            let wz_scale = 0.10_f64.max(wz_max_rad_s);
            if !(policy_dt_s.is_finite()
                && policy_dt_s > 0.0
                && sensor_dt_s.is_finite()
                && sensor_dt_s > 0.0
                && obs_clip.is_finite()
                && obs_clip > 0.0
                && vx_scale.is_finite()
                && vx_scale > 0.0
                && wz_scale.is_finite()
                && wz_scale > 0.0
                && delta_step_scale.is_finite()
                && delta_step_scale > 0.0)
            {
                return Err(format!(
                    "invalid SWB metadata timing/scale parameter(s): policy_dt_s={policy_dt_s}, sensor_dt_s={sensor_dt_s}, obs_clip={obs_clip}, vx_scale={vx_scale}, wz_scale={wz_scale}, delta_step_scale={delta_step_scale}"
                ));
            }

            SwbMetadata {
                model_type,
                source_schema: root.get_str("source_schema")?.to_string(),
                frame_size,
                history_len,
                action_size,
                est_size,
                risk_size,
                include_q_err: root.get_bool("include_q_err")?,
                include_path_obs,
                cmd_dim,
                tendon_pairing,
                action_mode,
                delta_step_scale,
                mean_bound: root.get_f64("mean_bound")? as f32,
                obs_clip,
                plan_horizon: root.get_usize_or("plan_horizon", 0),
                policy_dt_s,
                sensor_dt_s,
                vx_max_mm_s,
                wz_max_rad_s,
                vx_scale_floor,
                dq_ema_alpha,
                frame_flip,
                angle_scale,
                hardware: hw,
                safety,
                arch: root.get("arch")?.clone(),
                mlp: None,
            }
        };

        let mut tensors = BTreeMap::new();
        for item in root.get("tensors")?.as_array()? {
            let name = item.get_str("name")?.to_string();
            let shape = item.get_usize_vec("shape")?;
            let offset = item.get_usize("offset")?;
            let numel = item.get_usize("numel")?;
            let prod = shape.iter().copied().try_fold(1usize, |a, b| a.checked_mul(b))
                .ok_or_else(|| format!("tensor '{name}' shape overflow"))?;
            if prod != numel {
                return Err(format!("tensor '{name}' numel {numel} != shape product {prod}"));
            }
            let byte_len = numel
                .checked_mul(4)
                .ok_or_else(|| format!("tensor '{name}' byte length overflow"))?;
            let end = offset
                .checked_add(byte_len)
                .ok_or_else(|| format!("tensor '{name}' offset+byte_len overflow"))?;
            if offset % 4 != 0 || end > weights_len {
                return Err(format!("tensor '{name}' out of bounds or unaligned"));
            }
            tensors.insert(name, TensorEntry { shape, offset, numel });
        }

        let weights_blob = raw[weights_offset..weights_offset + weights_len].to_vec();

        Ok(Self {
            meta,
            crc32: stored_crc,
            file_bytes: raw.len(),
            tensors,
            weights_blob,
        })
    }

    pub fn load_tensor(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>, String> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}' in SWB archive"))?;
        if entry.shape != expected_shape {
            return Err(format!(
                "tensor '{name}' shape mismatch: got {:?}, expected {:?}",
                entry.shape, expected_shape
            ));
        }
        let slice = &self.weights_blob[entry.offset..entry.offset + entry.numel * 4];
        let mut out = Vec::with_capacity(entry.numel);
        for chunk in slice.chunks_exact(4) {
            let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !val.is_finite() {
                return Err(format!("non-finite weight in tensor '{name}'"));
            }
            out.push(val);
        }
        Ok(out)
    }

    pub fn total_params(&self) -> usize {
        self.tensors.values().map(|t| t.numel).sum()
    }
}
