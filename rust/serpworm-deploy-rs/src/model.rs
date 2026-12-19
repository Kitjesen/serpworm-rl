//! Loaded neural policy models (EstNet, FlexWM v9.0/v9.1, Unified Temporal, and Universal
//! `MlpActorModel` for `FastGpuPPO` / Go2 / G1 / Franka) with pre-allocated zero-malloc workspaces
//! using single-stream 8-row panel AVX2+FMA kernels.

use crate::kernels::{
    build_causal_im2col, causal_conv1d_panel8_silu, causal_out_len, conv1d_from_im2col_panel8_silu,
    elu_inplace, gru_cell_panel8, layer_norm_affine_inplace, layer_norm_affine_silu_inplace,
    layer_norm_no_affine, linear_panel8, pack_conv1d_panel8, pack_linear_panel8, pad8,
    relu_inplace, running_norm_seq, running_norm_vec, sigmoid_f32, sigmoid_inplace, silu_inplace,
    softmax_inplace, tanh_inplace,
};
use crate::safety::{MAX_MLP_ACT_DIM, MAX_MLP_OBS_DIM};
use crate::swb::{MlpActivation, ModelType, SwbArchive, SwbMetadata};

pub const MAX_ACTION_DIM: usize = 32;
pub const MAX_EST_DIM: usize = 16;
pub const MAX_RISK_DIM: usize = 4;
pub const MAX_MLP_LAYERS: usize = 16;
pub const MAX_MLP_HIDDEN_DIM: usize = 4096;

/// Stack-allocated zero-malloc output of a single neural forward pass.
#[derive(Debug, Clone, Copy)]
pub struct InferOutput {
    pub action: [f32; MAX_ACTION_DIM],
    pub action_len: usize,
    pub est: [f32; MAX_EST_DIM],
    pub est_len: usize,
    pub risk: [f32; MAX_RISK_DIM],
    pub risk_len: usize,
}

impl Default for InferOutput {
    fn default() -> Self {
        Self {
            action: [0.0; MAX_ACTION_DIM],
            action_len: 0,
            est: [0.0; MAX_EST_DIM],
            est_len: 0,
            risk: [0.0; MAX_RISK_DIM],
            risk_len: 0,
        }
    }
}

fn pad_vec8(mut v: Vec<f32>) -> Vec<f32> {
    v.resize(pad8(v.len()), 0.0);
    v
}

#[derive(Debug, Clone)]
struct LinearLayer {
    in_dim: usize,
    out_dim: usize,
    w_panel: Vec<f32>, // [pad8(out_dim)/8, in_dim, 8]
    b_pad: Vec<f32>,   // [pad8(out_dim)]
}

impl LinearLayer {
    fn load(swb: &SwbArchive, prefix: &str, in_dim: usize, out_dim: usize) -> Result<Self, String> {
        let weight = swb.load_tensor(&format!("{prefix}.weight"), &[out_dim, in_dim])?;
        let bias = swb.load_tensor(&format!("{prefix}.bias"), &[out_dim])?;
        let (w_panel, _) = pack_linear_panel8(&weight, out_dim, in_dim);
        Ok(Self {
            in_dim,
            out_dim,
            w_panel,
            b_pad: pad_vec8(bias),
        })
    }

    #[inline]
    fn forward(&self, x: &[f32], y: &mut [f32]) {
        linear_panel8(&self.w_panel, &self.b_pad, x, self.out_dim, self.in_dim, y);
    }
}

#[derive(Debug, Clone)]
struct LayerNormLayer {
    dim: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNormLayer {
    fn load(swb: &SwbArchive, prefix: &str, dim: usize) -> Result<Self, String> {
        let weight = swb.load_tensor(&format!("{prefix}.weight"), &[dim])?;
        let bias = swb.load_tensor(&format!("{prefix}.bias"), &[dim])?;
        Ok(Self { dim, weight, bias })
    }

    #[inline]
    fn forward_inplace(&self, x: &mut [f32]) {
        debug_assert_eq!(x.len(), self.dim);
        layer_norm_affine_inplace(x, &self.weight, &self.bias);
    }

    #[inline]
    fn forward_silu_inplace(&self, x: &mut [f32]) {
        debug_assert_eq!(x.len(), self.dim);
        layer_norm_affine_silu_inplace(x, &self.weight, &self.bias);
    }
}

#[derive(Debug, Clone)]
struct CausalConv1dLayer {
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    right_aligned: bool,
    k_in: usize,
    w_panel: Vec<f32>, // [pad8(c_out)/8, k_in, 8]
    b_pad: Vec<f32>,   // [pad8(c_out)]
}

impl CausalConv1dLayer {
    fn load(
        swb: &SwbArchive,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        kernel_size: usize,
        stride: usize,
        right_aligned: bool,
    ) -> Result<Self, String> {
        let w_raw = swb.load_tensor(&format!("{prefix}.weight"), &[c_out, c_in, kernel_size])?;
        let bias = swb.load_tensor(&format!("{prefix}.bias"), &[c_out])?;
        let (w_panel, _) = pack_conv1d_panel8(&w_raw, c_out, c_in, kernel_size);
        Ok(Self {
            c_in,
            c_out,
            kernel_size,
            stride,
            right_aligned,
            k_in: kernel_size * c_in,
            w_panel,
            b_pad: pad_vec8(bias),
        })
    }

    #[inline]
    fn forward_silu(
        &self,
        x_tm: &[f32],
        t_in: usize,
        output_channel_major: bool,
        im2col_scratch: &mut [f32],
        out: &mut [f32],
    ) {
        causal_conv1d_panel8_silu(
            x_tm,
            t_in,
            self.c_in,
            &self.w_panel,
            &self.b_pad,
            self.c_out,
            self.kernel_size,
            self.stride,
            self.right_aligned,
            output_channel_major,
            im2col_scratch,
            out,
        );
    }

    #[inline]
    fn forward_from_im2col_silu(
        &self,
        x_cols: &[f32],
        t_out: usize,
        output_channel_major: bool,
        out: &mut [f32],
    ) {
        conv1d_from_im2col_panel8_silu(
            x_cols,
            t_out,
            self.k_in,
            &self.w_panel,
            &self.b_pad,
            self.c_out,
            output_channel_major,
            out,
        );
    }
}

#[derive(Debug, Clone)]
struct GruCellLayer {
    input_size: usize,
    hidden_size: usize,
    w_ih_panel: Vec<f32>,
    b_ih_pad: Vec<f32>,
    w_hh_panel: Vec<f32>,
    b_hh_pad: Vec<f32>,
}

impl GruCellLayer {
    fn load(swb: &SwbArchive, prefix: &str, input_size: usize, hidden_size: usize) -> Result<Self, String> {
        let h3 = 3 * hidden_size;
        let w_ih = swb.load_tensor(&format!("{prefix}.weight_ih"), &[h3, input_size])?;
        let b_ih = swb.load_tensor(&format!("{prefix}.bias_ih"), &[h3])?;
        let w_hh = swb.load_tensor(&format!("{prefix}.weight_hh"), &[h3, hidden_size])?;
        let b_hh = swb.load_tensor(&format!("{prefix}.bias_hh"), &[h3])?;
        let (w_ih_panel, _) = pack_linear_panel8(&w_ih, h3, input_size);
        let (w_hh_panel, _) = pack_linear_panel8(&w_hh, h3, hidden_size);
        Ok(Self {
            input_size,
            hidden_size,
            w_ih_panel,
            b_ih_pad: pad_vec8(b_ih),
            w_hh_panel,
            b_hh_pad: pad_vec8(b_hh),
        })
    }

    #[inline]
    fn forward(&self, x: &[f32], h: &[f32], gi: &mut [f32], gh: &mut [f32], h_out: &mut [f32]) {
        gru_cell_panel8(
            x,
            h,
            &self.w_ih_panel,
            &self.b_ih_pad,
            &self.w_hh_panel,
            &self.b_hh_pad,
            self.input_size,
            self.hidden_size,
            gi,
            gh,
            h_out,
        );
    }
}

#[derive(Debug, Clone)]
struct ObsNorm {
    mean: Vec<f32>,
    inv_std: Vec<f32>,
    clip: f32,
}

impl ObsNorm {
    fn load(swb: &SwbArchive) -> Result<Self, String> {
        let f = swb.meta.frame_size;
        Ok(Self {
            mean: swb.load_tensor("obs_mean", &[f])?,
            inv_std: swb.load_tensor("obs_inv_std", &[f])?,
            clip: swb.meta.obs_clip,
        })
    }
}

#[inline]
fn activate_est_inplace(raw: &mut [f32]) {
    if raw.len() == 7 {
        raw[3] = sigmoid_f32(raw[3]);
        raw[4] = raw[4].tanh();
        raw[5] = sigmoid_f32(raw[5]);
        raw[6] = sigmoid_f32(raw[6]);
    } else if raw.len() == 11 {
        raw[3] = sigmoid_f32(raw[3]);
        raw[4] = raw[4].tanh();
        for v in raw[5..11].iter_mut() {
            *v = sigmoid_f32(*v);
        }
    }
}

fn validate_common_dims(m: &SwbMetadata, require_pos_mean_bound: bool) -> Result<(), String> {
    if m.history_len == 0 {
        return Err("invalid SWB metadata: history_len must be >= 1".to_string());
    }
    if m.frame_size == 0 {
        return Err("invalid SWB metadata: frame_size must be >= 1".to_string());
    }
    if m.action_size == 0 || m.action_size > MAX_ACTION_DIM {
        return Err(format!(
            "invalid SWB metadata: action_size {} out of range [1, {MAX_ACTION_DIM}]",
            m.action_size
        ));
    }
    if m.est_size > MAX_EST_DIM {
        return Err(format!(
            "invalid SWB metadata: est_size {} exceeds MAX_EST_DIM ({MAX_EST_DIM})",
            m.est_size
        ));
    }
    if m.risk_size > MAX_RISK_DIM {
        return Err(format!(
            "invalid SWB metadata: risk_size {} exceeds MAX_RISK_DIM ({MAX_RISK_DIM})",
            m.risk_size
        ));
    }
    if require_pos_mean_bound && (!m.mean_bound.is_finite() || m.mean_bound <= 0.0) {
        return Err(format!(
            "invalid SWB metadata: mean_bound ({}) must be finite and > 0",
            m.mean_bound
        ));
    }
    if !m.sensor_dt_s.is_finite() || m.sensor_dt_s <= 0.0 {
        return Err(format!(
            "invalid SWB metadata: sensor_dt_s ({}) must be finite and > 0",
            m.sensor_dt_s
        ));
    }
    if !m.policy_dt_s.is_finite() || m.policy_dt_s <= 0.0 {
        return Err(format!(
            "invalid SWB metadata: policy_dt_s ({}) must be finite and > 0",
            m.policy_dt_s
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. EstNet (ProprioceptiveEstimatorActorCritic, 51D / 55D / 65D / 69D)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct EstNetModel {
    frame_size: usize,
    history_len: usize,
    action_size: usize,
    est_size: usize,
    mean_bound: f32,
    t1: usize,
    t2: usize,
    obs_norm: ObsNorm,
    est_tcn_0: CausalConv1dLayer,
    est_tcn_2: CausalConv1dLayer,
    est_fc0: LinearLayer,
    est_ln1: LayerNormLayer,
    est_fc3: LinearLayer,
    est_ln4: LayerNormLayer,
    est_fc6: LinearLayer,
    act_tcn_0: CausalConv1dLayer,
    act_tcn_2: CausalConv1dLayer,
    act_fc0: LinearLayer,
    act_ln1: LayerNormLayer,
    act_fc3: LinearLayer,
    act_ln4: LayerNormLayer,
    act_fc6: LinearLayer,
}

impl EstNetModel {
    pub fn from_swb(swb: &SwbArchive) -> Result<Self, String> {
        let m = &swb.meta;
        validate_common_dims(m, true)?;
        if m.est_size == 0 {
            return Err("invalid EstNet SWB metadata: est_size must be >= 1".to_string());
        }
        let a = &m.arch;
        let f = m.frame_size;
        let h = m.history_len;
        let act = m.action_size;
        let est = m.est_size;

        let est_c1 = a.get_usize_or("est_tcn_c1", 64);
        let est_c2 = a.get_usize_or("est_tcn_c2", 48);
        let act_c1 = a.get_usize_or("actor_tcn_c1", 64);
        let act_c2 = a.get_usize_or("actor_tcn_c2", 48);
        let est_h1 = a.get_usize_or("est_mlp_h1", 192);
        let est_h2 = a.get_usize_or("est_mlp_h2", 128);
        let act_h1 = a.get_usize_or("actor_mlp_h1", 256);
        let act_h2 = a.get_usize_or("actor_mlp_h2", 256);

        let t1 = causal_out_len(h, 3, 2, false);
        let t2 = causal_out_len(t1, 3, 2, false);
        let est_enc_dim = est_c2 * t2 + f;
        let act_enc_dim = act_c2 * t2 + f + est;

        Ok(Self {
            frame_size: f,
            history_len: h,
            action_size: act,
            est_size: est,
            mean_bound: m.mean_bound,
            t1,
            t2,
            obs_norm: ObsNorm::load(swb)?,
            est_tcn_0: CausalConv1dLayer::load(swb, "est_tcn.0", f, est_c1, 3, 2, false)?,
            est_tcn_2: CausalConv1dLayer::load(swb, "est_tcn.2", est_c1, est_c2, 3, 2, false)?,
            est_fc0: LinearLayer::load(swb, "est_mlp.0", est_enc_dim, est_h1)?,
            est_ln1: LayerNormLayer::load(swb, "est_mlp.1", est_h1)?,
            est_fc3: LinearLayer::load(swb, "est_mlp.3", est_h1, est_h2)?,
            est_ln4: LayerNormLayer::load(swb, "est_mlp.4", est_h2)?,
            est_fc6: LinearLayer::load(swb, "est_mlp.6", est_h2, est)?,
            act_tcn_0: CausalConv1dLayer::load(swb, "actor_tcn.0", f, act_c1, 3, 2, false)?,
            act_tcn_2: CausalConv1dLayer::load(swb, "actor_tcn.2", act_c1, act_c2, 3, 2, false)?,
            act_fc0: LinearLayer::load(swb, "actor_mlp.0", act_enc_dim, act_h1)?,
            act_ln1: LayerNormLayer::load(swb, "actor_mlp.1", act_h1)?,
            act_fc3: LinearLayer::load(swb, "actor_mlp.3", act_h1, act_h2)?,
            act_ln4: LayerNormLayer::load(swb, "actor_mlp.4", act_h2)?,
            act_fc6: LinearLayer::load(swb, "actor_mlp.6", act_h2, act)?,
        })
    }

    pub fn infer(&self, obs_seq: &[f32], ws: &mut InferenceWorkspace) -> InferOutput {
        let f = self.frame_size;
        let h = self.history_len;
        running_norm_seq(
            obs_seq,
            &self.obs_norm.mean,
            &self.obs_norm.inv_std,
            self.obs_norm.clip,
            h,
            f,
            &mut ws.seq_n[..h * f],
        );
        let latest_start = (h - 1) * f;

        // Build input im2col ONCE and reuse for both est_tcn_0 and act_tcn_0!
        let (t1, k_in0) = build_causal_im2col(
            &ws.seq_n[..h * f],
            h,
            f,
            3,
            2,
            false,
            &mut ws.im2col_shared,
        );
        debug_assert_eq!(t1, self.t1);

        // 1. EstNet branch
        let c1_e = self.est_tcn_0.c_out;
        let c2_e = self.est_tcn_2.c_out;
        let est_tcn_flat = c2_e * self.t2;
        self.est_tcn_0.forward_from_im2col_silu(
            &ws.im2col_shared[..t1 * k_in0],
            t1,
            false,
            &mut ws.conv_mid[..t1 * c1_e],
        );
        self.est_tcn_2.forward_silu(
            &ws.conv_mid[..t1 * c1_e],
            t1,
            true,
            &mut ws.im2col,
            &mut ws.enc_a[..est_tcn_flat],
        );
        ws.enc_a[est_tcn_flat..est_tcn_flat + f]
            .copy_from_slice(&ws.seq_n[latest_start..latest_start + f]);

        let est_h1 = self.est_fc0.out_dim;
        let est_h2 = self.est_fc3.out_dim;
        self.est_fc0
            .forward(&ws.enc_a[..est_tcn_flat + f], &mut ws.buf_a[..est_h1]);
        self.est_ln1.forward_silu_inplace(&mut ws.buf_a[..est_h1]);

        self.est_fc3
            .forward(&ws.buf_a[..est_h1], &mut ws.buf_b[..est_h2]);
        self.est_ln4.forward_silu_inplace(&mut ws.buf_b[..est_h2]);

        let mut out = InferOutput {
            action_len: self.action_size,
            est_len: self.est_size,
            risk_len: 0,
            ..InferOutput::default()
        };
        self.est_fc6
            .forward(&ws.buf_b[..est_h2], &mut out.est[..self.est_size]);
        activate_est_inplace(&mut out.est[..self.est_size]);

        // 2. Actor branch (reusing hot im2col_shared!)
        let c1_a = self.act_tcn_0.c_out;
        let c2_a = self.act_tcn_2.c_out;
        let act_tcn_flat = c2_a * self.t2;
        self.act_tcn_0.forward_from_im2col_silu(
            &ws.im2col_shared[..t1 * k_in0],
            t1,
            false,
            &mut ws.conv_mid[..t1 * c1_a],
        );
        self.act_tcn_2.forward_silu(
            &ws.conv_mid[..t1 * c1_a],
            t1,
            true,
            &mut ws.im2col,
            &mut ws.enc_a[..act_tcn_flat],
        );
        ws.enc_a[act_tcn_flat..act_tcn_flat + f]
            .copy_from_slice(&ws.seq_n[latest_start..latest_start + f]);
        ws.enc_a[act_tcn_flat + f..act_tcn_flat + f + self.est_size]
            .copy_from_slice(&out.est[..self.est_size]);

        let act_h1 = self.act_fc0.out_dim;
        let act_h2 = self.act_fc3.out_dim;
        self.act_fc0.forward(
            &ws.enc_a[..act_tcn_flat + f + self.est_size],
            &mut ws.buf_a[..act_h1],
        );
        self.act_ln1.forward_silu_inplace(&mut ws.buf_a[..act_h1]);

        self.act_fc3
            .forward(&ws.buf_a[..act_h1], &mut ws.buf_b[..act_h2]);
        self.act_ln4.forward_silu_inplace(&mut ws.buf_b[..act_h2]);

        self.act_fc6
            .forward(&ws.buf_b[..act_h2], &mut out.action[..self.action_size]);
        let mb = self.mean_bound;
        let inv_mb = 1.0 / mb;
        for a in out.action[..self.action_size].iter_mut() {
            let mean = mb * (*a * inv_mb).tanh();
            *a = mean.tanh();
        }
        out
    }
}

// ---------------------------------------------------------------------------
// 2. Unified Temporal (TemporalActorCritic, v3/v5)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TemporalModel {
    frame_size: usize,
    history_len: usize,
    action_size: usize,
    t1: usize,
    t2: usize,
    obs_norm: ObsNorm,
    act_tcn_0: CausalConv1dLayer,
    act_tcn_2: CausalConv1dLayer,
    act_fc0: LinearLayer,
    act_ln1: LayerNormLayer,
    act_fc3: LinearLayer,
    act_ln4: LayerNormLayer,
    act_fc6: LinearLayer,
}

impl TemporalModel {
    pub fn from_swb(swb: &SwbArchive) -> Result<Self, String> {
        let m = &swb.meta;
        validate_common_dims(m, false)?;
        let a = &m.arch;
        let f = m.frame_size;
        let h = m.history_len;
        let act = m.action_size;
        let c1 = a.get_usize_or("actor_tcn_c1", 64);
        let c2 = a.get_usize_or("actor_tcn_c2", 48);
        let h1 = a.get_usize_or("actor_mlp_h1", 256);
        let h2 = a.get_usize_or("actor_mlp_h2", 256);
        let t1 = causal_out_len(h, 3, 2, false);
        let t2 = causal_out_len(t1, 3, 2, false);
        let enc_dim = c2 * t2 + f;
        Ok(Self {
            frame_size: f,
            history_len: h,
            action_size: act,
            t1,
            t2,
            obs_norm: ObsNorm::load(swb)?,
            act_tcn_0: CausalConv1dLayer::load(swb, "actor_tcn.0", f, c1, 3, 2, false)?,
            act_tcn_2: CausalConv1dLayer::load(swb, "actor_tcn.2", c1, c2, 3, 2, false)?,
            act_fc0: LinearLayer::load(swb, "actor_mlp.0", enc_dim, h1)?,
            act_ln1: LayerNormLayer::load(swb, "actor_mlp.1", h1)?,
            act_fc3: LinearLayer::load(swb, "actor_mlp.3", h1, h2)?,
            act_ln4: LayerNormLayer::load(swb, "actor_mlp.4", h2)?,
            act_fc6: LinearLayer::load(swb, "actor_mlp.6", h2, act)?,
        })
    }

    pub fn infer(&self, obs_seq: &[f32], ws: &mut InferenceWorkspace) -> InferOutput {
        let f = self.frame_size;
        let h = self.history_len;
        running_norm_seq(
            obs_seq,
            &self.obs_norm.mean,
            &self.obs_norm.inv_std,
            self.obs_norm.clip,
            h,
            f,
            &mut ws.seq_n[..h * f],
        );
        let latest_start = (h - 1) * f;
        let c1 = self.act_tcn_0.c_out;
        let c2 = self.act_tcn_2.c_out;
        let tcn_flat = c2 * self.t2;

        self.act_tcn_0.forward_silu(
            &ws.seq_n[..h * f],
            h,
            false,
            &mut ws.im2col,
            &mut ws.conv_mid[..self.t1 * c1],
        );
        self.act_tcn_2.forward_silu(
            &ws.conv_mid[..self.t1 * c1],
            self.t1,
            true,
            &mut ws.im2col,
            &mut ws.enc_a[..tcn_flat],
        );
        ws.enc_a[tcn_flat..tcn_flat + f]
            .copy_from_slice(&ws.seq_n[latest_start..latest_start + f]);

        let h1 = self.act_fc0.out_dim;
        let h2 = self.act_fc3.out_dim;
        self.act_fc0
            .forward(&ws.enc_a[..tcn_flat + f], &mut ws.buf_a[..h1]);
        self.act_ln1.forward_silu_inplace(&mut ws.buf_a[..h1]);

        self.act_fc3
            .forward(&ws.buf_a[..h1], &mut ws.buf_b[..h2]);
        self.act_ln4.forward_silu_inplace(&mut ws.buf_b[..h2]);

        let mut out = InferOutput {
            action_len: self.action_size,
            est_len: 0,
            risk_len: 0,
            ..InferOutput::default()
        };
        self.act_fc6
            .forward(&ws.buf_b[..h2], &mut out.action[..self.action_size]);
        tanh_inplace(&mut out.action[..self.action_size]);
        out
    }
}

// ---------------------------------------------------------------------------
// 3. FlexWM v9.0 / v9.1 (ProprioWorldModelActorCritic)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct RawSkipProj {
    frames: usize,
    out_dim: usize,
    fc0: LinearLayer,
    ln1: LayerNormLayer,
}

#[derive(Debug, Clone)]
struct SoftMoEActor {
    in_dim: usize,
    out_dim: usize,
    num_experts: usize,
    stem_dim: usize,
    expert_dim: usize,
    mean_bound: f32,
    in_norm: LayerNormLayer,
    router: LinearLayer,
    stem_fc0: LinearLayer,
    stem_ln1: LayerNormLayer,
    exp_fc1: LinearLayer,
    exp_ln1: LayerNormLayer,
    /// Per-expert panel8 weights (`Vec` of length `num_experts`).
    exp_w_panels: Vec<Vec<f32>>,
    exp_b_pads: Vec<Vec<f32>>,
}

impl SoftMoEActor {
    fn load(
        swb: &SwbArchive,
        in_dim: usize,
        out_dim: usize,
        num_experts: usize,
        stem_dim: usize,
        expert_dim: usize,
        mean_bound: f32,
    ) -> Result<Self, String> {
        let w_raw = swb.load_tensor("actor_moe.w_out", &[num_experts, expert_dim, out_dim])?;
        let b_out = swb.load_tensor("actor_moe.b_out", &[num_experts, out_dim])?;
        let mut exp_w_panels = Vec::with_capacity(num_experts);
        let mut exp_b_pads = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            // Transpose [expert_dim, out_dim] -> [out_dim, expert_dim], then pack_linear_panel8
            let mut wt = vec![0.0f32; out_dim * expert_dim];
            for h in 0..expert_dim {
                for a in 0..out_dim {
                    wt[a * expert_dim + h] = w_raw[(e * expert_dim + h) * out_dim + a];
                }
            }
            let (panel, _) = pack_linear_panel8(&wt, out_dim, expert_dim);
            exp_w_panels.push(panel);
            exp_b_pads.push(pad_vec8(b_out[e * out_dim..(e + 1) * out_dim].to_vec()));
        }
        Ok(Self {
            in_dim,
            out_dim,
            num_experts,
            stem_dim,
            expert_dim,
            mean_bound,
            in_norm: LayerNormLayer::load(swb, "actor_moe.in_norm", in_dim)?,
            router: LinearLayer::load(swb, "actor_moe.router", in_dim, num_experts)?,
            stem_fc0: LinearLayer::load(swb, "actor_moe.stem.0", in_dim, stem_dim)?,
            stem_ln1: LayerNormLayer::load(swb, "actor_moe.stem.1", stem_dim)?,
            exp_fc1: LinearLayer::load(swb, "actor_moe.exp_fc1", stem_dim, num_experts * expert_dim)?,
            exp_ln1: LayerNormLayer::load(swb, "actor_moe.exp_ln1", expert_dim)?,
            exp_w_panels,
            exp_b_pads,
        })
    }
}

#[derive(Debug, Clone)]
pub struct FlexWmModel {
    frame_size: usize,
    history_len: usize,
    action_size: usize,
    est_size: usize,
    risk_size: usize,
    deter_dim: usize,
    latent_dim: usize,
    cmd_dim: usize,
    plan_horizon: usize,
    t1: usize,
    t2: usize,
    ctx_in: usize,
    f_wm_dim: usize,
    actor_in_dim: usize,
    prev_act_start: usize,
    prev_act_end: usize,
    has_prev_act: bool,

    obs_norm: ObsNorm,
    fast_0: CausalConv1dLayer,
    fast_2: CausalConv1dLayer,
    slow_0: CausalConv1dLayer,
    slow_2: CausalConv1dLayer,

    enc_fc0: LinearLayer,
    enc_ln1: LayerNormLayer,
    enc_fc3: LinearLayer,
    enc_ln4: LayerNormLayer,
    init_h_head: LinearLayer,
    latent_fc0: LinearLayer,
    latent_ln1: LayerNormLayer,

    dyn_in_fc0: LinearLayer,
    dyn_in_ln1: LayerNormLayer,
    dyn_gru: GruCellLayer,
    dyn_delta_fc0: LinearLayer,
    dyn_delta_ln1: LayerNormLayer,
    dyn_delta_fc3: LinearLayer,
    dyn_z_norm: LayerNormLayer,

    est_fc0: LinearLayer,
    est_fc2: LinearLayer,
    risk_fc0: LinearLayer,
    risk_fc2: LinearLayer,

    la_fc0: LinearLayer,
    la_ln1: LayerNormLayer,
    la_fc3: LinearLayer,
    la_fc5: LinearLayer,

    raw_skip: Option<RawSkipProj>,
    wm_gate_tanh: Option<Vec<f32>>,
    actor_moe: SoftMoEActor,
}

impl FlexWmModel {
    pub fn from_swb(swb: &SwbArchive) -> Result<Self, String> {
        let m = &swb.meta;
        validate_common_dims(m, true)?;
        if m.est_size == 0 || m.risk_size == 0 {
            return Err("invalid FlexWM SWB metadata: est_size and risk_size must be >= 1".to_string());
        }
        let a = &m.arch;
        let f = m.frame_size;
        let h = m.history_len;
        let act = m.action_size;
        let est = m.est_size;
        let risk = m.risk_size;

        let fast_c1 = a.get_usize_or("fast_c1", 48);
        let fast_c2 = a.get_usize_or("fast_c2", 32);
        let slow_c1 = a.get_usize_or("slow_c1", 24);
        let slow_c2 = a.get_usize_or("slow_c2", 16);
        let enc_h1 = a.get_usize_or("enc_h1", 160);
        let enc_h2 = a.get_usize_or("enc_h2", 128);
        let deter_dim = a.get_usize_or("deter_dim", 64);
        let latent_dim = a.get_usize_or("latent_dim", 24);
        let dyn_in_dim = a.get_usize_or("dyn_in_dim", 96);
        let dyn_delta_dim = a.get_usize_or("dyn_delta_dim", 96);
        let est_h = a.get_usize_or("est_h", 96);
        let risk_h = a.get_usize_or("risk_h", 64);
        let la_h1 = a.get_usize_or("la_h1", 96);
        let la_h2 = a.get_usize_or("la_h2", 64);
        let plan_horizon = a.get_usize_or("plan_horizon", m.plan_horizon);
        let cmd_dim = a.get_usize_or("cmd_dim", m.cmd_dim);
        let raw_skip_frames = a.get_usize_or("raw_skip_frames", 0);
        let raw_skip_dim = if raw_skip_frames > 0 {
            a.get_usize_or("raw_skip_dim", 64)
        } else {
            0
        };
        let use_wm_gate = a.get_bool_or("use_wm_gate", false);
        let num_experts = a.get_usize_or("num_experts", 4);
        let actor_stem_dim = a.get_usize_or("actor_stem_dim", 256);
        let actor_expert_dim = a.get_usize_or("actor_expert_dim", 96);
        if deter_dim == 0 || latent_dim == 0 || num_experts == 0 || actor_stem_dim == 0 || actor_expert_dim == 0 {
            return Err("invalid FlexWM SWB arch: deter_dim, latent_dim, num_experts, actor_stem_dim, actor_expert_dim must be >= 1".to_string());
        }
        if cmd_dim > f {
            return Err(format!("invalid FlexWM SWB arch: cmd_dim ({cmd_dim}) > frame_size ({f})"));
        }

        let t1 = causal_out_len(h, 3, 2, true);
        let t2 = causal_out_len(t1, 3, 2, true);
        let ctx_in = (fast_c2 + slow_c2) * t2 + f;
        let hz_dim = deter_dim + latent_dim;
        let f_wm_dim = latent_dim + risk + est;
        let actor_in_dim = raw_skip_dim + ctx_in + deter_dim + latent_dim + est + f_wm_dim;

        let has_prev_act = f >= act + cmd_dim;
        let prev_act_end = f.saturating_sub(cmd_dim);
        let prev_act_start = prev_act_end.saturating_sub(act);

        let raw_skip = if raw_skip_frames > 0 {
            Some(RawSkipProj {
                frames: raw_skip_frames,
                out_dim: raw_skip_dim,
                fc0: LinearLayer::load(swb, "raw_skip_proj.0", raw_skip_frames * f, raw_skip_dim)?,
                ln1: LayerNormLayer::load(swb, "raw_skip_proj.1", raw_skip_dim)?,
            })
        } else {
            None
        };

        let wm_gate_tanh = if use_wm_gate {
            let mut g = swb.load_tensor("wm_gate", &[f_wm_dim])?;
            tanh_inplace(&mut g);
            Some(g)
        } else {
            None
        };

        Ok(Self {
            frame_size: f,
            history_len: h,
            action_size: act,
            est_size: est,
            risk_size: risk,
            deter_dim,
            latent_dim,
            cmd_dim,
            plan_horizon,
            t1,
            t2,
            ctx_in,
            f_wm_dim,
            actor_in_dim,
            prev_act_start,
            prev_act_end,
            has_prev_act,
            obs_norm: ObsNorm::load(swb)?,
            fast_0: CausalConv1dLayer::load(swb, "context_tcn.fast_branch.0", f, fast_c1, 3, 2, true)?,
            fast_2: CausalConv1dLayer::load(swb, "context_tcn.fast_branch.2", fast_c1, fast_c2, 3, 2, true)?,
            slow_0: CausalConv1dLayer::load(swb, "context_tcn.slow_branch.0", f, slow_c1, 5, 2, true)?,
            slow_2: CausalConv1dLayer::load(swb, "context_tcn.slow_branch.2", slow_c1, slow_c2, 5, 2, true)?,
            enc_fc0: LinearLayer::load(swb, "encoder_trunk.0", ctx_in, enc_h1)?,
            enc_ln1: LayerNormLayer::load(swb, "encoder_trunk.1", enc_h1)?,
            enc_fc3: LinearLayer::load(swb, "encoder_trunk.3", enc_h1, enc_h2)?,
            enc_ln4: LayerNormLayer::load(swb, "encoder_trunk.4", enc_h2)?,
            init_h_head: LinearLayer::load(swb, "init_h_head", enc_h2, deter_dim)?,
            latent_fc0: LinearLayer::load(swb, "latent_head.0", enc_h2, latent_dim)?,
            latent_ln1: LayerNormLayer::load(swb, "latent_head.1", latent_dim)?,
            dyn_in_fc0: LinearLayer::load(swb, "dyn_in_proj.0", latent_dim + act, dyn_in_dim)?,
            dyn_in_ln1: LayerNormLayer::load(swb, "dyn_in_proj.1", dyn_in_dim)?,
            dyn_gru: GruCellLayer::load(swb, "dyn_gru", dyn_in_dim, deter_dim)?,
            dyn_delta_fc0: LinearLayer::load(swb, "dyn_delta.0", deter_dim + latent_dim + act, dyn_delta_dim)?,
            dyn_delta_ln1: LayerNormLayer::load(swb, "dyn_delta.1", dyn_delta_dim)?,
            dyn_delta_fc3: LinearLayer::load(swb, "dyn_delta.3", dyn_delta_dim, latent_dim)?,
            dyn_z_norm: LayerNormLayer::load(swb, "dyn_z_norm", latent_dim)?,
            est_fc0: LinearLayer::load(swb, "est_head.0", hz_dim, est_h)?,
            est_fc2: LinearLayer::load(swb, "est_head.2", est_h, est)?,
            risk_fc0: LinearLayer::load(swb, "risk_head.0", hz_dim, risk_h)?,
            risk_fc2: LinearLayer::load(swb, "risk_head.2", risk_h, risk)?,
            la_fc0: LinearLayer::load(swb, "latent_action_head.0", hz_dim + cmd_dim + act, la_h1)?,
            la_ln1: LayerNormLayer::load(swb, "latent_action_head.1", la_h1)?,
            la_fc3: LinearLayer::load(swb, "latent_action_head.3", la_h1, la_h2)?,
            la_fc5: LinearLayer::load(swb, "latent_action_head.5", la_h2, act)?,
            raw_skip,
            wm_gate_tanh,
            actor_moe: SoftMoEActor::load(
                swb,
                actor_in_dim,
                act,
                num_experts,
                actor_stem_dim,
                actor_expert_dim,
                m.mean_bound,
            )?,
        })
    }

    #[inline]
    fn decode_est(&self, hz: &[f32], hid: &mut [f32], out_est: &mut [f32]) {
        let eh = self.est_fc0.out_dim;
        self.est_fc0.forward(hz, &mut hid[..eh]);
        silu_inplace(&mut hid[..eh]);
        self.est_fc2.forward(&hid[..eh], out_est);
        activate_est_inplace(out_est);
    }

    #[inline]
    fn decode_risk(&self, hz: &[f32], hid: &mut [f32], out_risk: &mut [f32]) {
        let rh = self.risk_fc0.out_dim;
        self.risk_fc0.forward(hz, &mut hid[..rh]);
        silu_inplace(&mut hid[..rh]);
        self.risk_fc2.forward(&hid[..rh], out_risk);
        sigmoid_inplace(out_risk);
    }

    pub fn infer(&self, obs_seq: &[f32], ws: &mut InferenceWorkspace) -> InferOutput {
        let f = self.frame_size;
        let h_len = self.history_len;
        let dh = self.deter_dim;
        let dz = self.latent_dim;
        let hz_dim = dh + dz;

        // 1. RunningNorm
        running_norm_seq(
            obs_seq,
            &self.obs_norm.mean,
            &self.obs_norm.inv_std,
            self.obs_norm.clip,
            h_len,
            f,
            &mut ws.seq_n[..h_len * f],
        );
        let latest_start = (h_len - 1) * f;

        // 2. Multi-scale right-aligned causal TCN -> ctx_enc = [fast_flat, slow_flat, latest_norm]
        let fc1 = self.fast_0.c_out;
        let fc2 = self.fast_2.c_out;
        let sc1 = self.slow_0.c_out;
        let sc2 = self.slow_2.c_out;
        let fast_flat = fc2 * self.t2;
        let slow_flat = sc2 * self.t2;

        self.fast_0.forward_silu(
            &ws.seq_n[..h_len * f],
            h_len,
            false,
            &mut ws.im2col,
            &mut ws.conv_mid[..self.t1 * fc1],
        );
        self.fast_2.forward_silu(
            &ws.conv_mid[..self.t1 * fc1],
            self.t1,
            true,
            &mut ws.im2col,
            &mut ws.enc_a[..fast_flat],
        );
        self.slow_0.forward_silu(
            &ws.seq_n[..h_len * f],
            h_len,
            false,
            &mut ws.im2col,
            &mut ws.conv_mid[..self.t1 * sc1],
        );
        self.slow_2.forward_silu(
            &ws.conv_mid[..self.t1 * sc1],
            self.t1,
            true,
            &mut ws.im2col,
            &mut ws.enc_a[fast_flat..fast_flat + slow_flat],
        );
        ws.enc_a[fast_flat + slow_flat..self.ctx_in]
            .copy_from_slice(&ws.seq_n[latest_start..latest_start + f]);

        // 3. Encoder trunk -> h0, z0
        let eh1 = self.enc_fc0.out_dim;
        let eh2 = self.enc_fc3.out_dim;
        self.enc_fc0
            .forward(&ws.enc_a[..self.ctx_in], &mut ws.buf_a[..eh1]);
        self.enc_ln1.forward_silu_inplace(&mut ws.buf_a[..eh1]);

        self.enc_fc3
            .forward(&ws.buf_a[..eh1], &mut ws.buf_b[..eh2]);
        self.enc_ln4.forward_silu_inplace(&mut ws.buf_b[..eh2]);

        self.init_h_head
            .forward(&ws.buf_b[..eh2], &mut ws.wm_h0[..dh]);
        tanh_inplace(&mut ws.wm_h0[..dh]);

        self.latent_fc0
            .forward(&ws.buf_b[..eh2], &mut ws.wm_z0[..dz]);
        self.latent_ln1.forward_inplace(&mut ws.wm_z0[..dz]);

        ws.wm_hz[..dh].copy_from_slice(&ws.wm_h0[..dh]);
        ws.wm_hz[dh..hz_dim].copy_from_slice(&ws.wm_z0[..dz]);

        let mut out = InferOutput {
            action_len: self.action_size,
            est_len: self.est_size,
            risk_len: self.risk_size,
            ..InferOutput::default()
        };

        // Decode step-0 est0
        self.decode_est(
            &ws.wm_hz[..hz_dim],
            &mut ws.buf_a,
            &mut out.est[..self.est_size],
        );

        // 4. K_plan closed-loop latent anticipation
        if self.plan_horizon > 0 {
            let raw_latest = &obs_seq[latest_start..latest_start + f];
            let cmd_slice = if self.cmd_dim > 0 {
                &raw_latest[f - self.cmd_dim..f]
            } else {
                &[]
            };
            let pa_len = self.action_size;
            if self.has_prev_act {
                ws.wm_pa[..pa_len]
                    .copy_from_slice(&raw_latest[self.prev_act_start..self.prev_act_end]);
            } else {
                ws.wm_pa[..pa_len].fill(0.0);
            }

            ws.wm_h_cur[..dh].copy_from_slice(&ws.wm_h0[..dh]);
            ws.wm_z_cur[..dz].copy_from_slice(&ws.wm_z0[..dz]);
            ws.wm_z_sum[..dz].fill(0.0);
            out.risk[..self.risk_size].fill(f32::NEG_INFINITY);

            let la_h1 = self.la_fc0.out_dim;
            let la_h2 = self.la_fc3.out_dim;
            let din_dim = self.dyn_in_fc0.out_dim;
            let dd_dim = self.dyn_delta_fc0.out_dim;

            for k in 0..self.plan_horizon {
                let mut pos = 0;
                ws.wm_cat[pos..pos + dh].copy_from_slice(&ws.wm_h_cur[..dh]);
                pos += dh;
                ws.wm_cat[pos..pos + dz].copy_from_slice(&ws.wm_z_cur[..dz]);
                pos += dz;
                if self.cmd_dim > 0 {
                    ws.wm_cat[pos..pos + self.cmd_dim].copy_from_slice(cmd_slice);
                    pos += self.cmd_dim;
                }
                ws.wm_cat[pos..pos + pa_len].copy_from_slice(&ws.wm_pa[..pa_len]);
                pos += pa_len;

                self.la_fc0
                    .forward(&ws.wm_cat[..pos], &mut ws.buf_a[..la_h1]);
                self.la_ln1.forward_silu_inplace(&mut ws.buf_a[..la_h1]);
                self.la_fc3
                    .forward(&ws.buf_a[..la_h1], &mut ws.buf_b[..la_h2]);
                silu_inplace(&mut ws.buf_b[..la_h2]);
                self.la_fc5
                    .forward(&ws.buf_b[..la_h2], &mut ws.wm_ak[..pa_len]);
                tanh_inplace(&mut ws.wm_ak[..pa_len]);
                ws.wm_pa[..pa_len].copy_from_slice(&ws.wm_ak[..pa_len]);

                ws.wm_cat[..dz].copy_from_slice(&ws.wm_z_cur[..dz]);
                ws.wm_cat[dz..dz + pa_len].copy_from_slice(&ws.wm_ak[..pa_len]);
                self.dyn_in_fc0
                    .forward(&ws.wm_cat[..dz + pa_len], &mut ws.buf_a[..din_dim]);
                self.dyn_in_ln1.forward_silu_inplace(&mut ws.buf_a[..din_dim]);

                self.dyn_gru.forward(
                    &ws.buf_a[..din_dim],
                    &ws.wm_h_cur[..dh],
                    &mut ws.gru_gi,
                    &mut ws.gru_gh,
                    &mut ws.wm_h_next[..dh],
                );
                ws.wm_h_cur[..dh].copy_from_slice(&ws.wm_h_next[..dh]);

                ws.wm_cat[..dh].copy_from_slice(&ws.wm_h_cur[..dh]);
                ws.wm_cat[dh..dh + dz].copy_from_slice(&ws.wm_z_cur[..dz]);
                ws.wm_cat[dh + dz..dh + dz + pa_len].copy_from_slice(&ws.wm_ak[..pa_len]);
                self.dyn_delta_fc0
                    .forward(&ws.wm_cat[..dh + dz + pa_len], &mut ws.buf_a[..dd_dim]);
                self.dyn_delta_ln1.forward_silu_inplace(&mut ws.buf_a[..dd_dim]);
                self.dyn_delta_fc3
                    .forward(&ws.buf_a[..dd_dim], &mut ws.buf_b[..dz]);
                for i in 0..dz {
                    ws.wm_z_cur[i] += ws.buf_b[i];
                }
                self.dyn_z_norm.forward_inplace(&mut ws.wm_z_cur[..dz]);

                for i in 0..dz {
                    ws.wm_z_sum[i] += ws.wm_z_cur[i];
                }

                ws.wm_hz[..dh].copy_from_slice(&ws.wm_h_cur[..dh]);
                ws.wm_hz[dh..hz_dim].copy_from_slice(&ws.wm_z_cur[..dz]);
                let mut risk_k = [0.0f32; MAX_RISK_DIM];
                self.decode_risk(
                    &ws.wm_hz[..hz_dim],
                    &mut ws.buf_a,
                    &mut risk_k[..self.risk_size],
                );
                for i in 0..self.risk_size {
                    if risk_k[i] > out.risk[i] {
                        out.risk[i] = risk_k[i];
                    }
                }
                if k + 1 == self.plan_horizon {
                    self.decode_est(
                        &ws.wm_hz[..hz_dim],
                        &mut ws.buf_a,
                        &mut ws.wm_est_end[..self.est_size],
                    );
                }
            }

            let inv_k = 1.0f32 / (self.plan_horizon as f32);
            for i in 0..dz {
                ws.wm_fwm[i] = ws.wm_z_sum[i] * inv_k;
            }
            ws.wm_fwm[dz..dz + self.risk_size].copy_from_slice(&out.risk[..self.risk_size]);
            ws.wm_fwm[dz + self.risk_size..self.f_wm_dim]
                .copy_from_slice(&ws.wm_est_end[..self.est_size]);
        } else {
            self.decode_risk(
                &ws.wm_hz[..hz_dim],
                &mut ws.buf_a,
                &mut out.risk[..self.risk_size],
            );
            ws.wm_fwm[..dz].copy_from_slice(&ws.wm_z0[..dz]);
            ws.wm_fwm[dz..dz + self.risk_size].copy_from_slice(&out.risk[..self.risk_size]);
            ws.wm_fwm[dz + self.risk_size..self.f_wm_dim]
                .copy_from_slice(&out.est[..self.est_size]);
        }

        // 5. Optional wm_gate
        if let Some(ref g_tanh) = self.wm_gate_tanh {
            layer_norm_no_affine(&ws.wm_fwm[..self.f_wm_dim], &mut ws.wm_fwm_eff[..self.f_wm_dim]);
            for i in 0..self.f_wm_dim {
                ws.wm_fwm_eff[i] *= g_tanh[i];
            }
        } else {
            ws.wm_fwm_eff[..self.f_wm_dim].copy_from_slice(&ws.wm_fwm[..self.f_wm_dim]);
        }

        // 6. Assemble actor_in = [raw_skip?, ctx_enc, h0, z0, est0, f_wm_eff]
        let mut apos = 0usize;
        if let Some(ref rs) = self.raw_skip {
            let kf = rs.frames;
            if h_len >= kf {
                let start = (h_len - kf) * f;
                rs.fc0
                    .forward(&ws.seq_n[start..h_len * f], &mut ws.actor_in[..rs.out_dim]);
            } else {
                let pad_n = kf - h_len;
                for p in 0..pad_n {
                    ws.wm_raw_win[p * f..(p + 1) * f].copy_from_slice(&ws.seq_n[..f]);
                }
                ws.wm_raw_win[pad_n * f..kf * f].copy_from_slice(&ws.seq_n[..h_len * f]);
                rs.fc0
                    .forward(&ws.wm_raw_win[..kf * f], &mut ws.actor_in[..rs.out_dim]);
            }
            rs.ln1.forward_silu_inplace(&mut ws.actor_in[..rs.out_dim]);
            apos += rs.out_dim;
        }
        ws.actor_in[apos..apos + self.ctx_in].copy_from_slice(&ws.enc_a[..self.ctx_in]);
        apos += self.ctx_in;
        ws.actor_in[apos..apos + dh].copy_from_slice(&ws.wm_h0[..dh]);
        apos += dh;
        ws.actor_in[apos..apos + dz].copy_from_slice(&ws.wm_z0[..dz]);
        apos += dz;
        ws.actor_in[apos..apos + self.est_size].copy_from_slice(&out.est[..self.est_size]);
        apos += self.est_size;
        ws.actor_in[apos..apos + self.f_wm_dim].copy_from_slice(&ws.wm_fwm_eff[..self.f_wm_dim]);
        apos += self.f_wm_dim;
        debug_assert_eq!(apos, self.actor_in_dim);

        // 7. 4-Expert Soft-MoE Actor
        let moe = &self.actor_moe;
        let xn = &mut ws.actor_in[..moe.in_dim];
        moe.in_norm.forward_inplace(xn);

        let e_cnt = moe.num_experts;
        let ed = moe.expert_dim;
        let sd = moe.stem_dim;
        let od = moe.out_dim;

        moe.router.forward(xn, &mut ws.moe_router[..e_cnt]);
        softmax_inplace(&mut ws.moe_router[..e_cnt]);

        moe.stem_fc0.forward(xn, &mut ws.buf_a[..sd]);
        moe.stem_ln1.forward_silu_inplace(&mut ws.buf_a[..sd]);

        moe.exp_fc1
            .forward(&ws.buf_a[..sd], &mut ws.moe_exp[..e_cnt * ed]);

        let raw_mean = &mut out.action[..od];
        raw_mean.fill(0.0);
        for e in 0..e_cnt {
            let slice = &mut ws.moe_exp[e * ed..(e + 1) * ed];
            moe.exp_ln1.forward_silu_inplace(slice);
            let rw = ws.moe_router[e];
            linear_panel8(
                &moe.exp_w_panels[e],
                &moe.exp_b_pads[e],
                slice,
                od,
                ed,
                &mut ws.buf_b[..od],
            );
            for a in 0..od {
                raw_mean[a] += rw * ws.buf_b[a];
            }
        }

        let mb = moe.mean_bound;
        let inv_mb = 1.0 / mb;
        for a in raw_mean.iter_mut() {
            let mean = mb * (*a * inv_mb).tanh();
            *a = mean.tanh();
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Unified PolicyModel + Pre-Allocated Zero-Malloc InferenceWorkspace
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum PolicyModel {
    EstNet(Box<EstNetModel>),
    FlexWm(Box<FlexWmModel>),
    Temporal(Box<TemporalModel>),
}

impl PolicyModel {
    pub fn from_swb(swb: &SwbArchive) -> Result<Self, String> {
        match swb.meta.model_type {
            ModelType::AutonomousEst => Ok(PolicyModel::EstNet(Box::new(EstNetModel::from_swb(swb)?))),
            ModelType::AutonomousFlexWm => Ok(PolicyModel::FlexWm(Box::new(FlexWmModel::from_swb(swb)?))),
            ModelType::UnifiedTemporal => Ok(PolicyModel::Temporal(Box::new(TemporalModel::from_swb(swb)?))),
            ModelType::MlpActor => Err(
                "SWB archive contains 'mlp_actor'; load via MlpActorModel::from_swb or MlpRuntime"
                    .to_string(),
            ),
        }
    }

    pub fn new_workspace(&self) -> InferenceWorkspace {
        match self {
            PolicyModel::EstNet(m) => {
                let f = m.frame_size;
                let h = m.history_len;
                let c1 = m.est_tcn_0.c_out.max(m.act_tcn_0.c_out);
                let c2 = m.est_tcn_2.c_out.max(m.act_tcn_2.c_out);
                let im2col_shared_len = m.t1 * 3 * f;
                let im2col_max = m.t2 * 3 * c1;
                let buf_max = m
                    .est_fc0
                    .out_dim
                    .max(m.est_fc3.out_dim)
                    .max(m.act_fc0.out_dim)
                    .max(m.act_fc3.out_dim)
                    .max(64);
                InferenceWorkspace {
                    seq_n: vec![0.0; h * f],
                    im2col_shared: vec![0.0; im2col_shared_len],
                    im2col: vec![0.0; im2col_max],
                    conv_mid: vec![0.0; m.t1 * c1],
                    enc_a: vec![0.0; c2 * m.t2 + f + m.est_size],
                    buf_a: vec![0.0; buf_max],
                    buf_b: vec![0.0; buf_max],
                    wm_h0: Vec::new(),
                    wm_z0: Vec::new(),
                    wm_hz: Vec::new(),
                    wm_h_cur: Vec::new(),
                    wm_h_next: Vec::new(),
                    wm_z_cur: Vec::new(),
                    wm_z_sum: Vec::new(),
                    wm_pa: Vec::new(),
                    wm_ak: Vec::new(),
                    wm_cat: Vec::new(),
                    wm_est_end: Vec::new(),
                    wm_fwm: Vec::new(),
                    wm_fwm_eff: Vec::new(),
                    wm_raw_win: Vec::new(),
                    gru_gi: Vec::new(),
                    gru_gh: Vec::new(),
                    actor_in: Vec::new(),
                    moe_router: Vec::new(),
                    moe_exp: Vec::new(),
                }
            }
            PolicyModel::Temporal(m) => {
                let f = m.frame_size;
                let h = m.history_len;
                let c1 = m.act_tcn_0.c_out;
                let c2 = m.act_tcn_2.c_out;
                let im2col_max = (m.t1 * 3 * f).max(m.t2 * 3 * c1);
                let buf_max = m.act_fc0.out_dim.max(m.act_fc3.out_dim).max(64);
                InferenceWorkspace {
                    seq_n: vec![0.0; h * f],
                    im2col_shared: Vec::new(),
                    im2col: vec![0.0; im2col_max],
                    conv_mid: vec![0.0; m.t1 * c1],
                    enc_a: vec![0.0; c2 * m.t2 + f],
                    buf_a: vec![0.0; buf_max],
                    buf_b: vec![0.0; buf_max],
                    wm_h0: Vec::new(),
                    wm_z0: Vec::new(),
                    wm_hz: Vec::new(),
                    wm_h_cur: Vec::new(),
                    wm_h_next: Vec::new(),
                    wm_z_cur: Vec::new(),
                    wm_z_sum: Vec::new(),
                    wm_pa: Vec::new(),
                    wm_ak: Vec::new(),
                    wm_cat: Vec::new(),
                    wm_est_end: Vec::new(),
                    wm_fwm: Vec::new(),
                    wm_fwm_eff: Vec::new(),
                    wm_raw_win: Vec::new(),
                    gru_gi: Vec::new(),
                    gru_gh: Vec::new(),
                    actor_in: Vec::new(),
                    moe_router: Vec::new(),
                    moe_exp: Vec::new(),
                }
            }
            PolicyModel::FlexWm(m) => {
                let f = m.frame_size;
                let h = m.history_len;
                let im2col_max = (m.t1 * 3 * f)
                    .max(m.t2 * 3 * m.fast_0.c_out)
                    .max(m.t1 * 5 * f)
                    .max(m.t2 * 5 * m.slow_0.c_out);
                let conv_mid_max = m.t1 * m.fast_0.c_out.max(m.slow_0.c_out);
                let buf_max = m
                    .enc_fc0
                    .out_dim
                    .max(m.enc_fc3.out_dim)
                    .max(m.dyn_in_fc0.out_dim)
                    .max(m.dyn_delta_fc0.out_dim)
                    .max(m.est_fc0.out_dim)
                    .max(m.risk_fc0.out_dim)
                    .max(m.la_fc0.out_dim)
                    .max(m.la_fc3.out_dim)
                    .max(m.latent_dim)
                    .max(m.actor_moe.stem_dim)
                    .max(m.action_size)
                    .max(64);
                let cat_max = (m.deter_dim + m.latent_dim + m.cmd_dim + m.action_size)
                    .max(m.deter_dim + m.latent_dim + m.action_size);
                let raw_win_len = m.raw_skip.as_ref().map(|r| r.frames * f).unwrap_or(0);
                InferenceWorkspace {
                    seq_n: vec![0.0; h * f],
                    im2col_shared: Vec::new(),
                    im2col: vec![0.0; im2col_max],
                    conv_mid: vec![0.0; conv_mid_max],
                    enc_a: vec![0.0; m.ctx_in],
                    buf_a: vec![0.0; buf_max],
                    buf_b: vec![0.0; buf_max],
                    wm_h0: vec![0.0; m.deter_dim],
                    wm_z0: vec![0.0; m.latent_dim],
                    wm_hz: vec![0.0; m.deter_dim + m.latent_dim],
                    wm_h_cur: vec![0.0; m.deter_dim],
                    wm_h_next: vec![0.0; m.deter_dim],
                    wm_z_cur: vec![0.0; m.latent_dim],
                    wm_z_sum: vec![0.0; m.latent_dim],
                    wm_pa: vec![0.0; m.action_size],
                    wm_ak: vec![0.0; m.action_size],
                    wm_cat: vec![0.0; cat_max],
                    wm_est_end: vec![0.0; m.est_size],
                    wm_fwm: vec![0.0; m.f_wm_dim],
                    wm_fwm_eff: vec![0.0; m.f_wm_dim],
                    wm_raw_win: vec![0.0; raw_win_len],
                    gru_gi: vec![0.0; 3 * m.deter_dim],
                    gru_gh: vec![0.0; 3 * m.deter_dim],
                    actor_in: vec![0.0; m.actor_in_dim],
                    moe_router: vec![0.0; m.actor_moe.num_experts],
                    moe_exp: vec![0.0; m.actor_moe.num_experts * m.actor_moe.expert_dim],
                }
            }
        }
    }

    #[inline]
    pub fn infer(&self, obs_seq: &[f32], ws: &mut InferenceWorkspace) -> InferOutput {
        match self {
            PolicyModel::EstNet(m) => m.infer(obs_seq, ws),
            PolicyModel::FlexWm(m) => m.infer(obs_seq, ws),
            PolicyModel::Temporal(m) => m.infer(obs_seq, ws),
        }
    }
}

/// Pre-allocated scratch buffers eliminating ALL heap allocations during `infer()`.
#[derive(Debug, Clone)]
pub struct InferenceWorkspace {
    pub seq_n: Vec<f32>,
    pub im2col_shared: Vec<f32>,
    pub im2col: Vec<f32>,
    pub conv_mid: Vec<f32>,
    pub enc_a: Vec<f32>,
    pub buf_a: Vec<f32>,
    pub buf_b: Vec<f32>,
    pub wm_h0: Vec<f32>,
    pub wm_z0: Vec<f32>,
    pub wm_hz: Vec<f32>,
    pub wm_h_cur: Vec<f32>,
    pub wm_h_next: Vec<f32>,
    pub wm_z_cur: Vec<f32>,
    pub wm_z_sum: Vec<f32>,
    pub wm_pa: Vec<f32>,
    pub wm_ak: Vec<f32>,
    pub wm_cat: Vec<f32>,
    pub wm_est_end: Vec<f32>,
    pub wm_fwm: Vec<f32>,
    pub wm_fwm_eff: Vec<f32>,
    pub wm_raw_win: Vec<f32>,
    pub gru_gi: Vec<f32>,
    pub gru_gh: Vec<f32>,
    pub actor_in: Vec<f32>,
    pub moe_router: Vec<f32>,
    pub moe_exp: Vec<f32>,
}

// ---------------------------------------------------------------------------
// 4. Universal MlpActorModel (FastGpuPPO / AsymmetricActorCritic: Go2 / G1 / Franka / etc.)
// ---------------------------------------------------------------------------

/// Pre-allocated zero-malloc scratch workspace for `MlpActorModel::infer()`.
#[derive(Debug, Clone)]
pub struct MlpWorkspace {
    pub obs_normed: Vec<f32>,
    pub buf_a: Vec<f32>,
    pub buf_b: Vec<f32>,
}

/// Arbitrary-depth, arbitrary-DoF MLP actor with optional `FastRunningNorm`, exact
/// `ELU`/`SiLU`/`Tanh`/`ReLU` activations, and optional output `tanh` squashing.
#[derive(Debug, Clone)]
pub struct MlpActorModel {
    pub obs_dim: usize,
    pub act_dim: usize,
    pub layer_dims: Vec<usize>,
    pub activation: MlpActivation,
    pub elu_alpha: f32,
    pub output_tanh: bool,
    obs_norm: Option<ObsNorm>,
    layers: Vec<LinearLayer>,
    max_width: usize,
}

impl MlpActorModel {
    pub fn from_swb(swb: &SwbArchive) -> Result<Self, String> {
        if swb.meta.model_type != ModelType::MlpActor {
            return Err(format!(
                "expected model_type 'mlp_actor', got '{}'",
                swb.meta.model_type.as_str()
            ));
        }
        let mlp = swb
            .meta
            .mlp
            .as_ref()
            .ok_or_else(|| "missing MlpMetadata in SWB archive".to_string())?;

        if mlp.obs_dim == 0 || mlp.obs_dim > MAX_MLP_OBS_DIM {
            return Err(format!(
                "invalid mlp_actor obs_dim {} (expected 1..={MAX_MLP_OBS_DIM})",
                mlp.obs_dim
            ));
        }
        if mlp.act_dim == 0 || mlp.act_dim > MAX_MLP_ACT_DIM {
            return Err(format!(
                "invalid mlp_actor act_dim {} (expected 1..={MAX_MLP_ACT_DIM})",
                mlp.act_dim
            ));
        }
        if mlp.layer_dims.is_empty() || mlp.layer_dims.len() > MAX_MLP_LAYERS {
            return Err(format!(
                "invalid mlp_actor layer count {} (expected 1..={MAX_MLP_LAYERS})",
                mlp.layer_dims.len()
            ));
        }
        if *mlp.layer_dims.last().unwrap() != mlp.act_dim {
            return Err(format!(
                "mlp_actor final layer dim {} != act_dim {}",
                mlp.layer_dims.last().unwrap(),
                mlp.act_dim
            ));
        }
        if !mlp.elu_alpha.is_finite() {
            return Err(format!("non-finite elu_alpha ({})", mlp.elu_alpha));
        }
        if !mlp.obs_clip.is_finite() || mlp.obs_clip <= 0.0 {
            return Err(format!("invalid obs_clip ({}): must be finite and > 0", mlp.obs_clip));
        }

        let obs_norm = if mlp.normalize_obs {
            Some(ObsNorm {
                mean: swb.load_tensor("obs_mean", &[mlp.obs_dim])?,
                inv_std: swb.load_tensor("obs_inv_std", &[mlp.obs_dim])?,
                clip: mlp.obs_clip,
            })
        } else {
            None
        };

        let mut layers = Vec::with_capacity(mlp.layer_dims.len());
        let mut in_dim = mlp.obs_dim;
        let mut max_width = mlp.act_dim;
        for (idx, &out_dim) in mlp.layer_dims.iter().enumerate() {
            if out_dim == 0 || out_dim > MAX_MLP_HIDDEN_DIM {
                return Err(format!(
                    "invalid mlp_actor layer {idx} width {out_dim} (expected 1..={MAX_MLP_HIDDEN_DIM})"
                ));
            }
            layers.push(LinearLayer::load(swb, &format!("mlp.{idx}"), in_dim, out_dim)?);
            if out_dim > max_width {
                max_width = out_dim;
            }
            in_dim = out_dim;
        }

        Ok(Self {
            obs_dim: mlp.obs_dim,
            act_dim: mlp.act_dim,
            layer_dims: mlp.layer_dims.clone(),
            activation: mlp.activation,
            elu_alpha: mlp.elu_alpha,
            output_tanh: mlp.output_tanh,
            obs_norm,
            layers,
            max_width,
        })
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn has_obs_norm(&self) -> bool {
        self.obs_norm.is_some()
    }

    pub fn new_workspace(&self) -> MlpWorkspace {
        MlpWorkspace {
            obs_normed: vec![0.0f32; self.obs_dim],
            buf_a: vec![0.0f32; self.max_width],
            buf_b: vec![0.0f32; self.max_width],
        }
    }

    #[inline]
    fn apply_activation(&self, buf: &mut [f32]) {
        match self.activation {
            MlpActivation::Elu => elu_inplace(buf, self.elu_alpha),
            MlpActivation::Silu => silu_inplace(buf),
            MlpActivation::Tanh => tanh_inplace(buf),
            MlpActivation::Relu => relu_inplace(buf),
            MlpActivation::Identity => {}
        }
    }

    /// Zero-allocation FP32 forward pass writing `act_dim` actions into `out_action`.
    pub fn infer(&self, obs: &[f32], ws: &mut MlpWorkspace, out_action: &mut [f32]) {
        assert_eq!(obs.len(), self.obs_dim, "MlpActorModel obs length mismatch");
        assert_eq!(out_action.len(), self.act_dim, "MlpActorModel out_action length mismatch");
        assert!(ws.obs_normed.len() >= self.obs_dim, "MlpWorkspace obs_normed too short");
        assert!(ws.buf_a.len() >= self.max_width, "MlpWorkspace buf_a too short");
        assert!(ws.buf_b.len() >= self.max_width, "MlpWorkspace buf_b too short");

        let x_in: &[f32] = if let Some(ref norm) = self.obs_norm {
            running_norm_vec(
                obs,
                &norm.mean,
                &norm.inv_std,
                norm.clip,
                &mut ws.obs_normed[..self.obs_dim],
            );
            &ws.obs_normed[..self.obs_dim]
        } else {
            obs
        };

        let n_layers = self.layers.len();
        if n_layers == 1 {
            self.layers[0].forward(x_in, out_action);
        } else {
            let d0 = self.layers[0].out_dim;
            self.layers[0].forward(x_in, &mut ws.buf_a[..d0]);
            self.apply_activation(&mut ws.buf_a[..d0]);

            let mut in_is_a = true;
            let mut prev_d = d0;
            for layer in &self.layers[1..n_layers - 1] {
                let cur_d = layer.out_dim;
                if in_is_a {
                    layer.forward(&ws.buf_a[..prev_d], &mut ws.buf_b[..cur_d]);
                    self.apply_activation(&mut ws.buf_b[..cur_d]);
                } else {
                    layer.forward(&ws.buf_b[..prev_d], &mut ws.buf_a[..cur_d]);
                    self.apply_activation(&mut ws.buf_a[..cur_d]);
                }
                in_is_a = !in_is_a;
                prev_d = cur_d;
            }

            let head = &self.layers[n_layers - 1];
            if in_is_a {
                head.forward(&ws.buf_a[..prev_d], out_action);
            } else {
                head.forward(&ws.buf_b[..prev_d], out_action);
            }
        }

        if self.output_tanh {
            tanh_inplace(out_action);
        }
    }
}
