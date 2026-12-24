//! Pure-Rust CPU neural building blocks, exact reverse-mode autograd, RunningNorm,
//! tanh-squashed Gaussian policy distributions, `MlpActorCritic`, `EstNetActorCritic`, and AdamW.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::rng::Xoshiro256PlusPlus;

const LN_EPS: f32 = 1e-5;
const LOGSTD_MIN: f32 = -3.0;
const LOGSTD_MAX: f32 = 0.5;
const PAR_ROW_THRESHOLD: usize = 64;

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Activation {
    Silu,
    Elu(f32),
    Tanh,
    Relu,
    Identity,
}

impl Activation {
    pub fn as_str(&self) -> &'static str {
        match self {
            Activation::Silu => "silu",
            Activation::Elu(_) => "elu",
            Activation::Tanh => "tanh",
            Activation::Relu => "relu",
            Activation::Identity => "identity",
        }
    }

    pub fn elu_alpha(&self) -> f32 {
        match self {
            Activation::Elu(a) => *a,
            _ => 1.0,
        }
    }

    #[inline]
    pub fn eval(self, x: f32) -> f32 {
        match self {
            Activation::Silu => x / (1.0 + (-x).exp()),
            Activation::Elu(a) => {
                if x >= 0.0 {
                    x
                } else {
                    a * (x.exp() - 1.0)
                }
            }
            Activation::Tanh => x.tanh(),
            Activation::Relu => x.max(0.0),
            Activation::Identity => x,
        }
    }

    #[inline]
    pub fn deriv_from_preact(self, x: f32) -> f32 {
        match self {
            Activation::Silu => {
                let s = 1.0 / (1.0 + (-x).exp());
                s * (1.0 + x * (1.0 - s))
            }
            Activation::Elu(a) => {
                if x >= 0.0 {
                    1.0
                } else {
                    a * x.exp()
                }
            }
            Activation::Tanh => {
                let t = x.tanh();
                1.0 - t * t
            }
            Activation::Relu => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Activation::Identity => 1.0,
        }
    }

    pub fn forward_vec(self, pre: &[f32]) -> Vec<f32> {
        pre.iter().map(|&x| self.eval(x)).collect()
    }

    pub fn backward_vec(self, pre: &[f32], dy: &[f32]) -> Vec<f32> {
        pre.iter()
            .zip(dy.iter())
            .map(|(&x, &g)| g * self.deriv_from_preact(x))
            .collect()
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Welford FP32 observation normalizer matching `serpworm.rl.models.RunningNorm`.
#[derive(Clone, Debug)]
pub struct RunningNorm {
    pub mean: Vec<f32>,
    pub var: Vec<f32>,
    pub count: f64,
    pub clip: f32,
}

impl RunningNorm {
    pub fn new(dim: usize, eps: f64, clip: f32) -> Self {
        Self {
            mean: vec![0.0; dim],
            var: vec![1.0; dim],
            count: eps.max(1e-8),
            clip,
        }
    }

    pub fn dim(&self) -> usize {
        self.mean.len()
    }

    pub fn inv_std(&self) -> Vec<f32> {
        self.var.iter().map(|&v| 1.0 / v.max(1e-8).sqrt()).collect()
    }

    /// Update running statistics from a flat `[n_samples, dim]` batch.
    pub fn update(&mut self, data: &[f32]) {
        let d = self.mean.len();
        if d == 0 || data.is_empty() {
            return;
        }
        let n = data.len() / d;
        debug_assert_eq!(n * d, data.len());
        if n == 0 {
            return;
        }
        let batch_n = n as f64;
        let total = self.count + batch_n;
        let w = batch_n / total;
        let one_m_w = self.count / total;
        for j in 0..d {
            let mut bm = 0.0_f64;
            for i in 0..n {
                bm += data[i * d + j] as f64;
            }
            bm /= batch_n;
            let mut bv = 0.0_f64;
            for i in 0..n {
                let diff = data[i * d + j] as f64 - bm;
                bv += diff * diff;
            }
            bv /= batch_n;
            let old_m = self.mean[j] as f64;
            let old_v = self.var[j] as f64;
            let delta = bm - old_m;
            let new_m = old_m + delta * w;
            let new_v = (old_v * one_m_w + bv * w + delta * delta * (one_m_w * w)).max(1e-8);
            self.mean[j] = new_m as f32;
            self.var[j] = new_v as f32;
        }
        self.count = total;
    }

    pub fn normalize_flat(&self, data: &[f32]) -> Vec<f32> {
        let d = self.mean.len();
        let inv = self.inv_std();
        let c = self.clip;
        let mut out = vec![0.0_f32; data.len()];
        for (idx, &v) in data.iter().enumerate() {
            let j = idx % d;
            out[idx] = ((v - self.mean[j]) * inv[j]).clamp(-c, c);
        }
        out
    }
}

/// Gram-Schmidt orthogonal matrix initialization with gain (`rows x cols`).
fn init_orthogonal(rows: usize, cols: usize, gain: f32, rng: &mut Xoshiro256PlusPlus) -> Vec<f32> {
    let transposed = rows < cols;
    let m = if transposed { cols } else { rows };
    let n = if transposed { rows } else { cols };
    // Build m x n matrix with orthonormal columns.
    let mut a = vec![0.0_f64; m * n];
    for i in 0..m * n {
        a[i] = rng.next_normal_f32() as f64;
    }
    // Modified Gram-Schmidt across n columns (with deterministic retry if degenerate).
    for c in 0..n {
        for _ in 0..2 {
            for prev in 0..c {
                let mut dot = 0.0_f64;
                for r in 0..m {
                    dot += a[r * n + c] * a[r * n + prev];
                }
                for r in 0..m {
                    a[r * n + c] -= dot * a[r * n + prev];
                }
            }
        }
        let mut norm2 = 0.0_f64;
        for r in 0..m {
            let v = a[r * n + c];
            norm2 += v * v;
        }
        if norm2 < 1e-12 {
            for r in 0..m {
                a[r * n + c] = if r == c { 1.0 } else { 0.0 };
            }
        } else {
            let inv = 1.0 / norm2.sqrt();
            for r in 0..m {
                a[r * n + c] *= inv;
            }
        }
    }
    let mut out = vec![0.0_f32; rows * cols];
    if transposed {
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] = (a[c * n + r] as f32) * gain;
            }
        }
    } else {
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] = (a[r * n + c] as f32) * gain;
            }
        }
    }
    out
}

/// Dense linear layer `y = x @ W^T + b` with exact gradients `W [out_dim, in_dim]`, `b [out_dim]`.
#[derive(Clone, Debug)]
pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub grad_w: Vec<f32>,
    pub grad_b: Vec<f32>,
}

impl Linear {
    pub fn new(in_dim: usize, out_dim: usize, gain: f32, rng: &mut Xoshiro256PlusPlus) -> Self {
        let weight = init_orthogonal(out_dim, in_dim, gain, rng);
        Self {
            in_dim,
            out_dim,
            weight,
            bias: vec![0.0; out_dim],
            grad_w: vec![0.0; out_dim * in_dim],
            grad_b: vec![0.0; out_dim],
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad_w.fill(0.0);
        self.grad_b.fill(0.0);
    }

    pub fn forward(&self, x: &[f32], batch: usize) -> Vec<f32> {
        let in_d = self.in_dim;
        let out_d = self.out_dim;
        debug_assert_eq!(x.len(), batch * in_d);
        let mut y = vec![0.0_f32; batch * out_d];
        let w = &self.weight;
        let b = &self.bias;
        let compute_row = |bi: usize, y_row: &mut [f32]| {
            let x_row = &x[bi * in_d..(bi + 1) * in_d];
            for o in 0..out_d {
                let w_row = &w[o * in_d..(o + 1) * in_d];
                let mut acc = b[o];
                for k in 0..in_d {
                    acc += x_row[k] * w_row[k];
                }
                y_row[o] = acc;
            }
        };
        if batch >= PAR_ROW_THRESHOLD {
            y.par_chunks_mut(out_d)
                .enumerate()
                .for_each(|(bi, yr)| compute_row(bi, yr));
        } else {
            for (bi, yr) in y.chunks_mut(out_d).enumerate() {
                compute_row(bi, yr);
            }
        }
        y
    }

    /// Accumulate `grad_w += dy^T @ x`, `grad_b += sum_b dy`, and return `dx = dy @ W`.
    pub fn backward(&mut self, x: &[f32], dy: &[f32], batch: usize) -> Vec<f32> {
        let in_d = self.in_dim;
        let out_d = self.out_dim;
        debug_assert_eq!(x.len(), batch * in_d);
        debug_assert_eq!(dy.len(), batch * out_d);

        // grad_b & grad_w (parallelize across output rows when large)
        let grad_w = &mut self.grad_w;
        let grad_b = &mut self.grad_b;
        if out_d >= 32 && batch >= PAR_ROW_THRESHOLD {
            grad_w
                .par_chunks_mut(in_d)
                .zip(grad_b.par_iter_mut())
                .enumerate()
                .for_each(|(o, (dw_row, db))| {
                    let mut sb = 0.0_f32;
                    for bi in 0..batch {
                        let g = dy[bi * out_d + o];
                        sb += g;
                        let xr = &x[bi * in_d..(bi + 1) * in_d];
                        for k in 0..in_d {
                            dw_row[k] += g * xr[k];
                        }
                    }
                    *db += sb;
                });
        } else {
            for bi in 0..batch {
                let xr = &x[bi * in_d..(bi + 1) * in_d];
                let dyr = &dy[bi * out_d..(bi + 1) * out_d];
                for o in 0..out_d {
                    let g = dyr[o];
                    grad_b[o] += g;
                    let dw_row = &mut grad_w[o * in_d..(o + 1) * in_d];
                    for k in 0..in_d {
                        dw_row[k] += g * xr[k];
                    }
                }
            }
        }

        // dx = dy @ W
        let mut dx = vec![0.0_f32; batch * in_d];
        let w = &self.weight;
        let compute_dx = |bi: usize, dx_row: &mut [f32]| {
            let dyr = &dy[bi * out_d..(bi + 1) * out_d];
            for o in 0..out_d {
                let g = dyr[o];
                let w_row = &w[o * in_d..(o + 1) * in_d];
                for k in 0..in_d {
                    dx_row[k] += g * w_row[k];
                }
            }
        };
        if batch >= PAR_ROW_THRESHOLD {
            dx.par_chunks_mut(in_d)
                .enumerate()
                .for_each(|(bi, dxr)| compute_dx(bi, dxr));
        } else {
            for (bi, dxr) in dx.chunks_mut(in_d).enumerate() {
                compute_dx(bi, dxr);
            }
        }
        dx
    }

    pub fn param_count(&self) -> usize {
        self.weight.len() + self.bias.len()
    }
}

/// Affine LayerNorm matching `torch.nn.LayerNorm(dim, eps=1e-5)` and `serpworm-deploy-rs`.
#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub dim: usize,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
    pub grad_gamma: Vec<f32>,
    pub grad_beta: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct LayerNormCache {
    pub x_hat: Vec<f32>,
    pub rstd: Vec<f32>,
}

impl LayerNorm {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            gamma: vec![1.0; dim],
            beta: vec![0.0; dim],
            grad_gamma: vec![0.0; dim],
            grad_beta: vec![0.0; dim],
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad_gamma.fill(0.0);
        self.grad_beta.fill(0.0);
    }

    pub fn forward(&self, x: &[f32], batch: usize) -> (Vec<f32>, LayerNormCache) {
        let d = self.dim;
        debug_assert_eq!(x.len(), batch * d);
        let mut y = vec![0.0_f32; batch * d];
        let mut x_hat = vec![0.0_f32; batch * d];
        let mut rstd = vec![0.0_f32; batch];
        let inv_d = 1.0 / (d as f32);
        for bi in 0..batch {
            let xr = &x[bi * d..(bi + 1) * d];
            let mean: f32 = xr.iter().sum::<f32>() * inv_d;
            let var: f32 = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_d;
            let rs = 1.0 / (var + LN_EPS).sqrt();
            rstd[bi] = rs;
            let yr = &mut y[bi * d..(bi + 1) * d];
            let xhr = &mut x_hat[bi * d..(bi + 1) * d];
            for j in 0..d {
                let h = (xr[j] - mean) * rs;
                xhr[j] = h;
                yr[j] = h * self.gamma[j] + self.beta[j];
            }
        }
        (y, LayerNormCache { x_hat, rstd })
    }

    pub fn backward(&mut self, dy: &[f32], cache: &LayerNormCache, batch: usize) -> Vec<f32> {
        let d = self.dim;
        debug_assert_eq!(dy.len(), batch * d);
        let inv_d = 1.0 / (d as f32);
        let mut dx = vec![0.0_f32; batch * d];
        for bi in 0..batch {
            let dyr = &dy[bi * d..(bi + 1) * d];
            let xhr = &cache.x_hat[bi * d..(bi + 1) * d];
            let rs = cache.rstd[bi];
            let mut sum_dyg = 0.0_f32;
            let mut sum_dygh = 0.0_f32;
            for j in 0..d {
                let g = dyr[j];
                self.grad_gamma[j] += g * xhr[j];
                self.grad_beta[j] += g;
                let dyg = g * self.gamma[j];
                sum_dyg += dyg;
                sum_dygh += dyg * xhr[j];
            }
            let dxr = &mut dx[bi * d..(bi + 1) * d];
            for j in 0..d {
                let dyg = dyr[j] * self.gamma[j];
                dxr[j] = rs * (dyg - inv_d * (sum_dyg + xhr[j] * sum_dygh));
            }
        }
        dx
    }

    pub fn param_count(&self) -> usize {
        self.gamma.len() + self.beta.len()
    }
}

/// Left-padded causal 1D convolution matching `serpworm-deploy-rs::CausalConv1dLayer`.
///
/// Weight layout: `[c_out, c_in, kernel]` (identical to PyTorch `nn.Conv1d` & SWB1).
/// Input layout: `[batch, t_in, c_in]`.
/// Output layout: `[batch, t_out, c_out]` when `output_channel_major == false`, or
/// `[batch, c_out, t_out]` when `output_channel_major == true` (matching `EstNetModel`).
#[derive(Clone, Debug)]
pub struct CausalConv1d {
    pub c_in: usize,
    pub c_out: usize,
    pub kernel: usize,
    pub stride: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub grad_w: Vec<f32>,
    pub grad_b: Vec<f32>,
}

impl CausalConv1d {
    pub fn new(
        c_in: usize,
        c_out: usize,
        kernel: usize,
        stride: usize,
        gain: f32,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Self {
        let fan_in = c_in * kernel;
        let weight = init_orthogonal(c_out, fan_in, gain, rng);
        Self {
            c_in,
            c_out,
            kernel,
            stride,
            weight,
            bias: vec![0.0; c_out],
            grad_w: vec![0.0; c_out * c_in * kernel],
            grad_b: vec![0.0; c_out],
        }
    }

    #[inline]
    pub fn out_len(&self, t_in: usize) -> usize {
        let left_pad = self.kernel - 1;
        (t_in + left_pad - self.kernel) / self.stride + 1
    }

    pub fn zero_grad(&mut self) {
        self.grad_w.fill(0.0);
        self.grad_b.fill(0.0);
    }

    pub fn forward(
        &self,
        x: &[f32],
        batch: usize,
        t_in: usize,
        output_channel_major: bool,
    ) -> Vec<f32> {
        let c_in = self.c_in;
        let c_out = self.c_out;
        let k = self.kernel;
        let s = self.stride;
        let left_pad = k - 1;
        let t_out = self.out_len(t_in);
        debug_assert_eq!(x.len(), batch * t_in * c_in);
        let mut y = vec![0.0_f32; batch * t_out * c_out];
        let w = &self.weight;
        let b = &self.bias;
        let compute_env = |bi: usize, y_env: &mut [f32]| {
            let x_env = &x[bi * t_in * c_in..(bi + 1) * t_in * c_in];
            for to in 0..t_out {
                let t_start = (to * s) as isize - left_pad as isize;
                for co in 0..c_out {
                    let mut acc = b[co];
                    let w_co = &w[co * c_in * k..(co + 1) * c_in * k];
                    for ci in 0..c_in {
                        let w_ci = &w_co[ci * k..(ci + 1) * k];
                        for kk in 0..k {
                            let ti = t_start + kk as isize;
                            if ti >= 0 && (ti as usize) < t_in {
                                acc += x_env[(ti as usize) * c_in + ci] * w_ci[kk];
                            }
                        }
                    }
                    if output_channel_major {
                        y_env[co * t_out + to] = acc;
                    } else {
                        y_env[to * c_out + co] = acc;
                    }
                }
            }
        };
        if batch >= 16 {
            y.par_chunks_mut(t_out * c_out)
                .enumerate()
                .for_each(|(bi, ye)| compute_env(bi, ye));
        } else {
            for (bi, ye) in y.chunks_mut(t_out * c_out).enumerate() {
                compute_env(bi, ye);
            }
        }
        y
    }

    pub fn backward(
        &mut self,
        x: &[f32],
        dy: &[f32],
        batch: usize,
        t_in: usize,
        output_channel_major: bool,
    ) -> Vec<f32> {
        let c_in = self.c_in;
        let c_out = self.c_out;
        let k = self.kernel;
        let s = self.stride;
        let left_pad = k - 1;
        let t_out = self.out_len(t_in);
        debug_assert_eq!(x.len(), batch * t_in * c_in);
        debug_assert_eq!(dy.len(), batch * t_out * c_out);

        let mut dx = vec![0.0_f32; batch * t_in * c_in];
        for bi in 0..batch {
            let x_env = &x[bi * t_in * c_in..(bi + 1) * t_in * c_in];
            let dy_env = &dy[bi * t_out * c_out..(bi + 1) * t_out * c_out];
            let dx_env = &mut dx[bi * t_in * c_in..(bi + 1) * t_in * c_in];
            for to in 0..t_out {
                let t_start = (to * s) as isize - left_pad as isize;
                for co in 0..c_out {
                    let g = if output_channel_major {
                        dy_env[co * t_out + to]
                    } else {
                        dy_env[to * c_out + co]
                    };
                    self.grad_b[co] += g;
                    let w_co_base = co * c_in * k;
                    for ci in 0..c_in {
                        let w_ci_base = w_co_base + ci * k;
                        for kk in 0..k {
                            let ti = t_start + kk as isize;
                            if ti >= 0 && (ti as usize) < t_in {
                                let x_idx = (ti as usize) * c_in + ci;
                                self.grad_w[w_ci_base + kk] += g * x_env[x_idx];
                                dx_env[x_idx] += g * self.weight[w_ci_base + kk];
                            }
                        }
                    }
                }
            }
        }
        dx
    }

    pub fn param_count(&self) -> usize {
        self.weight.len() + self.bias.len()
    }
}

/// Exact Gaussian log-probability and gradient w.r.t. `(mean, logstd)`.
#[inline]
pub fn gaussian_log_prob_and_grad(mean: f32, logstd: f32, action: f32) -> (f64, f64, f64) {
    let ls = logstd.clamp(LOGSTD_MIN, LOGSTD_MAX) as f64;
    let std = ls.exp();
    let inv_var = 1.0 / (std * std);
    let diff = action as f64 - mean as f64;
    let logp = -0.5 * (diff * diff * inv_var + 2.0 * ls + std::f64::consts::TAU.ln());
    let d_mean = diff * inv_var;
    let d_logstd = if (LOGSTD_MIN..=LOGSTD_MAX).contains(&logstd) {
        diff * diff * inv_var - 1.0
    } else {
        0.0
    };
    (logp, d_mean, d_logstd)
}

/// Exact tanh-squashed Gaussian log-prob (matching `models.py:_tanh_squashed_log_prob`).
#[inline]
pub fn tanh_squashed_log_prob_and_grad(mean: f32, logstd: f32, latent: f32) -> (f64, f64, f64) {
    let (lp_raw, d_mean, d_logstd) = gaussian_log_prob_and_grad(mean, logstd, latent);
    let u = latent as f64;
    let log_jac = 2.0 * (2.0_f64.ln() - u - softplus_f64(-2.0 * u));
    (lp_raw - log_jac, d_mean, d_logstd)
}

/// Flat-vector AdamW step with global L2 gradient norm clipping.
#[allow(clippy::too_many_arguments)]
pub fn adamw_step_slices(
    params: &mut [&mut [f32]],
    grads: &[&[f32]],
    m: &mut [f32],
    v: &mut [f32],
    step: u64,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    max_grad_norm: f32,
) -> f32 {
    let mut norm2 = 0.0_f64;
    for g in grads {
        for &val in *g {
            norm2 += (val as f64) * (val as f64);
        }
    }
    let gnorm = norm2.sqrt() as f32;
    let scale = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
        max_grad_norm / gnorm.max(1e-12)
    } else {
        1.0
    };
    let t = step.max(1) as i32;
    let inv_bc1 = 1.0 / (1.0 - beta1.powi(t));
    let inv_bc2 = 1.0 / (1.0 - beta2.powi(t));
    let mut off = 0usize;
    for (p_sl, g_sl) in params.iter_mut().zip(grads.iter()) {
        for j in 0..p_sl.len() {
            let idx = off + j;
            let gi = g_sl[j] * scale;
            let mi = beta1 * m[idx] + (1.0 - beta1) * gi;
            let vi = beta2 * v[idx] + (1.0 - beta2) * gi * gi;
            m[idx] = mi;
            v[idx] = vi;
            let mh = mi * inv_bc1;
            let vh = vi * inv_bc2;
            let mut pi = p_sl[j];
            if weight_decay > 0.0 {
                pi *= 1.0 - lr * weight_decay;
            }
            p_sl[j] = pi - lr * mh / (vh.sqrt() + eps);
        }
        off += p_sl.len();
    }
    gnorm
}

/// Owned AdamW state matched to a model's flat parameter layout.
#[derive(Clone, Debug)]
pub struct AdamWState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step: u64,
}

impl AdamWState {
    pub fn new(n_params: usize) -> Self {
        Self {
            m: vec![0.0; n_params],
            v: vec![0.0; n_params],
            step: 0,
        }
    }
}

/// Loss breakdown emitted by one actor-critic PPO backward pass.
#[derive(Copy, Clone, Debug, Default)]
pub struct PpoStepStats {
    pub pg_loss: f32,
    pub vf_loss: f32,
    pub entropy: f32,
    pub approx_kl: f32,
    pub est_loss: f32,
    pub sym_loss: f32,
    pub clip_frac: f32,
}

/// Asymmetric MLP Actor-Critic compatible with `serpworm-deploy-rs::MlpActorModel`.
#[derive(Clone, Debug)]
pub struct MlpActorCritic {
    pub obs_dim: usize,
    pub critic_obs_dim: usize,
    pub act_dim: usize,
    pub hidden_dims: Vec<usize>,
    pub activation: Activation,
    pub output_tanh: bool,
    pub obs_norm: RunningNorm,
    pub actor_layers: Vec<Linear>,
    pub critic_layers: Vec<Linear>,
    pub logstd: Vec<f32>,
    pub grad_logstd: Vec<f32>,
    pub adam: AdamWState,
}

impl MlpActorCritic {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        obs_dim: usize,
        critic_obs_dim: usize,
        act_dim: usize,
        hidden_dims: Vec<usize>,
        activation: Activation,
        output_tanh: bool,
        initial_std: f32,
        seed: u64,
    ) -> Self {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        let gain = 2.0_f32.sqrt();
        let mut actor_layers = Vec::new();
        let mut in_d = obs_dim;
        for &h in &hidden_dims {
            actor_layers.push(Linear::new(in_d, h, gain, &mut rng));
            in_d = h;
        }
        actor_layers.push(Linear::new(in_d, act_dim, 0.01, &mut rng));

        let mut critic_layers = Vec::new();
        let mut cin = critic_obs_dim;
        for &h in &hidden_dims {
            critic_layers.push(Linear::new(cin, h, gain, &mut rng));
            cin = h;
        }
        critic_layers.push(Linear::new(cin, 1, 1.0, &mut rng));

        let logstd = vec![initial_std.clamp(0.05, 1.5).ln(); act_dim];
        let mut model = Self {
            obs_dim,
            critic_obs_dim,
            act_dim,
            hidden_dims,
            activation,
            output_tanh,
            obs_norm: RunningNorm::new(obs_dim, 1e-4, 10.0),
            actor_layers,
            critic_layers,
            logstd,
            grad_logstd: vec![0.0; act_dim],
            adam: AdamWState::new(0),
        };
        model.adam = AdamWState::new(model.num_trainable_params());
        model
    }

    pub fn num_trainable_params(&self) -> usize {
        self.actor_layers
            .iter()
            .map(Linear::param_count)
            .sum::<usize>()
            + self
                .critic_layers
                .iter()
                .map(Linear::param_count)
                .sum::<usize>()
            + self.logstd.len()
    }

    pub fn actor_layer_dims(&self) -> Vec<usize> {
        let mut dims = self.hidden_dims.clone();
        dims.push(self.act_dim);
        dims
    }

    pub fn zero_grad(&mut self) {
        for l in &mut self.actor_layers {
            l.zero_grad();
        }
        for l in &mut self.critic_layers {
            l.zero_grad();
        }
        self.grad_logstd.fill(0.0);
    }

    pub fn forward_actor(
        &self,
        obs_norm: &[f32],
        batch: usize,
    ) -> (Vec<f32>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let mut inputs = Vec::with_capacity(self.actor_layers.len());
        let mut preacts = Vec::with_capacity(self.actor_layers.len());
        let mut cur = obs_norm.to_vec();
        let last = self.actor_layers.len() - 1;
        for (i, layer) in self.actor_layers.iter().enumerate() {
            let z = layer.forward(&cur, batch);
            inputs.push(cur);
            if i < last {
                cur = self.activation.forward_vec(&z);
                preacts.push(z);
            } else {
                preacts.push(Vec::new());
                cur = z;
            }
        }
        (cur, inputs, preacts)
    }

    pub fn forward_critic(
        &self,
        cobs: &[f32],
        batch: usize,
    ) -> (Vec<f32>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let mut inputs = Vec::with_capacity(self.critic_layers.len());
        let mut preacts = Vec::with_capacity(self.critic_layers.len());
        let mut cur = cobs.to_vec();
        let last = self.critic_layers.len() - 1;
        for (i, layer) in self.critic_layers.iter().enumerate() {
            let z = layer.forward(&cur, batch);
            inputs.push(cur);
            if i < last {
                cur = self.activation.forward_vec(&z);
                preacts.push(z);
            } else {
                preacts.push(Vec::new());
                cur = z;
            }
        }
        (cur, inputs, preacts)
    }

    /// Deterministic inference on raw observations (matching `MlpRuntime`).
    pub fn act_deterministic(&self, obs_raw: &[f32], batch: usize) -> Vec<f32> {
        let xn = self.obs_norm.normalize_flat(obs_raw);
        let (mut out, _, _) = self.forward_actor(&xn, batch);
        if self.output_tanh {
            for v in &mut out {
                *v = v.tanh();
            }
        }
        out
    }

    /// Sample actions, stored latents, log-probs, and values for a batch of environments.
    pub fn sample(
        &self,
        obs_raw: &[f32],
        cobs: &[f32],
        batch: usize,
        rng: &mut Xoshiro256PlusPlus,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let xn = self.obs_norm.normalize_flat(obs_raw);
        let (means, _, _) = self.forward_actor(&xn, batch);
        let (vals, _, _) = self.forward_critic(cobs, batch);
        let mut actions = vec![0.0_f32; batch * self.act_dim];
        let mut latents = vec![0.0_f32; batch * self.act_dim];
        let mut logps = vec![0.0_f32; batch];
        for bi in 0..batch {
            let mut lp = 0.0_f64;
            for j in 0..self.act_dim {
                let m = means[bi * self.act_dim + j];
                let ls = self.logstd[j].clamp(LOGSTD_MIN, LOGSTD_MAX);
                let std = ls.exp();
                let u = m + std * rng.next_normal_f32();
                latents[bi * self.act_dim + j] = u;
                actions[bi * self.act_dim + j] = if self.output_tanh { u.tanh() } else { u };
                let (lpi, _, _) = if self.output_tanh {
                    tanh_squashed_log_prob_and_grad(m, ls, u)
                } else {
                    gaussian_log_prob_and_grad(m, ls, u)
                };
                lp += lpi;
            }
            logps[bi] = lp as f32;
        }
        (actions, latents, logps, vals)
    }

    /// Compute PPO loss and accumulate exact gradients across actor, critic, and `logstd`.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_ppo(
        &mut self,
        obs_raw: &[f32],
        cobs: &[f32],
        latents: &[f32],
        old_logps: &[f32],
        advs: &[f32],
        returns: &[f32],
        batch: usize,
        clip_eps: f32,
        value_coef: f32,
        entropy_coef: f32,
    ) -> PpoStepStats {
        let xn = self.obs_norm.normalize_flat(obs_raw);
        let (means, a_in, a_pre) = self.forward_actor(&xn, batch);
        let (vals, c_in, c_pre) = self.forward_critic(cobs, batch);

        let inv_b = 1.0 / (batch.max(1) as f64);
        let mut d_means = vec![0.0_f32; batch * self.act_dim];
        let mut d_vals = vec![0.0_f32; batch];
        let mut stats = PpoStepStats::default();
        let ent_const = 0.5 * (1.0 + std::f64::consts::TAU.ln());

        for bi in 0..batch {
            let mut new_lp = 0.0_f64;
            let mut entropy_i = 0.0_f64;
            for j in 0..self.act_dim {
                let m = means[bi * self.act_dim + j];
                let ls_raw = self.logstd[j];
                let u = latents[bi * self.act_dim + j];
                let (lpj, _, _) = if self.output_tanh {
                    tanh_squashed_log_prob_and_grad(m, ls_raw, u)
                } else {
                    gaussian_log_prob_and_grad(m, ls_raw, u)
                };
                new_lp += lpj;
                entropy_i += ls_raw.clamp(LOGSTD_MIN, LOGSTD_MAX) as f64 + ent_const;
            }
            let log_ratio = (new_lp - old_logps[bi] as f64).clamp(-20.0, 20.0);
            let ratio = log_ratio.exp();
            let adv = advs[bi] as f64;
            let surr1 = ratio * adv;
            let r_clip = ratio.clamp(1.0 - clip_eps as f64, 1.0 + clip_eps as f64);
            let surr2 = r_clip * adv;
            let clipped = (adv >= 0.0 && ratio > 1.0 + clip_eps as f64)
                || (adv < 0.0 && ratio < 1.0 - clip_eps as f64);
            stats.pg_loss -= (surr1.min(surr2) * inv_b) as f32;
            stats.entropy += (entropy_i * inv_b) as f32;
            stats.approx_kl += ((ratio - 1.0 - log_ratio) * inv_b) as f32;
            if clipped {
                stats.clip_frac += inv_b as f32;
            }

            let d_lp = if clipped { 0.0 } else { -ratio * adv * inv_b };
            for j in 0..self.act_dim {
                let m = means[bi * self.act_dim + j];
                let ls_raw = self.logstd[j];
                let u = latents[bi * self.act_dim + j];
                let (_, dm, dl) = if self.output_tanh {
                    tanh_squashed_log_prob_and_grad(m, ls_raw, u)
                } else {
                    gaussian_log_prob_and_grad(m, ls_raw, u)
                };
                d_means[bi * self.act_dim + j] = (d_lp * dm) as f32;
                let d_ent_ls = if (LOGSTD_MIN..=LOGSTD_MAX).contains(&ls_raw) {
                    -(entropy_coef as f64) * inv_b
                } else {
                    0.0
                };
                self.grad_logstd[j] += (d_lp * dl + d_ent_ls) as f32;
            }

            let verr = vals[bi] - returns[bi];
            stats.vf_loss += (0.5 * (verr * verr) as f64 * inv_b) as f32;
            d_vals[bi] = value_coef * verr * inv_b as f32;
        }

        // Backward actor MLP
        let mut grad = d_means;
        let last_a = self.actor_layers.len() - 1;
        for i in (0..self.actor_layers.len()).rev() {
            if i < last_a {
                grad = self.activation.backward_vec(&a_pre[i], &grad);
            }
            grad = self.actor_layers[i].backward(&a_in[i], &grad, batch);
        }

        // Backward critic MLP
        let mut cgrad = d_vals;
        let last_c = self.critic_layers.len() - 1;
        for i in (0..self.critic_layers.len()).rev() {
            if i < last_c {
                cgrad = self.activation.backward_vec(&c_pre[i], &cgrad);
            }
            cgrad = self.critic_layers[i].backward(&c_in[i], &cgrad, batch);
        }
        stats
    }

    pub fn optimizer_step(&mut self, lr: f32, weight_decay: f32, max_grad_norm: f32) -> f32 {
        self.adam.step += 1;
        let step = self.adam.step;
        let mut g_slices: Vec<&[f32]> = Vec::new();
        for l in &self.actor_layers {
            g_slices.push(&l.grad_w);
            g_slices.push(&l.grad_b);
        }
        for l in &self.critic_layers {
            g_slices.push(&l.grad_w);
            g_slices.push(&l.grad_b);
        }
        g_slices.push(&self.grad_logstd);

        // Compute global norm first (avoids simultaneous mutable & immutable borrows).
        let mut norm2 = 0.0_f64;
        for g in &g_slices {
            for &v in *g {
                norm2 += (v as f64) * (v as f64);
            }
        }
        let gnorm = norm2.sqrt() as f32;
        let scale = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
            max_grad_norm / gnorm.max(1e-12)
        } else {
            1.0
        };
        let b1 = 0.9_f32;
        let b2 = 0.999_f32;
        let eps = 1e-8_f32;
        let inv_bc1 = 1.0 / (1.0 - b1.powi(step.max(1) as i32));
        let inv_bc2 = 1.0 / (1.0 - b2.powi(step.max(1) as i32));

        let m = &mut self.adam.m;
        let v = &mut self.adam.v;
        let mut off = 0usize;
        let apply = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], off: &mut usize| {
            for j in 0..p.len() {
                let idx = *off + j;
                let gi = g[j] * scale;
                let mi = b1 * m[idx] + (1.0 - b1) * gi;
                let vi = b2 * v[idx] + (1.0 - b2) * gi * gi;
                m[idx] = mi;
                v[idx] = vi;
                let mut pi = p[j];
                if weight_decay > 0.0 {
                    pi *= 1.0 - lr * weight_decay;
                }
                p[j] = pi - lr * (mi * inv_bc1) / ((vi * inv_bc2).sqrt() + eps);
            }
            *off += p.len();
        };
        for l in &mut self.actor_layers {
            apply(&mut l.weight, &l.grad_w, m, v, &mut off);
            apply(&mut l.bias, &l.grad_b, m, v, &mut off);
        }
        for l in &mut self.critic_layers {
            apply(&mut l.weight, &l.grad_w, m, v, &mut off);
            apply(&mut l.bias, &l.grad_b, m, v, &mut off);
        }
        apply(&mut self.logstd, &self.grad_logstd, m, v, &mut off);
        gnorm
    }
}

/// Apply EstNet target activation matching `serpworm-deploy-rs::activate_est_inplace`.
#[inline]
pub fn activate_est(raw: &[f32], est_dim: usize) -> Vec<f32> {
    let mut out = raw.to_vec();
    for chunk in out.chunks_mut(est_dim) {
        if est_dim == 7 {
            chunk[3] = sigmoid(chunk[3]);
            chunk[4] = chunk[4].tanh();
            chunk[5] = sigmoid(chunk[5]);
            chunk[6] = sigmoid(chunk[6]);
        } else if est_dim == 11 {
            chunk[3] = sigmoid(chunk[3]);
            chunk[4] = chunk[4].tanh();
            for v in &mut chunk[5..11] {
                *v = sigmoid(*v);
            }
        }
    }
    out
}

#[inline]
pub fn activate_est_backward(raw: &[f32], d_act: &[f32], est_dim: usize) -> Vec<f32> {
    let mut d_raw = d_act.to_vec();
    for (r_ch, g_ch) in raw.chunks(est_dim).zip(d_raw.chunks_mut(est_dim)) {
        if est_dim == 7 {
            let s3 = sigmoid(r_ch[3]);
            g_ch[3] *= s3 * (1.0 - s3);
            let t4 = r_ch[4].tanh();
            g_ch[4] *= 1.0 - t4 * t4;
            let s5 = sigmoid(r_ch[5]);
            g_ch[5] *= s5 * (1.0 - s5);
            let s6 = sigmoid(r_ch[6]);
            g_ch[6] *= s6 * (1.0 - s6);
        } else if est_dim == 11 {
            let s3 = sigmoid(r_ch[3]);
            g_ch[3] *= s3 * (1.0 - s3);
            let t4 = r_ch[4].tanh();
            g_ch[4] *= 1.0 - t4 * t4;
            for k in 5..11 {
                let sk = sigmoid(r_ch[k]);
                g_ch[k] *= sk * (1.0 - sk);
            }
        }
    }
    d_raw
}

/// Return type for [`EstNetActorCritic::forward_critic`]: `(values, z0, h0, z1, h1)`.
pub type CriticForwardOut = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// Return type for [`EstNetActorCritic::sample`]: `(actions, latents, logps, values, est)`.
pub type EstNetSampleOut = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// Exact `EstNet` (`ProprioceptiveEstimatorActorCritic`) matching `serpworm-deploy-rs::EstNetModel`.
#[derive(Clone, Debug)]
pub struct EstNetActorCritic {
    pub frame_size: usize,
    pub history_len: usize,
    pub act_dim: usize,
    pub est_dim: usize,
    pub critic_obs_dim: usize,
    pub mean_bound: f32,
    pub est_c1: usize,
    pub est_c2: usize,
    pub act_c1: usize,
    pub act_c2: usize,
    pub est_h1: usize,
    pub est_h2: usize,
    pub act_h1: usize,
    pub act_h2: usize,
    pub t1: usize,
    pub t2: usize,

    pub obs_norm: RunningNorm,
    pub est_tcn_0: CausalConv1d,
    pub est_tcn_2: CausalConv1d,
    pub est_fc0: Linear,
    pub est_ln1: LayerNorm,
    pub est_fc3: Linear,
    pub est_ln4: LayerNorm,
    pub est_fc6: Linear,

    pub act_tcn_0: CausalConv1d,
    pub act_tcn_2: CausalConv1d,
    pub act_fc0: Linear,
    pub act_ln1: LayerNorm,
    pub act_fc3: Linear,
    pub act_ln4: LayerNorm,
    pub act_fc6: Linear,

    pub critic_fc0: Linear,
    pub critic_fc1: Linear,
    pub critic_fc2: Linear,

    pub logstd: Vec<f32>,
    pub grad_logstd: Vec<f32>,
    pub adam: AdamWState,
}

impl EstNetActorCritic {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        frame_size: usize,
        history_len: usize,
        act_dim: usize,
        est_dim: usize,
        critic_obs_dim: usize,
        est_c1: usize,
        est_c2: usize,
        act_c1: usize,
        act_c2: usize,
        est_h1: usize,
        est_h2: usize,
        act_h1: usize,
        act_h2: usize,
        mean_bound: f32,
        initial_std: f32,
        seed: u64,
    ) -> Self {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        let gain = 2.0_f32.sqrt();
        let est_tcn_0 = CausalConv1d::new(frame_size, est_c1, 3, 2, gain, &mut rng);
        let est_tcn_2 = CausalConv1d::new(est_c1, est_c2, 3, 2, gain, &mut rng);
        let t1 = est_tcn_0.out_len(history_len);
        let t2 = est_tcn_2.out_len(t1);
        let est_enc_dim = est_c2 * t2 + frame_size;

        let act_tcn_0 = CausalConv1d::new(frame_size, act_c1, 3, 2, gain, &mut rng);
        let act_tcn_2 = CausalConv1d::new(act_c1, act_c2, 3, 2, gain, &mut rng);
        let act_enc_dim = act_c2 * t2 + frame_size + est_dim;

        let mut model = Self {
            frame_size,
            history_len,
            act_dim,
            est_dim,
            critic_obs_dim,
            mean_bound,
            est_c1,
            est_c2,
            act_c1,
            act_c2,
            est_h1,
            est_h2,
            act_h1,
            act_h2,
            t1,
            t2,
            obs_norm: RunningNorm::new(frame_size, 1e-4, 10.0),
            est_tcn_0,
            est_tcn_2,
            est_fc0: Linear::new(est_enc_dim, est_h1, gain, &mut rng),
            est_ln1: LayerNorm::new(est_h1),
            est_fc3: Linear::new(est_h1, est_h2, gain, &mut rng),
            est_ln4: LayerNorm::new(est_h2),
            est_fc6: Linear::new(est_h2, est_dim, 0.1, &mut rng),
            act_tcn_0,
            act_tcn_2,
            act_fc0: Linear::new(act_enc_dim, act_h1, gain, &mut rng),
            act_ln1: LayerNorm::new(act_h1),
            act_fc3: Linear::new(act_h1, act_h2, gain, &mut rng),
            act_ln4: LayerNorm::new(act_h2),
            act_fc6: Linear::new(act_h2, act_dim, 0.01, &mut rng),
            critic_fc0: Linear::new(critic_obs_dim, 256, gain, &mut rng),
            critic_fc1: Linear::new(256, 256, gain, &mut rng),
            critic_fc2: Linear::new(256, 1, 1.0, &mut rng),
            logstd: vec![initial_std.clamp(0.05, 1.5).ln(); act_dim],
            grad_logstd: vec![0.0; act_dim],
            adam: AdamWState::new(0),
        };
        model.adam = AdamWState::new(model.num_trainable_params());
        model
    }

    pub fn default_v2(
        frame_size: usize,
        history_len: usize,
        act_dim: usize,
        est_dim: usize,
        critic_obs_dim: usize,
        seed: u64,
    ) -> Self {
        Self::new(
            frame_size,
            history_len,
            act_dim,
            est_dim,
            critic_obs_dim,
            64,
            48,
            64,
            48,
            192,
            128,
            256,
            256,
            3.0,
            0.45,
            seed,
        )
    }

    pub fn num_trainable_params(&self) -> usize {
        self.est_tcn_0.param_count()
            + self.est_tcn_2.param_count()
            + self.est_fc0.param_count()
            + self.est_ln1.param_count()
            + self.est_fc3.param_count()
            + self.est_ln4.param_count()
            + self.est_fc6.param_count()
            + self.act_tcn_0.param_count()
            + self.act_tcn_2.param_count()
            + self.act_fc0.param_count()
            + self.act_ln1.param_count()
            + self.act_fc3.param_count()
            + self.act_ln4.param_count()
            + self.act_fc6.param_count()
            + self.critic_fc0.param_count()
            + self.critic_fc1.param_count()
            + self.critic_fc2.param_count()
            + self.logstd.len()
    }

    pub fn zero_grad(&mut self) {
        self.est_tcn_0.zero_grad();
        self.est_tcn_2.zero_grad();
        self.est_fc0.zero_grad();
        self.est_ln1.zero_grad();
        self.est_fc3.zero_grad();
        self.est_ln4.zero_grad();
        self.est_fc6.zero_grad();
        self.act_tcn_0.zero_grad();
        self.act_tcn_2.zero_grad();
        self.act_fc0.zero_grad();
        self.act_ln1.zero_grad();
        self.act_fc3.zero_grad();
        self.act_ln4.zero_grad();
        self.act_fc6.zero_grad();
        self.critic_fc0.zero_grad();
        self.critic_fc1.zero_grad();
        self.critic_fc2.zero_grad();
        self.grad_logstd.fill(0.0);
    }

    fn normalize_seq(&self, seq_raw: &[f32], batch: usize) -> Vec<f32> {
        let f = self.frame_size;
        let h = self.history_len;
        debug_assert_eq!(seq_raw.len(), batch * h * f);
        self.obs_norm.normalize_flat(seq_raw)
    }

    /// Forward pass returning `(means_bounded, est_pred, cache)` for exact autograd.
    pub fn forward_actor_est(
        &self,
        seq_raw: &[f32],
        batch: usize,
    ) -> (Vec<f32>, Vec<f32>, EstNetCache) {
        let f = self.frame_size;
        let h = self.history_len;
        let seq_n = self.normalize_seq(seq_raw, batch);
        let silu = Activation::Silu;

        // 1. EstNet branch
        let e0_pre = self.est_tcn_0.forward(&seq_n, batch, h, false);
        let e0_act = silu.forward_vec(&e0_pre);
        let e2_pre = self.est_tcn_2.forward(&e0_act, batch, self.t1, true);
        let e2_act = silu.forward_vec(&e2_pre);
        let e_flat = self.est_c2 * self.t2;
        let e_enc_dim = e_flat + f;
        let mut e_enc = vec![0.0_f32; batch * e_enc_dim];
        for bi in 0..batch {
            let dst = &mut e_enc[bi * e_enc_dim..(bi + 1) * e_enc_dim];
            dst[..e_flat].copy_from_slice(&e2_act[bi * e_flat..(bi + 1) * e_flat]);
            let latest = (bi * h + (h - 1)) * f;
            dst[e_flat..].copy_from_slice(&seq_n[latest..latest + f]);
        }
        let e_fc0 = self.est_fc0.forward(&e_enc, batch);
        let (e_ln1, e_ln1_c) = self.est_ln1.forward(&e_fc0, batch);
        let e_h1 = silu.forward_vec(&e_ln1);
        let e_fc3 = self.est_fc3.forward(&e_h1, batch);
        let (e_ln4, e_ln4_c) = self.est_ln4.forward(&e_fc3, batch);
        let e_h2 = silu.forward_vec(&e_ln4);
        let est_raw = self.est_fc6.forward(&e_h2, batch);
        let est_pred = activate_est(&est_raw, self.est_dim);

        // 2. Actor branch (consumes detached est_pred during PPO backward)
        let a0_pre = self.act_tcn_0.forward(&seq_n, batch, h, false);
        let a0_act = silu.forward_vec(&a0_pre);
        let a2_pre = self.act_tcn_2.forward(&a0_act, batch, self.t1, true);
        let a2_act = silu.forward_vec(&a2_pre);
        let a_flat = self.act_c2 * self.t2;
        let a_enc_dim = a_flat + f + self.est_dim;
        let mut a_enc = vec![0.0_f32; batch * a_enc_dim];
        for bi in 0..batch {
            let dst = &mut a_enc[bi * a_enc_dim..(bi + 1) * a_enc_dim];
            dst[..a_flat].copy_from_slice(&a2_act[bi * a_flat..(bi + 1) * a_flat]);
            let latest = (bi * h + (h - 1)) * f;
            dst[a_flat..a_flat + f].copy_from_slice(&seq_n[latest..latest + f]);
            dst[a_flat + f..]
                .copy_from_slice(&est_pred[bi * self.est_dim..(bi + 1) * self.est_dim]);
        }
        let a_fc0 = self.act_fc0.forward(&a_enc, batch);
        let (a_ln1, a_ln1_c) = self.act_ln1.forward(&a_fc0, batch);
        let a_h1 = silu.forward_vec(&a_ln1);
        let a_fc3 = self.act_fc3.forward(&a_h1, batch);
        let (a_ln4, a_ln4_c) = self.act_ln4.forward(&a_fc3, batch);
        let a_h2 = silu.forward_vec(&a_ln4);
        let act_raw = self.act_fc6.forward(&a_h2, batch);

        let mb = self.mean_bound;
        let inv_mb = 1.0 / mb;
        let means: Vec<f32> = act_raw.iter().map(|&v| mb * (v * inv_mb).tanh()).collect();

        let cache = EstNetCache {
            seq_n,
            e0_pre,
            e0_act,
            e2_pre,
            e_enc,
            e_ln1,
            e_ln1_c,
            e_h1,
            e_ln4,
            e_ln4_c,
            e_h2,
            est_raw,
            a0_pre,
            a0_act,
            a2_pre,
            a_enc,
            a_ln1,
            a_ln1_c,
            a_h1,
            a_ln4,
            a_ln4_c,
            a_h2,
            act_raw,
        };
        (means, est_pred, cache)
    }

    pub fn forward_critic(&self, cobs: &[f32], batch: usize) -> CriticForwardOut {
        let silu = Activation::Silu;
        let z0 = self.critic_fc0.forward(cobs, batch);
        let h0 = silu.forward_vec(&z0);
        let z1 = self.critic_fc1.forward(&h0, batch);
        let h1 = silu.forward_vec(&z1);
        let v = self.critic_fc2.forward(&h1, batch);
        (v, z0, h0, z1, h1)
    }

    /// Deterministic inference matching `serpworm-deploy-rs::EstNetModel::infer` (`mean.tanh()`).
    pub fn act_deterministic(&self, seq_raw: &[f32], batch: usize) -> (Vec<f32>, Vec<f32>) {
        let (means, est, _) = self.forward_actor_est(seq_raw, batch);
        let actions = means.into_iter().map(|m| m.tanh()).collect();
        (actions, est)
    }

    pub fn sample(
        &self,
        seq_raw: &[f32],
        cobs: &[f32],
        batch: usize,
        rng: &mut Xoshiro256PlusPlus,
    ) -> EstNetSampleOut {
        let (means, est, _) = self.forward_actor_est(seq_raw, batch);
        let (vals, _, _, _, _) = self.forward_critic(cobs, batch);
        let mut actions = vec![0.0_f32; batch * self.act_dim];
        let mut latents = vec![0.0_f32; batch * self.act_dim];
        let mut logps = vec![0.0_f32; batch];
        for bi in 0..batch {
            let mut lp = 0.0_f64;
            for j in 0..self.act_dim {
                let m = means[bi * self.act_dim + j];
                let ls = self.logstd[j].clamp(LOGSTD_MIN, LOGSTD_MAX);
                let std = ls.exp();
                let u = m + std * rng.next_normal_f32();
                latents[bi * self.act_dim + j] = u;
                actions[bi * self.act_dim + j] = u.tanh();
                let (lpi, _, _) = tanh_squashed_log_prob_and_grad(m, ls, u);
                lp += lpi;
            }
            logps[bi] = lp as f32;
        }
        (actions, latents, logps, vals, est)
    }

    fn backward_actor_est_branch(
        &mut self,
        cache: &EstNetCache,
        d_means: &[f32],
        d_est_act: &[f32],
        batch: usize,
    ) {
        let silu = Activation::Silu;
        let mb = self.mean_bound;
        let inv_mb = 1.0 / mb;
        let d_act_raw: Vec<f32> = cache
            .act_raw
            .iter()
            .zip(d_means.iter())
            .map(|(&r, &g)| {
                let t = (r * inv_mb).tanh();
                g * (1.0 - t * t)
            })
            .collect();

        // Backward actor MLP + TCN
        let da_h2 = self.act_fc6.backward(&cache.a_h2, &d_act_raw, batch);
        let da_ln4 = silu.backward_vec(&cache.a_ln4, &da_h2);
        let da_fc3 = self.act_ln4.backward(&da_ln4, &cache.a_ln4_c, batch);
        let da_h1 = self.act_fc3.backward(&cache.a_h1, &da_fc3, batch);
        let da_ln1 = silu.backward_vec(&cache.a_ln1, &da_h1);
        let da_fc0 = self.act_ln1.backward(&da_ln1, &cache.a_ln1_c, batch);
        let da_enc = self.act_fc0.backward(&cache.a_enc, &da_fc0, batch);
        let a_flat = self.act_c2 * self.t2;
        let a_enc_dim = a_flat + self.frame_size + self.est_dim;
        let mut da2_act = vec![0.0_f32; batch * a_flat];
        for bi in 0..batch {
            da2_act[bi * a_flat..(bi + 1) * a_flat]
                .copy_from_slice(&da_enc[bi * a_enc_dim..bi * a_enc_dim + a_flat]);
        }
        let da2_pre = silu.backward_vec(&cache.a2_pre, &da2_act);
        let da0_act = self
            .act_tcn_2
            .backward(&cache.a0_act, &da2_pre, batch, self.t1, true);
        let da0_pre = silu.backward_vec(&cache.a0_pre, &da0_act);
        let _ = self
            .act_tcn_0
            .backward(&cache.seq_n, &da0_pre, batch, self.history_len, false);

        // Backward estimator MLP + TCN (detached from actor loss, pure supervised MSE)
        let d_est_raw = activate_est_backward(&cache.est_raw, d_est_act, self.est_dim);
        let de_h2 = self.est_fc6.backward(&cache.e_h2, &d_est_raw, batch);
        let de_ln4 = silu.backward_vec(&cache.e_ln4, &de_h2);
        let de_fc3 = self.est_ln4.backward(&de_ln4, &cache.e_ln4_c, batch);
        let de_h1 = self.est_fc3.backward(&cache.e_h1, &de_fc3, batch);
        let de_ln1 = silu.backward_vec(&cache.e_ln1, &de_h1);
        let de_fc0 = self.est_ln1.backward(&de_ln1, &cache.e_ln1_c, batch);
        let de_enc = self.est_fc0.backward(&cache.e_enc, &de_fc0, batch);
        let e_flat = self.est_c2 * self.t2;
        let e_enc_dim = e_flat + self.frame_size;
        let mut de2_act = vec![0.0_f32; batch * e_flat];
        for bi in 0..batch {
            de2_act[bi * e_flat..(bi + 1) * e_flat]
                .copy_from_slice(&de_enc[bi * e_enc_dim..bi * e_enc_dim + e_flat]);
        }
        let de2_pre = silu.backward_vec(&cache.e2_pre, &de2_act);
        let de0_act = self
            .est_tcn_2
            .backward(&cache.e0_act, &de2_pre, batch, self.t1, true);
        let de0_pre = silu.backward_vec(&cache.e0_pre, &de0_act);
        let _ = self
            .est_tcn_0
            .backward(&cache.seq_n, &de0_pre, batch, self.history_len, false);
    }

    /// Compute PPO + EstNet supervised MSE + optional Z₂ mirror symmetry loss & exact backward.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_ppo(
        &mut self,
        seq_raw: &[f32],
        cobs: &[f32],
        est_target: &[f32],
        latents: &[f32],
        old_logps: &[f32],
        advs: &[f32],
        returns: &[f32],
        batch: usize,
        clip_eps: f32,
        value_coef: f32,
        entropy_coef: f32,
        est_coef: f32,
        sym_coef: f32,
        mirror_obs: Option<(&[usize], &[f32])>,
        mirror_act: Option<(&[usize], &[f32])>,
    ) -> PpoStepStats {
        let (means, est_pred, cache) = self.forward_actor_est(seq_raw, batch);
        let (vals, cz0, ch0, cz1, ch1) = self.forward_critic(cobs, batch);

        let inv_b = 1.0 / (batch.max(1) as f64);
        let mut d_means = vec![0.0_f32; batch * self.act_dim];
        let mut d_est = vec![0.0_f32; batch * self.est_dim];
        let mut d_vals = vec![0.0_f32; batch];
        let mut stats = PpoStepStats::default();
        let ent_const = 0.5 * (1.0 + std::f64::consts::TAU.ln());

        let est_scale = (est_coef as f64) * inv_b / (self.est_dim.max(1) as f64);
        for bi in 0..batch {
            let mut new_lp = 0.0_f64;
            let mut entropy_i = 0.0_f64;
            for j in 0..self.act_dim {
                let m = means[bi * self.act_dim + j];
                let ls_raw = self.logstd[j];
                let u = latents[bi * self.act_dim + j];
                let (lpj, _, _) = tanh_squashed_log_prob_and_grad(m, ls_raw, u);
                new_lp += lpj;
                entropy_i += ls_raw.clamp(LOGSTD_MIN, LOGSTD_MAX) as f64 + ent_const;
            }
            let log_ratio = (new_lp - old_logps[bi] as f64).clamp(-20.0, 20.0);
            let ratio = log_ratio.exp();
            let adv = advs[bi] as f64;
            let surr1 = ratio * adv;
            let r_clip = ratio.clamp(1.0 - clip_eps as f64, 1.0 + clip_eps as f64);
            let surr2 = r_clip * adv;
            let clipped = (adv >= 0.0 && ratio > 1.0 + clip_eps as f64)
                || (adv < 0.0 && ratio < 1.0 - clip_eps as f64);
            stats.pg_loss -= (surr1.min(surr2) * inv_b) as f32;
            stats.entropy += (entropy_i * inv_b) as f32;
            stats.approx_kl += ((ratio - 1.0 - log_ratio) * inv_b) as f32;
            if clipped {
                stats.clip_frac += inv_b as f32;
            }

            let d_lp = if clipped { 0.0 } else { -ratio * adv * inv_b };
            for j in 0..self.act_dim {
                let m = means[bi * self.act_dim + j];
                let ls_raw = self.logstd[j];
                let u = latents[bi * self.act_dim + j];
                let (_, dm, dl) = tanh_squashed_log_prob_and_grad(m, ls_raw, u);
                d_means[bi * self.act_dim + j] = (d_lp * dm) as f32;
                let d_ent_ls = if (LOGSTD_MIN..=LOGSTD_MAX).contains(&ls_raw) {
                    -(entropy_coef as f64) * inv_b
                } else {
                    0.0
                };
                self.grad_logstd[j] += (d_lp * dl + d_ent_ls) as f32;
            }

            // EstNet supervised MSE
            for k in 0..self.est_dim {
                let idx = bi * self.est_dim + k;
                let err = (est_pred[idx] - est_target[idx]) as f64;
                stats.est_loss += (0.5 * err * err * inv_b / (self.est_dim.max(1) as f64)) as f32;
                d_est[idx] = (err * est_scale) as f32;
            }

            let verr = vals[bi] - returns[bi];
            stats.vf_loss += (0.5 * (verr * verr) as f64 * inv_b) as f32;
            d_vals[bi] = value_coef * verr * inv_b as f32;
        }

        // Optional exact Z2 mirror symmetry equivariance regularizer
        let mut sym_pair: Option<(EstNetCache, Vec<f32>)> = None;
        if sym_coef > 0.0 {
            if let (Some((op, os)), Some((ap, asgn))) = (mirror_obs, mirror_act) {
                let f = self.frame_size;
                let h = self.history_len;
                let mut m_seq = vec![0.0_f32; seq_raw.len()];
                for bi in 0..batch {
                    for ti in 0..h {
                        let base = (bi * h + ti) * f;
                        for j in 0..f {
                            m_seq[base + j] = os[j] * seq_raw[base + op[j]];
                        }
                    }
                }
                let (m_means, _, m_cache) = self.forward_actor_est(&m_seq, batch);
                let mut d_m_means = vec![0.0_f32; batch * self.act_dim];
                let s_scale = (sym_coef as f64) * inv_b / (self.act_dim.max(1) as f64);
                for bi in 0..batch {
                    let base = bi * self.act_dim;
                    for j in 0..self.act_dim {
                        let tgt_m = asgn[j] * means[base + ap[j]];
                        let diff = (m_means[base + j] - tgt_m) as f64;
                        stats.sym_loss +=
                            (0.5 * diff * diff * inv_b / (self.act_dim.max(1) as f64)) as f32;
                        d_m_means[base + j] = (diff * s_scale) as f32;
                        // Backprop to original branch too: d(0.5*(m_mir - s*m_orig)^2)/dm_orig
                        d_means[base + ap[j]] -= (asgn[j] as f64 * diff * s_scale) as f32;
                    }
                }
                sym_pair = Some((m_cache, d_m_means));
            }
        }

        self.backward_actor_est_branch(&cache, &d_means, &d_est, batch);
        if let Some((m_cache, d_m_means)) = sym_pair {
            let zero_est = vec![0.0_f32; batch * self.est_dim];
            self.backward_actor_est_branch(&m_cache, &d_m_means, &zero_est, batch);
        }

        // Backward critic MLP
        let silu = Activation::Silu;
        let dc_h1 = self.critic_fc2.backward(&ch1, &d_vals, batch);
        let dc_z1 = silu.backward_vec(&cz1, &dc_h1);
        let dc_h0 = self.critic_fc1.backward(&ch0, &dc_z1, batch);
        let dc_z0 = silu.backward_vec(&cz0, &dc_h0);
        let _ = self.critic_fc0.backward(cobs, &dc_z0, batch);
        stats
    }

    pub fn optimizer_step(&mut self, lr: f32, weight_decay: f32, max_grad_norm: f32) -> f32 {
        self.adam.step += 1;
        let step = self.adam.step;
        let layers_lin = [
            &self.est_tcn_0.grad_w,
            &self.est_tcn_0.grad_b,
            &self.est_tcn_2.grad_w,
            &self.est_tcn_2.grad_b,
            &self.est_fc0.grad_w,
            &self.est_fc0.grad_b,
            &self.est_ln1.grad_gamma,
            &self.est_ln1.grad_beta,
            &self.est_fc3.grad_w,
            &self.est_fc3.grad_b,
            &self.est_ln4.grad_gamma,
            &self.est_ln4.grad_beta,
            &self.est_fc6.grad_w,
            &self.est_fc6.grad_b,
            &self.act_tcn_0.grad_w,
            &self.act_tcn_0.grad_b,
            &self.act_tcn_2.grad_w,
            &self.act_tcn_2.grad_b,
            &self.act_fc0.grad_w,
            &self.act_fc0.grad_b,
            &self.act_ln1.grad_gamma,
            &self.act_ln1.grad_beta,
            &self.act_fc3.grad_w,
            &self.act_fc3.grad_b,
            &self.act_ln4.grad_gamma,
            &self.act_ln4.grad_beta,
            &self.act_fc6.grad_w,
            &self.act_fc6.grad_b,
            &self.critic_fc0.grad_w,
            &self.critic_fc0.grad_b,
            &self.critic_fc1.grad_w,
            &self.critic_fc1.grad_b,
            &self.critic_fc2.grad_w,
            &self.critic_fc2.grad_b,
            &self.grad_logstd,
        ];
        let mut norm2 = 0.0_f64;
        for g in &layers_lin {
            for &val in *g {
                norm2 += (val as f64) * (val as f64);
            }
        }
        let gnorm = norm2.sqrt() as f32;
        let scale = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
            max_grad_norm / gnorm.max(1e-12)
        } else {
            1.0
        };
        let b1 = 0.9_f32;
        let b2 = 0.999_f32;
        let eps = 1e-8_f32;
        let inv_bc1 = 1.0 / (1.0 - b1.powi(step.max(1) as i32));
        let inv_bc2 = 1.0 / (1.0 - b2.powi(step.max(1) as i32));
        let m = &mut self.adam.m;
        let v = &mut self.adam.v;
        let mut off = 0usize;
        let apply = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], off: &mut usize| {
            for j in 0..p.len() {
                let idx = *off + j;
                let gi = g[j] * scale;
                let mi = b1 * m[idx] + (1.0 - b1) * gi;
                let vi = b2 * v[idx] + (1.0 - b2) * gi * gi;
                m[idx] = mi;
                v[idx] = vi;
                let mut pi = p[j];
                if weight_decay > 0.0 {
                    pi *= 1.0 - lr * weight_decay;
                }
                p[j] = pi - lr * (mi * inv_bc1) / ((vi * inv_bc2).sqrt() + eps);
            }
            *off += p.len();
        };
        apply(
            &mut self.est_tcn_0.weight,
            &self.est_tcn_0.grad_w,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.est_tcn_0.bias,
            &self.est_tcn_0.grad_b,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.est_tcn_2.weight,
            &self.est_tcn_2.grad_w,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.est_tcn_2.bias,
            &self.est_tcn_2.grad_b,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.est_fc0.weight,
            &self.est_fc0.grad_w,
            m,
            v,
            &mut off,
        );
        apply(&mut self.est_fc0.bias, &self.est_fc0.grad_b, m, v, &mut off);
        apply(
            &mut self.est_ln1.gamma,
            &self.est_ln1.grad_gamma,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.est_ln1.beta,
            &self.est_ln1.grad_beta,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.est_fc3.weight,
            &self.est_fc3.grad_w,
            m,
            v,
            &mut off,
        );
        apply(&mut self.est_fc3.bias, &self.est_fc3.grad_b, m, v, &mut off);
        apply(
            &mut self.est_ln4.gamma,
            &self.est_ln4.grad_gamma,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.est_ln4.beta,
            &self.est_ln4.grad_beta,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.est_fc6.weight,
            &self.est_fc6.grad_w,
            m,
            v,
            &mut off,
        );
        apply(&mut self.est_fc6.bias, &self.est_fc6.grad_b, m, v, &mut off);
        apply(
            &mut self.act_tcn_0.weight,
            &self.act_tcn_0.grad_w,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.act_tcn_0.bias,
            &self.act_tcn_0.grad_b,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.act_tcn_2.weight,
            &self.act_tcn_2.grad_w,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.act_tcn_2.bias,
            &self.act_tcn_2.grad_b,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.act_fc0.weight,
            &self.act_fc0.grad_w,
            m,
            v,
            &mut off,
        );
        apply(&mut self.act_fc0.bias, &self.act_fc0.grad_b, m, v, &mut off);
        apply(
            &mut self.act_ln1.gamma,
            &self.act_ln1.grad_gamma,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.act_ln1.beta,
            &self.act_ln1.grad_beta,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.act_fc3.weight,
            &self.act_fc3.grad_w,
            m,
            v,
            &mut off,
        );
        apply(&mut self.act_fc3.bias, &self.act_fc3.grad_b, m, v, &mut off);
        apply(
            &mut self.act_ln4.gamma,
            &self.act_ln4.grad_gamma,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.act_ln4.beta,
            &self.act_ln4.grad_beta,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.act_fc6.weight,
            &self.act_fc6.grad_w,
            m,
            v,
            &mut off,
        );
        apply(&mut self.act_fc6.bias, &self.act_fc6.grad_b, m, v, &mut off);
        apply(
            &mut self.critic_fc0.weight,
            &self.critic_fc0.grad_w,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.critic_fc0.bias,
            &self.critic_fc0.grad_b,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.critic_fc1.weight,
            &self.critic_fc1.grad_w,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.critic_fc1.bias,
            &self.critic_fc1.grad_b,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.critic_fc2.weight,
            &self.critic_fc2.grad_w,
            m,
            v,
            &mut off,
        );
        apply(
            &mut self.critic_fc2.bias,
            &self.critic_fc2.grad_b,
            m,
            v,
            &mut off,
        );
        apply(&mut self.logstd, &self.grad_logstd, m, v, &mut off);
        gnorm
    }
}

#[derive(Clone, Debug)]
pub struct EstNetCache {
    seq_n: Vec<f32>,
    e0_pre: Vec<f32>,
    e0_act: Vec<f32>,
    e2_pre: Vec<f32>,
    e_enc: Vec<f32>,
    e_ln1: Vec<f32>,
    e_ln1_c: LayerNormCache,
    e_h1: Vec<f32>,
    e_ln4: Vec<f32>,
    e_ln4_c: LayerNormCache,
    e_h2: Vec<f32>,
    est_raw: Vec<f32>,
    a0_pre: Vec<f32>,
    a0_act: Vec<f32>,
    a2_pre: Vec<f32>,
    a_enc: Vec<f32>,
    a_ln1: Vec<f32>,
    a_ln1_c: LayerNormCache,
    a_h1: Vec<f32>,
    a_ln4: Vec<f32>,
    a_ln4_c: LayerNormCache,
    a_h2: Vec<f32>,
    act_raw: Vec<f32>,
}
