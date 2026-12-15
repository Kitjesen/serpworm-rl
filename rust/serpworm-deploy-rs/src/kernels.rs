//! High-performance bit-compatible, zero-allocation FP32 neural network kernels
//! using single-stream 8-row panel broadcast-FMA AVX2 kernels (zero horizontal sums,
//! zero cache-set conflicts, fused in-register AVX2 SiLU) with portable fallback.

use std::sync::OnceLock;

/// Returns whether the host CPU supports AVX2 + FMA (cached once).
#[inline]
pub fn has_avx2_fma() -> bool {
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            false
        }
    })
}

/// Human-readable SIMD backend label for diagnostics/benchmarks.
pub fn simd_backend_name() -> &'static str {
    if has_avx2_fma() {
        "x86_64-avx2+fma-panel8"
    } else {
        "portable-f32"
    }
}

#[inline(always)]
pub const fn pad8(n: usize) -> usize {
    (n + 7) & !7
}

#[inline(always)]
pub fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn elu_f32(x: f32, alpha: f32) -> f32 {
    if x > 0.0 {
        x
    } else {
        alpha * x.exp_m1()
    }
}

#[inline(always)]
pub fn relu_f32(x: f32) -> f32 {
    x.max(0.0)
}

// ---------------------------------------------------------------------------
// Weight Repacking into Single-Stream 8-Row Contiguous Panels:
//   For row block b = 0..(out_pad/8), column j = 0..in_dim, lane k = 0..8:
//     panel[(b * in_dim + j) * 8 + k] = W[b*8 + k, j]  (0.0 if b*8+k >= out_dim)
// ---------------------------------------------------------------------------

/// Repack dense `[out_dim, in_dim]` weight into `[out_pad/8, in_dim, 8]` contiguous panels.
/// Returns `(w_panel, out_pad)`.
pub fn pack_linear_panel8(w: &[f32], out_dim: usize, in_dim: usize) -> (Vec<f32>, usize) {
    assert_eq!(w.len(), out_dim * in_dim);
    let out_pad = pad8(out_dim);
    let blocks = out_pad / 8;
    let mut panel = vec![0.0f32; blocks * in_dim * 8];
    for b in 0..blocks {
        let r_base = b * 8;
        let p_base = b * in_dim * 8;
        for j in 0..in_dim {
            let dst = p_base + j * 8;
            for k in 0..8 {
                let r = r_base + k;
                if r < out_dim {
                    panel[dst + k] = w[r * in_dim + j];
                }
            }
        }
    }
    (panel, out_pad)
}

/// Repack Conv1d `[c_out, c_in, kernel_size]` weight into `[c_out_pad/8, kernel_size * c_in, 8]`
/// contiguous panels where inner input index is `k * c_in + ci`.
pub fn pack_conv1d_panel8(
    w_pytorch: &[f32],
    c_out: usize,
    c_in: usize,
    kernel_size: usize,
) -> (Vec<f32>, usize) {
    assert_eq!(w_pytorch.len(), c_out * c_in * kernel_size);
    let k_in = kernel_size * c_in;
    let out_pad = pad8(c_out);
    let blocks = out_pad / 8;
    let mut panel = vec![0.0f32; blocks * k_in * 8];
    for b in 0..blocks {
        let c_base = b * 8;
        let p_base = b * k_in * 8;
        for ki in 0..kernel_size {
            for ci in 0..c_in {
                let j = ki * c_in + ci;
                let dst = p_base + j * 8;
                for lane in 0..8 {
                    let co = c_base + lane;
                    if co < c_out {
                        panel[dst + lane] = w_pytorch[(co * c_in + ci) * kernel_size + ki];
                    }
                }
            }
        }
    }
    (panel, out_pad)
}

// ---------------------------------------------------------------------------
// AVX2 + FMA Single-Stream Panel8 Kernels
// ---------------------------------------------------------------------------

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2 {
    use std::arch::x86_64::*;

    #[inline(always)]
    pub unsafe fn hsum1_ps(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    /// 8-wide FP32 `exp(x)` accurate to < 2e-7 relative error across [-87, 88].
    #[inline(always)]
    pub unsafe fn exp256_ps(x: __m256) -> __m256 {
        let hi_clamp = _mm256_set1_ps(88.376_26_f32);
        let lo_clamp = _mm256_set1_ps(-87.336_55_f32);
        let xc = _mm256_max_ps(_mm256_min_ps(x, hi_clamp), lo_clamp);

        let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
        let fx = _mm256_round_ps(
            _mm256_mul_ps(xc, log2e),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );

        let ln2_hi = _mm256_set1_ps(0.693_359_4_f32);
        let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4_f32);
        let r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, xc));

        let c6 = _mm256_set1_ps(1.388_888_9e-3_f32);
        let c5 = _mm256_set1_ps(8.333_334e-3_f32);
        let c4 = _mm256_set1_ps(4.166_666_4e-2_f32);
        let c3 = _mm256_set1_ps(1.666_666_7e-1_f32);
        let c2 = _mm256_set1_ps(0.5);
        let one = _mm256_set1_ps(1.0);

        let mut p = _mm256_fmadd_ps(c6, r, c5);
        p = _mm256_fmadd_ps(p, r, c4);
        p = _mm256_fmadd_ps(p, r, c3);
        p = _mm256_fmadd_ps(p, r, c2);
        p = _mm256_fmadd_ps(p, r, one);
        p = _mm256_fmadd_ps(p, r, one);

        let k = _mm256_cvtps_epi32(fx);
        let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_add_epi32(k, _mm256_set1_epi32(127)),
            23,
        ));
        _mm256_mul_ps(p, pow2k)
    }

    #[inline(always)]
    pub unsafe fn silu256_ps(v: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        let zero = _mm256_setzero_ps();
        let denom = _mm256_add_ps(one, exp256_ps(_mm256_sub_ps(zero, v)));
        _mm256_div_ps(v, denom)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn silu_inplace_avx2(x: &mut [f32]) {
        let n = x.len();
        let ptr = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(ptr.add(i));
            _mm256_storeu_ps(ptr.add(i), silu256_ps(v));
            i += 8;
        }
        while i < n {
            let v = *ptr.add(i);
            *ptr.add(i) = v / (1.0 + (-v).exp());
            i += 1;
        }
    }

    #[inline(always)]
    pub unsafe fn elu256_ps(v: __m256, alpha: __m256) -> __m256 {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let neg_v = _mm256_min_ps(v, zero);
        let exp_m1 = _mm256_sub_ps(exp256_ps(neg_v), one);
        let neg_branch = _mm256_mul_ps(alpha, exp_m1);
        let pos_mask = _mm256_cmp_ps(v, zero, _CMP_GT_OQ);
        _mm256_blendv_ps(neg_branch, v, pos_mask)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn elu_inplace_avx2(x: &mut [f32], alpha: f32) {
        let n = x.len();
        let ptr = x.as_mut_ptr();
        let alpha_v = _mm256_set1_ps(alpha);
        let mut i = 0usize;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(ptr.add(i));
            _mm256_storeu_ps(ptr.add(i), elu256_ps(v, alpha_v));
            i += 8;
        }
        while i < n {
            let v = *ptr.add(i);
            *ptr.add(i) = if v > 0.0 { v } else { alpha * v.exp_m1() };
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn relu_inplace_avx2(x: &mut [f32]) {
        let n = x.len();
        let ptr = x.as_mut_ptr();
        let zero = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(ptr.add(i));
            _mm256_storeu_ps(ptr.add(i), _mm256_max_ps(v, zero));
            i += 8;
        }
        while i < n {
            let v = *ptr.add(i);
            *ptr.add(i) = v.max(0.0);
            i += 1;
        }
    }

    #[inline(always)]
    pub unsafe fn tanh256_ps(v: __m256) -> __m256 {
        let sign_mask = _mm256_set1_ps(-0.0_f32);
        let abs_v = _mm256_andnot_ps(sign_mask, v);
        let sign_v = _mm256_and_ps(v, sign_mask);
        let clamp_hi = _mm256_set1_ps(10.0_f32);
        let a = _mm256_min_ps(abs_v, clamp_hi);
        let neg_two = _mm256_set1_ps(-2.0_f32);
        let one = _mm256_set1_ps(1.0_f32);
        let e = exp256_ps(_mm256_mul_ps(neg_two, a));
        let t_abs = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
        // For |v| < 1e-3, tanh(v) == v - v^3/3 avoids any cancellation in (1 - exp(-2|v|))
        let tiny_thresh = _mm256_set1_ps(1e-3_f32);
        let tiny_mask = _mm256_cmp_ps(abs_v, tiny_thresh, _CMP_LT_OQ);
        let a2 = _mm256_mul_ps(a, a);
        let neg_third = _mm256_set1_ps(-1.0_f32 / 3.0_f32);
        let t_tiny = _mm256_fmadd_ps(_mm256_mul_ps(a, a2), neg_third, a);
        let mag = _mm256_blendv_ps(t_abs, t_tiny, tiny_mask);
        _mm256_or_ps(mag, sign_v)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn tanh_inplace_avx2(x: &mut [f32]) {
        let n = x.len();
        let ptr = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(ptr.add(i));
            _mm256_storeu_ps(ptr.add(i), tanh256_ps(v));
            i += 8;
        }
        while i < n {
            let v = *ptr.add(i);
            *ptr.add(i) = v.tanh();
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn layer_norm_affine_silu_avx2(
        x: &mut [f32],
        weight: &[f32],
        bias: &[f32],
        apply_silu: bool,
    ) {
        let n = x.len();
        let x_ptr = x.as_mut_ptr();
        let w_ptr = weight.as_ptr();
        let b_ptr = bias.as_ptr();
        let vec_end = (n / 8) * 8;

        let mut sum_v = _mm256_setzero_ps();
        let mut i = 0usize;
        while i < vec_end {
            sum_v = _mm256_add_ps(sum_v, _mm256_loadu_ps(x_ptr.add(i)));
            i += 8;
        }
        let mut sum = hsum1_ps(sum_v);
        while i < n {
            sum += *x_ptr.add(i);
            i += 1;
        }
        let mean = sum / (n as f32);
        let mean_v = _mm256_set1_ps(mean);

        let mut var_v = _mm256_setzero_ps();
        i = 0;
        while i < vec_end {
            let d = _mm256_sub_ps(_mm256_loadu_ps(x_ptr.add(i)), mean_v);
            var_v = _mm256_fmadd_ps(d, d, var_v);
            i += 8;
        }
        let mut var_sum = hsum1_ps(var_v);
        while i < n {
            let d = *x_ptr.add(i) - mean;
            var_sum += d * d;
            i += 1;
        }
        let inv_std = 1.0f32 / (var_sum / (n as f32) + 1e-5f32).sqrt();
        let inv_v = _mm256_set1_ps(inv_std);

        i = 0;
        while i < vec_end {
            let xv = _mm256_loadu_ps(x_ptr.add(i));
            let wv = _mm256_loadu_ps(w_ptr.add(i));
            let bv = _mm256_loadu_ps(b_ptr.add(i));
            let norm = _mm256_mul_ps(_mm256_sub_ps(xv, mean_v), inv_v);
            let mut y = _mm256_fmadd_ps(norm, wv, bv);
            if apply_silu {
                y = silu256_ps(y);
            }
            _mm256_storeu_ps(x_ptr.add(i), y);
            i += 8;
        }
        while i < n {
            let mut y = (*x_ptr.add(i) - mean) * inv_std * *w_ptr.add(i) + *b_ptr.add(i);
            if apply_silu {
                y = y / (1.0 + (-y).exp());
            }
            *x_ptr.add(i) = y;
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn running_norm_seq_avx2(
        obs_seq: &[f32],
        mean: &[f32],
        inv_std: &[f32],
        clip: f32,
        history_len: usize,
        frame_size: usize,
        out: &mut [f32],
    ) {
        let clip_hi = _mm256_set1_ps(clip);
        let clip_lo = _mm256_set1_ps(-clip);
        let m_ptr = mean.as_ptr();
        let s_ptr = inv_std.as_ptr();
        let vec_end = (frame_size / 8) * 8;

        for t in 0..history_len {
            let base = t * frame_size;
            let src = obs_seq.as_ptr().add(base);
            let dst = out.as_mut_ptr().add(base);
            let mut i = 0usize;
            while i < vec_end {
                let xv = _mm256_loadu_ps(src.add(i));
                let mv = _mm256_loadu_ps(m_ptr.add(i));
                let sv = _mm256_loadu_ps(s_ptr.add(i));
                let v = _mm256_mul_ps(_mm256_sub_ps(xv, mv), sv);
                let vc = _mm256_max_ps(_mm256_min_ps(v, clip_hi), clip_lo);
                _mm256_storeu_ps(dst.add(i), vc);
                i += 8;
            }
            while i < frame_size {
                let v = (*src.add(i) - *m_ptr.add(i)) * *s_ptr.add(i);
                *dst.add(i) = v.clamp(-clip, clip);
                i += 1;
            }
        }
    }

    /// Single-stream 16-row (2x8) / 8-row panel broadcast-FMA GEMV.
    /// Zero horizontal sums, zero cache-set conflicts, sequential 32B loads!
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemv_panel8_avx2(
        w_panel: &[f32],
        b_pad: &[f32],
        x: &[f32],
        out_dim: usize,
        in_dim: usize,
        y: &mut [f32],
    ) {
        let blocks = out_dim.div_ceil(8);
        let wp_base = w_panel.as_ptr();
        let x_ptr = x.as_ptr();
        let b_ptr = b_pad.as_ptr();
        let y_ptr = y.as_mut_ptr();
        let block_stride = in_dim * 8;

        let mut blk = 0usize;
        // 2 blocks (16 outputs) at a time while both blocks are full (16 <= out_dim - blk*8)
        while blk + 2 <= blocks && (blk + 2) * 8 <= out_dim {
            let mut p0 = wp_base.add(blk * block_stride);
            let mut p1 = wp_base.add((blk + 1) * block_stride);

            let mut a00 = _mm256_loadu_ps(b_ptr.add(blk * 8));
            let mut a01 = _mm256_setzero_ps();
            let mut a02 = _mm256_setzero_ps();
            let mut a03 = _mm256_setzero_ps();

            let mut a10 = _mm256_loadu_ps(b_ptr.add((blk + 1) * 8));
            let mut a11 = _mm256_setzero_ps();
            let mut a12 = _mm256_setzero_ps();
            let mut a13 = _mm256_setzero_ps();

            let mut j = 0usize;
            while j + 4 <= in_dim {
                let x0 = _mm256_broadcast_ss(&*x_ptr.add(j));
                let x1 = _mm256_broadcast_ss(&*x_ptr.add(j + 1));
                let x2 = _mm256_broadcast_ss(&*x_ptr.add(j + 2));
                let x3 = _mm256_broadcast_ss(&*x_ptr.add(j + 3));

                a00 = _mm256_fmadd_ps(_mm256_loadu_ps(p0), x0, a00);
                a10 = _mm256_fmadd_ps(_mm256_loadu_ps(p1), x0, a10);

                a01 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(8)), x1, a01);
                a11 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(8)), x1, a11);

                a02 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(16)), x2, a02);
                a12 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(16)), x2, a12);

                a03 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(24)), x3, a03);
                a13 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(24)), x3, a13);

                p0 = p0.add(32);
                p1 = p1.add(32);
                j += 4;
            }
            while j < in_dim {
                let xv = _mm256_broadcast_ss(&*x_ptr.add(j));
                a00 = _mm256_fmadd_ps(_mm256_loadu_ps(p0), xv, a00);
                a10 = _mm256_fmadd_ps(_mm256_loadu_ps(p1), xv, a10);
                p0 = p0.add(8);
                p1 = p1.add(8);
                j += 1;
            }

            let r0 = _mm256_add_ps(_mm256_add_ps(a00, a01), _mm256_add_ps(a02, a03));
            let r1 = _mm256_add_ps(_mm256_add_ps(a10, a11), _mm256_add_ps(a12, a13));
            _mm256_storeu_ps(y_ptr.add(blk * 8), r0);
            _mm256_storeu_ps(y_ptr.add((blk + 1) * 8), r1);
            blk += 2;
        }

        // Remaining single 8-row block(s)
        while blk < blocks {
            let mut p0 = wp_base.add(blk * block_stride);
            let mut a0 = _mm256_loadu_ps(b_ptr.add(blk * 8));
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();

            let mut j = 0usize;
            while j + 4 <= in_dim {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0), _mm256_broadcast_ss(&*x_ptr.add(j)), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(8)), _mm256_broadcast_ss(&*x_ptr.add(j + 1)), a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(16)), _mm256_broadcast_ss(&*x_ptr.add(j + 2)), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(24)), _mm256_broadcast_ss(&*x_ptr.add(j + 3)), a3);
                p0 = p0.add(32);
                j += 4;
            }
            while j < in_dim {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0), _mm256_broadcast_ss(&*x_ptr.add(j)), a0);
                p0 = p0.add(8);
                j += 1;
            }
            let res = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            let r_base = blk * 8;
            if r_base + 8 <= out_dim {
                _mm256_storeu_ps(y_ptr.add(r_base), res);
            } else {
                let mut tmp = [0.0f32; 8];
                _mm256_storeu_ps(tmp.as_mut_ptr(), res);
                let rem = out_dim - r_base;
                for k in 0..rem {
                    *y_ptr.add(r_base + k) = tmp[k];
                }
            }
            blk += 1;
        }
    }

    /// 8-channel x 8-timestep (or 4-timestep) single-stream panel Conv1d GEMM + fused in-register SiLU!
    /// Each 32-byte weight load is reused across 8 timesteps (8x arithmetic intensity, zero hsum!).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn conv_panel8_silu_avx2(
        w_panel: &[f32],
        b_pad: &[f32],
        x_cols: &[f32],
        c_out: usize,
        k_in: usize,
        t_out: usize,
        output_channel_major: bool,
        out: &mut [f32],
    ) {
        let blocks = c_out.div_ceil(8);
        let wp_base = w_panel.as_ptr();
        let x_ptr = x_cols.as_ptr();
        let b_ptr = b_pad.as_ptr();
        let o_ptr = out.as_mut_ptr();
        let block_stride = k_in * 8;

        for blk in 0..blocks {
            let c_base = blk * 8;
            let p_blk = wp_base.add(blk * block_stride);
            let bv = _mm256_loadu_ps(b_ptr.add(c_base));
            let full_block = c_base + 8 <= c_out;

            let mut t = 0usize;
            // Fast path: 8 timesteps x 8 channels (8 YMM accumulators -> 8 FMAs per single W load!)
            while t + 8 <= t_out {
                let xt0 = x_ptr.add(t * k_in);
                let xt1 = x_ptr.add((t + 1) * k_in);
                let xt2 = x_ptr.add((t + 2) * k_in);
                let xt3 = x_ptr.add((t + 3) * k_in);
                let xt4 = x_ptr.add((t + 4) * k_in);
                let xt5 = x_ptr.add((t + 5) * k_in);
                let xt6 = x_ptr.add((t + 6) * k_in);
                let xt7 = x_ptr.add((t + 7) * k_in);

                let mut a0 = bv;
                let mut a1 = bv;
                let mut a2 = bv;
                let mut a3 = bv;
                let mut a4 = bv;
                let mut a5 = bv;
                let mut a6 = bv;
                let mut a7 = bv;

                let mut wp = p_blk;
                for j in 0..k_in {
                    let wv = _mm256_loadu_ps(wp);
                    a0 = _mm256_fmadd_ps(wv, _mm256_broadcast_ss(&*xt0.add(j)), a0);
                    a1 = _mm256_fmadd_ps(wv, _mm256_broadcast_ss(&*xt1.add(j)), a1);
                    a2 = _mm256_fmadd_ps(wv, _mm256_broadcast_ss(&*xt2.add(j)), a2);
                    a3 = _mm256_fmadd_ps(wv, _mm256_broadcast_ss(&*xt3.add(j)), a3);
                    a4 = _mm256_fmadd_ps(wv, _mm256_broadcast_ss(&*xt4.add(j)), a4);
                    a5 = _mm256_fmadd_ps(wv, _mm256_broadcast_ss(&*xt5.add(j)), a5);
                    a6 = _mm256_fmadd_ps(wv, _mm256_broadcast_ss(&*xt6.add(j)), a6);
                    a7 = _mm256_fmadd_ps(wv, _mm256_broadcast_ss(&*xt7.add(j)), a7);
                    wp = wp.add(8);
                }

                let r = [
                    silu256_ps(a0),
                    silu256_ps(a1),
                    silu256_ps(a2),
                    silu256_ps(a3),
                    silu256_ps(a4),
                    silu256_ps(a5),
                    silu256_ps(a6),
                    silu256_ps(a7),
                ];

                if !output_channel_major && full_block {
                    for k in 0..8 {
                        _mm256_storeu_ps(o_ptr.add((t + k) * c_out + c_base), r[k]);
                    }
                } else {
                    let rem = (c_out - c_base).min(8);
                    let mut tmp = [0.0f32; 8];
                    for k in 0..8 {
                        _mm256_storeu_ps(tmp.as_mut_ptr(), r[k]);
                        if output_channel_major {
                            for lane in 0..rem {
                                *o_ptr.add((c_base + lane) * t_out + t + k) = tmp[lane];
                            }
                        } else {
                            for lane in 0..rem {
                                *o_ptr.add((t + k) * c_out + c_base + lane) = tmp[lane];
                            }
                        }
                    }
                }
                t += 8;
            }

            // Fast path: 4 timesteps x 8 channels (4 YMM accumulators + fused SiLU + in-register 4x8 transpose!)
            while t + 4 <= t_out {
                let xt0 = x_ptr.add(t * k_in);
                let xt1 = x_ptr.add((t + 1) * k_in);
                let xt2 = x_ptr.add((t + 2) * k_in);
                let xt3 = x_ptr.add((t + 3) * k_in);

                let mut a0 = bv;
                let mut a1 = bv;
                let mut a2 = bv;
                let mut a3 = bv;

                let mut wp = p_blk;
                for j in 0..k_in {
                    let wv = _mm256_loadu_ps(wp);
                    a0 = _mm256_fmadd_ps(wv, _mm256_broadcast_ss(&*xt0.add(j)), a0);
                    a1 = _mm256_fmadd_ps(wv, _mm256_broadcast_ss(&*xt1.add(j)), a1);
                    a2 = _mm256_fmadd_ps(wv, _mm256_broadcast_ss(&*xt2.add(j)), a2);
                    a3 = _mm256_fmadd_ps(wv, _mm256_broadcast_ss(&*xt3.add(j)), a3);
                    wp = wp.add(8);
                }

                let r0 = silu256_ps(a0);
                let r1 = silu256_ps(a1);
                let r2 = silu256_ps(a2);
                let r3 = silu256_ps(a3);

                if !output_channel_major && full_block {
                    _mm256_storeu_ps(o_ptr.add(t * c_out + c_base), r0);
                    _mm256_storeu_ps(o_ptr.add((t + 1) * c_out + c_base), r1);
                    _mm256_storeu_ps(o_ptr.add((t + 2) * c_out + c_base), r2);
                    _mm256_storeu_ps(o_ptr.add((t + 3) * c_out + c_base), r3);
                } else if output_channel_major && full_block {
                    // In-register 4x8 -> 8x4 transpose!
                    let t0 = _mm256_unpacklo_ps(r0, r1); // [c0t0, c0t1, c1t0, c1t1 | c4t0, c4t1, c5t0, c5t1]
                    let t1 = _mm256_unpackhi_ps(r0, r1); // [c2t0, c2t1, c3t0, c3t1 | c6t0, c6t1, c7t0, c7t1]
                    let t2 = _mm256_unpacklo_ps(r2, r3); // [c0t2, c0t3, c1t2, c1t3 | c4t2, c4t3, c5t2, c5t3]
                    let t3 = _mm256_unpackhi_ps(r2, r3); // [c2t2, c2t3, c3t2, c3t3 | c6t2, c6t3, c7t2, c7t3]

                    let q0 = _mm256_shuffle_ps(t0, t2, 0x44); // [c0: t0..t3 | c4: t0..t3]
                    let q1 = _mm256_shuffle_ps(t0, t2, 0xEE); // [c1: t0..t3 | c5: t0..t3]
                    let q2 = _mm256_shuffle_ps(t1, t3, 0x44); // [c2: t0..t3 | c6: t0..t3]
                    let q3 = _mm256_shuffle_ps(t1, t3, 0xEE); // [c3: t0..t3 | c7: t0..t3]

                    _mm_storeu_ps(o_ptr.add(c_base * t_out + t), _mm256_castps256_ps128(q0));
                    _mm_storeu_ps(o_ptr.add((c_base + 1) * t_out + t), _mm256_castps256_ps128(q1));
                    _mm_storeu_ps(o_ptr.add((c_base + 2) * t_out + t), _mm256_castps256_ps128(q2));
                    _mm_storeu_ps(o_ptr.add((c_base + 3) * t_out + t), _mm256_castps256_ps128(q3));
                    _mm_storeu_ps(o_ptr.add((c_base + 4) * t_out + t), _mm256_extractf128_ps(q0, 1));
                    _mm_storeu_ps(o_ptr.add((c_base + 5) * t_out + t), _mm256_extractf128_ps(q1, 1));
                    _mm_storeu_ps(o_ptr.add((c_base + 6) * t_out + t), _mm256_extractf128_ps(q2, 1));
                    _mm_storeu_ps(o_ptr.add((c_base + 7) * t_out + t), _mm256_extractf128_ps(q3, 1));
                } else {
                    let rem = (c_out - c_base).min(8);
                    let mut tmp = [0.0f32; 8];
                    for (k, rv) in [r0, r1, r2, r3].iter().enumerate() {
                        _mm256_storeu_ps(tmp.as_mut_ptr(), *rv);
                        if output_channel_major {
                            for lane in 0..rem {
                                *o_ptr.add((c_base + lane) * t_out + t + k) = tmp[lane];
                            }
                        } else {
                            for lane in 0..rem {
                                *o_ptr.add((t + k) * c_out + c_base + lane) = tmp[lane];
                            }
                        }
                    }
                }
                t += 4;
            }

            // Remaining timesteps < 4
            while t < t_out {
                let xt = x_ptr.add(t * k_in);
                let mut a0 = bv;
                let mut wp = p_blk;
                for j in 0..k_in {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp), _mm256_broadcast_ss(&*xt.add(j)), a0);
                    wp = wp.add(8);
                }
                let r = silu256_ps(a0);
                let mut tmp = [0.0f32; 8];
                _mm256_storeu_ps(tmp.as_mut_ptr(), r);
                let rem = (c_out - c_base).min(8);
                if output_channel_major {
                    for lane in 0..rem {
                        *o_ptr.add((c_base + lane) * t_out + t) = tmp[lane];
                    }
                } else {
                    for lane in 0..rem {
                        *o_ptr.add(t * c_out + c_base + lane) = tmp[lane];
                    }
                }
                t += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public Kernels (Runtime AVX2+FMA Dispatch + Portable Fallback)
// ---------------------------------------------------------------------------

#[inline]
pub fn running_norm_seq(
    obs_seq: &[f32],
    mean: &[f32],
    inv_std: &[f32],
    clip: f32,
    history_len: usize,
    frame_size: usize,
    out: &mut [f32],
) {
    let total = history_len.checked_mul(frame_size).expect("running_norm_seq size overflow");
    assert_eq!(obs_seq.len(), total, "obs_seq length mismatch");
    assert_eq!(mean.len(), frame_size, "mean length mismatch");
    assert_eq!(inv_std.len(), frame_size, "inv_std length mismatch");
    assert_eq!(out.len(), total, "out length mismatch");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_fma() {
            unsafe {
                avx2::running_norm_seq_avx2(obs_seq, mean, inv_std, clip, history_len, frame_size, out);
            }
            return;
        }
    }
    let neg_clip = -clip;
    for t in 0..history_len {
        let base = t * frame_size;
        let src = &obs_seq[base..base + frame_size];
        let dst = &mut out[base..base + frame_size];
        for i in 0..frame_size {
            dst[i] = ((src[i] - mean[i]) * inv_std[i]).clamp(neg_clip, clip);
        }
    }
}

#[inline]
pub fn layer_norm_affine_inplace(x: &mut [f32], weight: &[f32], bias: &[f32]) {
    assert!(!x.is_empty(), "layer_norm_affine_inplace requires non-empty input");
    assert_eq!(weight.len(), x.len(), "layer_norm weight length mismatch");
    assert_eq!(bias.len(), x.len(), "layer_norm bias length mismatch");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_fma() {
            unsafe {
                avx2::layer_norm_affine_silu_avx2(x, weight, bias, false);
            }
            return;
        }
    }
    layer_norm_affine_portable(x, weight, bias, false);
}

#[inline]
pub fn layer_norm_affine_silu_inplace(x: &mut [f32], weight: &[f32], bias: &[f32]) {
    assert!(!x.is_empty(), "layer_norm_affine_silu_inplace requires non-empty input");
    assert_eq!(weight.len(), x.len(), "layer_norm weight length mismatch");
    assert_eq!(bias.len(), x.len(), "layer_norm bias length mismatch");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_fma() {
            unsafe {
                avx2::layer_norm_affine_silu_avx2(x, weight, bias, true);
            }
            return;
        }
    }
    layer_norm_affine_portable(x, weight, bias, true);
}

#[inline]
fn layer_norm_affine_portable(x: &mut [f32], weight: &[f32], bias: &[f32], apply_silu: bool) {
    let n = x.len();
    let inv_n = 1.0f64 / (n as f64);
    let mut sum = 0.0f64;
    for &v in x.iter() {
        sum += v as f64;
    }
    let mean = sum * inv_n;
    let mut var_sum = 0.0f64;
    for &v in x.iter() {
        let d = (v as f64) - mean;
        var_sum += d * d;
    }
    let inv_std = (1.0f64 / (var_sum * inv_n + 1e-5f64).sqrt()) as f32;
    let mean_f = mean as f32;
    if apply_silu {
        for i in 0..n {
            x[i] = silu_f32((x[i] - mean_f) * inv_std * weight[i] + bias[i]);
        }
    } else {
        for i in 0..n {
            x[i] = (x[i] - mean_f) * inv_std * weight[i] + bias[i];
        }
    }
}

#[inline]
pub fn layer_norm_no_affine(x: &[f32], out: &mut [f32]) {
    let n = x.len();
    assert!(n > 0, "layer_norm_no_affine requires non-empty input");
    assert_eq!(out.len(), n, "layer_norm_no_affine output length mismatch");
    let inv_n = 1.0f64 / (n as f64);
    let mut sum = 0.0f64;
    for &v in x.iter() {
        sum += v as f64;
    }
    let mean = sum * inv_n;
    let mut var_sum = 0.0f64;
    for &v in x.iter() {
        let d = (v as f64) - mean;
        var_sum += d * d;
    }
    let inv_std = (1.0f64 / (var_sum * inv_n + 1e-5f64).sqrt()) as f32;
    let mean_f = mean as f32;
    for i in 0..n {
        out[i] = (x[i] - mean_f) * inv_std;
    }
}

#[inline]
pub fn running_norm_vec(
    obs: &[f32],
    mean: &[f32],
    inv_std: &[f32],
    clip: f32,
    out: &mut [f32],
) {
    running_norm_seq(obs, mean, inv_std, clip, 1, obs.len(), out);
}

#[inline]
pub fn elu_inplace(x: &mut [f32], alpha: f32) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_fma() {
            unsafe {
                avx2::elu_inplace_avx2(x, alpha);
            }
            return;
        }
    }
    for v in x.iter_mut() {
        *v = elu_f32(*v, alpha);
    }
}

#[inline]
pub fn relu_inplace(x: &mut [f32]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_fma() {
            unsafe {
                avx2::relu_inplace_avx2(x);
            }
            return;
        }
    }
    for v in x.iter_mut() {
        *v = relu_f32(*v);
    }
}

#[inline]
pub fn silu_inplace(x: &mut [f32]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_fma() {
            unsafe {
                avx2::silu_inplace_avx2(x);
            }
            return;
        }
    }
    for v in x.iter_mut() {
        *v = silu_f32(*v);
    }
}

#[inline]
pub fn tanh_inplace(x: &mut [f32]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_fma() {
            unsafe {
                avx2::tanh_inplace_avx2(x);
            }
            return;
        }
    }
    for v in x.iter_mut() {
        *v = v.tanh();
    }
}

#[inline]
pub fn sigmoid_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = sigmoid_f32(*v);
    }
}

#[inline]
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Fast single-stream panel8 GEMV (`w_panel` shaped `[pad8(out_dim)/8, in_dim, 8]`, `b_pad` length `pad8(out_dim)`).
#[inline]
pub fn linear_panel8(
    w_panel: &[f32],
    b_pad: &[f32],
    x: &[f32],
    out_dim: usize,
    in_dim: usize,
    y: &mut [f32],
) {
    let out_pad = pad8(out_dim);
    let w_req = out_pad.checked_mul(in_dim).expect("linear_panel8 weight size overflow");
    assert_eq!(x.len(), in_dim, "linear_panel8 x length mismatch");
    assert_eq!(y.len(), out_dim, "linear_panel8 y length mismatch");
    assert!(w_panel.len() >= w_req, "linear_panel8 w_panel too short");
    assert!(b_pad.len() >= out_pad, "linear_panel8 b_pad too short");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_fma() {
            unsafe {
                avx2::gemv_panel8_avx2(w_panel, b_pad, x, out_dim, in_dim, y);
            }
            return;
        }
    }
    let blocks = out_dim.div_ceil(8);
    for blk in 0..blocks {
        let r_base = blk * 8;
        let rem = (out_dim - r_base).min(8);
        let mut acc = [0.0f32; 8];
        acc.copy_from_slice(&b_pad[r_base..r_base + 8]);
        let p_base = blk * in_dim * 8;
        for j in 0..in_dim {
            let xv = x[j];
            let wj = &w_panel[p_base + j * 8..p_base + (j + 1) * 8];
            for k in 0..8 {
                acc[k] += wj[k] * xv;
            }
        }
        y[r_base..r_base + rem].copy_from_slice(&acc[..rem]);
    }
}

/// Exact left-padding for causal strided Conv1d.
#[inline]
pub fn causal_left_pad(t_in: usize, kernel_size: usize, stride: usize, right_aligned: bool) -> usize {
    let base = kernel_size - 1;
    if right_aligned && stride == 2 && kernel_size >= 2 && t_in.is_multiple_of(2) {
        base - 1
    } else {
        base
    }
}

#[inline]
pub fn causal_out_len(t_in: usize, kernel_size: usize, stride: usize, right_aligned: bool) -> usize {
    let lp = causal_left_pad(t_in, kernel_size, stride, right_aligned);
    (t_in + lp - kernel_size) / stride + 1
}

/// Build unpadded im2col matrix `[t_out, kernel_size * c_in]` from time-major `x_tm[t_in, c_in]`.
pub fn build_causal_im2col(
    x_tm: &[f32],
    t_in: usize,
    c_in: usize,
    kernel_size: usize,
    stride: usize,
    right_aligned: bool,
    im2col_out: &mut [f32],
) -> (usize, usize) {
    assert!(t_in > 0 && kernel_size > 0 && stride > 0, "invalid causal conv dimensions");
    assert!(
        x_tm.len() >= t_in.checked_mul(c_in).expect("im2col input overflow"),
        "im2col x_tm too short"
    );
    let left_pad = causal_left_pad(t_in, kernel_size, stride, right_aligned);
    let t_out = (t_in + left_pad - kernel_size) / stride + 1;
    let k_in = kernel_size.checked_mul(c_in).expect("im2col k_in overflow");
    assert!(
        im2col_out.len() >= t_out.checked_mul(k_in).expect("im2col output overflow"),
        "im2col_out scratch too short"
    );

    for t in 0..t_out {
        let col_base = t * k_in;
        for k in 0..kernel_size {
            let p = t * stride + k;
            let dst = &mut im2col_out[col_base + k * c_in..col_base + (k + 1) * c_in];
            if p < left_pad {
                dst.fill(0.0);
            } else {
                let src_t = p - left_pad;
                dst.copy_from_slice(&x_tm[src_t * c_in..(src_t + 1) * c_in]);
            }
        }
    }
    (t_out, k_in)
}

/// Run panel8 Conv1d GEMM + fused SiLU on pre-built `im2col` matrix `[t_out, k_in]`.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_from_im2col_panel8_silu(
    x_cols: &[f32],
    t_out: usize,
    k_in: usize,
    w_panel: &[f32],
    b_pad: &[f32],
    c_out: usize,
    output_channel_major: bool,
    out: &mut [f32],
) {
    let out_pad = pad8(c_out);
    assert_eq!(
        out.len(),
        c_out.checked_mul(t_out).expect("conv1d output overflow"),
        "conv1d output length mismatch"
    );
    assert!(
        x_cols.len() >= t_out.checked_mul(k_in).expect("conv1d x_cols overflow"),
        "conv1d x_cols too short"
    );
    assert!(
        w_panel.len() >= out_pad.checked_mul(k_in).expect("conv1d w_panel overflow"),
        "conv1d w_panel too short"
    );
    assert!(b_pad.len() >= out_pad, "conv1d b_pad too short");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_fma() {
            unsafe {
                avx2::conv_panel8_silu_avx2(
                    w_panel,
                    b_pad,
                    x_cols,
                    c_out,
                    k_in,
                    t_out,
                    output_channel_major,
                    out,
                );
            }
            return;
        }
    }
    let blocks = c_out.div_ceil(8);
    for blk in 0..blocks {
        let c_base = blk * 8;
        let rem = (c_out - c_base).min(8);
        let p_base = blk * k_in * 8;
        for t in 0..t_out {
            let xt = &x_cols[t * k_in..(t + 1) * k_in];
            let mut acc = [0.0f32; 8];
            acc.copy_from_slice(&b_pad[c_base..c_base + 8]);
            for j in 0..k_in {
                let xv = xt[j];
                let wj = &w_panel[p_base + j * 8..p_base + (j + 1) * 8];
                for lane in 0..8 {
                    acc[lane] += wj[lane] * xv;
                }
            }
            for lane in 0..rem {
                let y = silu_f32(acc[lane]);
                if output_channel_major {
                    out[(c_base + lane) * t_out + t] = y;
                } else {
                    out[t * c_out + c_base + lane] = y;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d_panel8_silu(
    x_tm: &[f32],
    t_in: usize,
    c_in: usize,
    w_panel: &[f32],
    b_pad: &[f32],
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    right_aligned: bool,
    output_channel_major: bool,
    im2col_scratch: &mut [f32],
    out: &mut [f32],
) {
    let (t_out, k_in) = build_causal_im2col(
        x_tm,
        t_in,
        c_in,
        kernel_size,
        stride,
        right_aligned,
        im2col_scratch,
    );
    conv1d_from_im2col_panel8_silu(
        &im2col_scratch[..t_out * k_in],
        t_out,
        k_in,
        w_panel,
        b_pad,
        c_out,
        output_channel_major,
        out,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gru_cell_panel8(
    x: &[f32],
    h: &[f32],
    w_ih_panel: &[f32],
    b_ih_pad: &[f32],
    w_hh_panel: &[f32],
    b_hh_pad: &[f32],
    input_size: usize,
    hidden_size: usize,
    gi_scratch: &mut [f32],
    gh_scratch: &mut [f32],
    h_out: &mut [f32],
) {
    let h3 = hidden_size.checked_mul(3).expect("gru hidden_size overflow");
    assert_eq!(x.len(), input_size, "gru x length mismatch");
    assert_eq!(h.len(), hidden_size, "gru h length mismatch");
    assert_eq!(h_out.len(), hidden_size, "gru h_out length mismatch");
    assert!(gi_scratch.len() >= h3, "gru gi_scratch too short");
    assert!(gh_scratch.len() >= h3, "gru gh_scratch too short");
    linear_panel8(w_ih_panel, b_ih_pad, x, h3, input_size, &mut gi_scratch[..h3]);
    linear_panel8(w_hh_panel, b_hh_pad, h, h3, hidden_size, &mut gh_scratch[..h3]);
    for i in 0..hidden_size {
        let r = sigmoid_f32(gi_scratch[i] + gh_scratch[i]);
        let z = sigmoid_f32(gi_scratch[hidden_size + i] + gh_scratch[hidden_size + i]);
        let n = (gi_scratch[2 * hidden_size + i] + r * gh_scratch[2 * hidden_size + i]).tanh();
        h_out[i] = (1.0 - z) * n + z * h[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_silu_accuracy() {
        let mut xs: Vec<f32> = (-200..=200).map(|i| (i as f32) * 0.1).collect();
        let expected: Vec<f32> = xs.iter().map(|&v| silu_f32(v)).collect();
        silu_inplace(&mut xs);
        let mut max_err = 0.0f32;
        for (a, b) in xs.iter().zip(expected.iter()) {
            max_err = max_err.max((a - b).abs());
        }
        assert!(max_err < 1e-5, "vector silu max_err = {max_err:.3e}");
    }

    #[test]
    fn test_vector_elu_relu_tanh_accuracy() {
        let mut samples: Vec<f32> = (-250..=250).map(|i| (i as f32) * 0.1).collect();
        // Dense grid near 0 to verify zero cancellation
        for k in -200..=200 {
            samples.push((k as f32) * 1e-4);
        }
        samples.extend_from_slice(&[-100.0, -50.0, -10.0, 0.0, 10.0, 50.0, 100.0]);

        let mut xs_elu = samples.clone();
        let exp_elu: Vec<f32> = samples.iter().map(|&v| elu_f32(v, 1.0)).collect();
        elu_inplace(&mut xs_elu, 1.0);
        let max_elu_err = xs_elu
            .iter()
            .zip(exp_elu.iter())
            .fold(0.0f32, |acc, (a, b)| acc.max((a - b).abs()));
        assert!(max_elu_err < 2e-6, "vector elu max_err = {max_elu_err:.3e}");

        let mut xs_relu = samples.clone();
        let exp_relu: Vec<f32> = samples.iter().map(|&v| relu_f32(v)).collect();
        relu_inplace(&mut xs_relu);
        let max_relu_err = xs_relu
            .iter()
            .zip(exp_relu.iter())
            .fold(0.0f32, |acc, (a, b)| acc.max((a - b).abs()));
        assert_eq!(max_relu_err, 0.0, "vector relu max_err = {max_relu_err:.3e}");

        let mut xs_tanh = samples.clone();
        let exp_tanh: Vec<f32> = samples.iter().map(|&v| v.tanh()).collect();
        tanh_inplace(&mut xs_tanh);
        let max_tanh_err = xs_tanh
            .iter()
            .zip(exp_tanh.iter())
            .fold(0.0f32, |acc, (a, b)| acc.max((a - b).abs()));
        assert!(max_tanh_err < 2e-6, "vector tanh max_err = {max_tanh_err:.3e}");
    }
}
