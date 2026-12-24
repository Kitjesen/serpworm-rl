// Pure-NVRTC CUDA C kernels for zero-nvcc Rust RL neural forward/backward & AdamW.

#define RL_TILE 16

extern "C" __global__ void rl_linear_fwd_kernel(
    const float* __restrict__ x,   // [B, IN]
    const float* __restrict__ w,   // [OUT, IN]
    const float* __restrict__ b,   // [OUT]
    float* __restrict__ y,         // [B, OUT]
    int batch,
    int in_dim,
    int out_dim
) {
    __shared__ float As[RL_TILE][RL_TILE];
    __shared__ float Bs[RL_TILE][RL_TILE];

    int row = blockIdx.y * RL_TILE + threadIdx.y; // batch index
    int col = blockIdx.x * RL_TILE + threadIdx.x; // out index
    float acc = 0.0f;

    int num_tiles = (in_dim + RL_TILE - 1) / RL_TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int k_a = t * RL_TILE + threadIdx.x;
        int k_b = t * RL_TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < batch && k_a < in_dim) ? x[row * in_dim + k_a] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (col < out_dim && k_b < in_dim) ? w[col * in_dim + k_b] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < RL_TILE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < batch && col < out_dim) {
        y[row * out_dim + col] = acc + b[col];
    }
}

extern "C" __global__ void rl_linear_bwd_dx_kernel(
    const float* __restrict__ dy,  // [B, OUT]
    const float* __restrict__ w,   // [OUT, IN]
    float* __restrict__ dx,        // [B, IN]
    int batch,
    int in_dim,
    int out_dim
) {
    __shared__ float As[RL_TILE][RL_TILE];
    __shared__ float Bs[RL_TILE][RL_TILE];

    int row = blockIdx.y * RL_TILE + threadIdx.y; // batch index
    int col = blockIdx.x * RL_TILE + threadIdx.x; // in index
    float acc = 0.0f;

    int num_tiles = (out_dim + RL_TILE - 1) / RL_TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int k_a = t * RL_TILE + threadIdx.x;
        int k_b = t * RL_TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < batch && k_a < out_dim) ? dy[row * out_dim + k_a] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (k_b < out_dim && col < in_dim) ? w[k_b * in_dim + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < RL_TILE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < batch && col < in_dim) {
        dx[row * in_dim + col] = acc;
    }
}

extern "C" __global__ void rl_linear_bwd_dw_kernel(
    const float* __restrict__ dy,  // [B, OUT]
    const float* __restrict__ x,   // [B, IN]
    float* __restrict__ dw,        // [OUT, IN]
    int batch,
    int in_dim,
    int out_dim
) {
    __shared__ float As[RL_TILE][RL_TILE];
    __shared__ float Bs[RL_TILE][RL_TILE];

    int row = blockIdx.y * RL_TILE + threadIdx.y; // out index
    int col = blockIdx.x * RL_TILE + threadIdx.x; // in index
    float acc = 0.0f;

    int num_tiles = (batch + RL_TILE - 1) / RL_TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int b_a = t * RL_TILE + threadIdx.x;
        int b_b = t * RL_TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < out_dim && b_a < batch) ? dy[b_a * out_dim + row] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_b < batch && col < in_dim) ? x[b_b * in_dim + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < RL_TILE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < out_dim && col < in_dim) {
        dw[row * in_dim + col] = acc;
    }
}

extern "C" __global__ void rl_linear_bwd_db_kernel(
    const float* __restrict__ dy,  // [B, OUT]
    float* __restrict__ db,        // [OUT]
    int batch,
    int out_dim
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= out_dim) return;
    float acc = 0.0f;
    for (int b = 0; b < batch; ++b) {
        acc += dy[b * out_dim + col];
    }
    db[col] = acc;
}

extern "C" __global__ void rl_silu_fwd_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float s = 1.0f / (1.0f + expf(-v));
    y[i] = v * s;
}

extern "C" __global__ void rl_silu_bwd_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float s = 1.0f / (1.0f + expf(-v));
    float grad = s * (1.0f + v * (1.0f - s));
    dx[i] = dy[i] * grad;
}

extern "C" __global__ void rl_layernorm_fwd_kernel(
    const float* __restrict__ x,     // [B, D]
    const float* __restrict__ gamma, // [D]
    const float* __restrict__ beta,  // [D]
    float* __restrict__ y,           // [B, D]
    float* __restrict__ x_hat,       // [B, D]
    float* __restrict__ rstd_out,    // [B]
    int batch,
    int dim,
    float eps
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch) return;
    const float* xr = x + row * dim;
    float* yr = y + row * dim;
    float* xhr = x_hat + row * dim;

    float mean = 0.0f;
    for (int j = 0; j < dim; ++j) mean += xr[j];
    mean /= (float)dim;

    float var = 0.0f;
    for (int j = 0; j < dim; ++j) {
        float d = xr[j] - mean;
        var += d * d;
    }
    var /= (float)dim;
    float rstd = rsqrtf(var + eps);
    rstd_out[row] = rstd;

    for (int j = 0; j < dim; ++j) {
        float h = (xr[j] - mean) * rstd;
        xhr[j] = h;
        yr[j] = h * gamma[j] + beta[j];
    }
}

extern "C" __global__ void rl_layernorm_bwd_dx_kernel(
    const float* __restrict__ dy,     // [B, D]
    const float* __restrict__ x_hat,  // [B, D]
    const float* __restrict__ rstd,   // [B]
    const float* __restrict__ gamma,  // [D]
    float* __restrict__ dx,           // [B, D]
    int batch,
    int dim
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch) return;
    const float* dyr = dy + row * dim;
    const float* xhr = x_hat + row * dim;
    float* dxr = dx + row * dim;
    float rs = rstd[row];
    float inv_d = 1.0f / (float)dim;

    float sum_dyg = 0.0f;
    float sum_dygh = 0.0f;
    for (int j = 0; j < dim; ++j) {
        float dyg = dyr[j] * gamma[j];
        sum_dyg += dyg;
        sum_dygh += dyg * xhr[j];
    }
    for (int j = 0; j < dim; ++j) {
        float dyg = dyr[j] * gamma[j];
        dxr[j] = rs * (dyg - inv_d * (sum_dyg + xhr[j] * sum_dygh));
    }
}

extern "C" __global__ void rl_layernorm_bwd_dgdb_kernel(
    const float* __restrict__ dy,     // [B, D]
    const float* __restrict__ x_hat,  // [B, D]
    float* __restrict__ dgamma,       // [D]
    float* __restrict__ dbeta,        // [D]
    int batch,
    int dim
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= dim) return;
    float sg = 0.0f;
    float sb = 0.0f;
    for (int b = 0; b < batch; ++b) {
        float g = dy[b * dim + col];
        sb += g;
        sg += g * x_hat[b * dim + col];
    }
    dgamma[col] = sg;
    dbeta[col] = sb;
}

extern "C" __global__ void rl_adamw_step_kernel(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    int n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float grad_scale,
    float inv_bc1,
    float inv_bc2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * grad_scale;
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * (gi * gi);
    m[i] = mi;
    v[i] = vi;
    float mh = mi * inv_bc1;
    float vh = vi * inv_bc2;
    float pi = p[i];
    if (weight_decay > 0.0f) {
        pi *= (1.0f - lr * weight_decay);
    }
    p[i] = pi - lr * mh / (sqrtf(vh) + eps);
}
