"""GPU Sim2Real Inertial, 6-Axis Force/Torque, and MJCF SensorBank Suite (`flexgraph.sensors.imu_contact_gpu`).

Provides zero-sync batched GPU/CPU Sim2Real proprioceptive & wrench sensors matching FlexGraph's
``xyzw`` quaternion and ``(0, 0, -9.81)`` world gravity conventions:
  - ``ImuSensorCfg`` + ``GpuImuSensor``: batched ``[B, n_imus, 3]`` Sim2Real IMU modeling site-offset
    lever-arm kinematics (``a_site = a_body + alpha x r_w + omega x (omega x r_w)``), specific force
    ``R_imu^T (a_site - gravity)``, cross-axis misalignment, axis scaling, Allan-variance Brownian
    bias walk (``bias += sigma_rw * sqrt(dt) * randn``), white Gaussian noise, and saturation.
  - ``ForceTorqueSensorCfg`` + ``GpuForceTorqueSensor``: batched ``[B, n_ft, 6]`` 6-axis wrench
    sensor with gravity compensation (subtracting ``m*g`` and ``com_local x (m*g)`` in local frame),
    1st-order exponential low-pass filtering (``cutoff_hz``), thermal linear drift, white noise,
    and ``.tare()`` baseline subtraction.
  - ``MjcfSensorBank``: compiled from ``AssetBundle.sensors`` (``SensorSpec`` list) +
    ``ArticulationTree`` / ``FeatherstoneRefSolver`` evaluating batched ``[B, D_total]`` telemetry
    matching MuJoCo ``d.sensordata`` ordering (``accelerometer``, ``gyro``, ``velocimeter``,
    ``framepos``, ``framequat`` with configurable ``quat_order='wxyz'|'xyzw'``, ``jointpos``,
    ``jointvel``, ``touch``, ``force``, ``torque``, and frame/actuator sensors).

All CUDA hot paths run in fused NVRTC kernels (``serpworm.physics.rom_nvrtc.NvrtcModule``) with zero
host-device synchronizations and full ``torch.cuda.CUDAGraph`` compatibility, with matching CPU
PyTorch execution.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from flexgraph.assets_zoo.importers import AssetBundle, SensorSpec
from flexgraph.featherstone.tree import (
    ArticulationTree,
    FeatherstoneRefSolver,
    JOINT_FIXED,
    JOINT_FREE,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
    JOINT_SPHERICAL,
)
from flexgraph.math3d import cross, quat_conj, quat_mul, quat_rotate, quat_to_mat, unit
from flexgraph.shared_kernels import load_common_cuh
from serpworm.physics.rom_nvrtc import NvrtcModule, is_nvrtc_available

__all__ = [
    'ImuSensorCfg',
    'GpuImuSensor',
    'ForceTorqueSensorCfg',
    'GpuForceTorqueSensor',
    'MjcfSensorBank',
    'is_gpu_imu_available',
]

_IMU_MOD_CACHE: dict[tuple[str, int], NvrtcModule] = {}


def is_gpu_imu_available() -> bool:
    """Return True when CUDA + bundled NVRTC runtime are available."""
    return bool(is_nvrtc_available())


def _default_device(device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device('cuda' if is_gpu_imu_available() else 'cpu')


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None or t.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def _load_math_common_cuh() -> str:
    """Load only the SO(3)/SE(3) math slice from canonical ``flexgraph_common.cuh``."""
    full = load_common_cuh()
    marker = '__device__ __forceinline__ void align_quat_to_tangent'
    idx = full.find(marker)
    return full[:idx] if idx > 0 else full


def _get_imu_ft_module(*, use_fp64: bool) -> NvrtcModule:
    dev_idx = int(torch.cuda.current_device())
    prec = 'fp64' if use_fp64 else 'fp32'
    src = _generate_imu_ft_cuda_source(use_fp64=use_fp64)
    digest = hashlib.sha256(src.encode('utf-8')).hexdigest()[:14]
    key = f'fg_imu_ft_{prec}_{digest}'
    mod = _IMU_MOD_CACHE.get((key, dev_idx))
    if mod is None:
        opts: tuple[str, ...] = () if use_fp64 else ('--use_fast_math',)
        mod = NvrtcModule(src, key, extra_opts=opts, use_cache=True)
        mod.func('imu_reset_kernel')
        mod.func('imu_update_kernel')
        mod.func('ft_reset_kernel')
        mod.func('ft_tare_kernel')
        mod.func('ft_update_kernel')
        _IMU_MOD_CACHE[(key, dev_idx)] = mod
    return mod


def _generate_imu_ft_cuda_source(*, use_fp64: bool) -> str:
    math_cuh = _load_math_common_cuh()
    return f"""
#define FG_USE_FP64 {1 if use_fp64 else 0}

{math_cuh}

__device__ __forceinline__ void fg_imu_randn_pair(uint64_t seed, uint64_t idx, real_t& z0, real_t& z1) {{
    uint64_t s = seed ^ ((idx + 1ULL) * 0x9e3779b97f4a7c15ULL + 0x243f6a8885a308d3ULL);
    s = (s ^ (s >> 30)) * 0xbf58476d1ce4e5b9ULL;
    s = (s ^ (s >> 27)) * 0x94d049bb133111ebULL;
    uint64_t h1 = s ^ (s >> 31);
    s = h1 + 0x9e3779b97f4a7c15ULL;
    s = (s ^ (s >> 30)) * 0xbf58476d1ce4e5b9ULL;
    s = (s ^ (s >> 27)) * 0x94d049bb133111ebULL;
    uint64_t h2 = s ^ (s >> 31);
#if FG_USE_FP64
    double u1 = ((double)(h1 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((double)(h2 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double rad = sqrt(-2.0 * log(fmax(u1, 1e-15)));
    double ang = 6.28318530717958647692 * u2;
    z0 = rad * cos(ang);
    z1 = rad * sin(ang);
#else
    float u1 = ((float)(h1 >> 40) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = ((float)(h2 >> 40) + 0.5f) * (1.0f / 16777216.0f);
    float rad = sqrtf(-2.0f * logf(fmaxf(u1, 1e-7f)));
    float ang = 6.28318530717958647692f * u2;
    z0 = rad * cosf(ang);
    z1 = rad * sinf(ang);
#endif
}}

__device__ __forceinline__ void fg_load_unit_quat(const real_t* ptr, real_t out[4]) {{
    real_t q0 = ptr[0], q1 = ptr[1], q2 = ptr[2], q3 = ptr[3];
    real_t n = r_sqrt(q0*q0 + q1*q1 + q2*q2 + q3*q3);
    if (r_isfinite(n) && n > EPS_NORM) {{
        real_t inv = R(1.0) / n;
        out[0] = q0 * inv; out[1] = q1 * inv; out[2] = q2 * inv; out[3] = q3 * inv;
    }} else {{
        out[0] = R(0.0); out[1] = R(0.0); out[2] = R(0.0); out[3] = R(1.0);
    }}
}}

__device__ __forceinline__ void fg_mat3_vec(const real_t m[9], const real_t v[3], real_t out[3]) {{
    out[0] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
    out[1] = m[3] * v[0] + m[4] * v[1] + m[5] * v[2];
    out[2] = m[6] * v[0] + m[7] * v[1] + m[8] * v[2];
}}

extern "C" __global__ void imu_reset_kernel(
    int B, int N,
    const uint8_t* __restrict__ mask,
    uint64_t rng_step,
    const real_t* __restrict__ cfg_bias_init,
    const uint64_t* __restrict__ cfg_seeds,
    real_t* __restrict__ prev_lin_vel,
    real_t* __restrict__ prev_ang_vel,
    uint8_t* __restrict__ has_prev,
    real_t* __restrict__ accel_bias,
    real_t* __restrict__ gyro_bias
) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N;
    if (idx >= total) return;
    int b = idx / N;
    if (mask != nullptr && mask[b] == 0) return;
    int n = idx - b * N;

    for (int k = 0; k < 3; ++k) {{
        prev_lin_vel[idx * 3 + k] = R(0.0);
        prev_ang_vel[idx * 3 + k] = R(0.0);
    }}
    has_prev[idx] = 0;

    const real_t a_std = cfg_bias_init[n * 2 + 0];
    const real_t g_std = cfg_bias_init[n * 2 + 1];
    const uint64_t seed = cfg_seeds[n] ^ (rng_step * 0xd6e8feb86659fd93ULL + 0x1111ULL);

    if (a_std > R(0.0)) {{
        real_t z0, z1, z2, z3;
        fg_imu_randn_pair(seed, (uint64_t)idx * 4ULL + 0ULL, z0, z1);
        fg_imu_randn_pair(seed, (uint64_t)idx * 4ULL + 1ULL, z2, z3);
        accel_bias[idx * 3 + 0] = a_std * z0;
        accel_bias[idx * 3 + 1] = a_std * z1;
        accel_bias[idx * 3 + 2] = a_std * z2;
    }} else {{
        accel_bias[idx * 3 + 0] = R(0.0);
        accel_bias[idx * 3 + 1] = R(0.0);
        accel_bias[idx * 3 + 2] = R(0.0);
    }}

    if (g_std > R(0.0)) {{
        real_t z0, z1, z2, z3;
        fg_imu_randn_pair(seed, (uint64_t)idx * 4ULL + 2ULL, z0, z1);
        fg_imu_randn_pair(seed, (uint64_t)idx * 4ULL + 3ULL, z2, z3);
        gyro_bias[idx * 3 + 0] = g_std * z0;
        gyro_bias[idx * 3 + 1] = g_std * z1;
        gyro_bias[idx * 3 + 2] = g_std * z2;
    }} else {{
        gyro_bias[idx * 3 + 0] = R(0.0);
        gyro_bias[idx * 3 + 1] = R(0.0);
        gyro_bias[idx * 3 + 2] = R(0.0);
    }}
}}

extern "C" __global__ void imu_update_kernel(
    int B, int N,
    real_t dt,
    int vel_fd_mode,
    int has_lin_acc, int has_ang_acc, int has_lin_vel, int has_ang_vel,
    int quat_bcast, int lin_vel_bcast, int ang_vel_bcast, int lin_acc_bcast, int ang_acc_bcast,
    int add_noise,
    uint64_t rng_step,
    const real_t* __restrict__ gravity_w,
    const real_t* __restrict__ cfg_offset_pos,
    const real_t* __restrict__ cfg_offset_quat,
    const real_t* __restrict__ cfg_accel_mat,
    const real_t* __restrict__ cfg_gyro_mat,
    const real_t* __restrict__ cfg_noise,
    const real_t* __restrict__ cfg_clips,
    const int32_t* __restrict__ cfg_clip_flags,
    const uint64_t* __restrict__ cfg_seeds,
    const real_t* __restrict__ quat_in,
    const real_t* __restrict__ ang_vel_in,
    const real_t* __restrict__ lin_acc_in,
    const real_t* __restrict__ ang_acc_in,
    const real_t* __restrict__ lin_vel_in,
    real_t* __restrict__ prev_lin_vel,
    real_t* __restrict__ prev_ang_vel,
    uint8_t* __restrict__ has_prev,
    real_t* __restrict__ accel_bias,
    real_t* __restrict__ gyro_bias,
    real_t* __restrict__ out_lin_acc,
    real_t* __restrict__ out_ang_vel
) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N;
    if (idx >= total) return;
    int b = idx / N;
    int n = idx - b * N;

    real_t q_body[4] = {{R(0.0), R(0.0), R(0.0), R(1.0)}};
    if (quat_in != nullptr) {{
        int q_idx = (quat_bcast != 0) ? b : idx;
        fg_load_unit_quat(quat_in + q_idx * 4, q_body);
    }}
    real_t q_off[4];
    fg_load_unit_quat(cfg_offset_quat + n * 4, q_off);

    real_t q_imu_raw[4], q_imu[4], q_imu_inv[4];
    qmul(q_body, q_off, q_imu_raw);
    unit4(q_imu_raw, q_imu);
    qconj(q_imu, q_imu_inv);

    real_t w_w[3] = {{R(0.0), R(0.0), R(0.0)}};
    if (has_ang_vel != 0 && ang_vel_in != nullptr) {{
        int w_idx = (ang_vel_bcast != 0) ? b : idx;
        w_w[0] = ang_vel_in[w_idx * 3 + 0];
        w_w[1] = ang_vel_in[w_idx * 3 + 1];
        w_w[2] = ang_vel_in[w_idx * 3 + 2];
    }}

    real_t v_w[3] = {{R(0.0), R(0.0), R(0.0)}};
    if (has_lin_vel != 0 && lin_vel_in != nullptr) {{
        int v_idx = (lin_vel_bcast != 0) ? b : idx;
        v_w[0] = lin_vel_in[v_idx * 3 + 0];
        v_w[1] = lin_vel_in[v_idx * 3 + 1];
        v_w[2] = lin_vel_in[v_idx * 3 + 2];
    }}

    real_t a_body[3] = {{R(0.0), R(0.0), R(0.0)}};
    real_t alpha_w[3] = {{R(0.0), R(0.0), R(0.0)}};
    if (vel_fd_mode != 0) {{
        if (has_prev[idx] != 0 && dt > R(0.0)) {{
            real_t inv_dt = R(1.0) / dt;
            if (has_lin_vel != 0) {{
                a_body[0] = (v_w[0] - prev_lin_vel[idx * 3 + 0]) * inv_dt;
                a_body[1] = (v_w[1] - prev_lin_vel[idx * 3 + 1]) * inv_dt;
                a_body[2] = (v_w[2] - prev_lin_vel[idx * 3 + 2]) * inv_dt;
            }}
            if (has_ang_acc != 0 && ang_acc_in != nullptr) {{
                int aa_idx = (ang_acc_bcast != 0) ? b : idx;
                alpha_w[0] = ang_acc_in[aa_idx * 3 + 0];
                alpha_w[1] = ang_acc_in[aa_idx * 3 + 1];
                alpha_w[2] = ang_acc_in[aa_idx * 3 + 2];
            }} else if (has_ang_vel != 0) {{
                alpha_w[0] = (w_w[0] - prev_ang_vel[idx * 3 + 0]) * inv_dt;
                alpha_w[1] = (w_w[1] - prev_ang_vel[idx * 3 + 1]) * inv_dt;
                alpha_w[2] = (w_w[2] - prev_ang_vel[idx * 3 + 2]) * inv_dt;
            }}
        }} else if (has_ang_acc != 0 && ang_acc_in != nullptr) {{
            int aa_idx = (ang_acc_bcast != 0) ? b : idx;
            alpha_w[0] = ang_acc_in[aa_idx * 3 + 0];
            alpha_w[1] = ang_acc_in[aa_idx * 3 + 1];
            alpha_w[2] = ang_acc_in[aa_idx * 3 + 2];
        }}
        prev_lin_vel[idx * 3 + 0] = v_w[0];
        prev_lin_vel[idx * 3 + 1] = v_w[1];
        prev_lin_vel[idx * 3 + 2] = v_w[2];
        prev_ang_vel[idx * 3 + 0] = w_w[0];
        prev_ang_vel[idx * 3 + 1] = w_w[1];
        prev_ang_vel[idx * 3 + 2] = w_w[2];
        has_prev[idx] = 1;
    }} else {{
        if (has_lin_acc != 0 && lin_acc_in != nullptr) {{
            int la_idx = (lin_acc_bcast != 0) ? b : idx;
            a_body[0] = lin_acc_in[la_idx * 3 + 0];
            a_body[1] = lin_acc_in[la_idx * 3 + 1];
            a_body[2] = lin_acc_in[la_idx * 3 + 2];
        }}
        if (has_ang_acc != 0 && ang_acc_in != nullptr) {{
            int aa_idx = (ang_acc_bcast != 0) ? b : idx;
            alpha_w[0] = ang_acc_in[aa_idx * 3 + 0];
            alpha_w[1] = ang_acc_in[aa_idx * 3 + 1];
            alpha_w[2] = ang_acc_in[aa_idx * 3 + 2];
        }}
    }}

    const real_t r_loc[3] = {{
        cfg_offset_pos[n * 3 + 0],
        cfg_offset_pos[n * 3 + 1],
        cfg_offset_pos[n * 3 + 2],
    }};
    real_t r_w[3];
    qrot(q_body, r_loc, r_w);

    real_t axr[3], wxr[3], wxwxr[3];
    cross3(alpha_w, r_w, axr);
    cross3(w_w, r_w, wxr);
    cross3(w_w, wxr, wxwxr);

    real_t a_spec_w[3] = {{
        a_body[0] + axr[0] + wxwxr[0] - gravity_w[0],
        a_body[1] + axr[1] + wxwxr[1] - gravity_w[1],
        a_body[2] + axr[2] + wxwxr[2] - gravity_w[2],
    }};

    real_t f_imu[3], w_imu[3];
    qrot(q_imu_inv, a_spec_w, f_imu);
    qrot(q_imu_inv, w_w, w_imu);

    real_t f_scaled[3], w_scaled[3];
    fg_mat3_vec(cfg_accel_mat + n * 9, f_imu, f_scaled);
    fg_mat3_vec(cfg_gyro_mat + n * 9, w_imu, w_scaled);

    if (add_noise != 0) {{
        const real_t* np = cfg_noise + n * 8;
        const real_t sqrt_dt = (dt > R(0.0)) ? r_sqrt(dt) : R(0.0);
        const uint64_t seed = cfg_seeds[n] ^ (rng_step * 0x9e3779b97f4a7c15ULL + 0x7777ULL);

        const real_t a_rw = np[6] * sqrt_dt;
        if (a_rw > R(0.0)) {{
            real_t z0, z1, z2, z3;
            fg_imu_randn_pair(seed, (uint64_t)idx * 8ULL + 0ULL, z0, z1);
            fg_imu_randn_pair(seed, (uint64_t)idx * 8ULL + 1ULL, z2, z3);
            accel_bias[idx * 3 + 0] += a_rw * z0;
            accel_bias[idx * 3 + 1] += a_rw * z1;
            accel_bias[idx * 3 + 2] += a_rw * z2;
        }}
        const real_t g_rw = np[7] * sqrt_dt;
        if (g_rw > R(0.0)) {{
            real_t z0, z1, z2, z3;
            fg_imu_randn_pair(seed, (uint64_t)idx * 8ULL + 2ULL, z0, z1);
            fg_imu_randn_pair(seed, (uint64_t)idx * 8ULL + 3ULL, z2, z3);
            gyro_bias[idx * 3 + 0] += g_rw * z0;
            gyro_bias[idx * 3 + 1] += g_rw * z1;
            gyro_bias[idx * 3 + 2] += g_rw * z2;
        }}

        real_t na0 = R(0.0), na1 = R(0.0), na2 = R(0.0);
        if (np[0] > R(0.0) || np[1] > R(0.0) || np[2] > R(0.0)) {{
            real_t z0, z1, z2, z3;
            fg_imu_randn_pair(seed, (uint64_t)idx * 8ULL + 4ULL, z0, z1);
            fg_imu_randn_pair(seed, (uint64_t)idx * 8ULL + 5ULL, z2, z3);
            na0 = np[0] * z0; na1 = np[1] * z1; na2 = np[2] * z2;
        }}
        real_t ng0 = R(0.0), ng1 = R(0.0), ng2 = R(0.0);
        if (np[3] > R(0.0) || np[4] > R(0.0) || np[5] > R(0.0)) {{
            real_t z0, z1, z2, z3;
            fg_imu_randn_pair(seed, (uint64_t)idx * 8ULL + 6ULL, z0, z1);
            fg_imu_randn_pair(seed, (uint64_t)idx * 8ULL + 7ULL, z2, z3);
            ng0 = np[3] * z0; ng1 = np[4] * z1; ng2 = np[5] * z2;
        }}

        f_scaled[0] += accel_bias[idx * 3 + 0] + na0;
        f_scaled[1] += accel_bias[idx * 3 + 1] + na1;
        f_scaled[2] += accel_bias[idx * 3 + 2] + na2;
        w_scaled[0] += gyro_bias[idx * 3 + 0] + ng0;
        w_scaled[1] += gyro_bias[idx * 3 + 1] + ng1;
        w_scaled[2] += gyro_bias[idx * 3 + 2] + ng2;
    }}

    if (cfg_clip_flags[n * 2 + 0] != 0) {{
        real_t lo = cfg_clips[n * 4 + 0], hi = cfg_clips[n * 4 + 1];
        f_scaled[0] = r_clamp(f_scaled[0], lo, hi);
        f_scaled[1] = r_clamp(f_scaled[1], lo, hi);
        f_scaled[2] = r_clamp(f_scaled[2], lo, hi);
    }}
    if (cfg_clip_flags[n * 2 + 1] != 0) {{
        real_t lo = cfg_clips[n * 4 + 2], hi = cfg_clips[n * 4 + 3];
        w_scaled[0] = r_clamp(w_scaled[0], lo, hi);
        w_scaled[1] = r_clamp(w_scaled[1], lo, hi);
        w_scaled[2] = r_clamp(w_scaled[2], lo, hi);
    }}

    out_lin_acc[idx * 3 + 0] = f_scaled[0];
    out_lin_acc[idx * 3 + 1] = f_scaled[1];
    out_lin_acc[idx * 3 + 2] = f_scaled[2];
    out_ang_vel[idx * 3 + 0] = w_scaled[0];
    out_ang_vel[idx * 3 + 1] = w_scaled[1];
    out_ang_vel[idx * 3 + 2] = w_scaled[2];
}}

extern "C" __global__ void ft_reset_kernel(
    int B, int N,
    const uint8_t* __restrict__ mask,
    real_t* __restrict__ lpf_state,
    real_t* __restrict__ drift_state,
    real_t* __restrict__ tare_offset,
    real_t* __restrict__ last_pre_tare,
    uint8_t* __restrict__ has_state,
    uint8_t* __restrict__ tare_pending
) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N;
    if (idx >= total) return;
    int b = idx / N;
    if (mask != nullptr && mask[b] == 0) return;
    for (int k = 0; k < 6; ++k) {{
        lpf_state[idx * 6 + k] = R(0.0);
        drift_state[idx * 6 + k] = R(0.0);
        tare_offset[idx * 6 + k] = R(0.0);
        last_pre_tare[idx * 6 + k] = R(0.0);
    }}
    has_state[idx] = 0;
    tare_pending[idx] = 0;
}}

extern "C" __global__ void ft_tare_kernel(
    int B, int N,
    const uint8_t* __restrict__ mask,
    const real_t* __restrict__ last_pre_tare,
    const uint8_t* __restrict__ has_state,
    real_t* __restrict__ tare_offset,
    uint8_t* __restrict__ tare_pending
) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N;
    if (idx >= total) return;
    int b = idx / N;
    if (mask != nullptr && mask[b] == 0) return;
    if (has_state[idx] != 0) {{
        for (int k = 0; k < 6; ++k) {{
            tare_offset[idx * 6 + k] = last_pre_tare[idx * 6 + k];
        }}
        tare_pending[idx] = 0;
    }} else {{
        tare_pending[idx] = 1;
    }}
}}

extern "C" __global__ void ft_update_kernel(
    int B, int N,
    real_t dt,
    int wrench_frame,
    int has_quat, int quat_bcast, int wrench_bcast,
    int add_noise, int wrench_order_tf,
    uint64_t rng_step,
    const real_t* __restrict__ gravity_w,
    const real_t* __restrict__ cfg_offset_quat,
    const real_t* __restrict__ cfg_com_mass,
    const real_t* __restrict__ cfg_lpf_cutoff,
    const real_t* __restrict__ cfg_drift_rate,
    const real_t* __restrict__ cfg_noise,
    const real_t* __restrict__ cfg_clips,
    const int32_t* __restrict__ cfg_clip_flags,
    const uint64_t* __restrict__ cfg_seeds,
    const real_t* __restrict__ wrench_in,
    const real_t* __restrict__ quat_in,
    real_t* __restrict__ lpf_state,
    real_t* __restrict__ drift_state,
    real_t* __restrict__ tare_offset,
    real_t* __restrict__ last_pre_tare,
    uint8_t* __restrict__ has_state,
    uint8_t* __restrict__ tare_pending,
    real_t* __restrict__ out_wrench
) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N;
    if (idx >= total) return;
    int b = idx / N;
    int n = idx - b * N;

    real_t q_body[4] = {{R(0.0), R(0.0), R(0.0), R(1.0)}};
    if (has_quat != 0 && quat_in != nullptr) {{
        int q_idx = (quat_bcast != 0) ? b : idx;
        fg_load_unit_quat(quat_in + q_idx * 4, q_body);
    }}
    real_t q_off[4];
    fg_load_unit_quat(cfg_offset_quat + n * 4, q_off);

    real_t q_sens_raw[4], q_sens[4], q_sens_inv[4];
    qmul(q_body, q_off, q_sens_raw);
    unit4(q_sens_raw, q_sens);
    qconj(q_sens, q_sens_inv);

    int w_idx = (wrench_bcast != 0) ? b : idx;
    const real_t* wp = wrench_in + w_idx * 6;
    real_t f_in[3], t_in[3];
    if (wrench_order_tf != 0) {{
        t_in[0] = wp[0]; t_in[1] = wp[1]; t_in[2] = wp[2];
        f_in[0] = wp[3]; f_in[1] = wp[4]; f_in[2] = wp[5];
    }} else {{
        f_in[0] = wp[0]; f_in[1] = wp[1]; f_in[2] = wp[2];
        t_in[0] = wp[3]; t_in[1] = wp[4]; t_in[2] = wp[5];
    }}

    real_t f_loc[3], t_loc[3];
    if (wrench_frame == 2) {{
        qrot(q_sens_inv, f_in, f_loc);
        qrot(q_sens_inv, t_in, t_loc);
    }} else if (wrench_frame == 1) {{
        real_t q_off_inv[4];
        qconj(q_off, q_off_inv);
        qrot(q_off_inv, f_in, f_loc);
        qrot(q_off_inv, t_in, t_loc);
    }} else {{
        f_loc[0] = f_in[0]; f_loc[1] = f_in[1]; f_loc[2] = f_in[2];
        t_loc[0] = t_in[0]; t_loc[1] = t_in[1]; t_loc[2] = t_in[2];
    }}

    const real_t* cm = cfg_com_mass + n * 4;
    const real_t mass = cm[3];
    if (mass != R(0.0)) {{
        const real_t com_loc[3] = {{cm[0], cm[1], cm[2]}};
        real_t g_loc[3];
        qrot(q_sens_inv, gravity_w, g_loc);
        const real_t mg[3] = {{mass * g_loc[0], mass * g_loc[1], mass * g_loc[2]}};
        real_t rxmg[3];
        cross3(com_loc, mg, rxmg);
        f_loc[0] -= mg[0]; f_loc[1] -= mg[1]; f_loc[2] -= mg[2];
        t_loc[0] -= rxmg[0]; t_loc[1] -= rxmg[1]; t_loc[2] -= rxmg[2];
    }}

    const real_t w_comp[6] = {{f_loc[0], f_loc[1], f_loc[2], t_loc[0], t_loc[1], t_loc[2]}};
    const real_t fc = cfg_lpf_cutoff[n];
    real_t lpf[6];
    if (has_state[idx] == 0 || fc <= R(0.0) || dt <= R(0.0)) {{
        for (int k = 0; k < 6; ++k) lpf[k] = w_comp[k];
    }} else {{
        real_t alpha = R(1.0) - r_exp(-R(6.28318530717958647692) * fc * dt);
        real_t oma = R(1.0) - alpha;
        for (int k = 0; k < 6; ++k) {{
            lpf[k] = oma * lpf_state[idx * 6 + k] + alpha * w_comp[k];
        }}
    }}
    for (int k = 0; k < 6; ++k) lpf_state[idx * 6 + k] = lpf[k];
    has_state[idx] = 1;

    real_t pre_tare[6];
    for (int k = 0; k < 6; ++k) {{
        real_t d = drift_state[idx * 6 + k] + cfg_drift_rate[n * 6 + k] * dt;
        drift_state[idx * 6 + k] = d;
        pre_tare[k] = lpf[k] + d;
        last_pre_tare[idx * 6 + k] = pre_tare[k];
    }}

    if (tare_pending[idx] != 0) {{
        for (int k = 0; k < 6; ++k) tare_offset[idx * 6 + k] = pre_tare[k];
        tare_pending[idx] = 0;
    }}

    real_t w_out[6];
    for (int k = 0; k < 6; ++k) w_out[k] = pre_tare[k] - tare_offset[idx * 6 + k];

    if (add_noise != 0) {{
        const real_t f_std = cfg_noise[n * 2 + 0];
        const real_t t_std = cfg_noise[n * 2 + 1];
        const uint64_t seed = cfg_seeds[n] ^ (rng_step * 0x9e3779b97f4a7c15ULL + 0x5555ULL);
        if (f_std > R(0.0)) {{
            real_t z0, z1, z2, z3;
            fg_imu_randn_pair(seed, (uint64_t)idx * 4ULL + 0ULL, z0, z1);
            fg_imu_randn_pair(seed, (uint64_t)idx * 4ULL + 1ULL, z2, z3);
            w_out[0] += f_std * z0; w_out[1] += f_std * z1; w_out[2] += f_std * z2;
        }}
        if (t_std > R(0.0)) {{
            real_t z0, z1, z2, z3;
            fg_imu_randn_pair(seed, (uint64_t)idx * 4ULL + 2ULL, z0, z1);
            fg_imu_randn_pair(seed, (uint64_t)idx * 4ULL + 3ULL, z2, z3);
            w_out[3] += t_std * z0; w_out[4] += t_std * z1; w_out[5] += t_std * z2;
        }}
    }}

    if (cfg_clip_flags[n * 2 + 0] != 0) {{
        real_t lo = cfg_clips[n * 4 + 0], hi = cfg_clips[n * 4 + 1];
        w_out[0] = r_clamp(w_out[0], lo, hi);
        w_out[1] = r_clamp(w_out[1], lo, hi);
        w_out[2] = r_clamp(w_out[2], lo, hi);
    }}
    if (cfg_clip_flags[n * 2 + 1] != 0) {{
        real_t lo = cfg_clips[n * 4 + 2], hi = cfg_clips[n * 4 + 3];
        w_out[3] = r_clamp(w_out[3], lo, hi);
        w_out[4] = r_clamp(w_out[4], lo, hi);
        w_out[5] = r_clamp(w_out[5], lo, hi);
    }}

    real_t* op = out_wrench + idx * 6;
    if (wrench_order_tf != 0) {{
        op[0] = w_out[3]; op[1] = w_out[4]; op[2] = w_out[5];
        op[3] = w_out[0]; op[4] = w_out[1]; op[5] = w_out[2];
    }} else {{
        for (int k = 0; k < 6; ++k) op[k] = w_out[k];
    }}
}}
"""


# ---------------------------------------------------------------------------
# Helpers for Config Parsing & Tensor Normalization
# ---------------------------------------------------------------------------
def _to_vec3_list(val: float | Sequence[float]) -> list[float]:
    if isinstance(val, (int, float)):
        v = float(val)
        return [v, v, v]
    seq = [float(x) for x in val]
    if len(seq) != 3:
        raise ValueError(f'Expected 3-element sequence or scalar, got length {len(seq)}')
    return seq


def _to_vec6_list(val: float | Sequence[float]) -> list[float]:
    if isinstance(val, (int, float)):
        v = float(val)
        return [v] * 6
    seq = [float(x) for x in val]
    if len(seq) != 6:
        raise ValueError(f'Expected 6-element sequence or scalar, got length {len(seq)}')
    return seq


def _parse_misalignment_matrix(val: float | Sequence[float] | Sequence[Sequence[float]] | torch.Tensor) -> list[float]:
    if isinstance(val, (int, float)):
        eps = float(val)
        if eps == 0.0:
            return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        return [1.0, -eps, eps, eps, 1.0, -eps, -eps, eps, 1.0]
    t = torch.as_tensor(val, dtype=torch.float64)
    if t.shape == (3, 3):
        return [float(x) for x in t.reshape(9).tolist()]
    if t.numel() == 9:
        return [float(x) for x in t.reshape(9).tolist()]
    raise ValueError(f'cross_axis_misalignment must be scalar or 3x3 matrix, got shape {tuple(t.shape)}')


def _parse_clip(val: float | tuple[float, float] | None) -> tuple[int, float, float]:
    if val is None:
        return 0, -1e30, 1e30
    if isinstance(val, (int, float)):
        c = abs(float(val))
        return 1, -c, c
    lo, hi = float(val[0]), float(val[1])
    if lo > hi:
        raise ValueError(f'Invalid clip range ({lo}, {hi})')
    return 1, lo, hi


def _env_ids_to_mask(
    env_ids: torch.Tensor | Sequence[int] | None,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor | None:
    if env_ids is None:
        return None
    if isinstance(env_ids, torch.Tensor):
        if env_ids.dtype == torch.bool:
            m = env_ids.to(device=device, dtype=torch.uint8).reshape(-1)
            if m.numel() != batch_size:
                raise ValueError(f'Bool env mask length {m.numel()} != batch_size {batch_size}')
            return m.contiguous()
        idx = env_ids.to(device=device, dtype=torch.long).reshape(-1)
    else:
        idx = torch.as_tensor(list(env_ids), device=device, dtype=torch.long).reshape(-1)
    mask = torch.zeros((batch_size,), device=device, dtype=torch.uint8)
    if idx.numel() > 0:
        mask[idx] = 1
    return mask


# ---------------------------------------------------------------------------
# 1. Batched GPU/CPU Sim2Real IMU Sensor
# ---------------------------------------------------------------------------
@dataclass
class ImuSensorCfg:
    """Configuration for a 6-axis Sim2Real IMU sensor (``xyzw`` quaternions, ``+Z`` up world)."""

    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    offset_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    accel_noise_std: float | tuple[float, float, float] = 0.0
    gyro_noise_std: float | tuple[float, float, float] = 0.0
    accel_bias_init_std: float = 0.0
    gyro_bias_init_std: float = 0.0
    accel_bias_rw: float = 0.0
    gyro_bias_rw: float = 0.0
    accel_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    gyro_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    cross_axis_misalignment: float | Sequence[Sequence[float]] = 0.0
    accel_clip: float | tuple[float, float] | None = None
    gyro_clip: float | tuple[float, float] | None = None
    seed: int = 0


class GpuImuSensor:
    """Batched ``[B, n_imus, 3]`` Sim2Real IMU on GPU (fused NVRTC) or CPU.

    Supports both analytical acceleration inputs (``lin_acc``, ``ang_vel``, ``ang_acc``) and
    finite-differenced velocity inputs (``lin_vel``, ``ang_vel``, ``dt``), modeling lever-arm
    tangential/centripetal accelerations ``a_site = a_body + alpha x r_w + omega x (omega x r_w)``,
    specific force ``R_imu^T (a_site - gravity)``, cross-axis misalignment, scaling, Allan-variance
    Brownian bias walk (``bias += sigma_rw * sqrt(dt) * randn``), white noise, and clipping.
    """

    BLOCK_THREADS: int = 256

    def __init__(
        self,
        cfg: ImuSensorCfg | Sequence[ImuSensorCfg] | None = None,
        *,
        batch_size: int | None = None,
        n_imus: int | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')

        if cfg is None:
            cfgs = [ImuSensorCfg() for _ in range(int(n_imus or 1))]
        elif isinstance(cfg, ImuSensorCfg):
            cfgs = [cfg for _ in range(int(n_imus or 1))]
        else:
            cfgs = list(cfg)
            if not cfgs:
                raise ValueError('cfg sequence must be non-empty')
            if n_imus is not None and len(cfgs) != int(n_imus):
                raise ValueError(f'len(cfg)={len(cfgs)} != n_imus={n_imus}')

        self.cfgs: list[ImuSensorCfg] = cfgs
        self.n_imus: int = len(cfgs)
        self.device: torch.device = _default_device(device)
        self.dtype: torch.dtype = dtype
        self.use_fp64: bool = dtype == torch.float64
        self._use_cuda: bool = self.device.type == 'cuda' and is_gpu_imu_available()
        self._c_real = ctypes.c_double if self.use_fp64 else ctypes.c_float
        self._mod: NvrtcModule | None = None
        if self._use_cuda:
            with torch.cuda.device(self.device):
                self._mod = _get_imu_ft_module(use_fp64=self.use_fp64)

        dev, dt = self.device, self.dtype
        self._gravity = torch.tensor(cfgs[0].gravity, device=dev, dtype=dt).reshape(3).contiguous()

        off_pos = [list(c.offset_pos) for c in cfgs]
        off_quat_t = torch.tensor([list(c.offset_quat) for c in cfgs], device=dev, dtype=dt)
        off_quat_t = unit(off_quat_t).contiguous()

        accel_mats: list[list[float]] = []
        gyro_mats: list[list[float]] = []
        noise_rows: list[list[float]] = []
        bias_init_rows: list[list[float]] = []
        clip_rows: list[list[float]] = []
        clip_flag_rows: list[list[int]] = []
        seeds: list[int] = []

        for idx, c in enumerate(cfgs):
            m_raw = torch.tensor(_parse_misalignment_matrix(c.cross_axis_misalignment), dtype=dt).reshape(3, 3)
            sa = torch.tensor(_to_vec3_list(c.accel_scale), dtype=dt)[:, None]
            sg = torch.tensor(_to_vec3_list(c.gyro_scale), dtype=dt)[:, None]
            accel_mats.append((sa * m_raw).reshape(9).tolist())
            gyro_mats.append((sg * m_raw).reshape(9).tolist())

            an = _to_vec3_list(c.accel_noise_std)
            gn = _to_vec3_list(c.gyro_noise_std)
            noise_rows.append([*an, *gn, float(c.accel_bias_rw), float(c.gyro_bias_rw)])
            bias_init_rows.append([float(c.accel_bias_init_std), float(c.gyro_bias_init_std)])

            af, alo, ahi = _parse_clip(c.accel_clip)
            gf, glo, ghi = _parse_clip(c.gyro_clip)
            clip_rows.append([alo, ahi, glo, ghi])
            clip_flag_rows.append([af, gf])
            seeds.append((int(c.seed) + idx * 1000003) & 0xFFFFFFFFFFFFFFFF)

        self._cfg_offset_pos = torch.tensor(off_pos, device=dev, dtype=dt).contiguous()
        self._cfg_offset_quat = off_quat_t
        self._cfg_accel_mat = torch.tensor(accel_mats, device=dev, dtype=dt).reshape(self.n_imus, 3, 3).contiguous()
        self._cfg_gyro_mat = torch.tensor(gyro_mats, device=dev, dtype=dt).reshape(self.n_imus, 3, 3).contiguous()
        self._cfg_noise = torch.tensor(noise_rows, device=dev, dtype=dt).contiguous()
        self._cfg_bias_init = torch.tensor(bias_init_rows, device=dev, dtype=dt).contiguous()
        self._cfg_clips = torch.tensor(clip_rows, device=dev, dtype=dt).contiguous()
        self._cfg_clip_flags = torch.tensor(clip_flag_rows, device=dev, dtype=torch.int32).contiguous()
        self._cfg_seeds = torch.tensor(seeds, device=dev, dtype=torch.int64).contiguous()

        self._rng_step: int = 0
        self._cpu_gen: torch.Generator | None = None
        if not self._use_cuda:
            self._cpu_gen = torch.Generator(device=dev)
            self._cpu_gen.manual_seed(int(cfgs[0].seed) & 0x7FFFFFFFFFFFFFFF)

        self.batch_size: int | None = None
        self._prev_lin_vel: torch.Tensor | None = None
        self._prev_ang_vel: torch.Tensor | None = None
        self._has_prev: torch.Tensor | None = None
        self.accel_bias: torch.Tensor | None = None
        self.gyro_bias: torch.Tensor | None = None
        self.last_lin_acc: torch.Tensor | None = None
        self.last_ang_vel: torch.Tensor | None = None

        if batch_size is not None:
            self._ensure_allocated(int(batch_size))
            self.reset()

    def _ensure_allocated(self, B: int) -> None:
        if B < 1:
            raise ValueError(f'batch_size must be >= 1, got {B}')
        if self.batch_size is not None:
            if B != self.batch_size:
                raise ValueError(f'Batch size mismatch: expected {self.batch_size}, got {B}')
            return
        dev, dt, N = self.device, self.dtype, self.n_imus
        self.batch_size = B
        self._prev_lin_vel = torch.zeros((B, N, 3), device=dev, dtype=dt)
        self._prev_ang_vel = torch.zeros((B, N, 3), device=dev, dtype=dt)
        self._has_prev = torch.zeros((B, N), device=dev, dtype=torch.uint8)
        self.accel_bias = torch.zeros((B, N, 3), device=dev, dtype=dt)
        self.gyro_bias = torch.zeros((B, N, 3), device=dev, dtype=dt)
        self.last_lin_acc = torch.zeros((B, N, 3), device=dev, dtype=dt)
        self.last_ang_vel = torch.zeros((B, N, 3), device=dev, dtype=dt)

    def reset(self, env_ids: torch.Tensor | Sequence[int] | None = None) -> None:
        """Reset finite-difference history and re-sample initial static biases (zero host sync on GPU)."""
        if self.batch_size is None:
            return
        B, N = self.batch_size, self.n_imus
        assert self._prev_lin_vel is not None and self._prev_ang_vel is not None
        assert self._has_prev is not None and self.accel_bias is not None and self.gyro_bias is not None

        mask_u8 = _env_ids_to_mask(env_ids, B, self.device)
        self._rng_step += 1

        if self._use_cuda and self._mod is not None:
            total = B * N
            blocks = (total + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            args = [
                ctypes.c_int(B),
                ctypes.c_int(N),
                _ptr(mask_u8),
                ctypes.c_uint64(self._rng_step),
                _ptr(self._cfg_bias_init),
                _ptr(self._cfg_seeds),
                _ptr(self._prev_lin_vel),
                _ptr(self._prev_ang_vel),
                _ptr(self._has_prev),
                _ptr(self.accel_bias),
                _ptr(self.gyro_bias),
            ]
            with torch.cuda.device(self.device):
                self._mod.launch('imu_reset_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)
            return

        # CPU fallback
        assert self._cpu_gen is not None
        a_std = self._cfg_bias_init[:, 0].reshape(1, N, 1)
        g_std = self._cfg_bias_init[:, 1].reshape(1, N, 1)
        a_sample = torch.randn((B, N, 3), generator=self._cpu_gen, device=self.device, dtype=self.dtype) * a_std
        g_sample = torch.randn((B, N, 3), generator=self._cpu_gen, device=self.device, dtype=self.dtype) * g_std
        if mask_u8 is None:
            self._prev_lin_vel.zero_()
            self._prev_ang_vel.zero_()
            self._has_prev.zero_()
            self.accel_bias.copy_(a_sample)
            self.gyro_bias.copy_(g_sample)
        else:
            m_b = mask_u8.view(torch.bool)[:, None, None]
            self._prev_lin_vel.copy_(torch.where(m_b, torch.zeros_like(self._prev_lin_vel), self._prev_lin_vel))
            self._prev_ang_vel.copy_(torch.where(m_b, torch.zeros_like(self._prev_ang_vel), self._prev_ang_vel))
            self._has_prev.copy_(torch.where(mask_u8.view(torch.bool)[:, None], torch.zeros_like(self._has_prev), self._has_prev))
            self.accel_bias.copy_(torch.where(m_b, a_sample, self.accel_bias))
            self.gyro_bias.copy_(torch.where(m_b, g_sample, self.gyro_bias))

    def _normalize_input(self, t: torch.Tensor | None, dim: int, B: int) -> tuple[torch.Tensor | None, bool]:
        if t is None:
            return None, False
        x = torch.as_tensor(t, device=self.device, dtype=self.dtype)
        if x.ndim == 1:
            x = x[None, None, :].expand(B, 1, dim)
            return x.contiguous(), True
        if x.ndim == 2:
            if x.shape != (B, dim):
                raise ValueError(f'Expected shape ({B}, {dim}), got {tuple(x.shape)}')
            return x.unsqueeze(1).contiguous(), True
        if x.ndim == 3:
            if x.shape[0] != B or x.shape[2] != dim:
                raise ValueError(f'Expected shape ({B}, {self.n_imus}|1, {dim}), got {tuple(x.shape)}')
            if x.shape[1] == 1:
                return x.contiguous(), True
            if x.shape[1] != self.n_imus:
                raise ValueError(f'Expected n_imus={self.n_imus} or 1, got {x.shape[1]}')
            return x.contiguous(), False
        raise ValueError(f'Unsupported tensor rank {x.ndim} for IMU input')

    def update(
        self,
        quat: torch.Tensor | None = None,
        ang_vel: torch.Tensor | None = None,
        *,
        lin_acc: torch.Tensor | None = None,
        ang_acc: torch.Tensor | None = None,
        lin_vel: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
        dt: float = 0.005,
        body_pose: torch.Tensor | None = None,
        body_vel: torch.Tensor | None = None,
        quat_w: torch.Tensor | None = None,
        ang_vel_w: torch.Tensor | None = None,
        lin_vel_w: torch.Tensor | None = None,
        lin_acc_w: torch.Tensor | None = None,
        ang_acc_w: torch.Tensor | None = None,
        add_noise: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update IMU measurements for one step.

        Returns ``(lin_acc_b, ang_vel_b)`` each of shape ``[B, n_imus, 3]``.
        """
        _ = pos
        if body_pose is not None and quat is None and quat_w is None:
            bp = torch.as_tensor(body_pose, device=self.device, dtype=self.dtype)
            quat = bp[..., 3:7]
        if body_vel is not None and lin_vel is None and lin_vel_w is None and ang_vel is None and ang_vel_w is None:
            bv = torch.as_tensor(body_vel, device=self.device, dtype=self.dtype)
            lin_vel = bv[..., :3]
            ang_vel = bv[..., 3:6]

        q_in = quat if quat is not None else quat_w
        w_in = ang_vel if ang_vel is not None else ang_vel_w
        v_in = lin_vel if lin_vel is not None else lin_vel_w
        la_in = lin_acc if lin_acc is not None else lin_acc_w
        aa_in = ang_acc if ang_acc is not None else ang_acc_w

        # Infer batch size from first non-None tensor
        ref = next((x for x in (q_in, w_in, v_in, la_in, aa_in) if x is not None), None)
        if ref is None:
            if self.batch_size is None:
                raise ValueError('At least one state tensor must be passed when batch_size was not set')
            B = self.batch_size
        else:
            ref_t = torch.as_tensor(ref)
            B = 1 if ref_t.ndim == 1 else int(ref_t.shape[0])

        first_alloc = self.batch_size is None
        self._ensure_allocated(B)
        if first_alloc:
            self.reset()

        assert self._prev_lin_vel is not None and self._prev_ang_vel is not None
        assert self._has_prev is not None and self.accel_bias is not None and self.gyro_bias is not None

        q_t, q_bcast = self._normalize_input(q_in, 4, B)
        w_t, w_bcast = self._normalize_input(w_in, 3, B)
        v_t, v_bcast = self._normalize_input(v_in, 3, B)
        la_t, la_bcast = self._normalize_input(la_in, 3, B)
        aa_t, aa_bcast = self._normalize_input(aa_in, 3, B)

        vel_fd_mode = 1 if (la_t is None and v_t is not None) else 0
        dt_val = float(dt)
        self._rng_step += 1

        N = self.n_imus
        out_acc = torch.empty((B, N, 3), device=self.device, dtype=self.dtype)
        out_gyro = torch.empty((B, N, 3), device=self.device, dtype=self.dtype)

        if self._use_cuda and self._mod is not None:
            total = B * N
            blocks = (total + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            c_real = self._c_real
            args = [
                ctypes.c_int(B),
                ctypes.c_int(N),
                c_real(dt_val),
                ctypes.c_int(vel_fd_mode),
                ctypes.c_int(1 if la_t is not None else 0),
                ctypes.c_int(1 if aa_t is not None else 0),
                ctypes.c_int(1 if v_t is not None else 0),
                ctypes.c_int(1 if w_t is not None else 0),
                ctypes.c_int(1 if q_bcast else 0),
                ctypes.c_int(1 if v_bcast else 0),
                ctypes.c_int(1 if w_bcast else 0),
                ctypes.c_int(1 if la_bcast else 0),
                ctypes.c_int(1 if aa_bcast else 0),
                ctypes.c_int(1 if add_noise else 0),
                ctypes.c_uint64(self._rng_step),
                _ptr(self._gravity),
                _ptr(self._cfg_offset_pos),
                _ptr(self._cfg_offset_quat),
                _ptr(self._cfg_accel_mat),
                _ptr(self._cfg_gyro_mat),
                _ptr(self._cfg_noise),
                _ptr(self._cfg_clips),
                _ptr(self._cfg_clip_flags),
                _ptr(self._cfg_seeds),
                _ptr(q_t),
                _ptr(w_t),
                _ptr(la_t),
                _ptr(aa_t),
                _ptr(v_t),
                _ptr(self._prev_lin_vel),
                _ptr(self._prev_ang_vel),
                _ptr(self._has_prev),
                _ptr(self.accel_bias),
                _ptr(self.gyro_bias),
                _ptr(out_acc),
                _ptr(out_gyro),
            ]
            with torch.cuda.device(self.device):
                self._mod.launch('imu_update_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)
            self.last_lin_acc = out_acc
            self.last_ang_vel = out_gyro
            return out_acc, out_gyro

        # CPU PyTorch fallback (bit-equivalent formulation)
        dev, dtp = self.device, self.dtype
        if q_t is None:
            q_body = torch.zeros((B, N, 4), device=dev, dtype=dtp)
            q_body[..., 3] = 1.0
        else:
            q_body = unit(q_t.expand(B, N, 4))

        q_off = self._cfg_offset_quat[None, :, :].expand(B, N, 4)
        q_imu = unit(quat_mul(q_body, q_off))
        q_imu_inv = quat_conj(q_imu)

        w_w = torch.zeros((B, N, 3), device=dev, dtype=dtp) if w_t is None else w_t.expand(B, N, 3)
        v_w = torch.zeros((B, N, 3), device=dev, dtype=dtp) if v_t is None else v_t.expand(B, N, 3)

        if vel_fd_mode:
            hp = self._has_prev.view(torch.bool)[:, :, None]
            if dt_val > 0.0:
                a_body = torch.where(hp, (v_w - self._prev_lin_vel) / dt_val, torch.zeros_like(v_w))
                if aa_t is not None:
                    alpha_w = aa_t.expand(B, N, 3)
                else:
                    alpha_w = torch.where(hp, (w_w - self._prev_ang_vel) / dt_val, torch.zeros_like(w_w))
            else:
                a_body = torch.zeros_like(v_w)
                alpha_w = torch.zeros_like(w_w) if aa_t is None else aa_t.expand(B, N, 3)
            self._prev_lin_vel.copy_(v_w)
            self._prev_ang_vel.copy_(w_w)
            self._has_prev.fill_(1)
        else:
            a_body = torch.zeros((B, N, 3), device=dev, dtype=dtp) if la_t is None else la_t.expand(B, N, 3)
            alpha_w = torch.zeros((B, N, 3), device=dev, dtype=dtp) if aa_t is None else aa_t.expand(B, N, 3)

        r_w = quat_rotate(q_body, self._cfg_offset_pos[None, :, :].expand(B, N, 3))
        a_site = a_body + cross(alpha_w, r_w) + cross(w_w, cross(w_w, r_w))
        a_spec_w = a_site - self._gravity.view(1, 1, 3)

        f_imu = quat_rotate(q_imu_inv, a_spec_w)
        w_imu = quat_rotate(q_imu_inv, w_w)

        f_scaled = torch.einsum('nij,bnj->bni', self._cfg_accel_mat, f_imu)
        w_scaled = torch.einsum('nij,bnj->bni', self._cfg_gyro_mat, w_imu)

        if add_noise:
            assert self._cpu_gen is not None
            sqrt_dt = math.sqrt(max(dt_val, 0.0))
            a_rw = self._cfg_noise[:, 6].reshape(1, N, 1) * sqrt_dt
            g_rw = self._cfg_noise[:, 7].reshape(1, N, 1) * sqrt_dt
            if float(a_rw.max().item()) > 0.0:
                self.accel_bias.add_(a_rw * torch.randn((B, N, 3), generator=self._cpu_gen, device=dev, dtype=dtp))
            if float(g_rw.max().item()) > 0.0:
                self.gyro_bias.add_(g_rw * torch.randn((B, N, 3), generator=self._cpu_gen, device=dev, dtype=dtp))
            a_ns = self._cfg_noise[:, 0:3].reshape(1, N, 3)
            g_ns = self._cfg_noise[:, 3:6].reshape(1, N, 3)
            na = a_ns * torch.randn((B, N, 3), generator=self._cpu_gen, device=dev, dtype=dtp)
            ng = g_ns * torch.randn((B, N, 3), generator=self._cpu_gen, device=dev, dtype=dtp)
            f_scaled = f_scaled + self.accel_bias + na
            w_scaled = w_scaled + self.gyro_bias + ng

        for n in range(N):
            if int(self._cfg_clip_flags[n, 0].item()) != 0:
                f_scaled[:, n, :].clamp_(float(self._cfg_clips[n, 0].item()), float(self._cfg_clips[n, 1].item()))
            if int(self._cfg_clip_flags[n, 1].item()) != 0:
                w_scaled[:, n, :].clamp_(float(self._cfg_clips[n, 2].item()), float(self._cfg_clips[n, 3].item()))

        out_acc.copy_(f_scaled)
        out_gyro.copy_(w_scaled)
        self.last_lin_acc = out_acc
        self.last_ang_vel = out_gyro
        return out_acc, out_gyro


# ---------------------------------------------------------------------------
# 2. Batched GPU/CPU 6-Axis Force/Torque Sensor
# ---------------------------------------------------------------------------
@dataclass
class ForceTorqueSensorCfg:
    """Configuration for a 6-axis Force/Torque sensor ``[fx, fy, fz, tx, ty, tz]``."""

    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    sensor_mass: float = 0.0
    com_local: tuple[float, float, float] = (0.0, 0.0, 0.0)
    offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    offset_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    cutoff_hz: float = 0.0
    drift_rate_per_s: float | tuple[float, float, float, float, float, float] = 0.0
    force_noise_std: float = 0.0
    torque_noise_std: float = 0.0
    force_clip: float | tuple[float, float] | None = None
    torque_clip: float | tuple[float, float] | None = None
    wrench_order: str = 'force_torque'  # 'force_torque' | 'torque_force'
    seed: int = 0


class GpuForceTorqueSensor:
    """Batched ``[B, n_ft, 6]`` 6-axis Force/Torque sensor on GPU (fused NVRTC) or CPU.

    Features:
      - Gravity compensation subtracting ``m * g_local`` and ``com_local x (m * g_local)``
        from local wrench (using mounting orientation ``q_body * offset_quat``).
      - 1st-order exponential low-pass filter (``alpha = 1 - exp(-2*pi*cutoff_hz*dt)``).
      - Thermal linear drift (``drift += drift_rate_per_s * dt``).
      - Baseline ``.tare(env_ids=None)`` subtraction + zero-sync GPU updates.
    """

    BLOCK_THREADS: int = 256

    def __init__(
        self,
        cfg: ForceTorqueSensorCfg | Sequence[ForceTorqueSensorCfg] | None = None,
        *,
        batch_size: int | None = None,
        n_ft: int | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')

        if cfg is None:
            cfgs = [ForceTorqueSensorCfg() for _ in range(int(n_ft or 1))]
        elif isinstance(cfg, ForceTorqueSensorCfg):
            cfgs = [cfg for _ in range(int(n_ft or 1))]
        else:
            cfgs = list(cfg)
            if not cfgs:
                raise ValueError('cfg sequence must be non-empty')
            if n_ft is not None and len(cfgs) != int(n_ft):
                raise ValueError(f'len(cfg)={len(cfgs)} != n_ft={n_ft}')

        order0 = cfgs[0].wrench_order
        if order0 not in ('force_torque', 'torque_force'):
            raise ValueError(f'wrench_order must be "force_torque" or "torque_force", got {order0!r}')
        for c in cfgs:
            if c.wrench_order != order0:
                raise ValueError('All ForceTorqueSensorCfg entries in one bank must share wrench_order')

        self.cfgs: list[ForceTorqueSensorCfg] = cfgs
        self.n_ft: int = len(cfgs)
        self.wrench_order: str = order0
        self.device: torch.device = _default_device(device)
        self.dtype: torch.dtype = dtype
        self.use_fp64: bool = dtype == torch.float64
        self._use_cuda: bool = self.device.type == 'cuda' and is_gpu_imu_available()
        self._c_real = ctypes.c_double if self.use_fp64 else ctypes.c_float
        self._mod: NvrtcModule | None = None
        if self._use_cuda:
            with torch.cuda.device(self.device):
                self._mod = _get_imu_ft_module(use_fp64=self.use_fp64)

        dev, dt = self.device, self.dtype
        self._gravity = torch.tensor(cfgs[0].gravity, device=dev, dtype=dt).reshape(3).contiguous()
        self._cfg_offset_quat = unit(torch.tensor([list(c.offset_quat) for c in cfgs], device=dev, dtype=dt)).contiguous()
        self._cfg_com_mass = torch.tensor(
            [[*c.com_local, float(c.sensor_mass)] for c in cfgs], device=dev, dtype=dt
        ).contiguous()
        self._cfg_lpf_cutoff = torch.tensor([float(c.cutoff_hz) for c in cfgs], device=dev, dtype=dt).contiguous()
        self._cfg_drift_rate = torch.tensor(
            [_to_vec6_list(c.drift_rate_per_s) for c in cfgs], device=dev, dtype=dt
        ).contiguous()
        self._cfg_noise = torch.tensor(
            [[float(c.force_noise_std), float(c.torque_noise_std)] for c in cfgs], device=dev, dtype=dt
        ).contiguous()

        clips: list[list[float]] = []
        clip_flags: list[list[int]] = []
        seeds: list[int] = []
        for idx, c in enumerate(cfgs):
            ff, flo, fhi = _parse_clip(c.force_clip)
            tf, tlo, thi = _parse_clip(c.torque_clip)
            clips.append([flo, fhi, tlo, thi])
            clip_flags.append([ff, tf])
            seeds.append((int(c.seed) + idx * 1000003) & 0xFFFFFFFFFFFFFFFF)

        self._cfg_clips = torch.tensor(clips, device=dev, dtype=dt).contiguous()
        self._cfg_clip_flags = torch.tensor(clip_flags, device=dev, dtype=torch.int32).contiguous()
        self._cfg_seeds = torch.tensor(seeds, device=dev, dtype=torch.int64).contiguous()

        self._rng_step: int = 0
        self._cpu_gen: torch.Generator | None = None
        if not self._use_cuda:
            self._cpu_gen = torch.Generator(device=dev)
            self._cpu_gen.manual_seed(int(cfgs[0].seed) & 0x7FFFFFFFFFFFFFFF)

        self.batch_size: int | None = None
        self._lpf_state: torch.Tensor | None = None
        self._drift_state: torch.Tensor | None = None
        self._tare_offset: torch.Tensor | None = None
        self._last_pre_tare: torch.Tensor | None = None
        self._has_state: torch.Tensor | None = None
        self._tare_pending: torch.Tensor | None = None
        self._tare_all_on_first_alloc: bool = False
        self.last_wrench: torch.Tensor | None = None

        if batch_size is not None:
            self._ensure_allocated(int(batch_size))
            self.reset()

    def _ensure_allocated(self, B: int) -> None:
        if B < 1:
            raise ValueError(f'batch_size must be >= 1, got {B}')
        if self.batch_size is not None:
            if B != self.batch_size:
                raise ValueError(f'Batch size mismatch: expected {self.batch_size}, got {B}')
            return
        dev, dt, N = self.device, self.dtype, self.n_ft
        self.batch_size = B
        self._lpf_state = torch.zeros((B, N, 6), device=dev, dtype=dt)
        self._drift_state = torch.zeros((B, N, 6), device=dev, dtype=dt)
        self._tare_offset = torch.zeros((B, N, 6), device=dev, dtype=dt)
        self._last_pre_tare = torch.zeros((B, N, 6), device=dev, dtype=dt)
        self._has_state = torch.zeros((B, N), device=dev, dtype=torch.uint8)
        self._tare_pending = torch.full(
            (B, N), 1 if self._tare_all_on_first_alloc else 0, device=dev, dtype=torch.uint8
        )
        self._tare_all_on_first_alloc = False
        self.last_wrench = torch.zeros((B, N, 6), device=dev, dtype=dt)

    def reset(self, env_ids: torch.Tensor | Sequence[int] | None = None) -> None:
        """Reset filter memory, thermal drift, and tare baseline."""
        if self.batch_size is None:
            self._tare_all_on_first_alloc = False
            return
        B, N = self.batch_size, self.n_ft
        assert self._lpf_state is not None and self._drift_state is not None
        assert self._tare_offset is not None and self._last_pre_tare is not None
        assert self._has_state is not None and self._tare_pending is not None

        mask_u8 = _env_ids_to_mask(env_ids, B, self.device)
        if self._use_cuda and self._mod is not None:
            total = B * N
            blocks = (total + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            args = [
                ctypes.c_int(B),
                ctypes.c_int(N),
                _ptr(mask_u8),
                _ptr(self._lpf_state),
                _ptr(self._drift_state),
                _ptr(self._tare_offset),
                _ptr(self._last_pre_tare),
                _ptr(self._has_state),
                _ptr(self._tare_pending),
            ]
            with torch.cuda.device(self.device):
                self._mod.launch('ft_reset_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)
            return

        if mask_u8 is None:
            self._lpf_state.zero_()
            self._drift_state.zero_()
            self._tare_offset.zero_()
            self._last_pre_tare.zero_()
            self._has_state.zero_()
            self._tare_pending.zero_()
        else:
            m_b = mask_u8.view(torch.bool)
            m6 = m_b[:, None, None]
            m1 = m_b[:, None]
            self._lpf_state.copy_(torch.where(m6, torch.zeros_like(self._lpf_state), self._lpf_state))
            self._drift_state.copy_(torch.where(m6, torch.zeros_like(self._drift_state), self._drift_state))
            self._tare_offset.copy_(torch.where(m6, torch.zeros_like(self._tare_offset), self._tare_offset))
            self._last_pre_tare.copy_(torch.where(m6, torch.zeros_like(self._last_pre_tare), self._last_pre_tare))
            self._has_state.copy_(torch.where(m1, torch.zeros_like(self._has_state), self._has_state))
            self._tare_pending.copy_(torch.where(m1, torch.zeros_like(self._tare_pending), self._tare_pending))

    def tare(
        self,
        env_ids: torch.Tensor | Sequence[int] | None = None,
        *,
        baseline: torch.Tensor | None = None,
    ) -> None:
        """Capture current (or explicit) wrench baseline for zero-referencing subsequent measurements."""
        if baseline is not None:
            bt = torch.as_tensor(baseline, device=self.device, dtype=self.dtype)
            B = 1 if bt.ndim == 1 else int(bt.shape[0])
            self._ensure_allocated(B)
            assert self._tare_offset is not None and self._tare_pending is not None
            if bt.ndim == 1:
                bt = bt[None, None, :].expand(B, self.n_ft, 6)
            elif bt.ndim == 2:
                bt = bt[:, None, :].expand(B, self.n_ft, 6)
            if env_ids is None:
                self._tare_offset.copy_(bt)
                self._tare_pending.zero_()
            else:
                mask_u8 = _env_ids_to_mask(env_ids, B, self.device)
                assert mask_u8 is not None
                mb = mask_u8.view(torch.bool)
                self._tare_offset.copy_(torch.where(mb[:, None, None], bt, self._tare_offset))
                self._tare_pending.copy_(torch.where(mb[:, None], torch.zeros_like(self._tare_pending), self._tare_pending))
            return

        if self.batch_size is None:
            if env_ids is None:
                self._tare_all_on_first_alloc = True
            return
        B, N = self.batch_size, self.n_ft
        assert self._tare_offset is not None and self._last_pre_tare is not None
        assert self._has_state is not None and self._tare_pending is not None

        mask_u8 = _env_ids_to_mask(env_ids, B, self.device)
        if self._use_cuda and self._mod is not None:
            total = B * N
            blocks = (total + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            args = [
                ctypes.c_int(B),
                ctypes.c_int(N),
                _ptr(mask_u8),
                _ptr(self._last_pre_tare),
                _ptr(self._has_state),
                _ptr(self._tare_offset),
                _ptr(self._tare_pending),
            ]
            with torch.cuda.device(self.device):
                self._mod.launch('ft_tare_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)
            return

        hs = self._has_state.view(torch.bool)
        if mask_u8 is None:
            sel = torch.ones((B, N), device=self.device, dtype=torch.bool)
        else:
            sel = mask_u8.view(torch.bool)[:, None].expand(B, N)
        cap = sel & hs
        pend = sel & (~hs)
        self._tare_offset.copy_(torch.where(cap[:, :, None], self._last_pre_tare, self._tare_offset))
        self._tare_pending.copy_(torch.where(cap, torch.zeros_like(self._tare_pending), torch.where(pend, torch.ones_like(self._tare_pending), self._tare_pending)))

    def update(
        self,
        wrench: torch.Tensor,
        quat: torch.Tensor | None = None,
        *,
        dt: float = 0.005,
        wrench_frame: str = 'local',
        add_noise: bool = True,
    ) -> torch.Tensor:
        """Process raw 6-axis wrench ``[B, (n_ft,) 6]`` -> filtered, compensated, tared ``[B, n_ft, 6]``."""
        if wrench_frame not in ('local', 'body', 'world'):
            raise ValueError(f'wrench_frame must be "local", "body", or "world", got {wrench_frame!r}')
        frame_code = {'local': 0, 'body': 1, 'world': 2}[wrench_frame]

        w_in = torch.as_tensor(wrench, device=self.device, dtype=self.dtype)
        if w_in.ndim == 1:
            if w_in.numel() != 6:
                raise ValueError(f'Expected 6-element wrench, got {tuple(w_in.shape)}')
            B = 1
            w_t = w_in[None, None, :].contiguous()
            w_bcast = True
        elif w_in.ndim == 2:
            if w_in.shape[1] != 6:
                raise ValueError(f'Expected shape (B, 6), got {tuple(w_in.shape)}')
            B = int(w_in.shape[0])
            w_t = w_in.unsqueeze(1).contiguous()
            w_bcast = True
        elif w_in.ndim == 3:
            if w_in.shape[2] != 6 or w_in.shape[1] not in (1, self.n_ft):
                raise ValueError(f'Expected shape (B, {self.n_ft}|1, 6), got {tuple(w_in.shape)}')
            B = int(w_in.shape[0])
            w_t = w_in.contiguous()
            w_bcast = w_in.shape[1] == 1
        else:
            raise ValueError(f'Unsupported wrench rank {w_in.ndim}')

        self._ensure_allocated(B)
        assert self._lpf_state is not None and self._drift_state is not None
        assert self._tare_offset is not None and self._last_pre_tare is not None
        assert self._has_state is not None and self._tare_pending is not None

        q_t: torch.Tensor | None = None
        q_bcast = False
        if quat is not None:
            qt = torch.as_tensor(quat, device=self.device, dtype=self.dtype)
            if qt.ndim == 1:
                q_t = qt[None, None, :].contiguous()
                q_bcast = True
            elif qt.ndim == 2:
                if qt.shape != (B, 4):
                    raise ValueError(f'Expected quat shape ({B}, 4), got {tuple(qt.shape)}')
                q_t = qt.unsqueeze(1).contiguous()
                q_bcast = True
            elif qt.ndim == 3:
                if qt.shape[0] != B or qt.shape[2] != 4 or qt.shape[1] not in (1, self.n_ft):
                    raise ValueError(f'Expected quat shape ({B}, {self.n_ft}|1, 4), got {tuple(qt.shape)}')
                q_t = qt.contiguous()
                q_bcast = qt.shape[1] == 1
            else:
                raise ValueError(f'Unsupported quat rank {qt.ndim}')

        N = self.n_ft
        dt_val = float(dt)
        self._rng_step += 1
        order_tf = 1 if self.wrench_order == 'torque_force' else 0
        out_w = torch.empty((B, N, 6), device=self.device, dtype=self.dtype)

        if self._use_cuda and self._mod is not None:
            total = B * N
            blocks = (total + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            c_real = self._c_real
            args = [
                ctypes.c_int(B),
                ctypes.c_int(N),
                c_real(dt_val),
                ctypes.c_int(frame_code),
                ctypes.c_int(1 if q_t is not None else 0),
                ctypes.c_int(1 if q_bcast else 0),
                ctypes.c_int(1 if w_bcast else 0),
                ctypes.c_int(1 if add_noise else 0),
                ctypes.c_int(order_tf),
                ctypes.c_uint64(self._rng_step),
                _ptr(self._gravity),
                _ptr(self._cfg_offset_quat),
                _ptr(self._cfg_com_mass),
                _ptr(self._cfg_lpf_cutoff),
                _ptr(self._cfg_drift_rate),
                _ptr(self._cfg_noise),
                _ptr(self._cfg_clips),
                _ptr(self._cfg_clip_flags),
                _ptr(self._cfg_seeds),
                _ptr(w_t),
                _ptr(q_t),
                _ptr(self._lpf_state),
                _ptr(self._drift_state),
                _ptr(self._tare_offset),
                _ptr(self._last_pre_tare),
                _ptr(self._has_state),
                _ptr(self._tare_pending),
                _ptr(out_w),
            ]
            with torch.cuda.device(self.device):
                self._mod.launch('ft_update_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)
            self.last_wrench = out_w
            return out_w

        # CPU PyTorch fallback
        dev, dtp = self.device, self.dtype
        if q_t is None:
            q_body = torch.zeros((B, N, 4), device=dev, dtype=dtp)
            q_body[..., 3] = 1.0
        else:
            q_body = unit(q_t.expand(B, N, 4))

        q_off = self._cfg_offset_quat[None, :, :].expand(B, N, 4)
        q_sens = unit(quat_mul(q_body, q_off))
        q_sens_inv = quat_conj(q_sens)

        w_exp = w_t.expand(B, N, 6)
        if order_tf:
            f_in, t_in = w_exp[..., 3:6], w_exp[..., :3]
        else:
            f_in, t_in = w_exp[..., :3], w_exp[..., 3:6]

        if wrench_frame == 'world':
            f_loc = quat_rotate(q_sens_inv, f_in)
            t_loc = quat_rotate(q_sens_inv, t_in)
        elif wrench_frame == 'body':
            q_off_inv = quat_conj(q_off)
            f_loc = quat_rotate(q_off_inv, f_in)
            t_loc = quat_rotate(q_off_inv, t_in)
        else:
            f_loc, t_loc = f_in, t_in

        mass = self._cfg_com_mass[:, 3].reshape(1, N, 1)
        com_loc = self._cfg_com_mass[:, :3].reshape(1, N, 3).expand(B, N, 3)
        g_loc = quat_rotate(q_sens_inv, self._gravity.view(1, 1, 3).expand(B, N, 3))
        mg = mass * g_loc
        rxmg = cross(com_loc, mg)
        f_comp = torch.where(mass != 0.0, f_loc - mg, f_loc)
        t_comp = torch.where(mass != 0.0, t_loc - rxmg, t_loc)
        w_comp = torch.cat((f_comp, t_comp), dim=-1)

        fc = self._cfg_lpf_cutoff.reshape(1, N, 1)
        if dt_val > 0.0:
            alpha = torch.where(fc > 0.0, 1.0 - torch.exp(-2.0 * math.pi * fc * dt_val), torch.ones_like(fc))
        else:
            alpha = torch.ones_like(fc)
        hs = self._has_state.view(torch.bool)[:, :, None]
        lpf_next = torch.where(hs, (1.0 - alpha) * self._lpf_state + alpha * w_comp, w_comp)
        self._lpf_state.copy_(lpf_next)
        self._has_state.fill_(1)

        self._drift_state.add_(self._cfg_drift_rate.reshape(1, N, 6) * dt_val)
        pre_tare = lpf_next + self._drift_state
        self._last_pre_tare.copy_(pre_tare)

        tp = self._tare_pending.view(torch.bool)[:, :, None]
        self._tare_offset.copy_(torch.where(tp, pre_tare, self._tare_offset))
        self._tare_pending.zero_()

        w_final = pre_tare - self._tare_offset
        if add_noise:
            assert self._cpu_gen is not None
            f_std = self._cfg_noise[:, 0].reshape(1, N, 1)
            t_std = self._cfg_noise[:, 1].reshape(1, N, 1)
            nf = torch.randn((B, N, 3), generator=self._cpu_gen, device=dev, dtype=dtp) * f_std
            nt = torch.randn((B, N, 3), generator=self._cpu_gen, device=dev, dtype=dtp) * t_std
            w_final = w_final + torch.cat((nf, nt), dim=-1)

        for n in range(N):
            if int(self._cfg_clip_flags[n, 0].item()) != 0:
                w_final[:, n, :3].clamp_(float(self._cfg_clips[n, 0].item()), float(self._cfg_clips[n, 1].item()))
            if int(self._cfg_clip_flags[n, 1].item()) != 0:
                w_final[:, n, 3:6].clamp_(float(self._cfg_clips[n, 2].item()), float(self._cfg_clips[n, 3].item()))

        if order_tf:
            out_w.copy_(torch.cat((w_final[..., 3:6], w_final[..., :3]), dim=-1))
        else:
            out_w.copy_(w_final)
        self.last_wrench = out_w
        return out_w


# ---------------------------------------------------------------------------
# 3. MJCF SensorBank (Exact Batched Parity with MuJoCo d.sensordata)
# ---------------------------------------------------------------------------
def _plucker_motion_xform_batch(E: torch.Tensor, r: torch.Tensor, v_p: torch.Tensor) -> torch.Tensor:
    """Batched Plucker motion transform: ``E [B, 3, 3]``, ``r [B, 3]``, ``v_p [B, 6]``."""
    w_p = v_p[:, :3]
    u_p = v_p[:, 3:6]
    w_i = torch.einsum('bij,bj->bi', E, w_p)
    u_i = torch.einsum('bij,bj->bi', E, u_p + cross(w_p, r))
    return torch.cat((w_i, u_i), dim=-1)


def _spatial_cross_motion_batch(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    """Batched spatial motion cross product ``v1 x v2`` in ``[omega; v]`` convention."""
    w1, u1 = v1[:, :3], v1[:, 3:6]
    w2, u2 = v2[:, :3], v2[:, 3:6]
    return torch.cat((cross(w1, w2), cross(w1, u2) + cross(u1, w2)), dim=-1)


@dataclass
class _CompiledMjcfSensor:
    spec: SensorSpec
    kind: str
    dim: int
    graph_body_idx: int
    tree_body_idx: int
    r_sim_local: tuple[float, float, float]  # position relative to simulation frame F_b (or com_spec-anchor_b for body)
    site_quat_xyzw: tuple[float, float, float, float]
    q_idx: int
    v_idx: int
    j_nq: int
    j_nv: int
    act_idx: int
    touch_idx: int


class MjcfSensorBank:
    """Batched GPU/CPU sensor bank compiled from ``AssetBundle.sensors`` and ``ArticulationTree``.

    Produces flat ``[B, D_total]`` telemetry matching MuJoCo ``d.sensordata`` declaration ordering.

    Quaternion ordering note:
      ``quat_order='wxyz'`` (default) converts internal FlexGraph ``xyzw`` quaternions to MuJoCo
      ``[w, x, y, z]`` ordering on ``framequat`` / ``ballquat`` outputs for direct ``d.sensordata``
      parity. Pass ``quat_order='xyzw'`` to keep FlexGraph native ``[x, y, z, w]`` order.
    """

    def __init__(
        self,
        sensors: Sequence[SensorSpec] | AssetBundle,
        tree: ArticulationTree | FeatherstoneRefSolver | Any,
        *,
        quat_order: str = 'wxyz',
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        apply_noise: bool = False,
        site_quats: dict[str, Sequence[float]] | None = None,
        seed: int = 0,
    ) -> None:
        if quat_order not in ('wxyz', 'xyzw'):
            raise ValueError(f'quat_order must be "wxyz" or "xyzw", got {quat_order!r}')

        if isinstance(sensors, AssetBundle):
            sensor_list = list(sensors.sensors)
        else:
            sensor_list = list(sensors)

        if isinstance(tree, ArticulationTree):
            art_tree = tree
            inferred_dev = device
            inferred_dt = dtype or torch.float64
        elif hasattr(tree, 'tree'):
            art_tree = tree.tree
            inferred_dev = device if device is not None else getattr(tree, 'device', None)
            inferred_dt = dtype if dtype is not None else getattr(tree, 'dtype', torch.float64)
        else:
            raise TypeError(f'Expected ArticulationTree or solver with .tree, got {type(tree)!r}')

        self.sensors: list[SensorSpec] = sensor_list
        self.tree: ArticulationTree = art_tree
        self.quat_order: str = quat_order
        self.device: torch.device = _default_device(inferred_dev)
        self.dtype: torch.dtype = inferred_dt
        self.apply_noise: bool = bool(apply_noise)
        self._cpu_gen = torch.Generator(device=self.device)
        self._cpu_gen.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)

        dev, dtp = self.device, self.dtype
        self._gravity = torch.tensor(art_tree.gravity, device=dev, dtype=dtp).reshape(3)

        # Precompute tree kinematic tensors
        self._X_T_pos = [torch.tensor(p, device=dev, dtype=dtp) for p in art_tree.X_T_pos]
        self._X_T_quat = [unit(torch.tensor(q, device=dev, dtype=dtp)) for q in art_tree.X_T_quat]
        self._anchor_b = [torch.tensor(a, device=dev, dtype=dtp) for a in art_tree.anchor_b]
        self._axis = [torch.tensor(a, device=dev, dtype=dtp) for a in art_tree.axis_local]
        self._S_vec: list[torch.Tensor | None] = []
        z3 = torch.zeros(3, device=dev, dtype=dtp)
        for b in range(art_tree.n_bodies):
            jt = art_tree.joint_type[b]
            if jt == JOINT_REVOLUTE:
                self._S_vec.append(torch.cat((self._axis[b], z3)))
            elif jt == JOINT_PRISMATIC:
                self._S_vec.append(torch.cat((z3, self._axis[b])))
            else:
                self._S_vec.append(None)

        # Map graph joint idx -> tree body idx, name -> indices
        tb_of_joint_idx: dict[int, int] = {}
        tb_of_joint_name: dict[str, int] = {}
        for tb in range(art_tree.n_bodies):
            jid = int(art_tree.joint_idx_of_body[tb])
            if jid >= 0:
                tb_of_joint_idx[jid] = tb
            jname = art_tree.joint_names[tb]
            if jname:
                tb_of_joint_name[jname] = tb
        gb_of_body_name: dict[str, int] = {
            art_tree.body_names[tb]: art_tree.tree_to_graph_body[tb]
            for tb in range(art_tree.n_bodies)
        }
        act_of_name: dict[str, int] = {name: i for i, name in enumerate(art_tree.act_names)}
        site_quats_map = site_quats or {}

        self._compiled: list[_CompiledMjcfSensor] = []
        self.sensor_names: list[str] = []
        self.sensor_slices: dict[str, slice] = {}
        cursor = 0
        touch_cursor = 0

        for sp in sensor_list:
            gb = int(sp.body_idx)
            if gb < 0 and sp.target_kind in ('body', 'xbody') and sp.target_name in gb_of_body_name:
                gb = gb_of_body_name[sp.target_name]
            tb = art_tree.graph_to_tree_body[gb] if (0 <= gb < art_tree.n_bodies) else -1

            # Graph body spec frame offset relative to simulation frame F_tb
            if tb >= 0:
                ab = art_tree.anchor_b[tb]
                if sp.target_kind == 'body' and sp.local_pos == (0.0, 0.0, 0.0):
                    # MuJoCo objtype="body" targets body COM (xipos), while xbody/site target spec origin/site
                    com_sim = art_tree.com[tb]
                    r_sim = (float(com_sim[0]), float(com_sim[1]), float(com_sim[2]))
                else:
                    lp = sp.local_pos
                    r_sim = (float(lp[0]) - float(ab[0]), float(lp[1]) - float(ab[1]), float(lp[2]) - float(ab[2]))
            else:
                r_sim = (float(sp.local_pos[0]), float(sp.local_pos[1]), float(sp.local_pos[2]))

            raw_sq = site_quats_map.get(sp.target_name)
            if raw_sq is not None:
                sq_t = unit(torch.tensor(raw_sq, dtype=torch.float64))
                sq = (float(sq_t[0]), float(sq_t[1]), float(sq_t[2]), float(sq_t[3]))
            else:
                sq = (0.0, 0.0, 0.0, 1.0)

            j_tb = -1
            if sp.joint_idx >= 0 and sp.joint_idx in tb_of_joint_idx:
                j_tb = tb_of_joint_idx[sp.joint_idx]
            elif sp.target_name in tb_of_joint_name:
                j_tb = tb_of_joint_name[sp.target_name]

            act_idx = act_of_name.get(sp.target_name, -1) if sp.target_kind == 'actuator' else -1
            if j_tb >= 0:
                q_idx = art_tree.q_offset[j_tb]
                v_idx = art_tree.v_offset[j_tb]
                j_nq = art_tree.n_q_body[j_tb]
                j_nv = art_tree.n_v_body[j_tb]
                if gb < 0:
                    tb = j_tb
                    gb = art_tree.tree_to_graph_body[j_tb]
            elif act_idx >= 0:
                q_idx = art_tree.q_idx_of_act[act_idx]
                v_idx = art_tree.v_idx_of_act[act_idx]
                j_nq = 1 if q_idx >= 0 else 0
                j_nv = 1 if v_idx >= 0 else 0
            else:
                q_idx, v_idx, j_nq, j_nv = -1, -1, 0, 0

            t_idx = touch_cursor if sp.kind == 'touch' else -1
            if sp.kind == 'touch':
                touch_cursor += 1

            self._compiled.append(
                _CompiledMjcfSensor(
                    spec=sp,
                    kind=sp.kind,
                    dim=int(sp.dim),
                    graph_body_idx=gb,
                    tree_body_idx=tb,
                    r_sim_local=r_sim,
                    site_quat_xyzw=sq,
                    q_idx=q_idx,
                    v_idx=v_idx,
                    j_nq=j_nq,
                    j_nv=j_nv,
                    act_idx=act_idx,
                    touch_idx=t_idx,
                )
            )
            self.sensor_names.append(sp.name)
            self.sensor_slices[sp.name] = slice(cursor, cursor + int(sp.dim))
            cursor += int(sp.dim)

        self.total_dim: int = cursor
        self._n_touch: int = touch_cursor

    def _batched_fk_acc(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        qdd: torch.Tensor,
    ) -> dict[str, list[torch.Tensor]]:
        """Exact batched Featherstone FK + spatial acceleration propagation (zero host sync)."""
        tree = self.tree
        nb = tree.n_bodies
        B = int(q.shape[0])
        dev, dtp = q.device, q.dtype

        p_w: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        q_w: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        R_w: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        v_b: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        a_b: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]

        eye3 = torch.eye(3, device=dev, dtype=dtp).unsqueeze(0).expand(B, 3, 3)
        z3 = torch.zeros((B, 3), device=dev, dtype=dtp)
        z6 = torch.zeros((B, 6), device=dev, dtype=dtp)
        g_w = self._gravity.unsqueeze(0).expand(B, 3)

        for b in range(nb):
            jt = tree.joint_type[b]
            par = tree.parent[b]
            qo = tree.q_offset[b]
            vo = tree.v_offset[b]

            if jt == JOINT_FREE:
                pb = q[:, qo : qo + 3]
                qb = unit(q[:, qo + 3 : qo + 7])
                Rb = quat_to_mat(qb)
                vb = qd[:, vo : vo + 6]
                a_grav = torch.cat((z3, -torch.einsum('bij,bj->bi', Rb.transpose(-1, -2), g_w)), dim=-1)
                ab = a_grav + qdd[:, vo : vo + 6]
            elif par < 0:
                pb = self._X_T_pos[b].unsqueeze(0).expand(B, 3)
                qb = self._X_T_quat[b].unsqueeze(0).expand(B, 4)
                Rb = quat_to_mat(qb)
                vb = z6
                ab = torch.cat((z3, -torch.einsum('bij,bj->bi', Rb.transpose(-1, -2), g_w)), dim=-1)
            else:
                q_t = self._X_T_quat[b].unsqueeze(0).expand(B, 4)
                r_t = self._X_T_pos[b].unsqueeze(0).expand(B, 3)
                if jt == JOINT_FIXED:
                    q_rel = q_t
                    r_p = r_t
                    vb_joint = z6
                    ab_joint = z6
                elif jt == JOINT_REVOLUTE:
                    ang = q[:, qo]
                    ax = self._axis[b].unsqueeze(0).expand(B, 3)
                    half = 0.5 * ang
                    q_j = torch.cat((ax * torch.sin(half).unsqueeze(-1), torch.cos(half).unsqueeze(-1)), dim=-1)
                    q_rel = unit(quat_mul(q_t, q_j))
                    r_p = r_t
                    S_b = self._S_vec[b].unsqueeze(0)  # type: ignore[union-attr]
                    vb_joint = S_b * qd[:, vo : vo + 1]
                    ab_joint = S_b * qdd[:, vo : vo + 1]
                elif jt == JOINT_SPHERICAL:
                    q_j = unit(q[:, qo : qo + 4])
                    q_rel = unit(quat_mul(q_t, q_j))
                    r_p = r_t
                    vb_joint = torch.cat((qd[:, vo : vo + 3], z3), dim=-1)
                    ab_joint = torch.cat((qdd[:, vo : vo + 3], z3), dim=-1)
                else:  # JOINT_PRISMATIC
                    disp = q[:, qo : qo + 1]
                    q_rel = q_t
                    ax_in_p = quat_rotate(q_t, self._axis[b].unsqueeze(0).expand(B, 3))
                    r_p = r_t + disp * ax_in_p
                    S_b = self._S_vec[b].unsqueeze(0)  # type: ignore[union-attr]
                    vb_joint = S_b * qd[:, vo : vo + 1]
                    ab_joint = S_b * qdd[:, vo : vo + 1]

                R_rel = quat_to_mat(q_rel)
                E_b = R_rel.transpose(-1, -2)
                pb = p_w[par] + torch.einsum('bij,bj->bi', R_w[par], r_p)
                qb = unit(quat_mul(q_w[par], q_rel))
                Rb = quat_to_mat(qb)
                vb = _plucker_motion_xform_batch(E_b, r_p, v_b[par]) + vb_joint
                a_p = _plucker_motion_xform_batch(E_b, r_p, a_b[par])
                ab = a_p + ab_joint + _spatial_cross_motion_batch(vb, vb_joint)

            p_w[b] = pb
            q_w[b] = qb
            R_w[b] = Rb
            v_b[b] = vb
            a_b[b] = ab

        _ = eye3
        return {'p_w': p_w, 'q_w': q_w, 'R_w': R_w, 'v_b': v_b, 'a_b': a_b}

    def _to_batch(self, t: torch.Tensor | None, expected_tail: int, B: int | None = None) -> tuple[torch.Tensor | None, int]:
        if t is None:
            return None, (B if B is not None else 1)
        x = torch.as_tensor(t, device=self.device, dtype=self.dtype)
        if x.ndim == 1:
            if expected_tail >= 0 and x.shape[0] != expected_tail:
                raise ValueError(f'Expected length {expected_tail}, got {x.shape[0]}')
            return x.unsqueeze(0), 1
        if x.ndim == 2:
            if expected_tail >= 0 and x.shape[1] != expected_tail:
                raise ValueError(f'Expected trailing dim {expected_tail}, got {tuple(x.shape)}')
            return x, int(x.shape[0])
        raise ValueError(f'Expected rank 1 or 2, got {x.ndim}')

    def evaluate(
        self,
        q: torch.Tensor | None = None,
        qd: torch.Tensor | None = None,
        qdd: torch.Tensor | None = None,
        body_pos: torch.Tensor | None = None,
        body_quat: torch.Tensor | None = None,
        body_vel: torch.Tensor | None = None,
        body_angvel: torch.Tensor | None = None,
        ctrl: torch.Tensor | None = None,
        contact_force: torch.Tensor | dict[str, torch.Tensor] | None = None,
        *,
        body_lin_acc: torch.Tensor | None = None,
        body_ang_acc: torch.Tensor | None = None,
        sim_time: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Evaluate all MJCF sensors in declaration order -> flat ``[B, D_total]`` tensor."""
        dev, dtp = self.device, self.dtype
        tree = self.tree

        # Infer batch size B
        B = 1
        if q is not None:
            qt_tmp = torch.as_tensor(q, device=dev, dtype=dtp)
            B = 1 if qt_tmp.ndim == 1 else int(qt_tmp.shape[0])
        elif body_pos is not None:
            bp_tmp = torch.as_tensor(body_pos, device=dev, dtype=dtp)
            B = 1 if bp_tmp.ndim == 2 else int(bp_tmp.shape[0])
        elif body_quat is not None:
            bq_tmp = torch.as_tensor(body_quat, device=dev, dtype=dtp)
            B = 1 if bq_tmp.ndim == 2 else int(bq_tmp.shape[0])
        elif qd is not None:
            qdt_tmp = torch.as_tensor(qd, device=dev, dtype=dtp)
            B = 1 if qdt_tmp.ndim == 1 else int(qdt_tmp.shape[0])
        elif ctrl is not None:
            ct_tmp = torch.as_tensor(ctrl, device=dev, dtype=dtp)
            B = 1 if ct_tmp.ndim == 1 else int(ct_tmp.shape[0])

        if self.total_dim == 0:
            return torch.zeros((B, 0), device=dev, dtype=dtp)

        q_b: torch.Tensor | None = None
        qd_b: torch.Tensor | None = None
        qdd_b: torch.Tensor | None = None
        if q is not None:
            q_b, _ = self._to_batch(q, tree.n_q, B)
            qd_b = torch.zeros((B, tree.n_v), device=dev, dtype=dtp) if qd is None else self._to_batch(qd, tree.n_v, B)[0]
            qdd_b = torch.zeros((B, tree.n_v), device=dev, dtype=dtp) if qdd is None else self._to_batch(qdd, tree.n_v, B)[0]
            assert q_b is not None and qd_b is not None and qdd_b is not None
            fk_res = self._batched_fk_acc(q_b, qd_b, qdd_b)
        else:
            fk_res = None
            if qd is not None:
                qd_b, _ = self._to_batch(qd, tree.n_v, B)

        # Direct body-state mode fallback (when q is omitted or body_pos is explicitly supplied)
        bp_g: torch.Tensor | None = None
        bq_g: torch.Tensor | None = None
        bv_g: torch.Tensor | None = None
        bw_g: torch.Tensor | None = None
        ba_g: torch.Tensor | None = None
        balpha_g: torch.Tensor | None = None
        if fk_res is None or body_pos is not None or body_quat is not None:
            nb = tree.n_bodies
            if body_pos is not None:
                t = torch.as_tensor(body_pos, device=dev, dtype=dtp)
                bp_g = t.unsqueeze(0) if t.ndim == 2 else t
            elif fk_res is not None:
                bp_g = torch.zeros((B, nb, 3), device=dev, dtype=dtp)
                for tb in range(nb):
                    gb = tree.tree_to_graph_body[tb]
                    ab_w = torch.einsum('bij,j->bi', fk_res['R_w'][tb], self._anchor_b[tb])
                    bp_g[:, gb, :] = fk_res['p_w'][tb] - ab_w
            else:
                bp_g = torch.zeros((B, nb, 3), device=dev, dtype=dtp)

            if body_quat is not None:
                t = torch.as_tensor(body_quat, device=dev, dtype=dtp)
                bq_g = unit(t.unsqueeze(0) if t.ndim == 2 else t)
            elif fk_res is not None:
                bq_g = torch.zeros((B, nb, 4), device=dev, dtype=dtp)
                for tb in range(nb):
                    bq_g[:, tree.tree_to_graph_body[tb], :] = fk_res['q_w'][tb]
            else:
                bq_g = torch.zeros((B, nb, 4), device=dev, dtype=dtp)
                bq_g[..., 3] = 1.0

            if body_vel is not None:
                t = torch.as_tensor(body_vel, device=dev, dtype=dtp)
                bv_g = t.unsqueeze(0) if t.ndim == 2 else t
            else:
                bv_g = torch.zeros((B, nb, 3), device=dev, dtype=dtp)
            if body_angvel is not None:
                t = torch.as_tensor(body_angvel, device=dev, dtype=dtp)
                bw_g = t.unsqueeze(0) if t.ndim == 2 else t
            else:
                bw_g = torch.zeros((B, nb, 3), device=dev, dtype=dtp)
            if body_lin_acc is not None:
                t = torch.as_tensor(body_lin_acc, device=dev, dtype=dtp)
                ba_g = t.unsqueeze(0) if t.ndim == 2 else t
            else:
                ba_g = torch.zeros((B, nb, 3), device=dev, dtype=dtp)
            if body_ang_acc is not None:
                t = torch.as_tensor(body_ang_acc, device=dev, dtype=dtp)
                balpha_g = t.unsqueeze(0) if t.ndim == 2 else t
            else:
                balpha_g = torch.zeros((B, nb, 3), device=dev, dtype=dtp)

        ctrl_b: torch.Tensor | None = None
        if ctrl is not None:
            ctrl_b, _ = self._to_batch(ctrl, -1, B)

        # Normalize contact_force
        cf_dict: dict[str, torch.Tensor] | None = None
        cf_tensor: torch.Tensor | None = None
        if isinstance(contact_force, dict):
            cf_dict = contact_force
        elif contact_force is not None:
            cft = torch.as_tensor(contact_force, device=dev, dtype=dtp)
            if cft.ndim == 1:
                cft = cft.unsqueeze(0)
            elif cft.ndim == 2 and cft.shape == (tree.n_bodies, 3) and B == 1 and self._n_touch != tree.n_bodies:
                cft = cft.unsqueeze(0)
            elif cft.ndim == 2 and cft.shape == (tree.n_bodies, 6) and B == 1:
                cft = cft.unsqueeze(0)
            cf_tensor = cft

        g_w = self._gravity.unsqueeze(0).expand(B, 3)
        chunks: list[torch.Tensor] = []

        for cs in self._compiled:
            kind = cs.kind
            dim = cs.dim
            gb = cs.graph_body_idx
            tb = cs.tree_body_idx

            # Helper closures for site kinematics
            def _site_state() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                """Return (p_site_w, q_site_xyzw, R_site_w, v_site_site, w_site_site, a_proper_site_site)."""
                sq = torch.tensor(cs.site_quat_xyzw, device=dev, dtype=dtp).unsqueeze(0).expand(B, 4)
                R_sq = quat_to_mat(sq)
                if fk_res is not None and body_pos is None and body_quat is None and tb >= 0:
                    pb = fk_res['p_w'][tb]
                    qb = fk_res['q_w'][tb]
                    Rb = fk_res['R_w'][tb]
                    vb = fk_res['v_b'][tb]
                    ab = fk_res['a_b'][tb]
                    r_sim = torch.tensor(cs.r_sim_local, device=dev, dtype=dtp).unsqueeze(0).expand(B, 3)

                    p_site_w = pb + torch.einsum('bij,bj->bi', Rb, r_sim)
                    q_site = unit(quat_mul(qb, sq))
                    R_site_w = Rb @ R_sq

                    w_b = vb[:, :3]
                    v_lin_b = vb[:, 3:6]
                    alpha_b = ab[:, :3]
                    a_sp_b = ab[:, 3:6]

                    v_site_b = v_lin_b + cross(w_b, r_sim)
                    a_proper_site_b = (
                        a_sp_b
                        + cross(w_b, v_lin_b)
                        + cross(alpha_b, r_sim)
                        + cross(w_b, cross(w_b, r_sim))
                    )
                    R_sq_t = R_sq.transpose(-1, -2)
                    v_site_s = torch.einsum('bij,bj->bi', R_sq_t, v_site_b)
                    w_site_s = torch.einsum('bij,bj->bi', R_sq_t, w_b)
                    a_proper_s = torch.einsum('bij,bj->bi', R_sq_t, a_proper_site_b)
                    return p_site_w, q_site, R_site_w, v_site_s, w_site_s, a_proper_s

                # Direct body pose/vel mode
                assert bp_g is not None and bq_g is not None and bv_g is not None and bw_g is not None
                assert ba_g is not None and balpha_g is not None
                idx_g = max(gb, 0)
                pb_g = bp_g[:, idx_g, :]
                qb_g = bq_g[:, idx_g, :]
                Rb_g = quat_to_mat(qb_g)
                r_loc = torch.tensor(cs.spec.local_pos, device=dev, dtype=dtp).unsqueeze(0).expand(B, 3)
                r_w = torch.einsum('bij,bj->bi', Rb_g, r_loc)
                p_site_w = pb_g + r_w
                q_site = unit(quat_mul(qb_g, sq))
                R_site_w = Rb_g @ R_sq
                R_site_t = R_site_w.transpose(-1, -2)

                vw = bv_g[:, idx_g, :]
                ww = bw_g[:, idx_g, :]
                aw = ba_g[:, idx_g, :]
                alphaw = balpha_g[:, idx_g, :]
                v_site_w = vw + cross(ww, r_w)
                a_site_w = aw + cross(alphaw, r_w) + cross(ww, cross(ww, r_w))
                a_proper_w = a_site_w - g_w

                v_site_s = torch.einsum('bij,bj->bi', R_site_t, v_site_w)
                w_site_s = torch.einsum('bij,bj->bi', R_site_t, ww)
                a_proper_s = torch.einsum('bij,bj->bi', R_site_t, a_proper_w)
                return p_site_w, q_site, R_site_w, v_site_s, w_site_s, a_proper_s

            if kind == 'accelerometer':
                _, _, _, _, _, a_s = _site_state()
                val = a_s
            elif kind == 'gyro':
                _, _, _, _, w_s, _ = _site_state()
                val = w_s
            elif kind == 'velocimeter':
                _, _, _, v_s, _, _ = _site_state()
                val = v_s
            elif kind == 'framepos':
                p_s, _, _, _, _, _ = _site_state()
                val = p_s
            elif kind == 'framequat':
                _, q_s, _, _, _, _ = _site_state()
                if self.quat_order == 'wxyz':
                    val = torch.cat((q_s[:, 3:4], q_s[:, 0:3]), dim=-1)
                else:
                    val = q_s
            elif kind == 'framexaxis':
                _, _, R_s, _, _, _ = _site_state()
                val = R_s[:, :, 0]
            elif kind == 'frameyaxis':
                _, _, R_s, _, _, _ = _site_state()
                val = R_s[:, :, 1]
            elif kind == 'framezaxis':
                _, _, R_s, _, _, _ = _site_state()
                val = R_s[:, :, 2]
            elif kind == 'framelinvel':
                _, _, R_s, v_s, _, _ = _site_state()
                val = torch.einsum('bij,bj->bi', R_s, v_s)
            elif kind == 'frameangvel':
                _, _, R_s, _, w_s, _ = _site_state()
                val = torch.einsum('bij,bj->bi', R_s, w_s)
            elif kind == 'framelinacc':
                _, _, R_s, _, _, a_s = _site_state()
                val = torch.einsum('bij,bj->bi', R_s, a_s) + g_w
            elif kind == 'frameangacc':
                if fk_res is not None and tb >= 0:
                    ab = fk_res['a_b'][tb]
                    val = torch.einsum('bij,bj->bi', fk_res['R_w'][tb], ab[:, :3])
                elif balpha_g is not None and gb >= 0:
                    val = balpha_g[:, gb, :]
                else:
                    val = torch.zeros((B, 3), device=dev, dtype=dtp)
            elif kind in ('jointpos', 'actuatorpos'):
                if q_b is not None and cs.q_idx >= 0:
                    val = q_b[:, cs.q_idx : cs.q_idx + dim]
                else:
                    val = torch.zeros((B, dim), device=dev, dtype=dtp)
            elif kind in ('jointvel', 'actuatorvel'):
                if qd_b is not None and cs.v_idx >= 0:
                    val = qd_b[:, cs.v_idx : cs.v_idx + dim]
                else:
                    val = torch.zeros((B, dim), device=dev, dtype=dtp)
            elif kind == 'ballquat':
                if q_b is not None and cs.q_idx >= 0 and cs.j_nq == 4:
                    qb_loc = unit(q_b[:, cs.q_idx : cs.q_idx + 4])
                    val = torch.cat((qb_loc[:, 3:4], qb_loc[:, 0:3]), dim=-1) if self.quat_order == 'wxyz' else qb_loc
                else:
                    val = torch.zeros((B, 4), device=dev, dtype=dtp)
                    if self.quat_order == 'wxyz':
                        val[:, 0] = 1.0
                    else:
                        val[:, 3] = 1.0
            elif kind == 'ballangvel':
                if qd_b is not None and cs.v_idx >= 0 and cs.j_nv == 3:
                    val = qd_b[:, cs.v_idx : cs.v_idx + 3]
                else:
                    val = torch.zeros((B, 3), device=dev, dtype=dtp)
            elif kind == 'actuatorfrc':
                if ctrl_b is not None and 0 <= cs.act_idx < ctrl_b.shape[1]:
                    val = ctrl_b[:, cs.act_idx : cs.act_idx + 1]
                else:
                    val = torch.zeros((B, dim), device=dev, dtype=dtp)
            elif kind == 'touch':
                if cf_dict is not None and cs.spec.name in cf_dict:
                    val = torch.as_tensor(cf_dict[cs.spec.name], device=dev, dtype=dtp).reshape(B, 1)
                elif cf_tensor is not None:
                    if cf_tensor.ndim == 2 and cs.touch_idx < cf_tensor.shape[1]:
                        val = cf_tensor[:, cs.touch_idx : cs.touch_idx + 1]
                    elif cf_tensor.ndim == 3 and 0 <= gb < cf_tensor.shape[1]:
                        val = torch.linalg.vector_norm(cf_tensor[:, gb, :3], dim=-1, keepdim=True)
                    else:
                        val = torch.zeros((B, 1), device=dev, dtype=dtp)
                else:
                    val = torch.zeros((B, 1), device=dev, dtype=dtp)
            elif kind in ('force', 'torque'):
                if cf_dict is not None and cs.spec.name in cf_dict:
                    val = torch.as_tensor(cf_dict[cs.spec.name], device=dev, dtype=dtp).reshape(B, 3)
                elif cf_tensor is not None and cf_tensor.ndim == 3 and 0 <= gb < cf_tensor.shape[1]:
                    _, _, R_s, _, _, _ = _site_state()
                    R_st = R_s.transpose(-1, -2)
                    if kind == 'force':
                        val = torch.einsum('bij,bj->bi', R_st, cf_tensor[:, gb, :3])
                    elif cf_tensor.shape[2] >= 6:
                        val = torch.einsum('bij,bj->bi', R_st, cf_tensor[:, gb, 3:6])
                    else:
                        val = torch.zeros((B, 3), device=dev, dtype=dtp)
                else:
                    val = torch.zeros((B, 3), device=dev, dtype=dtp)
            elif kind == 'magnetometer':
                _, _, R_s, _, _, _ = _site_state()
                # Default MuJoCo magnetic field in world frame is (0.0, 0.5, 0.0) or (1, 0, 0) along +Y/+X
                mag_w = torch.tensor([0.0, 0.5, 0.0], device=dev, dtype=dtp).unsqueeze(0).expand(B, 3)
                val = torch.einsum('bij,bj->bi', R_s.transpose(-1, -2), mag_w)
            elif kind == 'clock':
                if sim_time is None:
                    val = torch.zeros((B, 1), device=dev, dtype=dtp)
                elif isinstance(sim_time, (int, float)):
                    val = torch.full((B, 1), float(sim_time), device=dev, dtype=dtp)
                else:
                    val = torch.as_tensor(sim_time, device=dev, dtype=dtp).reshape(B, 1)
            else:
                val = torch.zeros((B, dim), device=dev, dtype=dtp)

            if self.apply_noise and cs.spec.noise > 0.0:
                val = val + float(cs.spec.noise) * torch.randn(val.shape, generator=self._cpu_gen, device=dev, dtype=dtp)
            chunks.append(val)

        return torch.cat(chunks, dim=-1)
