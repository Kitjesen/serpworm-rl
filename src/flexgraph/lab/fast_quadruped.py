"""Zero-Sync Fused GPU Go2 Quadruped RL Environment (`FusedGo2QuadrupedEnv`).

Pairs ``FeatherstoneGpuSolver`` (1-thread-per-env SoA NVRTC generalized-coordinate engine,
``dt = 5 ms``, ``decimation = 4`` -> 50 Hz control) with a **single fused NVRTC post-step kernel**
that operates directly on the solver's 128-byte-aligned SoA GPU state to perform:
  1. Body-frame proprioceptive 48D Isaac-Lab Go2 observation assembly (+ optional ``GpuHeightScanner``)
  2. Privileged asymmetric critic observation assembly (noise-free proprio + foot contacts/air-time/forces + DR)
  3. Complete tuned Isaac-Lab Go2 12-term reward computation (``track_lin_vel_xy_exp``,
     ``track_ang_vel_z_exp``, ``feet_air_time``, ``lin_vel_z_l2``, ``ang_vel_xy_l2``,
     ``flat_orientation_l2``, ``base_height_l2``, ``dof_pos_limits``, ``dof_torques_l2``,
     ``action_rate_l2``, ``undesired_contacts``, ``feet_slip`` + hip/joint regularizers)
  4. Termination & timeout detection
  5. In-kernel command resampling, random velocity pushes, per-env domain randomization, and
     branch-free selective GPU reset using persistent per-env PCG32 RNG state

Zero ``.any()``, zero ``.nonzero()``, zero ``.tolist()``, zero Python per-step clones,
and 100% ``torch.cuda.CUDAGraph``-capturable!
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import torch

from flexgraph.featherstone import (
    FeatherstoneGpuSolver,
    build_go2_rigid_quadruped_graph,
    compile_articulation_tree,
    is_featherstone_gpu_available,
)
from flexgraph.lab.fast_ppo import SymmetrySpec, build_go2_symmetry_spec
from flexgraph.math3d import quat_conj, quat_rotate
from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, HeightFieldSDF
from flexgraph.sensors import GpuHeightScanner
from serpworm.physics.rom_nvrtc import NvrtcModule

__all__ = [
    'Go2CommandRanges',
    'Go2RewardCfg',
    'Go2DRCfg',
    'build_go2_terrain_world',
    'compute_go2_post_step_reference',
    'FusedGo2QuadrupedEnv',
]

_COMMON_CUH_PATH = Path(__file__).resolve().parent.parent / 'csrc' / 'flexgraph_common.cuh'
_MATH_CUH_SLICE: str | None = None

_TERRAIN_FLAT = 0
_TERRAIN_ROUGH = 1
_TERRAIN_STAIRS = 2

_GO2_L_CALF = 0.213
_GO2_R_FOOT = 0.022
_GO2_CALF_BODY_IDS = (3, 6, 9, 12)
_GO2_NONFOOT_BODY_IDS = (0, 1, 2, 4, 5, 7, 8, 10, 11)
_GO2_PRIV_DIM = 16


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None or t.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def _load_math_cuh_slice() -> str:
    global _MATH_CUH_SLICE
    if _MATH_CUH_SLICE is None:
        full = _COMMON_CUH_PATH.read_text(encoding='utf-8')
        marker = '__device__ __forceinline__ void align_quat_to_tangent'
        idx = full.find(marker)
        _MATH_CUH_SLICE = full[:idx] if idx > 0 else full
    return _MATH_CUH_SLICE


# ---------------------------------------------------------------------------
# Configuration Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class Go2CommandRanges:
    """Uniform velocity command sampling ranges in body frame."""

    lin_vel_x: tuple[float, float] = (0.5, 1.3)
    lin_vel_y: tuple[float, float] = (-0.25, 0.25)
    ang_vel_z: tuple[float, float] = (-0.6, 0.6)
    resample_time_s: float = 5.0


@dataclass
class Go2RewardCfg:
    """Tuned Isaac-Lab Go2 locomotion reward weights (rates scaled by ``step_dt`` unless noted)."""

    track_lin_vel_xy_exp: float = 4.50
    lin_vel_std: float = 0.55          # strong gradient from 0 -> 1.3 m/s + tight tracking lock
    track_ang_vel_z_exp: float = 1.25
    ang_vel_std: float = 0.50          # std^2 = 0.25 matching Isaac Lab
    feet_air_time: float = 0.50        # per-touchdown impulse weight (not scaled by step_dt)
    air_time_threshold: float = 0.12   # target swing > 0.12s (crisp ~2.2-2.8 Hz Go2 trot)
    air_time_max: float = 0.30         # cap swing bonus to prevent hopping exploit
    trot_gait_reward: float = 0.90     # rewards diagonal (FL+RR)/(FR+RL) stance, penalizes bounding/pronking
    lin_vel_z_l2: float = -2.0
    ang_vel_xy_l2: float = -0.05
    flat_orientation_l2: float = -3.0
    base_height_l2: float = -15.0
    target_base_height: float = 0.325
    dof_pos_limits: float = -2.0
    dof_limit_margin: float = 0.90     # soft limit at 90% of [q_min, q_max]
    dof_torques_l2: float = -1.5e-4
    action_rate_l2: float = -0.012
    undesired_contacts: float = -2.0
    contact_force_threshold: float = 1.0
    feet_slip: float = -0.25
    hip_deviation_l2: float = -0.35
    joint_deviation_l2: float = -0.02
    alive_bonus: float = 0.10
    termination_penalty: float = -2.0  # one-shot penalty on fall/termination


@dataclass
class Go2DRCfg:
    """Per-episode GPU domain randomization & external velocity push parameters."""

    mass_scale_range: tuple[float, float] = (0.88, 1.12)
    mu_scale_range: tuple[float, float] = (0.75, 1.25)
    kp_scale_range: tuple[float, float] = (0.85, 1.15)
    kd_scale_range: tuple[float, float] = (0.85, 1.15)
    init_pos_xy_jitter: float = 0.05
    init_yaw_jitter: float = 0.40
    init_joint_jitter: float = 0.06
    init_vel_jitter: float = 0.05
    push_interval_s: float = 4.0
    push_max_vel_xy: float = 0.35
    obs_lin_vel_noise: float = 0.05
    obs_ang_vel_noise: float = 0.05
    obs_gravity_noise: float = 0.02
    obs_dof_pos_noise: float = 0.01
    obs_dof_vel_noise: float = 0.10


# ---------------------------------------------------------------------------
# Terrain Builder (Flat / Rough Undulating / Stairs)
# ---------------------------------------------------------------------------
def build_go2_terrain_world(
    terrain: str = 'flat',
    *,
    rough_amp_m: float = 0.030,
    rough_kx: float = 3.2,
    rough_ky: float = 2.8,
    stair_start_x: float = 1.0,
    stair_width_x: float = 0.30,
    stair_height_z: float = 0.08,
    stair_num_steps: int = 8,
    stair_half_y: float = 5.0,
) -> tuple[ComposableSDFWorld, dict[str, float | int]]:
    """Build a ``ComposableSDFWorld`` and exact analytical terrain metadata for GPU kernel queries."""
    key = terrain.lower().strip()
    params: dict[str, float | int] = {
        'terrain_code': _TERRAIN_FLAT,
        'slope_x': 0.0,
        'slope_y': 0.0,
        'wave_amp': 0.0,
        'wave_kx': 0.0,
        'wave_ky': 0.0,
        'z_off': 0.0,
        'stair_x0': float(stair_start_x),
        'stair_w': float(stair_width_x),
        'stair_h': float(stair_height_z),
        'stair_n': int(stair_num_steps),
        'stair_half_y': float(stair_half_y),
        'stair_land_len': 4.0,
    }
    if key == 'flat':
        world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
        return world, params
    if key == 'rough':
        params['terrain_code'] = _TERRAIN_ROUGH
        params['wave_amp'] = float(rough_amp_m)
        params['wave_kx'] = float(rough_kx)
        params['wave_ky'] = float(rough_ky)
        world = ComposableSDFWorld(
            primitives=[
                HeightFieldSDF(
                    slope_x=0.0,
                    slope_y=0.0,
                    wave_amp_m=float(rough_amp_m),
                    wave_kx=float(rough_kx),
                    wave_ky=float(rough_ky),
                    z_offset_m=0.0,
                )
            ]
        )
        return world, params
    if key == 'stairs':
        params['terrain_code'] = _TERRAIN_STAIRS
        prims: list[Any] = [HeightFieldSDF(z_offset_m=0.0)]
        x0 = float(stair_start_x)
        sw = float(stair_width_x)
        sh = float(stair_height_z)
        ns = int(stair_num_steps)
        hy = float(stair_half_y)
        for i in range(ns):
            xc = x0 + (i + 0.5) * sw
            htop = (i + 1) * sh
            prims.append(
                BoxObstacleSDF(
                    center=(xc, 0.0, 0.5 * htop),
                    half_extents=(0.5 * sw, hy, 0.5 * htop),
                )
            )
        # Upper landing platform
        land_len = 4.0
        hmax = ns * sh
        prims.append(
            BoxObstacleSDF(
                center=(x0 + ns * sw + 0.5 * land_len, 0.0, 0.5 * hmax),
                half_extents=(0.5 * land_len, hy, 0.5 * hmax),
            )
        )
        world = ComposableSDFWorld(primitives=prims)
        return world, params
    raise ValueError(f'Unknown terrain {terrain!r}; expected "flat", "rough", or "stairs"')


# ---------------------------------------------------------------------------
# Fused NVRTC CUDA Kernel Source
# ---------------------------------------------------------------------------
def _generate_go2_rl_cuda_source() -> str:
    math_cuh = _load_math_cuh_slice()
    return f"""#define FG_USE_FP64 0
{math_cuh}

// Fast per-env GPU PCG32 RNG (zero host seed mutation -> 100% CUDAGraph capturable!)
__device__ __forceinline__ uint32_t pcg32_next(uint32_t& state) {{
    uint32_t old = state;
    state = old * 747796405u + 2891336453u;
    uint32_t xorshifted = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    return (xorshifted >> 22u) ^ xorshifted;
}}

__device__ __forceinline__ float rng_u01(uint32_t& state) {{
    return (float)(pcg32_next(state) >> 8) * (1.0f / 16777216.0f);
}}

__device__ __forceinline__ float rng_uniform(uint32_t& state, float lo, float hi) {{
    return lo + (hi - lo) * rng_u01(state);
}}

__device__ __forceinline__ float rng_normal(uint32_t& state) {{
    // Fast Box-Muller using two uniform draws
    float u1 = fmaxf(rng_u01(state), 1e-6f);
    float u2 = rng_u01(state);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}}

__device__ __forceinline__ float eval_terrain_z(
    float px, float py,
    int terrain_code,
    const float* __restrict__ tp
) {{
    // tp = [slope_x, slope_y, wave_amp, wave_kx, wave_ky, z_off,
    //       stair_x0, stair_w, stair_h, stair_n, stair_half_y, stair_land_len]
    if (terrain_code == 0) {{
        return tp[5];
    }}
    if (terrain_code == 1) {{
        return tp[5] + tp[0] * px + tp[1] * py + tp[2] * sinf(tp[3] * px) * cosf(tp[4] * py);
    }}
    // Stairs
    float x0 = tp[6], sw = tp[7], sh = tp[8], sn = tp[9], hy = tp[10], llen = tp[11];
    float x_end = x0 + sn * sw + llen;
    if (fabsf(py) <= hy && px >= x0 && px <= x_end) {{
        float idx = floorf((px - x0) / fmaxf(sw, 1e-4f)) + 1.0f;
        idx = fminf(fmaxf(idx, 1.0f), sn);
        return idx * sh;
    }}
    return tp[5];
}}

__device__ __forceinline__ void write_go2_obs_and_critic(
    int b, int obs_dim, int cobs_dim, int priv_off,
    int enable_noise,
    const float* __restrict__ drp,
    uint32_t& rng,
    const float vx_b, const float vy_b, const float vz_b,
    const float wx_b, const float wy_b, const float wz_b,
    const float g_b[3],
    const float cmd[3],
    const float q_j[12],
    const float q_def_j[12],
    const float qd_j[12],
    const float last_a[12],
    const float foot_c[4],
    const float foot_air[4],
    const float foot_fmag[4],
    const float z_rel,
    const float mass_sc, const float mu_sc, const float kp_sc,
    float* __restrict__ obs_buf,
    float* __restrict__ cobs_buf
) {{
    // drp[15..19] = noise stds: lin_vel, ang_vel, gravity, dof_pos, dof_vel
    float n_lv = enable_noise ? drp[15] : 0.0f;
    float n_av = enable_noise ? drp[16] : 0.0f;
    float n_gr = enable_noise ? drp[17] : 0.0f;
    float n_qp = enable_noise ? drp[18] : 0.0f;
    float n_qv = enable_noise ? drp[19] : 0.0f;

    float* ob = obs_buf + b * obs_dim;
    float* cb = cobs_buf + b * cobs_dim;

    // Clean proprioceptive signals
    float p0[12];
    p0[0] = vx_b * 2.0f;
    p0[1] = vy_b * 2.0f;
    p0[2] = vz_b * 2.0f;
    p0[3] = wx_b * 0.25f;
    p0[4] = wy_b * 0.25f;
    p0[5] = wz_b * 0.25f;
    p0[6] = g_b[0];
    p0[7] = g_b[1];
    p0[8] = g_b[2];
    p0[9] = cmd[0] * 2.0f;
    p0[10] = cmd[1] * 2.0f;
    p0[11] = cmd[2] * 0.25f;

    #pragma unroll
    for (int k = 0; k < 12; ++k) cb[k] = p0[k];

    if (enable_noise) {{
        ob[0] = (vx_b + n_lv * rng_normal(rng)) * 2.0f;
        ob[1] = (vy_b + n_lv * rng_normal(rng)) * 2.0f;
        ob[2] = (vz_b + n_lv * rng_normal(rng)) * 2.0f;
        ob[3] = (wx_b + n_av * rng_normal(rng)) * 0.25f;
        ob[4] = (wy_b + n_av * rng_normal(rng)) * 0.25f;
        ob[5] = (wz_b + n_av * rng_normal(rng)) * 0.25f;
        ob[6] = g_b[0] + n_gr * rng_normal(rng);
        ob[7] = g_b[1] + n_gr * rng_normal(rng);
        ob[8] = g_b[2] + n_gr * rng_normal(rng);
        ob[9] = p0[9];
        ob[10] = p0[10];
        ob[11] = p0[11];
    }} else {{
        #pragma unroll
        for (int k = 0; k < 12; ++k) ob[k] = p0[k];
    }}

    #pragma unroll
    for (int j = 0; j < 12; ++j) {{
        float qrel = q_j[j] - q_def_j[j];
        float qv_s = qd_j[j] * 0.05f;
        cb[12 + j] = qrel;
        cb[24 + j] = qv_s;
        cb[36 + j] = last_a[j];
        ob[12 + j] = enable_noise ? (qrel + n_qp * rng_normal(rng)) : qrel;
        ob[24 + j] = enable_noise ? ((qd_j[j] + n_qv * rng_normal(rng)) * 0.05f) : qv_s;
        ob[36 + j] = last_a[j];
    }}

    // 16D Privileged critic features at [priv_off .. priv_off + 15]
    float* pr = cb + priv_off;
    #pragma unroll
    for (int f = 0; f < 4; ++f) {{
        pr[0 + f] = foot_c[f];
        pr[4 + f] = foot_air[f];
        pr[8 + f] = fminf(foot_fmag[f] * 0.01f, 5.0f);
    }}
    pr[12] = z_rel;
    pr[13] = mass_sc - 1.0f;
    pr[14] = mu_sc - 1.0f;
    pr[15] = kp_sc - 1.0f;
}}

__device__ __forceinline__ void reset_single_go2_env(
    int b, int S,
    int terrain_code,
    int randomize_pose,
    int enable_dr,
    int cmd_resample_steps,
    int push_interval_steps,
    const float* __restrict__ q_default,
    const float* __restrict__ tp,
    const float* __restrict__ cmd_ranges,
    const float* __restrict__ drp,
    uint32_t& rng,
    float* __restrict__ q_soa,
    float* __restrict__ qd_soa,
    float* __restrict__ q_tgt_soa,
    float* __restrict__ x_soa,
    float* __restrict__ v_soa,
    float* __restrict__ dr_mass_scale,
    float* __restrict__ dr_mu_scale,
    float* __restrict__ dr_kp_scale,
    float* __restrict__ dr_kd_scale,
    uint8_t* __restrict__ failed_mask,
    float* __restrict__ last_action,
    float* __restrict__ prev_action,
    float* __restrict__ commands,
    float* __restrict__ air_time,
    float* __restrict__ contact_time,
    int32_t* __restrict__ episode_len,
    int32_t* __restrict__ cmd_timer,
    int32_t* __restrict__ push_timer,
    float* __restrict__ base_pose_buf,
    float& out_px, float& out_py, float& out_pz,
    float out_qbase[4],
    float& out_vxb, float& out_vyb, float& out_vzb,
    float& out_wxb, float& out_wyb, float& out_wzb,
    float out_qj[12], float out_qdj[12],
    float out_cmd[3],
    float& out_z_rel,
    float& out_mass_sc, float& out_mu_sc, float& out_kp_sc
) {{
    // drp layout:
    // [0,1]=mass_lo,hi  [2,3]=mu_lo,hi  [4,5]=kp_lo,hi  [6,7]=kd_lo,hi
    // [8]=xy_jit [9]=yaw_jit [10]=j_jit [11]=vel_jit
    // [12]=push_max_vel [13]=curr_scale [14]=unused [15..19]=obs_noise
    float csc = drp[13];
    float xy_jit = randomize_pose ? (drp[8] * csc) : 0.0f;
    float yaw_jit = randomize_pose ? (drp[9] * csc) : 0.0f;
    float j_jit = randomize_pose ? (drp[10] * csc) : 0.0f;
    float v_jit = randomize_pose ? (drp[11] * csc) : 0.0f;

    float px = q_default[0] + (xy_jit > 0.0f ? rng_uniform(rng, -xy_jit, xy_jit) : 0.0f);
    float py = q_default[1] + (xy_jit > 0.0f ? rng_uniform(rng, -xy_jit, xy_jit) : 0.0f);
    float zg = eval_terrain_z(px, py, terrain_code, tp);
    float pz = q_default[2] + zg + (randomize_pose ? 0.008f : 0.0f);

    float yaw = yaw_jit > 0.0f ? rng_uniform(rng, -yaw_jit, yaw_jit) : 0.0f;
    float hyaw = 0.5f * yaw;
    float qb[4] = {{0.0f, 0.0f, sinf(hyaw), cosf(hyaw)}};

    q_soa[0 * S + b] = px;
    q_soa[1 * S + b] = py;
    q_soa[2 * S + b] = pz;
    q_soa[3 * S + b] = qb[0];
    q_soa[4 * S + b] = qb[1];
    q_soa[5 * S + b] = qb[2];
    q_soa[6 * S + b] = qb[3];

    float wxb = v_jit > 0.0f ? rng_uniform(rng, -v_jit, v_jit) : 0.0f;
    float wyb = v_jit > 0.0f ? rng_uniform(rng, -v_jit, v_jit) : 0.0f;
    float wzb = v_jit > 0.0f ? rng_uniform(rng, -v_jit, v_jit) : 0.0f;
    float vxb = v_jit > 0.0f ? rng_uniform(rng, -v_jit, v_jit) : 0.0f;
    float vyb = v_jit > 0.0f ? rng_uniform(rng, -v_jit, v_jit) : 0.0f;
    float vzb = 0.0f;
    qd_soa[0 * S + b] = wxb;
    qd_soa[1 * S + b] = wyb;
    qd_soa[2 * S + b] = wzb;
    qd_soa[3 * S + b] = vxb;
    qd_soa[4 * S + b] = vyb;
    qd_soa[5 * S + b] = vzb;

    #pragma unroll
    for (int j = 0; j < 12; ++j) {{
        float qdef = q_default[7 + j];
        float qj = qdef + (j_jit > 0.0f ? rng_uniform(rng, -j_jit, j_jit) : 0.0f);
        q_soa[(7 + j) * S + b] = qj;
        qd_soa[(6 + j) * S + b] = 0.0f;
        q_tgt_soa[j * S + b] = qdef;
        last_action[b * 12 + j] = 0.0f;
        prev_action[b * 12 + j] = 0.0f;
        out_qj[j] = qj;
        out_qdj[j] = 0.0f;
    }}

    // Keep root world pose in x_soa[0] & base_pose_buf synchronized for height scanner
    x_soa[(0 * 7 + 0) * S + b] = px;
    x_soa[(0 * 7 + 1) * S + b] = py;
    x_soa[(0 * 7 + 2) * S + b] = pz;
    x_soa[(0 * 7 + 3) * S + b] = qb[0];
    x_soa[(0 * 7 + 4) * S + b] = qb[1];
    x_soa[(0 * 7 + 5) * S + b] = qb[2];
    x_soa[(0 * 7 + 6) * S + b] = qb[3];
    v_soa[(0 * 6 + 0) * S + b] = 0.0f;
    v_soa[(0 * 6 + 1) * S + b] = 0.0f;
    v_soa[(0 * 6 + 2) * S + b] = 0.0f;
    v_soa[(0 * 6 + 3) * S + b] = 0.0f;
    v_soa[(0 * 6 + 4) * S + b] = 0.0f;
    v_soa[(0 * 6 + 5) * S + b] = 0.0f;

    base_pose_buf[b * 7 + 0] = px;
    base_pose_buf[b * 7 + 1] = py;
    base_pose_buf[b * 7 + 2] = pz;
    base_pose_buf[b * 7 + 3] = qb[0];
    base_pose_buf[b * 7 + 4] = qb[1];
    base_pose_buf[b * 7 + 5] = qb[2];
    base_pose_buf[b * 7 + 6] = qb[3];

    #pragma unroll
    for (int f = 0; f < 4; ++f) {{
        air_time[b * 4 + f] = 0.0f;
        contact_time[b * 4 + f] = 0.0f;
    }}
    episode_len[b] = 0;
    failed_mask[b] = 0;

    // Resample commands uniformly from cmd_ranges [vx_lo, vx_hi, vy_lo, vy_hi, wz_lo, wz_hi]
    float cvx = rng_uniform(rng, cmd_ranges[0], cmd_ranges[1]);
    float cvy = rng_uniform(rng, cmd_ranges[2], cmd_ranges[3]);
    float cwz = rng_uniform(rng, cmd_ranges[4], cmd_ranges[5]);
    commands[b * 3 + 0] = cvx;
    commands[b * 3 + 1] = cvy;
    commands[b * 3 + 2] = cwz;
    cmd_timer[b] = cmd_resample_steps;
    push_timer[b] = push_interval_steps;

    // Domain randomization scales
    float m_sc = 1.0f, mu_sc = 1.0f, kp_sc = 1.0f, kd_sc = 1.0f;
    if (enable_dr) {{
        m_sc = 1.0f + csc * (rng_uniform(rng, drp[0], drp[1]) - 1.0f);
        mu_sc = 1.0f + csc * (rng_uniform(rng, drp[2], drp[3]) - 1.0f);
        kp_sc = 1.0f + csc * (rng_uniform(rng, drp[4], drp[5]) - 1.0f);
        kd_sc = 1.0f + csc * (rng_uniform(rng, drp[6], drp[7]) - 1.0f);
    }}
    dr_mass_scale[b] = m_sc;
    dr_mu_scale[b] = mu_sc;
    dr_kp_scale[b] = kp_sc;
    dr_kd_scale[b] = kd_sc;

    out_px = px; out_py = py; out_pz = pz;
    out_qbase[0] = qb[0]; out_qbase[1] = qb[1]; out_qbase[2] = qb[2]; out_qbase[3] = qb[3];
    out_vxb = vxb; out_vyb = vyb; out_vzb = vzb;
    out_wxb = wxb; out_wyb = wyb; out_wzb = wzb;
    out_cmd[0] = cvx; out_cmd[1] = cvy; out_cmd[2] = cwz;
    out_z_rel = pz - zg;
    out_mass_sc = m_sc; out_mu_sc = mu_sc; out_kp_sc = kp_sc;
}}

// ---------------------------------------------------------------------------
// Kernel 1: Fused Action Clamp + Action History Shift + SoA Target Write
// ---------------------------------------------------------------------------
extern "C" __global__ void go2_apply_actions_kernel(
    int B, int S,
    float action_scale,
    float clip_actions,
    const float* __restrict__ q_default,
    const float* __restrict__ actions,
    float* __restrict__ last_action,
    float* __restrict__ prev_action,
    float* __restrict__ q_tgt_soa
) {{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* act_b = actions + b * 12;
    float* la_b = last_action + b * 12;
    float* pa_b = prev_action + b * 12;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {{
        float a_raw = act_b[j];
        float a_cl = isfinite(a_raw) ? r_clamp(a_raw, -clip_actions, clip_actions) : 0.0f;
        pa_b[j] = la_b[j];
        la_b[j] = a_cl;
        q_tgt_soa[j * S + b] = q_default[7 + j] + action_scale * a_cl;
    }}
}}

// ---------------------------------------------------------------------------
// Kernel 2: Full Environment Reset Kernel (Zero Host Sync)
// ---------------------------------------------------------------------------
extern "C" __global__ void go2_reset_all_kernel(
    int B, int S,
    int obs_dim, int cobs_dim, int priv_off,
    int terrain_code,
    int randomize_pose,
    int enable_dr,
    int enable_noise,
    int cmd_resample_steps,
    int push_interval_steps,
    const float* __restrict__ q_default,
    const float* __restrict__ tp,
    const float* __restrict__ cmd_ranges,
    const float* __restrict__ drp,
    uint32_t* __restrict__ rng_state,
    float* __restrict__ q_soa,
    float* __restrict__ qd_soa,
    float* __restrict__ q_tgt_soa,
    float* __restrict__ x_soa,
    float* __restrict__ v_soa,
    float* __restrict__ dr_mass_scale,
    float* __restrict__ dr_mu_scale,
    float* __restrict__ dr_kp_scale,
    float* __restrict__ dr_kd_scale,
    uint8_t* __restrict__ failed_mask,
    float* __restrict__ last_action,
    float* __restrict__ prev_action,
    float* __restrict__ commands,
    float* __restrict__ air_time,
    float* __restrict__ contact_time,
    int32_t* __restrict__ episode_len,
    int32_t* __restrict__ cmd_timer,
    int32_t* __restrict__ push_timer,
    float* __restrict__ base_pose_buf,
    float* __restrict__ obs_buf,
    float* __restrict__ cobs_buf,
    float* __restrict__ rew_buf,
    uint8_t* __restrict__ term_buf,
    uint8_t* __restrict__ trunc_buf
) {{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    uint32_t rng = rng_state[b];

    float px, py, pz, qb[4], vxb, vyb, vzb, wxb, wyb, wzb, qj[12], qdj[12], cmd[3];
    float z_rel, m_sc, mu_sc, kp_sc;
    // Stagger initial timers across envs so pushes & command resamples stay decorrelated
    int st_cmd = 1 + (int)(pcg32_next(rng) % (uint32_t)(cmd_resample_steps > 0 ? cmd_resample_steps : 1));
    int st_push = 1 + (int)(pcg32_next(rng) % (uint32_t)(push_interval_steps > 0 ? push_interval_steps : 1));
    reset_single_go2_env(
        b, S, terrain_code, randomize_pose, enable_dr, st_cmd, st_push,
        q_default, tp, cmd_ranges, drp, rng,
        q_soa, qd_soa, q_tgt_soa, x_soa, v_soa,
        dr_mass_scale, dr_mu_scale, dr_kp_scale, dr_kd_scale,
        failed_mask, last_action, prev_action, commands, air_time, contact_time,
        episode_len, cmd_timer, push_timer, base_pose_buf,
        px, py, pz, qb, vxb, vyb, vzb, wxb, wyb, wzb, qj, qdj, cmd, z_rel, m_sc, mu_sc, kp_sc
    );

    float g_b[3] = {{0.0f, 0.0f, -1.0f}};
    float zeros12[12] = {{0,0,0,0,0,0,0,0,0,0,0,0}};
    float zeros4[4] = {{0,0,0,0}};
    write_go2_obs_and_critic(
        b, obs_dim, cobs_dim, priv_off, enable_noise, drp, rng,
        vxb, vyb, vzb, wxb, wyb, wzb, g_b, cmd, qj, q_default + 7, qdj, zeros12,
        zeros4, zeros4, zeros4, z_rel, m_sc, mu_sc, kp_sc, obs_buf, cobs_buf
    );
    rew_buf[b] = 0.0f;
    term_buf[b] = 0;
    trunc_buf[b] = 0;
    rng_state[b] = rng;
}}

// ---------------------------------------------------------------------------
// Kernel 3: Single Fused Post-Step / Obs / 12-Term Reward / Term / Selective-Reset
// ---------------------------------------------------------------------------
extern "C" __global__ void go2_post_step_kernel(
    int B, int S,
    int obs_dim, int cobs_dim, int priv_off,
    float step_dt,
    int max_episode_len,
    float cos_max_tilt,
    float min_base_height,
    int terrain_code,
    int randomize_pose,
    int enable_dr,
    int enable_pushes,
    int enable_noise,
    int cmd_resample_steps,
    int push_interval_steps,
    const float* __restrict__ q_default,
    const float* __restrict__ q_soft_min,
    const float* __restrict__ q_soft_max,
    const float* __restrict__ tp,
    const float* __restrict__ cmd_ranges,
    const float* __restrict__ rw,
    const float* __restrict__ drp,
    uint32_t* __restrict__ rng_state,
    float* __restrict__ q_soa,
    float* __restrict__ qd_soa,
    float* __restrict__ q_tgt_soa,
    float* __restrict__ x_soa,
    float* __restrict__ v_soa,
    const float* __restrict__ jtrq_soa,
    const float* __restrict__ foot_f_soa,
    const float* __restrict__ body_f_soa,
    float* __restrict__ dr_mass_scale,
    float* __restrict__ dr_mu_scale,
    float* __restrict__ dr_kp_scale,
    float* __restrict__ dr_kd_scale,
    uint8_t* __restrict__ failed_mask,
    float* __restrict__ last_action,
    float* __restrict__ prev_action,
    float* __restrict__ commands,
    float* __restrict__ air_time,
    float* __restrict__ contact_time,
    int32_t* __restrict__ episode_len,
    int32_t* __restrict__ cmd_timer,
    int32_t* __restrict__ push_timer,
    float* __restrict__ base_pose_buf,
    float* __restrict__ obs_buf,
    float* __restrict__ cobs_buf,
    float* __restrict__ rew_buf,
    uint8_t* __restrict__ term_buf,
    uint8_t* __restrict__ trunc_buf
) {{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    uint32_t rng = rng_state[b];

    // 1. Load post-physics generalized state (100% coalesced SoA!)
    float px = q_soa[0 * S + b];
    float py = q_soa[1 * S + b];
    float pz = q_soa[2 * S + b];
    float qb_raw[4] = {{q_soa[3 * S + b], q_soa[4 * S + b], q_soa[5 * S + b], q_soa[6 * S + b]}};
    float wxb = qd_soa[0 * S + b];
    float wyb = qd_soa[1 * S + b];
    float wzb = qd_soa[2 * S + b];
    float vxb = qd_soa[3 * S + b];
    float vyb = qd_soa[4 * S + b];
    float vzb = qd_soa[5 * S + b];

    bool all_fin = (
        isfinite(px) && isfinite(py) && isfinite(pz) &&
        isfinite(qb_raw[0]) && isfinite(qb_raw[1]) && isfinite(qb_raw[2]) && isfinite(qb_raw[3]) &&
        isfinite(wxb) && isfinite(wyb) && isfinite(wzb) &&
        isfinite(vxb) && isfinite(vyb) && isfinite(vzb)
    );

    float qj[12], qdj[12], tauj[12], la[12], pa[12];
    #pragma unroll
    for (int j = 0; j < 12; ++j) {{
        qj[j] = q_soa[(7 + j) * S + b];
        qdj[j] = qd_soa[(6 + j) * S + b];
        tauj[j] = jtrq_soa[j * S + b];
        la[j] = last_action[b * 12 + j];
        pa[j] = prev_action[b * 12 + j];
        all_fin = all_fin && isfinite(qj[j]) && isfinite(qdj[j]) && isfinite(tauj[j]);
    }}

    // Normalize base quaternion safely and project world gravity (0, 0, -1) into body frame
    float qb[4] = {{0.0f, 0.0f, 0.0f, 1.0f}};
    if (all_fin) {{
        float qn = sqrtf(qb_raw[0]*qb_raw[0] + qb_raw[1]*qb_raw[1] + qb_raw[2]*qb_raw[2] + qb_raw[3]*qb_raw[3]);
        if (qn > 1e-6f) {{
            float inv_q = 1.0f / qn;
            qb[0] = qb_raw[0]*inv_q; qb[1] = qb_raw[1]*inv_q;
            qb[2] = qb_raw[2]*inv_q; qb[3] = qb_raw[3]*inv_q;
        }} else {{
            all_fin = false;
        }}
    }}
    float qc[4];
    qconj(qb, qc);
    float g_down[3] = {{0.0f, 0.0f, -1.0f}};
    float g_b[3];
    qrot(qc, g_down, g_b);

    float zg = all_fin ? eval_terrain_z(px, py, terrain_code, tp) : 0.0f;
    float z_rel = all_fin ? (pz - zg) : 0.0f;

    // 2. Load commands & reward weights
    // rw layout (23 floats):
    // [0]=w_lin_vel [1]=inv_lin_std2 [2]=w_ang_vel [3]=inv_ang_std2
    // [4]=w_air_time [5]=air_thresh [6]=air_max [7]=w_lin_z
    // [8]=w_ang_xy [9]=w_flat_ori [10]=w_base_h [11]=target_h
    // [12]=w_dof_lim [13]=w_torques [14]=w_act_rate [15]=w_undesired
    // [16]=contact_thresh [17]=w_feet_slip [18]=w_hip_dev [19]=w_joint_dev
    // [20]=w_alive [21]=w_term_pen [22]=w_trot_gait
    float cmd[3] = {{commands[b * 3 + 0], commands[b * 3 + 1], commands[b * 3 + 2]}};
    float c_thresh = rw[16];

    // 3. Foot contacts, air-time, and exact world-frame foot slip velocity
    const int calf_ids[4] = {{3, 6, 9, 12}};
    const float foot_off_local[3] = {{0.0f, 0.0f, -0.213f}};
    float foot_c[4], foot_air_now[4], foot_fmag[4];
    float rew_air = 0.0f;
    float slip_sq = 0.0f;
    float undesired_cnt = 0.0f;
    float cmd_speed = sqrtf(cmd[0]*cmd[0] + cmd[1]*cmd[1]) + 0.5f * fabsf(cmd[2]);
    float is_moving = (cmd_speed > 0.1f) ? 1.0f : 0.0f;

    #pragma unroll
    for (int f = 0; f < 4; ++f) {{
        float fx = foot_f_soa[(f * 3 + 0) * S + b];
        float fy = foot_f_soa[(f * 3 + 1) * S + b];
        float fz = foot_f_soa[(f * 3 + 2) * S + b];
        float fm = (isfinite(fx) && isfinite(fy) && isfinite(fz)) ? sqrtf(fx*fx + fy*fy + fz*fz) : 0.0f;
        foot_fmag[f] = fm;
        bool in_c = (fm > c_thresh);
        foot_c[f] = in_c ? 1.0f : 0.0f;

        float ct_prev = contact_time[b * 4 + f];
        float at_prev = air_time[b * 4 + f];
        bool first_c = in_c && (ct_prev == 0.0f) && (at_prev > 0.0f);
        if (first_c) {{
            float air_dur = fminf(at_prev, rw[6]);
            rew_air += (air_dur - rw[5]) * is_moving;
        }}
        float ct_new = in_c ? (ct_prev + step_dt) : 0.0f;
        float at_new = in_c ? 0.0f : (at_prev + step_dt);
        contact_time[b * 4 + f] = ct_new;
        air_time[b * 4 + f] = at_new;
        foot_air_now[f] = at_new;

        int cid = calf_ids[f];
        if (in_c && all_fin) {{
            float q_calf[4] = {{
                x_soa[(cid * 7 + 3) * S + b], x_soa[(cid * 7 + 4) * S + b],
                x_soa[(cid * 7 + 5) * S + b], x_soa[(cid * 7 + 6) * S + b]
            }};
            float v_calf_lin[3] = {{
                v_soa[(cid * 6 + 0) * S + b], v_soa[(cid * 6 + 1) * S + b], v_soa[(cid * 6 + 2) * S + b]
            }};
            float v_calf_ang[3] = {{
                v_soa[(cid * 6 + 3) * S + b], v_soa[(cid * 6 + 4) * S + b], v_soa[(cid * 6 + 5) * S + b]
            }};
            float arm_w[3], wxr[3];
            qrot(q_calf, foot_off_local, arm_w);
            cross3(v_calf_ang, arm_w, wxr);
            float vfx = v_calf_lin[0] + wxr[0];
            float vfy = v_calf_lin[1] + wxr[1];
            slip_sq += vfx * vfx + vfy * vfy;
        }}

        // Residual non-foot shin contact on calf body (body_f[calf] - foot_f[f])
        float shx = body_f_soa[(cid * 3 + 0) * S + b] - fx;
        float shy = body_f_soa[(cid * 3 + 1) * S + b] - fy;
        float shz = body_f_soa[(cid * 3 + 2) * S + b] - fz;
        if (shx*shx + shy*shy + shz*shz > c_thresh * c_thresh) {{
            undesired_cnt += 1.0f;
        }}
    }}

    // Undesired contacts on torso (0), hips (1,4,7,10), thighs (2,5,8,11)
    const int nonfoot_ids[9] = {{0, 1, 2, 4, 5, 7, 8, 10, 11}};
    #pragma unroll
    for (int k = 0; k < 9; ++k) {{
        int bid = nonfoot_ids[k];
        float bx = body_f_soa[(bid * 3 + 0) * S + b];
        float by = body_f_soa[(bid * 3 + 1) * S + b];
        float bz = body_f_soa[(bid * 3 + 2) * S + b];
        if (bx*bx + by*by + bz*bz > c_thresh * c_thresh) {{
            undesired_cnt += 1.0f;
        }}
    }}

    // 4. Compute all 12+ Isaac-Lab Go2 reward terms
    float dvx = vxb - cmd[0];
    float dvy = vyb - cmd[1];
    float dwz = wzb - cmd[2];
    float r_lin_xy = rw[0] * expf(-(dvx*dvx + dvy*dvy) * rw[1]);
    float r_ang_z = rw[2] * expf(-(dwz*dwz) * rw[3]);
    float r_lin_z = rw[7] * (vzb * vzb);
    float r_ang_xy = rw[8] * (wxb * wxb + wyb * wyb);
    float r_flat = rw[9] * (g_b[0] * g_b[0] + g_b[1] * g_b[1]);
    float dh = z_rel - rw[11];
    float r_height = rw[10] * (dh * dh);

    float lim_pen = 0.0f;
    float trq_sq = 0.0f;
    float act_rate_sq = 0.0f;
    float hip_dev_sq = 0.0f;
    float jnt_dev_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {{
        float lo_v = fmaxf(q_soft_min[j] - qj[j], 0.0f);
        float hi_v = fmaxf(qj[j] - q_soft_max[j], 0.0f);
        lim_pen += lo_v * lo_v + hi_v * hi_v;
        trq_sq += tauj[j] * tauj[j];
        float da = la[j] - pa[j];
        act_rate_sq += da * da;
        float dq = qj[j] - q_default[7 + j];
        if (j % 3 == 0) hip_dev_sq += dq * dq;
        else jnt_dev_sq += dq * dq;
    }}
    float r_dof_lim = rw[12] * lim_pen;
    float r_trq = rw[13] * trq_sq;
    float r_act_rate = rw[14] * act_rate_sq;
    float r_undesired = rw[15] * undesired_cnt;
    float r_slip = rw[17] * slip_sq;
    float r_hip_dev = rw[18] * hip_dev_sq;
    float r_jnt_dev = rw[19] * jnt_dev_sq;

    // Diagonal trot contact-phase reward (100% Z2-equivariant: FL+RR <-> FR+RL)
    bool c0 = (foot_c[0] > 0.5f), c1 = (foot_c[1] > 0.5f), c2 = (foot_c[2] > 0.5f), c3 = (foot_c[3] > 0.5f);
    bool diag_trot = ((c0 && c3 && !c1 && !c2) || (c1 && c2 && !c0 && !c3));
    bool para_bound = ((c0 == c1) && (c2 == c3) && (c0 != c2));
    bool all_air = (!c0 && !c1 && !c2 && !c3);
    float trot_sig = diag_trot ? 1.0f : (para_bound ? -0.8f : (all_air ? -0.5f : 0.0f));
    float r_trot = rw[22] * is_moving * trot_sig;

    // 5. Termination & Timeout
    int ep_len = episode_len[b] + 1;
    episode_len[b] = ep_len;
    bool solver_fail = (failed_mask[b] != 0) || (!all_fin);
    bool tilt_bad = (g_b[2] > -cos_max_tilt);
    bool height_bad = (z_rel < min_base_height);
    bool terminated = solver_fail || tilt_bad || height_bad;
    bool truncated = (!terminated) && (ep_len >= max_episode_len);
    bool done = terminated || truncated;

    float r_alive = terminated ? 0.0f : rw[20];
    float rew = step_dt * (
        r_lin_xy + r_ang_z + r_lin_z + r_ang_xy + r_flat + r_height
        + r_dof_lim + r_trq + r_act_rate + r_undesired + r_slip
        + r_hip_dev + r_jnt_dev + r_alive + r_trot
    ) + rw[4] * rew_air;
    if (terminated) {{
        rew += rw[21];
    }}
    if (!isfinite(rew)) {{
        rew = rw[21];
    }}

    float m_sc = dr_mass_scale[b];
    float mu_sc = dr_mu_scale[b];
    float kp_sc = dr_kp_scale[b];

    // 6. Selective Reset OR Continuing Command Resample / Random Velocity Push
    if (done) {{
        reset_single_go2_env(
            b, S, terrain_code, randomize_pose, enable_dr,
            cmd_resample_steps, push_interval_steps,
            q_default, tp, cmd_ranges, drp, rng,
            q_soa, qd_soa, q_tgt_soa, x_soa, v_soa,
            dr_mass_scale, dr_mu_scale, dr_kp_scale, dr_kd_scale,
            failed_mask, last_action, prev_action, commands, air_time, contact_time,
            episode_len, cmd_timer, push_timer, base_pose_buf,
            px, py, pz, qb, vxb, vyb, vzb, wxb, wyb, wzb, qj, qdj, cmd, z_rel, m_sc, mu_sc, kp_sc
        );
        g_b[0] = 0.0f; g_b[1] = 0.0f; g_b[2] = -1.0f;
        #pragma unroll
        for (int j = 0; j < 12; ++j) la[j] = 0.0f;
        #pragma unroll
        for (int f = 0; f < 4; ++f) {{
            foot_c[f] = 0.0f;
            foot_air_now[f] = 0.0f;
            foot_fmag[f] = 0.0f;
        }}
    }} else {{
        // Continuing env: resample commands & apply random pushes on timer expiry
        int ct = cmd_timer[b] - 1;
        if (ct <= 0) {{
            cmd[0] = rng_uniform(rng, cmd_ranges[0], cmd_ranges[1]);
            cmd[1] = rng_uniform(rng, cmd_ranges[2], cmd_ranges[3]);
            cmd[2] = rng_uniform(rng, cmd_ranges[4], cmd_ranges[5]);
            commands[b * 3 + 0] = cmd[0];
            commands[b * 3 + 1] = cmd[1];
            commands[b * 3 + 2] = cmd[2];
            ct = cmd_resample_steps;
        }}
        cmd_timer[b] = ct;

        if (enable_pushes) {{
            int pt = push_timer[b] - 1;
            if (pt <= 0) {{
                float pmax = drp[12] * drp[13];
                if (pmax > 0.0f) {{
                    vxb += rng_uniform(rng, -pmax, pmax);
                    vyb += rng_uniform(rng, -pmax, pmax);
                    qd_soa[3 * S + b] = vxb;
                    qd_soa[4 * S + b] = vyb;
                }}
                pt = push_interval_steps;
            }}
            push_timer[b] = pt;
        }}

        base_pose_buf[b * 7 + 0] = px;
        base_pose_buf[b * 7 + 1] = py;
        base_pose_buf[b * 7 + 2] = pz;
        base_pose_buf[b * 7 + 3] = qb[0];
        base_pose_buf[b * 7 + 4] = qb[1];
        base_pose_buf[b * 7 + 5] = qb[2];
        base_pose_buf[b * 7 + 6] = qb[3];
    }}

    // 7. Write 48D actor obs + privileged critic obs + step outputs
    write_go2_obs_and_critic(
        b, obs_dim, cobs_dim, priv_off, enable_noise, drp, rng,
        vxb, vyb, vzb, wxb, wyb, wzb, g_b, cmd, qj, q_default + 7, qdj, la,
        foot_c, foot_air_now, foot_fmag, z_rel, m_sc, mu_sc, kp_sc, obs_buf, cobs_buf
    );
    rew_buf[b] = rew;
    term_buf[b] = terminated ? 1 : 0;
    trunc_buf[b] = truncated ? 1 : 0;
    rng_state[b] = rng;
}}
"""


# ---------------------------------------------------------------------------
# Pure-PyTorch Post-Step Reference (for Bit-Tight Parity Verification)
# ---------------------------------------------------------------------------
def compute_go2_post_step_reference(
    *,
    q: torch.Tensor,
    qd: torch.Tensor,
    x: torch.Tensor,
    v: torch.Tensor,
    joint_torque: torch.Tensor,
    foot_contact_forces: torch.Tensor,
    body_contact_forces: torch.Tensor,
    failed_mask: torch.Tensor,
    q_default: torch.Tensor,
    q_soft_min: torch.Tensor,
    q_soft_max: torch.Tensor,
    last_action: torch.Tensor,
    prev_action: torch.Tensor,
    commands: torch.Tensor,
    air_time: torch.Tensor,
    contact_time: torch.Tensor,
    episode_len: torch.Tensor,
    dr_mass_scale: torch.Tensor,
    dr_mu_scale: torch.Tensor,
    dr_kp_scale: torch.Tensor,
    reward_cfg: Go2RewardCfg,
    step_dt: float,
    max_episode_len: int,
    cos_max_tilt: float,
    min_base_height: float,
    ground_z: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Exact pure-PyTorch reference of pre-reset obs, critic_obs, reward, term, trunc, and air-time."""
    B = int(q.shape[0])
    dev = q.device
    rw = reward_cfg
    pos = q[:, 0:3]
    qb = q[:, 3:7]
    qn = torch.linalg.vector_norm(qb, dim=-1, keepdim=True).clamp_min(1e-6)
    qb = qb / qn
    wb = qd[:, 0:3]
    vb = qd[:, 3:6]
    qj = q[:, 7:19]
    qdj = qd[:, 6:18]

    g_down = torch.tensor([0.0, 0.0, -1.0], device=dev, dtype=q.dtype).expand(B, 3)
    g_b = quat_rotate(quat_conj(qb), g_down)
    zg = torch.zeros((B,), device=dev, dtype=q.dtype) if ground_z is None else ground_z
    z_rel = pos[:, 2] - zg

    foot_fmag = torch.linalg.vector_norm(foot_contact_forces, dim=-1)  # [B, 4]
    in_c = foot_fmag > float(rw.contact_force_threshold)
    first_c = in_c & (contact_time == 0.0) & (air_time > 0.0)
    cmd_speed = torch.linalg.vector_norm(commands[:, :2], dim=-1) + 0.5 * commands[:, 2].abs()
    is_moving = (cmd_speed > 0.1).float()
    air_dur = air_time.clamp_max(float(rw.air_time_max))
    rew_air = (((air_dur - float(rw.air_time_threshold)) * first_c.float()).sum(dim=-1)) * is_moving

    new_contact_time = torch.where(in_c, contact_time + step_dt, torch.zeros_like(contact_time))
    new_air_time = torch.where(in_c, torch.zeros_like(air_time), air_time + step_dt)

    # Exact foot world slip velocity
    slip_sq = torch.zeros((B,), device=dev, dtype=q.dtype)
    undesired_cnt = torch.zeros((B,), device=dev, dtype=q.dtype)
    foot_off = torch.tensor([0.0, 0.0, -_GO2_L_CALF], device=dev, dtype=q.dtype).expand(B, 3)
    c_th = float(rw.contact_force_threshold)
    for fi, cid in enumerate(_GO2_CALF_BODY_IDS):
        q_c = x[:, cid, 3:7]
        v_lin = v[:, cid, 0:3]
        v_ang = v[:, cid, 3:6]
        arm_w = quat_rotate(q_c, foot_off)
        v_foot = v_lin + torch.linalg.cross(v_ang, arm_w, dim=-1)
        slip_sq = slip_sq + torch.where(in_c[:, fi], v_foot[:, 0].square() + v_foot[:, 1].square(), torch.zeros_like(slip_sq))
        shin_f = body_contact_forces[:, cid, :] - foot_contact_forces[:, fi, :]
        undesired_cnt = undesired_cnt + (shin_f.square().sum(dim=-1) > c_th * c_th).float()

    for bid in _GO2_NONFOOT_BODY_IDS:
        bf = body_contact_forces[:, bid, :]
        undesired_cnt = undesired_cnt + (bf.square().sum(dim=-1) > c_th * c_th).float()

    dv_xy = (vb[:, :2] - commands[:, :2]).square().sum(dim=-1)
    dw_z = (wb[:, 2] - commands[:, 2]).square()
    r_lin_xy = float(rw.track_lin_vel_xy_exp) * torch.exp(-dv_xy / max(float(rw.lin_vel_std) ** 2, 1e-6))
    r_ang_z = float(rw.track_ang_vel_z_exp) * torch.exp(-dw_z / max(float(rw.ang_vel_std) ** 2, 1e-6))
    r_lin_z = float(rw.lin_vel_z_l2) * vb[:, 2].square()
    r_ang_xy = float(rw.ang_vel_xy_l2) * wb[:, :2].square().sum(dim=-1)
    r_flat = float(rw.flat_orientation_l2) * g_b[:, :2].square().sum(dim=-1)
    r_height = float(rw.base_height_l2) * (z_rel - float(rw.target_base_height)).square()

    lim_pen = (
        (q_soft_min[None, :] - qj).clamp_min(0.0).square()
        + (qj - q_soft_max[None, :]).clamp_min(0.0).square()
    ).sum(dim=-1)
    r_dof_lim = float(rw.dof_pos_limits) * lim_pen
    r_trq = float(rw.dof_torques_l2) * joint_torque.square().sum(dim=-1)
    r_act_rate = float(rw.action_rate_l2) * (last_action - prev_action).square().sum(dim=-1)
    r_undesired = float(rw.undesired_contacts) * undesired_cnt
    r_slip = float(rw.feet_slip) * slip_sq

    dq = qj - q_default[None, 7:19]
    hip_idx = [0, 3, 6, 9]
    other_idx = [1, 2, 4, 5, 7, 8, 10, 11]
    r_hip_dev = float(rw.hip_deviation_l2) * dq[:, hip_idx].square().sum(dim=-1)
    r_jnt_dev = float(rw.joint_deviation_l2) * dq[:, other_idx].square().sum(dim=-1)

    c0, c1, c2, c3 = in_c[:, 0], in_c[:, 1], in_c[:, 2], in_c[:, 3]
    diag_trot = (c0 & c3 & (~c1) & (~c2)) | (c1 & c2 & (~c0) & (~c3))
    para_bound = (c0 == c1) & (c2 == c3) & (c0 != c2)
    all_air = (~c0) & (~c1) & (~c2) & (~c3)
    trot_sig = torch.where(
        diag_trot,
        torch.ones_like(r_lin_xy),
        torch.where(
            para_bound,
            torch.full_like(r_lin_xy, -0.8),
            torch.where(all_air, torch.full_like(r_lin_xy, -0.5), torch.zeros_like(r_lin_xy)),
        ),
    )
    r_trot = float(rw.trot_gait_reward) * is_moving * trot_sig

    all_fin = (
        torch.isfinite(q).all(dim=-1)
        & torch.isfinite(qd).all(dim=-1)
        & torch.isfinite(joint_torque).all(dim=-1)
    )
    ep_next = episode_len + 1
    terminated = failed_mask | (~all_fin) | (g_b[:, 2] > -float(cos_max_tilt)) | (z_rel < float(min_base_height))
    truncated = (~terminated) & (ep_next >= int(max_episode_len))
    r_alive = torch.where(terminated, torch.zeros_like(r_lin_xy), torch.full_like(r_lin_xy, float(rw.alive_bonus)))

    rew = float(step_dt) * (
        r_lin_xy + r_ang_z + r_lin_z + r_ang_xy + r_flat + r_height
        + r_dof_lim + r_trq + r_act_rate + r_undesired + r_slip
        + r_hip_dev + r_jnt_dev + r_alive + r_trot
    ) + float(rw.feet_air_time) * rew_air
    rew = torch.where(terminated, rew + float(rw.termination_penalty), rew)

    cmd_scaled = torch.stack((commands[:, 0] * 2.0, commands[:, 1] * 2.0, commands[:, 2] * 0.25), dim=-1)
    obs = torch.cat(
        (vb * 2.0, wb * 0.25, g_b, cmd_scaled, dq, qdj * 0.05, last_action),
        dim=-1,
    )
    priv = torch.cat(
        (
            in_c.float(),
            new_air_time,
            (foot_fmag * 0.01).clamp_max(5.0),
            z_rel[:, None],
            (dr_mass_scale - 1.0)[:, None],
            (dr_mu_scale - 1.0)[:, None],
            (dr_kp_scale - 1.0)[:, None],
        ),
        dim=-1,
    )
    return {
        'obs': obs,
        'critic_obs': torch.cat((obs, priv), dim=-1),
        'reward': rew,
        'terminated': terminated,
        'truncated': truncated,
        'air_time': new_air_time,
        'contact_time': new_contact_time,
    }


# ---------------------------------------------------------------------------
# Ultra-Fast Zero-Sync Fused GPU Go2 Environment
# ---------------------------------------------------------------------------
class FusedGo2QuadrupedEnv:
    """Zero-sync fused NVRTC GPU Go2 RL Environment backed by ``FeatherstoneGpuSolver``."""

    BLOCK_THREADS: int = 256

    def __init__(
        self,
        num_envs: int = 4096,
        *,
        terrain: str = 'flat',
        dt: float = 0.005,
        decimation: int = 4,
        episode_length_s: float = 20.0,
        use_height_scan: bool = False,
        height_scan_resolution: float = 0.12,
        height_scan_size: tuple[float, float] = (0.72, 0.48),
        action_scale: float = 0.30,
        clip_actions: float = 5.0,
        pgs_iters: int = 8,
        enable_dr: bool = True,
        enable_pushes: bool = True,
        obs_noise: bool = True,
        randomize_pose: bool = True,
        max_tilt_rad: float = 1.05,
        min_base_height: float = 0.14,
        command_ranges: Go2CommandRanges | None = None,
        reward_cfg: Go2RewardCfg | None = None,
        dr_cfg: Go2DRCfg | None = None,
        kp: float = 25.0,
        kd: float = 0.5,
        foot_mu: float = 1.0,
        device: str | torch.device = 'cuda',
        seed: int = 42,
    ) -> None:
        if not is_featherstone_gpu_available():
            raise RuntimeError('FusedGo2QuadrupedEnv requires CUDA + bundled NVRTC runtime')

        self.num_envs = int(num_envs)
        self.terrain = str(terrain).lower().strip()
        self.dt = float(dt)
        self.decimation = int(decimation)
        self.step_dt = self.dt * self.decimation
        self.max_episode_len = max(1, int(round(float(episode_length_s) / self.step_dt)))
        self.action_scale = float(action_scale)
        self.clip_actions = float(clip_actions)
        self.action_dim = 12
        self.use_height_scan = bool(use_height_scan)
        self.enable_dr = bool(enable_dr)
        self.enable_pushes = bool(enable_pushes)
        self.obs_noise = bool(obs_noise)
        self.randomize_pose = bool(randomize_pose)
        self.cos_max_tilt = math.cos(float(max_tilt_rad))
        self.min_base_height = float(min_base_height)
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')

        self.command_ranges = command_ranges if command_ranges is not None else Go2CommandRanges()
        self.reward_cfg = reward_cfg if reward_cfg is not None else Go2RewardCfg()
        self.dr_cfg = dr_cfg if dr_cfg is not None else Go2DRCfg()
        self._curriculum_level = 1.0

        # Build authentic Unitree Go2 rigid quadruped graph & terrain SDF world
        self.graph = build_go2_rigid_quadruped_graph(kp=kp, kd=kd, foot_mu=foot_mu)
        self.tree = compile_articulation_tree(self.graph)
        self.world, self._terrain_meta = build_go2_terrain_world(self.terrain)

        # Keep solver.use_cuda_graph=False so outer FastGpuPPO CUDAGraph captures solver directly!
        self.solver = FeatherstoneGpuSolver(
            self.tree,
            self.world,
            batch=self.num_envs,
            dt=self.dt,
            device=self.device,
            dtype=torch.float32,
            pgs_iters=int(pgs_iters),
            use_cuda_graph=False,
        )

        # Optional NVRTC GpuHeightScanner for rough / stairs terrain
        self.height_scanner: GpuHeightScanner | None = None
        self.height_scan_shape: tuple[int, int] | None = None
        self.height_scan_dim: int = 0
        if self.use_height_scan:
            self.height_scanner = GpuHeightScanner(
                world=self.world,
                resolution=float(height_scan_resolution),
                size=height_scan_size,
                ray_start_z=1.5,
                max_dist=4.0,
                dtype=torch.float32,
                device=self.device,
            )
            self.height_scan_shape = self.height_scanner.grid_shape
            self.height_scan_dim = int(self.height_scan_shape[0] * self.height_scan_shape[1])

        self.proprio_dim = 48
        self.obs_dim = self.proprio_dim + self.height_scan_dim
        self.critic_obs_dim = self.obs_dim + _GO2_PRIV_DIM

        # Compile cached fused RL NVRTC module
        src = _generate_go2_rl_cuda_source()
        self._rl_mod = NvrtcModule.get_cached(src, 'go2_fused_rl_v1', extra_opts=('--use_fast_math',))
        self._rl_mod.func('go2_apply_actions_kernel')
        self._rl_mod.func('go2_reset_all_kernel')
        self._rl_mod.func('go2_post_step_kernel')

        # Persistent GPU buffers (fixed VRAM addresses for CUDAGraph!)
        dev = self.device
        B = self.num_envs
        self.q_default = self.solver.q_default.contiguous()  # [19]

        # Soft joint limits (margin around center of [q_min, q_max])
        soft_min: list[float] = []
        soft_max: list[float] = []
        margin = float(self.reward_cfg.dof_limit_margin)
        for aid in range(12):
            tb = self.tree.body_of_act[aid]
            lo, hi = float(self.tree.q_min[tb]), float(self.tree.q_max[tb])
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * margin
            soft_min.append(mid - half)
            soft_max.append(mid + half)
        self._q_soft_min = torch.tensor(soft_min, device=dev, dtype=torch.float32)
        self._q_soft_max = torch.tensor(soft_max, device=dev, dtype=torch.float32)

        # Terrain, command, reward, DR device parameter vectors (modifiable in-place for curriculum!)
        tm = self._terrain_meta
        self._terrain_code = int(tm['terrain_code'])
        self._terrain_params = torch.tensor(
            [
                float(tm['slope_x']), float(tm['slope_y']), float(tm['wave_amp']),
                float(tm['wave_kx']), float(tm['wave_ky']), float(tm['z_off']),
                float(tm['stair_x0']), float(tm['stair_w']), float(tm['stair_h']),
                float(tm['stair_n']), float(tm['stair_half_y']), float(tm['stair_land_len']),
            ],
            device=dev,
            dtype=torch.float32,
        )
        self._cmd_ranges_t = torch.zeros((6,), device=dev, dtype=torch.float32)
        self._rw_params_t = torch.zeros((23,), device=dev, dtype=torch.float32)
        self._dr_params_t = torch.zeros((20,), device=dev, dtype=torch.float32)
        self._sync_param_buffers()

        # Per-env persistent PCG32 RNG state (u32 stored in int32 tensor)
        rng_init = ((torch.arange(B, device=dev, dtype=torch.int64) + 1) * 2654435761 + int(seed) * 2246822519) & 0xFFFFFFFF
        self._rng_state = rng_init.to(dtype=torch.int32).contiguous()

        self.last_action_buf = torch.zeros((B, 12), device=dev, dtype=torch.float32)
        self.prev_action_buf = torch.zeros((B, 12), device=dev, dtype=torch.float32)
        self.commands_buf = torch.zeros((B, 3), device=dev, dtype=torch.float32)
        self.air_time_buf = torch.zeros((B, 4), device=dev, dtype=torch.float32)
        self.contact_time_buf = torch.zeros((B, 4), device=dev, dtype=torch.float32)
        self.episode_len_buf = torch.zeros((B,), device=dev, dtype=torch.int32)
        self._cmd_timer_buf = torch.zeros((B,), device=dev, dtype=torch.int32)
        self._push_timer_buf = torch.zeros((B,), device=dev, dtype=torch.int32)
        self.base_pose_buf = torch.zeros((B, 7), device=dev, dtype=torch.float32)

        self.obs_buf = torch.zeros((B, self.obs_dim), device=dev, dtype=torch.float32)
        self.critic_obs_buf = torch.zeros((B, self.critic_obs_dim), device=dev, dtype=torch.float32)
        self.rew_buf = torch.zeros((B,), device=dev, dtype=torch.float32)
        self._term_u8 = torch.zeros((B,), device=dev, dtype=torch.uint8)
        self._trunc_u8 = torch.zeros((B,), device=dev, dtype=torch.uint8)
        self.term_buf = self._term_u8.view(torch.bool)
        self.trunc_buf = self._trunc_u8.view(torch.bool)

        self._cmd_resample_steps = max(1, int(round(float(self.command_ranges.resample_time_s) / self.step_dt)))
        self._push_interval_steps = max(1, int(round(float(self.dr_cfg.push_interval_s) / self.step_dt)))
        self._blocks = (B + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS

        self.reset()

    def _sync_param_buffers(self) -> None:
        cr = self.command_ranges
        rw = self.reward_cfg
        dr = self.dr_cfg
        self._cmd_ranges_t.copy_(
            torch.tensor(
                [
                    cr.lin_vel_x[0], cr.lin_vel_x[1],
                    cr.lin_vel_y[0], cr.lin_vel_y[1],
                    cr.ang_vel_z[0], cr.ang_vel_z[1],
                ],
                device=self.device,
                dtype=torch.float32,
            )
        )
        self._rw_params_t.copy_(
            torch.tensor(
                [
                    rw.track_lin_vel_xy_exp, 1.0 / max(rw.lin_vel_std ** 2, 1e-6),
                    rw.track_ang_vel_z_exp, 1.0 / max(rw.ang_vel_std ** 2, 1e-6),
                    rw.feet_air_time, rw.air_time_threshold, rw.air_time_max, rw.lin_vel_z_l2,
                    rw.ang_vel_xy_l2, rw.flat_orientation_l2, rw.base_height_l2, rw.target_base_height,
                    rw.dof_pos_limits, rw.dof_torques_l2, rw.action_rate_l2, rw.undesired_contacts,
                    rw.contact_force_threshold, rw.feet_slip, rw.hip_deviation_l2, rw.joint_deviation_l2,
                    rw.alive_bonus, rw.termination_penalty, rw.trot_gait_reward,
                ],
                device=self.device,
                dtype=torch.float32,
            )
        )
        self._dr_params_t.copy_(
            torch.tensor(
                [
                    dr.mass_scale_range[0], dr.mass_scale_range[1],
                    dr.mu_scale_range[0], dr.mu_scale_range[1],
                    dr.kp_scale_range[0], dr.kp_scale_range[1],
                    dr.kd_scale_range[0], dr.kd_scale_range[1],
                    dr.init_pos_xy_jitter, dr.init_yaw_jitter, dr.init_joint_jitter, dr.init_vel_jitter,
                    dr.push_max_vel_xy, float(self._curriculum_level), 0.0,
                    dr.obs_lin_vel_noise, dr.obs_ang_vel_noise, dr.obs_gravity_noise,
                    dr.obs_dof_pos_noise, dr.obs_dof_vel_noise,
                ],
                device=self.device,
                dtype=torch.float32,
            )
        )

    def set_curriculum_level(self, level: float) -> None:
        """Scale DR / push / jitter difficulty smoothly in ``[0, 1]`` in-place (CUDAGraph safe)."""
        self._curriculum_level = max(0.0, min(1.0, float(level)))
        self._dr_params_t[13].fill_(self._curriculum_level)

    def set_commands(self, vx: float, vy: float = 0.0, wz: float = 0.0) -> None:
        """Overwrite all envs' velocity commands in-place (for deterministic evaluation)."""
        self.commands_buf[:, 0].fill_(float(vx))
        self.commands_buf[:, 1].fill_(float(vy))
        self.commands_buf[:, 2].fill_(float(wz))
        self.obs_buf[:, 9].fill_(float(vx) * 2.0)
        self.obs_buf[:, 10].fill_(float(vy) * 2.0)
        self.obs_buf[:, 11].fill_(float(wz) * 0.25)
        self.critic_obs_buf[:, 9].fill_(float(vx) * 2.0)
        self.critic_obs_buf[:, 10].fill_(float(vy) * 2.0)
        self.critic_obs_buf[:, 11].fill_(float(wz) * 0.25)

    def symmetry_spec(self) -> SymmetrySpec:
        """Return exact Go2 Z2 bilateral mirror symmetry tables (48D + optional height scan + 16D priv)."""
        # Extra 16D privileged layout:
        # [0..3] foot_c (swap FL<->FR, RL<->RR), [4..7] foot_air, [8..11] foot_fmag,
        # [12] z_rel, [13] mass_sc, [14] mu_sc, [15] kp_sc
        extra_perm = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 12, 13, 14, 15]
        extra_sign = [1.0] * 16
        return build_go2_symmetry_spec(
            obs_dim=self.obs_dim,
            critic_obs_dim=self.critic_obs_dim,
            height_scan_shape=self.height_scan_shape,
            leg_swap=(1, 0, 3, 2),
            hip_mirror_sign=-1.0,
            thigh_mirror_sign=1.0,
            calf_mirror_sign=1.0,
            extra_critic_perm=extra_perm,
            extra_critic_sign=extra_sign,
            device=self.device,
        )

    def _update_height_scan(self) -> None:
        if self.height_scanner is None or self.height_scan_dim <= 0:
            return
        res = self.height_scanner.sense(self.base_pose_buf)
        scan_flat = (res.relative_heights.reshape(self.num_envs, self.height_scan_dim) + 0.35).clamp(-1.0, 1.0)
        self.obs_buf[:, self.proprio_dim : self.obs_dim].copy_(scan_flat)
        self.critic_obs_buf[:, self.proprio_dim : self.obs_dim].copy_(scan_flat)

    def reset(self, *, randomize_pose: bool | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Reset all environments in-place on GPU with zero CPU-GPU sync."""
        rand_p = self.randomize_pose if randomize_pose is None else bool(randomize_pose)
        B = self.num_envs
        S = self.solver.soa_stride
        args = [
            ctypes.c_int(B),
            ctypes.c_int(S),
            ctypes.c_int(self.obs_dim),
            ctypes.c_int(self.critic_obs_dim),
            ctypes.c_int(self.obs_dim),
            ctypes.c_int(self._terrain_code),
            ctypes.c_int(1 if rand_p else 0),
            ctypes.c_int(1 if self.enable_dr else 0),
            ctypes.c_int(1 if self.obs_noise else 0),
            ctypes.c_int(self._cmd_resample_steps),
            ctypes.c_int(self._push_interval_steps),
            _ptr(self.q_default),
            _ptr(self._terrain_params),
            _ptr(self._cmd_ranges_t),
            _ptr(self._dr_params_t),
            _ptr(self._rng_state),
            _ptr(self.solver.st_q_soa),
            _ptr(self.solver.st_qd_soa),
            _ptr(self.solver.st_q_tgt_soa),
            _ptr(self.solver.st_x_soa),
            _ptr(self.solver.st_v_soa),
            _ptr(self.solver.st_dr_mass_scale),
            _ptr(self.solver.st_dr_mu_scale),
            _ptr(self.solver.st_dr_kp_scale),
            _ptr(self.solver.st_dr_kd_scale),
            _ptr(self.solver._failed_mask_u8),
            _ptr(self.last_action_buf),
            _ptr(self.prev_action_buf),
            _ptr(self.commands_buf),
            _ptr(self.air_time_buf),
            _ptr(self.contact_time_buf),
            _ptr(self.episode_len_buf),
            _ptr(self._cmd_timer_buf),
            _ptr(self._push_timer_buf),
            _ptr(self.base_pose_buf),
            _ptr(self.obs_buf),
            _ptr(self.critic_obs_buf),
            _ptr(self.rew_buf),
            _ptr(self._term_u8),
            _ptr(self._trunc_u8),
        ]
        self._rl_mod.launch('go2_reset_all_kernel', (self._blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)
        self.solver._failed_any_u8.zero_()
        self.solver.sync_fk()
        self._update_height_scan()
        return self.obs_buf, self.critic_obs_buf

    def launch_post_step(self, *, randomize_pose: bool | None = None) -> None:
        """Launch the single fused post-step/obs/reward/term/selective-reset NVRTC kernel."""
        rand_p = self.randomize_pose if randomize_pose is None else bool(randomize_pose)
        B = self.num_envs
        S = self.solver.soa_stride
        args = [
            ctypes.c_int(B),
            ctypes.c_int(S),
            ctypes.c_int(self.obs_dim),
            ctypes.c_int(self.critic_obs_dim),
            ctypes.c_int(self.obs_dim),
            ctypes.c_float(self.step_dt),
            ctypes.c_int(self.max_episode_len),
            ctypes.c_float(self.cos_max_tilt),
            ctypes.c_float(self.min_base_height),
            ctypes.c_int(self._terrain_code),
            ctypes.c_int(1 if rand_p else 0),
            ctypes.c_int(1 if self.enable_dr else 0),
            ctypes.c_int(1 if self.enable_pushes else 0),
            ctypes.c_int(1 if self.obs_noise else 0),
            ctypes.c_int(self._cmd_resample_steps),
            ctypes.c_int(self._push_interval_steps),
            _ptr(self.q_default),
            _ptr(self._q_soft_min),
            _ptr(self._q_soft_max),
            _ptr(self._terrain_params),
            _ptr(self._cmd_ranges_t),
            _ptr(self._rw_params_t),
            _ptr(self._dr_params_t),
            _ptr(self._rng_state),
            _ptr(self.solver.st_q_soa),
            _ptr(self.solver.st_qd_soa),
            _ptr(self.solver.st_q_tgt_soa),
            _ptr(self.solver.st_x_soa),
            _ptr(self.solver.st_v_soa),
            _ptr(self.solver.st_joint_torque_soa),
            _ptr(self.solver.st_foot_f_soa),
            _ptr(self.solver.st_body_f_soa),
            _ptr(self.solver.st_dr_mass_scale),
            _ptr(self.solver.st_dr_mu_scale),
            _ptr(self.solver.st_dr_kp_scale),
            _ptr(self.solver.st_dr_kd_scale),
            _ptr(self.solver._failed_mask_u8),
            _ptr(self.last_action_buf),
            _ptr(self.prev_action_buf),
            _ptr(self.commands_buf),
            _ptr(self.air_time_buf),
            _ptr(self.contact_time_buf),
            _ptr(self.episode_len_buf),
            _ptr(self._cmd_timer_buf),
            _ptr(self._push_timer_buf),
            _ptr(self.base_pose_buf),
            _ptr(self.obs_buf),
            _ptr(self.critic_obs_buf),
            _ptr(self.rew_buf),
            _ptr(self._term_u8),
            _ptr(self._trunc_u8),
        ]
        self._rl_mod.launch('go2_post_step_kernel', (self._blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)
        self._update_height_scan()

    def step_inplace(self, actions: torch.Tensor) -> None:
        """Advance all ``num_envs`` by 1 policy step (``decimation`` physics substeps), zero CPU sync.

        Updates ``obs_buf``, ``critic_obs_buf``, ``rew_buf``, ``term_buf``, and ``trunc_buf`` in-place.
        """
        act_c = actions if (actions.is_contiguous() and actions.dtype == torch.float32) else actions.float().contiguous()
        B = self.num_envs
        S = self.solver.soa_stride
        args_act = [
            ctypes.c_int(B),
            ctypes.c_int(S),
            ctypes.c_float(self.action_scale),
            ctypes.c_float(self.clip_actions),
            _ptr(self.q_default),
            _ptr(act_c),
            _ptr(self.last_action_buf),
            _ptr(self.prev_action_buf),
            _ptr(self.solver.st_q_tgt_soa),
        ]
        self._rl_mod.launch('go2_apply_actions_kernel', (self._blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args_act)
        self.solver.step(targets=None, steps=self.decimation)
        self.launch_post_step()

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Standard step API returning ``(obs, critic_obs, reward, terminated, truncated)`` views."""
        self.step_inplace(actions)
        return self.obs_buf, self.critic_obs_buf, self.rew_buf, self.term_buf, self.trunc_buf
