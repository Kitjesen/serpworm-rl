"""JIT loader for the lossless FP64 fused CUDA physics extension (V3).

Prefers ``nvcc`` + PyTorch C++ extension when available, and automatically falls back
to zero-``nvcc`` NVRTC + ``nvcuda`` native CUBIN compilation so Windows/Linux GPUs work
without Visual Studio Build Tools or ``CUDA_HOME``.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import torch

__all__ = ['is_available', 'get_extension']

_EXTENSION = None
_LOAD_ERROR: Exception | None = None
_NVRTC_EXT: dict[tuple[int, int], '_NvrtcFusedExtension'] = {}


def _check_cuda_tensor(name: str, t: torch.Tensor, exp_dtype: torch.dtype, dev: torch.device) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f'{name} expected torch.Tensor, got {type(t).__name__}')
    if not t.is_cuda or t.device != dev:
        raise RuntimeError(f'{name} must be on CUDA device {dev}, got {t.device}')
    if t.dtype != exp_dtype:
        raise TypeError(f'{name} expected dtype {exp_dtype}, got {t.dtype}')
    if not t.is_contiguous():
        raise RuntimeError(f'{name} must be contiguous')

_SEG_WRAPPER_SUFFIX = """
extern "C" __global__ __launch_bounds__(SEG_THREADS, 4)
void segment_solve_kernel_v3_e16(
    int B, int count, int S, int E_rt, int D, double h,
    int implicit_contact,
    double* __restrict__ x,
    double* __restrict__ v,
    const double* __restrict__ plate_ext,
    const double* __restrict__ plate_K_contact,
    const double* __restrict__ mass_scale,
    const int32_t* __restrict__ strip_nodes,
    const double* __restrict__ lengths,
    const double* __restrict__ transforms,
    const double* __restrict__ rest_local,
    const double* __restrict__ K_pack,
    const double* __restrict__ M_pack,
    const double* __restrict__ A_pack,
    const double* __restrict__ plate_inertia,
    double* __restrict__ strip_buf,
    bool* __restrict__ failed,
    double rayleigh_alpha,
    const double* __restrict__ plate_masses,
    const double* __restrict__ rayleigh_beta,
    int ground_contact,
    int strip_node_contact,
    const double* __restrict__ ground_geom,
    const double* __restrict__ pipe_cfg,
    double* __restrict__ last_strip_wall_force,
    double* __restrict__ last_strip_min_z,
    double gravity_z,
    const double* __restrict__ obs_field
) {
    segment_solve_kernel_v3_impl<16>(
        B, count, S, E_rt, D, h, implicit_contact, x, v, plate_ext, plate_K_contact,
        mass_scale, strip_nodes, lengths, transforms, rest_local, K_pack, M_pack, A_pack,
        plate_inertia, strip_buf, failed, rayleigh_alpha, plate_masses, rayleigh_beta,
        ground_contact, strip_node_contact, ground_geom, pipe_cfg,
        last_strip_wall_force, last_strip_min_z, gravity_z, obs_field
    );
}

extern "C" __global__ __launch_bounds__(SEG_THREADS, 4)
void segment_solve_kernel_v3_e8(
    int B, int count, int S, int E_rt, int D, double h,
    int implicit_contact,
    double* __restrict__ x,
    double* __restrict__ v,
    const double* __restrict__ plate_ext,
    const double* __restrict__ plate_K_contact,
    const double* __restrict__ mass_scale,
    const int32_t* __restrict__ strip_nodes,
    const double* __restrict__ lengths,
    const double* __restrict__ transforms,
    const double* __restrict__ rest_local,
    const double* __restrict__ K_pack,
    const double* __restrict__ M_pack,
    const double* __restrict__ A_pack,
    const double* __restrict__ plate_inertia,
    double* __restrict__ strip_buf,
    bool* __restrict__ failed,
    double rayleigh_alpha,
    const double* __restrict__ plate_masses,
    const double* __restrict__ rayleigh_beta,
    int ground_contact,
    int strip_node_contact,
    const double* __restrict__ ground_geom,
    const double* __restrict__ pipe_cfg,
    double* __restrict__ last_strip_wall_force,
    double* __restrict__ last_strip_min_z,
    double gravity_z,
    const double* __restrict__ obs_field
) {
    segment_solve_kernel_v3_impl<8>(
        B, count, S, E_rt, D, h, implicit_contact, x, v, plate_ext, plate_K_contact,
        mass_scale, strip_nodes, lengths, transforms, rest_local, K_pack, M_pack, A_pack,
        plate_inertia, strip_buf, failed, rayleigh_alpha, plate_masses, rayleigh_beta,
        ground_contact, strip_node_contact, ground_geom, pipe_cfg,
        last_strip_wall_force, last_strip_min_z, gravity_z, obs_field
    );
}

extern "C" __global__ __launch_bounds__(SEG_THREADS, 4)
void segment_solve_kernel_v3_e0(
    int B, int count, int S, int E_rt, int D, double h,
    int implicit_contact,
    double* __restrict__ x,
    double* __restrict__ v,
    const double* __restrict__ plate_ext,
    const double* __restrict__ plate_K_contact,
    const double* __restrict__ mass_scale,
    const int32_t* __restrict__ strip_nodes,
    const double* __restrict__ lengths,
    const double* __restrict__ transforms,
    const double* __restrict__ rest_local,
    const double* __restrict__ K_pack,
    const double* __restrict__ M_pack,
    const double* __restrict__ A_pack,
    const double* __restrict__ plate_inertia,
    double* __restrict__ strip_buf,
    bool* __restrict__ failed,
    double rayleigh_alpha,
    const double* __restrict__ plate_masses,
    const double* __restrict__ rayleigh_beta,
    int ground_contact,
    int strip_node_contact,
    const double* __restrict__ ground_geom,
    const double* __restrict__ pipe_cfg,
    double* __restrict__ last_strip_wall_force,
    double* __restrict__ last_strip_min_z,
    double gravity_z,
    const double* __restrict__ obs_field
) {
    segment_solve_kernel_v3_impl<0>(
        B, count, S, E_rt, D, h, implicit_contact, x, v, plate_ext, plate_K_contact,
        mass_scale, strip_nodes, lengths, transforms, rest_local, K_pack, M_pack, A_pack,
        plate_inertia, strip_buf, failed, rayleigh_alpha, plate_masses, rayleigh_beta,
        ground_contact, strip_node_contact, ground_geom, pipe_cfg,
        last_strip_wall_force, last_strip_min_z, gravity_z, obs_field
    );
}
"""


def _extract_fused_physics_nvrtc_source() -> str:
    from serpworm.physics.rom_nvrtc import _NVRTC_PREAMBLE

    cu_path = Path(__file__).resolve().parent / 'csrc' / 'fused_physics.cu'
    text = cu_path.read_text(encoding='utf-8')
    s_tag = '// === FUSED_NVRTC_START ==='
    e_tag = '// === FUSED_NVRTC_END ==='
    s_idx = text.find(s_tag)
    e_idx = text.find(e_tag)
    if s_idx >= 0 and e_idx > s_idx:
        s_line_end = text.find('\n', s_idx)
        body = text[s_line_end + 1 : e_idx].strip('\r\n')
        return _NVRTC_PREAMBLE + '\n' + body + '\n'

    lines = text.splitlines()
    start_idx = 0
    end_idx = len(lines)
    for i, line in enumerate(lines):
        if line.strip() == 'namespace {':
            start_idx = i + 1
            break
    for i in range(len(lines) - 1, start_idx, -1):
        if lines[i].strip().startswith('}  // namespace'):
            end_idx = i
            break
    body = '\n'.join(lines[start_idx:end_idx])
    old_ext = '__global__ void external_kernel_v3('
    if old_ext not in body:
        raise RuntimeError('Could not locate external_kernel_v3 in fused_physics.cu')
    body = body.replace(old_ext, 'extern "C" __global__ void external_kernel_v3(', 1)

    old_seg = (
        'template <int E_FIXED>\n'
        '__global__ __launch_bounds__(SEG_THREADS, 4)\n'
        'void segment_solve_kernel_v3('
    )
    if old_seg not in body:
        raise RuntimeError('Could not locate segment_solve_kernel_v3 template in fused_physics.cu')
    body = body.replace(
        old_seg,
        'template <int E_FIXED>\n__device__ __forceinline__ void segment_solve_kernel_v3_impl(',
        1,
    )
    return _NVRTC_PREAMBLE + '\n' + body + '\n' + _SEG_WRAPPER_SUFFIX


class _NvrtcFusedExtension:
    """Drop-in mirror of `fused_physics.cu` backed by lossless FP64 NVRTC `cuLaunchKernel`."""

    ENVS_PER_EXT_BLK = 8
    SEG_THREADS = 64

    def __init__(self, device: int | torch.device | None = None) -> None:
        from serpworm.physics.rom_nvrtc import NvrtcModule

        src = _extract_fused_physics_nvrtc_source()
        # NEVER pass --use_fast_math for lossless IEEE-754 FP64 mechanics parity!
        self._mod = NvrtcModule.get_cached(
            src,
            'serpworm_fused_v3_nvrtc',
            extra_opts=('--std=c++17',),
            device=device,
        )
        for kname in (
            'external_kernel_v3',
            'segment_solve_kernel_v3_e16',
            'segment_solve_kernel_v3_e8',
            'segment_solve_kernel_v3_e0',
            'sync_failed_bool_to_u32_kernel',
            'sync_failed_u32_to_bool_kernel',
        ):
            self._mod.func(kname)
        self._failed_u32 = torch.zeros(
            (1,), device=f'cuda:{self._mod.device_index}', dtype=torch.int32
        )

    def advance_steps(
        self,
        steps: int, count: int, dt: float, ground_contact: bool, stop_gap: float,
        crank_mode: bool, horn_r: float, guide_d: float, slack_m: float, k_ten: float, c_ten: float,
        x: torch.Tensor,
        v: torch.Tensor,
        servo: torch.Tensor,
        target: torch.Tensor,
        yaw_tgt: torch.Tensor,
        spin: torch.Tensor,
        angle: torch.Tensor,
        memory: torch.Tensor,
        tension: torch.Tensor,
        support: torch.Tensor,
        last_slip: torch.Tensor,
        last_yaw_torque: torch.Tensor,
        last_yaw_cap: torch.Tensor,
        failed: torch.Tensor,
        wheel_mu: torch.Tensor,
        mass_scale: torch.Tensor,
        yaw_kp: torch.Tensor,
        yaw_kd: torch.Tensor,
        yaw_torque_limit: torch.Tensor,
        yaw_speed_limit: torch.Tensor,
        servo_torque_limit: torch.Tensor,
        servo_speed_limit: torch.Tensor,
        strip_nodes: torch.Tensor,
        lengths: torch.Tensor,
        transforms: torch.Tensor,
        rest_local: torch.Tensor,
        K_pack: torch.Tensor,
        M_pack: torch.Tensor,
        A_pack: torch.Tensor,
        mounts: torch.Tensor,
        anchors: torch.Tensor,
        guides: torch.Tensor,
        conn_arm: torch.Tensor,
        plate_inertia: torch.Tensor,
        plate_ext: torch.Tensor,
        strip_buf: torch.Tensor,
        contact_model_id: int,
        implicit_contact: bool,
        ground_kn: float,
        ground_cn: float,
        ground_hc_k: float,
        ground_hc_alpha: float,
        ground_soil_exp: float,
        ground_soil_unload_ratio: float,
        ground_rut_relax_m: float,
        ground_rut_lat_k: float,
        wheel_mu_lat_ratio: float,
        wheel_rolling: float,
        wheel_patch_radius: float,
        wheel_pivot_mu: float,
        ratchet_backlash: float,
        ratchet_play: torch.Tensor,
        soil_sinkage: torch.Tensor,
        plate_K_contact: torch.Tensor,
        env_terrain: torch.Tensor,
        wall_cfg: torch.Tensor,
        last_wall_force: torch.Tensor,
        rayleigh_alpha: float,
        env_dynamics: torch.Tensor,
        plate_masses: torch.Tensor,
        rayleigh_beta: torch.Tensor,
        ground_geom: torch.Tensor,
        pipe_cfg: torch.Tensor,
        strip_node_contact: bool,
        last_strip_wall_force: torch.Tensor,
        last_strip_min_z: torch.Tensor,
        wheel_mass_kg: float,
        gravity_z: float = -9.81,
        plate_terrain: torch.Tensor | None = None,
        use_plate_terrain: torch.Tensor | None = None,
        obs_field: torch.Tensor | None = None,
        tendon_rest_base: float = 0.101,
        wheel_radius: float = 0.018,
        servo_min_rad: float = 0.0,
        servo_max_rad: float = 3.14159265358979323846,
        yaw_hard_limit_rad: float = 0.0,
        per_plate_inertia: bool = False,
        caster_radius: float = -1.0,
        has_wheel: torch.Tensor | None = None,
        servo_neutral_rad: float = 0.0,
        strip_arc_lengths: torch.Tensor | None = None,
        plate_com_offsets: torch.Tensor | None = None,
    ) -> None:
        from serpworm.physics.rom_nvrtc import _ptr_val

        cnt = int(count)
        if not (1 <= cnt <= 10):
            raise ValueError(f'count={cnt} outside NVRTC kernel MAX_P limit [1, 10]')
        if int(steps) <= 0:
            return
        if not isinstance(x, torch.Tensor) or not x.is_cuda:
            raise RuntimeError(f'x must be a CUDA tensor, got {getattr(x, "device", type(x))}')
        dev = x.device
        mod_dev = getattr(self._mod, 'device_index', dev.index)
        if dev.index != mod_dev:
            raise RuntimeError(f'NVRTC module compiled for cuda:{mod_dev}, got {dev}')

        if plate_terrain is None or use_plate_terrain is None:
            raise ValueError('plate_terrain and use_plate_terrain tensors are required')
        if obs_field is None:
            cache = getattr(self, '_zero_obs_cache', None)
            if cache is None:
                cache = {}
                self._zero_obs_cache = cache
            key_z = (dev, int(x.size(0)))
            obs_field = cache.get(key_z)
            if obs_field is None:
                obs_field = torch.zeros((int(x.size(0)), 16), device=dev, dtype=torch.float64)
                cache[key_z] = obs_field
        if failed.dtype not in (torch.bool, torch.int32):
            raise TypeError(f'failed expected dtype bool or int32, got {failed.dtype}')
        if failed.numel() < 1:
            raise ValueError('failed must have numel >= 1')
        for name, tensor, exp_dtype in (
            ('x', x, torch.float64),
            ('v', v, torch.float64),
            ('servo', servo, torch.float64),
            ('target', target, torch.float64),
            ('yaw_tgt', yaw_tgt, torch.float64),
            ('spin', spin, torch.float64),
            ('angle', angle, torch.float64),
            ('memory', memory, torch.float64),
            ('tension', tension, torch.float64),
            ('support', support, torch.float64),
            ('last_slip', last_slip, torch.float64),
            ('last_yaw_torque', last_yaw_torque, torch.float64),
            ('last_yaw_cap', last_yaw_cap, torch.float64),
            ('failed', failed, failed.dtype),
            ('wheel_mu', wheel_mu, torch.float64),
            ('mass_scale', mass_scale, torch.float64),
            ('yaw_kp', yaw_kp, torch.float64),
            ('yaw_kd', yaw_kd, torch.float64),
            ('yaw_torque_limit', yaw_torque_limit, torch.float64),
            ('yaw_speed_limit', yaw_speed_limit, torch.float64),
            ('servo_torque_limit', servo_torque_limit, torch.float64),
            ('servo_speed_limit', servo_speed_limit, torch.float64),
            ('strip_nodes', strip_nodes, torch.int32),
            ('lengths', lengths, torch.float64),
            ('transforms', transforms, torch.float64),
            ('rest_local', rest_local, torch.float64),
            ('K_pack', K_pack, torch.float64),
            ('M_pack', M_pack, torch.float64),
            ('A_pack', A_pack, torch.float64),
            ('mounts', mounts, torch.float64),
            ('anchors', anchors, torch.float64),
            ('guides', guides, torch.float64),
            ('conn_arm', conn_arm, torch.float64),
            ('plate_inertia', plate_inertia, torch.float64),
            ('plate_ext', plate_ext, torch.float64),
            ('strip_buf', strip_buf, torch.float64),
            ('ratchet_play', ratchet_play, torch.float64),
            ('soil_sinkage', soil_sinkage, torch.float64),
            ('plate_K_contact', plate_K_contact, torch.float64),
            ('env_terrain', env_terrain, torch.float64),
            ('wall_cfg', wall_cfg, torch.float64),
            ('last_wall_force', last_wall_force, torch.float64),
            ('env_dynamics', env_dynamics, torch.float64),
            ('plate_masses', plate_masses, torch.float64),
            ('rayleigh_beta', rayleigh_beta, torch.float64),
            ('ground_geom', ground_geom, torch.float64),
            ('pipe_cfg', pipe_cfg, torch.float64),
            ('last_strip_wall_force', last_strip_wall_force, torch.float64),
            ('last_strip_min_z', last_strip_min_z, torch.float64),
            ('plate_terrain', plate_terrain, torch.float64),
            ('use_plate_terrain', use_plate_terrain, torch.bool),
            ('obs_field', obs_field, torch.float64),
        ):
            _check_cuda_tensor(name, tensor, exp_dtype, dev)

        B = int(x.size(0))
        D = int(x.size(1))
        S = int(strip_nodes.size(0))
        E = int(strip_nodes.size(1)) - 1
        P = 2 * cnt
        auto_ppi = (plate_inertia.ndim == 2 and int(plate_inertia.size(0)) == P and int(plate_inertia.size(1)) == 3)
        ppi_i = 1 if (per_plate_inertia or auto_ppi) else 0
        min_pi = 3 * P if ppi_i else 3
        if int(plate_inertia.numel()) < min_pi:
            raise ValueError(f'plate_inertia too small: expected at least {min_pi} doubles, got {plate_inertia.numel()}')
        if has_wheel is not None:
            _check_cuda_tensor('has_wheel', has_wheel, torch.int32, dev)
            if int(has_wheel.numel()) < P:
                raise ValueError(f'has_wheel too small: expected >= {P}, got {has_wheel.numel()}')
        if strip_arc_lengths is not None:
            _check_cuda_tensor('strip_arc_lengths', strip_arc_lengths, torch.float64, dev)
            if int(strip_arc_lengths.numel()) < S:
                raise ValueError(f'strip_arc_lengths too small: expected >= {S}, got {strip_arc_lengths.numel()}')
        if plate_com_offsets is not None:
            _check_cuda_tensor('plate_com_offsets', plate_com_offsets, torch.float64, dev)
            if int(plate_com_offsets.numel()) < 3 * P:
                raise ValueError(f'plate_com_offsets too small: expected >= {3 * P}, got {plate_com_offsets.numel()}')

        eff_caster_r = float(caster_radius) if float(caster_radius) > 0.0 else float(wheel_radius)
        failed_is_bool = (failed.dtype == torch.bool)
        failed_u32 = self._failed_u32 if failed_is_bool else failed
        total_strips = B * S
        cm_id = int(contact_model_id)
        imp_c = 1 if implicit_contact else 0
        gc_i = 1 if ground_contact else 0
        snc_i = 1 if strip_node_contact else 0

        ext_blocks = (B + self.ENVS_PER_EXT_BLK - 1) // self.ENVS_PER_EXT_BLK
        ext_block = (P, self.ENVS_PER_EXT_BLK, 1)
        seg_blocks = (total_strips + self.SEG_THREADS - 1) // self.SEG_THREADS
        seg_block = (self.SEG_THREADS, 1, 1)

        seg_kname = (
            'segment_solve_kernel_v3_e16'
            if E == 16
            else ('segment_solve_kernel_v3_e8' if E == 8 else 'segment_solve_kernel_v3_e0')
        )

        ext_args = [
            ctypes.c_int(B), ctypes.c_int(cnt), ctypes.c_int(D), ctypes.c_double(float(dt)),
            ctypes.c_int(gc_i), ctypes.c_double(float(stop_gap)),
            ctypes.c_int(1 if crank_mode else 0),
            ctypes.c_double(float(horn_r)), ctypes.c_double(float(guide_d)),
            ctypes.c_double(float(slack_m)), ctypes.c_double(float(k_ten)), ctypes.c_double(float(c_ten)),
            _ptr_val(x), _ptr_val(v), _ptr_val(servo), _ptr_val(target), _ptr_val(yaw_tgt),
            _ptr_val(spin), _ptr_val(angle), _ptr_val(memory), _ptr_val(tension), _ptr_val(support),
            _ptr_val(last_slip), _ptr_val(last_yaw_torque), _ptr_val(last_yaw_cap), _ptr_val(plate_ext),
            _ptr_val(wheel_mu), _ptr_val(yaw_kp), _ptr_val(yaw_kd),
            _ptr_val(yaw_torque_limit), _ptr_val(yaw_speed_limit),
            _ptr_val(servo_torque_limit), _ptr_val(servo_speed_limit),
            _ptr_val(mounts), _ptr_val(anchors), _ptr_val(guides), _ptr_val(conn_arm),
            ctypes.c_int(cm_id), ctypes.c_int(imp_c),
            ctypes.c_double(float(ground_kn)), ctypes.c_double(float(ground_cn)),
            ctypes.c_double(float(ground_hc_k)), ctypes.c_double(float(ground_hc_alpha)),
            ctypes.c_double(float(ground_soil_exp)), ctypes.c_double(float(ground_soil_unload_ratio)),
            ctypes.c_double(float(ground_rut_relax_m)), ctypes.c_double(float(ground_rut_lat_k)),
            ctypes.c_double(float(wheel_mu_lat_ratio)), ctypes.c_double(float(wheel_rolling)),
            ctypes.c_double(float(wheel_patch_radius)), ctypes.c_double(float(wheel_pivot_mu)),
            ctypes.c_double(float(ratchet_backlash)),
            _ptr_val(ratchet_play), _ptr_val(soil_sinkage), _ptr_val(plate_K_contact),
            _ptr_val(env_terrain), _ptr_val(wall_cfg), _ptr_val(last_wall_force),
            _ptr_val(env_dynamics), _ptr_val(ground_geom), _ptr_val(pipe_cfg),
            ctypes.c_double(float(wheel_mass_kg)),
            _ptr_val(plate_terrain), _ptr_val(use_plate_terrain), _ptr_val(obs_field),
            ctypes.c_double(float(tendon_rest_base)),
            ctypes.c_double(float(wheel_radius)),
            ctypes.c_double(float(servo_min_rad)),
            ctypes.c_double(float(servo_max_rad)),
            ctypes.c_double(float(yaw_hard_limit_rad)),
            ctypes.c_double(eff_caster_r),
            _ptr_val(has_wheel),
            ctypes.c_double(float(servo_neutral_rad)),
        ]
        seg_args = [
            ctypes.c_int(B), ctypes.c_int(cnt), ctypes.c_int(S), ctypes.c_int(E), ctypes.c_int(D),
            ctypes.c_double(float(dt)), ctypes.c_int(imp_c),
            _ptr_val(x), _ptr_val(v), _ptr_val(plate_ext), _ptr_val(plate_K_contact),
            _ptr_val(mass_scale), _ptr_val(strip_nodes), _ptr_val(lengths),
            _ptr_val(transforms), _ptr_val(rest_local), _ptr_val(K_pack), _ptr_val(M_pack), _ptr_val(A_pack),
            _ptr_val(plate_inertia), _ptr_val(strip_buf), _ptr_val(failed_u32),
            ctypes.c_double(float(rayleigh_alpha)), _ptr_val(plate_masses), _ptr_val(rayleigh_beta),
            ctypes.c_int(gc_i), ctypes.c_int(snc_i),
            _ptr_val(ground_geom), _ptr_val(pipe_cfg),
            _ptr_val(last_strip_wall_force), _ptr_val(last_strip_min_z),
            ctypes.c_double(float(gravity_z)), _ptr_val(obs_field),
            ctypes.c_int(ppi_i),
            _ptr_val(strip_arc_lengths),
            _ptr_val(plate_com_offsets),
        ]
        if len(ext_args) != 73 or len(seg_args) != 36:
            raise RuntimeError(f'ABI mismatch: expected 73/36 args, got {len(ext_args)}/{len(seg_args)}')

        with torch.cuda.device(dev):
            if failed_is_bool:
                self._mod.launch(
                    'sync_failed_bool_to_u32_kernel', (1, 1, 1), (1, 1, 1),
                    [_ptr_val(failed), _ptr_val(failed_u32)],
                )
            for _ in range(int(steps)):
                self._mod.launch('external_kernel_v3', (ext_blocks, 1, 1), ext_block, ext_args)
                self._mod.launch(seg_kname, (seg_blocks, 1, 1), seg_block, seg_args)
            if failed_is_bool:
                self._mod.launch(
                    'sync_failed_u32_to_bool_kernel', (1, 1, 1), (1, 1, 1),
                    [_ptr_val(failed_u32), _ptr_val(failed)],
                )


def _get_nvrtc_fused_extension(device: int | torch.device | None = None) -> _NvrtcFusedExtension:
    from serpworm.physics.rom_nvrtc import _current_ctx_id, _load_nvrtc_and_driver, _resolve_device_index

    torch.cuda.init()
    dev_idx = _resolve_device_index(device)
    with torch.cuda.device(dev_idx):
        _ = torch.empty(1, device=f'cuda:{dev_idx}')
        _, cuda_dll = _load_nvrtc_and_driver()
        key = (dev_idx, _current_ctx_id(cuda_dll))
        ext = _NVRTC_EXT.get(key)
        if ext is None:
            ext = _NvrtcFusedExtension(device=dev_idx)
            _NVRTC_EXT[key] = ext
        return ext


def is_available() -> bool:
    if not torch.cuda.is_available():
        return False
    if shutil.which('nvcc') is not None or bool(os.environ.get('CUDA_HOME')):
        return True
    from serpworm.physics.rom_nvrtc import is_nvrtc_available
    return is_nvrtc_available()


def get_extension():
    """Compile once per kernel source + active GPU arch hash and cache in build directory.

    Uses ``nvcc`` + PyTorch C++ extension when available, and automatically falls back to
    zero-``nvcc`` NVRTC (``nvrtc64_*.dll`` + ``nvcuda.dll``) native CUBIN compilation otherwise.
    """
    global _EXTENSION, _LOAD_ERROR
    if _EXTENSION is not None:
        if isinstance(_EXTENSION, _NvrtcFusedExtension):
            return _get_nvrtc_fused_extension()
        return _EXTENSION
    if _LOAD_ERROR is not None:
        raise RuntimeError(f'Fused CUDA physics extension unavailable: {_LOAD_ERROR}') from _LOAD_ERROR

    has_nvcc = shutil.which('nvcc') is not None or bool(os.environ.get('CUDA_HOME'))
    if not has_nvcc:
        try:
            _EXTENSION = _get_nvrtc_fused_extension()
            return _EXTENSION
        except Exception as exc:
            _LOAD_ERROR = exc
            raise RuntimeError(f'Failed to compile fused CUDA physics via NVRTC: {exc}') from exc

    try:
        from torch.utils.cpp_extension import load
        if not os.environ.get('TORCH_CUDA_ARCH_LIST') and torch.cuda.is_available():
            maj, min_ = torch.cuda.get_device_capability()
            os.environ['TORCH_CUDA_ARCH_LIST'] = f'{maj}.{min_}'
        src = Path(__file__).resolve().parent / 'csrc' / 'fused_physics.cu'
        arch_tag = os.environ.get('TORCH_CUDA_ARCH_LIST', '')
        hasher = hashlib.sha256(src.read_bytes())
        hasher.update(arch_tag.encode('utf-8'))
        digest = hasher.hexdigest()[:10]
        name = f'serpworm_fused_{digest}'
        build_dir = Path(os.environ.get('SERPWORM_CUDA_CACHE', Path.home() / '.cache' / 'serpworm_cuda')) / name
        build_dir.mkdir(parents=True, exist_ok=True)
        _EXTENSION = load(
            name=name,
            sources=[str(src)],
            build_directory=str(build_dir),
            extra_cuda_cflags=['-O3'],
            verbose=False,
        )
        return _EXTENSION
    except Exception as exc:
        try:
            _EXTENSION = _get_nvrtc_fused_extension()
            return _EXTENSION
        except Exception as nvrtc_exc:
            _LOAD_ERROR = RuntimeError(f'nvcc={exc}; nvrtc={nvrtc_exc}')
            raise RuntimeError(
                f'Failed to build fused CUDA physics extension (nvcc={exc}; nvrtc={nvrtc_exc})'
            ) from nvrtc_exc
