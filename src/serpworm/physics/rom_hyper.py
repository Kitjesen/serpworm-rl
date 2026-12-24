"""Hyper-Fused V2 1-Thread-Per-Env Persistent SoA Blackwell/Ada/Ampere CUDA ROM Core (`RomHyperCore`).

Subclasses `RomCore` with a 100% ALU-lane-utilized 1-thread-per-env SIMT NVRTC engine
(`csrc/rom_hyper_v2.cu`) featuring:
  - 32 parallel robots per warp (ZERO __syncwarp, ZERO __syncthreads, ZERO warp shuffles)
  - 100% persistent warp-coalesced Structure-of-Arrays (SoA) state & params across RL rollouts
    (ZERO per-step AoS<->SoA pack/unpack overhead!) with lazy coherence on AoS property access
  - Bank-conflict-free SMEM 12x12 Cholesky tiles (`smem_S[78][32]`)
  - 1-cycle uniform `__constant__` memory broadcast for all static ROM & topology tables
  - SoA-native fused `eval_geom_and_clearance`, zero-sync `post_step_soa`, and `selective_reset_v8_soa`
  - Drop-in compatibility with `AutonomousPhaseEnv` (`plate_solver='rom_hyper'`) and `RomCore`.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import torch

from serpworm.physics.rom_core import RomCore
from serpworm.physics.rom_nvrtc import NvrtcModule, _NVRTC_PREAMBLE, _ptr_val, is_nvrtc_available

__all__ = ['RomHyperCore', 'get_hyper_nvrtc_module', 'is_hyper_available']

_HYPER_MODS: dict[tuple[int, int, int], NvrtcModule] = {}
_LAST_CONST_TAG_BY_COUNT: dict[tuple[int, int, int], int] = {}
_NEXT_CONST_TAG: int = 0
_SNAP_FLOATS = 28
_HYPER_THREADS = 32

_STATE_TENSOR_NAMES = (
    'x', 'v', 'servo', 'target', 'yaw',
    'spin', 'angle', 'memory', 'tension', 'support',
    'last_slip', 'last_yaw_torque', 'ratchet_play', 'soil_sinkage',
    'last_wall_force', 'last_strip_wall_force', 'last_strip_min_z',
)
_PARAM_TENSOR_NAMES = (
    'wheel_mu', 'mass_scale',
    'yaw_kp', 'yaw_kd', 'yaw_torque_limit', 'yaw_speed_limit',
    'servo_torque_limit', 'servo_speed_limit',
    'env_terrain', 'env_dynamics', 'ground_geom',
    'pipe_cfg', 'wall_cfg', 'plate_masses', 'rayleigh_beta_env',
    'plate_terrain', 'use_plate_terrain', 'obs_field',
)


def _hyper_layout_sizes(count: int) -> tuple[int, int]:
    c = int(count)
    p = 2 * c
    w = 4 * c
    yaw = c - 1
    ten = 4 * c
    state_floats = 17 * p + 10 * w + 2 * yaw + ten + 2 * c
    param_floats = 9 + p + 5 + 8 + 5 + 12 + 5 + 1 + 9 * p + 16
    return state_floats, param_floats


def is_hyper_available() -> bool:
    return is_nvrtc_available()


def extract_rom_physics_splice(v1_src: str, block_name: str) -> str:
    """Extract a marker-delimited CUDA block from `rom_physics.cu`."""
    start_tag = f'// === ROM_HYPER_SPLICE_{block_name}_START ==='
    end_tag = f'// === ROM_HYPER_SPLICE_{block_name}_END ==='
    s_idx = v1_src.find(start_tag)
    if s_idx < 0:
        raise ValueError(f'Missing splice start marker {start_tag!r} in rom_physics.cu')
    s_line_end = v1_src.find('\n', s_idx)
    if s_line_end < 0:
        raise ValueError(f'Malformed splice start marker {start_tag!r} in rom_physics.cu')
    e_idx = v1_src.find(end_tag, s_line_end + 1)
    if e_idx < 0:
        raise ValueError(f'Missing splice end marker {end_tag!r} in rom_physics.cu')
    return v1_src[s_line_end + 1 : e_idx].strip('\r\n')


def _build_hyper_nvrtc_source(count: int = 5) -> str:
    c = int(count)
    csrc = Path(__file__).resolve().parent / 'csrc'
    v1_src = (csrc / 'rom_physics.cu').read_text(encoding='utf-8')
    v2_src = (csrc / 'rom_hyper_v2.cu').read_text(encoding='utf-8')

    # Single-source-of-truth device helpers spliced verbatim from rom_physics.cu via markers:
    math_and_pipe = extract_rom_physics_splice(v1_src, 'MATH')
    if 'float mounts[20][3];' not in math_and_pipe:
        raise ValueError('Could not locate float mounts[20][3]; in rom_physics.cu MATH splice')
    math_and_pipe = math_and_pipe.replace('float mounts[20][3];', 'float mounts[HYPER_W][3];', 1)
    nl_grad = extract_rom_physics_splice(v1_src, 'NLGRAD')
    geom_helpers = extract_rom_physics_splice(v1_src, 'GEOM')
    post_helpers = extract_rom_physics_splice(v1_src, 'POST')
    rng_helpers = extract_rom_physics_splice(v1_src, 'RNG')
    macros = f'#define HYPER_COUNT {c}\n#define HYPER_W {4 * c}\n'
    return (
        _NVRTC_PREAMBLE + '\n'
        + macros
        + math_and_pipe + '\n'
        + nl_grad + '\n'
        + geom_helpers + '\n'
        + post_helpers + '\n'
        + rng_helpers + '\n'
        + v2_src + '\n'
    )


def get_hyper_nvrtc_module(count: int = 5, device: int | torch.device | None = None) -> NvrtcModule:
    from serpworm.physics.rom_nvrtc import _current_ctx_id, _load_nvrtc_and_driver, _resolve_device_index

    c = int(count)
    torch.cuda.init()
    dev_idx = _resolve_device_index(device)
    with torch.cuda.device(dev_idx):
        _ = torch.empty(1, device=f'cuda:{dev_idx}')
        _, cuda_dll = _load_nvrtc_and_driver()
        ctx_id = _current_ctx_id(cuda_dll)
        key = (c, dev_idx, ctx_id)
        mod = _HYPER_MODS.get(key)
        if mod is None:
            src = _build_hyper_nvrtc_source(c)
            mod = NvrtcModule(
                src,
                f'serpworm_rom_hyper_v2_c{c}_nvrtc',
                extra_opts=('--use_fast_math', '--maxrregcount=128'),
                device=dev_idx,
            )
            core_kernels = (
                'rom_hyper_pack_aos_to_soa',
                'rom_hyper_unpack_soa_to_aos',
                'rom_hyper_unpack_params_soa_to_aos',
                'rom_hyper_advance_flat_kernel',
                'rom_hyper_advance_general_kernel',
            )
            v8_kernels = (
                'rom_hyper_policy_step_kernel',
                'rom_hyper_eval_geom_clearance_soa_kernel',
                'rom_hyper_post_step_soa_kernel',
                'rom_hyper_selective_reset_v8_soa_kernel',
            )
            for kname in (core_kernels + v8_kernels if c == 5 else core_kernels):
                mod.func(kname)
            _HYPER_MODS[key] = mod
        return mod


def _make_lazy_aos_property(name: str, is_param: bool):
    priv = f'_{name}'

    def _getter(self: RomHyperCore) -> torch.Tensor:
        if getattr(self, '_soa_valid', False):
            if is_param:
                if not getattr(self, '_aos_param_valid', True):
                    self._unpack_params_soa_to_aos()
                self._aos_param_maybe_mutated = True
                self._cached_flat_geom = None
            else:
                if not getattr(self, '_aos_state_valid', True):
                    self._unpack_soa_to_aos()
                self._aos_state_maybe_mutated = True
        return getattr(self, priv)

    def _setter(self: RomHyperCore, value: torch.Tensor) -> None:
        if getattr(self, '_soa_valid', False):
            if is_param:
                if not getattr(self, '_aos_param_valid', True):
                    self._unpack_params_soa_to_aos()
                self._aos_param_maybe_mutated = True
                self._cached_flat_geom = None
            else:
                if not getattr(self, '_aos_state_valid', True):
                    self._unpack_soa_to_aos()
                self._aos_state_maybe_mutated = True
        else:
            if is_param:
                self._aos_param_maybe_mutated = True
                self._cached_flat_geom = None
            else:
                self._aos_state_maybe_mutated = True
        setattr(self, priv, value)

    return property(_getter, _setter)


class RomHyperCore(RomCore):
    """1-Thread-Per-Env Persistent SoA Hyper-Fused V2 CUDA ROM engine (`plate_solver='rom_hyper'`)."""

    def __init__(self, *args, **kwargs):
        self._soa_valid = False
        self._aos_state_valid = True
        self._aos_param_valid = True
        self._aos_state_maybe_mutated = True
        self._aos_param_maybe_mutated = True
        self._cached_flat_geom: bool | None = None
        self._pack_count = 0
        self._unpack_count = 0

        kwargs.setdefault('_load_v1_ext', False)
        super().__init__(*args, **kwargs)
        self.plate_solver = 'rom_hyper'
        self._hyper = get_hyper_nvrtc_module(self.count, device=self.device)

        # Coalesced warp-aligned stride S = ceil(B / 32) * 32
        state_floats, param_floats = _hyper_layout_sizes(self.count)
        self._soa_stride = ((self.batch + 31) // 32) * 32
        dev = self.device
        self._st_soa = torch.zeros((state_floats, self._soa_stride), device=dev, dtype=torch.float32)
        self._pr_soa = torch.zeros((param_floats, self._soa_stride), device=dev, dtype=torch.float32)
        self._step_snap_soa = torch.zeros((_SNAP_FLOATS, self._soa_stride), device=dev, dtype=torch.float32)
        self._chol_ws = torch.zeros((90 * self.count, self._soa_stride), device=dev, dtype=torch.float32)
        self._scratch_ws = torch.zeros((6 * (self.P - 2), self._soa_stride), device=dev, dtype=torch.float32)

        self._const_tag = 0
        self._rom_consts_packed = torch.empty(0, device=dev, dtype=torch.float32)
        self.refresh_static_consts()
        self._soa_resident = False

    def refresh_static_consts(self) -> None:
        """Repack and upload static ROM + CAD mount/anchor/guide/connector tables to `__constant__ c_rom`."""
        global _NEXT_CONST_TAG
        self._rom_consts_packed = torch.cat((
            self._K0_std.reshape(-1),
            self._K0_u.reshape(-1),
            self._coef_nl.reshape(-1),
            self._bow_coef.reshape(-1),
            self._bow_q_coef.reshape(-1),
            self._t_p0.reshape(-1),
            self._t_p1.reshape(-1),
            self._q_sr.reshape(-1),
            self.mounts.reshape(-1),
            self.anchors.reshape(-1),
            self.guides.reshape(-1),
            self.connector_arm.reshape(-1),
            self.plate_inertia_diag.reshape(-1),
        )).to(device=self.device, dtype=torch.float32).contiguous()
        _NEXT_CONST_TAG += 1
        self._const_tag = _NEXT_CONST_TAG
        self._upload_consts()

    def _upload_consts(self) -> None:
        key = (self.count, int(self._hyper.device_index), int(getattr(self._hyper, 'ctx_id', 0)))
        if _LAST_CONST_TAG_BY_COUNT.get(key) != self._const_tag:
            self._hyper.copy_to_symbol_from_device('c_rom', self._rom_consts_packed)
            _LAST_CONST_TAG_BY_COUNT[key] = self._const_tag

    def _pack_aos_to_soa(self) -> None:
        B = self.batch
        blocks = (B + 255) // 256
        args = [
            ctypes.c_int(B), ctypes.c_int64(self._soa_stride),
            _ptr_val(self._st_soa), _ptr_val(self._pr_soa),
            _ptr_val(self._x), _ptr_val(self._v),
            _ptr_val(self._servo), _ptr_val(self._target), _ptr_val(self._yaw),
            _ptr_val(self._spin), _ptr_val(self._angle), _ptr_val(self._memory),
            _ptr_val(self._tension), _ptr_val(self._support),
            _ptr_val(self._ratchet_play), _ptr_val(self._soil_sinkage),
            _ptr_val(self._wheel_mu), _ptr_val(self._mass_scale),
            _ptr_val(self._yaw_kp), _ptr_val(self._yaw_kd),
            _ptr_val(self._yaw_torque_limit), _ptr_val(self._yaw_speed_limit),
            _ptr_val(self._servo_torque_limit), _ptr_val(self._servo_speed_limit),
            _ptr_val(self._env_terrain), _ptr_val(self._env_dynamics),
            _ptr_val(self._ground_geom), _ptr_val(self._pipe_cfg),
            _ptr_val(self._wall_cfg), _ptr_val(self._plate_masses),
            _ptr_val(self._rayleigh_beta_env),
            _ptr_val(self._plate_terrain), _ptr_val(self._use_plate_terrain),
            _ptr_val(self._obs_field),
        ]
        self._hyper.launch('rom_hyper_pack_aos_to_soa', (blocks, 1, 1), (256, 1, 1), args)
        self._soa_valid = True
        self._soa_resident = True
        self._aos_state_valid = True
        self._aos_param_valid = True
        self._aos_state_maybe_mutated = False
        self._aos_param_maybe_mutated = False
        self._cached_flat_geom = None
        self._pack_count += 1

    def _unpack_soa_to_aos(self) -> None:
        B = self.batch
        blocks = (B + 255) // 256
        args = [
            ctypes.c_int(B), ctypes.c_int64(self._soa_stride),
            _ptr_val(self._st_soa),
            _ptr_val(self._x), _ptr_val(self._v),
            _ptr_val(self._servo), _ptr_val(self._target), _ptr_val(self._yaw),
            _ptr_val(self._spin), _ptr_val(self._angle),
            _ptr_val(self._memory), _ptr_val(self._tension), _ptr_val(self._support),
            _ptr_val(self._last_slip), _ptr_val(self._last_yaw_torque),
            _ptr_val(self._ratchet_play), _ptr_val(self._soil_sinkage),
            _ptr_val(self._last_wall_force), _ptr_val(self._last_strip_wall_force),
            _ptr_val(self._last_strip_min_z),
        ]
        self._hyper.launch('rom_hyper_unpack_soa_to_aos', (blocks, 1, 1), (256, 1, 1), args)
        self._aos_state_valid = True
        self._unpack_count += 1

    def _unpack_params_soa_to_aos(self) -> None:
        B = self.batch
        blocks = (B + 255) // 256
        args = [
            ctypes.c_int(B), ctypes.c_int64(self._soa_stride),
            _ptr_val(self._pr_soa),
            _ptr_val(self._wheel_mu), _ptr_val(self._mass_scale),
            _ptr_val(self._yaw_kp), _ptr_val(self._yaw_kd),
            _ptr_val(self._yaw_torque_limit), _ptr_val(self._yaw_speed_limit),
            _ptr_val(self._servo_torque_limit), _ptr_val(self._servo_speed_limit),
            _ptr_val(self._env_terrain), _ptr_val(self._env_dynamics),
            _ptr_val(self._ground_geom), _ptr_val(self._pipe_cfg),
            _ptr_val(self._wall_cfg), _ptr_val(self._plate_masses),
            _ptr_val(self._rayleigh_beta_env),
            _ptr_val(self._plate_terrain), _ptr_val(self._use_plate_terrain),
            _ptr_val(self._obs_field),
        ]
        self._hyper.launch('rom_hyper_unpack_params_soa_to_aos', (blocks, 1, 1), (256, 1, 1), args)
        self._aos_param_valid = True
        self._unpack_count += 1

    @property
    def _aos_maybe_mutated(self) -> bool:
        return bool(self._aos_state_maybe_mutated or self._aos_param_maybe_mutated)

    def _ensure_soa_ready(self) -> None:
        self._upload_consts()
        if not self._soa_valid:
            self._pack_aos_to_soa()
        elif self._aos_state_maybe_mutated or self._aos_param_maybe_mutated:
            # Unpack any still-invalid AoS half BEFORE repacking both halves so
            # reading/editing only state (e.g. c.x) never clobbers params (e.g. pipe_cfg)
            # and reading/editing only params never clobbers live state poses!
            if not self._aos_state_valid:
                self._unpack_soa_to_aos()
            if not self._aos_param_valid:
                self._unpack_params_soa_to_aos()
            self._pack_aos_to_soa()

    def sync_to_soa(self) -> None:
        """Explicitly upload AoS tensors to SoA device buffers for zero-overhead batched stepping."""
        self._upload_consts()
        self._pack_aos_to_soa()

    def sync_from_soa(self) -> None:
        """Explicitly unpack SoA device buffers back into AoS state & param tensors."""
        if not self._soa_valid:
            return
        if not self._aos_state_valid:
            self._unpack_soa_to_aos()
        if not self._aos_param_valid:
            self._unpack_params_soa_to_aos()

    @torch.no_grad()
    def advance_steps_soa(self, steps: int = 1, *, flat_no_pipe: bool = False) -> None:
        """Step directly in persistent SoA VRAM without AoS pack/unpack overhead (peak throughput!)."""
        n_steps = int(steps)
        if n_steps <= 0:
            return
        self._ensure_soa_ready()
        B = self.batch
        blocks = (B + _HYPER_THREADS - 1) // _HYPER_THREADS
        kname = 'rom_hyper_advance_flat_kernel' if flat_no_pipe else 'rom_hyper_advance_general_kernel'
        args = [
            ctypes.c_int(B), ctypes.c_int64(self._soa_stride),
            ctypes.c_int(n_steps), ctypes.c_int(self.tangent_interval),
            ctypes.c_float(float(self.dt)), ctypes.c_int(1 if self.ground_contact else 0),
            ctypes.c_float(float(self.stop_gap)),
            ctypes.c_int(1 if self.tendon_crank_mode else 0),
            ctypes.c_float(float(self.horn_radius)), ctypes.c_float(float(self.guide_dist)),
            ctypes.c_float(float(self.tendon_stiffness)), ctypes.c_float(float(self.tendon_damping)),
            ctypes.c_int(int(self.contact_model_id)), ctypes.c_int(1 if self.implicit_contact else 0),
            ctypes.c_float(float(self.ground_kn)), ctypes.c_float(float(self.ground_cn)),
            ctypes.c_float(float(self.ground_hc_alpha)), ctypes.c_float(float(self.ground_soil_exp)),
            ctypes.c_float(float(self.ground_rut_relax_m)), ctypes.c_float(float(self.wheel_pivot_mu)),
            ctypes.c_float(float(self.rayleigh_alpha)),
            ctypes.c_int(1 if self.strip_node_contact else 0),
            ctypes.c_float(float(self.wheel_mass_kg)), ctypes.c_float(float(self.rom.L_rest)),
            ctypes.c_float(float(self.wheel_radius)), ctypes.c_float(float(self._tendon_rest_base_effective)),
            _ptr_val(self._st_soa), _ptr_val(self._pr_soa),
            _ptr_val(self._chol_ws), _ptr_val(self._scratch_ws),
            _ptr_val(self.failed),
        ]
        self._hyper.launch(kname, (blocks, 1, 1), (_HYPER_THREADS, 1, 1), args)
        self._aos_state_valid = False

    @torch.no_grad()
    def advance_steps(self, steps: int = 1, *, flat_no_pipe: bool | None = None) -> None:
        """Drop-in `RomCore.advance_steps` (lazy AoS coherence + auto flat-floor specialization)."""
        n_steps = int(steps)
        if n_steps <= 0:
            return
        self._ensure_soa_ready()
        if flat_no_pipe is None:
            if self._cached_flat_geom is None:
                if not self._aos_param_valid:
                    self._unpack_params_soa_to_aos()
                self._cached_flat_geom = (
                    (not bool(self._use_plate_terrain.any()))
                    and (not bool((self._obs_field[:, (0, 4, 8, 12)].abs() > 0.0).any()))
                    and (not bool((self._pipe_cfg[:, 0] > 0.5).any()))
                    and (not bool((self._wall_cfg[:, 4] > 0.0).any()))
                    and (not bool((self._ground_geom[:, :3].abs() > 0.0).any()))
                )
            use_flat = (not self.strip_node_contact) and self._cached_flat_geom
        else:
            use_flat = bool(flat_no_pipe)
        self.advance_steps_soa(n_steps, flat_no_pipe=use_flat)

    @torch.no_grad()
    def policy_step(
        self,
        *,
        steps_per_action: int,
        substeps_per_sensor: int,
        sensor_dt: float,
        servo_des: torch.Tensor,
        yaw_des: torch.Tensor,
        servo_targets: torch.Tensor,
        yaw_targets: torch.Tensor,
        servo_gain_env: torch.Tensor,
        yaw_gain_env: torch.Tensor,
        servo_slew_env: torch.Tensor,
        yaw_slew_env: torch.Tensor,
        delay_ticks: torch.Tensor | None,
        joint_bias: torch.Tensor,
        gyro_bias: torch.Tensor,
        gravity_rot: torch.Tensor,
        sensor_noise: torch.Tensor | None,
        delayed_raw: torch.Tensor,
        prev_angles: torch.Tensor,
        dq: torch.Tensor,
        save_step_snap: bool = False,
        step_count: torch.Tensor | None = None,
        rng_seed: int = 0,
        push_interval: int = 0,
        push_prob: float = 0.0,
        push_xy_max: float = 0.0,
        push_wz_max: float = 0.0,
        delay_prob: float = 0.0,
        max_delay_ticks: int = 0,
        obs_noise_mult: float = 0.0,
        noise_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run full 50 Hz policy step directly in persistent SoA VRAM (ZERO AoS pack/unpack!)."""
        self._ensure_soa_ready()
        sd_c = servo_des.contiguous()
        yd_c = yaw_des.contiguous()
        d_arg = None if delay_ticks is None else delay_ticks.to(dtype=torch.int32).contiguous()
        n_arg = None if sensor_noise is None else sensor_noise.contiguous()
        snap_arg = self._step_snap_soa if save_step_snap else None
        B = self.batch
        blocks = (B + _HYPER_THREADS - 1) // _HYPER_THREADS
        args = [
            ctypes.c_int(B), ctypes.c_int64(self._soa_stride),
            ctypes.c_int(int(steps_per_action)), ctypes.c_int(int(substeps_per_sensor)),
            ctypes.c_int(self.tangent_interval),
            ctypes.c_float(float(self.dt)), ctypes.c_float(float(sensor_dt)),
            ctypes.c_int(1 if self.ground_contact else 0), ctypes.c_float(float(self.stop_gap)),
            ctypes.c_int(1 if self.tendon_crank_mode else 0),
            ctypes.c_float(float(self.horn_radius)), ctypes.c_float(float(self.guide_dist)),
            ctypes.c_float(float(self.tendon_stiffness)), ctypes.c_float(float(self.tendon_damping)),
            ctypes.c_int(int(self.contact_model_id)), ctypes.c_int(1 if self.implicit_contact else 0),
            ctypes.c_float(float(self.ground_kn)), ctypes.c_float(float(self.ground_cn)),
            ctypes.c_float(float(self.ground_hc_alpha)), ctypes.c_float(float(self.ground_soil_exp)),
            ctypes.c_float(float(self.ground_rut_relax_m)), ctypes.c_float(float(self.wheel_pivot_mu)),
            ctypes.c_float(float(self.rayleigh_alpha)),
            ctypes.c_int(1 if self.strip_node_contact else 0),
            ctypes.c_float(float(self.wheel_mass_kg)), ctypes.c_float(float(self.rom.L_rest)),
            ctypes.c_float(float(self.wheel_radius)), ctypes.c_float(float(self._tendon_rest_base_effective)),
            _ptr_val(self._st_soa), _ptr_val(self._pr_soa),
            _ptr_val(self._chol_ws), _ptr_val(self._scratch_ws),
            _ptr_val(self.failed),
            _ptr_val(sd_c), _ptr_val(yd_c),
            _ptr_val(servo_targets), _ptr_val(yaw_targets),
            _ptr_val(servo_gain_env), _ptr_val(yaw_gain_env),
            _ptr_val(servo_slew_env), _ptr_val(yaw_slew_env),
            _ptr_val(d_arg),
            _ptr_val(joint_bias), _ptr_val(gyro_bias), _ptr_val(gravity_rot),
            _ptr_val(n_arg),
            _ptr_val(delayed_raw), _ptr_val(prev_angles), _ptr_val(dq),
            _ptr_val(self._out_packet), _ptr_val(self._out_q), _ptr_val(self._out_telemetry),
            _ptr_val(snap_arg),
            _ptr_val(step_count),
            ctypes.c_uint64(int(rng_seed) & 0xFFFFFFFFFFFFFFFF),
            ctypes.c_int(int(push_interval)),
            ctypes.c_float(float(push_prob)),
            ctypes.c_float(float(push_xy_max)),
            ctypes.c_float(float(push_wz_max)),
            ctypes.c_float(float(delay_prob)),
            ctypes.c_int(int(max_delay_ticks)),
            ctypes.c_float(float(obs_noise_mult)),
            _ptr_val(noise_scale),
        ]
        self._hyper.launch('rom_hyper_policy_step_kernel', (blocks, 1, 1), (_HYPER_THREADS, 1, 1), args)
        self._aos_state_valid = False
        return self._out_packet, self._out_q, self._out_telemetry

    @torch.no_grad()
    def eval_geom_and_clearance(
        self, compute_clearance: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """SoA-native fused pipe membership + arc progress + ground height + 180-pair clearance."""
        self._ensure_soa_ready()
        B = self.batch
        blocks = (B + 7) // 8
        args = [
            ctypes.c_int(B), ctypes.c_int64(self._soa_stride),
            ctypes.c_int(1 if compute_clearance else 0),
            _ptr_val(self._st_soa), _ptr_val(self._pr_soa),
            _ptr_val(self._out_in_pipe), _ptr_val(self._out_lat_off),
            _ptr_val(self._out_arc_body), _ptr_val(self._out_zg_plates),
            _ptr_val(self._out_clearance),
        ]
        self._hyper.launch('rom_hyper_eval_geom_clearance_soa_kernel', (blocks, 1, 1), (256, 1, 1), args)
        return (
            self._out_in_pipe, self._out_lat_off, self._out_arc_body,
            self._out_zg_plates, self._out_clearance,
        )

    @torch.no_grad()
    def post_step_soa(
        self,
        *,
        H_len: int,
        frame_size: int,
        priv_size: int,
        include_q_err: bool,
        has_clutch_drag: bool,
        use_gpipe_mode: bool,
        regime_mode: int,
        stage: int,
        rng_seed: int,
        episode_policy_steps: int,
        command_switch_steps: int,
        cfg: torch.Tensor,
        angle_scale: torch.Tensor,
        hw_nom: torch.Tensor,
        terrain_table: torch.Tensor,
        servo_targets: torch.Tensor,
        yaw_targets: torch.Tensor,
        q: torch.Tensor,
        last_q: torch.Tensor,
        phys_act: torch.Tensor,
        packet: torch.Tensor,
        dq: torch.Tensor,
        telemetry: torch.Tensor,
        in_p_mat: torch.Tensor,
        lat_off: torch.Tensor,
        arc_now: torch.Tensor,
        zg_plates: torch.Tensor,
        clearance: torch.Tensor,
        dr_params: torch.Tensor,
        dr_mu_scale: torch.Tensor,
        dr_terr_scale: torch.Tensor,
        regime_id: torch.Tensor,
        post_pipe_soil: torch.Tensor,
        terrain_id: torch.Tensor,
        base_wheel_mu: torch.Tensor,
        last_in_pipe: torch.Tensor,
        has_entered_pipe: torch.Tensor,
        has_exited_pipe: torch.Tensor,
        cmd: torch.Tensor,
        step_count: torch.Tensor,
        prev_action: torch.Tensor,
        prev_action_delta: torch.Tensor,
        last_body_vel: torch.Tensor,
        filtered_vel: torch.Tensor,
        long_filtered_vel: torch.Tensor,
        long_mean_yaw: torch.Tensor,
        prev_pipe_arc: torch.Tensor,
        last_v_arc: torch.Tensor,
        filtered_v_arc: torch.Tensor,
        wall_ema: torch.Tensor,
        wall_signed_ema: torch.Tensor,
        last_wall_max: torch.Tensor,
        last_wall_mean: torch.Tensor,
        last_strip_wall_mean: torch.Tensor,
        last_min_strip_z: torch.Tensor,
        last_clearance: torch.Tensor,
        last_slip_scalar: torch.Tensor,
        history: torch.Tensor,
        out_terminal_obs: torch.Tensor,
        out_terminal_priv: torch.Tensor,
        out_terminal_est: torch.Tensor,
        out_next_obs: torch.Tensor | None,
        out_next_priv: torch.Tensor | None,
        out_next_est: torch.Tensor | None,
        out_reward: torch.Tensor,
        out_terminated: torch.Tensor,
        out_truncated: torch.Tensor,
        out_done: torch.Tensor,
        out_guards: torch.Tensor,
        out_info_scalars: torch.Tensor,
        out_pipe_type: torch.Tensor,
    ) -> None:
        """SoA-native zero-sync post-step fusing pipe-exit, reward, cmd/terrain switch & obs/priv/est."""
        self._ensure_soa_ready()
        pa_c = phys_act.contiguous()
        B = self.batch
        blocks = (B + 255) // 256
        args = [
            ctypes.c_int(B), ctypes.c_int64(self._soa_stride),
            ctypes.c_int(int(H_len)), ctypes.c_int(int(frame_size)), ctypes.c_int(int(priv_size)),
            ctypes.c_int(1 if include_q_err else 0),
            ctypes.c_int(1 if has_clutch_drag else 0),
            ctypes.c_int(1 if use_gpipe_mode else 0),
            ctypes.c_int(int(regime_mode)),
            ctypes.c_int(int(stage)),
            ctypes.c_uint64(int(rng_seed) & 0xFFFFFFFFFFFFFFFF),
            ctypes.c_int64(int(episode_policy_steps)),
            ctypes.c_int64(int(command_switch_steps)),
            _ptr_val(cfg), _ptr_val(angle_scale), _ptr_val(hw_nom), _ptr_val(terrain_table),
            _ptr_val(self._st_soa), _ptr_val(self._pr_soa), _ptr_val(self._step_snap_soa),
            _ptr_val(servo_targets), _ptr_val(yaw_targets), _ptr_val(q), _ptr_val(last_q),
            _ptr_val(pa_c), _ptr_val(packet), _ptr_val(dq), _ptr_val(telemetry),
            _ptr_val(in_p_mat), _ptr_val(lat_off), _ptr_val(arc_now), _ptr_val(zg_plates), _ptr_val(clearance),
            _ptr_val(dr_params), _ptr_val(dr_mu_scale), _ptr_val(dr_terr_scale),
            _ptr_val(regime_id), _ptr_val(post_pipe_soil),
            _ptr_val(terrain_id), _ptr_val(base_wheel_mu),
            _ptr_val(last_in_pipe), _ptr_val(has_entered_pipe), _ptr_val(has_exited_pipe),
            _ptr_val(cmd), _ptr_val(step_count),
            _ptr_val(prev_action), _ptr_val(prev_action_delta),
            _ptr_val(last_body_vel), _ptr_val(filtered_vel), _ptr_val(long_filtered_vel),
            _ptr_val(long_mean_yaw), _ptr_val(prev_pipe_arc), _ptr_val(last_v_arc), _ptr_val(filtered_v_arc),
            _ptr_val(wall_ema), _ptr_val(wall_signed_ema),
            _ptr_val(last_wall_max), _ptr_val(last_wall_mean), _ptr_val(last_strip_wall_mean),
            _ptr_val(last_min_strip_z), _ptr_val(last_clearance), _ptr_val(last_slip_scalar),
            _ptr_val(history),
            _ptr_val(out_terminal_obs), _ptr_val(out_terminal_priv), _ptr_val(out_terminal_est),
            _ptr_val(out_next_obs), _ptr_val(out_next_priv), _ptr_val(out_next_est),
            _ptr_val(out_reward), _ptr_val(out_terminated), _ptr_val(out_truncated), _ptr_val(out_done),
            _ptr_val(out_guards), _ptr_val(out_info_scalars), _ptr_val(out_pipe_type),
        ]
        self._hyper.launch('rom_hyper_post_step_soa_kernel', (blocks, 1, 1), (256, 1, 1), args)
        self._aos_param_valid = False
        self._cached_flat_geom = None

    @torch.no_grad()
    def selective_reset_v8_soa(
        self,
        *,
        full_reset: bool = False,
        H_len: int,
        frame_size: int,
        priv_size: int,
        include_q_err: bool,
        has_clutch_drag: bool,
        use_gpipe_mode: bool,
        rng_seed: int,
        dr_active: bool,
        stage: int,
        forced_regime: int,
        servo_neutral: float,
        obs_noise_mult: float,
        mask: torch.Tensor,
        cfg: torch.Tensor,
        angle_scale: torch.Tensor,
        noise_scale: torch.Tensor | None,
        sensor_noise: torch.Tensor | None,
        dr_lo: torch.Tensor,
        dr_hi: torch.Tensor,
        hw_nom: torch.Tensor,
        nom_dyn: torch.Tensor,
        pm_base: torch.Tensor,
        regime_cdf: torch.Tensor,
        terrain_table: torch.Tensor,
        v8_ptype: torch.Tensor,
        v8_pipe_lo: torch.Tensor,
        v8_pipe_span: torch.Tensor,
        init_single: dict[str, torch.Tensor],
        dr_mu_scale: torch.Tensor,
        dr_terr_scale: torch.Tensor,
        servo_gain_env: torch.Tensor,
        yaw_gain_env: torch.Tensor,
        servo_slew_env: torch.Tensor,
        yaw_slew_env: torch.Tensor,
        joint_bias: torch.Tensor,
        gyro_bias: torch.Tensor,
        gravity_rot: torch.Tensor,
        dr_params: torch.Tensor,
        regime_id: torch.Tensor,
        terrain_id: torch.Tensor,
        post_pipe_soil: torch.Tensor,
        base_wheel_mu: torch.Tensor,
        has_entered_pipe: torch.Tensor,
        has_exited_pipe: torch.Tensor,
        cmd: torch.Tensor,
        servo_targets: torch.Tensor,
        yaw_targets: torch.Tensor,
        prev_action: torch.Tensor,
        prev_action_delta: torch.Tensor,
        filtered_vel: torch.Tensor,
        long_filtered_vel: torch.Tensor,
        long_mean_yaw: torch.Tensor,
        last_body_vel: torch.Tensor,
        wall_ema: torch.Tensor,
        wall_signed_ema: torch.Tensor,
        last_wall_max: torch.Tensor,
        last_wall_mean: torch.Tensor,
        last_strip_wall_mean: torch.Tensor,
        last_slip_scalar: torch.Tensor,
        filtered_v_arc: torch.Tensor,
        last_v_arc: torch.Tensor,
        last_min_strip_z: torch.Tensor,
        last_clearance: torch.Tensor,
        step_count: torch.Tensor,
        prev_pipe_arc: torch.Tensor,
        last_in_pipe: torch.Tensor,
        delayed_raw: torch.Tensor,
        prev_angles: torch.Tensor,
        dq: torch.Tensor,
        last_q: torch.Tensor,
        history: torch.Tensor,
        out_obs: torch.Tensor | None,
        out_priv: torch.Tensor,
        out_est: torch.Tensor,
        out_pipe_type: torch.Tensor | None = None,
    ) -> None:
        """Single-kernel SoA-native masked diverse_v8 reset (ZERO sync, ZERO AoS pack/unpack!)."""
        if full_reset:
            self._upload_consts()
        else:
            self._ensure_soa_ready()
        mask_c = mask.contiguous()
        B = self.batch
        blocks = (B + 255) // 256
        args = [
            ctypes.c_int(B), ctypes.c_int64(self._soa_stride),
            ctypes.c_int(int(H_len)), ctypes.c_int(int(frame_size)), ctypes.c_int(int(priv_size)),
            ctypes.c_int(1 if include_q_err else 0),
            ctypes.c_int(1 if has_clutch_drag else 0),
            ctypes.c_int(1 if use_gpipe_mode else 0),
            ctypes.c_uint64(int(rng_seed) & 0xFFFFFFFFFFFFFFFF),
            ctypes.c_int(1 if dr_active else 0),
            ctypes.c_int(int(stage)),
            ctypes.c_int(int(forced_regime)),
            ctypes.c_float(float(servo_neutral)),
            ctypes.c_float(float(obs_noise_mult)),
            _ptr_val(mask_c), _ptr_val(cfg), _ptr_val(angle_scale),
            _ptr_val(noise_scale), _ptr_val(sensor_noise),
            _ptr_val(dr_lo), _ptr_val(dr_hi), _ptr_val(hw_nom), _ptr_val(nom_dyn),
            _ptr_val(pm_base), _ptr_val(regime_cdf), _ptr_val(terrain_table),
            _ptr_val(v8_ptype), _ptr_val(v8_pipe_lo), _ptr_val(v8_pipe_span),
            _ptr_val(init_single['x']), _ptr_val(init_single['v']), _ptr_val(init_single['servo']),
            _ptr_val(init_single['spin']), _ptr_val(init_single['angle']), _ptr_val(init_single['memory']),
            _ptr_val(init_single['ratchet_play']), _ptr_val(init_single['soil_sinkage']),
            _ptr_val(init_single['tension']), _ptr_val(init_single['support']),
            _ptr_val(self._st_soa), _ptr_val(self._pr_soa),
            _ptr_val(dr_mu_scale), _ptr_val(dr_terr_scale),
            _ptr_val(servo_gain_env), _ptr_val(yaw_gain_env),
            _ptr_val(servo_slew_env), _ptr_val(yaw_slew_env),
            _ptr_val(joint_bias), _ptr_val(gyro_bias), _ptr_val(gravity_rot), _ptr_val(dr_params),
            _ptr_val(regime_id), _ptr_val(terrain_id), _ptr_val(post_pipe_soil), _ptr_val(base_wheel_mu),
            _ptr_val(has_entered_pipe), _ptr_val(has_exited_pipe), _ptr_val(cmd),
            _ptr_val(servo_targets), _ptr_val(yaw_targets),
            _ptr_val(prev_action), _ptr_val(prev_action_delta),
            _ptr_val(filtered_vel), _ptr_val(long_filtered_vel), _ptr_val(long_mean_yaw), _ptr_val(last_body_vel),
            _ptr_val(wall_ema), _ptr_val(wall_signed_ema),
            _ptr_val(last_wall_max), _ptr_val(last_wall_mean), _ptr_val(last_strip_wall_mean),
            _ptr_val(last_slip_scalar), _ptr_val(filtered_v_arc), _ptr_val(last_v_arc),
            _ptr_val(last_min_strip_z), _ptr_val(last_clearance), _ptr_val(step_count),
            _ptr_val(prev_pipe_arc), _ptr_val(last_in_pipe),
            _ptr_val(delayed_raw), _ptr_val(prev_angles), _ptr_val(dq), _ptr_val(last_q),
            _ptr_val(history), _ptr_val(out_obs), _ptr_val(out_priv), _ptr_val(out_est),
            _ptr_val(out_pipe_type),
        ]
        self._hyper.launch('rom_hyper_selective_reset_v8_soa_kernel', (blocks, 1, 1), (256, 1, 1), args)
        self._soa_valid = True
        self._soa_resident = True
        self._aos_state_valid = False
        self._aos_param_valid = False
        self._cached_flat_geom = None
        self._aos_state_maybe_mutated = False
        self._aos_param_maybe_mutated = False


for _sname in _STATE_TENSOR_NAMES:
    setattr(RomHyperCore, _sname, _make_lazy_aos_property(_sname, is_param=False))
for _pname in _PARAM_TENSOR_NAMES:
    setattr(RomHyperCore, _pname, _make_lazy_aos_property(_pname, is_param=True))
