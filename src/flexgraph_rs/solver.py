"""High-level Pythonic wrappers with zero-copy NumPy buffer views for `flexgraph-rs`."""
from __future__ import annotations

import ctypes
from ctypes import byref, c_double, c_size_t, c_uint8
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from flexgraph_rs._ffi import (
    FgEnergyMomentum,
    FgRomStepDiag,
    FgRomTelemetryDims,
    FgStepDiag,
    FgWorldInfo,
    SCHUR_ROUTE_NAMES,
    as_c_size_t,
    encode_opt_config,
    last_error_message,
    load_native_lib,
    require_symbol,
)


@dataclass(frozen=True)
class WorldInfo:
    num_bodies: int
    num_free_bodies: int
    num_beam_nodes: int
    total_nodes: int
    num_beams: int
    num_tendons: int
    num_tendon_actuators: int
    num_joint_actuators: int
    num_total_actuators: int
    num_contact_sites: int
    schur_route: str
    cyclomatic_number: int
    step_count: int
    sim_time: float
    failed: bool


@dataclass(frozen=True)
class StepDiag:
    step_index: int
    sim_time: float
    newton_iters: int
    residual_inf: float
    residual_l2: float
    line_search_alpha: float
    ccd_toi: float
    active_site_contacts: int
    active_beam_contacts: int
    active_self_contacts: int
    lcp_iters: int
    lcp_residual: float
    max_quat_norm_err: float
    failed: bool


@dataclass(frozen=True)
class EnergyMomentum:
    kinetic_energy: float
    elastic_energy: float
    actuation_potential_energy: float
    gravity_potential_energy: float
    total_energy: float
    linear_momentum: tuple[float, float, float]
    angular_momentum: tuple[float, float, float]


@dataclass(frozen=True)
class AdjointGradResult:
    """Output of Rust IFT reverse-mode trajectory adjoint (`fg_world_adjoint_grad`)."""

    loss: float
    grad_controls: np.ndarray
    grad_params: np.ndarray


@dataclass(frozen=True)
class RomStepDiag:
    step_index: int
    sim_time: float
    rebuilt_tangent: bool
    active_wheel_contacts: int
    active_bow_contacts: int
    max_quat_norm_err: float
    failed: bool


@dataclass(frozen=True)
class RomTelemetryDims:
    n_plates: int
    n_segments: int
    n_tendon_servos: int
    n_tendons: int
    n_sites: int
    n_joint_actuators: int
    n_total_actuators: int


# ---------------------------------------------------------------------------
# Shared Low-Level Buffer, Validation & Handle Lifecycle Helpers
# ---------------------------------------------------------------------------
def _f64_ptr(arr: np.ndarray | None) -> Any:
    if arr is None or arr.size == 0:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(c_double))


def _u8_ptr(arr: np.ndarray | None) -> Any:
    if arr is None or arr.size == 0:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(c_uint8))


def _check_rc(lib: ctypes.CDLL, rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{op} failed ({rc}): {last_error_message(lib)}")


def _read_owned_cstr(lib: ctypes.CDLL, ptr: Any, op: str) -> str:
    if not ptr:
        raise RuntimeError(f"{op} failed: {last_error_message(lib)}")
    try:
        return ctypes.string_at(ptr).decode("utf-8")
    finally:
        lib.fg_string_free(ptr)


def _prepare_reset_mask(
    mask: np.ndarray | list[bool] | None,
    batch_size: int,
) -> tuple[np.ndarray | None, Any]:
    if mask is None:
        return None, None
    arr = np.ascontiguousarray(mask, dtype=np.uint8).reshape(-1)
    if arr.size != batch_size:
        raise ValueError(f"mask length {arr.size} != batch_size {batch_size}")
    return arr, arr.ctypes.data_as(ctypes.POINTER(c_uint8))


def _validate_trajectory_inputs(
    controls: np.ndarray,
    poses: np.ndarray,
    *,
    poses_name: str = "target_poses",
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    ctrl = np.ascontiguousarray(controls, dtype=np.float64)
    if ctrl.ndim != 2:
        raise ValueError(f"controls must have shape (n_steps, n_act), got {ctrl.shape}")
    if not np.all(np.isfinite(ctrl)):
        raise ValueError("controls must contain finite values")
    n_steps, n_act = ctrl.shape

    tgt = np.ascontiguousarray(poses, dtype=np.float64)
    if tgt.ndim != 3 or tgt.shape[0] != n_steps + 1 or tgt.shape[2] != 7:
        raise ValueError(
            f"{poses_name} must have shape ({n_steps + 1}, n_tracked_bodies, 7), got {tgt.shape}"
        )
    if not np.all(np.isfinite(tgt)):
        raise ValueError(f"{poses_name} must contain finite values")
    return ctrl, tgt, n_steps, n_act, tgt.shape[1]


def _encode_param_specs(
    params: list[dict[str, Any]] | str | None,
    *,
    require_nonempty: bool = False,
    empty_as_none: bool = False,
    fallback_count_fn: Callable[[], int] | None = None,
) -> tuple[bytes | None, int]:
    if params is None:
        if require_nonempty:
            raise ValueError("params must be a non-empty list of parameter specs")
        return None, (fallback_count_fn() if fallback_count_fn is not None else 0)
    if isinstance(params, str):
        parsed = json.loads(params)
        if not isinstance(parsed, list):
            raise ValueError("params JSON string must encode a JSON array of parameter specs")
        if require_nonempty and not parsed:
            raise ValueError("params must be a non-empty JSON list of parameter specs")
        return (params.encode("utf-8") if (parsed or not empty_as_none) else None), len(parsed)
    p_list = list(params)
    if require_nonempty and not p_list:
        raise ValueError("params must be a non-empty list of parameter specs")
    return (json.dumps(p_list).encode("utf-8") if (p_list or not empty_as_none) else None), len(p_list)


def _helper_query_rom_dims(
    fn_dims: Any,
    handle: int,
    num_plates: int,
    num_actuators: int,
    num_contact_sites: int,
) -> RomTelemetryDims:
    if fn_dims is not None:
        raw = FgRomTelemetryDims()
        if fn_dims(handle, byref(raw)) == 0:
            return RomTelemetryDims(
                n_plates=int(raw.n_plates),
                n_segments=int(raw.n_segments),
                n_tendon_servos=int(raw.n_tendon_servos),
                n_tendons=int(raw.n_tendons),
                n_sites=int(raw.n_sites),
                n_joint_actuators=int(raw.n_joint_actuators),
                n_total_actuators=int(raw.n_total_actuators),
            )
    n_seg = num_plates // 2
    n_sv = num_plates if num_actuators >= num_plates else 0
    return RomTelemetryDims(
        n_plates=num_plates,
        n_segments=n_seg,
        n_tendon_servos=n_sv,
        n_tendons=4 * n_seg,
        n_sites=num_contact_sites,
        n_joint_actuators=max(0, num_actuators - n_sv),
        n_total_actuators=num_actuators,
    )


class _RawBufferOwner:
    """Keep a strong reference to the owning solver alive for zero-copy C-buffer views."""

    def __init__(self, ptr: ctypes.POINTER(c_double), shape: tuple[int, ...], owner: Any) -> None:
        self._owner = owner
        addr = ctypes.cast(ptr, ctypes.c_void_p).value or 0
        self.__array_interface__ = {
            "shape": shape,
            "typestr": np.dtype(np.float64).str,
            "data": (int(addr), True),
            "version": 3,
        }


def _wrap_ro_f64_view(
    ptr: ctypes.POINTER(c_double),
    shape: tuple[int, ...],
    owner: Any = None,
) -> np.ndarray:
    total = 1
    for dim in shape:
        total *= dim
    if total == 0 or not ptr:
        arr = np.empty(shape, dtype=np.float64)
        arr.setflags(write=False)
        return arr
    arr = np.asarray(_RawBufferOwner(ptr, shape, owner)) if owner is not None else np.ctypeslib.as_array(ptr, shape=shape)
    arr.setflags(write=False)
    return arr


class _NativeHandleBase:
    """Shared lifecycle base for ctypes-backed native Rust handles."""

    _free_symbol: str = ""
    _handle_label: str = "native handle"
    _closed_msg: str = "solver has already been closed"

    def _init_handle(self, handle: int, lib: ctypes.CDLL) -> None:
        self._lib = lib
        self._handle: int | None = None
        if not handle:
            raise RuntimeError(f"Failed to construct Rust {self._handle_label}: {last_error_message(lib)}")
        self._handle = int(handle)

    def _require_handle(self) -> int:
        if self._handle is None:
            raise RuntimeError(self._closed_msg)
        return self._handle

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle is not None and lib is not None:
            getattr(lib, self._free_symbol)(handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# SerpWorm Parity JSON Envelope Builder
# ---------------------------------------------------------------------------
def build_serpworm_envelope_json(
    n_segments: int = 5,
    elements_per_strip: int = 16,
    hardware: Any = None,
    ground_contact: bool = True,
    dt: float = 0.0005,
    material_profile_id: int = 0,
    yaw_motor_speed: float | None = None,
) -> str:
    """Serialize an exact `SerpWormConfig` JSON envelope matching `serpworm.physics.gpu_core.GPUCore`."""

    def _hw(attr: str, default: Any) -> Any:
        return default if hardware is None else getattr(hardware, attr, default)

    raw_masses = _hw("plate_masses_kg", None)
    plate_masses = [float(x) for x in raw_masses[: 2 * n_segments]] if raw_masses is not None else None
    y_slim = (
        float(_hw("yaw_speed_limit_rad_s", -1.0))
        if yaw_motor_speed is None
        else float(yaw_motor_speed)
    )
    cfg = {
        "n_segments": int(n_segments),
        "elements_per_strip": int(elements_per_strip),
        "preferred_dt": float(dt),
        "beam_formulation": str(_hw("beam_formulation", "corotational_euler_bernoulli")),
        "strip_width_m": _hw("strip_width_m", None),
        "strip_thickness_m": _hw("strip_thickness_m", None),
        "stress_free_bow_m": _hw("stress_free_bow_m", None),
        "strip_thin_shell_compat": bool(_hw("strip_thin_shell_compat", False)),
        "strip_prestress_frac": float(_hw("strip_prestress_frac", 0.0)),
        "strip_node_contact": bool(_hw("strip_node_contact", False)),
        "rayleigh_alpha": float(_hw("rayleigh_alpha", 0.05)),
        "rayleigh_beta": float(_hw("rayleigh_beta", 0.002)),
        "plate_masses_kg": plate_masses,
        "tendon_crank_mode": _hw("tendon_model", "legacy_wrap") == "crank_calibrated",
        "tendon_horn_radius_m": float(_hw("tendon_horn_radius_m", 0.0235)),
        "tendon_guide_dist_m": float(_hw("tendon_guide_dist_m", 0.0350)),
        "tendon_slack_m": float(_hw("tendon_slack_m", 0.0)),
        "tendon_stiffness_n_m": float(_hw("tendon_stiffness_n_m", 2000.0)),
        "tendon_damping_ns_m": float(_hw("tendon_damping_ns_m", 0.5)),
        "tendon_y_m": float(_hw("tendon_y_m", 0.0285)),
        "tendon_capstan_mu_theta": float(_hw("tendon_capstan_mu_theta", 0.0)),
        "servo_torque_limit_nm": float(_hw("servo_torque_limit_nm", 0.5)),
        "servo_speed_limit_rad_s": float(_hw("servo_speed_limit_rad_s", 2.0)),
        "servo_deadband_rad": float(_hw("servo_deadband_rad", 0.0)),
        "plate_stop_gap_m": float(_hw("plate_stop_gap_m", 0.075)),
        "yaw_kp_nm_rad": float(_hw("yaw_kp_nm_rad", 2.0)),
        "yaw_kd_nms_rad": float(_hw("yaw_kd_nms_rad", 0.03)),
        "yaw_torque_limit_nm": float(_hw("yaw_torque_limit_nm", 0.5)),
        "yaw_speed_limit_rad_s": y_slim,
        "yaw_static_friction_nm": float(_hw("yaw_static_friction_nm", 0.0)),
        "ground_contact": bool(ground_contact),
        "wheel_mu": float(_hw("wheel_mu", 0.80)),
        "wheel_mu_lat_ratio": float(_hw("wheel_mu_lat_ratio", 1.0)),
        "wheel_rolling": float(_hw("wheel_rolling", 0.06)),
        "wheel_mass_kg": float(_hw("wheel_mass_kg", 0.009)),
        "wheel_patch_radius_m": float(_hw("wheel_patch_radius_m", 0.0)),
        "wheel_pivot_mu": float(_hw("wheel_pivot_mu", 0.65)),
        "ratchet_backlash_rad": float(_hw("ratchet_backlash_rad", 0.0)),
        "wheel_static_mu_ratio": float(_hw("wheel_static_mu_ratio", 1.0)),
        "wheel_clutch_drag_nm": float(_hw("wheel_clutch_drag_nm", 0.0)),
        "material_profile_id": int(material_profile_id),
    }
    return json.dumps({"archetype": "serpworm", "config": cfg})


# ---------------------------------------------------------------------------
# Single-Environment Native Rust Solver (FgWorldHandle)
# ---------------------------------------------------------------------------
class FlexGraphRsSolver(_NativeHandleBase):
    """Zero-copy Pythonic wrapper around a native Rust `FgWorldHandle`."""

    _free_symbol = "fg_world_free"
    _handle_label = "FlexGraphWorld"
    _closed_msg = "FlexGraphRsSolver has already been closed/freed"

    def __init__(self, handle: int, lib: ctypes.CDLL) -> None:
        self._init_handle(handle, lib)
        self._info = self._query_info()

    @classmethod
    def _from_cstr_factory(
        cls,
        symbol: str,
        payload: str,
        config: dict | str | None = None,
        lib_path: str | Path | None = None,
        *,
        cdll: ctypes.CDLL | None = None,
    ) -> FlexGraphRsSolver:
        lib = cdll if cdll is not None else load_native_lib(lib_path)
        h = getattr(lib, symbol)(payload.encode("utf-8"), encode_opt_config(config))
        return cls(h, lib)

    @classmethod
    def from_json(
        cls,
        graph_json: str,
        config: dict | str | None = None,
        lib_path: str | Path | None = None,
        *,
        cdll: ctypes.CDLL | None = None,
    ) -> FlexGraphRsSolver:
        return cls._from_cstr_factory("fg_world_create_from_json", graph_json, config, lib_path, cdll=cdll)

    @classmethod
    def from_yaml(
        cls,
        graph_yaml: str,
        config: dict | str | None = None,
        lib_path: str | Path | None = None,
    ) -> FlexGraphRsSolver:
        return cls._from_cstr_factory("fg_world_create_from_yaml", graph_yaml, config, lib_path)

    @classmethod
    def from_urdf_flex(
        cls,
        urdf_xml: str,
        config: dict | str | None = None,
        lib_path: str | Path | None = None,
    ) -> FlexGraphRsSolver:
        return cls._from_cstr_factory("fg_world_create_from_urdf_flex", urdf_xml, config, lib_path)

    @classmethod
    def from_archetype(
        cls,
        archetype_name: str,
        config: dict | str | None = None,
        lib_path: str | Path | None = None,
    ) -> FlexGraphRsSolver:
        return cls._from_cstr_factory("fg_world_create_archetype", archetype_name, config, lib_path)

    @classmethod
    def from_ros_urdf(
        cls,
        urdf_xml: str,
        config: dict | str | None = None,
        lib_path: str | Path | None = None,
    ) -> FlexGraphRsSolver:
        """Load a standard ROS URDF XML string via `urdf-rs` into a native Rust world."""
        return cls._from_cstr_factory("fg_world_create_from_ros_urdf", urdf_xml, config, lib_path)

    @classmethod
    def from_mjcf(
        cls,
        mjcf_xml: str,
        config: dict | str | None = None,
        lib_path: str | Path | None = None,
    ) -> FlexGraphRsSolver:
        """Load a MuJoCo MJCF XML string (`<mujoco>`) into a native Rust world."""
        return cls._from_cstr_factory("fg_world_create_from_mjcf", mjcf_xml, config, lib_path)

    @classmethod
    def with_corrugated_pipe_mesh(
        cls,
        graph_json: str,
        config: dict | str | None = None,
        length: float = 1.0,
        r_mean: float = 0.08,
        corrugation_amp: float = 0.006,
        n_waves: float = 8.0,
        origin: tuple[float, float, float] = (0.15, 0.0, 0.08),
        lib_path: str | Path | None = None,
    ) -> FlexGraphRsSolver:
        """Create a world mounted inside a `parry3d-f64` corrugated triangle-mesh pipe cavity."""
        lib = load_native_lib(lib_path)
        h = lib.fg_world_create_with_corrugated_pipe_mesh(
            graph_json.encode("utf-8"),
            encode_opt_config(config),
            float(length),
            float(r_mean),
            float(corrugation_amp),
            float(n_waves),
            float(origin[0]),
            float(origin[1]),
            float(origin[2]),
        )
        return cls(h, lib)

    @classmethod
    def for_serpworm(
        cls,
        n_segments: int = 5,
        elements_per_strip: int = 16,
        hardware: Any = None,
        ground_contact: bool = True,
        dt: float = 0.0005,
        contact_model: str = "kelvin",
        implicit_contact: bool = False,
        yaw_motor_speed: float | None = None,
        lib_path: str | Path | None = None,
    ) -> FlexGraphRsSolver:
        """Construct a parity-exact Rust `SerpWorm-N` world matching `serpworm.physics.gpu_core.GPUCore`."""
        mat_map = {
            "kelvin": (0, "kelvin_floor"),
            "arpc_hard": (0, "hard_floor"),
            "arpc_soft_soil": (2, "bekker_soft_soil"),
            "arpc_carpet": (3, "carpet"),
            "arpc_gravel": (4, "gravel"),
        }
        if contact_model not in mat_map:
            raise ValueError(f"Unsupported contact_model: {contact_model!r}")
        mat_id, world_sdf = mat_map[contact_model]
        if not ground_contact:
            world_sdf = "empty"

        graph_json = build_serpworm_envelope_json(
            n_segments=n_segments,
            elements_per_strip=elements_per_strip,
            hardware=hardware,
            ground_contact=ground_contact,
            dt=dt,
            material_profile_id=mat_id,
            yaw_motor_speed=yaw_motor_speed,
        )

        if not ground_contact:
            solver_cfg: dict[str, Any] = {
                "solver_preset": "serpworm_kelvin_parity",
                "contact": {"backend": "none"},
                "world_sdf": "empty",
            }
        elif contact_model == "kelvin" and not implicit_contact:
            kn = float(getattr(hardware, "ground_kn_n_m", 5000.0)) if hardware is not None else 5000.0
            cn = float(getattr(hardware, "ground_cn_ns_m", 8.0)) if hardware is not None else 8.0
            solver_cfg = {
                "solver_preset": "serpworm_kelvin_parity",
                "contact": {"backend": "gpu_core_kelvin_parity", "kn": kn, "cn": cn},
                "world_sdf": "kelvin_floor",
            }
        else:
            solver_cfg = {
                "solver_preset": "serpworm_arpc_parity",
                "contact": {"backend": "arpc", "implicit": bool(implicit_contact)},
                "world_sdf": world_sdf,
            }
        return cls.from_json(graph_json, config=solver_cfg, lib_path=lib_path)

    def _query_info(self) -> WorldInfo:
        h = self._require_handle()
        raw = FgWorldInfo()
        _check_rc(self._lib, self._lib.fg_world_get_info(h, byref(raw)), "fg_world_get_info")
        return WorldInfo(
            num_bodies=int(raw.num_bodies),
            num_free_bodies=int(raw.num_free_bodies),
            num_beam_nodes=int(raw.num_beam_nodes),
            total_nodes=int(raw.total_nodes),
            num_beams=int(raw.num_beams),
            num_tendons=int(raw.num_tendons),
            num_tendon_actuators=int(raw.num_tendon_actuators),
            num_joint_actuators=int(raw.num_joint_actuators),
            num_total_actuators=int(raw.num_total_actuators),
            num_contact_sites=int(raw.num_contact_sites),
            schur_route=SCHUR_ROUTE_NAMES.get(int(raw.schur_route), "unknown"),
            cyclomatic_number=int(raw.cyclomatic_number),
            step_count=int(raw.step_count),
            sim_time=float(raw.sim_time),
            failed=bool(raw.failed),
        )

    @property
    def info(self) -> WorldInfo:
        self._info = self._query_info()
        return self._info

    @property
    def poses(self) -> np.ndarray:
        """Zero-copy read-only FP64 NumPy view `(total_nodes, 7)` directly over Rust state."""
        return _wrap_ro_f64_view(self._lib.fg_world_poses_ptr(self._require_handle()), (self._info.total_nodes, 7), owner=self)

    @property
    def vels(self) -> np.ndarray:
        """Zero-copy read-only FP64 NumPy view `(total_nodes, 6)` directly over Rust state."""
        return _wrap_ro_f64_view(self._lib.fg_world_vels_ptr(self._require_handle()), (self._info.total_nodes, 6), owner=self)

    @property
    def tensions(self) -> np.ndarray:
        """Zero-copy read-only FP64 NumPy view `(num_tendons,)` directly over Rust state."""
        return _wrap_ro_f64_view(self._lib.fg_world_tensions_ptr(self._require_handle()), (self._info.num_tendons,), owner=self)

    @property
    def contact_normals(self) -> np.ndarray:
        """Zero-copy read-only FP64 NumPy view `(num_contact_sites,)` directly over Rust state."""
        return _wrap_ro_f64_view(
            self._lib.fg_world_contact_normals_ptr(self._require_handle()),
            (self._info.num_contact_sites,),
            owner=self,
        )

    def get_state_into(self, poses: np.ndarray, vels: np.ndarray) -> None:
        h = self._require_handle()
        rc = self._lib.fg_world_get_state(
            h,
            _f64_ptr(poses),
            as_c_size_t(poses.size, "poses.size"),
            _f64_ptr(vels),
            as_c_size_t(vels.size, "vels.size"),
        )
        _check_rc(self._lib, rc, "fg_world_get_state")

    def get_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Copy out `(poses [D, 7], vels [D, 6])` via `fg_world_get_state`."""
        n = self._info.total_nodes
        poses = np.empty((n, 7), dtype=np.float64)
        vels = np.empty((n, 6), dtype=np.float64)
        self.get_state_into(poses, vels)
        return poses, vels

    def reset(self) -> None:
        _check_rc(self._lib, self._lib.fg_world_reset(self._require_handle()), "fg_world_reset")

    def _set_targets_via(self, symbol: str, targets: np.ndarray | list[float], *, required: bool = False) -> None:
        h = self._require_handle()
        arr = np.ascontiguousarray(targets, dtype=np.float64).reshape(-1)
        fn = require_symbol(self._lib, symbol) if required else getattr(self._lib, symbol)
        _check_rc(self._lib, fn(h, _f64_ptr(arr), as_c_size_t(arr.size, "targets.size")), symbol)

    def set_targets(self, targets: np.ndarray | list[float]) -> None:
        self._set_targets_via("fg_world_set_targets", targets)

    def set_targets_by_actuator_id(self, targets: np.ndarray | list[float]) -> None:
        """Set targets ordered by canonical `actuator_id` across both tendons and joints."""
        self._set_targets_via("fg_world_set_targets_by_actuator_id", targets, required=True)

    def set_tendon_targets(self, targets: np.ndarray | list[float]) -> None:
        self._set_targets_via("fg_world_set_tendon_targets", targets)

    def set_joint_targets(self, targets: np.ndarray | list[float]) -> None:
        self._set_targets_via("fg_world_set_joint_targets", targets)

    def get_act_state_into(self, out: np.ndarray) -> None:
        h = self._require_handle()
        if out.size == 0:
            return
        fn = require_symbol(self._lib, "fg_world_get_act_state_into")
        _check_rc(self._lib, fn(h, _f64_ptr(out), as_c_size_t(out.size, "out.size")), "fg_world_get_act_state_into")

    def get_act_state(self) -> np.ndarray:
        """Copy `[num_total_actuators, 3]` `(pos, vel, load)` in canonical `actuator_id` order."""
        out = np.empty((self._info.num_total_actuators, 3), dtype=np.float64)
        self.get_act_state_into(out)
        return out

    def get_contact_summary_into(self, out: np.ndarray) -> None:
        h = self._require_handle()
        fn = require_symbol(self._lib, "fg_world_get_contact_summary_into")
        _check_rc(self._lib, fn(h, _f64_ptr(out), as_c_size_t(7, "summary.size")), "fg_world_get_contact_summary_into")

    def get_contact_summary(self) -> np.ndarray:
        """Copy 7D summary `[vx, vy, wz, wall_conf, wall_side, drag, slip]`."""
        out = np.empty((7,), dtype=np.float64)
        self.get_contact_summary_into(out)
        return out

    def step(self, dt: float, steps: int = 1) -> StepDiag:
        h = self._require_handle()
        raw = FgStepDiag()
        _check_rc(self._lib, self._lib.fg_world_step(h, as_c_size_t(steps, "steps"), float(dt), byref(raw)), "fg_world_step")
        return StepDiag(
            step_index=int(raw.step_index),
            sim_time=float(raw.sim_time),
            newton_iters=int(raw.newton_iters),
            residual_inf=float(raw.residual_inf),
            residual_l2=float(raw.residual_l2),
            line_search_alpha=float(raw.line_search_alpha),
            ccd_toi=float(raw.ccd_toi),
            active_site_contacts=int(raw.active_site_contacts),
            active_beam_contacts=int(raw.active_beam_contacts),
            active_self_contacts=int(raw.active_self_contacts),
            lcp_iters=int(raw.lcp_iters),
            lcp_residual=float(raw.lcp_residual),
            max_quat_norm_err=float(raw.max_quat_norm_err),
            failed=bool(raw.failed),
        )

    def energy_momentum(self) -> EnergyMomentum:
        h = self._require_handle()
        raw = FgEnergyMomentum()
        _check_rc(self._lib, self._lib.fg_world_get_energy_momentum(h, byref(raw)), "fg_world_get_energy_momentum")
        return EnergyMomentum(
            kinetic_energy=float(raw.kinetic_energy),
            elastic_energy=float(raw.elastic_energy),
            actuation_potential_energy=float(raw.actuation_potential_energy),
            gravity_potential_energy=float(raw.gravity_potential_energy),
            total_energy=float(raw.total_energy),
            linear_momentum=(float(raw.linear_momentum[0]), float(raw.linear_momentum[1]), float(raw.linear_momentum[2])),
            angular_momentum=(float(raw.angular_momentum[0]), float(raw.angular_momentum[1]), float(raw.angular_momentum[2])),
        )

    def export_graph_json(self) -> str:
        ptr = self._lib.fg_world_export_graph_json(self._require_handle())
        return _read_owned_cstr(self._lib, ptr, "fg_world_export_graph_json")

    def adjoint_grad(
        self,
        controls: np.ndarray,
        dt: float,
        target_poses: np.ndarray,
        weight_pos: float = 1.0,
        weight_rot: float = 0.0,
        weight_ctrl: float = 0.0,
        diff_params: list[dict[str, Any]] | str | None = None,
    ) -> AdjointGradResult:
        """Compute exact Rust IFT reverse-mode trajectory gradients `(dL/du, dL/dtheta)`."""
        h = self._require_handle()
        ctrl, tgt, n_steps, n_act, n_tracked = _validate_trajectory_inputs(controls, target_poses)
        dp_bytes, n_params = _encode_param_specs(
            diff_params,
            fallback_count_fn=lambda: len(json.loads(self.export_graph_json()).get("diff_params", [])),
        )
        out_loss = c_double(0.0)
        grad_u = np.zeros((n_steps, n_act), dtype=np.float64)
        grad_p = np.zeros((n_params,), dtype=np.float64)
        rc = self._lib.fg_world_adjoint_grad(
            h,
            _f64_ptr(ctrl),
            as_c_size_t(n_steps, "n_steps"),
            as_c_size_t(n_act, "n_act"),
            float(dt),
            _f64_ptr(tgt),
            as_c_size_t(n_tracked, "n_tracked"),
            float(weight_pos),
            float(weight_rot),
            float(weight_ctrl),
            dp_bytes,
            byref(out_loss),
            _f64_ptr(grad_u),
            _f64_ptr(grad_p),
            as_c_size_t(n_params, "n_params"),
        )
        _check_rc(self._lib, rc, "fg_world_adjoint_grad")
        return AdjointGradResult(loss=float(out_loss.value), grad_controls=grad_u, grad_params=grad_p)

    def get_diff_param(self, param_spec: dict[str, Any] | str) -> float:
        h = self._require_handle()
        p_bytes = param_spec.encode("utf-8") if isinstance(param_spec, str) else json.dumps(param_spec).encode("utf-8")
        out = c_double(0.0)
        _check_rc(self._lib, self._lib.fg_world_get_diff_param(h, p_bytes, byref(out)), "fg_world_get_diff_param")
        return float(out.value)

    def set_diff_param(
        self,
        param_spec: dict[str, Any] | str,
        value: float,
        clamp_bounds: bool = False,
    ) -> None:
        h = self._require_handle()
        p_bytes = param_spec.encode("utf-8") if isinstance(param_spec, str) else json.dumps(param_spec).encode("utf-8")
        rc = self._lib.fg_world_set_diff_param(h, p_bytes, float(value), 1 if clamp_bounds else 0)
        _check_rc(self._lib, rc, "fg_world_set_diff_param")

    def set_env_params(
        self,
        *,
        mass_scale: float | None = None,
        mu_scale: float | None = None,
        rolling_scale: float | None = None,
        clutch_drag_nm: float | None = None,
    ) -> None:
        """Apply per-world domain randomization multipliers and clutch drag in-place."""
        h = self._require_handle()
        fn = require_symbol(self._lib, "fg_world_set_env_params")
        rc = fn(
            h,
            float(mass_scale) if mass_scale is not None else -1.0,
            float(mu_scale) if mu_scale is not None else -1.0,
            float(rolling_scale) if rolling_scale is not None else -1.0,
            float(clutch_drag_nm) if clutch_drag_nm is not None else 0.0,
            1 if clutch_drag_nm is not None else 0,
        )
        _check_rc(self._lib, rc, "fg_world_set_env_params")


# ---------------------------------------------------------------------------
# Pure-Rust 6-DOF ROM Single-World & Batch Solvers
# ---------------------------------------------------------------------------
class FlexGraphRsRomSolver(_NativeHandleBase):
    """Zero-copy Python ctypes wrapper for the native pure-Rust 6-DOF Steel-Strip / Generic ROM solver."""

    _free_symbol = "fg_rom_world_free"
    _handle_label = "FgRomWorldHandle"
    _closed_msg = "FlexGraphRsRomSolver has already been closed"

    def __init__(self, handle: int, lib: ctypes.CDLL) -> None:
        self._init_handle(handle, lib)
        np_c, na_c, ns_c = c_size_t(0), c_size_t(0), c_size_t(0)
        rc = self._lib.fg_rom_world_dims(handle, byref(np_c), byref(na_c), byref(ns_c))
        if rc != 0:
            self.close()
            _check_rc(self._lib, rc, "fg_rom_world_dims")
        self.num_plates = int(np_c.value)
        self.num_actuators = int(na_c.value)
        self.num_contact_sites = int(ns_c.value)
        self.telemetry_dims = _helper_query_rom_dims(
            getattr(self._lib, "fg_rom_world_telemetry_dims", None),
            handle,
            self.num_plates,
            self.num_actuators,
            self.num_contact_sites,
        )

    @classmethod
    def _create_rom(
        cls,
        symbol: str,
        payload: str,
        *,
        rom_json: str | None = None,
        config: dict[str, Any] | str | None = None,
        fit_samples: int = 64,
        lib_path: str | Path | None = None,
        required: bool = False,
        err_label: str | None = None,
    ) -> FlexGraphRsRomSolver:
        lib = load_native_lib(lib_path)
        fn = require_symbol(lib, symbol) if required else getattr(lib, symbol)
        h = fn(
            payload.encode("utf-8"),
            rom_json.encode("utf-8") if rom_json else None,
            encode_opt_config(config),
            as_c_size_t(fit_samples, "fit_samples"),
        )
        if not h:
            raise RuntimeError(f"{err_label or symbol} failed: {last_error_message(lib)}")
        return cls(h, lib)

    @classmethod
    def from_archetype(
        cls,
        name: str = "serpworm_v9_needle",
        *,
        rom_json: str | None = None,
        config: dict[str, Any] | str | None = None,
        fit_samples: int = 64,
        lib_path: str | Path | None = None,
    ) -> FlexGraphRsRomSolver:
        return cls._create_rom(
            "fg_rom_world_create_archetype",
            name,
            rom_json=rom_json,
            config=config,
            fit_samples=fit_samples,
            lib_path=lib_path,
            err_label=f"fg_rom_world_create_archetype({name!r})",
        )

    @classmethod
    def from_json(
        cls,
        graph_json: str,
        *,
        rom_json: str | None = None,
        config: dict[str, Any] | str | None = None,
        fit_samples: int = 64,
        lib_path: str | Path | None = None,
    ) -> FlexGraphRsRomSolver:
        """Create a SerpWorm or Generic ROM world from serialized IR / `RigidFlexGraphWithRomHints` JSON."""
        return cls._create_rom(
            "fg_rom_world_create_from_json",
            graph_json,
            rom_json=rom_json,
            config=config,
            fit_samples=fit_samples,
            lib_path=lib_path,
            required=True,
        )

    @property
    def poses(self) -> np.ndarray:
        """Zero-copy read-only FP64 NumPy view `(num_plates, 7)` queried live from Rust state."""
        return _wrap_ro_f64_view(self._lib.fg_rom_world_poses_ptr(self._require_handle()), (self.num_plates, 7), owner=self)

    @property
    def vels(self) -> np.ndarray:
        """Zero-copy read-only FP64 NumPy view `(num_plates, 6)` queried live from Rust state."""
        return _wrap_ro_f64_view(self._lib.fg_rom_world_vels_ptr(self._require_handle()), (self.num_plates, 6), owner=self)

    @property
    def contact_normals(self) -> np.ndarray:
        """Zero-copy read-only FP64 NumPy view `(num_contact_sites,)` queried live from Rust state."""
        return _wrap_ro_f64_view(
            self._lib.fg_rom_world_contact_normals_ptr(self._require_handle()),
            (self.num_contact_sites,),
            owner=self,
        )

    def export_rom_json(self) -> str:
        ptr = self._lib.fg_rom_world_export_rom_json(self._require_handle())
        return _read_owned_cstr(self._lib, ptr, "fg_rom_world_export_rom_json")

    def reset(self) -> None:
        _check_rc(self._lib, self._lib.fg_rom_world_reset(self._require_handle()), "fg_rom_world_reset")

    def set_targets(self, targets: np.ndarray | list[float]) -> None:
        h = self._require_handle()
        arr = np.ascontiguousarray(targets, dtype=np.float64).reshape(-1)
        rc = self._lib.fg_rom_world_set_targets(h, _f64_ptr(arr), as_c_size_t(arr.size, "targets.size"))
        _check_rc(self._lib, rc, "fg_rom_world_set_targets")

    def step(self, dt: float = 0.001, steps: int = 1) -> RomStepDiag:
        h = self._require_handle()
        raw = FgRomStepDiag()
        rc = self._lib.fg_rom_world_step(h, as_c_size_t(steps, "steps"), float(dt), byref(raw))
        _check_rc(self._lib, rc, "fg_rom_world_step")
        return RomStepDiag(
            step_index=int(raw.step_index),
            sim_time=float(raw.sim_time),
            rebuilt_tangent=bool(raw.rebuilt_tangent),
            active_wheel_contacts=int(raw.active_wheel_contacts),
            active_bow_contacts=int(raw.active_bow_contacts),
            max_quat_norm_err=float(raw.max_quat_norm_err),
            failed=bool(raw.failed),
        )

    def make_batch(self, batch_size: int, num_threads: int = 0) -> FlexGraphRsRomBatchSolver:
        h = self._require_handle()
        b = int(batch_size)
        if b <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        bh = self._lib.fg_rom_batch_create_from_world(
            h,
            as_c_size_t(b, "batch_size"),
            as_c_size_t(num_threads, "num_threads"),
        )
        if not bh:
            raise RuntimeError(f"fg_rom_batch_create_from_world failed: {last_error_message(self._lib)}")
        return FlexGraphRsRomBatchSolver(
            bh,
            self._lib,
            b,
            self.num_plates,
            self.num_actuators,
            num_contact_sites=self.num_contact_sites,
        )

    def get_param(self, kind: str) -> float:
        h = self._require_handle()
        val = c_double(0.0)
        rc = self._lib.fg_rom_world_get_param(h, kind.encode("utf-8"), byref(val))
        _check_rc(self._lib, rc, f"fg_rom_world_get_param({kind!r})")
        return float(val.value)

    def set_param(self, kind: str, value: float) -> None:
        h = self._require_handle()
        rc = self._lib.fg_rom_world_set_param(h, kind.encode("utf-8"), float(value))
        _check_rc(self._lib, rc, f"fg_rom_world_set_param({kind!r})")

    def adjoint_grad(
        self,
        controls: np.ndarray,
        dt: float,
        target_poses: np.ndarray,
        weight_pos: float = 1000.0,
        weight_rot: float = 5.0,
        weight_ctrl: float = 0.0,
        params: list[dict[str, Any]] | str | None = None,
    ) -> AdjointGradResult:
        """Compute exact IFT reverse-mode gradients `(dL/du, dL/dtheta)` on a SerpWorm or Generic ROM world."""
        h = self._require_handle()
        ctrl, tgt, n_steps, n_act, n_tracked = _validate_trajectory_inputs(controls, target_poses)
        p_bytes, n_params = _encode_param_specs(params, empty_as_none=True)
        out_loss = c_double(0.0)
        grad_u = np.zeros((n_steps, n_act), dtype=np.float64)
        grad_p = np.zeros((n_params,), dtype=np.float64)
        rc = self._lib.fg_rom_world_adjoint_grad(
            h,
            _f64_ptr(ctrl),
            as_c_size_t(n_steps, "n_steps"),
            as_c_size_t(n_act, "n_act"),
            float(dt),
            _f64_ptr(tgt),
            as_c_size_t(n_tracked, "n_tracked"),
            float(weight_pos),
            float(weight_rot),
            float(weight_ctrl),
            p_bytes,
            byref(out_loss),
            _f64_ptr(grad_u),
            _f64_ptr(grad_p),
            as_c_size_t(n_params, "n_params"),
        )
        _check_rc(self._lib, rc, "fg_rom_world_adjoint_grad")
        return AdjointGradResult(loss=float(out_loss.value), grad_controls=grad_u, grad_params=grad_p)

    def online_sysid(
        self,
        controls: np.ndarray,
        dt: float,
        obs_poses: np.ndarray,
        params: list[dict[str, Any]] | str,
        *,
        weight_pos: float = 5000.0,
        weight_rot: float = 20.0,
        max_iters: int = 40,
        lr: float = 0.08,
    ) -> dict[str, Any]:
        """Run millisecond Online System Identification on observed trajectory poses."""
        h = self._require_handle()
        ctrl, obs, n_steps, n_act, n_tracked = _validate_trajectory_inputs(
            controls, obs_poses, poses_name="obs_poses"
        )
        p_bytes, _ = _encode_param_specs(params, require_nonempty=True)
        ptr = self._lib.fg_rom_world_online_sysid(
            h,
            _f64_ptr(ctrl),
            as_c_size_t(n_steps, "n_steps"),
            as_c_size_t(n_act, "n_act"),
            float(dt),
            _f64_ptr(obs),
            as_c_size_t(n_tracked, "n_tracked"),
            float(weight_pos),
            float(weight_rot),
            p_bytes,
            as_c_size_t(max_iters, "max_iters"),
            float(lr),
        )
        return json.loads(_read_owned_cstr(self._lib, ptr, "fg_rom_world_online_sysid"))


class FlexGraphRsRomBatchSolver(_NativeHandleBase):
    """Rayon-parallel batch wrapper for native pure-Rust SerpWorm & Generic ROM environments."""

    _free_symbol = "fg_rom_batch_free"
    _handle_label = "FgRomBatchHandle"
    _closed_msg = "FlexGraphRsRomBatchSolver has already been closed"

    def __init__(
        self,
        handle: int,
        lib: ctypes.CDLL,
        batch_size: int,
        num_plates: int,
        num_actuators: int,
        *,
        num_contact_sites: int = 0,
    ) -> None:
        b = int(batch_size)
        if b <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        self._init_handle(handle, lib)
        self.batch_size = b
        self.telemetry_dims = _helper_query_rom_dims(
            getattr(lib, "fg_rom_batch_telemetry_dims", None),
            self._handle,
            int(num_plates),
            int(num_actuators),
            int(num_contact_sites),
        )
        self.num_plates = self.telemetry_dims.n_plates
        self.num_actuators = self.telemetry_dims.n_total_actuators
        self.num_contact_sites = self.telemetry_dims.n_sites
        self.poses = np.empty((b, self.num_plates, 7), dtype=np.float64)
        self.vels = np.empty((b, self.num_plates, 6), dtype=np.float64)
        self.failed = np.zeros((b,), dtype=np.uint8)

    def reset_mask(self, mask: np.ndarray | list[bool] | None = None) -> None:
        h = self._require_handle()
        _keep, mptr = _prepare_reset_mask(mask, self.batch_size)
        _check_rc(self._lib, self._lib.fg_rom_batch_reset_mask(h, mptr), "fg_rom_batch_reset_mask")

    def step(
        self,
        dt: float = 0.001,
        substeps: int = 1,
        actions: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = self._require_handle()
        act_arr = None
        if actions is not None:
            act_arr = np.ascontiguousarray(actions, dtype=np.float64)
            if act_arr.shape != (self.batch_size, self.num_actuators):
                raise ValueError(
                    f"actions shape {act_arr.shape} != expected {(self.batch_size, self.num_actuators)}"
                )
        rc = self._lib.fg_rom_batch_step_into(
            h,
            as_c_size_t(substeps, "substeps"),
            float(dt),
            _f64_ptr(act_arr),
            _f64_ptr(self.poses),
            _f64_ptr(self.vels),
            _u8_ptr(self.failed),
        )
        _check_rc(self._lib, rc, "fg_rom_batch_step_into")
        return self.poses, self.vels, self.failed

    def get_telemetry(self) -> dict[str, np.ndarray]:
        """Copy RL telemetry buffers from all batched ROM worlds in one FFI call."""
        h = self._require_handle()
        b, d = self.batch_size, self.telemetry_dims
        ten_shape = (b, d.n_segments, 4) if d.n_segments > 0 and d.n_tendons == 4 * d.n_segments else (b, d.n_tendons)
        site_pair = d.n_plates > 0 and d.n_sites == 2 * d.n_plates
        sup_shape = (b, d.n_plates, 2) if site_pair else (b, d.n_sites)
        slip_shape = (b, d.n_plates, 2, 2) if site_pair else (b, d.n_sites, 2)
        bufs = {
            "servo": np.empty((b, d.n_tendon_servos), dtype=np.float64),
            "tension": np.empty(ten_shape, dtype=np.float64),
            "support": np.empty(sup_shape, dtype=np.float64),
            "spin": np.empty(sup_shape, dtype=np.float64),
            "slip": np.empty(slip_shape, dtype=np.float64),
            "yaw_torque": np.empty((b, d.n_joint_actuators), dtype=np.float64),
            "strip_wall": np.empty((b, d.n_segments), dtype=np.float64),
            "strip_minz": np.empty((b, d.n_segments), dtype=np.float64),
        }
        order = ("servo", "tension", "support", "spin", "slip", "yaw_torque", "strip_wall", "strip_minz")
        checked_fn = getattr(self._lib, "fg_rom_batch_get_telemetry_checked_into", None)
        if checked_fn is not None:
            args: list[Any] = [h]
            for k in order:
                args.extend((_f64_ptr(bufs[k]), as_c_size_t(bufs[k].size, f"cap_{k}")))
            rc = checked_fn(*args)
        else:
            rc = self._lib.fg_rom_batch_get_telemetry_into(h, *(_f64_ptr(bufs[k]) for k in order))
        _check_rc(self._lib, rc, "fg_rom_batch_get_telemetry")
        return bufs

    def get_extra_telemetry(self) -> dict[str, np.ndarray]:
        """Copy extended ROM states (`yaw_angles`, `ratchet_play`, `wheel_angle`, `soil_sinkage`, `memory`, wall forces, `yaw_torque_cap`)."""
        h = self._require_handle()
        fn = require_symbol(self._lib, "fg_rom_batch_get_extra_telemetry_into")
        b, d = self.batch_size, self.telemetry_dims
        bufs = {
            "yaw_angles": np.empty((b, d.n_joint_actuators), dtype=np.float64),
            "ratchet_play": np.empty((b, d.n_sites), dtype=np.float64),
            "wheel_angle": np.empty((b, d.n_sites), dtype=np.float64),
            "soil_sinkage": np.empty((b, d.n_sites), dtype=np.float64),
            "memory": np.empty((b, d.n_sites, 3), dtype=np.float64),
            "plate_wall_force": np.empty((b, d.n_plates), dtype=np.float64),
            "strip_ground_force": np.empty((b, d.n_segments), dtype=np.float64),
            "yaw_torque_cap": np.empty((b, d.n_joint_actuators), dtype=np.float64),
        }
        args: list[Any] = [h]
        for k, buf in bufs.items():
            args.extend((_f64_ptr(buf), as_c_size_t(buf.size, f"cap_{k}")))
        _check_rc(self._lib, fn(*args), "fg_rom_batch_get_extra_telemetry_into")
        return bufs

    def set_state(
        self,
        *,
        mask: np.ndarray | list[bool] | None = None,
        broadcast_single: bool = False,
        poses: np.ndarray | None = None,
        vels: np.ndarray | None = None,
        servo_pos: np.ndarray | None = None,
        servo_target: np.ndarray | None = None,
        joint_target: np.ndarray | None = None,
    ) -> None:
        """Overwrite batched ROM poses, velocities, servo states, or actuator targets (optionally masked/broadcast)."""
        h = self._require_handle()
        fn = require_symbol(self._lib, "fg_rom_batch_set_state")
        _mkeep, mask_ptr = _prepare_reset_mask(mask, self.batch_size)

        def _prep(arr_in: np.ndarray | None, tail_shape: tuple[int, ...], name: str):
            if arr_in is None:
                return None, None, 0
            arr = np.ascontiguousarray(arr_in, dtype=np.float64)
            rows = 1 if broadcast_single else self.batch_size
            expected = tail_shape if (broadcast_single and arr.shape == tail_shape) else (rows, *tail_shape)
            if arr.shape != expected:
                raise ValueError(f"{name} shape {arr.shape} != expected {(rows, *tail_shape)}")
            return arr, _f64_ptr(arr), arr.size

        d = self.telemetry_dims
        specs = (
            ("poses", poses, (d.n_plates, 7)),
            ("vels", vels, (d.n_plates, 6)),
            ("servo_pos", servo_pos, (d.n_tendon_servos,)),
            ("servo_target", servo_target, (d.n_tendon_servos,)),
            ("joint_target", joint_target, (d.n_joint_actuators,)),
        )
        keepalive: list[Any] = []
        args: list[Any] = [h, mask_ptr, 1 if broadcast_single else 0]
        for name, val, shape in specs:
            arr, ptr, sz = _prep(val, shape, name)
            keepalive.append(arr)
            args.extend((ptr, as_c_size_t(sz, f"{name}_len")))
        _check_rc(self._lib, fn(*args), "fg_rom_batch_set_state")

    def set_env_params(
        self,
        *,
        mask: np.ndarray | list[bool] | None = None,
        wheel_mu: np.ndarray | None = None,
        mass_scale: np.ndarray | None = None,
        plate_masses: np.ndarray | None = None,
        rayleigh_beta: np.ndarray | None = None,
        env_terrain: np.ndarray | None = None,
        env_dynamics: np.ndarray | None = None,
        ground_geom: np.ndarray | None = None,
        pipe_cfg: np.ndarray | None = None,
        wall_cfg: np.ndarray | None = None,
        yaw_params: np.ndarray | None = None,
        servo_params: np.ndarray | None = None,
        use_kelvin_floor: bool = False,
    ) -> None:
        """Push per-environment domain randomization & terrain/pipe/wall parameters into the ROM batch."""
        h = self._require_handle()
        fn = require_symbol(self._lib, "fg_rom_batch_set_env_params")
        b = self.batch_size
        _mkeep, mask_ptr = _prepare_reset_mask(mask, b)
        keepalive: list[np.ndarray] = []

        def _prep(arr_in: np.ndarray | None, cols: int, name: str):
            if arr_in is None:
                return None
            arr = np.ascontiguousarray(arr_in, dtype=np.float64)
            if cols == 1 and (arr.shape == (b,) or (arr.ndim == 3 and arr.shape[0] == b and arr.size == b)):
                arr = arr.reshape(b, 1)
            elif arr.shape != (b, cols):
                raise ValueError(f"{name} shape {arr.shape} != expected {(b, cols)}")
            keepalive.append(arr)
            return _f64_ptr(arr)

        rc = fn(
            h,
            mask_ptr,
            _prep(wheel_mu, 1, "wheel_mu"),
            _prep(mass_scale, 1, "mass_scale"),
            _prep(plate_masses, self.num_plates, "plate_masses"),
            _prep(rayleigh_beta, 1, "rayleigh_beta"),
            _prep(env_terrain, 5, "env_terrain"),
            _prep(env_dynamics, 8, "env_dynamics"),
            _prep(ground_geom, 5, "ground_geom"),
            _prep(pipe_cfg, 12, "pipe_cfg"),
            _prep(wall_cfg, 5, "wall_cfg"),
            _prep(yaw_params, 4, "yaw_params"),
            _prep(servo_params, 2, "servo_params"),
            1 if use_kelvin_floor else 0,
        )
        _check_rc(self._lib, rc, "fg_rom_batch_set_env_params")


# ---------------------------------------------------------------------------
# Vectorized Full-FEM Rayon Batch Solver (FgBatchHandle)
# ---------------------------------------------------------------------------
class FlexGraphRsBatchSolver(_NativeHandleBase):
    """Vectorized Rayon multi-environment wrapper over `FgBatchHandle` with preallocated NumPy buffers."""

    _free_symbol = "fg_batch_destroy"
    _handle_label = "FgBatchHandle"
    _closed_msg = "FlexGraphRsBatchSolver has already been closed/destroyed"

    def __init__(self, handle: int, lib: ctypes.CDLL) -> None:
        self._init_handle(handle, lib)
        nb, na, nbeams = c_size_t(), c_size_t(), c_size_t()
        rc = lib.fg_batch_dims(handle, byref(nb), byref(na), byref(nbeams))
        if rc != 0:
            self.close()
            _check_rc(lib, rc, "fg_batch_dims")
        self.batch_size = int(lib.fg_batch_size(handle))
        self.num_bodies = int(nb.value)
        self.num_actuators = int(na.value)
        self.num_beams = int(nbeams.value)
        self.total_nodes = int(lib.fg_batch_total_nodes(handle))

        # Preallocated contiguous FP64/uint8 output buffers populated in-place by Rust Rayon threads
        self.poses = np.empty((self.batch_size, self.num_bodies, 7), dtype=np.float64)
        self.vels = np.empty((self.batch_size, self.num_bodies, 6), dtype=np.float64)
        self.act_state = np.empty((self.batch_size, self.num_actuators, 3), dtype=np.float64)
        self.contact_summary = np.empty((self.batch_size, 7), dtype=np.float64)
        self.failed = np.zeros((self.batch_size,), dtype=np.uint8)

    @classmethod
    def from_json(
        cls,
        graph_json: str,
        batch_size: int,
        dt: float,
        num_threads: int = 0,
        config: dict | str | None = None,
        lib_path: str | Path | None = None,
        *,
        cdll: ctypes.CDLL | None = None,
    ) -> FlexGraphRsBatchSolver:
        b = int(batch_size)
        if b <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        lib = cdll if cdll is not None else load_native_lib(lib_path)
        if config is None:
            h = lib.fg_batch_create_from_json(
                graph_json.encode("utf-8"),
                as_c_size_t(b, "batch_size"),
                float(dt),
                as_c_size_t(num_threads, "num_threads"),
            )
        else:
            h = lib.fg_batch_create_from_json_with_config(
                graph_json.encode("utf-8"),
                encode_opt_config(config),
                as_c_size_t(b, "batch_size"),
                float(dt),
                as_c_size_t(num_threads, "num_threads"),
            )
        return cls(h, lib)

    @classmethod
    def from_archetype(
        cls,
        archetype_name: str,
        batch_size: int,
        dt: float,
        num_threads: int = 0,
        config: dict | str | None = None,
        lib_path: str | Path | None = None,
    ) -> FlexGraphRsBatchSolver:
        b = int(batch_size)
        if b <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        lib = load_native_lib(lib_path)
        h = lib.fg_batch_create_archetype(
            archetype_name.encode("utf-8"),
            encode_opt_config(config),
            as_c_size_t(b, "batch_size"),
            float(dt),
            as_c_size_t(num_threads, "num_threads"),
        )
        return cls(h, lib)

    def reset_mask(self, mask: np.ndarray | list[bool] | None = None) -> None:
        h = self._require_handle()
        _keep, mptr = _prepare_reset_mask(mask, self.batch_size)
        _check_rc(self._lib, self._lib.fg_batch_reset_mask(h, mptr), "fg_batch_reset_mask")

    def step(
        self,
        substeps: int = 1,
        actions: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Step all `B` environments in parallel via Rayon and populate preallocated NumPy arrays."""
        h = self._require_handle()
        act_arr = None
        if actions is not None:
            act_arr = np.ascontiguousarray(actions, dtype=np.float64)
            if act_arr.shape != (self.batch_size, self.num_actuators):
                raise ValueError(
                    f"actions shape {act_arr.shape} != expected {(self.batch_size, self.num_actuators)}"
                )
        rc = self._lib.fg_batch_step_into(
            h,
            as_c_size_t(substeps, "substeps"),
            _f64_ptr(act_arr),
            _f64_ptr(self.poses),
            _f64_ptr(self.vels),
            _f64_ptr(self.act_state),
            _f64_ptr(self.contact_summary),
            _u8_ptr(self.failed),
        )
        _check_rc(self._lib, rc, "fg_batch_step_into")
        return self.poses, self.vels, self.act_state, self.contact_summary, self.failed

    def get_all_nodes_into(self, all_poses: np.ndarray, all_vels: np.ndarray) -> None:
        h = self._require_handle()
        rc = self._lib.fg_batch_get_all_nodes_into(h, _f64_ptr(all_poses), _f64_ptr(all_vels))
        _check_rc(self._lib, rc, "fg_batch_get_all_nodes_into")

    def get_all_nodes(self) -> tuple[np.ndarray, np.ndarray]:
        """Copy all nodes `(B, total_nodes, 7)` and `(B, total_nodes, 6)` including beam interior nodes."""
        all_poses = np.empty((self.batch_size, self.total_nodes, 7), dtype=np.float64)
        all_vels = np.empty((self.batch_size, self.total_nodes, 6), dtype=np.float64)
        self.get_all_nodes_into(all_poses, all_vels)
        return all_poses, all_vels

    def get_site_normals_into(self, out: np.ndarray) -> bool:
        """Populate per-site contact normal forces `[B, num_sites]` in place; returns False if symbol unavailable."""
        h = self._require_handle()
        if out.size == 0 or not hasattr(self._lib, "fg_batch_get_site_normals_into"):
            return False
        rc = self._lib.fg_batch_get_site_normals_into(h, _f64_ptr(out), as_c_size_t(out.size, "out.size"))
        return rc == 0

    def get_site_normals(self, num_sites: int) -> np.ndarray:
        """Copy per-site contact normal forces `[B, num_sites]` from Rust batch worlds."""
        h = self._require_handle()
        ns = int(num_sites)
        if ns < 0:
            raise ValueError(f"num_sites must be >= 0, got {num_sites}")
        out = np.empty((self.batch_size, ns), dtype=np.float64)
        if ns == 0:
            return out
        fn = require_symbol(self._lib, "fg_batch_get_site_normals_into")
        _check_rc(
            self._lib,
            fn(h, _f64_ptr(out), as_c_size_t(out.size, "out.size")),
            "fg_batch_get_site_normals_into",
        )
        return out

    def set_env_params(
        self,
        *,
        mask: np.ndarray | list[bool] | None = None,
        mass_scale: np.ndarray | list[float] | float | None = None,
        mu_scale: np.ndarray | list[float] | float | None = None,
        rolling_scale: np.ndarray | list[float] | float | None = None,
        clutch_drag_nm: np.ndarray | list[float] | float | None = None,
    ) -> None:
        """Apply per-environment domain randomization multipliers and clutch drag in-place."""
        h = self._require_handle()
        fn = require_symbol(self._lib, "fg_batch_set_env_params")
        _keep_m, mptr = _prepare_reset_mask(mask, self.batch_size)

        def _prep_1d(val: np.ndarray | list[float] | float | None, name: str):
            if val is None:
                return None, None
            if np.isscalar(val):
                arr = np.full((self.batch_size,), float(val), dtype=np.float64)
            else:
                arr = np.ascontiguousarray(val, dtype=np.float64)
                if arr.shape != (self.batch_size,):
                    raise ValueError(f"{name} shape {arr.shape} != {(self.batch_size,)}")
            return arr, _f64_ptr(arr)

        _k_ms, ms_ptr = _prep_1d(mass_scale, "mass_scale")
        _k_mu, mu_ptr = _prep_1d(mu_scale, "mu_scale")
        _k_rl, rl_ptr = _prep_1d(rolling_scale, "rolling_scale")
        _k_cd, cd_ptr = _prep_1d(clutch_drag_nm, "clutch_drag_nm")
        rc = fn(h, mptr, ms_ptr, mu_ptr, rl_ptr, cd_ptr)
        _check_rc(self._lib, rc, "fg_batch_set_env_params")
