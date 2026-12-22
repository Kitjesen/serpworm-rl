"""Plug-and-play Pure-Pursuit + Stanley + curvature-feedforward path tracker for SerpWorm-RL.

Converts any preset 2D trajectory or analytical pipe centerline into smooth
low-level velocity commands ``[vx_cmd (m/s), wz_cmd (rad/s), stop_flag]``
consumed directly by trained autonomous policies (EstNet / FlexWM).

Coordinate convention (matching ``GPUCore`` / ``RomCore`` / ``AutonomousPhaseEnv``):
  - Robot starts centered near ``(0, 0)`` facing ``-X`` (``psi = pi``, plate 9 = head, plate 0 = tail).
  - Right-handed ``+Z`` yaw rate ``wz > 0`` rotates forward vector counter-clockwise
    (from ``-X`` toward ``-Y``); ``wz < 0`` rotates clockwise (from ``-X`` toward ``+Y``).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import math
import numpy as np
import torch

from serpworm.physics.pipe_geometry import (
    PIPE_TYPE_BEND90,
    PIPE_TYPE_L_DUCT,
    PIPE_TYPE_SCURVE,
    PIPE_TYPE_STRAIGHT,
    PIPE_TYPE_TAPER,
    PIPE_TYPE_TRIPLE_WAVE,
    PIPE_TYPE_UTURN,
    PIPE_TYPE_Z_DUCT,
)

__all__ = [
    'PresetPath',
    'PathTrackerConfig',
    'PathTracker',
    'BatchPathTracker',
    'robot_pose_2d',
    'make_v2_tracker_config',
    'path_from_waypoints',
    'path_from_pipe_cfg',
    'make_scurve_path',
    'make_uturn_path',
    'make_z_path',
    'make_figure8_path',
    'make_circle_path',
]


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _resample_polyline(points: np.ndarray, ds: float = 0.01, closed: bool = False) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
        raise ValueError(f'Expected [M>=2, 2] waypoints, got shape {pts.shape}')
    if closed and np.linalg.norm(pts[-1] - pts[0]) > 1e-6:
        pts = np.vstack((pts, pts[0:1]))

    # Remove consecutive duplicates
    diffs = np.diff(pts, axis=0)
    segl = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate(([True], segl > 1e-7))
    pts = pts[keep]
    if pts.shape[0] < 2:
        raise ValueError('Path waypoints collapsed to fewer than 2 distinct points')

    segl = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s_raw = np.concatenate(([0.0], np.cumsum(segl)))
    total_len = float(s_raw[-1])
    n_samples = max(2, int(round(total_len / max(ds, 1e-3))) + 1)
    s_u = np.linspace(0.0, total_len, n_samples, dtype=np.float64)
    if closed and n_samples > 2:
        s_u = s_u[:-1]
    rx = np.interp(s_u, s_raw, pts[:, 0])
    ry = np.interp(s_u, s_raw, pts[:, 1])
    return np.column_stack((rx, ry))


def _round_polyline_corners(points: np.ndarray, corner_radius: float, arc_pts: int = 12) -> np.ndarray:
    """Replace sharp vertices with C1 circular arcs of radius ``corner_radius`` (when feasible)."""
    pts = np.asarray(points, dtype=np.float64)
    if corner_radius <= 1e-4 or pts.shape[0] < 3:
        return pts
    out = [pts[0]]
    for i in range(1, pts.shape[0] - 1):
        p_prev, p_cur, p_next = pts[i - 1], pts[i], pts[i + 1]
        v_in = p_cur - p_prev
        v_out = p_next - p_cur
        l_in = float(np.linalg.norm(v_in))
        l_out = float(np.linalg.norm(v_out))
        if l_in < 1e-6 or l_out < 1e-6:
            out.append(p_cur)
            continue
        u_in = v_in / l_in
        u_out = v_out / l_out
        cos_turn = float(np.clip(np.dot(u_in, u_out), -1.0, 1.0))
        turn = math.acos(cos_turn)
        if turn < 0.08 or turn > math.pi - 0.08:
            out.append(p_cur)
            continue
        trim = min(corner_radius * math.tan(0.5 * turn), 0.45 * min(l_in, l_out))
        r_eff = trim / max(math.tan(0.5 * turn), 1e-6)
        p_start = p_cur - u_in * trim
        p_end = p_cur + u_out * trim
        cross_z = float(u_in[0] * u_out[1] - u_in[1] * u_out[0])
        sgn = 1.0 if cross_z >= 0.0 else -1.0
        n_in = np.array([-sgn * u_in[1], sgn * u_in[0]], dtype=np.float64)
        center = p_start + n_in * r_eff
        a0 = math.atan2(p_start[1] - center[1], p_start[0] - center[0])
        a1 = math.atan2(p_end[1] - center[1], p_end[0] - center[0])
        da = _wrap_pi(a1 - a0)
        angles = a0 + np.linspace(0.0, da, max(4, arc_pts))
        for a in angles:
            out.append(np.array([center[0] + r_eff * math.cos(a), center[1] + r_eff * math.sin(a)], dtype=np.float64))
    out.append(pts[-1])
    return np.asarray(out, dtype=np.float64)


@dataclass(frozen=True)
class PresetPath:
    """Uniformly arc-length-parameterized 2D reference trajectory."""

    name: str
    waypoints: np.ndarray   # [M, 2] meters
    arc_s: np.ndarray       # [M] cumulative arc length (m)
    tangents: np.ndarray    # [M, 2] unit tangent vectors
    curvature: np.ndarray   # [M] signed curvature (1/m; >0 CCW, <0 CW)
    closed: bool = False
    ds: float = 0.01

    @property
    def total_length_m(self) -> float:
        return float(self.arc_s[-1]) if len(self.arc_s) > 0 else 0.0


def path_from_waypoints(
    points: np.ndarray | Sequence[Sequence[float]],
    name: str = 'custom',
    *,
    ds: float = 0.01,
    closed: bool = False,
    corner_radius: float = 0.0,
    smooth_kappa_window: int = 9,
) -> PresetPath:
    """Build a uniformly resampled ``PresetPath`` from arbitrary 2D waypoints."""
    raw = np.asarray(points, dtype=np.float64)
    if corner_radius > 0.0 and not closed:
        raw = _round_polyline_corners(raw, corner_radius=corner_radius)
    wp = _resample_polyline(raw, ds=ds, closed=closed)
    m = wp.shape[0]
    if closed:
        d_next = np.roll(wp, -1, axis=0) - wp
        d_prev = wp - np.roll(wp, 1, axis=0)
        t_raw = d_next + d_prev
        segl = np.linalg.norm(d_next, axis=1)
        arc_s = np.concatenate(([0.0], np.cumsum(segl[:-1])))
    else:
        diffs = np.diff(wp, axis=0)
        segl = np.linalg.norm(diffs, axis=1)
        arc_s = np.concatenate(([0.0], np.cumsum(segl)))
        t_raw = np.empty_like(wp)
        t_raw[1:-1] = wp[2:] - wp[:-2]
        t_raw[0] = wp[1] - wp[0]
        t_raw[-1] = wp[-1] - wp[-2]

    t_norm = np.linalg.norm(t_raw, axis=1, keepdims=True).clip(min=1e-9)
    tangents = t_raw / t_norm

    psi = np.unwrap(np.arctan2(tangents[:, 1], tangents[:, 0]))
    if closed:
        dpsi = np.empty(m, dtype=np.float64)
        for i in range(m):
            ip = (i + 1) % m
            im = (i - 1) % m
            dpsi[i] = _wrap_pi(psi[ip] - psi[im]) / max(2.0 * ds, 1e-6)
    else:
        dpsi = np.gradient(psi, np.maximum(arc_s, np.arange(m) * 1e-6))

    if smooth_kappa_window > 1 and m >= smooth_kappa_window:
        k = int(smooth_kappa_window) | 1
        kernel = np.ones(k, dtype=np.float64) / float(k)
        if closed:
            pad = k // 2
            ext = np.concatenate((dpsi[-pad:], dpsi, dpsi[:pad]))
            kappa = np.convolve(ext, kernel, mode='valid')
        else:
            pad = k // 2
            ext = np.pad(dpsi, (pad, pad), mode='edge')
            kappa = np.convolve(ext, kernel, mode='valid')
    else:
        kappa = dpsi

    return PresetPath(
        name=name,
        waypoints=wp,
        arc_s=arc_s,
        tangents=tangents,
        curvature=kappa,
        closed=closed,
        ds=float(ds),
    )


def path_from_pipe_cfg(
    pipe_cfg: Sequence[float] | np.ndarray,
    name: str = 'pipe',
    *,
    start_xy: tuple[float, float] | None = (-0.45, 0.0),
    ds: float = 0.01,
    exit_extend_m: float = 0.25,
) -> PresetPath:
    """Build the exact analytical 2D centerline ``PresetPath`` for any of the 8 ``pipe_cfg`` types."""
    pc = np.asarray(pipe_cfg, dtype=np.float64)
    pt = int(round(pc[0]))
    y0, r_in, x_en, x_b, R_b, ang, sgn, L_ex = (
        float(pc[1]),
        float(pc[2]),
        float(pc[3]),
        float(pc[4]),
        float(pc[5]),
        float(pc[6]),
        1.0 if pc[7] >= 0.0 else -1.0,
        float(pc[8]),
    )

    pts: list[tuple[float, float]] = []
    if start_xy is not None:
        sx, sy = float(start_xy[0]), float(start_xy[1])
        pts.append((sx, sy))
        if sx > x_en + 0.12:
            pts.append((x_en + 0.08, y0))

    if pt == PIPE_TYPE_STRAIGHT:
        pts.extend([(x_en, y0), (x_b - exit_extend_m, y0)])
        return path_from_waypoints(pts, name=name, ds=ds, corner_radius=0.10)

    if pt == PIPE_TYPE_BEND90:
        pts.extend([(x_en, y0), (x_b, y0)])
        cy = y0 + sgn * R_b
        for a in np.linspace(0.0, 0.5 * math.pi, 48)[1:]:
            pts.append((x_b - R_b * math.sin(a), cy - sgn * R_b * math.cos(a)))
        pts.append((x_b - R_b, cy + sgn * (L_ex + exit_extend_m)))
        return path_from_waypoints(pts, name=name, ds=ds)

    if pt == PIPE_TYPE_SCURVE:
        phi = max(0.1, min(0.5 * math.pi, ang))
        dx_a = R_b * math.sin(phi)
        dy_a = R_b * (1.0 - math.cos(phi))
        c1y = y0 + sgn * R_b
        c2x = x_b - 2.0 * dx_a
        c2y = y0 + sgn * (2.0 * dy_a - R_b)
        pts.extend([(x_en, y0), (x_b, y0)])
        for a in np.linspace(0.0, phi, 32)[1:]:
            pts.append((x_b - R_b * math.sin(a), c1y - sgn * R_b * math.cos(a)))
        for a in np.linspace(phi, 0.0, 32)[1:]:
            pts.append((c2x + R_b * math.sin(a), c2y + sgn * R_b * math.cos(a)))
        pts.append((c2x - L_ex - exit_extend_m, y0 + sgn * 2.0 * dy_a))
        return path_from_waypoints(pts, name=name, ds=ds)

    if pt == PIPE_TYPE_L_DUCT:
        pts.extend([(x_en, y0), (x_b, y0), (x_b, y0 + sgn * (L_ex + exit_extend_m))])
        # Smooth corner radius inside the duct square intersection so lookahead turns smoothly
        return path_from_waypoints(pts, name=name, ds=ds, corner_radius=max(0.08, 0.90 * r_in))

    if pt == PIPE_TYPE_UTURN:
        cy = y0 + sgn * R_b
        pts.extend([(x_en, y0), (x_b, y0)])
        for a in np.linspace(0.0, math.pi, 72)[1:]:
            pts.append((x_b - R_b * math.sin(a), cy - sgn * R_b * math.cos(a)))
        pts.append((x_b + L_ex + exit_extend_m, y0 + 2.0 * sgn * R_b))
        return path_from_waypoints(pts, name=name, ds=ds)

    if pt == PIPE_TYPE_TAPER:
        L_tap = max(R_b, 0.10)
        pts.extend([(x_en, y0), (x_b - L_tap - L_ex - exit_extend_m, y0)])
        return path_from_waypoints(pts, name=name, ds=ds, corner_radius=0.10)

    if pt == PIPE_TYPE_Z_DUCT:
        L_mid = max(R_b, 0.50)
        pts.extend([
            (x_en, y0),
            (x_b, y0),
            (x_b, y0 + sgn * L_mid),
            (x_b - L_ex - exit_extend_m, y0 + sgn * L_mid),
        ])
        return path_from_waypoints(pts, name=name, ds=ds, corner_radius=max(0.08, 0.90 * r_in))

    if pt == PIPE_TYPE_TRIPLE_WAVE:
        phi = max(0.1, min(1.35, ang))
        dx_a = R_b * math.sin(phi)
        dy_a = R_b * (1.0 - math.cos(phi))
        c1y = y0 + sgn * R_b
        c2x = x_b - 2.0 * dx_a
        c2y = y0 + sgn * (2.0 * dy_a - R_b)
        c3x = x_b - 4.0 * dx_a
        c3y = y0 + sgn * R_b
        pts.extend([(x_en, y0), (x_b, y0)])
        for a in np.linspace(0.0, phi, 28)[1:]:
            pts.append((x_b - R_b * math.sin(a), c1y - sgn * R_b * math.cos(a)))
        for a in np.linspace(phi, -phi, 48)[1:]:
            pts.append((c2x + R_b * math.sin(a), c2y + sgn * R_b * math.cos(a)))
        for a in np.linspace(-phi, 0.0, 28)[1:]:
            pts.append((c3x - R_b * math.sin(a), c3y - sgn * R_b * math.cos(a)))
        pts.append((c3x - L_ex - exit_extend_m, y0))
        return path_from_waypoints(pts, name=name, ds=ds)

    # Off / open straight forward line
    sx = -0.45 if start_xy is None else float(start_xy[0])
    sy = 0.0 if start_xy is None else float(start_xy[1])
    return path_from_waypoints([(sx, sy), (sx - 3.0, sy)], name=name, ds=ds)


def make_scurve_path(
    length_m: float = 3.2,
    amplitude_m: float = 0.55,
    cycles: float = 1.0,
    start_x: float = -0.45,
    ds: float = 0.01,
    name: str = 'open_scurve',
) -> PresetPath:
    """Open-floor sinusoidal S-curve slalom trajectory starting along -X."""
    u = np.linspace(0.0, 1.0, 240)
    x = start_x - u * length_m
    ease = 0.5 * (1.0 - np.cos(math.pi * np.minimum(1.0, u / 0.20)))
    y = amplitude_m * np.sin(2.0 * math.pi * cycles * u) * ease
    return path_from_waypoints(np.column_stack((x, y)), name=name, ds=ds)


def make_uturn_path(
    straight_m: float = 0.90,
    radius_m: float = 0.65,
    turn_sgn: float = +1.0,
    start_x: float = -0.45,
    ds: float = 0.01,
    name: str = 'open_uturn',
) -> PresetPath:
    """Open-floor 180-deg U-turn trajectory starting along -X."""
    sgn = 1.0 if turn_sgn >= 0.0 else -1.0
    xb = start_x - straight_m
    cy = sgn * radius_m
    pts = [(start_x, 0.0), (xb, 0.0)]
    for a in np.linspace(0.0, math.pi, 72)[1:]:
        pts.append((xb - radius_m * math.sin(a), cy - sgn * radius_m * math.cos(a)))
    pts.append((start_x, 2.0 * sgn * radius_m))
    return path_from_waypoints(pts, name=name, ds=ds)


def make_z_path(
    arm_in_m: float = 0.85,
    mid_m: float = 0.95,
    arm_out_m: float = 1.05,
    turn_sgn: float = +1.0,
    corner_radius: float = 0.22,
    start_x: float = -0.45,
    ds: float = 0.01,
    name: str = 'open_z_path',
) -> PresetPath:
    """Open-floor double-90-deg Z-shaped waypoint path."""
    sgn = 1.0 if turn_sgn >= 0.0 else -1.0
    xc = start_x - arm_in_m
    pts = [
        (start_x, 0.0),
        (xc, 0.0),
        (xc, sgn * mid_m),
        (xc - arm_out_m, sgn * mid_m),
    ]
    return path_from_waypoints(pts, name=name, ds=ds, corner_radius=corner_radius)


def make_figure8_path(
    radius_m: float = 0.75,
    start_x: float = -0.45,
    ds: float = 0.01,
    name: str = 'open_figure8',
) -> PresetPath:
    """Closed smooth figure-8 (two tangent circles) entering exactly tangent to -X at ``(start_x, 0)``."""
    # Loop 1: CW circle centered at (start_x, +R), passing through (start_x, 0) heading along -X
    a1 = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    x1 = start_x - radius_m * np.sin(a1)
    y1 = radius_m * (1.0 - np.cos(a1))
    # Loop 2: CCW circle centered at (start_x, -R), passing through (start_x, 0) heading along -X
    a2 = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    x2 = start_x - radius_m * np.sin(a2)
    y2 = -radius_m * (1.0 - np.cos(a2))
    pts = np.vstack((np.column_stack((x1, y1)), np.column_stack((x2, y2))))
    return path_from_waypoints(pts, name=name, ds=ds, closed=True)


def make_circle_path(
    radius_m: float = 0.80,
    turn_sgn: float = +1.0,
    start_x: float = -0.45,
    ds: float = 0.01,
    name: str = 'open_circle',
) -> PresetPath:
    """Closed circular loop tangent to -X at ``(start_x, 0)``."""
    sgn = 1.0 if turn_sgn >= 0.0 else -1.0
    cy = sgn * radius_m
    a = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
    x = start_x - radius_m * np.sin(a)
    y = cy - sgn * radius_m * np.cos(a)
    return path_from_waypoints(np.column_stack((x, y)), name=name, ds=ds, closed=True)


def _resolve_num_plates(arr_plates: int, num_plates: int | None) -> int:
    if num_plates is not None:
        return int(num_plates)
    return int(arr_plates) if arr_plates in (6, 8, 10, 12, 14, 16) else 10


def robot_pose_2d(
    x_plates: np.ndarray | torch.Tensor,
    head_weight: float = 0.65,
    num_plates: int | None = None,
    front_heading_weight: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract front-weighted 2D position ``(x, y)`` and heading ``psi (rad)`` from plate poses ``[..., Np, >=3]``.

    Using a front-weighted pose responds promptly when the head enters a sharp corner
    without over-reacting to single-plate gait yaw ripple.
    """
    arr = x_plates.detach().cpu().numpy() if isinstance(x_plates, torch.Tensor) else np.asarray(x_plates, dtype=np.float64)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[None, ...]
    n_p = _resolve_num_plates(arr.shape[1], num_plates)
    p_xy = arr[:, :n_p, :2].astype(np.float64)
    p_head = p_xy[:, n_p - 1]
    p_mid = p_xy.mean(axis=1)
    pos = head_weight * p_head + (1.0 - head_weight) * p_mid

    front_tail = max(0, n_p - 4)
    fwd_front = p_xy[:, n_p - 1] - p_xy[:, front_tail]
    fwd_body = p_xy[:, n_p - 1] - p_xy[:, 0]
    fwd_front /= np.linalg.norm(fwd_front, axis=-1, keepdims=True).clip(min=1e-9)
    fwd_body /= np.linalg.norm(fwd_body, axis=-1, keepdims=True).clip(min=1e-9)
    fw = max(0.0, min(1.0, float(front_heading_weight)))
    fwd = fw * fwd_front + (1.0 - fw) * fwd_body
    psi = np.arctan2(fwd[:, 1], fwd[:, 0])
    if squeeze:
        return pos[0], float(psi[0])
    return pos, psi


def make_v2_tracker_config(
    vx_nom_m_s: float = 0.16,
    vx_min_m_s: float = 0.10,
    wz_max_rad_s: float = 0.30,
    lookahead_m: float = 0.28,
) -> PathTrackerConfig:
    """Return a tuned Pure-Pursuit + Stanley PathTrackerConfig for 6-segment PA12 v2."""
    return PathTrackerConfig(
        vx_nom_m_s=float(vx_nom_m_s),
        vx_min_m_s=float(vx_min_m_s),
        wz_max_rad_s=float(wz_max_rad_s),
        lookahead_m=float(lookahead_m),
        k_psi=0.80,
        k_cte=0.95,
        k_ff=0.95,
        k_curv_slow=0.12,
        goal_tol_m=0.10,
        head_weight=0.0,
        front_heading_weight=0.0,
        heading_filter_tau_s=0.25,
        cmd_filter_tau_s=0.0,
    )


@dataclass
class PathTrackerConfig:
    """Tuning parameters for the hybrid Pure-Pursuit + Stanley + curvature-FF controller."""

    vx_nom_m_s: float = 0.120        # Nominal cruise speed command (m/s)
    vx_min_m_s: float = 0.055        # Minimum speed command in sharp corners (m/s)
    wz_max_rad_s: float = 0.26       # Yaw angular rate command saturation (rad/s)
    lookahead_m: float = 0.22        # Short Pure-Pursuit lookahead arc distance (m, avoids chord cutting)
    k_psi: float = 1.25              # Heading error proportional gain (rad/s per rad)
    k_cte: float = 1.35              # Stanley cross-track error gain (1/s)
    k_ff: float = 0.95               # Curvature feedforward gain
    k_curv_slow: float = 0.15        # Gentle speed reduction on high curvature
    search_back_m: float = 0.15      # Monotonic local nearest-point search backward window (m)
    search_fwd_m: float = 0.85       # Monotonic local nearest-point search forward window (m)
    goal_tol_m: float = 0.08         # Arrival distance threshold for open paths (m)
    stop_at_goal: bool = True        # Assert stop_flag=1.0 upon reaching open-path goal
    head_weight: float = 0.35        # Body-centered weighting in ``robot_pose_2d`` (filters head gait sway)
    front_heading_weight: float = 0.55  # Front sub-chain weight vs spine heading (0.0 = pure spine)
    heading_filter_tau_s: float = 0.0   # Optional low-pass filter tau (s) on heading vector (0 = off)
    cmd_filter_tau_s: float = 0.0       # Optional low-pass filter tau (s) on [vx_cmd, wz_cmd] (0 = off)


class PathTracker:
    """Single-robot stateful Pure-Pursuit + Stanley path follower."""

    def __init__(self, path: PresetPath, config: PathTrackerConfig | None = None):
        self.path = path
        self.cfg = config or PathTrackerConfig()
        self._idx = 0
        self._initialized = False
        self._laps = 0
        self.arrived = False
        self._filt_fwd: np.ndarray | None = None
        self._filt_cmd: np.ndarray | None = None

    def reset(self) -> None:
        self._idx = 0
        self._initialized = False
        self._laps = 0
        self.arrived = False
        self._filt_fwd = None
        self._filt_cmd = None

    def _find_nearest_index(self, xy: np.ndarray) -> int:
        wp = self.path.waypoints
        m = wp.shape[0]
        if not self._initialized:
            d2 = np.sum((wp - xy[None, :]) ** 2, axis=1)
            idx = int(np.argmin(d2))
            self._idx = idx
            self._initialized = True
            return idx

        n_back = max(2, int(round(self.cfg.search_back_m / max(self.path.ds, 1e-4))))
        n_fwd = max(4, int(round(self.cfg.search_fwd_m / max(self.path.ds, 1e-4))))
        if self.path.closed:
            offs = np.arange(-n_back, n_fwd + 1, dtype=np.int64)
            cand = (self._idx + offs) % m
            d2 = np.sum((wp[cand] - xy[None, :]) ** 2, axis=1)
            best_pos = int(np.argmin(d2))
            new_idx = int(cand[best_pos])
            if self._idx > int(0.75 * m) and new_idx < int(0.25 * m):
                self._laps += 1
            elif self._idx < int(0.25 * m) and new_idx > int(0.75 * m):
                self._laps = max(0, self._laps - 1)
            self._idx = new_idx
            return new_idx

        lo = max(0, self._idx - n_back)
        hi = min(m, self._idx + n_fwd + 1)
        d2 = np.sum((wp[lo:hi] - xy[None, :]) ** 2, axis=1)
        self._idx = lo + int(np.argmin(d2))
        return self._idx

    def step(self, pos_xy: np.ndarray, heading_rad: float, dt_s: float = 0.06) -> tuple[np.ndarray, dict[str, float]]:
        """Compute ``cmd = [vx_cmd, wz_cmd, stop_flag]`` and tracking diagnostics for one pose."""
        xy = np.asarray(pos_xy, dtype=np.float64).reshape(2)
        p = self.path
        c = self.cfg
        psi_raw = float(heading_rad)
        dt_val = float(dt_s)
        if not (np.all(np.isfinite(xy)) and math.isfinite(psi_raw) and math.isfinite(dt_val)):
            cmd = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            diag = {
                'cte_m': 0.0,
                'heading_err_rad': 0.0,
                'lookahead_heading_err_rad': 0.0,
                'arc_s_m': float(p.arc_s[self._idx]) if len(p.arc_s) > 0 else 0.0,
                'progress_pct': 0.0,
                'arrived': 1.0 if self.arrived else 0.0,
                'lookahead_x': float(p.waypoints[self._idx, 0]) if len(p.waypoints) > 0 else 0.0,
                'lookahead_y': float(p.waypoints[self._idx, 1]) if len(p.waypoints) > 0 else 0.0,
            }
            return cmd, diag
        if c.heading_filter_tau_s > 1e-6:
            v_raw = np.array([math.cos(psi_raw), math.sin(psi_raw)], dtype=np.float64)
            if self._filt_fwd is None:
                self._filt_fwd = v_raw.copy()
            else:
                a_h = 1.0 - math.exp(-max(dt_val, 1e-4) / float(c.heading_filter_tau_s))
                self._filt_fwd = (1.0 - a_h) * self._filt_fwd + a_h * v_raw
                fn = float(np.linalg.norm(self._filt_fwd))
                if fn < 1e-6:
                    self._filt_fwd = v_raw.copy()
                else:
                    self._filt_fwd /= fn
            psi = math.atan2(float(self._filt_fwd[1]), float(self._filt_fwd[0]))
        else:
            psi = psi_raw
        m = p.waypoints.shape[0]

        idx = self._find_nearest_index(xy)
        near_xy = p.waypoints[idx]
        t_near = p.tangents[idx]
        s_now = float(p.arc_s[idx])
        past_end = 0.0
        if (not p.closed) and idx == m - 1:
            proj = float(np.dot(xy - near_xy, t_near))
            if proj > 0.0:
                past_end = proj
                near_xy = near_xy + proj * t_near
                s_now = p.total_length_m + proj
        # Signed cross-track error: >0 when robot is to the LEFT (+90 deg) of path tangent
        dx_n, dy_n = float(xy[0] - near_xy[0]), float(xy[1] - near_xy[1])
        cte = float(t_near[0] * dy_n - t_near[1] * dx_n)

        s_rem = max(0.0, p.total_length_m - s_now)
        dist_goal = float(np.linalg.norm(xy - p.waypoints[-1]))
        near_end_idx = max(0, m - max(8, int(round(0.20 / max(p.ds, 1e-4)))))
        if (
            (not p.closed)
            and c.stop_at_goal
            and (dist_goal <= c.goal_tol_m)
            and (s_rem <= max(c.goal_tol_m, 0.08))
            and (abs(cte) <= max(c.goal_tol_m, 0.15))
            and (idx >= near_end_idx)
        ):
            self.arrived = True

        if self.arrived:
            cmd = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            diag = {
                'cte_m': cte,
                'heading_err_rad': 0.0,
                'lookahead_heading_err_rad': 0.0,
                'arc_s_m': s_now,
                'progress_pct': 100.0,
                'arrived': 1.0,
                'lookahead_x': float(p.waypoints[-1, 0]),
                'lookahead_y': float(p.waypoints[-1, 1]),
            }
            return cmd, diag

        step_look = max(1, int(round(c.lookahead_m / max(p.ds, 1e-4))))
        if p.closed:
            idx_look = (idx + step_look) % m
            look_xy = p.waypoints[idx_look]
            t_look = p.tangents[idx_look]
            k_slice = p.curvature[(idx + np.arange(step_look + 1)) % m]
            kappa_look = float(p.curvature[idx_look])
        elif past_end > 0.0:
            look_xy = near_xy + c.lookahead_m * p.tangents[-1]
            t_look = p.tangents[-1]
            k_slice = np.zeros(1, dtype=np.float64)
            kappa_look = 0.0
        elif idx + step_look >= m:
            extra = max(0.0, c.lookahead_m - s_rem)
            look_xy = p.waypoints[-1] + extra * p.tangents[-1]
            t_look = p.tangents[-1]
            k_slice = p.curvature[idx:]
            kappa_look = 0.0
        else:
            idx_look = idx + step_look
            look_xy = p.waypoints[idx_look]
            t_look = p.tangents[idx_look]
            k_slice = p.curvature[idx : idx_look + 1]
            kappa_look = float(p.curvature[idx_look])

        # Pure-pursuit bearing error toward lookahead point + Stanley cross-track damping
        psi_pp = math.atan2(float(look_xy[1] - xy[1]), float(look_xy[0] - xy[0]))
        e_psi_pp = _wrap_pi(psi_pp - psi)
        psi_t = math.atan2(float(t_near[1]), float(t_near[0]))
        e_psi_tan = _wrap_pi(psi_t - psi)
        psi_l = math.atan2(float(t_look[1]), float(t_look[0]))
        e_psi_look = _wrap_pi(psi_l - psi)
        # Negative sign on cte: if robot is left of path (cte > 0), steer clockwise (wz < 0) back right
        stanley_term = math.atan2(-c.k_cte * cte, max(c.vx_nom_m_s, 0.05))

        # Curvature preview (max magnitude across [idx .. idx_look] for anticipatory slowdown)
        kappa_peak = float(np.max(np.abs(k_slice))) if len(k_slice) > 0 else 0.0
        kappa_near = 0.0 if past_end > 0.0 else float(p.curvature[idx])
        kappa_ff = 0.55 * kappa_near + 0.45 * kappa_look

        # Kinematic turn-rate feasible speed + gentle heading/curvature slowdown
        cos_slow = max(0.55, math.cos(min(abs(e_psi_tan), 1.35)))
        vx_curv = (0.90 * c.wz_max_rad_s / max(kappa_peak, 1e-3)) if kappa_peak > 1e-3 else c.vx_nom_m_s
        vx_cmd = min(c.vx_nom_m_s, vx_curv) * cos_slow / (1.0 + c.k_curv_slow * kappa_peak)
        if (not p.closed) and c.stop_at_goal and s_rem < 0.25:
            vx_cmd = min(vx_cmd, max(c.vx_min_m_s, c.vx_nom_m_s * (s_rem / 0.25)))
        vx_cmd = float(max(c.vx_min_m_s, min(c.vx_nom_m_s, vx_cmd)))

        # Stanley-dominant blend (zero circular chord-cutting bias) + local/preview curvature feedforward
        wz_raw = c.k_psi * (0.35 * e_psi_pp + 0.65 * (e_psi_tan + stanley_term)) + c.k_ff * vx_cmd * kappa_ff
        wz_cmd = float(max(-c.wz_max_rad_s, min(c.wz_max_rad_s, wz_raw)))
        if c.cmd_filter_tau_s > 1e-6:
            c_raw = np.array([vx_cmd, wz_cmd], dtype=np.float64)
            if self._filt_cmd is None:
                self._filt_cmd = c_raw
            else:
                a_c = 1.0 - math.exp(-max(dt_val, 1e-4) / float(c.cmd_filter_tau_s))
                self._filt_cmd = (1.0 - a_c) * self._filt_cmd + a_c * c_raw
            vx_cmd = float(max(c.vx_min_m_s, min(c.vx_nom_m_s, float(self._filt_cmd[0]))))
            wz_cmd = float(max(-c.wz_max_rad_s, min(c.wz_max_rad_s, float(self._filt_cmd[1]))))

        prog = (100.0 * (self._laps * p.total_length_m + s_now) / max(p.total_length_m, 1e-6))
        cmd = np.array([vx_cmd, wz_cmd, 0.0], dtype=np.float32)
        diag = {
            'cte_m': cte,
            'heading_err_rad': e_psi_tan,
            'lookahead_heading_err_rad': e_psi_look,
            'arc_s_m': s_now,
            'progress_pct': prog,
            'arrived': 0.0,
            'lookahead_x': float(look_xy[0]),
            'lookahead_y': float(look_xy[1]),
        }
        return cmd, diag

    def step_from_plates(
        self,
        x_plates: np.ndarray | torch.Tensor,
        num_plates: int | None = None,
        dt_s: float = 0.06,
    ) -> tuple[np.ndarray, dict[str, float]]:
        pos, psi = robot_pose_2d(
            x_plates,
            head_weight=self.cfg.head_weight,
            num_plates=num_plates,
            front_heading_weight=self.cfg.front_heading_weight,
        )
        return self.step(pos, float(psi), dt_s=dt_s)


class BatchPathTracker:
    """Vectorized manager running one ``PathTracker`` per environment in a parallel batch."""

    def __init__(self, paths: Sequence[PresetPath], configs: Sequence[PathTrackerConfig] | PathTrackerConfig | None = None):
        n = len(paths)
        if isinstance(configs, PathTrackerConfig) or configs is None:
            cfgs = [replace(configs) if configs is not None else PathTrackerConfig() for _ in range(n)]
        else:
            if len(configs) != n:
                raise ValueError(f'configs length ({len(configs)}) must match paths length ({n})')
            cfgs = [replace(c) for c in configs]
        self.trackers = [PathTracker(p, c) for p, c in zip(paths, cfgs)]

    def reset(self, mask: np.ndarray | torch.Tensor | Sequence[bool] | None = None) -> None:
        if mask is None:
            for tr in self.trackers:
                tr.reset()
            return
        m_arr = (
            mask.detach().cpu().numpy().astype(np.bool_)
            if isinstance(mask, torch.Tensor)
            else np.asarray(mask, dtype=np.bool_)
        ).reshape(-1)
        for tr, do_reset in zip(self.trackers, m_arr):
            if bool(do_reset):
                tr.reset()

    def step_from_plates(
        self,
        x_plates: np.ndarray | torch.Tensor,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        num_plates: int | None = None,
        dt_s: float = 0.06,
    ) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
        arr = x_plates.detach().cpu().numpy() if isinstance(x_plates, torch.Tensor) else np.asarray(x_plates, dtype=np.float64)
        n_p = _resolve_num_plates(arr.shape[1], num_plates)
        p_xy = arr[:, :n_p, :2].astype(np.float64)
        p_head = p_xy[:, n_p - 1]
        p_mid = p_xy.mean(axis=1)
        front_tail = max(0, n_p - 4)
        fwd_front = p_xy[:, n_p - 1] - p_xy[:, front_tail]
        fwd_body = p_xy[:, n_p - 1] - p_xy[:, 0]
        fwd_front /= np.linalg.norm(fwd_front, axis=-1, keepdims=True).clip(min=1e-9)
        fwd_body /= np.linalg.norm(fwd_body, axis=-1, keepdims=True).clip(min=1e-9)
        n = len(self.trackers)
        cmds = np.empty((n, 3), dtype=np.float32)
        ctes = np.empty(n, dtype=np.float64)
        herrs = np.empty(n, dtype=np.float64)
        lherrs = np.empty(n, dtype=np.float64)
        progs = np.empty(n, dtype=np.float64)
        arrived = np.empty(n, dtype=np.bool_)
        for i, tr in enumerate(self.trackers):
            hw_i = tr.cfg.head_weight
            fw_i = max(0.0, min(1.0, float(tr.cfg.front_heading_weight)))
            pos_i = hw_i * p_head[i] + (1.0 - hw_i) * p_mid[i]
            fwd_i = fw_i * fwd_front[i] + (1.0 - fw_i) * fwd_body[i]
            psi_i = math.atan2(float(fwd_i[1]), float(fwd_i[0]))
            c_i, d_i = tr.step(pos_i, psi_i, dt_s=dt_s)
            cmds[i] = c_i
            ctes[i] = d_i['cte_m']
            herrs[i] = d_i['heading_err_rad']
            lherrs[i] = d_i['lookahead_heading_err_rad']
            progs[i] = d_i['progress_pct']
            arrived[i] = d_i['arrived'] > 0.5
        dev = (x_plates.device if isinstance(x_plates, torch.Tensor) else 'cpu') if device is None else device
        dt = (x_plates.dtype if isinstance(x_plates, torch.Tensor) else torch.float32) if dtype is None else dtype
        cmd_t = torch.from_numpy(cmds).to(device=dev, dtype=dt)
        return cmd_t, {
            'cte_m': ctes,
            'heading_err_rad': herrs,
            'lookahead_heading_err_rad': lherrs,
            'progress_pct': progs,
            'arrived': arrived,
        }
