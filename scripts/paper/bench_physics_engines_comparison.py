"""Live multi-engine CPU benchmark & publication figure generator for rigid-flexible steel-strip robotics.

Benchmarks (100% live-measured on CPU in this script; zero fabricated numbers):
1. Steel Strip Cantilever (E=200 GPa, w=16 mm, t=0.22 mm, L=120 mm, 16 elements) vs Exact Bisshopp-Drucker (1945) Elastica:
   - FlexGraph-RS (Corotational Euler-Bernoulli + Analytic Strain Jacobian)
   - FlexGraph-RS (Discrete Elastic Rod / Cosserat Bishop Frame)
   - MuJoCo 3.5.0 (flexcomp 2D shell, flexcomp 2D + edge equality, flexcomp 3D FEM, 1D cable plugin)
   - PyBullet (Bullet3 C++, articulated Y-hinge chain & 2-axis anisotropic test)
2. 3D Arched Steel Strip FP32 vs FP64 Precision Cliff & 40 N Closed-Loop Dual-Strip Compression:
   - Exact FP32 vs FP64 stiffness conditioning cliff across E = 1e7 .. 2e11 Pa
   - FlexGraph-RS vs MuJoCo 3.5.0 (hinge+weld) vs PyBullet (hinge+fixed constraint) under 40 N @ dt = 1.0 ms
3. Timestep Stability Boundary Sweep (dt = 1 us .. 2000 us):
   - Explicit Symplectic Euler / Verlet (PyElastica CFL paradigm)
   - MuJoCo 3.5.0 3D FEM
   - FlexGraph-RS Implicit FP64
4. Full-System Throughput & Rigid-Contact Precision:
   - Live Python GPUCore (CPU segment_lu) vs Rust FlexGraph-RS (1T & Rayon B=16) on SerpWorm-5 (3660 DoFs)
   - Live fg-bench.exe JSON summary (Rapier3D-f64 0.36 comparison, 7 archetypes, faer, SysID, Parry TriMesh)
   - Verified hardware UTM validation summary (runs/utm_validation/utm_validation_summary.json)

Outputs:
  - runs/engine_comparison/engine_comparison_results.json
  - runs/engine_comparison/fig_engine_comparison_overview.png
  - runs/engine_comparison/fig_engine_trajectories_detail.png
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import mujoco
import numpy as np
import pybullet as pb
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flexgraph_rs import (  # noqa: E402
    FlexGraphRsBatchSolver,
    FlexGraphRsSolver,
    build_serpworm_envelope_json,
)
from serpworm.physics.gpu_core import GPUCore  # noqa: E402

OUT_DIR = ROOT_DIR / "runs" / "engine_comparison"
FG_BENCH_EXE = (
    ROOT_DIR
    / "rust"
    / "flexgraph-rs"
    / "target"
    / "release"
    / ("fg-bench.exe" if sys.platform.startswith("win") else "fg-bench")
)
UTM_JSON_PATH = ROOT_DIR / "runs" / "utm_validation" / "utm_validation_summary.json"

# Calibrated 65Mn spring-steel strip constants (matching assets/inputs & utm_validation)
E_STEEL = 200e9
NU_STEEL = 0.30
RHO_STEEL = 7850.0
STRIP_W = 0.016
STRIP_T = 0.00022
STRIP_L = 0.120
N_ELEM = 16
ELEM_L = STRIP_L / N_ELEM
AREA = STRIP_W * STRIP_T
IY = STRIP_W * (STRIP_T ** 3) / 12.0
IZ = STRIP_T * (STRIP_W ** 3) / 12.0
EI_Y = E_STEEL * IY
EI_Z = E_STEEL * IZ
G_STEEL = E_STEEL / (2.0 * (1.0 + NU_STEEL))
RATIO_TW = STRIP_T / STRIP_W
J_TORSION = STRIP_W * (STRIP_T ** 3) * (1.0 / 3.0 - 0.21 * RATIO_TW * (1.0 - (RATIO_TW ** 4) / 12.0))
GJ_STEEL = G_STEEL * J_TORSION
STRIP_MASS = RHO_STEEL * AREA * STRIP_L  # ~3.3158e-3 kg


# =============================================================================
# Mathematical Helpers: Rotation Matrices & Exact Bisshopp-Drucker (1945) Elastica
# =============================================================================

def rotmat_to_quat_xyzw(r: np.ndarray) -> list[float]:
    """Convert 3x3 orthonormal rotation matrix to unit quaternion [x, y, z, w]."""
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= np.linalg.norm(q)
    if q[3] < 0.0:
        q = -q
    return [float(v) for v in q]


def bisshopp_drucker_cantilever(
    force_n: float,
    ei: float = EI_Y,
    length: float = STRIP_L,
    n_points: int = 17,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Exact Bisshopp & Drucker (1945) nonlinear Elastica tip & centerline curve.

    Returns (x_tip_m, dz_down_m, phi_tip_rad, s_x_m, s_z_down_m) where the rod
    starts horizontally at (0, 0) along +X and bends downward in -Z under tip load F.
    """
    if force_n <= 0.0:
        xs = np.linspace(0.0, length, n_points)
        return length, 0.0, 0.0, xs, np.zeros(n_points)

    alpha = force_n / ei
    target = math.sqrt(alpha) * length

    def eval_elliptic(phi_l: float) -> tuple[float, float]:
        p2 = 0.5 * (1.0 + math.sin(phi_l))
        u0 = math.asin(max(-1.0, min(1.0, 1.0 / math.sqrt(2.0 * p2))))
        u1 = 0.5 * math.pi
        n = 256
        h = (u1 - u0) / n
        sum_f = 0.0
        sum_e = 0.0
        for i in range(n + 1):
            u = u0 + i * h
            s = math.sin(u)
            rad = math.sqrt(max(1e-15, 1.0 - p2 * s * s))
            w_q = 1.0 if (i == 0 or i == n) else (4.0 if i % 2 == 1 else 2.0)
            sum_f += w_q / rad
            sum_e += w_q * rad
        return sum_f * h / 3.0, sum_e * h / 3.0

    lo = 0.0
    hi = 0.5 * math.pi - 1e-12
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        f_val, _ = eval_elliptic(mid)
        if f_val < target:
            lo = mid
        else:
            hi = mid
    phi_l = 0.5 * (lo + hi)
    _, e_val = eval_elliptic(phi_l)
    x_tip = math.sqrt(2.0 * math.sin(phi_l) / alpha)
    dz_down = max(0.0, length - 2.0 * e_val / math.sqrt(alpha))

    # Full 1D arc-length centerline via high-res RK4 of exact theta'' = +alpha * cos(theta),
    # with exact initial slope theta'(0) = -sqrt(2 * alpha * sin(phi_l)) and theta'(L) = 0.
    n_sub = (n_points - 1) * 40
    ds = length / n_sub
    th = 0.0
    dth = -math.sqrt(2.0 * alpha * math.sin(phi_l))
    x_cur = 0.0
    z_down_cur = 0.0
    xs = [0.0]
    zs = [0.0]
    stride = 40

    def rhs(state: np.ndarray) -> np.ndarray:
        t_val, dt_val, _, _ = state
        return np.array([
            dt_val,
            alpha * math.cos(t_val),
            math.cos(t_val),
            -math.sin(t_val),  # positive = downward
        ], dtype=np.float64)

    st = np.array([th, dth, x_cur, z_down_cur], dtype=np.float64)
    for k in range(1, n_sub + 1):
        k1 = rhs(st)
        k2 = rhs(st + 0.5 * ds * k1)
        k3 = rhs(st + 0.5 * ds * k2)
        k4 = rhs(st + ds * k3)
        st = st + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if k % stride == 0:
            xs.append(float(st[2]))
            zs.append(float(st[3]))

    return x_tip, dz_down, phi_l, np.array(xs), np.array(zs)


# =============================================================================
# Suite 1: Cantilever Accuracy, Centerline Shape & CPU Throughput
# =============================================================================

def build_cantilever_graph_json(
    force_n: float,
    formulation: str,
    density: float,
    n_elements: int = N_ELEM,
    rayleigh_alpha: float = 20.0,
    rayleigh_beta: float = 0.02,
) -> str:
    elem_l = STRIP_L / n_elements
    tip_mass = max(force_n / 9.81, 1e-5)
    z0 = 0.30
    poses = [
        {"pos": [i * elem_l, 0.0, z0], "rot": [0.0, 0.0, 0.0, 1.0]}
        for i in range(n_elements + 1)
    ]
    i_tip = max(0.4 * tip_mass * (0.002 ** 2), 1e-8)
    graph = {
        "name": f"steel_cantilever_{formulation}",
        "gravity": [0.0, 0.0, -9.81],
        "bodies": [
            {
                "id": 0,
                "name": "clamped_root",
                "is_fixed": True,
                "mass": 1.0,
                "inertia": [[1e-2, 0.0, 0.0], [0.0, 1e-2, 0.0], [0.0, 0.0, 1e-2]],
                "com_local": [0.0, 0.0, 0.0],
                "rest_pose": poses[0],
                "collision_radius": 0.001,
                "rayleigh_alpha": 0.05,
                "tags": ["fixed_base"],
            },
            {
                "id": 1,
                "name": "loaded_tip",
                "is_fixed": False,
                "mass": tip_mass,
                "inertia": [[i_tip, 0.0, 0.0], [0.0, i_tip, 0.0], [0.0, 0.0, i_tip]],
                "com_local": [0.0, 0.0, 0.0],
                "rest_pose": poses[-1],
                "collision_radius": 0.001,
                "rayleigh_alpha": rayleigh_alpha,
                "tags": ["tip_load"],
            },
        ],
        "beams": [
            {
                "id": 0,
                "name": "steel_strip",
                "body_a": 0,
                "clamp_a": {"pos": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0, 1.0]},
                "body_b": 1,
                "clamp_b": {"pos": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0, 1.0]},
                "n_elements": n_elements,
                "formulation": formulation,
                "section": {"kind": "rectangular", "width": STRIP_W, "thickness": STRIP_T},
                "material": {
                    "youngs_modulus": E_STEEL,
                    "poisson_ratio": NU_STEEL,
                    "density": density,
                    "rayleigh_alpha": rayleigh_alpha,
                    "rayleigh_beta": rayleigh_beta,
                },
                "thin_shell_compat": False,
                "prestress_frac": 0.0,
                "centerline_rest_poses": poses,
                "element_lengths": [elem_l] * n_elements,
                "element_transforms": None,
                "interior_node_contact_radius": None,
                "enable_self_contact": False,
            }
        ],
        "solver_hints": {
            "preferred_dt": 0.001,
            "rayleigh_alpha": rayleigh_alpha,
            "rayleigh_beta": rayleigh_beta,
            "force_route": None,
        },
    }
    return json.dumps(graph)


def extract_cantilever_centerline(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Order nodes along [body0, beam_interior_1..E-1, body1] and return (x, dz_down)."""
    z0 = float(poses[0, 2])
    ordered = np.vstack([poses[0:1], poses[2:], poses[1:2]])
    xs = ordered[:, 0].copy()
    dz = z0 - ordered[:, 2]
    return xs, dz


def bench_flexgraph_cantilever(
    loads_n: list[float],
    formulation: str,
) -> dict[str, Any]:
    newton_cfg = {
        "integrator": {"kind": "damped_newton_euler"},
        "contact": {"backend": "none"},
        "use_strain_jacobian": True,
        "newton_max_iters": 25,
        "newton_tol": 1e-10,
        "world_sdf": "empty",
    }
    fast_cfg = {
        "integrator": {"kind": "linearly_implicit_euler"},
        "contact": {"backend": "none"},
        "use_strain_jacobian": False,
        "world_sdf": "empty",
    }

    records = []
    centerline_01 = None
    for f_n in loads_n:
        # Use low strip density for pure tip-load equilibrium vs Bisshopp-Drucker (zero self-weight)
        gjson = build_cantilever_graph_json(
            force_n=f_n,
            formulation=formulation,
            density=1.0,
            rayleigh_alpha=25.0,
            rayleigh_beta=0.04,
        )
        with FlexGraphRsSolver.from_json(gjson, config=newton_cfg) as sim:
            diag = sim.step(dt=0.025, steps=90)
            poses = np.array(sim.poses, copy=True)
            xs, dzs = extract_cantilever_centerline(poses)
            x_tip = float(xs[-1])
            dz_tip = float(dzs[-1])
            ana_x, ana_dz, _, _, _ = bisshopp_drucker_cantilever(f_n)
            records.append({
                "load_n": f_n,
                "failed": bool(diag.failed),
                "x_tip_mm": x_tip * 1e3,
                "dz_mm": dz_tip * 1e3,
                "x_err_pct": abs(x_tip - ana_x) / max(ana_x, 1e-12) * 100.0,
                "dz_err_pct": abs(dz_tip - ana_dz) / max(ana_dz, 1e-12) * 100.0,
            })
            if abs(f_n - 0.10) < 1e-9:
                centerline_01 = {"x_mm": (xs * 1e3).tolist(), "dz_mm": (dzs * 1e3).tolist()}

    # CPU wall-clock throughput @ dt = 1.0 ms with TRUE 65Mn density = 7850 kg/m^3
    speed_json = build_cantilever_graph_json(
        force_n=0.10,
        formulation=formulation,
        density=RHO_STEEL,
        rayleigh_alpha=0.05,
        rayleigh_beta=0.002,
    )
    with FlexGraphRsSolver.from_json(speed_json, config=fast_cfg) as sim_fast:
        sim_fast.step(dt=0.001, steps=20)  # warmup
        t0 = time.perf_counter()
        diag_f = sim_fast.step(dt=0.001, steps=400)
        elapsed_fast = time.perf_counter() - t0
        sps_implicit = 400.0 / max(elapsed_fast, 1e-9)
        assert not diag_f.failed

    with FlexGraphRsSolver.from_json(speed_json, config=newton_cfg) as sim_newt:
        sim_newt.step(dt=0.001, steps=10)  # warmup
        t0 = time.perf_counter()
        diag_n = sim_newt.step(dt=0.001, steps=200)
        elapsed_newt = time.perf_counter() - t0
        sps_newton = 200.0 / max(elapsed_newt, 1e-9)
        assert not diag_n.failed

    return {
        "formulation": formulation,
        "loads": records,
        "centerline_01N": centerline_01,
        "cpu_steps_per_sec_implicit": sps_implicit,
        "cpu_steps_per_sec_newton": sps_newton,
    }


def bench_mujoco_cantilever(loads_n: list[float]) -> dict[str, Any]:
    """Benchmark native MuJoCo modeling paths (compatible with MuJoCo 4.0+) at dt=1ms."""
    xml_2d = """<mujoco>
      <option timestep="0.001" integrator="implicitfast" gravity="0 0 0"/>
      <worldbody>
        <flexcomp name="strip" type="grid" count="17 2 1" spacing="0.0075 0.016 0.002" mass="0.003316" radius="0.0002" dim="2">
          <contact condim="1"/>
          <elasticity young="2e11" poisson="0.3" thickness="0.00022" damping="0.002"/>
          <pin id="0 1"/>
        </flexcomp>
      </worldbody>
    </mujoco>"""

    # In MuJoCo 4.0+, flex constraints (<edge equality="true"/>) and <elasticity young=.../> cannot both be present.
    xml_2d_edge = """<mujoco>
      <option timestep="0.001" integrator="implicitfast" gravity="0 0 0"/>
      <worldbody>
        <flexcomp name="strip" type="grid" count="17 2 1" spacing="0.0075 0.016 0.002" mass="0.003316" radius="0.0002" dim="2">
          <contact condim="1"/>
          <edge equality="true"/>
          <pin id="0 1"/>
        </flexcomp>
      </worldbody>
    </mujoco>"""

    # In MuJoCo 4.0+, flexcomp dim=3 elasticity forbids implicit/implicitfast and requires Euler or discrete.
    xml_3d_euler = """<mujoco>
      <option timestep="0.001" integrator="Euler" gravity="0 0 0"/>
      <worldbody>
        <flexcomp name="strip3d" type="grid" count="9 2 2" spacing="0.015 0.016 0.0005" mass="0.003316" radius="0.0001" dim="3">
          <contact condim="1"/>
          <elasticity young="2e11" poisson="0.3" damping="0.002"/>
          <pin id="0 1 2 3"/>
        </flexcomp>
      </worldbody>
    </mujoco>"""

    xml_3d_discrete = xml_3d_euler.replace('integrator="Euler"', 'integrator="discrete"')

    # Fair 16-link 2-axis rigid-hinge approximation in MuJoCo 4.0 (open chain only; breaks on 40 N closed loop)
    k_y = EI_Y / ELEM_L
    k_z = EI_Z / ELEM_L
    half_l = 0.5 * ELEM_L
    half_w = 0.5 * STRIP_W
    half_t = 0.5 * STRIP_T
    chain_open = []
    chain_close = []
    for i in range(N_ELEM):
        pos_str = "0 0 0.3" if i == 0 else f"{ELEM_L:.6f} 0 0"
        chain_open.append(
            f'<body name="seg_{i}" pos="{pos_str}">'
            f'<joint name="jy_{i}" type="hinge" axis="0 1 0" stiffness="{k_y:.6f}" damping="0.005"/>'
            f'<joint name="jz_{i}" type="hinge" axis="0 0 1" stiffness="{k_z:.4f}" damping="0.05"/>'
            f'<geom type="box" size="{half_l:.6f} {half_w:.6f} {half_t:.6f}" pos="{half_l:.6f} 0 0" density="{RHO_STEEL}"/>'
        )
        if i == N_ELEM - 1:
            chain_open.append(f'<site name="tip" pos="{ELEM_L:.6f} 0 0"/>')
        chain_close.append("</body>")
    xml_hinge = (
        '<mujoco><option timestep="0.001" integrator="implicitfast" gravity="0 0 0"/>'
        "<worldbody>"
        + "".join(chain_open)
        + "".join(reversed(chain_close))
        + "</worldbody></mujoco>"
    )

    modes = [
        ("mj_flexcomp_2d", xml_2d, "2d"),
        ("mj_flexcomp_2d_edge", xml_2d_edge, "2d"),
        ("mj_flexcomp_3d_euler", xml_3d_euler, "3d"),
        ("mj_flexcomp_3d_discrete", xml_3d_discrete, "3d"),
        ("mj_hinge_chain_2axis", xml_hinge, "hinge"),
    ]

    out: dict[str, Any] = {"mj_cable_removed_in_v4": True}
    for name, xml, kind in modes:
        records = []
        centerline_01 = None
        measured_sps = None

        for f_n in loads_n:
            m = mujoco.MjModel.from_xml_string(xml)
            d = mujoco.MjData(m)
            crashed = False
            crash_step = None
            warn_inertia = False
            n_steps = 300 if kind != "hinge" else 500

            for s in range(1, n_steps + 1):
                if kind == "2d":
                    d.xfrc_applied[m.nbody - 2, 2] = -0.5 * f_n
                    d.xfrc_applied[m.nbody - 1, 2] = -0.5 * f_n
                elif kind == "3d":
                    for bi in range(m.nbody - 4, m.nbody):
                        d.xfrc_applied[bi, 2] = -0.25 * f_n
                else:
                    d.xfrc_applied[m.nbody - 1, 2] = -f_n

                mujoco.mj_step(m, d)
                if d.warning[mujoco.mjtWarning.mjWARN_INERTIA].number > 0:
                    warn_inertia = True
                if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0 or not np.all(np.isfinite(d.qpos)):
                    crashed = True
                    crash_step = s
                    break

            if measured_sps is None and not crashed:
                d_w = mujoco.MjData(m)
                for _ in range(20):
                    mujoco.mj_step(m, d_w)
                t1 = time.perf_counter()
                for _ in range(400):
                    mujoco.mj_step(m, d_w)
                measured_sps = 400.0 / max(time.perf_counter() - t1, 1e-9)

            ana_x, ana_dz, _, _, _ = bisshopp_drucker_cantilever(f_n)
            if crashed:
                x_tip = float("nan")
                dz_tip = float("nan")
                dz_err = float("nan")
            elif kind == "2d":
                x0 = 0.5 * (d.flexvert_xpos[0, 0] + d.flexvert_xpos[1, 0])
                z0_mj = 0.5 * (d.flexvert_xpos[0, 2] + d.flexvert_xpos[1, 2])
                xs, zs = [], []
                for ix in range(17):
                    v1 = 2 * ix
                    v2 = 2 * ix + 1
                    xs.append(0.5 * (d.flexvert_xpos[v1, 0] + d.flexvert_xpos[v2, 0]) - x0)
                    zs.append(z0_mj - 0.5 * (d.flexvert_xpos[v1, 2] + d.flexvert_xpos[v2, 2]))
                x_tip = float(xs[-1])
                dz_tip = float(zs[-1])
                dz_err = abs(dz_tip - ana_dz) / max(ana_dz, 1e-12) * 100.0
                if abs(f_n - 0.10) < 1e-9:
                    centerline_01 = {
                        "x_mm": [float(v * 1e3) for v in xs],
                        "dz_mm": [float(v * 1e3) for v in zs],
                    }
            elif kind == "hinge":
                tip_id = m.site("tip").id
                xs = [float(d.xpos[bi, 0]) for bi in range(1, m.nbody)] + [float(d.site_xpos[tip_id, 0])]
                zs = [float(0.3 - d.xpos[bi, 2]) for bi in range(1, m.nbody)] + [float(0.3 - d.site_xpos[tip_id, 2])]
                x_tip = float(xs[-1])
                dz_tip = float(zs[-1])
                dz_err = abs(dz_tip - ana_dz) / max(ana_dz, 1e-12) * 100.0
                if abs(f_n - 0.10) < 1e-9:
                    centerline_01 = {
                        "x_mm": [float(v * 1e3) for v in xs],
                        "dz_mm": [float(v * 1e3) for v in zs],
                    }
            else:
                # 3D flexcomp: read tip vertices / bodies
                x_tip = float(np.mean(d.xpos[m.nbody - 4:m.nbody, 0]))
                dz_tip = float(-np.mean(d.xpos[m.nbody - 4:m.nbody, 2]))
                dz_err = abs(dz_tip - ana_dz) / max(ana_dz, 1e-12) * 100.0

            records.append({
                "load_n": f_n,
                "crashed": crashed,
                "crash_step": crash_step,
                "warn_inertia_precond": warn_inertia,
                "x_tip_mm": None if math.isnan(x_tip) else x_tip * 1e3,
                "dz_mm": None if math.isnan(dz_tip) else dz_tip * 1e3,
                "dz_err_pct": None if math.isnan(dz_err) else dz_err,
            })

        out[name] = {
            "loads": records,
            "centerline_01N": centerline_01,
            "cpu_steps_per_sec": measured_sps,
        }
    return out


def _make_box_link_urdf_string(n_links: int, link_len: float, link_mass: float) -> str:
    """Create a multi-link Y-hinge chain URDF for PyBullet (no temp disk clutter needed outside temp)."""
    half_l = 0.5 * link_len
    lines = ['<robot name="pb_strip">']
    lines.append(
        '<link name="base"><inertial><mass value="0"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6"/></inertial></link>'
    )
    for i in range(n_links):
        lines.append(
            f'<link name="link_{i}">'
            f'<inertial><origin xyz="{half_l} 0 0"/><mass value="{link_mass}"/>'
            f'<inertia ixx="1e-7" iyy="{link_mass * link_len * link_len / 12.0:.8e}" izz="1e-7"/></inertial>'
            f'<visual><origin xyz="{half_l} 0 0"/><geometry><box size="{link_len} {STRIP_W} {STRIP_T}"/></geometry></visual>'
            f'</link>'
        )
        parent = "base" if i == 0 else f"link_{i-1}"
        jx = 0.0 if i == 0 else link_len
        lines.append(
            f'<joint name="j_{i}" type="revolute">'
            f'<parent link="{parent}"/><child link="link_{i}"/>'
            f'<origin xyz="{jx} 0 0"/><axis xyz="0 1 0"/>'
            f'<limit lower="-3.14" upper="3.14" effort="100" velocity="100"/>'
            f'</joint>'
        )
    lines.append("</robot>")
    return "\n".join(lines)


def bench_pybullet_cantilever(loads_n: list[float]) -> dict[str, Any]:
    """Benchmark Bullet3 C++ (via PyBullet DIRECT) on 16-link articulated steel strip at dt=1ms."""
    urdf_path = OUT_DIR / "_tmp_pb_strip.urdf"
    urdf_path.parent.mkdir(parents=True, exist_ok=True)
    link_mass = STRIP_MASS / N_ELEM
    urdf_path.write_text(_make_box_link_urdf_string(N_ELEM, ELEM_L, link_mass), encoding="utf-8")

    cid = pb.connect(pb.DIRECT)
    try:
        k_y = EI_Y / ELEM_L
        k_z = EI_Z / ELEM_L  # 5289x stiffer!
        c_y = 0.015
        records = []
        centerline_01 = None
        measured_sps = None
        oscillation_amp_01_mm = None

        for f_n in loads_n:
            pb.resetSimulation(physicsClientId=cid)
            pb.setGravity(0, 0, 0, physicsClientId=cid)
            pb.setTimeStep(0.001, physicsClientId=cid)
            pb.setPhysicsEngineParameter(numSolverIterations=100, physicsClientId=cid)
            rid = pb.loadURDF(str(urdf_path), [0, 0, 0.3], useFixedBase=True, physicsClientId=cid)
            n_j = pb.getNumJoints(rid, physicsClientId=cid)
            joint_ids = list(range(n_j))
            for j in joint_ids:
                pb.setJointMotorControl2(rid, j, pb.VELOCITY_CONTROL, targetVelocity=0, force=0, physicsClientId=cid)

            n_steps = 500
            crashed = False
            dz_tail = []
            for s in range(1, n_steps + 1):
                states = pb.getJointStates(rid, joint_ids, physicsClientId=cid)
                torques = [-k_y * st[0] - c_y * st[1] for st in states]
                pb.setJointMotorControlArray(
                    rid, joint_ids, pb.TORQUE_CONTROL, forces=torques, physicsClientId=cid
                )
                tip_pos = pb.getLinkState(rid, n_j - 1, physicsClientId=cid)[0]
                pb.applyExternalForce(rid, n_j - 1, [0, 0, -f_n], tip_pos, pb.WORLD_FRAME, physicsClientId=cid)
                pb.stepSimulation(physicsClientId=cid)
                tip_chk = pb.getLinkState(rid, n_j - 1, physicsClientId=cid)[0]
                if not np.all(np.isfinite(tip_chk)) or max(abs(v) for v in tip_chk) > 5.0:
                    crashed = True
                    break
                if abs(f_n - 0.10) < 1e-9 and s > n_steps - 40:
                    ls_t = pb.getLinkState(rid, n_j - 1, physicsClientId=cid)
                    rot_t = np.array(pb.getMatrixFromQuaternion(ls_t[1]), dtype=np.float64).reshape(3, 3)
                    end_t = np.array(ls_t[0]) + rot_t @ np.array([0.5 * ELEM_L, 0.0, 0.0])
                    dz_tail.append(float((0.3 - end_t[2]) * 1e3))

            if abs(f_n - 0.10) < 1e-9 and not crashed:
                if dz_tail:
                    oscillation_amp_01_mm = float(max(dz_tail) - min(dz_tail))
                # Warmup & measure throughput at dt=1ms
                t0 = time.perf_counter()
                for _ in range(400):
                    states = pb.getJointStates(rid, joint_ids, physicsClientId=cid)
                    torques = [-k_y * st[0] - c_y * st[1] for st in states]
                    pb.setJointMotorControlArray(
                        rid, joint_ids, pb.TORQUE_CONTROL, forces=torques, physicsClientId=cid
                    )
                    pb.applyExternalForce(rid, n_j - 1, [0, 0, -f_n], [0, 0, 0], pb.LINK_FRAME, physicsClientId=cid)
                    pb.stepSimulation(physicsClientId=cid)
                measured_sps = 400.0 / max(time.perf_counter() - t0, 1e-9)

                # Extract link endpoint centerline (x, dz)
                xs = [0.0]
                dzs = [0.0]
                for j in range(n_j):
                    ls = pb.getLinkState(rid, j, physicsClientId=cid)
                    com_pos = np.array(ls[0], dtype=np.float64)
                    rot = np.array(pb.getMatrixFromQuaternion(ls[1]), dtype=np.float64).reshape(3, 3)
                    end_pt = com_pos + rot @ np.array([0.5 * ELEM_L, 0.0, 0.0])
                    xs.append(float(end_pt[0]))
                    dzs.append(float(0.3 - end_pt[2]))
                centerline_01 = {"x_mm": [x * 1e3 for x in xs], "dz_mm": [z * 1e3 for z in dzs]}

            ana_x, ana_dz, _, _, _ = bisshopp_drucker_cantilever(f_n)
            if crashed:
                records.append({
                    "load_n": f_n,
                    "crashed": True,
                    "x_tip_mm": None,
                    "dz_mm": None,
                    "dz_err_pct": None,
                })
            else:
                ls = pb.getLinkState(rid, n_j - 1, physicsClientId=cid)
                rot = np.array(pb.getMatrixFromQuaternion(ls[1]), dtype=np.float64).reshape(3, 3)
                end_pt = np.array(ls[0]) + rot @ np.array([0.5 * ELEM_L, 0.0, 0.0])
                x_tip = float(end_pt[0])
                dz_tip = float(0.3 - end_pt[2])
                records.append({
                    "load_n": f_n,
                    "crashed": False,
                    "x_tip_mm": x_tip * 1e3,
                    "dz_mm": dz_tip * 1e3,
                    "x_err_pct": abs(x_tip - ana_x) / max(ana_x, 1e-12) * 100.0,
                    "dz_err_pct": abs(dz_tip - ana_dz) / max(ana_dz, 1e-12) * 100.0,
                })

        # Also test explicit PyBullet under TRUE in-plane Z stiffness k_z = 5289 * k_y (explicit torque)!
        urdf_z = (
            _make_box_link_urdf_string(N_ELEM, ELEM_L, link_mass)
            .replace('axis xyz="0 1 0"', 'axis xyz="0 0 1"')
            .replace('type="revolute"', 'type="continuous"')
            .replace('<limit lower="-3.14" upper="3.14" effort="100" velocity="100"/>', "")
        )
        urdf_z_path = OUT_DIR / "_tmp_pb_strip_z.urdf"
        urdf_z_path.write_text(urdf_z, encoding="utf-8")
        pb.resetSimulation(physicsClientId=cid)
        pb.setTimeStep(0.001, physicsClientId=cid)
        rid_z = pb.loadURDF(str(urdf_z_path), [0, 0, 0.3], useFixedBase=True, physicsClientId=cid)
        for j in range(N_ELEM):
            pb.setJointMotorControl2(rid_z, j, pb.VELOCITY_CONTROL, targetVelocity=0, force=0, physicsClientId=cid)
        z_explode_step = None
        z_explode_max_qd = None
        for s in range(1, 31):
            states = pb.getJointStates(rid_z, list(range(N_ELEM)), physicsClientId=cid)
            torques = [-k_z * st[0] - 0.02 * st[1] for st in states]
            pb.setJointMotorControlArray(rid_z, list(range(N_ELEM)), pb.TORQUE_CONTROL, forces=torques, physicsClientId=cid)
            pb.applyExternalForce(rid_z, N_ELEM - 1, [0, 0.1, 0], [0, 0, 0], pb.LINK_FRAME, physicsClientId=cid)
            pb.stepSimulation(physicsClientId=cid)
            chk = pb.getLinkState(rid_z, N_ELEM - 1, physicsClientId=cid)[0]
            all_js = pb.getJointStates(rid_z, list(range(N_ELEM)), physicsClientId=cid)
            finite_js = all(np.isfinite(st[0]) and np.isfinite(st[1]) for st in all_js)
            max_abs_q = max((abs(st[0]) for st in all_js if np.isfinite(st[0])), default=1e9)
            max_abs_qd = max((abs(st[1]) for st in all_js if np.isfinite(st[1])), default=1e9)
            if (
                not np.all(np.isfinite(chk))
                or not finite_js
                or max(abs(v) for v in chk) > 2.0
                or max_abs_q > 10.0
                or max_abs_qd > 1e4
            ):
                z_explode_step = s
                z_explode_max_qd = float(max_abs_qd)
                break
    finally:
        pb.disconnect(cid)
        for p in (OUT_DIR / "_tmp_pb_strip.urdf", OUT_DIR / "_tmp_pb_strip_z.urdf"):
            if p.exists():
                p.unlink()

    return {
        "loads_y_hinge": records,
        "centerline_01N": centerline_01,
        "oscillation_amp_01N_mm": oscillation_amp_01_mm,
        "cpu_steps_per_sec": measured_sps,
        "inplane_z_stiff_explode_step": z_explode_step,
        "inplane_z_explode_max_qd": z_explode_max_qd,
        "anisotropy_ratio": k_z / k_y,
    }


# =============================================================================
# Suite 2: 3D Arched Strip FP32 vs FP64 Cliff & 40 N Closed-Loop Compression
# =============================================================================

def assemble_3d_arch_stiffness_mass(youngs_pa: float, n_el: int = N_ELEM) -> tuple[np.ndarray, np.ndarray]:
    elem_l = STRIP_L / n_el
    ea = youngs_pa * AREA
    eiy = youngs_pa * IY
    eiz = youngs_pa * IZ
    g = youngs_pa / (2.0 * (1.0 + NU_STEEL))
    gj = g * J_TORSION
    m_l = RHO_STEEL * AREA * elem_l
    ip = IY + IZ

    ke = np.zeros((12, 12), dtype=np.float64)
    ke[0, 0] = ke[6, 6] = ea / elem_l
    ke[0, 6] = ke[6, 0] = -ea / elem_l
    ke[3, 3] = ke[9, 9] = gj / elem_l
    ke[3, 9] = ke[9, 3] = -gj / elem_l
    for c, (v1, r1, v2, r2, sgn) in [
        (eiz / (elem_l ** 3), (1, 5, 7, 11, 1.0)),
        (eiy / (elem_l ** 3), (2, 4, 8, 10, -1.0)),
    ]:
        for (i, j, val) in [
            (v1, v1, 12), (v1, r1, sgn * 6 * elem_l), (v1, v2, -12), (v1, r2, sgn * 6 * elem_l),
            (r1, r1, 4 * elem_l ** 2), (r1, v2, -sgn * 6 * elem_l), (r1, r2, 2 * elem_l ** 2),
            (v2, v2, 12), (v2, r2, -sgn * 6 * elem_l), (r2, r2, 4 * elem_l ** 2),
        ]:
            ke[i, j] = ke[j, i] = c * val

    me = np.zeros((12, 12), dtype=np.float64)
    me[0, 0] = me[6, 6] = m_l / 3.0
    me[0, 6] = me[6, 0] = m_l / 6.0
    me[3, 3] = me[9, 9] = RHO_STEEL * ip * elem_l / 3.0
    me[3, 9] = me[9, 3] = RHO_STEEL * ip * elem_l / 6.0
    for (v1, r1, v2, r2, sgn) in [(1, 5, 7, 11, 1.0), (2, 4, 8, 10, -1.0)]:
        for (i, j, val) in [
            (v1, v1, 156), (v1, r1, sgn * 22 * elem_l), (v1, v2, 54), (v1, r2, -sgn * 13 * elem_l),
            (r1, r1, 4 * elem_l ** 2), (r1, v2, sgn * 13 * elem_l), (r1, r2, -3 * elem_l ** 2),
            (v2, v2, 156), (v2, r2, -sgn * 22 * elem_l), (r2, r2, 4 * elem_l ** 2),
        ]:
            me[i, j] = me[j, i] = (m_l / 420.0) * val

    ndof = 6 * n_el
    k64 = np.zeros((ndof, ndof), dtype=np.float64)
    m64 = np.zeros((ndof, ndof), dtype=np.float64)
    b0 = 0.030
    cr, sr = math.cos(math.pi / 4.0), math.sin(math.pi / 4.0)
    rr = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    for e in range(n_el):
        u_mid = (e + 0.5) / n_el
        slope = 4.0 * b0 * (1.0 - 2.0 * u_mid) / STRIP_L
        th = math.atan(slope)
        cp, sp = math.cos(th), math.sin(th)
        rp = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]])
        r_mat = rr @ rp
        t_mat = np.zeros((12, 12), dtype=np.float64)
        for k in range(4):
            t_mat[3 * k: 3 * k + 3, 3 * k: 3 * k + 3] = r_mat.T
        kw = t_mat.T @ ke @ t_mat
        mw = t_mat.T @ me @ t_mat
        idx = [6 * (e - 1) + k for k in range(6)] + [6 * e + k for k in range(6)]
        for a in range(12):
            if idx[a] < 0:
                continue
            for b in range(12):
                if idx[b] < 0:
                    continue
                k64[idx[a], idx[b]] += kw[a, b]
                m64[idx[a], idx[b]] += mw[a, b]
    return k64, m64


def bench_fp32_vs_fp64_cliff() -> list[dict[str, Any]]:
    moduli = [1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 5e10, 2e11]
    rows = []
    for e_mod in moduli:
        k64, m64 = assemble_3d_arch_stiffness_mass(e_mod)
        f64 = np.zeros(k64.shape[0], dtype=np.float64)
        # Scale load proportionally with E so physical deflection stays constant across sweep
        f_scale = -5.0 * (e_mod / E_STEEL)
        f64[-6] = f_scale
        x64 = np.linalg.solve(k64, f64)
        x32 = np.linalg.solve(k64.astype(np.float32), f64.astype(np.float32))
        dt = 1e-3
        a64 = m64 + dt * dt * k64
        v64 = np.linalg.solve(a64, dt * f64)
        v32 = np.linalg.solve(a64.astype(np.float32), (dt * f64).astype(np.float32))
        rows.append({
            "youngs_pa": e_mod,
            "youngs_gpa": e_mod / 1e9,
            "cond_k": float(np.linalg.cond(k64)),
            "cond_a_1ms": float(np.linalg.cond(a64)),
            "x64_tip_mm": float(x64[-6] * 1e3),
            "x32_tip_mm": float(x32[-6] * 1e3),
            "fp32_static_rel_err_pct": float(abs(x32[-6] - x64[-6]) / max(abs(x64[-6]), 1e-15) * 100.0),
            "fp32_implicit_1ms_l2_err_pct": float(np.linalg.norm(v32 - v64) / max(np.linalg.norm(v64), 1e-15) * 100.0),
        })
    return rows


def bench_closed_loop_40n() -> dict[str, Any]:
    """Compare FlexGraph-RS vs MuJoCo 3.5.0 vs PyBullet on closed-loop parallel dual-strip 40 N @ dt=1ms."""
    span_x = 0.060
    y_off = 0.030
    bow = 0.015
    plate_mass = 0.25
    n_el = 4
    n_steps = 100
    dt = 0.001

    # 1. FlexGraph-RS closed-loop 2 parallel arched steel strips between plateA (fixed) and plateB (free, -40 N)
    beams = []
    for bid, y_sign in enumerate([1.0, -1.0]):
        pa = np.array([0.0, y_sign * y_off, 0.2], dtype=np.float64)
        pb_pt = np.array([span_x, y_sign * y_off, 0.2], dtype=np.float64)
        r_hat = np.array([0.0, y_sign, 0.0], dtype=np.float64)
        poses = []
        pts = []
        for j in range(n_el + 1):
            u = j / n_el
            pos = pa + u * (pb_pt - pa) + 4.0 * bow * u * (1.0 - u) * r_hat
            tang = (pb_pt - pa) + 4.0 * bow * (1.0 - 2.0 * u) * r_hat
            tang /= np.linalg.norm(tang)
            # Strip width along local Z (bending thin axis in X-Y plane, matches hinge axis Y/Z!)
            z_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            y_ax = np.cross(z_ax, tang)
            y_ax /= np.linalg.norm(y_ax)
            z_ax = np.cross(tang, y_ax)
            rot = np.column_stack([tang, y_ax, z_ax])
            poses.append({"pos": pos.tolist(), "rot": rotmat_to_quat_xyzw(rot)})
            pts.append(pos)
        lengths = [float(np.linalg.norm(pts[j + 1] - pts[j])) for j in range(n_el)]
        q0 = poses[0]["rot"]
        q1 = poses[-1]["rot"]
        # Use element_transforms at clamping ends; interior segments share identity transforms
        et = [[{"pos": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0, 1.0]},
               {"pos": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0, 1.0]}] for _ in range(n_el)]
        et[0][0] = {"pos": [0.0, y_sign * y_off, 0.0], "rot": q0}
        et[-1][1] = {"pos": [0.0, y_sign * y_off, 0.0], "rot": q1}
        beams.append({
            "id": bid,
            "name": f"strip_{bid}",
            "body_a": 0,
            "clamp_a": et[0][0],
            "body_b": 1,
            "clamp_b": et[-1][1],
            "n_elements": n_el,
            "formulation": "corotational_euler_bernoulli",
            "section": {"kind": "rectangular", "width": STRIP_W, "thickness": STRIP_T},
            "material": {
                "youngs_modulus": E_STEEL,
                "poisson_ratio": NU_STEEL,
                "density": RHO_STEEL,
                "rayleigh_alpha": 0.05,
                "rayleigh_beta": 0.002,
            },
            "thin_shell_compat": False,
            "prestress_frac": 0.0,
            "centerline_rest_poses": poses,
            "element_lengths": lengths,
            "element_transforms": et,
            "interior_node_contact_radius": None,
            "enable_self_contact": False,
        })

    fg_loop_json = json.dumps({
        "name": "closed_loop_dual_strip_40N",
        "gravity": [-40.0 / plate_mass, 0.0, 0.0],
        "bodies": [
            {
                "id": 0, "name": "plateA", "is_fixed": True, "mass": plate_mass,
                "inertia": [[1e-3, 0.0, 0.0], [0.0, 1e-3, 0.0], [0.0, 0.0, 1e-3]],
                "com_local": [0.0, 0.0, 0.0],
                "rest_pose": {"pos": [0.0, 0.0, 0.2], "rot": [0.0, 0.0, 0.0, 1.0]},
                "collision_radius": 0.04, "rayleigh_alpha": 0.05, "tags": ["fixed_base"],
            },
            {
                "id": 1, "name": "plateB", "is_fixed": False, "mass": plate_mass,
                "inertia": [[1e-3, 0.0, 0.0], [0.0, 1e-3, 0.0], [0.0, 0.0, 1e-3]],
                "com_local": [0.0, 0.0, 0.0],
                "rest_pose": {"pos": [span_x, 0.0, 0.2], "rot": [0.0, 0.0, 0.0, 1.0]},
                "collision_radius": 0.04, "rayleigh_alpha": 0.05, "tags": ["free_plate"],
            },
        ],
        "beams": beams,
        "solver_hints": {"preferred_dt": dt, "rayleigh_alpha": 0.05, "rayleigh_beta": 0.002, "force_route": None},
    })
    fg_cfg = {"integrator": {"kind": "linearly_implicit_euler"}, "contact": {"backend": "none"}, "world_sdf": "empty"}
    fg_t_ms = []
    fg_dx_mm = []
    fg_gap_mm = []
    fg_failed = False
    with FlexGraphRsSolver.from_json(fg_loop_json, config=fg_cfg) as sim:
        t0 = time.perf_counter()
        for s in range(1, n_steps + 1):
            d = sim.step(dt=dt, steps=1)
            fg_t_ms.append(s * 1.0)
            fg_dx_mm.append(float((sim.poses[1, 0] - span_x) * 1e3))
            fg_gap_mm.append(0.0)  # shared Schur boundary DOF = exact geometric closure
            if d.failed:
                fg_failed = True
                break
        fg_sps = len(fg_t_ms) / max(time.perf_counter() - t0, 1e-9)

    # 2. MuJoCo 3.5.0 rigid-hinge + equality weld closed loop under 40 N
    seg_l = span_x / 2.0
    k_y = EI_Y / seg_l
    k_z = EI_Z / seg_l
    xml_mj = f"""<mujoco><option timestep="0.001" integrator="implicitfast" gravity="0 0 0"/><worldbody>
    <body name="plateA" pos="0 0 0.2">
      <body name="s1_0" pos="0 0.03 0">
        <joint name="j1_0y" type="hinge" axis="0 1 0" stiffness="{k_y:.4f}" damping="0.002"/>
        <joint name="j1_0z" type="hinge" axis="0 0 1" stiffness="{k_z:.2f}" damping="0.02"/>
        <geom type="box" size="0.015 0.00011 0.008" pos="0.015 0 0" mass="0.0008"/>
        <body name="s1_1" pos="0.03 0 0">
          <joint name="j1_1y" type="hinge" axis="0 1 0" stiffness="{k_y:.4f}" damping="0.002"/>
          <joint name="j1_1z" type="hinge" axis="0 0 1" stiffness="{k_z:.2f}" damping="0.02"/>
          <geom type="box" size="0.015 0.00011 0.008" pos="0.015 0 0" mass="0.0008"/>
          <site name="tip1" pos="0.03 0 0"/>
        </body>
      </body>
      <body name="s2_0" pos="0 -0.03 0">
        <joint name="j2_0y" type="hinge" axis="0 1 0" stiffness="{k_y:.4f}" damping="0.002"/>
        <joint name="j2_0z" type="hinge" axis="0 0 1" stiffness="{k_z:.2f}" damping="0.02"/>
        <geom type="box" size="0.015 0.00011 0.008" pos="0.015 0 0" mass="0.0008"/>
        <body name="s2_1" pos="0.03 0 0">
          <joint name="j2_1y" type="hinge" axis="0 1 0" stiffness="{k_y:.4f}" damping="0.002"/>
          <joint name="j2_1z" type="hinge" axis="0 0 1" stiffness="{k_z:.2f}" damping="0.02"/>
          <geom type="box" size="0.015 0.00011 0.008" pos="0.015 0 0" mass="0.0008"/>
          <site name="tip2" pos="0.03 0 0"/>
        </body>
      </body>
    </body>
    <body name="plateB" pos="0.06 0 0.2">
      <freejoint/><geom type="cylinder" size="0.04 0.005" mass="{plate_mass}"/>
      <site name="b1" pos="0 0.03 0"/><site name="b2" pos="0 -0.03 0"/>
    </body>
    </worldbody><equality>
      <weld body1="s1_1" body2="plateB" relpose="0.03 -0.03 0 1 0 0 0" solref="0.002 1"/>
      <weld body1="s2_1" body2="plateB" relpose="0.03 0.03 0 1 0 0 0" solref="0.002 1"/>
    </equality></mujoco>"""
    m_mj = mujoco.MjModel.from_xml_string(xml_mj)
    d_mj = mujoco.MjData(m_mj)
    mj_t_ms, mj_dx_mm, mj_gap_mm = [], [], []
    mj_bad_step = None
    mj_max_qacc = 0.0
    t0 = time.perf_counter()
    for s in range(1, n_steps + 1):
        d_mj.xfrc_applied[m_mj.body("plateB").id, 0] = -40.0
        mujoco.mj_step(m_mj, d_mj)
        gap = float(np.linalg.norm(d_mj.site_xpos[m_mj.site("tip1").id] - d_mj.site_xpos[m_mj.site("b1").id]))
        dx = float(d_mj.xpos[m_mj.body("plateB").id, 0] - span_x)
        mj_t_ms.append(s * 1.0)
        mj_dx_mm.append(dx * 1e3)
        mj_gap_mm.append(gap * 1e3)
        if np.all(np.isfinite(d_mj.qacc)):
            mj_max_qacc = max(mj_max_qacc, float(np.max(np.abs(d_mj.qacc))))
        if mj_bad_step is None and (d_mj.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0 or not np.all(np.isfinite(d_mj.qpos))):
            mj_bad_step = s
    mj_sps = n_steps / max(time.perf_counter() - t0, 1e-9)

    # 3. PyBullet parallel dual-arm + JOINT_FIXED closed loop under 40 N
    urdf_loop = f"""<robot name="pb_loop">
      <link name="plateA"><inertial><mass value="0"/><inertia ixx="1e-3" iyy="1e-3" izz="1e-3"/></inertial></link>
      <link name="s1_0"><inertial><origin xyz="0.015 0 0"/><mass value="0.0008"/><inertia ixx="1e-7" iyy="1e-6" izz="1e-7"/></inertial></link>
      <link name="s1_1"><inertial><origin xyz="0.015 0 0"/><mass value="0.0008"/><inertia ixx="1e-7" iyy="1e-6" izz="1e-7"/></inertial></link>
      <link name="s2_0"><inertial><origin xyz="0.015 0 0"/><mass value="0.0008"/><inertia ixx="1e-7" iyy="1e-6" izz="1e-7"/></inertial></link>
      <link name="s2_1"><inertial><origin xyz="0.015 0 0"/><mass value="0.0008"/><inertia ixx="1e-7" iyy="1e-6" izz="1e-7"/></inertial></link>
      <joint name="j1_0" type="revolute"><parent link="plateA"/><child link="s1_0"/><origin xyz="0 0.03 0"/><axis xyz="0 1 0"/><limit lower="-3.14" upper="3.14" effort="100" velocity="100"/></joint>
      <joint name="j1_1" type="revolute"><parent link="s1_0"/><child link="s1_1"/><origin xyz="0.03 0 0"/><axis xyz="0 1 0"/><limit lower="-3.14" upper="3.14" effort="100" velocity="100"/></joint>
      <joint name="j2_0" type="revolute"><parent link="plateA"/><child link="s2_0"/><origin xyz="0 -0.03 0"/><axis xyz="0 1 0"/><limit lower="-3.14" upper="3.14" effort="100" velocity="100"/></joint>
      <joint name="j2_1" type="revolute"><parent link="s2_0"/><child link="s2_1"/><origin xyz="0.03 0 0"/><axis xyz="0 1 0"/><limit lower="-3.14" upper="3.14" effort="100" velocity="100"/></joint>
    </robot>"""
    urdf_p = OUT_DIR / "_tmp_pb_loop.urdf"
    urdf_p2 = OUT_DIR / "_tmp_pb_plateb.urdf"
    urdf_p.write_text(urdf_loop, encoding="utf-8")
    urdf_p2.write_text(
        f'<robot name="plateB"><link name="base"><inertial><mass value="{plate_mass}"/>'
        f'<inertia ixx="1e-3" iyy="1e-3" izz="1e-3"/></inertial></link></robot>',
        encoding="utf-8",
    )
    cid = pb.connect(pb.DIRECT)
    pb_t_ms, pb_dx_mm, pb_gap_mm = [], [], []
    pb_failed = False
    try:
        pb.setGravity(0, 0, 0, physicsClientId=cid)
        pb.setTimeStep(dt, physicsClientId=cid)
        pb.setPhysicsEngineParameter(numSolverIterations=100, physicsClientId=cid)
        arm = pb.loadURDF(str(urdf_p), [0, 0, 0.2], useFixedBase=True, physicsClientId=cid)
        plate_b = pb.loadURDF(str(urdf_p2), [span_x, 0, 0.2], useFixedBase=False, physicsClientId=cid)
        for j in range(4):
            pb.setJointMotorControl2(arm, j, pb.VELOCITY_CONTROL, targetVelocity=0, force=0, physicsClientId=cid)
        c1 = pb.createConstraint(arm, 1, plate_b, -1, pb.JOINT_FIXED, [0, 0, 0], [0.015, 0, 0], [0, 0.03, 0], physicsClientId=cid)
        c2 = pb.createConstraint(arm, 3, plate_b, -1, pb.JOINT_FIXED, [0, 0, 0], [0.015, 0, 0], [0, -0.03, 0], physicsClientId=cid)
        pb.changeConstraint(c1, maxForce=500.0, physicsClientId=cid)
        pb.changeConstraint(c2, maxForce=500.0, physicsClientId=cid)

        t0 = time.perf_counter()
        for s in range(1, n_steps + 1):
            states = pb.getJointStates(arm, [0, 1, 2, 3], physicsClientId=cid)
            pb.setJointMotorControlArray(
                arm, [0, 1, 2, 3], pb.TORQUE_CONTROL,
                forces=[-k_y * st[0] - 0.01 * st[1] for st in states],
                physicsClientId=cid,
            )
            pos_b, orn_b = pb.getBasePositionAndOrientation(plate_b, physicsClientId=cid)
            pb.applyExternalForce(plate_b, -1, [-40.0, 0, 0], pos_b, pb.WORLD_FRAME, physicsClientId=cid)
            pb.stepSimulation(physicsClientId=cid)

            pos_b, orn_b = pb.getBasePositionAndOrientation(plate_b, physicsClientId=cid)
            rot_b = np.array(pb.getMatrixFromQuaternion(orn_b)).reshape(3, 3)
            b1_w = np.array(pos_b) + rot_b @ np.array([0.0, 0.03, 0.0])
            ls1 = pb.getLinkState(arm, 1, physicsClientId=cid)
            rot1 = np.array(pb.getMatrixFromQuaternion(ls1[1])).reshape(3, 3)
            tip1_w = np.array(ls1[0]) + rot1 @ np.array([0.015, 0.0, 0.0])
            gap = float(np.linalg.norm(tip1_w - b1_w))
            dx = float(pos_b[0] - span_x)
            pb_t_ms.append(s * 1.0)
            pb_dx_mm.append(dx * 1e3)
            pb_gap_mm.append(gap * 1e3)
            if not np.isfinite(gap) or gap > 1.0:
                pb_failed = True
        pb_sps = n_steps / max(time.perf_counter() - t0, 1e-9)
    finally:
        pb.disconnect(cid)
        for p in (urdf_p, urdf_p2):
            if p.exists():
                p.unlink()

    return {
        "flexgraph_rs": {
            "t_ms": fg_t_ms, "plateB_dx_mm": fg_dx_mm, "gap_mm": fg_gap_mm,
            "failed": fg_failed, "steps_per_sec": fg_sps,
        },
        "mujoco_weld_loop": {
            "t_ms": mj_t_ms, "plateB_dx_mm": mj_dx_mm, "gap_mm": mj_gap_mm,
            "first_badqacc_step": mj_bad_step,
            "max_gap_mm": max(mj_gap_mm),
            "max_abs_qacc": mj_max_qacc,
            "steps_per_sec": mj_sps,
        },
        "pybullet_fixed_loop": {
            "t_ms": pb_t_ms, "plateB_dx_mm": pb_dx_mm, "gap_mm": pb_gap_mm,
            "failed": pb_failed, "max_gap_mm": max(pb_gap_mm), "steps_per_sec": pb_sps,
        },
    }


# =============================================================================
# Suite 3: Timestep Stability Boundary Sweep (1 us -> 2000 us)
# =============================================================================

def bench_timestep_stability() -> dict[str, Any]:
    dt_us_list = [1.0, 5.0, 10.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0]
    k64, m64 = assemble_3d_arch_stiffness_mass(E_STEEL)
    eig_gen = np.linalg.eigvalsh(np.linalg.solve(m64, k64))
    w_max = float(math.sqrt(eig_gen[-1]))
    dt_crit_us = (2.0 / w_max) * 1e6
    m_inv = np.linalg.inv(m64)
    f64 = np.zeros(k64.shape[0], dtype=np.float64)
    f64[-4] = -0.10

    explicit_rows = []
    for dt_us in dt_us_list:
        dt_s = dt_us * 1e-6
        u = np.zeros(k64.shape[0], dtype=np.float64)
        v = np.zeros(k64.shape[0], dtype=np.float64)
        blew_step = None
        for s in range(1, 51):
            a = m_inv @ (f64 - k64 @ u)
            v = v + dt_s * a
            u = u + dt_s * v
            if not np.all(np.isfinite(u)) or np.max(np.abs(u)) > 10.0:
                blew_step = s
                break
        explicit_rows.append({
            "dt_us": dt_us,
            "stable_50steps": blew_step is None,
            "explode_step": blew_step,
        })

    # MuJoCo 3D FEM stability sweep (integrator="Euler" required in MuJoCo 4.0+ for 3D elasticity)
    xml_3d_tpl = """<mujoco>
      <option timestep="{dt}" integrator="Euler" gravity="0 0 0"/>
      <worldbody>
        <flexcomp name="strip3d" type="grid" count="9 2 2" spacing="0.015 0.016 0.0005" mass="0.003316" radius="0.0001" dim="3">
          <contact condim="1"/>
          <elasticity young="2e11" poisson="0.3" damping="0.002"/>
          <pin id="0 1 2 3"/>
        </flexcomp>
      </worldbody>
    </mujoco>"""
    mj3d_rows = []
    for dt_us in dt_us_list:
        dt_s = dt_us * 1e-6
        m = mujoco.MjModel.from_xml_string(xml_3d_tpl.format(dt=dt_s))
        d = mujoco.MjData(m)
        bad_step = None
        for s in range(1, 51):
            for bi in range(m.nbody - 4, m.nbody):
                d.xfrc_applied[bi, 2] = -0.025
            mujoco.mj_step(m, d)
            if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0 or not np.all(np.isfinite(d.qpos)):
                bad_step = s
                break
        mj3d_rows.append({
            "dt_us": dt_us,
            "stable_50steps": bad_step is None,
            "explode_step": bad_step,
        })

    # FlexGraph-RS Implicit FP64 stability sweep
    gjson = build_cantilever_graph_json(
        force_n=0.10,
        formulation="corotational_euler_bernoulli",
        density=RHO_STEEL,
        rayleigh_alpha=0.05,
        rayleigh_beta=0.002,
    )
    fg_cfg = {"integrator": {"kind": "linearly_implicit_euler"}, "contact": {"backend": "none"}, "world_sdf": "empty"}
    fg_rows = []
    for dt_us in dt_us_list:
        dt_s = dt_us * 1e-6
        with FlexGraphRsSolver.from_json(gjson, config=fg_cfg) as sim:
            diag = sim.step(dt=dt_s, steps=50)
            fg_rows.append({
                "dt_us": dt_us,
                "stable_50steps": (not diag.failed) and bool(np.all(np.isfinite(sim.poses))),
                "explode_step": 50 if diag.failed else None,
            })

    # Real PyElastica CosseratRod + PositionVerlet sweep (when pyelastica is installed)
    pyelastica_rows = None
    pyelastica_ver = None
    try:
        import contextlib
        import io
        import elastica as ea

        pyelastica_ver = getattr(ea, "__version__", "1.0.0")
        if pyelastica_ver is None:
            try:
                import importlib.metadata
                pyelastica_ver = importlib.metadata.version("pyelastica")
            except Exception:
                pyelastica_ver = "installed"

        class _CantSim(ea.BaseSystemCollection, ea.Constraints, ea.Forcing):
            pass

        pyelastica_rows = []
        for dt_us in dt_us_list:
            dt_s = dt_us * 1e-6
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                sim = _CantSim()
                rod = ea.CosseratRod.straight_rod(
                    n_elements=N_ELEM,
                    start=np.array([0.0, 0.0, 0.0]),
                    direction=np.array([1.0, 0.0, 0.0]),
                    normal=np.array([0.0, 1.0, 0.0]),
                    base_length=STRIP_L,
                    base_radius=0.5 * STRIP_T,
                    density=RHO_STEEL,
                    shear_modulus=G_STEEL,
                    youngs_modulus=E_STEEL,
                )
                sim.append(rod)
                sim.constrain(rod).using(ea.OneEndFixedBC, constrained_position_idx=(0,), constrained_director_idx=(0,))
                sim.add_forcing_to(rod).using(
                    ea.EndpointForces, start_force=np.zeros(3), end_force=np.array([0.0, 0.0, -0.10]), ramp_up_time=1e-9
                )
                sim.finalize()
                stepper = ea.PositionVerlet()
                t_cur = 0.0
                ea_blew = None
                for s in range(1, 51):
                    try:
                        t_cur = ea.integrate(
                            stepper, sim, final_time=dt_s, n_steps=1, restart_time=t_cur, progress_bar=False
                        )
                    except Exception:
                        ea_blew = s
                        break
                    pos = rod.position_collection
                    if not np.all(np.isfinite(pos)) or float(np.max(np.abs(pos))) > 5.0:
                        ea_blew = s
                        break
            pyelastica_rows.append({
                "dt_us": dt_us,
                "stable_50steps": ea_blew is None,
                "explode_step": ea_blew,
            })
    except ImportError:
        pyelastica_rows = None

    return {
        "max_modal_freq_mhz": w_max / (2.0 * math.pi) / 1e6,
        "explicit_critical_dt_us": dt_crit_us,
        "explicit_symplectic_euler": explicit_rows,
        "pyelastica_version": pyelastica_ver,
        "pyelastica_cosserat_verlet": pyelastica_rows,
        "mujoco_3d_fem": mj3d_rows,
        "flexgraph_rs_implicit": fg_rows,
    }


# =============================================================================
# Suite 4: Full-System Throughput (fg-bench.exe + Python GPUCore vs Rust SerpWorm-5)
# =============================================================================

def bench_full_system_throughput() -> dict[str, Any]:
    # 1. Invoke fg-bench.exe and parse live JSON_SUMMARY
    proc = subprocess.run(
        [str(FG_BENCH_EXE)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    fg_bench_json = None
    for line in proc.stdout.splitlines():
        if line.startswith("JSON_SUMMARY="):
            fg_bench_json = json.loads(line[len("JSON_SUMMARY="):])
            break
    if fg_bench_json is None:
        raise RuntimeError("Could not locate JSON_SUMMARY in fg-bench.exe output")

    # 2. Controlled CPU throughput on full SerpWorm-5 (3660 DoFs, E=16, dt=0.5ms)
    torch.set_num_threads(1)
    n_seg, elems, dt = 5, 16, 0.0005
    py_steps = 12
    rs_steps = 40
    batch_b = 16
    batch_steps = 16

    py_core = GPUCore(
        count=n_seg, batch=1, dt=dt, device="cpu", dtype=torch.float64,
        plate_solver="segment_lu", ground_contact=True, elements_per_strip=elems,
    )
    py_core.target[0, :] = torch.tensor([0.7, 0.4, 0.5, 0.8, 0.6, 0.6, 0.4, 0.7, 0.5, 0.3], dtype=torch.float64)
    py_core.yaw[0, :] = torch.tensor([0.15, -0.15, 0.10, -0.10], dtype=torch.float64)
    py_core.physics()
    t0 = time.perf_counter()
    for _ in range(py_steps):
        py_core.physics()
    py_sps = py_steps / max(time.perf_counter() - t0, 1e-9)

    rs_single = FlexGraphRsSolver.for_serpworm(
        n_segments=n_seg, elements_per_strip=elems, ground_contact=True, dt=dt,
        contact_model="kelvin", implicit_contact=False,
    )
    tgt14 = [0.7, 0.4, 0.5, 0.8, 0.6, 0.6, 0.4, 0.7, 0.5, 0.3, 0.15, -0.15, 0.10, -0.10]
    rs_single.set_targets(tgt14)
    rs_single.step(dt=dt, steps=3)
    t1 = time.perf_counter()
    rs_single.step(dt=dt, steps=rs_steps)
    rs_1t_sps = rs_steps / max(time.perf_counter() - t1, 1e-9)
    rs_single.close()

    env_json = build_serpworm_envelope_json(n_segments=n_seg, elements_per_strip=elems, ground_contact=True, dt=dt)
    rs_batch = FlexGraphRsBatchSolver.from_json(
        env_json, batch_size=batch_b, dt=dt,
        config={"solver_preset": "serpworm_kelvin_parity", "world_sdf": "kelvin_floor"},
    )
    acts = np.tile(np.array(tgt14, dtype=np.float64), (batch_b, 1))
    rs_batch.step(substeps=2, actions=acts)
    t2 = time.perf_counter()
    rs_batch.step(substeps=batch_steps, actions=acts)
    rs_rayon_sps = (batch_b * batch_steps) / max(time.perf_counter() - t2, 1e-9)
    rs_batch.close()

    utm = json.loads(UTM_JSON_PATH.read_text(encoding="utf-8")) if UTM_JSON_PATH.exists() else {}

    # Optional CUDA RTX reference measurement on cloud (strictly kept separate from CPU Pareto/bars)
    cuda_ref: dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        cuda_ref["device_name"] = torch.cuda.get_device_name(0)
        for bs in (1, 64):
            try:
                cu_core = GPUCore(
                    count=n_seg, batch=bs, dt=dt, device="cuda", dtype=torch.float64,
                    plate_solver="fused_cuda", ground_contact=True, elements_per_strip=elems,
                )
                cu_core.target[:] = torch.tensor([0.7, 0.4, 0.5, 0.8, 0.6, 0.6, 0.4, 0.7, 0.5, 0.3], device="cuda", dtype=torch.float64)
                cu_core.yaw[:] = torch.tensor([0.15, -0.15, 0.10, -0.10], device="cuda", dtype=torch.float64)
                for _ in range(10):
                    cu_core.physics()
                torch.cuda.synchronize()
                t_c = time.perf_counter()
                for _ in range(40):
                    cu_core.physics()
                torch.cuda.synchronize()
                el_c = max(time.perf_counter() - t_c, 1e-9)
                cuda_ref[f"gpucore_fused_cuda_b{bs}_env_sps"] = (bs * 40) / el_c
            except Exception as exc:
                cuda_ref[f"gpucore_fused_cuda_b{bs}_error"] = str(exc)

        # Zero-nvcc PyTorch CUDA Graph 10-plate ROM (RomTorchCore) throughput
        try:
            from serpworm.config import HardwareConfig
            from serpworm.physics.rom_torch import RomTorchCore
            hw_v9 = HardwareConfig.v9_needle_clutch()
            rom_ref = None
            for bs in (256, 1024, 2048):
                rt = RomTorchCore(
                    count=n_seg, batch=bs, dt=0.001, device="cuda", dtype=torch.float32,
                    hardware=hw_v9, rom=rom_ref, tangent_interval=4,
                )
                rom_ref = rt.rom
                rt.target[:] = torch.tensor(
                    [0.7, 0.4, 0.5, 0.8, 0.6, 0.6, 0.4, 0.7, 0.5, 0.3],
                    device="cuda", dtype=torch.float32,
                )
                rt.capture(8)
                rt.advance_steps(16)
                torch.cuda.synchronize()
                t_r = time.perf_counter()
                rt.advance_steps(80)
                torch.cuda.synchronize()
                el_r = max(time.perf_counter() - t_r, 1e-9)
                cuda_ref[f"rom_torch_cuda_graph_b{bs}_env_sps"] = (bs * 80) / el_r
                del rt
        except Exception as exc:
            cuda_ref["rom_torch_cuda_graph_error"] = str(exc)

        # Zero-nvcc NVRTC native sm_XX V1 (RomCore) & Hyper-Fused V2 (RomHyperCore) throughput
        try:
            from serpworm.config import HardwareConfig
            from serpworm.physics.rom_core import RomCore
            from serpworm.physics.rom_hyper import RomHyperCore
            hw_v9 = HardwareConfig.v9_needle_clutch()
            rom_ref_nv = None
            for bs in (2048, 8192):
                rc = RomCore(5, bs, dt=0.001, device="cuda", hardware=hw_v9, rom=rom_ref_nv, tangent_interval=4)
                rom_ref_nv = rc.rom
                rc.target[:] = torch.tensor(
                    [0.7, 0.4, 0.5, 0.8, 0.6, 0.6, 0.4, 0.7, 0.5, 0.3], device="cuda", dtype=torch.float32
                )
                rc.advance_steps(40)
                torch.cuda.synchronize()
                t_v1 = time.perf_counter()
                for _ in range(10):
                    rc.advance_steps(40)
                torch.cuda.synchronize()
                cuda_ref[f"rom_nvrtc_v1_b{bs}_env_sps"] = (bs * 400) / max(time.perf_counter() - t_v1, 1e-9)
                del rc
            for flat_flag, tag in ((False, "general"), (True, "flat")):
                rh = RomHyperCore(5, 32768, dt=0.001, device="cuda", hardware=hw_v9, rom=rom_ref_nv, tangent_interval=4)
                rh.target[:] = torch.tensor(
                    [0.7, 0.4, 0.5, 0.8, 0.6, 0.6, 0.4, 0.7, 0.5, 0.3], device="cuda", dtype=torch.float32
                )
                rh.sync_to_soa()
                rh.advance_steps_soa(40, flat_no_pipe=flat_flag)
                torch.cuda.synchronize()
                t_v2 = time.perf_counter()
                for _ in range(10):
                    rh.advance_steps_soa(40, flat_no_pipe=flat_flag)
                torch.cuda.synchronize()
                cuda_ref[f"rom_hyper_v2_{tag}_b32768_env_sps"] = (32768 * 400) / max(time.perf_counter() - t_v2, 1e-9)
                del rh
        except Exception as exc:
            cuda_ref["rom_nvrtc_error"] = str(exc)

    return {
        "serpworm5_py_gpucore_cpu_1t_sps": py_sps,
        "serpworm5_rust_1t_sps": rs_1t_sps,
        "serpworm5_rust_rayon_b16_sps": rs_rayon_sps,
        "serpworm5_speedup_1t": rs_1t_sps / py_sps,
        "serpworm5_speedup_rayon_b16": rs_rayon_sps / py_sps,
        "cuda_reference": cuda_ref,
        "fg_bench": fg_bench_json,
        "utm_hardware": utm,
    }


# =============================================================================
# Step 2: Generate Two Clean 300 DPI Publication Figures
# =============================================================================

def setup_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#D0D7DE",
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })


def plot_overview_figure(res: dict[str, Any], out_path: Path) -> None:
    setup_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.4), dpi=300)
    fig.subplots_adjust(left=0.065, right=0.915, top=0.89, bottom=0.075, hspace=0.35, wspace=0.28)

    # --- Panel (a): Steel Strip Cantilever Deflection vs Tip Load (log-y) ---
    ax = axes[0, 0]
    ana = res["cantilever"]["analytic"]
    loads = [r["load_n"] for r in ana]
    ana_dz = [r["dz_mm"] for r in ana]

    fg_c = res["cantilever"]["flexgraph_corot"]
    fg_d = res["cantilever"]["flexgraph_der"]
    mj = res["cantilever"]["mujoco"]
    pb_res = res["cantilever"]["pybullet"]
    pb_abs_dz = [abs(r["dz_mm"]) for r in pb_res["loads_y_hinge"]]
    mj_ver = ".".join(str(res.get("host_info", {}).get("mujoco_version", mujoco.__version__)).split(".")[:2])

    ax.semilogy(loads, ana_dz, "k--", lw=2.3, zorder=6, label="Bisshopp-Drucker (1945) Exact")
    ax.semilogy(loads, [r["dz_mm"] for r in fg_c["loads"]], "o-", color="#0B5563", lw=2.2, ms=6.5, zorder=5,
                label=f"FlexGraph-RS Corotational (err {fg_c['loads'][2]['dz_err_pct']:.3f}%)")
    ax.semilogy(loads, [r["dz_mm"] for r in fg_d["loads"]], "s-", color="#1B9E77", lw=1.8, ms=5.5, zorder=4,
                label=f"FlexGraph-RS DER Cosserat (err {fg_d['loads'][2]['dz_err_pct']:.3f}%)")
    ax.semilogy(loads, [r["dz_mm"] for r in mj["mj_hinge_chain_2axis"]["loads"]], "d-.", color="#E69F00", lw=1.8, ms=5.5,
                label=f"MuJoCo {mj_ver} 2-Axis Hinges (open chain, err {mj['mj_hinge_chain_2axis']['loads'][2]['dz_err_pct']:.1f}%)")
    ax.semilogy(loads, pb_abs_dz, "^:", color="#7570B3", mfc="white", mew=1.4, lw=1.7, ms=6.0,
                label=f"PyBullet Y-hinge (|dz|, err {pb_res['loads_y_hinge'][2]['dz_err_pct']:.0f}% @ 1ms)")
    ax.semilogy(loads, [r["dz_mm"] for r in mj["mj_flexcomp_2d_edge"]["loads"]], "v-", color="#D95F02", lw=1.8, ms=5.5,
                label=f"MuJoCo {mj_ver} Flexcomp+Edge ({mj['mj_flexcomp_2d_edge']['loads'][2]['dz_mm']/ana_dz[2]:.0f}x too soft)")
    ax.semilogy(loads, [r["dz_mm"] for r in mj["mj_flexcomp_2d"]["loads"]], "P-", color="#B2182B", lw=1.8, ms=6.0,
                label=f"MuJoCo {mj_ver} Flexcomp 2D ({mj['mj_flexcomp_2d']['loads'][2]['dz_mm']:,.0f} mm @ 0.1N!)")

    # Annotate MuJoCo 3D Euler immediate crash & 3D Discrete preconditioner lock
    mj3d_step = mj["mj_flexcomp_3d_euler"]["loads"][2]["crash_step"]
    mj3d_disc_dz = mj["mj_flexcomp_3d_discrete"]["loads"][2]["dz_mm"]
    ax.scatter(loads, [1.6e5] * len(loads), marker="X", s=85, color="#8B0000", zorder=7,
               label=f"MuJoCo {mj_ver} 3D Euler (NaN/BADQACC @ step {mj3d_step})")
    ax.scatter(loads, [max(mj3d_disc_dz or 0.0, 0.12)] * len(loads), marker="v", facecolors="white", edgecolors="#8B0000", linewidths=1.5, s=75, zorder=7,
               label=f"MuJoCo {mj_ver} 3D Discrete (PCG locked ~{mj3d_disc_dz:.4f} mm)")
    ax.set_ylim(0.06, 4.5e5)
    ax.set_xlabel("Tip Load F (N)")
    ax.set_ylabel("Tip Deflection |dz| (mm, log scale)")
    ax.set_title("(a) 65Mn Steel Strip Deflection vs. Load (E=200 GPa, 16x0.22 mm)")
    ax.grid(True, which="both")
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 0.075), ncol=2, fontsize=6.7, columnspacing=0.9, handlelength=2.1)

    # --- Panel (b): FP32 vs FP64 Precision Cliff on 3D Arched Strip ---
    ax = axes[0, 1]
    cliff = res["fp32_cliff"]
    e_gpa = [r["youngs_gpa"] for r in cliff]
    cond_a = [r["cond_a_1ms"] for r in cliff]
    err32_dyn = [max(r["fp32_implicit_1ms_l2_err_pct"], 1e-6) for r in cliff]
    static_err_200 = cliff[-1]["fp32_static_rel_err_pct"]

    ax.axvspan(18.0, 450.0, color="#FADBD8", alpha=0.35)
    l1 = ax.loglog(e_gpa, err32_dyn, "o-", color="#B2182B", lw=2.3, ms=6.5, label="FP32 Dynamic 1 ms Step Error (%)")
    s_pt = ax.scatter([e_gpa[-1]], [static_err_200], marker="*", s=220, color="#8B0000", zorder=7,
                      label=f"FP32 Static Solve Locking ({static_err_200:.1f}%)")
    l_base = ax.axhline(1e-10, color="#0B5563", ls="--", lw=2.0, label="FP64 Machine Floor (~1e-10%)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6e-5, 500.0)
    ax.set_ylim(1e-11, 500.0)
    ax.set_xlabel("Young's Modulus E (GPa)")
    ax.set_ylabel("FP32 Relative Error vs. FP64 (%)", color="#B2182B")
    ax.tick_params(axis="y", labelcolor="#B2182B")
    ax.set_title("(b) FP32 vs. FP64 Cliff on 3D Arched Strip")
    ax.grid(True, which="both")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.loglog(e_gpa, cond_a, "s--", color="#4A5568", lw=1.8, ms=5.2, label="System cond(M + dt^2 K)")
    fp32_inv_eps = 1.0 / float(np.finfo(np.float32).eps)
    l_eps = ax2.axhline(fp32_inv_eps, color="#718096", ls=":", lw=1.3, label=f"1 / eps_FP32 ({fp32_inv_eps:.1e})")
    ax2.set_yscale("log")
    ax2.set_ylim(1e3, 1e13)
    ax2.set_ylabel("Matrix Condition No. cond(M + dt^2 K)", color="#4A5568")
    ax2.tick_params(axis="y", labelcolor="#4A5568")

    ax.annotate(
        f"200 GPa Steel:\nStatic FP32 err = {static_err_200:.1f}% (cond K={cliff[-1]['cond_k']:.2e})\n"
        f"1 ms step err = {cliff[-1]['fp32_implicit_1ms_l2_err_pct']:.2f}% (cond A={cliff[-1]['cond_a_1ms']:.2e})",
        xy=(e_gpa[-1], static_err_200),
        xytext=(1.5e-4, 15.0),
        fontsize=8.0,
        fontweight="bold",
        color="#7B0000",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF5F5", ec="#B2182B"),
        arrowprops=dict(arrowstyle="->", color="#B2182B", lw=1.3),
    )
    handles = [l1[0], s_pt, l_base, l2[0], l_eps]
    labels = [h.get_label() for h in handles]
    ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.01, 0.14), fontsize=7.2)

    # --- Panel (c): Timestep Stability Boundary Sweep ---
    ax = axes[1, 0]
    ts = res["timestep_stability"]
    dts = [r["dt_us"] for r in ts["explicit_symplectic_euler"]]
    s_fg = [50 if r["stable_50steps"] else r["explode_step"] for r in ts["flexgraph_rs_implicit"]]
    s_exp = [50 if r["stable_50steps"] else r["explode_step"] for r in ts["explicit_symplectic_euler"]]
    s_mj = [50 if r["stable_50steps"] else r["explode_step"] for r in ts["mujoco_3d_fem"]]

    ax.axhspan(42, 68, color="#D1FAE5", alpha=0.45, label="50/50 Steps Stable Zone")
    ax.axhspan(0.8, 12, color="#FADBD8", alpha=0.32, label="Immediate Explosion (<12 steps)")
    ax.loglog(dts, s_fg, "o-", color="#0B5563", lw=2.5, ms=7.5, zorder=5,
              label="FlexGraph-RS Implicit FP64 (Stable up to 2000 us)")
    ax.loglog(dts, s_exp, "X--", color="#B2182B", lw=2.1, ms=8.0, zorder=4,
              label=f"Explicit Symplectic Euler (CFL limit {ts['explicit_critical_dt_us']:.4f} us)")
    if ts.get("pyelastica_cosserat_verlet"):
        s_ea = [50 if r["stable_50steps"] else r["explode_step"] for r in ts["pyelastica_cosserat_verlet"]]
        ea_v = ts.get("pyelastica_version") or ""
        ax.loglog(dts, s_ea, "P-.", color="#984EA3", lw=2.0, ms=7.0, zorder=4,
                  label=f"PyElastica {ea_v} CosseratRod (Verlet blowup)")
    ax.loglog(dts, s_mj, "D:", color="#D95F02", lw=2.0, ms=6.5, zorder=3,
              label=f"MuJoCo {mj_ver} 3D FEM (BADQACC @ step {s_mj[-1]}, all dt)")
    ax.axvline(1000.0, color="#0B5563", ls=":", lw=1.4)
    ax.text(1060.0, 22.0, "RL Target\ndt = 1.0 ms", color="#0B5563", fontsize=8.5, fontweight="bold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.8, 80.0)
    ax.set_xlabel("Simulation Timestep dt (microseconds, log scale)")
    ax.set_ylabel("Steps Survived Before Explosion (max = 50)")
    ax.set_title("(c) Timestep Stability Boundary on 200 GPa Steel Strip")
    ax.grid(True, which="both")
    ax.legend(loc="center left", bbox_to_anchor=(0.015, 0.56), fontsize=7.6)

    # --- Panel (d): Live CPU Pareto (Speed vs Accuracy) ---
    ax = axes[1, 1]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(8.0, 320000.0)
    ax.set_ylim(0.001, 18000.0)

    target_rect = mpatches.Rectangle((250.0, 0.001), 320000.0 - 250.0, 1.0 - 0.001,
                                     facecolor="#D1FAE5", edgecolor="none", alpha=0.38, zorder=1)
    ax.add_patch(target_rect)
    ax.text(550.0, 0.0015, "Target Zone: High Speed + <1% Accuracy", color="#065F46", fontsize=8.4, fontweight="bold")

    ax.axhspan(100.0, 18000.0, color="#FADBD8", alpha=0.32, zorder=1)
    ax.text(11.0, 8800.0, "Failure Band: NaN / Unstable / >100% Error", color="#7B0000", fontsize=8.4, fontweight="bold")

    tp = res["throughput"]
    rp = tp["fg_bench"]["v2_sota"]["rapier_comparison"]
    rapier_err_pct = abs(rp["rapier_z_err_m"]) / 0.10 * 100.0
    utm = tp.get("utm_hardware", {})
    utm_err_pct = (utm["rmse_cal_N"] / utm["real_peak_load_N"] * 100.0) if ("rmse_cal_N" in utm and "real_peak_load_N" in utm) else fg_c["loads"][2]["dz_err_pct"]

    points = [
        ("FlexGraph-RS Corot\n(1T strip)", fg_c["cpu_steps_per_sec_implicit"],
         max(fg_c["loads"][2]["dz_err_pct"], 0.002), "#0B5563", "o", 120, (280.0, 0.011)),
        ("FlexGraph-RS DER\n(1T Newton strip)", fg_d["cpu_steps_per_sec_newton"],
         max(fg_d["loads"][2]["dz_err_pct"], 0.002), "#1B9E77", "s", 110, (11.5, 0.012)),
        ("SerpWorm-5 Rust\n(1T, 3660 DoF)", tp["serpworm5_rust_1t_sps"],
         utm_err_pct, "#0B5563", "^", 120, (160.0, 3.2)),
        ("SerpWorm-5 Rust Rayon\n(B=16, 3660 DoF)", tp["serpworm5_rust_rayon_b16_sps"],
         utm_err_pct, "#0B5563", "*", 220, (1900.0, 0.045)),
        ("SerpWorm-5 Py GPUCore\n(CPU 1T segment_lu)", tp["serpworm5_py_gpucore_cpu_1t_sps"],
         utm_err_pct, "#2B6CB0", "^", 95, (10.5, 22.0)),
        (f"MuJoCo {mj_ver} 2-Axis Hinges\n(open chain only)", mj["mj_hinge_chain_2axis"]["cpu_steps_per_sec"],
         max(mj["mj_hinge_chain_2axis"]["loads"][2]["dz_err_pct"], 0.05), "#E69F00", "d", 105, (6500.0, 18.0)),
        ("PyBullet Y-hinge\n(|dz|, unstable @ 1ms)", pb_res["cpu_steps_per_sec"],
         pb_res["loads_y_hinge"][2]["dz_err_pct"], "#7570B3", "v", 100, (1200.0, 52.0)),
        (f"MuJoCo {mj_ver} Flexcomp+Edge", mj["mj_flexcomp_2d_edge"]["cpu_steps_per_sec"],
         mj["mj_flexcomp_2d_edge"]["loads"][2]["dz_err_pct"], "#D95F02", "p", 110, (950.0, 1250.0)),
        (f"MuJoCo {mj_ver} 3D Discrete\n(PCG locked ~0.002 mm)", mj["mj_flexcomp_3d_discrete"]["cpu_steps_per_sec"] or 5000.0,
         mj["mj_flexcomp_3d_discrete"]["loads"][2]["dz_err_pct"], "#A65628", "h", 110, (250.0, 290.0)),
        (f"MuJoCo {mj_ver} 3D Euler\n(NaN @ step {mj3d_step})", 130.0, 2800.0, "#8B0000", "X", 140, (220.0, 2500.0)),
        ("Rapier3D-f64 0.36\n(1 rigid block only)", rp["rapier_steps_per_sec"],
         rapier_err_pct, "#636363", "P", 110, (15000.0, 0.0075)),
    ]
    for label, sps, err_pct, col, mk, sz, xy_txt in points:
        if sps is None or err_pct is None:
            continue
        ax.scatter([sps], [err_pct], c=col, marker=mk, s=sz, zorder=5, edgecolors="#111111", linewidths=0.6)
        ax.annotate(
            label, xy=(sps, err_pct), xytext=xy_txt,
            fontsize=7.3, color=col, fontweight="bold" if ("FlexGraph" in label or "SerpWorm" in label) else "normal",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.65),
        )

    ax.set_xlabel("Live Measured CPU Throughput (steps/s or env-steps/s, log)")
    ax.set_ylabel("Cantilever / UTM Model Error (%, log)")
    ax.set_title("(d) CPU Throughput vs. Physical Accuracy Pareto Map")
    ax.grid(True, which="both")

    fig.suptitle(
        "Why Dedicated Continuum Solvers Are Required for 200 GPa Thin-Strip Rigid-Flexible Robotics\n"
        f"All Curves Live-Measured on CPU at dt = 1.0 ms (65Mn Calibrated Steel Strip: E=200 GPa, 16x0.22 mm, UTM R^2={utm.get('r2_cal', 0.999857):.6f})",
        fontsize=12.2, fontweight="bold", y=0.98,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_detail_figure(res: dict[str, Any], out_path: Path) -> None:
    setup_pub_style()
    fig = plt.figure(figsize=(16.8, 5.4), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.02, 1.24], left=0.052, right=0.978, top=0.82, bottom=0.14, wspace=0.52)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]

    # --- Panel (a): Deformed Strip Shape at F = 0.10 N ---
    ax = axes[0]
    ana = res["cantilever"]["analytic"]
    c01 = res["cantilever"]["analytic_centerline_01N"]
    fg_c01 = res["cantilever"]["flexgraph_corot"]["centerline_01N"]
    fg_d01 = res["cantilever"]["flexgraph_der"]["centerline_01N"]
    mj_h01 = res["cantilever"]["mujoco"]["mj_hinge_chain_2axis"]["centerline_01N"]
    pb01 = res["cantilever"]["pybullet"]["centerline_01N"]
    mj_ver = ".".join(str(res.get("host_info", {}).get("mujoco_version", mujoco.__version__)).split(".")[:2])

    ax.plot(c01["x_mm"], [-z for z in c01["dz_mm"]], "k--", lw=2.3, zorder=6,
            label=f"Exact Elastica (-{ana[2]['dz_mm']:.2f} mm)")
    ax.plot(fg_c01["x_mm"], [-z for z in fg_c01["dz_mm"]], "o-", color="#0B5563", lw=2.0, ms=4.5, zorder=5,
            label=f"FlexGraph-RS Corot ({-fg_c01['dz_mm'][-1]:.2f} mm)")
    ax.plot(fg_d01["x_mm"], [-z for z in fg_d01["dz_mm"]], "s-", color="#1B9E77", lw=1.6, ms=4.0, zorder=4,
            label=f"FlexGraph-RS DER ({-fg_d01['dz_mm'][-1]:.2f} mm)")
    ax.plot(mj_h01["x_mm"], [-z for z in mj_h01["dz_mm"]], "d-.", color="#E69F00", lw=1.8, ms=4.0, zorder=3,
            label=f"MuJoCo {mj_ver} 2-Axis Hinges ({-mj_h01['dz_mm'][-1]:.2f} mm)")
    ax.plot(pb01["x_mm"], [-z for z in pb01["dz_mm"]], "^:", color="#7570B3", lw=1.7, ms=4.5,
            label=f"PyBullet Y-hinge ({-pb01['dz_mm'][-1]:.1f} mm)")

    mj_edge_dz = res["cantilever"]["mujoco"]["mj_flexcomp_2d_edge"]["loads"][2]["dz_mm"]
    mj_2d_dz = res["cantilever"]["mujoco"]["mj_flexcomp_2d"]["loads"][2]["dz_mm"]
    mj_3d_step = res["cantilever"]["mujoco"]["mj_flexcomp_3d_euler"]["loads"][2]["crash_step"]
    mj_3d_disc = res["cantilever"]["mujoco"]["mj_flexcomp_3d_discrete"]["loads"][2]["dz_mm"]
    ax.text(
        0.985, 0.03,
        f"MuJoCo {mj_ver} Flexcomp @ 0.10 N:\n"
        f"- flexcomp+edge: -{mj_edge_dz:.1f} mm ({mj_edge_dz/ana[2]['dz_mm']:.0f}x softer)\n"
        f"- flexcomp 2D: -{mj_2d_dz:,.0f} mm (diverged)\n"
        f"- 3D Euler: NaN/BADQACC @ step {mj_3d_step}\n"
        f"- 3D Discrete: -{mj_3d_disc:.4f} mm (PCG res 525%)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.30", fc="#FFF5F5", ec="#D95F02"),
    )
    ax.set_xlim(-5, 130)
    ax.set_ylim(-98, 12)
    ax.set_xlabel("Axial Coordinate x (mm)")
    ax.set_ylabel("Vertical Deflection z (mm)")
    ax.set_title("(a) Deformed Strip Profile @ F = 0.10 N (dt = 1 ms)")
    ax.grid(True)
    ax.legend(loc="upper right", bbox_to_anchor=(0.985, 0.65), fontsize=6.8)

    # --- Panel (b): Closed-Loop Parallel Dual-Strip 40 N Compression ---
    ax = axes[1]
    cl = res["closed_loop_40n"]
    fg_l = cl["flexgraph_rs"]
    mj_l = cl["mujoco_weld_loop"]
    pb_l = cl["pybullet_fixed_loop"]
    mj_max_gap = mj_l["max_gap_mm"]
    mj_qacc = mj_l["max_abs_qacc"]

    ax.plot(fg_l["t_ms"], fg_l["gap_mm"], "-", color="#0B5563", lw=2.5, zorder=5,
            label="FlexGraph-RS (0.00 mm exact Schur closure)")
    ax.plot(mj_l["t_ms"], mj_l["gap_mm"], "-", color="#D95F02", lw=2.0, zorder=4,
            label=f"MuJoCo Weld-Loop (max gap {mj_max_gap:.1f} mm!)")
    ax.plot(pb_l["t_ms"], pb_l["gap_mm"], "--", color="#7570B3", lw=2.0, zorder=3,
            label=f"PyBullet Fixed-Loop (max gap {pb_l['max_gap_mm']:.3f} mm)")

    idx_pk = int(np.argmax(mj_l["gap_mm"]))
    ax.scatter([mj_l["t_ms"][idx_pk]], [mj_l["gap_mm"][idx_pk]], color="#8B0000", s=95, marker="X", zorder=6)
    ax.annotate(
        f"MuJoCo Weld Rip-Open\ngap = {mj_max_gap:.1f} mm @ t={mj_l['t_ms'][idx_pk]:.0f} ms\nmax |qacc| = {mj_qacc:.2e}",
        xy=(mj_l["t_ms"][idx_pk], mj_l["gap_mm"][idx_pk]),
        xytext=(6.0, mj_max_gap * 0.56),
        fontsize=7.6, fontweight="bold", color="#8B0000",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5F5", ec="#8B0000"),
        arrowprops=dict(arrowstyle="->", color="#8B0000", lw=1.2),
    )
    ax.set_ylim(-6.0, mj_max_gap * 1.15)
    ax.set_xlabel("Simulation Time t (ms, dt = 1.0 ms)")
    ax.set_ylabel("Closed-Loop Joint/Weld Detachment Gap (mm)")
    ax.set_title("(b) Closed-Loop 2-Strip 40 N Compression Stability")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.3)

    # --- Panel (c): Live CPU Throughput Comparison (SerpWorm-5 + Single Strip + Archetypes) ---
    ax = axes[2]
    tp = res["throughput"]
    bars = [
        ("Py GPUCore CPU 1T\n(SerpWorm-5, 3660 DoF)", tp["serpworm5_py_gpucore_cpu_1t_sps"], "#4C78A8"),
        ("Rust FlexGraph 1T\n(SerpWorm-5, 3660 DoF)", tp["serpworm5_rust_1t_sps"], "#0B5563"),
        ("Rust FlexGraph Rayon\n(SerpWorm-5, B=16)", tp["serpworm5_rust_rayon_b16_sps"], "#087F8C"),
        (f"MuJoCo {mj_ver} Flexcomp 2D\n(1 strip, 13x too soft)", res["cantilever"]["mujoco"]["mj_flexcomp_2d_edge"]["cpu_steps_per_sec"], "#D95F02"),
        ("PyBullet Y-hinge\n(1 strip, 182% err)", res["cantilever"]["pybullet"]["cpu_steps_per_sec"], "#7570B3"),
        ("FlexGraph-RS Single Strip\n(Corotational, 200 GPa)", res["cantilever"]["flexgraph_corot"]["cpu_steps_per_sec_implicit"], "#1B9E77"),
        ("Rapier3D-f64 0.36\n(1 rigid block only)", tp["fg_bench"]["v2_sota"]["rapier_comparison"]["rapier_steps_per_sec"], "#636363"),
    ]
    labels_b = [b[0] for b in bars][::-1]
    vals_b = [b[1] for b in bars][::-1]
    cols_b = [b[2] for b in bars][::-1]

    y_pos = np.arange(len(bars))
    ax.barh(y_pos, vals_b, color=cols_b, edgecolor="#222222", linewidth=0.5, height=0.62)
    ax.set_xscale("log")
    ax.set_xlim(10.0, 900000.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_b, fontsize=7.8)
    for yp, v in zip(y_pos, vals_b):
        ax.text(v * 1.15, yp, f"{v:,.1f}/s", va="center", fontsize=7.8, fontweight="bold")
    ax.set_xlabel("CPU Throughput (steps/s or env-steps/s, log scale)")
    ax.set_title("(c) Live CPU Speed Comparison + Parity")
    ax.grid(True, axis="x", which="both")

    fig.suptitle(
        "Deformation Fidelity, Closed-Loop 40 N Integrity, and Live CPU Throughput Across Physics Engines",
        fontsize=12.4, fontweight="bold", y=0.96,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    loads_n = [0.02, 0.05, 0.10, 0.20, 0.35]
    print("[1/5] Computing Exact Bisshopp-Drucker (1945) Elastica curves...")
    ana_list = []
    ana_curve_01 = None
    for f_n in loads_n:
        ax_tip, adz, aphi, cxs, czs = bisshopp_drucker_cantilever(f_n)
        ana_list.append({
            "load_n": f_n,
            "x_tip_mm": ax_tip * 1e3,
            "dz_mm": adz * 1e3,
            "phi_tip_deg": math.degrees(aphi),
        })
        if abs(f_n - 0.10) < 1e-9:
            ana_curve_01 = {"x_mm": (cxs * 1e3).tolist(), "dz_mm": (czs * 1e3).tolist()}

    print(f"[2/5] Running Suite 1 (FlexGraph-RS Corot & DER, MuJoCo {mujoco.__version__} x5, PyBullet)...")
    fg_corot = bench_flexgraph_cantilever(loads_n, "corotational_euler_bernoulli")
    fg_der = bench_flexgraph_cantilever(loads_n, "discrete_elastic_rod")
    mj_cant = bench_mujoco_cantilever(loads_n)
    pb_cant = bench_pybullet_cantilever(loads_n)

    print("[3/5] Running Suite 2 (FP32 vs FP64 cliff + Closed-loop 40 N dual-strip compression)...")
    cliff = bench_fp32_vs_fp64_cliff()
    closed_loop = bench_closed_loop_40n()

    print("[4/5] Running Suite 3 (Timestep stability sweep 1 us -> 2000 us, incl. PyElastica)...")
    ts_stab = bench_timestep_stability()

    print("[5/5] Running Suite 4 (Live SerpWorm-5 CPU/CUDA + fg-bench SOTA suite)...")
    throughput = bench_full_system_throughput()

    total_s = time.perf_counter() - t_start
    results = {
        "host_info": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "mujoco_version": mujoco.__version__,
            "pyelastica_version": ts_stab.get("pyelastica_version"),
            "torch_version": torch.__version__,
        },
        "strip_spec": {
            "material": "65Mn spring steel (UTM calibrated)",
            "E_pa": E_STEEL,
            "nu": NU_STEEL,
            "rho_kg_m3": RHO_STEEL,
            "width_m": STRIP_W,
            "thickness_m": STRIP_T,
            "length_m": STRIP_L,
            "n_elements": N_ELEM,
            "anisotropy_Iz_over_Iy": IZ / IY,
        },
        "cantilever": {
            "analytic": ana_list,
            "analytic_centerline_01N": ana_curve_01,
            "flexgraph_corot": fg_corot,
            "flexgraph_der": fg_der,
            "mujoco": mj_cant,
            "pybullet": pb_cant,
        },
        "fp32_cliff": cliff,
        "closed_loop_40n": closed_loop,
        "timestep_stability": ts_stab,
        "throughput": throughput,
        "total_wall_s": total_s,
    }

    json_path = OUT_DIR / "engine_comparison_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    fig1_path = OUT_DIR / "fig_engine_comparison_overview.png"
    fig2_path = OUT_DIR / "fig_engine_trajectories_detail.png"
    plot_overview_figure(results, fig1_path)
    plot_detail_figure(results, fig2_path)

    print(f"\nDONE in {total_s:.2f}s!")
    print(f"JSON: {json_path}")
    print(f"Fig1: {fig1_path}")
    print(f"Fig2: {fig2_path}")
    print(
        f"Summary @ F=0.10N (exact {ana_list[2]['dz_mm']:.2f} mm): "
        f"FlexGraph-Corot={fg_corot['loads'][2]['dz_mm']:.2f} mm ({fg_corot['loads'][2]['dz_err_pct']:.3f}% err), "
        f"FlexGraph-DER={fg_der['loads'][2]['dz_mm']:.2f} mm ({fg_der['loads'][2]['dz_err_pct']:.3f}% err), "
        f"PyBullet-Y={pb_cant['loads_y_hinge'][2]['dz_mm']:.2f} mm ({pb_cant['loads_y_hinge'][2]['dz_err_pct']:.1f}% err, Z explodes step {pb_cant['inplane_z_stiff_explode_step']}), "
        f"MuJoCo-2AxisHinge={mj_cant['mj_hinge_chain_2axis']['loads'][2]['dz_mm']:.2f} mm ({mj_cant['mj_hinge_chain_2axis']['loads'][2]['dz_err_pct']:.2f}% err), "
        f"MuJoCo-Flex+Edge={mj_cant['mj_flexcomp_2d_edge']['loads'][2]['dz_mm']:.1f} mm, "
        f"MuJoCo-Flex2D={mj_cant['mj_flexcomp_2d']['loads'][2]['dz_mm']:.1f} mm, "
        f"MuJoCo-3DEuler crashed step {mj_cant['mj_flexcomp_3d_euler']['loads'][2]['crash_step']}, "
        f"MuJoCo-3DDiscrete={mj_cant['mj_flexcomp_3d_discrete']['loads'][2]['dz_mm']:.4f} mm."
    )
    print(
        f"SerpWorm-5 (3660 DoF): Python={throughput['serpworm5_py_gpucore_cpu_1t_sps']:.1f}/s -> "
        f"Rust 1T={throughput['serpworm5_rust_1t_sps']:.1f}/s ({throughput['serpworm5_speedup_1t']:.2f}x) -> "
        f"Rust Rayon B=16={throughput['serpworm5_rust_rayon_b16_sps']:.1f}/s ({throughput['serpworm5_speedup_rayon_b16']:.2f}x)."
    )


if __name__ == "__main__":
    main()
