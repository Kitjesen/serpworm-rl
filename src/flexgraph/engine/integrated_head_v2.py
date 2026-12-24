"""[Robot V2 · 6-Segment Integrated-Head CAD Assembly] 4-Terrain Rigid-Flex Simulation Suite.

Differs from V1 (5-seg, 14 DoF, 20 under-plate ratchet wheels r=18.0 mm, no casters, ~27.0 N):
V2 has 6 segments, 12 plates, 48 ribbons, 17 DoF (12 tendon + 5 yaw), 12 mid-span passive
ratchet wheels (r=11.5 mm, 50/50 load transfer) + 2 front CY-15A omni casters (r=7.9375 mm),
and total weight 36.76 N (see ``docs/ROBOT_VERSIONS.zh-CN.md``).

Couples the authentic 6-segment, 12-plate, 48-spring-steel-ribbon, 12-wheel
``整机总装_首尾电池_一体头部支架`` robot (``GPUCore(..., count=6, ground_contact=False)``)
two-way with 4 wide-bed physical terrain constitutive models on GPU:

  1. Dry Loose Quartz Sand (Drucker-Prager MLS-MPM, ``c ~ 0, phi = 31 deg``)
  2. Cohesive Wet Loam Soil (Cohesive Drucker-Prager MLS-MPM, ``c = 0.18 kPa, phi = 22 deg``)
  3. Discrete 3D Movable Gravel / Pebbles (Spatial-Hash Hertz-Mindlin + Type-C Rolling DEM)
  4. Living Compliant Grass & Root-Mat Turf (Cosserat Blades + Bekker-Wong Root-Mat)

Uses 24 rigid coupling bodies (12 structural plates + 12 live strip-mounted bottom
wheel hubs) with exact moment-conserving 50/50 load transfer plus all 192 flexible
spring-steel strip capsules so strip compliance, wheel traction, and head/tail overhang
dynamics emerge purely from coupled continuum/DEM/beam physics without rigid-floor cheats.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from flexgraph.continuum.granular_gpu import (
    GranularDemGpuSolver,
    MlsMpmSoilGpuSolver,
    cohesion_pa_to_hencky,
)
from flexgraph.continuum.grass_gpu import GrassTurfGpuSolver, make_grass_meadow_layout
from flexgraph.engine.terramechanics import _compute_clean_sand_hf, _make_sculpted_sand_bed
from flexgraph.math3d import quat_rotate, quat_to_mat
from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, HeightFieldSDF
from serpworm.config import HardwareConfig
from serpworm.physics.gpu_core import GPUCore, matrix
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic

REPO_ROOT = Path(__file__).resolve().parents[3]
V2_MESH_DIR = REPO_ROOT / 'assets' / 'cad' / 'meshes' / 'integrated_head_v2'

__all__ = [
    'V2_MESH_DIR',
    'V2_CASTER_RADIUS_M',
    'V2_WHEEL_HALF_EXTENTS',
    'V2_OVERHANG_COM_X_M',
    'V2_TERRAIN_ANISO_MU',
    'safe_core_gravity_z',
    'compute_live_robot_weight_n',
    'compute_v2_plate_inertia_diag',
    'compute_tendon_horn_lever',
    'compute_tendon_takeup',
    'V2SandCfg',
    'V2CohesiveSoilCfg',
    'V2MudCfg',
    'V2GravelCfg',
    'V2GrassCfg',
    'V2SandSoilTask',
    'V2GravelTask',
    'V2GrassTask',
    'run_v2_4terrain_demos',
]


def safe_core_gravity_z(core: Any, default_gz: float = -9.81) -> float:
    """Safely read signed Z gravity across GPUCore and RomHyperCore/RomCore backends."""
    fn = getattr(core, '_get_gravity_z', None)
    if callable(fn):
        return float(fn())
    g_t = getattr(core, 'gravity', None)
    if g_t is not None:
        return float(g_t[0, 0, 2].item())
    return float(default_gz)


def compute_live_robot_weight_n(core: Any, strip_mass_kg: float = 0.0) -> float:
    """Live total weight (N) for env 0 from current ``plate_masses * mass_scale``, ``strip_mass_kg``, and ``gravity_z``."""
    g_abs = abs(safe_core_gravity_z(core))
    m_plates = float((core.plate_masses[0] * core.mass_scale[0]).sum().item())
    return max((m_plates + float(strip_mass_kg)) * g_abs, 1e-4)

# Shared physical constants aligned 1:1 with Rust `fg-robots::serpworm_v2` & `v2_coupling.cu`
V2_CASTER_RADIUS_M: float = 0.0079375  # CY-15A omni ball Ø15.875 mm (5/8 in)
V2_WHEEL_HALF_EXTENTS: tuple[float, float, float] = (0.0115, 0.0095, 0.0115)  # r=11.5 mm, no upper wall plow
# Cantilever CoM x-offsets relative to plate origin (p=0 tail, p=11 head).
# Note: r_y=r_z=0 is a documented CAD-remeasure assumption (battery STL sits in assembly coords);
# GPUCore keeps com_local=0 so overhang gravity torque acts solely via _apply_overhang_gravity_torques (no double-count).
V2_OVERHANG_COM_X_M: tuple[float, float] = (0.0135, -0.0639)
# Mechanical needle-clutch + tire bearing rolling drag for 3D deformable coupling
# (3D MPM/DEM/root-mat already computes physical sinkage/bulldozing resistance via contact normal;
# avoids double-counting 1D C_rr_tire and keeps mud mu_fwd/mu_lat = 0.090 < 0.25 free-rolling).
V2_TERRAIN_ANISO_MU: dict[str, tuple[float, float, float]] = {
    'sand':   (0.032, 0.88, 0.924),
    'soil':   (0.042, 0.92, 1.058),
    'mud':    (0.055, 0.58, 0.609),
    'gravel': (0.038, 0.80, 0.880),
    'grass':  (0.028, 0.95, 1.045),
}


def compute_v2_plate_inertia_diag(
    m_plate: torch.Tensor,
    base_inertia_diag: torch.Tensor,
) -> torch.Tensor:
    """Per-plate diagonal inertia ``[..., 12, 3]`` with parallel-axis shifts for p=0 & p=11 overhangs."""
    I_scale = (m_plate / 0.28).clamp_min(1e-4)
    I_diag = (I_scale[..., None] * base_inertia_diag.reshape(*([1] * (m_plate.ndim - 1)), 1, 3)).clone()
    r0_sq = V2_OVERHANG_COM_X_M[0] ** 2
    r11_sq = V2_OVERHANG_COM_X_M[1] ** 2
    I_diag[..., 0, 1].add_(m_plate[..., 0] * r0_sq)
    I_diag[..., 0, 2].add_(m_plate[..., 0] * r0_sq)
    I_diag[..., 11, 1].add_(m_plate[..., 11] * r11_sq)
    I_diag[..., 11, 2].add_(m_plate[..., 11] * r11_sq)
    return I_diag.clamp_min(1e-6)


def compute_tendon_horn_lever(
    servo_rad: torch.Tensor,
    horn_radius_m: float,
    guide_dist_m: float,
    *,
    crank_mode: bool = True,
) -> torch.Tensor:
    """Exact nonlinear tendon horn moment arm (m), matching ``fg-solver::v2_coupling.cu``."""
    r = float(horn_radius_m)
    g = float(guide_dist_m)
    chord = torch.sqrt((g * g + r * r) - (2.0 * g * r) * torch.cos(servo_rad)).clamp_min(1e-9)
    if crank_mode:
        return (r * g * torch.sin(servo_rad).abs() / chord).clamp_max(r)
    alpha = math.acos(max(-1.0, min(1.0, r / max(g, 1e-9))))
    return torch.where(servo_rad <= alpha, (r * g * torch.sin(servo_rad).abs() / chord).clamp_max(r), torch.full_like(servo_rad, r))


def compute_tendon_takeup(
    servo_rad: torch.Tensor,
    horn_radius_m: float,
    guide_dist_m: float,
    *,
    crank_mode: bool = True,
    neutral_ref_rad: float = 0.0,
) -> torch.Tensor:
    """Exact tendon cord take-up (m) relative to ``neutral_ref_rad`` (zero preload at calibrated neutral)."""
    r = float(horn_radius_m)
    g = float(guide_dist_m)

    def _raw_takeup(sv: torch.Tensor) -> torch.Tensor:
        chord = torch.sqrt((g * g + r * r) - (2.0 * g * r) * torch.cos(sv)).clamp_min(1e-12)
        if crank_mode:
            return chord - (g - r)
        alpha = math.acos(max(-1.0, min(1.0, r / max(g, 1e-9))))
        tangent = math.sqrt(max(g * g - r * r, 0.0))
        return torch.where(sv <= alpha, chord, tangent + r * (sv - alpha)) - (g - r)

    out = _raw_takeup(servo_rad)
    if abs(float(neutral_ref_rad)) > 0.0:
        ref = torch.full_like(servo_rad, float(neutral_ref_rad))
        out = out - _raw_takeup(ref)
    return out


# ---------------------------------------------------------------------------
# Shared 6-Segment Integrated-Head Rig, Wheel Coupling & Clearance Monitors
# ---------------------------------------------------------------------------
def _load_v2_assets() -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = json.loads((V2_MESH_DIR / 'manifest.json').read_text(encoding='utf-8'))
    params = json.loads((V2_MESH_DIR / 'parameters.json').read_text(encoding='utf-8'))
    return manifest, params


def _make_v2_hardware(manifest: dict[str, Any]) -> HardwareConfig:
    base = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='soft_soil')
    return replace(
        base,
        name='integrated_head_v2',
        robot_version='v2_6seg_integrated_head',
        tendon_pairing='independent_12d',
        strip_width_m=0.020,
        strip_thickness_m=0.00022,
        stress_free_bow_m=float(manifest.get('stress_free_bow_m', 0.0237)),
        strip_chord_m=float(manifest.get('intra_spacing_m', 0.0860)),
        plate_stop_gap_m=0.048,
        tendon_rest_base_m=float(manifest.get('intra_spacing_m', 0.0860)),
        tendon_slack_m=-0.004,
        plate_masses_kg=(0.48, 0.24, 0.24, 0.24, 0.24, 0.24, 0.24, 0.24, 0.24, 0.24, 0.26, 0.68),
        servo_min_deg=26.0,
        servo_max_deg=154.0,
        servo_neutral_deg=90.0,
        servo_filter_tau_s=0.045,
        servo_slew_rad_s=6.0,
        servo_speed_limit_rad_s=6.5,
        servo_torque_limit_nm=1.77,
        yaw_filter_tau_s=0.050,
        yaw_slew_rad_s=5.0,
        yaw_speed_limit_rad_s=6.5,
        yaw_torque_limit_nm=1.77,
        yaw_hard_limit_deg=35.0,
        min_upright_cos=0.35,
        yaw_kp_nm_rad=12.0,
        yaw_kd_nms_rad=0.15,
        strip_thin_shell_compat=True,
        timoshenko_shear=True,
        tendon_neutral_ref_rad=math.radians(90.0),  # zeroes neutral-pose preload (0 N / 0 Nm / 0 J at 90 deg)
        wheel_mass_kg=0.0179,  # measured passive ratchet wheel mass (total weight remains 36.761631 N)
        wheel_radius_m=float(manifest.get('wheel_radius_m', 0.0115)),
    )


def _init_v2_rig(
    device: torch.device,
    batch: int,
    core_dt: float,
    coupling_dt: float,
    wheel_half_extents: tuple[float, float, float],
    aniso_mu: tuple[float, float, float],
    strip_capsule_radius_m: float,
) -> dict[str, Any]:
    """Instantiate floor-free 6-segment ``GPUCore`` + 12 live wheel hubs & 192 strip capsules."""
    manifest, params = _load_v2_assets()
    hw = _make_v2_hardware(manifest)

    core = GPUCore(
        count=6,
        batch=batch,
        dt=core_dt,
        device=device,
        dtype=torch.float64,
        ground_contact=False,
        plate_solver='fused_cuda' if device.type == 'cuda' else 'segment_lu',
        inputs_dir=V2_MESH_DIR,
        hardware=hw,
        elements_per_strip=8,
    )
    inter_gap = float(manifest.get('inter_gap_m', 0.0745))
    core.connector_arm = core.tensor([-inter_gap, 0.0, 0.0])
    core.anchors[:, 0] = -0.004
    core.guides[:, 0] = 0.0
    core.env_dynamics[:, 4] = float(hw.tendon_slack_m)
    if core.plate_solver == 'fused_cuda':
        core._anchors_c = core.anchors.contiguous()
        core._guides_c = core.guides.contiguous()

    core_steps = max(1, int(round(float(coupling_dt) / float(core_dt))))
    dt_tick = float(core_steps) * float(core_dt)
    weight_n = float(-core.mass_action(core.gravity)[0, :, 2].sum().item())

    strip_nodes_np = core.nodes.detach().cpu().numpy().astype(np.int64)
    sc_oa, sc_ob, sc_u0, sc_u1 = [], [], [], []
    u_vals = (0.0, 0.25, 0.50, 0.75, 1.0)
    for seg in range(6):
        oa, ob = 2 * seg, 2 * seg + 1
        for _ in range(8):
            for s_i in range(4):
                sc_oa.append(oa)
                sc_ob.append(ob)
                sc_u0.append(u_vals[s_i])
                sc_u1.append(u_vals[s_i + 1])

    # Left (+y_w) strip index 6 (-67.5 deg) & Right (-y_w) strip index 5 (-112.5 deg)
    wheel_mid_nids = [int(strip_nodes_np[8 * s + st, 4]) for s in range(6) for st in (6, 5)]
    wheel_seg_ids = [s for s in range(6) for _ in (0, 1)]
    wheel_mid_nids_t = torch.tensor(wheel_mid_nids, device=device, dtype=torch.long)
    wheel_seg_ids_t = torch.tensor(wheel_seg_ids, device=device, dtype=torch.long)

    seg_mid_rest = 0.5 * (core.rest[0, 0:12:2, :3] + core.rest[0, 1:12:2, :3])
    # Preserve authentic CAD L/R wheel asymmetry relative to segment midpoint:
    # left (+y=0.026557, z=-0.066728) vs right (-y=-0.028404, z=-0.065962) -> dy=1.847 mm, dz=0.766 mm.
    w_left_rel = torch.tensor(manifest['wheel_left_rel_seg_mid_w'], device=device, dtype=core.dtype)
    w_right_rel = torch.tensor(manifest['wheel_right_rel_seg_mid_w'], device=device, dtype=core.dtype)
    w_rel_pair = torch.stack((w_left_rel, w_right_rel), dim=0)  # [2, 3]
    w_target_rest = seg_mid_rest[wheel_seg_ids_t] + w_rel_pair.repeat(6, 1)  # [12, 3]
    delta_w_loc = (w_target_rest - core.rest[0, wheel_mid_nids_t, :3]).contiguous()  # [12, 3]

    wheel_r = float(manifest.get('wheel_radius_m', 0.0115))
    box_z_off = float(wheel_half_extents[2]) - wheel_r
    box_local_off = torch.tensor(
        [[0.0, 0.0, box_z_off]] * 12, device=device, dtype=torch.float32,
    ).contiguous()

    # Twin front CY-15A omni ball casters (短档 + 1 mm shim, Ø15.875 mm spheres, r=0.0079375 m)
    caster_r = float(manifest.get('front_caster_radius_m', V2_CASTER_RADIUS_M))
    caster_r_eff = max(caster_r, 0.0125)  # CY-15A steel flange housing + ball bearing footprint
    caster_centers = manifest.get(
        'front_casters_rel_p11_m',
        [[-0.11120, +0.03000, -0.070607], [-0.11120, -0.03000, -0.070607]],
    )
    caster_bot_z = float(manifest.get('front_caster_bot_z_rel_plate_m', -0.078545))
    front_caster_box_z = caster_bot_z + caster_r_eff
    front_box_off = torch.tensor(
        [
            [float(caster_centers[0][0]), float(caster_centers[0][1]), front_caster_box_z],
            [float(caster_centers[1][0]), float(caster_centers[1][1]), front_caster_box_z],
        ],
        device=device,
        dtype=torch.float32,
    ).contiguous()
    box_owner_14 = torch.cat(
        (torch.arange(12, 24, device=device, dtype=torch.int32),
         torch.tensor([11, 11], device=device, dtype=torch.int32)),
        dim=0,
    ).contiguous()
    # Equal hx=hy=hz=caster_r_eff flags sphere + vertical flange SDF colliders for twin CY-15A casters
    box_half_14 = torch.tensor(
        [wheel_half_extents] * 12 + [(caster_r_eff, caster_r_eff, caster_r_eff)] * 2,
        device=device, dtype=torch.float32,
    ).contiguous()
    box_aniso_14 = torch.tensor(
        [aniso_mu] * 12 + [(0.015, 0.015, 0.015)] * 2, device=device, dtype=torch.float32,
    ).contiguous()

    # Exact CAD lowest wheel bottom rel plate rest center
    rest_wheel_bot_z = float(core.rest[0, 0, 2].item()) + float(manifest['wheel_bot_z_rel_plate_m'])

    plate_mass_12 = (core.plate_masses * core.mass_scale[:, None]).to(torch.float32).contiguous()
    # Numerical virtual coupling mass (kg) for explicit MPM/DEM/Grass stability — distinct from physical wheel_mass_kg=0.0179
    wheel_virtual_mass = torch.full((batch, 12), 0.22, device=device, dtype=torch.float32)
    couple_mass_24 = torch.cat((plate_mass_12, wheel_virtual_mass), dim=1).contiguous()
    core.plate_inertia_per_plate = compute_v2_plate_inertia_diag(core.plate_masses_base[None], core.plate_inertia_diag)[0]
    com_off = torch.zeros((12, 3), device=device, dtype=core.dtype)
    com_off[0, 0] = V2_OVERHANG_COM_X_M[0]
    com_off[11, 0] = V2_OVERHANG_COM_X_M[1]
    core.plate_com_offsets = com_off
    has_wh = torch.zeros((12,), device=device, dtype=torch.bool)
    has_wh[[0, 2, 4, 6, 8, 10, 11]] = True
    core.plate_has_wheel = has_wh
    core.caster_plate_mask.zero_()
    core.caster_plate_mask[11] = True
    core.caster_radius = caster_r
    radii_p = torch.full((12,), wheel_r, device=device, dtype=core.dtype)
    radii_p[11] = caster_r
    core.plate_wheel_radii = radii_p
    if core.device.type == 'cuda' and core.plate_solver == 'fused_cuda':
        core.capture(core_steps)
    area_s = float(core.parameters['strip_width_m']) * float(core.parameters['strip_thickness_m'])
    strip_mass_kg = float(core.lengths.sum().item()) * area_s * float(core.parameters['steel_density_kg_m3'])

    # Extreme underside sample points relative to p=11 (head) & p=0 (tail) for ground-clearance audit
    head_pts_loc = torch.tensor(
        [
            [-0.078, 0.0, -0.055],       # head CF plate bottom rim
            [-0.111, +0.030, -0.044],    # PA12 integrated bracket lower-left rim
            [-0.111, -0.030, -0.044],    # PA12 integrated bracket lower-right rim
            [-0.048, -0.066, -0.0535],   # head battery cradle lower-right corner
            [-0.048, +0.066, -0.0535],   # head battery cradle lower-left corner
            [-0.145, 0.0, -0.0347],      # LiDAR MID-360 lower bezel
        ],
        device=device, dtype=core.dtype,
    )
    tail_pts_loc = torch.tensor(
        [
            [0.040, -0.068, -0.0520],   # tail battery cradle lower-right corner
            [0.040, +0.068, -0.0520],   # tail battery cradle lower-left corner
            [0.070, 0.0, -0.0510],      # tail rear-most corner
        ],
        device=device, dtype=core.dtype,
    )

    grass_body_radii_24 = torch.zeros((batch, 24), device=device, dtype=torch.float32)
    grass_body_radii_24[:, :12] = 0.048
    grass_cap_a_loc = torch.tensor(
        [[-0.030, 0.0, -0.012], [0.012, 0.0, -0.010]], device=device, dtype=torch.float32,
    ).contiguous()
    grass_cap_b_loc = torch.tensor(
        [[-0.125, 0.0, -0.004], [0.062, 0.0, -0.010]], device=device, dtype=torch.float32,
    ).contiguous()
    grass_cap_r = torch.tensor([0.044, 0.044], device=device, dtype=torch.float32).contiguous()
    grass_cap_owner = torch.tensor([11, 0], device=device, dtype=torch.int32).contiguous()

    return {
        'manifest': manifest,
        'params': params,
        'hw': hw,
        'core': core,
        'core_steps': core_steps,
        'dt_tick': dt_tick,
        'weight_n': weight_n,
        'strip_mass_kg': strip_mass_kg,
        'strip_nodes_np': strip_nodes_np,
        'strip_knot_ids_t': torch.tensor(strip_nodes_np[:, (0, 2, 4, 6, 8)], device=device, dtype=torch.long),
        'strip_pa_ids': torch.tensor(strip_nodes_np[:, 0], device=device, dtype=torch.long),
        'strip_pb_ids': torch.tensor(strip_nodes_np[:, -1], device=device, dtype=torch.long),
        'strip_mid_ids': torch.tensor(strip_nodes_np[:, (2, 4, 6)], device=device, dtype=torch.long),
        'clamp_off_a': core.transforms[:, 0, 0, :3].to(torch.float32).contiguous(),
        'clamp_off_b': core.transforms[:, -1, 1, :3].to(torch.float32).contiguous(),
        'sc_r': torch.full((192,), float(strip_capsule_radius_m), device=device, dtype=torch.float32),
        'sc_oa': torch.tensor(sc_oa, device=device, dtype=torch.int32),
        'sc_ob': torch.tensor(sc_ob, device=device, dtype=torch.int32),
        'sc_u0': torch.tensor(sc_u0, device=device, dtype=torch.float32),
        'sc_u1': torch.tensor(sc_u1, device=device, dtype=torch.float32),
        'wheel_mid_nids_t': wheel_mid_nids_t,
        'wheel_seg_ids_t': wheel_seg_ids_t,
        'delta_w_loc': delta_w_loc,
        'box_local_off': box_local_off,
        'front_box_off': front_box_off,
        'box_owner': box_owner_14,
        'box_half': box_half_14,
        'box_aniso': box_aniso_14,
        'zero_radii_24': torch.zeros((batch, 24), device=device, dtype=torch.float32),
        'grass_body_radii_24': grass_body_radii_24.contiguous(),
        'grass_cap_a_loc': grass_cap_a_loc,
        'grass_cap_b_loc': grass_cap_b_loc,
        'grass_cap_r': grass_cap_r,
        'grass_cap_owner': grass_cap_owner,
        'couple_mass_24': couple_mass_24,
        'wheel_radius_m': wheel_r,
        'caster_radius_m': caster_r,
        'caster_pts_loc': torch.tensor(
            [
                [float(caster_centers[0][0]), float(caster_centers[0][1]), caster_bot_z],
                [float(caster_centers[1][0]), float(caster_centers[1][1]), caster_bot_z],
            ],
            device=device, dtype=core.dtype,
        ),
        'mid_hull_bot_loc': torch.tensor([[0.0, 0.0, -0.055]], device=device, dtype=core.dtype),
        'rest_wheel_bot_z': rest_wheel_bot_z,
        'wheel_mounts_rel': np.stack(
            (np.asarray(manifest['wheel_left_rel_seg_mid_w'], dtype=np.float32),
             np.asarray(manifest['wheel_right_rel_seg_mid_w'], dtype=np.float32)),
            axis=0,
        ),
        'head_pts_loc': head_pts_loc,
        'tail_pts_loc': tail_pts_loc,
    }


def _zero_core_state(core: GPUCore, neutral_rad: float = math.pi * 0.5) -> None:
    core.x.copy_(core.rest)
    core.v.zero_()
    core.servo.fill_(float(neutral_rad))
    core.target.fill_(float(neutral_rad))
    core.yaw.zero_()
    core.spin.zero_()
    core.angle.zero_()
    core.memory.zero_()
    core.ratchet_play.zero_()
    core.soil_sinkage.zero_()
    core.tension.zero_()
    core.support.zero_()
    core.failed.fill_(False)


def _init_core_for_policy(core: GPUCore, hw: HardwareConfig, rig: dict[str, Any]) -> float:
    """Pre-settle 90 deg neutral tendons in zero gravity to match RL starting posture."""
    neutral = math.radians(float(hw.servo_neutral_deg))
    core.target.fill_(neutral)
    core.servo.fill_(neutral)
    g_bak = core.gravity.clone()
    core.gravity.zero_()
    step_sz = int(rig['core_steps'])
    n_iter = max(1, round(40.0 / float(step_sz)))
    for _ in range(n_iter):
        core.advance_steps(step_sz)
    core.gravity.copy_(g_bak)
    core.v.zero_()
    core.spin.zero_()
    core.angle.zero_()
    core.memory.zero_()
    core.ratchet_play.zero_()
    core.soil_sinkage.zero_()
    core.failed.fill_(False)
    w_poses, _, _ = _compute_wheel_poses_and_boxes(core, rig)
    return float((w_poses[0, :, 2].min() - float(hw.wheel_radius_m)).item())


def _compute_wheel_poses_and_boxes(
    core: GPUCore,
    rig: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute live 12 strip wheel-hub poses ``[B, 12, 7]``, velocities ``[B, 12, 6]`` & 14 terrain OBBs."""
    qa = core.x[:, 0:12:2, 3:7]
    qb = core.x[:, 1:12:2, 3:7]
    dot = (qa * qb).sum(dim=-1, keepdim=True)
    q_seg = qa + torch.where(dot < 0.0, -qb, qb)
    q_seg = q_seg / torch.linalg.vector_norm(q_seg, dim=-1, keepdim=True).clamp_min(1e-9)

    q_w = q_seg[:, rig['wheel_seg_ids_t'], :]
    dr_w = quat_rotate(q_w, rig['delta_w_loc'][None])
    p_w = core.x[:, rig['wheel_mid_nids_t'], :3] + dr_w
    w_seg = 0.5 * (core.v[:, 0:12:2, 3:6] + core.v[:, 1:12:2, 3:6])
    w_w = w_seg[:, rig['wheel_seg_ids_t'], :]
    v_w_lin = core.v[:, rig['wheel_mid_nids_t'], :3] + torch.cross(w_w, dr_w, dim=-1)
    v_w = torch.cat((v_w_lin, w_w), dim=-1).to(torch.float32).contiguous()
    q_w32 = q_w.to(torch.float32).contiguous()
    p_w32 = p_w.to(torch.float32).contiguous()
    wheel_poses = torch.cat((p_w32, q_w32), dim=-1).contiguous()

    bp_12 = p_w32 + quat_rotate(q_w32, rig['box_local_off'][None])
    p_11 = core.x[:, 11, :3].to(torch.float32)
    q_11 = core.x[:, 11, 3:7].to(torch.float32)[:, None, :].expand(core.batch, 2, 4).contiguous()
    bp_f = p_11[:, None, :] + quat_rotate(q_11, rig['front_box_off'][None])
    bp_14 = torch.cat((bp_12, bp_f), dim=1).contiguous()
    bq_14 = torch.cat((q_w32, q_11), dim=1).contiguous()
    boxes = (bp_14, bq_14, rig['box_half'], rig['box_owner'])
    return wheel_poses, v_w, boxes


def _build_live_strip_capsules(
    core: GPUCore,
    rig: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build all 192 virtual-work strip capsules directly from live ``GPUCore`` beam nodes & 48.5 mm clamps."""
    B = core.batch
    pa_ids = rig['strip_pa_ids']
    pb_ids = rig['strip_pb_ids']
    xa = core.x[:, pa_ids, :3].to(torch.float32) + quat_rotate(
        core.x[:, pa_ids, 3:7].to(torch.float32), rig['clamp_off_a'][None]
    )
    xb = core.x[:, pb_ids, :3].to(torch.float32) + quat_rotate(
        core.x[:, pb_ids, 3:7].to(torch.float32), rig['clamp_off_b'][None]
    )
    xm = core.x[:, rig['strip_mid_ids'], :3].to(torch.float32)  # [B, 48, 3, 3]
    knots = torch.cat((xa[:, :, None, :], xm, xb[:, :, None, :]), dim=2)  # [B, 48, 5, 3]
    sc_a = knots[:, :, :-1, :].reshape(B, 192, 3).contiguous()
    sc_b = knots[:, :, 1:, :].reshape(B, 192, 3).contiguous()
    return sc_a, sc_b, rig['sc_r'], rig['sc_oa'], rig['sc_ob'], rig['sc_u0'], rig['sc_u1']


def _build_live_grass_hull_capsules(
    core: GPUCore,
    rig: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform head PA12/battery/LiDAR & tail battery overhang capsules into world frame."""
    owners = rig['grass_cap_owner'].long()
    p_o = core.x[:, owners, :3].to(torch.float32)
    q_o = core.x[:, owners, 3:7].to(torch.float32)
    cap_a = (p_o + quat_rotate(q_o, rig['grass_cap_a_loc'][None])).contiguous()
    cap_b = (p_o + quat_rotate(q_o, rig['grass_cap_b_loc'][None])).contiguous()
    return cap_a, cap_b, rig['grass_cap_r'], rig['grass_cap_owner']


def _transfer_24_to_12_wrench(
    core: GPUCore,
    wrench_24: torch.Tensor,
    wheel_pos_12: torch.Tensor,
) -> torch.Tensor:
    """Conserve total force & moment identically while splitting 12 wheel hub wrenches 50/50 onto plates."""
    B = core.batch
    w_12 = wrench_24[:, :12, :].to(core.dtype).clone()
    p_pl = core.x[:, :12, :3]
    w_wh = wrench_24[:, 12:24, :].to(core.dtype).reshape(B, 6, 2, 6)
    p_wh = wheel_pos_12.to(core.dtype).reshape(B, 6, 2, 3)

    F_half = 0.5 * w_wh[..., :3]
    T_half = 0.5 * w_wh[..., 3:6]

    w_12[:, 0:12:2, :3] += F_half.sum(dim=2)
    w_12[:, 1:12:2, :3] += F_half.sum(dim=2)
    w_12[:, 0:12:2, 3:6] += (T_half + torch.cross(p_wh - p_pl[:, 0:12:2, None, :], F_half, dim=-1)).sum(dim=2)
    w_12[:, 1:12:2, 3:6] += (T_half + torch.cross(p_wh - p_pl[:, 1:12:2, None, :], F_half, dim=-1)).sum(dim=2)
    return w_12


_CLAMP_STAT_KEYS: tuple[str, ...] = (
    'n_force_clamped',
    'n_torque_clamped',
    'n_dv_clamped',
    'n_dw_clamped',
    'raw_force_l2',
    'applied_force_l2',
    'raw_impulse_l2',
    'applied_impulse_l2',
)
_OVERHANG_CONST_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _flush_clamp_stats(stats_gpu: torch.Tensor) -> dict[str, float]:
    vals = stats_gpu.detach().cpu().tolist()
    return {k: float(v) for k, v in zip(_CLAMP_STAT_KEYS, vals)}


def _clip_vec3(v: torch.Tensor, cap: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Isotropic L2-norm safety clip preserving force/torque direction."""
    n = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    cap_f = float(cap)
    scale = (cap_f / n.clamp_min(1e-12)).clamp_max(1.0)
    return v * scale, n.squeeze(-1) > cap_f


def _apply_n_plate_wrench_impulse(
    core: GPUCore,
    wrench_12: torch.Tensor,
    dt_c: float,
    *,
    force_clip: float = 120.0,
    torque_clip: float = 12.0,
    max_dv_lin: float = 1.0,
    max_dv_ang: float = 120.0,
    stats_out: dict[str, float] | None = None,
    stats_gpu: torch.Tensor | None = None,
) -> None:
    """Symplectic velocity impulse ``dv = M^-1 * wrench * dt_c`` on all ``P=12`` rigid plates."""
    P = core.P
    dt_f = float(dt_c)
    w_c = wrench_12.to(core.dtype)
    f_raw = w_c[:, :P, :3]
    tau_raw = w_c[:, :P, 3:6]
    f, f_over = _clip_vec3(f_raw, force_clip)
    tau, tau_over = _clip_vec3(tau_raw, torque_clip)

    m_plate = (core.plate_masses * core.mass_scale[:, None]).clamp_min(1e-4)
    R = quat_to_mat(core.x[:, :P, 3:7])
    # Exact 6x6 spatial CoM Schur-complement impulse for plates with offset CoM (p=0, p=11):
    # tau_c = tau - r_w x f; dv_c = f*(dt/m); dw = R*((R^T*tau_c)*dt/I_cm); dv_p = dv_c - dw x r_w.
    key = (core.device, core.dtype)
    r_ends = _OVERHANG_CONST_CACHE.get(key)
    if r_ends is None:
        r_ends = torch.tensor(
            [[V2_OVERHANG_COM_X_M[0], 0.0, 0.0], [V2_OVERHANG_COM_X_M[1], 0.0, 0.0]],
            device=core.device, dtype=core.dtype,
        )
        _OVERHANG_CONST_CACHE[key] = r_ends
    r_loc_all = torch.zeros((P, 3), device=core.device, dtype=core.dtype)
    if P >= 12:
        r_loc_all[0] = r_ends[0]
        r_loc_all[11] = r_ends[1]
    r_w = (R @ r_loc_all[None, :, :, None])[..., 0]
    tau_c = tau - torch.cross(r_w, f, dim=-1)

    I_scale = (m_plate / 0.28).clamp_min(1e-4)
    I_cm_diag = (I_scale[:, :, None] * core.plate_inertia_diag[None, None, :]).clamp_min(1e-6)
    tau_c_loc = (R.transpose(-1, -2) @ tau_c[..., None])[..., 0]
    dw_loc = tau_c_loc * (dt_f / I_cm_diag)
    dv_ang_raw = (R @ dw_loc[..., None])[..., 0]
    dv_ang, dw_over = _clip_vec3(dv_ang_raw, max_dv_ang)

    dv_c_raw = f * ((1.0 / m_plate)[:, :, None] * dt_f)
    dv_c, dv_over = _clip_vec3(dv_c_raw, max_dv_lin)
    dv_lin = dv_c - torch.cross(dv_ang, r_w, dim=-1)

    if stats_gpu is not None:
        raw_imp = f_raw * dt_f
        app_imp = m_plate[:, :, None] * dv_lin
        stats_gpu[0].add_(f_over.sum(dtype=stats_gpu.dtype))
        stats_gpu[1].add_(tau_over.sum(dtype=stats_gpu.dtype))
        stats_gpu[2].add_(dv_over.sum(dtype=stats_gpu.dtype))
        stats_gpu[3].add_(dw_over.sum(dtype=stats_gpu.dtype))
        stats_gpu[4].add_(torch.linalg.vector_norm(f_raw))
        stats_gpu[5].add_(torch.linalg.vector_norm(f))
        stats_gpu[6].add_(torch.linalg.vector_norm(raw_imp))
        stats_gpu[7].add_(torch.linalg.vector_norm(app_imp))
    elif stats_out is not None:
        raw_imp = f_raw * dt_f
        app_imp = m_plate[:, :, None] * dv_lin
        updates = {
            'n_force_clamped': float(f_over.sum().item()),
            'n_torque_clamped': float(tau_over.sum().item()),
            'n_dv_clamped': float(dv_over.sum().item()),
            'n_dw_clamped': float(dw_over.sum().item()),
            'raw_force_l2': float(torch.linalg.vector_norm(f_raw).item()),
            'applied_force_l2': float(torch.linalg.vector_norm(f).item()),
            'raw_impulse_l2': float(torch.linalg.vector_norm(raw_imp).item()),
            'applied_impulse_l2': float(torch.linalg.vector_norm(app_imp).item()),
        }
        for k, v in updates.items():
            stats_out[k] = float(stats_out.get(k, 0.0)) + v

    core.v[:, :P, :3].add_(dv_lin)
    core.v[:, :P, 3:6].add_(dv_ang)


def _apply_overhang_gravity_torques(core: GPUCore, dt_c: float) -> None:
    """No-op for uniform gravity on offset-CoM rigid plates (exact free fall gives ``alpha == 0``).

    With the full 6x6 spatial inertia ``M = [[mI, -m[r]x], [m[r]x, I_o]]`` inside ``GPUCore.plate_mass()``
    and the Schur-complement CoM impulse in ``_apply_n_plate_wrench_impulse``, uniform gravity yields
    ``a_p = g, alpha = 0`` in free fall and exact cantilever moments ``r x F`` when supported.
    Retained as a safe public symbol for backward compatibility with callers and tests.
    """
    _ = (safe_core_gravity_z(core), float(dt_c))
    return


def _apply_bed_floor_contact(
    core: GPUCore,
    rig: dict[str, Any],
    wheel_poses: torch.Tensor,
    z_floor: float,
    dt_c: float,
    *,
    kn_floor: float = 5000.0,
    cn_floor: float = 40.0,
    mu_floor: float = 0.35,
) -> None:
    """Enforce unilateral Kelvin-Voigt + Coulomb floor support on wheels, casters, and plate hulls."""
    B = core.batch
    zf = float(z_floor)
    dt_f = float(dt_c)
    w_floor = torch.zeros((B, 12, 6), device=core.device, dtype=core.dtype)
    has_hit = False

    def _accum_points(
        p_pts: torch.Tensor,
        p_pl: torch.Tensor,
        v_lin_pl: torch.Tensor,
        v_ang_pl: torch.Tensor,
        *,
        mu_iso: float = mu_floor,
        plate_q: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        pen = zf - p_pts[..., 2]
        mask = pen > 0.0
        if not bool(mask.any()):
            return None
        arm = p_pts - p_pl
        v_pt = v_lin_pl + torch.cross(v_ang_pl, arm, dim=-1)
        vz = v_pt[..., 2]
        fz = torch.where(mask, (kn_floor * pen - cn_floor * vz).clamp_min(0.0), torch.zeros_like(pen))
        v_h = v_pt[..., :2]
        if plate_q is not None:
            qx, qy, qz, qw = plate_q[..., 0], plate_q[..., 1], plate_q[..., 2], plate_q[..., 3]
            r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
            r10 = 2.0 * (qx * qy + qz * qw)
            un = torch.hypot(r00, r10)
            ux = torch.where(un > 1e-9, r00 / un.clamp_min(1e-9), torch.ones_like(r00))
            uy = torch.where(un > 1e-9, r10 / un.clamp_min(1e-9), torch.zeros_like(r10))
            lx, ly = -uy, ux
            v_x = v_h[..., 0] * ux + v_h[..., 1] * uy
            v_y = v_h[..., 0] * lx + v_h[..., 1] * ly
            mu_x = torch.where(v_x < 0.0, torch.full_like(v_x, 0.04), torch.full_like(v_x, 0.80))
            mu_y = torch.full_like(v_y, 0.85)
            tx_f = -20.0 * v_x
            ty_f = -20.0 * v_y
            rad = torch.hypot(
                tx_f / (mu_x * fz).clamp_min(1e-12),
                ty_f / (mu_y * fz).clamp_min(1e-12),
            )
            inv_rad = torch.where(rad > 1.0, 1.0 / rad.clamp_min(1e-12), torch.ones_like(rad))
            tx_f = tx_f * inv_rad
            ty_f = ty_f * inv_rad
            fx = tx_f * ux + ty_f * lx
            fy = tx_f * uy + ty_f * ly
            f_xy = torch.where(mask[..., None] & (fz[..., None] > 0.0), torch.stack((fx, fy), dim=-1), torch.zeros_like(v_h))
        else:
            vh_norm = torch.linalg.vector_norm(v_h, dim=-1, keepdim=True)
            scale_t = torch.minimum(
                torch.full_like(vh_norm, 20.0),
                mu_iso * fz[..., None] / vh_norm.clamp_min(1e-6),
            )
            f_xy = torch.where(mask[..., None] & (fz[..., None] > 0.0), -scale_t * v_h, torch.zeros_like(v_h))
        f_vec = torch.cat((f_xy, fz[..., None]), dim=-1)
        tau_vec = torch.cross(arm, f_vec, dim=-1)
        return f_vec, tau_vec

    # 1. 12 strip wheel bottoms (split 50/50 onto adjacent even/odd plates) with anisotropic ratchet friction
    p_wh_bot = wheel_poses[:, :, :3].to(core.dtype).clone()
    p_wh_bot[..., 2].sub_(float(rig['wheel_radius_m']))
    if bool((p_wh_bot[..., 2] < zf).any()):
        p_wh_6x2 = p_wh_bot.reshape(B, 6, 2, 3)
        for parity in (0, 1):
            pl_idx = slice(parity, 12, 2)
            res = _accum_points(
                p_wh_6x2,
                core.x[:, pl_idx, :3][:, :, None, :],
                core.v[:, pl_idx, :3][:, :, None, :],
                core.v[:, pl_idx, 3:6][:, :, None, :],
                plate_q=core.x[:, pl_idx, 3:7][:, :, None, :],
            )
            if res is not None:
                f_v, t_v = res
                w_floor[:, pl_idx, :3].add_(0.5 * f_v.sum(dim=2))
                w_floor[:, pl_idx, 3:6].add_(0.5 * t_v.sum(dim=2))
                has_hit = True

    # 2. Plate 11 casters (low isotropic friction 0.02) + head underside hull (0.35)
    c_pts_loc = rig['caster_pts_loc']
    nc = int(c_pts_loc.shape[0])
    p11 = core.x[:, 11:12, :3]
    q11_c = core.x[:, 11:12, 3:7].expand(B, nc, 4)
    w_cast = p11 + quat_rotate(q11_c, c_pts_loc[None].expand(B, nc, 3))
    res_c = _accum_points(
        w_cast,
        p11.expand(B, nc, 3),
        core.v[:, 11:12, :3].expand(B, nc, 3),
        core.v[:, 11:12, 3:6].expand(B, nc, 3),
        mu_iso=0.02,
    )
    if res_c is not None:
        w_floor[:, 11, :3].add_(res_c[0].sum(dim=1))
        w_floor[:, 11, 3:6].add_(res_c[1].sum(dim=1))
        has_hit = True

    h_pts_loc = rig['head_pts_loc']
    nh = int(h_pts_loc.shape[0])
    q11_h = core.x[:, 11:12, 3:7].expand(B, nh, 4)
    w_head = p11 + quat_rotate(q11_h, h_pts_loc[None].expand(B, nh, 3))
    res_h = _accum_points(
        w_head,
        p11.expand(B, nh, 3),
        core.v[:, 11:12, :3].expand(B, nh, 3),
        core.v[:, 11:12, 3:6].expand(B, nh, 3),
        mu_iso=0.35,
    )
    if res_h is not None:
        w_floor[:, 11, :3].add_(res_h[0].sum(dim=1))
        w_floor[:, 11, 3:6].add_(res_h[1].sum(dim=1))
        has_hit = True

    # 3. Plate 0 tail underside hull
    nt = int(rig['tail_pts_loc'].shape[0])
    p0 = core.x[:, 0:1, :3]
    q0 = core.x[:, 0:1, 3:7].expand(B, nt, 4)
    w_tail = p0 + quat_rotate(q0, rig['tail_pts_loc'][None].expand(B, nt, 3))
    res_t = _accum_points(
        w_tail,
        p0.expand(B, nt, 3),
        core.v[:, 0:1, :3].expand(B, nt, 3),
        core.v[:, 0:1, 3:6].expand(B, nt, 3),
    )
    if res_t is not None:
        w_floor[:, 0, :3].add_(res_t[0].sum(dim=1))
        w_floor[:, 0, 3:6].add_(res_t[1].sum(dim=1))
        has_hit = True

    # 4. Intermediate plate structural bottom clearances (plates 1..10)
    q_mid = core.x[:, 1:11, 3:7]
    p_mid_bot = core.x[:, 1:11, :3] + quat_rotate(q_mid, rig['mid_hull_bot_loc'][None].expand(B, 10, 3))
    res_m = _accum_points(p_mid_bot, core.x[:, 1:11, :3], core.v[:, 1:11, :3], core.v[:, 1:11, 3:6])
    if res_m is not None:
        w_floor[:, 1:11, :3].add_(res_m[0])
        w_floor[:, 1:11, 3:6].add_(res_m[1])
        has_hit = True

    if has_hit:
        _apply_n_plate_wrench_impulse(
            core, w_floor, dt_f,
            force_clip=160.0, torque_clip=16.0, max_dv_lin=1.0, max_dv_ang=120.0,
        )


def _compute_v2_gait_with_heading(
    core: GPUCore,
    hw: HardwareConfig,
    wheel_pos_12: torch.Tensor,
    sim_time_s: float,
    settle_s: float,
    ramp_s: float,
    rope_amp_deg: float,
    yaw_amp_deg: float,
    period_s: float,
    rope_phase_deg: float,
    heading_kp_y: float,
    heading_kp_psi: float,
    *,
    dt_tick: float | None = None,
    apply_servo_filter: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """6-segment 60 deg peristaltic gait + front yaw heading controller.

    When ``apply_servo_filter=True`` and ``dt_tick`` is provided, applies the same
    first-order exponential filter and slew-rate cap as ``_V2RLPolicyController._step_actuator``
    relative to ``core.target`` / ``core.yaw``; defaults to raw sinusoidal commands for
    open-loop compatibility.
    """
    B = core.batch
    dev = core.device
    t_gait = max(0.0, float(sim_time_s) - float(settle_s))
    sv_lo_deg = float(hw.servo_min_deg) + 2.0
    sv_hi_deg = float(hw.servo_max_deg) - 2.0
    sv_mid_deg = float(hw.servo_neutral_deg)
    sv_amp_deg = min(float(rope_amp_deg), sv_hi_deg - sv_mid_deg, sv_mid_deg - sv_lo_deg)
    u_r = min(1.0, max(0.0, t_gait / max(float(ramp_s), 1e-6))) if ramp_s > 0.0 else 1.0
    ramp = u_r * u_r * (3.0 - 2.0 * u_r)
    ph = 2.0 * math.pi * t_gait / float(period_s)
    r_step = math.radians(rope_phase_deg)
    y_step = math.radians(72.0)

    tgt_list: list[float] = []
    for seg in range(6):
        deg = sv_mid_deg + sv_amp_deg * ramp * math.sin(ph + seg * r_step)
        rad = math.radians(max(sv_lo_deg, min(sv_hi_deg, deg)))
        tgt_list.extend((rad, rad))
    tgt = torch.tensor(tgt_list, device=dev, dtype=core.dtype)[None, :].expand(B, 12).contiguous()

    yw = torch.tensor(
        [math.radians(yaw_amp_deg * ramp * math.sin(ph + j * y_step)) for j in range(5)],
        device=dev, dtype=core.dtype,
    )[None, :].expand(B, 5).contiguous()

    if heading_kp_y > 0.0 or heading_kp_psi > 0.0:
        w_mid = wheel_pos_12.to(core.dtype).reshape(B, 6, 2, 3).mean(dim=2)  # [B, 6, 3]
        y_err = w_mid[:, :, 1].mean(dim=1)
        dx_ht = (w_mid[:, 0, 0] - w_mid[:, 5, 0]).clamp_min(0.25)
        dy_ht = w_mid[:, 5, 1] - w_mid[:, 0, 1]
        psi = torch.atan2(dy_ht, dx_ht)
        steer = (heading_kp_y * y_err + heading_kp_psi * psi).clamp(-0.08, 0.08)
        yw = yw + steer[:, None]
    if apply_servo_filter and dt_tick is not None:
        dt_f = max(float(dt_tick), 1e-6)
        g_s = 1.0 - math.exp(-dt_f / max(float(hw.servo_filter_tau_s), 1e-4))
        s_cap = max(float(hw.servo_slew_rad_s), 1e-3) * dt_f
        g_y = 1.0 - math.exp(-dt_f / max(float(hw.yaw_filter_tau_s), 1e-4))
        y_cap = max(float(hw.yaw_slew_rad_s), 1e-3) * dt_f
        ten_lo = math.radians(max(float(hw.servo_min_deg), 4.0))
        ten_hi = math.radians(min(float(hw.servo_max_deg), 176.0))
        yaw_lim = math.radians(float(hw.yaw_hard_limit_deg))
        tgt = (core.target + (g_s * (tgt - core.target)).clamp(-s_cap, s_cap)).clamp(ten_lo, ten_hi)
        yw = (core.yaw + (g_y * (yw - core.yaw)).clamp(-y_cap, y_cap)).clamp(-yaw_lim, yaw_lim)
    return tgt, yw


def _sample_head_tail_clearances(
    core: GPUCore,
    rig: dict[str, Any],
    z_ground_fn,
) -> tuple[float, float]:
    """Evaluate lowest head/tail structural clearance (mm) against local terrain elevation."""
    p_head = core.x[0, 11, :3]
    q_head = core.x[0, 11, 3:7].expand(rig['head_pts_loc'].shape[0], 4)
    w_head = (p_head[None, :] + quat_rotate(q_head, rig['head_pts_loc'])).to(torch.float32)
    zg_h = z_ground_fn(w_head[:, :2])
    head_clr_mm = float(((w_head[:, 2] - zg_h) * 1000.0).min().item())

    p_tail = core.x[0, 0, :3]
    q_tail = core.x[0, 0, 3:7].expand(rig['tail_pts_loc'].shape[0], 4)
    w_tail = (p_tail[None, :] + quat_rotate(q_tail, rig['tail_pts_loc'])).to(torch.float32)
    zg_t = z_ground_fn(w_tail[:, :2])
    tail_clr_mm = float(((w_tail[:, 2] - zg_t) * 1000.0).min().item())
    return head_clr_mm, tail_clr_mm


def _make_walled_bed_sdf(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_bottom: float,
    z_top: float,
) -> ComposableSDFWorld:
    x0_s, x1_s = float(x_range[0]), float(x_range[1])
    y0_s, y1_s = float(y_range[0]), float(y_range[1])
    t_wall = 0.08
    z_wall_mid = 0.5 * (float(z_bottom) + float(z_top) + 0.14)
    hz_wall = 0.5 * (float(z_top) - float(z_bottom) + 0.24)
    return ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(z_offset_m=float(z_bottom)),
            BoxObstacleSDF(
                center=(x0_s - 0.5 * t_wall, 0.5 * (y0_s + y1_s), z_wall_mid),
                half_extents=(0.5 * t_wall, 0.5 * (y1_s - y0_s) + t_wall, hz_wall),
                mat_id=1,
            ),
            BoxObstacleSDF(
                center=(x1_s + 0.5 * t_wall, 0.5 * (y0_s + y1_s), z_wall_mid),
                half_extents=(0.5 * t_wall, 0.5 * (y1_s - y0_s) + t_wall, hz_wall),
                mat_id=1,
            ),
            BoxObstacleSDF(
                center=(0.5 * (x0_s + x1_s), y0_s - 0.5 * t_wall, z_wall_mid),
                half_extents=(0.5 * (x1_s - x0_s) + t_wall, 0.5 * t_wall, hz_wall),
                mat_id=1,
            ),
            BoxObstacleSDF(
                center=(0.5 * (x0_s + x1_s), y1_s + 0.5 * t_wall, z_wall_mid),
                half_extents=(0.5 * (x1_s - x0_s) + t_wall, 0.5 * t_wall, hz_wall),
                mat_id=1,
            ),
        ],
        gravity_m_s2=(0.0, 0.0, -9.81),
    )


def _compute_actuation_metrics(
    x_frames: list[np.ndarray],
    sv_frames: list[np.ndarray],
    yw_frames: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Stack frames and measure actual inter-plate yaw angles and servo sweep span."""
    x_arr = np.stack(x_frames, axis=0)
    sv_arr = np.stack(sv_frames, axis=0)
    yw_arr = np.stack(yw_frames, axis=0)

    q = x_arr[:, :12, 3:7].astype(np.float64)
    qx, qy, qz, qw = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack([
        np.stack([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)], axis=-1),
        np.stack([2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)], axis=-1),
        np.stack([2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)], axis=-1),
    ], axis=-2)
    Ra = R[:, 1:11:2]
    Rb = R[:, 2:12:2]
    R_rel = np.matmul(np.swapaxes(Ra, -1, -2), Rb)
    actual_yaw_deg = np.degrees(np.arctan2(R_rel[..., 1, 0], R_rel[..., 0, 0]))

    metrics = {
        'servo_span_deg': float(np.degrees(sv_arr.max() - sv_arr.min())),
        'max_cmd_yaw_deg': float(np.degrees(np.abs(yw_arr).max())),
        'max_actual_yaw_deg': float(np.abs(actual_yaw_deg).max()),
        'yaw_rms_deg': float(np.sqrt(np.mean(actual_yaw_deg * actual_yaw_deg))),
    }
    return x_arr, sv_arr, yw_arr, metrics


class _V2RLPolicyController:
    """Closed-loop 17-DOF proprioceptive EstNet+PPO controller for integrated_head_v2."""

    def __init__(self, ckpt_path: Path, device: torch.device, hw: HardwareConfig) -> None:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.device = device
        self.dtype = torch.float64
        self.model = ProprioceptiveEstimatorActorCritic(
            frame_size=int(ckpt['frame_size']),
            history_len=int(ckpt['history_len']),
            privileged_size=int(ckpt['privileged_size']),
            est_size=int(ckpt['est_size']),
            action_size=int(ckpt['action_size']),
            mean_bound=float(ckpt.get('mean_bound', 2.5)),
        ).to(device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()

        self.history_len = int(ckpt['history_len'])
        self.frame_size = int(ckpt['frame_size'])
        self.action_size = int(ckpt['action_size'])
        self.action_mode = str(ckpt.get('action_mode', 'delta'))
        self.delta_step_scale = float(ckpt.get('delta_step_scale', 0.45))
        self.policy_dt_s = float(ckpt.get('policy_dt_s', 0.06))
        self.sensor_dt_s = 0.02

        yaw_lim_deg = float(ckpt.get('yaw_action_limit_deg', 29.0))
        self.ten_neutral = math.radians(float(hw.servo_neutral_deg))
        self.ten_span = math.radians(64.0)
        self.ten_lo = math.radians(max(float(hw.servo_min_deg), 4.0))
        self.ten_hi = math.radians(min(float(hw.servo_max_deg), 176.0))
        self.yaw_span = math.radians(yaw_lim_deg)

        self.servo_filter_tau_s = max(float(ckpt.get('servo_filter_tau_s', hw.servo_filter_tau_s)), 1e-4)
        self.servo_slew_rad_s = max(float(ckpt.get('servo_slew_rad_s', hw.servo_slew_rad_s)), 1e-3)
        self.yaw_filter_tau_s = max(float(ckpt.get('yaw_filter_tau_s', hw.yaw_filter_tau_s)), 1e-4)
        self.yaw_slew_rad_s = max(float(ckpt.get('yaw_slew_rad_s', hw.yaw_slew_rad_s)), 1e-3)

        self.prev_action = torch.zeros((1, self.action_size), device=device, dtype=self.dtype)
        self.servo_des = torch.full((1, 12), self.ten_neutral, device=device, dtype=self.dtype)
        self.yaw_des = torch.zeros((1, 5), device=device, dtype=self.dtype)
        self.prev_ten = torch.full((1, 12), self.ten_neutral, device=device, dtype=self.dtype)
        self.prev_yaw = torch.zeros((1, 5), device=device, dtype=self.dtype)
        self.dq_ten = torch.zeros((1, 12), device=device, dtype=self.dtype)
        self.dq_yaw = torch.zeros((1, 5), device=device, dtype=self.dtype)
        self.history = torch.zeros((1, self.history_len, self.frame_size), device=device, dtype=torch.float32)
        self.v_cmd = torch.tensor([0.22], device=device, dtype=self.dtype)
        self.tracking_mode = bool(ckpt.get('tracking_mode', self.frame_size == 72))
        self.vx_scale = max(0.05, float(ckpt.get('vx_max_m_s', 0.25)))
        self.wz_scale = max(0.10, float(ckpt.get('wz_max_rad_s', 0.32)))
        self.cmd = torch.tensor([[0.18, 0.0, 0.0]], device=device, dtype=self.dtype)
        self.path_tracker: Any = None
        self.last_path_diag: dict[str, float] | None = None
        self._sensor_acc = 0.0
        self._policy_acc = 0.0
        self._active_started = False

    def set_command(self, vx_cmd: float, wz_cmd: float, stop_flag: float = 0.0) -> None:
        self.cmd[0, 0] = float(vx_cmd)
        self.cmd[0, 1] = float(wz_cmd)
        self.cmd[0, 2] = float(stop_flag)

    def set_path_tracker(self, tracker: Any | None) -> None:
        self.path_tracker = tracker
        self.last_path_diag = None

    def _build_frame(self, core: GPUCore, *, update_dq: bool) -> torch.Tensor:
        R = matrix(core.x[:, :12, 3:7])
        rel = R[:, 1:10:2].transpose(-1, -2) @ R[:, 2:11:2]
        q_yaw = torch.atan2(rel[..., 1, 0], rel[..., 0, 0])
        q_ten = core.servo

        if update_dq:
            self.dq_ten.mul_(0.65).add_(0.35 * (q_ten - self.prev_ten) / self.sensor_dt_s)
            self.dq_yaw.mul_(0.65).add_(0.35 * (q_yaw - self.prev_yaw) / self.sensor_dt_s)
            self.prev_ten.copy_(q_ten)
            self.prev_yaw.copy_(q_yaw)

        R_h = R[:, 11]
        gyro = torch.einsum('bij,bj->bi', R_h.transpose(-1, -2), core.v[:, 11, 3:6])
        proj_g = -R_h[:, 2, :]

        q_ten_norm = (q_ten - self.ten_neutral) / self.ten_span
        dq_ten_norm = (self.dq_ten / 3.5).clamp(-3.0, 3.0)
        q_err = ((self.servo_des - q_ten) / self.ten_span).clamp(-2.0, 2.0)
        q_yaw_norm = (q_yaw / self.yaw_span).clamp(-2.0, 2.0)
        dq_yaw_norm = (self.dq_yaw / 2.5).clamp(-3.0, 3.0)

        if self.tracking_mode:
            if self.path_tracker is not None:
                c_np, diag = self.path_tracker.step_from_plates(
                    core.x[0, :12, :3], num_plates=12, dt_s=self.sensor_dt_s
                )
                self.cmd[0, 0] = float(c_np[0])
                self.cmd[0, 1] = float(c_np[1])
                self.cmd[0, 2] = float(c_np[2])
                self.last_path_diag = diag
            cmd = torch.stack((
                self.cmd[:, 0] / self.vx_scale,
                self.cmd[:, 1] / self.wz_scale,
                self.cmd[:, 2],
            ), dim=-1)
        else:
            com = core.x[:, :12, :3].mean(dim=1)
            y_err = (-com[:, 1] / 0.15).clamp(-2.0, 2.0)
            cmd = torch.stack((self.v_cmd / 0.25, y_err), dim=-1)
        return torch.cat(
            (q_ten_norm, dq_ten_norm, q_err, q_yaw_norm, dq_yaw_norm, gyro, proj_g, self.prev_action, cmd),
            dim=-1,
        ).float()

    def reset(self, core: GPUCore) -> None:
        if self.path_tracker is not None:
            self.path_tracker.reset()
        self.last_path_diag = None
        self.prev_action.zero_()
        self.servo_des.fill_(self.ten_neutral)
        self.yaw_des.zero_()
        self.prev_ten.copy_(core.servo)
        R = matrix(core.x[:, :12, 3:7])
        rel = R[:, 1:10:2].transpose(-1, -2) @ R[:, 2:11:2]
        self.prev_yaw.copy_(torch.atan2(rel[..., 1, 0], rel[..., 0, 0]))
        self.dq_ten.zero_()
        self.dq_yaw.zero_()
        frame0 = self._build_frame(core, update_dq=False)
        self.history.copy_(frame0[:, None, :].expand(-1, self.history_len, -1))
        self._sensor_acc = 0.0
        self._policy_acc = 0.0
        self._active_started = False

    def _select_action(self) -> None:
        with torch.no_grad():
            a = self.model.action(self.history).to(device=self.device, dtype=self.dtype).clamp(-1.0, 1.0)
        if self.action_mode == 'delta':
            u = (self.prev_action + a * self.delta_step_scale).clamp(-1.0, 1.0)
        else:
            u = a
        self.servo_des.copy_((self.ten_neutral + u[:, :12] * self.ten_span).clamp(self.ten_lo, self.ten_hi))
        self.yaw_des.copy_((u[:, 12:17] * self.yaw_span).clamp(-self.yaw_span, self.yaw_span))
        self.prev_action.copy_(u)

    def _step_actuator(self, core: GPUCore, dt_tick: float) -> None:
        dt_f = max(float(dt_tick), 1e-6)
        g_s = 1.0 - math.exp(-dt_f / self.servo_filter_tau_s)
        s_cap = self.servo_slew_rad_s * dt_f
        g_y = 1.0 - math.exp(-dt_f / self.yaw_filter_tau_s)
        y_cap = self.yaw_slew_rad_s * dt_f
        d_t = (g_s * (self.servo_des - core.target)).clamp(-s_cap, s_cap)
        core.target.add_(d_t).clamp_(self.ten_lo, self.ten_hi)
        d_y = (g_y * (self.yaw_des - core.yaw)).clamp(-y_cap, y_cap)
        core.yaw.add_(d_y).clamp_(-self.yaw_span, self.yaw_span)

    def step_tick(self, core: GPUCore, dt_tick: float, sim_time_s: float, settle_s: float) -> None:
        if sim_time_s < settle_s:
            core.target.fill_(self.ten_neutral)
            core.yaw.zero_()
            return

        if not self._active_started:
            self._active_started = True
            self.prev_ten.copy_(core.servo)
            R = matrix(core.x[:, :12, 3:7])
            rel = R[:, 1:10:2].transpose(-1, -2) @ R[:, 2:11:2]
            self.prev_yaw.copy_(torch.atan2(rel[..., 1, 0], rel[..., 0, 0]))
            frame0 = self._build_frame(core, update_dq=False)
            self.history.copy_(frame0[:, None, :].expand(-1, self.history_len, -1))
            self._select_action()
            self._sensor_acc = 0.0
            self._policy_acc = 0.0

        self._step_actuator(core, dt_tick)
        self._sensor_acc += float(dt_tick)
        if self._sensor_acc >= self.sensor_dt_s - 1e-9:
            self._sensor_acc -= self.sensor_dt_s
            frame = self._build_frame(core, update_dq=True)

            self._policy_acc += self.sensor_dt_s
            if self._policy_acc >= self.policy_dt_s - 1e-9:
                self._policy_acc -= self.policy_dt_s
                self.history[:, :-1].copy_(self.history[:, 1:].clone())
                self.history[:, -1].copy_(frame)
                self._select_action()


class _WorkTracker:
    """Shared mechanical work, CoT, power & posture balance accumulator across terrain tasks."""

    @staticmethod
    def _actual_yaw(core: GPUCore) -> torch.Tensor:
        R = matrix(core.x[0:1, :12, 3:7])[0]
        rel = R[1:10:2].transpose(-1, -2) @ R[2:11:2]
        return torch.atan2(rel[..., 1, 0], rel[..., 0, 0])

    def __init__(self, core: GPUCore) -> None:
        self.prev_sv = core.servo[0].clone()
        self.prev_yw = self._actual_yaw(core).clone()
        self._horn_r = float(getattr(core, 'horn_radius', 0.0250))
        self._guide_d = float(getattr(core, 'guide_dist', 0.0360))
        self._crank_mode = bool(getattr(core, 'tendon_crank_mode', True))
        self._neutral_ref_rad = float(getattr(core, 'tendon_neutral_ref_rad', 0.0))
        self._work_tendon_t = torch.zeros((), device=core.device, dtype=torch.float64)
        self._work_yaw_t = torch.zeros((), device=core.device, dtype=torch.float64)
        self._work_yaw_pos_t = torch.zeros((), device=core.device, dtype=torch.float64)
        self._work_yaw_diss_t = torch.zeros((), device=core.device, dtype=torch.float64)
        self.active_s = 0.0

    @property
    def work_tendon_j(self) -> float:
        return float(self._work_tendon_t.item())

    @property
    def work_yaw_j(self) -> float:
        return float(self._work_yaw_t.item())

    def reset(self, core: GPUCore) -> None:
        self.prev_sv.copy_(core.servo[0])
        self.prev_yw.copy_(self._actual_yaw(core))
        self._work_tendon_t.zero_()
        self._work_yaw_t.zero_()
        self._work_yaw_pos_t.zero_()
        self._work_yaw_diss_t.zero_()
        self.active_s = 0.0

    def accumulate(self, core: GPUCore, dt_tick: float, active: bool) -> None:
        cur_yw = self._actual_yaw(core)
        if active:
            # Exact tendon chord take-up work: T * max(takeup(q_new) - takeup(q_old), 0.0)
            tu_new = compute_tendon_takeup(
                core.servo[0], self._horn_r, self._guide_d,
                crank_mode=self._crank_mode, neutral_ref_rad=self._neutral_ref_rad,
            )
            tu_old = compute_tendon_takeup(
                self.prev_sv, self._horn_r, self._guide_d,
                crank_mode=self._crank_mode, neutral_ref_rad=self._neutral_ref_rad,
            )
            d_tu = (tu_new - tu_old).clamp_min(0.0)
            ten_sum = core.tension[0].reshape(12, 2).sum(dim=-1)
            self._work_tendon_t.add_((ten_sum * d_tu).sum())
            # Signed yaw work separating positive motor work and dissipated braking
            d_yw = torch.atan2(torch.sin(cur_yw - self.prev_yw), torch.cos(cur_yw - self.prev_yw))
            w_yw = core.last_yaw_torque[0] * d_yw
            self._work_yaw_t.add_(w_yw.sum())
            self._work_yaw_pos_t.add_(w_yw.clamp_min(0.0).sum())
            self._work_yaw_diss_t.add_((-w_yw).clamp_min(0.0).sum())
            self.active_s += float(dt_tick)
        self.prev_sv.copy_(core.servo[0])
        self.prev_yw.copy_(cur_yw)

    def metrics(self, weight_n: float, dist_m: float, control_mode: str) -> dict[str, Any]:
        work_ten = float(self._work_tendon_t.item())
        work_yaw = float(self._work_yaw_t.item())
        work_yaw_pos = float(self._work_yaw_pos_t.item())
        work_yaw_diss = float(self._work_yaw_diss_t.item())
        work_tot = work_ten + work_yaw_pos
        denom = max(float(weight_n) * max(float(dist_m), 0.05), 1e-4)
        return {
            'control_mode': str(control_mode),
            'work_tendon_j': work_ten,
            'work_yaw_j': work_yaw,
            'work_yaw_pos_j': work_yaw_pos,
            'work_yaw_diss_j': work_yaw_diss,
            'work_total_j': float(work_tot),
            'mean_power_w': float(work_tot / max(self.active_s, 1e-4)),
            'cot': float(work_tot / denom),
            'cot_tendon': float(work_ten / denom),
            'cot_yaw': float(work_yaw_pos / denom),
        }


def _export_pack_dict(task: Any, summ: dict[str, Any], traj: dict[str, Any]) -> dict[str, Any]:
    rig = task._rig
    out = {
        'robot_model': np.asarray('integrated_head_v2'),
        'num_robot_segments': np.int32(6),
        'num_plates': np.int32(12),
        'fps': np.float32(summ['fps']),
        'dt': np.float32(1.0 / float(summ['fps'])),
        't': traj['t'],
        'x_610': traj['x_nodes'],
        'x_nodes': traj['x_nodes'],
        'wheel_poses': traj['wheel_poses'],
        'servo_angles': traj['servo_angles'],
        'q_tendon': np.degrees(traj['servo_angles']).astype(np.float32),
        'yaw_angles': traj['yaw_angles'],
        'strip_nodes': rig['strip_nodes_np'],
        'transforms': rig['core'].transforms.detach().cpu().numpy().astype(np.float32),
        'anchors': rig['core'].anchors.detach().cpu().numpy().astype(np.float32),
        'guides': rig['core'].guides.detach().cpu().numpy().astype(np.float32),
        'wheel_mounts': rig['wheel_mounts_rel'],
        'plate_wrenches': traj['plate_wrenches'],
        'total_fz_trace': traj['total_fz_trace'],
        'robot_weight_n': np.float32(task.robot_weight_n),
        'ground_contact': np.bool_(False),
        'summary_json': json.dumps(summ),
    }
    return out


# ---------------------------------------------------------------------------
# Terrains 1 & 2: Dry Sand & Cohesive Wet Loam Soil (MLS-MPM)
# ---------------------------------------------------------------------------
@dataclass
class V2SandCfg:
    """Dry quartz sand MLS-MPM configuration for 6-segment integrated_head_v2."""

    terrain_kind: str = 'sand'
    batch: int = 1
    rom_dt: float = 0.0005
    coupling_dt: float = 0.002
    mpm_substeps: int = 12
    bed_x_range: tuple[float, float] = (-2.55, 0.30)
    bed_y_range: tuple[float, float] = (-0.42, 0.42)
    z_bottom: float = -0.068
    z_top: float = 0.002
    dx: float = 0.0125
    density: float = 1650.0
    youngs_modulus: float = 8.5e5
    poisson_ratio: float = 0.28
    friction_angle_deg: float = 35.0
    cohesion_pa: float = 0.0
    cohesion: float = 0.0002
    grid_damp: float = 6.5
    sdf_mu: float = 0.90
    body_k: float | None = 760.0
    body_c: float | None = 4.5
    wheel_half_extents: tuple[float, float, float] = V2_WHEEL_HALF_EXTENTS
    aniso_mu: tuple[float, float, float] = V2_TERRAIN_ANISO_MU['sand']
    strip_capsule_radius_m: float = 0.0015
    strip_mu: float = 0.025
    rope_amp_deg: float = 54.0
    yaw_amp_deg: float = 14.0
    heading_kp_y: float = 1.6
    heading_kp_psi: float = 1.0
    period_s: float = 0.60
    rope_phase_deg: float = 60.0
    settle_s: float = 0.14
    ramp_s: float = 0.28
    mesh_hf_nx: int = 560
    mesh_hf_ny: int = 180
    loose_grain_count: int = 16000
    settle_mpm_ticks: int = 36
    apply_servo_filter: bool = False
    device: str = 'cuda'

    def __post_init__(self) -> None:
        if self.cohesion_pa > 0.0:
            self.cohesion = cohesion_pa_to_hencky(
                self.cohesion_pa, self.youngs_modulus, self.poisson_ratio, self.friction_angle_deg
            )


@dataclass
class V2CohesiveSoilCfg(V2SandCfg):
    """Wet cohesive loam MLS-MPM configuration for 6-segment integrated_head_v2."""

    terrain_kind: str = 'soil'
    mpm_substeps: int = 10
    z_bottom: float = -0.068
    dx: float = 0.0125
    density: float = 1820.0
    youngs_modulus: float = 1.3e5
    poisson_ratio: float = 0.34
    friction_angle_deg: float = 22.0
    cohesion_pa: float = 600.0
    cohesion: float = 0.0
    grid_damp: float = 6.5
    sdf_mu: float = 0.95
    body_k: float | None = 480.0
    body_c: float | None = 3.8
    wheel_half_extents: tuple[float, float, float] = V2_WHEEL_HALF_EXTENTS
    aniso_mu: tuple[float, float, float] = V2_TERRAIN_ANISO_MU['soil']
    strip_mu: float = 0.03
    settle_mpm_ticks: int = 42


@dataclass
class V2MudCfg(V2SandCfg):
    """Viscoplastic saturated mud MLS-MPM configuration for 6-segment integrated_head_v2."""

    terrain_kind: str = 'mud'
    mpm_substeps: int = 14
    z_bottom: float = -0.068
    dx: float = 0.0125
    density: float = 1720.0
    youngs_modulus: float = 1.6e5
    poisson_ratio: float = 0.40
    friction_angle_deg: float = 18.0
    cohesion_pa: float = 950.0
    cohesion: float = 0.0
    grid_damp: float = 9.5
    sdf_mu: float = 0.85
    body_k: float | None = 620.0
    body_c: float | None = 4.5
    wheel_half_extents: tuple[float, float, float] = V2_WHEEL_HALF_EXTENTS
    aniso_mu: tuple[float, float, float] = V2_TERRAIN_ANISO_MU['mud']
    strip_mu: float = 0.055
    settle_mpm_ticks: int = 44


class V2SandSoilTask:
    """6-segment 48-strip integrated_head_v2 coupled two-way with 3D Drucker-Prager MLS-MPM."""

    def __init__(
        self,
        cfg: V2SandCfg | None = None,
        *,
        policy_ctrl: _V2RLPolicyController | None = None,
        policy_ckpt: str | Path | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else V2SandCfg()
        self.policy_ctrl = policy_ctrl
        c = self.cfg
        self.device = torch.device(c.device)
        self.batch = int(c.batch)

        rig = _init_v2_rig(
            self.device, self.batch, c.rom_dt, c.coupling_dt,
            c.wheel_half_extents, c.aniso_mu, c.strip_capsule_radius_m,
        )
        self._rig = rig
        self.core: GPUCore = rig['core']
        self.hardware: HardwareConfig = rig['hw']
        if self.policy_ctrl is None and policy_ckpt is not None:
            self.policy_ctrl = _V2RLPolicyController(Path(policy_ckpt), self.device, self.hardware)
        self._dt_tick: float = rig['dt_tick']
        self.robot_weight_n: float = rig['weight_n']

        sdf = _make_walled_bed_sdf(c.bed_x_range, c.bed_y_range, c.z_bottom, c.z_top)
        pad = 3
        dx = float(c.dx)
        x0, x1 = float(c.bed_x_range[0]), float(c.bed_x_range[1])
        y0, y1 = float(c.bed_y_range[0]), float(c.bed_y_range[1])
        ox = x0 - pad * dx
        half_ny = int(math.ceil(max(abs(y0), abs(y1)) / dx)) + pad + 1
        ny = 2 * half_ny + 1
        oy = -float(half_ny) * dx
        oz = float(c.z_bottom) - pad * dx
        nx = int(math.ceil((x1 - x0) / dx)) + 2 * pad + 2
        nz = int(math.ceil((float(c.z_top) - float(c.z_bottom) + 0.14) / dx)) + 2 * pad + 2

        pts = _make_sculpted_sand_bed(
            c.bed_x_range, c.bed_y_range, float(c.z_bottom) + 0.001, float(c.z_top),
            dx, dune_amp_m=0.0, ripple_amp_m=0.0, jitter=0.42, seed=11,
        )
        coh_hencky = float(c.cohesion)
        if float(c.cohesion_pa) > 0.0:
            coh_hencky = max(
                coh_hencky,
                cohesion_pa_to_hencky(c.cohesion_pa, c.youngs_modulus, c.poisson_ratio, c.friction_angle_deg),
            )
        self.mpm = MlsMpmSoilGpuSolver(
            pts, sdf, batch=self.batch, dt=self._dt_tick, substeps=c.mpm_substeps,
            grid_origin=(ox, oy, oz), grid_dims=(nx, ny, nz), dx=dx,
            density=c.density, youngs_modulus=c.youngs_modulus, poisson_ratio=c.poisson_ratio,
            friction_angle_deg=c.friction_angle_deg, cohesion=coh_hencky,
            particles_per_cell=8.0, sdf_mu=c.sdf_mu, sdf_margin=0.0,
            grid_damp=c.grid_damp, enable_domain_walls=True, device=self.device, dtype=torch.float32,
        )

        self._wrench_24 = torch.zeros((self.batch, 24, 6), device=self.device, dtype=torch.float32)
        self._wrench_12 = torch.zeros((self.batch, 12, 6), device=self.device, dtype=torch.float32)
        self.last_wrench = torch.zeros((self.batch, 12, 6), device=self.device, dtype=torch.float32)
        self.last_wheel_poses = torch.zeros((self.batch, 12, 7), device=self.device, dtype=torch.float32)
        self.sim_time_s = 0.0
        self._init_mean_x = torch.zeros((self.batch,), device=self.device, dtype=torch.float32)
        self._init_tail_x = torch.zeros((self.batch,), device=self.device, dtype=torch.float32)
        self._init_hf: torch.Tensor | None = None
        self._hf_x: torch.Tensor | None = None
        self._hf_y: torch.Tensor | None = None
        self._fz_trace: list[float] = []
        self._fz_buf: list[torch.Tensor] = []
        self._up_z_sum_t = torch.zeros((), device=self.device, dtype=torch.float64)
        self._up_z_count = 0
        self._min_head_clr_mm = float('inf')
        self._min_tail_clr_mm = float('inf')
        self._clamp_stats_gpu = torch.zeros(8, device=self.device, dtype=torch.float64)
        self._work_tracker = _WorkTracker(self.core)
        self.reset()

    def reset(self) -> None:
        c = self.cfg
        _zero_core_state(self.core)
        self.core.x[:, :, 0] += (0.08 - float(self.core.x[0, 0, 0].item()))

        self.mpm.reset()
        for _ in range(int(c.settle_mpm_ticks)):
            self.mpm.step()

        p0_x = self.core.x[0, :12, 0]
        x_lo, x_hi = float(p0_x.min().item()) - 0.18, float(p0_x.max().item()) + 0.12
        pts0 = self.mpm.x[0]
        foot = (pts0[:, 0] >= x_lo) & (pts0[:, 0] <= x_hi) & (pts0[:, 1].abs() <= 0.12)
        z_surf0 = float(torch.quantile(pts0[foot, 2], 0.985).item())
        cur_bot_z = _init_core_for_policy(self.core, self.hardware, self._rig) if self.policy_ctrl is not None else self._rig['rest_wheel_bot_z']
        self.core.x[:, :, 2] += (z_surf0 + 0.0005 - cur_bot_z)

        self._wrench_24.zero_()
        self._wrench_12.zero_()
        self.last_wrench.zero_()
        w_poses, _, _ = _compute_wheel_poses_and_boxes(self.core, self._rig)
        self.last_wheel_poses.copy_(w_poses)
        self.sim_time_s = 0.0
        self._init_mean_x.copy_(self.core.x[:, :12, 0].mean(dim=1))
        self._init_tail_x.copy_(self.core.x[:, 0, 0])
        self._init_hf, self._hf_x, self._hf_y, _ = self.compute_surface_hf()
        self._init_hf = self._init_hf.clone()
        if self.policy_ctrl is not None:
            self.policy_ctrl.reset(self.core)
        self._work_tracker.reset(self.core)

        self._fz_trace = []
        self._fz_buf = []
        self._up_z_sum_t.zero_()
        self._up_z_count = 0
        self._min_head_clr_mm = float('inf')
        self._min_tail_clr_mm = float('inf')
        self._clamp_stats_gpu.zero_()

    def compute_surface_hf(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.cfg
        z_cap = float(c.z_top) + 0.014
        inset = 0.005
        hf, xs, ys, mask = _compute_clean_sand_hf(
            self.mpm,
            nx=int(c.mesh_hf_nx), ny=int(c.mesh_hf_ny),
            x_range=(float(c.bed_x_range[0]) + inset, float(c.bed_x_range[1]) - inset),
            y_range=(float(c.bed_y_range[0]) + inset, float(c.bed_y_range[1]) - inset),
            z_floor=c.z_bottom, z_max_surface=z_cap, fill_empty=True, smooth_passes=1,
        )
        return hf, xs, ys, mask

    def step(self, *, ticks: int = 1) -> None:
        c = self.cfg
        rig = self._rig
        for _ in range(int(ticks)):
            w_poses, w_vel, boxes = _compute_wheel_poses_and_boxes(self.core, rig)
            if self.policy_ctrl is not None:
                self.policy_ctrl.step_tick(self.core, self._dt_tick, self.sim_time_s, float(c.settle_s))
            else:
                tgt, yw = _compute_v2_gait_with_heading(
                    self.core, self.hardware, w_poses[:, :, :3],
                    self.sim_time_s, c.settle_s, c.ramp_s,
                    c.rope_amp_deg, c.yaw_amp_deg, c.period_s, c.rope_phase_deg,
                    c.heading_kp_y, c.heading_kp_psi,
                    dt_tick=self._dt_tick,
                    apply_servo_filter=bool(c.apply_servo_filter),
                )
                self.core.target.copy_(tgt)
                self.core.yaw.copy_(yw)

            bx = torch.cat((self.core.x[:, :12, :3].to(torch.float32), w_poses[:, :, :3]), dim=1).contiguous()
            bv = torch.cat((self.core.v[:, :12, :].to(torch.float32), w_vel), dim=1).contiguous()
            strips = _build_live_strip_capsules(self.core, rig)

            self.mpm.step(
                dt=self._dt_tick, substeps=c.mpm_substeps,
                body_x=bx, body_v=bv, body_radii=rig['zero_radii_24'], body_mass=rig['couple_mass_24'],
                boxes=boxes, box_aniso_mu=rig['box_aniso'],
                strip_capsules=strips, strip_mu=float(c.strip_mu),
                body_restitution=0.0, body_k=c.body_k, body_c=c.body_c, wrench_out=self._wrench_24,
            )
            w_12 = _transfer_24_to_12_wrench(self.core, self._wrench_24, w_poses[:, :, :3])
            self._wrench_12.copy_(w_12.to(torch.float32))
            self.last_wrench.copy_(self._wrench_12)
            self.last_wheel_poses.copy_(w_poses)

            _apply_n_plate_wrench_impulse(
                self.core, w_12, self._dt_tick,
                force_clip=120.0, torque_clip=12.0, max_dv_lin=1.0, max_dv_ang=120.0,
                stats_gpu=self._clamp_stats_gpu,
            )
            _apply_bed_floor_contact(self.core, rig, w_poses, float(c.z_bottom), self._dt_tick)
            _apply_overhang_gravity_torques(self.core, self._dt_tick)
            self.core.advance_steps(rig['core_steps'])
            self.sim_time_s += self._dt_tick
            self._work_tracker.accumulate(self.core, self._dt_tick, self.sim_time_s >= float(c.settle_s))

            if self.sim_time_s >= float(c.settle_s):
                self._fz_buf.append(self.last_wrench[0, :, 2].sum())
                R_pl = quat_to_mat(self.core.x[0, :12, 3:7])
                self._up_z_sum_t.add_(R_pl[:, 2, 2].mean())
                self._up_z_count += 1

    def update_clearance_sample(self) -> None:
        cur_hf, hx, hy, _ = self.compute_surface_hf()
        hf2 = cur_hf[0]
        hf_pad = torch.nn.functional.pad(hf2[None, None], (1, 1, 1, 1), mode='replicate')
        hf_med = hf_pad.unfold(2, 3, 1).unfold(3, 3, 1).reshape(hf2.shape[0], hf2.shape[1], 9).median(dim=-1).values
        hx0, hx1 = float(hx[0].item()), float(hx[-1].item())
        hy0, hy1 = float(hy[0].item()), float(hy[-1].item())

        def _zg(xy: torch.Tensor) -> torch.Tensor:
            ix = ((xy[:, 0] - hx0) / max(hx1 - hx0, 1e-6) * (hx.numel() - 1)).round().long().clamp(0, hx.numel() - 1)
            iy = ((xy[:, 1] - hy0) / max(hy1 - hy0, 1e-6) * (hy.numel() - 1)).round().long().clamp(0, hy.numel() - 1)
            return hf_med[ix, iy]

        h_c, t_c = _sample_head_tail_clearances(self.core, self._rig, _zg)
        self._min_head_clr_mm = min(self._min_head_clr_mm, h_c)
        self._min_tail_clr_mm = min(self._min_tail_clr_mm, t_c)

    def summary(self) -> dict[str, Any]:
        c = self.cfg
        cur_hf, hx, hy, _ = self.compute_surface_hf()
        assert self._init_hf is not None
        dh_mm = (cur_hf[0] - self._init_hf[0]).detach().cpu() * 1000.0
        hx_c, hy_c = hx.detach().cpu(), hy.detach().cpu()

        x_start_tail = float(self._init_tail_x[0].item())
        x_end_tail = float(self.core.x[0, 0, 0].item())
        wake_x = (hx_c >= (x_end_tail + 0.04)) & (hx_c <= (x_start_tail - 0.01))
        dh_y = dh_mm[wake_x].mean(dim=0) if int(wake_x.sum().item()) >= 2 else dh_mm.mean(dim=0)
        rut_mask = (hy_c.abs() >= 0.014) & (hy_c.abs() <= 0.044)
        rut_depth_mm = float((-dh_y[rut_mask]).max().item()) if bool(rut_mask.any()) else 0.0

        fz_arr = torch.stack(self._fz_buf).detach().cpu().numpy().astype(np.float64) if self._fz_buf else np.zeros(0, dtype=np.float64)
        self._fz_trace = fz_arr.tolist()
        mean_fz = float(fz_arr.mean()) if fz_arr.size > 0 else 0.0
        dist_m = float((self._init_mean_x[0] - self.core.x[0, :12, 0].mean()).item())
        live_weight_n = compute_live_robot_weight_n(self.core, self._rig['strip_mass_kg'])
        self.robot_weight_n = live_weight_n
        self.update_clearance_sample()
        return {
            'robot_model': 'integrated_head_v2',
            'terrain_type': str(c.terrain_kind),
            'ground_contact': bool(self.core.ground_contact),
            'num_segments': 6,
            'num_plates': 12,
            'n_particles': int(self.mpm.N),
            'duration_s': float(self.sim_time_s),
            'robot_weight_n': float(live_weight_n),
            'mean_total_fz_n': mean_fz,
            'fz_std_n': float(fz_arr.std()) if fz_arr.size > 0 else 0.0,
            'fz_rel_err': abs(mean_fz - live_weight_n) / max(live_weight_n, 1e-6),
            'forward_distance_m': dist_m,
            'mean_up_z': float(self._up_z_sum_t.item()) / max(1, self._up_z_count),
            'mean_y_mm': float(self.core.x[0, :12, 1].mean().item() * 1000.0),
            'rut_depth_mm': rut_depth_mm,
            'min_head_clearance_mm': float(self._min_head_clr_mm),
            'min_tail_clearance_mm': float(self._min_tail_clr_mm),
            'clamp_stats': _flush_clamp_stats(self._clamp_stats_gpu),
            'finite': bool(self.mpm.check_finite() and torch.isfinite(self.core.x).all().item()),
            **self._work_tracker.metrics(
                live_weight_n,
                dist_m,
                'rl_min_cot' if self.policy_ctrl is not None else 'open_loop',
            ),
        }


def run_v2_sand_or_soil_demo(
    out_npz: str | Path,
    cfg: V2SandCfg,
    *,
    duration_s: float = 5.0,
    fps: float = 30.0,
    policy_ckpt: str | Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    task = V2SandSoilTask(cfg, policy_ckpt=policy_ckpt)
    c = task.cfg
    n_frames = max(2, int(round(float(duration_s) * float(fps))))
    dt_frame = 1.0 / float(fps)
    ticks_per_frame = max(1, int(round(dt_frame / task._dt_tick)))

    x_frames, w_frames, sv_frames, yw_frames, hf_frames, wrench_frames, fz_trace, t_frames = [], [], [], [], [], [], [], []
    hx_np = hy_np = None
    for fi in range(n_frames):
        if fi > 0:
            task.step(ticks=ticks_per_frame)
        if fi % 15 == 0 or fi == n_frames - 1:
            task.update_clearance_sample()
        x_frames.append(task.core.x[0].detach().cpu().numpy().astype(np.float32))
        w_frames.append(task.last_wheel_poses[0].detach().cpu().numpy().astype(np.float32))
        sv_frames.append(task.core.servo[0].detach().cpu().numpy().astype(np.float32))
        yw_frames.append(task.core.yaw[0].detach().cpu().numpy().astype(np.float32))
        hf, hx, hy, _ = task.compute_surface_hf()
        hf_frames.append(hf[0].detach().cpu().numpy().astype(np.float32))
        if hx_np is None:
            hx_np = hx.detach().cpu().numpy().astype(np.float32)
            hy_np = hy.detach().cpu().numpy().astype(np.float32)
        wnp = task.last_wrench[0].detach().cpu().numpy().astype(np.float32)
        wrench_frames.append(wnp)
        fz_trace.append(float(wnp[:, 2].sum()))
        t_frames.append(float(task.sim_time_s))

    x_arr, sv_arr, yw_arr, act_metrics = _compute_actuation_metrics(x_frames, sv_frames, yw_frames)
    summ = task.summary()
    summ.update(act_metrics)
    summ['wall_time_s'] = float(time.perf_counter() - t0)
    summ['n_frames'] = int(n_frames)
    summ['fps'] = float(fps)
    summ['npz_path'] = str(out_npz)

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _export_pack_dict(task, summ, {
        't': np.asarray(t_frames, dtype=np.float32),
        'x_nodes': x_arr,
        'wheel_poses': np.stack(w_frames, axis=0),
        'servo_angles': sv_arr,
        'yaw_angles': yw_arr,
        'plate_wrenches': np.stack(wrench_frames, axis=0),
        'total_fz_trace': np.asarray(fz_trace, dtype=np.float32),
    })
    payload.update({
        'terrain_type': np.asarray(c.terrain_kind),
        'sand_hf': np.stack(hf_frames, axis=0),
        'sand_hf_x': hx_np,
        'sand_hf_y': hy_np,
        'sand_bounds': np.asarray([
            c.bed_x_range[0], c.bed_x_range[1],
            c.bed_y_range[0], c.bed_y_range[1],
            c.z_bottom, c.z_top,
        ], dtype=np.float32),
    })
    np.savez_compressed(out_path, **payload)
    return summ


# ---------------------------------------------------------------------------
# Terrain 3: Discrete 3D Movable Gravel / Pebble Bed (Spatial-Hash GPU DEM)
# ---------------------------------------------------------------------------
@dataclass
class V2GravelCfg:
    """Discrete 3D DEM gravel configuration for 6-segment integrated_head_v2."""

    batch: int = 1
    rom_dt: float = 0.0005
    coupling_dt: float = 0.002
    dem_substeps: int = 18
    bed_x_range: tuple[float, float] = (-2.55, 0.30)
    bed_y_range: tuple[float, float] = (-0.42, 0.42)
    bed_z_bottom: float = -0.0180
    n_layers: int = 2
    xy_spacing_m: float = 0.0126
    z_spacing_m: float = 0.0092
    radius_range_m: tuple[float, float] = (0.0044, 0.0058)
    density: float = 2600.0
    youngs_modulus: float = 2.4e6
    poisson_ratio: float = 0.25
    restitution: float = 0.22
    mu: float = 0.95
    mu_roll: float = 0.95
    mu_wall: float = 0.98
    linear_damp: float = 2.00
    angular_damp: float = 5.00
    body_mu: float = 0.65
    body_k: float | None = 3600.0
    body_c: float | None = 28.0
    strip_mu: float = 0.03
    wheel_half_extents: tuple[float, float, float] = V2_WHEEL_HALF_EXTENTS
    aniso_mu: tuple[float, float, float] = V2_TERRAIN_ANISO_MU['gravel']
    strip_capsule_radius_m: float = 0.0015
    rope_amp_deg: float = 54.0
    yaw_amp_deg: float = 12.0
    heading_kp_y: float = 1.6
    heading_kp_psi: float = 1.0
    period_s: float = 0.60
    rope_phase_deg: float = 60.0
    settle_s: float = 0.14
    ramp_s: float = 0.28
    settle_dem_ticks: int = 260
    apply_servo_filter: bool = False
    seed: int = 2039
    device: str = 'cuda'


def _make_v2_gravel_bed(c: V2GravelCfg) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(int(c.seed))
    r_lo, r_hi = float(c.radius_range_m[0]), float(c.radius_range_m[1])
    x0, x1 = float(c.bed_x_range[0]) + 0.014, float(c.bed_x_range[1]) - 0.014
    y0, y1 = float(c.bed_y_range[0]) + 0.014, float(c.bed_y_range[1]) - 0.014
    sx = sy = float(c.xy_spacing_m)
    sz = float(c.z_spacing_m)
    pts_list = []
    for k in range(int(c.n_layers)):
        ox = 0.5 * sx if (k % 2 == 1) else 0.0
        oy = 0.5 * sy if (k % 2 == 1) else 0.0
        xs = np.arange(x0 + ox, x1 - ox + 1e-6, sx, dtype=np.float64)
        ys = np.arange(y0 + oy, y1 - oy + 1e-6, sy, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys, indexing='ij')
        lxy = np.column_stack((gx.reshape(-1), gy.reshape(-1)))
        jx = rng.uniform(-0.18 * sx, 0.18 * sx, size=lxy.shape[0])
        jy = rng.uniform(-0.18 * sy, 0.18 * sy, size=lxy.shape[0])
        jz = rng.uniform(-0.12 * sz, 0.12 * sz, size=lxy.shape[0])
        zk = float(c.bed_z_bottom) + r_hi + 0.002 + k * sz + jz
        pts_list.append(np.column_stack((np.clip(lxy[:, 0] + jx, x0, x1), np.clip(lxy[:, 1] + jy, y0, y1), zk)))
    pts = np.concatenate(pts_list, axis=0)
    radii = rng.uniform(r_lo, r_hi, size=pts.shape[0])
    return torch.tensor(pts, dtype=torch.float32), torch.tensor(radii, dtype=torch.float32)


class V2GravelTask:
    """6-segment 48-strip integrated_head_v2 coupled two-way with 3D DEM movable cobbles."""

    def __init__(
        self,
        cfg: V2GravelCfg | None = None,
        *,
        policy_ctrl: _V2RLPolicyController | None = None,
        policy_ckpt: str | Path | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else V2GravelCfg()
        self.policy_ctrl = policy_ctrl
        c = self.cfg
        self.device = torch.device(c.device)
        self.batch = int(c.batch)

        rig = _init_v2_rig(
            self.device, self.batch, c.rom_dt, c.coupling_dt,
            c.wheel_half_extents, c.aniso_mu, c.strip_capsule_radius_m,
        )
        self._rig = rig
        self.core: GPUCore = rig['core']
        self.hardware: HardwareConfig = rig['hw']
        if self.policy_ctrl is None and policy_ckpt is not None:
            self.policy_ctrl = _V2RLPolicyController(Path(policy_ckpt), self.device, self.hardware)
        self._dt_tick: float = rig['dt_tick']
        self.robot_weight_n: float = rig['weight_n']

        pts, radii = _make_v2_gravel_bed(c)
        sdf = _make_walled_bed_sdf(c.bed_x_range, c.bed_y_range, c.bed_z_bottom, 0.04)
        self.dem = GranularDemGpuSolver(
            pts, sdf, batch=self.batch, dt=self._dt_tick, substeps=c.dem_substeps,
            radii=radii, density=c.density, youngs_modulus=c.youngs_modulus, poisson_ratio=c.poisson_ratio,
            restitution=c.restitution, mu=c.mu, mu_roll=c.mu_roll, mu_wall=c.mu_wall,
            linear_damp=c.linear_damp, angular_damp=c.angular_damp, quaternion_seed=c.seed,
            device=self.device, dtype=torch.float32,
        )

        self._wrench_24 = torch.zeros((self.batch, 24, 6), device=self.device, dtype=torch.float32)
        self.last_wrench = torch.zeros((self.batch, 12, 6), device=self.device, dtype=torch.float32)
        self.last_wheel_poses = torch.zeros((self.batch, 12, 7), device=self.device, dtype=torch.float32)
        self.sim_time_s = 0.0
        self._init_mean_x = torch.zeros((self.batch,), device=self.device, dtype=torch.float32)
        self._init_stone_pos = torch.zeros_like(self.dem.x)
        self._init_stone_q = torch.zeros_like(self.dem.q)
        self._fz_trace: list[float] = []
        self._fz_buf: list[torch.Tensor] = []
        self._up_z_sum_t = torch.zeros((), device=self.device, dtype=torch.float64)
        self._up_z_count = 0
        self._min_head_clr_mm = float('inf')
        self._min_tail_clr_mm = float('inf')
        self._top_z0 = 0.0
        self._clamp_stats_gpu = torch.zeros(8, device=self.device, dtype=torch.float64)
        self._work_tracker = _WorkTracker(self.core)
        self.reset()

    def reset(self) -> None:
        c = self.cfg
        _zero_core_state(self.core)
        self.core.x[:, :, 0] += (0.08 - float(self.core.x[0, 0, 0].item()))

        self.dem.reset()
        for _ in range(int(c.settle_dem_ticks)):
            self.dem.step()
        self.dem.v.zero_()
        self.dem.omega.zero_()
        self._init_stone_pos.copy_(self.dem.x)
        self._init_stone_q.copy_(self.dem.q)

        p0_x = self.core.x[0, :12, 0]
        x_lo, x_hi = float(p0_x.min().item()) - 0.18, float(p0_x.max().item()) + 0.12
        pts0 = self.dem.x[0]
        rad0 = self.dem.radii
        foot = (pts0[:, 0] >= x_lo) & (pts0[:, 0] <= x_hi) & (pts0[:, 1].abs() <= 0.12)
        self._top_z0 = float(torch.quantile((pts0[foot, 2] + rad0[foot]), 0.96).item())
        cur_bot_z = _init_core_for_policy(self.core, self.hardware, self._rig) if self.policy_ctrl is not None else self._rig['rest_wheel_bot_z']
        self.core.x[:, :, 2] += (self._top_z0 + 0.001 - cur_bot_z)

        self._wrench_24.zero_()
        self.last_wrench.zero_()
        w_poses, _, _ = _compute_wheel_poses_and_boxes(self.core, self._rig)
        self.last_wheel_poses.copy_(w_poses)
        self.sim_time_s = 0.0
        self._init_mean_x.copy_(self.core.x[:, :12, 0].mean(dim=1))
        if self.policy_ctrl is not None:
            self.policy_ctrl.reset(self.core)
        self._work_tracker.reset(self.core)
        self._fz_trace = []
        self._fz_buf = []
        self._up_z_sum_t.zero_()
        self._up_z_count = 0
        self._min_head_clr_mm = float('inf')
        self._min_tail_clr_mm = float('inf')
        self._clamp_stats_gpu.zero_()

    def update_clearance_sample(self) -> None:
        pts0 = self.dem.x[0]
        rad0 = self.dem.radii

        def _zg(xy: torch.Tensor) -> torch.Tensor:
            d2 = (pts0[:, 0:1] - xy[:, 0][None, :]) ** 2 + (pts0[:, 1:2] - xy[:, 1][None, :]) ** 2
            top = (pts0[:, 2] + rad0)[:, None].expand(-1, xy.shape[0])
            near = d2 <= (0.035 * 0.035)
            out = torch.full((xy.shape[0],), self._top_z0 - 0.02, device=self.device, dtype=torch.float32)
            for k in range(xy.shape[0]):
                vals = top[near[:, k], k]
                if vals.numel() > 0:
                    out[k] = torch.quantile(vals, 0.90)
            return out

        h_c, t_c = _sample_head_tail_clearances(self.core, self._rig, _zg)
        self._min_head_clr_mm = min(self._min_head_clr_mm, h_c)
        self._min_tail_clr_mm = min(self._min_tail_clr_mm, t_c)

    def step(self, *, ticks: int = 1) -> None:
        c = self.cfg
        rig = self._rig
        for _ in range(int(ticks)):
            w_poses, w_vel, boxes = _compute_wheel_poses_and_boxes(self.core, rig)
            if self.policy_ctrl is not None:
                self.policy_ctrl.step_tick(self.core, self._dt_tick, self.sim_time_s, float(c.settle_s))
            else:
                tgt, yw = _compute_v2_gait_with_heading(
                    self.core, self.hardware, w_poses[:, :, :3],
                    self.sim_time_s, c.settle_s, c.ramp_s,
                    c.rope_amp_deg, c.yaw_amp_deg, c.period_s, c.rope_phase_deg,
                    c.heading_kp_y, c.heading_kp_psi,
                    dt_tick=self._dt_tick,
                    apply_servo_filter=bool(c.apply_servo_filter),
                )
                self.core.target.copy_(tgt)
                self.core.yaw.copy_(yw)

            bx = torch.cat((self.core.x[:, :12, :3].to(torch.float32), w_poses[:, :, :3]), dim=1).contiguous()
            bv = torch.cat((self.core.v[:, :12, :].to(torch.float32), w_vel), dim=1).contiguous()
            strips = _build_live_strip_capsules(self.core, rig)

            self.dem.step(
                dt=self._dt_tick, substeps=c.dem_substeps,
                body_x=bx, body_v=bv, body_radii=rig['zero_radii_24'], body_mass=rig['couple_mass_24'],
                boxes=boxes, box_aniso_mu=rig['box_aniso'],
                strip_capsules=strips, strip_mu=float(c.strip_mu),
                body_mu=float(c.body_mu), body_restitution=0.0, body_k=c.body_k, body_c=c.body_c, wrench_out=self._wrench_24,
            )
            w_12 = _transfer_24_to_12_wrench(self.core, self._wrench_24, w_poses[:, :, :3])
            self.last_wrench.copy_(w_12.to(torch.float32))
            self.last_wheel_poses.copy_(w_poses)

            _apply_n_plate_wrench_impulse(
                self.core, w_12, self._dt_tick,
                force_clip=120.0, torque_clip=12.0, max_dv_lin=1.0, max_dv_ang=120.0,
                stats_gpu=self._clamp_stats_gpu,
            )
            _apply_bed_floor_contact(self.core, rig, w_poses, float(c.bed_z_bottom), self._dt_tick)
            _apply_overhang_gravity_torques(self.core, self._dt_tick)
            self.core.advance_steps(rig['core_steps'])
            self.sim_time_s += self._dt_tick
            self._work_tracker.accumulate(self.core, self._dt_tick, self.sim_time_s >= float(c.settle_s))

            if self.sim_time_s >= float(c.settle_s):
                self._fz_buf.append(self.last_wrench[0, :, 2].sum())
                R_pl = quat_to_mat(self.core.x[0, :12, 3:7])
                self._up_z_sum_t.add_(R_pl[:, 2, 2].mean())
                self._up_z_count += 1

    def summary(self) -> dict[str, Any]:
        dx = self.dem.x[0] - self._init_stone_pos[0]
        disp_mm = torch.linalg.vector_norm(dx, dim=-1) * 1000.0
        q_dot = (self.dem.q[0] * self._init_stone_q[0]).sum(dim=-1).abs().clamp(-1.0, 1.0)
        rot_deg = torch.rad2deg(2.0 * torch.acos(q_dot))

        fz_arr = torch.stack(self._fz_buf).detach().cpu().numpy().astype(np.float64) if self._fz_buf else np.zeros(0, dtype=np.float64)
        self._fz_trace = fz_arr.tolist()
        mean_fz = float(fz_arr.mean()) if fz_arr.size > 0 else 0.0
        dist_m = float((self._init_mean_x[0] - self.core.x[0, :12, 0].mean()).item())
        live_weight_n = compute_live_robot_weight_n(self.core, self._rig['strip_mass_kg'])
        self.robot_weight_n = live_weight_n
        self.update_clearance_sample()
        return {
            'robot_model': 'integrated_head_v2',
            'terrain_type': 'gravel',
            'ground_contact': bool(self.core.ground_contact),
            'num_segments': 6,
            'num_plates': 12,
            'n_stones': int(self.dem.N),
            'duration_s': float(self.sim_time_s),
            'robot_weight_n': float(live_weight_n),
            'mean_total_fz_n': mean_fz,
            'fz_std_n': float(fz_arr.std()) if fz_arr.size > 0 else 0.0,
            'fz_rel_err': abs(mean_fz - live_weight_n) / max(live_weight_n, 1e-6),
            'forward_distance_m': dist_m,
            'mean_up_z': float(self._up_z_sum_t.item()) / max(1, self._up_z_count),
            'mean_y_mm': float(self.core.x[0, :12, 1].mean().item() * 1000.0),
            'n_stones_moved_gt_5mm': int((disp_mm > 5.0).sum().item()),
            'mean_stone_rot_deg': float(rot_deg.mean().item()),
            'min_head_clearance_mm': float(self._min_head_clr_mm),
            'min_tail_clearance_mm': float(self._min_tail_clr_mm),
            'clamp_stats': _flush_clamp_stats(self._clamp_stats_gpu),
            'finite': bool(self.dem.check_finite() and torch.isfinite(self.core.x).all().item()),
            **self._work_tracker.metrics(
                live_weight_n,
                dist_m,
                'rl_min_cot' if self.policy_ctrl is not None else 'open_loop',
            ),
        }


def run_v2_gravel_demo(
    out_npz: str | Path,
    cfg: V2GravelCfg | None = None,
    *,
    duration_s: float = 5.0,
    fps: float = 30.0,
    policy_ckpt: str | Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    task = V2GravelTask(cfg, policy_ckpt=policy_ckpt)
    c = task.cfg
    n_frames = max(2, int(round(float(duration_s) * float(fps))))
    dt_frame = 1.0 / float(fps)
    ticks_per_frame = max(1, int(round(dt_frame / task._dt_tick)))

    x_frames, w_frames, sv_frames, yw_frames, sp_frames, sq_frames, wrench_frames, fz_trace, t_frames = [], [], [], [], [], [], [], [], []
    for fi in range(n_frames):
        if fi > 0:
            task.step(ticks=ticks_per_frame)
        if fi % 15 == 0 or fi == n_frames - 1:
            task.update_clearance_sample()
        x_frames.append(task.core.x[0].detach().cpu().numpy().astype(np.float32))
        w_frames.append(task.last_wheel_poses[0].detach().cpu().numpy().astype(np.float32))
        sv_frames.append(task.core.servo[0].detach().cpu().numpy().astype(np.float32))
        yw_frames.append(task.core.yaw[0].detach().cpu().numpy().astype(np.float32))
        sp_frames.append(task.dem.x[0].detach().cpu().numpy().astype(np.float32))
        sq_frames.append(task.dem.q[0].detach().cpu().numpy().astype(np.float32))
        wnp = task.last_wrench[0].detach().cpu().numpy().astype(np.float32)
        wrench_frames.append(wnp)
        fz_trace.append(float(wnp[:, 2].sum()))
        t_frames.append(float(task.sim_time_s))

    x_arr, sv_arr, yw_arr, act_metrics = _compute_actuation_metrics(x_frames, sv_frames, yw_frames)
    summ = task.summary()
    summ.update(act_metrics)
    summ['wall_time_s'] = float(time.perf_counter() - t0)
    summ['n_frames'] = int(n_frames)
    summ['fps'] = float(fps)
    summ['npz_path'] = str(out_npz)

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _export_pack_dict(task, summ, {
        't': np.asarray(t_frames, dtype=np.float32),
        'x_nodes': x_arr,
        'wheel_poses': np.stack(w_frames, axis=0),
        'servo_angles': sv_arr,
        'yaw_angles': yw_arr,
        'plate_wrenches': np.stack(wrench_frames, axis=0),
        'total_fz_trace': np.asarray(fz_trace, dtype=np.float32),
    })
    payload.update({
        'terrain_type': np.asarray('gravel'),
        'stone_pos': np.stack(sp_frames, axis=0),
        'stone_quat': np.stack(sq_frames, axis=0),
        'stone_radii': task.dem.radii.detach().cpu().numpy().astype(np.float32),
        'bed_bounds': np.asarray([
            c.bed_x_range[0], c.bed_x_range[1],
            c.bed_y_range[0], c.bed_y_range[1],
            c.bed_z_bottom, 0.0,
        ], dtype=np.float32),
    })
    np.savez_compressed(out_path, **payload)
    return summ


# ---------------------------------------------------------------------------
# Terrain 4: Living Compliant Grass + Root-Mat Turf (GrassTurfGpuSolver)
# ---------------------------------------------------------------------------
@dataclass
class V2GrassCfg:
    """Living Cosserat Grass + Root-Mat configuration for 6-segment integrated_head_v2."""

    batch: int = 1
    rom_dt: float = 0.0005
    coupling_dt: float = 0.002
    turf_substeps: int = 8
    bed_x_range: tuple[float, float] = (-2.75, 0.30)
    bed_y_range: tuple[float, float] = (-0.42, 0.42)
    num_blades: int = 10200
    num_segments: int = 4
    blade_length_range_m: tuple[float, float] = (0.056, 0.092)
    blade_width_range_m: tuple[float, float] = (0.0035, 0.0050)
    blade_ei_range_nm2: tuple[float, float] = (3.0e-6, 6.0e-6)
    soil_grid_dims: tuple[int, int] = (340, 114)
    soil_z0: float = 0.0
    bw_k: float = 1.6e6
    bw_n: float = 0.85
    soil_damp: float = 3.2e4
    mu_stem: float = 0.44
    strip_mu: float = 0.04
    wheel_half_extents: tuple[float, float, float] = V2_WHEEL_HALF_EXTENTS
    aniso_mu: tuple[float, float, float] = V2_TERRAIN_ANISO_MU['grass']
    strip_capsule_radius_m: float = 0.0015
    rope_amp_deg: float = 54.0
    yaw_amp_deg: float = 15.0
    heading_kp_y: float = 1.6
    heading_kp_psi: float = 1.0
    period_s: float = 0.60
    rope_phase_deg: float = 60.0
    settle_s: float = 0.14
    ramp_s: float = 0.28
    apply_servo_filter: bool = False
    seed: int = 2026
    device: str = 'cuda'


class V2GrassTask:
    """6-segment 48-strip integrated_head_v2 coupled two-way with 10,200 Cosserat grass blades."""

    def __init__(
        self,
        cfg: V2GrassCfg | None = None,
        *,
        policy_ctrl: _V2RLPolicyController | None = None,
        policy_ckpt: str | Path | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else V2GrassCfg()
        self.policy_ctrl = policy_ctrl
        c = self.cfg
        self.device = torch.device(c.device)
        self.batch = int(c.batch)

        rig = _init_v2_rig(
            self.device, self.batch, c.rom_dt, c.coupling_dt,
            c.wheel_half_extents, c.aniso_mu, c.strip_capsule_radius_m,
        )
        self._rig = rig
        self.core: GPUCore = rig['core']
        self.hardware: HardwareConfig = rig['hw']
        if self.policy_ctrl is None and policy_ckpt is not None:
            self.policy_ctrl = _V2RLPolicyController(Path(policy_ckpt), self.device, self.hardware)
        self._dt_tick: float = rig['dt_tick']
        self.robot_weight_n: float = rig['weight_n']

        meadow = make_grass_meadow_layout(
            (c.bed_x_range[0] + 0.008, c.bed_x_range[1] - 0.008),
            (c.bed_y_range[0] + 0.008, c.bed_y_range[1] - 0.008),
            num_blades=c.num_blades, num_segments=c.num_segments,
            length_range_m=c.blade_length_range_m, width_range_m=c.blade_width_range_m,
            ei_range_nm2=c.blade_ei_range_nm2, seed=c.seed, dtype=torch.float32,
        )
        self.grass = GrassTurfGpuSolver(
            meadow['root_xy'], meadow['blade_len'], meadow['blade_width'], meadow['blade_ei'],
            blade_yaw=meadow['blade_yaw'], dpsi_nat=meadow['dpsi_nat'],
            num_segments=c.num_segments, batch=self.batch, dt=self._dt_tick, substeps=c.turf_substeps,
            soil_x_range=c.bed_x_range, soil_y_range=c.bed_y_range,
            soil_grid_dims=c.soil_grid_dims, soil_z0=c.soil_z0,
            bw_k=c.bw_k, bw_n=c.bw_n, soil_damp=c.soil_damp,
            blade_radius=0.0032, mu_stem=c.mu_stem, device=self.device, dtype=torch.float32,
        )

        self._wrench_24 = torch.zeros((self.batch, 24, 6), device=self.device, dtype=torch.float32)
        self.last_wrench = torch.zeros((self.batch, 12, 6), device=self.device, dtype=torch.float32)
        self.last_wheel_poses = torch.zeros((self.batch, 12, 7), device=self.device, dtype=torch.float32)
        self.sim_time_s = 0.0
        self._init_mean_x = torch.zeros((self.batch,), device=self.device, dtype=torch.float32)
        self._init_tail_x = torch.zeros((self.batch,), device=self.device, dtype=torch.float32)
        self._fz_trace: list[float] = []
        self._fz_buf: list[torch.Tensor] = []
        self._up_z_sum_t = torch.zeros((), device=self.device, dtype=torch.float64)
        self._up_z_count = 0
        self._min_head_clr_mm = float('inf')
        self._min_tail_clr_mm = float('inf')
        self._clamp_stats_gpu = torch.zeros(8, device=self.device, dtype=torch.float64)
        self._work_tracker = _WorkTracker(self.core)
        self.reset()

    def reset(self) -> None:
        c = self.cfg
        _zero_core_state(self.core)
        self.core.x[:, :, 0] += (0.08 - float(self.core.x[0, 0, 0].item()))
        self.grass.reset()
        cur_bot_z = _init_core_for_policy(self.core, self.hardware, self._rig) if self.policy_ctrl is not None else self._rig['rest_wheel_bot_z']
        self.core.x[:, :, 2] += (float(c.soil_z0) + 0.001 - cur_bot_z)

        self._wrench_24.zero_()
        self.last_wrench.zero_()
        w_poses, _, _ = _compute_wheel_poses_and_boxes(self.core, self._rig)
        self.last_wheel_poses.copy_(w_poses)
        self.sim_time_s = 0.0
        self._init_mean_x.copy_(self.core.x[:, :12, 0].mean(dim=1))
        self._init_tail_x.copy_(self.core.x[:, 0, 0])
        if self.policy_ctrl is not None:
            self.policy_ctrl.reset(self.core)
        self._work_tracker.reset(self.core)
        self._fz_trace = []
        self._fz_buf = []
        self._up_z_sum_t.zero_()
        self._up_z_count = 0
        self._min_head_clr_mm = float('inf')
        self._min_tail_clr_mm = float('inf')
        self._clamp_stats_gpu.zero_()

    def update_clearance_sample(self) -> None:
        c = self.cfg
        sz = self.grass.soil_z[0]
        nx_s, ny_s = sz.shape
        x0, x1 = float(c.bed_x_range[0]), float(c.bed_x_range[1])
        y0, y1 = float(c.bed_y_range[0]), float(c.bed_y_range[1])

        def _zg(xy: torch.Tensor) -> torch.Tensor:
            ix = ((xy[:, 0] - x0) / max(x1 - x0, 1e-6) * (nx_s - 1)).round().long().clamp(0, nx_s - 1)
            iy = ((xy[:, 1] - y0) / max(y1 - y0, 1e-6) * (ny_s - 1)).round().long().clamp(0, ny_s - 1)
            return sz[ix, iy]

        h_c, t_c = _sample_head_tail_clearances(self.core, self._rig, _zg)
        self._min_head_clr_mm = min(self._min_head_clr_mm, h_c)
        self._min_tail_clr_mm = min(self._min_tail_clr_mm, t_c)

    def step(self, *, ticks: int = 1) -> None:
        c = self.cfg
        rig = self._rig
        for _ in range(int(ticks)):
            w_poses, w_vel, boxes = _compute_wheel_poses_and_boxes(self.core, rig)
            if self.policy_ctrl is not None:
                self.policy_ctrl.step_tick(self.core, self._dt_tick, self.sim_time_s, float(c.settle_s))
            else:
                tgt, yw = _compute_v2_gait_with_heading(
                    self.core, self.hardware, w_poses[:, :, :3],
                    self.sim_time_s, c.settle_s, c.ramp_s,
                    c.rope_amp_deg, c.yaw_amp_deg, c.period_s, c.rope_phase_deg,
                    c.heading_kp_y, c.heading_kp_psi,
                    dt_tick=self._dt_tick,
                    apply_servo_filter=bool(c.apply_servo_filter),
                )
                self.core.target.copy_(tgt)
                self.core.yaw.copy_(yw)

            bx = torch.cat((self.core.x[:, :12, :3].to(torch.float32), w_poses[:, :, :3]), dim=1).contiguous()
            bv = torch.cat((self.core.v[:, :12, :].to(torch.float32), w_vel), dim=1).contiguous()
            strips = _build_live_strip_capsules(self.core, rig)

            self.grass.step(
                dt=self._dt_tick, substeps=c.turf_substeps,
                body_x=bx, body_v=bv, body_radii=rig['grass_body_radii_24'], body_mass=rig['couple_mass_24'],
                capsules=_build_live_grass_hull_capsules(self.core, rig),
                boxes=boxes, box_aniso_mu=rig['box_aniso'],
                strip_capsules=strips, strip_mu=float(c.strip_mu),
                include_rootmat_contact=True, wrench_out=self._wrench_24,
            )
            w_12 = _transfer_24_to_12_wrench(self.core, self._wrench_24, w_poses[:, :, :3])
            self.last_wrench.copy_(w_12.to(torch.float32))
            self.last_wheel_poses.copy_(w_poses)

            _apply_n_plate_wrench_impulse(
                self.core, w_12, self._dt_tick,
                force_clip=120.0, torque_clip=12.0, max_dv_lin=1.0, max_dv_ang=120.0,
                stats_gpu=self._clamp_stats_gpu,
            )
            _apply_bed_floor_contact(self.core, rig, w_poses, float(c.soil_z0) - 0.035, self._dt_tick)
            _apply_overhang_gravity_torques(self.core, self._dt_tick)
            self.core.advance_steps(rig['core_steps'])
            self.sim_time_s += self._dt_tick
            self._work_tracker.accumulate(self.core, self._dt_tick, self.sim_time_s >= float(c.settle_s))

            if self.sim_time_s >= float(c.settle_s):
                self._fz_buf.append(self.last_wrench[0, :, 2].sum())
                R_pl = quat_to_mat(self.core.x[0, :12, 3:7])
                self._up_z_sum_t.add_(R_pl[:, 2, 2].mean())
                self._up_z_count += 1

    def summary(self) -> dict[str, Any]:
        nodes = self.grass.compute_blade_nodes()[0]
        tips, roots = nodes[:, -1, :], nodes[:, 0, :]
        height_ratio = ((tips[:, 2] - roots[:, 2]) / self.grass.blade_len).clamp(0.0, 1.0)
        tip_tilt_deg = torch.rad2deg(torch.acos(height_ratio.clamp(-1.0, 1.0)))

        x_robot_min = float(self.core.x[0, :12, 0].min().item()) - 0.04
        x_robot_max = float(self.core.x[0, :12, 0].max().item()) + 0.04
        x_start_tail = float(self._init_tail_x[0].item())
        rx, ry = self.grass.root_xy[:, 0], self.grass.root_xy[:, 1]
        wheel_lane = (ry.abs() >= 0.012) & (ry.abs() <= 0.046)
        wheel_under = wheel_lane & (rx >= x_robot_min) & (rx <= x_robot_max)
        wheel_wake = wheel_lane & (rx > x_robot_max + 0.03) & (rx <= x_start_tail)
        undist = ry.abs() >= 0.14

        h_und = float(height_ratio[undist].mean().item()) if int(undist.sum()) > 0 else 0.98
        h_w_und = float(height_ratio[wheel_under].mean().item()) if int(wheel_under.sum()) > 0 else 0.5
        h_w_wake = float(height_ratio[wheel_wake].mean().item()) if int(wheel_wake.sum()) > 0 else h_und
        wheel_bend = float(tip_tilt_deg[wheel_under].mean().item()) if int(wheel_under.sum()) > 0 else 0.0
        recovery_pct = 100.0 * max(0.0, h_w_wake - h_w_und) / max(h_und - h_w_und, 1e-4)

        fz_arr = torch.stack(self._fz_buf).detach().cpu().numpy().astype(np.float64) if self._fz_buf else np.zeros(0, dtype=np.float64)
        self._fz_trace = fz_arr.tolist()
        mean_fz = float(fz_arr.mean()) if fz_arr.size > 0 else 0.0
        dist_m = float((self._init_mean_x[0] - self.core.x[0, :12, 0].mean()).item())
        live_weight_n = compute_live_robot_weight_n(self.core, self._rig['strip_mass_kg'])
        self.robot_weight_n = live_weight_n
        self.update_clearance_sample()
        return {
            'robot_model': 'integrated_head_v2',
            'terrain_type': 'grass',
            'ground_contact': bool(self.core.ground_contact),
            'num_segments': 6,
            'num_plates': 12,
            'n_blades': int(self.grass.N),
            'duration_s': float(self.sim_time_s),
            'robot_weight_n': float(live_weight_n),
            'mean_total_fz_n': mean_fz,
            'fz_std_n': float(fz_arr.std()) if fz_arr.size > 0 else 0.0,
            'fz_rel_err': abs(mean_fz - live_weight_n) / max(live_weight_n, 1e-6),
            'forward_distance_m': dist_m,
            'mean_up_z': float(self._up_z_sum_t.item()) / max(1, self._up_z_count),
            'mean_y_mm': float(self.core.x[0, :12, 1].mean().item() * 1000.0),
            'wheel_track_bend_deg': wheel_bend,
            'wake_elastic_recovery_pct': min(100.0, recovery_pct),
            'min_head_clearance_mm': float(self._min_head_clr_mm),
            'min_tail_clearance_mm': float(self._min_tail_clr_mm),
            'clamp_stats': _flush_clamp_stats(self._clamp_stats_gpu),
            'finite': bool(self.grass.check_finite() and torch.isfinite(self.core.x).all().item()),
            **self._work_tracker.metrics(
                live_weight_n,
                dist_m,
                'rl_min_cot' if self.policy_ctrl is not None else 'open_loop',
            ),
        }


def run_v2_grass_demo(
    out_npz: str | Path,
    cfg: V2GrassCfg | None = None,
    *,
    duration_s: float = 5.0,
    fps: float = 30.0,
    policy_ckpt: str | Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    task = V2GrassTask(cfg, policy_ckpt=policy_ckpt)
    c = task.cfg
    n_frames = max(2, int(round(float(duration_s) * float(fps))))
    dt_frame = 1.0 / float(fps)
    ticks_per_frame = max(1, int(round(dt_frame / task._dt_tick)))

    x_frames, w_frames, sv_frames, yw_frames, dpsi_frames, soil_frames, spl_frames, wrench_frames, fz_trace, t_frames = [], [], [], [], [], [], [], [], [], []
    for fi in range(n_frames):
        if fi > 0:
            task.step(ticks=ticks_per_frame)
        if fi % 15 == 0 or fi == n_frames - 1:
            task.update_clearance_sample()
        x_frames.append(task.core.x[0].detach().cpu().numpy().astype(np.float32))
        w_frames.append(task.last_wheel_poses[0].detach().cpu().numpy().astype(np.float32))
        sv_frames.append(task.core.servo[0].detach().cpu().numpy().astype(np.float32))
        yw_frames.append(task.core.yaw[0].detach().cpu().numpy().astype(np.float32))
        dpsi_frames.append(task.grass.dpsi[0].detach().cpu().numpy().astype(np.float32))
        soil_frames.append(task.grass.soil_z[0].detach().cpu().numpy().astype(np.float32))
        spl_frames.append(task.grass.soil_pl[0].detach().cpu().numpy().astype(np.float32))
        wnp = task.last_wrench[0].detach().cpu().numpy().astype(np.float32)
        wrench_frames.append(wnp)
        fz_trace.append(float(wnp[:, 2].sum()))
        t_frames.append(float(task.sim_time_s))

    x_arr, sv_arr, yw_arr, act_metrics = _compute_actuation_metrics(x_frames, sv_frames, yw_frames)
    summ = task.summary()
    summ.update(act_metrics)
    summ['wall_time_s'] = float(time.perf_counter() - t0)
    summ['n_frames'] = int(n_frames)
    summ['fps'] = float(fps)
    summ['npz_path'] = str(out_npz)

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _export_pack_dict(task, summ, {
        't': np.asarray(t_frames, dtype=np.float32),
        'x_nodes': x_arr,
        'wheel_poses': np.stack(w_frames, axis=0),
        'servo_angles': sv_arr,
        'yaw_angles': yw_arr,
        'plate_wrenches': np.stack(wrench_frames, axis=0),
        'total_fz_trace': np.asarray(fz_trace, dtype=np.float32),
    })
    payload.update({
        'terrain_type': np.asarray('grass'),
        'blade_dpsi': np.stack(dpsi_frames, axis=0),
        'soil_hf': np.stack(soil_frames, axis=0),
        'soil_pl': np.stack(spl_frames, axis=0),
        'root_xy': task.grass.root_xy.detach().cpu().numpy().astype(np.float32),
        'blade_len': task.grass.blade_len.detach().cpu().numpy().astype(np.float32),
        'blade_width': task.grass.blade_width.detach().cpu().numpy().astype(np.float32),
        'blade_yaw': task.grass.blade_yaw.detach().cpu().numpy().astype(np.float32),
        'num_segments': np.int32(task.grass.M),
        'num_grass_segments': np.int32(task.grass.M),
        'bed_bounds': np.asarray([
            c.bed_x_range[0], c.bed_x_range[1],
            c.bed_y_range[0], c.bed_y_range[1],
            c.soil_z0 - 0.05, c.soil_z0,
        ], dtype=np.float32),
    })
    np.savez_compressed(out_path, **payload)
    return summ


# ---------------------------------------------------------------------------
# Unified CLI Driver
# ---------------------------------------------------------------------------
def run_v2_4terrain_demos(
    out_dir: str | Path = 'runs/demos/four_terrains_v2',
    *,
    duration_s: float = 5.0,
    fps: float = 30.0,
    terrains: tuple[str, ...] = ('sand', 'soil', 'mud', 'gravel', 'grass'),
    policy_ckpt: str | Path | None = None,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {}
    if 'sand' in terrains:
        print('[v2 Physics] Running Dry Loose Sand (6-seg GPUCore + MLS-MPM)...', flush=True)
        res['sand'] = run_v2_sand_or_soil_demo(
            out / 'serpworm_dry_sand_traj.npz', V2SandCfg(),
            duration_s=duration_s, fps=fps, policy_ckpt=policy_ckpt,
        )
        print('  -> sand:', json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res['sand'].items() if k != 'clamp_stats'}), flush=True)
        torch.cuda.empty_cache()
    if 'soil' in terrains:
        print('[v2 Physics] Running Cohesive Wet Loam Soil (6-seg GPUCore + Cohesive MLS-MPM)...', flush=True)
        res['soil'] = run_v2_sand_or_soil_demo(
            out / 'serpworm_cohesive_soil_traj.npz', V2CohesiveSoilCfg(),
            duration_s=duration_s, fps=fps, policy_ckpt=policy_ckpt,
        )
        print('  -> soil:', json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res['soil'].items() if k != 'clamp_stats'}), flush=True)
        torch.cuda.empty_cache()
    if 'mud' in terrains:
        print('[v2 Physics] Running Viscoplastic Saturated Mud (6-seg GPUCore + Viscoplastic MLS-MPM)...', flush=True)
        res['mud'] = run_v2_sand_or_soil_demo(
            out / 'serpworm_mud_traj.npz', V2MudCfg(),
            duration_s=duration_s, fps=fps, policy_ckpt=policy_ckpt,
        )
        print('  -> mud:', json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res['mud'].items() if k != 'clamp_stats'}), flush=True)
        torch.cuda.empty_cache()
    if 'gravel' in terrains:
        print('[v2 Physics] Running Discrete 3D DEM Gravel (6-seg GPUCore + DEM)...', flush=True)
        res['gravel'] = run_v2_gravel_demo(
            out / 'serpworm_gravel_dem_traj.npz', V2GravelCfg(),
            duration_s=duration_s, fps=fps, policy_ckpt=policy_ckpt,
        )
        print('  -> gravel:', json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res['gravel'].items() if k != 'clamp_stats'}), flush=True)
        torch.cuda.empty_cache()
    if 'grass' in terrains:
        print('[v2 Physics] Running Living Cosserat Grass + Root-Mat Turf (6-seg GPUCore + GrassTurf)...', flush=True)
        res['grass'] = run_v2_grass_demo(
            out / 'serpworm_grass_turf_traj.npz', V2GrassCfg(),
            duration_s=duration_s, fps=fps, policy_ckpt=policy_ckpt,
        )
        print('  -> grass:', json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res['grass'].items() if k != 'clamp_stats'}), flush=True)
        torch.cuda.empty_cache()

    summ_file = out / 'serpworm_4terrain_summaries.json'
    existing = json.loads(summ_file.read_text(encoding='utf-8')) if summ_file.is_file() else {}
    existing.update(res)
    summ_file.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[v2 Physics Summary Written] -> {summ_file}', flush=True)
    return existing


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Run 6-segment integrated_head_v2 5-terrain physics suite.')
    ap.add_argument('--out-dir', type=Path, default=REPO_ROOT / 'runs' / 'demos' / 'four_terrains_v2')
    ap.add_argument('--duration', type=float, default=5.0)
    ap.add_argument('--fps', type=float, default=30.0)
    ap.add_argument('--terrains', type=str, default='sand,soil,mud,gravel,grass')
    ap.add_argument('--policy-ckpt', type=Path, default=None)
    args = ap.parse_args(argv)
    t_list = tuple(t.strip().lower() for t in args.terrains.split(',') if t.strip())
    run_v2_4terrain_demos(
        args.out_dir, duration_s=args.duration, fps=args.fps, terrains=t_list, policy_ckpt=args.policy_ckpt,
    )


if __name__ == '__main__':
    main()
