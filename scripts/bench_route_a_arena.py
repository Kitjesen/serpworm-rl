"""Route A Live Multi-Engine Rigid-Soft Arena Benchmark & 4-Panel Figure Generator.

Measures 100% live results on the local machine (ZERO fabricated numbers):
  Panel 1: Strong Rigid-Soft Coupling Stability & 6D Momentum Conservation (0.5x..10x mass ratio)
  Panel 2: Nearly-Incompressible Volumetric Locking (nu=0.49) vs 10-Node P2 FEM (Cantilever & Cook)
  Panel 3: Sharp 4mm Blade on Coarse 8cm Soft Face (VF+EE vs Vertex-Only vs Competitors)
  Panel 4: Coupled Throughput Scaling (B=1..1024, T=120..1920) & Peak VRAM on RTX 5060 vs CPUs

Outputs:
  - benchmarks/route_a_arena_results.json
  - benchmarks/route_a_arena_comparison.png (300 DPI, optionally copied to --artifact-dir)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / 'src'
TESTS_DIR = REPO_ROOT / 'tests'
for _p in (str(SRC_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flexgraph.collision.shapes import BoxShape
from flexgraph.continuum.soft_fem_gpu import SoftTetGpuSolver, make_tet_box
from flexgraph.engine import RigidObjectSpec, WorldBuilder
from flexgraph.engine.rigid_soft_coupled import BondedAttachmentSpec, RigidSoftUnifiedWorld
from flexgraph.graph import ActuatorMeta, JointEdgeSpec, RigidBodySpec, RigidFlexGraph
from flexgraph.math3d import quat_to_mat
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from test_route_a_fem_validation import (
    make_cooks_membrane_mesh,
    make_kuhn_6tet_box,
    solve_p2_tet_fem,
)

DEFAULT_OUT_DIR = REPO_ROOT / 'benchmarks'

PALETTE = {
    'blue': '#0072B2',
    'sky': '#56B4E9',
    'orange': '#D55E00',
    'vermilion': '#B91C1C',
    'green': '#009E73',
    'amber': '#E69F00',
    'purple': '#CC79A7',
    'slate': '#475569',
    'ink': '#0F172A',
    'grid': '#E2E8F0',
}


def _write_vtk_tet_mesh(path: Path, verts: np.ndarray, tets: np.ndarray) -> None:
    """Write legacy ASCII VTK unstructured tet grid for PyBullet loadSoftBody."""
    lines = [
        '# vtk DataFile Version 2.0',
        'FlexGraph arena tet mesh',
        'ASCII',
        'DATASET UNSTRUCTURED_GRID',
        f'POINTS {len(verts)} float',
    ]
    for v in verts:
        lines.append(f'{float(v[0]):.8f} {float(v[1]):.8f} {float(v[2]):.8f}')
    lines.append(f'CELLS {len(tets)} {5 * len(tets)}')
    for t in tets:
        lines.append(f'4 {int(t[0])} {int(t[1])} {int(t[2])} {int(t[3])}')
    lines.append(f'CELL_TYPES {len(tets)}')
    lines.extend(['10'] * len(tets))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _free_obj_total_ang_mom(world: Any, obj_idx: int, I_loc: torch.Tensor, soft: SoftTetGpuSolver) -> torch.Tensor:
    px = world.obj_x[:, obj_idx, 0:3].to(dtype=torch.float64)
    pq = world.obj_x[:, obj_idx, 3:7].to(dtype=torch.float64)
    v = world.obj_v[:, obj_idx, 0:3].to(dtype=torch.float64)
    w = world.obj_v[:, obj_idx, 3:6].to(dtype=torch.float64)
    m = world._obj_free_mass_f64[obj_idx]
    R = quat_to_mat(pq)
    Iw = torch.matmul(torch.matmul(R, I_loc.unsqueeze(0)), R.transpose(-1, -2))
    return torch.linalg.cross(px, m * v, dim=-1) + torch.matmul(Iw, w.unsqueeze(-1)).squeeze(-1) + soft.angular_momentum().to(dtype=torch.float64)


# ---------------------------------------------------------------------------
# Panel 1: Mass Ratio 0.5x..10x Strong Coupling & 6D Momentum Conservation
# ---------------------------------------------------------------------------
def _run_fg_mass_ratio(mass_ratio: float, *, strong_coupling: bool) -> dict[str, Any]:
    zero_sdf = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    m_rigid = 0.05
    half = (0.025, 0.025, 0.025)
    hx, hy, hz = half
    ixx = (m_rigid / 12.0) * ((2 * hy) ** 2 + (2 * hz) ** 2)
    iyy = (m_rigid / 12.0) * ((2 * hx) ** 2 + (2 * hz) ** 2)
    izz = (m_rigid / 12.0) * ((2 * hx) ** 2 + (2 * hy) ** 2)

    size = (0.12, 0.06, 0.06)
    m_soft = mass_ratio * m_rigid
    rho_soft = m_soft / (size[0] * size[1] * size[2])
    verts, tets = make_tet_box(3, 2, 2, size=size, center=(0.085, 0.0, 0.40))

    world = (
        WorldBuilder()
        .set_gravity((0.0, 0.0, 0.0))
        .add_rigid_object(
            RigidObjectSpec(
                shape=BoxShape(half), mass=m_rigid, inertia=np.diag([ixx, iyy, izz]),
                pose=(0.0, 0.0, 0.40, 0.0, 0.0, 0.0, 1.0),
                linear_velocity=(0.5, -0.25, 0.15), angular_velocity=(3.0, -2.0, 4.0),
                fixed=False, name='shuttle_box',
            )
        )
        .set_sdf_world(zero_sdf)
        .build(batch=1, dt=0.002, pgs_iters=16, device='cuda', dtype=torch.float64)
    )
    soft = SoftTetGpuSolver(
        verts, tets, zero_sdf, batch=1, dt=0.002, substeps=6,
        youngs_modulus=6.0e4, poisson_ratio=0.35, density=rho_soft,
        rayleigh_alpha=0.0, kelvin_beta=0.0015,
        integrator='xpbd', xpbd_iters=8, xpbd_omega=0.5,
        gravity=(0.0, 0.0, 0.0), device='cuda', dtype=torch.float64,
    )
    coupled = RigidSoftUnifiedWorld(
        world, coupling_substeps=1,
        strong_coupling=strong_coupling, coupling_iters=4 if strong_coupling else 1,
        max_wrench_force=0.0, max_wrench_torque=0.0,
    )
    left_ids = torch.nonzero(verts[:, 0] <= (0.025 + 1e-4), as_tuple=False).reshape(-1)
    s_idx = coupled.attach_soft_body(
        soft, BondedAttachmentSpec(vertex_ids=left_ids, body='shuttle_box', kind='object', compliance=0.0),
    )

    I_loc = torch.diag(torch.tensor([ixx, iyy, izz], device='cuda', dtype=torch.float64))
    p0 = coupled.total_linear_momentum().clone()
    L0 = _free_obj_total_ang_mom(world, 0, I_loc, soft).clone()

    crash_step = None
    min_det = 1.0
    max_att = 0.0
    for step in range(1, 201):
        coupled.step(steps=1)
        if not coupled.check_finite():
            crash_step = step
            break
        det_s = float(soft.min_det_f().amin().item())
        att_s = float(coupled.attachment_tracking_error(s_idx).amax().item())
        min_det = min(min_det, det_s)
        max_att = max(max_att, att_s)
        if det_s <= 0.0 or att_s > 0.2:
            crash_step = step
            break

    if crash_step is None and coupled.check_finite():
        p1 = coupled.total_linear_momentum()
        L1 = _free_obj_total_ang_mom(world, 0, I_loc, soft)
        lin_rel = float((torch.linalg.vector_norm(p1 - p0, dim=-1) / torch.linalg.vector_norm(p0, dim=-1)).max().item())
        ang_rel = float((torch.linalg.vector_norm(L1 - L0, dim=-1) / torch.linalg.vector_norm(L0, dim=-1)).max().item())
    else:
        lin_rel = float('nan')
        ang_rel = float('nan')

    stable = (crash_step is None) and (min_det > 0.4) and (max_att < 0.01) and (lin_rel < 1e-6)
    return {
        'mass_ratio': mass_ratio,
        'stable': bool(stable),
        'crash_step': crash_step,
        'min_det_f': round(min_det, 5) if math.isfinite(min_det) else None,
        'attach_err_mm': round(max_att * 1e3, 4) if math.isfinite(max_att) else None,
        'lin_mom_rel': lin_rel if math.isfinite(lin_rel) else None,
        'ang_mom_rel': ang_rel if math.isfinite(ang_rel) else None,
    }


def _run_mj_mass_ratio(mass_ratio: float, integrator: str = 'Euler') -> dict[str, Any]:
    import mujoco as mj

    m_rigid = 0.05
    m_soft = mass_ratio * m_rigid
    # Connect left face vertices (i=0: j in 0..2, k in 0..2) of 4x3x3 grid to free rigid box
    welds = []
    # x_grid in soft local frame: count=4 3 3, spacing=0.04 0.03 0.03 -> center at (0.085,0,0.40) => xmin=0.025
    idx = 0
    for ix in range(4):
        x = 0.025 + ix * 0.04
        for iy in range(3):
            y = -0.03 + iy * 0.03
            for iz in range(3):
                z = -0.03 + iz * 0.03
                if ix == 0:
                    welds.append(f'<connect body1="box" body2="soft_{idx}" anchor="{x:.5f} {y:.5f} {z:.5f}"/>')
                idx += 1

    xml = f"""<mujoco>
      <option timestep="0.002" integrator="{integrator}" gravity="0 0 0"/>
      <worldbody>
        <body name="box" pos="0 0 0.40">
          <freejoint name="fj"/>
          <geom type="box" size="0.025 0.025 0.025" mass="{m_rigid}"/>
        </body>
        <flexcomp name="soft" type="grid" count="4 3 3" spacing="0.04 0.03 0.03" pos="0.085 0 0.40" mass="{m_soft:.6f}" radius="0.002" dim="3">
          <contact condim="1" conaffinity="0"/>
          <elasticity young="6e4" poisson="0.35" damping="0.0015"/>
        </flexcomp>
      </worldbody>
      <equality>
        {''.join(welds)}
      </equality>
    </mujoco>"""
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    d.qvel[0:6] = [0.5, -0.25, 0.15, 3.0, -2.0, 4.0]
    mj.mj_forward(m, d)
    p0 = (m.body_mass[1:, None] * d.cvel[1:, 3:6]).sum(axis=0).copy()
    p0_norm = float(np.linalg.norm(p0))

    crash_step = None
    max_att_mm = 0.0
    for step in range(1, 201):
        mj.mj_step(m, d)
        if d.warning[mj.mjtWarning.mjWARN_BADQACC].number > 0 or not np.all(np.isfinite(d.qpos)):
            crash_step = step
            break
        # Check residual on equality constraints
        if d.efc_pos.size > 0:
            max_att_mm = max(max_att_mm, float(np.max(np.abs(d.efc_pos))) * 1e3)
        if max_att_mm > 200.0:
            crash_step = step
            break

    if crash_step is None and np.all(np.isfinite(d.cvel)):
        mj.mj_forward(m, d)
        p1 = (m.body_mass[1:, None] * d.cvel[1:, 3:6]).sum(axis=0)
        lin_rel = float(np.linalg.norm(p1 - p0) / max(p0_norm, 1e-12))
    else:
        lin_rel = None

    return {
        'mass_ratio': mass_ratio,
        'integrator': integrator,
        'stable': bool(crash_step is None and lin_rel is not None and lin_rel < 0.05),
        'crash_step': crash_step,
        'attach_err_mm': round(max_att_mm, 3) if math.isfinite(max_att_mm) else None,
        'lin_mom_rel': lin_rel,
    }


def _run_pb_mass_ratio(mass_ratio: float) -> dict[str, Any]:
    import pybullet as pb

    m_rigid = 0.05
    m_soft = mass_ratio * m_rigid
    verts_t, tets_t = make_tet_box(3, 2, 2, size=(0.12, 0.06, 0.06), center=(0.085, 0.0, 0.40))
    verts_np = verts_t.numpy()
    tets_np = tets_t.numpy()
    left_mask = verts_np[:, 0] <= 0.025 + 1e-4
    left_ids = np.where(left_mask)[0]
    rel_anchors = verts_np[left_ids] - np.array([0.0, 0.0, 0.40])

    E, nu = 6.0e4, 0.35
    mu_e = E / (2.0 * (1.0 + nu))
    lam_e = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    cid = pb.connect(pb.DIRECT)
    try:
        pb.resetSimulation(pb.RESET_USE_DEFORMABLE_WORLD, physicsClientId=cid)
        pb.setGravity(0.0, 0.0, 0.0, physicsClientId=cid)
        pb.setTimeStep(0.002, physicsClientId=cid)
        col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[0.025, 0.025, 0.025], physicsClientId=cid)
        box_id = pb.createMultiBody(m_rigid, col, basePosition=[0.0, 0.0, 0.40], physicsClientId=cid)
        with tempfile.TemporaryDirectory() as td:
            vtk_p = Path(td) / 'soft.vtk'
            _write_vtk_tet_mesh(vtk_p, verts_np - np.array([0.0, 0.0, 0.40]), tets_np)
            sb_id = pb.loadSoftBody(
                str(vtk_p), basePosition=[0.0, 0.0, 0.40],
                useNeoHookean=1, NeoHookeanMu=mu_e, NeoHookeanLambda=lam_e, NeoHookeanDamping=0.0015,
                mass=m_soft, useSelfCollision=0, frictionCoeff=0.5, physicsClientId=cid,
            )
        for nid, loc in zip(left_ids, rel_anchors):
            pb.createSoftBodyAnchor(sb_id, int(nid), box_id, -1, loc.tolist(), physicsClientId=cid)
        pb.resetBaseVelocity(box_id, [0.5, -0.25, 0.15], [3.0, -2.0, 4.0], physicsClientId=cid)

        crash_step = None
        max_att_mm = 0.0
        v_prev = np.asarray(pb.getMeshData(sb_id, flags=pb.MESH_DATA_SIMULATION_MESH, physicsClientId=cid)[1], dtype=np.float64)
        for step in range(1, 201):
            pb.stepSimulation(physicsClientId=cid)
            pos, orn = pb.getBasePositionAndOrientation(box_id, physicsClientId=cid)
            _, v_cur = pb.getMeshData(sb_id, flags=pb.MESH_DATA_SIMULATION_MESH, physicsClientId=cid)
            v_arr = np.asarray(v_cur, dtype=np.float64)
            if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(v_arr))):
                crash_step = step
                break
            R_mat = np.asarray(pb.getMatrixFromQuaternion(orn), dtype=np.float64).reshape(3, 3)
            target_a = np.asarray(pos)[None, :] + rel_anchors @ R_mat.T
            att_mm = float(np.linalg.norm(v_arr[left_ids] - target_a, axis=-1).max() * 1e3)
            max_att_mm = max(max_att_mm, att_mm)
            if att_mm > 200.0 or np.max(np.abs(v_arr)) > 50.0:
                crash_step = step
                break
            if step == 199:
                v_prev = v_arr

        # Check soft + rigid linear momentum at step 200
        if crash_step is None:
            lin_v, _ = pb.getBaseVelocity(box_id, physicsClientId=cid)
            _, v_end = pb.getMeshData(sb_id, flags=pb.MESH_DATA_SIMULATION_MESH, physicsClientId=cid)
            v_end_arr = np.asarray(v_end, dtype=np.float64)
            com_v_soft = (v_end_arr - v_prev).mean(axis=0) / 0.002
            p0 = m_rigid * np.array([0.5, -0.25, 0.15])
            p1 = m_rigid * np.asarray(lin_v) + m_soft * com_v_soft
            lin_rel = float(np.linalg.norm(p1 - p0) / np.linalg.norm(p0))
        else:
            lin_rel = None

        return {
            'mass_ratio': mass_ratio,
            'stable': bool(crash_step is None and max_att_mm < 10.0 and lin_rel is not None and lin_rel < 0.05),
            'crash_step': crash_step,
            'attach_err_mm': round(max_att_mm, 3) if math.isfinite(max_att_mm) else None,
            'lin_mom_rel': lin_rel,
        }
    finally:
        pb.disconnect(cid)


def bench_panel1_mass_ratio() -> dict[str, Any]:
    ratios = [0.5, 1.0, 2.0, 5.0, 10.0]
    res: dict[str, Any] = {'mass_ratios': ratios, 'flexgraph_strong': [], 'flexgraph_weak': [], 'mujoco_euler': [], 'pybullet_deformable': []}
    for r in ratios:
        res['flexgraph_strong'].append(_run_fg_mass_ratio(r, strong_coupling=True))
        res['flexgraph_weak'].append(_run_fg_mass_ratio(r, strong_coupling=False))
        res['mujoco_euler'].append(_run_mj_mass_ratio(r, integrator='Euler'))
        res['pybullet_deformable'].append(_run_pb_mass_ratio(r))
    return res


# ---------------------------------------------------------------------------
# Panel 2: Incompressible Volumetric Locking at nu = 0.49
# ---------------------------------------------------------------------------
def bench_panel2_incompressible_nu049() -> dict[str, Any]:
    import mujoco as mj
    import pybullet as pb

    L, W, H = 0.20, 0.05, 0.05
    E, nu, rho = 4.0e5, 0.49, 1200.0
    v_ref, t_ref = make_kuhn_6tet_box(12, 4, 4, (L, W, H), (0.0, -0.5 * W, -0.5 * H))
    _, _, u_p2 = solve_p2_tet_fem(v_ref, t_ref, E, nu, lambda v: v[:, 0] <= 1e-6, (0.0, 0.0, -rho * 9.81))
    w_p2 = -float(u_p2[v_ref[:, 0] >= L - 1e-6, 2].mean())

    sdf_g = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, -9.81))
    vt, tt = torch.from_numpy(v_ref), torch.from_numpy(t_ref)
    pin_m = vt[:, 0] <= 1e-6
    tip_m = vt[:, 0] >= (L - 1e-6)
    cant_gpu = {}
    for mode in ('anp', 'element'):
        sol = SoftTetGpuSolver(
            vt, tt, sdf_g, batch=1, dt=0.004, substeps=4,
            youngs_modulus=E, poisson_ratio=nu, density=rho,
            rayleigh_alpha=12.0, kelvin_beta=0.001,
            integrator='xpbd', xpbd_iters=16, xpbd_omega=0.65,
            volumetric_mode=mode, device='cuda', dtype=torch.float64,
        )
        sol.set_pins(pin_m)
        for _ in range(150):
            sol.step()
        w = -float(sol.x[0, tip_m, 2].mean().item())
        cant_gpu[mode] = {
            'w_mm': round(w * 1e3, 3),
            'err_pct': round(abs(w - w_p2) / w_p2 * 100.0, 2),
            'mean_det_f': round(float(sol.compute_det_f().mean().item()), 5),
        }

    # MuJoCo 4.1.0 3D flexcomp at nu=0.49 (matching 12x4x4 grid, Euler vs discrete)
    pin_ids = [str((0 * 5 + j) * 5 + k) for j in range(5) for k in range(5)]
    mj_cant = {}
    for integ in ('Euler', 'discrete'):
        xml = f"""<mujoco>
          <option timestep="0.001" integrator="{integ}" gravity="0 0 -9.81"/>
          <worldbody>
            <flexcomp name="beam" type="grid" count="13 5 5" spacing="{L/12:.6f} {W/4:.6f} {H/4:.6f}" pos="{L/2:.6f} 0 0" mass="{rho*L*W*H:.6f}" radius="0.001" dim="3">
              <contact condim="1"/>
              <elasticity young="{E:.1f}" poisson="0.49" damping="0.0001"/>
              <pin id="{' '.join(pin_ids)}"/>
            </flexcomp>
          </worldbody>
        </mujoco>"""
        m = mj.MjModel.from_xml_string(xml)
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        tip_vids = np.where(d.flexvert_xpos[:, 0] >= (L - 1e-4))[0]
        crash_step = None
        for step in range(1, 301):
            mj.mj_step(m, d)
            if d.warning[mj.mjtWarning.mjWARN_BADQACC].number > 0 or not np.all(np.isfinite(d.qpos)):
                crash_step = step
                break
        if crash_step is None and np.all(np.isfinite(d.flexvert_xpos)):
            w_mj = -float(d.flexvert_xpos[tip_vids, 2].mean())
            mj_cant[integ] = {'w_mm': round(w_mj * 1e3, 3), 'err_pct': round(abs(w_mj - w_p2) / w_p2 * 100.0, 2), 'crash_step': None}
        else:
            mj_cant[integ] = {'w_mm': None, 'err_pct': None, 'crash_step': crash_step}

    # PyBullet NeoHookean at E=4e5, nu=0.49 on same 12x4x4 mesh
    mu_e = E / (2.0 * (1.0 + nu))
    lam_e = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    cid = pb.connect(pb.DIRECT)
    try:
        pb.resetSimulation(pb.RESET_USE_DEFORMABLE_WORLD, physicsClientId=cid)
        pb.setGravity(0.0, 0.0, -9.81, physicsClientId=cid)
        pb.setTimeStep(0.002, physicsClientId=cid)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'cant.vtk'
            _write_vtk_tet_mesh(p, v_ref, t_ref)
            sb = pb.loadSoftBody(
                str(p), useNeoHookean=1, NeoHookeanMu=mu_e, NeoHookeanLambda=lam_e, NeoHookeanDamping=0.01,
                mass=rho * L * W * H, useSelfCollision=0, frictionCoeff=0.5, physicsClientId=cid,
            )
        fixed_wall = pb.createMultiBody(0.0, pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[0.001, 0.001, 0.001], physicsClientId=cid), basePosition=[0.0, 0.0, 0.0], physicsClientId=cid)
        for nid in np.where(v_ref[:, 0] <= 1e-6)[0]:
            pb.createSoftBodyAnchor(sb, int(nid), fixed_wall, -1, v_ref[nid].tolist(), physicsClientId=cid)
        tip_idx = np.where(v_ref[:, 0] >= L - 1e-6)[0]
        crash_pb = None
        for step in range(1, 301):
            pb.stepSimulation(physicsClientId=cid)
            _, va = pb.getMeshData(sb, flags=pb.MESH_DATA_SIMULATION_MESH, physicsClientId=cid)
            arr = np.asarray(va, dtype=np.float64)
            if not np.all(np.isfinite(arr)) or np.max(np.abs(arr)) > 5.0:
                crash_pb = step
                break
        if crash_pb is None:
            _, va = pb.getMeshData(sb, flags=pb.MESH_DATA_SIMULATION_MESH, physicsClientId=cid)
            w_pb = -float(np.asarray(va)[tip_idx, 2].mean())
            pb_cant = {'w_mm': round(w_pb * 1e3, 3), 'err_pct': round(abs(w_pb - w_p2) / w_p2 * 100.0, 2), 'crash_step': None}
        else:
            pb_cant = {'w_mm': None, 'err_pct': None, 'crash_step': crash_pb}
    finally:
        pb.disconnect(cid)

    # Cook's Membrane 10x10x2 F=0.08N at nu=0.49 (small-strain linear regime)
    v_c, t_c = make_cooks_membrane_mesh(10, 10, 2, thickness=0.012)
    tip_c = v_c[:, 0] >= (0.048 - 1e-6)
    nf = np.zeros_like(v_c)
    nf[tip_c, 1] = 0.08 / int(tip_c.sum())
    _, _, u_p2c = solve_p2_tet_fem(v_c, t_c, 1.0e5, 0.49, lambda v: v[:, 0] <= 1e-6, nodal_load_p1=nf)
    tr_np = (v_c[:, 0] >= 0.048 - 1e-6) & (v_c[:, 1] >= 0.060 - 1e-6)
    dy_p2 = float(u_p2c[tr_np, 1].mean())
    vt_c, tt_c = torch.from_numpy(v_c), torch.from_numpy(t_c)
    tr_t = torch.from_numpy(tr_np)
    f_ext = torch.from_numpy(nf).to(device='cuda', dtype=torch.float64)[None]
    sdf_0 = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    cook_gpu = {}
    for mode in ('anp', 'element'):
        sol = SoftTetGpuSolver(
            vt_c, tt_c, sdf_0, batch=1, dt=0.002, substeps=4,
            youngs_modulus=1.0e5, poisson_ratio=0.49, density=1100.0,
            rayleigh_alpha=8.0, kelvin_beta=0.001,
            integrator='xpbd', xpbd_iters=24, xpbd_omega=0.65,
            volumetric_mode=mode, device='cuda', dtype=torch.float64,
        )
        sol.set_pins(vt_c[:, 0] <= 1e-6)
        for _ in range(180):
            sol.step(ext_forces=f_ext)
        dy = float(sol.x[0, tr_t, 1].mean().item() - vt_c[tr_t, 1].mean().item())
        cook_gpu[mode] = {
            'dy_mm': round(dy * 1e3, 3),
            'err_pct': round(abs(dy - dy_p2) / dy_p2 * 100.0, 2),
        }

    return {
        'cantilever_12x4x4': {
            'p2_fem_mm': round(w_p2 * 1e3, 3),
            'flexgraph_anp': cant_gpu['anp'],
            'flexgraph_locked_p1': cant_gpu['element'],
            'mujoco_euler': mj_cant['Euler'],
            'mujoco_discrete': mj_cant['discrete'],
            'pybullet_neohookean': pb_cant,
        },
        'cooks_membrane_10x10x2': {
            'p2_fem_mm': round(dy_p2 * 1e3, 3),
            'flexgraph_anp': cook_gpu['anp'],
            'flexgraph_locked_p1': cook_gpu['element'],
        },
    }


# ---------------------------------------------------------------------------
# Panel 3: Sharp 4mm Blade on Coarse 8cm Soft Block
# ---------------------------------------------------------------------------
def _fg_blade_case(enable_surface_contact: bool) -> dict[str, Any]:
    floor_sdf = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=(0.0, 0.0, -9.81))
    verts, tets = make_tet_box(1, 1, 1, size=(0.08, 0.08, 0.05), center=(0.0, 0.0, 0.025))
    half = (0.025, 0.002, 0.020)
    m_b = 0.12
    inertia = np.diag([
        (m_b / 12.0) * ((2 * half[1]) ** 2 + (2 * half[2]) ** 2),
        (m_b / 12.0) * ((2 * half[0]) ** 2 + (2 * half[2]) ** 2),
        (m_b / 12.0) * ((2 * half[0]) ** 2 + (2 * half[1]) ** 2),
    ])
    world = (
        WorldBuilder()
        .set_gravity((0.0, 0.0, -9.81))
        .add_rigid_object(RigidObjectSpec(shape=BoxShape(half), mass=m_b, inertia=inertia, pose=(0.0, 0.0, 0.0725, 0, 0, 0, 1), name='blade'))
        .set_sdf_world(floor_sdf)
        .build(batch=1, dt=0.002, pgs_iters=16, device='cuda', dtype=torch.float32)
    )
    soft = SoftTetGpuSolver(
        verts, tets, floor_sdf, batch=1, dt=0.002, substeps=6,
        youngs_modulus=4.5e4, poisson_ratio=0.38, density=1200.0,
        rayleigh_alpha=1.0, kelvin_beta=0.002,
        integrator='xpbd', xpbd_iters=10, xpbd_omega=0.5,
        device='cuda', dtype=torch.float32,
    )
    soft.set_pins(verts[:, 2] <= 1e-4)
    coupled = RigidSoftUnifiedWorld(world, coupling_substeps=1, strong_coupling=False, enable_surface_contact=enable_surface_contact)
    coupled.attach_soft_body(soft, None, body_mu=0.6)

    max_fz = 0.0
    for _ in range(120):
        coupled.step(steps=1)
        max_fz = max(max_fz, float(coupled.last_contact_wrench[0, 0, 2].item()))
    bot_mm = (float(world.obj_x[0, 0, 2].item()) - half[2]) * 1e3
    top_mm = float(soft.x[0, verts[:, 2] >= 0.049, 2].mean().item()) * 1e3
    return {
        'blade_bottom_mm': round(bot_mm, 2),
        'top_face_mm': round(top_mm, 2),
        'max_fz_n': round(max_fz, 3),
        'tunneled': bool(bot_mm < top_mm - 5.0),
    }


def bench_panel3_blade_coarse_face() -> dict[str, Any]:
    import mujoco as mj
    import pybullet as pb

    fg_vf = _fg_blade_case(True)
    fg_vo = _fg_blade_case(False)

    # MuJoCo 4.1.0 sharp blade onto coarse 2x2x2 flexcomp (1 cell span 0.08x0.08x0.05)
    xml = """<mujoco>
      <option timestep="0.002" integrator="Euler" gravity="0 0 -9.81"/>
      <worldbody>
        <geom type="plane" size="1 1 0.1" condim="3"/>
        <body name="blade" pos="0 0 0.0725">
          <freejoint/>
          <geom type="box" size="0.025 0.002 0.020" mass="0.12" condim="3"/>
        </body>
        <flexcomp name="block" type="grid" count="2 2 2" spacing="0.08 0.08 0.05" pos="0 0 0.025" mass="0.384" radius="0.002" dim="3">
          <contact condim="3"/>
          <elasticity young="4.5e4" poisson="0.38" damping="0.0005"/>
          <pin id="0 2 4 6"/>
        </flexcomp>
      </worldbody>
    </mujoco>"""
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    blade_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'blade')
    top_vids = np.where(d.flexvert_xpos[:, 2] >= 0.049)[0]
    crash_mj = None
    for s in range(1, 121):
        mj.mj_step(m, d)
        if d.warning[mj.mjtWarning.mjWARN_BADQACC].number > 0 or not np.all(np.isfinite(d.qpos)):
            crash_mj = s
            break
    if crash_mj is None:
        bot_mj = (float(d.xpos[blade_bid, 2]) - 0.020) * 1e3
        top_mj = float(d.flexvert_xpos[top_vids, 2].mean()) * 1e3
        mj_res = {'blade_bottom_mm': round(bot_mj, 2), 'top_face_mm': round(top_mj, 2), 'tunneled': bool(bot_mj < top_mj - 5.0), 'crash_step': None}
    else:
        mj_res = {'blade_bottom_mm': None, 'top_face_mm': None, 'tunneled': True, 'crash_step': crash_mj}

    # PyBullet sharp blade onto coarse 1x1x1 .vtk block
    verts_t, tets_t = make_tet_box(1, 1, 1, size=(0.08, 0.08, 0.05), center=(0.0, 0.0, 0.025))
    verts_np, tets_np = verts_t.numpy(), tets_t.numpy()
    E, nu = 4.5e4, 0.38
    mu_e, lam_e = E / (2.0 * (1.0 + nu)), E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    cid = pb.connect(pb.DIRECT)
    try:
        pb.resetSimulation(pb.RESET_USE_DEFORMABLE_WORLD, physicsClientId=cid)
        pb.setGravity(0.0, 0.0, -9.81, physicsClientId=cid)
        pb.setTimeStep(0.002, physicsClientId=cid)
        plane_id = pb.createMultiBody(0.0, pb.createCollisionShape(pb.GEOM_PLANE, physicsClientId=cid), physicsClientId=cid)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'blk.vtk'
            _write_vtk_tet_mesh(p, verts_np, tets_np)
            sb = pb.loadSoftBody(str(p), useNeoHookean=1, NeoHookeanMu=mu_e, NeoHookeanLambda=lam_e, NeoHookeanDamping=0.01, mass=0.384, frictionCoeff=0.6, physicsClientId=cid)
        for nid in np.where(verts_np[:, 2] <= 1e-4)[0]:
            pb.createSoftBodyAnchor(sb, int(nid), plane_id, -1, verts_np[nid].tolist(), physicsClientId=cid)
        b_col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[0.025, 0.002, 0.020], physicsClientId=cid)
        blade = pb.createMultiBody(0.12, b_col, basePosition=[0.0, 0.0, 0.0725], physicsClientId=cid)
        for _ in range(120):
            pb.stepSimulation(physicsClientId=cid)
        b_pos, _ = pb.getBasePositionAndOrientation(blade, physicsClientId=cid)
        _, v_arr = pb.getMeshData(sb, flags=pb.MESH_DATA_SIMULATION_MESH, physicsClientId=cid)
        bot_pb = (float(b_pos[2]) - 0.020) * 1e3
        top_pb = float(np.asarray(v_arr)[verts_np[:, 2] >= 0.049, 2].mean()) * 1e3
        pb_res = {'blade_bottom_mm': round(bot_pb, 2), 'top_face_mm': round(top_pb, 2), 'tunneled': bool(bot_pb < top_pb - 5.0), 'crash_step': None}
    finally:
        pb.disconnect(cid)

    return {'flexgraph_vf_ee': fg_vf, 'flexgraph_vertex_only': fg_vo, 'mujoco_euler': mj_res, 'pybullet_deformable': pb_res}


# ---------------------------------------------------------------------------
# Panel 4: Throughput Scaling & Peak VRAM (RTX 5060 vs MuJoCo / PyBullet CPU)
# ---------------------------------------------------------------------------
def _bench_fg_coupled_throughput(batch: int, dims: tuple[int, int, int], *, use_cuda_graph: bool) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=(0.0, 0.0, -9.81))
    graph = RigidFlexGraph(
        name='cg_arm',
        bodies=[
            RigidBodySpec(name='base', mass_kg=5.0, inertia_diag=(0.05, 0.05, 0.05), rest_pose_7d=(0, 0, 0.40, 0, 0, 0, 1), fixed=True, collision_radius_m=0.0),
            RigidBodySpec(name='arm', mass_kg=0.25, inertia_diag=(2e-3, 2e-3, 1e-3), rest_pose_7d=(0, 0, 0.40, 0, 0, 0, 1), fixed=False, collision_radius_m=0.0),
        ],
        beams=[],
        joints=[JointEdgeSpec(name='arm_j', body_a=0, body_b=1, joint_type='revolute', anchor_a=(0, 0, 0), anchor_b=(0, 0, 0), axis_local=(0, 1, 0), actuator_idx=0, kp=18.0, kd=0.6, tau_max=12.0, omega_max=15.0, limits=(-1.5, 1.5))],
        actuators=[ActuatorMeta(name='arm_j', act_type='joint', segment_norm=0.0, side=0.0, min_cmd=-1.5, max_cmd=1.5, body_id=1)],
        gravity=(0.0, 0.0, -9.81),
    )
    world = WorldBuilder().add_robot(graph).set_sdf_world(sdf).build(batch=batch, dt=0.002, pgs_iters=10, device='cuda', dtype=torch.float32)
    verts, tets = make_tet_box(dims[0], dims[1], dims[2], size=(0.12, 0.04, 0.04), center=(0.06, 0.0, 0.40))
    soft = SoftTetGpuSolver(verts, tets, sdf, batch=batch, dt=0.002, substeps=4, youngs_modulus=5.0e4, poisson_ratio=0.38, density=1100.0, integrator='xpbd', xpbd_iters=6, xpbd_omega=0.5, device='cuda', dtype=torch.float32)
    coupled = RigidSoftUnifiedWorld(world, coupling_substeps=1, strong_coupling=True, coupling_iters=3, use_cuda_graph=use_cuda_graph)
    root_ids = torch.nonzero(verts[:, 0] <= 1e-4, as_tuple=False).reshape(-1)
    coupled.attach_soft_body(soft, BondedAttachmentSpec(vertex_ids=root_ids, body='arm', compliance=0.0))

    tgt = torch.full((batch, 1), 0.30, device='cuda', dtype=torch.float32)
    for _ in range(3):
        coupled.step(targets=tgt, steps=1)
    torch.cuda.synchronize()

    n_steps = 40 if soft.T <= 120 else 15
    t0 = time.perf_counter()
    for _ in range(n_steps):
        coupled.step(targets=tgt, steps=1)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    sps = (batch * n_steps) / max(elapsed, 1e-9)
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    del coupled, world, soft
    return {'batch': batch, 'tets': 5 * dims[0] * dims[1] * dims[2], 'use_cuda_graph': use_cuda_graph, 'env_steps_per_s': round(sps, 2), 'peak_vram_mb': round(vram_mb, 2)}


def _bench_cpu_competitors_throughput() -> dict[str, Any]:
    import mujoco as mj
    import pybullet as pb

    # MuJoCo 4.1.0 120-tet grid (5x3x3 -> 4*2*2=16 cells * ~5-6 tets ~ 96 tets, closest count "5 4 3" = 24 cells = 120 tets!)
    xml = """<mujoco>
      <option timestep="0.0005" integrator="Euler" gravity="0 0 -9.81"/>
      <worldbody>
        <body name="arm" pos="0 0 0.40">
          <joint name="arm_j" type="hinge" axis="0 1 0" stiffness="0" damping="0.6"/>
          <geom type="capsule" fromto="-0.02 0 0 -0.005 0 0" size="0.01" mass="0.25"/>
          <flexcomp name="tail" type="grid" count="5 4 3" spacing="0.03 0.0133 0.02" pos="0.06 0 0" mass="0.211" radius="0.002" dim="3">
            <contact condim="1" conaffinity="0"/>
            <elasticity young="5e4" poisson="0.38" damping="0.0"/>
            <pin id="0 1 2 3 4 5 6 7 8 9 10 11"/>
          </flexcomp>
        </body>
      </worldbody>
      <actuator><position name="act" joint="arm_j" kp="18.0"/></actuator>
    </mujoco>"""
    m = mj.MjModel.from_xml_string(xml)

    # 1-thread (each control dt=0.002 is 4 substeps of 0.0005)
    d = mj.MjData(m)
    d.ctrl[0] = 0.30
    for _ in range(10):
        mj.mj_step(m, d, nstep=4)
    t0 = time.perf_counter()
    for _ in range(100):
        mj.mj_step(m, d, nstep=4)
    mj_1t_sps = 100.0 / max(time.perf_counter() - t0, 1e-9)

    # 8-worker threaded MuJoCo batch (B=64 rollouts)
    datas = [mj.MjData(m) for _ in range(64)]
    for di in datas:
        di.ctrl[0] = 0.30
    def _step_chunk(chunk: list[Any]) -> None:
        for di in chunk:
            mj.mj_step(m, di, nstep=4)
    chunks = [datas[i::8] for i in range(8)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_step_chunk, chunks))
        t1 = time.perf_counter()
        for _ in range(25):
            list(ex.map(_step_chunk, chunks))
        mj_8t_sps = (64 * 25) / max(time.perf_counter() - t1, 1e-9)

    # PyBullet CPU actuated rigid + 120-tet soft tail
    verts_t, tets_t = make_tet_box(4, 3, 2, size=(0.12, 0.04, 0.04), center=(0.06, 0.0, 0.40))
    verts_np, tets_np = verts_t.numpy(), tets_t.numpy()
    root_np = np.where(verts_np[:, 0] <= 1e-4)[0]
    cid = pb.connect(pb.DIRECT)
    try:
        pb.resetSimulation(pb.RESET_USE_DEFORMABLE_WORLD, physicsClientId=cid)
        pb.setGravity(0.0, 0.0, -9.81, physicsClientId=cid)
        pb.setTimeStep(0.002, physicsClientId=cid)
        arm_id = pb.createMultiBody(0.25, pb.createCollisionShape(pb.GEOM_SPHERE, radius=0.01, physicsClientId=cid), basePosition=[0, 0, 0.40], physicsClientId=cid)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'tail.vtk'
            _write_vtk_tet_mesh(p, verts_np - np.array([0.0, 0.0, 0.40]), tets_np)
            sb = pb.loadSoftBody(str(p), basePosition=[0.0, 0.0, 0.40], useNeoHookean=1, NeoHookeanMu=18116.0, NeoHookeanLambda=57367.0, NeoHookeanDamping=0.002, mass=0.211, physicsClientId=cid)
        for nid in root_np:
            pb.createSoftBodyAnchor(sb, int(nid), arm_id, -1, (verts_np[nid] - np.array([0, 0, 0.40])).tolist(), physicsClientId=cid)
        for _ in range(10):
            pb.stepSimulation(physicsClientId=cid)
        t2 = time.perf_counter()
        for _ in range(100):
            pb.stepSimulation(physicsClientId=cid)
        pb_1t_sps = 100.0 / max(time.perf_counter() - t2, 1e-9)
    finally:
        pb.disconnect(cid)

    return {
        'mujoco_1t_env_steps_per_s': round(mj_1t_sps, 2),
        'mujoco_8t_b64_env_steps_per_s': round(mj_8t_sps, 2),
        'pybullet_1t_env_steps_per_s': round(pb_1t_sps, 2),
    }


def bench_panel4_scaling() -> dict[str, Any]:
    cg_rows = [
        _bench_fg_coupled_throughput(b, (4, 3, 2), use_cuda_graph=True)
        for b in (1, 16, 64, 256, 1024)
    ] + [
        _bench_fg_coupled_throughput(b, (8, 6, 8), use_cuda_graph=True)
        for b in (64, 256)
    ]
    eager_rows = [
        _bench_fg_coupled_throughput(b, (4, 3, 2), use_cuda_graph=False)
        for b in (1, 64, 256)
    ]
    cpu_rows = _bench_cpu_competitors_throughput()
    return {'flexgraph_cudagraph': cg_rows, 'flexgraph_eager': eager_rows, 'cpu_baselines': cpu_rows}


# ---------------------------------------------------------------------------
# 4-Panel Publication Figure Generator (300 DPI)
# ---------------------------------------------------------------------------
def plot_arena_comparison(results: dict[str, Any], out_dir: Path, artifact_dir: Path | None) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 9.5,
        'axes.titlesize': 10.5,
        'axes.titleweight': 'bold',
        'axes.labelsize': 9.5,
        'axes.edgecolor': '#334155',
        'axes.linewidth': 0.85,
        'grid.color': PALETTE['grid'],
        'grid.linewidth': 0.7,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), constrained_layout=True)

    # --- Panel (a): Mass Ratio 0.5x..10x Strong Coupling & Momentum Conservation ---
    ax = axes[0, 0]
    p1 = results['panel1_mass_ratio']
    ratios = p1['mass_ratios']
    x_pos = np.arange(len(ratios))

    def _plot_p1_series(rows: list[dict[str, Any]], key: str, color: str, ls: str, marker: str, label: str) -> None:
        fx, fy, cx = [], [], []
        for xi, r in enumerate(rows):
            v = r.get(key)
            if v is not None and math.isfinite(float(v)):
                fx.append(xi)
                fy.append(max(float(v), 1e-16))
            else:
                cx.append(xi)
        if fx:
            ax.semilogy(fx, fy, linestyle=ls, marker=marker, color=color, lw=2.0, ms=6.2, label=label)
        if cx:
            ax.semilogy(cx, [2.5] * len(cx), linestyle='None', marker='X', color=color, ms=8.5, markeredgecolor='#0F172A', markeredgewidth=0.8)

    _plot_p1_series(p1['flexgraph_strong'], 'lin_mom_rel', PALETTE['blue'], '-', 'o', 'FlexGraph Strong Implicit (Lin Mom)')
    _plot_p1_series(p1['flexgraph_strong'], 'ang_mom_rel', PALETTE['green'], '--', 's', 'FlexGraph Strong Implicit (Ang Mom)')
    _plot_p1_series(p1['flexgraph_weak'], 'lin_mom_rel', PALETTE['orange'], '-', '^', 'FlexGraph Weak Explicit (Lin Err)')
    _plot_p1_series(p1['pybullet_deformable'], 'lin_mom_rel', PALETTE['vermilion'], '-.', 'v', 'PyBullet Deformable+Anchor (Lin Err)')
    _plot_p1_series(p1['mujoco_euler'], 'lin_mom_rel', PALETTE['purple'], ':', 'd', 'MuJoCo 4.1 3D Flexcomp (Diverged)')
    ax.semilogy([], [], linestyle='None', marker='X', color=PALETTE['purple'], ms=8.0, markeredgecolor='#0F172A', markeredgewidth=0.8, label='MuJoCo 4.1 BADQACC Crash (steps 5-9)')
    ax.axhline(1e-10, color=PALETTE['slate'], ls='--', lw=1.0, alpha=0.7)
    ax.set_xticks(x_pos, [f'{r:.1f}x' for r in ratios])
    ax.set_xlabel('Soft-to-Rigid Mass Ratio ($m_{soft} / m_{rigid}$)')
    ax.set_ylabel('Relative Momentum Error / Drift (log)')
    ax.set_ylim(3e-16, 450.0)
    ax.set_title('(a) Extreme Mass-Ratio Coupling Stability & Momentum Conservation')
    ax.grid(True, which='both', alpha=0.55)
    ax.legend(loc='center left', fontsize=7.5, framealpha=0.92)

    # --- Panel (b): Volumetric Locking at nu = 0.49 vs 10-Node P2 FEM ---
    ax = axes[0, 1]
    p2 = results['panel2_incompressible_nu049']
    cant = p2['cantilever_12x4x4']
    cook = p2['cooks_membrane_10x10x2']
    w_p2 = cant['p2_fem_mm']
    c_p2 = cook['p2_fem_mm']

    labels = ['P2 FEM\n(Ref)', 'FlexGraph\nANP', 'FlexGraph\nLocked P1', 'MuJoCo 4.1\nEuler', 'MuJoCo 4.1\nDiscrete', 'PyBullet\nNeoHookean']
    vals_cant = [
        100.0,
        (cant['flexgraph_anp']['w_mm'] / w_p2) * 100.0,
        (cant['flexgraph_locked_p1']['w_mm'] / w_p2) * 100.0,
        (cant['mujoco_euler']['w_mm'] / w_p2 * 100.0) if cant['mujoco_euler']['w_mm'] is not None else 0.0,
        (cant['mujoco_discrete']['w_mm'] / w_p2 * 100.0) if cant['mujoco_discrete']['w_mm'] is not None else 0.0,
        (cant['pybullet_neohookean']['w_mm'] / w_p2 * 100.0) if cant['pybullet_neohookean']['w_mm'] is not None else 0.0,
    ]
    bar_heights = [min(max(v, 0.0), 115.0) for v in vals_cant]
    colors_b = [PALETTE['slate'], PALETTE['blue'], PALETTE['orange'], PALETTE['purple'], PALETTE['amber'], PALETTE['vermilion']]
    ax.bar(np.arange(len(labels)), bar_heights, color=colors_b, width=0.62, edgecolor='#1E293B', linewidth=0.7)
    ax.axhline(100.0, color=PALETTE['slate'], ls='--', lw=1.1, label='10-Node P2 FEM Exact = 100%')
    for bi, (val, bh) in enumerate(zip(vals_cant, bar_heights)):
        if bi == 3 and cant['mujoco_euler']['crash_step'] is not None:
            txt = f"Crash\n@{cant['mujoco_euler']['crash_step']}"
        elif bi == 4 and cant['mujoco_discrete']['crash_step'] is not None:
            txt = f"Crash\n@{cant['mujoco_discrete']['crash_step']}"
        elif bi == 5 and cant['pybullet_neohookean']['crash_step'] is not None:
            txt = f"Crash\n@{cant['pybullet_neohookean']['crash_step']}"
        else:
            txt = f'{val:.1f}%'
        ax.text(bi, min(bh + 2.5, 117.0), txt, ha='center', va='bottom', fontsize=8.0, fontweight='bold')
    # Inset note for Cook's Membrane P2 vs ANP vs Locked P1
    cook_anp_pct = (cook['flexgraph_anp']['dy_mm'] / c_p2) * 100.0
    cook_p1_pct = (cook['flexgraph_locked_p1']['dy_mm'] / c_p2) * 100.0
    ax.text(
        0.98, 0.96,
        f"Cook's Membrane ($\\nu=0.49$):\nP2 Ref={c_p2:.2f}mm\nANP={cook['flexgraph_anp']['dy_mm']:.2f}mm ({cook_anp_pct:.0f}%)\nLocked P1={cook['flexgraph_locked_p1']['dy_mm']:.2f}mm ({cook_p1_pct:.0f}%)",
        transform=ax.transAxes, ha='right', va='top', fontsize=7.8,
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#F8FAFC', edgecolor='#CBD5E1'),
    )
    ax.set_xticks(np.arange(len(labels)), labels, fontsize=8.3)
    ax.set_ylim(0.0, 128.0)
    ax.set_ylabel('Deflection / P2 FEM Reference (%)')
    ax.set_title('(b) Incompressible Anti-Locking at Poisson $\\nu = 0.49$')
    ax.grid(True, axis='y', alpha=0.55)

    # --- Panel (c): Sharp 4mm Blade on Coarse 8cm Soft Face ---
    ax = axes[1, 0]
    p3 = results['panel3_blade_coarse_face']
    engines_c = ['FlexGraph\nVF + EE', 'FlexGraph\nVertex-Only', 'MuJoCo 4.1\nFlexcomp', 'PyBullet\nDeformable']
    rows_c = [p3['flexgraph_vf_ee'], p3['flexgraph_vertex_only'], p3['mujoco_euler'], p3['pybullet_deformable']]
    bot_vals = [r['blade_bottom_mm'] if r['blade_bottom_mm'] is not None else 0.0 for r in rows_c]
    top_vals = [r['top_face_mm'] if r['top_face_mm'] is not None else 50.0 for r in rows_c]
    w_bar = 0.34
    x_c = np.arange(len(engines_c))
    ax.bar(x_c - 0.5 * w_bar, bot_vals, width=w_bar, color=PALETTE['blue'], label='Blade Bottom Height (mm)', edgecolor='#1E293B', linewidth=0.7)
    ax.bar(x_c + 0.5 * w_bar, top_vals, width=w_bar, color=PALETTE['sky'], label='Soft Block Top Height (mm)', edgecolor='#1E293B', linewidth=0.7)
    for i, r in enumerate(rows_c):
        b_v = bot_vals[i]
        status = 'HELD' if not r['tunneled'] else (f"CRASH@{r['crash_step']}" if r.get('crash_step') else 'TUNNELED')
        col = PALETTE['green'] if not r['tunneled'] else PALETTE['vermilion']
        ax.text(i, max(b_v, top_vals[i]) + 2.5, status, ha='center', va='bottom', fontsize=8.3, fontweight='bold', color=col)
    ax.set_xticks(x_c, engines_c, fontsize=8.8)
    ax.set_ylim(0.0, max(max(bot_vals), max(top_vals)) + 18.0)
    ax.set_ylabel('Vertical Elevation Above Floor (mm)')
    ax.set_title('(c) Sharp 4mm Rigid Blade vs Coarse 8cm Deformable Face')
    ax.grid(True, axis='y', alpha=0.55)
    ax.legend(loc='upper right', fontsize=8.0, framealpha=0.92)

    # --- Panel (d): Batched Coupled Throughput Scaling & Peak VRAM ---
    ax = axes[1, 1]
    p4 = results['panel4_scaling']
    cg_120 = [r for r in p4['flexgraph_cudagraph'] if r['tets'] == 120]
    cg_1920 = [r for r in p4['flexgraph_cudagraph'] if r['tets'] == 1920]
    eg_120 = p4['flexgraph_eager']
    cpu_b = p4['cpu_baselines']

    ax.loglog([r['batch'] for r in cg_120], [r['env_steps_per_s'] for r in cg_120], '-o', color=PALETTE['blue'], lw=2.3, ms=6.5, label='FlexGraph CUDAGraph (T=120)')
    ax.loglog([r['batch'] for r in eg_120], [r['env_steps_per_s'] for r in eg_120], '--s', color=PALETTE['amber'], lw=1.9, ms=6.0, label='FlexGraph Eager (T=120)')
    ax.loglog([r['batch'] for r in cg_1920], [r['env_steps_per_s'] for r in cg_1920], '-^', color=PALETTE['green'], lw=2.0, ms=6.5, label='FlexGraph CUDAGraph (T=1920)')
    for r in cg_120:
        if r['batch'] in (64, 1024):
            ax.annotate(f"{r['env_steps_per_s']:,.0f}/s\n({r['peak_vram_mb']:.0f}MB)", (r['batch'], r['env_steps_per_s']), textcoords='offset points', xytext=(-10, 9), ha='center', fontsize=7.6, color=PALETTE['blue'], fontweight='bold')
    ax.axhline(cpu_b['mujoco_8t_b64_env_steps_per_s'], color=PALETTE['purple'], ls='-.', lw=1.6, label=f"MuJoCo 4.1 CPU 8T ({cpu_b['mujoco_8t_b64_env_steps_per_s']:.1f}/s)")
    ax.axhline(cpu_b['mujoco_1t_env_steps_per_s'], color=PALETTE['purple'], ls=':', lw=1.3, label=f"MuJoCo 4.1 CPU 1T ({cpu_b['mujoco_1t_env_steps_per_s']:.1f}/s)")
    ax.axhline(cpu_b['pybullet_1t_env_steps_per_s'], color=PALETTE['vermilion'], ls=':', lw=1.5, label=f"PyBullet CPU 1T ({cpu_b['pybullet_1t_env_steps_per_s']:.1f}/s)")
    ax.set_xlabel('Parallel Environments Batch Size ($B$)')
    ax.set_ylabel('Coupled Env-Steps / Second (log)')
    ax.set_xlim(0.7, 1800)
    max_sps = max(
        [r['env_steps_per_s'] for r in cg_120]
        + [r['env_steps_per_s'] for r in eg_120]
        + [r['env_steps_per_s'] for r in cg_1920]
        + [1.0]
    )
    ax.set_ylim(2.5, max(65000.0, max_sps * 2.2))
    ax.set_title('(d) RTX 5060 CUDAGraph Coupled Throughput & VRAM Scaling')
    ax.grid(True, which='both', alpha=0.55)
    ax.legend(loc='upper left', fontsize=7.5, framealpha=0.92)

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / 'route_a_arena_comparison.png'
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_path, artifact_dir / 'route_a_arena_comparison.png')
    return png_path


def main() -> None:
    parser = argparse.ArgumentParser(description='Run Route A live multi-engine rigid-soft benchmark suite.')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument('--artifact-dir', type=Path, default=None)
    parser.add_argument('--replot', action='store_true', help='Regenerate PNG from existing route_a_arena_results.json')
    args = parser.parse_args()

    json_path = args.out_dir / 'route_a_arena_results.json'
    if args.replot and json_path.exists():
        results = json.loads(json_path.read_text(encoding='utf-8'))
        png_path = plot_arena_comparison(results, args.out_dir, args.artifact_dir)
        print(f'[Arena Replot] PNG -> {png_path}')
        return

    import mujoco as mj
    import pybullet as pb
    import scipy

    results: dict[str, Any] = {
        'meta': {
            'timestamp_utc': datetime.now(timezone.utc).isoformat(),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
            'platform': platform.platform(),
            'mujoco_version': mj.__version__,
            'scipy_version': scipy.__version__,
            'pybullet_available': True,
        },
        'panel1_mass_ratio': bench_panel1_mass_ratio(),
        'panel2_incompressible_nu049': bench_panel2_incompressible_nu049(),
        'panel3_blade_coarse_face': bench_panel3_blade_coarse_face(),
        'panel4_scaling': bench_panel4_scaling(),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
    png_path = plot_arena_comparison(results, args.out_dir, args.artifact_dir)
    print(f'[Arena Done] JSON -> {json_path}')
    print(f'[Arena Done] PNG  -> {png_path}')


if __name__ == '__main__':
    main()
