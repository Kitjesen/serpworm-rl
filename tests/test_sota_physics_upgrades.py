"""Comprehensive GPU physics verification suite covering SOTA Upgrades Waves 1-6."""
from __future__ import annotations

import ctypes
import math
import os
import tempfile

import numpy as np
import pytest
import torch

from flexgraph import (
    BoxShape,
    ComposableSDFWorld,
    FeatherstoneGpuSolver,
    FeatherstoneRefSolver,
    GridHeightFieldSDF,
    HeightFieldSDF,
    MuscleActuatorCfg,
    MuscleActuatorModel,
    SphereShape,
    SphFluidGpuSolver,
    WorldBuilder,
    compile_articulation_tree,
)
from flexgraph.actuators import muscle_dynamics
from flexgraph.assets_zoo.importers import load_industrial_mjcf
from flexgraph.continuum import SoftTetGpuSolver, make_tet_box
from flexgraph.continuum.fluid_sph_gpu import (
    make_fluid_block,
    make_fluid_tank_world,
    sample_box_boundary_particles,
)
from flexgraph.continuum.soft_fem_gpu import _ptr
from flexgraph.featherstone.tree import JOINT_SPHERICAL
from flexgraph.gpu_nvrtc import _SdfCodegen, _load_common_cuh, is_gpu_nvrtc_available
from serpworm.physics.rom_nvrtc import NvrtcModule

pytestmark = pytest.mark.skipif(not is_gpu_nvrtc_available(), reason='CUDA + NVRTC GPU required')


# ---------------------------------------------------------------------------
# Wave 1: MuJoCo solref/solimp, noslip, elliptic cone, MJCF contact exclusions
# ---------------------------------------------------------------------------
def test_wave1_noslip_and_solref_vs_mujoco():
    mujoco = pytest.importorskip('mujoco')

    # 1. Noslip post-PGS reduces stack slip and height error
    hx, hy, hz, dt = 0.15, 0.15, 0.10, 0.005
    n_steps = int(round(2.0 / dt))
    z_errs: dict[int, float] = {}
    for nsl in (0, 10):
        b = WorldBuilder()
        b.set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)]))
        for i in range(10):
            b.add_rigid_object(
                BoxShape((hx, hy, hz)),
                mass=1.0,
                pose=(0.0, 0.0, (2 * i + 1) * hz, 0.0, 0.0, 0.0, 1.0),
                mu=0.8,
            )
        w = b.build(
            batch=1, dt=dt, device='cuda', max_contacts=96, pgs_iters=40, env_mu=0.8,
            split_impulse=True, split_impulse_iters=16, warm_start_factor=0.95, noslip_iters=nsl,
        )
        w.reset()
        w.step(steps=n_steps)
        assert w.check_finite()
        ox = w.obj_x[0].detach().cpu().numpy()
        z_errs[nsl] = abs(float(ox[-1, 2]) - 19 * hz)
        assert float(np.max(np.hypot(ox[:, 0], ox[:, 1]))) < 0.002
        w.close()
    assert z_errs[10] <= z_errs[0] + 1e-4 and z_errs[10] < 0.001

    # 2. solref/solimp compliance vs MuJoCo 4.1.0
    for sr in ((0.005, 1.0), (0.06, 1.0)):
        b = WorldBuilder()
        b.set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)]))
        b.add_rigid_object(SphereShape(0.05), mass=1.0, pose=(0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0), mu=0.5)
        w = b.build(
            batch=1, dt=0.002, device='cuda', pgs_iters=24, split_impulse=False,
            solref=sr, solimp=(0.9, 0.95, 0.001, 0.5, 2.0),
        )
        w.reset()
        w.step(steps=300)
        fg_pen = 0.05 - float(w.obj_x[0, 0, 2].item())
        w.close()

        xml = (
            '<mujoco><option timestep="0.002" gravity="0 0 -9.81"/><worldbody>'
            f'<geom type="plane" size="5 5 0.1" solref="{sr[0]} {sr[1]}" solimp="0.9 0.95 0.001 0.5 2"/>'
            f'<body pos="0 0 0.05"><freejoint/><geom type="sphere" size="0.05" mass="1" '
            f'solref="{sr[0]} {sr[1]}" solimp="0.9 0.95 0.001 0.5 2"/></body>'
            '</worldbody></mujoco>'
        )
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_step(m, d, 300)
        mj_pen = 0.05 - float(d.qpos[2])
        assert abs(fg_pen - mj_pen) < 5e-4


def test_wave1_elliptic_cone_and_mjcf_contact_tags():
    b = WorldBuilder()
    b.set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)]))
    b.add_rigid_object(
        SphereShape(0.05), mass=1.0, pose=(0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0),
        mu=0.5, torsional_mu=0.05,
    )
    w = b.build(batch=1, dt=0.002, device='cuda', condim=4, coupled_elliptic_cone=True, noslip_iters=4)
    w.reset()
    w.step(steps=25)
    assert w.check_finite()
    w.close()

    xml_con = """
<mujoco model="ex_test"><option noslip_iterations="5" cone="elliptic"/>
<worldbody>
  <body name="b0" pos="0 0 0.2"><joint type="hinge" name="j0"/><geom name="g0" type="capsule" fromto="0 0 0 0 0 0.2" size="0.04"/>
    <body name="b1" pos="0 0 0.2"><joint type="hinge" name="j1"/><geom name="g1" type="capsule" fromto="0 0 0 0 0 0.2" size="0.04"/>
      <body name="b2" pos="0 0 0.2"><joint type="hinge" name="j2"/><geom name="g2" type="capsule" fromto="0 0 0 0 0 0.2" size="0.04"/></body>
    </body>
  </body>
</worldbody>
<contact><exclude body1="b0" body2="b2"/><pair geom1="g0" geom2="g1" condim="4" friction="0.9 0.02 0.001"/></contact>
</mujoco>
"""
    bnd = load_industrial_mjcf(xml_con)
    assert bnd.metadata['noslip_iterations'] == 5
    assert bnd.metadata['cone'] == 'elliptic'
    assert ('b0', 'b2') in bnd.metadata['contact_excludes']
    assert len(bnd.metadata['contact_pairs']) == 1


# ---------------------------------------------------------------------------
# Wave 2: True 3-DoF JOINT_SPHERICAL ball joints & cone limits
# ---------------------------------------------------------------------------
def test_wave2_spherical_joint_vs_mujoco_and_conelim():
    mujoco = pytest.importorskip('mujoco')

    mjcf_ball = """
<mujoco model="ball_pendulum">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <body name="link1" pos="0 0 1.5">
      <joint name="ball1" type="ball" pos="0 0 0" damping="0.0"/>
      <inertial pos="0 0 -0.4" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.03" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
    with tempfile.NamedTemporaryFile('w', suffix='.xml', delete=False) as f:
        f.write(mjcf_ball)
        path = f.name
    try:
        m = mujoco.MjModel.from_xml_path(path)
        d = mujoco.MjData(m)
        ang = 0.4
        d.qpos[:] = [math.cos(0.5 * ang), math.sin(0.5 * ang), 0.0, 0.0]
        d.qvel[:] = [0.5, 2.5, 1.2]
        mujoco.mj_forward(m, d)

        bnd = load_industrial_mjcf(path)
        tree = compile_articulation_tree(bnd.graph)
        b1 = tree.body_names.index('link1')
        assert tree.joint_type[b1] == JOINT_SPHERICAL
        assert tree.n_q == 4 and tree.n_v == 3

        world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=-10.0)])
        ref = FeatherstoneRefSolver(tree, world=world, dtype=torch.float64, device='cpu')
        fgs = FeatherstoneGpuSolver(bnd.graph, world=world, batch=2, dt=0.002, dtype=torch.float64, device='cuda')
        wb = WorldBuilder().set_sdf_world(world)
        wb.add_robot(bnd.graph, name='pend')
        ugw = wb.build(batch=2, dt=0.002, device='cuda', dtype=torch.float64)

        q0 = torch.tensor([math.sin(0.5 * ang), 0.0, 0.0, math.cos(0.5 * ang)], dtype=torch.float64)
        qd0 = torch.tensor([0.5, 2.5, 1.2], dtype=torch.float64)
        q_ref, qd_ref = q0.clone(), qd0.clone()
        fgs.q[:, :], fgs.qd[:, :] = q0.to('cuda'), qd0.to('cuda')
        ugw.q[:, :], ugw.qd[:, :] = q0.to('cuda'), qd0.to('cuda')

        for _ in range(250):
            mujoco.mj_step(m, d)
            step_res = ref.step_single(q_ref, qd_ref, torch.zeros(0, dtype=torch.float64), dt=0.002)
            q_ref, qd_ref = step_res[0], step_res[1]
            fgs.step(None, steps=1)
            ugw.step(None, steps=1, dt=0.002)

        fk = ref.fk(q_ref, qd_ref)
        ref_com = (fk['p_w'][b1] + fk['R_w'][b1] @ torch.tensor(tree.com[b1], dtype=torch.float64)).numpy()
        assert float(np.linalg.norm(ref_com - d.xipos[1])) < 5e-3

        q_ref_np = q_ref.numpy()
        for q_gpu in (fgs.q[0].cpu().numpy(), ugw.q[0].cpu().numpy()):
            if np.dot(q_gpu, q_ref_np) < 0:
                q_gpu = -q_gpu
            assert float(np.linalg.norm(q_gpu - q_ref_np)) < 1e-10
        ugw.close()
    finally:
        os.unlink(path)

    # Cone limit + keyframe ball quaternion import
    mjcf_kf = """
<mujoco model="ball_kf">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <body name="link1" pos="0 0 2.0">
      <joint name="ball1" type="ball" pos="0 0 0"/>
      <inertial pos="0 0 -0.35" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.35" size="0.03" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <keyframe><key name="home" qpos="0.9238795 0 0.3826834 0"/></keyframe>
</mujoco>
"""
    bnd_kf = load_industrial_mjcf(mjcf_kf)
    tree_kf = compile_articulation_tree(bnd_kf.graph)
    assert np.linalg.norm(np.array(tree_kf.q_default) - np.array([0.0, 0.3826834, 0.0, 0.9238795])) < 1e-6

    mjcf_conelim = """
<mujoco model="ball_cone">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <body name="link1" pos="0 0 2.0">
      <joint name="ball1" type="ball" pos="0 0 0" limited="true" range="0 0.4" stiffness="15.0" damping="0.5"/>
      <inertial pos="0 0 -0.35" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.35" size="0.03" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
    bnd2 = load_industrial_mjcf(mjcf_conelim)
    world2 = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=-10.0)])
    fgs2 = FeatherstoneGpuSolver(bnd2.graph, world=world2, batch=1, dt=0.002, dtype=torch.float64, device='cuda', pgs_iters=24, erp=0.2, cfm=1e-6)
    fgs2.q[:, :] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64, device='cuda')
    fgs2.qd[:, :] = torch.tensor([10.0, 2.0, 0.0], dtype=torch.float64, device='cuda')
    max_th = 0.0
    for _ in range(300):
        fgs2.step(None, steps=1)
        q1 = fgs2.q[0, :4].cpu().numpy()
        th = 2.0 * math.atan2(np.linalg.norm(q1[:3]), abs(float(q1[3])))
        max_th = max(max_th, th)
    assert 0.35 < max_th < 0.43


# ---------------------------------------------------------------------------
# Wave 3: GridHeightFieldSDF GPU terrains & MJCF <hfield>
# ---------------------------------------------------------------------------
def test_wave3_grid_heightfield_parity_and_mjcf():
    mujoco = pytest.importorskip('mujoco')
    torch.manual_seed(42)
    nx, ny = 15, 13
    xs = torch.linspace(-1.5, 1.5, nx, dtype=torch.float64)
    ys = torch.linspace(-1.0, 2.0, ny, dtype=torch.float64)
    gx, gy = torch.meshgrid(xs, ys, indexing='ij')
    heights = 0.25 * torch.sin(2.1 * gx) * torch.cos(1.7 * gy) + 0.05 * (gx + gy)
    mat_ids = ((torch.arange(nx)[:, None] * 3 + torch.arange(ny)[None, :]) % 5).to(torch.long)

    rng = np.random.default_rng(7)
    pts_np = rng.uniform([-1.8, -1.3, -0.4], [1.8, 2.3, 0.7], size=(1, 128, 3))
    pts_t = torch.tensor(pts_np, dtype=torch.float64, device='cuda')

    for interp in ('bilinear', 'bicubic'):
        ghf = GridHeightFieldSDF(
            heights, (-1.5, 1.5), (-1.0, 2.0), z_offset=0.1,
            interpolation=interp, mat_id=2, mat_ids=mat_ids,
        )
        world = ComposableSDFWorld(primitives=[ghf])
        q_pt = world.query(pts_t)
        cg = _SdfCodegen()
        sdf_code, sdf_vals = cg.emit(world)
        src = (
            '#define FG_USE_FP64 1\n' + _load_common_cuh() + '\n' + sdf_code + """
extern "C" __global__ void eval_ghf_test(
    int M, const double* pts, const double* sb, double* out_phi, double* out_n, int* out_mat
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    SdfHit h = sdf_world_query(pts[i*3+0], pts[i*3+1], pts[i*3+2], sb);
    out_phi[i] = h.phi;
    out_n[i*3+0] = h.normal[0]; out_n[i*3+1] = h.normal[1]; out_n[i*3+2] = h.normal[2];
    out_mat[i] = h.mat_id;
}
"""
        )
        mod = NvrtcModule(src, f'test_sota_ghf_{interp}')
        sb = torch.tensor(sdf_vals, dtype=torch.float64, device='cuda')
        M = pts_t.shape[1]
        out_phi = torch.empty((M,), dtype=torch.float64, device='cuda')
        out_n = torch.empty((M, 3), dtype=torch.float64, device='cuda')
        out_mat = torch.empty((M,), dtype=torch.int32, device='cuda')
        mod.launch(
            'eval_ghf_test', ((M + 63) // 64, 1, 1), (64, 1, 1),
            [ctypes.c_int(M), _ptr(pts_t), _ptr(sb), _ptr(out_phi), _ptr(out_n), _ptr(out_mat)],
        )
        assert float((out_phi - q_pt.phi[0]).abs().max().item()) < 1e-12
        assert float((out_n - q_pt.normal[0]).abs().max().item()) < 1e-11
        assert int((out_mat.long() - q_pt.mat_id[0]).abs().max().item()) == 0

    # Procedural terrain factories + roll test
    for prim in (
        GridHeightFieldSDF.from_stairs(32, 16, (-1.0, 2.0), (-1.0, 1.0), step_width=0.35, step_height=0.05),
        GridHeightFieldSDF.from_rough_perlin(32, 32, (-1.5, 1.5), (-1.5, 1.5), amplitude=0.06, seed=3),
        GridHeightFieldSDF.from_stepping_stones(32, 32, (-1.0, 2.0), (-1.0, 2.0), stone_size=0.30, gap_width=0.08, pit_depth=0.2),
    ):
        wb = WorldBuilder().set_sdf_world(ComposableSDFWorld(primitives=[prim]))
        wb.add_rigid_object(SphereShape(0.06), mass=1.0, pose=(0.0, 0.0, 0.35, 0.0, 0.0, 0.0, 1.0), linear_velocity=(0.5, 0.0, 0.0))
        sim = wb.build(batch=2, dt=0.004, dtype=torch.float64)
        sim.step(steps=80)
        assert sim.check_finite()
        sim.close()

    # MJCF <hfield> rest height parity with MuJoCo 4.1.0
    nr, nc = 5, 5
    arr = np.where((np.arange(nr)[:, None] >= 1) & (np.arange(nr)[:, None] <= 3) & (np.arange(nc)[None, :] >= 1) & (np.arange(nc)[None, :] <= 3), 0.4, 1.0)
    elev = ' '.join(f'{v:.6f}' for v in arr.reshape(-1))
    xml = f"""
<mujoco model="hf_sota">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="Euler"/>
  <asset><hfield name="bowl" nrow="{nr}" ncol="{nc}" size="1.0 1.0 0.5 0.1" elevation="{elev}"/></asset>
  <worldbody>
    <geom type="hfield" hfield="bowl" pos="0 0 0" friction="0.8 0.005 0.0001"/>
    <body name="ball" pos="0 0 0.6"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia="0.002 0.002 0.002"/>
      <geom type="sphere" size="0.08" friction="0.8 0.005 0.0001"/></body>
  </worldbody>
</mujoco>
"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_step(m, d, 400)
    bnd = load_industrial_mjcf(xml)
    assert len(bnd.hfields) == 1
    wb = WorldBuilder().set_sdf_world(bnd.make_sdf_world())
    wb.add_rigid_object(SphereShape(0.08), mass=1.0, pose=(0.0, 0.0, 0.6, 0.0, 0.0, 0.0, 1.0), mu=0.8)
    sim = wb.build(batch=1, dt=0.002, dtype=torch.float64, erp=0.25, cfm=1e-6)
    sim.step(steps=400)
    assert abs(float(sim.obj_x[0, 0, 2].item()) - float(d.qpos[2])) < 2e-3
    sim.close()


# ---------------------------------------------------------------------------
# Wave 4: Vertex Block Descent (VBD) implicit SoftTetGpuSolver
# ---------------------------------------------------------------------------
def test_wave4_vbd_energy_drop_elasticity_and_friction():
    verts, tets = make_tet_box(3, 3, 3, (0.12, 0.12, 0.12), center=(0.0, 0.0, 0.055))
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])

    # 1. Monotone variational energy descent
    sol_e = SoftTetGpuSolver(
        verts, tets, world=world, batch=2, dt=0.005, substeps=1,
        youngs_modulus=5e6, poisson_ratio=0.45, density=1200.0,
        rayleigh_alpha=0.0, kelvin_beta=0.0, sdf_k=2e5, sdf_c=0.0, sdf_mu=0.0,
        integrator='vbd', vbd_iters=1, dtype=torch.float64,
    )
    cs_f = sol_e._c_scalar
    sol_e.v[:, :, 2] = -1.5
    sol_e._x_prev.copy_(sol_e.x)
    sol_e._mod.launch(
        'soft_tet_vbd_predict_kernel', ((sol_e.batch * sol_e.V + 255) // 256, 1, 1), (256, 1, 1),
        [ctypes.c_int(2), ctypes.c_int(sol_e.V), cs_f(0.005), cs_f(0.0), cs_f(0.0), cs_f(-9.81),
         cs_f(0.0), cs_f(40.0), ctypes.c_int(0), ctypes.c_int(0),
         _ptr(sol_e.vertex_mass), _ptr(None), _ptr(None), _ptr(None),
         _ptr(sol_e._x_prev), _ptr(sol_e._x_tilde), _ptr(None), _ptr(sol_e.x), _ptr(sol_e.v)],
    )
    sol_e.x[:, :, 2] *= 1.06
    energies = [float(sol_e.compute_vbd_energy(0.005)[0].item())]
    for _ in range(10):
        for cs_idx, cc in sol_e._v_color_ranges:
            sol_e._mod.launch(
                'soft_tet_vbd_color_kernel', ((2 * cc + 255) // 256, 1, 1), (256, 1, 1),
                [ctypes.c_int(2), ctypes.c_int(sol_e.V), ctypes.c_int(cs_idx), ctypes.c_int(cc),
                 cs_f(sol_e.mu), cs_f(sol_e.lam_snh), cs_f(sol_e.alpha_snh), cs_f(0.0), cs_f(0.005),
                 cs_f(sol_e.sdf_k), cs_f(0.0), cs_f(0.0), cs_f(sol_e.vertex_radius), ctypes.c_int(0),
                 _ptr(sol_e._v_color_ids), _ptr(sol_e._v2t_ptr), _ptr(sol_e._v2t_tet), _ptr(sol_e._v2t_loc),
                 _ptr(sol_e.tets), _ptr(sol_e._Bm), _ptr(sol_e.rest_volumes),
                 _ptr(sol_e.vertex_mass), _ptr(None), _ptr(sol_e._sdf_buf),
                 _ptr(sol_e._x_prev), _ptr(sol_e._x_tilde), _ptr(sol_e.x)],
            )
        energies.append(float(sol_e.compute_vbd_energy(0.005)[0].item()))
    assert max(energies[i + 1] - energies[i] for i in range(len(energies) - 1)) <= 1e-10
    assert energies[-1] < energies[0]

    # 2. Stiff elastomer drop with and without Chebyshev acceleration
    for rho_c in (0.0, 0.85):
        sol_drop = SoftTetGpuSolver(
            verts, tets, world=world, batch=4, dt=0.005, substeps=1,
            youngs_modulus=5e6, poisson_ratio=0.45, density=1200.0,
            sdf_k=2e5, sdf_c=80.0, sdf_mu=0.6,
            integrator='vbd', vbd_iters=12, vbd_chebyshev_rho=rho_c, dtype=torch.float32,
        )
        for _ in range(80):
            sol_drop.step()
        assert sol_drop.check_finite()
        assert float(sol_drop.min_det_f().amin().item()) > 0.7
        assert -0.02 < float(sol_drop.x[..., 2].amin().item()) < 0.20

    # 3. Uniaxial tension analytical check
    L, W, E = 0.20, 0.10, 2.0e5
    vt, tt = make_tet_box(2, 2, 4, (W, W, L), center=(0.0, 0.0, 0.5 * L))
    sol_u = SoftTetGpuSolver(
        vt, tt, world=ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=-10.0)]),
        batch=1, dt=0.005, substeps=1, youngs_modulus=E, poisson_ratio=0.30,
        gravity=(0.0, 0.0, 0.0), rayleigh_alpha=5.0, kelvin_beta=0.005,
        integrator='vbd', vbd_iters=20, dtype=torch.float64,
    )
    sol_u.set_pins(vt[:, 2] < 1e-6)
    top = vt[:, 2] > (L - 1e-6)
    w = (torch.where(vt[top, 0].abs() > 0.45 * W, 0.5, 1.0) * torch.where(vt[top, 1].abs() > 0.45 * W, 0.5, 1.0))
    w = w / w.sum()
    ext = torch.zeros((1, sol_u.V, 3), device='cuda', dtype=torch.float64)
    ext[0, top, 2] = (0.02 * E * W * W * w).to(device='cuda', dtype=torch.float64)
    for _ in range(120):
        sol_u.step(ext_forces=ext)
    strain = (float(sol_u.x[0, top, 2].mean().item()) - L) / L
    assert abs(strain - 0.02) / 0.02 < 0.05

    # 4. Inclined-plane Coulomb friction stick vs slip
    vf, tf = make_tet_box(2, 2, 2, (0.08, 0.08, 0.08), center=(0.0, 0.0, 0.04))
    theta = math.radians(15.0)
    c_t, s_t = math.cos(theta), math.sin(theta)
    R_tilt = torch.tensor([[c_t, 0.0, -s_t], [0.0, 1.0, 0.0], [s_t, 0.0, c_t]], dtype=vf.dtype)
    vf_t = (vf @ R_tilt.T) + 0.001 * torch.tensor([-s_t, 0.0, c_t], dtype=vf.dtype)
    w_s = ComposableSDFWorld(primitives=[HeightFieldSDF(slope_x=math.tan(theta), z_offset_m=0.0)])
    sol_stick = SoftTetGpuSolver(vf_t, tf, world=w_s, batch=1, dt=0.004, substeps=1, youngs_modulus=5e5, poisson_ratio=0.35, sdf_k=4e4, sdf_c=20.0, sdf_mu=0.6, integrator='vbd', vbd_iters=12, dtype=torch.float64)
    sol_slip = SoftTetGpuSolver(vf_t, tf, world=w_s, batch=1, dt=0.004, substeps=1, youngs_modulus=5e5, poisson_ratio=0.35, sdf_k=4e4, sdf_c=20.0, sdf_mu=0.05, integrator='vbd', vbd_iters=12, dtype=torch.float64)
    x0 = float(sol_stick.x[0, :, 0].mean().item())
    for _ in range(150):
        sol_stick.step()
        sol_slip.step()
    assert abs(float(sol_stick.x[0, :, 0].mean().item()) - x0) < 0.005
    assert (float(sol_slip.x[0, :, 0].mean().item()) - x0) < -0.15


# ---------------------------------------------------------------------------
# Wave 5: DFSPH incompressible fluid + two-way buoyancy + vorticity confinement
# ---------------------------------------------------------------------------
def test_wave5_dfsph_dam_buoyancy_and_vorticity():
    sp = 0.025
    # 1. Large-dt dam break at substeps=1
    world = make_fluid_tank_world((0.0, 0.50), (0.0, 0.20), z_min=0.0)
    pts = make_fluid_block((0.0, 0.16), (0.0, 0.20), (0.0, 0.20), sp, dtype=torch.float32)
    sol = SphFluidGpuSolver(pts, world, batch=2, spacing=sp, dt=0.002, solver='dfsph', dfsph_dens_iters=8, dfsph_div_iters=4)
    assert sol.substeps == 1
    x0_max = float(sol.x[0, :, 0].max().item())
    for _ in range(120):
        sol.step()
    assert sol.check_finite()
    assert float(sol.x[0, :, 0].max().item()) > x0_max + 0.15
    interior = sol.rho[0][sol.rho[0] >= 850.0]
    assert abs(float(interior.mean().item()) - 1000.0) / 1000.0 < 0.03

    # 2. Floating buoyant box (500 kg/m^3) & hydrostatic pressure
    Lx, Ly, H_w, h = 0.30, 0.30, 0.20, 0.05
    w_t = make_fluid_tank_world((0.0, Lx), (0.0, Ly), z_min=0.0)
    pts_t = make_fluid_block((0.0, Lx), (0.0, Ly), (0.0, H_w), sp, dtype=torch.float32)
    c_box = torch.tensor([0.5 * Lx, 0.5 * Ly, H_w + 0.01], dtype=torch.float32)
    keep = ~((pts_t[:, 0] > c_box[0] - h - 0.5 * sp) & (pts_t[:, 0] < c_box[0] + h + 0.5 * sp) &
             (pts_t[:, 1] > c_box[1] - h - 0.5 * sp) & (pts_t[:, 1] < c_box[1] + h + 0.5 * sp) &
             (pts_t[:, 2] > c_box[2] - h - 0.5 * sp))
    cloud = sample_box_boundary_particles((h, h, h), sp, body_idx=0, dtype=torch.float32)
    sol_b = SphFluidGpuSolver(pts_t[keep], w_t, batch=1, spacing=sp, dt=0.002, solver='dfsph', dfsph_dens_iters=10, dfsph_div_iters=4, rigid_cloud=cloud)
    m_b = 500.0 * (2 * h) ** 3
    I_inv = 1.0 / ((m_b / 12.0) * (8 * h * h))
    bx = c_box[None, None, :].cuda().clone()
    bq = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device='cuda', dtype=torch.float32)
    bv = torch.zeros((1, 1, 6), device='cuda', dtype=torch.float32)
    bm = torch.tensor([[m_b]], device='cuda', dtype=torch.float32)
    bi = torch.full((1, 1, 3), I_inv, device='cuda', dtype=torch.float32)
    for _ in range(250):
        sol_b.step(body_x=bx, body_q=bq, body_v=bv, body_mass=bm, body_inv_inertia=bi, integrate_bodies=True, body_lin_damp=1.5, body_ang_damp=2.0)
    assert sol_b.check_finite()
    assert 0.10 < float(bx[0, 0, 2].item()) < 0.26

    # 3. Vorticity confinement boosts swirl angular momentum / kinetic energy
    w_v = make_fluid_tank_world((-0.15, 0.15), (-0.15, 0.15), z_min=0.0)
    pts_v = make_fluid_block((-0.12, 0.12), (-0.12, 0.12), (0.02, 0.14), sp, dtype=torch.float32)
    stats = {}
    for ve in (0.0, 0.15):
        sv = SphFluidGpuSolver(pts_v, w_v, batch=1, spacing=sp, dt=0.002, solver='dfsph', dfsph_dens_iters=6, dfsph_div_iters=3, nu_visc=5e-4, vorticity_eps=ve)
        r = sv.x[0]
        rad = torch.sqrt(r[:, 0] ** 2 + r[:, 1] ** 2).clamp_min(1e-4)
        vt = 0.8 * torch.tanh(rad / 0.04)
        sv.v[0, :, 0] = -vt * (r[:, 1] / rad)
        sv.v[0, :, 1] = vt * (r[:, 0] / rad)
        for _ in range(80):
            sv.step()
        assert sv.check_finite()
        stats[ve] = float(0.5 * (sv.v ** 2).sum(dim=-1).mean().item())
    assert stats[0.15] > stats[0.0]


# ---------------------------------------------------------------------------
# Wave 6: Hill-type Muscle Actuators parity vs MuJoCo 4.1.0 & MJCF import
# ---------------------------------------------------------------------------
def test_wave6_hill_muscle_vs_mujoco_and_mjcf_import():
    mujoco = pytest.importorskip('mujoco')

    prm = np.array([0.75, 1.05, 100.0, 200.0, 0.5, 1.6, 1.5, 1.3, 1.2], dtype=np.float64)
    lr = np.array([-1.0, 1.0], dtype=np.float64)
    cfg = MuscleActuatorCfg(
        range_min=0.75, range_max=1.05, force=100.0, scale=200.0,
        lmin=0.5, lmax=1.6, vmax=1.5, fpmax=1.3, fvmax=1.2,
        tau_act=0.01, tau_deact=0.04, tau_smooth=0.0, lengthrange=(-1.0, 1.0), acc0=1.0,
    )
    model = MuscleActuatorModel(cfg, n_muscles=1, batch=1, device='cuda', dtype=torch.float64)
    for L_val in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
        for V_val in (-2.0, -0.5, 0.0, 0.5, 1.5):
            g, b, _, _, _, _, _ = model.compute_gain_bias(
                torch.tensor([[L_val]], device='cuda', dtype=torch.float64),
                torch.tensor([[V_val]], device='cuda', dtype=torch.float64),
            )
            mj_g = mujoco.mju_muscleGain(L_val, V_val, lr, 1.0, prm)
            mj_b = mujoco.mju_muscleBias(L_val, lr, 1.0, prm)
            assert abs(float(g.item()) - mj_g) < 1e-12
            assert abs(float(b.item()) - mj_b) < 1e-12

    for ts in (0.0, 0.1):
        dynprm = np.array([0.01, 0.04, ts], dtype=np.float64)
        for u_val, a_val in ((1.0, 0.2), (0.2, 0.8), (0.52, 0.50), (0.0, 0.0)):
            da_fg = float(
                muscle_dynamics(
                    torch.tensor(u_val, dtype=torch.float64),
                    torch.tensor(a_val, dtype=torch.float64),
                    torch.tensor(0.01, dtype=torch.float64),
                    torch.tensor(0.04, dtype=torch.float64),
                    torch.tensor(ts, dtype=torch.float64),
                ).item()
            )
            da_mj = mujoco.mju_muscleDynamics(u_val, a_val, dynprm)
            assert abs(da_fg - da_mj) < 1e-12

    # MJCF <actuator><muscle> parsing + closed-loop pendulum actuation
    mjcf_mus = """
<mujoco model="muscle_pend">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="arm" pos="0 0 1.0">
      <joint name="j0" type="hinge" axis="0 1 0" range="-1.0 1.0"/>
      <inertial pos="0 0 -0.25" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.03"/>
    </body>
  </worldbody>
  <actuator>
    <muscle name="flexor" joint="j0" force="60" timeconst="0.01 0.04 0.05" lengthrange="-1.0 1.0" gear="1.0"/>
  </actuator>
</mujoco>
"""
    bnd = load_industrial_mjcf(mjcf_mus)
    assert bnd.metadata['n_muscles'] == 1
    assert bnd.graph.metadata['muscles'][0]['name'] == 'flexor'
    m_bank = MuscleActuatorModel.from_mjcf_meta(bnd.metadata['muscles'], batch=2, device='cuda', dtype=torch.float64)

    wb = WorldBuilder().set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=-5.0)]))
    wb.add_robot(bnd.graph, name='arm')
    sim = wb.build(batch=2, dt=0.002, device='cuda', dtype=torch.float64)
    q0 = sim.q.clone()
    # Apply muscle activation -> produces active restoring torque differing from passive drop
    for _ in range(100):
        tau, info = m_bank.step(sim.q, sim.qd, torch.tensor([[0.9], [0.0]], device='cuda', dtype=torch.float64), 0.002)
        sim.step(tau, steps=1, dt=0.002)
    assert float((sim.q[0, 0] - q0[0, 0]).abs().item()) > 1e-2
    assert abs(float(sim.q[0, 0].item()) - float(sim.q[1, 0].item())) > 1e-2
    assert float(info['act'][0, 0].item()) > 0.8 and float(info['act'][1, 0].item()) == 0.0
    sim.close()
