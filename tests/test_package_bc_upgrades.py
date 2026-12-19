"""Regression tests for Package B (rendering & kinematics) and Package C (CoT & RL alignment)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'scripts'))

from flexgraph.engine.integrated_head_v2 import (
    V2_MESH_DIR,
    _WorkTracker,
    _init_core_for_policy,
    _init_v2_rig,
    _load_v2_assets,
    _make_v2_hardware,
)
from flexgraph.engine.terramechanics import _compute_clean_sand_hf
from flexgraph.engine.v2_rl_terrain_env import V2MultiTerrainRLEnv
from flexgraph.render.mesh_textures import TextureAtlas, make_outdoor_daylight_hdri
from flexgraph.render.pbr_camera_gpu import PbrCameraCfg, look_at_pose
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from serpworm.physics.gpu_core import GPUCore


def test_compute_clean_sand_hf_rejects_flying_and_apex_grains() -> None:
    """Single +25 mm flying (vz=0.5) and apex (vz=0.0) grains must not spike heightfield."""
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    xs = torch.linspace(-0.08, 0.08, 17, device=dev, dtype=torch.float32)
    ys = torch.linspace(-0.08, 0.08, 17, device=dev, dtype=torch.float32)
    gx, gy = torch.meshgrid(xs, ys, indexing='ij')
    gz = torch.zeros_like(gx)
    pts = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)
    vel = torch.zeros_like(pts)
    # Add ballistic flying grain and zero-velocity jump-apex grain
    extra_x = torch.tensor([[0.0, 0.0, 0.025], [0.05, -0.02, 0.025]], device=dev, dtype=torch.float32)
    extra_v = torch.tensor([[0.0, 0.0, 0.50], [0.0, 0.0, 0.0]], device=dev, dtype=torch.float32)
    mock_mpm = SimpleNamespace(
        batch=1,
        device=dev,
        dtype=torch.float32,
        dx=0.0125,
        x=torch.cat((pts, extra_x), dim=0)[None],
        v=torch.cat((vel, extra_v), dim=0)[None],
    )
    hf, _, _, _ = _compute_clean_sand_hf(
        mock_mpm, nx=17, ny=17, x_range=(-0.085, 0.085), y_range=(-0.085, 0.085),
        z_floor=-0.05, z_max_surface=0.04, fill_empty=True, smooth_passes=1,
    )
    max_abs_mm = float(hf.abs().max().item() * 1000.0)
    assert max_abs_mm < 3.0, f'Heightfield spike leaked: max_abs={max_abs_mm:.2f} mm'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA + OpenGL required')
def test_gl_pbr_camera_mipmaps_ibl_msaa_ao_and_nv12_guard() -> None:
    """Verify mipmap level 4 on _tex_ar/_tex_nm, NV12 width%4 guard, ao_samples=4 & finite render."""
    from OpenGL import GL
    from flexgraph.render.gl_pbr_camera import GlPbrCamera
    from flexgraph.render.mesh_textures import make_matte_rubber_texture

    atlas = TextureAtlas(textures=[make_matte_rubber_texture(size=1024)], tex_size=1024)
    hdri = make_outdoor_daylight_hdri(width=128, height=64, intensity=1.1)
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0, mat_id=0)])

    # width=854 (854 % 4 == 2): NV12 must disable cleanly and fall back to RGB without crashing
    cfg_odd = PbrCameraCfg(width=854, height=480, shadows=True, ao_samples=4, shadow_samples=4)
    cam = GlPbrCamera(cfg_odd, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device='cuda', msaa_samples=4)
    try:
        assert cam._nv12_capable is False
        cam._ctx.make_current()
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, cam._tex_ar)
        ar_max_lvl = int(GL.glGetTexParameteriv(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MAX_LEVEL))
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, cam._tex_nm)
        nm_max_lvl = int(GL.glGetTexParameteriv(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MAX_LEVEL))
        assert ar_max_lvl == 4, f'Expected _tex_ar max_level=4, got {ar_max_lvl}'
        assert nm_max_lvl == 4, f'Expected _tex_nm max_level=4, got {nm_max_lvl}'
        assert cam._u_sh_inst is not None
        assert 'u_shadow_world_texel' in cam._u_ter

        cp = look_at_pose((0.8, -0.8, 0.5), (0.0, 0.0, 0.0), device='cuda').reshape(1, 7)
        res = cam.render(None, cp, readback='nv12')
        assert torch.isfinite(res.rgb).all()
        assert res.rgb.shape == (1, 480, 854, 3)
    finally:
        cam.close()


def test_v2_dual_horns_track_ubracket_and_wheels_roll_ratchet() -> None:
    """Verify dual yaw horns ride odd U-brackets rigidly and wheels roll one-way around local +Z."""
    import record_4terrain_interaction as rec

    manifest = json.loads(rec.V2_MANIFEST_PATH.read_text(encoding='utf-8'))
    atlas = TextureAtlas(
        textures=[rec.make_anodized_black_plate_texture(size=256), rec.make_matte_rubber_texture(size=256)],
        tex_size=256,
    )
    _, mesh_vis = rec.build_integrated_head_v2_visuals(rec.V2_MANIFEST_PATH, atlas, animate_horns=True)

    horn_bodies = [mv.owner_id for mv in mesh_vis if mv.mesh.name == 'horn_dual_25t']
    assert sorted(horn_bodies) == [1, 1, 3, 3, 5, 5, 7, 7, 9, 9], f'Bad horn owners: {horn_bodies}'

    wheel_bodies = [mv.owner_id for mv in mesh_vis if mv.mesh.name == 'wheel']
    assert sorted(wheel_bodies) == list(range(36, 48)), f'Bad wheel owners: {wheel_bodies}'
    hub_wheel_overlap = [mv.owner_id for mv in mesh_vis if mv.mesh.name == 'wheel' and 12 <= mv.owner_id < 24]
    assert hub_wheel_overlap == []

    # Check exact rest-pose parity with original plate_even_parts placement (< 1e-6 m)
    inter_gap = float(manifest['inter_gap_m'])
    orig_horns = [it for it in manifest['plate_even_parts'] if it['stl'] == 'horn_dual_25t.stl']
    odd1_horns = [mv for mv in mesh_vis if mv.owner_id == 1 and mv.mesh.name == 'horn_dual_25t']
    for o_it, mv in zip(orig_horns, odd1_horns):
        p_orig_in_odd = np.array(o_it['pos'], dtype=np.float64) - np.array([inter_gap, 0.0, 0.0])
        assert np.linalg.norm(np.array(mv.local_pos) - p_orig_in_odd) < 1e-6

    # Verify rigid tracking at 35 deg yaw on plate 1
    ub_mv = next(mv for mv in mesh_vis if mv.owner_id == 1 and mv.mesh.name == 'u_bracket_dual')
    d_rest = np.linalg.norm(np.array(odd1_horns[0].local_pos) - np.array(ub_mv.local_pos))
    yaw = math.radians(35.0)
    c_y, s_y = math.cos(yaw), math.sin(yaw)
    R_y = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]])
    d_rot = np.linalg.norm(R_y @ np.array(odd1_horns[0].local_pos) - R_y @ np.array(ub_mv.local_pos))
    assert abs(d_rot - d_rest) < 1e-12

    # Verify one-way ratchet wheel spin: forward (-X) spins negative local +Z, backward (+X) locks at 0
    wheel_r = float(manifest['wheel_radius_m'])
    step_dx = 2.0 * wheel_r
    wp = np.zeros((3, 12, 7), dtype=np.float32)
    wp[..., 6] = 1.0  # identity quat [0, 0, 0, 1]
    wp[1, :, 0] = -step_dx  # forward
    wp[2, :, 0] = 0.0       # backward (+step_dx)

    data = {
        'robot_model': np.asarray('integrated_head_v2'),
        'num_plates': np.int32(12),
        'q_tendon': np.full((3, 12), 90.0, dtype=np.float32),
        'wheel_poses': wp,
    }
    dummy_sn = np.arange(48 * 9, dtype=np.int64).reshape(48, 9)
    rsetup = rec._make_robot_visuals_and_deform_setup(
        'integrated_head_v2', data, np.zeros((12, 2, 3)), dummy_sn,
        np.zeros((48, 2, 3)), np.zeros((12, 3)), np.zeros((12, 3)), atlas,
    )
    bt0 = torch.zeros((1, rsetup['n_bodies'], 7), dtype=torch.float32)
    bt1 = torch.zeros((1, rsetup['n_bodies'], 7), dtype=torch.float32)
    bt2 = torch.zeros((1, rsetup['n_bodies'], 7), dtype=torch.float32)
    xr = np.zeros((12, 7), dtype=np.float32); xr[:, 6] = 1.0
    rsetup['fill_body_t'](bt0, xr, 0)
    rsetup['fill_body_t'](bt1, xr, 1)
    rsetup['fill_body_t'](bt2, xr, 2)

    q0 = bt0[0, 36, 3:7].numpy().astype(np.float64)
    q1 = bt1[0, 36, 3:7].numpy().astype(np.float64)
    q2 = bt2[0, 36, 3:7].numpy().astype(np.float64)
    # Relative rotation angle from frame 0 -> frame 1 must be 2.0 rad (signed -2.0 around local +Z)
    q0c = np.array([-q0[0], -q0[1], -q0[2], q0[3]])
    dq01 = rec._quat_mul_xyzw(q0c, q1)
    if dq01[3] < 0:
        dq01 = -dq01
    ang01 = 2.0 * math.atan2(float(dq01[2]), float(dq01[3]))
    assert abs(ang01 - (-2.0)) < 1e-3, f'Expected -2.0 rad forward wheel spin, got {ang01:.4f}'
    # Backing up must leave wheel orientation locked identically to frame 1
    assert np.linalg.norm(q2 - q1) < 1e-5, f'Ratchet wheel rotated backward: dq={np.linalg.norm(q2 - q1):.3e}'


def test_work_tracker_sum_tendons_and_actual_yaw() -> None:
    """Verify _WorkTracker sums both parallel tendons (2x mean) and uses actual q_yaw."""
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    manifest, _ = _load_v2_assets()
    hw = _make_v2_hardware(manifest)
    core = GPUCore(6, 1, dt=0.001, device=dev, plate_solver='segment_lu', inputs_dir=V2_MESH_DIR, hardware=hw, elements_per_strip=8)
    wt = _WorkTracker(core)
    wt.reset(core)

    # Hold core.yaw == 0 while rotating plate 2 by +0.05 rad yaw relative to plate 1
    core.yaw.zero_()
    core.servo.add_(0.1)
    core.tension.fill_(10.0)  # 2 parallel tendons x 10 N = 20 N per actuator
    core.last_yaw_torque.fill_(1.0)
    ang = 0.05
    qz = torch.tensor([0.0, 0.0, math.sin(0.5 * ang), math.cos(0.5 * ang)], device=dev, dtype=core.dtype)
    core.x[0, 2, 3:7] = qz

    wt.accumulate(core, 0.002, True)
    horn_r = float(hw.tendon_horn_radius_m)
    guide_d = float(hw.tendon_guide_dist_m)
    dtu_chord = math.sqrt(guide_d * guide_d + horn_r * horn_r - 2.0 * guide_d * horn_r * math.cos(0.1)) - (guide_d - horn_r)
    expected_ten_j = 12.0 * 20.0 * dtu_chord
    assert expected_ten_j == pytest.approx(0.09634211018547126, rel=1e-9)
    assert wt.work_tendon_j == pytest.approx(expected_ten_j, rel=1e-6)
    # Pair 0 is (plate 1, plate 2), so only joint 0 deflects by +0.05 rad
    assert wt.work_yaw_j == pytest.approx(0.05, rel=1e-5)


def test_v2_rl_env_cpu_cuda_14_contacts_and_policy_presettle() -> None:
    """Verify CPU/CUDA init, exact 14 ground mounts, caster radius/clutch exemption, and 90 deg pre-settle."""
    manifest, _ = _load_v2_assets()
    wr = float(manifest.get('wheel_radius_m', 0.0115))
    caster_r = float(manifest.get('front_caster_radius_m', 0.0079375))
    z_exp = float(manifest['wheel_bot_z_rel_plate_m']) + wr
    bot_front = float(manifest['front_caster_bot_z_rel_plate_m'])
    zf_exp = bot_front + caster_r
    assert math.isclose(zf_exp, -0.0706075, abs_tol=1e-6)
    assert math.isclose(zf_exp - caster_r, bot_front, abs_tol=1e-9)

    env_cpu = V2MultiTerrainRLEnv(n=2, device='cpu', domain_rand=False, noise=False, seed=3)
    m = env_cpu.core.mounts.cpu().numpy()
    for p in (0, 2, 4, 6, 8, 10):
        assert abs(float(m[p, 0, 2]) - z_exp) < 1e-6
        assert abs(float(m[p, 1, 2]) - z_exp) < 1e-6
    for p in (1, 3, 5, 7, 9):
        assert abs(float(m[p, 0, 2]) - 0.50) < 1e-6
        assert abs(float(m[p, 1, 2]) - 0.50) < 1e-6
    assert abs(float(m[11, 0, 2]) - zf_exp) < 1e-6
    assert abs(float(m[11, 1, 2]) - zf_exp) < 1e-6
    assert abs((float(m[11, 0, 2]) - caster_r) - (-0.078545)) < 1e-6

    # Verify plate-11 caster clutch exemption & free bidirectional spin (airborne reverse wheel test)
    assert bool(env_cpu.core.caster_plate_mask[11].item()) is True
    assert not bool(env_cpu.core.caster_plate_mask[:11].any().item())
    assert abs(float(env_cpu.core.plate_wheel_radii[11].item()) - caster_r) < 1e-9
    env_cpu.core.ground_contact = False
    env_cpu.core.spin.fill_(-5.0)
    env_cpu.core.ratchet_play.zero_()
    env_cpu.core.advance_steps(1)
    assert float(env_cpu.core.spin[0, 11, 0].item()) < -4.9, 'Caster must spin freely in reverse without clutch lock'
    assert abs(float(env_cpu.core.spin[0, 0, 0].item())) == 0.0, 'Driven ratchet wheel must still lock reverse spin'

    if torch.cuda.is_available():
        env_gpu = V2MultiTerrainRLEnv(n=2, device='cuda', domain_rand=False, noise=False, seed=3)
        obs, _, _ = env_gpu.reset()
        assert torch.isfinite(obs).all()
        rig = _init_v2_rig(
            torch.device('cuda'), 1, 0.0005, 0.002,
            (0.0205, 0.0145, 0.0340), (0.005, 1.0, 0.95), 0.004,
        )
        _init_core_for_policy(rig['core'], rig['hw'], rig)
        sv_deg = float(torch.rad2deg(rig['core'].servo).mean().item())
        assert abs(sv_deg - 90.0) < 1.0, f'Expected policy pre-settle at 90 deg, got {sv_deg:.2f}'
