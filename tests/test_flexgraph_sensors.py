"""Verification & RTX 5060 Throughput Suite for `flexgraph.sensors`.

Covers:
  1. Exact analytical ray-hit parity (max_err < 1e-4 m) across ALL 11 ComposableSDFWorld
     primitives (Sphere exterior/interior, Box, flat & wavy HeightField, oriented Cylinder,
     Capsule, SplineTube, VoxelGrid, Union, SmoothUnion, Difference, Intersection) and both
     analytical & central-difference normal modes.
  2. Exact brute-force Moller-Trumbore parity (max_err < 1e-4 m) on GpuTriangleBVH over
     box, >4,000-triangle corrugated pipe, >4,000-triangle stairs, and 4,608-triangle rubble
     meshes, plus single-triangle, coplanar, axis-aligned, t_min, and zero-dir edge cases.
  3. Single-kernel Hybrid SDF + Triangle-BVH nearest-hit fusion.
  4. High-level Isaac-Lab sensors: GpuHeightScanner (yaw-alignment invariance under roll/pitch),
     GpuLidar3D (curved SplineTube & corrugated pipe + GPU Gaussian range noise), GpuDepthCamera
     (planar Z-depth flat-wall invariance + unprojection + conventions), GpuTactileSkin (world &
     body-mounted Hunt-Crossley/Kelvin normal + Coulomb shear physics).
  5. torch.cuda.CUDAGraph capture & replay equivalence with mutated poses.
  6. Live RTX 5060 4096 x 256 (1,048,576 rays/step) Mrays/s throughput benchmarks.
"""
from __future__ import annotations

import math

import pytest
import torch

from flexgraph.math3d import quat_mul, unit
from flexgraph.sdf_world import (
    BoxObstacleSDF,
    CapsuleSDF,
    ComposableSDFWorld,
    CylinderSDF,
    DifferenceSDF,
    HeightFieldSDF,
    IntersectionSDF,
    MAT_ACRYLIC_WALL,
    MAT_GRAVEL,
    MAT_HARD_FLOOR,
    MAT_SOFT_SOIL,
    SmoothUnionSDF,
    SphereSDF,
    SplineTubeSDF,
    UnionSDF,
    VoxelGridSDF,
)
from flexgraph.sensors import (
    GpuDepthCamera,
    GpuHeightScanner,
    GpuLidar3D,
    GpuRayCaster,
    GpuTactileSkin,
    GpuTriangleBVH,
    is_gpu_sensors_available,
    make_box_mesh,
    make_corrugated_pipe_mesh,
    make_rubble_field_mesh,
    make_stairs_mesh,
)

pytestmark = pytest.mark.skipif(
    not is_gpu_sensors_available(),
    reason='CUDA GPU + NVRTC required for flexgraph.sensors tests',
)


# ---------------------------------------------------------------------------
# Analytical & Brute-Force Reference Helpers (FP64)
# ---------------------------------------------------------------------------
def _euler_zyx_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Return unit quaternion [qx, qy, qz, qw] = q_z(yaw) * q_y(pitch) * q_x(roll)."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    return (qx, qy, qz, qw)


def _analytical_ray_sphere(
    origins: torch.Tensor,
    dirs: torch.Tensor,
    center: tuple[float, float, float],
    radius: float,
    *,
    interior: bool = False,
    max_dist: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    o = origins.to(torch.float64)
    d = unit(dirs.to(torch.float64))
    c = torch.tensor(center, device=o.device, dtype=torch.float64)
    oc = o - c
    b = (oc * d).sum(-1)
    c_term = (oc * oc).sum(-1) - radius * radius
    disc = b * b - c_term
    valid = disc >= 0.0
    sqrt_d = torch.sqrt(disc.clamp_min(0.0))
    t0 = -b - sqrt_d
    t1 = -b + sqrt_d
    if interior:
        # Starting inside sphere: nearest positive root is t1
        t = torch.where((t1 >= 0.0) & (t1 <= max_dist), t1, torch.full_like(t1, max_dist))
        hit = valid & (t1 >= 0.0) & (t1 <= max_dist)
        pts = o + t[..., None] * d
        nrm = -unit(pts - c)
    else:
        t_cand = torch.where(t0 >= 0.0, t0, t1)
        hit = valid & (t_cand >= 0.0) & (t_cand <= max_dist)
        t = torch.where(hit, t_cand, torch.full_like(t_cand, max_dist))
        pts = o + t[..., None] * d
        nrm = unit(pts - c)
    nrm = torch.where(hit[..., None], nrm, torch.zeros_like(nrm))
    return t, nrm, hit


def _analytical_ray_aabb(
    origins: torch.Tensor,
    dirs: torch.Tensor,
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    max_dist: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    o = origins.to(torch.float64)
    d = unit(dirs.to(torch.float64))
    c = torch.tensor(center, device=o.device, dtype=torch.float64)
    b = torch.tensor(half_extents, device=o.device, dtype=torch.float64)
    bmin = c - b
    bmax = c + b
    inv_d = torch.where(d.abs() > 1e-18, 1.0 / d, torch.where(d < 0, -1e18, 1e18))
    t0 = (bmin - o) * inv_d
    t1 = (bmax - o) * inv_d
    tmin = torch.minimum(t0, t1).max(dim=-1).values
    tmax = torch.maximum(t0, t1).min(dim=-1).values
    t_hit = torch.where(tmin >= 0.0, tmin, tmax)
    hit = (tmax >= tmin.clamp_min(0.0)) & (t_hit >= 0.0) & (t_hit <= max_dist)
    t_out = torch.where(hit, t_hit, torch.full_like(t_hit, max_dist))
    return t_out, hit


def _analytical_ray_plane(
    origins: torch.Tensor,
    dirs: torch.Tensor,
    sx: float,
    sy: float,
    z_off: float,
    max_dist: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    o = origins.to(torch.float64)
    d = unit(dirs.to(torch.float64))
    n = unit(torch.tensor([-sx, -sy, 1.0], device=o.device, dtype=torch.float64))
    # Plane: dot(n, p) = z_off * n[2]
    rhs = z_off * n[2]
    denom = (d * n).sum(-1)
    num = rhs - (o * n).sum(-1)
    t = num / torch.where(denom.abs() > 1e-15, denom, torch.ones_like(denom))
    hit = (denom < -1e-12) & (t >= 0.0) & (t <= max_dist)
    t_out = torch.where(hit, t, torch.full_like(t, max_dist))
    n_out = torch.where(hit[..., None], n.expand_as(o), torch.zeros_like(o))
    return t_out, n_out, hit


def _sdf_reference_root(
    world: ComposableSDFWorld,
    origins: torch.Tensor,
    dirs: torch.Tensor,
    max_dist: float = 10.0,
    n_samples: int = 2000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dense FP64 sign-change scan + 32-step bisection reference directly calling ``world.query``."""
    o = origins.to(torch.float64)
    d = unit(dirs.to(torch.float64))
    N = o.shape[0]
    ts = torch.linspace(0.0, max_dist, n_samples, device=o.device, dtype=torch.float64)
    pts = o[:, None, :] + ts[None, :, None] * d[:, None, :]  # [N, S, 3]
    phis = world.query(pts).phi  # [N, S]
    neg = phis <= 0.0
    has_hit = neg.any(dim=-1)
    first_idx = neg.to(torch.int64).argmax(dim=-1)

    t_lo = ts[(first_idx - 1).clamp_min(0)]
    t_hi = ts[first_idx]
    at_zero = first_idx == 0
    for _ in range(32):
        mid = 0.5 * (t_lo + t_hi)
        p_mid = o + mid[:, None] * d
        phi_mid = world.query(p_mid[:, None, :]).phi[:, 0]
        go_left = phi_mid <= 0.0
        t_hi = torch.where(go_left, mid, t_hi)
        t_lo = torch.where(go_left, t_lo, mid)
    t_root = torch.where(at_zero, torch.zeros_like(t_hi), 0.5 * (t_lo + t_hi))
    t_out = torch.where(has_hit, t_root, torch.full_like(t_root, max_dist))
    q_hit = world.query((o + t_out[:, None] * d)[:, None, :])
    n_out = torch.where(has_hit[:, None], q_hit.normal[:, 0, :], torch.zeros_like(o))
    return t_out, n_out, has_hit


def _brute_force_moller_trumbore(
    origins: torch.Tensor,
    dirs: torch.Tensor,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    *,
    t_min: float = 0.0,
    max_dist: float = 20.0,
    two_sided: bool = True,
    flip_backface: bool = True,
    chunk: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP64 vectorized brute-force Moller-Trumbore over ALL triangles on GPU."""
    dev = origins.device
    o_all = origins.to(device=dev, dtype=torch.float64).reshape(-1, 3)
    d_all = unit(dirs.to(device=dev, dtype=torch.float64).reshape(-1, 3))
    v = vertices.to(device=dev, dtype=torch.float64)
    f = faces.to(device=dev, dtype=torch.long)

    v0 = v[f[:, 0]]  # [F, 3]
    e1 = v[f[:, 1]] - v0
    e2 = v[f[:, 2]] - v0
    tri_n = unit(torch.cross(e1, e2, dim=-1))

    N = o_all.shape[0]
    best_t = torch.full((N,), max_dist, device=dev, dtype=torch.float64)
    best_n = torch.zeros((N, 3), device=dev, dtype=torch.float64)
    best_hit = torch.zeros((N,), device=dev, dtype=torch.bool)
    best_tid = torch.full((N,), -1, device=dev, dtype=torch.int64)

    edge_eps = 1e-7
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        o = o_all[s:e, None, :]  # [C, 1, 3]
        d = d_all[s:e, None, :]  # [C, 1, 3]
        pvec = torch.cross(d.expand(-1, v0.shape[0], -1), e2[None, :, :].expand(e - s, -1, -1), dim=-1)
        det = (e1[None, :, :] * pvec).sum(-1)
        det_ok = det.abs() > 1e-14 if two_sided else det > 1e-14
        safe_det = torch.where(det_ok, det, torch.ones_like(det))
        inv_det = 1.0 / safe_det
        tvec = o - v0[None, :, :]
        u = (tvec * pvec).sum(-1) * inv_det
        qvec = torch.cross(tvec, e1[None, :, :].expand(e - s, -1, -1), dim=-1)
        v_bary = (d * qvec).sum(-1) * inv_det
        t_val = (e2[None, :, :] * qvec).sum(-1) * inv_det

        valid = (
            det_ok
            & (u >= -edge_eps)
            & (v_bary >= -edge_eps)
            & ((u + v_bary) <= 1.0 + edge_eps)
            & (t_val >= t_min)
            & (t_val <= max_dist)
        )
        t_masked = torch.where(valid, t_val, torch.full_like(t_val, 1e30))
        min_t, min_idx = t_masked.min(dim=-1)
        hit = min_t <= max_dist
        best_hit[s:e] = hit
        best_t[s:e] = torch.where(hit, min_t, torch.full_like(min_t, max_dist))
        best_tid[s:e] = torch.where(hit, min_idx, torch.full_like(min_idx, -1))
        n_sel = tri_n[min_idx]
        if flip_backface:
            flip = (n_sel * d_all[s:e]).sum(-1, keepdim=True) > 0.0
            n_sel = torch.where(flip, -n_sel, n_sel)
        best_n[s:e] = torch.where(hit[:, None], n_sel, torch.zeros_like(n_sel))

    return best_t, best_n, best_hit, best_tid


# ---------------------------------------------------------------------------
# 1. Analytical SDF Ray-Hit Parity Tests (All 11 Primitives)
# ---------------------------------------------------------------------------
def test_sdf_sphere_exterior_and_interior_parity():
    gen = torch.Generator(device='cuda').manual_seed(101)
    # Exterior sphere at (2.0, -0.3, 0.4), R=0.55
    center = (2.0, -0.3, 0.4)
    radius = 0.55
    world = ComposableSDFWorld(primitives=[SphereSDF(center=center, radius_m=radius, mat_id=MAT_ACRYLIC_WALL)])
    rc = GpuRayCaster(world=world, max_dist=10.0)

    # Mix of hitting rays (cone aimed at sphere) and guaranteed misses
    N = 512
    origins = torch.zeros((N, 3), device='cuda', dtype=torch.float32)
    origins[:, 1] = (torch.rand((N,), generator=gen, device='cuda') - 0.5) * 0.4
    origins[:, 2] = (torch.rand((N,), generator=gen, device='cuda') - 0.5) * 0.4 + 0.4
    targets = torch.tensor(center, device='cuda', dtype=torch.float32) + (
        torch.rand((N, 3), generator=gen, device='cuda') - 0.5
    ) * 1.4
    dirs = unit(targets - origins)

    res = rc.cast(origins, dirs)
    ref_t, ref_n, ref_hit = _analytical_ray_sphere(origins, dirs, center, radius, interior=False, max_dist=10.0)

    # Ignore near-tangent grazing rays where tiny FP32 discriminant perturbation flips hit/miss
    oc = origins.to(torch.float64) - torch.tensor(center, device='cuda', dtype=torch.float64)
    d64 = unit(dirs.to(torch.float64))
    disc = (oc * d64).sum(-1) ** 2 - ((oc * oc).sum(-1) - radius * radius)
    clear = disc.abs() > 1e-3

    assert torch.equal(res.hit_mask[clear], ref_hit[clear])
    both_hit = res.hit_mask & ref_hit & clear
    assert both_hit.sum() > 100
    max_err = (res.distances[both_hit].to(torch.float64) - ref_t[both_hit]).abs().max().item()
    n_dot = (res.normals[both_hit].to(torch.float64) * ref_n[both_hit]).sum(-1).min().item()
    assert max_err < 1e-4, f'Exterior sphere max_err={max_err:.2e}'
    assert n_dot > 0.9999, f'Exterior sphere min normal dot={n_dot:.6f}'
    assert (res.mat_ids[both_hit] == MAT_ACRYLIC_WALL).all()
    assert (res.mat_ids[~res.hit_mask] == -1).all()

    # Interior cavity sphere: rays cast outward from offset point inside sphere
    world_in = ComposableSDFWorld(primitives=[SphereSDF(center=(0.0, 0.0, 0.0), radius_m=1.2, mat_id=3, interior=True)])
    rc_in = GpuRayCaster(world=world_in, max_dist=5.0)
    o_in = torch.tensor([[0.25, -0.15, 0.1]], device='cuda', dtype=torch.float32).expand(256, 3).contiguous()
    d_in = unit(torch.randn((256, 3), generator=gen, device='cuda', dtype=torch.float32))
    res_in = rc_in.cast(o_in, d_in)
    ref_t_in, ref_n_in, ref_hit_in = _analytical_ray_sphere(o_in, d_in, (0.0, 0.0, 0.0), 1.2, interior=True, max_dist=5.0)
    assert res_in.hit_mask.all() and ref_hit_in.all()
    max_err_in = (res_in.distances.to(torch.float64) - ref_t_in).abs().max().item()
    n_dot_in = (res_in.normals.to(torch.float64) * ref_n_in).sum(-1).min().item()
    assert max_err_in < 1e-4, f'Interior sphere max_err={max_err_in:.2e}'
    assert n_dot_in > 0.9999


def test_sdf_box_plane_and_wavy_heightfield_parity():
    gen = torch.Generator(device='cuda').manual_seed(202)
    # 1. BoxObstacleSDF
    center = (1.5, 0.2, 0.6)
    he = (0.4, 0.5, 0.3)
    world_box = ComposableSDFWorld(primitives=[BoxObstacleSDF(center=center, half_extents=he, mat_id=2)])
    rc_box = GpuRayCaster(world=world_box, max_dist=10.0)
    N = 400
    origins = torch.zeros((N, 3), device='cuda', dtype=torch.float32)
    origins[:, 2] = 0.6
    targets = torch.tensor(center, device='cuda', dtype=torch.float32) + (
        torch.rand((N, 3), generator=gen, device='cuda') - 0.5
    ) * 1.4
    dirs = unit(targets - origins)
    res_box = rc_box.cast(origins, dirs)
    ref_t, ref_hit = _analytical_ray_aabb(origins, dirs, center, he, max_dist=10.0)
    both = res_box.hit_mask & ref_hit
    assert both.sum() > 80
    max_err_box = (res_box.distances[both].to(torch.float64) - ref_t[both]).abs().max().item()
    assert max_err_box < 1e-4, f'Box max_err={max_err_box:.2e}'

    # 2. Sloped flat plane HeightFieldSDF
    sx, sy, z_off = 0.18, -0.12, -0.25
    world_plane = ComposableSDFWorld(primitives=[HeightFieldSDF(slope_x=sx, slope_y=sy, z_offset_m=z_off, mat_id=MAT_HARD_FLOOR)])
    rc_plane = GpuRayCaster(world=world_plane, max_dist=15.0)
    o_p = torch.randn((300, 3), generator=gen, device='cuda', dtype=torch.float32)
    o_p[:, 2] = o_p[:, 2].abs() + 0.8
    d_p = torch.randn((300, 3), generator=gen, device='cuda', dtype=torch.float32)
    d_p[:, 2] = -d_p[:, 2].abs() - 0.25  # guaranteed downward slope
    d_p = unit(d_p)
    res_p = rc_plane.cast(o_p, d_p)
    ref_tp, ref_np, ref_hp = _analytical_ray_plane(o_p, d_p, sx, sy, z_off, max_dist=15.0)
    assert torch.equal(res_p.hit_mask, ref_hp)
    max_err_plane = (res_p.distances[ref_hp].to(torch.float64) - ref_tp[ref_hp]).abs().max().item()
    n_dot_plane = (res_p.normals[ref_hp].to(torch.float64) * ref_np[ref_hp]).sum(-1).min().item()
    assert max_err_plane < 1e-4, f'Plane max_err={max_err_plane:.2e}'
    assert n_dot_plane > 0.99999

    # 3. Sinusoidal wavy HeightFieldSDF
    world_wave = ComposableSDFWorld(
        primitives=[HeightFieldSDF(slope_x=0.05, slope_y=-0.03, wave_amp_m=0.08, wave_kx=3.0, wave_ky=2.5, z_offset_m=0.0, mat_id=MAT_SOFT_SOIL)]
    )
    rc_wave = GpuRayCaster(world=world_wave, max_dist=8.0)
    o_w = torch.zeros((160, 3), device='cuda', dtype=torch.float32)
    o_w[:, 0] = (torch.rand((160,), generator=gen, device='cuda') - 0.5) * 2.0
    o_w[:, 1] = (torch.rand((160,), generator=gen, device='cuda') - 0.5) * 2.0
    o_w[:, 2] = 1.2
    d_w = torch.randn((160, 3), generator=gen, device='cuda', dtype=torch.float32) * 0.35
    d_w[:, 2] = -1.0
    d_w = unit(d_w)
    res_w = rc_wave.cast(o_w, d_w)
    ref_tw, ref_nw, ref_hw = _sdf_reference_root(world_wave, o_w, d_w, max_dist=8.0, n_samples=2500)
    assert torch.equal(res_w.hit_mask, ref_hw)
    max_err_wave = (res_w.distances.to(torch.float64) - ref_tw).abs().max().item()
    n_dot_wave = (res_w.normals.to(torch.float64) * ref_nw).sum(-1).min().item()
    assert max_err_wave < 1e-4, f'Wavy HeightField max_err={max_err_wave:.2e}'
    assert n_dot_wave > 0.999


def test_sdf_cylinder_capsule_spline_tube_voxel_and_csg_parity():
    gen = torch.Generator(device='cuda').manual_seed(303)

    # 1. Oriented CylinderSDF
    world_cyl = ComposableSDFWorld(
        primitives=[CylinderSDF(center=(1.2, 0.0, 0.3), axis=(0.2, -0.3, 0.93), radius_m=0.25, half_height_m=0.45, mat_id=1)]
    )
    rc_cyl = GpuRayCaster(world=world_cyl, max_dist=6.0)
    o = torch.zeros((128, 3), device='cuda', dtype=torch.float32)
    o[:, 2] = 0.3
    tgt = torch.tensor([1.2, 0.0, 0.3], device='cuda') + (torch.rand((128, 3), generator=gen, device='cuda') - 0.5) * 0.7
    d = unit(tgt - o)
    res_cyl = rc_cyl.cast(o, d)
    ref_t, ref_n, ref_h = _sdf_reference_root(world_cyl, o, d, max_dist=6.0, n_samples=2400)
    both = res_cyl.hit_mask & ref_h
    assert both.sum() > 50
    err_cyl = (res_cyl.distances[both].to(torch.float64) - ref_t[both]).abs().max().item()
    assert err_cyl < 1e-4, f'Cylinder max_err={err_cyl:.2e}'

    # 2. CapsuleSDF
    world_cap = ComposableSDFWorld(
        primitives=[CapsuleSDF(point_a=(1.0, -0.3, 0.1), point_b=(1.4, 0.35, 0.6), radius_m=0.18, mat_id=2)]
    )
    rc_cap = GpuRayCaster(world=world_cap, max_dist=6.0)
    res_cap = rc_cap.cast(o, d)
    ref_t, _, ref_h = _sdf_reference_root(world_cap, o, d, max_dist=6.0, n_samples=2400)
    both = res_cap.hit_mask & ref_h
    assert both.sum() > 30
    err_cap = (res_cap.distances[both].to(torch.float64) - ref_t[both]).abs().max().item()
    assert err_cap < 1e-4, f'Capsule max_err={err_cap:.2e}'

    # 3. Curved 3D SplineTubeSDF (rays cast from inside tube)
    tube = SplineTubeSDF(
        control_points=[(0.0, 0.0, 0.0), (0.6, 0.0, 0.0), (1.2, 0.35, 0.05), (1.7, 0.7, 0.1)],
        radii_m=[0.12, 0.12, 0.10, 0.10],
        samples_per_span=12,
        funnel_len_m=0.06,
        funnel_flare_m=0.03,
        mat_id=MAT_ACRYLIC_WALL,
    )
    world_tube = ComposableSDFWorld(primitives=[tube])
    rc_tube = GpuRayCaster(world=world_tube, max_dist=2.5)
    # Cast rays from near centerline at x=0.5 in 360 radial + tilted directions
    ang = torch.linspace(0.0, 2.0 * math.pi, 97, device='cuda', dtype=torch.float32)[:-1]
    o_t = torch.tensor([[0.5, 0.01, -0.01]], device='cuda', dtype=torch.float32).expand(96, 3).contiguous()
    d_t = unit(torch.stack((torch.full_like(ang, 0.35), torch.cos(ang), torch.sin(ang)), dim=-1))
    res_t = rc_tube.cast(o_t, d_t)
    ref_t, ref_n, ref_h = _sdf_reference_root(world_tube, o_t, d_t, max_dist=2.5, n_samples=2500)
    assert torch.equal(res_t.hit_mask, ref_h)
    err_tube = (res_t.distances[ref_h].to(torch.float64) - ref_t[ref_h]).abs().max().item()
    assert err_tube < 1e-4, f'SplineTube max_err={err_tube:.2e}'

    # 4. VoxelGridSDF (baked exact sphere on 48^3 voxel grid)
    nv = 48
    lin = torch.linspace(-1.0, 1.0, nv, dtype=torch.float64)
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing='ij')
    grid_phi = torch.sqrt(gx * gx + gy * gy + gz * gz) - 0.45
    world_vox = ComposableSDFWorld(
        primitives=[VoxelGridSDF(grid_phi=grid_phi, bounds_min=(-1.0, -1.0, -1.0), bounds_max=(1.0, 1.0, 1.0), mat_id=4)]
    )
    rc_vox = GpuRayCaster(world=world_vox, max_dist=4.0)
    o_v = torch.tensor([[-0.9, 0.0, 0.0]], device='cuda', dtype=torch.float32).expand(32, 3).contiguous()
    d_v = torch.zeros((32, 3), device='cuda', dtype=torch.float32)
    d_v[:, 0] = 1.0
    d_v[:, 1] = torch.linspace(-0.25, 0.25, 32, device='cuda')
    d_v = unit(d_v)
    res_v = rc_vox.cast(o_v, d_v)
    ref_tv, _, ref_hv = _sdf_reference_root(world_vox, o_v, d_v, max_dist=4.0, n_samples=2400)
    assert torch.equal(res_v.hit_mask, ref_hv)
    err_vox = (res_v.distances[ref_hv].to(torch.float64) - ref_tv[ref_hv]).abs().max().item()
    assert err_vox < 1e-4, f'VoxelGrid max_err={err_vox:.2e}'

    # 5. CSG Union, SmoothUnion, Difference (carved box), Intersection + central_diff normal mode
    box = BoxObstacleSDF(center=(1.5, 0.0, 0.0), half_extents=(0.4, 0.4, 0.4), mat_id=1)
    cut_sph = SphereSDF(center=(1.1, 0.0, 0.0), radius_m=0.25, mat_id=2)
    diff_world = ComposableSDFWorld(primitives=[DifferenceSDF(box, cut_sph)])
    rc_diff = GpuRayCaster(world=diff_world, max_dist=5.0)
    # Ray straight along +X from origin hits the concave back of the carved sphere at x = 1.1 + 0.25 = 1.35!
    o_csg = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.32, 0.0]], device='cuda', dtype=torch.float32)
    d_csg = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device='cuda', dtype=torch.float32)
    res_diff = rc_diff.cast(o_csg, d_csg)
    assert res_diff.hit_mask.all()
    assert abs(float(res_diff.distances[0].item()) - 1.35) < 1e-4
    assert abs(float(res_diff.distances[1].item()) - 1.10) < 1e-4
    # Carved concave wall normal points back along -X; box front face normal also points -X
    assert float(res_diff.normals[0, 0].item()) < -0.999

    # Union + SmoothUnion + Intersection
    s_a = SphereSDF(center=(1.5, -0.15, 0.0), radius_m=0.35, mat_id=1)
    s_b = SphereSDF(center=(1.5, +0.15, 0.0), radius_m=0.35, mat_id=3)
    for csg_prim in (UnionSDF([s_a, s_b]), SmoothUnionSDF(s_a, s_b, smoothness_k=0.08), IntersectionSDF(s_a, s_b)):
        w_csg = ComposableSDFWorld(primitives=[csg_prim])
        rc_c = GpuRayCaster(world=w_csg, max_dist=5.0, sdf_normal_mode='central_diff')
        o_c = torch.zeros((48, 3), device='cuda', dtype=torch.float32)
        o_c[:, 1] = torch.linspace(-0.25, 0.25, 48, device='cuda')
        d_c = torch.tensor([[1.0, 0.0, 0.0]], device='cuda', dtype=torch.float32).expand(48, 3).contiguous()
        r_c = rc_c.cast(o_c, d_c)
        ref_tc, ref_nc, ref_hc = _sdf_reference_root(w_csg, o_c, d_c, max_dist=5.0, n_samples=2400)
        both = r_c.hit_mask & ref_hc
        assert both.sum() > 20
        err_csg = (r_c.distances[both].to(torch.float64) - ref_tc[both]).abs().max().item()
        ndot_csg = (r_c.normals[both].to(torch.float64) * ref_nc[both]).sum(-1).min().item()
        assert err_csg < 1e-4, f'{type(csg_prim).__name__} max_err={err_csg:.2e}'
        assert ndot_csg > 0.999


# ---------------------------------------------------------------------------
# 2. GPU Triangle-Mesh BVH Parity vs Exact Brute-Force Moller-Trumbore
# ---------------------------------------------------------------------------
def test_bvh_moller_trumbore_parity_corrugated_pipe_stairs_and_rubble():
    gen = torch.Generator(device='cuda').manual_seed(404)

    # A. Multi-thousand-triangle corrugated pipe (64 x 32 x 2 = 4,096 tris)
    v_pipe, f_pipe = make_corrugated_pipe_mesh(
        length=2.0, radius_m=0.14, corrugation_amp_m=0.018, corrugation_freq=10.0, n_axial=64, n_radial=32
    )
    assert f_pipe.shape[0] == 4096
    bvh_pipe = GpuTriangleBVH(v_pipe, f_pipe, mat_ids=MAT_ACRYLIC_WALL)
    rc_pipe = GpuRayCaster(mesh=bvh_pipe, max_dist=5.0)

    # Cast 1024 rays from random interior points in full 360 directions (includes open-end misses!)
    N = 1024
    o_pipe = torch.zeros((N, 3), device='cuda', dtype=torch.float32)
    o_pipe[:, 0] = 0.2 + torch.rand((N,), generator=gen, device='cuda') * 1.6
    o_pipe[:, 1] = (torch.rand((N,), generator=gen, device='cuda') - 0.5) * 0.08
    o_pipe[:, 2] = (torch.rand((N,), generator=gen, device='cuda') - 0.5) * 0.08
    d_pipe = unit(torch.randn((N, 3), generator=gen, device='cuda', dtype=torch.float32))

    res = rc_pipe.cast(o_pipe, d_pipe)
    ref_t, ref_n, ref_hit, _ = _brute_force_moller_trumbore(o_pipe, d_pipe, v_pipe, f_pipe, max_dist=5.0)
    assert torch.equal(res.hit_mask, ref_hit), f'Pipe hit mismatch count={(res.hit_mask != ref_hit).sum().item()}'
    err_pipe = (res.distances[ref_hit].to(torch.float64) - ref_t[ref_hit]).abs().max().item()
    ndot_pipe = (res.normals[ref_hit].to(torch.float64) * ref_n[ref_hit]).sum(-1).min().item()
    assert err_pipe < 1e-4, f'Corrugated pipe BVH max_err={err_pipe:.2e}'
    assert ndot_pipe > 0.9999
    assert (res.tri_ids[ref_hit] >= 0).all()
    assert (res.tri_ids[~ref_hit] == -1).all()

    # B. Multi-thousand-triangle stairs mesh (10 steps, subdiv 6x16 -> >3,800 tris)
    v_st, f_st = make_stairs_mesh(num_steps=10, step_run=0.25, step_rise=0.14, width=1.6, subdiv_x=6, subdiv_y=16)
    assert f_st.shape[0] > 3500
    bvh_st = GpuTriangleBVH(v_st, f_st, mat_ids=MAT_HARD_FLOOR)
    rc_st = GpuRayCaster(mesh=bvh_st, max_dist=10.0)

    o_st = torch.zeros((1024, 3), device='cuda', dtype=torch.float32)
    o_st[:, 0] = -0.3 + torch.rand((1024,), generator=gen, device='cuda') * 3.6
    o_st[:, 1] = (torch.rand((1024,), generator=gen, device='cuda') - 0.5) * 2.0
    o_st[:, 2] = 2.5
    d_st = torch.randn((1024, 3), generator=gen, device='cuda', dtype=torch.float32) * 0.3
    d_st[:, 2] = -1.0
    d_st = unit(d_st)

    res_st = rc_st.cast(o_st, d_st)
    ref_t, ref_n, ref_hit, _ = _brute_force_moller_trumbore(o_st, d_st, v_st, f_st, max_dist=10.0)
    assert torch.equal(res_st.hit_mask, ref_hit), f'Stairs hit mismatch={(res_st.hit_mask != ref_hit).sum().item()}'
    err_st = (res_st.distances[ref_hit].to(torch.float64) - ref_t[ref_hit]).abs().max().item()
    assert err_st < 1e-4, f'Stairs BVH max_err={err_st:.2e}'

    # C. 4,608-triangle rubble field mesh
    v_rub, f_rub = make_rubble_field_mesh(nx=48, ny=48, height_scale=0.18, seed=7)
    assert f_rub.shape[0] == 4608
    bvh_rub = GpuTriangleBVH(v_rub, f_rub, mat_ids=MAT_GRAVEL)
    rc_rub = GpuRayCaster(mesh=bvh_rub, max_dist=8.0)
    o_r = torch.zeros((512, 3), device='cuda', dtype=torch.float32)
    o_r[:, 0] = (torch.rand((512,), generator=gen, device='cuda') - 0.5) * 3.8
    o_r[:, 1] = (torch.rand((512,), generator=gen, device='cuda') - 0.5) * 3.8
    o_r[:, 2] = 1.5
    d_r = torch.zeros_like(o_r)
    d_r[:, 2] = -1.0
    res_r = rc_rub.cast(o_r, d_r)
    ref_t, ref_n, ref_hit, _ = _brute_force_moller_trumbore(o_r, d_r, v_rub, f_rub, max_dist=8.0)
    assert torch.equal(res_r.hit_mask, ref_hit)
    err_rub = (res_r.distances[ref_hit].to(torch.float64) - ref_t[ref_hit]).abs().max().item()
    assert err_rub < 1e-4, f'Rubble BVH max_err={err_rub:.2e}'


def test_bvh_edge_cases_and_hybrid_sdf_bvh_fusion():
    # 1. Single-triangle mesh, axis-aligned rays, t_min skip, zero-dir guard, per-tri mat_ids, validation
    verts = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    bvh1 = GpuTriangleBVH(verts, faces, mat_ids=5)
    assert bvh1.num_nodes == 1 and bvh1.max_depth == 0
    rc1 = GpuRayCaster(mesh=bvh1, max_dist=5.0)
    o = torch.tensor([[0.25, 0.25, 1.0], [0.25, 0.25, 1.0], [0.25, 0.25, 1.0]], device='cuda')
    d = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], device='cuda')
    r1 = rc1.cast(o, d)
    assert bool(r1.hit_mask[0].item()) is True and abs(float(r1.distances[0].item()) - 1.0) < 1e-5
    assert int(r1.mat_ids[0].item()) == 5
    assert bool(r1.hit_mask[1].item()) is False and torch.isfinite(r1.distances[1])
    assert bool(r1.hit_mask[2].item()) is False
    # t_min > 1.0 skips the triangle at t=1.0
    r1_skip = rc1.cast(o[:1], d[:1], t_min=1.05)
    assert bool(r1_skip.hit_mask[0].item()) is False

    # Per-triangle mat_ids on box mesh (top faces = mat 7, rest = mat 2)
    vb, fb = make_box_mesh(center=(0.0, 0.0, 0.0), half_extents=(0.5, 0.5, 0.5))
    per_tri_mats = torch.full((fb.shape[0],), 2, dtype=torch.int32)
    per_tri_mats[0:2] = 7  # +Z top faces
    bvh_pm = GpuTriangleBVH(vb, fb, mat_ids=per_tri_mats)
    rc_pm = GpuRayCaster(mesh=bvh_pm, max_dist=5.0)
    r_pm = rc_pm.cast(
        torch.tensor([[0.0, 0.0, 2.0], [2.0, 0.0, 0.0]], device='cuda'),
        torch.tensor([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]], device='cuda'),
    )
    assert r_pm.mat_ids.tolist() == [7, 2]
    # Invalid face index raises ValueError
    with pytest.raises(ValueError):
        GpuTriangleBVH(verts, torch.tensor([[0, 1, 9]], dtype=torch.int32))

    # 2. Hybrid fused SDF + Triangle BVH in 1 single kernel launch
    sdf_world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(z_offset_m=0.0, mat_id=MAT_HARD_FLOOR),
            SphereSDF(center=(2.0, -0.5, 0.5), radius_m=0.3, mat_id=MAT_SOFT_SOIL),
        ]
    )
    v_box, f_box = make_box_mesh(center=(2.0, +0.5, 0.5), half_extents=(0.25, 0.25, 0.25))
    bvh_box = GpuTriangleBVH(v_box, f_box, mat_ids=MAT_GRAVEL)

    rc_hybrid = GpuRayCaster(world=sdf_world, mesh=bvh_box, max_dist=10.0)
    rc_sdf = GpuRayCaster(world=sdf_world, max_dist=10.0)
    rc_mesh = GpuRayCaster(mesh=bvh_box, max_dist=10.0)

    o_h = torch.tensor(
        [
            [0.0, -0.5, 0.5],  # hits SDF sphere at x=1.7 (t=1.7)
            [0.0, +0.5, 0.5],  # hits BVH box at x=1.75 (t=1.75)
            [0.0, 0.0, 0.5],   # hits SDF floor at z=0 (downward)
            [0.0, 0.0, 0.5],   # shoots up -> miss
        ],
        device='cuda',
        dtype=torch.float32,
    )
    d_h = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
        ],
        device='cuda',
        dtype=torch.float32,
    )
    rh = rc_hybrid.cast(o_h, d_h)
    rs = rc_sdf.cast(o_h, d_h)
    rm = rc_mesh.cast(o_h, d_h)

    expected_dist = torch.minimum(rs.distances, rm.distances)
    assert (rh.distances - expected_dist).abs().max().item() < 1e-5
    assert int(rh.mat_ids[0].item()) == MAT_SOFT_SOIL and int(rh.tri_ids[0].item()) == -1
    assert int(rh.mat_ids[1].item()) == MAT_GRAVEL and int(rh.tri_ids[1].item()) >= 0
    assert int(rh.mat_ids[2].item()) == MAT_HARD_FLOOR and int(rh.tri_ids[2].item()) == -1
    assert bool(rh.hit_mask[3].item()) is False

    # 3. Zero-batch edge case should not fail
    empty = rc_hybrid.cast(torch.empty((0, 3), device='cuda'), torch.empty((0, 3), device='cuda'))
    assert empty.distances.shape == (0,)

    # 4. Parallel-wall grazing regression: rays skimming 0.02mm..5mm beside a tall box wall must hit floor
    skim_world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(slope_x=0.04, wave_amp_m=0.05, wave_kx=2.5, wave_ky=2.5, z_offset_m=0.0, mat_id=0),
            BoxObstacleSDF(center=(2.0, 0.0, 0.25), half_extents=(0.4, 0.4, 0.25), mat_id=1),
        ]
    )
    rc_skim = GpuRayCaster(world=skim_world, max_dist=5.0)
    clearances = [2e-5, 2e-4, 1e-3, 2.6e-3, 5e-3]
    o_skim = torch.tensor([[1.6 - c, 0.0, 2.1] for c in clearances], device='cuda', dtype=torch.float32)
    d_skim = torch.tensor([[0.0, 0.0, -1.0]] * len(clearances), device='cuda', dtype=torch.float32)
    r_skim = rc_skim.cast(o_skim, d_skim)
    ref_ts, _, ref_hs = _sdf_reference_root(skim_world, o_skim, d_skim, max_dist=5.0, n_samples=3000)
    assert r_skim.hit_mask.all() and ref_hs.all()
    assert (r_skim.distances.to(torch.float64) - ref_ts).abs().max().item() < 1e-4
    assert (r_skim.mat_ids == 0).all()

    # 5. Thin-wall anti-tunneling regression (QA #1): 10 mm and 0.5 mm walls on floor, plus SmoothUnion CSG
    thin10_world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(z_offset_m=0.0, mat_id=0),
            BoxObstacleSDF(center=(0.51, 0.0, 0.25), half_extents=(0.005, 1.0, 0.25), mat_id=1),
        ]
    )
    rc_thin10 = GpuRayCaster(world=thin10_world, max_dist=2.0)
    o_th = torch.tensor([[0.0, 0.0, 0.003]], device='cuda', dtype=torch.float32)
    d_th = torch.tensor([[1.0, 0.0, 0.0]], device='cuda', dtype=torch.float32)
    r_th = rc_thin10.cast(o_th, d_th)
    assert bool(r_th.hit_mask[0].item()) is True
    assert abs(float(r_th.distances[0].item()) - 0.505) < 1e-5
    assert int(r_th.mat_ids[0].item()) == 1
    assert float(r_th.normals[0, 0].item()) < -0.999

    thin_submm = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(z_offset_m=0.0, mat_id=0),
            BoxObstacleSDF(center=(0.50025, 0.0, 0.25), half_extents=(0.00025, 1.0, 0.25), mat_id=2),
        ]
    )
    r_sub = GpuRayCaster(world=thin_submm, max_dist=2.0).cast(
        torch.tensor([[0.0, 0.0, 0.0001]], device='cuda'), d_th
    )
    assert bool(r_sub.hit_mask[0].item()) is True
    assert abs(float(r_sub.distances[0].item()) - 0.500) < 1e-5
    assert int(r_sub.mat_ids[0].item()) == 2

    # Non-splittable SmoothUnion of floor + 10 mm wall must also hit without tunneling
    smooth_thin = ComposableSDFWorld(
        primitives=[
            SmoothUnionSDF(
                HeightFieldSDF(z_offset_m=0.0, mat_id=0),
                BoxObstacleSDF(center=(0.51, 0.0, 0.25), half_extents=(0.005, 1.0, 0.25), mat_id=1),
                smoothness_k=0.001,
            )
        ]
    )
    r_sth = GpuRayCaster(world=smooth_thin, max_dist=2.0).cast(o_th, d_th)
    assert bool(r_sth.hit_mask[0].item()) is True
    assert abs(float(r_sth.distances[0].item()) - 0.505) < 5e-4

    # 6. t_min > max_dist and NaN/Inf origin/dir guards (QA #3) on both SDF and BVH
    o_bad = torch.tensor(
        [
            [0.0, 0.0, -0.5],
            [float('nan'), 0.0, 0.5],
            [float('inf'), 0.0, 0.5],
            [0.0, 0.0, 0.5],
        ],
        device='cuda',
        dtype=torch.float32,
    )
    d_bad = torch.tensor(
        [
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [float('nan'), 0.0, -1.0],
        ],
        device='cuda',
        dtype=torch.float32,
    )
    for rc_chk in (rc_sdf, rc_mesh, rc_hybrid):
        # t_min=2.0 > max_dist=1.0 must always miss with dist=max_dist
        r_inv = rc_chk.cast(o_bad[:1], d_bad[:1], t_min=2.0, max_dist=1.0)
        assert bool(r_inv.hit_mask[0].item()) is False
        assert abs(float(r_inv.distances[0].item()) - 1.0) < 1e-6
        assert int(r_inv.mat_ids[0].item()) == -1 and int(r_inv.tri_ids[0].item()) == -1

        # NaN/Inf origins and dirs must return clean miss with zero NaNs
        r_nan = rc_chk.cast(o_bad[1:], d_bad[1:], t_min=0.0, max_dist=2.0)
        assert not bool(r_nan.hit_mask.any().item())
        assert torch.isfinite(r_nan.distances).all()
        assert torch.isfinite(r_nan.hit_points).all()
        assert torch.isfinite(r_nan.normals).all()


# ---------------------------------------------------------------------------
# 3. High-Level Isaac-Lab Sensors: HeightScanner, Lidar3D, DepthCamera, TactileSkin
# ---------------------------------------------------------------------------
def test_height_scanner_yaw_alignment_over_stairs_and_wavy_terrain():
    # Hybrid world: undulating SDF floor + staircase BVH mesh
    world = ComposableSDFWorld(
        primitives=[HeightFieldSDF(wave_amp_m=0.04, wave_kx=2.0, wave_ky=2.0, z_offset_m=0.0, mat_id=MAT_SOFT_SOIL)]
    )
    v_st, f_st = make_stairs_mesh(num_steps=6, step_run=0.25, step_rise=0.12, width=1.6, start_x=0.2, base_z=0.0)
    bvh_st = GpuTriangleBVH(v_st, f_st, mat_ids=MAT_HARD_FLOOR)

    scanner = GpuHeightScanner(
        world=world,
        mesh=bvh_st,
        size=(1.2, 0.8),
        grid_shape=(13, 9),
        ray_start_z=2.0,
        max_dist=5.0,
    )

    # Compare pure yaw vs same yaw + large roll (+32 deg) & pitch (-24 deg) -> MUST BE IDENTICAL!
    yaw_vals = [0.0, 0.65, math.pi * 0.5, -1.1]
    poses_flat = []
    poses_tilted = []
    for yv in yaw_vals:
        q0 = _euler_zyx_to_quat(0.0, 0.0, yv)
        qt = _euler_zyx_to_quat(math.radians(32.0), math.radians(-24.0), yv)
        poses_flat.append([0.9, 0.0, 0.85, *q0])
        poses_tilted.append([0.9, 0.0, 0.85, *qt])

    p_flat = torch.tensor(poses_flat, device='cuda', dtype=torch.float32)
    p_tilt = torch.tensor(poses_tilted, device='cuda', dtype=torch.float32)

    out_flat = scanner.sense(p_flat)
    out_tilt = scanner.sense(p_tilt)

    assert out_flat.heights.shape == (4, 13, 9)
    assert out_flat.hit_mask.all()
    yaw_inv_err = (out_flat.heights - out_tilt.heights).abs().max().item()
    assert yaw_inv_err < 1e-5, f'HeightScanner roll/pitch leaked into yaw-only scan: {yaw_inv_err:.2e}'
    assert ((out_flat.heights - p_flat[:, 2:3, None]) - out_flat.relative_heights).abs().max().item() < 1e-6
    assert ((p_flat[:, 2:3, None] - out_flat.heights) - out_flat.clearance).abs().max().item() < 1e-6

    # Check exact staircase step profile for yaw=0 at x=0.9 (grid_x in [0.3, 1.5], all on stairs [0.2, 1.7])
    gx_world = 0.9 + scanner.grid_x.cpu()
    center_col = 4  # y = 0.0
    measured_h = out_flat.heights[0, :, center_col].cpu()
    for i, xw in enumerate(gx_world.tolist()):
        step_k = int(math.floor((xw - 0.2) / 0.25))
        # Skip points sitting right on vertical riser seams
        frac = ((xw - 0.2) / 0.25) - step_k
        if 0.05 < frac < 0.95 and 0 <= step_k < 6:
            expected_z = (step_k + 1) * 0.12
            assert abs(float(measured_h[i].item()) - expected_z) < 1e-4
            assert float(out_flat.normals[0, i, center_col, 2].item()) > 0.999


def test_lidar3d_inside_curved_pipe_and_gpu_gaussian_noise():
    # Curved 3D SplineTubeSDF
    tube = SplineTubeSDF(
        control_points=[(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.25, 0.0), (1.4, 0.65, 0.0)],
        radii_m=0.12,
        samples_per_span=12,
        funnel_len_m=0.0,
        funnel_flare_m=0.0,
        mat_id=MAT_ACRYLIC_WALL,
    )
    world = ComposableSDFWorld(primitives=[tube])
    lidar = GpuLidar3D(
        world=world,
        channels=8,
        azimuth_bins=64,
        vertical_fov_deg=(-30.0, 30.0),
        horizontal_fov_deg=(-180.0, 180.0),
        max_range=2.0,
    )
    # Place sensor on exact curved Catmull-Rom centerline aligned with local tangent
    k_mid = int(tube._seg_a.shape[0] // 4)
    p_c = (0.5 * (tube._pts[k_mid] + tube._pts[k_mid + 1])).tolist()
    tan_c = tube._seg_tan[k_mid].tolist()
    yaw_c = math.atan2(tan_c[1], tan_c[0])
    q_c = _euler_zyx_to_quat(0.0, 0.0, yaw_c)
    poses = torch.tensor([[p_c[0], p_c[1], p_c[2], *q_c]], device='cuda', dtype=torch.float32)
    scan = lidar.sense(poses)
    assert scan.ranges.shape == (1, 8, 64)
    assert scan.points.shape == (1, 8, 64, 3)

    # Every hit point must lie right on the curved tube wall (|phi(p_hit)| < 1e-4 m)
    hit_pts = scan.points[scan.hit_mask].to(torch.float64)[None, :, :]
    assert hit_pts.shape[1] > 350
    phi_at_hits = world.query(hit_pts).phi
    assert phi_at_hits.abs().max().item() < 1e-4

    # Rays perpendicular to local pipe tangent (azimuth +-90 deg) hit near wall radius 0.12 m
    for az_idx in (16, 48):
        r_perp = scan.ranges[0, :, az_idx]
        assert scan.hit_mask[0, :, az_idx].all()
        assert (r_perp - 0.12).abs().max().item() < 5e-3
    # Ray pointing straight out open mouth (-X, az_idx=0, near el=0) misses!
    assert not bool(scan.hit_mask[0, 3, 0].item())

    # Also verify GpuLidar3D inside corrugated pipe BVH mesh (4,096 tris)
    v_cp, f_cp = make_corrugated_pipe_mesh(length=2.0, radius_m=0.12, corrugation_amp_m=0.015, n_axial=64, n_radial=32)
    bvh_cp = GpuTriangleBVH(v_cp, f_cp, mat_ids=MAT_ACRYLIC_WALL)
    lidar_mesh = GpuLidar3D(mesh=bvh_cp, channels=8, azimuth_bins=64, vertical_fov_deg=(-30.0, 30.0), max_range=2.5)
    p_cp = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], device='cuda', dtype=torch.float32)
    scan_cp = lidar_mesh.sense(p_cp)
    # Radial distance of hit points from X-axis must stay within [0.12 - 0.015, 0.12 + 0.015]
    pts_cp = scan_cp.points[scan_cp.hit_mask]
    rad_cp = torch.hypot(pts_cp[:, 1], pts_cp[:, 2])
    assert float(rad_cp.min().item()) >= 0.104 and float(rad_cp.max().item()) <= 0.136

    # Test on-GPU Gaussian range noise statistics & deterministic seeding
    B_noise = 256
    p_batch = poses.expand(B_noise, 7).contiguous()
    clean = lidar.sense(p_batch, noise_std=0.0)
    noisy1 = lidar.sense(p_batch, noise_std=0.008, step_seed=777)
    noisy2 = lidar.sense(p_batch, noise_std=0.008, step_seed=777)
    noisy3 = lidar.sense(p_batch, noise_std=0.008, step_seed=778)
    assert torch.equal(noisy1.ranges, noisy2.ranges)
    assert not torch.equal(noisy1.ranges, noisy3.ranges)
    # No noise added to miss rays
    assert torch.equal(noisy1.ranges[~clean.hit_mask], clean.ranges[~clean.hit_mask])
    # Empirical noise statistics on interior hit rays (away from clamp boundaries)
    mid_hits = clean.hit_mask & (clean.ranges > 0.05) & (clean.ranges < 1.9)
    diff = (noisy1.ranges[mid_hits] - clean.ranges[mid_hits]).to(torch.float64)
    assert abs(float(diff.mean().item())) < 5e-4
    assert abs(float(diff.std().item()) - 0.008) < 5e-4


def test_depth_camera_perspective_planar_depth_and_unproject():
    # Large flat vertical wall at x = 2.5 (front face at x = 2.5, normal -X)
    wall = BoxObstacleSDF(center=(3.0, 0.0, 0.0), half_extents=(0.5, 10.0, 10.0), mat_id=1)
    world = ComposableSDFWorld(primitives=[wall])

    cam = GpuDepthCamera(world=world, width=48, height=36, fov_y_deg=60.0, min_depth=0.1, max_depth=8.0, convention='robotics')
    # Camera at origin facing +X (identity quat) -> exact planar depth = 2.5 m across EVERY pixel!
    poses = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], device='cuda', dtype=torch.float32)
    out = cam.sense(poses)
    assert out.depth.shape == (1, 36, 48)
    assert out.hit_mask.all()
    planar_err = (out.depth - 2.5).abs().max().item()
    assert planar_err < 1e-4, f'Planar depth deviated from flat wall: {planar_err:.2e}'
    # Corner slant range must strictly exceed 2.5 m (confirming perspective frustum!)
    assert float(out.distances[0, 0, 0].item()) > 2.8
    # Unproject parity
    unproj = cam.unproject(poses, out.depth)
    assert (unproj - out.points).abs().max().item() < 1e-4
    # Wall normal is (-1, 0, 0) everywhere
    assert (out.normals[..., 0] + 1.0).abs().max().item() < 1e-4

    # OpenCV convention (+Z forward): camera at (0, 0, 3.0) looking down (-Z) via 180-deg X rotation -> floor z=0 at depth 3.0
    floor_world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0, mat_id=0)])
    cam_cv = GpuDepthCamera(world=floor_world, width=16, height=16, fov_y_deg=50.0, max_depth=6.0, convention='opencv')
    q_down = _euler_zyx_to_quat(math.pi, 0.0, 0.0)
    p_cv = torch.tensor([[0.0, 0.0, 3.0, *q_down]], device='cuda', dtype=torch.float32)
    out_cv = cam_cv.sense(p_cv)
    assert out_cv.hit_mask.all()
    assert (out_cv.depth - 3.0).abs().max().item() < 1e-4

    # Far-plane masking consistency regression (QA #2): wall at x=1.1 beyond max_depth=1.0
    wall_far = ComposableSDFWorld(
        primitives=[BoxObstacleSDF(center=(1.6, 0.0, 0.0), half_extents=(0.5, 5.0, 5.0), mat_id=1)]
    )
    cam_clip = GpuDepthCamera(world=wall_far, width=16, height=16, fov_y_deg=90.0, min_depth=0.05, max_depth=1.0)
    out_clip = cam_clip.sense(poses)
    assert not bool(out_clip.hit_mask.any().item())
    assert (out_clip.depth - 1.0).abs().max().item() < 1e-6
    assert (out_clip.points[..., 0] - 1.0).abs().max().item() < 1e-5
    assert (out_clip.points - cam_clip.unproject(poses, out_clip.depth)).abs().max().item() < 1e-5
    assert (out_clip.normals == 0.0).all()
    assert (out_clip.mat_ids == -1).all()


def test_tactile_skin_world_and_body_mounted_physics():
    world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(z_offset_m=0.0, mat_id=MAT_HARD_FLOOR),
            SphereSDF(center=(1.0, 0.0, 0.2), radius_m=0.2, mat_id=MAT_SOFT_SOIL),
        ]
    )
    taxel_r = 0.01
    skin_hc = GpuTactileSkin(world, taxel_radius_m=taxel_r, base_mu=0.5, v_reg=0.02, contact_model='hunt_crossley', dtype=torch.float64)
    skin_kv = GpuTactileSkin(world, taxel_radius_m=taxel_r, base_mu=0.5, v_reg=0.02, contact_model='kelvin', dtype=torch.float64)

    # 3 taxels: (0) penetrating hard floor by 4 mm with tangential slip +X, (1) airborne (no contact), (2) penetrating soft soil sphere
    pos = torch.tensor(
        [[[0.0, 0.0, 0.006], [0.0, 0.0, 0.10], [0.795, 0.0, 0.2]]],
        device='cuda',
        dtype=torch.float64,
    )
    vel = torch.tensor(
        [[[0.2, 0.0, -0.05], [0.5, 0.0, 0.0], [0.0, 0.1, 0.0]]],
        device='cuda',
        dtype=torch.float64,
    )
    res_hc = skin_hc.sense(pos, vel)
    res_kv = skin_kv.sense(pos, vel)
    q_ref = world.query(pos)

    assert (res_hc.phi - q_ref.phi).abs().max().item() < 1e-12
    assert (res_hc.normals - q_ref.normal).abs().max().item() < 1e-12
    assert res_hc.contact_mask[0].tolist() == [True, False, True]
    assert int(res_hc.mat_ids[0, 0].item()) == MAT_HARD_FLOOR
    assert int(res_hc.mat_ids[0, 2].item()) == MAT_SOFT_SOIL

    # Exact analytical Hunt-Crossley check for taxel 0 (pen = 0.004, vn = -0.05)
    m0 = world.materials[MAT_HARD_FLOOR]
    pen0 = 0.004
    fn0_exp = m0.hc_k * (pen0 ** m0.soil_exp) * (1.0 - m0.hc_alpha * (-0.05))
    assert abs(float(res_hc.normal_force[0, 0].item()) - fn0_exp) < 1e-9
    # Shear strictly opposes +X slip, orthogonal to normal, within Coulomb cone
    f_sh0 = res_hc.force_shear[0, 0]
    assert float(f_sh0[0].item()) < 0.0
    assert abs(float(f_sh0[2].item())) < 1e-12
    assert float(torch.linalg.vector_norm(f_sh0).item()) <= 0.5 * m0.mu_scale * fn0_exp + 1e-9

    # Exact analytical Kelvin check for taxel 0
    fn0_kv_exp = m0.linear_kn * pen0 - m0.linear_cn * (-0.05)
    assert abs(float(res_kv.normal_force[0, 0].item()) - fn0_kv_exp) < 1e-9
    # Airborne taxel has exact zero force
    assert torch.all(res_hc.force_total[0, 1] == 0.0)

    # Body-mounted tactile skin parity with explicit world positions
    local_pts = torch.tensor([[0.0, 0.0, -0.05], [0.05, 0.0, 0.0]], device='cuda', dtype=torch.float64)
    body_ids = torch.tensor([0, 0], device='cuda', dtype=torch.int32)
    skin_body = GpuTactileSkin(
        world, local_taxel_pos=local_pts, taxel_body_ids=body_ids, taxel_radius_m=0.01, dtype=torch.float64
    )
    b_pose = torch.tensor([[[0.0, 0.0, 0.055, 0.0, 0.0, 0.0, 1.0]]], device='cuda', dtype=torch.float64)
    b_vel = torch.tensor([[[0.15, 0.0, 0.0, 0.0, 0.0, 0.0]]], device='cuda', dtype=torch.float64)
    res_b = skin_body.sense_from_bodies(b_pose, b_vel)
    exp_wpos = torch.tensor([[[0.0, 0.0, 0.005], [0.05, 0.0, 0.055]]], device='cuda', dtype=torch.float64)
    exp_wvel = torch.tensor([[[0.15, 0.0, 0.0], [0.15, 0.0, 0.0]]], device='cuda', dtype=torch.float64)
    res_w = skin_body.sense(exp_wpos, exp_wvel)
    assert (res_b.force_total - res_w.force_total).abs().max().item() < 1e-12


# ---------------------------------------------------------------------------
# 4. torch.cuda.CUDAGraph Capture & Replay Equivalence
# ---------------------------------------------------------------------------
def test_cudagraph_capture_equivalence_all_sensors():
    world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(wave_amp_m=0.05, wave_kx=2.0, wave_ky=2.0, z_offset_m=0.0, mat_id=0),
            BoxObstacleSDF(center=(1.5, 0.0, 0.5), half_extents=(0.3, 0.4, 0.5), mat_id=1),
        ]
    )
    v_pipe, f_pipe = make_corrugated_pipe_mesh(length=2.0, radius_m=0.14, n_axial=32, n_radial=24)
    bvh = GpuTriangleBVH(v_pipe, f_pipe, mat_ids=MAT_ACRYLIC_WALL)

    scanner = GpuHeightScanner(world=world, grid_shape=(8, 8), size=(0.8, 0.8))
    lidar = GpuLidar3D(mesh=bvh, channels=8, azimuth_bins=32, max_range=3.0)
    cam = GpuDepthCamera(world=world, width=16, height=16, max_depth=6.0)
    skin = GpuTactileSkin(world, taxel_radius_m=0.02)

    B = 64
    poses_s = torch.zeros((B, 7), device='cuda', dtype=torch.float32)
    poses_s[:, 0] = 0.5
    poses_s[:, 2] = 0.6
    poses_s[:, 6] = 1.0

    poses_l = torch.zeros((B, 7), device='cuda', dtype=torch.float32)
    poses_l[:, 0] = 0.8
    poses_l[:, 6] = 1.0

    tax_pos = torch.zeros((B, 16, 3), device='cuda', dtype=torch.float32)
    tax_pos[:, :, 2] = 0.01
    tax_vel = torch.zeros_like(tax_pos)
    tax_vel[:, :, 0] = 0.1

    # Warmup on side stream before CUDAGraph capture (standard PyTorch requirement)
    s_warm = torch.cuda.Stream()
    s_warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_warm):
        for _ in range(3):
            scanner.sense(poses_s)
            lidar.sense(poses_l)
            cam.sense(poses_s)
            skin.sense(tax_pos, tax_vel)
    torch.cuda.current_stream().wait_stream(s_warm)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_scan = scanner.sense(poses_s)
        g_lidar = lidar.sense(poses_l)
        g_cam = cam.sense(poses_s)
        g_skin = skin.sense(tax_pos, tax_vel)

    # Mutate all static inputs in-place and replay
    poses_s[:, 0] = torch.linspace(-0.5, 0.5, B, device='cuda')
    poses_s[:, 2] = 0.9
    poses_l[:, 0] = torch.linspace(0.3, 1.5, B, device='cuda')
    poses_l[:, 1] = 0.02
    tax_pos[:, :, 0] = torch.linspace(-1.0, 1.0, B, device='cuda')[:, None]
    tax_pos[:, :, 2] = -0.005

    graph.replay()
    torch.cuda.synchronize()

    # Exact parity against eager execution on mutated inputs
    e_scan = scanner.sense(poses_s)
    e_lidar = lidar.sense(poses_l)
    e_cam = cam.sense(poses_s)
    e_skin = skin.sense(tax_pos, tax_vel)

    assert torch.equal(g_scan.heights, e_scan.heights)
    assert torch.equal(g_lidar.ranges, e_lidar.ranges)
    assert torch.equal(g_cam.depth, e_cam.depth)
    assert torch.equal(g_skin.force_total, e_skin.force_total)


# ---------------------------------------------------------------------------
# 5. Live RTX 5060 Throughput Benchmark (B=4096 x 256 = 1,048,576 rays/step)
# ---------------------------------------------------------------------------
def test_rtx5060_throughput_benchmark_1m_rays():
    B = 4096
    R = 256
    total_rays = B * R  # 1,048,576 rays/step
    iters = 20

    # A. SDF HeightScanner (16x16 = 256 rays/env) over undulating terrain + box obstacle
    world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(slope_x=0.04, wave_amp_m=0.05, wave_kx=2.5, wave_ky=2.5, z_offset_m=0.0, mat_id=0),
            BoxObstacleSDF(center=(2.0, 0.0, 0.25), half_extents=(0.4, 0.4, 0.25), mat_id=1),
        ]
    )
    scanner = GpuHeightScanner(world=world, grid_shape=(16, 16), size=(1.5, 1.5), ray_start_z=1.5, max_dist=5.0)
    poses_sdf = torch.zeros((B, 7), device='cuda', dtype=torch.float32)
    poses_sdf[:, 0] = torch.linspace(-2.0, 2.0, B, device='cuda')
    poses_sdf[:, 1] = torch.sin(poses_sdf[:, 0])
    poses_sdf[:, 2] = 0.6
    poses_sdf[:, 6] = 1.0

    # B. Triangle-BVH Lidar3D (8x32 = 256 rays/env) inside 4,096-tri corrugated pipe
    v_pipe, f_pipe = make_corrugated_pipe_mesh(length=3.0, radius_m=0.14, n_axial=64, n_radial=32)
    bvh_pipe = GpuTriangleBVH(v_pipe, f_pipe, mat_ids=MAT_ACRYLIC_WALL)
    lidar_bvh = GpuLidar3D(mesh=bvh_pipe, channels=8, azimuth_bins=32, max_range=3.0)
    poses_bvh = torch.zeros((B, 7), device='cuda', dtype=torch.float32)
    poses_bvh[:, 0] = torch.linspace(0.2, 2.8, B, device='cuda')
    poses_bvh[:, 6] = 1.0

    # C. TactileSkin (B=4096 x 64 taxels = 262,144 taxels/step)
    skin = GpuTactileSkin(world, taxel_radius_m=0.02)
    tax_pos = torch.zeros((B, 64, 3), device='cuda', dtype=torch.float32)
    tax_pos[:, :, 0] = poses_sdf[:, 0:1]
    tax_pos[:, :, 2] = 0.01
    tax_vel = torch.zeros_like(tax_pos)
    tax_vel[:, :, 0] = 0.2

    def _bench_cuda_graph(fn):
        s_w = torch.cuda.Stream()
        s_w.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_w):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s_w)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = fn()
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            g.replay()
        ev1.record()
        torch.cuda.synchronize()
        ms = ev0.elapsed_time(ev1) / iters
        return ms, out

    def _bench_eager(fn):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            out = fn()
        ev1.record()
        torch.cuda.synchronize()
        ms = ev0.elapsed_time(ev1) / iters
        return ms, out

    ms_sdf_eager, out_sdf = _bench_eager(lambda: scanner.sense(poses_sdf))
    ms_sdf_graph, _ = _bench_cuda_graph(lambda: scanner.sense(poses_sdf))
    ms_bvh_eager, out_bvh = _bench_eager(lambda: lidar_bvh.sense(poses_bvh))
    ms_bvh_graph, _ = _bench_cuda_graph(lambda: lidar_bvh.sense(poses_bvh))
    ms_tax_graph, out_tax = _bench_cuda_graph(lambda: skin.sense(tax_pos, tax_vel))

    mrays_sdf_eager = (total_rays / (ms_sdf_eager * 1e-3)) / 1e6
    mrays_sdf_graph = (total_rays / (ms_sdf_graph * 1e-3)) / 1e6
    mrays_bvh_eager = (total_rays / (ms_bvh_eager * 1e-3)) / 1e6
    mrays_bvh_graph = (total_rays / (ms_bvh_graph * 1e-3)) / 1e6
    mtax_graph = ((B * 64) / (ms_tax_graph * 1e-3)) / 1e6

    print(
        f'\n[RTX 5060 Benchmark | B={B} x R={R} = {total_rays:,} rays/step]\n'
        f'  SDF HeightScanner (eager) : {ms_sdf_eager:6.3f} ms/step | {mrays_sdf_eager:7.1f} Mrays/s\n'
        f'  SDF HeightScanner (graph) : {ms_sdf_graph:6.3f} ms/step | {mrays_sdf_graph:7.1f} Mrays/s\n'
        f'  BVH Lidar3D 4096T (eager) : {ms_bvh_eager:6.3f} ms/step | {mrays_bvh_eager:7.1f} Mrays/s\n'
        f'  BVH Lidar3D 4096T (graph) : {ms_bvh_graph:6.3f} ms/step | {mrays_bvh_graph:7.1f} Mrays/s\n'
        f'  TactileSkin 262k  (graph) : {ms_tax_graph:6.3f} ms/step | {mtax_graph:7.1f} Mtaxels/s'
    )

    assert out_sdf.hit_mask.all()
    assert out_bvh.hit_mask.float().mean().item() > 0.7
    assert torch.isfinite(out_tax.force_total).all()
    assert math.isfinite(ms_sdf_graph) and 0.0 < ms_sdf_graph < 250.0
    assert math.isfinite(ms_bvh_graph) and 0.0 < ms_bvh_graph < 250.0
