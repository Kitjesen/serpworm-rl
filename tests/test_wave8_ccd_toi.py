"""Tests for Wave 8: GPU Continuous Collision Detection (CCD & TOI) Solver."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from flexgraph.collision.ccd_gpu import CcdResult, GpuCcdSolver, is_gpu_ccd_available
from flexgraph.collision.shapes import TriangleMeshShape
from flexgraph.sdf_world import (
    BoxObstacleSDF,
    CapsuleSDF,
    ComposableSDFWorld,
    CylinderSDF,
    DifferenceSDF,
    GridHeightFieldSDF,
    HeightFieldSDF,
    SmoothUnionSDF,
    SphereSDF,
    UnionSDF,
)
from flexgraph.sensors.bvh import GpuTriangleBVH, make_box_mesh, make_stairs_mesh

pytestmark = pytest.mark.skipif(not is_gpu_ccd_available(), reason='CUDA + NVRTC required')

DEVICE = 'cuda'


def _analytical_sphere_pair_toi(
    a0: np.ndarray, a1: np.ndarray, ra: float,
    b0: np.ndarray, b1: np.ndarray, rb: float,
) -> tuple[bool, float]:
    p = a0 - b0
    v = (a1 - a0) - (b1 - b0)
    r = ra + rb
    c = float(np.dot(p, p) - r * r)
    if c <= 0.0:
        return True, 0.0
    a = float(np.dot(v, v))
    b = float(np.dot(p, v))
    if a <= 1e-30 or b >= 0.0:
        return False, 1.0
    disc = b * b - a * c
    if disc < 0.0:
        return False, 1.0
    t = c / (-b + math.sqrt(disc))
    if 0.0 <= t <= 1.0:
        return True, t
    return False, 1.0


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_ccd_swept_sphere_vs_sdf_thin_plate_and_primitives(dtype: torch.dtype) -> None:
    """Zero tunneling on a 2 mm thin BoxObstacleSDF at 50 m/s (1 m step) + Box/Sphere/Capsule/Cylinder."""
    tol = 1e-6 if dtype == torch.float32 else 1e-11
    world = ComposableSDFWorld([
        BoxObstacleSDF(center=(0.0, 0.0, 0.0), half_extents=(1.0, 1.0, 0.001)),
        SphereSDF(center=(3.0, 0.0, 0.0), radius_m=0.25),
        CapsuleSDF(point_a=(6.0, -0.5, 0.0), point_b=(6.0, 0.5, 0.0), radius_m=0.1),
        CylinderSDF(center=(9.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), radius_m=0.2, half_height_m=0.3),
    ])
    solver = GpuCcdSolver(world, dtype=dtype, device=DEVICE)

    # Batch [B=2, N=4]
    x0 = torch.tensor([
        [
            [0.0, 0.0, +0.5],    # 2 mm plate head-on (r=0.05 -> toi=0.449)
            [0.0, 0.0, +0.5],    # 2 mm plate zero-radius ray-like sweep (r=0.0 -> toi=0.499)
            [3.0, 0.0, +1.0],    # sphere head-on (r=0.05, R=0.25 -> z=0.30 -> toi=0.7)
            [0.0, 0.0, +0.02],   # already penetrating plate (phi=0.019 <= r=0.05 -> toi=0)
        ],
        [
            [6.0, 0.0, +0.6],    # capsule cylinder body (r=0.05, R=0.1 -> z=0.15 -> toi=0.45/0.8=0.5625)
            [9.0, 0.0, +0.8],    # cylinder cap (z=0.3, r=0.05 -> z=0.35 -> toi=0.45/1.0=0.45)
            [0.0, 0.0, +0.5],    # miss above plate (z0=0.5 -> z1=0.1, r=0.05, clearance=0.049)
            [3.0, 0.0, +0.20],   # penetrating sphere (phi=-0.05 <= r=0.05 -> toi=0)
        ],
    ], dtype=dtype, device=DEVICE)
    x1 = torch.tensor([
        [
            [0.0, 0.0, -0.5],
            [0.0, 0.0, -0.5],
            [3.0, 0.0, +0.0],
            [0.0, 0.0, -0.5],
        ],
        [
            [6.0, 0.0, -0.2],
            [9.0, 0.0, -0.2],
            [0.0, 0.0, +0.1],
            [3.0, 0.0, -0.2],
        ],
    ], dtype=dtype, device=DEVICE)
    r = torch.tensor([
        [0.05, 0.0, 0.05, 0.05],
        [0.05, 0.05, 0.05, 0.05],
    ], dtype=dtype, device=DEVICE)

    res = solver.swept_sphere_vs_sdf(x0, x1, r)
    assert isinstance(res, CcdResult)
    assert res.hit.shape == (2, 4) and res.hit.dtype == torch.bool
    assert res.toi.shape == (2, 4) and res.toi.dtype == dtype
    assert res.point.shape == (2, 4, 3) and res.normal.shape == (2, 4, 3)

    expected_hit = torch.tensor([[True, True, True, True], [True, True, False, True]], device=DEVICE)
    assert torch.equal(res.hit, expected_hit)

    expected_toi = torch.tensor([
        [0.449, 0.499, 0.70, 0.0],
        [0.5625, 0.45, 1.0, 0.0],
    ], dtype=dtype, device=DEVICE)
    assert torch.allclose(res.toi, expected_toi, atol=tol, rtol=0.0)

    # Check contact points and normals
    assert torch.allclose(res.point[0, 0], torch.tensor([0.0, 0.0, 0.001], dtype=dtype, device=DEVICE), atol=tol)
    assert torch.allclose(res.normal[0, 0], torch.tensor([0.0, 0.0, 1.0], dtype=dtype, device=DEVICE), atol=tol)
    assert torch.allclose(res.point[0, 1], torch.tensor([0.0, 0.0, 0.001], dtype=dtype, device=DEVICE), atol=tol)
    assert torch.allclose(res.point[0, 2], torch.tensor([3.0, 0.0, 0.25], dtype=dtype, device=DEVICE), atol=tol)
    assert torch.allclose(res.normal[0, 2], torch.tensor([0.0, 0.0, 1.0], dtype=dtype, device=DEVICE), atol=tol)

    # Initial penetration check: point = x0 - phi0 * normal
    q0 = world.query(x0[0:1, 3:4].double())
    exp_pt0 = x0[0, 3] - q0.phi[0, 0].to(dtype) * q0.normal[0, 0].to(dtype)
    assert torch.allclose(res.point[0, 3], exp_pt0, atol=tol)
    assert torch.allclose(res.normal[0, 3], q0.normal[0, 0].to(dtype), atol=tol)

    # Miss case normal == 0
    assert torch.allclose(res.normal[1, 2], torch.zeros(3, dtype=dtype, device=DEVICE), atol=1e-12)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_ccd_swept_sphere_vs_sdf_heightfields(dtype: torch.dtype) -> None:
    """Verify HeightFieldSDF (flat sloped + wavy) and GridHeightFieldSDF (bilinear & bicubic) sweeps."""
    tol_analytic = 1e-6 if dtype == torch.float32 else 1e-11
    tol_surf = 5e-6 if dtype == torch.float32 else 1e-10

    # 1. Flat sloped HeightFieldSDF: exact analytical TOI
    hf_flat = HeightFieldSDF(slope_x=0.25, slope_y=-0.1, z_offset_m=0.1)
    world_flat = ComposableSDFWorld([hf_flat])
    solver = GpuCcdSolver(dtype=dtype, device=DEVICE)

    x0 = torch.tensor([[[0.4, 0.2, 1.0], [1.0, 0.0, 1.0]]], dtype=dtype, device=DEVICE)
    x1 = torch.tensor([[[1.2, -0.4, -0.2], [1.0, 0.0, 0.5]]], dtype=dtype, device=DEVICE)
    r = 0.05
    res_flat = solver.swept_sphere_vs_sdf(x0, x1, r, world=world_flat)

    # Exact linear root in SDF frame
    q_init = hf_flat.query(x0.double())
    d_vec = (x1 - x0).double()
    vn = (d_vec * q_init.normal).sum(-1)
    t_exp = ((q_init.phi - r) / (-vn)).clamp(0.0, 1.0)
    hit_exp = (q_init.phi <= r) | ((vn < 0.0) & (((q_init.phi - r) / (-vn)) <= 1.0))
    assert torch.equal(res_flat.hit, hit_exp)
    assert torch.allclose(res_flat.toi, torch.where(hit_exp, t_exp, torch.ones_like(t_exp)).to(dtype), atol=tol_analytic)
    assert torch.allclose(res_flat.normal[0, 0], q_init.normal[0, 0].to(dtype), atol=tol_analytic)

    # 2. Wavy HeightFieldSDF
    hf_wave = HeightFieldSDF(slope_x=0.1, wave_amp_m=0.04, wave_kx=3.5, wave_ky=2.0, z_offset_m=0.0)
    world_wave = ComposableSDFWorld([hf_wave])
    xw0 = torch.tensor([
        [-0.5, 0.1, 0.8],
        [0.2, -0.3, 0.9],
        [0.0, 0.0, 0.5],
    ], dtype=dtype, device=DEVICE)
    xw1 = torch.tensor([
        [0.5, -0.2, -0.3],
        [0.8, 0.4, -0.2],
        [0.0, 0.0, 0.25],  # miss
    ], dtype=dtype, device=DEVICE)
    res_wave = solver.swept_sphere_vs_sdf(xw0, xw1, r, world=world_wave)
    assert res_wave.hit.tolist() == [True, True, False]
    assert res_wave.toi[2].item() == pytest.approx(1.0, abs=1e-12)
    x_hit_w = xw0[:2] + res_wave.toi[:2, None] * (xw1[:2] - xw0[:2])
    qw = world_wave.query(x_hit_w[None].double())
    assert float((qw.phi[0] - r).abs().max().item()) < tol_surf
    assert torch.allclose(res_wave.normal[:2], qw.normal[0].to(dtype), atol=1e-5 if dtype == torch.float32 else 1e-9)

    # 3. GridHeightFieldSDF (bilinear and bicubic)
    for interp in ('bilinear', 'bicubic'):
        ghf = GridHeightFieldSDF.from_rough_perlin(
            33, 33, (-1.0, 1.0), (-1.0, 1.0), amplitude=0.05, seed=7, interpolation=interp
        )
        world_grid = ComposableSDFWorld([ghf])
        xg0 = torch.tensor([[-0.4, -0.2, 0.6], [0.3, 0.2, 0.6], [0.0, 0.0, 0.8]], dtype=dtype, device=DEVICE)
        xg1 = torch.tensor([[0.2, 0.3, -0.3], [-0.1, -0.2, -0.2], [0.0, 0.0, 0.4]], dtype=dtype, device=DEVICE)
        res_grid = solver.swept_sphere_vs_sdf(xg0, xg1, r, world=world_grid)
        assert res_grid.hit.tolist() == [True, True, False]
        x_hit_g = xg0[:2] + res_grid.toi[:2, None] * (xg1[:2] - xg0[:2])
        qg = world_grid.query(x_hit_g[None].double())
        assert float((qg.phi[0] - r).abs().max().item()) < tol_surf
        assert torch.allclose(res_grid.normal[:2], qg.normal[0].to(dtype), atol=5e-5 if dtype == torch.float32 else 1e-9)


def test_ccd_swept_sphere_pair_fp64_and_fp32() -> None:
    """Analytical quadratic parity (< 1e-10 in FP64) for head-on, grazing, overlap, and miss."""
    for dtype, toi_tol in ((torch.float64, 1e-12), (torch.float32, 1e-6)):
        solver = GpuCcdSolver(dtype=dtype, device=DEVICE)
        B, M = 2, 3
        a0 = torch.zeros((B, M, 3), dtype=dtype, device=DEVICE)
        a1 = torch.zeros((B, M, 3), dtype=dtype, device=DEVICE)
        b0 = torch.zeros((B, M, 3), dtype=dtype, device=DEVICE)
        b1 = torch.zeros((B, M, 3), dtype=dtype, device=DEVICE)
        ra = torch.full((B, M), 0.1, dtype=dtype, device=DEVICE)
        rb = torch.full((B, M), 0.15, dtype=dtype, device=DEVICE)

        # (0, 0): Head-on symmetric moving spheres -> contact at t = 0.375
        a0[0, 0] = torch.tensor([-1.0, 0.0, 0.0])
        a1[0, 0] = torch.tensor([+1.0, 0.0, 0.0])
        b0[0, 0] = torch.tensor([+1.0, 0.0, 0.0])
        b1[0, 0] = torch.tensor([-1.0, 0.0, 0.0])

        # (0, 1): Grazing 3D oblique hit (impact offset = 0.8 * (ra + rb) = 0.2)
        a0[0, 1] = torch.tensor([-0.6, 0.2, -0.3])
        a1[0, 1] = torch.tensor([+0.9, 0.2, +0.3])
        b0[0, 1] = torch.tensor([+0.7, 0.0, +0.4])
        b1[0, 1] = torch.tensor([-0.5, 0.0, -0.2])

        # (0, 2): Clean miss (passes with offset 0.35 > 0.25)
        a0[0, 2] = torch.tensor([-1.0, 0.35, 0.0])
        a1[0, 2] = torch.tensor([+1.0, 0.35, 0.0])
        b0[0, 2] = torch.tensor([+1.0, 0.0, 0.0])
        b1[0, 2] = torch.tensor([-1.0, 0.0, 0.0])

        # (1, 0): Miss because collision would happen at t > 1.0
        a0[1, 0] = torch.tensor([-2.0, 0.0, 0.0])
        a1[1, 0] = torch.tensor([-1.5, 0.0, 0.0])
        b0[1, 0] = torch.tensor([+2.0, 0.0, 0.0])
        b1[1, 0] = torch.tensor([+1.5, 0.0, 0.0])

        # (1, 1): Initial overlap at t = 0
        a0[1, 1] = torch.tensor([0.1, 0.0, 0.0])
        a1[1, 1] = torch.tensor([1.0, 0.0, 0.0])
        b0[1, 1] = torch.tensor([0.0, 0.0, 0.0])
        b1[1, 1] = torch.tensor([-1.0, 0.0, 0.0])

        # (1, 2): Grazing hit with different radii (ra=0.2, rb=0.3 -> R=0.5, offset=0.4)
        ra[1, 2] = 0.2
        rb[1, 2] = 0.3
        a0[1, 2] = torch.tensor([-1.2, 0.4, 0.0])
        a1[1, 2] = torch.tensor([+0.8, 0.4, 0.0])
        b0[1, 2] = torch.tensor([+0.5, 0.0, 0.0])
        b1[1, 2] = torch.tensor([+0.5, 0.0, 0.0])

        res = solver.swept_sphere_pair(a0, a1, ra, b0, b1, rb)
        assert res.hit.shape == (B, M)

        a0_np, a1_np = a0.cpu().numpy(), a1.cpu().numpy()
        b0_np, b1_np = b0.cpu().numpy(), b1.cpu().numpy()
        ra_np, rb_np = ra.cpu().numpy(), rb.cpu().numpy()

        for i in range(B):
            for j in range(M):
                ehit, etoi = _analytical_sphere_pair_toi(
                    a0_np[i, j], a1_np[i, j], float(ra_np[i, j]),
                    b0_np[i, j], b1_np[i, j], float(rb_np[i, j]),
                )
                assert bool(res.hit[i, j].item()) is ehit
                assert abs(float(res.toi[i, j].item()) - etoi) < toi_tol
                if ehit and etoi > 0.0:
                    t = float(res.toi[i, j].item())
                    ah = a0_np[i, j] + t * (a1_np[i, j] - a0_np[i, j])
                    bh = b0_np[i, j] + t * (b1_np[i, j] - b0_np[i, j])
                    dist = float(np.linalg.norm(ah - bh))
                    assert abs(dist - (float(ra_np[i, j]) + float(rb_np[i, j]))) < toi_tol
                    exp_n = (ah - bh) / dist
                    exp_pt = bh + float(rb_np[i, j]) * exp_n
                    assert np.allclose(res.normal[i, j].cpu().numpy(), exp_n, atol=toi_tol)
                    assert np.allclose(res.point[i, j].cpu().numpy(), exp_pt, atol=toi_tol)
                elif not ehit:
                    assert float(res.toi[i, j].item()) == 1.0
                    assert float(res.normal[i, j].abs().max().item()) == 0.0


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_ccd_swept_sphere_vs_box_translating_and_rotating(dtype: torch.dtype) -> None:
    """Verify moving + rotating OBB CCD TOI, zero thin-plate tunneling, and quaternion orders."""
    tol = 1e-6 if dtype == torch.float32 else 1e-10
    solver = GpuCcdSolver(dtype=dtype, device=DEVICE)

    # Case 0: Translating thin 2 mm box moving down onto stationary sphere (zero tunneling!)
    # Case 1: Rotating elongated box around +Z by 90 deg hitting stationary sphere at (0.5, 0.5, 0)
    # Case 2: Combined translating + rotating box hitting moving sphere
    # Case 3: Miss case
    s0 = torch.tensor([
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.0, 0.8],
        [2.0, 2.0, 0.0],
    ], dtype=dtype, device=DEVICE)
    s1 = torch.tensor([
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.0, -0.2],
        [2.0, 2.0, -1.0],
    ], dtype=dtype, device=DEVICE)
    r = 0.05

    box_x0 = torch.tensor([
        [0.0, 0.0, +0.5],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, -0.4],
        [0.0, 0.0, 0.0],
    ], dtype=dtype, device=DEVICE)
    box_x1 = torch.tensor([
        [0.0, 0.0, -0.5],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, +0.2],
        [0.0, 0.0, 0.0],
    ], dtype=dtype, device=DEVICE)

    half_extents = torch.tensor([
        [1.0, 1.0, 0.001],  # 2 mm plate
        [1.0, 0.1, 0.1],    # rotating arm
        [0.4, 0.4, 0.1],    # translating + rotating slab (Z invariant under Z-rotation!)
        [0.5, 0.5, 0.5],
    ], dtype=dtype, device=DEVICE)

    s45 = math.sin(0.25 * math.pi)
    c45 = math.cos(0.25 * math.pi)
    box_q0 = torch.tensor([
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=dtype, device=DEVICE)
    box_q1 = torch.tensor([
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, s45, c45],  # +90 deg around Z
        [0.0, 0.0, s45, c45],  # +90 deg around Z
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=dtype, device=DEVICE)

    res = solver.swept_sphere_vs_box(s0, s1, r, box_x0, box_q0, box_x1, box_q1, half_extents)
    assert res.hit.tolist() == [True, True, True, False]

    # Case 0: bottom of 2mm box at z_box(t) - 0.001 reaches sphere top z = +0.05 -> 0.5 - t - 0.001 = 0.05 -> t = 0.449
    assert abs(float(res.toi[0].item()) - 0.449) < tol
    assert torch.allclose(res.normal[0], torch.tensor([0.0, 0.0, -1.0], dtype=dtype, device=DEVICE), atol=tol)

    # Case 1: analytical TOI for rotating arm hitting sphere at (0.5, 0.5, 0)
    # y_loc(th) = -0.5 sin(th) + 0.5 cos(th) = 0.1 + 0.05 = 0.15 => th = pi/4 - arcsin(0.15 * sqrt(2))
    th_exp = 0.25 * math.pi - math.asin(0.15 * math.sqrt(2.0))
    t_rot_exp = th_exp / (0.5 * math.pi)
    assert abs(float(res.toi[1].item()) - t_rot_exp) < tol
    # Normal in world frame at th_exp should be box +Y axis rotated by th_exp: (-sin(th_exp), cos(th_exp), 0)
    exp_n1 = torch.tensor([-math.sin(th_exp), math.cos(th_exp), 0.0], dtype=dtype, device=DEVICE)
    assert torch.allclose(res.normal[1], exp_n1, atol=tol)

    # Case 2: Z-rotation leaves top Z face invariant: s_z(t) - (b_z(t) + 0.1) = 0.05
    # (0.8 - 1.0*t) - (-0.4 + 0.6*t + 0.1) = 0.05 => 1.1 - 1.6*t = 0.05 => t = 1.05 / 1.6 = 0.65625
    assert abs(float(res.toi[2].item()) - 0.65625) < tol
    assert torch.allclose(res.normal[2], torch.tensor([0.0, 0.0, 1.0], dtype=dtype, device=DEVICE), atol=tol)

    # Case 3: miss
    assert float(res.toi[3].item()) == 1.0

    # Verify 'wxyz' quaternion convention parity
    q0_wxyz = torch.roll(box_q0, shifts=1, dims=-1)
    q1_wxyz = torch.roll(box_q1, shifts=1, dims=-1)
    res_wxyz = solver.swept_sphere_vs_box(
        s0, s1, r, box_x0, q0_wxyz, box_x1, q1_wxyz, half_extents, quat_order='wxyz'
    )
    assert torch.equal(res_wxyz.hit, res.hit)
    assert torch.allclose(res_wxyz.toi, res.toi, atol=tol)
    assert torch.allclose(res_wxyz.normal, res.normal, atol=tol)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_ccd_swept_sphere_vs_mesh_box_and_ramp(dtype: torch.dtype) -> None:
    """Verify BVH triangle-mesh CCD on make_box_mesh and a sloped ramp GpuTriangleBVH."""
    tol = 2e-6  # GpuTriangleBVH stores vertices in float32
    solver = GpuCcdSolver(dtype=dtype, device=DEVICE)

    # 1. Watertight box mesh
    verts_box, faces_box = make_box_mesh(center=(0.0, 0.0, 0.0), half_extents=(0.5, 0.5, 0.5), device=DEVICE)
    bvh_box = GpuTriangleBVH(verts_box, faces_box, device=DEVICE)

    x0 = torch.tensor([[
        [0.0, 0.0, 1.2],     # hits +Z face at z = 0.6 -> toi = 0.6 / 1.0 = 0.6
        [1.1, 0.0, 0.1],     # hits +X face at x = 0.6 -> toi = 0.5 / 1.0 = 0.5
        [0.55, 0.0, 1.0],    # hits +Z/+X top edge (0.5, 0, 0.5) at z = 0.5 + sqrt(0.1^2 - 0.05^2)
        [0.0, 0.0, 0.55],    # initial overlap at t = 0
        [2.0, 0.0, 1.0],     # miss
    ]], dtype=dtype, device=DEVICE)
    x1 = torch.tensor([[
        [0.0, 0.0, 0.2],
        [0.1, 0.0, 0.1],
        [0.55, 0.0, 0.0],
        [0.0, 0.0, -0.5],
        [2.0, 0.0, -1.0],
    ]], dtype=dtype, device=DEVICE)
    r = 0.1

    res_box = solver.swept_sphere_vs_mesh(x0, x1, r, TriangleMeshShape.from_bvh(bvh_box))
    assert res_box.hit.shape == (1, 5)
    assert res_box.hit[0].tolist() == [True, True, True, True, False]

    edge_z = 0.5 + math.sqrt(0.1 * 0.1 - 0.05 * 0.05)
    exp_t_edge = 1.0 - edge_z
    assert abs(float(res_box.toi[0, 0].item()) - 0.6) < tol
    assert abs(float(res_box.toi[0, 1].item()) - 0.5) < tol
    assert abs(float(res_box.toi[0, 2].item()) - exp_t_edge) < tol
    assert abs(float(res_box.toi[0, 3].item()) - 0.0) < tol
    assert float(res_box.toi[0, 4].item()) == 1.0

    assert torch.allclose(res_box.normal[0, 0], torch.tensor([0.0, 0.0, 1.0], dtype=dtype, device=DEVICE), atol=tol)
    assert torch.allclose(res_box.normal[0, 1], torch.tensor([1.0, 0.0, 0.0], dtype=dtype, device=DEVICE), atol=tol)
    exp_n_edge = torch.tensor([0.05 / 0.1, 0.0, math.sqrt(0.1 * 0.1 - 0.05 * 0.05) / 0.1], dtype=dtype, device=DEVICE)
    assert torch.allclose(res_box.normal[0, 2], exp_n_edge, atol=tol)
    assert torch.allclose(res_box.point[0, 2], torch.tensor([0.5, 0.0, 0.5], dtype=dtype, device=DEVICE), atol=tol)

    # 2. Sloped ramp mesh: z = sx * x (exact representable slope 0.5)
    sx = 0.5
    ramp_v = torch.tensor([
        [-1.0, -1.0, -sx],
        [+1.0, -1.0, +sx],
        [+1.0, +1.0, +sx],
        [-1.0, +1.0, -sx],
    ], dtype=torch.float32, device=DEVICE)
    ramp_f = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32, device=DEVICE)
    bvh_ramp = GpuTriangleBVH(ramp_v, ramp_f, device=DEVICE)

    xr0 = torch.tensor([[-0.25, 0.0, 0.8], [0.0, 0.0, 0.8]], dtype=dtype, device=DEVICE)
    xr1 = torch.tensor([[+0.50, 0.0, -0.4], [0.0, 0.0, 0.3]], dtype=dtype, device=DEVICE)
    r_ramp = 0.1
    res_ramp = solver.swept_sphere_vs_mesh(xr0, xr1, r_ramp, bvh_ramp)
    assert res_ramp.hit.tolist() == [True, False]

    inv_n = 1.0 / math.sqrt(1.0 + sx * sx)
    n_ramp = torch.tensor([-sx * inv_n, 0.0, inv_n], dtype=dtype, device=DEVICE)
    # Plane equation: (x - 0) . n_ramp = r_ramp => x(t) . n_ramp = r_ramp
    d_ramp = xr1[0] - xr0[0]
    t_ramp_exp = float((torch.dot(xr0[0], n_ramp) - r_ramp) / (-torch.dot(d_ramp, n_ramp)))
    assert abs(float(res_ramp.toi[0].item()) - t_ramp_exp) < tol
    assert torch.allclose(res_ramp.normal[0], n_ramp, atol=tol)
    x_hit_r = xr0[0] + res_ramp.toi[0] * d_ramp
    assert torch.allclose(res_ramp.point[0], x_hit_r - r_ramp * n_ramp, atol=tol)


def test_ccd_csg_antipodal_stairs_empty_and_cudagraph() -> None:
    """Verify CSG SDFs, antipodal OBB quaternion SLERP, multi-level stairs BVH, empty batches & CUDAGraph."""
    # 1. CSG (DifferenceSDF + SmoothUnionSDF + UnionSDF) in FP64
    csg_world = ComposableSDFWorld([
        UnionSDF([
            DifferenceSDF(
                BoxObstacleSDF(center=(0.0, 0.0, 0.0), half_extents=(1.0, 1.0, 0.1)),
                SphereSDF(center=(0.0, 0.0, 0.1), radius_m=0.12),
            ),
            DifferenceSDF(
                BoxObstacleSDF(center=(6.0, 0.0, 0.0), half_extents=(1.0, 1.0, 0.1)),
                SphereSDF(center=(6.0, 0.0, 0.1), radius_m=0.35),
            ),
            SmoothUnionSDF(
                SphereSDF(center=(3.0, 0.0, 0.0), radius_m=0.2),
                BoxObstacleSDF(center=(3.2, 0.0, 0.0), half_extents=(0.2, 0.2, 0.2)),
                smoothness_k=0.05,
            ),
        ])
    ])
    solver64 = GpuCcdSolver(csg_world, dtype=torch.float64, device=DEVICE)
    x0_csg = torch.tensor([[0.0, 0.0, 0.5], [3.0, 0.0, 0.8], [6.0, 0.0, 0.5]], dtype=torch.float64, device=DEVICE)
    x1_csg = torch.tensor([[0.0, 0.0, -0.5], [3.0, 0.0, -0.2], [6.0, 0.0, -0.5]], dtype=torch.float64, device=DEVICE)
    res_csg = solver64.swept_sphere_vs_sdf(x0_csg, x1_csg, 0.05)
    assert res_csg.hit.tolist() == [True, True, False]
    # Carved bowl hits inner cavity floor at z = 0.1 - (0.12 - 0.05) = 0.03 -> toi = 0.47 (NOT uncarved top 0.35!)
    assert abs(float(res_csg.toi[0].item()) - 0.47) < 1e-10
    x_hit_csg = x0_csg[:2] + res_csg.toi[:2, None] * (x1_csg[:2] - x0_csg[:2])
    q_csg = csg_world.query(x_hit_csg[None])
    assert float((q_csg.phi[0] - 0.05).abs().max().item()) < 1e-10

    # 2. Antipodal quaternion (-q1) shortest-arc SLERP parity on OBB
    s0 = torch.tensor([[0.5, 0.5, 0.0]], dtype=torch.float64, device=DEVICE)
    s1 = torch.tensor([[0.5, 0.5, 0.0]], dtype=torch.float64, device=DEVICE)
    bx0 = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64, device=DEVICE)
    bx1 = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64, device=DEVICE)
    q0 = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64, device=DEVICE)
    s45 = math.sin(0.25 * math.pi)
    c45 = math.cos(0.25 * math.pi)
    q1_pos = torch.tensor([[0.0, 0.0, s45, c45]], dtype=torch.float64, device=DEVICE)
    q1_neg = -q1_pos
    res_pos = solver64.swept_sphere_vs_box(s0, s1, 0.05, bx0, q0, bx1, q1_pos, (1.0, 0.1, 0.1))
    res_neg = solver64.swept_sphere_vs_box(s0, s1, 0.05, bx0, q0, bx1, q1_neg, (1.0, 0.1, 0.1))
    assert torch.allclose(res_pos.toi, res_neg.toi, atol=1e-12)
    assert torch.allclose(res_pos.normal, res_neg.normal, atol=1e-12)

    # 3. Multi-level stairs BVH traversal
    v_st, f_st = make_stairs_mesh(num_steps=8, step_run=0.25, step_rise=0.15, width=1.5, device=DEVICE)
    bvh_st = GpuTriangleBVH(v_st, f_st, device=DEVICE)
    solver32 = GpuCcdSolver(csg_world, dtype=torch.float32, device=DEVICE)
    xs0 = torch.tensor([[0.375, 0.0, 1.0], [1.125, 0.0, 1.2], [5.0, 0.0, 1.0]], dtype=torch.float32, device=DEVICE)
    xs1 = torch.tensor([[0.375, 0.0, 0.0], [1.125, 0.0, 0.2], [5.0, 0.0, 0.0]], dtype=torch.float32, device=DEVICE)
    # Tread 1 (k=1, x in [0.25, 0.50]) has z = 0.30 -> center hits at z = 0.35 -> toi = 0.65
    # Tread 4 (k=4, x in [1.00, 1.25]) has z = 0.75 -> center hits at z = 0.80 -> toi = 0.40
    res_st = solver32.swept_sphere_vs_mesh(xs0, xs1, 0.05, bvh_st)
    assert res_st.hit.tolist() == [True, True, False]
    assert abs(float(res_st.toi[0].item()) - 0.65) < 2e-6
    assert abs(float(res_st.toi[1].item()) - 0.40) < 2e-6
    assert torch.allclose(res_st.normal[0], torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=DEVICE), atol=2e-6)

    # 4. Empty batch shapes
    empty_x = torch.empty((0, 3), dtype=torch.float32, device=DEVICE)
    empty_q = torch.empty((0, 4), dtype=torch.float32, device=DEVICE)
    for r_e in (
        solver32.swept_sphere_vs_sdf(empty_x, empty_x, 0.05),
        solver32.swept_sphere_pair(empty_x, empty_x, 0.05, empty_x, empty_x, 0.05),
        solver32.swept_sphere_vs_box(empty_x, empty_x, 0.05, empty_x, empty_q, empty_x, empty_q, (0.5, 0.5, 0.5)),
        solver32.swept_sphere_vs_mesh(empty_x, empty_x, 0.05, bvh_st),
    ):
        assert r_e.hit.shape == (0,) and r_e.toi.shape == (0,) and r_e.point.shape == (0, 3)

    # 5. CUDAGraph capture & replay check (verifies zero host-device sync inside queries)
    g_world = ComposableSDFWorld([BoxObstacleSDF((0.0, 0.0, 0.0), (1.0, 1.0, 0.001))])
    g_solver = GpuCcdSolver(g_world, dtype=torch.float32, device=DEVICE)
    gx0 = torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, 0.8]], dtype=torch.float32, device=DEVICE)
    gx1 = torch.tensor([[0.0, 0.0, -0.5], [0.0, 0.0, -0.2]], dtype=torch.float32, device=DEVICE)
    # Warmup outside graph
    _ = g_solver.swept_sphere_vs_sdf(gx0, gx1, 0.05)
    _ = g_solver.swept_sphere_pair(gx0, gx1, 0.05, gx0 + 10.0, gx1 + 10.0, 0.05)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_res_sdf = g_solver.swept_sphere_vs_sdf(gx0, gx1, 0.05)
        g_res_pair = g_solver.swept_sphere_pair(gx0, gx1, 0.05, torch.zeros_like(gx0), torch.zeros_like(gx1), 0.05)

    gx0[0, 2] = 0.3  # change height from 0.5 -> 0.3 (still 1 m travel -> 0.3 -> -0.7; toi = (0.3 - 0.051)/1.0 = 0.249)
    gx1[0, 2] = -0.7
    graph.replay()
    torch.cuda.synchronize()
    assert bool(g_res_sdf.hit[0].item()) is True
    assert abs(float(g_res_sdf.toi[0].item()) - 0.249) < 1e-6
    assert bool(g_res_pair.hit[0].item()) is True
    assert abs(float(g_res_pair.toi[0].item()) - 0.2) < 1e-6

