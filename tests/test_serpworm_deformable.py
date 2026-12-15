"""Phase-9 Track 1 GPU Tests: SerpWorm Own-Robot Coupled Deformable Multi-Physics.

Verifies on RTX 5060 (``sm_120`` NVRTC):
  * Test 0: Exact 610-node (10 CAD plates + 40 spring-steel strips) reconstruction from
    ``RomCore`` matches ``topology_5.npz`` rest geometry and unit-quaternion validity.
  * Test 1: ``SerpWormMpmSandTask`` — 5-segment 40-strip SerpWorm crawling across a
    dense 3D Drucker-Prager MPM sand bed (~30k+ grains), achieving ``dist > 0.35 m``,
    visible 40-strip flexing, permanent sunken wheel ruts ``>= 8 mm``, zero floor
    clipping, finite two-way forces, and valid 30 fps ``.npz`` export.
  * Test 2: ``SerpWormSoftSqueezeTask`` — 5-segment 40-strip SerpWorm squeezing through
    narrow 3D Stable Neo-Hookean elastomer walls + brushing aside a hanging soft cloth
    curtain, achieving ``dist > 0.45 m``, lateral wall deflection ``>= 10 mm``,
    ``min_detF > 0.3``, visible 40-strip flexing, cloth drape deflection, and valid
    30 fps ``.npz`` export.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from flexgraph.engine.serpworm_deformable import (
    SerpWormMpmSandCfg,
    SerpWormMpmSandTask,
    SerpWormSoftSqueezeCfg,
    SerpWormSoftSqueezeTask,
    _load_serpworm_topology,
    reconstruct_x610_from_rom,
    run_serpworm_mpm_sand_demo,
    run_serpworm_soft_squeeze_demo,
)
from serpworm.physics.rom_core import RomCore

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason='CUDA GPU required for SerpWorm coupled deformable multi-physics tests',
)


def test_0_x610_reconstruction_matches_rest_cad_topology() -> None:
    """Verify exact 610-node reconstruction (10 CAD plates + 40 flexing spring-steel ribbons)."""
    topo = _load_serpworm_topology()
    rom = RomCore(count=5, batch=2, dt=0.001, device='cuda', dtype=torch.float32)
    sn = torch.tensor(topo['strip_nodes'], device='cuda', dtype=torch.int32)
    x610 = reconstruct_x610_from_rom(rom.x, rom, sn)

    assert x610.shape == (2, 610, 7)
    assert torch.isfinite(x610).all()
    q_norms = torch.linalg.vector_norm(x610[:, :, 3:7], dim=-1)
    assert float((q_norms - 1.0).abs().max().item()) < 1e-5

    rest_ref = torch.tensor(topo['rest'], device='cuda', dtype=torch.float32)
    pos_err_mm = float(torch.linalg.vector_norm(x610[0, :, :3] - rest_ref[:, :3], dim=-1).max().item()) * 1e3
    mean_err_mm = float(torch.linalg.vector_norm(x610[0, :, :3] - rest_ref[:, :3], dim=-1).mean().item()) * 1e3
    print(f'\n[Test 0 x_610 Reconstruction] rest pos err: mean={mean_err_mm:.2f} mm, max={pos_err_mm:.2f} mm')
    assert mean_err_mm < 2.0, f'Mean strip arch reconstruction error too large: {mean_err_mm:.2f} mm'
    assert pos_err_mm < 4.5, f'Max strip arch reconstruction error too large: {pos_err_mm:.2f} mm'


def test_1_serpworm_mpm_sand_crawl_and_npz_export(tmp_path: Path) -> None:
    """SerpWorm crawls across ~30k+ particle 3D Drucker-Prager MPM sand, carving >=8 mm ruts."""
    out_npz = tmp_path / 'serpworm_mpm_sand_traj.npz'
    metrics = run_serpworm_mpm_sand_demo(out_npz=out_npz, duration_s=6.5, fps=30)

    print(
        f"\n[Test 1 SerpWorm+MPM Sand] dist=+{metrics['forward_dist_m']:.3f} m "
        f"(head=+{metrics['head_forward_dist_m']:.3f} m), "
        f"rut_depth={metrics['rut_depth_m']*1e3:.2f} mm (p98={metrics['rut_p98_depth_m']*1e3:.2f} mm, "
        f"cells={metrics['rut_cells']:.0f}), "
        f"sand_z=(p90:{metrics['sand_z_p90_m']*1e3:.1f}, p98:{metrics['sand_z_p98_m']*1e3:.1f}, "
        f"max:{metrics['sand_z_max_m']*1e3:.1f}) mm, "
        f"seg_gap=[{metrics['seg_gap_min_m']*1e3:.1f}, {metrics['seg_gap_max_m']*1e3:.1f}] mm "
        f"(stroke={metrics['seg_stroke_m']*1e3:.1f} mm), "
        f"max_F={metrics['max_sand_force_N']:.2f} N, min_wheel_z={metrics['min_wheel_bottom_z_m']*1e3:.2f} mm, "
        f"N_p={metrics['n_particles']}"
    )

    assert metrics['finite'], 'NaN/Inf detected in SerpWormMpmSandTask'
    assert metrics['n_particles'] >= 25000, f"Expected dense MPM sand (>=25k), got {metrics['n_particles']}"
    assert metrics['forward_dist_m'] > 0.35, f"Expected forward crawl > 0.35 m, got {metrics['forward_dist_m']:.4f} m"
    assert metrics['rut_depth_m'] >= 0.008, f"Expected sunken rut depth >= 8 mm, got {metrics['rut_depth_m']*1e3:.2f} mm"
    assert metrics['rut_cells'] >= 15.0, f"Expected clear rut trail, got {metrics['rut_cells']} cells"
    assert metrics['sand_z_p98_m'] <= 0.030, f"Sand lofted/puffed excessively: p98={metrics['sand_z_p98_m']*1e3:.1f} mm"
    assert metrics['sand_z_max_m'] <= 0.045, f"Sand grains lofted too high: max={metrics['sand_z_max_m']*1e3:.1f} mm"
    assert metrics['seg_stroke_m'] > 0.025, f"Expected visible 40-strip flexing > 25 mm, got {metrics['seg_stroke_m']*1e3:.1f} mm"
    assert metrics['min_wheel_bottom_z_m'] > -0.015, f"Wheel floor clipping: min_z={metrics['min_wheel_bottom_z_m']:.4f} m"
    assert metrics['max_sand_force_N'] > 0.5, f"Expected real two-way sand reaction forces, got {metrics['max_sand_force_N']:.3f} N"

    assert out_npz.is_file()
    data = np.load(out_npz)
    assert int(data['fps']) == 30
    assert data['x_610'].ndim == 3 and data['x_610'].shape[1:] == (610, 7)
    assert data['strip_nodes'].shape == (40, 17)
    assert data['transforms'].shape == (40, 16, 2, 7)
    assert data['anchors'].shape == (4, 3) and data['guides'].shape == (4, 3)
    assert data['wheel_mounts'].shape == (10, 2, 3) and data['mounts'].shape == (10, 2, 3)
    assert data['mpm_particles'].shape[0] == data['x_610'].shape[0]
    assert data['mpm_particles'].shape[1] == metrics['n_particles']
    assert data['mpm_particles'].shape[2] == 3
    assert np.isfinite(data['x_610']).all() and np.isfinite(data['mpm_particles']).all()


def test_2_serpworm_soft_squeeze_corridor_and_cloth_curtain(tmp_path: Path) -> None:
    """SerpWorm squeezes through Neo-Hookean elastomer walls (>=10 mm defl, detF>0.3) + cloth curtain."""
    out_npz = tmp_path / 'serpworm_soft_squeeze_traj.npz'
    metrics = run_serpworm_soft_squeeze_demo(out_npz=out_npz, duration_s=7.5, fps=30)

    print(
        f"\n[Test 2 SerpWorm+SoftSqueeze] dist=+{metrics['forward_dist_m']:.3f} m "
        f"(head=+{metrics['head_forward_dist_m']:.3f} m), "
        f"wall_defl=(L:{metrics['max_wall_deflection_left_m']*1e3:.2f}, R:{metrics['max_wall_deflection_right_m']*1e3:.2f}) mm, "
        f"min_detF={metrics['min_det_f']:.3f} (now={metrics['current_min_det_f']:.3f}), "
        f"cloth_defl={metrics['max_cloth_deflection_m']*1e3:.1f} mm, "
        f"seg_stroke={metrics['seg_stroke_m']*1e3:.1f} mm, peak_F_wall={metrics['peak_wall_force_N']:.2f} N"
    )

    assert metrics['finite'], 'NaN/Inf detected in SerpWormSoftSqueezeTask'
    assert metrics['forward_dist_m'] > 0.45, f"Expected sustained traversal > 0.45 m, got {metrics['forward_dist_m']:.4f} m"
    assert metrics['max_wall_deflection_left_m'] >= 0.010, f"Expected left soft wall deflection >= 10 mm, got {metrics['max_wall_deflection_left_m']*1e3:.2f} mm"
    assert metrics['max_wall_deflection_right_m'] >= 0.010, f"Expected right soft wall deflection >= 10 mm, got {metrics['max_wall_deflection_right_m']*1e3:.2f} mm"
    assert metrics['min_det_f'] > 0.30, f"Tetrahedral wall inversion/collapse: min_detF={metrics['min_det_f']:.4f}"
    assert metrics['seg_stroke_m'] > 0.025, f"Expected visible 40-strip flexing > 25 mm, got {metrics['seg_stroke_m']*1e3:.1f} mm"
    assert metrics['max_cloth_deflection_m'] > 0.04, f"Expected cloth curtain brushed aside > 40 mm, got {metrics['max_cloth_deflection_m']*1e3:.1f} mm"
    assert metrics['peak_wall_force_N'] > 0.5, f"Expected real two-way elastomer reaction force, got {metrics['peak_wall_force_N']:.3f} N"

    assert out_npz.is_file()
    data = np.load(out_npz)
    assert int(data['fps']) == 30
    assert data['x_610'].ndim == 3 and data['x_610'].shape[1:] == (610, 7)
    assert data['soft_verts'].shape[0] == data['x_610'].shape[0]
    assert data['soft_verts'].shape[1:] == (metrics['n_soft_verts'], 3)
    assert data['soft_faces'].ndim == 2 and data['soft_faces'].shape[1] == 3
    assert data['cloth_verts'].shape[0] == data['x_610'].shape[0]
    assert data['cloth_verts'].shape[1:] == (metrics['n_cloth_verts'], 3)
    assert data['cloth_faces'].ndim == 2 and data['cloth_faces'].shape[1] == 3
    assert np.isfinite(data['x_610']).all()
    assert np.isfinite(data['soft_verts']).all()
    assert np.isfinite(data['cloth_verts']).all()
