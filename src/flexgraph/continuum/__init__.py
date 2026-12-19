"""Newton-Style GPU Multi-Physics Continuum Extensions (`flexgraph.continuum`).

Provides zero-``nvcc`` NVRTC ``sm_120`` GPU solvers for:
  * 3D Stable Neo-Hookean tetrahedral FEM (``SoftTetGpuSolver``)
  * 2D thin-shell / cloth simulation (``ClothShellGpuSolver``)
  * 3D Spatial-Hash Discrete Element Method granular media (``GranularDemGpuSolver``)
  * 3D Drucker-Prager elastoplastic MLS-MPM sand & soil (``MlsMpmSoilGpuSolver``)
  * Unified two-way coupled multi-physics simulation (``MultiPhysicsWorld``)
"""
from flexgraph.continuum.diff_soft_gpu import (
    DiffSoftTetGpuSolver,
    SoftRigidCoDesignOptimizer,
    SoftRigidCoDesignResult,
    is_diff_soft_available,
)
from flexgraph.continuum.granular_gpu import (
    GranularDemGpuSolver,
    MlsMpmSoilGpuSolver,
    cohesion_pa_to_hencky,
    make_granular_bed,
    make_granular_column,
)
from flexgraph.continuum.grass_gpu import (
    GrassTurfGpuSolver,
    make_grass_meadow_layout,
)
from flexgraph.continuum.soft_fem_gpu import (
    ClothShellGpuSolver,
    MultiSoftContactGpuSolver,
    SoftTetGpuSolver,
    extract_cloth_topology,
    extract_surface_edges,
    extract_tet_surface_faces,
    load_tet_mesh,
    make_cloth_grid,
    make_tet_box,
    make_tet_cube_sphere,
)
from flexgraph.continuum.world import MultiPhysicsWorld
from flexgraph.continuum.cosserat_rod_gpu import (
    CosseratRodGpuSolver,
    make_straight_rod,
)
from flexgraph.continuum.terramech_heightfield_gpu import (
    GpuDeformableTerrain,
    TERRAMECH_PRESETS,
    TerramechContactResult,
    TerramechMaterialCfg,
    fit_terramech_from_mpm_curves,
)

__all__ = [
    'ClothShellGpuSolver',
    'CosseratRodGpuSolver',
    'DiffSoftTetGpuSolver',
    'GranularDemGpuSolver',
    'GrassTurfGpuSolver',
    'GpuDeformableTerrain',
    'MlsMpmSoilGpuSolver',
    'MultiPhysicsWorld',
    'MultiSoftContactGpuSolver',
    'SoftRigidCoDesignOptimizer',
    'SoftRigidCoDesignResult',
    'SoftTetGpuSolver',
    'TERRAMECH_PRESETS',
    'TerramechContactResult',
    'TerramechMaterialCfg',
    'cohesion_pa_to_hencky',
    'extract_cloth_topology',
    'extract_surface_edges',
    'extract_tet_surface_faces',
    'fit_terramech_from_mpm_curves',
    'is_diff_soft_available',
    'load_tet_mesh',
    'make_cloth_grid',
    'make_granular_bed',
    'make_granular_column',
    'make_grass_meadow_layout',
    'make_straight_rod',
    'make_tet_box',
    'make_tet_cube_sphere',
]
