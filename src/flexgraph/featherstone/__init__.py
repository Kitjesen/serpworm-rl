"""Generalized-Coordinate Hybrid Featherstone + Delassus PGS + NVRTC GPU Engine.

Provides:
  * Spanning-tree compiler (``compile_articulation_tree``, ``ArticulationTree``, ``CapsuleColliderSpec``)
  * Standard rigid archetypes (``build_go2_rigid_quadruped_graph``, ``build_rigid_humanoid_graph``)
  * Exact FP64 PyTorch reference solver (``FeatherstoneRefSolver``)
  * 1-thread-per-env SoA NVRTC ``sm_120`` GPU solver (``FeatherstoneGpuSolver``)
  * Optional differentiable NVRTC adjoint solver (``FeatherstoneDiffGpuSolver`` when present)
"""
from __future__ import annotations

from flexgraph.featherstone.tree import (
    ArticulationTree,
    BeamCouplingSpec,
    CapsuleColliderSpec,
    FeatherstoneRefSolver,
    TendonCouplingSpec,
    JOINT_FIXED,
    JOINT_FREE,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
    JOINT_SPHERICAL,
    build_go2_rigid_quadruped_graph,
    build_rigid_humanoid_graph,
    compile_articulation_tree,
    is_featherstone_compatible,
    resolve_frictionloss_for_tree,
)

__all__ = [
    'JOINT_FREE',
    'JOINT_FIXED',
    'JOINT_REVOLUTE',
    'JOINT_PRISMATIC',
    'JOINT_SPHERICAL',
    'CapsuleColliderSpec',
    'BeamCouplingSpec',
    'TendonCouplingSpec',
    'ArticulationTree',
    'is_featherstone_compatible',
    'compile_articulation_tree',
    'build_go2_rigid_quadruped_graph',
    'build_rigid_humanoid_graph',
    'FeatherstoneRefSolver',
    'resolve_frictionloss_for_tree',
]

try:
    from flexgraph.featherstone.gpu_nvrtc import (
        FeatherstoneGpuSolver,
        is_featherstone_gpu_available,
    )
    __all__.extend(['FeatherstoneGpuSolver', 'is_featherstone_gpu_available'])
except ImportError:
    pass

try:
    from flexgraph.featherstone.diff_gpu import (  # type: ignore[import-not-found]
        FeatherstoneDiffGpuSolver,
        is_featherstone_diff_gpu_available,
    )
    __all__.extend(['FeatherstoneDiffGpuSolver', 'is_featherstone_diff_gpu_available'])
except ImportError:
    pass
