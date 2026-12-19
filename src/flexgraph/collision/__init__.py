"""Universal GPU rigid-body collision engine (`flexgraph.collision`).

- Shape IR: ``SphereShape``, ``CapsuleShape``, ``BoxShape``, ``CylinderShape``, ``ConvexHullShape``,
  ``TriangleMeshShape`` (``GpuTriangleBVH``-backed), ``RigidBodyCollider`` + procedural hull builders.
- ``GpuNarrowphaseEngine``: zero-``nvcc`` NVRTC narrowphase (box-box SAT + face clipping, GJK/EPA,
  shape-vs-triangle-mesh BVH traversal) producing 4-point contact manifolds.
- ``GpuRigidStackSolver``: batched multi-scene rigid dynamics with broadphase, narrowphase, warm-started
  projected Gauss-Seidel Coulomb friction, ground plane / triangle meshes / ``ComposableSDFWorld``.
"""
from flexgraph.collision.shapes import (
    BoxShape,
    CapsuleShape,
    CollisionShape,
    ConvexHullShape,
    CylinderShape,
    RigidBodyCollider,
    SphereShape,
    TriangleMeshShape,
    convex_hull_numpy,
    make_box_hull,
    make_convex_hull_from_points,
    make_octahedron_hull,
    make_prism_hull,
)
from flexgraph.collision.narrowphase_gpu import (
    COLLISION_DEVICE_CUH,
    ContactManifold,
    DistanceResult,
    GpuNarrowphaseEngine,
    GpuRigidStackSolver,
    is_gpu_collision_available,
)
from flexgraph.collision.ccd_gpu import (
    CcdResult,
    GpuCcdSolver,
    is_gpu_ccd_available,
)

__all__ = [
    'BoxShape',
    'COLLISION_DEVICE_CUH',
    'CapsuleShape',
    'CcdResult',
    'CollisionShape',
    'ContactManifold',
    'ConvexHullShape',
    'CylinderShape',
    'DistanceResult',
    'GpuCcdSolver',
    'GpuNarrowphaseEngine',
    'GpuRigidStackSolver',
    'RigidBodyCollider',
    'SphereShape',
    'TriangleMeshShape',
    'convex_hull_numpy',
    'is_gpu_ccd_available',
    'is_gpu_collision_available',
    'make_box_hull',
    'make_convex_hull_from_points',
    'make_octahedron_hull',
    'make_prism_hull',
]
