"""Isaac-Lab-Grade NVRTC GPU Sensors Suite for FlexGraph (`flexgraph.sensors`).

Zero-``nvcc`` native CUDA C++ NVRTC raytracing & tactile sensors operating directly over
``ComposableSDFWorld`` primitives, arbitrary triangle meshes (via GPU SAH BVH), or both
simultaneously in a single fused kernel launch:
  - ``GpuTriangleBVH`` + watertight mesh generators (``make_box_mesh``, ``make_stairs_mesh``,
    ``make_corrugated_pipe_mesh``, ``make_rubble_field_mesh``)
  - ``GpuRayCaster`` (SDF, BVH, and Hybrid SDF + BVH fused NVRTC raytracer)
  - ``GpuHeightScanner`` (Isaac-Lab yaw-aligned 2D terrain height scan)
  - ``GpuLidar3D`` (multi-channel 360-deg spherical LiDAR with on-GPU Gaussian noise)
  - ``GpuDepthCamera`` (pinhole perspective planar depth + normals + point cloud)
  - ``GpuTactileSkin`` (distributed GPU tactile penetration, normal force & Coulomb shear array)
"""
from flexgraph.sensors.bvh import (
    BVH_DEVICE_CUH,
    GpuTriangleBVH,
    make_box_mesh,
    make_corrugated_pipe_mesh,
    make_rubble_field_mesh,
    make_stairs_mesh,
)
from flexgraph.sensors.raycaster import (
    DepthCameraResult,
    GpuDepthCamera,
    GpuHeightScanner,
    GpuLidar3D,
    GpuRayCaster,
    GpuTactileSkin,
    HeightScanResult,
    Lidar3DResult,
    RayCastResult,
    TactileSkinResult,
    is_gpu_sensors_available,
)

from flexgraph.sensors.v2_lidar_heightmap import (
    V2Mid360HeightmapSensor,
    eval_obs_field_torch,
)
from flexgraph.sensors.imu_contact_gpu import (
    ForceTorqueSensorCfg,
    GpuForceTorqueSensor,
    GpuImuSensor,
    ImuSensorCfg,
    MjcfSensorBank,
)

__all__ = [
    'BVH_DEVICE_CUH',
    'DepthCameraResult',
    'ForceTorqueSensorCfg',
    'GpuDepthCamera',
    'GpuForceTorqueSensor',
    'GpuHeightScanner',
    'GpuImuSensor',
    'GpuLidar3D',
    'GpuRayCaster',
    'GpuTactileSkin',
    'GpuTriangleBVH',
    'HeightScanResult',
    'ImuSensorCfg',
    'Lidar3DResult',
    'MjcfSensorBank',
    'RayCastResult',
    'TactileSkinResult',
    'V2Mid360HeightmapSensor',
    'eval_obs_field_torch',
    'is_gpu_sensors_available',
    'make_box_mesh',
    'make_corrugated_pipe_mesh',
    'make_rubble_field_mesh',
    'make_stairs_mesh',
]
