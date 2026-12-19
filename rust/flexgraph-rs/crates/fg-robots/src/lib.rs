//! `fg-robots`: Declarative JSON / YAML / URDF-Flex / Standard ROS URDF (`urdf-rs`) /
//! MuJoCo MJCF robot loaders and 7 deeply calibrated rigid-flexible continuum robot
//! archetypes exercising all three `fg-ir` Schur routes:
//!
//! 1. `SerpWorm-N` (`N = 1, 2, 3, 5, 7`, `BlockDiagonalPairs`, `Z2`, `<1e-10` FP64 parity with `serpworm.GPUCore`)
//! 2. `BristleWorm` (wheelless anisotropic ventral-scale crawler, `BlockDiagonalPairs`, `Z2xZ2`)
//! 3. `TendonEndoscope-3D` (fixed-base nitinol catheter + 4 multi-waypoint tendons + optional cantilever tip, `TreeChain`, `D4`)
//! 4. `FlexSpine-Centipede` (parallel leaf-spring compliant spine + articulated revolute legs + Bekker feet, `TreeChain`, `Z2`)
//! 5. `Tensegrity-6Bar` (classic 6-strut icosahedral tensegrity ball with cyclic closed-loop graph $\beta_1 = 7$, `SparseGeneral`)
//! 6. `SoftOctopusArm-DER` (tapered 3D Cosserat/DER soft manipulator + 4 tapered tendons + analytical Euler/Elastica validation, `TreeChain`, `D4`)
//! 7. `RigidFlexGrid-4x4` / `6x6` (16-body / 24-beam $\beta_1 = 9$ and 36-body / 60-beam $\beta_1 = 25$ cyclic metamaterial lattice, `SparseGeneral`)

#![allow(clippy::needless_range_loop)]

pub mod bristle_worm;
pub mod centipede;
pub mod endoscope;
pub mod flex_grid;
pub mod gltf;
pub mod gripper;
pub mod loader;
pub mod mjcf;
pub mod octopus_arm;
pub mod quadruped;
#[cfg(feature = "ros-urdf")]
pub mod ros_urdf;
pub mod serpworm;
pub mod serpworm_v2;
pub mod tensegrity;
pub mod usda;

pub use bristle_worm::{build_bristle_worm, BristleWormConfig};
pub use centipede::{build_flexspine_centipede, CentipedeConfig};
pub use endoscope::{
    build_endoscope_spline_tube_sdf, build_tendon_endoscope, default_endoscope_lumen_waypoints,
    EndoscopeConfig, EndoscopeLumenSpec,
};
pub use flex_grid::{
    build_rigid_flex_grid, build_rigid_flex_grid_4x4, build_rigid_flex_grid_6x6, FlexGridConfig,
};
pub use gltf::{
    encode_glb_bytes, gltf_to_rigid_flex_graph, load_gltf_file, load_gltf_file_with_options,
    parse_glb_bytes, parse_glb_bytes_with_options, parse_gltf_json_str,
    parse_gltf_json_str_with_options, GltfAlphaMode, GltfError, GltfGraphOptions, GltfMaterial,
    GltfMeshPrimitive, GltfNode, GltfParseOptions, GltfSceneAsset, GLB_CHUNK_BIN, GLB_CHUNK_JSON,
    GLB_MAGIC, GLB_VERSION,
};
pub use gripper::{build_tendon_soft_gripper, GripperConfig};
pub use loader::{
    build_archetype_by_name, build_archetype_default_world, load_graph_from_json_file,
    load_graph_from_json_str, load_graph_from_path, load_graph_from_urdf_flex_file,
    load_graph_from_urdf_flex_str, load_graph_from_yaml_file, load_graph_from_yaml_str,
    RobotLoadError,
};
pub use mjcf::{
    load_graph_from_mjcf_file, load_graph_from_mjcf_str, parse_mjcf_extensions,
    MjcfContactExclude, MjcfContactPair, MjcfExtensions, MjcfHfieldSpec, MjcfKeyframe,
    MjcfMuscleActuator, MjcfSensorKind, MjcfSensorSpec,
};
pub use octopus_arm::{
    build_euler_elastica_rod, build_soft_octopus_arm, cantilever_small_deflection,
    elastica_cantilever_tip, euler_buckling_critical_load, OctopusArmConfig,
};
#[cfg(feature = "ros-urdf")]
pub use ros_urdf::{
    graph_from_urdf_robot, load_graph_from_ros_urdf_file, load_graph_from_ros_urdf_str,
};
pub use quadruped::{build_quadruped_flex_spine, QuadrupedConfig};
pub use serpworm::{
    build_serpworm, ParametersJson, SerpWormConfig, SerpWormPreset, WHEEL_DROP_M, WHEEL_HOLES_M,
    WHEEL_RADIUS_M,
};
pub use serpworm_v2::{
    pack_beam_matrix, SerpWormV2Topology, V2HardwareParams, V2ManifestJson, V2ParametersJson,
    V2_ELEMENTS_PER_STRIP, V2_NUM_PLATES, V2_NUM_SEGMENTS, V2_NUM_STRIPS, V2_NUM_STRIP_CAPSULES,
    V2_NUM_WHEELS, V2_PLATE_INERTIA_DIAG, V2_TOTAL_NODES,
};
pub use tensegrity::{
    build_tensegrity_6bar, tensegrity_6bar_cable_pairs, tensegrity_6bar_equilibrium_residual,
    TensegrityConfig,
};
pub use usda::{
    load_usda_file, parse_usda_stage, parse_usda_str, usda_to_rigid_flex_graph, UsdJointKind,
    UsdJointSpec, UsdMaterial, UsdMeshData, UsdPrim, UsdSceneAsset, UsdShapeKind, UsdStage,
    UsdValue, UsdaError, UsdaGraphOptions,
};

#[cfg(test)]
mod tests;
