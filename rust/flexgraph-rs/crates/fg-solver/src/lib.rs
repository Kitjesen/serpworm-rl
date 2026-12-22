//! `fg-solver`: Implicit Lie-Group Continuum & Bipartite Sparse Direct Solver for `flexgraph-rs`.
//!
//! Provides:
//! - **Dual Continuum Formulations** (`continuum`):
//!   - Cubic-Hermite Corotational 3D Euler-Bernoulli / Timoshenko beams (`< 1e-10` FP64 parity
//!     with `serpworm.physics.gpu_core`, plus exact analytic `beam_strain_jacobian` and
//!     Kirchhoff-Love / Vlasov thin-shell stiffening);
//!   - Discrete Elastic Rods (DER) / Cosserat rods with time-parallel Bishop frames, holonomy-aware
//!     discrete twist, exact 11x11 analytical Hessians (Jawed / Py-DiSMech 2025), and $O(E)$
//!     symmetric banded Schur condensation.
//! - **Bipartite Direct Solver** (`schur`):
//!   - Parallel `6x6` Block-Thomas elimination per beam (clamped-clamped, fixed Dirichlet base,
//!     and free cantilever tips `body_b = None`);
//!   - Compile-time Adaptive Rigid Schur Router: `BlockDiagonalPairs` (batched `12x12`/`6x6`),
//!     `TreeChain` ($O(N_b)$ zero-fill Block-Tree $LDL^\top$), and `SparseGeneral` (symbolic
//!     elimination-tree `6x6` Block-CSC $LDL^\top$);
//!   - Multi-RHS `FactoredBipartiteSystem::solve_rhs` enabling exact Delassus compliance
//!     $C_c = J_c H^{-1} J_c^\top$ evaluation without re-factoring.
//! - **Rich Actuation Mechanics** (`actuation`):
//!   - Multi-waypoint Capstan tendons (`EccentricCrank`, `LegacyWrap`, `Capstan`, `Linear`) with
//!     stick-slip Capstan hysteresis;
//!   - Articulated & compliant joints (`Revolute`, `Prismatic`, `Spherical`, `Weld`,
//!     `AxialStopGap`, `CableSpring`) with Stribeck static friction and DC torque-speed envelopes.
//! - **Implicit Lie-Group Time Integration & Tri-Engine Contact** (`integrator`, `world`):
//!   - `LinearlyImplicitEuler`, `DampedNewtonEuler`, `NewmarkBeta`, and `Bdf2` on $SE(3)$ with
//!     Armijo merit line search, conservative ACCD clamping, ARPC, Delassus-LCP, and Rayon
//!     multi-environment parallel stepping.

#![allow(clippy::needless_range_loop)]

pub mod actuation;
pub mod adjoint;
pub mod continuum;
pub mod control;
pub mod cosserat_rod_rs;
pub mod electro_mech;
pub mod featherstone;
pub mod fluid_dfsph;
pub mod fused_gpu_core;
pub mod gpu_wave_engines;
pub mod implicit_mpm;
pub mod integrator;
pub mod kamino;
pub mod kernels;
pub mod mpm_materials;
pub mod muscle;
pub mod newton_arch;
pub mod newton_diff;
pub mod newton_gpu_coupled;
pub mod newton_gpu_v4;
pub mod newton_serpworm_v2;
pub mod nvrtc_driver;
pub mod raycast_sensors;
pub mod rom;
pub mod rom_adjoint;
pub mod scene_model;
pub mod schur;
pub mod sensors;
pub mod sysid;
pub mod terramech;
pub mod terrain_gpu;
pub mod unified_world;
pub mod v2_coupled_gpu;
pub mod v2_policy_gpu;
pub mod v2_renderer;
pub mod v2_telemetry_gpu;
pub mod vbd_tet;
pub mod vbd_unified;
pub mod world;

pub use actuation::{
    advance_tendon_servos, evaluate_actuation, evaluate_actuation_with_masses, tendon_lever_arm,
    tendon_takeup, ActuationEval, ActuationState, TendonRuntimeState,
};
pub use adjoint::{
    compute_trajectory_adjoint, get_diff_param_value, set_diff_param_value, AdjointResult,
    PoseTrackingLoss, TrajectoryLoss,
};
pub use continuum::{
    project_spd_11x11, CorotationalBeamData, CorotationalBeamEval, DerAssembleOutput, DerBeamData,
    DerBeamFactor, DerBeamState, DER_HALF_BANDWIDTH,
};
pub use control::{
    compute_body_fk, compute_body_jacobian, compute_mass_matrix, compute_osc_torque,
    compute_osc_torque_from_state, compute_rnea, integrate_generalized_coords,
    joint_tangent_error, solve_diff_ik_batch, solve_diff_ik_step, DiffIkConfig, DiffIkResult,
    DiffIkTarget, IkCommandType, IkMethod, OscConfig, OscOutput,
};
pub use cosserat_rod_rs::{
    make_straight_rod, CosseratRodConfig, CosseratRodSolverRs, CosseratRodState,
};
pub use electro_mech::{
    lipo_ocv_per_cell, stribeck_friction, thermal_derate, ElectroMechActuatorCfg,
    ElectroMechModel, ElectroMechState, ElectroMechStepOut, DEFAULT_LIPO_OCV,
};
pub use featherstone::{
    build_box_stack_tree_rs, build_go2_tree_rs, compile_articulation_topology, ArticulationTreeRs,
    BoxColliderRs, CapsuleColliderRs, ContactSolverKind, FeatherstoneBatchPool,
    FeatherstoneBatchPoolF32, FeatherstoneBatchPoolG, FeatherstoneConfig, FeatherstoneSolver,
    FeatherstoneSolverF32, FeatherstoneSolverG, FeatherstoneStepDiag, FsScalar, GraphTopologyInput,
    TopoActuatorInput, TopoBeamInput, TopoBodyInput, TopoJointInput, DEFAULT_MAT_MU_SCALES,
    JOINT_FIXED, JOINT_FREE, JOINT_PRISMATIC, JOINT_REVOLUTE, JOINT_SPHERICAL,
};
pub use fluid_dfsph::{
    sph_cohesion_c, sph_dw_over_r, sph_w, sph_wall_i, sph_wall_psi, DfsphConfig,
    DfsphFluidSolverRs, DfsphParticleState, RigidBuoyantBody,
};
pub use fused_gpu_core::RustFusedGpuCore;
pub use gpu_wave_engines::{
    FgCosseratRodGpuStepParams, FgTerramechGpuStepParams, FgVbdTetGpuStepParams, RustCcdGpu,
    RustCosseratRodGpu, RustCudaPipeline, RustDeformableTerrainGpu, RustVbdTetGpu, SdfWorldBuf,
    WAVE_CCD_TOI_SRC, WAVE_COSSERAT_MEGA_SRC, WAVE_TERRAMECH_SRC, WAVE_VBD_MEGA_SRC,
};
pub use implicit_mpm::{
    ImplicitMpmConfig, ImplicitMpmSolverRs, RustImplicitMpmGpu, NEWTON_IMPLICIT_MPM_SRC,
};
pub use integrator::{
    generalized_alpha_params, BeamFactorKind, ContactBackend, EnergyMomentumReport,
    FactoredBipartiteSystem, IntegratorKind, SolverConfig, SolverError, StepDiagnostics,
    WorldState,
};
pub use kamino::{KaminoConfig, KaminoSolverRs};
pub use newton_arch::{
    make_vec6, vec6_lin_ang, CoupledMultiSolver, HeterogeneousWorldRunner, NewtonBodySpec,
    NewtonCableSpec, NewtonControl, NewtonJointKind, NewtonJointSpec, NewtonModel,
    NewtonModelBuilder, NewtonMpmCloudSpec, NewtonState, NewtonStepStats, PhysicsSolver,
    MAX_NEWTON_BODIES, MAX_NEWTON_PARTICLES,
};
pub use newton_diff::{
    compute_newton_trajectory_grad, get_newton_param, kamino_active_set_adjoint_vjp,
    kamino_active_set_ift_grad, rollout_newton, rollout_newton_series_loss, set_newton_param,
    KaminoIftGradResult, NewtonDiffParam, NewtonKaminoVjpResult, NewtonSeriesLoss,
    NewtonSolverSpec, NewtonSysIdConfig, NewtonSysIdOptimizer, NewtonSysIdResult,
    NewtonTrajectoryLoss,
};
pub use newton_gpu_coupled::{
    run_newton_gpu_benchmark, run_newton_gpu_full_benchmark, GpuColliderShape, GpuKaminoBodySpec,
    GpuKaminoJointKind, GpuKaminoJointSpec, GpuKaminoStepConfig, GpuTerrainMode,
    NewtonGpuBenchReport, NewtonGpuFullBenchReport, RustNewtonGpuKaminoBatch,
    RustNewtonGpuMpmCoupled, RustNewtonGpuMpmGeneral, RustNewtonGpuVbdGraph,
    NEWTON_KAMINO_GPU_SRC,
};
pub use newton_gpu_v4::{
    run_newton_gpu_v4_benchmark, GpuCableAttachment, GpuMpmBodyLink, NewtonGpuV4Report,
    RustNewtonGpuClosedLoop, RustNewtonGpuSparseMpm, NEWTON_GPU_BRIDGE_SRC,
    NEWTON_SPARSE_MPM_SRC,
};
pub use newton_serpworm_v2::{
    build_serpworm_v2_newton_model, run_serpworm_v2_hetero_batch, NewtonSerpWormV2Config,
    NewtonSerpWormV2Rig, NewtonV2BatchEnv, NewtonV2StepTelemetry, NewtonV2TerrainPreset,
    NewtonV2TopoSummary,
};
pub use mpm_materials::{
    alpha_dp_from_friction_deg, cohesion_pa_to_hencky, cuda_mpm_stress_return_source,
    eval_mpm_stress_return, lame_from_e_nu, polar_decompose_3x3, svd3x3, MpmDiagFlags,
    MpmMaterialCfg, MpmMaterialKind, MpmMaterialState, MpmStressEval,
};
pub use muscle::{
    muscle_dynamics, muscle_fl, muscle_fp, muscle_fv, muscle_gain_bias_force, muscle_tau,
    MuscleActuatorCfg, MuscleActuatorModel, MuscleGainBias, MuscleStepOutput,
};
pub use nvrtc_driver::{
    default_nvrtc_cache_dir, probe_nvrtc_cuda, sha256_bytes, sha256_hex, CompiledKernelArtifact,
    CudaDeviceBuf, CudaEvent, CudaFunction, CudaGraphExec, CudaModule, CudaStream,
    NvrtcCudaRuntime, NvrtcDeviceInfo, NvrtcSelfTestReport,
};
pub use raycast_sensors::{
    eval_obs_field, eval_visuotactile_pad, eval_visuotactile_pad_mesh, make_box_mesh,
    mirror_lidar_heightmap, raycast_sdf_batch, raycast_sdf_single, sample_lidar_heightmap,
    sample_lidar_heightmap_batch, sample_lidar_heightmap_from_grid,
    sample_lidar_heightmap_from_sdf, LidarHeightmapCfg, RayHit, SdfRaycastCfg, TactileMotion,
    TriMeshBvh, TriMeshBvhCfg, VisuotactileCfg, VisuotactileReading,
};
pub use rom::{
    clamp_strip_u6, eval_1strip_nl_basis_grad, eval_1strip_nl_energy_grad_hess,
    eval_1strip_nl_grad, RomBatchPool, RomFitStats, RomSerpWormConfig, RomSerpWormWorld,
    RomStepDiag, SteelStripRom,
};
pub use rom_adjoint::{
    compute_rom_trajectory_adjoint, get_rom_diff_param, rom_online_sysid, set_rom_diff_param,
    RomAdjointResult, RomDiffParamKind, RomDiffParamSpec, RomSysIdConfig, RomSysIdResult,
};
pub use scene_model::{
    SceneColliderFilterRs, SceneMaterialRs, SceneModelRs, SimStateRs, SolverStepSummaryRs,
};
#[cfg(feature = "faer-sparse")]
pub use schur::{FaerSparseLdltFactor, FaerSparsePattern};
pub use schur::{
    factor_corotational_beams_parallel, solve_dense_reference, BeamSchurContribution,
    CorotationalBeamFactor, CorotationalBeamInput, LinearSolveError, PairBlocksFactor,
    RigidSchurFactor, RigidSchurMatrix, SparseBackend, SparseBlockLdltFactor, SymmetricBandedLdlt,
    TreeBlockLdltFactor,
};
pub use sensors::{
    ForceTorqueReading, ForceTorqueSensor, ForceTorqueSensorCfg, ForceTorqueState, ImuInput,
    ImuReading, ImuSensor, ImuSensorCfg, ImuState, MjcfSensorBank, MjcfSensorBankInput,
    QuatOrder, SensorSpecRs, WrenchFrame, WrenchOrder,
};
pub use sysid::{
    compute_com_velocity, compute_net_grf, compute_speed_derated_pd_torques,
    identify_joint_dynamics_batch, identify_torque_dynamics, predict_joint_torques,
    TorqueSysIdConfig, TorqueSysIdResult, TorqueTrajectorySample,
};
pub use terramech::{
    fit_terramech_from_mpm_curves, terramech_preset, DeformableTerrainConfig, DeformableTerrainRs,
    TerramechContactBody, TerramechContactEval, TerramechFitInput, TerramechMaterialCfg,
    TerramechStepResult, TERRAMECH_PRESETS,
};
pub use terrain_gpu::{
    FgDemGpuStepParams, FgGrassGpuStepParams, FgMpmGpuStepParams, RustDemGpuEngine,
    RustGrassGpuEngine, RustMpmGpuEngine,
};
pub use unified_world::{
    refine_capsule_sdf_golden, CompoundChildRs, CompoundShapeRs, DynamicRigidBodyRs,
    PrimitiveShapeRs, RigidShapeRs, UnifiedCpuBatchWorldRs, UnifiedCpuWorldRs, UnifiedStepDiagRs,
    UnifiedWorldConfigRs,
};
pub use v2_coupled_gpu::{
    RustV2CoupledEngine, V2ClampStats, V2CommandSource, V2PathTrackingSummary, V2PolicySource,
    V2TerrainConfig, V2TerrainKind, V2TerrainSummary,
};
pub use v2_policy_gpu::GpuV2PolicyRunner;
pub use v2_renderer::{write_rgb_png, V2CudaRenderer, V2RenderConfig, V2RenderFrameInput};
pub use v2_telemetry_gpu::TerrainTelemetryGpu;
pub use vbd_tet::{solve_sym3x3_ldlt, VbdTetConfig, VbdTetMesh, VbdTetSolverRs};
pub use vbd_unified::{
    RustVbdCableGpu, VbdCableConfig, VbdUnifiedSolverRs, VBD_CABLE_CUDA_SRC,
};
pub use world::FlexGraphWorld;
