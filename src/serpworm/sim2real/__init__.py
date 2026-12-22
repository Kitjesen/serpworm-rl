"""First-principles Real-to-Sim digital twin calibration & verification (v5).

Public API:
- ``dataset``: Cached 81->75 trial loader with exclusion audit & chronological/zero-shot splits.
- ``dynamics``: Pure open-loop firmware sine + uniform Coulomb-consistent wood dynamics on FP64 GPUCore.
- ``metrics``: 2D/3D Mahalanobis coverage, CRPS, Energy Distance, dispersion ratio, and v2/v3/v4.1/v5 ablation.
- ``plotting``: Publication-grade figures with matched split labels, equal-aspect XY, and 95% ellipses.
"""
from __future__ import annotations

from serpworm.sim2real.dataset import (
    DEFAULT_ZIP_PATH,
    GAIT_COLORS,
    GAIT_FREQ_HZ,
    GAIT_ORDER,
    load_real_dataset_v5,
    resolve_dataset_zip,
)
from serpworm.sim2real.dynamics import (
    B_L_UNIT_DEG,
    ENV_DT,
    PARAM_BOUNDS_HI,
    PARAM_BOUNDS_LO,
    PARAM_NAMES,
    SIM_DT,
    SUBSTEPS_PER_FRAME,
    V5DynamicsConfig,
    build_openloop_command_params,
    compute_crank_tendon_takeup_m,
    make_v5_base_hw,
    run_v5_calibration,
    run_v5_mc_suite,
    sample_v5_mc_params,
)
from serpworm.sim2real.dynamics_v2 import (
    B_L_UNIT_5_DEG,
    V2_ELS,
    V2_PARAM_BOUNDS_HI,
    V2_PARAM_BOUNDS_LO,
    V2_PARAM_NAMES,
    V2_SIM_DT,
    V2WoodDynamicsConfig,
    build_v2_openloop_command_params,
    compute_v2_wheel_poses,
    configure_v2_wood_core,
    make_v2_wood_base_hw,
    rollout_mc_gait_v2,
    run_v2_mc_suite,
    run_v2_wood_calibration,
    sample_v2_mc_params,
)
from serpworm.sim2real.metrics import (
    build_v5_ablation_and_report,
    compute_2d_energy_distance,
    compute_empirical_crps,
    compute_mahalanobis_coverage_pct,
    compute_v5_metrics,
    save_v5_cache,
)
from serpworm.sim2real.plotting import render_v2_wood_figures, render_v5_figures

__all__ = [
    'B_L_UNIT_5_DEG',
    'B_L_UNIT_DEG',
    'V2_ELS',
    'V2_PARAM_BOUNDS_HI',
    'V2_PARAM_BOUNDS_LO',
    'V2_PARAM_NAMES',
    'V2_SIM_DT',
    'V2WoodDynamicsConfig',
    'build_v2_openloop_command_params',
    'compute_v2_wheel_poses',
    'configure_v2_wood_core',
    'make_v2_wood_base_hw',
    'rollout_mc_gait_v2',
    'run_v2_mc_suite',
    'run_v2_wood_calibration',
    'sample_v2_mc_params',
    'DEFAULT_ZIP_PATH',
    'ENV_DT',
    'GAIT_COLORS',
    'GAIT_FREQ_HZ',
    'GAIT_ORDER',
    'PARAM_BOUNDS_HI',
    'PARAM_BOUNDS_LO',
    'PARAM_NAMES',
    'SIM_DT',
    'SUBSTEPS_PER_FRAME',
    'V5DynamicsConfig',
    'build_openloop_command_params',
    'build_v5_ablation_and_report',
    'compute_2d_energy_distance',
    'compute_crank_tendon_takeup_m',
    'compute_empirical_crps',
    'compute_mahalanobis_coverage_pct',
    'compute_v5_metrics',
    'load_real_dataset_v5',
    'make_v5_base_hw',
    'render_v2_wood_figures',
    'render_v5_figures',
    'resolve_dataset_zip',
    'run_v5_calibration',
    'run_v5_mc_suite',
    'sample_v5_mc_params',
    'save_v5_cache',
]
