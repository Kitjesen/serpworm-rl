"""Electro-mechanical actuator models (``flexgraph.actuators``).

Batched GPU 2nd-order brushless FOC + gearbox + thermal + battery actuator models that plug directly
into ``FeatherstoneGpuSolver`` / ``ConstrainedFeatherstoneGpuSolver`` / ``FlexGraphEnv`` as joint torques.
"""
from __future__ import annotations

from flexgraph.actuators.electro_mech import (
    ActuatorElectroMechCfg,
    BrushlessActuatorModel,
    lipo_ocv_per_cell,
)
from flexgraph.actuators.muscle import (
    MuscleActuatorCfg,
    MuscleActuatorModel,
    muscle_dynamics,
    muscle_fl,
    muscle_fp,
    muscle_fv,
)

__all__ = [
    'ActuatorElectroMechCfg',
    'BrushlessActuatorModel',
    'lipo_ocv_per_cell',
    'MuscleActuatorCfg',
    'MuscleActuatorModel',
    'muscle_dynamics',
    'muscle_fl',
    'muscle_fp',
    'muscle_fv',
]
