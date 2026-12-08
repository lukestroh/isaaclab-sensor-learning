"""
``SensorLearningEnvCfg`` on Newton physics (required by the Newton Warp renderer).

- Solver: MuJoCo-Warp (``implicitfast``: implicit PD, stable with the robot's stiff gains). It requires identical
  worlds, so the trees are not per-env assets (``SensorLearningNewtonSceneCfg``). Featherstone also runs, but
  integrates the PD drives explicitly and diverges with these gains at dt = 1/120.
- Robot: ``AG_ROBOT_UR10e_NEWTON_CFG``, real torque ratings, hard limits, gravity compensation (see robot_cfg.py).
"""
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from .robot_cfg import AG_ROBOT_UR10e_NEWTON_CFG

from isaaclab_sensor_learning.tasks.direct.isaaclab_sensor_learning import common_env_cfg_params as env_params
from isaaclab_sensor_learning.tasks.direct.isaaclab_sensor_learning.sensor_learning_env_cfg import SensorLearningEnvCfg
from isaaclab_sensor_learning.tasks.direct.isaaclab_sensor_learning.sensor_learning_scene_cfg import (
    SensorLearningSceneCfg,
)


@configclass
class SensorLearningNewtonSceneCfg(SensorLearningSceneCfg):
    """No per-env trees: Newton needs identical worlds (MuJoCo-Warp: same shape count per world; ArticulationView:
    uniform strides between worlds), and every env has a different tree. ``SensorLearningNewtonEnv`` (env.py) spawns
    the trees as shared static geometry instead, at ``/World/static/envs/env_<i>/tree``."""

    trees = None
    robot = AG_ROBOT_UR10e_NEWTON_CFG


@configclass
class SensorLearningNewtonEnvCfg(SensorLearningEnvCfg):
    """``SensorLearningEnvCfg`` on Newton physics."""

    sim: SimulationCfg = SimulationCfg(
        dt=env_params.physics_dt,
        render_interval=env_params.decimation,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(integrator="implicitfast", cone="pyramidal"),
            num_substeps=1,
            debug_mode=False,
            use_cuda_graph=False,  # the robot is teleported between poses; keep the first test simple
        ),
    )
    # Newton builds one world per env by replicating env_0's physics; with replicate_physics=False the robot became a
    # single instance (actuator defaults of shape (1, 1) for 2 envs).
    scene: SensorLearningNewtonSceneCfg = SensorLearningNewtonSceneCfg(
        num_envs=env_params.num_envs,
        lazy_sensor_update=False,
        replicate_physics=True,
        env_spacing=5.0,
    )
