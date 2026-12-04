"""
Newton backend: Newton physics (MuJoCo-Warp) + the Newton Warp renderer.

- ``env.py``: ``SensorLearningNewtonEnv`` (trees as shared static geometry, Newton renderer, NBV motion model);
- ``env_cfg.py``: ``SensorLearningNewtonEnvCfg`` (solver, scene without per-env trees);
- ``robot_cfg.py``: the UR10e cfg for Newton (real torque ratings, hard limits, gravity compensation);
- ``import_patch.py``: runtime patch of Newton's USD importer for the static trees.

Only this file is imported when the tasks are registered; the modules above (which need Newton) load with the env.
"""
import gymnasium as gym

TASK_ID = "Template-Sensor-Learning-Newton-Direct-v0"

gym.register(
    id=TASK_ID,
    entry_point=f"{__name__}.env:SensorLearningNewtonEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:SensorLearningNewtonEnvCfg"},
)
