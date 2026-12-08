"""
PhysX backend: PhysX physics + Isaac RTX rendering.

- ``env.py``: ``SensorLearningPhysxEnv`` (raw UV texture colors, NBV motion model); the cfg is the base
  ``SensorLearningEnvCfg`` with the PhysX robot (``articulations/ag_robot.py``).
"""
import gymnasium as gym

TASK_ID = "Template-Sensor-Learning-PhysX-Direct-v0"

gym.register(
    id=TASK_ID,
    entry_point=f"{__name__}.env:SensorLearningPhysxEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__.rsplit('.', 1)[0]}.sensor_learning_env_cfg:SensorLearningEnvCfg"},
)
