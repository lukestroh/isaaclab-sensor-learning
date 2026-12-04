"""--physics-backend: each backend's task is registered, and points at its own package (newton/, physx/)."""

import importlib.util

import gymnasium as gym

import isaaclab_sensor_learning.tasks  # noqa: F401
from isaaclab_sensor_learning.tasks.direct.isaaclab_sensor_learning import PHYSICS_BACKEND_TASKS

PKG = "isaaclab_sensor_learning.tasks.direct.isaaclab_sensor_learning"


def test_each_backend_task_is_registered_in_its_package():
    assert sorted(PHYSICS_BACKEND_TASKS) == ["newton", "physx"]
    expected = {
        "newton": (f"{PKG}.newton.env:SensorLearningNewtonEnv", f"{PKG}.newton.env_cfg:SensorLearningNewtonEnvCfg"),
        "physx": (f"{PKG}.physx.env:SensorLearningPhysxEnv", f"{PKG}.sensor_learning_env_cfg:SensorLearningEnvCfg"),
    }
    for backend, task in PHYSICS_BACKEND_TASKS.items():
        spec = gym.spec(task)
        assert (spec.entry_point, spec.kwargs["env_cfg_entry_point"]) == expected[backend]
        for entry in expected[backend]:  # the modules exist (not imported: they need the simulator)
            assert importlib.util.find_spec(entry.split(":")[0]) is not None
    return


def test_original_task_is_kept():
    assert gym.spec("Template-Sensor-Learning-Direct-v0").entry_point == f"{PKG}.sensor_learning_env:SensorLearningEnv"
    return
