# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##
gym.register(
    id="Template-Convert-USD-Direct-v0",
    entry_point=f"{__name__}.convert_usd_env:ConvertUSDEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.convert_usd_env_cfg:ConvertUSDEnvCfg",
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_amp_cfg.yaml",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)

gym.register(
    id="Template-View-USD-Direct-v0",
    entry_point=f"{__name__}.view_usd_env:ViewUSDEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.view_usd_env_cfg:ViewUSDEnvCfg",
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_amp_cfg.yaml",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)

gym.register(
    id="Template-Joint-State-Collection-Direct-v0",
    entry_point=f"{__name__}.joint_state_collection_env:JointStateCollectionEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_state_collection_env_cfg:JointStateCollectionEnvCfg",
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_amp_cfg.yaml",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)

gym.register(
    id="Template-Pose-Data-Capture-Direct-v0",
    entry_point=f"{__name__}.pose_data_capture_env:PoseDataCaptureEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.pose_data_capture_env_cfg:PoseDataCaptureEnvCfg",
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_amp_cfg.yaml",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)

gym.register(
    id="Template-Pose-Evaluation-Direct-v0",
    entry_point=f"{__name__}.evaluation_env:PoseEvaluationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.evaluation_env_cfg:PoseEvaluationEnvCfg",
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_amp_cfg.yaml",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)

gym.register(
    id="Template-Sensor-Learning-Direct-v0",
    entry_point=f"{__name__}.sensor_learning_env:SensorLearningEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.sensor_learning_env_cfg:SensorLearningEnvCfg",
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_amp_cfg.yaml",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)


# Simulation backends for the NBV evaluation (evaluate_rig.py --physics-backend). Their tasks are registered by the
# backend packages (newton/, physx/); SensorLearningEnv above is the original env (plain DiffIK, sRGB UV texture).
from . import newton as _newton, physx as _physx  # noqa: E402

PHYSICS_BACKEND_TASKS = {
    "newton": _newton.TASK_ID,  # Newton physics + Newton Warp renderer
    "physx": _physx.TASK_ID,  # PhysX + Isaac RTX
}
