#!/usr/bin/env python3
"""Smoke test: build the Newton-physics / Newton-renderer env and print what the cameras return."""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num-envs", type=int, default=2)
parser.add_argument(
    "--rig-yaml-path",
    type=str,
    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "rigs", "test_rig0.yaml"),
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
simulation_app = AppLauncher(args_cli).app

import traceback  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_sensor_learning.tasks  # noqa: E402, F401
from isaaclab_sensor_learning.tasks.direct.isaaclab_sensor_learning import PHYSICS_BACKEND_TASKS  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main():
    task = PHYSICS_BACKEND_TASKS["newton"]
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=args_cli.num_envs)
    print(f"[SMOKE]: physics cfg = {type(env_cfg.sim.physics).__name__}")
    env = gym.make(task, cfg=env_cfg, rig_yaml_path=args_cli.rig_yaml_path)
    env.reset()
    u = env.unwrapped
    robot = u.robot
    print(f"[SMOKE]: robot joints {robot.num_joints}, bodies {robot.num_bodies}, fixed base {robot.is_fixed_base}")
    eef_id = robot.find_bodies("ur10e__wrist_3_link")[0]
    for _ in range(3):
        obs, *_ = env.step(torch.zeros_like(u.actions))
    print(f"[SMOKE]: eef pose env0 {robot.data.body_pose_w.torch[0, eef_id].tolist()}")
    for name, sensor in list(u.sensors.items())[:2]:
        out = sensor.data.output
        print(f"[SMOKE]: {name} renderer {type(sensor.cfg.renderer_cfg).__name__}, outputs:")
        for k, v in out.items():
            t = v.torch if hasattr(v, "torch") else v
            print(f"[SMOKE]:   {k}: {tuple(t.shape)} {t.dtype} min {t.float().min().item():.3f} max {t.float().max().item():.3f}")
        info = (sensor.data.info or {}).get("instance_segmentation") or {}
        labels = info.get("idToLabels", {})
        print(f"[SMOKE]:   idToLabels: {len(labels)} entries, sample {list(labels.items())[:4]}, static tree parts: {sum('/World/static/' in str(v) for v in labels.values())}")
    env.close()
    return


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        simulation_app.close(exit_code=exit_code)
    sys.exit(exit_code)
