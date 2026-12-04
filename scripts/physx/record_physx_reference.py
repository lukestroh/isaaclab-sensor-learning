#!/usr/bin/env python3
"""
Record a PhysX / Isaac RTX reference capture for scripts/newton/newton_feasibility.py.

The same capture loop as evaluate_rig.py (teleport, sim.step, forced render, env.step), written with
CaptureDataLogger and a raw dump, plus the joint positions the robot actually had when each frame was rendered
(after env.step: PhysX's PD control sags slightly under gravity, so they differ from the commanded joint states).
Teleporting Newton to those joints makes the two renderers see the scene from the same camera poses.

    python scripts/physx/record_physx_reference.py --num-envs 20 --n-poses 50 --out <dir>
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num-envs", type=int, default=20)
parser.add_argument("--n-poses", type=int, default=50)
parser.add_argument("--out", type=str, required=True, help="Output dir: capture.h5 and capture_raw.h5.")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument(
    "--task",
    type=str,
    default=None,
    help="Override the PhysX backend task (raw UV colors), e.g. Template-Sensor-Learning-Direct-v0 for the sRGB original.",
)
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
import h5py  # noqa: E402
import torch  # noqa: E402

import isaaclab_sensor_learning.tasks  # noqa: E402, F401
from isaaclab_sensor_learning.tasks.direct.isaaclab_sensor_learning import PHYSICS_BACKEND_TASKS  # noqa: E402
from isaaclab_sensor_learning import DATA_DIR  # noqa: E402
from isaaclab_sensor_learning.nbv.nbv import ObservationConfig  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data_utils.capture_data_logger as cdata_logger  # noqa: E402
from utils import trial_setup  # noqa: E402
from isaaclab.utils.seed import configure_seed  # noqa: E402

TASK = args_cli.task or PHYSICS_BACKEND_TASKS["physx"]


def main():
    configure_seed(seed=args_cli.seed)
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(TASK, cfg=env_cfg, rig_yaml_path=args_cli.rig_yaml_path)
    env.reset()
    u = env.unwrapped
    robot, sensors, scene, sim, device = u.robot, u.sensors, u.scene, u.sim, u.device
    n_envs = u.num_envs

    discrete_poses, trial_metadata = trial_setup.default_discrete_poses(seed=args_cli.seed, n_envs=n_envs, robot=robot)
    with h5py.File(os.path.join(DATA_DIR, "joint_states/joint_states.h5"), "r") as f:
        joint_states = f["joint_states"][: args_cli.n_poses]
    n_poses = len(joint_states)
    trial_metadata["poses"], trial_metadata["n_poses"] = discrete_poses[:n_poses], n_poses
    os.makedirs(args_cli.out, exist_ok=True)
    cdlog = cdata_logger.CaptureDataLogger(
        datetime_id=trial_metadata["datetime_id"],
        file_path=os.path.join(args_cli.out, "capture.h5"),
        max_incidence_deg=ObservationConfig().max_incidence_angle,
        device=device,
        raw_file_path=os.path.join(args_cli.out, "capture_raw.h5"),
    )
    cdlog.save_trial_metadata(trial_metadata=trial_metadata)
    cdlog.save_tree_metadata(tree_metadata=trial_setup.get_tree_metadata(env=env))
    cdlog.save_scene_frames(env_origins=scene.env_origins, robot_base_pose_w=robot.data.root_pose_w.torch)
    cdlog.save_sensor_metadata(sensor_metadata=trial_setup.get_sensor_metadata(sensors=sensors), n_poses=n_poses)

    joint_ids = u.robot_entity_cfg.joint_ids
    eef_id = robot.find_bodies("ur10e__wrist_3_link")[0]
    capture_dt = max(float(s.cfg.update_period) for s in sensors.values())
    joint_pos = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim_index(position=joint_pos, velocity=robot.data.default_joint_vel.clone())
    robot.actuators.target_command.set_position_index(value=joint_pos, joint_ids=joint_ids)
    sim.step()
    scene.update(capture_dt)
    for pose_idx, joint_state in enumerate(joint_states):  # as evaluate_rig.py's capture loop
        js = torch.tensor(joint_state, dtype=torch.float32, device=device).repeat(n_envs, 1)
        robot.write_joint_state_to_sim_index(position=js, velocity=torch.zeros_like(js))
        robot.actuators.target_command.set_position_index(value=js, joint_ids=joint_ids)
        sim.step()
        scene.update(capture_dt)
        eef = robot.data.body_pose_w.torch[:, eef_id].reshape(-1, 7)
        observations, *_ = env.step(action=js)
        last = pose_idx == n_poses - 1
        cdlog.save_pose_observations(observations=observations, idx=pose_idx, last_obs=last)
        cdlog.save_actual_poses(poses=eef.detach(), idx=pose_idx, last_obs=last)
        cdlog.save_joint_state(joint_state=robot.data.joint_pos.torch.detach(), idx=pose_idx, last_obs=last)  # rendered
        print(f"\r[RECORD]: pose {pose_idx + 1}/{n_poses}", end="")
    cdlog.save_labels_dict()
    print(f"\n[RECORD]: wrote {cdlog.datafile_path} and {cdlog.raw_file_path}")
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
