#!/usr/bin/env python3

from isaaclab.app import AppLauncher
import argparse
import os
import sys



def _float_or_none(value: str) -> float | None:
    return None if value.strip().lower() == "none" else float(value)


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


# add argparse arguments (flags use hyphens; argparse exposes them as args_cli.with_underscores)
parser = argparse.ArgumentParser(
    description="Evaluate one sensor rig: capture the pose grid, then run the NBV loop (one Isaac Sim process)."
)
parser.add_argument(
    "--disable-fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num-envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument(
    "--physics-backend",
    choices=["newton", "physx"],
    default="newton",
    help="newton: Newton physics + Newton Warp renderer (accurate UV bins, ~4x faster); physx: PhysX + Isaac RTX. "
    "Both use the same NBV motion model (tasks/direct/isaaclab_sensor_learning/nbv_motion.py).",
)
parser.add_argument(
    "--task", type=str, default=None, help="Override the backend's task (e.g. Template-Sensor-Learning-Direct-v0)."
)
parser.add_argument("--seed", type=int, default=0, help="Seed argument for deterministic runs.")
parser.add_argument(
    "--allow-root", action="store_true", default=True, help="Allow running as root user (not recommended)."
)
parser.add_argument(
    "--rig-yaml-path",
    type=str,
    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rigs", "test_rig0.yaml"),
    help="Path to the rig yaml file to evaluate.",
)
parser.add_argument(
    "--max-capture-poses", type=int, default=None, help="Debug: only capture the first N joint states (default: all)."
)
parser.add_argument(
    "--print-coverage",
    action="store_true",
    default=False,
    help="Print per-step coverage (bins, instances, extent); slower. (Isaac Lab's own --verbose is Kit logging.)",
)
parser.add_argument(
    "--profile",
    action="store_true",
    default=False,
    help="Time each section of the capture and NBV loops (synchronizes CUDA at section boundaries; slightly slower).",
)
parser.add_argument(
    "--max-nbv-time-s", type=float, default=None, help="NBV sim-time budget in seconds (default: TerminationConfig)."
)
parser.add_argument(
    "--coverage-target",
    type=_float_or_none,
    default=0.5,
    help="Stop an env once this fraction of instances is seen (see --req-bin-counts / --req-instance-counts); 'none' "
    "disables it (NSGA runs: final coverage then separates good rigs). Other termination conditions always apply.",
)
parser.add_argument(
    "--req-bin-counts",
    type=_positive_int,
    default=1,
    help="Coverage rule: hits a (length, theta) bin needs to count as seen (default 1).",
)
parser.add_argument(
    "--req-instance-counts",
    type=_positive_int,
    default=5,
    help="Coverage rule: seen bins an instance needs to count as seen (default 5). Used by the reported instance "
    "coverage and --coverage-target.",
)
parser.add_argument(
    "--reference-bin-fraction",
    type=float,
    default=0.05,
    help="Bin fraction of the whole tree (bins with >= --req-bin-counts hits) at which time / path to reference are "
    "recorded (reported; the NSGA objective F1 is the final bin fraction).",
)
parser.add_argument(
    "--policy",
    choices=["nbv", "s-baseline"],
    default="nbv",
    help="What moves the robot: nbv (capture every candidate pose, then greedy next-best-view) or s-baseline (the "
    "fixed S path only, scripts/utils/s_baseline.py; no capture, its results are the evaluation's envs).",
)
parser.add_argument(
    "--run-S-baseline",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="--policy nbv only: before NBV, run the S-shaped baseline path (scripts/utils/s_baseline.py: 3 rows "
    "top-down from the top-left corner, end-effector straight on) and record it to baseline.h5 and metrics.json "
    "'baseline'; then reset and run NBV as usual. Default on; --no-run-S-baseline skips it.",
)
parser.add_argument(
    "--out-dir",
    type=str,
    default=None,
    help="Write capture.h5, nbv.h5 and metrics.json here instead of data/capture and data/evaluation.",
)
parser.add_argument(
    "--save-raw",
    action="store_true",
    help="Also write the raw camera images to a separate dump under data/capture_raw/ (debugging, and the input of "
    "scripts/check_capture_deltas.py). Off by default: NBV only needs the capture-time pose deltas.",
)
parser.add_argument(
    "--robot",
    type=str,
    default="ur10e",
    help="Name of the robot to use in the evaluation.",
    choices=["fr3", "ur10e", "panda"],
)


# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()
if args_cli.policy == "s-baseline" and args_cli.run_S_baseline is not None:
    parser.error("--run-S-baseline / --no-run-S-baseline only apply to --policy nbv (with s-baseline the S path is the "
                 "evaluation)")  # fmt: skip
if args_cli.run_S_baseline is None:
    args_cli.run_S_baseline = args_cli.policy == "nbv"
args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import data_utils.capture_data_logger as cdata_logger
import data_utils.evaluation_data_logger as edata_logger
import gymnasium as gym
import h5py
import json
import math
import yaml
import isaaclab.sim as sim_utils
import isaaclab.sim.views as sim_views
import isaaclab.utils.math as math_utils
import isaaclab_sensor_learning.tasks  # noqa: F401
import numpy as np
import pprint as pp
import os
import re
import time
import torch
import utils.pose_generator as pose_generator
import utils.trial_setup as trial_setup
import utils.s_baseline as s_baseline
from utils.profiling import LapTimer
from moo.objectives import EVALUATION_DEFINITIONS, POLICIES


from isaaclab.sim.utils import stage as stage_utils
from isaaclab.sim.utils import semantics as semantic_utils
from pxr import Usd, UsdGeom

from isaaclab.assets import Articulation
from isaaclab.scene import InteractiveScene
from isaaclab.utils.seed import configure_seed

from isaaclab_sensor_learning import DATA_DIR
from isaaclab_sensor_learning.nbv.nbv import INSTANCE_CLASSES, CoverageConfig, GainConfig, NBVEvaluator, ObservationConfig
from isaaclab_sensor_learning.nbv.reference_coverage import ReferenceCoverageTracker
from isaaclab_sensor_learning.nbv.termination import TerminationConfig, TerminationReason, TerminationTracker
from isaaclab_sensor_learning.tasks.direct.isaaclab_sensor_learning import PHYSICS_BACKEND_TASKS
from isaaclab_tasks.utils import parse_env_cfg




def phase_env_rows(nbv_evaluator, termination, reference, k_ref: int) -> list[dict]:
    """Per-env results of one phase (NBV or the S baseline), from its trackers and the evaluator's current counts."""
    coverage = nbv_evaluator.instance_coverage()
    fractions = nbv_evaluator.tree_bin_fraction(nbv_evaluator.coverage_config.bin_min_hits)
    extent = nbv_evaluator.instance_extent()
    k_hits_ref = 5  # the former objective's threshold (>= 5 hits in total)
    envs = []
    for env_id, (term_row, ref_row) in enumerate(zip(termination.summary(), reference.summary())):
        env_key = f"env_{env_id}"
        envs.append({
            **term_row,
            **ref_row,
            "objective_bin_fraction": fractions[env_id],  # F1 / F2: the whole tree's bin fraction
            "coverage_total": coverage[env_key]["total"]["seen"][k_ref],
            "coverage_total_hits": coverage[env_key]["total"]["seen_hits"][k_hits_ref],
            "coverage": {cls: {str(k): v for k, v in st["seen"].items()} for cls, st in coverage[env_key].items()},
            "coverage_hits": {
                cls: {str(k): v for k, v in st["seen_hits"].items()} for cls, st in coverage[env_key].items()
            },
            # reported only: detection with bins needing >= m hits, and the fraction of bins with >= m hits (m as key)
            "coverage_by_bin_hits": {
                cls: {str(m): {str(k): v for k, v in by_k.items()} for m, by_k in st["seen_by_bin_hits"].items()}
                for cls, st in coverage[env_key].items()
            },
            "bin_fraction": {
                cls: {str(m): v for m, v in st["bin_fraction"].items()} for cls, st in coverage[env_key].items()
            },
            "extent": {cls: {str(k): v for k, v in by_k.items()} for cls, by_k in extent[env_key].items()},
        })
    return envs


def build_metrics(
    envs: list[dict], termination_config: dict, timing: dict, n_envs: int, baseline: dict | None = None
) -> dict:
    """
    Raw per-env results for the NSGA problem (scripts/moo/sensor_cfg_problem.py), which turns them into objectives.

    ``envs`` are the evaluated policy's rows (``phase_env_rows``): NBV's, or with --policy s-baseline the S path's.
    With --policy nbv, the S baseline, if run, is under "baseline" (``run_s_baseline``), measured the same way.

    The objectives (scripts/moo/objectives.py) use "objective_bin_fraction" (the whole tree's bin fraction at
    bin_min_hits); the time to "reference_bin_fraction" is reported. Instance coverage is reported: "seen" =
    fraction of instances with >= k bins that have >= bin_min_hits hits each (k = --req-instance-counts, which also
    drives --coverage-target); "seen_hits" = the former rule, >= k hits in total, kept for comparison with earlier
    runs. Keys k are strings for JSON.
    """
    with open(args_cli.rig_yaml_path) as f:
        rig = yaml.safe_load(f)
    return {
        "status": "ok",
        "rig": {"name": rig.get("name"), "rig_yaml_path": os.path.abspath(args_cli.rig_yaml_path),
                "n_sensors": len(rig["sensors"]), "derived": rig.get("derived")},
        "config": {
            "physics_backend": args_cli.physics_backend,
            "task": args_cli.task or PHYSICS_BACKEND_TASKS[args_cli.physics_backend],
            "n_envs": n_envs,
            "reference_bin_fraction": args_cli.reference_bin_fraction,
            "policy": POLICIES[args_cli.policy],
            "objectives": EVALUATION_DEFINITIONS,
            "coverage_rule": {"bin_min_hits": args_cli.req_bin_counts, "instance_min_bins": args_cli.req_instance_counts},
            "termination": termination_config,
        },
        "envs": envs,
        "baseline": baseline,  # the S baseline (same per-env fields); None with --no-run-S-baseline or --policy s-baseline
        "timing": timing,
    }


def write_progress(phase: str, **fields) -> None:
    """
    With --out-dir: overwrite <out_dir>/progress.json (atomically) so the NSGA driver can show progress within this
    rig. phase is "capture" (done / total poses) or "nbv" (t / budget seconds of NBV sim time).
    """
    if not args_cli.out_dir:
        return
    os.makedirs(args_cli.out_dir, exist_ok=True)
    path = os.path.join(args_cli.out_dir, "progress.json")
    with open(path + ".tmp", "w") as f:
        json.dump({"phase": phase, **fields}, f)
    os.replace(path + ".tmp", path)
    return


# Goal reached: the EEF within GOAL_POS_TOL_M per axis and GOAL_ROT_TOL_RAD of the goal pose. (Until 2026-11-04 the
# orientation tolerance was 0.0065 rad = 0.37 deg; a VL53L8CX zone spans ~6-8 deg, so 0.5 deg is still ~1/12 of a zone.)
GOAL_POS_TOL_M = 0.003
GOAL_ROT_TOL_RAD = math.radians(0.5)


def raw_capture_path(datetime_id: str) -> str:
    """
    Where --save-raw writes the raw images: never next to the summaries, under data/capture_raw/. NSGA evaluations
    (--out-dir data/runs/<run_id>/evals/<rig_id>) go to data/capture_raw/<run_id>/<rig_id>/; other runs to
    data/capture_raw/. The capture file's ``raw_data_path`` attr points here.
    """
    raw_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "capture_raw")
    if args_cli.out_dir:
        out_dir = os.path.abspath(args_cli.out_dir)
        rig_id, run_id = os.path.basename(out_dir), os.path.basename(os.path.dirname(os.path.dirname(out_dir)))
        raw_dir = os.path.join(raw_dir, run_id, rig_id)
    return os.path.join(raw_dir, f"SL-PDC_{datetime_id}_raw.h5")


def write_metrics(out_dir: str, metrics: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    return


def main():
    wall_start = time.perf_counter()  # wall-clock timing of setup / capture / NBV, printed and saved at the end
    configure_seed(seed=args_cli.seed)

    task = args_cli.task or PHYSICS_BACKEND_TASKS[args_cli.physics_backend]
    print(f"[INFO]: physics backend {args_cli.physics_backend}, task {task}")
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric)
    # create environment
    env = gym.make(task, cfg=env_cfg, rig_yaml_path=args_cli.rig_yaml_path)

    print(f"[INFO]: Gym observation space: {env.observation_space}")
    print(f"[INFO]: Gym action space: {env.action_space}")

    # reset environment
    env.reset()
    robot: Articulation = env.unwrapped.robot
    robot_entity_cfg = env.unwrapped.robot_entity_cfg
    sensors: dict = env.unwrapped.sensors
    scene: InteractiveScene = env.unwrapped.scene
    sim: sim_utils.SimulationContext = env.unwrapped.sim
    cuda_device = env.unwrapped.device
    n_envs = env.unwrapped.num_envs
    physics_dt = env.unwrapped.physics_dt
    decimation = env.unwrapped.cfg.decimation

    discrete_poses, trial_metadata = trial_setup.default_discrete_poses(seed=args_cli.seed, n_envs=n_envs, robot=robot)
    with h5py.File(os.path.join(DATA_DIR, "joint_states/joint_states.h5"), "r") as f:
        all_joint_states: np.ndarray = f["joint_states"][()]
    # --policy s-baseline renders live along its fixed path: no candidate poses to capture (the capture file then holds
    # only the tree / sensor / scene metadata the evaluator and the plots read)
    joint_states_data = all_joint_states[: 0 if args_cli.policy == "s-baseline" else args_cli.max_capture_poses]
    # the full grid, row-aligned with joint_states.h5 (the S baseline's waypoints and their captured joint solutions,
    # independent of --max-capture-poses)
    grid_poses = discrete_poses[: len(all_joint_states)]
    # The capture file is sized by the poses actually visited (fewer than the grid with --max_capture_poses)
    n_poses = len(joint_states_data)
    discrete_poses = discrete_poses[:n_poses]
    trial_metadata["poses"], trial_metadata["n_poses"] = discrete_poses, n_poses
    tree_metadata = trial_setup.get_tree_metadata(env=env)
    sensor_metadata = trial_setup.get_sensor_metadata(sensors=sensors)

    # Set up capture data logger
    # same id as trial_metadata, so the capture file name can't drift from it (the logger used its own now())
    observation_cfg = ObservationConfig()
    cdlog = cdata_logger.CaptureDataLogger(
        datetime_id=trial_metadata["datetime_id"],
        file_path=os.path.join(args_cli.out_dir, "capture.h5") if args_cli.out_dir else None,
        max_incidence_deg=observation_cfg.max_incidence_angle,  # pixel mask of the capture-time pose deltas
        device=cuda_device,
        raw_file_path=raw_capture_path(trial_metadata["datetime_id"]) if args_cli.save_raw else None,
    )
    cdlog.save_trial_metadata(trial_metadata=trial_metadata)
    cdlog.save_tree_metadata(tree_metadata=tree_metadata)
    cdlog.save_scene_frames(env_origins=scene.env_origins, robot_base_pose_w=robot.data.root_pose_w.torch)
    cdlog.save_sensor_metadata(sensor_metadata=sensor_metadata, n_poses=n_poses)

    # # Print list of all prims in the scene for debugging
    # from isaaclab.sim.utils.stage import get_current_stage
    # stage = get_current_stage()

    # print(sum(1 for _ in stage.Traverse()), sum(1 for p in stage.Traverse() if p.IsA(UsdGeom.Xformable)), sum(1 for p in stage.Traverse() if p.IsA(UsdGeom.Camera)))
    # import sys; sys.exit(0)

    # simulate environment
    pose_idx = 0
    # step_count = 0
    # step_count_limit = 500
    # max_steps = 0
    # avg_step_count = 0
    # total_steps = 0
    # skipped_poses = []
    # last_obs = False
    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim_index(position=joint_pos, velocity=joint_vel)
    robot.actuators.target_command.set_position_index(value=joint_pos, joint_ids=robot_entity_cfg.joint_ids)
    # Capture teleports between poses, so sim time is meaningless here. Advancing the scene by the longest sensor
    # update period marks every camera outdated, forcing a fresh render after each teleport.
    capture_dt = max(float(sensor.cfg.update_period) for sensor in sensors.values())
    sim.step()
    scene.update(capture_dt)

    time.sleep(5.0)  # wait for the simulation to stabilize

    wall_capture_start = time.perf_counter()
    capture_timer = LapTimer(enabled=args_cli.profile)
    for joint_state in joint_states_data:
        capture_timer.start()
        print(f"\rpose iter: {pose_idx+1}/{len(joint_states_data)}", end="")
        if pose_idx % 10 == 0:
            write_progress("capture", done=pose_idx, total=len(joint_states_data))
        capture_timer.lap("print_progress")
        joint_state_t = torch.tensor(joint_state, dtype=torch.float32, device=cuda_device).repeat(n_envs, 1)
        joint_vel_t = torch.zeros_like(joint_state_t, device=cuda_device)
        robot.write_joint_state_to_sim_index(position=joint_state_t, velocity=joint_vel_t)
        robot.actuators.target_command.set_position_index(value=joint_state_t, joint_ids=robot_entity_cfg.joint_ids)
        frames_before = {name: sensor.frame.torch.clone() for name, sensor in sensors.items()}
        capture_timer.lap("teleport")
        sim.step()
        capture_timer.lap("sim_step")
        scene.update(capture_dt)  # force a fresh render of every camera at the new pose (see capture_dt)
        capture_timer.lap("scene_update_render")

        robot_eef_w = robot.data.body_pose_w.torch[:, robot.find_bodies("ur10e__wrist_3_link")[0]].reshape(-1, 7)

        observations, rewards, terminated, truncated, info = env.step(action=joint_state_t)
        capture_timer.lap("env_step")
        stale = [name for name, sensor in sensors.items() if not torch.all(sensor.frame.torch > frames_before[name])]
        if stale:
            raise RuntimeError(f"Pose {pose_idx}: no new frame rendered for {stale}; capture would store stale images.")
        capture_timer.lap("stale_frame_check")

        
        
        if pose_idx == len(joint_states_data) - 1:
            cdlog.save_pose_observations(observations=observations, idx=pose_idx, last_obs=True)
            cdlog.save_actual_poses(poses=robot_eef_w.detach(), idx=pose_idx, last_obs=True)
        else:
            cdlog.save_pose_observations(observations=observations, idx=pose_idx, last_obs=False)
            cdlog.save_actual_poses(poses=robot_eef_w.detach(), idx=pose_idx, last_obs=False)
        capture_timer.lap("log_observations")  # GPU -> CPU copies, buffering, compressed h5 writes
        pose_idx += 1
    cdlog.save_labels_dict()  # render id -> prim path maps, needed by the NBV evaluator to bin stored observations
    wall_capture_end = time.perf_counter()
    if args_cli.profile:
        print("\n" + capture_timer.report(f"capture, {n_poses} poses x {n_envs} envs"))


    env.unwrapped.update_sim_state("evaluate")  # enables the IK controller in _apply_action
    print(f"\n[INFO]: Pose data capture complete. Proceeding to NBV evaluation loop.")

    # reset environment
    env.reset()
    #################################################################################################################
    #################################################################################################################

    # trial data path
    trial_data_path = os.path.abspath(cdlog.datafile_path)
    # print(os.path.exists(trial_data_path))
    if not os.path.exists(trial_data_path):
        raise FileNotFoundError (f"Trial data file not found: {trial_data_path}")

    # Set up nbv evaluation data logger
    capture_data_dict = {"n_envs": n_envs, "datetime_id": trial_metadata["datetime_id"]}
    evaluation_metadata = {
        "seed": args_cli.seed,
        "datetime_id": trial_metadata["datetime_id"],
        "associated_data": f"SL_PDC_{trial_metadata['datetime_id']}",
    }
    timestamp_metadata = {"physics_dt": physics_dt, "decimation": decimation}
    if args_cli.policy == "nbv":
        evlog = edata_logger.EvaluationDataLogger(
            capture_data_dict=capture_data_dict,
            file_path=os.path.join(args_cli.out_dir, "nbv.h5") if args_cli.out_dir else None,
        )
        evlog.save_evaluation_metadata(evaluation_metadata=evaluation_metadata)
        evlog.save_timestamp_metadata(timestamp_metadata=timestamp_metadata)
        evlog.save_joint_position_metadata(joint_position_metadata={"n_dof": robot.num_joints})
        evlog.save_nbv_goal_metadata()
        evlog.save_sparse_bin_count_metadata()
        evlog.save_pose_metadata()

    # Coverage evaluator (observation_cfg is created before capture: capture-time deltas use its incidence limit)
    gain_cfg = GainConfig()
    # coverage rule from --req-bin-counts / --req-instance-counts; the reported thresholds always include 1 and 5
    coverage_cfg = CoverageConfig(
        bin_min_hits=args_cli.req_bin_counts,
        instance_min_bins=tuple(sorted({1, 5, args_cli.req_instance_counts})),
        report_bin_min_hits=tuple(sorted({1, 5, args_cli.req_bin_counts})),
    )
    nbv_evaluator = NBVEvaluator(
        n_envs=n_envs,
        trial_data_path=trial_data_path,
        observation_config=observation_cfg,
        gain_config=gain_cfg,
        coverage_config=coverage_cfg,
    )

    eef_body_id = robot.find_bodies("ur10e__wrist_3_link")[0]

    def reached(goal_actions: torch.Tensor, eef_w: torch.Tensor, base_w: torch.Tensor) -> torch.Tensor:
        """Per env: EEF within GOAL_POS_TOL_M per axis and GOAL_ROT_TOL_RAD of its goal (base-frame position)."""
        pos_ok = torch.isclose(goal_actions[:, 0:3] + base_w[:, 0:3], eef_w[:, 0:3], rtol=0.0, atol=GOAL_POS_TOL_M)
        rot_err = math_utils.quat_error_magnitude(goal_actions[:, 3:7], eef_w[:, 3:7])
        return pos_ok.all(dim=1) & (rot_err <= GOAL_ROT_TOL_RAD)

    def reset_robot_to_default() -> None:
        """
        The robot's start state for a phase (the S baseline, NBV): default joint positions, zero velocities, and the
        joint position targets at the default too (as the capture loop sets them), so the settling step below holds
        the pose instead of pulling toward whatever target was last commanded (the last capture pose, or the last S
        waypoint). Until 2026-11-20 the targets were left as they were, so NBV's start depended on the capture order.
        """
        default_pos = robot.data.default_joint_pos.clone()
        robot.write_joint_state_to_sim_index(position=default_pos, velocity=robot.data.default_joint_vel.clone())
        robot.actuators.target_command.set_position_index(value=default_pos, joint_ids=robot_entity_cfg.joint_ids)
        robot.reset()
        scene.write_data_to_sim()  # hand the targets to the solver (env.step does this; a bare sim.step does not)
        sim.step()
        scene.update(physics_dt)
        return

    def run_s_baseline() -> dict:
        """
        The S baseline (scripts/utils/s_baseline.py): every env follows the same fixed waypoints, from the top row
        down, starting top-left, end-effector straight on. The approach from the default pose to the first waypoint is not recorded; then
        the path is recorded to baseline.h5 exactly as NBV records nbv.h5 (live binning, coverage rule, reference
        coverage time, termination table). An env stops when it has visited its last waypoint (PATH_COMPLETE), or as
        NBV: too many waypoint timeouts (UNREACHABLE_GOALS) or the NBV time budget, kept as a safety cap.

        :return: the ``baseline`` block of metrics.json.
        """
        wall_s_start = time.perf_counter()
        path_poses, path_ids = s_baseline.s_path(grid_poses)  # path_ids: grid row per goal, -1 = inserted (off-grid)
        waypoints = torch.tensor(path_poses, dtype=torch.float32, device=cuda_device)
        n_wp = len(path_ids)
        print(f"[INFO]: S baseline: {n_wp} waypoints (grid poses {path_ids}; -1 = a split row change's step)")
        s_cfg = TerminationConfig(
            coverage_target=None,  # a fixed path runs to its end
            coverage_min_bins=args_cli.req_instance_counts,
            plateau_window_goals=10**9,  # no plateau stop on a fixed path
        )
        if args_cli.max_nbv_time_s is not None:
            s_cfg.max_sim_time_s = args_cli.max_nbv_time_s
        s_tracker = TerminationTracker(n_envs=n_envs, config=s_cfg)
        s_reference = ReferenceCoverageTracker(n_envs=n_envs, reference_coverage=args_cli.reference_bin_fraction)
        s_log = edata_logger.EvaluationDataLogger(
            capture_data_dict=capture_data_dict,
            file_path=os.path.join(args_cli.out_dir, "baseline.h5") if args_cli.out_dir else os.path.join(
                DATA_DIR, "evaluation", f"SL-PDEVAL_{trial_metadata['datetime_id']}_baseline.h5"),
        )  # fmt: skip
        s_log.save_evaluation_metadata(evaluation_metadata={**evaluation_metadata, "policy": "s_baseline"})
        s_log.save_timestamp_metadata(timestamp_metadata=timestamp_metadata)
        s_log.save_joint_position_metadata(joint_position_metadata={"n_dof": robot.num_joints})
        s_log.save_nbv_goal_metadata()
        s_log.save_sparse_bin_count_metadata()
        s_log.save_pose_metadata()

        reset_robot_to_default()
        base_w = robot.data.root_pose_w.torch
        s_log.save_scene_frames(env_origins=scene.env_origins, robot_base_pose_w=base_w)
        s_actions = torch.zeros((n_envs, 7), dtype=torch.float32, device=cuda_device)
        target = [0] * n_envs  # waypoint index each env is heading for

        def command(env_id: int, k: int) -> None:
            target[env_id] = k
            s_actions[env_id] = waypoints[k]
            # the waypoint's captured joints (stuck fallback); an inserted off-grid goal has none (no fallback)
            if path_ids[k] >= 0 and hasattr(env.unwrapped, "set_goal_joint_hint"):
                env.unwrapped.set_goal_joint_hint(env_id, all_joint_states[path_ids[k]], s_actions[env_id])
            return

        # approach the first waypoint (not recorded); every env must get there
        for env_id in range(n_envs):
            command(env_id, 0)
        approach_start = env.unwrapped.common_step_counter
        while True:
            env.step(s_actions)
            eef_w = robot.data.body_pose_w.torch[:, eef_body_id].reshape(-1, 7)
            if bool(reached(s_actions, eef_w, robot.data.root_pose_w.torch).all()):
                break
            if physics_dt * decimation * (env.unwrapped.common_step_counter - approach_start) > s_cfg.goal_timeout_s:
                late = torch.nonzero(~reached(s_actions, eef_w, robot.data.root_pose_w.torch)).flatten().tolist()
                raise RuntimeError(f"S baseline: envs {late} did not reach the first waypoint within "
                                   f"{s_cfg.goal_timeout_s} s")  # fmt: skip
        s_start_step = env.unwrapped.common_step_counter
        s_start_time = physics_dt * decimation * s_start_step
        for env_id in range(n_envs):
            s_tracker.on_goal_assigned(env_id, 0.0, 0, best_score=1.0)
            command(env_id, 1)
            s_log.save_nbv_goal(env_id=env_id, timestamp=s_start_time, nbv_goal=s_actions[env_id])

        last_obs = False
        while simulation_app.is_running():
            with torch.inference_mode():
                current_step = env.unwrapped.common_step_counter
                curr_time = physics_dt * decimation * current_step
                s_step, s_time = current_step - s_start_step, curr_time - s_start_time
                s_log.save_timestamp(timestamp=curr_time, last_obs=last_obs)
                if s_step % 120 == 0:
                    write_progress("baseline", done=min(target), total=n_wp - 1, t=s_time)
                observations, rewards, terminated, truncated, info = env.step(s_actions)
                frames = {name: sensor.frame.torch for name, sensor in sensors.items()}
                _, _, sparse_bin_updates = nbv_evaluator.update_bin_count_scores_from_observation(
                    env_ids=torch.tensor(s_tracker.active_env_ids, dtype=torch.long), observations=observations,
                    frames=frames,
                )  # fmt: skip
                s_log.save_sparse_bin_counts(
                    timestamp=curr_time, sparse_bin_updates=sparse_bin_updates, last_obs=last_obs
                )
                base_w = robot.data.root_pose_w.torch
                eef_w = robot.data.body_pose_w.torch[:, eef_body_id].reshape(-1, 7)
                eef_b = torch.cat([eef_w[:, 0:3] - base_w[:, 0:3], eef_w[:, 3:7]], axis=1)
                s_log.save_poses(poses=eef_b, last_obs=last_obs)
                s_log.save_joint_positions(joint_positions=robot.data.joint_pos.torch, last_obs=last_obs)

                coverage_now = nbv_evaluator.instance_coverage(min_bins=(s_cfg.coverage_min_bins,), with_hits=False)
                coverage_total = {
                    env_id: coverage_now[f"env_{env_id}"]["total"]["seen"][s_cfg.coverage_min_bins]
                    for env_id in range(n_envs)
                }
                s_reference.update(
                    s_time, objective_fraction(), eef_b[:, 0:3].cpu().numpy(), active_env_ids=s_tracker.active_env_ids
                )
                for env_id in s_tracker.update(s_time, s_step, coverage_total):  # time budget (safety cap)
                    s_actions[env_id] = eef_b[env_id]

                at_goal = reached(s_actions, eef_w, base_w)
                for env_id in s_tracker.active_env_ids:
                    if bool(at_goal[env_id]):
                        stopped = s_tracker.on_goal_reached(env_id, s_time, s_step)
                    elif s_tracker.goal_timed_out(env_id, s_time):
                        stopped = s_tracker.on_goal_timeout(env_id, s_time, s_step)  # may stop (unreachable)
                    else:
                        continue
                    if not stopped and target[env_id] == n_wp - 1:
                        stopped = s_tracker.finish(env_id, TerminationReason.PATH_COMPLETE, s_time, s_step)
                    if stopped:
                        s_actions[env_id] = eef_b[env_id]  # hold
                        continue
                    s_tracker.on_goal_assigned(env_id, s_time, s_step, best_score=1.0)
                    command(env_id, target[env_id] + 1)
                    s_log.save_nbv_goal(env_id=env_id, timestamp=curr_time, nbv_goal=s_actions[env_id])

                if last_obs:
                    s_log.save_bin_counts(bin_counts=nbv_evaluator.binned_tree.bin_counts)
                    s_log.save_instance_coverage(instance_coverage=nbv_evaluator.instance_coverage())
                    s_log.save_instance_extent(**extent_log_args())
                    s_log.save_termination(rows=s_tracker.summary(), config=s_tracker.config_dict())
                    s_timing = {"baseline_s": time.perf_counter() - wall_s_start, "baseline_sim_time_s": s_time}
                    s_log.save_run_timing(s_timing)
                    rows = s_tracker.summary()
                    print(f"[INFO]: S baseline done in {s_time:.1f} s sim ({s_timing['baseline_s']:.1f} s wall): "
                          + ", ".join(f"env_{r['env_id']} {r['reason_name']} cov {r['final_coverage']:.3f}" for r in rows))  # fmt: skip
                    return {
                        "policy": "s_baseline",
                        "waypoint_pose_ids": path_ids,  # -1: an inserted step of a split row change
                        "waypoints": np.round(path_poses, 6).tolist(),
                        "split_row_changes": {str(k): v for k, v in s_baseline.S_SPLIT_ROW_CHANGES.items()},
                        "rows_yz": [list(r) for r in s_baseline.S_ROWS_YZ],
                        "points_per_row": s_baseline.S_POINTS_PER_ROW,
                        "termination": s_tracker.config_dict(),
                        "envs": phase_env_rows(nbv_evaluator, s_tracker, s_reference, s_cfg.coverage_min_bins),
                        "timing": s_timing,
                    }
                if s_tracker.all_done:
                    last_obs = True  # one more pass logs and saves the final state, as the NBV loop
        raise RuntimeError("S baseline: the simulation app stopped before the path finished")

    def objective_fraction() -> dict[int, float]:
        """Per env: the whole tree's bin fraction (bins with >= --req-bin-counts hits): F1, and the reported time."""
        return nbv_evaluator.tree_bin_fraction(args_cli.req_bin_counts)

    def extent_log_args() -> dict:
        """Arguments of EvaluationDataLogger.save_instance_extent for the evaluator's current counts."""
        return dict(
            instance_extent=nbv_evaluator.instance_extent(),
            per_instance={
                env_key: {
                    k: nbv_evaluator.instance_extent_per_instance(env_key, k) for k in coverage_cfg.instance_min_hits
                }
                for env_key in nbv_evaluator.binned_tree.bin_counts
            },
            instance_class_ids=nbv_evaluator.instance_class_ids,
            class_names=INSTANCE_CLASSES,
            config={
                "instance_min_hits": list(coverage_cfg.instance_min_hits),
                "instance_min_bins": list(coverage_cfg.instance_min_bins),
                "bin_min_hits": coverage_cfg.bin_min_hits,
                "continuity_min_length_frac": coverage_cfg.continuity_min_length_frac,
                "continuity_max_gap_bins": coverage_cfg.continuity_max_gap_bins,
            },  # per-class dicts are flattened to "<name>/<class>" attrs by the logger
        )

    baseline = None
    wall_baseline_start = time.perf_counter()
    if args_cli.policy == "s-baseline":  # the S path is the evaluation: no NBV
        result = run_s_baseline()
        wall_end = time.perf_counter()
        timing = {
            "setup_s": wall_capture_start - wall_start,  # includes the 5 s settle sleep
            "capture_s": wall_capture_end - wall_capture_start,  # no poses captured
            "baseline_s": wall_end - wall_baseline_start,
            "total_s": wall_end - wall_start,
            "baseline_sim_time_s": result["timing"]["baseline_sim_time_s"],
        }
        print(f"[TIMER]: setup {timing['setup_s']:.1f} s | S path {timing['baseline_s']:.1f} s for "
              f"{timing['baseline_sim_time_s']:.1f} s sim | total {timing['total_s']:.1f} s")  # fmt: skip
        if args_cli.out_dir:
            metrics = build_metrics(envs=result["envs"], termination_config=result["termination"], timing=timing,
                                    n_envs=n_envs)  # fmt: skip
            path_keys = ("waypoint_pose_ids", "waypoints", "rows_yz", "points_per_row", "split_row_changes")
            metrics["s_path"] = {k: result[k] for k in path_keys}
            write_metrics(args_cli.out_dir, metrics)
            print(f"[INFO]: Wrote {os.path.join(args_cli.out_dir, 'metrics.json')}")
        nbv_evaluator.close()
        env.close()
        return
    if args_cli.run_S_baseline:
        baseline = run_s_baseline()
        # NBV starts as it does without the baseline: no observations, no goal state, a fresh env reset (as after the
        # capture: restarts the sensors' update timers and the render cadence), robot back at its default pose below
        nbv_evaluator.reset_observations()
        if hasattr(env.unwrapped, "reset_nbv_motion"):
            env.unwrapped.reset_nbv_motion()
        env.unwrapped.update_sim_state("evaluate")
        env.reset()
    wall_nbv_start = time.perf_counter()

    # NBV sim setup
    reset_robot_to_default()
    # Get the robot's end-effector pose in world frame
    robot_eef_w = robot.data.body_pose_w.torch[:, robot.find_bodies("ur10e__wrist_3_link")[0]].reshape(-1, 7)
    robot_base_w = robot.data.root_pose_w.torch
    evlog.save_scene_frames(env_origins=scene.env_origins, robot_base_pose_w=robot_base_w)

    # Per-env termination (see nbv/termination.py); finished envs hold their pose and stop binning
    termination_cfg = TerminationConfig(
        coverage_target=args_cli.coverage_target, coverage_min_bins=args_cli.req_instance_counts
    )
    if args_cli.max_nbv_time_s is not None:
        termination_cfg.max_sim_time_s = args_cli.max_nbv_time_s
    tracker = TerminationTracker(n_envs=n_envs, config=termination_cfg)
    reference_tracker = ReferenceCoverageTracker(n_envs=n_envs, reference_coverage=args_cli.reference_bin_fraction)

    visited = torch.zeros(nbv_evaluator.poses.shape[:2], dtype=torch.bool, device=cuda_device)  # poses used as goals
    actions = torch.zeros((n_envs, 7), dtype=torch.float32, device=cuda_device)  # (pos in base frame, quat world)

    def hold_pose(env_id: int, eef_w: torch.Tensor, base_w: torch.Tensor) -> None:
        """Freeze a finished env at its current EEF pose."""
        actions[env_id] = torch.cat((eef_w[env_id, 0:3] - base_w[env_id, 0:3], eef_w[env_id, 3:7]))
        return

    def assign_goals(env_ids: list[int], eef_w: torch.Tensor, base_w: torch.Tensor, t: float, step: int, t_abs: float):
        """Choose and command the next best pose for env_ids; envs that cannot continue are finished and held."""
        if not env_ids:
            return
        candidates, exhausted = nbv_evaluator.get_candidate_pose_idxs(
            curr_poses=eef_w, env_ids=env_ids, visited=visited, max_radius=termination_cfg.max_search_radius
        )
        nbv_timer.lap("candidate_search")
        for env_id in exhausted:
            tracker.finish(env_id, TerminationReason.CANDIDATES_EXHAUSTED, t, step)
            hold_pose(env_id, eef_w, base_w)
        remaining = [e for e in env_ids if e not in exhausted]
        if not remaining:
            return
        best, scores = nbv_evaluator.compute_env_info_gain_from_pose_idxs(
            env_ids=torch.tensor(remaining, device=cuda_device), closest_idxs=candidates, return_scores=True
        )
        for (env_id, pose_id), score in zip(best.tolist(), scores.tolist()):
            if tracker.on_goal_assigned(env_id, t, step, best_score=score):  # gain floor or goal budget reached
                hold_pose(env_id, eef_w, base_w)
                continue
            visited[env_id, pose_id] = True
            goal_pose_w = nbv_evaluator.poses[env_id, pose_id]
            actions[env_id] = torch.cat((goal_pose_w[0:3] - base_w[env_id, 0:3], goal_pose_w[3:7]))
            # NBVMotionMixin envs (newton/, physx/): the goal's captured joints, for the stuck fallback
            if hasattr(env.unwrapped, "set_goal_joint_hint"):
                env.unwrapped.set_goal_joint_hint(env_id, joint_states_data[pose_id], actions[env_id])
            evlog.save_nbv_goal(env_id=env_id, timestamp=t_abs, nbv_goal=actions[env_id])
        return

    # NBV profiling timer (created before the initial goals: assign_goals laps it; laps before start() are no-ops)
    nbv_timer = LapTimer(enabled=args_cli.profile)
    nbv_evaluator.timer = nbv_timer if args_cli.profile else None  # laps delta loading / scoring inside assign_goals

    # Initial goals from the default pose
    nbv_start_step = env.unwrapped.common_step_counter  # common_step_counter keeps counting from the capture pass
    nbv_start_time = physics_dt * decimation * nbv_start_step
    robot_eef_w = robot.data.body_pose_w.torch[:, eef_body_id].reshape(-1, 7)
    robot_base_w = robot.data.root_pose_w.torch
    assign_goals(list(range(n_envs)), robot_eef_w, robot_base_w, t=0.0, step=0, t_abs=nbv_start_time)

    last_obs = False

    # NBV loop
    while simulation_app.is_running():
        nbv_timer.start()
        with torch.inference_mode():
            # Log all timestamps
            current_step = env.unwrapped.common_step_counter
            curr_time = physics_dt * decimation * current_step
            nbv_step, nbv_time = current_step - nbv_start_step, curr_time - nbv_start_time
            evlog.save_timestamp(timestamp=curr_time, last_obs=last_obs)
            if nbv_step % 120 == 0:  # ~1 s of sim time
                write_progress(
                    "nbv", t=nbv_time, budget=termination_cfg.max_sim_time_s, active_envs=len(tracker.active_env_ids)
                )
            nbv_timer.lap("log_timestamp")

            # Get observations and save the sparse bin updates (finished envs are no longer binned)
            observations, rewards, terminated, truncated, info = env.step(actions)
            nbv_timer.lap("env_step")
            # Sensors render at data_rate_hz, slower than physics; frame counters let the evaluator skip repeats.
            frames = {name: sensor.frame.torch for name, sensor in sensors.items()}
            info_gains, dense_bin_updates, sparse_bin_updates = nbv_evaluator.update_bin_count_scores_from_observation(
                env_ids=torch.tensor(tracker.active_env_ids, dtype=torch.long), observations=observations, frames=frames
            )
            nbv_timer.lap("live_binning")
            evlog.save_sparse_bin_counts(timestamp=curr_time, sparse_bin_updates=sparse_bin_updates, last_obs=last_obs)
            nbv_timer.lap("log_sparse_bins")

            # #################################################################
            # check if the robot's end-effector is close to the goal pose
            # #################################################################
            robot_base_w = robot.data.root_pose_w.torch
            robot_eef_w = robot.data.body_pose_w.torch[:, eef_body_id].reshape(-1, 7)

            # Save eef poses in base frame
            robot_position_b = robot_eef_w[:, 0:3] - robot_base_w[:, 0:3]
            robot_eef_b = torch.cat([robot_position_b, robot_eef_w[:, 3:7]], axis=1)
            evlog.save_poses(poses=robot_eef_b, last_obs=last_obs)

            # Save joint positions
            robot_joint_pos = robot.data.joint_pos.torch
            evlog.save_joint_positions(joint_positions=robot_joint_pos, last_obs=last_obs)
            nbv_timer.lap("log_poses_joints")

            # Per-step termination checks: coverage target and time budget
            coverage_now = nbv_evaluator.instance_coverage(
                min_bins=(termination_cfg.coverage_min_bins,), with_hits=False
            )
            coverage_total = {
                env_id: coverage_now[f"env_{env_id}"]["total"]["seen"][termination_cfg.coverage_min_bins]
                for env_id in range(n_envs)
            }
            nbv_timer.lap("coverage")
            reference_tracker.update(
                nbv_time, objective_fraction(), robot_eef_b[:, 0:3].cpu().numpy(), active_env_ids=tracker.active_env_ids
            )
            for env_id in tracker.update(nbv_time, nbv_step, coverage_total):
                hold_pose(env_id, robot_eef_w, robot_base_w)
            nbv_timer.lap("termination")

            goal_position_w = actions.clone().detach()[:, 0:3] + robot_base_w[:, 0:3]
            # position
            positions_close = torch.isclose(goal_position_w[:, 0:3], robot_eef_w[:, 0:3], rtol=0.0, atol=GOAL_POS_TOL_M)
            # orientation
            quat_diff_err = math_utils.quat_error_magnitude(actions[:, 3:7], robot_eef_w[:, 3:7])
            orientations_close = torch.isclose(quat_diff_err, torch.tensor(0.0), rtol=0.0, atol=GOAL_ROT_TOL_RAD)
            goal_reached = positions_close.all(dim=1) & orientations_close

            # Active envs that reached their goal or timed out on it get a new goal
            envs_change_goal = []
            for env_id in tracker.active_env_ids:
                if bool(goal_reached[env_id]):
                    stopped = tracker.on_goal_reached(env_id, nbv_time, nbv_step)  # may stop (plateau)
                elif tracker.goal_timed_out(env_id, nbv_time):
                    stopped = tracker.on_goal_timeout(env_id, nbv_time, nbv_step)  # may stop (unreachable)
                else:
                    continue
                if stopped:
                    hold_pose(env_id, robot_eef_w, robot_base_w)
                else:
                    envs_change_goal.append(env_id)
            nbv_timer.lap("goal_checks")
            assign_goals(envs_change_goal, robot_eef_w, robot_base_w, t=nbv_time, step=nbv_step, t_abs=curr_time)
            nbv_timer.lap("assign_goals")  # candidate search + NBV scoring

            if last_obs:
                evlog.save_bin_counts(bin_counts=nbv_evaluator.binned_tree.bin_counts)
                evlog.save_instance_coverage(instance_coverage=nbv_evaluator.instance_coverage())
                evlog.save_instance_extent(**extent_log_args())
                evlog.save_termination(rows=tracker.summary(), config=tracker.config_dict())
                wall_end = time.perf_counter()
                timing = {
                    "setup_s": wall_capture_start - wall_start,  # includes the 5 s settle sleep
                    "capture_s": wall_capture_end - wall_capture_start,
                    "baseline_s": wall_nbv_start - wall_baseline_start,  # 0 with --no-run-S-baseline
                    "nbv_s": wall_end - wall_nbv_start,
                    "total_s": wall_end - wall_start,
                    "nbv_sim_time_s": nbv_time,
                    "n_capture_poses": n_poses,
                    "print_coverage": bool(args_cli.print_coverage),
                    "profiled": bool(args_cli.profile),
                    **capture_timer.as_dict("profile/capture"),
                    **nbv_timer.as_dict("profile/nbv"),
                }
                evlog.save_run_timing(timing)
                print(
                    f"[TIMER]: setup {timing['setup_s']:.1f} s | capture {timing['capture_s']:.1f} s "
                    f"({n_poses} poses, {timing['capture_s'] / max(n_poses, 1):.3f} s/pose) | "
                    f"S baseline {timing['baseline_s']:.1f} s | "
                    f"NBV {timing['nbv_s']:.1f} s for {nbv_time:.1f} s sim "
                    f"(real-time factor {nbv_time / max(timing['nbv_s'], 1e-9):.3f}) | total {timing['total_s']:.1f} s"
                )
                if args_cli.profile:
                    print(nbv_timer.report(f"NBV loop, {nbv_step} steps x {n_envs} envs"))
                if args_cli.out_dir:
                    metrics = build_metrics(
                        envs=phase_env_rows(nbv_evaluator, tracker, reference_tracker, termination_cfg.coverage_min_bins),
                        termination_config=tracker.config_dict(),
                        timing=timing,
                        n_envs=n_envs,
                        baseline=baseline,
                    )
                    write_metrics(args_cli.out_dir, metrics)
                    print(f"[INFO]: Wrote {os.path.join(args_cli.out_dir, 'metrics.json')}")
                break

            for env_key, env_bin_counts in ({} if not args_cli.print_coverage else nbv_evaluator.binned_tree.bin_counts).items():
                more_than_n_counts_mask = torch.nonzero(env_bin_counts >= 5, as_tuple=False)
                # print(more_than_n_counts_mask)
                # num_completed_bins = torch.numel(more_than_n_counts_mask)
                num_completed_bins = more_than_n_counts_mask.shape[0]
                env_total_bins = np.prod(tuple(env_bin_counts.shape))

                seen_bins = num_completed_bins / env_total_bins

                print(current_step, ": ", env_key, seen_bins)

            # Instance-level coverage: fraction of instances per class with >= k bins seen (instance_min_bins)
            for env_key, by_class in ({} if not args_cli.print_coverage else nbv_evaluator.instance_coverage()).items():
                seen = {cls: {k: round(v, 3) for k, v in stats["seen"].items()} for cls, stats in by_class.items()}
                print(current_step, ": ", env_key, "instances seen", seen)

            # Extent: per class, means over all instances of (length coverage, theta coverage, fraction continuous)
            for env_key, by_class in ({} if not args_cli.print_coverage else nbv_evaluator.instance_extent()).items():
                extent = {
                    cls: {k: tuple(round(v, 3) for v in stats.values()) for k, stats in by_k.items()}
                    for cls, by_k in by_class.items()
                }
                print(current_step, ": ", env_key, "extent (len, theta, continuous)", extent)

            nbv_timer.lap("prints")

            # Terminating condition: every env has stopped (one more pass logs and saves the final state)
            if tracker.all_done and not last_obs:
                for row in tracker.summary():
                    print(f"[INFO]: env_{row['env_id']} stopped: {row['reason_name']} at {row['t_end']:.2f} s "
                          f"({row['n_goals_reached']}/{row['n_goals']} goals, coverage {row['final_coverage']:.3f})")
                last_obs = True

    nbv_evaluator.close()
    env.close()

    return


if __name__ == "__main__":
    import traceback
    exit_code = 0
    try:
        main()
    except Exception as e:
        exit_code = 1
        print(f"An error occurred: {e}")
        traceback.print_exc()
        if args_cli.out_dir:  # NSGA: record the failure so the optimizer marks this rig infeasible and moves on
            message = f"{type(e).__name__}: {e}"
            write_metrics(args_cli.out_dir, {
                "status": "failed",
                "error": message,
                "out_of_memory": "out of memory" in message.lower(),
                "traceback": traceback.format_exc(),
            })
    finally:
        simulation_app.close(exit_code=exit_code)  # nonzero on failure, so a failed run never looks successful
    sys.exit(exit_code)


