"""The S baseline: its path (scripts/utils/s_baseline.py), the evaluator / motion resets between it and NBV, and how
its results are summarized and shown."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import CUSTOM_IDS, Pixel, make_evaluator, write_capture

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "scripts")
sys.path.insert(0, SCRIPTS)

from utils import s_baseline as sb  # noqa: E402

TILTED = np.array([-0.5, 0.0, 0.0, np.sqrt(0.75)])  # another grid orientation (not straight on)


def _grid(rows_yz=sb.S_ROWS_YZ, xs=(-0.4, -0.2, 0.0, 0.2, 0.4), extra_yz=((1.3, 1.1),)):
    """A capture grid like the real one: at every (x, (y, z)) a straight-on and a tilted pose, in shuffled order."""
    poses = []
    for y, z in (*rows_yz, *extra_yz):
        for x in xs:
            for q in (sb.STRAIGHT_ON_QUAT, TILTED):
                poses.append([x, y, z, *q])
    poses = np.array(poses)
    return poses[np.random.default_rng(0).permutation(len(poses))]


def _rotate(q, v):
    t = 2.0 * np.cross(q[:3], v)
    return v + q[3] * t + np.cross(q[:3], t)


def test_straight_on_points_the_end_effector_at_the_tree():
    np.testing.assert_allclose(_rotate(sb.STRAIGHT_ON_QUAT, np.array([0.0, 0.0, 1.0])), [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(_rotate(sb.STRAIGHT_ON_QUAT, np.array([1.0, 0.0, 0.0])), [1.0, 0.0, 0.0], atol=1e-12)
    return


def test_path_is_top_down_from_the_top_left_alternating_straight_on_rows():
    grid = _grid()
    ids = sb.s_waypoint_pose_ids(grid, points_per_row=5)
    path = grid[ids]
    assert len(ids) == 15
    assert np.all(np.abs(path[:, 3:7] @ sb.STRAIGHT_ON_QUAT) > 1 - 1e-9)  # every waypoint straight on
    for row, (y, z) in enumerate(sb.S_ROWS_YZ):
        seg = path[row * 5:(row + 1) * 5]
        np.testing.assert_allclose(seg[:, 1:3], [[y, z]] * 5)  # a straight row at constant (y, z)
        expected_x = [-0.4, -0.2, 0.0, 0.2, 0.4][:: 1 if row % 2 == 0 else -1]  # -x to +x, then back
        np.testing.assert_allclose(seg[:, 0], expected_x)
    assert np.all(np.diff(path[::5, 2]) < 0)  # rows go down
    np.testing.assert_allclose(path[0, [0, 2]], [-0.4, 1.84])  # starts top-left (left = -x)
    np.testing.assert_allclose(path[-1, [0, 2]], [0.4, 0.96])  # ends bottom-right
    np.testing.assert_allclose(path[[4, 5], 0], [0.4, 0.4])  # top -> middle at +x
    np.testing.assert_allclose(path[[9, 10], 0], [-0.4, -0.4])  # middle -> bottom at -x
    return


@pytest.mark.parametrize("points, xs", [(2, [-0.4, 0.4]), (3, [-0.4, 0.0, 0.4]), (5, [-0.4, -0.2, 0.0, 0.2, 0.4])])
def test_points_per_row_always_keeps_the_row_ends(points, xs):
    grid = _grid()
    path = grid[sb.s_waypoint_pose_ids(grid, points_per_row=points)]
    np.testing.assert_allclose(path[:points, 0], xs)
    return


def test_the_path_does_not_silently_change_with_the_grid():
    with pytest.raises(ValueError, match="no straight-on grid pose"):
        sb.s_waypoint_pose_ids(_grid(rows_yz=sb.S_ROWS_YZ[:2]))  # the bottom row is missing from the grid
    with pytest.raises(ValueError, match="fewer than points_per_row"):
        sb.s_waypoint_pose_ids(_grid(xs=(-0.4, 0.0, 0.4)), points_per_row=5)
    with pytest.raises(ValueError, match="share an x position"):
        sb.s_waypoint_pose_ids(np.concatenate([_grid(), _grid()]))
    with pytest.raises(ValueError, match=">= 2"):
        sb.s_waypoint_pose_ids(_grid(), points_per_row=1)
    return


def test_real_capture_grid(tmp_path):
    """The project's pose grid (as evaluate_rig.py builds it) contains the path, 15 straight-on waypoints."""
    import h5py

    from isaaclab_sensor_learning import DATA_DIR

    joint_states = os.path.join(DATA_DIR, "joint_states", "joint_states.h5")
    if not os.path.exists(joint_states):
        pytest.skip("no joint_states.h5")
    pose_generator = pytest.importorskip("utils.pose_generator")
    grid = np.asarray(pose_generator.generate_uniform_cylindrical_poses(
        r_range=(0.9, 1.4), r_size=5, theta_cyl_range=(-np.pi / 8, np.pi / 8), theta_cyl_size=10, z_range=(1.0, 1.8),
        z_size=5, theta_ori_range=(-np.pi / 4, np.pi / 4), theta_ori_size=5, phi_ori_range=(-np.pi / 2, np.pi / 2),
        phi_ori_size=5, start_orientation=np.array([0, 1, 0]),
    ))  # fmt: skip
    # (the grid of trial_setup.default_discrete_poses, which needs a robot object)
    with h5py.File(joint_states) as f:
        n = len(f["joint_states"])
    ids = sb.s_waypoint_pose_ids(grid[:n])
    assert len(ids) == 15 and max(ids) < n
    return


# --- resets between the S baseline and NBV ------------------------------------------------------------------------


def test_reset_observations_forgets_counts_and_frames(tmp_path, uv_rgb):
    path = write_capture(str(tmp_path / "c.h5"), uv_rgb, [[[Pixel("trunk")]]])
    with make_evaluator(path, n_envs=1) as ev:
        ev.binned_tree.bin_counts["env_0"][CUSTOM_IDS["trunk"], 0, 0] = 7
        ev._last_frames["tof0"] = torch.tensor([3])
        ev.reset_observations()
        assert int(ev.binned_tree.flat_counts.sum()) == 0 and int(ev.binned_tree.bin_counts["env_0"].sum()) == 0
        assert ev._last_frames == {}
        assert ev.instance_coverage(min_bins=(1,))["env_0"]["total"]["seen"][1] == 0.0
    return


def test_reset_nbv_motion_gives_ordinary_tensors_even_in_inference_mode():
    """The loops run in inference mode; NBV's first goal is assigned outside it, so the reset state must be
    modifiable there."""
    from isaaclab_sensor_learning.tasks.direct.isaaclab_sensor_learning.nbv_motion import NBVMotionMixin

    env = SimpleNamespace(robot_entity_cfg=SimpleNamespace(joint_ids=list(range(7))), ik_controller=None,
                          num_envs=3, device="cpu", actions=torch.zeros(3, 7), _prev_joint_target=torch.ones(3, 7))  # fmt: skip
    with torch.inference_mode():
        NBVMotionMixin.reset_nbv_motion(env)
    assert env._prev_joint_target is None
    for name in ("_ik_goal", "_goal_joint_hint", "_hint_goal", "_joint_mode", "_best_pos_err", "_since_progress_s"):
        tensor = getattr(env, name)
        assert not tensor.is_inference(), name
        tensor[0] = tensor[1]  # in-place update outside inference mode works
    assert torch.isnan(env._goal_joint_hint).all() and not env._joint_mode.any()
    assert not env.limit_aware_ik.joint_locked.is_inference()
    env.limit_aware_ik.reset()
    return


# --- summaries and plots ------------------------------------------------------------------------------------------


def test_baseline_summary():
    from moo.objectives import BASELINE_FIELDS, baseline_summary

    assert baseline_summary(None, 180.0, 0.4) == dict.fromkeys(BASELINE_FIELDS)
    envs = [{"objective_bin_fraction": 0.2, "coverage_total": 0.5, "reached_reference": False, "time_to_reference_s": None, "t_end": 8.8,
             "reason_name": "PATH_COMPLETE"},
            {"objective_bin_fraction": 0.4, "coverage_total": 0.7, "reached_reference": True, "time_to_reference_s": 8.0, "t_end": 8.8,
             "reason_name": "UNREACHABLE_GOALS"}]  # fmt: skip
    out = baseline_summary({"envs": envs}, 180.0, 0.4)
    assert out["baseline_bin_fraction_mean"] == pytest.approx(0.3)
    assert out["baseline_coverage_mean"] == pytest.approx(0.6)
    # the same time objective as NBV: 180 * (1 + 0.5) for the env short of the reference, 8.0 for the other
    assert out["baseline_time_objective_mean"] == pytest.approx((270.0 + 8.0) / 2)
    assert out["baseline_n_envs_reached_reference"] == 1 and out["baseline_n_envs_incomplete"] == 1
    assert out["baseline_sim_time_mean"] == pytest.approx(8.8)
    return


def test_baseline_report_name():
    from data_utils.plot import nbv_run_plots as plots

    assert plots.report_name("data/runs/nsga_x/evals/rig_a/baseline.h5") == "nsga_x_rig_a_baseline"
    assert plots.report_name("data/runs/nsga_x/evals/rig_a/nbv.h5") == "nsga_x_rig_a"
    assert plots.report_name("/tmp/out/run1/baseline.h5") == "run1_baseline"
    return


def test_progress_shows_the_baseline_phase():
    from moo.progress import CAPTURE_SHARE, describe, rig_fraction

    p = {"phase": "baseline", "done": 4, "total": 14, "t": 2.5}
    assert rig_fraction(p) == CAPTURE_SHARE
    assert describe(p) == "S baseline 4/14 waypoints (2 s)"
    return


def test_the_right_row_change_is_split_into_steps():
    """Top -> middle at +x (row change 0) gets an off-grid midpoint; the left change and the rows are unchanged."""
    grid = _grid()
    poses, grid_ids = sb.s_path(grid)
    ids = sb.s_waypoint_pose_ids(grid)
    assert len(poses) == 16 and grid_ids[:5] == ids[:5] and grid_ids[5] == -1 and grid_ids[6:] == ids[5:]
    (top_y, top_z), (mid_y, mid_z) = sb.S_ROWS_YZ[:2]
    np.testing.assert_allclose(poses[5, :3], [0.4, (top_y + mid_y) / 2, (top_z + mid_z) / 2])  # halfway, straight down
    np.testing.assert_allclose(poses[5, 3:], sb.STRAIGHT_ON_QUAT)
    np.testing.assert_allclose(poses[[i for i, g in enumerate(grid_ids) if g >= 0]], grid[ids])  # grid goals as before
    steps = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1)
    assert steps[4:6].max() < 0.23 and steps[10] > 0.43  # right change in 2 x ~0.22 m; left change still 0.44 m
    np.testing.assert_allclose(sb.s_path(grid, split_row_changes={})[0], grid[ids])  # no split: the grid path
    with pytest.raises(ValueError, match="row changes are 0..1"):
        sb.s_path(grid, split_row_changes={2: 2})
    return
