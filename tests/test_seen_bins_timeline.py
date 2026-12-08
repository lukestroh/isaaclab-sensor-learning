"""plot_seen_bins_timeline.py: first-reach times, the coverage-goal time, the slider steps and the first-seen view."""

import json
import os
import sys

import h5py
import numpy as np
import pytest

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "scripts")
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.dirname(__file__))

from data_utils.plot import seen_bins_timeline as tl  # noqa: E402

pytest.importorskip("pxr")
from test_seen_bins_plots import _tree_file  # noqa: E402

UPD = np.dtype([("timestamp", np.float32), ("instance_idx", np.int32), ("length_bin", np.int32),
                ("theta_bin", np.int32), ("count_delta", np.int32)])  # fmt: skip
PREFIX = "/World/static/envs/env_0/tree"
T0 = 35.0


def test_first_reach_times():
    # bin (0, 0, 0): 1 hit at 2 s, 2 more at 5 s; bin (0, 3, 4): 1 hit at 1 s; given out of time order
    updates = np.array([(T0 + 5, 0, 0, 0, 2), (T0 + 1, 0, 3, 4, 1), (T0 + 2, 0, 0, 0, 1)], dtype=UPD)
    t1 = tl.first_reach_times(updates, T0, n_instances=1, min_hits=1)
    t3 = tl.first_reach_times(updates, T0, n_instances=1, min_hits=3)
    assert t1[0] == pytest.approx(2.0) and t1[3 * 36 + 4] == pytest.approx(1.0)
    assert t3[0] == pytest.approx(5.0) and np.isinf(t3[3 * 36 + 4])  # never reaches 3 hits
    assert np.isinf(t1[1:3 * 36 + 4]).all()  # bins never hit
    return


def test_goal_time():
    """The time a reference fraction of all the tree's bins (every instance, any class) was seen."""
    times = np.full((2, 720), np.inf)
    times[0, :3] = [1, 2, 3]  # 1440 bins in all, 4 seen by 4 s
    times[1, :1] = 4
    assert tl.goal_time(times.reshape(-1), reference=2 / 1440) == pytest.approx(2.0)
    assert tl.goal_time(times.reshape(-1), reference=4 / 1440) == pytest.approx(4.0)
    assert np.isinf(tl.goal_time(times.reshape(-1), reference=5 / 1440))  # never 5 bins
    return


def _write_eval(tmp_path, with_metrics: bool, metrics_format: str = "bin_fraction"):
    """One tube; 3 bins hit at 1, 2 and 3.5 s (the last 4 times); 4 s of NBV at 120 Hz along +x."""
    usd = _tree_file(tmp_path)
    with h5py.File(tmp_path / "capture.h5", "w") as f:
        g = f.require_group("trees/env_0")
        g.attrs[f"{PREFIX}/trunkId_0"] = 0
        g.attrs.update({"prim_path": PREFIX, "tree_usd_path": usd, "position": np.array([0.0, 2.0, 0.0]),
                        "position_frame": "env_origin", "orientation": np.eye(3)})  # fmt: skip
    t = T0 + np.arange(0, 4.0 + 1e-9, 1 / 120)
    pose = np.zeros((1, len(t), 7))
    pose[0, :, 0] = np.linspace(0.0, 1.0, len(t))
    yaw = np.linspace(0.0, np.pi / 2, len(t))  # turns 90 deg about z: quaternion (x, y, z, w)
    pose[0, :, 5], pose[0, :, 6] = np.sin(yaw / 2), np.cos(yaw / 2)
    updates = np.array([(T0 + 1, 0, 3, 5, 1), (T0 + 2, 0, 10, 20, 1), (T0 + 3.5, 0, 0, 0, 4)], dtype=UPD)
    counts = np.zeros((1, 20, 36), np.int32)
    counts[0, 3, 5], counts[0, 10, 20], counts[0, 0, 0] = 1, 1, 4
    with h5py.File(tmp_path / "nbv.h5", "w") as f:
        f.create_dataset("timestamp", data=t)
        f.create_dataset("pose", data=pose)
        f.create_dataset("sparse_bin_updates/0", data=updates)
        f.create_dataset("bin_counts/env_0", data=counts)
        f.create_dataset("scene_frames/env_origins", data=np.zeros((1, 3)))
        f.create_dataset("scene_frames/robot_base_pose_w", data=np.array([[0, 0, 0, 0, 0, 0, 1.0]]))
        f.require_group("termination").attrs["config/coverage_min_bins"] = 2
    if with_metrics:
        reference = {"bin_fraction": {"reference_bin_fraction": 0.5},
                     "instance": {"reference_coverage": 0.5}}[metrics_format]  # the latter: before 2026-11-22
        (tmp_path / "metrics.json").write_text(json.dumps({
            "config": reference,
            "envs": [{"reached_reference": True, "time_to_reference_s": 2.5}],
        }))  # fmt: skip
    return str(tmp_path / "nbv.h5")


def test_goal_from_the_bin_log_without_metrics(tmp_path):
    data = tl.load_timeline(_write_eval(tmp_path, with_metrics=False), env=0, reference=2 / 720)
    # bins first hit at 1, 2 and 3.5 s: the 2nd of the tree's 720 bins (one part) at 2 s
    assert data["goal_t"] == pytest.approx(2.0) and data["goal_source"] == "computed from the bin log"
    assert data["goal_label"] == "bin fraction"
    np.testing.assert_allclose(data["goal_pos"][0], 2.0 / 4.0, atol=0.01)  # EEF x at 2 s
    assert sorted(np.round(data["first_seen"], 3).tolist()) == [1.0, 2.0, 3.5]
    return


def test_s_policy_baseline_log_reads_its_goal_from_envs(tmp_path):
    """--policy s-baseline evals: the S path's log is baseline.h5, and its rows are metrics.json "envs"."""
    path = _write_eval(tmp_path, with_metrics=True)
    os.rename(path, tmp_path / "baseline.h5")
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    metrics["config"]["policy"] = "s_baseline"
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    data = tl.load_timeline(str(tmp_path / "baseline.h5"), env=0)
    assert data["goal_source"] == "metrics.json" and data["goal_t"] == pytest.approx(2.5)
    return


@pytest.mark.parametrize("metrics_format, label", [("bin_fraction", "bin fraction"),
                                                   ("instance", "instance coverage")])
def test_goal_from_metrics_json(tmp_path, metrics_format, label):
    data = tl.load_timeline(_write_eval(tmp_path, with_metrics=True, metrics_format=metrics_format), env=0)
    assert data["goal_t"] == pytest.approx(2.5) and data["reference"] == 0.5 and data["goal_source"] == "metrics.json"
    assert data["goal_label"] == label and label in tl._goal_note(data)
    return


def test_slider_shows_bins_only_once_seen(tmp_path):
    data = tl.load_timeline(_write_eval(tmp_path, with_metrics=True), env=0)
    fig = tl.slider_figure(data, n_frames=4, spacing="linear")  # the start (0 s), then steps at 1, 2, 3, 4 s
    assert len(fig.frames) == 5 and fig.layout.sliders[0].active == 4  # opens at the end
    assert [s.label for s in fig.layout.sliders[0].steps] == ["0", "1", "2", "3", "4"]
    n_groups = 4
    patch = [t for t in fig.data if t.type == "mesh3d"][1:]  # after the tree
    assert len(patch) == n_groups
    # the start: no bins, the EEF at its first pose, no goal
    start = fig.frames[0].data
    assert not any(g.visible for g in start[:n_groups])
    path, eef, goal = start[n_groups:n_groups + 3]
    assert len(path.x) == 1 and eef.x[0] == pytest.approx(data["eef_path"][0, 0]) and not goal.visible
    for k, frame in enumerate(fig.frames[1:]):
        groups = frame.data[:n_groups]
        visible = [bool(g.visible) for g in groups]
        drawn = sum(len(g.intensity) // 2 for g in groups if g.visible)
        assert drawn == [1, 2, 2, 3][k]  # bins first seen at 1, 2 and 3.5 s
        assert all(not v for v in visible[k + 1:])  # later groups hidden: unseen bins are not drawn
        path, eef, goal = frame.data[n_groups:n_groups + 3]
        assert len(path.x) >= 1 and eef.x[0] == pytest.approx(path.x[-1])
        assert bool(goal.visible) == (k >= 2)  # goal met at 2.5 s: shown from the 3 s step on
    last = fig.frames[-1].data[:n_groups]
    colors = np.concatenate([np.asarray(g.intensity)[: len(g.intensity) // 2] for g in last if g.visible])
    np.testing.assert_allclose(sorted(colors), sorted(np.log10([1, 1, 4])), atol=1e-6)  # final hits
    assert fig.layout.coloraxis.reversescale and fig.layout.paper_bgcolor == tl.sb.BACKGROUND
    return


def test_step_times_and_labels():
    np.testing.assert_allclose(tl.step_times(180.0, 4, "linear"), [45, 90, 135, 180])
    quad = tl.step_times(180.0, 40, "quadratic")
    assert quad[-1] == pytest.approx(180.0) and quad[0] == pytest.approx(180.0 / 1600)  # 0.11 s
    assert (np.diff(quad) > 0).all() and (quad < 5.0).sum() == 6  # 6 of 40 steps in the first 5 s (linear: 1)
    with pytest.raises(ValueError):
        tl.step_times(180.0, 4, "log")
    # 0.5 s steps must not round to duplicate integers (0.5 -> "0", 1.5 -> "2")
    labels = tl.step_labels(tl.step_times(180.0, 360, "linear"))
    assert labels[:4] == ["0", "0.5", "1.0", "1.5"] and len(set(labels)) == len(labels)
    labels = tl.step_labels(quad)
    assert labels[:3] == ["0", "0.1", "0.5"] and labels[-1] == "180" and len(set(labels)) == len(labels)
    return


def test_quadratic_slider_plays_at_frame_ms(tmp_path):
    data = tl.load_timeline(_write_eval(tmp_path, with_metrics=True), env=0)
    fig = tl.slider_figure(data, n_frames=4, frame_ms=350)  # quadratic: 0.25, 1, 2.25, 4 s
    steps = fig.layout.sliders[0].steps
    assert [s.label for s in steps] == ["0", "0.2", "1.0", "2", "4"]
    assert [s.args[0][0] for s in steps] == [f.name for f in fig.frames]  # each step jumps to its own frame
    n_groups = 4
    drawn = [sum(len(g.intensity) // 2 for g in f.data[:n_groups] if g.visible) for f in fig.frames]
    assert drawn == [0, 0, 1, 2, 3]  # bins first seen at 1, 2 and 3.5 s
    play = fig.layout.updatemenus[0].buttons[0].args[1]
    assert play["frame"]["duration"] == 350
    return


def _x_axis_tip(frame_data, n_groups):
    """The EEF frame's x-axis line end (the first of the 6 frame traces after path, EEF and goal)."""
    x_line = frame_data[n_groups + 3]
    return np.array([x_line.x[1], x_line.y[1], x_line.z[1]]) - np.array([x_line.x[0], x_line.y[0], x_line.z[0]])


def test_slider_eef_frame_follows_the_pose(tmp_path):
    data = tl.load_timeline(_write_eval(tmp_path, with_metrics=True), env=0)
    fig = tl.slider_figure(data, n_frames=4, spacing="linear")
    n_groups = 4
    frame_traces = fig.data[-6:]
    assert [t.type for t in frame_traces] == ["scatter3d", "cone"] * 3
    for frame in fig.frames:
        assert len(frame.data) == len(frame.traces) == n_groups + 3 + 6  # every step replaces the frame
        assert list(frame.traces[-6:]) == list(range(len(fig.data) - 6, len(fig.data)))
        x_line, eef = frame.data[n_groups + 3], frame.data[n_groups + 1]
        assert x_line.x[0] == pytest.approx(eef.x[0])  # the frame sits at the EEF marker
    L = tl.EEF_FRAME_AXIS_M
    np.testing.assert_allclose(_x_axis_tip(fig.frames[0].data, n_groups), [L, 0, 0], atol=1e-6)  # start: yaw 0
    np.testing.assert_allclose(_x_axis_tip(fig.frames[-1].data, n_groups), [0, L, 0], atol=1e-6)  # end: yaw 90 deg
    return


def test_first_seen_figure(tmp_path):
    data = tl.load_timeline(_write_eval(tmp_path, with_metrics=True), env=0)
    fig = tl.first_seen_figure(data)
    assert [t.type for t in fig.data] == ["mesh3d", "mesh3d", "scatter3d", "scatter3d"]  # tree, bins, path, goal
    bins = fig.data[1]
    first_seen = sorted(np.asarray(bins.intensity)[: len(bins.intensity) // 2])
    np.testing.assert_allclose(first_seen, [1.0, 2.0, 3.5], atol=1e-4)
    assert fig.data[3].x[0] == pytest.approx(data["goal_pos"][0])
    return


def test_the_slider_page_does_not_play_on_load(tmp_path):
    data = tl.load_timeline(_write_eval(tmp_path, with_metrics=True), env=0)
    out = tmp_path / "timeline.html"
    tl.write_report([tl.slider_figure(data, n_frames=4)], str(out))
    html = out.read_text()
    assert "Plotly.addFrames" in html  # the frames are there ...
    assert "Plotly.animate(" not in html  # ... but nothing starts them on load (only the play button does)
    return
