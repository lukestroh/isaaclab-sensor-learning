"""Post-run analysis: coverage_metrics loads without Isaac Sim, and the plot data replays runs correctly."""

import os
import subprocess
import sys

import h5py
import numpy as np
import pytest

PROJECT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(PROJECT, "scripts"))

from data_utils.plot import nbv_run_plots as plots  # noqa: E402


def test_coverage_metrics_loads_without_isaac_sim():
    """The plot script and the optimizer load coverage_metrics.py by path, without the Kit-only package __init__."""
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('cm', {plots._COVERAGE_METRICS_PATH!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "assert 'isaaclab_sensor_learning' not in sys.modules and 'omni' not in sys.modules\n"
        "print(m.INSTANCE_CLASSES)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "trunk" in out.stdout
    return


T0 = 35.0  # absolute sim time at the NBV start (the capture pass came first)
PRIMS = {"/World/envs/env_0/tree/trunkId_0": 0, "/World/envs/env_0/tree/trunkId_0/spurId_0000": 1}


def _write_run(tmp_path):
    """One env, two instances (trunk, spur), 4 s of NBV; the spur gets 3 hits in one bin at t = 1 s, then 1 hit in each
    of 4 other bins at t = 3 s (5 bins seen). No detection thresholds in the attrs: an older file, replayed with the
    current defaults (>= 1 hit per bin; k = 1, 5 bins)."""
    cap = tmp_path / "capture" / "SL-PDC_x.h5"
    ev = tmp_path / "evaluation" / "SL-PDEVAL_x.h5"
    cap.parent.mkdir(); ev.parent.mkdir()
    with h5py.File(cap, "w") as f:
        g = f.require_group("trees/env_0")
        g.attrs["position"] = np.array([0.0, 2.0, 0.0])  # relative to the env origin
        for path, cid in PRIMS.items():
            g.attrs[path] = cid
    with h5py.File(ev, "w") as f:
        f.attrs["datetime_id"] = "x"
        t = T0 + np.arange(0, 4.01, 0.5)
        f.create_dataset("timestamp", data=t)
        pose = np.zeros((1, len(t), 7)); pose[..., 6] = 1.0
        pose[0, :, 0] = np.linspace(0, 2, len(t))  # 2 m along x
        f.create_dataset("pose", data=pose)
        goal_dtype = np.dtype([("timestamp", np.float32), ("pose", np.float32, (7,))])
        f.create_dataset("nbv_goal/0", data=np.array([(T0, np.zeros(7)), (T0 + 2, np.zeros(7))], dtype=goal_dtype))
        upd_dtype = np.dtype([("timestamp", np.float32), ("instance_idx", np.int32), ("length_bin", np.int32),
                              ("theta_bin", np.int32), ("count_delta", np.int32)])
        rows = [(T0 + 3, 1, 0, theta, 1) for theta in (1, 2, 3, 4)] + [(T0 + 1, 1, 0, 0, 3), (T0 + 1, 0, 5, 5, 1)]  # unsorted
        f.create_dataset("sparse_bin_updates/0", data=np.array(rows, dtype=upd_dtype))
        f.create_dataset("bin_counts/env_0", data=np.zeros((2, 20, 36), np.int32))
        ext = f.require_group("instance_extent")
        ext.attrs["instance_min_hits"] = np.array([1, 5])
        ext.attrs["continuity_min_length_frac"] = 0.5
        for cls, g in (("trunk", 2), ("branch", 2), ("spur", 4)):
            ext.attrs[f"continuity_max_gap_bins/{cls}"] = g
        f.create_dataset("termination/t_end", data=np.array([4.0]))
        f.create_dataset("termination/reason_name", data=np.array([b"TIME_BUDGET"]))
        f.create_dataset("scene_frames/env_origins", data=np.array([[2.5, 0.0, 0.0]]))
        f.create_dataset("scene_frames/robot_base_pose_w", data=np.array([[2.5, -0.5, 0.1, 0, 0, 0, 1.0]]))
    return str(ev)


def test_coverage_replay_over_time(tmp_path):
    run = plots.load_run(_write_run(tmp_path))
    assert run.t[0] == 0.0 and run.coverage_config.instance_min_hits == (1, 5)
    assert run.coverage_config.continuity_max_gap_bins == {"trunk": 2, "branch": 2, "spur": 4}  # read back per class
    times, series = plots.coverage_over_time(run, dt=1.0)
    spur = series["instances_seen"]["spur"]
    assert times.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert spur[1][0].tolist() == [0, 1, 1, 1, 1]  # 1 bin seen from t = 1 s
    assert spur[5][0].tolist() == [0, 0, 0, 1, 1]  # 5 bins at t = 3 s (the 3 hits in one bin at t = 1 s are 1 bin)
    assert run.coverage_config.instance_min_bins == (1, 5) and run.coverage_config.bin_min_hits == 1
    assert series["instances_seen"]["total"][1][0, -1] == 1.0
    assert series["length_coverage"]["spur"][1][0, -1] == pytest.approx(1 / 20)
    # bins seen: fraction of the spur's 720 bins (1 from t = 1 s, 5 from t = 3 s); at >= 5 hits none qualifies
    bins = series["bins_seen"]["spur"]
    assert sorted(bins) == [1, 5]
    np.testing.assert_allclose(bins[1][0], np.array([0, 1, 1, 5, 5]) / 720)
    np.testing.assert_allclose(bins[5][0], 0.0)
    # total: mean over both instances (the trunk has 1 bin seen from t = 1 s)
    np.testing.assert_allclose(series["bins_seen"]["total"][1][0, -1], (1 / 720 + 5 / 720) / 2)
    return


def test_movement_over_time(tmp_path):
    run = plots.load_run(_write_run(tmp_path))
    movement = plots.movement_over_time(run)
    assert movement["path_length"][0, -1] == pytest.approx(2.0)
    assert movement["rotation"][0, -1] == pytest.approx(0.0)
    assert movement["goals"][0].tolist() == [1, 1, 1, 1, 2, 2, 2, 2, 2]
    return


def test_eef_path_is_cut_at_stop_time_and_downsampled(tmp_path):
    run = plots.load_run(_write_run(tmp_path))  # 9 samples, 0.5 s apart, x from 0 to 2 m; goals at t = 0 and 2 s
    run.termination = {"t_end": np.array([1.6]), "reason_name": np.array([b"PLATEAU"])}
    fig = plots.eef_path_figure(run, dt=1.0)  # stride 2 samples
    path, goals, start_stop, tree = fig.data
    # samples at t = 0, 1.0 (stride 2), plus the last sample before the stop (t = 1.5)
    assert list(path.customdata) == [0.0, 1.0, 1.5]
    assert len(goals.x) == 1  # the goal assigned at t = 2 s is after the stop
    assert start_stop.text[1] == "PLATEAU @ 2 s"
    assert [b.label for b in fig.layout.updatemenus[0].buttons] == ["all envs", "env_0"]
    assert all(t.visible for t in fig.data)
    return


def test_tree_marker_in_base_frame(tmp_path):
    run = plots.load_run(_write_run(tmp_path))
    np.testing.assert_allclose(run.tree_positions_b[0], [0.0, 2.5, -0.1])  # origin + tree - base
    tree = next(t for t in plots.eef_path_figure(run).data if t.name == "env_0 tree")
    assert (tree.x[0], tree.y[0], tree.z[0]) == pytest.approx((0.0, 2.5, -0.1))
    assert tree.legendgroup == "env_0"  # shown and hidden with its env in the dropdown
    return


def test_tree_position_frames():
    origin = np.array([2.5, 0.0, 0.0])
    # current captures: env-relative, tagged
    tagged = {"position": np.array([0.0, 2.0, 0.0]), "position_frame": "env_origin",
              "prim_path": "/World/static/envs/env_0/tree"}  # fmt: skip
    np.testing.assert_allclose(plots._tree_position_in_env(tagged, origin), [0.0, 2.0, 0.0])
    # older Newton captures stored the world position of the global tree prim
    legacy_newton = {"position": np.array([2.5, 2.0, 0.0]), "prim_path": "/World/static/envs/env_0/tree"}
    np.testing.assert_allclose(plots._tree_position_in_env(legacy_newton, origin), [0.0, 2.0, 0.0])
    # older PhysX captures: the local transform under the env Xform, already env-relative
    legacy_physx = {"position": np.array([0.0, 2.0, 0.0]), "prim_path": "/World/envs/env_0/Tree"}
    np.testing.assert_allclose(plots._tree_position_in_env(legacy_physx, origin), [0.0, 2.0, 0.0])
    with pytest.raises(ValueError):
        plots._tree_position_in_env({**tagged, "position_frame": "world"}, origin)
    return


def test_report_name_is_unique_per_run():
    assert plots.report_name("data/evaluation/SL-PDEVAL_20261028_132532.h5") == "SL-PDEVAL_20261028_132532"
    # NSGA evaluations are all named nbv.h5: name them by run and rig
    assert plots.report_name("data/runs/nsga_20261118_155348/evals/rig_1f9c05a539/nbv.h5") == "nsga_20261118_155348_rig_1f9c05a539"
    # any other --out-dir run: by its directory
    assert plots.report_name("/tmp/out/test_rig0_run/nbv.h5") == "test_rig0_run"
    return


def test_wrap_title_keeps_vertical_titles_short():
    assert plots.wrap_title("instances seen (>= k bins with >= 1 hit)") == "instances seen (>= k<br>bins with >= 1 hit)"
    assert all(len(line) <= plots.AXIS_TITLE_WIDTH for line in plots.wrap_title("x " * 40).split("<br>"))
    assert plots.wrap_title("rigs") == "rigs"
    return


def test_coverage_grid_splits_into_one_figure_per_panel(tmp_path):
    run = plots.load_run(_write_run(tmp_path))
    times, series = plots.coverage_over_time(run, dt=0.5)
    fig = plots.coverage_figure(run, times, series)
    assert all(len(line) <= plots.AXIS_TITLE_WIDTH  # the row titles (vertical, on the right) are wrapped
               for a in fig.layout.annotations if a.textangle == 90 for line in a.text.split("<br>"))  # fmt: skip
    panels = plots.panel_figures(fig, "coverage")
    assert len(panels) == 5 * len(plots.GROUPS)
    # rows from whole instances down to their surface: instances seen, then bins seen
    row_titles = [a.text.replace("<br>", " ") for a in fig.layout.annotations if a.textangle == 90]
    assert row_titles[:2] == ["instances seen (>= k bins with >= 1 hit)", "bins seen (fraction of bins with >= k hits)"]
    assert any(s == "coverage_bins_seen_fraction_of_bins_with_k_hits_total_n_2" for s, _ in panels), [s for s, _ in panels]
    stem, spur = next((s, f) for s, f in panels if s == "coverage_instances_seen_k_bins_with_1_hit_spur_n_1")
    assert spur.layout.title.text.startswith("coverage: instances seen (>= k bins with >= 1 hit), spur")
    r, c = 1, plots.GROUPS.index("spur") + 1
    x_ref = fig.get_subplot(r, c).xaxis.plotly_name.replace("axis", "")
    originals = [t for t in fig.data if t.xaxis == x_ref]
    assert len(spur.data) == len(originals) > 0 and all(t.xaxis == "x" and t.yaxis == "y" for t in spur.data)
    np.testing.assert_allclose(spur.data[0].y, originals[0].y)
    assert spur.layout.yaxis.range == (0, 1.02) and spur.layout.yaxis.showticklabels  # shared axis: labels back on
    assert len(spur.layout.shapes) == run.n_envs and all(s.xref == "x" for s in spur.layout.shapes)  # stop lines
    assert sum(t.showlegend for t in spur.data) == len({(t.legendgroup, t.name) for t in spur.data})
    return


def test_show_unique_writes_and_opens_every_plot(tmp_path, monkeypatch):
    import sys

    opened = []
    monkeypatch.setattr(plots.webbrowser, "open", lambda url, new=0: opened.append((url, new)) or True)
    out = tmp_path / "plots" / "run.html"
    monkeypatch.setattr(sys, "argv", ["plot_nbv_run.py", "--eval", _write_run(tmp_path), "--out", str(out),
                                      "--show-unique"])  # fmt: skip
    plots.main()
    files = sorted(os.listdir(tmp_path / "plots" / "run_panels"))
    assert len(files) == 5 * len(plots.GROUPS) + 3 + 1  # coverage panels, movement panels, the EEF path
    assert "eef_path.html" in files and "movement_goals_assigned.html" in files
    assert len(opened) == len(files) and all(new == 1 for _, new in opened)  # each in its own window
    assert out.exists()  # the grouped report is still written
    return
