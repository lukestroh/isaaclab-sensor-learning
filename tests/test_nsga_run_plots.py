"""NSGA run report (plot_nsga_run.py): progress / trade-off figures and the best rig's sensor layout, on a synthetic run."""

import csv
import os
import sys

import numpy as np
import pytest
import yaml

PROJECT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(PROJECT, "scripts"))

from data_utils.plot import nsga_run_plots as plots  # noqa: E402

# an index from 2026-11-22 to 2026-11-30 format (F2 column: the time was an objective); every index has the time
# column time_objective_mean
INDEX_FIELDS = ["rig_id", "status", "generation", "F1", "F2", "F3", "n_sensors", "radius", "colatitude", "cost",
                "samples_per_s", "coverage_mean", "coverage_std", "n_envs", "baseline_coverage_mean",
                "time_objective_mean"]  # fmt: skip


def _rig(rig_id, gen, n, radius, colat, cov, time_s, layout_type="spherical"):
    return {
        "row": {"rig_id": rig_id, "status": "ok", "generation": gen, "F1": -cov, "F2": time_s, "F3": 960.0 * n,
                "n_sensors": n, "radius": radius, "colatitude": colat, "cost": 24.95 * n, "samples_per_s": 960.0 * n,
                "coverage_mean": cov, "coverage_std": 0.01, "n_envs": 2, "baseline_coverage_mean": cov / 2,
                "time_objective_mean": time_s},  # fmt: skip
        "yaml": {"name": rig_id, "layout": {"type": layout_type, "radius": radius, "colatitude": colat},
                 "sensors": [{"name": f"vl53l8cx_s{i:02d}", "model": "vl53l8cx", "sensor_type": "tof", "site": i}
                             for i in range(n)]},  # fmt: skip
    }


def _write_run(root, rigs, constraints=None):
    run = root / "nsga_test"
    (run / "rigs").mkdir(parents=True)
    with open(run / "run.yaml", "w") as f:
        yaml.safe_dump({"search_space": {"constraints": constraints or {"tolerance": 1e-6, "mesh_points": 2000}}}, f)
    with open(run / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        for r in rigs:
            w.writerow(r["row"])
    for r in rigs:
        with open(run / "rigs" / f"{r['row']['rig_id']}.yaml", "w") as f:
            yaml.safe_dump(r["yaml"], f)
    gens = sorted({r["row"]["generation"] for r in rigs})
    with open(run / "progress.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["generation", "n_evaluated", "hv_normalized"])
        w.writeheader()
        for g in gens:
            w.writerow({"generation": g, "n_evaluated": sum(r["row"]["generation"] <= g for r in rigs),
                        "hv_normalized": 0.1 * g})  # fmt: skip
    for g in gens:
        (run / "generations" / f"gen_{g:04d}").mkdir(parents=True)
        with open(run / "generations" / f"gen_{g:04d}" / "population.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["rig_id", "pareto"])
            w.writeheader()
            for r in rigs:
                if r["row"]["generation"] <= g:
                    w.writerow({"rig_id": r["row"]["rig_id"], "pareto": "True"})
    return run


@pytest.fixture
def run_dir(tmp_path):
    rigs = [_rig("rig_a", 1, 1, 0.15, 30.0, 0.18, 280.0), _rig("rig_b", 1, 8, 0.2, 40.0, 0.46, 110.0),
            _rig("rig_c", 2, 12, 0.15, 50.0, 0.55, 60.0)]  # fmt: skip
    return _write_run(tmp_path, rigs)


def test_best_rig_layout_is_the_simulations_layout(run_dir):
    """Rebuilt as RigGenerator does (rig layout + run constraints): Lloyd with the run's mesh_points."""
    layout = plots.rig_layout(str(run_dir), "rig_c")
    direct = plots.spherical_layout.LloydSphereSensorLayout(
        sensors=yaml.safe_load(open(run_dir / "rigs" / "rig_c.yaml"))["sensors"], n_sensors=12, radius=0.15,
        colatitude=50.0, mesh_points=2000,
    ).generate_sensor_layout()  # fmt: skip
    np.testing.assert_array_equal(layout["poses"], direct["poses"])
    assert layout["poses"].shape == (12, 7)
    np.testing.assert_allclose(layout["poses"][0, :3], [0.0, 0.0, 0.15])  # site 0 is the pole
    np.testing.assert_allclose(np.linalg.norm(layout["poses"][:, :3], axis=1), 0.15, atol=1e-9)  # all on the sphere
    return


def test_layout_figure_marks_each_sensor_and_its_viewing_axis(run_dir):
    run = plots.load_run(str(run_dir))
    best = plots.best_rig(run)
    assert best["rig_id"] == "rig_c"
    fig = plots.rig_layout_figure(str(run_dir), best)
    sensors = next(t for t in fig.data if t.type == "scatter3d" and t.name.startswith("vl53l8cx"))
    cones = next(t for t in fig.data if t.type == "cone")
    assert len(sensors.x) == len(cones.u) == 12 and sensors.name == "vl53l8cx (12)"
    assert sensors.text[3].startswith("3: vl53l8cx_s03") and "model vl53l8cx" in sensors.text[3]
    assert cones.text[3] == sensors.text[3]
    assert all(t.hoverinfo == "skip" for t in fig.data if t.type == "surface")  # the cap does not block the hover
    # viewing axes point outward from the sphere center, along each site's position
    pos = np.stack([cones.x, cones.y, cones.z], axis=1)
    axes = np.stack([cones.u, cones.v, cones.w], axis=1)
    np.testing.assert_allclose(axes, pos / np.linalg.norm(pos, axis=1, keepdims=True), atol=1e-6)
    return


def test_layout_figure_colors_each_model():
    layout = {"radius": 0.2, "colatitude_deg": 40.0,
              "poses": [[0, 0, 0.2, 0, 0, 0, 1.0], [0.05, 0, 0.19, 0, 0, 0, 1.0], [-0.05, 0, 0.19, 0, 0, 0, 1.0]],
              "sensors": [{"name": "as_dt1_s00", "model": "as-dt1"}, {"name": "vl53l8cx_s01", "model": "vl53l8cx"},
                          {"name": "as_dt1_s02", "model": "as-dt1"}]}  # fmt: skip
    fig = plots.spherical_layout.sensor_layout_figure(layout)
    markers = [t for t in fig.data if t.type == "scatter3d" and t.legendgroup]
    assert [t.name for t in markers] == ["as-dt1 (2)", "vl53l8cx (1)"]
    assert list(markers[0].text) == ["0: as_dt1_s00 (as-dt1)<br>site 0<br>sensor as_dt1_s00<br>model as-dt1",
                                     "2: as_dt1_s02 (as-dt1)<br>site 2<br>sensor as_dt1_s02<br>model as-dt1"]
    assert markers[0].marker.color != markers[1].marker.color
    return


def test_non_spherical_layout_is_refused(tmp_path):
    run = _write_run(tmp_path, [_rig("rig_p", 1, 4, 0.2, 30.0, 0.3, 200.0, layout_type="planar")])
    with pytest.raises(ValueError, match="planar"):
        plots.rig_layout(str(run), "rig_p")
    return


def test_main_writes_the_report_and_the_layout_file(run_dir, tmp_path, monkeypatch):
    out = tmp_path / "plots" / "report.html"
    monkeypatch.setattr(sys, "argv", ["plot_nsga_run.py", "--run", str(run_dir), "--out", str(out)])
    plots.main()
    assert out.exists()
    layout = tmp_path / "plots" / "report_rig_c_layout.html"
    assert layout.exists() and "viewing axis" in layout.read_text()
    return


def test_show_opens_the_report_and_the_layout(run_dir, tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(plots.webbrowser, "open", lambda url: opened.append(url) or True)
    out = tmp_path / "plots" / "report.html"
    monkeypatch.setattr(sys, "argv", ["plot_nsga_run.py", "--run", str(run_dir), "--out", str(out), "--show"])
    plots.main()
    assert opened == [f"file://{out}", f"file://{tmp_path / 'plots' / 'report_rig_c_layout.html'}"]
    return


def test_f3_axis_is_samples_per_s_or_cost_for_older_runs(run_dir):
    run = plots.load_run(str(run_dir))
    assert plots.f3_axis(run)[0] == "samples_per_s"
    fig = plots.tradeoff_figure(run)
    assert fig.layout.xaxis.title.text == "samples per second (F3)"
    for r in run.rigs:  # an index from before 2026-11-19 has no samples_per_s column
        r.pop("samples_per_s")
    assert plots.f3_axis(run)[0] == "cost"
    assert plots.tradeoff_figure(run).layout.xaxis.title.text.startswith("sensor cost")
    return


def test_progress_shows_the_s_baseline_of_the_same_rigs(run_dir):
    run = plots.load_run(str(run_dir))
    fig = plots.progress_figure(run)
    s_points = next(t for t in fig.data if t.name == "S baseline (same rig)")
    assert sorted(np.round(s_points.y, 4).tolist()) == sorted(round(float(r["baseline_coverage_mean"]), 4) for r in run.rigs)
    best = next(t for t in fig.data if t.name == "best S baseline so far")
    assert list(best.y) == [0.23, 0.275]  # gen 1: max(0.18, 0.46) / 2; gen 2: 0.55 / 2
    for r in run.rigs:  # runs without the baseline have empty columns: no S traces
        r["baseline_coverage_mean"] = ""
    assert not any(t.name == "S baseline (same rig)" for t in plots.progress_figure(run).data)
    return


def test_progress_has_an_instance_coverage_panel_next_to_f1(run_dir):
    """Runs since 2026-11-22: F1 is the bin fraction, and instance coverage gets its own panel (with its S baseline)."""
    run = plots.load_run(str(run_dir))
    assert len(plots.progress_figure(run).layout.annotations) == 4  # older run: F1 is instance coverage, 2 x 2
    for r in run.rigs:
        r["bin_fraction_mean"], r["bin_fraction_std"] = float(r["coverage_mean"]) / 5, 0.002
        r["baseline_bin_fraction_mean"] = float(r["coverage_mean"]) / 10
    fig = plots.progress_figure(run)
    titles = [a.text for a in fig.layout.annotations]
    assert titles[1].startswith("Bin fraction per rig (F1") and titles[2].startswith("Instance coverage per rig")
    rigs = [t for t in fig.data if t.name == "evaluated rig"]  # F1, instance coverage, time
    assert len(rigs) == 3 and [t.showlegend for t in rigs] == [True, False, False]
    order = [r["rig_id"] for r in plots._ok_rigs(run)]
    by_id = {r["rig_id"]: r for r in run.rigs}
    np.testing.assert_allclose(rigs[0].y, [by_id[i]["bin_fraction_mean"] for i in order])
    np.testing.assert_allclose(rigs[1].y, [float(by_id[i]["coverage_mean"]) for i in order])
    assert rigs[0].yaxis != rigs[1].yaxis != rigs[2].yaxis
    s_points = [t for t in fig.data if t.name == "S baseline (same rig)"]  # one per coverage panel
    assert len(s_points) == 2 and s_points[0].yaxis == rigs[0].yaxis and s_points[1].yaxis == rigs[1].yaxis
    return


def test_vertical_titles_are_wrapped_and_panels_split(run_dir):
    run = plots.load_run(str(run_dir))
    for r in run.rigs:  # a run since 2026-11-22: F1 is the bin fraction, instance coverage has its own panel
        r["bin_fraction_mean"], r["bin_fraction_std"] = float(r["coverage_mean"]) / 5, 0.002
        r["baseline_bin_fraction_mean"] = float(r["coverage_mean"]) / 10
    fig = plots.progress_figure(run)
    y_titles = [fig.layout[k].title.text for k in fig.layout if k.startswith("yaxis") and fig.layout[k].title.text]
    assert len(y_titles) == 5 and all(len(line) <= 24 for t in y_titles for line in t.split("<br>"))
    from data_utils.plot import nbv_run_plots

    panels = dict(nbv_run_plots.panel_figures(fig, "progress"))
    assert list(panels) == ["progress_hypervolume_higher_is_better", "progress_bin_fraction_per_rig_f1_higher_is_better",
                            "progress_instance_coverage_per_rig_reported_higher_is_better",
                            "progress_time_to_reference_per_rig_f2_lower_is_better", "progress_new_rigs_simulated"]  # fmt: skip
    f1_panel = panels["progress_bin_fraction_per_rig_f1_higher_is_better"]
    assert f1_panel.layout.yaxis.title.text == "bin fraction (F1, mean over trees)"  # one line when on its own
    assert {t.name for t in f1_panel.data} >= {"evaluated rig", "S baseline (same rig)"}
    trade = dict(nbv_run_plots.panel_figures(plots.tradeoff_figure(run), "tradeoff"))
    assert len(trade) == 2 and all(len(f.data) > 0 for f in trade.values())
    return


def test_show_unique_writes_and_opens_every_plot(run_dir, tmp_path, monkeypatch):
    from data_utils.plot import nbv_run_plots

    opened = []
    monkeypatch.setattr(nbv_run_plots.webbrowser, "open", lambda url, new=0: opened.append((url, new)) or True)
    out = tmp_path / "plots" / "report.html"
    monkeypatch.setattr(sys, "argv", ["plot_nsga_run.py", "--run", str(run_dir), "--out", str(out), "--show-unique"])
    plots.main()
    files = sorted(os.listdir(tmp_path / "plots" / "report_panels"))
    assert len(files) == 4 + 2 + 1 and "layout.html" in files  # progress (2 x 2, older run), trade-off, layout
    assert sorted(u for u, _ in opened) == sorted(f"file://{tmp_path / 'plots' / 'report_panels' / f}" for f in files)
    assert all(new == 1 for _, new in opened)
    return
