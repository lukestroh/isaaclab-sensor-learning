"""scripts/check_objective_correlations.py on a synthetic run: candidate values, correlations, flags."""

import csv
import json
import os
import subprocess
import sys

import pytest

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "scripts")
sys.path.insert(0, SCRIPTS)

import check_objective_correlations as cc  # noqa: E402

FIELDS = ["rig_id", "status", "F1", "time_objective_mean", "n_sensors", "models", "cost", "samples_per_s", "baseline_coverage_mean"]


def _metrics(n_sensors, path_m, theta_order):
    envs = []
    for tree in range(2):
        cov = 0.03 * n_sensors + 0.01 * tree
        envs.append({
            "coverage_total": cov, "path_length_m": path_m,
            "coverage": {"trunk": {"5": 1.0}, "branch": {"5": cov / 2}, "spur": {"5": cov}},
            "extent": {"total": {"1": {"theta_coverage": theta_order, "length_coverage": cov, "continuous": cov},
                                 "5": {"theta_coverage": theta_order / 2, "length_coverage": cov / 2,
                                       "continuous": cov / 2}}},
        })  # fmt: skip
    return {"status": "ok", "config": {"coverage_rule": {"bin_min_hits": 1, "instance_min_bins": 5}}, "envs": envs}


def _write_run(root, n_rigs=6, samples=True):
    run = root / "nsga_x"
    (run / "evals").mkdir(parents=True)
    with open(run / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i in range(n_rigs):
            n = i + 1
            rid = f"rig_{i}"
            f1 = -(0.03 * n + 0.005)  # -F1 = the mean over the 2 trees of _metrics' coverage
            w.writerow({"rig_id": rid, "status": "ok", "F1": f1, "time_objective_mean": 200.0 - 10 * n, "n_sensors": n,
                        "models": "|".join(["vl53l8cx"] * n), "cost": 24.95 * n,
                        "samples_per_s": 960.0 * n if samples else "", "baseline_coverage_mean": ""})  # fmt: skip
            (run / "evals" / rid).mkdir()
            # theta in reverse rig order: a candidate that disagrees with F1
            metrics = _metrics(n, 100.0, theta_order=0.2 - 0.01 * n)
            (run / "evals" / rid / "metrics.json").write_text(json.dumps(metrics))
        w.writerow({"rig_id": "rig_bad", "status": "infeasible", "F1": 0.0, "time_objective_mean": 360, "n_sensors": 5, "models": "", "cost": 0,
                    "samples_per_s": "", "baseline_coverage_mean": ""})  # fmt: skip
    return run


def test_candidate_values_and_correlations(tmp_path):
    rows, f3 = cc.collect(str(_write_run(tmp_path)))
    assert f3 == "samples_per_s" and len(rows) == 6  # infeasible rig left out
    assert rows[0]["F1"] == pytest.approx(0.035) and rows[0]["F3"] == 960.0
    assert rows[0]["spur_cov"] == pytest.approx(0.035)
    assert rows[2]["worst_tree_cov"] == pytest.approx(0.09)
    by = {c["name"]: c for c in cc.correlations(rows)}
    assert by["time_obj"]["rho_F1"] == pytest.approx(-1.0)  # time falls as coverage rises: redundant
    assert by["length_1"]["rho_F1"] == pytest.approx(1.0) and by["spur_cov"]["rho_F1"] == pytest.approx(1.0)
    assert by["theta_1"]["rho_F1"] == pytest.approx(-1.0)  # reverse order: ranks the opposite way
    assert by["path_m"]["rho_F1"] is None and by["path_m"]["min"] == by["path_m"]["max"] == 100.0  # constant
    assert by["trunk_cov"]["rho_F1"] is None  # every trunk seen
    assert by["s_baseline_cov"]["n"] == 0  # run without the baseline
    assert by["n_models"]["rho_F1"] is None  # one sensor type
    return


def test_f3_falls_back_to_cost_for_older_runs(tmp_path):
    rows, f3 = cc.collect(str(_write_run(tmp_path, samples=False)))
    assert f3 == "cost" and rows[1]["F3"] == pytest.approx(2 * 24.95)
    return


def test_cli_flags_redundant_candidates_and_needs_three_rigs(tmp_path):
    script = os.path.join(SCRIPTS, "check_objective_correlations.py")
    run = _write_run(tmp_path)
    out = subprocess.run([sys.executable, script, "--run", str(run)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    line = next(ln for ln in out.stdout.splitlines() if ln.startswith("time_obj "))
    assert "redundant with F1" in line
    assert "(not in this run)" in next(ln for ln in out.stdout.splitlines() if ln.startswith("s_baseline_cov"))
    small = _write_run(tmp_path / "small", n_rigs=2)
    out = subprocess.run([sys.executable, script, "--run", str(small)], capture_output=True, text=True)
    assert out.returncode == 1 and "need at least 3" in out.stdout
    return
