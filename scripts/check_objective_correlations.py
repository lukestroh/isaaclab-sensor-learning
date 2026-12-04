#!/usr/bin/env python3
"""
How much information each candidate objective adds beyond F1 (the run's coverage objective), for one NSGA run.

For every simulated rig (``index.csv`` status ok, with its ``evals/<rig_id>/metrics.json``), computes the current
objectives and candidate alternatives, then their Spearman rank correlation with F1, with F3 (samples per second, the
data volume) and with the sensor count. A candidate whose |rho| with F1 is >= --redundant (default 0.95) ranks rigs
almost exactly as F1 does, so as an objective it would add little to the search.

    python scripts/check_objective_correlations.py --run nsga_20261118_155348
    python scripts/check_objective_correlations.py            # newest run in data/runs

Candidates (means over the rig's trees):
    time_obj        time to the run's reference, penalized if not reached (objective F2 before 2026-11-30)
    instance_cov    instance coverage (instances with >= k seen bins; F1 before 2026-11-22)
    bin_frac_m      bin fraction of the whole tree with >= m hits per bin (m = 1, 5)
    theta_k, length_k  extent: fraction of an instance's theta / length bins with >= k hits (k = 1, 5)
    continuous_1    fraction of instances seen without long gaps along their length
    <class>_cov     coverage of trunks / branches / spurs only (the run's coverage rule)
    worst_tree_cov  the lowest coverage over the rig's trees (robustness)
    path_m          end-effector path length during NBV
    s_baseline_cov  coverage on the S baseline path (runs with --run-S-baseline)
    n_models        distinct sensor models on the rig (only varies with several sensor types)

Runs outside Isaac Sim (plain venv python). Exits 1 if the run has fewer than 3 simulated rigs with metrics.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNS_DIR = os.path.join(PROJECT_DIR, "data", "runs")
CLASSES = ("trunk", "branch", "spur")


def resolve_run_dir(arg: str | None, runs_dir: str = RUNS_DIR) -> str:
    """Run directory path, run id, or None for the newest run (with an index.csv) in ``runs_dir``."""
    if arg is None:
        dirs = [d for d in glob.glob(os.path.join(runs_dir, "*")) if os.path.exists(os.path.join(d, "index.csv"))]
        if not dirs:
            raise FileNotFoundError(f"No runs with index.csv in {runs_dir}")
        return max(dirs, key=os.path.getmtime)
    if os.path.isdir(arg):
        return arg
    path = os.path.join(runs_dir, arg)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{arg} is neither a directory nor a run id in {runs_dir}")
    return path


def _mean_or_none(values: list) -> float | None:
    return float(np.mean(values)) if values else None


def rig_values(row: dict, metrics: dict) -> dict:
    """The objectives and candidate metrics of one rig, from its index row and metrics.json (None if unavailable)."""
    envs = metrics["envs"]
    k_ref = str(metrics.get("config", {}).get("coverage_rule", {}).get("instance_min_bins", 5))
    coverage = [e["coverage_total"] for e in envs]
    f3_key = "samples_per_s" if row.get("samples_per_s") else "cost"

    def extent(metric: str, k: str) -> float | None:
        have = [e for e in envs if k in e.get("extent", {}).get("total", {})]
        return _mean_or_none([e["extent"]["total"][k][metric] for e in have])

    values = {
        "F1": -float(row["F1"]),  # the run's F1 value (bin fraction; instance coverage before 2026-11-22)
        "instance_cov": float(np.mean(coverage)),
        "time_obj": float(row["time_objective_mean"]),
        "F3": float(row[f3_key]),
        "n_sensors": int(row["n_sensors"]),
        "n_models": len(set(row["models"].split("|"))) if row.get("models") else None,
        "theta_1": extent("theta_coverage", "1"),
        "theta_5": extent("theta_coverage", "5"),
        "length_1": extent("length_coverage", "1"),
        "length_5": extent("length_coverage", "5"),
        "continuous_1": extent("continuous", "1"),
        "worst_tree_cov": float(np.min(coverage)),
        "path_m": _mean_or_none([e["path_length_m"] for e in envs if e.get("path_length_m") is not None]),
        "s_baseline_cov": float(row["baseline_coverage_mean"]) if row.get("baseline_coverage_mean") else None,
    }
    for m in ("1", "5"):
        values[f"bin_frac_{m}"] = _mean_or_none([e["bin_fraction"]["total"][m] for e in envs
                                                 if m in e.get("bin_fraction", {}).get("total", {})])  # fmt: skip
    for cls in CLASSES:
        values[f"{cls}_cov"] = _mean_or_none([e["coverage"][cls][k_ref] for e in envs
                                              if k_ref in e.get("coverage", {}).get(cls, {})])  # fmt: skip
    return values


def collect(run_dir: str) -> tuple[list[dict], str]:
    """Values of every simulated rig with a metrics.json, and the F3 definition ("samples_per_s" or "cost")."""
    with open(os.path.join(run_dir, "index.csv"), newline="") as f:
        ok = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    rows = []
    for r in ok:
        path = os.path.join(run_dir, "evals", r["rig_id"], "metrics.json")
        if not os.path.exists(path):
            print(f"[WARNING]: {r['rig_id']} is ok in the index but has no metrics.json; skipped")
            continue
        with open(path) as f:
            rows.append(rig_values(r, json.load(f)))
    f3 = "samples_per_s" if ok and all(r.get("samples_per_s") for r in ok) else "cost"
    return rows, f3


CANDIDATES = ("time_obj", "instance_cov", "bin_frac_1", "bin_frac_5", "theta_1", "theta_5", "length_1", "length_5", "continuous_1", "trunk_cov", "branch_cov",
              "spur_cov", "worst_tree_cov", "path_m", "s_baseline_cov", "n_models")  # fmt: skip


def correlations(rows: list[dict]) -> list[dict]:
    """Per candidate: n rigs with it, Spearman rho with F1, F3 and the sensor count, and its range."""
    out = []
    for name in CANDIDATES:
        have = [r for r in rows if r.get(name) is not None]
        v = np.array([r[name] for r in have], dtype=float)
        result = {"name": name, "n": len(have), "rho_F1": None, "rho_F3": None, "rho_n_sensors": None,
                  "min": float(v.min()) if len(v) else None, "max": float(v.max()) if len(v) else None}  # fmt: skip
        if len(have) >= 3 and np.ptp(v) > 0:
            for key, ref in (("rho_F1", "F1"), ("rho_F3", "F3"), ("rho_n_sensors", "n_sensors")):
                ref_v = np.array([r[ref] for r in have], dtype=float)
                result[key] = float(spearmanr(v, ref_v).statistic) if np.ptp(ref_v) > 0 else None
        out.append(result)
    return out


def _fmt(x, digits=3) -> str:
    return "     -" if x is None else f"{x:+.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=None, help="Run directory or run id (default: newest in --runs-dir).")
    parser.add_argument("--runs-dir", default=RUNS_DIR, help="Parent directory of runs (default: data/runs).")
    parser.add_argument("--redundant", type=float, default=0.95, help="|rho| with F1 at which a candidate is flagged.")
    args = parser.parse_args()

    run_dir = resolve_run_dir(args.run, args.runs_dir)
    rows, f3 = collect(run_dir)
    if len(rows) < 3:
        print(f"[ERROR]: {run_dir}: {len(rows)} simulated rigs with metrics; need at least 3 for rank correlations")
        sys.exit(1)
    n_models = sorted({r["n_models"] for r in rows if r["n_models"] is not None})
    print(f"[INFO]: {os.path.basename(os.path.normpath(run_dir))}: {len(rows)} simulated rigs; F3 = {f3}; "
          f"sensor models per rig: {n_models}")  # fmt: skip
    rho = spearmanr([r["F3"] for r in rows], [r["n_sensors"] for r in rows]).statistic
    print(f"[INFO]: F3 vs sensor count: rho {rho:+.3f}" + ("  (one sensor type: F3 is a step function of the count)"
                                                          if rho > 0.999 else ""))  # fmt: skip
    print(f"\n{'candidate':16s} {'n':>4s} {'vs F1':>7s} {'vs F3':>7s} {'vs count':>9s}   {'range':>21s}")
    for c in correlations(rows):
        flag = "  redundant with F1" if c["rho_F1"] is not None and abs(c["rho_F1"]) >= args.redundant else ""
        if c["n"] and c["rho_F1"] is None:
            flag = "  (constant or too few rigs)"
        if not c["n"]:
            flag = "  (not in this run)"
        span = "" if c["min"] is None else f"{c['min']:9.3f} .. {c['max']:9.3f}"
        print(f"{c['name']:16s} {c['n']:4d} {_fmt(c['rho_F1']):>7s} {_fmt(c['rho_F3']):>7s} "
              f"{_fmt(c['rho_n_sensors']):>9s}   {span:>21s}{flag}")  # fmt: skip
    print(f"\n|rho| >= {args.redundant} with F1: ranks rigs almost as coverage does, so it adds little as an "
          "objective. A narrow range means little to optimize either way.")  # fmt: skip
    return


if __name__ == "__main__":
    main()
