#!/usr/bin/env python3
"""
NSGA-II objectives from one rig evaluation's ``metrics.json`` (written by scripts/evaluate_rig.py). Two objectives
since 2026-11-30, both minimized: [F1, F3]. The evaluation is of the run's policy (``--policy``): NBV, or the fixed
S path alone.

F1 = -mean over envs of the bin fraction of the whole tree: the fraction of all bins of all instances (every
      instance's 20 x 36 (length, theta) bins) with >= bin_min_hits hits (the run's --req-bin-counts, default 1).
      Class-agnostic: classes only steer NBV's choice of the next view, never the objectives. Every instance has the
      same number of bins, so this is the mean over instances of the fraction of each one's surface seen; unlike
      instance coverage it does not saturate once a part shows a few bins. Before 2026-11-22: instance coverage
      (instances with >= instance_min_bins seen bins), still reported as coverage_total / coverage_mean.
F2 =  off since 2026-11-30 (it ranked rigs almost exactly as F1 does); reported as ``time_objective_mean``: the mean
      over envs of the time to first reach the reference bin fraction (--reference-bin-fraction, same threshold as
      F1). An env that never reaches it gets the time budget plus a shortfall penalty, T * (1 + (f_ref - f_final) /
      f_ref): always worse than any env that reached it (range [T, 2T]), and worse the further short it fell. The
      budget (not the env's stop time) is used, so an env stopped early by a plateau is not rewarded for stopping.
      2026-11-22 to 2026-11-30 it was objective F2; before that, the time to a reference instance coverage.
F3 =  total samples per second: the sum over the rig's sensors of width x height x data rate (rig_codec
      SensorCatalog.samples_per_s), from the rig design (no simulation needed). A proxy for the data the rig
      produces and must be processed; samples are treated alike across sensor types. Before 2026-11-19: sensor cost
      (USD), still reported as the index's ``cost`` column.
"""
import numpy as np

N_OBJ = 2  # [F1, F3]
# The default coverage definition (run_nsga2.py / evaluate_rig.py --req-bin-counts 1 --req-instance-counts 5). A run
# stores its rule in run.yaml; evaluate_rig.py records the one it used in metrics.json config.coverage_rule, and a
# mismatch with the run's fails the evaluation, so results under different definitions are never mixed in one run.
DEFAULT_COVERAGE_RULE = {"bin_min_hits": 1, "instance_min_bins": 5}
# What each objective measures; stored in run.yaml settings so a resumed run never mixes definitions in one front.
F1_DEFINITION = "bin_fraction"
F3_DEFINITION = "samples_per_s"
OBJECTIVE_DEFINITIONS = {"f1": F1_DEFINITION, "f2": "off", "f3": F3_DEFINITION}
# What an evaluation measured (metrics.json config.objectives): F1's value, and the reported time.
TIME_DEFINITION = "time_to_bin_fraction"
EVALUATION_DEFINITIONS = {"f1": F1_DEFINITION, "time": TIME_DEFINITION}
DEFAULT_REFERENCE_BIN_FRACTION = 0.05
# --policy value -> the name stored in run.yaml and metrics.json config.policy
POLICIES = {"nbv": "nbv", "s-baseline": "s_baseline"}


def time_objective(env: dict, time_budget_s: float, reference: float) -> float:
    """One env's time objective (reported; see module docstring)."""
    if env["reached_reference"]:
        return float(env["time_to_reference_s"])
    shortfall = (reference - min(max(env["objective_bin_fraction"], 0.0), reference)) / reference
    return time_budget_s * (1.0 + shortfall)


def _check_config(metrics: dict, coverage_rule: dict, policy: str) -> tuple[float, float]:
    """The evaluation's time budget and reference bin fraction, after checking it used the run's definitions."""
    config = metrics.get("config", {})
    rule = config.get("coverage_rule")
    if rule != coverage_rule:
        raise ValueError(f"metrics.json coverage rule {rule} is not the run's {coverage_rule}")
    if config.get("objectives") != EVALUATION_DEFINITIONS:
        raise ValueError(f"metrics.json objectives {config.get('objectives')} are not {EVALUATION_DEFINITIONS} (an "
                         "evaluation from an older evaluate_rig.py?)")  # fmt: skip
    if config.get("policy") != policy:
        raise ValueError(f"metrics.json policy {config.get('policy')!r} is not the run's {policy!r}")
    return float(config["termination"]["max_sim_time_s"]), float(config["reference_bin_fraction"])


def objectives_from_metrics(metrics: dict, samples_per_s: float, coverage_rule: dict, policy: str = "nbv") -> dict:
    """
    :param coverage_rule: the run's coverage rule; the evaluation must have used it.
    :param policy: the run's policy ("nbv" or "s_baseline", POLICIES values); the evaluation must have used it.
    :return: ``{"F": [F1, F3], **summary}`` for a successful evaluation; raises ValueError otherwise.
    """
    if metrics.get("status") != "ok":
        raise ValueError(f"Evaluation did not succeed: {metrics.get('error', metrics.get('status'))}")
    budget, f_ref = _check_config(metrics, coverage_rule, policy)
    envs = metrics["envs"]
    fraction = np.array([e["objective_bin_fraction"] for e in envs])
    coverage = np.array([e["coverage_total"] for e in envs])
    times = np.array([time_objective(e, budget, f_ref) for e in envs])
    reached = np.array([e["reached_reference"] for e in envs])
    return {
        "F": [-float(fraction.mean()), float(samples_per_s)],
        "bin_fraction_mean": float(fraction.mean()),
        "bin_fraction_std": float(fraction.std()),
        "coverage_mean": float(coverage.mean()),
        "coverage_std": float(coverage.std()),
        "time_objective_mean": float(times.mean()),
        "n_envs_reached_reference": int(reached.sum()),
        "time_to_reference_mean": float(np.mean([e["time_to_reference_s"] for e in envs if e["reached_reference"]]))
        if reached.any()
        else None,
        "path_length_mean": float(np.mean([e["path_length_m"] for e in envs])),
        "path_to_reference_mean": float(np.mean([e["path_to_reference_m"] for e in envs if e["reached_reference"]]))
        if reached.any()
        else None,
        "n_envs": len(envs),
        "n_envs_failed": int(sum(e["reason_name"] == "UNREACHABLE_GOALS" for e in envs)),
        **baseline_summary(metrics.get("baseline"), budget, f_ref),
    }


BASELINE_FIELDS = (
    "baseline_bin_fraction_mean", "baseline_coverage_mean", "baseline_coverage_std", "baseline_time_objective_mean",
    "baseline_n_envs_reached_reference", "baseline_sim_time_mean", "baseline_n_envs_incomplete",
)  # fmt: skip


def baseline_summary(baseline: dict | None, time_budget_s: float, reference: float) -> dict:
    """
    The S baseline's results (metrics.json ``baseline``), measured as the objectives measure NBV: the bin
    fraction and instance coverage under the same rule, and the same time objective (T = the NBV budget, so the two are on one scale). Not an objective;
    reported next to them. All None when the evaluation ran without the baseline (--no-run-S-baseline).
    """
    if baseline is None:
        return dict.fromkeys(BASELINE_FIELDS)
    envs = baseline["envs"]
    coverage = np.array([e["coverage_total"] for e in envs])
    return {
        "baseline_bin_fraction_mean": float(np.mean([e["objective_bin_fraction"] for e in envs])),
        "baseline_coverage_mean": float(coverage.mean()),
        "baseline_coverage_std": float(coverage.std()),
        "baseline_time_objective_mean": float(np.mean([time_objective(e, time_budget_s, reference)
                                                       for e in envs])),  # fmt: skip
        "baseline_n_envs_reached_reference": int(sum(e["reached_reference"] for e in envs)),
        "baseline_sim_time_mean": float(np.mean([e["t_end"] for e in envs])),
        "baseline_n_envs_incomplete": int(sum(e["reason_name"] != "PATH_COMPLETE" for e in envs)),
    }


def placeholder_objectives(samples_per_s: float) -> list[float]:
    """F ([F1, F3]) for rigs that were not simulated (infeasible) or whose simulation failed: nothing seen."""
    return [0.0, float(samples_per_s)]
