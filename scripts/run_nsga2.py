#!/usr/bin/env python3
"""
NSGA-II search over sensor rigs (mount-platform radius / colatitude, sensor count, model per Lloyd site).

This process never imports Isaac Sim: each rig is evaluated by its own `evaluate_rig.py` subprocess, pinned to a GPU
slot. Results, checkpoints and rigs go to data/runs/<run_id>/ (see moo/run_dir.py). Interrupt at any time and resume
with --resume <run_id>; finished rigs are never re-simulated.

    python scripts/run_nsga2.py --pop-size 20 --n-gen 30 --num-envs 20
    python scripts/run_nsga2.py --dry-run --pop-size 8 --n-gen 3     # no simulation (pipeline check)
    python scripts/run_nsga2.py --resume nsga_20261028_140000 --n-gen 40
"""
import argparse
import csv
import os
import platform
import subprocess
import sys
from datetime import datetime
from multiprocessing.pool import ThreadPool

import numpy as np
import pymoo
import yaml
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.parallelization import StarmapParallelization
from pymoo.termination import get_termination

from moo import rig_codec as rc
from moo.callbacks import CheckpointCallback, load_checkpoint
from moo.evaluators import PHYSICS_BACKENDS, SubprocessEvaluator, SyntheticEvaluator
from moo.objectives import DEFAULT_COVERAGE_RULE, DEFAULT_REFERENCE_BIN_FRACTION, OBJECTIVE_DEFINITIONS, POLICIES
from moo.progress import GenerationProgress
from moo.operators import (
    DEFAULT_OPERATORS,
    RigCrossover,
    RigDuplicateElimination,
    RigMutation,
    RigRepair,
    RigSampling,
    apply_operator_settings,
    operator_settings,
)
from moo.run_dir import RUNS_DIR, RunDir, new_run_id
from moo.sensor_cfg_problem import SensorRigProblem

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPTS_DIR)
# Settings that define a run; on --resume they come from run.yaml, not the command line.
RUN_SETTINGS = ("search_space", "pop_size", "seed", "seed_rigs", "time_budget_s", "reference_bin_fraction", "num_envs",
                "max_capture_poses", "dry_run", "physics_backend")  # fmt: skip


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


def _probability(value: str) -> float:
    p = float(value)
    if not 0.0 <= p <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {p}")
    return p


def _non_negative(value: str) -> float:
    x = float(value)
    if x < 0.0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {x}")
    return x


# operator setting -> its command-line flag
OPERATOR_FLAGS = {k: "--" + k.replace("_", "-") for k in DEFAULT_OPERATORS}


def operators_from_args(args) -> dict:
    """The operator settings asked for on the command line; flags left out take DEFAULT_OPERATORS."""
    return operator_settings({k: getattr(args, k) for k in DEFAULT_OPERATORS})


def coverage_rule_from_args(args) -> dict:
    """The coverage rule asked for on the command line; flags left out take the default."""
    return {
        "bin_min_hits": DEFAULT_COVERAGE_RULE["bin_min_hits"] if args.req_bin_counts is None else args.req_bin_counts,
        "instance_min_bins": (
            DEFAULT_COVERAGE_RULE["instance_min_bins"] if args.req_instance_counts is None else args.req_instance_counts
        ),
    }


def evaluate_rig_args(settings: dict) -> list[str]:
    """The run's settings that every evaluate_rig.py call gets (besides those SubprocessEvaluator adds itself)."""
    rule = settings["coverage_rule"]
    extra = ["--req-bin-counts", str(rule["bin_min_hits"]), "--req-instance-counts", str(rule["instance_min_bins"])]
    policy = settings.get("policy", "nbv")
    extra += ["--policy", {v: k for k, v in POLICIES.items()}[policy]]
    if policy == "nbv":  # with s-baseline the S path is the evaluation (evaluate_rig.py rejects the flag)
        extra.append("--run-S-baseline" if settings.get("run_S_baseline", False) else "--no-run-S-baseline")
    if settings["num_envs"] is not None:
        extra += ["--num-envs", str(settings["num_envs"])]
    if settings["max_capture_poses"] is not None:
        extra += ["--max-capture-poses", str(settings["max_capture_poses"])]
    return extra


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--search-space", default=os.path.join(SCRIPTS_DIR, "moo", "config", "spherical_search_space.yaml")
    )
    parser.add_argument("--pop-size", type=int, default=20)
    parser.add_argument("--n-gen", type=int, default=30, help="Total generations (on --resume: run until this many).")
    parser.add_argument("--seed", type=int, default=0, help="GA seed (the simulation's tree seed is evaluate_rig's).")
    parser.add_argument(
        "--seed-rigs", nargs="*", default=[],
        help="Rig yamls placed in the initial population (generation 1), each replacing one uniformly sampled rig "
        "(snapped to the search space). Default: none, the initial population is fully uniform random.",
    )  # fmt: skip
    parser.add_argument("--time-budget-s", type=float, default=180.0, help="NBV sim-time budget per rig.")
    ops = DEFAULT_OPERATORS
    parser.add_argument(
        "--crossover-prob", type=_probability, default=None,
        help=f"Share of parent pairs crossed; the rest are copied, then mutated (default {ops['crossover_prob']}).",
    )  # fmt: skip
    parser.add_argument(
        "--crossover-swap-prob", type=_probability, default=None,
        help=f"Uniform crossover: per-gene chance the two children swap their parents' values "
        f"(default {ops['crossover_swap_prob']}).",
    )  # fmt: skip
    parser.add_argument(
        "--mutation-platform-prob", type=_probability, default=None,
        help=f"Per platform gene (radius, colatitude, sensor count): chance of a +-1 step per child "
        f"(default {ops['mutation_platform_prob']}).",
    )  # fmt: skip
    parser.add_argument(
        "--mutation-model-rate", type=_non_negative, default=None,
        help=f"Expected model resets per child: each used site gets a random model with probability rate / n_sensors "
        f"(default {ops['mutation_model_rate']}; 0 disables model mutation).",
    )  # fmt: skip
    parser.add_argument(
        "--reference-bin-fraction", type=float, default=DEFAULT_REFERENCE_BIN_FRACTION,
        help="Bin fraction (whole tree) whose time to reach is reported (time_objective_mean; not an objective) "
        "(default %(default)s).",
    )  # fmt: skip
    parser.add_argument(
        "--req-bin-counts", type=_positive_int, default=None,
        help=f"Coverage rule: hits a bin needs to count as seen (default {DEFAULT_COVERAGE_RULE['bin_min_hits']}). "
        "Stored with the run and passed to evaluate_rig.py; a resumed run keeps its own.",
    )  # fmt: skip
    parser.add_argument(
        "--policy", choices=sorted(POLICIES), default=None,
        help="What each evaluation runs (default nbv): nbv (capture, then next-best-view) or s-baseline (the fixed S "
        "path alone, no capture). The objectives measure that policy. Stored with the run; --resume keeps it.",
    )  # fmt: skip
    parser.add_argument(
        "--run-S-baseline", action=argparse.BooleanOptionalAction, default=None,
        help="--policy nbv: run the S-shaped baseline path before NBV in every evaluation (default: on; "
        "--no-run-S-baseline to skip). Its results are reported next to the objectives, not used by them. Stored "
        "with the run.",
    )  # fmt: skip
    parser.add_argument(
        "--req-instance-counts", type=_positive_int, default=None,
        help=f"Coverage rule: seen bins an instance needs to count as seen (default "
        f"{DEFAULT_COVERAGE_RULE['instance_min_bins']}). Stored with the run and passed to evaluate_rig.py.",
    )  # fmt: skip
    parser.add_argument("--num-envs", type=int, default=None, help="Trees per evaluation (default: task config).")
    parser.add_argument("--max-capture-poses", type=int, default=None, help="Debug: passed to evaluate_rig.py.")
    parser.add_argument(
        "--physics-backend",
        choices=PHYSICS_BACKENDS,
        default="newton",
        help="Simulation backend for rig evaluations: newton (Newton physics + Newton Warp renderer; correct UV bins, "
        "~4x faster) or physx (PhysX + Isaac RTX). Stored with the run; a resumed run keeps its backend (runs from "
        "before the flag: physx).",
    )
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU ids for simulations, e.g. '0,1'.")
    parser.add_argument("--slots-per-gpu", type=int, default=1, help="Concurrent simulations per GPU.")
    parser.add_argument("--timeout-s", type=float, default=None, help="Wall-clock limit per rig (failed if exceeded).")
    parser.add_argument(
        "--max-consecutive-failures", type=int, default=5,
        help="Stop the run after this many simulations fail in a row (0 = never); fix the cause, then --resume.",
    )  # fmt: skip
    parser.add_argument("--tag", default=None, help="Suffix for the run id.")
    parser.add_argument("--runs-dir", default=RUNS_DIR, help="Parent directory of run directories (default: data/runs).")
    parser.add_argument("--resume", default=None, metavar="RUN_ID", help="Continue a run from its checkpoint.")
    parser.add_argument("--dry-run", action="store_true", help="Synthetic results instead of simulating (pipeline test).")
    parser.add_argument("--no-progress", action="store_true", help="Disable the per-generation progress bar.")
    return parser.parse_args()


def git_hash() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_DIR, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_run_yaml(run_dir: RunDir, settings: dict, space: rc.SearchSpace, catalog: rc.SensorCatalog) -> None:
    with open(settings["search_space"]) as f:
        space_cfg = yaml.safe_load(f)
    catalog_snapshot = {}
    for model in space.allowed_models:
        sensor_type = catalog.sensor_type(model)
        with open(os.path.join(catalog.sensor_cfg_dir, sensor_type, f"{model}.yaml")) as f:
            catalog_snapshot[model] = yaml.safe_load(f)
    run = {
        "run_id": run_dir.run_id,
        "created": datetime.now().isoformat(timespec="seconds"),
        "git_hash": git_hash(),
        "python": platform.python_version(),
        "pymoo": pymoo.__version__,
        "settings": settings,
        "search_space": space_cfg,
        "search_space_digest": space.digest,
        "catalog": catalog_snapshot,
        "objectives": [f"F1: -bin fraction (bins of the whole tree with >= {settings['coverage_rule']['bin_min_hits']}"
                       f" hits, mean over envs) of the {settings['policy']} policy",
                       "F3: samples per second (sum of width x height x rate over sensors)"],
        "reported": [f"time to bin fraction {settings['reference_bin_fraction']} (s; penalized if not reached)"],  # fmt: skip
        "resumed": [],
    }
    with open(run_dir.run_yaml, "w") as f:
        yaml.safe_dump(run, f, sort_keys=False)
    return


def write_pareto(run_dir: RunDir, res, space: rc.SearchSpace) -> str:
    path = os.path.join(run_dir.root, "pareto.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rig_id", "bin_fraction", "samples_per_s", "rig_yaml", "eval_dir"])
        if res.opt is not None:
            for ind in res.opt:
                if ind.CV[0] > 0:
                    continue
                rid = rc.rig_id(rc.Genome.from_x(ind.X, space), space)
                writer.writerow([rid, -ind.F[0], ind.F[1], run_dir.rig_yaml(rid), run_dir.eval_dir(rid)])
    return path


def plot_commands(run_dir: RunDir, runs_dir: str, policy: str = "nbv") -> list[str]:
    """
    Commands to plot the run and its best rig (the rig plot_nsga_run.py also calls best: the highest F1 value,
    -F1, among simulated rigs): the evaluated policy's log (nbv.h5, or baseline.h5 for the s_baseline policy), and
    with nbv the rig's S baseline if it has one; relative to the project root when the run is under it.
    """
    def shown(path: str) -> str:
        rel = os.path.relpath(path, PROJECT_DIR)
        return path if rel.startswith("..") else rel

    nsga = f"python scripts/plot_nsga_run.py --run {run_dir.run_id}"
    if os.path.abspath(runs_dir) != os.path.abspath(RUNS_DIR):
        nsga += f" --runs-dir {shown(os.path.abspath(runs_dir))}"
    lines = [nsga]
    ok = [r for r in run_dir.rows() if r["status"] == "ok"]
    if not ok:
        return lines + ["(no simulated rig to plot with plot_nbv_run.py)"]
    best = max(ok, key=lambda r: -float(r["F1"]))
    log = "baseline.h5" if policy == "s_baseline" else "nbv.h5"
    eval_h5 = os.path.join(run_dir.eval_dir(best["rig_id"]), log)
    if not os.path.exists(eval_h5):  # e.g. --dry-run: no simulation, no log
        return lines + [f"(best rig {best['rig_id']} has no {shown(os.path.abspath(eval_h5))} to plot)"]
    lines.append(f"python scripts/plot_nbv_run.py --eval {shown(os.path.abspath(eval_h5))}")
    baseline_h5 = os.path.join(run_dir.eval_dir(best["rig_id"]), "baseline.h5")
    if policy == "nbv" and os.path.exists(baseline_h5):  # the same rig on the S baseline path
        lines.append(f"python scripts/plot_nbv_run.py --eval {shown(os.path.abspath(baseline_h5))}")
    return lines


def main():
    args = parse_args()
    settings = {k: getattr(args, k) for k in RUN_SETTINGS}
    settings["coverage_rule"] = coverage_rule_from_args(args)  # the coverage definition F1 / F2 are computed with
    settings["operators"] = operators_from_args(args)  # crossover / mutation rates
    settings.update(OBJECTIVE_DEFINITIONS)  # what F1, F2 (off), F3 measure
    settings["policy"] = POLICIES[args.policy or "nbv"]
    if settings["policy"] == "s_baseline" and args.run_S_baseline is not None:
        raise SystemExit("[NSGA]: --run-S-baseline / --no-run-S-baseline only apply to --policy nbv (with s-baseline "
                         "the S path is the evaluation)")  # fmt: skip
    settings["run_S_baseline"] = settings["policy"] == "nbv" and args.run_S_baseline is not False
    if args.resume:
        run_dir = RunDir(args.resume, runs_dir=args.runs_dir)
        with open(run_dir.run_yaml) as f:
            run_yaml = yaml.safe_load(f)
        settings = run_yaml["settings"]
        # runs before 2026-11-19 have no coverage_rule: their F1 counted >= 5 hits per instance, not bins
        if settings.get("coverage_rule") is None:
            raise SystemExit(
                f"[NSGA]: run {args.resume} was evaluated with the former coverage rule (>= 5 hits per instance); the "
                "objectives now count bins. Resuming would mix the two definitions in one front: start a new run."
            )
        flags = (("bin_min_hits", args.req_bin_counts), ("instance_min_bins", args.req_instance_counts))
        asked = {k: v for k, v in flags if v is not None}
        if args.run_S_baseline is not None and args.run_S_baseline != settings.get("run_S_baseline", False):
            raise SystemExit(
                f"[NSGA]: run {args.resume} has run_S_baseline = {settings.get('run_S_baseline', False)}; "
                "--(no-)run-S-baseline would change it mid-run. Drop the flag, or start a new run."
            )
        if args.policy is not None and POLICIES[args.policy] != settings.get("policy", "nbv"):
            raise SystemExit(
                f"[NSGA]: run {args.resume} has policy {settings.get('policy', 'nbv')}; --policy {args.policy} would "
                "change it mid-run. Drop the flag, or start a new run."
            )
        # runs before 2026-12-03 have no "operators": they ran with the defaults
        settings["operators"] = operator_settings(settings.get("operators"))
        asked_ops = {k: getattr(args, k) for k in DEFAULT_OPERATORS if getattr(args, k) is not None}
        changed_ops = {OPERATOR_FLAGS[k]: v for k, v in asked_ops.items() if v != settings["operators"][k]}
        if changed_ops:
            raise SystemExit(
                f"[NSGA]: run {args.resume} uses operators {settings['operators']}; {changed_ops} would change them "
                "mid-run. Drop the flags, or start a new run."
            )
        if any(settings["coverage_rule"][k] != v for k, v in asked.items()):
            raise SystemExit(
                f"[NSGA]: run {args.resume} uses coverage rule {settings['coverage_rule']}; --req-bin-counts / "
                f"--req-instance-counts {asked} would change it mid-run. Drop the flags, or start a new run."
            )
        # F3 was sensor cost (USD) before 2026-11-19; F1 / F2 were instance coverage before 2026-11-22 (no key);
        # F2 was the time to a bin fraction 2026-11-22 to 2026-11-30, and is off since
        changed = {k: (settings.get(k), v) for k, v in OBJECTIVE_DEFINITIONS.items() if settings.get(k) != v}
        if changed:
            raise SystemExit(
                f"[NSGA]: run {args.resume} has objectives {', '.join(f'{k} = {old}' for k, (old, _) in changed.items())}"
                f" (None: an earlier definition); they are now "
                f"{', '.join(f'{k} = {new}' for k, (_, new) in changed.items())}. Resuming would mix the two in one "
                "front: start a new run instead."
            )
        run_yaml["resumed"].append({"at": datetime.now().isoformat(timespec="seconds"), "n_gen": args.n_gen})
        with open(run_dir.run_yaml, "w") as f:
            yaml.safe_dump(run_yaml, f, sort_keys=False)

    space = rc.SearchSpace.from_yaml(settings["search_space"])
    catalog = rc.SensorCatalog()
    for model in space.allowed_models:  # a bad sensor yaml fails here, not in the first evaluation
        catalog.check(model)
    if not args.resume:  # a malformed seed rig fails here, before the run directory exists
        for path in settings["seed_rigs"]:
            try:
                rc.check_rig_yaml(path, space, catalog)
            except ValueError as e:
                raise SystemExit(f"[NSGA]: --seed-rigs: {e}") from e
    if not args.resume:
        run_dir = RunDir(new_run_id(args.tag), runs_dir=args.runs_dir)
        write_run_yaml(run_dir, settings, space, catalog)
    print(f"[NSGA]: run {run_dir.run_id} -> {run_dir.root}")
    rule = settings["coverage_rule"]
    print(f"[NSGA]: policy {settings['policy']}; objectives F1 = bin fraction (bins with >= {rule['bin_min_hits']} "
          f"hits, whole tree), F3 = samples per second. Reported: time to a bin fraction of "
          f"{settings['reference_bin_fraction']}, instance coverage (>= {rule['instance_min_bins']} such bins)")  # fmt: skip
    if settings["policy"] == "nbv":
        print(f"[NSGA]: S baseline: {'on' if settings.get('run_S_baseline', False) else 'off'}")
    print(f"[NSGA]: operators: {settings['operators']}")

    budget, f_ref = settings["time_budget_s"], settings["reference_bin_fraction"]
    slots = [int(g) for g in args.gpus.split(",") for _ in range(args.slots_per_gpu)]
    if settings["dry_run"]:
        evaluator = SyntheticEvaluator(
            budget, f_ref, seed=settings["seed"], coverage_rule=settings["coverage_rule"],
            run_S_baseline=settings.get("run_S_baseline", False), policy=settings["policy"],
        )  # fmt: skip
    else:
        extra = evaluate_rig_args(settings)
        # older run.yaml: "backend" (2026-11-05), or no key at all (runs from before the flag were PhysX)
        backend = settings.get("physics_backend", settings.get("backend", "physx"))
        print(f"[NSGA]: physics backend {backend}")
        evaluator = SubprocessEvaluator(
            slots, budget, f_ref, extra_args=extra, timeout_s=args.timeout_s, physics_backend=backend
        )
    n_parallel = 1 if settings["dry_run"] else len(slots)
    pool = ThreadPool(n_parallel) if n_parallel > 1 else None
    runner = StarmapParallelization(pool.starmap) if pool else None
    progress = None if args.no_progress else GenerationProgress()

    try:
        if args.resume:
            algorithm = load_checkpoint(run_dir)
            algorithm.problem.attach(run_dir, evaluator, runner, progress)
            algorithm.problem.coverage_rule = dict(settings["coverage_rule"])  # run.yaml is authoritative
            algorithm.problem.policy = settings["policy"]
            apply_operator_settings(algorithm.mating.crossover, algorithm.mating.mutation, settings["operators"])
            algorithm.problem.max_consecutive_failures = args.max_consecutive_failures
            algorithm.problem.consecutive_failures = 0
            algorithm.callback.attach(run_dir)
            algorithm.termination = get_termination("n_gen", args.n_gen)
            print(f"[NSGA]: resuming after generation {algorithm.n_gen}, running to {args.n_gen}")
            res = algorithm.run()
        else:
            problem = SensorRigProblem(
                space, catalog, run_dir, evaluator, runner,
                max_consecutive_failures=args.max_consecutive_failures, progress=progress,
                coverage_rule=settings["coverage_rule"], policy=settings["policy"],
            )  # fmt: skip
            seeds = [rc.genome_from_rig_yaml(p, space).to_x() for p in settings["seed_rigs"]]
            ops = settings["operators"]
            max_samples = space.max_total * max(catalog.samples_per_s(m) for m in space.allowed_models)
            algorithm = NSGA2(
                pop_size=settings["pop_size"],
                sampling=RigSampling(space, seeds=seeds),
                crossover=RigCrossover(space, prob=ops["crossover_prob"], swap_prob=ops["crossover_swap_prob"]),
                mutation=RigMutation(space, prob_platform=ops["mutation_platform_prob"],
                                     model_rate=ops["mutation_model_rate"]),  # fmt: skip
                repair=RigRepair(space),
                eliminate_duplicates=RigDuplicateElimination(space),
            )
            algorithm.setup(
                problem,
                termination=get_termination("n_gen", args.n_gen),
                seed=settings["seed"],
                callback=CheckpointCallback(run_dir, space, hv_ref_point=[0.0, max_samples]),
                verbose=True,
            )
            res = algorithm.run()
    finally:
        if pool:
            pool.close()

    print(f"[NSGA]: done. Pareto front: {write_pareto(run_dir, res, space)}")
    print("[NSGA]: plot the run and its best rig (F1):")
    for line in plot_commands(run_dir, args.runs_dir, settings["policy"]):
        print(f"    {line}")
    return


if __name__ == "__main__":
    sys.exit(main())
