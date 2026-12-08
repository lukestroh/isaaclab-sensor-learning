"""run_nsga2.py end to end with --dry-run (synthetic evaluator): run, checkpoint, resume."""

import csv
import json
import os
import runpy
import sys

import yaml

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "scripts")
sys.path.insert(0, SCRIPTS)


def run_cli(*argv):
    old = sys.argv
    sys.argv = ["run_nsga2.py", *argv]
    try:
        runpy.run_path(os.path.join(SCRIPTS, "run_nsga2.py"), run_name="__main__")
    except SystemExit as e:
        assert not e.code
    finally:
        sys.argv = old
    return


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_dry_run_checkpoint_and_resume(tmp_path):
    runs = str(tmp_path / "runs")
    run_cli("--dry-run", "--pop-size", "6", "--n-gen", "2", "--tag", "t", "--runs-dir", runs)
    (run_id,) = os.listdir(runs)
    root = os.path.join(runs, run_id)
    assert [r["generation"] for r in rows(os.path.join(root, "progress.csv"))] == ["1", "2"]
    n_after_first = len(rows(os.path.join(root, "index.csv")))

    run_cli("--resume", run_id, "--n-gen", "4", "--runs-dir", runs)
    # resumed run continues with generation 3 (not a repeat of 2)
    assert [r["generation"] for r in rows(os.path.join(root, "progress.csv"))] == ["1", "2", "3", "4"]
    assert sorted(os.listdir(os.path.join(root, "generations"))) == [f"gen_{g:04d}" for g in (1, 2, 3, 4)]
    index = rows(os.path.join(root, "index.csv"))
    assert len(index) > n_after_first and len({r["rig_id"] for r in index}) == len(index)  # nothing simulated twice
    for r in index:
        assert os.path.exists(os.path.join(root, "rigs", f"{r['rig_id']}.yaml"))
    with open(os.path.join(root, "run.yaml")) as f:
        run = yaml.safe_load(f)
    assert run["settings"]["pop_size"] == 6 and len(run["resumed"]) == 1
    assert rows(os.path.join(root, "pareto.csv"))  # non-empty front
    return


def test_physics_backend_defaults_to_newton_and_is_passed_to_evaluate_rig(tmp_path):
    import pytest
    from moo.evaluators import EVALUATE_RIG, SubprocessEvaluator

    runs = str(tmp_path / "runs")
    run_cli("--dry-run", "--pop-size", "4", "--n-gen", "1", "--runs-dir", runs)
    (run_id,) = os.listdir(runs)
    with open(os.path.join(runs, run_id, "run.yaml")) as f:
        assert yaml.safe_load(f)["settings"]["physics_backend"] == "newton"  # stored with the run (resume keeps it)
    for backend in ("newton", "physx"):
        cmd = SubprocessEvaluator([0], 20.0, 0.4, physics_backend=backend).command("rig.yaml", "out")
        assert cmd[1] == EVALUATE_RIG and os.path.exists(EVALUATE_RIG)
        assert cmd[cmd.index("--physics-backend") + 1] == backend
    with pytest.raises(ValueError):
        SubprocessEvaluator([0], 20.0, 0.4, physics_backend="phyx")
    return


def test_resume_refuses_a_run_from_the_former_coverage_rule(tmp_path):
    import pytest
    from moo.objectives import DEFAULT_COVERAGE_RULE

    runs = str(tmp_path / "runs")
    run_cli("--dry-run", "--pop-size", "4", "--n-gen", "1", "--runs-dir", runs)
    (run_id,) = os.listdir(runs)
    run_yaml = os.path.join(runs, run_id, "run.yaml")
    with open(run_yaml) as f:
        run = yaml.safe_load(f)
    assert run["settings"]["coverage_rule"] == DEFAULT_COVERAGE_RULE  # recorded with the run
    del run["settings"]["coverage_rule"]  # as runs before 2026-11-19 (F1 = >= 5 hits per instance)
    with open(run_yaml, "w") as f:
        yaml.safe_dump(run, f, sort_keys=False)
    old = sys.argv
    sys.argv = ["run_nsga2.py", "--resume", run_id, "--n-gen", "2", "--runs-dir", runs]
    try:
        with pytest.raises(SystemExit, match="former coverage rule"):
            runpy.run_path(os.path.join(SCRIPTS, "run_nsga2.py"), run_name="__main__")
    finally:
        sys.argv = old
    return


def test_resume_refuses_a_run_with_the_former_f1_f2(tmp_path):
    import pytest
    from moo.objectives import F1_DEFINITION

    runs = str(tmp_path / "runs")
    run_cli("--dry-run", "--pop-size", "4", "--n-gen", "1", "--runs-dir", runs)
    (run_id,) = os.listdir(runs)
    run_yaml = os.path.join(runs, run_id, "run.yaml")
    with open(run_yaml) as f:
        run = yaml.safe_load(f)
    assert (run["settings"]["f1"], run["settings"]["f2"]) == (F1_DEFINITION, "off")
    assert run["settings"]["reference_bin_fraction"] == 0.05
    with open(os.path.join(runs, run_id, "pareto.csv")) as f:
        assert next(csv.reader(f))[1] == "bin_fraction"
    run["settings"]["f2"] = "time_to_bin_fraction"  # as runs from 2026-11-22 to 2026-11-30 (F2 an objective)
    with open(run_yaml, "w") as f:
        yaml.safe_dump(run, f, sort_keys=False)
    old = sys.argv
    sys.argv = ["run_nsga2.py", "--resume", run_id, "--n-gen", "2", "--runs-dir", runs]
    try:
        with pytest.raises(SystemExit, match="f2 = time_to_bin_fraction.*now f2 = off"):
            runpy.run_path(os.path.join(SCRIPTS, "run_nsga2.py"), run_name="__main__")
    finally:
        sys.argv = old
    return


def test_resume_refuses_a_run_with_the_former_f3(tmp_path):
    import pytest
    from moo.objectives import F3_DEFINITION

    runs = str(tmp_path / "runs")
    run_cli("--dry-run", "--pop-size", "4", "--n-gen", "1", "--runs-dir", runs)
    (run_id,) = os.listdir(runs)
    run_yaml = os.path.join(runs, run_id, "run.yaml")
    with open(run_yaml) as f:
        run = yaml.safe_load(f)
    assert run["settings"]["f3"] == F3_DEFINITION == "samples_per_s"
    with open(os.path.join(runs, run_id, "pareto.csv")) as f:
        assert next(csv.reader(f))[2] == "samples_per_s"
    del run["settings"]["f3"]  # as runs before 2026-11-19 (F3 = sensor cost, USD)
    with open(run_yaml, "w") as f:
        yaml.safe_dump(run, f, sort_keys=False)
    old = sys.argv
    sys.argv = ["run_nsga2.py", "--resume", run_id, "--n-gen", "2", "--runs-dir", runs]
    try:
        with pytest.raises(SystemExit, match="f3 = None"):
            runpy.run_path(os.path.join(SCRIPTS, "run_nsga2.py"), run_name="__main__")
    finally:
        sys.argv = old
    return


def _run_yaml(runs, run_id):
    with open(os.path.join(runs, run_id, "run.yaml")) as f:
        return yaml.safe_load(f)


def test_coverage_rule_flags_are_stored_and_passed_to_evaluate_rig(tmp_path):
    import pytest

    runs = str(tmp_path / "runs")
    run_cli("--dry-run", "--pop-size", "4", "--n-gen", "1", "--runs-dir", runs,
            "--req-bin-counts", "2", "--req-instance-counts", "3")  # fmt: skip
    (run_id,) = os.listdir(runs)
    settings = _run_yaml(runs, run_id)["settings"]
    assert settings["coverage_rule"] == {"bin_min_hits": 2, "instance_min_bins": 3}
    # the dry-run evaluations used the run's rule (otherwise every rig would have failed the rule check)
    index = rows(os.path.join(runs, run_id, "index.csv"))
    assert all(r["status"] in ("ok", "infeasible") for r in index)
    simulated = next(r["rig_id"] for r in index if r["status"] == "ok")
    with open(os.path.join(runs, run_id, "evals", simulated, "metrics.json")) as f:
        assert json.load(f)["config"]["coverage_rule"] == {"bin_min_hits": 2, "instance_min_bins": 3}

    run_nsga2 = runpy.run_path(os.path.join(SCRIPTS, "run_nsga2.py"))  # module namespace, main not run
    extra = run_nsga2["evaluate_rig_args"]({**settings, "num_envs": 5})
    assert extra[:4] == ["--req-bin-counts", "2", "--req-instance-counts", "3"]
    assert extra[4:] == ["--policy", "nbv", "--run-S-baseline", "--num-envs", "5"]  # the S baseline is on by default
    s_extra = run_nsga2["evaluate_rig_args"]({**settings, "num_envs": 5, "policy": "s_baseline"})
    assert s_extra[4:] == ["--policy", "s-baseline", "--num-envs", "5"]  # no --(no-)run-S-baseline with s-baseline

    # resuming keeps the run's rule; the same values are fine, different ones are refused
    run_cli("--resume", run_id, "--n-gen", "2", "--runs-dir", runs, "--req-bin-counts", "2")
    old = sys.argv
    sys.argv = ["run_nsga2.py", "--resume", run_id, "--n-gen", "3", "--runs-dir", runs, "--req-instance-counts", "5"]
    try:
        with pytest.raises(SystemExit, match="would change it mid-run"):
            runpy.run_path(os.path.join(SCRIPTS, "run_nsga2.py"), run_name="__main__")
    finally:
        sys.argv = old
    return


def test_default_coverage_rule_is_1_and_5(tmp_path):
    runs = str(tmp_path / "runs")
    run_cli("--dry-run", "--pop-size", "4", "--n-gen", "1", "--runs-dir", runs)
    (run_id,) = os.listdir(runs)
    assert _run_yaml(runs, run_id)["settings"]["coverage_rule"] == {"bin_min_hits": 1, "instance_min_bins": 5}
    return


def test_coverage_rule_flags_must_be_positive(tmp_path):
    import pytest

    old = sys.argv
    sys.argv = ["run_nsga2.py", "--dry-run", "--runs-dir", str(tmp_path), "--req-bin-counts", "0"]
    try:
        with pytest.raises(SystemExit) as e:
            runpy.run_path(os.path.join(SCRIPTS, "run_nsga2.py"), run_name="__main__")
        assert e.value.code == 2  # argparse error
    finally:
        sys.argv = old
    return


def test_plot_commands_are_printed_at_the_end(tmp_path, capsys):
    runs = str(tmp_path / "runs")
    run_cli("--dry-run", "--pop-size", "4", "--n-gen", "1", "--runs-dir", runs)
    out = capsys.readouterr().out
    (run_id,) = os.listdir(runs)
    assert "[NSGA]: plot the run and its best rig (F1):" in out
    assert f"python scripts/plot_nsga_run.py --run {run_id} --runs-dir {runs}" in out  # outside the project: absolute
    assert "has no" in out and "nbv.h5" in out  # dry run: nothing simulated, no plot_nbv_run command
    return


def test_plot_commands_point_at_the_best_rigs_nbv_h5(tmp_path):
    from moo.run_dir import RunDir

    run_nsga2 = runpy.run_path(os.path.join(SCRIPTS, "run_nsga2.py"))  # module namespace, main not run
    runs = str(tmp_path / "runs")
    run_dir = RunDir("nsga_x", runs_dir=runs)
    for rid, cov in (("rig_low", 0.3), ("rig_best", 0.6)):
        run_dir.record({"rig_id": rid, "status": "ok", "F1": -cov, "coverage_mean": cov})
        os.makedirs(run_dir.eval_dir(rid), exist_ok=True)
        open(os.path.join(run_dir.eval_dir(rid), "nbv.h5"), "w").close()
    run_dir.record({"rig_id": "rig_failed", "status": "failed", "F1": 0.0, "coverage_mean": 0.0})
    nsga, nbv = run_nsga2["plot_commands"](run_dir, runs)
    assert nsga == f"python scripts/plot_nsga_run.py --run nsga_x --runs-dir {runs}"
    assert nbv == f"python scripts/plot_nbv_run.py --eval {os.path.join(runs, 'nsga_x', 'evals', 'rig_best', 'nbv.h5')}"
    return


def test_plot_commands_are_relative_for_the_default_runs_dir():
    from moo.run_dir import RUNS_DIR

    run_nsga2 = runpy.run_path(os.path.join(SCRIPTS, "run_nsga2.py"))

    class FakeRunDir:  # a run under data/runs/, without creating it
        run_id = "nsga_y"

        def rows(self):
            return [{"rig_id": "rig_a", "status": "ok", "F1": "-0.5", "coverage_mean": "0.5"}]

        def eval_dir(self, rig_id):
            return os.path.join(RUNS_DIR, "nsga_y", "evals", rig_id)

    lines = run_nsga2["plot_commands"](FakeRunDir(), RUNS_DIR)
    assert lines[0] == "python scripts/plot_nsga_run.py --run nsga_y"
    nbv_h5 = os.path.join("data", "runs", "nsga_y", "evals", "rig_a", "nbv.h5")
    assert lines[1] == f"(best rig rig_a has no {nbv_h5} to plot)"
    return


def test_s_baseline_setting_is_stored_and_reported(tmp_path):
    import pytest

    runs = str(tmp_path / "runs")
    run_cli("--dry-run", "--pop-size", "4", "--n-gen", "1", "--runs-dir", runs)  # on by default
    (run_id,) = os.listdir(runs)
    assert _run_yaml(runs, run_id)["settings"]["run_S_baseline"] is True
    ok = [r for r in rows(os.path.join(runs, run_id, "index.csv")) if r["status"] == "ok"]
    assert ok and all(0.0 < float(r["baseline_coverage_mean"]) < float(r["coverage_mean"]) for r in ok)
    old = sys.argv
    sys.argv = ["run_nsga2.py", "--resume", run_id, "--n-gen", "2", "--runs-dir", runs, "--no-run-S-baseline"]
    try:
        with pytest.raises(SystemExit, match="run_S_baseline"):
            runpy.run_path(os.path.join(SCRIPTS, "run_nsga2.py"), run_name="__main__")
    finally:
        sys.argv = old

    runs_off = str(tmp_path / "runs_off")
    run_cli("--dry-run", "--pop-size", "4", "--n-gen", "1", "--runs-dir", runs_off, "--no-run-S-baseline")
    (run_off,) = os.listdir(runs_off)
    assert _run_yaml(runs_off, run_off)["settings"]["run_S_baseline"] is False
    assert all(r["baseline_coverage_mean"] == "" for r in rows(os.path.join(runs_off, run_off, "index.csv")))
    run_nsga2 = runpy.run_path(os.path.join(SCRIPTS, "run_nsga2.py"))
    settings = _run_yaml(runs_off, run_off)["settings"]
    assert "--no-run-S-baseline" in run_nsga2["evaluate_rig_args"](settings)
    return


def test_s_baseline_policy_run(tmp_path):
    """--policy s-baseline: stored in run.yaml, the evaluations are of that policy, the S baseline flag is refused,
    and --resume keeps the policy."""
    import pytest

    runs = str(tmp_path / "runs")
    run_cli("--dry-run", "--pop-size", "4", "--n-gen", "1", "--runs-dir", runs, "--policy", "s-baseline")
    (run_id,) = os.listdir(runs)
    settings = _run_yaml(runs, run_id)["settings"]
    assert settings["policy"] == "s_baseline" and settings["run_S_baseline"] is False
    index = rows(os.path.join(runs, run_id, "index.csv"))
    assert any(r["status"] == "ok" for r in index) and all(r["status"] in ("ok", "infeasible") for r in index)
    assert all(r["baseline_bin_fraction_mean"] == "" for r in index)  # no separate baseline: it is the evaluation
    old = sys.argv
    try:
        for argv, match in (
            (["--resume", run_id, "--n-gen", "2", "--policy", "nbv"], "has policy s_baseline"),
            (["--dry-run", "--n-gen", "1", "--policy", "s-baseline", "--run-S-baseline"], "only apply to --policy nbv"),
        ):
            sys.argv = ["run_nsga2.py", *argv, "--runs-dir", runs]
            with pytest.raises(SystemExit, match=match):
                runpy.run_path(os.path.join(SCRIPTS, "run_nsga2.py"), run_name="__main__")
    finally:
        sys.argv = old
    run_cli("--resume", run_id, "--n-gen", "2", "--runs-dir", runs)  # resuming keeps it (no flag needed)
    return


def test_initial_population_is_uniform_unless_seed_rigs_are_given(tmp_path):
    from moo import rig_codec as rc

    space = rc.SearchSpace.from_yaml(os.path.join(SCRIPTS, "moo", "config", "spherical_search_space.yaml"))
    seed_yaml = os.path.join(SCRIPTS, "..", "data", "rigs", "test_rig0.yaml")
    seed_id = rc.rig_id(rc.genome_from_rig_yaml(seed_yaml, space), space)
    for name, extra, seeded in (("plain", [], False), ("seeded", ["--seed-rigs", seed_yaml], True)):
        runs = str(tmp_path / name)
        run_cli("--dry-run", "--pop-size", "4", "--n-gen", "1", "--runs-dir", runs, *extra)
        (run_id,) = os.listdir(runs)
        assert _run_yaml(runs, run_id)["settings"]["seed_rigs"] == ([seed_yaml] if seeded else [])
        gen1 = rows(os.path.join(runs, run_id, "generations", "gen_0001", "population.csv"))
        assert len(gen1) == 4 and (seed_id in [r["rig_id"] for r in gen1]) == seeded  # replaces, not adds
    return


def test_operator_flags_are_stored_used_and_kept_on_resume(tmp_path):
    import pytest
    from moo.callbacks import load_checkpoint
    from moo.run_dir import RunDir

    runs = str(tmp_path / "runs")
    run_cli("--dry-run", "--pop-size", "4", "--n-gen", "1", "--runs-dir", runs,
            "--crossover-prob", "0.8", "--mutation-model-rate", "2")  # fmt: skip
    (run_id,) = os.listdir(runs)
    ops = _run_yaml(runs, run_id)["settings"]["operators"]
    assert ops == {"crossover_prob": 0.8, "crossover_swap_prob": 0.5, "mutation_platform_prob": 0.3,
                   "mutation_model_rate": 2.0}  # fmt: skip
    algorithm = load_checkpoint(RunDir(run_id, runs_dir=runs))
    assert algorithm.mating.crossover.prob.value == 0.8 and algorithm.mating.mutation.model_rate == 2.0
    run_cli("--resume", run_id, "--n-gen", "2", "--runs-dir", runs, "--crossover-prob", "0.8")  # same value: fine
    old = sys.argv
    sys.argv = ["run_nsga2.py", "--resume", run_id, "--n-gen", "3", "--runs-dir", runs, "--crossover-swap-prob", "0.2"]
    try:
        with pytest.raises(SystemExit, match="--crossover-swap-prob.*would change them mid-run"):
            runpy.run_path(os.path.join(SCRIPTS, "run_nsga2.py"), run_name="__main__")
    finally:
        sys.argv = old
    return


def test_a_malformed_seed_rig_stops_the_run_before_it_starts(tmp_path):
    import pytest

    bad = tmp_path / "bad_rig.yaml"
    bad.write_text(yaml.safe_dump({"layout": {"type": "spherical", "radius": 0.2, "colatitude": 20},
                                   "sensors": [{"name": "s0", "model": "no_such_model", "sensor_type": "tof"}]}))  # fmt: skip
    runs = str(tmp_path / "runs")
    old = sys.argv
    sys.argv = ["run_nsga2.py", "--dry-run", "--pop-size", "4", "--n-gen", "1", "--runs-dir", runs,
                "--seed-rigs", str(bad)]  # fmt: skip
    try:
        with pytest.raises(SystemExit, match="(?s)--seed-rigs: rig yaml .*no_such_model"):
            runpy.run_path(os.path.join(SCRIPTS, "run_nsga2.py"), run_name="__main__")
    finally:
        sys.argv = old
    assert not os.path.exists(runs) or not os.listdir(runs)  # no run directory was created
    return
