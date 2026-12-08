# Running the sensor-learning pipeline

Run notes maintained by Claude; personal notes live in `RUN_HPC.md`. Commands assume the project root
(`source/isaaclab-sensor-learning`) and an activated IsaacLab venv (`source ../../venv/bin/activate`), so `python` is
the venv's. The system `python3` lacks h5py / plotly / torch.

## Evaluate one rig (one Isaac Sim process: capture, then NBV)

```bash
python scripts/evaluate_rig.py --rig-yaml-path data/rigs/test_rig0.yaml
```

Runs are headless unless `--visualizer` is given (Isaac Lab 3 has no `--headless`).

| flag | default | meaning |
|---|---|---|
| `--physics-backend` | `newton` | `newton`: Newton physics + Newton Warp renderer; `physx`: PhysX + Isaac RTX (see [Physics backends](#physics-backends)) |
| `--task` | the backend's | override the task, e.g. `Template-Sensor-Learning-Direct-v0` (the original env: plain DiffIK, sRGB UV texture) |
| `--rig-yaml-path` | `data/rigs/test_rig0.yaml` | rig to evaluate |
| `--num-envs` | task config (2) | trees evaluated in parallel |
| `--coverage-target` | `0.5` | stop an env once this fraction of instances is seen; `none` = run to the time budget (NSGA) |
| `--reference-bin-fraction` | `0.05` | records time / path to first reach this bin fraction of the whole tree (reported, not an objective) |
| `--policy` | `nbv` | `nbv`: capture every candidate pose, then next-best-view. `s-baseline`: only the fixed S path, as the evaluation (no capture: `capture.h5` holds just the tree / sensor / scene metadata; the log is `baseline.h5`, its rows `metrics.json` `envs`) |
| `--req-bin-counts` | `1` | hits a (length, theta) bin needs to count as seen: the objectives' bin fraction, and the reported instance coverage |
| `--req-instance-counts` | `5` | seen bins an instance needs to count as seen (reported instance coverage, coverage target; not the objectives) |
| `--run-S-baseline` / `--no-run-S-baseline` | on (`--policy nbv`) | before NBV, run the S baseline path and record it to `baseline.h5` and `metrics.json` `baseline` (see [S baseline](#s-baseline)); refused with `--policy s-baseline` |
| `--max-nbv-time-s` | `180` (TerminationConfig) | NBV sim-time budget |
| `--out-dir` | none | write `capture.h5`, `nbv.h5`, `metrics.json` there instead of `data/capture/`, `data/evaluation/` |
| `--print-coverage` | off | print per-step coverage (bins, instances, extent); slower. (`--verbose` is Isaac Lab's Kit logging flag) |
| `--profile` | off | time each section of the capture and NBV loops; prints `[PROFILE]` tables (syncs CUDA, slightly slower) |
| `--max-capture-poses` | all | debug: capture only the first N grid poses (use ≥ ~200 so candidates exist near the start pose) |
| `--seed` | `0` | seeds trees and poses; keep fixed across rigs |
| `--save-raw` | off | also write the raw camera images to `data/capture_raw/[<run_id>/<rig_id>/]SL-PDC_<datetime_id>_raw.h5` (debugging; input of `check_capture_deltas.py`) |

Every run prints a `[TIMER]` line (setup / capture / NBV / total) that is also saved in the evaluation h5 under
`timing`.

Quick debug run:

```bash
python scripts/evaluate_rig.py --max-capture-poses 200 --max-nbv-time-s 20
```

## Plot a run

```bash
python scripts/plot_nbv_run.py --show                 # newest data/evaluation/*.h5
python scripts/plot_nbv_run.py --eval 20261028_132532 # by datetime id
python scripts/plot_nbv_run.py --eval <out-dir>/nbv.h5  # an --out-dir run (finds capture.h5 next to it)
```

Writes `data/plots/<name>.html`: coverage grid, movement over time, and the 3D EEF path with tree markers. `<name>` is
`SL-PDEVAL_<datetime_id>`, `<run_id>_<rig_id>` for an NSGA evaluation (`data/runs/<run_id>/evals/<rig_id>/nbv.h5`),
or the directory name for another `--out-dir` run. Only runs recorded with the current data format plot (termination
table, scene frames, coverage config).

What the robot saw: every hit bin of one env's tree drawn as its footprint on the tree in 3D (colored by hits), with the tree
mesh and the EEF path, robot base frame. Works on `nbv.h5` and `baseline.h5`:

```bash
python scripts/plot_seen_bins.py --eval data/runs/<run_id>/evals/<rig_id>/nbv.h5 --env 0 --show   # --style points, --min-hits, --no-tree
```

Over time, with a slider (bins appear when first seen, colored by hits so far; the EEF path up to the slider's
time with the EEF coordinate frame; a marker where the coverage goal was met), or one static figure colored by first-seen time. Slider steps are dense early by default (`--spacing quadratic`); keep
`--frames` to tens: each step adds ~0.4 MB and a mesh trace, and a few hundred steps play badly:

```bash
python scripts/plot_seen_bins_timeline.py --eval data/runs/<run_id>/evals/<rig_id>/nbv.h5 --env 0 --show   # --frames 40 --spacing quadratic --frame-ms 200
python scripts/plot_seen_bins_timeline.py --eval data/runs/<run_id>/evals/<rig_id>/nbv.h5 --style first-seen --show
```

NSGA run progress (hypervolume, coverage / time per generation, fronts):

```bash
python scripts/plot_nsga_run.py --run <run_id>   # default: newest data/runs/<run_id>; --show opens both files
python scripts/plot_nsga_run.py --run <run_id> --show-unique   # every plot (each panel) in its own file and window
```

Writes `data/plots/<run_id>.html`, plus `data/plots/<run_id>_<rig_id>_layout.html` with the best rig's (F1) sensor
layout (sites on the spherical cap and each sensor's viewing axis, rebuilt exactly as the simulation builds it), and
prints the `plot_nbv_run.py` command for that rig.

## Tests

```bash
python -m pytest
```

They need no Isaac Sim (Omniverse UI modules are stubbed in `tests/conftest.py`).

## NSGA-II

Two objectives, both minimized (`scripts/moo/objectives.py`; since 2026-11-30), measured on the run's `--policy`
(`nbv`, or `s-baseline`: the fixed S path alone):
- **F1** = −bin fraction: the share of all bins of the whole tree (20 × 36 per part, every part, class-agnostic)
  with ≥ `--req-bin-counts` hits, mean over trees. Classes only steer NBV's choice of the next view, never the
  objectives.
- **F3** = samples per second of the rig.
- F2 is off (it ranked rigs almost exactly as F1 did). Reported, not optimized: `time_objective_mean`, the time to
  first reach a bin fraction of `--reference-bin-fraction` (penalized up to 2 × budget if not reached); instance
  coverage (`coverage_mean`).

`run.yaml` stores `f1`, `f2` (`off`), `f3` and `policy`; `--resume` refuses a run whose objectives or policy differ.

Comparing the planner with the fixed path: run the same search twice, `--policy nbv` and `--policy s-baseline`
(same search space and seed), and compare the fronts. An `s-baseline` evaluation skips capture, so it costs about
setup plus the ~9 s path.

`scripts/run_nsga2.py` is the top-level search. It never imports Isaac Sim: it evaluates each rig with its own
`evaluate_rig.py` subprocess (`--coverage-target none --out-dir data/runs/<run_id>/evals/<rig_id>`), pinned to a GPU
slot.

```bash
python scripts/run_nsga2.py --pop-size 20 --n-gen 30 --num-envs 20
python scripts/run_nsga2.py --resume <run_id> --n-gen 40           # continue / extend a run
python scripts/run_nsga2.py --dry-run --pop-size 8 --n-gen 3 --runs-dir /tmp/runs  # no simulation
```

| flag | default | meaning |
|---|---|---|
| `--pop-size`, `--n-gen` | 20, 30 | population; total generations (on `--resume`: run until this many) |
| `--search-space` | `scripts/moo/config/spherical_search_space.yaml` | radii, colatitudes, allowed models, max sensors |
| `--seed-rigs` | none | rig yamls placed in the initial population (generation 1), each replacing one uniformly sampled rig; e.g. `--seed-rigs data/rigs/test_rig0.yaml`. Each is checked first (`rig_codec.check_rig_yaml`: spherical layout, radius / colatitude numbers within the search space, 1 ... max_total sensors with unique USD-valid names, allowed models, matching sensor_type); a malformed one stops the run before its directory is created |
| `--crossover-prob` | 0.9 | share of parent pairs crossed (the rest are copied, then mutated) |
| `--crossover-swap-prob` | 0.5 | uniform crossover: per-gene chance the children swap their parents' values |
| `--mutation-platform-prob` | 0.3 | per platform gene (radius, colatitude, sensor count): chance of a ±1 step per child |
| `--mutation-model-rate` | 1.0 | expected model resets per child (each used site: rate / n_sensors, capped at 1); 0 disables |
|  |  | the four operator settings are stored in `run.yaml` (`operators`); `--resume` keeps them and refuses different values (runs from before 2026-12-03: the defaults) |
| `--time-budget-s`, `--reference-bin-fraction` | 180, 0.05 | NBV budget per rig (a safety cap for the S path); bin fraction for the reported time |
| `--policy` | `nbv` | `nbv` or `s-baseline` (see above), passed to every `evaluate_rig.py`. Stored in `run.yaml`; `--resume` keeps it and refuses a different one |
| `--req-bin-counts`, `--req-instance-counts` | 1, 5 | coverage rule (see above), passed to every `evaluate_rig.py`. Stored in `run.yaml`; `--resume` keeps the run's rule and refuses different values |
| `--run-S-baseline` / `--no-run-S-baseline` | on (`--policy nbv`) | the S baseline in every evaluation; its results go to the index (`baseline_*` columns), not the objectives. Stored in `run.yaml`; `--resume` keeps the run's setting and refuses a different one |
| `--num-envs`, `--max-capture-poses` | task default, all | passed to `evaluate_rig.py` |
| `--physics-backend` | `newton` | passed to `evaluate_rig.py`. Stored in `run.yaml`; `--resume` keeps the run's backend (runs from before the flag: `physx`; 2026-11-05 runs stored it as `backend`) |
| `--gpus`, `--slots-per-gpu` | `0`, 1 | concurrent simulations (one subprocess per slot) |
| `--timeout-s` | none | wall-clock limit per rig (counted as failed) |
| `--seed` | 0 | GA seed |
| `--tag`, `--runs-dir` | none, `data/runs` | run id suffix; where runs are written |
| `--resume RUN_ID` | | continue from `checkpoint.pkl` (settings come from `run.yaml`) |
| `--dry-run` | off | synthetic results instead of simulating (checks the pipeline in seconds) |
| `--no-progress` | off | disable the per-generation progress bar |
| `--max-consecutive-failures` | 5 | stop after this many simulations fail in a row (fix, then `--resume`) |

At the end, the run prints the `plot_nsga_run.py` and `plot_nbv_run.py` commands for the run and its best rig
(highest bin fraction, F1), ready to copy.

Progress: each generation shows a bar that also advances within each rig. Each running evaluation's
`evals/<rig_id>/progress.json` reports capture pose i/N, then NBV time t/budget. After every generation a summary
line gives:
- rigs evaluated, feasible, and on the Pareto front;
- **HV**: hypervolume, the fraction of the objective box (F1 × F3; ideal = every bin seen, 0 samples/s; worst =
  none seen, the most samples/s any rig in the search space can produce) dominated by the feasible
  front. Higher is better, and it rises as the front improves;
- the best rig (F1) and its eval directory. Plot it with
  `plot_nbv_run.py --eval data/runs/<run_id>/evals/<rig_id>/nbv.h5`.

Run directory `data/runs/<run_id>/`:

- `run.yaml`: settings, git hash, search space, catalog snapshot.
- `index.csv`: one row per evaluated rig; this is the cache, so finished rigs are reused after an interruption.
- `progress.csv`: per generation: hypervolume, front size, best coverage.
- `generations/gen_XXXX/population.csv`: the population, with Pareto flags.
- `pareto.csv`: the final feasible front.
- `checkpoint.pkl`: the pymoo state, written after every generation.
- `rigs/<rig_id>.yaml`: the decoded rigs.
- `evals/<rig_id>/`: `capture.h5`, `nbv.h5`, `metrics.json`, `sim.log`. Plot one with
  `plot_nbv_run.py --eval data/runs/<run_id>/evals/<rig_id>/nbv.h5`.

Objectives (minimized):
1. −coverage: fraction of instances seen, mean over envs. An instance is seen once ≥ 5 of its 720 (length, theta)
   bins have ≥ 1 hit each (`--req-instance-counts` 5, `--req-bin-counts` 1 by default; since 2026-11-19, before:
   ≥ 5 hits in total, which let pixels piled into one spot count).
2. Time to the reference coverage. An env that never reaches it gets T·(1 + shortfall/c_ref).
3. Samples per second: the sum over the rig's sensors of width × height × `data_rate_hz` from the sensor catalog
   (VL53L8CX: 8 × 8 × 15 = 960). A proxy for the data the rig produces; every sample counts alike across sensor
   types. Before 2026-11-19 this was sensor cost (USD), still reported as the index's `cost` column. Stored in
   `run.yaml` (`settings.f3`); `--resume` refuses runs with the former F3.

The rule is stored in `run.yaml` (`settings.coverage_rule`) and in every `metrics.json` (`config.coverage_rule`); a
mismatch fails the evaluation, and `--resume` refuses runs made under the former rule. `metrics.json` also reports,
per env and class: `coverage_hits` (the former rule; `coverage_total_hits` for the total), `coverage_by_bin_hits`
(the same detection with bins needing ≥ 1 vs ≥ 5 hits) and `bin_fraction` (mean fraction of an instance's bins with
≥ 1 vs ≥ 5 hits).

How much each candidate objective adds beyond coverage (rank correlation with F1, F3 and sensor count; flags
candidates with |rho| >= 0.95 against F1 as redundant):

```bash
python scripts/check_objective_correlations.py --run <run_id>   # default: newest data/runs/<run_id>
```

Rigs whose Lloyd sites are closer than the sensors' footprints are infeasible and never simulated. A failed
simulation (crash, CUDA OOM, timeout) is infeasible too, and is logged in `index.csv` and `evals/<rig_id>/sim.log`.

## Capture files

The capture file holds metadata and the capture-time pose deltas (`deltas/env_<i>`: one row per pose, sensor and
bin, with `pose_offsets`); NBV scores from those and needs no images. With `--save-raw` the raw images go to a
separate, self-contained dump (the capture's `raw_data_path` attr points to it). Check that a capture's deltas
match its raw images:

```bash
python scripts/check_capture_deltas.py <capture.h5>
```

## S baseline

A fixed raster path every rig follows, run before NBV in the same process (`scripts/utils/s_baseline.py`):

- 3 rows from the top down (1.84, 1.40, 0.96 m high; 1.06 / 1.03 m out toward the tree), each swept along the slider
  (x -0.4 ... 0.4 m), alternating direction: start top-left (left = -x), right, down, left, down, right, end
  bottom-right. The end-effector is straight on (pointing at the tree) throughout.
- The top → middle row change at +x (0.44 m, where the arm reaches past the slider's limit) is split in two ~0.22 m
  steps (`S_SPLIT_ROW_CHANGES`); its midpoint is off the capture grid, so it has no stuck fallback. The middle →
  bottom change at −x is one 0.44 m move.
- Waypoints are capture-grid poses (every 0.2 m along a row: 15 in all), so each has a captured joint solution for
  the stuck fallback. The same waypoints, start and order for every rig and env.
- The approach from the default pose to the first waypoint is not recorded. Each env stops after its last waypoint
  (`PATH_COMPLETE`); the NBV time budget stays as a safety cap.
- Measured as NBV: same bin fraction, reference time, coverage rule and termination table, in `baseline.h5` (same format
  as `nbv.h5`, so `plot_nbv_run.py --eval <dir>/baseline.h5` plots it) and `metrics.json` `baseline`.
- Then bin counts, motion state, env (sensor timers) and robot (pose and joint targets) are reset, and NBV runs as
  without the baseline: the same NBV goals with or without it.
- Cost: ~8.8 s of sim, ~15-25 s wall per evaluation.

## Physics backends

`evaluate_rig.py --physics-backend {newton,physx}` (default `newton`) picks the task. Code lives in
`source/.../tasks/direct/isaaclab_sensor_learning/`:

- `nbv_motion.py`: the NBV motion model both backends use (`NBVMotionMixin`): velocity-limited and limit-clamped
  joint targets; limit-aware DiffIK; a joint-space fallback to the goal's captured joints when a goal stalls (1 s) or
  is not reached in 5 s, handing back to DiffIK near the end. `SL_FALLBACK_LOG=<path.json>` writes per-fallback
  diagnostics.
- `newton/` (`Template-Sensor-Learning-Newton-Direct-v0`): Newton physics with MuJoCo-Warp; the trees are shared static
  geometry (`/World/static/envs/env_<i>/tree`), so all per-env worlds are identical (a MuJoCo-Warp requirement). The
  robot (`newton/robot_cfg.py`): real UR10e torque ratings, slider 600 N / 0.4 m/s, per-joint gains, MuJoCo actuator
  gravity compensation, hard joint limits. A runtime patch of Newton's USD importer (`newton/import_patch.py`,
  Newton 1.6.1 only) halves setup time.
- `physx/` (`Template-Sensor-Learning-PhysX-Direct-v0`): PhysX + Isaac RTX, the user's PhysX robot gains
  (`articulations/ag_robot.py`), UV texture read as raw data (RTX would otherwise linearize it as sRGB). RTX bins are
  still inaccurate against ray-cast ground truth, so prefer Newton for data.
- `sensor_learning_env.py` (`Template-Sensor-Learning-Direct-v0`): the original env, kept for the other scripts.

Backend tools: `scripts/newton/` (smoke test, renderer feasibility / ground truth, PD tuning with
`--physics-backend`), `scripts/physx/` (RTX reference capture, RTX camera benchmark).

### One plot per window (`--show-unique`)

`plot_nbv_run.py` and `plot_nsga_run.py` take `--show-unique`: besides the usual report, every plot is written to its
own HTML file in `<out>_panels/` and opened in its own browser window. The panels of a grouped figure (the coverage
grid, movement, search progress, trade-offs) become separate figures with their own traces, axes, title and
stop-time lines; single figures (EEF path, sensor layout) are written as they are. Useful for saving figures one at
a time (Plotly's camera button saves a PNG of a window).
