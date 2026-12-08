# Handoff: sensor-rig NSGA-II (written 2026-12-04, moving to a machine with more VRAM)

Read in this order: this file, then `.claude/changelog.md` (newest first; the authoritative record of every
decision and its reason), then `scripts/RUNNING.md` (every command and flag), then `.claude/plan.md` (the original
plan; its goal table and early phases are **out of date**: the objectives below replace them).

## 1. What the project does

Optimizes sensor rigs for a UR10e on a linear slider (end-effector mount = a spherical cap) that scans lpy apple
trees, in Isaac Lab 3 (Newton backend by default). NSGA-II (`scripts/run_nsga2.py`, pymoo) proposes rigs; each rig is
evaluated by its own `scripts/evaluate_rig.py` subprocess on several trees (envs):

1. **Capture** (policy `nbv` only): teleport through 4200 precomputed poses (`data/joint_states/joint_states.h5`),
   render every sensor, store per-pose bin hits ("deltas") in `capture.h5`.
2. **S baseline** (optional with `nbv`; *is* the evaluation with `--policy s-baseline`): a fixed raster path.
3. **NBV**: greedy next-best-view for 180 s sim time, scoring candidate poses from the captured deltas, binning
   live observations along the motion.
4. **Metrics** -> `metrics.json` -> objectives (`scripts/moo/objectives.py`).

Coverage is measured in **bins**: each tree part (instance; class trunk / branch / spur from its prim name) has
20 length × 36 theta bins, decoded from the UV texture colour.

## 2. Current definitions (as of 2026-12-04)

- **Objectives (2, minimized)**: **F1 = −bin fraction of the whole tree** (bins with ≥ m hits / all bins, every
  part, class-agnostic; m = `--req-bin-counts`, default 1), **F3 = samples/s** (Σ width × height × rate). **F2 is
  off**; the time to a bin fraction of `--reference-bin-fraction` (0.05) is still computed and *reported*
  (`time_objective_mean`). Instance coverage (≥ `--req-instance-counts` = 5 seen bins) is reported, not optimized.
  run.yaml stores `f1: bin_fraction, f2: off, f3: samples_per_s`; `--resume` refuses other definitions.
- **Classes never enter the NSGA side.** They only weight NBV's gain (`GainConfig.branch_gains`: spur 10, branch 5,
  trunk 1). See the user rule below.
- **Policy**: `--policy nbv` (default) or `s-baseline` (the S path alone, no capture, ~40 s per rig). Stored in
  run.yaml and metrics.json; checked.
- **S path** (`scripts/utils/s_baseline.py`): top-down from the top-left (left = −x): top row L→R, down at +x,
  middle R→L, down at −x, bottom L→R. 15 grid waypoints + 1 off-grid midpoint splitting the right-side row change
  (`S_SPLIT_ROW_CHANGES = {0: 2}`); end-effector straight on.
- **Genome**: `[radius_idx, colat_idx, n_sensors, model_0 … model_19]`; model_i = model on Lloyd site i (site 0 = the
  pole, then spiral outward). Search space `scripts/moo/config/spherical_search_space.yaml`: 9 radii (0.10–0.50 m),
  9 colatitudes (10–90°), 1–20 sensors, models vl53l8cx, as-dt1, helios2-narrow, d435i.
- **Feasibility**: two sensors overlap if their circumscribed footprint circles (diameter = face diagonal) overlap at
  their Lloyd sites → infeasible, not simulated (graded violation `G_spacing`). The user is fine with circles.
  Failed simulations get `G_failed = 1` (worse than any spacing violation).
- **Operators** (`scripts/moo/operators.py`, flags in run_nsga2): crossover prob 0.9, uniform swap 0.5; mutation:
  ±1 per platform gene with 0.3 (the old ±2 count step is removed), model resets at rate 1.0 per child (each used
  site: rate / n), forced ±1 platform step if the rig did not change. pymoo defaults otherwise (binary tournament
  `comp_by_dom_and_crowding`, RankAndCrowding survival, mutation applied to every child).
- **Initial population**: uniform random; `--seed-rigs` (none by default) replaces sampled rows, each checked by
  `rig_codec.check_rig_yaml` before the run directory is created.

## 3. Moving to the new machine

- **Repo**: `git@github.com:lukestroh/isaaclab-sensor-learning.git`, branch `nbv-refactor`, pushed and clean at
  `8a81ebc`. It lives at `IsaacLab/source/isaaclab-sensor-learning` (not tracked by the IsaacLab repo). The package
  is installed editable: `pip install -e source/isaaclab_sensor_learning` from the repo root.
- **Environment on the old machine**: Isaac Lab 3.0.0 (EA), isaacsim 6.1.0, newton 1.5.2, warp-lang 1.16.0,
  torch 2.11.0+cu128, pymoo 0.6.2, plotly 7.1.0, numpy 2.5.4, Python 3.12 venv at `IsaacLab/venv`.
  The Newton importer patch lives in this repo (`tasks/.../newton/import_patch.py`); Isaac Lab itself is unmodified
  for this project.
- **`data/` is git-ignored: copy by hand**: `data/joint_states/joint_states.h5` (required: the capture poses and the
  S path's joint hints) and `data/rigs/*.yaml` (test rigs). `data/runs/` (20 GB) and `data/plots/` only if old runs
  are wanted; the user considers old runs development data.
- **Also git-ignored, copy by hand (found on the 2026-12-04 move)**: the robot USD
  `source/.../usd/ag_robot__ur10e/ag_robot__ur10e/ag_robot__ur10e.usda` and its `payloads/*.usda` (`*.usda` is
  ignored; only `payloads/geometries.usd` is tracked; the tracked `usd/ag_robot__ur10e.zip` is an older export whose
  `geometries.usd` differs, so don't unpack it as a substitute), and 196 of the 200 tree USDs (only
  `lpy_envy_0000{0,1}{,_uv}.usda` are tracked).
- **Trees**: the USDs are tracked (`trees/models/lpy_envy_*.usda`, texture `trees/textures/mesh_uv.png`). Their
  generator `/home/luke/lpy_treesim`, branch `luke/seam-change`, has **uncommitted** UV-seam work
  (`lpy_scene_to_mesh.py`, `tree_to_usd.py`, `tests/test_uv_seam.py`): commit/push it before switching if trees will
  be regenerated there.
- **Claude's per-user memory does not move** (it is under `~/.claude/projects/...`); the rules it held are in
  section 5.

## 4. First things to run on the new machine

```bash
cd IsaacLab/source/isaaclab-sensor-learning
python -m pytest tests -q                                  # 229 pass on the old machine (~15 s, no Isaac Sim)
python scripts/run_nsga2.py --dry-run --pop-size 4 --n-gen 2 --runs-dir /tmp/runs        # pipeline, no sim
python scripts/evaluate_rig.py --policy s-baseline --rig-yaml-path data/rigs/test_rig0.yaml --out-dir /tmp/s_test
python scripts/evaluate_rig.py --rig-yaml-path data/rigs/test_rig_mixed.yaml --out-dir /tmp/nbv_test   # high-res
python scripts/run_nsga2.py --policy s-baseline --pop-size 4 --n-gen 1 --num-envs 2      # S-policy NSGA smoke test
```

The mixed rig (helios2 + as-dt1 + vl53) is the memory test: watch `nvidia-smi` during the step right after capture
(see 6.1). Then the planned science: the same search (space, seed) with `--policy nbv` and `--policy s-baseline`,
comparing fronts; later compare both at the same sim time (~9 s).

## 5. Standing rules from the user (keep these)

- CLI flags use hyphens (`--like-this`).
- Never edit `scripts/RUN_HPC.md` (the user's notes); Claude's run notes go in `scripts/RUNNING.md`.
- Every code change gets a `.claude/changelog.md` entry (newest first, with the reason).
- No silent failures: never swallow errors unless the specific case is understood; failed runs exit nonzero
  (`simulation_app.close(exit_code=1)`). The user declined silencing the harmless torch sparse-invariant warning.
- Functions returning nothing end with a bare `return` (the user's files only, not Isaac Lab's).
- The user's venv is active: give `python scripts/...` commands, not `../../venv/bin/python` (Claude's own Bash
  calls may use the venv path).
- **Never run plot scripts or export PNGs**; give the command, the user runs it. Test plotting code with temp dirs.
- **NSGA objectives are whole-tree, class-agnostic**; class preferences belong to NBV's gain only. (A spur-only F1 was
  made and had to be undone.)
- The user is in development mode: don't re-rank or analyse old runs unless asked. Report-only when asked; discuss
  before implementing when the user says so; don't modify code while a run is going.
- Keep `nbv/nbv_old.py`.

## 6. Open items

1. **Out of memory with high-resolution sensors** (the reason for the move). In `nsga_20261130_160730` all 9
   failures were CUDA OOM on the 8 GB laptop GPU, every one in `NBVEvaluator._load_pose_deltas` right after capture:
   640×480 sensors (helios2-narrow, d435i) make 135–295 M capture delta rows (5 envs) vs 64 M for the one high-res rig
   that fit; the load converts to int64 and sorts, peaking at several × 16 B/row. More VRAM may be enough. Proposed,
   not done: a leaner delta table (smaller dtypes, chunked build, CPU-resident with GPU scoring), and treating
   resource failures as "not evaluable" rather than penalizing them as designs (they currently steer the search away
   from the best region: the one high-res rig reached bin fraction 0.338 vs 0.023 for 8× vl53).
2. **Live binning of 640×480 sensors is slow**: ~14× slower than real time (1652 s wall for 119 s NBV).
3. **Failure classification** (out of memory / timeout / setup bug) in the index and progress output: agreed in
   principle, not implemented.
4. **A second objective** to replace F2, if a useful one appears (`scripts/check_objective_correlations.py --run`).
   The hit threshold m is also open (all m ranked rigs identically on the last as-dt1 run; m = 1 separated best).
5. **Initial sampling** produces many infeasible rigs (uniform counts on small caps); discussed (feasibility-aware
   sampling or resampling to ≥ k feasible), no decision.
6. **Model genes are positional** (site i moves when the count changes); hidden genes (beyond n_sensors) never
   mutate. Known, documented, not changed.
7. **Deferred by the user**: neighbouring sensors blocking each other's field of view (later software version);
   splitting the left-side S row change (only the right one is split).
8. **Cameras render square pixels**: Isaac Lab spawns every pinhole camera with f = (fx + fy) / 2 (measured
   2026-12-07, see changelog). as-dt1 is set to 30° × 30° to stay exact; helios2-narrow (31° × 24°) renders
   31.3° × 23.75°; d435i (75° × 62°, 640×480 VGA datasheet FOV since 2026-12-07) renders 76.2° × 60.9°.

## 7. Gotchas

- Newton NBV is not bit-for-bit reproducible across runs (GPU nondeterminism); capture is deterministic.
- Sensor prim names come from `<model>_s<site>` with non-identifier characters replaced (`as_dt1_s01`);
  `generate_rig` rejects invalid USD names.
- A `--policy s-baseline` capture has zero poses (plain empty datasets, `pose_offsets = [0]`).
- pymoo numbers the initial population generation 1 (`gen_0001`).
- Plot scripts: `plot_nsga_run.py`, `plot_nbv_run.py` (both with `--show-unique`), `plot_seen_bins.py`,
  `plot_seen_bins_timeline.py`; outputs go to `data/plots/` by default.
- `.claude/launch.json` serves `data/plots` on port 8765 for the browser preview.
