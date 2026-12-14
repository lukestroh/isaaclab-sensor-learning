# Changelog

Code changes made while working through `.claude/plan.md`. Newest first.

## 2026-12-14: "Bins seen" row in the NBV coverage plot

- Why: the coverage grid showed "instances seen" (an instance counts once >= 5 of its bins have >= 1 hit, the
  `coverage` number) and then length / theta extent, but not the share of bins seen. 0.87 instances seen next to a
  0.21 bin fraction (rig_849add96e4's S baseline) read as "87% of the tree seen".
- `nbv_run_plots.coverage_over_time`: new metric `bins_seen`, `coverage_metrics.bin_fraction` (the F1 measure: per
  class, mean over its instances of the fraction of each one's 20 x 36 bins with >= k hits), at k =
  `bin_fraction_ks(cfg)` = the run's `bin_min_hits` plus `report_bin_min_hits` (1, 5). `coverage_figure`: it is row
  2, under "instances seen" (whole instances, then their bins, then extent); title notes the different denominator.
- Tests (`tests/test_nbv_run_plots.py`): bins-seen values replayed over time (spur 1/720 -> 5/720 bins; none at
  >= 5 hits; total = mean over instances), row order, one panel per class for the new row, panel counts 4 -> 5 rows.
- Checked (scratch script, no project code): the counted bins of rig_849add96e4's baseline against the tree meshes.
  No UV-seam artifact (no impossible cells in theta bins 0 / 35; max face u span 0.125). 1.5-1.9% of seen
  (instance, theta) cells face away from every capture sensor position (~0.004% of hits, median 1 hit, clustered in
  theta bins 14-21; cause not established); removing them: bin fraction 0.2147 -> 0.2142, instances seen unchanged.
  ~8% of seen cells are > 45 deg from every sensor position because `valid_pixel_mask` measures incidence against
  the optical axis, not each pixel's ray (as its docstring states). Both reported, not changed.

## 2026-12-07: d435i depth FOV for 640 x 480 (75 x 62 deg); how Isaac Lab renders non-square intrinsics

- `config/sensors/tof/d435i.yaml`: `hfov: 87, vfov: 58` -> `hfov: 75, vfov: 62`. The yaml paired the HD (16:9,
  1280 x 720) depth FOV with the 640 x 480 (4:3) resolution, i.e. a 22% non-square pixel no real D435i has. Intel's
  D400-Series datasheet (337029-017, Sept 2023, depth SKU table, D430 column) gives the VGA (4:3) depth FOV as
  H 75 / V 62 / D 89 deg at 2 m (+/- 3 deg unit to unit). Resolution stays 640 x 480 (the user's choice).
- What renders (measured): Isaac Lab spawns every pinhole camera with square pixels at f = (fx + fy) / 2
  (`isaaclab.utils.sensors.convert_camera_intrinsics_to_usd`, unchanged since Isaac Lab `871e26aaa`, 2025-05), and
  the renderer gets that matrix. The 5-env heavy-rig test recorded (capture.h5 `sensors/<name>/intrinsic_matrix`)
  d435i fx = fy = 385.09 = (337.21 + 432.97) / 2 -> 79.45 x 63.86 deg with the old yaml; helios2-narrow 1141.50 =
  (1153.88 + 1129.11) / 2 -> 31.32 x 23.75 deg (yaml 31 x 24); as-dt1 30 x 30 and vl53l8cx 48.5 x 48.5 exact.
  With the new yaml d435i renders 76.2 x 60.9 deg (f = 408.2). d435i results from earlier runs are not comparable.
- Corrections: the 2026-11-22 entry ("the Newton Warp renderer builds rays from f_y only", helios2-narrow
  31.7 x 24) and the 2026-12-04 note below (non-square pixels may now render exactly; FOV taken from the horizontal
  aperture) were wrong: the averaging happens at spawn, before any renderer, on both machines, so the Isaac Lab /
  Newton upgrade did not change any sensor's rendered FOV.

## 2026-12-04: Newton import patch updated for Newton 1.6.1 (new machine)

- New machine (RTX 4090, 24 GB): Isaac Sim 6.2.0, Newton 1.6.1, warp-lang 1.17.0, torch 2.11.0+cu130. The first NSGA
  attempts there (`nsga_20261204_162118`, `_162209`) failed every rig at `import_patch.apply()`'s version guard
  (written against 1.5.2).
- Checked Newton 1.6.1's importer against the four things the patch works around; none is fixed upstream:
  1. each mesh is still read twice (`_get_mesh_cached(prim)` for the physics mesh, then `load_uvs=True`; the cache
     still does not serve a UV request from a plain read);
  2. the plain read still computes inertia (`get_mesh` default `compute_inertia=True`); the builder still skips
     shape inertia for static shapes (`... and body >= 0`), and the trees' visual shapes have density 0;
  3. material properties are now cached, but per prim path, so still one resolution per tree part;
  4. faceVarying UVs still give every triangle corner its own vertex.
- What changed: the importer now calls `usd.get_mesh(prim, load_uvs=..., load_normals=...,
  load_visual_materials=False)` (it applies the material itself). The wrapper only intercepted calls with load_uvs /
  load_normals, so it would have passed every call through and done nothing. `_get_mesh` now intercepts exactly the
  importer's call (`IMPORTER_GET_MESH_KWARGS`, and only with `load_visual_materials=False`: a call that wants the
  material passes through, as the cached mesh carries none) and reads with `load_visual_materials=False`.
  `merge_identical_corners` also carries `Mesh`'s new `opacity` and `texture_transform`. The guard checks the
  `load_visual_materials` parameter; `TESTED_NEWTON_VERSION = "1.6.1"`.
- Check (scratch script, Newton's real `add_usd` on 2 real trees under `/World/static/`, unpatched vs patched): all
  4,755 shapes have bitwise-identical triangle corners (positions, UVs) and material fields; one mesh read and one
  cache hit per part, one material resolution per tree; render vertices 515,856 -> 139,518; `add_usd` 7.9 -> 2.9 s.
- Tests: the importer's 1.6.1 call pattern is intercepted; a call asking for the material passes through.
- Noted, not acted on: Isaac Lab's Newton Warp renderer (`newton_warp_renderer._update_camera_rays`) now builds rays
  from the full intrinsic matrix (fx, fy, cx, cy), so non-square pixels may now render exactly (open item 8).
  (Wrong, see 2026-12-07: cameras are spawned with fx = fy = their average, so the matrix is always square.)

## 2026-12-04: `--show-unique` for the plot scripts; wrapped vertical titles

- `plot_nbv_run.py` / `plot_nsga_run.py --show-unique`: every plot written to `<out>_panels/<figure>_<panel>.html` and
  opened in its own browser window, besides the usual report. `nbv_run_plots.panel_figures` splits a make_subplots
  figure into standalone figures (the panel's traces re-anchored to x / y, axis settings without grid links and with
  tick labels, its shapes, one legend entry per series), titled from `set_panel_titles` (stored in `layout.meta`);
  `write_panels`, `open_in_browser` (`new=1`).
- Vertical titles wrapped at 24 characters (`wrap_title`): the coverage grid's row titles (e.g. "instances seen
  (>= k bins with >= 1 hit)", ~270 px on a ~210 px row) ran into the next row's; the progress and trade-off y-axis
  titles were near their panel height. Wider column spacing (0.09 -> 0.12) and a right margin for the two-line
  titles. Split panels show the title on one line.
- Tests: wrapping, the coverage grid and progress / trade-off split (traces, titles, axes, stop lines, legend),
  `--show-unique` writes and opens every plot in both scripts.

## 2026-12-03: Operator settings on the command line; seed rig yaml check

- `run_nsga2.py --crossover-prob` (0.9), `--crossover-swap-prob` (0.5), `--mutation-platform-prob` (0.3),
  `--mutation-model-rate` (1.0: expected model resets per child; each used site resets with rate / n, capped at 1).
  Defaults in `operators.DEFAULT_OPERATORS`; validated by `operator_settings`; stored in run.yaml settings
  `operators`, printed at start. `--resume` takes them from run.yaml (older runs: the defaults), applies them to the
  checkpointed operators (`apply_operator_settings`) and refuses flags with other values. `RigCrossover(swap_prob)`,
  `RigMutation(model_rate)` replace the hard-coded 0.5 and 1 / n.
- `rig_codec.check_rig_yaml(path, space, catalog)`: a seed rig yaml must be a mapping with a spherical `layout`
  (numeric radius / colatitude within the search space's range; between grid points still snaps) and a `sensors`
  list (min_total ... max_total entries with unique USD-valid `name`, allowed `model`, `sensor_type` matching the
  catalog). Raises one ValueError listing every problem; missing file / invalid YAML too. `run_nsga2.py` checks
  every `--seed-rigs` file before creating the run directory and exits with the message.
- Tests: operators with swap 0 / 1, model rate 0 / large, settings validation and apply; CLI flags stored, reach
  the checkpoint, resume guard; seed yaml accepted / each malformation rejected / all problems listed; a bad seed
  stops the run before its directory exists.

## 2026-12-03: No seed rig by default

- `run_nsga2.py --seed-rigs` defaults to none (was `data/rigs/test_rig0.yaml`): the initial population (generation 1,
  pymoo's numbering) is fully uniform random unless seed rigs are given. Seeds still replace sampled rows one for one,
  keeping the population size. RigSampling docstring and RUNNING.md updated.
- Test: run.yaml stores the (empty) list; a seeded run has the seed in gen_0001 with the population size unchanged.

## 2026-12-03: Mutation: +-1 steps only

- `RigMutation`: the sensor count no longer steps +-2 (was: with probability 0.2 once a count step was drawn, i.e. 6%
  of mutations). A heuristic from the first NSGA commit, never tested; with 9 radii / 9 colatitudes / 20 counts the
  ranges are comparable, a count step already re-lays out every site, and it added only ~20% expected count movement.
  `prob_big_count_step` removed. Every platform gene now steps +-1 with `prob_platform` (0.3). Checkpoints from
  before still load (the stored attribute is ignored); a resumed run mutates with +-1 from then on.
- Test: platform genes move by at most 1.

## 2026-11-30: S path: the right-side row change in two steps

- After the flip, the top -> middle change at +x still arced 12 cm off the line (path 0.54 m for 0.44 m; the slider is
  at its limit on the right, so the arm does the reaching), the left change 4 cm. `s_baseline.s_path` inserts
  straight-line steps into the row changes in `S_SPLIT_ROW_CHANGES` (`{0: 2}`: the right change, one midpoint,
  ~0.22 m steps like the in-row ones). Inserted goals are off the capture grid (grid id -1): `run_s_baseline` gives
  them no joint hint (no stuck fallback). The baseline block / `s_path` in metrics.json add `waypoints` and
  `split_row_changes`; `waypoint_pose_ids` has -1 for inserted goals. 16 goals instead of 15.
- Test: the midpoint is halfway and straight on, the grid goals are unchanged, the left change is not split.

## 2026-11-30: S path flipped: top-down from the top-left corner

- `s_baseline.S_ROWS_YZ` is now in visiting order top to bottom: start top-left (left = -x), right along the top row,
  down at +x, left along the middle row, down at -x, right along the bottom row, end bottom-right. Same 15 waypoints.
  Why: in the first `--policy s-baseline` test the bottom-up path's row changes (0.44 m moves in joint space) arced
  off the straight line: bottom -> middle at +x by 17 cm (path 0.65 m for 0.44 m), middle -> top at -x by 5 cm; the
  in-row 0.2 m steps stayed within 1 cm. The user expects the left side to suit the arm's default pose better. Row
  changes are not split into smaller steps (re-check on the next baseline.h5).
- Tests: the path starts top-left, ends bottom-right, row changes at +x then -x.

## 2026-11-30: Two objectives (F2 off); `--policy nbv|s-baseline`

- Objectives are [F1, F3] (`N_OBJ = 2`): F2 (time to the reference bin fraction) ranked rigs almost as F1 did (the
  F1-vs-time front was linear). The time is still computed and reported (`time_objective_mean`, plots, hover).
  run.yaml settings: `f1 = bin_fraction`, `f2 = off`, `f3 = samples_per_s`; `--resume` refuses other definitions
  (runs from 2026-11-22 had `f2 = time_to_bin_fraction`). metrics.json `config.objectives` is now
  `EVALUATION_DEFINITIONS` = {f1, time}. Index: no `F2` column; `placeholder_objectives(samples_per_s)`; HV over
  (F1, F3) with reference [0, max samples/s], `IDEAL_POINT = (-1, 0)`; pareto.csv `rig_id, bin_fraction,
  samples_per_s, ...`; population.csv `F1, F3`. `SensorRigProblem` no longer takes `time_budget_s`.
- `--policy nbv|s-baseline` (`evaluate_rig.py`, `run_nsga2.py`; stored as `policy` = `nbv` / `s_baseline` in
  run.yaml and metrics.json `config.policy`, checked by `objectives_from_metrics` and on `--resume`). With
  `s-baseline` the S path is the evaluation: no capture (the S path renders live; its waypoints and joint hints are
  rig-independent), no NBV, its rows are metrics.json `envs` (log `baseline.h5`, plus `s_path`), `baseline` is
  None; `--(no-)run-S-baseline` is refused. `evaluate_rig.py --run-S-baseline` now defaults to None (= on for nbv).
- `evaluate_rig.build_metrics(envs, termination_config, timing, n_envs, baseline)`: the policy's rows are built by
  the caller.
- `CaptureDataLogger`: a capture with 0 poses writes plain empty per-pose datasets (HDF5 chunks must be non-empty)
  and `pose_offsets = [0]` at setup; `n_poses` starts as None. `NBVEvaluator` loads such a file (no candidates).
- Plots: time panels / hover read `time_objective_mean`, labelled "reported" for new runs (`time_is_objective`);
  `plot_nsga_run.py` prints the eval logs that exist (nbv.h5 and/or baseline.h5); the timeline reads an S-policy
  run's baseline.h5 goal from `envs`. `check_objective_correlations.py`: candidate `time_obj` replaces `F2`.
- Tests: 2-objective problem, policy check and refusal, s-baseline dry run and resume, zero-pose capture file,
  S-policy timeline goal, evaluate_rig args per policy.

## 2026-11-22: Instance coverage panel in the NSGA progress plot

- `nsga_run_plots.progress_figure`: for runs whose F1 is the bin fraction, instance coverage is back as its own
  panel (every rig per generation with std error bars, best so far, the S baseline of the same rigs); layout
  3 x 2 (hypervolume | F1; instance coverage | time; new rigs across). Runs before 2026-11-22 (F1 = instance
  coverage) keep the 2 x 2 layout. Per-rig panels share one helper (`per_rig_panel`, `_best_so_far`). Test: the
  panel, its values and its S-baseline traces.

## 2026-11-22: F1 / F2 on the whole tree's bin fraction (spur restriction undone)

- The previous entry restricted F1 / F2 to spurs; wrong: NSGA objectives are class-agnostic, classes only steer
  NBV's next view (GainConfig branch_gains, unchanged). F1 = -mean over envs of the bin fraction of the whole tree
  (all instances' bins with >= bin_min_hits hits; the reported "total" bin fraction); F2 = time to
  `--reference-bin-fraction` (default 0.05 kept: on nsga_20261122_005405 32 / 43 rigs reach it, in 18-108 s).
- `NBVEvaluator.tree_bin_fraction(min_hits)` replaces `class_bin_fraction`; `OBJECTIVE_CLASS` removed.
  Definitions `bin_fraction` / `time_to_bin_fraction`; index / summary columns `bin_fraction_mean/std`,
  `baseline_bin_fraction_mean`; pareto.csv `bin_fraction`; progress bar "best bin fraction". Timeline fallback goal
  over all bins (no class lookup). Correlation candidates `bin_frac_1/5` (whole tree) replace `spur_bf_1/5`.
- Tests: `tree_bin_fraction` counts every class alike and equals the reported total; timeline goal over all bins.

## 2026-11-22: F1 / F2 on the spur bin fraction

- Why: with dense sensors instance coverage (>= 5 seen bins per part) saturated near 0.84 (85% of bins never hit),
  and F2 (time to 40% of instances) was reached in ~4 s. A re-rank of nsga_20261122_005405 under the spur bin
  fraction kept the order of the top rigs but separated them (spread / tree-to-tree noise 12.8 at m = 1).
- `objectives.py`: F1 = -mean over envs of `objective_bin_fraction` (spur bins with >= bin_min_hits hits / all
  spur bins); F2 = time to the reference spur bin fraction, same shortfall penalty. `F1_DEFINITION`,
  `F2_DEFINITION`, `OBJECTIVE_DEFINITIONS`, `OBJECTIVE_CLASS = "spur"`, `DEFAULT_REFERENCE_BIN_FRACTION = 0.05`.
  `objectives_from_metrics` rejects metrics.json without matching `config.objectives`. Summary adds
  `spur_bin_fraction_mean/std`, `baseline_spur_bin_fraction_mean`; instance coverage still reported.
- `nbv.py`: `NBVEvaluator.class_bin_fraction(cls, min_hits)`, per env, from the live counts (measurement only; the
  planner's gain is unchanged).
- `evaluate_rig.py`: `--reference-bin-fraction` (0.05) replaces `--reference-coverage`; the NBV and S-baseline
  reference trackers are fed the spur bin fraction each step; env rows add `objective_bin_fraction`, config adds
  `reference_bin_fraction` and `objectives`.
- `run_nsga2.py`: `--reference-bin-fraction` replaces `--reference-coverage`; run.yaml settings store f1 / f2 / f3,
  and `--resume` refuses a run with any other definition; pareto.csv column `spur_bin_fraction`; best rig = best F1.
- Evaluators (subprocess flag, synthetic fields), index columns, progress bar ("best spur bins"), progress.csv
  `best_f1_value` (was `best_coverage`), `plot_nsga_run.py` (F1 axis follows the run: spur bin fraction, or
  instance coverage for older runs; hover shows both), `plot_seen_bins_timeline.py` (goal from metrics.json, either
  definition; without metrics.json computed as a spur bin fraction, `--reference-bin-fraction`),
  `check_objective_correlations.py` (F1 = the run's F1; new candidates instance_cov, spur_bf_1, spur_bf_5).
- Tests: objectives, older-objective rejection, resume guard for f1 / f2, `class_bin_fraction`, timeline goal in
  both formats; fixtures moved to the new metrics.json format.

## 2026-11-22: Layout plot hover and per-model colors

- `spherical_sensor_layout_generator.sensor_layout_figure` (the `_layout.html` from `plot_nsga_run.py`): the cap
  surface no longer takes the hover (`hoverinfo="skip"`), which hid the sensor markers' labels; markers are bigger
  (5) and each model has its own color and legend entry ("as-dt1 (9)"); hover on a marker or its cone: site,
  sensor name, model. Tests updated; new test for a mixed-model layout.

## 2026-11-22: Sensor names safe for USD

- Run `nsga_20261122_001357` stopped after 5 failures in a row, every one a rig with `as-dt1`: sensor names are
  `<model>_s<site>`, and `as-dt1_s01` is not a valid USD prim name ('-'), so the camera spawn got an empty path
  (`Path must be an absolute path: <>`; the logged error was the follow-on teardown failure).
- `RigDesign.sensor_names` replaces characters outside `[A-Za-z0-9_]` with '_' (`as_dt1_s01`,
  `helios2_narrow_s02`); the rig yaml keeps the model name. `generate_rig` checks each sensor name with
  `Sdf.Path.IsValidIdentifier` and raises a ValueError naming it. rig_id depends only on the genome and search
  space, and the rig yaml is rewritten before each evaluation, so `--resume` retries the failed rigs with the new
  names.
- Tests: names for hyphenated models; the project search-space test checks every allowed model instead of pinning
  the list to vl53l8cx.

## 2026-11-22: Sensor yamls with hfov / vfov; catalog check before a run

- `sensor/camera_utils.py`: `get_intrinsic_matrix_from_hvfov` (f_x from hfov and width, f_y from vfov and height)
  and `get_intrinsic_matrix_from_metadata` (exactly one of `dfov` or `hfov` + `vfov` in the data block, else
  ValueError). `generate_rig.py` uses it: it read only `dfov`, so `as-dt1` and `helios2-narrow` (hfov / vfov) raised
  KeyError at rig build.
- `rig_codec.SensorCatalog.check(model)`: cost, samples per second, footprint, intrinsics and z_near / z_far must
  all load; `run_nsga2.py` checks every allowed model before creating the run dir, so a bad yaml fails at start,
  not in the first evaluation. It currently rejects `helios2-narrow`: `cost: 1,745.00` is a YAML string.
- `data/rigs/test_rig_mixed.yaml`: 1 helios2-narrow, 2 as-dt1, 3 vl53l8cx at r = 0.2 m, 40 deg (spacing-feasible),
  for a single-rig smoke test.
- Not changed: the Newton Warp renderer builds rays from f_y only (square pixels), so on Newton a sensor's hfov is
  2 atan(w/h tan(vfov/2)): as-dt1 (24x24, 35.5 x 28.2 deg) renders 28.2 x 28.2; helios2-narrow 31.7 x 24 (yaml 31).
  PhysX / RTX uses both apertures.
- Tests: hfov / vfov intrinsics, the check's accept / reject cases.

## 2026-11-21: EEF coordinate frame on the timeline slider

- The white EEF marker shrank from size 6 to 2 px to match the frame's arrows.

- `plot_seen_bins_timeline.py --style slider`: each step draws the EEF coordinate frame (x red, y green, z blue,
  `EEF_FRAME_AXIS_M` = 0.08 m) at the EEF pose of the step's time, replacing the previous step's frame. It is built
  with `plotly_helpers.plot_3d_coordinate_frame` (6 traces: a line and a cone per axis) from the logged
  quaternion (`pose[..., 3:7]`, x y z w, robot base frame), now loaded as `eef_quat` by `load_timeline`. Test: the
  frame sits at the EEF marker on every step and turns with a 90 deg yaw.

## 2026-11-21: Timeline steps dense early

- `plot_seen_bins_timeline.py`: with `--frames 360` the first seconds did not show while playing. Even steps put
  most of them in the slow tail. Each step also adds ~0.4 MB and a Mesh3d trace (~140 MB, 360 traces), and every
  frame redraws the 3D scene, so frames that take longer than the play interval to render are applied but never
  painted. Labels were rounded to whole seconds (0.5 -> "0", 1.5 -> "2").
  - `--spacing quadratic` (new default; `linear` = the old even steps): t_k = t_end (k/n)^2. With 40 steps over
    180 s: 0.11, 0.45, 1.0 s, ..., 6 steps in the first 5 s, the last ~9 s apart. Play holds each step the same
    time, so the early seconds play slowly.
  - `--frame-ms` (default 200): how long play holds each step.
  - Labels have enough decimals to differ from the previous step (up to 3); frames are named `step<k>`.
  - Tests: step times, unique labels at 0.5 s steps, each step jumps to its own frame, the play duration.

## 2026-11-21: Timeline opens paused

- `nbv_run_plots.write_report` (used by every plot script) exports with `auto_play=False`: Plotly started animated
  figures playing on load, so the timeline slider ran by itself. It now only plays from its play button. Test:
  the page has its frames but no `Plotly.animate(` on load.

## 2026-11-21: Timeline slider starts at t = 0

- `plot_seen_bins_timeline.py`: the slider's first step was one step-length in (4.5 s for 40 steps). A "start" step
  now comes first: t = 0 before the first observation (no bins, the EEF at its first pose, no goal marker); the
  bins seen on the very first sim step (logged at t = 0) appear at the next step. `--frames` counts the steps after
  it. Tests check the start step and the labels.

## 2026-11-21: Seen bins over time (`plot_seen_bins_timeline.py`)

- New `scripts/data_utils/plot/seen_bins_timeline.py` (entry `scripts/plot_seen_bins_timeline.py`), separate from
  the single plot:
  - `--style slider` (default): a time slider (`--frames`, default 40). Plotly meshes have no per-face opacity, so
    bins are grouped by the step in which they are first seen (>= `--min-hits`), one `Mesh3d` per group with its
    geometry sent once; each step shows the groups seen so far (unseen bins are not drawn) and updates their colors
    to the hits so far (shared reversed log coloraxis). The EEF path is drawn up to the step's time with a marker at
    the EEF; a red diamond marks where the coverage goal was met, from that step on. Camera kept while scrubbing
    (`uirevision`); play / pause buttons; opens at the last step.
  - `--style first-seen`: static, each seen bin colored by its first-seen time, the EEF path colored by time on the
    same scale, the goal marker.
  - Coverage goal: metrics.json `time_to_reference_s` (the objectives' value) for NBV or the baseline, else computed
    from the bin log (`first_reach_times`: when each bin reaches min hits; `goal_time`: an instance is seen at its
    k-th bin's time, the goal when the reference fraction of instances is), `--reference-coverage` for such runs.
- rig_1f9c05a539 env 0: replaying the log with that run's (old) rule gives the sim's goal time exactly (52.29 s);
  the new bin rule gives 52.62 s. Last slider step = the file's final bin counts. Pages: first-seen 15 MB; slider
  ~15 MB + ~0.4 MB per step (40 steps ~31 MB, 60 ~39 MB; EEF path at 10 Hz, float32 data). Colors stay float32
  (8-bit colors would be ~4x smaller per step but are untested in the browser).
- Tests: `tests/test_seen_bins_timeline.py` (first-reach times, goal time, goal computed vs from metrics.json, slider
  steps showing only seen bins with the goal marker switching on, final colors, first-seen figure). 180 pass.

## 2026-11-21: Seen-bins plot on a dark gray background

- `plot_seen_bins.py`: dark gray page and 3D scene (`BACKGROUND` #2b2b2b, `SCENE_BACKGROUND` #333333) with light text,
  axes and grid, a mid-gray tree mesh and a light EEF path, so the bright low-hit end of the reversed scale stands out.
  Test checks the backgrounds.

## 2026-11-21: Seen-bins colors reversed

- `plot_seen_bins.py`: the hits colorscale (Viridis) is reversed for both styles, so the fewest hits get the
  brightest color and barely-seen bins stand out; many hits are dark. Test checks `reversescale`.

## 2026-11-21: Seen bins drawn as footprints on the tree (`plot_seen_bins.py --style patches`, default)

- Each hit bin is drawn as its footprint: `bin_patches` locates the 37 x 21 UV grid corners on each part's mesh
  (`locate_uv`: the UV triangle containing the corner, barycentric interpolation), maps each UV cell to its bin by
  decoding the texture at the cell center (`uv_cell_bins`; one-to-one), and pushes each quad 1.5 mm outward
  (`PATCH_OFFSET_M`) so it does not flicker against the tree mesh. One `Mesh3d`, colored per face by hits (log);
  hover from numeric per-vertex data (part id, bins, hits). `--style points` keeps the dots.
- Arrays sent as float32 / int32 (Plotly 7 encodes numpy arrays in base64): page 15.5 MB with the tree, 12.9 MB
  without (points: 10.6 / 7.9 MB).
- rig_1f9c05a539 env 0: all 57,859 hit bins have a footprint; patch centers 1.55 mm (median) from the sampled bin
  centers, i.e. the outward offset; footprints 5.8 mm across (median), up to ~6 cm on the trunk. 5.5 s to load.
- Tests: UV cells one-to-one, `locate_uv`, tube footprints just outside the surface and around their centers, both
  styles in the figure. 174 pass.

## 2026-11-21: 3D plot of the bins the robot saw (`plot_seen_bins.py`)

- New `scripts/data_utils/plot/seen_bins_plots.py` (entry `scripts/plot_seen_bins.py --eval <nbv.h5 | baseline.h5>
  --env k`): one env's final `bin_counts`, each bin with >= `--min-hits` hits (default: the run's `bin_min_hits`)
  drawn as a point on the tree, colored by hits (log), hover = part, length / theta bin, hits; the tree as a faint
  `Mesh3d` and the EEF path; robot base frame (tree placed with the capture's position and frame fix).
- Bin locations: each instance's mesh (from the capture's prim map; refuses a tree that no longer matches) is
  sampled on per-triangle barycentric grids dense enough for ~2 samples per bin width in UV; each sample's texture
  color is decoded with the NBV evaluator's formula (`uv_color_to_bin`, tested against `nbv.BinLayout`), and a bin
  is the mean of its samples. Plotly only (Scatter3d + Mesh3d, WebGL).
- Checks on nsga_20261118_155348 rig_1f9c05a539 env 0: 4 s to load, 57,859 hit bins all located, every bin of the
  tree has a location; 94% of hit bins (99% of those with >= 10 hits) face the robot side of their part vs 50% of
  all bins. Page ~10 MB with the tree (shared vertices), 6.5 MB without.
- Tests: `tests/test_seen_bins_plots.py` (decoding parity, texture convention, bin centers in their bins on a
  synthetic tube, end to end with base-frame placement and the run's min hits, changed tree refused). 171 pass.

## 2026-11-21: Objective correlation check script

- New `scripts/check_objective_correlations.py --run <id>`: for every simulated rig of a run (index.csv +
  metrics.json), F1, F2, F3 and candidate objectives (theta / length extent at k = 1, 5, continuity, per-class
  coverage, worst-tree coverage, path length, S-baseline coverage, sensor models per rig); prints each candidate's
  Spearman rho with F1, F3 and the sensor count and its range, flagging |rho| >= `--redundant` (0.95) against F1.
  F3 is samples/s, or cost for runs before 2026-11-19. Exits 1 with fewer than 3 rigs. Outside Isaac Sim.
- On nsga_20261118_155348 (54 rigs, one sensor type): F2 -0.995, theta / length / continuity / class / worst-tree
  coverage 0.95-0.999 against F1; path length -0.54 over a narrow 99-109 m range. Objectives kept for now; re-check on
  the first multi-sensor run.
- Tests: `tests/test_objective_correlations.py` (values, correlations incl. a reversed candidate, constant / missing
  candidates, cost fallback, CLI flags, too few rigs). 166 pass. `scripts/RUNNING.md`: NSGA section.

## 2026-11-20: S-shaped baseline (`--run-S-baseline`, on by default)

- Path (`scripts/utils/s_baseline.py`): the capture grid is a cylinder shell along the slider (base x: 5 positions
  -0.4 ... 0.4 m; 40 (y, z) pairs), so a straight horizontal row is a line of grid poses. 3 rows bottom-up at (y, z)
  (1.062, 0.960), (1.025, 1.400), (1.062, 1.840) m, swept along x alternately, end-effector straight on (+z along
  +y; a pose that exists at every grid position). Waypoints are grid poses, so each has its captured joint solution
  (stuck fallback); `s_waypoint_pose_ids` raises if the grid lacks a row instead of silently changing the path.
- Waypoints per row, measured (5 envs, same rig): 2 -> deviation from the row line max 58.5 mm, orientation along
  rows max 10.9 deg, 5.35 s; 3 -> 22.5 mm, 6.2 deg, 6.62 s; 5 (every grid x, 0.2 m) -> 11.4 mm, 3.2 deg, 8.77 s;
  no timeouts in any. Chosen: 5. Row changes (0.44 m up) reach 18 deg while the arm reconfigures.
- `evaluate_rig.py`: `--run-S-baseline` / `--no-run-S-baseline` (default on). After capture: approach waypoint 0
  (not recorded; every env must reach it, else an error), run the path with the NBV loop's machinery (live binning,
  coverage rule, `ReferenceCoverageTracker`, `TerminationTracker` with coverage target and plateau off, NBV budget as
  a cap; new `TerminationReason.PATH_COMPLETE`), record to `baseline.h5` and metrics.json `baseline` (same per-env
  fields as NBV via the new `phase_env_rows`). Timing: `baseline_s` separate from `nbv_s`; `[TIMER]` shows it.
- Reset before NBV: `NBVEvaluator.reset_observations()` (bin counts, frame counters);
  `NBVMotionMixin.reset_nbv_motion()` (per-goal state rebuilt as ordinary tensors, so it works whether or not the
  caller is in inference mode; the IK helper is recreated); `env.reset()` (sensor update timers, render cadence);
  `reset_robot_to_default()`.
- Bug found on the way, affecting NBV without the baseline too: the robot's start for NBV teleported to the default
  pose but left the joint targets at the last commanded pose (the last capture pose), and the settling `sim.step()`
  ran without handing targets to the solver, so NBV's first steps were pulled toward it. `reset_robot_to_default`
  now sets the targets to the default and calls `scene.write_data_to_sim()` before the step. NBV results are
  statistically unchanged but no longer bit-identical to earlier runs.
- Check (5 envs, 200 poses, 20 s): NBV alone twice -> identical goals and coverage; NBV after the S vs NBV alone ->
  identical goal sequences in all 5 envs, identical coverage in 4 (env 0: 0.1026 vs 0.1031). Before the fixes the
  two diverged after 2-14 goals.
- NSGA: `run_nsga2.py --run-S-baseline` / `--no-run-S-baseline` (default on), in `run.yaml` settings and every
  `evaluate_rig.py` call; `--resume` refuses a different value. `objectives.baseline_summary` (coverage, the same
  time objective, envs at reference, S duration, incomplete paths) -> index columns `baseline_*`; dry-run evaluator
  makes a synthetic baseline. `plot_nsga_run.py`: the coverage panel shows each rig's S coverage and the best S so
  far; the best rig's `baseline.h5` plot command is printed (also by `run_nsga2.py`). `plot_nbv_run.report_name`:
  `<run_id>_<rig_id>_baseline` for `baseline.h5`. `moo/progress.py`: a "baseline" phase.
- Real NSGA run (2 rigs, 2 trees): both S paths complete in 8.774 s, index filled (8 sensors: NBV 0.128 vs S 0.042).
- Tests: new `tests/test_s_baseline.py` (path order, rows, waypoint counts, refusals, the real grid, both resets,
  summary, report name, progress); NSGA setting stored / passed / refused on resume / off; plot S traces. 163 pass.

## 2026-11-20: run_nsga2.py prints the plot commands at the end

- `run_nsga2.plot_commands`: after the Pareto front is written, prints `python scripts/plot_nsga_run.py --run <id>`
  (plus `--runs-dir` when not the default) and `python scripts/plot_nbv_run.py --eval <best rig>/nbv.h5` for the
  best-coverage rig (highest `coverage_mean` among simulated rigs, as `plot_nsga_run.py` picks it). Paths relative to
  the project root when the run is under it, else absolute; a rig without an `nbv.h5` (e.g. `--dry-run`) gets a note
  instead of a command that would fail.
- `RunDir.rows()`: the index rows (failed simulations excluded).
- Tests: printed at the end of a dry run; best rig chosen over a lower one and a failed one; relative paths for the
  default runs dir; no-nbv.h5 note. 149 pass. `scripts/RUNNING.md`: NSGA section.

## 2026-11-20: `--req-bin-counts` / `--req-instance-counts` (coverage rule on the command line)

- `evaluate_rig.py`: `--req-bin-counts` (hits a bin needs to count as seen, default 1) and `--req-instance-counts`
  (seen bins an instance needs, default 5), positive integers. They set `CoverageConfig.bin_min_hits` and
  `TerminationConfig.coverage_min_bins`, so the coverage objective, the reference-coverage time and the coverage
  target all use them; the reported thresholds always include 1 and 5 plus the chosen values. `--coverage-target`
  help no longer says "5 hits".
- `run_nsga2.py`: the same flags (defaults 1, 5), stored in `run.yaml` `settings.coverage_rule` and passed to every
  `evaluate_rig.py` (`evaluate_rig_args`); the dry-run evaluator declares the run's rule. On `--resume` the run's
  rule applies; different flag values are refused (same values are fine); runs without a stored rule are refused as
  before. `run.yaml` objectives text shows the rule.
- `objectives.py`: `COVERAGE_RULE` -> `DEFAULT_COVERAGE_RULE`; `objectives_from_metrics(metrics, samples_per_s,
  coverage_rule)` checks against the run's rule (passed by `SensorRigProblem(coverage_rule=...)`, restored from
  `run.yaml` on resume).
- Tests: rule stored, used by the dry-run evaluations and in the `evaluate_rig.py` arguments; resume with the same /
  different values; defaults 1 and 5; 0 rejected; a problem rejects evaluations under another rule. 146 pass.
- Sim check (`--req-bin-counts 2 --req-instance-counts 3`, 2 trees, 20 s): metrics `coverage_rule` {2, 3}, termination
  `coverage_min_bins` 3, coverage_total equal to the reported (>= 2 hits, >= 3 bins) value; `--req-bin-counts 0` is an
  argparse error.
- `scripts/RUNNING.md`: both flag tables and the objective.

## 2026-11-19: F3 is samples per second (was sensor cost)

- F3 = sum over the rig's sensors of width x height x `data_rate_hz`, from the catalog block named by the sensor's
  `data_type` (VL53L8CX: 8 x 8 x 15 = 960 samples/s). Samples are treated alike across sensor types (processing
  differences out of scope). The simulation already renders each model at its catalog rate
  (`generate_rig.py`: `update_period = 1 / data_rate_hz`), so the objective matches what coverage was measured with.
- `scripts/moo/rig_codec.py`: `SensorCatalog.samples_per_s(model)` (raises, naming the missing fields, for a model
  without width / height / rate: currently `as-dt1` and the empty `helios2`, neither in the search space);
  `RigDesign.samples_per_s`; rig yaml `derived.samples_per_s`. USD cost still computed and reported.
- `objectives.py`: F3 docstring; `objectives_from_metrics(metrics, samples_per_s)`,
  `placeholder_objectives(samples_per_s, budget)`; `F3_DEFINITION = "samples_per_s"`.
- `sensor_cfg_problem.py`: F3 from `design.samples_per_s`; index column `samples_per_s` (`run_dir.INDEX_FIELDS`).
- `run_nsga2.py`: HV reference point uses the most samples/s a rig can produce (`max_total` x the highest-rate
  allowed model); `pareto.csv` column `samples_per_s` (was `cost_usd`); `run.yaml` objectives text (also fixes the
  coverage wording left from the bin-rule change); `settings.f3`, and `--resume` refuses runs without it.
- `nsga_run_plots.py`: the trade-off panel plots coverage vs samples/s (`f3_axis`; runs before the switch keep
  their cost axis); hover shows both.
- `callbacks.py`: ideal point / HV docstrings.
- Tests: catalog fixtures with resolution and rate; decode / rig yaml values; missing fields raise; the project's
  VL53L8CX = 960; problem rows (F3 and the index columns); resume refusal; pareto header; plot axis for new and old
  runs. 142 pass.
- `scripts/RUNNING.md`: F3 and HV definitions.

## 2026-11-19: Coverage objective counts bins seen, not pixel hits

- New detection rule (F1, the F2 reference time, the coverage termination target): an instance is seen at k once
  >= k of its (length, theta) bins have >= 1 hit each; the objective uses k = 5. Before: >= 5 hits summed over the
  instance, which counted pixels piled into one spot (a high-resolution sensor putting 200 pixels in one bin).
  On the 2026-11-18 run (8x8 sensors) the two agree closely: best rig 0.603 vs 0.605; all 54 rigs rank
  identically (Spearman 1.000).
- `nbv/coverage_metrics.py`: `instance_coverage_bins` (new rule) and `bin_fraction` (mean fraction of an
  instance's bins with >= m hits); `CoverageConfig.instance_min_bins` (1, 5), `bin_min_hits` 1,
  `report_bin_min_hits` (1, 5). `instance_coverage` (the former rule) and `instance_min_hits` (also the extent
  thresholds) unchanged, so `nbv_old.py` keeps its behavior.
- `NBVEvaluator.instance_coverage(min_bins, with_hits)`: `"seen"` (new rule) plus, unless `with_hits=False` (the
  per-step termination check), `"seen_hits"` (former rule), `"seen_by_bin_hits"` and `"bin_fraction"` at per-bin
  thresholds 1 and 5 (reported only).
- `TerminationConfig.coverage_min_hits` -> `coverage_min_bins` (5).
- `evaluate_rig.py`: `metrics.json` config `coverage_rule` {bin_min_hits, instance_min_bins} (replaces
  `coverage_min_hits`); per env `coverage_total_hits`, `coverage_hits`, `coverage_by_bin_hits`, `bin_fraction`; h5
  `instance_extent` attrs `instance_min_bins`, `bin_min_hits`.
- `evaluation_data_logger.save_instance_coverage`: attrs `seen_bins_ge_<k>` (was `seen_ge_<k>`, meaning hits),
  `seen_hits_ge_<k>`, `seen_bins_ge_<k>_bin_hits_ge_<m>`, `bin_fraction_hits_ge_<m>`.
- `scripts/moo/objectives.py`: `COVERAGE_RULE`; `objectives_from_metrics` raises (rig counted failed) if a
  metrics.json has another or no rule. `run_nsga2.py` stores `settings.coverage_rule` and refuses `--resume` on runs
  without it. Dry-run evaluator declares the rule.
- `nbv_run_plots.py`: the "instances seen" row replays the new rule (k = bins; older files use the defaults); extent
  rows unchanged (k = hits per bin); row titles say which.
- Tests: rule cases incl. a pile-up (6 hits in 2 bins: seen by the former rule, not the new one), `bin_min_hits`,
  reported measures, plot replay, objectives rejecting other / missing rules, resume refusal. 138 pass.
- `scripts/RUNNING.md`: objective definition and the reported measures.

## 2026-11-19: `--show` opens the layout too; per-run report names for NSGA evaluations

- `plot_nsga_run.py --show` opened only the progress report, not the layout file it also writes; it now opens both.
- `plot_nbv_run.py` named reports after the eval file, so every NSGA evaluation (`.../evals/<rig_id>/nbv.h5`) wrote
  `data/plots/nbv.html`, overwriting the previous one. `nbv_run_plots.report_name`: `<run_id>_<rig_id>` for NSGA
  evaluations, the directory name for other `--out-dir` runs, unchanged for `SL-PDEVAL_*.h5`.
- Tests: `test_show_opens_the_report_and_the_layout`, `test_report_name_is_unique_per_run`. 134 tests pass.
- `scripts/RUNNING.md`: report names, `--show` opens both files.

## 2026-11-18: Best rig's sensor layout plot in the NSGA report

- `sensor/spherical_sensor_layout_generator.py`: `sensor_layout_figure(layout_dict, title)` builds the layout figure
  (the spherical cap, a marker per site with name / model on hover, and a cone along each sensor's viewing axis from
  its quaternion; the existing red cap-center marker kept); `plot_sensor_layout` now shows that figure.
- `scripts/data_utils/plot/nsga_run_plots.py`: `rig_layout` rebuilds a rig's Lloyd layout as
  `RigGenerator.generate_eef_layout` does (rig yaml layout + the run.yaml search-space constraints; spherical only,
  other types raise); `plot_nsga_run.py` writes it for the best-coverage rig to `<report>_<rig_id>_layout.html`. The
  generator is loaded by file path (the package needs Isaac Sim). Rebuilt layout of `rig_b2247cccda` vs the one its
  simulation logged: max |difference| 5e-9 (log print precision).
- New `tests/test_nsga_run_plots.py` (4 tests, synthetic run): layout equals a direct Lloyd call with the run's
  constraints, pole at site 0, all sites on the sphere; one marker and one outward axis per sensor; planar refused;
  `main` writes both files. 132 tests pass.

## 2026-11-18: Newton import patch merges identical faceVarying corners; seam-fixed trees verified in the sim

- Newton 1.5.2's importer gives every triangle corner its own vertex when UVs are faceVarying (4.1x the file's
  points for the seam-fixed trees; its merging routine only runs for faceVarying normals). `newton/import_patch.py`:
  `merge_identical_corners` merges corners whose position, UV and normal are bitwise identical (np.unique over the raw
  float32 bytes); every triangle keeps exactly the corner values Newton read. Stats `vertices_read` /
  `vertices_merged`. An already-indexed mesh (per-vertex UVs) is returned unchanged.
- Tests (`tests/test_newton_import_patch.py`, Newton's real importer on an in-memory 3-ring tube): per-triangle
  corner positions and UVs bitwise equal before/after, other Mesh attributes equal, one extra vertex per ring; seam
  corners (same point, u 0 vs 1.0) not merged; indexed mesh returned as is. 128 tests pass.
- Sim check: the same 20 trees (lpy_treesim seed 11) generated with the original and the fixed code, swapped into
  `trees/models` (backed up and restored, md5-verified), `evaluate_rig.py --physics-backend newton --num-envs 20
  --max-capture-poses 200 --max-nbv-time-s 20`:

  | | original code | fixed code + merge |
  |---|---|---|
  | render vertices | 1,088,408 | 1,224,459 (+12.5%; 4,501,008 unmerged) |
  | process peak GPU memory | 1,879 MiB | 1,911 MiB (+32 MiB, +1.7%) |
  | setup / capture / NBV | 81.6 / 9.7 / 61.8 s | 86.9 / 9.8 / 61.4 s |

  - Generated files: everything but `st` bitwise identical (20/20 trees); `st` follows the rule on every mesh.
  - Capture: per (pose, sensor, instance) hit counts and per (pose, sensor, instance, length bin) counts identical in
    20/20 envs; only theta bins differ (old u = i/7 stretched decoded angles by 8/7).
  - Ray cast of env_0's tree from the capture's sensor poses (all instances): hits on seam-spanning triangles
    5.87% (old) -> 0% (new); total hits identical.

## 2026-11-18: UV seam fixed at the source (lpy_treesim, branch `luke/seam-change`, uncommitted)

- Cause (verified on `lpy_envy_00000_uv.usda`): rings of 8 distinct vertices with per-vertex u = i/7, so the face
  closing each ring interpolated u 1.0 -> 0 across the whole texture; 12.5% of faces. A ray cast from the rig's real
  sensor poses put 100% of the trunk's back-bin hits on those faces, matching Newton's capture bin for bin.
- `lpy_treesim/tree_generation/lpy_scene_to_mesh.py`: u = i / n_split; new `_corner_tex_coords` builds per
  face-corner UVs from the ring structure, with u = 1.0 at ring vertex 0 on the closing face (both the uv map and the
  tiled bark). `tree_to_usd.py`: writes those as a faceVarying `st`; parts without them (buds) keep varying.
  Geometry, topology and prim paths unchanged. Trimesh `.obj` / `.ply` exports stay per-vertex (u = i/8; the closing
  face still wraps 0.875 -> 0 there).
- `lpy_treesim/tests/test_uv_seam.py` (4 tests): seam-face mapping; one seam face per ring band; a generated tree's
  `_uv.usda` and bark `.usda` checked per face (faceVarying, u span <= 1/8, seam faces 0.875 -> 1.0, each corner's u
  vs its vertex angle < 2 deg). Pass on the fix, fail on the original code.
- Checks on 3 generated trees: max |corner u - vertex angle| 0.71 deg; Newton `get_mesh` reads the UVs correctly
  (max triangle u span 0.125) but un-indexes faceVarying meshes (render vertices about 5x; triangle count and the
  flat face normals unchanged; no normals are authored); ray cast from real sensor poses: trunk back bins 2.6% -> 0.4%
  of hits, 0 on seam faces.
- Not done yet: full tree set, copying it into `trees/models`, a sim run.

## 2026-11-18: Tree position in the EEF path plot (Newton captures)

- Bug: `trial_setup.get_tree_metadata` stored the tree prim's *local* transform. On PhysX that is relative to the env
  origin (the tree is under the env Xform), as `nbv_run_plots.load_run` assumes; on Newton the trees are global prims
  (`/World/static/envs/env_<i>/tree`), so it was the world position, and the plot added the env origin twice
  (tree drawn at (+-2.5, 2, 0) instead of (0, 2, 0) in the robot base frame).
- Fix: `get_tree_metadata` stores the world transform minus the env origin on both backends; `CaptureDataLogger`
  tags it `position_frame = "env_origin"`. `nbv_run_plots._tree_position_in_env` reads tagged files as is, and for
  untagged (older) files subtracts the env origin when the prim is under `/World/static/` (old Newton captures),
  so existing runs plot correctly without re-running. Test `test_tree_position_frames`; 125 tests pass.
- Docstrings of `run_nsga2.py`, `check_capture_deltas.py`, `scripts/newton/*`, `scripts/physx/*`: plain `python`.

## 2026-11-18: RUNNING.md commands use plain `python`

- `scripts/RUNNING.md`: commands are `python ...` (the IsaacLab venv is assumed activated) instead of
  `../../venv/bin/python ...`; the header says so.

## 2026-11-18: NSGA run progress plots

- New `scripts/data_utils/plot/nsga_run_plots.py` (entry point `scripts/plot_nsga_run.py`): standalone HTML report of one
  run, read from `progress.csv`, `index.csv` and `generations/gen_*/population.csv`.
  - Search progress: hypervolume per generation; coverage and time objective of every rig evaluated per generation
    (error bars: std over trees) with the best so far; new rigs simulated per generation.
  - Trade-offs: every evaluated rig as coverage vs cost and coverage vs time, with the first and last generation's
    fronts.
  - Prints the `plot_nbv_run.py` command for the best-coverage rig.
- `scripts/RUNNING.md`: "Plot a run" now covers NSGA runs.

## 2026-11-06: `--physics-backend {newton,physx}` refactor (default newton)

Paths below are relative to `source/.../tasks/direct/isaaclab_sensor_learning/` unless they start with `scripts/` or
`tests/`.

- **Shared motion model**, `nbv_motion.py` (`NBVMotionMixin`), moved out of the Newton env unchanged:
  - target filter;
  - limit-aware DiffIK;
  - stuck fallback with handback;
  - `set_goal_joint_hint`;
  - `SL_FALLBACK_LOG` diagnostics.

  Both backend envs use it: `class Env(NBVMotionMixin, SensorLearningEnv)`, with `_init_nbv_motion()` called after
  `super().__init__`. **PhysX now has the joint-space fallback** too, the fix for its branch problem.
- **`newton/`**, task `Template-Sensor-Learning-Newton-Direct-v0`. Moved files:
  - `env.py` ← `sensor_learning_env_newton.py`;
  - `env_cfg.py` ← `sensor_learning_env_cfg_newton.py`;
  - `import_patch.py` ← `newton_import_patch.py`;
  - `robot_cfg.py` ← `articulations/ag_robot_newton.py`.

  `newton/__init__.py` registers the task with string entry points only (Newton is imported with the env).
- **`physx/`**, task `Template-Sensor-Learning-PhysX-Direct-v0`. `env.py` holds `SensorLearningPhysxEnv`: the user's
  PhysX gains, the raw UV texture color space (merged from `sensor_learning_env_rawcolor.py`, now removed), and the
  motion mixin.
- Kept unchanged:
  - `sensor_learning_env.py` / `Template-Sensor-Learning-Direct-v0`, which the other scripts use;
  - `nbv/nbv_old.py`.
- `__init__.py`: `PHYSICS_BACKEND_TASKS = {"newton": ..., "physx": ...}`.
- `scripts/evaluate_rig.py`:
  - `--physics-backend {newton,physx}`, default `newton`;
  - `--task` is now only an override (default None);
  - `metrics.json` config records `physics_backend` and `task`.
- `scripts/moo/evaluators.py`: removed `EVALUATE_RIG_SCRIPTS`. `SubprocessEvaluator(physics_backend=...)` always runs
  `evaluate_rig.py --physics-backend <b>` and raises on an unknown backend.
- `scripts/run_nsga2.py`:
  - `--backend` is renamed to `--physics-backend`;
  - the setting is stored as `physics_backend`;
  - `--resume` reads `physics_backend`, then the old `backend` key, and runs from before the flag default to `physx`.
- Scripts:
  - removed the runpy wrappers `scripts/newton/evaluate_rig_newton.py` and `evaluate_rig_rawcolor.py`;
  - moved `record_physx_reference.py` to `scripts/physx/`; `--raw-color` is replaced by `--task` (default: the PhysX
    task, already raw);
  - moved `scripts/benchmarks/camera_render_bench.py` to `scripts/physx/` (it instruments the RTX renderer; default
    task: PhysX);
  - `scripts/newton/newton_pd_tuning.py`: `--backend` is now `--physics-backend`;
  - Newton tools import `PHYSICS_BACKEND_TASKS`.
- Tests:
  - `test_newton_target_filter.py` → `tests/test_nbv_motion.py` (tests the mixin; no longer needs Newton);
  - new `tests/test_physics_backends.py` (registrations and entry points);
  - `test_run_nsga2.py`: `test_physics_backend_defaults_to_newton_and_is_passed_to_evaluate_rig`;
  - updated the import-patch test path.

  124 tests pass.
- `scripts/RUNNING.md`: `--physics-backend` / `--task` rows, NSGA row, and a "Physics backends" section (replaces
  "Newton backend").
- **Validation**, `test_rig0`, 20 envs, 200 poses, 20 s NBV budget, reference 0.05:
  - Newton, before vs after the refactor: `capture.h5` is bit-identical (141 datasets). NBV differs in float rounding
    (1e-10–1e-7) that starts at varying steps in 19/20 envs and flips goal choices in 3. A second run of the *same*
    refactored code differs from the first in exactly the same pattern (19 envs; 3 diverge), so this is **run-to-run
    GPU nondeterminism in Newton NBV, not a refactor change**.
    - Mean final coverage: 0.1256 before; 0.1266 and 0.1254 after.
    - Goals reached: 401 / 400 / 399.
    - Fallbacks: 1 / 1 / 1.
  - PhysX with the ported motion model: exit 0, 20 UV textures set to raw, 504 goals, 484 reached, 0 timeouts,
    0 fallbacks (none needed in 20 s), mean coverage 0.1288. Times: setup 33 s, capture 78 s (0.39 s/pose), NBV 161 s.

## 2026-11-05: Full-scale PhysX reference with the new shared settings

- Plain `evaluate_rig.py` (what `--backend physx` runs) with the shared 10 s goal timeout and 0.5° tolerance.
  `test_rig0`, 20 envs, 4,200 poses, 180 s budget, coverage target none, reference 0.4.
- Comparison with the current Newton setup (handback run):

  | | PhysX + RTX | Newton |
  |---|---|---|
  | F1 coverage | 0.461 | 0.459 |
  | F2 time | 116.2 s | 119.0 s |
  | envs reaching ref 0.4 | 20/20 | 20/20 |
  | lowest env coverage | 0.402 | 0.421 |
  | goals reached | 3,864 | 3,047 |
  | goal timeouts | 23 | 2 |
  | envs ended early | 1 (UNREACHABLE_GOALS) | 0 |
  | limit overrun / steps > vel limit | 0 / 0% | 1.1 mm / 0.27% |
  | setup / capture / NBV | 32 s / 1472 s (0.35 s/pose) / 1298 s (RTF 0.14) | 80 s / 137 s / 538 s (RTF 0.34) |
  | **total** | **2,802 s (46.7 min)** | **754 s (12.6 min)** |

- F1 within 0.4% and F2 within 2.4%. Newton is 3.7× faster at full scale.
- PhysX reaches 27% more goals: its drives are effectively uncapped, while Newton uses the real torque ratings.
  F2 (time to reference coverage) is barely affected.
- PhysX has the DiffIK branch problem too: 23 timeouts and 1 env ended early, without the joint-space fallback
  (which exists only in the Newton env). This confirms the problem is not Newton-specific.
- PhysX profile: capture is 94% render (329 ms/pose); NBV `env_step` 45 ms/step (render, mostly instance segmentation).

## 2026-11-05: NSGA evaluator on Newton

- `scripts/moo/evaluators.py`: `EVALUATE_RIG_SCRIPTS` maps a backend to its script (`newton` →
  `scripts/newton/evaluate_rig_newton.py`, `physx` → `evaluate_rig.py`).
- `scripts/run_nsga2.py --backend {newton,physx}`, **default newton**. Stored in `run.yaml` settings (`RUN_SETTINGS`);
  `--resume` uses the run's stored backend, and runs from before the flag default to `physx`.
- Test: `test_backend_defaults_to_newton_and_selects_its_script`. 122 tests pass.
- `scripts/RUNNING.md`: `--backend` row; "Newton backend" section.
- **Smoke run** (`run_nsga2.py --backend newton --pop-size 4 --n-gen 2 --num-envs 4 --max-capture-poses 200
  --time-budget-s 20 --reference-coverage 0.05`): completed in 9.6 min.
  - 8 rigs over 2 generations: 7 simulated, all `ok`, every env ended on `TIME_BUDGET`, 0 goal timeouts, 3 joint-space
    fallbacks (all handed back). 1 rig infeasible by the spacing constraint (not simulated, by design).
    54–99 s per rig.
  - `index.csv` with F1–F3 and constraints; no rig simulated twice; `run.yaml` records `backend: newton`;
    checkpoint, per-generation populations and `pareto.csv` (4 rigs) written.
  - HV 0.072 → 0.082; best coverage 0.226 → 0.248 (20 sensors).

## 2026-11-04: Longer goal timeout, stronger slider, DiffIK handback, 0.5° tolerance

User decisions: deadline 5 s, goal timeout 10 s, slider force up as needed, hand back to DiffIK, tolerance 3 mm / 0.5°.

- `nbv/termination.py`: `TerminationConfig.goal_timeout_s` 5 → **10 s** (shared: PhysX too).
- `SensorLearningNewtonEnv`:
  - `GOAL_DEADLINE_S` 2.5 → **5 s**.
  - **Handback:** a fallback move ends when every joint is within `HANDBACK_DIST` = 0.05 (rad / m) of the
    captured solution; limit-aware DiffIK then takes over the final Cartesian convergence, with fresh locks and
    progress tracking.
  - After a handback only a genuine 1 s stall can re-trigger a fallback (no ping-pong on the passed deadline).
  - Diagnostics log the outcome "handed back".
- `ag_robot_newton.py`: `SLIDER_EFFORT_LIMIT_N` 87 → **600 N** (the designer allows more; 87 N saturated on 87% of
  fallback steps).
- `scripts/evaluate_rig.py`: goal tolerance as named constants, `GOAL_POS_TOL_M` = 3 mm (unchanged) and
  `GOAL_ROT_TOL_RAD` = **0.5°** (was 0.0065 rad = 0.37°). Shared. A VL53L8CX zone spans ~6–8°, so 0.5° is ~1/12
  of a zone.
- Full scale (`test_rig0`, 20 envs, 4,200 poses, 180 s budget):

  | | before (2.5 s / 5 s / 87 N) | deadline 5 s, timeout 10 s, 600 N | **+ handback + 0.5°** |
  |---|---|---|---|
  | envs ended early | 1 | 0 | **0** |
  | goal timeouts | 59 | 15 | **2** (0.07% of goals) |
  | fallbacks | 59 (14 completed) | 28 (26 completed) | 47 (45 handed back, median 2.74 s) |
  | goals reached | 2918 | 3001 | **3047** |
  | F1 / F2 | 0.457 / 123.1 s | 0.459 / 119.0 s | **0.459 / 119.0 s** |
  | lowest env coverage | 0.381 | 0.425 | 0.421 |
  | limit overrun / steps > vel limit | 4.2 mm / 0.32% | 1.3 mm / 0.28% | **1.1 mm / 0.27%** |

  - Run time unchanged: 754 s total (setup 80, capture 137, NBV 538). PhysX/RTX estimate ~55 min.
- Not yet re-run on PhysX with the new 10 s timeout and 0.5° tolerance (both shared).

## 2026-11-04: Diagnosis of the remaining fallback failures (report only, nothing fixed)

- `SensorLearningNewtonEnv`: per-fallback diagnostics, written to JSON on `close()` only if `SL_FALLBACK_LOG=<path>`
  is set (no behavior change). Per record: trigger, time into the goal, per-joint start distance, steps,
  torque-saturated and at-limit steps per joint, longest stretch without progress, outcome, end distance and speed.
- Full-scale run (same config): F1 0.457, F2 123.1 s, 59 fallbacks (47 deadline, 12 no-progress), 14 completed,
  58 timeouts, 1 env ended early.
- Findings:
  1. **Out of time (39 of 45 aborted):** triggered at a median 2.50 s into the goal and cut off by the 5 s timeout
     after 2.52 s, having covered a median 96% of the joint distance and still moving. Completed fallbacks took a
     median 2.15 s (max 3.47). The slider is the slowest joint: force-saturated (87 N) on 87% of fallback steps,
     ending ~3 cm short at 0.16 m/s (limit 0.4). The elbow is torque-saturated ~50%.
  2. Slider at its position limit for > 30% of the move: 6 of 45.
  3. **No blocking:** no stalls (longest no-progress stretch ≤ 0.33 s), no torque-limited standstill; contacts are
     not the cause.
  4. **Completed fallbacks still time out:** joints within 0.01 rad of the captured solution is not the goal
     tolerance. No timed-out goal was ever within 3 mm per axis AND 0.37° at the same time; closest approach median
     2.1 mm / 0.366°; at timeout median 6.5 mm / 1.26°. In joint mode nothing corrects the remaining Cartesian error.
- Candidate fixes (not implemented):
  - trigger earlier, or pause the goal timeout during a fallback;
  - hand back to DiffIK near the end for the final Cartesian convergence;
  - raise the slider force (≥ 300 N removed it as the bottleneck in the sweep);
  - review the 0.37° orientation tolerance.

## 2026-11-04: Stuck-triggered joint-space fallback (Newton env)

- User decision: keep Cartesian DiffIK (the sensors keep looking at the tree between views); joint-space moves only
  when truly stuck. A null-space pull alone (option B) cannot help here: 7 joints for a 6-DOF pose leave a 1-D null
  space, which cannot unwind a wrist by 2π.
- `SensorLearningNewtonEnv`:
  - `set_goal_joint_hint(env_id, joint_state, goal_action)` stores the goal's captured joint solution. The goal is
    passed explicitly: the first version tagged hints with `env.actions`, which only take the new goal at the next
    step, so it never fired (0 fallbacks).
  - Evaluate phase: limit-aware DiffIK as before. Per env, the goal pose error is tracked; the env is stuck if it
    has made no progress (1 mm or 0.3°) for `STUCK_WINDOW_S` = 1.0 s, **or** has not reached the goal
    `GOAL_DEADLINE_S` = 2.5 s after assignment (catches creeping).
  - When stuck, with a hint for this goal: a joint-space move to the captured solution, through the velocity/limit
    target filter. For each joint with range > 2π it uses the 2π-equivalent closest to the current configuration
    (`_closest_equivalent`).
  - Prints hints received, fallbacks triggered and fallback moves completed on `close()`.
- `scripts/evaluate_rig.py` (guarded, one line): `assign_goals` calls
  `env.unwrapped.set_goal_joint_hint(env_id, joint_states_data[pose_id], actions[env_id])` if the env has it. The
  PhysX env doesn't, so PhysX is unchanged.
- Test: `test_joint_space_fallback_picks_the_closest_2pi_equivalent_within_limits`. 121 tests pass.
- Full scale (`test_rig0`, 20 envs, 4,200 poses, 180 s budget):

  | | plain DiffIK | + limit-aware | fallback (no-progress) | **fallback (+ 2.5 s deadline)** |
  |---|---|---|---|---|
  | F1 / F2 | 0.446 / 129.9 | 0.439 / 128.8 | 0.446 / 129.0 | **0.458 / 121.4** |
  | envs reaching ref 0.4 | 17 | 18 | 18 | **20** |
  | envs ended early | 3 | 6 | 3 | **1** |
  | lowest env coverage | 0.323 | 0.228 | 0.286 | **0.420** |
  | goals reached | 2433 | 2513 | 2677 | **2932** |
  | timeouts | 69 | 63 | 52 | 53 |

  - Run time is unchanged: 766 s total; limits and speeds stay realistic.
  - Open: only 15 of 58 fallback moves completed before the goal's 5 s timeout. Not yet diagnosed: remaining time
    (2.5 s for 3–4 rad of joint travel at real torques) vs. something blocking the path (contacts are enabled).

## 2026-11-04: Full-scale Newton run; goal timeouts are an IK-branch problem

- Full scale (`test_rig0`, 8 sensors, 20 envs, 4,200 poses, 180 s budget, coverage target none, reference 0.4):
  - total 770 s: setup 86.5, capture 140 s (0.033 s/pose), NBV 543 s (RTF 0.33). PhysX/RTX estimate ~55 min.
  - peak VRAM 2.0 / 8 GB; 2.43M delta rows (~39 MB in scoring form); finite throughout.
  - F1 coverage 0.446, F2 128.8–129.9 s; 17–18/20 envs reached reference 0.4.
- Problem: goal timeouts end envs early (`UNREACHABLE_GOALS`: 3 consecutive timeouts). Plain DLS: 69 timeouts,
  3 envs ended early (lowest coverage 0.323), slider at its limit at the end of 84% of timeouts, elbow overrun
  0.051 rad.
- Tried: the user's `controllers/limit_aware_ik.py` (`LimitAwareIK`: lock joints a step would push past their limit,
  zero their Jacobian columns, re-solve; locks reset per new goal), used unchanged in `SensorLearningNewtonEnv`'s
  evaluate-phase `_apply_action` override.
  - Result: 63 timeouts (slider at limit on 60%), **6 envs ended early** (lowest coverage 0.228), elbow overrun
    0.0006 rad.
  - So limits are not the root cause; the limit-aware IK is still in the Newton env.
- Root cause, from comparing each goal with the joint solution it was captured at:
  - at goal start, the arm is a median 3.3–4.4 rad (largest joint) from the goal's captured solution on timed-out
    goals, vs 0.9–1.2 rad on reached goals;
  - at timeout, wrist 1 is still > 1 rad away on 90–100% and wrist 3 on 72–98%.
  - DiffIK moves locally from the current configuration, the wrists wind up over a long run (wrist 1 used its full
    ±2π), and goals that need another IK branch are unreachable locally, although the capture proves them reachable.
  - Same IK on PhysX: expected there too at full scale (not measured). This is the DiffIK-drift / wrist-winding
    TODO.

## 2026-11-04: Go/no-go check 2: rig ranking agrees; decision summary

- 5 rigs (radius/colatitude/sensors: 0.10/10°/2, 0.20/25°/4, 0.20/25°/8, 0.30/60°/8, 0.25/40°/14), each on PhysX/RTX
  (raw color) and Newton. 20 envs, 200 poses, 20 s NBV budget, reference coverage 0.05; objectives from
  `moo.objectives.objectives_from_metrics`.
- **Rankings identical on both objectives** (Spearman = Kendall = 1.00 for F1 coverage and F2 time):
  - F1 within 0–6% per rig (0.031/0.033, 0.065/0.065, 0.127/0.128, 0.071/0.072, 0.179/0.182);
  - F2 within 1–5% (27.6/26.9, 15.7/15.6, 7.09/7.41, 14.7/14.6, 4.69/4.92).
- Why RTX's bin errors don't change F1: F1 counts tree parts with ≥ 5 hits (part ids + pixel mask), not bins. The bins
  only feed the extent metrics (length/theta coverage), which are not NSGA objectives yet.
- Speed: Newton's total is about even at 2 sensors (127 vs 124 s, setup-dominated) and 2.2× faster at 14 sensors
  (168 vs 372 s).
  - capture 0.036–0.059 vs 0.11–0.57 s/pose;
  - NBV real-time factor 0.28–0.44 vs 0.09–0.28.
  - Newton scales far better with sensor count.
- Motion differs as expected: Newton reaches 17–20 goals/env in 20 s vs PhysX 28–30 (real torque ratings, see the
  realistic-robot entry). Timeouts: Newton 4 over the 5 rigs, PhysX 1, not explained yet.
- Decision summary:
  - Newton passes both checks: correct bins against ground truth, and the same rig ranking as PhysX on the current
    objectives.
  - PhysX/RTX gives the same ranking today only because F1 doesn't use bins; its theta bins are wrong.
  - Residual risks: Newton 1.5.2 pin and the importer patch; trees as shared static geometry; controller-side
    limits; unexplained occasional timeouts; the slider force is an assumption; full-scale (4,200 poses, 180 s)
    not yet run.

## 2026-11-04: Go/no-go check 1: ray-cast ground truth for tree part, depth and bins

- New `tasks/direct/isaaclab_sensor_learning/sensor_learning_env_rawcolor.py`
  (`Template-Sensor-Learning-RawColor-Direct-v0`): the PhysX/RTX env with `inputs:sourceColorSpace = "raw"` set on
  every `UsdUVTexture` in `_setup_scene`, before any render. Tree files and the original env are unchanged.
  - `scripts/newton/evaluate_rig_rawcolor.py` runs `evaluate_rig.py` on it; `record_physx_reference.py --raw-color`.
  - Effect: RTX albedo G median over tree pixels 88 → 156 (linearized → raw).
- New `scripts/newton/uv_ground_truth.py` (`TreeGroundTruth`), independent of both renderers:
  - geometry: all tree meshes in world space, fan-triangulated, in one `wp.Mesh` (1.49M triangles, 41,846 parts);
  - per pixel: cast the ray (ROS convention, pixel centers, intrinsic matrix), interpolate the `st` primvar at the
    hit, sample `mesh_uv.png` with USD's convention (st (0, 0) = bottom-left, nearest texel), decode with
    `BinLayout.uv_color_to_bin`;
  - also returns the part and the depth along the optical axis.
- `newton_feasibility.py --ground-truth`: casts truth rays from each renderer's own camera (the RTX camera mapped into
  Newton's env grid through the robot bases) and scores depth, part and bins.
- **Result** (20 envs × 20 poses × 8 sensors, raw-color RTX reference, Newton at the reference's rendered joints):
  - The ray model reproduces both renderers exactly: depth |renderer − truth| 0.00 mm (median and p95), same part as
    truth on 100% of pixels, for both.
  - **Newton: length bin 98.5% exact (100% ±1), theta bin 95.9% exact (99.8% ±1).**
  - **RTX (color space fixed): length 44.9% exact (99.6% ±1), theta 9.3% exact (72.8% ±1).**
  - So RTX's albedo is inaccurate even after the color-space fix; its geometry is exact. The cause is not confirmed;
    the likely one is texture filtering over each pixel's large footprint (8×8 px sensors), which hits theta (small
    circumference) hardest. Triangulation can't explain the length result: v is constant along each ring of these
    tubes, so any quad triangulation interpolates it the same.
- Consequence: Newton's renderer produces correct bins. The PhysX/RTX pipeline, as built, does not deliver correct
  theta bins (nor exact length bins); the color-space fix alone is not enough.

## 2026-11-04: Slider force / velocity sweep (Newton, realistic robot) + go/no-go framing

- `ag_robot_newton.py`: the realistic variant reads `SLIDER_EFFORT_LIMIT_N` (87, unchanged default) and
  `SLIDER_VELOCITY_LIMIT` (0.4 m/s; the designer's real-world limit, hardware up to ~0.8).
- Sweep (20 envs, 200 poses, 10 s NBV budget; the file was restored afterwards):

  | slider | goals | timeouts | interval median / p90 | steps > vel limit | final coverage |
  |---|---|---|---|---|---|
  | 87 N, 0.4 m/s | 208 | 0 | 0.98 / 1.44 s | 0.47% | 0.0701 |
  | 300 N, 0.4 | 221 | 0 | 0.86 / 1.42 | 0.50% | 0.0691 |
  | 600 N, 0.4 | 224 | 1 | 0.85 / 1.38 | 0.38% | 0.0704 |
  | 1000 N, 0.4 | 221 | 0 | 0.85 / 1.49 | 0.42% | 0.0708 |
  | 600 N, 0.8 | 240 | 1 | 0.77 / 1.23 | 2.69% | 0.0700 |

  - Above ~300 N the slider force no longer matters.
  - Coverage is insensitive to the slider; the force scales the time objective by up to ~15%.
  - 0.8 m/s raises velocity-limit overruns to 2.7%. Single timeouts appeared at 600 N (unexplained).
- The user's decision rule: Newton only if it gives good data; otherwise return to PhysX/RTX and fix its issues.
  The remaining go/no-go checks are:
  1. theta-bin ground truth (cast pixel rays against the exact tree mesh, interpolate its UVs, and score both
     renderers);
  2. rig-ranking agreement between Newton and PhysX on a few rigs, with the RTX color-space bug corrected.

## 2026-11-04: Realistic Newton robot motion: real torque ratings, gravity compensation, velocity limiting

Goal (per the user): realistic robot movement, not matching PhysX's behavior.

- `ag_robot_newton.py`: the default is now `AG_ROBOT_UR10e_NEWTON_REALISTIC_CFG`:
  - the real UR10e torque ratings (slider 87 N, shoulders 330, elbow 150, wrists 54 N m);
  - shoulder lift + elbow stiffness ×0.1, damping ×0.316; all other gains original;
  - hard joint limits;
  - **MuJoCo actuator gravity compensation**: the spawn wrapper calls Isaac Lab's `apply_mujoco_joint(MujocoJointCfg(actuatorgravcomp=True))`
    on every joint, which sets `mjc:gravcomp = 1` on the actuated links. Verified in the MuJoCo model
    (`body_gravcomp = 1` on the 7 actuated links). The compensation counts against the actuator limits.
  - The ×100 variant stays as `AG_ROBOT_UR10e_NEWTON_X100_CFG`; `ag_robot.py` is unchanged.
- `SensorLearningNewtonEnv._filter_position_targets` (replaces the clamp-only wrapper) does two things per step:
  1. **Velocity limiting:** a target moves at most `joint_vel_limits × physics_dt` from the previous target, i.e. a
     speed-limited trajectory the PD drive follows. It re-anchors to the measured position when a joint lags more
     than 10 steps behind, and resets on `update_sim_state`.
  2. **Clamping** to the joint limits.
  - New `tests/test_newton_target_filter.py` (4 tests). 120 tests pass.
- `newton_pd_tuning.py` reports the torque-saturated share of moving steps per joint (`computed_torque` vs
  `joint_effort_limits`).
- **Results:**
  - Step-target test: 10/10 settled, median 0.82 s, final error ≤ 0.0002 rad (no sag), overshoot ≤ 0.06 rad.
  - Full run (20 envs, 200 poses, 10 s NBV budget): 208 goals, **0 timeouts**, goal interval median 0.98 s / p90 1.45 s,
    joint-limit overrun ≤ 0.3 mm, **0.47%** of steps > 2% over a velocity limit (worst 1.24×; before: 5.7%, 12×).
    Run total 127.5 s (setup 82, capture 10.5, NBV 35).
  - vs PhysX (318 goals, 0.63 s median): final approach is the same (0.21 vs 0.23 s); travel is slower (0.75 vs
    0.42 s), with the busiest joint at 49% vs 72% of its speed limit. Newton is torque-limited: during moves the
    slider requests its 87 N on 69% of steps, the elbow its 150 N m on 39%. PhysX reports similar requests (48% /
    11%) yet moves faster, i.e. its drives are effectively not held to these limits. This is the expected effect of
    realistic torques, not a tracking problem.
- Open: the slider's 87 N / 0.4 m/s are unconfirmed; they are now the main bottleneck for travel time.

## 2026-11-04: Hard limits and realistic torques on Newton (investigation)

- MuJoCo-Warp cannot make a joint limit perfectly rigid. Limits are implicit spring-damper constraints whose stiffness
  is bounded by the time step (`newton:limitStiffness = inf` → ke 1e8 still allowed 70 mm under the ×100 drives).
  Overruns must be avoided at the source: realistic drive forces plus controller-side target clamping, as on a real
  robot.
- Real UR10e torque ratings (×100 removed), tuning script (step targets, 10 targets):
  - original gains: 3/10 settled (shoulder lift 0.94 rad behind);
  - damping ×0.1 / ×0.03 only: 0/10 settled, oscillating. So damping was not the cause: the stiffness is
    (shoulder lift 220k N m/rad asks for the full 330 N m at a 1.5 mrad error, so it saturates bang-bang);
  - all gains scaled (stiffness s, damping √s): s = 0.1 fixes shoulder/elbow but leaves the wrists (kp 1500 / 216)
    too weak (0.029 / 0.014 rad); lower s is worse;
  - **per joint** (shoulder lift + elbow stiffness ×0.1, damping ×0.316, others original): 9/10 settled, median
    0.57 s, final ≤ 0.008 rad, transient overshoot up to 0.36 rad.
- `tests: newton_pd_tuning.py --joint-gain-scale 'actuator=k:d,...'` (per-actuator factors).
- `ag_robot_newton.py`: `AG_ROBOT_UR10e_NEWTON_X100_CFG` (variant A, still the default) and
  `AG_ROBOT_UR10e_NEWTON_REALISTIC_CFG` (variant B, per-joint gains, real ratings). Both have hard limits.
- Variant B in the NBV loop **fails**: 66 goals, 20 timeouts, goal interval median 1.75 s (A: 292 / 0 / 0.64 s).
  The residual error at goal end is 3.0 mm in z: gravity sag. DiffIK takes targets from the current joint positions,
  so a steady sag (τ_gravity / kp) is never integrated away. Real UR controllers add gravity compensation.
  Newton/MuJoCo supports it via `MujocoJointCfg(actuatorgravcomp=...)` (+ body `mjc:gravcomp`), with the
  compensation torque counted against the actuator limit.
- **Velocity limits are not enforced on Newton.** PhysX: p99 joint speeds exactly at the limits, 0% of steps over.
  Newton (variant A): 3–12% of steps over the limit, shoulder lift p99 8.4 rad/s vs 2.09. MuJoCo has no joint
  velocity limits; this affects the time objective.

## 2026-11-04: Newton goal timeouts traced to the slider overrunning its limit; fixed

- The 3 Newton timeouts (envs 3, 8, 16) were the same goal: captured pose 10, recorded with the slider at 0.22 m,
  so reachable within limits. Orientation converged; x position crept 12 → 3.2 mm over 5 s and stalled just above
  the 3 mm tolerance, with the slider at 0.41–0.42 m, beyond its 0.4 m limit.
- On Newton the slider went past its limit on 29% of all NBV steps, up to 0.765 m (PhysX: never past 0.400).
  - Newton imported the limits correctly but enforces them softly (default limit ke = 1e4 N/m, kd = 10).
  - The ×100 effort limits let the slider drive push 8,700 N: ~0.87 m of possible penetration.
  - So the ×100 effort change caused this.
- Fixes, in the Newton files only:
  - `ag_robot_newton.py`: the Newton robot's spawn function wraps `spawn_from_usd` and authors
    `newton:limitStiffness = +inf` on every revolute/prismatic joint. Newton then imports hard limits
    (ke = 1e8, kd = 0). It raises on instance-proxy joints or if no joints are found.
  - Hard limits alone still let the slider reach 0.470 m (6% of steps): MuJoCo bounds constraint stiffness by
    the time step, and the drive still pushes against it.
  - `SensorLearningNewtonEnv` clamps every joint position target to the joint limits (wrapping the robot's
    `set_joint_position_target_index`; handles `env_ids` / `joint_ids` / `full_data`). On PhysX the rigid limit
    stops the joint at the same place.
- **Result** (20 envs, 200 poses, 10 s NBV budget):

  | | PhysX | Newton before | + hard limits | + clamped targets |
  |---|---|---|---|---|
  | slider max | 0.4000 | 0.7651 | 0.4695 | **0.4009** m |
  | steps past 0.401 | 0% | 29% | 6% | **0%** |
  | timeouts | 0 | 3 | 0 | **0** |
  | goals | 318 | 269 | 282 | **292** |

  - Goal intervals median 0.64 s, p90 0.76 s (PhysX 0.63 / 0.83 s). PD tracking test unchanged: 10/10, median
    0.57 s.
  - Newton run total 120 s (setup 77, capture 9.6, NBV 32.8).
- Remaining: Newton reaches ~8% fewer goals than PhysX in the same 10 s, despite matching median and p90
  intervals. Not investigated; the goal sequences differ anyway because the bins differ (RTX sRGB issue).

## 2026-11-04: Runtime patch of Newton's USD importer for the static trees

- New `tasks/direct/isaaclab_sensor_learning/newton_import_patch.py`, applied by `SensorLearningNewtonEnv`
  before the scene is built (Newton's files on disk are not modified). For prims under `/World/static/` only, it
  wraps two module-level helpers that `newton._src.utils.import_usd` calls at run time:
  - `usd.get_mesh`: each tree mesh is read once, with UVs and without inertia. The importer read it twice
    (plain physics mesh + UV render mesh) and computed inertia both times. That inertia is never used: the builder
    only uses shape inertia for shapes on a body (`body >= 0`), and the trees are world-attached (body −1).
  - `usd.resolve_material_properties_for_prim`: cached per bound material (one per tree), except when it falls
    back to the prim's `displayColor`.
  - Any other prim or call pattern (the robot, the ground) goes through Newton's originals.
  - Guard: `apply()` raises unless Newton is 1.5.2 and both functions still have the expected parameters.
  - The caches are released once the env is built.
- Statistics at 20 envs: 41,846 mesh reads + 41,846 cache hits (one read per part), 83,692 material lookups with
  83,672 hits (20 misses: one per tree).
- **Setup: 162 → 80 s** (20 envs; total run 208 → 125 s at 200 poses, 10 s NBV budget).
- **Outputs identical to unpatched Newton in all 20 envs:** capture deltas, table 1 (tree attrs), final
  `bin_counts`, all sparse rows and all NBV goal sequences.
- New `tests/test_newton_import_patch.py` (4 tests): one read per static mesh (UVs, no inertia), passthrough for
  other prims and call patterns, one material resolution per bound material, version guard. 116 tests pass.
- The remaining ~80 s is mostly unavoidable per-mesh work: Warp mesh + BVH per shape (`finalize`), world
  transforms (Python-side Warp math per prim), USD reads.

## 2026-11-03: Skip already-processed label dicts; Newton setup time diagnosed

- `RenderIdTable.update` skips, in O(1), a label dict it has already fully processed (same object, same size).
  - Newton's renderer hands out the same scene-wide `idToLabels` (~40k entries) every frame for every sensor, and
    diffing its keys cost ~6 ms/step.
  - The cache holds at most 16 dicts and keeps references, so ids can't be reused. Isaac RTX builds a new small
    dict each frame and stays on the normal path.
  - Periodic validation still runs on skipped dicts, and a dict grown in place is processed again.
  - New tests: `test_same_label_dict_is_not_diffed_again`, `test_skipped_dicts_are_still_validated_periodically`,
    `test_processed_cache_is_bounded`. 112 tests pass.
  - **Newton NBV `live_binning`: 11.1 → 5.8 ms/step** (NBV loop 42 → 35 s at 20 envs, 10 s budget).
- Newton setup (~162 s at 20 envs vs PhysX 31 s) is **not** a first-run cache effect. It was the same in two
  consecutive runs (161.5 / 162.3 s), with the Warp kernel cache (63 MB) and Omniverse cache (803 MB) warm.
- cProfile of `gym.make`: ~143 s in Newton's Python USD importer (`ModelBuilder.add_usd` → `_load_visual_shapes_impl`),
  i.e. ~3.4 ms for each of 41,877 tree-part meshes:
  - `get_mesh`: 92 s over 83,731 calls (**each mesh loaded twice**: once without UVs as the physics mesh, once
    with UVs to render; the importer's cache treats with-UV as a superset of without-UV, not the reverse);
  - inside that, `compute_inertia_mesh`: 50 s (**inertia for static visual-only meshes**; `Mesh(compute_inertia=True)`
    by default);
  - material/texture resolution: 35 s (125k calls; every tree part has the same material);
  - `finalize` (a Warp mesh + BVH per shape): 25 s; world transforms: 15 s.
- Possible fix (not implemented): patch, only for `/World/static/` prims, a single UV-loading mesh load without
  inertia and a material lookup cached per bound material. Estimated ~100 s of the 143 s saved. Fragile: it
  patches Newton internals.

## 2026-11-03: Newton dynamics: MuJoCo-Warp with x100 effort limits runs the full pipeline

- With the trees moved out of the env worlds (shared static geometry), every world holds only the identical robot,
  and **MuJoCo-Warp now accepts the scene**. The Newton env uses it (`implicitfast`, implicit PD) instead of
  Featherstone, which integrates the PD drives explicitly and diverges with these gains at dt = 1/120.
- New `scripts/newton/newton_pd_tuning.py`: drives the arm to the capture's joint-state targets under physics, as
  the NBV loop sets them (`set_joint_position_target_index` + `env.step`). It reports blow-ups, settle time, final
  error and overshoot. Solver, substeps, gains, armature, effort limits and contacts are overridden on a copy of the
  robot cfg; `ag_robot.py` is never modified.
- Findings (10 targets, 2 envs; PhysX baseline: 10/10 settled, median 0.62 s, worst final error 0.0021 rad):
  - MuJoCo-Warp at the original gains and limits: stable, but 2/10 settled; shoulder lift 0.94 rad, elbow 0.37 rad
    final error. Body masses are identical to PhysX, and disabling contacts changes nothing.
  - **Cause: effort limits.** MuJoCo-Warp clamps each actuator to its limit (UR10e: 330 / 150 / 54 N m), and these
    stiff targets need more against gravity. PhysX's implicit drives are effectively uncapped.
  - Effort ×10: 10/10 settled, but 0.45 rad transient overshoot. **Effort ×100: 10/10, median 0.57 s, max
    0.67 s, worst final error 0.0020 rad, overshoot ≤ 0.077 rad**. ×1000 is identical. The same holds at 20 envs.
- New `articulations/ag_robot_newton.py`: `AG_ROBOT_UR10e_NEWTON_CFG` = the original gains (unchanged) with
  effort limits ×100. The originals in `ag_robot.py` stay the PhysX reference.
- New `scripts/newton/evaluate_rig_newton.py`: runs `evaluate_rig.py` unchanged on the Newton task. It
  registers the task by name and passes `--task`.
- **End to end** (20 envs, 200 poses, 10 s NBV budget):

  | | PhysX + RTX | Newton |
  |---|---|---|
  | setup | 31.4 s | **164.5 s** |
  | capture | 82.5 s (0.41 s/pose) | 11.5 s (0.058 s/pose) |
  | NBV | 82.6 s (RTF 0.12) | 42.0 s (RTF 0.24) |

  - Goal intervals: median 0.63 vs 0.65 s, p90 0.83 vs 0.77 s, so tracking speed matches. 3 of 269 Newton goals hit
    the 5 s per-goal timeout (PhysX: 0); cause not investigated.
  - Setup: one 147 s gap between scene spawn and articulation init: Newton building its model from the USD
    (~40k tree-part meshes, one shape each, plus the MuJoCo conversion).
  - NBV `live_binning` is now 11 ms/step: Newton's `idToLabels` lists every instance in the scene (~40k) each
    frame, and `RenderIdTable.update` diffs it per sensor per step.

## 2026-11-03: Newton feasibility test (new files only) + two bugs found in the RTX pipeline

### New files (the PhysX/RTX pipeline is unchanged)
- `tasks/direct/isaaclab_sensor_learning/sensor_learning_env_cfg_newton.py`: `SensorLearningNewtonEnvCfg`.
  - Newton physics with the **Featherstone** solver. MuJoCo-Warp rejects our scene: "requires homogeneous worlds.
    World 0 has 1929 shapes, but world 1 has 2084".
  - `replicate_physics=True`; with False, the robot became one instance across envs.
  - `SensorLearningNewtonSceneCfg` drops the per-env trees. Newton's `ArticulationView` also rejects
    non-uniform worlds ("Non-uniform strides between worlds", at > 2 envs).
- `.../sensor_learning_env_newton.py`: `SensorLearningNewtonEnv`, task `Template-Sensor-Learning-Newton-Direct-v0`.
  - Rig cameras use `NewtonWarpRendererCfg` (textures on, raw int32 instance ids).
  - `add_static_trees` declares each env's tree as a scene asset at `/World/static/envs/env_<i>/tree`. Outside
    the env namespace, it becomes a global path, which Newton imports once as shared static geometry, so the worlds
    hold only the identical robot. `env_<i>` stays in the path, so table 1 and the render-id lookup work.
- `scripts/newton/newton_smoke.py`: builds the env and prints the camera outputs.
- `scripts/newton/record_physx_reference.py`: a PhysX/RTX capture with a raw dump plus the joint positions each
  frame was rendered from.
- `scripts/newton/newton_feasibility.py`: replays a reference's poses in Newton (kinematic teleport:
  `physics_manager.forward()`, no physics step). It compares kinematics, camera poses, pixels (valid mask, depth,
  tree part, bins), pose deltas and camera-update time. Options: `--reference-joints`, `--dump`.

### Results (20 envs × 50 poses × 8 VL53L8CX, Newton teleported to PhysX's rendered joints)
- Camera pose error: median 1.65 mm / 0.28°. The remaining offset is PhysX's PD sag: rendered joints differ from
  the commanded ones by up to 0.025 rad.
- Valid pixels: 53,314 vs RTX 53,376. Depth on shared pixels: median **1.07 mm**, p95 9.5 mm.
- Same tree part on **92.7%** of pixels both renderers count. Tree hits 22,906 vs 22,941.
- Length bin (RTX corrected for sRGB, below): 75.6% exact, **99.2% ±1**.
- Theta bin: 23.2% exact, 52.2% ±1. The R difference is centered near 0, ±16 levels for ~71%. Newton samples
  the texture at the exact hit UV and round-trips the color in float; RTX outputs 8-bit linear values (lossy after
  sRGB encoding) and filters the texture. Newton is probably the more accurate, but this is not proven (needs a
  synthetic ground-truth test).
- **Camera update, 8 sensors × 20 envs: 5.3 ms** (RTX with instance segmentation: ~400–480 ms).
- Open: NBV-phase dynamics. Stepping Featherstone with the robot's stiff implicit-PD gains (e.g. 30,000 / 40,000)
  at dt = 1/120 diverges (joints reach thousands of rad). Capture only needs kinematics; the DiffIK evaluation
  loop does not yet run on Newton.
- Open: Newton reads UVs per vertex (`sample_texture_mesh` indexes `uvs` by vertex). Whether its USD import
  keeps a `faceVarying` seam fix is unchecked.

### Bug 1 (existing RTX pipeline, not fixed): albedo is linearized
- The trees' `UsdUVTexture` has no `inputs:sourceColorSpace`, so the 8-bit PNG is read as sRGB color and RTX's
  albedo output is the **linearized** value. `mesh_uv.png` is a plain 0–255 ramp in R and G.
- Measured: RTX G ≈ sRGB→linear(Newton G) to within 6.4 levels (vs 60 without the conversion). RTX G quartiles
  over all tree pixels are 37 / 82 / 146.
- So all RTX-based length/theta bins so far are non-uniform: bin 0 covers texture 0–~56 (~22% of a part's length),
  and the top bins are thin.
- Fix: author `inputs:sourceColorSpace = "raw"` on the `UsdUVTexture` (tree generator, or an override at load).
  Newton already returns the stored ramp values.

### Bug 2 (fixed): raw-image buffers aliased the camera's live buffers
- `CaptureDataLogger` buffered `output[...].torch.detach()`, which is a view. Every pose buffered before a flush
  was written as the latest frame. It was hidden in real runs because the image chunk length is computed with
  `n_poses` in the row size (chunk = 1 at ≥ 200 poses); it surfaced at `--n-poses 50` (chunks of 4–5).
  `check_capture_deltas.py` flagged it.
- Fix: `.clone()` the buffered images and intrinsics. New test
  `test_buffered_raw_images_are_copies_of_each_frame` fails without the fix. 109 tests pass.

## 2026-11-03: Why scene partitioning doesn't help instance segmentation (experiments, no code changes)

- Scene partitioning (Isaac Lab 3 default) is active in our runs: `primvars:omni:scenePartition = env_<i>` on
  each env root. Turning it off (`ISAAC_LAB_ENABLE_ISAAC_RTX_PER_ENV_SCENE_PARTITION=0`) barely changed anything:
  - render step with instance seg 382 → 396 ms; without 24 → 22 ms;
  - `idToLabels` identical, so at our env spacing no tile sees another env.
- Where the time is (Kit CPU trace, existing captures):
  - Replicator's SDG post-process nodes cost ~0.02 ms each, so CPU-side instance mapping is *not* the cost.
  - The extra time is GPU work in RTX render-graph command-list submissions that exist only with instance seg.
    Per render product per update they are set up by `RenderOp: SetupNonStableInstanceSegmentationAnnotator` and
    `RenderOp: OGNSDSetupInstanceSegmentationPostRenderRenderVar`. The CPU trace can't name the GPU kernels.
  - `SdPostInstanceMapping` (per render product) outputs whole-scene buffers (numInstances / numSemantics,
    including world/local 4×4 transforms per semantic prim) with no partition or env scope.
- Labels vs geometry (20 envs × 8 sensors; extra = with minus without instance seg):
  - other 19 trees normal: 349 ms;
  - **labels removed** (`RemoveAPI(UsdSemantics.LabelsAPI)`, still rendered): 299 ms (−14%);
  - **deactivated**: 143 ms (−59%).
  - With labels removed, those parts still appear in `idToLabels` by prim path: the fast annotator ids every
    geometry instance.
- Conclusion: the cost scales mainly with **geometry instances on the stage** (per tile), not with semantic
  labels and not with what each tile can see. Partitioning culls other envs from ray traversal, but the
  instance-segmentation GPU pass appears to process the whole shared scene's instance table per view.
  This is an inference: the kernels themselves weren't observed (no Nsight Systems).

## 2026-11-03: Raw images become the optional `--save-raw` dump (Phase 1, stage 3)

- `CaptureDataLogger(raw_file_path=...)`:
  - Without a raw file, the capture file holds metadata, `sensors/<name>/{pose_w, intrinsic_matrix}` and
    `deltas/`. Raw images are not buffered, copied to the CPU or written.
  - With one, the raw images go to that separate dump, which also gets a copy of all metadata: a self-contained
    file in the old layout (no `deltas/`) that `nbv_old` and `check_capture_deltas.py` read directly.
  - Cross-reference attrs: the capture's `raw_data_path` ("" without a dump) and the dump's `summary_path`.
  - `save_sensor_metadata` is rewritten around a per-type spec table. The metadata methods loop over
    `_metadata_paths()`; sensor types go to `_sensor_type_paths(type)`.
  - Removed the unused `_make_*_dict` helpers.
- `evaluate_rig.py --save-raw` (off by default; NSGA runs don't pass it). Dump location via `raw_capture_path`:
  - NSGA evals (`--out-dir data/runs/<run_id>/evals/<rig_id>`): `data/capture_raw/<run_id>/<rig_id>/SL-PDC_<datetime_id>_raw.h5`;
  - other runs: `data/capture_raw/SL-PDC_<datetime_id>_raw.h5`.
- The raw dump stores the accumulated table 2 (`trees/env_<i>/instance_labels`), not per-frame `idToLabels`. Render
  ids are stable within a launch and conflicts raise, so the two are equivalent.
- `scripts/RUNNING.md`: `--save-raw` row and a "Capture files" section with the check command.
- Tests:
  - `test_raw_dump_is_separate_and_self_contained`: a whole capture through the logger's public methods. It
    checks that images are only in the dump and deltas only in the capture, metadata is in both, the two files
    cross-reference, and `check_capture_deltas.check` finds 0 mismatches between them.
  - `test_no_raw_dump_writes_no_images`.
  - The logger stand-ins in `test_loggers.py` / `test_render_ids.py` gain `_metadata_paths`.
  - 108 tests pass.
- **Checks** (20 envs, 200 poses, 10 s NBV budget):
  - with `--save-raw` and without, NBV goal sequences, final `bin_counts` and all sparse rows are identical to
    stage 2 in all 20 envs;
  - with `--save-raw`, the dump lands in `data/capture_raw/<run_id>/<rig_id>/`, and `check_capture_deltas.py`
    (dump found via `raw_data_path`) reports 32,000 deltas, 0 mismatches.
  - **Capture logging without `--save-raw`: 36.9 → 8.9 ms/pose.** The capture file is 8.5 MB (was 15.9 MB with
    images).
- Found, not changed: ~7.3 MB of the 8.5 MB capture file is HDF5 attribute overhead. Table 1 is stored as 42,006
  per-prim attrs under `trees/env_<i>`, plus 19,522 render-label attrs; the datasets total ~1.2 MB. Storing
  them as datasets would shrink the file further.

## 2026-11-03: NBV scores from capture-time deltas (Phase 1, stage 2)

- `nbv/nbv_old.py`: frozen copy of the evaluator before this change. It documents the old lazy raw-image process
  and is the independent binning path for `scripts/check_capture_deltas.py`. It is not used by the pipeline.
- `NBVEvaluator`:
  - Reads the capture file once in `__init__`; the file is no longer kept open, and `close()` is a no-op kept for
    the context-manager API.
  - New `_load_pose_deltas`: loads `deltas/env_<i>` and sums each (pose, bin) over sensors with one `unique` per
    env. It stores per env flat indices, [count, class weight] and `pose_offsets`.
  - It raises if the capture's `max_incidence_deg` or bin counts differ from the evaluator's, so predicted and
    live binning can't diverge.
  - `_get_pose_rows` returns in-memory slices; `_get_pose_deltas` rebuilds sparse deltas from them.
  - Removed: the raw-image path (`_load_masked_sensor_batch`, `_compute_pose_deltas`,
    `_accumulate_pose_delta_from_sensor`, `_map_render_ids_to_custom_ids`, `_pose_rows`), the stored render-id
    table (`stored_render_ids`, `h5_render_id_lut`), the row cache, and `ObservationConfig.candidate_batch_size`
    / `cache_pose_deltas`.
  - The profiling lap `load_pose_deltas` is renamed `gather_pose_rows`.
- New `scripts/check_capture_deltas.py <capture.h5> [--raw <dump.h5>]`: recomputes every (env, pose, sensor)
  delta from the raw images with `nbv_old` and exits 1 on any mismatch.
- Tests:
  - `conftest.write_capture` also writes `deltas/`, derived straight from the `Pixel` specs: an independent
    ground truth.
  - Moved to `test_capture_deltas.py`: pixel validity (now through `CaptureDataLogger`) and the
    incidence-convention regression (now `valid_pixel_mask` directly). The old versions only read the fixture's
    own deltas.
  - Removed: the batching/cache tests (that code is gone).
  - New: `test_deltas_need_no_raw_images`, `test_sensors_rows_of_a_bin_are_summed`,
    `test_mismatched_mask_settings_raise`, `test_fixture_deltas_match_old_raw_image_binning` (guards the
    fixture) and `test_check_tool_flags_corrupted_deltas`.
  - Break-it checks: replacing the sensor sum with an overwrite, or disabling the incidence check, each fails a
    test. 106 tests pass.
- **Checks** (20 envs, 200 poses, 10 s NBV budget):
  - NBV goal sequences, final `bin_counts` and all sparse rows are identical to the previous run, which scored
    from raw images, in all 20 envs;
  - `check_capture_deltas.py`: 32,000 deltas, 0 mismatches.
  - Getting candidate rows: 33.6 ms (h5 reads) → **0.9 ms** per call.

## 2026-11-03: Capture-time pose deltas (Phase 1, stage 1: written alongside the raw images)

- `nbv.py`:
  - New `BinLayout`: bin geometry, flat indexing (`flat_index` / `unflatten`) and `uv_color_to_bin`, without a
    counts buffer. `BinnedTree` extends it and adds `flat_counts` / `bin_counts`; its interface is unchanged.
  - New `frame_bin_keys(layout, render_ids, valid_mask, instance, uv_color, env_mask)`: flat bin index of every
    counted pixel of one sensor's frame, for all envs. Live binning uses it (replacing `_live_bin_keys`), and so
    does capture, so predicted and live binning share code.
- `CaptureDataLogger`:
  - New `max_incidence_deg`, `delta_compression_level` (gzip 4) and `device` params.
  - `save_tree_metadata` keeps table 1. `save_sensor_metadata` calls `_setup_pose_deltas`, which builds the
    render-id table with table 1, the `BinLayout`, and the `deltas/` group. It raises if render ids were
    recorded before table 1 was known.
  - `save_pose_observations` calls `_save_pose_deltas`: per sensor, `valid_pixel_mask` + `frame_bin_keys`, then
    one `unique` over (env, sensor, instance, length, theta) and one GPU→CPU transfer per pose. Rows are
    buffered and flushed every 65,536 rows.
  - Layout: `deltas/env_<i>/{instance_idx int16, length_bin uint8, theta_bin uint8, sensor_idx uint8,
    count uint32}`, ordered by pose, then sensor, then bin, plus `pose_offsets` (n_poses + 1, int64), written
    with the last pose.
  - `deltas` attrs: `max_incidence_deg`, `n_length_bins`, `n_theta_bins`, `sensor_names` (the `sensor_idx`
    order), `pose_w_convention`.
  - `count` is uint32, not the planned uint16: a large camera can put more than 65,535 pixels in one bin.
- `evaluate_rig.py`: `ObservationConfig` is created before capture, and its `max_incidence_angle` and the env
  device go to the capture logger.
- Raw images are still written, and NBV still reads them (stage 2 switches NBV to the deltas).
- New `tests/test_capture_deltas.py`: 3 envs × 2 sensors × 4 poses of random frames written by the logger and
  read back via `pose_offsets`. It checks against the per-pixel reference from `test_live_binning` and asserts
  one row per (sensor, bin). It fails when sensor indices are swapped or the theta bin is dropped. 108 tests
  pass.
- **Measured** (20 envs × 200 poses × 8 VL53L8CX sensors):
  - **Equivalence:** every (env, pose, sensor) delta in `capture.h5` matches the raw-image binning path
    (`_load_masked_sensor_batch` + `_accumulate_pose_delta_from_sensor`) on the same file: 32,000 deltas,
    98,599 hits, 98,396 rows, **0 mismatches**.
  - **Storage:** `deltas` 0.30 MB vs raw `sensors` 7.41 MB.
  - **Capture cost:** `log_observations` 29 → 35 ms/pose (+6 ms), against a ~340 ms render.
  - **Size:** ~25 rows per (env, pose). A full 4,200-pose, 20-env capture would be ~2M rows, ~33 MB in the
    scoring form (int64 index + 2 × float32), so it fits in GPU memory.

## 2026-11-03: Batched candidate scoring

- `NBVEvaluator.compute_env_info_gain_from_pose_idxs` scores every candidate of every env in one batch:
  - concatenate the candidates' cached rows;
  - compute each row's gain against `flat_counts` (same curve and class weights as `score_pose_delta`);
  - sum each candidate's rows in a padded (n_candidates, max_rows) matrix. A row sum has a fixed order, unlike an
    atomic scatter-add.
  - Pick the best per env with `scatter_reduce`; ties go to the lowest pose id, as with `np.argmax`. Results are
    in `env_ids` order.
  - Old: one `score_pose_delta` call per candidate, with 2 GPU syncs each.
- The pose-delta cache now holds scoring rows per (env, pose): flat bin indices plus [count, class weight]
  (`_pose_rows_cache`, `_get_pose_rows`). `_get_pose_deltas` rebuilds sparse deltas from it. `score_pose_delta`
  stays as the single-candidate reference.
- Profiling: `NBVEvaluator.timer` (set by `evaluate_rig.py --profile`) adds `load_pose_deltas` and
  `score_candidates` laps, and `assign_goals` adds a `candidate_search` lap. The timer is now created before the
  first `assign_goals` call.
- New tests:
  - `test_batched_scoring_matches_per_candidate_reference`: 20 trials of random live counts and candidate subsets;
  - `test_batched_scoring_ties_go_to_lowest_pose_id`.
  - Both pass on the old implementation too, and both fail when the tie-break is flipped or the scores are
    biased. 107 tests pass.
- **Mistake caught during this change:** the first edit used `_filter_pose_candidates` as the end of
  `compute_env_info_gain_from_pose_idxs`, but that method comes earlier in the file. The edit duplicated a
  ~320-line block, and Python kept the later, old definition, so the first test and sim results ran the old code.
  Found when the new profiling laps did not appear. Rebuilt from the pre-change snapshot; the diff now contains
  only the intended changes, and there are no duplicate definitions.
- **Measured** (20 envs, 200 poses, 10 s NBV budget):
  - goal assignment: 19.4 s → **9.6 s** total: 8.0 s loading uncached pose deltas from h5 (32 ms per call),
    0.13 s scoring (0.5 ms per call), 0.07 s candidate search, 1.4 s the rest;
  - NBV loop: 96 → **78 s**.
  - Final `bin_counts`, all sparse rows and all NBV goal sequences are identical to the pre-batching run in all
    20 envs.
- Loading pose deltas from the capture h5 is now the largest NBV-side cost after the render. That is the
  remaining half of Phase 1: deltas computed at capture and held in memory.

## 2026-11-03: Vectorized live binning

- `BinnedTree` stores all envs in one flat int32 buffer, `flat_counts`. `bin_counts[env_key]` is a view into it,
  so existing readers are unchanged; update views in place only.
  - `flat_index(env, instance, length, theta)` and `unflatten` convert between the two forms.
- `RenderIdTable.lookup(render_ids, env_idx)` maps pixels from any mix of envs in one call. It gives the same
  result as `env_lut(e)[render_id]` per pixel.
- `NBVEvaluator.update_bin_count_scores_from_observation`:
  - Old: a Python loop over envs × sensors (160 iterations, each with GPU syncs).
  - New: one `_live_bin_keys` pass per sensor over all envs (flat bin index per counted pixel), then one
    `torch.unique`, one `index_add_` and one `bincount` for all envs.
  - Info gain is now "bins that went from 0 to > 0". That equals the old nonzero-count difference, since counts
    only grow.
  - The second return value is now a sparse COO delta per env, like `_get_pose_deltas`, instead of a dense
    (n_instances, 20, 36) tensor per env per step. No script used it.
  - `_compress_bin_updates` is removed (unused).
- New test `test_vectorized_live_update_matches_per_pixel_reference`: 5 envs × 3 sensors × 6 steps of random
  pixels, including unknown ids, rejected angles, out-of-range depth, inactive envs, stale frames and repeated
  bins. It checks against a per-pixel reference, and the old implementation also passes it. 105 tests pass.
- **Measured** (20 envs, 200 poses, 10 s NBV budget):
  - `live_binning`: 19.1 → **6.5 ms/step**;
  - NBV loop: 125 → **111 s**.
  - Final `bin_counts`, all `sparse_bin_updates` rows and all NBV goal sequences are identical to the previous
    run in all 20 envs.

## 2026-11-03: Bare `return` at the end of functions that return nothing

- Style: every function that returns nothing ends with a bare `return`. Added to 138 functions across 37 project
  files (`scripts/`, `source/`, `tests/`). Functions that return values, generators, stubs and functions ending
  in `raise` are excluded.
- Left untouched: Isaac Lab template scripts (`scripts/skrl/*`, `random_agent.py`, `zero_agent.py`,
  `list_envs.py`, `ui_extension_example.py`) and older code (`controllers/limit_aware_ik.py`,
  `scripts/check_usda.py`). The Isaac Lab sources are untouched. 104 tests pass.

## 2026-11-03: Buffered sparse-bin logging

- `EvaluationDataLogger.save_sparse_bin_counts` now buffers rows per env and writes them when an env's buffer
  reaches a chunk (`sparse_bin_count_chunk_steps`, ~52k rows), or on `last_obs`. This is the same pattern as
  timestamps, poses and joints. It used to open the h5 file and resize every env's dataset on every step.
  - All envs' updates now come to the CPU in one transfer per step, instead of 4 per env.
  - The file layout is unchanged.
- New test `test_sparse_bin_counts_buffered_writes_match_step_by_step`: the rows and their per-env order match
  step-by-step writes, with flushes mid-run and at `last_obs`, including an env with no updates. 104 tests pass.
- **Measured** (20 envs, 200 poses, 10 s NBV budget):
  - `log_sparse_bins`: 54.0 → **1.07 ms/step**;
  - NBV loop: 176 → **125 s**.
  - Replaying `sparse_bin_updates` reproduces the final `bin_counts` exactly in all 20 envs (124k rows), and
    timestamps are in order.
- The NBV loop is now `env_step` 57% (camera render, mostly instance segmentation), `live_binning` 18.5%,
  `assign_goals` 15%, `coverage` 6.5%.

## 2026-11-03: Nonzero exit on failure in the remaining scripts

- `run_nbv.py`, `run_data_capture.py`, `run_joint_state_collection.py`, `view_robot.py`, `convert_usd.py` and
  `list_envs.py` now use the same `__main__` block as `evaluate_rig.py`: print the traceback and call
  `simulation_app.close(exit_code=1)` on failure.
  - `list_envs.py` used to re-raise inside `try`, but `close()` in `finally` ended the process with code 0
    first.
- Verified: `run_data_capture.py` and `run_nbv.py` exit 1 when forced to fail.
- Found while testing, not fixed:
  - `run_nbv.py` and `run_data_capture.py` import `scripts.utils.pose_generator`, which only resolves with the
    project root on `PYTHONPATH` (`evaluate_rig.py` imports `utils.pose_generator`);
  - `run_nbv.py:75` raises a bare `FileNotFoundError` with no message;
  - the first `run_data_capture.py` attempt segfaulted (exit 139) during Kit startup in the telemetry plugin,
    before any project code ran. It did not recur in 3 more runs.

## 2026-11-03: Failed runs exit nonzero; 4-sensor scaling test

- `SimulationApp.close()` ends the process with code 0 unless it is given `exit_code`, so failures used to look
  like success. Now:
  - `evaluate_rig.py` and `benchmarks/camera_render_bench.py` print the traceback and call
    `simulation_app.close(exit_code=1)` on failure. `evaluate_rig.py` still writes `status: failed` to
    `metrics.json`.
  - `moo/evaluators.py`: a nonzero exit marks the evaluation failed even if `metrics.json` says `ok`.
  - Verified: a missing rig yaml exits 1 for both scripts.
- **4 sensors at 20 envs (80 tiles):** instance-seg extra cost is 216 ms with all trees and 92 ms with 19 trees
  deactivated. The per-tile model predicted 219 and 98 ms, so the cost is per tile (sensor × env), not per env.

## 2026-11-03: What instance-segmentation cost scales with (experiments, no code changes)

- Tree USD (`lpy_envy_00000_uv.usda`): 1888 Xforms and 1887 meshes. There are no empty or degenerate meshes, no
  Xforms without geometry, and no invisible prims. Every part carries `SemanticsLabelsAPI:class`. Nothing to prune.
- Instance-seg cost (`render_pump`, with minus without), 20 envs × 8 sensors:

  | stage | extra ms |
  |---|---|
  | 20 trees (default) | ~430 |
  | 19 trees made invisible | ~436 (unchanged) |
  | 19 trees deactivated (`SetActive(False)`) | ~197 |

- Fit over all runs (including the 5/10/20-env runs): extra ≈ 1.15 ms per tile + 0.042 ms per tile per 1000
  labelled prims on the stage. Visibility does not matter; being on the stage does.
- `semantic_filter` (`SyntheticData.set_instance_mapping_semantic_filter`, e.g. `"class:trunk"`) had no effect on
  timing or on `idToLabels` with `instance_segmentation_fast`. It is a single stage-wide setting anyway. Each
  sensor is one tiled render product covering all envs, so there is no per-env filter to set.

## 2026-11-03: Kit profiler trace of instance segmentation (no code changes)

- Captured with Kit's CPU profiler (`--kit_args "--/app/profilerBackend=cpu --/app/profileFromStart=1
  --/profiler/gpu=true --/plugins/carb.profiler-cpu.plugin/saveProfile=1 ...filePath=<out>.json"`). Named
  `carb.profiler.begin/end` zones mark each timed update. The trace is ~1.2 GB for a 25-update run.
- **With instance seg (20 envs × 8 sensors of 8×8 px), per update:**
  - inside `SceneRenderer-rtx: render`, the main thread has 8 serial ~25 ms blocks (one per render product) with
    no child zones: ~230 ms;
  - after the render, one `CUDA submit` runs 8 serial `CUDA command`s of ~22–38 ms on one worker thread:
    ~206 ms.
  - Without instance seg, the same render call is 8.5 ms and the CUDA work is 0.6 ms.
- `--/profiler/gpu=true` recorded no GPU kernel zones, so the trace cannot name the kernels. That needs Nsight
  Systems, which is not installed.
- **Scaling** (`render_pump` with minus without instance seg): 5 envs 69 ms, 10 envs 157 ms, 20 envs 427 ms. That
  is 14 → 16 → 21 ms per env, so the cost grows faster than linearly.
  - It is not pixel-bound: each sensor renders only 1280 px (8×8 × 20 tiles).
  - Hypothesis (unconfirmed): each render product's segmentation pass handles every instance in the stage, so the
    cost goes as tiles × total instances ∝ envs².

## 2026-11-03: Camera benchmark phase split

- `scripts/benchmarks/camera_render_bench.py` times each forced camera update in three phases:
  - `render_pump`: `ensure_isaac_rtx_render_update` → `app.update()`. This covers the RTX render plus Replicator's
    annotator graph for all render products. It runs once per physics step, on the first camera.
  - `get_data/<type>`: each annotator's `get_data()`.
  - `copy`: the remainder (Isaac Lab's untiling / clipping kernels).
- Exceptions are now printed. `simulation_app.close()` in `finally` exits with code 0 before Python prints the
  traceback, so a failed run used to look like success with no output.
- **Measured** (20 envs × 8 sensors, new trees, per update):

  | phase | with `instance_segmentation` | without |
  |---|---|---|
  | `render_pump` | 466 ms | 27 ms |
  | `get_data/instance_segmentation` | 2.6 ms | — |
  | `get_data` (other types) | ~2 ms each | ~2 ms each |
  | `copy` | 12 ms | 8 ms |
  | total | 487 ms | 41 ms |

- **Correction:** earlier entries said the cost was inside `annotator.get_data()`. It is not: `get_data()` costs
  2.6 ms. All the extra time is inside `app.update()`. This split cannot tell whether it is RTX producing the
  instance AOV or Replicator's segmentation post-processing.
- Isaac Lab's `Camera` already renders one tiled render product per sensor (`rep.create.render_product_tiled`), not
  one per env. Its `"instance_segmentation"` key maps to Replicator's `instance_segmentation_fast`.

## 2026-10-29: Incremental render-id table

- New `nbv/render_ids.py`, `RenderIdTable`: table 2 (render id → prim path) plus its lookup into table 1 (custom id),
  grown incrementally instead of rebuilt.
  - `update(id_to_labels)` processes only keys not seen before. It writes them into a growing int64 LUT
    (render id → custom id, render id → env) on the target device.
  - `env_lut(i)` is cached and invalidated only when new ids arrive.
  - A render id that changes prim raises `RenderIdConflictError`. New ids are always checked; all ids in the
    frame are checked every 100th update.
- `nbv.py`:
  - The stored (h5) and live paths both use `RenderIdTable`.
  - Removed: `_build_render_id_lut`, `render_id_to_prim_path`, `_SKIP_INSTANCE_LABELS`.
  - Stored labels are added one env at a time, so a cross-env id collision raises instead of overwriting silently.
- `capture_data_logger.py`:
  - `labels_dict` replaced by a `RenderIdTable`, and `save_labels_dict` writes `env_labels(i)` per env;
  - stray `from turtle import update` removed.
- Tests:
  - `conftest.write_capture` now uses stage-unique render ids (`ENV_ID_OFFSET`), as Replicator does; the old
    fixture reused ids across envs.
  - New `tests/test_render_ids.py`. 102 tests pass.
- **Correction:** the per-frame `idToLabels` holds only the ids visible in that frame, so it was always small. The
  waste was the per-step LUT tensor allocation, not a large dict.
- **Measured** (20 envs, 200 poses, 10 s NBV budget):
  - `live_binning`: 17.85 → 15.45 ms/step;
  - `log_observations`: 30.55 → 29.13 ms/pose.
  - A small gain, as expected. The rest of the NBV loop is unchanged: `env_step` 39%, `log_sparse_bins` 37%.

## 2026-10-29: Rendering experiments; `--print-coverage`; camera benchmark

- `evaluate_rig.py`:
  - `--quiet` replaced by `--print-coverage` (off by default). `--verbose` is taken by Isaac Lab's `AppLauncher`
    (Kit logging) and conflicted.
  - The per-pose `time.sleep(0.01)` in capture is removed (~42 s per 4200-pose capture). The one-off 5 s settle
    sleep in setup remains (wall-clock only; it does not advance the sim).
  - `SubprocessEvaluator` no longer passes `--quiet`.
- `generate_rig.py`:
  - global illumination off;
  - `semantic_segmentation` dropped from the camera data types (unused; the class comes from instance prim paths);
  - data types in `CAMERA_DATA_TYPES`, overridable via the `SL_CAMERA_DATA_TYPES` env var for benchmarking only.
- `capture_data_logger.py`: semantic segmentation removed (buffers, dataset, labels, `trees/semantic_labels`).
- **Measured (20 envs, profile):** GI off and no semantic segmentation changed nothing measurable (render 554 → 551
  ms/pose); the renderer already skips color rendering without an `rgb` output. Capture is 0.622 → 0.602 s/pose
  (the sleep).
  - Outputs are unchanged: albedo, depth and normals are bit-identical; coverage is identical in all 20 envs.
  - Instance ids differ between launches (91% identical) but map to the same instances: render ids are stable only
    within a launch.
- New `scripts/benchmarks/camera_render_bench.py`: times forced camera updates per sensor for a given
  `SL_CAMERA_DATA_TYPES`. **At 20 envs × 8 sensors, per update:**
  - albedo + depth + normals + `instance_segmentation`: **408 ms**
  - albedo + depth + normals: **36 ms**
  - depth only: 32 ms
  - with `instance_id_segmentation_fast`: 745 ms
  - **The instance-segmentation annotator is ~90% of the camera cost.** It lives inside Replicator's
    `annotator.get_data()`, which returns `idToLabels` for ~40k labelled prims every frame.

## 2026-10-29: Profiling (`evaluate_rig.py --profile`)

- New `scripts/utils/profiling.py` `LapTimer`: `start()` / `lap(name)` per loop iteration. It synchronizes CUDA at
  boundaries so GPU time lands in the section that launched it; a no-op unless enabled.
- `evaluate_rig.py --profile`: laps in the capture loop (8 sections) and the NBV loop (10 sections). It prints
  `[PROFILE]` tables and saves `profile/capture/*_s` and `profile/nbv/*_s` in `timing`.
  - Note: the user set `--quiet` to `default=True`; with `store_true` it can no longer be switched off from the CLI.
- **Profile, 20 envs, 8 sensors, 200 poses, 10 s NBV, laptop RTX 5060:**
  - Capture, 0.62 s/pose: `scene_update_render` 554 ms (89.7%), `log_observations` 36 ms (5.9%; gzip is not
    the bottleneck), `sleep(0.01)` 10 ms (1.7%; 42 s per 4200-pose capture).
  - NBV, 172 ms/step: `env_step` 75.5 ms (44%), `log_sparse_bins` 56.8 ms (33%; opens the h5 every step),
    `live_binning` 18.0 ms (10.5%), `assign_goals` 13.9 ms (8.1%), `coverage` 5.8 ms (3.4%).
- Root causes found:
  - `render_interval = decimation = 1` renders every 120 Hz physics step, while the cameras read at 15 Hz, so 7/8 of
    NBV renders are discarded.
  - The camera renderer has `enable_global_illumination=True`, although none of albedo, depth, normals or instance
    ids depend on lighting.
  - `semantic_segmentation` is rendered but unused.

## 2026-10-29: NSGA progress bar, normalized hypervolume, best rig in the summary

- `evaluate_rig.py`: with `--out-dir`, writes `progress.json` atomically:
  - `{"phase": "capture", "done", "total"}` every 10 poses;
  - `{"phase": "nbv", "t", "budget", "active_envs"}` every ~1 s of NBV sim time.
- New `scripts/moo/progress.py` `GenerationProgress`: a tqdm bar per generation (one unit per rig).
  - A running rig counts by its `progress.json`: capture fills its first 40% (`CAPTURE_SHARE`), NBV the rest.
  - Polled every 2 s, so the bar and ETA move within long rigs.
  - The text after the bar shows counts (ok / failed / infeasible / cached), each running rig's phase, and the best
    coverage so far in the generation, with its rig_id.
- `SensorRigProblem(progress=...)`: `evaluate()` wraps each generation's batch in the bar, and rigs report
  running / done. `progress` is excluded from pickling and reattached via `attach()`.
- `CheckpointCallback`:
  - prints HV **normalized** to [0, 1]: HV divided by the volume of the box between the ideal point (−1, 0, 0) and
    the reference point (0, 2T, max cost). That is a constant per run, so normalized values stay comparable across
    generations.
  - prints the number of feasible rigs, and the best-coverage rig's id and eval directory.
  - `progress.csv` gains `hv_normalized` and `best_rig` (the raw `hypervolume` is kept).
- `run_nsga2.py --no-progress` disables the bar.
- Verified on a real 2-rig run: the bar advanced through `capture 30/200 → 50/200`, then `NBV 0 → 10/10 s`, with an
  ETA.
- Tests: new `tests/test_progress.py` (94 total).

## 2026-10-28: `--num-envs` fix; NSGA failure handling

- **Bug fix, `--num-envs` other than 2 always failed.** `SensorLearningEnvCfg` had its own `num_envs = 2` field,
  separate from `scene.num_envs`. `parse_env_cfg(num_envs=...)` only sets the scene's count.
  - `trial_setup.get_tree_metadata` built per-env maps from the stale value: `KeyError: 'env_2'`. This failed all
    45 simulated rigs of the user's run `nsga_20261028_154845` (20 envs).
  - `SensorLearningEnv` sized the DiffIK controller from it too.
  - The duplicate field is removed; both places now use `env.num_envs` (= `scene.num_envs`).
- Verified: `evaluate_rig.py --num-envs 20` (200 poses, 10 s, test_rig0) completes on the 8 GB laptop GPU. Coverage
  0.052–0.086 across the 20 trees.
  - Timing vs 2 envs: capture 0.609 vs 0.089 s/pose; NBV real-time factor 0.046 vs 0.30.
  - Extrapolated full evaluation (4200 poses, 180 s): ~43 + 65 min ≈ 1.8 h per rig.
- `RunDir` no longer reuses `failed` rows after a restart (the cause may be fixed); `ok` and `infeasible` rows are
  still cached.
- `SensorRigProblem(max_consecutive_failures=5)` / `run_nsga2.py --max-consecutive-failures`: stops the run with the
  last error and a `--resume` hint after N simulation failures in a row (infeasible rigs don't count).
- Tests: consecutive-failure stop; failed rigs retried after restart (92 total).

## 2026-10-28: NSGA-II steps 3–5 (problem, operators, checkpointing, CLI)

- `scripts/moo/objectives.py`:
  - `objectives_from_metrics`: F = [−mean coverage, mean time objective, cost], plus summary stats.
  - `time_objective`: time to reference, or T·(1 + (c_ref − c_final)/c_ref) if not reached.
  - `placeholder_objectives` = [0, 2T, cost] for rigs that are not simulated or that fail.
- `scripts/moo/evaluators.py`:
  - `SubprocessEvaluator` runs one `evaluate_rig.py` per rig with `--coverage-target none --out-dir ... --quiet`,
    under `CUDA_VISIBLE_DEVICES` from a GPU-slot queue, with an optional timeout. Its log goes to
    `evals/<rig_id>/sim.log`.
  - `SyntheticEvaluator` (for `--dry-run`).
- `scripts/moo/run_dir.py`: `RunDir` (run layout, thread-safe `index.csv` cache) and `new_run_id`.
- `scripts/moo/operators.py`:
  - `RigSampling`: seeds first, then uniform random.
  - `RigCrossover`: uniform per gene. This replaces the planned SBX, since there are only 5–20 values per gene.
  - `RigMutation`: platform genes ±1 (count ±2 at times); model genes random-reset with p = 1/n; always changes
    the rig.
  - `RigRepair`: round and clip.
  - `RigDuplicateElimination`: canonical genome.
- `scripts/moo/sensor_cfg_problem.py` rewritten as `SensorRigProblem` (`ElementwiseProblem`, int genome, 3
  objectives, 2 constraints: `G_spacing`, `G_failed`):
  - infeasible rigs are never simulated;
  - concurrent duplicate rigs wait for one simulation;
  - runtime parts are excluded from pickling and reattached with `attach()`.
- `scripts/moo/callbacks.py`: `CheckpointCallback`. Per generation it writes `population.csv` (rank, crowding,
  Pareto flag), appends `progress.csv` (hypervolume with ref point [0, 2T, max cost]), sets
  `problem.generation`, and writes `checkpoint.pkl` atomically. `load_checkpoint` adds the `n_iter` increment
  pymoo performs after the callback, so resumed runs continue with the next generation (a bug found in the dry
  run).
- `scripts/moo/rig_codec.py`: `genome_from_rig_yaml` seeds hand-written rigs (`test_rig0` → `rig_c33d114b43`: r 0.20,
  colatitude 20°, 8 sensors).
- `scripts/run_nsga2.py` rewritten as the CLI:
  - `--pop-size`, `--n-gen`, `--seed`, `--seed-rigs`, `--time-budget-s`, `--reference-coverage`, `--num-envs`,
    `--max-capture-poses`, `--gpus`, `--slots-per-gpu`, `--timeout-s`, `--tag`, `--runs-dir`, `--resume`,
    `--dry-run`.
  - Writes `run.yaml` (settings, git hash, search space, catalog snapshot, resume log) and `pareto.csv`.
- Tests: `test_nsga_problem.py` (13: objectives, cache, infeasible/failed rigs, persistence, pickling, operators,
  NSGA2 serial and threaded) and `test_run_nsga2.py` (dry run, checkpoint, resume) (90 total).
- A dry run during development accidentally wrote `data/runs/nsga_20261028_153450_dryrun`; it was deleted, which
  is why `--runs-dir` exists.
- `scripts/RUNNING.md`: NSGA-II section.
- **Real smoke run** (pop 4, 1 generation, 200 capture poses, 10 s budget, 2 envs, laptop GPU), all 4 rigs
  through real `evaluate_rig.py` subprocesses:
  - seeded test_rig0 (8 sensors): coverage 0.050, 64 s wall;
  - 1 sensor: coverage 0.005, 34 s;
  - 19 sensors: coverage 0.108, 111 s;
  - 1 rig infeasible (4 sensors on a 10° cap): not simulated.
  - Per-rig cost scales with sensor count: capture 0.037 → 0.172 s/pose and NBV real-time factor 0.64 → 0.17 from
    1 → 19 sensors.

## 2026-10-28: NSGA-II steps 1–2 (rig codec, single-rig evaluation script)

- pymoo 0.6.2 and dill 0.4.1 installed into the IsaacLab venv.
- **Step 1:** new `scripts/moo/rig_codec.py`, standalone (no Isaac Sim):
  - `SearchSpace` (from yaml; the digest goes into rig ids);
  - `SensorCatalog` (`cost`, `footprint`, which raises if `dimensions` x/y are missing or the yaml is empty);
  - `Genome` `[radius_idx, colat_idx, n_sensors, model_0..model_{max_total-1}]`;
  - `rig_id` (`rig_` + 10 hex of the SHA-1 of the canonical genome and the search-space digest);
  - `decode` (runs the package's Lloyd generator, loaded by path with RigGenerator's arguments; spacing
    feasibility: centers ≥ the mean of the footprint diagonals);
  - `rig_yaml_dict` / `write_rig_yaml` (sensors in Lloyd site order, named `<model>_s<site:02d>`, plus
    genome / derived metadata).
  - `scripts/moo/config/spherical_search_space.yaml` rewritten:
    - `radii_m` [0.10 … 0.30], `colatitudes_deg` [10 … 60];
    - allowed `vl53l8cx`, `max_total` 20;
    - `tolerance: 1.0e-6` (PyYAML read `1e-6` as a string).
  - Tests: `tests/test_rig_codec.py` (9).
- **Step 2:**
  - `scripts/run_sensor_learning.py` renamed to **`scripts/evaluate_rig.py`** (`git mv`): it evaluates one rig in
    one Isaac Sim process.
  - Flags now use hyphens: `--rig-yaml-path`, `--num-envs`, `--disable-fabric`, `--max-capture-poses`,
    `--max-nbv-time-s`.
  - New flags:
    - `--coverage-target <float|none>` (default 0.5; `none` disables only that termination condition);
    - `--reference-coverage` (0.4);
    - `--out-dir` (writes `capture.h5`, `nbv.h5` and `metrics.json` there).
  - `metrics.json` holds raw per-env results for the optimizer: termination row, time / path to reference, total
    path, total and per-class coverage (≥1/≥5), extent, rig summary, config and timing. On an exception it is
    written with `status: failed`, the error, an `out_of_memory` flag and the traceback.
  - `scripts/sim_utils/sim_worker.py` (empty scaffold) removed; `evaluate_rig.py` is the subprocess entry point.
- `generate_rig.RigGenerator.generate_eef_layout` keeps the rig yaml's order for optical sensors (it grouped
  cameras before ToFs), so sensor i sits on layout site i. It raises if the layout site count ≠ sensor count.
- `nbv/termination.py`: `coverage_target` may be `None`.
- New `nbv/reference_coverage.py`: `ReferenceCoverageTracker`, which records per env the first time and path to
  the reference coverage, and the path length accumulated while active.
- Loggers: `CaptureDataLogger(file_path=...)` and `EvaluationDataLogger(file_path=...)`.
  `save_termination` stores `None` config values as `"none"` (a sim run crashed on this; caught by the new
  failure path).
- `nbv_run_plots`: finds `capture.h5` next to an `nbv.h5`; flag `--path_dt` renamed to `--path-dt`.
- Verified in sim (200 poses, 10 s, `--coverage-target none --out-dir`): both envs ran to `TIME_BUDGET`;
  `metrics.json` is complete; the plot tool renders the eval directory.
- New `scripts/RUNNING.md` (Claude's run notes; `RUN_HPC.md` is the user's and untouched).
- Tests: also `test_reference_coverage.py`, termination with the target disabled, logger `None` attrs
  (76 total).

## 2026-10-28: Tree marker in the EEF path plot; backward-compatibility code removed

- `nbv_run_plots.eef_path_figure`: each env's tree is marked at its base with a vertical line along the trunk axis
  (brown), toggled with its env in the dropdown. Its position is `scene_frames/env_origins + trees/env_i.position −
  scene_frames/robot_base_pose_w[:3]`, the EEF path's frame. `NBVRun.tree_positions_b` added.
- Backward compatibility with older runs removed (decision: no data to preserve while developing):
  - `nbv/nbv.py`: the `albedo` → lit `rgb` fallback and its warning (`_stored_uv_color_key`) are gone, for both
    stored and live data. `_UV_COLOR_KEY = "albedo"` is required. `pose_w_convention` is required (no default
    to `world`).
  - `nbv_run_plots.py`: `termination`, `scene_frames` and the `instance_extent` attrs are required. Files without
    them raise `KeyError`; runs before `SL-PDC_20261028_132532` no longer plot.
  - Tests: the legacy-rgb test is removed. The convention test uses explicit `"world"` instead of a missing attr.
    The plot fixture writes termination, coverage config, scene frames and the tree position (64 total).

## 2026-10-28: Log env origins and robot base pose

- `CaptureDataLogger.save_scene_frames()` and `EvaluationDataLogger.save_scene_frames()` write a
  `scene_frames` group:
  - `env_origins` (n_envs, 3), the world origin of each env (`scene.env_origins`);
  - `robot_base_pose_w` (n_envs, 7), the robot root pose in world, quaternion xyzw (attr `quaternion_order`).
  - Re-saving overwrites.
- `scripts/run_sensor_learning.py` saves them to the capture file after the tree metadata, and to the evaluation
  file at NBV setup.
- With these, logged poses can be related: tree world pose = env origin + `trees/env_i` (position, orientation);
  EEF world position = evaluation `pose` position + base position. Only new runs have them.
- Tests: new `tests/test_loggers.py` (both loggers; 64 total).

## 2026-10-28: 3D EEF path plot

- `scripts/data_utils/plot/nbv_run_plots.py`:
  - New `eef_path_figure(run, dt=0.05)`, added as the third figure in the report. It shows the EEF path in the
    robot base frame, colored by NBV time (Viridis, one shared scale across envs), with:
    - goal markers colored by assignment time;
    - start (diamond) and stop (x) markers, the stop labelled with the termination reason.
  - Each path is cut at its env's stop time and downsampled to one point per `dt` (`--path_dt`, default 0.05 s).
  - A dropdown selects one env or "all envs" (all share the base frame); it opens on env_0.
  - `NBVRun.goal_poses` added (goal poses from `nbv_goal`).
- The 3D *bin* plot stays paused until the tree UV bugs are resolved upstream.
- Tests: `test_eef_path_is_cut_at_stop_time_and_downsampled` (62 total).

## 2026-10-28: Plot module is runnable

- The CLI (`resolve_eval_path`, `main`) moved into `scripts/data_utils/plot/nbv_run_plots.py`, which now has an
  `if __name__ == "__main__"` guard. `scripts/plot_nbv_run.py` is a thin wrapper around it. Both
  `python scripts/plot_nbv_run.py` and `python scripts/data_utils/plot/nbv_run_plots.py` work.
- `--show` warns if no browser could be opened.
- Line styling: per-env lines unchanged (opacity 0.75, width 1.5); the mean is semi-transparent (opacity 0.5,
  width 3); stop-time lines are opaque. The env palette is now `Dark24` (24 colors), so ~20 envs don't repeat.
  These are module constants `ENV_LINE`, `MEAN_LINE`, `STOP_LINE` and `ENV_COLORS`.

## 2026-10-28: Post-run plots, run timer, `--quiet`

- New `nbv/coverage_metrics.py`, depending only on torch and dataclasses.
  - It holds `INSTANCE_CLASSES`, `instance_class`, `CoverageConfig`, `class_ids_from_prim_map`,
    `per_class_values`, `instance_coverage`, `instance_extent_per_instance` and `instance_extent`, all operating on
    a counts tensor plus class ids.
  - `NBVEvaluator` delegates to it, so behaviour is unchanged. `nbv.py` re-exports `INSTANCE_CLASSES`,
    `CoverageConfig` and `instance_class`.
  - Code outside Isaac Sim (plots, later the optimizer) loads the file by path, because the package `__init__`
    needs Kit.
- New `scripts/plot_nbv_run.py`: `--eval <path | datetime id>` (default: newest), plus `--capture`, `--dt`,
  `--out` and `--show`. It writes one standalone HTML report to `data/plots/<eval name>.html`.
- New `scripts/data_utils/plot/nbv_run_plots.py`:
  - `load_run` reads the evaluation h5 plus the instance → class map from the matching capture h5.
  - `coverage_over_time` replays `sparse_bin_updates` every `dt` seconds through `coverage_metrics`.
  - `movement_over_time` gives cumulative path length, rotation and goals assigned.
  - Two figures:
    - a coverage grid: rows are instances seen, length, theta and continuous; columns are trunk, branch, spur and
      total;
    - a movement row.
  - Both show per-env lines (thin), the mean over envs (thick black), solid / dashed for ≥1 / ≥5 hits, and dotted
    lines at each env's stop time, labelled with its termination reason.
  - The coverage config is read back from the file's `instance_extent` attrs.
  - Verified on `SL-PDC_20261028_114336`: the replayed final values match the saved `termination.final_coverage`,
    `instance_coverage` and `instance_extent` exactly.
- `scripts/run_sensor_learning.py`:
  - Wall-clock timer: setup / capture (and s/pose) / NBV (and real-time factor) / total, printed as `[TIMER]`.
    It is saved to the evaluation h5 `timing` attrs (with `nbv_sim_time_s`, `n_capture_poses`, `quiet`).
  - `--quiet` skips the per-step bin / instance / extent printouts and their computation. The termination
    coverage is still computed.
- `scripts/data_utils/evaluation_data_logger.py`: `save_run_timing()`.
- `.claude/launch.json`: a `nbv-plots` static server (`python3 -m http.server 8765 --directory data/plots`), used
  to preview reports in the desktop app's browser pane.
- Tests: new `tests/test_nbv_run_plots.py`, covering the standalone import with no Omniverse modules, the replay
  over time with out-of-order updates, and movement (61 total).

## 2026-10-28: Per-env termination

- New `nbv/termination.py`:
  - `TerminationReason` (IntEnum): `RUNNING`, `COVERAGE_TARGET`, `TIME_BUDGET`, `GOAL_BUDGET`,
    `PREDICTED_GAIN_FLOOR`, `PLATEAU`, `CANDIDATES_EXHAUSTED`, `UNREACHABLE_GOALS`.
  - `TerminationConfig` with the agreed values:
    - coverage target: total instances with ≥5 hits ≥ 0.5;
    - 180 s of NBV sim time; 300 goals;
    - predicted-gain floor at 1% of the first goal's best score;
    - plateau: < 0.005 gain over 20 goals;
    - 1.0 m maximum search radius;
    - 5 s goal timeout, ending the env after 3 consecutive or 10 total timeouts.
  - `TerminationTracker`: per-env state. Events: `update` (coverage target, time budget), `on_goal_assigned`
    (gain floor, goal budget), `on_goal_reached` (plateau), `goal_timed_out` / `on_goal_timeout`. Also `summary()`.
    The first reason is kept.
- `nbv/nbv.py`:
  - `get_candidate_pose_idxs(curr_poses, env_ids, visited, max_radius)`: a per-env candidate search that excludes
    visited and skipped poses and grows the radius per env. It returns the exhausted envs instead of raising.
    It fixes `get_closest_pose_idxs` growing the radius until *any* env had a pose, which led to
    `ValueError("no unseen_closes_idxs")`.
  - `compute_env_info_gain_from_pose_idxs(..., return_scores=True)` also returns the best predicted score per env.
- `scripts/run_sensor_learning.py`:
  - One `assign_goals()` for the initial and later goals. This fixes the initial-goal double indexing; the old
    `seen_pose_idxs` / `current_poses` bookkeeping is replaced by a `visited` (n_envs, n_poses) mask.
  - Finished envs hold their current EEF pose (`hold_pose`) and are excluded from binning. Goal-reached checks
    run only for active envs. The run ends once every env has stopped.
  - The initial goals are logged at the current sim time (they were logged at t = 0, which showed up as a ~35 s gap).
  - `--max_nbv_steps` is replaced by `--max_nbv_time_s`, which overrides `TerminationConfig.max_sim_time_s`.
  - Prints each env's stop reason at the end.
- `scripts/data_utils/evaluation_data_logger.py`: `save_termination()` writes a `termination` table, one dataset
  per column (`env_id, reason, reason_name, t_end, step_end, n_goals, n_goals_reached, n_timeouts,
  final_coverage`). Attrs hold `reason_<code>` names and `config/<field>` values. Times are NBV-relative.
- Tests: new `tests/test_termination.py`, covering every reason, per-env independence, the candidate search and
  score return (58 total).
- **Bug fix, capture file naming race:**
  - `CaptureDataLogger` named its file from its own `datetime.now()`, while the script looked the file up by
    `trial_metadata["datetime_id"]`, created moments earlier. When the two fell in different seconds, the NBV
    phase raised `FileNotFoundError` (seen 2026-10-28: SL-PDC_..._113504 vs ..._113505).
  - `CaptureDataLogger(datetime_id=...)` now takes the trial's id, and the script reads the path from
    `cdlog.datafile_path`.
- Verified in sim (200 capture poses, `--max_nbv_time_s 20`): both envs stopped with `TIME_BUDGET` at 20 s
  (26/27 and 31/32 goals, coverage 0.092 / 0.089). The `termination` table, instance coverage, extent and bin
  counts are all saved. With 40 capture poses, both envs stopped at t = 0 with `CANDIDATES_EXHAUSTED`, which is
  correct: the first 40 grid poses are all > 1 m from the start pose. On the full grid the nearest is 0.23 m away.

## 2026-10-27: Per-class gap defaults

- `CoverageConfig.continuity_max_gap_bins` now defaults to `{"trunk": 2, "branch": 2, "spur": 4}`, chosen as
  physical break sizes:
  - spur ~10 cm → 0.5 cm/bin, a 2 cm break → 4 bins;
  - branch ~50 cm → 2.5 cm/bin, a 5 cm break → 2 bins.
  - L stays 0.5 for all classes.
- On `SL-PDC_20261026_213705` (env_0), spur continuity rises from 0.155 to 0.221 (k = 1) and from 0.013 to 0.023
  (k = 5); branch and trunk are unchanged.
- Tests: the definition-example test now uses a 5-bin spur gap; added boundary tests for each class default
  (47 total).

## 2026-10-27: Instance extent: length/theta coverage and continuity

- `nbv/nbv.py`:
  - `CoverageConfig` gains `continuity_min_length_frac` ("L", 0.5) and `continuity_max_gap_bins` ("g", 2).
  - `NBVEvaluator.instance_extent_per_instance(env, k)` returns, per instance at hit threshold k:
    - `length_coverage`: fraction of the 20 length bins with ≥ k hits summed over theta.
    - `theta_coverage`: fraction of the 36 theta bins with ≥ k hits summed over length.
    - `longest_gap`: the longest run of consecutive unhit length bins, including runs at either end (= 20 if
      unseen).
    - `continuous`: `length_coverage ≥ L` and `longest_gap ≤ g`.
  - `NBVEvaluator.instance_extent(min_hits=None)` returns per class plus total, at each k: those values averaged
    over **all** instances (unseen ones count as 0); `continuous` becomes a fraction.
- `scripts/data_utils/evaluation_data_logger.py`: `save_instance_extent()` writes:
  - `instance_extent/<env>/<class>/ge_<k>` attrs (class means);
  - `instance_extent/<env>/per_instance/ge_<k>/{length_coverage, theta_coverage, longest_gap, continuous}`
    datasets, plus `per_instance/class_id`;
  - the config and class names as root attrs.
- `scripts/run_sensor_learning.py`: prints `extent (len, theta, continuous)` per env each step, and saves the
  extent with the final bin counts.
- On `SL-PDC_20261026_213705` (env_0, k = 1 / k = 5), as (len, theta, continuous):
  - trunk: (0.95, 0.89, 1.0) / (0.95, 0.86, 1.0)
  - branch: (0.13, 0.07, 0.03) / (0.02, 0.01, 0.01)
  - spur: (0.26, 0.13, 0.16) / (0.04, 0.02, 0.01)
- Tests: 3 extent tests in `tests/test_instance_coverage.py` (40 total).
- Per-class thresholds: `continuity_min_length_frac` (L) and `continuity_max_gap_bins` (g) accept a scalar (all
  classes) or a dict keyed by class, with an optional `"default"` key. Missing classes and unknown instances fall
  back to 0.5 / 2. Defaults are unchanged. The logger flattens dicts to `<name>/<class>` attrs. One more test (41
  total).

## 2026-10-26: Instance-level coverage (plan Q-J)

- `nbv/nbv.py`:
  - `INSTANCE_CLASSES = ("trunk", "branch", "spur")` and `instance_class(prim_path)`: the class the leaf prim name
    starts with (longest match). This is the same rule as `scripts/moo/instance_parser.parse_instance`; a test
    keeps them in sync, because the optimizer can't import the package outside Isaac Sim.
  - NBV semantic weights use it too. They previously matched substrings of the full path; the result is the same
    on current prim names.
  - `CoverageConfig(instance_min_hits=(1, 5))`, passed to `NBVEvaluator(coverage_config=...)`.
  - `NBVEvaluator.instance_class_ids[env]`: per custom id, an index into `INSTANCE_CLASSES` (-1 = unknown).
  - `NBVEvaluator.instance_coverage(min_hits=None)` returns
    `{env: {trunk|branch|spur|total: {"n_instances", "seen": {k: fraction}}}}`. An instance is seen at k once it
    has ≥ k hits summed over all its bins.
- `scripts/data_utils/evaluation_data_logger.py`: `save_instance_coverage()` writes
  `instance_coverage/<env>/<class>` attrs `n_instances` and `seen_ge_<k>`.
- `scripts/run_sensor_learning.py`:
  - prints instance coverage per env each step, next to the existing bin print;
  - saves it to the evaluation h5 with the final bin counts.
- Check on `SL-PDC_20261026_174422` (final counts): env_0 is trunk 1.0/1.0, branch 0.42/0.16, spur 0.62/0.34,
  total 0.56/0.28 (≥1 / ≥5 hits).
- Tests: new `tests/test_instance_coverage.py`, covering classifier parity with `instance_parser` and per-class
  and total fractions (37 tests total).

## 2026-10-26: NBV step budget

- **Bug fix, `scripts/run_sensor_learning.py`:** `--max_nbv_steps` was compared with `common_step_counter`, which
  keeps counting from the capture pass (4200 steps ≈ 35 s). The NBV in `SL-PDC_20261026_174422` therefore ran
  48 s instead of 83 s. The budget now counts from `nbv_start_step`. Logged timestamps are unchanged (still
  absolute sim time).

## 2026-10-26: Simulation bug fixes (coverage measurement and NBV motion)

- **Bug fix, NBV never moved the robot (`scripts/run_sensor_learning.py`).**
  - After capture the script set `robot.sim_state = "evaluate"`, an attribute on the `Articulation` that
    nothing reads. The env's own `sim_state` stayed `"capture"`, where `_apply_action` is a no-op, so the DiffIK
    controller never ran.
  - This explains the debug run that got one goal per env and stalled ~0.4 m away.
  - Now calls `env.unwrapped.update_sim_state("evaluate")`.
- **Bug fix, UV bins came from the lit RGB render.**
  - `sensor/generate_rig.py`: cameras request `"albedo"` (unlit `DiffuseAlbedoSD`, RGBA uint8; Isaac Sim ≥ 6.0)
    instead of `"rgb"`. Without any color output requested, the renderer also skips color rendering.
  - `scripts/data_utils/capture_data_logger.py`: stores `sensors/<name>/albedo` (uint8, RGB channels) instead of
    `rgb` (float32). That is 4× smaller per pixel.
  - `nbv/nbv.py`:
    - `BinnedTree.rgb_to_bin` (exact-match 256³ LUT, run on the CPU) is replaced by `uv_color_to_bin`, an
      arithmetic decode on the tensor's device: `theta = (R + 0.5)·36/256`, `length = (G + 0.5)·20/256`.
    - It agrees with the old LUT on 82% of colors and is off by one bin elsewhere. Those are colors on region
      edges, where the LUT's choice was arbitrary (last write wins).
    - Colors are always treated as 0–255. The old "max ≤ 1.01 ⇒ multiply by 255" guess could misread dark
      patches.
    - `cv2`/`uv.png` are no longer loaded at runtime.
  - Stored captures read `albedo`, or fall back to `rgb` with a warning (legacy files bin incorrectly).
- **Bug fix, live and predicted binning used different pixel masks.**
  - New module-level `valid_pixel_mask` (depth in `[z_near, z_far)`, incidence ≤ `max_incidence_angle` about
    the convention's optical axis) is used by both paths.
  - Live binning previously only checked `isfinite(depth) & depth > 0`.
  - Live uses `quat_w_ros` and the depth limits from the capture file's sensor attrs.
- **Bug fix, each 15 Hz frame was binned ~8× in the NBV loop.**
  - `update_bin_count_scores_from_observation(..., frames=)` takes each sensor's `Camera.frame` (per-env render
    counter) and skips sensor/env pairs whose counter didn't advance.
  - `run_sensor_learning.py` passes `{name: sensor.frame.torch}`. `frames=None` keeps the old behaviour;
    `scripts/run_nbv.py` still uses it.
- **Capture: forced renders made explicit.**
  - `scene.update(decimation)` (which passes dt = 1 s and worked only because `decimation == 1`) is replaced by
    `scene.update(capture_dt)`, where `capture_dt` is the longest sensor `update_period`.
  - The capture loop now raises if any sensor's frame counter didn't advance for a pose, i.e. it would store a
    stale image.
  - The NBV setup step uses `scene.update(physics_dt)`.
- `run_sensor_learning.py`:
  - `--max_capture_poses N` (debug; the capture file is sized to N poses);
  - `--max_nbv_steps` (default 10,000, previously hard-coded).
- Removed `_prepare_sensor_batch` (its dict-input branch was unused), `_slice_sensor_batch` and
  `_build_sensor_data_for_env`.
- Tests (30 total):
  - `test_binned_tree.py` rewritten for the arithmetic decode, including a full-range regression test.
  - New `test_live_binning.py`: live vs predicted agreement, frame-counter skipping.
  - Legacy-rgb fallback test.
  - `conftest.render_pixels` helper; capture fixtures write `albedo` by default.

## 2026-10-26: Camera optical axis, quaternion audit, tests

- **Bug fix, `nbv/nbv.py`, `_load_masked_sensor_batch`.**
  - The incidence mask took the z axis of the stored sensor quaternion. Captures stored `quat_w_world`, whose
    forward axis is +X, so normals were compared against the camera's *up* vector. On
    `SL-PDC_20261026_134557.h5` it kept ~9% of tree pixels; it now keeps ~53%.
  - The coverage ceiling over all poses went from 4.8% to 8.9% (bins ≥ 1 hit).
  - The optical axis is now chosen from the sensor group attr `pose_w_convention` via `_OPTICAL_AXIS`:
    `ros` → +Z, `opengl` → −Z, `world` → +X. Files without the attr are read as `world` (all existing captures).
- `scripts/data_utils/capture_data_logger.py`: stores `quat_w_ros` in `sensors/<name>/pose_w` (optical axis
  +Z, matching `OffsetCfg.convention = "ros"` in `generate_rig`), and writes `pose_w_convention = "ros"` on each
  sensor group.
- Quaternion audit: everything is (x, y, z, w). Two w-first leftovers fixed:
  - `utils/usd_utils.py`, `load_usd`: no longer reorders to (w, x, y, z) before `sim_utils.create_prim`, which
    takes (x, y, z, w) in Isaac Lab 3. It currently has no callers.
    - `create_prim` itself converts to USD's (w, x, y, z) `Gf.Quatd`, so the old manual swap would have
      reordered twice and authored a wrong `xformOp:orient`.
    - USDA files showing (w, x, y, z) are expected: that is USD's native order, not this project's.
  - `controllers/goal_ik_solver.py`: `math_utils.mat_from_quat` (doesn't exist in Isaac Lab 3) →
    `matrix_from_quat`. Also unused right now.
  - `utils/quaternion_utils.py` still has `xyzw_to_wxyz` / `wxyz_to_xyzw` helpers. They are only referenced
    from commented-out code; left in place for talking to w-first libraries.
- New `tests/` (24 tests, run with `pytest` from the project root; Omniverse UI modules are stubbed, no Isaac
  Sim needed). `pyproject.toml`: `testpaths = ["tests"]`. pytest was installed into the IsaacLab venv.
  - `conftest.py`: writes synthetic capture h5 files with the `CaptureDataLogger` layout.
  - `test_binned_tree.py`: uv.png encoding, all 720 bins reachable, bin-center colors round-trip.
  - `test_nbv_evaluator.py`:
    - pixel validity (depth range, incidence limit, unlabelled ids);
    - the optical axis for each convention (regression test for the bug above);
    - batching/cache invariance, and the cache reading each pose once;
    - semantic weights;
    - the closed-form score;
    - best-pose selection, saturation, ties, env filtering;
    - search-radius expansion.
  - `test_h5py_utils.py`: `attrs_only`.

## 2026-10-26: Rig yaml location (plan Q-D)

Rigs change often, so they now live only in `<repo>/data/rigs/`, not in the package config.

- Removed `source/isaaclab_sensor_learning/isaaclab_sensor_learning/config/rigs/test_rig0.yaml` and the now-empty
  `config/rigs/` dir. It was a stale copy: seven duplicate `tof1` names and no `layout` block.
  `data/rigs/test_rig0.yaml` is a strict superset of it.
- `isaaclab_sensor_learning/__init__.py`: added `RIG_DIR = DATA_DIR/rigs`.
- `tasks/direct/isaaclab_sensor_learning/common_env_cfg_params.py`: added `default_rig_yaml_path`, pointing to
  `data/rigs/test_rig0.yaml`. It is resolved from the file location, not from the package, to avoid a circular
  import (the package `__init__` imports `tasks` before defining its `*_DIR` constants).
- `evaluation_env_cfg.py`, `pose_data_capture_env_cfg.py`: `rig_yaml_path` defaults to
  `env_params.default_rig_yaml_path` (previously `config/rigs/test_rig0.yaml`).
- `scripts/run_sensor_learning.py`: the `--rig_yaml_path` default is now relative to the script
  (`scripts/../data/rigs/test_rig0.yaml`) instead of a hard-coded `/home/luke/...` path, so it also works on HPC.
- `sensor/yaml_to_cfg.py`: `RIG_CFG_DIR` now points to `RIG_DIR`. Fixed its `main()`, which did `str / str`
  and named a non-existent `rig0.yaml`.
- `sensor/generate_rig.py`: `main()` uses `RIG_DIR` (it also did `str / str`). Added `import os`.
  The rest of this `main()` is still stale (it calls `RigGenerator(sensor_cfgs=...)`); not touched.

## 2026-10-26: NBV evaluator reads candidate poses from disk (VRAM fix)

- `nbv/nbv.py`, `NBVEvaluator`:
  - Takes `trial_data_path` instead of a fully loaded `trial_data` dict. Only metadata (poses, trees, sensor
    attrs) is loaded at init. The h5 file stays open; call `close()` or use the evaluator as a context manager.
  - Candidate poses are read per env, `ObservationConfig.candidate_batch_size` (default 16) at a time, and
    masked by depth and incidence angle exactly as before.
  - Each candidate's sparse bin delta is cached (`ObservationConfig.cache_pose_deltas`, default on).
    Captured data is static, so only the score is recomputed against live `bin_counts`.
  - `compute_env_info_gain_from_pose_idxs(env_ids, closest_idxs)`: dropped the `trial_data_dict` argument.
  - `score_pose_delta` takes a coalesced sparse delta.
  - Removed `_build_masked_dict`, `_select_best_pose_for_env`, `_h5_to_device` and `sensor_tensors`.
  - The live-observation update path is unchanged.
  - Verified against the previous implementation on a 300-pose subset with random live counts: identical
    best poses and bit-identical scores, with the cache on and off.
- `utils/h5py_utils.py`: `h5_to_dict(node, attrs_only=(...))` skips datasets under the named groups. New
  `h5_attrs_to_dict` helper.
- `scripts/run_sensor_learning.py`, `scripts/run_nbv.py`: updated to the new evaluator API. `run_nbv.py` loads
  trial metadata with `attrs_only=("sensors",)`.
- `scripts/run_sensor_learning.py`: now calls `cdlog.save_labels_dict()` after the capture loop. Without it,
  `trees/env_*/instance_labels` was never written, so every stored candidate scored 0.
