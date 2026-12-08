# Code review

Review notes on test validity, inefficiencies, duplication, dead code and structure. Nothing here has been changed
in code yet; each item is a proposal. Newest first. Paths are relative to the repo root; `$P` =
`source/isaaclab_sensor_learning/isaaclab_sensor_learning`.

Items marked **[decision]** need the user's call before anyone acts on them.

## 2026-12-07: Initial review (tests, NBV evaluator, evaluate_rig, loggers, NSGA, dead code)

### Summary

- Test suite: **229 passed in ~10 s** (slowest test 1.4 s), 39 warnings. The tests are valid and mostly strong: most
  check production code against an independent reference (e.g. `conftest._write_spec_deltas` builds ground-truth
  deltas separately from the capture logger). No test was found to assert something wrong or to be tautological.
  Issues are organisational (misplaced tests, duplicated fixtures, cross-module test imports) plus two tests that
  fail on a fresh clone.
- Highest-value source changes, in order:
  1. `nbv._load_pose_deltas` memory (the OOM site in handoff 6.1) and the padded candidate-scoring matrix.
  2. Silent failures: `_prepare_live_sensor_batch` returning `None` (zero coverage with no error), and
     `sensor_cfg_problem` turning a code `KeyError` into a penalised rig.
  3. `scripts/evaluate_rig.py` `main()` (~640 lines): the S-baseline loop and the NBV loop are ~70 % the same code.
  4. The two h5 loggers repeat the same append/flush pattern 5+ times and share copy-pasted methods.
  5. A large amount of legacy/dead code (old pipeline scripts, `moo/` stubs, empty files, unused helpers, unused
     imports including one that pulls in matplotlib at env import).

---

### 1. Tests

#### 1.1 Validity verdict

| File | Verdict | Notes |
|---|---|---|
| `tests/conftest.py` | Good | `write_capture` + `_write_spec_deltas` give an independent ground truth. |
| `test_live_binning.py` | Good | Live binning vs. capture-time deltas on the same frames. |
| `test_capture_deltas.py` | Good | |
| `test_nbv_evaluator.py` | Good, some overlap | See 1.2. |
| `test_termination.py` | Good, misplaced tests | See 1.2. |
| `test_s_baseline.py` | Good, misplaced tests | See 1.2. |
| `test_render_ids.py` | Good, one weak assertion | See 1.3. |
| `test_rig_codec.py`, `test_nsga_problem.py` | Good, duplicated fixtures; 1 fresh-clone failure | See 1.4. |
| `test_run_nsga2.py` | Good, very repetitive; 1 fresh-clone failure | See 1.4. |
| `test_instance_coverage.py` | Good; one test only guards a duplicate | See 1.2. |
| `test_nsga_run_plots.py`, `test_seen_bins_plots.py`, `test_seen_bins_timeline.py`, `test_nbv_run_plots.py` | Good | Fixture format is outdated (1.5). |
| `test_newton_import_patch.py`, `test_progress.py`, `test_nbv_motion.py` | Good | |

#### 1.2 Misplaced / duplicated tests

- `test_termination.py` holds three `NBVEvaluator` candidate-search tests; they belong in `test_nbv_evaluator.py`.
  `test_best_pose_scores_are_returned` largely repeats the batched-scoring test there.
  `test_coverage_target_can_be_disabled` sits after them, away from the other termination tests.
- `test_s_baseline.py`:
  - `test_progress_shows_the_baseline_phase` belongs in `test_progress.py`;
  - `test_reset_nbv_motion` belongs in `test_nbv_motion.py`;
  - `test_baseline_report_name` duplicates `test_nbv_run_plots::test_report_name_is_unique_per_run`;
  - `test_real_capture_grid` hard-codes grid parameters copied from `trial_setup.default_discrete_poses` (they
    will drift); read them from `trial_setup` instead. It also silently skips when `joint_states.h5` is absent.
- `test_nbv_evaluator.py`: `test_ties_go_to_lowest_pose_id` and `test_batched_scoring_ties_go_to_lowest_pose_id`
  cover the same rule; keep the batched one. `NBVEvaluator.score_pose_delta` / `_get_pose_deltas`
  (`$P/nbv/nbv.py:460-503`) are test-only oracles living in the production class: move them into the test file
  (or `conftest`) so the production class carries only what runs.
- `test_instance_coverage.py::test_classifier_matches_optimizer_parser` exists only to keep
  `moo/instance_parser.py` in sync with `coverage_metrics.instance_class`. Delete the duplicate module (3.x) and the
  test goes with it.

#### 1.3 Weak assertions

- `test_render_ids.py::test_unknown_prims`: `assert lut.numel() <= 5 or lut[5] == -1` passes for almost any LUT.
  Assert the exact expected size and that unknown ids map to `-1`.

#### 1.4 Fixtures and helpers

- `ENV_ID_OFFSET` is redefined in `test_live_binning.py` (already in `conftest.py`); `FakeCameraData` re-implements
  the render-id offset logic of `write_capture`. Use the conftest values.
- Cross-test-module imports: `test_capture_deltas` imports helpers from `test_live_binning`,
  `test_seen_bins_timeline` imports `_tree_file` from `test_seen_bins_plots`. Move shared helpers to `conftest.py`.
- `_tube` mesh builder is duplicated in `test_newton_import_patch.py` and `test_seen_bins_plots.py`.
- `conftest.make_evaluator` has no `coverage_config` kwarg, so `test_instance_coverage.py` builds `NBVEvaluator` by
  hand three times. Add the kwarg.
- `test_rig_codec.py` and `test_nsga_problem.py` define the same `SPACE_YAML` / catalog fixtures; move to conftest.
- `test_rig_codec::test_hvfov_intrinsics` reaches `camera_utils` through the private `rc._camera_utils`; import
  `camera_utils` directly.
- `test_instance_coverage.py` loads `instance_parser` by import spec while every other test uses `sys.path`.
- **Fresh-clone failures**: `test_rig_codec::test_check_rig_yaml_accepts_a_well_formed_rig` and
  `test_run_nsga2::test_initial_population_...` read `data/rigs/test_rig0.yaml`, which is git-ignored, and do not
  skip. Commit a small fixture rig under `tests/data/` (or write one into `tmp_path`).
- `test_run_nsga2.py`:
  - the `sys.argv` save/restore + `pytest.raises(SystemExit)` block is repeated ~8 times; use `monkeypatch.setattr
    (sys, "argv", ...)` and one helper;
  - `import pytest` inside test functions;
  - the three "resume refuses ..." tests differ only in one field: parametrize;
  - `test_default_coverage_rule` repeats an assertion made in another test;
  - many tests each run a separate dry run; a module-scoped fixture would share one.
- `test_seen_bins_plots.py`: `pytest.importorskip("pxr")` comes after the module imports that need it, so a missing
  `pxr` errors instead of skipping.

#### 1.5 Outdated fixtures / warnings

- `test_nsga_run_plots.py`: the default index fixture is the old format (with an `F2` column); two tests mutate it
  into the current format. Make the current format the default and keep one test for the legacy format.
- Warning `Mean of empty slice` from `scripts/data_utils/plot/nbv_run_plots.py:255`: guard empty input.
- (Sparse-tensor invariant warning: user previously declined silencing it; noted only.)

---

### 2. Source: correctness and silent failures

- **`$P/nbv/nbv.py:636` `_prepare_live_sensor_batch`** returns `None` when the sensor lacks albedo / instance
  segmentation / depth / normals, and the caller skips that sensor. A rig whose cameras are mis-configured
  therefore scores zero coverage with no error. Raise (or at least fail the rig loudly) instead; this conflicts with
  the "no silent failures" rule.
- **`scripts/moo/sensor_cfg_problem.py`** catches `(ValueError, KeyError)` around `objectives_from_metrics`. A
  `KeyError` from a code bug is recorded as a failed rig (`G_failed = 1`) and steers the search instead of stopping
  the run. Narrow the catch to the specific "metrics missing" condition. Related (handoff 6.1/6.3): any failure,
  including OOM, is penalised as a bad design; consider distinguishing infrastructure failures from design
  failures. **[decision]**
- **`$P/nbv/nbv.py:504` `get_closest_pose_idxs`** loops forever growing its radius if there are zero poses. Only
  used by legacy `scripts/run_nbv.py` and a test.
- **`$P/nbv/nbv.py:199` `_is_custom_id_value`** rejects `bytes`, so the `bytes` branch in `_as_int` (L191) is
  unreachable. Either accept bytes in both or drop the branch.
- **`$P/nbv/termination.py`**: plateau and coverage-target checks use *instance coverage*, while the NSGA objective
  is the *whole-tree bin fraction*. NBV can stop on PLATEAU (instance coverage flat) while the bin fraction is still
  rising. **[decision]** whether termination should follow the objective.
- **`scripts/evaluate_rig.py`**: `"associated_data": f"SL_PDC_..."` while the files are named `SL-PDC_...`; the
  reference points at a name that does not exist.
- **`scripts/evaluate_rig.py`**: `evlog` is only defined on the NBV policy branch; any later shared code using it
  on the baseline branch will `NameError`. Define it in both or restructure (see 4.1).

---

### 3. Source: performance and memory

#### 3.1 NBV evaluator (`$P/nbv/nbv.py`)

- **`_load_pose_deltas` (L407-458)** — the OOM site in handoff 6.1. It converts all rows to int64 and does a global
  `torch.unique(pose_of_row * tree.n_flat + flat)` (L445) on the GPU: peak memory is several times the delta table.
  Proposals:
  - sum over sensors at capture time (store one row per (pose, flat bin)); `sensor_idx` is only read by
    `scripts/check_capture_deltas.py` and `newton_feasibility.py`, which could use a debug option;
  - keep per-env local indices in int32 (they fit) and only add env offsets on use;
  - keep the table CPU-resident (pinned) and move candidate slices to the GPU on demand.
- **Candidate scoring** builds a padded `(n_candidates x max_rows)` matrix; memory is set by the largest pose. A
  segment reduction (`torch.segment_reduce` or `scatter_add` over a row->candidate index) avoids the padding. The
  per-candidate Python gather loop that builds it can go with it.
- Gain curve formula is written twice: `score_pose_delta` (~L498) and `compute_env_info_gain` (~L597). One helper.
- Radius-growth schedule is duplicated between `get_closest_pose_idxs` (L504) and `get_candidate_pose_idxs` (L516).
- Pervasive `f"env_{i}"` string-keyed dicts and `int(env_key.split("_")[-1])` parsing for what are dense
  `0..n_envs-1` indices; lists / tensors indexed by int would be simpler and faster.
- `skipped_poses` is handled in two places; one owner.
- Live binning (`_prepare_live_sensor_batch` + binning, L636-740) and capture-time binning
  (`scripts/data_utils/capture_data_logger.py::_save_pose_deltas`) prepare the sensor batch separately. A shared
  helper would *guarantee* live and capture bins are identical (today only the tests enforce it).

#### 3.2 Per-step GPU syncs

- `$P/nbv/coverage_metrics.py:85-140`: `instance_coverage` / `instance_coverage_bins` call `float()` / `int()` per
  class and per threshold (L98, L101, ...), each a device sync. Compute all thresholds as one tensor and transfer
  once.
- `scripts/evaluate_rig.py`: every step computes `instance_coverage`, `tree_bin_fraction` per env, and eef
  `.cpu()`, even when `coverage_target` is `None` (the NSGA case) and nothing reads them until the end. Compute only
  what termination/logging needs that step.
- NBV loop "goal reached" check re-implements `reached()` inline (~L833-839) with a CPU `torch.tensor(0.0)`, forcing
  a transfer; call `reached()`.
- `$P/tasks/.../nbv_motion.py` `_apply_action`: several `bool()` / `int()` syncs per physics step.
- `$P/tasks/.../sensor_learning_env.py`: reads `body_state_w` every step for debug markers even when they are
  disabled.

#### 3.3 Wall-clock waste

- `scripts/evaluate_rig.py`: `time.sleep(5.0)` "to stabilize" — sleeping does not advance the simulation; it only
  costs 5 s per rig (~minutes per NSGA generation). Remove, or step the sim if settling is needed.
- `robot.find_bodies("ur10e__wrist_3_link")` is called per capture pose (~L401) and again at ~L476 and ~L710. Look
  it up once (the env already has `robot_entity_cfg.body_ids`); the hard-coded body name also appears in
  `sensor_learning_env.py`.
- Loggers: gzip level 9 is slow for little gain over 4; h5 file re-opened per write / per goal; per-step
  `.cpu().numpy()` per buffer (one sync each) — buffer on the GPU (clone) and transfer at flush.

---

### 4. Source: duplication and structure

#### 4.1 `scripts/evaluate_rig.py` (959 lines)

- `main()` is ~640 lines. The S-baseline loop and the NBV loop duplicate: timestamping, stepping, binning,
  pose/joint logging, `coverage_total`, reference update, termination check, final save. Extract a per-phase
  "recorder" (step -> bin -> log -> terminate) used by both policies; the policies then differ only in how they pick
  the next goal.
- Capture-save `if/else` (~L412-417) exists only to pass `last_obs` on the final pose: pass a flag.
- Manual `pose_idx` counter alongside the loop variable: use `enumerate`.
- `print_coverage` block hard-codes `>= 5` hits and uses `({} if not ... else ...)` constructs; `k_hits_ref = 5`
  hard-coded elsewhere. One constant from `CoverageConfig`.
- Module-level argument parsing makes `build_metrics` and others depend on global `args_cli`; pass args explicitly
  (also makes them testable).
- Dead flags: `--robot` (fr3/panda) is never read; `--allow-root` is `store_true` with `default=True` (no-op).
- Commented-out dead blocks (~L354-369, ~L436, ~L901-902).
- Unused imports: `sim_views`, `pp`, `re`, `pose_generator`, `stage_utils`, `semantic_utils`, `Usd`, `UsdGeom`.
- `_positive_int` is duplicated with `scripts/moo/run_nsga2.py`; move to a shared CLI util.

#### 4.2 Data loggers (`scripts/data_utils/capture_data_logger.py`, `evaluation_data_logger.py`)

- `save_scene_frames` is identical in both (eval L387); `get_file_path` duplicated (eval L35, capture L116). Shared
  base class or module.
- The append-buffer -> create-or-resize-dataset -> flush pattern is written out 5 times (timestamps, joints, poses,
  actual poses, joint state; eval ~L70-160). One generic chunked-append writer.
- `print("FLUSH: ...")` on every flush (eval L89, L120, L149): remove or route through a debug flag.
- Mutable default arguments `dict = {}` (eval L160, L189) that are also unused as defaults.
- Stale TODO "get num. joints dynamically" (eval L108) — `n_dof` is already passed in.
- `capture_data_logger._make_data_shapes_dict` (L108) unused; `flush_every` and commented `_flush_buffers` unused.
- Instance segmentation stored as float32; it is an integer id (smaller and exact as int32/uint16).
- Unused imports `Any`, `pp`.

#### 4.3 Coverage metrics (`$P/nbv/coverage_metrics.py`)

- `instance_coverage` (L85) and `instance_coverage_bins` (L106) are near-identical; share one helper taking the
  per-instance count.
- `per_class_values` fallbacks (L68-75) restate literals that `CoverageConfig` already defines.

#### 4.4 Plotting scripts (`scripts/data_utils/plot/`)

- `seen_bins_plots.py:38` `uv_color_to_bin` re-implements `nbv.BinLayout.uv_color_to_bin` in numpy and hard-codes
  `N_LENGTH_BINS, N_THETA_BINS = 20, 36` (L34). If the bin layout changes the plots silently disagree with the
  evaluator. Import `BinLayout` (or its constants) instead.
- `nsga_run_plots.py`, `seen_bins_plots.py`, `seen_bins_timeline.py` import report/panel helpers
  (`write_report`, `report_name`, `write_panels`, `set_panel_titles`, `open_in_browser`, `PROJECT_DIR`, and the
  private `_tree_position_in_env`) from `nbv_run_plots.py`. Move them to a shared `plot_common.py` (or
  `plotly_helpers`) so the NSGA plots do not depend on the NBV plot module.
- `resolve_run_dir` is copy-pasted in `scripts/check_objective_correlations.py:42` and `nsga_run_plots.py:344`,
  differing only in the marker file (`index.csv` vs `progress.csv`). One function with a parameter.

#### 4.5 Sensor layout / rig generation

- `plot_sensor_layout` exists in both `$P/sensor/spherical_sensor_layout_generator.py:325` and
  `planar_sensor_layout_generator.py:151` (different bodies, same purpose); `group_sensors_by_type` exists in both
  `$P/sensor/yaml_to_cfg.py:38` and `generate_rig.py:47`. Keep one of each.

#### 4.6 NSGA (`scripts/moo/`)

Generally clean (`rig_codec.py`, `operators.py`, `objectives.py`, `run_dir.py`, `evaluators.py` reviewed).

- `run_nsga2.main` resume-compatibility checks: ~60 lines of repeated "would change it mid-run" blocks; make it a
  table of (field, getter, message).
- `SyntheticEvaluator` duplicates `write_metrics`.
- `CheckpointCallback` recomputes the non-dominated front although pymoo already provides `rank` (minor).
- Unused `np` import in `run_nsga2.py`.

#### 4.7 Env / task code

- `$P/tasks/.../newton/env.py` `_setup_scene` copy-pastes the base env's `_setup_scene` to change the renderer;
  add a renderer-config hook in the base instead.
- `sensor_learning_env.py`: `from matplotlib import scale` (unused, imports matplotlib at env import), unused
  `LimitAwareIK`, `pp`, `os`; a debug plot block; unused `self.rng`; hard-coded `wrist_3_link`.
- `$P/nbv/termination.py:87` `is_done` is unused. `evaluate_rig.py:518` disables plateau with
  `plateau_window_goals=10**9`; make the field `int | None` and pass `None`.
- `$P/nbv/nbv.py:763` `__main__` dev block with hard-coded CUDA poses; `close()` (L287) is a no-op.

---

### 5. Dead / legacy code **[decision]** before deleting

Keep `$P/nbv/nbv_old.py` (user rule). Its duplicates of `nbv.py` helpers (`valid_pixel_mask`, `frame_bin_keys`,
`_extract_id_to_labels`, ...) are therefore expected and not listed as duplication.

- Old pipeline: `scripts/run_nbv.py` (uses `ur10e__tool0` and `get_closest_pose_idxs`), `scripts/run_data_capture.py`,
  `scripts/evaluate_nbv.py`, `scripts/test_rig_generator.py` (many unused imports), and the `PoseDataCaptureEnv` /
  `PoseEvaluationEnv` gym registrations they rely on.
- `scripts/moo/`: `moo_decoder.py` (empty stub), `sensor_yaml_utils.py` (hard-coded absolute path, unused),
  `coverage_evaluation.py` (old parallel coverage implementation, only used by `evaluate_nbv.py`),
  `instance_parser.py` (duplicate of `coverage_metrics.instance_class`; see 1.2).
- Unused helpers: `utils.load_usd` / `unload_usd` / `load_robot`, `controllers/goal_ik_solver.py`,
  `camera_utils.get_fov_from_dfov`, `plotly_helpers` `plot_circle`, `plot_circle_3d`, `plot_cylinder`,
  `plot_plane_from_point_and_normal_vec`, `get_tube_mesh_info`, `plot_tube_mesh`; `ui_extension_example`;
  `pink_old.py`.
- Empty / one-line files: `log/logger.py`, `trees_spawner.py`, `robot/linear_slider_cfg.py`,
  `articulations/linear_slider___ur10e.py`.
- If `get_closest_pose_idxs` goes with `run_nbv.py`, its infinite-loop bug (section 2) goes too.

### 6. Unused imports (rough AST scan; verify each)

Beyond those listed above: `sensor_learning_scene_cfg`, `evaluation_env_cfg`, `pose_data_capture_env_cfg`,
`joint_state_collection_env_cfg`, `sensor_learning_env_cfg`, `view_usd_env_cfg`, `yaml_to_cfg`, `generate_rig`,
`lidar_utils`, `h5py_utils` (`h5`), `trial_setup` (`sim_utils`), `pose_generator` (`go`). No linter is installed in
the venv; adding `ruff` with `F401`/`F841` in CI (or a pre-commit hook) would catch these going forward.
**[decision]**

### 7. Suggested order of work

1. Fix the two fresh-clone test failures and the silent `None` in `_prepare_live_sensor_batch`.
2. Memory: `_load_pose_deltas` + segment-reduced scoring (validate with `test_live_binning`,
   `test_capture_deltas`, `test_nbv_evaluator`, which already pin the semantics).
3. Remove `time.sleep(5.0)` and per-step syncs in `evaluate_rig.py`; then extract the shared phase recorder
   (`test_s_baseline` and `test_termination` cover the behaviour).
4. Generic chunked writer for both loggers (`test_capture_deltas` covers the capture side; the evaluation logger
   has little direct test coverage — add a round-trip test first).
5. Test reorganisation (1.2, 1.4) and dead-code removal once the user confirms section 5.
