"""Logger helpers that don't need a running sim."""

import os
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from data_utils import capture_data_logger, evaluation_data_logger  # noqa: E402

LOGGERS = [capture_data_logger.CaptureDataLogger, evaluation_data_logger.EvaluationDataLogger]


@pytest.mark.parametrize("logger_cls", LOGGERS)
def test_save_scene_frames(tmp_path, logger_cls):
    path = tmp_path / "f.h5"
    logger = SimpleNamespace(datafile_path=str(path), _metadata_paths=lambda: [str(path)])  # no raw dump
    origins = torch.tensor([[2.5, 0.0, 0.0], [-2.5, 0.0, 0.0]])
    base = torch.tensor([[2.5, -0.5, 0.0, 0.0, 0.0, 0.0, 1.0], [-2.5, -0.5, 0.0, 0.0, 0.0, 0.0, 1.0]])
    logger_cls.save_scene_frames(logger, env_origins=origins, robot_base_pose_w=base)
    logger_cls.save_scene_frames(logger, env_origins=origins + 1, robot_base_pose_w=base)  # re-saving overwrites
    with h5py.File(path, "r") as f:
        np.testing.assert_allclose(f["scene_frames/env_origins"][()], (origins + 1).numpy())
        np.testing.assert_allclose(f["scene_frames/robot_base_pose_w"][()], base.numpy())
        assert f["scene_frames"].attrs["quaternion_order"] == "xyzw"
    return


def test_save_termination_with_disabled_coverage_target(tmp_path):
    path = tmp_path / "f.h5"
    logger = SimpleNamespace(datafile_path=str(path))
    rows = [{"env_id": 0, "reason": 2, "reason_name": "TIME_BUDGET", "t_end": 10.0}]
    evaluation_data_logger.EvaluationDataLogger.save_termination(
        logger, rows=rows, config={"coverage_target": None, "max_sim_time_s": 180.0}
    )
    with h5py.File(path, "r") as f:
        assert f["termination"].attrs["config/coverage_target"] == "none"
        assert f["termination"].attrs["config/max_sim_time_s"] == 180.0
        assert f["termination/reason_name"][0] == b"TIME_BUDGET"
    return


def _sparse_update(rng, n):
    return {
        "instance_idx": torch.tensor(rng.integers(0, 50, n)),
        "length_bin": torch.tensor(rng.integers(0, 20, n)),
        "theta_bin": torch.tensor(rng.integers(0, 36, n)),
        "count_delta": torch.tensor(rng.integers(1, 9, n)),
    }


@pytest.mark.parametrize("chunk_steps", [7, 10_000])  # flush mid-run, and only at last_obs
def test_sparse_bin_counts_buffered_writes_match_step_by_step(tmp_path, chunk_steps):
    rng = np.random.default_rng(0)
    logger = evaluation_data_logger.EvaluationDataLogger({"n_envs": 3}, file_path=str(tmp_path / "e.h5"))
    logger.save_sparse_bin_count_metadata()
    logger.sparse_bin_count_chunk_steps = chunk_steps

    expected = {e: [] for e in range(3)}
    n_steps = 12
    for step in range(n_steps):
        sizes = {0: rng.integers(0, 5), 1: 0, 2: rng.integers(1, 4)}  # env 1 never sees anything
        updates = {f"env_{e}": _sparse_update(rng, n) for e, n in sizes.items()}
        t = 0.1 * step
        for e, upd in updates.items():
            e = int(e.split("_")[1])
            for i in range(upd["instance_idx"].numel()):
                expected[e].append((np.float32(t), *(int(upd[k][i]) for k in
                                    ("instance_idx", "length_bin", "theta_bin", "count_delta"))))  # fmt: skip
        logger.save_sparse_bin_counts(timestamp=t, sparse_bin_updates=updates, last_obs=step == n_steps - 1)

    assert not logger._sparse_bin_buf  # everything flushed at last_obs
    with h5py.File(tmp_path / "e.h5", "r") as f:
        for e in range(3):
            got = [tuple(r) for r in f[f"sparse_bin_updates/{e}"][()].tolist()]
            assert got == [tuple(x) for x in expected[e]]
    return
