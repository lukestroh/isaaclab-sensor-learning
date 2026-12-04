"""NBVEvaluator: which pixels count, how candidate poses are scored, and which pose is picked."""

import h5py
import numpy as np
import pytest
import torch
from conftest import CUSTOM_IDS, Z_FAR, Z_NEAR, Pixel, make_evaluator, prim_paths, write_capture

N_INSTANCES = len(CUSTOM_IDS)


def dense(pose_delta: torch.Tensor) -> np.ndarray:
    return pose_delta.to_dense().numpy()


def expected_counts(*hits: tuple[str, int, int, int]) -> np.ndarray:
    """Dense (n_instances, 20, 36) counts from (cls, length_bin, theta_bin, count) tuples."""
    counts = np.zeros((N_INSTANCES, 20, 36), np.int32)
    for cls, l, t, n in hits:
        counts[CUSTOM_IDS[cls], l, t] += n
    return counts


# --------------------------------------------------------------------------------------------------------------------
# Loading from disk
# --------------------------------------------------------------------------------------------------------------------


def _varied_capture(tmp_path, uv_rgb, n_poses=7):
    rng = np.random.default_rng(0)
    pixels = [
        [
            [Pixel(str(rng.choice(list(CUSTOM_IDS))), int(rng.integers(20)), int(rng.integers(36))) for _ in range(16)]
            for _ in range(n_poses)
        ]
        for _ in range(2)
    ]
    return write_capture(str(tmp_path / "c.h5"), uv_rgb, pixels)


def test_deltas_need_no_raw_images(tmp_path, uv_rgb):
    """The evaluator reads only the capture-time deltas: a capture without raw images scores the same."""
    path = _varied_capture(tmp_path, uv_rgb)
    with make_evaluator(path, n_envs=2) as ev:
        reference = [dense(d) for e in range(2) for d in ev._get_pose_deltas(e, np.arange(7))]
        best = ev.compute_env_info_gain_from_pose_idxs(torch.arange(2), _all_candidates(n_poses=7))
    with h5py.File(path, "a") as f:
        for key in ("albedo", "depth", "normals", "instance_segmentation"):
            del f[f"sensors/cam0/{key}"]
    with make_evaluator(path, n_envs=2) as ev:
        got = [dense(d) for e in range(2) for d in ev._get_pose_deltas(e, np.arange(7))]
        assert ev.compute_env_info_gain_from_pose_idxs(torch.arange(2), _all_candidates(n_poses=7)).tolist() == best.tolist()
    for a, b in zip(reference, got):
        np.testing.assert_array_equal(a, b)
    return


def test_sensors_rows_of_a_bin_are_summed(tmp_path, uv_rgb):
    """Delta rows are per sensor; a pose's predicted delta sums them per bin."""
    path = write_capture(str(tmp_path / "c.h5"), uv_rgb, [[[Pixel("trunk", 2, 3), Pixel("spur", 4, 4)]]])
    with h5py.File(path, "a") as f:  # add a second sensor that sees the trunk bin 3 more times
        g = f["deltas/env_0"]
        extra = {"instance_idx": CUSTOM_IDS["trunk"], "length_bin": 2, "theta_bin": 3, "sensor_idx": 1, "count": 3}
        for k, v in extra.items():
            data = np.append(g[k][()], v).astype(g[k].dtype)
            del g[k]
            g.create_dataset(k, data=data)
        g["pose_offsets"][1] = 3
    with make_evaluator(path, n_envs=1) as ev:
        (delta,) = ev._get_pose_deltas(0, np.array([0]))
    np.testing.assert_array_equal(dense(delta), expected_counts(("trunk", 2, 3, 4), ("spur", 4, 4, 1)))
    return


def test_mismatched_mask_settings_raise(tmp_path, uv_rgb):
    """Predicted (capture-time) and live binning must use the same incidence limit."""
    path = write_capture(str(tmp_path / "c.h5"), uv_rgb, [[[Pixel("trunk", 2, 3)]]], max_incidence_deg=30.0)
    with pytest.raises(ValueError, match="incidence"):
        make_evaluator(path, n_envs=1)
    return


def test_fixture_deltas_match_old_raw_image_binning(tmp_path, uv_rgb):
    """Guards the fixture: its spec-derived deltas equal the old (nbv_old) binning of the same raw images."""
    from isaaclab_sensor_learning.nbv import nbv_old

    pixels = [
        Pixel("trunk", 2, 3), Pixel("trunk", 2, 3), Pixel("spur", 7, 30, incidence_deg=30.0),
        Pixel("branch", 1, 1, incidence_deg=60.0), Pixel("branch", 1, 2, depth=Z_FAR + 0.5),
        Pixel("branch", 1, 3, depth=Z_NEAR / 2), Pixel(None, 4, 4),
    ]  # fmt: skip
    path = write_capture(str(tmp_path / "c.h5"), uv_rgb, [[pixels], [pixels[2:]]])
    old = nbv_old.NBVEvaluator(path, nbv_old.ObservationConfig(), nbv_old.GainConfig(), device="cpu", n_envs=2)
    with old, make_evaluator(path, n_envs=2) as ev:
        for e in range(2):
            (want,) = old._get_pose_deltas(e, np.array([0]))
            (got,) = ev._get_pose_deltas(e, np.array([0]))
            np.testing.assert_array_equal(dense(got), dense(want))
    return


# --------------------------------------------------------------------------------------------------------------------
# Scoring and selection
# --------------------------------------------------------------------------------------------------------------------


def test_spur_paths_get_spur_weight_even_though_they_contain_trunk(tmp_path, uv_rgb):
    path = write_capture(str(tmp_path / "c.h5"), uv_rgb, [[[Pixel("trunk")]]])
    with make_evaluator(path, n_envs=1) as ev:
        gains = ev.gain_config.branch_gains
        assert "trunk" in prim_paths(0)["spur"]
        weights = ev.instance_semantic_weight["env_0"]
        assert weights[CUSTOM_IDS["spur"]] == gains["spur"]
        assert weights[CUSTOM_IDS["branch"]] == gains["branch"]
        assert weights[CUSTOM_IDS["trunk"]] == gains["trunk"]
    return


def test_score_matches_closed_form(tmp_path, uv_rgb):
    path = write_capture(str(tmp_path / "c.h5"), uv_rgb, [[[Pixel("trunk")]]])
    with make_evaluator(path, n_envs=1) as ev:
        cfg = ev.gain_config
        delta = torch.tensor(expected_counts(("trunk", 0, 0, 2), ("spur", 3, 4, 1)))
        live = torch.tensor(expected_counts(("trunk", 0, 0, 4), ("branch", 9, 9, 7)))
        weights = ev.instance_semantic_weight["env_0"]
        score = ev.score_pose_delta(delta.to_sparse().coalesce(), live, weights)

    def gain(n):
        return cfg.saturation_lambda / (1 + np.exp(cfg.steepness * (n - cfg.n_midpoint)))

    # only bins the candidate observes contribute, at their projected (live + delta) count
    expected = gain(4 + 2) * cfg.branch_gains["trunk"] + gain(0 + 1) * cfg.branch_gains["spur"]
    assert score == pytest.approx(expected, rel=1e-6)
    return


def _selection_capture(tmp_path, uv_rgb):
    # env 0: pose 0 sees nothing, pose 1 sees 3 trunk bins, pose 2 sees 1 spur bin (weight 10 beats 3 x weight 1)
    # env 1: pose 0 sees 1 branch bin, poses 1-2 see nothing
    trunk3 = [Pixel("trunk", 0, t) for t in range(3)]
    pixels = [[[], trunk3, [Pixel("spur", 4, 4)]], [[Pixel("branch", 2, 2)], [], []]]
    return write_capture(str(tmp_path / "c.h5"), uv_rgb, pixels)


def _all_candidates(n_envs=2, n_poses=3):
    return torch.tensor([[e, p] for e in range(n_envs) for p in range(n_poses)])


def test_picks_highest_weighted_gain_per_env(tmp_path, uv_rgb):
    with make_evaluator(_selection_capture(tmp_path, uv_rgb), n_envs=2) as ev:
        best = ev.compute_env_info_gain_from_pose_idxs(torch.arange(2), _all_candidates())
    assert best.tolist() == [[0, 2], [1, 0]]
    return


def test_saturated_bins_change_the_choice(tmp_path, uv_rgb):
    with make_evaluator(_selection_capture(tmp_path, uv_rgb), n_envs=2) as ev:
        ev.binned_tree.bin_counts["env_0"][CUSTOM_IDS["spur"], 4, 4] = 50  # spur bin already well observed
        best = ev.compute_env_info_gain_from_pose_idxs(torch.arange(2), _all_candidates())
    assert best[0].tolist() == [0, 1]
    return


def test_ties_go_to_lowest_pose_id(tmp_path, uv_rgb):
    same = [Pixel("trunk", 1, 1)]
    path = write_capture(str(tmp_path / "c.h5"), uv_rgb, [[[], same, same]])
    with make_evaluator(path, n_envs=1) as ev:
        best = ev.compute_env_info_gain_from_pose_idxs(torch.arange(1), _all_candidates(n_envs=1))
    assert best.tolist() == [[0, 1]]
    return


def test_only_requested_envs_and_their_candidates_are_returned(tmp_path, uv_rgb):
    with make_evaluator(_selection_capture(tmp_path, uv_rgb), n_envs=2) as ev:
        # env 1 is requested but has no candidates; env 0 is restricted to poses 0-1
        best = ev.compute_env_info_gain_from_pose_idxs(torch.arange(2), torch.tensor([[0, 0], [0, 1]]))
        assert best.tolist() == [[0, 1]]
        assert ev.compute_env_info_gain_from_pose_idxs(torch.tensor([1]), _all_candidates()).tolist() == [[1, 0]]
        assert ev.compute_env_info_gain_from_pose_idxs(torch.tensor([], dtype=torch.long), _all_candidates()).numel() == 0
        with pytest.raises(ValueError):
            ev.compute_env_info_gain_from_pose_idxs(torch.tensor([5]), _all_candidates())
    return


def test_closest_poses_expand_radius_until_something_is_found(tmp_path, uv_rgb):
    positions = np.array([[[0.0, 0, 0], [0.3, 0, 0], [2.0, 0, 0]]], np.float32)
    path = write_capture(str(tmp_path / "c.h5"), uv_rgb, [[[], [], []]], eef_positions=positions)
    with make_evaluator(path, n_envs=1, pose_search_radius=0.5) as ev:
        near = ev.get_closest_pose_idxs(torch.tensor([[0.0, 0, 0]]))
        far = ev.get_closest_pose_idxs(torch.tensor([[5.0, 0, 0]]))  # nothing within 0.5 m
    assert near.tolist() == [[0, 0], [0, 1]]
    assert far.tolist() == [[0, 2]]
    return


def _reference_best(ev, env_ids, candidates):
    """The per-candidate loop: score each candidate with score_pose_delta, argmax per env (first max wins)."""
    best, best_scores = [], []
    for e in env_ids:
        pose_ids = sorted({p for env, p in candidates.tolist() if env == e})
        if not pose_ids:
            continue
        live, weights = ev.binned_tree.bin_counts[f"env_{e}"], ev.instance_semantic_weight[f"env_{e}"]
        scores = [ev.score_pose_delta(d, live, weights) for d in ev._get_pose_deltas(e, np.array(pose_ids))]
        k = int(np.argmax(scores))
        best.append([e, pose_ids[k]])
        best_scores.append(scores[k])
    return best, best_scores


def test_batched_scoring_matches_per_candidate_reference(tmp_path, uv_rgb):
    """Random live counts and candidate subsets: same picks and scores as scoring candidates one by one."""
    rng = np.random.default_rng(2)
    with make_evaluator(_varied_capture(tmp_path, uv_rgb), n_envs=2) as ev:
        for trial in range(20):
            for e in range(2):  # random live state, sparse enough that some bins are still unseen
                counts = ev.binned_tree.bin_counts[f"env_{e}"]
                counts.copy_(torch.tensor(rng.integers(0, 9, counts.shape) * (rng.random(counts.shape) < 0.3)))
            env_ids = [e for e in range(2) if rng.random() < 0.8] or [0]
            candidates = torch.tensor([[e, p] for e in range(2) for p in range(7) if rng.random() < 0.6] or [[0, 0]])
            expected, expected_scores = _reference_best(ev, env_ids, candidates)

            best, scores = ev.compute_env_info_gain_from_pose_idxs(
                torch.tensor(env_ids), candidates, return_scores=True
            )
            assert best.tolist() == expected
            np.testing.assert_allclose(scores.numpy(), expected_scores, rtol=1e-6)
    return


def test_batched_scoring_ties_go_to_lowest_pose_id(tmp_path, uv_rgb):
    """Identical candidate poses score exactly the same; the lowest pose id must win, as with argmax."""
    pixels = [[[Pixel("spur", 3, 3)] for _ in range(4)]]  # four identical poses
    with make_evaluator(write_capture(str(tmp_path / "c.h5"), uv_rgb, pixels), n_envs=1) as ev:
        best, scores = ev.compute_env_info_gain_from_pose_idxs(
            torch.tensor([0]), torch.tensor([[0, 3], [0, 1], [0, 2]]), return_scores=True
        )
    assert best.tolist() == [[0, 1]]
    return
