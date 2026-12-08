"""Live binning from CameraData during the NBV loop: frame-rate limiting and agreement with predicted binning."""

import numpy as np
import torch
from conftest import IDENTITY_QUAT, RENDER_IDS, Pixel, make_evaluator, prim_paths, render_pixels, write_capture


ENV_ID_OFFSET = 1000


class FakeCameraData:
    """
    The subset of isaaclab CameraData that NBVEvaluator reads, for all envs of one sensor (images[e] is env e).

    Live render ids are unique across envs (one idToLabels for the whole stage), so env e's ids are offset by
    ``ENV_ID_OFFSET * e``.
    """

    def __init__(self, uv_rgb, images: list[list[Pixel]], n_envs: int):
        rgb, depth, normals, instance = render_pixels(uv_rgb, images)
        offsets = (np.arange(n_envs) * ENV_ID_OFFSET)[:, None, None]
        instance = np.where(instance > 0, instance + offsets, instance)
        alpha = np.full(rgb.shape[:-1] + (1,), 255, np.uint8)
        self.output = {
            "albedo": torch.tensor(np.concatenate([rgb.astype(np.uint8), alpha], -1)),  # RGBA uint8, like the AOV
            "depth": torch.tensor(depth)[..., None],
            "normals": torch.tensor(normals),
            "instance_segmentation": torch.tensor(instance.astype(np.int32))[..., None],
        }
        self.quat_w_ros = torch.tensor([IDENTITY_QUAT] * n_envs, dtype=torch.float32)
        labels = {"0": "BACKGROUND"}
        for e in range(n_envs):
            labels.update({str(RENDER_IDS[cls] + ENV_ID_OFFSET * e): path for cls, path in prim_paths(e).items()})
        self.info = {"instance_segmentation": {"idToLabels": labels}}
        return


PIXELS = [Pixel("trunk", 2, 3), Pixel("spur", 7, 30, incidence_deg=30.0), Pixel("branch", 1, 1, incidence_deg=60.0)]


def _evaluator(tmp_path, uv_rgb, n_envs=2):
    path = write_capture(str(tmp_path / "c.h5"), uv_rgb, [[PIXELS] for _ in range(n_envs)])
    return make_evaluator(path, n_envs=n_envs)


def _total(ev, env):
    return int(ev.binned_tree.bin_counts[f"env_{env}"].sum())


def test_live_and_predicted_binning_agree(tmp_path, uv_rgb):
    """The same pixels must produce the same counts whether predicted from the capture file or observed live."""
    with _evaluator(tmp_path, uv_rgb) as ev:
        (predicted,) = ev._get_pose_deltas(0, np.array([0]))
        obs = {"cam0": FakeCameraData(uv_rgb, [PIXELS, PIXELS], n_envs=2)}
        _, dense, _ = ev.update_bin_count_scores_from_observation(torch.arange(2), obs)
        np.testing.assert_array_equal(dense["env_0"].to_dense().numpy(), predicted.to_dense().numpy())
        assert _total(ev, 0) == 2  # the 60-degree branch pixel is rejected by the shared incidence limit
    return


def test_unchanged_frame_counters_are_not_binned_again(tmp_path, uv_rgb):
    with _evaluator(tmp_path, uv_rgb) as ev:
        obs = {"cam0": FakeCameraData(uv_rgb, [PIXELS, PIXELS], n_envs=2)}
        step = lambda frame: ev.update_bin_count_scores_from_observation(  # noqa: E731
            torch.arange(2), obs, frames={"cam0": torch.tensor(frame)}
        )
        step([1, 1])
        assert (_total(ev, 0), _total(ev, 1)) == (2, 2)
        step([1, 1])  # physics stepped, camera did not re-render: same frame again
        assert (_total(ev, 0), _total(ev, 1)) == (2, 2)
        step([1, 2])  # only env 1 rendered a new frame
        assert (_total(ev, 0), _total(ev, 1)) == (2, 4)
    return


def test_without_frame_counters_every_call_is_binned(tmp_path, uv_rgb):
    with _evaluator(tmp_path, uv_rgb) as ev:
        obs = {"cam0": FakeCameraData(uv_rgb, [PIXELS, PIXELS], n_envs=2)}
        for _ in range(3):
            ev.update_bin_count_scores_from_observation(torch.arange(2), obs)
        assert _total(ev, 0) == 6
    return


def _reference_live_update(ev, counts_before, env_ids, obs, fresh_by_sensor):
    """Plain per-env, per-sensor, per-pixel reference for one live update (what the vectorized path must match)."""
    deltas = {e: torch.zeros_like(counts_before[e]) for e in set(env_ids.tolist())}
    for name, cam in obs.items():
        batch = ev._prepare_live_sensor_batch(name, cam)
        for e in deltas:
            if fresh_by_sensor[name] is not None and not fresh_by_sensor[name][e]:
                continue
            lut = ev.live_render_ids.env_lut(e)
            bins = ev.binned_tree.uv_color_to_bin(batch["uv_color"][e])
            for r, c in zip(*torch.nonzero(batch["valid_mask"][e], as_tuple=True)):
                rid = int(batch["instance_segmentation"][e, r, c])
                custom = int(lut[rid]) if 0 <= rid < lut.numel() else -1
                if custom >= 0:
                    deltas[e][custom, bins[r, c, 0], bins[r, c, 1]] += 1
    gains = {e: int(((counts_before[e] == 0) & (d > 0)).sum()) for e, d in deltas.items()}
    return deltas, gains


def test_vectorized_live_update_matches_per_pixel_reference(tmp_path, uv_rgb):
    """Random pixels over envs, sensors and steps: counts, gains and sparse rows match a per-pixel loop."""
    rng = np.random.default_rng(1)
    n_envs, sensors = 5, ["cam0", "cam1", "cam2"]

    def random_image():
        cls = [None, "trunk", "branch", "spur"]
        return [Pixel(cls[rng.integers(4)], int(rng.integers(3)), int(rng.integers(3)),  # few bins, so bins repeat
                      depth=float(rng.choice([1.0, 1.0, 50.0])),  # some beyond z_far
                      incidence_deg=float(rng.choice([0.0, 30.0, 70.0])))  # 70 deg is rejected
                for _ in range(int(rng.integers(0, 17)))]  # fmt: skip

    with _evaluator(tmp_path, uv_rgb, n_envs=n_envs) as ev:
        for name in sensors[1:]:
            ev.sensor_attrs[name] = ev.sensor_attrs["cam0"]  # extra sensors with the same model
        frame = {name: torch.zeros(n_envs, dtype=torch.int64) for name in sensors}
        for step in range(6):
            env_ids = torch.tensor(sorted(rng.choice(n_envs, size=int(rng.integers(1, n_envs + 1)), replace=False)))
            fresh = {}
            for name in sensors:  # some envs keep showing their previous frame
                advance = torch.tensor(rng.random(n_envs) < 0.7)
                frame[name] = frame[name] + advance.to(torch.int64)
                fresh[name] = advance if step > 0 else None
            obs = {name: FakeCameraData(uv_rgb, [random_image() for _ in range(n_envs)], n_envs) for name in sensors}
            counts_before = {e: ev.binned_tree.bin_counts[f"env_{e}"].clone() for e in range(n_envs)}
            for name in sensors:  # make the reference see the same render ids as the evaluator will
                ev.live_render_ids.update(obs[name].info["instance_segmentation"]["idToLabels"])
            expected, expected_gains = _reference_live_update(ev, counts_before, env_ids, obs, fresh)

            gains, deltas, sparse = ev.update_bin_count_scores_from_observation(
                env_ids, obs, frames={name: frame[name].clone() for name in sensors}
            )

            assert gains.tolist() == [expected_gains[int(e)] for e in env_ids]
            assert set(sparse) == set(deltas) == {f"env_{int(e)}" for e in env_ids}
            for e in range(n_envs):
                key = f"env_{e}"
                after = ev.binned_tree.bin_counts[key]
                if e not in expected:  # not active this step: untouched
                    assert torch.equal(after, counts_before[e])
                    continue
                assert torch.equal(after - counts_before[e], expected[e])
                assert torch.equal(deltas[key].to_dense(), expected[e])
                nz = expected[e].nonzero()  # lexicographic (instance, length, theta), like the logged rows
                rows = sparse[key]
                assert torch.equal(torch.stack([rows["instance_idx"], rows["length_bin"], rows["theta_bin"]], 1), nz)
                assert rows["count_delta"].tolist() == expected[e][tuple(nz.T)].tolist()
    return
