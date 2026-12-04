"""Capture-time pose deltas: rows written by CaptureDataLogger match per-pixel binning of the same frames."""

import os
import sys

import h5py
import numpy as np
import pytest
import torch
from conftest import CUSTOM_IDS, Z_FAR, Z_NEAR, Pixel, render_pixels
from test_live_binning import FakeCameraData, _evaluator, _reference_live_update

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from data_utils import capture_data_logger  # noqa: E402
from isaaclab_sensor_learning.nbv import nbv  # noqa: E402


class _Proxy:
    """Stands in for Isaac Lab's ProxyArray (the logger reads ``.torch``)."""

    def __init__(self, tensor):
        self.torch = tensor
        return


class _CameraData:
    """CameraData as the capture logger sees it: outputs and quat_w_ros behind ``.torch``."""

    def __init__(self, fake: FakeCameraData):
        self.output = {k: _Proxy(v) for k, v in fake.output.items()}
        self.quat_w_ros = _Proxy(fake.quat_w_ros)
        self.info = fake.info
        return


def _tree_metadata(ev, n_envs):
    return {
        e: {
            "env_idx": e, "prim_path": f"/World/envs/env_{e}/tree", "tree_usd_path": "t.usda", "tree_namespace": "t",
            "tree_type": "envy", "tree_id": 0, "position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0],
            "instance_path_to_id_map": ev.prim_path_to_custom_id[f"env_{e}"],
        }
        for e in range(n_envs)
    }  # fmt: skip


def test_capture_deltas_match_per_pixel_binning(tmp_path, uv_rgb):
    rng = np.random.default_rng(3)
    n_envs, sensors, n_poses = 3, ["cam0", "cam1"], 4

    def random_image():
        cls = [None, "trunk", "branch", "spur"]
        return [Pixel(cls[rng.integers(4)], int(rng.integers(3)), int(rng.integers(3)),  # few bins, so bins repeat
                      depth=float(rng.choice([1.0, 1.0, 50.0])), incidence_deg=float(rng.choice([0.0, 30.0, 70.0])))
                for _ in range(int(rng.integers(0, 17)))]  # fmt: skip

    with _evaluator(tmp_path, uv_rgb, n_envs=n_envs) as ev:  # reference binning (table 1, masks, render ids)
        ev.sensor_attrs["cam1"] = ev.sensor_attrs["cam0"]
        logger = capture_data_logger.CaptureDataLogger(file_path=str(tmp_path / "capture.h5"), device="cpu")
        logger.n_envs = n_envs
        h5py.File(logger.datafile_path, "w").close()
        logger.save_tree_metadata(_tree_metadata(ev, n_envs))
        logger._setup_pose_deltas({name: {"z_near": Z_NEAR, "z_far": Z_FAR} for name in sensors})
        logger.delta_flush_rows = 5  # flush mid-capture too

        expected = {}  # (env, pose, sensor_idx) -> dense delta
        for pose in range(n_poses):
            fakes = {name: FakeCameraData(uv_rgb, [random_image() for _ in range(n_envs)], n_envs) for name in sensors}
            for s_idx, (name, fake) in enumerate(fakes.items()):
                ev.live_render_ids.update(fake.info["instance_segmentation"]["idToLabels"])
                zeros = {e: torch.zeros_like(ev.binned_tree.bin_counts[f"env_{e}"]) for e in range(n_envs)}
                deltas, _ = _reference_live_update(ev, zeros, torch.arange(n_envs), {name: fake}, {name: None})
                for e, d in deltas.items():
                    expected[(e, pose, s_idx)] = d
            observations = {name: _CameraData(fake) for name, fake in fakes.items()}
            for cam in observations.values():
                logger.render_ids.update(cam.info["instance_segmentation"]["idToLabels"])
            logger._save_pose_deltas(observations, pose, last_obs=pose == n_poses - 1)

    with h5py.File(logger.datafile_path, "r") as f:
        assert list(f["deltas"].attrs["sensor_names"]) == sensors
        assert f["deltas"].attrs["max_incidence_deg"] == 45.0
        total_rows = 0
        for e in range(n_envs):
            g = f[f"deltas/env_{e}"]
            offsets = g["pose_offsets"][()]
            assert offsets.shape == (n_poses + 1,) and offsets[-1] == g["instance_idx"].shape[0]
            rows = {k: g[k][()].astype(np.int64) for k in ("instance_idx", "length_bin", "theta_bin", "sensor_idx", "count")}
            total_rows += offsets[-1]
            for pose in range(n_poses):
                sl = slice(offsets[pose], offsets[pose + 1])
                keys = np.stack([rows[k][sl] for k in ("sensor_idx", "instance_idx", "length_bin", "theta_bin")], 1)
                assert (np.diff(keys[:, 0]) >= 0).all()  # grouped by sensor within a pose
                assert len(np.unique(keys, axis=0)) == len(keys)  # one row per (sensor, bin)
                for s_idx in range(len(sensors)):
                    got = torch.zeros_like(expected[(e, pose, s_idx)])
                    mine = keys[:, 0] == s_idx
                    got[tuple(torch.tensor(keys[mine, 1:]).T)] = torch.tensor(rows["count"][sl][mine], dtype=got.dtype)
                    assert torch.equal(got, expected[(e, pose, s_idx)]), (e, pose, s_idx)
        assert total_rows > 0
    return


def _capture_one_pose(tmp_path, uv_rgb, pixels, n_envs=1):
    """Write one pose of ``pixels`` (every env) through CaptureDataLogger; return env 0's dense counts."""
    with _evaluator(tmp_path, uv_rgb, n_envs=n_envs) as ev:  # only for table 1
        logger = capture_data_logger.CaptureDataLogger(file_path=str(tmp_path / "capture.h5"), device="cpu")
        logger.n_envs = n_envs
        h5py.File(logger.datafile_path, "w").close()
        logger.save_tree_metadata(_tree_metadata(ev, n_envs))
        logger._setup_pose_deltas({"cam0": {"z_near": Z_NEAR, "z_far": Z_FAR}})
        cam = _CameraData(FakeCameraData(uv_rgb, [pixels] * n_envs, n_envs))
        logger.render_ids.update(cam.info["instance_segmentation"]["idToLabels"])
        logger._save_pose_deltas({"cam0": cam}, 0, last_obs=True)
        shape = ev.binned_tree.bin_counts["env_0"].shape
    counts = np.zeros(shape, np.int64)
    with h5py.File(logger.datafile_path, "r") as f:
        g = f["deltas/env_0"]
        np.add.at(counts, (g["instance_idx"][()], g["length_bin"][()], g["theta_bin"][()]), g["count"][()])
    return counts


def test_only_valid_labelled_pixels_are_counted_at_capture(tmp_path, uv_rgb):
    pixels = [
        Pixel("trunk", 2, 3),
        Pixel("trunk", 2, 3),  # same bin twice -> count 2
        Pixel("spur", 7, 30, incidence_deg=30.0),  # inside the 45 deg incidence limit
        Pixel("branch", 1, 1, incidence_deg=60.0),  # too oblique
        Pixel("branch", 1, 2, depth=Z_FAR + 0.5),  # beyond z_far
        Pixel("branch", 1, 3, depth=Z_NEAR / 2),  # closer than z_near
        Pixel(None, 4, 4),  # render id with no label
    ]
    counts = _capture_one_pose(tmp_path, uv_rgb, pixels)
    expected = np.zeros_like(counts)
    expected[CUSTOM_IDS["trunk"], 2, 3] = 2
    expected[CUSTOM_IDS["spur"], 7, 30] = 1
    np.testing.assert_array_equal(counts, expected)
    return


YAW_90 = (0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4))  # (x, y, z, w): rotate +90 deg about world Z
X, Y, Z = np.eye(3)


@pytest.mark.parametrize(
    "convention, optical_axis, tilt_axis",
    [
        ("ros", Z, X),  # yaw about Z leaves the ROS optical axis (+Z) unchanged
        ("opengl", -Z, X),
        ("world", Y, Z),  # world convention: optical axis is +X, which yaw turns into +Y
    ],
)
def test_incidence_is_measured_against_the_conventions_optical_axis(uv_rgb, convention, optical_axis, tilt_axis):
    """
    Regression: the incidence mask must use the optical axis of the pose's convention. Using the wrong axis compares
    normals against the camera's up/side vector and discards most valid pixels.
    """
    pixels = [Pixel("trunk", 5, 5, incidence_deg=10.0), Pixel("spur", 6, 6, incidence_deg=80.0)]
    _, depth, normals, _ = render_pixels(uv_rgb, [pixels], forward_axis=optical_axis, tilt_axis=tilt_axis)
    mask = nbv.valid_pixel_mask(
        depth=torch.tensor(depth), normals=torch.tensor(normals), sensor_quat=torch.tensor([YAW_90], dtype=torch.float32),
        z_near=Z_NEAR, z_far=Z_FAR, max_incidence_deg=45.0, convention=convention,
    )  # fmt: skip
    assert mask.reshape(-1)[:2].tolist() == [True, False] and int(mask.sum()) == 1
    return


def test_check_tool_flags_corrupted_deltas(tmp_path, uv_rgb):
    """scripts/check_capture_deltas.py: 0 mismatches on a consistent capture, and it catches a wrong count."""
    import check_capture_deltas
    from conftest import write_capture

    pixels = [[[Pixel("trunk", 2, 3), Pixel("spur", 7, 30, incidence_deg=30.0)], [Pixel("branch", 1, 1)]]] * 2
    path = write_capture(str(tmp_path / "c.h5"), uv_rgb, pixels)
    assert check_capture_deltas.check(path, path, device="cpu") == 0
    with h5py.File(path, "a") as f:
        f["deltas/env_1/count"][0] += 1
    assert check_capture_deltas.check(path, path, device="cpu") == 1
    return


class _FullCameraData(_CameraData):
    """Adds what the raw-image buffers read: sensor position and intrinsics."""

    def __init__(self, fake: FakeCameraData, n_envs: int):
        super().__init__(fake)
        self.pos_w = _Proxy(torch.zeros(n_envs, 3))
        self.intrinsic_matrices = _Proxy(torch.eye(3).repeat(n_envs, 1, 1))
        return


def _run_capture(tmp_path, uv_rgb, raw_file_path, n_envs=2, n_poses=3, sensors=("cam0", "cam1")):
    """A whole capture through CaptureDataLogger's public methods, like evaluate_rig.py."""
    rng = np.random.default_rng(4)
    from conftest import IMG_H, IMG_W

    with _evaluator(tmp_path, uv_rgb, n_envs=n_envs) as ev:  # only for table 1
        tree_metadata = _tree_metadata(ev, n_envs)
    logger = capture_data_logger.CaptureDataLogger(
        file_path=str(tmp_path / "summary.h5"), device="cpu", raw_file_path=raw_file_path
    )
    trial = {"datetime_id": "test", "seed": 0, "num_envs": n_envs, "n_poses": n_poses,
             "poses": np.zeros((n_poses, 7), np.float32), "robot_joint_names": ["j0", "j1"]}  # fmt: skip
    for k in ("r", "theta_cyl", "z", "theta_ori", "phi_ori"):
        trial[f"{k}_range"], trial[f"{k}_size"] = [0.0, 1.0], 1
    logger.save_trial_metadata(trial)
    logger.save_tree_metadata(tree_metadata)
    logger.save_sensor_metadata({s: {"height": IMG_H, "width": IMG_W, "z_near": Z_NEAR, "z_far": Z_FAR} for s in sensors}, n_poses)
    cls = [None, "trunk", "branch", "spur"]
    for pose in range(n_poses):
        images = lambda: [[Pixel(cls[rng.integers(4)], int(rng.integers(20)), int(rng.integers(36)),
                                 incidence_deg=float(rng.choice([0.0, 70.0]))) for _ in range(10)] for _ in range(n_envs)]  # noqa: E731,E501
        obs = {s: _FullCameraData(FakeCameraData(uv_rgb, images(), n_envs), n_envs) for s in sensors}
        logger.save_pose_observations(obs, pose, last_obs=pose == n_poses - 1)
        logger.save_actual_poses(torch.zeros(n_envs, 7), pose, last_obs=pose == n_poses - 1)
    logger.save_labels_dict()
    return logger


def test_raw_dump_is_separate_and_self_contained(tmp_path, uv_rgb):
    import check_capture_deltas

    raw = str(tmp_path / "raw" / "dump_raw.h5")
    logger = _run_capture(tmp_path, uv_rgb, raw_file_path=raw)
    images = ("albedo", "depth", "normals", "instance_segmentation")
    with h5py.File(logger.datafile_path, "r") as s, h5py.File(raw, "r") as r:
        assert s.attrs["raw_data_path"] == raw and r.attrs["summary_path"] == logger.datafile_path
        assert "deltas" in s and "deltas" not in r
        for name in ("cam0", "cam1"):
            assert not any(k in s[f"sensors/{name}"] for k in images) and "pose_w" in s[f"sensors/{name}"]
            assert all(k in r[f"sensors/{name}"] for k in images + ("pose_w",))
        for f in (s, r):  # metadata in both
            assert "trees/env_1/instance_labels" in f and "poses/actual_poses/eef_poses" in f
    assert check_capture_deltas.check(logger.datafile_path, raw, device="cpu") == 0  # raw dump reproduces the deltas
    return


def test_no_raw_dump_writes_no_images(tmp_path, uv_rgb):
    logger = _run_capture(tmp_path, uv_rgb, raw_file_path=None)
    assert all(not v for buf in logger.sensor_obs_buf.values() for v in buf.values())  # nothing left buffered
    with h5py.File(logger.datafile_path, "r") as s:
        assert s.attrs["raw_data_path"] == ""
        assert set(s["sensors/cam0"].keys()) == {"pose_w", "intrinsic_matrix"}
        assert s["deltas/env_0/pose_offsets"].shape == (4,)
    return


def test_buffered_raw_images_are_copies_of_each_frame(tmp_path, uv_rgb):
    """
    Regression: the camera outputs are views of live buffers that every render overwrites. Buffering them without a
    copy wrote every pose of a chunk as the last frame (seen with --n-poses 50, image chunks of 4-5 poses).
    """
    from conftest import IMG_H, IMG_W

    n_envs, n_poses = 2, 6
    with _evaluator(tmp_path, uv_rgb, n_envs=n_envs) as ev:
        tree_metadata = _tree_metadata(ev, n_envs)
    raw = str(tmp_path / "raw.h5")
    logger = capture_data_logger.CaptureDataLogger(file_path=str(tmp_path / "s.h5"), device="cpu", raw_file_path=raw)
    trial = {"datetime_id": "t", "seed": 0, "num_envs": n_envs, "n_poses": n_poses,
             "poses": np.zeros((n_poses, 7), np.float32), "robot_joint_names": ["j0"]}  # fmt: skip
    for k in ("r", "theta_cyl", "z", "theta_ori", "phi_ori"):
        trial[f"{k}_range"], trial[f"{k}_size"] = [0.0, 1.0], 1
    logger.save_trial_metadata(trial)
    logger.save_tree_metadata(tree_metadata)
    logger.save_sensor_metadata({"cam0": {"height": IMG_H, "width": IMG_W, "z_near": Z_NEAR, "z_far": Z_FAR}}, n_poses)
    assert logger.sensor_chunk_size_dict["cam0"]["depth"] > 1  # several poses buffered per flush
    live = _FullCameraData(FakeCameraData(uv_rgb, [[Pixel("trunk", 1, 1)]] * n_envs, n_envs), n_envs)  # one camera
    for pose in range(n_poses):
        live.output["depth"].torch.fill_(0.5 + pose)  # the camera renders in place, as Isaac Lab's buffers do
        logger.save_pose_observations({"cam0": live}, pose, last_obs=pose == n_poses - 1)
    with h5py.File(raw, "r") as f:
        depth = f["sensors/cam0/depth"][()]
    assert [float(depth[0, p].max()) for p in range(n_poses)] == [0.5 + p for p in range(n_poses)]
    return


def test_a_capture_with_no_poses_is_a_loadable_metadata_file(tmp_path, uv_rgb):
    """evaluate_rig.py --policy s-baseline captures no poses: the file still has the tree / sensor metadata, and the
    evaluator loads it (no candidate poses, nothing to score) for live binning."""
    from conftest import make_evaluator

    logger = _run_capture(tmp_path, uv_rgb, raw_file_path=None, n_poses=0)
    with h5py.File(logger.datafile_path, "r") as s:
        assert s["poses/actual_poses/eef_poses"].shape == (2, 0, 7)
        assert s["deltas/env_1/pose_offsets"][()].tolist() == [0] and s["deltas/env_1/count"].shape == (0,)
        assert "trees/env_1" in s and set(s["sensors/cam0"].keys()) == {"pose_w", "intrinsic_matrix"}
    with make_evaluator(logger.datafile_path, n_envs=2) as ev:
        assert tuple(ev.poses.shape) == (2, 0, 7)
        assert ev.tree_bin_fraction(1) == {0: 0.0, 1: 0.0}
        assert set(ev.sensor_attrs) == {"cam0", "cam1"}
    return
