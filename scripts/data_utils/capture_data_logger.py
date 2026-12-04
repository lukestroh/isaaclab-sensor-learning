#!/usr/bin/env python3

import h5py as h5
import os
from datetime import datetime as dt
import numpy as np
import torch
from typing import Any
from isaaclab.sensors import CameraData
from isaaclab_sensor_learning.nbv.nbv import BinLayout, frame_bin_keys, valid_pixel_mask
from isaaclab_sensor_learning.nbv.render_ids import RenderIdTable
import pprint as pp


class CaptureDataLogger:
    def __init__(
        self,
        process_type: str = "capture",
        compression_level: int = 9,
        datetime_id: str | None = None,
        file_path: str | None = None,
        max_incidence_deg: float = 45.0,
        delta_compression_level: int = 4,
        device: str = "cuda:0",
        raw_file_path: str | None = None,
    ):
        """
        :param datetime_id: trial id used in the file name (SL-PDC_<datetime_id>.h5). Pass the trial's own id so the
            capture and evaluation files share it; defaults to the current time.
        :param file_path: explicit output file (e.g. ``<out_dir>/capture.h5`` for NSGA evaluations); overrides the
            default ``data/capture/SL-PDC_<datetime_id>.h5``.
        :param max_incidence_deg: incidence limit of the pixel mask for capture-time pose deltas (pass the NBV
            ``ObservationConfig.max_incidence_angle``); fixed at capture, stored as ``deltas`` attr.
        :param delta_compression_level: gzip level of the ``deltas`` datasets.
        :param device: device of the observations (render-id table and bin layout live there).
        :param raw_file_path: optional raw dump (``evaluate_rig.py --save-raw``): the raw images, plus a copy of all
            metadata, so the dump is a self-contained capture file in the old layout (without ``deltas``) that
            ``nbv_old`` / ``scripts/check_capture_deltas.py`` can read. None: no raw images are copied or written.
        """
        self.process_type = process_type
        if file_path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
            self.datafile_path, self.trial_name = file_path, os.path.splitext(os.path.basename(file_path))[0]
        else:
            self.datafile_path, self.trial_name = self.get_file_path(datetime_id)
        self.raw_file_path = raw_file_path
        if raw_file_path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(raw_file_path)), exist_ok=True)
        # summary datasets per sensor; the image types are buffered and written only with a raw dump
        self._buffered_types = self._SUMMARY_SENSOR_TYPES + (self._RAW_IMAGE_TYPES if raw_file_path else ())

        # sensor data stuff
        self.sensor_obs_buf = {}
        self.sensor_chunk_size_dict = {}
        self.sensor_curr_idx_tracker = {}
        self._actual_poses_buf = []
        self._actual_poses_idx_buf = []
        self._joint_state_buf = []
        self._joint_state_idx_buf = []

        # self.row_cursor = 0
        self.flush_every = None
        # table 2 (render id -> prim path), grown incrementally: only ids not seen before are processed each pose.
        # Rebuilt with table 1 in _setup_pose_deltas, before the first pose, so render ids map to custom ids.
        self.render_ids = RenderIdTable(prim_path_to_custom_id={})
        self.compression_level = compression_level

        # capture-time pose deltas (see _setup_pose_deltas / _save_pose_deltas)
        self.max_incidence_deg = max_incidence_deg
        self.delta_compression_level = delta_compression_level
        self.device = device
        self._prim_path_to_custom_id = None  # table 1 per env, from save_tree_metadata
        self.n_poses = None  # set by save_trial_metadata (0: a metadata-only capture)
        self._bin_layout = None
        self.sensor_names: list[str] = []  # sensor_idx order of the delta rows
        self._sensor_depth_range: dict[str, tuple[float, float]] = {}
        self._delta_buf: dict[int, list[np.ndarray]] = {}  # env -> (5, n) row blocks awaiting flush
        self._delta_buf_rows = 0
        self._delta_pose_counts: dict[int, list[int]] = {}  # env -> rows per pose, for pose_offsets
        self.delta_flush_rows = 1 << 16
        return

    _SUMMARY_SENSOR_TYPES = ("pose_w", "intrinsic_matrix")
    _RAW_IMAGE_TYPES = ("albedo", "depth", "instance_segmentation", "normals")

    def _metadata_paths(self) -> list[str]:
        """Files that get the metadata: the summary, and the raw dump if one is written."""
        return [self.datafile_path] + ([self.raw_file_path] if self.raw_file_path else [])

    def _sensor_type_paths(self, data_type: str) -> list[str]:
        """Files that hold one sensor data type: images only the raw dump, poses and intrinsics both."""
        return [self.raw_file_path] if data_type in self._RAW_IMAGE_TYPES else self._metadata_paths()

    def _get_chunk_steps(self, data_size: tuple, dtype: np.dtype, target_chunk_bytes=1024**2) -> int:
        row_bytes = np.prod(data_size) * np.dtype(dtype).itemsize
        chunk_steps = int(min(self.n_poses, max(1, target_chunk_bytes // row_bytes)))
        return chunk_steps

    def _pose_storage(self, chunks: tuple, compression_opts: int) -> dict:
        """
        Chunking / compression kwargs of a per-pose dataset. A capture with no poses (``evaluate_rig.py --policy
        s-baseline``: metadata only) gets plain empty datasets, since HDF5 chunks must be non-empty.
        """
        if self.n_poses == 0:
            return {}
        return dict(chunks=chunks, compression="gzip", compression_opts=compression_opts)

    def _make_data_shapes_dict(self) -> dict[str, tuple]:
        _dict = {"pose_w": (self.n_envs, self.n_poses, 7)}
        return _dict

    def _reshape_tensor_to_numpy(self, tensors: list[torch.Tensor], shape: tuple = (0, 1)) -> np.ndarray:
        """Reshape a tensor of (n_poses, n_envs, ...) to numpy array of shape (n_envs, n_poses, ...)."""
        return torch.stack(tensors).transpose(*shape).cpu().numpy()

    def get_file_path(self, datetime_id: str | None = None) -> tuple[str, str]:
        """
        Get the file path for the data file.
        """
        pkg_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

        data_dir = os.path.join(pkg_dir, "data", self.process_type)
        trial_name = f"SL-PDC_{datetime_id or dt.now().strftime('%Y%m%d_%H%M%S')}"
        file_path = os.path.join(data_dir, f"{trial_name}.h5")
        if not os.path.exists(data_dir):
            print(f"[INFO] Creating data directory at {data_dir}")
            os.makedirs(data_dir)
        if os.path.exists(file_path):
            print(f"[WARNING] File {file_path} already exists. It will be overwritten.")
        return file_path, trial_name

    def save_trial_metadata(self, trial_metadata: dict) -> None:
        self.n_envs = trial_metadata["num_envs"]
        self.n_poses = trial_metadata["n_poses"]

        # Save trial metadata to HDF5 file
        for path in self._metadata_paths():  # summary, and the raw dump if any
            with h5.File(path, "w") as file:
                file.attrs["datetime_id"] = trial_metadata["datetime_id"]
                file.attrs["seed"] = trial_metadata["seed"]
                file.attrs["num_envs"] = trial_metadata["num_envs"]
                if path == self.datafile_path:
                    file.attrs["raw_data_path"] = os.path.abspath(self.raw_file_path) if self.raw_file_path else ""
                else:
                    file.attrs["summary_path"] = os.path.abspath(self.datafile_path)
                # desired poses
                desired_poses_group = file.require_group("poses/desired_poses")
                desired_poses_group.attrs["r_range"] = trial_metadata["r_range"]
                desired_poses_group.attrs["r_size"] = trial_metadata["r_size"]
                desired_poses_group.attrs["theta_cyl_range"] = trial_metadata["theta_cyl_range"]
                desired_poses_group.attrs["theta_cyl_size"] = trial_metadata["theta_cyl_size"]
                desired_poses_group.attrs["z_range"] = trial_metadata["z_range"]
                desired_poses_group.attrs["z_size"] = trial_metadata["z_size"]
                desired_poses_group.attrs["theta_ori_range"] = trial_metadata["theta_ori_range"]
                desired_poses_group.attrs["theta_ori_size"] = trial_metadata["theta_ori_size"]
                desired_poses_group.attrs["phi_ori_range"] = trial_metadata["phi_ori_range"]
                desired_poses_group.attrs["phi_ori_size"] = trial_metadata["phi_ori_size"]
                desired_poses_group.create_dataset(
                    name="eef_poses",
                    data=trial_metadata["poses"],
                    compression="gzip",
                    compression_opts=self.compression_level,
                )

                # actual poses
                actual_poses_group = file.require_group("poses/actual_poses")
                data_shape = (self.n_envs, len(trial_metadata["poses"]), 7)
                self.actual_poses_chunk_steps = self._get_chunk_steps(data_size=(self.n_envs, 7), dtype=np.float32)
                actual_poses_group.require_dataset(
                    name="eef_poses",
                    shape=(self.n_envs, self.n_poses, 7),
                    dtype=np.float32,
                    **self._pose_storage((self.n_envs, self.actual_poses_chunk_steps, 7), self.compression_level),
                )

                # joint states
                joint_states_group = file.require_group("joint_states")
                n_joints = len(trial_metadata["robot_joint_names"])
                data_shape = (self.n_envs, self.n_poses, len(trial_metadata["robot_joint_names"]))
                self.joint_state_chunk_steps = self._get_chunk_steps(data_size=(self.n_envs, n_joints), dtype=np.float32)
                joint_states_group.require_dataset(
                    name="joint_state",
                    shape=data_shape,
                    dtype=np.float32,
                    **self._pose_storage((self.n_envs, self.joint_state_chunk_steps, n_joints), self.compression_level),
                )

        return

    def save_tree_metadata(self, tree_metadata: dict) -> None:
        for path in self._metadata_paths():  # summary, and the raw dump if any
            with h5.File(path, "a") as file:
                tree_group = file.require_group("trees")
                for env_idx, tree_info in tree_metadata.items():
                    env_group = tree_group.require_group(f"env_{env_idx}")
                    env_group.attrs["env_idx"] = tree_info["env_idx"]
                    env_group.attrs["prim_path"] = tree_info["prim_path"]
                    env_group.attrs["tree_usd_path"] = tree_info["tree_usd_path"]
                    env_group.attrs["tree_namespace"] = tree_info["tree_namespace"]
                    env_group.attrs["tree_type"] = tree_info["tree_type"]
                    env_group.attrs["tree_id"] = tree_info["tree_id"]
                    env_group.attrs["position"] = tree_info["position"]
                    env_group.attrs["position_frame"] = "env_origin"  # files without it: see nbv_run_plots.load_run
                    env_group.attrs["orientation"] = tree_info["orientation"]

                    for instance_path, instance_id in tree_info["instance_path_to_id_map"].items():
                        env_group.attrs[instance_path] = instance_id

        # table 1 as the NBV evaluator reads it back from these attrs (prim paths under /World -> custom id)
        self._prim_path_to_custom_id = {
            f"env_{env_idx}": {
                str(path): int(custom_id)
                for path, custom_id in tree_info["instance_path_to_id_map"].items()
                if str(path).startswith("/World")
            }
            for env_idx, tree_info in tree_metadata.items()
        }
        return

    def save_sensor_metadata(self, sensor_metadata: dict, n_poses: int) -> None:
        """
        Per sensor: attrs, ``pose_w`` and ``intrinsic_matrix`` in the summary (and the raw dump); the raw images
        (``albedo``, ``depth``, ``instance_segmentation``, ``normals``) only in the raw dump, if one is written.
        """
        for sensor_name, sensor_info in sensor_metadata.items():
            h, w = sensor_info["height"], sensor_info["width"]
            # data type -> (shape per (env, pose), dtype, size used for the chunk length)
            specs = {
                "pose_w": ((7,), np.float32, (self.n_envs, 7)),
                "intrinsic_matrix": ((3, 3), np.float32, (self.n_envs, 3, 3)),
                # unlit UV texture colors (RGB of the RGBA albedo output)
                "albedo": ((h, w, 3), np.uint8, (self.n_envs, n_poses, h, w, 3)),
                "depth": ((h, w), np.float32, (self.n_envs, n_poses, h, w)),
                "instance_segmentation": ((h, w), np.float32, (self.n_envs, n_poses, h, w)),
                "normals": ((h, w, 3), np.float32, (self.n_envs, n_poses, h, w, 3)),
            }
            self.sensor_obs_buf[sensor_name] = {t: [] for t in self._buffered_types}
            self.sensor_curr_idx_tracker[sensor_name] = {t: [] for t in self._buffered_types}
            self.sensor_chunk_size_dict[sensor_name] = {
                t: self._get_chunk_steps(data_size=specs[t][2], dtype=specs[t][1]) for t in self._buffered_types
            }
            for path in self._metadata_paths():  # summary, and the raw dump if any
                with h5.File(path, "a") as file:
                    sensor_group = file.require_group(f"sensors/{sensor_name}")
                    for key, value in sensor_info.items():
                        sensor_group.attrs[key] = value
                    sensor_group.attrs["pose_w_convention"] = "ros"  # read by NBVEvaluator to pick the optical axis
                    for data_type in self._buffered_types:
                        if path not in self._sensor_type_paths(data_type):
                            continue
                        shape, dtype, _ = specs[data_type]
                        sensor_group.require_dataset(
                            name=data_type,
                            shape=(self.n_envs, n_poses, *shape),
                            dtype=dtype,
                            **self._pose_storage(
                                (self.n_envs, self.sensor_chunk_size_dict[sensor_name][data_type], *shape),
                                self.compression_level,
                            ),
                        )
        self._setup_pose_deltas(sensor_metadata)
        return

    def _setup_pose_deltas(self, sensor_metadata: dict) -> None:
        """
        Prepare capture-time pose deltas: table 1 + render-id table, bin layout, and the ``deltas`` datasets.

        Layout, per env: ``deltas/env_<i>/{instance_idx int16, length_bin uint8, theta_bin uint8, sensor_idx uint8,
        count uint32}`` rows, ordered by pose, then sensor, then (instance, length, theta), and ``pose_offsets``
        (n_poses + 1,) int64: pose p's rows are ``[pose_offsets[p], pose_offsets[p + 1])``. Written by
        ``_save_pose_deltas``; ``pose_offsets`` is written with the last pose.
        """
        if self._prim_path_to_custom_id is None:
            raise RuntimeError("save_tree_metadata must be called before save_sensor_metadata (pose deltas need table 1)")
        if self.render_ids.labels:
            raise RuntimeError("render ids were recorded before table 1 was known; they would not map to custom ids")
        self.render_ids = RenderIdTable(self._prim_path_to_custom_id, device=self.device)
        self._bin_layout = BinLayout(
            n_envs=self.n_envs, unique_instances=self._prim_path_to_custom_id, device=self.device
        )
        if max(self._bin_layout.n_instances) >= np.iinfo(np.int16).max:
            raise ValueError(f"{max(self._bin_layout.n_instances)} tree parts do not fit the int16 instance_idx")
        self.sensor_names = list(sensor_metadata)
        if len(self.sensor_names) > np.iinfo(np.uint8).max:
            raise ValueError(f"{len(self.sensor_names)} sensors do not fit the uint8 sensor_idx")
        self._sensor_depth_range = {
            name: (float(info["z_near"]), float(info["z_far"])) for name, info in sensor_metadata.items()
        }
        self._delta_pose_counts = {e: [] for e in range(self.n_envs)}

        with h5.File(self.datafile_path, "a") as file:
            group = file.require_group("deltas")
            group.attrs["max_incidence_deg"] = self.max_incidence_deg
            group.attrs["n_length_bins"] = self._bin_layout.n_length_bins
            group.attrs["n_theta_bins"] = self._bin_layout.n_theta_bins
            group.attrs["sensor_names"] = np.array(self.sensor_names, dtype=h5.string_dtype())
            group.attrs["pose_w_convention"] = "ros"
            for env_idx in range(self.n_envs):
                env_group = group.require_group(f"env_{env_idx}")
                for name, dtype in self._DELTA_FIELDS:
                    env_group.require_dataset(
                        name=name,
                        shape=(0,),
                        maxshape=(None,),
                        chunks=(self.delta_flush_rows,),
                        dtype=dtype,
                        compression="gzip",
                        compression_opts=self.delta_compression_level,
                    )
                if self.n_poses == 0:  # no pose will write them: an empty capture's offsets are complete now
                    env_group.create_dataset("pose_offsets", data=np.zeros(1, dtype=np.int64))
        return

    _DELTA_FIELDS = (
        ("instance_idx", np.int16),
        ("length_bin", np.uint8),
        ("theta_bin", np.uint8),
        ("sensor_idx", np.uint8),
        ("count", np.uint32),
    )

    def _save_pose_deltas(self, observations: dict[str, CameraData], idx: int, last_obs: bool = False) -> None:
        """
        Bin one pose's frames (all sensors, all envs) into delta rows and buffer them.

        Each sensor's frame is masked with ``valid_pixel_mask`` and binned with ``frame_bin_keys``, the same code the
        live NBV loop uses. Pixels are then counted per (env, sensor, instance, length_bin, theta_bin) with one
        ``unique`` and brought to the CPU in one transfer.
        """
        if any(len(counts) != idx for counts in self._delta_pose_counts.values()):
            raise ValueError(f"pose deltas must be saved in pose order; got pose {idx}")
        layout = self._bin_layout
        n_sensors = len(self.sensor_names)
        stride = max(max(layout.n_instances), 1) * layout.n_length_bins * layout.n_theta_bins  # bins per env

        keys = []
        for sensor_name, sensor_data in observations.items():
            output = sensor_data.output
            depth = output["depth"].torch
            instance = output["instance_segmentation"].torch
            depth = depth.squeeze(-1) if depth.dim() == 4 else depth
            instance = instance.squeeze(-1) if instance.dim() == 4 else instance
            z_near, z_far = self._sensor_depth_range[sensor_name]
            valid = valid_pixel_mask(
                depth=depth,
                normals=output["normals"].torch[..., :3],
                sensor_quat=sensor_data.quat_w_ros.torch,
                z_near=z_near,
                z_far=z_far,
                max_incidence_deg=self.max_incidence_deg,
                convention="ros",
            )
            flat = frame_bin_keys(layout, self.render_ids, valid, instance, output["albedo"].torch[..., :3])
            flat = flat[flat >= 0]
            env_idx = layout.unflatten(flat)[0]
            local = flat - layout.env_offsets[env_idx]
            keys.append((env_idx * n_sensors + self.sensor_names.index(sensor_name)) * stride + local)

        keys = torch.cat(keys) if keys else torch.empty((0,), dtype=torch.int64, device=self.device)
        unique_keys, counts = torch.unique(keys, return_counts=True)  # sorted: env, sensor, instance, length, theta
        env_sensor, local = unique_keys // stride, unique_keys % stride
        bins_per_instance = layout.n_length_bins * layout.n_theta_bins
        rows = torch.stack(
            (
                env_sensor // n_sensors,  # env
                local // bins_per_instance,  # instance_idx
                (local // layout.n_theta_bins) % layout.n_length_bins,  # length_bin
                local % layout.n_theta_bins,  # theta_bin
                env_sensor % n_sensors,  # sensor_idx
                counts,
            )
        ).cpu().numpy()

        bounds = np.searchsorted(rows[0], np.arange(self.n_envs + 1))  # rows are sorted by env
        for env_idx in range(self.n_envs):
            block = rows[1:, bounds[env_idx] : bounds[env_idx + 1]]
            self._delta_pose_counts[env_idx].append(block.shape[1])
            if block.shape[1]:
                self._delta_buf.setdefault(env_idx, []).append(block)
        self._delta_buf_rows += rows.shape[1]

        if self._delta_buf_rows >= self.delta_flush_rows or last_obs:
            self._flush_pose_deltas(write_offsets=last_obs)
        return

    def _flush_pose_deltas(self, write_offsets: bool) -> None:
        with h5.File(self.datafile_path, "a") as file:
            for env_idx, blocks in self._delta_buf.items():
                block = np.concatenate(blocks, axis=1)
                env_group = file[f"deltas/env_{env_idx}"]
                for row, (name, dtype) in zip(block, self._DELTA_FIELDS):
                    dset = env_group[name]
                    n = dset.shape[0]
                    dset.resize(n + row.shape[0], axis=0)
                    dset[n:] = row.astype(dtype)
            if write_offsets:
                for env_idx, counts in self._delta_pose_counts.items():
                    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
                    env_group = file[f"deltas/env_{env_idx}"]
                    if "pose_offsets" in env_group:
                        del env_group["pose_offsets"]
                    env_group.create_dataset("pose_offsets", data=offsets)
                    if offsets[-1] != env_group["instance_idx"].shape[0]:
                        raise RuntimeError(f"env_{env_idx}: pose_offsets do not cover the written delta rows")
        self._delta_buf.clear()
        self._delta_buf_rows = 0
        return

    def save_pose_observations(self, observations: dict[str, CameraData], idx: int, last_obs: bool = False) -> None:
        """
        Save observations and poses to HDF5 file. Flushes buffers every chunk_step observations or if last_obs is True.
        """
        # add new render ids to table 2 (class weights come from instance prim paths, not semantic labels)
        for sensor_data in observations.values():
            self.render_ids.update(sensor_data.info["instance_segmentation"]["idToLabels"])
        self._save_pose_deltas(observations, idx, last_obs)  # binned with this frame's render ids

        # append sensor data to buffers (raw images only with a raw dump: no GPU -> CPU image copies otherwise)
        for sensor_name, sensor_data in observations.items():
            buf = self.sensor_obs_buf[sensor_name]
            # ROS convention: optical axis is +Z (matches OffsetCfg.convention = "ros" in generate_rig)
            buf["pose_w"].append(torch.cat([sensor_data.pos_w.torch, sensor_data.quat_w_ros.torch], axis=1).detach())
            buf["intrinsic_matrix"].append(sensor_data.intrinsic_matrices.torch.detach().clone())
            if self.raw_file_path:
                # clone: the outputs are views of the camera's live buffers, which the next render overwrites; without
                # a copy every pose buffered before a flush would be written as the latest frame
                buf["albedo"].append(sensor_data.output["albedo"].torch[..., :3].detach().clone())
                buf["depth"].append(sensor_data.output["depth"].torch.detach().clone())
                buf["instance_segmentation"].append(sensor_data.output["instance_segmentation"].torch.detach().clone())
                buf["normals"].append(sensor_data.output["normals"].torch.detach().clone())

        for sensor_name in observations.keys():
            for data_type, target_chunk_size in self.sensor_chunk_size_dict[sensor_name].items():
                self.sensor_curr_idx_tracker[sensor_name][data_type].append(idx)
                if (len(self.sensor_obs_buf[sensor_name][data_type]) >= target_chunk_size) or last_obs:
                    if data_type in ["depth", "instance_segmentation"]:
                        chunked_data = self._reshape_tensor_to_numpy(
                            self.sensor_obs_buf[sensor_name][data_type]
                        ).squeeze(-1)
                    else:
                        chunked_data = self._reshape_tensor_to_numpy(self.sensor_obs_buf[sensor_name][data_type])

                    start_idx = self.sensor_curr_idx_tracker[sensor_name][data_type][0]
                    end_idx = self.sensor_curr_idx_tracker[sensor_name][data_type][-1] + 1  # +1 because slicing

                    # Save the buffered observations
                    for path in self._sensor_type_paths(data_type):
                        with h5.File(path, "a") as file:
                            sensor_group = file.require_group(f"sensors/{sensor_name}")
                            sensor_group[data_type][:, start_idx:end_idx, :] = chunked_data
                    self.sensor_curr_idx_tracker[sensor_name][data_type].clear()
                    self.sensor_obs_buf[sensor_name][data_type].clear()
        return

    def save_actual_poses(self, poses: torch.Tensor, idx: int, last_obs: bool = False) -> None:
        self._actual_poses_buf.append(poses.cpu().numpy())
        self._actual_poses_idx_buf.append(idx)

        # print("      ", self._actual_poses_buf[-1][0])

        if (len(self._actual_poses_buf) >= self.actual_poses_chunk_steps) or last_obs:
            # print("FLUSH: poses")
            start_idx = self._actual_poses_idx_buf[0]
            end_idx = self._actual_poses_idx_buf[-1] + 1
            stacked_poses = np.stack(self._actual_poses_buf, axis=1)
            for path in self._metadata_paths():  # summary, and the raw dump if any
                with h5.File(path, "a") as file:
                    pose_group = file.require_group("poses/actual_poses")
                    dset_poses = pose_group["eef_poses"]
                    dset_poses[:, start_idx:end_idx, :] = stacked_poses

            self._actual_poses_buf.clear()
            self._actual_poses_idx_buf.clear()
        return

    def save_joint_state(self, joint_state: torch.Tensor, idx: int, last_obs: bool = False) -> None:
        self._joint_state_buf.append(joint_state.cpu().numpy())
        self._joint_state_idx_buf.append(idx)
        if (len(self._joint_state_buf) >= self.joint_state_chunk_steps) or last_obs:
            # print("FLUSH: Joint state")
            start_idx = self._joint_state_idx_buf[0]
            end_idx = self._joint_state_idx_buf[-1] + 1
            stacked_joint_states = np.stack(self._joint_state_buf, axis=1)
            for path in self._metadata_paths():  # summary, and the raw dump if any
                with h5.File(path, "a") as file:
                    group_joint_states = file.require_group("joint_states")
                    dset_joint_states = group_joint_states["joint_state"]
                    dset_joint_states[:, start_idx:end_idx, :] = stacked_joint_states

            self._joint_state_buf.clear()
            self._joint_state_idx_buf.clear()
        return

    def save_skipped_poses(self, skipped_poses: list[int]) -> None:
        """Save the list of skipped poses to the HDF5 file."""
        for path in self._metadata_paths():  # summary, and the raw dump if any
            with h5.File(path, "a") as file:
                pose_group = file.require_group("poses/actual_poses")
                pose_group.create_dataset(
                    name="skipped_poses",
                    data=np.array(skipped_poses, dtype=np.int32),
                    compression="gzip",
                    compression_opts=self.compression_level,
                )
        return

    def save_labels_dict(self) -> None:
        """Save table 2 (render id -> prim path) per env as trees/env_<i>/instance_labels attrs."""
        for path in self._metadata_paths():  # summary, and the raw dump if any
            with h5.File(path, "a") as file:
                for env_idx in range(self.n_envs):
                    env_labels = self.render_ids.env_labels(env_idx)  # this env's prims only; no BACKGROUND/UNLABELLED
                    tree_env_group = file.require_group(f"trees/env_{env_idx}")
                    instance_labels_group = tree_env_group.require_group("instance_labels")
                    for rgba_id, label in env_labels.items():
                        instance_labels_group.attrs[str(rgba_id)] = label
        return

    # def _flush_buffers(self):
    #     # This method can be used to implement any additional flushing logic if needed
    #     pass

    def save_scene_frames(self, env_origins: torch.Tensor, robot_base_pose_w: torch.Tensor) -> None:
        """
        Save the frames needed to relate logged poses across envs and to the trees, under ``scene_frames``:

        - ``env_origins`` (n_envs, 3): world position of each env (``InteractiveScene.env_origins``).
        - ``robot_base_pose_w`` (n_envs, 7): robot root pose in world frame, (x, y, z, qx, qy, qz, qw). The base is
          fixed, so one snapshot describes the whole run.

        Tree poses in ``trees/env_<i>`` attrs are relative to the env origin; EEF poses in the evaluation file are
        ``position - robot base position`` (world orientation).
        """
        for path in self._metadata_paths():  # summary, and the raw dump if any
            with h5.File(path, "a") as file:
                group = file.require_group("scene_frames")
                for name, data in (("env_origins", env_origins), ("robot_base_pose_w", robot_base_pose_w)):
                    if name in group:
                        del group[name]
                    group.create_dataset(name, data=data.detach().cpu().numpy().astype(np.float32))
                group.attrs["quaternion_order"] = "xyzw"
        return
