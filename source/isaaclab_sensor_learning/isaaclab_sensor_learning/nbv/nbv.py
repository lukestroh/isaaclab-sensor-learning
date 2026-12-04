#!/usr/bin/env python3
from dataclasses import dataclass, field

import h5py as h5
import numpy as np
import torch

from isaaclab.utils import math as math_utils
from isaaclab_sensor_learning.utils import h5py_utils
from isaaclab_sensor_learning.nbv import coverage_metrics
from isaaclab_sensor_learning.nbv.render_ids import RenderIdTable
from isaaclab_sensor_learning.nbv.coverage_metrics import INSTANCE_CLASSES, CoverageConfig, instance_class  # noqa: F401


# Optical axis of a stored sensor pose_w quaternion, by camera convention (the sensor group's "pose_w_convention"
# attr): (rotation-matrix column, sign).
_OPTICAL_AXIS = {"ros": (2, 1.0), "opengl": (2, -1.0), "world": (0, 1.0)}

# Camera output carrying the tree's UV texture colors. Unlit, so colors decode to the right bins (the lit "rgb" output
# is tonemapped and tinted, which pushes pixels into wrong, too-low bins).
_UV_COLOR_KEY = "albedo"


def valid_pixel_mask(
    depth: torch.Tensor,
    normals: torch.Tensor,
    sensor_quat: torch.Tensor,
    z_near: float,
    z_far: float,
    max_incidence_deg: float,
    convention: str = "ros",
) -> torch.Tensor:
    """
    Pixels that count as observations: depth in [z_near, z_far) and the surface faces the sensor within
    ``max_incidence_deg`` of its optical axis. Shared by predicted (stored) and live binning so the two agree.

    :param depth: (B, H, W) depth.
    :param normals: (B, H, W, 3) world-frame surface normals.
    :param sensor_quat: (B, 4) sensor orientation (x, y, z, w) in ``convention``.
    :param convention: camera convention of ``sensor_quat``; selects the optical axis (see ``_OPTICAL_AXIS``).
    :return: (B, H, W) bool mask.
    """
    axis, sign = _OPTICAL_AXIS[convention]
    view_dir = sign * math_utils.matrix_from_quat(sensor_quat)[:, :, axis]  # (B, 3)
    cosang = (-normals * view_dir[:, None, None, :]).sum(dim=-1).clamp(-1.0, 1.0)
    normals_mask = torch.acos(cosang) <= np.radians(max_incidence_deg)  # NaN normals compare False
    depth_mask = (depth >= z_near) & (depth < z_far)
    return normals_mask & depth_mask


@dataclass
class ObservationConfig:
    max_incidence_angle: float = 45.0  # degrees
    pose_search_radius: float = 0.5  # radius for finding neighboring poses


@dataclass
class GainConfig:
    saturation_lambda: float = 5.0  # controls how fast gain saturates
    n_midpoint: int = 5  # observations beyond n_midpoint add little value (depending on steepness)
    steepness: float = 1.3  # controls steepness of gain curve around n_midpoint
    branch_gains: dict[str, float] = field(
        default_factory=lambda: {
            "trunk": 1.0,
            "branch": 5.0,
            "spur": 10.0,
        }
    )


class BinLayout:
    """
    Bin geometry shared by live counts, capture-time pose deltas and scoring: every (env, instance, length_bin,
    theta_bin) gets one flat integer index (env-major, then instance, length, theta).

    Tree parts are textured with ``uv.png``: R encodes the theta (around) coordinate and G the length (along)
    coordinate, both 0-255 across the full UV range, with B = 0. A pixel's bin is read straight from its color.
    """

    def __init__(
        self,
        n_envs: int,
        unique_instances: dict,
        n_length_bins: int = 20,
        n_theta_bins: int = 36,
        device: str = "cuda:0",
    ):
        self.device = device
        self.n_envs = n_envs
        self.n_length_bins = n_length_bins
        self.n_theta_bins = n_theta_bins
        self.unique_instances = unique_instances
        self.n_instances = [_n_custom_ids(unique_instances[f"env_{i}"]) for i in range(n_envs)]
        env_sizes = [n * n_length_bins * n_theta_bins for n in self.n_instances]
        self._offsets = np.concatenate([[0], np.cumsum(env_sizes)]).astype(np.int64)  # (n_envs + 1,) on the CPU
        self.env_offsets = torch.tensor(self._offsets[:-1], dtype=torch.int64, device=device)  # start of each env
        self.n_flat = int(self._offsets[-1])
        return

    def flat_index(
        self, env_idx: torch.Tensor, instance_idx: torch.Tensor, length_bin: torch.Tensor, theta_bin: torch.Tensor
    ) -> torch.Tensor:
        """Flat index of each (env, instance, length_bin, theta_bin); all inputs int64, same shape."""
        local = (instance_idx * self.n_length_bins + length_bin) * self.n_theta_bins + theta_bin
        return self.env_offsets[env_idx] + local

    def unflatten(self, flat_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Inverse of ``flat_index``: (env_idx, instance_idx, length_bin, theta_bin) of each flat index."""
        env_idx = torch.searchsorted(self.env_offsets, flat_idx, right=True) - 1
        local = flat_idx - self.env_offsets[env_idx]
        theta_bin = local % self.n_theta_bins
        length_bin = (local // self.n_theta_bins) % self.n_length_bins
        instance_idx = local // (self.n_theta_bins * self.n_length_bins)
        return env_idx, instance_idx, length_bin, theta_bin

    def uv_color_to_bin(self, uv_colors: torch.Tensor) -> torch.Tensor:
        """
        Convert UV texture colors to (length_bin, theta_bin).

        :param uv_colors: (..., C >= 3) colors in 0-255 (uint8 from the camera, or float32 as stored in h5).
            Each 8-bit value is read at its center, (c + 0.5) / 256, as a normalized UV coordinate.
        :return: (..., 2) int64 bins on ``uv_colors``' device.
        """
        rgb = torch.nan_to_num(uv_colors[..., :3].to(dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
        rgb = rgb.clamp(0.0, 255.0)
        theta = ((rgb[..., 0] + 0.5) * (self.n_theta_bins / 256.0)).long().clamp(0, self.n_theta_bins - 1)
        length = ((rgb[..., 1] + 0.5) * (self.n_length_bins / 256.0)).long().clamp(0, self.n_length_bins - 1)
        return torch.stack((length, theta), dim=-1)


class BinnedTree(BinLayout):
    """
    Per-env bin counts of shape (n_instances, n_length_bins, n_theta_bins), on top of ``BinLayout``.

    All envs share one flat int32 buffer, ``flat_counts``, indexed by ``flat_index``; ``bin_counts[env_key]`` is a
    view into it, so updating a view in place updates the buffer (never assign a new tensor to
    ``bin_counts[env_key]``), and all envs can be updated with one scatter.
    """

    def __init__(
        self,
        n_envs: int,
        unique_instances: dict,
        n_length_bins: int = 20,
        n_theta_bins: int = 36,
        device: str = "cuda:0",
    ):
        super().__init__(n_envs, unique_instances, n_length_bins, n_theta_bins, device)
        self.flat_counts = torch.zeros(self.n_flat, dtype=torch.int32, device=device)
        offsets = self._offsets
        self.bin_counts = {
            f"env_{i}": self.flat_counts[offsets[i] : offsets[i + 1]].view(n, n_length_bins, n_theta_bins)
            for i, n in enumerate(self.n_instances)
        }
        return


def frame_bin_keys(
    layout: BinLayout,
    render_ids: RenderIdTable,
    valid_mask: torch.Tensor,
    instance: torch.Tensor,
    uv_color: torch.Tensor,
    env_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Flat bin index (``BinLayout.flat_index``) of every counted pixel of one sensor's frame, all envs at once. Used
    by live binning and by capture-time pose deltas, so the two bin identically.

    :param valid_mask: (E, H, W) bool, from ``valid_pixel_mask``.
    :param instance: (E, H, W) render ids (any numeric dtype; converted to int64).
    :param uv_color: (E, H, W, >= 3) UV colors.
    :param env_mask: (E,) bool, envs to bin; None bins all.
    :return: (N,) int64 flat indices of the valid pixels; -1 where a pixel maps to no tree part (callers filter).
    """
    valid = valid_mask if env_mask is None else valid_mask & env_mask[:, None, None]
    env_idx = torch.arange(valid.shape[0], device=valid.device)[:, None, None].expand_as(valid)[valid]
    custom = render_ids.lookup(instance[valid].to(torch.int64), env_idx)
    bins = layout.uv_color_to_bin(uv_color[valid])
    keys = layout.flat_index(env_idx, custom.clamp(min=0), bins[:, 0], bins[:, 1])
    return torch.where(custom >= 0, keys, torch.full_like(keys, -1))


def _n_custom_ids(prim_path_to_custom_id: dict) -> int:
    """Return dense bin-row count from a {prim_path: custom_id} map."""
    if not prim_path_to_custom_id:
        return 0
    return max(int(v) for v in prim_path_to_custom_id.values()) + 1


def _as_int(value) -> int:
    if isinstance(value, np.ndarray):
        return int(value.item())
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return int(value)


def _is_custom_id_value(value) -> bool:
    if isinstance(value, (int, np.integer)):
        return True
    if isinstance(value, np.ndarray) and value.size == 1:
        return True
    return False


def _extract_id_to_labels(info: dict | None) -> dict:
    """Return instance idToLabels from a camera info dict, if present."""
    if not isinstance(info, dict):
        return {}
    instance_info = info.get("instance_segmentation", {})
    if not isinstance(instance_info, dict):
        return {}
    return instance_info.get("idToLabels") or instance_info.get("idsToLabels") or {}


class NBVEvaluator:
    """
    Greedy next-best-view evaluator over pre-captured poses.

    Captured poses come as capture-time pose deltas (``deltas/`` in the capture file, written by
    ``CaptureDataLogger``), loaded into memory once and scored in a batch; raw images are not needed. The old
    lazy-loading process that binned raw images on demand is kept, frozen, in ``nbv_old.py``.
    """

    def __init__(
        self,
        trial_data_path: str,
        observation_config: ObservationConfig,
        gain_config: GainConfig,
        device: str = "cuda:0",
        n_envs: int = 1,
        coverage_config: CoverageConfig | None = None,
    ) -> None:
        self.device = device
        self.n_envs = n_envs
        self.observation_config = observation_config
        self.gain_config = gain_config
        self.coverage_config = coverage_config if coverage_config is not None else CoverageConfig()

        # Everything the evaluator needs is read once here; the file is not kept open.
        with h5.File(trial_data_path, "r") as h5_file:
            trial_data = h5py_utils.h5_to_dict(h5_file, attrs_only=("sensors",))
        self.sensor_attrs = {name: group["attrs"] for name, group in trial_data["sensors"].items()}
        self.poses = torch.tensor(
            trial_data["poses"]["actual_poses"]["eef_poses"], dtype=torch.float32, device=self.device
        )
        self.skipped_poses = torch.from_numpy(
            np.ascontiguousarray(trial_data["poses"]["actual_poses"].get("skipped_poses", []))
        ).to(device=self.device)

        self.prim_path_to_custom_id = {f"env_{i}": {} for i in range(self.n_envs)}
        self.instance_semantic_weight = {}
        self.instance_class_ids = {}

        for i in range(self.n_envs):
            env_key = f"env_{i}"
            tree_group = trial_data["trees"][env_key]
            for inst_key, inst_id in tree_group.get("attrs", {}).items():
                if not str(inst_key).startswith("/World"):
                    continue
                if not _is_custom_id_value(inst_id):
                    continue
                self.prim_path_to_custom_id[env_key][str(inst_key)] = _as_int(inst_id)

            self.instance_semantic_weight[env_key] = self._build_instance_semantic_weights(env_key)
            self.instance_class_ids[env_key] = coverage_metrics.class_ids_from_prim_map(
                self.prim_path_to_custom_id[env_key], device=self.device
            )

        # Table 2 for this run's live NBV loop (render ids are only stable within one launch). Stored poses need no
        # render ids: their deltas were binned at capture time, with the capture's own render ids.
        self.live_render_ids = RenderIdTable(self.prim_path_to_custom_id, device=self.device)

        self.binned_tree = BinnedTree(
            unique_instances=self.prim_path_to_custom_id, n_envs=self.n_envs, device=self.device
        )

        # every captured pose's predicted delta, in memory (see _load_pose_deltas)
        self._load_pose_deltas(trial_data["deltas"], n_poses=self.poses.shape[1])
        # last seen Camera.frame per sensor, so live binning only counts freshly rendered frames
        self._last_frames: dict[str, torch.Tensor] = {}
        # optional LapTimer (scripts/utils/profiling.py), set by the caller with --profile; laps sub-steps of scoring
        self.timer = None
        return

    def close(self) -> None:
        """Nothing to release (the capture file is read in ``__init__``); kept for the context-manager API."""
        return

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return

    def _semantic_weight_from_prim_path(self, prim_path: str) -> float:
        """Map a tree prim path to its class gain (see ``instance_class``); unknown classes get 1.0."""
        cls = instance_class(prim_path)
        return float(self.gain_config.branch_gains[cls]) if cls in self.gain_config.branch_gains else 1.0

    def reset_observations(self) -> None:
        """
        Forget every live observation: zero the bin counts (all envs) and the per-sensor frame counters, so the next
        ``update_bin_count_scores_from_observation`` starts as on a fresh evaluator. Capture data (poses, pose
        deltas) and the render-id table (a lookup, not counts) are kept. Used between the S baseline and NBV.
        """
        self.binned_tree.flat_counts.zero_()  # bin_counts are views of it
        self._last_frames.clear()
        return

    def instance_coverage(
        self, min_bins: tuple[int, ...] | None = None, with_hits: bool = True
    ) -> dict[str, dict[str, dict]]:
        """
        Instance detection from the live bin counts, per env: ``"seen"`` (the coverage objective,
        ``coverage_metrics.instance_coverage_bins``: >= k bins with >= ``bin_min_hits`` hits each) and, for comparison
        with earlier runs, ``"seen_hits"`` (``coverage_metrics.instance_coverage``: >= k hits in total, at
        ``coverage_config.instance_min_hits``).

        Reported alongside (with ``with_hits``), at each per-bin hit threshold m in ``report_bin_min_hits``:
        ``"seen_by_bin_hits"`` ({m: {k: fraction}}, the same detection with bins needing >= m hits) and
        ``"bin_fraction"`` ({m: mean fraction of an instance's bins with >= m hits}).

        :param min_bins: bin thresholds; defaults to ``coverage_config.instance_min_bins``.
        :param with_hits: also compute the reported extras (skip them for per-step checks that only need ``"seen"``).
        :return: ``{env_key: {cls: {"n_instances": int, "seen": {k: fraction}, ...}}}``.
        """
        cfg = self.coverage_config
        min_bins = tuple(cfg.instance_min_bins if min_bins is None else min_bins)
        coverage = {}
        for env_key, counts in self.binned_tree.bin_counts.items():
            class_ids = self.instance_class_ids[env_key]
            by_bins = coverage_metrics.instance_coverage_bins(counts, class_ids, min_bins, cfg.bin_min_hits)
            if not with_hits:
                coverage[env_key] = by_bins
                continue
            by_hits = coverage_metrics.instance_coverage(counts, class_ids, tuple(cfg.instance_min_hits))
            by_m = {m: coverage_metrics.instance_coverage_bins(counts, class_ids, min_bins, m)
                    for m in cfg.report_bin_min_hits}  # fmt: skip
            fractions = coverage_metrics.bin_fraction(counts, class_ids, tuple(cfg.report_bin_min_hits))
            coverage[env_key] = {
                cls: {**stats, "seen_hits": by_hits[cls]["seen"],
                      "seen_by_bin_hits": {m: by_m[m][cls]["seen"] for m in by_m}, "bin_fraction": fractions[cls]}
                for cls, stats in by_bins.items()
            }  # fmt: skip
        return coverage

    def tree_bin_fraction(self, min_hits: int) -> dict[int, float]:
        """
        Per env id: the fraction of the whole tree's bins (every instance, n_instances x L x T, class-agnostic) with
        >= ``min_hits`` hits, from the live counts; the "total" of ``coverage_metrics.bin_fraction``. What the NSGA
        objectives measure.
        """
        return {
            int(env_key.split("_")[-1]): float((counts >= min_hits).float().mean())
            for env_key, counts in self.binned_tree.bin_counts.items()
        }

    def instance_extent_per_instance(self, env_key: str, min_hits: int) -> dict[str, torch.Tensor]:
        """Per-instance extent of one env at threshold ``min_hits`` (``coverage_metrics.instance_extent_per_instance``)."""
        return coverage_metrics.instance_extent_per_instance(
            self.binned_tree.bin_counts[env_key], self.instance_class_ids[env_key], min_hits, self.coverage_config
        )

    def instance_extent(self, min_hits: tuple[int, ...] | None = None) -> dict[str, dict[str, dict]]:
        """
        Per-class extent from the live bin counts (``coverage_metrics.instance_extent``), per env.

        :return: ``{env_key: {cls: {k: {"length_coverage", "theta_coverage", "continuous"}}}}``.
        """
        min_hits = tuple(self.coverage_config.instance_min_hits if min_hits is None else min_hits)
        return {
            env_key: coverage_metrics.instance_extent(
                counts, self.instance_class_ids[env_key], min_hits, self.coverage_config
            )
            for env_key, counts in self.binned_tree.bin_counts.items()
        }

    def _build_instance_semantic_weights(self, env_key: str) -> torch.Tensor:
        """Build a (n_instances,) tensor of class weights indexed by custom id."""
        prim_map = self.prim_path_to_custom_id[env_key]
        n_instances = _n_custom_ids(prim_map)
        weights = torch.ones(n_instances, dtype=torch.float32, device=self.device)
        for prim_path, custom_id in prim_map.items():
            weights[int(custom_id)] = self._semantic_weight_from_prim_path(prim_path)
        return weights

    def _filter_pose_candidates(
        self, env_ids: torch.Tensor, closest_idxs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate env IDs and keep only candidate rows for requested envs and non-skipped poses."""
        if env_ids.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=self.device), torch.empty(
                (0, 2), dtype=torch.long, device=self.device
            )

        if env_ids.max() >= self.n_envs or env_ids.min() < 0:
            raise ValueError(f"Invalid env_ids: {env_ids}. All envs must be in range [0, {self.n_envs - 1}].")

        env_ids = env_ids.to(device=self.device).reshape(-1)
        filtered = closest_idxs[~torch.isin(closest_idxs[:, 1], self.skipped_poses)]
        filtered = filtered[torch.isin(filtered[:, 0], env_ids)]
        return env_ids, filtered

    def _load_pose_deltas(self, deltas: dict, n_poses: int) -> None:
        """
        Load the capture-time pose deltas (``deltas/env_<i>``, see ``CaptureDataLogger._setup_pose_deltas``) into the
        scoring form, summed over sensors: per env, flat bin indices (n,) int64 into ``binned_tree.flat_counts``,
        [count, class weight] (2, n) float32, and ``pose_offsets`` (n_poses + 1,) so pose p is rows
        ``[offsets[p], offsets[p + 1])``, sorted by flat index.

        The pixel mask was applied at capture; its settings must match this evaluator's (live binning uses them too).
        """
        attrs = deltas["attrs"]
        tree = self.binned_tree
        if float(attrs["max_incidence_deg"]) != float(self.observation_config.max_incidence_angle):
            raise ValueError(
                f"capture deltas were masked at {float(attrs['max_incidence_deg'])} deg incidence, but "
                f"ObservationConfig.max_incidence_angle is {self.observation_config.max_incidence_angle}: predicted and "
                "live binning would disagree"
            )
        if (int(attrs["n_length_bins"]), int(attrs["n_theta_bins"])) != (tree.n_length_bins, tree.n_theta_bins):
            raise ValueError(
                f"capture deltas use {int(attrs['n_length_bins'])} x {int(attrs['n_theta_bins'])} bins, "
                f"the evaluator {tree.n_length_bins} x {tree.n_theta_bins}"
            )

        self._delta_flat, self._delta_values, self._delta_offsets = {}, {}, {}
        for env_id in range(self.n_envs):
            group = deltas[f"env_{env_id}"]
            offsets = np.asarray(group["pose_offsets"], dtype=np.int64)
            if offsets.shape != (n_poses + 1,):
                raise ValueError(f"env_{env_id}: pose_offsets has shape {offsets.shape}, expected ({n_poses + 1},)")
            rows = {k: torch.from_numpy(np.asarray(group[k]).astype(np.int64)).to(self.device)
                    for k in ("instance_idx", "length_bin", "theta_bin", "count")}  # fmt: skip
            pose_of_row = torch.repeat_interleave(
                torch.arange(n_poses, device=self.device), torch.from_numpy(np.diff(offsets)).to(self.device)
            )
            flat = tree.flat_index(
                torch.full_like(rows["instance_idx"], env_id), rows["instance_idx"], rows["length_bin"], rows["theta_bin"]
            )
            # sum the sensors' rows of each (pose, bin); unique() also sorts by pose, then flat index
            keys, inverse = torch.unique(pose_of_row * tree.n_flat + flat, return_inverse=True)
            counts = torch.zeros(keys.shape[0], dtype=torch.int64, device=self.device).index_add_(0, inverse, rows["count"])
            pose, flat = keys // tree.n_flat, keys % tree.n_flat
            instance_idx = tree.unflatten(flat)[1]
            weights = self.instance_semantic_weight[f"env_{env_id}"][instance_idx]
            self._delta_flat[env_id] = flat
            self._delta_values[env_id] = torch.stack((counts.to(torch.float32), weights.to(torch.float32)))
            self._delta_offsets[env_id] = torch.searchsorted(pose, torch.arange(n_poses + 1, device=self.device)).cpu().numpy()
        return

    def _get_pose_rows(self, env_id: int, pose_ids: np.ndarray) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Scoring rows of each pose in ``pose_ids``: (flat bin indices (n,), [count, class weight] (2, n)) views."""
        offsets, flat, values = self._delta_offsets[env_id], self._delta_flat[env_id], self._delta_values[env_id]
        return [(flat[offsets[p] : offsets[p + 1]], values[:, offsets[p] : offsets[p + 1]]) for p in pose_ids]

    def _get_pose_deltas(self, env_id: int, pose_ids: np.ndarray) -> list[torch.Tensor]:
        """Sparse (n_instances, n_length_bins, n_theta_bins) pose deltas for ``pose_ids`` (rebuilt from the cache)."""
        shape = self.binned_tree.bin_counts[f"env_{env_id}"].shape
        deltas = []
        for flat_idx, values in self._get_pose_rows(env_id, pose_ids):
            _, instance_idx, length_bin, theta_bin = self.binned_tree.unflatten(flat_idx)
            deltas.append(
                torch.sparse_coo_tensor(
                    torch.stack((instance_idx, length_bin, theta_bin)),
                    values[0].to(self.binned_tree.flat_counts.dtype),
                    size=shape,
                    is_coalesced=True,  # a pose's rows are sorted by flat index and unique
                )
            )
        return deltas

    def score_pose_delta(
        self, pose_delta: torch.Tensor, live_counts: torch.Tensor, instance_weights: torch.Tensor
    ) -> float:
        """
        Compute a score for a candidate pose delta without mutating live bin state.

        Predicted bin gains from all sensors (already summed into ``pose_delta``) are
        weighted by each instance's semantic class.

        :param pose_delta: Coalesced sparse count delta with shape (n_instances, n_length_bins, n_theta_bins).
        :param live_counts: Current bin counts with the same shape as ``pose_delta``.
        :param instance_weights: Per-instance class weights, shape (n_instances,).
        :return: A float score for the pose delta.
        """
        observed = pose_delta.values() > 0
        if not torch.any(observed):
            return 0.0

        instance_idxs, length_idxs, theta_idxs = pose_delta.indices()[:, observed]
        projected_counts = (
            live_counts[instance_idxs, length_idxs, theta_idxs] + pose_delta.values()[observed]
        ).to(dtype=torch.float32)
        gains = self.gain_config.saturation_lambda / (
            1 + torch.exp(self.gain_config.steepness * (projected_counts - self.gain_config.n_midpoint))
        )
        weighted_gains = gains * instance_weights[instance_idxs]
        return float(weighted_gains.sum().item())

    def get_closest_pose_idxs(self, curr_poses: torch.Tensor):
        """Get closest poses to the current pose within a specified radius."""
        dists = (self.poses[:, :, :3] - curr_poses[:, None, :3]).norm(dim=-1)
        mask = dists <= self.observation_config.pose_search_radius

        search_count = 1
        while not torch.any(mask):
            mask = dists <= self.observation_config.pose_search_radius * 1.1 * search_count
            search_count += 1

        return torch.nonzero(mask, as_tuple=False)

    def get_candidate_pose_idxs(
        self,
        curr_poses: torch.Tensor,
        env_ids: list[int],
        visited: torch.Tensor | None = None,
        max_radius: float = float("inf"),
    ) -> tuple[torch.Tensor, list[int]]:
        """
        Per env: unvisited, non-skipped captured poses near the current EEF pose.

        The search radius starts at ``pose_search_radius`` and grows (x1.1, x2.2, ... of it) until it reaches the
        nearest eligible pose. An env whose nearest eligible pose is farther than ``max_radius`` (or that has none
        left) is exhausted.

        :param curr_poses: (n_envs, >=3) current EEF poses in world frame.
        :param visited: (n_envs, n_poses) bool, poses already used as goals.
        :return: ((N, 2) candidate (env_id, pose_id) rows, list of exhausted env ids).
        """
        base_radius = self.observation_config.pose_search_radius
        eligible = torch.ones(self.poses.shape[:2], dtype=torch.bool, device=self.device)
        if self.skipped_poses.numel() > 0:
            eligible[:, self.skipped_poses.long()] = False
        if visited is not None:
            eligible &= ~visited.to(self.device)

        rows, exhausted = [], []
        for env_id in env_ids:
            dists = (self.poses[env_id, :, :3] - curr_poses[env_id, :3].to(self.device)).norm(dim=-1)
            if not bool(eligible[env_id].any()):
                exhausted.append(env_id)
                continue
            nearest = float(dists[eligible[env_id]].min())
            if nearest > max_radius:
                exhausted.append(env_id)
                continue
            radius, k = base_radius, 1
            while radius < nearest:  # same growth schedule as get_closest_pose_idxs
                radius, k = base_radius * 1.1 * k, k + 1
            pose_ids = torch.nonzero(eligible[env_id] & (dists <= radius), as_tuple=False)[:, 0]
            rows.append(torch.stack([torch.full_like(pose_ids, env_id), pose_ids], dim=1))
        candidates = torch.cat(rows) if rows else torch.empty((0, 2), dtype=torch.long, device=self.device)
        return candidates, exhausted

    def compute_env_info_gain_from_pose_idxs(
        self, env_ids: torch.Tensor, closest_idxs: torch.Tensor, return_scores: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Score each env's candidate poses against its live bin counts and return the best (env_id, pose_id) pairs.

        All candidates of all envs are scored in one batch: their cached rows are concatenated, every row's gain
        is computed at once against ``flat_counts``, and each candidate's rows are summed in a padded
        (n_candidates, max_rows) matrix. A row sum has a fixed order, unlike an atomic scatter-add, so scores do
        not change between runs. Same score as ``score_pose_delta`` per candidate (up to float rounding).

        Candidate rows come from the in-memory pose deltas. Does not mutate live bin state. Envs with no remaining
        candidates are omitted; the rest are returned in ``env_ids`` order.

        :param return_scores: also return each returned pair's predicted score, shape (N,).
        """
        env_ids, candidates = self._filter_pose_candidates(env_ids, closest_idxs)
        empty = torch.empty((0, 2), dtype=torch.long, device=self.device)
        if candidates.numel() == 0:
            return (empty, torch.empty((0,), dtype=torch.float32, device=self.device)) if return_scores else empty
        candidates = torch.unique(candidates.to(self.device), dim=0)  # sorted by env, then pose id

        # gather every candidate's rows (pose ids on the CPU to slice the per-env delta tables)
        rows = []
        cand_list = candidates.tolist()
        for env_id in sorted({e for e, _ in cand_list}):
            pose_ids = np.array([p for e, p in cand_list if e == env_id], dtype=np.int64)
            rows.extend(self._get_pose_rows(env_id, pose_ids))
        if self.timer is not None:
            self.timer.lap("gather_pose_rows")
        lengths = [flat_idx.numel() for flat_idx, _ in rows]
        n_candidates, max_rows = len(rows), max(lengths)
        flat_idx = torch.cat([r[0] for r in rows])
        counts, weights = torch.cat([r[1] for r in rows], dim=1)

        # every row's gain at once (same curve as score_pose_delta)
        g = self.gain_config
        projected = self.binned_tree.flat_counts[flat_idx].to(torch.float32) + counts
        gains = g.saturation_lambda / (1 + torch.exp(g.steepness * (projected - g.n_midpoint))) * weights

        # per-candidate sums: row k of the padded matrix holds candidate k's gains
        lengths_t = torch.tensor(lengths, dtype=torch.long, device=self.device)
        cand_of_row = torch.repeat_interleave(torch.arange(n_candidates, device=self.device), lengths_t)
        starts = torch.cumsum(lengths_t, dim=0) - lengths_t
        col = torch.arange(flat_idx.numel(), device=self.device) - starts[cand_of_row]
        padded = torch.zeros((n_candidates, max_rows), dtype=torch.float32, device=self.device)
        padded[cand_of_row, col] = gains
        scores = padded.sum(dim=1)

        # best per env; ties go to the first candidate, i.e. the lowest pose id (candidates are sorted)
        env_of_cand = candidates[:, 0]
        best_score = torch.full((self.n_envs,), -torch.inf, device=self.device)
        best_score = best_score.scatter_reduce(0, env_of_cand, scores, reduce="amax")
        cand_idx = torch.arange(n_candidates, device=self.device)
        is_best = scores == best_score[env_of_cand]
        first_best = torch.full((self.n_envs,), n_candidates, dtype=torch.long, device=self.device)
        first_best = first_best.scatter_reduce(
            0, env_of_cand, torch.where(is_best, cand_idx, n_candidates), reduce="amin"
        )
        picked = first_best[env_ids]
        picked = picked[picked < n_candidates]  # envs without candidates are omitted
        best = candidates[picked]
        if self.timer is not None:
            self.timer.lap("score_candidates")
        if return_scores:
            return best, scores[picked]
        return best

    def _observation_torch(self, value) -> torch.Tensor:
        """Return a live observation as a torch tensor without copying Warp storage."""
        if isinstance(value, torch.Tensor):
            return value
        torch_view = getattr(value, "torch", None)
        if isinstance(torch_view, torch.Tensor):
            return torch_view
        raise TypeError(f"Expected a torch.Tensor or ProxyArray, got {type(value).__name__}")

    def _prepare_live_sensor_batch(self, sensor_name: str, sensor_data: object) -> dict | None:
        """
        Read one sensor's live CameraData for all envs and apply ``valid_pixel_mask``.

        Depth limits come from the capture file's sensor attrs (same rig); the orientation is ``quat_w_ros``.
        Returns None if the sensor lacks the albedo output, instance segmentation, depth, or normals.
        """
        output = getattr(sensor_data, "output", None)
        info = getattr(sensor_data, "info", None)
        if output is None or info is None:
            return None
        if any(k not in output for k in (_UV_COLOR_KEY, "instance_segmentation", "depth", "normals")):
            return None

        instance = self._observation_torch(output["instance_segmentation"])
        depth = self._observation_torch(output["depth"])
        instance = instance.squeeze(-1) if instance.dim() == 4 else instance
        depth = depth.squeeze(-1) if depth.dim() == 4 else depth
        attrs = self.sensor_attrs[sensor_name]
        valid = valid_pixel_mask(
            depth=depth,
            normals=self._observation_torch(output["normals"])[..., :3],
            sensor_quat=self._observation_torch(sensor_data.quat_w_ros),
            z_near=attrs["z_near"],
            z_far=attrs["z_far"],
            max_incidence_deg=self.observation_config.max_incidence_angle,
            convention="ros",
        )
        return {
            "uv_color": self._observation_torch(output[_UV_COLOR_KEY])[..., :3],
            "instance_segmentation": instance,
            "valid_mask": valid,
            "id_to_labels": _extract_id_to_labels(info),
        }

    def _fresh_envs(self, sensor_name: str, frame: torch.Tensor | None) -> torch.Tensor | None:
        """
        Per-env bool mask of envs whose camera rendered a new frame since the last call; None means "all".

        Between renders (``update_period`` = 1 / data_rate_hz) ``sensor.data`` keeps returning the previous frame,
        so binning every physics step would count each real frame several times.
        """
        if frame is None:
            return None
        frame = self._observation_torch(frame).to(device=self.device).reshape(-1)
        last = self._last_frames.get(sensor_name)
        fresh = torch.ones_like(frame, dtype=torch.bool) if last is None else frame != last
        self._last_frames[sensor_name] = frame.clone()
        return fresh

    def update_bin_count_scores_from_observation(
        self, env_ids: torch.Tensor, observations: dict, frames: dict[str, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]]]:
        """
        Update live bin counts from a batch of observations, all envs and sensors at once.

        Every counted pixel becomes one flat bin index; one ``unique`` gives the per-bin counts for all envs, one
        ``index_add_`` updates the counts, and one ``bincount`` gives each env's number of newly observed bins.

        :param env_ids: Environment IDs for each observation row.
        :param observations: Per-sensor CameraData keyed by sensor name.
        :param frames: Per-sensor ``Camera.frame`` (per-env render counters). Sensors/envs whose counter did not
            advance since the previous call are skipped. None bins every observation (no rate limiting).
        :return: Tuple of (info_gains, pose_deltas_by_env, sparse_bin_updates_by_env). ``info_gains`` has one entry
            per ``env_ids`` row (bins that went from 0 to > 0); ``pose_deltas_by_env`` holds sparse COO
            (n_instances, n_length_bins, n_theta_bins) count deltas, like ``_get_pose_deltas``.
        """
        if env_ids.numel() == 0:
            return torch.empty((0,), dtype=torch.float32, device=self.device), {}, {}

        tree = self.binned_tree
        env_ids = env_ids.to(device=self.device).reshape(-1)
        selected = torch.zeros(self.n_envs, dtype=torch.bool, device=self.device)
        selected[env_ids] = True

        keys = []
        for sensor_name, sensor_data in observations.items():
            sensor_batch = self._prepare_live_sensor_batch(sensor_name, sensor_data)
            fresh = self._fresh_envs(sensor_name, None if frames is None else frames[sensor_name])
            if sensor_batch is None:
                continue
            self.live_render_ids.update(sensor_batch["id_to_labels"])  # render ids not seen before, all envs
            keys.append(
                frame_bin_keys(
                    tree,
                    self.live_render_ids,
                    sensor_batch["valid_mask"],
                    sensor_batch["instance_segmentation"],
                    sensor_batch["uv_color"],
                    env_mask=selected if fresh is None else selected & fresh,
                )
            )
        keys = torch.cat(keys) if keys else torch.empty((0,), dtype=torch.int64, device=self.device)
        keys = keys[keys >= 0]

        # one pass over all envs: per-bin counts, newly observed bins, in-place update of every env's view
        flat_bins, counts = torch.unique(keys, return_counts=True)  # sorted, so grouped by env then (inst, l, t)
        newly_seen = tree.flat_counts[flat_bins] == 0
        tree.flat_counts.index_add_(0, flat_bins, counts.to(tree.flat_counts.dtype))
        env_of_bin, instance_idx, length_bin, theta_bin = tree.unflatten(flat_bins)
        gains = torch.bincount(env_of_bin, weights=newly_seen.to(torch.float32), minlength=self.n_envs)
        info_gains = gains.to(torch.float32)[env_ids]

        # split into per-env outputs (one sync for the sizes)
        sizes = torch.bincount(env_of_bin, minlength=self.n_envs).tolist()
        per_env = zip(*(t.split(sizes) for t in (instance_idx, length_bin, theta_bin, counts)))
        selected_envs = set(env_ids.tolist())
        pose_deltas_by_env, sparse_bin_updates_by_env = {}, {}
        for env_id, (inst, length, theta, count) in enumerate(per_env):
            if env_id not in selected_envs:
                continue
            env_key = f"env_{env_id}"
            sparse_bin_updates_by_env[env_key] = {
                "instance_idx": inst,
                "length_bin": length,
                "theta_bin": theta,
                "count_delta": count,
            }
            pose_deltas_by_env[env_key] = torch.sparse_coo_tensor(
                torch.stack((inst, length, theta)),
                count.to(tree.flat_counts.dtype),
                size=tree.bin_counts[env_key].shape,
                is_coalesced=True,  # unique() output: sorted, no duplicates
            )
        return info_gains, pose_deltas_by_env, sparse_bin_updates_by_env


if __name__ == "__main__":
    import sys

    start_pose_w = torch.tensor(
        [
            [2.0977, 1.0163, 2.0615, -0.7144, -0.0093, 0.0095, 0.6996],
            [-2.9023, 1.0163, 2.0615, -0.7144, -0.0093, 0.0095, 0.6996],
        ],
        dtype=torch.float32,
        device="cuda:0",
    )

    with NBVEvaluator(
        trial_data_path=sys.argv[1],
        n_envs=start_pose_w.shape[0],
        observation_config=ObservationConfig(),
        gain_config=GainConfig(),
    ) as nbv_evaluator:
        closest_idxs = nbv_evaluator.get_closest_pose_idxs(curr_poses=start_pose_w)
        best_poses = nbv_evaluator.compute_env_info_gain_from_pose_idxs(
            env_ids=torch.arange(start_pose_w.shape[0], device=nbv_evaluator.device), closest_idxs=closest_idxs
        )
        print(best_poses)
