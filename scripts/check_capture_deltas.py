#!/usr/bin/env python3
"""
Check a capture's stored pose deltas against the raw images they were computed from.

Every (env, pose, sensor) delta in ``deltas/`` is recomputed from the raw images with the old, independent binning
path in ``nbv/nbv_old.py`` (per-env render-id lookup tables, ``_load_masked_sensor_batch`` ->
``_accumulate_pose_delta_from_sensor``) and must match exactly. Exits 1 on any mismatch.

    python scripts/check_capture_deltas.py <capture.h5> --raw <raw dump.h5>

``--raw`` defaults to the capture's ``raw_data_path`` attr (written with ``evaluate_rig.py --save-raw``), or to the
capture itself if it holds the raw images.

Runs without Isaac Sim: the package's Omniverse UI imports are stubbed, as in ``tests/conftest.py``.
"""
import argparse
import sys
from unittest import mock

import h5py
import numpy as np
import torch

# The package __init__ registers a UI extension that imports omni.ext / omni.ui, which only exist inside Kit.
for _module in ("omni", "omni.ext", "omni.ui"):
    sys.modules.setdefault(_module, mock.MagicMock())
sys.modules["omni.ext"].IExt = type("IExt", (), {})

from isaaclab_sensor_learning.nbv import nbv_old  # noqa: E402

FIELDS = ("instance_idx", "length_bin", "theta_bin", "sensor_idx", "count")


def _raw_path(capture_path: str, raw: str | None) -> str:
    if raw:
        return raw
    with h5py.File(capture_path, "r") as f:
        stored = str(f.attrs.get("raw_data_path", ""))
        if stored:
            return stored
        if "albedo" in f[f"sensors/{_sensor_names(f)[0]}"]:
            return capture_path
    raise SystemExit(f"{capture_path} has no raw images and no raw_data_path; pass --raw")


def _sensor_names(f: h5py.File) -> list[str]:
    return [s.decode() if isinstance(s, bytes) else str(s) for s in f["deltas"].attrs["sensor_names"]]


def check(capture_path: str, raw_path: str, device: str, batch: int = 50) -> int:
    """Number of mismatching (env, pose, sensor) deltas; prints a summary."""
    with h5py.File(capture_path, "r") as f:
        sensors = _sensor_names(f)
        n_envs = int(f.attrs["num_envs"])
        max_incidence = float(f["deltas"].attrs["max_incidence_deg"])
        deltas = {
            e: ({k: f[f"deltas/env_{e}/{k}"][()].astype(np.int64) for k in FIELDS}, f[f"deltas/env_{e}/pose_offsets"][()])
            for e in range(n_envs)
        }
    obs_cfg = nbv_old.ObservationConfig(max_incidence_angle=max_incidence)
    old = nbv_old.NBVEvaluator(raw_path, obs_cfg, nbv_old.GainConfig(), device=device, n_envs=n_envs)

    mismatches = n_checked = n_hits = n_rows = 0
    with old:
        n_poses = old.poses.shape[1]
        for e in range(n_envs):
            rows, offsets = deltas[e]
            if offsets.shape != (n_poses + 1,):
                raise SystemExit(f"env_{e}: pose_offsets has shape {offsets.shape}, the raw dump has {n_poses} poses")
            rows = {k: torch.from_numpy(v).to(device) for k, v in rows.items()}
            n_rows += int(offsets[-1])
            lut = old.h5_render_id_lut[f"env_{e}"]
            for start in range(0, n_poses, batch):
                pose_ids = np.arange(start, min(start + batch, n_poses))
                for s_idx, name in enumerate(sensors):
                    sensor_batch = old._load_masked_sensor_batch(name, e, pose_ids)
                    for k, p in enumerate(pose_ids):
                        want = torch.zeros_like(old.binned_tree.bin_counts[f"env_{e}"])
                        old._accumulate_pose_delta_from_sensor(want, sensor_batch, k, lut)
                        sl = slice(int(offsets[p]), int(offsets[p + 1]))
                        mine = rows["sensor_idx"][sl] == s_idx
                        got = torch.zeros_like(want)
                        index = tuple(rows[k_][sl][mine] for k_ in ("instance_idx", "length_bin", "theta_bin"))
                        got.index_put_(index, rows["count"][sl][mine].to(got.dtype), accumulate=True)
                        n_checked += 1
                        n_hits += int(want.sum())
                        if not torch.equal(got, want):
                            mismatches += 1
                            if mismatches <= 10:
                                print(f"MISMATCH env {e} pose {p} sensor {name}: "
                                      f"stored {int(got.sum())} hits, raw {int(want.sum())}")  # fmt: skip
    print(f"[CHECK]: {n_checked} (env, pose, sensor) deltas, {n_hits} hits, {n_rows} rows: {mismatches} mismatches")
    return mismatches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture", help="capture file with deltas/")
    parser.add_argument("--raw", default=None, help="raw dump (default: the capture's raw_data_path attr)")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    raw = _raw_path(args.capture, args.raw)
    print(f"[CHECK]: deltas from {args.capture}, raw images from {raw}")
    sys.exit(1 if check(args.capture, raw, args.device) else 0)
    return


if __name__ == "__main__":
    main()
