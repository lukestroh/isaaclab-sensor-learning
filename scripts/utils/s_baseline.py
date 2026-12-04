#!/usr/bin/env python3
"""
The S-shaped baseline path: a fixed raster scan that every rig follows, for comparison with NBV.

Waypoints are capture-grid poses (``trial_setup.default_discrete_poses``, robot base frame), so every one of them has
a captured joint solution (``joint_states.h5``, same row order), which the motion controller uses as its stuck
fallback. The grid is a cylindrical shell whose axis runs along the slider (base x), at 5 x positions (-0.4 ... 0.4 m)
and 40 (depth y, height z) pairs; a straight horizontal row at fixed (y, z) is therefore a line of grid poses at
constant standoff.

The path: ``S_ROWS_YZ`` rows from the top down, starting at the top-left corner (left = -x, seen from behind the
robot facing the tree): top row left to right, down, middle row right to left, down, bottom row left to right, ending
at the bottom-right corner. The row changes are then at +x (top -> middle) and -x (middle -> bottom); the arm's
default pose reaches the left side best. Each row is swept along x (alternating direction), with the end-effector
held straight on (its z axis along +y, toward the tree; ``STRAIGHT_ON_QUAT``) throughout, so the motion is pure
translation. ``S_POINTS_PER_ROW`` grid x positions per row (the row ends, plus intermediate points if > 2).
"""
import numpy as np

# End-effector straight on: its z axis along base +y (toward the tree), x axis along +x. [qx, qy, qz, qw]
STRAIGHT_ON_QUAT = np.array([-np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
# Rows in visiting order, top to bottom, as (depth y, height z) grid pairs (m, base frame). The top and bottom rows are
# the grid's 1.84 / 0.96 m pair at 1.062 m depth; the middle row the grid's 1.40 m height nearest that depth (1.025 m,
# 3.7 cm closer). They span the grid's reachable heights (0.86 ... 1.94 m) with 0.44 m between rows. (Before
# 2026-11-30 the path ran bottom-up from the bottom-left corner; its bottom -> middle row change at +x arced 17 cm off
# the straight line.)
S_ROWS_YZ = ((1.062, 1.840), (1.025, 1.400), (1.062, 0.960))
S_POINTS_PER_ROW = 5  # every grid x position (0.2 m apart); see .claude/changelog.md 2026-11-20 for the comparison
# Row changes split into shorter steps: {row change index (0 = first row -> second): number of steps}. The top ->
# middle change at +x (the arm reaching past the slider's limit) is a 0.44 m move; it is split in 2 (~0.22 m, like the
# 0.2 m in-row steps). Its intermediate goal is off the capture grid: no captured joint solution (no stuck fallback).
S_SPLIT_ROW_CHANGES = {0: 2}


def _quat_angle_deg(q: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    return np.degrees(2.0 * np.arccos(np.clip(np.abs(q @ q_ref), 0.0, 1.0)))


def s_waypoint_pose_ids(
    grid_poses: np.ndarray,
    rows_yz=S_ROWS_YZ,
    points_per_row: int = S_POINTS_PER_ROW,
    tol_m: float = 1e-3,
    tol_deg: float = 0.1,
) -> list[int]:
    """
    Indices into ``grid_poses`` ((N, 7) base-frame [x, y, z, qx, qy, qz, qw], capture row order) of the S path, in
    visiting order (``rows_yz`` order: top row first): row 0 from -x to +x, row 1 back, row 2 forward again.

    Raises if a row has no straight-on grid poses at its (y, z), or fewer x positions than ``points_per_row``: the
    path must not silently change with the grid.
    """
    grid_poses = np.asarray(grid_poses, dtype=np.float64)
    if points_per_row < 2:
        raise ValueError(f"points_per_row must be >= 2 (the row ends), got {points_per_row}")
    straight = _quat_angle_deg(grid_poses[:, 3:7], STRAIGHT_ON_QUAT) < tol_deg
    path = []
    for row, (y, z) in enumerate(rows_yz):
        at_yz = (np.abs(grid_poses[:, 1] - y) < tol_m) & (np.abs(grid_poses[:, 2] - z) < tol_m)
        on_row = np.flatnonzero(straight & at_yz)
        if len(on_row) == 0:
            raise ValueError(f"S row {row} (y {y}, z {z}): no straight-on grid pose there")
        xs = grid_poses[on_row, 0]
        if len(np.unique(np.round(xs, 6))) != len(xs):
            raise ValueError(f"S row {row}: several straight-on grid poses share an x position")
        on_row = on_row[np.argsort(xs)]  # -x to +x
        if len(on_row) < points_per_row:
            raise ValueError(f"S row {row}: {len(on_row)} grid x positions, fewer than points_per_row {points_per_row}")
        keep = np.unique(np.round(np.linspace(0, len(on_row) - 1, points_per_row)).astype(int))  # ends always kept
        ids = on_row[keep].tolist()
        path += ids if row % 2 == 0 else ids[::-1]
    return path


def s_path(
    grid_poses: np.ndarray,
    rows_yz=S_ROWS_YZ,
    points_per_row: int = S_POINTS_PER_ROW,
    split_row_changes: dict | None = None,
) -> tuple[np.ndarray, list[int]]:
    """
    The S path's goals in visiting order: the grid waypoints of ``s_waypoint_pose_ids``, with the row changes in
    ``split_row_changes`` (default ``S_SPLIT_ROW_CHANGES``) divided into equal straight-line steps.

    :return: (M, 7) goal poses (base frame, straight on), and per goal its grid row index (-1 for an inserted,
        off-grid goal: it has no captured joint solution).
    """
    split = S_SPLIT_ROW_CHANGES if split_row_changes is None else split_row_changes
    grid_poses = np.asarray(grid_poses, dtype=np.float64)
    ids = s_waypoint_pose_ids(grid_poses, rows_yz, points_per_row)
    n_changes = len(rows_yz) - 1
    if any(not 0 <= c < n_changes for c in split) or any(n < 1 for n in split.values()):
        raise ValueError(f"split_row_changes {split}: row changes are 0..{n_changes - 1}, steps >= 1")
    poses, grid_ids = [], []
    for i, pose_id in enumerate(ids):
        row, pos = divmod(i, points_per_row)
        if pos == 0 and row > 0 and split.get(row - 1, 1) > 1:  # first goal of a row: insert the change's steps
            start, end = grid_poses[ids[i - 1], :3], grid_poses[pose_id, :3]
            n = split[row - 1]
            for k in range(1, n):
                poses.append(np.r_[start + (end - start) * k / n, STRAIGHT_ON_QUAT])
                grid_ids.append(-1)
        poses.append(grid_poses[pose_id])
        grid_ids.append(pose_id)
    return np.asarray(poses), grid_ids
