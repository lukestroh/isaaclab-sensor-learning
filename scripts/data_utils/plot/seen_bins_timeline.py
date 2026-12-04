#!/usr/bin/env python3
"""
What the robot saw, over time: one env's tree with its seen bins as footprints (as plot_seen_bins.py), a time slider,
the EEF path drawn up to the slider's time, and a marker where the goal of the time objective (the reference bin
fraction of the whole tree; instance coverage for evals before 2026-11-22) was met.

    python scripts/plot_seen_bins_timeline.py --eval data/runs/<run_id>/evals/<rig_id>/nbv.h5 --env 0 --show
    python scripts/plot_seen_bins_timeline.py --eval <...>/nbv.h5 --style first-seen    # static: color = first seen

``--style slider`` (default): a bin appears when it is first seen (>= --min-hits hits; never drawn before) and is
colored by its hits so far (log scale, reversed: few hits bright). The geometry is sent once: bins are grouped by
the slider step in which they are first seen, one mesh per group, and each step only switches groups on and updates
their colors (~15 MB plus ~0.4 MB per step for a 58k-bin env: 40 steps ~31 MB, 90 steps ~50 MB).

``--style first-seen``: one static figure, each seen bin colored by the time it was first seen, the EEF path colored
by time on the same scale.

The goal time comes from the eval's metrics.json (``time_to_reference_s``, the value the objectives use) or, for evals
without one, from the bin log: a bin is seen once it has --min-hits hits, and the goal is met when the
--reference-bin-fraction of all the tree's bins is. Runs outside Isaac Sim.
"""
import argparse
import json
import os
import sys
import webbrowser

import h5py
import numpy as np
import plotly.graph_objects as go
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plotly_helpers as ph  # noqa: E402
import seen_bins_plots as sb  # noqa: E402
from nbv_run_plots import PROJECT_DIR, report_name, write_report  # noqa: E402

GOAL_COLOR = "#ff4d4d"
PATH_DT_S = 0.1  # EEF path resolution in the figures (the log has one pose per 1/120 s step)
EEF_FRAME_AXIS_M = 0.08  # axis length of the EEF coordinate frame on the slider
TIME_COLORSCALE = "Plasma"  # first-seen time: a sequential scale, distinct from the hits scale


def first_reach_times(updates: np.ndarray, t0: float, n_instances: int, min_hits: int) -> np.ndarray:
    """
    (n_instances * L * T,) flat-bin time (s after ``t0``) at which a bin's cumulative hits first reach ``min_hits``
    (inf: never). ``updates`` is an eval file's ``sparse_bin_updates/<env>`` (any order).
    """
    n_flat = n_instances * sb.N_LENGTH_BINS * sb.N_THETA_BINS
    key = (updates["instance_idx"].astype(np.int64) * sb.N_LENGTH_BINS + updates["length_bin"]) * sb.N_THETA_BINS \
        + updates["theta_bin"]
    order = np.lexsort((updates["timestamp"], key))  # by bin, then time
    key, t, delta = key[order], updates["timestamp"][order].astype(np.float64) - t0, updates["count_delta"][order]
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    cum = np.cumsum(delta)
    cum -= np.repeat(np.r_[0, cum[starts[1:] - 1]], np.diff(np.r_[starts, len(key)]))  # cumulative within each bin
    reached = cum >= min_hits
    times = np.full(n_flat, np.inf)
    first = np.minimum.reduceat(np.where(reached, np.arange(len(key)), len(key)), starts)  # first reaching row
    ok = first < len(key)
    times[key[starts[ok]]] = t[first[ok]]
    return times


def goal_time(bin_times: np.ndarray, reference: float) -> float:
    """
    When the reference fraction of the whole tree's bins was seen (objective 2, see scripts/moo/objectives.py):
    exact, from bin times.

    :param bin_times: (n_instances * L * T,) first-reach time per flat bin (inf: never).
    """
    times = np.sort(bin_times)
    needed = int(np.ceil(reference * times.size - 1e-9))
    return float(times[needed - 1]) if 0 < needed <= times.size else float("inf")


def load_timeline(eval_path: str, env: int, min_hits: int | None = None, reference: float = 0.05,
                  capture_path: str | None = None) -> dict:  # fmt: skip
    """
    ``seen_bins_plots.load_seen_bins`` (the bins seen by the end, their footprints) plus each bin's first-seen time,
    the timestamps and EEF path, and the coverage-goal time and position.

    :param reference: the goal for evals without a metrics.json: a bin fraction of the whole tree (objective 2).
    """
    data = sb.load_seen_bins(eval_path, env, min_hits, capture_path)
    with h5py.File(eval_path, "r") as e:
        timestamps = e["timestamp"][()]
        eef_quat = e["pose"][env, :, 3:7]  # (x, y, z, w), robot base frame (as the positions)
        updates = e[f"sparse_bin_updates/{env}"][()]
        n_instances = e[f"bin_counts/env_{env}"].shape[0]
    t0 = float(timestamps.min())
    times = first_reach_times(updates, t0, n_instances, data["min_hits"])
    flat = (data["instance"] * sb.N_LENGTH_BINS + data["length_bin"]) * sb.N_THETA_BINS + data["theta_bin"]
    data["first_seen"] = times[flat]
    data["updates"], data["t"], data["t0"] = updates, timestamps - t0, t0
    data["eef_quat"] = eef_quat
    # the goal: metrics.json (what the objectives use) when there is one, else computed from the bin log
    metrics_path = os.path.join(os.path.dirname(os.path.abspath(eval_path)), "metrics.json")
    computed = goal_time(times, reference)
    data["goal_source"] = "computed from the bin log"
    data["goal_label"] = "bin fraction"
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
        # baseline.h5's rows: metrics.json "baseline" (NBV runs), or "envs" when the S path was the evaluation
        s_policy = metrics.get("config", {}).get("policy") == "s_baseline"
        is_baseline = os.path.basename(eval_path) == "baseline.h5"
        block = metrics if (not is_baseline or s_policy) else (metrics.get("baseline") or {})
        if block.get("envs"):
            row = block["envs"][env]
            if "reference_bin_fraction" in metrics["config"]:
                reference = float(metrics["config"]["reference_bin_fraction"])
            else:  # evals before 2026-11-22: objective 2 was the time to an instance coverage
                reference = float(metrics["config"]["reference_coverage"])
                data["goal_label"] = "instance coverage"
            computed = float(row["time_to_reference_s"]) if row["reached_reference"] else float("inf")
            data["goal_source"] = "metrics.json"
    data["goal_t"], data["reference"] = computed, reference
    data["goal_pos"] = None
    if np.isfinite(computed):
        data["goal_pos"] = data["eef_path"][int(np.clip(np.searchsorted(data["t"], computed), 0, len(data["t"]) - 1))]
    return data


def _patch_mesh(quads: np.ndarray, **kwargs) -> go.Mesh3d:
    """One Mesh3d of bin footprints (2 triangles per quad, colored per face)."""
    verts = quads.reshape(-1, 3).astype(np.float32)
    base = 4 * np.arange(len(quads), dtype=np.int32)
    faces = np.concatenate([np.stack([base, base + 1, base + 2], 1), np.stack([base, base + 2, base + 3], 1)])
    return go.Mesh3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2], i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                     intensitymode="cell", flatshading=True, lighting=dict(ambient=0.8, diffuse=0.4, specular=0.05),
                     **kwargs)  # fmt: skip


def _tree_trace(data: dict) -> go.Mesh3d:
    verts, inverse = np.unique(np.round(data["tree_tris"].reshape(-1, 3), 5), axis=0, return_inverse=True)
    verts, idx = verts.astype(np.float32), inverse.reshape(-1, 3).astype(np.int32)
    return go.Mesh3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2], i=idx[:, 0], j=idx[:, 1], k=idx[:, 2],
                     color=sb.TREE_COLOR, opacity=0.25, name="tree", hoverinfo="skip", showlegend=True,
                     flatshading=True)  # fmt: skip


def _layout(fig: go.Figure, title: str) -> None:
    fig.update_layout(
        title=dict(text=title),
        scene=dict(aspectmode="data", bgcolor=sb.SCENE_BACKGROUND, uirevision="keep",
                   **{f"{a}axis": dict(title=f"{a} (m)", backgroundcolor=sb.SCENE_BACKGROUND, gridcolor=sb.GRID,
                                       zerolinecolor=sb.GRID, color=sb.INK) for a in "xyz"}),
        template="plotly_dark", paper_bgcolor=sb.BACKGROUND, font=dict(color=sb.INK), height=850, uirevision="keep",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )  # fmt: skip
    return


def _eef_frame_traces(position: np.ndarray, quat_xyzw: np.ndarray) -> list:
    """The EEF coordinate frame at one pose (x red, y green, z blue): ``plotly_helpers.plot_3d_coordinate_frame``'s
    traces (a line and a cone per axis)."""
    rotation = Rotation.from_quat(quat_xyzw).as_matrix()
    frame = ph.plot_3d_coordinate_frame(position=np.asarray(position, dtype=float), orientation=rotation,
                                        axis_length=EEF_FRAME_AXIS_M, name="EEF frame", fig=go.Figure())  # fmt: skip
    return list(frame.data)


def _goal_trace(data: dict, visible: bool = True) -> go.Scatter3d:
    p = data["goal_pos"] if data["goal_pos"] is not None else np.full(3, np.nan)
    return go.Scatter3d(
        x=[p[0]], y=[p[1]], z=[p[2]], mode="markers", visible=visible,
        name=f"goal met ({data['goal_label']} {data['reference']:.2f}, t = {data['goal_t']:.1f} s)",
        marker=dict(size=9, color=GOAL_COLOR, symbol="diamond", line=dict(width=1, color="white")),
        hovertemplate=f"{data['goal_label']} {data['reference']:.2f} met at t = {data['goal_t']:.1f} s<extra></extra>",
    )  # fmt: skip


def _goal_note(data: dict) -> str:
    if data["goal_pos"] is None:
        return f"goal ({data['goal_label']} {data['reference']:.2f}) not reached"
    return f"goal ({data['goal_label']} {data['reference']:.2f}) met at {data['goal_t']:.1f} s ({data['goal_source']})"


def first_seen_figure(data: dict, show_tree: bool = True) -> go.Figure:
    """Static: every seen bin colored by when it was first seen; the EEF path colored by time on the same scale."""
    t_max = float(data["t"].max())
    fig = go.Figure()
    if show_tree:
        fig.add_trace(_tree_trace(data))
    seen = data["first_seen"]
    per_bin = np.stack([data["instance"], data["length_bin"], data["theta_bin"]], 1).astype(np.int32)
    fig.add_trace(_patch_mesh(
        data["patches"], intensity=np.concatenate([seen, seen]).astype(np.float32), colorscale=TIME_COLORSCALE,
        cmin=0.0, cmax=t_max, colorbar=dict(title="first seen (s)"), name="bins, by first seen", showlegend=True,
        customdata=np.repeat(np.c_[per_bin, seen].astype(np.float32), 4, axis=0),
        hovertemplate="part %{customdata[0]}<br>length bin %{customdata[1]}, theta bin %{customdata[2]}<br>"
                      "first seen at %{customdata[3]:.1f} s<extra></extra>",
    ))  # fmt: skip
    keep = np.unique(np.r_[np.searchsorted(data["t"], np.arange(0.0, t_max, PATH_DT_S)), len(data["t"]) - 1])
    e, t = data["eef_path"][keep].astype(np.float32), data["t"][keep]
    fig.add_trace(go.Scatter3d(
        x=e[:, 0], y=e[:, 1], z=e[:, 2], mode="lines", name="EEF path (color = time)",
        line=dict(color=t, colorscale=TIME_COLORSCALE, cmin=0.0, cmax=t_max, width=3), customdata=t,
        hovertemplate="t = %{customdata:.1f} s<extra></extra>",
    ))  # fmt: skip
    fig.add_trace(_goal_trace(data))
    _layout(fig, f"{data['name']}: when each bin was first seen<br><sup>{len(seen):,} bins "
                 f"(>= {data['min_hits']} hit); {_goal_note(data)}; robot base frame</sup>")  # fmt: skip
    return fig


def step_times(t_end: float, n_frames: int, spacing: str = "quadratic") -> np.ndarray:
    """
    Slider step times after the t = 0 start, ending at ``t_end``. ``"linear"``: evenly spaced. ``"quadratic"``:
    t_k = t_end * (k / n)^2, dense early (most bins are first seen in the first seconds) and coarse later.
    """
    k = np.arange(1, n_frames + 1) / n_frames
    if spacing == "linear":
        return t_end * k
    if spacing == "quadratic":
        return t_end * k**2
    raise ValueError(f"unknown spacing {spacing!r} (linear or quadratic)")


def step_labels(times: np.ndarray) -> list[str]:
    """Labels for the slider steps (the t = 0 start first): each with enough decimals to differ from the step
    before it (up to 3)."""
    times = np.r_[0.0, times]
    labels = ["0"]
    for k in range(1, len(times)):
        gap = times[k] - times[k - 1]
        decimals = int(min(3, max(0, np.ceil(-np.log10(gap))))) if gap > 0 else 3
        labels.append(f"{times[k]:.{decimals}f}")
    return labels


def slider_figure(data: dict, n_frames: int = 40, show_tree: bool = True, spacing: str = "quadratic",
                  frame_ms: int = 200) -> go.Figure:
    """
    Time slider: a start step (t = 0, before the first observation: no bins, the EEF at its start), then
    ``n_frames`` steps up to the end (spaced per :func:`step_times`); step k shows the bins seen by its time t_k
    (colored by hits so far), the EEF path up to t_k with a marker and the EEF coordinate frame at the EEF (the old
    frame is replaced), and the coverage-goal marker once t_k passes the goal time. Play shows each step for
    ``frame_ms``. Opens at the last step.
    """
    t_end = float(data["t"].max())
    frame_t = step_times(t_end, n_frames, spacing)
    group = np.searchsorted(frame_t, data["first_seen"] - 1e-9)  # the step in which each bin first appears
    groups = [np.flatnonzero(group == g) for g in range(n_frames)]
    flat_of_bin = (data["instance"] * sb.N_LENGTH_BINS + data["length_bin"]) * sb.N_THETA_BINS + data["theta_bin"]
    # cumulative hits of every drawn bin at each step (one pass over the time-sorted bin log)
    u = np.sort(data["updates"], order="timestamp")
    u_t = u["timestamp"].astype(np.float64) - data["t0"]
    u_flat = (u["instance_idx"].astype(np.int64) * sb.N_LENGTH_BINS + u["length_bin"]) * sb.N_THETA_BINS \
        + u["theta_bin"]
    slot = {int(f): k for k, f in enumerate(flat_of_bin)}
    u_slot = np.array([slot.get(int(f), -1) for f in u_flat])
    hits = np.zeros(len(flat_of_bin))
    hits_at = np.zeros((n_frames, len(flat_of_bin)), dtype=np.float32)
    cursor = 0
    for k, tk in enumerate(frame_t):
        end = int(np.searchsorted(u_t, tk + 1e-9, side="right"))
        sel = u_slot[cursor:end] >= 0
        np.add.at(hits, u_slot[cursor:end][sel], u["count_delta"][cursor:end][sel])
        hits_at[k] = hits
        cursor = end
    log_max = float(np.log10(max(hits.max(), 1.0)))
    colorbar = dict(title="hits", tickvals=[0, 1, 2, 3], ticktext=["1", "10", "100", "1000"])
    coloraxis = dict(colorscale=sb.COLORSCALE, reversescale=True, cmin=0.0, cmax=max(log_max, 1e-6), colorbar=colorbar)

    fig = go.Figure()
    if show_tree:
        fig.add_trace(_tree_trace(data))
    first_patch = len(fig.data)
    per_bin = np.stack([data["instance"], data["length_bin"], data["theta_bin"]], 1).astype(np.int32)
    for g, members in enumerate(groups):
        intensity = np.log10(np.maximum(hits_at[-1, members], 1.0)).astype(np.float32)
        fig.add_trace(_patch_mesh(
            data["patches"][members], intensity=np.concatenate([intensity, intensity]), coloraxis="coloraxis",
            name="seen bins" if g == 0 else None, showlegend=g == 0, legendgroup="bins",
            customdata=np.repeat(np.c_[per_bin[members], data["first_seen"][members]].astype(np.float32), 4, axis=0),
            hovertemplate="part %{customdata[0]}<br>length bin %{customdata[1]}, theta bin %{customdata[2]}<br>"
                          "first seen at %{customdata[3]:.1f} s<extra></extra>",
        ))  # fmt: skip
    keep = np.unique(np.r_[np.searchsorted(data["t"], np.arange(0.0, t_end, PATH_DT_S)), len(data["t"]) - 1])
    e, t = data["eef_path"][keep].astype(np.float32), data["t"][keep]
    q = data["eef_quat"][keep]
    path_idx = first_patch + n_frames
    fig.add_trace(go.Scatter3d(x=e[:, 0], y=e[:, 1], z=e[:, 2], mode="lines", name="EEF path",
                               line=dict(color=sb.PATH_COLOR, width=3), hoverinfo="skip"))  # fmt: skip
    fig.add_trace(go.Scatter3d(x=[e[-1, 0]], y=[e[-1, 1]], z=[e[-1, 2]], mode="markers", name="EEF",
                               marker=dict(size=2, color="white", symbol="circle"), hoverinfo="skip"))  # fmt: skip
    fig.add_trace(_goal_trace(data, visible=data["goal_pos"] is not None))
    frame_traces = _eef_frame_traces(e[-1], q[-1])  # replaced at every step by the frame at the step's pose
    fig.add_traces(frame_traces)
    frame_idx = list(range(path_idx + 3, path_idx + 3 + len(frame_traces)))

    def eef_frame(n: int) -> list[dict]:
        """Frame updates for the EEF coordinate frame at downsampled pose ``n``."""
        upd = []
        for tr in _eef_frame_traces(e[n], q[n]):
            keys = ("x", "y", "z", "u", "v", "w") if tr.type == "cone" else ("x", "y", "z")
            upd.append(dict(type=tr.type, **{k: list(tr[k]) for k in keys}))
        return upd

    frames = []
    for k, tk in enumerate(frame_t):
        upd = []
        for g, members in enumerate(groups):
            if g <= k and len(members):
                intensity = np.log10(np.maximum(hits_at[k, members], 1.0)).astype(np.float32)
                upd.append(dict(type="mesh3d", visible=True, intensity=np.concatenate([intensity, intensity])))
            else:
                upd.append(dict(type="mesh3d", visible=False))
        n = int(np.searchsorted(t, tk, side="right"))
        upd.append(dict(type="scatter3d", x=e[:n, 0], y=e[:n, 1], z=e[:n, 2]))
        upd.append(dict(type="scatter3d", x=[e[n - 1, 0]], y=[e[n - 1, 1]], z=[e[n - 1, 2]]))
        upd.append(dict(type="scatter3d", visible=bool(data["goal_pos"] is not None and tk >= data["goal_t"])))
        upd += eef_frame(n - 1)
        traces = list(range(first_patch, path_idx)) + [path_idx, path_idx + 1, path_idx + 2] + frame_idx
        frames.append(go.Frame(name=f"step{k + 1}", data=upd, traces=traces))
    # the start: before the first observation (the robot sees its first bins on the first step, logged at t = 0)
    start = [dict(type="mesh3d", visible=False) for _ in groups] + [
        dict(type="scatter3d", x=e[:1, 0], y=e[:1, 1], z=e[:1, 2]),
        dict(type="scatter3d", x=e[:1, 0], y=e[:1, 1], z=e[:1, 2]),
        dict(type="scatter3d", visible=False),
    ] + eef_frame(0)
    frames.insert(0, go.Frame(name="start", data=start, traces=traces))
    fig.frames = frames
    jump = dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))
    names = ["start"] + [f"step{k + 1}" for k in range(n_frames)]
    steps = [dict(method="animate", label=label, args=[[name], jump])
             for label, name in zip(step_labels(frame_t), names)]  # fmt: skip
    play = dict(frame=dict(duration=frame_ms, redraw=True), fromcurrent=True, transition=dict(duration=0))
    pause = dict(mode="immediate", frame=dict(duration=0, redraw=False))
    fig.update_layout(
        coloraxis=coloraxis,
        sliders=[dict(active=len(steps) - 1, steps=steps, currentvalue=dict(prefix="t = ", suffix=" s"),
                      pad=dict(t=30), bgcolor=sb.GRID, font=dict(color=sb.INK))],
        updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=0.0, xanchor="right", yanchor="top",
                          pad=dict(t=40, r=10), buttons=[dict(label="play", method="animate", args=[None, play]),
                                                         dict(label="pause", method="animate", args=[[None], pause])])],
    )  # fmt: skip
    _layout(fig, f"{data['name']}: what the robot saw over time<br><sup>{len(flat_of_bin):,} bins "
                 f"(>= {data['min_hits']} hit) appear when first seen, colored by hits so far; {_goal_note(data)}; "
                 "robot base frame</sup>")  # fmt: skip
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", required=True, help="Evaluation h5: an NSGA eval's nbv.h5 or baseline.h5.")
    parser.add_argument("--env", type=int, default=0, help="Which env (tree) to plot.")
    parser.add_argument("--style", choices=["slider", "first-seen"], default="slider",
                        help="Time slider (default), or one static figure colored by first-seen time.")  # fmt: skip
    parser.add_argument("--frames", type=int, default=40, help="Slider steps after the t = 0 start (default 40; the "
                        "page grows ~0.4 MB and one mesh trace per step, so a few hundred steps play badly).")  # fmt: skip
    parser.add_argument("--spacing", choices=["quadratic", "linear"], default="quadratic",
                        help="Step times: quadratic (default; dense early, e.g. 40 steps over 180 s: 0.11, 0.45, "
                             "1.0 s, ..., the last ~9 s apart) or linear (evenly spaced).")  # fmt: skip
    parser.add_argument("--frame-ms", type=int, default=200, help="Play: how long each step shows, in ms.")
    parser.add_argument("--min-hits", type=int, default=None, help="Hits a bin needs to count as seen (default: the "
                        "run's --req-bin-counts, 1 for older files).")  # fmt: skip
    parser.add_argument("--reference-bin-fraction", type=float, default=0.05,
                        help="Goal (bin fraction, whole tree) for evals without a metrics.json (else the run's own).")  # fmt: skip
    parser.add_argument("--capture", default=None, help="Capture h5 (default: capture.h5 next to --eval).")
    parser.add_argument("--no-tree", action="store_true", help="Leave out the tree mesh.")
    parser.add_argument("--out", default=None, help="Output HTML (default: data/plots/<name>_<style>_env<k>.html).")
    parser.add_argument("--show", action="store_true", help="Open the report in a browser.")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be >= 1")
    if args.frame_ms < 1:
        parser.error("--frame-ms must be >= 1")

    data = load_timeline(args.eval, args.env, args.min_hits, args.reference_bin_fraction, args.capture)
    if data["unlocated"]:
        print(f"[WARNING]: {data['unlocated']} of {data['n_bins_hit']} hit bins have no location on the mesh "
              "(not drawn)")  # fmt: skip
    if args.style == "slider":
        fig = slider_figure(data, n_frames=args.frames, show_tree=not args.no_tree, spacing=args.spacing,
                            frame_ms=args.frame_ms)
    else:
        fig = first_seen_figure(data, show_tree=not args.no_tree)
    suffix = "timeline" if args.style == "slider" else "first_seen"
    default_out = os.path.join(PROJECT_DIR, "data", "plots", f"{report_name(args.eval)}_{suffix}_env{args.env}.html")
    out = os.path.abspath(args.out or default_out)
    write_report([fig], out)
    print(f"[INFO]: Wrote {out} ({len(data['points']):,} bins; {_goal_note(data)})")
    if args.show and not webbrowser.open(f"file://{out}"):
        print(f"[WARNING]: Could not open a browser; open {out} manually.")
    return


if __name__ == "__main__":
    main()
