#!/usr/bin/env python3
"""
Progress plots of one NSGA-II run (``scripts/run_nsga2.py``): how the search improved over generations.

Runs outside Isaac Sim (plain venv python) and writes a standalone HTML report. Either entry point works:

    python scripts/plot_nsga_run.py --show                       # newest data/runs/<run_id>
    python scripts/data_utils/plot/nsga_run_plots.py --run nsga_20261106_162813

Reads only the run directory: ``progress.csv`` (per-generation summary), ``index.csv`` (every evaluated rig, with
the generation it was first evaluated in) and ``generations/gen_XXXX/population.csv`` (the population and its front).

1. Search progress: hypervolume per generation; F1 (the bin fraction; instance coverage for runs before
   2026-11-22), instance coverage (its own panel, when F1 is the bin fraction) and time-to-reference of every rig
   evaluated in each
   generation (error bars: std over trees), with the best so far, and the same rigs' S baseline value (runs with
   the baseline); new rigs simulated per generation.
2. Trade-offs: every evaluated rig in objective space (F1 vs F3, F1 vs time), with the front of the
   first and last generation. F3 is samples per second (runs before 2026-11-19: sensor cost in USD).
3. The best rig's (F1) sensor layout (a separate file, <report>_<rig_id>_layout.html): the Lloyd layout
   rebuilt from the rig yaml and the run's search-space constraints, as RigGenerator builds it for the simulation.

The per-rig plots of one candidate (coverage over time, movement, EEF path) are ``plot_nbv_run.py --eval
data/runs/<run_id>/evals/<rig_id>/nbv.h5``; the report prints that command for the best rig (F1).
"""
import argparse
import csv
import glob
import importlib.util
import os
import sys
import webbrowser
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
import yaml
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbv_run_plots import open_in_browser, set_panel_titles, wrap_title, write_panels, write_report  # noqa: E402

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 3))
RUNS_DIR = os.path.join(PROJECT_DIR, "data", "runs")
# The layout generator, loaded by file path: the isaaclab_sensor_learning package can only be imported inside Isaac Sim
_LAYOUT_PATH = os.path.join(PROJECT_DIR, "source", "isaaclab_sensor_learning", "isaaclab_sensor_learning", "sensor",
                            "spherical_sensor_layout_generator.py")  # fmt: skip
_spec = importlib.util.spec_from_file_location("spherical_sensor_layout_generator", _LAYOUT_PATH)
spherical_layout = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(spherical_layout)

# one hue per role (dataviz reference palette, light mode); gray for context marks
BEST_COLOR = "#2a78d6"  # best so far / hypervolume / final front
FIRST_COLOR = "#eb6834"  # first-generation front
CONTEXT_COLOR = "#a3a29c"  # every evaluated rig
INK = "#52514e"


@dataclass
class NSGARun:
    run_id: str
    progress: list[dict]  # progress.csv rows
    rigs: list[dict]  # index.csv rows
    populations: dict[int, list[dict]]  # generation -> population.csv rows


def _read_csv(path: str) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def load_run(run_dir: str) -> NSGARun:
    populations = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "generations", "gen_*", "population.csv"))):
        populations[int(os.path.basename(os.path.dirname(path)).split("_")[1])] = _read_csv(path)
    if not populations:
        raise FileNotFoundError(f"No generations/gen_*/population.csv in {run_dir}")
    return NSGARun(
        run_id=os.path.basename(os.path.normpath(run_dir)),
        progress=_read_csv(os.path.join(run_dir, "progress.csv")),
        rigs=_read_csv(os.path.join(run_dir, "index.csv")),
        populations=populations,
    )


def _ok_rigs(run: NSGARun) -> list[dict]:
    """Simulated rigs with results (not infeasible / failed)."""
    return [r for r in run.rigs if r["status"] == "ok"]


def _rig_hover(r: dict) -> str:
    return (
        f"{r['rig_id']} (gen {r['generation']})<br>{r['n_sensors']} sensors, r {r['radius']} m, "
        f"colat {r['colatitude']} deg"
        + (f"<br>bin fraction {float(r['bin_fraction_mean']):.3f} +/- "
           f"{float(r['bin_fraction_std']):.3f}" if r.get("bin_fraction_mean") else "")
        + f"<br>instance coverage {float(r['coverage_mean']):.3f} +/- {float(r['coverage_std']):.3f}"
        f"<br>time to reference {float(r['time_objective_mean']):.1f} s<br>cost ${float(r['cost']):.2f}"
        + (f"<br>S baseline bin fraction {float(r['baseline_bin_fraction_mean']):.3f}"
           if r.get("baseline_bin_fraction_mean") else "")
        + (f"<br>S baseline instance coverage {float(r['baseline_coverage_mean']):.3f}"
           if r.get("baseline_coverage_mean") else "")
        + (f"<br>{float(r['samples_per_s']):,.0f} samples/s" if r.get("samples_per_s") else "")
    )


@dataclass
class F1Axis:
    mean: str  # index column of the F1 value (mean over trees)
    std: str  # its std over trees
    baseline: str  # the S baseline's value, same measure
    title: str  # axis title
    name: str  # short name


def f1_axis(run: NSGARun) -> F1Axis:
    """What F1 measures in this run: the bin fraction (whole tree), or instance coverage for runs from before the switch
    (their index has no bin_fraction_mean column)."""
    if all(r.get("bin_fraction_mean") for r in _ok_rigs(run)):
        return F1Axis("bin_fraction_mean", "bin_fraction_std", "baseline_bin_fraction_mean",
                      "bin fraction (F1, mean over trees)", "bin fraction")  # fmt: skip
    return F1Axis("coverage_mean", "coverage_std", "baseline_coverage_mean",
                  "instance coverage (F1 before 2026-11-22)", "coverage")  # fmt: skip


def time_is_objective(run: NSGARun) -> bool:
    """The time to the reference was objective F2 in runs before 2026-11-30 (their index has an F2 column); since,
    it is reported only (time_objective_mean)."""
    return bool(run.rigs) and "F2" in run.rigs[0]


def f3_axis(run: NSGARun) -> tuple[str, str, str]:
    """F3's index column, axis title and short name: samples per second, or sensor cost for runs from before the
    switch (their index has no samples_per_s column)."""
    if all(r.get("samples_per_s") for r in _ok_rigs(run)):
        return "samples_per_s", "samples per second (F3)", "samples per second"
    return "cost", "sensor cost, $ (F3 before 2026-11-19)", "cost"


def _best_so_far(gens: np.ndarray, rig_gen: np.ndarray, values: np.ndarray, best=np.max) -> list[float]:
    """Per generation g: the best value among rigs first evaluated in generations <= g (NaN before any)."""
    return [best(values[rig_gen <= g]) if (rig_gen <= g).any() else np.nan for g in gens]


def progress_figure(run: NSGARun) -> go.Figure:
    """
    Hypervolume; F1 per rig per generation (the bin fraction); instance coverage per rig (its own panel; for runs
    before 2026-11-22 it is F1, so not repeated); time to the reference per rig (objective F2 before 2026-11-30,
    reported since); new rigs per generation. The coverage
    panels also show the same rigs' S baseline (runs with --run-S-baseline).
    """
    f1 = f1_axis(run)
    time_panel = "Time to reference per rig (" + ("F2, " if time_is_objective(run) else "reported, ") + "lower is better)"
    with_instance_panel = f1.mean != "coverage_mean"
    gens = np.array([int(p["generation"]) for p in run.progress])
    if with_instance_panel:
        fig = make_subplots(
            rows=3, cols=2, horizontal_spacing=0.12, vertical_spacing=0.1,
            specs=[[{}, {}], [{}, {}], [{"colspan": 2}, None]],
            subplot_titles=(
                "Hypervolume (higher is better)",
                f"{f1.name.capitalize()} per rig (F1, higher is better)",
                "Instance coverage per rig (reported, higher is better)",
                time_panel,
                "New rigs simulated",
            ),
        )  # fmt: skip
        f1_cell, instance_cell, time_cell, rigs_cell = (1, 2), (2, 1), (2, 2), (3, 1)
    else:
        fig = make_subplots(
            rows=2, cols=2, horizontal_spacing=0.12, vertical_spacing=0.14,
            subplot_titles=(
                "Hypervolume (higher is better)",
                f"{f1.name.capitalize()} per rig (higher is better)",
                time_panel,
                "New rigs simulated",
            ),
        )  # fmt: skip
        f1_cell, instance_cell, time_cell, rigs_cell = (1, 2), None, (2, 1), (2, 2)

    fig.add_trace(go.Scatter(
        x=gens, y=[float(p["hv_normalized"]) for p in run.progress], mode="lines+markers", name="hypervolume",
        line=dict(color=BEST_COLOR, width=2), marker=dict(size=8), showlegend=False,
        hovertemplate="gen %{x}<br>HV %{y:.4f}<extra></extra>",
    ), row=1, col=1)  # fmt: skip

    ok = _ok_rigs(run)
    rig_gen = np.array([int(r["generation"]) for r in ok])
    jitter = (np.random.default_rng(0).random(len(ok)) - 0.5) * 0.3  # separate rigs of the same generation
    hover = [_rig_hover(r) for r in ok]
    first_panel = [True]  # the rig / S-baseline legend entries are shown once

    def per_rig_panel(cell, mean_key, std_key, baseline_key, label, best=np.max):
        """Every rig's value per generation (error bars: std over trees), the best so far, and the S baseline."""
        y = np.array([float(r[mean_key]) for r in ok])
        err = np.array([float(r[std_key]) for r in ok]) if std_key else None
        legend = first_panel[0]
        fig.add_trace(go.Scatter(
            x=rig_gen + jitter, y=y, mode="markers", name="evaluated rig", legendgroup="rig", showlegend=legend,
            marker=dict(size=8, color=CONTEXT_COLOR, line=dict(width=1, color="white")),
            error_y=dict(type="data", array=err, color=CONTEXT_COLOR, thickness=1, width=0) if err is not None else None,
            text=hover, hovertemplate="%{text}<extra></extra>",
        ), row=cell[0], col=cell[1])  # fmt: skip
        fig.add_trace(go.Scatter(
            x=gens, y=_best_so_far(gens, rig_gen, y, best), mode="lines+markers", name=label,
            line=dict(color=BEST_COLOR, width=2, shape="hv"), marker=dict(size=8),
            hovertemplate=f"gen %{{x}}<br>{label} %{{y:.3f}}<extra></extra>",
        ), row=cell[0], col=cell[1])  # fmt: skip
        # the S baseline of the same rigs (runs with --run-S-baseline): the same measure, a fixed path
        with_s = [i for i, r in enumerate(ok) if baseline_key and r.get(baseline_key)]
        if with_s:
            s_y = np.array([float(ok[i][baseline_key]) for i in with_s])
            s_gen = rig_gen[with_s]
            fig.add_trace(go.Scatter(
                x=s_gen + jitter[with_s], y=s_y, mode="markers", name="S baseline (same rig)", legendgroup="s",
                showlegend=legend,
                marker=dict(size=8, color="rgba(0,0,0,0)", line=dict(width=1.5, color=FIRST_COLOR), symbol="diamond"),
                text=[hover[i] for i in with_s], hovertemplate="%{text}<extra></extra>",
            ), row=cell[0], col=cell[1])  # fmt: skip
            fig.add_trace(go.Scatter(
                x=gens, y=_best_so_far(gens, s_gen, s_y), mode="lines+markers", name="best S baseline so far",
                legendgroup="s", showlegend=legend,
                line=dict(color=FIRST_COLOR, width=2, shape="hv", dash="dot"), marker=dict(size=7, symbol="diamond"),
                hovertemplate="gen %{x}<br>best S baseline so far %{y:.3f}<extra></extra>",
            ), row=cell[0], col=cell[1])  # fmt: skip
        first_panel[0] = False
        return

    per_rig_panel(f1_cell, f1.mean, f1.std, f1.baseline, f"best {f1.name} so far")
    if instance_cell is not None:
        per_rig_panel(instance_cell, "coverage_mean", "coverage_std", "baseline_coverage_mean",
                      "best instance coverage so far")  # fmt: skip
    per_rig_panel(time_cell, "time_objective_mean", None, None, "best time so far", best=np.min)

    n_eval = np.array([int(p["n_evaluated"]) for p in run.progress])
    fig.add_trace(go.Bar(
        x=gens, y=np.diff(n_eval, prepend=0), name="new rigs", marker=dict(color=BEST_COLOR), showlegend=False,
        hovertemplate="gen %{x}<br>%{y} new rigs<extra></extra>",
    ), row=rigs_cell[0], col=rigs_cell[1])  # fmt: skip

    cells = [(1, 1), f1_cell, time_cell, rigs_cell] + ([instance_cell] if instance_cell else [])
    titles = [a.text for a in fig.layout.annotations]  # subplot titles, in make_subplots order
    order = [(1, 1), f1_cell] + ([instance_cell] if instance_cell else []) + [time_cell, rigs_cell]
    set_panel_titles(fig, dict(zip(order, titles)))
    for row, col in cells:
        fig.update_xaxes(title_text="generation", dtick=1, row=row, col=col)
    # vertical titles wrapped: unwrapped they run past their panel into the next one's
    fig.update_yaxes(title_text=wrap_title("fraction of objective box"), row=1, col=1)
    fig.update_yaxes(title_text=wrap_title(f1.title), row=f1_cell[0], col=f1_cell[1])
    if instance_cell is not None:
        fig.update_yaxes(title_text=wrap_title("instance coverage (mean over trees)"), row=instance_cell[0],
                         col=instance_cell[1])  # fmt: skip
    fig.update_yaxes(title_text=wrap_title("time to reference (s)"), row=time_cell[0], col=time_cell[1])
    fig.update_yaxes(title_text="rigs", row=rigs_cell[0], col=rigs_cell[1])
    n_trees = sorted({r["n_envs"] for r in ok})
    fig.update_layout(
        title=dict(text=f"{run.run_id}: search progress<br><sup>{len(ok)} rigs simulated; trees per rig: {', '.join(n_trees)}; "
                   "error bars: std over trees</sup>"),
        template="plotly_white", height=1150 if instance_cell else 850, font=dict(color=INK), hovermode="closest",
        margin=dict(t=150), legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="left", x=0),
    )  # fmt: skip
    return fig


def tradeoff_figure(run: NSGARun) -> go.Figure:
    """Every evaluated rig in objective space, with the first and last generation's fronts."""
    ok = _ok_rigs(run)
    by_id = {r["rig_id"]: r for r in ok}
    first_gen, last_gen = min(run.populations), max(run.populations)

    def front(gen):
        return [by_id[p["rig_id"]] for p in run.populations[gen] if p["pareto"] == "True" and p["rig_id"] in by_id]

    f3_key, f3_title, f3_name = f3_axis(run)
    f1 = f1_axis(run)
    time_title = "time to reference (s, " + ("F2)" if time_is_objective(run) else "reported; fronts are F1 vs F3)")
    panel_titles = (f"{f1.name.capitalize()} vs {f3_name}", f"{f1.name.capitalize()} vs time to reference")
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12, subplot_titles=panel_titles)
    set_panel_titles(fig, {(1, 1): panel_titles[0], (1, 2): panel_titles[1]})
    groups = (
        ("every evaluated rig", ok, dict(size=8, color=CONTEXT_COLOR, line=dict(width=1, color="white"))),
        (f"front, gen {first_gen}", front(first_gen), dict(size=13, color="rgba(0,0,0,0)",
                                                           line=dict(width=2, color=FIRST_COLOR))),
        (f"front, gen {last_gen}", front(last_gen), dict(size=9, color=BEST_COLOR, line=dict(width=1, color="white"))),
    )  # fmt: skip
    for col, x_key, x_title in ((1, f3_key, f3_title), (2, "time_objective_mean", time_title)):
        for name, rigs, marker in groups:
            if not rigs:
                continue
            rigs = sorted(rigs, key=lambda r: float(r[x_key]))
            is_front = name.startswith("front")
            fig.add_trace(go.Scatter(
                x=[float(r[x_key]) for r in rigs], y=[float(r[f1.mean]) for r in rigs],
                mode="lines+markers" if is_front else "markers", name=name, legendgroup=name, showlegend=col == 1,
                marker=marker, line=dict(color=marker["line"]["color"] if is_front else None, width=1,
                                         dash="dot" if name.endswith(f"gen {first_gen}") else "solid", shape="hv"),
                text=[_rig_hover(r) for r in rigs], hovertemplate="%{text}<extra></extra>",
            ), row=1, col=col)  # fmt: skip
        fig.update_xaxes(title_text=x_title, row=1, col=col)
        fig.update_yaxes(title_text=wrap_title(f1.title), row=1, col=col)
    fig.update_layout(
        title=dict(text=f"{run.run_id}: trade-offs<br><sup>lines join each front's rigs, for reading only</sup>"),
        template="plotly_white", height=560, font=dict(color=INK), margin=dict(t=150),
        legend=dict(orientation="h", yanchor="bottom", y=1.1, xanchor="left", x=0),
    )  # fmt: skip
    return fig


def best_rig(run: NSGARun) -> dict:
    """The simulated rig with the best F1 (the highest -F1: bin fraction, or coverage for older runs)."""
    return max(_ok_rigs(run), key=lambda r: -float(r["F1"]))


def rig_layout(run_dir: str, rig_id: str) -> dict:
    """
    The rig's sensor layout, rebuilt as ``RigGenerator.generate_eef_layout`` builds it for the simulation: the rig
    yaml's layout merged with the run's search-space constraints (run.yaml snapshot), Lloyd relaxation (deterministic).
    """
    with open(os.path.join(run_dir, "rigs", f"{rig_id}.yaml")) as f:
        rig = yaml.safe_load(f)
    with open(os.path.join(run_dir, "run.yaml")) as f:
        constraints = yaml.safe_load(f)["search_space"].get("constraints", {})
    layout = {**rig["layout"], **constraints}
    if layout["type"] != "spherical":
        raise ValueError(f"{rig_id}: layout type {layout['type']!r} has no layout plot (only spherical)")
    optical = [s for s in rig["sensors"] if s["sensor_type"] in ("camera", "tof")]
    return spherical_layout.LloydSphereSensorLayout(
        sensors=optical,
        n_sensors=len(optical),
        radius=layout["radius"],
        colatitude=layout["colatitude"],
        max_iter=layout.get("max_iter", 200),
        tol=layout.get("tol", 1e-6),
        mesh_points=layout.get("mesh_points", 8000),
    ).generate_sensor_layout()


def rig_layout_figure(run_dir: str, rig: dict) -> go.Figure:
    title = (f"{rig['rig_id']}: sensor layout (layout frame; {rig['n_sensors']} sensors, r {rig['radius']} m, "
             f"colatitude {rig['colatitude']} deg, F1 value {-float(rig['F1']):.3f})")  # fmt: skip
    return spherical_layout.sensor_layout_figure(rig_layout(run_dir, rig["rig_id"]), title=title)


def resolve_run_dir(arg: str | None, runs_dir: str = RUNS_DIR) -> str:
    """Run directory path, run id, or None for the newest run in ``runs_dir``."""
    if arg is None:
        dirs = [d for d in glob.glob(os.path.join(runs_dir, "*")) if os.path.exists(os.path.join(d, "progress.csv"))]
        if not dirs:
            raise FileNotFoundError(f"No runs with progress.csv in {runs_dir}")
        return max(dirs, key=os.path.getmtime)
    if os.path.isdir(arg):
        return arg
    path = os.path.join(runs_dir, arg)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{arg} is neither a directory nor a run id in {runs_dir}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=None, help="Run directory or run id (default: newest in --runs-dir).")
    parser.add_argument("--runs-dir", default=RUNS_DIR, help="Parent directory of runs (default: data/runs).")
    parser.add_argument("--out", default=None, help="Output HTML (default: data/plots/<run_id>.html).")
    parser.add_argument("--show", action="store_true", help="Open the report and the layout in a browser.")
    parser.add_argument("--show-unique", action="store_true",
                        help="Also write every plot (each panel of the grouped figures, and the layout) to its own HTML "
                             "file in <out>_panels/ and open each in its own browser window.")  # fmt: skip
    args = parser.parse_args()

    run_dir = resolve_run_dir(args.run, args.runs_dir)
    run = load_run(run_dir)
    out = os.path.abspath(args.out or os.path.join(PROJECT_DIR, "data", "plots", f"{run.run_id}.html"))
    figures = {"progress": progress_figure(run), "tradeoff": tradeoff_figure(run)}
    write_report(list(figures.values()), out)
    print(f"[INFO]: Wrote {out}")
    best = best_rig(run)
    layout_out = f"{os.path.splitext(out)[0]}_{best['rig_id']}_layout.html"
    figures["layout"] = rig_layout_figure(run_dir, best)
    write_report([figures["layout"]], layout_out)
    f1 = f1_axis(run)
    print(f"[INFO]: Wrote {layout_out} (best rig's sensor layout)")
    print(f"[INFO]: Best rig (F1): {best['rig_id']} ({f1.name} {float(best[f1.mean]):.3f}, "
          f"{best['n_sensors']} sensors). Its own plots:")  # fmt: skip
    nbv_h5 = os.path.join(run_dir, "evals", best["rig_id"], "nbv.h5")
    baseline_h5 = os.path.join(run_dir, "evals", best["rig_id"], "baseline.h5")
    if os.path.exists(nbv_h5):
        print(f"    python scripts/plot_nbv_run.py --eval {nbv_h5}")
    if os.path.exists(baseline_h5):  # the S baseline next to NBV, or (--policy s-baseline runs) the evaluation itself
        note = "the same rig on the S baseline path" if os.path.exists(nbv_h5) else "the S path (the run's policy)"
        print(f"    python scripts/plot_nbv_run.py --eval {baseline_h5}   # {note}")
    if args.show:
        for path in (out, layout_out):  # the report, and the layout (a separate file)
            if not webbrowser.open(f"file://{path}"):
                print(f"[WARNING]: Could not open a browser; open {path} manually.")
    if args.show_unique:
        panels = write_panels(list(figures.items()), f"{os.path.splitext(out)[0]}_panels")
        print(f"[INFO]: Wrote {len(panels)} plots to {os.path.dirname(panels[0])}")
        open_in_browser(panels)
    return


if __name__ == "__main__":
    main()
