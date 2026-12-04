#!/usr/bin/env python3
"""
What the robot saw: every (length, theta) bin of one env's tree that was hit, as a point on the tree in 3D.

    python scripts/plot_seen_bins.py --eval data/runs/<run_id>/evals/<rig_id>/nbv.h5 --env 0 --show
    python scripts/plot_seen_bins.py --eval data/runs/<run_id>/evals/<rig_id>/baseline.h5   # the S baseline

Runs outside Isaac Sim (plain venv python). Reads the evaluation file's final ``bin_counts`` and EEF path, the
capture file next to it (instance ids, tree file and position), and the tree USD with its UV texture.

Each hit bin is drawn as its footprint on the surface (``--style patches``, default) or a dot at its center
(``--style points``). A bin is a cell of an instance's UV texture (``nbv.BinLayout``: theta from the texture's red
channel, length from green). Its footprint: the 3D positions of its UV cell's corners, found by locating each corner in
the mesh's UV triangles (each UV cell is mapped to its bin by decoding the texture at the cell's center). Its center is
found the way the renderer finds it: each tree mesh is sampled densely (in UV space, at
least ~2 samples per bin along u and v), every sample's texture color is decoded to its bin exactly as the NBV
evaluator decodes rendered colors, and a bin's location is the mean of its samples. Everything is drawn in the robot
base frame, as ``plot_nbv_run.py``'s EEF path.
"""
import argparse
import os
import sys
import webbrowser

import h5py
import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbv_run_plots import PROJECT_DIR, _tree_position_in_env, report_name, write_report  # noqa: E402

TREES_DIR = os.path.join(PROJECT_DIR, "source", "isaaclab_sensor_learning", "isaaclab_sensor_learning", "trees")
UV_TEXTURE = os.path.join(TREES_DIR, "textures", "mesh_uv.png")
N_LENGTH_BINS, N_THETA_BINS = 20, 36  # nbv.BinLayout defaults
SAMPLES_PER_BIN = 2.0  # samples per bin width along u and v (UV-space density of the mesh sampling)


def uv_color_to_bin(rgb: np.ndarray, n_length: int = N_LENGTH_BINS, n_theta: int = N_THETA_BINS) -> np.ndarray:
    """(..., 3) uint8 RGB -> (..., 2) (length_bin, theta_bin); the same formula as ``nbv.BinLayout.uv_color_to_bin``."""
    rgb = rgb.astype(np.int64)
    theta = np.clip(((rgb[..., 0] + 0.5) * (n_theta / 256.0)).astype(np.int64), 0, n_theta - 1)
    length = np.clip(((rgb[..., 1] + 0.5) * (n_length / 256.0)).astype(np.int64), 0, n_length - 1)
    return np.stack((length, theta), axis=-1)


def load_texture(path: str = UV_TEXTURE) -> np.ndarray:
    """The UV texture as (H, W, 3) RGB uint8, row 0 = top of the image."""
    import cv2

    tex = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if tex is None:
        raise FileNotFoundError(path)
    return np.ascontiguousarray(tex[..., :3][..., ::-1])


def texture_lookup(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Nearest-texel color at (N, 2) UVs, USD convention (v = 0 at the bottom of the image; u wraps)."""
    h, w = texture.shape[:2]
    col = np.clip(((uv[:, 0] % 1.0) * w).astype(np.int64), 0, w - 1)
    row = np.clip(((1.0 - uv[:, 1]) * h).astype(np.int64), 0, h - 1)
    return texture[row, col]


def load_tree_meshes(usd_path: str, prim_map: dict, tree_prefix: str) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """
    Per instance (custom id): its mesh as triangle corner positions (T, 3, 3) and corner UVs (T, 3, 2), tree-local.

    :param prim_map: the capture's {sim prim path: custom id} (``trees/env_<i>`` attrs).
    :param tree_prefix: the tree's sim prim path (``trees/env_<i>`` attr ``prim_path``); the rest of each path is the
        part's path under the USD's default prim. Raises if a part is not in the USD (the tree changed since).
    """
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(usd_path)
    root = stage.GetDefaultPrim().GetPath().pathString
    parts = []
    for path, custom_id in prim_map.items():
        prim = stage.GetPrimAtPath(root + path[len(tree_prefix):])
        meshes = [c for c in prim.GetChildren() if c.IsA(UsdGeom.Mesh)] if prim else []
        if not meshes:
            raise ValueError(f"{path}: no mesh at {root + path[len(tree_prefix):]} in {usd_path} (the tree changed?)")
        tris, uvs = [], []
        for prim_mesh in meshes:
            mesh = UsdGeom.Mesh(prim_mesh)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
            st = UsdGeom.PrimvarsAPI(prim_mesh).GetPrimvar("st")
            uv = np.asarray(st.ComputeFlattened(), dtype=np.float64)
            per_corner = uv if st.GetInterpolation() == UsdGeom.Tokens.faceVarying else uv[indices]
            starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
            fan = [np.stack([starts, starts + k, starts + k + 1], 1)[counts > k + 1]
                   for k in range(1, counts.max() - 1)]  # fmt: skip
            corners = np.concatenate(fan)  # (T, 3) corner indices, fan triangulation (as the renderers)
            tris.append(points[indices[corners]])
            uvs.append(per_corner[corners])
        parts.append((int(custom_id), np.concatenate(tris), np.concatenate(uvs)))
    return parts


def _barycentric_grid(n: int) -> np.ndarray:
    """(K, 3) barycentric weights of an n-per-edge grid over a triangle (cell centers, so none on the edges)."""
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    keep = i + j < n
    a, b = (i[keep] + 1.0 / 3.0) / n, (j[keep] + 1.0 / 3.0) / n
    return np.stack([1.0 - a - b, a, b], axis=1)


def bin_centers(
    parts, texture: np.ndarray, n_instances: int, samples_per_bin: float = SAMPLES_PER_BIN
) -> np.ndarray:
    """
    (n_instances, N_LENGTH_BINS, N_THETA_BINS, 3) tree-local location of every bin (NaN where no sample landed: a
    bin the mesh does not cover). Triangles are sampled on a barycentric grid dense enough for ``samples_per_bin``
    samples per bin width over their UV extent.
    """
    sums = np.zeros((n_instances * N_LENGTH_BINS * N_THETA_BINS, 3))
    counts = np.zeros(n_instances * N_LENGTH_BINS * N_THETA_BINS)
    grids: dict[int, np.ndarray] = {}
    for custom_id, tris, uvs in parts:
        extent = uvs.max(axis=1) - uvs.min(axis=1)  # (T, 2) UV span of each triangle
        bins_spanned = np.maximum(extent[:, 0] * N_THETA_BINS, extent[:, 1] * N_LENGTH_BINS)
        n_edge = np.clip(np.ceil(samples_per_bin * bins_spanned), 1, 64).astype(int)
        for n in np.unique(n_edge):
            sel = n_edge == n
            w = grids.setdefault(int(n), _barycentric_grid(int(n)))  # (K, 3)
            pos = np.einsum("kc,tcd->tkd", w, tris[sel]).reshape(-1, 3)
            uv = np.einsum("kc,tcd->tkd", w, uvs[sel]).reshape(-1, 2)
            length_theta = uv_color_to_bin(texture_lookup(texture, uv))
            flat = (custom_id * N_LENGTH_BINS + length_theta[:, 0]) * N_THETA_BINS + length_theta[:, 1]
            np.add.at(sums, flat, pos)
            np.add.at(counts, flat, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        centers = sums / counts[:, None]
    centers[counts == 0] = np.nan
    return centers.reshape(n_instances, N_LENGTH_BINS, N_THETA_BINS, 3)


# hits colorscale, reversed (reversescale=True): the fewest hits get the brightest color, so barely-seen bins stand out
COLORSCALE = "Viridis"
# dark gray background (the bright low-hit end of the scale stands out on it); light ink for text, path and grid
BACKGROUND, SCENE_BACKGROUND, INK, GRID = "#2b2b2b", "#333333", "#e0dfda", "#4a4a4a"
TREE_COLOR, PATH_COLOR = "#8a8984", "#c3c2b7"
PATCH_OFFSET_M = 0.0015  # patches sit this far outside the surface, so they don't flicker against the tree mesh


def uv_cell_bins(texture: np.ndarray) -> np.ndarray:
    """
    (N_LENGTH_BINS, N_THETA_BINS, 2): the bin (length, theta) of each cell of the UV grid (v rows, u columns; cell
    (i, j) spans v in [i, i + 1] / N_LENGTH_BINS, u in [j, j + 1] / N_THETA_BINS), decoded from the texture at the
    cell's center as the evaluator decodes rendered colors.
    """
    i, j = np.meshgrid(np.arange(N_LENGTH_BINS), np.arange(N_THETA_BINS), indexing="ij")
    uv = np.stack([(j + 0.5) / N_THETA_BINS, (i + 0.5) / N_LENGTH_BINS], axis=-1).reshape(-1, 2)
    return uv_color_to_bin(texture_lookup(texture, uv)).reshape(N_LENGTH_BINS, N_THETA_BINS, 2)


def locate_uv(tris: np.ndarray, uvs: np.ndarray, query_uv: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """
    (Q, 3) surface points at (Q, 2) UVs: the first triangle whose UV triangle contains the query, interpolated
    barycentrically (NaN where none does). ``tris`` (T, 3, 3) corner positions, ``uvs`` (T, 3, 2) corner UVs.
    """
    a, b, c = uvs[:, 0], uvs[:, 1], uvs[:, 2]
    e0, e1 = b - a, c - a  # (T, 2)
    den = e0[:, 0] * e1[:, 1] - e1[:, 0] * e0[:, 1]
    valid = np.abs(den) > 1e-14  # skip triangles degenerate in UV
    den = np.where(valid, den, 1.0)
    d = query_uv[:, None, :] - a[None]  # (Q, T, 2)
    wb = (d[..., 0] * e1[:, 1] - e1[:, 0] * d[..., 1]) / den
    wc = (e0[:, 0] * d[..., 1] - d[..., 0] * e0[:, 1]) / den
    wa = 1.0 - wb - wc
    inside = valid & (wa >= -tol) & (wb >= -tol) & (wc >= -tol)
    found = inside.any(axis=1)
    t = inside.argmax(axis=1)
    q = np.arange(len(query_uv))
    pos = wa[q, t, None] * tris[t, 0] + wb[q, t, None] * tris[t, 1] + wc[q, t, None] * tris[t, 2]
    pos[~found] = np.nan
    return pos


def bin_patches(parts, texture: np.ndarray, n_instances: int, offset_m: float = PATCH_OFFSET_M) -> np.ndarray:
    """
    (n_instances, N_LENGTH_BINS, N_THETA_BINS, 4, 3) tree-local corners of every bin's footprint: the 3D positions of
    its UV cell's corners (``locate_uv``), pushed ``offset_m`` outward (away from the center of the part's cross
    section at that length). NaN where a corner is not on the mesh.
    """
    eps = 1e-6  # keep grid corners on the UV square's edges inside it
    u = np.clip(np.linspace(0.0, 1.0, N_THETA_BINS + 1), eps, 1.0 - eps)
    v = np.clip(np.linspace(0.0, 1.0, N_LENGTH_BINS + 1), eps, 1.0 - eps)
    grid_uv = np.stack(np.meshgrid(u, v, indexing="xy"), axis=-1).reshape(-1, 2)  # (V+1)*(U+1), v-major
    cell_bins = uv_cell_bins(texture)
    i, j = np.meshgrid(np.arange(N_LENGTH_BINS), np.arange(N_THETA_BINS), indexing="ij")
    corner_i = np.stack([i, i, i + 1, i + 1], axis=-1)  # (V, U, 4) grid row / column of each cell's corners,
    corner_j = np.stack([j, j + 1, j + 1, j], axis=-1)  # counter-clockwise in UV
    patches = np.full((n_instances, N_LENGTH_BINS, N_THETA_BINS, 4, 3), np.nan)
    for custom_id, tris, uvs in parts:
        grid = locate_uv(tris, uvs, grid_uv).reshape(N_LENGTH_BINS + 1, N_THETA_BINS + 1, 3)
        quads = grid[corner_i, corner_j]  # (V, U, 4, 3)
        center = quads.mean(axis=2)
        ring = np.nanmean(center, axis=1, keepdims=True)  # cross-section center per row of cells
        out = center - ring
        out /= np.linalg.norm(out, axis=-1, keepdims=True) + 1e-12
        quads = quads + offset_m * out[:, :, None, :]
        patches[custom_id, cell_bins[..., 0], cell_bins[..., 1]] = quads
    return patches


def _usd_path(attrs) -> str:
    """The tree file of a ``trees/env_<i>`` group, or the file of that name in the project's trees/models."""
    path = str(attrs["tree_usd_path"])
    return path if os.path.exists(path) else os.path.join(TREES_DIR, "models", os.path.basename(path))


def load_seen_bins(eval_path: str, env: int, min_hits: int | None = None, capture_path: str | None = None) -> dict:
    """
    One env's hit bins, located on the tree in the robot base frame, plus what the figure needs.

    :param min_hits: hits a bin needs to be drawn; default: the run's ``bin_min_hits`` (1 for older files).
    :return: dict with "points" (N, 3) bin centers, "patches" (N, 4, 3) bin footprints, "hits" (N,),
        "instance"/"length_bin"/"theta_bin" (N,), "labels" (N,) part names, "tree_tris" (T, 3, 3) the tree mesh,
        "eef_path" (S, 3), "unlocated" (number of hit bins with no location), "n_bins_hit", "min_hits", "name".
    """
    eval_dir = os.path.dirname(os.path.abspath(eval_path))
    capture_path = capture_path or os.path.join(eval_dir, "capture.h5")
    with h5py.File(eval_path, "r") as e:
        counts = e[f"bin_counts/env_{env}"][()]
        eef = e["pose"][env, :, :3]
        frames = {k: e[f"scene_frames/{k}"][()] for k in e["scene_frames"]}
        if min_hits is None:
            attrs = e["instance_extent"].attrs if "instance_extent" in e else {}
            min_hits = int(attrs["bin_min_hits"]) if "bin_min_hits" in attrs else 1
    with h5py.File(capture_path, "r") as c:
        attrs = dict(c[f"trees/env_{env}"].attrs)
    prim_map = {p: int(i) for p, i in attrs.items() if str(p).startswith("/World")}
    if max(prim_map.values()) + 1 != counts.shape[0]:
        raise ValueError(f"{capture_path}: {max(prim_map.values()) + 1} instances, {eval_path}: {counts.shape[0]}")
    parts = load_tree_meshes(_usd_path(attrs), prim_map, str(attrs["prim_path"]))
    texture = load_texture()
    centers = bin_centers(parts, texture, counts.shape[0])
    patches = bin_patches(parts, texture, counts.shape[0])
    # tree-local -> robot base frame (the tree is not rotated: identity orientation in its env)
    if not np.allclose(np.asarray(attrs["orientation"], dtype=float), np.eye(3)):
        raise ValueError(f"tree env_{env} is rotated; only unrotated trees are supported")
    offset = frames["env_origins"][env] + _tree_position_in_env(attrs, frames["env_origins"][env]) \
        - frames["robot_base_pose_w"][env, :3]
    hit = counts >= min_hits
    inst, length, theta = np.nonzero(hit)
    points = centers[inst, length, theta] + offset
    quads = patches[inst, length, theta] + offset
    located = ~np.isnan(points[:, 0]) & ~np.isnan(quads).any(axis=(1, 2))
    leaf = {i: p.rstrip("/").rsplit("/", 1)[-1] for p, i in prim_map.items()}
    return {
        "points": points[located], "patches": quads[located], "hits": counts[inst, length, theta][located],
        "instance": inst[located], "length_bin": length[located], "theta_bin": theta[located],
        "labels": np.array([leaf[i] for i in inst[located]]),
        "tree_tris": np.concatenate([t for _, t, _ in parts]) + offset,
        "eef_path": eef, "unlocated": int((~located).sum()), "n_bins_hit": int(hit.sum()), "min_hits": min_hits,
        "name": f"{report_name(eval_path)} env_{env}",
    }  # fmt: skip


def seen_bins_figure(
    data: dict, show_tree: bool = True, show_path: bool = True, style: str = "patches"
) -> go.Figure:
    """
    The tree (faint mesh), every hit bin colored by its hits (log scale), and the EEF path. ``style``: "patches"
    draws each bin as its footprint on the surface (a quad), "points" as a dot at its center.
    """
    fig = go.Figure()
    if show_tree:
        # shared vertices once (each triangle corner was its own row): a far smaller page
        verts, inverse = np.unique(np.round(data["tree_tris"].reshape(-1, 3), 5), axis=0, return_inverse=True)
        verts, idx = verts.astype(np.float32), inverse.reshape(-1, 3).astype(np.int32)
        fig.add_trace(go.Mesh3d(
            x=verts[:, 0], y=verts[:, 1], z=verts[:, 2], i=idx[:, 0], j=idx[:, 1], k=idx[:, 2],
            color=TREE_COLOR, opacity=0.25, name="tree", hoverinfo="skip", showlegend=True, flatshading=True,
        ))  # fmt: skip
    hits = data["hits"].astype(float)
    p = data["points"]
    colorbar = dict(title="hits", tickvals=[0, 1, 2, 3], ticktext=["1", "10", "100", "1000"])
    hover = [f"{lab}<br>length bin {l}, theta bin {t}<br>{h:.0f} hits"
             for lab, l, t, h in zip(data["labels"], data["length_bin"], data["theta_bin"], hits)]  # fmt: skip
    name = f"bins with >= {data['min_hits']} hit"
    if style == "patches":
        quads = data["patches"]
        verts = quads.reshape(-1, 3).astype(np.float32)  # compact page: float32 / int32 arrays, numeric hover data
        base = 4 * np.arange(len(quads), dtype=np.int32)
        faces = np.concatenate([np.stack([base, base + 1, base + 2], 1), np.stack([base, base + 2, base + 3], 1)])
        per_bin = np.stack([data["instance"], data["length_bin"], data["theta_bin"], data["hits"]], 1).astype(np.int32)
        fig.add_trace(go.Mesh3d(
            x=verts[:, 0], y=verts[:, 1], z=verts[:, 2], i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            intensity=np.log10(np.concatenate([hits, hits])).astype(np.float32), intensitymode="cell",
            colorscale=COLORSCALE, reversescale=True, cmin=0.0, colorbar=colorbar, flatshading=True,
            lighting=dict(ambient=0.8, diffuse=0.4, specular=0.05), customdata=np.repeat(per_bin, 4, axis=0),
            hovertemplate="part %{customdata[0]}<br>length bin %{customdata[1]}, theta bin %{customdata[2]}<br>"
                          "%{customdata[3]} hits<extra></extra>",
            name=name, showlegend=True,
        ))  # fmt: skip
    elif style == "points":
        fig.add_trace(go.Scatter3d(
            x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers", name=name,
            marker=dict(size=2.5, color=np.log10(hits), colorscale=COLORSCALE, reversescale=True, cmin=0.0,
                        colorbar=colorbar),
            text=hover, hovertemplate="%{text}<extra></extra>",
        ))  # fmt: skip
    else:
        raise ValueError(f"style must be 'patches' or 'points', got {style!r}")
    if show_path:
        e = data["eef_path"]
        fig.add_trace(go.Scatter3d(
            x=e[:, 0], y=e[:, 1], z=e[:, 2], mode="lines", name="EEF path", line=dict(color=PATH_COLOR, width=2),
            hoverinfo="skip",
        ))  # fmt: skip
    fig.update_layout(
        title=dict(text=f"{data['name']}: what the robot saw<br><sup>{len(p):,} bins hit "
                        f"(>= {data['min_hits']} hit), located on the tree; robot base frame</sup>"),  # fmt: skip
        scene=dict(
            aspectmode="data", bgcolor=SCENE_BACKGROUND,
            **{f"{axis}axis": dict(title=f"{axis} (m)", backgroundcolor=SCENE_BACKGROUND, gridcolor=GRID,
                                   zerolinecolor=GRID, color=INK) for axis in "xyz"},
        ),  # fmt: skip
        template="plotly_dark", paper_bgcolor=BACKGROUND, font=dict(color=INK), height=800,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", required=True, help="Evaluation h5: an NSGA eval's nbv.h5 or baseline.h5.")
    parser.add_argument("--env", type=int, default=0, help="Which env (tree) to plot.")
    parser.add_argument("--min-hits", type=int, default=None, help="Hits a bin needs to be drawn (default: the run's "
                        "--req-bin-counts, 1 for older files).")  # fmt: skip
    parser.add_argument("--capture", default=None, help="Capture h5 (default: capture.h5 next to --eval).")
    parser.add_argument("--no-tree", action="store_true", help="Leave out the tree mesh.")
    parser.add_argument("--no-path", action="store_true", help="Leave out the EEF path.")
    parser.add_argument("--style", choices=["patches", "points"], default="patches",
                        help="Each bin as its footprint on the tree (default) or a dot at its center.")  # fmt: skip
    parser.add_argument("--out", default=None, help="Output HTML (default: data/plots/<name>_seen_bins_env<k>.html).")
    parser.add_argument("--show", action="store_true", help="Open the report in a browser.")
    args = parser.parse_args()

    data = load_seen_bins(args.eval, args.env, args.min_hits, args.capture)
    if data["unlocated"]:
        print(f"[WARNING]: {data['unlocated']} of {data['n_bins_hit']} hit bins have no location on the mesh "
              "(not drawn)")  # fmt: skip
    name = report_name(args.eval)
    default_out = os.path.join(PROJECT_DIR, "data", "plots", f"{name}_seen_bins_env{args.env}.html")
    out = os.path.abspath(args.out or default_out)
    figure = seen_bins_figure(data, show_tree=not args.no_tree, show_path=not args.no_path, style=args.style)
    write_report([figure], out)
    print(f"[INFO]: Wrote {out} ({len(data['points']):,} bins)")
    if args.show and not webbrowser.open(f"file://{out}"):
        print(f"[WARNING]: Could not open a browser; open {out} manually.")
    return


if __name__ == "__main__":
    main()
