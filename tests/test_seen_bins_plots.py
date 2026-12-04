"""plot_seen_bins.py: bin decoding as the NBV evaluator, bin locations on a synthetic tube, end to end."""

import os
import sys

import h5py
import numpy as np
import pytest
import torch

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "scripts")
sys.path.insert(0, SCRIPTS)

from data_utils.plot import seen_bins_plots as sbp  # noqa: E402

pxr = pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdGeom  # noqa: E402

RADIUS, HEIGHT, N_AROUND, N_RINGS = 0.05, 0.4, 8, 6


def test_color_decoding_matches_the_nbv_evaluator():
    from isaaclab_sensor_learning.nbv import nbv

    layout = nbv.BinLayout(n_envs=1, unique_instances={"env_0": {"/World/a": 0}}, device="cpu")
    rgb = np.random.default_rng(0).integers(0, 256, size=(1000, 3)).astype(np.uint8)
    expected = layout.uv_color_to_bin(torch.from_numpy(rgb)).numpy()
    np.testing.assert_array_equal(sbp.uv_color_to_bin(rgb), expected)
    return


def test_texture_lookup_uses_the_usd_convention():
    tex = np.zeros((4, 2, 3), np.uint8)
    tex[0, 0], tex[-1, 0], tex[-1, -1] = (1, 1, 1), (2, 2, 2), (3, 3, 3)  # top-left, bottom-left, bottom-right
    uv = np.array([[0.1, 0.99], [0.1, 0.01], [0.9, 0.01], [1.1, 0.01]])  # v = 0 is the image bottom; u wraps
    np.testing.assert_array_equal(sbp.texture_lookup(tex, uv)[:, 0], [1, 2, 3, 2])
    return


def _tube(stage, path):
    """A part like lpy_treesim's: rings of N_AROUND vertices, u = i / N_AROUND (1.0 on the closing face), v = z / H."""
    angles = 2 * np.pi * np.arange(N_AROUND) / N_AROUND
    zs = np.linspace(0.0, HEIGHT, N_RINGS)
    points = [(RADIUS * np.cos(a), RADIUS * np.sin(a), z) for z in zs for a in angles]
    faces, st = [], []
    for r in range(N_RINGS - 1):
        for i in range(N_AROUND):
            j = (i + 1) % N_AROUND
            face = [r * N_AROUND + i, r * N_AROUND + j, (r + 1) * N_AROUND + j, (r + 1) * N_AROUND + i]
            faces.append(face)
            for v in face:
                u = (v % N_AROUND) / N_AROUND
                if v % N_AROUND == 0 and i == N_AROUND - 1:
                    u = 1.0
                st.append((u, zs[v // N_AROUND] / HEIGHT))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([v for f in faces for v in f])
    face_varying = UsdGeom.Tokens.faceVarying
    primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, face_varying)
    primvar.Set(st)
    return


def _tree_file(tmp_path) -> str:
    path = str(tmp_path / "tree_uv.usda")
    stage = Usd.Stage.CreateNew(path)
    root = UsdGeom.Xform.Define(stage, "/lpy_tree")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Xform.Define(stage, "/lpy_tree/trunkId_0")
    _tube(stage, "/lpy_tree/trunkId_0/meshGeom")
    stage.GetRootLayer().Save()
    return path


def test_bin_centers_lie_in_their_bins_on_the_surface(tmp_path):
    prefix = "/World/static/envs/env_0/tree"
    parts = sbp.load_tree_meshes(_tree_file(tmp_path), {f"{prefix}/trunkId_0": 0}, prefix)
    texture = sbp.load_texture()
    centers = sbp.bin_centers(parts, texture, n_instances=1)[0]  # (20, 36, 3)
    assert not np.isnan(centers).any()  # the tube covers every bin
    # each center, mapped back to UV (angle -> u, height -> v) and decoded, is in its own bin (or next to it at the
    # sampling resolution), and lies near the surface (inside the tube by at most the chord sag)
    u = (np.arctan2(centers[..., 1], centers[..., 0]) % (2 * np.pi)) / (2 * np.pi)
    v = centers[..., 2] / HEIGHT
    decoded = sbp.uv_color_to_bin(sbp.texture_lookup(texture, np.stack([u, v], -1).reshape(-1, 2))).reshape(20, 36, 2)
    length_bins, theta_bins = np.meshgrid(np.arange(20), np.arange(36), indexing="ij")
    assert np.abs(decoded[..., 0] - length_bins).max() <= 1
    theta_err = np.abs(decoded[..., 1] - theta_bins)
    assert np.minimum(theta_err, 36 - theta_err).max() <= 1
    assert np.mean((decoded[..., 0] == length_bins) & (decoded[..., 1] == theta_bins)) > 0.9
    r = np.hypot(centers[..., 0], centers[..., 1])
    assert r.max() <= RADIUS + 1e-9 and r.min() > RADIUS * np.cos(np.pi / N_AROUND) - 1e-3
    return


def test_load_seen_bins_end_to_end(tmp_path):
    prefix = "/World/static/envs/env_0/tree"
    usd = _tree_file(tmp_path)
    origin, base = np.array([2.5, 0.0, 0.0]), np.array([2.5, -0.5, 0.1])
    with h5py.File(tmp_path / "capture.h5", "w") as f:
        g = f.require_group("trees/env_0")
        g.attrs[f"{prefix}/trunkId_0"] = 0
        g.attrs.update({"prim_path": prefix, "tree_usd_path": usd, "position": np.array([0.0, 2.0, 0.0]),
                        "position_frame": "env_origin", "orientation": np.eye(3)})  # fmt: skip
    counts = np.zeros((1, 20, 36), np.int32)
    counts[0, 3, 5], counts[0, 10, 20], counts[0, 0, 0] = 1, 12, 4
    with h5py.File(tmp_path / "nbv.h5", "w") as f:
        f.create_dataset("bin_counts/env_0", data=counts)
        f.create_dataset("pose", data=np.zeros((1, 3, 7)))
        f.create_dataset("scene_frames/env_origins", data=origin[None])
        f.create_dataset("scene_frames/robot_base_pose_w", data=np.r_[base, 0, 0, 0, 1.0][None])
        f.require_group("instance_extent").attrs["bin_min_hits"] = 2
    data = sbp.load_seen_bins(str(tmp_path / "nbv.h5"), env=0)
    assert data["min_hits"] == 2 and data["n_bins_hit"] == 2 and data["unlocated"] == 0  # the run's rule: >= 2 hits
    assert sorted(data["hits"].tolist()) == [4, 12] and set(data["labels"]) == {"trunkId_0"}
    # base frame: tree at env origin + (0, 2, 0) - robot base
    offset = origin + np.array([0.0, 2.0, 0.0]) - base
    np.testing.assert_allclose(np.hypot(*(data["points"][:, :2] - offset[:2]).T), RADIUS, atol=0.005)
    assert len(sbp.load_seen_bins(str(tmp_path / "nbv.h5"), env=0, min_hits=1)["points"]) == 3
    assert data["patches"].shape == (2, 4, 3) and not np.isnan(data["patches"]).any()
    assert [t.type for t in sbp.seen_bins_figure(data).data] == ["mesh3d", "mesh3d", "scatter3d"]  # tree, patches, path
    assert sbp.seen_bins_figure(data).data[1].reversescale  # low hit counts get the bright end of the scale
    assert sbp.seen_bins_figure(data, style="points").data[1].marker.reversescale
    layout = sbp.seen_bins_figure(data).layout
    assert layout.paper_bgcolor == sbp.BACKGROUND and layout.scene.bgcolor == sbp.SCENE_BACKGROUND  # dark gray
    assert [t.type for t in sbp.seen_bins_figure(data, style="points").data] == ["mesh3d", "scatter3d", "scatter3d"]
    with pytest.raises(ValueError, match="style"):
        sbp.seen_bins_figure(data, style="voxels")
    return


def test_a_changed_tree_is_refused(tmp_path):
    prefix = "/World/static/envs/env_0/tree"
    with pytest.raises(ValueError, match="the tree changed"):
        sbp.load_tree_meshes(_tree_file(tmp_path), {f"{prefix}/trunkId_0/branchL_9_Id_999": 0}, prefix)
    return


def test_uv_cells_map_one_to_one_onto_bins():
    cells = sbp.uv_cell_bins(sbp.load_texture())
    assert len({tuple(x) for x in cells.reshape(-1, 2).tolist()}) == sbp.N_LENGTH_BINS * sbp.N_THETA_BINS
    return


def test_locate_uv_interpolates_inside_and_misses_outside():
    tris = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])
    uvs = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
    pos = sbp.locate_uv(tris, uvs, np.array([[0.25, 0.5], [0.9, 0.9]]))
    np.testing.assert_allclose(pos[0], [0.25, 1.0, 0.0])
    assert np.isnan(pos[1]).all()
    return


def test_bin_patches_cover_the_tube_just_outside_it(tmp_path):
    prefix = "/World/static/envs/env_0/tree"
    parts = sbp.load_tree_meshes(_tree_file(tmp_path), {f"{prefix}/trunkId_0": 0}, prefix)
    texture = sbp.load_texture()
    patches = sbp.bin_patches(parts, texture, n_instances=1)[0]  # (20, 36, 4, 3)
    centers = sbp.bin_centers(parts, texture, n_instances=1)[0]
    assert not np.isnan(patches).any()  # every bin has a footprint
    r = np.hypot(patches[..., 0], patches[..., 1])  # corners on the tube (or its chords), pushed out by the offset
    assert r.max() <= RADIUS + sbp.PATCH_OFFSET_M + 1e-6 and r.min() >= RADIUS * np.cos(np.pi / N_AROUND)
    # each footprint surrounds its bin's sampled center
    dist = np.linalg.norm(patches.mean(axis=2) - centers, axis=-1)
    assert np.median(dist) < 0.003
    side = np.linalg.norm(patches[:, :, 1] - patches[:, :, 0], axis=-1)  # one theta step around the tube
    np.testing.assert_allclose(np.median(side), 2 * np.pi * RADIUS / sbp.N_THETA_BINS, rtol=0.1)
    return
