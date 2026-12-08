"""Runtime patch of Newton's USD importer (static trees): guard, single mesh read, passthrough, material cache,
merging of identical faceVarying corners."""

import numpy as np
import pytest

pytest.importorskip("newton")
import newton  # noqa: E402
from newton._src.usd import utils as newton_usd_utils  # noqa: E402
from pxr import Sdf, Usd, UsdGeom, UsdShade  # noqa: E402

from isaaclab_sensor_learning.tasks.direct.isaaclab_sensor_learning.newton import import_patch as patch  # noqa: E402


@pytest.fixture
def fresh_patch(monkeypatch):
    """The module's state, isolated per test; the originals replaced by recorders."""
    calls = {"get_mesh": [], "material": []}

    def fake_get_mesh(source=None, *args, prim=None, **kwargs):
        calls["get_mesh"].append((str((prim or source).GetPath()), kwargs))
        return newton.Mesh([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 2], compute_inertia=False)

    def fake_material(prim):
        calls["material"].append(str(prim.GetPath()))
        return {"texture": "uv.png", "color": None}

    monkeypatch.setattr(patch, "_original_get_mesh", fake_get_mesh)
    monkeypatch.setattr(patch, "_original_resolve_material", fake_material)
    monkeypatch.setattr(patch, "_mesh_cache", {})
    monkeypatch.setattr(patch, "_material_cache", {})
    monkeypatch.setattr(patch, "stats", dict.fromkeys(patch.stats, 0))
    return calls


def _stage():
    stage = Usd.Stage.CreateInMemory()
    material = UsdShade.Material.Define(stage, "/World/static/envs/env_0/tree/Looks/UVColors")
    for path in ("/World/static/envs/env_0/tree/trunkId_0/meshGeom", "/World/static/envs/env_0/tree/trunkId_0/b/meshGeom",
                 "/World/envs/env_0/robot/link/meshGeom"):  # fmt: skip
        mesh = UsdGeom.Mesh.Define(stage, path)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return stage


def test_static_meshes_are_read_once_with_uvs_and_without_inertia(fresh_patch):
    stage = _stage()  # keep a reference: prims of a freed in-memory stage are invalid (and passed through)
    prim = stage.GetPrimAtPath("/World/static/envs/env_0/tree/trunkId_0/meshGeom")
    # as Newton 1.6.1's importer calls it (_get_mesh_cached): the plain "physics" read, then the render read
    first = patch._get_mesh(prim, load_uvs=False, load_normals=False, load_visual_materials=False)
    second = patch._get_mesh(prim, load_uvs=True, load_normals=False, load_visual_materials=False)
    assert first is second
    assert fresh_patch["get_mesh"] == [(str(prim.GetPath()), {"load_normals": False, "load_uvs": True,
                                                               "compute_inertia": False,
                                                               "load_visual_materials": False})]
    return


def test_other_prims_and_calls_pass_through(fresh_patch):
    stage = _stage()
    robot = stage.GetPrimAtPath("/World/envs/env_0/robot/link/meshGeom")
    tree = stage.GetPrimAtPath("/World/static/envs/env_0/tree/trunkId_0/meshGeom")
    patch._get_mesh(robot, load_uvs=True, load_visual_materials=False)
    patch._get_mesh(robot, load_uvs=True, load_visual_materials=False)  # not cached: the robot keeps Newton's behavior
    patch._get_mesh(tree, maxhullvert=8, load_visual_materials=False)  # an argument the importer does not use
    patch._get_mesh(tree, load_uvs=True)  # asks for the visual material (get_mesh's default): not intercepted
    assert [c[0] for c in fresh_patch["get_mesh"]] == [str(robot.GetPath())] * 2 + [str(tree.GetPath())] * 2
    assert fresh_patch["get_mesh"][-2][1] == {"maxhullvert": 8, "load_visual_materials": False}
    assert fresh_patch["get_mesh"][-1][1] == {"load_uvs": True}
    return


def test_material_is_resolved_once_per_bound_material(fresh_patch):
    stage = _stage()
    parts = [stage.GetPrimAtPath(p) for p in ("/World/static/envs/env_0/tree/trunkId_0/meshGeom",
                                               "/World/static/envs/env_0/tree/trunkId_0/b/meshGeom")]  # fmt: skip
    a, b = (patch._resolve_material_properties_for_prim(p) for p in parts)
    assert a == b == {"texture": "uv.png", "color": None} and a is not b  # copies
    assert len(fresh_patch["material"]) == 1
    patch._resolve_material_properties_for_prim(stage.GetPrimAtPath("/World/envs/env_0/robot/link/meshGeom"))
    assert len(fresh_patch["material"]) == 2  # the robot is never served from the cache
    return


def test_apply_refuses_an_untested_newton_version(monkeypatch):
    monkeypatch.setattr(patch, "_original_get_mesh", None)
    monkeypatch.setattr(patch.newton, "__version__", "9.9.9")
    with pytest.raises(RuntimeError, match="9.9.9"):
        patch.apply()
    return


N_SPLIT = 8  # vertices per ring, as lpy_treesim writes the trees


def _tube(stage, path: str, face_varying: bool, n_rings: int = 3):
    """A tree part as lpy_treesim writes it: rings of N_SPLIT vertices, quads ring to ring, u = i / N_SPLIT and, if
    face_varying, u = 1.0 at ring vertex 0 on each ring's closing face (else the old per-vertex u = i / (N_SPLIT - 1))."""
    angles = 2 * np.pi * np.arange(N_SPLIT) / N_SPLIT
    points = [(0.05 * np.cos(a), 0.05 * np.sin(a), 0.1 * r) for r in range(n_rings) for a in angles]
    faces = []
    for r in range(n_rings - 1):
        for i in range(N_SPLIT):
            j = (i + 1) % N_SPLIT
            faces.append([r * N_SPLIT + i, r * N_SPLIT + j, (r + 1) * N_SPLIT + j, (r + 1) * N_SPLIT + i])
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([v for f in faces for v in f])
    if face_varying:
        st = [((v % N_SPLIT) / N_SPLIT + (1.0 if (v % N_SPLIT == 0 and any(w % N_SPLIT == N_SPLIT - 1 for w in f)) else 0.0),
               (v // N_SPLIT) / (n_rings - 1)) for f in faces for v in f]  # fmt: skip
        interpolation = UsdGeom.Tokens.faceVarying
    else:
        st = [((v % N_SPLIT) / (N_SPLIT - 1), (v // N_SPLIT) / (n_rings - 1)) for v in range(len(points))]
        interpolation = UsdGeom.Tokens.varying
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, interpolation).Set(st)
    return stage.GetPrimAtPath(path)


@pytest.fixture
def real_get_mesh(monkeypatch):
    """The patch around Newton's actual (unpatched) get_mesh, with fresh state."""
    original = patch._original_get_mesh or newton_usd_utils.get_mesh
    monkeypatch.setattr(patch, "_original_get_mesh", original)
    monkeypatch.setattr(patch, "_mesh_cache", {})
    monkeypatch.setattr(patch, "stats", dict.fromkeys(patch.stats, 0))
    return original


def test_face_varying_tube_keeps_every_triangle_corner_exactly(real_get_mesh):
    stage = Usd.Stage.CreateInMemory()
    prim = _tube(stage, "/World/static/envs/env_0/tree/trunkId_0/meshGeom", face_varying=True)
    raw = real_get_mesh(prim, load_uvs=True, compute_inertia=False, load_visual_materials=False)  # Newton alone: one vertex per triangle corner
    merged = patch._get_mesh(prim, load_uvs=True, load_visual_materials=False)
    n_triangles = 2 * N_SPLIT * 2
    assert len(raw.vertices) == 3 * n_triangles
    assert len(merged.vertices) == 3 * N_SPLIT + 3  # the file's points + one seam vertex per ring (3 rings)
    assert len(merged.indices) == len(raw.indices)
    # every triangle, corner by corner, bitwise as Newton read it: same surface, same UVs
    for name in ("vertices", "uvs"):
        before = getattr(raw, name)[raw.indices.reshape(-1, 3)]
        after = getattr(merged, name)[merged.indices.reshape(-1, 3)]
        assert before.dtype == after.dtype and np.array_equal(before.view(np.uint32), after.view(np.uint32)), name
    assert merged.normals is None and raw.normals is None
    for attr in ("is_solid", "maxhullvert", "color", "roughness", "metallic", "texture", "sdf", "has_inertia"):
        assert getattr(merged, attr) == getattr(raw, attr), attr
    assert patch.stats["vertices_read"] == 3 * n_triangles and patch.stats["vertices_merged"] == 3 * N_SPLIT + 3
    return


def test_seam_corners_are_not_merged(real_get_mesh):
    stage = Usd.Stage.CreateInMemory()
    prim = _tube(stage, "/World/static/envs/env_0/tree/trunkId_0/meshGeom", face_varying=True)
    merged = patch._get_mesh(prim, load_uvs=True, load_visual_materials=False)
    same_point = np.all(np.isclose(merged.vertices[:, None], merged.vertices[None]), axis=-1)
    np.fill_diagonal(same_point, False)
    pairs = np.argwhere(np.triu(same_point))
    assert len(pairs) == 3  # ring vertex 0 of each ring, once with u = 0 and once with u = 1.0
    assert all(sorted(merged.uvs[[a, b], 0].tolist()) == [0.0, 1.0] for a, b in pairs)
    return


def test_indexed_mesh_is_returned_unchanged(real_get_mesh):
    stage = Usd.Stage.CreateInMemory()
    prim = _tube(stage, "/World/static/envs/env_0/tree/trunkId_0/meshGeom", face_varying=False)
    raw = real_get_mesh(prim, load_uvs=True, compute_inertia=False, load_visual_materials=False)
    assert len(raw.vertices) == 3 * N_SPLIT  # per-vertex UVs: Newton keeps the file's points
    assert patch.merge_identical_corners(raw) is raw
    return
