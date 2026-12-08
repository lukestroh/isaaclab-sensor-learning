"""
Runtime patch of Newton's USD importer for the static trees (Newton env only; files on disk are not modified).

Newton's importer (``newton._src.utils.import_usd.parse_usd``) does four redundant things for every textured
visual mesh; the first three cost ~143 s of env setup with ~42k tree-part meshes:

1. it reads each mesh twice, once without UVs (the "physics mesh", for mass properties) and once with UVs (to
   render), because its cache does not reuse the plain read for the UV request;
2. both reads compute the mesh's mass, center of mass and inertia (``get_mesh``'s ``compute_inertia=True``
   default). The trees are static, world-attached visual shapes (body -1, density 0), and the builder only uses
   shape inertia for shapes on a body (``ModelBuilder``: ``if not is_static and cfg.density > 0.0 and body >= 0``),
   so it is never used (the importer copies the plain read's mass fields onto the render mesh, unused likewise);
3. it resolves the bound material's properties once per prim (its own cache is keyed by prim path), though every
   part of a tree binds the same material;
4. for faceVarying UVs (the trees' ``st``: each ring's closing face maps u to 1.0 at the vertex the rest of the ring
   maps to 0), it gives every triangle corner its own vertex (3 per triangle, ~4.1x the file's points), even where
   corners are identical. Merging identical corners leaves only the seam's extra vertex per ring (~1.125x).

This patch wraps two module-level helpers the importer calls at run time, for prims under ``STATIC_ROOT`` only:
``usd.get_mesh`` (as the importer calls it: geometry only, ``load_visual_materials=False``) reads each mesh once,
with UVs and without inertia, merging corners with bitwise-identical
position, UV (and normal, if any) into one vertex (``merge_identical_corners``: every triangle keeps exactly the
corner values it had), and ``usd.resolve_material_properties_for_prim`` is cached per bound material.
Everything else (the robot, the ground) goes through Newton's original functions.

It touches Newton internals (``newton._src``), so ``apply()`` checks the Newton version and the patched functions'
signatures and raises if they are not the ones this was written against.
"""
import inspect

import newton
import numpy as np
from newton._src.usd import utils as newton_usd_utils
from pxr import Usd, UsdShade

STATIC_ROOT = "/World/static/"
TESTED_NEWTON_VERSION = "1.6.1"
# the keyword arguments the importer passes to usd.get_mesh (Newton 1.6.1: _get_mesh_cached in parse_usd)
IMPORTER_GET_MESH_KWARGS = {"load_uvs", "load_normals", "load_visual_materials"}

_original_get_mesh = None
_original_resolve_material = None
_mesh_cache: dict[tuple[str, bool], object] = {}
_material_cache: dict[str, dict] = {}
stats = {"mesh_reads": 0, "mesh_hits": 0, "material_lookups": 0, "material_hits": 0, "vertices_read": 0,
         "vertices_merged": 0}


def _static_prim(target) -> bool:
    return isinstance(target, Usd.Prim) and target.IsValid() and str(target.GetPath()).startswith(STATIC_ROOT)


def _get_mesh(source=None, *args, prim=None, **kwargs):
    """``usd.get_mesh``: static prims, as the importer calls it (load_uvs / load_normals, geometry only:
    ``load_visual_materials=False``; the importer applies the material itself), are read once with UVs and without
    inertia. Any other call (including one that asks for the visual material) is passed through unchanged."""
    target = prim if prim is not None else source
    if (args or not _static_prim(target) or set(kwargs) - IMPORTER_GET_MESH_KWARGS
            or kwargs.get("load_visual_materials", True) is not False):  # fmt: skip
        return _original_get_mesh(source, *args, prim=prim, **kwargs)
    key = (str(target.GetPath()), bool(kwargs.get("load_normals", False)))
    mesh = _mesh_cache.get(key)
    if mesh is not None:
        stats["mesh_hits"] += 1
        return mesh
    stats["mesh_reads"] += 1
    # with UVs: a superset of the plain read, which the importer only uses for mass properties (unused, see above)
    mesh = _original_get_mesh(target, load_normals=key[1], load_uvs=True, compute_inertia=False,
                              load_visual_materials=False)
    stats["vertices_read"] += len(mesh.vertices)
    mesh = merge_identical_corners(mesh)
    stats["vertices_merged"] += len(mesh.vertices)
    _mesh_cache[key] = mesh
    return mesh


def merge_identical_corners(mesh):
    """
    One vertex per distinct (position, UV, normal) triple; triangles re-indexed to them. Every triangle keeps exactly
    the corner values it had (bitwise: values are compared as raw float32 bytes), so the rendered surface, UVs and
    normals are unchanged; only duplicates are dropped. A mesh without duplicates is returned as is.
    """
    parts = [np.ascontiguousarray(mesh.vertices, dtype=np.float32)]
    for extra in (mesh.uvs, mesh.normals):
        if extra is not None:
            parts.append(np.ascontiguousarray(extra, dtype=np.float32).reshape(len(parts[0]), -1))
    rows = np.ascontiguousarray(np.concatenate(parts, axis=1))
    keys = rows.view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1]))).reshape(-1)
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    if len(first) == len(rows):
        return mesh
    order = np.argsort(first)  # keep vertices in first-use order
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    keep = first[order]
    merged = newton.Mesh(
        mesh.vertices[keep],
        rank[inverse.reshape(-1)][mesh.indices],
        normals=None if mesh.normals is None else mesh.normals[keep],
        uvs=None if mesh.uvs is None else mesh.uvs[keep],
        compute_inertia=False,
        is_solid=mesh.is_solid,
        maxhullvert=mesh.maxhullvert,
        color=mesh.color,
        roughness=mesh.roughness,
        metallic=mesh.metallic,
        texture=mesh.texture,
        texture_transform=mesh.texture_transform,
        sdf=mesh.sdf,
        opacity=mesh.opacity,
    )
    return merged


def _resolve_material_properties_for_prim(prim):
    """``usd.resolve_material_properties_for_prim``, cached per bound material for static prims. The result depends on
    the prim only through its bound material (and displayColor, used only without a color or texture)."""
    if not _static_prim(prim):
        return _original_resolve_material(prim)
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not material:
        return _original_resolve_material(prim)
    key = str(material.GetPath())
    stats["material_lookups"] += 1
    props = _material_cache.get(key)
    if props is None:
        props = _original_resolve_material(prim)
        if props.get("texture") is None and props.get("color") is None:
            return props  # displayColor fallback: depends on the prim, don't share it
        _material_cache[key] = props
    else:
        stats["material_hits"] += 1
    return dict(props)  # callers may modify their copy


def apply() -> None:
    """Install the patch (idempotent). Raises if Newton is not the version / layout this was written against."""
    global _original_get_mesh, _original_resolve_material
    if _original_get_mesh is not None:
        return
    if newton.__version__ != TESTED_NEWTON_VERSION:
        raise RuntimeError(
            f"newton/import_patch.py was written against Newton {TESTED_NEWTON_VERSION}, found {newton.__version__}: "
            "re-check the patched importer functions (see this module's docstring) before updating the version"
        )
    for name, params in (("get_mesh", IMPORTER_GET_MESH_KWARGS | {"compute_inertia", "prim"}),
                         ("resolve_material_properties_for_prim", {"prim"})):  # fmt: skip
        fn = getattr(newton_usd_utils, name, None)
        if fn is None or not params <= set(inspect.signature(fn).parameters):
            raise RuntimeError(f"newton._src.usd.utils.{name} changed (expected parameters {sorted(params)})")
    _original_get_mesh = newton_usd_utils.get_mesh
    _original_resolve_material = newton_usd_utils.resolve_material_properties_for_prim
    newton_usd_utils.get_mesh = _get_mesh
    newton_usd_utils.resolve_material_properties_for_prim = _resolve_material_properties_for_prim
    return


def release_caches() -> dict:
    """Drop the caches once the model is built (the builder keeps what it needs); returns the hit statistics."""
    _mesh_cache.clear()
    _material_cache.clear()
    return dict(stats)
