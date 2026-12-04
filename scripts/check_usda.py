"""Check tree UVs: v range per part (last ring should be 1.0, not N/(N-1)), u range and seam faces."""
import sys
import numpy as np
from pxr import Usd, UsdGeom

def check(path):
    stage = Usd.Stage.Open(path)
    vmax, vmin, umax, umin, seam_faces, wrapped_faces, n_mesh, interp = [], [], [], [], 0, 0, 0, set()
    bad_v = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        if not pv or not pv.HasValue():
            continue
        n_mesh += 1
        interp.add(pv.GetInterpolation())
        st = np.array(pv.ComputeFlattened(), dtype=np.float64)
        mesh = UsdGeom.Mesh(prim)
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        if pv.GetInterpolation() == "faceVarying":
            fst = st
        else:
            fst = st[idx]
        u, v = st[:, 0], st[:, 1]
        vmax.append(v.max()); vmin.append(v.min()); umax.append(u.max()); umin.append(u.min())
        if v.max() > 1 + 1e-6 or v.min() < -1e-6:
            bad_v.append((prim.GetPath().pathString, v.min(), v.max()))
        # per-face u span: a face whose u span > 0.5 is interpolating across the seam (wraps backwards)
        off = np.concatenate([[0], np.cumsum(counts)])
        for a, b in zip(off[:-1], off[1:]):
            fu = fst[a:b, 0]
            span = fu.max() - fu.min()
            if span > 0.5:
                wrapped_faces += 1
            if np.isclose(fu.max(), 1.0) or np.isclose(fu.min(), 0.0):
                seam_faces += 1
    vmax, umax = np.array(vmax), np.array(umax)
    print(f"{path.split('/')[-1]}: {n_mesh} meshes, interp {interp}")
    print(f"  v: min {min(vmin):.4f}  max {vmax.max():.4f}  (per-mesh max: median {np.median(vmax):.4f}, "
          f"meshes with v max>1: {(vmax > 1 + 1e-6).sum()}, ==1: {np.isclose(vmax, 1).sum()})")
    print(f"  u: min {min(umin):.4f}  max {umax.max():.4f}  (meshes reaching u=1: {np.isclose(umax, 1).sum()})")
    print(f"  faces touching seam: {seam_faces}, faces wrapping across seam (u span>0.5): {wrapped_faces}")
    for b in bad_v[:3]:
        print("  bad v:", b)

for p in sys.argv[1:]:
    check(p)
