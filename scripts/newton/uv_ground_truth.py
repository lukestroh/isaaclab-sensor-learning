#!/usr/bin/env python3
"""
Ground truth for what a camera pixel should see on the trees: tree part, UV, texture color and depth, by casting the
pixel's ray against the exact tree geometry on the USD stage (independent of either renderer).

- Geometry: every tree mesh under the given roots, in world space (``UsdGeom.XformCache``), fan-triangulated
  (face corners (0, k, k+1), as Newton's importer does), in one ``wp.Mesh``.
- UVs: the ``st`` primvar per triangle corner (vertex / varying: by vertex index; faceVarying: by corner).
- Color: the UV texture sampled at the hit's interpolated UV with USD's convention (st (0, 0) = bottom-left of the
  image), nearest texel; i.e. the albedo a correct renderer must output.
- Rays: ROS camera convention (x right, y down, z forward), through pixel centers, from the intrinsic matrix.
"""
import cv2
import numpy as np
import torch
import warp as wp
from pxr import Usd, UsdGeom

import isaaclab.utils.math as math_utils


@wp.kernel
def _cast(
    mesh: wp.uint64,
    origins: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    max_t: float,
    out_t: wp.array(dtype=float),
    out_face: wp.array(dtype=int),
):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, origins[i], dirs[i], max_t)
    if q.result:
        out_t[i] = q.t
        out_face[i] = q.face
    else:
        out_t[i] = -1.0
        out_face[i] = -1


class TreeGroundTruth:
    def __init__(self, stage: Usd.Stage, tree_roots: list[str], texture_path: str, device: str = "cuda:0"):
        xcache = UsdGeom.XformCache()
        points, tris, corner_uv, tri_part = [], [], [], []
        self.part_paths: list[str] = []
        n_points = 0
        for root in tree_roots:
            for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                mesh = UsdGeom.Mesh(prim)
                pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
                counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
                idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
                st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
                if len(pts) == 0 or not st or not st.HasValue():
                    continue
                m = np.asarray(xcache.GetLocalToWorldTransform(prim), dtype=np.float64)  # row-vector convention
                points.append(pts @ m[:3, :3] + m[3, :3])
                uv = np.asarray(st.ComputeFlattened(), dtype=np.float64)
                per_corner = uv if st.GetInterpolation() == UsdGeom.Tokens.faceVarying else uv[idx]
                starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
                corners = [np.stack([starts, starts + k, starts + k + 1], 1)[counts > k + 1] for k in range(1, counts.max() - 1)]
                corners = np.concatenate(corners)  # (T, 3) corner indices, fan triangulation
                tris.append(idx[corners] + n_points)
                corner_uv.append(per_corner[corners])
                self.part_paths.append(str(prim.GetParent().GetPath()))
                tri_part.append(np.full(len(corners), len(self.part_paths) - 1))
                n_points += len(pts)
        self.points = np.concatenate(points)
        self.tris = np.concatenate(tris)
        self.corner_uv = np.concatenate(corner_uv)  # (T, 3, 2)
        self.tri_part = np.concatenate(tri_part)
        self.device = device
        self._wp_points = wp.array(self.points.astype(np.float32), dtype=wp.vec3, device=device)
        self._wp_tris = wp.array(self.tris.astype(np.int32).reshape(-1), dtype=int, device=device)
        self.mesh = wp.Mesh(points=self._wp_points, indices=self._wp_tris)
        tex = cv2.imread(texture_path, cv2.IMREAD_UNCHANGED)
        self.texture = tex[..., :3][..., ::-1].copy()  # RGB, row 0 = top of the image
        return

    def cast(self, pos_w: torch.Tensor, quat_w_ros: torch.Tensor, intrinsics: torch.Tensor, height: int, width: int,
             max_t: float = 10.0) -> dict:  # fmt: skip
        """
        Per pixel of every camera (pose (N, 3) / (N, 4) xyzw ROS, intrinsics (N, 3, 3)): ``part`` index into
        ``part_paths`` (-1: no tree hit), ``depth`` along the optical axis, ``uv``, and ``color`` (RGB uint8) of the
        texture at the hit. Arrays are (N, H, W[, C]) numpy.
        """
        n = pos_w.shape[0]
        rows, cols = np.meshgrid(np.arange(height) + 0.5, np.arange(width) + 0.5, indexing="ij")
        pix = np.stack([cols, rows, np.ones_like(rows)], -1).reshape(-1, 3)  # (P, 3)
        k_inv = np.linalg.inv(intrinsics.detach().cpu().numpy().astype(np.float64))  # (N, 3, 3)
        d_cam = np.einsum("nij,pj->npi", k_inv, pix)
        d_cam /= np.linalg.norm(d_cam, axis=-1, keepdims=True)
        rot = math_utils.matrix_from_quat(quat_w_ros.detach().float()).cpu().numpy().astype(np.float64)  # (N, 3, 3)
        d_w = np.einsum("nij,npj->npi", rot, d_cam)
        o_w = np.repeat(pos_w.detach().cpu().numpy().astype(np.float64)[:, None], d_w.shape[1], axis=1)
        flat_o, flat_d = o_w.reshape(-1, 3), d_w.reshape(-1, 3)
        out_t = wp.zeros(len(flat_o), dtype=float, device=self.device)
        out_face = wp.zeros(len(flat_o), dtype=int, device=self.device)
        wp.launch(_cast, dim=len(flat_o), device=self.device,
                  inputs=[self.mesh.id, wp.array(flat_o.astype(np.float32), dtype=wp.vec3, device=self.device),
                          wp.array(flat_d.astype(np.float32), dtype=wp.vec3, device=self.device), max_t, out_t, out_face])  # fmt: skip
        t, face = out_t.numpy().astype(np.float64), out_face.numpy()
        hit = face >= 0
        part = np.where(hit, self.tri_part[np.maximum(face, 0)], -1)
        # barycentric weights of the hit point in its triangle, computed here (no reliance on the query's convention)
        p = flat_o + flat_d * t[:, None]
        a, b, c = (self.points[self.tris[np.maximum(face, 0), k]] for k in range(3))
        v0, v1, v2 = b - a, c - a, p - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.where(np.abs(d00 * d11 - d01 * d01) > 1e-20, d00 * d11 - d01 * d01, 1.0)
        wb = (d11 * d20 - d01 * d21) / den
        wc = (d00 * d21 - d01 * d20) / den
        wa = 1.0 - wb - wc
        cuv = self.corner_uv[np.maximum(face, 0)]  # (P, 3, 2)
        uv = wa[:, None] * cuv[:, 0] + wb[:, None] * cuv[:, 1] + wc[:, None] * cuv[:, 2]
        h_tex, w_tex = self.texture.shape[:2]
        col = np.clip((uv[:, 0] * w_tex).astype(np.int64), 0, w_tex - 1)
        row = np.clip(((1.0 - uv[:, 1]) * h_tex).astype(np.int64), 0, h_tex - 1)  # USD: v = 0 at the image bottom
        color = self.texture[row, col]
        forward = np.einsum("nij,j->ni", rot, np.array([0.0, 0.0, 1.0]))  # ROS optical axis +Z
        depth = t * np.einsum("npi,ni->np", d_w, forward).reshape(-1)
        shape = (n, height, width)
        return {"part": part.reshape(shape), "depth": np.where(hit, depth, 0.0).reshape(shape),
                "uv": uv.reshape(shape + (2,)), "color": color.reshape(shape + (3,))}  # fmt: skip
