#!/usr/bin/env python3
from typing import Union
import numpy as np


def get_fov_from_dfov(
    width: int,
    height: int,
    dfov: Union[int, float],
    degrees: bool = False,
):
    """
    Returns the vertical and horizontal field of view (FoV) in degrees given the diagonal field of view (dFoV) in degrees.
    https://www.litchiutilities.com/docs/fov.php
    https://www.scratchapixel.com/lessons/3d-basic-rendering/perspective-and-orthographic-projection-matrix/opengl-perspective-projection-matrix.html

    :param width (int): pixel width of the camera image
    :param height (int): pixel height of the camera image
    :param dfov (int/float): diagonal field of view of the camera (degrees).
    :param degrees (bool): whether to return the FoV in degrees. Default is False.
    """
    for key, val in locals().items():
        if key == "degrees":
            pass
        if val <= 0:
            raise ValueError(f"Parameter '{key}' cannot be less than 0. Value: {val}")
    if degrees:
        _dfov = np.deg2rad(dfov)
    else:
        _dfov = dfov
    camera_diag = np.sqrt(width**2 + height**2)
    fov_h = 2 * np.arctan(np.tan(_dfov / 2) * height / camera_diag)
    fov_w = 2 * np.arctan(np.tan(_dfov / 2) * width / camera_diag)
    if degrees:
        return np.rad2deg(fov_h), np.rad2deg(fov_w)
    else:
        return fov_h, fov_w


def get_intrinsic_matrix_from_dfov(
    width: int,
    height: int,
    dfov: Union[int, float],
    degrees: bool = True,
):
    """
    Returns the focal length in pixels given the diagonal field of view (dFoV) in degrees.
    https://www.litchiutilities.com/docs/fov.php
    https://www.scratchapixel.com/lessons/3d-basic-rendering/perspective-and-orthographic-projection-matrix/opengl-perspective-projection-matrix.html

    :param width (int): pixel width of the camera image
    :param height (int): pixel height of the camera image
    :param dfov (int/float): diagonal field of view of the camera (degrees).
    :param degrees (bool): whether the input dFoV is in degrees. Default is False.
    """
    for key, val in locals().items():
        if key == "degrees":
            pass
        if val <= 0:
            raise ValueError(f"Parameter '{key}' cannot be less than 0. Value: {val}")
    if degrees:
        _dfov = np.deg2rad(dfov)
    else:
        _dfov = dfov
    camera_diag_px = np.sqrt(width**2 + height**2)
    focal_length_px = camera_diag_px / (2 * np.tan(_dfov / 2))

    cx, cy = width / 2, height / 2

    K = np.array([[focal_length_px, 0, cx], [0, focal_length_px, cy], [0, 0, 1]])

    return K


def get_intrinsic_matrix_from_hvfov(
    width: int,
    height: int,
    hfov: Union[int, float],
    vfov: Union[int, float],
    degrees: bool = True,
):
    """
    Returns the pinhole intrinsic matrix given the horizontal and vertical fields of view; f_x and f_y differ when the
    pixel aspect does not match the FoV aspect.

    :param width (int): pixel width of the camera image
    :param height (int): pixel height of the camera image
    :param hfov (int/float): horizontal field of view (across the width).
    :param vfov (int/float): vertical field of view (across the height).
    :param degrees (bool): whether hfov and vfov are in degrees. Default is True.
    """
    for key, val in (("width", width), ("height", height), ("hfov", hfov), ("vfov", vfov)):
        if val <= 0:
            raise ValueError(f"Parameter '{key}' must be greater than 0. Value: {val}")
    _hfov, _vfov = (np.deg2rad(hfov), np.deg2rad(vfov)) if degrees else (hfov, vfov)
    if max(_hfov, _vfov) >= np.pi:
        raise ValueError(f"A pinhole field of view must be below 180 degrees, got hfov {hfov}, vfov {vfov}")
    f_x = width / (2 * np.tan(_hfov / 2))
    f_y = height / (2 * np.tan(_vfov / 2))
    return np.array([[f_x, 0, width / 2], [0, f_y, height / 2], [0, 0, 1]])


def get_intrinsic_matrix_from_metadata(depth_metadata: dict):
    """
    Intrinsic matrix (degrees) for a sensor yaml's data block: ``dfov``, or ``hfov`` and ``vfov``; exactly one of
    the two forms.
    """
    has_dfov = "dfov" in depth_metadata
    has_hvfov = "hfov" in depth_metadata or "vfov" in depth_metadata
    if has_dfov == has_hvfov:
        raise ValueError(f"Need either 'dfov' or both 'hfov' and 'vfov', got keys {sorted(depth_metadata)}")
    width, height = depth_metadata["width"], depth_metadata["height"]
    if has_dfov:
        return get_intrinsic_matrix_from_dfov(width=width, height=height, dfov=depth_metadata["dfov"], degrees=True)
    missing = [k for k in ("hfov", "vfov") if k not in depth_metadata]
    if missing:
        raise ValueError(f"'hfov' and 'vfov' go together; missing {missing}")
    return get_intrinsic_matrix_from_hvfov(
        width=width, height=height, hfov=depth_metadata["hfov"], vfov=depth_metadata["vfov"], degrees=True
    )
