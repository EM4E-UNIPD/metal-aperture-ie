"""Reading planar triangular STL meshes.

Both solvers read their meshes with the routines of this module: the metal
solver a mesh of the conductors, the aperture solver a mesh of the slots.

ID convention: node and face IDs stored in arrays are one-based (0 means
"none"). Index NumPy arrays with
``ids - 1``.
"""

import os
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class StlInfo:
    """Summary of an STL import (bounds before and after the z shift)."""
    filename: str
    file_size_bytes: int
    coordinate_scale: float
    num_nodes: int
    num_faces: int
    input_bounds: np.ndarray       # 2-by-3, min/max of the scaled STL points
    output_bounds: np.ndarray      # 2-by-3, after the z shift
    input_z_spread: float
    planarity_tolerance: float
    target_z: Optional[float]
    applied_z_shift: float


def read_stl(filename):
    """Read an ASCII or binary STL file.

    Coordinates are kept in single precision, as stored in the file, and
    duplicate vertices are merged in order of first appearance (the node
    numbering of MATLAB stlread). Returns float32 points (Nnode-by-3) and
    one-based int64 connectivity (Nface-by-3).
    """
    with open(filename, 'rb') as stream:
        data = stream.read()
    num_binary_faces = (int.from_bytes(data[80:84], 'little')
                        if len(data) >= 84 else -1)
    if len(data) == 84+50*num_binary_faces:
        record = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)),
                           ('attribute', '<u2')])
        faces = np.frombuffer(data, dtype=record, offset=84,
                              count=num_binary_faces)
        corners = faces['vertices'].reshape(-1, 3)
    else:
        text = data.decode('ascii', errors='replace')
        corners = np.array(re.findall(
            r'vertex\s+(\S+)\s+(\S+)\s+(\S+)', text), dtype=np.float32)
    if corners.size == 0 or corners.shape[0] % 3 != 0:
        raise ValueError(f'read_stl:UnexpectedStlOutput - Cannot read '
                         f'triangles from {filename}.')
    _, first, inverse = np.unique(corners, axis=0, return_index=True,
                                  return_inverse=True)
    order = np.argsort(first, kind='stable')
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    points = corners[first[order]]
    connectivity = rank[inverse.ravel()].reshape(-1, 3).astype(np.int64)+1
    return points, connectivity


def load_planar_stl(filename, target_z=None, coordinate_scale=1,
                    planarity_tolerance=None):
    """Load a planar triangular STL surface mesh.

    Returns node coordinates P (Nnode-by-3, float64), one-based
    connectivity FP (Nface-by-3) and an StlInfo record. coordinate_scale
    multiplies all coordinates (e.g. 1e-3 for a file in millimetres);
    target_z, when given, translates the mesh rigidly to that height. The
    mesh must be horizontal: its z spread may not exceed
    planarity_tolerance (default 1e-12 times the largest coordinate span).
    """
    filename = os.fspath(filename)
    if not os.path.isfile(filename):
        raise FileNotFoundError(
            f'load_planar_stl:FileNotFound - STL file not found: {filename}')
    _validate_scalar(coordinate_scale, 'coordinate_scale', positive=True)
    if target_z is not None:
        _validate_scalar(target_z, 'target_z', positive=None)

    points, FP = read_stl(filename)
    P = points.astype(np.float64)*coordinate_scale
    if not np.all(np.isfinite(P)):
        raise ValueError('load_planar_stl:InvalidMesh - The STL must contain '
                         'finite three-dimensional triangular data.')

    coordinate_span = np.max(P.max(axis=0)-P.min(axis=0))
    if planarity_tolerance is None:
        planarity_tolerance = max(1e-12*coordinate_span, 1e-15)
    _validate_scalar(planarity_tolerance, 'planarity_tolerance', positive=False)

    input_z_bounds = np.array([P[:, 2].min(), P[:, 2].max()])
    input_z_spread = input_z_bounds[1]-input_z_bounds[0]
    if input_z_spread > planarity_tolerance:
        raise ValueError(
            f'load_planar_stl:NonPlanar - The STL z spread {input_z_spread:.6g}'
            f' m exceeds planarity_tolerance {planarity_tolerance:.6g} m. Only '
            'horizontal planar meshes are supported.')

    z_shift = 0.0
    if target_z is not None:
        z_shift = target_z-np.mean(input_z_bounds)
        P[:, 2] = P[:, 2]+z_shift

    # The STL points are single precision: their bounds are reported in
    # single precision as well (as MATLAB stlread does).
    input_bounds = np.vstack([points.min(axis=0), points.max(axis=0)]) \
        * np.float32(coordinate_scale)
    info = StlInfo(
        filename=filename, file_size_bytes=os.path.getsize(filename),
        coordinate_scale=coordinate_scale, num_nodes=P.shape[0],
        num_faces=FP.shape[0], input_bounds=input_bounds,
        output_bounds=np.vstack([P.min(axis=0), P.max(axis=0)]),
        input_z_spread=input_z_spread, planarity_tolerance=planarity_tolerance,
        target_z=target_z, applied_z_shift=z_shift)
    return P, FP, info


def _validate_scalar(value, name, positive):
    """positive=True: > 0, False: >= 0, None: any finite real."""
    ok = (isinstance(value, (int, float, np.integer, np.floating))
          and not isinstance(value, bool) and np.isfinite(value))
    if ok and positive is True:
        ok = value > 0
    elif ok and positive is False:
        ok = value >= 0
    if not ok:
        raise ValueError(f'Invalid option {name}: must be a finite '
                         f"{'positive ' if positive else ''}real scalar.")
