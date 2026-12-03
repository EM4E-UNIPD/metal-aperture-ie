"""Planar triangular meshes: STL import and RWG topology."""

from .stl import StlInfo, load_planar_stl, read_stl
from .topology import (LOCAL_EDGES, TriMesh, add_wall_edges,
                       build_tri_mesh, build_triangle_edge_connectivity,
                       find_wall_edges)

__all__ = ['LOCAL_EDGES', 'StlInfo', 'TriMesh', 'add_wall_edges',
           'build_tri_mesh', 'build_triangle_edge_connectivity',
           'find_wall_edges', 'load_planar_stl', 'read_stl']
