"""Topology and geometry of a planar triangular mesh with RWG unknowns.

One preprocessing serves both solvers: the metal solver expands the
electric surface current on the conductor mesh, the aperture solver the
magnetic current on the slot mesh, with the same current-normalized RWG
functions on the active (interior) edges.

Conventions
-----------
* IDs stored in arrays (nodes, faces, edges, active edges) are ONE-BASED;
  0 means "none". Index NumPy arrays with ``ids - 1``.
* Faces are oriented counterclockwise seen from expected_normal (+z).
  Local edge k of a face joins its local nodes LOCAL_EDGES[k, 0:2]; the
  opposite node is LOCAL_EDGES[k, 2]: edges (1,2), (2,3), (3,1) with
  opposite vertices 3, 1, 2.
* Edges are numbered in order of first appearance, scanning the faces and
  then their local edges. G2[0:2, e] are the end nodes of edge e in the
  orientation of its first occurrence, G2[2, e] and G2[3, e] the opposite
  nodes in the first and second incident face (0 on the boundary).
* C[k, f] is the signed ID of local edge k of face f: positive when the
  face traverses the edge in its reference orientation. Matrix_C is the
  sparse face-edge incidence with the same signs: Q = Matrix_C I/(j omega)
  gives the face charges of the RWG currents I, so Matrix_C is minus the
  discrete surface divergence and its transpose the discrete gradient.
* Active edges are the edges shared by two faces, in increasing edge ID;
  with wall contact, the boundary edges lying on a side wall follow them
  (half-RWGs with a single face, see find_wall_edges).
* Supports: half k of active edge a lives on face support_faces[a, k]
  (ascending face IDs), with opposite node support_opposite[a, k] and
  orientation sign support_signs[a, k] = sigma = -sign(C) on that face.
  The current-normalized RWG on that half is
  sigma * (r - r_opposite) / (2 * area), whose divergence integrates to
  sigma = -C over the face (exp(+j omega t) charge continuity with
  Q = C I/(j omega)): positive current enters the faces with C = +1.
  Wall edges have a single half: their second entries are 0.
  The (+) triangle of an RWG (sigma = +1) is its face with C = -1, the
  second face of G2. The Fortran L kernel (L_tri_num_an) calls "pos" the
  first face of G2 (the only face of a wall half-RWG, sign +1): the
  opposite sign for every basis, which cancels in L (two signs per entry).
"""

import dataclasses
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

# Local edge k joins local nodes LOCAL_EDGES[k, 0:2]; LOCAL_EDGES[k, 2] is
# the opposite node.
LOCAL_EDGES = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]])


@dataclass
class TriMesh:
    """Planar triangular mesh with its RWG topology (one-based IDs)."""
    # Nodes and faces
    P: np.ndarray                  # Nnode-by-3 node coordinates
    FP: np.ndarray                 # Nface-by-3 node IDs, counterclockwise
    flipped_faces: np.ndarray      # Nface, faces reoriented from the input
    # Edge connectivity
    G2: np.ndarray                 # 4-by-Nedge: end nodes, opposite nodes
    C: np.ndarray                  # 3-by-Nface signed edge IDs
    Matrix_C: sp.csc_matrix        # Nface-by-Nedge signed incidence
    # Face geometry
    face_areas: np.ndarray         # Nface
    face_normals: np.ndarray       # Nface-by-3 unit normals
    face_area_vectors: np.ndarray  # Nface-by-3, area times normal
    face_barycentres: np.ndarray   # Nface-by-3
    # Edge geometry
    edge_vectors: np.ndarray       # Nedge-by-3, G2[1] - G2[0]
    edge_lengths: np.ndarray       # Nedge
    edge_midpoints: np.ndarray     # Nedge-by-3
    # RWG unknowns
    active_edges: np.ndarray       # Nactive edge IDs (ordinary, then wall)
    boundary_edges: np.ndarray     # edge IDs of the remaining boundary edges
    full_to_active: np.ndarray     # Nedge: active ID of each edge, 0 if none
    wall_edges: np.ndarray         # edge IDs of the wall half-RWGs
    support_faces: np.ndarray      # Nactive-by-2 face IDs (0: no face)
    support_local_edges: np.ndarray  # Nactive-by-2 local edge 1..3 (0: none)
    support_opposite: np.ndarray   # Nactive-by-2 opposite node IDs
    support_signs: np.ndarray      # Nactive-by-2 sigma = -sign(C), 0: none
    face_active_ids: np.ndarray    # Nface-by-3 active ID of local edge k
    face_active_signs: np.ndarray  # Nface-by-3 sigma = -sign(C), 0: none
    # Plane
    expected_normal: np.ndarray
    plane_coordinate: float
    planarity_error: float
    # Counts
    num_nodes: int
    num_faces: int
    num_edges: int
    num_active_edges: int          # ordinary plus wall edges
    num_ordinary_edges: int        # edges shared by two faces
    num_wall_edges: int
    num_boundary_edges: int

    @property
    def NN(self):
        """3-by-Nnode node coordinates (a transposed view of P)."""
        return self.P.T

    @property
    def FP_operator(self):
        """3-by-Nface face nodes (a transposed view of FP)."""
        return self.FP.T

    @property
    def FP_edge_opposite(self):
        """3-by-Nface opposite node of each local edge."""
        return self.FP.T[[2, 0, 1], :]

    @property
    def G(self):
        """2-by-Nedge end nodes of every edge (a view of G2)."""
        return self.G2[0:2, :]

    @property
    def is_wall_active(self):
        """Nactive booleans: True for the wall half-RWGs."""
        mask = np.zeros(self.num_active_edges, dtype=bool)
        mask[self.num_ordinary_edges:] = True
        return mask


def build_triangle_edge_connectivity(face_nodes):
    """Oriented edge table and signed face-edge incidence of a triangle mesh.

    face_nodes is the one-based 3-by-Nface node table. Returns edge_faces
    (4-by-Nedge: oriented edge nodes, then the opposite nodes of the first
    and second incident faces, 0 on the boundary), face_edges (3-by-Nface
    signed one-based edge IDs) and the number of faces incident on every
    edge. Edges are numbered in order of first appearance, scanning faces
    and then local edges.
    """
    face_nodes = np.asarray(face_nodes, dtype=np.int64)
    num_faces = face_nodes.shape[1]
    first_node = face_nodes[LOCAL_EDGES[:, 0], :].T.ravel()
    second_node = face_nodes[LOCAL_EDGES[:, 1], :].T.ravel()
    opposite_node = face_nodes[LOCAL_EDGES[:, 2], :].T.ravel()

    # One integer key per unordered node pair: a single 1-D unique gives
    # the first occurrences, the edge of every occurrence and the counts.
    base = np.int64(max(int(face_nodes.max()), 0)+1)
    keys = np.minimum(first_node, second_node)*base \
        + np.maximum(first_node, second_node)
    _, first, inverse, counts = np.unique(keys, return_index=True,
                                          return_inverse=True,
                                          return_counts=True)
    order = np.argsort(first, kind='stable')
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    edge_of_occurrence = rank[inverse.ravel()]
    first_occurrence = first[order]

    edge_faces = np.zeros((4, order.size), dtype=np.int64)
    edge_faces[0] = first_node[first_occurrence]
    edge_faces[1] = second_node[first_occurrence]
    edge_faces[2] = opposite_node[first_occurrence]
    later = np.ones(edge_of_occurrence.size, dtype=bool)
    later[first_occurrence] = False
    edge_faces[3, edge_of_occurrence[later]] = opposite_node[later]

    same_orientation = first_node == edge_faces[0, edge_of_occurrence]
    signed_ids = np.where(same_orientation, 1, -1)*(edge_of_occurrence+1)
    face_edges = signed_ids.reshape(num_faces, 3).T.copy()
    return edge_faces, face_edges, counts[order]


def build_tri_mesh(P, FP, expected_normal=(0, 0, 1), planarity_tol=None,
                   normal_tol=1e-10, area_tol=None, wall_box=None,
                   wall_tolerance=None):
    """Validate a planar triangular mesh and build its RWG topology.

    P (Nnode-by-3) and one-based FP (Nface-by-3). The faces are reoriented
    toward expected_normal. wall_box = (dim_x, dim_y) enables the contact
    of the mesh with the side walls x = 0, dim_x and y = 0, dim_y of the
    cavity: the boundary edges lying on a wall become active half-RWGs
    (find_wall_edges, wall_tolerance). Returns a TriMesh.
    """
    P = np.asarray(P, dtype=np.float64)
    FP = np.asarray(FP)
    _validate_mesh_arrays(P, FP)
    FP = FP.astype(np.int64)

    expected_normal = np.asarray(expected_normal, dtype=np.float64).reshape(3)
    if not (np.all(np.isfinite(expected_normal))
            and np.linalg.norm(expected_normal) > 0):
        raise ValueError('build_tri_mesh:InvalidExpectedNormal - '
                         'expected_normal must be a finite nonzero three-vector.')
    expected_normal = expected_normal/np.linalg.norm(expected_normal)

    coordinate_scale = np.max(P.max(axis=0)-P.min(axis=0))
    coordinate_scale = max(coordinate_scale, np.max(np.abs(P)))
    coordinate_scale = max(coordinate_scale, 1e-3)
    if planarity_tol is None:
        planarity_tol = 1e-12*coordinate_scale
    if area_tol is None:
        area_tol = 1e-14*coordinate_scale**2
    for value, name in ((planarity_tol, 'planarity_tol'),
                        (normal_tol, 'normal_tol'), (area_tol, 'area_tol')):
        _validate_scalar(value, name)

    plane_coordinates = P @ expected_normal
    planarity_error = plane_coordinates.max()-plane_coordinates.min()
    if planarity_error > planarity_tol:
        raise ValueError(
            'build_tri_mesh:NonPlanar - All nodes must lie on one plane '
            f'normal to expected_normal. Error {planarity_error:.3g} exceeds '
            f'tolerance {planarity_tol:.3g}.')

    if np.unique(np.sort(FP, axis=1), axis=0).shape[0] != FP.shape[0]:
        raise ValueError('build_tri_mesh:DuplicateFace - FP contains '
                         'duplicate triangles.')

    _, face_areas, face_normals = _face_geometry(P, FP)
    if np.any(face_areas <= area_tol):
        raise ValueError(
            'build_tri_mesh:DegenerateFace - Every triangle must have area '
            f'greater than {area_tol:.3g} m^2.')

    normal_alignment = face_normals @ expected_normal
    if np.any(np.abs(np.abs(normal_alignment)-1) > normal_tol):
        raise ValueError('build_tri_mesh:UnexpectedNormal - Face normals must '
                         'be parallel to expected_normal.')

    flipped_faces = normal_alignment < 0
    FP_normalized = FP.copy()
    FP_normalized[np.ix_(flipped_faces, [1, 2])] = \
        FP[np.ix_(flipped_faces, [2, 1])]

    face_cross, face_areas, face_normals = _face_geometry(P, FP_normalized)
    if np.any(face_normals @ expected_normal <= 0):
        raise ValueError('build_tri_mesh:OrientationFailure - Failed to orient '
                         'every face toward expected_normal.')

    G2, C, incident_faces = build_triangle_edge_connectivity(FP_normalized.T)
    if np.any(incident_faces > 2):
        raise ValueError('build_tri_mesh:NonManifoldEdge - Every mesh edge '
                         'must be incident on at most two faces.')
    G = G2[0:2, :]
    num_nodes = P.shape[0]
    num_faces = FP_normalized.shape[0]
    num_edges = G.shape[1]

    face_ids = np.repeat(np.arange(num_faces), 3)
    flat_C = C.T.ravel()
    Matrix_C = sp.csc_matrix(
        (np.sign(flat_C).astype(np.float64), (face_ids, np.abs(flat_C)-1)),
        shape=(num_faces, num_edges))

    # Consistency of the incidences (C G = 0): every face boundary is closed.
    edge_rows = np.concatenate([np.arange(num_edges), np.arange(num_edges)])
    node_columns = np.concatenate([G[0], G[1]])-1
    incidence_values = np.concatenate([-np.ones(num_edges), np.ones(num_edges)])
    edge_node_incidence = sp.csc_matrix(
        (incidence_values, (edge_rows, node_columns)),
        shape=(num_edges, num_nodes))
    if (Matrix_C @ edge_node_incidence).count_nonzero() != 0:
        raise ValueError('build_tri_mesh:InvalidIncidence - The face-edge and '
                         'edge-node incidence matrices violate C*G = 0.')
    del edge_node_incidence

    edge_vectors = P[G[1]-1, :]-P[G[0]-1, :]
    edge_lengths = np.sqrt(np.sum(edge_vectors**2, axis=1))
    edge_midpoints = 0.5*(P[G[0]-1, :]+P[G[1]-1, :])
    face_barycentres = (P[FP_normalized[:, 0]-1, :]
                        + P[FP_normalized[:, 1]-1, :]
                        + P[FP_normalized[:, 2]-1, :])/3

    ordinary_edges = np.flatnonzero(G2[3, :] != 0)+1
    boundary_edges = np.flatnonzero(G2[3, :] == 0)+1
    wall_edges = np.zeros(0, dtype=np.int64)
    if wall_box is not None:
        wall_edges = find_wall_edges(P, G, boundary_edges, wall_box[0],
                                     wall_box[1], wall_tolerance)
        boundary_edges = boundary_edges[~np.isin(boundary_edges, wall_edges)]
    active_edges = np.concatenate([ordinary_edges, wall_edges])

    mesh = TriMesh(
        P=P, FP=FP_normalized, flipped_faces=flipped_faces, G2=G2, C=C,
        Matrix_C=Matrix_C, face_areas=face_areas, face_normals=face_normals,
        face_area_vectors=0.5*face_cross, face_barycentres=face_barycentres,
        edge_vectors=edge_vectors, edge_lengths=edge_lengths,
        edge_midpoints=edge_midpoints, active_edges=active_edges,
        boundary_edges=boundary_edges, full_to_active=None,
        wall_edges=wall_edges, support_faces=None, support_local_edges=None,
        support_opposite=None, support_signs=None, face_active_ids=None,
        face_active_signs=None, expected_normal=expected_normal,
        plane_coordinate=float(np.mean(plane_coordinates)),
        planarity_error=float(planarity_error), num_nodes=num_nodes,
        num_faces=num_faces, num_edges=num_edges,
        num_active_edges=active_edges.size,
        num_ordinary_edges=ordinary_edges.size,
        num_wall_edges=wall_edges.size,
        num_boundary_edges=boundary_edges.size)
    _fill_active_tables(mesh)
    return mesh


def find_wall_edges(P, G, boundary_edges, dim_x, dim_y, tolerance=None):
    """Boundary edges (one-based IDs) lying on a side wall of the cavity.

    An edge is on a wall when both its end nodes are within tolerance of
    the same wall line x = 0, x = dim_x, y = 0 or y = dim_y; tolerance
    defaults to 1e-9 times the larger box side.
    """
    if tolerance is None:
        tolerance = 1e-9*max(dim_x, dim_y)
    edges = np.asarray(boundary_edges, dtype=np.int64)
    if edges.size == 0:
        return edges
    ends = P[G[:, edges-1]-1]                         # 2-by-K-by-3
    x, y = ends[..., 0], ends[..., 1]
    on_wall = np.zeros(edges.size, dtype=bool)
    for coordinate, limit in ((x, 0.0), (x, dim_x), (y, 0.0), (y, dim_y)):
        on_wall |= np.all(np.abs(coordinate-limit) <= tolerance, axis=0)
    return edges[on_wall]


def add_wall_edges(mesh, dim_x, dim_y, tolerance=None):
    """Copy of mesh with its wall edges appended to the active edges.

    The ordinary active edges keep their order and come first; the wall
    edges follow in increasing edge ID. Only the tables that depend on the
    active edges are recomputed; the geometry arrays are shared.
    """
    if mesh.num_wall_edges:
        raise ValueError('add_wall_edges:AlreadyPresent - the mesh already '
                         'has wall edges.')
    wall = find_wall_edges(mesh.P, mesh.G, mesh.boundary_edges, dim_x, dim_y,
                           tolerance)
    result = dataclasses.replace(
        mesh, active_edges=np.concatenate([mesh.active_edges, wall]),
        boundary_edges=mesh.boundary_edges[~np.isin(mesh.boundary_edges, wall)],
        wall_edges=wall, num_active_edges=mesh.num_active_edges+wall.size,
        num_wall_edges=wall.size,
        num_boundary_edges=mesh.num_boundary_edges-wall.size)
    _fill_active_tables(result)
    return result


def _fill_active_tables(mesh):
    """Active-edge numbering, supports and per-face active IDs (in place)."""
    num_faces = mesh.num_faces
    occurrence_edges = np.abs(mesh.C).T.ravel()           # occurrence 3f+k
    # RWG orientation sigma = -sign(C) of every face-edge occurrence.
    occurrence_signs = -np.sign(mesh.C).T.ravel()
    order = np.argsort(occurrence_edges, kind='stable')   # by edge, then face
    sorted_edges = occurrence_edges[order]
    first = np.searchsorted(sorted_edges, mesh.active_edges, side='left')
    count = np.searchsorted(sorted_edges, mesh.active_edges, side='right')-first
    wall = mesh.is_wall_active
    invalid = np.flatnonzero(np.where(wall, count != 1, count != 2))
    if invalid.size:
        raise ValueError(
            'build_tri_mesh:InvalidActiveEdge - Active edge '
            f'{mesh.active_edges[invalid[0]]} does not have the expected '
            'number of incident faces.')

    occurrences = np.full((mesh.num_active_edges, 2), -1, dtype=np.int64)
    occurrences[:, 0] = order[first]
    two = ~wall
    occurrences[two, 1] = order[first[two]+1]
    present = occurrences >= 0
    faces = np.where(present, occurrences//3, 0)
    local = np.where(present, occurrences % 3, 0)
    opposite = mesh.FP[faces, LOCAL_EDGES[local, 2]]
    signs = occurrence_signs[np.where(present, occurrences, 0)]

    mesh.support_faces = np.where(present, faces+1, 0)
    mesh.support_local_edges = np.where(present, local+1, 0)
    mesh.support_opposite = np.where(present, opposite, 0)
    mesh.support_signs = np.where(present, signs, 0).astype(np.float64)

    full_to_active = np.zeros(mesh.num_edges, dtype=np.int64)
    full_to_active[mesh.active_edges-1] = np.arange(1, mesh.num_active_edges+1)
    mesh.full_to_active = full_to_active
    face_active_ids = full_to_active[occurrence_edges-1].reshape(num_faces, 3)
    mesh.face_active_ids = face_active_ids
    mesh.face_active_signs = np.where(
        face_active_ids > 0, occurrence_signs.reshape(num_faces, 3),
        0).astype(np.float64)


def _validate_mesh_arrays(P, FP):
    if not (np.isrealobj(P) and P.ndim == 2 and P.shape[1] == 3
            and P.shape[0] >= 3 and np.all(np.isfinite(P))):
        raise ValueError('build_tri_mesh:InvalidNodes - P must be a finite '
                         'real Nnode-by-3 numeric array.')
    if not (np.isrealobj(FP) and FP.ndim == 2 and FP.shape[1] == 3
            and FP.size > 0 and np.all(np.isfinite(FP))
            and np.all(FP == np.trunc(FP)) and np.all(FP >= 1)
            and np.all(FP <= P.shape[0])):
        raise ValueError('build_tri_mesh:InvalidFaces - FP must contain valid '
                         'one-based integer node IDs in Nface-by-3 form.')
    if np.any((FP[:, 0] == FP[:, 1]) | (FP[:, 1] == FP[:, 2])
              | (FP[:, 2] == FP[:, 0])):
        raise ValueError('build_tri_mesh:InvalidFaces - Every face must '
                         'contain three distinct node IDs.')


def _face_geometry(P, FP):
    edge_1 = P[FP[:, 1]-1, :]-P[FP[:, 0]-1, :]
    edge_2 = P[FP[:, 2]-1, :]-P[FP[:, 0]-1, :]
    twice_area_vectors = np.cross(edge_1, edge_2)
    twice_areas = np.sqrt(np.sum(twice_area_vectors**2, axis=1))
    areas = 0.5*twice_areas
    normals = np.zeros_like(twice_area_vectors)
    nonzero = twice_areas > 0
    normals[nonzero] = twice_area_vectors[nonzero]/twice_areas[nonzero, None]
    return twice_area_vectors, areas, normals


def _validate_scalar(value, name):
    ok = (isinstance(value, (int, float, np.integer, np.floating))
          and not isinstance(value, bool) and np.isfinite(value) and value > 0)
    if not ok:
        raise ValueError(f'Invalid option {name}: must be a finite positive '
                         'real scalar.')
