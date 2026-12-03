"""Lumped series branches and port functionals of both solvers.

A branch (source, load, air bridge, ...) is a series R-L-1/C element with
an optional voltage source between a start and an end terminal.

Convention of both solvers: the end terminal is the
'+' terminal. The branch current flows through the element from start to
end, i.e. it enters the structure at the end terminal; the branch voltage
is the voltage of the structure between the terminals, phi_end - phi_start;
each branch obeys (phi_end - phi_start) + Z i = V_s.

* Metal: the branch adds one current unknown coupled to the field through
  the charges of its terminal faces only (charge incidence A_l: -1 on the
  start face, +1 on the end face, or the weights of a distributed
  terminal), the convention of C (Q = C I/(j omega), RWG orientation
  sigma = -sign(C)). The charge projections C_a^T <psi> and A_l^T <psi>
  are prepared once (prepare_charge_projection).
* Aperture: the branch voltage is minus the line integral of E = z x M
  along the segment from start to end (branch_voltage_functionals, Q); a
  rectangular port gives minus the average of the integral of E_y across
  the gap (port_voltage_functional, q).

Ports of co-lib-IEoperators lumped_ports and of the original Python code
(lumped.py, aperture port.py, branches.py, mesh.py).
"""

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import shapely
from shapely.geometry import Polygon

from .projection import face_mode_averages

__all__ = ['LumpedBranch', 'check_branch_names', 'series_impedance',
           'BranchTerminals',
           'select_terminal_faces', 'branch_incidence', 'ChargeProjection',
           'prepare_charge_projection', 'BranchFunctionalInfo',
           'branch_voltage_functionals', 'port_voltage_functional',
           'PortPatchInfo', 'validate_port_patch']


# --- branches -------------------------------------------------------------

def _point(value, name):
    value = np.asarray(value, dtype=float).ravel()
    if value.size not in (2, 3) or not np.all(np.isfinite(value)):
        raise ValueError(f'InvalidBranch: {name} must be a finite point '
                         '(x, y) or (x, y, z).')
    return value


def _segment(value, name):
    if value is None:
        return None
    points = tuple(_point(p, name) for p in value)
    if len(points) != 2 or not np.linalg.norm(points[1][:2]-points[0][:2]) > 0:
        raise ValueError(f'InvalidBranch: {name} must be two distinct '
                         'points.')
    return points


@dataclass(frozen=True)
class LumpedBranch:
    """Series R-L-1/C branch with an optional source, from start to end.

    start, end: terminal points (x, y) or (x, y, z) [m]; R [ohm], L [H],
    invC [1/F] (all >= 0); source_voltage [V]; role: free label
    (e.g. 'feed', 'load', 'air_bridge'), no effect on the computation;
    start_segment, end_segment: optional pairs of points of distributed
    metal terminals (the current enters uniformly along the segment; the
    aperture uses start and end).
    """
    name: str
    start: np.ndarray
    end: np.ndarray
    R: float = 0.0
    L: float = 0.0
    invC: float = 0.0
    source_voltage: complex = 0.0
    role: str = ''
    start_segment: tuple = None
    end_segment: tuple = None

    def __post_init__(self):
        set_field = object.__setattr__
        set_field(self, 'name', str(self.name))
        set_field(self, 'role', str(self.role))
        set_field(self, 'start', _point(self.start, f'{self.name}.start'))
        set_field(self, 'end', _point(self.end, f'{self.name}.end'))
        if not np.linalg.norm(self.end[:2]-self.start[:2]) > 0:
            raise ValueError(f'InvalidBranch: {self.name} needs distinct '
                             'start and end points.')
        for field_name in ('R', 'L', 'invC'):
            value = float(getattr(self, field_name))
            if not (np.isfinite(value) and value >= 0):
                raise ValueError(f'InvalidBranch: {self.name}.{field_name} '
                                 'must be finite and nonnegative.')
            set_field(self, field_name, value)
        source = complex(self.source_voltage)
        if not np.isfinite(source):
            raise ValueError(f'InvalidBranch: {self.name}.source_voltage '
                             'must be finite.')
        set_field(self, 'source_voltage', source)
        set_field(self, 'start_segment',
                  _segment(self.start_segment, f'{self.name}.start_segment'))
        set_field(self, 'end_segment',
                  _segment(self.end_segment, f'{self.name}.end_segment'))


def check_branch_names(branches):
    """Branch names must be distinct (they identify the ports)."""
    names = [b.name for b in branches]
    duplicated = sorted({n for n in names if names.count(n) > 1})
    if duplicated:
        raise ValueError('DuplicateBranchNames: branch names must be '
                         f'distinct ({", ".join(duplicated)}).')


def series_impedance(branches, frequency):
    """Z = R + j omega L + invC/(j omega) of every branch (exp(+jwt))."""
    if not (np.isscalar(frequency) and np.isrealobj(frequency)
            and np.isfinite(frequency) and frequency > 0):
        raise ValueError('InvalidFrequency: frequency must be a finite '
                         'positive scalar [Hz].')
    if not branches:
        raise ValueError('InvalidBranches: at least one branch is required.')
    R = np.array([b.R for b in branches], dtype=float)
    L = np.array([b.L for b in branches], dtype=float)
    invC = np.array([b.invC for b in branches], dtype=float)
    omega = 2*np.pi*frequency
    return R.astype(np.complex128)+1j*omega*L+invC/(1j*omega)


# --- metal: terminals and charge incidence --------------------------------

@dataclass(frozen=True)
class BranchTerminals:
    """Terminal faces (one-based) of a branch on the metal mesh. Point
    terminals: start_faces = [start_face], weight 1; distributed terminals:
    the faces crossed by the segment and the fractions of its length."""
    name: str
    start_face: int
    end_face: int
    start_distance: float
    end_distance: float
    start_faces: np.ndarray
    start_weights: np.ndarray
    end_faces: np.ndarray
    end_weights: np.ndarray


def select_terminal_faces(mesh, branches, maximum_distance=0.0):
    """Faces of the terminals of every branch (port of
    select_pec_lumped_terminal_faces).

    A point inside (or on) faces of the mesh is assigned to the one whose
    centroid is nearest; a point outside the mesh to the nearest face, if
    within maximum_distance [m] (default 0: terminals on the metal).
    """
    if not (np.isscalar(maximum_distance) and maximum_distance >= 0
            and not np.isnan(maximum_distance)):
        raise ValueError('InvalidDistance: maximum_distance must be a '
                         'nonnegative scalar.')
    z_plane = float(mesh.plane_coordinate)
    selection = []
    for branch in branches:
        start = _with_plane(branch.start, z_plane)
        end = _with_plane(branch.end, z_plane)
        start_face, start_distance = _nearest_face(mesh, start)
        end_face, end_distance = _nearest_face(mesh, end)
        start_faces = np.array([start_face])
        start_weights = np.array([1.0])
        end_faces = np.array([end_face])
        end_weights = np.array([1.0])
        if branch.start_segment is not None:
            start_faces, start_weights = _segment_faces(
                mesh, branch.start_segment, branch.name)
            start_face = int(start_faces[np.argmax(start_weights)])
            start_distance = 0.0
        if branch.end_segment is not None:
            end_faces, end_weights = _segment_faces(
                mesh, branch.end_segment, branch.name)
            end_face = int(end_faces[np.argmax(end_weights)])
            end_distance = 0.0
        if max(start_distance, end_distance) > maximum_distance:
            raise ValueError(f'TerminalTooFar: branch {branch.name} has a '
                             'terminal farther than maximum_distance from '
                             'the metal.')
        if np.intersect1d(start_faces, end_faces).size:
            raise ValueError(f'CoincidentFaces: branch {branch.name} maps '
                             'both terminals to the same face.')
        selection.append(BranchTerminals(
            name=branch.name, start_face=start_face, end_face=end_face,
            start_distance=start_distance, end_distance=end_distance,
            start_faces=start_faces, start_weights=start_weights,
            end_faces=end_faces, end_weights=end_weights))
    return selection


def _with_plane(point, z_plane):
    return point if point.size == 3 else np.array([point[0], point[1],
                                                   z_plane])


def _segment_faces(mesh, segment, name):
    """One-based faces crossed by a segment and the fraction of its length
    in each (a distributed terminal)."""
    a, b = (np.asarray(p, dtype=float)[:2] for p in segment)
    xy = mesh.P[:, 0:2]
    edges = np.vstack([mesh.FP[:, [0, 1]], mesh.FP[:, [1, 2]],
                       mesh.FP[:, [2, 0]]])-1
    p, q = xy[edges[:, 0]], xy[edges[:, 1]]
    d, e = b-a, q-p
    denominator = d[0]*e[:, 1]-d[1]*e[:, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = ((p[:, 0]-a[0])*e[:, 1]-(p[:, 1]-a[1])*e[:, 0])/denominator
        u = ((p[:, 0]-a[0])*d[1]-(p[:, 1]-a[1])*d[0])/denominator
    hit = (np.abs(denominator) > 0) & (t > 0) & (t < 1) & (u >= 0) & (u <= 1)
    parameters = np.unique(np.concatenate([[0.0, 1.0], t[hit]]))
    middles = a+np.outer(0.5*(parameters[:-1]+parameters[1:]), d)
    pieces = np.diff(parameters)
    faces = []
    for point in middles:
        face, distance = _nearest_face(mesh, np.array([*point, mesh.P[0, 2]]))
        if distance > 0:
            raise ValueError(f'SegmentOffMesh: branch {name} has a terminal '
                             'segment outside the metal mesh.')
        faces.append(face)
    faces = np.asarray(faces)
    unique, inverse = np.unique(faces, return_inverse=True)
    weights = np.bincount(inverse, weights=pieces)
    return unique, weights/weights.sum()


def _nearest_face(mesh, point):
    """One-based face containing point (nearest centroid) or nearest face,
    and its distance (0 inside)."""
    xy = mesh.P[:, 0:2]
    faces = mesh.FP-1
    a, b, c = xy[faces[:, 0]], xy[faces[:, 1]], xy[faces[:, 2]]
    v0, v1, v2 = b-a, c-a, point[0:2]-a
    denominator = v0[:, 0]*v1[:, 1]-v1[:, 0]*v0[:, 1]
    u = (v2[:, 0]*v1[:, 1]-v1[:, 0]*v2[:, 1])/denominator
    v = (v0[:, 0]*v2[:, 1]-v2[:, 0]*v0[:, 1])/denominator
    tolerance = 1e-10
    inside = (u >= -tolerance) & (v >= -tolerance) & (u+v <= 1+tolerance)
    face_z = mesh.P[faces, 2]
    z_distance = np.abs(np.mean(face_z, axis=1)-point[2])
    inside &= z_distance <= 64*np.spacing(max(1.0, abs(point[2])))
    centres = (a+b+c)/3
    if np.any(inside):
        candidates = np.flatnonzero(inside)
        local = np.argmin(np.linalg.norm(centres[candidates]-point[0:2],
                                         axis=1))
        return int(candidates[local])+1, 0.0
    face_distance = np.min(np.column_stack([
        _point_segment_distance(point[0:2], a, b),
        _point_segment_distance(point[0:2], b, c),
        _point_segment_distance(point[0:2], c, a)]), axis=1)
    distances = np.hypot(face_distance, z_distance)
    face = int(np.argmin(distances))
    return face+1, float(distances[face])


def _point_segment_distance(point, a, b):
    ab = b-a
    denominator = np.sum(ab**2, axis=1)
    parameter = np.clip(np.sum((point-a)*ab, axis=1)/denominator, 0, 1)
    return np.linalg.norm(a+parameter[:, None]*ab-point, axis=1)


def branch_incidence(num_faces, terminals):
    """Sparse Nface-by-Nbranch charge incidence A_l (port of
    build_lumped_branch_incidence): minus the start weights, plus the end
    weights; every column is charge neutral."""
    rows, columns, values = [], [], []
    for k, t in enumerate(terminals):
        for faces, weights, sign in ((t.start_faces, t.start_weights, -1.0),
                                     (t.end_faces, t.end_weights, 1.0)):
            rows += [int(f) for f in faces]
            columns += [k]*len(faces)
            values += [sign*float(w) for w in weights]
    rows = np.asarray(rows)
    if rows.size == 0 or np.any(rows < 1) or np.any(rows > num_faces):
        raise ValueError('InvalidTerminalFace: every terminal face must be '
                         'an integer from 1 to num_faces.')
    A_l = sp.csc_matrix((values, (rows-1, columns)),
                        shape=(int(num_faces), len(terminals)))
    total = np.abs(np.asarray(A_l.sum(axis=0))).ravel()
    if np.any(total > 1e-12):
        raise ValueError('NonNeutralBranch: a branch column of A_l has a '
                         'nonzero total charge.')
    return A_l


@dataclass(frozen=True)
class ChargeProjection:
    """Charge projections on the modes (K = modes.num_modes): full =
    [C_a, A_l]^T <psi> ((N + Nbranch)-by-K); rwg = C_a^T <psi> and
    branches = A_l^T <psi> are views of it."""
    full: np.ndarray
    num_bases: int
    seconds: float

    @property
    def rwg(self):
        return self.full[:self.num_bases]

    @property
    def branches(self):
        return self.full[self.num_bases:]


def prepare_charge_projection(mesh, modes, A_l, num_threads,
                              mode_block_size=64):
    """C_a^T <psi> and A_l^T <psi> by blocks of modes (port of
    project_charge_incidence; the full <psi> is not kept)."""
    start = time.perf_counter()
    incidence_T = sp.hstack([mesh.Matrix_C[:, mesh.active_edges-1],
                             sp.csc_matrix(A_l)], format='csc').T.tocsr()
    N = mesh.num_active_edges
    out = np.zeros((incidence_T.shape[0], modes.num_modes))
    for first in range(0, modes.num_modes, mode_block_size):
        block = np.arange(first, min(first+mode_block_size, modes.num_modes))
        out[:, block] = np.asarray(
            incidence_T @ face_mode_averages(mesh, modes, num_threads, block))
    return ChargeProjection(full=out, num_bases=N,
                            seconds=time.perf_counter()-start)


# --- aperture: voltage functionals ----------------------------------------

@dataclass(frozen=True)
class BranchFunctionalInfo:
    name: str
    segment_length: float
    aperture_path_length: float
    num_intersected_faces: int
    num_aperture_intervals: int
    functional_norm: float


def branch_voltage_functionals(mesh, branches, require_support=True):
    """Q (Nactive-by-Nbranch): Q[:, k]^T c is the voltage of branch k,
    phi_end - phi_start = minus the line integral of E_t = z x M along the
    branch from start to end, over its parts inside aperture faces
    (midpoint rule, exact for RWGs). Port of
    build_aperture_branch_voltage_functionals, with the opposite sign
    (package convention, end = '+'). Returns (Q, info)."""
    if not branches:
        raise ValueError('InvalidBranches: at least one branch is required.')
    Q = np.zeros((mesh.num_active_edges, len(branches)))
    metadata = []
    xy_all = mesh.P[:, :2]
    geometry_scale = max(xy_all.max()-xy_all.min(), np.abs(xy_all).max(),
                         np.finfo(float).tiny)
    geometry_tolerance = 1e-12*geometry_scale
    opposite_local = (2, 0, 1)
    triangles = xy_all[mesh.FP-1]
    triangle_min, triangle_max = triangles.min(axis=1), triangles.max(axis=1)
    for branch_id, branch in enumerate(branches):
        start_xy = np.asarray(branch.start[:2], dtype=np.float64)
        end_xy = np.asarray(branch.end[:2], dtype=np.float64)
        direction = end_xy-start_xy
        segment_length = np.linalg.norm(direction)
        parameter_tolerance = geometry_tolerance/segment_length
        face_intervals = np.full((mesh.num_faces, 2), np.nan)
        intersects = np.zeros(mesh.num_faces, dtype=bool)
        segment_min = np.minimum(start_xy, end_xy)-geometry_tolerance
        segment_max = np.maximum(start_xy, end_xy)+geometry_tolerance
        overlap = (np.all(segment_max >= triangle_min, axis=1)
                   & np.all(segment_min <= triangle_max, axis=1))
        for face in np.flatnonzero(overlap):
            t_start, t_end, hit = _clip_segment_to_triangle(
                start_xy, direction, triangles[face], geometry_tolerance)
            if hit and t_end-t_start > parameter_tolerance:
                face_intervals[face] = (t_start, t_end)
                intersects[face] = True
        faces = np.flatnonzero(intersects)
        if faces.size == 0:
            if require_support:
                raise ValueError(f'NoSupport: branch {branch.name} does not '
                                 'cross any aperture face.')
            metadata.append(BranchFunctionalInfo(branch.name, segment_length,
                                                 0.0, 0, 0, 0.0))
            continue
        breakpoints = _merge_breakpoints(face_intervals[faces].ravel(),
                                         parameter_tolerance)
        aperture_length, num_intervals = 0.0, 0
        for ta, tb in zip(breakpoints[:-1], breakpoints[1:]):
            if tb-ta <= parameter_tolerance:
                continue
            midpoint_t = 0.5*(ta+tb)
            candidates = faces[(midpoint_t >= face_intervals[faces, 0]
                                - parameter_tolerance)
                               & (midpoint_t <= face_intervals[faces, 1]
                                  + parameter_tolerance)]
            if candidates.size == 0:
                continue
            face = candidates.min()
            midpoint = start_xy+midpoint_t*direction
            interval_vector = (tb-ta)*direction
            for local in range(3):
                active = mesh.face_active_ids[face, local]
                if active == 0:
                    continue
                opposite_xy = xy_all[mesh.FP[face, opposite_local[local]]-1]
                magnetic = (mesh.face_active_signs[face, local]
                            * (midpoint-opposite_xy)/(2*mesh.face_areas[face]))
                electric = (-magnetic[1], magnetic[0])
                Q[active-1, branch_id] += (electric[0]*interval_vector[0]
                                           + electric[1]*interval_vector[1])
            aperture_length += np.linalg.norm(interval_vector)
            num_intervals += 1
        functional_norm = float(np.linalg.norm(Q[:, branch_id]))
        if require_support and functional_norm == 0:
            raise ValueError(f'ZeroFunctional: branch {branch.name} crosses '
                             'the aperture but its voltage functional is '
                             'zero.')
        metadata.append(BranchFunctionalInfo(
            branch.name, segment_length, aperture_length, faces.size,
            num_intervals, functional_norm))
    return -Q, metadata


def _clip_segment_to_triangle(start_xy, direction, triangle, tolerance):
    lower, upper = 0.0, 1.0
    for edge_id in range(3):
        a = triangle[edge_id]
        b = triangle[(edge_id+1) % 3]
        edge = b-a
        alpha = _cross2(edge, start_xy-a)
        beta = _cross2(edge, direction)
        cross_tolerance = tolerance*max(np.linalg.norm(edge),
                                        np.linalg.norm(direction),
                                        np.finfo(float).tiny)
        if abs(beta) <= cross_tolerance:
            if alpha < -cross_tolerance:
                return lower, upper, False
            continue
        boundary = -alpha/beta
        if beta > 0:
            lower = max(lower, boundary)
        else:
            upper = min(upper, boundary)
        if lower > upper:
            return lower, upper, False
    lower = max(0.0, min(1.0, lower))
    upper = max(0.0, min(1.0, upper))
    return lower, upper, upper >= lower


def _merge_breakpoints(values, tolerance):
    values = np.sort(np.clip(values, 0, 1))
    merged = [values[0]]
    for value in values[1:]:
        if value-merged[-1] > tolerance:
            merged.append(value)
        else:
            merged[-1] = 0.5*(merged[-1]+value)
    return np.array(merged)


def _cross2(a, b):
    return a[0]*b[1]-a[1]*b[0]


def port_voltage_functional(mesh, rectangle, bridge_width=None):
    """q (one entry per active aperture RWG) of a rectangular port
    [xmin, xmax, ymin, ymax]: q^T c is minus the integral of E_y = M_x
    over the rectangle divided by bridge_width (default the rectangle
    width), i.e. the x-averaged voltage of the side y = ymax (end, '+')
    with respect to the side y = ymin (start). Triangles clipped with
    shapely (port of build_aperture_voltage_functional, with the opposite
    sign: package convention, end = '+')."""
    rect = np.asarray(rectangle, dtype=np.float64).ravel()
    if not (rect.size == 4 and rect[1] > rect[0] and rect[3] > rect[2]):
        raise ValueError('InvalidRectangle: rectangle must be '
                         '[xmin, xmax, ymin, ymax].')
    if bridge_width is None:
        bridge_width = rect[1]-rect[0]
    if not (np.isfinite(bridge_width) and bridge_width > 0):
        raise ValueError('InvalidWidth: bridge_width must be a finite '
                         'positive scalar.')
    port = Polygon([(rect[0], rect[2]), (rect[1], rect[2]),
                    (rect[1], rect[3]), (rect[0], rect[3])])
    xy_all = mesh.P[:, :2]
    corners = xy_all[mesh.FP-1]
    q = np.zeros(mesh.num_active_edges)
    for half in range(2):
        present = mesh.support_faces[:, half] > 0
        faces = mesh.support_faces[:, half]-1
        xy = corners[faces]
        near = present & ~((xy[:, :, 0].max(axis=1) <= rect[0])
                           | (xy[:, :, 0].min(axis=1) >= rect[1])
                           | (xy[:, :, 1].max(axis=1) <= rect[2])
                           | (xy[:, :, 1].min(axis=1) >= rect[3]))
        for active in np.flatnonzero(near):
            clipped = shapely.intersection(Polygon(xy[active]), port)
            area = clipped.area
            if area <= 0:
                continue
            first_moment_x = area*clipped.centroid.x
            opposite = xy_all[mesh.support_opposite[active, half]-1]
            twice_area = 2*mesh.face_areas[faces[active]]
            integral_mx = (mesh.support_signs[active, half]
                           * (first_moment_x-area*opposite[0])/twice_area)
            q[active] += integral_mx/bridge_width
    return -q


@dataclass(frozen=True)
class PortPatchInfo:
    rectangle: np.ndarray
    corner_nodes: np.ndarray       # one-based, (xmin, ymin) first, ccw
    corner_errors: np.ndarray
    face_ids: np.ndarray           # one-based
    requested_area: float
    actual_area: float
    area_tolerance: float
    side_counts: np.ndarray        # face incidences of [bottom right top left]


def validate_port_patch(mesh, rectangle, tolerance=0.5e-9):
    """Check that two faces fill the port rectangle exactly, its bottom and
    top sides are boundary edges and its left and right sides are shared
    with the aperture (port of validate_rectangular_aperture_port_patch)."""
    P, FP = mesh.P, mesh.FP
    rect = np.asarray(rectangle, dtype=np.float64).ravel()
    if not (rect.size == 4 and np.all(np.isfinite(rect))
            and rect[1] > rect[0] and rect[3] > rect[2]):
        raise ValueError('InvalidRectangle: rectangle must be '
                         '[xmin, xmax, ymin, ymax].')
    if not (np.isfinite(tolerance) and tolerance > 0):
        raise ValueError('InvalidTolerance: tolerance must be a finite '
                         'positive scalar.')
    target = np.array([[rect[0], rect[2]], [rect[1], rect[2]],
                       [rect[1], rect[3]], [rect[0], rect[3]]])
    corner_nodes = np.zeros(4, dtype=np.int64)
    corner_errors = np.zeros(4)
    for corner in range(4):
        distances = np.linalg.norm(P[:, :2]-target[corner], axis=1)
        corner_nodes[corner] = np.argmin(distances)+1
        corner_errors[corner] = distances[corner_nodes[corner]-1]
    if np.any(corner_errors > tolerance) or np.unique(corner_nodes).size != 4:
        raise ValueError('MissingCorners: the mesh must contain four '
                         'distinct nodes at the rectangle corners.')
    shape = Polygon(target)
    requested_area = shape.area
    perimeter = 2*((rect[1]-rect[0])+(rect[3]-rect[2]))
    area_tolerance = max(1e-5*requested_area, tolerance*perimeter)
    corners = P[FP-1][:, :, :2]
    candidate = ((corners[:, :, 0].max(axis=1) > rect[0]-tolerance)
                 & (corners[:, :, 0].min(axis=1) < rect[1]+tolerance)
                 & (corners[:, :, 1].max(axis=1) > rect[2]-tolerance)
                 & (corners[:, :, 1].min(axis=1) < rect[3]+tolerance))
    face_ids, actual_area = [], 0.0
    for face in np.flatnonzero(candidate):
        triangle = Polygon(corners[face])
        overlap = shapely.intersection(triangle, shape).area
        if overlap <= area_tolerance:
            continue
        triangle_area = triangle.area
        if abs(overlap-triangle_area) > max(area_tolerance,
                                            1e-10*triangle_area):
            raise ValueError('NonconformingFace: a face crosses the port '
                             'rectangle boundary.')
        face_ids.append(face+1)
        actual_area += triangle_area
    face_ids = np.array(face_ids, dtype=np.int64)
    if (face_ids.size != 2 or abs(actual_area-requested_area) > area_tolerance
            or not np.array_equal(np.unique(FP[face_ids-1]),
                                  np.sort(corner_nodes))):
        raise ValueError('InvalidPatch: the port rectangle must consist of '
                         'exactly two faces using only its four corner '
                         'nodes.')
    # Face incidences of the four sides, from the topology.
    edge_ids = {tuple(sorted(pair)): k for k, pair in
                enumerate(mesh.G2[0:2].T.tolist())}
    counts = np.bincount(np.abs(mesh.C).ravel()-1, minlength=mesh.num_edges)
    side_counts = np.zeros(4, dtype=np.int64)
    for side, (a, b) in enumerate([(0, 1), (1, 2), (2, 3), (3, 0)]):
        key = tuple(sorted((int(corner_nodes[a]), int(corner_nodes[b]))))
        if key in edge_ids:
            side_counts[side] = counts[edge_ids[key]]
    if not np.array_equal(side_counts, [1, 2, 1, 2]):
        raise ValueError('InvalidSideTopology: expected face incidences '
                         '[bottom right top left] = [1 2 1 2], got '
                         f'{side_counts.tolist()}.')
    return PortPatchInfo(rectangle=rect, corner_nodes=corner_nodes,
                         corner_errors=corner_errors, face_ids=face_ids,
                         requested_area=requested_area,
                         actual_area=actual_area,
                         area_tolerance=area_tolerance,
                         side_counts=side_counts)
