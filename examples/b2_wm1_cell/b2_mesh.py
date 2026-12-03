"""Geometry and meshes of the B2 tutorial (b2_wm1_cell.ipynb).

b2_geometry.json describes the case in metres: the shielded box, the
layer stack, the slot polygons of the ground plane, the lumped branches
and the regions meshed finely (refine_boxes).

meshes(geometry, s) triangulates the slots and the metal together, so the
two meshes share every node of the metal edges. The mesh is anisotropic:
each slot polygon and the metal are offset inwards by layer distances in a
geometric progression,

    d_k = h0 (r^k - 1)/(r - 1),  k = 1, 2, ...  (d_k < dmax),

and the outlines and offset rings, resampled at a spacing along the
edges, become constrained segments of a Delaunay triangulation (Triangle,
through meshpy) without a quality constraint. The triangles between two
rings are thin strips, graded towards the metal edges where the currents
and fields are singular. Inside the refine_boxes (qubit cross and claw)
the layers are fine; outside them they are coarse. The interior of the
metal, farther than dmax from its edges, gets a square lattice of points.

The mesh family s scales the fine layers (s = 1 is the mesh of the paper
benchmark; lengths in um):

    slots  h0 0.5/s, ratio 1 + 1.2/s, spacing along 20;
           coarse h0 1.5, ratio 3, spacing along 40
    metal  h0 0.5/s, ratio 1 + 1.2/s; coarse h0 1.5, ratio 3;
           layers up to 20 from the edges, interior lattice 60
"""

import json
from pathlib import Path

import meshpy.triangle
import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry import box as shapely_box
from shapely.ops import unary_union

GEOMETRY = Path(__file__).resolve().parent/'b2_geometry.json'
UM = 1e-6       # the mesh parameters are given in um


def geometry(path=GEOMETRY):
    """The B2 geometry (dict, lengths in m)."""
    return json.loads(Path(path).read_text())


def meshes(geometry, s=1.0):
    """((P, F_slot), (P, F_metal)) of the mesh family s.

    P: nodes (n x 3, m) on the metal plane z = geometry['stack']
    ['below_metal']; F: triangles (one-based node ids). Each mesh keeps
    only its own nodes; the two share the nodes of the metal edges.
    """
    # h0 and ratio with 6 significant digits, and every length converted
    # from um as h * UM: the same floating-point values as the paper runs,
    # so that s = 1 gives the paper mesh exactly.
    h0, ratio = float(f'{0.5/s:g}'), float(f'{1+1.2/s:g}')
    P, F_slot, F_metal = build(
        geometry, z=geometry['stack']['below_metal'],
        h0=h0*UM, ratio=ratio, h_along=20.0*UM,
        coarse=(1.5*UM, 3.0, 40.0*UM), dmax=20.0*UM,
        metal=dict(h0=h0*UM, ratio=ratio, coarse=(1.5*UM, 3.0),
                   dmax=20.0*UM, interior=60.0*UM))
    return compact(P, F_slot), compact(P, F_metal)


def layer_distances(h0, ratio, dmax):
    """Offset distances h0 (r^k - 1)/(r - 1) below dmax, k = 1, 2, ..."""
    d, k = [], 1
    while True:
        x = h0*(ratio**k-1)/(ratio-1)
        if x >= dmax:
            return d
        d.append(x)
        k += 1


def rings_of(geom):
    """Exterior and interior rings of a (multi)polygon."""
    polys = (list(geom.geoms) if isinstance(geom, MultiPolygon)
             else [geom] if not geom.is_empty else [])
    for p in polys:
        if p.geom_type != 'Polygon':
            continue
        yield p.exterior
        yield from p.interiors


def build(geometry, h0, ratio, h_along, coarse, dmax, metal, z=0.0,
          tol=0.1e-6, min_area=1e-14):
    """Triangulate the whole plane of the box: slots and metal.

    h0, ratio, h_along: fine layers of the slots and spacing along the
    edges inside the refine_boxes; coarse = (h0, ratio, h_along) outside
    them; dmax: deepest layer. metal: dict(h0, ratio, coarse=(h0, ratio),
    dmax, interior) of the metal layers (same spacing along the edges as
    the slots) and the spacing of its interior lattice. tol: tolerance of
    the polygon simplification (arcs of the layout). All lengths in m.

    Returns P (n x 3) and the one-based triangles of the slots and of the
    metal, F_slot and F_metal, on the same nodes.
    """
    h0c, ratio_c, h_along_c = coarse
    boxes = geometry.get('refine_boxes', [])
    region = (unary_union([shapely_box(b[0], b[2], b[1], b[3])
                           for b in boxes]) if boxes else None)
    vertices, segments = [], []
    index = {}

    def vid(x, y):
        # One vertex per point (keys rounded to 0.1 nm).
        k = (round(x*1e10), round(y*1e10))
        if k not in index:
            index[k] = len(vertices)
            vertices.append((x, y))
        return index[k]

    def spacing(p):
        return (h_along if region is not None
                and region.distance(Point(*p)) < 1e-12 else h_along_c)

    def add_line(xy, closed):
        # Resample a polyline at the spacing of its region and add its
        # pieces as constrained segments.
        xy = np.asarray(xy)
        pts = []
        for j in range(len(xy) if closed else len(xy)-1):
            a, b = xy[j], xy[(j+1) % len(xy)]
            h = min(spacing(a), spacing(b))
            n = max(1, int(np.ceil(np.linalg.norm(b-a)/h)))
            pts.append(a+np.outer(np.arange(n)/n, b-a))
        if not closed:
            pts.append(xy[-1:])
        ids = [vid(x, y) for x, y in np.vstack(pts)]
        ids = [i for j, i in enumerate(ids) if j == 0 or i != ids[j-1]]
        if closed and ids[0] == ids[-1]:
            ids = ids[:-1]
        m = len(ids) if closed else len(ids)-1
        segments.extend((ids[j], ids[(j+1) % len(ids)]) for j in range(m))

    def add_ring(ring, family):
        # family: 'outline' (whole ring), 'fine' (the parts inside the
        # refine_boxes), 'coarse' (the parts outside them). Fine and coarse
        # rings a few nm apart would make slivers.
        if family == 'outline' or region is None:
            add_line(np.asarray(ring.coords)[:-1], True)
            return
        line = LineString(ring.coords)
        part = (line.intersection(region) if family == 'fine'
                else line.difference(region))
        for q in (list(part.geoms) if hasattr(part, 'geoms') else [part]):
            if q.geom_type == 'LineString' and q.length > 0:
                add_line(np.asarray(q.coords), False)

    def add_layers(poly, layers):
        for d, family in layers:
            inner = poly.buffer(-d, join_style='mitre', mitre_limit=3.0)
            inner = inner.simplify(tol, preserve_topology=True)
            for r in rings_of(inner):
                if Polygon(r).area > min_area:
                    add_ring(r, family)

    # Slots: outline and offset rings.
    fine = layer_distances(h0, ratio, dmax) if region is not None else []
    layers = sorted([(d, 'coarse') for d in layer_distances(h0c, ratio_c,
                                                            dmax)]
                    + [(d, 'fine') for d in fine])
    for rings in geometry['slots']:
        poly = Polygon(rings[0], rings[1:]).buffer(0).simplify(
            tol, preserve_topology=True)
        for r in rings_of(poly):
            add_ring(r, 'outline')
        add_layers(poly, layers)

    # Metal: the box minus the slots, its offset rings and interior lattice.
    slots_union = unary_union([Polygon(r[0], r[1:]).buffer(0).simplify(
        tol, preserve_topology=True) for r in geometry['slots']])
    X, Y = geometry['box']
    metal_poly = shapely_box(0, 0, X, Y).difference(slots_union)
    hm0c, rmc = metal['coarse']
    dmax_m = metal['dmax']
    add_layers(metal_poly, sorted(
        [(d, 'coarse') for d in layer_distances(hm0c, rmc, dmax_m)]
        + ([(d, 'fine') for d in layer_distances(metal['h0'],
                                                 metal['ratio'], dmax_m)]
           if region is not None else [])))
    h_int = metal['interior']
    gx, gy = np.meshgrid(np.arange(h_int/2, X, h_int),
                         np.arange(h_int/2, Y, h_int))
    gx, gy = gx.ravel(), gy.ravel()
    inside = shapely.contains_xy(metal_poly.buffer(-(dmax_m+h_int/2)),
                                 gx, gy)
    for x, y in zip(gx[inside], gy[inside]):
        vid(x, y)

    # Merge vertices closer than 1e-11 m: rounded keys can keep two copies
    # of one point, which would make a degenerate triangle.
    V = np.array(vertices)
    pairs = np.array(sorted(cKDTree(V).query_pairs(1e-11)), dtype=int)
    if len(pairs):
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                           shape=(len(V), len(V)))
        _, label = connected_components(graph, directed=False)
        first = {}
        for i, lab in enumerate(label):
            first.setdefault(lab, i)
        remap = np.array([first[lab] for lab in label])
        S = remap[np.array(segments)]
        S = S[S[:, 0] != S[:, 1]]
        keep = np.unique(remap)
        position = np.full(len(V), -1)
        position[keep] = np.arange(len(keep))
        vertices = V[keep]
        segments = np.unique(np.sort(position[S], axis=1), axis=0)
    # Snap to a 0.1 nm grid: points on one horizontal or vertical line get
    # bitwise equal coordinates, so the exact predicates of Triangle see
    # them collinear.
    vertices = np.round(np.asarray(vertices)/1e-10)*1e-10

    # Constrained Delaunay triangulation, no quality constraint.
    info = meshpy.triangle.MeshInfo()
    info.set_points(vertices)
    info.set_facets(np.asarray(segments))
    mesh = meshpy.triangle.build(info, quality_meshing=False)
    xy = np.array(mesh.points)
    F = np.array(mesh.elements)
    P = np.column_stack([xy, np.full(len(xy), z)])
    c = P[F, :2].mean(axis=1)
    in_slot = shapely.contains_xy(slots_union, c[:, 0], c[:, 1])
    return P, F[in_slot]+1, F[~in_slot]+1


def compact(P, F):
    """Keep only the nodes used by F (one-based), renumbered in order."""
    used = np.unique(F)
    position = np.zeros(len(P)+1, int)
    position[used] = np.arange(1, len(used)+1)
    return P[used-1], position[F]
