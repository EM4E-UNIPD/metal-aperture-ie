"""Geometry and meshes of the B1 tutorial (b1_two_pads.ipynb).

B1 is a two-pad structure: two floating metal pads in a 1 x 1 x 1 mm
shielded box, joined by a narrow bridge cut by a small gap, where the
port is. geometry() builds the case in code (lengths in m): the box, the
layer stack, the slot (the whole plane minus the pads), the feed branch
across the gap and the region meshed finely.

meshes(geometry, s) triangulates the slot and the pads together, so the two
meshes share every node of the pad edges. The mesh is anisotropic: the
slot and the pads are offset inwards by layer distances in a geometric
progression,

    d_k = h0 (r^k - 1)/(r - 1),  k = 1, 2, ...  (d_k < dmax),

and the outlines and offset rings, resampled at a spacing along the
edges, become constrained segments of a Delaunay triangulation (Triangle,
through meshpy) without a quality constraint. The triangles between two
rings are thin strips, graded towards the pad edges where the currents
and fields are singular. Inside the refine box (around the pads) the
layers are fine; outside it they are coarse. Away from the edges the pads
get a square lattice of points, and the wide slot a lattice graded with
the distance from the pads. Near the corners of the metal (pad and bridge
corners) the spacing along the edges is finer: the edges are resampled
more densely inside a box around each corner.

The mesh family s scales the fine layers (lengths in um):

    slot   h0 0.5/s, ratio 1 + 1.2/s, spacing along 20;
           coarse h0 1.5, ratio 3, spacing along 40;
           interior lattice: spacing 0.5 d between 1 and 40
    pads   h0 0.5/s, ratio 1 + 1.2/s; coarse h0 1.5, ratio 3;
           layers up to 20 from the edges, interior lattice 30/s
    both   spacing along 5/s in boxes of +-20 around every metal corner
"""

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import meshpy.triangle
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry import box as shapely_box
from shapely.ops import unary_union

UM = 1e-6       # the mesh parameters are given in um


def geometry():
    """The B1 case (dict, lengths in m)."""
    X = Y = 1e-3                     # box side walls
    pad_width, pad_height, pad_gap = 200e-6, 150e-6, 40e-6
    bridge_width, port_gap = 4e-6, 2e-6
    x0, y0 = X/2, Y/2
    xl, xr = x0-pad_width/2, x0+pad_width/2
    xbl, xbr = x0-bridge_width/2, x0+bridge_width/2
    ybt, ytb = y0-pad_gap/2, y0+pad_gap/2
    ypb, ypt = y0-port_gap/2, y0+port_gap/2
    # Each pad with its half of the bridge, counterclockwise.
    lower = [[xl, ybt-pad_height], [xr, ybt-pad_height], [xr, ybt],
             [xbr, ybt], [xbr, ypb], [xbl, ypb], [xbl, ybt], [xl, ybt]]
    upper = [[xl, ytb], [xbl, ytb], [xbl, ypt], [xbr, ypt], [xbr, ytb],
             [xr, ytb], [xr, ytb+pad_height], [xl, ytb+pad_height]]
    slot = shapely_box(0, 0, X, Y).difference(
        unary_union([Polygon(lower), Polygon(upper)]))
    inset, margin = 0.5e-6, 20e-6
    return dict(
        box=[X, Y],
        stack=dict(substrate_eps_r=11.45, substrate_thickness=0.5e-3,
                   below_metal=0.5e-3, vacuum_above=0.5e-3),
        pads=[lower, upper],
        slots=[[list(map(list, slot.exterior.coords))]
               + [list(map(list, r.coords)) for r in slot.interiors]],
        # The feed crosses the gap; its terminals lie 0.5 um inside the
        # two bridge ends.
        branches={'feed': [[x0, ypb-inset], [x0, ypt+inset]]},
        refine_boxes=[[xl-margin, xr+margin, ybt-pad_height-margin,
                       ytb+pad_height+margin]])


def meshes(geometry, s=1.0):
    """((P, F_slot), (P, F_pads)) of the mesh family s.

    P: nodes (n x 3, m) on the metal plane z = geometry['stack']
    ['below_metal']; F: triangles (one-based node ids). Each mesh keeps
    only its own nodes; the two share the nodes of the pad edges.
    """
    h0, ratio = float(f'{0.5/s:g}'), float(f'{1+1.2/s:g}')
    interior = float(f'{30.0/s:g}')
    P, F_slot, F_metal = build(
        geometry, z=geometry['stack']['below_metal'],
        h0=h0*UM, ratio=ratio, h_along=20.0*UM,
        coarse=(1.5*UM, 3.0, 40.0*UM), dmax=20.0*UM,
        metal=dict(h0=h0*UM, ratio=ratio, coarse=(1.5*UM, 3.0),
                   dmax=20.0*UM, interior=interior*UM),
        slot_interior=(1.0*UM, 0.5, 40.0*UM),
        along_boxes=corner_boxes(geometry, 20.0*UM, 5.0/s*UM))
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
          tol=0.1e-6, min_area=1e-14, slot_interior=None, along_boxes=None):
    """Triangulate the whole plane of the box: slots and metal.

    h0, ratio, h_along: fine layers of the slots and spacing along the
    edges inside the refine_boxes; coarse = (h0, ratio, h_along) outside
    them; dmax: deepest layer. metal: dict(h0, ratio, coarse=(h0, ratio),
    dmax, interior) of the metal layers (same spacing along the edges as
    the slots) and the spacing of its interior lattice. tol: tolerance of
    the polygon simplification. slot_interior: (h_min, grade, h_max) of
    the graded lattice inside wide slots, or None. along_boxes:
    [(x0, x1, y0, y1, h), ...], a finer spacing h along every outline and
    offset ring inside each box (corner_boxes), or None. All lengths in m.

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

    along_boxes = [tuple(b) for b in (along_boxes or [])]

    def spacing(p):
        return (h_along if region is not None
                and region.distance(Point(*p)) < 1e-12 else h_along_c)

    def box_spacing(p, h):
        # The spacing of a piece: that of its region, or finer inside an
        # along box (the midpoint of the piece decides).
        for x0, x1, y0, y1, hb in along_boxes:
            if x0 < p[0] < x1 and y0 < p[1] < y1:
                h = min(h, hb)
        return h

    def cuts(a, b):
        # Parameters in (0, 1) where the segment a-b crosses the sides of
        # the along boxes.
        ts = []
        d = b-a
        for x0, x1, y0, y1, _ in along_boxes:
            for k, lo, hi, c in ((0, y0, y1, x0), (0, y0, y1, x1),
                                 (1, x0, x1, y0), (1, x0, x1, y1)):
                if abs(d[k]) < 1e-15:
                    continue
                t = (c-a[k])/d[k]
                q = a[1-k]+t*d[1-k]
                if 1e-9 < t < 1-1e-9 and lo-1e-12 <= q <= hi+1e-12:
                    ts.append(t)
        return sorted(ts)

    def add_line(xy, closed):
        # Resample a polyline, split at the sides of the along boxes, at
        # the spacing of each piece, and add the pieces as constrained
        # segments.
        xy = np.asarray(xy)
        pts = []
        for j in range(len(xy) if closed else len(xy)-1):
            a0, b0 = xy[j], xy[(j+1) % len(xy)]
            ts = [0.0]+cuts(a0, b0)+[1.0]
            for ta, tb in zip(ts[:-1], ts[1:]):
                if tb-ta < 1e-12:
                    continue
                a, b = a0+ta*(b0-a0), a0+tb*(b0-a0)
                h = box_spacing(0.5*(a+b), min(spacing(a0), spacing(b0)))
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

    # Wide slots: a lattice of points farther than dmax from the edges,
    # graded with the distance d from the metal: spacing
    # min(h_max, max(h_min, grade d)), in levels h_min 2^k.
    if slot_interior is not None:
        h_min, grade, h_max = slot_interior
        union = unary_union([Polygon(r[0], r[1:]).buffer(0).simplify(
            tol, preserve_topology=True) for r in geometry['slots']])
        X, Y = geometry['box']
        metal_edges = shapely_box(0, 0, X, Y).difference(union).boundary
        k = 0
        while h_min*2**k <= h_max*(1+1e-9):
            h = h_min*2**k
            gx, gy = np.meshgrid(np.arange(h/2, X, h), np.arange(h/2, Y, h))
            gx, gy = gx.ravel(), gy.ravel()
            keep = shapely.contains_xy(union.buffer(-(dmax+h/2)), gx, gy)
            gx, gy = gx[keep], gy[keep]
            d = shapely.distance(shapely.points(gx, gy), metal_edges)
            hd = np.clip(grade*d, h_min, h_max)
            last = h_min*2**(k+1) > h_max*(1+1e-9)
            sel = (hd >= h*(1-1e-9)) & ((hd < 2*h) | last)
            for x, y in zip(gx[sel], gy[sel]):
                vid(x, y)
            k += 1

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


def corner_boxes(geometry, half, h, min_turn=20.0, tol=0.1e-6):
    """Along boxes of side 2 half and spacing h (m) around every corner of
    the metal: the vertices where the slot outline turns by more than
    min_turn degrees, except those on the walls of the box (no metal edge
    there)."""
    X, Y = geometry['box']
    union = unary_union([Polygon(r[0], r[1:]).buffer(0).simplify(
        tol, preserve_topology=True) for r in geometry['slots']])
    out = []
    for ring in rings_of(union):
        xy = np.asarray(ring.coords)[:-1]
        a = xy-np.roll(xy, 1, axis=0)
        b = np.roll(xy, -1, axis=0)-xy
        turn = np.degrees(np.abs(np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0],
                                            (a*b).sum(1))))
        for (x, y), t in zip(xy, turn):
            on_wall = min(x, y, X-x, Y-y) < 1e-9
            if t > min_turn and not on_wall:
                out.append((x-half, x+half, y-half, y+half, h))
    return out


def compact(P, F):
    """Keep only the nodes used by F (one-based), renumbered in order."""
    used = np.unique(F)
    position = np.zeros(len(P)+1, int)
    position[used] = np.arange(1, len(used)+1)
    return P[used-1], position[F]
