"""Side-wall images of the static completion (Ewald summation) and the
frequency combination of the static terms.

The static (high-kt) operator of the shielded cavity is the direct 1/R
interaction (static_direct) plus the images of every source in the four
PEC side walls. In the 2a-by-2b periodic cell the images form a lattice
with reflection parities (sx, sy); their sum is split with the Ewald
method: real space, erfc(alpha R)/R for every other image minus
erf(alpha R)/R for the direct term, on the 7-point samples of the faces
(Fortran kernel); reciprocal space, the smooth remainder as low-rank Gram
matrices over cavity modes with weights erfc(g/(2 alpha))/g.

Parities (image kernels used by charges / x / y current components):

* 'electric' (metal, electric current and charge): DD / ND / DN;
* 'magnetic' (aperture, magnetic current and charge): NN / DN / ND. The
  Fortran kernel gives DD, ND, DN; NN = DN + ND - DD + 2 (DD_ - ND_), with
  DD_, ND_ restricted to the (-, -) images (second kernel call).

Units: the image kernels lack 1/(4 pi eps0) (charges) and mu0/4pi = 1e-7
(currents). combine_static adds them to the direct kernels, once:
S = sym(D) + sym(I)/(4 pi eps0), L = sym(L_direct) + 1e-7 sym(V); at one
frequency, Z += s/(j omega) S + j omega L with s = 2 eps0/(eps- + eps+)
(add_static, static_factors).

Ports of co-lib-IEoperators/src/Ztri_shielded_layered (via the original
Python code): prepare_Ztri_static_quadrature, prepare_rectangular_static_
ewald_data, evaluate_rectangular_static_ewald_real_block(_nn),
assemble_Ztri_rectangular_static_images_blocked (arithmetic of the image
kernels), wall_contact.near_wall_image_corrections, sweep_kernels.
symmetric_part / add_static_combination.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.special import erfc, erfcinv

from . import kernels
from .constants import EPS0
from .static_direct import MU0_OVER_4PI
from .static_direct import _Halves, _basis_halves

__all__ = ['StaticQuadrature', 'EwaldData', 'StaticImages', 'StaticCombined',
           'prepare_static_quadrature', 'prepare_ewald_data',
           'prepare_static_images', 'combine_static', 'static_factors',
           'add_static']

PARITIES = ('electric', 'magnetic')
ALPHA_MULTIPLIER = 4.0          # alpha = 4/min(a, b)
POINT_BLOCK = 448               # target points per real-space block
MODE_BLOCK = 64
COLUMN_BLOCK = 256
TILE = 1024                     # symmetric_part tiles
ROW_BLOCK = 256                 # add_static rows


# --- 7-point samples ------------------------------------------------------

@dataclass(frozen=True)
class StaticQuadrature:
    """7-point samples: points (Npoint-by-3, 7 consecutive per face),
    physical weights, S (face charge -> weighted samples), Fx, Fy (weighted
    RWG components, orientation sigma), Q = S B (charge samples of the
    incidence columns B = [C_a, extra])."""
    points: np.ndarray
    weights: np.ndarray
    S: sp.csc_matrix
    Fx: sp.csc_matrix
    Fy: sp.csc_matrix
    Q: sp.csc_matrix
    num_points: int


def _triangle_rule_7():
    v1 = 1/3
    v2 = (6-np.sqrt(15))/21
    v3 = (9+2*np.sqrt(15))/21
    v4 = (6+np.sqrt(15))/21
    v5 = (9-2*np.sqrt(15))/21
    eta = np.array([v1, v2, v2, v3, v4, v4, v5])
    csi = np.array([v1, v2, v3, v2, v4, v5, v4])
    barycentric = np.column_stack([1-eta-csi, eta, csi])
    wa = 9/40
    wb = (155-np.sqrt(15))/1200
    wc = (155+np.sqrt(15))/1200
    return barycentric, np.array([wa, wb, wb, wb, wc, wc, wc])


def prepare_static_quadrature(mesh, incidence):
    """Samples of the faces, charges and RWG currents (port of
    prepare_Ztri_static_quadrature, 7-point rule on every face)."""
    barycentric, reference_weights = _triangle_rule_7()
    num_q = barycentric.shape[0]
    num_faces = mesh.num_faces
    vertices = mesh.P[mesh.FP-1]
    num_points = num_q*num_faces
    points = np.einsum('qk,fkd->fqd', barycentric, vertices).reshape(-1, 3)
    weights = (reference_weights[None, :]*mesh.face_areas[:, None]).ravel()
    face_ids = np.repeat(np.arange(num_faces), num_q)
    S = sp.csc_matrix((weights/mesh.face_areas[face_ids],
                       (np.arange(num_points), face_ids)),
                      shape=(num_points, num_faces))
    present = mesh.support_faces > 0
    active, _ = np.nonzero(present)
    faces = mesh.support_faces[present]-1
    sigma = mesh.support_signs[present]
    opposite = mesh.support_opposite[present]-1
    rows = num_q*faces[:, None]+np.arange(num_q)[None, :]
    basis = (sigma[:, None, None]*(points[rows]-mesh.P[opposite][:, None, :])
             / (2*mesh.face_areas[faces])[:, None, None])
    columns = np.repeat(active, num_q)
    shape = (num_points, mesh.num_active_edges)
    Fx = sp.csc_matrix(((weights[rows]*basis[..., 0]).ravel(),
                        (rows.ravel(), columns)), shape=shape)
    Fy = sp.csc_matrix(((weights[rows]*basis[..., 1]).ravel(),
                        (rows.ravel(), columns)), shape=shape)
    Q = (S @ incidence).tocsc()
    return StaticQuadrature(points=points, weights=weights, S=S, Fx=Fx,
                            Fy=Fy, Q=Q, num_points=num_points)


# --- Ewald data -----------------------------------------------------------

@dataclass(frozen=True)
class EwaldModes:
    n: np.ndarray
    m: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    coefficient: np.ndarray


@dataclass(frozen=True)
class EwaldData:
    tolerance: float
    alpha: float
    real_shells: int
    reciprocal_x: int
    reciprocal_y: int
    images: dict                 # p, q, sx, sy, minimum_distance
    dd_modes: EwaldModes
    nd_modes: EwaldModes
    dn_modes: EwaldModes
    nn_modes: EwaldModes


def _make_modes(n_values, m_values, a, b, alpha, factor):
    N, M = np.meshgrid(n_values, m_values, indexing='ij')
    n, m = N.ravel(order='F').astype(float), M.ravel(order='F').astype(float)
    gx = n*np.pi/a
    gy = m*np.pi/b
    g = np.hypot(gx, gy)
    coefficient = factor*(2*np.pi/(4*a*b))*erfc(g/(2*alpha))/g
    return EwaldModes(n=n, m=m, gx=gx, gy=gy, coefficient=coefficient)


def _transformed_interval(interval, translation, sign_value):
    values = (translation+sign_value*interval[0],
              translation+sign_value*interval[1])
    return min(values), max(values)


def _interval_gap(first, second):
    return max(second[0]-first[1], first[0]-second[1], 0.0)


def prepare_ewald_data(xy, dim_x, dim_y, tolerance, alpha=None):
    """Retained real-space images (pruned below the tolerance) and the
    reciprocal modes of the four parities (port of
    prepare_rectangular_static_ewald_data, prune_real_images=True)."""
    xy = np.asarray(xy, dtype=float)
    if np.any((xy[:, 0] <= 0) | (xy[:, 0] >= dim_x)
              | (xy[:, 1] <= 0) | (xy[:, 1] >= dim_y)):
        raise ValueError('PointsOutside: every sample must lie strictly '
                         'inside the cavity cross-section.')
    if alpha is None:
        alpha = ALPHA_MULTIPLIER/min(dim_x, dim_y)
    threshold = max(min(tolerance, 0.1), np.finfo(float).tiny)
    radial_extent = erfcinv(threshold)/alpha
    real_shells = max(1, int(np.ceil(0.5*(radial_extent/min(dim_x, dim_y)
                                          + 1))))
    spectral_extent = 2*alpha*erfcinv(threshold)
    reciprocal_x = max(1, int(np.ceil(spectral_extent*dim_x/np.pi)))
    reciprocal_y = max(1, int(np.ceil(spectral_extent*dim_y/np.pi)))

    target_x = (xy[:, 0].min(), xy[:, 0].max())
    target_y = (xy[:, 1].min(), xy[:, 1].max())
    kept = {'p': [], 'q': [], 'sx': [], 'sy': [], 'minimum_distance': []}
    for p in range(-real_shells, real_shells+1):
        for q in range(-real_shells, real_shells+1):
            for sx in (-1, 1):
                for sy in (-1, 1):
                    if p == 0 and q == 0 and sx == 1 and sy == 1:
                        continue
                    source_x = _transformed_interval(target_x, 2*p*dim_x, sx)
                    source_y = _transformed_interval(target_y, 2*q*dim_y, sy)
                    minimum_distance = np.hypot(
                        _interval_gap(target_x, source_x),
                        _interval_gap(target_y, source_y))
                    if erfc(alpha*minimum_distance) < threshold:
                        continue
                    for name, value in (('p', p), ('q', q), ('sx', sx),
                                        ('sy', sy),
                                        ('minimum_distance', minimum_distance)):
                        kept[name].append(value)
    images = {name: np.array(values, dtype=float)
              for name, values in kept.items()}

    dd = _make_modes(np.arange(1, reciprocal_x+1),
                     np.arange(1, reciprocal_y+1), dim_x, dim_y, alpha, 16)
    nd = _make_modes(np.arange(0, reciprocal_x+1),
                     np.arange(1, reciprocal_y+1), dim_x, dim_y, alpha, 16)
    nd.coefficient[nd.n == 0] *= 0.5
    dn = _make_modes(np.arange(1, reciprocal_x+1),
                     np.arange(0, reciprocal_y+1), dim_x, dim_y, alpha, 16)
    dn.coefficient[dn.m == 0] *= 0.5
    with np.errstate(divide='ignore', invalid='ignore'):
        nn = _make_modes(np.arange(0, reciprocal_x+1),
                         np.arange(0, reciprocal_y+1), dim_x, dim_y, alpha,
                         16)
    keep = (nn.n != 0) | (nn.m != 0)
    nn = EwaldModes(n=nn.n[keep], m=nn.m[keep], gx=nn.gx[keep],
                    gy=nn.gy[keep], coefficient=nn.coefficient[keep])
    nn.coefficient[nn.n == 0] *= 0.5
    nn.coefficient[nn.m == 0] *= 0.5
    return EwaldData(tolerance=tolerance, alpha=alpha,
                     real_shells=real_shells, reciprocal_x=reciprocal_x,
                     reciprocal_y=reciprocal_y, images=images, dd_modes=dd,
                     nd_modes=nd, dn_modes=dn, nn_modes=nn)


# --- real space -----------------------------------------------------------

def _real_block(xy, rows, dim_x, dim_y, ewald, num_threads):
    """Kdd, Knd, Kdn (Fortran) for the targets xy[rows] against all points."""
    images = ewald.images
    Kdd, Knd, Kdn, _, seconds = kernels.evaluate_static_ewald_real_block(
        np.asfortranarray(xy.T), rows.start+1, rows.stop-rows.start, dim_x,
        dim_y, ewald.alpha, images['p'], images['q'], images['sx'],
        images['sy'], num_threads)
    return Kdd, Knd, Kdn, seconds


def _on_row_chunks(function, num_rows, num_threads):
    bounds = np.linspace(0, num_rows, max(1, min(num_threads, num_rows))+1,
                         dtype=int)
    chunks = [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    if len(chunks) == 1:
        return [function(chunks[0])]
    with ThreadPoolExecutor(len(chunks)) as pool:
        return list(pool.map(function, chunks))


def _real_block_nn(xy, rows, dim_x, dim_y, ewald, num_threads):
    """Kdd, Knd, Kdn and the Neumann-Neumann kernel Knn (every image with
    weight +1: magnetic charges), from one call of the Fortran kernel (its
    fourth accumulator)."""
    images = ewald.images
    return kernels.evaluate_static_ewald_real_block(
        np.asfortranarray(xy.T), rows.start+1, rows.stop-rows.start, dim_x,
        dim_y, ewald.alpha, images['p'], images['q'], images['sx'],
        images['sy'], num_threads, with_nn=True)


def _project_block(samples_T, kernel, num_threads):
    """kernel @ samples as (samples^T kernel^T)^T, rows of samples^T split
    on the threads."""
    out = np.empty((samples_T.shape[0], kernel.shape[0]))

    def product(chunk):
        out[chunk] = samples_T[chunk] @ kernel.T
    _on_row_chunks(product, samples_T.shape[0], num_threads)
    return out.T


# --- reciprocal space -----------------------------------------------------

def _evaluate_modes(xy, modes, rows, parity):
    x_argument = np.outer(xy[:, 0], modes.gx[rows])
    y_argument = np.outer(xy[:, 1], modes.gy[rows])
    if parity == 'dd':
        return np.sin(x_argument)*np.sin(y_argument)
    if parity == 'nd':
        return np.cos(x_argument)*np.sin(y_argument)
    if parity == 'dn':
        return np.sin(x_argument)*np.cos(y_argument)
    return np.cos(x_argument)*np.cos(y_argument)


def _assemble_modal_gram(samples, xy, modes, parity, num_main=None):
    """sum over modes of coefficient (samples^T phi)(samples^T phi)^T.

    num_main: the first num_main columns (the bases) are accumulated with
    products of the same shape as without the other (extra) columns, the
    blocks involving the extra columns separately."""
    num_columns = samples.shape[1]
    main = num_columns if num_main is None else num_main
    gram = np.zeros((num_columns, num_columns))
    samples_T = sp.csr_matrix(samples[:, :main].T)
    extra_T = (sp.csr_matrix(samples[:, main:].T) if main < num_columns
               else None)
    for first in range(0, modes.coefficient.size, MODE_BLOCK):
        mode_rows = slice(first, min(first+MODE_BLOCK,
                                     modes.coefficient.size))
        phi = _evaluate_modes(xy, modes, mode_rows, parity)
        projection = np.asarray(samples_T @ phi)
        weighted = projection*modes.coefficient[mode_rows]
        for first_column in range(0, main, COLUMN_BLOCK):
            rows = slice(first_column, min(first_column+COLUMN_BLOCK, main))
            gram[rows, :main] += weighted[rows] @ projection.T
        if extra_T is not None:
            extra = np.asarray(extra_T @ phi)
            weighted_extra = extra*modes.coefficient[mode_rows]
            gram[:main, main:] += weighted @ extra.T
            gram[main:, :main] += weighted_extra @ projection.T
            gram[main:, main:] += weighted_extra @ extra.T
    return gram


# --- image kernels --------------------------------------------------------

@dataclass(frozen=True)
class StaticImages:
    """Image kernels: I (charges, over [C_a, extra]) and V (currents, over
    the bases), without 1/(4 pi eps0) and mu0/4pi."""
    I: np.ndarray
    V: np.ndarray
    parity: str
    num_bases: int
    num_extra: int
    ewald: EwaldData
    timings: dict = field(default_factory=dict)


def prepare_static_images(mesh, dim_x, dim_y, parity, num_threads,
                          image_tolerance=1e-8, extra_incidence=None,
                          _alpha=None, _near_wall=None):
    """Side-wall image kernels of a TriMesh in the cavity dim_x x dim_y.

    parity 'electric' (metal) or 'magnetic' (aperture). The images of the
    faces within NEAR_WALL_EXTENT times their size of a wall get the
    near-wall corrections (accurate integrals instead of the 7-by-7 point
    rule; both parities). extra_incidence: charge columns appended after
    the RWG columns (lumped branches). Private options: _alpha,
    Ewald splitting parameter (default 4/min(dim_x, dim_y)); _near_wall,
    selection of the corrections: 'distance' (the package), 'original'
    (electric parity with wall half-RWGs only, extent 1)
    or 'off'; default _NEAR_WALL_DEFAULT.
    """
    near_wall_mode = _NEAR_WALL_DEFAULT if _near_wall is None else _near_wall
    if near_wall_mode not in NEAR_WALL_MODES:
        raise ValueError('InvalidOption: _near_wall must be one of '
                         f'{NEAR_WALL_MODES}.')
    if parity not in PARITIES:
        raise ValueError('InvalidParity: parity must be electric or '
                         'magnetic.')
    num_threads = kernels._check_num_threads(num_threads)
    magnetic = parity == 'magnetic'
    N = mesh.num_active_edges
    incidence = mesh.Matrix_C[:, mesh.active_edges-1]
    num_extra = 0
    if extra_incidence is not None:
        extra_incidence = sp.csc_matrix(extra_incidence)
        num_extra = extra_incidence.shape[1]
        incidence = sp.hstack([incidence, extra_incidence]).tocsc()
    timings = {}
    start = time.perf_counter()
    quadrature = prepare_static_quadrature(mesh, incidence)
    xy = np.ascontiguousarray(quadrature.points[:, 0:2])
    ewald = prepare_ewald_data(xy, dim_x, dim_y, image_tolerance, _alpha)
    K = N+num_extra
    I = np.zeros((K, K))
    V = np.zeros((N, N))
    Q, Fx, Fy = quadrature.Q, quadrature.Fx, quadrature.Fy
    Q_rows, Fx_rows, Fy_rows = Q.tocsr(), Fx.tocsr(), Fy.tocsr()
    QT, FxT, FyT = Q.T.tocsr(), Fx.T.tocsr(), Fy.T.tocsr()
    real_kernel_seconds = 0.0
    for first in range(0, quadrature.num_points, POINT_BLOCK):
        rows = slice(first, min(first+POINT_BLOCK, quadrature.num_points))
        if magnetic:
            # charges -> Knn, x -> Kdn, y -> Knd
            _, Knd_e, Kdn_e, Kcharge, seconds = _real_block_nn(
                xy, rows, dim_x, dim_y, ewald, num_threads)
            Kx, Ky = Kdn_e, Knd_e
        else:
            Kcharge, Kx, Ky, seconds = _real_block(xy, rows, dim_x, dim_y,
                                                   ewald, num_threads)
        real_kernel_seconds += seconds
        block_Q, block_Fx, block_Fy = Q_rows[rows], Fx_rows[rows], \
            Fy_rows[rows]
        counts = block_Q.getnnz(axis=0)
        active = np.flatnonzero(counts[:N] | block_Fx.getnnz(axis=0)
                                | block_Fy.getnnz(axis=0))
        active_extra = N+np.flatnonzero(counts[N:])
        if active.size or active_extra.size:
            KQ = _project_block(QT, Kcharge, num_threads)
            # RWG block with products of the same shape as without extra
            # columns (BLAS results depend on the shapes); extra rows and
            # columns separately.
            if active.size:
                rows_T = block_Q[:, active].T.toarray()
                I[active, :N] += rows_T @ KQ[:, :N]
                if num_extra:
                    I[active, N:] += rows_T @ KQ[:, N:]
            if active_extra.size:
                I[active_extra] += block_Q[:, active_extra].T.toarray() @ KQ
            del KQ
        if active.size:
            KFx = _project_block(FxT, Kx, num_threads)
            update = block_Fx[:, active].T.toarray() @ KFx
            del KFx
            KFy = _project_block(FyT, Ky, num_threads)
            update += block_Fy[:, active].T.toarray() @ KFy
            V[active] += update
            del KFy, update
        del Kcharge, Kx, Ky
    timings['real_kernel_seconds'] = real_kernel_seconds
    timings['real_seconds'] = time.perf_counter()-start
    start = time.perf_counter()
    if magnetic:
        charge, x_part, y_part = (('nn', ewald.nn_modes),
                                  ('dn', ewald.dn_modes),
                                  ('nd', ewald.nd_modes))
    else:
        charge, x_part, y_part = (('dd', ewald.dd_modes),
                                  ('nd', ewald.nd_modes),
                                  ('dn', ewald.dn_modes))
    I += _assemble_modal_gram(Q, xy, charge[1], charge[0], num_main=N)
    V += _assemble_modal_gram(Fx, xy, x_part[1], x_part[0])
    V += _assemble_modal_gram(Fy, xy, y_part[1], y_part[0])
    timings['reciprocal_seconds'] = time.perf_counter()-start
    if near_wall_mode == 'distance':
        corrected, extent = True, NEAR_WALL_EXTENT
    elif near_wall_mode == 'original':
        corrected, extent = mesh.num_wall_edges > 0 and not magnetic, 1.0
    else:
        corrected, extent = False, None
    if corrected:
        start = time.perf_counter()
        for kind, ids, block in near_wall_image_corrections(
                mesh, incidence, quadrature, dim_x, dim_y, num_threads,
                extent=extent, parity=parity):
            target = I if kind == 'charge' else V
            target[np.ix_(ids, ids)] += block
        timings['near_wall_seconds'] = time.perf_counter()-start
    return StaticImages(I=I, V=V, parity=parity, num_bases=N,
                        num_extra=num_extra, ewald=ewald, timings=timings)


# --- near-wall corrections ------------------------------------------------

#: Faces within NEAR_WALL_EXTENT times their longest side of a wall get the
#: near-wall corrections (benchmark B4: beyond about 2 sizes the
#: 7-by-7 image term errs by < 2.4e-8 of the self term).
NEAR_WALL_EXTENT = 2.0
NEAR_WALL_MODES = ('distance', 'original', 'off')
#: Default selection of the corrections.
_NEAR_WALL_DEFAULT = 'distance'
#: Memory of the temporaries of the 7-point sums of the corrections, all
#: threads together [bytes] (_seven_point_sums).
NEAR_WALL_MEMORY = 512*2**20


def reflections(dim_x, dim_y, parity='electric'):
    """Images that can be adjacent to the mesh: four walls, four corners.

    Each entry: (name, map of xy points, charge sign, current sign,
    weights (w_x, w_y) of the current components, walls involved). The
    image current is current sign times the geometric mirror of the
    current; w = current sign times the diagonal of the geometric mirror
    ((-1, 1) for a wall x = const, (1, -1) for y = const, (-1, -1) for a
    corner). Electric parity (PEC walls, electric current): one wall,
    charge -1 and current minus the mirror (w = (1, -1) / (-1, 1)).
    Magnetic parity (magnetic current): one wall,
    charge +1 and current plus the mirror (w = (-1, 1) / (1, -1)). A
    corner, the product of its two walls: charge +1 and current plus the
    double mirror (w = (-1, -1)) for both parities."""
    if parity not in PARITIES:
        raise ValueError('InvalidParity: parity must be electric or '
                         'magnetic.')
    single = -1.0 if parity == 'electric' else 1.0
    walls = {'x0': ('x', 0.0), 'x1': ('x', dim_x), 'y0': ('y', 0.0),
             'y1': ('y', dim_y)}

    def mirror(axis, value):
        if axis == 'x':
            return lambda p: np.column_stack([2*value-p[:, 0], p[:, 1]])
        return lambda p: np.column_stack([p[:, 0], 2*value-p[:, 1]])
    result = []
    for name, (axis, value) in walls.items():
        geometric = (-1.0, 1.0) if axis == 'x' else (1.0, -1.0)
        w = (single*geometric[0], single*geometric[1])
        result.append((name, mirror(axis, value), single, single, w, [name]))
    for wx in ('x0', 'x1'):
        for wy in ('y0', 'y1'):
            fx, fy = mirror(*walls[wx]), mirror(*walls[wy])
            result.append((wx+wy, (lambda p, fx=fx, fy=fy: fy(fx(p))),
                           single*single, single*single, (-1.0, -1.0),
                           [wx, wy]))
    return result


def _all_halves(mesh):
    """Every half of every active basis (wall half-RWGs: their face only),
    the basis of each half and its face (0-based)."""
    pairs = _basis_halves(mesh, np.arange(mesh.num_active_edges))
    keep = (mesh.support_faces > 0).ravel()
    owner = np.repeat(np.arange(mesh.num_active_edges), 2)[keep]
    return (_Halves(triangles=pairs.triangles[keep], signs=pairs.signs[keep]),
            owner, mesh.support_faces.ravel()[keep]-1)


def _seven_point_sums(test_points, source_points, terms, num_threads):
    """Sum over terms of [c] einsum('ip,jq,ijpq->ij', a[i], a[j], 1/R): the
    point-rule 1/R sums between test points (n-by-7-by-2) and source points
    (m-by-7-by-2), R the distance between test point p of i and source
    point q of j, with the samples a (rows of test and source alike) and
    the coefficient c (None: 1) of each term.

    Computed by blocks of rows on num_threads threads, the temporaries of
    all the blocks within NEAR_WALL_MEMORY. Every entry is computed with
    the operations of the whole-array expression
    einsum(..., 1/norm(p_i - p_j)), hence the same result."""
    n, m = test_points.shape[0], source_points.shape[0]
    out = np.empty((n, m))
    if n == 0 or m == 0:
        return out
    workers = max(1, min(num_threads, n))
    # dx, dy, 1/R and dy*dy: four (rows, m, 7, 7) arrays per block.
    row_bytes = 4*8*m*test_points.shape[1]*source_points.shape[1]
    rows = max(1, NEAR_WALL_MEMORY//(workers*row_bytes))
    source_x = source_points[None, :, None, :, 0]
    source_y = source_points[None, :, None, :, 1]

    def block(first):
        r = slice(first, min(first+rows, n))
        dx = test_points[r, None, :, None, 0]-source_x
        dy = test_points[r, None, :, None, 1]-source_y
        inverse = dx*dx
        del dx
        inverse += dy*dy
        del dy
        np.sqrt(inverse, out=inverse)
        np.divide(1.0, inverse, out=inverse)
        total = None
        for coefficient, samples in terms:
            value = np.einsum('ip,jq,ijpq->ij', samples[r], samples, inverse)
            if coefficient is not None:
                value = coefficient*value
            total = value if total is None else total+value
        out[r] = total
    _parallel(block, range(0, n, rows), workers)
    return out


def half_pair_integrals(test, source, num_threads):
    """Matrix of int int f_test . f_source / R (no mu0/4pi), signs
    included, by the Fortran kernel L_tri_num_an (7-point Gauss-Graglia
    outer rule, analytical inner integral): every half is a half-RWG
    (EP[3] = 0) on its own three vertices, the test halves first; the kernel
    puts the outer rule on the half of lower index, hence the block
    [test x source] has the outer rule on the test half."""
    h = test.signs.size
    vertices = np.vstack([test.triangles.reshape(-1, 3),
                          source.triangles.reshape(-1, 3)])
    count = vertices.shape[0]//3
    EP = np.zeros((4, count), dtype=np.int64)
    EP[:3] = np.arange(1, 3*count+1).reshape(count, 3).T
    L = kernels.l_tri_num_an(np.asfortranarray(vertices.T), EP, 0.0,
                             num_threads)
    return (L[:h, h:]/MU0_OVER_4PI)*test.signs[:, None]*source.signs[None, :]


def near_wall_image_corrections(mesh, incidence, quadrature, dim_x, dim_y,
                                num_threads, extent=NEAR_WALL_EXTENT,
                                parity='electric'):
    """Corrections of the image kernels for the images adjacent to the mesh
    (electric and magnetic parity).

    For every image (four walls, four corners) and every pair of faces
    within extent times their size of the walls involved, the 7-point 1/R
    term is replaced by an accurate one: Fortran P_tri_num_an between the
    faces and the mirrored faces for the charges, Fortran L_tri_num_an
    between their halves for the currents (half_pair_integrals),
    with the signs of the parity (reflections). Returns
    (kind, indices, block) with kind 'charge' (incidence columns) or
    'current' (bases), in the units of the image kernels."""
    P, FP = mesh.P, mesh.FP-1
    xy = P[:, :2]
    size = np.max(np.linalg.norm(P[FP[:, [1, 2, 0]]]-P[FP], axis=2), axis=1)
    corners = xy[FP]
    distance = {'x0': corners[:, :, 0].min(axis=1),
                'x1': dim_x-corners[:, :, 0].max(axis=1),
                'y0': corners[:, :, 1].min(axis=1),
                'y1': dim_y-corners[:, :, 1].max(axis=1)}
    near_wall = {name: d <= extent*size for name, d in distance.items()}
    incidence = sp.csr_matrix(incidence)
    halves, owner, half_face = _all_halves(mesh)
    num_points = 7
    points = quadrature.points[:, :2].reshape(mesh.num_faces, num_points, 2)
    weights = (quadrature.weights.reshape(mesh.num_faces, num_points)
               / mesh.face_areas[:, None])
    Fx, Fy = quadrature.Fx.tocsc(), quadrature.Fy.tocsc()
    corrections = []
    for _, mapping, charge_sign, current_sign, (w_x, w_y), involved in \
            reflections(dim_x, dim_y, parity):
        near = np.logical_and.reduce([near_wall[w] for w in involved])
        faces = np.flatnonzero(near)
        if faces.size == 0:
            continue
        nodes = np.unique(FP[faces])
        local = -np.ones(P.shape[0], dtype=np.int64)
        local[nodes] = np.arange(nodes.size)
        mirrored = np.column_stack([mapping(xy[nodes]), P[nodes, 2]])
        NN = np.vstack([P[nodes], mirrored]).T.copy()
        original = local[FP[faces]]
        image = nodes.size+original[:, ::-1]            # keep the normal
        combined = (np.vstack([original, image])+1).T
        kernel = kernels.p_tri_num_an(NN, combined, num_threads)
        n = faces.size
        exact = kernel[:n, n:]*4*np.pi*EPS0
        p_i = points[faces]
        p_j = mapping(points[faces].reshape(-1, 2)).reshape(n, num_points, 2)
        seven = _seven_point_sums(p_i, p_j, [(None, weights[faces])],
                                  num_threads)
        block = charge_sign*(exact-seven)
        rows = incidence[faces]
        columns = np.unique(rows.indices)
        dense = rows[:, columns].toarray()
        corrections.append(('charge', columns, dense.T @ block @ dense))
        h = np.flatnonzero(near[half_face])
        if h.size == 0:
            continue
        test = _Halves(triangles=halves.triangles[h], signs=halves.signs[h])
        flat = halves.triangles[h].reshape(-1, 3)
        moved = np.column_stack([mapping(flat[:, :2]), flat[:, 2]])
        source = _Halves(triangles=moved.reshape(-1, 3, 3),
                         signs=halves.signs[h])
        exact_v = current_sign*half_pair_integrals(test, source,
                                                           num_threads)
        ids, faces_h = owner[h], half_face[h]
        # Samples of each half at the 7 points of its face (one sparse
        # element lookup for all the halves).
        rows_q = (faces_h[:, None]*num_points
                  + np.arange(num_points)[None, :]).ravel()
        columns_q = np.repeat(ids, num_points)
        sample_x = np.asarray(Fx[rows_q, columns_q]).reshape(h.size,
                                                             num_points)
        sample_y = np.asarray(Fy[rows_q, columns_q]).reshape(h.size,
                                                             num_points)
        q_i = points[faces_h]
        q_j = mapping(points[faces_h].reshape(-1, 2)).reshape(h.size,
                                                              num_points, 2)
        seven_v = _seven_point_sums(q_i, q_j, [(w_x, sample_x),
                                               (w_y, sample_y)], num_threads)
        delta = exact_v-seven_v
        basis = np.unique(ids)
        position = np.searchsorted(basis, ids)
        block_v = np.zeros((basis.size, basis.size))
        np.add.at(block_v, (position[:, None], position[None, :]), delta)
        corrections.append(('current', basis, block_v))
    return corrections


# --- combination and frequency --------------------------------------------

@dataclass(frozen=True)
class StaticCombined:
    """Real symmetric static kernels in impedance units (frequency
    independent): S (charges, N-by-N), L (currents, N-by-N), and C, the
    charge block of the extra columns ((N + N_extra)-by-N_extra) or None."""
    S: np.ndarray
    L: np.ndarray
    C: object
    num_bases: int


def _parallel(function, starts, num_threads):
    starts = list(starts)
    if num_threads <= 1 or len(starts) <= 1:
        for first in starts:
            function(first)
        return
    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        for future in [pool.submit(function, first) for first in starts]:
            future.result()


def symmetric_part(A, B=None, b=1.0, n=None, num_threads=1):
    """0.5 (A + A^T) + b 0.5 (B + B^T) on the leading n-by-n block, real,
    by square tiles (port of sweep_kernels.symmetric_part)."""
    n = A.shape[0] if n is None else n
    out = np.empty((n, n))

    def rows(first):
        r = slice(first, min(first+TILE, n))
        for second in range(0, n, TILE):
            c = slice(second, min(second+TILE, n))
            tile = A[r, c]+A[c, r].T
            if B is not None:
                tile += b*(B[r, c]+B[c, r].T)
            tile *= 0.5
            out[r, c] = tile
    _parallel(rows, range(0, n, TILE), num_threads)
    return out


def combine_static(direct, images, num_threads):
    """S = sym(D) + sym(I)/(4 pi eps0), L = sym(L_direct) + 1e-7 sym(V) on
    the bases, and the charge columns of the extra unknowns (port of the
    sweep combination _combine_static_once)."""
    num_threads = kernels._check_num_threads(num_threads)
    if (direct.num_bases != images.num_bases
            or direct.num_extra != images.num_extra):
        raise ValueError('StaticMismatch: direct and image kernels of '
                         'different unknowns.')
    n = direct.num_bases
    k = 1/(4*np.pi*EPS0)
    D, I = direct.S, images.I
    S = symmetric_part(D, I, k, n, num_threads)
    C = None
    if direct.num_extra:
        cols = np.arange(n, n+direct.num_extra)
        C = 0.5*(D[:, cols]+D[cols, :].T)+0.5*k*(I[:, cols]+I[cols, :].T)
    L = symmetric_part(direct.L, images.V, 1e-7, None, num_threads)
    return StaticCombined(S=S, L=L, C=C, num_bases=n)


def static_factors(modal_background, frequency):
    """(s/(j omega), j omega) with s = 2 eps0/(eps- + eps+)."""
    omega = 2*np.pi*frequency
    s = 2*EPS0/(modal_background.eps_below+modal_background.eps_above)
    return s/(1j*omega), 1j*omega


def add_static(Z, combined, a, b, num_threads):
    """Z += a S + b L in place, by blocks of rows (port of
    sweep_kernels.add_static_combination)."""
    num_threads = kernels._check_num_threads(num_threads)
    n = Z.shape[0]

    def rows(first):
        r = slice(first, min(first+ROW_BLOCK, n))
        block = a*combined.S[r]
        block += b*combined.L[r]
        Z[r] += block
    _parallel(rows, range(0, n, ROW_BLOCK), num_threads)
    return Z
