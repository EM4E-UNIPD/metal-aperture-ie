"""Frequency-independent projections of the basis functions on the cavity
modes.

* :func:`prepare_metal_projection`: TE/TM rows of the current-normalized
  RWGs (Fortran kernel project_rwg_modes_openmp), computed by blocks of
  modes. Row k of the TE block is (-ky Bx + kx By)/kt, of the TM block
  (kx Bx + ky By)/kt, with Bx, By the projections on x cos(kx x) sin(ky y)
  and y sin(kx x) cos(ky y); the modal part of the metal operator is
  rows^T diag(w) rows with w = (alpha Z_TE, alpha Z_TM). The TM rows of the
  modes with m = 0 or n = 0 vanish identically and are kept (one TM row
  per mode).
* :func:`face_mode_averages`: averages <psi>_T of psi = sin(kx x) sin(ky y)
  over every face (charge projection of the lumped branches). With the RWG
  orientation sigma = -sign(C): kx Bx + ky By = (C_a^T <psi>)_e.
* :func:`prepare_aperture_projection`: projections of the normalized
  transverse fields of the modes on z x (RWG), rows TE (every mode) then
  TM (modes with m, n >= 1), from the same Fortran kernel with the crossed
  parities (int f_y cos(kx x) sin(ky y), int f_x sin(kx x) cos(ky y)).

All IDs are one-based (see metal_aperture_ie.core.mesh).
"""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import factorial

import numpy as np

from . import kernels
from .quadrature import metal_triangle_rule

__all__ = ['INTEGRATION_METHODS', 'MetalProjection', 'ApertureProjection',
           'metal_kernel_supports', 'prepare_metal_projection',
           'face_mode_averages', 'prepare_aperture_projection']

INTEGRATION_METHODS = {'hybrid_analytic': 0, 'analytic': 1, 'duffy': 2}


# --- metal ----------------------------------------------------------------

@dataclass(frozen=True)
class MetalProjection:
    """TE/TM rows (2K-by-N) of the metal RWGs on the cavity modes."""
    rows: np.ndarray
    modes: object
    integration_method: str
    integration_order: int
    phase_threshold: float
    counts: dict            # half-RWG moments: analytic / duffy
    seconds: float

    @property
    def te_rows(self):
        return self.rows[:self.modes.num_modes]

    @property
    def tm_rows(self):
        return self.rows[self.modes.num_modes:]


def metal_kernel_supports(mesh):
    """Half-RWG arrays of the Fortran kernel: (triangle_x, triangle_y,
    opposite_xy, basis_signs), column 2a + k for half k of active edge a.

    A wall half-RWG has one face: its second half repeats that face with
    sign 0 and contributes nothing.
    """
    faces = np.where(mesh.support_faces > 0, mesh.support_faces,
                     mesh.support_faces[:, :1]).ravel()-1
    opposite = np.where(mesh.support_opposite > 0, mesh.support_opposite,
                        mesh.support_opposite[:, :1]).ravel()-1
    triangle_nodes = mesh.FP[faces].T-1                     # 3-by-2N
    return (mesh.P[triangle_nodes, 0], mesh.P[triangle_nodes, 1],
            mesh.P[opposite, 0:2].T.copy(),
            mesh.support_signs.ravel().astype(np.float64))


def prepare_metal_projection(mesh, modes, num_threads,
                             integration_method='hybrid_analytic',
                             integration_order=12, phase_threshold=1.0,
                             mode_block_size=128):
    """TE/TM rows of the metal RWGs (see the module docstring).

    integration_method: 'hybrid_analytic' (Duffy-Gauss rule where the
    phase span of the mode over the face is below phase_threshold [rad],
    analytic moment elsewhere), 'analytic' or 'duffy'. Every entry is
    computed independently: the result does not depend on mode_block_size
    or num_threads.
    """
    if integration_method not in INTEGRATION_METHODS:
        raise ValueError('InvalidIntegrationMethod: integration_method must '
                         'be hybrid_analytic, analytic or duffy.')
    if not (np.isscalar(mode_block_size) and mode_block_size >= 1
            and mode_block_size == int(mode_block_size)):
        raise ValueError('InvalidBlockSize: mode_block_size must be a '
                         'positive integer.')
    start = time.perf_counter()
    supports = metal_kernel_supports(mesh)
    u, v, weights = metal_triangle_rule(integration_order)
    kx, ky = modes.kx, modes.ky
    kt = np.sqrt(kx**2+ky**2)
    K, N = modes.num_modes, mesh.num_active_edges
    rows = np.empty((2*K, N))
    counts = np.zeros(2, dtype=np.int64)
    for first in range(0, K, int(mode_block_size)):
        block = slice(first, min(first+int(mode_block_size), K))
        Bx, By, block_counts = kernels.project_rwg_modes(
            *supports, kx[block], ky[block], u, v, weights,
            INTEGRATION_METHODS[integration_method], phase_threshold,
            num_threads)
        counts += block_counts
        kx_b, ky_b, kt_b = kx[block], ky[block], kt[block]
        rows[block] = (Bx*(-ky_b/kt_b)+By*(kx_b/kt_b)).T
        rows[K+block.start:K+block.stop] = (Bx*(kx_b/kt_b)+By*(ky_b/kt_b)).T
        del Bx, By
    return MetalProjection(
        rows=rows, modes=modes, integration_method=integration_method,
        integration_order=int(integration_order),
        phase_threshold=float(phase_threshold),
        counts={'analytic': int(counts[0]), 'duffy': int(counts[1])},
        seconds=time.perf_counter()-start)


# --- face averages (charge projection) ------------------------------------

def face_mode_averages(mesh, modes, num_threads=1, mode_ids=None):
    """<psi>_T for psi = sin(kx x) sin(ky y): Nface-by-K (port of
    _project_face_modes). Modes with kx = 0 or ky = 0 give zero columns.
    mode_ids (0-based): only these columns, in this order.

    sin(kx x) sin(ky y) = Re[exp(i q-.r) - exp(i q+.r)]/2, q+- = (kx, +-ky);
    the face average is twice the reference-simplex integral, which cancels
    the 1/2. Columns are computed independently (threads over modes).
    """
    kernels._check_num_threads(num_threads)
    mode_ids = (np.arange(modes.num_modes) if mode_ids is None
                else np.asarray(mode_ids))
    averages = np.zeros((mesh.num_faces, mode_ids.size))
    xy = mesh.P[:, 0:2]
    r0 = xy[mesh.FP[:, 0]-1]
    edge_1 = xy[mesh.FP[:, 1]-1]-r0
    edge_2 = xy[mesh.FP[:, 2]-1]-r0
    kx, ky = modes.kx[mode_ids], modes.ky[mode_ids]

    def columns(column_ids):
        for mode in column_ids:
            if kx[mode] == 0 or ky[mode] == 0:
                continue
            plus = _exponential_reference_integral(r0, edge_1, edge_2,
                                                   (kx[mode], ky[mode]))
            minus = _exponential_reference_integral(r0, edge_1, edge_2,
                                                    (kx[mode], -ky[mode]))
            averages[:, mode] = (minus-plus).real

    chunks = np.array_split(np.arange(mode_ids.size),
                            max(1, min(num_threads, mode_ids.size)))
    if len(chunks) == 1:
        columns(chunks[0])
    else:
        with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
            for future in [pool.submit(columns, chunk) for chunk in chunks]:
                future.result()
    return averages


def _exponential_reference_integral(r0, edge_1, edge_2, q):
    """exp(i q.r0) * int_simplex exp(a u + b v), a = i q.e1, b = i q.e2."""
    a = 1j*(edge_1[:, 0]*q[0]+edge_1[:, 1]*q[1])
    b = 1j*(edge_2[:, 0]*q[0]+edge_2[:, 1]*q[1])
    F0 = _simplex_exponential_average(a, b)
    return np.exp(1j*(r0[:, 0]*q[0]+r0[:, 1]*q[1]))*F0


def _simplex_exponential_average(a, b):
    """F0 = int_simplex exp(a u + b v): series for max(|a|, |b|) < 0.5,
    closed form with phi1 otherwise."""
    F0 = np.zeros(a.shape, dtype=np.complex128)
    small = np.maximum(np.abs(a), np.abs(b)) < 0.5
    if np.any(small):
        a_small, b_small = a[small], b[small]
        a_powers = [a_small**k for k in range(25)]
        b_powers = [b_small**k for k in range(25)]
        values = np.zeros(a_small.shape, dtype=np.complex128)
        for total_degree in range(25):
            factorial_2 = float(factorial(total_degree+2))
            for power_a in range(total_degree+1):
                monomial = a_powers[power_a]*b_powers[total_degree-power_a]
                values = values+monomial/factorial_2
        F0[small] = values
    large = ~small
    if np.any(large):
        a_large, b_large = a[large], b[large]
        swapped = np.abs(b_large) < np.abs(a_large)
        a_large, b_large = (np.where(swapped, b_large, a_large),
                            np.where(swapped, a_large, b_large))
        F0[large] = (np.exp(b_large)*_phi1(a_large-b_large)
                     - _phi1(a_large))/b_large
    return F0


def _phi1(z):
    """phi1(z) = (exp(z) - 1)/z, series for |z| < 1e-2 (expm1 elsewhere)."""
    value = np.zeros(z.shape, dtype=np.complex128)
    small = np.abs(z) < 1e-2
    if np.any(small):
        zs = z[small]
        value_s = np.zeros(zs.shape, dtype=np.complex128)
        for power in range(21):
            value_s = value_s+zs**power/float(factorial(power+1))
        value[small] = value_s
    large = ~small
    if np.any(large):
        zl = z[large]
        value[large] = np.expm1(zl)/zl
    return value


# --- aperture -------------------------------------------------------------

@dataclass(frozen=True)
class ApertureProjection:
    """Projections (K + K_TM)-by-N of the aperture RWGs: rows TE for every
    mode, then TM for the modes with m, n >= 1 (modes.is_tm)."""
    rows: np.ndarray
    modes: object
    integration_method: str
    integration_order: int
    phase_threshold: float
    counts: dict
    seconds: float

    @property
    def is_te(self):
        return np.concatenate([np.ones(self.modes.num_modes, bool),
                               np.zeros(int(self.modes.is_tm.sum()), bool)])


def _aperture_mode_scales(modes):
    """Normalization of the transverse mode fields: (TE scale of every
    mode, TM scale), TE 1/sqrt(ix iy) with ix = a/(1 + (m != 0)),
    iy = b/(1 + (n != 0)), TM 2/sqrt(a b) (port of
    evaluate_rectangular_mode_fields)."""
    ix = modes.dim_x/(1+(modes.m != 0))
    iy = modes.dim_y/(1+(modes.n != 0))
    return 1/np.sqrt(ix*iy), 2/np.sqrt(modes.dim_x*modes.dim_y)


def prepare_aperture_projection(mesh, modes, num_threads,
                                integration_method='hybrid_analytic',
                                integration_order=12, phase_threshold=1.0,
                                mode_block_size=128):
    """Aperture projections (see ApertureProjection): moments of the
    normalized transverse E of the modes (TE z x grad(psi)/kappa with
    Neumann cos-cos psi, TM grad(psi)/kappa with Dirichlet sin-sin psi) on
    z x f, f the RWG of the aperture (magnetic current).

    With P = int f_y cos(kx x) sin(ky y) and Q = int f_x sin(kx x)
    cos(ky y) (Fortran kernel project_rwg_modes_openmp, crossed parities,
    the integration options of prepare_metal_projection):
    TE row (scale_TE/kappa) (-ky P - kx Q), TM row (scale_TM/kappa)
    (-kx P + ky Q). Every entry is computed independently: the result does
    not depend on mode_block_size or num_threads.
    """
    if integration_method not in INTEGRATION_METHODS:
        raise ValueError('InvalidIntegrationMethod: integration_method must '
                         'be hybrid_analytic, analytic or duffy.')
    if not (np.isscalar(mode_block_size) and mode_block_size >= 1
            and mode_block_size == int(mode_block_size)):
        raise ValueError('InvalidBlockSize: mode_block_size must be a '
                         'positive integer.')
    start = time.perf_counter()
    supports = metal_kernel_supports(mesh)
    u, v, weights = metal_triangle_rule(integration_order)
    kx, ky, kappa = modes.kx, modes.ky, modes.kappa
    scale_te, scale_tm = _aperture_mode_scales(modes)
    K, N = modes.num_modes, mesh.num_active_edges
    tm_row = np.cumsum(modes.is_tm)-1          # TM row of mode k (is_tm)
    rows = np.empty((K+int(modes.is_tm.sum()), N))
    counts = np.zeros(2, dtype=np.int64)
    for first in range(0, K, int(mode_block_size)):
        block = slice(first, min(first+int(mode_block_size), K))
        P, Q, block_counts = kernels.project_rwg_modes(
            *supports, kx[block], ky[block], u, v, weights,
            INTEGRATION_METHODS[integration_method], phase_threshold,
            num_threads, crossed=True)
        counts += block_counts
        kx_b, ky_b, kappa_b = kx[block], ky[block], kappa[block]
        rows[block] = ((-ky_b*P-kx_b*Q)*(scale_te[block]/kappa_b)).T
        tm = modes.is_tm[block]
        if np.any(tm):
            rows[K+tm_row[block][tm]] = ((-kx_b[tm]*P[:, tm]
                                          + ky_b[tm]*Q[:, tm])
                                         * (scale_tm/kappa_b[tm])).T
        del P, Q
    return ApertureProjection(
        rows=rows, modes=modes, integration_method=integration_method,
        integration_order=int(integration_order),
        phase_threshold=float(phase_threshold),
        counts={'analytic': int(counts[0]), 'duffy': int(counts[1])},
        seconds=time.perf_counter()-start)
