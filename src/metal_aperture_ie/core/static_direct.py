"""Direct static (unbounded-interface, 1/R) kernels of the static completion.

Frequency-independent matrices, in vacuum units:

* S = B^T P B, scalar (charge) kernel, with P the potential of unit charges
  between triangles (Fortran P_tri_num_an, includes 1/(4 pi eps0)) and B the
  face incidence of the unknowns: the RWG columns C_a (Q = C_a I/(j omega))
  and optional extra charge columns (lumped branches).
* L, vector (current) kernel between the bases, ordinary RWGs and wall
  half-RWGs (Fortran L_tri_num_an, one call, includes mu0/4pi; 7-point
  Gauss-Graglia outer rule, analytical 1/R inner integral).

The combination with the frequency and the side-wall images is done in
static_images. Both matrices contain the orientation of two bases,
so they do not depend on a global sign of the RWGs.

The 1/R regularization of the Fortran L kernel is fixed to 0 (exact
integrals).
"""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from . import kernels

__all__ = ['StaticDirect', 'prepare_static_direct', 'incidence_congruence']

MU0_OVER_4PI = 1e-7
ROW_BLOCK = 128


@dataclass(frozen=True)
class StaticDirect:
    """S over [C_a, extra] (N + N_extra squared) and L over the bases (N
    squared), real, Fortran order, vacuum units."""
    S: np.ndarray
    L: np.ndarray
    num_bases: int
    num_extra: int
    timings: dict = field(default_factory=dict)


def prepare_static_direct(mesh, num_threads, extra_incidence=None):
    """Direct static kernels of a TriMesh (wall half-RWGs included).

    extra_incidence: optional sparse Nface-by-N_extra charge columns
    appended after the RWG columns of S.
    """
    num_threads = kernels._check_num_threads(num_threads)
    timings = {}
    start = time.perf_counter()
    P = kernels.p_tri_num_an(mesh.NN, mesh.FP_operator, num_threads)
    timings['potential_seconds'] = time.perf_counter()-start
    start = time.perf_counter()
    incidence = mesh.Matrix_C[:, mesh.active_edges-1]
    num_extra = 0
    if extra_incidence is not None:
        extra_incidence = sp.csc_matrix(extra_incidence)
        if extra_incidence.shape[0] != mesh.num_faces:
            raise ValueError('InvalidIncidence: extra_incidence must have one '
                             'row per face.')
        num_extra = extra_incidence.shape[1]
        incidence = sp.hstack([incidence, extra_incidence])
    S = incidence_congruence(incidence, P, num_threads)
    del P
    timings['congruence_seconds'] = time.perf_counter()-start
    start = time.perf_counter()
    L = _inductance(mesh, num_threads)
    timings['inductance_seconds'] = time.perf_counter()-start
    return StaticDirect(S=S, L=L, num_bases=mesh.num_active_edges,
                        num_extra=num_extra, timings=timings)


def incidence_congruence(incidence, P, num_threads, row_block=ROW_BLOCK):
    """Dense B^T P B for a sparse face incidence B (Nface-by-K), P dense.

    Same sums as the SciPy evaluation (B^T P, then (B^T (B^T P)^T)^T):
    with the entries of column j sorted
    by face, left(j, :) = sum_a w_ja P(f_ja, :) and
    S(j, i) = sum_b w_ib left(j, f_ib), accumulated in entry order (columns
    with fewer entries are padded with zero weights, which leave the sums
    unchanged). Blocks of rows of S are computed in parallel; memory: one
    block of rows of B^T P per thread.
    """
    num_threads = kernels._check_num_threads(num_threads)
    B = sp.csc_matrix(incidence)
    B.sort_indices()
    counts = np.diff(B.indptr)
    K = B.shape[1]
    if np.any(counts == 0):
        raise ValueError('InvalidIncidence: every column needs a face.')
    width = int(counts.max())
    faces = np.zeros((width, K), dtype=np.int64)
    weights = np.zeros((width, K))
    for k in range(width):
        has = counts > k
        position = np.where(has, B.indptr[:-1]+k, B.indptr[:-1])
        faces[k] = B.indices[position]
        weights[k] = np.where(has, B.data[position], 0.0)
    S = np.empty((K, K), order='F')

    def rows(first):
        block = slice(first, min(first+row_block, K))
        left = weights[0, block, None]*P[faces[0, block]]
        for k in range(1, width):
            left = left+weights[k, block, None]*P[faces[k, block]]
        out = weights[0]*left[:, faces[0]]
        for k in range(1, width):
            out = out+weights[k]*left[:, faces[k]]
        S[block, :] = out

    starts = range(0, K, row_block)
    if num_threads == 1:
        for first in starts:
            rows(first)
    else:
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            for future in [pool.submit(rows, first) for first in starts]:
                future.result()
    return S


# --- vector kernel --------------------------------------------------------

def _inductance(mesh, num_threads):
    """L over the active bases (ordinary RWGs and wall half-RWGs) by one
    call of the Fortran kernel L_tri_num_an (G2 columns of the active
    edges: a wall edge has G2[3] = 0). Outer 7-point rule: on the basis of
    lower index in the ordinary-ordinary and wall-wall blocks, on the
    half-RWG in the ordinary-wall block; L is symmetric by construction."""
    return kernels.l_tri_num_an(mesh.NN, mesh.G2[:, mesh.active_edges-1],
                                0.0, num_threads)


# --- halves of the bases (near-wall corrections, static_images) -----------

@dataclass(frozen=True)
class _Halves:
    triangles: np.ndarray       # 2K-by-3-by-3: edge nodes, free vertex
    signs: np.ndarray           # 2K, sigma (0 for the missing wall half)


def _basis_halves(mesh, active_ids):
    """Two halves per basis, [first face, second face], with the RWG
    orientation sigma = -sign(C): (-1, +1) for an ordinary RWG (the first
    face of an edge has C = +1); a wall half-RWG has its face (sign
    -sign(C)) and a dummy half with sign 0."""
    edges = mesh.active_edges[active_ids]-1
    wall = mesh.is_wall_active[active_ids]
    endpoints = mesh.G2[0:2, edges]
    triangles = []
    for half in (1, 2):
        free = mesh.G2[1+half, edges]
        free = np.where(wall, mesh.G2[2, edges], free)
        nodes = np.vstack([endpoints, free])
        triangles.append(mesh.P[nodes.T-1])
    triangles = np.stack(triangles, axis=1).reshape(-1, 3, 3)
    first = mesh.support_signs[active_ids, 0]
    second = np.where(wall, 0.0, mesh.support_signs[active_ids, 1])
    signs = np.column_stack([first, second]).ravel()
    return _Halves(triangles=triangles, signs=signs)
