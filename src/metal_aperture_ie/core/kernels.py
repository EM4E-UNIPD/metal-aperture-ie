"""Python entry points of the Fortran/OpenMP kernels.

Every call into the compiled module ``metal_aperture_ie.core._fortran`` goes
through this module, with an explicit positive number of threads. The number
is chosen once at the entry of a solver by :func:`resolve_num_threads` and
then passed to every kernel and Python thread pool.

The Fortran kernels set the number of OpenMP threads with
``omp_set_num_threads``, a global setting of the OpenMP runtime that persists
after the call; since every call passes its number explicitly, no call
depends on the previous one. BLAS/LAPACK threads (NumPy, SciPy) are not
controlled here: they follow the library defaults and environment variables
(OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS).
"""

import operator
import os

import numpy as np

from . import _fortran

__all__ = ['resolve_num_threads', 'omp_max_threads', 'project_rwg_modes',
           'evaluate_static_ewald_real_block', 'p_tri_num_an',
           'l_tri_num_an']

_INT32_MAX = np.iinfo(np.int32).max


def resolve_num_threads(num_threads=None):
    """Number of threads of a solver call.

    None gives the number of logical CPUs available to the process
    (os.process_cpu_count, which respects the CPU affinity); otherwise a
    positive integer is required.
    """
    if num_threads is None:
        count = getattr(os, 'process_cpu_count', os.cpu_count)()
        return max(1, int(count or 1))
    return _check_num_threads(num_threads)


def _check_num_threads(num_threads):
    if isinstance(num_threads, (bool, np.bool_)):
        raise ValueError('InvalidNumThreads: num_threads must be a positive '
                         'integer.')
    try:
        value = operator.index(num_threads)
    except TypeError:
        raise ValueError('InvalidNumThreads: num_threads must be a positive '
                         'integer.') from None
    if value < 1:
        raise ValueError('InvalidNumThreads: num_threads must be a positive '
                         'integer.')
    return value


def _one_based_ids(ids, name):
    ids = np.asarray(ids)
    if ids.size and (ids.min() < 0 or ids.max() > _INT32_MAX):
        raise ValueError(f'{name}: IDs outside the int32 range.')
    return np.asfortranarray(ids, dtype=np.int32)


def omp_max_threads():
    """omp_get_max_threads() of the OpenMP runtime of the kernels."""
    return _fortran.omp_max_threads()


def project_rwg_modes(triangle_x, triangle_y, opposite_xy, basis_signs, kx,
                      ky, quad_u, quad_v, quad_weights, method_code,
                      phase_threshold, num_threads, crossed=False):
    """RWG-mode projections (project_rwg_modes_openmp): (bx, by, counts),
    bx, by of shape (n_edges, n_modes): bx = int f_x cos(kx x) sin(ky y),
    by = int f_y sin(kx x) cos(ky y); crossed=True (aperture): bx = int f_y
    cos(kx x) sin(ky y), by = int f_x sin(kx x) cos(ky y)."""
    return _fortran.project_rwg_modes(
        triangle_x, triangle_y, opposite_xy, basis_signs, kx, ky, quad_u,
        quad_v, quad_weights, int(method_code), float(phase_threshold),
        1 if crossed else 0, _check_num_threads(num_threads))


def evaluate_static_ewald_real_block(xy, first_target, n_targets, dim_x,
                                     dim_y, alpha, image_p, image_q,
                                     image_sx, image_sy, num_threads,
                                     with_nn=False):
    """Screened real-space Ewald block
    (evaluate_static_ewald_real_block_openmp): (Kdd, Knd, Kdn, Knn,
    seconds); first_target is one-based. Kdd, Knd, Kdn weigh the images by
    sx sy, sy, sx; Knn (with_nn only, otherwise None) by +1, from the same
    evaluations of erfc."""
    return _fortran.evaluate_static_ewald_real_block(
        xy, int(first_target), int(n_targets), float(dim_x), float(dim_y),
        float(alpha), image_p, image_q, image_sx, image_sy,
        _check_num_threads(num_threads), bool(with_nn))


def p_tri_num_an(NN, FP, num_threads):
    """Vacuum scalar-potential matrix between triangles (P_tri_num_an).
    NN: 3-by-nNodes coordinates; FP: 3-by-nFaces one-based node IDs."""
    return _fortran.P_tri_num_an(NN, _one_based_ids(FP, 'FP'),
                                 _check_num_threads(num_threads))


def l_tri_num_an(NN, EP, eps, num_threads):
    """Vacuum vector-potential matrix between full RWGs and half-RWGs
    (L_tri_num_an). NN: 3-by-nNodes coordinates; EP: 4-by-nEdges one-based
    IDs (edge nodes, free node of the first and of the second triangle;
    EP[3] = 0 for a half-RWG, i.e. a single triangle)."""
    return _fortran.L_tri_num_an(NN, _one_based_ids(EP, 'EP'),
                                 _check_num_threads(num_threads), float(eps))
