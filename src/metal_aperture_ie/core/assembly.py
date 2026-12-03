"""Dense assembly helpers shared by the metal and aperture solvers (ports of
sweep_kernels.modal_congruence and symmetrize_in_place)."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import kernels

__all__ = ['modal_congruence_into', 'symmetrize_in_place', 'Stopwatch',
           'ASSEMBLY_TIMINGS', 'SOLVE_TIMINGS']

TILE = 1024

#: Per-frequency timings of the assembly (keys of solution.timings and of
#: the per-point timings of a sweep): modal weights of the stack, modal
#: congruence of the RWG block, static completion, branch terms (charge
#: columns or voltage functionals, series elements, right-hand side),
#: symmetrization. Their sum is assembly_seconds.
ASSEMBLY_TIMINGS = ('modal_weights_seconds', 'modal_congruence_seconds',
                    'static_seconds', 'branch_seconds', 'symmetrize_seconds')
#: Per-frequency timings of the solve: dense LU factorization, the
#: substitutions (sources and ports; with the factorization,
#: solve_seconds) and the diagnostics (residual; condition number and
#: symmetry error at diagnostic_level 2).
SOLVE_TIMINGS = ('factorization_seconds', 'substitution_seconds',
                 'diagnostics_seconds')


class Stopwatch:
    """Adds the time since the previous lap to timings[name] (nothing is
    recorded without a timings dict)."""

    def __init__(self, timings=None):
        self.timings = timings
        self.last = time.perf_counter()

    def lap(self, name):
        now = time.perf_counter()
        if self.timings is not None:
            self.timings[name] = self.timings.get(name, 0.0)+(now-self.last)
        self.last = now


def modal_congruence_into(target, rows, weights):
    """target[...] = rows^T diag(weights) rows, for real rows (modes-by-N)
    and complex weights: two real GEMMs written into the real and imaginary
    parts of target (N-by-N complex, any memory order)."""
    weights = np.asarray(weights)
    target.real = rows.T @ (weights.real[:, None]*rows)
    target.imag = rows.T @ (weights.imag[:, None]*rows)
    return target


def symmetrize_in_place(Z, num_threads):
    """Z = 0.5 (Z + Z^T) by square tiles, without a full-size temporary;
    the row blocks touch disjoint tile pairs and run on threads."""
    num_threads = kernels._check_num_threads(num_threads)
    n = Z.shape[0]

    def rows(first):
        r = slice(first, min(first+TILE, n))
        diagonal = Z[r, r]
        diagonal[...] = 0.5*(diagonal+diagonal.T)
        for second in range(first+TILE, n, TILE):
            c = slice(second, min(second+TILE, n))
            average = 0.5*(Z[r, c]+Z[c, r].T)
            Z[r, c] = average
            Z[c, r] = average.T
    starts = list(range(0, n, TILE))
    if num_threads == 1 or len(starts) == 1:
        for first in starts:
            rows(first)
    else:
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            for future in [pool.submit(rows, first) for first in starts]:
                future.result()
    return Z
