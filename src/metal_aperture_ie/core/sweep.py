"""Frequency sweep of the metal and aperture solvers.

prepare_metal / prepare_aperture compute once everything that does not
depend on the frequency; solve_metal / solve_aperture solve one frequency
with it. solve_sweep is the loop over the frequencies: every point is the
result of solve_metal / solve_aperture at that frequency (bitwise; the
face densities are not reconstructed), collected in arrays indexed like
the frequencies.

The sweep has one per-frequency path, with the callback
on_frequency(k, sweep); the frequencies are the given list. Conventions as
in the single-frequency solvers: zero-based branch ids, Y[k, i, j] = branch
current of port i with 1 V on port j at frequency k.
"""

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from . import aperture, metal
from .assembly import ASSEMBLY_TIMINGS, SOLVE_TIMINGS

__all__ = ['SweepResult', 'solve_sweep']


@dataclass
class SweepResult:
    """Response of a metal or aperture problem on a list of frequencies
    (arrays indexed like frequencies; rows of points not yet solved are
    NaN)."""
    formulation: str                   # 'metal' or 'aperture'
    frequencies: np.ndarray            # F [Hz]
    branch_current: np.ndarray         # F-by-Nb [A]
    branch_voltage: np.ndarray         # F-by-Nb [V]
    source_branch_ids: np.ndarray      # zero-based positions in branches
    input_impedance: np.ndarray        # F-by-Ns, V_s / branch current
    relative_residual: np.ndarray      # F, NaN if diagnostic_level < 1
    reciprocal_condition: np.ndarray   # F, NaN if diagnostic_level < 2
    symmetry_error: np.ndarray         # F, NaN if diagnostic_level < 2
    branches: tuple
    port_branch_ids: Optional[np.ndarray] = None   # zero-based
    port_admittance: Optional[np.ndarray] = None   # F-by-P-by-P [S]
    # RWG coefficients of every point (keep_rwg_current), F-by-N: the
    # field of the formulation, the other one None.
    rwg_electric_current: Optional[np.ndarray] = None    # metal [A]
    rwg_magnetic_current: Optional[np.ndarray] = None    # aperture [V]
    timings: dict = field(default_factory=dict)


_POINT_TIMINGS = ('assembly_seconds', 'solve_seconds', *ASSEMBLY_TIMINGS,
                  *SOLVE_TIMINGS, 'frequency_seconds')


def solve_sweep(prepared, frequencies, port_branches=None,
                keep_rwg_current=False, diagnostic_level=1,
                on_frequency: Optional[Callable] = None):
    """Solve a prepared metal or aperture problem on a list of frequencies.

    prepared: MetalPrepared (prepare_metal) or AperturePrepared
    (prepare_aperture). frequencies: 1-D list of finite positive values
    [Hz], solved in the given order. port_branches, diagnostic_level: as in
    solve_metal / solve_aperture, at every frequency. keep_rwg_current:
    also keep the RWG coefficients of every point (rwg_electric_current of
    the metal or rwg_magnetic_current of the aperture, F-by-N complex:
    memory).

    on_frequency(k, sweep), if given, is called after point k is solved
    (e.g. to save partial results; the arrays hold NaN rows for the points
    not yet solved).

    Returns a SweepResult; timings: 'prepare_seconds' (of prepared), per
    point 'assembly_seconds' (split into assembly.ASSEMBLY_TIMINGS),
    'solve_seconds' (factorization and substitutions; with the
    diagnostics, assembly.SOLVE_TIMINGS), 'frequency_seconds' (the whole
    point), and 'sweep_seconds' (the whole loop).
    """
    if isinstance(prepared, metal.MetalPrepared):
        formulation, module = 'metal', metal
    elif isinstance(prepared, aperture.AperturePrepared):
        formulation, module = 'aperture', aperture
    else:
        raise TypeError('InvalidPrepared: prepared must come from '
                        'prepare_metal or prepare_aperture.')
    frequencies = _check_frequencies(frequencies, 'frequencies')
    if frequencies.size == 0:
        raise ValueError('InvalidFrequency: frequencies must be a nonempty '
                         '1-D list of finite positive values.')
    rwg_name = ('rwg_electric_current' if formulation == 'metal'
                else 'rwg_magnetic_current')
    if formulation == 'aperture' and port_branches is not None \
            and prepared.port_rectangle is not None:
        raise ValueError('InvalidPorts: port_branches needs series branches '
                         '(the rectangular port is a single port).')
    port_ids = (None if port_branches is None
                else module._port_indices(prepared.branches, port_branches))
    source_ids = np.flatnonzero([b.source_voltage != 0
                                 for b in prepared.branches])
    F, N, Nb = frequencies.size, prepared.num_bases, prepared.num_branches

    def empty(*shape, dtype=np.complex128):
        return np.full((F,)+shape, np.nan, dtype=dtype)

    sweep = SweepResult(
        formulation=formulation, frequencies=frequencies,
        branch_current=empty(Nb), branch_voltage=empty(Nb),
        source_branch_ids=source_ids,
        input_impedance=empty(source_ids.size),
        relative_residual=empty(dtype=np.float64),
        reciprocal_condition=empty(dtype=np.float64),
        symmetry_error=empty(dtype=np.float64),
        branches=prepared.branches,
        port_branch_ids=port_ids,
        port_admittance=(None if port_ids is None
                         else empty(port_ids.size, port_ids.size)),
        **{rwg_name: empty(N) if keep_rwg_current else None},
        timings={'prepare_seconds': float(sum(prepared.timings.values())),
                 **{name: empty(dtype=np.float64)
                    for name in _POINT_TIMINGS}})
    solve = metal.solve_metal if formulation == 'metal' \
        else aperture.solve_aperture

    sweep_start = time.perf_counter()
    for k, frequency in enumerate(frequencies):
        start = time.perf_counter()
        solution = solve(prepared, frequency, port_branches=port_ids,
                         reconstruct_current=False,
                         diagnostic_level=diagnostic_level)
        if not np.array_equal(solution.source_branch_ids, source_ids):
            raise RuntimeError('SourceBranches: the source branches changed '
                               'with the frequency.')
        sweep.branch_current[k] = solution.branch_current
        sweep.branch_voltage[k] = solution.branch_voltage
        sweep.input_impedance[k] = solution.input_impedance
        sweep.relative_residual[k] = solution.relative_residual
        sweep.reciprocal_condition[k] = solution.reciprocal_condition
        sweep.symmetry_error[k] = solution.symmetry_error
        if port_ids is not None:
            sweep.port_admittance[k] = solution.port_admittance
        if keep_rwg_current:
            getattr(sweep, rwg_name)[k] = getattr(solution, rwg_name)
        for name in _POINT_TIMINGS[:-1]:
            sweep.timings[name][k] = solution.timings[name]
        del solution
        sweep.timings['frequency_seconds'][k] = time.perf_counter()-start
        if on_frequency is not None:
            on_frequency(k, sweep)
    sweep.timings['sweep_seconds'] = time.perf_counter()-sweep_start
    return sweep


def _check_frequencies(values, name):
    values = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if values.ndim != 1 or not (np.all(np.isfinite(values))
                                and np.all(values > 0)):
        raise ValueError(f'InvalidFrequency: {name} must be a 1-D list of '
                         'finite positive values.')
    return values
