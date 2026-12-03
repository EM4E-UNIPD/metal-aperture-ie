"""Metal (PEC) solver with series lumped branches, at one frequency.

prepare_metal collects everything that does not depend on the frequency
(modes, RWG-mode projections, branch terminals and charge projections,
direct and image static kernels combined); solve_metal solves one
frequency with that preparation, so that a frequency sweep is a loop over
solve_metal with identical results.

System (unknowns: RWG currents I, branch currents i, positive from start to
end terminal through the branch, i.e. entering the structure at the end
terminal; each branch obeys (phi_end - phi_start) + Z i = V_s, the end
terminal is '+', as in the aperture solver):

    [ Z_em    Z_c          ] [I]   [0  ]
    [ Z_c^T   Z_l + Z_circ ] [i] = [V_s]

Z_em = modal (weights alpha (Z - Z_inf), one congruence of the TE/TM rows)
+ static (s/(j omega) S + j omega L); the branches couple through their
terminal charges only: Z_c and Z_l are the branch columns of the charge
block, modal (weights alpha (R_TM - R_TE)/kt^2, R = Z - Z_inf, on the charge
projections) plus static (s/(j omega) C). The system is complex symmetric
(symmetrized once) and solved by dense LU.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg

from . import kernels
from .assembly import (ASSEMBLY_TIMINGS, SOLVE_TIMINGS, Stopwatch,
                       modal_congruence_into, symmetrize_in_place)
from .cavity import (enumerate_cavity_modes, modal_impedance_remainder,
                     prepare_modal_background)
from .constants import DEFAULT_MODE_CUTOFF
from .excitation import (branch_incidence, check_branch_names,
                         prepare_charge_projection, select_terminal_faces,
                         series_impedance)
from .fields import reconstruct_face_density
from .projection import prepare_metal_projection
from .static_direct import prepare_static_direct
from .static_images import (add_static, combine_static,
                            prepare_static_images, static_factors)

__all__ = ['MetalPrepared', 'MetalSolution', 'prepare_metal',
           'assemble_metal_system', 'solve_metal']


@dataclass
class MetalPrepared:
    """Frequency-independent data of a metal problem."""
    mesh: object
    background: object
    branches: tuple
    modal: object               # ModalBackground
    projection: object          # MetalProjection (TE/TM rows)
    terminals: list
    A_l: object
    charge: object              # ChargeProjection
    static: object              # StaticCombined
    num_threads: int
    timings: dict = field(default_factory=dict)

    @property
    def num_bases(self):
        return self.mesh.num_active_edges

    @property
    def num_branches(self):
        return len(self.branches)


@dataclass
class MetalSolution:
    frequency: float
    # Electric RWG coefficients [A] (orientation sigma; J = sum I_k f_k).
    rwg_electric_current: np.ndarray
    # Current of every branch [A], through the element from start to end
    # (incidence -1 on the start face, +1 on the end face: it enters the
    # structure at the end terminal); same convention as the aperture
    # branch_current.
    branch_current: np.ndarray
    # Voltage of every branch [V], phi_end - phi_start = V_s - Z i.
    branch_voltage: np.ndarray
    source_branch_ids: np.ndarray      # zero-based positions in branches
    input_impedance: np.ndarray        # V_s / branch current, source branches
    # P-by-P admittance of the port branches (series elements included):
    # Y[i, j] = branch current of port i with 1 V on port j alone.
    port_admittance: object = None
    electric_current_density: object = None     # Nface-by-3 [A/m], centres
    electric_current_density_norm: object = None
    face_centres: object = None
    relative_residual: float = float('nan')
    reciprocal_condition: float = float('nan')
    symmetry_error: float = float('nan')
    timings: dict = field(default_factory=dict)


def prepare_metal(mesh, background, branches, m_max=DEFAULT_MODE_CUTOFF,
                  n_max=DEFAULT_MODE_CUTOFF, num_threads=None,
                  integration_method='hybrid_analytic', integration_order=12,
                  phase_threshold=1.0, image_tolerance=1e-8,
                  maximum_terminal_distance=0.0):
    """Frequency-independent preparation of the metal solver.

    mesh: TriMesh of the metal at background.z_metal (wall_box for the
    contact with the side walls); branches: LumpedBranch list;
    num_threads: None (all the CPUs available to the process) or a
    positive integer, used by every kernel and thread pool.
    """
    num_threads = kernels.resolve_num_threads(num_threads)
    branches = tuple(branches)
    if not branches:
        raise ValueError('InvalidBranches: at least one branch is required.')
    check_branch_names(branches)
    tolerance = background.tolerance
    if abs(mesh.plane_coordinate-background.z_metal) > tolerance:
        raise ValueError('MeshNotOnMetalPlane: the mesh must lie at '
                         'background.z_metal.')
    timings = {}
    start = time.perf_counter()
    modes = enumerate_cavity_modes(background.dim_x, background.dim_y,
                                   m_max, n_max)
    modal = prepare_modal_background(background, modes)
    projection = prepare_metal_projection(
        mesh, modes, num_threads, integration_method, integration_order,
        phase_threshold)
    timings['projection_seconds'] = time.perf_counter()-start
    start = time.perf_counter()
    terminals = select_terminal_faces(mesh, branches,
                                      maximum_terminal_distance)
    A_l = branch_incidence(mesh.num_faces, terminals)
    charge = prepare_charge_projection(mesh, modes, A_l, num_threads)
    timings['charge_seconds'] = time.perf_counter()-start
    start = time.perf_counter()
    direct = prepare_static_direct(mesh, num_threads, extra_incidence=A_l)
    timings['static_direct_seconds'] = time.perf_counter()-start
    start = time.perf_counter()
    images = prepare_static_images(
        mesh, background.dim_x, background.dim_y, 'electric', num_threads,
        image_tolerance, extra_incidence=A_l)
    timings['static_images_seconds'] = time.perf_counter()-start
    start = time.perf_counter()
    static = combine_static(direct, images, num_threads)
    del direct, images
    timings['static_combine_seconds'] = time.perf_counter()-start
    return MetalPrepared(mesh=mesh, background=background, branches=branches,
                         modal=modal, projection=projection,
                         terminals=terminals, A_l=A_l, charge=charge,
                         static=static, num_threads=num_threads,
                         timings=timings)


def assemble_metal_system(prepared, frequency, timings=None):
    """System matrix (Fortran order, symmetric) and right-hand side
    [0; V_s] of the metal problem at one frequency. timings: dict that
    receives the times of the steps (assembly.ASSEMBLY_TIMINGS)."""
    watch = Stopwatch(timings)
    N, Nb = prepared.num_bases, prepared.num_branches
    modes = prepared.modal.modes
    R_TE, R_TM = modal_impedance_remainder(prepared.modal, frequency)
    watch.lap('modal_weights_seconds')
    Z = np.empty((N+Nb, N+Nb), dtype=np.complex128, order='F')
    # RWG block: modal congruence, then the static terms.
    modal_congruence_into(Z[:N, :N], prepared.projection.rows,
                          np.concatenate([modes.alpha*R_TE,
                                          modes.alpha*R_TM]))
    watch.lap('modal_congruence_seconds')
    a, b = static_factors(prepared.modal, frequency)
    add_static(Z[:N, :N], prepared.static, a, b, prepared.num_threads)
    watch.lap('static_seconds')
    # Branch columns of the charge block: modal remainder + static.
    columns = _charge_columns(prepared.charge.full, modes, R_TE, R_TM,
                              np.arange(N, N+Nb))
    columns += a*prepared.static.C
    Z[:N, N:] = columns[:N]
    Z[N:, :N] = columns[:N].T
    Z[N:, N:] = 0.5*(columns[N:]+columns[N:].T)
    Z[N:, N:] += np.diag(series_impedance(prepared.branches, frequency))
    watch.lap('branch_seconds')
    symmetrize_in_place(Z, prepared.num_threads)
    watch.lap('symmetrize_seconds')
    rhs = np.concatenate([np.zeros(N, dtype=np.complex128),
                          np.array([b.source_voltage for b in
                                    prepared.branches], dtype=np.complex128)])
    watch.lap('branch_seconds')
    return Z, rhs


def _charge_columns(projection, modes, R_TE, R_TM, columns,
                    mode_block_size=64):
    """Columns of the modal charge block, weights alpha (R_TM - R_TE)/kt^2
    (port of assemble_Ztri_charge_incidence_columns)."""
    Z = np.zeros((projection.shape[0], columns.size), dtype=np.complex128)
    for first in range(0, modes.num_modes, mode_block_size):
        block = slice(first, min(first+mode_block_size, modes.num_modes))
        kt2 = modes.kx[block]**2+modes.ky[block]**2
        weights = modes.alpha[block]*(R_TM[block]-R_TE[block])/kt2
        projected = projection[:, block]
        Z += projected @ (weights[:, None]*projected[columns].T)
    return Z


def solve_metal(prepared, frequency, port_branches=None,
                reconstruct_current=True, diagnostic_level=1):
    """Solve the metal problem at one frequency (dense LU).

    port_branches: names or 0-based indices of branches; also returns the
    port admittance matrix Y (Y[i, j] = branch current of port i with 1 V
    on port j alone, the sources off, the series elements kept).
    diagnostic_level:
    0 none (LU in place), 1 relative residual, 2 also reciprocal condition
    number (1-norm) and symmetry error.
    """
    if diagnostic_level not in (0, 1, 2):
        raise ValueError('InvalidDiagnosticLevel: diagnostic_level must be '
                         '0, 1 or 2.')
    timings = dict.fromkeys(ASSEMBLY_TIMINGS+SOLVE_TIMINGS, 0.0)
    start = time.perf_counter()
    Z, rhs = assemble_metal_system(prepared, frequency, timings)
    timings['assembly_seconds'] = time.perf_counter()-start
    N, Nb = prepared.num_bases, prepared.num_branches
    port_ids = (None if port_branches is None
                else _port_indices(prepared.branches, port_branches))
    source_voltage = rhs[N:]
    source_ids = np.flatnonzero(source_voltage != 0)
    if source_ids.size == 0 and port_ids is None:
        raise ValueError('NoExcitation: no branch has a source voltage and '
                         'no port is requested.')
    symmetry_error = reciprocal_condition = float('nan')
    watch = Stopwatch(timings)
    if diagnostic_level >= 2:
        norm_1 = np.linalg.norm(Z, 1)
        symmetry_error = float(np.linalg.norm(Z-Z.T)
                               / max(np.linalg.norm(Z), np.finfo(float).tiny))
    watch.lap('diagnostics_seconds')
    start = time.perf_counter()
    lu, pivots = scipy.linalg.lu_factor(Z, overwrite_a=diagnostic_level == 0,
                                        check_finite=False)
    watch.lap('factorization_seconds')
    right = rhs[:, None]
    if port_ids is not None:
        unit = np.zeros((rhs.size, port_ids.size), dtype=np.complex128)
        unit[N+port_ids, np.arange(port_ids.size)] = 1
        right = np.column_stack([rhs, unit])
    columns = scipy.linalg.lu_solve((lu, pivots), right, check_finite=False)
    watch.lap('substitution_seconds')
    timings['solve_seconds'] = time.perf_counter()-start
    solution = columns[:, 0]
    port_admittance = (columns[N+port_ids, 1:] if port_ids is not None
                       else None)
    if diagnostic_level >= 2:
        reciprocal_condition = float(scipy.linalg.lapack.zgecon(
            lu, norm_1, norm='1')[0])
    del lu
    relative_residual = float('nan')
    if diagnostic_level >= 1:
        relative_residual = float(np.linalg.norm(Z @ solution-rhs)
                                  / max(np.linalg.norm(rhs),
                                        np.finfo(float).tiny))
    del Z
    watch.lap('diagnostics_seconds')
    branch_current = solution[N:]
    branch_voltage = source_voltage-series_impedance(
        prepared.branches, frequency)*branch_current
    result = MetalSolution(
        frequency=float(frequency), rwg_electric_current=solution[:N],
        branch_current=branch_current, branch_voltage=branch_voltage,
        source_branch_ids=source_ids,
        input_impedance=source_voltage[source_ids]/branch_current[source_ids],
        port_admittance=port_admittance, relative_residual=relative_residual,
        reciprocal_condition=reciprocal_condition,
        symmetry_error=symmetry_error, timings=timings)
    if reconstruct_current:
        (result.electric_current_density,
         result.electric_current_density_norm,
         result.face_centres) = reconstruct_face_density(prepared.mesh,
                                                         solution[:N])
    return result


def _port_indices(branches, port_branches):
    names = [b.name for b in branches]
    ids = np.array([names.index(p) if isinstance(p, str) else int(p)
                    for p in port_branches], dtype=np.int64)
    if ids.size == 0 or np.unique(ids).size != ids.size or np.any(
            (ids < 0) | (ids >= len(branches))):
        raise ValueError('InvalidPorts: port_branches must name distinct '
                         'branches.')
    return ids
