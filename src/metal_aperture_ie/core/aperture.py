"""Aperture solver (magnetic current in the slots of the metallization), at
one frequency.

prepare_aperture collects everything that does not depend on the frequency
(modes, RWG-mode projections, voltage functionals, direct and image static
kernels with the magnetic parities, combined); solve_aperture solves one
frequency with that preparation, so that a frequency sweep is a loop over
solve_aperture with identical results.

System (with the voltage functionals of the package convention; unknowns:
magnetic RWG coefficients c, branch currents i):

    [ K      -Q   ] [c]   [ 0   ]
    [ -Q^T   -Z_l ] [i] = [ -V_s]

K = modal (weights Y - Y_inf, one congruence of the TE/TM rows) + s
(s_int/(j omega) S + j omega L), with the duality scale s = 2 (eps_below +
eps_above)/mu0 and s_int = 2 eps0/(eps_below + eps_above); Q holds the
voltage functionals of the branches and Z_l their series impedances. Each
branch obeys Q^T c + Z_l i = V_s with Q^T c = phi_end - phi_start: the end
terminal is '+', the branch current flows through the element from start
to end (it enters the field problem at the end terminal), as in the metal
solver. With the opposite sign (start = '+', current injected at the
start terminal) the same branch would describe the mirrored circuit: c
changes sign, i is the same. Two uses: series branches (segment
functionals), or a single
rectangular voltage port (functional q of the rectangle, an ideal source
branch with Z_l = 0 from y = ymin to y = ymax). The system is complex
symmetric (symmetrized once) and solved by dense LU.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg

from . import kernels
from .assembly import (ASSEMBLY_TIMINGS, SOLVE_TIMINGS, Stopwatch,
                       modal_congruence_into, symmetrize_in_place)
from .cavity import (enumerate_cavity_modes, modal_admittance_remainder,
                     prepare_modal_background)
from .constants import DEFAULT_MODE_CUTOFF, EPS0, MU0
from .excitation import (LumpedBranch, branch_voltage_functionals,
                         check_branch_names, port_voltage_functional,
                         series_impedance, validate_port_patch)
from .fields import reconstruct_face_density
from .projection import prepare_aperture_projection
from .static_direct import prepare_static_direct
from .static_images import add_static, combine_static, prepare_static_images

__all__ = ['AperturePrepared', 'ApertureSolution', 'prepare_aperture',
           'assemble_aperture_system', 'solve_aperture']

#: Name of the internal branch of a rectangular voltage port.
PORT_BRANCH = 'port'


@dataclass
class AperturePrepared:
    """Frequency-independent data of an aperture problem."""
    mesh: object
    background: object
    branches: tuple             # series branches, or the internal port branch
    port_rectangle: object      # None, or (xmin, xmax, ymin, ymax)
    modal: object               # ModalBackground
    projection: object          # ApertureProjection (TE/TM rows)
    Q: np.ndarray               # voltage functionals, N-by-Nb
    functional_info: object     # BranchFunctionalInfo list or PortPatchInfo
    static: object              # StaticCombined (magnetic parities)
    num_threads: int
    timings: dict = field(default_factory=dict)

    @property
    def num_bases(self):
        return self.mesh.num_active_edges

    @property
    def num_branches(self):
        return len(self.branches)


@dataclass
class ApertureSolution:
    frequency: float
    # Magnetic RWG coefficients [V] (orientation sigma; M = sum c_k f_k,
    # E = z x M in the apertures).
    rwg_magnetic_current: np.ndarray
    # Current of every branch [A], through the element from start to end
    # (it enters the field problem at the end terminal).
    branch_current: np.ndarray
    # Voltage of every branch [V], phi_end - phi_start = Q^T c
    # (= V_s - Z_l i).
    branch_voltage: np.ndarray
    source_branch_ids: np.ndarray      # zero-based positions in branches
    input_impedance: np.ndarray        # V_s / branch current, source branches
    # P-by-P admittance of the port branches (series elements included):
    # Y[i, j] = branch current of port i with 1 V on port j alone.
    port_admittance: object = None
    magnetic_current_density: object = None     # Nface-by-3 at the centres
    magnetic_current_density_norm: object = None
    face_centres: object = None
    relative_residual: float = float('nan')
    reciprocal_condition: float = float('nan')
    symmetry_error: float = float('nan')
    timings: dict = field(default_factory=dict)


def prepare_aperture(mesh, background, branches=None, port_rectangle=None,
                     port_voltage=1.0, m_max=DEFAULT_MODE_CUTOFF,
                     n_max=DEFAULT_MODE_CUTOFF, num_threads=None,
                     integration_method='hybrid_analytic',
                     integration_order=12, phase_threshold=1.0,
                     image_tolerance=1e-8,
                     port_tolerance=0.5e-9):
    """Frequency-independent preparation of the aperture solver.

    mesh: TriMesh of the apertures (slots) at background.z_metal. Exactly
    one excitation: branches (LumpedBranch list; every branch must cross
    the aperture) or port_rectangle = (xmin, xmax, ymin, ymax), a voltage
    port of port_voltage [V] across the y-directed gap, meshed by two faces
    (validate_port_patch with port_tolerance [m]). num_threads: None (all
    the CPUs available to the process) or a positive integer, used by every
    kernel and thread pool.
    """
    num_threads = kernels.resolve_num_threads(num_threads)
    if (branches is None) == (port_rectangle is None):
        raise ValueError('InvalidExcitation: give either branches or '
                         'port_rectangle.')
    tolerance = background.tolerance
    if abs(mesh.plane_coordinate-background.z_metal) > tolerance:
        raise ValueError('MeshNotOnMetalPlane: the mesh must lie at '
                         'background.z_metal.')
    if mesh.num_wall_edges > 0:
        raise ValueError('WallEdges: the aperture mesh has no RWGs on the '
                         'side walls (build it without wall_box).')
    timings = {}
    start = time.perf_counter()
    if port_rectangle is not None:
        info = validate_port_patch(mesh, port_rectangle, port_tolerance)
        rectangle = info.rectangle
        x = 0.5*(rectangle[0]+rectangle[1])
        branches = (LumpedBranch(PORT_BRANCH, (x, rectangle[2]),
                                 (x, rectangle[3]),
                                 source_voltage=port_voltage, role='port'),)
        Q = port_voltage_functional(mesh, rectangle)[:, None]
        if not np.any(Q):
            raise ValueError('ZeroFunctional: the port functional is zero.')
        port_rectangle = tuple(float(v) for v in rectangle)
    else:
        branches = tuple(branches)
        if not branches:
            raise ValueError('InvalidBranches: at least one branch is '
                             'required.')
        check_branch_names(branches)
        Q, info = branch_voltage_functionals(mesh, branches)
    timings['functional_seconds'] = time.perf_counter()-start
    start = time.perf_counter()
    modes = enumerate_cavity_modes(background.dim_x, background.dim_y,
                                   m_max, n_max)
    modal = prepare_modal_background(background, modes)
    projection = prepare_aperture_projection(
        mesh, modes, num_threads, integration_method, integration_order,
        phase_threshold)
    timings['projection_seconds'] = time.perf_counter()-start
    start = time.perf_counter()
    direct = prepare_static_direct(mesh, num_threads)
    timings['static_direct_seconds'] = time.perf_counter()-start
    start = time.perf_counter()
    images = prepare_static_images(mesh, background.dim_x, background.dim_y,
                                   'magnetic', num_threads, image_tolerance)
    timings['static_images_seconds'] = time.perf_counter()-start
    start = time.perf_counter()
    static = combine_static(direct, images, num_threads)
    del direct, images
    timings['static_combine_seconds'] = time.perf_counter()-start
    return AperturePrepared(mesh=mesh, background=background,
                            branches=branches, port_rectangle=port_rectangle,
                            modal=modal, projection=projection, Q=Q,
                            functional_info=info, static=static,
                            num_threads=num_threads, timings=timings)


def _static_scales(modal, frequency):
    """(a, b) of K += a S + b L: s s_int/(j omega) and s j omega."""
    omega = 2*np.pi*frequency
    interface_scale = 2*EPS0/(modal.eps_below+modal.eps_above)
    static_scale = 2*(modal.eps_below+modal.eps_above)/MU0
    return (static_scale*interface_scale/(1j*omega),
            static_scale*1j*omega)


def assemble_aperture_system(prepared, frequency, timings=None):
    """System matrix (Fortran order, symmetric) and right-hand side
    [0; -V_s] of the aperture problem at one frequency. timings: dict that
    receives the times of the steps (assembly.ASSEMBLY_TIMINGS)."""
    watch = Stopwatch(timings)
    N, Nb = prepared.num_bases, prepared.num_branches
    modes = prepared.modal.modes
    Y_TE, Y_TM = modal_admittance_remainder(prepared.modal, frequency)
    watch.lap('modal_weights_seconds')
    K = np.empty((N+Nb, N+Nb), dtype=np.complex128, order='F')
    # Field block: rows TE (every mode), then TM (m, n >= 1).
    modal_congruence_into(K[:N, :N], prepared.projection.rows,
                          np.concatenate([Y_TE, Y_TM[modes.is_tm]]))
    watch.lap('modal_congruence_seconds')
    a, b = _static_scales(prepared.modal, frequency)
    add_static(K[:N, :N], prepared.static, a, b, prepared.num_threads)
    watch.lap('static_seconds')
    K[:N, N:] = -prepared.Q
    K[N:, :N] = -prepared.Q.T
    K[N:, N:] = -np.diag(series_impedance(prepared.branches, frequency))
    watch.lap('branch_seconds')
    symmetrize_in_place(K, prepared.num_threads)
    watch.lap('symmetrize_seconds')
    rhs = np.concatenate([np.zeros(N, dtype=np.complex128),
                          -np.array([b.source_voltage for b in
                                     prepared.branches],
                                    dtype=np.complex128)])
    watch.lap('branch_seconds')
    return K, rhs


def solve_aperture(prepared, frequency, port_branches=None,
                   reconstruct_current=True, diagnostic_level=1):
    """Solve the aperture problem at one frequency (dense LU).

    port_branches (series branches only): names or 0-based indices of
    branches; also returns the port admittance matrix Y (Y[i, j] = branch
    current of port i with 1 V on port j alone, the sources off, the
    series elements kept). diagnostic_level: 0 none (LU in place), 1
    relative residual, 2 also reciprocal condition number (1-norm) and
    symmetry error.
    """
    if diagnostic_level not in (0, 1, 2):
        raise ValueError('InvalidDiagnosticLevel: diagnostic_level must be '
                         '0, 1 or 2.')
    if port_branches is not None and prepared.port_rectangle is not None:
        raise ValueError('InvalidPorts: port_branches needs series branches '
                         '(the rectangular port is a single port).')
    timings = dict.fromkeys(ASSEMBLY_TIMINGS+SOLVE_TIMINGS, 0.0)
    start = time.perf_counter()
    K, rhs = assemble_aperture_system(prepared, frequency, timings)
    timings['assembly_seconds'] = time.perf_counter()-start
    N = prepared.num_bases
    port_ids = (None if port_branches is None
                else _port_indices(prepared.branches, port_branches))
    source_voltage = -rhs[N:]
    source_ids = np.flatnonzero(source_voltage != 0)
    if source_ids.size == 0 and port_ids is None:
        raise ValueError('NoExcitation: no branch has a source voltage and '
                         'no port is requested.')
    symmetry_error = reciprocal_condition = float('nan')
    watch = Stopwatch(timings)
    if diagnostic_level >= 2:
        norm_1 = np.linalg.norm(K, 1)
        symmetry_error = float(np.linalg.norm(K-K.T)
                               / max(np.linalg.norm(K), np.finfo(float).tiny))
    watch.lap('diagnostics_seconds')
    start = time.perf_counter()
    lu, pivots = scipy.linalg.lu_factor(K, overwrite_a=diagnostic_level == 0,
                                        check_finite=False)
    watch.lap('factorization_seconds')
    right = rhs[:, None]
    if port_ids is not None:
        unit = np.zeros((rhs.size, port_ids.size), dtype=np.complex128)
        unit[N+port_ids, np.arange(port_ids.size)] = -1     # -V_s = -1 V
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
        relative_residual = float(np.linalg.norm(K @ solution-rhs)
                                  / max(np.linalg.norm(rhs),
                                        np.finfo(float).tiny))
    del K
    watch.lap('diagnostics_seconds')
    coefficients = solution[:N]
    branch_current = solution[N:]
    result = ApertureSolution(
        frequency=float(frequency), rwg_magnetic_current=coefficients,
        branch_current=branch_current,
        branch_voltage=prepared.Q.T @ coefficients,
        source_branch_ids=source_ids,
        input_impedance=source_voltage[source_ids]/branch_current[source_ids],
        port_admittance=port_admittance, relative_residual=relative_residual,
        reciprocal_condition=reciprocal_condition,
        symmetry_error=symmetry_error, timings=timings)
    if reconstruct_current:
        (result.magnetic_current_density,
         result.magnetic_current_density_norm,
         result.face_centres) = reconstruct_face_density(prepared.mesh,
                                                         coefficients)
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
