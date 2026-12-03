"""Real-rational fit of a port admittance matrix (one or several ports).

The model, with one set of poles for all the entries,

    Y(s) ~ D + s E + sum_k R_k/(s - p_k),    R_k = R_k^T  P-by-P,  s = j omega,

has real poles or complex-conjugate pairs, so it is the admittance of a
real network. The poles are the natural frequencies of the structure with
the ports as in the response, the same in every entry: a mode that is weak
in an entry (an off-diagonal one) is located by the entries where it is
strong. A one-port response is the case P = 1.

:func:`vector_fit` relocates the poles with one relaxed sigma(s) for the
P(P+1)/2 entries of the upper triangle of Y (fast vector fitting: the
least-squares problem of each entry is reduced by QR to the rows of the
sigma unknowns; Gustavsen and Semlyen 1999, Gustavsen 2006, Deschrijver et
al. 2008); unstable poles are flipped to the left half-plane at every
iteration. The residues of every entry are then identified with the common
poles. :func:`fit_rational` picks the smallest order that reproduces
held-out samples. :meth:`RationalModel.residue_ratio` gives
sigma_2/sigma_1 of every residue matrix (rank 1 for an isolated mode,
R_k = r_k a_k a_k^T) and :meth:`RationalModel.passivity_margin` the
smallest eigenvalue of the Hermitian part of Y on a grid.

:func:`enforce_passivity` perturbs the residues and D (first-order
constraints on the negative eigenvalues of Re Y, exact least-distance
solution) with the smallest change at the samples, Re Y_ij relative to
|Re Y_ij|. When Re Y of the solver is singular (a lossless direction, for
example a junction with Q ~ 1e7), the fit error alone can exceed the
conductance seen by that direction and no small correction exists.
"""

from dataclasses import dataclass, replace

import numpy as np
import scipy.linalg
import scipy.optimize

from .ports import PortResponse

__all__ = ['RationalModel', 'PassivityReport', 'vector_fit',
           'fit_rational', 'enforce_passivity']


@dataclass(frozen=True)
class RationalModel:
    """Y(s) = D + s E + sum_k R_k/(s - p_k) of a symmetric P-by-P matrix.

    poles holds the real poles and the upper member (Im > 0) of each
    complex pair [rad/s], residues the matching K-by-P-by-P matrices; the
    conjugate members are implied. band: (f_min, f_max) of the fitted
    samples [Hz]; ports: the port names of the response.
    """
    poles: np.ndarray            # K, rad/s
    residues: np.ndarray         # K-by-P-by-P
    D: np.ndarray                # P-by-P, real [S]
    E: np.ndarray                # P-by-P, real [F]
    band: tuple                  # Hz
    ports: tuple
    rms_error: float = float('nan')         # worst entry, on the samples
    validation_error: float = float('nan')  # worst entry, held-out samples
    iterations: int = 0

    @property
    def num_ports(self):
        return self.D.shape[0]

    def __call__(self, frequency):
        """Y(j 2 pi f), shape (frequency shape)-by-P-by-P [S]."""
        s = 2j*np.pi*np.asarray(frequency, dtype=np.float64)
        return self.evaluate_s(s)

    def _sum(self, s, power):
        """sum_k R_k/(s - p_k)^power (+ conjugates), F-by-P-by-P."""
        complex_ = self.poles.imag != 0
        a = 1/(s[:, None]-self.poles[None, :])**power
        b = 1/(s[:, None]-np.conj(self.poles[complex_])[None, :])**power
        return (np.einsum('fk,kij->fij', a, self.residues)
                + np.einsum('fk,kij->fij', b,
                            self.residues[complex_].conj()))

    def evaluate_s(self, s):
        """Y at complex s [rad/s], shape (s shape)-by-P-by-P."""
        s = np.asarray(s, dtype=np.complex128)
        flat = s.reshape(-1)
        value = self.D+flat[:, None, None]*self.E+self._sum(flat, 1)
        return value.reshape(s.shape+self.D.shape)

    def derivative_s(self, s):
        """dY/ds at complex s, shape (s shape)-by-P-by-P."""
        s = np.asarray(s, dtype=np.complex128)
        flat = s.reshape(-1)
        value = self.E-self._sum(flat, 2)
        return value.reshape(s.shape+self.D.shape)

    def block(self, ports):
        """The model of the ports given (names or indices, in that order):
        the same poles, the block of every matrix."""
        names = list(self.ports)
        ids = np.array([names.index(p) if isinstance(p, str) else int(p)
                        for p in ports], dtype=np.int64)
        if ids.size == 0 or np.unique(ids).size != ids.size or np.any(
                (ids < 0) | (ids >= self.num_ports)):
            raise ValueError('InvalidPorts: give distinct ports of the '
                             'model.')
        rows, columns = ids[:, None], ids[None, :]
        return replace(self, residues=self.residues[:, rows, columns],
                       D=self.D[rows, columns], E=self.E[rows, columns],
                       ports=tuple(self.ports[i] for i in ids))

    def residue_ratio(self):
        """sigma_2/sigma_1 of every residue matrix (0 for rank 1)."""
        values = np.linalg.svd(self.residues, compute_uv=False)
        if values.shape[-1] < 2:
            return np.zeros(self.poles.size)
        return values[:, 1]/np.maximum(values[:, 0], np.finfo(float).tiny)

    def passivity_margin(self, frequency):
        """Smallest eigenvalue of (Y + Y^H)/2 on the grid, relative to the
        largest |Y| there (negative: not passive)."""
        Y = self(frequency)
        hermitian = 0.5*(Y+np.conj(np.swapaxes(Y, -1, -2)))
        return float(np.linalg.eigvalsh(hermitian).min()/np.abs(Y).max())


# --- vector fitting ---------------------------------------------------------

def _initial_poles(f_normalized, num_poles):
    """Complex pairs spread over the band with weak damping (+1 real)."""
    pairs = num_poles//2
    beta = np.linspace(f_normalized.min(), f_normalized.max(), max(pairs, 1))
    poles = [complex(-b/100, b) for b in beta[:pairs]]
    if num_poles % 2:
        poles.append(complex(-f_normalized.mean(), 0))
    return np.array(poles, dtype=np.complex128)


def _basis(s, poles):
    """Real basis of sum_k r_k/(s - p_k) (+ conjugates), one column per
    real unknown: real pole -> 1/(s-p); pair -> 1/(s-p)+1/(s-p*) and
    j/(s-p)-j/(s-p*)."""
    columns = []
    for p in poles:
        if p.imag == 0:
            columns.append(1/(s-p.real))
        else:
            a, b = 1/(s-p), 1/(s-np.conj(p))
            columns.extend([a+b, 1j*a-1j*b])
    return (np.column_stack(columns) if columns
            else np.zeros((s.size, 0), dtype=np.complex128))


def _sigma_zeros(poles, c_sigma, d_sigma):
    """Zeros of sigma(s) = d~ + sum c_k (real basis of _basis), as stable
    poles (real ones and the upper member of each pair)."""
    n = c_sigma.size
    if abs(d_sigma) < 1e-8:
        d_sigma = np.sign(d_sigma)*1e-8 if d_sigma != 0 else 1e-8
    # Real state-space of sigma; its zeros are eig(A - b c / d~).
    A_ss = np.zeros((n, n))
    b = np.zeros(n)
    k = 0
    for p in poles:
        if p.imag == 0:
            A_ss[k, k] = p.real
            b[k] = 1
            k += 1
        else:
            A_ss[k:k+2, k:k+2] = [[p.real, p.imag], [-p.imag, p.real]]
            b[k:k+2] = [2, 0]
            k += 2
    zeros = np.linalg.eigvals(A_ss-np.outer(b, c_sigma)/d_sigma)
    # Stable poles; keep one member of each pair (Im > 0) plus real ones.
    zeros = np.where(zeros.real > 0, -zeros.real+1j*zeros.imag, zeros)
    tol = 1e-10*np.max(np.abs(zeros))
    real = zeros[np.abs(zeros.imag) <= tol].real
    upper = zeros[zeros.imag > tol]
    return np.concatenate([real.astype(np.complex128), upper])


def _identify_residues(s, H, w, poles, include_e):
    """Residues, d and e of one entry H with the poles given (weighted
    least squares, real unknowns)."""
    Phi = _basis(s, poles)
    columns = [Phi, np.ones((s.size, 1))]
    if include_e:
        columns.append(s[:, None])
    A = w[:, None]*np.hstack(columns)
    rhs = w*H
    A = np.vstack([A.real, A.imag])
    rhs = np.concatenate([rhs.real, rhs.imag])
    column_norms = np.linalg.norm(A, axis=0)
    column_norms[column_norms == 0] = 1
    x = np.linalg.lstsq(A/column_norms, rhs, rcond=None)[0]/column_norms
    residues, k = [], 0
    for p in poles:
        if p.imag == 0:
            residues.append(complex(x[k]))
            k += 1
        else:
            residues.append(complex(x[k], x[k+1]))
            k += 2
    d = float(x[k])
    e = float(x[k+1]) if include_e else 0.0
    return np.array(residues, dtype=np.complex128), d, e


def _relative_rms(candidate, reference):
    return float(np.sqrt(np.mean(np.abs((candidate-reference)/reference)**2)))


def _upper_entries(response):
    """Samples and (i, j) pairs of the upper triangle of a PortResponse."""
    if not isinstance(response, PortResponse):
        raise TypeError('response must be a PortResponse (see '
                        'from_admittance and from_impedance for samples).')
    rows, columns = np.triu_indices(response.num_ports)
    return (response.frequencies, response.admittance,
            list(zip(rows, columns)))


def _weights(H, weight):
    if weight == 'relative':
        return 1/np.maximum(np.abs(H), 1e-14*np.abs(H).max())
    if weight == 'uniform':
        return np.full(H.shape, 1/np.abs(H).max())
    raise ValueError("InvalidWeight: weight must be 'relative' or "
                     "'uniform'.")


def _relocate_common_poles(s, entries, weights, poles, include_e):
    """One relaxed iteration with sigma common to all the entries."""
    Phi = _basis(s, poles)
    n = Phi.shape[1]
    own = [Phi, np.ones((s.size, 1))]
    if include_e:
        own.append(s[:, None])
    own = np.hstack(own)
    sigma = np.hstack([Phi, np.ones((s.size, 1))])
    blocks = []
    for H, w in zip(entries, weights):
        A = w[:, None]*np.hstack([own, -H[:, None]*sigma])
        A = np.vstack([A.real, A.imag])
        R = np.linalg.qr(A, mode='r')
        blocks.append(R[own.shape[1]:, own.shape[1]:])
    A = np.vstack(blocks)
    # Relaxation (Gustavsen 2006): Re sum_k sigma(s_k) = number of samples,
    # weighted as the equations of all the entries together.
    total = len(entries)*s.size
    relax = sigma.real.sum(axis=0)/s.size
    scale = np.linalg.norm(A)/np.sqrt(A.shape[0])
    A = np.vstack([A, np.sqrt(total)*scale*relax])
    rhs = np.zeros(A.shape[0])
    rhs[-1] = np.sqrt(total)*scale
    column_norms = np.linalg.norm(A, axis=0)
    column_norms[column_norms == 0] = 1
    x = np.linalg.lstsq(A/column_norms, rhs, rcond=None)[0]/column_norms
    return _sigma_zeros(poles, x[:n], x[n])


def _worst_entry_error(candidate, reference, pairs):
    return max(_relative_rms(candidate[:, i, j], reference[:, i, j])
               for i, j in pairs)


def vector_fit(response, num_poles, weight='relative', iterations=20,
               include_e=True, initial_poles=None):
    """Common-pole real-rational fit of a PortResponse with num_poles poles.

    num_poles counts every pole (a complex pair counts 2). The upper
    triangle of the admittance is fitted. weight: 'relative' (1/|Y_ij|
    entry by entry, so that small entries are fitted to the same relative
    accuracy as the large ones) or 'uniform'. initial_poles [rad/s]:
    starting poles (default: pairs spread over the band). Returns a
    RationalModel; rms_error is the worst relative rms error of an entry
    on the samples.
    """
    f, Y, pairs = _upper_entries(response)
    if not np.all(np.isfinite(Y)):
        raise ValueError('InvalidAdmittance: the samples must be finite '
                         '(points not solved yet?).')
    if int(num_poles) != num_poles or num_poles < 0:
        raise ValueError('InvalidOrder: num_poles must be a nonnegative '
                         'integer.')
    if f.size < 2 or f.size < num_poles+1+int(include_e):
        raise ValueError('TooFewSamples: not enough samples for the '
                         'requested order.')
    scale = 2*np.pi*f.max()                  # s is fitted as s/scale
    s = 2j*np.pi*f/scale
    entries = [Y[:, i, j] for i, j in pairs]
    weights = [_weights(H, weight) for H in entries]

    poles = (_initial_poles(f/f.max(), num_poles) if initial_poles is None
             else np.asarray(initial_poles, dtype=np.complex128)/scale)
    performed = 0
    for performed in range(1, iterations+1):
        if num_poles == 0:
            break
        new_poles = _relocate_common_poles(s, entries, weights, poles,
                                           include_e)
        # A pair may split into two real poles: then the lists differ.
        change = (np.max(np.abs(np.sort_complex(new_poles)
                                - np.sort_complex(poles))
                         / np.maximum(np.abs(poles), 1e-12))
                  if new_poles.size == poles.size else np.inf)
        poles = new_poles
        if change < 1e-12:
            break
    size = Y.shape[1]
    residues = np.zeros((poles.size, size, size), dtype=np.complex128)
    D = np.zeros((size, size))
    E = np.zeros((size, size))
    for (i, j), H, w in zip(pairs, entries, weights):
        r, d, e = _identify_residues(s, H, w, poles, include_e)
        residues[:, i, j] = residues[:, j, i] = r
        D[i, j] = D[j, i] = d
        E[i, j] = E[j, i] = e
    model = RationalModel(poles=poles*scale, residues=residues*scale, D=D,
                          E=E/scale, band=(f.min(), f.max()),
                          ports=response.ports, iterations=performed)
    return replace(model, rms_error=_worst_entry_error(model(f), Y, pairs))


def _sorted(response):
    """The response with its samples sorted by frequency."""
    order = np.argsort(response.frequencies)
    return PortResponse(response.frequencies[order],
                        response.admittance[order], response.ports,
                        response.series_impedance[order])


def _subset(response, rows):
    return PortResponse(response.frequencies[rows], response.admittance[rows],
                        response.ports, response.series_impedance[rows])


def fit_rational(response, max_poles=24, tolerance=1e-6, weight='relative',
                 iterations=20, min_poles=0):
    """Smallest-order fit that reproduces held-out samples.

    The samples, sorted by frequency, are split into even-indexed ones
    (fitted with min_poles, min_poles + 2, ... max_poles poles) and
    odd-indexed ones (checked, worst entry); the first order whose
    held-out relative rms error is at most tolerance (or the best one) is
    fitted again on all the samples. validation_error is that held-out
    error.

    A constant loss tangent gives G ~ omega, which no real-rational
    function reproduces exactly: the error then decreases slowly with the
    order instead of dropping to rounding. The default tolerance 1e-6 on
    |Y| keeps G (~|Y|/Q) within about 1e-4 for Q ~ 200.
    """
    response = _sorted(response)
    train, test = slice(0, None, 2), slice(1, None, 2)
    training, held_out = _subset(response, train), _subset(response, test)
    pairs = _upper_entries(response)[2]
    best = None
    for num_poles in range(min_poles, max_poles+1, 2):
        if training.frequencies.size < num_poles+2:
            break
        trial = vector_fit(training, num_poles, weight=weight,
                           iterations=iterations)
        error = _worst_entry_error(trial(held_out.frequencies),
                                   held_out.admittance, pairs)
        if best is None or error < best[1]:
            best = (num_poles, error)
        if error <= tolerance:
            break
    if best is None:
        raise ValueError('TooFewSamples: not enough samples for min_poles.')
    model = vector_fit(response, best[0], weight=weight,
                       iterations=iterations)
    return replace(model, validation_error=best[1])


# --- passivity --------------------------------------------------------------

@dataclass(frozen=True)
class PassivityReport:
    margin_before: float       # passivity_margin on the grid
    margin_after: float
    iterations: int
    sample_change: float       # largest |Delta Y_ij|/|Y_ij| at the samples
    conductance_change: float  # largest |Delta Re Y_ij|/|Re Y_ij| there


def enforce_passivity(model, response, grid=None, iterations=10,
                      constraint_points=60):
    """Passive copy of model by perturbation of the residues and of D.

    The change of the model at the samples of response is minimized, Re
    Y_ij relative to |Re Y_ij| and Im Y_ij relative to |Y_ij|, so that
    small conductances (a high-Q junction port) are kept; subject to
    v^T Re Y(omega) v >= 0 for the eigenvectors v of the negative
    eigenvalues of Re Y (first-order, Gustavsen and Semlyen 2001) at the
    grid points where Re Y is not positive semidefinite (default: 4001
    points in model.band; at most constraint_points per iteration, the
    deepest). Repeated until no violation is left on the grid. Returns
    (model, PassivityReport).
    """
    f, Y, pairs = _upper_entries(response)
    grid = (np.linspace(*model.band, 4001) if grid is None
            else np.asarray(grid, dtype=np.float64))
    s = 2j*np.pi*f
    Phi = np.hstack([_basis(s, model.poles), np.ones((f.size, 1))])
    n = Phi.shape[1]
    floor = 1e-14*np.abs(Y).max()
    rows = []
    for i, j in pairs:
        H = Y[:, i, j]
        w_re = 1/np.maximum(np.abs(H.real), floor)
        w_im = 1/np.maximum(np.abs(H), floor)
        rows.append(np.vstack([w_re[:, None]*Phi.real,
                               w_im[:, None]*Phi.imag]))
    # Block-diagonal objective: one block of n unknowns per entry.
    M = np.zeros((sum(r.shape[0] for r in rows), n*len(pairs)))
    r0 = 0
    for k, block in enumerate(rows):
        M[r0:r0+block.shape[0], k*n:(k+1)*n] = block
        r0 += block.shape[0]
    norms = np.linalg.norm(M, axis=0)
    norms[norms == 0] = 1
    # min ||M y||^2 s.t. B y >= b becomes, with M/norms = Q R and z = R y,
    # the least-distance problem min ||z|| s.t. B R^-1 z >= b.
    R = np.linalg.qr(M/norms, mode='r')

    def unknowns(m):
        x = []
        for i, j in pairs:
            for p, r in zip(m.poles, m.residues[:, i, j]):
                x.extend([r.real] if p.imag == 0 else [r.real, r.imag])
            x.append(m.D[i, j])
        return np.array(x)

    def rebuild(x):
        residues = np.zeros_like(model.residues)
        D = np.zeros_like(model.D)
        for k, (i, j) in enumerate(pairs):
            block, c = x[k*n:(k+1)*n], 0
            for q, p in enumerate(model.poles):
                if p.imag == 0:
                    residues[q, i, j] = block[c]
                    c += 1
                else:
                    residues[q, i, j] = complex(block[c], block[c+1])
                    c += 2
            residues[:, j, i] = residues[:, i, j]
            D[i, j] = D[j, i] = block[c]
        out = replace(model, residues=residues, D=D)
        return replace(out, rms_error=_worst_entry_error(out(f), Y, pairs))

    x0 = unknowns(model)
    x = x0.copy()
    current = model
    before = model.passivity_margin(grid)
    rows_c, rhs_c = [], []
    performed = 0
    for performed in range(1, iterations+1):
        G = current(grid).real
        values, vectors = np.linalg.eigh(G)
        bad = np.flatnonzero(values[:, 0] < 0)
        if not bad.size:
            performed -= 1
            break
        if bad.size > constraint_points:
            # The deepest points and an even spread over the violations.
            deepest = bad[np.argsort(values[bad, 0])][:constraint_points//2]
            spread = bad[np.linspace(0, bad.size-1,
                                     constraint_points//2).astype(int)]
            bad = np.unique(np.concatenate([deepest, spread]))
        Phi_g = np.hstack([_basis(2j*np.pi*grid[bad], model.poles),
                           np.ones((bad.size, 1))]).real
        for row, k in enumerate(bad):
            for e in np.flatnonzero(values[k] < 0):
                v = vectors[k][:, e]
                c = np.zeros(n*len(pairs))
                for q, (i, j) in enumerate(pairs):
                    c[q*n:(q+1)*n] = (1 if i == j else 2)*v[i]*v[j]*Phi_g[row]
                # Keep the constraints of the earlier iterations: the
                # perturbation is recomputed from the original model.
                rows_c.append(c)
                rhs_c.append(-(values[k, e]-c @ (x-x0))
                             + 0.1*abs(values[k, e]))
        A = scipy.linalg.solve_triangular(R, (np.array(rows_c)/norms).T,
                                          trans='T').T
        b = np.array(rhs_c)
        scale = np.linalg.norm(A, axis=1)
        z = _least_distance(A/scale[:, None], b/scale)
        x = x0+scipy.linalg.solve_triangular(R, z)/norms
        current = rebuild(x)
    after = current.passivity_margin(grid)
    change = np.abs(current(f)-model(f))
    sample_change = max(float(np.max(change[:, i, j]/np.abs(Y[:, i, j])))
                        for i, j in pairs)
    re_change = np.abs((current(f)-model(f)).real)
    conductance_change = max(
        float(np.max(re_change[:, i, j]
                     / np.maximum(np.abs(Y[:, i, j].real), floor)))
        for i, j in pairs)
    return current, PassivityReport(before, after, performed, sample_change,
                                    conductance_change)


def _least_distance(A, b):
    """min ||z|| subject to A z >= b (Lawson and Hanson, Solving Least
    Squares Problems, ch. 23: NNLS on [A^T; b^T] u = [0; 1])."""
    E = np.vstack([A.T, b[None, :]])
    target = np.zeros(E.shape[0])
    target[-1] = 1
    u = scipy.optimize.nnls(E, target, maxiter=50*E.shape[1])[0]
    residual = E @ u-target
    if abs(residual[-1]) < 1e-14:
        raise ValueError('PassivityInfeasible: the linearized passivity '
                         'constraints have no solution.')
    return -residual[:-1]/residual[-1]
