"""Foster circuit of a port matrix, its bare and normal modes.

The ports are the junctions; the other ports of the solve are already
terminated by their series elements (for example the 50-ohm ends of a
line), so the junction block of the port matrix has the same poles. From
the common-pole fit of that block (``rational.fit_rational``):

    Y(s) ~ s C_low + sum_k (s/L_k)/(s^2 + omega_k^2) a_k a_k^T

for the modes k in the band (poles of Y: the modes with the junctions
shorted) and the background. Each mode is a series L_k C_k branch
(C_k = 1/(omega_k^2 L_k)) connected to the ports through ideal
transformers a_k (unit vector, the leading eigenvector of
Re R_k = a_k a_k^T/(2 L_k); exactly rank 1 for a mode of a lossless
reciprocal structure, residue_ratio tells how far). The background (the
poles outside the band and the constant terms) is dispersive: B/omega of
a junction can rise by a fraction of a percent per GHz in the band. It is
fitted as C_low plus series branches at one frequency above the band (the
background modes, ``background='mode'``). The circuit has one node per port
and one per mode,

    C = [[C_low + sum_k C_k a_k a_k^T, -C_k a_k], [-C_k a_k^T, C_k]],
    Gamma = diag(0, 1/L_k),

and reproduces Y at the ports once the mode nodes are eliminated (the
losses of the modes are left out: the circuit is the lossless part).

With the junctions as linear inductances L at the ports:

* :func:`bare_modes`: the nodes alone, omega_i = sqrt((C^-1)_ii Gamma_ii),
  and the capacitive coupling of nodes i, j,
  g_ij = 1/2 (C^-1)_ij/sqrt((C^-1)_ii (C^-1)_jj) sqrt(omega_i omega_j)
  (the splitting at resonance is 2 g). For a port, omega_i is the harmonic
  junction mode 1/sqrt(L C_i), C_i = 1/(C^-1)_ii; for a mode node, the mode
  with the junctions open (charge of the junction node fixed), the bare
  resonator of circuit QED;
* :func:`normal_modes`: the linear normal modes, eigenvalues of
  C^-1 Gamma_tot, the same as the zeros of Im Y_tot of
  ``modes.linear_modes`` (one port).

The quantization of the circuit is in ``metal_aperture_ie.quantum``.
"""

from dataclasses import dataclass, replace

import numpy as np
import scipy.linalg
import scipy.optimize

from .rational import RationalModel

__all__ = ['FosterCircuit', 'BareModes', 'NormalModes', 'foster_circuit',
           'bare_modes', 'normal_modes', 'fold_background']


@dataclass(frozen=True)
class FosterCircuit:
    """Lumped lossless circuit of a port matrix: ports first, then modes
    (the background modes last)."""
    capacitance: np.ndarray        # N-by-N [F], N = P + K
    inverse_inductance: np.ndarray  # N-by-N [1/H], junctions not included
    ports: tuple                   # P port names
    mode_frequency: np.ndarray     # K, |p_k|/2pi, ports shorted [Hz]
    mode_quality: np.ndarray       # K, |p_k|/(2 sigma_k), ports shorted
    coupling_vector: np.ndarray    # K-by-P, a_k (unit)
    residue_ratio: np.ndarray      # K, |lambda_2|/lambda_1 of Re R_k
    background_error: float        # relative rms of the circuit against
                                   # Im Y, outside the mode linewidths
    band: tuple
    num_background: int = 0        # background modes, listed last
    warnings: tuple = ()

    @property
    def num_ports(self):
        return len(self.ports)

    @property
    def num_modes(self):
        return self.capacitance.shape[0]-self.num_ports

    def admittance(self, frequency):
        """Y(j omega) at the ports of the circuit (mode nodes eliminated),
        F-by-P-by-P."""
        return _circuit_admittance(self.capacitance, self.inverse_inductance,
                                   self.num_ports, frequency)


def _circuit_admittance(C, Gamma, P, frequency):
    omega = 2*np.pi*np.atleast_1d(np.asarray(frequency, dtype=np.float64))
    out = np.empty((omega.size, P, P), dtype=np.complex128)
    for k, w in enumerate(omega):
        A = 1j*w*C+Gamma/(1j*w)
        out[k] = A[:P, :P]-A[:P, P:] @ np.linalg.solve(A[P:, P:], A[P:, :P])
    return out


def _with_junctions(Gamma, P, inductance):
    """Gamma with 1/L added at the ports (L scalar or one per port)."""
    L = np.broadcast_to(np.asarray(inductance, dtype=np.float64), (P,))
    if not (np.all(np.isfinite(L)) and np.all(L > 0)):
        raise ValueError('InvalidInductance: the inductances must be finite '
                         'and positive.')
    total = Gamma.copy()
    total[np.arange(P), np.arange(P)] += 1/L
    return total, L


def foster_circuit(model, ports=None, band=None, min_quality=10.0,
                   background='mode', inductance=None, grid_points=4001,
                   exclusion=30.0, iterations=6):
    """FosterCircuit of a RationalModel.

    ports: the junction ports (names or indices; default all), a block of
    the model with the same poles. Modes: the poles with |p|/2pi in band
    (default model.band) and Q >= min_quality.

    The background seen by the junctions (Im Y minus the modes, on
    grid_points points of the band, exclusion linewidths f_k/Q_k left out
    around each mode) depends on frequency. background:
      'mode'   B/omega = C_low + R/(1 - (omega/omega_h)^2), one frequency
               omega_h above the band for all the entries (scanned), R
               split into series branches (its positive eigenvalues), which
               become mode nodes of the circuit (the background modes,
               listed after the modes of the band). A passive Foster
               circuit, with no static path at the junctions. The
               components of R that are not positive (no dispersion to
               resolve) stay in C_low as a constant capacitance.
      'local'  C_inf and Gamma_inf matched in value and slope at the linear
               junction-mode frequencies (inductance required, scalar or
               one per port [H], found self-consistently, starting from
               the constant capacitance of the background): the linear
               frequency and the effective capacitance of the junction
               mode, but the background acts only linearly (an inductive
               shunt at an island).
    """
    if not isinstance(model, RationalModel):
        raise TypeError('model must be a RationalModel.')
    if ports is not None:
        model = model.block(ports)
    band = model.band if band is None else tuple(band)
    if background not in ('mode', 'local'):
        raise ValueError("InvalidBackground: background must be 'mode' or "
                         "'local'.")
    if background == 'local' and inductance is None:
        raise ValueError("NeedsInductance: background 'local' needs the "
                         "junction inductance.")
    P = model.num_ports
    residues = model.residues
    natural = np.abs(model.poles)/(2*np.pi)
    quality = np.abs(model.poles)/np.maximum(-2*model.poles.real,
                                             np.finfo(float).tiny)
    chosen = np.flatnonzero((model.poles.imag > 0) & (natural >= band[0])
                            & (natural <= band[1]) & (quality >= min_quality))
    chosen = chosen[np.argsort(natural[chosen])]
    warnings = []
    K = chosen.size
    vectors = np.zeros((K, P))
    inductance_k = np.zeros(K)
    ratio = np.zeros(K)
    for m, k in enumerate(chosen):
        values, U = np.linalg.eigh(residues[k].real)
        lead = np.argmax(np.abs(values))
        if values[lead] <= 0:
            warnings.append(f'Mode at {natural[k]/1e9:.6g} GHz: Re R_k is '
                            'not positive (not a passive mode), left out.')
            continue
        u = U[:, lead]
        vectors[m] = u*np.sign(u[np.argmax(np.abs(u))])
        inductance_k[m] = 1/(2*values[lead])
        others = np.delete(np.abs(values), lead)
        ratio[m] = others.max()/values[lead] if others.size else 0.0
    keep = inductance_k > 0
    chosen, vectors, inductance_k, ratio = (chosen[keep], vectors[keep],
                                            inductance_k[keep], ratio[keep])
    frequency_k, quality_k = natural[chosen], quality[chosen]

    f = np.linspace(*band, grid_points)
    omega = 2*np.pi*f
    away = np.ones(f.size, dtype=bool)
    for k in chosen:
        away &= np.abs(f-natural[k]) > exclusion*natural[k]/quality[k]
    Y = model(f)
    omega_k = 2*np.pi*frequency_k
    modes = np.zeros(Y.shape)
    for m in range(chosen.size):
        modes = modes+(omega/(inductance_k[m]*(omega_k[m]**2-omega**2)))[
            :, None, None]*np.outer(vectors[m], vectors[m])
    ratio_c = ((Y.imag-modes)/omega[:, None, None])[away]   # B/omega
    w = omega[away]
    pairs = [(i, j) for i in range(P) for j in range(i, P)]

    # Constant capacitance of the background (least squares, the limit of
    # the 'mode' background for omega_h -> infinity): the starting point of
    # the 'local' iteration, whose first circuit would otherwise have no
    # C_low (singular for one port, not positive definite for more).
    C_low = np.zeros((P, P))
    for i, j in pairs:
        C_low[i, j] = C_low[j, i] = np.mean(ratio_c[:, i, j])
    num_background = 0
    if background == 'mode':
        def solve(log_f):
            x = w/(2*np.pi*np.exp(log_f))
            basis = np.column_stack([np.ones(w.size), 1/(1-x**2)])
            cost, coef = 0.0, {}
            for i, j in pairs:
                target = ratio_c[:, i, j]
                c = np.linalg.lstsq(basis, target, rcond=None)[0]
                coef[i, j] = c
                cost += (np.sum((basis @ c-target)**2)
                         / max(np.sum(target**2), np.finfo(float).tiny))
            return cost, coef
        bounds = (np.log(1.05*band[1]), np.log(100*band[1]))
        scan = np.linspace(*bounds, 80)
        k = int(np.argmin([solve(v)[0] for v in scan]))
        lo, hi = scan[max(k-1, 0)], scan[min(k+1, scan.size-1)]
        best = scipy.optimize.minimize_scalar(
            lambda v: solve(v)[0], bounds=(lo, hi), method='bounded',
            options={'xatol': 1e-10})
        f_h = float(np.exp(best.x))
        coef = solve(best.x)[1]
        R = np.zeros((P, P))
        for i, j in pairs:
            C_low[i, j] = C_low[j, i] = coef[i, j][0]
            R[i, j] = R[j, i] = coef[i, j][1]
        if f_h > 0.99*np.exp(bounds[1]):
            # No dispersion to resolve: a constant capacitance.
            C_low = C_low+R
        else:
            values, U = np.linalg.eigh(R)
            scale = np.abs(values).max()
            for value, u in zip(values, U.T):
                if value > 1e-9*scale:
                    vectors = np.vstack([vectors,
                                         u*np.sign(u[np.argmax(np.abs(u))])])
                    inductance_k = np.append(inductance_k,
                                             1/((2*np.pi*f_h)**2*value))
                    frequency_k = np.append(frequency_k, f_h)
                    quality_k = np.append(quality_k, np.inf)
                    ratio = np.append(ratio, 0.0)
                    num_background += 1
                else:
                    # Not a branch (no positive dispersion along u): kept as
                    # a constant capacitance, R/(1 - x^2) ~ R, as when f_h
                    # reaches the upper bound. Left out, it would shift
                    # C_low by up to |R| where the cost is flat in f_h.
                    C_low = C_low+value*np.outer(u, u)
                    if value < -1e-9*scale:
                        warnings.append(
                            f'Background component at {f_h/1e9:.4g} GHz with '
                            f'negative capacitance {value*1e15:.3g} fF kept '
                            'as a constant capacitance.')

    K = frequency_k.size
    omega_k = 2*np.pi*frequency_k
    C_k = 1/(omega_k**2*inductance_k)
    N = P+K
    C = np.zeros((N, N))
    Gamma = np.zeros((N, N))
    C[:P, :P] = C_low+np.einsum('k,ki,kj->ij', C_k, vectors, vectors)
    for m in range(K):
        C[:P, P+m] = C[P+m, :P] = -C_k[m]*vectors[m]
        C[P+m, P+m] = C_k[m]
        Gamma[P+m, P+m] = 1/inductance_k[m]
    if background == 'local':
        def local(omega_ref):
            # B = Im Y - modes and B' = dB/d omega at omega_ref matched by
            # omega C - Gamma/omega: C = (B/omega + B')/2,
            # Gamma = omega^2 (B' - B/omega)/2. The model is evaluated once
            # at the P^2 reference frequencies.
            s = 1j*omega_ref
            rows, columns = np.indices((P, P))
            Y_ref = model.evaluate_s(s)[rows, columns, rows, columns]
            dY_ref = model.derivative_s(s)[rows, columns, rows, columns]
            C_out = np.empty(omega_ref.shape)
            G_out = np.empty(omega_ref.shape)
            for i in range(P):
                for j in range(P):
                    wr = omega_ref[i, j]
                    a_ij = vectors[:, i]*vectors[:, j]
                    B = (Y_ref[i, j].imag
                         - np.sum(a_ij*wr/(inductance_k*(omega_k**2-wr**2))))
                    slope = (dY_ref[i, j].real
                             - np.sum(a_ij*(omega_k**2+wr**2)
                                      / (inductance_k*(omega_k**2-wr**2)**2)))
                    C_out[i, j] = 0.5*(B/wr+slope)
                    G_out[i, j] = 0.5*wr**2*(slope-B/wr)
            return C_out, G_out
        reference = np.zeros(P)
        for _ in range(iterations):
            normal, vectors_n = scipy.linalg.eigh(
                _with_junctions(Gamma, P, inductance)[0], C)
            # The normal mode of junction p: largest share of node p.
            share = np.abs(vectors_n[:P, :])**2
            new = np.sqrt(normal[np.argmax(share, axis=1)])
            if np.all(np.abs(new-reference) <= 1e-12*new):
                break
            reference = new
            C_low, Gamma_inf = local(np.sqrt(np.outer(reference, reference)))
            C[:P, :P] = C_low+np.einsum('k,ki,kj->ij', C_k, vectors, vectors)
            Gamma[:P, :P] = Gamma_inf
    error = np.abs(_circuit_admittance(C, Gamma, P, f[away]).imag
                   - Y[away].imag)
    return FosterCircuit(
        capacitance=C, inverse_inductance=Gamma, ports=model.ports,
        mode_frequency=frequency_k, mode_quality=quality_k,
        coupling_vector=vectors, residue_ratio=ratio,
        background_error=float(np.sqrt(np.mean(error**2))
                               / np.sqrt(np.mean(Y[away].imag**2))),
        band=band, num_background=num_background, warnings=tuple(warnings))


@dataclass(frozen=True)
class BareModes:
    frequency: np.ndarray           # N, bare (uncoupled) node frequencies [Hz]
    coupling: np.ndarray            # N-by-N, capacitive g_ij [Hz]
    inductive_coupling: np.ndarray  # N-by-N, from Gamma_ij [Hz]
    normal_frequency: np.ndarray    # linear normal modes [Hz]
    capacitance: np.ndarray         # N, 1/(C^-1)_ii [F]


def bare_modes(circuit, inductance):
    """Bare node frequencies, couplings g_ij and linear normal modes, the
    junctions as inductance (scalar or one per port) [H]."""
    Gamma, _ = _with_junctions(circuit.inverse_inductance, circuit.num_ports,
                               inductance)
    Cinv = np.linalg.inv(circuit.capacitance)
    d = np.diag(Cinv)
    gd = np.diag(Gamma)
    omega = np.sqrt(d*gd)
    g = 0.5*Cinv/np.sqrt(np.outer(d, d))*np.sqrt(np.outer(omega, omega))
    gl = 0.5*Gamma/np.sqrt(np.outer(gd, gd))*np.sqrt(np.outer(omega, omega))
    np.fill_diagonal(g, 0)
    np.fill_diagonal(gl, 0)
    normal = np.sqrt(np.sort(scipy.linalg.eigvalsh(Gamma, circuit.capacitance)))
    return BareModes(frequency=omega/(2*np.pi), coupling=g/(2*np.pi),
                     inductive_coupling=gl/(2*np.pi),
                     normal_frequency=normal/(2*np.pi), capacitance=1/d)


@dataclass(frozen=True)
class NormalModes:
    """Linear normal modes of a FosterCircuit with inductances at the
    ports, in increasing frequency."""
    frequency: np.ndarray      # N [Hz]
    vectors: np.ndarray        # N-by-N node fluxes, V^T C V = 1
    participation: np.ndarray  # P-by-N, share of the port inductances in the
                               # inductive energy, V_pm^2/(L_p omega_m^2)
    share: np.ndarray          # N-by-N, V * (C V): node share of each mode
    inductance: np.ndarray     # P [H]


def normal_modes(circuit, inductance):
    """NormalModes of the circuit with inductance at the ports (scalar or
    one per port) [H]: the generalized eigenproblem Gamma_tot v = omega^2
    C v."""
    Gamma, L = _with_junctions(circuit.inverse_inductance, circuit.num_ports,
                               inductance)
    C = circuit.capacitance
    values, V = scipy.linalg.eigh(Gamma, C)       # V^T C V = 1
    omega = np.sqrt(values)
    P = circuit.num_ports
    return NormalModes(frequency=omega/(2*np.pi), vectors=V,
                       participation=(V[:P, :]**2/L[:, None])/omega**2,
                       share=V*(C @ V), inductance=L)


def fold_background(circuit, omega_ref):
    """The circuit without its background modes, each folded into the
    port capacitances as C_b/(1 - omega^2/omega_b^2) a_b a_b^T at
    omega = sqrt(omega_i omega_j) (omega_ref: one angular frequency per
    port)."""
    B = circuit.num_background
    if not B:
        return circuit
    P, K = circuit.num_ports, circuit.num_modes
    keep = P+K-B
    C = circuit.capacitance[:keep, :keep].copy()
    w = np.sqrt(np.outer(omega_ref, omega_ref))
    for m in range(K-B, K):
        a = circuit.coupling_vector[m]
        C_b = circuit.capacitance[P+m, P+m]
        w_b = 2*np.pi*circuit.mode_frequency[m]
        # Remove the branch as built (C_b a a^T at the ports) and add its
        # effective capacitance at omega.
        C[:P, :P] += C_b*np.outer(a, a)*(1/(1-(w/w_b)**2)-1)
    return replace(
        circuit, capacitance=C,
        inverse_inductance=circuit.inverse_inductance[:keep, :keep].copy(),
        mode_frequency=circuit.mode_frequency[:K-B],
        mode_quality=circuit.mode_quality[:K-B],
        coupling_vector=circuit.coupling_vector[:K-B],
        residue_ratio=circuit.residue_ratio[:K-B], num_background=0)
