"""Quantization of a Foster circuit with a junction at every port.

The Hamiltonian of the circuit (``analysis.foster``) with the junctions,
in the basis of its linear normal modes (the black-box quantization of
Nigg et al., with the full cosine and exact diagonalization):

    H = sum_m f_m a_m^+ a_m - sum_p E_J,p (cos phi_p + phi_p^2/2),
    phi_p = sum_m phi_pm (a_m + a_m^+),

phi_pm the zero-point phase of mode m at junction p. The normal-mode basis
converges where the node basis does not: the junction node of a qubit can
carry a small part of its capacitance, the rest behind a background
branch, strongly hybridized with it. No dispersive or rotating-wave
approximation: f01, alpha, the dressed mode frequencies with the qubits in
|g> and |e>, the dispersive shifts chi = f_k|e - f_k|g, the Lamb shifts
f_k|g - f_k,bare (the bare mode: junctions open, the high-power limit of
the punch-out) and the ZZ of two junctions; g from bare_modes with the
background modes folded into capacitances at the qubit frequency. The
capacitance C_J of each junction is added to its port node.
"""

from dataclasses import dataclass, replace

import numpy as np
import scipy.linalg

from ..analysis.foster import (FosterCircuit, bare_modes, fold_background,
                               normal_modes)
from ..core.constants import ELEMENTARY_CHARGE, FLUX_QUANTUM, HBAR, PLANCK
from .junction import Junction

__all__ = ['CircuitSpectrum', 'junction_levels', 'quantize']

#: Largest dimension of the dense Hamiltonian of quantize (about 6.4 GB in
#: complex128 at 20000).
MAX_DIMENSION = 20000


@dataclass(frozen=True)
class CircuitSpectrum:
    """Exact spectrum of the circuit with the junctions (energies in Hz)."""
    qubit_frequency: np.ndarray       # P, f01 of each junction mode
    anharmonicity: np.ndarray         # P, f12 - f01
    charging_energy: np.ndarray       # P, E_C = e^2 (C^-1)_pp/2
    josephson_energy: np.ndarray      # P
    mode_bare: np.ndarray             # K, junctions open
    mode_ground: np.ndarray           # K, qubits in |g>
    mode_excited: np.ndarray          # P-by-K, qubit p in |e>
    dispersive_shift: np.ndarray      # P-by-K, f_k|e_p - f_k|g
    lamb_shift: np.ndarray            # K, f_k|g - f_k,bare
    qubit_qubit: np.ndarray           # P-by-P, ZZ: E11 - E10 - E01 + E00
    coupling: np.ndarray              # P-by-K, bare capacitive g [Hz]
    overlap: float                    # smallest overlap of a labelled state
    dimension: int


def junction_levels(charging_energy, josephson_energy, shunt_energy=0.0,
                    levels=8, size=60, operator_size=200):
    """Lowest levels of 4 E_C n^2 - E_J cos(phi) + E_G phi^2/2 [Hz].

    Oscillator basis of the harmonic part (E_L = E_J + E_G): n, phi and
    cos(phi) (matrix function) are built on operator_size Fock states and
    truncated to the states that stay inside the central well,
    phi_zpf sqrt(2 m) <= 0.9 pi (at most size). phi is not compact: the
    charge dispersion is left out (E_J/E_C >> 1), and so are the states of
    the neighbouring wells of the cosine; E_G is only a local linear
    representation of the background. Returns the energies, n and phi in
    the eigenbasis (levels-by-levels).
    """
    E_C, E_J, E_G = charging_energy, josephson_energy, shunt_energy
    E_L = E_J+E_G
    phi_zpf = (2*E_C/E_L)**0.25
    b = np.diag(np.sqrt(np.arange(1, operator_size)), 1)
    phi = phi_zpf*(b+b.T)
    n = 1j*(E_L/(32*E_C))**0.25*(b.T-b)
    cos = scipy.linalg.cosm(phi)
    m = int(min(size, 0.5*(0.9*np.pi/phi_zpf)**2))
    if m < levels+4:
        raise ValueError('WeakJunction: E_J/E_C too small for the '
                         'oscillator basis of junction_levels.')
    phi, n, cos = phi[:m, :m], n[:m, :m], cos[:m, :m]
    H = 4*E_C*(n @ n).real+0.5*E_G*phi @ phi-E_J*cos
    energies, vectors = np.linalg.eigh(0.5*(H+H.T))
    V = vectors[:, :levels]
    return energies[:levels], V.conj().T @ n @ V, V.T @ phi @ V


def _junctions(junctions, P):
    if isinstance(junctions, Junction):
        junctions = [junctions]*P
    junctions = list(junctions)
    if len(junctions) != P or not all(isinstance(j, Junction)
                                      for j in junctions):
        raise ValueError(f'InvalidJunctions: give one Junction per port '
                         f'({P}), or one for all.')
    return junctions


def quantize(circuit, junctions, *, num_photons=12, weak_photons=6,
             weak_participation=1e-3, operator_size=60,
             max_dimension=MAX_DIMENSION):
    """CircuitSpectrum of the circuit with a junction at every port.

    junctions: one Junction per port, or one for all (its capacitance C_J
    is added to the port node). Basis: the linear normal modes of the
    circuit with the junctions as L_J (analysis.normal_modes), Fock states,
    num_photons for the modes with a junction participation of at least
    weak_participation and weak_photons for the others (or num_photons per
    normal mode, in increasing frequency, as a sequence). exp(i phi_p) is
    the product of the single-mode displacements, each built on
    operator_size Fock states and truncated. Charge dispersion left out
    (E_J/E_C >> 1). The qubit of junction p is the normal mode with the
    largest participation of junction p, the mode k of the circuit the one
    with the largest share of node P + k. The Hamiltonian is dense: its
    dimension (the product of the photon numbers) must not exceed
    max_dimension.
    """
    if not isinstance(circuit, FosterCircuit):
        raise TypeError('circuit must be a FosterCircuit.')
    P, K = circuit.num_ports, circuit.num_modes
    N = P+K
    junctions = _junctions(junctions, P)
    E_J = np.array([j.josephson_energy for j in junctions])
    L_J = np.array([j.inductance for j in junctions])
    C_J = np.array([j.capacitance for j in junctions])
    if np.any(C_J):
        C = circuit.capacitance.copy()
        C[np.arange(P), np.arange(P)] += C_J
        circuit = replace(circuit, capacitance=C)
    normal = normal_modes(circuit, L_J)
    V, participation, share = normal.vectors, normal.participation, normal.share
    omega = 2*np.pi*normal.frequency
    C = circuit.capacitance
    # Node flux of mode m: V[:, m] sqrt(hbar/(2 omega_m)) (a + a^+).
    phase = 2*np.pi/FLUX_QUANTUM*V[:P, :]*np.sqrt(HBAR/(2*omega))  # P-by-N
    if np.ndim(num_photons):
        photons = np.asarray(num_photons, dtype=np.int64)
    else:
        photons = np.where(participation.max(axis=0) >= weak_participation,
                           num_photons, weak_photons).astype(np.int64)
    dims = [int(d) for d in photons]
    if len(dims) != N:
        raise ValueError(f'InvalidPhotons: give one photon number per normal '
                         f'mode ({N}).')
    dimension = int(np.prod(dims))
    if dimension > max_dimension:
        raise ValueError(
            f'DimensionTooLarge: the dense Hamiltonian would have dimension '
            f'{dimension} (photons {dims}) above max_dimension = '
            f'{max_dimension}; reduce num_photons or weak_photons.')

    def embed(op, site):
        out = np.ones((1, 1))
        for s, d in enumerate(dims):
            out = np.kron(out, op if s == site else np.eye(d))
        return out

    a_big = np.diag(np.sqrt(np.arange(1, operator_size)), 1)
    x_big = a_big+a_big.T
    H = np.zeros((dimension, dimension), dtype=np.complex128)
    for m in range(N):
        H += embed(np.diag(omega[m]/(2*np.pi)*np.arange(dims[m])), m)
    for p in range(P):
        displacement = np.ones((1, 1))
        phi = np.zeros((dimension, dimension))
        for m in range(N):
            d = dims[m]
            displacement = np.kron(
                displacement, scipy.linalg.expm(1j*phase[p, m]*x_big)[:d, :d])
            phi = phi+phase[p, m]*embed(x_big[:d, :d], m)
        cos_phi = 0.5*(displacement+displacement.conj().T)
        H -= E_J[p]*(cos_phi+0.5*phi @ phi)
    H = 0.5*(H+H.conj().T)
    energies, states = np.linalg.eigh(H)

    # Normal mode of each junction (largest participation) and of each mode
    # of the circuit (largest share of its node among the others).
    order = []
    for p in range(P):
        candidates = [m for m in np.argsort(-participation[p])
                      if m not in order]
        order.append(int(candidates[0]))
    for node in range(P, N):
        candidates = [m for m in np.argsort(-np.abs(share[node]))
                      if m not in order]
        order.append(int(candidates[0]))
    strides = np.cumprod([1]+dims[::-1])[:-1][::-1]
    worst = 1.0

    def E(*excited, twice=None):
        nonlocal worst
        label = np.zeros(N, dtype=np.int64)
        for node in excited:
            label[order[node]] = 1
        if twice is not None:
            label[order[twice]] = 2
        weights = np.abs(states[int(np.dot(label, strides)), :])**2
        best = int(np.argmax(weights))
        worst = min(worst, float(weights[best]))
        return energies[best]
    ground = E()
    f01 = np.array([E(p)-ground for p in range(P)])
    alpha = np.array([E(twice=p)-2*E(p)+ground for p in range(P)])
    mode_g = np.array([E(P+k)-ground for k in range(K)])
    mode_e = np.array([[E(p, P+k)-E(p) for k in range(K)] for p in range(P)])
    zz = np.zeros((P, P))
    for p in range(P):
        for p2 in range(p+1, P):
            zz[p, p2] = zz[p2, p] = E(p, p2)-E(p)-E(p2)+ground
    # g: the background modes folded into capacitances at the linear qubit
    # frequencies, then the bare capacitive coupling of the reduced circuit.
    reduced = fold_background(circuit, omega[order[:P]])
    bare = bare_modes(reduced, L_J)
    coupling = np.full((P, K), np.nan)
    coupling[:, :reduced.num_modes] = bare.coupling[:P, P:]
    # Modes with the junctions open (junction charges fixed): normal modes
    # of the mode nodes, (C^-1)_mm Gamma_mm, each assigned to the node with
    # its largest share.
    Cinv = np.linalg.inv(C)
    Gamma = circuit.inverse_inductance
    open_modes = np.zeros(K)
    if K:
        w2, vectors = np.linalg.eig(Cinv[P:, P:] @ Gamma[P:, P:])
        node = np.argmax(np.abs(vectors), axis=0)
        open_modes[node] = np.sqrt(w2.real)/(2*np.pi)
    return CircuitSpectrum(
        qubit_frequency=f01, anharmonicity=alpha,
        charging_energy=ELEMENTARY_CHARGE**2*np.diag(Cinv)[:P]/2/PLANCK,
        josephson_energy=E_J, mode_bare=open_modes, mode_ground=mode_g,
        mode_excited=mode_e, dispersive_shift=mode_e-mode_g,
        lamb_shift=mode_g-open_modes, qubit_qubit=zz,
        coupling=coupling, overlap=worst, dimension=dimension)
