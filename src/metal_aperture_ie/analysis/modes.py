"""Linear modes of a one-port response loaded by an inductance.

A port of the structure (for example the junction of a transmon) is
closed by a linear inductance L and, optionally, a capacitance C in
parallel (the linear part of the junction):

    Y_tot(s) = Y(s) + s C + 1/(s L).

Each zero of Im Y_tot(j omega) with positive slope is a normal mode of the
port element and the structure (Nigg et al., PRL 108, 240501, 2012). For
mode m:

    C_m   = 1/2 dIm Y_tot/d omega            effective capacitance
    Q_m   = omega_m C_m / Re Y_tot(omega_m)   quality factor
    tau_m = C_m / Re Y_tot(omega_m)           energy decay time (= Q_m/omega_m)
    p_m   = 1/(omega_m^2 L C_m)               participation of L in the
                                              inductive energy of the mode

The mode of largest participation is the junction mode (the qubit, once
the junction is quantized: ``metal_aperture_ie.quantum``). The rational
model is trusted only inside the fitted band: modes are searched there
and nowhere else. The mode quantities come from the real-omega zeros of
Im Y_tot, which are well conditioned; the complex zeros of Y_tot are
returned as a cross-check, and their damping (omega/2Q) is resolved only
when it is not far below the fit accuracy times omega.

:func:`stable_modes` chooses the fit order by a stability check: with
narrow resonances between the samples a higher order can lower the
held-out error with a spurious pole pair next to the junction mode, which
moves it or swaps it with another mode.
"""

from dataclasses import dataclass, replace

import numpy as np
import scipy.linalg
import scipy.optimize

from .ports import PortResponse
from .rational import (RationalModel, _relative_rms, _sorted, _subset,
                       vector_fit)

__all__ = ['LinearModes', 'StableModes', 'linear_modes', 'stable_modes',
           'direct_quality_factor']


@dataclass(frozen=True)
class LinearModes:
    """Normal modes of the response loaded by inductance (and
    shunt_capacitance), sorted by frequency."""
    frequency: np.ndarray          # f_m [Hz]
    capacitance: np.ndarray        # C_m [F]
    quality_factor: np.ndarray     # Q_m
    decay_time: np.ndarray         # C_m/G_m [s]
    participation: np.ndarray      # p_m, share of L in the inductive energy
    complex_zeros: np.ndarray      # zero of Y_tot of each mode [rad/s]
    method: tuple                  # 'real-omega' or 'complex-zero' per mode
    inductance: float              # L [H]
    shunt_capacitance: float       # C [F]
    band: tuple                    # Hz
    warnings: tuple = ()


def _one_port(model, port):
    if not isinstance(model, RationalModel):
        raise TypeError('model must be a RationalModel.')
    if port is not None:
        return model.block([port])
    if model.num_ports != 1:
        raise ValueError(f'InvalidPorts: the model has {model.num_ports} '
                         'ports; choose one.')
    return model


def _loaded_zeros(model, inductance):
    """Complex zeros of Y(s) + 1/(s L) of a one-port model, rad/s.

    From the pencil [[A, b], [c, d]] - s [[I, 0], [0, -e]] of the
    state-space realization A = diag(poles), b = 1, c = residues, with the
    pole 0 of 1/(s L).
    """
    complex_ = model.poles.imag != 0
    residues = model.residues[:, 0, 0]
    poles = np.append(np.concatenate([model.poles,
                                      np.conj(model.poles[complex_])]), 0.0)
    residues = np.append(np.concatenate([residues,
                                         np.conj(residues[complex_])]),
                         1/inductance)
    n = poles.size
    M = np.zeros((n+1, n+1), dtype=np.complex128)
    N = np.zeros((n+1, n+1), dtype=np.complex128)
    M[:n, :n] = np.diag(poles)
    M[:n, n] = 1
    M[n, :n] = residues
    M[n, n] = model.D[0, 0]
    N[:n, :n] = np.eye(n)
    N[n, n] = -model.E[0, 0]
    values = scipy.linalg.eig(M, N, right=False)
    return values[np.isfinite(values)]


def linear_modes(model, inductance, capacitance=0.0, port=None,
                 grid_points=4000):
    """LinearModes of a one-port RationalModel loaded by inductance [H] and
    capacitance [F] in parallel, inside model.band.

    port: name or index of the port of a multiport model (its block is
    used); required when the model has more than one port.

    Every complex zero s_m = -sigma + j omega_d of Y_tot with |s_m|/2pi in
    the band, Q = |s_m|/(2 sigma) > 1 and C_m > 0 is a mode. Where Im
    Y_tot(j omega) also crosses zero with positive slope next to it
    (method 'real-omega'), f_m, C_m and Q_m come from that crossing, which
    is better conditioned for high Q. A weakly coupled, lossy mode may give
    no crossing at all (the loss smooths the pole of Y away): then (method
    'complex-zero') f_m = |s_m|/2pi, Q_m = |s_m|/(2 sigma) and C_m =
    Re(dY_tot/ds)/2 at s_m, which equals 1/2 dIm Y_tot/d omega for a
    lossless mode.
    """
    model = _one_port(model, port)
    L = float(inductance)
    C = float(capacitance)
    if not (np.isfinite(L) and L > 0):
        raise ValueError('InvalidInductance: inductance must be finite and '
                         'positive.')
    if not (np.isfinite(C) and C >= 0):
        raise ValueError('InvalidCapacitance: capacitance must be finite '
                         'and >= 0.')
    if C:
        model = replace(model, E=model.E+C)
    f_min, f_max = model.band

    def im_total(f):
        return model(f)[..., 0, 0].imag-1/(2*np.pi*f*L)

    def slope_of(f):
        # d Im Y_tot / d omega = Re dY/ds + 1/(omega^2 L).
        return (model.derivative_s(2j*np.pi*f)[0, 0].real
                + 1/(2*np.pi*f)**2/L)

    # Real-omega crossings with positive slope (parallel resonances).
    grid = np.linspace(f_min, f_max, grid_points)
    values = im_total(grid)
    roots = []
    for k in np.flatnonzero(np.sign(values[:-1]) != np.sign(values[1:])):
        root = scipy.optimize.brentq(im_total, grid[k], grid[k+1],
                                     xtol=1e-6, rtol=1e-15)
        slope = slope_of(root)
        # A root on a grid point gives a sign change in the two intervals
        # around it: keep it once.
        if slope > 0 and not any(abs(root-r) <= 1e-9*root for r, _ in roots):
            roots.append((root, slope))

    def loaded_derivative(s):
        return (model.derivative_s(s)[..., 0, 0]-1/(L*s**2)).real

    # Complex zeros of the modes in the band.
    zeros = _loaded_zeros(model, L)
    zeros = zeros[(zeros.imag > 0) & (zeros.real < 0)]
    natural = np.abs(zeros)/(2*np.pi)
    q_complex = np.abs(zeros)/(-2*zeros.real)
    in_band = (natural >= f_min) & (natural <= f_max)
    zeros, natural, q_complex = zeros[in_band], natural[in_band], q_complex[in_band]
    # A mode oscillates (Q > 1) and stores positive energy (C_m > 0); the
    # other zeros come from the non-resonant poles with which the fit
    # follows smooth losses, and are reported but not used.
    warnings = []
    capacitance_m = 0.5*loaded_derivative(zeros)
    oscillating = (q_complex > 1) & (capacitance_m > 0)
    for f_z, q_z, c_z in zip(natural[~oscillating], q_complex[~oscillating],
                             capacitance_m[~oscillating]):
        warnings.append(f'Zero of Y_tot at {f_z/1e9:.6g} GHz discarded (Q = '
                        f'{q_z:.3g}, C = {1e15*c_z:.4g} fF): not an '
                        'oscillating mode.')
    zeros, natural, q_complex = (zeros[oscillating], natural[oscillating],
                                 q_complex[oscillating])
    order = np.argsort(natural)
    zeros, natural, q_complex = zeros[order], natural[order], q_complex[order]
    # Coincident zeros (numerically repeated roots): a one-port Y has a
    # single pole there, so the mode is counted once.
    distinct = np.ones(zeros.size, dtype=bool)
    for k in range(1, zeros.size):
        if abs(zeros[k]-zeros[k-1]) <= 1e-9*abs(zeros[k]):
            distinct[k] = False
            warnings.append(f'Repeated zero of Y_tot at {natural[k]/1e9:.6g} '
                            'GHz counted once.')
    zeros, natural, q_complex = (zeros[distinct], natural[distinct],
                                 q_complex[distinct])

    # A crossing belongs to a zero if it lies within its linewidth (or 1e-6 f
    # for very high Q, whose damping is poorly resolved); among those zeros
    # it goes to the nearest in frequency, so that a low-Q zero with a wide
    # linewidth cannot take the crossing of a sharp mode next to it.
    tolerance = np.maximum(natural/q_complex, 1e-6*natural)
    assigned = {}                                   # zero index -> root index
    for k, (root, _) in enumerate(roots):
        candidates = np.flatnonzero(np.abs(root-natural) <= tolerance)
        if candidates.size:
            j = int(candidates[np.argmin(np.abs(root-natural[candidates]))])
            if (j not in assigned or abs(root-natural[j])
                    < abs(roots[assigned[j]][0]-natural[j])):
                assigned[j] = k
    used = set(assigned.values())
    f_m, C_m, Q_m, method = [], [], [], []
    for j, (z, f_z, q_z) in enumerate(zip(zeros, natural, q_complex)):
        if j in assigned:
            root, slope = roots[assigned[j]]
            f_m.append(root)
            C_m.append(0.5*slope)
            Q_m.append(2*np.pi*root*0.5*slope/model(root)[0, 0].real)
            method.append('real-omega')
        else:
            f_m.append(f_z)
            C_m.append(0.5*loaded_derivative(z))
            Q_m.append(q_z)
            method.append('complex-zero')
    for k, (root, _) in enumerate(roots):
        if k not in used:
            warnings.append(f'Crossing of Im Y_tot at {root/1e9:.6g} GHz with '
                            'no complex zero: ignored (check the fit).')
    if not f_m:
        warnings.append('No mode in the fitted band: widen the sweep around '
                        '1/(2 pi sqrt(L C)).')
    f_m, C_m, Q_m = np.array(f_m), np.array(C_m), np.array(Q_m)
    omega = 2*np.pi*f_m
    G_m = omega*C_m/Q_m
    if np.any(G_m < 0):
        warnings.append('Re Y_tot < 0 at a mode: the fit is not passive there.')
    return LinearModes(
        frequency=f_m, capacitance=C_m, quality_factor=Q_m,
        decay_time=C_m/G_m, participation=1/(omega**2*L*C_m),
        complex_zeros=zeros, method=tuple(method), inductance=L,
        shunt_capacitance=C, band=model.band, warnings=tuple(warnings))


# --- order chosen by a stability check ---------------------------------------

@dataclass(frozen=True)
class StableModes:
    """stable_modes result: the modes of the chosen order and the scan.

    Per order of the scan: held-out error, accepted (held-out error below
    the tolerance), consistent (accepted and junction mode within
    agreement) and the junction mode (largest participation) of the
    accepted orders. model: the fit whose modes are returned (the fit on
    all the samples, or the even-sample fit when that refit lost the
    junction mode).
    """
    modes: LinearModes
    model: RationalModel
    chosen_order: int
    orders: np.ndarray
    held_out_error: np.ndarray
    accepted: np.ndarray
    consistent: np.ndarray
    junction_mode_frequency: np.ndarray       # Hz, nan if not accepted
    junction_mode_quality_factor: np.ndarray
    junction_mode_participation: np.ndarray
    spread: dict                    # (min, max) over the consistent orders
    direct_quality_factor: float    # B/G of the samples (nan if unknown)
    warnings: tuple = ()


def stable_modes(response, inductance, capacitance=0.0, port=None,
                 orders=None, held_out_tolerance=1e-4, agreement=1e-4,
                 quality_agreement=0.05, weight='relative', iterations=20):
    """LinearModes with the fit order chosen by a stability check.

    response: PortResponse with one port, or port to choose one (its
    driving-point admittance, the other ports as in the response).
    Every even order in orders (default 10, 12, ... up to the number of
    training samples, at most 40) is fitted on the even-indexed samples
    (sorted by frequency) and checked on the odd ones; the orders with
    held-out error <= held_out_tolerance are accepted, fitted again on all
    the samples and passed to linear_modes (when that fit has no mode with
    participation > 0.5 because a zero of Y_tot went to Re s > 0, the
    even-sample fit is used, with a warning). The junction mode is the
    mode of largest participation; an accepted order is consistent when
    its junction mode has p > 0.5 and a frequency within agreement
    (relative) of the median over the accepted orders. The modes of the
    smallest consistent order are returned, with the spread of the junction
    mode over the consistent orders as a measure of the fit uncertainty.

    The held-out error weighs Y as a whole, dominated by B: for a mode with
    Q ~ 1e5 a fit can reproduce B to 1e-4 and still miss G, hence Q, by
    tens of percent. An order is therefore also required to give a junction
    mode Q within quality_agreement (relative) of the direct estimate B/G
    of the samples at its frequency (direct_quality_factor). If no order
    passes, the frequency-consistent choice is kept and a warning is
    recorded. quality_agreement=None disables the check.
    """
    if not isinstance(response, PortResponse):
        raise TypeError('response must be a PortResponse.')
    if port is not None:
        response = response.select([port])
    if response.num_ports != 1:
        raise ValueError(f'InvalidPorts: the response has '
                         f'{response.num_ports} ports; choose one.')
    response = _sorted(response)
    f, Y = response.frequencies, response.admittance[:, 0, 0]
    training = _subset(response, slice(0, None, 2))
    held_out = _subset(response, slice(1, None, 2))
    if orders is None:
        top = min(40, training.frequencies.size-2)
        orders = np.arange(10, top+1, 2)
    orders = np.asarray(orders, dtype=int)
    error = np.full(orders.size, np.inf)
    results = [None]*orders.size
    fallback = []
    for k, num_poles in enumerate(orders):
        if training.frequencies.size < num_poles+2:
            continue
        trial = vector_fit(training, num_poles, weight=weight,
                           iterations=iterations)
        error[k] = _relative_rms(trial(held_out.frequencies)[:, 0, 0],
                                 held_out.admittance[:, 0, 0])
        if error[k] > held_out_tolerance:
            continue
        model = replace(vector_fit(response, num_poles, weight=weight,
                                   iterations=iterations),
                        validation_error=error[k])
        modes = linear_modes(model, inductance, capacitance)
        if not np.any(modes.participation > 0.5) and any(
                'no complex zero' in w for w in modes.warnings):
            # The refit lost the junction-mode zero to Re s > 0 (a sample
            # on a sharp resonance far stronger in G than the junction
            # mode): the held-out validated fit on the even samples is used.
            kept = linear_modes(trial, inductance, capacitance)
            if np.any(kept.participation > 0.5):
                model = replace(trial, validation_error=error[k])
                modes = kept
                fallback.append(int(num_poles))
        if modes.frequency.size:
            results[k] = (model, modes)
    accepted = np.array([r is not None for r in results])
    if not np.any(accepted):
        raise ValueError('NoAcceptedOrder: no order has a held-out error '
                         'below held_out_tolerance; add frequencies or raise '
                         'the tolerance.')
    nan = np.full(orders.size, np.nan)
    f_j, Q_j, p_j = nan.copy(), nan.copy(), nan.copy()
    for k, r in enumerate(results):
        if r is None:
            continue
        modes = r[1]
        m = int(np.argmax(modes.participation))
        f_j[k] = modes.frequency[m]
        Q_j[k] = modes.quality_factor[m]
        p_j[k] = modes.participation[m]
    median = np.nanmedian(f_j[accepted])
    consistent = (accepted & (p_j > 0.5)
                  & (np.abs(f_j-median) <= agreement*median))
    if not np.any(consistent):
        raise ValueError('NoConsistentOrder: the accepted orders disagree on '
                         'the junction mode.')
    warnings = []
    if fallback:
        warnings.append(f'Orders {fallback}: the refit on all samples has no '
                        'junction mode, the fit on the even samples is used.')
    Q_direct = direct_quality_factor(f, Y, median)
    if quality_agreement is not None and np.isfinite(Q_direct):
        good = consistent & (np.abs(Q_j-Q_direct)
                             <= quality_agreement*Q_direct)
        if np.any(good):
            consistent = good
        else:
            warnings.append(
                f'No order reproduces the junction-mode Q of the samples (B/G '
                f'= {Q_direct:.4g}) within {quality_agreement:g}: Q from the '
                'frequency-consistent order kept.')
    chosen = int(np.flatnonzero(consistent)[0])

    def span(values):
        v = values[consistent]
        return (float(v.min()), float(v.max()))
    return StableModes(
        modes=results[chosen][1], model=results[chosen][0],
        chosen_order=int(orders[chosen]), orders=orders,
        held_out_error=error, accepted=accepted, consistent=consistent,
        junction_mode_frequency=f_j, junction_mode_quality_factor=Q_j,
        junction_mode_participation=p_j,
        spread={'frequency': span(f_j), 'quality_factor': span(Q_j)},
        direct_quality_factor=float(Q_direct),
        warnings=tuple(warnings))


def direct_quality_factor(frequency, admittance, mode_frequency, points=5):
    """B/G at mode_frequency from a quadratic fit of the nearest samples
    (sorted frequencies and one-port admittances; nan if the mode is
    outside the samples or G is not positive there). For a mode that
    dominates the admittance near its frequency, Q = B/G there."""
    f = np.asarray(frequency, dtype=np.float64)
    Y = np.asarray(admittance, dtype=np.complex128)
    if not (f[0] < mode_frequency < f[-1]) or f.size < points:
        return float('nan')
    near = np.argsort(np.abs(f-mode_frequency))[:points]
    x = f[near]-mode_frequency
    G = np.polyval(np.polyfit(x, Y.real[near], 2), 0.0)
    B = np.polyval(np.polyfit(x, Y.imag[near], 2), 0.0)
    return float(B/G) if G > 0 else float('nan')
