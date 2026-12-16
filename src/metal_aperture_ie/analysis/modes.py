"""Linear modes of a one-port response loaded by an inductance.

A port of the structure (for example the junction of a transmon) is
closed by a linear inductance L and, optionally, a capacitance C in
parallel (the linear part of the junction):

    Y_tot(s) = Y(s) + s C + 1/(s L).

Each complex zero s_m = -sigma_m + j omega_d of Y_tot (a pole of the
impedance Z = 1/Y_tot seen by the port element) is a normal mode of the
port element and the structure, the parallel LCR oscillator of the Foster
circuit of Nigg et al. (PRL 108, 240501, 2012, eq. 2). For mode m:

    f_m   = |s_m|/(2 pi)                  frequency, 1/sqrt(L_m C_m)
    C_m   = 1/(2 Re[1/Y_tot'(s_m)])       effective capacitance
    Q_m   = |s_m|/(2 sigma_m)             quality factor
    tau_m = 1/(2 sigma_m) = Q_m/omega_m   energy decay time
    p_m   = 1/(omega_m^2 L C_m)           participation of L in the
                                          inductive energy of the mode

1/Y_tot'(s_m) is the residue of Z at s_m; for the LCR oscillator it is
(1 + j sigma_m/omega_d)/(2 C_m), and its real part, 1/(2 C_m), is the
weight of the mode in the zero-point fluctuations of the flux across the
port (the integral of Re Z/omega over the resonance) and in the sum rule
sum_m 1/C_m = 1/C_inf. These quantities are exact for the LCR oscillator
whatever its loss. The real-axis quantities
of Nigg's eqs. 2-3 (zero of Im Y_tot, C_m = 1/2 dIm Y_tot/d omega,
Q_m = omega_m C_m/Re Y_tot) are their first-order limit in the loss: for
a lossy resonance next to a pole of Y (a resonator strongly coupled to a
feedline and weakly to the junction) they are wrong, or the real-axis
zero does not exist.

The zeros are the eigenvalues of a state-space pencil written in the
normalized variable s/(2 pi f_max) of the fit, refined by Newton
iterations on Y_tot: a high-Q mode has sigma_m/omega_m ~ 1e-9 or less,
below what the eigenvalues alone resolve.

The mode of largest participation is the junction mode (the qubit, once
the junction is quantized: ``metal_aperture_ie.quantum``). The rational
model is trusted only inside the fitted band: modes are searched there
and nowhere else.

:func:`stable_modes` chooses the fit order: the smallest order from which
the junction mode, its Q included, no longer changes over consecutive
orders.
"""

from dataclasses import dataclass, replace

import numpy as np
import scipy.linalg

from .ports import PortResponse
from .rational import (RationalModel, _relative_rms, _sorted, _subset,
                       vector_fit)

__all__ = ['LinearModes', 'StableModes', 'linear_modes', 'stable_modes',
           'direct_quality_factor']

EPS = np.finfo(float).eps


@dataclass(frozen=True)
class LinearModes:
    """Normal modes of the response loaded by inductance (and
    shunt_capacitance), sorted by frequency."""
    frequency: np.ndarray          # f_m = |s_m|/(2 pi) [Hz]
    capacitance: np.ndarray        # C_m [F]
    quality_factor: np.ndarray     # Q_m (< 0: Re s_m > 0, fit not passive)
    decay_time: np.ndarray         # 1/(2 sigma_m) = Q_m/omega_m [s]
    participation: np.ndarray      # p_m, share of L in the inductive energy
    complex_zeros: np.ndarray      # zero s_m of Y_tot of each mode [rad/s]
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


def _loaded_zeros(model, inductance, steps=12):
    """Zeros of Y_tot(s) = Y(s) + 1/(s L) of a one-port model [rad/s], and
    which of them the Newton refinement improved.

    Eigenvalues of the pencil [[A, b], [c, d]] - x [[I, 0], [0, -e]] of
    the state-space realization (A = diag(poles), b = 1, c = residues,
    with the pole 0 of 1/(s L)) in x = s/scale, scale = 2 pi f_max of the
    band, the normalization of the fit: in rad/s the entries span some 25
    decades (poles ~ 1e10, e ~ 1e-13), and LAPACK then returns zeros on
    the poles next to them, or loses the zero of a high-Q mode. Each
    eigenvalue is refined by Newton on Y_tot (s -> s - Y_tot/Y_tot'); the
    result is kept if it lowered |Y_tot| and moved by less than half the
    distance to the nearest other eigenvalue or pole.
    """
    scale = 2*np.pi*model.band[1]
    complex_ = model.poles.imag != 0
    poles = np.append(np.concatenate([model.poles,
                                      np.conj(model.poles[complex_])]), 0.0)
    residues = model.residues[:, 0, 0]
    residues = np.append(np.concatenate([residues,
                                         np.conj(residues[complex_])]),
                         1/inductance)
    d, e = model.D[0, 0], model.E[0, 0]
    n = poles.size
    M = np.zeros((n+1, n+1), dtype=np.complex128)
    N = np.zeros((n+1, n+1), dtype=np.complex128)
    M[:n, :n] = np.diag(poles/scale)
    M[:n, n] = 1
    M[n, :n] = residues/scale
    M[n, n] = d
    N[:n, :n] = np.eye(n)
    N[n, n] = -e*scale
    start = scipy.linalg.eig(M, N, right=False)
    start = start[np.isfinite(start)]*scale
    if not start.size:
        return start, np.zeros(0, dtype=bool)

    def value_and_slope(s):
        a = 1/(s[:, None]-poles[None, :])
        return d+s*e+a @ residues, e-(a*a) @ residues

    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        s = start.copy()
        for _ in range(steps):
            value, slope = value_and_slope(s)
            step = value/slope
            s = s-step
            if np.all(np.abs(step) <= 4*EPS*np.abs(s)):
                break
        others = np.concatenate([start, poles])
        distance = np.abs(start[:, None]-others[None, :])
        distance[np.arange(start.size), np.arange(start.size)] = np.inf
        refined = (np.isfinite(s)
                   & (np.abs(s-start) < 0.5*distance.min(axis=1))
                   & (np.abs(value_and_slope(s)[0])
                      <= np.abs(value_and_slope(start)[0])))
    return np.where(refined, s, start), refined


def linear_modes(model, inductance, capacitance=0.0, port=None):
    """LinearModes of a one-port RationalModel loaded by inductance [H] and
    capacitance [F] in parallel, inside model.band.

    port: name or index of the port of a multiport model (its block is
    used); required when the model has more than one port.

    Every complex zero s_m of Y_tot with Im s_m > 0, |s_m|/2pi in the
    band, |Q_m| > 1 and C_m > 0 is a mode, with the quantities of the
    module docstring. The other zeros come from the non-resonant poles
    with which the fit follows smooth losses: they are reported in the
    warnings and not used. A zero with Re s_m > 0 (Q_m < 0) is kept: its
    frequency and C_m are those of the mode, only its damping is wrong,
    the fit having Re Y_tot < 0 there (not passive; warning).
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

    zeros, refined = _loaded_zeros(model, L)
    natural = np.abs(zeros)/(2*np.pi)
    keep = (zeros.imag > 0) & (natural >= f_min) & (natural <= f_max)
    zeros, refined, natural = zeros[keep], refined[keep], natural[keep]
    with np.errstate(divide='ignore'):
        quality = np.abs(zeros)/(-2*zeros.real)
    slope = model.derivative_s(zeros)[..., 0, 0]-1/(L*zeros**2)
    with np.errstate(divide='ignore'):
        capacitance_m = 0.5/(1/slope).real
    # A mode oscillates (|Q| > 1) and stores positive energy (C_m > 0).
    warnings = []
    oscillating = (np.abs(quality) > 1) & (capacitance_m > 0)
    for f_z, q_z, c_z in zip(natural[~oscillating], quality[~oscillating],
                             capacitance_m[~oscillating]):
        warnings.append(f'Zero of Y_tot at {f_z/1e9:.6g} GHz discarded (Q = '
                        f'{q_z:.3g}, C = {1e15*c_z:.4g} fF): not an '
                        'oscillating mode.')
    order = np.flatnonzero(oscillating)[np.argsort(natural[oscillating])]
    zeros, refined, natural, quality, capacitance_m = (
        zeros[order], refined[order], natural[order], quality[order],
        capacitance_m[order])
    # Coincident zeros (numerically repeated roots): a one-port Y has a
    # single pole there, so the mode is counted once.
    distinct = np.ones(zeros.size, dtype=bool)
    for k in range(1, zeros.size):
        if abs(zeros[k]-zeros[k-1]) <= 1e-9*abs(zeros[k]):
            distinct[k] = False
            warnings.append(f'Repeated zero of Y_tot at {natural[k]/1e9:.6g} '
                            'GHz counted once.')
    zeros, refined, natural, quality, capacitance_m = (
        zeros[distinct], refined[distinct], natural[distinct],
        quality[distinct], capacitance_m[distinct])
    for f_z in natural[~refined]:
        warnings.append(f'Zero of Y_tot at {f_z/1e9:.6g} GHz not refined by '
                        'Newton: its damping may be inaccurate.')
    for f_z in natural[quality < 0]:
        warnings.append(f'Re s > 0 at the mode at {f_z/1e9:.6g} GHz (Q < 0):'
                        ' the fit is not passive there.')
    if not zeros.size:
        warnings.append('No mode in the fitted band: widen the sweep around '
                        '1/(2 pi sqrt(L C)).')
    omega = 2*np.pi*natural
    return LinearModes(
        frequency=natural, capacitance=capacitance_m,
        quality_factor=quality, decay_time=quality/omega,
        participation=1/(omega**2*L*capacitance_m), complex_zeros=zeros,
        inductance=L, shunt_capacitance=C, band=model.band,
        warnings=tuple(warnings))


# --- order chosen by convergence ---------------------------------------------

@dataclass(frozen=True)
class StableModes:
    """stable_modes result: the modes of the chosen order and the scan.

    Per order scanned (the scan stops at the first stable window):
    held-out error, accepted (held-out error below the tolerance) and the
    junction mode (largest participation) of the accepted orders (nan
    otherwise). window: the orders of the stable window, empty if there
    is none (the smallest order consistent in frequency was then chosen,
    with a warning). spread: (min, max) of the junction-mode frequency and
    Q over the window (without a window, over the orders consistent in
    frequency), the fit uncertainty. direct_quality_factor: omega_m C_m/G
    of the junction mode with the conductance G of the samples instead of
    the fit (nan if unknown). model: the fit whose modes are returned.
    """
    modes: LinearModes
    model: RationalModel
    chosen_order: int
    orders: np.ndarray
    held_out_error: np.ndarray
    accepted: np.ndarray
    junction_mode_frequency: np.ndarray       # Hz, nan if not accepted
    junction_mode_quality_factor: np.ndarray
    junction_mode_participation: np.ndarray
    window: np.ndarray
    spread: dict
    direct_quality_factor: float
    warnings: tuple = ()


def _spread(values):
    """(max - min)/|median|."""
    values = np.asarray(values, dtype=np.float64)
    return float((values.max()-values.min())/abs(np.median(values)))


def stable_modes(response, inductance, capacitance=0.0, port=None,
                 orders=None, held_out_tolerance=1e-4, agreement=1e-4,
                 window=3, quality_tolerance=0.01, direct_tolerance=0.02,
                 weight='relative', iterations=20):
    """LinearModes with the fit order chosen by a convergence check.

    response: PortResponse with one port, or port to choose one (its
    driving-point admittance, the other ports as in the response).
    The orders (default 10, 12, ... up to the number of training samples
    minus 2, at most 40) are tried in increasing order. Each is fitted on
    the even-indexed samples (sorted by frequency) and checked on the odd
    ones; an order with held-out error <= held_out_tolerance is accepted,
    fitted again on all the samples and passed to linear_modes. Its
    junction mode is its mode of largest participation, if p > 0.5.

    The scan stops at the first window of `window` consecutive orders, all
    accepted with a junction mode, whose junction-mode frequencies agree
    within agreement and whose Qs agree within quality_tolerance
    (relative, (max - min)/median): the fit has converged on the junction
    mode. The modes of the order with the median Q of the window are
    returned. The Q is required to converge because the held-out error
    weighs Y as a whole, dominated by B: a low order reproduces B to 1e-4
    and still misses G, hence Q, by tens of percent. The first window is
    taken, not any, because at high orders the fit has more parameters
    than the samples determine and Q fluctuates again. Without a window,
    the smallest order whose junction-mode frequency is within agreement
    of the median over the accepted orders is returned, with a warning.

    The junction-mode Q is compared with omega_m C_m/G, G the conductance
    of the samples at f_m (quadratic fit of the nearest five): the same
    first-order Q, exact for a high-Q mode, with the samples instead of
    the fit. A difference above direct_tolerance (relative) is a warning:
    the samples determine G worse than the window suggests (at Q ~ 1e9,
    G ~ 1e-9 |Y|), or G varies too fast between them.
    """
    if not isinstance(response, PortResponse):
        raise TypeError('response must be a PortResponse.')
    if port is not None:
        response = response.select([port])
    if response.num_ports != 1:
        raise ValueError(f'InvalidPorts: the response has '
                         f'{response.num_ports} ports; choose one.')
    window = int(window)
    if window < 1:
        raise ValueError('InvalidWindow: window must be at least 1.')
    response = _sorted(response)
    f, Y = response.frequencies, response.admittance[:, 0, 0]
    training = _subset(response, slice(0, None, 2))
    held_out = _subset(response, slice(1, None, 2))
    if orders is None:
        top = min(40, training.frequencies.size-2)
        orders = np.arange(10, top+1, 2)
    orders = np.asarray(orders, dtype=int)
    error, results, junction = [], [], []
    stable = np.zeros(0, dtype=int)
    for num_poles in orders:
        error.append(np.inf)
        results.append(None)
        junction.append((np.nan, np.nan, np.nan))
        if training.frequencies.size >= num_poles+2:
            trial = vector_fit(training, num_poles, weight=weight,
                               iterations=iterations)
            error[-1] = _relative_rms(trial(held_out.frequencies)[:, 0, 0],
                                      held_out.admittance[:, 0, 0])
        if error[-1] <= held_out_tolerance:
            model = replace(vector_fit(response, num_poles, weight=weight,
                                       iterations=iterations),
                            validation_error=error[-1])
            modes = linear_modes(model, inductance, capacitance)
            if modes.frequency.size:
                results[-1] = (model, modes)
                m = int(np.argmax(modes.participation))
                junction[-1] = (modes.frequency[m], modes.quality_factor[m],
                                modes.participation[m])
        if len(results) >= window:
            f_w, Q_w, p_w = np.array(junction[-window:]).T
            if (np.all(p_w > 0.5) and np.all(Q_w > 0)
                    and _spread(f_w) <= agreement
                    and _spread(Q_w) <= quality_tolerance):
                stable = np.arange(len(results)-window, len(results))
                break
    orders = orders[:len(results)]
    error = np.array(error)
    accepted = error <= held_out_tolerance
    f_j, Q_j, p_j = (np.array(junction).T if junction
                     else np.zeros((3, 0)))
    if not np.any(accepted):
        raise ValueError('NoAcceptedOrder: no order has a held-out error '
                         'below held_out_tolerance; add frequencies or raise '
                         'the tolerance.')
    warnings = []
    if stable.size:
        chosen = int(stable[np.argsort(Q_j[stable])[(window-1)//2]])
        considered = stable
    else:
        usable = accepted & (p_j > 0.5)
        median = np.median(f_j[usable]) if np.any(usable) else np.nan
        considered = np.flatnonzero(usable & (np.abs(f_j-median)
                                              <= agreement*median))
        if not considered.size:
            raise ValueError('NoConsistentOrder: the accepted orders disagree'
                             ' on the junction mode.')
        chosen = int(considered[0])
        warnings.append(
            f'No {window} consecutive orders of {orders.tolist()} agree on '
            f'the junction mode (Q within {quality_tolerance:g}): the '
            'smallest order consistent in frequency is used, its Q is not '
            'known to be converged.')
    model, modes = results[chosen]
    m = int(np.argmax(modes.participation))
    G = _sample_admittance(f, Y, modes.frequency[m]).real
    Q_direct = (2*np.pi*modes.frequency[m]*modes.capacitance[m]/G
                if G > 0 else np.nan)
    if np.isfinite(Q_direct) and abs(modes.quality_factor[m]/Q_direct-1) \
            > direct_tolerance:
        warnings.append(
            f'Junction-mode Q = {modes.quality_factor[m]:.4g} differs from '
            f'omega C_m/G of the samples ({Q_direct:.4g}) by more than '
            f'{direct_tolerance:g}.')
    return StableModes(
        modes=modes, model=model, chosen_order=int(orders[chosen]),
        orders=orders, held_out_error=error, accepted=accepted,
        junction_mode_frequency=f_j, junction_mode_quality_factor=Q_j,
        junction_mode_participation=p_j, window=orders[stable],
        spread={'frequency': (float(f_j[considered].min()),
                              float(f_j[considered].max())),
                'quality_factor': (float(Q_j[considered].min()),
                                   float(Q_j[considered].max()))},
        direct_quality_factor=float(Q_direct), warnings=tuple(warnings))


def _sample_admittance(frequency, admittance, mode_frequency, points=5):
    """Y at mode_frequency from quadratic fits of Re Y and Im Y on the
    nearest samples (sorted frequencies, one-port admittances); nan if
    the mode is outside the samples."""
    f = np.asarray(frequency, dtype=np.float64)
    Y = np.asarray(admittance, dtype=np.complex128)
    if not (f[0] < mode_frequency < f[-1]) or f.size < points:
        return complex(np.nan, np.nan)
    near = np.argsort(np.abs(f-mode_frequency))[:points]
    x = f[near]-mode_frequency
    return complex(np.polyval(np.polyfit(x, Y.real[near], 2), 0.0),
                   np.polyval(np.polyfit(x, Y.imag[near], 2), 0.0))


def direct_quality_factor(frequency, admittance, mode_frequency, points=5):
    """B/G at mode_frequency from quadratic fits of the nearest samples
    (sorted frequencies and one-port admittances; nan if the mode is
    outside the samples or G is not positive there).

    At a mode of the port loaded by L (and C), B = 1/(omega L) - omega C
    = (p_m - C/C_m) omega_m C_m, so B/G = (p_m - C/C_m) Q_m to first order
    in the loss: below Q_m by the participation p_m < 1 of L (and by the
    shunt capacitance). stable_modes compares Q_m with omega_m C_m/G.
    """
    Y = _sample_admittance(frequency, admittance, mode_frequency, points)
    return float(Y.imag/Y.real) if Y.real > 0 else float('nan')
