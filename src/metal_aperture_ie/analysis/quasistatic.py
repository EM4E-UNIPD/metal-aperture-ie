"""Quasi-static shunt seen from one port.

Below the first resonance the admittance seen from a port (for example the
junction of a transmon), Y = G + jB, is a capacitance C = B/omega shunted
by a conductance G:

    Q   = B/G               quality factor of the shunt
    tau = C/G = Q/omega     energy decay time of the shunt (the T1 limit of
                            a qubit at this frequency, Esteve, Devoret and
                            Martinis, PRB 34, 158, 1986)
    p   = 1/(Q tan_delta)   participation of a single lossy dielectric
                            with loss tangent tan_delta

The cavity walls and the metal are PEC, so G comes only from the lossy
layers of the background. Points with B <= 0 are flagged in
``capacitive``: the quasi-static quantities do not apply there.

The charging energy E_C = e^2/(2 C h) belongs to the quantization
(``metal_aperture_ie.quantum``).
"""

from dataclasses import dataclass

import numpy as np

from .ports import PortResponse

__all__ = ['ShuntQuantities', 'shunt_quantities', 'background_loss_tangent']


@dataclass(frozen=True)
class ShuntQuantities:
    """Quasi-static quantities of one port, one entry per frequency (SI)."""
    frequency: np.ndarray            # Hz
    admittance: np.ndarray           # S, Y (shunt capacitance included)
    conductance: np.ndarray          # S, G = Re Y
    susceptance: np.ndarray          # S, B = Im Y
    capacitance: np.ndarray          # F, C = B/omega
    quality_factor: np.ndarray       # Q = B/G
    decay_time: np.ndarray           # s, C/G
    loss_tangent: float              # tan_delta used for p (nan if none)
    participation: np.ndarray        # 1/(Q tan_delta) (nan if no tan_delta)
    capacitive: np.ndarray           # bool, B > 0
    shunt_capacitance: float = 0.0   # F, added in parallel to the port


def shunt_quantities(response, port=None, loss_tangent=None,
                     shunt_capacitance=0.0):
    """ShuntQuantities of one port of a PortResponse.

    port: name or index of the port (required when the response has more
    than one): its driving-point admittance Y[:, p, p] is used, with the
    other ports as in the response (see PortResponse.terminate to change
    their terminations). loss_tangent: tan_delta of the only lossy
    material (for example from background_loss_tangent); without it,
    participation is nan. shunt_capacitance [F] (lossless) is added in
    parallel: Y + j omega C_shunt (for example the capacitance of the
    junction).
    """
    if not isinstance(response, PortResponse):
        raise TypeError('response must be a PortResponse (see '
                        'from_impedance and from_admittance for samples).')
    if port is None:
        if response.num_ports != 1:
            raise ValueError('InvalidPorts: the response has '
                             f'{response.num_ports} ports; choose one.')
        port = 0
    p = response.port_index(port)
    f = response.frequencies
    Y = response.admittance[:, p, p]
    if not np.all(np.isfinite(Y)):
        raise ValueError('InvalidAdmittance: the admittance must be finite '
                         '(points not solved yet?).')
    if loss_tangent is None:
        tan_delta = float('nan')
    else:
        tan_delta = float(loss_tangent)
        if not (np.isfinite(tan_delta) and tan_delta > 0):
            raise ValueError('InvalidLossTangent: loss_tangent must be '
                             'finite and positive.')
    C_shunt = float(shunt_capacitance)
    if not (np.isfinite(C_shunt) and C_shunt >= 0):
        raise ValueError('InvalidCapacitance: shunt_capacitance must be '
                         'finite and >= 0.')
    omega = 2*np.pi*f
    Y = Y+1j*omega*C_shunt
    G, B = Y.real, Y.imag
    C = B/omega
    with np.errstate(divide='ignore', invalid='ignore'):
        Q = B/G
        participation = 1/(Q*tan_delta)
        decay_time = C/G
    return ShuntQuantities(
        frequency=f, admittance=Y, conductance=G, susceptance=B,
        capacitance=C, quality_factor=Q, decay_time=decay_time,
        loss_tangent=tan_delta, participation=participation,
        capacitive=B > 0, shunt_capacitance=C_shunt)


def background_loss_tangent(background):
    """tan_delta = -Im(eps_r)/Re(eps_r) of the only lossy layer.

    Returns None for a lossless background and raises if more than one
    layer is lossy (then the single-material participation is undefined).
    """
    lossy = []
    for layer in background.layers:
        eps = complex(layer.eps_r)
        tan_delta = -eps.imag/eps.real
        if tan_delta != 0:
            lossy.append((layer.label, tan_delta))
    if not lossy:
        return None
    if len(lossy) > 1:
        labels = ', '.join(label for label, _ in lossy)
        raise ValueError(f'SeveralLossyLayers: layers {labels} are all '
                         'lossy; pass loss_tangent explicitly.')
    return lossy[0][1]
