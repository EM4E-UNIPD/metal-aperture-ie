"""Black-box quantization of the linear modes of a junction port.

The linear modes of ``analysis.modes`` (the port closed by the linear
inductance L_J and the capacitance C_J of the junction) carry the zero-point
phase at the junction

    phi_m = (2 pi/Phi0) sqrt(hbar/(2 omega_m C_m)),

and, to first order in the quartic term of -E_J (cos phi + phi^2/2) with
phi = sum_m phi_m (a_m + a_m^dagger) (Nigg et al., PRL 108, 240501, 2012),

    alpha_m  = -E_J phi_m^4 / 2             anharmonicity (self-Kerr)
    chi_mn   = -E_J phi_m^2 phi_n^2         cross-Kerr (dispersive shift)
    f'_m     = f_m + alpha_m + 1/2 sum_{n != m} chi_mn

(energies in Hz). For a single mode, omega^2 L_J C = 1 and these reduce to
alpha = -E_C and f'_01 = sqrt(8 E_J E_C) - E_C, the asymptotic transmon.
"""

from dataclasses import dataclass

import numpy as np

from ..analysis.modes import LinearModes
from ..core.constants import FLUX_QUANTUM, HBAR
from .junction import Junction

__all__ = ['BlackBoxModes', 'blackbox_quantize']

#: Relative tolerance of the agreement between the inductance and the
#: capacitance of the linear modes and those of the junction.
CONSISTENCY = 1e-12


@dataclass(frozen=True)
class BlackBoxModes:
    """Linear modes with their Kerr quantities, energies in Hz."""
    linear: LinearModes
    phase_zpf: np.ndarray          # phi_m at the junction
    anharmonicity: np.ndarray      # alpha_m [Hz]
    cross_kerr: np.ndarray         # chi_mn [Hz], M-by-M, diagonal = alpha
    dressed_frequency: np.ndarray  # f'_m [Hz]
    josephson_energy: float        # E_J/h [Hz]

    @property
    def frequency(self):
        """Linear mode frequencies f_m [Hz]."""
        return self.linear.frequency

    @property
    def participation(self):
        return self.linear.participation


def blackbox_quantize(modes, junction):
    """BlackBoxModes of the linear modes of a port closed by the junction.

    modes: LinearModes (analysis.linear_modes, or stable_modes(...).modes)
    computed with inductance = junction.inductance and capacitance =
    junction.capacitance; checked within CONSISTENCY.
    """
    if not isinstance(modes, LinearModes):
        raise TypeError('modes must be LinearModes (analysis.linear_modes).')
    if not isinstance(junction, Junction):
        raise TypeError('junction must be a Junction.')
    if abs(modes.inductance/junction.inductance-1) > CONSISTENCY:
        raise ValueError(
            f'JunctionMismatch: the modes were computed with L = '
            f'{modes.inductance:.9g} H, the junction has L_J = '
            f'{junction.inductance:.9g} H.')
    if abs(modes.shunt_capacitance-junction.capacitance) > CONSISTENCY*max(
            junction.capacitance, np.finfo(float).tiny):
        raise ValueError(
            f'JunctionCapacitanceMismatch: the modes were computed with C = '
            f'{modes.shunt_capacitance:.6g} F, the junction has C_J = '
            f'{junction.capacitance:.6g} F.')
    E_J = junction.josephson_energy
    omega = 2*np.pi*modes.frequency
    phase = 2*np.pi/FLUX_QUANTUM*np.sqrt(HBAR/(2*omega*modes.capacitance))
    chi = -E_J*np.outer(phase**2, phase**2)
    alpha = -E_J*phase**4/2
    np.fill_diagonal(chi, alpha)
    off_diagonal = chi.sum(axis=1)-np.diag(chi)
    return BlackBoxModes(linear=modes, phase_zpf=phase, anharmonicity=alpha,
                         cross_kerr=chi,
                         dressed_frequency=modes.frequency+alpha
                         + 0.5*off_diagonal, josephson_energy=E_J)
