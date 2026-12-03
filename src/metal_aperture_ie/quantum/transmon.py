"""Transmon from the quasi-static shunt seen by the junction.

With C_sigma the shunt capacitance of ``analysis.quasistatic`` (the
capacitance of the junction included), the charging energy is

    E_C/h = e^2/(2 C_sigma h),

and the Hamiltonian of the transmon

    H = 4 E_C (n - n_g)^2 - E_J cos(phi)

is diagonalized in the charge basis n = -n_cut..n_cut (tridiagonal:
4 E_C (n - n_g)^2 on the diagonal, -E_J/2 off it). The transition
frequencies are given at n_g = 1/4, where E_m(n_g) equals its average over
n_g in the asymptotic form E_m(1/4) - eps_m/2 cos(2 pi n_g) (Koch et al.,
PRA 76, 042319, 2007, eq. 2.18); the charge dispersion is
eps_m = E_m(1/2) - E_m(0). All energies are in Hz (E/h).

transmon_bounds takes the shunts of the metal solver (lower bound of C on
complementary meshes) and of the aperture solver (upper bound) and gives
the transmon quantities at both ends of the interval.
"""

from dataclasses import dataclass
from math import factorial

import numpy as np
import scipy.linalg

from ..analysis.quasistatic import ShuntQuantities
from ..core.constants import ELEMENTARY_CHARGE, FLUX_QUANTUM, PLANCK
from .junction import Junction

__all__ = ['TransmonSpectrum', 'TransmonBounds', 'charging_energy',
           'transmon_levels', 'transmon_spectrum', 'self_consistent_qubit',
           'transmon_bounds']


def charging_energy(capacitance):
    """E_C/h = e^2/(2 C h) [Hz] of a capacitance [F] (scalar or array;
    inf or negative where C is not positive)."""
    C = np.asarray(capacitance, dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        return ELEMENTARY_CHARGE**2/(2*C*PLANCK)


@dataclass(frozen=True)
class TransmonSpectrum:
    """Spectrum of H = 4E_C(n-n_g)^2 - E_J cos(phi); energies in Hz."""
    josephson_energy: float            # E_J/h
    charging_energy: float             # E_C/h
    ratio: float                       # E_J/E_C
    junction_inductance: float         # H, L_J = (Phi0/2pi)^2/E_J
    plasma_frequency: float            # Hz, sqrt(8 E_J E_C)
    levels: np.ndarray                 # E_m(1/4)-E_0(1/4), m = 0..num_levels-1
    f01: float                         # Hz, at n_g = 1/4
    f12: float                         # Hz, at n_g = 1/4
    anharmonicity: float               # Hz, f12 - f01
    f01_asymptotic: float              # Hz, sqrt(8 E_J E_C) - E_C
    charge_dispersion: np.ndarray      # Hz, eps_m = E_m(1/2) - E_m(0)
    charge_dispersion_asymptotic: np.ndarray   # Hz, Koch et al. eq. 2.19
    charge_dispersion_resolved: np.ndarray     # bool, see transmon_spectrum
    f01_dispersion: float              # Hz, |eps_1 - eps_0|
    n_cut: int


def _validate_spectrum_input(josephson_energy, charging_energy, num_levels,
                             n_cut):
    EJ, EC = float(josephson_energy), float(charging_energy)
    if not (np.isfinite(EJ) and EJ > 0 and np.isfinite(EC) and EC > 0):
        raise ValueError('InvalidEnergy: E_J and E_C must be finite and '
                         'positive.')
    if int(num_levels) != num_levels or num_levels < 3:
        raise ValueError('InvalidNumLevels: num_levels must be an integer '
                         '>= 3.')
    if n_cut is None:
        n_cut = max(20, int(np.ceil(10*(EJ/(8*EC))**0.25))+2*int(num_levels))
    if int(n_cut) != n_cut or 2*n_cut+1 < num_levels:
        raise ValueError('InvalidNCut: n_cut must be an integer with '
                         '2*n_cut+1 >= num_levels.')
    return EJ, EC, int(n_cut)


def transmon_levels(josephson_energy, charging_energy, offset_charge=0.0,
                    num_levels=3, n_cut=None):
    """Lowest eigenvalues [Hz] of H in the charge basis, not shifted."""
    EJ, EC, n_cut = _validate_spectrum_input(josephson_energy, charging_energy,
                                             num_levels, n_cut)
    n = np.arange(-n_cut, n_cut+1, dtype=np.float64)
    return scipy.linalg.eigh_tridiagonal(
        4*EC*(n-offset_charge)**2, np.full(n.size-1, -EJ/2),
        eigvals_only=True, select='i', select_range=(0, num_levels-1))


def transmon_spectrum(josephson_energy, charging_energy, num_levels=4,
                      n_cut=None):
    """Transition frequencies, anharmonicity and charge dispersion [Hz].

    josephson_energy and charging_energy are E_J/h and E_C/h [Hz] (for
    example Junction.josephson_energy and charging_energy of the shunt
    capacitance). n_cut defaults to a value that grows with
    (E_J/E_C)^(1/4), the width of the low-lying states in the charge basis.

    eps_m decays as exp(-sqrt(8 E_J/E_C)) and, for E_J/E_C above a few
    hundred, falls below the rounding of E_m(1/2) - E_m(0) (two numbers of
    size ~E_J). Where |eps_m| is below 1000 eps |E_m| the asymptotic value
    of Koch et al. replaces it and charge_dispersion_resolved is False.
    """
    EJ, EC, n_cut = _validate_spectrum_input(josephson_energy, charging_energy,
                                             num_levels, n_cut)
    E = {ng: transmon_levels(EJ, EC, ng, num_levels, n_cut)
         for ng in (0.0, 0.25, 0.5)}
    levels = E[0.25]-E[0.25][0]
    m = np.arange(num_levels)
    asymptotic = np.array([
        (-1)**k*EC*2**(4*k+5)/factorial(k)*np.sqrt(2/np.pi)
        * (EJ/(2*EC))**(k/2+0.75)*np.exp(-np.sqrt(8*EJ/EC)) for k in m])
    dispersion = E[0.5]-E[0.0]
    resolution = 1000*np.finfo(float).eps*np.maximum(np.abs(E[0.5]),
                                                     np.abs(E[0.0]))
    resolved = np.abs(dispersion) > resolution
    dispersion = np.where(resolved, dispersion, asymptotic)
    return TransmonSpectrum(
        josephson_energy=EJ, charging_energy=EC, ratio=EJ/EC,
        junction_inductance=(FLUX_QUANTUM/(2*np.pi))**2/(EJ*PLANCK),
        plasma_frequency=np.sqrt(8*EJ*EC), levels=levels,
        f01=levels[1], f12=levels[2]-levels[1],
        anharmonicity=(levels[2]-levels[1])-levels[1],
        f01_asymptotic=np.sqrt(8*EJ*EC)-EC, charge_dispersion=dispersion,
        charge_dispersion_asymptotic=asymptotic,
        charge_dispersion_resolved=resolved,
        f01_dispersion=abs(dispersion[1]-dispersion[0]), n_cut=n_cut)


def _check_shunt(shunt, junction, name):
    if not isinstance(shunt, ShuntQuantities):
        raise TypeError(f'{name} must be ShuntQuantities (see '
                        'analysis.shunt_quantities).')
    if junction is not None and shunt.shunt_capacitance != \
            junction.capacitance:
        raise ValueError(
            f'JunctionCapacitanceMismatch: the junction has C_J = '
            f'{junction.capacitance:.6g} F but {name} includes '
            f'{shunt.shunt_capacitance:.6g} F; pass it to shunt_quantities '
            'as shunt_capacitance.')


def self_consistent_qubit(shunt, junction):
    """Frequency where f01(E_J, E_C(f)) = f, by linear interpolation.

    shunt: ShuntQuantities of the junction port along a sweep (in any
    order: sorted here), with the capacitance of the junction already included
    (shunt_capacitance = junction.capacitance). Returns a dict with f01 and
    the quantities interpolated there (crossings: their number), or None
    if f01 - f does not change sign on the capacitive points.
    """
    _check_shunt(shunt, junction, 'shunt')
    if not isinstance(junction, Junction):
        raise TypeError('junction must be a Junction.')
    # Crossings are looked for between neighbouring frequencies: a sweep
    # keeps its points in the order of the frequencies it was given.
    order = np.argsort(shunt.frequency)
    frequency = shunt.frequency[order]
    capacitance = shunt.capacitance[order]
    E_J = junction.josephson_energy
    E_C = charging_energy(capacitance)
    mismatch = np.full(frequency.size, np.nan)
    for k in np.flatnonzero(shunt.capacitive[order]):
        mismatch[k] = transmon_spectrum(E_J, E_C[k]).f01-frequency[k]
    crossings = np.flatnonzero(np.isfinite(mismatch[:-1])
                               & np.isfinite(mismatch[1:])
                               & (np.sign(mismatch[:-1])
                                  != np.sign(mismatch[1:])))
    if crossings.size == 0:
        return None
    k = crossings[0]
    t = mismatch[k]/(mismatch[k]-mismatch[k+1])

    def interpolate(values):
        return (1-t)*values[k]+t*values[k+1]

    f01 = interpolate(frequency)
    E_C01 = interpolate(E_C)
    spectrum = transmon_spectrum(E_J, E_C01)
    return {'f01': f01, 'charging_energy': E_C01,
            'quality_factor': interpolate(shunt.quality_factor[order]),
            'decay_time': interpolate(shunt.decay_time[order]),
            'capacitance': interpolate(capacitance),
            'anharmonicity': spectrum.anharmonicity, 'ratio': spectrum.ratio,
            'josephson_energy': E_J, 'crossings': int(crossings.size)}


@dataclass(frozen=True)
class TransmonBounds:
    """Transmon quantities over the complementary interval of C.

    Each tuple holds (value at C_metal, value at the centre of the
    interval, value at C_aperture); energies in Hz. The spectrum tuples
    are nan without a junction.
    """
    frequency: float
    capacitance: tuple                 # F
    charging_energy: tuple             # Hz
    quality_factor: tuple              # B/G of each solver (centre: mean)
    f01: tuple                         # Hz
    anharmonicity: tuple               # Hz
    ratio: tuple                       # E_J/E_C
    josephson_energy: float            # Hz (nan without a junction)
    junction_capacitance: float        # F, included in the capacitances
    ordered: bool                      # C_metal <= C_aperture


def transmon_bounds(metal, aperture, junction=None):
    """Transmon quantities over the interval [C_metal, C_aperture].

    metal, aperture: ShuntQuantities of the junction port at one and the
    same frequency, from the metal solver (lower bound of C) and from the
    aperture solver on the complementary mesh (upper bound), with the
    capacitance of the junction included (shunt_capacitance =
    junction.capacitance). Without a junction only C, E_C and Q are given.
    f01 and |anharmonicity| decrease as C grows, so the ends of the
    interval bound them too. ordered is False when C_metal > C_aperture
    (meshes not complementary, or far from the quasi-static regime).
    """
    for shunt, name in ((metal, 'metal'), (aperture, 'aperture')):
        _check_shunt(shunt, junction, name)
        if np.size(shunt.frequency) != 1:
            raise ValueError(f'InvalidShunt: {name} must hold one frequency.')
    if float(metal.frequency.ravel()[0]) != float(
            aperture.frequency.ravel()[0]):
        raise ValueError('FrequencyMismatch: metal and aperture must be at '
                         'the same frequency.')
    if junction is None and metal.shunt_capacitance != \
            aperture.shunt_capacitance:
        raise ValueError('JunctionCapacitanceMismatch: the two shunts '
                         'include different capacitances.')
    C = [float(s.capacitance.ravel()[0]) for s in (metal, aperture)]
    Q = [float(s.quality_factor.ravel()[0]) for s in (metal, aperture)]
    capacitance = (C[0], 0.5*(C[0]+C[1]), C[1])
    charging = tuple(float(charging_energy(c)) for c in capacitance)
    if junction is None:
        E_J = float('nan')
        f01 = anharmonicity = ratio = (float('nan'),)*3
    else:
        E_J = junction.josephson_energy
        spectra = [transmon_spectrum(E_J, E_C) for E_C in charging]
        f01 = tuple(sp.f01 for sp in spectra)
        anharmonicity = tuple(sp.anharmonicity for sp in spectra)
        ratio = tuple(sp.ratio for sp in spectra)
    return TransmonBounds(
        frequency=float(metal.frequency.ravel()[0]), capacitance=capacitance,
        charging_energy=charging,
        quality_factor=(Q[0], 0.5*(Q[0]+Q[1]), Q[1]), f01=f01,
        anharmonicity=anharmonicity, ratio=ratio, josephson_energy=E_J,
        junction_capacitance=metal.shunt_capacitance, ordered=C[0] <= C[1])
