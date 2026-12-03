"""Resonant modes of the layered box.

The package is a rectangular PEC box dim_x x dim_y x dim_z filled with the
layers of the background; the chip metal lies on the plane z_metal. For a
transverse mode (m, n) every layer is a transmission line along z, shorted
by the walls at z = 0 and z = dim_z. With X_bot and X_top the reactances
seen at z_metal looking down and up (the side impedances of
``metal_aperture_ie.core.cavity``, lossless permittivities):

* empty box (no metal on the plane), configuration 'box': the transverse
  resonance X_bot + X_top = 0, written as

      sin(arctan(X_bot/eta0) + arctan(X_top/eta0)) = 0

  so that modes with X_bot and X_top both infinite (maximum of the
  tangential E on the plane) are found too. X_bot = X_top = 0 gives a mode
  with no tangential E on the plane, which cannot couple to currents
  there: coupled = False;
* metal over the whole plane, configuration 'closed': two separate
  cavities, X_bot = 0 (region 'below') or X_top = 0 (region 'above').

A real chip (metal with slots) has modes between the two limits: a large
ground plane with thin slots is close to 'closed', a few small pads are
close to 'box'. These are the candidate box modes; their actual frequency
and coupling come from the solvers.

TE modes need (m, n) != (0, 0); TM modes need m, n >= 1. Frequencies are
found from the sign changes of these functions on a grid (points_per_mode
per expected mode spacing) refined by Brent's method; a sign change at a
pole or a jump (where the function does not vanish) is discarded.
Dielectric losses are ignored (Re eps_r).
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from ..core.cavity import LayeredBackground, _side_impedances, _side_stacks
from ..core.constants import EPS0, MU0

__all__ = ['BoxModes', 'find_box_modes']


@dataclass(frozen=True)
class BoxModes:
    """Modes sorted by frequency, one entry per mode."""
    frequency: np.ndarray          # Hz
    m: np.ndarray
    n: np.ndarray
    polarization: np.ndarray       # 'TE' or 'TM' (to z)
    region: np.ndarray             # 'box', 'below' or 'above'
    coupled: np.ndarray            # bool: tangential E on the plane ('box')
    configuration: str             # 'box' or 'closed'
    f_max: float


def find_box_modes(background, f_max, configuration='box', f_min=0.0,
                   points_per_mode=40):
    """Modes of the empty box or of the two closed cavities, f_min to f_max
    [Hz]. configuration: 'box' (no metal on z_metal) or 'closed' (metal
    over the whole cross-section). Returns BoxModes."""
    if not isinstance(background, LayeredBackground):
        raise TypeError('background must be a LayeredBackground.')
    if configuration not in ('box', 'closed'):
        raise ValueError("InvalidConfiguration: configuration must be 'box' "
                         "or 'closed'.")
    if not (np.isfinite(f_max) and f_max > f_min >= 0):
        raise ValueError('InvalidRange: need 0 <= f_min < f_max.')
    c0 = 1/np.sqrt(MU0*EPS0)
    eta0 = np.sqrt(MU0/EPS0)
    below, above = (tuple((float(np.real(eps_r)), thickness)
                          for eps_r, thickness in side)
                    for side in _side_stacks(background))
    eps_max = max(eps_r for eps_r, _ in below+above)
    # Spacing of the modes along z: at least c/(2 dim_z sqrt(eps_max)).
    spacing = c0/(2*background.dim_z*np.sqrt(eps_max))
    kt_max = 2*np.pi*f_max*np.sqrt(eps_max)/c0
    m_max = int(np.floor(kt_max*background.dim_x/np.pi))
    n_max = int(np.floor(kt_max*background.dim_y/np.pi))

    found = []
    for m in range(m_max+1):
        for n in range(n_max+1):
            kx, ky = m*np.pi/background.dim_x, n*np.pi/background.dim_y
            kt = np.hypot(kx, ky)
            if kt == 0 or kt > kt_max:
                continue
            # No mode below the cutoff of the densest layer.
            f_low = max(f_min, 0.999*c0*kt/(2*np.pi*np.sqrt(eps_max)))
            if f_low >= f_max:
                continue
            count = max(200, int(points_per_mode*(f_max-f_low)/spacing))
            grid = np.linspace(f_low, f_max, count)
            kt2 = np.float64(kx**2+ky**2)
            for polarization in ('TE', 'TM'):
                if polarization == 'TM' and (m == 0 or n == 0):
                    continue

                def sides(f, polarization=polarization):
                    return _side_reactances(below, above, kt2, f,
                                            polarization)
                for region, function in _resonance_functions(
                        sides, configuration, eta0):
                    for f in _zeros(function, grid):
                        coupled = True
                        if region == 'box':
                            X_bot, X_top = sides(f)
                            coupled = max(abs(X_bot), abs(X_top)) > 1e-6*eta0
                        found.append((f, m, n, polarization, region, coupled))
    found.sort(key=lambda row: row[0])
    columns = list(zip(*found)) if found else [()]*6
    return BoxModes(
        frequency=np.array(columns[0], dtype=float),
        m=np.array(columns[1], dtype=int), n=np.array(columns[2], dtype=int),
        polarization=np.array(columns[3], dtype=object),
        region=np.array(columns[4], dtype=object),
        coupled=np.array(columns[5], dtype=bool),
        configuration=configuration, f_max=float(f_max))


def _side_reactances(below, above, kt2, frequency, polarization):
    """(X_bot, X_top) at z_metal; at the exact cutoff of a layer (kz = 0,
    where the line formula gives 0*inf) the finite limit is taken just
    above it."""
    def reactances(frequency):
        omega = 2*np.pi*frequency
        k0 = omega*np.sqrt(MU0*EPS0)
        index = 0 if polarization == 'TE' else 1
        return np.imag(np.array([
            _side_impedances(below, omega, k0, kt2)[index],
            _side_impedances(above, omega, k0, kt2)[index]]))
    frequency = np.asarray(frequency, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        X = reactances(frequency)
        bad = ~np.all(np.isfinite(X), axis=0)
        if np.any(bad):
            X = np.where(bad, reactances(frequency*(1+1e-13)), X)
    return X[0], X[1]


def _resonance_functions(sides, configuration, eta0):
    """(region, f -> function whose zeros are the modes)."""
    if configuration == 'box':
        def resonance(f):
            X_bot, X_top = sides(f)
            return np.sin(np.arctan(X_bot/eta0)+np.arctan(X_top/eta0))
        return [('box', resonance)]
    return [('below', lambda f: sides(f)[0]),
            ('above', lambda f: sides(f)[1])]


def _zeros(function, grid):
    """Zeros of function on the grid: sign changes refined by brentq,
    excluding the sign changes at poles (|function| grows there)."""
    values = function(grid)
    zeros = []
    for k in np.flatnonzero(np.sign(values[:-1])*np.sign(values[1:]) < 0):
        a, b = grid[k], grid[k+1]
        root = brentq(function, a, b, xtol=1e-12*b,
                      rtol=4*np.finfo(float).eps)
        if abs(function(root)) <= 1e-6*max(abs(values[k]), abs(values[k+1])):
            zeros.append(root)
    zeros += [f for f, value in zip(grid, values) if value == 0]
    return zeros
