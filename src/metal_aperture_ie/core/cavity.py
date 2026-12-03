"""Layered cavity background, cavity modes and modal TE/TM weights.

The metal plane at ``z_metal`` splits the cavity into two stacks of layers
shorted by the bottom and top walls. For every cavity mode (m, n) each
stack is a cascade of transmission lines (TE and TM); the modal impedance
seen by the metal is the parallel of the two input impedances, and the
aperture admittance is its inverse (duality).

The high-kt asymptote (the 'efie_static' model) is the Fourier symbol of
the static kernels restored in closed form by the static completion.

Work split: :func:`enumerate_cavity_modes` and
:func:`prepare_modal_background` hold everything that does not depend on
frequency; the ``*_impedance`` and ``*_admittance`` functions evaluate one
frequency, vectorized over the modes.
"""

from dataclasses import dataclass

import numpy as np

from .constants import DEFAULT_MODE_CUTOFF, EPS0, MU0

__all__ = ['Layer', 'LayeredBackground', 'CavityModes', 'ModalBackground',
           'enumerate_cavity_modes', 'prepare_modal_background',
           'modal_impedance', 'high_kt_impedance',
           'modal_impedance_remainder', 'modal_admittance',
           'high_kt_admittance', 'modal_admittance_remainder']


# --- background -----------------------------------------------------------

@dataclass(frozen=True)
class Layer:
    """Homogeneous, non-magnetic layer z_bot <= z <= z_top [m].

    eps_r is the complex relative permittivity (exp(+j omega t): losses
    have a negative imaginary part).
    """
    z_bot: float
    z_top: float
    eps_r: complex
    label: str = ''


@dataclass(frozen=True)
class LayeredBackground:
    """Rectangular PEC cavity [0, dim_x] x [0, dim_y] x [0, dim_z] filled
    by layers, with the metal (or aperture) plane at z_metal.

    The layers must be ordered, contiguous, fill [0, dim_z] and have
    positive thickness; z_metal must coincide with an interface between
    two layers. Tolerance: 1e-12 dim_z. Checked on construction.
    """
    dim_x: float
    dim_y: float
    dim_z: float
    z_metal: float
    layers: tuple
    name: str = ''

    def __post_init__(self):
        layers = tuple(Layer(float(layer.z_bot), float(layer.z_top),
                             complex(layer.eps_r), str(layer.label))
                       for layer in self.layers)
        object.__setattr__(self, 'layers', layers)
        for field in ('dim_x', 'dim_y', 'dim_z', 'z_metal'):
            object.__setattr__(self, field, float(getattr(self, field)))
        _validate_background(self)

    @property
    def tolerance(self):
        """Geometric tolerance of the layer stack [m]."""
        return 1e-12*self.dim_z


def _validate_background(background):
    prefix = 'InvalidBackground: '
    dimensions = np.array([background.dim_x, background.dim_y,
                           background.dim_z])
    if not (np.all(np.isfinite(dimensions)) and np.all(dimensions > 0)):
        raise ValueError(f'{prefix}The cavity dimensions must be finite '
                         'positive real scalars.')
    z_metal = background.z_metal
    if not (np.isfinite(z_metal) and 0 < z_metal < background.dim_z):
        raise ValueError(f'{prefix}z_metal must lie strictly inside the '
                         'cavity.')
    layers = background.layers
    if not layers:
        raise ValueError(f'{prefix}layers must be a nonempty sequence.')
    z_bot = np.array([layer.z_bot for layer in layers])
    z_top = np.array([layer.z_top for layer in layers])
    eps_r = np.array([layer.eps_r for layer in layers])
    tolerance = background.tolerance
    if (not np.all(np.isfinite(z_bot)) or not np.all(np.isfinite(z_top))
            or np.any(z_top-z_bot <= tolerance)):
        raise ValueError(f'{prefix}Layer limits must be finite, ordered, and '
                         'have positive thickness.')
    if (abs(z_bot[0]) > tolerance
            or abs(z_top[-1]-background.dim_z) > tolerance
            or np.any(np.abs(z_bot[1:]-z_top[:-1]) > tolerance)):
        raise ValueError(f'{prefix}Layers must be ordered, contiguous, and '
                         'fill the cavity height.')
    if not (np.all(np.isfinite(eps_r)) and np.all(eps_r.real > 0)):
        raise ValueError(f'{prefix}Every layer permittivity must be finite '
                         'with positive real part.')
    interfaces = np.unique(np.concatenate([z_bot, z_top]))
    if np.min(np.abs(interfaces-z_metal)) > tolerance:
        raise ValueError(f'{prefix}z_metal must coincide with a layer '
                         'interface.')


# --- modes ----------------------------------------------------------------

@dataclass(frozen=True)
class CavityModes:
    """Cavity modes (m, n) != (0, 0), 0 <= m <= m_max, 0 <= n <= n_max,
    m running fastest (MATLAB ndgrid order).

    Every pair carries a TE field; a TM field exists only for m, n >= 1
    (``is_tm``): for m = 0 or n = 0 the TM projection vanishes identically.
    alpha = 4 c_m c_n / (dim_x dim_y), c_0 = 1/2, c_p = 1 otherwise.
    """
    m: np.ndarray          # float
    n: np.ndarray          # float
    kx: np.ndarray
    ky: np.ndarray
    kappa: np.ndarray      # |k_t|
    alpha: np.ndarray
    is_tm: np.ndarray      # bool
    m_max: int
    n_max: int
    dim_x: float
    dim_y: float

    @property
    def num_modes(self):
        return self.m.size


def enumerate_cavity_modes(dim_x, dim_y, m_max=DEFAULT_MODE_CUTOFF,
                           n_max=DEFAULT_MODE_CUTOFF):
    """Modes of the rectangular cross-section dim_x x dim_y."""
    for value, name in ((dim_x, 'dim_x'), (dim_y, 'dim_y')):
        if not (np.isscalar(value) and np.isfinite(value) and value > 0):
            raise ValueError(f'InvalidDimension: {name} must be a finite '
                             'positive scalar.')
    for value, name in ((m_max, 'm_max'), (n_max, 'n_max')):
        if not (np.isscalar(value) and np.isfinite(value) and value >= 1
                and value == int(value)):
            raise ValueError(f'InvalidCutoff: {name} must be a positive '
                             'integer.')
    m_max, n_max = int(m_max), int(n_max)
    M, N = np.meshgrid(np.arange(m_max+1), np.arange(n_max+1), indexing='ij')
    M, N = M.ravel(order='F'), N.ravel(order='F')
    keep = (M != 0) | (N != 0)
    m = M[keep].astype(np.float64)
    n = N[keep].astype(np.float64)
    kx = m*np.pi/dim_x
    ky = n*np.pi/dim_y
    c_m = 0.5+0.5*(m > 0)
    c_n = 0.5+0.5*(n > 0)
    return CavityModes(m=m, n=n, kx=kx, ky=ky, kappa=np.hypot(kx, ky),
                       alpha=4*c_m*c_n/(dim_x*dim_y),
                       is_tm=(m > 0) & (n > 0), m_max=m_max, n_max=n_max,
                       dim_x=float(dim_x), dim_y=float(dim_y))


# --- frequency-independent modal data -------------------------------------

@dataclass(frozen=True)
class ModalBackground:
    """Frequency-independent data of the modal weights.

    below/above: (eps_r, thickness) of the layers of each side, ordered
    from the shorted wall towards z_metal (cascade order). eps_below and
    eps_above are the absolute permittivities adjacent to z_metal.
    """
    background: LayeredBackground
    modes: CavityModes
    kt2: np.ndarray
    below: tuple
    above: tuple
    eps_below: complex
    eps_above: complex

    @property
    def duality_scale(self):
        """s = 2 (eps_below + eps_above) / mu0: K_inf = s D_inf."""
        return 2*(self.eps_below+self.eps_above)/MU0


def prepare_modal_background(background, modes):
    """Collect the frequency-independent data of background and modes."""
    if not isinstance(background, LayeredBackground):
        raise TypeError('background must be a LayeredBackground.')
    if (modes.dim_x, modes.dim_y) != (background.dim_x, background.dim_y):
        raise ValueError('ModesMismatch: the modes were enumerated for '
                         'another cross-section.')
    below, above = _side_stacks(background)
    eps_below, eps_above = _adjacent_permittivities(background)
    return ModalBackground(background=background, modes=modes,
                           kt2=modes.kx**2+modes.ky**2, below=below,
                           above=above, eps_below=eps_below,
                           eps_above=eps_above)


def _side_stacks(background):
    """(eps_r, thickness) of the layers below and above z_metal, each side
    ordered from its shorted wall towards z_metal (cascade order)."""
    z = background.z_metal
    below = tuple((layer.eps_r, min(layer.z_top, z)-layer.z_bot)
                  for layer in background.layers if layer.z_bot < z)
    above = tuple((layer.eps_r, layer.z_top-max(layer.z_bot, z))
                  for layer in reversed(background.layers) if layer.z_top > z)
    return below, above


def _adjacent_permittivities(background):
    """Absolute permittivities of the layers just below and above z_metal."""
    z = background.z_metal
    z_bot = np.array([layer.z_bot for layer in background.layers])
    z_top = np.array([layer.z_top for layer in background.layers])
    tolerance = background.tolerance
    below = np.flatnonzero((z_bot < z-tolerance) & (z_top >= z-tolerance))
    above = np.flatnonzero((z_bot <= z+tolerance) & (z_top > z+tolerance))
    return (EPS0*background.layers[below[-1]].eps_r,
            EPS0*background.layers[above[0]].eps_r)


# --- one frequency --------------------------------------------------------

def _angular_frequency(frequency):
    if not (np.isscalar(frequency) and np.isrealobj(frequency)
            and np.isfinite(frequency) and frequency > 0):
        raise ValueError('InvalidFrequency: frequency must be a finite '
                         'positive scalar [Hz].')
    return 2*np.pi*frequency


def _side_impedances(stack, omega, k0, kt2):
    """Input TE/TM impedances of a stack shorted by the cavity wall."""
    Z_TE = np.zeros(kt2.shape, dtype=np.complex128)
    Z_TM = np.zeros(kt2.shape, dtype=np.complex128)
    for eps_r, thickness in stack:
        kz = np.sqrt((k0**2*eps_r-kt2).astype(np.complex128))
        Z0_TE = omega*MU0/kz
        Z0_TM = kz/(omega*EPS0*eps_r)
        tangent = np.tan(kz*thickness)
        Z_TE = Z0_TE*(Z_TE+1j*Z0_TE*tangent)/(Z0_TE+1j*Z_TE*tangent)
        Z_TM = Z0_TM*(Z_TM+1j*Z0_TM*tangent)/(Z0_TM+1j*Z_TM*tangent)
    return Z_TE, Z_TM


def modal_impedance(prepared, frequency):
    """Exact TE/TM impedances (Z_TE, Z_TM) seen by the metal plane, one
    entry per mode. Raises ValueError at a cavity resonance (non-finite
    impedance)."""
    omega = _angular_frequency(frequency)
    k0 = omega*np.sqrt(MU0*EPS0)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        bottom_TE, bottom_TM = _side_impedances(prepared.below, omega, k0,
                                                prepared.kt2)
        top_TE, top_TM = _side_impedances(prepared.above, omega, k0,
                                          prepared.kt2)
        Z_TE = bottom_TE*top_TE/(bottom_TE+top_TE)
        Z_TM = bottom_TM*top_TM/(bottom_TM+top_TM)
    if not (np.all(np.isfinite(Z_TE)) and np.all(np.isfinite(Z_TM))):
        raise ValueError('SingularModalImpedance: a cavity mode resonates at '
                         f'{frequency} Hz (non-finite modal impedance).')
    return Z_TE, Z_TM


def high_kt_impedance(prepared, frequency):
    """'efie_static' asymptote: Z_TE = j omega mu0/(2 kappa), Z_TM = Z_TE +
    kappa/(j omega (eps_below + eps_above))."""
    omega = _angular_frequency(frequency)
    kappa = prepared.modes.kappa
    vector_term = 1j*omega*MU0/(2*kappa)
    scalar_term = kappa/(1j*omega*(prepared.eps_below+prepared.eps_above))
    return vector_term, vector_term+scalar_term


def modal_impedance_remainder(prepared, frequency):
    """Z - Z_inf (TE, TM): weights of the modal part of the metal operator."""
    Z_TE, Z_TM = modal_impedance(prepared, frequency)
    asymptotic_TE, asymptotic_TM = high_kt_impedance(prepared, frequency)
    return Z_TE-asymptotic_TE, Z_TM-asymptotic_TM


def modal_admittance(prepared, frequency):
    """Exact aperture weights Y_TE = 1/Z_TE, Y_TM = 1/Z_TM. Raises
    ValueError where a modal impedance vanishes (singular DtN operator)."""
    Z_TE, Z_TM = modal_impedance(prepared, frequency)
    with np.errstate(divide='ignore', invalid='ignore'):
        Y_TE, Y_TM = 1/Z_TE, 1/Z_TM
    if not (np.all(np.isfinite(Y_TE)) and np.all(np.isfinite(Y_TM))):
        raise ValueError('SingularModalAdmittance: a modal impedance vanishes '
                         f'at {frequency} Hz; the aperture operator is '
                         'singular there.')
    return Y_TE, Y_TM


def high_kt_admittance(prepared, frequency):
    """'efie_static' asymptote of the aperture: Y_TE = 2 kappa/(j omega
    mu0) + j omega (eps_below + eps_above)/kappa, Y_TM = j omega
    (eps_below + eps_above)/kappa."""
    omega = _angular_frequency(frequency)
    kappa = prepared.modes.kappa
    strong_term = 2*kappa/(1j*omega*MU0)
    weak_term = 1j*omega*(prepared.eps_below+prepared.eps_above)/kappa
    return strong_term+weak_term, weak_term


def modal_admittance_remainder(prepared, frequency):
    """Y - Y_inf (TE, TM): weights of the modal part of the aperture
    operator (TM entries meaningful only where modes.is_tm)."""
    Y_TE, Y_TM = modal_admittance(prepared, frequency)
    asymptotic_TE, asymptotic_TM = high_kt_admittance(prepared, frequency)
    return Y_TE-asymptotic_TE, Y_TM-asymptotic_TM
