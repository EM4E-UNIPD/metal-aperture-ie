"""Physical constants and shared defaults."""

import numpy as np

#: Vacuum permeability [H/m].
MU0 = 4*np.pi*1e-7
#: Vacuum permittivity [F/m]: 1/(MU0 c^2) with c = 299 792 458 m/s, to the
#: 12 digits of the literal of the Fortran static kernels
#: (P_assemble7_par.F90: epsilon0 = 8.85418781762d-12), so that Python and
#: Fortran use one value.
EPS0 = 8.85418781762e-12

# Exact SI 2019 values, used by the quantization
# (metal_aperture_ie.quantum).
#: Elementary charge [C].
ELEMENTARY_CHARGE = 1.602176634e-19
#: Planck constant [J s].
PLANCK = 6.62607015e-34
#: Boltzmann constant [J/K].
BOLTZMANN = 1.380649e-23
#: Superconducting flux quantum h/(2e) [Wb].
FLUX_QUANTUM = PLANCK/(2*ELEMENTARY_CHARGE)
#: Reduced Planck constant [J s].
HBAR = PLANCK/(2*np.pi)

#: Default modal cutoff m_max = n_max of both solvers.
DEFAULT_MODE_CUTOFF = 9
