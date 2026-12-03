"""Classical analysis of the solver results: port matrices and their
terminations, quasi-static shunt quantities and box modes.

This subpackage never imports ``metal_aperture_ie.quantum``: the
classical analysis can be completed without the quantization, which uses
its results.
"""

from .box_modes import BoxModes, find_box_modes
from .foster import (BareModes, FosterCircuit, NormalModes, bare_modes,
                     fold_background, foster_circuit, normal_modes)
from .modes import (LinearModes, StableModes, direct_quality_factor,
                    linear_modes, stable_modes)
from .ports import (PortResponse, add_series_impedance, from_admittance,
                    from_impedance, port_response, scattering,
                    terminate_ports)
from .quasistatic import (ShuntQuantities, background_loss_tangent,
                          shunt_quantities)
from .rational import (PassivityReport, RationalModel, enforce_passivity,
                       fit_rational, vector_fit)

__all__ = ['BoxModes', 'find_box_modes', 'BareModes', 'FosterCircuit',
           'NormalModes', 'bare_modes', 'fold_background', 'foster_circuit',
           'normal_modes', 'LinearModes', 'StableModes',
           'direct_quality_factor', 'linear_modes', 'stable_modes',
           'PortResponse',
           'add_series_impedance', 'from_admittance', 'from_impedance',
           'port_response', 'scattering', 'terminate_ports',
           'ShuntQuantities', 'background_loss_tangent', 'shunt_quantities',
           'PassivityReport', 'RationalModel', 'enforce_passivity',
           'fit_rational', 'vector_fit']
