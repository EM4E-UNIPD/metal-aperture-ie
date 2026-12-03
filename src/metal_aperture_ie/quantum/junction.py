"""Josephson junctions and SQUIDs.

E_J comes from the linear inductance L_J, the critical current I_c or the
normal-state resistance R_n (Ambegaokar-Baratoff):

    E_J = (Phi0/2pi)^2/L_J = Phi0 I_c/(2pi),
    I_c R_n = (pi Delta/2e) tanh(Delta/(2 k_B T)).

A SQUID (two junctions in parallel in a loop threaded by the flux Phi) has
(Koch et al., PRA 76, 042319, 2007, eq. 2.6)

    E_J(Phi) = sqrt(E_J1^2 + E_J2^2 + 2 E_J1 E_J2 cos(2 pi Phi/Phi0)).

All energies are in Hz (E/h). The capacitance C_J of the junction is in
parallel with the port where it sits.
"""

from dataclasses import dataclass, field

import numpy as np

from ..core.constants import BOLTZMANN, ELEMENTARY_CHARGE, FLUX_QUANTUM, PLANCK

__all__ = ['Junction', 'josephson_energy', 'squid_josephson_energy']


def josephson_energy(*, inductance=None, critical_current=None,
                     normal_resistance=None, gap=None, temperature=0.0):
    """E_J/h [Hz] from exactly one description.

    inductance          L_J [H]:   E_J = (Phi0/2pi)^2/L_J
    critical_current    I_c [A]:   E_J = Phi0 I_c/(2pi)
    normal_resistance   R_n [Ohm], with gap Delta [eV] (about 180e-6 for
                        aluminium) and temperature T [K]:
                        I_c R_n = (pi Delta/2e) tanh(Delta/(2 k_B T)).
    """
    given = [name for name, value in (('inductance', inductance),
                                      ('critical_current', critical_current),
                                      ('normal_resistance', normal_resistance))
             if value is not None]
    if len(given) != 1:
        raise ValueError('InvalidJunction: give exactly one of inductance, '
                         'critical_current, normal_resistance.')
    value = float({'inductance': inductance,
                   'critical_current': critical_current,
                   'normal_resistance': normal_resistance}[given[0]])
    if not (np.isfinite(value) and value > 0):
        raise ValueError(f'InvalidJunction: {given[0]} must be finite and '
                         'positive.')
    if given[0] == 'inductance':
        return (FLUX_QUANTUM/(2*np.pi))**2/(value*PLANCK)
    if given[0] == 'normal_resistance':
        if gap is None or not (np.isfinite(gap) and gap > 0):
            raise ValueError('InvalidJunction: normal_resistance needs the '
                             'superconducting gap in eV.')
        if not (np.isfinite(temperature) and temperature >= 0):
            raise ValueError('InvalidJunction: temperature must be finite and '
                             'nonnegative.')
        delta = gap*ELEMENTARY_CHARGE
        thermal = 1.0 if temperature == 0 else np.tanh(
            delta/(2*BOLTZMANN*temperature))
        value = np.pi*delta/(2*ELEMENTARY_CHARGE*value)*thermal
    return FLUX_QUANTUM*value/(2*np.pi*PLANCK)


def squid_josephson_energy(josephson_energy_1, josephson_energy_2, flux=0.0):
    """E_J/h of a SQUID [Hz] at flux Phi/Phi0 (scalar or array): E_J1 + E_J2
    at integer flux, |E_J1 - E_J2| at half-integer flux."""
    E1, E2 = float(josephson_energy_1), float(josephson_energy_2)
    if not (np.isfinite(E1) and E1 > 0 and np.isfinite(E2) and E2 > 0):
        raise ValueError('InvalidJunction: both junction energies must be '
                         'finite and positive.')
    phase = 2*np.pi*np.asarray(flux, dtype=np.float64)
    if not np.all(np.isfinite(phase)):
        raise ValueError('InvalidFlux: flux must be finite.')
    return np.sqrt(np.maximum(E1**2+E2**2+2*E1*E2*np.cos(phase), 0.0))


@dataclass(frozen=True)
class Junction:
    """A Josephson junction, or a SQUID (Junction.squid), with its
    capacitance C_J [F].

    Exactly one of inductance [H], critical_current [A] or
    normal_resistance [Ohm] (with gap [eV] and temperature [K]). Checked on
    construction. josephson_energy [Hz] and inductance [H] are derived from
    the description (an inductance given is kept as given).
    """
    inductance_given: float = field(default=None, repr=False)
    critical_current: float = None
    normal_resistance: float = None
    gap: float = None
    temperature: float = 0.0
    capacitance: float = 0.0
    squid_pair: tuple = None
    flux: float = 0.0
    _energy: float = field(init=False, repr=False, compare=False)

    def __init__(self, *, inductance=None, critical_current=None,
                 normal_resistance=None, gap=None, temperature=0.0,
                 capacitance=0.0, _squid=None, _flux=0.0):
        set_field = object.__setattr__
        C = float(capacitance)
        if not (np.isfinite(C) and C >= 0):
            raise ValueError('InvalidCapacitance: capacitance must be finite '
                             'and >= 0.')
        set_field(self, 'inductance_given', inductance)
        set_field(self, 'critical_current', critical_current)
        set_field(self, 'normal_resistance', normal_resistance)
        set_field(self, 'gap', gap)
        set_field(self, 'temperature', temperature)
        set_field(self, 'capacitance', C)
        set_field(self, 'squid_pair', _squid)
        set_field(self, 'flux', float(_flux))
        if _squid is None:
            energy = josephson_energy(
                inductance=inductance, critical_current=critical_current,
                normal_resistance=normal_resistance, gap=gap,
                temperature=temperature)
        else:
            energy = float(squid_josephson_energy(
                _squid[0].josephson_energy, _squid[1].josephson_energy,
                _flux))
            if energy <= 0:
                raise ValueError('ZeroJosephsonEnergy: a symmetric SQUID at '
                                 'half-integer flux has E_J = 0.')
        set_field(self, '_energy', energy)

    @classmethod
    def squid(cls, junction_1, junction_2, flux=0.0, capacitance=0.0):
        """Two junctions in parallel at flux Phi/Phi0; capacitance: the
        total of both junctions (their own capacitances are not used)."""
        for junction in (junction_1, junction_2):
            if not isinstance(junction, Junction):
                raise TypeError('a SQUID is made of two Junction objects.')
        if not np.isfinite(flux):
            raise ValueError('InvalidFlux: flux must be finite.')
        return cls(capacitance=capacitance, _squid=(junction_1, junction_2),
                   _flux=flux)

    def __repr__(self):
        if self.squid_pair is not None:
            given = (f'squid=({self.squid_pair[0]!r}, '
                     f'{self.squid_pair[1]!r}), flux={self.flux:g}')
        elif self.inductance_given is not None:
            given = f'inductance={self.inductance_given:g}'
        elif self.critical_current is not None:
            given = f'critical_current={self.critical_current:g}'
        else:
            given = (f'normal_resistance={self.normal_resistance:g}, '
                     f'gap={self.gap:g}, temperature={self.temperature:g}')
        return (f'Junction({given}, capacitance={self.capacitance:g}; '
                f'E_J/h = {self._energy/1e9:.6g} GHz)')

    @property
    def josephson_energy(self):
        """E_J/h [Hz]."""
        return self._energy

    @property
    def inductance(self):
        """Linear inductance L_J = (Phi0/2pi)^2/E_J [H] (the given one, if
        the junction was described by its inductance)."""
        if self.inductance_given is not None:
            return float(self.inductance_given)
        return (FLUX_QUANTUM/(2*np.pi))**2/(self._energy*PLANCK)
