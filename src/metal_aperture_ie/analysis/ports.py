"""Port admittance matrices: extraction from a sweep, series elements,
terminations and scattering.

Convention: ``Y[k, i, j]`` is the current of port
``i`` with 1 V on port ``j`` alone, at frequency ``k``; the other ports have
their source off and keep their series element. A one-port response is the
case P = 1 (shape F x 1 x 1).

The array functions (:func:`add_series_impedance`, :func:`terminate_ports`,
:func:`scattering`) add the impedances they are given to whatever the
matrix already contains. :class:`PortResponse` also records the series
impedance already included at each port, so that its methods take the
total impedance wanted at a port and add only the difference.
"""

from dataclasses import dataclass

import numpy as np

from ..core.excitation import series_impedance as _branch_series_impedance

__all__ = ['PortResponse', 'port_response', 'from_admittance',
           'from_impedance', 'add_series_impedance', 'terminate_ports',
           'scattering']


# --- array operations ------------------------------------------------------

def _diagonal(Z, size, shape):
    """Diagonal matrices (shape ...-by-P-by-P) of the series impedances Z
    (scalar, one per port, or one row per frequency)."""
    Z = np.asarray(Z, dtype=np.complex128)
    if Z.ndim == 0:
        Z = np.full(size, Z)
    if Z.shape[-1] != size:
        raise ValueError('InvalidImpedance: one series impedance per port '
                         'is required.')
    D = np.zeros(shape, dtype=np.complex128)
    D[..., np.arange(size), np.arange(size)] = Z
    return D


def add_series_impedance(Y, Z):
    """Y with the series impedances Z added at the ports.

    Y: P-by-P or F-by-P-by-P [S]. Z: scalar, one value per port, or F-by-P
    [Ohm]. With V = V_s - Z I at every port, Y' = (1 + Y Z)^-1 Y; a
    negative Z removes a series element that is in Y.
    """
    Y = np.asarray(Y, dtype=np.complex128)
    size = Y.shape[-1]
    D = _diagonal(Z, size, Y.shape)
    return np.linalg.solve(np.eye(size)+Y @ D, Y)


def terminate_ports(Y, keep, Z):
    """Matrix of the ports keep (indices, in that order) with the other
    ports terminated by the series impedances Z added to them (one per
    port, or F-by-P; the entries of the kept ports are ignored)."""
    Y = np.asarray(Y, dtype=np.complex128)
    size = Y.shape[-1]
    keep = np.asarray(keep, dtype=np.int64)
    Z = np.broadcast_to(np.asarray(Z, dtype=np.complex128),
                        Y.shape[:-2]+(size,)).copy()
    Z[..., keep] = 0
    return add_series_impedance(Y, Z)[..., keep[:, None], keep[None, :]]


def scattering(Y, Z0=50.0):
    """S = 1 - 2 Z0 Y of a matrix computed with the reference resistance Z0
    in series at every port (power waves, real Z0 equal at the ports)."""
    Y = np.asarray(Y, dtype=np.complex128)
    return np.eye(Y.shape[-1])-2*Z0*Y


# --- port responses --------------------------------------------------------

@dataclass(frozen=True)
class PortResponse:
    """Port admittance matrix on a list of frequencies.

    frequencies: F [Hz], in the order given (a sweep keeps the order in
    which the points were solved). admittance: F-by-P-by-P [S], Y[k, i, j]
    the current of port i with 1 V on port j alone. ports: the port names.
    series_impedance: F-by-P [Ohm], the series element of each port
    already included in admittance.
    """
    frequencies: np.ndarray
    admittance: np.ndarray
    ports: tuple
    series_impedance: np.ndarray

    def __post_init__(self):
        f = np.asarray(self.frequencies, dtype=np.float64)
        Y = np.asarray(self.admittance, dtype=np.complex128)
        Z = np.asarray(self.series_impedance, dtype=np.complex128)
        ports = tuple(str(p) for p in self.ports)
        if f.ndim != 1 or f.size == 0 or not (np.all(np.isfinite(f))
                                              and np.all(f > 0)):
            raise ValueError('InvalidFrequency: frequencies must be a '
                             'nonempty 1-D list of finite positive values.')
        if Y.shape != (f.size, len(ports), len(ports)) or not ports:
            raise ValueError('InvalidAdmittance: admittance must be F-by-P-'
                             'by-P, with F frequencies and P port names.')
        if Z.shape != (f.size, len(ports)):
            raise ValueError('InvalidImpedance: series_impedance must be '
                             'F-by-P.')
        if len(set(ports)) != len(ports):
            raise ValueError('InvalidPorts: port names must be distinct.')
        object.__setattr__(self, 'frequencies', f)
        object.__setattr__(self, 'admittance', Y)
        object.__setattr__(self, 'ports', ports)
        object.__setattr__(self, 'series_impedance', Z)

    @property
    def num_ports(self):
        return len(self.ports)

    def port_index(self, port):
        """Position of a port given by name or by index."""
        if isinstance(port, str):
            if port not in self.ports:
                raise ValueError(f'InvalidPorts: no port named {port!r}.')
            return self.ports.index(port)
        index = int(port)
        if not 0 <= index < self.num_ports:
            raise ValueError(f'InvalidPorts: port index {index} out of '
                             'range.')
        return index

    def _indices(self, ports):
        ids = np.array([self.port_index(p) for p in ports], dtype=np.int64)
        if ids.size == 0 or np.unique(ids).size != ids.size:
            raise ValueError('InvalidPorts: give distinct ports.')
        return ids

    def _impedance(self, impedance):
        """Total series impedance per port, F-by-P: a scalar, one value per
        port, F-by-P, or a dict {port: value or F values} (the other ports
        keep their included impedance)."""
        if isinstance(impedance, dict):
            Z = self.series_impedance.copy()
            for port, value in impedance.items():
                Z[:, self.port_index(port)] = value
            return Z
        return np.broadcast_to(np.asarray(impedance, dtype=np.complex128),
                               self.series_impedance.shape).copy()

    def select(self, ports):
        """The block of the ports given (names or indices, in that order);
        the other ports stay as in this response (source off, their series
        element kept)."""
        ids = self._indices(ports)
        return PortResponse(self.frequencies,
                            self.admittance[:, ids[:, None], ids[None, :]],
                            tuple(self.ports[i] for i in ids),
                            self.series_impedance[:, ids])

    def with_series_impedance(self, impedance):
        """The same ports with the given total series impedance at each of
        them (see _impedance for the forms); only the difference from the
        included impedance is added."""
        Z = self._impedance(impedance)
        return PortResponse(
            self.frequencies,
            add_series_impedance(self.admittance, Z-self.series_impedance),
            self.ports, Z)

    def terminate(self, keep, impedance):
        """The ports keep (names or indices, in that order) with the other
        ports terminated by the given total series impedance (see
        _impedance for the forms; the values of the kept ports are
        ignored). Only the difference from the included impedance is
        added."""
        ids = self._indices(keep)
        added = self._impedance(impedance)-self.series_impedance
        return PortResponse(
            self.frequencies, terminate_ports(self.admittance, ids, added),
            tuple(self.ports[i] for i in ids),
            self.series_impedance[:, ids])


def port_response(sweep, ports=None):
    """PortResponse of a SweepResult solved with port_branches.

    ports: names or zero-based branch indices of a subset of the sweep
    ports, in the order wanted (default: all, in the order of the sweep).
    The ports left out stay as in the solve: source off, series element
    kept. series_impedance holds the R, L, 1/C of the port branches.
    """
    if sweep.port_admittance is None:
        raise ValueError('NoPorts: the sweep was solved without '
                         'port_branches.')
    names = tuple(sweep.branches[i].name for i in sweep.port_branch_ids)
    branches = [sweep.branches[i] for i in sweep.port_branch_ids]
    Z = np.array([_branch_series_impedance(branches, f)
                  for f in sweep.frequencies])
    response = PortResponse(sweep.frequencies, sweep.port_admittance, names,
                            Z)
    if ports is None:
        return response
    by_name = [p if isinstance(p, str) else sweep.branches[int(p)].name
               for p in ports]
    return response.select(by_name)


def _frequencies(frequencies, size):
    f = np.asarray(frequencies, dtype=np.float64)
    if f.ndim != 1 or f.size != size:
        raise ValueError('InvalidFrequency: one frequency per sample is '
                         'required.')
    return f


def _samples(values, name):
    """F samples of a one-port response (F) or F-by-P-by-P matrices."""
    values = np.asarray(values, dtype=np.complex128)
    if values.ndim == 1:
        values = values[:, None, None]
    if values.ndim != 3 or values.shape[1] != values.shape[2]:
        raise ValueError(f'Invalid{name}: give F values or F-by-P-by-P '
                         'matrices.')
    return values


def _names(ports, size):
    return tuple(f'port{k}' for k in range(size)) if ports is None \
        else tuple(ports)


def from_admittance(frequencies, admittance, ports=None,
                    series_impedance=0.0):
    """PortResponse of given admittance samples: F values (one port) or
    F-by-P-by-P matrices [S]. ports: names (default port0, port1, ...);
    series_impedance: the series elements included (scalar, per port or
    F-by-P; default none)."""
    Y = _samples(admittance, 'Admittance')
    f = _frequencies(frequencies, Y.shape[0])
    Z = np.broadcast_to(np.asarray(series_impedance, dtype=np.complex128),
                        (f.size, Y.shape[1]))
    return PortResponse(f, Y, _names(ports, Y.shape[1]), Z)


def from_impedance(frequencies, impedance, ports=None,
                   series_impedance=0.0):
    """PortResponse of impedance samples: F values (Y = 1/Z) or F-by-P-by-P
    matrices (Y = Z^-1) [Ohm]; the other arguments as in
    from_admittance."""
    Z = _samples(impedance, 'Impedance')
    if Z.shape[1] == 1:
        Y = 1/Z
    else:
        Y = np.linalg.inv(Z)
    return from_admittance(frequencies, Y, ports, series_impedance)
