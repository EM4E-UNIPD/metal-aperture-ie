"""Quadrature rules of the RWG-mode projections.

The collapsed (Duffy) rule on the reference triangle of the Fortran
projection kernel (project_rwg_modes.m), used by the metal and the
aperture projections.
"""

import numpy as np

__all__ = ['gauss_legendre', 'metal_triangle_rule']


def gauss_legendre(order):
    """n-point Gauss-Legendre nodes and weights on [-1, 1] (ascending).

    Golub-Welsch (eigenvalues of the symmetric tridiagonal Jacobi matrix,
    weights from the first eigenvector components), as
    m-lib-utilities/src/quadrature/gauss_legendre.m, rather than
    numpy.polynomial.legendre.leggauss.
    """
    if not (np.isscalar(order) and order >= 1 and order == int(order)):
        raise ValueError('InvalidOrder: the quadrature order must be a '
                         'positive integer.')
    order = int(order)
    if order == 1:
        return np.array([0.0]), np.array([2.0])
    i = np.arange(1, order, dtype=np.float64)
    b = i/np.sqrt(4*i**2-1)
    eigenvalues, eigenvectors = np.linalg.eigh(np.diag(b, 1)+np.diag(b, -1))
    ordering = np.argsort(eigenvalues, kind='stable')
    return eigenvalues[ordering], 2*eigenvectors[0, ordering]**2


def metal_triangle_rule(order):
    """Rule (u, v, weights) of the metal projection kernel.

    Gauss-Legendre on [0, 1] in u and v (u fastest, MATLAB ndgrid), point
    r0 + u e1 + (1 - u) v e2, weight (1 - u) w_u w_v of the reference
    triangle (port of build_triangle_quadrature).
    """
    nodes, weights = gauss_legendre(order)
    nodes = 0.5*(np.asarray(nodes, dtype=np.float64).ravel()+1)
    weights = 0.5*np.asarray(weights, dtype=np.float64).ravel()
    count = nodes.size
    u, v = np.tile(nodes, count), np.repeat(nodes, count)
    wu, wv = np.tile(weights, count), np.repeat(weights, count)
    return u, v, (1-u)*wu*wv
