"""Surface densities from RWG coefficients, shared by both solvers (ports of
current.py of the metal code and reconstruct_aperture_magnetic_current of
the aperture code)."""

import numpy as np

__all__ = ['reconstruct_face_density']

#: Local vertex opposite to each local edge of a face.
LOCAL_OPPOSITE = (2, 0, 1)


def reconstruct_face_density(mesh, coefficients):
    """Density of sum_k c_k f_k at the face centres, f_k the RWGs of the
    mesh (orientation sigma): electric current J of the metal or magnetic
    current M of the aperture.

    Returns (density Nface-by-3 complex, its norm, the centres). The mesh
    is planar and the densities are tangential: the z component is set to
    exactly zero (the centre z, (z + z + z)/3, differs from z by rounding).
    """
    coefficients = np.asarray(coefficients).ravel()
    if coefficients.size != mesh.num_active_edges:
        raise ValueError('InvalidCoefficients: one coefficient per active '
                         'RWG is required.')
    P, FP = mesh.P, mesh.FP
    centres = (P[FP[:, 0]-1, :]+P[FP[:, 1]-1, :]+P[FP[:, 2]-1, :])/3
    density = np.zeros((mesh.num_faces, 3), dtype=np.complex128)
    for local in range(3):
        active = mesh.face_active_ids[:, local]
        used = active > 0
        opposite = P[FP[used, LOCAL_OPPOSITE[local]]-1]
        basis = ((centres[used]-opposite)
                 / (2*mesh.face_areas[used])[:, None])
        density[used] += (mesh.face_active_signs[used, local]
                          * coefficients[active[used]-1])[:, None]*basis
    density[:, 2] = 0
    return density, np.linalg.norm(density, axis=1), centres
