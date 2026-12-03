"""Import checks of the installed metal_aperture_ie package.

These tests import the package as installed in the Pixi environment; they do
not add any directory to sys.path.
"""

import importlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

import metal_aperture_ie

CORE_MODULES = ['aperture', 'assembly', 'cavity', 'constants', 'excitation',
                'fields', 'kernels', 'metal', 'projection', 'quadrature',
                'static_direct', 'static_images', 'sweep']
MESH_MODULES = ['stl', 'topology']
ANALYSIS_MODULES = ['box_modes', 'foster', 'modes', 'ports', 'quasistatic',
                    'rational']
QUANTUM_MODULES = ['blackbox', 'circuit', 'junction', 'transmon']

ALL_MODULES = (
    ['metal_aperture_ie', 'metal_aperture_ie.core',
     'metal_aperture_ie.core.mesh', 'metal_aperture_ie.analysis',
     'metal_aperture_ie.quantum']
    + [f'metal_aperture_ie.core.{name}' for name in CORE_MODULES]
    + [f'metal_aperture_ie.core.mesh.{name}' for name in MESH_MODULES]
    + [f'metal_aperture_ie.analysis.{name}' for name in ANALYSIS_MODULES]
    + [f'metal_aperture_ie.quantum.{name}' for name in QUANTUM_MODULES])

SUBPACKAGES_WITH_ALL = ['metal_aperture_ie.core',
                        'metal_aperture_ie.core.mesh',
                        'metal_aperture_ie.analysis',
                        'metal_aperture_ie.quantum']


@pytest.mark.parametrize('name', ALL_MODULES)
def test_module_imports(name):
    module = importlib.import_module(name)
    assert module.__name__ == name


@pytest.mark.parametrize('name', SUBPACKAGES_WITH_ALL)
def test_public_names_resolve(name):
    module = importlib.import_module(name)
    missing = [attr for attr in module.__all__ if not hasattr(module, attr)]
    assert not missing, f'{name}.__all__ lists undefined names: {missing}'


def test_compiled_extension_loads():
    from metal_aperture_ie.core import _fortran, kernels

    assert _fortran.__name__ == 'metal_aperture_ie.core._fortran'
    assert Path(_fortran.__file__).parent.name == 'core'
    for name in ('omp_max_threads', 'project_rwg_modes',
                 'evaluate_static_ewald_real_block', 'P_tri_num_an',
                 'L_tri_num_an'):
        assert callable(getattr(_fortran, name)), name
    assert kernels.omp_max_threads() >= 1


def test_main_entry_points():
    from metal_aperture_ie.analysis import port_response, vector_fit
    from metal_aperture_ie.core import (TriMesh, prepare_aperture,
                                        prepare_metal, solve_sweep)
    from metal_aperture_ie.core.mesh import build_tri_mesh, load_planar_stl
    from metal_aperture_ie.quantum import Junction, quantize

    for obj in (TriMesh, prepare_aperture, prepare_metal, solve_sweep,
                build_tri_mesh, load_planar_stl, port_response, vector_fit,
                Junction, quantize):
        assert callable(obj)


def test_analysis_does_not_import_quantum():
    code = ('import sys, metal_aperture_ie.analysis; '
            'sys.exit("metal_aperture_ie.quantum" in sys.modules)')
    result = subprocess.run([sys.executable, '-c', code], check=False)
    assert result.returncode == 0


def test_package_is_installed_not_private():
    assert Path(metal_aperture_ie.__file__).parent.name == 'metal_aperture_ie'
    assert importlib.util.find_spec('metal_aperture_ie_dev') is None
