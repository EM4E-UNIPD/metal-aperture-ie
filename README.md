# Metal and Aperture IE

[![arXiv](https://img.shields.io/badge/arXiv-2612.07521-b31b1b.svg)](https://arxiv.org/abs/2612.07521)

Two complementary full-wave integral-equation (IE) solvers for shielded
planar superconducting circuits. Both use triangular meshes and
Rao–Wilton–Glisson (RWG) basis functions.

- **Metal IE** expands the electric surface current on the metallization.
- **Aperture IE** expands the equivalent magnetic surface current in the
  openings. This can reduce the number of unknowns in layouts dominated by
  ground planes.

Layered Green's functions account for the dielectric stack and the PEC
enclosure. Asymptotic subtraction and static completion with Ewald summation
accelerate convergence. Both solvers reuse frequency-independent assembly data
across a sweep. The computed junction-port impedance can be used for
impedance-based quantization.

## Discretization domains

![Discretization domains for FEM, free-space IE, Metal IE, and Aperture IE](assets/mesh-comparison.png)

*The meshes are illustrative, and the counts refer to method-specific unknowns.*

## Current distributions

![Normalized electric current on the metal and equivalent magnetic current in the slots of the same transmon cell](assets/b2-current-distributions.png)

*Normalized mode fields for the transmon cell in Benchmark B2. The Metal IE
shows electric surface current on the metal (left), and the Aperture IE shows
equivalent magnetic surface current in the slots (right).*

## Installation

Prerequisite: [Pixi](https://pixi.sh). It installs Python, the dependencies
and the compilers (GCC and gfortran) from conda-forge, so no system compiler
is needed.

```
git clone https://github.com/EM4E-UNIPD/metal-aperture-ie.git
cd metal-aperture-ie
pixi install
```

`pixi install` creates the environment and installs `metal_aperture_ie` in
editable mode, compiling its Fortran extension. Check the installation with

```
pixi run python -c "import metal_aperture_ie.core"
```

and, optionally, run the tests with `pixi run -e test test`.

## Repository structure

- `src/metal_aperture_ie/core/`: the Metal IE and Aperture IE solvers,
  frequency sweeps and mesh handling (`core/mesh/`).
- `src/fortran/`, `src/bindings/`: Fortran/OpenMP kernels of the solvers and
  their Python bindings, compiled into `metal_aperture_ie.core._fortran`.
- `src/metal_aperture_ie/analysis/`: post-processing of the port responses
  (rational fitting, linear modes, Foster circuits).
- `src/metal_aperture_ie/quantum/`: quantization of the junction circuit
  (transmon, black-box quantization).
- `examples/`: tutorial notebooks, each solving one benchmark with both
  solvers (times with 32 threads):
  - `b1_two_pads/`: Benchmark B1, two pads at one frequency (1 GHz), about
    1 minute;
  - `b2_wm1_cell/`: Benchmark B2, a transmon cell, about 20 GB of memory. By
    default it runs a demonstration sweep at only 2 frequencies (3.5 and
    8 GHz, about 10 minutes); the full 91-point sweep from 3.5 to 8 GHz
    (`FULL_SWEEP = True`) takes about 1.5 hours.
- `tests/`: tests of the installed package.

## Citation

If you use `metal-aperture-ie` in your work, please cite the software itself
and the following paper:

Diletta Badaile, Alessandro Frescura, Francesco Lucchini, and Riccardo Torchio,
*Metal and Aperture Integral Equations for Fast Full-Wave Analysis of Shielded
Planar Superconducting Circuits*, arXiv:2612.07521, 2026.
[https://arxiv.org/abs/2612.07521](https://arxiv.org/abs/2612.07521).

```bibtex
@misc{badaile2026metal,
    title         = {Metal and Aperture Integral Equations for Fast Full-Wave Analysis of Shielded Planar Superconducting Circuits},
    author        = {Diletta Badaile and Alessandro Frescura and Francesco Lucchini and Riccardo Torchio},
    year          = {2026},
    eprint        = {2612.07521},
    archivePrefix = {arXiv},
    url           = {https://arxiv.org/abs/2612.07521}
}
```

## Contacts

For any questions or if you need help solving your problem, please get in touch with us
Riccardo Torchio (riccardo.torchio@unipd.it)


## Acknowledgements 

This work was supported by the Italian Ministry of University and Research (MUR) through the Italian Science Fund (Fondo Italiano per la Scienza – FIS), under the FIS 3 funding programme (Project No. FIS-2024-03189, CUP: C53C25001030001).
