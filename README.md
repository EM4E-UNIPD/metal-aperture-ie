# Metal and Aperture IE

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

## Credits

If you use metal-aperture-ie, please consider citing:

Diletta Badaile, Alessandro Frescura, Francesco Lucchini, and Riccardo Torchio,
*Metal and Aperture Integral Equations for Fast Full-Wave Analysis of Shielded
Planar Superconducting Circuits*.

and metal-apertre-ie itself

## Contacts

For any questions or if you need help solving your problem, please get in touch with us
Riccardo Torchio (riccardo.torchio@unipd.it)


