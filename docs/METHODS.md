# Methods

Atomic units throughout. The notation follows the usual textbooks.

## Shell pairs and integrals

A product of two contracted shells is expanded in Hermite Gaussians, one block per primitive pair, with the spherical
transformation already applied: `rows = functions of the pair`, `columns = Hermite indices (t,u,v)`. Everything else is a
contraction of this block:

- overlap and first and second moments read one or a few columns;
- the kinetic energy is the overlap of a pair whose second function has been differentiated twice with respect to its centre;
- nuclear attraction and repulsion integrals contract the block with the Hermite Coulomb tensor `R_tuv`, built by downward
  recursion from the Boys function.

A derivative with respect to a centre changes only the one-dimensional expansion coefficients (`2a E^{i+1} - i E^{i-1}`), so a
differentiated pair is again a pair, of higher Hermite order. First and second derivatives of every integral, including
repulsion integrals, therefore run through the same kernels as the energy.

The Boys function uses a ninth-order Taylor expansion about a table with spacing 1/8 below T = 46, the closed form with upward
recursion beyond it. Repulsion integrals are screened with the Schwarz bound and held in memory with eightfold symmetry.

**Second algorithm.** `eri_rys` evaluates the same integrals by Rys quadrature over Cartesian primitives and shares no code with
the route above apart from the spherical transformation. Roots and weights come from a Stieltjes recursion on an 80-point
Gauss-Legendre discretisation followed by diagonalisation of the Jacobi matrix. It is slow and exists as a check.

Spherical functions are generated from the solid-harmonic recursion and normalised against exact monomial integrals, up to g.

## Self-consistent field

RHF, UHF and ROHF (one effective Fock matrix with the closed-open block from the beta and the open-virtual block from the alpha
Fock matrix), started from the generalised Wolfsberg-Helmholz matrix. Convergence aids: DIIS (eight vectors), level shift, and for
RHF and UHF a trust-region Newton method in orbital rotations whose steps are found by Steihaug conjugate gradients on the exact
orbital Hessian. Stability analysis diagonalises `A + B` in the singlet, triplet or unrestricted space; `follow_stability` rotates
along a negative direction and continues with Newton steps.

## Density functionals

Functionals are written once as energy expressions of `(rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb)` and evaluated with forward
automatic differentiation, so no derivative is coded by hand. B3LYP uses the VWN3 (RPA) parametrisation, as the original program
did. The angular rules have full octahedral symmetry (the Lebedev family). They were not copied: `tools/lebedev_fit.cpp` solves the
exactness equations by Levenberg-Marquardt from random starts, keeping only rules with positive weights, and the tests check every
monomial up to the stated degree. Radial nodes are Chebyshev points under the Becke map, partitioned with Becke weights including
size adjustment. Gradients leave out the response of the grid; their error against finite differences is about 3e-6 on the fine grid.

## Correlation

- MP2, MP3, CCSD and CCSD(T) in spin orbitals. CCSD follows the factorised equations with intermediates; tensor contractions are
  permuted into matrix products. The triples are computed one `ijk` at a time.
- FCI over alpha and beta strings. The sigma vector has three parts (alpha-alpha, beta-beta, alpha-beta) driven by lists of single
  excitations, with the one-electron integrals corrected for the operator reordering. A block Davidson method starts from the
  Hamiltonian over the lowest few hundred determinants. Slater-Condon elements are coded separately and used as a test.
- CIS and TDHF by dense diagonalisation, with singlet and triplet spaces for RHF and the full space for UHF.

## Derivatives, structures, motion

Analytic gradients cover RHF, UHF, ROHF and Kohn-Sham. The RHF Hessian is analytic, with coupled-perturbed equations solved by
preconditioned conjugate gradients; other Hessians come from differences of gradients. Correlated methods use differences of the
energy.

The optimiser takes rational-function steps in Cartesian coordinates with translations and rotations projected out, a model Hessian
of decaying pair springs, BFGS updates and a trust radius. The saddle search starts from the true Hessian, maximises along its lowest
mode and minimises along the others, with Bofill updates and a fresh Hessian every fifth step.

Normal modes are projected onto the internal space; thermochemistry is the rigid-rotor harmonic-oscillator model with most-abundant
isotope masses and the symmetry number of the detected point group. Dynamics is velocity Verlet on the SCF surface with a seeded,
platform-independent generator for the starting velocities.

Point groups are found by testing rotations, reflections and rotation-reflections along candidate directions (atoms, midpoints,
pair differences and normals, principal axes).

## The page

`web/` has its own, much smaller engine in TypeScript: s and p functions, STO-3G, RHF and UHF with DIIS, analytic gradients, FCI up
to 1300 determinants and normal modes from gradient differences. Its energies, orbital energies, gradients and charges are tested
against values written by the C++ program. Surfaces come from marching tetrahedra and are drawn on a 2D canvas in painter's order;
the engraved lines are intersections with parallel planes whose thickness follows the light.
