# Orbitalis

Orbitalis is a quantum chemistry engine in dependency-free C++20, with a browser notebook that computes and draws small molecules on its own.

[Open the live demo](https://videogameoutlaw.github.io/orbitalis/)

![Three orbitals of formaldehyde drawn as engraved surfaces: the pi bond, the oxygen lone pair and the empty pi star orbital](docs/orbitals.png)

> Built by Claude Opus 5.5, published as an experiment.

## What it does

- **Basis sets.** Contracted Gaussians from s to g, spherical or Cartesian; a parser for the Gaussian94 text format; STO-3G, 3-21G, 6-31G, 6-31G\*, 6-31G\*\*, cc-pVDZ and cc-pVTZ for H to Ne; a fitter that produces STO-nG expansions.
- **Integrals.** Overlap, kinetic, nuclear, dipole, second moment, gradient and angular momentum; two-electron repulsion by McMurchie-Davidson and, independently, by Rys quadrature; first and second derivatives.
- **Methods.** RHF, UHF, ROHF with DIIS, level shift and trust-region Newton steps; stability analysis; LDA, PBE, BLYP, B3LYP and PBE0; MP2, MP3, CCSD, CCSD(T); determinant FCI; CIS and TDHF.
- **Properties.** Analytic gradients, analytic RHF Hessian, geometry optimisation, saddle points, frequencies and thermochemistry, dipoles, coupled-perturbed polarisabilities, Mulliken and Loewdin charges, Mayer bond orders, natural orbitals, point groups, Born-Oppenheimer dynamics.
- **Output.** A text report, JSON, cube files and SVG drawings.
- **A notebook page.** Build a molecule, watch the iterations converge, turn its orbitals and density, pull a bond apart to see RHF, UHF and FCI separate, and set normal modes moving. It runs its own TypeScript engine on a 2D canvas, with no server and no WebGL.

## Build and run

    cmake -S . -B build && cmake --build build --parallel 4
    ctest --test-dir build --output-on-failure

or, without CMake, `scripts/build.sh release build/release` (the second argument is the output directory).

    build/orbitalis energy examples/water.inp
    build/orbitalis scan examples/h2-scan.inp --svg h2.svg
    build/orbitalis saddle examples/ammonia-inversion.inp
    build/orbitalis orbitals examples/water.inp --orbital 5 --svg homo.svg --cube homo.cube
    build/orbitalis energy examples/hooke-atom.inp --json -

An input file looks like this; [docs/INPUT.md](docs/INPUT.md) lists every task and keyword.

    method ccsd(t)
    basis 6-31g*
    geometry
      O 0.0  0.000  0.119
      H 0.0  0.757 -0.476
      H 0.0 -0.757 -0.476
    end

The page:

    cd web && npm ci && npm test && npm run build      # the result is web/dist

## How it works

A product of two shells is expanded in Hermite Gaussians, one block of coefficients per primitive pair. Overlap and moment integrals read columns of that block, and Coulomb integrals contract it with a tensor built from the Boys function. Differentiating with respect to a nucleus only changes the one-dimensional expansion coefficients, so a differentiated pair is still a pair. Energies, gradients and second derivatives therefore use the same kernels, and even the kinetic energy is an overlap with a twice-differentiated pair.

Density functionals are written once, as energies, and differentiated automatically. The octahedral angular grids were found by solving their exactness equations (`tools/lebedev_fit.cpp`) instead of being copied. CCSD is written as tensor contractions that a small routine turns into matrix products; FCI works with strings of occupied orbitals and a block Davidson solver. [docs/METHODS.md](docs/METHODS.md) goes through each part.

Work is shared between at most four threads. Every task writes to its own memory or to a fixed accumulator, so results are bit-identical for any thread count.

## Verification

[docs/VERIFICATION.md](docs/VERIFICATION.md) has the full table. In short: 3533 checks in five C++ programs compare against published total energies, exactly solvable systems, and second implementations of the same quantity (two integral algorithms, determinant-space perturbation theory, Slater-Condon elements, three routes to the polarisability, finite differences). A Python program that shares no code or formulas with the engine reproduces its STO-3G energies for seven molecules to 5e-7 hartree. The whole suite runs under the address and undefined-behaviour sanitizers, and `scripts/planted_bugs.py` confirms that 23 deliberate bugs are each caught.

![Energy of H2 against bond length for RHF, UHF and FCI in 6-31G**](docs/h2-scan.svg)

## Speed

Measured with `build/release/bench` (clang -O2, no AVX, 4 threads, 3.0 GHz Xeon E5-1680 v2, on a busy machine):

| job | time |
| --- | --- |
| water cc-pVTZ, 58 functions | integrals 0.10 s, SCF 0.04 s, gradient 0.81 s |
| benzene 6-31G\*, 102 functions | integrals 0.87 s, SCF 0.23 s, gradient 6.2 s |
| water cc-pVDZ, 48 spin orbitals | CCSD 1.8 s, (T) 0.11 s |
| water 6-31G frozen core, 245025 determinants | FCI 3.0 s |
| water B3LYP/6-31G\*, 75132 grid points | SCF 0.51 s |
| water RHF/6-31G\* | analytic Hessian 0.16 s |

Production programs are far faster; this one favours short code that can be checked.

## Limitations

- H to Ne only; no effective core potentials and no relativity.
- Repulsion integrals are kept in memory: 160 basis functions for SCF, 90 for transformed integrals, 100 spin orbitals for coupled cluster. No density fitting.
- CCSD does not exploit spin, so it stores full spin-orbital tensors. Correlated methods on open shells use a UHF reference; (T) and MP on an ROHF reference are refused.
- Newton steps, stability analysis and excited states are for Hartree-Fock; there is no time-dependent DFT.
- Kohn-Sham gradients ignore the response of the grid (about 3e-6 hartree/bohr on the fine grid). Correlated gradients are numerical. Only the RHF Hessian is analytic.
- Optimisation is in Cartesian coordinates; floppy molecules converge slowly.
- The saddle search needs a starting point near the saddle.
- Point groups and symmetry numbers come from a geometric tolerance and are not used to speed anything up.
- Natural orbitals of the one-particle density are available for SCF and FCI, not for MP or coupled cluster.
- The page is limited to STO-3G, eight atoms and 1300 determinants.

## Sources

Basis-set exponents are from the [Basis Set Exchange](https://www.basissetexchange.org/). The methods are standard: McMurchie and Davidson; Dupuis, Rys and King; Pulay; Becke; Lebedev; Stanton, Gauss, Watts and Bartlett; Knowles and Handy; Steihaug. Reference numbers in the tests are from the original literature, common textbooks and public programming exercises.

## Basis set data

The STO-3G, Pople and Dunning exponents and coefficients are the published sets as distributed by the [Basis Set Exchange](https://www.basissetexchange.org) (BSD 3-Clause; B. P. Pritchard, D. Altarawy, B. Didier, T. D. Gibson, T. L. Windus, *J. Chem. Inf. Model.* 2019, 59, 4814). The sets themselves are the work of their authors, among them Hehre, Stewart and Pople (STO-3G), Binkley, Pople and Hehre (3-21G), Hehre, Ditchfield, Hariharan and Pople (6-31G and its polarised forms) and Dunning (cc-pVXZ).

## License

MIT
