# What has been checked

| claim | evidence |
| --- | --- |
| Boys function | against composite Gauss-Legendre quadrature, relative error below 3e-13 for m up to 24 and T up to 500 |
| repulsion integrals | McMurchie-Davidson against Rys quadrature for s to g (relative 2e-10), closed form for s, and numeric quadrature of the potential on a molecular grid |
| one-electron integrals | uniform-grid quadrature for s to g; eigenvalues of L^2; commutators |
| derivatives of integrals | first and second, against finite differences; translation sums |
| basis sets | published optimised RHF totals of H2, LiH, HF, N2, CO, H2O, NH3, CH4, C2H4, BeH2 and BH3 in STO-3G, 3-21G, 6-31G* and 6-31G** (35 entries, 2e-5); published atomic totals in all sets (1e-6) |
| exact systems | hydrogen-like ions for s to g; H2+ at R = 2; Hooke's atom, 2 from above; harmonic oscillator levels |
| textbook SCF | the two-electron integrals and energies of minimal-basis H2 and HeH+ |
| independent program | `python/oracle.py`, closed-form integrals in pure Python, agrees to 5e-7 on seven molecules |
| SCF | virial theorem, rotation and translation invariance, all convergence routes agree, ROHF stationary under every orbital rotation, stability eigenvalue equals the energy curvature |
| MP2, MP3 | determinant-space Rayleigh-Schroedinger expansion; size consistency |
| CCSD, CCSD(T) | published water values (3e-8 and 1e-9); equals FCI for two electrons; size consistency; invariance to rotations within occupied and virtual spaces; close to FCI for CH4, OH, Li, LiH |
| FCI | sigma against Slater-Condon elements for random integrals; dense diagonalisation; orbital invariance; spin values; degenerate spin components |
| excited states | published CIS and TDHF water values; CIS against the Hamiltonian over all single excitations; double-commutator identity; Thomas-Reiche-Kuhn limit for He |
| polarisability | coupled-perturbed, sum over states and finite field agree; He 1.322 |
| functionals | derivatives against finite differences; spin symmetry, scaling, uniform-gas and one-electron limits; published exchange and correlation energies of H and He; published B3LYP totals of H2O and H2CO |
| angular rules | exact for every monomial of the stated degree (2e-14), not exact for the next |
| gradients, Hessian | finite differences; Hellmann-Feynman force with fixed functions |
| structures | published geometries, frequencies and the ammonia inversion barrier |
| thermochemistry | Sackur-Tetrode entropy of Ne, entropy of N2, dU/dT = Cv |
| dynamics | energy drift falls as the square of the time step; bitwise repeatable |
| symmetry | 21 molecules from C1 to Ih in a generic orientation |
| robustness | 20000 mutated inputs through both parsers, 60 through the program, all under address and undefined-behaviour sanitizers |
| the tests themselves | `scripts/planted_bugs.py` plants 23 bugs one at a time; every one is caught |

Reference numbers that differ in the last printed digits from a source have the reason next to them in the test: older tables of the
STO-3G exponents are rounded at eight digits (3e-8 hartree for water), and the classic HeH+ program uses a polynomial error function.

The exponents of the built-in sets were taken from the Basis Set Exchange, version 1 data. The totals above cover
H to Ne in STO-3G; every element but Be in 3-21G; H to Ne in 6-31G or 6-31G*; H, He, Li, Be, N and Ne in cc-pVDZ; and H, He, Be, N and Ne in
cc-pVTZ. The remaining entries (B, C, O and F in the correlation-consistent sets among them) come from the same source through the same
parser but have no published total of their own in the tests.
