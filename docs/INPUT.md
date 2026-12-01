# Command line and input format

    orbitalis TASK INPUT [options]

`INPUT` is a file or `-` for standard input. One keyword per line, `#` starts a comment, keywords are case-insensitive.

## Tasks

| task | result |
| --- | --- |
| `energy` | SCF or correlated energy; `--svg` draws the convergence |
| `gradient` | energy and nuclear gradient |
| `optimise` | geometry minimum |
| `saddle` | first-order saddle point, starting from the given geometry |
| `frequencies` | harmonic modes and thermochemistry at the given geometry |
| `scan` | energies along one distance for several methods; `--svg` draws the curves |
| `excited` | CIS or TDHF states on an RHF or UHF reference |
| `orbitals` | orbital table; `--orbital K` with `--svg` or `--cube` (K = 0 is the density) |
| `properties` | dipole, second moments, populations, bond orders, natural occupations, RHF polarisability |
| `dynamics` | Born-Oppenheimer trajectory |
| `symmetry` | point group and moments of inertia |
| `stability` | lowest orbital-Hessian eigenvalues of an RHF or UHF solution |
| `basis NAME` | prints a built-in basis set |
| `stong N n l [n l ...]` | fits an STO-nG expansion with exponents shared by the listed orbitals |

Options: `--json FILE` (`-` prints JSON only), `--svg FILE`, `--cube FILE`, `--orbital K`, `--points N`, `--threads N` (1 to 4).

Exit status: 0 success, 1 the calculation failed (for example no convergence), 2 bad usage or input. Messages go to standard error.

## Keywords

| keyword | values | default |
| --- | --- | --- |
| `geometry` ... `end` | lines `symbol x y z`, H to Ne; `@He` is a ghost centre with functions and no nucleus | required |
| `units` | `angstrom`, `bohr` (also applies to `scan`) | `angstrom` |
| `charge`, `multiplicity` | integers | 0, 1 |
| `method` | `rhf uhf rohf mp2 mp3 ccsd ccsd(t) fci` or a functional: `lda svwn3 pw92 blyp pbe b3lyp pbe0 slater` | `rhf` |
| `basis` | `sto-3g 3-21g 6-31g 6-31g* 6-31g** cc-pvdz cc-pvtz custom` | `sto-3g` |
| `basis_data` ... `end` | Gaussian94 text for a custom basis | |
| `functions` | `spherical`, `cartesian` | Cartesian d in 6-31G* and 6-31G**, spherical otherwise |
| `unrestricted` | `yes`, `no`: UHF reference for a closed shell | `no` |
| `frozen` | number of frozen core orbitals in MP, CC, FCI | 0 |
| `grid` | `coarse`, `medium`, `fine` | `medium` |
| `guess` | `gwh`, `core` | `gwh` |
| `mix` | angle in radians between frontier orbitals of the guess, to break symmetry | 0 |
| `diis`, `newton`, `follow_stability` | `yes`, `no` | `yes`, `no`, `no` |
| `level_shift` | hartree | 0 |
| `max_iterations` | integer | 200 |
| `screen` | Schwarz threshold | 1e-13 |
| `field` | three components of a uniform electric field, a.u. | none |
| `harmonic` | omega of an isotropic trap `omega^2 r^2 / 2` about the origin | none |
| `scan` | `bond i j from to points [atoms that move]` | |
| `methods` | list of methods for a scan | the `method` |
| `roots`, `triplets`, `response` | states, `yes`/`no`, `cis`/`tdhf` | 5, `yes`, `cis` |
| `max_steps` | optimiser steps | 100 |
| `md_steps`, `md_dt`, `seed` | steps, femtoseconds, integer | 100, 0.2, 1 |
| `temperature`, `pressure` | kelvin, pascal | 298.15, 101325 |

A correlated method on an open shell uses a UHF reference. `examples/` holds complete inputs.
