// Self-consistent field: RHF, UHF, ROHF and Kohn-Sham, with DIIS, level shift and Newton steps.
#pragma once
#include <string>

#include "orbitalis/integrals.hpp"

namespace orb {

struct System {
  Molecule mol;
  Basis bs;
  Mat S, T, V, H, X;  // H = T + V + external terms; X orthogonaliser
  Eri g;
  double Enuc = 0;  // includes the interaction of nuclei with the external field
  Vec3 field{};
  double omega = 0;
  int dropped = 0;  // linearly dependent combinations removed
};

struct SystemOptions {
  Vec3 field{};       // uniform electric field (a.u.)
  double omega = 0;   // isotropic harmonic trap 1/2 omega^2 r^2 about the origin
  double screen = 1e-13;
  double lindep = 1e-8;
  bool eri = true;
};

System make_system(const Molecule& mol, const Basis& bs, const SystemOptions& o = {});
System make_system(const Molecule& mol, const std::string& basis, const SystemOptions& o = {});

enum class Ref { RHF, UHF, ROHF };

struct Functional;  // dft.hpp
struct Grid;

struct ScfOptions {
  Ref ref = Ref::RHF;
  int max_iter = 200;
  double conv_e = 1e-10, conv_g = 1e-8;
  bool diis = true;
  bool newton = false;       // trust-region Newton (RHF/UHF Hartree-Fock only)
  double level_shift = 0;
  double mix = 0;            // rotation of the alpha frontier pair in the guess, radians
  bool core_guess = false;
  bool follow_stability = false;
  const Functional* xc = nullptr;
  const Grid* grid = nullptr;
  const Mat* Ca0 = nullptr;  // optional starting orbitals
  const Mat* Cb0 = nullptr;
};

struct IterLog {
  double E, dE, err;
  std::string step;
};

struct ScfResult {
  Ref ref = Ref::RHF;
  bool converged = false;
  double E = 0, Eone = 0, Ecoul = 0, Eexch = 0, Exc = 0, Ekin = 0;
  int na = 0, nb = 0;
  Mat Ca, Cb, Da, Db, Fa, Fb;
  std::vector<double> ea, eb;
  std::vector<IterLog> log;
  double S2 = 0;
  double nelec_grid = 0;  // integrated density on the DFT grid
  Mat D() const { return Da + Db; }
};

ScfResult run_scf(const System& s, const ScfOptions& o);

/// Lowest eigenvalues of the orbital Hessian blocks (HF only).
struct Stability {
  double internal = 0;         // RHF->RHF singlet, or UHF->UHF
  double external = 0;         // RHF->UHF triplet (RHF only)
  std::vector<double> vec_internal, vec_external;
};
Stability stability(const System& s, const ScfResult& r);

/// Rotates orbitals by the occupied-virtual amplitudes kappa (v x o, row-major by occupied).
Mat rotate_orbitals(const Mat& C, int nocc, const std::vector<double>& kappa);

double spin_squared(const System& s, const ScfResult& r);

}  // namespace orb
