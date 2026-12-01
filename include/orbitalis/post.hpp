// Post-Hartree-Fock methods, excited states, properties and orbital analysis.
#pragma once
#include "orbitalis/scf.hpp"

namespace orb {

// --- integral transformation ---------------------------------------------------------------
/// (pq|rs) over four orbital sets, chemists' order, full storage p,q,r,s.
std::vector<double> transform(const Eri& g, const Mat& Cp, const Mat& Cq, const Mat& Cr, const Mat& Cs);

/// Spin-orbital quantities with occupied first; spin alternates a b within each block.
struct SpinOrbitals {
  int no = 0, nv = 0, n = 0, frozen = 0;
  std::vector<int> spin, spatial;
  Mat f;                  // Fock matrix
  std::vector<double> w;  // antisymmetrised <pq||rs>, n^4
  double operator()(int p, int q, int r, int s) const {
    std::size_t N = static_cast<std::size_t>(n);
    return w[((p * N + q) * N + r) * N + s];
  }
};
SpinOrbitals spin_orbitals(const System& s, const ScfResult& r, int frozen = 0);

// --- perturbation theory and coupled cluster -----------------------------------------------
struct MpResult {
  double e2 = 0, e2_same = 0, e2_opposite = 0, e3 = 0;
};
MpResult mp(const SpinOrbitals& so, bool third);

struct CcOptions {
  int max_iter = 120;
  double conv = 1e-9;
  bool triples = true;
};
struct CcResult {
  bool converged = false;
  int iterations = 0;
  double e_ccsd = 0, e_t = 0, t1norm = 0;
  std::vector<double> t1, t2;
};
CcResult ccsd(const SpinOrbitals& so, const CcOptions& o = {});

// --- full configuration interaction --------------------------------------------------------
struct FciOptions {
  int roots = 1;
  int frozen = 0;        // doubly occupied core orbitals
  int active = -1;       // number of active orbitals after the core (-1: all)
  int max_iter = 200;
  double conv = 1e-10;
  std::size_t max_dim = 4000000;
};
struct FciResult {
  bool converged = false;
  std::size_t dim = 0;
  std::vector<double> E;      // total energies
  std::vector<double> S2;
  std::vector<std::vector<double>> c;  // determinant coefficients [alpha][beta]
  Mat rdm1;                   // spin-summed one-particle density of the ground state, active MO basis
  std::vector<double> natural_occ;
  Mat natural_orb;            // AO coefficients
};
FciResult fci(const System& s, const Mat& C, int na, int nb, const FciOptions& o = {});

// --- excited states ------------------------------------------------------------------------
struct Excitation {
  double w = 0;
  bool triplet = false;
  Vec3 tdip{};        // length-gauge transition dipole
  double f = 0;       // oscillator strength
  std::vector<std::pair<std::string, double>> top;  // leading amplitudes
};
enum class Response { CIS, TDHF };
std::vector<Excitation> excited(const System& s, const ScfResult& r, Response kind, int nstates, bool triplets);
/// Static dipole polarisability from TDHF sum over all states (equals CPHF in exact arithmetic).
Mat polarisability_sos(const System& s, const ScfResult& r);

// --- properties ----------------------------------------------------------------------------
Vec3 dipole_moment(const System& s, const Mat& D, const Vec3& origin = {0, 0, 0});
/// Second moments including nuclei: xx xy xz yy yz zz.
std::array<double, 6> second_moments(const System& s, const Mat& D, const Vec3& origin = {0, 0, 0});
std::vector<double> mulliken(const System& s, const Mat& D);
std::vector<double> loewdin(const System& s, const Mat& D);
/// Mayer bond orders.
Mat bond_orders(const System& s, const Mat& Da, const Mat& Db);
struct Naturals {
  std::vector<double> occ;
  Mat C;
};
Naturals natural_orbitals(const System& s, const Mat& D);
/// Electrostatic force operator expectation on a nucleus (Hellmann-Feynman), the electronic plus nuclear field.
Vec3 hellmann_feynman(const System& s, const Mat& D, int atom);

/// Solves the coupled-perturbed RHF equations for each right-hand side B (virt x occ).
std::vector<Mat> cphf(const System& s, const ScfResult& r, const std::vector<Mat>& B);
Mat polarisability(const System& s, const ScfResult& r);

}  // namespace orb
