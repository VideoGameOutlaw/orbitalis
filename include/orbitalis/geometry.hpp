// Nuclear derivatives, optimisation, vibrations, dynamics and symmetry.
#pragma once
#include "orbitalis/dft.hpp"
#include "orbitalis/post.hpp"

namespace orb {

/// Analytic gradient of an RHF, UHF, ROHF or Kohn-Sham energy (3N values, hartree/bohr).
std::vector<double> scf_gradient(const System& s, const ScfResult& r, const ScfOptions& o);
/// Analytic RHF Hessian (3N x 3N) by coupled-perturbed equations.
Mat rhf_hessian(const System& s, const ScfResult& r);

// --- a model chemistry ---------------------------------------------------------------------
struct Level {
  std::string method = "rhf";  // rhf uhf rohf mp2 mp3 ccsd ccsd(t) fci or a functional name
  std::string basis = "sto-3g";
  BasisDef def;                // used when basis == "custom"
  bool pure = true;            // for custom sets, or to override when pure_set
  bool pure_set = false;
  bool unrestricted = false;   // UHF/UKS reference for correlated methods and DFT
  int frozen = 0;
  std::string grid = "medium";
  ScfOptions scf;
  SystemOptions sys;
};
struct Energy {
  double E = 0;
  System sys;
  ScfResult scf;
  bool correlated = false;
  double mp2 = 0, mp3 = 0, ccsd = 0, triples = 0, fci = 0;
  MpResult mpr;
  CcResult cc;
  FciResult fcir;
};
System build_system(const Molecule& m, const Level& l);
Energy single_point(const Molecule& m, const Level& l, const ScfResult* guess = nullptr);
/// Analytic for SCF methods, otherwise central differences of the energy.
std::vector<double> gradient(const Molecule& m, const Level& l, Energy* at = nullptr, const ScfResult* guess = nullptr);
std::vector<double> numeric_gradient(const Molecule& m, const Level& l, double h = 1e-3);
/// Central differences of the gradient.
Mat numeric_hessian(const Molecule& m, const Level& l, double h = 1e-3);
Mat hessian(const Molecule& m, const Level& l);

// --- stationary points ---------------------------------------------------------------------
struct OptStep {
  double E, gmax, step;
  std::vector<double> x;
};
struct OptResult {
  bool converged = false;
  Molecule mol;
  double E = 0;
  std::vector<OptStep> path;
};
OptResult optimise(Molecule m, const Level& l, int max_steps = 100, double gconv = 3e-5);
/// First-order saddle search by partitioned rational-function steps on an explicit Hessian.
OptResult saddle(Molecule m, const Level& l, int max_steps = 60, double gconv = 3e-5);

// --- vibrations ----------------------------------------------------------------------------
struct Modes {
  std::vector<double> cm;       // negative values mark imaginary frequencies
  std::vector<double> reduced;  // amu
  Mat cart;                     // rows: normalised Cartesian displacement vectors
  std::vector<double> residual; // the discarded translation/rotation eigenvalues before projection, cm^-1
  bool linear = false;
};
Modes normal_modes(const Molecule& m, const Mat& H);
struct Thermo {
  double zpe = 0, U = 0, H = 0, S = 0, G = 0, Cv = 0;  // hartree, S and Cv in hartree/K
};
Thermo thermochemistry(const Molecule& m, const Modes& v, double T, double p_pa, int sigma);

// --- dynamics ------------------------------------------------------------------------------
struct MdFrame {
  double t_fs, Epot, Ekin;
  std::vector<double> x;
};
std::vector<MdFrame> dynamics(Molecule m, const Level& l, int steps, double dt_fs, double T0, unsigned seed);

// --- symmetry ------------------------------------------------------------------------------
struct PointGroup {
  std::string name;
  int sigma = 1;
  bool linear = false;
};
PointGroup point_group(const Molecule& m, double tol = 1e-3);
/// Principal moments of inertia (amu bohr^2, ascending).
std::vector<double> inertia(const Molecule& m, Mat* axes = nullptr);

}  // namespace orb
