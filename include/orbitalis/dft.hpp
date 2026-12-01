// Density functionals by forward automatic differentiation, and atom-centred quadrature grids.
#pragma once
#include "orbitalis/scf.hpp"

namespace orb {

struct Functional {
  std::string name;
  double hf_exchange = 0;
  // Coefficients of the components.
  double slater = 0, b88 = 0, pbex = 0, vwn5 = 0, vwn3 = 0, lyp = 0, pw92 = 0, pbec = 0;
  bool gga() const { return b88 != 0 || pbex != 0 || lyp != 0 || pbec != 0; }
};
Functional functional(const std::string& name);
std::vector<std::string> functional_names();

struct XcPoint {
  double e;                // energy per volume
  double vra, vrb;         // d e / d rho
  double vaa, vab, vbb;    // d e / d sigma
};
XcPoint eval_xc(const Functional& f, double ra, double rb, double saa, double sab, double sbb);

struct AngularRule {
  int degree;                // exact for all spherical harmonics up to this degree
  std::vector<Vec3> x;
  std::vector<double> w;     // sums to one
};
/// Octahedral (Lebedev) rules with the given point count; throws when not available.
const AngularRule& lebedev(int npoints);
std::vector<int> lebedev_sizes();
/// Gauss-Legendre by trapezoid product rule exact through `degree`.
AngularRule product_rule(int degree);

struct Grid {
  std::vector<Vec3> x;
  std::vector<double> w;
  std::vector<int> atom;
};
Grid make_grid(const Molecule& m, int nrad, int nang);
/// Named quality levels: coarse, medium, fine.
Grid make_grid(const Molecule& m, const std::string& level);

/// Values (and derivatives up to `order` = 0, 1, 2) of all basis functions at a point.
/// out has (1, 4 or 10) x nbf entries: value, x y z, xx xy xz yy yz zz.
void eval_basis(const Basis& b, const Vec3& r, int order, double* out);

struct XcResult {
  double E = 0, nelec = 0;
  Mat Va, Vb;
};
XcResult build_xc(const Basis& b, const Grid& g, const Functional& f, const Mat& Da, const Mat& Db, bool restricted);
/// Exchange-correlation part of the nuclear gradient (grid weights held fixed).
std::vector<double> xc_gradient(const Basis& b, int natom, const Grid& g, const Functional& f, const Mat& Da, const Mat& Db);

}  // namespace orb
