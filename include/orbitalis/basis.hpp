// Contracted Gaussian shells, the basis text parser and the built-in sets.
#pragma once
#include <map>
#include <string>
#include <vector>

#include "orbitalis/molecule.hpp"

namespace orb {

constexpr int MAX_L = 4;  // s p d f g

struct RawShell {
  int l = 0;
  std::vector<double> exp, coef;  // coefficients refer to normalised primitives
};
using BasisDef = std::map<int, std::vector<RawShell>>;  // element -> shells

struct Shell {
  int l = 0;
  bool pure = true;
  std::vector<double> exp, coef;  // coefficients include normalisation of the (l,0,0) component
  int atom = -1;
  Vec3 x{};
  int off = 0;
  int nf = 0;
};

struct Basis {
  std::vector<Shell> sh;
  int nbf = 0;
  std::vector<int> bf_atom;  // atom of each basis function
  std::vector<std::string> label() const;
};

inline int ncart(int l) { return (l + 1) * (l + 2) / 2; }
/// Cartesian exponents of shell l in the order xx.., lexical descending in x then y.
const std::vector<std::array<int, 3>>& cart_list(int l);
/// Rows: functions of the shell. Columns: Cartesian monomials carrying the (l,0,0) norm.
const Mat& shell_transform(int l, bool pure);
double double_factorial(int n);

/// Builds a shell from normalised-primitive coefficients and normalises the contraction.
Shell make_shell(int l, bool pure, std::vector<double> exp, std::vector<double> coef, const Vec3& x, int atom);

/// Parses the Gaussian94 text format. Throws Error with a line number on bad input.
BasisDef parse_basis(const std::string& text);
std::string format_basis(const BasisDef& def);
/// Built-in sets by name; sets the Cartesian/spherical default of that set.
BasisDef builtin_basis(const std::string& name, bool* pure);
std::vector<std::string> builtin_basis_names();
Basis build_basis(const Molecule& mol, const BasisDef& def, bool pure);
void add_shell(Basis& b, Shell s);

struct StoFit {
  std::vector<double> exp;
  std::vector<std::vector<double>> coef;  // one per fitted orbital
  std::vector<double> overlap;            // <STO|fit>, one per orbital
};
/// Least-squares STO-nG fit at zeta = 1. shells lists (n, l) pairs that share exponents.
StoFit fit_sto_ng(int ngauss, const std::vector<std::pair<int, int>>& shells);

}  // namespace orb
