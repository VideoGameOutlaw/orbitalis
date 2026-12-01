// Built-in basis sets. The text was taken from the Basis Set Exchange and is checked in the tests
// by reproducing published total energies.
#include <algorithm>
#include <cctype>

#include "orbitalis/basis.hpp"

namespace orb {

namespace {
const char* kSto3g =
#include "basis/sto_3g.inc"
    ;
const char* k321g =
#include "basis/3_21g.inc"
    ;
const char* k631g =
#include "basis/6_31g.inc"
    ;
const char* kDz =
#include "basis/cc_pvdz.inc"
    ;
const char* kTz =
#include "basis/cc_pvtz.inc"
    ;
// 6-31G polarisation exponents, Li to Ne and H, He.
const double kD[] = {0.2, 0.4, 0.6, 0.8, 0.8, 0.8, 0.8, 0.8};

void polarise(BasisDef& b, bool hydrogens) {
  for (int z = 3; z <= 10; ++z) b[z].push_back({2, {kD[z - 3]}, {1.0}});
  if (hydrogens)
    for (int z = 1; z <= 2; ++z) b[z].push_back({1, {1.1}, {1.0}});
}
}  // namespace

std::vector<std::string> builtin_basis_names() {
  return {"sto-3g", "3-21g", "6-31g", "6-31g*", "6-31g**", "cc-pvdz", "cc-pvtz"};
}

BasisDef builtin_basis(const std::string& name, bool* pure) {
  std::string n = name;
  std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  bool dummy;
  if (!pure) pure = &dummy;
  *pure = true;
  if (n == "sto-3g") return parse_basis(kSto3g);
  if (n == "3-21g") return parse_basis(k321g);
  if (n == "cc-pvdz") return parse_basis(kDz);
  if (n == "cc-pvtz") return parse_basis(kTz);
  if (n == "6-31g") return parse_basis(k631g);
  if (n == "6-31g*" || n == "6-31g(d)" || n == "6-31g**" || n == "6-31g(d,p)") {
    *pure = false;
    BasisDef b = parse_basis(k631g);
    polarise(b, n == "6-31g**" || n == "6-31g(d,p)");
    return b;
  }
  throw Error("unknown basis set '" + name + "'");
}

}  // namespace orb
