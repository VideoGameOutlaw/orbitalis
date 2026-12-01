// Atoms, geometry input and basic molecular quantities. Coordinates are bohr internally.
#pragma once
#include <array>
#include <string>
#include <vector>

#include "orbitalis/linalg.hpp"

namespace orb {

using Vec3 = std::array<double, 3>;
constexpr double PI = 3.14159265358979323846;
constexpr double BOHR = 0.529177210903;             // angstrom
constexpr double HARTREE_CM = 219474.6313632;       // cm^-1
constexpr double HARTREE_EV = 27.211386245988;
constexpr double AMU_ME = 1822.888486209;
constexpr double DEBYE = 2.541746473;

inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline Vec3 operator*(double s, const Vec3& a) { return {s * a[0], s * a[1], s * a[2]}; }
inline double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double norm(const Vec3& a);

struct Atom {
  int Z = 0;      // element (selects the basis and mass)
  Vec3 x{};       // bohr
  bool ghost = false;  // basis functions without a nucleus
  double charge() const { return ghost ? 0.0 : Z; }
};

struct Molecule {
  std::vector<Atom> atoms;
  int charge = 0;
  int mult = 1;

  int natom() const { return static_cast<int>(atoms.size()); }
  int electrons() const;
  /// Alpha and beta counts. Throws when charge and multiplicity are incompatible.
  std::pair<int, int> spin_counts() const;
  double nuclear_repulsion() const;
  std::vector<double> coords() const;
  void set_coords(const std::vector<double>& x);
  Vec3 centre_of_mass() const;
};

int atomic_number(const std::string& symbol);  // throws on unknown symbols
std::string symbol(int Z);
double atomic_mass(int Z);                     // amu, most abundant isotope
double covalent_radius(int Z);                 // bohr

}  // namespace orb
