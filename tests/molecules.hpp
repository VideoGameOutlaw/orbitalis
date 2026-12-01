// Shared geometries.
#pragma once
#include <cmath>
#include <random>

#include "orbitalis/geometry.hpp"

using namespace orb;

inline Molecule angstrom(std::vector<std::pair<int, Vec3>> v, int charge = 0, int mult = 1) {
  Molecule m;
  for (auto& p : v) {
    Atom a;
    a.Z = p.first;
    a.x = (1 / BOHR) * p.second;
    m.atoms.push_back(a);
  }
  m.charge = charge;
  m.mult = mult;
  return m;
}
inline Molecule bohr(std::vector<std::pair<int, Vec3>> v, int charge = 0, int mult = 1) {
  Molecule m;
  for (auto& p : v) {
    Atom a;
    a.Z = p.first;
    a.x = p.second;
    m.atoms.push_back(a);
  }
  m.charge = charge;
  m.mult = mult;
  return m;
}
// Water at the geometry of the widely used programming exercises (STO-3G reference numbers are public).
inline Molecule water() {
  return bohr({{8, {0, -0.143225816552, 0}}, {1, {1.638036840407, 1.136548822547, 0}}, {1, {-1.638036840407, 1.136548822547, 0}}});
}
inline Molecule bent() { return bohr({{8, {0, -0.14, 0.05}}, {1, {1.63, 1.13, 0}}, {1, {-1.5, 1.2, 0.1}}}); }
inline Molecule h2(double R = 1.4) { return bohr({{1, {0, 0, 0}}, {1, {0, 0, R}}}); }

inline Vec3 rotated(const Vec3& x) {
  // A fixed generic rotation (product of three axis rotations).
  double a = 0.7, b = -1.1, c = 2.3;
  Vec3 y{std::cos(a) * x[0] - std::sin(a) * x[1], std::sin(a) * x[0] + std::cos(a) * x[1], x[2]};
  Vec3 z{std::cos(b) * y[0] - std::sin(b) * y[2], y[1], std::sin(b) * y[0] + std::cos(b) * y[2]};
  return {z[0], std::cos(c) * z[1] - std::sin(c) * z[2], std::sin(c) * z[1] + std::cos(c) * z[2]};
}
inline Molecule moved(Molecule m) {
  for (auto& a : m.atoms) a.x = rotated(a.x) + Vec3{0.4, -1.3, 2.2};
  return m;
}
struct Rng {
  std::mt19937_64 g;
  explicit Rng(unsigned s) : g(s) {}
  double u(double a = 0, double b = 1) { return a + (b - a) * (static_cast<double>(g() >> 11) / 9007199254740992.0); }
  int i(int n) { return static_cast<int>(g() % static_cast<unsigned long long>(n)); }
};
