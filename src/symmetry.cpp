// Point-group detection from the nuclear framework.
#include <algorithm>
#include <cmath>

#include "orbitalis/geometry.hpp"

namespace orb {

std::vector<double> inertia(const Molecule& m, Mat* axes) {
  Vec3 c = m.centre_of_mass();
  Mat I(3, 3);
  for (auto& a : m.atoms) {
    if (a.ghost) continue;
    Vec3 d = a.x - c;
    double w = atomic_mass(a.Z);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) I(i, j) += w * ((i == j ? dot(d, d) : 0) - d[i] * d[j]);
  }
  Eig e = eigh(I);
  if (axes) *axes = e.v;
  return e.w;
}

namespace {

using Op = std::array<Vec3, 3>;  // rows

Op rotation(const Vec3& u, double th) {
  double c = std::cos(th), s = std::sin(th);
  Op r;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double v = (1 - c) * u[i] * u[j] + (i == j ? c : 0);
      int k = 3 - i - j;
      if (i != j) v += ((j - i + 3) % 3 == 1 ? -1 : 1) * s * u[k];
      r[i][j] = v;
    }
  return r;
}
Op reflection(const Vec3& u) {
  Op r;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) r[i][j] = (i == j ? 1 : 0) - 2 * u[i] * u[j];
  return r;
}
Vec3 apply(const Op& o, const Vec3& x) { return {dot(o[0], x), dot(o[1], x), dot(o[2], x)}; }

struct Frame {
  std::vector<Vec3> x;
  std::vector<int> Z;
  double tol;
  bool has(const Op& o) const {
    for (std::size_t i = 0; i < x.size(); ++i) {
      Vec3 y = apply(o, x[i]);
      bool hit = false;
      for (std::size_t j = 0; j < x.size() && !hit; ++j) hit = Z[i] == Z[j] && norm(y - x[j]) < tol;
      if (!hit) return false;
    }
    return true;
  }
  bool rot(const Vec3& u, int n) const { return has(rotation(u, 2 * PI / n)); }
  bool improper(const Vec3& u, int n) const {
    Op r = rotation(u, 2 * PI / n), s = reflection(u), o;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        o[i][j] = 0;
        for (int k = 0; k < 3; ++k) o[i][j] += s[i][k] * r[k][j];
      }
    return has(o);
  }
};

}  // namespace

PointGroup point_group(const Molecule& m, double tol) {
  PointGroup g;
  Frame f;
  f.tol = tol * 4;
  Vec3 c = m.centre_of_mass();
  for (auto& a : m.atoms)
    if (!a.ghost) f.x.push_back(a.x - c), f.Z.push_back(a.Z);
  if (f.x.size() <= 1) {
    g.name = "Kh";
    return g;
  }
  Mat ax;
  auto I = inertia(m, &ax);
  Op inv{Vec3{-1, 0, 0}, Vec3{0, -1, 0}, Vec3{0, 0, -1}};
  bool ci = f.has(inv);
  double reach = 0;
  Vec3 longest{};
  for (auto& p : f.x)
    if (norm(p) > reach) reach = norm(p), longest = p;
  bool linear = true;
  for (auto& p : f.x) linear = linear && norm(cross(p, longest)) < tol * reach * 4;
  if (linear) {
    g.linear = true;
    g.name = ci ? "Dinfh" : "Cinfv";
    g.sigma = ci ? 2 : 1;
    return g;
  }
  // Candidate directions: atoms, midpoints, pair normals and the principal axes.
  std::vector<Vec3> cand;
  auto add = [&](Vec3 v) {
    double n = norm(v);
    if (n < 1e-3) return;
    v = (1 / n) * v;
    for (auto& u : cand)
      if (norm(cross(u, v)) < 1e-4) return;
    cand.push_back(v);
  };
  for (int k = 0; k < 3; ++k) add({ax(0, k), ax(1, k), ax(2, k)});
  std::size_t n = f.x.size();
  for (std::size_t i = 0; i < n; ++i) {
    add(f.x[i]);
    for (std::size_t j = 0; j < i; ++j) {
      if (f.Z[i] != f.Z[j]) continue;
      add(f.x[i] + f.x[j]);
      add(f.x[i] - f.x[j]);
      add(cross(f.x[i], f.x[j]));
      for (std::size_t k = 0; k < j; ++k)
        if (f.Z[k] == f.Z[i]) add(cross(f.x[i] - f.x[j], f.x[k] - f.x[j]));
    }
  }
  std::vector<int> order(cand.size(), 1);
  std::vector<char> mirror(cand.size(), 0);
  int c3 = 0, c4 = 0, c5 = 0, planes = 0, best = -1;
  for (std::size_t i = 0; i < cand.size(); ++i) {
    for (int k = 8; k > 1; --k)
      if (f.rot(cand[i], k)) {
        order[i] = k;
        break;
      }
    mirror[i] = f.has(reflection(cand[i]));
    planes += mirror[i];
    c3 += order[i] == 3 || order[i] == 6;
    c4 += order[i] == 4;
    c5 += order[i] == 5;
    if (order[i] > 1 && (best < 0 || order[i] > order[best])) best = static_cast<int>(i);
  }
  if (c5 >= 6) {
    g.name = ci ? "Ih" : "I";
    g.sigma = 60;
    return g;
  }
  if (c4 >= 3) {
    g.name = ci ? "Oh" : "O";
    g.sigma = 24;
    return g;
  }
  if (c3 >= 4) {
    g.name = ci ? "Th" : planes ? "Td" : "T";
    g.sigma = 12;
    return g;
  }
  if (best < 0) {
    g.name = planes ? "Cs" : ci ? "Ci" : "C1";
    return g;
  }
  int N = order[best];
  Vec3 z = cand[best];
  int perp = 0;
  bool sh = mirror[best];
  auto scan = [&](const Vec3& u) {
    int p = 0;
    for (std::size_t i = 0; i < cand.size(); ++i)
      if (order[i] % 2 == 0 && std::fabs(dot(cand[i], u)) < 1e-3) ++p;
    return p;
  };
  perp = scan(z);
  if (N == 2 && perp >= 2 && !sh) {
    // Among equivalent twofold axes prefer the one that carries an S4.
    for (std::size_t i = 0; i < cand.size(); ++i)
      if (order[i] == 2 && f.improper(cand[i], 4)) z = cand[i], sh = mirror[i];
  }
  int vertical = 0;
  for (std::size_t i = 0; i < cand.size(); ++i)
    if (mirror[i] && std::fabs(dot(cand[i], z)) < 1e-3) ++vertical;
  std::string s = std::to_string(N);
  if (perp >= N) {
    g.sigma = 2 * N;
    g.name = "D" + s + (sh ? "h" : vertical >= N ? "d" : "");
  } else {
    g.sigma = N;
    if (sh) g.name = "C" + s + "h";
    else if (vertical >= N) g.name = "C" + s + "v";
    else if (f.improper(z, 2 * N)) g.name = "S" + std::to_string(2 * N);
    else g.name = "C" + s;
  }
  return g;
}

}  // namespace orb
