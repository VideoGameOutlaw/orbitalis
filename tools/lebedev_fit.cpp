// Finds octahedrally symmetric quadrature rules on the sphere by Levenberg-Marquardt from random starts
// and prints them as rows for src/lebedev_data.inc. A rule of odd degree d is exact when it integrates
// every symmetrised even monomial of degree d-1. usage: lebedev_fit degree a1 a2 a3 nb nc nd [seed] [tries]
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

#include "orbitalis/linalg.hpp"
using namespace orb;

static double dfact(int n) {
  double r = 1;
  for (; n > 1; n -= 2) r *= n;
  return r;
}

int main(int argc, char** argv) {
  if (argc < 8) return 2;
  int deg = atoi(argv[1]), a1 = atoi(argv[2]), a2 = atoi(argv[3]), a3 = atoi(argv[4]), nb = atoi(argv[5]), nc = atoi(argv[6]), nd = atoi(argv[7]);
  std::mt19937_64 rng(argc > 8 ? strtoull(argv[8], nullptr, 10) : 1);
  int tries = argc > 9 ? atoi(argv[9]) : 2000;
  int n = (deg - 1) / 2;
  std::vector<std::array<int, 3>> mono;
  for (int a = n; a >= 0; --a)
    for (int b = std::min(a, n - a); b >= 0; --b)
      if (n - a - b <= b && n - a - b >= 0) mono.push_back({a, b, n - a - b});
  int ne = static_cast<int>(mono.size()), nu = a1 + a2 + a3 + 2 * nb + 2 * nc + 3 * nd;
  fprintf(stderr, "equations %d unknowns %d\n", ne, nu);
  auto monos = [&](double x2, double y2, double z2, int k) {
    double s = 0;
    double v[3] = {x2, y2, z2};
    int p[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (auto& q : p) s += std::pow(v[q[0]], mono[k][0]) * std::pow(v[q[1]], mono[k][1]) * std::pow(v[q[2]], mono[k][2]);
    return s / 6;
  };
  auto residual = [&](const std::vector<double>& u, std::vector<double>& f) {
    f.assign(ne, 0.0);
    for (int k = 0; k < ne; ++k) {
      int i = 0;
      double s = 0;
      if (a1) s += 6 * u[i++] * monos(1, 0, 0, k);
      if (a2) s += 12 * u[i++] * monos(.5, .5, 0, k);
      if (a3) s += 8 * u[i++] * monos(1. / 3, 1. / 3, 1. / 3, k);
      for (int b = 0; b < nb; ++b, i += 2) s += 24 * u[i] * monos(u[i + 1], u[i + 1], 1 - 2 * u[i + 1], k);
      for (int b = 0; b < nc; ++b, i += 2) s += 24 * u[i] * monos(u[i + 1], 1 - u[i + 1], 0, k);
      for (int b = 0; b < nd; ++b, i += 3) s += 48 * u[i] * monos(u[i + 1], u[i + 2], 1 - u[i + 1] - u[i + 2], k);
      double ex = dfact(2 * mono[k][0] - 1) * dfact(2 * mono[k][1] - 1) * dfact(2 * mono[k][2] - 1) / dfact(2 * n + 1);
      f[k] = s / ex - 1;
    }
  };
  auto valid = [&](const std::vector<double>& u) {
    int i = 0;
    for (; i < a1 + a2 + a3; ++i)
      if (u[i] <= 0) return false;
    for (int b = 0; b < nb; ++b, i += 2)
      if (u[i] <= 0 || u[i + 1] <= 0 || u[i + 1] >= .5) return false;
    for (int b = 0; b < nc; ++b, i += 2)
      if (u[i] <= 0 || u[i + 1] <= 0 || u[i + 1] >= 1) return false;
    for (int b = 0; b < nd; ++b, i += 3)
      if (u[i] <= 0 || u[i + 1] <= 0 || u[i + 2] <= 0 || u[i + 1] + u[i + 2] >= 1) return false;
    return true;
  };
  std::uniform_real_distribution<double> U(0, 1);
  int np = 6 * a1 + 12 * a2 + 8 * a3 + 24 * (nb + nc) + 48 * nd;
  for (int t = 0; t < tries; ++t) {
    std::vector<double> u, f;
    double w0 = 1.0 / np;
    for (int i = 0; i < a1 + a2 + a3; ++i) u.push_back(w0);
    for (int b = 0; b < nb; ++b) u.push_back(w0), u.push_back(.5 * U(rng));
    for (int b = 0; b < nc; ++b) u.push_back(w0), u.push_back(.5 * U(rng));
    for (int b = 0; b < nd; ++b) {
      double x = U(rng), y = U(rng);
      if (x + y > 1) x = 1 - x, y = 1 - y;
      u.push_back(w0), u.push_back(x), u.push_back(y);
    }
    residual(u, f);
    auto sq = [](const std::vector<double>& v) {
      double s = 0;
      for (double x : v) s += x * x;
      return s;
    };
    double c = sq(f), lam = 1e-2;
    for (int it = 0; it < 400 && c > 1e-30 && lam < 1e12; ++it) {
      Mat J(ne, nu);
      std::vector<double> g;
      for (int j = 0; j < nu; ++j) {
        auto v = u;
        double h = 1e-7 * std::max(1e-2, std::fabs(u[j]));
        v[j] += h;
        residual(v, f);
        v[j] -= 2 * h;
        residual(v, g);
        for (int k = 0; k < ne; ++k) J(k, j) = (f[k] - g[k]) / (2 * h);
      }
      residual(u, f);
      Mat A = J.t() * J, r(nu, 1);
      for (int j = 0; j < nu; ++j)
        for (int k = 0; k < ne; ++k) r(j, 0) -= J(k, j) * f[k];
      bool ok = false;
      for (int in = 0; in < 12; ++in) {
        Mat B = A;
        for (int j = 0; j < nu; ++j) B(j, j) *= 1 + lam, B(j, j) += 1e-300;
        Mat x;
        try {
          x = solve(B, r);
        } catch (...) {
          lam *= 10;
          continue;
        }
        auto v = u;
        for (int j = 0; j < nu; ++j) v[j] += x(j, 0);
        std::vector<double> fv;
        residual(v, fv);
        double cv = sq(fv);
        if (valid(v) && cv < c) {
          u = v;
          c = cv;
          lam = std::max(1e-15, lam * .1);
          ok = true;
          break;
        }
        lam *= 4;
      }
      if (!ok) break;
    }
    if (c < 1e-26 && valid(u)) {
      fprintf(stderr, "try %d residual %.2e\n", t, std::sqrt(c));
      printf("{%d, %d, {", np, deg);
      int i = 0;
      auto put = [&](int kind, double w, double x, double y) { printf("{%d, %.17g, %.17g, %.17g}, ", kind, w, x, y); };
      if (a1) put(1, u[i++], 0, 0);
      if (a2) put(2, u[i++], 0, 0);
      if (a3) put(3, u[i++], 0, 0);
      for (int b = 0; b < nb; ++b, i += 2) put(4, u[i], u[i + 1], 0);
      for (int b = 0; b < nc; ++b, i += 2) put(5, u[i], u[i + 1], 0);
      for (int b = 0; b < nd; ++b, i += 3) put(6, u[i], u[i + 1], u[i + 2]);
      printf("}},\n");
      return 0;
    }
  }
  fprintf(stderr, "no rule found\n");
  return 1;
}
