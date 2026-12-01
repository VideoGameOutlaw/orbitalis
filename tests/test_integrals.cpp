#include "check.hpp"
#include "molecules.hpp"

namespace {
Shell random_shell(Rng& r, int l, bool pure, double spread = 1.2) {
  int n = 1 + r.i(3);
  std::vector<double> e, c;
  for (int i = 0; i < n; ++i) e.push_back(std::exp(r.u(-1.2, 2.5))), c.push_back(r.u(0.2, 1));
  return make_shell(l, pure, e, c, {r.u(-spread, spread), r.u(-spread, spread), r.u(-spread, spread)}, 0);
}
double maxdiff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}
// Composite Gauss-Legendre on [0,1] with 5 nodes per panel, the independent truth for Boys values.
double boys_quad(int m, double T) {
  static const double x[5] = {0, 0.5384693101056831, -0.5384693101056831, 0.906179845938664, -0.906179845938664};
  static const double w[5] = {0.5688888888888889, 0.47862867049936647, 0.47862867049936647, 0.23692688505618908, 0.23692688505618908};
  double hi = std::min(1.0, 9.0 / std::sqrt(std::max(T, 1.0))), s = 0;
  const int N = 400;
  for (int k = 0; k < N; ++k)
    for (int q = 0; q < 5; ++q) {
      double t = hi * (k + 0.5 + 0.5 * x[q]) / N;
      s += w[q] * std::pow(t, 2 * m) * std::exp(-T * t * t);
    }
  return s * hi / N / 2;
}
}  // namespace

TEST("boys function to machine precision") {
  double F[BOYS_MAX + 1];
  for (double T : {0.0, 1e-9, 0.01, 0.3, 1.0, 3.7, 9.99, 17.03, 25.0, 35.9, 45.99, 46.01, 60.0, 120.0, 500.0}) {
    boys(BOYS_MAX, T, F);
    for (int m : {0, 1, 4, 9, 16, 24}) {
      double ref = boys_quad(m, T);
      NEAR(F[m] / ref, 1.0, 3e-13);
    }
  }
  boys(8, 0, F);
  for (int m = 0; m <= 8; ++m) NEAR(F[m], 1.0 / (2 * m + 1), 4e-16);
  boys(0, 2.0, F);
  NEAR(F[0], 0.5 * std::sqrt(PI / 2) * std::erf(std::sqrt(2.0)), 5e-16);
}

TEST("normalisation, s to g, both function types") {
  Rng r(1);
  for (int l = 0; l <= MAX_L; ++l)
    for (bool pure : {true, false}) {
      Basis b;
      add_shell(b, random_shell(r, l, pure));
      Mat S = overlap(b);
      for (int i = 0; i < b.nbf; ++i) NEAR(S(i, i), 1.0, 1e-13);
      if (pure)
        for (int i = 0; i < b.nbf; ++i)
          for (int j = 0; j < i; ++j) NEAR(S(i, j), 0.0, 1e-13);
      CHECK(b.nbf == (pure ? 2 * l + 1 : ncart(l)));
    }
}

TEST("spherical functions are eigenfunctions of L^2") {
  for (int l = 0; l <= MAX_L; ++l) {
    Basis b;
    add_shell(b, make_shell(l, true, {0.8, 2.0}, {0.6, 0.5}, {0.3, -0.2, 0.5}, 0));
    auto L = angular_momentum(b, {0.3, -0.2, 0.5});
    Mat L2 = L[0] * L[0] + L[1] * L[1] + L[2] * L[2];  // (-i)^2 gives the minus sign
    for (int i = 0; i < b.nbf; ++i)
      for (int j = 0; j < b.nbf; ++j) NEAR(L2(i, j), i == j ? -l * (l + 1.0) : 0.0, 1e-11);
    // [Lx, Ly] = -(r x nabla)_z for the real antisymmetric matrices.
    Mat c = L[0] * L[1] - L[1] * L[0] + L[2];
    NEAR(max_abs(c), 0.0, 1e-11);
  }
}

TEST("one-electron integrals against uniform-grid quadrature") {
  Molecule m = bohr({{7, {0, 0, 0.1}}, {8, {0.3, 0.4, 1.5}}});
  Basis b;
  Rng r(5);
  for (int l = 0; l <= MAX_L; ++l) {
    Shell s = make_shell(l, l % 2 == 0, {r.u(0.5, 1.0), r.u(1.0, 1.8)}, {0.6, 0.5}, {0, 0, 0}, 0);
    s.x = m.atoms[l % 2].x;
    s.atom = l % 2;
    add_shell(b, s);
  }
  Mat S = overlap(b), T = kinetic(b);
  auto d = dipole(b, {0.1, 0.2, -0.3});
  auto q = second_moment(b, {0.1, 0.2, -0.3});
  auto nb = nabla(b);
  auto L = angular_momentum(b, {0.1, 0.2, -0.3});
  int n = b.nbf;
  Mat s0(n, n), t0(n, n), d0[3], q0[6], n0[3], l0[3];
  for (auto& x : d0) x = Mat(n, n);
  for (auto& x : q0) x = Mat(n, n);
  for (auto& x : n0) x = Mat(n, n);
  for (auto& x : l0) x = Mat(n, n);
  // The trapezoidal rule converges geometrically for Gaussians, so this needs no atom-centred grid.
  Grid g;
  const double step = 0.25;
  for (double x = -6; x <= 6.5; x += step)
    for (double y = -6; y <= 6.5; y += step)
      for (double z = -6; z <= 8.2; z += step) g.x.push_back({x, y, z}), g.w.push_back(step * step * step);
  std::vector<double> o(4 * n);
  for (std::size_t p = 0; p < g.x.size(); ++p) {
    eval_basis(b, g.x[p], 1, o.data());
    Vec3 x = g.x[p] - Vec3{0.1, 0.2, -0.3};
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        double w = g.w[p] * o[i], ov = w * o[j];
        s0(i, j) += ov;
        int c = 0;
        for (int k = 0; k < 3; ++k) {
          t0(i, j) += 0.5 * g.w[p] * o[(k + 1) * n + i] * o[(k + 1) * n + j];
          d0[k](i, j) += x[k] * ov;
          n0[k](i, j) += w * o[(k + 1) * n + j];
          l0[k](i, j) += w * (x[(k + 1) % 3] * o[((k + 2) % 3 + 1) * n + j] - x[(k + 2) % 3] * o[((k + 1) % 3 + 1) * n + j]);
          for (int k2 = k; k2 < 3; ++k2) q0[c++](i, j) += x[k] * x[k2] * ov;
        }
      }
  }
  NEAR(max_abs(S - s0), 0, 2e-7);
  NEAR(max_abs(T - t0), 0, 2e-7);
  for (int k = 0; k < 3; ++k) {
    NEAR(max_abs(d[k] - d0[k]), 0, 2e-7);
    NEAR(max_abs(nb[k] - n0[k]), 0, 2e-7);
    NEAR(max_abs(L[k] - l0[k]), 0, 2e-7);
    NEAR(max_abs(nb[k] + nb[k].t()), 0, 1e-12);
  }
  for (int k = 0; k < 6; ++k) NEAR(max_abs(q[k] - q0[k]), 0, 2e-7);
}

TEST("repulsion integrals: closed form for four s functions") {
  auto sh = [](double a, Vec3 x) { return make_shell(0, true, {a}, {1}, x, 0); };
  Shell A = sh(0.9, {0, 0, 0}), B = sh(1.7, {0.5, 0, 0}), C = sh(0.4, {0, 1, 0.2}), D = sh(2.2, {-0.3, 0.1, 1});
  double out, p = 2.6, q = 2.6;
  eri_md(make_pair(A, B), make_pair(C, D), &out);
  Vec3 P = (1 / p) * (0.9 * A.x + 1.7 * B.x), Q = (1 / q) * (0.4 * C.x + 2.2 * D.x);
  auto N = [](double a) { return std::pow(2 * a / PI, 0.75); };
  double F[1], T = p * q / (p + q) * dot(P - Q, P - Q);
  F[0] = 0.5 * std::sqrt(PI / T) * std::erf(std::sqrt(T));
  double K = std::exp(-0.9 * 1.7 / p * dot(A.x - B.x, A.x - B.x) - 0.4 * 2.2 / q * dot(C.x - D.x, C.x - D.x));
  NEAR(out, N(0.9) * N(1.7) * N(0.4) * N(2.2) * K * 2 * std::pow(PI, 2.5) / (p * q * std::sqrt(p + q)) * F[0], 1e-14);
  // Self repulsion of a normalised s Gaussian density: 2 sqrt(a/pi).
  eri_md(make_pair(A, A), make_pair(A, A), &out);
  NEAR(out, 2 * std::sqrt(0.9 / PI), 1e-14);
}

TEST("repulsion integrals: McMurchie-Davidson = Rys, s to g") {
  Rng r(17);
  double worst = 0;
  for (int l1 = 0; l1 <= MAX_L; ++l1)
    for (int l2 = 0; l2 <= l1; ++l2)
      for (int l3 = 0; l3 <= MAX_L; l3 += (l1 + l2) % 2 + 1)
        for (int l4 = 0; l4 <= l3; l4 += 1 + (l1 > 2)) {
          Shell a = random_shell(r, l1, r.i(2)), b = random_shell(r, l2, r.i(2)), c = random_shell(r, l3, r.i(2)), d = random_shell(r, l4, r.i(2));
          if (l1 + l2 + l3 + l4 > 9) a.exp.resize(1), b.exp.resize(1), c.exp.resize(1), d.exp.resize(1);
          std::vector<double> x(a.nf * b.nf * c.nf * d.nf), y = x;
          eri_md(make_pair(a, b), make_pair(c, d), x.data());
          eri_rys(a, b, c, d, y.data());
          double big = 1e-3;
          for (double v : x) big = std::max(big, std::fabs(v));
          worst = std::max(worst, maxdiff(x, y) / big);
        }
  NEAR(worst, 0, 2e-10);
  Shell g[4];
  for (auto& s : g) {
    s = random_shell(r, 4, true, 0.4);
    s.exp.resize(1);
  }
  std::vector<double> x(6561), y = x;
  eri_md(make_pair(g[0], g[1]), make_pair(g[2], g[3]), x.data());
  eri_rys(g[0], g[1], g[2], g[3], y.data());
  double big = 0;
  for (double v : x) big = std::max(big, std::fabs(v));
  NEAR(maxdiff(x, y) / big, 0, 1e-11);
}

TEST("rys rule reproduces Boys moments") {
  double t2[16], w[16], F[BOYS_MAX + 1];
  for (int n = 1; n <= 9; ++n)
    for (double T : {0.0, 0.5, 6.0, 30.0, 200.0}) {
      rys_rule(n, T, t2, w);
      boys(2 * n - 1, T, F);
      for (int m = 0; m < 2 * n; ++m) {
        double s = 0;
        for (int k = 0; k < n; ++k) s += w[k] * std::pow(t2[k], m);
        NEAR(s / F[m], 1.0, 1e-9);
      }
    }
}

TEST("repulsion integrals against numeric quadrature") {
  // (ab|cd) = int ab(r) V_cd(r), with V_cd from the one-electron potential code and ab on a grid.
  Molecule m = bohr({{6, {0, 0, 0}}, {8, {0.2, 0.3, 1.9}}});
  Rng r(23);
  for (int trial = 0; trial < 3; ++trial) {
    Basis b;
    int ls[4] = {1 + trial, trial, 2, 1};
    for (int k = 0; k < 4; ++k) {
      Shell s = random_shell(r, ls[k], true, 0);
      s.x = m.atoms[k % 2].x;
      add_shell(b, s);
    }
    Grid g = make_grid(m, 60, 194);
    const Shell &A = b.sh[0], &B = b.sh[1], &C = b.sh[2], &D = b.sh[3];
    std::vector<double> x(A.nf * B.nf * C.nf * D.nf), y(x.size(), 0.0), phi(b.nbf);
    eri_md(make_pair(A, B), make_pair(C, D), x.data());
    Pair cd = make_pair(C, D);
    std::vector<double> v(cd.nfun());
    for (std::size_t p = 0; p < g.x.size(); ++p) {
      eval_basis(b, g.x[p], 0, phi.data());
      pair_coulomb(cd, g.x[p], {0, 0, 0}, v.data());
      std::size_t q = 0;
      for (int i = 0; i < A.nf; ++i)
        for (int j = 0; j < B.nf; ++j)
          for (int k = 0; k < cd.nfun(); ++k) y[q++] += g.w[p] * phi[A.off + i] * phi[B.off + j] * v[k];
    }
    NEAR(maxdiff(x, y), 0, 2e-5);
  }
}

TEST("pair derivatives against finite differences") {
  Rng r(31);
  const double h = 1e-4;
  for (int l = 0; l <= 3; ++l) {
    Shell a = random_shell(r, l, true), b = random_shell(r, (l + 2) % 4, true), c = random_shell(r, 1, true), d = random_shell(r, 0, true);
    Pair cd = make_pair(c, d);
    int n = a.nf * b.nf * c.nf * d.nf;
    std::vector<double> x(6 * n), p(n), m(n), o(n), x2(36 * n);
    eri_md(make_pair(a, b, first_derivs()), cd, x.data());
    eri_md(make_pair(a, b, second_derivs()), cd, x2.data());
    eri_md(make_pair(a, b), cd, o.data());
    double w1 = 0, w2 = 0, big = 1e-6;
    for (int k = 0; k < 6; ++k) {
      Shell ap = a, am = a, bp = b, bm = b;
      (k < 3 ? ap : bp).x[k % 3] += h;
      (k < 3 ? am : bm).x[k % 3] -= h;
      eri_md(make_pair(ap, bp), cd, p.data());
      eri_md(make_pair(am, bm), cd, m.data());
      for (int i = 0; i < n; ++i) {
        big = std::max({big, std::fabs(x[k * n + i]), std::fabs(x2[(7 * k) * n + i])});
        w1 = std::max(w1, std::fabs((p[i] - m[i]) / (2 * h) - x[k * n + i]));
        w2 = std::max(w2, std::fabs((p[i] - 2 * o[i] + m[i]) / (h * h) - x2[7 * k * n + i]));
      }
    }
    NEAR(w1 / big, 0, 5e-7);
    NEAR(w2 / big, 0, 1e-5);
  }
}

TEST("translation invariance of repulsion derivatives") {
  Rng r(37);
  Shell a = random_shell(r, 2, true), b = random_shell(r, 1, true), c = random_shell(r, 3, true), d = random_shell(r, 0, true);
  Pair ab = make_pair(a, b), cd = make_pair(c, d);
  int nb = ab.nfun(), nk = cd.nfun();
  std::vector<double> x(6 * nb * nk), y(6 * nb * nk);
  eri_md(make_pair(a, b, first_derivs()), cd, x.data());
  eri_md(ab, make_pair(c, d, first_derivs()), y.data());
  for (int k = 0; k < 3; ++k) {
    double w = 0;
    for (int i = 0; i < nb; ++i)
      for (int j = 0; j < nk; ++j)
        w = std::max(w, std::fabs(x[(k * nb + i) * nk + j] + x[((k + 3) * nb + i) * nk + j] + y[(i * 6 + k) * nk + j] + y[(i * 6 + k + 3) * nk + j]));
    NEAR(w, 0, 1e-12);
  }
}

TEST("integral driver: symmetry, Schwarz bound, screening, J and K") {
  Molecule m = bent();
  m.atoms[2].x[0] -= 2;  // stretched, so that small integrals occur
  bool pure;
  BasisDef def = builtin_basis("6-31g*", &pure);
  Basis b = build_basis(m, def, pure);
  Eri g = compute_eri(b, 0), gr = compute_eri(b, 0, true), gs = compute_eri(b, 1e-9);
  NEAR(maxdiff(g.v, gr.v), 0, 1e-11);
  NEAR(maxdiff(g.v, gs.v), 0, 1e-9);
  Mat Q = schwarz(b);
  std::vector<double> buf;
  bool ok = true;
  int ns = static_cast<int>(b.sh.size());
  for (int i = 0; i < ns; ++i)
    for (int j = 0; j < ns; ++j)
      for (int k = 0; k < ns; ++k)
        for (int l = 0; l < ns; ++l) {
          const Shell &A = b.sh[i], &B = b.sh[j], &C = b.sh[k], &D = b.sh[l];
          buf.resize(A.nf * B.nf * C.nf * D.nf);
          eri_md(make_pair(A, B), make_pair(C, D), buf.data());
          std::size_t q = 0;
          for (int x = 0; x < A.nf; ++x)
            for (int y = 0; y < B.nf; ++y)
              for (int z = 0; z < C.nf; ++z)
                for (int w = 0; w < D.nf; ++w, ++q) {
                  ok = ok && std::fabs(buf[q]) <= Q(i, j) * Q(k, l) + 1e-12;
                  ok = ok && std::fabs(buf[q] - g(A.off + x, B.off + y, C.off + z, D.off + w)) < 1e-12;
                }
        }
  CHECK(ok);
  Rng r(3);
  Mat D1(b.nbf, b.nbf), D2(b.nbf, b.nbf);
  for (int i = 0; i < b.nbf; ++i)
    for (int j = 0; j <= i; ++j) D1(i, j) = D1(j, i) = r.u(-1, 1), D2(i, j) = D2(j, i) = r.u(-1, 1);
  std::vector<Mat> J, K;
  build_jk(g, {&D1, &D2}, J, K);
  for (int k = 0; k < 2; ++k) {
    const Mat& D = k ? D2 : D1;
    Mat j(b.nbf, b.nbf), x(b.nbf, b.nbf);
    for (int p = 0; p < b.nbf; ++p)
      for (int q = 0; q < b.nbf; ++q)
        for (int s = 0; s < b.nbf; ++s)
          for (int t = 0; t < b.nbf; ++t) j(p, q) += g(p, q, s, t) * D(s, t), x(p, q) += g(p, s, q, t) * D(s, t);
    NEAR(max_abs(J[k] - j), 0, 1e-11);
    NEAR(max_abs(K[k] - x), 0, 1e-11);
  }
  // Two heavy fragments far apart: most quartets vanish and the energy does not move.
  Molecule far = angstrom({{10, {0, 0, 0}}, {10, {0, 0, 14}}});
  Eri a = compute_eri(build_basis(far, def, pure), 1e-12);
  CHECK(a.screened > a.computed / 2);
}

TEST("linear algebra") {
  Rng r(2);
  for (int n : {1, 2, 5, 40}) {
    Mat A(n, n);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j) A(i, j) = A(j, i) = r.u(-1, 1);
    Eig e = eigh(A);
    Mat L = e.v;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) L(i, j) *= e.w[j];
    NEAR(max_abs(L * e.v.t() - A), 0, 1e-12);
    NEAR(max_abs(e.v.t() * e.v - Mat::identity(n)), 0, 1e-12);
    Mat B(n, 2);
    for (double& x : B.a) x = r.u();
    NEAR(max_abs(A * solve(A, B) - B), 0, 1e-10);
  }
  Mat Z(3, 3);
  THROWS(solve(Z, Mat(3, 1)));
  Mat bad(2, 2, std::nan(""));
  THROWS(eigh(bad));
}

TEST("results do not depend on the thread count") {
  set_max_threads(1);
  System a = make_system(bent(), "6-31g*");
  ScfResult x = run_scf(a, {});
  set_max_threads(4);
  System b = make_system(bent(), "6-31g*");
  ScfResult y = run_scf(b, {});
  CHECK(a.g.v == b.g.v);
  CHECK(x.E == y.E);
  CHECK(x.Da.a == y.Da.a);
}

MAIN
