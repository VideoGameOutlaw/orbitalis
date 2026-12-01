#include "check.hpp"
#include "molecules.hpp"

namespace {
double dfact(int n) {
  double r = 1;
  for (; n > 1; n -= 2) r *= n;
  return r;
}
/// Largest error over all monomials of total degree at most d.
double exactness(const AngularRule& r, int d, bool relative = false) {
  double worst = 0;
  for (int a = 0; a <= d; ++a)
    for (int b = 0; a + b <= d; ++b)
      for (int c = 0; a + b + c <= d; ++c) {
        double s = 0;
        for (std::size_t k = 0; k < r.x.size(); ++k) s += r.w[k] * std::pow(r.x[k][0], a) * std::pow(r.x[k][1], b) * std::pow(r.x[k][2], c);
        double ex = (a % 2 || b % 2 || c % 2) ? 0 : dfact(a - 1) * dfact(b - 1) * dfact(c - 1) / dfact(a + b + c + 1);
        worst = std::max(worst, std::fabs(s - ex) / (relative && ex != 0 ? ex : 1));
      }
  return worst;
}
/// Radial integral of a spherical spin-resolved density with known derivative.
double radial(const Functional& f, const std::function<double(double)>& ra, const std::function<double(double)>& rb) {
  double s = 0;
  const double h = 0.005;
  for (double u = -12; u < 3.6; u += h) {
    double r = std::exp(u), d = 1e-5 * r;
    double ga = (ra(r + d) - ra(r - d)) / (2 * d), gb = (rb(r + d) - rb(r - d)) / (2 * d);
    s += 4 * PI * r * r * r * h * eval_xc(f, ra(r), rb(r), ga * ga, ga * gb, gb * gb).e;
  }
  return s;
}
}  // namespace

TEST("octahedral rules are exact to their stated degree and no further") {
  CHECK(lebedev_sizes().size() == 9);
  for (int n : lebedev_sizes()) {
    const AngularRule& r = lebedev(n);
    CHECK(static_cast<int>(r.x.size()) == n);
    NEAR(exactness(r, r.degree), 0, 2e-14);
    CHECK(exactness(r, r.degree + 1, true) > 1e-5);
    for (double w : r.w) CHECK(w > 0);
  }
  for (int d : {3, 8, 15, 29}) NEAR(exactness(product_rule(d), d), 0, 1e-13);
  THROWS(lebedev(7));
}

TEST("grid integrates densities") {
  for (auto m : {water(), bohr({{6, {0, 0, 0}}, {8, {0, 0, 2.13}}})}) {
    System s = make_system(m, "cc-pvdz");
    ScfResult r = run_scf(s, {});
    double prev = 1;
    for (auto lv : {"coarse", "medium", "fine"}) {
      Grid g = make_grid(m, lv);
      std::vector<double> o(s.bs.nbf);
      double n = 0;
      Mat D = r.D();
      for (std::size_t p = 0; p < g.x.size(); ++p) {
        eval_basis(s.bs, g.x[p], 0, o.data());
        double rho = 0;
        for (int i = 0; i < s.bs.nbf; ++i)
          for (int j = 0; j < s.bs.nbf; ++j) rho += D(i, j) * o[i] * o[j];
        n += g.w[p] * rho;
      }
      double err = std::fabs(n - m.electrons());
      CHECK(err < prev);
      prev = std::max(err, 1e-7);
    }
    CHECK(prev < 2e-5);
  }
}

TEST("basis derivatives on the grid") {
  Basis b;
  for (int l = 0; l <= MAX_L; ++l) add_shell(b, make_shell(l, l % 2, {0.7, 1.9}, {0.5, 0.6}, {0.1, -0.2, 0.3}, 0));
  std::vector<double> o(10 * b.nbf), p(10 * b.nbf), m(10 * b.nbf);
  Vec3 x{0.8, 0.4, -0.5};
  eval_basis(b, x, 2, o.data());
  static const int H[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};
  const double h = 1e-5;
  for (int k = 0; k < 3; ++k) {
    Vec3 a = x, c = x;
    a[k] += h;
    c[k] -= h;
    eval_basis(b, a, 2, p.data());
    eval_basis(b, c, 2, m.data());
    double w = 0;
    for (int i = 0; i < b.nbf; ++i) {
      w = std::max(w, std::fabs((p[i] - m[i]) / (2 * h) - o[(1 + k) * b.nbf + i]));
      for (int l = 0; l < 3; ++l) w = std::max(w, std::fabs((p[(1 + l) * b.nbf + i] - m[(1 + l) * b.nbf + i]) / (2 * h) - o[H[k][l] * b.nbf + i]));
    }
    NEAR(w, 0, 1e-8);
  }
}

TEST("functional derivatives against finite differences") {
  Rng r(6);
  for (auto& n : functional_names()) {
    Functional f = functional(n);
    for (int t = 0; t < 12; ++t) {
      double x[5] = {r.u(0.01, 1.5), r.u(0.01, 1.5), r.u(0.01, 2), 0, r.u(0.01, 2)};
      x[3] = r.u(-0.9, 0.9) * std::sqrt(x[2] * x[4]);
      XcPoint p = eval_xc(f, x[0], x[1], x[2], x[3], x[4]);
      double d[5] = {p.vra, p.vrb, p.vaa, p.vab, p.vbb};
      for (int k = 0; k < 5; ++k) {
        double a[5], b[5], h = 1e-5 * std::max(0.01, std::fabs(x[k]));
        std::copy(x, x + 5, a);
        std::copy(x, x + 5, b);
        a[k] += h;
        b[k] -= h;
        NEAR((eval_xc(f, a[0], a[1], a[2], a[3], a[4]).e - eval_xc(f, b[0], b[1], b[2], b[3], b[4]).e) / (2 * h), d[k], 1e-6);
      }
      // Spin exchange symmetry.
      NEAR(eval_xc(f, x[1], x[0], x[4], x[3], x[2]).e, p.e, 1e-13);
    }
  }
}

TEST("exact constraints") {
  Functional lda = functional("pw92"), pbe = functional("pbe"), vwn = functional("lda"), blyp = functional("blyp");
  Functional x = functional("slater"), lyp;
  lyp.lyp = 1;
  for (double n : {0.01, 0.3, 4.0}) {
    // Vanishing gradient: PBE reduces to the local spin density approximation.
    NEAR(eval_xc(pbe, n, 0.4 * n, 0, 0, 0).e, eval_xc(lda, n, 0.4 * n, 0, 0, 0).e, 2e-6 * n);
    // The two parametrisations of the same Monte Carlo data agree to about one percent.
    double c1 = eval_xc(vwn, n, n, 0, 0, 0).e - eval_xc(x, n, n, 0, 0, 0).e, c2 = eval_xc(lda, n, n, 0, 0, 0).e - eval_xc(x, n, n, 0, 0, 0).e;
    NEAR(c1 / c2, 1.0, 0.015);
    // LYP vanishes for a fully polarised density.
    NEAR(eval_xc(lyp, n, 0, 0.3, 0, 0).e, 0, 1e-9);
    // Dirac exchange of the unpolarised gas.
    NEAR(eval_xc(x, n, n, 0, 0, 0).e, -0.75 * std::pow(3 / PI, 1.0 / 3) * std::pow(2 * n, 4.0 / 3), 1e-12);
    // Uniform scaling of exchange: E[l^3 n(l r)] = l E[n].
    Functional px;
    px.pbex = 1;
    double l = 1.7;
    NEAR(eval_xc(px, l * l * l * n, l * l * l * n, std::pow(l, 8) * 0.2, 0, std::pow(l, 8) * 0.2).e, std::pow(l, 4) * eval_xc(px, n, n, 0.2, 0, 0.2).e, 1e-10 * std::pow(l, 4));
  }
}

TEST("published exchange and correlation energies of H and He") {
  // Hydrogen: exact density exp(-2r)/pi in one spin channel.
  auto h = [](double r) { return std::exp(-2 * r) / PI; };
  auto none = [](double) { return 0.0; };
  Functional x = functional("slater"), b88 = x, pbe, cp, cl, vw;
  b88.b88 = 1;
  pbe.pbex = 1;
  cp.pbec = 1;
  cl.pw92 = 1;
  vw.vwn5 = 1;
  NEAR(radial(x, h, none), -0.2680, 1e-4);
  NEAR(radial(b88, h, none), -0.3098, 1e-4);
  NEAR(radial(pbe, h, none), -0.3059, 1e-4);
  NEAR(radial(cl, h, none), -0.0222, 2e-4);
  NEAR(radial(vw, h, none), -0.0222, 2e-4);
  NEAR(radial(cp, h, none), -0.0060, 2e-4);
  // Helium: Hartree-Fock density in a large s basis.
  Molecule he = bohr({{2, {0, 0, 0}}});
  Basis b;
  for (int k = 0; k < 16; ++k) add_shell(b, make_shell(0, true, {0.08 * std::pow(2.1, k)}, {1}, {0, 0, 0}, 0));
  System s = make_system(he, b);
  ScfResult r = run_scf(s, {});
  auto half = [&](double rr) {
    static thread_local std::vector<double> o(64);
    eval_basis(b, {0, 0, rr}, 0, o.data());
    double v = 0;
    for (int i = 0; i < b.nbf; ++i) v += r.Ca(i, 0) * o[i];
    return v * v;
  };
  Functional lyp;
  lyp.lyp = 1;
  NEAR(radial(x, half, half), -0.8840, 2e-4);
  NEAR(radial(b88, half, half), -1.0255, 2e-4);
  NEAR(radial(pbe, half, half), -1.0136, 2e-4);
  NEAR(radial(lyp, half, half), -0.0438, 1e-4);
  NEAR(radial(cp, half, half), -0.0420, 2e-4);
  NEAR(radial(cl, half, half), -0.1125, 3e-4);
}

TEST("Kohn-Sham energies") {
  // Published B3LYP/6-31G* totals at their own minima.
  Level l;
  l.method = "b3lyp";
  l.basis = "6-31g*";
  l.grid = "fine";
  OptResult w = optimise(angstrom({{8, {0, 0, 0}}, {1, {0, 0.76, 0.59}}, {1, {0, -0.76, 0.59}}}), l);
  NEAR(w.E, -76.40895, 2e-5);
  OptResult f = optimise(angstrom({{6, {0, 0, 0}}, {8, {0, 0, 1.2065}}, {1, {0, 0.938, -0.58}}, {1, {0, -0.938, -0.58}}}), l);
  NEAR(f.E, -114.50047, 3e-5);
  // Helium LDA (VWN5) basis-set limit -2.834836.
  Molecule he = bohr({{2, {0, 0, 0}}});
  Basis b;
  for (int k = 0; k < 20; ++k) add_shell(b, make_shell(0, true, {0.05 * std::pow(2.0, k)}, {1}, {0, 0, 0}, 0));
  System s = make_system(he, b);
  Functional lda = functional("lda");
  Grid g = make_grid(he, 100, 50);
  ScfOptions o;
  o.xc = &lda;
  o.grid = &g;
  NEAR(run_scf(s, o).E, -2.834836, 3e-6);
  // Restricted and unrestricted code paths coincide for a closed shell.
  System t = make_system(bent(), "6-31g");
  for (auto n : {"lda", "pbe", "b3lyp"}) {
    Functional fn = functional(n);
    Grid gr = make_grid(bent(), "medium");
    ScfOptions a;
    a.xc = &fn;
    a.grid = &gr;
    ScfOptions u = a;
    u.ref = Ref::UHF;
    NEAR(run_scf(t, a).E, run_scf(t, u).E, 1e-9);
  }
}

TEST("grid energy is nearly rotation invariant and converges") {
  Level l;
  l.method = "pbe";
  l.basis = "6-31g*";
  l.grid = "fine";
  double a = single_point(bent(), l).E, b = single_point(moved(bent()), l).E;
  NEAR(a, b, 2e-5);
  l.grid = "medium";
  NEAR(single_point(bent(), l).E, a, 5e-5);
}

MAIN
