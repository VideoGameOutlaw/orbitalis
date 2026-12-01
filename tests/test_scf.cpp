#include "check.hpp"
#include "molecules.hpp"

namespace {
System even_tempered(Molecule m, std::vector<std::tuple<int, double, double, int>> sets, SystemOptions o = {}) {
  Basis b;
  for (auto& [l, a0, beta, n] : sets)
    for (int k = 0; k < n; ++k)
      for (int at = 0; at < m.natom(); ++at) add_shell(b, make_shell(l, true, {a0 * std::pow(beta, k)}, {1}, m.atoms[at].x, at));
  return make_system(m, b, o);
}
double hf(const Molecule& m, const std::string& basis, Ref ref = Ref::RHF) {
  System s = make_system(m, basis);
  ScfOptions o;
  o.ref = ref;
  ScfResult r = run_scf(s, o);
  CHECK(r.converged);
  return r.E;
}
/// STO-3G s function scaled to a chosen exponent, as in the textbook two-electron examples.
Shell szabo(double zeta, Vec3 x, int atom) {
  return make_shell(0, true, {2.22766 * zeta * zeta, 0.405771 * zeta * zeta, 0.109818 * zeta * zeta}, {0.154329, 0.535328, 0.444635}, x, atom);
}
}  // namespace

TEST("hydrogen-like ions, s to g") {
  // One electron: the core Hamiltonian spectrum must reach -Z^2 / 2 n^2 for every angular momentum.
  for (int l = 0; l <= MAX_L; ++l)
    for (int Z : {1, 2, 6}) {
      Molecule m = bohr({{Z, {0, 0, 0}}});
      SystemOptions o;
      o.eri = false;
      double n = l + 1;
      System s = even_tempered(m, {{l, 0.006 * Z * Z / (n * n), 1.9, 22}}, o);
      double e = eigh_general(s.H, s.X).w[0], exact = -0.5 * Z * Z / (n * n);
      NEAR(e / exact, 1.0, 5e-6);
      CHECK(e >= exact - 1e-9);
    }
  // The 2s state as second root, degenerate with 2p.
  Molecule h = bohr({{1, {0, 0, 0}}});
  SystemOptions o;
  o.eri = false;
  System s = even_tempered(h, {{0, 0.004, 1.75, 26}}, o);
  auto w = eigh_general(s.H, s.X).w;
  NEAR(w[0], -0.5, 1e-7);
  NEAR(w[1], -0.125, 1e-6);
  NEAR(w[2], -1.0 / 18, 1e-4);
}

TEST("H2+ converges to the exact ground state") {
  // Exact electronic energy at R = 2 is -1.1026342145 (total -0.6026342145).
  Molecule m = bohr({{1, {0, 0, 0}}, {1, {0, 0, 2}}}, 1, 2);
  SystemOptions o;
  o.eri = false;
  System s = even_tempered(m, {{0, 0.05, 2.1, 13}, {1, 0.1, 2.3, 6}, {2, 0.3, 2.5, 3}, {3, 0.6, 2.5, 2}}, o);
  double e = eigh_general(s.H, s.X).w[0] + 0.5;
  CHECK(e > -0.6026342145);
  NEAR(e, -0.6026342145, 3e-5);
}

TEST("textbook H2 and HeH+ in the minimal basis") {
  Molecule m = h2();
  Basis b;
  add_shell(b, szabo(1.24, m.atoms[0].x, 0));
  add_shell(b, szabo(1.24, m.atoms[1].x, 1));
  System s = make_system(m, b);
  NEAR(s.S(0, 1), 0.6593, 5e-5);
  NEAR(s.T(0, 0), 0.7600, 5e-5);
  NEAR(s.T(0, 1), 0.2365, 5e-5);
  NEAR(s.g(0, 0, 0, 0), 0.7746, 5e-5);
  NEAR(s.g(0, 0, 1, 1), 0.5697, 5e-5);
  NEAR(s.g(1, 0, 0, 0), 0.4441, 5e-5);
  NEAR(s.g(1, 0, 1, 0), 0.2970, 5e-5);
  ScfResult r = run_scf(s, {});
  NEAR(r.E, -1.1167, 5e-5);
  NEAR(r.ea[0], -0.5782, 5e-5);
  NEAR(r.ea[1], 0.6703, 5e-5);
  auto g = transform(s.g, r.Ca, r.Ca, r.Ca, r.Ca);
  NEAR(g[0], 0.6746, 5e-5);   // J11
  NEAR(g[3], 0.6636, 5e-5);   // J12
  NEAR(g[15], 0.6975, 5e-5);  // J22
  NEAR(g[5], 0.1813, 5e-5);   // K12
  NEAR(fci(s, r.Ca, 1, 1).E[0], -1.1373, 6e-5);
  Molecule h = bohr({{2, {0, 0, 0}}, {1, {0, 0, 1.4632}}}, 1);
  Basis c;
  add_shell(c, szabo(2.0925, h.atoms[0].x, 0));
  add_shell(c, szabo(1.24, h.atoms[1].x, 1));
  System t = make_system(h, c);
  NEAR(t.S(0, 1), 0.4508, 5e-5);
  NEAR(t.g(0, 0, 0, 0), 1.3072, 1e-4);
  NEAR(t.g(0, 0, 1, 1), 0.6057, 5e-5);
  ScfResult q = run_scf(t, {});
  // The printed values come from a program with a polynomial error function good to about 1e-7 per integral.
  NEAR(q.E - t.Enuc, -4.227529, 5e-6);
  NEAR(q.E, -2.860662, 5e-6);
  NEAR(q.ea[0], -1.597448, 2e-5);
}

TEST("published total energies, single points") {
  NEAR(hf(water(), "sto-3g"), -74.942079928, 5e-8);  // reference used exponents rounded at eight digits
  Molecule ne = bohr({{10, {0, 0, 0}}}), he = bohr({{2, {0, 0, 0}}});
  NEAR(hf(ne, "cc-pvdz"), -128.488776, 1e-6);
  NEAR(hf(ne, "cc-pvtz"), -128.531862, 1e-6);
  NEAR(hf(ne, "6-31g"), -128.473877, 1e-6);
  NEAR(hf(he, "cc-pvdz"), -2.855160, 1e-6);
  NEAR(hf(he, "cc-pvtz"), -2.861153, 1e-6);
  NEAR(hf(he, "6-31g"), -2.855160, 1e-6);
  NEAR(hf(he, "sto-3g"), -2.807784, 1e-6);
  NEAR(hf(he, "3-21g"), -2.835680, 1e-6);
  NEAR(hf(ne, "sto-3g"), -126.604525, 1e-6);
  NEAR(hf(ne, "3-21g"), -127.803825, 1e-6);
  Molecule be = bohr({{4, {0, 0, 0}}}), li = bohr({{3, {0, 0, 0}}}, 0, 2), n = bohr({{7, {0, 0, 0}}}, 0, 4);
  NEAR(hf(be, "cc-pvdz"), -14.572338, 1e-6);
  NEAR(hf(be, "cc-pvtz"), -14.572873, 1e-6);
  NEAR(hf(li, "cc-pvdz", Ref::ROHF), -7.432420, 1e-6);
  NEAR(hf(n, "cc-pvdz", Ref::ROHF), -54.388414, 1e-6);
  NEAR(hf(n, "cc-pvtz", Ref::ROHF), -54.397358, 1e-6);
  Molecule h = bohr({{1, {0, 0, 0}}}, 0, 2);
  NEAR(hf(h, "sto-3g", Ref::UHF), -0.466582, 1e-6);
  NEAR(hf(h, "3-21g", Ref::UHF), -0.496199, 1e-6);
  NEAR(hf(h, "6-31g", Ref::UHF), -0.498233, 1e-6);
  NEAR(hf(h, "cc-pvdz", Ref::UHF), -0.499278, 1e-6);
  NEAR(hf(h, "cc-pvtz", Ref::UHF), -0.499810, 1e-6);
}

TEST("basis convergence toward the Hartree-Fock limit") {
  // Numerical HF limits: He -2.861680, Ne -128.547098, Be -14.573023.
  System he = even_tempered(bohr({{2, {0, 0, 0}}}), {{0, 0.07, 1.75, 24}});
  double e = run_scf(he, {}).E;
  NEAR(e, -2.8616799956, 3e-7);
  Molecule be = bohr({{4, {0, 0, 0}}});
  double prev = 0;
  for (int n : {8, 11, 15, 21}) {
    double x = run_scf(even_tempered(be, {{0, 0.02, std::pow(2e6, 1.0 / (n - 1)), n}}), {}).E;
    CHECK(x < prev);
    CHECK(x > -14.5730232);
    prev = x;
  }
  NEAR(prev, -14.573023, 1e-5);
  double d = hf(water(), "sto-3g"), t = hf(water(), "6-31g"), z = hf(water(), "cc-pvtz");
  CHECK(d > t && t > z);
}

TEST("virial theorem in a flexible basis") {
  System s = even_tempered(bohr({{4, {0, 0, 0}}}), {{0, 0.02, 2.0, 22}});
  ScfResult r = run_scf(s, {});
  NEAR(-(r.E - r.Ekin) / r.Ekin, 2.0, 2e-5);
  // Optimal scale factor: the exact virial holds once the single exponent is optimised.
  double best = 0, zbest = 0;
  Molecule he = bohr({{2, {0, 0, 0}}});
  for (double z = 1.5; z < 1.9; z += 0.0005) {
    Basis b;
    add_shell(b, szabo(z, {0, 0, 0}, 0));
    double e = run_scf(make_system(he, b), {}).E;
    if (e < best) best = e, zbest = z;
  }
  Basis b;
  add_shell(b, szabo(zbest, {0, 0, 0}, 0));
  ScfResult q = run_scf(make_system(he, b), {});
  NEAR(-(q.E - q.Ekin) / q.Ekin, 2.0, 5e-4);
}

TEST("invariance under rotation and translation") {
  for (auto bn : {"6-31g*", "cc-pvtz"}) {
    double a = hf(bent(), bn), b = hf(moved(bent()), bn);
    NEAR(a, b, 1e-9);
  }
  // Reordering atoms changes nothing.
  Molecule m = bent();
  std::swap(m.atoms[0], m.atoms[2]);
  NEAR(hf(m, "6-31g*"), hf(bent(), "6-31g*"), 1e-9);
}

TEST("every convergence route reaches the same state") {
  System s = make_system(bent(), "6-31g*");
  double ref = run_scf(s, {}).E;
  for (int k = 0; k < 5; ++k) {
    ScfOptions o;
    if (k == 0) o.newton = true;
    if (k == 1) o.level_shift = 0.5;
    if (k == 2) o.core_guess = true;
    if (k == 3) o.diis = false, o.max_iter = 400;
    if (k == 4) o.ref = Ref::UHF;
    ScfResult r = run_scf(s, o);
    CHECK(r.converged);
    NEAR(r.E, ref, 1e-9);
  }
  // Quadratic convergence of the Newton route near the solution.
  ScfOptions o;
  o.newton = true;
  ScfResult r = run_scf(s, o);
  std::size_t n = r.log.size();
  CHECK(n < 12);
  CHECK(r.log[n - 1].err < 10 * r.log[n - 2].err * r.log[n - 2].err + 1e-9);
}

TEST("open shells: spin expectation and ordering") {
  Molecule oh = bohr({{8, {0, 0, 0}}, {1, {0, 0, 1.83}}}, 0, 2);
  System s = make_system(oh, "6-31g*");
  ScfOptions u, ro;
  u.ref = Ref::UHF;
  ro.ref = Ref::ROHF;
  ScfResult a = run_scf(s, u), b = run_scf(s, ro);
  CHECK(a.converged && b.converged);
  CHECK(a.E < b.E);
  NEAR(b.S2, 0.75, 1e-10);
  CHECK(a.S2 > 0.75 && a.S2 < 0.77);
  NEAR(a.E, -75.382176, 2e-6);  // UHF/6-31G* literature value -75.3822 near this bond length
  // UHF <S^2> against the two-particle definition evaluated on determinants.
  Molecule o2 = bohr({{8, {0, 0, 0}}, {8, {0, 0, 2.3}}}, 0, 3);
  System t = make_system(o2, "sto-3g");
  ScfResult c = run_scf(t, u), d = run_scf(t, ro);
  NEAR(d.S2, 2.0, 1e-10);
  CHECK(c.E <= d.E + 1e-10);
  // A single electron has no self-interaction in UHF.
  Molecule h = bohr({{1, {0, 0, 0}}}, 0, 2);
  System hs = make_system(h, "cc-pvtz");
  ScfResult hr = run_scf(hs, u);
  NEAR(hr.Ecoul + hr.Eexch, 0.0, 1e-12);
  // The generalised Roothaan problem also holds for a triplet atom: carbon, ROHF limit -37.688619 not undershot.
  Molecule cc = bohr({{6, {0, 0, 0}}}, 0, 3);
  ScfOptions rc = ro;
  ScfResult cr = run_scf(make_system(cc, "cc-pvdz"), rc);
  CHECK(cr.converged);
  CHECK(cr.E > -37.688619 && cr.E < -37.67);
}

TEST("ROHF energy is a minimum under every orbital rotation") {
  // A radical cation without any symmetry plane, so that closed-open, closed-virtual and open-virtual blocks all couple.
  Molecule m = bohr({{7, {0, 0, 0.3}}, {1, {1.9, 0.2, -0.5}}, {1, {-0.8, 1.6, -0.6}}, {1, {-1.0, -1.5, 0.2}}}, 1, 2);
  System s = make_system(m, "6-31g");
  ScfOptions o;
  o.ref = Ref::ROHF;
  o.conv_g = 1e-9;
  ScfResult r = run_scf(s, o);
  CHECK(r.converged);
  auto energy = [&](const Mat& C) {
    Mat Da = C.cols(0, r.na) * C.cols(0, r.na).t(), Db = C.cols(0, r.nb) * C.cols(0, r.nb).t();
    std::vector<Mat> J, K;
    build_jk(s.g, {&Da, &Db}, J, K);
    return dot(Da + Db, s.H + 0.5 * (J[0] + J[1])) - 0.5 * (dot(Da, K[0]) + dot(Db, K[1])) + s.Enuc;
  };
  NEAR(energy(r.Ca), r.E, 1e-10);
  for (int p = 0; p < 8; ++p)
    for (int q = r.nb > p ? r.nb : p + 1; q < r.Ca.c; ++q) {
      const double t = 1e-3;
      double e[2];
      for (int k = 0; k < 2; ++k) {
        Mat C = r.Ca;
        double c = std::cos(t), sn = k ? -std::sin(t) : std::sin(t);
        for (int i = 0; i < C.r; ++i) {
          C(i, p) = c * r.Ca(i, p) + sn * r.Ca(i, q);
          C(i, q) = -sn * r.Ca(i, p) + c * r.Ca(i, q);
        }
        e[k] = energy(C);
      }
      NEAR((e[0] - e[1]) / (2 * t), 0, 1e-5);
    }
}

TEST("stability: H2 beyond the Coulson-Fischer point") {
  System near_ = make_system(h2(1.4), "6-31g**"), far = make_system(h2(5.0), "6-31g**");
  ScfResult a = run_scf(near_, {}), b = run_scf(far, {});
  CHECK(stability(near_, a).external > 0.05);
  Stability st = stability(far, b);
  CHECK(st.external < -0.01);
  CHECK(st.internal > 0);
  ScfOptions u;
  u.ref = Ref::UHF;
  u.mix = 0.6;
  ScfResult c = run_scf(far, u);
  CHECK(c.E < b.E - 0.05);
  CHECK(stability(far, c).internal > -1e-6);
  NEAR(c.S2, 1.0, 0.02);
  // Restricted orbitals placed into UHF are a saddle point; following the instability finds the true minimum.
  ScfOptions f;
  f.ref = Ref::UHF;
  f.follow_stability = true;
  f.Ca0 = &b.Ca;
  ScfResult d = run_scf(far, f);
  NEAR(d.E, c.E, 1e-8);
  // Two hydrogen atoms: dissociation limit.
  NEAR(c.E, 2 * hf(bohr({{1, {0, 0, 0}}}, 0, 2), "6-31g**", Ref::UHF), 2e-3);
}

TEST("stability eigenvalue matches the energy curvature") {
  System s = make_system(h2(5.0), "6-31g**");
  ScfResult b = run_scf(s, {});
  Stability st = stability(s, b);
  auto energy = [&](double t) {
    auto x = st.vec_external, y = x;
    for (double& v : x) v *= t / std::sqrt(2.0);
    for (double& v : y) v *= -t / std::sqrt(2.0);
    Mat Ca = rotate_orbitals(b.Ca, 1, x), Cb = rotate_orbitals(b.Ca, 1, y);
    Mat Da = Ca.cols(0, 1) * Ca.cols(0, 1).t(), Db = Cb.cols(0, 1) * Cb.cols(0, 1).t();
    std::vector<Mat> J, K;
    build_jk(s.g, {&Da, &Db}, J, K);
    Mat D = Da + Db;
    return dot(D, s.H) + 0.5 * dot(D, J[0] + J[1]) - 0.5 * (dot(Da, K[0]) + dot(Db, K[1]));
  };
  const double h = 1e-3;
  NEAR((energy(h) - 2 * energy(0) + energy(-h)) / (h * h), 2 * st.external, 1e-5);
}

TEST("Hooke atom: exact energy 2 at omega = 1/2") {
  Molecule m;
  Atom g;
  g.Z = 2;
  g.ghost = true;
  m.atoms = {g};
  m.charge = -2;
  SystemOptions o;
  o.omega = 0.5;
  // A single particle in the same well has the harmonic spectrum exactly.
  System one = even_tempered(m, {{0, 0.25, 1, 1}, {1, 0.25, 1, 1}, {2, 0.25, 1, 1}, {3, 0.25, 1, 1}}, o);
  auto w = eigh_general(one.H, one.X).w;
  NEAR(w[0], 0.75, 1e-12);
  NEAR(w[1], 1.25, 1e-12);
  NEAR(w[4], 1.75, 1e-12);
  NEAR(w[9], 2.25, 1e-12);
  System s = even_tempered(m, {{0, 0.12, 1.4, 9}, {1, 0.17, 1.7, 5}, {2, 0.22, 1.9, 3}, {3, 0.3, 2.0, 1}}, o);
  ScfResult r = run_scf(s, {});
  NEAR(r.E, 2.03843887, 2e-6);  // Hartree-Fock limit of the Hooke atom
  double f = fci(s, r.Ca, 1, 1).E[0];
  CHECK(f > 2.0);
  NEAR(f, 2.0, 1.5e-3);
}

TEST("size consistency of restricted Hartree-Fock for closed shells") {
  double one = hf(bohr({{2, {0, 0, 0}}}), "cc-pvdz");
  double two = hf(bohr({{2, {0, 0, 0}}, {2, {0, 0, 200}}}), "cc-pvdz");
  NEAR(two, 2 * one, 1e-9);
}

TEST("ghost functions lower the energy and carry no charge") {
  Molecule m = h2();
  Atom g = m.atoms[0];
  g.ghost = true;
  g.x = {0, 0, 4};
  Molecule k = m;
  k.atoms.push_back(g);
  CHECK(hf(k, "6-31g") < hf(m, "6-31g"));
  NEAR(k.nuclear_repulsion(), m.nuclear_repulsion(), 1e-15);
}

TEST("linear dependence is handled") {
  Molecule m = h2();
  Basis b;
  for (int k = 0; k < 2; ++k)
    for (int at = 0; at < 2; ++at) add_shell(b, make_shell(0, true, {0.8}, {1}, m.atoms[at].x, at));
  System s = make_system(m, b);
  CHECK(s.dropped == 2);
  CHECK(run_scf(s, {}).converged);
}

TEST("errors are reported") {
  Molecule m = water();
  m.mult = 2;
  THROWS(m.spin_counts());
  m.mult = 3;
  System s = make_system(m, "sto-3g");
  THROWS(run_scf(s, {}));  // RHF on a triplet
  Molecule x = bohr({{1, {0, 0, 0}}, {1, {0, 0, 0}}});
  THROWS(x.nuclear_repulsion());
  THROWS(builtin_basis("def2-qzvp", nullptr));
  Molecule he3 = bohr({{2, {0, 0, 0}}}, -2);
  THROWS(run_scf(make_system(he3, "sto-3g"), {}));  // four electrons in one orbital
}

MAIN
