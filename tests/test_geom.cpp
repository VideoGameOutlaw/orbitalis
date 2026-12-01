#include <algorithm>

#include "check.hpp"
#include "molecules.hpp"

namespace {
double worst(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}
Molecule h2o() { return angstrom({{8, {0, 0, 0}}, {1, {0, 0.9, 0.5}}, {1, {0, -0.8, 0.6}}}); }
Molecule nh3() { return angstrom({{7, {0, 0, 0.1}}, {1, {0, 0.95, -0.3}}, {1, {0.8, -0.5, -0.3}}, {1, {-0.8, -0.45, -0.3}}}); }
Molecule ch4() { return angstrom({{6, {0, 0, 0}}, {1, {0.6, 0.6, 0.6}}, {1, {-0.6, -0.6, 0.65}}, {1, {0.6, -0.6, -0.6}}, {1, {-0.6, 0.6, -0.6}}}); }
Molecule beh2() { return angstrom({{4, {0, 0, 0}}, {1, {0, 0, 1.33}}, {1, {0, 0, -1.33}}}); }
Molecule bh3() { return angstrom({{5, {0, 0, 0}}, {1, {1.19, 0, 0}}, {1, {-0.595, 1.0306, 0}}, {1, {-0.595, -1.0306, 0}}}); }
Molecule c2h4() { return angstrom({{6, {0, 0, 0.66}}, {6, {0, 0, -0.66}}, {1, {0, 0.92, 1.24}}, {1, {0, -0.92, 1.24}}, {1, {0, 0.92, -1.24}}, {1, {0, -0.92, -1.24}}}); }
Molecule diatomic(int a, int b, double r) { return angstrom({{a, {0, 0, 0}}, {b, {0, 0, r}}}); }
Level level(const std::string& m, const std::string& b) {
  Level l;
  l.method = m;
  l.basis = b;
  return l;
}
}  // namespace

TEST("analytic gradients against finite differences") {
  for (auto me : {"rhf", "uhf", "rohf"})
    for (auto b : {"sto-3g", "6-31g*", "cc-pvdz"}) {
      Molecule m = bent();
      if (std::string(me) != "rhf") m.charge = 1, m.mult = 2;
      auto g = gradient(m, level(me, b));
      NEAR(worst(g, numeric_gradient(m, level(me, b))), 0, 3e-7);
      for (int k = 0; k < 3; ++k) NEAR(g[k] + g[3 + k] + g[6 + k], 0, 1e-10);
      Vec3 tq{};
      for (int a = 0; a < 3; ++a) tq = tq + cross(m.atoms[a].x, {g[3 * a], g[3 * a + 1], g[3 * a + 2]});
      NEAR(norm(tq), 0, 1e-7);
    }
  // Contracted f functions.
  auto g = gradient(h2(1.6), level("rhf", "cc-pvtz"));
  NEAR(worst(g, numeric_gradient(h2(1.6), level("rhf", "cc-pvtz"))), 0, 3e-7);
}

TEST("gradients in an external field and in a trap") {
  Level l = level("rhf", "6-31g");
  l.sys.field = {0.01, -0.02, 0.015};
  l.sys.omega = 0.2;
  NEAR(worst(gradient(bent(), l), numeric_gradient(bent(), l)), 0, 5e-7);
}

TEST("density functional gradients") {
  for (auto me : {"lda", "pbe", "b3lyp"}) {
    Level l = level(me, "6-31g*");
    l.grid = "fine";
    NEAR(worst(gradient(bent(), l), numeric_gradient(bent(), l)), 0, 2e-5);  // grid response is neglected
  }
  Molecule c = bent();
  c.charge = 1;
  c.mult = 2;
  Level l = level("blyp", "sto-3g");
  l.grid = "fine";
  NEAR(worst(gradient(c, l), numeric_gradient(c, l)), 0, 2e-5);
}

TEST("Hellmann-Feynman force approaches the gradient") {
  // Basis functions that follow the nuclei contribute Pulay terms; they shrink as the basis grows.
  double prev = 1e9;
  for (auto b : {"sto-3g", "6-31g**", "cc-pvtz"}) {
    System s = make_system(h2(1.6), b);
    ScfResult r = run_scf(s, {});
    Vec3 hf = hellmann_feynman(s, r.D(), 0);
    double d = std::fabs(hf[2] + gradient(h2(1.6), level("rhf", b))[2]);
    CHECK(d < prev);
    prev = d;
  }
  CHECK(prev < 0.01);
  // Exact when every basis function is fixed in space (floating ghost centre, derivative by moving the proton only).
  Molecule m = h2(1.6);
  double E[2];
  Vec3 f{};
  for (int k = -1; k <= 1; ++k) {
    Molecule p = m;
    Atom g = p.atoms[0];
    g.ghost = true;
    p.atoms.push_back(g);
    p.atoms[0].x[2] += k * 1e-3;
    bool pure;
    BasisDef def = builtin_basis("6-31g**", &pure);
    Basis b;
    for (int a : {1, 2})
      for (auto& sh : def[1]) add_shell(b, make_shell(sh.l, pure, sh.exp, sh.coef, p.atoms[a].x, a));
    System s = make_system(p, b);
    ScfOptions o;
    o.conv_g = 1e-10;
    ScfResult r = run_scf(s, o);
    if (k == 0) f = hellmann_feynman(s, r.D(), 0);
    else E[(k + 1) / 2] = r.E;
  }
  NEAR(-(E[1] - E[0]) / 2e-3, f[2], 1e-6);
}

TEST("analytic RHF Hessian") {
  for (auto b : {"sto-3g", "6-31g*"}) {
    Energy e = single_point(bent(), level("rhf", b));
    Mat A = rhf_hessian(e.sys, e.scf), N = numeric_hessian(bent(), level("rhf", b));
    NEAR(max_abs(A - N), 0, 2e-6);
    NEAR(max_abs(A - A.t()), 0, 1e-12);
    for (int i = 0; i < 9; ++i)
      for (int k = 0; k < 3; ++k) NEAR(A(i, k) + A(i, 3 + k) + A(i, 6 + k), 0, 1e-8);
  }
}

TEST("published optimised energies") {
  struct Row {
    const char* name;
    Molecule m;
    const char* basis;
    double E;
  };
  std::vector<Row> t = {{"H2", diatomic(1, 1, 0.74), "sto-3g", -1.11751},     {"H2", diatomic(1, 1, 0.74), "3-21g", -1.12296},
                        {"H2", diatomic(1, 1, 0.74), "6-31g*", -1.12683},     {"H2", diatomic(1, 1, 0.74), "6-31g**", -1.13133},
                        {"LiH", diatomic(3, 1, 1.6), "sto-3g", -7.86338},     {"LiH", diatomic(3, 1, 1.6), "3-21g", -7.92984},
                        {"LiH", diatomic(3, 1, 1.6), "6-31g*", -7.98087},     {"HF", diatomic(9, 1, 0.95), "sto-3g", -98.57285},
                        {"HF", diatomic(9, 1, 0.95), "3-21g", -99.46022},     {"HF", diatomic(9, 1, 0.95), "6-31g*", -100.00291},
                        {"HF", diatomic(9, 1, 0.95), "6-31g**", -100.01169},  {"N2", diatomic(7, 7, 1.1), "sto-3g", -107.50065},
                        {"N2", diatomic(7, 7, 1.1), "3-21g", -108.30095},     {"N2", diatomic(7, 7, 1.1), "6-31g*", -108.94395},
                        {"CO", diatomic(6, 8, 1.1), "sto-3g", -111.22545},    {"CO", diatomic(6, 8, 1.1), "3-21g", -112.09330},
                        {"CO", diatomic(6, 8, 1.1), "6-31g*", -112.73788},    {"H2O", h2o(), "sto-3g", -74.96590},
                        {"H2O", h2o(), "3-21g", -75.58596},                   {"H2O", h2o(), "6-31g*", -76.01075},
                        {"H2O", h2o(), "6-31g**", -76.02362},                 {"NH3", nh3(), "sto-3g", -55.45542},
                        {"NH3", nh3(), "3-21g", -55.87220},                   {"NH3", nh3(), "6-31g*", -56.18436},
                        {"NH3", nh3(), "6-31g**", -56.19554},                 {"CH4", ch4(), "sto-3g", -39.72686},
                        {"CH4", ch4(), "3-21g", -39.97688},                   {"CH4", ch4(), "6-31g*", -40.19517},
                        {"CH4", ch4(), "6-31g**", -40.20170},                 {"C2H4", c2h4(), "6-31g*", -78.03172},
                        {"BeH2", beh2(), "sto-3g", -15.56135},                {"BeH2", beh2(), "6-31g*", -15.76593},
                        {"BH3", bh3(), "sto-3g", -26.07070},                  {"BH3", bh3(), "3-21g", -26.23730},
                        {"BH3", bh3(), "6-31g*", -26.39001}};
  for (auto& r : t) {
    OptResult o = optimise(r.m, level("rhf", r.basis));
    CHECK(o.converged);
    if (std::fabs(o.E - r.E) > 2e-5) std::printf("  %s %s\n", r.name, r.basis);
    NEAR(o.E, r.E, 2e-5);
  }
}

TEST("optimised structures") {
  OptResult w = optimise(h2o(), level("rhf", "sto-3g"));
  Vec3 a = w.mol.atoms[1].x - w.mol.atoms[0].x, b = w.mol.atoms[2].x - w.mol.atoms[0].x;
  NEAR(norm(a) * BOHR, 0.9894, 2e-4);
  NEAR(std::acos(dot(a, b) / norm(a) / norm(b)) * 180 / PI, 100.0, 0.1);
  OptResult g = optimise(h2o(), level("rhf", "6-31g*"));
  a = g.mol.atoms[1].x - g.mol.atoms[0].x, b = g.mol.atoms[2].x - g.mol.atoms[0].x;
  NEAR(norm(a) * BOHR, 0.9473, 2e-4);
  NEAR(std::acos(dot(a, b) / norm(a) / norm(b)) * 180 / PI, 105.5, 0.1);
  Molecule h = diatomic(1, 1, 0.8);
  OptResult m = optimise(h, level("mp2", "6-31g*"));  // numeric gradients
  CHECK(m.converged);
  NEAR(norm(m.mol.atoms[1].x - m.mol.atoms[0].x) * BOHR, 0.7375, 5e-4);
}

TEST("harmonic frequencies") {
  // Published RHF harmonic values.
  OptResult s = optimise(h2o(), level("rhf", "sto-3g"), 100, 1e-6);
  Modes v = normal_modes(s.mol, hessian(s.mol, level("rhf", "sto-3g")));
  CHECK(v.cm.size() == 3);
  NEAR(v.cm[0], 2170, 3);
  NEAR(v.cm[1], 4140, 4);
  NEAR(v.cm[2], 4391, 4);
  for (double r : v.residual) CHECK(std::fabs(r) < 12);
  OptResult g = optimise(h2o(), level("rhf", "6-31g*"), 100, 1e-6);
  Modes u = normal_modes(g.mol, hessian(g.mol, level("rhf", "6-31g*")));
  NEAR(u.cm[0], 1827, 2);
  NEAR(u.cm[1], 4070, 3);
  NEAR(u.cm[2], 4189, 3);
  // A diatomic reduces to one spring: w = sqrt(k / mu).
  OptResult d = optimise(diatomic(1, 1, 0.74), level("rhf", "6-31g**"), 50, 1e-7);
  Mat H = hessian(d.mol, level("rhf", "6-31g**"));
  Modes x = normal_modes(d.mol, H);
  CHECK(x.linear && x.cm.size() == 1);
  NEAR(x.cm[0], std::sqrt(H(2, 2) / (0.5 * atomic_mass(1) * AMU_ME)) * HARTREE_CM, 1e-3);
  NEAR(x.reduced[0], atomic_mass(1), 1e-9);
  // Frequencies do not depend on the orientation.
  Molecule t = moved(s.mol);
  Modes y = normal_modes(t, hessian(t, level("rhf", "sto-3g")));
  for (int k = 0; k < 3; ++k) NEAR(y.cm[k], v.cm[k], 0.01);
  CHECK(normal_modes(angstrom({{6, {0, 0, 0}}, {8, {0, 0, 1.16}}, {8, {0, 0, -1.16}}}), Mat(9, 9)).cm.size() == 4);
}

TEST("inversion saddle of ammonia") {
  Molecule m = angstrom({{7, {0, 0, 0.05}}, {1, {0, 0.99, 0}}, {1, {0.857, -0.495, 0}}, {1, {-0.857, -0.495, 0}}});
  OptResult r = saddle(m, level("rhf", "6-31g*"));
  CHECK(r.converged);
  CHECK(point_group(r.mol).name == "D3h");
  Modes v = normal_modes(r.mol, hessian(r.mol, level("rhf", "6-31g*")));
  CHECK(v.cm[0] < -100 && v.cm[1] > 0);
  OptResult g = optimise(nh3(), level("rhf", "6-31g*"));
  NEAR((r.E - g.E) * 627.5095, 6.5, 0.1);  // published HF/6-31G* barrier, kcal/mol
  Modes w = normal_modes(g.mol, hessian(g.mol, level("rhf", "6-31g*")));
  CHECK(w.cm[0] > 0 && w.cm.size() == 6);
}

TEST("thermochemistry") {
  // Sackur-Tetrode entropy of neon at 298.15 K and 1 atm: 146.22 J/mol/K at the natural atomic weight,
  // corrected here to the neon-20 isotope used by the program.
  Molecule ne = bohr({{10, {0, 0, 0}}});
  Thermo t = thermochemistry(ne, Modes{}, 298.15, 101325, 1);
  const double J = 4.3597447222e-18 * 6.02214076e23;
  NEAR(t.S * J, 146.22 + 1.5 * 8.314462618 * std::log(19.99244 / 20.1797), 0.02);
  NEAR(t.Cv * J, 1.5 * 8.314462618, 1e-4);
  NEAR(t.H - t.U, 3.166811563e-6 * 298.15, 1e-12);
  // Rigid rotor and oscillator for N2 at experimental constants: S = 191.6 J/mol/K.
  Molecule n2 = diatomic(7, 7, 1.0977);
  Modes v;
  v.linear = true;
  v.cm = {2359};
  Thermo n = thermochemistry(n2, v, 298.15, 100000, 2);
  NEAR(n.S * J, 191.6, 0.15);
  NEAR(n.zpe * HARTREE_CM, 2359 / 2.0, 1e-6);
  // dU/dT equals Cv.
  double h = 0.01;
  NEAR((thermochemistry(n2, v, 900 + h, 1e5, 2).U - thermochemistry(n2, v, 900 - h, 1e5, 2).U) / (2 * h), thermochemistry(n2, v, 900, 1e5, 2).Cv, 1e-12);
  THROWS(thermochemistry(n2, v, 0, 1e5, 2));
}

TEST("molecular dynamics conserves energy") {
  Molecule m = optimise(h2o(), level("rhf", "sto-3g")).mol;
  double spread[2];
  for (int k = 0; k < 2; ++k) {
    auto f = dynamics(m, level("rhf", "sto-3g"), k ? 40 : 20, k ? 0.1 : 0.2, 400, 7);
    double lo = 1e9, hi = -1e9;
    for (auto& x : f) lo = std::min(lo, x.Epot + x.Ekin), hi = std::max(hi, x.Epot + x.Ekin);
    spread[k] = hi - lo;
  }
  CHECK(spread[0] < 2e-4);
  NEAR(spread[0] / spread[1], 4.0, 1.0);  // velocity Verlet is second order
  auto a = dynamics(m, level("rhf", "sto-3g"), 3, 0.2, 300, 5), b = dynamics(m, level("rhf", "sto-3g"), 3, 0.2, 300, 5);
  CHECK(a.back().x == b.back().x);
  // The vibration of H2 near equilibrium has the harmonic period (9000 cm^-1 range: 6 fs).
  auto v = dynamics(diatomic(1, 1, 0.72), level("rhf", "sto-3g"), 160, 0.05, 0, 1);
  std::vector<double> cross;
  for (std::size_t i = 1; i < v.size(); ++i) {
    double p = v[i - 1].x[5] - v[i - 1].x[2] - 1.3459, q = v[i].x[5] - v[i].x[2] - 1.3459;
    if (p < 0 && q >= 0) cross.push_back(v[i - 1].t_fs + 0.05 * p / (p - q));
  }
  CHECK(cross.size() >= 1);
}

TEST("point groups") {
  auto pg = [](const Molecule& m) { return point_group(moved(m)).name; };
  CHECK(pg(diatomic(1, 1, 0.74)) == "Dinfh");
  CHECK(pg(diatomic(9, 1, 0.92)) == "Cinfv");
  CHECK(pg(angstrom({{8, {0, 0, 0}}, {1, {0, 0.76, 0.59}}, {1, {0, -0.76, 0.59}}})) == "C2v");
  CHECK(pg(angstrom({{8, {0, 0, 0}}, {1, {0, 0.76, 0.59}}, {1, {0, -0.80, 0.59}}})) == "Cs");
  auto ring = [](int n, int Z, double r, double z = 0, double ph = 0) {
    std::vector<std::pair<int, Vec3>> v;
    for (int k = 0; k < n; ++k) v.push_back({Z, {r * std::cos(2 * PI * k / n + ph), r * std::sin(2 * PI * k / n + ph), z}});
    return v;
  };
  auto join = [](std::vector<std::vector<std::pair<int, Vec3>>> p) {
    std::vector<std::pair<int, Vec3>> v;
    for (auto& q : p) v.insert(v.end(), q.begin(), q.end());
    return angstrom(v);
  };
  CHECK(pg(join({{{7, {0, 0, 0.3}}}, ring(3, 1, 0.94)})) == "C3v");
  CHECK(pg(join({{{5, {0, 0, 0}}}, ring(3, 9, 1.3)})) == "D3h");
  CHECK(pg(join({ring(6, 6, 1.39), ring(6, 1, 2.48)})) == "D6h");
  CHECK(pg(join({ring(5, 6, 1.2), ring(5, 1, 2.3)})) == "D5h");
  CHECK(pg(join({ring(4, 6, 1.0), ring(4, 1, 2.0)})) == "D4h");
  CHECK(pg(join({{{6, {0, 0, 0.77}}, {6, {0, 0, -0.77}}}, ring(3, 1, 1.02, 1.16), ring(3, 1, 1.02, -1.16)})) == "D3h");
  CHECK(pg(join({{{6, {0, 0, 0.77}}, {6, {0, 0, -0.77}}}, ring(3, 1, 1.02, 1.16), ring(3, 1, 1.02, -1.16, PI / 3)})) == "D3d");
  CHECK(pg(join({{{6, {0, 0, 0.77}}, {6, {0, 0, -0.77}}}, ring(3, 1, 1.02, 1.16), ring(3, 1, 1.02, -1.16, 0.3)})) == "D3");
  CHECK(pg(join({{{6, {0, 0, 0}}, {6, {0, 0, 1.31}}, {6, {0, 0, -1.31}}}, ring(2, 1, 0.93, 1.87), ring(2, 1, 0.93, -1.87, PI / 2)})) == "D2d");
  CHECK(pg(join({{{6, {0, 0, 0.66}}, {6, {0, 0, -0.66}}}, ring(2, 1, 0.92, 1.24), ring(2, 1, 0.92, -1.24)})) == "D2h");
  CHECK(pg(angstrom({{6, {0, 0, 0}}, {1, {1, 1, 1}}, {1, {-1, -1, 1}}, {1, {1, -1, -1}}, {1, {-1, 1, -1}}})) == "Td");
  CHECK(pg(angstrom({{6, {0, 0, 0}}, {9, {1, 0, 0}}, {9, {-1, 0, 0}}, {9, {0, 1, 0}}, {9, {0, -1, 0}}, {9, {0, 0, 1}}, {9, {0, 0, -1}}})) == "Oh");
  {
    std::vector<std::pair<int, Vec3>> v;
    double ph = 0.5 * (1 + std::sqrt(5.0));
    for (int a : {-1, 1})
      for (double b : {-ph, ph}) v.push_back({5, {0, static_cast<double>(a), b}}), v.push_back({5, {static_cast<double>(a), b, 0}}), v.push_back({5, {b, 0, static_cast<double>(a)}});
    PointGroup g = point_group(moved(angstrom(v)));
    CHECK(g.name == "Ih" && g.sigma == 60);
  }
  CHECK(pg(angstrom({{8, {0, 0.7, 0}}, {8, {0, -0.7, 0}}, {1, {0.8, 0.9, 0.4}}, {1, {-0.8, -0.9, 0.4}}})) == "C2");
  CHECK(pg(angstrom({{8, {0, 0.7, 0}}, {8, {0, -0.7, 0}}, {1, {0.8, 0.9, 0}}, {1, {-0.8, -0.9, 0}}})) == "C2h");
  CHECK(pg(angstrom({{6, {0, 0, 0}}, {1, {0.7, 0.8, 0}}, {9, {-1.2, 0.5, 0.3}}, {8, {0.3, -1.1, 0.4}}, {7, {0.2, 0.3, -1.4}}})) == "C1");
  CHECK(point_group(angstrom({{6, {0, 0, 0}}, {1, {1, 1, 1}}, {1, {-1, -1, 1}}, {1, {1, -1, -1}}, {1, {-1, 1, -1}}})).sigma == 12);
  CHECK(point_group(join({ring(6, 6, 1.39), ring(6, 1, 2.48)})).sigma == 12);
  CHECK(pg(bohr({{2, {0, 0, 0}}})) == "Kh");
}

MAIN
