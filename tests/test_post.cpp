#include <array>
#include <bit>
#include <sstream>
#include "check.hpp"
#include "fci.hpp"
#include "molecules.hpp"
#include "orbitalis/io.hpp"
#include "response.hpp"

namespace {
struct Ref_ {
  System s;
  ScfResult r;
};
Ref_ scf(const Molecule& m, const std::string& b, Ref ref = Ref::RHF) {
  Ref_ x;
  x.s = make_system(m, b);
  ScfOptions o;
  o.ref = ref;
  o.conv_g = 1e-9;
  x.r = run_scf(x.s, o);
  CHECK(x.r.converged);
  return x;
}
Mat dense(const CiSpace& c) {
  int n = static_cast<int>(c.dim());
  Mat H(n, n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) H(i, j) = c.element(i, j);
  return H;
}
}  // namespace

TEST("water STO-3G reference correlation energies") {
  auto x = scf(water(), "sto-3g");
  auto so = spin_orbitals(x.s, x.r);
  MpResult m = mp(so, true);
  CcResult c = ccsd(so);
  NEAR(m.e2, -0.049149636120, 2e-8);
  NEAR(c.e_ccsd, -0.070680088376, 3e-8);
  NEAR(c.e_t, -0.000099877272, 1e-9);
  NEAR(m.e2_same + m.e2_opposite, m.e2, 1e-14);
  double f = fci(x.s, x.r.Ca, 5, 5).E[0] - x.r.E;
  CHECK(f < c.e_ccsd + c.e_t);
  NEAR(c.e_ccsd + c.e_t, f, 1.5e-4);
}

TEST("methane STO-3G: MP2 reference, coupled cluster near FCI") {
  Molecule m = bohr({{6, {0, 0, 0}}, {1, {1.183771681898, -1.183771681898, -1.183771681898}}, {1, {1.183771681898, 1.183771681898, 1.183771681898}},
                     {1, {-1.183771681898, 1.183771681898, -1.183771681898}}, {1, {-1.183771681898, -1.183771681898, 1.183771681898}}});
  auto x = scf(m, "sto-3g");
  NEAR(x.r.E, -39.726850324347, 1e-7);
  auto so = spin_orbitals(x.s, x.r);
  NEAR(mp(so, false).e2, -0.056046676165, 2e-8);
  CcResult c = ccsd(so);
  FciOptions o;
  double f = fci(x.s, x.r.Ca, 5, 5, o).E[0] - x.r.E;
  CHECK(f < c.e_ccsd && c.e_t < 0);
  NEAR(c.e_ccsd + c.e_t, f, 1e-4);
}

TEST("sigma vector against Slater-Condon elements") {
  Rng r(4);
  for (auto [norb, na, nb] : std::vector<std::array<int, 3>>{{4, 2, 2}, {5, 3, 1}, {5, 2, 3}, {4, 1, 0}, {3, 3, 2}}) {
    std::size_t n = norb;
    std::vector<double> h(n * n), g(n * n * n * n);
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t q = 0; q <= p; ++q) h[p * n + q] = h[q * n + p] = r.u(-1, 1);
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t q = 0; q <= p; ++q)
        for (std::size_t s = 0; s <= p; ++s)
          for (std::size_t t = 0; t <= s; ++t) {
            double v = r.u(-1, 1);
            for (auto [a, b] : {std::pair{p, q}, std::pair{q, p}})
              for (auto [c, d] : {std::pair{s, t}, std::pair{t, s}}) g[((a * n + b) * n + c) * n + d] = g[((c * n + d) * n + a) * n + b] = v;
          }
    CiSpace ci(norb, na, nb, h, g);
    Mat H = dense(ci);
    NEAR(max_abs(H - H.t()), 0, 1e-13);
    std::vector<double> c(ci.dim()), d = ci.diagonal();
    for (double& x : c) x = r.u(-1, 1);
    auto s = ci.sigma(c);
    for (std::size_t i = 0; i < c.size(); ++i) {
      double v = 0;
      for (std::size_t j = 0; j < c.size(); ++j) v += H(static_cast<int>(i), static_cast<int>(j)) * c[j];
      NEAR(s[i], v, 1e-12);
      NEAR(d[i], H(static_cast<int>(i), static_cast<int>(i)), 1e-13);
    }
  }
}

TEST("FCI: Davidson equals dense diagonalisation, with spin and roots") {
  auto x = scf(bohr({{3, {0, 0, 0}}, {1, {0, 0, 3.0}}}), "sto-3g");
  FciOptions o;
  o.roots = 6;
  FciResult f = fci(x.s, x.r.Ca, 2, 2, o);
  double ecore;
  Mat C;
  CiSpace ci = ci_space(x.s, x.r.Ca, 2, 2, o, ecore, C);
  Eig e = eigh(dense(ci));
  for (int k = 0; k < 6; ++k) {
    NEAR(f.E[k], e.w[k] + ecore, 1e-9);
    double s = 0.5 * (-1 + std::sqrt(1 + 4 * f.S2[k]));
    NEAR(s, std::round(s), 1e-3);  // whole spin, also for roots separated only weakly
  }
  double tr = 0;
  for (double n : f.natural_occ) {
    tr += n;
    CHECK(n > -1e-10 && n < 2 + 1e-10);
  }
  NEAR(tr, 4.0, 1e-9);
  // High-spin component of a triplet is degenerate with Ms = 0.
  Molecule t = h2(2.5);
  auto y = scf(t, "6-31g");
  FciOptions o2;
  o2.roots = 4;
  FciResult a = fci(y.s, y.r.Ca, 1, 1, o2), b = fci(y.s, y.r.Ca, 2, 0);
  double trip = 0;
  for (int k = 3; k >= 0; --k)
    if (std::fabs(a.S2[k] - 2) < 1e-6) trip = a.E[k];
  NEAR(trip, b.E[0], 1e-9);
}

TEST("FCI does not depend on the orbitals") {
  auto x = scf(bent(), "sto-3g");
  double a = fci(x.s, x.r.Ca, 5, 5).E[0];
  Rng r(9);
  Mat A(7, 7);
  for (int i = 0; i < 7; ++i)
    for (int j = 0; j < i; ++j) A(i, j) = r.u(-1, 1), A(j, i) = -A(i, j);
  Mat U = solve(Mat::identity(7) + 0.5 * A, Mat::identity(7) - 0.5 * A);  // Cayley transform
  double b = fci(x.s, x.r.Ca * U, 5, 5).E[0];
  NEAR(a, b, 1e-8);
  CHECK(a < x.r.E);
}

TEST("perturbation theory against a determinant-space expansion") {
  // Rayleigh-Schroedinger theory with H0 = sum of orbital energies, evaluated over every determinant.
  for (auto m : {h2(1.6), bohr({{3, {0, 0, 0}}, {1, {0, 0, 3.0}}})}) {
    auto x = scf(m, m.atoms[0].Z == 1 ? "6-31g" : "sto-3g");
    double ecore;
    Mat C;
    int no = x.r.na;
    CiSpace ci = ci_space(x.s, x.r.Ca, no, no, {}, ecore, C);
    Mat H = dense(ci);
    int n = H.r;
    std::vector<double> e0(n, 0.0);
    for (int i = 0; i < n; ++i)
      for (int p = 0; p < ci.norb; ++p) e0[i] += x.r.ea[p] * (((ci.sa[i / ci.sb.size()] >> p) & 1) + ((ci.sb[i % ci.sb.size()] >> p) & 1));
    double e1 = H(0, 0) - e0[0], e2 = 0, e3 = 0;
    std::vector<double> c(n, 0.0);
    for (int i = 1; i < n; ++i) c[i] = H(i, 0) / (e0[0] - e0[i]), e2 += c[i] * H(i, 0);
    for (int i = 1; i < n; ++i)
      for (int j = 1; j < n; ++j) e3 += c[i] * (H(i, j) - (i == j ? e0[i] + e1 : 0)) * c[j];
    MpResult r = mp(spin_orbitals(x.s, x.r), true);
    NEAR(r.e2, e2, 1e-10);
    NEAR(r.e3, e3, 1e-10);
  }
}

TEST("CCSD is exact for two electrons") {
  for (auto m : {h2(1.4), h2(3.5), bohr({{2, {0, 0, 0}}}), bohr({{2, {0, 0, 0}}, {1, {0, 0, 1.46}}}, 1)})
    for (auto b : {"6-31g**", "cc-pvdz"}) {
      auto x = scf(m, b);
      CcOptions o;
      o.conv = 1e-11;
      NEAR(x.r.E + ccsd(spin_orbitals(x.s, x.r), o).e_ccsd, fci(x.s, x.r.Ca, 1, 1).E[0], 2e-8);
    }
}

TEST("size consistency: MP2, CCSD(T) and FCI of separated atoms") {
  auto one = scf(bohr({{4, {0, 0, 0}}}), "sto-3g"), two = scf(bohr({{4, {0, 0, 0}}, {4, {0, 0, 300}}}), "sto-3g");
  auto a = spin_orbitals(one.s, one.r), b = spin_orbitals(two.s, two.r);
  NEAR(mp(b, true).e2, 2 * mp(a, true).e2, 1e-9);
  NEAR(mp(b, true).e3, 2 * mp(a, true).e3, 1e-9);
  CcResult ca = ccsd(a), cb = ccsd(b);
  NEAR(cb.e_ccsd, 2 * ca.e_ccsd, 1e-8);
  NEAR(cb.e_t, 2 * ca.e_t, 1e-9);
  NEAR(fci(two.s, two.r.Ca, 4, 4).E[0], 2 * fci(one.s, one.r.Ca, 2, 2).E[0], 1e-8);
}

TEST("CCSD is invariant to rotations within occupied and virtual spaces") {
  auto x = scf(bent(), "sto-3g");
  double a = ccsd(spin_orbitals(x.s, x.r)).e_ccsd;
  ScfResult y = x.r;
  auto rot = [&](int i, int j, double t) {
    for (int m = 0; m < y.Ca.r; ++m) {
      double p = y.Ca(m, i), q = y.Ca(m, j);
      y.Ca(m, i) = std::cos(t) * p + std::sin(t) * q;
      y.Ca(m, j) = -std::sin(t) * p + std::cos(t) * q;
    }
  };
  rot(1, 2, 0.5);
  rot(2, 4, -0.3);
  rot(5, 6, 0.8);
  y.Cb = y.Ca;
  CcOptions o;
  o.triples = false;
  NEAR(ccsd(spin_orbitals(x.s, y), o).e_ccsd, a, 1e-7);
}

TEST("open shell coupled cluster against FCI") {
  // Lithium: a three-electron system. The triples make CCSD(T) close; spin contamination is tiny.
  auto x = scf(bohr({{3, {0, 0, 0}}}, 0, 2), "6-31g", Ref::UHF);
  double f = fci(x.s, x.r.Ca, 2, 1).E[0], c = x.r.E + ccsd(spin_orbitals(x.s, x.r)).e_ccsd;
  NEAR(c, f, 2e-6);
  auto oh = scf(bohr({{8, {0, 0, 0}}, {1, {0, 0, 1.83}}}, 0, 2), "sto-3g", Ref::UHF);
  CcResult cc = ccsd(spin_orbitals(oh.s, oh.r));
  double fo = fci(oh.s, oh.r.Ca, 5, 4).E[0];
  NEAR(oh.r.E + cc.e_ccsd + cc.e_t, fo, 2e-4);
  // Frozen core agrees with an FCI over the same active space.
  auto h = scf(bohr({{3, {0, 0, 0}}, {1, {0, 0, 3.0}}}), "6-31g");
  FciOptions o;
  o.frozen = 1;
  NEAR(h.r.E + ccsd(spin_orbitals(h.s, h.r, 1)).e_ccsd, fci(h.s, h.r.Ca, 2, 2, o).E[0], 1e-7);
}

TEST("CIS roots: reference values and a determinant-space check") {
  auto x = scf(water(), "sto-3g");
  auto ex = excited(x.s, x.r, Response::CIS, 10, true);
  NEAR(ex[0].w, 0.2872554996, 3e-8);
  NEAR(ex[1].w, 0.3444249963, 3e-8);
  NEAR(ex[2].w, 0.3564617587, 3e-8);
  auto rpa = excited(x.s, x.r, Response::TDHF, 10, true);
  NEAR(rpa[0].w, 0.2851637170, 3e-8);
  NEAR(rpa[1].w, 0.2997434467, 3e-8);
  for (int k = 0; k < 3; ++k) CHECK(rpa[k].w <= ex[k].w + 1e-12);
  // The Hamiltonian over all singly excited determinants has the same spectrum.
  double ecore;
  Mat C;
  CiSpace ci = ci_space(x.s, x.r.Ca, 5, 5, {}, ecore, C);
  std::vector<std::size_t> sg;
  for (std::size_t i = 1; i < ci.dim(); ++i) {
    int d = std::popcount(ci.sa[i / ci.sb.size()] ^ ci.sa[0]) + std::popcount(ci.sb[i % ci.sb.size()] ^ ci.sb[0]);
    if (d == 2) sg.push_back(i);
  }
  Mat H(static_cast<int>(sg.size()), static_cast<int>(sg.size()));
  for (std::size_t i = 0; i < sg.size(); ++i)
    for (std::size_t j = 0; j < sg.size(); ++j) H(static_cast<int>(i), static_cast<int>(j)) = ci.element(sg[i], sg[j]) - (i == j ? ci.element(0, 0) : 0);
  Eig e = eigh(H);
  auto all = excited(x.s, x.r, Response::CIS, -1, true);
  CHECK(all.size() == e.w.size());
  for (std::size_t k = 0; k < all.size(); ++k) NEAR(all[k].w, e.w[k], 1e-9);
  // The spin-orbital (UHF) route gives the union of both spin manifolds.
  auto u = scf(water(), "sto-3g", Ref::UHF);
  auto un = excited(u.s, u.r, Response::CIS, -1, true);
  for (std::size_t k = 0; k < all.size(); ++k) NEAR(un[k].w, all[k].w, 1e-7);
}

TEST("polarisability: CPHF, finite field and sum over states") {
  auto x = scf(bent(), "6-31g*");
  Mat a = polarisability(x.s, x.r), b = polarisability_sos(x.s, x.r);
  NEAR(max_abs(a - b), 0, 1e-8);
  const double F = 1e-3;
  for (int k = 0; k < 3; ++k) {
    Vec3 mu[2];
    for (int s = 0; s < 2; ++s) {
      SystemOptions so;
      so.field[k] = s ? -F : F;
      System sys = make_system(bent(), "6-31g*", so);
      ScfOptions o;
      o.conv_g = 1e-10;
      mu[s] = dipole_moment(sys, run_scf(sys, o).D());
    }
    for (int i = 0; i < 3; ++i) NEAR((mu[0][i] - mu[1][i]) / (2 * F), a(i, k), 2e-3);
  }
  Eig e = eigh(a);
  CHECK(e.w[0] > 0);
}

TEST("dipole is the energy derivative in a field") {
  auto x = scf(bent(), "6-31g*");
  Vec3 mu = dipole_moment(x.s, x.r.D());
  const double F = 1e-4;
  for (int k = 0; k < 3; ++k) {
    double E[2];
    for (int s = 0; s < 2; ++s) {
      SystemOptions so;
      so.field[k] = s ? -F : F;
      System sys = make_system(bent(), "6-31g*", so);
      ScfOptions o;
      o.conv_g = 1e-9;
      E[s] = run_scf(sys, o).E;
    }
    NEAR(-(E[0] - E[1]) / (2 * F), mu[k], 1e-6);
  }
  // Independent of origin for a neutral molecule, and shifted by the charge otherwise.
  Vec3 m2 = dipole_moment(x.s, x.r.D(), {1, 2, 3});
  for (int k = 0; k < 3; ++k) NEAR(m2[k], mu[k], 1e-10);
  Molecule c = bent();
  c.charge = 1;
  c.mult = 2;
  auto y = scf(c, "sto-3g", Ref::UHF);
  Vec3 p = dipole_moment(y.s, y.r.D()), q = dipole_moment(y.s, y.r.D(), {1, 2, 3});
  for (int k = 0; k < 3; ++k) NEAR(q[k], p[k] - (k + 1), 1e-10);
}

TEST("oscillator strengths: double commutator identity and TRK limit") {
  // In any basis, sum of w |mu|^2 over TDHF states equals mu^T (A - B) mu exactly.
  auto x = scf(water(), "6-31g");
  auto ex = excited(x.s, x.r, Response::TDHF, -1, false);
  AB ab = build_ab(x.s, x.r, Spin::Singlet);
  auto d = dipole(x.s.bs, {0, 0, 0});
  double lhs = 0, rhs = 0, trk = 0;
  for (auto& e : ex) lhs += e.w * dot(e.tdip, e.tdip), trk += e.f;
  for (int k = 0; k < 3; ++k) {
    auto m = ov_block(x.r, d[k], Spin::Singlet);
    Mat v(static_cast<int>(m.size()), 1);
    v.a = m;
    rhs += 2 * dot(v, (ab.A - ab.B) * v);
  }
  NEAR(lhs, rhs, 1e-9);
  CHECK(trk < 10);
  // A large flexible basis on helium approaches the exact sum, the electron count.
  Molecule he = bohr({{2, {0, 0, 0}}});
  Basis b;
  for (int l = 0; l < 2; ++l)
    for (int k = 0; k < 10; ++k) add_shell(b, make_shell(l, true, {0.06 * std::pow(2.3, k)}, {1}, {0, 0, 0}, 0));
  System s = make_system(he, b);
  ScfResult r = run_scf(s, {});
  double sum = 0;
  for (auto& e : excited(s, r, Response::TDHF, -1, false)) sum += e.f;
  NEAR(sum, 2.0, 2e-3);
  // Hartree-Fock polarisability of helium, 1.322 a.u.
  NEAR(polarisability(s, r)(0, 0), 1.3222, 2e-3);
}

TEST("populations, bond orders and natural orbitals") {
  auto x = scf(water(), "sto-3g");
  Mat D = x.r.D();
  auto m = mulliken(x.s, D), l = loewdin(x.s, D);
  NEAR(m[0] + m[1] + m[2], 0, 1e-10);
  NEAR(l[0] + l[1] + l[2], 0, 1e-10);
  NEAR(m[0], -0.2531, 2e-4);  // reference value for this geometry
  NEAR(m[1], m[2], 1e-9);
  Vec3 mu = dipole_moment(x.s, D);
  NEAR(std::fabs(mu[1]), 0.6035, 2e-4);
  // Integer bond orders by symmetry: H2 1, N2 3, HF close to 1.
  auto h = scf(h2(), "sto-3g");
  NEAR(bond_orders(h.s, h.r.Da, h.r.Db)(0, 1), 1.0, 1e-9);
  auto n = scf(bohr({{7, {0, 0, 0}}, {7, {0, 0, 2.1}}}), "sto-3g");
  NEAR(bond_orders(n.s, n.r.Da, n.r.Db)(0, 1), 3.0, 1e-6);
  auto nat = natural_orbitals(x.s, D);
  for (int k = 0; k < 7; ++k) NEAR(nat.occ[k], k < 5 ? 2.0 : 0.0, 1e-9);
  NEAR(max_abs(nat.C.t() * x.s.S * nat.C - Mat::identity(7)), 0, 1e-10);
}

TEST("input parser: accepts the documented language and rejects everything else") {
  Input in = parse_input("method ccsd(t)\nbasis 6-31G*\ncharge 1\nmultiplicity 2\nunits bohr # c\ngeometry\n O 0 0 0\n @H 0 0 1.8\nend\n");
  CHECK(in.mol.natom() == 2 && in.mol.atoms[1].ghost && in.mol.charge == 1 && in.level.method == "ccsd(t)");
  for (auto t : {"", "geometry\nO 0 0 0\n", "geometry\nO 0 0\nend\n", "geometry\nXx 0 0 0\nend\n", "geometry\nO 0 0 nan\nend\n", "geometry\nHe 0 0 0\nend\nbogus 1\n",
                 "geometry\nHe 0 0 0\nend\ncharge 1.5\n", "geometry\nHe 0 0 0\nend\nmultiplicity 2\n", "geometry\nHe 0 0 0\nHe 0 0 0\nend\n",
                 "basis nosuch\ngeometry\nHe 0 0 0\nend\n", "geometry\nHe 0 0 0\nend\nscan bond 1 2 1 2 5\n", "geometry\nHe 0 0 0\nend\nbasis custom\n",
                 "geometry\nHe 0 0 0\nend\ngrid superfine\n", "geometry\nHe 0 0 0\nend\nmd_dt -1\n"})
    THROWS(parse_input(t));
  for (auto t : {"", "H 0\nS 3 1.0\n1.0 1.0\n****\n", "H 0\nQ 1 1.0\n1 1\n****", "H 0\nS 1 1.0\n-1 1\n****", "H 0\nS 1 1.0\n1 x\n****", "H 0\nS 0 1.0\n****",
                 "H 0\nSP 1 1.0\n1 1\n****", "Zz 0\nS 1 1\n1 1\n****", "H 0\nS 1 1.0\n1 0\n****", "H 0\nS 1 1.0\n1 1\n****\nH 0\nS 1 1.0\n1 1\n****"})
    THROWS(parse_basis(t));
  // D exponents, scale factors and round trips.
  BasisDef d = parse_basis("! comment\n-H 0\nS 1 2.0\n 1.0D+00 0.1D1\n****\n");
  NEAR(d[1][0].exp[0], 4.0, 0);
  for (auto& n : builtin_basis_names()) {
    BasisDef a = builtin_basis(n, nullptr), b = parse_basis(format_basis(a));
    CHECK(a.size() == 10 && b.size() == 10);
    bool same = true;
    for (auto& [z, sh] : a)
      for (std::size_t k = 0; k < sh.size(); ++k) same = same && sh[k].exp == b[z][k].exp && sh[k].coef == b[z][k].coef;
    CHECK(same);
  }
}

TEST("parser fuzzing never crashes") {
  Rng r(77);
  const std::string seeds[] = {"method rhf\nbasis sto-3g\ngeometry\nO 0 0 0\nH 0 0 1\nH 0 1 0\nend\nscan bond 1 2 0.5 2 5 2\nroots 3\n",
                               "geometry\nHe 0 0 0\nend\nbasis_data\nHe 0\nSP 2 1.0\n 1.0 0.5 0.2\n 3.0D0 0.5 0.2\n****\nend\n"};
  int good = 0, bad = 0;
  for (int k = 0; k < 20000; ++k) {
    std::string s = seeds[k % 2];
    int edits = 1 + r.i(6);
    for (int e = 0; e < edits && !s.empty(); ++e) {
      int p = r.i(static_cast<int>(s.size()));
      switch (r.i(5)) {
        case 0: s[p] = static_cast<char>(r.i(256)); break;
        case 1: s.erase(p, 1 + r.i(8)); break;
        case 2: s.insert(p, s.substr(r.i(static_cast<int>(s.size())), r.i(20))); break;
        case 3: s.insert(p, std::string(1, "0123456789.-eED*\n #@"[r.i(20)])); break;
        default: s.insert(p, r.i(2) ? "1e999" : "-99999999999"); break;
      }
    }
    try {
      parse_input(s);
      ++good;
    } catch (const Error&) {
      ++bad;
    }
    try {
      parse_basis(s);
    } catch (const Error&) {
    }
  }
  CHECK(good > 100 && bad > 100);
}

TEST("cube and SVG output") {
  auto x = scf(water(), "sto-3g"), hyd = scf(h2(), "sto-3g");
  Mat D = hyd.r.D();
  std::string c = cube(hyd.s, nullptr, 0, &D, 60, 6);
  // Integrate the density from the text itself.
  std::istringstream in(c);
  std::string line;
  for (int i = 0; i < 2; ++i) std::getline(in, line);
  int na;
  double o[3], vol = 1;
  in >> na >> o[0] >> o[1] >> o[2];
  for (int k = 0; k < 3; ++k) {
    int n;
    double v[3];
    in >> n >> v[0] >> v[1] >> v[2];
    vol *= v[k];
  }
  for (int a = 0; a < na; ++a) {
    double t;
    for (int k = 0; k < 5; ++k) in >> t;
  }
  double s = 0, v;
  while (in >> v) s += v * vol;
  NEAR(s, 2.0, 2e-2);
  std::string svg = contour_svg(x.s, &x.r.Ca, 4, nullptr, "a<b");
  CHECK(svg.find("<path") != std::string::npos && svg.find("a&lt;b") != std::string::npos && svg.find("perpendicular") != std::string::npos);
  CHECK(levels_svg(x.r, "t").find("<line") != std::string::npos);
}

TEST("STO-nG generator") {
  StoFit f = fit_sto_ng(3, {{1, 0}});
  NEAR(f.exp[0], 2.22766, 2e-4);
  NEAR(f.exp[1], 0.405771, 2e-5);
  NEAR(f.exp[2], 0.109818, 1e-5);
  NEAR(f.coef[0][0], 0.154329, 1e-5);
  NEAR(f.coef[0][1], 0.535328, 1e-5);
  NEAR(f.coef[0][2], 0.444635, 1e-5);
  StoFit g = fit_sto_ng(3, {{2, 0}, {2, 1}});
  NEAR(g.exp[0], 0.994203, 2e-5);
  NEAR(g.exp[1], 0.231031, 5e-6);
  NEAR(g.exp[2], 0.0751386, 2e-6);
  NEAR(g.coef[0][0], -0.0999672, 2e-6);
  NEAR(g.coef[1][0], 0.155916, 2e-6);
  double prev = 0;
  for (int n = 1; n <= 5; ++n) {
    double ov = fit_sto_ng(n, {{1, 0}}).overlap[0];
    CHECK(ov > prev && ov < 1);
    prev = ov;
  }
  NEAR(fit_sto_ng(1, {{1, 0}}).exp[0], 0.270950, 1e-5);
  THROWS(fit_sto_ng(9, {{1, 0}}));
  THROWS(fit_sto_ng(3, {{1, 1}}));
}

MAIN
