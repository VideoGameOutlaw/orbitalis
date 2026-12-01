// Model chemistries: one entry point for energies and gradients at any supported level.
#include <cmath>

#include "orbitalis/geometry.hpp"

namespace orb {

namespace {
bool is_functional(const std::string& m) {
  for (auto& f : functional_names())
    if (f == m) return true;
  return false;
}
bool is_scf(const std::string& m) { return m == "rhf" || m == "uhf" || m == "rohf" || is_functional(m); }
}  // namespace

System build_system(const Molecule& m, const Level& l) {
  bool pure = l.pure;
  BasisDef def = l.basis == "custom" ? l.def : builtin_basis(l.basis, &pure);
  if (l.pure_set) pure = l.pure;
  return make_system(m, build_basis(m, def, pure), l.sys);
}

namespace {

struct Setup {
  ScfOptions o;
  Functional f;
  Grid g;
};
void configure(const Molecule& m, const Level& l, Setup& st) {
  st.o = l.scf;
  auto [na, nb] = m.spin_counts();
  bool open = na != nb || l.unrestricted;
  if (l.method == "rhf") st.o.ref = Ref::RHF;
  else if (l.method == "uhf") st.o.ref = Ref::UHF;
  else if (l.method == "rohf") st.o.ref = Ref::ROHF;
  else st.o.ref = open ? Ref::UHF : Ref::RHF;
  if (is_functional(l.method)) {
    st.f = functional(l.method);
    st.g = make_grid(m, l.grid);
    st.o.xc = &st.f;
    st.o.grid = &st.g;
  }
}

}  // namespace

Energy single_point(const Molecule& m, const Level& l, const ScfResult* guess) {
  Energy e;
  Setup st;
  configure(m, l, st);
  const std::string& k = l.method;
  if (!is_scf(k) && k != "mp2" && k != "mp3" && k != "ccsd" && k != "ccsd(t)" && k != "fci") throw Error("unknown method '" + k + "'");
  e.sys = build_system(m, l);
  if (guess && guess->Ca.r == e.sys.bs.nbf && guess->Ca.c == e.sys.X.c && guess->ref == st.o.ref) {
    st.o.Ca0 = &guess->Ca;
    st.o.Cb0 = &guess->Cb;
  }
  e.scf = run_scf(e.sys, st.o);
  if (!e.scf.converged) throw Error("SCF did not converge in " + std::to_string(st.o.max_iter) + " iterations (try level_shift, newton, or more iterations)");
  e.E = e.scf.E;
  if (is_scf(k)) return e;
  e.correlated = true;
  if (k == "fci") {
    FciOptions fo;
    fo.frozen = l.frozen;
    e.fcir = fci(e.sys, e.scf.Ca, e.scf.na, e.scf.nb, fo);
    e.fci = e.fcir.E[0] - e.scf.E;
    e.E = e.fcir.E[0];
    return e;
  }
  SpinOrbitals so = spin_orbitals(e.sys, e.scf, l.frozen);
  e.mpr = mp(so, k == "mp3");
  e.mp2 = e.mpr.e2;
  if (k == "mp2") e.E += e.mp2;
  if (k == "mp3") e.mp3 = e.mpr.e3, e.E += e.mp2 + e.mp3;
  if (k == "ccsd" || k == "ccsd(t)") {
    CcOptions co;
    co.triples = k == "ccsd(t)";
    e.cc = ccsd(so, co);
    if (!e.cc.converged) throw Error("CCSD did not converge");
    e.ccsd = e.cc.e_ccsd;
    e.triples = e.cc.e_t;
    e.E += e.ccsd + e.triples;
  }
  return e;
}

std::vector<double> numeric_gradient(const Molecule& m, const Level& l, double h) {
  std::vector<double> x = m.coords(), g(x.size());
  Level t = l;
  t.scf.conv_g = 1e-9;
  Energy ref = single_point(m, t);
  for (std::size_t i = 0; i < x.size(); ++i) {
    Molecule p = m, q = m;
    auto xp = x, xm = x;
    xp[i] += h;
    xm[i] -= h;
    p.set_coords(xp);
    q.set_coords(xm);
    g[i] = (single_point(p, t, &ref.scf).E - single_point(q, t, &ref.scf).E) / (2 * h);
  }
  return g;
}

std::vector<double> gradient(const Molecule& m, const Level& l, Energy* at, const ScfResult* guess) {
  Energy e = single_point(m, l, guess);
  std::vector<double> g;
  if (is_scf(l.method)) {
    Setup st;
    configure(m, l, st);
    g = scf_gradient(e.sys, e.scf, st.o);
  } else {
    g = numeric_gradient(m, l);
  }
  if (at) *at = std::move(e);
  return g;
}

Mat numeric_hessian(const Molecule& m, const Level& l, double h) {
  std::vector<double> x = m.coords();
  int n = static_cast<int>(x.size());
  Level t = l;
  t.scf.conv_g = 1e-9;
  Energy ref = single_point(m, t);
  Mat H(n, n);
  for (int i = 0; i < n; ++i) {
    Molecule p = m;
    auto xp = x;
    xp[i] = x[i] + h;
    p.set_coords(xp);
    auto gp = gradient(p, t, nullptr, &ref.scf);
    xp[i] = x[i] - h;
    p.set_coords(xp);
    auto gm = gradient(p, t, nullptr, &ref.scf);
    for (int j = 0; j < n; ++j) H(i, j) = (gp[j] - gm[j]) / (2 * h);
  }
  return 0.5 * (H + H.t());
}

Mat hessian(const Molecule& m, const Level& l) {
  if (l.method == "rhf") {
    Energy e = single_point(m, l);
    return rhf_hessian(e.sys, e.scf);
  }
  return numeric_hessian(m, l);
}

}  // namespace orb
