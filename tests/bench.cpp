// Wall-clock measurements of the main kernels. Prints one line per measurement; nothing is asserted.
#include <chrono>
#include <cmath>
#include <cstdio>

#include "molecules.hpp"

namespace {
double timed(const std::function<void()>& f) {
  auto t0 = std::chrono::steady_clock::now();
  f();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

int main() {
  std::printf("threads %d\n", max_threads());
  Molecule benzene;
  {
    std::vector<std::pair<int, Vec3>> v;
    for (int k = 0; k < 6; ++k) {
      double c = std::cos(k * PI / 3), s = std::sin(k * PI / 3);
      v.push_back({6, {1.39 * c, 1.39 * s, 0}});
      v.push_back({1, {2.48 * c, 2.48 * s, 0}});
    }
    benzene = angstrom(v);
  }
  struct Row {
    const char* name;
    Molecule m;
    const char* basis;
  };
  for (auto& r : std::vector<Row>{{"water", water(), "6-31g*"}, {"water", water(), "cc-pvdz"}, {"water", water(), "cc-pvtz"}, {"benzene", benzene, "sto-3g"}, {"benzene", benzene, "6-31g*"}}) {
    bool pure;
    BasisDef d = builtin_basis(r.basis, &pure);
    Basis b = build_basis(r.m, d, pure);
    Eri g;
    double t = timed([&] { g = compute_eri(b, 1e-13); });
    System s;
    s = make_system(r.m, b);
    ScfResult q;
    double ts = timed([&] { q = run_scf(s, {}); });
    double tg = timed([&] { scf_gradient(s, q, {}); });
    std::printf("%-8s %-8s %3d functions  ERI %7.3f s (%.2f million unique)  SCF %2zu iterations %7.3f s  gradient %7.3f s  E %.8f\n", r.name, r.basis, b.nbf, t,
                static_cast<double>(g.v.size()) / 1e6, q.log.size(), ts, tg, q.E);
  }
  {
    Rng r(1);
    for (int l = 0; l <= MAX_L; ++l) {
      Shell s = make_shell(l, true, {0.9}, {1}, {0, 0, 0.3}, 0), t = make_shell(l, true, {1.3}, {1}, {0.5, 0.1, -0.4}, 0);
      Pair p = make_pair(s, t);
      std::vector<double> o(p.nfun() * p.nfun());
      int n = l < 2 ? 100000 : l < 3 ? 10000 : 500;
      double a = timed([&] { for (int k = 0; k < n; ++k) eri_md(p, p, o.data()); });
      int n2 = l < 2 ? 2000 : 20;
      double b = timed([&] { for (int k = 0; k < n2; ++k) eri_rys(s, t, s, t, o.data()); });
      std::printf("primitive quartet (%c%c|%c%c): McMurchie-Davidson %9.2f us, Rys %9.2f us\n", "spdfg"[l], "spdfg"[l], "spdfg"[l], "spdfg"[l], a / n * 1e6, b / n2 * 1e6);
    }
  }
  {
    System s = make_system(water(), "cc-pvdz");
    ScfResult q = run_scf(s, {});
    SpinOrbitals so;
    double t0 = timed([&] { so = spin_orbitals(s, q); });
    CcResult c;
    CcOptions o;
    o.triples = false;
    double t1 = timed([&] { c = ccsd(so, o); });
    o.triples = true;
    double t2 = timed([&] { c = ccsd(so, o); });
    std::printf("water cc-pVDZ spin orbitals %d: transform %.3f s, CCSD %d iterations %.2f s, (T) %.2f s, E %.8f\n", so.n, t0, c.iterations, t1, t2 - t1, q.E + c.e_ccsd + c.e_t);
  }
  {
    System s = make_system(water(), "6-31g");
    ScfResult q = run_scf(s, {});
    FciResult f;
    FciOptions o;
    o.frozen = 1;
    double t = timed([&] { f = fci(s, q.Ca, 5, 5, o); });
    std::printf("water 6-31G frozen-core FCI: %zu determinants, %.2f s, E %.8f\n", f.dim, t, f.E[0]);
  }
  {
    Functional b3 = functional("b3lyp");
    System s = make_system(water(), "6-31g*");
    Grid g;
    double t0 = timed([&] { g = make_grid(s.mol, "fine"); });
    ScfOptions o;
    o.xc = &b3;
    o.grid = &g;
    double t = timed([&] { run_scf(s, o); });
    std::printf("water B3LYP/6-31G* fine grid: %zu points in %.3f s, SCF %.2f s\n", g.x.size(), t0, t);
    ScfResult q = run_scf(s, {});
    double th = timed([&] { rhf_hessian(s, q); });
    std::printf("water RHF/6-31G* analytic Hessian: %.3f s\n", th);
  }
  return 0;
}
