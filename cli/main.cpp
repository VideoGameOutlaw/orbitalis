// Command-line driver. Exit codes: 0 success, 1 calculation failed, 2 usage or input error.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>

#include "orbitalis/io.hpp"

using namespace orb;

namespace {

const char* kUsage =
    "usage: orbitalis TASK INPUT [options]\n"
    "tasks: energy gradient optimise saddle frequencies scan excited orbitals\n"
    "       properties dynamics symmetry stability\n"
    "       basis NAME            print a built-in basis set\n"
    "       stong N n l [n l ...] fit an STO-nG expansion\n"
    "INPUT is a file name or - for standard input.\n"
    "options:\n"
    "  --json FILE    write JSON results (- for standard output, which silences the report)\n"
    "  --svg FILE     write a drawing (energy: convergence, scan: curves, orbitals: levels or one orbital)\n"
    "  --cube FILE    write a cube file (orbitals task)\n"
    "  --orbital K    orbital for --svg/--cube (1-based; 0 means the density)\n"
    "  --points N     cube points per side (default 40)\n"
    "  --threads N    1 to 4 threads\n";

struct Options {
  std::string task, input, json, svg, cubef;
  int orbital = -1, points = 40;
};

struct Usage : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string slurp(const std::string& path) {
  if (path == "-") return std::string(std::istreambuf_iterator<char>(std::cin), {});
  std::ifstream f(path, std::ios::binary);
  if (!f) throw Usage("cannot open '" + path + "'");
  return std::string(std::istreambuf_iterator<char>(f), {});
}
void spit(const std::string& path, const std::string& text) {
  if (path == "-") {
    std::fwrite(text.data(), 1, text.size(), stdout);
    return;
  }
  std::ofstream f(path, std::ios::binary);
  f << text;
  f.flush();
  if (!f) throw Error("cannot write '" + path + "'");
}

FILE* report = stdout;
bool quiet = false;
#define SAY(...)                                \
  do {                                          \
    if (!quiet) std::fprintf(report, __VA_ARGS__); \
  } while (0)

void say_geometry(const Molecule& m) {
  SAY("geometry (angstrom)\n");
  for (auto& a : m.atoms) SAY("  %-2s%s %14.8f %14.8f %14.8f\n", symbol(a.Z).c_str(), a.ghost ? "*" : " ", a.x[0] * BOHR, a.x[1] * BOHR, a.x[2] * BOHR);
}

Json energy_json(const Input& in, const Energy& e) {
  Json j;
  j.add("method", in.level.method).add("basis", in.level.basis).add("basis_functions", e.sys.bs.nbf);
  j.raw("atoms", atoms_json(e.sys.mol));
  j.add("energy", e.E).add("scf_energy", e.scf.E).add("nuclear_repulsion", e.sys.Enuc).add("one_electron", e.scf.Eone);
  j.add("coulomb", e.scf.Ecoul).add("exchange", e.scf.Eexch).add("kinetic", e.scf.Ekin).add("spin_squared", e.scf.S2);
  if (e.scf.nelec_grid > 0) j.add("xc", e.scf.Exc).add("grid_electrons", e.scf.nelec_grid);
  if (e.mp2 != 0) j.add("mp2_correlation", e.mp2);
  if (e.mp3 != 0) j.add("mp3_correction", e.mp3);
  if (e.ccsd != 0) j.add("ccsd_correlation", e.ccsd).add("ccsd_t1", e.cc.t1norm);
  if (e.triples != 0) j.add("triples_correction", e.triples);
  if (e.fcir.dim) j.add("fci_correlation", e.fci).add("fci_determinants", static_cast<double>(e.fcir.dim)).raw("natural_occupations", Json::arr(e.fcir.natural_occ));
  j.raw("orbital_energies_alpha", Json::arr(e.scf.ea));
  if (e.scf.ref == Ref::UHF) j.raw("orbital_energies_beta", Json::arr(e.scf.eb));
  std::vector<std::string> its;
  for (auto& l : e.scf.log) {
    Json k;
    k.add("energy", l.E).add("error", l.err).add("step", l.step);
    its.push_back(k.dump());
  }
  j.raw("iterations", join(its));
  return j;
}

void say_energy(const Energy& e) {
  SAY("basis functions %d, two-electron shell quartets %zu kept, %zu screened\n", e.sys.bs.nbf, e.sys.g.computed, e.sys.g.screened);
  if (e.sys.dropped) SAY("removed %d linearly dependent combination(s)\n", e.sys.dropped);
  for (std::size_t i = 0; i < e.scf.log.size(); ++i) {
    auto& l = e.scf.log[i];
    SAY("  %3zu  %20.12f  %12.3e  %10.3e  %s\n", i + 1, l.E, i ? l.dE : 0.0, l.err, l.step.c_str());
  }
  SAY("nuclear repulsion %20.12f\nSCF energy        %20.12f   <S^2> %.6f\n", e.sys.Enuc, e.scf.E, e.scf.S2);
  if (e.scf.nelec_grid > 0) SAY("XC energy         %20.12f   grid electrons %.8f\n", e.scf.Exc, e.scf.nelec_grid);
  if (e.mp2 != 0) SAY("MP2 correlation   %20.12f   same spin %.10f opposite spin %.10f\n", e.mp2, e.mpr.e2_same, e.mpr.e2_opposite);
  if (e.mp3 != 0) SAY("MP3 correction    %20.12f\n", e.mp3);
  if (e.ccsd != 0) SAY("CCSD correlation  %20.12f   %d iterations, T1 %.5f\n", e.ccsd, e.cc.iterations, e.cc.t1norm);
  if (e.triples != 0) SAY("(T) correction    %20.12f\n", e.triples);
  if (e.fcir.dim) SAY("FCI correlation   %20.12f   %zu determinants, <S^2> %.6f\n", e.fci, e.fcir.dim, e.fcir.S2[0]);
  SAY("TOTAL ENERGY      %20.12f hartree\n", e.E);
}

std::string run(const Options& o, const Input& in) {
  const std::string& t = o.task;
  const Molecule& m = in.mol;
  Json out;
  if (t == "symmetry") {
    PointGroup g = point_group(m);
    auto I = inertia(m);
    SAY("point group %s, rotational symmetry number %d\nmoments of inertia (amu bohr^2) %.6f %.6f %.6f\n", g.name.c_str(), g.sigma, I[0], I[1], I[2]);
    out.add("point_group", g.name).add("symmetry_number", g.sigma).raw("moments", Json::arr(I));
    return out.dump();
  }
  say_geometry(m);
  if (t == "energy") {
    Energy e = single_point(m, in.level);
    say_energy(e);
    if (!o.svg.empty()) spit(o.svg, convergence_svg(e.scf, "SCF convergence"));
    return energy_json(in, e).dump();
  }
  if (t == "gradient") {
    Energy e;
    auto g = gradient(m, in.level, &e);
    say_energy(e);
    SAY("gradient (hartree/bohr)\n");
    for (int a = 0; a < m.natom(); ++a) SAY("  %-2s %16.10f %16.10f %16.10f\n", symbol(m.atoms[a].Z).c_str(), g[3 * a], g[3 * a + 1], g[3 * a + 2]);
    Json j = energy_json(in, e);
    j.raw("gradient", Json::arr(g));
    return j.dump();
  }
  if (t == "optimise" || t == "saddle") {
    OptResult r = t == "optimise" ? optimise(m, in.level, in.max_steps) : saddle(m, in.level, in.max_steps);
    for (std::size_t i = 0; i < r.path.size(); ++i) SAY("  %3zu  %20.12f  max gradient %10.3e  step %8.5f\n", i, r.path[i].E, r.path[i].gmax, r.path[i].step);
    say_geometry(r.mol);
    SAY("%s   energy %.12f   point group %s\n", r.converged ? "CONVERGED" : "NOT CONVERGED", r.E, point_group(r.mol).name.c_str());
    out.flag("converged", r.converged).add("energy", r.E).raw("atoms", atoms_json(r.mol)).add("point_group", point_group(r.mol).name);
    std::vector<std::string> p;
    for (auto& s : r.path) {
      Json k;
      k.add("energy", s.E).add("max_gradient", s.gmax).raw("coordinates", Json::arr(s.x));
      p.push_back(k.dump());
    }
    out.raw("path", join(p));
    if (!r.converged) throw Error("geometry search did not converge");
    return out.dump();
  }
  if (t == "frequencies") {
    Energy e;
    auto g = gradient(m, in.level, &e);
    double gm = 0;
    for (double x : g) gm = std::max(gm, std::fabs(x));
    if (gm > 1e-3) SAY("warning: the geometry is not stationary (max gradient %.2e)\n", gm);
    Mat H = hessian(m, in.level);
    Modes v = normal_modes(m, H);
    PointGroup pg = point_group(m);
    SAY("energy %.12f   point group %s\n", e.E, pg.name.c_str());
    for (std::size_t k = 0; k < v.cm.size(); ++k) SAY("  mode %2zu  %10.2f cm^-1%s  reduced mass %8.4f amu\n", k + 1, std::fabs(v.cm[k]), v.cm[k] < 0 ? " i" : "  ", v.reduced[k]);
    out.add("energy", e.E).add("point_group", pg.name).raw("frequencies", Json::arr(v.cm)).raw("reduced_masses", Json::arr(v.reduced)).raw("modes", Json::mat(v.cart));
    out.raw("hessian", Json::mat(H)).raw("atoms", atoms_json(m)).add("max_gradient", gm);
    if (in.temperature > 0) {
      Thermo th = thermochemistry(m, v, in.temperature, in.pressure, pg.sigma);
      SAY("T %.2f K, p %.0f Pa, sigma %d\n  zero point %.8f  U %.8f  H %.8f  S %.4f cal/mol/K  G %.8f\n", in.temperature, in.pressure, pg.sigma, th.zpe, e.E + th.U, e.E + th.H,
          th.S * 627509.474, e.E + th.G);
      Json k;
      k.add("zpe", th.zpe).add("thermal_energy", th.U).add("enthalpy", th.H).add("entropy", th.S).add("gibbs", th.G).add("cv", th.Cv);
      out.raw("thermochemistry", k.dump());
    }
    return out.dump();
  }
  if (t == "scan") {
    if (in.scan_n == 0) throw Usage("the input has no scan line");
    auto methods = in.methods.empty() ? std::vector<std::string>{in.level.method} : in.methods;
    std::vector<Curve> cs;
    std::vector<int> mv = in.scan_move.empty() ? std::vector<int>{in.scan_j} : in.scan_move;
    Vec3 d = m.atoms[in.scan_j].x - m.atoms[in.scan_i].x;
    double r0 = norm(d);
    if (r0 < 1e-6) throw Usage("scan atoms coincide");
    for (auto& me : methods) {
      Curve c;
      c.name = me;
      Level l = in.level;
      l.method = me;
      if (me == "uhf" && l.scf.mix == 0) l.scf.mix = 0.6;
      int good = 0;
      std::string why;
      for (int k = 0; k < in.scan_n; ++k) {
        double r = in.scan_a + k * (in.scan_b - in.scan_a) / (in.scan_n - 1);
        Molecule p = m;
        for (int a : mv) p.atoms[a].x = p.atoms[a].x + ((r - r0) / r0) * d;
        double E = std::nan("");
        try {
          E = single_point(p, l).E;
          ++good;
        } catch (const Error& e) {
          why = e.what();
          SAY("  %s at %.5f bohr: %s\n", me.c_str(), r, e.what());
        }
        c.x.push_back(r * BOHR);
        c.y.push_back(E);
        SAY("  %-8s R %9.5f angstrom  E %18.10f\n", me.c_str(), r * BOHR, E);
      }
      if (good == 0) throw Error("scan: " + me + " failed at every point: " + why);
      cs.push_back(c);
    }
    if (!o.svg.empty()) spit(o.svg, curves_svg(cs, "Bond scan, " + in.level.basis, "distance / angstrom"));
    std::vector<std::string> js;
    for (auto& c : cs) {
      Json k;
      k.add("method", c.name).raw("angstrom", Json::arr(c.x)).raw("energy", Json::arr(c.y));
      js.push_back(k.dump());
    }
    out.raw("curves", join(js));
    return out.dump();
  }
  if (t == "dynamics") {
    auto f = dynamics(m, in.level, in.md_steps, in.md_dt, in.temperature, in.seed);
    std::vector<std::string> js;
    double lo = 1e300, hi = -1e300;
    for (auto& k : f) {
      double tot = k.Epot + k.Ekin;
      lo = std::min(lo, tot), hi = std::max(hi, tot);
      SAY("  t %8.3f fs  potential %16.10f  kinetic %12.8f  total %16.10f\n", k.t_fs, k.Epot, k.Ekin, tot);
      Json j;
      j.add("t_fs", k.t_fs).add("potential", k.Epot).add("kinetic", k.Ekin).raw("coordinates", Json::arr(k.x));
      js.push_back(j.dump());
    }
    SAY("total energy spread %.3e hartree\n", hi - lo);
    out.add("energy_spread", hi - lo).raw("frames", join(js));
    return out.dump();
  }
  // The remaining tasks analyse one SCF solution.
  Level l = in.level;
  bool hf = l.method == "rhf" || l.method == "uhf";
  if ((t == "excited" || t == "stability") && !hf) throw Usage(t + " needs method rhf or uhf");
  if (!hf && l.method != "rohf") SAY("orbitals and properties below come from the SCF density, not from a correlated one\n");
  Energy e = single_point(m, l);
  if (t == "excited") {
    auto ex = excited(e.sys, e.scf, in.tdhf ? Response::TDHF : Response::CIS, in.roots, in.triplets);
    std::vector<std::string> js;
    SAY("SCF energy %.12f\n%s excitations\n", e.scf.E, in.tdhf ? "TDHF" : "CIS");
    for (auto& x : ex) {
      std::string top;
      for (auto& [n, c] : x.top) top += "  " + n + " (" + std::to_string(c).substr(0, c < 0 ? 6 : 5) + ")";
      const char* sp = e.scf.ref == Ref::UHF ? "mixed  " : x.triplet ? "triplet" : "singlet";
      SAY("  %s  %12.8f Eh  %9.4f eV  f %8.5f%s\n", sp, x.w, x.w * HARTREE_EV, x.f, top.c_str());
      Json j;
      j.add("energy", x.w).add("spin", e.scf.ref == Ref::UHF ? "mixed" : x.triplet ? "triplet" : "singlet").add("oscillator_strength", x.f);
      j.raw("transition_dipole", Json::arr({x.tdip[0], x.tdip[1], x.tdip[2]}));
      js.push_back(j.dump());
    }
    out.add("scf_energy", e.scf.E).raw("states", join(js));
    return out.dump();
  }
  if (t == "stability") {
    Stability st = stability(e.sys, e.scf);
    SAY("SCF energy %.12f\nlowest internal eigenvalue %.8f (%s)\n", e.scf.E, st.internal, st.internal < -1e-6 ? "UNSTABLE" : "stable");
    out.add("scf_energy", e.scf.E).add("internal", st.internal);
    if (e.scf.ref == Ref::RHF) {
      SAY("lowest RHF->UHF eigenvalue %.8f (%s)\n", st.external, st.external < -1e-6 ? "UNSTABLE" : "stable");
      out.add("external", st.external);
    }
    return out.dump();
  }
  if (t == "orbitals") {
    Mat D = e.scf.D();
    auto lab = e.sys.bs.label();
    for (std::size_t k = 0; k < e.scf.ea.size(); ++k) {
      SAY("  %3zu  %14.8f  %s ", k + 1, e.scf.ea[k], static_cast<int>(k) < e.scf.nb ? "2" : static_cast<int>(k) < e.scf.na ? "1" : "0");
      std::vector<std::pair<double, int>> big;
      for (int i = 0; i < e.sys.bs.nbf; ++i) big.push_back({-std::fabs(e.scf.Ca(i, static_cast<int>(k))), i});
      std::stable_sort(big.begin(), big.end());
      for (std::size_t q = 0; q < big.size() && q < 3; ++q) {
        int i = big[q].second;
        SAY("  %+.3f %s%d.%s", e.scf.Ca(i, static_cast<int>(k)), symbol(m.atoms[e.sys.bs.bf_atom[i]].Z).c_str(), e.sys.bs.bf_atom[i] + 1, lab[i].c_str());
      }
      SAY("\n");
    }
    int col = o.orbital - 1;
    if (o.orbital > e.scf.Ca.c) throw Usage("there are only " + std::to_string(e.scf.Ca.c) + " orbitals");
    if (!o.svg.empty()) {
      if (o.orbital < 0) spit(o.svg, levels_svg(e.scf, "Orbital energies"));
      else if (o.orbital == 0) spit(o.svg, contour_svg(e.sys, nullptr, 0, &D, "Electron density"));
      else spit(o.svg, contour_svg(e.sys, &e.scf.Ca, col, nullptr, "Orbital " + std::to_string(o.orbital)));
    }
    if (!o.cubef.empty()) {
      if (o.orbital <= 0) spit(o.cubef, cube(e.sys, nullptr, 0, &D, o.points, 4));
      else spit(o.cubef, cube(e.sys, &e.scf.Ca, col, nullptr, o.points, 4));
    }
    Json j = energy_json(in, e);
    j.raw("coefficients_alpha", Json::mat(e.scf.Ca));
    if (e.scf.ref == Ref::UHF) j.raw("coefficients_beta", Json::mat(e.scf.Cb));
    std::vector<std::string> names;
    for (auto& x : lab) names.push_back(Json::str(x));
    j.raw("labels", join(names));
    return j.dump();
  }
  // properties
  Mat D = e.scf.D();
  Vec3 mu = dipole_moment(e.sys, D);
  auto mk = mulliken(e.sys, D), lo = loewdin(e.sys, D);
  Mat bo = bond_orders(e.sys, e.scf.Da, e.scf.Db);
  auto nat = natural_orbitals(e.sys, D);
  auto q = second_moments(e.sys, D, m.centre_of_mass());
  SAY("SCF energy %.12f\ndipole (debye) %.6f %.6f %.6f  |mu| %.6f\n", e.scf.E, mu[0] * DEBYE, mu[1] * DEBYE, mu[2] * DEBYE, norm(mu) * DEBYE);
  SAY("second moments xx xy xz yy yz zz (a.u.) %.6f %.6f %.6f %.6f %.6f %.6f\n", q[0], q[1], q[2], q[3], q[4], q[5]);
  for (int a = 0; a < m.natom(); ++a) SAY("  %-2s%-2d Mulliken %9.5f  Loewdin %9.5f\n", symbol(m.atoms[a].Z).c_str(), a + 1, mk[a], lo[a]);
  for (int a = 0; a < m.natom(); ++a)
    for (int b = 0; b < a; ++b)
      if (bo(a, b) > 0.05) SAY("  bond order %s%d-%s%d  %.4f\n", symbol(m.atoms[b].Z).c_str(), b + 1, symbol(m.atoms[a].Z).c_str(), a + 1, bo(a, b));
  out.add("scf_energy", e.scf.E).raw("dipole_au", Json::arr({mu[0], mu[1], mu[2]})).raw("second_moments", Json::arr({q.begin(), q.end()}));
  out.raw("mulliken", Json::arr(mk)).raw("loewdin", Json::arr(lo)).raw("bond_orders", Json::mat(bo)).raw("natural_occupations", Json::arr(nat.occ));
  if (e.scf.ref == Ref::RHF && l.scf.xc == nullptr && l.method == "rhf") {
    Mat a = polarisability(e.sys, e.scf);
    SAY("polarisability (a.u.)\n");
    for (int i = 0; i < 3; ++i) SAY("  %12.6f %12.6f %12.6f\n", a(i, 0), a(i, 1), a(i, 2));
    out.raw("polarisability", Json::mat(a));
  }
  return out.dump();
}

int to_int(const std::string& s, int lo, int hi) {
  std::size_t used = 0;
  int v = 0;
  try {
    v = std::stoi(s, &used);
  } catch (...) {
    used = std::string::npos;
  }
  if (used != s.size() || v < lo || v > hi) throw Usage("'" + s + "' is not an integer from " + std::to_string(lo) + " to " + std::to_string(hi));
  return v;
}

int real_main(int argc, char** argv) {
  std::vector<std::string> pos;
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) throw Usage(a + " needs a value");
      return argv[++i];
    };
    if (a == "--json") o.json = val();
    else if (a == "--svg") o.svg = val();
    else if (a == "--cube") o.cubef = val();
    else if (a == "--orbital") o.orbital = to_int(val(), 0, 100000);
    else if (a == "--points") o.points = to_int(val(), 2, 200);
    else if (a == "--threads") set_max_threads(to_int(val(), 1, 4));
    else if (a == "--help" || a == "-h") {
      std::fputs(kUsage, stdout);
      return 0;
    } else if (a.size() > 2 && a.rfind("--", 0) == 0) throw Usage("unknown option " + a);
    else pos.push_back(a);
  }
  if (pos.empty()) throw Usage("no task given");
  o.task = pos[0] == "optimize" ? "optimise" : pos[0];
  if (o.task == "basis") {
    if (pos.size() != 2) throw Usage("basis needs one name");
    std::fputs(format_basis(builtin_basis(pos[1], nullptr)).c_str(), stdout);
    return 0;
  }
  if (o.task == "stong") {
    if (pos.size() < 4 || pos.size() % 2) throw Usage("stong needs N followed by n l pairs");
    std::vector<std::pair<int, int>> sh;
    for (std::size_t i = 2; i + 1 < pos.size(); i += 2) sh.push_back({to_int(pos[i], 1, 4), to_int(pos[i + 1], 0, 4)});
    StoFit f = fit_sto_ng(to_int(pos[1], 1, 6), sh);
    for (std::size_t i = 0; i < f.exp.size(); ++i) {
      std::printf("%18.10f", f.exp[i]);
      for (auto& c : f.coef) std::printf(" %16.10f", c[i]);
      std::printf("\n");
    }
    for (std::size_t k = 0; k < sh.size(); ++k) std::printf("# <STO %d,%d|fit> = %.10f\n", sh[k].first, sh[k].second, f.overlap[k]);
    return 0;
  }
  static const char* tasks[] = {"energy", "gradient", "optimise", "saddle", "frequencies", "scan", "excited", "orbitals", "properties", "dynamics", "symmetry", "stability"};
  bool known = false;
  for (auto t : tasks) known = known || o.task == t;
  if (!known) throw Usage("unknown task '" + o.task + "'");
  if (pos.size() != 2) throw Usage("expected one input file");
  o.input = pos[1];
  quiet = o.json == "-";
  Input in;
  try {
    in = parse_input(slurp(o.input));
  } catch (const Error& e) {
    throw Usage(e.what());
  }
  std::string js = run(o, in);
  if (!o.json.empty()) spit(o.json, js + "\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return real_main(argc, argv);
  } catch (const Usage& e) {
    std::fprintf(stderr, "orbitalis: %s\n", e.what());
    if (argc < 2) std::fputs(kUsage, stderr);
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "orbitalis: %s\n", e.what());
    return 1;
  }
}
