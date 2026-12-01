// SCF driver.
#include "orbitalis/scf.hpp"

#include <algorithm>
#include <cmath>

#include "orbitalis/dft.hpp"

namespace orb {

System make_system(const Molecule& mol, const Basis& bs, const SystemOptions& o) {
  System s;
  s.mol = mol;
  s.bs = bs;
  s.field = o.field;
  s.omega = o.omega;
  s.Enuc = mol.nuclear_repulsion();
  for (const Atom& a : mol.atoms) s.Enuc -= a.charge() * dot(o.field, a.x);
  s.S = overlap(bs);
  s.T = kinetic(bs);
  s.V = nuclear(bs, mol);
  s.H = s.T + s.V;
  if (o.field != Vec3{}) {
    auto d = dipole(bs, {0, 0, 0});
    for (int k = 0; k < 3; ++k) s.H += o.field[k] * d[k];
  }
  if (o.omega != 0) {
    auto q = second_moment(bs, {0, 0, 0});
    s.H += (0.5 * o.omega * o.omega) * (q[0] + q[3] + q[5]);
  }
  s.X = canonical_orthogonaliser(s.S, o.lindep, &s.dropped);
  if (o.eri) s.g = compute_eri(bs, o.screen);
  return s;
}

System make_system(const Molecule& mol, const std::string& basis, const SystemOptions& o) {
  bool pure;
  BasisDef def = builtin_basis(basis, &pure);
  return make_system(mol, build_basis(mol, def, pure), o);
}

namespace {

Mat density(const Mat& C, int n) {
  Mat c = C.cols(0, n);
  return c * c.t();
}

struct Fock {
  double E = 0, Eone = 0, Ecoul = 0, Eexch = 0, Exc = 0, nel = 0;
  Mat Fa, Fb, Ka, Kb;
};

Fock build_fock(const System& s, const ScfOptions& o, const Mat& Da, const Mat& Db, bool same) {
  Fock f;
  Mat D = Da + Db;
  std::vector<Mat> J, K;
  if (same) build_jk(s.g, {&Da}, J, K);
  else build_jk(s.g, {&Da, &Db}, J, K);
  Mat Jt = same ? 2.0 * J[0] : J[0] + J[1];
  f.Ka = K[0];
  f.Kb = same ? K[0] : K[1];
  double cx = o.xc ? o.xc->hf_exchange : 1.0;
  f.Fa = s.H + Jt - cx * f.Ka;
  f.Fb = same ? f.Fa : s.H + Jt - cx * f.Kb;
  f.Eone = dot(D, s.H);
  f.Ecoul = 0.5 * dot(D, Jt);
  f.Eexch = -0.5 * cx * (dot(Da, f.Ka) + dot(Db, f.Kb));
  if (o.xc) {
    XcResult x = build_xc(s.bs, *o.grid, *o.xc, Da, Db, same);
    f.Exc = x.E;
    f.nel = x.nelec;
    f.Fa += x.Va;
    f.Fb += same ? x.Va : x.Vb;
  }
  f.E = f.Eone + f.Ecoul + f.Eexch + f.Exc + s.Enuc;
  return f;
}

// Guest-Saunders effective ROHF Fock matrix in the AO basis (as SC-projected blocks in the MO basis).
Mat rohf_fock(const Mat& Fa, const Mat& Fb, const Mat& C, int na, int nb, const Mat& S) {
  Mat A = C.t() * Fa * C, B = C.t() * Fb * C;
  int n = C.c;
  Mat R(n, n);
  auto space = [&](int i) { return i < nb ? 0 : i < na ? 1 : 2; };
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      int p = space(i), q = space(j);
      double v = 0.5 * (A(i, j) + B(i, j));
      if ((p == 0 && q == 1) || (p == 1 && q == 0)) v = B(i, j);
      if ((p == 1 && q == 2) || (p == 2 && q == 1)) v = A(i, j);
      R(i, j) = v;
    }
  Mat SC = S * C;
  return SC * R * SC.t();
}

struct Diis {
  std::vector<std::vector<Mat>> F, E;
  std::vector<Mat> extrapolate(const std::vector<Mat>& f, const std::vector<Mat>& e) {
    F.push_back(f);
    E.push_back(e);
    if (F.size() > 8) {
      F.erase(F.begin());
      E.erase(E.begin());
    }
    int m = static_cast<int>(F.size());
    while (m > 1) {
      Mat B(m + 1, m + 1), rhs(m + 1, 1);
      double scale = 0;
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
          double v = 0;
          for (std::size_t k = 0; k < e.size(); ++k) v += orb::dot(E[i][k], E[j][k]);
          B(i, j) = v;
          scale = std::max(scale, std::fabs(v));
        }
      if (scale <= 0) break;
      for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) B(i, j) /= scale;
        B(i, m) = B(m, i) = -1;
      }
      rhs(m, 0) = -1;
      try {
        Mat c = solve(B, rhs);
        bool ok = true;
        for (int i = 0; i < m; ++i) ok = ok && std::isfinite(c(i, 0)) && std::fabs(c(i, 0)) < 1e4;
        if (ok) {
          std::vector<Mat> out;
          for (std::size_t k = 0; k < f.size(); ++k) {
            Mat t(f[k].r, f[k].c);
            for (int i = 0; i < m; ++i) t += c(i, 0) * F[i][k];
            out.push_back(t);
          }
          return out;
        }
      } catch (const Error&) {
      }
      F.erase(F.begin());
      E.erase(E.begin());
      --m;
    }
    return f;
  }
};

// Newton step in the occupied-virtual rotation space, solved by Steihaug conjugate gradients.
struct NewtonState {
  double radius = 0.5;
};

std::vector<double> newton_step(const System& s, const Mat& Ca, const Mat& Cb, int na, int nb, const Fock& f, bool restricted,
                                NewtonState& st, bool& hit) {
  int n = Ca.c, va = n - na, vb = n - nb;
  Mat Fa = Ca.t() * f.Fa * Ca, Fb = Cb.t() * f.Fb * Cb;
  std::size_t da = static_cast<std::size_t>(na) * va, db = restricted ? 0 : static_cast<std::size_t>(nb) * vb;
  // For a restricted reference both spins rotate together: work per spin and drop the global factor two.
  std::vector<double> g(da + db), pre(da + db);
  for (int i = 0; i < na; ++i)
    for (int a = 0; a < va; ++a) {
      g[static_cast<std::size_t>(i) * va + a] = 2 * Fa(i, na + a);
      pre[static_cast<std::size_t>(i) * va + a] = 2 * std::max(0.1, Fa(na + a, na + a) - Fa(i, i));
    }
  if (!restricted)
    for (int i = 0; i < nb; ++i)
      for (int a = 0; a < vb; ++a) {
        g[da + static_cast<std::size_t>(i) * vb + a] = 2 * Fb(i, nb + a);
        pre[da + static_cast<std::size_t>(i) * vb + a] = 2 * std::max(0.1, Fb(nb + a, nb + a) - Fb(i, i));
      }
  Mat Oa = Ca.cols(0, na), Va = Ca.cols(na, va), Ob = Cb.cols(0, nb), Vb = Cb.cols(nb, vb);
  auto hess = [&](const std::vector<double>& x) {
    Mat xa(na, va), xb(nb, vb);
    std::copy(x.begin(), x.begin() + static_cast<long>(da), xa.a.begin());
    if (restricted) xb = xa;
    else std::copy(x.begin() + static_cast<long>(da), x.end(), xb.a.begin());
    auto half = [](const Mat& O, const Mat& k, const Mat& V) {
      Mat d = O * k * V.t();
      return d + d.t();
    };
    Mat Pa = half(Oa, xa, Va), Pb = half(Ob, xb, Vb);
    std::vector<Mat> J, K;
    build_jk(s.g, {&Pa, &Pb}, J, K);
    Mat Jt = J[0] + J[1];
    Mat Ga = Oa.t() * (Jt - K[0]) * Va, Gb = Ob.t() * (Jt - K[1]) * Vb;
    std::vector<double> y(x.size());
    auto put = [](const Mat& F, const Mat& k, const Mat& G, int no, int nv, double* out) {
      for (int i = 0; i < no; ++i)
        for (int a = 0; a < nv; ++a) {
          double v = G(i, a);
          for (int b = 0; b < nv; ++b) v += k(i, b) * F(no + b, no + a);
          for (int j = 0; j < no; ++j) v -= F(i, j) * k(j, a);
          out[static_cast<std::size_t>(i) * nv + a] = 2 * v;
        }
    };
    put(Fa, xa, Ga, na, va, y.data());
    if (!restricted) put(Fb, xb, Gb, nb, vb, y.data() + da);
    return y;
  };
  auto inner = [&](const std::vector<double>& a, const std::vector<double>& b) {
    double v = 0;
    for (std::size_t i = 0; i < a.size(); ++i) v += a[i] * b[i];
    return v;
  };
  std::vector<double> x(g.size(), 0.0), r = g, z(g.size()), p(g.size());
  for (double& v : r) v = -v;
  for (std::size_t i = 0; i < r.size(); ++i) p[i] = z[i] = r[i] / pre[i];
  double rz = inner(r, z), g0 = std::sqrt(inner(g, g));
  double target = g0 * std::min(0.1, g0);
  hit = false;
  for (int it = 0; it < 60; ++it) {
    std::vector<double> Hp = hess(p);
    double pHp = inner(p, Hp), alpha = pHp > 0 ? rz / pHp : 0;
    double xx = inner(x, x), xp = inner(x, p), pp = inner(p, p);
    double newnorm = xx + 2 * alpha * xp + alpha * alpha * pp;
    if (pHp <= 0 || newnorm > st.radius * st.radius) {
      double t = (-xp + std::sqrt(std::max(0.0, xp * xp + pp * (st.radius * st.radius - xx)))) / pp;
      for (std::size_t i = 0; i < x.size(); ++i) x[i] += t * p[i];
      hit = true;
      break;
    }
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += alpha * p[i], r[i] -= alpha * Hp[i];
    if (std::sqrt(inner(r, r)) < target || std::sqrt(inner(r, r)) < 1e-13) break;
    for (std::size_t i = 0; i < r.size(); ++i) z[i] = r[i] / pre[i];
    double rz2 = inner(r, z);
    for (std::size_t i = 0; i < p.size(); ++i) p[i] = z[i] + rz2 / rz * p[i];
    rz = rz2;
  }
  return x;
}

}  // namespace

Mat rotate_orbitals(const Mat& C, int nocc, const std::vector<double>& kappa) {
  // exp of the antisymmetric generator through the SVD-free route: scaling and squaring of a Taylor series.
  int n = C.c, nv = n - nocc;
  Mat A(n, n);
  for (int i = 0; i < nocc; ++i)
    for (int a = 0; a < nv; ++a) {
      double k = kappa[static_cast<std::size_t>(i) * nv + a];
      A(nocc + a, i) = k;
      A(i, nocc + a) = -k;
    }
  int sq = 0;
  double m = norm(A);
  while (m > 0.25) m *= 0.5, ++sq;
  A *= std::pow(0.5, sq);
  Mat U = Mat::identity(n), term = U;
  for (int k = 1; k < 16; ++k) {
    term = (1.0 / k) * (term * A);
    U += term;
  }
  for (int k = 0; k < sq; ++k) U = U * U;
  return C * U;
}

double spin_squared(const System& s, const ScfResult& r) {
  double sz = 0.5 * (r.na - r.nb);
  Mat O = r.Ca.cols(0, r.na).t() * s.S * r.Cb.cols(0, r.nb);
  return sz * (sz + 1) + r.nb - dot(O, O);
}

namespace {

void finish(const System& s, const ScfOptions& o, ScfResult& r, const Fock& f) {
  r.E = f.E;
  r.Eone = f.Eone;
  r.Ecoul = f.Ecoul;
  r.Eexch = f.Eexch;
  r.Exc = f.Exc;
  r.nelec_grid = f.nel;
  r.Fa = f.Fa;
  r.Fb = f.Fb;
  r.Ekin = dot(r.D(), s.T);
  if (o.ref != Ref::ROHF) {
    // Semicanonical clean-up: diagonalise within occupied and virtual spaces without mixing them.
    auto canon = [&](Mat& C, const Mat& F, int no, std::vector<double>& e) {
      int n = C.c;
      Mat Fm = C.t() * F * C;
      Mat U(n, n);
      e.assign(n, 0.0);
      auto block = [&](int from, int cnt) {
        Mat b(cnt, cnt);
        for (int i = 0; i < cnt; ++i)
          for (int j = 0; j < cnt; ++j) b(i, j) = 0.5 * (Fm(from + i, from + j) + Fm(from + j, from + i));
        Eig eg = eigh(b);
        for (int j = 0; j < cnt; ++j) {
          e[from + j] = eg.w[j];
          for (int i = 0; i < cnt; ++i) U(from + i, from + j) = eg.v(i, j);
        }
      };
      block(0, no);
      block(no, n - no);
      C = C * U;
    };
    canon(r.Ca, r.Fa, r.na, r.ea);
    if (o.ref == Ref::RHF) r.Cb = r.Ca, r.eb = r.ea;
    else canon(r.Cb, r.Fb, r.nb, r.eb);
  } else {
    Mat R = rohf_fock(r.Fa, r.Fb, r.Ca, r.na, r.nb, s.S);
    Mat m = r.Ca.t() * R * r.Ca;
    r.ea.resize(r.Ca.c);
    for (int i = 0; i < r.Ca.c; ++i) r.ea[i] = m(i, i);
    r.eb = r.ea;
    r.Cb = r.Ca;
  }
  r.S2 = spin_squared(s, r);
}

}  // namespace

ScfResult run_scf(const System& s, const ScfOptions& o) {
  if (s.g.n != s.bs.nbf) throw Error("system was built without two-electron integrals");
  if (o.xc && !o.grid) throw Error("Kohn-Sham needs a grid");
  auto [na, nb] = s.mol.spin_counts();
  if (o.ref == Ref::RHF && na != nb) throw Error("RHF needs a closed shell; use UHF or ROHF");
  if (na > s.X.c) throw Error("basis has fewer functions than electron pairs need");
  if (o.newton && (o.xc || o.ref == Ref::ROHF)) throw Error("Newton steps are available for RHF and UHF Hartree-Fock only");
  ScfResult r;
  r.ref = o.ref;
  r.na = na;
  r.nb = nb;
  bool same = o.ref == Ref::RHF;
  int n = s.X.c;
  if (o.Ca0) {
    r.Ca = *o.Ca0;
    r.Cb = o.Cb0 ? *o.Cb0 : *o.Ca0;
    if (r.Ca.r != s.bs.nbf || r.Ca.c != n) throw Error("starting orbitals have the wrong shape");
    auto lowdin = [&](Mat& C) { C = C * sym_power(C.t() * s.S * C, -0.5); };
    lowdin(r.Ca);
    lowdin(r.Cb);
  } else {
    Mat F0 = s.H;
    if (!o.core_guess) {
      // Generalised Wolfsberg-Helmholz from the bare Hamiltonian.
      for (int i = 0; i < F0.r; ++i)
        for (int j = 0; j < F0.c; ++j)
          if (i != j) F0(i, j) = 0.5 * 1.75 * s.S(i, j) * (s.H(i, i) + s.H(j, j));
    }
    Eig e = eigh_general(F0, s.X);
    r.Ca = r.Cb = e.v;
  }
  if (o.mix != 0 && na > 0 && na < n) {
    double c = std::cos(o.mix), sn = std::sin(o.mix);
    for (int i = 0; i < r.Ca.r; ++i) {
      double h = r.Ca(i, na - 1), l = r.Ca(i, na);
      r.Ca(i, na - 1) = c * h + sn * l;
      r.Ca(i, na) = -sn * h + c * l;
      if (!same && nb > 0 && nb < n && o.ref == Ref::UHF && na == nb) {
        r.Cb(i, nb - 1) = c * h - sn * l;
        r.Cb(i, nb) = sn * h + c * l;
      }
    }
  }
  Diis diis;
  NewtonState ns;
  double Eold = 0;
  bool newton = o.newton;
  Mat Cka = r.Ca, Ckb = r.Cb;  // last accepted point for Newton
  std::vector<double> last;
  double lastE = 1e300;
  bool hit = false;
  Fock f;
  for (int it = 0; it < o.max_iter; ++it) {
    r.Da = density(r.Ca, na);
    r.Db = same ? r.Da : density(r.Cb, nb);
    f = build_fock(s, o, r.Da, r.Db, same);
    if (!std::isfinite(f.E)) throw Error("SCF energy is not finite");
    Mat R = o.ref == Ref::ROHF ? rohf_fock(f.Fa, f.Fb, r.Ca, na, nb, s.S) : Mat();
    std::vector<Mat> Fs, es;
    auto comm = [&](const Mat& F, const Mat& D) {
      Mat t = F * D * s.S;
      return s.X.t() * (t - t.t()) * s.X;
    };
    double err = 0;
    if (o.ref == Ref::ROHF) {
      // The stationarity residual of the effective Fock: its off-diagonal block structure.
      Mat Rm = r.Ca.t() * R * r.Ca;
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
          int p = i < nb ? 0 : i < na ? 1 : 2, q = j < nb ? 0 : j < na ? 1 : 2;
          if (p == q) Rm(i, j) = 0;
          else if (p > q) Rm(i, j) = -Rm(i, j);
        }
      err = max_abs(Rm);
      Fs = {R};
      es = {r.Ca * Rm * r.Ca.t()};
      es[0] = s.X.t() * s.S * es[0] * s.S * s.X;
    } else if (same) {
      Fs = {f.Fa};
      es = {comm(f.Fa, r.Da)};
      err = max_abs(es[0]);
    } else {
      Fs = {f.Fa, f.Fb};
      es = {comm(f.Fa, r.Da), comm(f.Fb, r.Db)};
      err = std::max(max_abs(es[0]), max_abs(es[1]));
    }
    double dE = f.E - Eold;
    std::string step = newton && err < 1.0 ? "newton" : o.diis ? "diis" : "plain";
    r.log.push_back({f.E, dE, err, step});
    Eold = f.E;
    if (it > 0 && err < o.conv_g && std::fabs(dE) < std::max(o.conv_e, 1e-13 * std::fabs(f.E))) {
      r.converged = true;
      break;
    }
    if (step == "newton") {
      if (f.E > lastE + 1e-9 && !last.empty()) {
        // Rejected: shrink the radius and retry from the last accepted point.
        ns.radius *= 0.25;
        if (ns.radius < 1e-6) throw Error("Newton SCF stalled");
        r.Ca = Cka;
        r.Cb = Ckb;
        r.Da = density(r.Ca, na);
        r.Db = same ? r.Da : density(r.Cb, nb);
        f = build_fock(s, o, r.Da, r.Db, same);
      } else {
        if (!last.empty() && hit && f.E < lastE) ns.radius = std::min(2.0, ns.radius * 1.5);
        Cka = r.Ca;
        Ckb = r.Cb;
        lastE = f.E;
      }
      last = newton_step(s, r.Ca, r.Cb, na, nb, f, same, ns, hit);
      std::size_t da = static_cast<std::size_t>(na) * (n - na);
      r.Ca = rotate_orbitals(r.Ca, na, last);
      if (same) r.Cb = r.Ca;
      else r.Cb = rotate_orbitals(r.Cb, nb, std::vector<double>(last.begin() + static_cast<long>(da), last.end()));
      continue;
    }
    if (o.diis && it > 0) Fs = diis.extrapolate(Fs, es);
    auto shifted = [&](Mat F, const Mat& D) {
      if (o.level_shift != 0) F += o.level_shift * (s.S - s.S * D * s.S);
      return eigh_general(F, s.X).v;
    };
    if (o.ref == Ref::ROHF) {
      r.Ca = shifted(Fs[0], 0.5 * (r.Da + r.Db));
      r.Cb = r.Ca;
    } else {
      r.Ca = shifted(Fs[0], r.Da);
      r.Cb = same ? r.Ca : shifted(Fs[1], r.Db);
    }
  }
  finish(s, o, r, f);
  if (o.follow_stability && r.converged && !o.xc && o.ref != Ref::ROHF) {
    for (int k = 0; k < 4; ++k) {
      Stability st = stability(s, r);
      if (st.internal > -1e-6) break;
      ScfOptions o2 = o;
      o2.follow_stability = false;
      o2.newton = true;
      std::vector<double> x = st.vec_internal;
      for (double& v : x) v *= 0.3;
      std::size_t da = static_cast<std::size_t>(na) * (n - na);
      Mat Ca = rotate_orbitals(r.Ca, na, x);
      Mat Cb = same ? Ca : rotate_orbitals(r.Cb, nb, std::vector<double>(x.begin() + static_cast<long>(da), x.end()));
      o2.Ca0 = &Ca;
      o2.Cb0 = &Cb;
      o2.mix = 0;
      ScfResult r2 = run_scf(s, o2);
      if (!r2.converged || r2.E > r.E - 1e-9) break;
      r2.log.insert(r2.log.begin(), r.log.begin(), r.log.end());
      r = r2;
    }
  }
  return r;
}

}  // namespace orb
