// Geometry optimisation, saddle search, vibrational analysis, thermochemistry and molecular dynamics.
#include <algorithm>
#include <cmath>
#include <random>

#include "orbitalis/geometry.hpp"

namespace orb {

namespace {

/// Orthonormal basis (columns) of the space free of translations and rotations.
Mat internal_space(const Molecule& m, bool mass_weighted, int* nrigid = nullptr) {
  int na = m.natom(), n = 3 * na;
  Vec3 c{};
  if (mass_weighted) c = m.centre_of_mass();
  else {
    for (auto& a : m.atoms) c = c + (1.0 / na) * a.x;
  }
  std::vector<std::vector<double>> rigid;
  for (int k = 0; k < 6; ++k) {
    std::vector<double> v(n, 0.0);
    for (int a = 0; a < na; ++a) {
      double w = mass_weighted ? std::sqrt(atomic_mass(m.atoms[a].Z)) : 1.0;
      Vec3 d{};
      if (k < 3) d[k] = 1;
      else {
        Vec3 ax{};
        ax[k - 3] = 1;
        d = cross(ax, m.atoms[a].x - c);
      }
      for (int q = 0; q < 3; ++q) v[3 * a + q] = w * d[q];
    }
    double n0 = 0;
    for (double x : v) n0 += x * x;
    for (int pass = 0; pass < 2; ++pass)
      for (auto& u : rigid) {
        double s = 0;
        for (int i = 0; i < n; ++i) s += u[i] * v[i];
        for (int i = 0; i < n; ++i) v[i] -= s * u[i];
      }
    double nn = 0;
    for (double x : v) nn += x * x;
    if (nn < 1e-10 * std::max(1.0, n0)) continue;
    for (double& x : v) x /= std::sqrt(nn);
    rigid.push_back(v);
  }
  if (nrigid) *nrigid = static_cast<int>(rigid.size());
  Mat Pm = Mat::identity(n);
  for (auto& u : rigid)
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) Pm(i, j) -= u[i] * u[j];
  Eig e = eigh(Pm);
  int k = static_cast<int>(rigid.size());
  return e.v.cols(k, n - k);
}

/// Model Hessian: pair springs whose strength decays with distance relative to covalent radii.
Mat model_hessian(const Molecule& m) {
  int na = m.natom();
  Mat H(3 * na, 3 * na);
  for (int a = 0; a < na; ++a)
    for (int b = 0; b < a; ++b) {
      Vec3 d = m.atoms[a].x - m.atoms[b].x;
      double r = norm(d), r0 = covalent_radius(m.atoms[a].Z) + covalent_radius(m.atoms[b].Z);
      double k = 0.45 * std::exp(-(r * r - r0 * r0) * 0.35);
      k = std::clamp(k, 0.0, 1.0);
      for (int p = 0; p < 3; ++p)
        for (int q = 0; q < 3; ++q) {
          double v = k * d[p] * d[q] / (r * r) + (p == q ? 0.02 * std::min(1.0, k) : 0);
          H(3 * a + p, 3 * a + q) += v;
          H(3 * b + p, 3 * b + q) += v;
          H(3 * a + p, 3 * b + q) -= v;
          H(3 * b + p, 3 * a + q) -= v;
        }
    }
  for (int i = 0; i < 3 * na; ++i) H(i, i) += 0.01;
  return H;
}

double inner(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0;
  for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}
double maxabs(const std::vector<double>& a) {
  double s = 0;
  for (double x : a) s = std::max(s, std::fabs(x));
  return s;
}

std::vector<double> project(const Mat& Q, const std::vector<double>& g) {
  std::vector<double> y(Q.c, 0.0);
  for (int i = 0; i < Q.r; ++i)
    for (int j = 0; j < Q.c; ++j) y[j] += Q(i, j) * g[i];
  return y;
}
std::vector<double> expand(const Mat& Q, const std::vector<double>& y) {
  std::vector<double> x(Q.r, 0.0);
  for (int i = 0; i < Q.r; ++i)
    for (int j = 0; j < Q.c; ++j) x[i] += Q(i, j) * y[j];
  return x;
}

}  // namespace

OptResult optimise(Molecule m, const Level& l, int max_steps, double gconv) {
  OptResult r;
  if (m.natom() < 2) {
    Energy e = single_point(m, l);
    r.converged = true;
    r.mol = m;
    r.E = e.E;
    r.path.push_back({e.E, 0, 0, m.coords()});
    return r;
  }
  Mat H = model_hessian(m);
  double trust = 0.3;
  Energy e;
  auto x = m.coords();
  auto g = gradient(m, l, &e);
  double E = e.E;
  ScfResult guess = e.scf;
  double last = 0;
  int tiny = 0;
  for (int it = 0; it <= max_steps; ++it) {
    r.path.push_back({E, maxabs(g), last, x});
    if (maxabs(g) < gconv) {
      r.converged = true;
      break;
    }
    if (it == max_steps || tiny > 8) break;
    Mat Q = internal_space(m, false);
    Eig eg = eigh(Q.t() * H * Q);
    auto gq = project(Q, g);
    auto gm = project(eg.v, gq);
    int n = static_cast<int>(gm.size());
    // Rational function step: shift lambda solves lambda = sum g^2 / (lambda - w).
    Mat rf(n + 1, n + 1);
    for (int i = 0; i < n; ++i) rf(i, i) = eg.w[i], rf(i, n) = rf(n, i) = gm[i];
    double lam = eigh(rf).w[0];
    std::vector<double> s(n);
    for (int i = 0; i < n; ++i) s[i] = -gm[i] / (eg.w[i] - lam);
    double len = std::sqrt(inner(s, s));
    if (len > trust) {
      for (double& v : s) v *= trust / len;
      len = trust;
    }
    double pred = inner(gm, s);
    for (int i = 0; i < n; ++i) pred += 0.5 * eg.w[i] * s[i] * s[i];
    auto dx = expand(Q, expand(eg.v, s));
    auto xn = x;
    for (std::size_t i = 0; i < x.size(); ++i) xn[i] += dx[i];
    Molecule mn = m;
    mn.set_coords(xn);
    Energy en;
    std::vector<double> gn;
    bool ok = true;
    try {
      gn = gradient(mn, l, &en, &guess);
    } catch (const Error&) {
      ok = false;
    }
    double change = ok ? en.E - E : 1e9;
    if (ok) {
      // BFGS update from the new gradient, skipped when the curvature condition fails.
      std::vector<double> y(g.size());
      for (std::size_t i = 0; i < g.size(); ++i) y[i] = gn[i] - g[i];
      double ys = inner(y, dx);
      if (ys > 1e-10) {
        Mat d(static_cast<int>(dx.size()), 1), yv(static_cast<int>(y.size()), 1);
        d.a = dx;
        yv.a = y;
        Mat Hd = H * d;
        double dHd = dot(d, Hd);
        H += (1 / ys) * (yv * yv.t()) - (1 / dHd) * (Hd * Hd.t());
      }
    }
    if (!ok || change > 1e-7) {
      trust = std::max(1e-4, 0.35 * std::min(trust, len));
      ++tiny;
      continue;
    }
    tiny = 0;
    double ratio = pred < 0 ? change / pred : 1;
    if (ratio > 0.75 && len > 0.8 * trust) trust = std::min(0.8, 2 * trust);
    if (ratio < 0.25) trust = std::max(0.01, 0.5 * trust);
    m = mn;
    x = xn;
    g = gn;
    E = en.E;
    guess = en.scf;
    last = len;
  }
  r.mol = m;
  r.E = E;
  return r;
}

OptResult saddle(Molecule m, const Level& l, int max_steps, double gconv) {
  if (m.natom() < 3) throw Error("a saddle search needs at least three atoms");
  OptResult r;
  Mat H = hessian(m, l);
  Energy e;
  auto x = m.coords();
  auto g = gradient(m, l, &e);
  ScfResult guess = e.scf;
  double trust = 0.2, last = 0;
  for (int it = 0; it <= max_steps; ++it) {
    r.path.push_back({e.E, maxabs(g), last, x});
    if (maxabs(g) < gconv) {
      r.converged = true;
      break;
    }
    if (it == max_steps) break;
    if (it > 0 && it % 5 == 0) H = hessian(m, l);
    Mat Q = internal_space(m, false);
    Eig eg = eigh(Q.t() * H * Q);
    auto gm = project(eg.v, project(Q, g));
    int n = static_cast<int>(gm.size());
    // Partitioned step: uphill along the lowest mode, downhill along the others.
    double up = 0.5 * (eg.w[0] + std::sqrt(eg.w[0] * eg.w[0] + 4 * gm[0] * gm[0]));
    Mat rf(n, n);
    for (int i = 1; i < n; ++i) rf(i - 1, i - 1) = eg.w[i], rf(i - 1, n - 1) = rf(n - 1, i - 1) = gm[i];
    double down = eigh(rf).w[0];
    std::vector<double> s(n);
    for (int i = 0; i < n; ++i) {
      double den = eg.w[i] - (i == 0 ? up : down);
      s[i] = std::fabs(den) < 1e-12 ? 0 : -gm[i] / den;
    }
    double len = std::sqrt(inner(s, s));
    if (len > trust)
      for (double& v : s) v *= trust / len;
    auto dx = expand(Q, expand(eg.v, s));
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += dx[i];
    m.set_coords(x);
    auto gn = gradient(m, l, &e, &guess);
    guess = e.scf;
    // Bofill update keeps an indefinite Hessian.
    int N = static_cast<int>(dx.size());
    Mat d(N, 1), xi(N, 1);
    d.a = dx;
    Mat Hd = H * d;
    for (int i = 0; i < N; ++i) xi(i, 0) = gn[i] - g[i] - Hd(i, 0);
    double dd = dot(d, d), xx = dot(xi, xi), xd = dot(xi, d);
    if (dd > 1e-16 && xx > 1e-16) {
      double phi = 1 - xd * xd / (dd * xx);
      Mat psb = (1 / dd) * (xi * d.t() + d * xi.t()) - (xd / (dd * dd)) * (d * d.t());
      Mat ms(N, N);
      if (std::fabs(xd) > 1e-12) ms = (1 / xd) * (xi * xi.t());
      H += (1 - phi) * ms + phi * psb;
    }
    g = gn;
    last = std::min(len, trust);
  }
  r.mol = m;
  r.E = e.E;
  return r;
}

Modes normal_modes(const Molecule& m, const Mat& H) {
  int na = m.natom(), n = 3 * na;
  Modes out;
  Mat W(n, n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      W(i, j) = H(i, j) / std::sqrt(atomic_mass(m.atoms[i / 3].Z) * atomic_mass(m.atoms[j / 3].Z) * AMU_ME * AMU_ME);
  auto wn = [](double w) { return (w < 0 ? -1 : 1) * std::sqrt(std::fabs(w)) * HARTREE_CM; };
  int nr;
  Mat Q = internal_space(m, true, &nr);
  out.linear = na > 1 && nr == 5;
  {
    // Rayleigh quotients of the rigid motions measure how well the Hessian is translation and rotation invariant.
    Mat R = Mat::identity(n) - Q * Q.t();
    Eig e = eigh(R * W * R);
    for (double w : e.w)
      if (std::fabs(w) > 1e-16) out.residual.push_back(wn(w));
  }
  Eig e = eigh(Q.t() * W * Q);
  Mat V = Q * e.v;
  out.cart = Mat(V.c, n);
  for (int k = 0; k < V.c; ++k) {
    out.cm.push_back(wn(e.w[k]));
    double nn = 0;
    for (int i = 0; i < n; ++i) {
      out.cart(k, i) = V(i, k) / std::sqrt(atomic_mass(m.atoms[i / 3].Z));
      nn += out.cart(k, i) * out.cart(k, i);
    }
    out.reduced.push_back(1 / nn);
    for (int i = 0; i < n; ++i) out.cart(k, i) /= std::sqrt(nn);
  }
  return out;
}

Thermo thermochemistry(const Molecule& m, const Modes& v, double T, double p, int sigma) {
  const double kB = 3.166811563e-6, kSI = 1.380649e-23, hSI = 6.62607015e-34, amu = 1.66053906660e-27;
  if (!(T > 0) || !(p > 0) || sigma < 1) throw Error("thermochemistry needs positive temperature, pressure and symmetry number");
  Thermo t;
  double mass = 0;
  for (auto& a : m.atoms) mass += atomic_mass(a.Z);
  // Translation.
  double q = std::pow(2 * PI * mass * amu * kSI * T / (hSI * hSI), 1.5) * kSI * T / p;
  t.S += kB * (std::log(q) + 2.5);
  t.U += 1.5 * kB * T;
  t.Cv += 1.5 * kB;
  // Electronic degeneracy.
  t.S += kB * std::log(static_cast<double>(m.mult));
  // Rotation.
  if (m.natom() > 1) {
    auto I = inertia(m);
    const double conv = 1 / (2 * AMU_ME * kB);  // rotational temperature = conv / I
    if (v.linear) {
      double th = conv / I[2];
      t.S += kB * (std::log(T / (sigma * th)) + 1);
      t.U += kB * T;
      t.Cv += kB;
    } else {
      double qr = std::sqrt(PI * T * T * T / (conv / I[0] * (conv / I[1]) * (conv / I[2]))) / sigma;
      t.S += kB * (std::log(qr) + 1.5);
      t.U += 1.5 * kB * T;
      t.Cv += 1.5 * kB;
    }
  }
  // Vibration; imaginary modes are left out.
  for (double cm : v.cm) {
    if (cm <= 0) continue;
    double e = cm / HARTREE_CM, x = e / (kB * T);
    t.zpe += 0.5 * e;
    t.U += 0.5 * e + e / std::expm1(x);
    t.S += kB * (x / std::expm1(x) - std::log1p(-std::exp(-x)));
    t.Cv += kB * x * x * std::exp(x) / (std::expm1(x) * std::expm1(x));
  }
  t.H = t.U + kB * T;
  t.G = t.H - T * t.S;
  return t;
}

std::vector<MdFrame> dynamics(Molecule m, const Level& l, int steps, double dt_fs, double T0, unsigned seed) {
  if (steps < 0 || !(dt_fs > 0) || T0 < 0) throw Error("dynamics needs a non-negative step count and a positive time step");
  const double kB = 3.166811563e-6, dt = dt_fs / 0.024188843265857;
  int na = m.natom(), n = 3 * na;
  std::vector<double> v(n, 0.0), mass(n);
  for (int i = 0; i < n; ++i) mass[i] = atomic_mass(m.atoms[i / 3].Z) * AMU_ME;
  if (T0 > 0) {
    // Box-Muller on a fixed generator, so a seed means the same start on every platform.
    std::mt19937_64 rng(seed);
    auto uni = [&] { return (static_cast<double>(rng() >> 11) + 0.5) / 9007199254740992.0; };
    for (int i = 0; i < n; ++i) {
      double radius = std::sqrt(-2 * std::log(uni()));  // the two draws are sequenced
      double angle = 2 * PI * uni();
      v[i] = std::sqrt(kB * T0 / mass[i]) * radius * std::cos(angle);
    }
    // Remove rigid motion, then rescale to the requested kinetic energy.
    Mat Q = internal_space(m, true);
    std::vector<double> w(n);
    for (int i = 0; i < n; ++i) w[i] = v[i] * std::sqrt(mass[i]);
    w = expand(Q, project(Q, w));
    double ke = 0.5 * inner(w, w), want = 0.5 * Q.c * kB * T0;
    for (int i = 0; i < n; ++i) v[i] = w[i] / std::sqrt(mass[i]) * (ke > 0 ? std::sqrt(want / ke) : 0);
  }
  std::vector<MdFrame> out;
  Energy e;
  auto g = gradient(m, l, &e);
  auto x = m.coords();
  for (int s = 0;; ++s) {
    double ke = 0;
    for (int i = 0; i < n; ++i) ke += 0.5 * mass[i] * v[i] * v[i];
    out.push_back({s * dt_fs, e.E, ke, x});
    if (s == steps) break;
    for (int i = 0; i < n; ++i) v[i] -= 0.5 * dt * g[i] / mass[i], x[i] += dt * v[i];
    m.set_coords(x);
    ScfResult guess = e.scf;
    g = gradient(m, l, &e, &guess);
    for (int i = 0; i < n; ++i) v[i] -= 0.5 * dt * g[i] / mass[i];
  }
  return out;
}

}  // namespace orb
