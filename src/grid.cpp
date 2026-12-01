// Quadrature: octahedral angular rules, Chebyshev radial mapping, Becke partitioning, and basis evaluation.
#include <algorithm>
#include <cmath>

#include "orbitalis/dft.hpp"

namespace orb {

namespace {

struct Orbit {
  int kind;
  double w, x, y;
};
struct RuleData {
  int n, degree;
  std::vector<Orbit> orbits;
};
const std::vector<RuleData>& rules() {
  static const std::vector<RuleData> r = {
#include "lebedev_data.inc"
  };
  return r;
}

AngularRule expand(const RuleData& d) {
  AngularRule r;
  r.degree = d.degree;
  for (const Orbit& o : d.orbits) {
    Vec3 b{};
    switch (o.kind) {
      case 1: b = {1, 0, 0}; break;
      case 2: b = {std::sqrt(0.5), std::sqrt(0.5), 0}; break;
      case 3: b = {std::sqrt(1.0 / 3), std::sqrt(1.0 / 3), std::sqrt(1.0 / 3)}; break;
      case 4: b = {std::sqrt(o.x), std::sqrt(o.x), std::sqrt(1 - 2 * o.x)}; break;
      case 5: b = {std::sqrt(o.x), std::sqrt(1 - o.x), 0}; break;
      default: b = {std::sqrt(o.x), std::sqrt(o.y), std::sqrt(1 - o.x - o.y)};
    }
    std::vector<Vec3> pts;
    static const int perm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (auto& p : perm)
      for (int s = 0; s < 8; ++s) {
        Vec3 v{b[p[0]] * (s & 1 ? -1 : 1), b[p[1]] * (s & 2 ? -1 : 1), b[p[2]] * (s & 4 ? -1 : 1)};
        bool dup = false;
        for (auto& q : pts) dup = dup || norm(q - v) < 1e-9;
        if (!dup) pts.push_back(v);
      }
    for (auto& p : pts) r.x.push_back(p), r.w.push_back(o.w);
  }
  return r;
}

// Gauss-Legendre nodes on [-1, 1].
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
  x.resize(n);
  w.resize(n);
  for (int i = 0; i < n; ++i) {
    double z = std::cos(PI * (i + 0.75) / (n + 0.5)), dp = 1;
    for (int it = 0; it < 100; ++it) {
      double p0 = 1, p1 = z;
      for (int k = 2; k <= n; ++k) {
        double p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k;
        p0 = p1;
        p1 = p2;
      }
      if (n == 1) p0 = 1, p1 = z;
      dp = n * (z * p1 - p0) / (z * z - 1);
      double dz = p1 / dp;
      z -= dz;
      if (std::fabs(dz) < 1e-15) break;
    }
    x[i] = z;
    w[i] = 2 / ((1 - z * z) * dp * dp);
  }
}

const double kBragg[] = {0.5, 0.35, 0.40, 1.45, 1.05, 0.85, 0.70, 0.65, 0.60, 0.50, 0.45};  // angstrom

}  // namespace

std::vector<int> lebedev_sizes() {
  std::vector<int> v;
  for (auto& r : rules()) v.push_back(r.n);
  return v;
}

const AngularRule& lebedev(int n) {
  static const std::vector<AngularRule> all = [] {
    std::vector<AngularRule> v;
    for (auto& d : rules()) v.push_back(expand(d));
    return v;
  }();
  for (auto& r : all)
    if (static_cast<int>(r.x.size()) == n) return r;
  throw Error("no angular rule with " + std::to_string(n) + " points");
}

AngularRule product_rule(int degree) {
  AngularRule r;
  r.degree = degree;
  int nt = degree / 2 + 1, np = degree + 1;
  std::vector<double> x, w;
  gauss_legendre(nt, x, w);
  for (int i = 0; i < nt; ++i)
    for (int k = 0; k < np; ++k) {
      double ph = 2 * PI * k / np, s = std::sqrt(1 - x[i] * x[i]);
      r.x.push_back({s * std::cos(ph), s * std::sin(ph), x[i]});
      r.w.push_back(0.5 * w[i] / np);
    }
  return r;
}

Grid make_grid(const Molecule& m, int nrad, int nang) {
  const AngularRule& ang = lebedev(nang);
  int na = m.natom();
  std::vector<std::vector<Vec3>> px(na);
  std::vector<std::vector<double>> pw(na);
  parallel_for(na, [&](int a) {
    double R = kBragg[m.atoms[a].Z] / BOHR * (m.atoms[a].Z == 1 ? 1.0 : 0.5);
    if (m.atoms[a].ghost) return;
    for (int i = 1; i <= nrad; ++i) {
      double t = i * PI / (nrad + 1), x = std::cos(t);
      double r = R * (1 + x) / (1 - x);
      double wr = PI / (nrad + 1) * std::sin(t) * 2 * R / ((1 - x) * (1 - x)) * r * r * 4 * PI;
      if (r > 40) continue;
      for (std::size_t k = 0; k < ang.x.size(); ++k) {
        Vec3 p = m.atoms[a].x + r * ang.x[k];
        // Becke cell functions with size adjustment.
        double num = 0, den = 0;
        for (int b = 0; b < na; ++b) {
          if (m.atoms[b].ghost) continue;
          double pb = 1, rb = norm(p - m.atoms[b].x);
          for (int c = 0; c < na; ++c) {
            if (c == b || m.atoms[c].ghost) continue;
            double mu = (rb - norm(p - m.atoms[c].x)) / norm(m.atoms[b].x - m.atoms[c].x);
            double chi = kBragg[m.atoms[b].Z] / kBragg[m.atoms[c].Z], u = (chi - 1) / (chi + 1), aa = u / (u * u - 1);
            aa = std::clamp(aa, -0.5, 0.5);
            double nu = mu + aa * (1 - mu * mu);
            for (int q = 0; q < 3; ++q) nu = 0.5 * nu * (3 - nu * nu);
            pb *= 0.5 * (1 - nu);
          }
          den += pb;
          if (b == a) num = pb;
        }
        double w = wr * ang.w[k] * num / den;
        if (w < 1e-16) continue;
        px[a].push_back(p);
        pw[a].push_back(w);
      }
    }
  });
  Grid g;
  for (int a = 0; a < na; ++a)
    for (std::size_t k = 0; k < px[a].size(); ++k) g.x.push_back(px[a][k]), g.w.push_back(pw[a][k]), g.atom.push_back(a);
  return g;
}

Grid make_grid(const Molecule& m, const std::string& level) {
  if (level == "coarse") return make_grid(m, 35, 110);
  if (level == "medium") return make_grid(m, 60, 194);
  if (level == "fine") return make_grid(m, 90, 302);
  throw Error("unknown grid level '" + level + "' (coarse, medium, fine)");
}

void eval_basis(const Basis& b, const Vec3& r, int order, double* out) {
  const int ncomp = order == 0 ? 1 : order == 1 ? 4 : 10, n = b.nbf;
  std::fill(out, out + static_cast<std::size_t>(ncomp) * n, 0.0);
  double cart[10][15];
  for (const Shell& s : b.sh) {
    Vec3 d = r - s.x;
    double r2 = dot(d, d), R0 = 0, R1 = 0, R2 = 0;
    for (std::size_t i = 0; i < s.exp.size(); ++i) {
      double x = s.exp[i] * r2;
      if (x > 60) continue;
      double e = s.coef[i] * std::exp(-x);
      R0 += e;
      R1 -= 2 * s.exp[i] * e;
      R2 += 4 * s.exp[i] * s.exp[i] * e;
    }
    if (R0 == 0 && R1 == 0 && R2 == 0) continue;
    const auto& cl = cart_list(s.l);
    int nc = ncart(s.l);
    double p[3][MAX_L + 1], p1[3][MAX_L + 1], p2[3][MAX_L + 1];
    for (int k = 0; k < 3; ++k) {
      p[k][0] = 1, p1[k][0] = 0, p2[k][0] = 0;
      for (int i = 1; i <= s.l; ++i) {
        p[k][i] = p[k][i - 1] * d[k];
        p1[k][i] = i * p[k][i - 1];
        p2[k][i] = i > 1 ? i * (i - 1) * p[k][i - 2] : 0;
      }
    }
    for (int c = 0; c < nc; ++c) {
      const auto& e = cl[c];
      double P = p[0][e[0]] * p[1][e[1]] * p[2][e[2]];
      cart[0][c] = P * R0;
      if (order < 1) continue;
      double G[3];
      for (int k = 0; k < 3; ++k) {
        int u = (k + 1) % 3, v = (k + 2) % 3;
        G[k] = p1[k][e[k]] * p[u][e[u]] * p[v][e[v]];
        cart[1 + k][c] = G[k] * R0 + P * d[k] * R1;
      }
      if (order < 2) continue;
      int q = 4;
      for (int k = 0; k < 3; ++k)
        for (int l = k; l < 3; ++l, ++q) {
          double H;
          if (k == l) {
            int u = (k + 1) % 3, v = (k + 2) % 3;
            H = p2[k][e[k]] * p[u][e[u]] * p[v][e[v]];
          } else {
            int v = 3 - k - l;
            H = p1[k][e[k]] * p1[l][e[l]] * p[v][e[v]];
          }
          cart[q][c] = H * R0 + (G[k] * d[l] + G[l] * d[k]) * R1 + P * (d[k] * d[l] * R2 + (k == l ? R1 : 0));
        }
    }
    const Mat& t = shell_transform(s.l, s.pure);
    for (int k = 0; k < ncomp; ++k)
      for (int f = 0; f < s.nf; ++f) {
        double v = 0;
        for (int c = 0; c < nc; ++c) v += t(f, c) * cart[k][c];
        out[static_cast<std::size_t>(k) * n + s.off + f] = v;
      }
  }
}

}  // namespace orb
