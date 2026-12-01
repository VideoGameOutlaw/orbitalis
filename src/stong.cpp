// STO-nG generator: fits Slater orbitals with Gaussians that share exponents across one shell.
#include <algorithm>
#include <cmath>

#include "orbitalis/basis.hpp"

namespace orb {

namespace {

/// <STO(n,l,zeta=1) | normalised primitive Gaussian of angular momentum l>, by radial quadrature.
/// The substitution r = exp(u) with the trapezoidal rule converges geometrically.
double sto_gto(int n, int l, double alpha) {
  double ns = std::sqrt(std::pow(2.0, 2 * n + 1) / std::tgamma(2.0 * n + 1));
  double ng = std::sqrt(2 * std::pow(2 * alpha, l + 1.5) / std::tgamma(l + 1.5));
  double s = 0;
  const double h = 0.02;
  for (double u = -18; u < 5.5; u += h) {
    double r = std::exp(u);
    s += std::pow(r, n - 1) * std::exp(-r) * std::pow(r, l) * std::exp(-alpha * r * r) * r * r * r;
  }
  return ns * ng * s * h;
}

double gto_gto(int l, double a, double b) { return std::pow(2 * std::sqrt(a * b) / (a + b), l + 1.5); }

struct Solved {
  double ov2;
  std::vector<double> c;
};

Solved best_coeffs(int n, int l, const std::vector<double>& al) {
  int m = static_cast<int>(al.size());
  Mat G(m, m), s(m, 1);
  for (int i = 0; i < m; ++i) {
    s(i, 0) = sto_gto(n, l, al[i]);
    for (int j = 0; j < m; ++j) G(i, j) = gto_gto(l, al[i], al[j]);
  }
  Mat x;
  try {
    x = solve(G, s);
  } catch (const Error&) {
    return {0, std::vector<double>(m, 0.0)};
  }
  double ov2 = dot(x, s);
  Solved r{ov2, x.a};
  for (double& c : r.c) c /= std::sqrt(std::max(ov2, 1e-300));
  return r;
}

}  // namespace

StoFit fit_sto_ng(int ng, const std::vector<std::pair<int, int>>& shells) {
  if (ng < 1 || ng > 6) throw Error("STO-nG fits support 1 to 6 Gaussians");
  if (shells.empty()) throw Error("STO-nG fit needs at least one orbital");
  for (auto [n, l] : shells)
    if (n < 1 || n > 4 || l < 0 || l >= n || l > MAX_L) throw Error("invalid Slater orbital in STO-nG fit");
  // The figure of merit is the squared error of the normalised fit, 2 - 2 <STO|fit>, summed over orbitals.
  auto loss = [&](const std::vector<double>& lg) {
    std::vector<double> al;
    for (double x : lg) al.push_back(std::exp(x));
    for (std::size_t i = 0; i < al.size(); ++i)
      for (std::size_t j = 0; j < i; ++j)
        if (std::fabs(lg[i] - lg[j]) < 0.05) return 1e3;
    double e = 0;
    for (auto [n, l] : shells) e += 2 - 2 * std::sqrt(std::max(0.0, best_coeffs(n, l, al).ov2));
    return e;
  };
  int nmax = 1;
  for (auto [n, l] : shells) nmax = std::max(nmax, n);
  std::vector<double> x(ng);
  double centre = std::log(0.27 / nmax / std::sqrt(nmax));
  for (int i = 0; i < ng; ++i) x[i] = centre + (0.5 * (ng - 1) - i) * 1.5 + 0.35 * (ng - 1);
  // Nelder-Mead with restarts, then Newton steps on a finite-difference Hessian.
  for (int restart = 0; restart < 6; ++restart) {
    std::vector<std::vector<double>> sx{x};
    for (int i = 0; i < ng; ++i) {
      auto y = x;
      y[i] += restart < 3 ? 0.4 : 0.05;
      sx.push_back(y);
    }
    std::vector<double> f;
    for (auto& y : sx) f.push_back(loss(y));
    for (int it = 0; it < 120 * ng; ++it) {
      std::vector<int> o(ng + 1);
      for (int i = 0; i <= ng; ++i) o[i] = i;
      std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return f[a] < f[b]; });
      int w = o[ng];
      if (f[w] - f[o[0]] < 1e-15) break;
      std::vector<double> c(ng, 0.0);
      for (int i = 0; i < ng; ++i)
        for (int k = 0; k < ng; ++k) c[k] += sx[o[i]][k] / ng;
      auto along = [&](double t) {
        std::vector<double> y(ng);
        for (int k = 0; k < ng; ++k) y[k] = c[k] + t * (sx[w][k] - c[k]);
        return y;
      };
      auto y = along(-1);
      double fy = loss(y);
      if (fy < f[o[0]]) {
        auto z = along(-2);
        double fz = loss(z);
        if (fz < fy) y = z, fy = fz;
      } else if (fy >= f[o[ng - 1 < 0 ? 0 : ng - 1]]) {
        auto z = along(fy < f[w] ? -0.5 : 0.5);
        double fz = loss(z);
        if (fz < std::min(fy, f[w])) {
          y = z, fy = fz;
        } else {
          for (int i = 1; i <= ng; ++i) {
            for (int k = 0; k < ng; ++k) sx[o[i]][k] = sx[o[0]][k] + 0.5 * (sx[o[i]][k] - sx[o[0]][k]);
            f[o[i]] = loss(sx[o[i]]);
          }
          continue;
        }
      }
      sx[w] = y;
      f[w] = fy;
    }
    x = sx[std::min_element(f.begin(), f.end()) - f.begin()];
  }
  for (int it = 0; it < 4; ++it) {
    const double h = 2e-3;
    Mat H(ng, ng), g(ng, 1);
    double f0 = loss(x);
    auto at = [&](int i, double di, int j, double dj) {
      auto y = x;
      y[i] += di;
      y[j] += dj;
      return loss(y);
    };
    for (int i = 0; i < ng; ++i) {
      double fp = at(i, h, i, 0), fm = at(i, -h, i, 0);
      g(i, 0) = (fp - fm) / (2 * h);
      H(i, i) = (fp - 2 * f0 + fm) / (h * h);
      for (int j = 0; j < i; ++j)
        H(i, j) = H(j, i) = (at(i, h, j, h) - at(i, h, j, -h) - at(i, -h, j, h) + at(i, -h, j, -h)) / (4 * h * h);
    }
    Mat st = solve(H, g);
    auto y = x;
    for (int i = 0; i < ng; ++i) y[i] -= st(i, 0);
    if (loss(y) <= f0) x = y;
    else break;
  }
  std::sort(x.rbegin(), x.rend());
  StoFit out;
  for (double v : x) out.exp.push_back(std::exp(v));
  for (auto [n, l] : shells) {
    Solved s = best_coeffs(n, l, out.exp);
    out.coef.push_back(s.c);
    out.overlap.push_back(std::sqrt(s.ov2));
  }
  return out;
}

}  // namespace orb
