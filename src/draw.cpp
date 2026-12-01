// Cube and SVG output.
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "orbitalis/io.hpp"

namespace orb {

namespace {

std::string fmt(const char* f, double v) {
  char b[64];
  std::snprintf(b, sizeof b, f, v);
  return b;
}
std::string esc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '<') o += "&lt;";
    else if (c == '>') o += "&gt;";
    else if (c == '&') o += "&amp;";
    else if (c == '"') o += "&quot;";
    else o += c;
  }
  return o;
}
std::string head(int w, int h, const std::string& title) {
  return "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 " + std::to_string(w) + " " + std::to_string(h) +
         "\" font-family=\"Georgia, serif\" font-size=\"13\" role=\"img\"><title>" + esc(title) + "</title><rect width=\"" + std::to_string(w) + "\" height=\"" +
         std::to_string(h) + "\" fill=\"#f6f0e0\"/><text x=\"16\" y=\"24\" font-size=\"16\" fill=\"#22304a\">" + esc(title) + "</text>\n";
}
std::string line(double x1, double y1, double x2, double y2, const char* col, double w) {
  return "<line x1=\"" + fmt("%.2f", x1) + "\" y1=\"" + fmt("%.2f", y1) + "\" x2=\"" + fmt("%.2f", x2) + "\" y2=\"" + fmt("%.2f", y2) + "\" stroke=\"" + col +
         "\" stroke-width=\"" + fmt("%.2f", w) + "\"/>\n";
}
std::string text(double x, double y, const std::string& s, const char* anchor = "start", const char* col = "#22304a") {
  return "<text x=\"" + fmt("%.2f", x) + "\" y=\"" + fmt("%.2f", y) + "\" text-anchor=\"" + anchor + "\" fill=\"" + col + "\">" + esc(s) + "</text>\n";
}

double value_at(const System& s, const Mat* C, int col, const Mat* D, const Vec3& p, std::vector<double>& phi) {
  phi.resize(s.bs.nbf);
  eval_basis(s.bs, p, 0, phi.data());
  double v = 0;
  if (C) {
    for (int m = 0; m < s.bs.nbf; ++m) v += phi[m] * (*C)(m, col);
    return v;
  }
  for (int m = 0; m < s.bs.nbf; ++m)
    for (int n = 0; n < s.bs.nbf; ++n) v += phi[m] * phi[n] * (*D)(m, n);
  return v;
}

}  // namespace

std::string cube(const System& s, const Mat* C, int col, const Mat* D, int n, double margin) {
  if (n < 2 || n > 200) throw Error("cube needs 2 to 200 points per side");
  Vec3 lo{1e9, 1e9, 1e9}, hi{-1e9, -1e9, -1e9};
  for (auto& a : s.mol.atoms)
    for (int k = 0; k < 3; ++k) lo[k] = std::min(lo[k], a.x[k] - margin), hi[k] = std::max(hi[k], a.x[k] + margin);
  std::string o = "orbitalis cube\n";
  o += C ? "molecular orbital " + std::to_string(col + 1) + "\n" : "electron density\n";
  char b[128];
  int na = s.mol.natom();
  std::snprintf(b, sizeof b, "%5d %12.6f %12.6f %12.6f\n", C ? -na : na, lo[0], lo[1], lo[2]);
  o += b;
  Vec3 st{};
  for (int k = 0; k < 3; ++k) {
    st[k] = (hi[k] - lo[k]) / (n - 1);
    std::snprintf(b, sizeof b, "%5d %12.6f %12.6f %12.6f\n", n, k == 0 ? st[0] : 0, k == 1 ? st[1] : 0, k == 2 ? st[2] : 0);
    o += b;
  }
  for (auto& a : s.mol.atoms) {
    std::snprintf(b, sizeof b, "%5d %12.6f %12.6f %12.6f %12.6f\n", a.Z, a.charge(), a.x[0], a.x[1], a.x[2]);
    o += b;
  }
  if (C) {
    std::snprintf(b, sizeof b, "%5d%5d\n", 1, col + 1);
    o += b;
  }
  std::vector<std::vector<double>> plane(n, std::vector<double>(static_cast<std::size_t>(n) * n));
  parallel_for(n, [&](int i) {
    std::vector<double> phi;
    for (int j = 0; j < n; ++j)
      for (int k = 0; k < n; ++k)
        plane[i][static_cast<std::size_t>(j) * n + k] = value_at(s, C, col, D, {lo[0] + i * st[0], lo[1] + j * st[1], lo[2] + k * st[2]}, phi);
  });
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      for (int k = 0; k < n; ++k) {
        std::snprintf(b, sizeof b, " %12.5E", plane[i][static_cast<std::size_t>(j) * n + k]);
        o += b;
        if (k % 6 == 5 || k == n - 1) o += "\n";
      }
  return o;
}

std::string contour_svg(const System& s, const Mat* C, int col, const Mat* D, const std::string& title) {
  // Plane through the molecule: the two principal axes of least inertia; a linear molecule picks any normal.
  Mat ax = Mat::identity(3);
  Vec3 c = s.mol.centre_of_mass();
  if (s.mol.natom() > 1) inertia(s.mol, &ax);
  Vec3 u{ax(0, 0), ax(1, 0), ax(2, 0)}, v{ax(0, 1), ax(1, 1), ax(2, 1)};
  if (s.mol.natom() == 1) u = {0, 0, 1}, v = {1, 0, 0};
  // An orbital with a node in this plane is drawn in the perpendicular one instead.
  const int n = 121, W = 520, H = 560;
  double ext = 3.5;
  for (auto& a : s.mol.atoms) ext = std::max({ext, std::fabs(dot(a.x - c, u)) + 3.5, std::fabs(dot(a.x - c, v)) + 3.5});
  std::vector<double> f(static_cast<std::size_t>(n) * n);
  auto sample = [&] {
    parallel_for(n, [&](int i) {
      std::vector<double> phi;
      for (int j = 0; j < n; ++j) {
        double x = ext * (2.0 * j / (n - 1) - 1), y = ext * (1 - 2.0 * i / (n - 1));
        f[static_cast<std::size_t>(i) * n + j] = value_at(s, C, col, D, c + x * u + y * v, phi);
      }
    });
    double m = 0;
    for (double x : f) m = std::max(m, std::fabs(x));
    return m;
  };
  std::string note = "principal plane";
  if (sample() < 5e-3) {
    v = cross(u, v);
    note = "perpendicular plane";
    sample();
  }
  double sc = (W - 40) / (2 * ext);
  auto X = [&](double x) { return W / 2.0 + x * sc; };
  auto Y = [&](double y) { return 40 + (W - 40) / 2.0 - y * sc; };
  std::string o = head(W, H, title);
  std::vector<double> lv;
  if (C) {
    for (double x : {0.02, 0.04, 0.08, 0.16, 0.32}) lv.push_back(x), lv.push_back(-x);
  } else {
    for (double x : {0.002, 0.01, 0.03, 0.08, 0.2, 0.5, 1.2}) lv.push_back(x);
  }
  for (double L : lv) {
    std::string d;
    for (int i = 0; i + 1 < n; ++i)
      for (int j = 0; j + 1 < n; ++j) {
        double q[4] = {f[static_cast<std::size_t>(i) * n + j], f[static_cast<std::size_t>(i) * n + j + 1], f[static_cast<std::size_t>(i + 1) * n + j + 1],
                       f[static_cast<std::size_t>(i + 1) * n + j]};
        static const int px[4] = {0, 1, 1, 0}, py[4] = {0, 0, 1, 1};
        double hx[4], hy[4];
        int m = 0;
        for (int e = 0; e < 4; ++e) {
          int g = (e + 1) % 4;
          if ((q[e] < L) == (q[g] < L)) continue;
          double t = (L - q[e]) / (q[g] - q[e]);
          hx[m] = j + px[e] + t * (px[g] - px[e]);
          hy[m++] = i + py[e] + t * (py[g] - py[e]);
        }
        for (int k = 0; k + 1 < m; k += 2)
          d += "M" + fmt("%.1f", X(ext * (2 * hx[k] / (n - 1) - 1))) + " " + fmt("%.1f", Y(ext * (1 - 2 * hy[k] / (n - 1)))) + "L" +
               fmt("%.1f", X(ext * (2 * hx[k + 1] / (n - 1) - 1))) + " " + fmt("%.1f", Y(ext * (1 - 2 * hy[k + 1] / (n - 1))));
      }
    if (!d.empty())
      o += "<path d=\"" + d + "\" fill=\"none\" stroke=\"" + (L < 0 ? "#a3342f\" stroke-dasharray=\"4 2" : "#22304a") + "\" stroke-width=\"1.1\"/>\n";
  }
  for (auto& a : s.mol.atoms) {
    double x = X(dot(a.x - c, u)), y = Y(dot(a.x - c, v));
    o += "<circle cx=\"" + fmt("%.1f", x) + "\" cy=\"" + fmt("%.1f", y) + "\" r=\"3\" fill=\"#22304a\"/>" + text(x + 6, y - 6, symbol(a.Z));
  }
  o += text(16, H - 14, note + (C ? "; solid positive, dashed negative" : "; contours 0.002 to 1.2 e/bohr^3"));
  return o + "</svg>\n";
}

std::string levels_svg(const ScfResult& r, const std::string& title) {
  const int W = 420, H = 560;
  std::string o = head(W, H, title);
  bool open = r.ref == Ref::UHF;
  double lo = -1.6, hi = 1.2;
  auto Y = [&](double e) { return 60 + (hi - std::clamp(e, lo, hi)) / (hi - lo) * (H - 110); };
  for (int k = -3; k <= 2; ++k) {
    double e = 0.5 * k;
    o += line(58, Y(e), W - 20, Y(e), "#cdbf9c", 0.7) + text(50, Y(e) + 4, fmt("%.1f", e), "end");
  }
  for (int sp = 0; sp < (open ? 2 : 1); ++sp) {
    auto& e = sp ? r.eb : r.ea;
    int occ = sp ? r.nb : r.na;
    double x = open ? 110 + 150 * sp : 180;
    for (std::size_t i = 0; i < e.size(); ++i) {
      if (e[i] < lo || e[i] > hi) continue;
      bool f = static_cast<int>(i) < occ;
      o += line(x, Y(e[i]), x + 90, Y(e[i]), f ? "#22304a" : "#a3342f", f ? 2.4 : 1.2);
    }
    o += text(x + 45, H - 18, open ? (sp ? "beta" : "alpha") : "orbitals", "middle");
  }
  o += text(16, 46, "orbital energy / hartree; heavy lines occupied");
  return o + "</svg>\n";
}

std::string convergence_svg(const ScfResult& r, const std::string& title) {
  const int W = 520, H = 360;
  std::string o = head(W, H, title);
  int n = static_cast<int>(r.log.size());
  auto X = [&](double i) { return 60 + i * (W - 90) / std::max(1, n - 1); };
  auto Y = [&](double lg) { return 50 + (1 - (std::clamp(lg, -12.0, 2.0) + 12) / 14) * (H - 100); };
  for (int k = -12; k <= 2; k += 2) o += line(60, Y(k), W - 30, Y(k), "#cdbf9c", 0.6) + text(54, Y(k) + 4, "1e" + std::to_string(k), "end");
  for (int i = 0; i + 1 < n; ++i) {
    o += line(X(i), Y(std::log10(r.log[i].err + 1e-16)), X(i + 1), Y(std::log10(r.log[i + 1].err + 1e-16)), "#22304a", 1.8);
    if (i > 0)
      o += line(X(i), Y(std::log10(std::fabs(r.log[i].dE) + 1e-16)), X(i + 1), Y(std::log10(std::fabs(r.log[i + 1].dE) + 1e-16)), "#a3342f", 1.4);
  }
  o += text(W / 2.0, H - 14, "iteration (blue: commutator, red: energy change)", "middle");
  return o + "</svg>\n";
}

std::string curves_svg(const std::vector<Curve>& c, const std::string& title, const std::string& xl) {
  const int W = 560, H = 420;
  static const char* cols[] = {"#22304a", "#a3342f", "#3f6b4f", "#8a5a14", "#5b3a78", "#2f6f80"};
  double x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300;
  for (auto& k : c)
    for (std::size_t i = 0; i < k.x.size(); ++i) {
      if (!std::isfinite(k.y[i])) continue;
      x0 = std::min(x0, k.x[i]), x1 = std::max(x1, k.x[i]), y0 = std::min(y0, k.y[i]), y1 = std::max(y1, k.y[i]);
    }
  if (!(x1 > x0)) x0 -= 1, x1 += 1;
  if (!(y1 > y0)) y0 -= 1, y1 += 1;
  auto X = [&](double x) { return 80 + (x - x0) / (x1 - x0) * (W - 110); };
  auto Y = [&](double y) { return 50 + (y1 - y) / (y1 - y0) * (H - 110); };
  std::string o = head(W, H, title);
  for (int k = 0; k <= 4; ++k) {
    double y = y0 + k * (y1 - y0) / 4, x = x0 + k * (x1 - x0) / 4;
    o += line(80, Y(y), W - 30, Y(y), "#cdbf9c", 0.6) + text(74, Y(y) + 4, fmt("%.3f", y), "end") + text(X(x), H - 42, fmt("%.2f", x), "middle");
  }
  for (std::size_t k = 0; k < c.size(); ++k) {
    std::string d;
    bool pen = false;
    for (std::size_t i = 0; i < c[k].x.size(); ++i) {
      if (!std::isfinite(c[k].y[i])) {
        pen = false;
        continue;
      }
      d += (pen ? "L" : "M") + fmt("%.1f", X(c[k].x[i])) + " " + fmt("%.1f", Y(c[k].y[i]));
      pen = true;
    }
    o += "<path d=\"" + d + "\" fill=\"none\" stroke=\"" + cols[k % 6] + "\" stroke-width=\"2\"/>\n";
    o += text(W - 36, 66 + 18.0 * static_cast<double>(k), c[k].name, "end", cols[k % 6]);
  }
  o += text(W / 2.0, H - 14, xl, "middle");
  return o + "</svg>\n";
}

}  // namespace orb
