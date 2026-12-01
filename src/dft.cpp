// Exchange-correlation energy, potential matrix and gradient by numerical quadrature.
#include <algorithm>
#include <cmath>

#include "orbitalis/dft.hpp"

namespace orb {

namespace {
constexpr int BATCH = 64;

struct Batch {
  int from, count;
};
std::vector<Batch> batches(const Grid& g) {
  std::vector<Batch> v;
  int n = static_cast<int>(g.x.size());
  for (int i = 0; i < n; i += BATCH) v.push_back({i, std::min(BATCH, n - i)});
  return v;
}

/// phi[k] is (points x nbf) for each derivative component.
void fill_phi(const Basis& b, const Grid& g, const Batch& bt, int order, std::vector<Mat>& phi) {
  int nc = order == 0 ? 1 : order == 1 ? 4 : 10;
  phi.assign(nc, Mat(bt.count, b.nbf));
  std::vector<double> buf(static_cast<std::size_t>(nc) * b.nbf);
  for (int p = 0; p < bt.count; ++p) {
    eval_basis(b, g.x[bt.from + p], order, buf.data());
    for (int k = 0; k < nc; ++k) std::copy(buf.begin() + static_cast<long>(k) * b.nbf, buf.begin() + static_cast<long>(k + 1) * b.nbf, phi[k].row(p));
  }
}

struct Dens {
  Mat X;  // phi D
  std::vector<double> r;
  std::array<std::vector<double>, 3> g;
};
Dens density_on(const std::vector<Mat>& phi, const Mat& D, bool grad) {
  Dens d;
  d.X = phi[0] * D;
  int n = phi[0].r, nb = phi[0].c;
  d.r.assign(n, 0.0);
  for (int p = 0; p < n; ++p)
    for (int m = 0; m < nb; ++m) d.r[p] += d.X(p, m) * phi[0](p, m);
  if (grad)
    for (int k = 0; k < 3; ++k) {
      d.g[k].assign(n, 0.0);
      for (int p = 0; p < n; ++p)
        for (int m = 0; m < nb; ++m) d.g[k][p] += 2 * d.X(p, m) * phi[1 + k](p, m);
    }
  return d;
}

struct Local {
  XcPoint x;
  double ga[3] = {}, gb[3] = {};  // 2 v_aa grad a + v_ab grad b, and the beta analogue
};
bool local(const Functional& f, const Dens& a, const Dens& b, int p, bool gga, Local& l) {
  double ra = a.r[p], rb = b.r[p];
  if (ra + rb < 1e-11) return false;
  double s[3] = {};
  if (gga)
    for (int k = 0; k < 3; ++k) {
      s[0] += a.g[k][p] * a.g[k][p];
      s[1] += a.g[k][p] * b.g[k][p];
      s[2] += b.g[k][p] * b.g[k][p];
    }
  l.x = eval_xc(f, ra, rb, s[0], s[1], s[2]);
  // An empty spin channel carries no potential.
  if (ra < 1e-12) l.x.vra = l.x.vaa = 0;
  if (rb < 1e-12) l.x.vrb = l.x.vbb = 0;
  if (gga)
    for (int k = 0; k < 3; ++k) {
      l.ga[k] = 2 * l.x.vaa * a.g[k][p] + l.x.vab * b.g[k][p];
      l.gb[k] = 2 * l.x.vbb * b.g[k][p] + l.x.vab * a.g[k][p];
    }
  return true;
}
}  // namespace

XcResult build_xc(const Basis& b, const Grid& g, const Functional& f, const Mat& Da, const Mat& Db, bool restricted) {
  auto bt = batches(g);
  const int nb = b.nbf, groups = 16;
  bool gga = f.gga();
  std::vector<XcResult> part(groups);
  parallel_for(groups, [&](int gr) {
    XcResult& R = part[gr];
    R.Va = Mat(nb, nb);
    R.Vb = Mat(nb, nb);
    std::vector<Mat> phi;
    for (std::size_t q = gr; q < bt.size(); q += groups) {
      fill_phi(b, g, bt[q], gga ? 1 : 0, phi);
      Dens a = density_on(phi, Da, gga), c = restricted ? a : density_on(phi, Db, gga);
      Mat Ya(bt[q].count, nb), Yb(restricted ? 0 : bt[q].count, nb);
      for (int p = 0; p < bt[q].count; ++p) {
        Local l;
        if (!local(f, a, c, p, gga, l)) continue;
        double w = g.w[bt[q].from + p];
        R.E += w * l.x.e;
        R.nelec += w * (a.r[p] + c.r[p]);
        for (int m = 0; m < nb; ++m) {
          double ya = 0.5 * l.x.vra * phi[0](p, m), yb = 0.5 * l.x.vrb * phi[0](p, m);
          if (gga)
            for (int k = 0; k < 3; ++k) ya += l.ga[k] * phi[1 + k](p, m), yb += l.gb[k] * phi[1 + k](p, m);
          Ya(p, m) = w * ya;
          if (!restricted) Yb(p, m) = w * yb;
        }
      }
      Mat ft = phi[0].t();
      gemm(nb, nb, bt[q].count, ft.a.data(), Ya.a.data(), R.Va.a.data());
      if (!restricted) gemm(nb, nb, bt[q].count, ft.a.data(), Yb.a.data(), R.Vb.a.data());
    }
  });
  XcResult r;
  r.Va = Mat(nb, nb);
  r.Vb = Mat(nb, nb);
  for (auto& p : part) {
    r.E += p.E;
    r.nelec += p.nelec;
    r.Va += p.Va;
    r.Vb += p.Vb;
  }
  r.Va = r.Va + r.Va.t();
  r.Vb = restricted ? r.Va : r.Vb + r.Vb.t();
  return r;
}

std::vector<double> xc_gradient(const Basis& b, int natom, const Grid& g, const Functional& f, const Mat& Da, const Mat& Db) {
  auto bt = batches(g);
  const int nb = b.nbf, groups = 16;
  bool gga = f.gga();
  std::vector<std::vector<double>> part(groups, std::vector<double>(3 * natom, 0.0));
  static const int HX[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};
  parallel_for(groups, [&](int gr) {
    std::vector<Mat> phi;
    for (std::size_t q = gr; q < bt.size(); q += groups) {
      fill_phi(b, g, bt[q], gga ? 2 : 1, phi);
      Dens a = density_on(phi, Da, gga), c = density_on(phi, Db, gga);
      std::array<Mat, 3> Ga, Gb;  // (grad phi) D
      if (gga)
        for (int k = 0; k < 3; ++k) Ga[k] = phi[1 + k] * Da, Gb[k] = phi[1 + k] * Db;
      for (int p = 0; p < bt[q].count; ++p) {
        Local l;
        if (!local(f, a, c, p, gga, l)) continue;
        double w = -2 * g.w[bt[q].from + p];
        for (int m = 0; m < nb; ++m) {
          int at = b.bf_atom[m];
          if (at < 0) continue;
          for (int x = 0; x < 3; ++x) {
            double v = phi[1 + x](p, m) * (l.x.vra * a.X(p, m) + l.x.vrb * c.X(p, m));
            if (gga)
              for (int k = 0; k < 3; ++k) {
                double h = phi[HX[x][k]](p, m), gx = phi[1 + x](p, m);
                v += l.ga[k] * (h * a.X(p, m) + gx * Ga[k](p, m)) + l.gb[k] * (h * c.X(p, m) + gx * Gb[k](p, m));
              }
            part[gr][3 * at + x] += w * v;
          }
        }
      }
    }
  });
  std::vector<double> out(3 * natom, 0.0);
  for (auto& p : part)
    for (std::size_t i = 0; i < out.size(); ++i) out[i] += p[i];
  return out;
}

}  // namespace orb
