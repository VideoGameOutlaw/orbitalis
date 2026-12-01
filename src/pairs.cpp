// Shell pairs in the Hermite Gaussian basis and one-electron integrals built from them.
#include <algorithm>
#include <cmath>

#include "orbitalis/integrals.hpp"

namespace orb {

namespace {

constexpr int HL = 22;  // highest Hermite order ever needed

struct HermTables {
  int idx[HL + 1][HL + 1][HL + 1];
  std::vector<std::array<int, 3>> tuv;
  // Recursion R_h = PQ[dir] R_p1 + k R_p2
  std::vector<int> dir, p1, p2, k, sign;
  HermTables() {
    for (int L = 0; L <= HL; ++L)
      for (int t = L; t >= 0; --t)
        for (int u = L - t; u >= 0; --u) {
          int v = L - t - u;
          idx[t][u][v] = static_cast<int>(tuv.size());
          tuv.push_back({t, u, v});
        }
    for (auto& a : tuv) {
      int d = a[0] > 0 ? 0 : a[1] > 0 ? 1 : 2;
      auto b = a;
      dir.push_back(d);
      sign.push_back((a[0] + a[1] + a[2]) % 2 ? -1 : 1);
      if (b[d] == 0) {
        p1.push_back(0), p2.push_back(0), k.push_back(0);
        continue;
      }
      b[d]--;
      p1.push_back(idx[b[0]][b[1]][b[2]]);
      k.push_back(b[d]);
      if (b[d] > 0) {
        b[d]--;
        p2.push_back(idx[b[0]][b[1]][b[2]]);
      } else {
        p2.push_back(0);
      }
    }
  }
};
const HermTables& H() {
  static const HermTables t;
  return t;
}

}  // namespace

int herm_index(int t, int u, int v) { return H().idx[t][u][v]; }

const std::vector<PairDeriv>& first_derivs() {
  static const std::vector<PairDeriv> v = [] {
    std::vector<PairDeriv> d(6);
    for (int k = 0; k < 3; ++k) d[k].a[k] = 1, d[3 + k].b[k] = 1;
    return d;
  }();
  return v;
}
const std::vector<PairDeriv>& second_derivs() {
  static const std::vector<PairDeriv> v = [] {
    std::vector<PairDeriv> d;
    const auto& f = first_derivs();
    for (auto& x : f)
      for (auto& y : f) {
        PairDeriv z;
        for (int k = 0; k < 3; ++k) z.a[k] = x.a[k] + y.a[k], z.b[k] = x.b[k] + y.b[k];
        d.push_back(z);
      }
    return d;
  }();
  return v;
}

namespace {

// One-dimensional Hermite expansion tables E_t^{ij} for one primitive pair and direction, with derivatives.
struct E1 {
  static constexpr int MI = MAX_L + 5, MT = 2 * MI;
  double v[MI][MI][MT];
};

void fill_e(E1& e, int imax, int jmax, double a, double b, double AB) {
  double p = a + b, h = 0.5 / p, PA = -b / p * AB, PB = a / p * AB;
  for (int i = 0; i <= imax; ++i)
    for (int j = 0; j <= jmax; ++j)
      for (int t = 0; t <= imax + jmax + 1; ++t) e.v[i][j][t] = 0;
  e.v[0][0][0] = std::exp(-a * b / p * AB * AB);
  for (int i = 0; i <= imax; ++i) {
    if (i > 0)
      for (int t = 0; t <= i; ++t)
        e.v[i][0][t] = (t ? h * e.v[i - 1][0][t - 1] : 0) + PA * e.v[i - 1][0][t] + (t + 1) * e.v[i - 1][0][t + 1];
    for (int j = 1; j <= jmax; ++j)
      for (int t = 0; t <= i + j; ++t)
        e.v[i][j][t] = (t ? h * e.v[i][j - 1][t - 1] : 0) + PB * e.v[i][j - 1][t] + (t + 1) * e.v[i][j - 1][t + 1];
  }
}

// Derivative with respect to the centre of one Gaussian: 2a (l+1) - l (l-1).
void derive(const E1& in, E1& out, int imax, int jmax, int tmax, double a, double b, bool onA) {
  for (int i = 0; i <= imax; ++i)
    for (int j = 0; j <= jmax; ++j)
      for (int t = 0; t <= tmax; ++t)
        out.v[i][j][t] = onA ? 2 * a * in.v[i + 1][j][t] - (i ? i * in.v[i - 1][j][t] : 0)
                             : 2 * b * in.v[i][j + 1][t] - (j ? j * in.v[i][j - 1][t] : 0);
}

}  // namespace

Pair make_pair(const Shell& A, const Shell& B, const std::vector<PairDeriv>& ders) {
  Pair out;
  out.na = A.nf;
  out.nb = B.nf;
  out.blocks = static_cast<int>(ders.size());
  int extra = 0, maxa = 0, maxb = 0;
  for (auto& d : ders) {
    extra = std::max(extra, d.a[0] + d.a[1] + d.a[2] + d.b[0] + d.b[1] + d.b[2]);
    for (int k = 0; k < 3; ++k) maxa = std::max(maxa, d.a[k]), maxb = std::max(maxb, d.b[k]);
  }
  if (maxa + A.l >= E1::MI - 0 || maxb + B.l >= E1::MI) throw Error("derivative order too high");
  out.L = A.l + B.l + extra;
  const int nh = nherm(out.L);
  const auto &ca = cart_list(A.l), &cb = cart_list(B.l);
  const Mat &ta = shell_transform(A.l, A.pure), &tb = shell_transform(B.l, B.pure);
  const int nca = ncart(A.l), ncb = ncart(B.l), nf = out.nfun();
  std::vector<double> cart(static_cast<std::size_t>(nca) * ncb * nh), half(static_cast<std::size_t>(A.nf) * ncb * nh);
  Vec3 AB = A.x - B.x;
  double r2 = dot(AB, AB);
  // Tables indexed [direction][order on A][order on B]; only the needed ones are filled.
  static thread_local E1 tab[3][5][5];
  for (std::size_t ia = 0; ia < A.exp.size(); ++ia)
    for (std::size_t ib = 0; ib < B.exp.size(); ++ib) {
      double a = A.exp[ia], b = B.exp[ib], p = a + b, c = A.coef[ia] * B.coef[ib];
      double k = std::exp(-a * b / p * r2);
      if (std::fabs(c) * k * std::pow(1 + r2, 0.5 * out.L) < 1e-20) continue;
      PrimPair pp;
      pp.p = p;
      pp.P = (1 / p) * (a * A.x + b * B.x);
      for (int d = 0; d < 3; ++d) {
        fill_e(tab[d][0][0], A.l + maxa, B.l + maxb, a, b, AB[d]);
        int tmax = A.l + B.l + maxa + maxb;
        for (int da = 0; da <= maxa; ++da)
          for (int db = 0; db <= maxb; ++db) {
            if (da == 0 && db == 0) continue;
            if (da > 0) derive(tab[d][da - 1][db], tab[d][da][db], A.l + maxa - da, B.l + maxb - db, tmax, a, b, true);
            else derive(tab[d][da][db - 1], tab[d][da][db], A.l + maxa - da, B.l + maxb - db, tmax, a, b, false);
          }
      }
      pp.E.assign(static_cast<std::size_t>(nf) * nh, 0.0);
      for (int blk = 0; blk < out.blocks; ++blk) {
        const PairDeriv& dv = ders[blk];
        const E1* e[3];
        for (int d = 0; d < 3; ++d) e[d] = &tab[d][dv.a[d]][dv.b[d]];
        std::fill(cart.begin(), cart.end(), 0.0);
        for (int x = 0; x < nca; ++x)
          for (int y = 0; y < ncb; ++y) {
            double* row = cart.data() + (static_cast<std::size_t>(x) * ncb + y) * nh;
            int mt[3];
            for (int d = 0; d < 3; ++d) mt[d] = ca[x][d] + cb[y][d] + dv.a[d] + dv.b[d];
            for (int t = 0; t <= mt[0]; ++t)
              for (int u = 0; u <= mt[1]; ++u) {
                double ex = c * e[0]->v[ca[x][0]][cb[y][0]][t] * e[1]->v[ca[x][1]][cb[y][1]][u];
                if (ex == 0) continue;
                for (int v = 0; v <= mt[2]; ++v) row[H().idx[t][u][v]] = ex * e[2]->v[ca[x][2]][cb[y][2]][v];
              }
          }
        std::fill(half.begin(), half.end(), 0.0);
        gemm(A.nf, ncb * nh, nca, ta.a.data(), cart.data(), half.data());
        for (int x = 0; x < A.nf; ++x)
          gemm(B.nf, nh, ncb, tb.a.data(), half.data() + static_cast<std::size_t>(x) * ncb * nh,
               pp.E.data() + (static_cast<std::size_t>(blk) * A.nf + x) * B.nf * nh);
      }
      pp.Es = pp.E;
      double big = 0;
      for (int f = 0; f < nf; ++f)
        for (int h = 0; h < nh; ++h) {
          pp.Es[static_cast<std::size_t>(f) * nh + h] *= H().sign[h];
          big = std::max(big, std::fabs(pp.E[static_cast<std::size_t>(f) * nh + h]));
        }
      pp.bound = big;
      out.prim.push_back(std::move(pp));
    }
  return out;
}

void hermite_coulomb(int L, double alpha, const Vec3& PQ, double scale, double* R) {
  double F[BOYS_MAX + 1];
  boys(L, alpha * dot(PQ, PQ), F);
  const HermTables& T = H();
  if (L == 0) {
    R[0] = scale * F[0];
    return;
  }
  static thread_local std::vector<double> bufA(nherm(HL)), bufB(nherm(HL));
  double *prev = bufA.data(), *cur = bufB.data();
  double f[BOYS_MAX + 1], x = scale;
  for (int n = 0; n <= L; ++n) {
    f[n] = x * F[n];
    x *= -2 * alpha;
  }
  prev[0] = f[L];
  for (int n = L - 1; n >= 0; --n) {
    double* dst = n == 0 ? R : cur;
    int nh = nherm(L - n);
    dst[0] = f[n];
    for (int h = 1; h < nh; ++h) dst[h] = PQ[T.dir[h]] * prev[T.p1[h]] + T.k[h] * prev[T.p2[h]];
    std::swap(prev, cur);
  }
}

void pair_overlap(const Pair& p, double* out) {
  int nf = p.nfun(), nh = nherm(p.L);
  std::fill(out, out + nf, 0.0);
  for (auto& q : p.prim) {
    double s = std::pow(PI / q.p, 1.5);
    for (int f = 0; f < nf; ++f) out[f] += s * q.E[static_cast<std::size_t>(f) * nh];
  }
}

void pair_moment(const Pair& p, const Vec3& C, const std::array<int, 3>& e, double* out) {
  int nf = p.nfun(), nh = nherm(p.L);
  std::fill(out, out + nf, 0.0);
  for (auto& q : p.prim) {
    double s = std::pow(PI / q.p, 1.5);
    // int x^e Lambda_t is non-zero only for t <= e.
    double m[3][3] = {};
    for (int d = 0; d < 3; ++d) {
      double x = q.P[d] - C[d];
      if (e[d] == 0) m[d][0] = 1;
      if (e[d] == 1) m[d][0] = x, m[d][1] = 1;
      if (e[d] == 2) m[d][0] = x * x + 0.5 / q.p, m[d][1] = 2 * x, m[d][2] = 2;
    }
    for (int t = 0; t <= e[0]; ++t)
      for (int u = 0; u <= e[1]; ++u)
        for (int v = 0; v <= e[2]; ++v) {
          if (t + u + v > p.L) continue;
          double w = s * m[0][t] * m[1][u] * m[2][v];
          int h = H().idx[t][u][v];
          for (int f = 0; f < nf; ++f) out[f] += w * q.E[static_cast<std::size_t>(f) * nh + h];
        }
  }
}

void pair_coulomb(const Pair& p, const Vec3& C, const std::array<int, 3>& dC, double* out) {
  int nf = p.nfun(), nh = nherm(p.L), ex = dC[0] + dC[1] + dC[2];
  std::fill(out, out + nf, 0.0);
  static thread_local std::vector<double> R(nherm(HL));
  for (auto& q : p.prim) {
    hermite_coulomb(p.L + ex, q.p, q.P - C, 2 * PI / q.p * (ex % 2 ? -1.0 : 1.0), R.data());
    for (int h = 0; h < nh; ++h) {
      const auto& t = H().tuv[h];
      double r = R[H().idx[t[0] + dC[0]][t[1] + dC[1]][t[2] + dC[2]]];
      for (int f = 0; f < nf; ++f) out[f] += r * q.E[static_cast<std::size_t>(f) * nh + h];
    }
  }
}

void eri_md(const Pair& bra, const Pair& ket, double* out) {
  const int nb = bra.nfun(), nk = ket.nfun(), hb = nherm(bra.L), hk = nherm(ket.L), L = bra.L + ket.L;
  std::fill(out, out + static_cast<std::size_t>(nb) * nk, 0.0);
  static thread_local std::vector<double> R(nherm(HL)), X, Y;
  // Position of t+tau, u+nu, v+phi for each pair of Hermite indices.
  static thread_local std::vector<std::vector<int>> cache((HL + 1) * (HL + 1));
  auto& sum = cache[static_cast<std::size_t>(bra.L) * (HL + 1) + ket.L];
  if (sum.empty()) {
    sum.resize(static_cast<std::size_t>(hb) * hk);
    for (int i = 0; i < hb; ++i)
      for (int j = 0; j < hk; ++j) {
        const auto &x = H().tuv[i], &y = H().tuv[j];
        sum[static_cast<std::size_t>(i) * hk + j] = H().idx[x[0] + y[0]][x[1] + y[1]][x[2] + y[2]];
      }
  }
  const double pref = 2 * std::pow(PI, 2.5);
  for (auto& p : bra.prim) {
    X.assign(static_cast<std::size_t>(hb) * nk, 0.0);
    bool any = false;
    for (auto& q : ket.prim) {
      double s = pref / (p.p * q.p * std::sqrt(p.p + q.p));
      if (s * p.bound * q.bound < 1e-18) continue;
      any = true;
      hermite_coulomb(L, p.p * q.p / (p.p + q.p), p.P - q.P, s, R.data());
      const double* Es = q.Es.data();
      for (int i = 0; i < hb; ++i) {
        const int* si = sum.data() + static_cast<std::size_t>(i) * hk;
        double* xi = X.data() + static_cast<std::size_t>(i) * nk;
        for (int k = 0; k < nk; ++k) {
          const double* ek = Es + static_cast<std::size_t>(k) * hk;
          double v = 0;
          for (int j = 0; j < hk; ++j) v += R[si[j]] * ek[j];
          xi[k] += v;
        }
      }
    }
    if (!any) continue;
    for (int f = 0; f < nb; ++f) {
      const double* ef = p.E.data() + static_cast<std::size_t>(f) * hb;
      double* of = out + static_cast<std::size_t>(f) * nk;
      for (int i = 0; i < hb; ++i) {
        double e = ef[i];
        if (e == 0) continue;
        const double* xi = X.data() + static_cast<std::size_t>(i) * nk;
        for (int k = 0; k < nk; ++k) of[k] += e * xi[k];
      }
    }
  }
}

}  // namespace orb
