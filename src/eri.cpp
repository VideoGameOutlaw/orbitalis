// Two-electron integral driver, Schwarz screening, Fock-matrix digestion and the Rys quadrature route.
#include <algorithm>
#include <cmath>

#include "orbitalis/integrals.hpp"

namespace orb {

namespace {
std::vector<Pair> all_pairs(const Basis& b) {
  int n = static_cast<int>(b.sh.size());
  std::vector<Pair> p(Eri::ij(n, 0));
  parallel_for(n, [&](int i) {
    for (int j = 0; j <= i; ++j) p[Eri::ij(i, j)] = make_pair(b.sh[i], b.sh[j]);
  });
  return p;
}
double self_bound(const Pair& p) {
  int n = p.nfun();
  std::vector<double> t(static_cast<std::size_t>(n) * n);
  eri_md(p, p, t.data());
  double m = 0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(t[static_cast<std::size_t>(i) * n + i]));
  return std::sqrt(m);
}
}  // namespace

Mat schwarz(const Basis& b) {
  int n = static_cast<int>(b.sh.size());
  Mat q(n, n);
  parallel_for(n, [&](int i) {
    for (int j = 0; j <= i; ++j) q(i, j) = q(j, i) = self_bound(make_pair(b.sh[i], b.sh[j]));
  });
  return q;
}

Eri compute_eri(const Basis& b, double threshold, bool use_rys) {
  if (b.nbf > 160) throw Error("more than 160 basis functions; integrals are kept in memory");
  Eri g;
  g.n = b.nbf;
  std::size_t np = Eri::ij(b.nbf, 0);
  g.v.assign(np * (np + 1) / 2, 0.0);
  std::vector<Pair> pairs = all_pairs(b);
  std::vector<double> Q(pairs.size());
  parallel_for(static_cast<int>(pairs.size()), [&](int i) { Q[i] = self_bound(pairs[i]); });
  int n = static_cast<int>(b.sh.size());
  std::vector<std::size_t> done(pairs.size()), skipped(pairs.size());
  // Largest pairs first so the dynamic schedule balances; every task writes to its own integrals.
  std::vector<std::pair<int, int>> list;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j <= i; ++j) list.push_back({i, j});
  std::reverse(list.begin(), list.end());
  parallel_for(static_cast<int>(list.size()), [&](int task) {
    auto [i, j] = list[task];
    std::size_t pij = Eri::ij(i, j);
    const Shell &A = b.sh[i], &B = b.sh[j];
    std::vector<double> buf;
    for (int k = 0; k <= i; ++k)
      for (int l = 0; l <= (k == i ? j : k); ++l) {
        std::size_t pkl = Eri::ij(k, l);
        if (Q[pij] * Q[pkl] < threshold) {
          ++skipped[pij];
          continue;
        }
        ++done[pij];
        const Shell &C = b.sh[k], &D = b.sh[l];
        buf.resize(static_cast<std::size_t>(A.nf) * B.nf * C.nf * D.nf);
        if (use_rys) eri_rys(A, B, C, D, buf.data());
        else eri_md(pairs[pij], pairs[pkl], buf.data());
        std::size_t q = 0;
        for (int x = A.off; x < A.off + A.nf; ++x)
          for (int y = B.off; y < B.off + B.nf; ++y)
            for (int z = C.off; z < C.off + C.nf; ++z)
              for (int w = D.off; w < D.off + D.nf; ++w, ++q) {
                if (x < y || z < w) continue;
                // When i == k the order of xy and zw is not implied by the shell order, so both are stored canonically.
                g.v[Eri::ij(Eri::ij(x, y), Eri::ij(z, w))] = buf[q];
              }
      }
  });
  for (std::size_t p = 0; p < pairs.size(); ++p) g.computed += done[p], g.screened += skipped[p];
  return g;
}

void build_jk(const Eri& g, const std::vector<const Mat*>& Ds, std::vector<Mat>& J, std::vector<Mat>& K) {
  const int n = g.n, nd = static_cast<int>(Ds.size());
  // Fixed chunks with private accumulators keep the floating-point summation order independent of timing.
  const int chunks = n < 12 ? 1 : 16;
  std::vector<std::vector<Mat>> Jc(chunks), Kc(chunks);
  parallel_for(chunks, [&](int ch) {
    auto &j = Jc[ch], &k = Kc[ch];
    j.assign(nd, Mat(n, n));
    k.assign(nd, Mat(n, n));
    for (int p = ch; p < n; p += chunks)
      for (int q = 0; q <= p; ++q) {
        std::size_t pq = Eri::ij(p, q);
        const double* v = g.v.data() + pq * (pq + 1) / 2;
        for (int r = 0; r <= p; ++r) {
          int smax = r == p ? q : r;
          std::size_t rs0 = Eri::ij(r, 0);
          for (int d = 0; d < nd; ++d) {
            const Mat& D = *Ds[d];
            double *Jpq = &j[d](p, q), *Jr = j[d].row(r);
            double *Kp = k[d].row(p), *Kq = k[d].row(q);
            const double *Dp = D.row(p), *Dq = D.row(q), *Dr = D.row(r);
            double dpq = D(p, q) * (p == q ? 1.0 : 2.0), sumJ = 0, kpr = 0, kqr = 0;
            double fr = p == q ? 0.5 : 1.0;
            for (int s = 0; s <= smax; ++s) {
              double x = v[rs0 + s];
              if (x == 0) continue;
              if (r == s) x *= 0.5;
              bool diag = p == r && q == s;
              double y = diag ? 0.5 * x : x;
              sumJ += 2 * y * Dr[s];
              Jr[s] += (r == s ? 2 : 1) * y * dpq;
              y *= fr;
              kpr += y * Dq[s];
              kqr += y * Dp[s];
              Kp[s] += y * Dq[r];
              Kq[s] += y * Dp[r];
            }
            *Jpq += sumJ;
            Kp[r] += kpr;
            Kq[r] += kqr;
          }
        }
      }
  });
  J.assign(nd, Mat(n, n));
  K.assign(nd, Mat(n, n));
  for (int d = 0; d < nd; ++d) {
    Mat &j = J[d], &k = K[d];
    for (int ch = 0; ch < chunks; ++ch) j += Jc[ch][d], k += Kc[ch][d];
    for (int p = 0; p < n; ++p)
      for (int q = 0; q <= p; ++q) {
        double x = p == q ? j(p, p) : j(p, q) + j(q, p);
        j(p, q) = j(q, p) = x;
        double y = k(p, q) + k(q, p);
        k(p, q) = k(q, p) = y;
      }
  }
}

// ---------------------------------------------------------------------------------------------
// Rys quadrature. The orthogonal polynomials for the weight exp(-T t^2) on [0,1] in the variable t^2
// are built by the Stieltjes procedure on a fine Gauss-Legendre discretisation, which is stable for
// every order needed here, and the rule follows from the Jacobi matrix (Golub-Welsch).

namespace {
struct GL {
  std::vector<double> x, w;
  explicit GL(int n) : x(n), w(n) {
    for (int i = 0; i < n; ++i) {
      double z = std::cos(PI * (i + 0.75) / (n + 0.5)), dp = 1;
      for (int it = 0; it < 100; ++it) {
        double p0 = 1, p1 = z;
        for (int k = 2; k <= n; ++k) {
          double p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k;
          p0 = p1;
          p1 = p2;
        }
        dp = n * (z * p1 - p0) / (z * z - 1);
        double dz = p1 / dp;
        z -= dz;
        if (std::fabs(dz) < 1e-16) break;
      }
      x[i] = 0.5 * (1 - z);
      w[i] = 1.0 / ((1 - z * z) * dp * dp);
    }
  }
};
}  // namespace

void rys_rule(int n, double T, double* t2, double* w) {
  static const GL gl(80);
  const int m = static_cast<int>(gl.x.size());
  double hi = std::min(1.0, T > 0 ? std::sqrt(60.0 / T) : 1.0);
  std::vector<double> x(m), mu(m), p0(m, 0.0), p1(m, 1.0);
  for (int i = 0; i < m; ++i) {
    double t = hi * gl.x[i];
    x[i] = t * t;
    mu[i] = hi * gl.w[i] * std::exp(-T * t * t);
  }
  Mat Jm(n, n);
  double n0 = 0, prev = 1;
  for (int i = 0; i < m; ++i) n0 += mu[i];
  double nn = n0;
  for (int k = 0; k < n; ++k) {
    double a = 0;
    for (int i = 0; i < m; ++i) a += mu[i] * x[i] * p1[i] * p1[i];
    a /= nn;
    Jm(k, k) = a;
    double b = k > 0 ? nn / prev : 0;
    double next = 0;
    for (int i = 0; i < m; ++i) {
      double y = (x[i] - a) * p1[i] - b * p0[i];
      p0[i] = p1[i];
      p1[i] = y;
      next += mu[i] * y * y;
    }
    if (k + 1 < n) Jm(k, k + 1) = Jm(k + 1, k) = std::sqrt(next / nn);
    prev = nn;
    nn = next;
  }
  Eig e = eigh(Jm);
  for (int k = 0; k < n; ++k) {
    t2[k] = e.w[k];
    w[k] = n0 * e.v(0, k) * e.v(0, k);
  }
}

void eri_rys(const Shell& a, const Shell& b, const Shell& c, const Shell& d, double* out) {
  const int la = a.l, lb = b.l, lc = c.l, ld = d.l, nr = (la + lb + lc + ld) / 2 + 1;
  const int n1 = ncart(la), n2 = ncart(lb), n3 = ncart(lc), n4 = ncart(ld);
  std::vector<double> cart(static_cast<std::size_t>(n1) * n2 * n3 * n4, 0.0);
  constexpr int M = 2 * MAX_L + 1;
  // I[direction][i][j][k][l] for one root
  static thread_local double I[3][MAX_L + 1][MAX_L + 1][MAX_L + 1][MAX_L + 1];
  double G[M][M];
  double t2[16], w[16];
  Vec3 AB = a.x - b.x, CD = c.x - d.x;
  double rab = dot(AB, AB), rcd = dot(CD, CD);
  auto binom = [](int n, int k) {
    double r = 1;
    for (int i = 1; i <= k; ++i) r = r * (n - k + i) / i;
    return r;
  };
  for (std::size_t ia = 0; ia < a.exp.size(); ++ia)
    for (std::size_t ib = 0; ib < b.exp.size(); ++ib)
      for (std::size_t ic = 0; ic < c.exp.size(); ++ic)
        for (std::size_t id = 0; id < d.exp.size(); ++id) {
          double p = a.exp[ia] + b.exp[ib], q = c.exp[ic] + d.exp[id];
          double K = std::exp(-a.exp[ia] * b.exp[ib] / p * rab - c.exp[ic] * d.exp[id] / q * rcd);
          double pre = a.coef[ia] * b.coef[ib] * c.coef[ic] * d.coef[id] * K * 2 * std::pow(PI, 2.5) / (p * q * std::sqrt(p + q));
          Vec3 P = (1 / p) * (a.exp[ia] * a.x + b.exp[ib] * b.x), Q = (1 / q) * (c.exp[ic] * c.x + d.exp[id] * d.x);
          Vec3 PQ = P - Q;
          double rho = p * q / (p + q);
          rys_rule(nr, rho * dot(PQ, PQ), t2, w);
          for (int r = 0; r < nr; ++r) {
            double u = t2[r], B00 = 0.5 * u / (p + q), B10 = 0.5 / p * (1 - u * q / (p + q)), B01 = 0.5 / q * (1 - u * p / (p + q));
            for (int x = 0; x < 3; ++x) {
              double C0 = P[x] - a.x[x] - q / (p + q) * u * PQ[x], D0 = Q[x] - c.x[x] + p / (p + q) * u * PQ[x];
              int N = la + lb, S = lc + ld;
              for (int n = 0; n <= N; ++n)
                for (int m = 0; m <= S; ++m) {
                  if (n == 0 && m == 0) G[0][0] = 1;
                  else if (m == 0) G[n][0] = C0 * G[n - 1][0] + (n > 1 ? (n - 1) * B10 * G[n - 2][0] : 0);
                  else
                    G[n][m] = D0 * G[n][m - 1] + (m > 1 ? (m - 1) * B01 * G[n][m - 2] : 0) + (n > 0 ? n * B00 * G[n - 1][m - 1] : 0);
                }
              // Horizontal transfer in closed form: (x-B)^j = sum C(j,s) (x-A)^s (A-B)^(j-s).
              for (int i = 0; i <= la; ++i)
                for (int j = 0; j <= lb; ++j)
                  for (int k = 0; k <= lc; ++k)
                    for (int l = 0; l <= ld; ++l) {
                      double v = 0;
                      for (int s = 0; s <= j; ++s)
                        for (int t = 0; t <= l; ++t)
                          v += binom(j, s) * std::pow(AB[x], j - s) * binom(l, t) * std::pow(CD[x], l - t) * G[i + s][k + t];
                      I[x][i][j][k][l] = v;
                    }
            }
            std::size_t o = 0;
            for (auto& e1 : cart_list(la))
              for (auto& e2 : cart_list(lb))
                for (auto& e3 : cart_list(lc))
                  for (auto& e4 : cart_list(ld))
                    cart[o++] += pre * w[r] * I[0][e1[0]][e2[0]][e3[0]][e4[0]] * I[1][e1[1]][e2[1]][e3[1]][e4[1]] *
                                 I[2][e1[2]][e2[2]][e3[2]][e4[2]];
          }
        }
  // Transform each index in turn; the newest index moves to the back.
  std::vector<double> cur = cart;
  int dims[4] = {n1, n2, n3, n4};
  const Shell* s[4] = {&a, &b, &c, &d};
  for (int k = 0; k < 4; ++k) {
    const Mat& t = shell_transform(s[k]->l, s[k]->pure);
    std::size_t rest = cur.size() / dims[k];
    std::vector<double> nx(rest * t.r, 0.0);
    for (int f = 0; f < t.r; ++f)
      for (int x = 0; x < dims[k]; ++x) {
        double v = t(f, x);
        if (v == 0) continue;
        for (std::size_t y = 0; y < rest; ++y) nx[y * t.r + f] += v * cur[x * rest + y];
      }
    cur.swap(nx);
  }
  std::copy(cur.begin(), cur.end(), out);
}

}  // namespace orb
