// Determinant full CI with a direct sigma build and Davidson diagonalisation.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

#include "fci.hpp"

namespace orb {

namespace {

using Str = std::uint64_t;

std::vector<Str> strings(int norb, int ne) {
  std::vector<Str> v;
  if (ne == 0) return {0};
  if (ne > norb) return {};
  Str s = (Str(1) << ne) - 1, end = Str(1) << norb;
  while (s < end) {
    v.push_back(s);
    Str c = s & -s, r = s + c;
    s = (((r ^ s) >> 2) / c) | r;
  }
  return v;
}

double binomial(int n, int k) {
  double r = 1;
  for (int i = 1; i <= k; ++i) r = r * (n - k + i) / i;
  return r;
}

/// Sign of a+_p a_q acting on s (p may equal q); returns 0 when it vanishes.
int excite(Str s, int p, int q, Str& out) {
  if (!((s >> q) & 1)) return 0;
  Str t = s ^ (Str(1) << q);
  int n = std::popcount(t & ((Str(1) << q) - 1));
  if ((t >> p) & 1) return 0;
  n += std::popcount(t & ((Str(1) << p) - 1));
  out = t | (Str(1) << p);
  return n % 2 ? -1 : 1;
}

std::vector<std::vector<StringSingle>> singles(const std::vector<Str>& st, int norb) {
  std::vector<std::vector<StringSingle>> v(st.size());
  for (std::size_t i = 0; i < st.size(); ++i)
    for (int p = 0; p < norb; ++p)
      for (int q = 0; q < norb; ++q) {
        Str t;
        int sg = excite(st[i], p, q, t);
        if (!sg) continue;
        auto it = std::lower_bound(st.begin(), st.end(), t);
        v[i].push_back({static_cast<int>(it - st.begin()), p * norb + q, sg});
      }
  return v;
}

}  // namespace

CiSpace::CiSpace(int norb_, int na_, int nb_, std::vector<double> h_, std::vector<double> g_)
    : norb(norb_), na(na_), nb(nb_), h(std::move(h_)), g(std::move(g_)) {
  if (norb < 1 || norb > 60) throw Error("FCI supports 1 to 60 orbitals");
  if (na > norb || nb > norb) throw Error("more electrons than orbitals in FCI");
  sa = strings(norb, na);
  sb = strings(norb, nb);
  la = singles(sa, norb);
  lb = singles(sb, norb);
  // Absorb the one-electron part that arises from reordering E_pq E_rs.
  const std::size_t n = norb;
  hm = h;
  for (std::size_t p = 0; p < n; ++p)
    for (std::size_t q = 0; q < n; ++q)
      for (std::size_t r = 0; r < n; ++r) hm[p * n + q] -= 0.5 * g[((p * n + r) * n + r) * n + q];
}

/// Same-spin Hamiltonian applied within one string set: H = sum hm E + 1/2 sum g E E, as a sparse row.
std::vector<std::vector<std::pair<int, double>>> CiSpace::same_spin(const std::vector<std::vector<StringSingle>>& l) const {
  std::vector<std::vector<std::pair<int, double>>> rows(l.size());
  const std::size_t n2 = static_cast<std::size_t>(norb) * norb;
  parallel_for(static_cast<int>(l.size()), [&](int i) {
    std::vector<double> acc(l.size(), 0.0);
    std::vector<int> touched;
    std::vector<char> seen(l.size(), 0);
    auto add = [&](int j, double v) {
      if (!seen[j]) seen[j] = 1, touched.push_back(j);
      acc[j] += v;
    };
    for (auto& x : l[i]) {
      add(x.to, x.sign * hm[x.pq]);
      for (auto& y : l[x.to]) add(y.to, 0.5 * x.sign * y.sign * g[y.pq * n2 + x.pq]);
    }
    std::sort(touched.begin(), touched.end());
    for (int j : touched)
      if (acc[j] != 0) rows[i].push_back({j, acc[j]});
  });
  return rows;
}

std::vector<double> CiSpace::diagonal() const {
  std::vector<double> d(dim());
  const std::size_t n = norb;
  auto G = [&](std::size_t p, std::size_t q, std::size_t r, std::size_t s) { return g[((p * n + q) * n + r) * n + s]; };
  for (std::size_t a = 0; a < sa.size(); ++a)
    for (std::size_t b = 0; b < sb.size(); ++b) {
      double e = 0;
      for (int p = 0; p < norb; ++p) {
        int pa = (sa[a] >> p) & 1, pb = (sb[b] >> p) & 1;
        if (!pa && !pb) continue;
        e += (pa + pb) * h[p * n + p];
        for (int q = 0; q < norb; ++q) {
          int qa = (sa[a] >> q) & 1, qb = (sb[b] >> q) & 1;
          e += 0.5 * (pa + pb) * (qa + qb) * G(p, p, q, q) - 0.5 * (pa * qa + pb * qb) * G(p, q, q, p);
        }
      }
      d[a * sb.size() + b] = e;
    }
  return d;
}

double CiSpace::element(std::size_t I, std::size_t J) const {
  const std::size_t n = norb, nbs = sb.size();
  auto G = [&](int p, int q, int r, int s) { return g[((p * n + q) * n + r) * n + s]; };
  Str a1 = sa[I / nbs], b1 = sb[I % nbs], a2 = sa[J / nbs], b2 = sb[J % nbs];
  int da = std::popcount(a1 ^ a2) / 2, db = std::popcount(b1 ^ b2) / 2;
  if (da + db > 2) return 0;
  auto list = [&](Str bits) {
    std::vector<int> v;
    for (int p = 0; p < norb; ++p)
      if ((bits >> p) & 1) v.push_back(p);
    return v;
  };
  // Phase that moves the differing orbitals into matching positions.
  auto phase = [&](Str from, Str to, std::vector<int>& holes, std::vector<int>& parts) {
    holes = list(from & ~to);
    parts = list(to & ~from);
    int sg = 1;
    Str cur = from;
    for (std::size_t k = 0; k < holes.size(); ++k) {
      Str nx;
      sg *= excite(cur, parts[k], holes[k], nx);
      cur = nx;
    }
    return sg;
  };
  std::vector<int> xa, ya, xb, yb;
  int sg = phase(a2, a1, xa, ya) * phase(b2, b1, xb, yb);
  auto oa = list(a2), ob = list(b2);
  if (da + db == 0) {
    double e = 0;
    for (int p : oa) {
      e += h[p * n + p];
      for (int q : oa) e += 0.5 * (G(p, p, q, q) - G(p, q, q, p));
      for (int q : ob) e += G(p, p, q, q);
    }
    for (int p : ob) {
      e += h[p * n + p];
      for (int q : ob) e += 0.5 * (G(p, p, q, q) - G(p, q, q, p));
    }
    return e;
  }
  if (da + db == 1) {
    bool al = da == 1;
    int q = al ? xa[0] : xb[0], p = al ? ya[0] : yb[0];
    double e = h[p * n + q];
    for (int k : (al ? oa : ob)) e += G(p, q, k, k) - G(p, k, k, q);
    for (int k : (al ? ob : oa)) e += G(p, q, k, k);
    return sg * e;
  }
  if (da == 1) return sg * G(ya[0], xa[0], yb[0], xb[0]);
  auto &hh = da == 2 ? xa : xb, &pp = da == 2 ? ya : yb;
  return sg * (G(pp[0], hh[0], pp[1], hh[1]) - G(pp[0], hh[1], pp[1], hh[0]));
}

std::vector<double> CiSpace::sigma(const std::vector<double>& c) const {
  const std::size_t A = sa.size(), B = sb.size(), n2 = static_cast<std::size_t>(norb) * norb;
  if (ha.empty()) ha = same_spin(la);
  if (hb.empty()) hb = same_spin(lb);
  std::vector<double> s(c.size(), 0.0);
  parallel_for(static_cast<int>(A), [&](int i) {
    double* si = s.data() + i * B;
    const double* ci = c.data() + i * B;
    for (auto& [j, v] : ha[i]) {
      const double* cj = c.data() + j * B;
      for (std::size_t b = 0; b < B; ++b) si[b] += v * cj[b];
    }
    for (std::size_t b = 0; b < B; ++b) {
      double x = 0;
      for (auto& [j, v] : hb[b]) x += v * ci[j];
      si[b] += x;
    }
    for (auto& x : la[i]) {
      const double* cj = c.data() + x.to * B;
      const double* gp = g.data() + x.pq * n2;
      for (std::size_t b = 0; b < B; ++b) {
        double t = 0;
        for (auto& y : lb[b]) t += y.sign * gp[y.pq] * cj[y.to];
        si[b] += x.sign * t;
      }
    }
  });
  return s;
}

double CiSpace::spin_squared(const std::vector<double>& c) const {
  const std::size_t B = sb.size();
  double sz = 0.5 * (na - nb), ex = 0;
  for (std::size_t a = 0; a < sa.size(); ++a)
    for (auto& x : la[a]) {
      int p = x.pq / norb, q = x.pq % norb;
      for (std::size_t b = 0; b < B; ++b)
        for (auto& y : lb[b])
          if (y.pq == q * norb + p) ex += x.sign * y.sign * c[a * B + b] * c[x.to * B + y.to];
    }
  return sz * (sz + 1) + nb - ex;
}

Mat CiSpace::rdm1(const std::vector<double>& c) const {
  Mat g1(norb, norb);
  const std::size_t B = sb.size();
  for (std::size_t a = 0; a < sa.size(); ++a)
    for (std::size_t b = 0; b < B; ++b) {
      double ci = c[a * B + b];
      if (ci == 0) continue;
      for (auto& x : la[a]) g1.a[x.pq] += x.sign * ci * c[x.to * B + b];
      for (auto& y : lb[b]) g1.a[y.pq] += y.sign * ci * c[a * B + y.to];
    }
  return 0.5 * (g1 + g1.t());
}

CiSpace ci_space(const System& s, const Mat& C, int na, int nb, const FciOptions& o, double& ecore, Mat& Cact) {
  int nc = o.frozen, norb = o.active < 0 ? C.c - nc : o.active;
  if (nc < 0 || nc > nb || norb < 1 || nc + norb > C.c) throw Error("invalid FCI active space");
  if (na - nc > norb) throw Error("active space is too small for the electrons");
  double dim = binomial(norb, na - nc) * binomial(norb, nb - nc);
  if (dim > static_cast<double>(o.max_dim))
    throw Error("FCI space has " + std::to_string(static_cast<long long>(dim)) + " determinants, above the limit of " + std::to_string(o.max_dim));
  Mat Cc = C.cols(0, nc);
  Cact = C.cols(nc, norb);
  Mat Dc = Cc * Cc.t();
  std::vector<Mat> J, K;
  Mat H = s.H;
  ecore = s.Enuc;
  if (nc > 0) {
    build_jk(s.g, {&Dc}, J, K);
    Mat G = 2.0 * J[0] - K[0];
    ecore += dot(2.0 * Dc, s.H) + dot(Dc, G);
    H += G;
  }
  Mat h = Cact.t() * H * Cact;
  return CiSpace(norb, na - nc, nb - nc, h.a, transform(s.g, Cact, Cact, Cact, Cact));
}

FciResult fci(const System& s, const Mat& C, int na, int nb, const FciOptions& o) {
  double ecore;
  Mat Cact;
  CiSpace ci = ci_space(s, C, na, nb, o, ecore, Cact);
  FciResult r;
  const std::size_t D = ci.dim();
  r.dim = D;
  const int roots = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(std::max(1, o.roots)), D));
  std::vector<double> diag = ci.diagonal();
  // Guess from the Hamiltonian over the lowest determinants.
  std::vector<std::size_t> idx(D);
  for (std::size_t i = 0; i < D; ++i) idx[i] = i;
  std::size_t np = std::min<std::size_t>(D, std::max(300, 4 * roots));
  std::partial_sort(idx.begin(), idx.begin() + static_cast<long>(np), idx.end(),
                    [&](std::size_t a, std::size_t b) { return diag[a] < diag[b] || (diag[a] == diag[b] && a < b); });
  Mat hp(static_cast<int>(np), static_cast<int>(np));
  for (std::size_t i = 0; i < np; ++i)
    for (std::size_t j = 0; j <= i; ++j) hp(static_cast<int>(i), static_cast<int>(j)) = hp(static_cast<int>(j), static_cast<int>(i)) = ci.element(idx[i], idx[j]);
  Eig eg = eigh(hp);
  std::vector<std::vector<double>> V, S;
  auto inner = [&](const std::vector<double>& a, const std::vector<double>& b) {
    double x = 0;
    for (std::size_t i = 0; i < D; ++i) x += a[i] * b[i];
    return x;
  };
  auto push = [&](std::vector<double> v) {
    double before = std::sqrt(inner(v, v));
    if (before < 1e-14) return false;
    for (int pass = 0; pass < 2; ++pass)
      for (auto& u : V) {
        double x = inner(u, v);
        for (std::size_t i = 0; i < D; ++i) v[i] -= x * u[i];
      }
    double nrm = std::sqrt(inner(v, v));
    if (nrm < 1e-9 * before) return false;
    for (double& x : v) x /= nrm;
    S.push_back(ci.sigma(v));
    V.push_back(std::move(v));
    return true;
  };
  int start = static_cast<int>(std::min<std::size_t>(np, static_cast<std::size_t>(roots) + 2));
  for (int k = 0; k < start; ++k) {
    std::vector<double> v(D, 0.0);
    for (std::size_t i = 0; i < np; ++i) v[idx[i]] = eg.v(static_cast<int>(i), k);
    push(v);
  }
  for (int it = 0; it < o.max_iter; ++it) {
    int m = static_cast<int>(V.size());
    Mat h(m, m);
    for (int i = 0; i < m; ++i)
      for (int j = 0; j <= i; ++j) h(i, j) = h(j, i) = inner(V[i], S[j]);
    Eig e = eigh(h);
    auto combine = [&](const std::vector<std::vector<double>>& B, int k) {
      std::vector<double> x(D, 0.0);
      for (int i = 0; i < m; ++i)
        for (std::size_t q = 0; q < D; ++q) x[q] += e.v(i, k) * B[i][q];
      return x;
    };
    bool all = true;
    std::vector<std::vector<double>> fresh, xs;
    for (int k = 0; k < roots; ++k) {
      std::vector<double> x = combine(V, k), y = combine(S, k);
      double nr = 0;
      std::vector<double> t(D);
      for (std::size_t q = 0; q < D; ++q) {
        double rr = y[q] - e.w[k] * x[q];
        nr += rr * rr;
        double den = e.w[k] - diag[q];
        if (std::fabs(den) < 1e-4) den = den < 0 ? -1e-4 : 1e-4;
        t[q] = rr / den;
      }
      if (std::sqrt(nr) > std::sqrt(o.conv) * 0.1) {
        all = false;
        fresh.push_back(std::move(t));
      }
      xs.push_back(std::move(x));
    }
    bool exhausted = static_cast<std::size_t>(m) >= D;
    if (!all && !exhausted) {
      if (m + static_cast<int>(fresh.size()) > std::max(30, 5 * roots)) {
        std::vector<std::vector<double>> keep;
        for (int k = 0; k < std::min(m, roots + 4); ++k) keep.push_back(combine(V, k));
        V.clear();
        S.clear();
        for (auto& k : keep) push(std::move(k));
        continue;
      }
      bool grew = false;
      for (auto& f : fresh) grew = push(std::move(f)) || grew;
      if (grew) continue;
    }
    r.converged = all || exhausted;
    for (int k = 0; k < roots; ++k) {
      r.E.push_back(e.w[k] + ecore);
      r.S2.push_back(ci.spin_squared(xs[k]));
      r.c.push_back(xs[k]);
    }
    break;
  }
  if (r.E.empty()) throw Error("FCI did not converge");
  r.rdm1 = ci.rdm1(r.c[0]);
  Eig ne = eigh(r.rdm1);
  int m = r.rdm1.r;
  Mat U(m, m);
  for (int k = 0; k < m; ++k) {
    r.natural_occ.push_back(ne.w[m - 1 - k]);
    for (int i = 0; i < m; ++i) U(i, k) = ne.v(i, m - 1 - k);
  }
  r.natural_orb = Cact * U;
  return r;
}

}  // namespace orb
