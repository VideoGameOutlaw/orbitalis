// Spin-orbital MP2, MP3, CCSD and CCSD(T).
#include <algorithm>
#include <cmath>
#include <string>

#include "orbitalis/post.hpp"

namespace orb {

SpinOrbitals spin_orbitals(const System& s, const ScfResult& r, int frozen) {
  if (frozen < 0 || frozen > r.nb) throw Error("frozen core count is out of range");
  SpinOrbitals o;
  o.frozen = frozen;
  int n = r.Ca.c;
  for (int i = frozen; i < r.na; ++i) {
    o.spatial.push_back(i), o.spin.push_back(0);
    if (i < r.nb) o.spatial.push_back(i), o.spin.push_back(1);
  }
  o.no = static_cast<int>(o.spatial.size());
  for (int a = r.nb; a < n; ++a) {
    if (a >= r.na) o.spatial.push_back(a), o.spin.push_back(0);
    o.spatial.push_back(a), o.spin.push_back(1);
  }
  o.n = static_cast<int>(o.spatial.size());
  o.nv = o.n - o.no;
  if (o.n > 100) throw Error("spin-orbital methods are limited to 100 spin orbitals");
  Mat F[2] = {r.Ca.t() * r.Fa * r.Ca, r.Cb.t() * r.Fb * r.Cb};
  o.f = Mat(o.n, o.n);
  for (int p = 0; p < o.n; ++p)
    for (int q = 0; q < o.n; ++q)
      if (o.spin[p] == o.spin[q]) o.f(p, q) = F[o.spin[p]](o.spatial[p], o.spatial[q]);
  std::vector<double> g[2][2];
  bool same = r.ref != Ref::UHF;
  g[0][0] = transform(s.g, r.Ca, r.Ca, r.Ca, r.Ca);
  if (!same) {
    g[0][1] = transform(s.g, r.Ca, r.Ca, r.Cb, r.Cb);
    g[1][1] = transform(s.g, r.Cb, r.Cb, r.Cb, r.Cb);
  }
  std::size_t m = n, N = o.n;
  auto chem = [&](int p, int q, int x, int y) {
    if (o.spin[p] != o.spin[q] || o.spin[x] != o.spin[y]) return 0.0;
    std::size_t a = o.spatial[p], b = o.spatial[q], c = o.spatial[x], d = o.spatial[y];
    if (same) return g[0][0][((a * m + b) * m + c) * m + d];
    if (o.spin[p] == o.spin[x]) return g[o.spin[p]][o.spin[p]][((a * m + b) * m + c) * m + d];
    if (o.spin[p] == 0) return g[0][1][((a * m + b) * m + c) * m + d];
    return g[0][1][((c * m + d) * m + a) * m + b];
  };
  o.w.resize(N * N * N * N);
  parallel_for(o.n, [&](int p) {
    for (int q = 0; q < o.n; ++q)
      for (int x = 0; x < o.n; ++x)
        for (int y = 0; y < o.n; ++y) o.w[((p * N + q) * N + x) * N + y] = chem(p, x, q, y) - chem(p, y, q, x);
  });
  return o;
}

namespace {

/// Dense tensor with named-index contractions reduced to matrix products.
struct Ten {
  std::vector<int> d;
  std::vector<double> a;
  Ten() = default;
  explicit Ten(std::vector<int> dims) : d(std::move(dims)) {
    std::size_t n = 1;
    for (int x : d) n *= static_cast<std::size_t>(x);
    a.assign(n, 0.0);
  }
};

Ten permute(const Ten& t, const std::vector<int>& perm) {
  int k = static_cast<int>(t.d.size());
  bool id = true;
  for (int i = 0; i < k; ++i) id = id && perm[i] == i;
  if (id) return t;
  std::vector<int> nd(k);
  for (int i = 0; i < k; ++i) nd[i] = t.d[perm[i]];
  Ten o(nd);
  std::vector<std::size_t> stride(k, 1), st(k);
  for (int i = k - 2; i >= 0; --i) stride[i] = stride[i + 1] * t.d[i + 1];
  for (int i = 0; i < k; ++i) st[i] = stride[perm[i]];
  if (o.a.empty()) return o;
  std::vector<int> ix(k, 0);
  std::size_t src = 0;
  const int last = k - 1;
  for (std::size_t q = 0; q < o.a.size();) {
    for (int l = 0; l < nd[last]; ++l) o.a[q++] = t.a[src + l * st[last]];
    for (int i = last - 1; i >= 0; --i) {
      src += st[i];
      if (++ix[i] < nd[i]) break;
      src -= st[i] * nd[i];
      ix[i] = 0;
    }
  }
  return o;
}

/// Returns the permutation that rearranges indices `from` into the order `to`.
std::vector<int> order(const std::string& from, const std::string& to) {
  std::vector<int> p;
  for (char c : to) p.push_back(static_cast<int>(from.find(c)));
  return p;
}

/// out[io] += f * sum A[ia] B[ib]; indices shared by A and B are summed.
void contract(Ten& out, const std::string& io, double f, const Ten& A, const std::string& ia, const Ten& B, const std::string& ib) {
  std::string sum, fa, fb;
  for (char c : ia) (ib.find(c) != std::string::npos ? sum : fa) += c;
  for (char c : ib)
    if (ia.find(c) == std::string::npos) fb += c;
  Ten a = permute(A, order(ia, fa + sum)), b = permute(B, order(ib, sum + fb));
  int m = 1, n = 1, k = 1;
  std::vector<int> od;
  for (std::size_t i = 0; i < fa.size(); ++i) m *= a.d[i], od.push_back(a.d[i]);
  for (std::size_t i = 0; i < sum.size(); ++i) k *= b.d[i];
  for (std::size_t i = sum.size(); i < b.d.size(); ++i) n *= b.d[i], od.push_back(b.d[i]);
  Ten t(od);
  gemm(m, n, k, a.a.data(), b.a.data(), t.a.data());
  t = permute(t, order(fa + fb, io));
  for (std::size_t i = 0; i < out.a.size(); ++i) out.a[i] += f * t.a[i];
}

void axpy(Ten& y, double f, const Ten& x) {
  for (std::size_t i = 0; i < y.a.size(); ++i) y.a[i] += f * x.a[i];
}

/// t - t with two positions swapped.
Ten antisym(const Ten& t, int p, int q) {
  std::vector<int> perm{0, 1, 2, 3};
  std::swap(perm[p], perm[q]);
  Ten o = t, s = permute(t, perm);
  axpy(o, -1, s);
  return o;
}

double tdot(const Ten& a, const Ten& b) {
  double s = 0;
  for (std::size_t i = 0; i < a.a.size(); ++i) s += a.a[i] * b.a[i];
  return s;
}

/// Block of <pq||rs>; each letter is 'o' or 'v'.
Ten block(const SpinOrbitals& so, const char* k) {
  int lo[4], len[4];
  for (int i = 0; i < 4; ++i) lo[i] = k[i] == 'o' ? 0 : so.no, len[i] = k[i] == 'o' ? so.no : so.nv;
  Ten t({len[0], len[1], len[2], len[3]});
  std::size_t q = 0;
  for (int a = 0; a < len[0]; ++a)
    for (int b = 0; b < len[1]; ++b)
      for (int c = 0; c < len[2]; ++c)
        for (int d = 0; d < len[3]; ++d) t.a[q++] = so(lo[0] + a, lo[1] + b, lo[2] + c, lo[3] + d);
  return t;
}

double denom2(const SpinOrbitals& so, int i, int j, int a, int b) {
  return so.f(i, i) + so.f(j, j) - so.f(so.no + a, so.no + a) - so.f(so.no + b, so.no + b);
}

Ten first_order(const SpinOrbitals& so, const Ten& oovv) {
  Ten t = oovv;
  std::size_t q = 0;
  for (int i = 0; i < so.no; ++i)
    for (int j = 0; j < so.no; ++j)
      for (int a = 0; a < so.nv; ++a)
        for (int b = 0; b < so.nv; ++b) t.a[q++] /= denom2(so, i, j, a, b);
  return t;
}

}  // namespace

MpResult mp(const SpinOrbitals& so, bool third) {
  MpResult r;
  if (so.no < 2 || so.nv < 1) return r;
  for (int i = 0; i < so.no; ++i)
    for (int a = 0; a < so.nv; ++a)
      if (std::fabs(so.f(i, so.no + a)) > 1e-5) throw Error("MP theory needs a converged RHF or UHF reference");
  Ten v = block(so, "oovv"), t = first_order(so, v);
  std::size_t q = 0;
  for (int i = 0; i < so.no; ++i)
    for (int j = 0; j < so.no; ++j)
      for (int a = 0; a < so.nv; ++a)
        for (int b = 0; b < so.nv; ++b, ++q) {
          double e = 0.25 * v.a[q] * t.a[q];
          r.e2 += e;
          (so.spin[i] == so.spin[j] ? r.e2_same : r.e2_opposite) += e;
        }
  if (third) {
    Ten x(t.d), y(t.d);
    contract(x, "ijab", 1, t, "ijcd", block(so, "vvvv"), "cdab");
    r.e3 += 0.125 * tdot(x, t);
    Ten h(t.d);
    contract(h, "ijab", 1, block(so, "oooo"), "ijkl", t, "klab");
    r.e3 += 0.125 * tdot(h, t);
    contract(y, "ijab", 1, t, "ikac", block(so, "ovvo"), "kbcj");
    r.e3 += tdot(y, t);
  }
  return r;
}

namespace {

double triples(const SpinOrbitals& so, const Ten& t1, const Ten& t2) {
  const int o = so.no, v = so.nv;
  const std::size_t V = v;
  Ten vovv = block(so, "vovv"), ovoo = block(so, "ovoo"), oovv = block(so, "oovv");
  // <ei||bc> grouped as [i][e][bc]; t_im^bc and <ma||jk> as [.][m][..].
  Ten W = permute(vovv, {1, 0, 2, 3});
  Ten Z = permute(ovoo, {2, 3, 1, 0});  // [j][k][a][m]
  struct Ijk {
    int i, j, k;
  };
  std::vector<Ijk> list;
  for (int i = 0; i < o; ++i)
    for (int j = 0; j < i; ++j)
      for (int k = 0; k < j; ++k) list.push_back({i, j, k});
  std::vector<double> part(list.size(), 0.0);
  parallel_for(static_cast<int>(list.size()), [&](int task) {
    auto [i, j, k] = list[task];
    std::vector<double> C(V * V * V, 0.0), D(V * V * V, 0.0);
    auto conn = [&](int p, int q, int r, double sg) {
      // X_abc = sum_e t_qr^ae <ep||bc> - sum_m <ma||qr> t_pm^bc
      std::vector<double> X(V * V * V, 0.0);
      gemm(v, v * v, v, t2.a.data() + (static_cast<std::size_t>(q) * o + r) * V * V, W.a.data() + static_cast<std::size_t>(p) * V * V * V, X.data());
      std::vector<double> neg(Z.a.begin() + static_cast<long>((static_cast<std::size_t>(q) * o + r) * V * o),
                              Z.a.begin() + static_cast<long>((static_cast<std::size_t>(q) * o + r + 1) * V * o));
      for (double& x : neg) x = -x;
      gemm(v, v * v, o, neg.data(), t2.a.data() + static_cast<std::size_t>(p) * o * V * V, X.data());
      for (std::size_t a = 0; a < V; ++a)
        for (std::size_t b = 0; b < V; ++b)
          for (std::size_t c = 0; c < V; ++c) {
            C[(a * V + b) * V + c] += sg * (X[(a * V + b) * V + c] - X[(b * V + a) * V + c] - X[(c * V + b) * V + a]);
            auto dis = [&](std::size_t x, std::size_t y, std::size_t z) {
              return t1.a[p * V + x] * oovv.a[((static_cast<std::size_t>(q) * o + r) * V + y) * V + z];
            };
            D[(a * V + b) * V + c] += sg * (dis(a, b, c) - dis(b, a, c) - dis(c, b, a));
          }
    };
    conn(i, j, k, 1);
    conn(j, i, k, -1);
    conn(k, j, i, -1);
    double e0 = so.f(i, i) + so.f(j, j) + so.f(k, k), e = 0;
    for (int a = 0; a < v; ++a)
      for (int b = 0; b < v; ++b)
        for (int c = 0; c < v; ++c) {
          std::size_t q = (a * V + b) * V + c;
          double den = e0 - so.f(o + a, o + a) - so.f(o + b, o + b) - so.f(o + c, o + c);
          e += C[q] * (C[q] + D[q]) / den;
        }
    part[task] = e / 6.0;
  });
  double e = 0;
  for (double x : part) e += x;
  return e;
}

}  // namespace

CcResult ccsd(const SpinOrbitals& so, const CcOptions& opt) {
  const int o = so.no, v = so.nv;
  CcResult res;
  if (o == 0 || v == 0) {
    res.converged = true;
    return res;
  }
  Ten oooo = block(so, "oooo"), ooov = block(so, "ooov"), oovv = block(so, "oovv"), ovvv = block(so, "ovvv"), vvvv = block(so, "vvvv"),
      ovvo = block(so, "ovvo"), ovov = block(so, "ovov"), oovo = block(so, "oovo"), vvvo = block(so, "vvvo"), ovoo = block(so, "ovoo"),
      vovv = block(so, "vovv");
  Ten foo({o, o}), fvv({v, v}), fov({o, v});
  for (int i = 0; i < o; ++i) {
    for (int j = 0; j < o; ++j)
      if (i != j) foo.a[static_cast<std::size_t>(i) * o + j] = so.f(i, j);
    for (int a = 0; a < v; ++a) fov.a[static_cast<std::size_t>(i) * v + a] = so.f(i, o + a);
  }
  for (int a = 0; a < v; ++a)
    for (int b = 0; b < v; ++b)
      if (a != b) fvv.a[static_cast<std::size_t>(a) * v + b] = so.f(o + a, o + b);
  Ten t1({o, v}), t2 = first_order(so, oovv);
  std::vector<std::vector<double>> hist, errs;
  double eold = 0;
  for (int it = 1; it <= opt.max_iter; ++it) {
    res.iterations = it;
    Ten tt({o, o, v, v});
    contract(tt, "ijab", 1, t1, "ia", t1, "jb");
    Ten tta = antisym(tt, 2, 3);
    Ten taus = t2, tau = t2;
    axpy(taus, 0.5, tta);
    axpy(tau, 1, tta);
    Ten Fae = fvv, Fmi = foo, Fme = fov;
    contract(Fae, "ae", -0.5, fov, "me", t1, "ma");
    contract(Fae, "ae", 1, t1, "mf", ovvv, "mafe");
    contract(Fae, "ae", -0.5, taus, "mnaf", oovv, "mnef");
    contract(Fmi, "mi", 0.5, t1, "ie", fov, "me");
    contract(Fmi, "mi", 1, t1, "ne", ooov, "mnie");
    contract(Fmi, "mi", 0.5, taus, "inef", oovv, "mnef");
    contract(Fme, "me", 1, t1, "nf", oovv, "mnef");
    Ten Wm = oooo, tmp(oooo.d);
    contract(tmp, "mnij", 1, t1, "je", ooov, "mnie");
    axpy(Wm, 1, antisym(tmp, 2, 3));
    contract(Wm, "mnij", 0.25, tau, "ijef", oovv, "mnef");
    Ten Wv = vvvv, tv(vvvv.d);
    contract(tv, "abef", -1, t1, "mb", vovv, "amef");
    axpy(Wv, 1, antisym(tv, 0, 1));
    contract(Wv, "abef", 0.25, tau, "mnab", oovv, "mnef");
    Ten Wx = ovvo;  // m b e j
    contract(Wx, "mbej", 1, t1, "jf", ovvv, "mbef");
    contract(Wx, "mbej", -1, t1, "nb", oovo, "mnej");
    Ten mix = permute(t2, {0, 1, 2, 3});  // j n f b
    for (double& x : mix.a) x *= 0.5;
    contract(mix, "jnfb", 1, t1, "jf", t1, "nb");
    contract(Wx, "mbej", -1, mix, "jnfb", oovv, "mnef");
    // T1
    Ten r1 = fov;
    contract(r1, "ia", 1, t1, "ie", Fae, "ae");
    contract(r1, "ia", -1, t1, "ma", Fmi, "mi");
    contract(r1, "ia", 1, t2, "imae", Fme, "me");
    contract(r1, "ia", -1, t1, "nf", ovov, "naif");
    contract(r1, "ia", -0.5, t2, "imef", ovvv, "maef");
    contract(r1, "ia", -0.5, t2, "mnae", oovo, "nmei");
    // T2
    Ten r2 = oovv;
    Ten Fb = Fae, Fj = Fmi;
    contract(Fb, "be", -0.5, t1, "mb", Fme, "me");
    contract(Fj, "mj", 0.5, t1, "je", Fme, "me");
    Ten x(t2.d);
    contract(x, "ijab", 1, t2, "ijae", Fb, "be");
    axpy(r2, 1, antisym(x, 2, 3));
    x = Ten(t2.d);
    contract(x, "ijab", -1, t2, "imab", Fj, "mj");
    axpy(r2, 1, antisym(x, 0, 1));
    contract(r2, "ijab", 0.5, tau, "mnab", Wm, "mnij");
    contract(r2, "ijab", 0.5, tau, "ijef", Wv, "abef");
    x = Ten(t2.d);
    contract(x, "ijab", 1, t2, "imae", Wx, "mbej");
    Ten z({o, o, v, o});  // i m b j
    contract(z, "imbj", 1, t1, "ie", ovvo, "mbej");
    contract(x, "ijab", -1, t1, "ma", z, "imbj");
    axpy(r2, 1, antisym(antisym(x, 0, 1), 2, 3));
    x = Ten(t2.d);
    contract(x, "ijab", 1, t1, "ie", vvvo, "abej");
    axpy(r2, 1, antisym(x, 0, 1));
    x = Ten(t2.d);
    contract(x, "ijab", -1, t1, "ma", ovoo, "mbij");
    axpy(r2, 1, antisym(x, 2, 3));
    // Divide and collect the residual.
    std::vector<double> nv2, ev;
    double rms = 0;
    for (int i = 0; i < o; ++i)
      for (int a = 0; a < v; ++a) {
        std::size_t q = static_cast<std::size_t>(i) * v + a;
        double t = r1.a[q] / (so.f(i, i) - so.f(o + a, o + a));
        nv2.push_back(t);
        ev.push_back(t - t1.a[q]);
      }
    std::size_t q = 0;
    for (int i = 0; i < o; ++i)
      for (int j = 0; j < o; ++j)
        for (int a = 0; a < v; ++a)
          for (int b = 0; b < v; ++b, ++q) {
            double t = r2.a[q] / denom2(so, i, j, a, b);
            nv2.push_back(t);
            ev.push_back(t - t2.a[q]);
          }
    for (double e : ev) rms = std::max(rms, std::fabs(e));
    hist.push_back(nv2);
    errs.push_back(ev);
    if (hist.size() > 8) hist.erase(hist.begin()), errs.erase(errs.begin());
    int m = static_cast<int>(hist.size());
    if (m > 1) {
      Mat B(m + 1, m + 1), rhs(m + 1, 1);
      double sc = 0;
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
          for (std::size_t k = 0; k < ev.size(); ++k) B(i, j) += errs[i][k] * errs[j][k];
          sc = std::max(sc, std::fabs(B(i, j)));
        }
      if (sc > 0) {
        for (int i = 0; i < m; ++i) {
          for (int j = 0; j < m; ++j) B(i, j) /= sc;
          B(i, m) = B(m, i) = -1;
        }
        rhs(m, 0) = -1;
        try {
          Mat c = solve(B, rhs);
          std::fill(nv2.begin(), nv2.end(), 0.0);
          for (int i = 0; i < m; ++i)
            for (std::size_t k = 0; k < nv2.size(); ++k) nv2[k] += c(i, 0) * hist[i][k];
        } catch (const Error&) {
        }
      }
    }
    std::copy(nv2.begin(), nv2.begin() + static_cast<long>(t1.a.size()), t1.a.begin());
    std::copy(nv2.begin() + static_cast<long>(t1.a.size()), nv2.end(), t2.a.begin());
    Ten t11({o, o, v, v});
    contract(t11, "ijab", 1, t1, "ia", t1, "jb");
    double e = tdot(fov, t1) + 0.25 * tdot(oovv, t2) + 0.5 * tdot(oovv, t11);
    if (!std::isfinite(e)) throw Error("CCSD diverged");
    bool done = rms < opt.conv * 10 && std::fabs(e - eold) < opt.conv;
    eold = res.e_ccsd = e;
    if (done) {
      res.converged = true;
      break;
    }
  }
  res.t1norm = std::sqrt(tdot(t1, t1) / o);
  if (opt.triples && res.converged && o >= 3 && v >= 3) {
    for (double x : fov.a)
      if (std::fabs(x) > 1e-5) throw Error("(T) needs an RHF or UHF reference");
    res.e_t = triples(so, t1, t2);
  }
  res.t1 = t1.a;
  res.t2 = t2.a;
  return res;
}

}  // namespace orb
