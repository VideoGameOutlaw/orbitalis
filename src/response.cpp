// Orbital Hessian, stability analysis and excited states.
#include "response.hpp"

#include <algorithm>
#include <cmath>

namespace orb {

std::vector<double> transform(const Eri& g, const Mat& Cp, const Mat& Cq, const Mat& Cr, const Mat& Cs) {
  const int n = g.n;
  if (n > 90) throw Error("integral transformation is limited to 90 basis functions");
  const std::size_t N = n, np = Cp.c, nq = Cq.c, nr = Cr.c, ns = Cs.c;
  // First half: (mn|rs) for all mn, then transform the bra.
  std::vector<double> half(N * N * nr * ns);
  Mat CrT = Cr.t(), CpT = Cp.t();
  parallel_for(n, [&](int m) {
    Mat M(n, n);
    for (int v = 0; v <= m; ++v) {
      for (int a = 0; a < n; ++a)
        for (int b = 0; b <= a; ++b) M(a, b) = M(b, a) = g(m, v, a, b);
      Mat t = CrT * M * Cs;
      std::copy(t.a.begin(), t.a.end(), half.begin() + static_cast<long>((m * N + v) * nr * ns));
      if (v != m) std::copy(t.a.begin(), t.a.end(), half.begin() + static_cast<long>((v * N + m) * nr * ns));
    }
  });
  std::vector<double> tq(N * nq * nr * ns, 0.0);
  Mat CqT = Cq.t();
  parallel_for(n, [&](int m) {
    gemm(static_cast<int>(nq), static_cast<int>(nr * ns), n, CqT.a.data(), half.data() + m * N * nr * ns, tq.data() + m * nq * nr * ns);
  });
  half.clear();
  half.shrink_to_fit();
  std::vector<double> out(np * nq * nr * ns, 0.0);
  gemm(static_cast<int>(np), static_cast<int>(nq * nr * ns), n, CpT.a.data(), tq.data(), out.data());
  return out;
}

AB build_ab(const System& s, const ScfResult& r, Spin spin) {
  const int n = r.Ca.c;
  AB out;
  bool un = spin == Spin::Unrestricted;
  struct Block {
    const Mat* C;
    int no;
    Mat F;
  };
  std::vector<Block> bl{{&r.Ca, r.na, r.Ca.t() * r.Fa * r.Ca}};
  if (un) bl.push_back({&r.Cb, r.nb, r.Cb.t() * r.Fb * r.Cb});
  std::vector<std::size_t> dims, off;
  std::size_t total = 0;
  for (auto& b : bl) {
    off.push_back(total);
    dims.push_back(static_cast<std::size_t>(b.no) * (n - b.no));
    total += dims.back();
  }
  if (total > 4000) throw Error("response space is too large for the dense solver");
  out.na = dims[0];
  int D = static_cast<int>(total);
  out.A = Mat(D, D);
  out.B = Mat(D, D);
  for (std::size_t x = 0; x < bl.size(); ++x) {
    const int ox = bl[x].no, vx = n - ox;
    Mat O = bl[x].C->cols(0, ox), V = bl[x].C->cols(ox, vx);
    // Coulomb-type coupling, all spin blocks.
    for (std::size_t y = 0; y < bl.size(); ++y) {
      const int oy = bl[y].no, vy = n - oy;
      double cj = un ? 1.0 : spin == Spin::Singlet ? 2.0 : 0.0;
      if (cj != 0) {
        auto g = transform(s.g, O, V, bl[y].C->cols(0, oy), bl[y].C->cols(oy, vy));
        std::size_t q = 0;
        for (std::size_t i = 0; i < dims[x]; ++i)
          for (std::size_t j = 0; j < dims[y]; ++j, ++q) {
            out.A(static_cast<int>(off[x] + i), static_cast<int>(off[y] + j)) += cj * g[q];
            out.B(static_cast<int>(off[x] + i), static_cast<int>(off[y] + j)) += cj * g[q];
          }
      }
    }
    auto gd = transform(s.g, O, O, V, V);   // (ij|ab)
    auto ge = transform(s.g, O, V, O, V);   // (ia|jb), used as (ib|ja)
    auto id = [&](int i, int a) { return static_cast<int>(off[x]) + i * vx + a; };
    for (int i = 0; i < ox; ++i)
      for (int a = 0; a < vx; ++a)
        for (int j = 0; j < ox; ++j)
          for (int b = 0; b < vx; ++b) {
            out.A(id(i, a), id(j, b)) -= gd[((static_cast<std::size_t>(i) * ox + j) * vx + a) * vx + b];
            out.B(id(i, a), id(j, b)) -= ge[((static_cast<std::size_t>(i) * vx + b) * ox + j) * vx + a];
            if (i == j) out.A(id(i, a), id(j, b)) += bl[x].F(ox + a, ox + b);
            if (a == b) out.A(id(i, a), id(j, b)) -= bl[x].F(i, j);
          }
  }
  return out;
}

std::vector<double> ov_block(const ScfResult& r, const Mat& M, Spin spin) {
  std::vector<double> out;
  auto put = [&](const Mat& C, int no) {
    Mat m = C.cols(0, no).t() * M * C.cols(no, C.c - no);
    out.insert(out.end(), m.a.begin(), m.a.end());
  };
  put(r.Ca, r.na);
  if (spin == Spin::Unrestricted) put(r.Cb, r.nb);
  return out;
}

Stability stability(const System& s, const ScfResult& r) {
  if (r.ref == Ref::ROHF) throw Error("stability analysis is available for RHF and UHF");
  Stability st;
  auto lowest = [&](Spin sp, std::vector<double>& vec) {
    AB ab = build_ab(s, r, sp);
    if (ab.A.r == 0) return 0.0;
    Eig e = eigh(ab.A + ab.B);
    vec.resize(ab.A.r);
    for (int i = 0; i < ab.A.r; ++i) vec[i] = e.v(i, 0);
    return e.w[0];
  };
  if (r.ref == Ref::RHF) {
    st.internal = lowest(Spin::Singlet, st.vec_internal);
    st.external = lowest(Spin::Triplet, st.vec_external);
  } else {
    st.internal = lowest(Spin::Unrestricted, st.vec_internal);
  }
  return st;
}

namespace {

struct Solution {
  std::vector<double> w;
  Mat X, Y;  // rows: excitations
};

Solution solve_response(const AB& ab, Response kind) {
  Solution out;
  int n = ab.A.r;
  if (kind == Response::CIS) {
    Eig e = eigh(ab.A);
    out.w = e.w;
    out.X = e.v.t();
    out.Y = Mat(n, n);
    return out;
  }
  Mat M = ab.A - ab.B, P = ab.A + ab.B;
  Eig em = eigh(M);
  if (n && em.w[0] <= 1e-10) throw Error("TDHF: the reference is unstable (A-B is not positive definite)");
  Mat h = sym_power(M, 0.5);
  Eig e = eigh(h * P * h);
  out.X = out.Y = Mat(n, n);
  Mat hi = sym_power(M, -0.5);
  Mat XpY = h * e.v, XmY = hi * e.v;
  for (int k = 0; k < n; ++k) {
    if (e.w[k] <= 0) throw Error("TDHF: the reference is unstable (imaginary excitation)");
    double w = std::sqrt(e.w[k]);
    out.w.push_back(w);
    for (int i = 0; i < n; ++i) {
      double p = XpY(i, k) / std::sqrt(w), m = XmY(i, k) * std::sqrt(w);
      out.X(k, i) = 0.5 * (p + m);
      out.Y(k, i) = 0.5 * (p - m);
    }
  }
  return out;
}

}  // namespace

std::vector<Excitation> excited(const System& s, const ScfResult& r, Response kind, int nstates, bool triplets) {
  if (r.ref == Ref::ROHF) throw Error("excited states need an RHF or UHF reference");
  std::vector<Excitation> out;
  auto d = dipole(s.bs, {0, 0, 0});
  auto add = [&](Spin sp) {
    AB ab = build_ab(s, r, sp);
    Solution so = solve_response(ab, kind);
    std::array<std::vector<double>, 3> mu;
    for (int k = 0; k < 3; ++k) mu[k] = ov_block(r, d[k], sp);
    for (std::size_t st = 0; st < so.w.size(); ++st) {
      if (nstates >= 0 && static_cast<int>(st) >= nstates) break;
      Excitation e;
      e.w = so.w[st];
      e.triplet = sp == Spin::Triplet;
      if (sp != Spin::Triplet)
        for (int k = 0; k < 3; ++k) {
          for (std::size_t i = 0; i < mu[k].size(); ++i)
            e.tdip[k] -= (so.X(static_cast<int>(st), static_cast<int>(i)) + so.Y(static_cast<int>(st), static_cast<int>(i))) * mu[k][i];
          if (sp == Spin::Singlet) e.tdip[k] *= std::sqrt(2.0);
        }
      e.f = 2.0 / 3.0 * e.w * dot(e.tdip, e.tdip);
      std::vector<std::pair<double, int>> amp;
      for (int i = 0; i < so.X.c; ++i) amp.push_back({-std::fabs(so.X(static_cast<int>(st), i)), i});
      std::stable_sort(amp.begin(), amp.end());
      for (std::size_t k = 0; k < amp.size() && k < 3; ++k) {
        if (-amp[k].first < 0.15) break;
        int id = amp[k].second, nv = r.Ca.c - r.na, no = r.na, base = 0;
        std::string tag;
        if (sp == Spin::Unrestricted) {
          tag = "a";
          if (static_cast<std::size_t>(id) >= ab.na) base = static_cast<int>(ab.na), nv = r.Ca.c - r.nb, no = r.nb, tag = "b";
        }
        int i = (id - base) / nv, a = (id - base) % nv;
        e.top.push_back({std::to_string(i + 1) + tag + "->" + std::to_string(no + a + 1) + tag, so.X(static_cast<int>(st), id)});
      }
      out.push_back(e);
    }
  };
  if (r.ref == Ref::UHF) add(Spin::Unrestricted);
  else {
    add(Spin::Singlet);
    if (triplets) add(Spin::Triplet);
  }
  std::stable_sort(out.begin(), out.end(), [](const Excitation& a, const Excitation& b) { return a.w < b.w; });
  return out;
}

Mat polarisability_sos(const System& s, const ScfResult& r) {
  auto ex = excited(s, r, Response::TDHF, -1, false);
  Mat a(3, 3);
  for (auto& e : ex)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) a(i, j) += 2 * e.tdip[i] * e.tdip[j] / e.w;
  return a;
}

}  // namespace orb
