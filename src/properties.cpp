// One-electron properties, population analysis, natural orbitals and coupled-perturbed RHF.
#include <algorithm>
#include <cmath>

#include "orbitalis/post.hpp"

namespace orb {

Vec3 dipole_moment(const System& s, const Mat& D, const Vec3& o) {
  auto d = dipole(s.bs, o);
  Vec3 m{};
  for (int k = 0; k < 3; ++k) m[k] = -dot(D, d[k]);
  for (const Atom& a : s.mol.atoms) m = m + a.charge() * (a.x - o);
  return m;
}

std::array<double, 6> second_moments(const System& s, const Mat& D, const Vec3& o) {
  auto q = second_moment(s.bs, o);
  std::array<double, 6> m{};
  int k = 0;
  for (int i = 0; i < 3; ++i)
    for (int j = i; j < 3; ++j, ++k) {
      m[k] = -dot(D, q[k]);
      for (const Atom& a : s.mol.atoms) m[k] += a.charge() * (a.x[i] - o[i]) * (a.x[j] - o[j]);
    }
  return m;
}

namespace {
std::vector<double> charges(const System& s, const Mat& PS) {
  std::vector<double> q;
  for (const Atom& a : s.mol.atoms) q.push_back(a.charge());
  for (int i = 0; i < PS.r; ++i)
    if (s.bs.bf_atom[i] >= 0) q[s.bs.bf_atom[i]] -= PS(i, i);
  return q;
}
}  // namespace

std::vector<double> mulliken(const System& s, const Mat& D) { return charges(s, D * s.S); }
std::vector<double> loewdin(const System& s, const Mat& D) {
  Mat h = sym_power(s.S, 0.5);
  return charges(s, h * D * h);
}

Mat bond_orders(const System& s, const Mat& Da, const Mat& Db) {
  Mat A = Da * s.S, B = Db * s.S, o(s.mol.natom(), s.mol.natom());
  for (int i = 0; i < A.r; ++i)
    for (int j = 0; j < A.r; ++j) {
      int p = s.bs.bf_atom[i], q = s.bs.bf_atom[j];
      if (p >= 0 && q >= 0 && p != q) o(p, q) += 2 * (A(i, j) * A(j, i) + B(i, j) * B(j, i));
    }
  return o;
}

Naturals natural_orbitals(const System& s, const Mat& D) {
  Mat h = sym_power(s.S, 0.5), hi = sym_power(s.S, -0.5);
  Eig e = eigh(h * D * h);
  int n = D.r;
  Naturals r;
  Mat U(n, n);
  for (int k = 0; k < n; ++k) {
    r.occ.push_back(e.w[n - 1 - k]);
    for (int i = 0; i < n; ++i) U(i, k) = e.v(i, n - 1 - k);
  }
  r.C = hi * U;
  return r;
}

Vec3 hellmann_feynman(const System& s, const Mat& D, int at) {
  const Atom& A = s.mol.atoms[at];
  Vec3 f{};
  int nsh = static_cast<int>(s.bs.sh.size());
  for (int i = 0; i < nsh; ++i)
    for (int j = 0; j < nsh; ++j) {
      const Shell &a = s.bs.sh[i], &b = s.bs.sh[j];
      Pair p = make_pair(a, b);
      std::vector<double> t(p.nfun());
      for (int k = 0; k < 3; ++k) {
        std::array<int, 3> d{};
        d[k] = 1;
        pair_coulomb(p, A.x, d, t.data());
        int q = 0;
        for (int x = 0; x < a.nf; ++x)
          for (int y = 0; y < b.nf; ++y) f[k] += A.charge() * D(a.off + x, b.off + y) * t[q++];
      }
    }
  for (int b = 0; b < s.mol.natom(); ++b)
    if (b != at) {
      Vec3 r = A.x - s.mol.atoms[b].x;
      double d = norm(r);
      if (d > 0) f = f + (A.charge() * s.mol.atoms[b].charge() / (d * d * d)) * r;
    }
  return f;
}

std::vector<Mat> cphf(const System& s, const ScfResult& r, const std::vector<Mat>& B) {
  if (r.ref != Ref::RHF) throw Error("coupled-perturbed equations are implemented for RHF");
  int no = r.na, n = r.Ca.c, nv = n - no;
  Mat O = r.Ca.cols(0, no), V = r.Ca.cols(no, nv);
  std::vector<Mat> out;
  for (const Mat& b : B) {
    // Conjugate gradients on (A+B) U = -B, preconditioned by orbital energy differences.
    auto prec = [&](const Mat& x) {
      Mat y = x;
      for (int a = 0; a < nv; ++a)
        for (int i = 0; i < no; ++i) y(a, i) /= r.ea[no + a] - r.ea[i];
      return y;
    };
    auto apply = [&](const Mat& U) {
      Mat P = V * U * O.t();
      P += P.t();
      std::vector<Mat> J, K;
      build_jk(s.g, {&P}, J, K);
      Mat G = V.t() * (2.0 * J[0] - K[0]) * O;
      for (int a = 0; a < nv; ++a)
        for (int i = 0; i < no; ++i) G(a, i) += (r.ea[no + a] - r.ea[i]) * U(a, i);
      return G;
    };
    Mat U(nv, no), res = -1.0 * b, z = prec(res), p = z;
    double rz = dot(res, z), scale = std::max(norm(b), 1e-30);
    bool ok = norm(b) < 1e-13;
    for (int it = 0; it < 200 && !ok; ++it) {
      Mat Ap = apply(p);
      double pAp = dot(p, Ap);
      if (pAp <= 0) throw Error("CPHF: the reference is unstable");
      double al = rz / pAp;
      U += al * p;
      res -= al * Ap;
      if (norm(res) < 1e-11 * std::max(1.0, scale)) {
        ok = true;
        break;
      }
      z = prec(res);
      double rz2 = dot(res, z);
      p = z + (rz2 / rz) * p;
      rz = rz2;
    }
    if (!ok) throw Error("CPHF did not converge");
    out.push_back(U);
  }
  return out;
}

Mat polarisability(const System& s, const ScfResult& r) {
  auto d = dipole(s.bs, {0, 0, 0});
  int no = r.na, nv = r.Ca.c - no;
  std::vector<Mat> B;
  for (auto& m : d) B.push_back(r.Ca.cols(no, nv).t() * m * r.Ca.cols(0, no));
  auto U = cphf(s, r, B);
  Mat a(3, 3);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) a(i, j) = -4 * dot(U[i], B[j]);
  return 0.5 * (a + a.t());
}

}  // namespace orb
