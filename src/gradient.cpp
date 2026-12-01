// Analytic first derivatives and the analytic RHF Hessian. Derivative integrals are ordinary integrals over
// shell pairs whose Hermite expansion has been differentiated, so both routines share the energy code path.
#include <algorithm>
#include <cmath>

#include "orbitalis/geometry.hpp"

namespace orb {

namespace {

struct Pairs {
  int n;
  std::vector<std::pair<int, int>> id;
  std::vector<Pair> p0, p1, p2;
  std::vector<double> Q;
};

Pairs shell_pairs(const Basis& b, bool second) {
  Pairs p;
  p.n = static_cast<int>(b.sh.size());
  for (int i = 0; i < p.n; ++i)
    for (int j = 0; j <= i; ++j) p.id.push_back({i, j});
  std::size_t m = p.id.size();
  p.p0.resize(m), p.p1.resize(m), p.p2.resize(second ? m : 0), p.Q.resize(m);
  parallel_for(static_cast<int>(m), [&](int k) {
    auto [i, j] = p.id[k];
    p.p0[k] = make_pair(b.sh[i], b.sh[j]);
    p.p1[k] = make_pair(b.sh[i], b.sh[j], first_derivs());
    if (second) p.p2[k] = make_pair(b.sh[i], b.sh[j], second_derivs());
    auto diag = [](const Pair& x) {
      int n = x.nfun();
      std::vector<double> t(static_cast<std::size_t>(n) * n);
      eri_md(x, x, t.data());
      double v = 0;
      for (int q = 0; q < n; ++q) v = std::max(v, std::fabs(t[static_cast<std::size_t>(q) * n + q]));
      return std::sqrt(v);
    };
    p.Q[k] = std::max(diag(p.p0[k]), diag(p.p1[k]));
  });
  return p;
}

// Two-particle density of a quartet, symmetrised over the eight permutations.
void gamma(const Basis& b, int i, int j, int k, int l, const Mat& D, const Mat& Da, const Mat& Db, double cx, std::vector<double>& G) {
  const Shell &A = b.sh[i], &B = b.sh[j], &C = b.sh[k], &E = b.sh[l];
  G.resize(static_cast<std::size_t>(A.nf) * B.nf * C.nf * E.nf);
  std::size_t q = 0;
  for (int x = A.off; x < A.off + A.nf; ++x)
    for (int y = B.off; y < B.off + B.nf; ++y)
      for (int z = C.off; z < C.off + C.nf; ++z)
        for (int w = E.off; w < E.off + E.nf; ++w)
          G[q++] = D(x, y) * D(z, w) -
                   0.5 * cx * (Da(x, z) * Da(y, w) + Da(x, w) * Da(y, z) + Db(x, z) * Db(y, w) + Db(x, w) * Db(y, z));
}

PairDeriv plus(PairDeriv a, const PairDeriv& b) {
  for (int k = 0; k < 3; ++k) a.a[k] += b.a[k], a.b[k] += b.b[k];
  return a;
}

/// Derivative blocks of T + V + external terms for one shell pair: first index runs over 6 (or 36) pair derivatives.
/// v has ders.size() x nfun entries for the operator without the derivative of the nuclear positions.
void core_blocks(const System& s, const Shell& a, const Shell& b, const std::vector<PairDeriv>& ders, std::vector<double>& v) {
  int n = a.nf * b.nf, nd = static_cast<int>(ders.size());
  v.assign(static_cast<std::size_t>(nd) * n, 0.0);
  std::vector<PairDeriv> kin;
  for (auto& d : ders)
    for (int k = 0; k < 3; ++k) {
      PairDeriv e;
      e.b[k] = 2;
      kin.push_back(plus(d, e));
    }
  Pair pk = make_pair(a, b, kin), p = make_pair(a, b, ders);
  std::vector<double> t(std::max(pk.nfun(), p.nfun()));
  pair_overlap(pk, t.data());
  for (int d = 0; d < nd; ++d)
    for (int k = 0; k < 3; ++k)
      for (int q = 0; q < n; ++q) v[static_cast<std::size_t>(d) * n + q] -= 0.5 * t[(static_cast<std::size_t>(d) * 3 + k) * n + q];
  for (const Atom& at : s.mol.atoms) {
    if (at.charge() == 0) continue;
    pair_coulomb(p, at.x, {0, 0, 0}, t.data());
    for (int q = 0; q < nd * n; ++q) v[q] -= at.charge() * t[q];
  }
  for (int k = 0; k < 3; ++k)
    if (s.field[k] != 0) {
      std::array<int, 3> e{};
      e[k] = 1;
      pair_moment(p, {0, 0, 0}, e, t.data());
      for (int q = 0; q < nd * n; ++q) v[q] += s.field[k] * t[q];
    }
  if (s.omega != 0)
    for (int k = 0; k < 3; ++k) {
      std::array<int, 3> e{};
      e[k] = 2;
      pair_moment(p, {0, 0, 0}, e, t.data());
      for (int q = 0; q < nd * n; ++q) v[q] += 0.5 * s.omega * s.omega * t[q];
    }
}

void nuclear_gradient(const System& s, std::vector<double>& g) {
  int na = s.mol.natom();
  for (int a = 0; a < na; ++a) {
    const Atom& A = s.mol.atoms[a];
    for (int k = 0; k < 3; ++k) g[3 * a + k] -= A.charge() * s.field[k];
    for (int b = 0; b < na; ++b) {
      if (b == a) continue;
      const Atom& B = s.mol.atoms[b];
      double z = A.charge() * B.charge();
      if (z == 0) continue;
      Vec3 r = A.x - B.x;
      double d = norm(r);
      for (int k = 0; k < 3; ++k) g[3 * a + k] -= z * r[k] / (d * d * d);
    }
  }
}

}  // namespace

std::vector<double> scf_gradient(const System& s, const ScfResult& r, const ScfOptions& o) {
  const Basis& b = s.bs;
  const int na = s.mol.natom(), ng = 3 * na, n = static_cast<int>(b.sh.size());
  const Mat D = r.D();
  const double cx = o.xc ? o.xc->hf_exchange : 1.0;
  const Mat W = r.Da * r.Fa * r.Da + r.Db * r.Fb * r.Db;
  std::vector<double> g(ng, 0.0);
  nuclear_gradient(s, g);
  // One-electron part.
  std::vector<std::vector<double>> part(n, std::vector<double>(ng, 0.0));
  parallel_for(n, [&](int i) {
    auto& gi = part[i];
    std::vector<double> v, t;
    for (int j = 0; j < n; ++j) {
      const Shell &A = b.sh[i], &B = b.sh[j];
      core_blocks(s, A, B, first_derivs(), v);
      Pair p1 = make_pair(A, B, first_derivs()), p0 = make_pair(A, B);
      t.assign(p1.nfun(), 0.0);
      pair_overlap(p1, t.data());
      int nn = A.nf * B.nf;
      for (int d = 0; d < 6; ++d) {
        int at = d < 3 ? A.atom : B.atom;
        if (at < 0) continue;
        double x = 0;
        for (int q = 0; q < nn; ++q) {
          int m = A.off + q / B.nf, k = B.off + q % B.nf;
          x += D(m, k) * v[static_cast<std::size_t>(d) * nn + q] - W(m, k) * t[static_cast<std::size_t>(d) * nn + q];
        }
        gi[3 * at + d % 3] += x;
      }
      for (int c = 0; c < na; ++c) {
        if (s.mol.atoms[c].charge() == 0) continue;
        for (int k = 0; k < 3; ++k) {
          std::array<int, 3> e{};
          e[k] = 1;
          pair_coulomb(p0, s.mol.atoms[c].x, e, t.data());
          for (int q = 0; q < nn; ++q) gi[3 * c + k] -= s.mol.atoms[c].charge() * D(A.off + q / B.nf, B.off + q % B.nf) * t[q];
        }
      }
    }
  });
  for (auto& p : part)
    for (int k = 0; k < ng; ++k) g[k] += p[k];
  // Two-electron part.
  Pairs P = shell_pairs(b, false);
  int np = static_cast<int>(P.id.size());
  part.assign(np, std::vector<double>(ng, 0.0));
  parallel_for(np, [&](int rev) {
    int ij = np - 1 - rev;
    auto [i, j] = P.id[ij];
    auto& gi = part[ij];
    std::vector<double> G, I;
    for (int kl = 0; kl <= ij; ++kl) {
      if (P.Q[ij] * P.Q[kl] < 1e-12) continue;
      auto [k, l] = P.id[kl];
      double f = (i != j ? 2 : 1) * (k != l ? 2 : 1) * (ij != kl ? 2 : 1) * 0.5;
      gamma(b, i, j, k, l, D, r.Da, r.Db, cx, G);
      int nb = P.p0[ij].nfun(), nk = P.p0[kl].nfun();
      I.resize(static_cast<std::size_t>(6) * nb * nk);
      eri_md(P.p1[ij], P.p0[kl], I.data());
      for (int d = 0; d < 6; ++d) {
        int at = b.sh[d < 3 ? i : j].atom;
        double x = 0;
        for (int q = 0; q < nb * nk; ++q) x += G[q] * I[static_cast<std::size_t>(d) * nb * nk + q];
        if (at >= 0) gi[3 * at + d % 3] += f * x;
      }
      eri_md(P.p0[ij], P.p1[kl], I.data());
      for (int d = 0; d < 6; ++d) {
        int at = b.sh[d < 3 ? k : l].atom;
        double x = 0;
        for (int bq = 0; bq < nb; ++bq)
          for (int kq = 0; kq < nk; ++kq) x += G[static_cast<std::size_t>(bq) * nk + kq] * I[(static_cast<std::size_t>(bq) * 6 + d) * nk + kq];
        if (at >= 0) gi[3 * at + d % 3] += f * x;
      }
    }
  });
  for (auto& p : part)
    for (int k = 0; k < ng; ++k) g[k] += p[k];
  if (o.xc) {
    auto x = xc_gradient(b, na, *o.grid, *o.xc, r.Da, r.Db);
    for (int k = 0; k < ng; ++k) g[k] += x[k];
  }
  return g;
}

Mat rhf_hessian(const System& s, const ScfResult& r) {
  if (r.ref != Ref::RHF) throw Error("the analytic Hessian is implemented for RHF");
  const Basis& b = s.bs;
  const int na = s.mol.natom(), ng = 3 * na, n = static_cast<int>(b.sh.size()), nbf = b.nbf, no = r.na, nmo = r.Ca.c, nv = nmo - no;
  const Mat D = r.D();
  const Mat W = r.Da * r.Fa * r.Da + r.Db * r.Fb * r.Db;
  Mat H(ng, ng);
  for (int a = 0; a < na; ++a)
    for (int c = 0; c < na; ++c) {
      if (a == c) continue;
      double z = s.mol.atoms[a].charge() * s.mol.atoms[c].charge();
      if (z == 0) continue;
      Vec3 x = s.mol.atoms[a].x - s.mol.atoms[c].x;
      double d = norm(x);
      for (int p = 0; p < 3; ++p)
        for (int q = 0; q < 3; ++q) {
          double v = z * (3 * x[p] * x[q] / std::pow(d, 5) - (p == q ? 1 / (d * d * d) : 0));
          H(3 * a + p, 3 * a + q) += v;
          H(3 * a + p, 3 * c + q) -= v;
        }
    }
  // Skeleton one-electron second derivatives, and first-derivative matrices of h and S.
  std::vector<Mat> hx(ng, Mat(nbf, nbf)), sx(ng, Mat(nbf, nbf));
  std::vector<Mat> Hp(n, Mat(ng, ng));
  parallel_for(n, [&](int i) {
    Mat& h = Hp[i];
    std::vector<double> v1, v2, t;
    for (int j = 0; j < n; ++j) {
      const Shell &A = b.sh[i], &B = b.sh[j];
      int nn = A.nf * B.nf;
      auto atom_of = [&](int d) { return 3 * (d < 3 ? A.atom : B.atom) + d % 3; };
      core_blocks(s, A, B, first_derivs(), v1);
      core_blocks(s, A, B, second_derivs(), v2);
      Pair p0 = make_pair(A, B), p1 = make_pair(A, B, first_derivs()), p2 = make_pair(A, B, second_derivs());
      t.assign(p2.nfun(), 0.0);
      std::vector<double> so1(p1.nfun());
      pair_overlap(p1, so1.data());
      pair_overlap(p2, t.data());
      auto tr = [&](const Mat& M, const double* x) {
        double y = 0;
        for (int q = 0; q < nn; ++q) y += M(A.off + q / B.nf, B.off + q % B.nf) * x[q];
        return y;
      };
      for (int d = 0; d < 6; ++d) {
        for (int q = 0; q < nn; ++q) {
          int m = A.off + q / B.nf, k = B.off + q % B.nf;
          hx[atom_of(d)](m, k) += v1[static_cast<std::size_t>(d) * nn + q];
          sx[atom_of(d)](m, k) += so1[static_cast<std::size_t>(d) * nn + q];
        }
        for (int e = 0; e < 6; ++e) {
          std::size_t off = static_cast<std::size_t>(d * 6 + e) * nn;
          h(atom_of(d), atom_of(e)) += tr(D, v2.data() + off) - tr(W, t.data() + off);
        }
      }
      for (int c = 0; c < na; ++c) {
        double Z = s.mol.atoms[c].charge();
        if (Z == 0) continue;
        for (int k = 0; k < 3; ++k) {
          std::array<int, 3> e{};
          e[k] = 1;
          pair_coulomb(p0, s.mol.atoms[c].x, e, t.data());
          for (int q = 0; q < nn; ++q) hx[3 * c + k](A.off + q / B.nf, B.off + q % B.nf) -= Z * t[q];
          pair_coulomb(p1, s.mol.atoms[c].x, e, t.data());
          for (int d = 0; d < 6; ++d) {
            double x = -Z * tr(D, t.data() + static_cast<std::size_t>(d) * nn);
            h(atom_of(d), 3 * c + k) += x;
            h(3 * c + k, atom_of(d)) += x;
          }
          for (int l = 0; l < 3; ++l) {
            auto e2 = e;
            e2[l]++;
            pair_coulomb(p0, s.mol.atoms[c].x, e2, t.data());
            h(3 * c + k, 3 * c + l) -= Z * tr(D, t.data());
          }
        }
      }
    }
  });
  for (auto& h : Hp) H += h;
  // Two-electron part: second-derivative energy terms and the skeleton Fock derivatives.
  Pairs P = shell_pairs(b, true);
  int np = static_cast<int>(P.id.size());
  const int groups = std::min(16, np);
  std::vector<Mat> Hg(groups, Mat(ng, ng));
  std::vector<std::vector<Mat>> Jg(groups), Kg(groups);
  parallel_for(groups, [&](int gr) {
    Jg[gr].assign(ng, Mat(nbf, nbf));
    Kg[gr].assign(ng, Mat(nbf, nbf));
    Mat& h = Hg[gr];
    std::vector<double> G, I;
    for (int ij = gr; ij < np; ij += groups) {
      auto [i, j] = P.id[ij];
      for (int kl = 0; kl < np; ++kl) {
        if (P.Q[ij] * P.Q[kl] < 1e-12) continue;
        auto [k, l] = P.id[kl];
        const Shell &A = b.sh[i], &B = b.sh[j], &C = b.sh[k], &E = b.sh[l];
        int nb = P.p0[ij].nfun(), nk = P.p0[kl].nfun();
        int at[4] = {A.atom, B.atom, C.atom, E.atom};
        double f = (i != j ? 2 : 1) * (k != l ? 2 : 1) * 0.5;
        gamma(b, i, j, k, l, D, r.Da, r.Db, 1.0, G);
        I.resize(static_cast<std::size_t>(36) * nb * nk);
        // (d2 bra | ket): the ket counterpart arises when the two pairs exchange roles.
        eri_md(P.p2[ij], P.p0[kl], I.data());
        for (int d = 0; d < 6; ++d)
          for (int e = 0; e < 6; ++e) {
            const double* x = I.data() + static_cast<std::size_t>(d * 6 + e) * nb * nk;
            double y = 0;
            for (int q = 0; q < nb * nk; ++q) y += G[q] * x[q];
            h(3 * at[d / 3] + d % 3, 3 * at[e / 3] + e % 3) += 2 * f * y;
          }
        // (d bra | d ket), both orders.
        if (kl <= ij) {
          double f2 = ij != kl ? 2 * f : f;
          eri_md(P.p1[ij], P.p1[kl], I.data());
          for (int d = 0; d < 6; ++d)
            for (int e = 0; e < 6; ++e) {
              double y = 0;
              for (int bq = 0; bq < nb; ++bq)
                for (int kq = 0; kq < nk; ++kq)
                  y += G[static_cast<std::size_t>(bq) * nk + kq] * I[((static_cast<std::size_t>(d) * nb + bq) * 6 + e) * nk + kq];
              int p = 3 * at[d / 3] + d % 3, q = 3 * at[2 + e / 3] + e % 3;
              h(p, q) += f2 * y;
              h(q, p) += f2 * y;
            }
        }
        eri_md(P.p1[ij], P.p0[kl], I.data());
        for (int d = 0; d < 6; ++d) {
          int x = 3 * at[d / 3] + d % 3;
          Mat &Jx = Jg[gr][x], &Kx = Kg[gr][x];
          const double* v = I.data() + static_cast<std::size_t>(d) * nb * nk;
          std::size_t q = 0;
          for (int m = A.off; m < A.off + A.nf; ++m)
            for (int u = B.off; u < B.off + B.nf; ++u)
              for (int c = C.off; c < C.off + C.nf; ++c)
                for (int w = E.off; w < E.off + E.nf; ++w, ++q) {
                  double y = v[q], fkl = k != l ? 2 : 1, fij = i != j ? 2 : 1;
                  Jx(m, u) += fkl * y * D(c, w);
                  if (i != j) Jx(u, m) += fkl * y * D(c, w);
                  Jx(c, w) += fij * y * D(m, u);
                  if (k != l) Jx(w, c) += fij * y * D(m, u);
                  Kx(m, c) += y * D(u, w);
                  if (i != j) Kx(u, c) += y * D(m, w);
                  if (k != l) Kx(m, w) += y * D(u, c);
                  if (i != j && k != l) Kx(u, w) += y * D(m, c);
                }
        }
      }
    }
  });
  std::vector<Mat> Fx(ng);
  for (int x = 0; x < ng; ++x) {
    Mat J(nbf, nbf), K(nbf, nbf);
    for (int g = 0; g < groups; ++g) J += Jg[g][x], K += Kg[g][x];
    Fx[x] = hx[x] + J - 0.5 * (K + K.t());
  }
  for (auto& h : Hg) H += h;
  // Orbital response.
  Mat O = r.Ca.cols(0, no), V = r.Ca.cols(no, nv), Ot = O.t(), Vt = V.t();
  auto G2 = [&](const Mat& P1) {
    std::vector<Mat> J, K;
    build_jk(s.g, {&P1}, J, K);
    return J[0] - 0.5 * K[0];
  };
  std::vector<Mat> B(ng), Doo(ng);
  for (int x = 0; x < ng; ++x) {
    Mat Soo = Ot * sx[x] * O;
    Doo[x] = -2.0 * (O * Soo * Ot);
    Mat rhs = Vt * (Fx[x] + G2(Doo[x])) * O, Sv = Vt * sx[x] * O;
    for (int a = 0; a < nv; ++a)
      for (int i = 0; i < no; ++i) rhs(a, i) -= Sv(a, i) * r.ea[i];
    B[x] = rhs;
  }
  auto U = cphf(s, r, B);
  for (int y = 0; y < ng; ++y) {
    Mat P1 = V * U[y] * Ot;
    Mat Dy = 2.0 * (P1 + P1.t()) + Doo[y];
    Mat Fy = Fx[y] + G2(Dy);
    // W = 1/2 D F D for a doubly occupied determinant.
    Mat t = Dy * r.Fa * D;
    Mat Wy = 0.5 * (t + t.t() + D * Fy * D);
    for (int x = 0; x < ng; ++x) H(x, y) += dot(Dy, Fx[x]) - dot(Wy, sx[x]);
  }
  return 0.5 * (H + H.t());
}

}  // namespace orb
