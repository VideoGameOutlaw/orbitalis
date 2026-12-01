// One- and two-electron integrals over contracted shells, and their geometric derivatives.
#pragma once
#include <functional>
#include <vector>

#include "orbitalis/basis.hpp"

namespace orb {

/// F_m(T) = int_0^1 t^(2m) exp(-T t^2) dt for m = 0..mmax.
void boys(int mmax, double T, double* F);
constexpr int BOYS_MAX = 24;

// Hermite index tables, graded by total order so that a lower order is a prefix of a higher one.
inline int nherm(int L) { return (L + 1) * (L + 2) * (L + 3) / 6; }
int herm_index(int t, int u, int v);

/// Hermite expansion of a set of shell-pair products (or of their derivatives).
struct PrimPair {
  double p;
  Vec3 P;
  std::vector<double> E;   // nfun x nherm(L)
  std::vector<double> Es;  // same with the sign (-1)^(t+u+v), as used for a ket
  double bound;
};
struct Pair {
  int na = 0, nb = 0, blocks = 1, L = 0;
  int nfun() const { return blocks * na * nb; }
  std::vector<PrimPair> prim;
};

/// A derivative operator on the pair: orders of d/dA and d/dB per Cartesian direction.
struct PairDeriv {
  std::array<int, 3> a{}, b{};
};

/// Function rows are ordered [derivative block][a][b].
Pair make_pair(const Shell& A, const Shell& B, const std::vector<PairDeriv>& ders = {PairDeriv{}});
/// The six first derivatives Ax Ay Az Bx By Bz.
const std::vector<PairDeriv>& first_derivs();
/// All 36 second derivatives in row-major order over (Ax..Bz)^2.
const std::vector<PairDeriv>& second_derivs();

/// Hermite Coulomb tensor R_tuv(alpha, PQ) up to order L, scaled by `scale`.
void hermite_coulomb(int L, double alpha, const Vec3& PQ, double scale, double* R);

// Contractions of a pair with one-electron operators; each returns nfun() values.
void pair_overlap(const Pair& p, double* out);
/// int f (x-C)^e, total order of e at most 2.
void pair_moment(const Pair& p, const Vec3& C, const std::array<int, 3>& e, double* out);
/// sum over unit charge at C of int f / |r-C|; dC optionally adds derivatives with respect to C.
void pair_coulomb(const Pair& p, const Vec3& C, const std::array<int, 3>& dC, double* out);

Mat overlap(const Basis& b);
Mat kinetic(const Basis& b);
Mat nuclear(const Basis& b, const Molecule& mol);
std::array<Mat, 3> dipole(const Basis& b, const Vec3& origin);
/// xx xy xz yy yz zz
std::array<Mat, 6> second_moment(const Basis& b, const Vec3& origin);
/// Antisymmetric real matrices <a| r x nabla |b>; the operator is -i times these.
std::array<Mat, 3> angular_momentum(const Basis& b, const Vec3& origin);
/// <a| nabla |b>
std::array<Mat, 3> nabla(const Basis& b);

/// (ab|cd) by McMurchie-Davidson; out has bra.nfun() x ket.nfun() entries.
void eri_md(const Pair& bra, const Pair& ket, double* out);
/// Independent route: Rys quadrature over Cartesian primitives.
void eri_rys(const Shell& a, const Shell& b, const Shell& c, const Shell& d, double* out);
/// n-point Rys rule for the weight exp(-T t^2) on [0, 1]: squared nodes and weights.
void rys_rule(int n, double T, double* t2, double* w);

/// Packed two-electron integrals with eightfold symmetry.
struct Eri {
  int n = 0;
  std::vector<double> v;
  std::size_t computed = 0, screened = 0;
  static std::size_t ij(std::size_t i, std::size_t j) { return i >= j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i; }
  double operator()(int i, int j, int k, int l) const {
    return v[ij(ij(static_cast<std::size_t>(i), static_cast<std::size_t>(j)), ij(static_cast<std::size_t>(k), static_cast<std::size_t>(l)))];
  }
};
/// Computes every integral with the Schwarz bound above threshold.
Eri compute_eri(const Basis& b, double threshold = 1e-13, bool use_rys = false);
/// Schwarz bounds sqrt((ab|ab)) per shell pair.
Mat schwarz(const Basis& b);

/// Coulomb and exchange matrices for symmetric densities, built together.
void build_jk(const Eri& g, const std::vector<const Mat*>& D, std::vector<Mat>& J, std::vector<Mat>& K);

}  // namespace orb
