// One-electron matrices over a basis.
#include <cmath>

#include "orbitalis/integrals.hpp"

namespace orb {

namespace {

// Fills several matrices at once; fn receives a shell pair and writes nmat blocks of na*nb values.
void fill(const Basis& B, std::vector<Mat>& out, const std::vector<PairDeriv>& ders,
          const std::function<void(const Pair&, double*)>& fn) {
  for (Mat& m : out) m = Mat(B.nbf, B.nbf);
  parallel_for(static_cast<int>(B.sh.size()), [&](int i) {
    const Shell& a = B.sh[i];
    std::vector<double> buf;
    for (const Shell& b : B.sh) {
      Pair p = make_pair(a, b, ders);
      buf.assign(out.size() * a.nf * b.nf, 0.0);
      fn(p, buf.data());
      for (std::size_t m = 0; m < out.size(); ++m)
        for (int x = 0; x < a.nf; ++x)
          for (int y = 0; y < b.nf; ++y) out[m](a.off + x, b.off + y) = buf[(m * a.nf + x) * b.nf + y];
    }
  });
}

PairDeriv dB(int k, int order = 1) {
  PairDeriv d;
  d.b[k] = order;
  return d;
}

}  // namespace

Mat overlap(const Basis& b) {
  std::vector<Mat> m(1);
  fill(b, m, {PairDeriv{}}, [](const Pair& p, double* o) { pair_overlap(p, o); });
  return m[0];
}

Mat kinetic(const Basis& b) {
  std::vector<Mat> m(1);
  fill(b, m, {dB(0, 2), dB(1, 2), dB(2, 2)}, [](const Pair& p, double* o) {
    std::vector<double> t(p.nfun());
    pair_overlap(p, t.data());
    int n = p.na * p.nb;
    for (int k = 0; k < 3; ++k)
      for (int i = 0; i < n; ++i) o[i] -= 0.5 * t[k * n + i];
  });
  // Both triangles are evaluated; average away the rounding difference.
  return 0.5 * (m[0] + m[0].t());
}

Mat nuclear(const Basis& b, const Molecule& mol) {
  std::vector<Mat> m(1);
  fill(b, m, {PairDeriv{}}, [&](const Pair& p, double* o) {
    std::vector<double> t(p.nfun());
    for (const Atom& a : mol.atoms) {
      if (a.charge() == 0) continue;
      pair_coulomb(p, a.x, {0, 0, 0}, t.data());
      for (int i = 0; i < p.nfun(); ++i) o[i] -= a.charge() * t[i];
    }
  });
  return 0.5 * (m[0] + m[0].t());
}

std::array<Mat, 3> dipole(const Basis& b, const Vec3& origin) {
  std::vector<Mat> m(3);
  fill(b, m, {PairDeriv{}}, [&](const Pair& p, double* o) {
    for (int k = 0; k < 3; ++k) {
      std::array<int, 3> e{};
      e[k] = 1;
      pair_moment(p, origin, e, o + k * p.nfun());
    }
  });
  return {m[0], m[1], m[2]};
}

std::array<Mat, 6> second_moment(const Basis& b, const Vec3& origin) {
  std::vector<Mat> m(6);
  fill(b, m, {PairDeriv{}}, [&](const Pair& p, double* o) {
    int q = 0;
    for (int k = 0; k < 3; ++k)
      for (int l = k; l < 3; ++l) {
        std::array<int, 3> e{};
        e[k]++;
        e[l]++;
        pair_moment(p, origin, e, o + (q++) * p.nfun());
      }
  });
  return {m[0], m[1], m[2], m[3], m[4], m[5]};
}

std::array<Mat, 3> nabla(const Basis& b) {
  std::vector<Mat> m(3);
  fill(b, m, {dB(0), dB(1), dB(2)}, [](const Pair& p, double* o) {
    pair_overlap(p, o);
    for (int i = 0; i < p.nfun(); ++i) o[i] = -o[i];  // d/dr = -d/dB
  });
  return {m[0], m[1], m[2]};
}

std::array<Mat, 3> angular_momentum(const Basis& b, const Vec3& origin) {
  std::vector<Mat> m(3);
  fill(b, m, {dB(0), dB(1), dB(2)}, [&](const Pair& p, double* o) {
    int n = p.na * p.nb;
    std::vector<double> r[3];
    for (int k = 0; k < 3; ++k) {
      std::array<int, 3> e{};
      e[k] = 1;
      r[k].resize(p.nfun());
      pair_moment(p, origin, e, r[k].data());
    }
    for (int k = 0; k < 3; ++k) {
      int u = (k + 1) % 3, v = (k + 2) % 3;
      for (int i = 0; i < n; ++i) o[k * n + i] = -(r[u][v * n + i] - r[v][u * n + i]);
    }
  });
  return {m[0], m[1], m[2]};
}

}  // namespace orb
