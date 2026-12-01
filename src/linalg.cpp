#include "orbitalis/linalg.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <numeric>
#include <thread>

namespace orb {

namespace {
int g_threads = 4;
thread_local bool tl_inside = false;
}  // namespace

void set_max_threads(int n) { g_threads = std::clamp(n, 1, 4); }
int max_threads() {
  unsigned hc = std::thread::hardware_concurrency();
  return std::min(g_threads, hc == 0 ? 1 : static_cast<int>(hc));
}

void parallel_for(int n, const std::function<void(int)>& f) {
  int nt = std::min(max_threads(), n);
  if (nt <= 1 || tl_inside) {
    for (int i = 0; i < n; ++i) f(i);
    return;
  }
  std::atomic<int> next{0};
  std::exception_ptr err;
  std::mutex mu;
  auto work = [&] {
    tl_inside = true;
    try {
      for (int i; (i = next.fetch_add(1)) < n;) f(i);
    } catch (...) {
      std::lock_guard<std::mutex> lk(mu);
      if (!err) err = std::current_exception();
      next.store(n);
    }
    tl_inside = false;
  };
  std::vector<std::thread> ts;
  for (int t = 1; t < nt; ++t) ts.emplace_back(work);
  work();
  for (auto& t : ts) t.join();
  if (err) std::rethrow_exception(err);
}

Mat Mat::identity(int n) {
  Mat m(n, n);
  for (int i = 0; i < n; ++i) m(i, i) = 1.0;
  return m;
}
Mat Mat::t() const {
  Mat m(c, r);
  for (int i = 0; i < r; ++i)
    for (int j = 0; j < c; ++j) m(j, i) = (*this)(i, j);
  return m;
}
Mat Mat::cols(int from, int count) const {
  Mat m(r, count);
  for (int i = 0; i < r; ++i)
    for (int j = 0; j < count; ++j) m(i, j) = (*this)(i, from + j);
  return m;
}
Mat& Mat::operator+=(const Mat& o) {
  if (r != o.r || c != o.c) throw Error("matrix shape mismatch in addition");
  for (std::size_t i = 0; i < a.size(); ++i) a[i] += o.a[i];
  return *this;
}
Mat& Mat::operator-=(const Mat& o) {
  if (r != o.r || c != o.c) throw Error("matrix shape mismatch in subtraction");
  for (std::size_t i = 0; i < a.size(); ++i) a[i] -= o.a[i];
  return *this;
}
Mat& Mat::operator*=(double s) {
  for (double& x : a) x *= s;
  return *this;
}
Mat operator+(Mat a, const Mat& b) { return a += b; }
Mat operator-(Mat a, const Mat& b) { return a -= b; }
Mat operator*(double s, Mat a) { return a *= s; }
Mat operator*(const Mat& a, const Mat& b) {
  if (a.c != b.r) throw Error("matrix shape mismatch in product");
  Mat m(a.r, b.c);
  gemm(a.r, b.c, a.c, a.a.data(), b.a.data(), m.a.data());
  return m;
}
double dot(const Mat& a, const Mat& b) {
  double s = 0;
  for (std::size_t i = 0; i < a.a.size(); ++i) s += a.a[i] * b.a[i];
  return s;
}
double max_abs(const Mat& a) {
  double s = 0;
  for (double x : a.a) s = std::max(s, std::fabs(x));
  return s;
}
double norm(const Mat& a) { return std::sqrt(dot(a, a)); }

void gemm(int m, int n, int k, const double* A, const double* B, double* C) {
  if (m == 0 || n == 0 || k == 0) return;
  constexpr int KB = 128;
  const std::size_t N = static_cast<std::size_t>(n), K = static_cast<std::size_t>(k);
  auto rows = [&](int i0, int i1) {
    for (int kb = 0; kb < k; kb += KB) {
      int ke = std::min(k, kb + KB);
      for (int i = i0; i < i1; ++i) {
        double* ci = C + static_cast<std::size_t>(i) * N;
        const double* ai = A + static_cast<std::size_t>(i) * K;
        int p = kb;
        for (; p + 3 < ke; p += 4) {
          const double x0 = ai[p], x1 = ai[p + 1], x2 = ai[p + 2], x3 = ai[p + 3];
          if (x0 == 0 && x1 == 0 && x2 == 0 && x3 == 0) continue;
          const double* b0 = B + static_cast<std::size_t>(p) * N;
          const double *b1 = b0 + N, *b2 = b1 + N, *b3 = b2 + N;
          for (int j = 0; j < n; ++j) ci[j] += x0 * b0[j] + x1 * b1[j] + x2 * b2[j] + x3 * b3[j];
        }
        for (; p < ke; ++p) {
          const double x = ai[p];
          if (x == 0) continue;
          const double* b = B + static_cast<std::size_t>(p) * N;
          for (int j = 0; j < n; ++j) ci[j] += x * b[j];
        }
      }
    }
  };
  double work = static_cast<double>(m) * n * k;
  if (work < 1e6 || m < 4) {
    rows(0, m);
    return;
  }
  int blocks = std::min(m, 16);
  parallel_for(blocks, [&](int b) {
    int i0 = static_cast<int>(static_cast<long>(m) * b / blocks), i1 = static_cast<int>(static_cast<long>(m) * (b + 1) / blocks);
    rows(i0, i1);
  });
}

Eig eigh(const Mat& A) {
  const int n = A.r;
  if (A.r != A.c) throw Error("eigh needs a square matrix");
  Eig out;
  if (n == 0) return out;
  Mat z = A;
  std::vector<double> d(static_cast<std::size_t>(n)), e(static_cast<std::size_t>(n));
  auto D = [&](int i) -> double& { return d[static_cast<std::size_t>(i)]; };
  auto Es = [&](int i) -> double& { return e[static_cast<std::size_t>(i)]; };
  // Householder reduction to tridiagonal form, accumulating the transformation.
  for (int i = n - 1; i > 0; --i) {
    int l = i - 1;
    double h = 0, scale = 0;
    if (l > 0) {
      for (int k = 0; k <= l; ++k) scale += std::fabs(z(i, k));
      if (scale == 0.0) {
        Es(i) = z(i, l);
      } else {
        for (int k = 0; k <= l; ++k) {
          z(i, k) /= scale;
          h += z(i, k) * z(i, k);
        }
        double f = z(i, l), g = f >= 0 ? -std::sqrt(h) : std::sqrt(h);
        Es(i) = scale * g;
        h -= f * g;
        z(i, l) = f - g;
        f = 0;
        for (int j = 0; j <= l; ++j) {
          z(j, i) = z(i, j) / h;
          g = 0;
          for (int k = 0; k <= j; ++k) g += z(j, k) * z(i, k);
          for (int k = j + 1; k <= l; ++k) g += z(k, j) * z(i, k);
          Es(j) = g / h;
          f += Es(j) * z(i, j);
        }
        double hh = f / (h + h);
        for (int j = 0; j <= l; ++j) {
          double fj = z(i, j), gj = Es(j) - hh * fj;
          Es(j) = gj;
          for (int k = 0; k <= j; ++k) z(j, k) -= fj * Es(k) + gj * z(i, k);
        }
      }
    } else {
      Es(i) = z(i, l);
    }
    D(i) = h;
  }
  D(0) = 0;
  Es(0) = 0;
  std::vector<double> tmp(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    int l = i - 1;
    if (D(i) != 0.0) {
      std::fill(tmp.begin(), tmp.begin() + i, 0.0);
      for (int k = 0; k <= l; ++k) {
        double zik = z(i, k);
        for (int j = 0; j <= l; ++j) tmp[static_cast<std::size_t>(j)] += zik * z(k, j);
      }
      for (int k = 0; k <= l; ++k) {
        double zki = z(k, i);
        for (int j = 0; j <= l; ++j) z(k, j) -= tmp[static_cast<std::size_t>(j)] * zki;
      }
    }
    D(i) = z(i, i);
    z(i, i) = 1;
    for (int j = 0; j <= l; ++j) z(j, i) = z(i, j) = 0;
  }
  // Implicit QL on the tridiagonal matrix; rows of zt are the eigenvectors.
  Mat zt = z.t();
  for (int i = 1; i < n; ++i) Es(i - 1) = Es(i);
  Es(n - 1) = 0;
  for (int l = 0; l < n; ++l) {
    int iter = 0, m;
    do {
      for (m = l; m < n - 1; ++m) {
        double dd = std::fabs(D(m)) + std::fabs(D(m + 1));
        if (std::fabs(Es(m)) <= 1e-17 * dd || std::fabs(Es(m)) < 1e-300) break;
      }
      if (m != l) {
        if (iter++ == 200) throw Error("eigensolver did not converge (non-finite matrix?)");
        double g = (D(l + 1) - D(l)) / (2 * Es(l)), rr = std::hypot(g, 1.0);
        g = D(m) - D(l) + Es(l) / (g + (g >= 0 ? rr : -rr));
        double s = 1, c = 1, p = 0;
        int i;
        for (i = m - 1; i >= l; --i) {
          double f = s * Es(i), b = c * Es(i);
          Es(i + 1) = rr = std::hypot(f, g);
          if (rr == 0.0) {
            D(i + 1) -= p;
            Es(m) = 0;
            break;
          }
          s = f / rr;
          c = g / rr;
          g = D(i + 1) - p;
          rr = (D(i) - g) * s + 2 * c * b;
          D(i + 1) = g + (p = s * rr);
          g = c * rr - b;
          double *z1 = zt.row(i + 1), *z0 = zt.row(i);
          for (int k = 0; k < n; ++k) {
            double fz = z1[k];
            z1[k] = s * z0[k] + c * fz;
            z0[k] = c * z0[k] - s * fz;
          }
        }
        if (rr == 0.0 && i >= l) continue;
        D(l) -= p;
        Es(l) = g;
        Es(m) = 0;
      }
    } while (m != l);
  }
  std::vector<int> idx(static_cast<std::size_t>(n));
  std::iota(idx.begin(), idx.end(), 0);
  std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return D(x) < D(y); });
  out.w.resize(static_cast<std::size_t>(n));
  out.v = Mat(n, n);
  for (int j = 0; j < n; ++j) {
    int s = idx[static_cast<std::size_t>(j)];
    out.w[static_cast<std::size_t>(j)] = D(s);
    // Sign convention: the largest component is positive, so output does not depend on rounding history.
    int big = 0;
    for (int k = 1; k < n; ++k)
      if (std::fabs(zt(s, k)) > std::fabs(zt(s, big)) + 1e-9) big = k;
    double sg = zt(s, big) < 0 ? -1.0 : 1.0;
    for (int k = 0; k < n; ++k) out.v(k, j) = sg * zt(s, k);
  }
  return out;
}

Eig eigh_general(const Mat& A, const Mat& X) {
  Eig e = eigh(X.t() * A * X);
  e.v = X * e.v;
  return e;
}

Mat canonical_orthogonaliser(const Mat& S, double eps, int* dropped) {
  Eig e = eigh(S);
  int n = S.r, first = 0;
  while (first < n && e.w[static_cast<std::size_t>(first)] < eps) ++first;
  if (dropped) *dropped = first;
  Mat X(n, n - first);
  for (int j = first; j < n; ++j)
    for (int i = 0; i < n; ++i) X(i, j - first) = e.v(i, j) / std::sqrt(e.w[static_cast<std::size_t>(j)]);
  return X;
}

Mat sym_power(const Mat& S, double power) {
  Eig e = eigh(S);
  Mat L = e.v;
  for (int j = 0; j < S.r; ++j) {
    double w = e.w[static_cast<std::size_t>(j)];
    if (w <= 1e-14) throw Error("matrix is not positive definite");
    for (int i = 0; i < S.r; ++i) L(i, j) *= std::pow(w, power);
  }
  return L * e.v.t();
}

Mat solve(Mat A, Mat B) {
  int n = A.r;
  if (A.c != n || B.r != n) throw Error("solve: shape mismatch");
  for (int k = 0; k < n; ++k) {
    int p = k;
    for (int i = k + 1; i < n; ++i)
      if (std::fabs(A(i, k)) > std::fabs(A(p, k))) p = i;
    if (A(p, k) == 0.0) throw Error("singular linear system");
    if (p != k) {
      std::swap_ranges(A.row(k), A.row(k) + n, A.row(p));
      std::swap_ranges(B.row(k), B.row(k) + B.c, B.row(p));
    }
    for (int i = k + 1; i < n; ++i) {
      double f = A(i, k) / A(k, k);
      if (f == 0) continue;
      for (int j = k; j < n; ++j) A(i, j) -= f * A(k, j);
      for (int j = 0; j < B.c; ++j) B(i, j) -= f * B(k, j);
    }
  }
  for (int k = n - 1; k >= 0; --k)
    for (int j = 0; j < B.c; ++j) {
      double s = B(k, j);
      for (int i = k + 1; i < n; ++i) s -= A(k, i) * B(i, j);
      B(k, j) = s / A(k, k);
    }
  return B;
}

std::vector<double> solve_sym_pinv(const Mat& A, const std::vector<double>& b, double eps) {
  Eig e = eigh(A);
  int n = A.r;
  std::vector<double> x(static_cast<std::size_t>(n), 0.0);
  for (int k = 0; k < n; ++k) {
    double w = e.w[static_cast<std::size_t>(k)];
    if (std::fabs(w) < eps) continue;
    double p = 0;
    for (int i = 0; i < n; ++i) p += e.v(i, k) * b[static_cast<std::size_t>(i)];
    for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(i)] += e.v(i, k) * p / w;
  }
  return x;
}

}  // namespace orb
