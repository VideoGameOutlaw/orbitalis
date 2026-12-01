// Dense linear algebra: row-major matrices, products, symmetric eigenproblem, solvers.
#pragma once
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace orb {

/// Every user-visible failure is reported through this type.
struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Mat {
  int r = 0, c = 0;
  std::vector<double> a;
  Mat() = default;
  Mat(int rows, int cols, double v = 0.0)
      : r(rows), c(cols), a(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols), v) {}
  double& operator()(int i, int j) { return a[static_cast<std::size_t>(i) * static_cast<std::size_t>(c) + static_cast<std::size_t>(j)]; }
  double operator()(int i, int j) const { return a[static_cast<std::size_t>(i) * static_cast<std::size_t>(c) + static_cast<std::size_t>(j)]; }
  double* row(int i) { return a.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(c); }
  const double* row(int i) const { return a.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(c); }
  static Mat identity(int n);
  Mat t() const;
  Mat cols(int from, int count) const;
  Mat& operator+=(const Mat& o);
  Mat& operator-=(const Mat& o);
  Mat& operator*=(double s);
};

Mat operator+(Mat a, const Mat& b);
Mat operator-(Mat a, const Mat& b);
Mat operator*(double s, Mat a);
Mat operator*(const Mat& a, const Mat& b);
/// Sum over all elements of a(i,j) b(i,j).
double dot(const Mat& a, const Mat& b);
double max_abs(const Mat& a);
double norm(const Mat& a);

/// C += A B for row-major blocks (m x k)(k x n). Threaded for large products, bitwise deterministic.
void gemm(int m, int n, int k, const double* A, const double* B, double* C);

struct Eig {
  std::vector<double> w;  // ascending
  Mat v;                  // eigenvectors in columns
};
/// Symmetric eigenproblem (Householder tridiagonalisation, implicit QL).
Eig eigh(const Mat& a);
/// Generalised problem A x = w S x through a supplied orthogonaliser X.
Eig eigh_general(const Mat& a, const Mat& X);
/// Canonical orthogonaliser: columns span the overlap space with eigenvalues above eps.
Mat canonical_orthogonaliser(const Mat& S, double eps, int* dropped = nullptr);
/// S^(power) through the eigenbasis.
Mat sym_power(const Mat& S, double power);
/// Solve A X = B by LU with partial pivoting. Throws on a singular matrix.
Mat solve(Mat A, Mat B);
/// Minimum norm solution of a symmetric system, dropping eigenvalues below eps.
std::vector<double> solve_sym_pinv(const Mat& A, const std::vector<double>& b, double eps);

/// Runs f(i) for i in [0, n) on at most four threads; f must write to disjoint memory.
void parallel_for(int n, const std::function<void(int)>& f);
void set_max_threads(int n);
int max_threads();

}  // namespace orb
