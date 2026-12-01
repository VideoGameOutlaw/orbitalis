// Boys function: tabulated Taylor expansion for small T, closed form plus upward recursion beyond it.
#include <cmath>
#include <vector>

#include "orbitalis/integrals.hpp"

namespace orb {

namespace {
constexpr double TMAX = 46.0, STEP = 0.125;
constexpr int ORDER = 9, COLS = BOYS_MAX + ORDER + 1;

const std::vector<double>& table() {
  static const std::vector<double> t = [] {
    int rows = static_cast<int>(TMAX / STEP) + 2;
    std::vector<double> v(static_cast<std::size_t>(rows) * COLS);
    for (int i = 0; i < rows; ++i) {
      double T = i * STEP, e = std::exp(-T);
      double* f = v.data() + static_cast<std::size_t>(i) * COLS;
      // All terms of the ascending series are positive, so there is no cancellation.
      int m = COLS - 1;
      double term = 1.0 / (2 * m + 1), sum = term;
      for (int k = 1; k < 400; ++k) {
        term *= 2 * T / (2 * m + 2 * k + 1);
        sum += term;
        if (term < 1e-18 * sum) break;
      }
      f[m] = e * sum;
      for (; m > 0; --m) f[m - 1] = (2 * T * f[m] + e) / (2 * m - 1);
    }
    return v;
  }();
  return t;
}
}  // namespace

void boys(int mmax, double T, double* F) {
  if (T >= TMAX) {
    double e = T < 700 ? std::exp(-T) : 0.0;
    F[0] = 0.5 * std::sqrt(PI / T) * std::erf(std::sqrt(T));
    double i2 = 0.5 / T;
    for (int m = 0; m < mmax; ++m) F[m + 1] = ((2 * m + 1) * F[m] - e) * i2;
    return;
  }
  int i = static_cast<int>(T / STEP + 0.5);
  double d = i * STEP - T;
  const double* f = table().data() + static_cast<std::size_t>(i) * COLS + mmax;
  double s = f[ORDER];
  for (int k = ORDER; k > 0; --k) s = f[k - 1] + s * d / k;
  F[mmax] = s;
  double e = std::exp(-T);
  for (int m = mmax; m > 0; --m) F[m - 1] = (2 * T * F[m] + e) / (2 * m - 1);
}

}  // namespace orb
