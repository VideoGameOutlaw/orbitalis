// Internal: the determinant space, exposed so tests can compare sigma with Slater-Condon elements.
#pragma once
#include <cstdint>

#include "orbitalis/post.hpp"

namespace orb {

struct StringSingle {
  int to, pq, sign;
};

struct CiSpace {
  int norb, na, nb;
  std::vector<double> h, g, hm;
  std::vector<std::uint64_t> sa, sb;
  std::vector<std::vector<StringSingle>> la, lb;
  mutable std::vector<std::vector<std::pair<int, double>>> ha, hb;

  CiSpace(int norb, int na, int nb, std::vector<double> h, std::vector<double> g);
  std::size_t dim() const { return sa.size() * sb.size(); }
  std::vector<double> diagonal() const;
  /// Slater-Condon matrix element between two determinants.
  double element(std::size_t I, std::size_t J) const;
  std::vector<double> sigma(const std::vector<double>& c) const;
  double spin_squared(const std::vector<double>& c) const;
  Mat rdm1(const std::vector<double>& c) const;

 private:
  std::vector<std::vector<std::pair<int, double>>> same_spin(const std::vector<std::vector<StringSingle>>& l) const;
};

CiSpace ci_space(const System& s, const Mat& C, int na, int nb, const FciOptions& o, double& ecore, Mat& Cact);

}  // namespace orb
