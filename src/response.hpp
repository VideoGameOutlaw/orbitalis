// Internal: orbital response matrices shared by stability analysis and excited states.
#pragma once
#include "orbitalis/post.hpp"

namespace orb {
enum class Spin { Singlet, Triplet, Unrestricted };
struct AB {
  Mat A, B;
  std::size_t na = 0;  // size of the alpha (or only) block
};
AB build_ab(const System& s, const ScfResult& r, Spin spin);
/// Occupied-virtual block of an AO operator, flattened like the rows of A.
std::vector<double> ov_block(const ScfResult& r, const Mat& M, Spin spin);
}  // namespace orb
