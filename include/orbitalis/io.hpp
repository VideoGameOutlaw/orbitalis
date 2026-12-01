// Input format, JSON, cube and SVG output.
#pragma once
#include <map>
#include <string>

#include "orbitalis/geometry.hpp"

namespace orb {

struct Input {
  Molecule mol;
  Level level;
  std::vector<std::string> methods;  // scan
  // scan
  int scan_i = -1, scan_j = -1, scan_n = 0;
  double scan_a = 0, scan_b = 0;     // bohr
  std::vector<int> scan_move;
  // tasks
  int roots = 5;
  bool triplets = true, tdhf = false;
  int max_steps = 100, md_steps = 100;
  double md_dt = 0.2, temperature = 298.15, pressure = 101325;
  unsigned seed = 1;
  double bohr_per_unit = 1 / BOHR;
};
/// Parses the input text. Every malformed line raises Error with its line number.
Input parse_input(const std::string& text);

/// Minimal JSON builder: values are emitted in insertion order with shortest round-trip numbers.
class Json {
 public:
  static std::string num(double v);
  static std::string str(const std::string& s);
  static std::string arr(const std::vector<double>& v);
  static std::string mat(const Mat& m);
  Json& raw(const std::string& key, const std::string& value);
  Json& add(const std::string& key, double v) { return raw(key, num(v)); }
  Json& add(const std::string& key, const std::string& v) { return raw(key, str(v)); }
  Json& flag(const std::string& key, bool v) { return raw(key, v ? "true" : "false"); }
  std::string dump() const { return "{" + body + "}"; }

 private:
  std::string body;
};
std::string join(const std::vector<std::string>& items);
std::string atoms_json(const Molecule& m);

/// Gaussian cube text of an orbital (column) or, when C is null, of the density D.
std::string cube(const System& s, const Mat* C, int column, const Mat* D, int points, double margin);
/// Contour drawing of an orbital or density on the plane through the molecule.
std::string contour_svg(const System& s, const Mat* C, int column, const Mat* D, const std::string& title);
std::string levels_svg(const ScfResult& r, const std::string& title);
std::string convergence_svg(const ScfResult& r, const std::string& title);
struct Curve {
  std::string name;
  std::vector<double> x, y;
};
std::string curves_svg(const std::vector<Curve>& c, const std::string& title, const std::string& xlabel);

}  // namespace orb
