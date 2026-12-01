// The input language: one keyword per line plus geometry and basis blocks closed by `end`.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>

#include "orbitalis/io.hpp"

namespace orb {

namespace {

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

struct Line {
  int no;
  std::vector<std::string> t;
  [[noreturn]] void fail(const std::string& m) const { throw Error("input line " + std::to_string(no) + ": " + m); }
  double real(std::size_t i) const {
    if (i >= t.size()) fail("missing number after '" + t[0] + "'");
    std::size_t used = 0;
    double v = 0;
    try {
      v = std::stod(t[i], &used);
    } catch (...) {
      used = std::string::npos;
    }
    if (used != t[i].size() || !std::isfinite(v)) fail("'" + t[i] + "' is not a number");
    return v;
  }
  int integer(std::size_t i, int lo, int hi) const {
    double v = real(i);
    if (v != std::floor(v) || v < lo || v > hi) fail("'" + t[i] + "' must be an integer from " + std::to_string(lo) + " to " + std::to_string(hi));
    return static_cast<int>(v);
  }
  const std::string& word(std::size_t i) const {
    if (i >= t.size()) fail("missing value after '" + t[0] + "'");
    return t[i];
  }
  bool yes(std::size_t i) const {
    if (t.size() <= i) return true;
    std::string v = lower(t[i]);
    if (v == "yes" || v == "on" || v == "true") return true;
    if (v == "no" || v == "off" || v == "false") return false;
    fail("expected yes or no");
  }
  void exactly(std::size_t n) const {
    if (t.size() != n) fail("'" + t[0] + "' takes " + std::to_string(n - 1) + " value(s)");
  }
};

}  // namespace

Input parse_input(const std::string& text) {
  if (text.size() > (1u << 22)) throw Error("input is too large");
  for (char c : text)
    if (c == '\0') throw Error("input contains a NUL byte");
  Input in;
  std::istringstream ss(text);
  std::string raw;
  int no = 0;
  bool have_geometry = false;
  std::vector<std::pair<Line, Atom>> atoms;
  auto next = [&](Line& l) {
    while (std::getline(ss, raw)) {
      ++no;
      auto cut = raw.find('#');
      if (cut != std::string::npos) raw.resize(cut);
      std::istringstream ls(raw);
      l = Line{no, {}};
      for (std::string w; ls >> w;) l.t.push_back(w);
      if (!l.t.empty()) return true;
    }
    return false;
  };
  Line l;
  while (next(l)) {
    std::string k = lower(l.t[0]);
    if (k == "geometry") {
      if (have_geometry) l.fail("geometry given twice");
      have_geometry = true;
      bool closed = false;
      while (next(l)) {
        if (lower(l.t[0]) == "end") {
          closed = true;
          break;
        }
        if (l.t.size() != 4) l.fail("expected: symbol x y z");
        Atom a;
        std::string s = l.t[0];
        if (s.size() > 1 && s[0] == '@') a.ghost = true, s = s.substr(1);
        try {
          a.Z = atomic_number(s);
        } catch (const Error& e) {
          l.fail(e.what());
        }
        for (int q = 0; q < 3; ++q) {
          a.x[q] = l.real(1 + q);
          if (std::fabs(a.x[q]) > 1e4) l.fail("coordinate is out of range");
        }
        if (atoms.size() >= 64) l.fail("at most 64 atoms");
        atoms.push_back({l, a});
      }
      if (!closed) throw Error("geometry block is not closed by 'end'");
    } else if (k == "basis_data") {
      std::string block;
      bool closed = false;
      while (std::getline(ss, raw)) {
        ++no;
        std::istringstream ls(raw);
        std::string w;
        ls >> w;
        if (lower(w) == "end") {
          closed = true;
          break;
        }
        block += raw + "\n";
      }
      if (!closed) throw Error("basis_data block is not closed by 'end'");
      in.level.def = parse_basis(block);
      in.level.basis = "custom";
    } else if (k == "units") {
      l.exactly(2);
      std::string u = lower(l.t[1]);
      if (u == "bohr") in.bohr_per_unit = 1;
      else if (u == "angstrom") in.bohr_per_unit = 1 / BOHR;
      else l.fail("units are angstrom or bohr");
    } else if (k == "method") {
      l.exactly(2);
      in.level.method = lower(l.t[1]);
    } else if (k == "methods") {
      if (l.t.size() < 2) l.fail("methods needs at least one name");
      in.methods.clear();
      for (std::size_t i = 1; i < l.t.size(); ++i) in.methods.push_back(lower(l.t[i]));
    } else if (k == "basis") {
      l.exactly(2);
      in.level.basis = lower(l.t[1]);
      if (in.level.basis != "custom") builtin_basis(in.level.basis, nullptr);
    } else if (k == "functions") {
      l.exactly(2);
      std::string v = lower(l.t[1]);
      if (v != "spherical" && v != "cartesian") l.fail("functions are spherical or cartesian");
      in.level.pure = v == "spherical";
      in.level.pure_set = true;
    } else if (k == "charge") {
      l.exactly(2);
      in.mol.charge = l.integer(1, -50, 50);
    } else if (k == "multiplicity") {
      l.exactly(2);
      in.mol.mult = l.integer(1, 1, 50);
    } else if (k == "unrestricted") {
      in.level.unrestricted = l.yes(1);
    } else if (k == "frozen") {
      l.exactly(2);
      in.level.frozen = l.integer(1, 0, 64);
    } else if (k == "grid") {
      l.exactly(2);
      in.level.grid = lower(l.t[1]);
      if (in.level.grid != "coarse" && in.level.grid != "medium" && in.level.grid != "fine") l.fail("grid is coarse, medium or fine");
    } else if (k == "diis") {
      in.level.scf.diis = l.yes(1);
    } else if (k == "newton") {
      in.level.scf.newton = l.yes(1);
    } else if (k == "follow_stability") {
      in.level.scf.follow_stability = l.yes(1);
    } else if (k == "guess") {
      l.exactly(2);
      std::string v = lower(l.t[1]);
      if (v != "core" && v != "gwh") l.fail("guess is gwh or core");
      in.level.scf.core_guess = v == "core";
    } else if (k == "mix") {
      l.exactly(2);
      in.level.scf.mix = l.real(1);
    } else if (k == "level_shift") {
      l.exactly(2);
      in.level.scf.level_shift = l.real(1);
      if (in.level.scf.level_shift < 0 || in.level.scf.level_shift > 100) l.fail("level shift must be between 0 and 100");
    } else if (k == "max_iterations") {
      l.exactly(2);
      in.level.scf.max_iter = l.integer(1, 1, 100000);
    } else if (k == "field") {
      l.exactly(4);
      for (int q = 0; q < 3; ++q) in.level.sys.field[q] = l.real(1 + q);
    } else if (k == "harmonic") {
      l.exactly(2);
      in.level.sys.omega = l.real(1);
      if (in.level.sys.omega < 0) l.fail("harmonic frequency must not be negative");
    } else if (k == "screen") {
      l.exactly(2);
      in.level.sys.screen = l.real(1);
      if (in.level.sys.screen < 0 || in.level.sys.screen > 1e-3) l.fail("screening threshold must be between 0 and 1e-3");
    } else if (k == "scan") {
      if (l.t.size() < 7 || lower(l.t[1]) != "bond") l.fail("expected: scan bond i j from to points [moving atoms]");
      in.scan_i = l.integer(2, 1, 64) - 1;
      in.scan_j = l.integer(3, 1, 64) - 1;
      in.scan_a = l.real(4);
      in.scan_b = l.real(5);
      in.scan_n = l.integer(6, 2, 400);
      if (in.scan_i == in.scan_j) l.fail("scan needs two different atoms");
      if (!(in.scan_a > 0) || !(in.scan_b > 0)) l.fail("scan distances must be positive");
      in.scan_move.clear();
      for (std::size_t i = 7; i < l.t.size(); ++i) in.scan_move.push_back(l.integer(i, 1, 64) - 1);
    } else if (k == "roots") {
      l.exactly(2);
      in.roots = l.integer(1, 1, 200);
    } else if (k == "triplets") {
      in.triplets = l.yes(1);
    } else if (k == "response") {
      l.exactly(2);
      std::string v = lower(l.t[1]);
      if (v != "cis" && v != "tdhf") l.fail("response is cis or tdhf");
      in.tdhf = v == "tdhf";
    } else if (k == "max_steps") {
      l.exactly(2);
      in.max_steps = l.integer(1, 0, 10000);
    } else if (k == "md_steps") {
      l.exactly(2);
      in.md_steps = l.integer(1, 0, 1000000);
    } else if (k == "md_dt") {
      l.exactly(2);
      in.md_dt = l.real(1);
      if (!(in.md_dt > 0)) l.fail("time step must be positive");
    } else if (k == "temperature") {
      l.exactly(2);
      in.temperature = l.real(1);
      if (!(in.temperature >= 0)) l.fail("temperature must not be negative");
    } else if (k == "pressure") {
      l.exactly(2);
      in.pressure = l.real(1);
      if (!(in.pressure > 0)) l.fail("pressure must be positive");
    } else if (k == "seed") {
      l.exactly(2);
      in.seed = static_cast<unsigned>(l.integer(1, 0, 2147483647));
    } else {
      l.fail("unknown keyword '" + l.t[0] + "'");
    }
  }
  if (!have_geometry || atoms.empty()) throw Error("input has no geometry");
  for (auto& [ln, a] : atoms) {
    a.x = in.bohr_per_unit * a.x;
    for (auto& b : in.mol.atoms)
      if (norm(a.x - b.x) < 1e-3 && !a.ghost && !b.ghost) ln.fail("two atoms share the same position");
    in.mol.atoms.push_back(a);
  }
  in.scan_a *= in.bohr_per_unit;
  in.scan_b *= in.bohr_per_unit;
  int na = in.mol.natom();
  if (in.scan_i >= na || in.scan_j >= na) throw Error("scan refers to an atom that does not exist");
  for (int m : in.scan_move)
    if (m >= na) throw Error("scan refers to an atom that does not exist");
  if (in.level.basis == "custom" && in.level.def.empty()) throw Error("basis custom needs a basis_data block");
  in.mol.spin_counts();
  return in;
}

std::string Json::num(double v) {
  if (!std::isfinite(v)) return "null";
  char b[40];
  for (int p = 9; p <= 17; ++p) {
    std::snprintf(b, sizeof b, "%.*g", p, v);
    if (std::strtod(b, nullptr) == v) break;
  }
  return b;
}
std::string Json::str(const std::string& s) {
  std::string o = "\"";
  char b[8];
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += static_cast<char>(c);
    else if (c < 0x20) {
      std::snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else o += static_cast<char>(c);
  }
  return o + "\"";
}
std::string join(const std::vector<std::string>& v) {
  std::string o = "[";
  for (std::size_t i = 0; i < v.size(); ++i) o += (i ? "," : "") + v[i];
  return o + "]";
}
std::string Json::arr(const std::vector<double>& v) {
  std::vector<std::string> s;
  for (double x : v) s.push_back(num(x));
  return join(s);
}
std::string Json::mat(const Mat& m) {
  std::vector<std::string> rows;
  for (int i = 0; i < m.r; ++i) rows.push_back(arr(std::vector<double>(m.row(i), m.row(i) + m.c)));
  return join(rows);
}
Json& Json::raw(const std::string& key, const std::string& value) {
  if (!body.empty()) body += ",";
  body += str(key) + ":" + value;
  return *this;
}
std::string atoms_json(const Molecule& m) {
  std::vector<std::string> v;
  for (auto& a : m.atoms) {
    Json j;
    j.add("element", symbol(a.Z));
    j.raw("bohr", Json::arr({a.x[0], a.x[1], a.x[2]}));
    if (a.ghost) j.flag("ghost", true);
    v.push_back(j.dump());
  }
  return join(v);
}

}  // namespace orb
