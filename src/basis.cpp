#include "orbitalis/basis.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace orb {

double double_factorial(int n) {
  double r = 1;
  for (; n > 1; n -= 2) r *= n;
  return r;
}

const std::vector<std::array<int, 3>>& cart_list(int l) {
  static const std::vector<std::vector<std::array<int, 3>>> all = [] {
    std::vector<std::vector<std::array<int, 3>>> v;
    for (int L = 0; L <= MAX_L; ++L) {
      std::vector<std::array<int, 3>> c;
      for (int x = L; x >= 0; --x)
        for (int y = L - x; y >= 0; --y) c.push_back({x, y, L - x - y});
      v.push_back(c);
    }
    return v;
  }();
  return all.at(l);
}

namespace {

/// <x^a y^b z^c | x^d y^e z^f> over a Gaussian, relative to <x^l|x^l> of the same total degree.
double mono_overlap(const std::array<int, 3>& p, const std::array<int, 3>& q, int l) {
  double v = 1;
  for (int k = 0; k < 3; ++k) {
    int s = p[k] + q[k];
    if (s % 2) return 0;
    v *= double_factorial(s - 1);
  }
  return v / double_factorial(2 * l - 1);
}

Mat make_cart(int l) {
  const auto& c = cart_list(l);
  int n = ncart(l);
  Mat t(n, n);
  for (int i = 0; i < n; ++i) t(i, i) = 1.0 / std::sqrt(mono_overlap(c[i], c[i], l));
  return t;
}

// Real solid harmonics as polynomials, built by the standard recursion and normalised at the end.
Mat make_pure(int l) {
  using Poly = std::map<std::array<int, 3>, double>;
  auto mul = [](const Poly& p, int ax, double f) {
    Poly o;
    for (auto& [k, v] : p) {
      auto kk = k;
      kk[ax]++;
      o[kk] += f * v;
    }
    return o;
  };
  auto add = [](Poly a, const Poly& b, double f) {
    for (auto& [k, v] : b) a[k] += f * v;
    return a;
  };
  auto r2 = [&](const Poly& p) {
    Poly o;
    for (int ax = 0; ax < 3; ++ax) o = add(o, mul(mul(p, ax, 1), ax, 1), 1);
    return o;
  };
  // C_m + i S_m = (x + i y)^m
  std::vector<Poly> Cm{{{{0, 0, 0}, 1.0}}}, Sm{{}};
  for (int m = 1; m <= l; ++m) {
    Cm.push_back(add(mul(Cm[m - 1], 0, 1), mul(Sm[m - 1], 1, 1), -1));
    Sm.push_back(add(mul(Cm[m - 1], 1, 1), mul(Sm[m - 1], 0, 1), 1));
  }
  // Pi_l^m(z, r^2): (l-m) P_l = (2l-1) z P_{l-1} - (l+m-1) r^2 P_{l-2}
  auto mulpoly = [](const Poly& a, const Poly& b) {
    Poly o;
    for (auto& [k, v] : a)
      for (auto& [q, w] : b) o[{k[0] + q[0], k[1] + q[1], k[2] + q[2]}] += v * w;
    return o;
  };
  auto pi = [&](int m) {
    Poly pm{{{0, 0, 0}, 1.0}}, pm1;  // l = m
    if (l == m) return pm;
    Poly prev = pm;
    Poly cur = mul(pm, 2, 2.0 * m + 1);
    for (int L = m + 2; L <= l; ++L) {
      Poly nx = add(mul(cur, 2, (2.0 * L - 1) / (L - m)), r2(prev), -static_cast<double>(L + m - 1) / (L - m));
      prev = cur;
      cur = nx;
    }
    return cur;
  };
  Mat t(2 * l + 1, ncart(l));
  const auto& c = cart_list(l);
  for (int m = -l; m <= l; ++m) {
    Poly p = mulpoly(pi(std::abs(m)), m >= 0 ? Cm[m] : Sm[-m]);
    int row = m + l;
    for (int j = 0; j < ncart(l); ++j) {
      auto it = p.find(c[j]);
      if (it != p.end()) t(row, j) = it->second;
    }
    double n2 = 0;
    for (int i = 0; i < ncart(l); ++i)
      for (int j = 0; j < ncart(l); ++j) n2 += t(row, i) * t(row, j) * mono_overlap(c[i], c[j], l);
    for (int j = 0; j < ncart(l); ++j) t(row, j) /= std::sqrt(n2);
  }
  return t;
}

const char* LETTERS = "SPDFG";

double parse_number(std::string t, int line) {
  for (char& ch : t)
    if (ch == 'D' || ch == 'd') ch = 'E';
  std::size_t used = 0;
  double v = 0;
  try {
    v = std::stod(t, &used);
  } catch (...) {
    used = std::string::npos;
  }
  if (used != t.size() || !std::isfinite(v)) throw Error("basis line " + std::to_string(line) + ": '" + t + "' is not a number");
  return v;
}

}  // namespace

const Mat& shell_transform(int l, bool pure) {
  static const std::vector<Mat> carts = [] {
    std::vector<Mat> v;
    for (int l2 = 0; l2 <= MAX_L; ++l2) v.push_back(make_cart(l2));
    return v;
  }();
  static const std::vector<Mat> pures = [] {
    std::vector<Mat> v;
    for (int l2 = 0; l2 <= MAX_L; ++l2) v.push_back(l2 < 2 ? make_cart(l2) : make_pure(l2));
    return v;
  }();
  return pure ? pures.at(l) : carts.at(l);
}

Shell make_shell(int l, bool pure, std::vector<double> exp, std::vector<double> coef, const Vec3& x, int atom) {
  if (l < 0 || l > MAX_L) throw Error("angular momentum above g is not supported");
  if (exp.empty() || exp.size() != coef.size()) throw Error("shell needs matching exponents and coefficients");
  Shell s;
  s.l = l;
  s.pure = pure;
  s.x = x;
  s.atom = atom;
  s.nf = pure ? 2 * l + 1 : ncart(l);
  double df = std::sqrt(double_factorial(2 * l - 1));
  for (std::size_t i = 0; i < exp.size(); ++i) {
    if (!(exp[i] > 0) || !std::isfinite(exp[i])) throw Error("Gaussian exponents must be positive");
    double n = std::pow(2 * exp[i] / PI, 0.75) * std::pow(4 * exp[i], 0.5 * l) / df;
    coef[i] *= n;
  }
  double ov = 0;
  for (std::size_t i = 0; i < exp.size(); ++i)
    for (std::size_t j = 0; j < exp.size(); ++j) {
      double p = exp[i] + exp[j];
      ov += coef[i] * coef[j] * std::pow(PI / p, 1.5) * double_factorial(2 * l - 1) / std::pow(2 * p, l);
    }
  if (!(ov > 0) || !std::isfinite(ov)) throw Error("contracted shell has zero norm");
  for (double& c : coef) c /= std::sqrt(ov);
  s.exp = std::move(exp);
  s.coef = std::move(coef);
  return s;
}

void add_shell(Basis& b, Shell s) {
  s.off = b.nbf;
  b.nbf += s.nf;
  for (int i = 0; i < s.nf; ++i) b.bf_atom.push_back(s.atom);
  b.sh.push_back(std::move(s));
}

Basis build_basis(const Molecule& mol, const BasisDef& def, bool pure) {
  Basis b;
  for (int a = 0; a < mol.natom(); ++a) {
    auto it = def.find(mol.atoms[a].Z);
    if (it == def.end()) throw Error("basis set has no entry for " + symbol(mol.atoms[a].Z));
    for (const RawShell& r : it->second) add_shell(b, make_shell(r.l, pure, r.exp, r.coef, mol.atoms[a].x, a));
  }
  return b;
}

std::vector<std::string> Basis::label() const {
  std::vector<std::string> out;
  for (const Shell& s : sh)
    for (int i = 0; i < s.nf; ++i) {
      std::string t(1, static_cast<char>(std::tolower(LETTERS[s.l])));
      if (s.l == 1) t += std::string(1, "xyz"[i]);
      if (s.l > 1) {
        if (s.pure) {
          int m = i - s.l;
          t += (m >= 0 ? "+" : "") + std::to_string(m);
        } else {
          const auto& c = cart_list(s.l)[i];
          t = std::string(c[0], 'x') + std::string(c[1], 'y') + std::string(c[2], 'z');
        }
      }
      out.push_back(t);
    }
  return out;
}

BasisDef parse_basis(const std::string& text) {
  if (text.size() > (1u << 24)) throw Error("basis text is too large");
  BasisDef def;
  std::istringstream in(text);
  std::string line;
  int no = 0, Z = 0;
  auto next = [&](std::vector<std::string>& tok) {
    while (std::getline(in, line)) {
      ++no;
      auto cut = line.find('!');
      if (cut != std::string::npos) line.resize(cut);
      std::istringstream ls(line);
      tok.clear();
      for (std::string t; ls >> t;) tok.push_back(t);
      if (!tok.empty()) return true;
    }
    return false;
  };
  auto fail = [&](const std::string& m) -> Error { return Error("basis line " + std::to_string(no) + ": " + m); };
  std::vector<std::string> tok;
  while (next(tok)) {
    if (tok[0].rfind("****", 0) == 0) {
      Z = 0;
      continue;
    }
    if (Z == 0) {
      std::string s = tok[0];
      if (s[0] == '-') s = s.substr(1);
      try {
        Z = atomic_number(s);
      } catch (const Error& e) {
        throw fail(e.what());
      }
      if (def.count(Z)) throw fail("element " + s + " appears twice");
      def[Z];
      continue;
    }
    std::string type = tok[0];
    std::vector<int> ls;
    for (char& ch : type) {
      ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
      const char* q = std::strchr(LETTERS, ch);
      if (!q || !*q) throw fail("unknown shell type '" + type + "'");
      ls.push_back(static_cast<int>(q - LETTERS));
    }
    if (type.size() > 1 && type != "SP") throw fail("unknown shell type '" + type + "'");
    if (tok.size() < 2) throw fail("shell header needs a primitive count");
    double nd = parse_number(tok[1], no), scale = tok.size() > 2 ? parse_number(tok[2], no) : 1.0;
    if (nd != std::floor(nd) || nd < 1 || nd > 64) throw fail("primitive count must be an integer from 1 to 64");
    if (!(scale > 0)) throw fail("scale factor must be positive");
    int n = static_cast<int>(nd);
    std::vector<RawShell> rs(ls.size());
    for (std::size_t k = 0; k < ls.size(); ++k) rs[k].l = ls[k];
    for (int i = 0; i < n; ++i) {
      if (!next(tok)) throw fail("basis ends inside a shell");
      if (tok.size() != 1 + ls.size()) throw fail("expected an exponent and " + std::to_string(ls.size()) + " coefficient(s)");
      double e = parse_number(tok[0], no) * scale * scale;
      if (!(e > 0)) throw fail("exponents must be positive");
      for (std::size_t k = 0; k < ls.size(); ++k) {
        rs[k].exp.push_back(e);
        rs[k].coef.push_back(parse_number(tok[1 + k], no));
      }
    }
    for (RawShell& r : rs) {
      if (std::all_of(r.coef.begin(), r.coef.end(), [](double c) { return c == 0; })) throw fail("all coefficients are zero");
      def[Z].push_back(std::move(r));
    }
  }
  if (def.empty()) throw Error("basis text defines no elements");
  return def;
}

std::string format_basis(const BasisDef& def) {
  std::string out;
  char buf[80];
  for (auto& [Z, shells] : def) {
    out += symbol(Z) + " 0\n";
    for (const RawShell& s : shells) {
      std::snprintf(buf, sizeof buf, "%c %zu 1.00\n", LETTERS[s.l], s.exp.size());
      out += buf;
      for (std::size_t i = 0; i < s.exp.size(); ++i) {
        std::snprintf(buf, sizeof buf, "  %.17g %.17g\n", s.exp[i], s.coef[i]);
        out += buf;
      }
    }
    out += "****\n";
  }
  return out;
}

}  // namespace orb
