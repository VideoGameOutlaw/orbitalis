// Exchange-correlation functionals evaluated with forward automatic differentiation in five variables.
#include <algorithm>
#include <cctype>
#include <cmath>

#include "orbitalis/dft.hpp"

namespace orb {

namespace {

struct Ad {
  double v = 0;
  std::array<double, 5> d{};
  Ad() = default;
  Ad(double x) : v(x) {}  // NOLINT: implicit constants keep the formulas readable
};
Ad chain(const Ad& a, double f, double df) {
  Ad r(f);
  for (int i = 0; i < 5; ++i) r.d[i] = df * a.d[i];
  return r;
}
Ad operator+(const Ad& a, const Ad& b) {
  Ad r(a.v + b.v);
  for (int i = 0; i < 5; ++i) r.d[i] = a.d[i] + b.d[i];
  return r;
}
Ad operator-(const Ad& a, const Ad& b) {
  Ad r(a.v - b.v);
  for (int i = 0; i < 5; ++i) r.d[i] = a.d[i] - b.d[i];
  return r;
}
Ad operator-(const Ad& a) { return Ad(0.0) - a; }
Ad operator*(const Ad& a, const Ad& b) {
  Ad r(a.v * b.v);
  for (int i = 0; i < 5; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
  return r;
}
Ad operator/(const Ad& a, const Ad& b) {
  Ad r(a.v / b.v);
  for (int i = 0; i < 5; ++i) r.d[i] = (a.d[i] - r.v * b.d[i]) / b.v;
  return r;
}
Ad pw(const Ad& a, double p) {
  double f = std::pow(a.v, p);
  return chain(a, f, p * f / a.v);
}
Ad sqrt(const Ad& a) { return pw(a, 0.5); }
Ad exp(const Ad& a) {
  double e = std::exp(a.v);
  return chain(a, e, e);
}
Ad log(const Ad& a) { return chain(a, std::log(a.v), 1 / a.v); }
Ad atan(const Ad& a) { return chain(a, std::atan(a.v), 1 / (1 + a.v * a.v)); }
Ad asinh(const Ad& a) { return chain(a, std::asinh(a.v), 1 / std::sqrt(1 + a.v * a.v)); }

const double CX = 0.75 * std::pow(3 / PI, 1.0 / 3);  // E_x^LDA = -CX rho^(4/3) unpolarised

// Exchange follows the spin-scaling relation E[ra, rb] = (E[2 ra] + E[2 rb]) / 2.
Ad slater(const Ad& r) { return -std::pow(2.0, 1.0 / 3) * CX * pw(r, 4.0 / 3); }

Ad b88(const Ad& r, const Ad& s) {
  const double beta = 0.0042;
  Ad r43 = pw(r, 4.0 / 3), x = sqrt(s) / r43;
  return -beta * r43 * x * x / (Ad(1.0) + 6 * beta * x * asinh(x));
}

Ad pbe_x(const Ad& r, const Ad& s) {
  const double kappa = 0.804, mu = 0.2195149727645171;
  Ad n = 2 * r, g2 = 4 * s;
  Ad kf2 = std::pow(3 * PI * PI, 2.0 / 3) * pw(n, 2.0 / 3);
  Ad s2 = g2 / (4 * kf2 * n * n);
  Ad F = Ad(1 + kappa) - kappa / (Ad(1.0) + mu / kappa * s2);
  return 0.5 * (-CX * pw(n, 4.0 / 3)) * F;
}

Ad vwn_g(const Ad& x, double A, double x0, double b, double c) {
  double Q = std::sqrt(4 * c - b * b), X0 = x0 * x0 + b * x0 + c;
  Ad X = x * x + b * x + c;
  Ad at = atan(Ad(Q) / (2 * x + b));
  return A * (log(x * x / X) + 2 * b / Q * at - b * x0 / X0 * (log((x - x0) * (x - x0) / X) + 2 * (b + 2 * x0) / Q * at));
}

struct Spin {
  Ad rho, zeta, rs;
};
Spin spin_vars(const Ad& a, const Ad& b) {
  Spin s;
  s.rho = a + b;
  s.zeta = (a - b) / s.rho;
  s.rs = std::pow(3 / (4 * PI), 1.0 / 3) * pw(s.rho, -1.0 / 3);
  return s;
}
// Guard the branch points at full polarisation.
Ad one_plus(const Ad& z, double sign) {
  Ad t = Ad(1.0) + sign * z;
  if (t.v < 1e-12) return Ad(1e-12);
  return t;
}
Ad fzeta(const Ad& z) {
  return (pw(one_plus(z, 1), 4.0 / 3) + pw(one_plus(z, -1), 4.0 / 3) - 2.0) / (std::pow(2.0, 4.0 / 3) - 2);
}
const double FPP = 8.0 / (9 * (std::pow(2.0, 4.0 / 3) - 2));

Ad vwn(const Ad& a, const Ad& b, bool rpa) {
  Spin s = spin_vars(a, b);
  Ad x = sqrt(s.rs), f = fzeta(s.zeta);
  if (rpa) {
    Ad p = vwn_g(x, 0.0310907, -0.409286, 13.0720, 42.7198), q = vwn_g(x, 0.01554535, -0.743294, 20.1231, 101.578);
    return s.rho * (p + (q - p) * f);
  }
  Ad p = vwn_g(x, 0.0310907, -0.10498, 3.72744, 12.9352), q = vwn_g(x, 0.01554535, -0.32500, 7.06042, 18.0578);
  Ad al = vwn_g(x, -1 / (6 * PI * PI), -0.0047584, 1.13107, 13.0045);
  Ad z4 = s.zeta * s.zeta * s.zeta * s.zeta;
  return s.rho * (p + al * f / FPP * (Ad(1.0) - z4) + (q - p) * f * z4);
}

Ad pw_g(const Ad& rs, double A, double a1, double b1, double b2, double b3, double b4) {
  Ad x = sqrt(rs);
  Ad q = 2 * A * (b1 * x + b2 * rs + b3 * rs * x + b4 * rs * rs);
  return -2 * A * (Ad(1.0) + a1 * rs) * log(Ad(1.0) + Ad(1.0) / q);
}
Ad pw92_eps(const Spin& s) {
  Ad p = pw_g(s.rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294);
  Ad q = pw_g(s.rs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517);
  Ad al = -pw_g(s.rs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671);
  Ad f = fzeta(s.zeta), z4 = s.zeta * s.zeta * s.zeta * s.zeta;
  return p + al * f / FPP * (Ad(1.0) - z4) + (q - p) * f * z4;
}

Ad pbe_c(const Ad& a, const Ad& b, const Ad& sig) {
  const double beta = 0.06672455060314922, gamma = (1 - std::log(2.0)) / (PI * PI);
  Spin s = spin_vars(a, b);
  Ad ec = pw92_eps(s);
  Ad phi = 0.5 * (pw(one_plus(s.zeta, 1), 2.0 / 3) + pw(one_plus(s.zeta, -1), 2.0 / 3));
  Ad phi3 = phi * phi * phi;
  Ad ks2 = 4 / PI * std::pow(3 * PI * PI, 1.0 / 3) * pw(s.rho, 1.0 / 3);
  Ad t2 = sig / (4 * phi * phi * ks2 * s.rho * s.rho);
  Ad ex = exp(-(ec / (gamma * phi3)));
  Ad A = beta / gamma / (ex - 1.0 + Ad(1e-30));
  Ad at = A * t2;
  Ad H = gamma * phi3 * log(Ad(1.0) + beta / gamma * t2 * (Ad(1.0) + at) / (Ad(1.0) + at + at * at));
  return s.rho * (ec + H);
}

Ad lyp(const Ad& a, const Ad& b, const Ad& saa, const Ad& sab, const Ad& sbb) {
  const double A = 0.04918, B = 0.132, c = 0.2533, d = 0.349, CF = 0.3 * std::pow(3 * PI * PI, 2.0 / 3);
  Ad r = a + b, r13 = pw(r, -1.0 / 3), den = Ad(1.0) + d * r13;
  Ad w = exp(-c * r13) / den * pw(r, -11.0 / 3);
  Ad del = c * r13 + d * r13 / den;
  Ad s = saa + 2 * sab + sbb;
  Ad t = a * b * (std::pow(2.0, 11.0 / 3) * CF * (pw(a, 8.0 / 3) + pw(b, 8.0 / 3)) + (Ad(47.0 / 18) - 7.0 / 18 * del) * s -
                  (Ad(2.5) - del / 18.0) * (saa + sbb) - (del - 11.0) / 9.0 * (a / r * saa + b / r * sbb)) -
         2.0 / 3 * r * r * s + (2.0 / 3 * r * r - a * a) * sbb + (2.0 / 3 * r * r - b * b) * saa;
  return -4 * A / den * a * b / r - A * B * w * t;
}

}  // namespace

XcPoint eval_xc(const Functional& f, double ra, double rb, double saa, double sab, double sbb) {
  const double tiny = 1e-13;
  Ad a(std::max(ra, tiny)), b(std::max(rb, tiny));
  Ad aa(std::max(saa, 1e-30)), ab(sab), bb(std::max(sbb, 1e-30));
  a.d[0] = b.d[1] = aa.d[2] = ab.d[3] = bb.d[4] = 1;
  Ad e(0.0);
  if (f.slater != 0) e = e + f.slater * (slater(a) + slater(b));
  if (f.b88 != 0) e = e + f.b88 * (b88(a, aa) + b88(b, bb));
  if (f.pbex != 0) e = e + f.pbex * (pbe_x(a, aa) + pbe_x(b, bb));
  if (f.vwn5 != 0) e = e + f.vwn5 * vwn(a, b, false);
  if (f.vwn3 != 0) e = e + f.vwn3 * vwn(a, b, true);
  if (f.pw92 != 0) {
    Spin s = spin_vars(a, b);
    e = e + f.pw92 * (s.rho * pw92_eps(s));
  }
  if (f.pbec != 0) {
    Ad s = aa + 2 * ab + bb;
    if (s.v < 0) s = Ad(0.0);
    e = e + f.pbec * pbe_c(a, b, s);
  }
  if (f.lyp != 0) e = e + f.lyp * lyp(a, b, aa, ab, bb);
  return {e.v, e.d[0], e.d[1], e.d[2], e.d[3], e.d[4]};
}

std::vector<std::string> functional_names() { return {"lda", "svwn3", "pw92", "blyp", "pbe", "b3lyp", "pbe0", "slater"}; }

Functional functional(const std::string& name) {
  std::string n = name;
  std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  Functional f;
  f.name = n;
  if (n == "slater") f.slater = 1;
  else if (n == "lda" || n == "svwn" || n == "svwn5") f.slater = 1, f.vwn5 = 1;
  else if (n == "svwn3") f.slater = 1, f.vwn3 = 1;
  else if (n == "pw92") f.slater = 1, f.pw92 = 1;
  else if (n == "blyp") f.slater = 1, f.b88 = 1, f.lyp = 1;
  else if (n == "pbe") f.pbex = 1, f.pbec = 1;
  else if (n == "pbe0") f.hf_exchange = 0.25, f.pbex = 0.75, f.pbec = 1;
  else if (n == "b3lyp") f.hf_exchange = 0.2, f.slater = 0.8, f.b88 = 0.72, f.vwn3 = 0.19, f.lyp = 0.81;  // VWN3 (RPA), as in the original program
  else throw Error("unknown functional '" + name + "'");
  return f;
}

}  // namespace orb
