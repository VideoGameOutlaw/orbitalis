#include "orbitalis/molecule.hpp"

#include <cctype>
#include <cmath>

namespace orb {

namespace {
struct Elem {
  const char* sym;
  double mass;    // most abundant isotope
  double radius;  // angstrom, covalent
};
const Elem kElem[] = {{"X", 0, 0.5},          {"H", 1.00782503223, 0.31},  {"He", 4.00260325413, 0.28}, {"Li", 7.0160034366, 1.28},
                      {"Be", 9.012183065, 0.96}, {"B", 11.00930536, 0.84}, {"C", 12.0, 0.76},           {"N", 14.00307400443, 0.71},
                      {"O", 15.99491461957, 0.66}, {"F", 18.99840316273, 0.57}, {"Ne", 19.9924401762, 0.58}};
}  // namespace

double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }

int atomic_number(const std::string& s) {
  std::string t = s;
  if (!t.empty()) t[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(t[0])));
  for (std::size_t i = 1; i < t.size(); ++i) t[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(t[i])));
  for (int z = 1; z <= 10; ++z)
    if (t == kElem[z].sym) return z;
  throw Error("unknown or unsupported element '" + s + "' (H to Ne are supported)");
}
std::string symbol(int Z) { return kElem[Z >= 0 && Z <= 10 ? Z : 0].sym; }
double atomic_mass(int Z) { return kElem[Z].mass; }
double covalent_radius(int Z) { return kElem[Z].radius / BOHR; }

int Molecule::electrons() const {
  int n = -charge;
  for (const Atom& a : atoms)
    if (!a.ghost) n += a.Z;
  return n;
}
std::pair<int, int> Molecule::spin_counts() const {
  int n = electrons();
  if (n < 0) throw Error("charge removes more electrons than the molecule has");
  if (mult < 1 || (n + mult - 1) % 2 != 0 || mult - 1 > n)
    throw Error("multiplicity " + std::to_string(mult) + " is impossible with " + std::to_string(n) + " electrons");
  return {(n + mult - 1) / 2, (n - mult + 1) / 2};
}
double Molecule::nuclear_repulsion() const {
  double e = 0;
  for (int i = 0; i < natom(); ++i)
    for (int j = 0; j < i; ++j) {
      const Atom &p = atoms[static_cast<std::size_t>(i)], &q = atoms[static_cast<std::size_t>(j)];
      double z = p.charge() * q.charge();
      if (z == 0) continue;
      double d = norm(p.x - q.x);
      if (d < 1e-8) throw Error("two nuclei share the same position");
      e += z / d;
    }
  return e;
}
std::vector<double> Molecule::coords() const {
  std::vector<double> v;
  for (const Atom& a : atoms) v.insert(v.end(), a.x.begin(), a.x.end());
  return v;
}
void Molecule::set_coords(const std::vector<double>& v) {
  for (std::size_t i = 0; i < atoms.size(); ++i)
    for (std::size_t k = 0; k < 3; ++k) atoms[i].x[k] = v[3 * i + k];
}
Vec3 Molecule::centre_of_mass() const {
  Vec3 c{};
  double m = 0;
  for (const Atom& a : atoms) {
    if (a.ghost) continue;
    c = c + atomic_mass(a.Z) * a.x;
    m += atomic_mass(a.Z);
  }
  return m > 0 ? (1.0 / m) * c : c;
}

}  // namespace orb
