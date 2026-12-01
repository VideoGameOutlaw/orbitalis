"""Plants one bug at a time in a copy of the sources and checks that the test suite notices.

usage: python3 scripts/planted_bugs.py BUILD_DIR
BUILD_DIR must already hold a build made by scripts/build.sh.
"""
import glob
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# file, original text, replacement, test program, case filter
BUGS = [
    ("src/boys.cpp", "F[m + 1] = ((2 * m + 1) * F[m] - e) * i2", "F[m + 1] = ((2 * m - 1) * F[m] - e) * i2", "test_integrals", "boys"),
    ("src/pairs.cpp", "(t ? h * e.v[i][j - 1][t - 1] : 0) + PB", "(t ? h * e.v[i][j - 1][t - 1] : 0) + PA", "test_integrals", "uniform-grid"),
    ("src/pairs.cpp", "(i ? i * in.v[i - 1][j][t] : 0)", "(i ? in.v[i - 1][j][t] : 0)", "test_integrals", "pair derivatives"),
    ("src/eri.cpp", "n * B00 * G[n - 1][m - 1]", "B00 * G[n - 1][m - 1]", "test_integrals", "McMurchie"),
    ("src/eri.cpp", "bool diag = p == r && q == s;", "bool diag = p == r;", "test_integrals", "driver"),
    ("src/eri.cpp", "if (Q[pij] * Q[pkl] < threshold)", "if (Q[pij] * Q[pkl] < threshold + 1e-4)", "test_integrals", "driver"),
    ("src/basis.cpp", "static_cast<double>(L + m - 1)", "static_cast<double>(L + m)", "test_integrals", "spherical"),
    ("src/scf.cpp", "if ((p == 0 && q == 1) || (p == 1 && q == 0)) v = B(i, j);", "if ((p == 0 && q == 1) || (p == 1 && q == 0)) v = A(i, j);", "test_scf", "ROHF energy"),
    ("src/eri.cpp", "Eri::ij(Eri::ij(x, y), Eri::ij(z, w))", "Eri::ij(std::max(Eri::ij(x, y), Eri::ij(z, w)), 0)", "test_integrals", "driver"),
    ("src/scf.cpp", "out[static_cast<std::size_t>(i) * nv + a] = 2 * v;", "out[static_cast<std::size_t>(i) * nv + a] = v;", "test_scf", "every convergence"),
    ("src/cc.cpp", 'contract(Wx, "mbej", -1, mix, "jnfb", oovv, "mnef");', 'contract(Wx, "mbej", 1, mix, "jnfb", oovv, "mnef");', "test_post", "CCSD is exact"),
    ("src/cc.cpp", "conn(k, j, i, -1);", "conn(k, j, i, 1);", "test_post", "water STO-3G"),
    ("src/cc.cpp", "r.e3 += 0.125 * tdot(h, t);", "r.e3 += 0.25 * tdot(h, t);", "test_post", "perturbation"),
    ("src/fci.cpp", "hm[p * n + q] -= 0.5 *", "hm[p * n + q] -=", "test_post", "sigma"),
    ("src/response.cpp", "out.B(id(i, a), id(j, b)) -= ge", "out.B(id(i, a), id(j, b)) += ge", "test_post", "polarisability"),
    ("src/properties.cpp", "Mat G = V.t() * (2.0 * J[0] - K[0]) * O;", "Mat G = V.t() * (2.0 * J[0]) * O;", "test_post", "polarisability"),
    ("src/functionals.cpp", "(Ad(2.5) - del / 18.0)", "(Ad(2.5) + del / 18.0)", "test_dft", "published exchange"),
    ("src/functionals.cpp", "7.06042, 18.0578", "7.06042, 18.578", "test_dft", "Kohn-Sham|published exchange"),
    ("src/dft.cpp", "ya += l.ga[k] * phi[1 + k](p, m)", "ya += 0.5 * l.ga[k] * phi[1 + k](p, m)", "test_geom", "density functional"),
    ("src/gradient.cpp", "Wy = 0.5 * (t + t.t() + D * Fy * D)", "Wy = 0.5 * (t + t.t())", "test_geom", "analytic RHF Hessian"),
    ("src/gradient.cpp", "0.5 * cx * (Da(x, z)", "0.5 * (Da(x, z)", "test_geom", "density functional"),
    ("src/symmetry.cpp", "g.name = ci ? \"Th\" : planes ? \"Td\" : \"T\";", "g.name = ci ? \"Th\" : planes ? \"T\" : \"Td\";", "test_geom", "point groups"),
    ("src/optimise.cpp", "t.S += kB * (std::log(q) + 2.5);", "t.S += kB * (std::log(q) + 1.5);", "test_geom", "thermochemistry"),
]


def main():
    build = sys.argv[1]
    cxx = os.environ.get("CXX", "c++")
    flags = ["-std=c++20", "-O1", "-I" + os.path.join(ROOT, "include"), "-I" + os.path.join(ROOT, "src"), "-pthread"]
    link = ["-Wl,-adhoc_codesign"] if sys.platform == "darwin" else []
    wrong = 0
    with tempfile.TemporaryDirectory() as tmp:
        for k, (path, old, new, test, case) in enumerate(BUGS):
            text = open(os.path.join(ROOT, path)).read()
            if text.count(old) < 1:
                raise SystemExit(f"planted text not found in {path}: {old}")
            src = os.path.join(tmp, f"m{k}.cpp")
            open(src, "w").write(text.replace(old, new, 1))
            obj = os.path.join(tmp, f"m{k}.o")
            subprocess.run([cxx, *flags, "-c", src, "-o", obj], check=True)
            skip = os.path.join(build, path.replace("/", "_") + ".o")
            objs = [o for o in sorted(glob.glob(os.path.join(build, "src_*.o"))) if o != skip]
            exe = os.path.join(tmp, f"t{k}")
            subprocess.run([cxx, *flags, *link, "-o", exe, obj, *objs, os.path.join(build, f"tests_{test}.cpp.o")], check=True)
            killed = False
            for c in case.split("|"):
                r = subprocess.run([exe, c], capture_output=True, text=True, timeout=500)
                killed = killed or r.returncode != 0
            wrong += not killed
            print(f"{'caught  ' if killed else 'SURVIVED'}  {path}: {new[:70]}", flush=True)
    print(f"{len(BUGS) - wrong} of {len(BUGS)} caught")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
