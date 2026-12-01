"""Independent STO-3G Hartree-Fock in pure Python, used to cross-check the C++ program.

Nothing is shared with the engine: integrals come from the closed-form sums of Taketa, Huzinaga and O-ohata
over Cartesian Gaussians (no Hermite expansion, no recursion), the Boys function from its series and
asymptotic form, the SCF from a Jacobi diagonaliser with plain damping. The STO-3G exponents are generated
from the published unit-zeta expansions and Slater exponents rather than read from the engine's tables.

usage: python3 oracle.py path/to/orbitalis
"""
import json
import math
import os
import subprocess
import sys
import tempfile
from functools import lru_cache

EX1 = (2.227660584, 0.4057711562, 0.1098175104)
CO1 = (0.1543289673, 0.5353281423, 0.4446345422)
EX2 = (0.9942027, 0.2310313, 0.0751386)
CO2S = (-0.09996723, 0.39951283, 0.70011547)
CO2P = (0.15591627, 0.60768372, 0.39195739)
ZETA = {1: (1.24,), 2: (1.69,), 3: (2.69, 0.80), 4: (3.68, 1.15), 5: (4.68, 1.50), 6: (5.67, 1.72), 7: (6.67, 1.95), 8: (7.66, 2.25), 9: (8.65, 2.55)}


def fact2(n):
    r = 1
    while n > 1:
        r *= n
        n -= 2
    return r


def boys(m, t):
    if t < 35:
        term = 1.0 / (2 * m + 1)
        s = term
        k = 0
        while term > 1e-17 * s:
            k += 1
            term *= 2 * t / (2 * m + 2 * k + 1)
            s += term
        return s * math.exp(-t)
    f = 0.5 * math.sqrt(math.pi / t) * math.erf(math.sqrt(t))
    for k in range(m):
        f = ((2 * k + 1) * f - math.exp(-t)) / (2 * t)
    return f


@lru_cache(maxsize=None)
def poly(j, l, m, a, b):
    """Coefficient of x^j in (x+a)^l (x+b)^m."""
    s = 0.0
    for k in range(max(0, j - m), min(j, l) + 1):
        s += math.comb(l, k) * math.comb(m, j - k) * a ** (l - k) * b ** (m - j + k)
    return s


def a_list(l1, l2, pa, pb, pc, g):
    out = [0.0] * (l1 + l2 + 1)
    for i in range(l1 + l2 + 1):
        f = poly(i, l1, l2, pa, pb)
        if f == 0:
            continue
        for r in range(i // 2 + 1):
            for u in range((i - 2 * r) // 2 + 1):
                k = i - 2 * r - u
                out[k] += (-1) ** i * f * (-1) ** u * math.factorial(i) * pc ** (i - 2 * r - 2 * u) * (0.25 / g) ** (r + u) / (
                    math.factorial(r) * math.factorial(u) * math.factorial(i - 2 * r - 2 * u))
    return out


def theta(l, l1, l2, a, b, r, g):
    return poly(l, l1, l2, a, b) * math.factorial(l) * g ** (r - l) / (math.factorial(r) * math.factorial(l - 2 * r))


def b_list(l1, l2, px, ax, bx, g1, l3, l4, qx, cx, dx, g2):
    out = [0.0] * (l1 + l2 + l3 + l4 + 1)
    delta = 0.25 * (1 / g1 + 1 / g2)
    for i1 in range(l1 + l2 + 1):
        for i2 in range(l3 + l4 + 1):
            for r1 in range(i1 // 2 + 1):
                for r2 in range(i2 // 2 + 1):
                    t = i1 + i2 - 2 * (r1 + r2)
                    th = theta(i1, l1, l2, px - ax, px - bx, r1, g1) * theta(i2, l3, l4, qx - cx, qx - dx, r2, g2)
                    if th == 0:
                        continue
                    for u in range(t // 2 + 1):
                        out[t - u] += ((-1) ** (i2 + u) * th * (2 * delta) ** (2 * (r1 + r2)) * math.factorial(t) * (qx - px) ** (t - 2 * u)
                                       * delta ** u / ((4 * delta) ** (i1 + i2) * math.factorial(u) * math.factorial(t - 2 * u)))
    return out


class Fn:
    def __init__(self, atom, x, l, ex, co):
        self.atom, self.x, self.l, self.ex = atom, x, l, ex
        L = sum(l)
        self.c = []
        for a, c in zip(ex, co):
            n = (2 * a / math.pi) ** 0.75 * (4 * a) ** (L / 2) / math.sqrt(fact2(2 * l[0] - 1) * fact2(2 * l[1] - 1) * fact2(2 * l[2] - 1))
            self.c.append(c * n)
        s = overlap(self, self)
        self.c = [c / math.sqrt(s) for c in self.c]


def pair(f, g):
    r2 = sum((a - b) ** 2 for a, b in zip(f.x, g.x))
    for a, ca in zip(f.ex, f.c):
        for b, cb in zip(g.ex, g.c):
            p = a + b
            yield a, b, p, [(a * u + b * v) / p for u, v in zip(f.x, g.x)], ca * cb * math.exp(-a * b / p * r2)


def s1(l1, l2, pa, pb, p):
    return math.sqrt(math.pi / p) * sum(poly(2 * i, l1, l2, pa, pb) * fact2(2 * i - 1) / (2 * p) ** i for i in range((l1 + l2) // 2 + 1))


def prim_overlap(f, g, P, p, lf, lg):
    v = 1.0
    for k in range(3):
        v *= s1(lf[k], lg[k], P[k] - f.x[k], P[k] - g.x[k], p)
    return v


def overlap(f, g):
    return sum(k * prim_overlap(f, g, P, p, f.l, g.l) for a, b, p, P, k in pair(f, g))


def kinetic(f, g):
    s = 0.0
    for a, b, p, P, k in pair(f, g):
        t = b * (2 * sum(g.l) + 3) * prim_overlap(f, g, P, p, f.l, g.l)
        for d in range(3):
            up = list(g.l)
            up[d] += 2
            t -= 2 * b * b * prim_overlap(f, g, P, p, f.l, up)
            if g.l[d] >= 2:
                dn = list(g.l)
                dn[d] -= 2
                t -= 0.5 * g.l[d] * (g.l[d] - 1) * prim_overlap(f, g, P, p, f.l, dn)
        s += k * t
    return s


def nuclear(f, g, C):
    s = 0.0
    for a, b, p, P, k in pair(f, g):
        ax = [a_list(f.l[d], g.l[d], P[d] - f.x[d], P[d] - g.x[d], P[d] - C[d], p) for d in range(3)]
        t = p * sum((P[d] - C[d]) ** 2 for d in range(3))
        v = 0.0
        for i, x in enumerate(ax[0]):
            for j, y in enumerate(ax[1]):
                for l, z in enumerate(ax[2]):
                    if x and y and z:
                        v += x * y * z * boys(i + j + l, t)
        s += k * 2 * math.pi / p * v
    return s


def eri(f, g, h, e):
    s = 0.0
    for a, b, p, P, k1 in pair(f, g):
        for c, d, q, Q, k2 in pair(h, e):
            if abs(k1 * k2) < 1e-16:
                continue
            bx = [b_list(f.l[i], g.l[i], P[i], f.x[i], g.x[i], p, h.l[i], e.l[i], Q[i], h.x[i], e.x[i], q) for i in range(3)]
            t = sum((P[i] - Q[i]) ** 2 for i in range(3)) * p * q / (p + q)
            v = 0.0
            for i, x in enumerate(bx[0]):
                for j, y in enumerate(bx[1]):
                    for l, z in enumerate(bx[2]):
                        if x and y and z:
                            v += x * y * z * boys(i + j + l, t)
            s += k1 * k2 * 2 * math.pi ** 2 / (p * q) * math.sqrt(math.pi / (p + q)) * v
    return s


def jacobi(A):
    n = len(A)
    A = [r[:] for r in A]
    V = [[float(i == j) for j in range(n)] for i in range(n)]
    for _ in range(100):
        off = sum(A[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        if off < 1e-24:
            break
        for p in range(n):
            for q in range(p + 1, n):
                if abs(A[p][q]) < 1e-300:
                    continue
                th = (A[q][q] - A[p][p]) / (2 * A[p][q])
                t = math.copysign(1, th) / (abs(th) + math.sqrt(th * th + 1))
                c = 1 / math.sqrt(t * t + 1)
                s = t * c
                for k in range(n):
                    x, y = A[k][p], A[k][q]
                    A[k][p], A[k][q] = c * x - s * y, s * x + c * y
                for k in range(n):
                    x, y = A[p][k], A[q][k]
                    A[p][k], A[q][k] = c * x - s * y, s * x + c * y
                    x, y = V[k][p], V[k][q]
                    V[k][p], V[k][q] = c * x - s * y, s * x + c * y
    o = sorted(range(n), key=lambda i: A[i][i])
    return [A[i][i] for i in o], [[V[k][i] for i in o] for k in range(n)]


def mul(A, B):
    Bt = list(zip(*B))
    return [[sum(x * y for x, y in zip(r, c)) for c in Bt] for r in A]


def build(atoms):
    fs = []
    for i, (Z, x) in enumerate(atoms):
        z = ZETA[Z]
        fs.append(Fn(i, x, (0, 0, 0), [e * z[0] ** 2 for e in EX1], CO1))
        if len(z) > 1:
            ex = [e * z[1] ** 2 for e in EX2]
            fs.append(Fn(i, x, (0, 0, 0), ex, CO2S))
            for l in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                fs.append(Fn(i, x, l, ex, CO2P))
    return fs


def rhf(atoms, charge=0):
    fs = build(atoms)
    n = len(fs)
    ne = sum(Z for Z, _ in atoms) - charge
    S = [[overlap(f, g) for g in fs] for f in fs]
    H = [[kinetic(f, g) - sum(Z * nuclear(f, g, x) for Z, x in atoms) for g in fs] for f in fs]
    I = {}

    def key(i, j, k, l):
        a, b = max(i, j) * (max(i, j) + 1) // 2 + min(i, j), max(k, l) * (max(k, l) + 1) // 2 + min(k, l)
        return (a, b) if a >= b else (b, a)

    for i in range(n):
        for j in range(i + 1):
            for k in range(i + 1):
                for l in range(k + 1):
                    q = key(i, j, k, l)
                    if q not in I:
                        I[q] = eri(fs[i], fs[j], fs[k], fs[l])
    w, V = jacobi(S)
    X = [[sum(V[i][k] * V[j][k] / math.sqrt(w[k]) for k in range(n)) for j in range(n)] for i in range(n)]
    enuc = sum(a[0] * b[0] / math.dist(a[1], b[1]) for i, a in enumerate(atoms) for b in atoms[:i])
    D = [[0.0] * n for _ in range(n)]
    E = 0.0
    for it in range(400):
        F = [[H[i][j] + sum(D[k][l] * (I[key(i, j, k, l)] - 0.5 * I[key(i, k, j, l)]) for k in range(n) for l in range(n)) for j in range(n)] for i in range(n)]
        Enew = 0.5 * sum(D[i][j] * (H[i][j] + F[i][j]) for i in range(n) for j in range(n)) + enuc
        e, C = jacobi(mul(mul(X, F), X))
        C = mul(X, C)
        Dn = [[2 * sum(C[i][k] * C[j][k] for k in range(ne // 2)) for j in range(n)] for i in range(n)]
        ch = max(abs(Dn[i][j] - D[i][j]) for i in range(n) for j in range(n))
        D = Dn if it < 1 else [[0.7 * Dn[i][j] + 0.3 * D[i][j] for j in range(n)] for i in range(n)]
        if ch < 1e-8 and abs(Enew - E) < 1e-11:
            return Enew, e
        E = Enew
    raise RuntimeError("oracle SCF did not converge")


CASES = {
    "H2": ([(1, (0, 0, 0)), (1, (0, 0, 1.4))], 0),
    "HeH+": ([(2, (0, 0, 0)), (1, (0.2, 0.3, 1.4))], 1),
    "LiH": ([(3, (0, 0, 0)), (1, (0, 0.4, 2.9))], 0),
    "HF": ([(9, (0.1, 0, 0)), (1, (0, 1.0, 1.4))], 0),
    "H2O": ([(8, (0, -0.143225816552, 0)), (1, (1.638036840407, 1.136548822547, 0)), (1, (-1.638036840407, 1.136548822547, 0))], 0),
    "bent H2O": ([(8, (0.1, -0.2, 0.3)), (1, (1.5, 1.0, 0.4)), (1, (-1.2, 1.3, -0.5))], 0),
    "BeH2": ([(4, (0, 0, 0)), (1, (0.1, 0, 2.5)), (1, (0, 0.2, -2.6))], 0),
}


def main():
    exe = sys.argv[1]
    sym = ["", "H", "He", "Li", "Be", "B", "C", "N", "O", "F"]
    bad = 0
    for name, (atoms, charge) in CASES.items():
        E, eps = rhf(atoms, charge)
        text = f"method rhf\nbasis sto-3g\nunits bohr\ncharge {charge}\ngeometry\n" + "".join(f"{sym[Z]} {x[0]!r} {x[1]!r} {x[2]!r}\n" for Z, x in atoms) + "end\n"
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "in")
            with open(p, "w") as f:
                f.write(text)
            r = json.loads(subprocess.run([exe, "energy", p, "--json", "-"], capture_output=True, text=True, check=True, timeout=120).stdout)
        de = abs(r["energy"] - E)
        do = max(abs(a - b) for a, b in zip(eps, r["orbital_energies_alpha"]))
        ok = de < 2e-6 and do < 5e-6
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name:9s} oracle {E:.9f}  engine {r['energy']:.9f}  |dE| {de:.1e}  orbital energies {do:.1e}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
