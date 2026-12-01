"""Black-box tests of the command-line program.

usage: python3 test_cli.py path/to/orbitalis
"""
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import xml.dom.minidom

EXE = os.path.abspath(sys.argv[1])
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
passed = failed = 0


def check(ok, what):
    global passed, failed
    passed += bool(ok)
    if not ok:
        failed += 1
        print("FAIL", what)


def run(task, text, *opts, code=0):
    r = subprocess.run([EXE, task, "-", *opts], input=text, capture_output=True, text=True, timeout=300)
    check(r.returncode == code, f"{task} exit {r.returncode} expected {code}: {r.stderr.strip()[:200]} for {text[:80]!r}")
    return r


def js(task, text):
    r = run(task, text, "--json", "-")
    return json.loads(r.stdout) if r.returncode == 0 else {}


def near(a, b, tol, what):
    check(a is not None and abs(a - b) <= tol, f"{what}: {a} vs {b}")


def geom(*atoms, units="angstrom"):
    return f"units {units}\ngeometry\n" + "".join(f"{s} {x!r} {y!r} {z!r}\n" for s, x, y, z in atoms) + "end\n"


WATER = open(os.path.join(ROOT, "examples", "water.inp")).read()
H2 = geom(("H", 0, 0, 0), ("H", 0, 0, 1.4), units="bohr")
H = geom(("H", 0, 0, 0))
HE = geom(("He", 0, 0, 0))

e = js("energy", WATER)
near(e.get("energy"), -74.942079928, 5e-8, "water")
check(e["iterations"][-1]["error"] < 1e-8, "convergence is recorded")
for m, v in (("mp2", -0.049149636), ("ccsd", -0.070680088), ("ccsd(t)", -0.070779965)):
    x = js("energy", WATER.replace("method rhf", "method " + m))
    near(x["energy"] - x["scf_energy"], v, 3e-8, m)
x = js("energy", WATER.replace("method rhf", "method fci"))
near(sum(x["natural_occupations"]), 10, 1e-8, "natural occupations")
check(x["fci_determinants"] == 441, "determinant count")

# The same molecule typed in other units, with spherical functions spelled out, gives the same energy.
b = 0.529177210903
ang = "method rhf\nbasis sto-3g\n" + geom(*[(s, *(v * b for v in p)) for s, p in (("O", (0, -0.143225816552, 0)), ("H", (1.638036840407, 1.136548822547, 0)), ("H", (-1.638036840407, 1.136548822547, 0)))])
near(js("energy", ang)["energy"], e["energy"], 1e-9, "units")
d5 = js("energy", WATER.replace("sto-3g", "6-31g*") + "functions spherical\n")
d6 = js("energy", WATER.replace("sto-3g", "6-31g*"))
check(d5["basis_functions"] == 18 and d6["basis_functions"] == 19 and d6["energy"] < d5["energy"], "cartesian and spherical d functions")

# Custom basis equals the built-in one when the program's own listing is pasted back.
listing = subprocess.run([EXE, "basis", "6-31g"], capture_output=True, text=True, check=True).stdout
near(js("energy", WATER.replace("basis sto-3g", "") + "basis_data\n" + listing + "end\n")["energy"], js("energy", WATER.replace("sto-3g", "6-31g"))["energy"], 1e-11, "pasted basis")

# Determinism: byte-identical JSON, whatever the thread count.
t1 = run("properties", WATER, "--json", "-", "--threads", "1").stdout
check(t1 == run("properties", WATER, "--json", "-", "--threads", "4").stdout, "thread count changes the output")

# Gradient and optimiser.
g = js("gradient", WATER)["gradient"]
check(abs(sum(g[0::3])) < 1e-9 and max(map(abs, g)) > 0.05, "gradient")
o = js("optimise", WATER)
near(o["energy"], -74.96590, 2e-5, "optimised water")
check(o["point_group"] == "C2v", "point group after optimisation")
opt = geom(*[(a["element"], *a["bohr"]) for a in o["atoms"]], units="bohr")
f = js("frequencies", opt)
check(len(f["frequencies"]) == 3 and abs(f["frequencies"][0] - 2170) < 4, "frequencies")
check(f["thermochemistry"]["gibbs"] < f["thermochemistry"]["enthalpy"], "thermochemistry")

# Scan: variational order and dissociation.
s = js("scan", "methods rhf uhf fci\nbasis 6-31g\n" + H2 + "scan bond 1 2 1.0 8.0 8\n")
c = {k["method"]: k["energy"] for k in s["curves"]}
check(all(u <= r + 1e-9 for u, r in zip(c["uhf"], c["rhf"])) and all(q <= u + 1e-9 for q, u in zip(c["fci"], c["uhf"])), "variational order in a scan")
near(c["fci"][-1], 2 * js("energy", "method uhf\nbasis 6-31g\nmultiplicity 2\n" + H)["energy"], 1e-4, "dissociation")

# Excited states, stability, symmetry, dynamics.
st = js("excited", WATER + "roots 3\n")["states"]
near(st[0]["energy"], 0.2872554996, 3e-8, "CIS")
td = js("excited", WATER + "roots 3\nresponse tdhf\n")["states"]
check(td[0]["energy"] < st[0]["energy"], "TDHF below CIS")
check(js("stability", "basis 6-31g\n" + H2.replace("1.4", "5.0"))["external"] < 0, "stretched H2 is unstable")
check(js("symmetry", geom(("C", 0, 0, 0), ("O", 0, 0, 1.16), ("O", 0, 0, -1.16)))["point_group"] == "Dinfh", "CO2 symmetry")
md = js("dynamics", "basis sto-3g\n" + opt + "md_steps 10\nmd_dt 0.2\ntemperature 100\n")
check(len(md["frames"]) == 11 and md["energy_spread"] < 1e-4, "dynamics")
hk = js("energy", open(os.path.join(ROOT, "examples", "hooke-atom.inp")).read())
check(2.0 < hk["energy"] < 2.005, "Hooke atom")

# Edge cases that must simply work.
near(js("energy", "charge 1\n" + H)["energy"], 0.0, 1e-12, "bare proton")
near(js("energy", "method fci\nbasis cc-pvdz\nmultiplicity 2\n" + H)["energy"], -0.499278, 1e-6, "hydrogen FCI")
for m in ("mp2", "mp3", "ccsd", "ccsd(t)"):
    js("energy", f"method {m}\nmultiplicity 2\nbasis 6-31g\n" + H)
    js("energy", f"method {m}\n" + HE)
for t in ("gradient", "optimise", "frequencies", "excited", "orbitals", "properties", "stability", "symmetry"):
    js(t, HE)
js("dynamics", HE + "md_steps 2\n")
js("energy", "method b3lyp\nmultiplicity 2\n" + H)
js("frequencies", "method uhf\nmultiplicity 2\n" + geom(("O", 0, 0, 0), ("H", 0, 0, 1.0)))

# Files.
with tempfile.TemporaryDirectory() as d:
    p = lambda n: os.path.join(d, n)
    run("orbitals", WATER, "--orbital", "5", "--svg", p("o.svg"), "--cube", p("o.cube"), "--points", "20")
    run("orbitals", WATER, "--orbital", "0", "--svg", p("d.svg"))
    run("orbitals", WATER, "--svg", p("l.svg"))
    run("energy", WATER, "--svg", p("c.svg"), "--json", p("e.json"))
    run("scan", H2 + "scan bond 1 2 1 4 5\n", "--svg", p("s.svg"))
    for n in ("o", "d", "l", "c", "s"):
        xml.dom.minidom.parse(p(n + ".svg"))
    check(len(open(p("o.cube")).read().split()) > 8000, "cube size")
    check(json.load(open(p("e.json")))["energy"] == e["energy"], "JSON file")
    run("energy", WATER, "--json", p("missing/x.json"), code=1)

# Refusals: usage and input errors give 2, failed calculations give 1, always with a message.
for task, text, opts, code in (
    ("energy", "", (), 2), ("nonsense", HE, (), 2), ("energy", "geometry\nHe 0 0\nend\n", (), 2), ("energy", HE + "wibble 3\n", (), 2),
    ("energy", HE + "multiplicity 2\n", (), 2), ("energy", HE, ("--threads", "9"), 2), ("energy", HE, ("--frob",), 2), ("energy", "method magic\n" + HE, (), 1),
    ("energy", "method rhf\nmultiplicity 2\n" + H, (), 1), ("scan", HE, (), 2), ("scan", "methods rhf magic\n" + H2 + "scan bond 1 2 1 2 3\n", (), 1), ("excited", "method pbe\n" + HE, (), 2), ("energy", HE + "charge -2\n", (), 1),
    ("energy", WATER + "max_iterations 2\n", (), 1), ("orbitals", HE, ("--orbital", "9", "--svg", "/dev/null"), 2), ("optimise", WATER + "max_steps 1\n", (), 1),
    ("energy", "method fci\nbasis cc-pvtz\n" + WATER.split("sto-3g")[1], (), 1),
):
    r = run(task, text, *opts, code=code)
    check(r.stderr.startswith("orbitalis: ") and len(r.stderr) > 15, f"message for {task}")
check(subprocess.run([EXE], capture_output=True).returncode == 2, "no arguments")
check(subprocess.run([EXE, "energy", "/no/such/file"], capture_output=True).returncode == 2, "missing file")
check(subprocess.run([EXE, "--help"], capture_output=True).returncode == 0, "help")

# Mutated inputs: any outcome is fine except a crash or a hang.
rng = random.Random(5)
seed = H2 + "method ccsd\nbasis 3-21g\nroots 2\n"
for k in range(60):
    t = list(seed)
    for _ in range(rng.randint(1, 4)):
        i = rng.randrange(len(t))
        t[i : i + rng.randint(0, 2)] = rng.choice(["", "9", "-", "e", "\n", " ", "H", "0.5", "é", "#"])
    r = subprocess.run([EXE, "energy", "-"], input="".join(t), capture_output=True, text=True, timeout=120)
    check(r.returncode in (0, 1, 2), f"mutation {k}: exit {r.returncode}")
    check(not re.search(r"AddressSanitizer|runtime error", r.stderr), f"mutation {k}: sanitizer report")

print(f"{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
