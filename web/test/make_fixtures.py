"""Writes fixtures.json with reference values from the C++ program.

usage: python3 make_fixtures.py path/to/orbitalis
"""
import json
import os
import subprocess
import sys
import tempfile

SYM = ["", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne"]
CASES = [
    ("H2", 0, 1, [(1, 0, 0, 0), (1, 0, 0, 1.4)], "rhf uhf fci"),
    ("stretched H2", 0, 1, [(1, 0, 0, 0), (1, 0, 0, 4.0)], "rhf uhf fci"),
    ("HeH+", 1, 1, [(2, 0, 0, 0), (1, 0.3, 0.2, 1.4)], "rhf fci"),
    ("LiH", 0, 1, [(3, 0, 0, 0), (1, 0, 0.5, 3.0)], "rhf fci"),
    ("H2O", 0, 1, [(8, 0, -0.143225816552, 0), (1, 1.638036840407, 1.136548822547, 0), (1, -1.638036840407, 1.136548822547, 0)], "rhf fci"),
    ("NH3 tilted", 0, 1, [(7, 0.1, 0.2, 0.3), (1, 1.8, 0, -0.5), (1, -0.8, 1.6, -0.6), (1, -0.9, -1.5, -0.4)], "rhf"),
    ("N2", 0, 1, [(7, 0, 0, 0), (7, 0, 0, 2.1)], "rhf"),
    ("HCN", 0, 1, [(1, 0, 0, -2.0), (6, 0, 0, 0), (7, 0, 0, 2.2)], "rhf"),
    ("H2CO", 0, 1, [(6, 0, 0, 0), (8, 0, 0, 2.28), (1, 0, 1.77, -1.1), (1, 0, -1.77, -1.1)], "rhf"),
    ("OH radical", 0, 2, [(8, 0, 0, 0), (1, 0, 0, 1.85)], "uhf"),
    ("O2 triplet", 0, 3, [(8, 0, 0, 0), (8, 0, 0, 2.3)], "uhf"),
    ("Ne", 0, 1, [(10, 0, 0, 0)], "rhf"),
]


def run(exe, task, text):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "in")
        with open(p, "w") as f:
            f.write(text)
        return json.loads(subprocess.run([exe, task, p, "--json", "-"], capture_output=True, text=True, check=True).stdout)


def main():
    exe = sys.argv[1]
    out = []
    for name, charge, mult, atoms, what in CASES:
        body = f"basis sto-3g\nunits bohr\ncharge {charge}\nmultiplicity {mult}\ngeometry\n" + "".join(f"{SYM[a[0]]} {a[1]!r} {a[2]!r} {a[3]!r}\n" for a in atoms) + "end\n"
        f = {"name": name, "charge": charge, "mult": mult, "atoms": atoms}
        if "rhf" in what:
            r = run(exe, "gradient", "method rhf\n" + body)
            f["rhf"], f["orbitals"], f["gradient"] = r["energy"], r["orbital_energies_alpha"], r["gradient"]
            f["mulliken"] = run(exe, "properties", "method rhf\n" + body)["mulliken"]
        if "uhf" in what:
            f["uhf"] = run(exe, "energy", "method uhf\nmix 0.6\n" + body)["energy"]
        if "fci" in what:
            f["fci"] = run(exe, "energy", "method fci\n" + body)["energy"]
        out.append(f)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures.json"), "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")


main()
