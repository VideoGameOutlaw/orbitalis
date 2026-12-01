// Engine tests. Reference energies were produced by the C++ program (web/test/fixtures.json) or are published.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fci } from "../src/engine/fci.ts";
import { boys, type Atom } from "../src/engine/integrals.ts";
import { normalModes, relax } from "../src/engine/modes.ts";
import { mulliken, runScf, scfGradient, type Molecule } from "../src/engine/scf.ts";

interface Fixture {
  name: string;
  charge: number;
  mult: number;
  atoms: [number, number, number, number][];
  rhf?: number;
  uhf?: number;
  fci?: number;
  orbitals?: number[];
  gradient?: number[];
  mulliken?: number[];
}
const fixtures = JSON.parse(readFileSync(new URL("./fixtures.json", import.meta.url), "utf8")) as Fixture[];
const molecule = (f: Fixture): Molecule => ({ charge: f.charge, mult: f.mult, atoms: f.atoms.map(([Z, x, y, z]): Atom => ({ Z, x: [x, y, z] })) });
const near = (a: number, b: number, tol: number, what = ""): void => assert.ok(Math.abs(a - b) <= tol, `${what} ${a} vs ${b} (off by ${Math.abs(a - b)})`);

test("boys function", () => {
  const F = new Float64Array(16);
  boys(8, 0, F);
  for (let m = 0; m <= 8; m++) near(F[m], 1 / (2 * m + 1), 1e-15);
  // Two-sided limit at the table edge, and the recursion identity.
  for (const T of [0.03, 1.7, 12.34, 35.99, 36.01, 80]) {
    boys(6, T, F);
    for (let m = 0; m < 6; m++) near((2 * m + 1) * F[m], 2 * T * F[m + 1] + Math.exp(-T), 1e-13);
  }
});

for (const f of fixtures) {
  test(`agrees with the C++ engine: ${f.name}`, () => {
    const m = molecule(f);
    if (f.rhf !== undefined) {
      const r = runScf(m);
      assert.ok(r.converged);
      near(r.E, f.rhf, 1e-8, "RHF");
      f.orbitals?.forEach((e, i) => near(r.ea[i], e, 1e-6, "orbital"));
      f.mulliken?.forEach((q, i) => near(mulliken(r)[i], q, 1e-5, "charge"));
      if (f.gradient) {
        const g = scfGradient(r);
        f.gradient.forEach((x, i) => near(g[i], x, 1e-6, "gradient"));
      }
      if (f.fci !== undefined) near(fci(r).E, f.fci, 1e-7, "FCI");
    }
    if (f.uhf !== undefined) {
      const r = runScf(m, { unrestricted: true, mix: 0.6 });
      assert.ok(r.converged);
      near(r.E, f.uhf, 1e-7, "UHF");
    }
  });
}

test("gradient equals the finite difference of the energy", () => {
  const m: Molecule = { charge: 1, mult: 2, atoms: [{ Z: 8, x: [0, 0, 0.1] }, { Z: 1, x: [1.7, 0.2, 1.1] }, { Z: 1, x: [-1.6, 0, 1.2] }] };
  const g = scfGradient(runScf(m));
  for (let k = 0; k < 9; k++) {
    const e = [1e-3, -1e-3].map((h) => {
      const c: Molecule = { ...m, atoms: m.atoms.map((a) => ({ Z: a.Z, x: [...a.x] })) };
      c.atoms[Math.floor(k / 3)].x[k % 3] += h;
      return runScf(c).E;
    });
    near(g[k], (e[0] - e[1]) / 2e-3, 1e-6);
  }
});

test("relaxation and normal modes of water reach the published STO-3G values", () => {
  let last = null;
  for (const s of relax({ charge: 0, mult: 1, atoms: [{ Z: 8, x: [0, 0, 0] }, { Z: 1, x: [1.5, 0.1, 1.1] }, { Z: 1, x: [-1.4, 0, 1.2] }] })) last = s;
  assert.ok(last && last.gmax < 5e-5);
  near(last.scf.E, -74.9659, 2e-5);
  const it = normalModes(last.scf);
  let r = it.next();
  while (!r.done) r = it.next();
  assert.equal(r.value.cm.length, 3);
  [2170, 4140, 4391].forEach((v, k) => near(r.value!.cm ? (r.value as { cm: number[] }).cm[k] : 0, v, 5));
});

test("stretched hydrogen: UHF falls below RHF and FCI below both", () => {
  const h = (R: number): Molecule => ({ charge: 0, mult: 1, atoms: [{ Z: 1, x: [0, 0, 0] }, { Z: 1, x: [0, 0, R] }] });
  const a = runScf(h(1.4));
  near(runScf(h(1.4), { unrestricted: true, mix: 0.6 }).E, a.E, 1e-8);
  const r = runScf(h(5));
  const u = runScf(h(5), { unrestricted: true, mix: 0.6 });
  assert.ok(u.E < r.E - 0.05);
  assert.ok(fci(r).E <= u.E + 1e-9);
  near(u.S2, 1, 0.02);
});

test("bad molecules are refused with a message", () => {
  assert.throws(() => runScf({ charge: 0, mult: 2, atoms: [{ Z: 2, x: [0, 0, 0] }] }), /multiplicity/);
  assert.throws(() => runScf({ charge: 0, mult: 1, atoms: [{ Z: 1, x: [0, 0, 0] }, { Z: 1, x: [0, 0, 0] }] }), /linearly dependent|on top/);
  assert.throws(() => runScf({ charge: -4, mult: 1, atoms: [{ Z: 2, x: [0, 0, 0] }] }), /minimal basis/);
});
