// Every plate must leave ink on the page at phone and desktop widths, for every preset, and keep its labels inside.
import assert from "node:assert/strict";
import { writeFileSync } from "node:fs";
import test from "node:test";
import { fci, fciDimension, FCI_LIMIT } from "../src/engine/fci.ts";
import { BOHR, type Atom } from "../src/engine/integrals.ts";
import { internalSpace } from "../src/engine/modes.ts";
import { runScf, type Molecule, type Scf } from "../src/engine/scf.ts";
import { cameraFor, CURVE_COLORS, drawContours, drawConvergence, drawCurves, drawLadder, drawMode, drawMolecule, drawSpectrum } from "../src/ui/plates.ts";
import { PRESETS, type Preset } from "../src/ui/presets.ts";
import { boxAround, contourSegments, densityField, isosurface, molecularPlane, orbitalField, sample, samplePlane, turned } from "../src/ui/surface.ts";
import { Raster } from "./raster.ts";

const molecule = (p: Preset): Molecule => ({ charge: p.charge, mult: p.mult, atoms: p.atoms.map(([Z, x, y, z]): Atom => ({ Z, x: [x / BOHR, y / BOHR, z / BOHR] })) });
const out = process.env["PLATES_OUT"];

function check(name: string, r: Raster, least: number): void {
  if (out) writeFileSync(`${out}/${name.replace(/\W+/g, "-")}.png`, r.png());
  // Plates are fitted to the shorter side, so the coverage is judged against that square.
  const share = Math.min(r.w, r.h) ** 2 / (r.w * r.h);
  assert.ok(r.coverage() > least * share, `${name}: only ${(100 * r.coverage()).toFixed(2)} percent of the canvas is inked`);
  for (const t of r.texts) assert.ok(t.x0 >= -3 && t.x1 <= r.w + 3 && t.y > 0 && t.y <= r.h, `${name}: label "${t.s}" leaves the canvas (${t.x0.toFixed(0)}..${t.x1.toFixed(0)} of ${r.w})`);
}

// Canvas widths that the layout gives at 375, 1024 and 1440 pixels of viewport.
const SIZES: [string, number, number][] = [
  ["phone", 311, 340],
  ["tablet", 290, 400],
  ["wide", 720, 400],
];

for (const p of PRESETS)
  test(`plates are drawn for ${p.name}`, () => {
    const m = molecule(p);
    const s: Scf = runScf(m);
    assert.ok(s.converged);
    const un = p.mult > 1;
    const dens = densityField(s.basis, s.Da, s.Db);
    const box = boxAround(m.atoms, 3.6, 30000);
    const cloud = isosurface(box, sample(box, dens), 0.03, false);
    assert.ok(cloud.length > 300);
    const plane = molecularPlane(m.atoms);
    const cam = cameraFor(m.atoms);
    const Q = internalSpace(m, true);
    const mode = Float64Array.from({ length: Q.r }, (_, i) => Q.a[i * Q.c]);
    for (const [n, w, h] of SIZES) {
      let r = new Raster(w, h);
      drawMolecule(r, w, h, cam, m.atoms, cloud);
      check(`${p.id} ${n} molecule`, r, 0.1);
      r = new Raster(w, h);
      drawMolecule(r, w, h, cam, m.atoms);
      check(`${p.id} ${n} bare`, r, 0.003);
      r = new Raster(w, 280);
      drawConvergence(r, w, 280, s.steps, 1);
      check(`${p.id} ${n} convergence`, r, 0.008);
      r = new Raster(w, 280);
      drawContours(r, w, 280, samplePlane(plane, dens, 60), m.atoms, false);
      check(`${p.id} ${n} contours`, r, 0.025);
      r = new Raster(w, h);
      const rungs = drawLadder(r, w, h, s, un, { spin: 0, k: s.na - 1 });
      check(`${p.id} ${n} ladder`, r, 0.003);
      assert.equal(rungs.length, s.ints.n * (un ? 2 : 1));
      r = new Raster(w, h);
      drawMode(r, w, h, cam, m.atoms, mode, 1);
      check(`${p.id} ${n} mode`, r, 0.003);
      r = new Raster(w, 130);
      drawSpectrum(r, w, 130, [2170, 4140, 4391], 1);
      check(`${p.id} ${n} spectrum`, r, 0.008);
    }
    for (let k = 0; k < s.ints.n; k++) {
      const f = orbitalField(s.basis, s.Ca, k);
      const b = boxAround(m.atoms, 4.6, 36000);
      const tris = isosurface(b, sample(b, f), 0.06, true);
      assert.ok(tris.length > 30, `orbital ${k + 1} has a surface`);
      let c = samplePlane(plane, f);
      if (c.max < 0.02) c = samplePlane(turned(plane), f);
      const r = new Raster(311, 340);
      drawContours(r, 311, 340, c, m.atoms, true);
      check(`${p.id} orbital ${k + 1} contours`, r, 0.008);
      if (p.id === "h2o" || k === s.na - 1) {
        const e = new Raster(311, 340);
        drawMolecule(e, 311, 340, cam, m.atoms, tris, false);
        check(`${p.id} orbital ${k + 1} surface`, e, 0.02);
      }
    }
  });

test("curves are drawn, with and without full CI", () => {
  const x = Array.from({ length: 34 }, (_, k) => 0.5 + k * 0.09);
  const at = (d: number): Molecule => ({ charge: 0, mult: 1, atoms: [{ Z: 1, x: [0, 0, 0] }, { Z: 1, x: [0, 0, d / BOHR] }] });
  const rhf = x.map((d) => runScf(at(d)));
  const set = [
    { name: "RHF", color: CURVE_COLORS.RHF, y: rhf.map((r) => r.E) },
    { name: "UHF", color: CURVE_COLORS.UHF, y: x.map((d) => runScf(at(d), { unrestricted: true, mix: 0.6 }).E) },
    { name: "FCI", color: CURVE_COLORS.FCI, y: rhf.map((r) => fci(r).E) },
  ];
  for (const [n, w, h] of SIZES) {
    const r = new Raster(w, h);
    drawCurves(r, w, h, x, set, 20);
    check(`curves ${n}`, r, 0.012);
    const g = new Raster(w, h);
    drawCurves(g, w, h, x, [{ ...set[0], y: set[0].y.map((v, i) => (i % 7 ? v : null)) }], -1);
    check(`gappy curves ${n}`, g, 0.008);
  }
  // The variational order holds at every point.
  x.forEach((_, i) => {
    assert.ok(set[2].y[i] <= set[1].y[i] + 1e-8 && set[1].y[i] <= set[0].y[i] + 1e-8);
  });
});

test("isosurfaces are closed and enclose the right volume", () => {
  // Sphere of radius 2.5: area and divergence-theorem volume.
  const atoms: Atom[] = [{ Z: 2, x: [0.1, -0.2, 0.3] }];
  const box = boxAround(atoms, 3.5, 60000);
  const v = sample(box, (x, y, z) => 2.5 - Math.hypot(x - 0.1, y + 0.2, z - 0.3));
  const t = isosurface(box, v, 0, false);
  let vol = 0;
  let area = 0;
  for (const k of t) {
    const [a, b, c] = k.p;
    const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    const s = 0.5 * Math.hypot(u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]);
    area += s;
    vol += (s * (a[0] * k.n[0] + a[1] * k.n[1] + a[2] * k.n[2])) / 3;
  }
  assert.ok(Math.abs(vol / ((4 / 3) * Math.PI * 2.5 ** 3) - 1) < 0.01, `volume ${vol}`);
  assert.ok(Math.abs(area / (4 * Math.PI * 2.5 ** 2) - 1) < 0.02, `area ${area}`);
});

test("contours follow a circle", () => {
  const plane = molecularPlane([{ Z: 1, x: [0, 0, 0] }]);
  const c = samplePlane(plane, (x, y, z) => Math.hypot(x, y, z), 80);
  const seg = contourSegments(c, 1.5);
  let len = 0;
  for (const [a, b, d, e] of seg) len += Math.hypot(d - a, e - b) * 2 * plane.ext;
  assert.ok(Math.abs(len / (2 * Math.PI * 1.5) - 1) < 0.01);
});

test("full CI limits are what the page says", () => {
  assert.equal(fciDimension(7, 5, 5), 441);
  assert.ok(fciDimension(7, 3, 3) <= FCI_LIMIT && fciDimension(8, 5, 5) > FCI_LIMIT);
});
