// Page logic: the bench on the left, five plates on the right, one solution shared by all of them.
import { fci, fciDimension, FCI_LIMIT } from "./engine/fci.ts";
import { basisSize, BOHR, buildBasis, SYMBOLS, type Atom } from "./engine/integrals.ts";
import { normalModes, relax, type Modes } from "./engine/modes.ts";
import { mulliken, runScf, spinCounts, type Molecule, type Scf } from "./engine/scf.ts";
import type { Camera, Ink } from "./ui/ink.ts";
import { bonded, cameraFor, CURVE_COLORS, drawContours, drawConvergence, drawCurves, drawLadder, drawMode, drawMolecule, drawSpectrum, type CurveData, type Rung } from "./ui/plates.ts";
import { PRESETS } from "./ui/presets.ts";
import { boxAround, densityField, isosurface, molecularPlane, orbitalField, sample, samplePlane, turned, type Contours, type Triangle } from "./ui/surface.ts";

function el<T extends HTMLElement>(id: string): T {
  const e = document.getElementById(id);
  if (!e) throw new Error(`missing element ${id}`);
  return e as T;
}
const canvas = (id: string): HTMLCanvasElement => el<HTMLCanvasElement>(id);
const status = el<HTMLParagraphElement>("status");
const say = (s: string, bad = false): void => {
  status.textContent = s;
  status.classList.toggle("bad", bad);
};
/** Lets the browser paint and answer input between slices of work. */
const breathe = (): Promise<void> => new Promise((r) => setTimeout(r, 0));

/** Runs a drawing at device resolution. */
function draw(c: HTMLCanvasElement, f: (k: Ink, w: number, h: number) => void): void {
  const w = c.clientWidth || 320;
  const h = c.clientHeight || 260;
  const d = Math.min(2, window.devicePixelRatio || 1);
  if (c.width !== Math.round(w * d) || c.height !== Math.round(h * d)) {
    c.width = Math.round(w * d);
    c.height = Math.round(h * d);
  }
  const k = c.getContext("2d");
  if (!k) return;
  k.setTransform(d, 0, 0, d, 0, 0);
  f(k, w, h);
}

// --- state ---------------------------------------------------------------------------------
let molecule: Molecule = { atoms: [], charge: 0, mult: 1 };
let unrestricted = false;
let scf: Scf | null = null;
let cam: Camera = { yaw: 0.6, pitch: 0.35, centre: [0, 0, 0], radius: 5 };
let densityTris: Triangle[] = [];
let showDensity = true;
let orbital: { spin: 0 | 1; k: number } = { spin: 0, k: 0 };
let orbitalTris: Triangle[] = [];
let orbitalContours: Contours | null = null;
let orbitalFlat = false;
let rungs: Rung[] = [];
let step = 0;
const stepContours = new Map<number, Contours>();
let curveX: number[] = [];
let curves: CurveData[] = [];
let cursor = -1;
let modes: Modes | null = null;
let modeScf: Scf | null = null;
let mode = 0;
let phase = 1;
let moving = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
let generation = 0; // invalidates running background work

// --- bench ---------------------------------------------------------------------------------
const preset = el<HTMLSelectElement>("preset");
for (const p of PRESETS) preset.add(new Option(p.name, p.id));

function loadPreset(id: string): void {
  const p = PRESETS.find((q) => q.id === id) ?? PRESETS[0];
  molecule = { charge: p.charge, mult: p.mult, atoms: p.atoms.map(([Z, x, y, z]): Atom => ({ Z, x: [x / BOHR, y / BOHR, z / BOHR] })) };
  unrestricted = p.mult > 1;
  el<HTMLInputElement>("charge").value = String(p.charge);
  el<HTMLInputElement>("mult").value = String(p.mult);
  el<HTMLInputElement>(unrestricted ? "uhf" : "rhf").checked = true;
  fillTable();
}

function fillTable(): void {
  const body = el<HTMLTableSectionElement>("atoms");
  body.replaceChildren();
  molecule.atoms.forEach((a, i) => {
    const row = body.insertRow();
    const sel = document.createElement("select");
    sel.setAttribute("aria-label", `element of atom ${i + 1}`);
    for (let Z = 1; Z <= 10; Z++) sel.add(new Option(SYMBOLS[Z], String(Z)));
    sel.value = String(a.Z);
    row.insertCell().append(sel);
    (["x", "y", "z"] as const).forEach((n, k) => {
      const inp = document.createElement("input");
      inp.type = "number";
      inp.step = "0.05";
      inp.value = (a.x[k] * BOHR).toFixed(3);
      inp.setAttribute("aria-label", `${n} of atom ${i + 1} in angstrom`);
      row.insertCell().append(inp);
    });
    const del = document.createElement("button");
    del.type = "button";
    del.className = "small";
    del.textContent = "×";
    del.setAttribute("aria-label", `remove atom ${i + 1}`);
    del.addEventListener("click", () => {
      if (!readBench()) return;
      if (molecule.atoms.length === 1) return say("A molecule needs at least one atom.", true);
      molecule.atoms.splice(i, 1);
      fillTable();
    });
    row.insertCell().append(del);
  });
}

/** Copies the form into the molecule; reports the first bad entry. */
function readBench(): boolean {
  const rows = [...el<HTMLTableSectionElement>("atoms").rows];
  const atoms: Atom[] = [];
  for (const [i, row] of rows.entries()) {
    const Z = Number(row.querySelector("select")?.value);
    const x = [...row.querySelectorAll("input")].map((q) => (q.value.trim() === "" ? NaN : Number(q.value)));
    if (!x.every((v) => Number.isFinite(v) && Math.abs(v) <= 20)) {
      say(`Atom ${i + 1} needs three coordinates between -20 and 20 angstrom.`, true);
      return false;
    }
    atoms.push({ Z, x: [x[0] / BOHR, x[1] / BOHR, x[2] / BOHR] });
  }
  const charge = Number(el<HTMLInputElement>("charge").value);
  const mult = Number(el<HTMLInputElement>("mult").value);
  if (!Number.isInteger(charge) || !Number.isInteger(mult) || mult < 1) {
    say("Charge and multiplicity must be whole numbers.", true);
    return false;
  }
  molecule = { atoms, charge, mult };
  unrestricted = el<HTMLInputElement>("uhf").checked;
  return true;
}

function results(): void {
  if (!scf) return;
  const q = mulliken(scf);
  const rows: [string, string][] = [
    ["energy", `${scf.E.toFixed(6)} Eh`],
    ["iterations", String(scf.steps.length)],
    ["basis functions", String(scf.ints.n)],
    ["highest occupied", scf.na > 0 ? `${scf.ea[scf.na - 1].toFixed(4)} Eh` : "none"],
    ["lowest empty", scf.na < scf.ints.n ? `${scf.ea[scf.na].toFixed(4)} Eh` : "none"],
    ["spin square", Math.abs(scf.S2).toFixed(4)],
    ["Mulliken charges", scf.mol.atoms.map((a, i) => `${SYMBOLS[a.Z]} ${q[i] >= 0 ? "+" : "−"}${Math.abs(q[i]).toFixed(3)}`).join(", ")],
  ];
  const dl = el<HTMLDListElement>("results");
  dl.replaceChildren();
  for (const [k, v] of rows) {
    const dt = document.createElement("dt");
    dt.textContent = k;
    const dd = document.createElement("dd");
    dd.textContent = v;
    dl.append(dt, dd);
  }
}

const usesUhf = (): boolean => unrestricted || molecule.mult > 1;

async function solveNow(): Promise<void> {
  const g = ++generation;
  say("Solving…");
  await breathe();
  if (g !== generation) return;
  try {
    if (molecule.atoms.length > 8) throw new Error("this page is limited to eight atoms");
    const s = runScf(molecule, { unrestricted: usesUhf(), mix: usesUhf() && molecule.mult === 1 ? 0.6 : 0 });
    adopt(s);
    say(s.converged ? `Converged in ${s.steps.length} iterations.` : "The iterations did not converge; the last one is shown.", !s.converged);
  } catch (e) {
    say(e instanceof Error ? e.message : String(e), true);
    return;
  }
  fillBonds();
  void computeCurves();
}

function adopt(s: Scf): void {
  scf = s;
  molecule = s.mol;
  const c = cameraFor(s.mol.atoms);
  cam = { ...c, yaw: cam.yaw, pitch: cam.pitch };
  step = s.steps.length - 1;
  stepContours.clear();
  orbital = { spin: 0, k: Math.max(0, s.na - 1) };
  modes = null;
  modeScf = null;
  fillModes();
  surfaceDensity();
  surfaceOrbital();
  results();
  const range = el<HTMLInputElement>("iter");
  range.max = String(s.steps.length);
  range.value = range.max;
  drawAll();
}

// --- plates --------------------------------------------------------------------------------
function surfaceDensity(): void {
  if (!scf) return;
  const box = boxAround(scf.mol.atoms, 3.6, 42000);
  densityTris = isosurface(box, sample(box, densityField(scf.basis, scf.Da, scf.Db)), 0.03, false);
}
function surfaceOrbital(): void {
  if (!scf) return;
  const C = orbital.spin ? scf.Cb : scf.Ca;
  const f = orbitalField(scf.basis, C, orbital.k);
  const box = boxAround(scf.mol.atoms, 4.6, 36000);
  orbitalTris = isosurface(box, sample(box, f), 0.06, true);
  const plane = molecularPlane(scf.mol.atoms);
  const a = samplePlane(plane, f);
  const b = a.max < 0.02 ? samplePlane(turned(plane), f) : a;
  orbitalContours = b;
}

/** The same view from a little nearer, for drawings that reach less far than the orbitals. */
const close = (): Camera => ({ ...cam, radius: 0.84 * cam.radius });

function paintMolecule(): void {
  draw(canvas("c-mol"), (k, w, h) => drawMolecule(k, w, h, close(), molecule.atoms, showDensity ? densityTris : []));
}
function paintScf(): void {
  if (!scf) return;
  const s = scf;
  draw(canvas("c-conv"), (k, w, h) => drawConvergence(k, w, h, s.steps, step));
  let c = stepContours.get(step);
  if (!c) {
    c = samplePlane(molecularPlane(s.mol.atoms), densityField(s.basis, s.steps[step].Da, s.steps[step].Db), 60);
    stepContours.set(step, c);
  }
  const cc = c;
  draw(canvas("c-dens"), (k, w, h) => drawContours(k, w, h, cc, s.mol.atoms, false));
  el("iter-out").textContent = `iteration ${step + 1} of ${s.steps.length}: energy ${s.steps[step].E.toFixed(6)}, residual ${s.steps[step].err.toExponential(1)}`;
}
function paintOrbital(): void {
  if (!scf) return;
  const s = scf;
  draw(canvas("c-ladder"), (k, w, h) => {
    rungs = drawLadder(k, w, h, s, usesUhf(), orbital);
  });
  draw(canvas("c-orb"), (k, w, h) => {
    if (orbitalFlat && orbitalContours) drawContours(k, w, h, orbitalContours, s.mol.atoms, true);
    else drawMolecule(k, w, h, cam, s.mol.atoms, orbitalTris, false);
  });
  const e = orbital.spin ? s.eb : s.ea;
  const occ = orbital.k < (orbital.spin ? s.nb : s.na);
  const tag = usesUhf() ? (orbital.spin ? " beta" : " alpha") : "";
  el("orb-out").textContent = `orbital ${orbital.k + 1}${tag}, ${occ ? "occupied" : "empty"}, ${e[orbital.k].toFixed(4)} Eh (${(e[orbital.k] * 27.211386).toFixed(2)} eV)`;
  canvas("c-orb").setAttribute("aria-label", `Orbital ${orbital.k + 1}${tag} drawn as ${orbitalFlat ? "contours" : "an engraved surface"}; drag or use arrow keys to turn it`);
}
function paintCurves(): void {
  draw(canvas("c-curve"), (k, w, h) => drawCurves(k, w, h, curveX, curves, cursor));
  if (cursor >= 0 && cursor < curveX.length && curves.length)
    el("curve-out").textContent = `${curveX[cursor].toFixed(2)} angstrom: ` + curves.map((c) => `${c.name} ${c.y[cursor]?.toFixed(5) ?? "no solution"}`).join(", ");
}
function paintModes(): void {
  const m = modes;
  const s = modeScf;
  if (!m || !s || !m.cm.length) {
    draw(canvas("c-mode"), (k, w, h) => drawMolecule(k, w, h, close(), molecule.atoms));
    draw(canvas("c-spec"), (k, w, h) => drawSpectrum(k, w, h, [], -1));
    return;
  }
  const row = m.cart.a.subarray(mode * m.cart.c, (mode + 1) * m.cart.c);
  draw(canvas("c-mode"), (k, w, h) => drawMode(k, w, h, close(), s.mol.atoms, row, phase));
  draw(canvas("c-spec"), (k, w, h) => drawSpectrum(k, w, h, m.cm, mode));
}
function drawAll(): void {
  paintMolecule();
  paintScf();
  paintOrbital();
  paintCurves();
  paintModes();
}

// --- stretching ----------------------------------------------------------------------------
const bond = el<HTMLSelectElement>("bond");
function fillBonds(): void {
  const was = bond.value;
  bond.replaceChildren();
  const a = molecule.atoms;
  for (let i = 0; i < a.length; i++)
    for (let j = i + 1; j < a.length; j++)
      if (bonded(a[i], a[j])) bond.add(new Option(`${SYMBOLS[a[i].Z]}${i + 1} – ${SYMBOLS[a[j].Z]}${j + 1}`, `${i},${j}`));
  if (a.length > 1 && bond.options.length === 0) bond.add(new Option("atoms 1 – 2", "0,1"));
  if ([...bond.options].some((o) => o.value === was)) bond.value = was;
}

/** Atoms that travel with j when the bond i-j is stretched: everything on its side of the bond. */
function fragment(i: number, j: number): number[] {
  const a = molecule.atoms;
  const seen = new Set([j]);
  const queue = [j];
  for (let q = queue.pop(); q !== undefined; q = queue.pop())
    for (let k = 0; k < a.length; k++)
      if (!seen.has(k) && bonded(a[q], a[k]) && !(q === j && k === i)) {
        seen.add(k);
        queue.push(k);
      }
  return seen.has(i) ? [j] : [...seen];
}

async function computeCurves(): Promise<void> {
  const g = generation;
  curves = [];
  curveX = [];
  cursor = -1;
  const out = el("curve-out");
  if (molecule.atoms.length < 2 || !bond.value) {
    out.textContent = "A single atom has no bond to stretch.";
    draw(canvas("c-curve"), (k, w, h) => drawCurves(k, w, h, [0, 1], [], -1));
    return;
  }
  const [i, j] = bond.value.split(",").map(Number);
  const base = molecule;
  const d = [0, 1, 2].map((k) => base.atoms[j].x[k] - base.atoms[i].x[k]);
  const r0 = Math.hypot(d[0], d[1], d[2]);
  const moving_ = new Set(fragment(i, j));
  const n = 34;
  const from = Math.max(0.55, 0.62 * r0 * BOHR);
  const to = Math.max(3.4, 2.6 * r0 * BOHR);
  curveX = Array.from({ length: n }, (_, k) => from + (k * (to - from)) / (n - 1));
  let na: number;
  let nb: number;
  try {
    [na, nb] = spinCounts(base);
  } catch {
    return;
  }
  const dim = fciDimension(basisSize(buildBasis(base.atoms)), na, nb);
  const withFci = dim <= FCI_LIMIT;
  const closed = na === nb;
  curves = [];
  if (closed) curves.push({ name: "RHF", color: CURVE_COLORS.RHF, y: [] });
  curves.push({ name: "UHF", color: CURVE_COLORS.UHF, y: [] });
  if (withFci) curves.push({ name: "FCI", color: CURVE_COLORS.FCI, y: [] });
  el("curve-note").textContent = withFci
    ? `Full CI over ${dim} determinants.`
    : `Full CI would need ${dim.toLocaleString("en")} determinants; this page stops at ${FCI_LIMIT}. Try a smaller molecule.`;
  // Outward from the longest bond, so that broken-symmetry orbitals are carried inward as a guess.
  const store = curves.map(() => new Array<number | null>(n).fill(null));
  let slice = performance.now();
  let guess: { Ca: Scf["Ca"]; Cb: Scf["Cb"] } | undefined;
  for (let k = n - 1; k >= 0; k--) {
    const f = (curveX[k] / BOHR - r0) / r0;
    const m: Molecule = { ...base, atoms: base.atoms.map((a, q): Atom => ({ Z: a.Z, x: moving_.has(q) ? [a.x[0] + f * d[0], a.x[1] + f * d[1], a.x[2] + f * d[2]] : [a.x[0], a.x[1], a.x[2]] })) };
    let c = 0;
    let ref: Scf | null = null;
    try {
      if (closed) {
        const r = runScf(m);
        if (r.converged) store[c][k] = r.E;
        ref = r;
        c++;
      }
      const tries = [runScf(m, { unrestricted: true, mix: closed ? 0.6 : 0 })];
      if (guess) tries.push(runScf(m, { unrestricted: true, guess }));
      const ok = tries.filter((t) => t.converged).sort((p, q) => p.E - q.E)[0];
      if (ok) {
        // A UHF solution can never lie above the RHF one, which is itself a UHF solution.
        const rhf = closed ? store[0][k] : null;
        store[c][k] = rhf !== null ? Math.min(ok.E, rhf) : ok.E;
        guess = { Ca: ok.Ca, Cb: ok.Cb };
        ref ??= ok;
      }
      c++;
      if (withFci && ref) store[c][k] = fci(ref).E;
    } catch {
      // Geometries with a collapsed basis leave a gap in the curve.
    }
    if (g !== generation) return;
    curves.forEach((q, t) => (q.y = store[t]));
    if (performance.now() - slice > 50 || k === 0) {
      paintCurves();
      out.textContent = `computing, ${n - k} of ${n} points`;
      await breathe();
      if (g !== generation) return;
      slice = performance.now();
    }
  }
  cursor = n - 1;
  const at = el<HTMLInputElement>("reach");
  at.max = String(n);
  at.value = String(n);
  paintCurves();
}

// --- vibrations ----------------------------------------------------------------------------
function fillModes(): void {
  const s = el<HTMLSelectElement>("mode");
  s.replaceChildren();
  if (!modes) s.add(new Option("not computed yet", ""));
  else if (!modes.cm.length) s.add(new Option("an atom does not vibrate", ""));
  else modes.cm.forEach((v, i) => s.add(new Option(`${i + 1}:  ${v < 0 ? "imaginary " : ""}${Math.abs(v).toFixed(0)} cm⁻¹`, String(i))));
  s.disabled = !modes || !modes.cm.length;
}

async function relaxNow(): Promise<boolean> {
  if (!readBench()) return false;
  const g = ++generation;
  const opt = { unrestricted: usesUhf() };
  try {
    let last: { scf: Scf; gmax: number } | null = null;
    let n = 0;
    for (const s of relax(molecule, opt)) {
      last = s;
      say(`Relaxing: step ${++n}, energy ${s.scf.E.toFixed(6)}, force ${s.gmax.toExponential(1)}`);
      molecule = s.scf.mol;
      paintMolecule();
      await breathe();
      if (g !== generation) return false;
    }
    if (!last) return false;
    adopt(last.scf);
    fillTable();
    const ok = last.gmax < 5e-5;
    say(ok ? `Relaxed in ${n} steps.` : `Stopped after ${n} steps with force ${last.gmax.toExponential(1)}.`, !ok);
    fillBonds();
    return ok;
  } catch (e) {
    say(e instanceof Error ? e.message : String(e), true);
    return false;
  }
}

async function vibrateNow(): Promise<void> {
  if (molecule.atoms.length < 2) return say("An atom does not vibrate.", true);
  const button = el<HTMLButtonElement>("vibrate");
  button.disabled = true;
  try {
    if (!(await relaxNow()) || !scf) return;
    const g = generation;
    const it = normalModes(scf, { unrestricted: usesUhf() });
    let r = it.next();
    while (!r.done) {
      say(`Displacing atoms: ${Math.round(100 * r.value)} percent`);
      await breathe();
      if (g !== generation) return;
      r = it.next();
    }
    modes = r.value;
    modeScf = scf;
    mode = 0;
    fillModes();
    say(`${modes.cm.length} normal modes found.`);
    paintModes();
    void computeCurves();
  } catch (e) {
    say(e instanceof Error ? e.message : String(e), true);
  } finally {
    button.disabled = false;
  }
}

let lastTime = 0;
function tick(t: number): void {
  if (moving && modes && modes.cm.length && !document.hidden) {
    phase += Math.min(0.05, (t - lastTime) / 1000) * 5;
    paintModes();
  }
  lastTime = t;
  requestAnimationFrame(tick);
}

// --- input ---------------------------------------------------------------------------------
let queued = false;
function redraw3d(): void {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => {
    queued = false;
    paintMolecule();
    if (!orbitalFlat) paintOrbital();
    paintModes();
  });
}
function turn(dx: number, dy: number): void {
  cam.yaw -= dx;
  cam.pitch = Math.max(-1.5, Math.min(1.5, cam.pitch + dy));
  redraw3d();
}
for (const id of ["c-mol", "c-orb", "c-mode"]) {
  const c = canvas(id);
  let last: [number, number] | null = null;
  c.addEventListener("pointerdown", (e) => {
    last = [e.clientX, e.clientY];
    c.setPointerCapture(e.pointerId);
  });
  c.addEventListener("pointermove", (e) => {
    if (!last) return;
    turn((e.clientX - last[0]) * 0.01, (e.clientY - last[1]) * 0.01);
    last = [e.clientX, e.clientY];
  });
  for (const t of ["pointerup", "pointercancel"] as const) c.addEventListener(t, () => (last = null));
  c.addEventListener("keydown", (e) => {
    const k = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, -0.12], ArrowDown: [0, 0.12] }[e.key];
    if (!k) return;
    e.preventDefault();
    turn(k[0], k[1]);
  });
}
function pickOrbital(k: number, spin: 0 | 1): void {
  if (!scf) return;
  orbital = { spin, k: Math.max(0, Math.min(scf.ints.n - 1, k)) };
  surfaceOrbital();
  paintOrbital();
}
canvas("c-ladder").addEventListener("click", (e) => {
  const b = canvas("c-ladder").getBoundingClientRect();
  const x = e.clientX - b.left;
  const y = e.clientY - b.top;
  let best: Rung | null = null;
  let d = 14;
  for (const r of rungs) {
    const dy = Math.abs(y - r.y);
    const dx = Math.max(0, r.x - x, x - r.x - r.w);
    if (dy + dx < d) {
      d = dy + dx;
      best = r;
    }
  }
  if (best) pickOrbital(best.k, best.spin);
});
el("orb-prev").addEventListener("click", () => pickOrbital(orbital.k - 1, orbital.spin));
el("orb-next").addEventListener("click", () => pickOrbital(orbital.k + 1, orbital.spin));
el("orb-spin").addEventListener("click", () => {
  if (usesUhf()) pickOrbital(orbital.k, orbital.spin ? 0 : 1);
  else say("Alpha and beta share their orbitals in a restricted calculation.");
});
el<HTMLInputElement>("flat").addEventListener("change", (e) => {
  orbitalFlat = (e.target as HTMLInputElement).checked;
  paintOrbital();
});
el<HTMLInputElement>("cloud").addEventListener("change", (e) => {
  showDensity = (e.target as HTMLInputElement).checked;
  paintMolecule();
});
el<HTMLInputElement>("iter").addEventListener("input", (e) => {
  step = Number((e.target as HTMLInputElement).value) - 1;
  paintScf();
});
el<HTMLButtonElement>("replay").addEventListener("click", async () => {
  if (!scf) return;
  const g = generation;
  for (let k = 0; k < scf.steps.length; k++) {
    step = k;
    el<HTMLInputElement>("iter").value = String(k + 1);
    paintScf();
    await new Promise((r) => setTimeout(r, 450));
    if (g !== generation || !scf) return;
  }
});
el<HTMLInputElement>("reach").addEventListener("input", (e) => {
  cursor = Number((e.target as HTMLInputElement).value) - 1;
  paintCurves();
});
bond.addEventListener("change", () => {
  generation++;
  void computeCurves();
});
el<HTMLSelectElement>("mode").addEventListener("change", (e) => {
  mode = Number((e.target as HTMLSelectElement).value);
  paintModes();
});
const pause = el<HTMLButtonElement>("pause");
const label = (): void => {
  pause.textContent = moving ? "Hold still" : "Set moving";
};
pause.addEventListener("click", () => {
  moving = !moving;
  label();
  paintModes();
});
preset.addEventListener("change", () => {
  loadPreset(preset.value);
  void solveNow();
});
el("add").addEventListener("click", () => {
  if (!readBench()) return;
  if (molecule.atoms.length >= 8) return say("This page is limited to eight atoms.", true);
  const far = Math.max(...molecule.atoms.map((a) => a.x[2]));
  molecule.atoms.push({ Z: 1, x: [0, 0, far + 1.8] });
  fillTable();
  say("Added a hydrogen atom. Adjust it, then solve.");
});
el<HTMLFormElement>("bench").addEventListener("submit", (e) => {
  e.preventDefault();
  if (readBench()) void solveNow();
});
el("relax").addEventListener("click", async () => {
  if (await relaxNow()) void computeCurves();
});
el("vibrate").addEventListener("click", () => void vibrateNow());
new ResizeObserver(() => drawAll()).observe(el("plates"));

label();
loadPreset(PRESETS[0].id);
fillModes();
void solveNow();
requestAnimationFrame(tick);
