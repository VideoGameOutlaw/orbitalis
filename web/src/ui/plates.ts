// The drawings, as pure functions of a context, a size and data. None of them touches the document.
import { SYMBOLS, type Atom } from "../engine/integrals.ts";
import type { Scf, Step } from "../engine/scf.ts";
import { disc, FADED, INK, MADDER, noise, paper, PAPER, pen, RULE, text, VERDIGRIS, viewOf, type Camera, type Ink, type Vec3 } from "./ink.ts";
import { contourSegments, engrave, type Contours, type Solid, type Triangle } from "./surface.ts";

const RADIUS = [0, 0.32, 0.3, 0.62, 0.56, 0.54, 0.5, 0.48, 0.46, 0.44, 0.44];
const COVALENT = [0, 0.59, 0.53, 2.42, 1.81, 1.59, 1.44, 1.34, 1.25, 1.08, 1.1];

export function bonded(a: Atom, b: Atom): boolean {
  return Math.hypot(a.x[0] - b.x[0], a.x[1] - b.x[1], a.x[2] - b.x[2]) < 1.3 * (COVALENT[a.Z] + COVALENT[b.Z]);
}

export function cameraFor(atoms: readonly Atom[], margin = 2.2): Camera {
  const n = Math.max(1, atoms.length);
  const centre = [0, 1, 2].map((k) => atoms.reduce((s, a) => s + a.x[k], 0) / n) as unknown as Vec3;
  let r = 0;
  for (const a of atoms) r = Math.max(r, Math.hypot(a.x[0] - centre[0], a.x[1] - centre[1], a.x[2] - centre[2]));
  return { yaw: 0.6, pitch: 0.35, centre, radius: r + margin };
}

/** Atoms as hatched balls and bonds as double pen strokes, optionally inside an engraved surface. */
export function drawMolecule(c: Ink, w: number, h: number, cam: Camera, atoms: readonly Atom[], tris: readonly Triangle[] = [], labels = true): void {
  paper(c, w, h);
  const view = viewOf(cam, w, h);
  const solids: Solid[] = engrave(c, view, tris);
  const P = atoms.map((a) => view.project(a.x));
  atoms.forEach((a, i) => {
    for (let j = 0; j < i; j++) {
      if (!bonded(a, atoms[j])) continue;
      const A = P[i];
      const B = P[j];
      const len = Math.hypot(B[0] - A[0], B[1] - A[1]) || 1;
      const ox = (-(B[1] - A[1]) / len) * 2.4;
      const oy = ((B[0] - A[0]) / len) * 2.4;
      solids.push({
        z: (A[2] + B[2]) / 2 - 0.2,
        draw: () => {
          pen(c, [[A[0], A[1]], [B[0], B[1]]], PAPER, 4.2, i, 0);
          pen(c, [[A[0] + ox, A[1] + oy], [B[0] + ox, B[1] + oy]], INK, 1.3, i * 5 + j);
          pen(c, [[A[0] - ox, A[1] - oy], [B[0] - ox, B[1] - oy]], INK, 1.3, i * 7 + j + 3);
        },
      });
    }
    const p = P[i];
    const r = Math.max(5, RADIUS[a.Z] * view.scale);
    solids.push({
      z: p[2],
      draw: () => {
        disc(c, p[0], p[1], r, PAPER, INK, 1.5);
        // Crescent hatching on the shaded side.
        for (let k = 0; k < 7; k++) {
          const t = -0.2 + 0.17 * k;
          const half = Math.sqrt(Math.max(0, 1 - t * t)) * 0.92;
          const along = [0.64, 0.77];
          const across = [0.77, -0.64];
          const from = Math.max(-half, -half + 0.35 * (6 - k) * 0.2);
          pen(
            c,
            [
              [p[0] + r * (t * along[0] + from * across[0]), p[1] + r * (t * along[1] + from * across[1])],
              [p[0] + r * (t * along[0] + half * across[0]), p[1] + r * (t * along[1] + half * across[1])],
            ],
            INK,
            0.7,
            k + i,
            0.15,
          );
        }
        if (labels) {
          disc(c, p[0], p[1], Math.min(r * 0.62, 10), PAPER, PAPER, 0);
          text(c, SYMBOLS[a.Z], p[0], p[1] + 4.5, 13, "center");
        }
      },
    });
  });
  solids.sort((a, b) => a.z - b.z).forEach((s) => s.draw());
}

const DENSITY_LEVELS = [0.004, 0.015, 0.04, 0.09, 0.18, 0.35, 0.8, 2];
const ORBITAL_LEVELS = [0.02, 0.045, 0.08, 0.13, 0.2, 0.32];

/** Contour chart of one sampled plane with the nuclei marked. */
export function drawContours(c: Ink, w: number, h: number, k: Contours, atoms: readonly Atom[], signed: boolean): void {
  paper(c, w, h);
  const s = Math.min(w, h) - 12;
  const x0 = (w - s) / 2;
  const y0 = (h - s) / 2;
  const levels = signed ? ORBITAL_LEVELS.flatMap((l) => [l, -l]) : DENSITY_LEVELS;
  levels.forEach((l) => {
    const seg = contourSegments(k, l);
    if (!seg.length) return;
    c.strokeStyle = l < 0 ? MADDER : INK;
    c.lineWidth = 0.7 + 0.9 * Math.min(1, Math.abs(l) * 3);
    c.lineCap = "round";
    c.setLineDash(l < 0 ? [4, 3] : []);
    c.beginPath();
    for (const g of seg) {
      c.moveTo(x0 + g[0] * s, y0 + g[1] * s);
      c.lineTo(x0 + g[2] * s, y0 + g[3] * s);
    }
    c.stroke();
    c.setLineDash([]);
  });
  const p = k.plane;
  for (const a of atoms) {
    const d: Vec3 = [a.x[0] - p.o[0], a.x[1] - p.o[1], a.x[2] - p.o[2]];
    const x = x0 + (s * ((d[0] * p.u[0] + d[1] * p.u[1] + d[2] * p.u[2]) / p.ext + 1)) / 2;
    const y = y0 + (s * (1 - (d[0] * p.v[0] + d[1] * p.v[1] + d[2] * p.v[2]) / p.ext)) / 2;
    pen(c, [[x - 4, y], [x + 4, y]], INK, 1.4, 2, 0);
    pen(c, [[x, y - 4], [x, y + 4]], INK, 1.4, 3, 0);
    text(c, SYMBOLS[a.Z], x + 6, y - 6, 13, "left", INK, true);
  }
  pen(c, [[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s], [x0, y0]], RULE, 1, 9);
}

function frame(c: Ink, w: number, h: number): { x0: number; x1: number; y0: number; y1: number } {
  const f = { x0: w < 420 ? 46 : 58, x1: w - 14, y0: 16, y1: h - 38 };
  pen(c, [[f.x0, f.y0], [f.x0, f.y1], [f.x1, f.y1]], INK, 1.4, 4);
  return f;
}

/** Error of each iteration on a logarithmic scale, as inked points joined by a line. */
export function drawConvergence(c: Ink, w: number, h: number, steps: readonly Step[], current: number): void {
  paper(c, w, h);
  const f = frame(c, w, h);
  const n = steps.length;
  const X = (i: number): number => f.x0 + 14 + (n < 2 ? 0 : (i / (n - 1)) * (f.x1 - f.x0 - 28));
  const top = 1;
  const bottom = -9;
  const Y = (v: number): number => f.y0 + ((top - Math.max(bottom, Math.min(top, Math.log10(v + 1e-30)))) / (top - bottom)) * (f.y1 - f.y0);
  for (let e = bottom; e <= top; e += 2) {
    const y = Y(10 ** e);
    c.strokeStyle = RULE;
    c.lineWidth = 0.6;
    c.beginPath();
    c.moveTo(f.x0, y);
    c.lineTo(f.x1, y);
    c.stroke();
    text(c, e === 0 ? "1" : `1e${e}`, f.x0 - 6, y + 4, 12, "right", FADED);
  }
  pen(c, steps.map((s, i) => [X(i), Y(s.err)] as const), INK, 1.6, 6);
  steps.forEach((s, i) => disc(c, X(i), Y(s.err), i === current ? 5.5 : 3, i === current ? MADDER : PAPER, i === current ? MADDER : INK));
  text(c, "iteration", (f.x0 + f.x1) / 2, h - 10, 13, "center", FADED, true);
  for (let i = 0; i < n; i += Math.max(1, Math.ceil(n / 8))) text(c, String(i + 1), X(i), f.y1 + 15, 12, "center", FADED);
}

/** Ladder of orbital energies; returns hit boxes for the rungs. */
export interface Rung {
  x: number;
  y: number;
  w: number;
  spin: 0 | 1;
  k: number;
}
export function drawLadder(c: Ink, w: number, h: number, r: Scf, unrestricted: boolean, selected: { spin: 0 | 1; k: number } | null): Rung[] {
  paper(c, w, h);
  const all = unrestricted ? [r.ea, r.eb] : [r.ea];
  // The core levels lie far below; the scale is compressed with asinh so that they stay on the page.
  const squash = (e: number): number => Math.asinh(e * 2.2);
  let lo = Infinity;
  let hi = -Infinity;
  for (const e of all)
    for (const v of e) {
      lo = Math.min(lo, squash(v));
      hi = Math.max(hi, squash(v));
    }
  const pad = 0.08 * (hi - lo || 1);
  const Y = (e: number): number => 14 + ((hi + pad - squash(e)) / (hi - lo + 2 * pad || 1)) * (h - 44);
  const rungs: Rung[] = [];
  const zero = Y(0);
  if (zero > 14 && zero < h - 30) {
    c.setLineDash([2, 4]);
    pen(c, [[40, zero], [w - 10, zero]], RULE, 1, 1, 0);
    c.setLineDash([]);
    text(c, "0", 34, zero + 4, 12, "right", FADED);
  }
  all.forEach((e, sp) => {
    const cw = (w - 60) / all.length;
    const base = 48 + sp * cw;
    const occ = sp ? r.nb : r.na;
    let k = 0;
    while (k < e.length) {
      let m = k;
      while (m + 1 < e.length && Math.abs(Y(e[m + 1]) - Y(e[k])) < 17) m++;
      const cnt = m - k + 1;
      const slot = Math.min(56, (cw - 10) / cnt);
      for (let q = k; q <= m; q++) {
        const x = base + cw / 2 - (cnt * slot) / 2 + (q - k) * slot + 4;
        const y = Y(e[q]);
        const len = slot - 8;
        const sel = selected !== null && selected.spin === sp && selected.k === q;
        const filled = q < occ;
        pen(c, [[x, y], [x + len, y]], sel ? MADDER : filled ? INK : FADED, sel ? 4 : filled ? 2.4 : 1.2, q + 3, 0.25);
        if (filled) {
          const arrows = unrestricted ? [sp === 0 ? 1 : -1] : q < r.nb ? [1, -1] : [1];
          arrows.forEach((d, a) => {
            const ax = x + len / 2 + (arrows.length === 2 ? (a ? 5 : -5) : 0);
            pen(c, [[ax, y + 7 * d], [ax, y - 7 * d]], INK, 1.2, a, 0.1);
            pen(c, [[ax - 2.5, y - 4 * d], [ax, y - 7 * d], [ax + 2.5, y - 4 * d]], INK, 1.2, a + 5, 0.1);
          });
        }
        rungs.push({ x: x - 3, y, w: len + 6, spin: sp as 0 | 1, k: q });
      }
      k = m + 1;
    }
    if (unrestricted) text(c, sp ? "beta" : "alpha", base + cw / 2, h - 8, 13, "center", FADED, true);
  });
  text(c, "energy", 6, 14, 12, "left", FADED, true);
  if (!unrestricted) text(c, "levels, core compressed", w / 2, h - 8, 13, "center", FADED, true);
  return rungs;
}

export interface CurveData {
  name: string;
  color: string;
  y: (number | null)[];
}
export const CURVE_COLORS = { RHF: MADDER, UHF: VERDIGRIS, FCI: INK } as const;

/** Potential curves over bond length in angstrom, with a movable reading line. */
export function drawCurves(c: Ink, w: number, h: number, x: readonly number[], curves: readonly CurveData[], cursor: number): void {
  paper(c, w, h);
  const f = frame(c, w, h);
  let lo = Infinity;
  let hi = -Infinity;
  for (const k of curves)
    for (const v of k.y)
      if (v !== null) {
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
  if (!Number.isFinite(lo)) {
    text(c, "computing the curves", w / 2, h / 2, 15, "center", FADED, true);
    return;
  }
  // The repulsive wall would flatten everything else; cut it a little above the stretched energies.
  const tails = curves.map((k) => k.y.filter((v): v is number => v !== null).at(-1) ?? hi);
  hi = Math.min(hi, Math.max(...tails) + 0.6 * Math.max(0.05, Math.max(...tails) - lo));
  const X = (v: number): number => f.x0 + ((v - x[0]) / (x[x.length - 1] - x[0])) * (f.x1 - f.x0);
  const Y = (v: number): number => f.y0 + ((hi - v) / (hi - lo || 1)) * (f.y1 - f.y0 - 10) + 4;
  for (let k = 0; k <= 4; k++) {
    const v = lo + (k * (hi - lo)) / 4;
    text(c, v.toFixed(w < 420 ? 2 : 3), f.x0 - 5, Y(v) + 4, 11, "right", FADED);
    const xv = x[0] + (k * (x[x.length - 1] - x[0])) / 4;
    text(c, xv.toFixed(1), X(xv), f.y1 + 15, 12, k === 4 ? "right" : "center", FADED);
  }
  text(c, "bond length / angstrom", (f.x0 + f.x1) / 2, h - 8, 13, "center", FADED, true);
  curves.forEach((k, i) => {
    let run: [number, number][] = [];
    const flush = (): void => {
      pen(c, run, k.color, 2, i + 2, 0.2);
      run = [];
    };
    k.y.forEach((v, j) => {
      if (v === null || v > hi + 0.02 * (hi - lo)) flush();
      else run.push([X(x[j]), Y(v)]);
    });
    flush();
    if (cursor >= 0 && cursor < x.length) {
      const v = k.y[cursor];
      if (v !== null && v <= hi) disc(c, X(x[cursor]), Y(v), 4, PAPER, k.color, 1.8);
    }
    text(c, k.name, f.x1 - 4, f.y1 - 10 - 17 * (curves.length - 1 - i), 14, "right", k.color, true);
  });
  if (cursor >= 0 && cursor < x.length) {
    c.setLineDash([3, 3]);
    pen(c, [[X(x[cursor]), f.y0], [X(x[cursor]), f.y1]], FADED, 0.9, 1, 0);
    c.setLineDash([]);
  }
}

/** Molecule with the displacement of one mode as arrows; phase moves the atoms. */
export function drawMode(c: Ink, w: number, h: number, cam: Camera, atoms: readonly Atom[], mode: ArrayLike<number>, phase: number): void {
  const amp = 0.45;
  const moved = atoms.map((a, i): Atom => ({ Z: a.Z, x: [0, 1, 2].map((k) => a.x[k] + amp * Math.sin(phase) * mode[3 * i + k]) as [number, number, number] }));
  drawMolecule(c, w, h, cam, moved);
  const view = viewOf(cam, w, h);
  atoms.forEach((a, i) => {
    const len = Math.hypot(mode[3 * i], mode[3 * i + 1], mode[3 * i + 2]);
    if (len < 0.08) return;
    const A = view.project(a.x);
    const B = view.project([a.x[0] + 1.5 * mode[3 * i], a.x[1] + 1.5 * mode[3 * i + 1], a.x[2] + 1.5 * mode[3 * i + 2]]);
    const dx = B[0] - A[0];
    const dy = B[1] - A[1];
    const l = Math.hypot(dx, dy);
    if (l < 6) return;
    pen(c, [[A[0], A[1]], [B[0], B[1]]], MADDER, 1.6, i + 2, 0.3);
    const ux = dx / l;
    const uy = dy / l;
    pen(c, [[B[0] - 7 * ux - 4 * uy, B[1] - 7 * uy + 4 * ux], [B[0], B[1]], [B[0] - 7 * ux + 4 * uy, B[1] - 7 * uy - 4 * ux]], MADDER, 1.6, i + 9, 0.2);
  });
}

/** Stick spectrum of the modes. */
export function drawSpectrum(c: Ink, w: number, h: number, cm: readonly number[], selected: number): void {
  paper(c, w, h);
  const y = h - 30;
  const hi = 500 * Math.ceil((Math.max(1000, ...cm) + 200) / 500);
  const X = (v: number): number => 16 + (v / hi) * (w - 36);
  pen(c, [[12, y], [w - 12, y]], INK, 1.4, 3);
  for (let v = 0; v <= hi; v += w < 420 ? 2000 : 1000) {
    pen(c, [[X(v), y], [X(v), y + 5]], INK, 1, v, 0);
    text(c, String(v), X(v), y + 19, 12, "center", FADED);
  }
  cm.forEach((v, i) => {
    if (v <= 0) return;
    const sel = i === selected;
    pen(c, [[X(v), y], [X(v), 14 + 6 * (1 + noise(i))]], sel ? MADDER : INK, sel ? 3 : 1.6, i, 0.3);
  });
}
