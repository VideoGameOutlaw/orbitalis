// Sampling of orbitals and densities, marching tetrahedra, marching squares, and the engraved surface.
import { evalBasis, type Atom, type Shell } from "../engine/integrals.ts";
import type { Mat } from "../engine/linalg.ts";
import { INK, MADDER, type Ink, type Vec3, type View } from "./ink.ts";

export type Field = (x: number, y: number, z: number) => number;

export function orbitalField(basis: readonly Shell[], C: Mat, k: number): Field {
  const phi = new Float64Array(C.r);
  return (x, y, z) => {
    evalBasis(basis, x, y, z, phi);
    let v = 0;
    for (let i = 0; i < C.r; i++) v += phi[i] * C.a[i * C.c + k];
    return v;
  };
}
export function densityField(basis: readonly Shell[], Da: Mat, Db: Mat): Field {
  const n = Da.r;
  const phi = new Float64Array(n);
  return (x, y, z) => {
    evalBasis(basis, x, y, z, phi);
    let v = 0;
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j < n; j++) s += (Da.a[i * n + j] + Db.a[i * n + j]) * phi[j];
      v += s * phi[i];
    }
    return v;
  };
}

export interface Box {
  lo: Vec3;
  step: number;
  n: [number, number, number];
}
export function boxAround(atoms: readonly Atom[], margin: number, points: number): Box {
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (const a of atoms)
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], a.x[k] - margin);
      hi[k] = Math.max(hi[k], a.x[k] + margin);
    }
  const vol = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
  const step = Math.cbrt(vol / points);
  return { lo: [lo[0], lo[1], lo[2]], step, n: [0, 1, 2].map((k) => Math.ceil((hi[k] - lo[k]) / step) + 1) as [number, number, number] };
}
export function sample(box: Box, f: Field): Float32Array {
  const [nx, ny, nz] = box.n;
  const v = new Float32Array(nx * ny * nz);
  let q = 0;
  for (let i = 0; i < nx; i++)
    for (let j = 0; j < ny; j++)
      for (let k = 0; k < nz; k++) v[q++] = f(box.lo[0] + i * box.step, box.lo[1] + j * box.step, box.lo[2] + k * box.step);
  return v;
}

export interface Triangle {
  p: [Vec3, Vec3, Vec3];
  n: Vec3; // outward unit normal
  sign: 1 | -1;
}

// Six tetrahedra around the main diagonal of a cube; corners are numbered by their bits.
const TETS = [
  [0, 1, 3, 7],
  [0, 3, 2, 7],
  [0, 2, 6, 7],
  [0, 6, 4, 7],
  [0, 4, 5, 7],
  [0, 5, 1, 7],
] as const;

/** Triangles of the surface value = level (and -level for signed fields). */
export function isosurface(box: Box, v: Float32Array, level: number, signed: boolean): Triangle[] {
  const [nx, ny, nz] = box.n;
  const out: Triangle[] = [];
  const at = (i: number, j: number, k: number): number => v[(i * ny + j) * nz + k];
  for (let i = 0; i + 1 < nx; i++)
    for (let j = 0; j + 1 < ny; j++)
      for (let k = 0; k + 1 < nz; k++) {
        let lo = Infinity;
        let hi = -Infinity;
        const c = [0, 1, 2, 3, 4, 5, 6, 7].map((b) => {
          const x = at(i + (b & 1), j + ((b >> 1) & 1), k + (b >> 2));
          lo = Math.min(lo, x);
          hi = Math.max(hi, x);
          return x;
        });
        for (const sign of signed ? ([1, -1] as const) : ([1] as const)) {
          if (sign === 1 ? hi < level : lo > -level) continue;
          if (sign === 1 ? lo > level : hi < -level) continue;
          for (const T of TETS) {
            const val = T.map((b) => sign * c[b] - level);
            const inside = [0, 1, 2, 3].filter((q) => val[q] > 0);
            if (inside.length === 0 || inside.length === 4) continue;
            const outside = [0, 1, 2, 3].filter((q) => val[q] <= 0);
            const pos = (q: number): Vec3 => {
              const b = T[q];
              return [box.lo[0] + (i + (b & 1)) * box.step, box.lo[1] + (j + ((b >> 1) & 1)) * box.step, box.lo[2] + (k + (b >> 2)) * box.step];
            };
            const cut = (a: number, b: number): Vec3 => {
              const t = val[a] / (val[a] - val[b]);
              const A = pos(a);
              const B = pos(b);
              return [A[0] + t * (B[0] - A[0]), A[1] + t * (B[1] - A[1]), A[2] + t * (B[2] - A[2])];
            };
            const inner = pos(inside[0]);
            const emit = (a: Vec3, b: Vec3, d: Vec3): void => {
              const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
              const w = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
              let n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
              const len = Math.hypot(n[0], n[1], n[2]);
              if (len < 1e-12) return;
              const s = (inner[0] - a[0]) * n[0] + (inner[1] - a[1]) * n[1] + (inner[2] - a[2]) * n[2] > 0 ? -1 / len : 1 / len;
              n = [n[0] * s, n[1] * s, n[2] * s];
              out.push({ p: [a, b, d], n: [n[0], n[1], n[2]], sign });
            };
            if (inside.length === 1) emit(cut(inside[0], outside[0]), cut(inside[0], outside[1]), cut(inside[0], outside[2]));
            else if (inside.length === 3) emit(cut(inside[0], outside[0]), cut(inside[1], outside[0]), cut(inside[2], outside[0]));
            else {
              const a = cut(inside[0], outside[0]);
              const b = cut(inside[0], outside[1]);
              const d = cut(inside[1], outside[1]);
              const e = cut(inside[1], outside[0]);
              emit(a, b, d);
              emit(a, d, e);
            }
          }
        }
      }
  return out;
}

const TINT = { 1: [221, 221, 212], [-1]: [236, 214, 196] } as const;

export interface Solid {
  z: number;
  draw: () => void;
}

/** Painter-ordered pieces of a surface: a pale wash with engraved lines that thicken in shadow. */
export function engrave(c: Ink, view: View, tris: readonly Triangle[], spacing = 0.17): Solid[] {
  const out: Solid[] = [];
  const g: Vec3 = [0.36, 0.87, 0.34]; // engraving planes
  for (const t of tris) {
    const facing = t.n[0] * view.toward[0] + t.n[1] * view.toward[1] + t.n[2] * view.toward[2];
    if (facing <= 0.02) continue;
    const q = t.p.map((p) => view.project(p));
    const lam = Math.max(0, t.n[0] * view.light[0] + t.n[1] * view.light[1] + t.n[2] * view.light[2]);
    const shade = 0.8 + 0.2 * lam;
    const tint = TINT[t.sign];
    const fill = `rgb(${Math.round(tint[0] * shade)},${Math.round(tint[1] * shade)},${Math.round(tint[2] * shade)})`;
    const ink = t.sign === 1 ? INK : MADDER;
    const width = 0.35 + 1.5 * (1 - lam) ** 1.6;
    const s = t.p.map((p) => (p[0] * g[0] + p[1] * g[1] + p[2] * g[2]) / spacing);
    const segs: [number, number, number, number][] = [];
    const lo = Math.min(...s);
    const hi = Math.max(...s);
    for (let k = Math.ceil(lo); k <= hi; k++) {
      const pts: [number, number][] = [];
      for (let e = 0; e < 3; e++) {
        const a = s[e];
        const b = s[(e + 1) % 3];
        if (a <= k === b <= k) continue;
        const r = (k - a) / (b - a);
        const A = q[e];
        const B = q[(e + 1) % 3];
        pts.push([A[0] + r * (B[0] - A[0]), A[1] + r * (B[1] - A[1])]);
      }
      if (pts.length === 2) segs.push([pts[0][0], pts[0][1], pts[1][0], pts[1][1]]);
    }
    out.push({
      z: (q[0][2] + q[1][2] + q[2][2]) / 3,
      draw: () => {
        c.beginPath();
        c.moveTo(q[0][0], q[0][1]);
        c.lineTo(q[1][0], q[1][1]);
        c.lineTo(q[2][0], q[2][1]);
        c.closePath();
        c.fillStyle = fill;
        c.fill();
        c.strokeStyle = fill;
        c.lineWidth = 0.7;
        c.stroke();
        if (facing < 0.2) {
          // Silhouette.
          c.strokeStyle = ink;
          c.lineWidth = 0.9;
          c.stroke();
        }
        if (segs.length) {
          c.beginPath();
          for (const g4 of segs) {
            c.moveTo(g4[0], g4[1]);
            c.lineTo(g4[2], g4[3]);
          }
          c.strokeStyle = ink;
          c.lineWidth = width;
          c.stroke();
        }
      },
    });
  }
  return out;
}

export interface Plane {
  o: Vec3;
  u: Vec3;
  v: Vec3;
  ext: number;
}
/** The plane that holds the molecule best; for linear molecules any plane that contains the axis. */
export function molecularPlane(atoms: readonly Atom[]): Plane {
  const n = atoms.length;
  const o = [0, 1, 2].map((k) => atoms.reduce((s, a) => s + a.x[k], 0) / n) as [number, number, number];
  let u: Vec3 = [0, 1, 0];
  let best = 0;
  for (const a of atoms)
    for (const b of atoms) {
      const d: Vec3 = [a.x[0] - b.x[0], a.x[1] - b.x[1], a.x[2] - b.x[2]];
      const l = Math.hypot(...d);
      if (l > best + 1e-9) {
        best = l;
        u = [d[0] / l, d[1] / l, d[2] / l];
      }
    }
  let v: Vec3 = Math.abs(u[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  let off = 0.2;
  for (const a of atoms) {
    const d: Vec3 = [a.x[0] - o[0], a.x[1] - o[1], a.x[2] - o[2]];
    const t = d[0] * u[0] + d[1] * u[1] + d[2] * u[2];
    const w: Vec3 = [d[0] - t * u[0], d[1] - t * u[1], d[2] - t * u[2]];
    const l = Math.hypot(...w);
    if (l > off) {
      off = l;
      v = w;
    }
  }
  const t = v[0] * u[0] + v[1] * u[1] + v[2] * u[2];
  const w: Vec3 = [v[0] - t * u[0], v[1] - t * u[1], v[2] - t * u[2]];
  const l = Math.hypot(...w);
  let ext = 0;
  for (const a of atoms) ext = Math.max(ext, Math.hypot(a.x[0] - o[0], a.x[1] - o[1], a.x[2] - o[2]));
  return { o, u, v: [w[0] / l, w[1] / l, w[2] / l], ext: ext + 3.2 };
}
/** The same plane turned a quarter about its long axis. */
export function turned(p: Plane): Plane {
  const n: Vec3 = [p.u[1] * p.v[2] - p.u[2] * p.v[1], p.u[2] * p.v[0] - p.u[0] * p.v[2], p.u[0] * p.v[1] - p.u[1] * p.v[0]];
  return { ...p, v: n };
}

export interface Contours {
  plane: Plane;
  n: number;
  f: Float64Array;
  max: number;
}
export function samplePlane(plane: Plane, field: Field, n = 72): Contours {
  const f = new Float64Array(n * n);
  let max = 0;
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const x = plane.ext * ((2 * j) / (n - 1) - 1);
      const y = plane.ext * (1 - (2 * i) / (n - 1));
      const v = field(plane.o[0] + x * plane.u[0] + y * plane.v[0], plane.o[1] + x * plane.u[1] + y * plane.v[1], plane.o[2] + x * plane.u[2] + y * plane.v[2]);
      f[i * n + j] = v;
      max = Math.max(max, Math.abs(v));
    }
  return { plane, n, f, max };
}
/** Contour segments in unit coordinates of the sampled square. */
export function contourSegments(c: Contours, level: number): [number, number, number, number][] {
  const out: [number, number, number, number][] = [];
  const n = c.n;
  const X = [0, 1, 1, 0];
  const Y = [0, 0, 1, 1];
  for (let i = 0; i + 1 < n; i++)
    for (let j = 0; j + 1 < n; j++) {
      const q = [c.f[i * n + j], c.f[i * n + j + 1], c.f[(i + 1) * n + j + 1], c.f[(i + 1) * n + j]];
      const p: [number, number][] = [];
      for (let e = 0; e < 4; e++) {
        const g = (e + 1) % 4;
        if (q[e] < level === q[g] < level) continue;
        const t = (level - q[e]) / (q[g] - q[e]);
        p.push([(j + X[e] + t * (X[g] - X[e])) / (n - 1), (i + Y[e] + t * (Y[g] - Y[e])) / (n - 1)]);
      }
      for (let k = 0; k + 1 < p.length; k += 2) out.push([p[k][0], p[k][1], p[k + 1][0], p[k + 1][1]]);
    }
  return out;
}
