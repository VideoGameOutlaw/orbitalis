// Gaussian integrals over s and p shells by the McMurchie-Davidson scheme, with first derivatives.
import { mat, type Mat } from "./linalg.ts";
import { STO3G } from "./sto3g.ts";

export type Vec = readonly [number, number, number];
export interface Atom {
  Z: number;
  x: [number, number, number]; // bohr
}
export const BOHR = 0.529177210903;
export const SYMBOLS = ["", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne"] as const;
export const MASSES = [0, 1.00782503223, 4.00260325413, 7.0160034366, 9.012183065, 11.00930536, 12, 14.00307400443, 15.99491461957, 18.99840316273, 19.9924401762] as const;

export interface Shell {
  l: 0 | 1;
  exp: number[];
  coef: number[];
  atom: number;
  x: Vec;
  off: number;
  nf: number;
}

export function buildBasis(atoms: readonly Atom[]): Shell[] {
  const out: Shell[] = [];
  let off = 0;
  atoms.forEach((a, i) => {
    const raw = STO3G[SYMBOLS[a.Z] ?? ""];
    if (!raw || a.Z < 1) throw new Error("unsupported element");
    for (const s of raw) {
      const coef = s.coef.map((c, k) => c * Math.pow((2 * s.exp[k]) / Math.PI, 0.75) * (s.l === 1 ? 2 * Math.sqrt(s.exp[k]) : 1));
      let ov = 0;
      for (let p = 0; p < coef.length; p++)
        for (let q = 0; q < coef.length; q++) {
          const e = s.exp[p] + s.exp[q];
          ov += coef[p] * coef[q] * Math.pow(Math.PI / e, 1.5) * (s.l === 1 ? 1 / (2 * e) : 1);
        }
      const nf = 2 * s.l + 1;
      out.push({ l: s.l, exp: [...s.exp], coef: coef.map((c) => c / Math.sqrt(ov)), atom: i, x: [a.x[0], a.x[1], a.x[2]], off, nf });
      off += nf;
    }
  });
  return out;
}
export function basisSize(b: readonly Shell[]): number {
  return b.reduce((n, s) => n + s.nf, 0);
}

// --- Boys function -------------------------------------------------------------------------
const TMAX = 36;
const STEP = 0.1;
const COLS = 16;
const TABLE = (() => {
  const rows = Math.round(TMAX / STEP) + 2;
  const t = new Float64Array(rows * COLS);
  for (let i = 0; i < rows; i++) {
    const T = i * STEP;
    let m = COLS - 1;
    let term = 1 / (2 * m + 1);
    let s = term;
    for (let k = 1; k < 300 && term > 1e-18 * s; k++) {
      term *= (2 * T) / (2 * m + 2 * k + 1);
      s += term;
    }
    const e = Math.exp(-T);
    t[i * COLS + m] = e * s;
    for (; m > 0; m--) t[i * COLS + m - 1] = (2 * T * t[i * COLS + m] + e) / (2 * m - 1);
  }
  return t;
})();

export function boys(mmax: number, T: number, F: Float64Array): void {
  const e = Math.exp(-T);
  if (T >= TMAX) {
    // erfc(sqrt T) is below 1e-16 here.
    F[0] = 0.5 * Math.sqrt(Math.PI / T);
    for (let m = 0; m < mmax; m++) F[m + 1] = ((2 * m + 1) * F[m] - e) / (2 * T);
    return;
  }
  const i = Math.round(T / STEP);
  const d = i * STEP - T;
  const o = i * COLS + mmax;
  let s = TABLE[o + 7];
  for (let k = 7; k > 0; k--) s = TABLE[o + k - 1] + (s * d) / k;
  F[mmax] = s;
  for (let m = mmax; m > 0; m--) F[m - 1] = (2 * T * F[m] + e) / (2 * m - 1);
}

// --- Hermite tables ------------------------------------------------------------------------
const HL = 6; // (pp|pp) with one derivative on each side never exceeds this order
const TUV: [number, number, number][] = [];
const IDX = new Map<number, number>();
const key = (t: number, u: number, v: number): number => (t * 16 + u) * 16 + v;
for (let L = 0; L <= HL; L++)
  for (let t = L; t >= 0; t--)
    for (let u = L - t; u >= 0; u--) {
      IDX.set(key(t, u, L - t - u), TUV.length);
      TUV.push([t, u, L - t - u]);
    }
const DIR = new Int32Array(TUV.length);
const P1 = new Int32Array(TUV.length);
const P2 = new Int32Array(TUV.length);
const KK = new Int32Array(TUV.length);
TUV.forEach((h, i) => {
  if (i === 0) return;
  const d = h[0] > 0 ? 0 : h[1] > 0 ? 1 : 2;
  const b: [number, number, number] = [h[0], h[1], h[2]];
  b[d]--;
  DIR[i] = d;
  P1[i] = IDX.get(key(...b))!;
  KK[i] = b[d];
  if (b[d] > 0) {
    b[d]--;
    P2[i] = IDX.get(key(...b))!;
  }
});
export const nherm = (L: number): number => ((L + 1) * (L + 2) * (L + 3)) / 6;
const SUMS = new Map<number, Int32Array>();
function sumTable(L1: number, L2: number): Int32Array {
  const k = L1 * 16 + L2;
  let t = SUMS.get(k);
  if (!t) {
    const a = nherm(L1);
    const b = nherm(L2);
    t = new Int32Array(a * b);
    for (let i = 0; i < a; i++)
      for (let j = 0; j < b; j++) t[i * b + j] = IDX.get(key(TUV[i][0] + TUV[j][0], TUV[i][1] + TUV[j][1], TUV[i][2] + TUV[j][2]))!;
    SUMS.set(k, t);
  }
  return t;
}

const FB = new Float64Array(16);
let bufA = new Float64Array(nherm(HL));
let bufB = new Float64Array(nherm(HL));
const FS = new Float64Array(16);
function coulombTensor(L: number, al: number, x: number, y: number, z: number, scale: number): Float64Array {
  boys(L, al * (x * x + y * y + z * z), FB);
  let f = scale;
  for (let n = 0; n <= L; n++) {
    FS[n] = f * FB[n];
    f *= -2 * al;
  }
  let prev = bufA;
  let cur = bufB;
  prev[0] = FS[L];
  for (let n = L - 1; n >= 0; n--) {
    const nh = nherm(L - n);
    cur[0] = FS[n];
    for (let h = 1; h < nh; h++) {
      const c = DIR[h] === 0 ? x : DIR[h] === 1 ? y : z;
      cur[h] = c * prev[P1[h]] + KK[h] * prev[P2[h]];
    }
    const t = prev;
    prev = cur;
    cur = t;
  }
  bufA = cur;
  bufB = prev;
  return prev;
}

// --- shell pairs ---------------------------------------------------------------------------
interface Prim {
  p: number;
  P: [number, number, number];
  E: Float64Array;
  Es: Float64Array;
}
export interface Pair {
  na: number;
  nb: number;
  blocks: number;
  L: number;
  prim: Prim[];
}
/** Derivative orders: da/db per direction. */
interface Der {
  a: [number, number, number];
  b: [number, number, number];
}
const NONE: Der[] = [{ a: [0, 0, 0], b: [0, 0, 0] }];
const unit = (k: number, n = 1): [number, number, number] => [k === 0 ? n : 0, k === 1 ? n : 0, k === 2 ? n : 0];
export const FIRST: Der[] = [0, 1, 2, 3, 4, 5].map((k) => (k < 3 ? { a: unit(k), b: [0, 0, 0] } : { a: [0, 0, 0], b: unit(k - 3) }));
const LAPLACE: Der[] = [0, 1, 2].map((k) => ({ a: [0, 0, 0], b: unit(k, 2) }));

/** Hermite coefficients E_t for (x-A)^i (x-B)^j, i and j small. */
function e1(imax: number, jmax: number, a: number, b: number, AB: number): number[][][] {
  const p = a + b;
  const h = 0.5 / p;
  const PA = (-b / p) * AB;
  const PB = (a / p) * AB;
  const e: number[][][] = [];
  for (let i = 0; i <= imax; i++) {
    e.push([]);
    for (let j = 0; j <= jmax; j++) e[i].push(new Array<number>(imax + jmax + 2).fill(0));
  }
  e[0][0][0] = Math.exp(((-a * b) / p) * AB * AB);
  for (let i = 0; i <= imax; i++) {
    if (i > 0) for (let t = 0; t <= i; t++) e[i][0][t] = (t ? h * e[i - 1][0][t - 1] : 0) + PA * e[i - 1][0][t] + (t + 1) * e[i - 1][0][t + 1];
    for (let j = 1; j <= jmax; j++)
      for (let t = 0; t <= i + j; t++) e[i][j][t] = (t ? h * e[i][j - 1][t - 1] : 0) + PB * e[i][j - 1][t] + (t + 1) * e[i][j - 1][t + 1];
  }
  return e;
}

export function makePair(A: Shell, B: Shell, ders: readonly Der[] = NONE): Pair {
  let extra = 0;
  for (const d of ders) extra = Math.max(extra, d.a[0] + d.a[1] + d.a[2] + d.b[0] + d.b[1] + d.b[2]);
  const L = A.l + B.l + extra;
  const nh = nherm(L);
  const out: Pair = { na: A.nf, nb: B.nf, blocks: ders.length, L, prim: [] };
  const nf = ders.length * A.nf * B.nf;
  for (let ia = 0; ia < A.exp.length; ia++)
    for (let ib = 0; ib < B.exp.length; ib++) {
      const a = A.exp[ia];
      const b = B.exp[ib];
      const c = A.coef[ia] * B.coef[ib];
      const p = a + b;
      let r2 = 0;
      for (let k = 0; k < 3; k++) r2 += (A.x[k] - B.x[k]) ** 2;
      if (Math.exp(((-a * b) / p) * r2) * Math.abs(c) < 1e-18) continue;
      const tab = [0, 1, 2].map((k) => e1(A.l + extra, B.l + extra, a, b, A.x[k] - B.x[k]));
      // Value of the differentiated one-dimensional expansion, by the raise/lower rule.
      const get = (k: number, i: number, j: number, t: number, da: number, db: number): number => {
        if (i < 0 || j < 0) return 0;
        if (da > 0) return 2 * a * get(k, i + 1, j, t, da - 1, db) - (i ? i * get(k, i - 1, j, t, da - 1, db) : 0);
        if (db > 0) return 2 * b * get(k, i, j + 1, t, da, db - 1) - (j ? j * get(k, i, j - 1, t, da, db - 1) : 0);
        return tab[k][i][j][t] ?? 0;
      };
      const E = new Float64Array(nf * nh);
      let f = 0;
      for (const d of ders)
        for (let x = 0; x < A.nf; x++)
          for (let y = 0; y < B.nf; y++, f++) {
            const i = A.l ? unit(x) : [0, 0, 0];
            const j = B.l ? unit(y) : [0, 0, 0];
            const line = [0, 1, 2].map((k) => {
              const m = i[k] + j[k] + d.a[k] + d.b[k];
              return Array.from({ length: m + 1 }, (_, t) => get(k, i[k], j[k], t, d.a[k], d.b[k]));
            });
            for (let t = 0; t < line[0].length; t++)
              for (let u = 0; u < line[1].length; u++)
                for (let v = 0; v < line[2].length; v++) E[f * nh + IDX.get(key(t, u, v))!] = c * line[0][t] * line[1][u] * line[2][v];
          }
      const Es = E.slice();
      for (let q = 0; q < Es.length; q++) {
        const h = TUV[q % nh];
        if ((h[0] + h[1] + h[2]) % 2) Es[q] = -Es[q];
      }
      out.prim.push({ p, P: [(a * A.x[0] + b * B.x[0]) / p, (a * A.x[1] + b * B.x[1]) / p, (a * A.x[2] + b * B.x[2]) / p], E, Es });
    }
  return out;
}

export function overlapOf(p: Pair): Float64Array {
  const nf = p.blocks * p.na * p.nb;
  const nh = nherm(p.L);
  const out = new Float64Array(nf);
  for (const q of p.prim) {
    const s = Math.pow(Math.PI / q.p, 1.5);
    for (let f = 0; f < nf; f++) out[f] += s * q.E[f * nh];
  }
  return out;
}
export function dipoleOf(p: Pair, k: number): Float64Array {
  const nf = p.blocks * p.na * p.nb;
  const nh = nherm(p.L);
  const out = new Float64Array(nf);
  const h = p.L > 0 ? IDX.get(key(...unit(k)))! : -1;
  for (const q of p.prim) {
    const s = Math.pow(Math.PI / q.p, 1.5);
    for (let f = 0; f < nf; f++) out[f] += s * (q.P[k] * q.E[f * nh] + (h >= 0 ? q.E[f * nh + h] : 0));
  }
  return out;
}
/** Potential of a unit charge at C; d selects a derivative with respect to C (or -1). */
export function coulombOf(p: Pair, C: Vec, d = -1): Float64Array {
  const nf = p.blocks * p.na * p.nb;
  const nh = nherm(p.L);
  const out = new Float64Array(nf);
  const ex = d >= 0 ? 1 : 0;
  for (const q of p.prim) {
    const R = coulombTensor(p.L + ex, q.p, q.P[0] - C[0], q.P[1] - C[1], q.P[2] - C[2], ((2 * Math.PI) / q.p) * (ex ? -1 : 1));
    for (let h = 0; h < nh; h++) {
      const t = TUV[h];
      const r = ex ? R[IDX.get(key(t[0] + (d === 0 ? 1 : 0), t[1] + (d === 1 ? 1 : 0), t[2] + (d === 2 ? 1 : 0)))!] : R[h];
      for (let f = 0; f < nf; f++) out[f] += r * q.E[f * nh + h];
    }
  }
  return out;
}
export function eriOf(bra: Pair, ket: Pair): Float64Array {
  const nb = bra.blocks * bra.na * bra.nb;
  const nk = ket.blocks * ket.na * ket.nb;
  const hb = nherm(bra.L);
  const hk = nherm(ket.L);
  const out = new Float64Array(nb * nk);
  const sum = sumTable(bra.L, ket.L);
  const X = new Float64Array(hb * nk);
  const pre = 2 * Math.pow(Math.PI, 2.5);
  for (const p of bra.prim) {
    X.fill(0);
    for (const q of ket.prim) {
      const R = coulombTensor(bra.L + ket.L, (p.p * q.p) / (p.p + q.p), p.P[0] - q.P[0], p.P[1] - q.P[1], p.P[2] - q.P[2], pre / (p.p * q.p * Math.sqrt(p.p + q.p)));
      for (let i = 0; i < hb; i++)
        for (let k = 0; k < nk; k++) {
          let v = 0;
          for (let j = 0; j < hk; j++) v += R[sum[i * hk + j]] * q.Es[k * hk + j];
          X[i * nk + k] += v;
        }
    }
    for (let f = 0; f < nb; f++)
      for (let i = 0; i < hb; i++) {
        const e = p.E[f * hb + i];
        if (e === 0) continue;
        for (let k = 0; k < nk; k++) out[f * nk + k] += e * X[i * nk + k];
      }
  }
  return out;
}

export interface Ints {
  n: number;
  S: Mat;
  T: Mat;
  H: Mat;
  g: Float64Array; // packed
  Enuc: number;
}
export const tri = (i: number, j: number): number => (i >= j ? (i * (i + 1)) / 2 + j : (j * (j + 1)) / 2 + i);

export function nuclearRepulsion(atoms: readonly Atom[]): number {
  let e = 0;
  for (let i = 0; i < atoms.length; i++)
    for (let j = 0; j < i; j++) {
      const d = Math.hypot(atoms[i].x[0] - atoms[j].x[0], atoms[i].x[1] - atoms[j].x[1], atoms[i].x[2] - atoms[j].x[2]);
      if (d < 0.1) throw new Error("two atoms are on top of each other");
      e += (atoms[i].Z * atoms[j].Z) / d;
    }
  return e;
}

/** Kinetic-energy block (times any derivative) from the Laplacian acting on the second function. */
function kineticOf(A: Shell, B: Shell, der: Der): Float64Array {
  const p = makePair(A, B, LAPLACE.map((l) => ({ a: der.a, b: [der.b[0] + l.b[0], der.b[1] + l.b[1], der.b[2] + l.b[2]] as [number, number, number] })));
  const s = overlapOf(p);
  const n = A.nf * B.nf;
  const out = new Float64Array(n);
  for (let k = 0; k < 3; k++) for (let i = 0; i < n; i++) out[i] -= 0.5 * s[k * n + i];
  return out;
}

export function integrals(atoms: readonly Atom[], basis: readonly Shell[]): Ints {
  const n = basisSize(basis);
  const S = mat(n, n);
  const T = mat(n, n);
  const H = mat(n, n);
  const pairs: Pair[] = [];
  for (let i = 0; i < basis.length; i++)
    for (let j = 0; j <= i; j++) {
      const A = basis[i];
      const B = basis[j];
      const p = makePair(A, B);
      pairs.push(p);
      const s = overlapOf(p);
      const t = kineticOf(A, B, NONE[0]);
      const v = new Float64Array(s.length);
      for (const at of atoms) {
        const c = coulombOf(p, at.x);
        for (let k = 0; k < v.length; k++) v[k] -= at.Z * c[k];
      }
      for (let x = 0; x < A.nf; x++)
        for (let y = 0; y < B.nf; y++) {
          const k = x * B.nf + y;
          const r = A.off + x;
          const c = B.off + y;
          S.a[r * n + c] = S.a[c * n + r] = s[k];
          T.a[r * n + c] = T.a[c * n + r] = t[k];
          H.a[r * n + c] = H.a[c * n + r] = t[k] + v[k];
        }
    }
  const np = tri(n - 1, n - 1) + 1;
  const g = new Float64Array((np * (np + 1)) / 2);
  for (let i = 0; i < basis.length; i++)
    for (let j = 0; j <= i; j++)
      for (let k = 0; k <= i; k++)
        for (let l = 0; l <= (k === i ? j : k); l++) {
          const A = basis[i];
          const B = basis[j];
          const C = basis[k];
          const D = basis[l];
          const b = eriOf(pairs[tri(i, j)], pairs[tri(k, l)]);
          let q = 0;
          for (let x = A.off; x < A.off + A.nf; x++)
            for (let y = B.off; y < B.off + B.nf; y++)
              for (let z = C.off; z < C.off + C.nf; z++) for (let w = D.off; w < D.off + D.nf; w++) g[tri(tri(x, y), tri(z, w))] = b[q++];
        }
  return { n, S, T, H, g, Enuc: nuclearRepulsion(atoms) };
}

/** Analytic gradient of a (possibly unrestricted) Hartree-Fock energy. W is the energy-weighted density. */
export function hfGradient(atoms: readonly Atom[], basis: readonly Shell[], Da: Mat, Db: Mat, W: Mat): Float64Array {
  const n = Da.r;
  const g = new Float64Array(3 * atoms.length);
  const D = (i: number, j: number): number => Da.a[i * n + j] + Db.a[i * n + j];
  atoms.forEach((A, a) =>
    atoms.forEach((B, b) => {
      if (a === b) return;
      const r = [A.x[0] - B.x[0], A.x[1] - B.x[1], A.x[2] - B.x[2]];
      const d = Math.hypot(r[0], r[1], r[2]);
      for (let k = 0; k < 3; k++) g[3 * a + k] -= (A.Z * B.Z * r[k]) / d ** 3;
    }),
  );
  const p0: Pair[] = [];
  const p1: Pair[] = [];
  for (let i = 0; i < basis.length; i++)
    for (let j = 0; j <= i; j++) {
      const A = basis[i];
      const B = basis[j];
      const f = i === j ? 1 : 2;
      const p = makePair(A, B);
      const q = makePair(A, B, FIRST);
      p0.push(p);
      p1.push(q);
      const nn = A.nf * B.nf;
      const s = overlapOf(q);
      const v = new Float64Array(6 * nn);
      FIRST.forEach((d, k) => v.set(kineticOf(A, B, d), k * nn));
      atoms.forEach((at, c) => {
        const u = coulombOf(q, at.x);
        for (let k = 0; k < v.length; k++) v[k] -= at.Z * u[k];
        for (let k = 0; k < 3; k++) {
          const e = coulombOf(p, at.x, k);
          for (let m = 0; m < nn; m++) g[3 * c + k] -= f * at.Z * e[m] * D(A.off + Math.floor(m / B.nf), B.off + (m % B.nf));
        }
      });
      for (let d = 0; d < 6; d++) {
        const at = d < 3 ? A.atom : B.atom;
        for (let m = 0; m < nn; m++) {
          const r = A.off + Math.floor(m / B.nf);
          const c = B.off + (m % B.nf);
          g[3 * at + (d % 3)] += f * (D(r, c) * v[d * nn + m] - W.a[r * n + c] * s[d * nn + m]);
        }
      }
    }
  let ij = 0;
  for (let i = 0; i < basis.length; i++)
    for (let j = 0; j <= i; j++, ij++) {
      let kl = 0;
      for (let k = 0; k < basis.length; k++)
        for (let l = 0; l <= k; l++, kl++) {
          // Every (bra derivative | ket) pair; the ket derivative is the same term with the roles exchanged.
          const A = basis[i];
          const B = basis[j];
          const C = basis[k];
          const E = basis[l];
          const f = (i !== j ? 2 : 1) * (k !== l ? 2 : 1);
          const I = eriOf(p1[ij], p0[kl]);
          let q = 0;
          for (let d = 0; d < 6; d++) {
            const at = 3 * (d < 3 ? A.atom : B.atom) + (d % 3);
            let s = 0;
            for (let x = A.off; x < A.off + A.nf; x++)
              for (let y = B.off; y < B.off + B.nf; y++)
                for (let z = C.off; z < C.off + C.nf; z++)
                  for (let w = E.off; w < E.off + E.nf; w++) {
                    let t = D(x, y) * D(z, w);
                    for (const M of [Da.a, Db.a]) t -= 0.5 * (M[x * n + z] * M[y * n + w] + M[x * n + w] * M[y * n + z]);
                    s += t * I[q++];
                  }
            g[at] += f * s;
          }
        }
    }
  return g;
}

/** Values of all basis functions at a point. */
export function evalBasis(basis: readonly Shell[], x: number, y: number, z: number, out: Float64Array): void {
  for (const s of basis) {
    const dx = x - s.x[0];
    const dy = y - s.x[1];
    const dz = z - s.x[2];
    const r2 = dx * dx + dy * dy + dz * dz;
    let R = 0;
    for (let k = 0; k < s.exp.length; k++) R += s.coef[k] * Math.exp(-s.exp[k] * r2);
    if (s.l === 0) out[s.off] = R;
    else {
      out[s.off] = dx * R;
      out[s.off + 1] = dy * R;
      out[s.off + 2] = dz * R;
    }
  }
}
