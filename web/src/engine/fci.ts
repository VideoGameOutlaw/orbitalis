// Full CI over determinants for small spaces: dense Slater-Condon assembly with a Davidson solver.
import { tri } from "./integrals.ts";
import { eigh, mat, mul, transpose } from "./linalg.ts";
import type { Scf } from "./scf.ts";

export const FCI_LIMIT = 1300;

function combos(n: number, k: number): number[] {
  const out: number[] = [];
  for (let s = 0; s < 1 << n; s++) {
    let c = 0;
    for (let t = s; t; t &= t - 1) c++;
    if (c === k) out.push(s);
  }
  return out;
}
function choose(n: number, k: number): number {
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return Math.round(r);
}
export function fciDimension(norb: number, na: number, nb: number): number {
  return choose(norb, na) * choose(norb, nb);
}

/** Phase of a+_p a_q on string s. */
function excite(s: number, p: number, q: number): [number, number] {
  if (!((s >> q) & 1)) return [0, 0];
  const t = s ^ (1 << q);
  if ((t >> p) & 1) return [0, 0];
  const bits = (v: number): number => {
    let c = 0;
    for (; v; v &= v - 1) c++;
    return c;
  };
  const sg = (bits(t & ((1 << q) - 1)) + bits(t & ((1 << p) - 1))) % 2 ? -1 : 1;
  return [t | (1 << p), sg];
}

export interface Fci {
  E: number;
  dim: number;
}

export function fci(r: Scf): Fci {
  const n = r.ints.n;
  const dim = fciDimension(n, r.na, r.nb);
  if (dim > FCI_LIMIT) throw new Error(`the FCI space has ${dim} determinants, too many for this page`);
  // Transform to the alpha orbitals; both spins share them, which is legitimate for FCI.
  const C = r.Ca;
  const h = mul(mul(transpose(C), r.ints.H), C).a;
  const g = new Float64Array(n * n * n * n);
  const at = (p: number, q: number, u: number, v: number): number => ((p * n + q) * n + u) * n + v;
  {
    let cur = new Float64Array(n ** 4);
    for (let p = 0; p < n; p++) for (let q = 0; q < n; q++) for (let u = 0; u < n; u++) for (let v = 0; v < n; v++) cur[at(p, q, u, v)] = r.ints.g[tri(tri(p, q), tri(u, v))];
    // Each pass transforms the leading index and moves it to the back.
    for (let pass = 0; pass < 4; pass++) {
      const nx = new Float64Array(n ** 4);
      const rest = n ** 3;
      for (let a = 0; a < n; a++)
        for (let m = 0; m < n; m++) {
          const c = C.a[m * n + a];
          if (c === 0) continue;
          for (let k = 0; k < rest; k++) nx[k * n + a] += c * cur[m * rest + k];
        }
      cur = nx;
    }
    g.set(cur);
  }
  const sa = combos(n, r.na);
  const sb = combos(n, r.nb);
  const list = (s: number): number[] => Array.from({ length: n }, (_, p) => p).filter((p) => (s >> p) & 1);
  const diff = (from: number, to: number): { h: number[]; p: number[]; sg: number } => {
    const H = list(from & ~to);
    const P = list(to & ~from);
    let sg = 1;
    let cur = from;
    H.forEach((q, k) => {
      const [t, f] = excite(cur, P[k], q);
      cur = t;
      sg *= f;
    });
    return { h: H, p: P, sg };
  };
  const da = sa.map((x) => sa.map((y) => (x === y ? null : diff(y, x))));
  const db = sb.map((x) => sb.map((y) => (x === y ? null : diff(y, x))));
  const M = mat(dim, dim);
  const oa = sa.map(list);
  const ob = sb.map(list);
  for (let i = 0; i < sa.length; i++)
    for (let j = 0; j < sa.length; j++) {
      const A = da[i][j];
      if (A && A.h.length > 2) continue;
      for (let k = 0; k < sb.length; k++)
        for (let l = 0; l < sb.length; l++) {
          const B = db[k][l];
          const na = A ? A.h.length : 0;
          const nb = B ? B.h.length : 0;
          if (na + nb > 2) continue;
          let v = 0;
          if (!A && !B) {
            for (const p of oa[j]) {
              v += h[p * n + p];
              for (const q of oa[j]) v += 0.5 * (g[at(p, p, q, q)] - g[at(p, q, q, p)]);
              for (const q of ob[l]) v += g[at(p, p, q, q)];
            }
            for (const p of ob[l]) {
              v += h[p * n + p];
              for (const q of ob[l]) v += 0.5 * (g[at(p, p, q, q)] - g[at(p, q, q, p)]);
            }
          } else if (na + nb === 1) {
            const X = (A ?? B)!;
            const p = X.p[0];
            const q = X.h[0];
            v = h[p * n + q];
            for (const m of A ? oa[j] : ob[l]) v += g[at(p, q, m, m)] - g[at(p, m, m, q)];
            for (const m of A ? ob[l] : oa[j]) v += g[at(p, q, m, m)];
            v *= X.sg;
          } else if (A && B) {
            v = A.sg * B.sg * g[at(A.p[0], A.h[0], B.p[0], B.h[0])];
          } else {
            const X = (A ?? B)!;
            v = X.sg * (g[at(X.p[0], X.h[0], X.p[1], X.h[1])] - g[at(X.p[0], X.h[1], X.p[1], X.h[0])]);
          }
          M.a[(i * sb.length + k) * dim + j * sb.length + l] = v;
        }
    }
  return { E: lowest(M.a, dim) + r.ints.Enuc, dim };
}

/** Lowest eigenvalue by Davidson iteration, started from the lowest few diagonal entries. */
function lowest(H: Float64Array, n: number): number {
  if (n <= 60) return eigh({ r: n, c: n, a: H }).w[0];
  const sigma = (x: Float64Array): Float64Array => {
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      const o = i * n;
      for (let j = 0; j < n; j++) s += H[o + j] * x[j];
      y[i] = s;
    }
    return y;
  };
  const dotp = (x: Float64Array, y: Float64Array): number => {
    let s = 0;
    for (let i = 0; i < n; i++) s += x[i] * y[i];
    return s;
  };
  const V: Float64Array[] = [];
  const S: Float64Array[] = [];
  const push = (v: Float64Array): boolean => {
    for (let pass = 0; pass < 2; pass++)
      for (const u of V) {
        const d = dotp(u, v);
        for (let i = 0; i < n; i++) v[i] -= d * u[i];
      }
    const s = Math.sqrt(dotp(v, v));
    if (s < 1e-9) return false;
    for (let i = 0; i < n; i++) v[i] /= s;
    V.push(v);
    S.push(sigma(v));
    return true;
  };
  // Guess: the lowest vector of the Hamiltonian over the 60 lowest determinants.
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => H[a * n + a] - H[b * n + b]).slice(0, 60);
  const sub = mat(60, 60);
  idx.forEach((a, i) => idx.forEach((b, j) => (sub.a[i * 60 + j] = H[a * n + b])));
  const e = eigh(sub);
  for (let k = 0; k < 3; k++) {
    const v = new Float64Array(n);
    idx.forEach((a, i) => (v[a] = e.v.a[i * 60 + k]));
    push(v);
  }
  let w = 0;
  for (let it = 0; it < 80; it++) {
    const m = V.length;
    const h = mat(m, m);
    for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) h.a[i * m + j] = dotp(V[i], S[j]);
    const q = eigh(h);
    w = q.w[0];
    const x = new Float64Array(n);
    const y = new Float64Array(n);
    for (let i = 0; i < m; i++)
      for (let k = 0; k < n; k++) {
        x[k] += q.v.a[i * m] * V[i][k];
        y[k] += q.v.a[i * m] * S[i][k];
      }
    const t = new Float64Array(n);
    let rn = 0;
    for (let k = 0; k < n; k++) {
      const res = y[k] - w * x[k];
      rn += res * res;
      let d = w - H[k * n + k];
      if (Math.abs(d) < 1e-4) d = -1e-4;
      t[k] = res / d;
    }
    if (Math.sqrt(rn) < 1e-7) break;
    if (m > 24) {
      V.length = S.length = 0;
      push(x);
    }
    if (!push(t)) break;
  }
  return w;
}
