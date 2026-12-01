// Small dense linear algebra on row-major Float64Array matrices.
export interface Mat {
  readonly r: number;
  readonly c: number;
  readonly a: Float64Array;
}

export function mat(r: number, c: number): Mat {
  return { r, c, a: new Float64Array(r * c) };
}
export function copy(m: Mat): Mat {
  return { r: m.r, c: m.c, a: m.a.slice() };
}
export function mul(x: Mat, y: Mat): Mat {
  const o = mat(x.r, y.c);
  for (let i = 0; i < x.r; i++)
    for (let k = 0; k < x.c; k++) {
      const v = x.a[i * x.c + k];
      if (v === 0) continue;
      for (let j = 0; j < y.c; j++) o.a[i * y.c + j] += v * y.a[k * y.c + j];
    }
  return o;
}
export function transpose(m: Mat): Mat {
  const o = mat(m.c, m.r);
  for (let i = 0; i < m.r; i++) for (let j = 0; j < m.c; j++) o.a[j * m.r + i] = m.a[i * m.c + j];
  return o;
}
export function combine(x: Mat, f: number, y: Mat): Mat {
  const o = copy(x);
  for (let i = 0; i < o.a.length; i++) o.a[i] += f * y.a[i];
  return o;
}
export function trace(x: Mat, y: Mat): number {
  let s = 0;
  for (let i = 0; i < x.a.length; i++) s += x.a[i] * y.a[i];
  return s;
}
export function maxAbs(x: Mat): number {
  let s = 0;
  for (const v of x.a) s = Math.max(s, Math.abs(v));
  return s;
}

/** Symmetric eigenproblem by cyclic Jacobi rotations; eigenvalues ascend, vectors are columns. */
export function eigh(m: Mat): { w: Float64Array; v: Mat } {
  const n = m.r;
  const a = m.a.slice();
  const v = mat(n, n);
  for (let i = 0; i < n; i++) v.a[i * n + i] = 1;
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    let dia = 0;
    for (let i = 0; i < n; i++) {
      dia += a[i * n + i] * a[i * n + i];
      for (let j = 0; j < i; j++) off += a[i * n + j] * a[i * n + j];
    }
    if (off <= 1e-30 * (dia + off) || off === 0) break;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q];
        if (apq === 0) continue;
        const th = (a[q * n + q] - a[p * n + p]) / (2 * apq);
        const t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const x = a[k * n + p];
          const y = a[k * n + q];
          a[k * n + p] = c * x - s * y;
          a[k * n + q] = s * x + c * y;
        }
        for (let k = 0; k < n; k++) {
          const x = a[p * n + k];
          const y = a[q * n + k];
          a[p * n + k] = c * x - s * y;
          a[q * n + k] = s * x + c * y;
        }
        for (let k = 0; k < n; k++) {
          const x = v.a[k * n + p];
          const y = v.a[k * n + q];
          v.a[k * n + p] = c * x - s * y;
          v.a[k * n + q] = s * x + c * y;
        }
      }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((x, y) => a[x * n + x] - a[y * n + y]);
  const w = new Float64Array(n);
  const out = mat(n, n);
  order.forEach((s, j) => {
    w[j] = a[s * n + s];
    let big = 0;
    for (let k = 1; k < n; k++) if (Math.abs(v.a[k * n + s]) > Math.abs(v.a[big * n + s]) + 1e-9) big = k;
    const sg = v.a[big * n + s] < 0 ? -1 : 1;
    for (let k = 0; k < n; k++) out.a[k * n + j] = sg * v.a[k * n + s];
  });
  return { w, v: out };
}

/** S^(-1/2), throwing when the basis is numerically dependent. */
export function invSqrt(S: Mat): Mat {
  const e = eigh(S);
  const n = S.r;
  const L = copy(e.v);
  for (let j = 0; j < n; j++) {
    if (e.w[j] < 1e-7) throw new Error("basis functions are linearly dependent; move the atoms apart");
    for (let i = 0; i < n; i++) L.a[i * n + j] /= Math.sqrt(e.w[j]);
  }
  return mul(L, transpose(e.v));
}

/** Gaussian elimination with partial pivoting; returns null for a singular system. */
export function solve(A: Mat, b: Float64Array): Float64Array | null {
  const n = A.r;
  const a = A.a.slice();
  const x = b.slice();
  for (let k = 0; k < n; k++) {
    let p = k;
    for (let i = k + 1; i < n; i++) if (Math.abs(a[i * n + k]) > Math.abs(a[p * n + k])) p = i;
    if (Math.abs(a[p * n + k]) < 1e-300) return null;
    if (p !== k) {
      for (let j = 0; j < n; j++) [a[k * n + j], a[p * n + j]] = [a[p * n + j], a[k * n + j]];
      [x[k], x[p]] = [x[p], x[k]];
    }
    for (let i = k + 1; i < n; i++) {
      const f = a[i * n + k] / a[k * n + k];
      if (f === 0) continue;
      for (let j = k; j < n; j++) a[i * n + j] -= f * a[k * n + j];
      x[i] -= f * x[k];
    }
  }
  for (let k = n - 1; k >= 0; k--) {
    for (let i = k + 1; i < n; i++) x[k] -= a[k * n + i] * x[i];
    x[k] /= a[k * n + k];
  }
  return x;
}
