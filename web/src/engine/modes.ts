// Geometry relaxation and harmonic normal modes from analytic gradients.
import { MASSES, type Atom } from "./integrals.ts";
import { combine, copy, eigh, mat, mul, transpose, type Mat } from "./linalg.ts";
import { runScf, scfGradient, type Molecule, type Scf } from "./scf.ts";

const AMU = 1822.888486209;
const CM = 219474.6313632;

export function displaced(m: Molecule, x: ArrayLike<number>): Molecule {
  return { ...m, atoms: m.atoms.map((a, i): Atom => ({ Z: a.Z, x: [x[3 * i], x[3 * i + 1], x[3 * i + 2]] })) };
}
export const coordinates = (m: Molecule): Float64Array => Float64Array.from(m.atoms.flatMap((a) => a.x));

/** Projector basis (columns) orthogonal to translations and rotations in mass-weighted coordinates. */
export function internalSpace(m: Molecule, weighted: boolean): Mat {
  const na = m.atoms.length;
  const n = 3 * na;
  const w: number[] = m.atoms.map((a) => (weighted ? MASSES[a.Z] : 1));
  const tot = w.reduce((s: number, v: number) => s + v, 0);
  const c = [0, 1, 2].map((k) => m.atoms.reduce((s, a, i) => s + w[i] * a.x[k], 0) / tot);
  const rigid: Float64Array[] = [];
  for (let k = 0; k < 6; k++) {
    const v = new Float64Array(n);
    m.atoms.forEach((a, i) => {
      const s = Math.sqrt(w[i]);
      const r = [a.x[0] - c[0], a.x[1] - c[1], a.x[2] - c[2]];
      if (k < 3) v[3 * i + k] = s;
      else {
        const u = (k - 3 + 1) % 3;
        const t = (k - 3 + 2) % 3;
        v[3 * i + t] = s * r[u];
        v[3 * i + u] = -s * r[t];
      }
    });
    const before = Math.sqrt(v.reduce((s, x) => s + x * x, 0));
    for (let pass = 0; pass < 2; pass++)
      for (const u of rigid) {
        let d = 0;
        for (let i = 0; i < n; i++) d += u[i] * v[i];
        for (let i = 0; i < n; i++) v[i] -= d * u[i];
      }
    const len = Math.sqrt(v.reduce((s, x) => s + x * x, 0));
    if (len < 1e-5 * Math.max(1, before)) continue;
    for (let i = 0; i < n; i++) v[i] /= len;
    rigid.push(v);
  }
  const P = mat(n, n);
  for (let i = 0; i < n; i++) P.a[i * n + i] = 1;
  for (const u of rigid) for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) P.a[i * n + j] -= u[i] * u[j];
  const e = eigh(P);
  const k = rigid.length;
  const Q = mat(n, n - k);
  for (let i = 0; i < n; i++) for (let j = 0; j < n - k; j++) Q.a[i * (n - k) + j] = e.v.a[i * n + j + k];
  return Q;
}

/** Quasi-Newton relaxation; yields the SCF result of each accepted geometry. */
export function* relax(m0: Molecule, opt: { unrestricted?: boolean } = {}, maxSteps = 60): Generator<{ scf: Scf; gmax: number }> {
  let m = m0;
  const n = 3 * m.atoms.length;
  let H = mat(n, n);
  for (let i = 0; i < n; i++) H.a[i * n + i] = 0.5;
  let scf = runScf(m, opt);
  let g = scfGradient(scf);
  let trust = 0.25;
  for (let it = 0; it < maxSteps; it++) {
    const gmax = g.reduce((s, v) => Math.max(s, Math.abs(v)), 0);
    yield { scf, gmax };
    if (gmax < 5e-5) return;
    const Q = internalSpace(m, false);
    const e = eigh(mul(mul(transpose(Q), H), Q));
    const U = mul(Q, e.v);
    const step = new Float64Array(n);
    let pred = 0;
    for (let k = 0; k < U.c; k++) {
      let gk = 0;
      for (let i = 0; i < n; i++) gk += U.a[i * U.c + k] * g[i];
      const s = -gk / Math.max(0.03, Math.abs(e.w[k]));
      pred += gk * s;
      for (let i = 0; i < n; i++) step[i] += s * U.a[i * U.c + k];
    }
    const len = Math.sqrt(step.reduce((s, v) => s + v * v, 0));
    const f = Math.min(1, trust / len);
    const x = coordinates(m);
    const y = Float64Array.from(x, (v, i) => v + f * step[i]);
    const m2 = displaced(m, y);
    let s2: Scf;
    try {
      s2 = runScf(m2, { ...opt, guess: { Ca: scf.Ca, Cb: scf.Cb } });
    } catch {
      trust *= 0.3;
      continue;
    }
    const g2 = scfGradient(s2);
    const d = mat(n, 1);
    const q = mat(n, 1);
    let ys = 0;
    for (let i = 0; i < n; i++) {
      d.a[i] = f * step[i];
      q.a[i] = g2[i] - g[i];
      ys += d.a[i] * q.a[i];
    }
    if (ys > 1e-10) {
      const Hd = mul(H, d);
      let dHd = 0;
      for (let i = 0; i < n; i++) dHd += d.a[i] * Hd.a[i];
      H = combine(combine(H, 1 / ys, mul(q, transpose(q))), -1 / dHd, mul(Hd, transpose(Hd)));
    }
    if (s2.E > scf.E + 1e-8) {
      trust = Math.max(1e-3, 0.3 * Math.min(trust, len));
      if (pred > -1e-12) return;
      continue;
    }
    trust = Math.min(0.6, trust * 1.4);
    m = m2;
    scf = s2;
    g = g2;
  }
}

export interface Modes {
  cm: number[];
  cart: Mat; // rows: displacement vectors, largest atom displacement one
}

/** Finite differences of the gradient; yields progress from 0 to 1, returns the modes. */
export function* normalModes(scf: Scf, opt: { unrestricted?: boolean } = {}): Generator<number, Modes> {
  const m = scf.mol;
  const n = 3 * m.atoms.length;
  const x = coordinates(m);
  const H = mat(n, n);
  const h = 5e-3;
  for (let i = 0; i < n; i++) {
    const side = [1, -1].map((s) => {
      const y = x.slice();
      y[i] += s * h;
      return scfGradient(runScf(displaced(m, y), { ...opt, guess: { Ca: scf.Ca, Cb: scf.Cb } }));
    });
    for (let j = 0; j < n; j++) H.a[i * n + j] = (side[0][j] - side[1][j]) / (2 * h);
    yield (i + 1) / n;
  }
  const W = copy(H);
  const ms = (i: number): number => Math.sqrt(MASSES[m.atoms[Math.floor(i / 3)].Z] * AMU);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) W.a[i * n + j] = (0.5 * (H.a[i * n + j] + H.a[j * n + i])) / (ms(i) * ms(j));
  const Q = internalSpace(m, true);
  const e = eigh(mul(mul(transpose(Q), W), Q));
  const V = mul(Q, e.v);
  const cart = mat(V.c, n);
  const cm: number[] = [];
  for (let k = 0; k < V.c; k++) {
    cm.push(Math.sign(e.w[k]) * Math.sqrt(Math.abs(e.w[k])) * CM);
    let big = 0;
    for (let i = 0; i < n; i++) cart.a[k * n + i] = V.a[i * V.c + k] / ms(i);
    for (let a = 0; a < m.atoms.length; a++) big = Math.max(big, Math.hypot(cart.a[k * n + 3 * a], cart.a[k * n + 3 * a + 1], cart.a[k * n + 3 * a + 2]));
    for (let i = 0; i < n; i++) cart.a[k * n + i] /= big;
  }
  return { cm, cart };
}
