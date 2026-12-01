// RHF and UHF with DIIS, one iteration at a time so that a view can watch the convergence.
import { buildBasis, hfGradient, integrals, tri, type Atom, type Ints, type Shell } from "./integrals.ts";
import { combine, eigh, invSqrt, mat, maxAbs, mul, solve, trace, transpose, type Mat } from "./linalg.ts";

export interface Molecule {
  atoms: Atom[];
  charge: number;
  mult: number;
}
export interface Step {
  E: number;
  err: number;
  Da: Mat;
  Db: Mat;
}
export interface Scf {
  mol: Molecule;
  basis: Shell[];
  ints: Ints;
  na: number;
  nb: number;
  E: number;
  Ca: Mat;
  Cb: Mat;
  ea: Float64Array;
  eb: Float64Array;
  Da: Mat;
  Db: Mat;
  Fa: Mat;
  Fb: Mat;
  steps: Step[];
  converged: boolean;
  S2: number;
}

export function spinCounts(m: Molecule): [number, number] {
  const ne = m.atoms.reduce((s, a) => s + a.Z, 0) - m.charge;
  if (ne < 0) throw new Error("the charge removes more electrons than there are");
  if (m.mult < 1 || (ne + m.mult - 1) % 2 !== 0 || m.mult - 1 > ne) throw new Error(`${ne} electrons cannot have multiplicity ${m.mult}`);
  return [(ne + m.mult - 1) / 2, (ne - m.mult + 1) / 2];
}

export function density(C: Mat, n: number): Mat {
  const D = mat(C.r, C.r);
  for (let i = 0; i < C.r; i++)
    for (let j = 0; j < C.r; j++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += C.a[i * C.c + k] * C.a[j * C.c + k];
      D.a[i * C.r + j] = s;
    }
  return D;
}

/** Coulomb matrix of Dt and exchange matrix of Dx. */
function jk(I: Ints, Dt: Mat, Dx: Mat[]): { J: Mat; K: Mat[] } {
  const n = I.n;
  const J = mat(n, n);
  const K = Dx.map(() => mat(n, n));
  for (let p = 0; p < n; p++)
    for (let q = 0; q <= p; q++) {
      const pq = tri(p, q);
      let j = 0;
      for (let r = 0; r < n; r++)
        for (let s = 0; s <= r; s++) j += (r === s ? 1 : 2) * Dt.a[r * n + s] * I.g[tri(pq, tri(r, s))];
      J.a[p * n + q] = J.a[q * n + p] = j;
      for (let d = 0; d < Dx.length; d++) {
        let k = 0;
        const D = Dx[d].a;
        for (let r = 0; r < n; r++) {
          const pr = tri(p, r);
          for (let s = 0; s < n; s++) k += D[r * n + s] * I.g[tri(pr, tri(q, s))];
        }
        K[d].a[p * n + q] = K[d].a[q * n + p] = k;
      }
    }
  return { J, K };
}

export interface ScfOptions {
  unrestricted?: boolean;
  /** Rotation between the frontier orbitals of the guess, opposite for the two spins. */
  mix?: number;
  maxIter?: number;
  guess?: { Ca: Mat; Cb: Mat };
}

export function runScf(mol: Molecule, opt: ScfOptions = {}): Scf {
  const [na, nb] = spinCounts(mol);
  const un = opt.unrestricted === true || na !== nb;
  const basis = buildBasis(mol.atoms);
  const I = integrals(mol.atoms, basis);
  const n = I.n;
  if (na > n) throw new Error("more electron pairs than orbitals in this minimal basis");
  const X = invSqrt(I.S);
  const orbitals = (F: Mat): { w: Float64Array; v: Mat } => {
    const e = eigh(mul(mul(X, F), X));
    return { w: e.w, v: mul(X, e.v) };
  };
  const F0 = mat(n, n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) F0.a[i * n + j] = i === j ? I.H.a[i * n + i] : 0.875 * I.S.a[i * n + j] * (I.H.a[i * n + i] + I.H.a[j * n + j]);
  const e0 = orbitals(F0);
  let Ca = opt.guess && opt.guess.Ca.r === n ? opt.guess.Ca : e0.v;
  let Cb = opt.guess && opt.guess.Cb.r === n ? opt.guess.Cb : e0.v;
  if (opt.guess) {
    // Reorthonormalise orbitals that belong to a neighbouring geometry.
    const fix = (C: Mat): Mat => mul(C, invSqrt(mul(mul(transpose(C), I.S), C)));
    Ca = fix(Ca);
    Cb = fix(Cb);
  }
  if (un && opt.mix && na > 0 && na < n && nb > 0) {
    const rot = (C: Mat, o: number, t: number): Mat => {
      const M = { r: C.r, c: C.c, a: C.a.slice() };
      for (let i = 0; i < n; i++) {
        const h = C.a[i * n + o - 1];
        const l = C.a[i * n + o];
        M.a[i * n + o - 1] = Math.cos(t) * h + Math.sin(t) * l;
        M.a[i * n + o] = -Math.sin(t) * h + Math.cos(t) * l;
      }
      return M;
    };
    Ca = rot(Ca, na, opt.mix);
    if (nb < n) Cb = rot(Cb, nb, -opt.mix);
  }
  const steps: Step[] = [];
  const histF: Mat[][] = [];
  const histE: Mat[][] = [];
  let Da = density(Ca, na);
  let Db = un ? density(Cb, nb) : Da;
  let Fa = F0;
  let Fb = F0;
  let E = 0;
  let converged = false;
  const limit = opt.maxIter ?? 200;
  for (let it = 0; it < limit; it++) {
    const Dt = combine(Da, 1, Db);
    const { J, K } = jk(I, Dt, un ? [Da, Db] : [Da]);
    Fa = combine(combine(I.H, 1, J), -1, K[0]);
    Fb = un ? combine(combine(I.H, 1, J), -1, K[1]) : Fa;
    const Enew = 0.5 * (trace(Dt, I.H) + trace(Da, Fa) + trace(Db, Fb)) + I.Enuc;
    const comm = (F: Mat, D: Mat): Mat => {
      const t = mul(mul(F, D), I.S);
      return mul(mul(X, combine(t, -1, transpose(t))), X);
    };
    const errs = un ? [comm(Fa, Da), comm(Fb, Db)] : [comm(Fa, Da)];
    const err = Math.max(...errs.map(maxAbs));
    steps.push({ E: Enew, err, Da, Db });
    const dE = Math.abs(Enew - E);
    E = Enew;
    if (it > 0 && err < 1e-8 && dE < 1e-10) {
      converged = true;
      break;
    }
    let Fs = un ? [Fa, Fb] : [Fa];
    if (it > 0) {
      histF.push(Fs);
      histE.push(errs);
      if (histF.length > 8) {
        histF.shift();
        histE.shift();
      }
      const m = histF.length;
      const B = mat(m + 1, m + 1);
      let sc = 0;
      for (let i = 0; i < m; i++)
        for (let j = 0; j < m; j++) {
          let v = 0;
          histE[i].forEach((x, k) => (v += trace(x, histE[j][k])));
          B.a[i * (m + 1) + j] = v;
          sc = Math.max(sc, Math.abs(v));
        }
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < m; j++) B.a[i * (m + 1) + j] /= sc || 1;
        B.a[i * (m + 1) + m] = B.a[m * (m + 1) + i] = -1;
      }
      const rhs = new Float64Array(m + 1);
      rhs[m] = -1;
      const c = solve(B, rhs);
      if (c && c.every((v) => Number.isFinite(v) && Math.abs(v) < 1e4)) {
        Fs = Fs.map((_, k) => {
          let F = mat(n, n);
          for (let i = 0; i < m; i++) F = combine(F, c[i], histF[i][k]);
          return F;
        });
      } else {
        histF.length = histE.length = 0;
      }
    }
    Ca = orbitals(Fs[0]).v;
    Cb = un ? orbitals(Fs[1]).v : Ca;
    Da = density(Ca, na);
    Db = un ? density(Cb, nb) : Da;
  }
  const fa = orbitals(Fa);
  const fb = un ? orbitals(Fb) : fa;
  const O = mul(mul(transpose(fa.v), I.S), fb.v);
  let ov = 0;
  for (let i = 0; i < na; i++) for (let j = 0; j < nb; j++) ov += O.a[i * n + j] ** 2;
  const sz = 0.5 * (na - nb);
  return { mol, basis, ints: I, na, nb, E, Ca: fa.v, Cb: fb.v, ea: fa.w, eb: fb.w, Da, Db, Fa, Fb, steps, converged, S2: sz * (sz + 1) + nb - ov };
}

export function scfGradient(r: Scf): Float64Array {
  const W = combine(mul(mul(r.Da, r.Fa), r.Da), 1, mul(mul(r.Db, r.Fb), r.Db));
  return hfGradient(r.mol.atoms, r.basis, r.Da, r.Db, W);
}

export function mulliken(r: Scf): number[] {
  const n = r.ints.n;
  const PS = mul(combine(r.Da, 1, r.Db), r.ints.S);
  const q = r.mol.atoms.map((a) => a.Z as number);
  for (const s of r.basis) for (let k = 0; k < s.nf; k++) q[s.atom] -= PS.a[(s.off + k) * n + s.off + k];
  return q;
}
