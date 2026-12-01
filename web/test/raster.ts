// A small software canvas: enough of the 2D context to run the plates without a browser and measure what they drew.
import { deflateSync } from "node:zlib";
import type { Ink } from "../src/ui/ink.ts";

type Pt = [number, number];

export class Raster implements Ink {
  fillStyle: string = "#000";
  strokeStyle: string = "#000";
  lineWidth = 1;
  lineCap: CanvasLineCap = "butt";
  lineJoin: CanvasLineJoin = "miter";
  globalAlpha = 1;
  font = "10px serif";
  textAlign: CanvasTextAlign = "left";
  textBaseline: CanvasTextBaseline = "alphabetic";
  readonly w: number;
  readonly h: number;
  readonly px: Uint8Array;
  readonly texts: { s: string; x0: number; x1: number; y: number }[] = [];
  private paths: Pt[][] = [];
  private dash: number[] = [];
  private readonly s = 2;
  constructor(w: number, h: number) {
    this.w = w;
    this.h = h;
    this.px = new Uint8Array(w * h * this.s * this.s * 3).fill(255);
  }
  save(): void {}
  restore(): void {}
  setLineDash(d: number[]): void {
    this.dash = [...d];
  }
  beginPath(): void {
    this.paths = [];
  }
  moveTo(x: number, y: number): void {
    this.paths.push([[x, y]]);
  }
  lineTo(x: number, y: number): void {
    if (!Number.isFinite(x) || !Number.isFinite(y)) throw new Error("non-finite coordinate");
    this.paths.at(-1)?.push([x, y]);
  }
  closePath(): void {
    const p = this.paths.at(-1);
    if (p) p.push([p[0][0], p[0][1]]);
  }
  arc(x: number, y: number, r: number, a: number, b: number): void {
    if (!(r >= 0)) throw new Error("negative radius");
    const p: Pt[] = [];
    for (let k = 0; k <= 28; k++) p.push([x + r * Math.cos(a + ((b - a) * k) / 28), y + r * Math.sin(a + ((b - a) * k) / 28)]);
    this.paths.push(p);
  }
  private rgb(c: string): [number, number, number] {
    if (c.startsWith("#")) return [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16)) as [number, number, number];
    const m = /rgb\((\d+),(\d+),(\d+)\)/.exec(c);
    if (!m) throw new Error(`colour ${c}`);
    return [Number(m[1]), Number(m[2]), Number(m[3])];
  }
  private scan(polys: Pt[][], color: string): void {
    const [r, g, b] = this.rgb(color);
    const W = this.w * this.s;
    const H = this.h * this.s;
    let lo = Infinity;
    let hi = -Infinity;
    for (const p of polys) for (const q of p) {
      lo = Math.min(lo, q[1]);
      hi = Math.max(hi, q[1]);
    }
    for (let y = Math.max(0, Math.floor(lo * this.s)); y <= Math.min(H - 1, Math.ceil(hi * this.s)); y++) {
      const yc = (y + 0.5) / this.s;
      const xs: [number, number][] = [];
      for (const p of polys)
        for (let i = 0; i < p.length; i++) {
          const a = p[i];
          const c = p[(i + 1) % p.length];
          if (a[1] <= yc === c[1] <= yc) continue;
          xs.push([a[0] + ((yc - a[1]) / (c[1] - a[1])) * (c[0] - a[0]), a[1] < c[1] ? 1 : -1]);
        }
      xs.sort((p, q) => p[0] - q[0]);
      let wind = 0;
      for (let k = 0; k + 1 < xs.length; k++) {
        wind += xs[k][1];
        if (wind === 0) continue;
        for (let x = Math.max(0, Math.round(xs[k][0] * this.s)); x < Math.min(W, Math.round(xs[k + 1][0] * this.s)); x++) {
          const o = (y * W + x) * 3;
          this.px[o] = r;
          this.px[o + 1] = g;
          this.px[o + 2] = b;
        }
      }
    }
  }
  fillRect(x: number, y: number, w: number, h: number): void {
    this.scan([[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]], this.fillStyle);
  }
  fill(): void {
    this.scan(this.paths, this.fillStyle);
  }
  stroke(): void {
    const hw = Math.max(0.25, this.lineWidth / 2);
    for (const p of this.paths)
      for (let i = 0; i + 1 < p.length; i++) {
        const a = p[i];
        const b = p[i + 1];
        const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
        if (len < 1e-9) continue;
        const nx = (-(b[1] - a[1]) / len) * hw;
        const ny = ((b[0] - a[0]) / len) * hw;
        const on = this.dash[0] ?? len;
        const per = on + (this.dash[1] ?? 0);
        for (let t = 0; t < len; t += per) {
          const u = Math.min(len, t + on);
          const A: Pt = [a[0] + ((b[0] - a[0]) * t) / len, a[1] + ((b[1] - a[1]) * t) / len];
          const B: Pt = [a[0] + ((b[0] - a[0]) * u) / len, a[1] + ((b[1] - a[1]) * u) / len];
          this.scan([[[A[0] + nx, A[1] + ny], [B[0] + nx, B[1] + ny], [B[0] - nx, B[1] - ny], [A[0] - nx, A[1] - ny]]], this.strokeStyle);
        }
      }
  }
  fillText(s: string, x: number, y: number): void {
    const size = Number(/(\d+(?:\.\d+)?)px/.exec(this.font)?.[1] ?? 10);
    const w = s.length * size * 0.52;
    const x0 = this.textAlign === "right" ? x - w : this.textAlign === "center" ? x - w / 2 : x;
    this.texts.push({ s, x0, x1: x0 + w, y });
    // A thin bar per character stands in for the glyphs.
    for (let k = 0; k < s.length; k++) if (s[k] !== " ") this.scan([[[x0 + k * size * 0.52, y - size * 0.55], [x0 + (k + 0.75) * size * 0.52, y - size * 0.55], [x0 + (k + 0.75) * size * 0.52, y], [x0 + k * size * 0.52, y]]], this.fillStyle);
  }
  /** Fraction of pixels that differ from the paper, outside the stand-in text. */
  coverage(paper = [0xf4, 0xec, 0xd8]): number {
    let n = 0;
    for (let i = 0; i < this.px.length; i += 3) if (Math.abs(this.px[i] - paper[0]) + Math.abs(this.px[i + 1] - paper[1]) + Math.abs(this.px[i + 2] - paper[2]) > 24) n++;
    return (3 * n) / this.px.length;
  }
  png(): Buffer {
    const W = this.w * this.s;
    const H = this.h * this.s;
    const raw = Buffer.alloc(H * (W * 3 + 1));
    for (let y = 0; y < H; y++) Buffer.from(this.px.buffer, y * W * 3, W * 3).copy(raw, y * (W * 3 + 1) + 1);
    const crcT = Array.from({ length: 256 }, (_, n) => {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      return c >>> 0;
    });
    const chunk = (t: string, d: Buffer): Buffer => {
      const b = Buffer.concat([Buffer.from(t), d]);
      let c = 0xffffffff;
      for (const x of b) c = crcT[(c ^ x) & 255] ^ (c >>> 8);
      const len = Buffer.alloc(4);
      len.writeUInt32BE(d.length);
      const crc = Buffer.alloc(4);
      crc.writeUInt32BE((c ^ 0xffffffff) >>> 0);
      return Buffer.concat([len, b, crc]);
    };
    const ihdr = Buffer.alloc(13);
    ihdr.writeUInt32BE(W, 0);
    ihdr.writeUInt32BE(H, 4);
    ihdr[8] = 8;
    ihdr[9] = 2;
    return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", ihdr), chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
  }
}
