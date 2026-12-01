// Drawing primitives: a pen that wanders slightly, two inks and a paper.
export type Ink = Pick<
  CanvasRenderingContext2D,
  | "beginPath" | "moveTo" | "lineTo" | "closePath" | "fill" | "stroke" | "arc" | "fillText" | "setLineDash" | "save" | "restore" | "fillRect"
  | "fillStyle" | "strokeStyle" | "lineWidth" | "lineCap" | "lineJoin" | "globalAlpha" | "font" | "textAlign" | "textBaseline"
>;

export const PAPER = "#f4ecd8";
export const INK = "#1d2b45"; // iron gall
export const MADDER = "#9c2f2a";
export const VERDIGRIS = "#2f6658";
export const RULE = "#c9b98f";
export const FADED = "#5d5a52";
export const SERIF = '"Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif';

/** Deterministic noise in [-1, 1]. */
export function noise(i: number): number {
  const s = Math.sin(i * 127.1 + 311.7) * 43758.5453;
  return 2 * (s - Math.floor(s)) - 1;
}

export function paper(c: Ink, w: number, h: number): void {
  c.fillStyle = PAPER;
  c.fillRect(0, 0, w, h);
}

/** A stroke through the points with a faint tremor, like a steel nib. */
export function pen(c: Ink, pts: readonly (readonly [number, number])[], color: string, width: number, seed = 1, tremor = 0.35): void {
  if (pts.length < 2) return;
  c.strokeStyle = color;
  c.lineWidth = width;
  c.lineCap = "round";
  c.lineJoin = "round";
  c.beginPath();
  let k = seed * 17;
  pts.forEach((p, i) => {
    const x = p[0] + tremor * noise(k++);
    const y = p[1] + tremor * noise(k++);
    if (i === 0) {
      c.moveTo(x, y);
      return;
    }
    const q = pts[i - 1];
    const len = Math.hypot(p[0] - q[0], p[1] - q[1]);
    const n = Math.min(12, Math.floor(len / 26));
    for (let s = 1; s <= n; s++) {
      const t = s / (n + 1);
      c.lineTo(q[0] + t * (p[0] - q[0]) + tremor * noise(k++), q[1] + t * (p[1] - q[1]) + tremor * noise(k++));
    }
    c.lineTo(x, y);
  });
  c.stroke();
}

export function text(c: Ink, s: string, x: number, y: number, size = 13, align: CanvasTextAlign = "left", color = INK, italic = false): void {
  c.fillStyle = color;
  c.font = `${italic ? "italic " : ""}${size}px ${SERIF}`;
  c.textAlign = align;
  c.textBaseline = "alphabetic";
  c.fillText(s, x, y);
}

export function disc(c: Ink, x: number, y: number, r: number, fill: string, edge: string, width = 1.2): void {
  c.beginPath();
  c.arc(x, y, r, 0, 2 * Math.PI);
  c.fillStyle = fill;
  c.fill();
  c.strokeStyle = edge;
  c.lineWidth = width;
  c.stroke();
}

export type Vec3 = readonly [number, number, number];

/** Orthographic camera with a little perspective; yaw and pitch in radians. */
export interface Camera {
  yaw: number;
  pitch: number;
  centre: Vec3;
  radius: number;
}
export interface View {
  project(p: Vec3): [number, number, number];
  scale: number;
  toward: Vec3; // unit vector from the scene to the eye
  light: Vec3;
}
export function viewOf(cam: Camera, w: number, h: number): View {
  const cy = Math.cos(cam.yaw);
  const sy = Math.sin(cam.yaw);
  const cp = Math.cos(cam.pitch);
  const sp = Math.sin(cam.pitch);
  const right: Vec3 = [cy, 0, -sy];
  const toward: Vec3 = [sy * cp, sp, cy * cp];
  const up: Vec3 = [-sy * sp, cp, -cy * sp];
  const scale = (0.5 * Math.min(w, h)) / cam.radius;
  const light: Vec3 = [0.45 * toward[0] + 0.6 * up[0] - 0.65 * right[0], 0.45 * toward[1] + 0.6 * up[1] - 0.65 * right[1], 0.45 * toward[2] + 0.6 * up[2] - 0.65 * right[2]];
  const ll = Math.hypot(...light);
  return {
    scale,
    toward,
    light: [light[0] / ll, light[1] / ll, light[2] / ll],
    project(p) {
      const d: Vec3 = [p[0] - cam.centre[0], p[1] - cam.centre[1], p[2] - cam.centre[2]];
      const z = d[0] * toward[0] + d[1] * toward[1] + d[2] * toward[2];
      const f = 1 / (1 - z / (6 * cam.radius));
      const x = d[0] * right[0] + d[1] * right[1] + d[2] * right[2];
      const y = d[0] * up[0] + d[1] * up[1] + d[2] * up[2];
      return [w / 2 + x * f * scale, h / 2 - y * f * scale, z];
    },
  };
}
