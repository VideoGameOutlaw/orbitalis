// Runs the page script against a stand-in document built from index.html: every id must exist, every canvas must be
// drawn, and the controls must work end to end.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { Raster } from "./raster.ts";

type Handler = (e: Record<string, unknown>) => unknown;

class Node_ {
  tag: string;
  id = "";
  value = "";
  checked = false;
  textContent = "";
  className = "";
  type = "";
  max = "";
  disabled = false;
  width = 0;
  height = 0;
  clientWidth = 311;
  clientHeight = 300;
  raster: Raster | null = null;
  children: Node_[] = [];
  attrs = new Map<string, string>();
  handlers = new Map<string, Handler[]>();
  classList = { toggle: (): void => {} };
  step = "";
  constructor(tag: string) {
    this.tag = tag;
  }
  get options(): Node_[] {
    return this.children;
  }
  get rows(): Node_[] {
    return this.children;
  }
  add(o: Node_): void {
    this.children.push(o);
    if (this.children.length === 1) this.value = o.value;
  }
  append(...n: Node_[]): void {
    this.children.push(...n);
  }
  replaceChildren(): void {
    this.children = [];
    this.value = "";
  }
  insertRow(): Node_ {
    const r = new Node_("tr");
    this.children.push(r);
    return r;
  }
  insertCell(): Node_ {
    return this.insertRow();
  }
  private all(tag: string): Node_[] {
    return this.children.flatMap((c) => [...(c.tag === tag ? [c] : []), ...c.all(tag)]);
  }
  querySelector(t: string): Node_ | null {
    return this.all(t)[0] ?? null;
  }
  querySelectorAll(t: string): Node_[] {
    return this.all(t);
  }
  setAttribute(k: string, v: string): void {
    this.attrs.set(k, v);
  }
  addEventListener(t: string, f: Handler): void {
    this.handlers.set(t, [...(this.handlers.get(t) ?? []), f]);
  }
  async fire(t: string, e: Record<string, unknown> = {}): Promise<void> {
    for (const f of this.handlers.get(t) ?? []) await f({ target: this, preventDefault() {}, ...e });
  }
  getBoundingClientRect(): { left: number; top: number } {
    return { left: 0, top: 0 };
  }
  setPointerCapture(): void {}
  getContext(): unknown {
    const r = new Raster(this.clientWidth, this.clientHeight);
    this.raster = r;
    return Object.assign(r, { setTransform() {} });
  }
}

test("the page boots, draws every plate at phone width, and its controls work", async () => {
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  const byId = new Map<string, Node_>();
  for (const m of html.matchAll(/<(\w+)[^>]*\sid="([^"]+)"/g)) {
    assert.ok(!byId.has(m[2]), `duplicate id ${m[2]}`);
    const n = new Node_(m[1]);
    n.id = m[2];
    byId.set(m[2], n);
  }
  const g = globalThis as unknown as Record<string, unknown>;
  g["document"] = { getElementById: (id: string) => byId.get(id) ?? null, createElement: (t: string) => new Node_(t), hidden: false };
  g["window"] = { devicePixelRatio: 1, matchMedia: () => ({ matches: true }) };
  g["Option"] = class {
    constructor(text: string, value: string) {
      const n = new Node_("option");
      n.textContent = text;
      n.value = value;
      return n;
    }
  };
  g["ResizeObserver"] = class {
    observe(): void {}
  };
  const frames: ((t: number) => void)[] = [];
  g["requestAnimationFrame"] = (f: (t: number) => void) => frames.push(f);
  const at = (id: string): Node_ => {
    const n = byId.get(id);
    assert.ok(n, id);
    return n;
  };
  const settle = async (done: () => boolean, what: string): Promise<void> => {
    for (let k = 0; k < 4000 && !done(); k++) {
      for (const f of frames.splice(0)) f(k * 16);
      await new Promise((r) => setTimeout(r, 5));
    }
    assert.ok(done(), what);
  };
  await import("../src/main.ts");
  await settle(() => /angstrom: RHF .*UHF .*FCI/.test(at("curve-out").textContent), "curves finish");
  const water = at("results").children.map((c) => c.textContent);
  assert.ok(water.includes("7"), "seven basis functions");
  for (const id of ["c-mol", "c-conv", "c-dens", "c-ladder", "c-orb", "c-curve", "c-mode"]) {
    const r = at(id).raster;
    assert.ok(r && r.coverage() > 0.003, `${id} is blank`);
  }
  // Orbital buttons and the contour switch.
  const before = at("orb-out").textContent;
  await at("orb-next").fire("click");
  assert.notEqual(at("orb-out").textContent, before);
  at("flat").checked = true;
  await at("flat").fire("change");
  assert.ok(at("c-orb").raster!.coverage() > 0.005);
  // Iteration slider.
  at("iter").value = "1";
  await at("iter").fire("input");
  assert.match(at("iter-out").textContent, /^iteration 1 of/);
  // Turning by keyboard redraws.
  const old = at("c-mol").raster;
  await at("c-mol").fire("keydown", { key: "ArrowLeft" });
  await settle(() => at("c-mol").raster !== old, "redraw after a key");
  // Normal modes of water.
  await at("vibrate").fire("click");
  await settle(() => at("mode").children.length === 3, "three modes");
  assert.match(at("mode").children[0].textContent, /^1: {2}21[67]\d/);
  assert.ok(at("c-spec").raster!.coverage() > 0.005);
  // A radical preset, then a bad charge.
  at("preset").value = "oh";
  await at("preset").fire("change");
  await settle(() => /Converged/.test(at("status").textContent), "OH converges");
  assert.match(at("orb-out").textContent, /alpha/);
  at("charge").value = "1";
  await at("bench").fire("submit");
  await settle(() => /multiplicity/.test(at("status").textContent), "impossible spin is explained");
  // Removing atoms down to one leaves a drawable atom.
  at("charge").value = "0";
  at("preset").value = "h2";
  await at("preset").fire("change");
  await settle(() => /Converged/.test(at("status").textContent), "H2 converges");
  const del = at("atoms").rows[1].querySelector("button");
  assert.ok(del);
  await del.fire("click");
  at("mult").value = "2";
  await at("bench").fire("submit");
  await settle(() => /single atom/.test(at("curve-out").textContent), "one atom has no bond");
  assert.ok(at("c-mol").raster!.coverage() > 0.01);
});
