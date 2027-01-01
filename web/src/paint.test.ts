import { expect, test } from "vitest";
import { encode, ERASE, fromBase64, MAX_COLOURS, NONE, Painting, Surface, toBase64, type Vec } from "./paint.ts";

/** A box of n x n squares per side, two triangles each, centred on 0, normals outwards. */
function box(size: Vec, n = 10) {
  const out: number[] = [];
  for (let axis = 0; axis < 3; axis++) for (const side of [-1, 1]) for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const u = (axis + 1) % 3, v = (axis + 2) % 3;
    const p = (a: number, b: number) => { const q = [0, 0, 0]; q[axis] = side * size[axis]! / 2; q[u] = Math.fround((a / n - 0.5) * size[u]!); q[v] = Math.fround((b / n - 0.5) * size[v]!); return q; };
    const [a, b, c, d] = [p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)] as number[][];
    for (const t of side > 0 ? [a, b, c, a, c, d] : [a, c, b, a, d, c]) out.push(...t!);
  }
  return new Surface(new Float32Array(out));
}
const normal = (s: Surface, f: number) => [...s.normal.subarray(f * 3, f * 3 + 3)].map((v) => Math.round(v) + 0);
const centre = (s: Surface, f: number) => [0, 1, 2].map((k) => (s.pos[f * 9 + k]! + s.pos[f * 9 + k + 3]! + s.pos[f * 9 + k + 6]!) / 3);

test("a ray finds the nearest triangle, the same as a full scan", () => {
  const s = box([20, 30, 40]);
  const h = s.hit([1.3, 2.2, 100], [0, 0, -1])!;
  expect(normal(s, h.face)).toEqual([0, 0, 1]);
  expect(h.point).toEqual([1.3, 2.2, 20]);
  expect(s.hit([100, 0, 100], [0, 0, -1])).toBeNull();
  let seed = 1;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5;
  for (let i = 0; i < 300; i++) {
    const o: Vec = [rnd() * 100, rnd() * 100, 60], d: Vec = [rnd() - o[0] / 60, rnd() - o[1] / 60, -1];
    // against the slab method on the whole box
    const near = Math.max(...[0, 1, 2].map((k) => Math.min((-[10, 15, 20][k]! - o[k]!) / d[k]!, ([10, 15, 20][k]! - o[k]!) / d[k]!)));
    const far = Math.min(...[0, 1, 2].map((k) => Math.max((-[10, 15, 20][k]! - o[k]!) / d[k]!, ([10, 15, 20][k]! - o[k]!) / d[k]!)));
    const hit = s.hit(o, d);
    expect(!!hit).toBe(near <= far);
    if (hit) expect(hit.point[2]).toBeCloseTo(o[2] + d[2] * near, 3);
  }
});
test("the brush covers its radius on the visible side only", () => {
  const thin = box([40, 40, 1], 40); // the back is 1 mm away, well inside the 6 mm brush
  const h = thin.hit([19.2, 0.3, 50], [0, 0, -1])!;
  const faces = thin.brush(h.face, h.point, 6, [0, 0, 1]);
  expect(faces.length).toBeGreaterThan(80);
  for (const f of faces) {
    expect(normal(thin, f)).toEqual([0, 0, 1]);
    const [x, y] = centre(thin, f);
    expect(Math.hypot(x! - h.point[0], y! - h.point[1])).toBeLessThanOrEqual(6);
  }
  expect(thin.brush(h.face, h.point, 0.01, [0, 0, 1])).toEqual([h.face]); // never less than the pointed-at triangle
  const seenFromCorner = thin.brush(h.face, h.point, 6, [0.7, 0, 0.7]); // then the edge is visible too
  expect(new Set(seenFromCorner.map((f) => normal(thin, f).join()))).toEqual(new Set(["0,0,1", "1,0,0"]));
});
test("the brush does not jump to a separate part", () => {
  const a = box([10, 10, 10]), b = box([10, 10, 10]).pos.map((v, i) => (i % 3 === 0 ? v + 10.5 : v));
  const s = new Surface(new Float32Array([...a.pos, ...b]));
  const h = s.hit([4.9, 0, 50], [0, 0, -1])!;
  expect(s.brush(h.face, h.point, 4, [0, 0, 1]).every((f) => f < a.count)).toBe(true);
});
test("fill stops at another colour and covers everything otherwise", () => {
  const s = box([10, 10, 10]), top = (f: number) => normal(s, f)[2] === 1;
  const start = s.hit([0.1, 0.2, 50], [0, 0, -1])!.face;
  expect(s.region(start, top)).toHaveLength(200);
  expect(s.region(start, () => true)).toHaveLength(s.count);
});
test("a stroke is one step; undo, redo and cancel", () => {
  const p = new Painting(new Uint8Array(10).fill(NONE), Uint8Array.from({ length: 10 }, (_, i) => +(i === 9)));
  p.begin(2);
  expect(p.add([1, 2])).toEqual([1, 2]);
  expect(p.add([2, 3, 9])).toEqual([3]); // 9 is the base plate
  p.end();
  p.begin(4); p.add([3]); p.end();
  expect([...p.labels.subarray(0, 5)]).toEqual([NONE, 2, 2, 4, NONE]);
  expect(p.colours).toBe(2);
  expect(p.undo()).toEqual([3]);
  expect(p.undo()).toEqual([1, 2, 3]);
  expect([p.canUndo, p.canRedo, p.changed, p.colours]).toEqual([false, true, false, 0]);
  p.redo(); p.redo();
  expect(p.labels[3]).toBe(4);
  p.begin(NONE); p.add([1, 3]);
  expect(p.cancel()).toEqual([1, 3]);
  expect(p.labels[1]).toBe(2);
  p.begin(2); p.add([1]); p.end(); // nothing changed: no step
  p.undo();
  expect(p.labels[3]).toBe(2);
  p.begin(5); p.add([0]); p.end();
  expect(p.canRedo).toBe(false);
});
test("no more than eight colours on the figure", () => {
  const p = new Painting(Uint8Array.from({ length: 20 }, (_, i) => (i < MAX_COLOURS ? i : NONE)), new Uint8Array(20));
  expect([p.allows(3), p.allows(8), p.allows(NONE)]).toEqual([true, false, true]);
  p.begin(NONE); p.add([0]); p.end();
  expect(p.allows(8)).toBe(true);
});
test("saving sends only the colours in use and marks what was erased", () => {
  const start = Uint8Array.from([NONE, 3, 3, NONE]), sent = encode(Uint8Array.from([5, 3, NONE, NONE]), start, ["a", "b", "c", "d", "e", "f"]);
  expect(sent.colours).toEqual(["d", "f"]);
  expect([...fromBase64(sent.faces)]).toEqual([1, 0, ERASE, NONE]);
  expect(encode(start.map(() => NONE), start, ["a"]).colours).toHaveLength(1);
  const long = Uint8Array.from({ length: 100_001 }, (_, i) => i % 256);
  expect(fromBase64(toBase64(long))).toEqual(long);
});
