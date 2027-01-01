/** Hand painting of a triangle mesh. Pure logic on typed arrays: no three.js, no DOM. Lengths are millimetres. */
export const NONE = 255; // not painted: keeps its automatic colour
export const ERASE = 254; // only when saving: was painted, goes back to automatic
export const MAX_COLOURS = 8;
const LEAF = 6, STEPS = 50;
export type Vec = [number, number, number];

const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const table = (n: number) => new Int32Array(2 ** Math.ceil(Math.log2(n * 2 + 2))).fill(-1);
const mix = (a: number, b: number, c: number) => { const h = Math.imul(a, 73856093) ^ Math.imul(b, 19349663) ^ Math.imul(c, 83492791); return h ^ (h >>> 15); };

/** One number per position. Corners on a colour border are doubled in the GLB but have exactly the same position. */
function weld(pos: Float32Array) {
  const bits = new Uint32Array(pos.buffer, pos.byteOffset, pos.length), n = pos.length / 3, slots = table(n), id = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const x = bits[i * 3]!, y = bits[i * 3 + 1]!, z = bits[i * 3 + 2]!;
    let s = mix(x, y, z) & (slots.length - 1), j: number;
    while ((j = slots[s]!) >= 0 && !(bits[j * 3] === x && bits[j * 3 + 1] === y && bits[j * 3 + 2] === z)) s = (s + 1) & (slots.length - 1);
    if (j < 0) slots[s] = j = i;
    id[i] = j;
  }
  return id;
}

/** The triangle on the other side of each edge, or -1. */
function neighbours(pos: Float32Array) {
  const id = weld(pos), next = new Int32Array(id.length).fill(-1), slots = table(id.length);
  const ends = (e: number) => { const a = id[e]!, b = id[e % 3 === 2 ? e - 2 : e + 1]!; return a < b ? [a, b] as const : [b, a] as const; };
  for (let e = 0; e < id.length; e++) {
    const [a, b] = ends(e);
    let s = mix(a, b, 0) & (slots.length - 1), o: number;
    for (; (o = slots[s]!) >= 0; s = (s + 1) & (slots.length - 1)) { const [c, d] = ends(o); if (a === c && b === d) break; }
    if (o >= 0 && next[o] === -1) { next[o] = Math.floor(e / 3); next[e] = Math.floor(o / 3); }
    else slots[s] = e; // the first one, or the start of a second pair where two surfaces touch
  }
  return next;
}

/** Triangles with neighbours and a bounding box tree, so that a pointer ray costs microseconds and not a full scan. */
export class Surface {
  readonly count: number;
  readonly normal: Float32Array;
  private next: Int32Array;
  private centre: Float32Array;
  private order: Uint32Array;
  private box: Float32Array;
  private link: Int32Array; // inner node: right child (left is node + 1); leaf: -1 - first triangle in order
  private size: Uint8Array; // triangles in a leaf, 0 for an inner node
  private seen: Uint32Array;
  private round = 0;

  /** pos: nine numbers per triangle */
  constructor(readonly pos: Float32Array) {
    const n = this.count = pos.length / 9;
    this.next = neighbours(pos);
    this.normal = new Float32Array(n * 3);
    this.centre = new Float32Array(n * 3);
    for (let f = 0; f < n; f++) {
      const p = f * 9, q = f * 3, at = (i: number) => pos[p + i]!;
      const ax = at(3) - at(0), ay = at(4) - at(1), az = at(5) - at(2), bx = at(6) - at(0), by = at(7) - at(1), bz = at(8) - at(2);
      const x = ay * bz - az * by, y = az * bx - ax * bz, z = ax * by - ay * bx, l = Math.hypot(x, y, z) || 1;
      this.normal.set([x / l, y / l, z / l], q);
      for (let k = 0; k < 3; k++) this.centre[q + k] = (at(k) + at(k + 3) + at(k + 6)) / 3;
    }
    this.seen = new Uint32Array(n);
    this.order = Uint32Array.from({ length: n }, (_, i) => i);
    this.box = new Float32Array(Math.max(2 * n, 1) * 6);
    this.link = new Int32Array(Math.max(2 * n, 1));
    this.size = new Uint8Array(Math.max(2 * n, 1));
    if (n) this.build();
  }

  private build() {
    const { order, centre, box, pos } = this;
    let nodes = 0;
    const todo = [[0, this.count, -1]]; // from, to, parent whose right child this is
    while (todo.length) {
      const [from, to, parent] = todo.pop() as Vec, node = nodes++, b = node * 6;
      if (parent >= 0) this.link[parent] = node;
      box.set([Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity], b);
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (let i = from; i < to; i++) {
        const f = order[i]!;
        for (let k = 0; k < 9; k++) { const v = pos[f * 9 + k]!, a = b + (k % 3); if (v < box[a]!) box[a] = v; if (v > box[a + 3]!) box[a + 3] = v; }
        for (let k = 0; k < 3; k++) { const v = centre[f * 3 + k]!; if (v < lo[k]!) lo[k] = v; if (v > hi[k]!) hi[k] = v; }
      }
      if (to - from <= LEAF) { this.link[node] = -1 - from; this.size[node] = to - from; continue; }
      const wide = [0, 1, 2].reduce((a, k) => (hi[k]! - lo[k]! > hi[a]! - lo[a]! ? k : a), 0), half = (lo[wide]! + hi[wide]!) / 2;
      let mid = from;
      for (let i = from; i < to; i++) if (centre[order[i]! * 3 + wide]! < half) { const o = order[i]!; order[i] = order[mid]!; order[mid++] = o; }
      if (mid === from || mid === to) mid = (from + to) >> 1; // all in one point
      todo.push([mid, to, node], [from, mid, -1]);
    }
  }

  /** First triangle along a ray, from either side. */
  hit(o: Vec, d: Vec): { face: number; point: Vec } | null {
    const { box, pos } = this, inv = d.map((v) => 1 / v) as Vec;
    const enter = (node: number, best: number) => {
      let near = 0, far = best;
      for (let k = 0; k < 3; k++) {
        const a = (box[node * 6 + k]! - o[k]!) * inv[k]!, b = (box[node * 6 + k + 3]! - o[k]!) * inv[k]!;
        if (a === a && b === b) { near = Math.max(near, Math.min(a, b)); far = Math.min(far, Math.max(a, b)); } // NaN: the ray runs in the side
      }
      return near <= far ? near : Infinity;
    };
    let best = Infinity, face = -1;
    const todo = this.count ? [0] : [];
    while (todo.length) {
      const node = todo.pop()!;
      if (enter(node, best) === Infinity) continue;
      if (!this.size[node]) {
        const l = node + 1, r = this.link[node]!;
        if (enter(l, best) < enter(r, best)) todo.push(r, l); else todo.push(l, r);
        continue;
      }
      for (let i = -1 - this.link[node]!, end = i + this.size[node]!; i < end; i++) {
        const f = this.order[i]!, p = f * 9, x = pos[p]!, y = pos[p + 1]!, z = pos[p + 2]!;
        const ax = pos[p + 3]! - x, ay = pos[p + 4]! - y, az = pos[p + 5]! - z, bx = pos[p + 6]! - x, by = pos[p + 7]! - y, bz = pos[p + 8]! - z;
        const px = d[1] * bz - d[2] * by, py = d[2] * bx - d[0] * bz, pz = d[0] * by - d[1] * bx, det = ax * px + ay * py + az * pz;
        if (!det) continue;
        const tx = o[0] - x, ty = o[1] - y, tz = o[2] - z, u = (tx * px + ty * py + tz * pz) / det;
        if (!(u >= 0 && u <= 1)) continue;
        const qx = ty * az - tz * ay, qy = tz * ax - tx * az, qz = tx * ay - ty * ax, v = (d[0] * qx + d[1] * qy + d[2] * qz) / det;
        if (!(v >= 0 && u + v <= 1)) continue;
        const t = (bx * qx + by * qy + bz * qz) / det;
        if (t > 0 && t < best) { best = t; face = f; }
      }
    }
    return face < 0 ? null : { face, point: [o[0] + d[0] * best, o[1] + d[1] * best, o[2] + d[2] * best] };
  }

  /** Squared distance from a point to a triangle (Ericson, Real-Time Collision Detection 5.1.5). */
  private distance(f: number, p: Vec) {
    const at = (i: number): Vec => [this.pos[f * 9 + i]!, this.pos[f * 9 + i + 1]!, this.pos[f * 9 + i + 2]!];
    const sub = (a: Vec, b: Vec): Vec => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const a = at(0), b = at(3), c = at(6), ab = sub(b, a), ac = sub(c, a), bc = sub(c, b), ap = sub(p, a), bp = sub(p, b), cp = sub(p, c);
    const to = (from: Vec, e: Vec, t: number, e2?: Vec, t2 = 0) => { const q = sub(from, [e[0] * t + (e2?.[0] ?? 0) * t2, e[1] * t + (e2?.[1] ?? 0) * t2, e[2] * t + (e2?.[2] ?? 0) * t2]); return dot(q, q); };
    const d1 = dot(ab, ap), d2 = dot(ac, ap), d3 = dot(ab, bp), d4 = dot(ac, bp), d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d1 <= 0 && d2 <= 0) return dot(ap, ap);
    if (d3 >= 0 && d4 <= d3) return dot(bp, bp);
    if (d6 >= 0 && d5 <= d6) return dot(cp, cp);
    const vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return to(ap, ab, d1 / (d1 - d3));
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return to(ap, ac, d2 / (d2 - d6));
    if (va <= 0 && d4 >= d3 && d5 >= d6) return to(bp, bc, (d4 - d3) / (d4 - d3 + d5 - d6));
    const sum = va + vb + vc;
    return to(ap, ab, vb / sum, ac, vc / sum);
  }

  private spread(face: number, enter: (f: number) => boolean) {
    const found = [face], round = ++this.round;
    this.seen[face] = round;
    for (let i = 0; i < found.length; i++) for (let k = 0; k < 3; k++) {
      const f = this.next[found[i]! * 3 + k]!;
      if (f < 0 || this.seen[f] === round) continue;
      this.seen[f] = round;
      if (enter(f)) found.push(f);
    }
    return found;
  }

  /** What a round brush covers: connected to the pointed-at triangle, turned to the viewer and within the radius.
   *  `eye` points from the surface towards the viewer. */
  brush(face: number, point: Vec, radius: number, eye: Vec) {
    const facing = (f: number) => this.normal[f * 3]! * eye[0] + this.normal[f * 3 + 1]! * eye[1] + this.normal[f * 3 + 2]! * eye[2];
    const side = Math.sign(facing(face)) || 1, r2 = radius * radius, c = this.centre;
    return this.spread(face, (f) => facing(f) * side > 0 && this.distance(f, point) <= r2)
      .filter((f) => f === face || (c[f * 3]! - point[0]) ** 2 + (c[f * 3 + 1]! - point[1]) ** 2 + (c[f * 3 + 2]! - point[2]) ** 2 <= r2);
  }

  /** The connected region around a triangle for which `same` holds. */
  region(face: number, same: (f: number) => boolean) { return this.spread(face, same); }
}

type Step = { faces: number[]; before: number[]; label: number };

/** The label of every triangle, with undo. One stroke, however long, is one step. */
export class Painting {
  readonly labels: Uint8Array;
  readonly used = new Map<number, number>(); // label -> triangles
  private done: Step[] = [];
  private undone: Step[] = [];
  private stroke: Step | null = null;
  private dropped = false;

  /** fixed: triangles that can never be painted (base plate and its text) */
  constructor(start: Uint8Array, private fixed: Uint8Array) {
    this.labels = start.slice();
    for (const l of start) this.count(l, 1);
  }
  private count(label: number, by: number) {
    const n = (this.used.get(label) ?? 0) + by;
    if (n) this.used.set(label, n); else this.used.delete(label);
  }
  private set(f: number, label: number) { this.count(this.labels[f]!, -1); this.labels[f] = label; this.count(label, 1); }

  get canUndo() { return this.done.length > 0; }
  get canRedo() { return this.undone.length > 0; }
  get changed() { return this.canUndo || this.dropped; }
  /** Number of different painted colours. */
  get colours() { return this.used.size - (this.used.has(NONE) ? 1 : 0); }
  /** At most MAX_COLOURS can be on the figure; one that is there already can always be used. */
  allows(label: number) { return label === NONE || this.used.has(label) || this.colours < MAX_COLOURS; }

  begin(label: number) { this.stroke = { faces: [], before: [], label }; }
  /** Adds triangles to the stroke and returns those that changed. */
  add(faces: number[]) {
    const s = this.stroke;
    if (!s) return [];
    const changed = faces.filter((f) => !this.fixed[f] && this.labels[f] !== s.label);
    for (const f of changed) { s.faces.push(f); s.before.push(this.labels[f]!); this.set(f, s.label); }
    return changed;
  }
  end() {
    if (this.stroke?.faces.length) {
      this.done.push(this.stroke);
      this.undone = [];
      if (this.done.length > STEPS) { this.done.shift(); this.dropped = true; }
    }
    this.stroke = null;
  }
  /** Takes the unfinished stroke back, for example when a second finger lands to turn the model. */
  cancel() { const s = this.stroke; this.stroke = null; return s ? this.revert(s) : []; }
  private revert(s: Step) { s.faces.forEach((f, i) => this.set(f, s.before[i]!)); return s.faces; }
  undo() { const s = this.done.pop(); if (!s) return []; this.undone.push(s); return this.revert(s); }
  redo() { const s = this.undone.pop(); if (!s) return []; this.done.push(s); s.faces.forEach((f) => this.set(f, s.label)); return s.faces; }
}

export function toBase64(bytes: Uint8Array) {
  let text = "";
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(text);
}
export const fromBase64 = (text: string) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));

/** What the server wants: the colours in use, and one byte per triangle that says which, unchanged or erased. */
export function encode(labels: Uint8Array, start: Uint8Array, palette: string[]) {
  const used = [...new Set(labels)].filter((l) => l !== NONE).sort((a, b) => a - b), number = new Uint8Array(256);
  used.forEach((l, i) => { number[l] = i; });
  const faces = labels.map((l, i) => (l !== NONE ? number[l]! : start[i] === NONE ? NONE : ERASE));
  return { colours: used.length ? used.map((l) => palette[l]!) : [palette[0] ?? "#000000"], faces: toBase64(faces) };
}
