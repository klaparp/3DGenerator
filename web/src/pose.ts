/** The stick figure: joints as shares of a 3:4 drawing area. The figure faces us, so r_ (its right) is to the left.
 *  Moving, mirroring and resizing take a skeleton, and are shared with the dog (dog.ts). */
export const JOINTS = ["head", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist", "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle"] as const;
export type Joint = (typeof JOINTS)[number];
export type XY = [number, number];
export type Joints = Record<Joint, XY>;
export const STANCES = ["standing", "walking", "sitting", "kneeling", "jumping"] as const;
export type Stance = (typeof STANCES)[number];
export const CLOTHES = ["keep", "casual", "hoodie", "suit", "dress", "work", "sport", "winter", "superhero", "knight", "astronaut", "chef", "custom"] as const;
export const PROPORTIONS = ["natural", "bighead", "chibi", "giant"] as const;
export type Proportion = (typeof PROPORTIONS)[number];
export type Figure = { kind: "human"; joints: Joints; stance: Stance; clothes: (typeof CLOTHES)[number]; clothes_text: string; proportions: Proportion };

export const BONES: [Joint, Joint][] = [["neck", "r_shoulder"], ["neck", "l_shoulder"], ["r_shoulder", "r_elbow"], ["r_elbow", "r_wrist"], ["l_shoulder", "l_elbow"], ["l_elbow", "l_wrist"],
  ["neck", "r_hip"], ["neck", "l_hip"], ["r_hip", "l_hip"], ["r_hip", "r_knee"], ["r_knee", "r_ankle"], ["l_hip", "l_knee"], ["l_knee", "l_ankle"], ["neck", "head"]];
const LIMB: Partial<Record<Joint, [Joint, Joint]>> = { r_wrist: ["r_shoulder", "r_elbow"], l_wrist: ["l_shoulder", "l_elbow"], r_ankle: ["r_hip", "r_knee"], l_ankle: ["l_hip", "l_knee"] };
const NEXT: Partial<Record<Joint, Joint>> = { r_elbow: "r_wrist", l_elbow: "l_wrist", r_knee: "r_ankle", l_knee: "l_ankle" };
const ABOVE: Partial<Record<Joint, Joint>> = { head: "neck", r_elbow: "r_shoulder", l_elbow: "l_shoulder", r_knee: "r_hip", l_knee: "l_hip" };
/** Joints with a handle. Dragging the neck moves the whole figure. */
export const HANDLES: Joint[] = ["neck", "head", "r_elbow", "l_elbow", "r_wrist", "l_wrist", "r_knee", "l_knee", "r_ankle", "l_ankle"];

const EDGE = 0.03;
/** A drawing area is `ratio` wide per 1 high, so one share across is not one share down. */
const add = (a: XY, x: number, y: number, ratio: number): XY => [a[0] + x / ratio, a[1] + y];
const diff = (a: XY, b: XY, ratio: number): XY => [(b[0] - a[0]) * ratio, b[1] - a[1]];
export const distance = (a: XY, b: XY, ratio = 3 / 4) => Math.hypot(...diff(a, b, ratio));
const inside = (p: XY): XY => [Math.min(1 - EDGE, Math.max(EDGE, p[0])), Math.min(1 - EDGE, Math.max(EDGE, p[1]))];
export const fits = (j: Record<string, XY>) => Object.values(j).every((p) => p.every((v) => v >= 0 && v <= 1));

export type Skeleton<J extends string> = {
  joints: readonly J[];
  bones: [J, J][];
  /** Joints that can be dragged. One that is in none of limb and above moves the whole figure. */
  handles: J[];
  /** End of a limb: the two joints above it. */
  limb: Partial<Record<J, [J, J]>>;
  /** The joint that follows one that turns around the joint above it. */
  next: Partial<Record<J, J>>;
  above: Partial<Record<J, J>>;
  ratio: number;
  /** The joint whose place a joint takes when the figure is mirrored. */
  twin: (joint: J) => J;
  /** Radius of the drawn head, as a share of the height. */
  radius: (j: Record<J, XY>, p: Proportion) => number;
  floor: XY;
  /** Scale of the figure for each size of head. */
  body: Record<Proportion, number>;
  /** Places the head after the figure has been scaled. */
  head: (j: Record<J, XY>, from: Proportion, to: Proportion) => void;
};

const each = <J extends string>(s: Skeleton<J>, f: (n: J) => XY) => Object.fromEntries(s.joints.map((n) => [n, f(n)])) as Record<J, XY>;

/** Moves one joint and lets the limb follow. Every bone keeps its length. */
export function move<J extends string>(s: Skeleton<J>, j: Record<J, XY>, joint: J, to: XY): Record<J, XY> {
  const next = { ...j }, r = s.ratio;
  to = inside(to);
  const limb = s.limb[joint], above = s.above[joint];
  if (limb) {
    const [root, middle] = limb;
    const a = distance(j[root], j[middle], r), b = distance(j[middle], j[joint], r);
    let [dx, dy] = diff(j[root], to, r);
    const wanted = Math.hypot(dx, dy) || 1e-6;
    const reach = Math.min(a + b - 1e-6, Math.max(Math.abs(a - b) + 1e-6, wanted));
    dx /= wanted; dy /= wanted;
    // The elbow or knee stays on the side it is on now.
    const [ox, oy] = diff(j[root], j[joint], r), [mx, my] = diff(j[root], j[middle], r);
    const side = Math.sign(ox * my - oy * mx) || (joint.startsWith("r") ? 1 : -1);
    const along = (a * a - b * b + reach * reach) / (2 * reach), out = side * Math.sqrt(Math.max(0, a * a - along * along));
    next[middle] = add(j[root], dx * along - dy * out, dy * along + dx * out, r);
    next[joint] = add(j[root], dx * reach, dy * reach, r);
  } else if (above) {
    const [dx, dy] = diff(j[above], to, r), l = Math.hypot(dx, dy) || 1e-6, keep = distance(j[above], j[joint], r);
    next[joint] = add(j[above], (dx / l) * keep, (dy / l) * keep, r);
    const end = s.next[joint];
    if (end) next[end] = [j[end][0] + next[joint][0] - j[joint][0], j[end][1] + next[joint][1] - j[joint][1]];
  } else {
    for (const n of s.joints) next[n] = [j[n][0] + to[0] - j[joint][0], j[n][1] + to[1] - j[joint][1]];
  }
  return fits(next) ? next : j;
}

export const mirror = <J extends string>(s: Skeleton<J>, j: Record<J, XY>): Record<J, XY> => each(s, (n) => { const o = j[s.twin(n)]; return [1 - o[0], o[1]]; });

/** Shifts the figure so that the joints and the drawn head are inside the picture. */
export function keep<J extends string>(s: Skeleton<J>, j: Record<J, XY>, p: Proportion): Record<J, XY> {
  const r = s.radius(j, p), [hx, hy] = j["head" as J], all = Object.values<XY>(j);
  const shift = (values: number[]) => { const low = Math.min(...values); return low < 0 ? -low : Math.min(0, 1 - Math.max(...values)); };
  const x = shift([...all.map((v) => v[0]), hx - r / s.ratio, hx + r / s.ratio]), y = shift([...all.map((v) => v[1]), hy - r, hy + r]);
  return x || y ? each(s, (n) => [Math.min(1, Math.max(0, j[n][0] + x)), Math.min(1, Math.max(0, j[n][1] + y))]) : j;
}

/** Same pose with another size of head and body, as the stick figure must agree with the words. */
export function resize<J extends string>(s: Skeleton<J>, j: Record<J, XY>, from: Proportion, to: Proportion): Record<J, XY> {
  const k = s.body[to] / s.body[from], [fx, fy] = s.floor;
  const next = each(s, (n) => [fx + (j[n][0] - fx) * k, fy + (j[n][1] - fy) * k]);
  s.head(next, from, to);
  return keep(s, next, to);
}

// body: scale of the figure below the neck. head: neck to face. ring: radius of the drawn head, in such lengths.
const SIZE: Record<Proportion, { body: number; head: number; ring: number }> = {
  natural: { body: 1, head: 0.11, ring: 0.72 }, bighead: { body: 0.76, head: 0.19, ring: 0.72 }, chibi: { body: 0.6, head: 0.25, ring: 0.72 },
  giant: { body: 0.4, head: 0.32, ring: 1 }, // about two thirds, and a bit more: the image model draws it smaller than shown
};
export const HUMAN: Skeleton<Joint> = {
  joints: JOINTS, bones: BONES, handles: HANDLES, limb: LIMB, next: NEXT, above: ABOVE, ratio: 3 / 4, floor: [0.5, 0.93],
  twin: (n) => (n.startsWith("r_") ? n.replace("r_", "l_") : n.replace("l_", "r_")) as Joint,
  radius: (j, p) => distance(j.neck, j.head) * SIZE[p].ring,
  body: { natural: SIZE.natural.body, bighead: SIZE.bighead.body, chibi: SIZE.chibi.body, giant: SIZE.giant.body },
  head: (j, _, to) => {
    const [dx, dy] = diff(j.neck, j.head, 3 / 4), l = Math.hypot(dx, dy) || 1;
    j.head = add(j.neck, (dx / l) * SIZE[to].head, (dy / l) * SIZE[to].head, 3 / 4);
  },
};

const LEGS = { r_hip: [0.44, 0.52], r_knee: [0.43, 0.72], r_ankle: [0.42, 0.92], l_hip: [0.56, 0.52], l_knee: [0.57, 0.72], l_ankle: [0.58, 0.92] } as const;
const TOP = { head: [0.5, 0.15], neck: [0.5, 0.26], r_shoulder: [0.39, 0.27], l_shoulder: [0.61, 0.27] } as const;
const DOWN = { r_elbow: [0.35, 0.41], r_wrist: [0.33, 0.54], l_elbow: [0.65, 0.41], l_wrist: [0.67, 0.54] } as const;
const lower = (o: Record<string, readonly number[]>, by: number) => Object.fromEntries(Object.entries(o).map(([k, [x, y]]) => [k, [x, y! + by]]));
const preset = (stance: Stance, ...parts: object[]) => ({ stance, joints: Object.assign({}, TOP, DOWN, LEGS, ...parts) as Joints });
export const PRESETS = {
  stand: preset("standing"),
  wave: preset("standing", { r_elbow: [0.23, 0.22], r_wrist: [0.2, 0.08] }),
  armsout: preset("standing", { r_elbow: [0.23, 0.27], r_wrist: [0.07, 0.27], l_elbow: [0.77, 0.27], l_wrist: [0.93, 0.27] }),
  hips: preset("standing", { r_elbow: [0.24, 0.38], r_wrist: [0.4, 0.49], l_elbow: [0.76, 0.38], l_wrist: [0.6, 0.49], r_knee: [0.4, 0.72], r_ankle: [0.36, 0.91], l_knee: [0.6, 0.72], l_ankle: [0.64, 0.91] }),
  cheer: preset("standing", { r_elbow: [0.27, 0.19], r_wrist: [0.21, 0.07], l_elbow: [0.73, 0.19], l_wrist: [0.79, 0.07] }),
  walk: preset("walking", { r_elbow: [0.31, 0.4], r_wrist: [0.38, 0.5], l_elbow: [0.68, 0.4], l_wrist: [0.75, 0.51], r_knee: [0.38, 0.71], r_ankle: [0.34, 0.9], l_knee: [0.6, 0.7], l_ankle: [0.63, 0.87] }),
  sit: preset("sitting", lower(TOP, 0.18), { r_elbow: [0.33, 0.58], r_wrist: [0.36, 0.7], l_elbow: [0.67, 0.58], l_wrist: [0.64, 0.7], r_hip: [0.44, 0.7], l_hip: [0.56, 0.7], r_knee: [0.36, 0.76], r_ankle: [0.33, 0.88], l_knee: [0.64, 0.76], l_ankle: [0.67, 0.88] }),
  kneel: preset("kneeling", lower(TOP, 0.16), lower(DOWN, 0.16), { r_hip: [0.44, 0.68], l_hip: [0.56, 0.68], r_knee: [0.42, 0.88], l_knee: [0.58, 0.88], r_ankle: [0.41, 0.93], l_ankle: [0.59, 0.93] }),
  jump: preset("jumping", lower(TOP, -0.03), { r_elbow: [0.26, 0.17], r_wrist: [0.19, 0.06], l_elbow: [0.74, 0.17], l_wrist: [0.81, 0.06], r_hip: [0.44, 0.49], l_hip: [0.56, 0.49], r_knee: [0.34, 0.63], r_ankle: [0.38, 0.79], l_knee: [0.66, 0.63], l_ankle: [0.62, 0.79] }),
};
export type Preset = keyof typeof PRESETS;
export const start = (): Figure => ({ kind: "human", ...PRESETS.stand, clothes: "keep", clothes_text: "", proportions: "natural" });
