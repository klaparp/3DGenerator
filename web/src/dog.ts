/** The dog: seen from the side, nose to the left, in a 4:3 drawing area (3:4 when begging). Legs are n(ear)/f(ar) and
 *  f(ront)/h(ind). The names match server/app/dog.py. */
import { distance, keep, type Proportion, resize, type Skeleton, type XY } from "./pose.ts";

const LEGS = ["nf", "ff", "nh", "fh"] as const;
type Leg = (typeof LEGS)[number];
type Part = `${Leg}_${"top" | "mid" | "paw"}`;
export type DogJoint = "nose" | "head" | "neck" | "rump" | "tail" | Part;
export type DogJoints = Record<DogJoint, XY>;
export const DOG_JOINTS: readonly DogJoint[] = ["nose", "head", "neck", "rump", "tail", ...LEGS.flatMap((l) => [`${l}_top`, `${l}_mid`, `${l}_paw`] as DogJoint[])];
export const DOG_STANCES = ["standing", "sitting", "lying", "walking", "running", "begging", "paw", "playing"] as const;
export type DogStance = (typeof DOG_STANCES)[number];
export const DOG_CLOTHES = ["keep", "none", "collar", "scarf", "blanket", "cape", "custom"] as const;
export const DOG_BUILDS = ["keep", "slim", "muscular", "round", "short", "puppy"] as const;
export type DogBuild = (typeof DOG_BUILDS)[number];
export type DogFigure = { kind: "dog"; joints: DogJoints; stance: DogStance; clothes: (typeof DOG_CLOTHES)[number]; clothes_text: string; proportions: Proportion; build: DogBuild };

/** Diameter of the head in body lengths (neck to rump); HEADS in server/app/dog.py. */
export const DOG_HEADS: Record<Proportion, number> = { natural: 0.42, bighead: 0.55, chibi: 0.75, giant: 1 };
// body: scale of the dog. away: neck to head, and nose: head to nose, so that a large head leaves the chest visible.
const SIZE: Record<Proportion, { body: number; away: number; nose: number }> = {
  natural: { body: 1, away: 1, nose: 1 }, bighead: { body: 0.92, away: 1.1, nose: 1.15 }, chibi: { body: 0.8, away: 1.25, nose: 1.4 }, giant: { body: 0.68, away: 1.45, nose: 1.7 },
};

const root = (leg: Leg): DogJoint => (leg[1] === "f" ? "neck" : "rump");
const chain = (leg: Leg): DogJoint[] => [root(leg), `${leg}_top`, `${leg}_mid`, `${leg}_paw`];
/** Far legs first, so that the near ones lie on top. */
const BONES: [DogJoint, DogJoint][] = [
  ...(["ff", "fh", "nf", "nh"] as const).flatMap((l) => chain(l).slice(1).map((n, i): [DogJoint, DogJoint] => [chain(l)[i]!, n])),
  ["rump", "tail"], ["neck", "rump"], ["neck", "head"], ["head", "nose"],
];
/** Dragging the neck moves the whole dog. */
const HANDLES: DogJoint[] = ["neck", "head", "nose", "tail", ...LEGS.flatMap((l) => [`${l}_mid`, `${l}_paw`] as DogJoint[])];
export const isFar = (n: DogJoint) => n.startsWith("f");

const away = (from: XY, to: XY, k: number): XY => [from[0] + (to[0] - from[0]) * k, from[1] + (to[1] - from[1]) * k];
const skeleton = (ratio: number): Skeleton<DogJoint> => {
  const radius = (j: DogJoints, p: Proportion) => (distance(j.neck, j.rump, ratio) * DOG_HEADS[p]) / 2;
  return {
    joints: DOG_JOINTS, bones: BONES, handles: HANDLES, ratio, radius, floor: [0.5, 0.9], twin: (n) => n,
    limb: Object.fromEntries(LEGS.map((l) => [`${l}_paw`, [`${l}_top`, `${l}_mid`]])),
    above: { nose: "head", head: "neck", tail: "rump", ...Object.fromEntries(LEGS.map((l) => [`${l}_mid`, `${l}_top`])) },
    next: { head: "nose", ...Object.fromEntries(LEGS.map((l) => [`${l}_mid`, `${l}_paw`])) },
    body: { natural: SIZE.natural.body, bighead: SIZE.bighead.body, chibi: SIZE.chibi.body, giant: SIZE.giant.body },
    head: (j, from, to) => {
      const head = away(j.neck, j.head, SIZE[to].away / SIZE[from].away), nose = away(j.head, j.nose, SIZE[to].nose / SIZE[from].nose);
      j.nose = [head[0] + nose[0] - j.head[0], head[1] + nose[1] - j.head[1]];
      j.head = head;
    },
  };
};
const WIDE = skeleton(4 / 3), TALL = skeleton(3 / 4);
export const dog = (stance: DogStance) => (stance === "begging" ? TALL : WIDE);

const LEGGY = (b: DogBuild) => (b === "short" ? 0.55 : 1);
/** The legs of another body: a short-legged dog is lower, its paws stay where they were and its back keeps its length. */
export function shape(j: DogJoints, stance: DogStance, from: DogBuild, to: DogBuild, p: Proportion): DogJoints {
  const k = LEGGY(to) / LEGGY(from), s = dog(stance);
  if (k === 1) return j;
  const drop = (a: Leg, b: Leg) => (1 - k) * Math.max(0, Math.max(j[`${a}_paw`][1], j[`${b}_paw`][1]) - j[root(a)][1]); // the lower paw carries
  const neckY = j.neck[1] + drop("nf", "ff"), rumpY = j.rump[1] + drop("nh", "fh"), length = distance(j.neck, j.rump, s.ratio);
  const across = (Math.sign(j.rump[0] - j.neck[0]) || 1) * (Math.sqrt(Math.max(0, length * length - (rumpY - neckY) ** 2)) / s.ratio);
  const middle = (j.neck[0] + j.rump[0]) / 2;
  const next = { ...j, neck: [middle - across / 2, neckY] as XY, rump: [middle + across / 2, rumpY] as XY };
  const follow = (n: DogJoint, of: "neck" | "rump"): XY => [j[n][0] + next[of][0] - j[of][0], j[n][1] + next[of][1] - j[of][1]];
  next.head = follow("head", "neck"); next.nose = follow("nose", "neck"); next.tail = follow("tail", "rump");
  for (const l of LEGS) for (const n of chain(l).slice(1)) { const o = root(l); next[n] = [next[o][0] + (j[n][0] - j[o][0]) * k, next[o][1] + (j[n][1] - j[o][1]) * k]; }
  return keep(s, next, p);
}

type Legs = Record<Leg, [XY, XY, XY]>;
const preset = (stance: DogStance, nose: XY, head: XY, neck: XY, rump: XY, tail: XY, legs: Legs) =>
  ({ stance, joints: { nose, head, neck, rump, tail, ...Object.fromEntries(LEGS.flatMap((l) => ["top", "mid", "paw"].map((n, i) => [`${l}_${n}`, legs[l][i]!]))) } as DogJoints });
export const DOG_PRESETS: Record<DogStance, { stance: DogStance; joints: DogJoints }> = {
  standing: preset("standing", [0.15, 0.31], [0.23, 0.24], [0.36, 0.4], [0.68, 0.42], [0.8, 0.33], {
    nf: [[0.35, 0.5], [0.35, 0.7], [0.34, 0.9]], ff: [[0.38, 0.5], [0.42, 0.69], [0.43, 0.9]], nh: [[0.7, 0.5], [0.74, 0.7], [0.71, 0.9]], fh: [[0.67, 0.5], [0.65, 0.69], [0.62, 0.9]] }),
  sitting: preset("sitting", [0.24, 0.25], [0.33, 0.19], [0.42, 0.4], [0.6, 0.74], [0.74, 0.88], {
    nf: [[0.42, 0.5], [0.4, 0.7], [0.39, 0.9]], ff: [[0.45, 0.5], [0.46, 0.7], [0.46, 0.9]], nh: [[0.6, 0.76], [0.5, 0.74], [0.53, 0.9]], fh: [[0.58, 0.74], [0.48, 0.72], [0.5, 0.9]] }),
  lying: preset("lying", [0.2, 0.47], [0.29, 0.41], [0.4, 0.66], [0.71, 0.76], [0.88, 0.86], {
    nf: [[0.41, 0.76], [0.4, 0.9], [0.21, 0.9]], ff: [[0.44, 0.73], [0.41, 0.82], [0.25, 0.81]], nh: [[0.71, 0.82], [0.78, 0.9], [0.61, 0.9]], fh: [[0.68, 0.74], [0.73, 0.82], [0.57, 0.82]] }),
  walking: preset("walking", [0.15, 0.31], [0.23, 0.24], [0.36, 0.4], [0.68, 0.42], [0.81, 0.3], {
    nf: [[0.33, 0.5], [0.27, 0.69], [0.22, 0.9]], ff: [[0.39, 0.5], [0.44, 0.69], [0.49, 0.86]], nh: [[0.71, 0.5], [0.79, 0.69], [0.8, 0.9]], fh: [[0.66, 0.5], [0.6, 0.69], [0.56, 0.87]] }),
  running: preset("running", [0.1, 0.34], [0.19, 0.29], [0.33, 0.43], [0.65, 0.43], [0.82, 0.35], {
    nf: [[0.31, 0.53], [0.21, 0.65], [0.09, 0.72]], ff: [[0.37, 0.53], [0.32, 0.71], [0.22, 0.83]], nh: [[0.69, 0.51], [0.81, 0.63], [0.93, 0.69]], fh: [[0.64, 0.52], [0.69, 0.71], [0.81, 0.82]] }),
  begging: preset("begging", [0.18, 0.21], [0.35, 0.17], [0.47, 0.34], [0.6, 0.72], [0.86, 0.83], {
    nf: [[0.42, 0.41], [0.31, 0.52], [0.18, 0.46]], ff: [[0.52, 0.45], [0.42, 0.6], [0.28, 0.58]], nh: [[0.56, 0.79], [0.51, 0.9], [0.33, 0.9]], fh: [[0.63, 0.77], [0.61, 0.85], [0.44, 0.84]] }),
  paw: preset("paw", [0.24, 0.25], [0.33, 0.19], [0.42, 0.4], [0.6, 0.74], [0.74, 0.88], {
    nf: [[0.39, 0.49], [0.29, 0.62], [0.18, 0.55]], ff: [[0.45, 0.5], [0.46, 0.7], [0.45, 0.9]], nh: [[0.6, 0.76], [0.5, 0.74], [0.53, 0.9]], fh: [[0.58, 0.74], [0.48, 0.72], [0.5, 0.9]] }),
  playing: preset("playing", [0.11, 0.62], [0.21, 0.56], [0.35, 0.66], [0.64, 0.43], [0.73, 0.22], {
    nf: [[0.35, 0.75], [0.33, 0.9], [0.14, 0.9]], ff: [[0.41, 0.72], [0.41, 0.82], [0.24, 0.82]], nh: [[0.67, 0.51], [0.73, 0.71], [0.7, 0.9]], fh: [[0.62, 0.51], [0.59, 0.69], [0.57, 0.89]] }),
};
/** A preset for the chosen body and size of head. */
export const pose = (name: DogStance, build: DogBuild, proportions: Proportion): DogJoints => {
  const s = dog(name);
  return resize(s, shape(DOG_PRESETS[name].joints, name, "keep", build, "natural"), "natural", proportions);
};
export const startDog = (): DogFigure => ({ kind: "dog", stance: "standing", joints: pose("standing", "keep", "natural"), clothes: "keep", clothes_text: "", proportions: "natural", build: "keep" });
