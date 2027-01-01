import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import { dog, DOG_BUILDS, DOG_CLOTHES, DOG_HEADS, DOG_JOINTS, DOG_PRESETS, DOG_STANCES, type DogJoints, pose, shape, startDog } from "./dog.ts";
import { dicts } from "./i18n.ts";
import { DOG_LOOKS } from "./Looks.tsx";
import { distance, mirror, move, PROPORTIONS, resize } from "./pose.ts";

const lengths = (j: DogJoints, ratio: number) => dog("standing").bones.map(([a, b]) => distance(j[a], j[b], ratio));
const close = (a: DogJoints, b: DogJoints) => DOG_JOINTS.forEach((n) => a[n].forEach((v, i) => expect(v, n).toBeCloseTo(b[n][i]!, 6)));
/** Every joint and the whole head are in the picture. */
const inPicture = (j: DogJoints, stance: (typeof DOG_STANCES)[number], size: (typeof PROPORTIONS)[number], label: string) => {
  const s = dog(stance), r = s.radius(j, size), [x, y] = j.head;
  for (const [a, b] of Object.values(j)) for (const v of [a, b]) expect(v >= 0 && v <= 1, label).toBe(true);
  for (const v of [x - r / s.ratio, x + r / s.ratio, y - r, y + r]) expect(v >= -1e-9 && v <= 1 + 1e-9, label).toBe(true);
};

test("every preset is in the picture with every body and every head", () => {
  for (const name of DOG_STANCES) for (const build of DOG_BUILDS) for (const size of PROPORTIONS) inPicture(pose(name, build, size), name, size, `${name} ${build} ${size}`);
});
test("the natural presets are the drawn ones, and stand on the same ground", () => {
  for (const name of DOG_STANCES) close(pose(name, "keep", "natural"), DOG_PRESETS[name].joints);
  for (const name of ["standing", "sitting"] as const) for (const n of ["nf_paw", "ff_paw", "nh_paw", "fh_paw"] as const) expect(DOG_PRESETS[name].joints[n][1]).toBe(0.9);
});
test("whatever is dragged wherever, no bone changes length and nothing leaves the picture", () => {
  let x = 7;
  const random = () => (x = (x * 16807) % 2147483647) / 2147483647;
  for (const name of DOG_STANCES) {
    const s = dog(name);
    let j = pose(name, "keep", "natural");
    const before = lengths(j, s.ratio);
    for (let i = 0; i < 400; i++) j = move(s, j, s.handles[Math.floor(random() * s.handles.length)]!, [random() * 1.4 - 0.2, random() * 1.4 - 0.2]);
    for (const p of Object.values(j)) expect(p.every((v) => v >= 0 && v <= 1)).toBe(true);
    lengths(j, s.ratio).forEach((l, i) => expect(l).toBeCloseTo(before[i]!, 6));
  }
});
test("a paw goes where it is dragged, the neck moves all of the dog", () => {
  const s = dog("standing"), j = DOG_PRESETS.standing.joints;
  const paw = move(s, j, "nf_paw", [0.25, 0.75]);
  expect(paw.nf_paw[0]).toBeCloseTo(0.25);
  expect(paw.nf_paw[1]).toBeCloseTo(0.75);
  expect(paw.ff_paw).toEqual(j.ff_paw);
  const all = move(s, j, "neck", [0.4, 0.43]);
  for (const n of DOG_JOINTS) expect(all[n][0] - j[n][0]).toBeCloseTo(0.04);
});
test("mirroring turns the dog round, the near legs stay near, and twice is the same", () => {
  const s = dog("sitting"), j = DOG_PRESETS.sitting.joints, turned = mirror(s, j);
  expect(turned.nose[0]).toBeGreaterThan(turned.rump[0]);
  expect(turned.nf_paw).toEqual([1 - j.nf_paw[0], j.nf_paw[1]]);
  close(mirror(s, turned), j);
});
test("short legs: the paws stay, the legs are shorter, the back is as long, and it can be undone", () => {
  for (const name of DOG_STANCES) {
    const s = dog(name), j = DOG_PRESETS[name].joints, low = shape(j, name, "keep", "short", "natural");
    expect(distance(low.nf_mid, low.nf_paw, s.ratio)).toBeCloseTo(0.55 * distance(j.nf_mid, j.nf_paw, s.ratio), 6);
    expect(distance(low.neck, low.rump, s.ratio)).toBeCloseTo(distance(j.neck, j.rump, s.ratio), 6);
    close(shape(low, name, "short", "keep", "natural"), j);
  }
  expect(shape(DOG_PRESETS.standing.joints, "standing", "keep", "short", "natural").nh_paw[1]).toBeCloseTo(0.9);
  expect(shape(DOG_PRESETS.standing.joints, "standing", "keep", "muscular", "natural")).toBe(DOG_PRESETS.standing.joints);
});
test("a larger head is a larger disc, and back to natural gives the same bones", () => {
  const s = dog("standing"), j = startDog().joints, big = resize(s, j, "natural", "giant");
  expect(s.radius(big, "giant") / distance(big.neck, big.rump, s.ratio)).toBeCloseTo(0.5);
  lengths(resize(s, big, "giant", "natural"), s.ratio).forEach((l, i) => expect(l).toBeCloseTo(lengths(j, s.ratio)[i]!, 6));
});
test("the server knows the same joints, stances, clothes, bodies, heads and looks", () => {
  const source = readFileSync("../server/app/dog.py", "utf8"), styles = readFileSync("../server/app/styles.py", "utf8");
  const block = (name: string) => source.split(`\n${name} = {`)[1]!.split("}\n")[0]!;
  const keys = (text: string) => [...text.matchAll(/(?:^ {4}|[{,] ?)"([a-z]+)":/gm)].map((m) => m[1]);
  expect(keys(block("STANCES"))).toEqual([...DOG_STANCES]);
  expect(keys(block("CLOTHES"))).toEqual([...DOG_CLOTHES]);
  expect(keys(block("BUILDS"))).toEqual([...DOG_BUILDS]);
  expect(Object.fromEntries([...block("HEADS").matchAll(/"([a-z]+)": ([\d.]+)/g)].map((m) => [m[1], Number(m[2])]))).toEqual(DOG_HEADS);
  expect(source).toContain('LEGS = ("nf", "ff", "nh", "fh")');
  expect(source).toContain('JOINTS = ("nose", "head", "neck", "rump", "tail", *(f"{leg}_{part}" for leg in LEGS for part in ("top", "mid", "paw")))');
  expect(DOG_JOINTS).toHaveLength(17);
  const looks = styles.split("\nDOG_LOOKS = {")[1]!.split("\n}")[0]!;
  expect([...looks.matchAll(/^ {4}"([a-z]+)":/gm)].map((m) => m[1])).toEqual(Object.keys(DOG_LOOKS));
  for (const [name, values] of Object.entries(DOG_LOOKS)) if (name !== "eyes") expect([...looks.split(`"${name}": {`)[1]!.split("}")[0]!.matchAll(/"([a-z]+)":/g)].map((m) => m[1]), name).toEqual([...values]);
});
test("every dog choice has a text in both languages", () => {
  for (const t of Object.values(dicts)) {
    for (const [name, values] of Object.entries(DOG_LOOKS)) expect(Object.keys(t.dog.looks.options[name as keyof typeof DOG_LOOKS]), name).toEqual([...values]);
    for (const [texts, ids] of [[t.dog.presets, DOG_STANCES], [t.dog.stances, DOG_STANCES], [t.dog.builds, DOG_BUILDS], [t.dog.wardrobe, DOG_CLOTHES]] as const) expect(Object.keys(texts)).toEqual([...ids]);
    expect(Object.keys(t.dog.joints).sort()).toEqual([...dog("standing").handles].sort());
  }
});
