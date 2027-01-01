import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import { BONES, CLOTHES, distance, fits, HANDLES, HUMAN, type Joint, JOINTS, type Joints, mirror, move, PRESETS, PROPORTIONS, resize, STANCES } from "./pose.ts";

const lengths = (j: Joints) => BONES.map(([a, b]) => distance(j[a], j[b]));

test("whatever is dragged wherever, no bone changes length and nothing leaves the picture", () => {
  let x = 7;
  const random = () => (x = (x * 16807) % 2147483647) / 2147483647;
  for (const { joints } of Object.values(PRESETS)) {
    let j = joints;
    const before = lengths(j);
    for (let i = 0; i < 400; i++) {
      j = move(HUMAN, j, HANDLES[Math.floor(random() * HANDLES.length)]!, [random() * 1.4 - 0.2, random() * 1.4 - 0.2]);
      expect(fits(j)).toBe(true);
    }
    lengths(j).forEach((l, i) => expect(l).toBeCloseTo(before[i]!, 6));
  }
});
test("a hand goes where it is dragged when the arm is long enough", () => {
  const j = move(HUMAN, PRESETS.stand.joints, "r_wrist", [0.28, 0.2]);
  expect(j.r_wrist[0]).toBeCloseTo(0.28);
  expect(j.r_wrist[1]).toBeCloseTo(0.2);
  expect(j.l_wrist).toEqual(PRESETS.stand.joints.l_wrist);
});
test("mirroring twice gives the same pose", () => {
  const twice = mirror(HUMAN, mirror(HUMAN, PRESETS.wave.joints));
  for (const n of JOINTS) twice[n].forEach((v, i) => expect(v).toBeCloseTo(PRESETS.wave.joints[n][i]!));
  expect(mirror(HUMAN, PRESETS.wave.joints).l_wrist[1]).toBe(PRESETS.wave.joints.r_wrist[1]);
});
test("every pose fits with every body", () => {
  for (const p of Object.values(PRESETS)) for (const b of PROPORTIONS) expect(fits(resize(HUMAN, p.joints, "natural", b)), b).toBe(true);
});
test("the extra large head is two thirds of the figure and stays in the picture", () => {
  for (const [name, p] of Object.entries(PRESETS)) {
    const j = resize(HUMAN, p.joints, "natural", "giant");
    const top = j.head[1] - HUMAN.radius(j, "giant");
    expect(top, name).toBeGreaterThanOrEqual(-1e-9);
    if (name !== "stand") continue;
    const floor = Math.max(j.r_ankle[1], j.l_ankle[1]);
    expect((2 * HUMAN.radius(j, "giant")) / (floor - top)).toBeCloseTo(2 / 3, 1);
    expect(2 * HUMAN.radius(j, "giant")).toBeGreaterThan(distance(j.r_shoulder, j.l_shoulder) * 3);
  }
});
test("the server knows the same joints, stances, clothes and bodies", () => {
  const source = readFileSync("../server/app/pose.py", "utf8");
  const names = (list: string, end: string) => [...source.split(`${list} = `)[1]!.split(end)[0]!.matchAll(/^\s+"([a-z_]+)":|"([a-z]_?[a-z]+)"(?=[,)])/gm)].map((m) => m[1] ?? m[2]);
  expect(names("STANCES", "\n}")).toEqual([...STANCES]);
  expect(names("CLOTHES", "\n}")).toEqual([...CLOTHES]);
  expect(names("PROPORTIONS", "\n}")).toEqual([...PROPORTIONS, "strong", "round"]); // old keys: accepted, not offered
  expect(names("JOINTS", "\n}").slice(0, 14)).toEqual([...JOINTS] as Joint[]);
});
