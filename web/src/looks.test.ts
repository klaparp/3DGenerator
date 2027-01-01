import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import { dicts } from "./i18n.ts";
import { choose, LOOKS } from "./Looks.tsx";

const read = (name: string) => readFileSync(`../server/app/${name}.py`, "utf8");
const keys = (block: string) => [...block.matchAll(/"([a-z]+)":/g)].map((m) => m[1]);

test("the server knows the same face and body choices", () => {
  const source = read("styles").split("\nLOOKS = {")[1]!.split("\n}")[0]!;
  const names = [...source.matchAll(/^ {4}"([a-z]+)":/gm)].map((m) => m[1]);
  expect(names).toEqual(Object.keys(LOOKS));
  for (const [name, values] of Object.entries(LOOKS)) {
    const block = name === "build" ? read("pose").split("BUILDS = {")[1]! : source.split(`"${name}": {`)[1]!;
    expect(keys(block.split("}")[0]!), name).toEqual([...values]);
  }
});
test("every choice has a text in both languages", () => {
  for (const t of Object.values(dicts))
    for (const [name, values] of Object.entries(LOOKS)) expect(Object.keys(t.looks.options[name as keyof typeof LOOKS]), name).toEqual([...values]);
});
test("only what differs from the picture is kept", () => {
  const female = choose({}, "sex", "female");
  expect(female).toEqual({ sex: "female" });
  expect(choose(female, "sex", "keep")).toEqual({});
});
