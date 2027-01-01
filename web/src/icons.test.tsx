import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import { DOG_PRESETS, DOG_STANCES } from "./dog.ts";
import { BaseIcon, DogIcon, Icon, PoseIcon } from "./icons.tsx";
import { type Preset, PRESETS } from "./pose.ts";

test("every pose and base has its own icon", () => {
  const poses = (Object.keys(PRESETS) as Preset[]).map((n) => renderToStaticMarkup(<PoseIcon name={n} />));
  const bases = (["none", "round", "square"] as const).map((b) => renderToStaticMarkup(<BaseIcon base={b} />));
  const dogs = DOG_STANCES.map((n) => renderToStaticMarkup(<DogIcon name={n} />));
  expect(Object.keys(DOG_PRESETS)).toEqual([...DOG_STANCES]);
  for (const set of [poses, dogs, bases]) expect(new Set(set).size).toBe(set.length);
  expect([...poses, ...dogs].join("")).not.toContain("NaN");
});
test("icons are decoration: they add nothing to the name of a button", () => {
  const html = renderToStaticMarkup(<button><Icon name="cube" />Skapa</button>);
  expect(html).toContain('aria-hidden="true"');
  expect(html.replace(/<[^>]*>/g, "")).toBe("Skapa");
});
