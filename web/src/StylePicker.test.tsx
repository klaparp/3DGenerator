import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import { dicts } from "./i18n.ts";
import { move, PREVIEWS, StylePicker } from "./StylePicker.tsx";

test("every example picture belongs to a style, and only knitted and custom lack one", () => {
  const styles = Object.keys(dicts.sv.styles);
  expect(Object.keys(PREVIEWS).filter((s) => !styles.includes(s))).toEqual([]);
  expect(styles.filter((s) => !PREVIEWS[s])).toEqual(["knitted", "custom"]);
});
test("keys move in the list and stop at the ends", () => {
  const names = ["Anime", "Lera", "Low-poly"];
  expect(move("ArrowDown", 2, names)).toBe(2);
  expect(move("ArrowUp", 0, names)).toBe(0);
  expect(move("End", 0, names)).toBe(2);
  expect(move("Home", 2, names)).toBe(0);
  expect(move("l", 0, names)).toBe(1);
  expect(move("l", 1, names)).toBe(2); // the same letter again goes on to the next
  expect(move("l", 2, names)).toBe(1);
  expect(move("x", 0, names)).toBeUndefined();
  expect(move("Tab", 0, names)).toBeUndefined();
});
test("closed list shows the chosen style and no picture", () => {
  const html = renderToStaticMarkup(<StylePicker styles={["cartoon3d", "clay"]} value="clay" onChange={() => {}} t={dicts.sv} />);
  expect(html).toContain("Lera");
  expect(html).toContain('aria-expanded="false"');
  expect(html).not.toContain("<img");
});
