import { afterEach, expect, test, vi } from "vitest";
import { loadSlicer, slicerQuery } from "./SlicerSettings.tsx";

const own = { walls: "", infill: "", layer: "", supports: "" };
const stored = (text: string | null) => vi.stubGlobal("localStorage", { getItem: () => text });
afterEach(() => vi.unstubAllGlobals());

test("only chosen settings go into the download link", () => {
  expect(slicerQuery(own)).toBe("");
  expect(slicerQuery({ ...own, infill: "0", supports: "0" })).toBe("?infill=0&supports=0");
  expect(slicerQuery({ walls: "3", infill: "15", layer: "0.20", supports: "1" })).toBe("?walls=3&infill=15&layer=0.20&supports=1");
});

test("remembered settings are read back, anything else is the slicer's own", () => {
  stored(JSON.stringify({ walls: "4", infill: "999", layer: 0.2, supports: "0", extra: "1" }));
  expect(loadSlicer()).toEqual({ ...own, walls: "4", supports: "0" });
  for (const text of [null, "{broken", "null", "5", '"x"']) {
    stored(text);
    expect(loadSlicer()).toEqual(own);
  }
});

test("no or blocked storage is tolerated", () => {
  expect(loadSlicer()).toEqual(own); // Node has no usable localStorage
  vi.stubGlobal("localStorage", { getItem: () => { throw new Error("SecurityError"); } });
  expect(loadSlicer()).toEqual(own);
});
