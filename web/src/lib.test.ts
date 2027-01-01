import { readFileSync, readdirSync } from "node:fs";
import { expect, test } from "vitest";
import { active, elapsed, requestId } from "./api.ts";
import { dicts, errorText } from "./i18n.ts";

const keys = (o: object, p = ""): string[] => Object.entries(o).flatMap(([k, v]) => (typeof v === "object" ? keys(v, `${p}${k}.`) : [p + k]));

test("both languages have exactly the same texts", () => {
  expect(keys(dicts.en).sort()).toEqual(keys(dicts.sv).sort());
});
test("every error code the server can send has a text", () => {
  const dir = "../server/app";
  const files = (readdirSync(dir, { recursive: true }) as string[]).filter((f) => f.endsWith(".py"));
  const src = files.map((f) => readFileSync(`${dir}/${f}`, "utf8")).join("\n");
  const codes = new Set([...src.matchAll(/AppError\(\s*"([a-z_]+)"/g), ...src.matchAll(/(?:error_code=|\d{3}: )"([a-z_]+)"/g), ...src.matchAll(/(?:Problem\(|code, detail = )"([a-z_]+)"/g), ...src.matchAll(/ValueError\("([a-z_]+)"\)/g)].map((m) => m[1]!));
  codes.delete("request_id_reused"); // cannot happen from this UI
  expect(codes.size).toBeGreaterThan(20);
  expect([...codes].filter((c) => !dicts.sv.err[c])).toEqual([]);
});
test("unknown errors fall back and details are shown where useful", () => {
  expect(errorText(dicts.sv, "zzz")).toBe(dicts.sv.err.internal);
  expect(errorText(dicts.en, "invalid", "depth")).toContain("(depth)");
  expect(errorText(dicts.en, "busy", "x")).not.toContain("x)");
});
test("helpers", () => {
  expect(elapsed(0, 65_400)).toBe("1:05");
  expect(elapsed(10, 0)).toBe("0:00");
  expect(requestId()).toMatch(/^[0-9a-f]{32}$/);
  expect(active({ jobs: [] })).toBe(false);
  expect(active({ jobs: [{ status: "queued" } as never] })).toBe(true);
});
