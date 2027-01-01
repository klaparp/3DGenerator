#!/usr/bin/env node
// Runs lint, typecheck and all unit tests at the same time. Output is printed for failures only.
import { spawn } from "node:child_process";
const steps = { lint: "pnpm -s lint", typecheck: "pnpm -s typecheck", web: "pnpm -s test:web", mesh: "cd server && uv run pytest -q tests/test_mesh.py", local: "cd server && uv run pytest -q tests/test_local3d.py", server: "cd server && uv run pytest -q --ignore=tests/test_mesh.py --ignore=tests/test_local3d.py" };
const results = await Promise.all(Object.entries(steps).map(([name, cmd]) => new Promise((done) => {
  const t = Date.now();
  const p = spawn(cmd, { shell: true, env: { ...process.env, FORCE_COLOR: "0" } });
  let out = "";
  p.stdout.on("data", (d) => (out += d)); p.stderr.on("data", (d) => (out += d));
  p.on("close", (code) => {
    const summary = out.match(/^.*\b\d+ (?:passed|failed).*$/gm)?.at(-1)?.trim() ?? "";
    console.log(`${code ? "FAIL" : "ok  "} ${name} ${((Date.now() - t) / 1000).toFixed(1)} s ${summary}`);
    if (code) console.log(out.slice(-6000));
    done(code);
  });
})));
process.exit(results.some(Boolean) ? 1 : 0);
