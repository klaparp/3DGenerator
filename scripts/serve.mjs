// Starts the app (and the free fake AI server) on temporary ports and a temporary data folder. Used by e2e and demo.
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const up = async (url) => { for (let i = 0; i < 150; i++) { try { if ((await fetch(url)).status < 500) return; } catch {} await new Promise((r) => setTimeout(r, 100)); } throw new Error(`${url} did not start`); };
/** The real portable program with a newer release on offer (server/tests/update_stand.py). */
export async function stand(port) {
  const kid = spawn(join(process.cwd(), "server", ".venv", "bin", "python"), ["-m", "tests.update_stand", String(port)], { cwd: "server", stdio: ["ignore", "ignore", "inherit"] });
  await up(`http://127.0.0.1:${port}/api/health`);
  return { url: `http://127.0.0.1:${port}`, stop: () => new Promise((r) => { kid.on("close", r); kid.kill("SIGTERM"); }) };
}
/** ai: false = no AI, true = fake AI with key, "nokey" = fake AI that waits for a key from the UI. */
export async function serve({ port, ai, local }) {
  const data = mkdtempSync(join(tmpdir(), "3dgen-"));
  const env = { ...process.env, DATA_DIR: data, POLL_SECONDS: "0.7" };
  for (const k of ["XAI_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "HF_TOKEN", "OPENROUTER_API_KEY", "OPENROUTER_URL", "LOCAL_IMAGE_URL", "LOCAL_IMAGE_MODEL", "LOCAL_3D", "LOCAL_3D_WORKER", "LOCAL_CARTOON_WORKER"]) delete env[k];
  // "small" = a card that can make 3D models but not cartoon pictures: the server then offers no local cartoon
  if (local === "small") env.LOCAL_3D_WORKER = "tests.fake_local3d";
  else if (local) Object.assign(env, { LOCAL_3D_WORKER: "tests.fake_local3d", LOCAL_CARTOON_WORKER: "tests.fake_cartoon" }); // the worker runs in server/
  const kids = [];
  const run = (args, e) => kids.push(spawn(join("server", ".venv", "bin", "python"), args, { env: { ...e, PYTHONPATH: "server" }, stdio: ["ignore", "ignore", "inherit"] }));
  if (ai) {
    run(["-m", "tests.fake_openrouter", String(port + 1)], env);
    Object.assign(env, { OPENROUTER_API_KEY: "sk-or-test-SECRET", OPENROUTER_URL: `http://127.0.0.1:${port + 1}/api`, LOCAL_IMAGE_URL: `http://127.0.0.1:${port + 1}/v1`, LOCAL_IMAGE_MODEL: "fake-local" });
    const fake = `http://127.0.0.1:${port + 1}`;
    Object.assign(env, { XAI_URL: `${fake}/xai`, CLOUDFLARE_URL: `${fake}/cf`, HF_URL: `${fake}/hf`, HF_WORKER: "tests.fake_hf" });
    if (ai === "nokey") delete env.OPENROUTER_API_KEY;
    await up(`http://127.0.0.1:${port + 1}/api/alpha/3d/models`);
  }
  run(["-m", "uvicorn", "--factory", "app.main:create_app", "--host", "127.0.0.1", "--port", String(port), "--log-level", "warning"], env);
  await up(`http://127.0.0.1:${port}/api/health`);
  return { url: `http://127.0.0.1:${port}`, stop: async () => {
    await Promise.all(kids.map((k) => new Promise((r) => { k.on("close", r); k.kill("SIGTERM"); setTimeout(() => k.kill("SIGKILL"), 4000).unref(); })));
    rmSync(data, { recursive: true, force: true });
  } };
}
