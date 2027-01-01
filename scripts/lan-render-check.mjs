#!/usr/bin/env node
// Read-only check of a DEPLOYED instance over its real LAN address (localhost hides plain-HTTP problems).
//   pnpm lan:check [url] [--shot out.png]     Blocks and reports every request that is not GET.
import { chromium } from "playwright";
const args = process.argv.slice(2);
const i = args.indexOf("--shot");
const shot = i >= 0 ? args.splice(i, 2)[1] : undefined;
const url = args[0] ?? "http://192.168.1.50:3300";
const problems = [];
const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await page.route("**/*", (r) => (r.request().method() === "GET" ? r.continue() : (problems.push(`blocked ${r.request().method()}`), r.abort())));
  page.on("pageerror", (e) => problems.push(e.message));
  page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
  page.on("response", (r) => r.status() >= 400 && problems.push(`HTTP ${r.status()} ${new URL(r.url()).pathname}`));
  await page.goto(url, { timeout: 15_000 });
  await page.getByText("Släpp en bild här").waitFor({ timeout: 15_000 });
  await page.waitForTimeout(500);
  if (shot) await page.screenshot({ path: shot, fullPage: true });
} catch (e) { problems.push(String(e)); }
await browser.close();
if (problems.length) { console.error("LAN CHECK FAILED\n" + [...new Set(problems)].join("\n")); process.exit(1); }
console.log(`LAN CHECK PASSED ${url}`);
