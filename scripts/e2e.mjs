#!/usr/bin/env node
// Browser test of the real UI against the real server with a fake AI provider. Needs `pnpm build` first.
//   pnpm e2e     E2E_SHOTS=<dir> saves screenshots, E2E_PORT changes the ports used (default 3380 and up)
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "playwright";
import { serve, stand } from "./serve.mjs";

const port = Number(process.env.E2E_PORT ?? 3380);
const shots = process.env.E2E_SHOTS;
const [full, plain, portable, small, old, browser] = await Promise.all([serve({ port, ai: "nokey" }), serve({ port: port + 5, ai: false }), serve({ port: port + 10, ai: false, local: true }), serve({ port: port + 30, ai: false, local: "small" }), stand(port + 15), chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] })]);
const problems = [];
const step = (m) => console.log(`ok ${m}`);

async function open(url, options, expected = /status of 4\d\d/) {
  const ctx = await browser.newContext({ acceptDownloads: true, ...options });
  const page = await ctx.newPage();
  page.setDefaultTimeout(30_000);
  page.on("pageerror", (e) => problems.push(`page error: ${e.message}`));
  page.on("console", (m) => { if (m.type() === "error" && !expected.test(m.text())) problems.push(`console: ${m.text()}`); });
  await page.goto(url);
  return page;
}
const noOverflow = async (page, where) => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `horizontal scroll: ${where}`);
const save = async (page, name) => { if (shots) await page.screenshot({ path: join(shots, name), fullPage: true }); };
const picture = async (page) => Buffer.from(await page.evaluate(() => {
  const c = document.createElement("canvas"); c.width = 500; c.height = 600; const g = c.getContext("2d");
  g.fillStyle = "#cde"; g.fillRect(0, 0, 500, 600); g.fillStyle = "#a63"; g.beginPath(); g.arc(250, 250, 150, 0, 7); g.fill(); g.fillRect(180, 350, 140, 200);
  return c.toDataURL("image/png").split(",")[1];
}), "base64");

const PAINTED = "#E11D48"; // the own colour the painting page suggests
/** Opens the painting page of the shown version, paints a stroke, saves, and returns the new version. */
async function paint(page, stroke, name) {
  await page.getByRole("link", { name: "Färglägg modellen" }).click();
  await page.locator("[data-painter=ready]").waitFor();
  const save_ = page.getByRole("button", { name: "Spara som ny version" }), undo = page.getByRole("button", { name: "Ångra" });
  assert.ok(await save_.isDisabled());
  await page.getByText("Måla något först.").waitFor();
  await page.getByRole("button", { name: "Lägg till färg" }).click();
  assert.equal(await page.getByRole("button", { name: `Färg ${PAINTED}` }).getAttribute("aria-pressed"), "true");
  const canvas = page.locator("[data-painter] canvas");
  await canvas.scrollIntoViewIfNeeded();
  const b = await canvas.boundingBox(), at = [b.x + b.width / 2, b.y + b.height / 2];
  await stroke(...at);
  await page.getByText("Inget är sparat än.").waitFor();
  await undo.click(); // the whole stroke is one step
  assert.ok(await undo.isDisabled() && await save_.isDisabled());
  await page.getByRole("button", { name: "Gör om" }).click();
  await noOverflow(page, `painting ${name}`);
  await save(page, `paint-${name}.png`);
  let asked = "";
  page.once("dialog", (d) => { asked = d.message(); void d.dismiss(); });
  await page.getByRole("link", { name: "Tillbaka till projektet" }).click();
  await page.waitForFunction(() => location.hash.startsWith("#/paint/"));
  assert.match(asked, /inte sparad/);
  const project = () => page.evaluate(async () => (await fetch(`/api/projects/${location.hash.split("/")[2]}`)).json());
  const before = (await project()).prints.length;
  await save_.click();
  await page.getByRole("heading", { name: "4. Granska och ladda ner" }).waitFor();
  await page.locator("[data-viewer=ready]").waitFor();
  const { prints } = await project();
  assert.equal(prints.length, before + 1);
  assert.ok(prints[0].stats.colours.some((c) => c.painted && c.hex === PAINTED && c.share > 0));
  await page.getByText("målad för hand").waitFor();
  const [d] = await Promise.all([page.waitForEvent("download"), page.getByRole("link", { name: /^3MF/ }).click()]);
  assert.ok(readFileSync(await d.path()).length > 10_000);
  await noOverflow(page, `painted version ${name}`);
  await save(page, `painted-${name}.png`);
  return prints[0];
}

async function desktop() {
  const page = await open(full.url, { viewport: { width: 1280, height: 900 } });
  await page.getByText("Inga projekt än").waitFor();
  await page.getByRole("link", { name: "Inställningar" }).click();
  await page.getByText("Ingen nyckel inlagd").waitFor();
  const key = page.getByLabel("Klistra in ny nyckel");
  assert.equal(await key.getAttribute("type"), "password");
  await key.fill("sk-or-v1-wrong-key");
  await page.getByRole("button", { name: "Kontrollera och spara" }).click();
  await page.getByRole("alert").filter({ hasText: "godkänner inte nyckeln" }).waitFor();
  await key.fill("sk-or-test-SECRET");
  await page.getByRole("button", { name: "Kontrollera och spara" }).click();
  await page.getByText("Nyckeln fungerar och är sparad").waitFor();
  await page.getByText("…CRET").waitFor();
  assert.equal(await key.inputValue(), "");
  assert.ok(!(await page.content()).includes("sk-or-test-SECRET"));
  await noOverflow(page, "settings");
  await save(page, "settings.png");
  step("the key is checked, saved and never shown again");
  await page.getByRole("link", { name: "Alla projekt" }).click();
  await page.getByText(/^3D Generator v\d+\.\d+\.\d+$/).waitFor();
  const file = page.locator("input[type=file]");
  await file.setInputFiles({ name: "x.png", mimeType: "image/png", buffer: Buffer.from("not a picture") });
  await page.getByRole("alert").filter({ hasText: "inte en giltig" }).waitFor();
  step("a broken file is refused in plain words");

  await file.setInputFiles({ name: "Min <b>katt</b>.png", mimeType: "image/png", buffer: await picture(page) });
  await page.getByRole("heading", { name: "Min <b>katt</b>" }).waitFor();
  step("upload opens the project and shows its name as plain text");

  await page.getByRole("button", { name: "Gör tecknad bild" }).click();
  const variant = page.getByRole("button", { name: "3D-tecknat" });
  await variant.waitFor();
  assert.equal(await variant.getAttribute("aria-pressed"), "true");
  step("cartoon variant arrives and is selected");
  await page.getByLabel("Bildtjänst").selectOption("local");
  const style = page.getByRole("combobox", { name: "Stil", exact: true });
  const example = page.locator("[data-preview]"), option = (name) => page.getByRole("option", { name, exact: true });
  await style.click();
  for (const [name, id] of [["Anime", "anime"], ["Byggklotsfigur", "brick"], ["Snidat trä", "wood"]]) {
    await option(name).hover();
    assert.equal(await example.getAttribute("data-preview"), id);
    await example.locator("img").evaluate((i) => i.decode()); // rejects when the picture is broken
  }
  await noOverflow(page, "style list");
  await save(page, "styles.png");
  await page.setViewportSize({ width: 360, height: 740 });
  await noOverflow(page, "style list on a phone");
  await save(page, "styles-phone.png");
  await page.setViewportSize({ width: 1280, height: 900 });
  await option("Virkad docka").hover();
  assert.equal(await example.count(), 0);
  await page.keyboard.press("Escape");
  assert.equal(await page.getByRole("listbox").count(), 0);
  assert.equal(await style.innerText().then((s) => s.includes("3D-tecknat")), true);
  await page.keyboard.press("Enter"); await page.keyboard.press("ArrowDown");
  assert.equal(await example.getAttribute("data-preview"), "toy");
  await option("Lera").click();
  assert.ok((await style.innerText()).includes("Lera"));
  step("the style list shows an example picture for the pointed-at style, by mouse and keyboard");
  await page.getByRole("button", { name: "Skapa en ny variant" }).click();
  await page.getByRole("button", { name: "Lera" }).waitFor();
  step("LAN image server works from the UI");

  const models = () => page.evaluate(async () => (await (await fetch("/api/config")).json()).models_today);
  let text = "";
  page.once("dialog", (d) => { text = d.message(); void d.dismiss(); });
  await page.getByRole("button", { name: "Skapa 3D-modell" }).click();
  assert.match(text, /1\.30 USD/);
  assert.equal(await models(), 0);
  step("the price is confirmed first, and Cancel orders nothing");
  page.once("dialog", (d) => d.accept());
  await page.getByRole("button", { name: "Skapa 3D-modell" }).click();
  await page.getByRole("status").filter({ hasText: "3D-modell" }).waitFor();
  await page.getByText("Tät, redo för slicer").waitFor();
  assert.equal(await models(), 1);
  await page.locator("[data-viewer=ready]").waitFor();
  const coloured = await page.evaluate(async () => {
    await new Promise((r) => requestAnimationFrame(r));
    return document.querySelector("canvas").toDataURL().length;
  });
  assert.ok(coloured > 1000);
  step("AI model becomes a solid print version in the 3D view");
  await save(page, "desktop.png");

  await page.getByText("Bambu Studio, med dina färger").waitFor();
  const first = page.getByLabel("Färg 1", { exact: true });
  await first.fill("#00aa55");
  await page.getByText("#00AA55").waitFor();
  assert.equal(await page.getByLabel("Färgval").inputValue(), "clean");
  await noOverflow(page, "colours");
  await page.getByLabel("Största mått (mm)").fill("60");
  await page.getByRole("radio", { name: "Rund" }).check();
  await page.getByLabel("Pelare upp till figuren").check();
  await page.getByLabel("Text på basen").fill("VINNARE");
  await page.getByRole("button", { name: "Uppdatera modellen" }).click();
  await page.getByLabel("Version").waitFor();
  await page.getByText(/× 60\.0 mm/).waitFor();
  assert.equal(await page.getByLabel("Färg 1", { exact: true }).inputValue(), "#00aa55");
  assert.ok(await page.getByLabel("Pelare upp till figuren").isChecked()); // remembered by the new version
  step("new size, base plate, a label and a replaced colour give a new version");
  for (const [f, magic] of [["3MF", "PK"], ["STL", ""], ["OBJ", "# 3D"], ["GLB", "glTF"]]) {
    const [d] = await Promise.all([page.waitForEvent("download"), page.getByRole("link", { name: new RegExp(`^${f}`) }).click()]);
    const data = readFileSync(await d.path());
    assert.ok(data.length > 10_000 && data.toString("latin1", 0, 4).startsWith(magic), f);
    assert.match(d.suggestedFilename(), new RegExp(`_60mm\\.${f.toLowerCase()}$`));
  }
  step("all four formats download");
  for (const [name, value] of [[/^Antal väggar/, "3"], [/^Fyllnad/, "15"], [/^Lagerhöjd/, "0.12"], [/^Stöd/, "1"]]) await page.getByLabel(name).selectOption(value);
  const download3mf = async () => {
    const [d] = await Promise.all([page.waitForEvent("download"), page.getByRole("link", { name: /^3MF/ }).click()]);
    assert.match(d.suggestedFilename(), /_60mm\.3mf$/);
    const list = "import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); assert z.testzip() is None; n = 'Metadata/model_settings.config'; print(z.read(n).decode() + ' painted' * (b'paint_color=' in z.read('3D/3dmodel.model')) if n in z.namelist() else '')";
    return execFileSync("python3", ["-I", "-c", list, await d.path()], { encoding: "utf8" });
  };
  const config = await download3mf();
  for (const [key, value] of [["wall_loops", "3"], ["sparse_infill_density", "15%"], ["layer_height", "0.12"], ["enable_support", "1"]]) assert.ok(config.includes(`key="${key}" value="${value}"`), key);
  assert.ok(config.includes(" painted"), "colours as filaments");
  await page.reload();
  assert.equal(await page.getByLabel(/^Lagerhöjd/).inputValue(), "0.12");
  await noOverflow(page, "print settings");
  await page.setViewportSize({ width: 360, height: 740 });
  await noOverflow(page, "print settings on a phone");
  await save(page, "slicer-phone.png");
  await page.setViewportSize({ width: 1280, height: 900 });
  for (const name of [/^Antal väggar/, /^Fyllnad/, /^Lagerhöjd/, /^Stöd/]) await page.getByLabel(name).selectOption("");
  assert.equal((await download3mf()).trim(), "");
  step("print settings are remembered and travel in the 3MF only when chosen");
  const painted = await paint(page, async (x, y) => {
    await page.mouse.move(x - 5, y - 60); await page.mouse.down(); await page.mouse.move(x + 5, y + 40, { steps: 4 }); await page.mouse.up();
    await page.mouse.move(x, y); await page.mouse.down({ button: "right" }); await page.mouse.move(x + 60, y, { steps: 3 }); await page.mouse.up({ button: "right" }); // turns, does not paint
  }, "desktop");
  assert.deepEqual(painted.stats.colours.map((c) => !!c.painted).filter(Boolean).length, 1);
  assert.equal(painted.stats.colours[0].hex, "#00AA55"); // the replaced filament keeps its number
  await page.getByLabel("Största mått (mm)").fill("70");
  await page.getByRole("radio", { name: "Ingen", exact: true }).check();
  await page.getByRole("button", { name: "Uppdatera modellen" }).click();
  await page.getByText(/× 70\.0 mm/).waitFor();
  await page.getByText("målad för hand").waitFor();
  step("a painted stroke becomes a new version and stays when size and base change");
  await page.getByRole("button", { name: "English" }).click();
  await page.getByText("Solid, ready for the slicer").waitFor();
  await noOverflow(page, "desktop");
  await page.reload();
  await page.getByRole("heading", { name: "4. Review and download" }).waitFor();
  step("language is switched and remembered");
  await page.getByRole("link", { name: "All projects" }).click();
  page.once("dialog", (d) => d.accept());
  await page.getByRole("button", { name: /^Delete/ }).click();
  await page.getByText("No projects yet").waitFor();
  assert.equal(await models(), 1);
  step("deleting a project keeps today's count");
}

/** After desktop(): the OpenRouter key is in place, the others are added here. */
async function cloud() {
  const page = await open(full.url, { viewport: { width: 1280, height: 900 } });
  await page.getByRole("link", { name: "Inställningar" }).click();
  const secrets = { "Grok (xAI)": "xai-test-SECRET", "Cloudflare Workers AI": "cf-test-SECRET", "Hugging Face": "hf_test_SECRET" };
  for (const [name, secret] of Object.entries(secrets)) {
    const box = page.locator("details").filter({ hasText: name });
    await box.locator("summary").click();
    if (name.startsWith("Cloudflare")) await box.getByLabel("Konto-ID").fill("0123456789abcdef0123456789abcdef");
    const key = box.getByLabel(`Nyckel till ${name}`);
    assert.equal(await key.getAttribute("type"), "password");
    await key.fill("wrong-key-000");
    await box.getByRole("button", { name: "Kontrollera och spara" }).click();
    await box.getByRole("alert").filter({ hasText: "godkänner inte nyckeln" }).waitFor();
    await key.fill(secret);
    await box.getByRole("button", { name: "Kontrollera och spara" }).click();
    await box.getByText("…CRET").waitFor();
    assert.ok(!(await page.content()).includes(secret));
  }
  await noOverflow(page, "cloud keys");
  await save(page, "cloud-keys.png");
  await page.setViewportSize({ width: 360, height: 740 });
  await noOverflow(page, "cloud keys on a phone");
  await save(page, "cloud-keys-phone.png");
  await page.setViewportSize({ width: 1280, height: 900 });
  step("keys for Grok, Cloudflare and Hugging Face are checked, saved and never shown again");

  await page.getByRole("link", { name: "Alla projekt" }).click();
  await page.locator("input[type=file]").setInputFiles({ name: "moln.png", mimeType: "image/png", buffer: await picture(page) });
  await page.getByRole("heading", { name: "moln" }).waitFor();
  const project = async () => page.evaluate(async () => (await fetch(`/api/projects/${location.hash.split("/").pop()}`)).json());
  const drawn = async (n) => { while ((await project()).images.length < n) await page.waitForTimeout(150); };
  await page.getByLabel("Bildtjänst").selectOption("xai");
  await page.getByText("Bilden skickas till xAI. Cirka 0,02 USD").waitFor();
  await page.getByLabel("Beskriv bilden först").selectOption("nvidia/nemotron-3.5-super-vl:free");
  await page.getByText("även till beskrivningsmodellen").waitFor();
  await page.getByRole("button", { name: "Gör tecknad bild" }).click();
  await drawn(2);
  step("Grok draws, after a free model has described the picture");
  await page.getByRole("radio", { name: /Bygg hel figur/ }).check();
  await page.getByText("Cirka 0,05–0,06 USD").waitFor(); // only 2.0 reads a stick figure, so it is chosen
  await page.getByLabel("Bildtjänst").selectOption("cloudflare");
  await page.getByLabel("Beskriv bilden först").selectOption("");
  await page.getByRole("radio", { name: "Hund" }).check();
  await page.getByRole("button", { name: "Sitta", exact: true }).click();
  await page.getByText("På prov: hel figur via molnet").waitFor();
  await page.getByRole("button", { name: "Klar, bygg figuren" }).click();
  await drawn(3);
  step("a whole dog is ordered from Cloudflare");

  await page.getByRole("radio", { name: /gratis moln/ }).check();
  await page.getByText("öppen server hos Hugging Face").waitFor();
  const space = page.locator("select:has(option[value=trellis])");
  await space.locator("option[value=triposr][disabled]").waitFor({ state: "attached" });
  assert.equal(await space.inputValue(), "trellis");
  await noOverflow(page, "cloud project");
  await save(page, "cloud-project.png");
  await page.setViewportSize({ width: 360, height: 740 });
  await noOverflow(page, "cloud project on a phone");
  await save(page, "cloud-project-phone.png");
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.getByRole("button", { name: "Skapa 3D-modell" }).click();
  await page.getByText("Tät, redo för slicer").waitFor();
  assert.equal((await project()).models[0].engine, "hf-trellis");
  step("Hugging Face makes the model, and a broken Space cannot be chosen");
  await page.close();
}

async function mobile() {
  const page = await open(plain.url, { viewport: { width: 360, height: 740 }, isMobile: true, hasTouch: true });
  await page.locator("input[type=file]").setInputFiles({ name: `${"lång".repeat(30)}.png`, mimeType: "image/png", buffer: await picture(page) });
  await page.getByText("det saknas en OpenRouter-nyckel").waitFor();
  assert.equal(await page.getByRole("link", { name: "Lägg in nyckel" }).first().getAttribute("href"), "#/settings");
  assert.ok(await page.getByRole("radio", { name: /Hel figur \(AI\)/ }).isDisabled());
  await noOverflow(page, "mobile project");
  await page.getByRole("button", { name: "Skapa 3D-modell" }).click();
  await page.getByText("Tät, redo för slicer").waitFor();
  await page.locator("[data-viewer=ready]").waitFor();
  await noOverflow(page, "mobile result");
  await save(page, "mobile.png");
  step("mobile: free relief works without a key");
  const cdp = await page.context().newCDPSession(page);
  const touch = (type, ...points) => cdp.send("Input.dispatchTouchEvent", { type, touchPoints: points.map(([x, y], id) => ({ x, y, id })) });
  await paint(page, async (x, y) => {
    await touch("touchStart", [x - 40, y]); await touch("touchMove", [x, y + 5]); await touch("touchMove", [x + 40, y + 10]); await touch("touchEnd");
    await touch("touchStart", [x, y]); await touch("touchStart", [x, y], [x + 40, y]); await touch("touchMove", [x, y + 20], [x + 40, y + 20]); await touch("touchEnd"); // two fingers turn and leave no paint
  }, "phone");
  step("mobile: painted with one finger, turned with two");
  await page.goto(`${plain.url}/#/p/${"0".repeat(24)}`);
  await page.getByText("Finns inte längre").waitFor();
  step("a deleted project is explained");
}

async function smallCard() {
  const page = await open(small.url, { viewport: { width: 1280, height: 900 } });
  await page.locator("input[type=file]").setInputFiles({ name: "figur.png", mimeType: "image/png", buffer: await picture(page) });
  await page.getByText("för lite minne för att göra tecknade bilder").waitFor();
  await page.getByRole("combobox", { name: "Stil", exact: true }).click();
  await page.getByRole("option", { name: "Lera", exact: true }).hover();
  await page.locator("[data-preview=clay] img").evaluate((i) => i.decode());
  await save(page, "small-card.png");
  await page.getByRole("option", { name: "Lera", exact: true }).click();
  assert.ok(await page.getByRole("button", { name: "Gör tecknad bild" }).isDisabled());
  assert.ok(await page.getByRole("radio", { name: /din GPU/ }).isChecked());
  // a failure from before (another version, another card) must not advise "close programs and try again" when it cannot be tried
  let injected = 0;
  await page.route(/\/api\/projects\/[0-9a-f]{24}$/, async (route) => {
    const answer = await route.fetch(), project = await answer.json();
    project.jobs.unshift({ id: "0".repeat(24), type: "cartoon", status: "failed", stage: null, error_code: "gpu_memory", error_detail: null, params: {}, created_at: 0, started_at: 0, finished_at: 0 });
    injected++;
    await route.fulfill({ response: answer, json: project });
  });
  await page.reload();
  await page.getByText("för lite minne för att göra tecknade bilder").waitFor();
  assert.ok(injected > 0);
  assert.equal(await page.getByText("Stäng spel").count(), 0);
  step("a small card: styles can be browsed, the reason is given, and 3D stays available");
}

async function ownCard() {
  const page = await open(portable.url, { viewport: { width: 1280, height: 900 } });
  await page.locator("input[type=file]").setInputFiles({ name: "figur.png", mimeType: "image/png", buffer: await picture(page) });
  await page.getByText("bilden lämnar inte datorn").first().waitFor();
  await page.getByRole("button", { name: "Gör tecknad bild" }).click();
  await page.getByRole("button", { name: "3D-tecknat", pressed: true }).waitFor();
  step("own graphics card: cartoon without any key");
  await page.getByRole("radio", { name: /Bygg hel figur/ }).check();
  await page.getByRole("button", { name: "Vinka" }).click();
  const hand = page.locator("[data-joint=l_wrist]"), at = async () => { const b = await hand.boundingBox(); return [b.x + b.width / 2, b.y + b.height / 2]; };
  const [x, y] = await at();
  await page.mouse.move(x, y); await page.mouse.down(); await page.mouse.move(x + 25, y - 90, { steps: 5 }); await page.mouse.up();
  const [x2, y2] = await at();
  assert.ok(Math.hypot(x2 - x - 25, y2 - y + 90) < 8, `hand ended at ${x2 - x}, ${y2 - y}`);
  await page.mouse.move(x, y);
  assert.deepEqual(await at(), [x2, y2]); // released
  await page.getByLabel("Huvudstorlek").selectOption("giant");
  await page.getByRole("combobox", { name: /^Kön/ }).selectOption("female");
  await page.getByText("Fler val för ansiktet").click();
  await page.getByRole("combobox", { name: /^Glasögon/ }).selectOption("yes");
  await page.setViewportSize({ width: 360, height: 740 });
  await noOverflow(page, "face and body choices on a phone");
  await save(page, "looks.png");
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.getByLabel("Kläder").selectOption("custom");
  const build = page.getByRole("button", { name: "Klar, bygg figuren" });
  assert.ok(await build.isDisabled());
  await page.getByLabel("Beskriv kläderna").fill("röd overall");
  await page.getByRole("combobox", { name: "Stil", exact: true }).click();
  await page.getByRole("option", { name: "Snidat trä", exact: true }).click();
  await noOverflow(page, "stick figure");
  await save(page, "pose.png");
  await build.click();
  await page.getByRole("button", { name: "Snidat trä", pressed: true }).waitFor();
  step("own graphics card: a dragged stick figure with clothes becomes a full figure");
  await page.getByRole("radio", { name: "Hund" }).check();
  assert.equal(await page.getByRole("combobox", { name: /^(Kön|Skägg|Kläder)/ }).count(), 0);
  await page.getByRole("button", { name: "Sitta" }).click();
  const paw = page.locator("[data-joint=nf_paw]"), where = async () => { const b = await paw.boundingBox(); return [b.x + b.width / 2, b.y + b.height / 2]; };
  await paw.scrollIntoViewIfNeeded();
  const [px, py] = await where();
  await page.mouse.move(px, py); await page.mouse.down(); await page.mouse.move(px - 40, py - 30, { steps: 5 }); await page.mouse.up();
  const [px2, py2] = await where();
  assert.ok(Math.hypot(px2 - px + 40, py2 - py + 30) < 8, `paw ended at ${px2 - px}, ${py2 - py}`);
  await paw.focus(); await page.keyboard.press("ArrowRight");
  assert.ok((await where())[0] > px2);
  await noOverflow(page, "stick dog");
  await save(page, "dog.png");
  await page.setViewportSize({ width: 360, height: 740 });
  await noOverflow(page, "stick dog on a phone");
  await save(page, "dog-phone.png");
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.getByRole("radio", { name: "Människa" }).check();
  assert.equal(await page.getByLabel("Beskriv kläderna").inputValue(), "röd overall"); // kept
  assert.equal(await page.getByRole("combobox", { name: /^Kön/ }).inputValue(), "female");
  await page.getByRole("radio", { name: "Hund" }).check();
  const ratios = () => page.evaluate(async () => (await (await fetch(`/api/projects/${location.hash.split("/")[2]}`)).json()).images.map((i) => +(i.width / i.height).toFixed(2)));
  assert.ok(!(await ratios()).includes(1.33));
  const sent = page.waitForRequest((r) => r.url().endsWith("/cartoon") && r.method() === "POST");
  await page.getByRole("button", { name: "Klar, bygg figuren" }).click();
  const { figure, looks } = (await sent).postDataJSON();
  assert.deepEqual([figure.kind, figure.stance, looks], ["dog", "sitting", undefined]);
  await page.getByRole("button", { name: "Snidat trä", exact: true }).nth(1).waitFor(); // the second variant in this style
  assert.ok((await ratios()).includes(1.33), "the dog picture is 4:3");
  step("own graphics card: a sitting dog with a dragged paw is built");
  const local = page.getByRole("radio", { name: /din GPU/ });
  await local.waitFor();
  assert.ok(await local.isChecked());
  assert.ok(await page.getByLabel(/Färglägg från bilden/).isChecked());
  await noOverflow(page, "local engine");
  await save(page, "local.png");
  const shape = page.getByRole("combobox", { name: /^3D-motor/ });
  assert.equal(await shape.inputValue(), "triposr"); // the light model is the default
  assert.equal(await page.getByLabel(/^Variant/).count(), 0); // it has no random part
  await shape.selectOption("triposg");
  await page.getByLabel(/^Variant/).fill("2");
  await page.getByRole("button", { name: "Skapa 3D-modell" }).click();
  await page.getByText("Grafikkortets minne räcker inte").first().waitFor();
  await page.getByLabel(/^Variant/).fill("1");
  await page.getByRole("button", { name: "Skapa 3D-modell" }).click();
  await page.getByText("Tät, redo för slicer").waitFor();
  await page.getByText("Bambu Studio, med dina färger").waitFor();
  step("own graphics card: full card is explained, then a coloured model without any key or cost");
}

async function update() {
  const page = await open(old.url, { viewport: { width: 1280, height: 900 } }, /ERR_CONNECTION_(REFUSED|RESET)|ERR_EMPTY_RESPONSE/);
  await page.locator("input[type=file]").setInputFiles({ name: "min figur.png", mimeType: "image/png", buffer: await picture(page) });
  await page.getByRole("heading", { name: "min figur" }).waitFor();
  const banner = page.getByRole("region", { name: "Uppdatering" });
  await banner.getByText("Version 99.0.1 finns.").waitFor();
  await banner.getByText("Vad är nytt?").click();
  await banner.getByText("- Ny färg").waitFor();
  await noOverflow(page, "update banner");
  await save(page, "update.png");
  await page.getByRole("link", { name: "Inställningar" }).click();
  await page.getByText("0.7.0", { exact: true }).waitFor();
  await page.getByRole("button", { name: "Sök efter uppdatering" }).click();
  await save(page, "update-settings.png");
  step("a new version is found and shown without anything being installed");
  await banner.getByRole("button", { name: "Uppdatera", exact: true }).click();
  await page.getByText("99.0.1", { exact: true }).waitFor(); // the page reloaded by itself
  await page.getByText("Du har den senaste versionen.").waitFor();
  assert.equal(await banner.getByRole("button", { name: "Uppdatera", exact: true }).count(), 0);
  await page.getByRole("link", { name: "Alla projekt" }).click();
  await page.getByText("min figur").waitFor();
  step("one click updates, restarts at the same address and keeps the project");
}

let failed;
try { await Promise.all([desktop().then(cloud), mobile(), ownCard(), smallCard(), update()]); } catch (e) { failed = e; if (shots) await Promise.all(browser.contexts().flatMap((c) => c.pages()).map((p, i) => p.screenshot({ path: join(shots, `failed-${i}.png`), fullPage: true }).catch(() => {}))); }
await browser.close();
await Promise.all([full.stop(), plain.stop(), portable.stop(), small.stop(), old.stop()]);
if (failed || problems.length) { console.error(failed ?? "", [...new Set(problems)].join("\n")); console.error("E2E FAILED"); process.exit(1); }
console.log("E2E PASSED");
