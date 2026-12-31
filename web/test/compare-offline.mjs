// Optional browser integration test for the self-contained comparison.
// Load a local file with networking disabled. No web server or site needed.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { compare } from "../scripts/compare-photo.mjs";
import { isMain } from "../scripts/is-main.mjs";
import { decodeParallel } from "../src/parallel.js";

const require = createRequire(import.meta.url);
const sha = bytes => createHash("sha256").update(bytes).digest("hex");
const same = assert.deepEqual;

export async function localBrowser(run) {
  const { chromium } = require("playwright");
  const env = Object.fromEntries(["HOME", "PATH", "TMPDIR", "LANG", "SystemRoot", "TEMP", "USERPROFILE"]
    .filter(k => process.env[k]).map(k => [k, process.env[k]]));
  const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH, env,
    args: process.env.KINO_METAL === "1" ? ["--use-angle=metal"] : [] });
  try {
    const context = await browser.newContext({ offline: true, serviceWorkers: "block" });
    try { await run(context); }
    finally { await context.close(); }
  } finally { await browser.close(); }
}

function inspectCanvas(canvas) {
  const { width, height } = canvas;
  const rgba = canvas.getContext("2d").getImageData(0, 0, width, height).data;
  let nonblack = 0, transparent = 0;
  for (let i = 0; i < rgba.length; i += 4) {
    if (rgba[i] || rgba[i + 1] || rgba[i + 2]) nonblack++;
    if (rgba[i + 3] !== 255) transparent++;
  }
  return crypto.subtle.digest("SHA-256", rgba).then(buffer => ({
    hash: Array.from(new Uint8Array(buffer), x => x.toString(16).padStart(2, "0")).join(""),
    nonblack, transparent, width, height,
  }));
}

// Only use with locally generated, trusted fixtures.
export async function exercise(context, filename, expected, capture) {
  const page = await context.newPage();
  const url = pathToFileURL(filename).href;
  const { width, height, rgba, kino, native, state = "exact" } = expected;
  const events = [];
  page.on("pageerror", e => events.push(e.name));
  page.on("request", r => { if (r.url() !== url && !r.url().startsWith("data:")) events.push("external request"); });
  await page.addInitScript(() => {
    window.violations = [];
    document.addEventListener("securitypolicyviolation", e => window.violations.push(e.violatedDirective));
  });
  try {
    await page.goto(url);
    await page.waitForFunction(() => document.documentElement.dataset.result !== "pending", null, { timeout: 10000 });
    same(await page.locator("html").getAttribute("data-result"), state);
    same(await page.evaluate(() => window.violations), []);
    if (state === "error") {
      assert(!await page.locator("#figure").isVisible());
      return;
    }
    const canvas = page.locator("#photo");
    const mode = async key => {
      const button = page.locator('[data-mode="' + key + '"]');
      await button.click();
      same(await button.getAttribute("aria-pressed"), "true");
      same(await page.locator("#figure").getAttribute("data-view"), key);
      return canvas.evaluate(inspectCanvas);
    };
    if (state === "reference") assert.match(await page.locator("#note").textContent(), /reference PNG/);
    const right = await mode("right"), left = await mode("left");
    same([right.width, right.height, right.hash, right.transparent], [width, height, rgba, 0]);
    same(await page.locator("#reference").isVisible(), state === "different");
    if (state === "different") {
      assert.notEqual(left.hash, right.hash);
      same(await mode("reference"), right);
      assert.match(await page.locator("#prooftext").textContent(), /Kino matches the source/);
      same(await page.locator("html").getAttribute("data-result"), "different");
    } else same(left, right);
    const png = await page.locator("#png-file").getAttribute("href");
    assert(png.startsWith("data:image/png;base64,"));
    const decoded = await require("sharp")(Buffer.from(png.split(",")[1], "base64")).ensureAlpha().raw().toBuffer();
    same(sha(decoded), rgba);
    const diff = await mode("diff");
    same(diff.transparent, 0);
    same(diff.nonblack, state === "different" ? 1 : 0);
    for (const [id, hash] of [["kino", kino], ["native", native]]) {
      const data = await page.locator("#" + id + "-file").getAttribute("href");
      same(sha(Buffer.from(data.split(",")[1], "base64")), hash);
    }
    await mode("mix");
    const divider = page.locator("#divider");
    const range = page.locator("#split");
    await range.focus();
    await range.press("End");
    same([await range.inputValue(), await divider.isVisible()], ["100", false]);
    same((await canvas.evaluate(inspectCanvas)).hash, left.hash);
    await range.press("Home");
    same((await canvas.evaluate(inspectCanvas)).hash, right.hash);
    await range.press("ArrowRight");
    same([await range.inputValue(), await divider.isVisible()], ["1", true]);
    await range.evaluate(input => { input.value = 50; input.dispatchEvent(new Event("input")); });
    for (const [w, h] of [[370, 780], [1440, 900]]) {
      await page.setViewportSize({ width: w, height: h });
      await page.evaluate(() => window.scrollTo(0, 0));
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
      if (capture) await capture(page, w);
      await page.locator("#zoom").click();
      same(await canvas.evaluate(c => [c.clientWidth, c.clientHeight]), [width, height]);
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
      await page.locator("#zoom").click();
    }
    await page.locator("summary").click();
    same(await page.locator("details code").textContent(), rgba);
    same(await page.evaluate(() => window.violations), []);
  } finally {
    await page.close();
    same(events, []);
  }
}

async function run() {
  const dir = await mkdtemp(join(tmpdir(), "kino-compare-"));
  try {
    const kino = await readFile(new URL("../../tests/vectors/web/knl4_257x129.kino", import.meta.url));
    const sharp = require("sharp"), raw = { width: 257, height: 129, channels: 4 };
    const rgba = Buffer.from(decodeParallel(kino, raw).rgba);
    const png = await sharp(rgba, { raw }).png().toBuffer();
    const webp = pixels => sharp(pixels, { raw }).webp({ lossless: true }).toBuffer();
    const native = await webp(rgba), changed = Buffer.from(rgba);
    changed[0] ^= 1;
    const html = await compare(kino, native, png, "Synthetic test pattern");
    const corrupt = Buffer.from(kino);
    corrupt[0] ^= 1;
    await localBrowser(async context => {
      for (const [state, a, b] of [["exact", native, kino], ["different", await webp(changed), kino],
        ["reference", Buffer.from("No native image"), kino], ["error", native, corrupt]]) {
        const path = join(dir, state + ".html");
        // Alter only the test data after the build to exercise all four states.
        await writeFile(path, html.replace(native.toString("base64"), a.toString("base64"))
          .replace(kino.toString("base64"), b.toString("base64")), { flag: "wx" });
        await exercise(context, path, { ...raw, rgba: sha(rgba), native: sha(a), kino: sha(b), state });
        console.log("Offline viewer passed", state);
      }
    });
  } finally { await rm(dir, { recursive: true }); }
}

if (isMain(import.meta)) await run();
