// Common browser instruments for the public single-photo test and the
// application replays. No application, site or image input on import.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import { loadavg } from "node:os";
import { join } from "node:path";
import { finishPair } from "./teardown.mjs";
import { links } from "./transport.mjs";

const require = createRequire(import.meta.url);
const root = join(import.meta.dirname, "../..");
const git = (...args) => execFileSync("git", args, { cwd: root, encoding: "utf8" }).trim();

export function cleanRevision() {
  assert.equal(git("status", "--porcelain"), "", "commit the collection code first");
  return git("rev-parse", "HEAD");
}

export function activity(read = execFileSync) {
  const optional = (file, args) => {
    try { return read(file, args, { encoding: "utf8", stdio: "pipe", timeout: 3000, killSignal: "SIGKILL" }); }
    catch { return ""; }
  };
  const batt = optional("/usr/bin/pmset", ["-g", "batt"]), therm = optional("/usr/bin/pmset", ["-g", "therm"]);
  const state = optional("/usr/bin/osascript", ["-l", "JavaScript", "-e",
    "ObjC.import('Foundation');Number($.NSProcessInfo.processInfo.thermalState)"]).trim();
  const source = batt.includes("'AC Power'") ? "AC" : batt.includes("'Battery Power'") ? "battery" : "unknown";
  const digit = (text, rule) => { const m = text.match(rule); return m ? Number(m[1]) : null; };
  return { when: now(), utc: Date.now(), source, thermal: /^[0-3]$/.test(state) ? Number(state) : null,
    percent: digit(batt, /(\d+)%/),
    cpuLimit: digit(therm, /CPU_Speed_Limit\s*=\s*(\d+)/), load: loadavg() };
}

export const gpuFlags = process.env.KINO_METAL === "1" ? ["--use-angle=metal"] : [];

export function launch(host, view) {
  const { chromium } = require("playwright");
  const env = Object.fromEntries(["HOME", "PATH", "TMPDIR", "LANG", "DISPLAY", "XDG_RUNTIME_DIR"]
    .filter(k => process.env[k]).map(k => [k, process.env[k]]));
  return chromium.launch({ executablePath: process.env.CHROME_PATH, env, args: [
    ...gpuFlags, "--ignore-certificate-errors-spki-list=" + host.spki,
    "--window-size=" + view.width + "," + (view.height + 128),
    "--force-device-scale-factor=1",
  ] });
}

export async function sizeSurface(page, session, view, timeout = 3000) {
  // Playwright's emulated viewport can be taller than Chrome's real
  // compositor surface. Measure browser chrome instead of assuming its size.
  await page.bringToFront();
  const bounds = await session.send("Browser.getWindowForTarget");
  const size = () => page.evaluate(() => [innerWidth, innerHeight, devicePixelRatio]);
  const [w, h] = await size();
  await session.send("Browser.setWindowBounds", { windowId: bounds.windowId, bounds: {
    width: bounds.bounds.width + view.width - w, height: bounds.bounds.height + view.height - h,
  } });
  await page.waitForFunction(([w, h]) => innerWidth === w && innerHeight === h,
    [view.width, view.height], { timeout });
  await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));
  assert.deepEqual(await size(), [view.width, view.height, 1]);
}

export const waitMs = 400, gapMs = 80, limitMs = 70000;
// Derive ordering within a collection process from a monotonic source.
// The collector separately records wall time for host clock diagnostics.
export const now = () => Math.floor(performance.timeOrigin + performance.now());

export async function bounded(operation, ms = 30000) {
  let timer;
  const limit = new Promise((_, reject) => {
    timer = setTimeout(() => reject(Object.assign(Error("operation timed out"), { name: "TimeoutError" })), ms);
  });
  try { return await Promise.race([operation, limit]); }
  finally { clearTimeout(timer); }
}

// The following function executes in the page before any page script.
export function listen() {
  const data = window.paintEvidence = { registered: performance.now(), hero: [], lcp: [], tasks: [],
    shifts: [], hydration: [], unsupported: [] };
  let announced = false;
  const observe = (type, handle) => {
    if (!PerformanceObserver.supportedEntryTypes.includes(type)) {
      data.unsupported.push(type);
      return;
    }
    new PerformanceObserver(list => {
      for (const e of list.getEntries()) handle(e);
      if (!announced && data.hero.length && data.hydration.length) {
        announced = true;
        data.announced = performance.now();
        console.debug("kino-study-ready");
      }
    }).observe({ type, buffered: true });
  };
  const entry = e => ({ start: e.startTime, render: e.renderTime, presented: e.presentationTime ?? null,
    path: !e.url ? null : e.url.startsWith("blob:") ? "blob" : new URL(e.url).pathname,
    paint: e.paintTime ?? null, load: e.loadTime, id: e.element?.id ?? null, tag: e.element?.tagName ?? null });
  observe("element", e => {
    if (e.identifier === "hero") {
      const r = e.intersectionRect;
      data.hero.push({ ...entry(e), width: e.naturalWidth, height: e.naturalHeight,
        rect: [r.x, r.y, r.width, r.height] });
    }
  });
  observe("largest-contentful-paint", e => data.lcp.push({ ...entry(e), size: e.size }));
  observe("longtask", e => data.tasks.push([e.startTime, e.duration]));
  observe("layout-shift", e => data.shifts.push([e.startTime, e.value, e.hadRecentInput]));
  observe("mark", e => { if (e.name === "brand-hydrated") data.hydration.push(e.startTime); });
}

// Inspect the decoded pixel slot only after the repeat is over. Reading
// the cache during the cold visit would itself prime it for the repeat.
export async function localPixels() {
  const expected = document.getElementById("kino-hero")?.dataset.rgba;
  if (!expected) return null;
  try {
    const url = location.origin + "/.kino-pixels/" + (parseInt(expected[0], 16) % 4);
    const response = await caches.match(url, { cacheName: "kino-knl-pixels" });
    if (!response) return { state: "absent", bytes: 0 };
    const bytes = await response.arrayBuffer();
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    const matches = Array.from(hash, b => b.toString(16).padStart(2, "0")).join("") === expected;
    return { state: matches ? "verified" : "different", bytes: bytes.byteLength };
  } catch { return { state: "unavailable", bytes: null }; }
}

export function failure(e) {
  // A browser error can contain local paths, command arguments or large
  // image URLs. Persist only the error category and known operation.
  return ["TimeoutError", "AssertionError", "TypeError", "RangeError"].includes(e?.name) ? e.name : "Error";
}

export async function collectPair(host, routes, link, take, view) {
  const result = { power: activity(), start: now(), results: [] };
  let browser;
  try {
    browser = await launch(host, view);
    result.browser = browser.version();
    Object.assign(result, await take(browser, host, routes, links[link]));
  } catch (e) { result.error = failure(e); }
  finally {
    if (browser) {
      try { result.cleanup = await bounded(finishPair(browser), 30000); }
      catch (e) { result.error = "shutdown/" + failure(e); }
    }
    result.end = now();
  }
  return result;
}
