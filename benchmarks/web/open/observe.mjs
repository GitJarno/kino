// The page never runs a benchmark loop or draws to a verification
// canvas before paint. Use the same passive listeners as the venue study.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { setTimeout as wait } from "node:timers/promises";
import { bounded, failure, gapMs, limitMs, listen, localPixels, now, sizeSurface, waitMs } from "../instruments.mjs";
import { digest } from "../receipts.mjs";
import { shape } from "../transport.mjs";
import { viewport } from "./plan.mjs";

const require = createRequire(import.meta.url);

// The isolated photograph has no hydration event. Signal directly from
// Element Timing. All subsequent evidence is gathered after the signal.
function ready() {
  const observer = new PerformanceObserver(list => {
    if (list.getEntries().some(e => e.identifier === "hero")) {
      observer.disconnect();
      window.photoAnnounced = performance.now();
      console.debug("kino-photo-ready");
    }
  });
  observer.observe({ type: "element", buffered: true });
}

function collect() {
  const hero = document.getElementById("kino-hero");
  const rect = hero?.getBoundingClientRect();
  const path = name => {
    if (!name) return null;
    const url = new URL(name);
    if (url.protocol === "blob:") return "blob";
    return url.origin === location.origin ? url.pathname + url.search : "other";
  };
  const measure = r => ({ path: path(r.name), type: r.initiatorType, start: r.startTime, end: r.responseEnd,
    body: r.encodedBodySize, transfer: r.transferSize, protocol: r.nextHopProtocol });
  return { ...window.paintEvidence, announced: window.photoAnnounced, at: performance.now(),
    visible: document.visibilityState, viewport: [innerWidth, innerHeight, devicePixelRatio],
    rect: rect && [rect.x, rect.y, rect.width, rect.height], tag: hero?.tagName, src: path(hero?.currentSrc),
    navigation: performance.getEntriesByType("navigation").map(measure),
    resources: performance.getEntriesByType("resource").map(measure) };
}

async function intrinsic() {
  const img = document.getElementById("kino-hero");
  if (!(img instanceof HTMLImageElement && img.complete)) return null;
  const canvas = document.createElement("canvas");
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const ctx = canvas.getContext("2d", { colorSpace: "srgb" });
  ctx.drawImage(img, 0, 0);
  const bytes = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(hash, b => b.toString(16).padStart(2, "0")).join("");
}

async function frame(page, row) {
  const sharp = require("sharp"), png = await page.screenshot({ timeout: 30000 });
  const { data, info } = await sharp(png).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  assert.deepEqual([info.width, info.height, info.channels], [viewport.width, viewport.height, 4]);
  const photo = Buffer.alloc(4 * row.width * row.height);
  for (let y = 0; y < row.height; ++y) {
    const start = 4 * y * info.width;
    data.copy(photo, 4 * y * row.width, start, start + 4 * row.width);
  }
  return { page: digest(data), photo: digest(photo) };
}

async function navigate(context, host, link, cache, row) {
  const v = { cache, errors: [], workers: 0, screens: [], start: now() };
  let page, phase = "open";
  host.requests.length = 0;
  try {
    page = await bounded(context.newPage());
    const session = await bounded(context.newCDPSession(page));
    await bounded(sizeSurface(page, session, viewport, 30000), 40000);
    await bounded(shape(session, link));
    const error = kind => v.errors.push(kind);
    page.on("pageerror", () => error("page"));
    page.on("requestfailed", () => error("request"));
    page.on("request", r => { if (new URL(r.url()).origin !== host.url) error("external"); });
    page.on("worker", () => { ++v.workers; });
    const signal = new Promise(resolve => {
      page.on("console", m => {
        if (m.type() === "error") error("console");
        if (m.type() === "debug" && m.text() === "kino-photo-ready") resolve(true);
      });
      page.once("crash", () => { error("crash"); resolve(false); });
    });
    phase = "navigate";
    const response = await page.goto(host.url + "/", { waitUntil: "load", timeout: limitMs });
    v.status = response.status();
    phase = "paint";
    assert(await bounded(signal, limitMs));
    await wait(waitMs);
    phase = "proof";
    v.before = await bounded(page.evaluate(collect));
    v.screens.push(await bounded(frame(page, row)));
    await wait(gapMs);
    v.screens.push(await bounded(frame(page, row)));
    v.after = await bounded(page.evaluate(collect));
    v.rgba = await bounded(page.evaluate(intrinsic));
    if (cache === "repeat") v.storage = await bounded(page.evaluate(localPixels));
  } catch (e) { v.errors.push(phase + "/" + failure(e)); }
  finally {
    if (page) await bounded(page.close(), 15000).catch(e => v.errors.push("close/" + failure(e)));
    v.requests = host.requests.slice();
    v.end = now();
  }
  return v;
}

export function observePhoto(row) {
  return async (browser, host, routes, link) => {
    const results = [];
    let context;
    host.routes.clear();
    for (const [k, r] of routes) host.routes.set(k, r);
    try {
      context = await bounded(browser.newContext({ viewport: null, serviceWorkers: "block" }));
      await bounded(context.addInitScript(listen));
      await bounded(context.addInitScript(ready));
      for (const cache of ["cold", "repeat"]) results.push(await navigate(context, host, link, cache, row));
    } catch (e) { return { results, error: "context/" + failure(e) }; }
    finally {
      if (context) await bounded(context.close()).catch(e => {
        if (results.length) results.at(-1).errors.push("context-close/" + failure(e));
      });
    }
    return { results };
  };
}
