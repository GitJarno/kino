// Validate timing and receipts independently of the browser and encoders.
// The origin log is the billing authority. Resource Timing must agree.
import assert from "node:assert/strict";
import { failure, gapMs, waitMs } from "../instruments.mjs";
import { pathFor } from "./page.mjs";

const same = assert.deepEqual;
const positive = x => Number.isFinite(x) && x > 0;
const sorted = a => a.toSorted();

export function bill(v) {
  const charged = test => v.requests.filter(q => test(q.path)).reduce((n, q) => n + q.bytes, 0);
  return { body: charged(() => true), document: charged(p => p === "/"),
    image: charged(p => p.startsWith("/image.")), decoder: charged(p => p === "/decoder.js"),
    fallback: charged(p => p === "/fallback.png"), count: v.requests.length };
}

function account(v, body, arm, paint) {
  const { after: info, requests } = v;
  const paths = requests.map(r => r.path), kino = arm === "cached", cold = v.cache === "cold";
  const image = pathFor(arm);
  // A fallback, duplicated or unexplained transfer stays in the raw
  // journal and its bill. It also invalidates a successful decision.
  const expected = cold ? ["/", image, ...(kino ? ["/decoder.js"] : [])] : ["/"];
  same(sorted(paths), sorted(expected));
  for (const { path, bytes, hash } of requests) same(body[path], { bytes, sha256: hash });
  same(info.navigation.map(r => r.path), ["/"]);
  const measured = [...info.navigation, ...info.resources];
  const transfers = measured.filter(r => r.path !== "blob" && r.transfer > 0);
  same(sorted(transfers.map(r => r.path)), sorted(paths));
  const decoder = info.resources.filter(r => r.path === "/decoder.js");
  same(decoder.length, kino ? v.workers + 1 : 0);
  if (!kino) same(v.workers, 0);
  else if (cold) same(v.workers, 4);
  else assert(v.workers === 4 || v.workers === 0);
  const imports = new Set(decoder.slice(1));
  for (const r of measured) {
    assert(Number.isFinite(r.start) && r.start >= 0 && positive(r.end));
    if (imports.has(r)) same(r.transfer, 0);
    else assert(r.end >= r.start);
    if (r.path === "blob") { assert(kino); continue; }
    assert(Object.hasOwn(body, r.path) && r.path !== "/fallback.png");
    same(r.body, body[r.path].bytes);
    assert(Number.isSafeInteger(r.transfer) && r.transfer >= 0);
    if (r.transfer > 0) assert(r.transfer >= r.body && r.protocol === "h2");
  }
  if (!kino || cold || v.workers) {
    const resources = info.resources.filter(r => r.path === image);
    assert(resources.length && Math.min(...resources.map(r => r.end)) <= paint.load + 1);
  }
  if (kino) assert(decoder[0].end <= paint.load + 1);
  return bill(v);
}

function visit(v, row, arm, cache, body, page) {
  const { width, height, rgba } = row, box = [0, 0, width, height];
  const { before, after } = v;
  same([v.cache, v.status, v.errors, v.rgba], [cache, 200, [], rgba]);
  same(v.screens, [{ page, photo: rgba }, { page, photo: rgba }]);
  assert.match(page, /^[0-9a-f]{64}$/);
  const path = arm === "cached" ? "blob" : pathFor(arm);
  for (const f of [before, after]) {
    same([f.visible, f.unsupported, f.viewport, f.tag, f.src, f.rect],
      ["visible", [], [1440, 900, 1], "IMG", path, box]);
    same(f.hero.length, 1);
    assert(f.registered >= 0 && f.registered < f.announced && f.announced <= f.at);
  }
  for (const key of ["hero", "lcp", "resources", "navigation", "announced"]) same(before[key], after[key]);
  assert(after.at >= before.at + gapMs - 8 && before.at >= before.announced + waitMs - 8);
  assert(v.end - v.start >= after.at - 10);
  const h = after.hero[0], lcp = after.lcp.at(-1);
  same([h.tag, h.id, h.path, h.width, h.height, h.rect], ["IMG", "kino-hero", path, width, height, box]);
  assert(positive(h.load) && h.start === h.render && h.load <= h.render + 1 && h.render < before.at);
  assert(lcp);
  same([lcp.tag, lcp.id, lcp.path, lcp.start, lcp.render, lcp.size],
    [h.tag, h.id, h.path, h.start, h.render, width * height]);
  const cost = account(v, body, arm, h);
  if (arm === "cached" && cache === "repeat") {
    const { state, bytes } = v.storage;
    assert(["verified", "absent", "unavailable"].includes(state));
    same(bytes, state === "verified" ? 4 * width * height : state === "absent" ? 0 : null);
  } else assert(v.storage == null);
  return { cost, hero: h.render, workers: v.workers, load: h.load, storage: v.storage?.state ?? null };
}

export function inspect(pair, row, arm, body, browser, page) {
  const { results, power } = pair;
  same([pair.browser, pair.error, results.length], [browser, undefined, 2]);
  // Browser shutdown follows both visits and evidence collection.
  // Standard Playwright does not use the optional macOS closing hook.
  assert(pair.cleanup === "ordinary" || pair.cleanup === "graceful");
  let end = power.when;
  for (const t of [pair.start, results[0].start, results[0].end, results[1].start, results[1].end, pair.end]) {
    assert(Number.isSafeInteger(t) && t >= end);
    end = t;
  }
  return results.map((v, i) => visit(v, row, arm, i ? "repeat" : "cold", body, page));
}

// Keep a useful location even when both visits completed and only the
// audit failed. Never save a stack, path, assertion payload or browser URL.
export function invalidity(e) {
  const match = e?.stack?.match(/\b(validate|registry)\.mjs:(\d+):(\d+)/);
  return { kind: failure(e), rule: match ? match[0] : null };
}
