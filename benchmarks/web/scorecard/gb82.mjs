// Offline verifier for the public-domain CC0 GB82 (25 photos) and GB82-SC (10 screenshots)
// lossless compression and cross-engine Firefox 156 exact-pixel archives.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { isMain } from "../../../web/scripts/is-main.mjs";
import { digest, unpack } from "../receipts.mjs";

const same = assert.deepEqual;
export const GB82_SHA256 = "87b8cbb16c568d3f0fed815b21911f32498e5cf24528e82a6c05f725de3b5297";
export const SCREENS_SHA256 = "fa0c425da2d8a4c3e005c27cf7cabee117470f1ad6f849db857eab25e2c7d8ce";

function loadPinned(name, expectedSha) {
  const path = new URL("../evidence/" + name + ".json.br", import.meta.url);
  const raw = readFileSync(path);
  const actual = digest(raw);
  if (expectedSha) same(actual, expectedSha, name + " archive hash changed");
  return { sha256: actual, data: unpack(path) };
}

export function verifyGb82(expectedSha = GB82_SHA256) {
  const { sha256, data } = loadPinned("firefox-gb82-external", expectedSha);
  const manifest = JSON.parse(readFileSync(new URL("../gb82.json", import.meta.url), "utf8"));
  same([data.study.corpus, data.learned, data.fixtures.length, Object.keys(manifest).length],
    ["gb82", true, 25, 25]);
  const totals = { png: 0, avif: 0, webp: 0, jxl: 0, knl1: 0, knl3: 0 };
  const wins = { png: 0, avif: 0, webp: 0, jxl: 0 };
  for (const fx of data.fixtures) {
    assert(fx.learned.arms.kino.exact && fx.knl.arms.kino.exact);
    same(fx.learned.arms.kino.source, fx.learned.arms.kino.wasm);
    same(fx.learned.arms.kino.source, fx.learned.arms.kino.oracle);
    const png = fx.knl.arms.original.bytes;
    const avif = fx.knl.arms.avif.bytes;
    const webp = fx.knl.arms.webp.bytes;
    const jxl = fx.knl.arms.jxl.bytes;
    const knl1 = fx.knl.arms.kino.bytes;
    const knl3 = fx.learned.arms.kino.bytes;
    totals.png += png; totals.avif += avif; totals.webp += webp;
    totals.jxl += jxl; totals.knl1 += knl1; totals.knl3 += knl3;
    if (knl3 < png) wins.png++;
    if (knl3 < avif) wins.avif++;
    if (knl3 < webp) wins.webp++;
    if (knl3 < jxl) wins.jxl++;
  }
  const firefox = {};
  const avifBreakdown = { ycgco: { exact: 0, total: 0 }, conventionalBest: { exact: 0, total: 0 } };
  same(data.report.scenes.length, 25);
  for (const scene of data.report.scenes) {
    for (const [arm, res] of Object.entries(scene.arms)) {
      firefox[arm] = firefox[arm] || { exact: 0, total: 0 };
      firefox[arm].total++;
      if (res.exact) firefox[arm].exact++;
    }
    const bucket = scene.arms.conventional ? avifBreakdown.ycgco : avifBreakdown.conventionalBest;
    bucket.total++;
    if (scene.arms.avif.exact) bucket.exact++;
  }
  const savings = Object.fromEntries(
    ["png", "avif", "webp", "jxl"].map(k => [k, 1 - totals.knl3 / totals[k]])
  );
  return { sha256, browser: data.report.browser, photos: 25, totals, wins, savings, firefox, avifBreakdown };
}

export function verifyScreens(expectedSha = SCREENS_SHA256) {
  const { sha256, data } = loadPinned("firefox-screens-external", expectedSha);
  same([data.study.split, data.fixtures.length, data.report.scenes.length], ["external", 10, 10]);
  const firefox = {};
  for (const scene of data.report.scenes) {
    for (const [arm, res] of Object.entries(scene.arms)) {
      firefox[arm] = firefox[arm] || { exact: 0, total: 0 };
      firefox[arm].total++;
      if (res.exact) firefox[arm].exact++;
    }
  }
  return { sha256, browser: data.report.browser, scenes: 10, firefox };
}

if (isMain(import.meta)) {
  const gb82 = verifyGb82();
  const screens = verifyScreens();
  console.log(JSON.stringify({ gb82, screens }, null, 2));
}
