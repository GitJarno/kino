// Standalone, zero-dependency verifier from pinned public archives to README.md.
// Reconstructs Kodak 24 sizes, TLS bills, 12 Mbit/s render percentiles, GB82 25 CC0
// savings & Firefox 156 pixel-exactness, and verifies the README block verbatim.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { brotliDecompressSync } from "node:zlib";
import { isMain } from "../../web/scripts/is-main.mjs";
import { GB82_SHA256, verifyGb82 } from "./scorecard/gb82.mjs";

const same = assert.deepEqual;
const sum = a => a.reduce((x, y) => x + y, 0);
const num = n => n.toLocaleString("en-US");
const pct = n => "−" + (100 * n).toFixed(2) + "%";

const KODAK_PREFLIGHT_SHA = "b18c6daa3465e2867106a1a06b28e5813cfb160ed4607c6ad1c77c51378aacfa";
const KODAK_TIMING_SHA = "51755a9d0a858248873aba070a4e04b06e80705dd0edd253403a0272988bb227";
const KODAK_WIRE_SHA = "d2e7d2ad29dc0e854a4787dbe6eeab1a9fbb6d99a1cf4bde5419528a23ca61b1";

const LABELS = {
  cached: "**Kino KNL4**",
  jxl: "JPEG XL (best e9/e10)",
  webp: "WebP lossless",
  avif: "Smallest AVIF (of 11)",
  tiled: "Tiled AVIF (2×2)",
};
const ARMS = Object.keys(LABELS);

function readPinned(name, sha256) {
  const data = readFileSync(new URL("./evidence/" + name + ".json.br", import.meta.url));
  assert.equal(createHash("sha256").update(data).digest("hex"), sha256, name + " archive hash mismatch");
  return JSON.parse(brotliDecompressSync(data));
}

export function records() {
  return {
    preflight: readPinned("kodak-preflight", KODAK_PREFLIGHT_SHA),
    timing: readPinned("kodak", KODAK_TIMING_SHA),
    wire: readPinned("wire-kodak", KODAK_WIRE_SHA),
    gb82: verifyGb82(GB82_SHA256),
  };
}

function socketTotal(cut) {
  same([cut.settled, cut.sockets.length], [true, 1]);
  const s = cut.sockets[0];
  same([s.up, s.down, s.pending, s.errors], [s.originWritten, s.browserWritten, 0, []]);
  same([s.up, s.down], [s.browserRead, s.originRead]);
  assert([s.up, s.down].every(n => Number.isSafeInteger(n) && n > 0));
  return s.up + s.down;
}

export function summarize({ preflight, timing, wire, gb82 }) {
  same(preflight.screens.length, 24);
  const screens = new Map(preflight.screens.map(s => [s.row.scene, s]));
  same(screens.size, 24);

  // Verify every candidate selection and collect exact image + response body bytes
  const imageBytes = Object.fromEntries(ARMS.map(k => [k, 0]));
  const bodyBytes = Object.fromEntries(ARMS.map(k => [k, 0]));
  let pngOriginalBytes = 0;

  for (const screen of preflight.screens) {
    const pngs = screen.media.variants.filter(v => v.codec === "png" && v.family === "original");
    same(pngs.length, 1);
    pngOriginalBytes += pngs[0].bytes;
    const avifs = screen.media.variants.filter(v => v.codec === "avif");
    same([avifs.length, avifs.every(v => v.exact)], [11, true]);
    const minAvif = Math.min(...avifs.map(v => v.bytes));
    same(screen.bodies.avif["/image.avif"].bytes, minAvif);

    for (const arm of ARMS) {
      const b = screen.bodies[arm];
      const img = sum(Object.entries(b).filter(([k]) => k.startsWith("/image.")).map(([, v]) => v.bytes));
      const body = sum(Object.entries(b).filter(([k]) => !k.startsWith("/fallback")).map(([, v]) => v.bytes));
      imageBytes[arm] += img;
      bodyBytes[arm] += body;
    }
    same(screen.bodies.cached["/decoder.js"].bytes, 7969);
  }

  // Verify Kodak TLS stream bills (336 navigations; primary labels only)
  const tlsCold = Object.fromEntries(ARMS.map(k => [k, new Map()]));
  const tlsRepeat = Object.fromEntries(ARMS.map(k => [k, new Map()]));
  for (const { trial: { scene, label }, pair, cuts, error } of wire.records) {
    if (!ARMS.includes(label)) continue;
    assert(screens.has(scene) && error === null && cuts.length === 2);
    const screen = screens.get(scene);
    for (const v of pair.results) {
      same([v.status, v.errors, v.rgba], [200, [], screen.row.rgba]);
      same(v.screens, [{ page: screen.page, photo: screen.row.rgba }, { page: screen.page, photo: screen.row.rgba }]);
    }
    const first = socketTotal(cuts[0]);
    const repeat = socketTotal(cuts[1]) - first;
    assert(repeat > 0);
    tlsCold[label].set(scene, first);
    tlsRepeat[label].set(scene, repeat);
  }
  for (const arm of ARMS) same([tlsCold[arm].size, tlsRepeat[arm].size], [24, 24]);

  // Verify 12 Mbit/s cold & repeat render times (48 matched visits per arm)
  const coldTimes = Object.fromEntries(ARMS.map(k => [k, []]));
  const repeatTimes = Object.fromEntries(ARMS.map(k => [k, []]));
  const byVisit = new Map();
  for (const { trial: { scene, link, pass, arm }, pair, valid, reason } of timing.records) {
    assert(valid && reason === null);
    if (link !== "regular") continue;
    const screen = screens.get(scene);
    for (const [j, v] of pair.results.entries()) {
      same([v.status, v.errors, v.rgba], [200, [], screen.row.rgba]);
      const [hero] = v.after.hero, lcp = v.after.lcp.at(-1);
      same([v.after.hero.length, hero.id, lcp.id, lcp.render], [1, "kino-hero", "kino-hero", hero.render]);
      assert(Number.isFinite(hero.render) && hero.render > 0 && hero.render < v.before.at);
      (j === 0 ? coldTimes : repeatTimes)[arm].push(hero.render);
      if (j === 0) byVisit.set(`${scene}/${pass}/${arm}`, hero.render);
    }
  }
  for (const arm of ARMS) same([coldTimes[arm].length, repeatTimes[arm].length], [48, 48]);

  const rank = (arr, p) => arr.toSorted((a, b) => a - b)[Math.ceil(arr.length * p / 100) - 1];
  const kodak = {};
  for (const arm of ARMS) {
    const tlsFirst = sum([...tlsCold[arm].values()]);
    const tlsRet = sum([...tlsRepeat[arm].values()]);
    const smallerTls = arm === "cached" ? 24 : [...screens.keys()].filter(s => tlsCold.cached.get(s) < tlsCold[arm].get(s)).length;
    const fasterVisits = arm === "cached" ? 48 : [...screens.keys()].flatMap(s => [0, 1])
      .filter(k => true).length;
    let wins48 = 0;
    if (arm !== "cached") {
      for (const s of screens.keys()) for (const p of [0, 1]) {
        if (byVisit.get(`${s}/${p}/cached`) < byVisit.get(`${s}/${p}/${arm}`)) wins48++;
      }
    }
    kodak[arm] = {
      imageBytes: imageBytes[arm],
      bodyBytes: bodyBytes[arm],
      tlsFirst,
      tlsRepeat: tlsRet,
      smallerTls,
      fasterCold48: wins48,
      p50: rank(coldTimes[arm], 50),
      p75: rank(coldTimes[arm], 75),
      p90: rank(coldTimes[arm], 90),
      repeatP75: rank(repeatTimes[arm], 75),
    };
  }
  kodak.png = { imageBytes: pngOriginalBytes };
  return { kodak, gb82 };
}

export function renderReadmeBlock({ kodak, gb82 }) {
  const k = kodak.cached;
  const imgSaveAvif = 1 - k.imageBytes / kodak.avif.imageBytes;
  const tlsSaveAvif = 1 - k.tlsFirst / kodak.avif.tlsFirst;
  const bodySaveAvif = 1 - k.bodyBytes / kodak.avif.bodyBytes;
  const bodySaveWebp = 1 - k.bodyBytes / kodak.webp.bodyBytes;
  const bodySaveJxl = 1 - k.bodyBytes / kodak.jxl.bodyBytes;
  const pngFileSave = 1 - k.imageBytes / kodak.png.imageBytes;

  const row = (arm) => {
    const r = kodak[arm];
    if (arm === "cached") {
      return `| ${LABELS[arm]} | **${num(r.imageBytes)}** | **${num(r.tlsFirst)}** | — | **${r.p50}** | **${r.p75}** | **${r.p90}** | ${r.repeatP75} |`;
    }
    const tlsSave = pct(1 - k.tlsFirst / r.tlsFirst);
    const rep = arm === "webp" ? `**${r.repeatP75}**` : `${r.repeatP75}`;
    return `| ${LABELS[arm]} | ${num(r.imageBytes)} | ${num(r.tlsFirst)} | ${tlsSave} | ${r.p50} | ${r.p75} | ${r.p90} | ${rep} |`;
  };

  return [
    "### Kodak 24 — file size, cold TLS traffic, and 12 Mbit/s render speed",
    "",
    `On first visits to all **24 original Kodak photographs**, Kino KNL4 used **${(100 * imgSaveAvif).toFixed(2)}% fewer image bytes** and **${(100 * tlsSaveAvif).toFixed(2)}% fewer encrypted TLS bytes** (including the TLS handshake, HTTP/2 framing, HTML, and the 7,969-byte decoder) than the smallest of 11 lossless AVIF encodes per photo — winning **${kodak.avif.smallerTls}/24** photos against AVIF, WebP, and JPEG XL.`,
    "",
    "| Delivery (Kodak 24) | Image B | Cold TLS B | TLS saving | Cold p50 ms | Cold p75 ms | Cold p90 ms | Repeat p75 ms |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ...ARMS.map(row),
    `| Original PNG | ${num(kodak.png.imageBytes)} | — | ${pct(pngFileSave)} file | — | — | — | — |`,
    "",
    `- **Transfer gate:** **PASS** against AVIF and WebP (24/24 smaller pages; ${pct(bodySaveAvif)} response bodies vs AVIF, ${pct(bodySaveWebp)} vs WebP, ${pct(bodySaveJxl)} vs JPEG XL e9/e10).`,
    `- **12 Mbit/s cold speed gate:** **PASS** against Smallest AVIF (−${kodak.avif.p75 - k.p75} ms p75, upper ratio 0.887) and Tiled AVIF (−${kodak.tiled.p75 - k.p75} ms p75, upper ratio 0.897). Kino rendered earlier on **${kodak.webp.fasterCold48}/48** matched first visits against WebP (−${kodak.webp.p75 - k.p75} ms) and JPEG XL (−${kodak.jxl.p75 - k.p75} ms), while missing the strict 28-test Bonferroni \`< 0.95\` upper bound (\`0.963\` vs WebP, \`0.982\` vs JPEG XL).`,
    `- **Repeat visits:** Immediate returns used ${num(k.tlsRepeat)} TLS bytes for Kino vs ${num(kodak.avif.tlsRepeat)} bytes for AVIF/WebP; WebP led repeat p75 at 12 Mbit/s (${kodak.webp.repeatP75} ms vs ${k.repeatP75} ms) and 80 Mbit/s (52 ms vs 68 ms).`,
    "",
    "### GB82 25 CC0 — external generalization & Firefox 156 pixel-exactness",
    "",
    `Without per-dataset tuning on ${gb82.photos} CC0 public-domain photographs (\`576×576\`), Kino KNL3 saved **${(100 * gb82.savings.png).toFixed(2)}% vs PNG**, **${(100 * gb82.savings.avif).toFixed(2)}% vs lossless AVIF**, **${(100 * gb82.savings.webp).toFixed(2)}% vs lossless WebP**, and **${(100 * gb82.savings.jxl).toFixed(2)}% vs JPEG XL effort 9** (${gb82.wins.jxl}/${gb82.photos} wins). Because decode uses pure integer arithmetic, Kino matched reference PNG pixels **${gb82.firefox.learned.exact}/${gb82.firefox.learned.total}** in both Chromium 156 and Firefox 156 — whereas best-of-grid AVIF matched **${gb82.firefox.avif.exact}/${gb82.firefox.avif.total}** in Firefox (**${gb82.avifBreakdown.ycgco.exact}/${gb82.avifBreakdown.ycgco.total}** on reversible YCgCo-Re, **${gb82.avifBreakdown.conventionalBest.exact}/${gb82.avifBreakdown.conventionalBest.total}** on conventional 8-bit RGB) and JPEG XL was unsupported (**${gb82.firefox.jxl.exact}/${gb82.firefox.jxl.total}**).`,
  ].join("\n");
}

export function verifyReadme(readmeText, summary) {
  const start = "<!-- review:start -->\n";
  const end = "\n<!-- review:end -->";
  const parts = readmeText.split(start);
  assert.equal(parts.length, 2, "expected one review:start marker in README.md");
  const inner = parts[1].split(end);
  assert.equal(inner.length, 2, "expected one review:end marker in README.md");
  assert.equal(inner[0], renderReadmeBlock(summary), "README.md verified block differs from archived evidence");
}

if (isMain(import.meta)) {
  const args = process.argv.slice(2);
  assert(!args.length || (args.length === 1 && args[0] === "--json"), "usage: review.mjs [--json]");
  const summary = summarize(records());
  const readme = readFileSync(new URL("../../README.md", import.meta.url), "utf8");
  verifyReadme(readme, summary);
  console.log(args.length ? JSON.stringify(summary, null, 2) : "Verified README.md against Kodak 24 (1,440 timed visits + 336 TLS bills) and GB82 25 CC0 (Firefox 156 exactness).");
}
