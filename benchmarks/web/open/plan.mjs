// Public inputs, deterministic order and file selection. No optional
// packages are imported on the offline audit path.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { digest } from "../receipts.mjs";
import { links } from "../transport.mjs";

const same = assert.deepEqual;
export const checksum = "0c75b47f9ec84f89c0cdf3a87315a6bd5ede3f48f2a783059b8a5a4a6ffb42d0";
export const source = "https://r0k.us/graphics/kodak/kodak/";
export const viewport = Object.freeze({ width: 1440, height: 900 });
export const labels = ["avif", "tiled", "webp", "jxl", "cached"];
export const controls = labels.slice(0, -1);
export const records = [
  ["png", "original"], ["avif", "sharp9"], ["avif", "aom1"], ["avif", "aom1-screen"],
  ["avif", "aom0-screen"], ["avif", "ycgco-re"], ["png", "plain9"], ["png", "filtered9"],
  ["webp", "sharp6"], ["webp", "cwebp9"], ["jxl", "cjxl9"],
  ["avif", "aom0"], ["avif", "ycgco0"], ["avif", "ycgco1"], ["avif", "ycgco1-screen"],
  ["avif", "aom0-tiles"], ["avif", "ycgco0-tiles"], ["jxl", "cjxl10"],
];

export function photos() {
  const b = readFileSync(new URL("./kodak.json", import.meta.url));
  same(digest(b), checksum);
  const a = JSON.parse(b);
  same(a.length, 24);
  for (const [i, p] of a.entries()) {
    same(p.scene, "kodim" + String(1 + i).padStart(2, "0"));
    same([p.width, p.height].sort(), [512, 768]);
    for (const key of ["reference", "rgba"]) assert.match(p[key], /^[0-9a-f]{64}$/);
    assert(Number.isSafeInteger(p.bytes) && p.bytes > 0 && p.bytes < 3000000);
  }
  same(new Set(a.map(r => r.rgba)).size, 24);
  return a;
}

export function design() {
  const order = (salt, values, id) => values.map(v => [digest("kino-open-1/" + salt + "/" + id(v)), v])
    .sort(([x], [y]) => x < y ? -1 : x > y ? 1 : 0).map(([, v]) => v);
  const rows = photos().flatMap(({ scene }) => Object.keys(links).map(link =>
    ({ scene, link, arms: order(scene + "/" + link, labels, s => s) })));
  return [0, 1].flatMap(pass => order("blocks/" + pass, rows, b => b.scene + "/" + b.link)
    .map(b => ({ pass, ...b, arms: pass ? b.arms.toReversed() : b.arms })));
}

export function fingerprint(b) {
  return { bytes: b.length, sha256: digest(b) };
}

export function choose(row, variants) {
  same(variants.map(v => [v.codec, v.family]), records);
  for (const [i, v] of variants.entries()) {
    const { codec, family, exact, file, bytes, sha256, encodeMs } = v;
    const base = i === 0 ? "source" : (i < 11 ? "exact-source-" : "") + family;
    same(file, base + "." + codec);
    same(exact, true);
    assert(Number.isSafeInteger(bytes) && bytes > 0);
    assert.match(sha256, /^[0-9a-f]{64}$/);
    if (!i) same([sha256, bytes, encodeMs], [row.reference, row.bytes, null]);
    else assert(Number.isFinite(encodeMs) && encodeMs > 0);
    if (i < 11) same(v.fill, "source");
    else same(v.rgba, row.rgba);
    if (codec !== "avif") continue;
    const rev = family.startsWith("ycgco");
    const [s] = v.info;
    same([v.info.length, s.codec_name, s.width, s.height, s.pix_fmt, s.color_range],
      [1, "av1", row.width, row.height, rev ? "yuv444p10le" : "gbrp", "pc"]);
    if (rev) same(s.color_space, "ycgco-re");
    if (i > 10) {
      same(v.tileGrid, family.endsWith("-tiles") ? [2, 2] : [1, 1]);
      same([s.color_space, s.color_primaries, s.color_transfer], [rev ? "ycgco-re" : "gbr", "bt709", "iec61966-2-1"]);
    }
  }
  function best(test) {
    const a = variants.filter(test);
    assert(a.length);
    return a.sort((x, y) => x.bytes - y.bytes || (x.file < y.file ? -1 : x.file > y.file ? 1 : 0))[0];
  }
  return { ...Object.fromEntries(["avif", "webp", "jxl", "png"].map(k => [k, best(v => v.codec === k)])),
    tiled: best(v => v.family === "ycgco0-tiles") };
}
