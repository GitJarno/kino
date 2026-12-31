// The CLI uses Sharp for image input only. The codec and browser path have
// zero external dependencies. Never silently flatten animation, HDR or P3.
import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { encodeLossless } from "../src/encode-lossless.js";
import { decodeLossless } from "../src/lossless.js";
import { staticInput } from "./static-input.mjs";

const [src, dest, ...options] = process.argv.slice(2);
assert(src && dest && new Set(options).size === options.length &&
  options.every(flag => ["--visible", "--learned"].includes(flag)),
  "usage: node web/scripts/encode-lossless.mjs INPUT OUTPUT.kino [--visible] [--learned]");
const sharp = createRequire(import.meta.url)("sharp");
const input = await readFile(src);
const image = sharp(input, { limitInputPixels: 8388608 });
staticInput(input, await image.metadata(), { allowJpeg: true });
const { data, info } = await image.toColourspace("srgb").ensureAlpha().raw().toBuffer({ resolveWithObject: true });
const { width, height } = info;
const visible = options.includes("--visible"), learned = options.includes("--learned");
const bytes = learned
  ? (await import("./knl3/prepare.mjs")).prepare(data, width, height,
      { python: process.env.PYTHON, preserveHidden: !visible }).data
  : encodeLossless(data, width, height, { preserveHidden: !visible });
const decoder = learned ? (await import("../src/learned.js")).decodeLossless : decodeLossless;
const result = decoder(bytes);
if (visible) {
  for (let j = 0; j < data.length; j += 4) if (!data[j + 3]) data.fill(0, j, j + 3);
}
assert(result.width === width && result.height === height && data.equals(Buffer.from(result.rgba.buffer)), "round-trip mismatch");
await writeFile(dest, bytes, { flag: "wx" });
console.log(JSON.stringify({ profile: learned ? "KNL3" : "KNL1", width, height, bytes: bytes.length, preserveHidden: !visible }));
