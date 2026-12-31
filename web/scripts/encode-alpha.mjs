// Wrap an existing WebP color frame with losslessly compressed alpha.
// The source must have exactly the supported static VP8X/ALPH/VP8 layout.
import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { splitWebP, encodeAlpha } from "../src/encode-alpha.js";
import { toWebP } from "../src/alpha.js";

const [src, dest, ...extra] = process.argv.slice(2);
assert(src && dest && !extra.length, "usage: node web/scripts/encode-alpha.mjs INPUT.webp OUTPUT.kino");
const sharp = createRequire(import.meta.url)("sharp");
const bytes = await readFile(src);
const { width, height, frame, alphaBytes } = splitWebP(bytes);
const raw = data => sharp(data, { limitInputPixels: width * height }).ensureAlpha().raw().toBuffer();
const input = await raw(bytes), mask = new Uint8Array(width * height);
assert.equal(input.length, 4 * mask.length);
for (let i = 0; i < mask.length; i++) mask[i] = input[i * 4 + 3];
const kino = encodeAlpha(bytes, mask), webp = toWebP(kino);
assert.equal(Buffer.compare(frame, splitWebP(webp).frame), 0);
assert(input.equals(await raw(webp)), "decoded source and reconstructed WebP differ");
await writeFile(dest, kino, { flag: "wx" });
console.log(JSON.stringify({ width, height, originalBytes: bytes.length, bytes: kino.length,
  vp8Bytes: frame.length, originalAlpha: alphaBytes, codedAlpha: kino.length - frame.length - 20 }));
