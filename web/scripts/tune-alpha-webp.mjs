// Offline control for the same static WebP inputs as KNA1. Only ALPH changes.
// Usage: node web/scripts/tune-alpha-webp.mjs INPUT.webp [OUTPUT.webp]
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { readFile, stat, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { isMain } from "./is-main.mjs";
import { splitWebP } from "../src/encode-alpha.js";

const require = createRequire(import.meta.url);
const sha256 = bytes => createHash("sha256").update(bytes).digest("hex");

export async function tuneWebPAlpha(source) {
  const { width, height, frame, alphaBytes } = splitWebP(source);
  const sharp = require("sharp");
  async function rgba(bytes) {
    const { data, info } = await sharp(bytes, { limitInputPixels: width * height, failOn: "warning" })
      .ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    assert(info.width === width && info.height === height && info.channels === 4 && data.length === width * height * 4);
    return data;
  }

  function cwebp(options, input) {
    return new Promise((resolve, reject) => {
      const child = execFile("cwebp", options, {
        encoding: "buffer", env: { PATH: process.env.PATH },
        maxBuffer: 8 * width * height + 65536, timeout: 300000
      }, (error, bytes) => {
        if (error) reject(new Error("cwebp failed or timed out (" + (error.code || error.signal) + ")"));
        else resolve(bytes);
      });
      child.stdin.on("error", reject);
      child.stdin.end(input);
    });
  }

  const expected = await rgba(source);
  const alpha = Buffer.alloc(width * height);
  for (let i = 0; i < alpha.length; i++) alpha[i] = expected[4 * i + 3];
  const color = source.subarray(38 + alphaBytes + (alphaBytes & 1));
  const candidates = [];
  let best = source, selected = "original";

  async function consider(name, payload) {
    // VP8X and the complete padded VP8 chunk come from the original.
    const webp = Buffer.concat([source.subarray(0, 38), payload, Buffer.alloc(payload.length & 1), color]);
    webp.writeUInt32LE(webp.length - 8, 4);
    webp.writeUInt32LE(payload.length, 34);
    assert(Buffer.compare(frame, splitWebP(webp).frame) === 0, name + " changed VP8");
    assert(expected.equals(await rgba(webp)), name + " changed decoded RGBA");
    candidates.push({ name, alphaBytes: payload.length, flags: payload[0], bytes: webp.length, sha256: sha256(webp) });
    if (webp.length < best.length) {
      selected = name;
      best = webp;
    }
  }

  await consider("original", source.subarray(38, 38 + alphaBytes));
  await consider("raw", Buffer.concat([Buffer.of(0), alpha]));
  const version = (await cwebp(["-version"])).toString().trim().split(/\s/)[0];
  const transparent = alpha.some(v => v < 255);
  if (transparent) {
    // Search all effort levels with exhaustive alpha filtering, plus
    // both other filter settings at cwebp's default effort. Throw away
    // the newly encoded color frame, even when it would be smaller.
    const options = [6, 5, 4, 3, 2, 1, 0].map(m => [m, "best"]);
    options.push([4, "fast"], [4, "none"]);
    for (const [method, filter] of options) {
      const encoded = await cwebp(["-quiet", "-m", String(method), "-alpha_method", "1",
        "-alpha_q", "100", "-alpha_filter", filter, "-o", "-", "--", "-"], source);
      const candidate = splitWebP(encoded);
      assert(candidate.width === width && candidate.height === height);
      await consider(filter + "-m" + method, encoded.subarray(38, 38 + candidate.alphaBytes));
    }
  }

  // A compressed ALPH payload is a flag byte and a headerless VP8L
  // image whose green samples are the filtered alpha residuals. Try
  // cwebp's highest standalone lossless preset with all four predictors.
  const header = Buffer.from("P6\n" + width + " " + height + "\n255\n");
  const ppm = Buffer.alloc(header.length + 3 * alpha.length);
  header.copy(ppm);
  for (let filter = 0; filter < 4; filter++) {
    for (let i = 0; i < alpha.length; i++) {
      const first = i % width === 0;
      const left = first ? 0 : alpha[i - 1], top = i < width ? 0 : alpha[i - width];
      const prediction = !filter ? 0 : first ? top : i < width || filter === 1 ? left : filter === 2 ? top :
        Math.max(0, Math.min(255, left + top - alpha[i - width - 1]));
      ppm[header.length + i * 3 + 1] = (alpha[i] - prediction) & 255;
    }
    const encoded = await cwebp(["-quiet", "-z", "9", "-o", "-", "--", "-"], ppm);
    assert(encoded.length >= 26 && encoded.toString("ascii", 0, 4) === "RIFF" &&
      encoded.readUInt32LE(4) + 8 === encoded.length && encoded.toString("ascii", 8, 16) === "WEBPVP8L");
    const length = encoded.readUInt32LE(16);
    assert(length > 5 && 20 + length + (length & 1) === encoded.length && encoded[20] === 47 &&
      encoded.readUInt32LE(21) === (width - 1) + (height - 1) * 16384);
    const payload = Buffer.concat([Buffer.of(1 | (filter << 2)), encoded.subarray(25, 20 + length)]);
    await consider("vp8l-z9-f" + filter, payload);
  }

  return { webp: best, report: { width, height, transparent, cwebp: version, libwebp: sharp.versions.webp, candidates,
    originalBytes: source.length, bytes: best.length, selected, vp8Bytes: frame.length,
    vp8Sha256: sha256(frame), rgbaSha256: sha256(expected), outputSha256: sha256(best) } };
}

if (isMain(import.meta)) {
  const args = process.argv.slice(2);
  assert((args.length === 1 || args.length === 2) && args.every(a => a && !a.startsWith("-")),
    "usage: node web/scripts/tune-alpha-webp.mjs INPUT.webp [OUTPUT.webp]");
  const [input, output] = args;
  const file = await stat(input);
  assert(file.isFile() && file.size <= 64 * 1024 * 1024, "expected a WebP file up to 64 MiB");
  const source = await readFile(input);
  require("sharp").concurrency(1);
  const { webp, report } = await tuneWebPAlpha(source);
  if (output) await writeFile(output, webp, { flag: "wx", mode: 0o600 });
  console.log(JSON.stringify(report));
}
