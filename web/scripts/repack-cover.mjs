// Build an alternative for one *known*, centred object-fit:cover slot.
// Retain a symmetric crop so the centre never moves by half a pixel.
// This does not change the full asset, the KNL4 decoder or its runtime.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { isMain } from "./is-main.mjs";
import { encode } from "./knl3/encode.mjs";
import { repackParallel } from "./repack-parallel.mjs";
import { MODEL, dimensions } from "../src/knl4-framing.js";
import { decodeLossless } from "../src/learned.js";
import { decodeParallel } from "../src/parallel.js";

const sha = bytes => createHash("sha256").update(bytes).digest("hex");
const module = new WebAssembly.Module(readFileSync(new URL("./knl3/encode.wasm", import.meta.url)));

export function coverRect(width, height, slot, guard = 0) {
  dimensions(width, height);
  const { width: w, height: h } = slot;
  assert([w, h].every(v => Number.isInteger(v) && v >= 1 && v <= 16384), "invalid display dimensions");
  assert(Number.isInteger(guard) && guard >= 0 && guard <= 8192, "invalid sample guard");
  // The cover scale is max(w / width, h / height). Remove only matched
  // pairs of entirely clipped source columns or rows, before resampling.
  const excess = width * h - height * w;
  const left = Math.max(0, Math.floor(excess / (2 * h)) - guard);
  const top = Math.max(0, Math.min(Math.floor((height - 4) / 2), Math.floor(-excess / (2 * w)) - guard));
  const result = { left, top, width: width - 2 * left, height: height - 2 * top };
  dimensions(result.width, result.height);
  return result;
}

export function coverVariant(bytes, slot, guard = 0) {
  assert(bytes instanceof Uint8Array && bytes.length >= 20 && bytes[8] === 1,
    "expected opaque three-plane KNL3");
  const h = new DataView(bytes.buffer, bytes.byteOffset, 20);
  const width = h.getUint16(4, true), height = h.getUint16(6, true);
  const crop = coverRect(width, height, slot, guard);
  const source = decodeLossless(bytes, { width, height });
  const retained = new Uint8ClampedArray(4 * crop.width * crop.height);
  const stride = 4 * crop.width;
  for (let y = 0; y < crop.height; y++) {
    const start = 4 * ((y + crop.top) * width + crop.left);
    retained.set(source.rgba.subarray(start, start + stride), y * stride);
  }
  // The probabilities may be less efficient at a new origin. Encoding
  // from the original samples guarantees the new file is independently
  // decodable. Never slice entropy bytes or train a second model.
  const fixed = bytes.subarray(20, 20 + MODEL);
  const single = crop.left || crop.top ?
    encode(module, retained, crop.width, crop.height, 1, fixed) : Uint8Array.from(bytes);
  const { data: parallel, info } = repackParallel(single);
  for (const [decode, file] of [[decodeLossless, single], [decodeParallel, parallel]]) {
    const { rgba } = decode(file, crop);
    assert(Buffer.from(rgba).equals(Buffer.from(retained)), "cropped reconstruction changed pixels");
  }
  const manifest = { version: 1, source: { width, height, sha256: sha(bytes) },
    slot: { width: slot.width, height: slot.height }, guard, crop, rgba: sha(retained), cuts: info.cuts };
  return { manifest, single, parallel, rgba: retained };
}

export async function buildCover(bytes, slot, guard = 0) {
  const sharp = createRequire(import.meta.url)("sharp");
  const { manifest, single, parallel, rgba } = coverVariant(bytes, slot, guard);
  const { width, height } = manifest.crop;
  const raw = { width, height, channels: 4 };
  const make = () => sharp(rgba, { raw }).removeAlpha();
  const png = await make().png().toBuffer();
  const webp = await make().webp({ lossless: true, effort: 6 }).toBuffer();
  for (const image of [png, webp])
    assert((await sharp(image).ensureAlpha().raw().toBuffer()).equals(Buffer.from(rgba)), "native crop mismatch");
  const files = new Map([["single.kino", single], ["parallel.kino", parallel],
    ["source.png", png], ["fallback.webp", webp]]);
  manifest.files = Object.fromEntries([...files].map(([name, data]) =>
    [name, { bytes: data.length, sha256: sha(data) }]));
  return { files, manifest };
}

if (isMain(import.meta)) {
  const [file, shape, out, padding = "0"] = process.argv.slice(2);
  assert(file && out && process.argv.length <= 6 && /^[1-9]\d*x[1-9]\d*$/.test(shape) && /^\d+$/.test(padding),
    "usage: repack-cover.mjs OPAQUE_KNL3.kino SLOT_WIDTHxHEIGHT NEW_DIRECTORY [GUARD_PX]");
  const [width, height] = shape.split("x").map(Number);
  const { files, manifest } = await buildCover(readFileSync(file), { width, height }, Number(padding));
  mkdirSync(out, { mode: 0o700 });
  const put = (name, data) => writeFileSync(join(out, name), data, { mode: 0o600, flag: "wx" });
  for (const [name, data] of files) put(name, data);
  put("manifest.json", JSON.stringify(manifest, null, 2) + "\n");
  console.log(JSON.stringify(manifest));
}
