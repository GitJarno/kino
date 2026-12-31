// Convert a fitted opaque RGB KNL3 hero without fitting a new network.
// Round-trip both ways before exclusively creating the destination.
import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { isMain } from "./is-main.mjs";
import { encodeBands } from "./knl3/parallel.mjs";
import { decodeLossless } from "../src/learned.js";
import { decodeParallel } from "../src/parallel.js";
import { dimensions } from "../src/knl4-framing.js";

export function repackParallel(bytes) {
  assert(bytes instanceof Uint8Array && bytes.length >= 20 && bytes[8] === 1,
    "KNL4 requires an opaque, three-plane KNL3 input");
  const v = new DataView(bytes.buffer, bytes.byteOffset, 20);
  const width = v.getUint16(4, true), height = v.getUint16(6, true);
  dimensions(width, height);
  const { data, cuts } = encodeBands(bytes, width, height);
  const restored = decodeParallel(data, { width, height });
  const expected = decodeLossless(bytes, { width, height });
  assert(Buffer.from(expected.rgba).equals(Buffer.from(restored.rgba)), "KNL4 pixel mismatch");
  return { data, info: { profile: "KNL4", width, height, cuts, inputBytes: bytes.length, bytes: data.length } };
}

if (isMain(import.meta)) {
  const [src, dest] = process.argv.slice(2);
  assert(src && dest && process.argv.length === 4, "usage: repack-parallel.mjs OPAQUE_KNL3.kino NEW_KNL4.kino");
  const { data, info } = repackParallel(await readFile(src));
  await writeFile(dest, data, { flag: "wx" });
  console.log(JSON.stringify(info));
}
