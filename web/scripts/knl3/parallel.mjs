import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { encode } from "./encode.mjs";
import { decodeLossless } from "../../src/learned.js";
import { checksum } from "../../src/knl3-core.js";
import { BANDS, COMMON, MODEL, PREFIX, SIGN, chunks, dimensions, header } from "../../src/knl4-framing.js";

const kernel = new WebAssembly.Module(readFileSync(new URL("./encode.wasm", import.meta.url)));

// Phase units are 1/65536 cycle. Prefer the smaller offset on exact
// ties, then the earlier row. This is encoder policy, never a decoder rule.
export function boundaries(height, dy, align = true) {
  dimensions(1, height);
  assert(Number.isInteger(dy) && dy >= 0 && dy <= 65535);
  const cuts = [0];
  for (let k = 1; k < BANDS; k++) {
    const center = Math.round(height * k / BANDS), reach = align ? Math.floor(height / 32) : 0;
    let score = Infinity, at;
    for (let row = center - reach; row <= center + reach; row++) {
      const phi = (dy * row) & 65535;
      const next = Math.min(phi, 65536 - phi) + Math.abs(row - center) * 64;
      if (next < score || (next === score && Math.abs(row - center) < Math.abs(at - center))) {
        score = next;
        at = row;
      }
    }
    assert(at > cuts.at(-1) && at < height);
    cuts.push(at);
  }
  return [...cuts, height];
}

export function encodeBands(previous, width, height, align = true) {
  dimensions(width, height);
  assert.equal(previous[8], 1, "the prototype accepts opaque, three-plane KNL3 only");
  const { rgba } = decodeLossless(previous, { width, height });
  const params = previous.subarray(20, 20 + MODEL);
  return { ...packBands(rgba, width, height, params, align), rgba };
}

export function packBands(rgba, width, height, params, align = true) {
  dimensions(width, height);
  assert((rgba instanceof Uint8Array || rgba instanceof Uint8ClampedArray) && rgba.length === 4 * width * height);
  assert(params instanceof Uint8Array && params.length === MODEL);
  const cuts = boundaries(height, params[2] + 256 * params[3], align);
  const bands = cuts.slice(1).map((end, i) => {
    const image = rgba.subarray(4 * width * cuts[i], 4 * width * end);
    return encode(kernel, image, width, end - cuts[i], 1, params);
  });
  const lengths = bands.map(b => b.length - 20 - MODEL);
  const data = new Uint8Array(PREFIX + lengths.reduce((n, k) => n + k, 0));
  const v = new DataView(data.buffer);
  v.setUint32(0, SIGN);
  v.setUint16(4, width, true);
  v.setUint16(6, height, true);
  data[8] = 1;
  data[9] = BANDS;
  v.setUint16(10, PREFIX, true);
  v.setUint32(12, data.length, true);
  for (const [i, band] of bands.entries()) data.set(band.subarray(0, 20), 20 + 20 * i);
  data.set(params, COMMON);
  v.setUint32(16, checksum(data.subarray(0, PREFIX)), true);
  header(data.subarray(0, PREFIX), width, height);
  let offset = PREFIX;
  for (const [i, a, b] of chunks(lengths)) {
    data.set(bands[i].subarray(20 + MODEL + a, 20 + MODEL + b), offset);
    offset += b - a;
  }
  assert.equal(offset, data.length);
  return { data, cuts, bands };
}
