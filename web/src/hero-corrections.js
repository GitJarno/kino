// KPR1 v1. The KNP3 stage-3 offset is the end of the neural payload.
// The remainder is sorted, nonoverlapping, single-row RGB8 runs. They
// replace final opaque pixels before the first full-frame presentation.
import { parseHeader } from "./parser.js";

const baseMagic = [75, 78, 80, 51];
export const repairMagic = [75, 80, 82, 49];

function check(ok) { if (!ok) throw Error("Invalid KPR1 repair"); }

export function readHeader(bytes) {
  check(bytes instanceof Uint8Array && bytes.length >= 32);
  if (!repairMagic.every((v, i) => bytes[i] === v)) return { h: parseHeader(bytes), repaired: false };
  const clean = new Uint8Array(bytes.subarray(0, 32));
  clean.set(baseMagic);
  return { h: parseHeader(clean), repaired: true };
}

export function readRuns(bytes, { width, height, stage3End }) {
  const size = bytes.length - stage3End;
  check(size >= 7 && size <= 57344);
  const runs = [], data = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  const rgba = new Uint8Array(Math.floor(size / 3) * 4);
  let i = stage3End, end = 0, at = 0;
  while (i < bytes.length) {
    check(runs.length < 2048 && i + 4 <= bytes.length);
    const word = data.getUint32(i, true), pixel = word & 0xffffff, n = (word >>> 24) + 1;
    i += 4;
    check(pixel >= end && pixel + n <= width * height && pixel % width + n <= width &&
      i + 3 * n <= bytes.length && at + 4 * n <= 65536);
    runs.push({ src: at, dst: pixel * 4, length: n * 4 });
    for (let j = 0; j < n; j++) {
      rgba[at++] = bytes[i++];
      rgba[at++] = bytes[i++];
      rgba[at++] = bytes[i++];
      rgba[at++] = 255;
    }
    end = pixel + n;
  }
  return { rgba: rgba.subarray(0, at), runs };
}

// Reference reconstruction after normal KNP3 decoding. The KNP3 bytes
// and the input pixel buffer remain unchanged.
export function separate(bytes) {
  const { h, repaired } = readHeader(bytes);
  check(repaired && h.mode === 0 && h.primaries === 0);
  const patches = readRuns(bytes, h);
  const base = new Uint8Array(bytes.subarray(0, h.stage3End));
  base.set(baseMagic);
  return { base, h, patches };
}

export function corrected(pixels, { h, patches }) {
  check((pixels instanceof Uint8Array || pixels instanceof Uint8ClampedArray) &&
    pixels.length === h.width * h.height * 4);
  const out = new Uint8Array(pixels);
  for (const { src, dst, length } of patches.runs)
    out.set(patches.rgba.subarray(src, src + length), dst);
  return out;
}
