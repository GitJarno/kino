import { check, checkFrame, maskLimit, view } from "./alpha-shared.js";
import { encodeAlphaMask } from "./encode-alpha-mask.js";
import { dimensions } from "./alpha-mask.js";
import { checksum } from "./lossless-shared.js";

export { encodeAlphaMask };

// The source profile deliberately excludes metadata, animation, color
// profiles, orientation and ambiguous chunk order. Retain the native source
// if it cannot be represented losslessly by this exact-alpha profile.
export function splitWebP(source) {
  check(source instanceof Uint8Array && source.length >= 58);
  const d = view(source);
  check(d.getUint32(0) === 0x52494646 && d.getUint32(4, true) + 8 === source.length &&
    d.getUint32(8) === 0x57454250 && d.getUint32(12) === 0x56503858 &&
    d.getUint32(16, true) === 10 && d.getUint32(20, true) === 16 && !source[26] && !source[29]);
  const width = 1 + d.getUint16(24, true), height = 1 + d.getUint16(27, true);
  dimensions(width, height);
  const alphaBytes = d.getUint32(34, true), flag = source[38], pos = 38 + alphaBytes + (alphaBytes & 1);
  // A level-reduced ALPH may be dithered by a decoder. The raw ALPH
  // reconstruction carries no preprocessing hint, so never discard one.
  check(d.getUint32(30) === 0x414c5048 && alphaBytes > 1 && (flag & 0xf2) === 0 &&
    ((flag & 1) || alphaBytes === 1 + width * height) && pos + 8 <= d.byteLength &&
    (!(alphaBytes & 1) || source[pos - 1] === 0) && d.getUint32(pos) === 0x56503820);
  const frameBytes = d.getUint32(pos + 4, true);
  check(pos + 8 + frameBytes + (frameBytes & 1) === source.length &&
    (!(frameBytes & 1) || !source.at(-1)));
  const frame = source.subarray(pos + 8, pos + 8 + frameBytes);
  checkFrame(frame, width, height);
  return { width, height, frame, alphaBytes };
}

/** Supply the exact straight 8-bit alpha plane from a trusted WebP decoder.
 * The caller must verify the assembled WebP against that same source. */
export function encodeAlpha(source, alpha) {
  const { width, height, frame } = splitWebP(source);
  const mask = encodeAlphaMask(alpha, width, height);
  check(mask.length <= maskLimit(width * height));
  const bytes = new Uint8Array(20 + mask.length + frame.length), d = view(bytes);
  d.setUint32(0, 0x4b4e4131);
  d.setUint16(4, width, true);
  d.setUint16(6, height, true);
  d.setUint32(8, mask.length, true);
  d.setUint32(12, frame.length, true);
  bytes.set(mask, 20);
  bytes.set(frame, 20 + mask.length);
  d.setUint32(16, checksum(bytes), true);
  return bytes;
}
