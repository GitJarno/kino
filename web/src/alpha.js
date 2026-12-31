// KNA1 preserves an existing VP8 key frame and predicts its exact alpha
// separately. The browser receives a reconstructed, unfiltered WebP image.
import { decodeAlphaMask, dimensions } from "./alpha-mask.js";
import { check, checkFrame, maskLimit, view } from "./alpha-shared.js";
import { checksum } from "./lossless-shared.js";

export { decodeAlphaMask };

function header(bytes, expected) {
  const d = view(bytes);
  check(bytes.length >= 20 && d.getUint32(0) === 0x4b4e4131);
  const width = d.getUint16(4, true), height = d.getUint16(6, true);
  dimensions(width, height);
  if (expected) check(width === expected.width && height === expected.height);
  const mask = d.getUint32(8, true), frame = d.getUint32(12, true);
  const n = width * height;
  check(mask >= 53 && mask <= maskLimit(n) && frame >= 11 && frame <= n * 2 + 65536);
  return { width, height, end: 20 + mask, size: 20 + mask + frame };
}

function rebuild(bytes, { width, height, end, size }, alpha) {
  check(size === bytes.length && view(bytes).getUint32(16, true) === checksum(bytes));
  const frame = bytes.subarray(end);
  checkFrame(frame, width, height);
  alpha ??= decodeAlphaMask(bytes.subarray(20, end), width, height);
  // RIFF chunks each have a 32-bit little-endian payload length and are
  // padded to an even offset. ALPH adds one zero flag byte before the plane.
  const length = alpha.length + 1, color = 38 + length + (length & 1);
  const webp = new Uint8Array(color + 8 + frame.length + (frame.length & 1));
  const d = view(webp);
  d.setUint32(0, 0x52494646); // RIFF
  d.setUint32(4, webp.length - 8, true);
  d.setUint32(8, 0x57454250); // WEBP
  d.setUint32(12, 0x56503858); // VP8X
  webp[16] = 10;
  webp[20] = 16;
  d.setUint16(24, width - 1, true);
  d.setUint16(27, height - 1, true);
  d.setUint32(30, 0x414c5048); // ALPH
  d.setUint32(34, length, true);
  webp.set(alpha, 39);
  d.setUint32(color, 0x56503820); // VP8
  d.setUint32(color + 4, frame.length, true);
  webp.set(frame, color + 8);
  return webp;
}

export function toWebP(bytes, expected) {
  check(bytes instanceof Uint8Array);
  return rebuild(bytes, header(bytes, expected));
}

/** Start the mask as soon as its last byte arrives. Only a verified
 * complete image is returned to the native WebP implementation. */
export async function toWebPStream(stream, expected) {
  const reader = stream.getReader();
  let bytes = new Uint8Array(20), parsed, alpha, used = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      check(value instanceof Uint8Array);
      let at = 0;
      if (!parsed) {
        at = Math.min(value.length, 20 - used);
        bytes.set(value.subarray(0, at), used);
        used += at;
        if (used < 20) continue;
        parsed = header(bytes, expected);
        const data = new Uint8Array(parsed.size);
        data.set(bytes);
        bytes = data;
      }
      check(used + value.length - at <= parsed.size);
      bytes.set(value.subarray(at), used);
      used += value.length - at;
      if (!alpha && used >= parsed.end && used < parsed.size)
        alpha = decodeAlphaMask(bytes.subarray(20, parsed.end), parsed.width, parsed.height);
    }
    check(parsed && used === parsed.size);
    return rebuild(bytes, parsed, alpha);
  } catch (error) {
    await reader.cancel(error).catch(() => {});
    throw error;
  } finally { reader.releaseLock(); }
}
