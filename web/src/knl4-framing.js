// Experimental KNL4 envelope. The inner KNL3 model has exactly three
// color planes and no alpha. It includes the two phase increments.
import { MAGIC, check, checksum } from "./knl3-core.js";

export const SIGN = 0x4b4e4c34, BANDS = 4, MODEL = 4972, COMMON = 20 * (1 + BANDS), PREFIX = COMMON + MODEL;

export function dimensions(w, h) {
  check(Number.isInteger(w) && Number.isInteger(h) && w > 0 && h >= BANDS &&
    w <= 8192 && h <= 8192 && w * h <= 2097152);
}

// Each round advances every band by the same fraction of its compressed
// bytes, up to 8192 B. No file-controlled offsets or unbounded chunk list.
export function* chunks(lengths) {
  const count = Math.ceil(Math.max(...lengths) / 8192);
  for (let r = 0; r < count; r++) for (let k = 0; k < BANDS; k++) {
    const n = lengths[k], a = Math.floor(r * n / count), b = Math.floor((r + 1) * n / count);
    if (b > a) yield [k, a, b];
  }
}

export function header(prefix, width, height) {
  dimensions(width, height);
  check(prefix.length === PREFIX);
  const v = new DataView(prefix.buffer, prefix.byteOffset, PREFIX);
  const half = i => v.getUint16(i, true), word = i => v.getUint32(i, true);
  check(v.getUint32(0) === SIGN && half(4) === width && half(6) === height &&
    prefix[8] === 1 && prefix[9] === BANDS && half(10) === PREFIX && word(16) === checksum(prefix));
  const lengths = [], heights = [];
  let rows = 0, bytes = PREFIX;
  for (let i = 20; i < COMMON; i += 20) {
    const h = half(i + 6), end = half(i + 10), total = word(i + 12);
    check(v.getUint32(i) === MAGIC && half(i + 4) === width && h && h <= height &&
      prefix[i + 8] === 1 && prefix[i + 9] && prefix[i + 9] <= 96);
    const groups = Math.ceil(h / Math.floor(8192 / width));
    check(end >= 20 + MODEL + 164 && end <= 32768 && total >= end + 8 * groups &&
      total <= end + 8 * groups + 12 * width * h);
    const n = total - 20 - MODEL;
    rows += h;
    bytes += n;
    heights.push(h);
    lengths.push(n);
  }
  check(rows === height && bytes === word(12));
  return { heights, lengths };
}

// Hand out fresh, transferable buffers. An arbitrary network chunk can
// straddle any part of the framing. Verify EOF before publishing any band.
export async function distribute(stream, width, height, push) {
  const reader = stream.getReader();
  let pos = 0, chunk = new Uint8Array();
  async function take(n) {
    const part = new Uint8Array(n);
    for (let i = 0; i < n; ) {
      if (pos === chunk.length) {
        const { done, value } = await reader.read();
        check(!done && value instanceof Uint8Array);
        chunk = value;
        pos = 0;
      }
      const m = Math.min(n - i, chunk.length - pos);
      part.set(chunk.subarray(pos, pos + m), i);
      i += m;
      pos += m;
    }
    return part;
  }
  try {
    const prefix = await take(PREFIX), { heights, lengths } = header(prefix, width, height);
    for (let i = 0; i < BANDS; i++) {
      const part = new Uint8Array(20 + MODEL);
      part.set(prefix.subarray(20 + i * 20, 40 + i * 20));
      part.set(prefix.subarray(COMMON), 20);
      push(i, part);
    }
    for (const [i, a, b] of chunks(lengths)) push(i, await take(b - a));
    check(pos === chunk.length);
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return heights;
      check(value instanceof Uint8Array && !value.length);
    }
  } catch (error) {
    reader.cancel(error).catch(() => {});
    throw error;
  } finally { reader.releaseLock(); }
}
