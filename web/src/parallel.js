// Synchronous KNL4 decoder for build-time verification and callers
// that already own the complete file. Web display uses four workers.
import { check } from "./knl3-core.js";
import { bandReader } from "./parallel-reader.js";
import { COMMON, MODEL, PREFIX, chunks, header } from "./knl4-framing.js";

export function decodeParallel(bytes, expected) {
  check(bytes instanceof Uint8Array && bytes.length >= PREFIX);
  const v = new DataView(bytes.buffer, bytes.byteOffset, PREFIX);
  const width = v.getUint16(4, true), height = v.getUint16(6, true);
  check(v.getUint32(12, true) === bytes.length);
  check(!expected || (expected.width === width && expected.height === height));
  const { lengths, heights } = header(bytes.subarray(0, PREFIX), width, height);
  const input = lengths.map((n, k) => {
    const data = new Uint8Array(20 + MODEL + n);
    data.set(bytes.subarray(20 + 20 * k, 40 + 20 * k));
    data.set(bytes.subarray(COMMON, PREFIX), 20);
    return data;
  });
  let pos = PREFIX;
  for (const [k, a, b] of chunks(lengths)) {
    const next = pos + b - a;
    input[k].set(bytes.subarray(pos, next), 20 + MODEL + a);
    pos = next;
  }
  check(pos === bytes.length);
  const rgba = new Uint8ClampedArray(4 * width * height);
  let offset = 0;
  for (const [i, data] of input.entries()) {
    const sink = bandReader({ width, height: heights[i] });
    sink.write(data);
    const result = sink.finish();
    rgba.set(result.rgba, offset);
    offset += result.rgba.length;
  }
  check(offset === rgba.length);
  return { width, height, rgba };
}
