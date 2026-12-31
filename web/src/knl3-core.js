export const HEADER = 20,
  MAGIC = 0x4b4e4c33,
  LIMIT = 8 + 16 * 8192;
export function check(value) {
  if (!value) throw Error("Invalid KNL3 image");
}

export function checksum(bytes, previous) {
  let a = previous === undefined ? 1 : previous & 65535,
    b = previous >>> 16;
  for (let i = 0; i < bytes.length; ) {
    if (previous === undefined && i === 16) i = 20;
    const end = Math.min(previous === undefined && i === 0 ? 16 : i + 3800, bytes.length);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return (b * 65536 + a) >>> 0;
}

export function reader(module, expected) {
  const wasm = new WebAssembly.Instance(module).exports;
  const bytes = new Uint8Array(wasm.memory.buffer, wasm.buf(), LIMIT);
  const out = new Uint8Array(wasm.memory.buffer, wasm.out(), 8192 * 4);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let fill = 0,
    need = HEADER,
    width,
    height,
    planes,
    groupPixels,
    total,
    wanted,
    sum,
    rgba,
    pos = 0;
  return {
    write(chunk) {
      check(chunk instanceof Uint8Array);
      for (let offset = 0; offset < chunk.length; ) {
        check(total !== 0);
        const n = Math.min(need - fill, chunk.length - offset);
        bytes.set(chunk.subarray(offset, offset + n), fill);
        fill += n;
        offset += n;
        if (fill < need) return;
        if (!rgba) {
          if (need === HEADER) {
            check(view.getUint32(0) === MAGIC);
            width = view.getUint16(4, true);
            height = view.getUint16(6, true);
            check(width && width <= 8192 && height && height <= 8192 && width * height <= 8388608);
            check(!expected || (width === expected.width && height === expected.height));
            const flags = bytes[8];
            check(flags < 8 && (flags & 5) !== 5 && bytes[9] && bytes[9] <= 96);
            planes = (flags & 2 ? 2 : 4) - (flags & 1);
            groupPixels = width * Math.floor(8192 / width);
            need = view.getUint16(10, true);
            total = view.getUint32(12, true);
            wanted = view.getUint32(16, true);
            const groups = Math.ceil(height / Math.floor(8192 / width));
            check(
              need >= 24 &&
                need <= 32768 &&
                total >= need + 8 * groups &&
                total <= need + 8 * groups + width * height * planes * 4,
            );
            continue;
          }
          check(wasm.init(width, height, bytes[8], need, bytes[9]));
          rgba = new Uint8ClampedArray(width * height * 4);
        } else {
          if (need === 8) {
            need = view.getUint32(0, true);
            const pixels = Math.min(groupPixels, (rgba.length - pos) / 4);
            check(pixels && need >= 8 && !(need & 1) && need <= total && need <= 8 + 4 * planes * pixels);
            if (need > 8) continue;
          }
          const len = wasm.group(need);
          check(len && pos + len <= rgba.length);
          rgba.set(out.subarray(0, len), pos);
          pos += len;
          check((pos === rgba.length) === (total === need));
        }
        sum = checksum(bytes.subarray(0, need), sum);
        total -= need;
        fill = 0;
        need = 8;
      }
    },
    finish() {
      check(rgba && total === 0 && pos === rgba.length && sum === wanted);
      return { width, height, rgba };
    },
  };
}
