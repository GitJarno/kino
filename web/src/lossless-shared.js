// KNL1, Kino's independent lossless web profile. All operations here are integer
// operations. The two-row buffer carries prediction across network boundaries.
export const FIXED = 20, CONTEXTS = 648, SYMBOLS = 28, LEVELS = 4096;
export const OPAQUE = 1, GRAY = 2, HIDDEN = 4, EDGE = 8;
export const check = valid => { if (!valid) throw Error("Invalid KNL1 image"); };

export function dimensions(w, h) {
  check(Number.isInteger(w) && Number.isInteger(h) && w > 0 && h > 0 &&
    w <= 8192 && h <= 8192 && w * h <= 8388608);
}

// Adler-32 over both the header and the payload, omitting the checksum itself.
// The first 16 bytes precede the checksum. After the skipped field,
// reducing every 3800 bytes keeps both sums within positive int32 range.
// A continuation covers an entire group, with no skipped field.
export function checksum(bytes, previous) {
  let a = previous === undefined ? 1 : previous & 65535, b = previous >>> 16;
  for (let i = 0; i < bytes.length;) {
    if (previous === undefined && i === 16) i = FIXED;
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

export function raster(width, height, flags) {
  dimensions(width, height);
  const stride = width + 2;
  const rows = () => Array.from({ length: 4 }, () => new Uint8Array(2 * stride));
  const plane = rows();
  if (flags & OPAQUE) plane[0].fill(255);
  if (flags & GRAY) { plane[2].fill(128); plane[3].fill(128); }
  return {
    width, height, flags, plane, errors: rows(), group: Math.floor(8192 / width),
    y: 0, stride, rgba: new Uint8ClampedArray(width * height * 4),
  };
}

// Shared prediction for the encoder and decoder. Positions 0 and width + 1
// are border sentinels. The encoder records symbols through its callback.
// The decoder keeps the rANS state in local int32 registers for a full row.
function scanPlane(state, ch, row, prev, idx, record, model) {
  const { width, flags, plane, errors } = state;
  const p = plane[ch], err = errors[ch], alpha = plane[0];
  let s, pos, tab, map, view, limit;
  if (model) ({ s, pos, tab, map, view, limit } = model);
  const holes = ch && !(flags & (HIDDEN | OPAQUE));
  const edge = !ch && (flags & EDGE), base = ch * 162;
  let left = 0, error = 0;
  for (let x = 0; x < width; x++) {
    const i = row + x, up = prev + x;
    if (holes && !alpha[i]) {
      p[i] = err[i] = left = error = 0;
      continue;
    }
    let l = left, t = p[up], nw = p[up - 1];
    if (holes) {
      if (!alpha[i - 1]) l = alpha[up] ? t : alpha[up + 1] ? p[up + 1] : 128;
      if (!alpha[up]) t = l;
      if (!alpha[up - 1]) nw = t;
    }
    // lo + hi - nw is l + t - nw clamped between l and t, even
    // when nw is itself the minimum or maximum. Reuse both for spread.
    const lo = Math.min(l, t, nw), hi = Math.max(l, t, nw);
    const pred = edge
      ? (Math.abs(l - nw) > Math.abs(t - nw) ? l : t)
      : hi + lo - nw;
    const spread = hi - lo;
    const kind = ch ? +(alpha[i] < 255) : +(pred !== 0 && pred !== 255);
    const ctx = base + kind * 81 + 9 * (32 - Math.clz32(spread)) + Math.max(error, err[up]);
    let z;
    if (!model) z = record(ctx, pred, ch, idx + x);
    else {
      const code = tab[map[ctx] << 12 | (s & 4095)];
      // s stores the bits of a u32. Use logical shifts for its quotient
      // and the normalization check. The update always fits in 32 bits.
      s = (Math.imul((code >>> 12) & 8191, s >>> 12) + (s & 4095) - (code & 4095)) | 0;
      if (!(s >>> 16)) {
        check(pos + 2 <= limit);
        s = (s << 16) | view.getUint16(pos, true);
        pos += 2;
      }
      z = code >>> 25;
      if (z >= 8) {
        const n = (z >>> 2) - 1;
        z = (((z & 3) | 4) << n) + (s & ((1 << n) - 1));
        s >>>= n;
        if (!(s >>> 16)) {
          check(pos + 2 <= limit);
          s = (s << 16) | view.getUint16(pos, true);
          pos += 2;
        }
      }
    }
    err[i] = error = 32 - Math.clz32(z);
    p[i] = left = (pred + ((z >>> 1) ^ -(z & 1))) & 255;
  }
  if (model) { model.s = s; model.pos = pos; }
}

export function scan(state, record, model) {
  const { width, height, stride, flags, plane, rgba } = state;
  const pivot = flags >> 4;
  const red = pivot === 1 ? 1 : 0, green = pivot === 1 ? 0 : pivot === 2 ? 2 : 1, blue = pivot === 2 ? 1 : 2;
  const [alpha, pivotPlane, redPlane, bluePlane] = plane;
  const end = Math.min(height, state.y + state.group);
  for (let y = state.y; y < end; y++) {
    const row = (y & 1) * stride + 1, prev = stride + 2 - row;
    for (let ch = flags & OPAQUE; ch < (flags & GRAY ? 2 : 4); ch++) {
      scanPlane(state, ch, row, prev, y * width, record, model);
    }
    for (let x = 0, j = 4 * y * width; x < width; x++, j += 4) {
      const i = row + x;
      if (!alpha[i] && !(flags & HIDDEN)) continue;
      const r = redPlane[i] - 128, b = bluePlane[i] - 128;
      const g = pivotPlane[i] - (pivot === 3 ? (77 * r + 29 * b + 128) >> 8 : 0);
      rgba[j + red] = (g + r) & 255;
      rgba[j + green] = g & 255;
      rgba[j + blue] = (g + b) & 255;
      rgba[j + 3] = alpha[i];
    }
  }
  state.y = end;
}
