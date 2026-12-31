// NF alpha plane for KNA1. The writer and reader share the integer
// prediction rules. Only the reader is needed by the browser.
const check = ok => { if (!ok) throw Error("Invalid NF alpha mask"); };

export function dimensions(w, h) {
  check(Number.isInteger(w) && Number.isInteger(h) && w > 0 && h > 0 &&
    w <= 8192 && h <= 8192 && w * h <= 8388608);
}

// Three columns and two rows of zero padding cover the entire stencil,
// including two steps along either diagonal.
export function raster(w, h, masked, high) {
  const stride = w + 6, bw = (w + 7) >> 3, bh = (h + 7) >> 3;
  const blocks = new Uint8Array(bw * bh), classes = new Uint8Array((h + 4) * stride);
  if (!masked) {
    blocks.fill(1);
    for (let y = 0, i = 2 * stride + 3; y < h; y++, i += stride) classes.fill(1, i, i + w);
  }
  return { w, h, stride, bw, bh, blocks, classes, alpha: new Uint8Array(classes.length), masked, high };
}

function maskIndex(c, i, stride, value) {
  const u = i - stride, v = u - stride, other = 2 - value;
  const left = c[i - 1], top = c[u], right = c[u + 1];
  // Bits 0..10 test this class in raster context, 11..13 test the
  // opposite endpoint, and 14 separates transparent and high tests.
  return ((left === value) << 0) | ((c[i - 2] === value) << 1) | ((c[i - 3] === value) << 2) |
    ((top === value) << 3) | ((c[u - 1] === value) << 4) | ((right === value) << 5) |
    ((c[u - 2] === value) << 6) | ((c[u + 2] === value) << 7) |
    ((c[v] === value) << 8) | ((c[v - 1] === value) << 9) | ((c[v + 1] === value) << 10) |
    ((left === other) << 11) | ((top === other) << 12) | ((right === other) << 13) |
    (value ? 16384 : 0);
}

const priors = [136, 896, 2048, 3200, 3960];

// Class 0 is transparent, 2 is the chosen high value and 1 is residual.
// The encoder supplies class and block arrays and takes the emitted bits.
// The decoder reads a zero-terminated binary range code into these arrays.
export function scanClasses(state, bytes, writer) {
  const { w, h, stride, bw, bh, blocks, classes: c, alpha, high } = state;
  let range = 0xffffffff, code = 0, pos = 5;
  if (!writer) {
    code = bytes.getUint32(1);
    check(bytes.getUint8(0) === 0 && code < range);
  }

  function bit(table, key, actual) {
    // The low 12 bits are a probability in 1..4095. The update rule
    // preserves this interval, so both sides of the split stay positive.
    const packed = table[key], count = packed >>> 12;
    let prob = packed & 4095;
    const bound = (range >>> 12) * prob;
    const hit = writer ? actual : code < bound;
    if (hit) range = bound;
    else {
      range -= bound;
      if (writer) writer.low += bound;
      else code -= bound;
    }
    if (range < 16777216) {
      // NF normally emits one byte. A second is required only when
      // the range would be too small to compute the next 12-bit split.
      do {
        range *= 256;
        if (writer) writer.shift();
        else {
          check(pos < bytes.byteLength);
          code = code * 256 + bytes.getUint8(pos++);
        }
      } while (range < 4096);
    }
    const shift = count < 2 ? 1 : count < 5 ? 2 : count < 10 ? 3 : 5;
    prob += hit ? (4096 - prob) >> shift : -(prob >> shift);
    table[key] = (Math.min(count + 1, 10) << 12) | prob;
    return hit;
  }

  const blockProbs = new Uint16Array(18).fill(2048);
  for (let by = 0; by < bh; by++) {
    for (let bx = 0; bx < bw; bx++) {
      const i = by * bw + bx;
      const key = (bx ? blocks[i - 1] : 0) * 3 + (by ? blocks[i - bw] : 0);
      if (bit(blockProbs, key, blocks[i] === 0)) blocks[i] = 0;
      else if (high && bit(blockProbs, key + 9, blocks[i] === 2)) {
        blocks[i] = 2;
        for (let y = by * 8; y < Math.min(h, by * 8 + 8); y++) {
          const start = (y + 2) * stride + 3 + bx * 8;
          const end = start + Math.min(8, w - bx * 8);
          c.fill(2, start, end);
          alpha.fill(high, start, end);
        }
      } else blocks[i] = 1;
    }
  }

  const probs = new Uint16Array(32768);
  for (let k = 0; k < 16384; k++) {
    const near = (k & 1) + ((k >> 3) & 1) + ((k >> 4) & 1) + ((k >> 5) & 1);
    probs[k] = probs[k + 16384] = priors[near];
  }

  function maskRow(y) {
    const row = (y + 2) * stride + 3;
    for (let x = 0; x < w; x++) {
      if (!(x & 7) && blocks[(y >> 3) * bw + (x >> 3)] !== 1) { x += 7; continue; }
      const i = row + x;
      const first = high && c[i - 1] === 2 && c[i - stride] === 2 ? 2 : 0, second = 2 - first;
      const found = bit(probs, maskIndex(c, i, stride, first), c[i] === first) ? first :
        high && bit(probs, maskIndex(c, i, stride, second), c[i] === second) ? second : 1;
      c[i] = found;
      if (found === 2) alpha[i] = high;
    }
  }
  for (let y = 0; y < h; y++) maskRow(y);
  if (!writer) check(code === 0 && pos === bytes.byteLength);
}

function tables(view) {
  const count = view.getUint8(0);
  check(count > 0 && count <= 32);
  const map = new Uint8Array(288), table = new Uint32Array(count << 12);
  let p = 1;
  const byte = () => { check(p < view.byteLength); return view.getUint8(p++); };
  for (let i = 0; i < 288;) {
    const r = byte(), end = i + 1 + (r >> 5);
    check(end <= 288 && (r & 31) < count);
    map.fill(r & 31, i, end);
    i = end;
  }
  for (let k = 0; k < count; k++) {
    check(p + 4 <= view.byteLength);
    // Nonzero bitmap, ascending tokens, last frequency implicit.
    let used = view.getUint32(p, true);
    p += 4;
    check(used);
    let remaining = 4096, pos = k << 12;
    while (used) {
      const token = 31 - Math.clz32(used & -used);
      used &= used - 1;
      let f = remaining;
      if (used) {
        const a = byte();
        f = a < 128 ? a + 1 : (a & 127) + byte() * 128 + 1;
        check(f < remaining && (a < 128 || f > 128));
      }
      // Each slot packs the token, its frequency minus one and its start.
      table.fill((token << 24) | ((f - 1) << 12) | (4096 - remaining), pos, pos + f);
      pos += f;
      remaining -= f;
    }
  }
  check(p + 4 <= view.byteLength && !((view.byteLength - p) & 1));
  const initial = view.getInt32(p, true);
  check(initial >>> 16);
  return { view, table, map, initial, start: p + 4 };
}

// Predict the residual pixels using already decoded alpha and the complete
// class mask. Integer predictions carry four fractional bits.
export function scanResiduals(state, model, record) {
  const { w, h, stride: s, bw, blocks, classes: c, alpha: a, masked, high } = state;
  let view, table, map, rs, pos;
  if (model) ({ view, table, map, initial: rs, start: pos } = model);
  const index = new Uint8Array(256), values = new Uint8Array(256);
  let count = 0;
  for (let v = 0; v < 256; v++) {
    if (masked && (!v || v === high)) index[v] = Math.max(0, count - 1);
    else { index[v] = count; values[count++] = v; }
  }
  const last = count - 1, mean = new Int32Array(6561), seen = new Uint8Array(6561);
  // These two-row rings are part of NF's state. Skipped blocks leave
  // their slots untouched. Only edge residuals write pattern slots.
  const error = new Uint8Array(2 * s), pattern = new Uint16Array(2 * s);
  let bias = 0;

  // Unsigned 32-bit rANS state. Use signed JS bit operations internally
  // and unsigned shifts when testing the magnitude or extracting bits.
  function residual(ctx) {
    const word = table[(map[ctx] << 12) | (rs & 4095)];
    rs = (Math.imul(((word >> 12) & 4095) + 1, rs >>> 12) + (rs & 4095) - (word & 4095)) | 0;
    if (!(rs >>> 16)) {
      check(pos + 2 <= view.byteLength);
      rs = (rs << 16) | view.getUint16(pos, true);
      pos += 2;
    }
    const token = word >>> 24;
    let z = token;
    if (token >= 16) {
      const bits = (token >> 2) - 2;
      z = (((token & 3) | 4) << bits) | (rs & ((1 << bits) - 1));
      rs >>>= bits;
      if (!(rs >>> 16)) {
        check(pos + 2 <= view.byteLength);
        rs = (rs << 16) | view.getUint16(pos, true);
        pos += 2;
      }
    }
    return z;
  }

  function residualRow(y) {
    const row = (y + 2) * s + 3, here = (y & 1) * s + 3, above = ((y - 1) & 1) * s + 3;
    for (let x = 0; x < w; x++) {
      if (!(x & 7) && blocks[(y >> 3) * bw + (x >> 3)] !== 1) { x += 7; continue; }
      const i = row + x;
      if (c[i] !== 1) { error[here + x] = 0; continue; }
      const up = i - s, far = up - s;
      const l = a[i - 1], t = a[up], nw = a[up - 1], ne = a[up + 1];
      const med = Math.max(l, t, nw) + Math.min(l, t, nw) - nw;
      const left = c[i - 1], right = c[i + 1], top = c[up], bottom = c[i + s];
      const edge = ((!left || !right || !top || !bottom) ? 1 : 0) |
        ((left === 2 || right === 2 || top === 2 || bottom === 2) ? 2 : 0);
      let pred, key = 0, cost = 99, history = 0, smooth = 0, spread = 0;
      if (!edge) {
        spread = Math.max(l, t, nw, ne) - Math.min(l, t, nw, ne);
        smooth = 4 * (l + t) + 2 * (nw + ne) + a[i - 2] + a[far] + a[far - 1] + a[far + 1];
        pred = spread > 6 ? med << 4 : bias >= 0 ? (3 * smooth + 16 * med) >> 2 : (48 * med + smooth) >> 2;
      } else {
        const tl = c[up - 1], tr = c[up + 1], bl = c[i + s - 1], br = c[i + s + 1];
        key = ((((((left * 3 + right) * 3 + top) * 3 + bottom) * 3 + tl) * 3 + tr) * 3 + bl) * 3 + br;
        pattern[here + x] = key;
        // Compare the cardinal neighbors of W, N, NW, NE to the same
        // neighbors of this pixel. Earlier candidates win ties.
        let step = 0;
        for (let j = 0; j < 4 && cost; j++) {
          const delta = !j ? -1 : j === 1 ? 0 : j === 2 ? -1 : 1;
          const at = (j ? up : i) + delta;
          if (c[at] !== 1) continue;
          const distance = pattern[(j ? above : here) + x + delta] === key ? 0 :
            (c[at - 1] !== left ? 1 : 0) + (c[at + 1] !== right ? 1 : 0) +
            (c[at - s] !== top ? 1 : 0) + (c[at + s] !== bottom ? 1 : 0);
          if (distance < cost) { cost = distance; step = at - i; }
        }
        const base = step ? a[i + step] : med;
        const next = cost <= 1 && c[i + 2 * step] === 1 ?
          Math.min(254, Math.max(1, base * 2 - a[i + 2 * step])) : base;
        history = seen[key];
        const prior = history ? mean[key] : (edge === 1 ? 2 : edge === 2 ? high - 2 : med) << 4;
        pred = !cost ? (base * 5 + next * 3) << 1 :
          cost === 1 ? (history ? (32 * base + 16 * next + prior) >> 2 : (base + next) << 3) :
          cost === 2 ? (history ? (80 * base + 3 * prior) >> 3 : base << 4) : prior;
      }
      // Collapse absent endpoints to the preceding index. Context
      // selection and folding use this same compact alphabet.
      const rounded = Math.min(255, Math.max(0, (pred + 8) >> 4)), center = index[rounded];
      const diff = pred - 16 * values[center], flip = diff < 0;
      const e = Math.max(error[here + x - 1], error[above + x], (error[above + x - 1] + error[above + x + 1]) >> 1);
      const bucket = !e ? 0 : e < 2 ? 1 : e < 5 ? 2 : e < 16 ? 3 : e < 48 ? 4 : 5;
      const near = Math.min(center, last - center);
      const kind = !edge ? ((rounded ? 3 : 0) + (!spread ? 0 : spread <= 2 ? 1 : 2)) * 2 + (Math.abs(diff) < 3 ? 0 : 1) :
        12 + ((edge - 1) * 4 + (!cost ? 0 : cost <= 2 ? 1 : history ? 2 : 3)) * 3 + (near <= 2 ? 0 : near <= 14 ? 1 : 2);
      const ctx = kind * 6 + bucket;
      let u;
      if (!model) {
        u = index[a[i]];
        record(ctx, u, center, last, flip);
      } else {
        const z = residual(ctx);
        check(z <= last);
        // Interleave both sides until we reach the closer boundary.
        // The remaining codes increase towards the farther boundary.
        const delta = (z + 1) >> 1;
        u = z > 2 * near ? (center === near ? z : last - z) :
          center + (((z & 1) ^ flip) ? delta : -delta);
      }
      const value = values[u], v16 = value << 4;
      a[i] = value;
      if (edge) {
        const n = seen[key];
        mean[key] = !n ? v16 : mean[key] + ((v16 - mean[key]) >> (n < 2 ? 1 : n < 5 ? 2 : 3));
        if (n < 8) seen[key] = n + 1;
      } else bias = ((bias * 7) >> 3) + Math.abs(v16 - (med << 4)) - Math.abs(v16 - smooth);
      error[here + x] = Math.abs(u - center);
    }
  }
  for (let y = 0; y < h; y++) residualRow(y);
  if (model) check(pos === view.byteLength && rs === 65536);
}

/** Restore one entire NF substream, bound to the enclosing image dimensions. */
export function decodeAlphaMask(bytes, width, height) {
  dimensions(width, height);
  // Even with the largest header, models and worst-case refills, an
  // NF stream consumes at most 2422 fixed bytes plus 12 bytes per pixel.
  check(bytes instanceof Uint8Array && bytes.length >= 53 && bytes.length <= 2422 + 12 * width * height);
  const part = (off, size = bytes.length - off) => new DataView(bytes.buffer, bytes.byteOffset + off, size);
  const view = part(0);
  const masked = bytes[6], high = bytes[7];
  check(view.getUint16(0) === 0x4e46 && view.getUint16(2, true) === width && view.getUint16(4, true) === height &&
    masked <= 1 && (!high || (masked && high >= 128)));
  const size = masked ? view.getUint32(8, true) : 0;
  const offset = masked ? 12 + size : 8;
  check((!masked || size >= 5) && offset + 45 <= bytes.length);
  const model = tables(part(offset));
  const state = raster(width, height, masked, high);
  if (masked) scanClasses(state, part(12, size));
  scanResiduals(state, model);
  const out = new Uint8Array(width * height);
  for (let y = 0, i = 2 * state.stride + 3; y < height; y++, i += state.stride) {
    out.set(state.alpha.subarray(i, i + width), y * width);
  }
  return out;
}
