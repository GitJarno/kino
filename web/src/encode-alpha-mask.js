import { dimensions, raster, scanClasses, scanResiduals } from "./alpha-mask.js";

const LEVELS = 4096, SYMBOLS = 32, CONTEXTS = 288;
const extraBits = z => z < 16 ? 0 : 29 - Math.clz32(z);
const toToken = (z, bits) => bits ? 4 * (bits + 1) + (z >>> bits) : z;

function fold(value, center, last, flip) {
  const d = value - center, near = Math.min(center, last - center);
  if (Math.abs(d) > near) return center === near ? value : last - value;
  return 2 * Math.abs(d) - Number(flip ? d < 0 : d > 0);
}

// The shared mask scanner supplies the same split and model updates on
// both paths. Delay runs of 0xff until any carry from low is known.
class RangeEncoder {
  constructor(pixels) {
    this.buffer = new Uint8Array(Math.max(4096, pixels >> 2));
    this.length = 0;
    this.low = 0;
    this.cache = 0;
    this.pending = 1;
  }

  push(byte) {
    if (this.length === this.buffer.length) {
      const larger = new Uint8Array(this.length * 2);
      larger.set(this.buffer);
      this.buffer = larger;
    }
    this.buffer[this.length++] = byte;
  }

  shift() {
    const carry = Math.floor(this.low / 2 ** 32);
    if (this.low < 0xff000000 || carry) {
      let byte = this.cache;
      do {
        this.push((byte + carry) & 255);
        byte = 255;
      } while (--this.pending);
      this.cache = Math.floor(this.low / 2 ** 24) & 255;
    }
    this.pending++;
    this.low = (this.low % 2 ** 24) * 256;
  }

  finish() {
    for (let i = 0; i < 5; i++) this.shift();
    return this.buffer.subarray(0, this.length);
  }
}

function sum(counts) {
  let total = 0;
  for (const n of counts) total += n;
  return total;
}

// Group similar context histograms. Seed a new model when encoding
// independently would save over 160 bits, then refine by cross entropy.
// These are encoder choices. The file carries the complete final models.
function cluster(counts) {
  const info = n => n ? n * Math.log2(n) : 0;
  const active = counts.map((hist, i) => ({ hist, i, n: sum(hist) }))
    .filter(row => row.n).sort((a, b) => b.n - a.n);
  const groups = [], map = new Uint8Array(CONTEXTS);
  function price(group) {
    const total = sum(group.hist) + SYMBOLS / 4;
    group.cost = Float64Array.from(group.hist, n => Math.log2(total / (n + 0.25)));
  }
  for (let round = 0; round < 6; round++) {
    for (const group of groups) group.hist.fill(0);
    for (const { hist, i, n } of active) {
      let best = Infinity, k = 0;
      for (let j = 0; j < groups.length; j++) {
        const cost = groups[j].cost;
        let bits = 0;
        for (let u = 0; u < SYMBOLS; u++) bits += hist[u] * cost[u];
        if (bits < best) { best = bits; k = j; }
      }
      if (!round && groups.length < 32) {
        let own = 0;
        for (const count of hist) own += info(count);
        if (best - info(n) + own > 160) {
          k = groups.length;
          groups.push({ hist: new Uint32Array(SYMBOLS) });
        }
      }
      map[i] = k;
      const group = groups[k];
      for (let j = 0; j < SYMBOLS; j++) group.hist[j] += hist[j];
      if (!round) price(group);
    }
    for (const group of groups) price(group);
  }

  // Remove empty groups. If there are no residuals, emit one legal model.
  const compact = [], ids = new Uint8Array(groups.length);
  for (let k = 0; k < groups.length; k++) {
    if (!sum(groups[k].hist)) continue;
    ids[k] = compact.length;
    compact.push(groups[k].hist);
  }
  if (!compact.length) {
    const singleton = new Uint32Array(SYMBOLS);
    singleton[0] = 1;
    compact.push(singleton);
  }
  let last = 0;
  for (let i = 0; i < CONTEXTS; i++) {
    if (sum(counts[i])) last = ids[map[i]];
    map[i] = last;
  }
  return { compact, map };
}

function buildTables(counts) {
  const { compact, map } = cluster(counts);
  const bytes = [compact.length];
  for (let i = 0; i < CONTEXTS;) {
    let n = 1;
    while (n < 8 && i + n < CONTEXTS && map[i + n] === map[i]) n++;
    bytes.push(((n - 1) << 5) | map[i]);
    i += n;
  }
  const models = compact.map(hist => {
    const total = sum(hist);
    const freq = Array.from(hist, n => n ? Math.max(1, Math.round(n * LEVELS / total)) : 0);
    // Fewer than 32 slots can be lost to rounding. The largest symbol
    // has at least 128 slots and absorbs that correction safely.
    freq[freq.indexOf(Math.max(...freq))] += LEVELS - sum(freq);
    let used = 0;
    for (let i = 0; i < SYMBOLS; i++) if (freq[i]) used |= 1 << i;
    bytes.push(used & 255, (used >>> 8) & 255, (used >>> 16) & 255, used >>> 24);
    let off = 0;
    const start = new Uint16Array(SYMBOLS);
    for (let i = 0; i < SYMBOLS; i++) {
      start[i] = off;
      off += freq[i];
      if (freq[i] && off < LEVELS) {
        const v = freq[i] - 1;
        if (v < 128) bytes.push(v);
        else bytes.push((v & 127) | 128, v >>> 7);
      }
    }
    return { start, freq };
  });
  return { bytes: new Uint8Array(bytes), models, map };
}

// rANS is a stack. Write residuals backwards, suffix before token, with
// at most one 16-bit spill per operation and one final 32-bit state.
function packResiduals(words, length, { models, map }) {
  const buffer = new Uint8Array(length * 4 + 4);
  const view = new DataView(buffer.buffer);
  let p = buffer.length, state = 65536;
  function spill() {
    p -= 2;
    view.setUint16(p, state & 65535, true);
    state >>>= 16;
  }
  for (let i = length - 1; i >= 0; i--) {
    const word = words[i], z = word & 255, bits = extraBits(z), token = toToken(z, bits);
    if (bits) {
      if (state >= 2 ** (32 - bits)) spill();
      state = state * (1 << bits) + (z & ((1 << bits) - 1));
    }
    const model = models[map[word >>> 8]], f = model.freq[token];
    if (state >= f * 2 ** 20) spill();
    state = Math.floor(state / f) * LEVELS + (state % f) + model.start[token];
  }
  view.setUint32(p - 4, state, true);
  return buffer.subarray(p - 4);
}

function encodeClasses(state) {
  const { w, h, stride, bw, bh, blocks, classes, alpha, high } = state;
  for (let y = 0; y < h; y++) {
    const row = (y + 2) * stride + 3;
    for (let x = 0; x < w; x++) {
      const v = alpha[row + x];
      classes[row + x] = v === 0 ? 0 : v === high ? 2 : 1;
    }
  }
  function blockClass(x0, y0) {
    const first = classes[(y0 + 2) * stride + 3 + x0];
    if (first === 1) return 1;
    const x1 = Math.min(x0 + 8, w), y1 = Math.min(y0 + 8, h);
    for (let y = y0; y < y1; y++) {
      const row = (y + 2) * stride + 3;
      for (let x = x0; x < x1; x++) if (classes[row + x] !== first) return 1;
    }
    return first;
  }
  for (let by = 0; by < bh; by++) {
    for (let bx = 0; bx < bw; bx++) blocks[by * bw + bx] = blockClass(8 * bx, 8 * by);
  }
  const writer = new RangeEncoder(w * h);
  scanClasses(state, null, writer);
  return writer.finish();
}

function encodeCandidate(alpha, w, h, masked, high) {
  const state = raster(w, h, masked, high);
  for (let y = 0; y < h; y++) {
    state.alpha.set(alpha.subarray(y * w, (y + 1) * w), (y + 2) * state.stride + 3);
  }
  const mask = masked ? encodeClasses(state) : new Uint8Array(0);
  const counts = Array.from({ length: CONTEXTS }, () => new Uint32Array(SYMBOLS));
  const words = new Uint32Array(w * h);
  let length = 0;
  scanResiduals(state, null, (ctx, u, center, last, flip) => {
    const z = fold(u, center, last, flip);
    counts[ctx][toToken(z, extraBits(z))]++;
    words[length++] = (ctx << 8) | z;
  });
  const tables = buildTables(counts);
  const data = packResiduals(words, length, tables);
  const start = masked ? 12 : 8;
  const out = new Uint8Array(start + mask.length + tables.bytes.length + data.length);
  const view = new DataView(out.buffer);
  view.setUint16(0, 0x4e46); // "NF"
  view.setUint16(2, w, true);
  view.setUint16(4, h, true);
  out[6] = masked;
  out[7] = high;
  if (masked) view.setUint32(8, mask.length, true);
  out.set(mask, start);
  out.set(tables.bytes, start + mask.length);
  out.set(data, start + mask.length + tables.bytes.length);
  return out;
}

/** Compress exactly one row-major alpha plane without modifying the input. */
export function encodeAlphaMask(alpha, width, height) {
  dimensions(width, height);
  if (!(alpha instanceof Uint8Array || alpha instanceof Uint8ClampedArray) || alpha.length !== width * height) {
    throw Error("Invalid alpha plane");
  }
  const n = alpha.length, hist = new Uint32Array(256);
  for (let i = 0; i < n; i++) hist[alpha[i]]++;
  let high = 255;
  if (hist[255] < n * 0.02) {
    // An isolated peak can represent a deliberately translucent interior.
    high = 0;
    for (let v = 128; v < 255; v++) {
      if ((!high || hist[v] > hist[high]) && hist[v] > n * 0.20 && hist[v] > (hist[v - 1] + hist[v + 1]) * 4) {
        high = v;
      }
    }
  }
  const masked = encodeCandidate(alpha, width, height, 1, high);
  const direct = encodeCandidate(alpha, width, height, 0, 0);
  return masked.length <= direct.length ? masked : direct;
}
