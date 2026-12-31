import { FIXED, CONTEXTS, SYMBOLS, LEVELS, OPAQUE, GRAY, HIDDEN, EDGE, check, checksum, dimensions, raster, scan } from "./lossless-shared.js";

const palette = () => new Uint32Array(SYMBOLS);
const sum = a => a.reduce((x, y) => x + y, 0);
const info = x => x ? x * Math.log2(x) : 0;
const extra = z => Math.max(0, 29 - Math.clz32(z));
const token = (z, n) => n ? 4 * n + (z >> n) : z;

// Share a small set of distributions between locally similar contexts. A
// new model must save its estimated signalling cost. Refine the partition
// with cross entropy, then discard unused clusters.
function cluster(counts) {
  const active = counts.map((s, i) => ({ s, i, n: sum(s) }))
    .filter(x => x.n).sort((a, b) => b.n - a.n);
  const groups = [], map = new Uint8Array(CONTEXTS);
  function price(g) {
    const n = sum(g.s) + SYMBOLS / 4;
    g.cost = Float64Array.from(g.s, v => Math.log2(n / (v + 0.25)));
  }
  for (let round = 0; round < 6; round++) {
    for (const g of groups) g.s.fill(0);
    for (const { s, i, n } of active) {
      let cost = Infinity, k = 0;
      for (let j = 0; j < groups.length; j++) {
        const c = groups[j].cost;
        let t = 0;
        for (let u = 0; u < SYMBOLS; u++) t += s[u] * c[u];
        if (t < cost) { cost = t; k = j; }
      }
      if (!round && groups.length < 32 && cost - info(n) + s.reduce((a, b) => a + info(b), 0) > 210) {
        k = groups.length;
        groups.push({ s: palette() });
      }
      map[i] = k;
      const g = groups[k];
      for (let j = 0; j < SYMBOLS; j++) g.s[j] += s[j];
      if (!round) price(g);
    }
    for (const g of groups) price(g);
  }
  const compact = [], ids = new Uint8Array(groups.length);
  for (const [k, g] of groups.entries()) {
    if (!sum(g.s)) continue;
    ids[k] = compact.length;
    compact.push(g.s);
  }
  // Fill unused contexts with the preceding model to extend runs.
  let last = 0;
  for (let i = 0; i < map.length; i++) {
    if (sum(counts[i])) last = ids[map[i]];
    map[i] = last;
  }
  return { map, groups: compact };
}

function tables(counts) {
  const { groups, map } = cluster(counts);
  const bytes = [];
  for (let i = 0; i < map.length;) {
    let n = 1;
    while (n < 8 && map[i + n] === map[i]) n++;
    bytes.push(((n - 1) << 5) | map[i]);
    i += n;
  }
  const models = groups.map(s => {
    const total = sum(s);
    const f = Array.from(s, x => x && Math.max(1, Math.round(x * LEVELS / total)));
    f[f.indexOf(Math.max(...f))] += LEVELS - sum(f);
    const mask = f.reduce((m, x, i) => x ? m | (1 << i) : m, 0);
    for (let i = 0; i < 32; i += 8) bytes.push((mask >>> i) & 255);
    let offset = 0;
    const start = [];
    for (const freq of f) {
      start.push(offset);
      offset += freq;
      if (freq && offset < LEVELS) {
        const v = freq - 1;
        if (v < 128) bytes.push(v);
        else bytes.push((v & 127) | 128, v >>> 7);
      }
    }
    return { start, f };
  });
  return { bytes, models, map };
}

function pack(words, { models, map }) {
  // At most one u16 for the token and one for the low bits per symbol.
  const buffer = new Uint8Array(words.length * 4 + 8);
  const view = new DataView(buffer.buffer);
  let p = buffer.length, s = 65536;
  function shrink() {
    p -= 2;
    view.setUint16(p, s, true);
    s >>>= 16;
  }
  for (let i = words.length - 1; i >= 0; i--) {
    const word = words[i], z = word & 255, n = extra(z), t = token(z, n);
    if (n) {
      if (s >= 2 ** (32 - n)) shrink();
      s = s * (1 << n) + (z & ((1 << n) - 1));
    }
    const model = models[map[word >>> 8]], f = model.f[t];
    if (s >= f * 1048576) shrink();
    s = Math.floor(s / f) * LEVELS + (s % f) + model.start[t];
  }
  view.setUint32(p - 4, s, true);
  view.setUint32(p - 8, buffer.length - p + 8, true);
  return buffer.slice(p - 8);
}

function encode(rgba, width, height, flags) {
  const state = raster(width, height, flags);
  const pivot = flags >> 4;
  const red = pivot === 1 ? 1 : 0, green = pivot === 1 ? 0 : pivot === 2 ? 2 : 1, blue = pivot === 2 ? 1 : 2;
  const counts = Array.from({ length: CONTEXTS }, palette);
  const words = new Uint32Array(width * height * 4);
  const stops = [];
  let pos = 0;
  function record(ctx, pred, ch, idx) {
    const j = idx * 4, g = rgba[j + green];
    const r = (rgba[j + red] - g + 128) & 255, b = (rgba[j + blue] - g + 128) & 255;
    const y = pivot === 3 ? g + ((77 * (r - 128) + 29 * (b - 128) + 128) >> 8) : g;
    const v = ch === 0 ? rgba[j + 3] : ch === 1 ? y : ch === 2 ? r : b;
    const delta = ((v - pred + 128) & 255) - 128;
    const z = (delta << 1) ^ (delta >> 31);
    counts[ctx][token(z, extra(z))]++;
    words[pos++] = (ctx << 8) | z;
    return z;
  }
  while (state.y < height) {
    scan(state, record);
    stops.push(pos);
  }
  const model = tables(counts), header = FIXED + model.bytes.length;
  let start = 0;
  const parts = stops.map(end => {
    const data = pack(words.subarray(start, end), model);
    start = end;
    return data;
  });
  const result = new Uint8Array(parts.reduce((n, b) => n + b.length, header));
  const view = new DataView(result.buffer);
  result.set([75, 78, 76, 49]);
  view.setUint16(4, width, true);
  view.setUint16(6, height, true);
  result[8] = flags;
  result[9] = model.models.length;
  view.setUint16(10, header, true);
  view.setUint32(12, result.length, true);
  result.set(model.bytes, FIXED);
  pos = header;
  for (const part of parts) { result.set(part, pos); pos += part.length; }
  view.setUint32(16, checksum(result), true);
  return result;
}

/** Encode sRGB RGBA8. The default retains even RGB values at zero alpha.
 * For display use preserveHidden:false to canonicalize them to black. */
export function encodeLossless(rgba, width, height, { preserveHidden = true, search = true } = {}) {
  dimensions(width, height);
  check((rgba instanceof Uint8Array || rgba instanceof Uint8ClampedArray) && rgba.length === width * height * 4);
  check(typeof preserveHidden === "boolean" && typeof search === "boolean");
  let gray = true, opaque = true;
  for (let i = 0; i < rgba.length; i += 4) {
    if (rgba[i + 3] !== 255) opaque = false;
    if (!preserveHidden && !rgba[i + 3]) continue;
    if (rgba[i] !== rgba[i + 1] || rgba[i] !== rgba[i + 2]) gray = false;
  }
  const flags = (gray ? GRAY : 0) | (opaque ? OPAQUE : 0) | (preserveHidden && !opaque ? HIDDEN : 0);
  let best;
  for (const pivot of (search && !gray ? [3, 0, 1, 2] : [0])) {
    for (const edge of (search && !opaque ? [0, EDGE] : [0])) {
      const file = encode(rgba, width, height, flags | (pivot << 4) | edge);
      if (!best || file.length < best.length) best = file;
    }
  }
  return best;
}
