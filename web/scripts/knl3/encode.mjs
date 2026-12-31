import { HEADER, MAGIC, LIMIT, checksum, check } from "../../src/knl3-core.js";
const COUNT = 160,
  SYMS = 28,
  LEVELS = 4096;
function model(s) {
  const total = s.reduce((a, b) => a + b, 0);
  check(total > 0);
  const f = Array.from(s, (x) => (x ? Math.max(1, Math.floor((x * LEVELS) / total)) : 0));
  let balance = LEVELS - f.reduce((a, b) => a + b, 0);
  while (balance) {
    const step = balance > 0 ? 1 : -1;
    let best = -Infinity,
      k = -1;
    for (let i = 0; i < SYMS; i++)
      if (s[i] && f[i] + step > 0) {
        const gain = s[i] * Math.log2((f[i] + step) / f[i]);
        if (gain > best) {
          best = gain;
          k = i;
        }
      }
    check(k !== -1);
    f[k] += step;
    balance -= step;
  }
  const bytes = [],
    start = [];
  const mask = f.reduce((m, x, i) => (x ? m | (1 << i) : m), 0);
  for (let i = 0; i < 32; i += 8) bytes.push((mask >>> i) & 255);
  let offset = 0,
    cost = 0;
  for (let i = 0; i < SYMS; i++) {
    const n = f[i];
    start.push(offset);
    offset += n;
    if (!n) continue;
    cost += s[i] * Math.log2(LEVELS / n);
    if (offset < LEVELS) {
      const x = n - 1;
      if (x < 128) bytes.push(x);
      else bytes.push(128 | (x & 127), x >>> 7);
    }
  }
  return { s, f, start, bytes, cost: cost + 8 * bytes.length };
}

// Merge to the 96-table limit, then keep merging while the serialized
// table saving exceeds the estimated rANS penalty. Ties use scan order.
function tables(counts) {
  const group = [],
    map = new Uint8Array(COUNT);
  for (let i = 0; i < counts.length; i++)
    if (counts[i].some(Boolean)) {
      group.push({ ...model(counts[i]), members: [i] });
    }
  const pairs = Array.from({ length: group.length }, () => []);
  function pair(i, j) {
    const a = group[i],
      b = group[j];
    const c = model(a.s.map((x, k) => x + b.s[k]));
    pairs[i][j] = { delta: c.cost - a.cost - b.cost, c };
  }
  for (let i = 0; i < group.length; i++) for (let j = i + 1; j < group.length; j++) pair(i, j);
  for (let active = group.length; ; active--) {
    let u = -1,
      v = -1,
      best = active > 96 ? Infinity : 0;
    for (let i = 0; i < group.length; i++)
      if (group[i])
        for (let j = i + 1; j < group.length; j++)
          if (group[j]) {
            const { delta } = pairs[i][j];
            if (delta < best) {
              best = delta;
              u = i;
              v = j;
            }
          }
    if (u < 0) break;
    group[u] = { ...pairs[u][v].c, members: [...group[u].members, ...group[v].members] };
    group[v] = null;
    for (let k = 0; k < group.length; k++) if (k !== u && group[k]) pair(Math.min(u, k), Math.max(u, k));
  }
  const models = group.filter(Boolean);
  for (let k = 0; k < models.length; k++) for (const id of models[k].members) map[id] = k;
  return { map, models, bytes: [...map, ...models.flatMap((m) => m.bytes)] };
}
const extra = (z) => Math.max(0, 29 - Math.clz32(z));
const token = (z, n) => (n ? 4 * n + (z >> n) : z);
function pack(words, { models, map }) {
  const bytes = new Uint8Array(8 + 4 * words.length),
    v = new DataView(bytes.buffer);
  let p = bytes.length,
    s = 65536;
  function shrink() {
    p -= 2;
    v.setUint16(p, s, true);
    s >>>= 16;
  }
  for (let i = words.length - 1; i >= 0; i--) {
    const x = words[i],
      z = x & 255,
      n = extra(z),
      t = token(z, n);
    if (n) {
      if (s >= 2 ** (32 - n)) shrink();
      s = s * (1 << n) + (z & ((1 << n) - 1));
    }
    const m = models[map[x >>> 8]],
      f = m.f[t];
    if (s >= f * 1048576) shrink();
    s = Math.floor(s / f) * LEVELS + (s % f) + m.start[t];
  }
  v.setUint32(p - 4, s, true);
  v.setUint32(p - 8, bytes.length - p + 8, true);
  return bytes.slice(p - 8);
}

export function encode(module, rgba, w, h, flags, params) {
  check(
    Number.isInteger(w) &&
      w > 0 &&
      w <= 8192 &&
      Number.isInteger(h) &&
      h > 0 &&
      h <= 8192 &&
      w * h <= 8388608 &&
      rgba.length === w * h * 4,
  );
  check(Number.isInteger(flags) && flags >= 0 && flags < 8 && (flags & 5) !== 5);
  for (let j = 0; j < rgba.length; j += 4) {
    if (flags & 1) check(rgba[j + 3] === 255);
    if (flags & 2 && (rgba[j + 3] || flags & 4)) check(rgba[j] === rgba[j + 1] && rgba[j] === rgba[j + 2]);
  }
  const wasm = new WebAssembly.Instance(module).exports;
  const input = new Uint8Array(wasm.memory.buffer, wasm.buf(), LIMIT);
  const words = new Uint16Array(wasm.memory.buffer, wasm.out(), 8192 * 4);
  input.set(params, HEADER);
  check(wasm.init(w, h, flags, params.length + HEADER, 1));
  const counts = Array.from({ length: COUNT }, () => new Uint32Array(SYMS));
  const groups = [];
  for (let y = 0; y < h; ) {
    const n = Math.min(h - y, Math.floor(8192 / w));
    input.set(rgba.subarray(4 * y * w, 4 * (y + n) * w));
    const size = wasm.group(4 * n * w);
    check(size > 0 && size <= n * w * 4);
    for (let i = 0; i < size; i++) {
      const x = words[i],
        z = x & 255;
      counts[x >>> 8][token(z, extra(z))]++;
    }
    groups.push(words.slice(0, size));
    y += n;
  }
  const m = tables(counts);
  const chunks = groups.map((g) => pack(g, m));
  const header = HEADER + params.length + m.bytes.length;
  check(header <= 32768);
  const data = new Uint8Array(chunks.reduce((n, b) => n + b.length, header)),
    view = new DataView(data.buffer);
  view.setUint32(0, MAGIC);
  view.setUint16(4, w, true);
  view.setUint16(6, h, true);
  data[8] = flags;
  data[9] = m.models.length;
  view.setUint16(10, header, true);
  view.setUint32(12, data.length, true);
  data.set(params, HEADER);
  data.set(m.bytes, HEADER + params.length);
  let pos = header;
  for (const bytes of chunks) {
    data.set(bytes, pos);
    pos += bytes.length;
  }
  view.setUint32(16, checksum(data), true);
  return data;
}
