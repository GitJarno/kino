import { HEADER, MAGIC, LIMIT, checksum, check } from "../../src/knl3-core.js";
const COUNT = 160,
  SYMS = 28,
  LEVELS = 4096;

// Precompute the reference costs using the same operations on integer
// frequencies. Scan order still decides exact ties.
const price = new Float64Array(LEVELS + 1);
const gainUp = new Float64Array(LEVELS + 1);
const gainDown = new Float64Array(LEVELS + 1);
for (let n = 1; n <= LEVELS; n++) {
  price[n] = Math.log2(LEVELS / n);
  gainUp[n] = Math.log2((n + 1) / n);
  gainDown[n] = Math.log2((n - 1) / n);
}

function normalize(s, f) {
  let total = 0, balance = LEVELS;
  for (let i = 0; i < SYMS; i++) total += s[i];
  check(total > 0);
  for (let i = 0; i < SYMS; i++) {
    f[i] = s[i] ? Math.max(1, Math.floor((s[i] * LEVELS) / total)) : 0;
    balance -= f[i];
  }
  while (balance) {
    const step = balance > 0 ? 1 : -1;
    const gain = step > 0 ? gainUp : gainDown;
    let best = -Infinity, k = -1;
    for (let i = 0; i < SYMS; i++)
      if (s[i] && f[i] + step > 0) {
        const delta = s[i] * gain[f[i]];
        if (delta > best) {
          best = delta;
          k = i;
        }
      }
    check(k !== -1);
    f[k] += step;
    balance -= step;
  }
}

// Only the cost survives a trial merge. Count the four mask bytes and
// the exact width of every stored frequency. The final one is implicit.
function mergedCost(s, f) {
  normalize(s, f);
  let cost = 0, bytes = 4, offset = 0;
  for (let i = 0; i < SYMS; i++)
    if (f[i]) {
      cost += s[i] * price[f[i]];
      offset += f[i];
      if (offset < LEVELS) bytes += f[i] <= 128 ? 1 : 2;
    }
  return cost + 8 * bytes;
}

function model(s) {
  const f = new Uint16Array(SYMS);
  normalize(s, f);
  const bytes = [],
    start = [];
  let total = 0;
  const mask = f.reduce((m, x, i) => (x ? m | (1 << i) : m), 0);
  for (let i = 0; i < 32; i += 8) bytes.push((mask >>> i) & 255);
  let offset = 0,
    cost = 0;
  for (let i = 0; i < SYMS; i++) {
    const n = f[i];
    start.push(offset);
    offset += n;
    if (!n) continue;
    total += s[i];
    cost += s[i] * Math.log2(LEVELS / n);
    if (offset < LEVELS) {
      const x = n - 1;
      if (x < 128) bytes.push(x);
      else bytes.push(128 | (x & 127), x >>> 7);
    }
  }
  return { s, f, start, bytes, total, cost: cost + 8 * bytes.length };
}

// A trial merge starts with the same floors as normalize(). The most
// that one extra unit can save at frequency f is the largest price drop
// at f or above. Removing units can only increase the payload cost.
const saving = new Float64Array(LEVELS + 1);
for (let i = LEVELS - 1; i; i--)
  saving[i] = Math.max(saving[i + 1], price[i] - price[i + 1]);

function lowerBound(a, b) {
  const total = a.total + b.total;
  let cost = 0, balance = LEVELS, benefit = 0, used = 0, wide = 0, last = 0;
  for (let i = 0; i < SYMS; i++) {
    const n = a.s[i] + b.s[i];
    if (n) {
      const f = Math.max(1, Math.floor(n * LEVELS / total));
      cost += n * price[f];
      benefit = Math.max(benefit, n * saving[f]);
      balance -= f;
      used++;
      last = Number(f > 128);
      wide += last;
    }
  }
  // Four mask bytes, one byte per stored frequency. The last is implicit.
  // A second byte is guaranteed only if frequencies cannot decrease.
  const bytes = 4 + used - 1 + (balance < 0 ? 0 : wide - last);
  // Round the bound down by a full bit for floating-point error. Even
  // 2^25 symbols at 12 bits each cost less than 2^29 bits.
  return cost - benefit * Math.max(0, balance) + 8 * bytes - 1;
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
  const pairs = Array.from({ length: group.length }, () => new Float64Array(group.length));
  const exact = Array.from({ length: group.length }, () => new Uint8Array(group.length));
  const sum = new Uint32Array(SYMS), freq = new Uint16Array(SYMS);
  // Only pairs touching the new group need a fresh bound. Calculate the
  // exact cost once, on the first scan where the pair could win.
  function pair(i, j) {
    const a = group[i], b = group[j];
    pairs[i][j] = lowerBound(a, b) - a.cost - b.cost;
    exact[i][j] = 0;
  }
  function evaluate(i, j) {
    const a = group[i], b = group[j];
    for (let k = 0; k < SYMS; k++) sum[k] = a.s[k] + b.s[k];
    const delta = mergedCost(sum, freq) - a.cost - b.cost;
    exact[i][j] = 1;
    pairs[i][j] = delta;
    return delta;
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
            let delta = pairs[i][j];
            if (delta < best && !exact[i][j]) delta = evaluate(i, j);
            if (delta < best) {
              best = delta;
              u = i;
              v = j;
            }
          }
    if (u < 0) break;
    const combined = group[u].s.map((x, k) => x + group[v].s[k]);
    group[u] = { ...model(combined), members: [...group[u].members, ...group[v].members] };
    group[v] = null;
    for (let k = 0; k < group.length; k++) if (k !== u && group[k]) pair(Math.min(u, k), Math.max(u, k));
  }
  const models = group.filter(Boolean);
  for (let k = 0; k < models.length; k++) for (const id of models[k].members) map[id] = k;
  return { map, models, bytes: [...map, ...models.flatMap((m) => m.bytes)] };
}

// For z >= 8, the bit length and leading three bits select a token.
// Counting and emission must use exactly the same token.
const symbol = Uint8Array.from({ length: 256 }, (_, z) => {
  const n = Math.max(0, 29 - Math.clz32(z));
  return 4 * n + (z >> n);
});

function pack(words, { models, map }) {
  const bytes = new Uint8Array(8 + 4 * words.length),
    v = new DataView(bytes.buffer);
  let p = bytes.length,
    s = 65536;
  for (let i = words.length - 1; i >= 0; i--) {
    const x = words[i],
      t = symbol[x & 255];
    if (t >= 8) {
      const n = (t >>> 2) - 1;
      if (s >>> (32 - n)) {
        p -= 2;
        v.setUint16(p, s, true);
        s >>>= 16;
      }
      s = ((s << n) | (x & ((1 << n) - 1))) >>> 0;
    }
    const m = models[map[x >>> 8]],
      f = m.f[t];
    if ((s >>> 20) >= f) {
      p -= 2;
      v.setUint16(p, s, true);
      s >>>= 16;
    }
    // After normalization s < f * 2^20. The quotient fits in 20 bits
    // and q * 4096 + (s % f) + start fits in an unsigned 32-bit state.
    const q = (s / f) >>> 0;
    s = (s + q * (LEVELS - f) + m.start[t]) >>> 0;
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
  const bins = new Uint32Array(COUNT * SYMS);
  const counts = Array.from({ length: COUNT }, (_, c) => bins.subarray(c * SYMS, (c + 1) * SYMS));
  const groups = [];
  for (let y = 0; y < h; ) {
    const n = Math.min(h - y, Math.floor(8192 / w));
    input.set(rgba.subarray(4 * y * w, 4 * (y + n) * w));
    const size = wasm.group(4 * n * w);
    check(size > 0 && size <= n * w * 4);
    for (let i = 0; i < size; i++) {
      const x = words[i];
      bins[SYMS * (x >>> 8) + symbol[x & 255]]++;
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
