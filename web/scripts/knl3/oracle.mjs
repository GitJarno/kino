// Independent scalar decoder. No WebAssembly, ML runtime, encoder imports
// or shared entropy routines. Intentionally prioritize clarity over latency.
const H1 = 16,
  H2 = 16;
const log64 = [
  0, 21, 37, 52, 64, 75, 85, 93, 102, 109, 115, 122, 128, 134, 139, 144, 151, 159, 167, 174, 181, 188, 193, 199,
  207, 216, 224, 233, 239, 246, 253, 258, 266, 276, 285, 293, 301, 308, 313, 319, 328, 338, 347, 355, 362, 370, 376,
  382,
];
const check = (v) => {
  if (!v) throw Error("Invalid KNL3 data");
};
const signed16 = (x) => (x << 16) >> 16;
const clip = (x, l, h) => Math.max(l, Math.min(x, h));
const leaky = (x) => (x < 0 ? x >> 3 : x);

function parseNetwork(view, ch, opaque, start) {
  const ns = 25 + 8 * Math.max(0, ch - 1) + 2 * (ch > 1);
  const vars = ns + 3 + (ch > 1 ? 2 : 0) + (ch && !opaque ? 2 : 0);
  check(start + (vars + ns + 4) * H1 + 2 * H1 + H1 * H2 + 8 * H2 + 8 <= view.getUint16(10, true));
  let p = start;
  const i8 = () => view.getInt8(p++);
  const i16 = () => {
    const v = view.getInt16(p, true);
    p += 2;
    return v;
  };
  const i32 = () => {
    const v = view.getInt32(p, true);
    p += 4;
    return v;
  };
  const W0 = Int8Array.from({ length: (vars + ns + 4) * H1 }, i8);
  const b0 = Int16Array.from({ length: H1 }, i16);
  const W1 = Int8Array.from({ length: H1 * H2 }, i8);
  const b1 = Int32Array.from({ length: H2 }, i32);
  const W2 = Int16Array.from({ length: 2 * H2 }, i16);
  const b2 = Int32Array.from({ length: 2 }, i32);
  for (let i = 0; i < 2; i++) {
    let sum = 0;
    for (let j = 0; j < H2; j++) sum += Math.abs(W2[i * H2 + j]);
    check(sum <= 32767 && Math.abs(b2[i]) <= 1e9);
  }
  const act0 = new Int32Array(H1),
    act1 = new Int32Array(H2),
    out = new Int32Array(2);
  // Direct lookup indexed by every input delta, independent of the WASM
  // feature expansion and SIMD lane reductions.
  const table = new Int16Array(vars * 1025 * H1);
  for (let i = 0; i < vars; i++)
    for (let d = -512; d <= 512; d++) {
      const x = Math.min(Math.abs(d), 255);
      let code = x;
      if (x >= 16) {
        let unit = 2;
        code = 16;
        while (x >= 16 * unit) {
          unit *= 2;
          code += 8;
        }
        code += Math.floor(x / unit) - 8;
      }
      const idx = (i * 1025 + d + 512) * H1;
      for (let j = 0; j < H1; j++) {
        const factor = W0[(ns + i) * H1 + j] + (i < ns ? W0[i * H1 + j] * (d < 0 ? -1 : 1) : 0);
        table[idx + j] = Math.floor((factor * log64[code] + 8) / 16);
      }
    }
  function predict(features, x, y) {
    check(features.length === vars);
    act0.set(b0);
    for (let axis = 0; axis < 2; axis++) {
      const step = view.getUint16(20 + 2 * axis, true);
      const phase = Math.floor(((axis ? y : x) * step) / 2048) % 32;
      for (let k = 0; k < 2; k++) {
        const level = Math.abs(((phase + 8 * k) % 32) - 16);
        const row = (vars + ns + 2 * axis + k) * H1;
        for (let j = 0; j < H1; j++) act0[j] += level * W0[row + j];
      }
    }
    for (let i = 0; i < vars; i++) {
      const start = (i * 1025 + features[i] + 512) * H1;
      for (let j = 0; j < H1; j++) act0[j] += table[start + j];
    }
    for (let i = 0; i < H1; i++) act0[i] = leaky(signed16(act0[i]));
    for (let i = 0; i < H2; i++) {
      let total = b1[i];
      for (let j = 0; j < H1; j++) total += W1[i * H1 + j] * act0[j];
      act1[i] = leaky(clip(total >> 8, -32768, 32767));
    }
    for (let i = 0; i < 2; i++) {
      let total = b2[i];
      for (let j = 0; j < H2; j++) total += W2[i * H2 + j] * act1[j];
      out[i] = total;
    }
    const a = Math.floor((out[0] + 512) / 1024);
    const rate = clip(14 + Math.floor((out[1] + 32768) / 65536), 0, 31);
    const u = Math.min(Math.abs(a), 3072);
    const q = Math.min(1016, Math.floor((u * (u + 256) + 4096) / 8192)) * (a < 0 ? -1 : 1);
    const center = Math.floor((q + 4) / 8),
      f = q - 8 * center;
    return [rate * 5 + Math.abs(f), center, f < 0 ? -1 : 1];
  }
  return { end: p, predict };
}

export function oracle(data) {
  check(data instanceof Uint8Array && data.length >= 20);
  const v = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const u16 = (i) => v.getUint16(i, true),
    u32 = (i) => v.getUint32(i, true);
  check(v.getUint32(0) === 0x4b4e4c33 && u32(12) === data.length);
  const w = u16(4),
    h = u16(6),
    flags = data[8],
    count = data[9],
    header = u16(10);
  check(w && h && w <= 8192 && h <= 8192 && w * h <= 8388608 && flags < 8 && (flags & 5) !== 5);
  const groups = Math.ceil(h / Math.floor(8192 / w));
  const planesPerPixel = 4 - (flags & 2) - (flags & 1);
  check(
    header >= 24 &&
      header <= 32768 &&
      data.length >= header + 8 * groups &&
      data.length <= header + 8 * groups + w * h * planesPerPixel * 4,
  );
  check(count >= 1 && count <= 96);
  let a = 1,
    b = 0;
  for (let j = 0; j < data.length; j++)
    if (j < 16 || j >= 20) {
      a = (a + data[j]) % 65521;
      b = (b + a) % 65521;
    }
  check(b * 65536 + a === u32(16));
  const opaque = flags & 1,
    gray = flags & 2,
    preserve = flags & 4,
    channels = gray ? 2 : 4;
  const models = [];
  let p = 24;
  for (let ch = opaque; ch < channels; ch++) {
    models[ch] = parseNetwork(v, ch, opaque, p);
    p = models[ch].end;
  }
  check(p + 160 <= header);
  const map = data.subarray(p, p + 160);
  p += 160;
  check(map.every((n) => n < count));
  const tabs = [];
  for (let k = 0; k < count; k++) {
    check(p + 4 <= header);
    let mask = u32(p);
    p += 4;
    check(mask > 0 && mask < 2 ** 28);
    let start = 0;
    const table = Array(4096);
    for (let token = 0; token < 28; token++) {
      if (!(mask & (2 ** token))) continue;
      mask -= 2 ** token;
      let frequency = 4096 - start;
      if (mask) {
        check(p < header);
        const first = data[p++];
        frequency = 1 + (first & 127);
        if (first >= 128) {
          check(p < header);
          const high = data[p++];
          check(high > 0);
          frequency += 128 * high;
        }
        check(frequency < 4096 - start);
      }
      table.fill({ token, frequency, start }, start, start + frequency);
      start += frequency;
    }
    tabs.push(table);
  }
  check(p === header);
  const stride = w + 6,
    n = stride * (h + 3);
  const rgba = new Uint8ClampedArray(w * h * 4);
  const planes = Array.from({ length: channels }, () => new Uint8Array(n));
  const errors = Array.from({ length: channels }, () => new Int8Array(n));
  const rows = Math.floor(8192 / w);
  for (let block = 0; block < h; block += rows) {
    check(p + 8 <= data.length);
    const limit = p + u32(p);
    let state = u32(p + 4);
    p += 8;
    const maxWords = 2 * w * Math.min(rows, h - block) * planesPerPixel;
    check(limit >= p && (limit - p) % 2 === 0 && limit - p <= 2 * maxWords &&
      limit <= data.length && state >= 65536);
    function normalize() {
      if (state < 65536) {
        check(p + 2 <= limit);
        state = state * 65536 + u16(p);
        p += 2;
      }
    }
    function symbol(ctx) {
      const offset = state % 4096;
      const { token, frequency, start } = tabs[map[ctx]][offset];
      state = frequency * Math.floor(state / 4096) + offset - start;
      normalize();
      if (token < 8) return token;
      const base = 2 ** (Math.floor(token / 4) - 1);
      const z = base * (4 + (token % 4)) + (state % base);
      state = Math.floor(state / base);
      normalize();
      return z;
    }
    for (let y = block; y < Math.min(h, block + rows); y++) {
      for (let c = opaque; c < channels; c++) {
        const d = planes[c],
          e = errors[c];
        for (let x = 0; x < w; x++) {
          const i = (y + 3) * stride + x + 3,
            t = i - stride;
          const l = d[i - 1],
            u = d[t],
            nw = d[t - 1],
            ne = d[t + 1],
            ll = d[i - 2],
            tt = d[t - stride];
          const med = clip(l + u - nw, Math.min(l, u), Math.max(l, u));
          if (c && !opaque && !preserve && !planes[0][i]) {
            e[i] = -med;
            continue;
          }
          const L = e[i - 1],
            T = e[t],
            D = e[t - 1],
            N = e[t + 1];
          const features = [
            l - nw,
            u - nw,
            ne - u,
            l - ll,
            u - tt,
            L,
            T,
            D,
            N,
            l + u - nw - med,
            l - med,
            u - med,
            ne - med,
            ll - med,
            tt - med,
            ne - d[t - stride + 1],
            d[t + 2] - ne,
            nw - l + ll - d[t - 2],
            nw - u + tt - d[t - stride - 1],
            ll - d[i - 3],
            tt - d[t - 2 * stride],
            e[i - 2],
            e[t - stride],
            e[t + 2],
            e[t - stride + 1],
          ];
          for (let j = c - 1; j > 0; j--) {
            const q = planes[j],
              z = q[i];
            features.push(
              errors[j][i],
              z - q[i - 1],
              z - q[t],
              z - q[t - 1],
              z - q[t + 1],
              errors[j][i - 1],
              errors[j][t],
              errors[j][i + 1],
            );
          }
          if (c > 1) {
            const bound = planes[1][i] + med - 128;
            features.push(bound, 255 - bound);
          }
          const turn = (c === 1 ? l + u < 2 * nw : l < u) ? -1 : 1;
          for (let k = 0; k < features.length; k++) features[k] *= turn;
          features.push(
            Math.abs(med - 128),
            Math.min(med, 255 - med),
            Math.abs(L) + Math.abs(T) + Math.abs(D) + Math.abs(N),
          );
          if (c > 1) {
            const y = planes[1][i];
            features.push(Math.abs(y - 128), Math.min(y, 255 - y));
          }
          if (c && !opaque) features.push(planes[0][i], 255 - planes[0][i]);
          const [ctx, center, flip] = models[c].predict(features, x, y);
          const z = symbol(ctx),
            delta = z % 2 ? -(z + 1) / 2 : z / 2;
          d[i] = med + turn * (center + flip * delta);
          e[i] = d[i] - med;
        }
      }
      for (let x = 0; x < w; x++) {
        const i = (y + 3) * stride + x + 3,
          j = 4 * (y * w + x),
          alpha = opaque ? 255 : planes[0][i];
        if (!alpha && !preserve) continue;
        const r = gray ? 0 : planes[2][i] - 128,
          b = gray ? 0 : planes[3][i] - 128;
        const g = planes[1][i];
        rgba[j] = (g + r) & 255;
        rgba[j + 1] = g & 255;
        rgba[j + 2] = (g + b) & 255;
        rgba[j + 3] = alpha;
      }
    }
    check(p === limit && state === 65536);
  }
  check(p === data.length);
  return { width: w, height: h, rgba };
}
