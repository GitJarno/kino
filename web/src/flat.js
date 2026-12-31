// Normative KNP3 v1 §8.1 (Mode 1 Flat Palette) and §8.2 (Mode 2 AlphaPayload + soft-alpha smoothing).
import { HEADER_SIZE } from "./parser.js";
import { getFlatTables } from "./tables.js";

const MASK = (1 << 20) - 1, LMASK = (1 << 18) - 1;
const H = (h, v) => { const t = Math.imul((h ^ ((v + 0x9e3779b9) >>> 0)) >>> 0, 0x2c1b3c6d) >>> 0; return (t ^ (t >>> 15)) >>> 0; };

export function decodeFlatIndices(coded, W, H_) {
  const { STRETCH, SQUASH } = getFlatTables(), X = new Uint8Array(W * H_);
  const Tp = new Uint16Array(7 << 20).fill(32768), Tn = new Uint16Array(7 << 20);
  const WT = new Int32Array(128), last = new Int32Array(1 << 18).fill(-1);
  for (let k = 0; k < 16; k++) for (let i = 0; i < 7; i++) WT[k * 8 + i] = 358;

  const cLen = coded.byteLength;
  let pos = 0, x1 = 0, x2 = 0xffffffff, xx = 0, ml = 0, run = 0;
  for (let i = 0; i < 4; i++) xx = ((xx << 8) | (pos < cLen ? coded[pos++] : 0)) >>> 0;

  const sArr = new Int32Array(8), cIdx = new Int32Array(7), cx = new Uint32Array(7), cands = new Int32Array(6);
  const bitmix = (kind) => {
    const wb = kind * 8, k31 = kind * 31;
    let dot = 0;
    for (let i = 0; i < 7; i++) {
      const idx = (i << 20) + (H(cx[i], (k31 + i) >>> 0) & MASK);
      cIdx[i] = idx;
      const n10 = Tn[idx] * 10, si = ((STRETCH[Tp[idx] >>> 4] * n10) / (n10 + 6)) | 0;
      sArr[i] = si; dot += WT[wb + i] * si;
    }
    sArr[7] = 77; dot += WT[wb + 7] * 77;
    let sq = (dot >> 11) + 1408;
    sq = sq < 0 ? 0 : sq > 2816 ? 2816 : sq;
    const q = SQUASH[sq], xm = (x1 + Math.floor(((x2 - x1) * q) / 65536)) >>> 0, bit = xx <= xm ? 1 : 0;
    if (bit) x2 = xm; else x1 = (xm + 1) >>> 0;
    while (((x1 ^ x2) & 0xff000000) === 0) {
      x1 = (x1 << 8) >>> 0; x2 = ((x2 << 8) | 0xff) >>> 0;
      xx = ((xx << 8) | (pos < cLen ? coded[pos++] : 0)) >>> 0;
    }
    const err = (bit << 16) - q;
    for (let i = 0; i < 8; i++) {
      const w = WT[wb + i] + (Math.imul(err, sArr[i]) >> 19);
      WT[wb + i] = w < -16384 ? -16384 : w > 16384 ? 16384 : w;
    }
    const tgt = bit ? 65535 : 0;
    for (let i = 0; i < 7; i++) {
      const idx = cIdx[i], p = Tp[idx], n = Tn[idx];
      Tp[idx] = p + (((tgt - p) * 10) / (n * 10 + 16) | 0);
      if (n < 250) Tn[idx] = n + 1;
    }
    return bit;
  };

  for (let y = 0; y < H_; y++) {
    const row = y * W, r1 = row - W, r2 = row - 2 * W;
    for (let x = 0; x < W; x++) {
      const i = row + x;
      const g = (dx, dy) => (y + dy >= 0 && x + dx >= 0 && x + dx < W ? X[row + dy * W + x + dx] : 256);
      const a = x >= 1 ? X[i - 1] : 256, b = y >= 1 ? X[r1 + x] : 256;
      const c = y >= 1 && x >= 1 ? X[r1 + x - 1] : 256, d = y >= 1 && x + 1 < W ? X[r1 + x + 1] : 256;
      const e = x >= 2 ? X[i - 2] : 256, gv = y >= 2 ? X[r2 + x] : 256;
      const h2 = H(H(1, a), b), h4 = H(H(h2, c), d), h6 = H(H(h4, e), gv);
      const h10 = H(H(H(H(h6, g(2, -1)), g(-2, -1)), g(1, -2)), g(-1, -2));
      const lIdx = H(H(H(h10, g(-3, 0)), g(3, -1)), g(-3, -1)) & LMASK;
      const pr = last[lIdx] >= 0 ? X[last[lIdx]] : 257;
      if (pr === 257) ml = 0;

      let nC = 0;
      for (const v of [a, b, c, d, e, gv]) {
        if (v > 255) continue;
        let dup = 0;
        for (let k = 0; k < nC; k++) if (cands[k] === v) { dup = 1; break; }
        if (!dup) cands[nC++] = v;
      }
      const fl = (a === b) + 2 * (b === d) + 4 * (a === c) + 8 * (b === c) + 16 * (a === e) + 32 * (b === gv);
      const rC = run < 31 ? run : 31, mC = ml < 15 ? ml : 15;

      let hit = -1;
      for (let s = 0; s < nC; s++) {
        const cand = cands[s], m = (pr === cand ? 2 : 0) + (pr === 257 ? 1 : 0);
        cx[0] = H(h2, s); cx[1] = H(h4, s); cx[2] = H(h6, s); cx[3] = H(h10, s);
        cx[4] = H(H(7, (rC * 8 + s) >>> 0), a); cx[5] = H(H(9, (m * 8 + s) >>> 0), mC); cx[6] = H(H(11, cand), fl);
        if (bitmix(s)) { hit = cand; break; }
      }
      if (hit < 0) {
        let node = 1;
        for (let k = 7; k >= 0; k--) {
          cx[0] = H(H(21, node), a); cx[1] = H(H(22, node), b); cx[2] = H(H(H(23, node), a), b);
          cx[3] = H(24, node); cx[4] = H(H(25, node), pr); cx[5] = H(H(H(26, node), h4), 0); cx[6] = H(H(27, node), d);
          node = (node << 1) | bitmix(8 + (k > 3 ? 1 : 0));
        }
        hit = node & 255;
      }
      X[i] = hit; ml = pr === hit ? ml + 1 : 0; run = a === hit ? run + 1 : 0; last[lIdx] = i;
    }
  }
  return X;
}

export function decodeFlatPayload(bytes, h) {
  const u = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const dv = new DataView(u.buffer, u.byteOffset, u.byteLength);
  let off = HEADER_SIZE;
  const palLen = dv.getUint16(off, true), hasA = u[off + 2], stride = hasA ? 4 : 3;
  off += 3;
  if (palLen < 1 || palLen > 256 || hasA > 1 || off + palLen * stride + 4 > u.byteLength) throw new Error("KNP3: bad flat");
  const pal = u.subarray(off, off + palLen * stride); off += palLen * stride;
  const cLen = dv.getUint32(off, true); off += 4;
  if (off + cLen > u.byteLength) throw new Error("KNP3: truncated flat");
  const idx = decodeFlatIndices(u.subarray(off, off + cLen), h.width, h.height), N = h.width * h.height;
  const rgba = new Uint8ClampedArray(N * 4);
  for (let i = 0; i < N; i++) {
    const p = idx[i] * stride, o = i * 4;
    rgba[o] = pal[p]; rgba[o + 1] = pal[p + 1]; rgba[o + 2] = pal[p + 2]; rgba[o + 3] = hasA ? pal[p + 3] : 255;
  }
  return { width: h.width, height: h.height, rgba, hasAlpha: !!hasA, paletteLen: palLen };
}

export function smoothSoftAlpha(idx, levels, W, H_, iters) {
  const N = W * H_, K = levels.length, out = new Uint8Array(N);
  if (!iters) { for (let i = 0; i < N; i++) out[i] = levels[idx[i]]; return out; }
  const lo = new Float32Array(K), hi = new Float32Array(K);
  hi[K - 1] = 255;
  for (let k = 0; k < K - 1; k++) lo[k + 1] = hi[k] = 0.5 * (levels[k] + levels[k + 1]);

  const soft = new Uint8Array(N);
  let a = new Float32Array(N), b = new Float32Array(N);
  for (let y = 0; y < H_; y++) {
    const r0 = Math.max(y - 1, 0) * W, r1 = y * W, r2 = Math.min(y + 1, H_ - 1) * W;
    for (let x = 0; x < W; x++) {
      const i = r1 + x, c = idx[i];
      a[i] = levels[c];
      if (c > 0 && c < K - 1) {
        const xm = Math.max(x - 1, 0), xp = Math.min(x + 1, W - 1);
        const mn = Math.min(idx[r0 + xm], idx[r0 + x], idx[r0 + xp], idx[r1 + xm], c, idx[r1 + xp], idx[r2 + xm], idx[r2 + x], idx[r2 + xp]);
        const mx = Math.max(idx[r0 + xm], idx[r0 + x], idx[r0 + xp], idx[r1 + xm], c, idx[r1 + xp], idx[r2 + xm], idx[r2 + x], idx[r2 + xp]);
        if (mx - mn <= 1) soft[i] = 1;
      }
    }
  }
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < H_; y++) {
      const r0 = Math.max(y - 1, 0) * W, r1 = y * W, r2 = Math.min(y + 1, H_ - 1) * W;
      for (let x = 0; x < W; x++) {
        const i = r1 + x;
        if (!soft[i]) { b[i] = a[i]; continue; }
        const xm = Math.max(x - 1, 0), xp = Math.min(x + 1, W - 1), c = idx[i];
        const m = (a[r0 + xm] + a[r0 + x] + a[r0 + xp] + a[r1 + xm] + a[r1 + x] + a[r1 + xp] + a[r2 + xm] + a[r2 + x] + a[r2 + xp]) / 9;
        b[i] = m < lo[c] ? lo[c] : m > hi[c] ? hi[c] : m;
      }
    }
    [a, b] = [b, a];
  }
  for (let i = 0; i < N; i++) out[i] = Math.round(a[i] < 0 ? 0 : a[i] > 255 ? 255 : a[i]);
  return out;
}

export function decodeAlphaPayload(bytes, h) {
  const u = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const dv = new DataView(u.buffer, u.byteOffset, u.byteLength);
  let off = h.stage3End;
  const K = u[off], iters = u[off + 1]; off += 2;
  if (K < 2 || off + K + 4 > u.byteLength) throw new Error("KNP3: bad alpha");
  const levels = u.subarray(off, off + K); off += K;
  const cLen = dv.getUint32(off, true); off += 4;
  if (off + cLen > u.byteLength) throw new Error("KNP3: truncated alpha");
  return smoothSoftAlpha(decodeFlatIndices(u.subarray(off, off + cLen), h.width, h.height), levels, h.width, h.height, iters);
}
