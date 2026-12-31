// Clean-room normative KNP3 v1 CPU reference encoder & f32 synthesis reference decoder for testing.

import { getEntropyTables, getFlatTables, LBMIN } from "../src/tables.js";
import {
  HEADER_SIZE,
  MODE_NEURAL,
  MODE_FLAT,
  MODE_NEURAL_ALPHA,
  FLAG_PREVIEW_HEAD,
  FLAG_DITHER,
  FLAG_FULL_CROSS_GATE,
  FLAG_HALF_OWN_ONLY,
  TILE_H,
  computeGeometry,
  tileWidthForPlane,
  tileGrid,
  statesPerTile,
} from "../src/parser.js";
import { smoothSoftAlpha } from "../src/flat.js";

// Deterministic PRNG (xoshiro/mulberry32) for reproducible synthetic test vectors.
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

// ---- Exact integer ARM helpers (§4.3) ----
function rs(x, s) {
  return Math.floor((x + (1 << (s - 1))) / (1 << s));
}

function hswInt(z) {
  const c = clamp(z + 384, 0, 768);
  return Math.floor((z * c + 384) / 768);
}

function softInt(r) {
  const rc = Math.min(r, 8191);
  return Math.floor((rc * 256) / (2048 + rc));
}

function evalArm(c, net, ni, ah, sc, pp) {
  const h1 = new Array(ah);
  for (let j = 0; j < ah; j++) {
    let acc = net.b1[j] * 32;
    for (let i = 0; i < ni; i++) acc += c[i] * net.w1[i * ah + j];
    h1[j] = hswInt(rs(acc, 6));
  }
  const h2 = new Array(ah);
  for (let j = 0; j < ah; j++) {
    let acc = net.b2[j] * 64;
    for (let i = 0; i < ah; i++) acc += h1[i] * net.w2[i * ah + j];
    h2[j] = h1[j] + hswInt(rs(acc, 7));
  }
  let mSkip = 0, lSkip = 0;
  for (let i = 0; i < ni; i++) { mSkip += c[i] * net.sm[i]; lSkip += c[i] * net.sl[i]; }
  let mHead = 0, lHead = 0;
  for (let j = 0; j < ah; j++) { mHead += h2[j] * net.wm[j]; lHead += h2[j] * net.wl[j]; }
  const mRaw = net.bo[0] + 2 * mSkip + mHead;
  const lRaw = net.bo[1] + 2 * lSkip + lHead;

  const kSh = 17 - Math.min(sc, 4);
  const mu = Math.floor((mRaw * pp.gain + (1 << (kSh - 1))) / (1 << kSh));
  const mi = Math.floor((mu + 16) / 32);
  const dIdx = mu - mi * 32 + 16;
  const lb = clamp(Math.floor((lRaw + pp.bias * 1024 + 2048) / 4096) - LBMIN, 0, 58);
  return { mi, dIdx, lb };
}

function ifceOffset(P, p, q) {
  const base = (p * (P - 1) - ((p * (p - 1)) >> 1)) * 3;
  return base + 3 * (q - p - 1);
}

function evalIfce(Q, geom, ifce, p, x, y) {
  const { dims, P, scaleOf, qOffsets } = geom;
  const sc = scaleOf[p];
  const f = [ifce.b[3 * p] * 64, ifce.b[3 * p + 1] * 64, ifce.b[3 * p + 2] * 64];
  for (let q = p + 1; q < P; q++) {
    const sq = scaleOf[q];
    const sh = sq - sc;
    const [wq, hq] = dims[sq];
    const qx = Math.min(x >> sh, wq - 1);
    const qy = Math.min(y >> sh, hq - 1);
    const sQ6 = 1 << (6 - Math.min(sq, 4));
    const z = clamp(Q[qOffsets[q] + qy * wq + qx] * sQ6, -4096, 4096);
    const off = ifceOffset(P, p, q);
    f[0] += z * ifce.w[off];
    f[1] += z * ifce.w[off + 1];
    f[2] += z * ifce.w[off + 2];
  }
  return [rs(f[0], 7), rs(f[1], 7), rs(f[2], 7)];
}

// ---- Zero-start rANS16 encoder (§4.2) ----
function ransPut(stateObj, freq, cum) {
  let st = stateObj.st;
  const limit = freq * 1048576; // freq << 20
  if (st >= limit) {
    stateObj.words.push(st & 0xffff);
    st = Math.floor(st / 65536);
  }
  stateObj.st = Math.floor(st / freq) * 4096 + (st % freq) + cum;
}

function encodeSignedSymbolSteps(val, mi, dIdx, lb, floor, isWeight = false) {
  const { FN, FP, WFN, QR, GF, GC } = getEntropyTables();
  const fn = isWeight ? WFN[lb] : FN[lb * 32 + dIdx];
  const fp = isWeight ? WFN[lb] : FP[lb * 32 + dIdx];
  const f0 = 4096 - fn - fp;
  const diff = val - mi;
  if (diff === 0) return [[f0, 0]];

  const neg = diff < 0;
  const steps = [[neg ? fn : fp, neg ? f0 : f0 + fn]];
  const qr = QR[isWeight ? lb : Math.max(lb, floor)];
  const cOff = qr * 16;
  const fOff = qr * 15;
  let rem = Math.abs(diff);
  while (rem > 14) {
    steps.push([GF[fOff + 14], GC[cOff + 14]]);
    rem -= 14;
  }
  const k = rem - 1;
  steps.push([GF[fOff + k], GC[cOff + k]]);
  return steps;
}

function encodeRansStreams(perStateSymbols) {
  const M = perStateSymbols.length;
  const states = new Uint32Array(M);
  const runs = new Array(M);
  for (let m = 0; m < M; m++) {
    const obj = { st: 0, words: [] };
    const syms = perStateSymbols[m];
    for (let i = syms.length - 1; i >= 0; i--) {
      const steps = syms[i];
      for (let j = steps.length - 1; j >= 0; j--) {
        ransPut(obj, steps[j][0], steps[j][1]);
      }
    }
    states[m] = obj.st >>> 0;
    obj.words.reverse();
    runs[m] = obj.words;
  }
  return { states, runs };
}

function serializeStageChunk(states, runs, skipMask) {
  const M = states.length;
  let sumLen = 0;
  for (let m = 0; m < M; m++) sumLen += runs[m].length;
  const meanLen = M > 0 ? Math.round(sumLen / M) : 0;

  const deltaBytes = [];
  for (let m = 0; m < M; m++) {
    const d = runs[m].length - meanLen;
    if (d >= -127 && d <= 127) {
      deltaBytes.push(d & 0xff);
    } else {
      deltaBytes.push(0x80);
      deltaBytes.push(runs[m].length & 0xff, (runs[m].length >> 8) & 0xff);
    }
  }

  const totalBytes = 6 + M * 4 + deltaBytes.length + sumLen * 2;
  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);
  let off = 0;
  dv.setUint16(off, M, true); off += 2;
  dv.setUint16(off, skipMask, true); off += 2;
  dv.setUint16(off, meanLen, true); off += 2;
  for (let m = 0; m < M; m++) { dv.setUint32(off, states[m], true); off += 4; }
  out.set(deltaBytes, off); off += deltaBytes.length;
  for (let m = 0; m < M; m++) {
    for (const w of runs[m]) { dv.setUint16(off, w, true); off += 2; }
  }
  return out;
}

// ---- Exact Mode 1 / Mode 2 Adaptive Binary Logistic Range Encoder (§8.1) ----
function H(h, v) {
  const t = Math.imul((h ^ ((v + 0x9e3779b9) >>> 0)) >>> 0, 0x2c1b3c6d) >>> 0;
  return (t ^ (t >>> 15)) >>> 0;
}

export function encodeFlatIndices(X, width, height) {
  const { STRETCH, SQUASH } = getFlatTables();
  const TABLE_SIZE = 1 << 20;
  const TABLE_MASK = TABLE_SIZE - 1;
  const LAST_MASK = (1 << 18) - 1;
  const Tp = new Uint16Array(7 * TABLE_SIZE);
  Tp.fill(32768);
  const Tn = new Uint16Array(7 * TABLE_SIZE);
  const WT = new Int32Array(16 * 8);
  for (let k = 0; k < 16; k++) for (let i = 0; i < 7; i++) WT[k * 8 + i] = 358;
  const last = new Int32Array(1 << 18);
  last.fill(-1);

  let x1 = 0;
  let x2 = 0xffffffff;
  const out = [];
  const sArr = new Int32Array(8);
  const cIdx = new Int32Array(7);
  const cx = new Uint32Array(7);
  const cands = new Int32Array(6);

  const bitmix = (kind, bit) => {
    const wBase = kind * 8;
    const k31 = kind * 31;
    let dot = 0;
    for (let i = 0; i < 7; i++) {
      const idx = (i << 20) + (H(cx[i], (k31 + i) >>> 0) & TABLE_MASK);
      cIdx[i] = idx;
      const n10 = Tn[idx] * 10;
      const si = ((STRETCH[Tp[idx] >>> 4] * n10) / (n10 + 6)) | 0;
      sArr[i] = si;
      dot += WT[wBase + i] * si;
    }
    sArr[7] = 77;
    dot += WT[wBase + 7] * 77;
    const sq = clamp((dot >> 11) + 1408, 0, 2816);
    const q = SQUASH[sq];

    const xm = (x1 + Math.floor(((x2 - x1) * q) / 65536)) >>> 0;
    if (bit) x2 = xm; else x1 = (xm + 1) >>> 0;
    while (((x1 ^ x2) & 0xff000000) === 0) {
      out.push(x2 >>> 24);
      x1 = (x1 << 8) >>> 0;
      x2 = ((x2 << 8) | 0xff) >>> 0;
    }

    const err = (bit << 16) - q;
    for (let i = 0; i < 8; i++) {
      WT[wBase + i] = clamp(WT[wBase + i] + (Math.imul(err, sArr[i]) >> 19), -16384, 16384);
    }
    const target = bit ? 65535 : 0;
    for (let i = 0; i < 7; i++) {
      const idx = cIdx[i];
      const p = Tp[idx];
      const n = Tn[idx];
      Tp[idx] = p + (((target - p) * 10) / (n * 10 + 16) | 0);
      if (n < 250) Tn[idx] = n + 1;
    }
  };

  let ml = 0, run = 0;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    const r1 = row - width;
    const r2 = row - 2 * width;
    const hy1 = y >= 1, hy2 = y >= 2;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      const s = X[i];
      const a = x >= 1 ? X[i - 1] : 256;
      const b = hy1 ? X[r1 + x] : 256;
      const c = hy1 && x >= 1 ? X[r1 + x - 1] : 256;
      const d = hy1 && x + 1 < width ? X[r1 + x + 1] : 256;
      const e = x >= 2 ? X[i - 2] : 256;
      const g = hy2 ? X[r2 + x] : 256;
      const u = hy1 && x + 2 < width ? X[r1 + x + 2] : 256;
      const v = hy1 && x >= 2 ? X[r1 + x - 2] : 256;
      const z = hy2 && x + 1 < width ? X[r2 + x + 1] : 256;
      const t = hy2 && x >= 1 ? X[r2 + x - 1] : 256;
      const g30 = x >= 3 ? X[i - 3] : 256;
      const g31 = hy1 && x + 3 < width ? X[r1 + x + 3] : 256;
      const gm31 = hy1 && x >= 3 ? X[r1 + x - 3] : 256;

      const h2 = H(H(1, a), b);
      const h4 = H(H(h2, c), d);
      const h6 = H(H(h4, e), g);
      const h10 = H(H(H(H(h6, u), v), z), t);
      const hm = H(H(H(h10, g30), g31), gm31);
      const lIdx = hm & LAST_MASK;
      const lPos = last[lIdx];
      const pr = lPos >= 0 ? X[lPos] : 257;
      if (pr === 257) ml = 0;

      let nCand = 0;
      const pushCand = (val) => {
        if (val > 255) return;
        for (let k = 0; k < nCand; k++) if (cands[k] === val) return;
        cands[nCand++] = val;
      };
      pushCand(a); pushCand(b); pushCand(c); pushCand(d); pushCand(e); pushCand(g);

      const flags =
        (a === b ? 1 : 0) + (b === d ? 2 : 0) + (a === c ? 4 : 0) +
        (b === c ? 8 : 0) + (a === e ? 16 : 0) + (b === g ? 32 : 0);
      const runC = Math.min(run, 31);
      const mlC = Math.min(ml, 15);

      let matched = false;
      for (let slot = 0; slot < nCand; slot++) {
        const cand = cands[slot];
        const m = (pr === cand ? 2 : 0) + (pr === 257 ? 1 : 0);
        cx[0] = H(h2, slot);
        cx[1] = H(h4, slot);
        cx[2] = H(h6, slot);
        cx[3] = H(h10, slot);
        cx[4] = H(H(7, (runC * 8 + slot) >>> 0), a);
        cx[5] = H(H(9, (m * 8 + slot) >>> 0), mlC);
        cx[6] = H(H(11, cand), flags);
        const bit = s === cand ? 1 : 0;
        bitmix(slot, bit);
        if (bit) { matched = true; break; }
      }
      if (!matched) {
        let node = 1;
        for (let k = 7; k >= 0; k--) {
          cx[0] = H(H(21, node), a);
          cx[1] = H(H(22, node), b);
          cx[2] = H(H(H(23, node), a), b);
          cx[3] = H(24, node);
          cx[4] = H(H(25, node), pr);
          cx[5] = H(H(H(26, node), h4), 0);
          cx[6] = H(H(27, node), d);
          const bit = (s >> k) & 1;
          bitmix(8 + (k > 3 ? 1 : 0), bit);
          node = (node << 1) | bit;
        }
      }
      ml = pr === s ? ml + 1 : 0;
      run = a === s ? run + 1 : 0;
      last[lIdx] = i;
    }
  }
  const flush = ((x1 >>> 16) + 1) >>> 0;
  out.push((flush >>> 8) & 0xff, flush & 0xff);
  return new Uint8Array(out);
}

export function buildMode1File(width, height, palette, hasAlpha, indices, primaries = 0) {
  const coded = encodeFlatIndices(indices, width, height);
  const palLen = palette.length / (hasAlpha ? 4 : 3);
  const total = HEADER_SIZE + 2 + 1 + palette.length + 4 + coded.length;
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  out.set([0x4b, 0x4e, 0x50, 0x33], 0);
  out[4] = 1; out[5] = MODE_FLAT; out[6] = 0; out[7] = 0;
  dv.setUint16(8, width, true); dv.setUint16(10, height, true);
  out[18] = primaries;
  dv.setUint32(20, total, true); dv.setUint32(24, total, true); dv.setUint32(28, total, true);
  let off = HEADER_SIZE;
  dv.setUint16(off, palLen, true); off += 2;
  out[off++] = hasAlpha ? 1 : 0;
  out.set(palette, off); off += palette.length;
  dv.setUint32(off, coded.length, true); off += 4;
  out.set(coded, off);
  return out;
}

// ---- Exact CPU f32 Reference Synthesis (§7) ----
function hsF(x) {
  const c = x + 3;
  return x * (c < 0 ? 0 : c > 6 ? 6 : c) / 6;
}

function up2xCPU(src, wi, hi, wo, ho, ch, k) {
  const tmp = new Float32Array(wo * hi * ch);
  for (let y = 0; y < hi; y++) {
    for (let x = 0; x < wo; x++) {
      const odd = (x & 1) !== 0;
      const base = (x >> 1) + (odd ? -3 : -4);
      const o = (y * wo + x) * ch;
      for (let j = 0; j < 8; j++) {
        const w = odd ? k[7 - j] : k[j];
        const sx = clamp(base + j, 0, wi - 1);
        const s = (y * wi + sx) * ch;
        for (let c = 0; c < ch; c++) tmp[o + c] += w * src[s + c];
      }
    }
  }
  const dst = new Float32Array(wo * ho * ch);
  for (let y = 0; y < ho; y++) {
    const odd = (y & 1) !== 0;
    const base = (y >> 1) + (odd ? -3 : -4);
    for (let x = 0; x < wo; x++) {
      const o = (y * wo + x) * ch;
      for (let j = 0; j < 8; j++) {
        const w = odd ? k[7 - j] : k[j];
        const sy = clamp(base + j, 0, hi - 1);
        const s = (sy * wo + x) * ch;
        for (let c = 0; c < ch; c++) dst[o + c] += w * tmp[s + c];
      }
    }
  }
  return dst;
}

function bilSample(tex, sw, sh, ch, x, y, dw, dh, out, outOff) {
  const u = ((x + 0.5) / dw) * sw - 0.5;
  const v = ((y + 0.5) / dh) * sh - 0.5;
  const u0 = Math.floor(u), v0 = Math.floor(v);
  const fx = u - u0, fy = v - v0;
  const x0 = clamp(u0, 0, sw - 1), x1 = clamp(u0 + 1, 0, sw - 1);
  const y0 = clamp(v0, 0, sh - 1), y1 = clamp(v0 + 1, 0, sh - 1);
  const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
  const i00 = (y0 * sw + x0) * ch, i10 = (y0 * sw + x1) * ch;
  const i01 = (y1 * sw + x0) * ch, i11 = (y1 * sw + x1) * ch;
  for (let c = 0; c < ch; c++) {
    out[outOff + c] = w00 * tex[i00 + c] + w10 * tex[i10 + c] + w01 * tex[i01 + c] + w11 * tex[i11 + c];
  }
}

function r2Dither(x, y, c) {
  const u = (Math.imul(x, 3242174889) + Math.imul(y, 2447445414)) >>> 0;
  const f = ((u + Math.imul(c, 1431655765)) >>> 0) * 2.3283064365386963e-10;
  const tri = f < 0.5 ? Math.sqrt(2 * f) - 1 : 1 - Math.sqrt(Math.max(2 - 2 * f, 0));
  return tri / 255;
}

export function synthesizeCPU(header, synth, Q, { previewOnly = false, alphaPlane = null } = {}) {
  const geom = computeGeometry(header.width, header.height, header.scales);
  const { dims, P, norm, qOffsets } = geom;
  const S = header.scales;
  const n2 = S - 2;
  const [W, H] = dims[0];
  const [w1, h1] = dims[1];
  const [w2, h2] = dims[2];

  // Build lin2 (n2 channels at dims[2])
  let cur = new Float32Array(dims[S - 1][0] * dims[S - 1][1]);
  {
    const o = qOffsets[P - 1];
    for (let i = 0; i < cur.length; i++) cur[i] = Q[o + i] * norm[S - 1];
  }
  let curCh = 1;
  for (let s = S - 1; s >= 3; s--) {
    const [wi, hi] = dims[s];
    const [wo, ho] = dims[s - 1];
    const up = up2xCPU(cur, wi, hi, wo, ho, curCh, synth.up.subarray((s - 2) * 8, (s - 1) * 8));
    const nextCh = curCh + 1;
    const next = new Float32Array(wo * ho * nextCh);
    const pOff = qOffsets[s + 1];
    for (let i = 0; i < wo * ho; i++) {
      next[i * nextCh] = Q[pOff + i] * norm[s - 1];
      for (let c = 0; c < curCh; c++) next[i * nextCh + 1 + c] = up[i * curCh + c];
    }
    cur = next;
    curCh = nextCh;
  }
  const lin2 = cur;

  // Quarter-res stage (q_ch > 0)
  let fq = null;
  if (header.qCh > 0) {
    const qc = header.qCh;
    const t = new Float32Array(w2 * h2 * qc);
    for (let i = 0; i < w2 * h2; i++) {
      for (let o = 0; o < qc; o++) {
        let sa = synth.a2b[o], sg = synth.g2b[o];
        for (let k = 0; k < n2; k++) {
          const x = lin2[i * n2 + k];
          sa += synth.a2[o * n2 + k] * x;
          sg += synth.g2[o * n2 + k] * x;
        }
        t[i * qc + o] = hsF(sa) * sg;
      }
    }
    fq = new Float32Array(w2 * h2 * 8);
    const hBuf = new Float32Array(qc);
    for (let y = 0; y < h2; y++) {
      for (let x = 0; x < w2; x++) {
        for (let c = 0; c < qc; c++) {
          let dw = synth.d2b[c];
          for (let dy = -2; dy <= 2; dy++) {
            const sy = clamp(y + dy, 0, h2 - 1);
            for (let dx = -2; dx <= 2; dx++) {
              const sx = clamp(x + dx, 0, w2 - 1);
              dw += synth.d2[c * 25 + (dy + 2) * 5 + (dx + 2)] * t[(sy * w2 + sx) * qc + c];
            }
          }
          hBuf[c] = t[(y * w2 + x) * qc + c] + hsF(dw);
        }
        for (let o = 0; o < 8; o++) {
          let s = synth.v2b[o];
          for (let c = 0; c < qc; c++) s += synth.v2[o * qc + c] * hBuf[c];
          fq[(y * w2 + x) * 8 + o] = s;
        }
      }
    }
  }

  // Stage 1 preview head
  if (previewOnly && header.hasPreviewHead) {
    const pvInCh = n2 + (header.qCh > 0 ? 8 : 0);
    const rgbQ = new Float32Array(w2 * h2 * 3);
    for (let i = 0; i < w2 * h2; i++) {
      for (let c = 0; c < 3; c++) {
        let s = synth.r4b[c];
        for (let k = 0; k < n2; k++) s += synth.r4[c * pvInCh + k] * lin2[i * n2 + k];
        if (fq) for (let k = 0; k < 8; k++) s += synth.r4[c * pvInCh + n2 + k] * fq[i * 8 + k];
        rgbQ[i * 3 + c] = s;
      }
    }
    const rgba = new Uint8ClampedArray(W * H * 4);
    const px = new Float32Array(3);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        bilSample(rgbQ, w2, h2, 3, x, y, W, H, px, 0);
        const o = (y * W + x) * 4;
        for (let c = 0; c < 3; c++) {
          let v = px[c] + (header.dither ? r2Dither(x, y, c) : 0);
          rgba[o + c] = Math.round(clamp(v, 0, 1) * 255);
        }
        rgba[o + 3] = 255;
      }
    }
    return rgba;
  }

  // own1 + lin1 at dims[1]
  const own1 = new Float32Array(w1 * h1 * 4);
  const n1 = w1 * h1;
  for (let i = 0; i < n1; i++) {
    own1[i * 4] = Q[i] * norm[1];
    own1[i * 4 + 1] = Q[i + n1] * norm[1];
    own1[i * 4 + 2] = Q[i + 2 * n1] * norm[1];
    own1[i * 4 + 3] = Q[i + 3 * n1] * norm[1];
  }
  const lin1Ch = header.halfOwnOnly ? 4 : 4 + n2;
  const x1Ch = lin1Ch + (header.qCh > 0 ? 8 : 0);
  const upLin2 = header.halfOwnOnly ? null : up2xCPU(lin2, w2, h2, w1, h1, n2, synth.up.subarray(0, 8));

  const x1 = new Float32Array(w1 * h1 * x1Ch);
  for (let y = 0; y < h1; y++) {
    for (let x = 0; x < w1; x++) {
      const i = y * w1 + x;
      const base = i * x1Ch;
      for (let c = 0; c < 4; c++) x1[base + c] = own1[i * 4 + c];
      if (!header.halfOwnOnly) {
        for (let c = 0; c < n2; c++) x1[base + 4 + c] = upLin2[i * n2 + c];
      }
      if (fq) bilSample(fq, w2, h2, 8, x, y, w1, h1, x1, base + lin1Ch);
    }
  }

  // Half-res stage
  const hc = header.hCh;
  const th = new Float32Array(w1 * h1 * hc);
  for (let i = 0; i < w1 * h1; i++) {
    const xb = i * x1Ch;
    for (let o = 0; o < hc; o++) {
      let sa = synth.a1b[o], sg = synth.g1b[o];
      for (let k = 0; k < x1Ch; k++) {
        const xv = x1[xb + k];
        sa += synth.a1[o * x1Ch + k] * xv;
        sg += synth.g1[o * x1Ch + k] * xv;
      }
      th[i * hc + o] = hsF(sa) * sg;
    }
  }
  const fh = new Float32Array(w1 * h1 * 8);
  const ah = new Float32Array(w1 * h1 * 4);
  const hh = new Float32Array(hc);
  for (let y = 0; y < h1; y++) {
    for (let x = 0; x < w1; x++) {
      for (let c = 0; c < hc; c++) {
        let dw = synth.d1b[c];
        for (let dy = -2; dy <= 2; dy++) {
          const sy = clamp(y + dy, 0, h1 - 1);
          for (let dx = -2; dx <= 2; dx++) {
            const sx = clamp(x + dx, 0, w1 - 1);
            dw += synth.d1[c * 25 + (dy + 2) * 5 + (dx + 2)] * th[(sy * w1 + sx) * hc + c];
          }
        }
        hh[c] = th[(y * w1 + x) * hc + c] + hsF(dw);
      }
      const fb = (y * w1 + x) * 8;
      for (let o = 0; o < 8; o++) {
        let s = synth.v1b[o];
        for (let c = 0; c < hc; c++) s += synth.v1[o * hc + c] * hh[c];
        fh[fb + o] = s;
      }
      const ab = (y * w1 + x) * 4;
      for (let o = 0; o < 4; o++) {
        let s = synth.dyab[o];
        for (let k = 0; k < 8; k++) s += synth.dya[o * 8 + k] * fh[fb + k];
        ah[ab + o] = s;
      }
    }
  }

  // Full-res stage on extended canvas [-R .. W-1+R] x [-R .. H-1+R] (R = 2)
  const R = 2;
  const EW = W + 2 * R;
  const EH = H + 2 * R;
  const fc = header.fCh;
  const x0Ext = new Float32Array(EW * EH * 12);
  const t0Ext = new Float32Array(EW * EH * fc);

  for (let ey = 0; ey < EH; ey++) {
    const Y = ey - R;
    for (let ex = 0; ex < EW; ex++) {
      const X = ex - R;
      const xb = (ey * EW + ex) * 12;
      for (let m = 0; m < 4; m++) {
        let sum = 0;
        for (let ty = -3; ty <= 2; ty++) {
          if (((Y + ty) & 1) !== 0) continue;
          const sy = clamp((Y + ty) >> 1, 0, h1 - 1);
          for (let tx = -3; tx <= 2; tx++) {
            if (((X + tx) & 1) !== 0) continue;
            const sx = clamp((X + tx) >> 1, 0, w1 - 1);
            sum += synth.atom[m * 36 + (ty + 3) * 6 + (tx + 3)] * own1[(sy * w1 + sx) * 4 + m];
          }
        }
        x0Ext[xb + m] = sum;
      }
      bilSample(fh, w1, h1, 8, X, Y, W, H, x0Ext, xb + 4);

      const tb = (ey * EW + ex) * fc;
      for (let o = 0; o < fc; o++) {
        let sa = synth.a0b[o];
        for (let k = 0; k < 12; k++) sa += synth.a0[o * 12 + k] * x0Ext[xb + k];
        let v = hsF(sa);
        if (header.fullCrossGate) {
          let sg = synth.g0b[o];
          for (let k = 0; k < 8; k++) sg += synth.g0[o * 8 + k] * x0Ext[xb + 4 + k];
          v *= sg;
        }
        t0Ext[tb + o] = v;
      }
    }
  }

  // DW3x3 + w2 + rgb_base + Y_luma on [1..EW-2] x [1..EH-2]
  const rgbExt = new Float32Array(EW * EH * 3);
  const yExt = new Float32Array(EW * EH);
  const h0 = new Float32Array(fc);
  const e0 = new Float32Array(8);

  for (let ey = 1; ey < EH - 1; ey++) {
    for (let ex = 1; ex < EW - 1; ex++) {
      for (let c = 0; c < fc; c++) {
        let dw = synth.d0b[c];
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            dw += synth.d0[c * 9 + (dy + 1) * 3 + (dx + 1)] * t0Ext[((ey + dy) * EW + (ex + dx)) * fc + c];
          }
        }
        h0[c] = t0Ext[(ey * EW + ex) * fc + c] + hsF(dw);
      }
      for (let o = 0; o < 8; o++) {
        let s = synth.w2b[o];
        for (let c = 0; c < fc; c++) s += synth.w2[o * fc + c] * h0[c];
        e0[o] = hsF(s);
      }
      const xb = (ey * EW + ex) * 12;
      const rb = (ey * EW + ex) * 3;
      for (let c = 0; c < 3; c++) {
        let s = synth.b3[c];
        for (let o = 0; o < 8; o++) s += synth.w3[c * 8 + o] * e0[o];
        for (let k = 0; k < 12; k++) s += synth.ws[c * 12 + k] * x0Ext[xb + k];
        rgbExt[rb + c] = s;
      }
      yExt[ey * EW + ex] = 0.299 * rgbExt[rb] + 0.587 * rgbExt[rb + 1] + 0.114 * rgbExt[rb + 2];
    }
  }

  // Oriented 3x3 luma filters + crop [0..W-1]x[0..H-1] + R2 dither
  const rgba = new Uint8ClampedArray(W * H * 4);
  const wDyn = new Float32Array(4);
  for (let y = 0; y < H; y++) {
    const ey = y + R;
    for (let x = 0; x < W; x++) {
      const ex = x + R;
      bilSample(ah, w1, h1, 4, x, y, W, H, wDyn, 0);
      let delta = 0;
      for (let k = 0; k < 4; k++) {
        let fk = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            fk += synth.dy[k * 9 + (dy + 1) * 3 + (dx + 1)] * yExt[(ey + dy) * EW + (ex + dx)];
          }
        }
        delta += fk * wDyn[k];
      }
      const rb = (ey * EW + ex) * 3;
      const o = (y * W + x) * 4;
      for (let c = 0; c < 3; c++) {
        let v = rgbExt[rb + c] + delta + (header.dither ? r2Dither(x, y, c) : 0);
        rgba[o + c] = Math.round(clamp(v, 0, 1) * 255);
      }
      rgba[o + 3] = alphaPlane ? alphaPlane[y * W + x] : 255;
    }
  }
  return rgba;
}

// ---- Synthetic Neural (.kino Mode 0 / Mode 2) Generator ----
const C12 = [
  [-1, 0], [0, -1], [-1, -1], [1, -1],
  [-2, 0], [0, -2], [-2, -1], [2, -1],
  [-1, -2], [1, -2], [-3, 0], [0, -3],
];

export function generateSyntheticKino({
  width = 73,
  height = 59,
  scales = 4,
  qCh = 0,
  hCh = 24,
  fCh = 16,
  armH0 = 16,
  armH1 = 8,
  tileW = 128,
  primaries = 0,
  hasPreviewHead = true,
  dither = true,
  fullCrossGate = false,
  halfOwnOnly = false,
  mode = MODE_NEURAL,
  skipMask1 = 0,
  skipMask2 = 0,
  skipMask3 = 0,
  extremeArmBias = false,
  extremeMag = false,
  synthQIdx = 12,
  seed = 1337,
} = {}) {
  const rng = mulberry32(seed);
  const geom = computeGeometry(width, height, scales);
  const { dims, P, scaleOf, qOffsets, qTotal } = geom;
  const flags =
    (hasPreviewHead ? FLAG_PREVIEW_HEAD : 0) |
    (dither ? FLAG_DITHER : 0) |
    (fullCrossGate ? FLAG_FULL_CROSS_GATE : 0) |
    (halfOwnOnly ? FLAG_HALF_OWN_ONLY : 0);

  const header = {
    version: 1, mode, flags, scales, width, height, qCh, hCh, fCh,
    armH0, armH1, tileW, primaries,
    hasPreviewHead, dither, fullCrossGate, halfOwnOnly, P,
  };

  // Generate quantized tensors matching §5.3
  const n2 = scales - 2;
  const i1 = (halfOwnOnly ? 4 : 4 + n2) + (qCh > 0 ? 8 : 0);
  const randInt = (lo, hi) => lo + Math.floor(rng() * (hi - lo + 1));

  // Manifest helper: [name, len, kind, qIdx, lbIdx, rawInts]
  const qSynth = (name, len, scale = 8, qIdx = synthQIdx, lbIdx = 28) => {
    const ints = new Int32Array(len);
    for (let i = 0; i < len; i++) ints[i] = randInt(-scale, scale);
    return [name, len, "f", qIdx, lbIdx, ints];
  };
  const qArm = (name, len, kind, mag = 18, qIdx = null, lbIdx = 32) => {
    const qBits = kind === "q7" ? 7 : 8;
    const qi = qIdx ?? (qBits * 2); // shift 0
    const sh = qBits - (qi >> 1);
    const ints = new Int32Array(len);
    for (let i = 0; i < len; i++) {
      ints[i] = clamp(randInt(-mag, mag), Math.ceil(-2047 / (1 << sh)), Math.floor(2047 / (1 << sh)));
    }
    return [name, len, kind, qi, lbIdx, ints];
  };

  const tList = [];
  // Up filters: sum roughly to 1 across even/odd phases
  {
    const upInts = new Int32Array(n2 * 8);
    const baseK = [0, -2, 8, 26, 26, 8, -2, 0]; // /64 -> qIdx=12 (step=1/64)
    for (let s = 0; s < n2; s++) {
      for (let j = 0; j < 8; j++) upInts[s * 8 + j] = baseK[j] + randInt(-1, 1);
    }
    tList.push(["up", n2 * 8, "f", 12, 26, upInts]);
  }
  if (qCh > 0) {
    tList.push(
      qSynth("a2", qCh * n2, 12), qSynth("a2b", qCh, 8),
      qSynth("g2", qCh * n2, 12), qSynth("g2b", qCh, 10),
      qSynth("d2", qCh * 25, 6), qSynth("d2b", qCh, 6),
      qSynth("v2", 8 * qCh, 8), qSynth("v2b", 8, 8),
    );
  }
  tList.push(
    qSynth("a1", hCh * i1, 10), qSynth("a1b", hCh, 8),
    qSynth("g1", hCh * i1, 10), qSynth("g1b", hCh, 10),
    qSynth("d1", hCh * 25, 5), qSynth("d1b", hCh, 6),
    qSynth("v1", 8 * hCh, 8), qSynth("v1b", 8, 8),
    qSynth("atom", 4 * 36, 12),
    qSynth("a0", fCh * 12, 10), qSynth("a0b", fCh, 8),
  );
  if (fullCrossGate) {
    tList.push(qSynth("g0", fCh * 8, 10), qSynth("g0b", fCh, 10));
  }
  tList.push(
    qSynth("d0", fCh * 9, 8), qSynth("d0b", fCh, 6),
    qSynth("w2", 8 * fCh, 8), qSynth("w2b", 8, 8),
    qSynth("w3", 3 * 8, 12), qSynth("ws", 3 * 12, 10),
    qSynth("dy", 4 * 9, 10), qSynth("dya", 4 * 8, 8), qSynth("dyab", 4, 8),
  );
  if (hasPreviewHead) {
    tList.push(qSynth("r4", 3 * (n2 + (qCh > 0 ? 8 : 0)), 14));
  }

  const cB1 = qArm("arm_c_b1", armH0, "q8", 40);
  const cB2 = qArm("arm_h0_b2", armH0, "q8", 40);
  if (extremeArmBias) {
    // Exercise full [-2047, 2047] Q8 range (which overflows f16 if pre-multiplied by 64!)
    cB1[5][0] = 2047; cB1[5][1] = -2047;
    cB2[5][0] = 2047; cB2[5][1] = -2047; cB2[5][2] = 1500; cB2[5][3] = -1500;
  }
  tList.push(
    qArm("arm_c_w1", 22 * armH0, "q7", 14), cB1,
    qArm("arm_c_sm", 22, "q8", 14), qArm("arm_c_sl", 22, "q8", 12),
    qArm("arm_h0_w2", armH0 * armH0, "q7", 14), cB2,
    qArm("arm_h0_wm", armH0, "q8", 14), qArm("arm_h0_wl", armH0, "q8", 12),
    qArm("arm_m_w1", 10 * armH1, "q7", 14), qArm("arm_m_b1", armH1, "q8", 40),
    qArm("arm_m_sm", 10, "q8", 14), qArm("arm_m_sl", 10, "q8", 12),
    qArm("arm_h1_w2", armH1 * armH1, "q7", 14), qArm("arm_h1_b2", armH1, "q8", 40),
    qArm("arm_h1_wm", armH1, "q8", 14), qArm("arm_h1_wl", armH1, "q8", 12),
    qArm("ifce_w", (3 * P * (P - 1)) / 2, "q7", 12),
    qArm("ifce_b", 3 * P, "q7", 20),
  );

  // Materialize exact decoded tensors & encode weight rANS stream
  const tensors = {};
  const weightSyms = [];
  for (const [name, len, kind, qIdx, lbIdx, ints] of tList) {
    if (kind === "f") {
      const arr = new Float32Array(len);
      const step = 2 ** -(qIdx >> 1) * (qIdx & 1 ? Math.SQRT1_2 : 1.0);
      for (let i = 0; i < len; i++) {
        arr[i] = ints[i] * step;
        if (lbIdx !== 255) weightSyms.push(encodeSignedSymbolSteps(ints[i], 0, 16, lbIdx, 0, true));
      }
      tensors[name] = arr;
    } else {
      const qBits = kind === "q7" ? 7 : 8;
      const sh = qBits - (qIdx >> 1);
      const arr = new Int16Array(len);
      for (let i = 0; i < len; i++) {
        arr[i] = ints[i] << sh;
        if (lbIdx !== 255) weightSyms.push(encodeSignedSymbolSteps(ints[i], 0, 16, lbIdx, 0, true));
      }
      tensors[name] = arr;
    }
  }

  const b3 = new Float32Array([0.48, 0.51, 0.46]);
  const r4b = hasPreviewHead ? new Float32Array([0.5, 0.5, 0.5]) : null;
  const armBo0 = new Int32Array([120, 42000]);
  const armBo1 = new Int32Array([-80, 38000]);
  const planeParams = Array.from({ length: P }, (_, p) => ({
    gain: 28 + p * 3,
    bias: -4 + p * 2,
    floor: 8 + (p % 4),
  }));

  const arm = {
    causal: {
      w1: tensors.arm_c_w1, b1: tensors.arm_c_b1, sm: tensors.arm_c_sm, sl: tensors.arm_c_sl,
      w2: tensors.arm_h0_w2, b2: tensors.arm_h0_b2, wm: tensors.arm_h0_wm, wl: tensors.arm_h0_wl,
      bo: armBo0,
    },
    detail: {
      w1: tensors.arm_m_w1, b1: tensors.arm_m_b1, sm: tensors.arm_m_sm, sl: tensors.arm_m_sl,
      w2: tensors.arm_h1_w2, b2: tensors.arm_h1_b2, wm: tensors.arm_h1_wm, wl: tensors.arm_h1_wl,
      bo: armBo1,
    },
  };
  const ifce = { w: tensors.ifce_w, b: tensors.ifce_b };
  const synth = {
    up: tensors.up,
    a2: tensors.a2 ?? null, a2b: tensors.a2b ?? null,
    g2: tensors.g2 ?? null, g2b: tensors.g2b ?? null,
    d2: tensors.d2 ?? null, d2b: tensors.d2b ?? null,
    v2: tensors.v2 ?? null, v2b: tensors.v2b ?? null,
    a1: tensors.a1, a1b: tensors.a1b,
    g1: tensors.g1, g1b: tensors.g1b,
    d1: tensors.d1, d1b: tensors.d1b,
    v1: tensors.v1, v1b: tensors.v1b,
    atom: tensors.atom,
    a0: tensors.a0, a0b: tensors.a0b,
    g0: tensors.g0 ?? null, g0b: tensors.g0b ?? null,
    d0: tensors.d0, d0b: tensors.d0b,
    w2: tensors.w2, w2b: tensors.w2b,
    w3: tensors.w3, ws: tensors.ws, b3,
    dy: tensors.dy, dya: tensors.dya, dyab: tensors.dyab,
    r4: tensors.r4 ?? null, r4b,
  };

  // Generate ground-truth latent planes Q (with spatial structure + borders + optional extreme mag)
  const Q = new Int32Array(qTotal);
  const stage1Planes = [];
  for (let p = P - 1; p >= 4; p--) stage1Planes.push(p);

  for (let p = 0; p < P; p++) {
    const skipped =
      (p >= 4 && ((skipMask1 & (1 << (P - 1 - p))) !== 0)) ||
      (p === 3 && (skipMask2 & 1) !== 0) ||
      (p <= 2 && ((skipMask3 & (1 << (2 - p))) !== 0));
    if (skipped) continue;
    const sc = scaleOf[p];
    const [w, h] = dims[sc];
    const off = qOffsets[p];
    const amp = p >= 3 ? 6 : 3;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const wave = Math.round(amp * Math.sin(x * 0.23 + p) * Math.cos(y * 0.19 - p));
        Q[off + y * w + x] = wave + randInt(-2, 2);
      }
    }
    if (extremeMag && p === 3 && w * h > 4) {
      Q[off + 2] = 350; // > 20 * 14 = 280 to exercise >20 geometric escapes!
      Q[off + 3] = -310;
    }
  }

  // Encode causal stage helper
  const encodeCausalStage = (planes, skipMask) => {
    let maxTiles = 1;
    for (let k = 0; k < planes.length; k++) {
      if (skipMask & (1 << k)) continue;
      const p = planes[k];
      const sc = scaleOf[p];
      const [w, h] = dims[sc];
      const tw = tileWidthForPlane(tileW, p, sc);
      maxTiles = Math.max(maxTiles, tileGrid(w, h, tw).tiles);
    }
    const M = Math.max(maxTiles * 4, 8);
    const perState = Array.from({ length: M }, () => []);

    for (let k = 0; k < planes.length; k++) {
      if (skipMask & (1 << k)) continue;
      const p = planes[k];
      const sc = scaleOf[p];
      const [w, h] = dims[sc];
      const tw = tileWidthForPlane(tileW, p, sc);
      const grid = tileGrid(w, h, tw);
      const S = statesPerTile(M, grid.tiles);
      const sQ6 = 1 << (6 - Math.min(sc, 4));
      const pOff = qOffsets[p];
      const hasPar = p < P - 1;
      const [pw, ph] = hasPar ? dims[sc + 1] : [0, 0];
      const parOff = hasPar ? qOffsets[p + 1] : 0;
      const parScale = hasPar ? 1 << (6 - Math.min(sc + 1, 4)) : 0;

      for (let tb = 0; tb < grid.nr; tb++) {
        for (let tc = 0; tc < grid.nc; tc++) {
          const ti = tb * grid.nc + tc;
          for (let t = 0; t < tw; t++) {
            for (let r = 0; r < TILE_H; r++) {
              const y = tb * TILE_H + r;
              const x = tc * tw - 3 * r + t;
              if (x < 0 || x >= w || y >= h) continue;

              const c = new Array(22).fill(0);
              for (let i = 0; i < 12; i++) {
                const [dx, dy] = C12[i];
                const r2 = Math.max(r + dy, 0);
                const xs = tc * tw - 3 * r2;
                const fMin = Math.max(0, -xs);
                const eMax = Math.min(tw - 1, w - 1 - xs);
                const t3 = clamp(t + dx + 3 * dy, fMin, Math.max(eMax, fMin));
                const valid = eMax >= fMin && t3 < t;
                c[i] = valid ? clamp(Q[pOff + (tb * TILE_H + r2) * w + (xs + t3)] * sQ6, -4096, 4096) : 0;
              }
              if (hasPar) {
                const px = x >> 1, py = y >> 1;
                const mx = 2 * (x & 1) - 1, my = 2 * (y & 1) - 1;
                const p0 = clamp(Q[parOff + py * pw + px] * parScale, -4096, 4096);
                const pTap = (dx, dy) => clamp(Q[parOff + clamp(py + my * dy, 0, ph - 1) * pw + clamp(px + mx * dx, 0, pw - 1)] * parScale, -4096, 4096);
                c[12] = p0;
                c[13] = clamp(pTap(-1, 0) - p0, -4096, 4096);
                c[14] = clamp(pTap(1, 0) - p0, -4096, 4096);
                c[15] = clamp(pTap(0, -1) - p0, -4096, 4096);
                c[16] = clamp(pTap(0, 1) - p0, -4096, 4096);
                c[21] = softInt(2 * Math.abs(c[13]) + 2 * Math.abs(c[14]) + 2 * Math.abs(c[15]) + 2 * Math.abs(c[16]));
              }
              const f = evalIfce(Q, geom, ifce, p, x, y);
              c[17] = f[0]; c[18] = f[1]; c[19] = f[2];
              c[20] = softInt(
                2 * Math.abs(c[0] - c[1]) + 2 * Math.abs(c[0] - c[2]) +
                2 * Math.abs(c[1] - c[2]) + 2 * Math.abs(c[1] - c[3]) +
                Math.abs(c[0] - c[4]) + Math.abs(c[1] - c[5]) +
                Math.abs(c[0]) + Math.abs(c[1]),
              );

              const { mi, dIdx, lb } = evalArm(c, arm.causal, 22, armH0, sc, planeParams[p]);
              const stateIdx = ti * S + (r % S);
              perState[stateIdx].push(encodeSignedSymbolSteps(Q[pOff + y * w + x], mi, dIdx, lb, planeParams[p].floor));
            }
          }
        }
      }
    }
    const { states, runs } = encodeRansStreams(perState);
    return serializeStageChunk(states, runs, skipMask);
  };

  // Encode detail stage (Stage 3: p = 2, 1, 0)
  const encodeDetailStage = (skipMask) => {
    const M = 64;
    const perState = Array.from({ length: M }, () => []);
    const [w1, h1] = dims[1];
    const rd = (plane, x, y) => {
      if (plane < 0) return 0;
      const cx = clamp(x, 0, w1 - 1), cy = clamp(y, 0, h1 - 1);
      return clamp(Q[qOffsets[plane] + cy * w1 + cx] * 32, -4096, 4096);
    };
    const detPlanes = [2, 1, 0];
    for (let idx = 0; idx < 3; idx++) {
      if (skipMask & (1 << idx)) continue;
      const p = detPlanes[idx];
      const d1p = p < 2 ? p + 1 : -1;
      const d2p = p === 0 ? 2 : -1;
      const pOff = qOffsets[p];
      for (let y = 0; y < h1; y++) {
        for (let x = 0; x < w1; x++) {
          const f = evalIfce(Q, geom, ifce, p, x, y);
          const Lc = rd(3, x, y), Lw = rd(3, x - 1, y), Le = rd(3, x + 1, y), Ln = rd(3, x, y - 1), Ls = rd(3, x, y + 1);
          const c = [
            f[0], f[1], f[2],
            softInt(4 * Math.abs(Lw - Le)),
            softInt(4 * Math.abs(Ln - Ls)),
            softInt(2 * (Math.abs(Lc - Lw) + Math.abs(Lc - Le) + Math.abs(Lc - Ln) + Math.abs(Lc - Ls))),
            softInt(8 * Math.abs(rd(d1p, x, y))),
            softInt(
              4 * (Math.abs(rd(d1p, x - 1, y)) + Math.abs(rd(d1p, x + 1, y)) + Math.abs(rd(d1p, x, y - 1)) + Math.abs(rd(d1p, x, y + 1))) +
              3 * (Math.abs(rd(d1p, x - 1, y - 1)) + Math.abs(rd(d1p, x + 1, y - 1)) + Math.abs(rd(d1p, x - 1, y + 1)) + Math.abs(rd(d1p, x + 1, y + 1))),
            ),
            softInt(8 * Math.abs(rd(d2p, x, y))),
            softInt(
              4 * (Math.abs(rd(d2p, x - 1, y)) + Math.abs(rd(d2p, x + 1, y)) + Math.abs(rd(d2p, x, y - 1)) + Math.abs(rd(d2p, x, y + 1))) +
              3 * (Math.abs(rd(d2p, x - 1, y - 1)) + Math.abs(rd(d2p, x + 1, y - 1)) + Math.abs(rd(d2p, x - 1, y + 1)) + Math.abs(rd(d2p, x + 1, y + 1))),
            ),
          ];
          const { mi, dIdx, lb } = evalArm(c, arm.detail, 10, armH1, 1, planeParams[p]);
          const k = y * w1 + x;
          perState[k % M].push(encodeSignedSymbolSteps(Q[pOff + k], mi, dIdx, lb, planeParams[p].floor));
        }
      }
    }
    const { states, runs } = encodeRansStreams(perState);
    return serializeStageChunk(states, runs, skipMask);
  };

  // Build WeightBlock bytes
  const wRans = encodeRansStreams([weightSyms]);
  const wWords = wRans.runs[0];
  const wbSize = 28 + 3 * P + (hasPreviewHead ? 12 : 0) + tList.length * 2 + 8 + wWords.length * 2;
  const wb = new Uint8Array(wbSize);
  const wbv = new DataView(wb.buffer);
  let off = 0;
  for (let i = 0; i < 3; i++) { wbv.setFloat32(off, b3[i], true); off += 4; }
  wbv.setInt32(off, armBo0[0], true); wbv.setInt32(off + 4, armBo0[1], true); off += 8;
  wbv.setInt32(off, armBo1[0], true); wbv.setInt32(off + 4, armBo1[1], true); off += 8;
  for (let p = 0; p < P; p++) {
    wb[off] = planeParams[p].gain;
    wbv.setInt8(off + 1, planeParams[p].bias);
    wb[off + 2] = planeParams[p].floor;
    off += 3;
  }
  if (hasPreviewHead) {
    for (let i = 0; i < 3; i++) { wbv.setFloat32(off, r4b[i], true); off += 4; }
  }
  for (const [, , , qIdx, lbIdx] of tList) { wb[off++] = qIdx; wb[off++] = lbIdx; }
  wbv.setUint32(off, wRans.states[0], true); off += 4;
  wbv.setUint32(off, wWords.length, true); off += 4;
  for (const w of wWords) { wbv.setUint16(off, w, true); off += 2; }

  const chunk1 = encodeCausalStage(stage1Planes, skipMask1);
  const chunk2 = encodeCausalStage([3], skipMask2);
  const chunk3 = encodeDetailStage(skipMask3);

  let alphaPayload = new Uint8Array(0);
  let expectedAlpha = null;
  if (mode === MODE_NEURAL_ALPHA) {
    const levels = Uint8Array.from([0, 32, 64, 96, 128, 160, 192, 224, 255]);
    const smoothIters = 10;
    const idx = new Uint8Array(width * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const dist = Math.hypot((x - width * 0.5) / (width * 0.45), (y - height * 0.5) / (height * 0.45));
        const lvl = clamp(Math.round((1.15 - dist) * (levels.length - 1)), 0, levels.length - 1);
        idx[y * width + x] = lvl;
      }
    }
    const coded = encodeFlatIndices(idx, width, height);
    alphaPayload = new Uint8Array(2 + levels.length + 4 + coded.length);
    const adv = new DataView(alphaPayload.buffer);
    alphaPayload[0] = levels.length;
    alphaPayload[1] = smoothIters;
    alphaPayload.set(levels, 2);
    adv.setUint32(2 + levels.length, coded.length, true);
    alphaPayload.set(coded, 2 + levels.length + 4);
    expectedAlpha = smoothSoftAlpha(idx, levels, width, height, smoothIters);
  }

  const stage1End = HEADER_SIZE + wb.length + chunk1.length;
  const stage2End = stage1End + chunk2.length;
  const stage3End = stage2End + chunk3.length;
  const totalLen = stage3End + alphaPayload.length;

  const file = new Uint8Array(totalLen);
  const fdv = new DataView(file.buffer);
  file.set([0x4b, 0x4e, 0x50, 0x33], 0);
  file[4] = 1; file[5] = mode; file[6] = flags; file[7] = scales;
  fdv.setUint16(8, width, true); fdv.setUint16(10, height, true);
  file[12] = qCh; file[13] = hCh; file[14] = fCh;
  file[15] = ((armH1 / 4) << 4) | (armH0 / 4);
  fdv.setUint16(16, tileW, true);
  file[18] = primaries; file[19] = 0;
  fdv.setUint32(20, stage1End, true);
  fdv.setUint32(24, stage2End, true);
  fdv.setUint32(28, stage3End, true);

  file.set(wb, HEADER_SIZE);
  file.set(chunk1, HEADER_SIZE + wb.length);
  file.set(chunk2, stage1End);
  file.set(chunk3, stage2End);
  file.set(alphaPayload, stage3End);

  // Reference CPU RGBA for stages 1, 2, 3
  const Q1 = new Int32Array(qTotal);
  Q1.set(Q.subarray(qOffsets[4]), qOffsets[4]);
  const Q2 = new Int32Array(qTotal);
  Q2.set(Q.subarray(qOffsets[3]), qOffsets[3]);

  const refStage1 = synthesizeCPU(header, synth, Q1, { previewOnly: hasPreviewHead });
  const refStage2 = synthesizeCPU(header, synth, Q2);
  const refStage3 = synthesizeCPU(header, synth, Q, { alphaPlane: expectedAlpha });

  return { file, header, geom, Q, synth, refStage1, refStage2, refStage3, expectedAlpha };
}
