// Normative KNP3 v1 binary header, WeightBlock, and progressive stage chunk parser.
import { getEntropyTables, WLBN } from "./tables.js";

export const HEADER_SIZE = 32, MODE_NEURAL = 0, MODE_FLAT = 1, MODE_NEURAL_ALPHA = 2;
export const FLAG_PREVIEW_HEAD = 1, FLAG_DITHER = 2, FLAG_FULL_CROSS_GATE = 16, FLAG_HALF_OWN_ONLY = 32;
export const TILE_H = 128;

const fail = (m) => { throw new Error("KNP3: " + m); };
const toU8 = (b) => b instanceof Uint8Array ? b : ArrayBuffer.isView(b) ? new Uint8Array(b.buffer, b.byteOffset, b.byteLength) : new Uint8Array(b);
const dvOf = (u) => new DataView(u.buffer, u.byteOffset, u.byteLength);

export function computeGeometry(width, height, scales) {
  const dims = [[width, height]];
  for (let s = 1; s < scales; s++) dims.push([(dims[s - 1][0] + 1) >> 1, (dims[s - 1][1] + 1) >> 1]);
  const P = scales + 2, scaleOf = new Uint8Array(P), norm = new Float32Array(scales), qOffsets = new Uint32Array(P);
  for (let p = 0; p < P; p++) scaleOf[p] = p < 4 ? 1 : p - 2;
  for (let s = 0; s < scales; s++) norm[s] = 2 ** -Math.min(s, 4);
  let qTotal = 0;
  for (let p = 0; p < P; p++) { qOffsets[p] = qTotal; const [w, h] = dims[scaleOf[p]]; qTotal += w * h; }
  return { dims, P, scaleOf, norm, qOffsets, qTotal };
}

export const tileWidthForPlane = (tw, p, sc) => (p === 3 ? tw : Math.min(tw, sc === 2 ? 256 : sc === 3 ? 128 : 64));
export const tileGrid = (w, h, tw) => {
  const nc = Math.ceil((w + 3 * (TILE_H - 1)) / tw), nr = Math.ceil(h / TILE_H);
  return { tw, th: TILE_H, nc, nr, tiles: nc * nr };
};
export function statesPerTile(M, tiles) {
  const cap = Math.min(Math.floor(M / tiles), TILE_H);
  if (cap < 1) fail("too few states");
  return 1 << (31 - Math.clz32(cap));
}

export function parseHeader(input) {
  const u = toU8(input);
  if (u.byteLength < HEADER_SIZE) fail("truncated header");
  if (u[0] !== 0x4b || u[1] !== 0x4e || u[2] !== 0x50 || u[3] !== 0x33) fail("bad magic");
  const dv = dvOf(u), version = u[4], mode = u[5], flags = u[6], scales = u[7];
  const width = dv.getUint16(8, true), height = dv.getUint16(10, true);
  const qCh = u[12], hCh = u[13], fCh = u[14], armH = u[15];
  const armH0 = (armH & 15) * 4, armH1 = (armH >> 4) * 4;
  const tileW = dv.getUint16(16, true), primaries = u[18], reserved = u[19];
  const stage1End = dv.getUint32(20, true), stage2End = dv.getUint32(24, true), stage3End = dv.getUint32(28, true);

  if (version !== 1) fail("bad version");
  if (mode > 2 || primaries > 1) fail("bad mode");
  if (flags & 0xcc) fail("bad flags");
  if (reserved) fail("bad reserved");
  if (width < 1 || width > 16384 || height < 1 || height > 16384) fail("bad dims");
  if (mode === MODE_FLAT) {
    if (scales !== 0 || stage1End < HEADER_SIZE || stage1End !== stage3End) fail("bad scales");
  } else if (
    scales < 3 || scales > 8 || (qCh & 3) || !hCh || (hCh & 3) || !fCh || (fCh & 3) ||
    !armH0 || !armH1 || tileW < 1 || stage1End < HEADER_SIZE || stage2End < stage1End || stage3End < stage2End
  ) fail("bad neural header");

  return {
    version, mode, flags, scales, width, height, qCh, hCh, fCh, armH0, armH1, tileW, primaries,
    stage1End, stage2End, stage3End,
    hasPreviewHead: (flags & FLAG_PREVIEW_HEAD) !== 0,
    dither: (flags & FLAG_DITHER) !== 0,
    fullCrossGate: (flags & FLAG_FULL_CROSS_GATE) !== 0,
    halfOwnOnly: (flags & FLAG_HALF_OWN_ONLY) !== 0,
    P: mode === MODE_FLAT ? 0 : scales + 2,
  };
}

function tensorManifest(h) {
  const n2 = h.scales - 2, i1 = (h.halfOwnOnly ? 4 : 4 + n2) + (h.qCh > 0 ? 8 : 0);
  const { qCh: q, hCh: hc, fCh: fc, armH0: a0, armH1: a1, P } = h;
  const L = [["up", n2 * 8, 0]];
  if (q) L.push(["a2", q * n2, 0], ["a2b", q, 0], ["g2", q * n2, 0], ["g2b", q, 0], ["d2", q * 25, 0], ["d2b", q, 0], ["v2", 8 * q, 0], ["v2b", 8, 0]);
  L.push(["a1", hc * i1, 0], ["a1b", hc, 0], ["g1", hc * i1, 0], ["g1b", hc, 0], ["d1", hc * 25, 0], ["d1b", hc, 0], ["v1", 8 * hc, 0], ["v1b", 8, 0], ["atom", 144, 0], ["a0", fc * 12, 0], ["a0b", fc, 0]);
  if (h.fullCrossGate) L.push(["g0", fc * 8, 0], ["g0b", fc, 0]);
  L.push(["d0", fc * 9, 0], ["d0b", fc, 0], ["w2", 8 * fc, 0], ["w2b", 8, 0], ["w3", 24, 0], ["ws", 36, 0], ["dy", 36, 0], ["dya", 32, 0], ["dyab", 4, 0]);
  if (h.hasPreviewHead) L.push(["r4", 3 * (n2 + (q ? 8 : 0)), 0]);
  // kind: 0 = float, 7 = Q7 int, 8 = Q8 int
  L.push(
    ["arm_c_w1", 22 * a0, 7], ["arm_c_b1", a0, 8], ["arm_c_sm", 22, 8], ["arm_c_sl", 22, 8],
    ["arm_h0_w2", a0 * a0, 7], ["arm_h0_b2", a0, 8], ["arm_h0_wm", a0, 8], ["arm_h0_wl", a0, 8],
    ["arm_m_w1", 10 * a1, 7], ["arm_m_b1", a1, 8], ["arm_m_sm", 10, 8], ["arm_m_sl", 10, 8],
    ["arm_h1_w2", a1 * a1, 7], ["arm_h1_b2", a1, 8], ["arm_h1_wm", a1, 8], ["arm_h1_wl", a1, 8],
    ["ifce_w", (3 * P * (P - 1)) / 2, 7], ["ifce_b", 3 * P, 7],
  );
  return L;
}

export function parseWeightBlock(input, h) {
  const u = toU8(input), dv = dvOf(u);
  let off = HEADER_SIZE;
  const need = (n) => { if (off + n > u.byteLength) fail("truncated weights"); };

  need(28 + 3 * h.P + (h.hasPreviewHead ? 12 : 0));
  const rf3 = () => { const a = new Float32Array(3); for (let i = 0; i < 3; i++, off += 4) a[i] = dv.getFloat32(off, true); return a; };
  const b3 = rf3();
  const armBo0 = new Int32Array([dv.getInt32(off, true), dv.getInt32(off + 4, true)]); off += 8;
  const armBo1 = new Int32Array([dv.getInt32(off, true), dv.getInt32(off + 4, true)]); off += 8;
  const planeParams = Array.from({ length: h.P }, () => {
    const p = { gain: u[off], bias: dv.getInt8(off + 1), floor: u[off + 2] }; off += 3; return p;
  });
  const r4b = h.hasPreviewHead ? rf3() : null;

  const man = tensorManifest(h);
  need(man.length * 2 + 8);
  const desc = Array.from({ length: man.length }, () => [u[off++], u[off++]]);
  let st = dv.getUint32(off, true); off += 4;
  const numWords = dv.getUint32(off, true); off += 4;
  need(numWords * 2);
  const words = new Uint16Array(numWords);
  for (let i = 0; i < numWords; i++, off += 2) words[i] = dv.getUint16(off, true);

  const { WFN, QR, GF, GC } = getEntropyTables();
  let pos = 0;
  const renorm = () => { if (st < 65536 && pos < numWords) st = ((st << 16) | words[pos++]) >>> 0; };
  const decSym = (lb) => {
    const fn = WFN[lb], f0 = 4096 - 2 * fn;
    let c = st & 4095;
    if (c < f0) { st = (f0 * (st >>> 12) + c) >>> 0; renorm(); return 0; }
    const neg = c < f0 + fn;
    st = (fn * (st >>> 12) + c - (neg ? f0 : f0 + fn)) >>> 0; renorm();
    const qr = QR[lb], co = qr * 16, fo = qr * 15;
    let mag = 0;
    for (;;) {
      c = st & 4095;
      let k = 0;
      while (k < 14 && GC[co + k + 1] <= c) k++;
      st = (GF[fo + k] * (st >>> 12) + c - GC[co + k]) >>> 0; renorm();
      if (k < 14) { mag += k + 1; break; }
      mag += 14;
    }
    return neg ? -mag : mag;
  };

  const T = {};
  for (let i = 0; i < man.length; i++) {
    const [name, len, kind] = man[i], [qi, lbi] = desc[i];
    if (qi > 30 || (lbi !== 255 && lbi >= WLBN)) fail("bad tensor desc");
    if (!kind) {
      const a = new Float32Array(len);
      if (lbi !== 255) {
        const step = 2 ** -(qi >> 1) * (qi & 1 ? Math.SQRT1_2 : 1);
        for (let j = 0; j < len; j++) a[j] = decSym(lbi) * step;
      }
      T[name] = a;
    } else {
      if (lbi !== 255 && ((qi & 1) || qi > kind * 2)) fail("bad arm q_idx");
      const a = new Int16Array(len);
      if (lbi !== 255) {
        const sh = kind - (qi >> 1);
        for (let j = 0; j < len; j++) {
          const v = decSym(lbi) << sh;
          if (v < -2047 || v > 2047) fail("arm weight range");
          a[j] = v;
        }
      }
      T[name] = a;
    }
  }
  if (st !== 0 || pos !== numWords) fail("weight rANS mismatch");

  T.b3 = b3; T.r4b = r4b;
  const pick = (p1, p2, bo) => ({
    w1: T[p1 + "_w1"], b1: T[p1 + "_b1"], sm: T[p1 + "_sm"], sl: T[p1 + "_sl"],
    w2: T[p2 + "_w2"], b2: T[p2 + "_b2"], wm: T[p2 + "_wm"], wl: T[p2 + "_wl"], bo,
  });
  return {
    synth: T,
    arm: { causal: pick("arm_c", "arm_h0", armBo0), detail: pick("arm_m", "arm_h1", armBo1) },
    ifce: { w: T.ifce_w, b: T.ifce_b },
    planeParams,
    stage1Start: off,
  };
}

export function parseStageChunk(input, offset, end = input.byteLength) {
  const u = toU8(input), lim = Math.min(end, u.byteLength), dv = dvOf(u);
  if (offset + 6 > lim) fail("truncated stage");
  let off = offset;
  const numStates = dv.getUint16(off, true); off += 2;
  const skipMask = dv.getUint16(off, true); off += 2;
  const meanLen = dv.getUint16(off, true); off += 2;
  if (numStates < 1 || off + numStates * 4 > lim) fail("bad stage states");

  const states = new Uint32Array(numStates);
  for (let m = 0; m < numStates; m++, off += 4) states[m] = dv.getUint32(off, true);

  const lengths = new Uint32Array(numStates), offsets = new Uint32Array(numStates);
  const ends = new Uint32Array(numStates), stBuffer = new Uint32Array(numStates * 4);
  let totalWords = 0;
  for (let m = 0; m < numStates; m++) {
    if (off >= lim) fail("truncated deltas");
    const d = dv.getInt8(off++);
    let len = d !== -128 ? meanLen + d : (off + 2 > lim ? fail("truncated len") : (off += 2, dv.getUint16(off - 2, true)));
    if (len < 0) fail("negative len");
    lengths[m] = len; offsets[m] = totalWords; totalWords += len; ends[m] = totalWords;
    stBuffer[m * 4] = states[m]; stBuffer[m * 4 + 1] = offsets[m]; stBuffer[m * 4 + 2] = ends[m];
  }
  if (off + totalWords * 2 > lim) fail("truncated words");
  const words = new Uint16Array(totalWords);
  for (let i = 0; i < totalWords; i++, off += 2) words[i] = dv.getUint16(off, true);
  return { numStates, skipMask, meanLen, states, lengths, offsets, ends, words, stBuffer, bytesRead: off - offset };
}
