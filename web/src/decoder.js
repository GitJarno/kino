// Full-GPU WebGPU + Scale-First Progressive + Automatic WASM Fallback SDK for .kino (KNP3 v1).
import { getGpuTables } from "./tables.js";
import {
  HEADER_SIZE, MODE_NEURAL, MODE_FLAT, MODE_NEURAL_ALPHA, TILE_H,
  computeGeometry, tileWidthForPlane, tileGrid, statesPerTile,
  parseHeader, parseWeightBlock, parseStageChunk,
} from "./parser.js";
import { decodeFlatPayload, decodeAlphaPayload } from "./flat.js";
import { packArmWeights, makeEntropyUniform, extWGSL, waveWGSL, coarseWGSL, detailWGSL, ransWGSL } from "./wgsl-entropy.js";
import {
  synthesisFormat, stageSpec, packStageWeights, stageWGSL, packCoarseWGSL, packOwnWGSL,
  upHWGSL, upVWGSL, packPreviewWeights, previewQWGSL, previewUpWGSL,
  alphaCompositeWGSL, blitCanvasWGSL,
} from "./wgsl-synth.js";

const BU = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage : {};
const TU = typeof GPUTextureUsage !== "undefined" ? GPUTextureUsage : {};
const ce = (n, d) => Math.ceil(n / d);
const alignUp = (n, a) => ce(n, a) * a;
const ifceOff = (P, p, q) => (p * (P - 1) - ((p * (p - 1)) >> 1) + (q - p - 1)) * 3;
const strips = (tot, step, fn) => { const s = step > 0 ? Math.max(1, step) : tot; for (let oy = 0; oy < tot; oy += s) fn(oy, Math.min(s, tot - oy)); };
const toU8 = (d) => d instanceof Uint8Array ? d : new Uint8Array(d.buffer, d.byteOffset, d.byteLength);
const mkB = (dev, size, usage) => dev.createBuffer({ size: Math.max(alignUp(size, 16), 32), usage });

function packU(bytes, uVals, fVals = []) {
  const b = new ArrayBuffer(bytes), u = new Uint32Array(b), f = new Float32Array(b);
  for (const [k, v] of uVals) u[k] = v;
  for (const [k, v] of fVals) f[k] = v;
  return new Uint8Array(b);
}

class Arena {
  constructor(align) { this.a = align || 256; this.c = []; this.o = 0; }
  push(d) {
    const u8 = toU8(d), off = this.o, size = alignUp(u8.byteLength, 16);
    this.c.push([off, u8]); this.o = alignUp(off + size, this.a);
    return { offset: off, size };
  }
  upload(dev) {
    const raw = new Uint8Array(Math.max(this.o, this.a));
    for (const [off, u8] of this.c) raw.set(u8, off);
    const buf = dev.createBuffer({ size: raw.byteLength, usage: BU.UNIFORM | BU.COPY_DST });
    dev.queue.writeBuffer(buf, 0, raw);
    return buf;
  }
}

const addOp = (ops, pipe, wg, binds) => ops.push({
  pipe, wg,
  entries: (uni) => binds.map(([binding, r]) => ({
    binding,
    resource: r?.offset !== undefined ? { buffer: uni, ...r } : typeof r?.mapAsync === "function" ? { buffer: r } : r,
  })),
});

function uploadStorage(dev, data, extra = 0, pad = 0) {
  const u8 = toU8(data), buf = mkB(dev, u8.byteLength + pad, BU.STORAGE | BU.COPY_DST | extra);
  if (u8.byteLength) {
    const src = u8.byteLength & 3 ? (() => { const a = new Uint8Array(alignUp(u8.byteLength, 4)); a.set(u8); return a; })() : u8;
    dev.queue.writeBuffer(buf, 0, src);
  }
  return buf;
}

async function loadWasm(src) {
  if (!src) return null;
  if (src instanceof Uint8Array || src instanceof ArrayBuffer) return (await WebAssembly.instantiate(src, {})).instance.exports;
  const r = await fetch(src);
  if (!r.ok) throw new Error(`WASM ${r.status}`);
  if (typeof WebAssembly.instantiateStreaming === "function") {
    try { return (await WebAssembly.instantiateStreaming(r.clone(), {})).instance.exports; } catch {}
  }
  return (await WebAssembly.instantiate(await r.arrayBuffer(), {})).instance.exports;
}

// Full-resolution synthesis keeps 32x32 vec4 activations and one f32 luma tile.
const F32_WORKGROUP_BYTES = 32 * 32 * (16 + 4);

function checkGPU(gpu, precision) {
  if (!gpu.features.has("shader-f16")) throw new Error("shader-f16 required");
  if (precision === "f32") {
    if (!gpu.features.has("float32-filterable")) throw new Error("float32-filterable required for f32 synthesis");
    if (!(gpu.limits.maxComputeWorkgroupStorageSize >= F32_WORKGROUP_BYTES)) {
      throw new Error("f32 synthesis requires 20 KiB of compute workgroup storage");
    }
  }
}

export class KinoDecoder {
  // A decoder caches pipelines for exactly one synthesis precision.
  #format;

  get precision() { return this.#format.scalar; }

  constructor({ device = null, ownsDevice = false, hasTimestamps = false, wasm = null, stripHeight = 0, precision = "f16" }) {
    this.#format = synthesisFormat(precision);
    if (device) checkGPU(device, precision);
    Object.assign(this, { device, ownsDevice, hasTimestamps, wasm, stripHeight });
    this.backend = device ? "webgpu" : wasm ? "wasm" : "js-flat-only";
    this._p = new Map(); this._rp = new Map(); this._tb = null; this._sm = null;
    if (device) {
      this._tb = uploadStorage(device, getGpuTables());
      this._sm = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" });
    }
  }

  /**
   * precision selects WebGPU synthesis. "f16" (default) minimizes memory.
   * "f32" doubles synthesis weights and intermediate storage for sensitive
   * streams. It requires float32-filterable and 20 KiB of workgroup storage
   * in addition to shader-f16 for entropy. Unsupported adapters fall back to
   * the supplied wasmUrl or flat-only JS. Incompatible supplied devices throw.
   */
  static async create({ wasmUrl = null, preferWebGPU = true, device = null, stripHeight = 0, precision = "f16" } = {}) {
    synthesisFormat(precision); // Reject invalid requests before trying a fallback.
    if (device) {
      return new KinoDecoder({ device, hasTimestamps: device.features.has("timestamp-query"), stripHeight, precision });
    }
    if (preferWebGPU && typeof navigator !== "undefined" && navigator.gpu) {
      try {
        const ad = await navigator.gpu.requestAdapter();
        if (ad) {
          checkGPU(ad, precision);
          const ts = ad.features.has("timestamp-query"), cap = (v) => Math.min(v, 256 << 20);
          const requiredFeatures = ts ? ["shader-f16", "timestamp-query"] : ["shader-f16"];
          const requiredLimits = { maxBufferSize: cap(ad.limits.maxBufferSize), maxStorageBufferBindingSize: cap(ad.limits.maxStorageBufferBindingSize) };
          if (precision === "f32") {
            requiredFeatures.push("float32-filterable");
            requiredLimits.maxComputeWorkgroupStorageSize = F32_WORKGROUP_BYTES;
          }
          const dev = await ad.requestDevice({ requiredFeatures, requiredLimits });
          return new KinoDecoder({ device: dev, ownsDevice: true, hasTimestamps: ts, stripHeight, precision });
        }
      } catch {}
    }
    return new KinoDecoder({ wasm: await loadWasm(wasmUrl), stripHeight, precision });
  }

  _pipe(k, fn) {
    let p = this._p.get(k);
    if (!p) { p = this.device.createComputePipeline({ layout: "auto", compute: { module: this.device.createShaderModule({ code: fn() }), entryPoint: "main" } }); this._p.set(k, p); }
    return p;
  }

  _blitPipe(fmt) {
    let p = this._rp.get(fmt);
    if (!p) {
      const m = this.device.createShaderModule({ code: blitCanvasWGSL() });
      p = this.device.createRenderPipeline({ layout: "auto", vertex: { module: m, entryPoint: "vs" }, fragment: { module: m, entryPoint: "fs", targets: [{ format: fmt }] }, primitive: { topology: "triangle-list" } });
      this._rp.set(fmt, p);
    }
    return p;
  }

  _decodeWasm(bytes, h, stage = 3) {
    if (!this.wasm) throw new Error("No WebGPU or wasmUrl");
    const { memory, kino_alloc, kino_free, kino_decode_rgba, kino_decode_stage } = this.wasm, u8 = toU8(bytes);
    const iP = kino_alloc(u8.byteLength), oLen = h.width * h.height * 4, oP = kino_alloc(oLen);
    new Uint8Array(memory.buffer, iP, u8.byteLength).set(u8);
    try {
      const fn = stage < 3 && kino_decode_stage ? kino_decode_stage : kino_decode_rgba;
      const rc = fn === kino_decode_stage ? fn(iP, u8.byteLength, stage, oP, oLen) : fn.length >= 4 ? fn(iP, u8.byteLength, oP, oLen) : fn(iP, u8.byteLength, oP);
      if (rc < 0) throw new Error(`WASM ${rc}`);
      const rgba = new Uint8ClampedArray(oLen); rgba.set(new Uint8Array(memory.buffer, oP, oLen)); return rgba;
    } finally { if (kino_free) { kino_free(iP, u8.byteLength); kino_free(oP, oLen); } }
  }

  _planCausal(ops, A, h, G, W, ch, planes, QB, EB, armW, armP, sH) {
    const { dims, P, scaleOf, qOffsets } = G;
    const bs = uploadStorage(this.device, ch.words, 0, 16), st = uploadStorage(this.device, ch.stBuffer);
    const extP = this._pipe("ext", extWGSL);
    planes.forEach((p, k) => {
      if (ch.skipMask & (1 << k)) return;
      const sc = scaleOf[p], [w, hi] = dims[sc], pw = (w + 1) >> 1, ph = (hi + 1) >> 1;
      const tw = tileWidthForPlane(h.tileW, p, sc), grid = tileGrid(w, hi, tw), S = statesPerTile(ch.numStates, grid.tiles), nc = P - 1 - p;
      const F = new Float32Array(48), D = new Uint32Array(48);
      for (let c = 0; c < 3; c++) F[c] = W.ifce.b[3 * p + c] << 6;
      for (let j = 1; j <= nc; j++) {
        const q = p + j, sq = scaleOf[q], o = ifceOff(P, p, q);
        F.set([W.ifce.w[o], W.ifce.w[o + 1], W.ifce.w[o + 2], 1 << (6 - Math.min(sq, 4))], j * 4);
        D.set([qOffsets[q], dims[sq][0], dims[sq][1], sq - sc - 1], j * 4);
      }
      addOp(ops, extP, [ce(pw, 16), ce(ph, 8), 1], [[0, A.push(makeEntropyUniform({ w: pw, h: ph, n: nc }))], [1, A.push(F)], [2, A.push(D)], [3, QB], [4, EB]]);
      const waveP = this._pipe(`w:${tw}:${h.armH0}`, () => waveWGSL(armP.L, armP.mats, tw)), pp = W.planeParams[p], s6 = 1 << (6 - Math.min(sc, 4));
      strips(grid.nr, sH ? ce(sH, TILE_H) : 0, (oy, dy) => addOp(ops, waveP, [grid.nc, dy, 1], [
        [0, A.push(makeEntropyUniform({ w, h: hi, off: qOffsets[p], ksh: 17 - Math.min(sc, 4), gain: pp.gain, bias: pp.bias, fl: pp.floor, nc: grid.nc, S, oy, bo: W.arm.causal.bo, c: [s6, 4096 / s6, 0, 0] }))],
        [1, armW], [2, this._tb], [3, EB], [4, bs], [5, st], [6, QB],
      ]));
    });
    return [bs, st];
  }

  _planDetail(ops, A, h, G, W, ch, QB, EB, PB, armW, armP, sH) {
    if ((ch.skipMask & 7) === 7) return [];
    const { dims, P, scaleOf, qOffsets } = G, [w1, h1] = dims[1], [w2, h2] = dims[2], nC = h.scales - 2;
    const bs = uploadStorage(this.device, ch.words, 0, 16), st = uploadStorage(this.device, ch.stBuffer);
    const F = new Float32Array(144), D = new Uint32Array(48);
    for (let p = 0; p < 3; p++) {
      for (let c = 0; c < 3; c++) F[p * 48 + c] = W.ifce.b[3 * p + c] << 6;
      for (let k = 1; k <= nC; k++) {
        const q = k + 3, sq = scaleOf[q], o = ifceOff(P, p, q);
        F.set([W.ifce.w[o], W.ifce.w[o + 1], W.ifce.w[o + 2], 1 << (6 - Math.min(sq, 4))], p * 48 + k * 4);
        if (!p) D.set([qOffsets[q], dims[sq][0], dims[sq][1], sq - 2], k * 4);
      }
    }
    addOp(ops, this._pipe("coarse", coarseWGSL), [ce(w2, 16), ce(h2, 8), 1], [[0, A.push(makeEntropyUniform({ w: w2, h: h2, n: nC }))], [1, A.push(F)], [2, A.push(D)], [3, QB], [4, EB]]);
    const detP = this._pipe(`d:${h.armH1}`, () => detailWGSL(armP.L, armP.mats)), ransP = this._pipe("rans", () => ransWGSL(4));
    [2, 1, 0].forEach((p, idx) => {
      if (ch.skipMask & (1 << idx)) return;
      const pp = W.planeParams[p], fd = new Float32Array(16);
      const cp = (sl, q) => { const o = ifceOff(P, p, q); fd.set([W.ifce.w[o], W.ifce.w[o + 1], W.ifce.w[o + 2]], sl * 4); };
      cp(0, 3); if (p < 2) cp(1, p + 1); if (!p) cp(2, 2);
      const fdS = A.push(fd), aOff = [qOffsets[3], p < 2 ? qOffsets[p + 1] : 0xffffffff, !p ? qOffsets[2] : 0xffffffff, 0];
      strips(ce(h1, 16), sH ? ce(sH, 32) : 0, (oy, dy) => addOp(ops, detP, [ce(w1, 16), dy, 1], [
        [0, A.push(makeEntropyUniform({ w: w1, h: h1, ksh: 16, gain: pp.gain, bias: pp.bias, fl: pp.floor, nc: w2, oy, bo: W.arm.detail.bo, a: aOff, b: [p * w2 * h2, 0, 0, 0] }))],
        [1, armW], [2, fdS], [3, QB], [4, EB], [5, PB],
      ]));
      addOp(ops, ransP, [ce(ch.numStates, 64), 1, 1], [[0, A.push(makeEntropyUniform({ off: qOffsets[p], fl: pp.floor, n: w1 * h1, M: ch.numStates }))], [1, this._tb], [2, PB], [3, bs], [4, st], [5, QB]]);
    });
    return [bs, st];
  }

  _planSynth(ops, A, h, G, W, QB, OB, { previewOnly = false, stripH: sH = 0 } = {}) {
    const dev = this.device, { dims, P, norm, qOffsets } = G, S = h.scales, nv2 = ce(S - 2, 4);
    const [Wt, Ht] = dims[0], [w1, h1] = dims[1], [w2, h2] = dims[2], temps = [], texs = [];
    const { scalar: precision, texture, stride } = this.#format;
    const sB = (n) => { const b = mkB(dev, n * stride, BU.STORAGE); temps.push(b); return b; };
    const mkT = (w, hi) => { const t = dev.createTexture({ size: [w, hi, 1], format: texture, usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING }); texs.push(t); return t.createView(); };
    const kPairs = (k) => Array.from({ length: 8 }, (_, i) => [4 + i, k[i]]);
    const upU = (wi, wo, hi, oy, k) => A.push(packU(48, [[0, wi], [1, wo], [2, hi], [3, oy]], kPairs(k)));
    const upVU = (w, hi, ho, nm, k, zo, oy) => A.push(packU(64, [[0, w], [1, hi], [2, ho], [12, zo], [13, oy]], [[3, nm], ...kPairs(k)]));
    const stU = (w, hi, oy, dit) => A.push(packU(32, [[0, w], [1, hi], [4, w1], [5, h1], [6, oy], [7, dit ? 1 : 0]], [[2, 1 / w], [3, 1 / hi]]));

    let lin2 = null;
    if (h.qCh > 0 || !h.halfOwnOnly || previewOnly) {
      const [wc, hc] = dims[S - 1], initB = sB(wc * hc);
      let cur = [initB], curCh = 1;
      addOp(ops, this._pipe("pC", () => packCoarseWGSL(precision)), [ce(wc, 16), ce(hc, 16), 1], [[0, A.push(packU(32, [[0, wc], [1, hc], [2, qOffsets[P - 1]]], [[3, norm[S - 1]]]))], [1, QB], [2, initB]]);
      for (let s = S - 1; s >= 3; s--) {
        const [wi, hi] = dims[s], [wo, ho] = dims[s - 1], nv = cur.length, no = ce(curCh + 1, 4), k = W.synth.up.subarray((s - 2) * 8, (s - 1) * 8);
        const tmp = Array.from({ length: nv }, () => sB(wo * hi)), dst = Array.from({ length: no }, () => sB(wo * ho));
        addOp(ops, this._pipe(`uH:${nv}`, () => upHWGSL(nv, precision)), [ce(wo, 16), ce(hi, 16), 1], [[0, upU(wi, wo, hi, 0, k)], ...cur.map((b, i) => [1 + i, b]), ...tmp.map((b, i) => [3 + i, b])]);
        addOp(ops, this._pipe(`uV:${nv}:${no}:1`, () => upVWGSL(nv, no, 1, precision)), [ce(wo, 16), ce(ho, 16), 1], [[0, upVU(wo, hi, ho, norm[s - 1], k, qOffsets[s + 1], 0)], [6, QB], ...tmp.map((b, i) => [1 + i, b]), ...dst.map((b, i) => [3 + i, b])]);
        cur = dst; curCh++;
      }
      lin2 = cur;
    }

    let fqV = null;
    if (h.qCh > 0) {
      const sp = stageSpec("q", h), pipe = this._pipe(`sq:${sp.nl}:${sp.c}`, () => stageWGSL(sp, precision)), wS = A.push(packStageWeights(sp, W.synth, h, precision));
      fqV = [mkT(w2, h2), mkT(w2, h2)];
      strips(ce(h2, 28), sH ? ce(sH, 112) : 0, (oy, dy) => addOp(ops, pipe, [ce(w2, 28), dy, 1], [[0, stU(w2, h2, oy, 0)], [1, wS], ...lin2.map((b, i) => [2 + i, b]), [9, fqV[0]], [10, fqV[1]]]));
    }

    if (previewOnly && h.hasPreviewHead) {
      const nfP = h.qCh > 0 ? 2 : 0, pvV = mkT(w2, h2);
      addOp(ops, this._pipe(`pvQ:${nv2}:${nfP}`, () => previewQWGSL(nv2, nfP, precision)), [ce(w2, 16), ce(h2, 16), 1], [
        [0, A.push(new Uint32Array([w2, h2, 0, 0]))], [1, A.push(packPreviewWeights(W.synth, h))],
        ...lin2.map((b, i) => [2 + i, b]), ...(fqV ? [[4, fqV[0]], [5, fqV[1]]] : []), [6, pvV],
      ]);
      const pvUp = this._pipe("pvUp", previewUpWGSL);
      strips(ce(Ht, 16), sH ? ce(sH, 16) : 0, (oy, dy) => addOp(ops, pvUp, [ce(Wt, 16), dy, 1], [[0, A.push(packU(32, [[0, Wt], [1, Ht], [4, oy], [5, h.dither ? 1 : 0]], [[2, 1 / Wt], [3, 1 / Ht]]))], [1, pvV], [2, this._sm], [3, OB]]));
      return { temps, texs };
    }

    let lin1;
    if (h.halfOwnOnly) {
      const o1 = sB(w1 * h1), pO = this._pipe("pO", () => packOwnWGSL(precision)); lin1 = [o1];
      strips(ce(h1, 16), sH ? ce(sH, 32) : 0, (oy, dy) => addOp(ops, pO, [ce(w1, 16), dy, 1], [[0, A.push(packU(32, [[0, w1], [1, h1], [4, oy]], [[3, norm[1]]]))], [1, QB], [2, o1]]));
    } else {
      const k0 = W.synth.up.subarray(0, 8), tmp = Array.from({ length: nv2 }, () => sB(w1 * h2)), no1 = 1 + nv2;
      lin1 = Array.from({ length: no1 }, () => sB(w1 * h1));
      addOp(ops, this._pipe(`uH:${nv2}`, () => upHWGSL(nv2, precision)), [ce(w1, 16), ce(h2, 16), 1], [[0, upU(w2, w1, h2, 0, k0)], ...lin2.map((b, i) => [1 + i, b]), ...tmp.map((b, i) => [3 + i, b])]);
      const uVP = this._pipe(`uV:${nv2}:${no1}:4`, () => upVWGSL(nv2, no1, 4, precision));
      strips(ce(h1, 16), sH ? ce(sH, 32) : 0, (oy, dy) => addOp(ops, uVP, [ce(w1, 16), dy, 1], [[0, upVU(w1, h2, h1, norm[1], k0, 0, oy)], [6, QB], ...tmp.map((b, i) => [1 + i, b]), ...lin1.map((b, i) => [3 + i, b])]));
    }

    const spH = stageSpec("h", h), hP = this._pipe(`sh:${spH.nl}:${spH.nf}:${spH.c}`, () => stageWGSL(spH, precision)), wH = A.push(packStageWeights(spH, W.synth, h, precision));
    const fhV = [mkT(w1, h1), mkT(w1, h1), mkT(w1, h1)];
    strips(ce(h1, 28), sH ? ce(sH, 56) : 0, (oy, dy) => addOp(ops, hP, [ce(w1, 28), dy, 1], [
      [0, stU(w1, h1, oy, 0)], [1, wH], ...lin1.map((b, i) => [2 + i, b]),
      ...(fqV ? [[5, fqV[0]], [6, fqV[1]], [8, this._sm]] : []), [9, fhV[0]], [10, fhV[1]], [11, fhV[2]],
    ]));

    const spF = stageSpec("f", h), fP = this._pipe(`sf:${spF.c}:${spF.glu ? 1 : 0}`, () => stageWGSL(spF, precision)), wF = A.push(packStageWeights(spF, W.synth, h, precision));
    strips(ce(Ht, 28), sH ? ce(sH, 28) : 0, (oy, dy) => addOp(ops, fP, [ce(Wt, 28), dy, 1], [[0, stU(Wt, Ht, oy, h.dither)], [1, wF], [2, lin1[0]], [5, fhV[0]], [6, fhV[1]], [7, fhV[2]], [8, this._sm], [9, OB]]));
    return { temps, texs };
  }

  _planAlpha(ops, A, h, alpha, OB) {
    const aB = uploadStorage(this.device, alpha, 0, 4);
    addOp(ops, this._pipe("alpha", alphaCompositeWGSL), [ce(h.width, 16), ce(h.height, 16), 1], [[0, A.push(new Uint32Array([h.width, h.height, 0, 0]))], [1, aB], [2, OB]]);
    return aB;
  }

  async _submit(ops, A, { readBuf = null, readSize = 0, canvas = null, OB = null } = {}) {
    const dev = this.device, uniBuf = A.upload(dev), enc = dev.createCommandEncoder();
    let qs = null, qr = null, qm = null, uBlit = null;
    if (this.hasTimestamps && ops.length) {
      const nq = ops.length * 2;
      qs = dev.createQuerySet({ type: "timestamp", count: nq });
      qr = dev.createBuffer({ size: nq * 8, usage: BU.QUERY_RESOLVE | BU.COPY_SRC });
      qm = dev.createBuffer({ size: nq * 8, usage: BU.COPY_DST | BU.MAP_READ });
    }
    ops.forEach((op, i) => {
      const tw = qs ? { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } : null;
      const pass = enc.beginComputePass(tw ? { timestampWrites: tw } : {});
      pass.setPipeline(op.pipe);
      pass.setBindGroup(0, dev.createBindGroup({ layout: op.pipe.getBindGroupLayout(0), entries: op.entries(uniBuf) }));
      pass.dispatchWorkgroups(...op.wg); pass.end();
    });
    if (qs) { enc.resolveQuerySet(qs, 0, ops.length * 2, qr, 0); enc.copyBufferToBuffer(qr, 0, qm, 0, ops.length * 2 * 8); }
    if (canvas && OB) {
      uBlit = dev.createBuffer({ size: 16, usage: BU.UNIFORM | BU.COPY_DST });
      dev.queue.writeBuffer(uBlit, 0, new Uint32Array([canvas.w, canvas.h, canvas.premul ? 1 : 0, 0]));
      const rp = this._blitPipe(canvas.format), rpass = enc.beginRenderPass({ colorAttachments: [{ view: canvas.view, loadOp: "clear", storeOp: "store" }] });
      rpass.setPipeline(rp);
      rpass.setBindGroup(0, dev.createBindGroup({ layout: rp.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uBlit } }, { binding: 1, resource: { buffer: OB } }] }));
      rpass.draw(3); rpass.end();
    }
    if (readBuf && OB && readSize) enc.copyBufferToBuffer(OB, 0, readBuf, 0, readSize);
    dev.queue.submit([enc.finish()]);

    let raw = null, gpuMs = null;
    if (readBuf && readSize) {
      await readBuf.mapAsync(GPUMapMode.READ);
      raw = new Uint8Array(readSize); raw.set(new Uint8Array(readBuf.getMappedRange(), 0, readSize)); readBuf.unmap();
    } else await dev.queue.onSubmittedWorkDone();
    if (qm) {
      await qm.mapAsync(GPUMapMode.READ);
      const t = new BigUint64Array(qm.getMappedRange());
      let totalNs = 0n;
      for (let i = 0; i < ops.length; i++) {
        const dt = t[2 * i + 1] - t[2 * i];
        if (dt > 0n && dt < 10_000_000_000n) totalNs += dt;
      }
      gpuMs = Number(totalNs) / 1e6;
      qm.unmap(); qm.destroy(); qr.destroy(); qs.destroy();
    }
    uniBuf.destroy(); if (uBlit) uBlit.destroy();
    return { raw, gpuMs };
  }

  _mkCoreBufs(G, outB, keepQ) {
    const dev = this.device, [w1, h1] = G.dims[1], [w2, h2] = G.dims[2];
    const QB = mkB(dev, Math.max(G.qTotal * 4, keepQ ? 0 : outB), BU.STORAGE | BU.COPY_SRC);
    const EB = mkB(dev, Math.max(3 * w2 * h2, 2) * 16, BU.STORAGE);
    const PB = mkB(dev, w1 * h1 * 4, BU.STORAGE);
    const OB = keepQ ? mkB(dev, outB, BU.STORAGE | BU.COPY_SRC) : QB;
    return { QB, EB, PB, OB };
  }

  async _runNeural(bytes, h, { readback = true, latentsOnly = false, canvas = null, stripHeight = this.stripHeight } = {}) {
    const dev = this.device, W = parseWeightBlock(bytes, h), G = computeGeometry(h.width, h.height, h.scales), outB = h.width * h.height * 4;
    const A = new Arena(dev.limits.minUniformBufferOffsetAlignment), ops = [], texs = [];
    const armC = packArmWeights(W.arm.causal, 22, h.armH0), armD = packArmWeights(W.arm.detail, 10, h.armH1);
    const armCW = A.push(armC.data), armDW = A.push(armD.data);
    const { QB, EB, PB } = this._mkCoreBufs(G, outB, latentsOnly);
    const temps = [QB, EB, PB], sH = latentsOnly ? 0 : stripHeight;
    const s1p = Array.from({ length: G.P - 4 }, (_, i) => G.P - 1 - i);
    temps.push(
      ...this._planCausal(ops, A, h, G, W, parseStageChunk(bytes, W.stage1Start, h.stage1End), s1p, QB, EB, armCW, armC, sH),
      ...this._planCausal(ops, A, h, G, W, parseStageChunk(bytes, h.stage1End, h.stage2End), [3], QB, EB, armCW, armC, sH),
      ...this._planDetail(ops, A, h, G, W, parseStageChunk(bytes, h.stage2End, h.stage3End), QB, EB, PB, armDW, armD, sH),
    );
    if (!latentsOnly) {
      const syn = this._planSynth(ops, A, h, G, W, QB, QB, { stripH: sH });
      temps.push(...syn.temps); texs.push(...syn.texs);
      if (h.mode === MODE_NEURAL_ALPHA) temps.push(this._planAlpha(ops, A, h, decodeAlphaPayload(bytes, h), QB));
    }
    const readSize = latentsOnly ? G.qTotal * 4 : readback ? outB : 0;
    const readBuf = readSize ? dev.createBuffer({ size: readSize, usage: BU.COPY_DST | BU.MAP_READ }) : null;
    if (readBuf) temps.push(readBuf);
    try { return { ...(await this._submit(ops, A, { readBuf, readSize, canvas, OB: QB })), geom: G }; }
    finally { for (const b of temps) b.destroy(); for (const t of texs) t.destroy(); }
  }

  async decode(bytes, options = {}) {
    const t0 = performance.now(), h = parseHeader(bytes), meta = { width: h.width, height: h.height, mode: h.mode, primaries: h.primaries };
    if (h.mode === MODE_FLAT) return { ...meta, rgba: decodeFlatPayload(bytes, h).rgba, gpuMs: 0, wallMs: performance.now() - t0 };
    if (!this.device) return { ...meta, rgba: this._decodeWasm(bytes, h, 3), gpuMs: null, wallMs: performance.now() - t0 };
    const { raw, gpuMs } = await this._runNeural(bytes, h, { readback: true, stripHeight: options.stripHeight ?? this.stripHeight });
    return { ...meta, rgba: new Uint8ClampedArray(raw.buffer), gpuMs, wallMs: performance.now() - t0 };
  }

  async decodeLatents(bytes) {
    if (!this.device) throw new Error("WebGPU required");
    const header = parseHeader(bytes);
    if (header.mode === MODE_FLAT) throw new Error("Mode 1 has no latents");
    const { raw, geom } = await this._runNeural(bytes, header, { latentsOnly: true });
    return { header, geom, q: new Int32Array(raw.buffer) };
  }

  async decodeToCanvas(bytes, canvas, options = {}) {
    const t0 = performance.now(), h = parseHeader(bytes), cs = h.primaries === 1 ? "display-p3" : "srgb";
    const meta = { width: h.width, height: h.height, mode: h.mode, primaries: h.primaries };
    canvas.width = h.width; canvas.height = h.height;
    if (h.mode === MODE_FLAT || !this.device) {
      const r = await this.decode(bytes, options);
      canvas.getContext("2d", { colorSpace: cs }).putImageData(new ImageData(r.rgba, h.width, h.height), 0, 0);
      return { ...meta, gpuMs: r.gpuMs, wallMs: performance.now() - t0 };
    }
    const ctx = canvas.getContext("webgpu"), fmt = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device: this.device, format: fmt, colorSpace: cs, alphaMode: h.mode === MODE_NEURAL_ALPHA ? "premultiplied" : "opaque" });
    const { gpuMs } = await this._runNeural(bytes, h, {
      readback: false,
      canvas: { format: fmt, view: ctx.getCurrentTexture().createView(), w: h.width, h: h.height, premul: h.mode === MODE_NEURAL_ALPHA },
      stripHeight: options.stripHeight ?? this.stripHeight,
    });
    return { ...meta, gpuMs, wallMs: performance.now() - t0 };
  }

  async decodeProgressive(stream, onStage, options = {}) {
    const t0 = performance.now(), reader = stream.getReader(), sH = options.stripHeight ?? this.stripHeight;
    let buf = new Uint8Array(4096), len = 0, h = null, W = null, G = null, emitted = 0, bufs = null, rB = null, armC = null, armD = null;

    const emit = async (st) => {
      const sl = buf.subarray(0, len);
      let rgba, gpuMs = null;
      if (this.device) {
        const A = new Arena(this.device.limits.minUniformBufferOffsetAlignment), ops = [], temps = [], texs = [], { QB, EB, PB, OB } = bufs;
        if (st === 1) temps.push(...this._planCausal(ops, A, h, G, W, parseStageChunk(sl, W.stage1Start, h.stage1End), Array.from({ length: G.P - 4 }, (_, i) => G.P - 1 - i), QB, EB, A.push(armC.data), armC, sH));
        else if (st === 2) temps.push(...this._planCausal(ops, A, h, G, W, parseStageChunk(sl, h.stage1End, h.stage2End), [3], QB, EB, A.push(armC.data), armC, sH));
        else temps.push(...this._planDetail(ops, A, h, G, W, parseStageChunk(sl, h.stage2End, h.stage3End), QB, EB, PB, A.push(armD.data), armD, sH));
        const syn = this._planSynth(ops, A, h, G, W, QB, OB, { previewOnly: st === 1 && h.hasPreviewHead, stripH: sH });
        temps.push(...syn.temps); texs.push(...syn.texs);
        if (st === 3 && h.mode === MODE_NEURAL_ALPHA) temps.push(this._planAlpha(ops, A, h, decodeAlphaPayload(sl, h), OB));
        try { const r = await this._submit(ops, A, { readBuf: rB, readSize: h.width * h.height * 4, OB }); rgba = new Uint8ClampedArray(r.raw.buffer); gpuMs = r.gpuMs; }
        finally { for (const b of temps) b.destroy(); for (const t of texs) t.destroy(); }
      } else rgba = this._decodeWasm(sl, h, st);
      emitted = st;
      await onStage({ stage: st, width: h.width, height: h.height, rgba, gpuMs, elapsedMs: performance.now() - t0 });
    };

    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (value?.byteLength) {
          if (len + value.byteLength > buf.byteLength) {
            let cap = buf.byteLength; while (cap < len + value.byteLength) cap *= 2;
            const nb = new Uint8Array(cap); nb.set(buf.subarray(0, len)); buf = nb;
          }
          buf.set(value, len); len += value.byteLength;
        }
        if (!h && len >= HEADER_SIZE) {
          h = parseHeader(buf.subarray(0, HEADER_SIZE));
          if (h.mode !== MODE_FLAT) {
            G = computeGeometry(h.width, h.height, h.scales);
            if (this.device) {
              const oB = h.width * h.height * 4;
              bufs = this._mkCoreBufs(G, oB, true);
              rB = this.device.createBuffer({ size: oB, usage: BU.COPY_DST | BU.MAP_READ });
            }
          }
        }
        if (h && h.mode !== MODE_FLAT) {
          if (emitted < 1 && len >= h.stage1End) {
            W = parseWeightBlock(buf.subarray(0, len), h);
            if (this.device) { armC = packArmWeights(W.arm.causal, 22, h.armH0); armD = packArmWeights(W.arm.detail, 10, h.armH1); }
            await emit(1);
          }
          if (emitted < 2 && len >= h.stage2End) await emit(2);
          if (emitted < 3 && h.mode === MODE_NEURAL && len >= h.stage3End) await emit(3);
        }
        if (done) break;
      }
      if (!h) throw new Error("KNP3: truncated stream");
      if (h.mode === MODE_FLAT) await onStage({ stage: 3, width: h.width, height: h.height, rgba: decodeFlatPayload(buf.subarray(0, len), h).rgba, gpuMs: 0, elapsedMs: performance.now() - t0 });
      else if (h.mode === MODE_NEURAL_ALPHA && emitted < 3) await emit(3);
      else if (emitted < 3) throw new Error("KNP3: truncated stream");
    } finally {
      reader.releaseLock();
      if (bufs) for (const b of Object.values(bufs)) b.destroy();
      if (rB) rB.destroy();
    }
  }

  destroy() {
    if (this._tb) { this._tb.destroy(); this._tb = null; }
    this._p.clear(); this._rp.clear();
    if (this.ownsDevice && this.device) { this.device.destroy(); this.device = null; }
  }
}
