// Node.js unit test suite for KNP3 v1 tables, parser, flat/alpha coder, weight packing, and WASM fallback.

import assert from "node:assert/strict";
import {
  buildEntropyTables,
  buildGpuTables,
  buildFlatTables,
  FTN, GTN, FGN,
  parseHeader,
  parseWeightBlock,
  parseStageChunk,
  computeGeometry,
  decodeFlatIndices,
  decodeFlatPayload,
  decodeAlphaPayload,
  packArmWeights,
  stageSpec, packStageWeights,
  KinoDecoder,
  MODE_NEURAL,
  MODE_FLAT,
  MODE_NEURAL_ALPHA,
} from "../src/index.js";
import { buildMode1File, encodeFlatIndices, generateSyntheticKino, mulberry32 } from "./ref-codec.mjs";

let passed = 0;
async function test(name, fn) {
  await fn();
  passed++;
  console.log(`  [PASS] ${name}`);
}

console.log("Running Node.js unit tests...");

await test("Normative Laplace & geometric tail tables (sums, symmetry, GPU packing)", () => {
  const { FN, FP, WFN, QR, GF, GC } = buildEntropyTables();
  assert.equal(FN.length, 59 * 32);
  assert.equal(FP.length, 59 * 32);
  assert.equal(WFN.length, 96);
  assert.equal(QR.length, 96);

  for (let i = 0; i < 59; i++) {
    for (let j = 0; j < 32; j++) {
      const fn = FN[i * 32 + j];
      const fp = FP[i * 32 + j];
      const f0 = 4096 - fn - fp;
      assert.ok(fn >= 1 && fp >= 1 && f0 >= 1, `invalid freq at i=${i} j=${j}`);
    }
    for (let d = 1; d < 16; d++) {
      assert.equal(FN[i * 32 + 16 - d], FP[i * 32 + 16 + d]);
      assert.equal(FP[i * 32 + 16 - d], FN[i * 32 + 16 + d]);
    }
  }
  for (let qr = 0; qr <= 4080; qr++) {
    assert.equal(GC[qr * 16], 0);
    assert.equal(GC[qr * 16 + 15], 4096);
    for (let s = 0; s < 15; s++) {
      assert.ok(GF[qr * 15 + s] >= 1);
      assert.equal(GC[qr * 16 + s + 1] - GC[qr * 16 + s], GF[qr * 15 + s]);
    }
  }

  const gpu = buildGpuTables();
  assert.equal(gpu.length, FTN + GTN + FGN);
  assert.equal(FTN * 4, 4012);
});

await test("Normative Flat Mode STRETCH/SQUASH tables & zero half-integer ambiguity", () => {
  const { STRETCH, SQUASH } = buildFlatTables();
  assert.equal(STRETCH.length, 4096);
  assert.equal(SQUASH.length, 2817);
  let minMargin = Infinity;
  for (let k = 0; k < 4096; k++) {
    const p = (k + 0.5) / 4096.0;
    const raw = 256.0 * Math.log(p / (1.0 - p));
    const frac = Math.abs(raw - Math.floor(raw) - 0.5);
    if (frac < minMargin) minMargin = frac;
  }
  for (let k = 0; k <= 2816; k++) {
    const raw = 65536.0 / (1.0 + Math.exp(-(k - 1408) / 128.0));
    const frac = Math.abs(raw - Math.floor(raw) - 0.5);
    if (frac < minMargin) minMargin = frac;
    assert.ok(SQUASH[k] >= 1 && SQUASH[k] <= 65535);
  }
  assert.ok(minMargin > 9.8e-5, `half-integer margin ${minMargin} too small`);
  assert.equal(SQUASH[1408], 32768);
});

await test("Mode 1 Flat Palette RGB + RGBA bit-exact encode/decode roundtrip", async () => {
  const rng = mulberry32(42);
  for (const hasAlpha of [false, true]) {
    const W = 67, H = 53;
    const K = 24;
    const stride = hasAlpha ? 4 : 3;
    const palette = new Uint8Array(K * stride);
    for (let i = 0; i < palette.length; i++) palette[i] = Math.floor(rng() * 256);

    // Mix flat runs, horizontal/vertical patterns, repeated blocks, and noisy escapes
    const idx = new Uint8Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (y < 16) idx[y * W + x] = (x >> 3) % K;
        else if (y < 32) idx[y * W + x] = ((x + y) % 5 === 0) ? (x % K) : idx[(y - 1) * W + x];
        else idx[y * W + x] = Math.floor(rng() * K);
      }
    }

    const file = buildMode1File(W, H, palette, hasAlpha, idx);
    const header = parseHeader(file);
    assert.equal(header.mode, MODE_FLAT);
    assert.equal(header.width, W);
    assert.equal(header.height, H);

    const decoded = decodeFlatPayload(file, header);
    assert.equal(decoded.width, W);
    assert.equal(decoded.height, H);
    for (let i = 0; i < W * H; i++) {
      const p = idx[i] * stride;
      assert.equal(decoded.rgba[i * 4], palette[p]);
      assert.equal(decoded.rgba[i * 4 + 1], palette[p + 1]);
      assert.equal(decoded.rgba[i * 4 + 2], palette[p + 2]);
      assert.equal(decoded.rgba[i * 4 + 3], hasAlpha ? palette[p + 3] : 255);
    }

    // Also test through KinoDecoder.decode() with no WebGPU and no WASM
    const dec = await KinoDecoder.create({ preferWebGPU: false });
    const res = await dec.decode(file);
    assert.deepEqual(res.rgba, decoded.rgba);
    dec.destroy();
  }
});

await test("Synthetic U2+, U3+, U3+ Max + Mode 2 binary parse & WeightBlock rANS roundtrip", () => {
  const configs = [
    { name: "U2+", width: 73, height: 59, scales: 4, qCh: 0, hCh: 24, fCh: 16, fullCrossGate: false, halfOwnOnly: false },
    { name: "U3+", width: 131, height: 137, scales: 5, qCh: 24, hCh: 24, fCh: 12, fullCrossGate: true, halfOwnOnly: true, extremeArmBias: true },
    { name: "U3+ Max Mode 2", width: 64, height: 48, scales: 6, qCh: 24, hCh: 24, fCh: 16, fullCrossGate: true, halfOwnOnly: false, mode: MODE_NEURAL_ALPHA },
  ];
  for (const cfg of configs) {
    const vec = generateSyntheticKino(cfg);
    const hdr = parseHeader(vec.file);
    assert.equal(hdr.width, cfg.width);
    assert.equal(hdr.height, cfg.height);
    assert.equal(hdr.scales, cfg.scales);
    assert.equal(hdr.qCh, cfg.qCh);
    assert.equal(hdr.hCh, cfg.hCh);
    assert.equal(hdr.fCh, cfg.fCh);
    assert.equal(hdr.fullCrossGate, cfg.fullCrossGate);
    assert.equal(hdr.halfOwnOnly, cfg.halfOwnOnly);

    const wb = parseWeightBlock(vec.file, hdr);
    assert.deepEqual(wb.synth.b3, vec.synth.b3);
    assert.deepEqual(wb.synth.atom, vec.synth.atom);
    assert.deepEqual(wb.synth.w3, vec.synth.w3);
    assert.deepEqual(wb.synth.ws, vec.synth.ws);
    if (cfg.qCh > 0) assert.deepEqual(wb.synth.a2, vec.synth.a2);
    if (cfg.fullCrossGate) assert.deepEqual(wb.synth.g0, vec.synth.g0);

    // Verify packArmWeights stores extreme +-2047 weights exactly in f16 (no overflow!)
    const packedC = packArmWeights(wb.arm.causal, 22, hdr.armH0);
    for (let i = 0; i < packedC.data.length; i++) {
      assert.ok(Number.isFinite(packedC.data[i]), "f16 ARM weight must be finite");
    }
    if (cfg.extremeArmBias) {
      assert.equal(wb.arm.causal.b2[0], 2047);
      assert.equal(wb.arm.causal.b2[1], -2047);
      assert.equal(packedC.data[packedC.L.b2 * 4], 2047);
      assert.equal(packedC.data[packedC.L.b2 * 4 + 1], -2047);
    }

    const c1 = parseStageChunk(vec.file, wb.stage1Start, hdr.stage1End);
    const c2 = parseStageChunk(vec.file, hdr.stage1End, hdr.stage2End);
    const c3 = parseStageChunk(vec.file, hdr.stage2End, hdr.stage3End);
    assert.equal(wb.stage1Start + c1.bytesRead, hdr.stage1End);
    assert.equal(hdr.stage1End + c2.bytesRead, hdr.stage2End);
    assert.equal(hdr.stage2End + c3.bytesRead, hdr.stage3End);

    if (cfg.mode === MODE_NEURAL_ALPHA) {
      const alpha = decodeAlphaPayload(vec.file, hdr);
      assert.deepEqual(alpha, vec.expectedAlpha);
    }
  }
});

await test("WebGPU synthesis precision, device requirements and weight packing", async () => {
  const dec = await KinoDecoder.create({ preferWebGPU: false });
  assert.equal(dec.precision, "f16");
  assert.throws(() => { dec.precision = "f32"; }, TypeError);
  dec.destroy();
  await assert.rejects(KinoDecoder.create({ precision: "f64" }), /precision/);
  const device = { features: new Set(), limits: { maxComputeWorkgroupStorageSize: 16384 } };
  const full = { device, precision: "f32" };
  await assert.rejects(KinoDecoder.create(full), /shader-f16/);
  device.features.add("shader-f16");
  await assert.rejects(KinoDecoder.create(full), /float32-filterable/);
  device.features.add("float32-filterable");
  await assert.rejects(KinoDecoder.create(full), /workgroup storage/);

  const { header, synth } = generateSyntheticKino({ width: 64, height: 48, scales: 8, qCh: 24, fullCrossGate: true });
  for (const [role, tensor] of [["q", "a2"], ["h", "a1"], ["f", "a0"]]) {
    const sp = stageSpec(role, header);
    const compact = packStageWeights(sp, synth, header);
    const wide = packStageWeights(sp, synth, header, "f32");
    assert.deepEqual(compact, packStageWeights(sp, synth, header, "f16"));
    assert.ok(wide instanceof Float32Array);
    assert.equal(wide.byteLength, compact.byteLength * 2);
    assert.equal(wide[0], synth[tensor][0]);
  }
});

await test("Header validation rejects malformed magic, version, reserved flags, and bad dims", () => {
  const good = generateSyntheticKino({ width: 16, height: 16, scales: 3 }).file;
  const badMagic = good.slice(); badMagic[0] = 0x58;
  assert.throws(() => parseHeader(badMagic), /magic/i);
  const badVer = good.slice(); badVer[4] = 2;
  assert.throws(() => parseHeader(badVer), /version/i);
  const badFlags = good.slice(); badFlags[6] = 0x80;
  assert.throws(() => parseHeader(badFlags), /flags/i);
  const badRes = good.slice(); badRes[19] = 1;
  assert.throws(() => parseHeader(badRes), /reserved/i);
  assert.throws(() => parseHeader(good.subarray(0, 16)), /truncated/i);
});

await test("WASM fallback ABI (kino_alloc, kino_free, kino_decode_rgba, kino_decode_stage)", async () => {
  // Minimal valid WASM module exporting memory (1 page), kino_alloc, kino_free, kino_decode_rgba, kino_decode_stage
  // that fills out[i] = stage * 40 + 7 for deterministic verification.
  const uleb = (n) => {
    const out = [];
    do { let b = n & 0x7f; n >>>= 7; if (n) b |= 0x80; out.push(b); } while (n);
    return out;
  };
  const sleb = (n) => {
    const out = [];
    while (true) {
      let b = n & 0x7f;
      n >>= 7;
      if ((n === 0 && (b & 0x40) === 0) || (n === -1 && (b & 0x40) !== 0)) { out.push(b); break; }
      out.push(b | 0x80);
    }
    return out;
  };
  const fnBody = (b) => [...uleb(b.length), ...b];
  const sec = (id, body) => [id, ...uleb(body.length), ...body];
  const str = (s) => [s.length, ...[...s].map((c) => c.charCodeAt(0))];
  const wasmBytes = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    // Type section: 0: (i32)->i32, 1: (i32,i32)->(), 2: (i32,i32,i32,i32)->i32, 3: (i32,i32,i32,i32,i32)->i32
    ...sec(1, [
      4,
      0x60, 1, 0x7f, 1, 0x7f,
      0x60, 2, 0x7f, 0x7f, 0,
      0x60, 4, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f,
      0x60, 5, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f,
    ]),
    // Function section: 4 funcs of types 0, 1, 2, 3
    ...sec(3, [4, 0, 1, 2, 3]),
    // Memory section: 1 memory, min 2 pages
    ...sec(5, [1, 0x00, 2]),
    // Global section: bump ptr = 1024 (mutable i32)
    ...sec(6, [1, 0x7f, 0x01, 0x41, ...sleb(1024), 0x0b]),
    // Export section
    ...sec(7, [
      5,
      ...str("memory"), 0x02, 0,
      ...str("kino_alloc"), 0x00, 0,
      ...str("kino_free"), 0x00, 1,
      ...str("kino_decode_rgba"), 0x00, 2,
      ...str("kino_decode_stage"), 0x00, 3,
    ]),
    // Code section
    ...sec(10, [
      4,
      // 0: kino_alloc(len) -> old bump; bump += len
      ...fnBody([1, 1, 0x7f, 0x23, 0, 0x21, 1, 0x23, 0, 0x20, 0, 0x6a, 0x24, 0, 0x20, 1, 0x0b]),
      // 1: kino_free(ptr, len) -> nop
      ...fnBody([0, 0x0b]),
      // 2: kino_decode_rgba(inPtr, inLen, outPtr, outLen) -> fills out[0] = 0x5A, returns 0
      ...fnBody([0, 0x20, 2, 0x41, ...sleb(0x5a), 0x3a, 0, 0, 0x41, 0, 0x0b]),
      // 3: kino_decode_stage(inPtr, inLen, stage, outPtr, outLen) -> fills out[0] = stage * 40, returns 0
      ...fnBody([0, 0x20, 3, 0x20, 2, 0x41, ...sleb(40), 0x6c, 0x3a, 0, 0, 0x41, 0, 0x0b]),
    ]),
  ]);

  const dec = await KinoDecoder.create({ preferWebGPU: false, wasmUrl: wasmBytes });
  assert.equal(dec.backend, "wasm");
  const vec = generateSyntheticKino({ width: 16, height: 16, scales: 3 });
  const res = await dec.decode(vec.file);
  assert.equal(res.rgba[0], 0x5a);

  const stages = [];
  const stream = new ReadableStream({
    start(ctrl) {
      for (let i = 0; i < vec.file.length; i += 64) ctrl.enqueue(vec.file.subarray(i, i + 64));
      ctrl.close();
    },
  });
  await dec.decodeProgressive(stream, (ev) => stages.push([ev.stage, ev.rgba[0]]));
  assert.deepEqual(stages, [[1, 40], [2, 80], [3, 0x5a]]);
  dec.destroy();

  const full = await KinoDecoder.create({ preferWebGPU: false, precision: "f32", wasmUrl: wasmBytes });
  assert.equal(full.backend, "wasm");
  assert.equal((await full.decode(vec.file)).rgba[0], 0x5a);
  full.destroy();
});

console.log(`All ${passed} Node.js unit tests passed!`);
