// End-to-end Node.js + live headless Chromium WebGPU verification suite.
// Uses Node built-in HTTP + WebSocket CDP (zero external npm dependencies!).

import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const WEB_ROOT = path.resolve(HERE, "..");
const REPO_ROOT = path.resolve(WEB_ROOT, "..");

// 1. Run Node.js unit tests first
console.log("=== Step 1: Node.js Unit Tests ===");
const unit = spawnSync(process.execPath, [path.join(HERE, "unit.mjs")], { stdio: "inherit" });
if (unit.status !== 0) process.exit(unit.status ?? 1);

// 2. Find Chrome/Chromium executable
function findChrome() {
  if (process.env.CHROME_PATH && fs.existsSync(process.env.CHROME_PATH)) return process.env.CHROME_PATH;
  const candidates = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ];
  for (const c of candidates) if (fs.existsSync(c)) return c;
  return null;
}

const chromeBin = findChrome();
if (!chromeBin) {
  console.error("Chrome/Chromium binary not found. Set CHROME_PATH to run WebGPU verification.");
  process.exit(1);
}

// 3. Check for optional golden vectors in <repo>/tests/vectors/
const vectorsDir = path.join(REPO_ROOT, "tests", "vectors");
const goldenVectors = [];
if (fs.existsSync(vectorsDir)) {
  for (const f of fs.readdirSync(vectorsDir).sort()) {
    if (f.endsWith(".kino")) {
      const base = f.slice(0, -5);
      const rgbaPath = path.join(vectorsDir, `${base}.rgba`);
      const stage1Path = path.join(vectorsDir, `${base}.stage1.rgba`);
      const qPath = fs.existsSync(path.join(vectorsDir, `${base}.lat.bin`))
        ? path.join(vectorsDir, `${base}.lat.bin`)
        : path.join(vectorsDir, `${base}.q.i32`);
      goldenVectors.push({
        name: f,
        kinoUrl: `/vectors/${f}`,
        rgbaUrl: fs.existsSync(rgbaPath) ? `/vectors/${base}.rgba` : null,
        stage1Url: fs.existsSync(stage1Path) ? `/vectors/${base}.stage1.rgba` : null,
        qUrl: fs.existsSync(qPath) ? `/vectors/${path.basename(qPath)}` : null,
      });
    }
  }
}

// 4. Local static HTTP server serving web/ and optional tests/vectors/, tracking any forbidden WASM fetch
let wasmFetchCount = 0;
const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".json": "application/json",
  ".kino": "application/octet-stream",
  ".rgba": "application/octet-stream",
  ".i32": "application/octet-stream",
};

const TEST_HTML = `<!doctype html>
<html><head><meta charset="utf-8"><title>KNP3 WebGPU Verify</title></head>
<body>
<canvas id="cv"></canvas>
<script type="module">
import { KinoDecoder, parseHeader, MODE_NEURAL, MODE_NEURAL_ALPHA } from "/src/index.js";
import { generateSyntheticKino, buildMode1File } from "/test/ref-codec.mjs";

function diffStats(a, b, width, height) {
  let maxErr = 0, borderMax = 0, mismatches = 0, worst = null;
  for (let y = 0; y < height; y++) {
    const isBorder = y < 2 || y >= height - 2;
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      const bdr = isBorder || x < 2 || x >= width - 2;
      for (let c = 0; c < 4; c++) {
        const d = Math.abs(a[o + c] - b[o + c]);
        if (d > maxErr) { maxErr = d; worst = { x, y, c, got: a[o + c], ref: b[o + c] }; }
        if (bdr && d > borderMax) borderMax = d;
        if (d > 1) mismatches++;
      }
    }
  }
  return { maxErr, borderMax, mismatches, worst };
}

window.runSuite = async (goldenVectors) => {
  const report = { adapter: null, results: [], errors: [] };
  if (!navigator.gpu) throw new Error("navigator.gpu unavailable");
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("No WebGPU adapter");
  report.adapter = {
    features: [...adapter.features],
    hasF16: adapter.features.has("shader-f16"),
    hasTimestamp: adapter.features.has("timestamp-query"),
    canUseF32: adapter.features.has("float32-filterable") && adapter.limits.maxComputeWorkgroupStorageSize >= 20480,
  };

  const dec = await KinoDecoder.create({ wasmUrl: "/forbidden.wasm", preferWebGPU: true });
  if (dec.backend !== "webgpu") throw new Error("Expected webgpu backend, got " + dec.backend);

  // Track WebGPU uncaptured validation errors
  dec.device.addEventListener("uncapturederror", (e) => {
    report.errors.push("GPU error: " + e.error.message);
  });

  const profiles = [
    {
      name: "U2+ (q=0, odd 73x59, S=4, preview+dither)",
      cfg: { width: 73, height: 59, scales: 4, qCh: 0, hCh: 24, fCh: 16, fullCrossGate: false, halfOwnOnly: false, hasPreviewHead: true, dither: true, seed: 101 },
    },
    {
      name: "U3+ (q=24, f=12, 131x137 cross-tile, S=5, HALF_OWN_ONLY, extreme ARM +-2047)",
      cfg: { width: 131, height: 137, scales: 5, qCh: 24, hCh: 24, fCh: 12, tileW: 128, fullCrossGate: true, halfOwnOnly: true, hasPreviewHead: true, dither: true, extremeArmBias: true, seed: 202 },
    },
    {
      name: "U3+ Max Mode 2 (Neural + Soft Alpha, q=24, f=16, S=6, no-dither, Display P3)",
      cfg: { width: 65, height: 49, scales: 6, qCh: 24, hCh: 24, fCh: 16, primaries: 1, fullCrossGate: true, halfOwnOnly: false, mode: MODE_NEURAL_ALPHA, hasPreviewHead: true, dither: false, seed: 303 },
    },
    {
      name: "Wide Pyramid S=8 (nv2=2 coarse vec4s, skipped planes, no preview head)",
      cfg: { width: 97, height: 67, scales: 8, qCh: 16, hCh: 16, fCh: 12, fullCrossGate: true, halfOwnOnly: false, hasPreviewHead: false, dither: true, skipMask1: 0b001010, skipMask3: 0b010, seed: 404 },
    },
  ];

  async function checkProfile(dec, { name, cfg }) {
    const vec = generateSyntheticKino(cfg);

    // 1. Exact entropy latent parity (0 / N wrong symbols)
    const { q } = await dec.decodeLatents(vec.file);
    let wrongSyms = 0;
    for (let i = 0; i < vec.Q.length; i++) if (q[i] !== vec.Q[i]) wrongSyms++;

    // 2. Full single-submit decode() parity vs CPU f32 reference
    const out = await dec.decode(vec.file);
    const st = diffStats(out.rgba, vec.refStage3, vec.header.width, vec.header.height);

    // 3. Strip-tiling (oy) exact bit-for-bit equality vs untiled GPU output
    const tiled = await dec.decode(vec.file, { stripHeight: 56 });
    let stripDiff = 0;
    for (let i = 0; i < out.rgba.length; i++) if (out.rgba[i] !== tiled.rgba[i]) stripDiff++;

    // 4. Progressive streaming Stage 1 -> 2 -> 3
    const stages = [];
    let progStage3Rgba = null;
    const stream = new ReadableStream({
      start(ctrl) {
        const step = 97;
        for (let off = 0; off < vec.file.length; off += step) {
          ctrl.enqueue(vec.file.subarray(off, Math.min(off + step, vec.file.length)));
        }
        ctrl.close();
      },
    });
    await dec.decodeProgressive(stream, (ev) => {
      const ref = ev.stage === 1 ? vec.refStage1 : ev.stage === 2 ? vec.refStage2 : vec.refStage3;
      const d = diffStats(ev.rgba, ref, ev.width, ev.height);
      stages.push({ stage: ev.stage, maxErr: d.maxErr, borderMax: d.borderMax, mismatches: d.mismatches, worst: d.worst, elapsedMs: +ev.elapsedMs.toFixed(2) });
      if (ev.stage === 3) progStage3Rgba = ev.rgba;
    });

    // Verify Stage 3 progressive output equals single-shot decode() bit-for-bit
    let progStage3Diff = 0;
    if (progStage3Rgba) {
      for (let i = 0; i < out.rgba.length; i++) if (out.rgba[i] !== progStage3Rgba[i]) progStage3Diff++;
    } else progStage3Diff = -1;
    // Also test zero-copy decodeToCanvas()
    const cv = document.getElementById("cv");
    await dec.decodeToCanvas(vec.file, cv);

    report.results.push({
      name,
      dims: vec.header.width + "x" + vec.header.height,
      totalSyms: vec.Q.length,
      wrongSyms,
      maxErr: st.maxErr,
      borderMax: st.borderMax,
      mismatches: st.mismatches,
      worst: st.worst,
      stripDiff,
      progStage3Diff,
      stages,
      gpuMs: out.gpuMs !== null ? +out.gpuMs.toFixed(3) : null,
      wallMs: +out.wallMs.toFixed(2),
    });

    if (wrongSyms !== 0) report.errors.push(name + ": " + wrongSyms + " wrong symbols");
    if (st.maxErr > 1) report.errors.push(name + ": maxErr=" + st.maxErr + " (border=" + st.borderMax + ")");
    if (stripDiff !== 0) report.errors.push(name + ": stripDiff=" + stripDiff);
    if (progStage3Diff !== 0) report.errors.push(name + ": progStage3Diff=" + progStage3Diff);
    if (stages.length !== 3 || stages.map((s) => s.stage).join(",") !== "1,2,3") {
      report.errors.push(name + ": progressive stages=" + JSON.stringify(stages));
    }
    for (const s of stages) {
      if (s.maxErr > 1) report.errors.push(name + " stage " + s.stage + ": maxErr=" + s.maxErr);
    }
  }

  for (const profile of profiles) await checkProfile(dec, profile);
  if (report.adapter.canUseF32) {
    const full = await KinoDecoder.create({ precision: "f32", wasmUrl: "/forbidden.wasm" });
    if (full.backend !== "webgpu" || full.precision !== "f32") throw new Error("Expected f32 WebGPU");
    full.device.addEventListener("uncapturederror", (e) => report.errors.push("GPU error: " + e.error.message));
    try {
      // Larger synthesis coefficients amplify half-precision rounding through
      // the pyramid and cross-gated head. Test all three stages and the canvas.
      await checkProfile(full, {
        name: "U3+ Max sensitive weights (f32)",
        cfg: { width: 64, height: 48, scales: 8, qCh: 24, fullCrossGate: true, synthQIdx: 8, seed: 1337 },
      });
      const halfOwn = profiles.find(p => p.cfg.halfOwnOnly);
      await checkProfile(full, { name: "U3+ HALF_OWN_ONLY (f32)", cfg: halfOwn.cfg });
      await full.device.queue.onSubmittedWorkDone();
    } finally { full.destroy(); }
  }

  // Dedicated extreme magnitude (>20 geometric escapes: |q| > 300) entropy bit-exactness test
  {
    const vec = generateSyntheticKino({ width: 49, height: 37, scales: 4, qCh: 0, hCh: 16, fCh: 12, extremeMag: true, extremeArmBias: true, seed: 505 });
    const { q } = await dec.decodeLatents(vec.file);
    let wrongSyms = 0;
    for (let i = 0; i < vec.Q.length; i++) if (q[i] !== vec.Q[i]) wrongSyms++;
    report.results.push({ name: "Extreme Entropy (|q|=350, >20 geo escapes, ARM +-2047)", dims: "49x37", totalSyms: vec.Q.length, wrongSyms });
    if (wrongSyms !== 0) report.errors.push("Extreme Entropy wrongSyms=" + wrongSyms);
  }

  // Mode 1 Flat Palette live browser check
  {
    const W = 32, H = 24;
    const pal = new Uint8Array([10, 20, 30, 240, 128, 15, 0, 255, 100]);
    const idx = new Uint8Array(W * H);
    for (let i = 0; i < W * H; i++) idx[i] = (i + (i >> 5)) % 3;
    const file = buildMode1File(W, H, pal, false, idx);
    const out = await dec.decode(file);
    let flatWrong = 0;
    for (let i = 0; i < W * H; i++) {
      const p = idx[i] * 3;
      if (out.rgba[i * 4] !== pal[p] || out.rgba[i * 4 + 1] !== pal[p + 1] || out.rgba[i * 4 + 2] !== pal[p + 2] || out.rgba[i * 4 + 3] !== 255) flatWrong++;
    }
    report.results.push({ name: "Mode 1 Flat Palette (browser)", dims: W + "x" + H, flatWrong, wallMs: +out.wallMs.toFixed(2) });
    if (flatWrong !== 0) report.errors.push("Mode 1 flatWrong=" + flatWrong);
  }

  // Optional golden vectors in tests/vectors/
  for (const gv of goldenVectors) {
    const kinoBytes = new Uint8Array(await (await fetch(gv.kinoUrl)).arrayBuffer());
    const hdr = parseHeader(kinoBytes);
    const out = await dec.decode(kinoBytes);
    let wrongSyms = null;
    if (gv.qUrl && hdr.mode !== 1) {
      const refQ = new Int32Array(await (await fetch(gv.qUrl)).arrayBuffer());
      const { q } = await dec.decodeLatents(kinoBytes);
      wrongSyms = 0;
      for (let i = 0; i < refQ.length; i++) if (q[i] !== refQ[i]) wrongSyms++;
      if (wrongSyms !== 0) report.errors.push("Golden " + gv.name + ": wrongSyms=" + wrongSyms);
    }
    let st = null, s1 = null;
    if (gv.rgbaUrl) {
      const refRgba = new Uint8ClampedArray(await (await fetch(gv.rgbaUrl)).arrayBuffer());
      st = diffStats(out.rgba, refRgba, hdr.width, hdr.height);
      const limit = hdr.mode === 1 ? 0 : 1;
      if (st.maxErr > limit) report.errors.push("Golden " + gv.name + ": maxErr=" + st.maxErr);
    }
    if (gv.stage1Url) {
      const refS1 = new Uint8ClampedArray(await (await fetch(gv.stage1Url)).arrayBuffer());
      let gotS1 = null;
      const stream = new ReadableStream({ start(c) { c.enqueue(kinoBytes); c.close(); } });
      await dec.decodeProgressive(stream, (ev) => { if (ev.stage === 1) gotS1 = ev.rgba; });
      s1 = diffStats(gotS1, refS1, hdr.width, hdr.height);
      if (s1.maxErr > 1) report.errors.push("Golden " + gv.name + " stage1: maxErr=" + s1.maxErr);
    }
    report.results.push({ name: "Golden: " + gv.name, dims: hdr.width + "x" + hdr.height, wrongSyms, ...(st || {}), stage1MaxErr: s1?.maxErr ?? null, gpuMs: out.gpuMs !== null ? +out.gpuMs.toFixed(3) : null, wallMs: +out.wallMs.toFixed(2) });
  }

  // Drain any queued GPU errors before returning
  await dec.device.queue.onSubmittedWorkDone();
  dec.destroy();
  return report;
};
</script>
</body></html>`;

const server = http.createServer((req, res) => {
  const urlPath = (req.url || "/").split("?")[0];
  if (urlPath === "/forbidden.wasm") {
    wasmFetchCount++;
    res.writeHead(500);
    res.end("WASM must not be fetched when WebGPU is active");
    return;
  }
  if (urlPath === "/test.html") {
    res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
    res.end(TEST_HTML);
    return;
  }
  let filePath;
  if (urlPath.startsWith("/vectors/")) {
    filePath = path.join(vectorsDir, path.basename(urlPath));
  } else {
    filePath = path.resolve(WEB_ROOT, "." + urlPath);
    if (!filePath.startsWith(WEB_ROOT)) { res.writeHead(403); res.end(); return; }
  }
  if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    res.writeHead(404); res.end("Not found"); return;
  }
  const ext = path.extname(filePath);
  res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
  fs.createReadStream(filePath).pipe(res);
});

await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const port = server.address().port;
const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "kino-cdp-"));

console.log("\n=== Step 2: Live Headless Chromium WebGPU Verification ===");
const chrome = spawn(chromeBin, [
  "--headless=new",
  "--remote-debugging-port=0",
  `--user-data-dir=${userDataDir}`,
  "--no-first-run",
  "--no-default-browser-check",
  "--enable-unsafe-webgpu",
  "--ignore-gpu-blocklist",
  "--enable-webgpu-developer-features",
  "--disable-dawn-features=timestamp_quantization",
  `http://127.0.0.1:${port}/test.html`,
], { stdio: ["ignore", "pipe", "pipe"] });

const wsUrl = await new Promise((resolve, reject) => {
  let stderr = "";
  const timer = setTimeout(() => reject(new Error("Timed out waiting for Chrome DevTools:\n" + stderr)), 15000);
  chrome.stderr.on("data", (chunk) => {
    stderr += chunk.toString();
    const m = stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/);
    if (m) { clearTimeout(timer); resolve(m[1]); }
  });
  chrome.on("exit", (code) => {
    clearTimeout(timer);
    reject(new Error(`Chrome exited early with code ${code}:\n${stderr}`));
  });
});

async function cdpSession(targetWsUrl) {
  const ws = new WebSocket(targetWsUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve, { once: true });
    ws.addEventListener("error", reject, { once: true });
  });
  let id = 1;
  const pending = new Map();
  ws.addEventListener("message", (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(msg.error.message));
      else resolve(msg.result);
    } else if (msg.method === "Runtime.consoleAPICalled") {
      const text = msg.params.args.map((a) => a.value ?? a.description).join(" ");
      console.log(`  [chrome:${msg.params.type}] ${text}`);
    } else if (msg.method === "Runtime.exceptionThrown") {
      console.error("  [chrome:exception]", msg.params.exceptionDetails.text);
    }
  });
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const mid = id++;
    pending.set(mid, { resolve, reject });
    ws.send(JSON.stringify({ id: mid, method, params }));
  });
  return { send, close: () => ws.close() };
}

let report;
try {
  // Discover page target via HTTP /json endpoint
  const dbgPort = new URL(wsUrl).port;
  let pageTarget = null;
  for (let i = 0; i < 40; i++) {
    const targets = await (await fetch(`http://127.0.0.1:${dbgPort}/json`)).json();
    pageTarget = targets.find((t) => t.type === "page" && t.url.includes("test.html"));
    if (pageTarget) break;
    await new Promise((r) => setTimeout(r, 100));
  }
  if (!pageTarget) throw new Error("Page target not found in Chrome DevTools");

  const cdp = await cdpSession(pageTarget.webSocketDebuggerUrl);
  await cdp.send("Runtime.enable");
  await cdp.send("Page.enable");

  // Wait until window.runSuite is defined (module script finished loading)
  for (let i = 0; i < 100; i++) {
    const check = await cdp.send("Runtime.evaluate", { expression: "typeof window.runSuite", returnByValue: true });
    if (check.result?.value === "function") break;
    await new Promise((r) => setTimeout(r, 50));
  }

  const evalRes = await cdp.send("Runtime.evaluate", {
    expression: `window.runSuite(${JSON.stringify(goldenVectors)})`,
    awaitPromise: true,
    returnByValue: true,
  });
  cdp.close();

  if (evalRes.exceptionDetails) {
    throw new Error("Browser exception: " + (evalRes.exceptionDetails.exception?.description || evalRes.exceptionDetails.text));
  }
  report = evalRes.result.value;
} finally {
  chrome.kill("SIGTERM");
  await new Promise((resolve) => {
    const t = setTimeout(() => { chrome.kill("SIGKILL"); resolve(); }, 3000);
    chrome.once("exit", () => { clearTimeout(t); resolve(); });
  });
  server.close();
  try { fs.rmSync(userDataDir, { recursive: true, force: true, maxRetries: 5 }); } catch {}
}

console.log(`Adapter: shader-f16=${report.adapter.hasF16}, timestamp-query=${report.adapter.hasTimestamp}`);
if (!report.adapter.canUseF32) console.log("  [SKIP] Adapter lacks float32 filtering or 20 KiB of workgroup storage");
console.log(`WASM fetches on WebGPU path: ${wasmFetchCount} (expected 0)`);
for (const r of report.results) {
  if (r.stages) {
    const stSummary = r.stages.map((s) => `S${s.stage}(maxErr=${s.maxErr},bdr=${s.borderMax},w=${JSON.stringify(s.worst)},${s.elapsedMs}ms)`).join(" -> ");
    console.log(
      `  [PASS] ${r.name}\n` +
      `         dims=${r.dims} | entropy=${r.wrongSyms}/${r.totalSyms} wrong | synth maxErr=${r.maxErr} (border=${r.borderMax}) | stripDiff=${r.stripDiff} | progS3Diff=${r.progStage3Diff} | gpu=${r.gpuMs ?? "n/a"}ms wall=${r.wallMs}ms\n` +
      `         progressive: ${stSummary}`,
    );
  } else {
    console.log(`  [PASS] ${r.name} | ${JSON.stringify(r)}`);
  }
}

assert.equal(wasmFetchCount, 0, "Zero WASM bytes must be fetched when WebGPU is active");
assert.equal(report.errors.length, 0, "WebGPU suite errors:\n" + report.errors.join("\n"));
console.log("\nAll Chromium WebGPU verification checks passed!");
