// Node-only encoder bridge. Use the same raw sRGB RGBA bytes for every arm.
import { execFile, execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";
import { encode } from "./encode.mjs";
import { oracle } from "./oracle.mjs";
import { packBands } from "./parallel.mjs";
import { decodeLossless } from "../../src/learned.js";
import { dimensions } from "../../src/knl4-framing.js";
import { decodeParallel } from "../../src/parallel.js";

const digest = (b) => createHash("sha256").update(b).digest("hex");
const kernel = new WebAssembly.Module(readFileSync(new URL("./encode.wasm", import.meta.url)));

export function prepare(rgba, width, height, options = {}) {
  return prepareImage(rgba, width, height, options, false);
}

export function prepareParallel(rgba, width, height, { python, steps } = {}) {
  dimensions(width, height);
  return prepareImage(rgba, width, height, { python, steps, preserveHidden: false }, true);
}

function argumentsForFit(rgba, width, height, steps, preserveHidden) {
  if (
    !(rgba instanceof Uint8Array || rgba instanceof Uint8ClampedArray) ||
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    width < 1 ||
    height < 1 ||
    width > 8192 ||
    height > 8192 ||
    width * height > 8388608 ||
    rgba.length !== 4 * width * height ||
    !Number.isSafeInteger(steps) ||
    steps <= 0 ||
    typeof preserveHidden !== "boolean"
  ) {
    throw Error("Invalid KNL3 input");
  }
  const command = [
    fileURLToPath(new URL("./fit.py", import.meta.url)),
    String(width),
    String(height),
    "--steps",
    String(steps),
  ];
  if (preserveHidden) command.push("--preserve-hidden");
  return command;
}

function prepareImage(rgba, width, height, { python = "python3", steps = 16000, preserveHidden = true }, parallel) {
  const command = argumentsForFit(rgba, width, height, steps, preserveHidden);
  const t0 = performance.now();
  const result = execFileSync(python, command, { input: rgba, stdio: ["pipe", "pipe", "pipe"] });
  return pack(rgba, width, height, preserveHidden, parallel, result, performance.now() - t0);
}

// A fresh KNL4 fit can run alongside verified fallback encoding. Return
// the packing step to the caller so it can wait for both operations.
export async function fitParallel(rgba, width, height, { python = "python3", steps = 16000, signal } = {}) {
  dimensions(width, height);
  const command = argumentsForFit(rgba, width, height, steps, false);
  const start = performance.now();
  const result = await new Promise((resolve, reject) => {
    const child = execFile(python, command, { encoding: "buffer", signal },
      (error, output) => error ? reject(error) : resolve(output));
    // A fitter that exits early may close the pipe before reporting its error.
    child.stdin.on("error", error => { if (error.code !== "EPIPE") reject(error); });
    child.stdin.end(rgba);
  });
  const fitMs = performance.now() - start;
  return () => pack(rgba, width, height, false, true, result, fitMs);
}

function pack(rgba, width, height, preserveHidden, parallel, result, fitMs) {
  const t1 = performance.now();
  if (parallel && result[0] !== 1) throw Error("KNL4 requires an opaque, three-plane fit");
  const params = result.subarray(1);
  const { data, cuts, bands } = parallel
    ? packBands(rgba, width, height, params)
    : { data: encode(kernel, rgba, width, height, result[0], params) };
  const t2 = performance.now();
  const decoded = (parallel ? decodeParallel : decodeLossless)(data, { width, height });
  // Verify the final file and independently decode every inner stream in row order.
  const reference = createHash("sha256");
  for (const band of bands ?? [data]) reference.update(oracle(band).rgba);
  const a = digest(decoded.rgba), b = reference.digest("hex");
  if (a !== b) throw Error("KNL3 decoder discrepancy");
  for (let i = 0; i < rgba.length; i++) {
    const expected = preserveHidden || rgba[i | 3] ? rgba[i] : 0;
    if (decoded.rgba[i] !== expected) throw Error("KNL3 input mismatch");
  }
  return {
    data,
    details: {
      ...(parallel && { profile: "KNL4", cuts, repackMs: 0 }),
      sha256: digest(data),
      params: digest(params),
      flags: result[0],
      source: digest(rgba),
      wasm: a,
      oracle: b,
      fitMs,
      packMs: t2 - t1,
      verifyMs: performance.now() - t2,
    },
  };
}
