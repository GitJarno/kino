// Node-only encoder bridge. Use the same raw sRGB RGBA bytes for every arm.
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";
import { encode } from "./encode.mjs";
import { oracle } from "./oracle.mjs";
import { decodeLossless } from "../../src/learned.js";

const digest = (b) => createHash("sha256").update(b).digest("hex");
const kernel = new WebAssembly.Module(readFileSync(new URL("./encode.wasm", import.meta.url)));
export function prepare(rgba, width, height, { python = "python3", steps = 16000, preserveHidden = true } = {}) {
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
  const t0 = performance.now();
  const result = execFileSync(python, command, { input: rgba, stdio: ["pipe", "pipe", "pipe"] });
  const t1 = performance.now();
  const data = encode(kernel, rgba, width, height, result[0], result.subarray(1));
  const t2 = performance.now();
  const decoded = decodeLossless(data, { width, height }),
    reference = oracle(data);
  const a = digest(decoded.rgba),
    b = digest(reference.rgba);
  if (a !== b) throw Error("KNL3 decoder discrepancy");
  for (let i = 0; i < rgba.length; i++) {
    const expected = preserveHidden || rgba[i | 3] ? rgba[i] : 0;
    if (decoded.rgba[i] !== expected) throw Error("KNL3 input mismatch");
  }
  return {
    data,
    details: {
      sha256: digest(data),
      params: digest(result.subarray(1)),
      flags: result[0],
      source: digest(rgba),
      wasm: a,
      oracle: b,
      fitMs: t1 - t0,
      packMs: t2 - t1,
      verifyMs: performance.now() - t2,
    },
  };
}
