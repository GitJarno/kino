import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import test from "node:test";
import { encodeAlpha, splitWebP } from "../../web/src/encode-alpha.js";
import { toWebP } from "../../web/src/alpha.js";
import { digest } from "./receipts.mjs";

const reader = fileURLToPath(new URL("./alpha_reference.py", import.meta.url));
const read = input => JSON.parse(execFileSync(process.env.PYTHON ?? "python3", [reader, "--json"],
  { input, stdio: ["pipe", "pipe", "pipe"], encoding: "utf8" }));
const source = readFileSync(new URL("../../tests/vectors/web/kna1_67x47.bin", import.meta.url));
const { width, height } = splitWebP(source);

test("independent scalar and JS decoders reconstruct the same complete WebP", () => {
  for (const sample of [() => 0, () => 171, i => (i * 197 + 92) % 256,
    i => i % 17 ? 0 : (i * 97) % 256, i => i % 29 ? 255 : 96]) {
    const alpha = Uint8Array.from({ length: width * height }, (_, i) => sample(i));
    const input = encodeAlpha(source, alpha);
    assert.deepEqual(read(input), { alpha: digest(alpha), webp: digest(toWebP(input)) });
  }
});

test("independent reader rejects bad length, checksum and trailing data", () => {
  const input = encodeAlpha(source, new Uint8Array(width * height));
  assert.throws(() => read(input.subarray(0, 20)));
  assert.throws(() => read(Buffer.concat([input, Buffer.of(0)])));
  input[17] ^= 128;
  assert.throws(() => read(input));
});
