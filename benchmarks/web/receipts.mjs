// Shared by the browser runners and their dependency-free offline audits.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { brotliCompressSync, brotliDecompressSync, constants } from "node:zlib";
import { saveNew } from "./persist.mjs";

export const digest = data => createHash("sha256").update(data).digest("hex");
export const hash = value => digest(JSON.stringify(value));

export function describe(routes) {
  return Object.fromEntries([...routes].map(([path, r]) => [path, { bytes: r.body.length, sha256: r.sha256 }]));
}

export function unpack(file) {
  return JSON.parse(brotliDecompressSync(readFileSync(file), { maxOutputLength: 256 * 1024 * 1024 }));
}

export function compress(data, dest) {
  const source = JSON.stringify(data);
  const bytes = brotliCompressSync(source, { params: {
    [constants.BROTLI_PARAM_QUALITY]: 6, [constants.BROTLI_PARAM_LGWIN]: 24,
  } });
  saveNew(dest, bytes, tmp => assert.equal(hash(unpack(tmp)), digest(source)));
}
