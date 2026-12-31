import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { corrected, readHeader, readRuns, repairMagic, separate } from "../src/hero-corrections.js";

const original = readFileSync(new URL("../../tests/vectors/u3_64x48.kino", import.meta.url));
function run(first, n, value) {
  const b = Buffer.alloc(4 + 3 * n, value);
  b.writeUInt32LE(first + (n - 1) * 16777216);
  return b;
}

test("repairs are absolute, opaque and ordered with no mutation of the KNP3 or the reference", () => {
  const data = Buffer.concat([original, run(1, 2, 6), run(64 * 48 - 1, 1, 250)]);
  data.set(repairMagic);
  const bytes = Buffer.from(data), record = separate(data);
  assert(!readHeader(original).repaired);
  assert(readHeader(data).repaired);
  assert.deepEqual(Buffer.from(record.base), original);
  assert.deepEqual(data, bytes);
  const black = Buffer.alloc(64 * 48 * 4);
  const expected = new Uint8Array(black);
  expected.set([6, 6, 6, 255, 6, 6, 6, 255], 4);
  expected.set([250, 250, 250, 255], expected.length - 4);
  assert.deepEqual(corrected(black, record), expected);
  assert(black.every(x => x === 0));
  assert.throws(() => corrected(black.subarray(1), record));
  assert.throws(() => separate(original));
  assert.throws(() => separate(data.subarray(0, original.length)));
  // A full record boundary must also be covered by the body's trusted
  // length and SHA-256. A shorter complete sequence is syntactically valid.
  for (const n of [1, 2, 3, 4, 5, 6]) assert.throws(() => separate(data.subarray(0, -n)));
});

test("zero and 256-wide runs, bounds, overlap, order and resource limits", () => {
  const parse = parts => readRuns(Buffer.concat(parts), { width: 256, height: 128, stage3End: 0 });
  assert.equal(parse([run(0, 256, 1), run(256, 256, 1)]).rgba.length, 2048);
  assert.throws(() => parse([]));
  for (const pair of [[[1, 1], [1, 1]], [[3, 1], [1, 1]], [[1, 4], [3, 4]], [[255, 2]], [[32768, 1]]])
    assert.throws(() => parse(pair.map(([i, n]) => run(i, n, 0))));
  assert.throws(() => parse(Array.from({ length: 2049 }, (_, i) => run(i, 1, 1))));
  const many = Array.from({ length: 65 }, (_, i) => run(i * 256, 256, 1));
  assert.equal(parse(many.slice(0, -1)).rgba.length, 65536);
  assert.throws(() => parse(many));
});
