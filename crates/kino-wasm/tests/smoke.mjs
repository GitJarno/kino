// Decodes the golden vectors with the built module and compares every byte.
//
//   node crates/kino-wasm/tests/smoke.mjs [module.wasm]

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const wasm = readFileSync(process.argv[2] ?? new URL('../pkg/kino_wasm.wasm', import.meta.url));
const vector = (name) => readFileSync(new URL(`../../../tests/vectors/${name}`, import.meta.url));

const module = await WebAssembly.compile(wasm);
assert.deepEqual(WebAssembly.Module.imports(module), []);
const { exports } = await WebAssembly.instantiate(module);
assert.deepEqual(Object.keys(exports).sort(), [
  'kino_alloc', 'kino_decode_rgba', 'kino_decode_stage', 'kino_free', 'kino_probe', 'memory',
]);
const { memory, kino_alloc, kino_free, kino_probe, kino_decode_rgba, kino_decode_stage } = exports;

/** Runs `work(input pointer, output pointer)` and returns its status and the output bytes. */
function call(bytes, size, work) {
  const input = kino_alloc(bytes.length);
  const output = kino_alloc(size);
  new Uint8Array(memory.buffer, input, bytes.length).set(bytes);
  const status = work(input, output);
  const result = Buffer.from(new Uint8Array(memory.buffer, output, size));
  kino_free(input, bytes.length);
  kino_free(output, size);
  return { status, result };
}

function decode(bytes, width, height, stage) {
  const size = width * height * 4;
  return call(bytes, size, (input, output) => stage
    ? kino_decode_stage(input, bytes.length, stage, output, size)
    : kino_decode_rgba(input, bytes.length, output, size));
}

for (const [name, width, height, mode] of [
  ['u3_64x48', 64, 48, 0],
  ['u2_67x53', 67, 53, 0],
  ['flat_64x48', 64, 48, 1],
  ['alpha_64x48', 64, 48, 2],
]) {
  const file = vector(`${name}.kino`);
  const probe = call(file.subarray(0, 32), 32, (input, output) => kino_probe(input, 32, output));
  assert.equal(probe.status, 0);
  const fields = Array.from({ length: 8 }, (_, i) => probe.result.readUInt32LE(4 * i));
  const ends = [20, 24, 28].map((at) => file.readUInt32LE(at));
  assert.deepEqual(fields, [width, height, mode, file[6], file[18], ...ends]);

  const { status, result } = decode(file, width, height);
  assert.equal(status, 0);
  assert(result.equals(vector(`${name}.rgba`)), name);
}

const file = vector('u3_64x48.kino');
const prefix = file.subarray(0, file.readUInt32LE(20));
assert(decode(prefix, 64, 48, 1).result.equals(vector('u3_64x48.stage1.rgba')), 'stage 1');

assert.equal(decode(prefix, 64, 48).status, -1, 'a prefix needs more bytes');
assert.equal(decode(Buffer.alloc(64), 64, 48).status, -2, 'not a file');
assert.equal(decode(file, 64, 47).status, -21, 'wrong output size');
assert.equal(decode(file, 64, 48, 4).status, -19, 'no such stage');
const damaged = Buffer.from(file);
damaged[file.length - 1] ^= 1;
assert.equal(decode(damaged, 64, 48).status, -15, 'unclean end of a stream');

decode(file, 64, 48);
const before = memory.buffer.byteLength;
for (let i = 0; i < 50; i++) decode(file, 64, 48);
assert.equal(memory.buffer.byteLength, before, 'repeated decoding must not leak');

console.log(`ok: ${wasm.length} bytes, all vectors identical`);
