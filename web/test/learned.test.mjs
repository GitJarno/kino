import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { decodeLossless, decodeLosslessStream } from "kino-web-sdk/learned";
import { displayLearned, displayLearnedNative, serveLearned } from "kino-web-sdk/display-learned";
import { oracle } from "../scripts/knl3/oracle.mjs";
import { checksum } from "../src/knl3-core.js";

const read = file => readFileSync(new URL("../../tests/vectors/web/" + file, import.meta.url));
const file = read("knl3_67x47.kino"), expected = read("knl1_67x47.rgba");
const view = { width: 67, height: 47 };

test("KNL3 concurrent worker messages compile asynchronously and return only checked pixels", async t => {
  const replies = [];
  const original = Object.getOwnPropertyDescriptor(globalThis, "self");
  t.after(() => {
    if (original) Object.defineProperty(globalThis, "self", original);
    else delete globalThis.self;
  });
  const compile = t.mock.method(WebAssembly, "compile");
  globalThis.self = { postMessage: (data, list) => replies.push(structuredClone(data, { transfer: list })) };
  serveLearned();
  await Promise.all([file, file, file.subarray(0, -1)].map(data => self.onmessage({
    data: { ...view, stream: new Blob([data]).stream() },
  })));
  assert.equal(compile.mock.callCount(), 1);
  assert.equal(replies.length, 3);
  assert.equal(replies.filter(r => r.error && !r.rgba).length, 1);
  for (const { rgba } of replies.filter(r => !r.error)) assert.deepEqual(Buffer.from(rgba), expected);
});

test("a failed shared compilation cancels every reader and permits another attempt", async t => {
  const { decodeLosslessStream: read } = await import("../src/learned.js?retry");
  const compile = t.mock.method(WebAssembly, "compile");
  compile.mock.mockImplementationOnce(async () => { throw Error("Temporary compilation failure"); });
  let cancelled = 0;
  const streams = [0, 1].map(() => new ReadableStream({ cancel() { cancelled++; } }));
  await Promise.all(streams.map(s => assert.rejects(read(s, view), /Temporary compilation failure/)));
  assert.equal(compile.mock.callCount(), 1);
  assert.equal(cancelled, 2);
  assert(streams.every(s => !s.locked));
  const image = await read(new Blob([file]).stream(), view);
  assert.deepEqual(Buffer.from(image.rgba), expected);
  assert.equal(compile.mock.callCount(), 2);
});

test("KNL3 adapters reject invalid geometry and aborted requests before any transfer", async () => {
  for (const show of [displayLearned, displayLearnedNative]) {
    for (const width of [-1, 0, 0.1, NaN, 8193]) {
      await assert.rejects(show({ ...view, width }, "/file", "/backup"), /dimensions|Invalid/);
    }
    await assert.rejects(show(view, "/file", "/backup", { signal: AbortSignal.abort() }), { name: "AbortError" });
  }
});

test("KNL3 rejects short headers, impossible plane budgets and trailing groups", () => {
  for (const header of [21, 22, 23, 24]) {
    const data = Buffer.from(file);
    data.writeUInt16LE(header, 10);
    data.writeUInt32LE(checksum(data), 16);
    assert.throws(() => decodeLossless(data), /Invalid/);
    assert.throws(() => oracle(data), /Invalid/);
  }
  const extra = Buffer.concat([file, Buffer.alloc(8)]);
  extra.writeUInt32LE(extra.length, 12);
  extra.writeUInt32LE(checksum(extra), 16);
  assert.throws(() => decodeLossless(extra), /Invalid/);
  assert.throws(() => oracle(extra), /Invalid/);
  const gray = Buffer.from(file);
  gray[8] = 3;
  gray.writeUInt16LE(1, 4);
  gray.writeUInt16LE(1, 6);
  gray.writeUInt32LE(checksum(gray), 16);
  assert.throws(() => decodeLossless(gray), /Invalid/);
  assert.throws(() => oracle(gray), /Invalid/);
});

test("KNL3 handoff matches the scalar decoder and original hidden colors", async () => {
  const stream = new ReadableStream({
    start(c) {
      for (let i = 0; i < file.length; i += 13) c.enqueue(file.subarray(i, i + 13));
      c.close();
    },
  });
  for (const image of [oracle(file), decodeLossless(file, view), await decodeLosslessStream(stream, view)]) {
    assert.deepEqual([image.width, image.height], [67, 47]);
    assert.deepEqual(Buffer.from(image.rgba), expected);
  }
  assert(!stream.locked);
});

test("KNL3 fails closed before publication on unknown formats, changed geometry or incomplete data", async () => {
  const broken = Buffer.from(file);
  broken[16] ^= 1;
  for (const input of [broken, read("knl1_67x47.kino"), file.subarray(0, -1), Buffer.concat([file, Buffer.alloc(1)])]) {
    assert.throws(() => decodeLossless(input, view));
    assert.throws(() => oracle(input));
  }
  let cancelled = false;
  const stream = new ReadableStream({
    start(c) { c.enqueue(file.subarray(0, 20)); },
    cancel() { cancelled = true; },
  });
  await assert.rejects(decodeLosslessStream(stream, { width: 67, height: 48 }));
  assert(cancelled && !stream.locked);
});
