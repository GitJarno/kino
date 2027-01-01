import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { test } from "node:test";
import { decodeParallel } from "kino-web-sdk/parallel";
import { displayParallel, displayParallelNative, displayParallelCached, serveParallel } from "kino-web-sdk/display-parallel";
import { encode } from "../scripts/knl3/encode.mjs";
import { packBands } from "../scripts/knl3/parallel.mjs";
import { repackParallel } from "../scripts/repack-parallel.mjs";
import { distribute, MODEL } from "../src/knl4-framing.js";

const width = 67, height = 47, view = { width, height };
const encoder = new WebAssembly.Module(readFileSync(new URL("../scripts/knl3/encode.wasm", import.meta.url)));
const pixels = Buffer.alloc(width * height * 4, 255);
for (let i = 0; i < pixels.length; i++) if (i % 4 !== 3) pixels[i] = (i * 13 + (i >>> 4)) & 255;
const params = Buffer.alloc(MODEL);
params.writeUInt16LE(27487, 2);
const original = encode(encoder, pixels, width, height, 1, params);
const { data, info } = repackParallel(original);

test("the documented KNL4 multi-round vector is byte reproducible", () => {
  const hash = data => createHash("sha256").update(data).digest("hex");
  const width = 257, height = 129, rgba = Buffer.alloc(4 * width * height, 255);
  for (let i = 0; i < rgba.length; i++) if (i % 4 !== 3) rgba[i] = (i * 13 + (i >>> 4)) & 255;
  const input = encode(encoder, rgba, width, height, 1, params);
  const { data, info } = repackParallel(input);
  const direct = packBands(rgba, width, height, params);
  assert.deepEqual(direct.data, data);
  assert.deepEqual(direct.cuts, info.cuts);
  assert.deepEqual(info.cuts, [0, 31, 62, 93, 129]);
  assert.equal(hash(input), "22c13b16df0b4186549af3d04680636f8889b51977e5faca215374b99c1c1eac");
  assert.equal(hash(data), "17b743437be5ade4b656d88c4ae44326da30a324bd5108497caa84b2cb9bbcf4");
  const vector = new URL("../../tests/vectors/web/knl4_257x129.kino", import.meta.url);
  if (process.env.KINO_BLESS === "1") writeFileSync(vector, data);
  const reference = readFileSync(vector);
  assert.deepEqual(reference, Buffer.from(data));
  const decoded = decodeParallel(reference, { width, height });
  assert.deepEqual(Buffer.from(decoded.rgba), rgba);
  assert.equal(hash(decoded.rgba), "bd035fb7d879fbd09957ff006f7dbd9d26f21a3e19c04bebdf6062fc5cca6c1c");
});

test("direct band packing checks the complete model, dimensions and opaque source", () => {
  for (const model of [params.subarray(1), Buffer.alloc(MODEL + 1)])
    assert.throws(() => packBands(pixels, width, height, model));
  assert.throws(() => packBands(pixels.subarray(4), width, height, params));
  assert.throws(() => packBands(Buffer.alloc(12, 255), 1, 3, params));
  const alpha = Buffer.from(pixels);
  alpha[alpha.length - 1] = 254;
  assert.throws(() => packBands(alpha, width, height, params));
});

test("parallel packaging preserves exact RGBA and checks the outer and inner frames", () => {
  assert.equal(info.profile, "KNL4");
  assert.equal(info.cuts.at(-1), height);
  const wrapped = Buffer.concat([Buffer.of(1), data]);
  assert.deepEqual(Buffer.from(decodeParallel(wrapped.subarray(1), view).rgba), pixels);
  for (const n of [0, 4, 8, 12, 16, 20, 72, 103, 5071, 5072, data.length - 1]) {
    const changed = data.slice();
    changed[n] ^= 1;
    assert.throws(() => decodeParallel(changed));
  }
  assert.throws(() => decodeParallel(data.slice(0, -1)));
  assert.throws(() => decodeParallel(Buffer.concat([data, Buffer.of(0)])));
  assert.throws(() => decodeParallel(data, { width, height: height + 1 }));
  assert.throws(() => repackParallel(data));
  assert.throws(() => repackParallel(original.slice(0, -1)));
  const other = original.slice();
  other[8] = 3;
  assert.throws(() => repackParallel(other), /three-plane/);
});

function installed(t, name, value) {
  const prior = Object.getOwnPropertyDescriptor(globalThis, name);
  t.after(() => {
    if (prior) Object.defineProperty(globalThis, name, prior);
    else delete globalThis[name];
  });
  Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
}

test("a worker reports only fully reconstructed, validated bands", async t => {
  const messages = [[], [], [], []];
  await distribute(new Blob([data]).stream(), width, height, (i, p) => messages[i].push(p));
  installed(t, "self", {});
  async function send(chunks) {
    const { promise, resolve } = Promise.withResolvers();
    self.postMessage = (data, list) => resolve(structuredClone(data, { transfer: list }));
    serveParallel();
    for (const chunk of chunks) self.onmessage({ data: chunk });
    self.onmessage({ data: null });
    return promise;
  }
  const output = [];
  for (const stream of messages) output.push(Buffer.from(await send(stream)));
  assert.deepEqual(Buffer.concat(output), pixels);
  assert.equal(await send(messages[3].slice(0, -1)), null);
});

test("cancel after EOF, concurrent calls and a failed launch cannot leak a worker group", async t => {
  const jobs = [], options = { workerURL: "/load.js" };
  const doc = { baseURI: "https://example.test/" };
  installed(t, "document", doc);
  installed(t, "fetch", async () => new Response(data));
  let end = Promise.withResolvers();
  installed(t, "Worker", class {
    constructor() {
      if (jobs.length === 6) throw Error("worker unavailable");
      jobs.push(this);
    }
    postMessage(chunk) { if (chunk === null) end.resolve(); }
    terminate() { this.closed = true; }
  });
  for (const show of [displayParallel, displayParallelNative, displayParallelCached]) {
    await assert.rejects(show(view, "/file", "/backup", { signal: AbortSignal.abort() }), { name: "AbortError" });
  }
  const controller = new AbortController();
  const first = displayParallel(view, "/file", null, { ...options, signal: controller.signal });
  await end.promise;
  assert.equal(jobs.length, 4);
  await assert.rejects(displayParallel(view, "/file", null, options), /group unavailable/);
  controller.abort();
  await assert.rejects(first, { name: "AbortError" });
  assert(jobs.every(w => w.closed));
  await assert.rejects(displayParallel(view, "/file", null, options), /worker unavailable/);
  assert(jobs.every(w => w.closed));
  jobs.length = 0;
  end = Promise.withResolvers();
  const last = displayParallel(view, "/file", null, options);
  await end.promise;
  jobs[0].onmessage({ data: null });
  await assert.rejects(last, /Band decode failed/);
  assert(jobs.every(w => w.closed));
});
