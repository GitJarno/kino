import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { heroMetadata, heroShaders } from "../scripts/build-hero.mjs";
import { checkMetadata, parseHero, receiveHero } from "../src/hero-input.js";
import { showHero } from "../src/hero-render.js";

const sha = data => createHash("sha256").update(data).digest("hex");
const bytes = Uint8Array.from({ length: 64 }, (_, i) => i);
const meta = { width: 2560, height: 1920, prefix: 32, bytes: 64, sha256: sha(bytes),
  prefixSha256: sha(bytes.subarray(0, 32)) };

test("the public film profile is bounded and rejects other SDK profiles", () => {
  checkMetadata(meta);
  for (const patch of [{ width: 2561 }, { width: 1.5 }, { height: 0 }, { height: 1921 },
    { bytes: 1048577 }, { prefix: 31 }, { prefix: 64 }, { sha256: "a" }, { prefixSha256: "G".repeat(64) }])
    assert.throws(() => checkMetadata({ ...meta, ...patch }));
  assert.throws(() => parseHero(bytes.subarray(0, 63), meta));
  const other = readFileSync(new URL("../../tests/vectors/u3_64x48.kino", import.meta.url));
  assert.throws(() => heroMetadata(other));
});

test("specialized shaders share tile width and avoid a second scratch tile and preview surface", () => {
  const { shaders, common, rest, preview } = heroShaders();
  assert.deepEqual(Object.keys(shaders), [...common, ...rest, "head"]);
  assert.equal(new Set(Object.keys(shaders)).size, 16);
  assert(!shaders.wave.includes("TILEWIDTH") && !shaders["sf:16:1"].includes("YL["));
  assert.equal(shaders.wave.split("u.q0").length - 1, 4);
  assert(!preview.includes("storage") && !preview.includes("@compute"));
  assert(preview.includes("@fragment") && preview.includes("textureSampleLevel") && preview.includes("dith(id)"));
});

function response(chunks, extra = {}) {
  return new Response(new ReadableStream({
    start(c) { for (const part of chunks) c.enqueue(part); c.close(); }
  }), { headers: { "content-length": "64", ...extra } });
}

test("prefix authentication completes on its own while the last bytes are held", async t => {
  const tail = Promise.withResolvers(), ready = Promise.withResolvers();
  const controller = new AbortController();
  t.mock.method(globalThis, "fetch", async (url, opts) => {
    assert.equal(url, "/scene.kino");
    assert.equal(opts.redirect, "error");
    assert.equal(opts.signal, controller.signal);
    return new Response(new ReadableStream({ async start(c) {
      c.enqueue(bytes.slice(0, 7));
      c.enqueue(bytes.slice(7, 37));
      await tail.promise;
      c.enqueue(bytes.slice(37));
      c.close();
    } }), { headers: { "content-length": "64" } });
  });
  const progress = {};
  const result = receiveHero("/scene.kino", meta, controller.signal, ready.resolve, progress);
  const first = await ready.promise;
  assert.deepEqual(first, bytes.slice(0, 32));
  assert.equal(progress.remaining, 27);
  tail.resolve();
  assert.deepEqual(await result, bytes);
  assert.equal(progress.remaining, 0);
});

test("reject invalid bodies and modified prefix or tail independently", async t => {
  let serve;
  t.mock.method(globalThis, "fetch", async () => serve());
  const read = (signal = new AbortController().signal, cb) => receiveHero("/image", meta, signal, cb, {});
  for (serve of [() => new Response(null, { status: 404 }), () => response([bytes], { "content-length": "63" }),
    () => response([bytes], { "content-encoding": "br" }), () => response([bytes.slice(0, 63)]),
    () => response([bytes, bytes.subarray(0, 1)]), () => response([new Uint8Array()])])
    await assert.rejects(read());
  for (const i of [1, 60]) {
    const changed = bytes.slice();
    changed[i]++;
    serve = () => response([changed]);
    const preview = Promise.withResolvers();
    const prefix = i === 1 ? assert.rejects(preview.promise) : preview.promise;
    await assert.rejects(read(undefined, preview.resolve));
    if (i !== 1) assert.deepEqual(await prefix, bytes.slice(0, 32));
    else await prefix;
  }
  serve = () => response([bytes]);
  await assert.rejects(read(AbortSignal.abort()), { name: "AbortError" });
});

test("an aborted or stale canvas cannot start rendering or replace its target", async t => {
  const get = t.mock.method(globalThis, "fetch", () => { throw Error("unexpected network"); });
  await assert.rejects(showHero({ width: 2560, height: 1920 }, meta, null, { signal: AbortSignal.abort() }),
    { name: "AbortError" });
  await assert.rejects(showHero({ width: 1440, height: 1920 }, meta, null), /Canvas size changed/);
  assert.equal(get.mock.calls.length, 0);
});

test("the prestarted stream still authenticates both sections without refetch", async t => {
  const get = t.mock.method(globalThis, "fetch", () => { throw Error("duplicate request"); });
  const read = (part, partial) => receiveHero("/image", {
    ...meta, response: Promise.resolve(response([part])) }, new AbortController().signal, partial, {});
  const prefix = Promise.withResolvers();
  assert.deepEqual(await read(bytes, prefix.resolve), bytes);
  assert.deepEqual(await prefix.promise, bytes.subarray(0, 32));
  const wrong = bytes.slice();
  wrong[0] ^= 1;
  const bad = Promise.withResolvers();
  const rejected = assert.rejects(bad.promise);
  await assert.rejects(read(wrong, bad.resolve));
  await rejected;
  assert.equal(get.mock.calls.length, 0);
});
