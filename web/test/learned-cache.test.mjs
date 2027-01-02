// Deterministic API tests. Distinct module instances share only a synthetic
// CacheStorage. Browser persistence and compositor timing are separate checks.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { test } from "node:test";
import { readPixels, writePixels } from "../src/learned-cache.js";
import * as other from "../src/learned-cache.js?second-document";

const digest = bytes => createHash("sha256").update(bytes).digest("hex");
const image = { width: 3, height: 2, rgba: new Uint8ClampedArray([
  198, 250, 1, 0, 9, 6, 233, 1, 255, 0, 0, 127,
  0, 255, 0, 128, 0, 0, 255, 254, 44, 99, 123, 255
]) };
const hash = digest(image.rgba), read = (opts) => readPixels(hash, 3, 2, opts);

function setup(t) {
  const saved = new Map(), records = new Map();
  let requests = 0, now = 0;
  function set(key, value) {
    if (!saved.has(key)) saved.set(key, Object.getOwnPropertyDescriptor(globalThis, key));
    Object.defineProperty(globalThis, key, { configurable: true, writable: true, value });
  }
  t.after(() => {
    for (const [k, descriptor] of saved) {
      if (descriptor) Object.defineProperty(globalThis, k, descriptor);
      else delete globalThis[k];
    }
    assert.equal(requests, 0);
  });
  const storage = {
    async match(url, { cacheName }) {
      const row = records.get(cacheName + " " + url);
      if (row) return new Response(row.body, { headers: row.headers });
    },
    async open(name) {
      return { async put(url, response) {
        records.set(name + " " + url, {
          body: new Uint8Array(await response.arrayBuffer()), headers: new Headers(response.headers)
        });
      } };
    }
  };
  set("isSecureContext", true);
  set("location", { origin: "https://synthetic.invalid" });
  set("caches", storage);
  set("fetch", () => { requests++; throw Error("Unexpected network access"); });
  set("performance", Object.create(performance, { now: { value: () => now } }));
  t.mock.timers.enable({ apis: ["setTimeout"] });
  // A busy renderer can resume a promise before a due timer runs.
  const elapse = ms => { now += ms; };
  return { set, records, storage, elapse, tick(ms) { elapse(ms); t.mock.timers.tick(ms); } };
}

async function seed(t) {
  const state = setup(t);
  assert.equal(await writePixels(hash, image), true);
  const { body, headers } = state.records.values().next().value;
  return { ...state, body, headers };
}

test("a fresh module reuses exact straight RGBA, including hidden colors", async t => {
  const { records } = setup(t);
  assert.equal(await read(), null);
  const copy = image.rgba.slice();
  const put = writePixels(hash, { ...image, rgba: copy });
  copy.fill(0);
  assert.equal(await writePixels(hash, image), false); // One write in flight.
  assert.equal(await put, true);
  assert.equal(records.size, 1);
  assert.deepEqual(await other.readPixels(hash, 3, 2), image);
  const result = await read();
  result.rgba.fill(0);
  assert.deepEqual(await read(), image);
  assert.equal(await readPixels(hash, 2, 3), null);
  const stale = hash.slice(0, -1) + (hash.endsWith("0") ? "1" : "0");
  assert.equal(await readPixels(stale, 3, 2), null);
  assert.equal(await writePixels(stale, image), false);
  assert.deepEqual(await read(), image);
});

test("bounded slots evict colliding keys, size and input limits fail closed", async t => {
  const { records } = setup(t);
  const hashes = [];
  for (let i = 0; i < 64; i++) {
    const rgba = new Uint8ClampedArray([i, 1, 2, 255]), id = digest(rgba);
    hashes.push(id);
    assert(await writePixels(id, { width: 1, height: 1, rgba }));
    assert(records.size <= 4);
  }
  assert.equal(records.size, 4);
  let live = 0;
  for (const id of hashes) if (await readPixels(id, 1, 1)) live++;
  assert.equal(live, 4);
  for (const id of [null, 123, "", hash.slice(1), hash.toUpperCase(), hash + "0", hash + "\n", "z".repeat(64)]) {
    assert.equal(await readPixels(id, 3, 2), null);
    assert.equal(await writePixels(id, image), false);
  }
  for (const [width, height] of [[0, 6], [3, -2], [1.5, 4], ["3", 2], [8193, 1], [1, 8193], [1024, 769]]) {
    assert.equal(await readPixels(hash, width, height), null);
    assert.equal(await writePixels(hash, { ...image, width, height }), false);
  }
  assert.equal(await writePixels(hash, null), false);
  assert.equal(await writePixels(hash, { ...image, rgba: new Uint8Array(image.rgba) }), false);
  assert.equal(await writePixels(hash, { ...image, rgba: image.rgba.subarray(1) }), false);
  for (const [width, height] of [[8192, 1], [1, 8192], [1024, 768]]) {
    const rgba = new Uint8ClampedArray(width * height * 4);
    assert(await writePixels(digest(rgba), { width, height, rgba }));
    assert.deepEqual(await readPixels(digest(rgba), width, height), { width, height, rgba });
  }
});

test("reject invalid identity and oversize dimensions before touching storage", async t => {
  const { storage } = setup(t);
  let accesses = 0;
  Object.defineProperty(globalThis, "caches", { get() { accesses++; return storage; } });
  for (const [width, height] of [[8193, 1], [1, 8193], [1024, 769]]) {
    const rgba = new Uint8ClampedArray(width * height * 4);
    const id = digest(rgba);
    assert.equal(await writePixels(id, { width, height, rgba }), false);
    assert.equal(await readPixels(id, width, height), null);
  }
  assert.equal(await readPixels(hash.toUpperCase(), 3, 2), null);
  assert.equal(accesses, 0);
});

test("bounded streaming read requires EOF, exact metadata, length and SHA-256", async t => {
  const { storage, body, headers } = await seed(t);
  headers.set("Content-Length", String(body.length));
  const corrupt = body.slice();
  corrupt[0] ^= 1;
  for (const chunks of [
    [], [body.subarray(1)], [new Uint8Array(body.length + 1)], [body, body.subarray(0, 1)],
    [corrupt], [new Uint8Array(0), body], ["unexpected chunk"]
  ]) {
    storage.match = async () => new Response(new ReadableStream({ start(c) {
      for (const chunk of chunks) c.enqueue(chunk);
      c.close();
    } }), { headers });
    assert.equal(await read(), null);
  }
  storage.match = async () => new Response(new ReadableStream({ start(c) {
    for (const byte of body) c.enqueue(Uint8Array.of(byte));
    c.close();
  } }), { headers });
  assert.deepEqual(await read(), image);
  for (const response of [
    new Response(null, { headers }), new Response(body), new Response(body, { status: 206, headers }),
    new Response(body, { headers: { "X-Kino-Pixels": "old-profile" } }),
    new Response(new ReadableStream({ pull(c) { c.error(Error("broken read")); } }), { headers })
  ]) {
    storage.match = async () => response;
    assert.equal(await read(), null);
  }
});

test("denied storage, unavailable crypto and quota failures are ordinary misses", async t => {
  const { set, storage } = await seed(t);
  const cryptoAPI = globalThis.crypto;
  for (const [key, missing] of [["caches", undefined], ["isSecureContext", false], ["crypto", undefined],
    ["crypto", { subtle: { async digest() { throw Error("disabled"); } } }]]) {
    const old = globalThis[key];
    set(key, missing);
    assert.equal(await read(), null);
    assert.equal(await writePixels(hash, image), false);
    set(key, old);
  }
  assert.equal(globalThis.crypto, cryptoAPI);
  Object.defineProperty(globalThis, "caches", { get() { throw new DOMException("denied", "SecurityError"); } });
  assert.equal(await read(), null);
  assert.equal(await writePixels(hash, image), false);
  set("caches", {
    async match() { throw Error("denied"); },
    async open() { return { async put() { throw new DOMException("full", "QuotaExceededError"); } }; }
  });
  assert.equal(await read(), null);
  assert.equal(await writePixels(hash, image), false);
  set("caches", storage);
  assert.deepEqual(await read(), image);
});

test("stalled matches hit a soft deadline and orphaned work remains bounded", async t => {
  const { storage, body, headers } = await seed(t);
  const normal = storage.match;
  const pending = [];
  storage.match = () => {
    const task = Promise.withResolvers();
    pending.push(task);
    return task.promise;
  };
  for (const timeoutMs of [0, -1, NaN, Infinity]) assert.equal(await read({ timeoutMs }), null);
  const first = read(), second = read();
  t.mock.timers.tick(32);
  assert.deepEqual(await Promise.all([first, second]), [null, null]);
  assert.equal(await read(), null);
  assert.equal(pending.length, 2);
  let cancelled = 0;
  for (const request of pending) request.resolve(new Response(new ReadableStream({
    start(c) { c.enqueue(body); }, cancel() { cancelled++; }
  }), { headers }));
  await Promise.resolve();
  assert.equal(cancelled, 2);
  storage.match = normal;
  assert.deepEqual(await read(), image);
});

test("deadline and explicit abort cancel a pending body read", async t => {
  const { storage, headers, body } = await seed(t);
  for (const abort of [true, false]) {
    const signal = new AbortController(), started = Promise.withResolvers();
    let cancelled = 0;
    storage.match = async () => new Response(new ReadableStream({
      // A complete payload without EOF is still unverified.
      start(c) { if (!abort) c.enqueue(body); },
      pull() { started.resolve(); },
      cancel() { cancelled++; return Promise.reject(Error("cancel refused")); }
    }, { highWaterMark: 0 }), { headers });
    const waiting = read({ signal: signal.signal, timeoutMs: 8 });
    await started.promise;
    if (abort) {
      signal.abort(Error("navigation"));
      await assert.rejects(waiting, /navigation/);
      await assert.rejects(read({ signal: signal.signal }), /navigation/);
    } else {
      t.mock.timers.tick(8);
      assert.equal(await waiting, null);
    }
    assert.equal(cancelled, 1);
  }
});

test("a delayed matching response can still be verified before the lookup timer fires", async t => {
  const { storage, headers, body, elapse } = await seed(t);
  let lookups = 0;
  storage.match = async () => {
    lookups++;
    elapse(42);
    return new Response(body, { headers });
  };
  assert.deepEqual(await read(), image);
  assert.equal(await read({ timeoutMs: 32 }), null);
  body[0] ^= 1;
  assert.equal(await read(), null);
  headers.set("X-Kino-Pixels", "stale");
  body[0] ^= 1;
  assert.equal(await read(), null);
  assert.equal(lookups, 4);
});

test("abort during lookup discards a late matching response without reading it", async t => {
  const { storage, headers } = await seed(t);
  const controller = new AbortController(), match = Promise.withResolvers();
  storage.match = () => match.promise;
  const pending = read({ signal: controller.signal });
  controller.abort(Error("navigation"));
  await assert.rejects(pending, error => error === controller.signal.reason);
  let pulls = 0, cancels = 0;
  match.resolve(new Response(new ReadableStream({
    pull() { pulls++; },
    cancel() { cancels++; }
  }, { highWaterMark: 0 }), { headers }));
  await Promise.resolve();
  assert.deepEqual([pulls, cancels], [0, 1]);
});

test("a matching body may take more than 32 ms for a chunk or EOF", async t => {
  const { storage, headers, body, tick } = await seed(t);
  for (const waitForEof of [false, true]) {
    const started = Promise.withResolvers();
    storage.match = async () => new Response(new ReadableStream({
      start(c) { if (waitForEof) c.enqueue(body); },
      pull(c) { started.resolve(c); }
    }, { highWaterMark: 0 }), { headers });
    const pending = read();
    const controller = await started.promise;
    tick(56);
    if (!waitForEof) controller.enqueue(body);
    controller.close();
    assert.deepEqual(await pending, image);
  }
});

test("the 96 ms total includes lookup time and can still be aborted after 32 ms", async t => {
  const { storage, headers, tick } = await seed(t);
  for (const abort of [true, false]) {
    const started = Promise.withResolvers(), match = Promise.withResolvers();
    let cancelled = 0;
    storage.match = () => match.promise;
    const controller = new AbortController();
    const pending = read({ signal: controller.signal });
    tick(25);
    match.resolve(new Response(new ReadableStream({
      pull() { started.resolve(); },
      cancel() { cancelled++; }
    }, { highWaterMark: 0 }), { headers }));
    await started.promise;
    tick(70);
    assert.equal(cancelled, 0);
    if (abort) {
      controller.abort(Error("navigation"));
      await assert.rejects(pending, error => error === controller.signal.reason);
    } else {
      tick(1);
      assert.equal(await pending, null);
    }
    assert.equal(cancelled, 1);
  }
});

test("digest must finish before abort or the total deadline, even when timers are delayed", async t => {
  const { set, elapse, tick } = await seed(t);
  const actual = Buffer.from(hash, "hex");
  for (const end of ["success", "abort", "timeout"]) {
    const started = Promise.withResolvers(), delayed = Promise.withResolvers();
    const controller = new AbortController();
    set("crypto", { subtle: { digest() { started.resolve(); return delayed.promise; } } });
    const pending = read({ signal: controller.signal });
    await started.promise;
    tick(95);
    if (end === "success") {
      delayed.resolve(actual);
      assert.deepEqual(await pending, image);
      continue;
    }
    if (end === "abort") {
      controller.abort(Error("navigation"));
      await assert.rejects(pending, error => error === controller.signal.reason);
    } else {
      tick(1);
      assert.equal(await pending, null);
    }
    delayed.resolve(actual);
    await Promise.resolve();
  }
  set("crypto", { subtle: { async digest() { elapse(96); return actual; } } });
  assert.equal(await read(), null);
});

test("large writes require opt-in and occupy two bounded slots, with the home committed last", async t => {
  const { records } = setup(t);
  const wide = { wideCache: true };
  for (const [width, height] of [[1024, 769], [2048, 768]]) {
    records.clear();
    const rgba = new Uint8ClampedArray(width * height * 4);
    rgba[0] = 27;
    rgba[rgba.length - 1] = 42;
    const id = digest(rgba), home = parseInt(id[0], 16) % 4;
    for (const wideCache of [undefined, false, 1, "true"]) {
      assert.equal(await writePixels(id, { width, height, rgba }, { wideCache }), false);
    }
    assert.equal(records.size, 0);
    assert(await writePixels(id, { width, height, rgba }, wide));
    assert.deepEqual([...records.keys()].map(k => Number(k.at(-1))), [home ^ 1, home]);
    const [tail, head] = records.values();
    assert.equal(head.body.length, 3 * 1024 * 1024);
    assert.equal(tail.body.length, rgba.length - head.body.length);
    assert.equal(await readPixels(id, width, height), null);
    assert.equal(digest((await other.readPixels(id, width, height, wide)).rgba), id);
  }
  const n = new Uint8ClampedArray(2048 * 769 * 4);
  assert.equal(await writePixels(digest(n), { width: 2048, height: 769, rgba: n }, wide), false);
  assert.equal(await readPixels(digest(n), 2048, 769, wide), null);
});

test("both halves require complete metadata, exact boundaries and one trusted digest", async t => {
  const { records } = setup(t);
  const width = 1024, height = 769, rgba = new Uint8ClampedArray(width * height * 4);
  const id = digest(rgba), wide = { wideCache: true };
  const lookup = () => readPixels(id, width, height, wide);
  assert(await writePixels(id, { width, height, rgba }, wide));
  const parts = [...records];
  for (const [key, record] of parts) {
    // An ordinary miss can return while its sibling is still unwinding.
    const miss = async () => {
      assert.equal(await lookup(), null);
      await new Promise(resolve => setImmediate(resolve));
    };
    records.delete(key);
    await miss();
    records.set(key, record);
    const tag = record.headers.get("X-Kino-Pixels");
    record.headers.set("X-Kino-Pixels", "old");
    await miss();
    record.headers.set("X-Kino-Pixels", tag);
    const body = record.body;
    record.body = body.subarray(1);
    await miss();
    record.body = body;
    record.body[0] ^= 1;
    await miss();
    record.body[0] ^= 1;
    assert.equal(digest((await lookup()).rgba), id);
  }
  // An incorrectly split stream can have the correct concatenated hash.
  const [[, tail], [, head]] = parts;
  head.body = head.body.subarray(1);
  tail.body = new Uint8Array(tail.body.length + 1);
  assert.equal(await lookup(), null);
});

test("a small image can evict one part without exposing the other part", async t => {
  const { records } = setup(t);
  const width = 1024, height = 769, rgba = new Uint8ClampedArray(width * height * 4);
  const id = digest(rgba), opts = { wideCache: true }, home = parseInt(id[0], 16) % 4;
  assert(await writePixels(id, { width, height, rgba }, opts));
  const small = new Uint8ClampedArray([0, 0, 0, 255]);
  // Fill the partner slot using the original single-slot writer.
  for (let i = 0; i < 256; i++) {
    small[0] = i;
    const key = digest(small);
    if (parseInt(key[0], 16) % 4 !== (home ^ 1)) continue;
    const item = { width: 1, height: 1, rgba: small };
    assert(await other.writePixels(key, item));
    assert.equal(records.size, 2);
    assert.equal(await readPixels(id, width, height, opts), null);
    assert.deepEqual(await other.readPixels(key, 1, 1, opts), item);
    return;
  }
  assert.fail("no colliding one-pixel fixture");
});

test("a large lookup shares the deadline and both read credits with ordinary reads", async t => {
  const { storage, tick } = await seed(t);
  const original = storage.match;
  const waiting = [Promise.withResolvers(), Promise.withResolvers()];
  let calls = 0;
  storage.match = () => waiting[calls++].promise;
  const pending = readPixels(hash, 1024, 769, { wideCache: true });
  assert.equal(await read(), null);
  assert.equal(calls, 2);
  tick(32);
  assert.equal(await pending, null);
  waiting[0].resolve();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(await read(), null);
  assert.equal(calls, 2);
  waiting[1].resolve();
  await new Promise(resolve => setImmediate(resolve));
  storage.match = original;
  assert.deepEqual(await read(), image);
});
