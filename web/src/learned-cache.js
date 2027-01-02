// Opt in only for immutable public assets. Pass the SHA-256 of straight
// sRGB RGBA8 from trusted page metadata, never from a cached response.
const cacheName = "kino-knl-pixels", header = "X-Kino-Pixels";
const slotBytes = 3 * 1024 * 1024;
let reading = 0, writing = false;

function entry(hash, width, height, wideCache) {
  if (typeof hash !== "string" || !/^[0-9a-f]{64}$/.test(hash) ||
      !Number.isInteger(width) || !Number.isInteger(height) ||
      width < 1 || height < 1 || width > 8192 || height > 8192 ||
      width * height * 4 > (wideCache === true ? 2 : 1) * slotBytes) return;
  try {
    if (!globalThis.isSecureContext || !globalThis.crypto?.subtle) return;
    const storage = globalThis.caches;
    if (!storage) return;
    const size = width * height * 4, home = parseInt(hash[0], 16) % 4;
    const id = width + "/" + height + "/" + hash;
    // Keep the original four keys and the exact single-slot representation.
    // Flip the low bit for part 1. This keeps {0,1} and {2,3} independent
    // while preserving the original home slot even for odd hashes.
    const parts = Array.from({ length: size > slotBytes ? 2 : 1 }, (_, i) => ({
      url: location.origin + "/.kino-pixels/" + (home ^ i),
      id: (size > slotBytes ? "knl3-srgba8-v2/" + i + "/" : "knl3-srgba8-v1/") + id,
      start: i * slotBytes, end: Math.min(size, (i + 1) * slotBytes)
    }));
    return { storage, size, parts };
  } catch { /* Storage access may itself be denied. */ }
}

async function verified(hash, bytes) {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(digest, b => b.toString(16).padStart(2, "0")).join("") === hash;
}

// Return a miss for unavailable, stale, malformed or slow storage. Caller
// cancellation is still an abort. No fetch, worker, or service worker here.
export async function readPixels(hash, width, height, { signal, timeoutMs, wideCache } = {}) {
  signal?.throwIfAborted();
  const key = entry(hash, width, height, wideCache);
  const lookupMs = timeoutMs === undefined ? 32 : timeoutMs;
  if (!key || reading + key.parts.length > 2 || !Number.isFinite(lookupMs) || lookupMs <= 0) return null;
  const readers = [], cancellations = [];
  let stopped = false, stop, timer;
  const start = performance.now(), matchBy = start + lookupMs, deadline = start + (timeoutMs ?? 96);
  const expired = () => stopped || performance.now() >= deadline;
  function cancel() {
    readers.forEach((reader, i) => {
      if (!reader) return;
      readers[i] = null;
      try { cancellations.push(reader.cancel().catch(() => {})); } catch {}
    });
  }
  const interrupted = new Promise(resolve => {
    stop = () => {
      stopped = true;
      resolve(null);
      cancel(); // Also close any response which arrived after an earlier stop.
    };
    timer = setTimeout(stop, lookupMs);
    signal?.addEventListener("abort", stop, { once: true });
  });

  // One failure wakes the caller immediately. Still wait for the other
  // operation before returning its credit, even when it rejects or is late.
  async function both(task) {
    await Promise.all(key.parts.map(async (part, i) => {
      try { if (await task(part, i)) return; } catch {}
      stop();
    }));
  }

  async function lookup() {
    reading += key.parts.length;
    try {
      function accept(response, i) {
        readers[i] = response?.body?.getReader();
        return readers[i] && !expired() && response.status === 200 &&
          response.headers.get(header) === key.parts[i].id;
      }
      if (key.parts.length === 1) {
        // Preserve the single-slot soft lookup timer. A delayed matching
        // response can still arrive before its timer runs.
        if (!accept(await key.storage.match(key.parts[0].url, { cacheName }), 0)) return null;
      } else {
        await both(async (part, i) => accept(await key.storage.match(part.url, { cacheName }), i));
        if (expired() || performance.now() >= matchBy) return null;
      }
      // Only a full set of matching headers earns the remaining time.
      if (timeoutMs === undefined) {
        clearTimeout(timer);
        timer = setTimeout(stop, Math.ceil(deadline - performance.now()));
      }
      const rgba = new Uint8ClampedArray(key.size);
      await both(async ({ start, end }, i) => {
        const reader = readers[i];
        let offset = start;
        for (;;) {
          const { done, value } = await reader.read();
          if (expired()) return false;
          if (done) break;
          // Neither Content-Length nor the end of one part can shift a boundary.
          if (!(value instanceof Uint8Array) || !value.length || value.length > end - offset) return false;
          rgba.set(value, offset);
          offset += value.length;
        }
        reader.releaseLock();
        readers[i] = null;
        return offset === end;
      });
      if (!expired() && await verified(hash, rgba) && !expired()) return { rgba, width, height };
    } catch { /* Fall through to the validated cold path. */ }
    finally {
      cancel();
      if (key.parts.length > 1 && cancellations.length) await Promise.all(cancellations);
      reading -= key.parts.length;
    }
    return null;
  }

  try {
    const result = await Promise.race([lookup(), interrupted]);
    signal?.throwIfAborted();
    return result;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", stop);
  }
}

// Drop competing writes. A put may fail or a different page may overwrite
// either slot. For a large entry write the tail first, then the home slot.
// The pair is never assumed atomic. Always verify the full private snapshot.
export async function writePixels(hash, image, { wideCache } = {}) {
  const { rgba, width, height } = image ?? {};
  const key = entry(hash, width, height, wideCache);
  if (!key || writing || !(rgba instanceof Uint8ClampedArray) || rgba.length !== key.size) return false;
  writing = true;
  try {
    const bytes = new Uint8Array(rgba);
    if (!await verified(hash, bytes)) return false;
    const cache = await key.storage.open(cacheName);
    for (let i = key.parts.length - 1; i >= 0; i--) {
      const part = key.parts[i];
      await cache.put(part.url, new Response(bytes.subarray(part.start, part.end), { headers: {
        [header]: part.id, "Content-Type": "application/octet-stream", "X-Content-Type-Options": "nosniff"
      } }));
    }
    return true;
  } catch {
    return false;
  } finally { writing = false; }
}
