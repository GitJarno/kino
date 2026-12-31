// Opt in only for immutable public assets. Pass the SHA-256 of straight
// sRGB RGBA8 from trusted page metadata, never from a cached response.
const cacheName = "kino-knl-pixels", header = "X-Kino-Pixels";
let reading = 0, writing = false;

function entry(hash, width, height) {
  if (typeof hash !== "string" || !/^[0-9a-f]{64}$/.test(hash) ||
      !Number.isInteger(width) || !Number.isInteger(height) ||
      width < 1 || height < 1 || width > 8192 || height > 8192 ||
      width * height > 786432) return;
  // Four replaceable slots, each at most 3 MiB. A collision is a miss.
  try {
    if (!globalThis.isSecureContext || !globalThis.crypto?.subtle) return;
    const storage = globalThis.caches;
    if (storage) return { storage, size: width * height * 4,
      url: location.origin + "/.kino-pixels/" + (parseInt(hash[0], 16) % 4),
      id: "knl3-srgba8-v1/" + width + "/" + height + "/" + hash };
  } catch { /* Storage access may itself be denied. */ }
}

async function verified(hash, bytes) {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(digest, b => b.toString(16).padStart(2, "0")).join("") === hash;
}

// Return a miss for unavailable, stale, malformed or slow storage. Caller
// cancellation is still an abort. No fetch, worker, or service worker here.
export async function readPixels(hash, width, height, { signal, timeoutMs } = {}) {
  signal?.throwIfAborted();
  const key = entry(hash, width, height);
  const lookupMs = timeoutMs === undefined ? 32 : timeoutMs;
  if (!key || reading >= 2 || !Number.isFinite(lookupMs) || lookupMs <= 0) return null;
  let reader, stopped = false, stop, timer;
  const searchStart = performance.now();
  const deadline = searchStart + (timeoutMs ?? 96);
  const expired = () => stopped || performance.now() >= deadline;
  function cancel() {
    reader?.cancel().catch(() => {});
    reader = null;
  }
  const interrupted = new Promise(resolve => {
    stop = () => {
      stopped = true;
      resolve(null);
      cancel();
    };
    timer = setTimeout(stop, lookupMs);
    signal?.addEventListener("abort", stop, { once: true });
  });

  async function lookup() {
    // Match and digest cannot be cancelled. Charge a slot until they settle
    // even if the caller has moved on, bounding abandoned work per document.
    reading++;
    try {
      const response = await key.storage.match(key.url, { cacheName });
      reader = response?.body?.getReader();
      if (!reader || expired() || response.status !== 200 || response.headers.get(header) !== key.id) return null;
      // Matching metadata earns the remainder of 96 ms total, including
      // lookup time. Never revive a fired timer or extend a caller's limit.
      if (timeoutMs === undefined) {
        clearTimeout(timer);
        timer = setTimeout(stop, Math.ceil(deadline - performance.now()));
      }
      const rgba = new Uint8ClampedArray(key.size);
      let offset = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (expired()) return null;
        if (done) break;
        // Never allocate based on a response length or accept trailing data.
        if (!(value instanceof Uint8Array) || !value.length || value.length > key.size - offset) return null;
        rgba.set(value, offset);
        offset += value.length;
      }
      reader.releaseLock();
      reader = null;
      if (offset === key.size && await verified(hash, rgba) && !expired()) return { rgba, width, height };
    } catch { /* Fall through to the validated cold path. */ }
    finally { reading--; cancel(); }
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

// Schedule after successful presentation. Never await storage on the paint
// path. Drop competing writes instead of queuing unbounded pixel buffers.
export async function writePixels(hash, image) {
  const { rgba, width, height } = image ?? {};
  const key = entry(hash, width, height);
  if (!key || writing || !(rgba instanceof Uint8ClampedArray) || rgba.length !== key.size) return false;
  writing = true;
  try {
    const bytes = new Uint8Array(rgba); // Keep the hashed snapshot private across awaits.
    if (!await verified(hash, bytes)) return false;
    const cache = await key.storage.open(cacheName);
    await cache.put(key.url, new Response(bytes, { headers: {
      [header]: key.id, "Content-Type": "application/octet-stream", "X-Content-Type-Options": "nosniff"
    } }));
    return true;
  } catch {
    return false;
  } finally { writing = false; }
}
