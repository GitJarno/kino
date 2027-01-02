// Shared atomic presentation for KNL3 and KNL4. Each profile supplies
// its own stream receiver, with optional verified public pixel caching.
import { bitmap, checkTarget, publish, replaceImage, requireBitmap } from "./native-image.js";
import { dimensions } from "./lossless-shared.js";
import { readPixels, writePixels } from "./learned-cache.js";

async function show(canvas, src, fallback, options, paint, preflight, load) {
  const { width, height } = canvas;
  dimensions(width, height);
  options.signal?.throwIfAborted();
  try {
    if (preflight) await preflight();
    checkTarget(canvas, width, height, options.signal);
    const image = await load(src, width, height, options);
    checkTarget(canvas, width, height, options.signal);
    return await paint(canvas, image, options);
  } catch (error) {
    checkTarget(canvas, width, height, options.signal);
    if (!fallback) throw error;
    return { element: await replaceImage(canvas, fallback, options), native: true, error };
  }
}

export function showCanvas(receive, canvas, src, fallback, options) {
  return show(canvas, src, fallback, options, (target, { rgba, width, height }) => {
    const ctx = target.getContext("2d", { colorSpace: "srgb" });
    ctx.putImageData(new ImageData(rgba, width, height), 0, 0);
    return { element: target, native: false };
  }, null, receive);
}

// Use native image resampling and object-fit for a CSS-scaled image.
export function showNative(receive, canvas, src, fallback, options) {
  return show(canvas, src, fallback, options, (target, image, opts) =>
    publish(target, bitmap(image), opts), requireBitmap, receive);
}

// Explicit opt-in for a public, immutable image. The expected raw pixel
// digest belongs in the trusted page, independently of both response bodies.
export function showCached(receive, canvas, src, fallback, options) {
  const { rgbaSha256, signal, wideCache } = options;
  let hit, readMs;
  async function load(url, width, height, opts) {
    const start = performance.now();
    const saved = await readPixels(rgbaSha256, width, height, { signal, wideCache });
    readMs = performance.now() - start;
    hit = !!saved;
    return saved ?? receive(url, width, height, opts);
  }
  async function paint(target, image, opts) {
    const result = await publish(target, bitmap(image), opts);
    // Neither wait for storage before paint nor hold RGBA in a potentially
    // suspended document's animation-frame queue.
    const stored = hit ? null : new Promise(resolve => {
      setTimeout(() => resolve(signal?.aborted ? false : writePixels(rgbaSha256, image, { wideCache })), 0);
    });
    return { ...result, hit, readMs, stored };
  }
  return show(canvas, src, fallback, options, paint, requireBitmap, load);
}
