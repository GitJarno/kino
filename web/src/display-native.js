import { decodeLosslessStream } from "./lossless.js";
import { dimensions } from "./lossless-shared.js";
import { bitmap, checkTarget, fetchBody, publish, replaceImage, requireBitmap } from "./native-image.js";

/** Reserve a canvas, then replace it with a native image for CSS scaling. */
export async function displayNative(canvas, url, fallback, options = {}) {
  const { signal, priority } = options;
  const { width, height } = canvas;
  dimensions(width, height);
  try {
    signal?.throwIfAborted();
    await requireBitmap();
    checkTarget(canvas, width, height, signal);
    const body = await fetchBody(url, signal, priority);
    const image = await decodeLosslessStream(body, { width, height });
    checkTarget(canvas, width, height, signal);
    return await publish(canvas, bitmap(image), options);
  } catch (error) {
    checkTarget(canvas, width, height, signal);
    if (!fallback) throw error;
    return { element: await replaceImage(canvas, fallback, options), native: true, error };
  }
}
