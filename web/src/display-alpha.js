import { toWebPStream } from "./alpha.js";
import { dimensions } from "./alpha-mask.js";
import { checkTarget, fetchBody, publish, replaceImage } from "./native-image.js";

/** Request a KNA1 image or display its original WebP if anything fails. */
export async function displayAlpha(canvas, url, fallback, options = {}) {
  const { signal, priority } = options;
  const { width, height } = canvas;
  dimensions(width, height);
  try {
    const body = await fetchBody(url, signal, priority);
    const webp = await toWebPStream(body, { width, height });
    checkTarget(canvas, width, height, signal);
    const blob = new Blob([webp], { type: "image/webp" });
    return await publish(canvas, blob, options);
  } catch (error) {
    checkTarget(canvas, width, height, signal);
    if (!fallback) throw error;
    return { element: await replaceImage(canvas, fallback, options), native: true, error };
  }
}
