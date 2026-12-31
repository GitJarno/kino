import { decodeLosslessStream } from "./lossless.js";
import { dimensions } from "./lossless-shared.js";
import { checkTarget, fetchBody, replaceImage } from "./native-image.js";

/**
 * Render one same-sized KNL1 asset, falling back to a native image on errors.
 * Reserve the final intrinsic size and accessible name on the canvas in HTML.
 * An aborted request never replaces a newer image or triggers a second load.
 */
export async function displayLossless(canvas, src, fallback, { signal, priority = "auto" } = {}) {
  const width = canvas.width, height = canvas.height;
  dimensions(width, height);
  try {
    const body = await fetchBody(src, signal, priority);
    const image = await decodeLosslessStream(body, { width, height });
    checkTarget(canvas, width, height, signal);
    const ctx = canvas.getContext("2d", { colorSpace: "srgb" });
    ctx.putImageData(new ImageData(image.rgba, width, height), 0, 0);
    return { element: canvas, native: false };
  } catch (error) {
    checkTarget(canvas, width, height, signal);
    if (!fallback) throw error;
    const img = await replaceImage(canvas, fallback, { signal, priority });
    return { element: img, native: true, error };
  }
}
