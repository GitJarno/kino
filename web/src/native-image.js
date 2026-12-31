// Feed straight RGBA to the browser's image renderer. A top-down in-memory
// DIB avoids PNG compression, extra downloads and canvas downsampling.
// The bit fields describe the exact byte order, including straight alpha.
import { dimensions } from "./lossless-shared.js";

export function checkTarget(target, width, height, signal) {
  signal?.throwIfAborted();
  if (target.width !== width || target.height !== height) throw Error("Canvas size changed");
}

export async function fetchBody(src, signal, priority) {
  signal?.throwIfAborted();
  const { ok, body } = await fetch(src, { signal, priority });
  if (ok && body) return body;
  body?.cancel().catch(() => {});
  throw Error("Kino download failed");
}

export function bitmap({ width, height, rgba }) {
  dimensions(width, height);
  if (!(rgba instanceof Uint8ClampedArray) || rgba.length !== width * height * 4)
    throw Error("Invalid bitmap data");
  const header = new DataView(new ArrayBuffer(122));
  header.setUint16(0, 0x4d42, true);
  header.setUint32(2, 122 + rgba.length, true);
  header.setUint32(10, 122, true);
  header.setUint32(14, 108, true);
  header.setInt32(18, width, true);
  header.setInt32(22, -height, true);
  header.setUint16(26, 1, true);
  header.setUint16(28, 32, true);
  header.setUint32(30, 3, true);
  header.setUint32(34, rgba.length, true);
  for (let i = 0; i < 4; i++) header.setUint32(54 + 4 * i, 255 << (8 * i), true);
  header.setUint32(70, 0x73524742, true);
  return new Blob([header, rgba], { type: "image/bmp" });
}

// An image decoder may accept BMP while ignoring its channel masks.
// Validate color, row order and partial transparency once per document.
let supported;
async function probe() {
  // At one-third opacity, straight green 60 goes to 20 and back exactly.
  // A mistaken premultiplied interpretation would instead read back 180.
  const rgba = new Uint8ClampedArray([255, 0, 0, 255, 0, 60, 0, 85, 0, 0, 255, 255, 0, 0, 0, 0]);
  const url = URL.createObjectURL(bitmap({ width: 2, height: 2, rgba }));
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 2;
    const ctx = canvas.getContext("2d", { colorSpace: "srgb" });
    ctx.drawImage(img, 0, 0);
    const data = ctx.getImageData(0, 0, 2, 2).data;
    return rgba.every((v, i) => data[i] === v);
  } finally { URL.revokeObjectURL(url); }
}

export async function requireBitmap() {
  supported ??= probe().catch(() => false);
  if (!await supported) throw Error("Unsupported RGBA bitmap");
}

export async function replaceImage(target, source, { signal, priority = "auto" } = {}) {
  signal?.throwIfAborted();
  const { width, height } = target;
  const img = new Image(width, height);
  for (const attr of target.attributes) {
    if (/^(class$|style$|id$|role$|title$|elementtiming$|decoding$|aria-|data-)/.test(attr.name))
      img.setAttribute(attr.name, attr.value);
  }
  img.alt = target.getAttribute("aria-label") ?? "";
  img.fetchPriority = priority;
  let cancel;
  try {
    img.src = source;
    const pending = img.decode();
    // Removing src can leave decode() pending indefinitely in Chromium.
    // Reject the caller independently and still cancel the transfer.
    if (signal) await Promise.race([pending, new Promise((_, reject) => {
      cancel = () => { reject(signal.reason); img.removeAttribute("src"); };
      signal.addEventListener("abort", cancel, { once: true });
      if (signal.aborted) cancel();
    })]);
    else await pending;
    checkTarget(target, width, height, signal);
    if (img.naturalWidth !== width || img.naturalHeight !== height) throw Error("Unexpected image size");
    target.replaceWith(img);
    return img;
  } catch (error) {
    signal?.throwIfAborted();
    throw error;
  } finally { if (cancel) signal.removeEventListener("abort", cancel); }
}

// Keep the URL usable for save, print and re-decode while the image is in
// use. Single-page applications call release after removing the element.
export async function publish(target, blob, options) {
  const url = URL.createObjectURL(blob);
  const release = () => URL.revokeObjectURL(url);
  try {
    return { element: await replaceImage(target, url, options), native: false, release };
  } catch (error) {
    release();
    throw error;
  }
}
