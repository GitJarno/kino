// Opt-in KNL4 hero. Use this same module bundle in the window and in
// each dedicated worker. One concurrent four-worker group per module.
import { check } from "./knl3-core.js";
import { bandReader } from "./parallel-reader.js";
import { showCached, showCanvas, showNative } from "./learned-display.js";
import { fetchBody } from "./native-image.js";
import { BANDS, dimensions, distribute } from "./knl4-framing.js";

// A message is already a transferable chunk for the incremental reader.
// Only the sender's null after verified EOF can publish a band.
export function serveParallel() {
  const stop = () => { self.onmessage = self.onmessageerror = null; };
  const fail = () => { stop(); self.postMessage(null); };
  let sink;
  try { sink = bandReader(); }
  catch { fail(); return; }
  self.onmessageerror = fail;
  self.onmessage = ({ data }) => {
    try {
      if (data instanceof Uint8Array) sink.write(data);
      else {
        check(data === null);
        const { rgba } = sink.finish();
        stop();
        self.postMessage(rgba, [rgba.buffer]);
      }
    } catch { fail(); }
  };
}

let busy = false;

async function receive(src, width, height, { signal, priority, workerURL }) {
  dimensions(width, height);
  signal?.throwIfAborted();
  if (!workerURL || busy) throw Error("KNL4 worker group unavailable");
  const url = new URL(workerURL, document.baseURI);
  const controller = new AbortController(), workers = [];
  let abort;
  busy = true;
  try {
    const jobs = [];
    for (let i = 0; i < BANDS; i++) {
      const w = new Worker(url, { type: "module" });
      workers.push(w);
      jobs.push(new Promise((resolve, reject) => {
        w.onmessage = ({ data }) => {
          if (data instanceof Uint8ClampedArray) resolve(data);
          else reject(Error("Band decode failed"));
        };
        w.onerror = w.onmessageerror = e => { e.preventDefault(); reject(Error("Band worker failed")); };
      }));
    }
    const input = fetchBody(src, controller.signal, priority).then(async stream => {
      const heights = await distribute(stream, width, height,
        (k, part) => workers[k].postMessage(part, [part.buffer]));
      for (const w of workers) w.postMessage(null);
      return heights;
    });
    // Abort must still release the workers after EOF, when the network
    // request has completed and only CPU work is outstanding.
    const decoded = Promise.all([input, ...jobs]);
    const stopped = new Promise((_, reject) => {
      abort = () => reject(signal.reason);
      signal?.addEventListener("abort", abort, { once: true });
      if (signal?.aborted) abort();
    });
    const [heights, ...results] = await Promise.race([decoded, stopped]);
    const rgba = new Uint8ClampedArray(4 * width * height);
    let at = 0;
    for (const [k, band] of results.entries()) {
      check(band.length === 4 * width * heights[k]);
      rgba.set(band, at);
      at += band.length;
    }
    check(at === rgba.length);
    return { width, height, rgba };
  } finally {
    signal?.removeEventListener("abort", abort);
    controller.abort();
    for (const w of workers) w.terminate();
    busy = false;
  }
}

export function displayParallel(canvas, src, fallback, options = {}) {
  return showCanvas(receive, canvas, src, fallback, options);
}

export function displayParallelNative(canvas, src, fallback, options = {}) {
  return showNative(receive, canvas, src, fallback, options);
}

export function displayParallelCached(canvas, src, fallback, options = {}) {
  return showCached(receive, canvas, src, fallback, options);
}
