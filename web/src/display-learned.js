// KNL3. Bundle the same module entry for the window and its workers.
// Pass its trusted, same-origin import.meta.url in the window and call
// serveLearned() from the worker. Neither decoder path publishes a preview.
import { decodeLosslessStream } from "./learned.js";
import { fetchBody } from "./native-image.js";
import { showCanvas, showNative, showCached } from "./learned-display.js";

export function serveLearned() {
  self.onmessage = async ({ data: { stream, width, height } }) => {
    try {
      const { rgba } = await decodeLosslessStream(stream, { width, height });
      self.postMessage({ rgba }, [rgba.buffer]);
    } catch (e) {
      self.postMessage({ error: String(e) });
    }
  };
}

// A gallery can submit all its requests at once. Admit at most two at
// a time per module, including in-flight downloads. A slot never serves
// overlapping jobs, and a failed job cannot leave messages for the next.
const available = [{}, {}], waiting = [];
function acquire(signal) {
  if (available.length) return available.pop();
  return new Promise((resolve, reject) => {
    const accept = slot => {
      signal?.removeEventListener("abort", cancel);
      resolve(slot);
    };
    const cancel = () => {
      waiting.splice(waiting.indexOf(accept), 1);
      reject(signal.reason);
    };
    waiting.push(accept);
    signal?.addEventListener("abort", cancel, { once: true });
  });
}

function discard(slot) {
  slot.worker?.terminate();
  slot.worker = null;
}

function release(slot) {
  if (waiting.length) waiting.shift()(slot);
  else {
    available.push(slot);
    if (slot.worker) slot.timer = setTimeout(() => discard(slot), 5000);
  }
}

let streams;
function requireStreams() {
  if (streams) return;
  const test = new ReadableStream({ start(c) { c.close(); } });
  structuredClone(test, { transfer: [test] });
  streams = true;
}

async function receive(src, width, height, { signal, priority, workerURL }) {
  signal?.throwIfAborted();
  if (!workerURL) throw Error("Missing KNL3 worker URL");
  requireStreams();
  const url = new URL(workerURL, document.baseURI).href;
  const slot = await acquire(signal);
  clearTimeout(slot.timer);
  const transfer = new AbortController();
  const abort = () => transfer.abort(signal.reason);
  signal?.addEventListener("abort", abort, { once: true });
  try {
    signal?.throwIfAborted();
    if (slot.url !== url) discard(slot);
    slot.url = url;
    const worker = slot.worker ??= new Worker(url, { type: "module" });
    const image = await new Promise((resolve, reject) => {
      transfer.signal.onabort = () => reject(transfer.signal.reason);
      worker.onmessage = ({ data }) => {
        const rgba = data?.rgba;
        if (rgba instanceof Uint8ClampedArray && rgba.length === 4 * width * height) resolve({ rgba, width, height });
        else reject(Error(data?.error ?? "Invalid KNL3 output"));
      };
      worker.onerror = worker.onmessageerror = e => {
        e.preventDefault();
        reject(Error("KNL3 worker failed"));
      };
      fetchBody(src, transfer.signal, priority).then(stream => {
        transfer.signal.throwIfAborted();
        worker.postMessage({ stream, width, height }, [stream]);
      }).catch(reject);
    });
    worker.onmessage = worker.onerror = worker.onmessageerror = null;
    return image;
  } catch (error) {
    discard(slot);
    throw error;
  } finally {
    signal?.removeEventListener("abort", abort);
    transfer.abort();
    release(slot);
  }
}

export function displayLearned(canvas, src, fallback, options = {}) {
  return showCanvas(receive, canvas, src, fallback, options);
}

export function displayLearnedNative(canvas, src, fallback, options = {}) {
  return showNative(receive, canvas, src, fallback, options);
}

export function displayLearnedCached(canvas, src, fallback, options = {}) {
  if (options.wideCache === true) return Promise.reject(Error("Wide pixel caching requires KNL4"));
  return showCached(receive, canvas, src, fallback, options);
}
