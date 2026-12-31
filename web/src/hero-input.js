// Opt-in fixed profile for public film backdrops. Trust the dimensions,
// lengths and both digests supplied by the publisher, never response headers.
import { computeGeometry, parseWeightBlock, parseStageChunk,
  tileWidthForPlane, tileGrid, statesPerTile } from "./parser.js";
import { readHeader, readRuns } from "./hero-corrections.js";
import { LBN } from "./tables.js";

const digest = /^[0-9a-f]{64}$/;
export function check(value) {
  if (!value) throw Error("Invalid KNP3 backdrop");
}

export function checkMetadata(m) {
  const { width, height, bytes, prefix, sha256, prefixSha256 } = m;
  check([width, height, bytes, prefix].every(Number.isInteger) &&
    width > 0 && width <= 2560 && height > 0 && height <= 1920 &&
    prefix >= 32 && prefix < bytes && bytes <= 1048576 &&
    typeof sha256 === "string" && digest.test(sha256) &&
    typeof prefixSha256 === "string" && digest.test(prefixSha256));
}

// Called on independently authenticated input. Reject mismatched profiles,
// unexpected trailing data, invalid masks and insufficient entropy states
// before allocating image-sized buffers or executing a GPU pass.
export function parseHero(bytes, m) {
  checkMetadata(m);
  check(bytes instanceof Uint8Array && (bytes.length === m.bytes || bytes.length === m.prefix));
  const { h, repaired } = readHeader(bytes);
  check(h.mode === 0 && h.primaries === 0 && h.flags === 19 && h.tileW === 400 &&
    h.scales === 8 && h.qCh === 24 && h.hCh === 24 && h.fCh === 16 && h.armH0 === 16 && h.armH1 === 8 &&
    h.width === m.width && h.height === m.height && h.stage1End === m.prefix &&
    (repaired ? m.bytes - h.stage3End >= 7 && m.bytes - h.stage3End <= 57344 : h.stage3End === m.bytes));
  const patches = repaired && bytes.length === m.bytes ? readRuns(bytes, h) : null;
  const W = parseWeightBlock(bytes.subarray(0, m.prefix), h);
  check(W.synth.b3.every(Number.isFinite) && W.synth.r4b.every(Number.isFinite) &&
    W.planeParams.every(x => x.floor < LBN));
  const G = computeGeometry(h.width, h.height, h.scales);
  const ends = bytes.length === m.prefix ? [m.prefix] : [m.prefix, h.stage2End, h.stage3End];
  let at = W.stage1Start;
  const chunks = ends.map((end, i) => {
    const ch = parseStageChunk(bytes, at, end);
    check(at + ch.bytesRead === end && !(ch.skipMask & ~[63, 1, 7][i]));
    at = end;
    return ch;
  });
  const upper = [9, 8, 7, 6, 5, 4];
  for (const p of chunks.length === 1 ? upper : [...upper, 3]) {
    const ch = chunks[p === 3 ? 1 : 0];
    if (ch.skipMask & (1 << (p === 3 ? 0 : 9 - p))) continue;
    const sc = G.scaleOf[p], tw = tileWidthForPlane(400, p, sc);
    statesPerTile(ch.numStates, tileGrid(...G.dims[sc], tw).tiles);
  }
  return { h, W, G, chunks, upper, patches };
}

async function authentic(bytes, expected) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  check(Array.from(hash, b => b.toString(16).padStart(2, "0")).join("") === expected);
  return bytes;
}

// Do not await GPU work or the prefix hash on the network read path. Both
// typed-array ranges remain private and the reader only appends at 'loaded'.
export async function receiveHero(url, m, signal, onPrefix, progress) {
  checkMetadata(m);
  // The page can start the very same fetch while the decoder is in flight.
  // Its owner aborts that request on cancellation or native substitution.
  const r = await (m.response ?? fetch(url, { signal, priority: "high", mode: "same-origin", redirect: "error" }));
  signal.throwIfAborted();
  if (r.status !== 200 || r.headers.get("content-length") !== String(m.bytes) ||
      r.headers.has("content-encoding") || !r.body) {
    r.body?.cancel().catch(() => {});
    throw Error("Unexpected KNP3 response");
  }
  const bytes = new Uint8Array(m.bytes);
  const reader = r.body.getReader();
  let loaded = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      signal.throwIfAborted();
      if (done) break;
      check(value instanceof Uint8Array && value.length && value.length <= bytes.length - loaded);
      bytes.set(value, loaded);
      loaded += value.length;
      progress.remaining = bytes.length - loaded;
      if (onPrefix && loaded >= m.prefix) {
        onPrefix(authentic(bytes.subarray(0, m.prefix), m.prefixSha256));
        onPrefix = null;
      }
    }
    check(loaded === m.bytes);
    return await authentic(bytes, m.sha256);
  } catch (error) {
    reader.cancel().catch(() => {});
    throw error;
  } finally { reader.releaseLock(); }
}
