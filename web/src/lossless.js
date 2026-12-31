import { FIXED, CONTEXTS, SYMBOLS, LEVELS, check, checksum, dimensions, raster, scan } from "./lossless-shared.js";

// Streaming KNL1 decoder. Each group has an independent rANS state. Contexts
// carry across groups, so no artificial seams or predictor resets are needed.
function tables(view, count, end) {
  check(count > 0 && count <= 32);
  const map = new Uint8Array(CONTEXTS), tab = new Uint32Array(count * LEVELS);
  let p = FIXED;
  const byte = () => { check(p < end); return view.getUint8(p++); };
  for (let i = 0; i < CONTEXTS;) {
    const run = byte(), next = i + 1 + (run >>> 5);
    check(next <= CONTEXTS && (run & 31) < count);
    map.fill(run & 31, i, next);
    i = next;
  }
  for (let k = 0; k < count; k++) {
    check(p + 4 <= end);
    let used = view.getUint32(p, true);
    p += 4;
    check(used > 0 && used < (1 << SYMBOLS));
    let remain = LEVELS, pos = k * LEVELS;
    while (used) {
      const t = 31 - Math.clz32(used & -used);
      used &= used - 1;
      let f = remain;
      if (used) {
        const a = byte();
        f = a < 128 ? a + 1 : (a & 127) + byte() * 128 + 1;
        check(f < remain && (a < 128 || f > 128));
      }
      // Each entry packs a 5-bit token, a 13-bit frequency (including
      // 4096) and the 12-bit cumulative start shared by its interval.
      tab.fill((t << 25) | (f << 12) | (LEVELS - remain), pos, pos + f);
      pos += f;
      remain -= f;
    }
  }
  check(p === end);
  return { map, tab, view, s: 0, pos: 0, limit: 0 };
}

function reader(expected) {
  // At most 8192 pixels in a group. Each of four channels can consume
  // two u16 words. Neither storage nor checksum needs the entire download.
  const pending = new Uint8Array(8 + 16 * 8192), view = new DataView(pending.buffer);
  let fill = 0, need = FIXED, remaining, wanted, sum, state, model;
  return {
    write(chunk) {
      check(chunk instanceof Uint8Array);
      for (let offset = 0; offset < chunk.length;) {
        check(remaining !== 0);
        const n = Math.min(need - fill, chunk.length - offset);
        pending.set(chunk.subarray(offset, offset + n), fill);
        offset += n;
        fill += n;
        if (fill < need) return;
        if (!state) {
          if (need === FIXED) {
            check(view.getUint32(0) === 0x4b4e4c31 && pending[8] < 64);
            const w = view.getUint16(4, true), h = view.getUint16(6, true);
            dimensions(w, h);
            check(!expected || (expected.width === w && expected.height === h));
            need = view.getUint16(10, true);
            remaining = view.getUint32(12, true);
            wanted = view.getUint32(16, true);
            check(need > FIXED && need <= 4096 && remaining >= need + 8 && remaining <= 8192 + w * h * 16);
            continue;
          }
          model = tables(view, pending[9], need);
          state = raster(view.getUint16(4, true), view.getUint16(6, true), pending[8]);
        } else {
          check(state.y < state.height);
          if (need === 8) {
            need = view.getUint32(0, true);
            check(need >= 8 && !(need & 1) && need <= remaining && need <= pending.length);
            if (need > 8) continue;
          }
          model.s = view.getInt32(4, true);
          model.pos = 8;
          model.limit = need;
          check(model.s >>> 16);
          scan(state, null, model);
          check(model.pos === need && model.s === 65536);
        }
        sum = checksum(pending.subarray(0, need), sum);
        remaining -= need;
        fill = 0;
        need = 8;
      }
    },
    finish() {
      check(state && state.y === state.height && remaining === 0 && sum === wanted);
      const { width, height, rgba } = state;
      return { width, height, rgba };
    },
  };
}

/** Decode KNL1 to straight, unpremultiplied 8-bit sRGB RGBA. */
export function decodeLossless(bytes, expected) {
  const r = reader(expected);
  r.write(bytes);
  return r.finish();
}

/** Overlap reconstruction with download. No pixels escape before validation. */
export async function decodeLosslessStream(stream, expected) {
  const r = reader(expected), input = stream.getReader();
  try {
    for (;;) {
      const { done, value } = await input.read();
      if (done) return r.finish();
      r.write(value);
    }
  } catch (e) {
    await input.cancel(e).catch(() => {});
    throw e;
  } finally { input.releaseLock(); }
}
