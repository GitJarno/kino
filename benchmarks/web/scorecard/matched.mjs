// Paired photo bootstrap for the open and interactive experiments.
// Generate the exact same cluster draws for every contrast in a study.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { percentile } from "../stats.mjs";

export const draws = 60000;
const positive = v => Number.isFinite(v) && v > 0;
const sorted = (x, y) => x - y;
export const quantiles = a => Object.fromEntries([50, 75, 90, 95].map(k => ["p" + k, percentile(a, k / 100)]));
const sum = a => a.reduce((x, y) => x + y, 0);

// Concatenate SHAKE256 outputs of 65536 bytes, decimal block number from
// zero. Interpret big-endian uint32 and reject the incomplete residue cycle.
export function sampling(names, seed, family) {
  const count = names.length;
  assert(count > 1 && count < 256 && typeof seed === "string" && seed.length);
  assert(new Set(names).size === count && names.every(k => typeof k === "string" && k.length));
  assert(Number.isSafeInteger(family) && family >= 1 && family <= 100);
  const ceiling = 2 ** 32 - 2 ** 32 % count;
  const counts = new Uint8Array(count * draws);
  let page = 0, offset = 0, buffer = Buffer.alloc(0);
  for (let i = 0; i < counts.length;) {
    if (offset === buffer.length) {
      buffer = createHash("shake256", { outputLength: 65536 })
        .update("kino-web-bootstrap/" + page++ + "/" + seed).digest();
      offset = 0;
    }
    const word = buffer.readUInt32BE(offset);
    offset += 4;
    if (word < ceiling) {
      counts[i - i % count + word % count]++;
      ++i;
    }
  }
  return { names: [...names], counts, family };
}

// Each cluster has the same number of matched observations. The byte
// statistic is a ratio of sums. Timing is a ratio of marginal p75s.
export function estimate(sample, rows, mode) {
  const { names, counts, family } = sample;
  assert(["bytes", "p75"].includes(mode));
  const n = names.length, per = rows.length / n;
  assert.equal(per, mode === "bytes" ? 1 : 2);
  const list = names.flatMap(k => {
    const obs = rows.filter(r => r.scene === k).sort((a, b) => a.pass - b.pass);
    assert.deepEqual(obs.map(r => r.pass), per === 1 ? [0] : [0, 1]);
    return obs;
  });
  assert(list.every(r => positive(r.a) && positive(r.b)));
  const at = label => {
    const values = list.map(r => r[label]);
    if (mode === "bytes") {
      assert(values.every(Number.isSafeInteger));
      return j => {
        let total = 0;
        for (let i = 0; i < n; ++i) total += counts[j + i] * values[i];
        return total;
      };
    }
    const index = values.map((_, i) => i).sort((x, y) => values[x] - values[y]);
    const target = Math.ceil(0.75 * list.length);
    return j => {
      let size = 0;
      for (let t = 0; t < index.length; ++t) {
        const pos = index[t];
        size += counts[j + Math.floor(pos / per)];
        if (size >= target) return values[pos];
      }
      throw new Error("empty resample");
    };
  };
  const a = at("a"), b = at("b");
  const ratios = new Float64Array(draws);
  for (let r = 0; r < draws; ++r) ratios[r] = a(r * n) / b(r * n);
  ratios.sort(sorted);
  const q = p => ratios[Math.ceil(draws * p) - 1];
  const value = k => mode === "bytes" ? sum(list.map(r => r[k])) : percentile(list.map(r => r[k]), .75);
  const wins = list.filter(r => r.a < r.b).length, ties = list.filter(r => r.a === r.b).length;
  return { n: list.length, wins, ties, losses: list.length - wins - ties,
    ratio: value("a") / value("b"), nominal: [q(.025), q(.975)], upper: q(1 - .05 / family) };
}
