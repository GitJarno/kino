// One stratum at a time. The caller verifies the trial roster, fidelity and
// presentation before using this timing gate. See docs/WEB_PROTOCOL.md.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";

const draws = 10_000;
const ascending = (a, b) => a - b;

// Invert the empirical CDF. Correct the product at a rounded integer
// boundary, e.g. 100 * 0.07 in binary64.
function rank(length, p) {
  const k = Math.ceil(length * p);
  if ((k - 1) / length >= p) return k - 1;
  return k / length < p ? k + 1 : k;
}

export function percentile(values, p) {
  assert(Array.isArray(values) && values.length, "empty or invalid sample");
  assert(Number.isFinite(p) && p > 0 && p <= 1, "invalid percentile");
  for (const value of values) assert(Number.isFinite(value), "invalid observation");
  return values.slice().sort(ascending)[rank(values.length, p) - 1];
}

function ratio(candidate, baseline) {
  const value = candidate / baseline;
  assert(Number.isFinite(value) && value > 0, "unrepresentable timing ratio");
  return value;
}

// For reproduction, concatenate 65536-byte SHAKE256 outputs for UTF-8
// "kino-web-bootstrap/{block}/{seed}", decimal blocks starting at zero.
// Read big-endian uint32s, rejecting the incomplete top residue cycle.
function sampler(seed, count) {
  const limit = 2 ** 32 - (2 ** 32 % count);
  let block = 0, buffer = Buffer.alloc(0), offset = 0;
  return () => {
    for (;;) {
      if (offset === buffer.length) {
        buffer = createHash("shake256", { outputLength: 65536 })
          .update("kino-web-bootstrap/" + block++ + "/" + seed).digest();
        offset = 0;
      }
      const word = buffer.readUInt32BE(offset);
      offset += 4;
      if (word < limit) return word % count;
    }
  };
}

function bootstrap(rows, sizes, seed) {
  const names = [...sizes.keys()].sort();
  const index = new Map(names.map((name, i) => [name, i]));
  const lengths = names.map(name => sizes.get(name));
  const sample = sampler(seed, names.length);
  const counts = new Uint32Array(names.length);
  // Sort just once per arm. Every occurrence of a sampled cluster adds
  // one copy of each of its observations to both empirical distributions.
  const ordered = arm => rows.map(row => ({ i: index.get(row.cluster), value: row[arm] }))
    .sort((a, b) => a.value - b.value);
  const baseline = ordered("baseline"), candidate = ordered("candidate");
  function at(values, k) {
    for (const { i, value } of values) {
      k -= counts[i];
      if (k <= 0) return value;
    }
    throw Error("missing bootstrap observation");
  }
  const ratios = [], tails = [];
  for (let d = 0; d < draws; d++) {
    counts.fill(0);
    let n = 0;
    for (let j = 0; j < names.length; j++) {
      const i = sample();
      counts[i]++;
      n += lengths[i];
    }
    const k = rank(n, 0.75);
    ratios.push(ratio(at(candidate, k), at(baseline, k)));
    const tail = rank(n, 0.95);
    tails.push(ratio(at(candidate, tail), at(baseline, tail)));
  }
  function interval(sample) {
    sample.sort(ascending);
    return { lower: sample[rank(draws, 0.025) - 1], upper: sample[rank(draws, 0.975) - 1] };
  }
  const primary = interval(ratios);
  // Keep the registered interval. A separate sensitivity bound uses
  // 0.025 / 5 per profile-population hypothesis, from the same draws.
  return { seed, draws, ...primary, upper995: ratios[rank(draws, 0.995) - 1], p95: interval(tails) };
}

/** Lower times win. Ratios divide candidate by baseline. Differences are
 * candidate minus baseline. Use unique pair keys across the entire stratum. */
export function paired(rows, seed = "kino-web1") {
  assert(Array.isArray(rows) && rows.length, "empty or invalid stratum");
  assert(typeof seed === "string" && seed.trim(), "invalid seed");
  const sizes = new Map(), keys = new Set(), differences = [];
  let wins = 0, ties = 0;
  for (const row of rows) {
    assert(row && typeof row === "object", "missing pair");
    const { cluster, key, baseline, candidate } = row;
    assert(typeof cluster === "string" && cluster.trim(), "invalid cluster");
    assert(typeof key === "string" && key.trim(), "invalid pair key");
    assert(!keys.has(key), "duplicate pair key " + key);
    assert(Number.isFinite(baseline) && baseline > 0 && Number.isFinite(candidate) && candidate > 0,
      "invalid time for " + key);
    keys.add(key);
    sizes.set(cluster, (sizes.get(cluster) ?? 0) + 1);
    differences.push(candidate - baseline);
    if (candidate < baseline) wins++;
    else if (candidate === baseline) ties++;
  }
  const baseline = {}, candidate = {}, ratios = {};
  for (const p of [50, 75, 95, 100]) {
    const name = "p" + p;
    baseline[name] = percentile(rows.map(r => r.baseline), p / 100);
    candidate[name] = percentile(rows.map(r => r.candidate), p / 100);
    ratios[name] = ratio(candidate[name], baseline[name]);
  }
  const interval = bootstrap(rows, sizes, seed);
  return { n: rows.length, clusters: sizes.size, wins, ties, losses: rows.length - wins - ties,
    medianDifference: percentile(differences, 0.5), baseline, candidate, ratio: ratios, bootstrap: interval,
    pass: interval.upper < 0.95 && ratios.p95 <= 1.05 };
}
