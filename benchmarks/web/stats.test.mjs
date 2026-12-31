import assert from "node:assert/strict";
import { test } from "node:test";
import { paired, percentile } from "./stats.mjs";

const row = (cluster, id, baseline, candidate) => ({ cluster, key: cluster + "/" + id, baseline, candidate });

test("nearest ranks invert the CDF without mutating the sample", () => {
  const data = Object.freeze([1, 7, -3, 0]);
  assert.equal(percentile(data, 0.01), -3);
  assert.equal(percentile(data, 0.5), 0);
  assert.equal(percentile(data, 0.75), 1);
  assert.equal(percentile(data, 1), 7);
  const hundred = Array.from({ length: 100 }, (_, i) => i + 1);
  assert.equal(percentile(hundred, 0.07), 7);
  assert.equal(percentile(hundred, 0.07 + Number.EPSILON), 8);
  for (const p of [0, -0.5, 1.01, NaN, "0.5", null]) assert.throws(() => percentile(data, p));
  for (const bad of [[], null, [NaN], [Infinity], ["0"], Array(2)]) assert.throws(() => percentile(bad, 1));
});

test("times, paired differences and ratios of marginal ranks have distinct meanings", () => {
  const rows = [row("a", 0, 100, 80), row("a", 1, 120, 140), row("a", 2, 110, 110), row("a", 3, 130, 102)];
  const report = paired(rows);
  assert.deepEqual(report, {
    n: 4, clusters: 1, wins: 2, ties: 1, losses: 1, medianDifference: -20,
    baseline: { p50: 110, p75: 120, p95: 130, p100: 130 }, candidate: { p50: 102, p75: 110, p95: 140, p100: 140 },
    ratio: { p50: 102 / 110, p75: 110 / 120, p95: 140 / 130, p100: 140 / 130 },
    bootstrap: { seed: "kino-web1", draws: 10000, lower: 110 / 120, upper: 110 / 120, upper995: 110 / 120,
      p95: { lower: 140 / 130, upper: 140 / 130 } },
    pass: false,
  });
  assert.deepEqual(JSON.parse(JSON.stringify(report)), report);
});

test("the tail interval and maximum retain a full slower source hidden by p95", () => {
  const rows = Array.from({ length: 20 }, (_, i) =>
    Array.from({ length: 5 }, (_, j) => row(String(i), j, 100, i === 9 ? 300 : 80))).flat();
  const { ratio, bootstrap, pass } = paired(rows);
  assert(pass);
  assert.equal(ratio.p95, .8);
  assert.equal(ratio.p100, 3);
  assert.deepEqual(bootstrap.p95, { lower: .8, upper: 3 });
});

test("each draw retains every paired observation in each sampled cluster", () => {
  // With two clusters the only possible p75 ratios are AA = 0.8, BB = 1,
  // and AB or BA = 800. The sample sizes are 2, 8 and 5 respectively.
  const rows = [row("A", 0, 1000, 800), ...[1, 1, 1, 2000].map((x, i) => row("B", i, 1, x))];
  const result = paired(rows);
  assert.equal(result.clusters, 2);
  assert.equal(result.ratio.p75, 800);
  assert.equal(result.bootstrap.lower, 0.8);
  assert.equal(result.bootstrap.upper, 800);
});

test("p75 confidence gate is strict and p95 guard includes equality", () => {
  const boundary = (p75, p95) => paired(Array.from({ length: 20 }, (_, i) =>
    row("a", i, 100, i < 18 ? p75 : i === 18 ? p95 : 200)));
  assert.equal(boundary(95, 105).pass, false);
  assert.equal(boundary(94.999, 105).pass, true);
  assert.equal(boundary(94.999, 105.001).pass, false);
  const uncertain = paired([row("a", 0, 100, 100), ...Array.from({ length: 4 }, (_, i) => row("b", i, 100, 90))]);
  assert.equal(uncertain.ratio.p75, 0.9);
  assert.equal(uncertain.ratio.p95, 1);
  assert.equal(uncertain.bootstrap.upper, 1);
  assert.equal(uncertain.pass, false);
});

test("independent Python expanded-sample reference matches under reordering", () => {
  // hashlib.shake_256 and struct.iter_unpack(">I", ...), with explicit
  // concatenation and separate numeric sorts per arm on each draw.
  const rows = Array.from({ length: 11 }, (_, i) => Array.from({ length: 1 + i % 7 }, (_, j) =>
    row(String(i).padStart(2, "0"), j, 100 + (i * 73 + j * 59) % 331, 90 + (i * 31 + j * 113) % 320))).flat();
  const expected = paired(rows, "cross-check");
  const p95 = { lower: 377 / 429, upper: 409 / 384 };
  assert.deepEqual(expected.bootstrap, { seed: "cross-check", draws: 10000, lower: 338 / 370, upper: 358 / 325,
    upper995: 369 / 325, p95 });
  assert.deepEqual(paired(rows.toReversed(), "cross-check"), expected);
  assert.deepEqual(paired(rows, "other").bootstrap, { seed: "other", draws: 10000, lower: 314 / 345, upper: 358 / 325,
    upper995: 369 / 325, p95 });
});

test("reject incomplete, non-finite, zero, duplicate and unrepresentable observations", () => {
  const good = row("A", 0, 100, 75);
  for (const bad of [[], null, {}, [null], Array(2), [good, good], [good, { ...good, cluster: "B" }]]) {
    assert.throws(() => paired(bad));
  }
  for (const field of ["baseline", "candidate"]) {
    for (const bad of [NaN, Infinity, -1, 0, undefined, "1"]) assert.throws(() => paired([{ ...good, [field]: bad }]));
  }
  for (const field of ["key", "cluster"]) {
    for (const bad of ["", " ", null, 1, undefined]) assert.throws(() => paired([{ ...good, [field]: bad }]));
  }
  for (const seed of ["", null, 1]) assert.throws(() => paired([good], seed));
  assert.throws(() => paired([row("A", 0, Number.MIN_VALUE, Number.MAX_VALUE)]));
  assert.throws(() => paired([row("A", 0, Number.MAX_VALUE, Number.MIN_VALUE)]));
});
