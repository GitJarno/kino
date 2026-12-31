// Recompute all Kodak TLS stream bills offline, including AVIF and Kino calibration.
// A missing or invalid attempt blocks the aggregate for the whole run.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { isMain } from "../../../web/scripts/is-main.mjs";
import { failure } from "../instruments.mjs";
import { verify } from "../open/registry.mjs";
import { inspect } from "../open/validate.mjs";
import { digest, unpack } from "../receipts.mjs";
import { estimate, sampling } from "../scorecard/matched.mjs";
import { totals } from "./counter.mjs";
import { arm, labels, order, seed } from "./design.mjs";

const same = assert.deepEqual;
const caches = ["cold", "repeat"];
const sum = a => a.reduce((x, y) => x + y, 0);
const format = (keys, fn) => Object.fromEntries(keys.map(k => [k, fn(k)]));
const prices = ["upload", "download", "both", "document", "decoder", "image", "common", "body", "overhead"];

export function sources(kind, other) {
  same(kind, "kodak");
  const path = other || new URL("../evidence/kodak-plan.json.br", import.meta.url);
  const id = digest(readFileSync(path));
  if (!other) same(id, "1f155e7721f4d734b8831bb1ee3fc375381af46d53d9946aaea88744bbd24e97");
  const plan = unpack(path);
  const { items } = verify(plan, !!other);
  return { kind, id, host: plan.host, browser: plan.host.browser, items };
}

export function checkHost(expected, host) {
  for (const k of ["shell", "flags", "playwright", "node", "os", "platform", "cpu"]) same(host[k], expected[k]);
  assert.match(host.shell, /^[a-f0-9]{64}$/);
  assert(Array.isArray(host.flags) && host.cpu && host.node && host.playwright);
}

export function inspectTraffic(plan, trial, pair, cuts) {
  assert(Number.isSafeInteger(pair.end) && pair.end > pair.start);
  const screen = plan.items.get(trial.scene), key = arm(trial.label);
  inspect(pair, screen.row, key, screen.bodies[key], plan.browser, screen.page);
  same(cuts.length, 2);
  return cuts.map(({ settled, intervals, sockets, requests }, i) => {
    same(settled, true);
    same(requests, pair.results.slice(0, i + 1).flatMap(v => v.requests));
    assert(Number.isInteger(intervals) && intervals >= 2 && intervals <= 25);
    const transport = totals(sockets, i ? cuts[0].sockets : []);
    const r = pair.results[i].requests;
    const field = match => sum(r.filter(x => match(x.path)).map(x => x.bytes));
    const document = field(s => s === "/"), image = field(s => s.startsWith("/image."));
    const decoder = field(s => s === "/decoder.js"), body = field(() => true);
    same([document > 0, image > 0, decoder > 0], [true, !i, !i && key === "cached"]);
    if (i) same(r.map(x => x.path), ["/"]);
    assert(transport.download > body);
    const common = field(s => s.startsWith("/common/"));
    same(body, document + image + decoder + common);
    return { ...transport, document, image, decoder, common, body, overhead: transport.both - body };
  });
}

export function controls(rows, i, original, copy) {
  function difference(field, r) { return r[copy][i][field] - r[original][i][field]; }
  const by = f => rows.map(r => difference(f, r));
  const stats = a => ({ net: sum(a), absolute: sum(a.map(Math.abs)), largest: Math.max(...a.map(Math.abs)) });
  const result = format(["upload", "download", "both"], f => stats(by(f)));
  const baseline = sum(rows.map(r => r[original][i].both));
  const distance = rows.map(r => Math.abs(difference("upload", r)) + Math.abs(difference("download", r)));
  const ok = sum(distance) * 200 < baseline && rows.every((r, j) => distance[j] * 100 < r[original][i].both);
  return { ...result, baseline, fraction: sum(distance) / baseline,
    peak: Math.max(...rows.map((r, j) => distance[j] / r[original][i].both)), ok: i ? null : ok };
}

export function summary(ids, observations) {
  const sample = sampling(ids.toSorted(), seed, 1);
  const rows = ids.map(id => observations.get(id));
  const totals = {};
  let calibration;
  for (const [i, cache] of caches.entries()) {
    const byLabel = format(labels, k => format(prices, f => sum(rows.map(r => r[k][i][f]))));
    const control = { avif: controls(rows, i, "avif", "copy"), kino: controls(rows, i, "cached", "again") };
    if (!i) calibration = control.avif.ok && control.kino.ok;
    const comparisons = format(["avif", "tiled", "webp", "jxl"], k => {
      const pairs = rows.map((r, j) => ({ scene: ids[j], pass: 0, a: r.cached[i].both, b: r[k][i].both }));
      const wins = pairs.filter(p => p.a < p.b).length;
      const saving = 1 - byLabel.cached.both / byLabel[k].both;
      const bodySaving = 1 - byLabel.cached.body / byLabel[k].body;
      if (i) return { wins, saving, bodySaving };
      const estimateBytes = estimate(sample, pairs, "bytes");
      same([wins, saving], [estimateBytes.wins, 1 - estimateBytes.ratio]);
      const [a, b] = estimateBytes.nominal;
      return { wins, saving, bodySaving, interval: [1 - b, 1 - a] };
    });
    totals[cache] = { byLabel, control, comparisons };
  }
  return { photos: ids.length, calibration, ...totals };
}

export function report(data, other) {
  const { records, kind } = data, plan = sources(kind, other);
  const expected = order([...plan.items.keys()]);
  same([data.version, data.pilot, data.plan, data.browser, records.length],
    [2, false, plan.id, plan.browser, expected.length]);
  checkHost(plan.host, data.host);
  assert.match(data.revision, /^[a-f0-9]{40}$/);
  const errors = [], observations = new Map();
  let end = 0, visits = 0;
  for (const [j, { trial, pair, cuts, error }] of records.entries()) {
    same(trial, expected[j]);
    assert(end <= pair.power.when && pair.power.when <= pair.start && pair.start <= pair.end);
    end = pair.end;
    visits += pair.results.length;
    let amounts;
    try { amounts = inspectTraffic(plan, trial, pair, cuts); }
    catch (e) {
      same(error, failure(e));
      errors.push({ trial, error, cuts: cuts.map(c => ({ settled: c.settled,
        connections: c.sockets.length, errors: c.sockets.flatMap(s => s.errors) })),
        cleanup: pair.cleanup, browserError: pair.error, visits: pair.results.map(v => v.errors) });
      continue;
    }
    same(error, null);
    if (!observations.has(trial.scene)) observations.set(trial.scene, {});
    observations.get(trial.scene)[trial.label] = amounts;
  }
  if (errors.length) return { kind, valid: false, visits, errors };
  same(visits, plan.items.size * 14);
  for (const row of observations.values()) {
    same(Object.keys(row).sort(), labels.toSorted());
    for (const i of [0, 1]) for (const f of ["body", "image", "decoder", "document", "common"]) {
      same(row.avif[i][f], row.copy[i][f]);
      same(row.cached[i][f], row.again[i][f]);
    }
  }
  const ids = [...plan.items.keys()];
  const groups = { all: summary(ids, observations) };
  return { kind, visits, errors, groups, valid: Object.values(groups).every(g => g.calibration) };
}

if (isMain(import.meta)) {
  const [journal, other] = process.argv.slice(2);
  assert(journal && process.argv.length <= 4, "usage: report.mjs ARCHIVE [OTHER_KODAK_PREFLIGHT]");
  const result = report(unpack(journal), other);
  console.log(JSON.stringify(result, null, 2));
  if (!result.valid) process.exitCode = 1;
}
