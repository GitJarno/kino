// All 28 decisions use identical paired ID resamples. Timing observations
// describe the visible image, never encode or page processing time.
import assert from "node:assert/strict";
import { isMain } from "../../../web/scripts/is-main.mjs";
import { hash, unpack } from "../receipts.mjs";
import { estimate, quantiles, sampling } from "../scorecard/matched.mjs";
import { links } from "../transport.mjs";
import { controls, labels, photos } from "./plan.mjs";
import { powerCheck, protocol, sequence, verify } from "./registry.mjs";
import { bill, inspect, invalidity } from "./validate.mjs";

const same = assert.deepEqual;
const caches = ["cold", "repeat"];
const sum = a => a.reduce((x, y) => x + y, 0);
const names = photos().map(r => r.scene);
const map = (keys, fn) => Object.fromEntries(keys.map(k => [k, fn(k)]));
const prices = ["body", "document", "image", "decoder", "fallback", "count"];

export function replay(plan, raw) {
  const validated = verify(plan, true), expected = sequence();
  same([raw.revision, raw.program], [plan.revision, hash(plan.program)]);
  same([raw.protocol, raw.plan, raw.records.length], [protocol, hash(plan), expected.length]);
  assert.match(raw.revision, /^[0-9a-f]{40}$/);
  const errors = [], load = [], thermal = [0, 0, 0, 0], shutdown = { ordinary: 0, graceful: 0, other: 0 };
  const charges = new Map(), blocks = [];
  let end = validated.end, visits = 0, measured = 0;
  for (const [j, { trial, pair, valid, reason }] of raw.records.entries()) {
    same(trial, expected[j]);
    end = powerCheck(pair, end);
    const { index, pass, arm, scene, link } = trial;
    const { row, bodies, page } = validated.items.get(scene);
    load.push(pair.power.load[0]);
    if (pair.power.thermal !== null) thermal[pair.power.thermal]++;
    shutdown[pair.cleanup === "ordinary" || pair.cleanup === "graceful" ? pair.cleanup : "other"]++;
    visits += pair.results.length;
    const bills = pair.results.map(bill);
    measured += sum(bills.map(b => b.body));
    let points;
    try { points = inspect(pair, row, arm, bodies[arm], plan.host.browser, page); }
    catch (e) {
      points = null;
      same(reason?.kind, invalidity(e).kind);
      if (reason.rule !== null) assert.match(reason.rule, /^(validate|registry)\.mjs:\d+:\d+$/);
    }
    same(valid, !!points);
    if (!points) {
      errors.push({ trial, reason, bills, errors: pair.results.map(v => v.errors), error: pair.error ?? null });
      continue;
    }
    same(reason, null);
    for (const [i, point] of points.entries()) {
      const cache = caches[i];
      const id = [scene, arm, cache].join("/");
      if (charges.has(id)) same(point.cost, charges.get(id));
      else charges.set(id, point.cost);
      const b = blocks[2 * index + i] ??= { scene, pass, link, cache, arms: {} };
      same([b.scene, b.pass, b.link, Object.hasOwn(b.arms, arm)], [scene, pass, link, false]);
      b.arms[arm] = point;
    }
  }
  if (!errors.length) {
    same([visits, charges.size, blocks.length], [1440, 240, 288]);
    for (const b of blocks) same(Object.keys(b.arms).sort(), labels.toSorted());
  }
  return { blocks, errors, visits, measured, host: { shutdown, load: quantiles(load), min: Math.min(...load), max: Math.max(...load), thermal } };
}

export function bills(sample, blocks) {
  const cases = names.map(scene => {
    const row = cache => {
      const found = blocks.find(b => b.scene === scene && b.cache === cache);
      return map(labels, k => found.arms[k].cost);
    };
    const cold = row("cold");
    return { scene, cold, repeat: row("repeat"),
      saved: map(controls, k => cold[k].body - cold.cached.body) };
  });
  const total = cache => map(labels, k => map(prices, f => sum(cases.map(s => s[cache][k][f]))));
  const cold = total("cold"), repeat = total("repeat");
  const contrasts = map(controls, k => {
    const pairs = cases.map(({ scene, cold: c }) => ({ scene, pass: 0, a: c.cached.body, b: c[k].body }));
    const r = estimate(sample, pairs, "bytes");
    const smaller = cases.filter(s => s.cold.cached.image < s.cold[k].image).length;
    return { ...r, imageSaving: 1 - cold.cached.image / cold[k].image, imageWins: smaller,
      saving: 1 - r.ratio, pass: r.ratio <= .95 && r.wins >= 18 && r.upper < .95 };
  });
  const means = rows => map(labels, k => map(prices, f => rows[k][f] / cases.length));
  return { cases, cold, repeat, means: { cold: means(cold), repeat: means(repeat) }, contrasts };
}

export function timing(sample, blocks) {
  const cells = {};
  for (const link of Object.keys(links)) for (const cache of caches) {
    const rows = blocks.filter(b => b.link === link && b.cache === cache);
    same(rows.length, 48);
    const arms = map(labels, k => {
      const a = rows.map(r => r.arms[k]);
      return { visits: a.length, hero: quantiles(a.map(r => r.hero)), load: quantiles(a.map(r => r.load)),
        workerFree: a.filter(r => r.workers === 0).length,
        pixelHits: k === "cached" && cache === "repeat" ? a.filter(r => !r.workers).length : null,
        verifiedSlots: a.filter(r => r.storage === "verified").length };
    });
    const contrasts = map(controls, k => {
      const pairs = rows.map(({ scene, pass, arms: a }) => ({ scene, pass, a: a.cached.hero, b: a[k].hero }));
      const r = estimate(sample, pairs, "p75");
      const a = arms.cached.hero, b = arms[k].hero;
      const median = a.p50 / b.p50, tail = a.p90 / b.p90;
      return { ...r, median, tail, pass: r.upper < .95 && median < 1 && tail <= 1.05 };
    });
    cells[link + "/" + cache] = { arms, contrasts };
  }
  return cells;
}

// A failed study remains failed. The valid pairs below describe surviving
// observations only. They never enter a bootstrap, ratio or positive gate.
function incomplete(blocks) {
  return map(Object.keys(links).flatMap(link => caches.map(c => link + "/" + c)), key => {
    const rows = blocks.filter(b => b && b.link + "/" + b.cache === key);
    return map(labels, k => {
      const kept = rows.map(b => b.arms[k]).filter(Boolean);
      return { observations: kept.length, expected: 48, hero: kept.length ? quantiles(kept.map(p => p.hero)) : null,
        body: sum(kept.map(p => p.cost.body)) };
    });
  });
}

function preparation(plan) {
  const { screens } = plan;
  const sumField = fn => sum(screens.map(fn));
  const png = map(["original", "plain9", "filtered9"], key =>
    sumField(s => s.media.variants.find(v => v.family === key).bytes));
  const encode = map(screens[0].media.variants.slice(1).map(v => v.family), key =>
    quantiles(screens.map(s => s.media.variants.find(v => v.family === key).encodeMs)));
  const nativeSearch = map(["avif", "webp", "jxl"], codec => quantiles(screens.map(s =>
    sum(s.media.variants.filter(v => v.codec === codec).map(v => v.encodeMs)))));
  return { png, nativeMs: encode, searchMs: nativeSearch,
    fitMs: quantiles(screens.map(s => s.media.kino.details.fitMs)),
    encoderMs: quantiles(screens.map(s => {
      const k = s.media.kino, d = k.details;
      return d.fitMs + d.packMs + d.verifyMs + k.repackMs;
    })) };
}

export function report(plan, raw) {
  const { blocks, ...result } = replay(plan, raw);
  const valid = !result.errors.length;
  const decision = { valid, transfer: false, speed: false, both: false, includingJxl: false, broadSpeed: false };
  const costs = preparation(plan);
  if (!valid) return { ...result, ...costs, decision, surviving: incomplete(blocks) };
  const sample = sampling(names, "kino-open-1", 28);
  const bytes = bills(sample, blocks), cells = timing(sample, blocks);
  decision.transfer = ["avif", "webp"].every(k => bytes.contrasts[k].pass);
  const speed = (k, link = "regular") => cells[link + "/cold"].contrasts[k].pass;
  decision.speed = ["avif", "tiled", "webp"].every(k => speed(k));
  decision.both = decision.speed && decision.transfer;
  decision.includingJxl = decision.both && bytes.contrasts.jxl.pass && speed("jxl");
  decision.broadSpeed = Object.keys(links).every(link => controls.every(k => speed(k, link)));
  return { ...result, ...costs, decision, bytes, cells };
}

if (isMain(import.meta)) {
  const [plan, raw] = process.argv.slice(2);
  assert(plan && raw, "usage: audit.mjs PLAN ARCHIVE");
  console.log(JSON.stringify(report(unpack(plan), unpack(raw)), null, 2));
}
