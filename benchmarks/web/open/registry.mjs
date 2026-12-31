// Offline registry for the public study. A plan includes actual files,
// every PNG witness and the environment. No private inputs are needed.
import assert from "node:assert/strict";
import { hash } from "../receipts.mjs";
import { links } from "../transport.mjs";
import { verifyBodies } from "./page.mjs";
import { checksum, design, labels, photos } from "./plan.mjs";
import { protocolBytes, protocolFile } from "./provenance.mjs";
import { inspect } from "./validate.mjs";

const same = assert.deepEqual;
export const protocol = { version: 1, checksum, links, schedule: hash(design()) };

export const checks = [...labels, "avif/split", "tiled/split"];

export function checkDelivery(screen, browser, last) {
  const { row, bodies, page, probes } = screen;
  same(Object.keys(probes), checks);
  for (const key of checks) {
    const { pair, split } = probes[key], [arm, mode] = key.split("/");
    last = powerCheck(pair, last);
    inspect(pair, row, arm, bodies[arm], browser, page);
    if (mode === "split") {
      same(split.length, 1);
      const event = split[0];
      same(event.prefix, 1024);
      assert(Number.isFinite(event.start) && Number.isFinite(event.end) && event.end - event.start >= 98);
    } else same(split, []);
  }
  return last;
}

export function sequence() {
  return design().flatMap(({ arms, ...b }, index) => arms.map(arm => ({ ...b, index, arm })));
}

export function powerCheck(pair, end) {
  const { power } = pair;
  assert(Number.isSafeInteger(power.when) && power.when >= end);
  assert(Number.isSafeInteger(power.utc) && power.utc > 0);
  assert(power.load.length === 3 && power.load.every(n => Number.isFinite(n) && n >= 0));
  assert([null, 0, 1, 2, 3].includes(power.thermal));
  assert(["AC", "battery", "unknown"].includes(power.source));
  assert(Number.isSafeInteger(pair.end) && pair.end >= pair.start && pair.start >= power.when);
  return pair.end;
}

export function verify(plan, full = false) {
  const { host, script, screens } = plan;
  const rows = photos();
  same([plan.protocol, plan.pilot, screens.length], [protocol, false, rows.length]);
  assert.match(plan.revision, /^[a-f0-9]{40}$/);
  assert.match(host.browser, /^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$/);
  for (const key of ["shell", "nodeBinary", "protocolFile"]) assert.match(host[key], /^[0-9a-f]{64}$/);
  same([host.protocolFile, protocolBytes()], [protocolFile, protocolFile]);
  if (full || plan.program) {
    assert(plan.program);
    same(plan.program["benchmarks/web/open/PROTOCOL.md"], protocolFile);
    for (const file of ["collect", "validate", "page", "audit", "registry", "observe", "plan"])
      assert.match(plan.program["benchmarks/web/open/" + file + ".mjs"], /^[0-9a-f]{64}$/);
    for (const [k, d] of Object.entries(plan.program)) {
      assert(/^(web|benchmarks\/web)\/[a-zA-Z0-9_.\/-]+$/.test(k) && !k.includes(".."));
      assert.match(d, /^[a-f0-9]{64}$/);
    }
  }
  assert.match(script.raw.sha256, /^[0-9a-f]{64}$/);
  assert(script.raw.bytes > script.body.bytes);
  const items = new Map();
  let end = 0;
  for (const [i, screen] of screens.entries()) {
    const { row, media, bodies, pair, page } = screen;
    same(row, rows[i]);
    same(media.versions, screens[0].media.versions);
    same(media.kino.tools, screens[0].media.kino.tools);
    const winners = verifyBodies(row, media, bodies, script.body);
    end = powerCheck(pair, end);
    inspect(pair, row, "reference", bodies.reference, host.browser, page);
    if (full || plan.program) end = checkDelivery(screen, host.browser, end);
    else assert(!screen.probes);
    items.set(row.scene, { ...screen, winners });
  }
  same(new Set(screens.map(s => s.page)).size, rows.length);
  return { items, end };
}
