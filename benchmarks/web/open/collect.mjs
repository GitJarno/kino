// Run from a clean checkout after the encoders finish. The pilot and
// PNG qualification collect no samples for the timing comparison.
import assert from "node:assert/strict";
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { cpus, release } from "node:os";
import { isMain } from "../../../web/scripts/is-main.mjs";
import { cleanRevision, collectPair, gpuFlags } from "../instruments.mjs";
import { compress, digest, hash, unpack } from "../receipts.mjs";
import { origin } from "../transport.mjs";
import { observePhoto } from "./observe.mjs";
import { build, code, pathFor } from "./page.mjs";
import { fingerprint, labels, photos, viewport } from "./plan.mjs";
import { program } from "./provenance.mjs";
import { checks, protocol, sequence, verify } from "./registry.mjs";
import { inspect, invalidity } from "./validate.mjs";

const same = assert.deepEqual;
const require = createRequire(import.meta.url);
const line = obj => JSON.stringify(obj) + "\n";
const put = (file, obj) => writeFileSync(file, line(obj), { flag: "wx", flush: true });
const append = (file, obj) => appendFileSync(file, line(obj), { flush: true });

function hostInfo() {
  const sha = f => digest(readFileSync(f));
  return { node: process.version, brotli: process.versions.brotli, nodeBinary: sha(process.execPath),
    shell: sha(process.env.CHROME_PATH), cpu: cpus()[0].model, platform: process.platform, os: release(),
    flags: gpuFlags, playwright: require("playwright/package.json").version, sharp: require("sharp").versions,
    esbuild: require("esbuild").version, protocolFile: sha(new URL("./PROTOCOL.md", import.meta.url)) };
}

async function qualify(host, root, script, pilot, revision, log, archive) {
  const header = { protocol, revision, host: hostInfo(), pilot, program: program(),
    script: { raw: script.raw, body: fingerprint(script.response.body) } };
  put(log, header);
  const screens = [];
  for (const row of photos().slice(0, pilot ? 1 : undefined)) {
    const { pages, bodies, media } = build(root, row, script);
    const take = observePhoto(row);
    const pair = await collectPair(host, pages.reference, "fast", take, viewport);
    const page = pair.results[0]?.screens[0]?.page;
    const screen = { row, media, bodies, pair, page, probes: {} };
    append(log, screen);
    header.host.browser ??= pair.browser;
    inspect(pair, row, "reference", bodies.reference, header.host.browser, page);
    screens.push(screen);
    console.log(new Date().toISOString(), row.scene, "PNG", pair.browser);
    for (const key of checks) {
      const [arm, mode] = key.split("/");
      const routes = new Map(pages[arm]), split = [];
      if (mode === "split") {
        const path = pathFor(arm);
        routes.set(path, { ...routes.get(path), splitProbe: true, witness: split });
      }
      const probe = await collectPair(host, routes, pilot ? "regular" : "fast", take, viewport);
      const record = screen.probes[key] = { pair: probe, split };
      append(log, { scene: row.scene, key, ...record });
      const costs = inspect(probe, row, arm, bodies[arm], header.host.browser, page);
      if (pilot) console.log(key, "matched", costs.map(r => [r.cost.body, r.workers]));
    }
  }
  if (!pilot) {
    const plan = { ...header, screens };
    verify(plan, true);
    compress(plan, archive);
  }
}

async function collect(host, root, script, revision, log, archive, file) {
  const plan = unpack(file), { items } = verify(plan, true);
  same(revision, plan.revision, "qualify and collect from the same commit");
  same(program(), plan.program);
  same({ ...hostInfo(), browser: plan.host.browser }, plan.host);
  same({ raw: script.raw, body: fingerprint(script.response.body) }, plan.script);
  const header = { revision, plan: hash(plan), program: hash(plan.program), protocol };
  put(log, header);
  const blocks = sequence();
  let current = -1, pages;
  for (const trial of blocks) {
    const { scene, link, arm, index } = trial;
    const { row, media, bodies, page } = items.get(scene);
    if (index !== current) {
      const batch = build(root, row, script);
      same([batch.media, batch.bodies], [media, bodies]);
      pages = batch.pages;
      current = index;
    }
    const pair = await collectPair(host, pages[arm], link, observePhoto(row), viewport);
    let valid = false, reason = null;
    try {
      inspect(pair, row, arm, bodies[arm], plan.host.browser, page);
      valid = true;
    } catch (e) {
      reason = invalidity(e);
      console.log("invalid", index, arm, reason);
    }
    append(log, { trial, pair, valid, reason });
    if (arm === blocks[(index + 1) * labels.length - 1].arm)
      console.log(new Date().toISOString(), index, scene, link);
  }
  const [copy, ...records] = readFileSync(log, "utf8").trimEnd().split("\n").map(line => JSON.parse(line));
  same(copy, header);
  same(records.map(r => r.trial), blocks);
  compress({ ...copy, records }, archive);
}

if (isMain(import.meta)) {
  const args = process.argv.slice(2);
  const [mode, root, log, archive, file] = args;
  const pilot = mode === "pilot";
  assert(["pilot", "qualify", "collect"].includes(mode) && args.length === (pilot ? 3 : mode === "collect" ? 5 : 4),
    "usage: MODE ROOT JOURNAL [ARCHIVE [PLAN]]");
  assert(root && log && !existsSync(log));
  if (!pilot) assert(archive && archive !== log && !existsSync(archive));
  assert(process.env.CHROME_PATH, "set CHROME_PATH");
  const revision = pilot ? null : cleanRevision(), script = code(), host = await origin();
  try {
    if (mode === "collect") await collect(host, root, script, revision, log, archive, file);
    else await qualify(host, root, script, pilot, revision, log, archive);
  } finally { host.close(); }
}
