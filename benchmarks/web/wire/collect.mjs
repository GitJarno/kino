// Read the TLS stream meter after the first tab closes and again after the second, before context cleanup.
import assert from "node:assert/strict";
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { cpus, release } from "node:os";
import { isMain } from "../../../web/scripts/is-main.mjs";
import { cleanRevision, collectPair, failure, gpuFlags } from "../instruments.mjs";
import { observePhoto } from "../open/observe.mjs";
import { build, code } from "../open/page.mjs";
import { viewport } from "../open/plan.mjs";
import { compress, digest } from "../receipts.mjs";
import { testOrigin } from "./counter.mjs";
import { arm, order } from "./design.mjs";
import { checkHost, inspectTraffic, sources } from "./report.mjs";

const same = assert.deepEqual;
const line = obj => JSON.stringify(obj) + "\n";

export function measured(take, meter, cuts) {
  return async (browser, host, ...args) => {
    let at = 0, external = false;
    const scoped = { ...host, requests: {
      set length(n) { same(n, 0); at = host.requests.length; },
      slice() { return host.requests.slice(at); },
    } };
    const wrapper = {
      async newContext(options) {
        const c = await browser.newContext(options);
        c.on("request", r => {
          const u = new URL(r.url());
          if (u.protocol !== "data:" && u.origin !== host.url) external = true;
        });
        let opened = 0, attempts = 0;
        return {
          addInitScript: (...a) => c.addInitScript(...a),
          newCDPSession: (...a) => c.newCDPSession(...a),
          async newPage() {
            if (++attempts !== opened + 1) throw Error("previous page did not open");
            if (opened === 1) cuts.push(await meter.cutoff());
            const page = await c.newPage();
            opened++;
            return page;
          },
          async close() {
            try { if (opened === 2) cuts.push(await meter.cutoff()); }
            finally { await c.close(); }
          },
        };
      },
    };
    const result = await take(wrapper, scoped, ...args);
    assert(!external, "request outside the metered origin");
    return result;
  };
}

async function setup(plan, root) {
  const script = code();
  return scene => {
    const screen = plan.items.get(scene);
    const data = build(root, screen.row, script);
    same(data.bodies, screen.bodies);
    return { routes: k => data.pages[k], take: observePhoto(screen.row), view: viewport };
  };
}

async function run(mode, kind, root, log, archive, extra) {
  assert(["pilot", "collect"].includes(mode) && kind === "kodak" && root && log && archive);
  const pilot = mode === "pilot", plan = sources(kind, extra);
  const shell = process.env.CHROME_PATH;
  assert(shell && !existsSync(archive));
  const host = { shell: digest(readFileSync(shell)), flags: gpuFlags(),
    playwright: createRequire(import.meta.url)("playwright/package.json").version,
    node: process.version, os: release(), platform: process.platform, cpu: cpus()[0].model };
  checkHost(plan.host, host);
  const revision = cleanRevision();
  const buildScene = await setup(plan, root);
  const all = order([...plan.items.keys()]);
  const trials = pilot ? all.slice(0, 7) : all;
  const header = { version: 2, kind, pilot, plan: plan.id, revision, browser: plan.browser, host };
  let done = 0;
  if (existsSync(log)) {
    const rows = readFileSync(log, "utf8").trim().split("\n").map(s => JSON.parse(s));
    same(rows[0], header);
    done = rows.length - 1;
    assert(done <= trials.length);
    for (let i = 0; i < done; i++) same(rows[i + 1].trial, trials[i]);
  } else {
    writeFileSync(log, line(header), { flag: "wx" });
  }
  const cache = new Map();
  for (let i = done; i < trials.length; i++) {
    const trial = trials[i];
    if (!cache.has(trial.scene)) cache.set(trial.scene, buildScene(trial.scene));
    const { routes, take, view } = cache.get(trial.scene);
    const key = arm(trial.label), cuts = [];
    const origin = await testOrigin(routes(key));
    let pair, error = null;
    try {
      pair = await collectPair(shell, { url: origin.url, cert: origin.cert, requests: origin.requests },
        "regular", view, measured(take, origin, cuts));
      inspectTraffic(plan, trial, pair, cuts);
    } catch (e) {
      error = failure(e);
      if (!pair) throw e;
    } finally {
      await origin.close();
    }
    appendFileSync(log, line({ trial, pair, cuts, error }));
    console.log(mode, kind, `${i + 1}/${trials.length}`, trial.scene, trial.label, error ? "FAIL" : "ok");
  }
  const rows = readFileSync(log, "utf8").trim().split("\n").map(s => JSON.parse(s));
  same(rows.length, trials.length + 1);
  compress(archive, { ...header, records: rows.slice(1) });
}

if (isMain(import.meta)) {
  const [mode, kind, root, log, archive, extra] = process.argv.slice(2);
  assert(process.argv.length >= 7 && process.argv.length <= 8,
    "usage: collect.mjs pilot|collect kodak WORK LOG ARCHIVE [PREFLIGHT]");
  await run(mode, kind, root, log, archive, extra);
}
