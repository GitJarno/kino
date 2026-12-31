import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { createRequire } from "node:module";
import { test } from "node:test";
import { setTimeout as pause } from "node:timers/promises";
import { closePageBlock, finishClose, finishPair } from "./teardown.mjs";
import { unpack } from "./audit.mjs";
import { checkBlock } from "./study.mjs";
import { initializePageBlock, launch } from "./navigate.mjs";
import { origin } from "./transport.mjs";

test("ordinary shutdown never invokes the deadline callback or masks failure", async () => {
  const unexpected = { live: assert.fail, finish: assert.fail };
  assert.equal(await finishClose(Promise.resolve(), unexpected, 1), "graceful");
  await assert.rejects(finishClose(Promise.reject(Error("broken")), unexpected, 1), /broken/);
  const remote = { contexts: () => [], isConnected: () => false, close: async () => {} };
  assert.equal((await closePageBlock(remote)).status, "ordinary");
  assert.equal(await finishPair(remote), "ordinary");
  await assert.rejects(finishPair({ ...remote, isConnected: () => true }), assert.AssertionError);
  const child = { live: () => false, finish: assert.fail };
  assert.equal(await finishClose(pause(10), child, 1), "graceful");
});

test("deadline awaits both process cleanup and the pending browser close", async () => {
  const order = [];
  let release;
  const closing = new Promise(resolve => { release = resolve; });
  const child = { live: () => true, finish: async () => {
    order.push("finish");
    await pause(2);
    order.push("cleaned");
    setTimeout(() => { order.push("closed"); release(); }, 2);
  } };
  assert.equal(await finishClose(closing, child, 1), "deadline");
  assert.deepEqual(order, ["finish", "cleaned", "closed"]);
});

test("a main page block needs shutdown metadata and cannot end during the grace period", () => {
  const data = unpack(new URL("./evidence/development-pages.json.br", import.meta.url))["film-v4"];
  const { header, quality, blocks: [block] } = data;
  header.split = "confirmation";
  const check = () => checkBlock(block, header.schedule[0], quality[block.trial.scene], header);
  assert.throws(check, /missing page shutdown/);
  block.shutdown = { status: "deadline", elapsedMs: 200 };
  assert.throws(check, /early page shutdown/);
  block.shutdown.elapsedMs = 1001;
  check();
  block.shutdown.status = "ordinary";
  check();
  block.shutdown.elapsedMs = NaN;
  assert.throws(check);
});

test("the pinned local launcher removes its temporary profile before the next block", {
  skip: (!process.env.CHROME_PATH || process.platform !== "darwin") && "requires the study Mac and browser",
}, async t => {
  const require = createRequire(import.meta.url);
  if (require("playwright/package.json").version !== "1.59.1") return t.skip("different launcher");
  const host = await origin();
  t.after(() => host.close());
  const view = { width: 720, height: 480 };
  const browser = await launch(host, view);
  t.after(() => browser.close());
  const child = browser._connection.toImpl(browser).options.browserProcess.process;
  const profile = child.spawnargs.find(a => a.startsWith("--user-data-dir=")).slice("--user-data-dir=".length);
  assert(existsSync(profile));
  await initializePageBlock(browser, view);
  assert.equal(browser.contexts().length, 0);
  const result = await closePageBlock(browser);
  assert(["graceful", "deadline"].includes(result.status));
  assert(!browser.isConnected());
  assert(!existsSync(profile));
  assert(child.exitCode !== null || child.signalCode !== null);
  const pair = await launch(host, view);
  t.after(() => pair.close());
  const local = pair._connection.toImpl(pair).options.browserProcess.process;
  const path = local.spawnargs.find(a => a.startsWith("--user-data-dir=")).slice("--user-data-dir=".length);
  await (await pair.newContext()).newPage();
  assert.equal(pair.contexts().length, 1);
  assert(existsSync(path));
  assert(["graceful", "deadline"].includes(await finishPair(pair)));
  assert(!existsSync(path));
  assert(local.exitCode !== null || local.signalCode !== null);
});
