// End an already observed page block. Nothing here participates in a
// navigation, capture, cache probe or assertion about the delivered pixels.
import assert from "node:assert/strict";
import { ChildProcess } from "node:child_process";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";

const require = createRequire(import.meta.url);
export const graceMs = 1000;

// Playwright 1.59.1's in-process launcher exposes the same child-bound
// cleanup used on a normal close timeout. Never look up or signal a PID.
// Other versions, connections and persistent profiles use ordinary close.
function localChild(browser, dedicated = false) {
  if (process.platform !== "darwin" || (!dedicated && browser.contexts().length) ||
      require("playwright/package.json").version !== "1.59.1") return;
  const owner = browser._connection?.toImpl?.(browser);
  const child = owner?.options?.browserProcess?.process;
  if (typeof owner?.killForTests !== "function" || !(child instanceof ChildProcess) ||
      !process.env.CHROME_PATH || child.spawnfile !== process.env.CHROME_PATH) return;
  const args = child.spawnargs, profiles = args.filter(a => a.startsWith("--user-data-dir="));
  const prefix = "--user-data-dir=" + join(tmpdir(), "playwright_chromiumdev_profile-");
  if (!args.includes("--remote-debugging-pipe") || !args.includes("--headless") ||
      profiles.length !== 1 || !profiles[0].startsWith(prefix) ||
      !/^[a-zA-Z0-9]{6}$/.test(profiles[0].slice(prefix.length))) return;
  return { live: () => child.exitCode === null && child.signalCode === null,
    finish: () => owner.killForTests() };
}

// Only for a browser launched solely for this observation pair. A timed-out
// renderer may leave an open context. Retain all child and profile checks.
export async function finishPair(browser) {
  let local;
  try { local = localChild(browser, true); } catch { /* use ordinary shutdown */ }
  const status = await finishClose(browser.close(), local, 15000);
  assert(!browser.isConnected());
  return status;
}

export async function finishClose(closing, local, grace = graceMs) {
  if (!local) {
    await closing;
    return "ordinary";
  }
  let timer;
  try {
    const expired = await Promise.race([closing.then(() => false),
      new Promise(resolve => { timer = setTimeout(() => resolve(true), grace); })]);
    if (expired && local.live()) {
      await local.finish();
      await closing;
      return "deadline";
    }
    await closing;
    return "graceful";
  } finally { clearTimeout(timer); }
}

export async function closePageBlock(browser) {
  const started = performance.now();
  let local;
  try { local = localChild(browser); } catch { /* fall back to ordinary close */ }
  const status = await finishClose(browser.close(), local);
  assert(!browser.isConnected());
  return { status, elapsedMs: performance.now() - started };
}
