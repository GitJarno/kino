// The standard receipt audit requires neither Sharp nor photo files.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { digest, unpack } from "../receipts.mjs";
import { verify } from "./registry.mjs";

const same = assert.deepEqual;
const path = new URL("../evidence/kodak-plan.json.br", import.meta.url);

test("verify all 24 package sets and 48 independent browser references", () => {
  assert.equal(digest(readFileSync(path)), "1f155e7721f4d734b8831bb1ee3fc375381af46d53d9946aaea88744bbd24e97");
  const plan = unpack(path), { items } = verify(plan);
  same(items.size, 24);
  const bytes = key => [...items.values()].reduce((s, row) => s + row.winners[key].bytes, 0);
  same(["cached", "avif", "tiled", "webp", "jxl"].map(bytes),
    [9453292, 11894025, 11956901, 11203870, 10140962]);
  for (const { winners } of items.values()) {
    for (const k of ["avif", "tiled", "webp", "jxl"]) assert(winners.cached.bytes < winners[k].bytes);
  }
  const screen = plan.screens[0];
  const finish = screen.pair.cleanup;
  screen.pair.cleanup = "ordinary";
  verify(plan);
  screen.pair.cleanup = "deadline";
  assert.throws(() => verify(plan));
  screen.pair.cleanup = finish;
  const file = plan.host.protocolFile;
  plan.host.protocolFile = "f".repeat(64);
  assert.throws(() => verify(plan));
  plan.host.protocolFile = file;
  screen.bodies.cached["/decoder.js"].bytes++;
  assert.throws(() => verify(plan));
  screen.bodies.cached["/decoder.js"].bytes--;
  screen.pair.results[1].screens[1].photo = "0".repeat(64);
  assert.throws(() => verify(plan));
});
