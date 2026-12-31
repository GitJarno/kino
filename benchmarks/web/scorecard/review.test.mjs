import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { records, renderReadmeBlock, summarize, verifyReadme } from "../review.mjs";

const data = records();
const summary = summarize(data);
const readme = readFileSync(new URL("../../../README.md", import.meta.url), "utf8");

test("pinned Kodak 24 and GB82 archives match README.md verbatim", () => {
  verifyReadme(readme, summary);
  assert.equal(summary.kodak.cached.imageBytes, 9453292);
  assert.equal(summary.kodak.cached.tlsFirst, 9823459);
  assert.equal(summary.kodak.cached.p75, 436);
  assert.equal(summary.kodak.avif.tlsFirst, 12060844);
  assert.equal(summary.kodak.tiled.p75, 500);
  assert.equal(summary.kodak.webp.repeatP75, 84);
  assert.equal(summary.gb82.totals.knl3, 6376001);
  assert.equal(summary.gb82.wins.jxl, 25);
  assert.equal(summary.gb82.firefox.learned.exact, 25);
  assert.equal(summary.gb82.firefox.avif.exact, 4);

  for (const [from, to] of [
    ["9,453,292", "9,453,291"],
    ["18.55%", "19.00%"],
    ["**436**", "**420**"],
    ["24/24", "23/24"],
    ["48/48", "47/48"],
    ["24.57%", "25.00%"],
    ["4/25", "25/25"],
  ]) {
    const edited = readme.replace(from, to);
    assert.notEqual(edited, readme);
    assert.throws(() => verifyReadme(edited, summary));
  }
});

test("mutated archive counters or pixels fail summary validation", () => {
  const copy = structuredClone(data);
  copy.wire.records[0].cuts[0].sockets[0].up += 1;
  assert.throws(() => summarize(copy));

  const copy2 = structuredClone(data);
  copy2.timing.records.find(r => r.trial.link === "regular").pair.results[0].rgba = "0".repeat(64);
  assert.throws(() => summarize(copy2));

  assert.match(renderReadmeBlock(summary), /Kodak 24/);
});
