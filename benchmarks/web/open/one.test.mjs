import assert from "node:assert/strict";
import test from "node:test";
import { compareFiles, original, parse, witness } from "./one.mjs";
import { fingerprint, photos } from "./plan.mjs";

test("the one-photo trial binds the row and needs an explicit source", () => {
  for (const args of [[], ["kodim01", "out"], ["kodim25", "out", "--fetch"],
    ["kodim1", "out", "--fetch"], ["kodim01", "out", "--skip"], ["kodim01", "out", "a", "b"]])
    assert.throws(() => parse(args));
  assert.equal(parse(["kodim24", "out", "--fetch"]).index, 23);
  assert.equal(parse(["kodim03", "out", "./a.png"]).index, 2);
});

test("reproduce each first-visit bill and disclose drift, including a non-winning file", () => {
  for (const row of photos()) {
    const before = original(row), result = compareFiles(before, before);
    assert(result.matches);
    const k = result.costs.cached;
    assert.equal(k.image, before.media.kino.asset.bytes);
    assert.equal(k.firstVisitBody, k.image + k.html + before.bodies.cached["/decoder.js"].bytes);
    assert.equal(result.costs.tiled.decoder, 0);
    const changed = structuredClone(before);
    changed.media.variants[1].bytes++;
    changed.bodies.cached["/decoder.js"].sha256 = "9".repeat(64);
    const after = compareFiles(changed, before);
    assert(!after.matches);
    assert.equal(after.differences.length, 2);
    changed.media.variants.pop();
    assert.throws(() => compareFiles(changed, before));
  }
});

test("the viewer uses the checked normalized PNG and cannot substitute the original", () => {
  const bytes = Buffer.from("normalized"), sample = { codec: "png", family: "plain9",
    file: "exact-source-plain9.png", exact: true, ...fingerprint(bytes) };
  const meta = { variants: [sample] };
  assert.equal(witness(meta, bytes), bytes);
  assert.throws(() => witness(meta, Buffer.from("tagged")));
  for (const change of [{ file: "source.png" }, { exact: false }, { family: "original" }])
    assert.throws(() => witness({ variants: [{ ...sample, ...change }] }, bytes));
});
