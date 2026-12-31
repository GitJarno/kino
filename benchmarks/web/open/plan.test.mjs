import test from "node:test";
import assert from "node:assert/strict";
import { check } from "./source.mjs";
import { choose, design, labels, photos, records } from "./plan.mjs";

test("the public manifest includes all 24 originals and rejects other input", () => {
  const rows = photos();
  assert.equal(rows.filter(r => r.height === 768).length, 6);
  assert.throws(() => check(Buffer.alloc(rows[0].bytes), rows[0]), assert.AssertionError);
});

test("every photo and link gets both directions of a five-way matched trial", () => {
  const a = design();
  assert.equal(a.length, 144);
  assert.deepEqual(design(), a);
  const blocks = Map.groupBy(a, r => r.scene + "/" + r.link);
  assert.equal(blocks.size, 72);
  for (const legs of blocks.values()) {
    assert.deepEqual(legs.map(r => r.pass), [0, 1]);
    assert.deepEqual(legs[0].arms.toSorted(), labels.toSorted());
    assert.deepEqual(legs[1].arms, legs[0].arms.toReversed());
  }
});

test("require all 18 native variants, exactness and valid signaling before selection", () => {
  const p = photos()[0];
  const a = records.map(([codec, family], i) => {
    const rev = family.startsWith("ycgco");
    return { codec, family, exact: true, bytes: i ? 100 - i : p.bytes, sha256: p.reference,
      file: (i ? (i < 11 ? "exact-source-" : "") + family : "source") + "." + codec,
      encodeMs: i || null, fill: "source", rgba: p.rgba,
      info: [{ codec_name: "av1", width: p.width, height: p.height, pix_fmt: rev ? "yuv444p10le" : "gbrp",
        color_space: rev ? "ycgco-re" : "gbr", color_primaries: "bt709", color_transfer: "iec61966-2-1", color_range: "pc" }],
      tileGrid: family.endsWith("-tiles") ? [2, 2] : [1, 1] };
  });
  assert.equal(a.filter(v => v.codec === "avif").length, 11);
  const v = choose(p, a);
  assert.deepEqual([v.avif.family, v.tiled.family, v.webp.family, v.jxl.family],
    ["ycgco0-tiles", "ycgco0-tiles", "cwebp9", "cjxl10"]);
  for (const change of [x => x.pop(), x => x[2].exact = false, x => x[11].bytes = -1,
    x => x[16].tileGrid = [1, 1], x => x[16].info[0].color_range = "tv", x => x[5].file = "../bad.avif"]) {
    const copy = structuredClone(a);
    change(copy);
    assert.throws(() => choose(p, copy), assert.AssertionError);
  }
});
