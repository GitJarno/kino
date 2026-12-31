import test from "node:test";
import assert from "node:assert/strict";
import { sampling } from "../scorecard/matched.mjs";
import { bills, timing } from "./audit.mjs";
import { markup } from "./page.mjs";
import { design, labels, photos } from "./plan.mjs";
import { sequence } from "./registry.mjs";
import { bill } from "./validate.mjs";

const same = assert.deepEqual;
const names = photos().map(r => r.scene);

test("every page uses natural geometry and the public decoder or an eager native image", () => {
  for (const row of photos()) for (const k of ["reference", ...labels]) {
    const page = markup(row, k);
    assert(page.includes('width="' + row.width + '" height="' + row.height + '"'));
    assert.equal(page.split('elementtiming="hero"').length, 2);
    assert(!page.includes("https:"));
    if (k === "cached") {
      assert.match(page, /<canvas hidden elementtiming="hero" id="kino-hero"/);
      assert(page.includes('data-rgba="' + row.rgba + '"'));
      for (const path of ["image.kino", "fallback.png", "decoder.js"]) assert(page.includes("./" + path));
      assert(page.includes("caches.match"));
    } else {
      assert.match(page, /<img id="kino-hero" loading="eager"/);
      assert.match(page, /fetchpriority="high"/);
      assert(!page.includes("<script") && !page.includes(".kino"));
    }
  }
  same(sequence().length, 720);
});

test("charge duplicated transfers and fallback bytes before rejecting that comparison", () => {
  const paths = ["/", "/image.kino", "/decoder.js", "/image.kino", "/fallback.png"];
  const requests = paths.map((path, i) => ({ path, bytes: i + 1 }));
  same(bill({ requests }), { body: 15, decoder: 3, image: 6, document: 1, fallback: 5, count: 5 });
});

test("the public score requires strong bytes, median, p75 uncertainty and a bounded tail", () => {
  const resamples = sampling(names, "kino-open-1", 28);
  const blocks = design().flatMap(({ scene, pass, link }) => ["cold", "repeat"].map(cache => {
    const arms = {};
    for (const k of labels) {
      const kino = k === "cached", cold = cache === "cold";
      const image = cold ? kino ? 50 : 100 : 0, decoder = Number(kino && cold) * 5;
      const body = 10 + image + decoder, x = names.indexOf(scene);
      const hero = kino ? (cold && link === "regular" && x < 3 ? 110 : 75) : 100;
      arms[k] = { hero, workers: 0, load: 10,
        cost: { body, image, decoder, document: 10, count: 1, fallback: 0 } };
    }
    return { scene, pass, link, cache, arms };
  }));
  const r = bills(resamples, blocks), t = timing(resamples, blocks);
  same([r.cold.cached.body, r.repeat.cached.body, r.contrasts.avif.wins], [1560, 240, 24]);
  assert(r.contrasts.avif.pass);
  const reg = t["regular/cold"].contrasts.avif;
  same([reg.ratio, reg.tail, reg.pass], [.75, 1.1, false]);
  assert(t["constrained/cold"].contrasts.jxl.pass);
  const changed = blocks.map(b => ({ ...b, arms: { ...b.arms, cached: b.arms.avif } }));
  same(bills(resamples, changed).contrasts.avif.pass, false);
});
