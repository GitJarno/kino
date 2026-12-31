// Serve a single visible photograph. Both paths use the public packer's
// markup. Native controls are eager, fetchpriority=high, and script-free.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { documents, runtime } from "../../../web/scripts/pack-web.mjs";
import { describe } from "../receipts.mjs";
import { resource } from "../transport.mjs";
import { choose, fingerprint, labels } from "./plan.mjs";

const same = assert.deepEqual;
const get = path => JSON.parse(readFileSync(path));
export const arms = ["reference", ...labels];
const codecs = { reference: "png", avif: "avif", tiled: "avif", webp: "webp", jxl: "jxl", cached: "kino" };
export const pathFor = k => "/image." + codecs[k];
const entry = ({ bytes, sha256 }) => ({ bytes, sha256 });

export function markup(row, k) {
  assert(arms.includes(k));
  const { width, height, rgba } = row, kino = k === "cached";
  const { plain, enhanced } = documents({ width, height, image: "image.kino", module: "decoder.js",
    native: kino ? "fallback.png" : pathFor(k).slice(1), alt: "", pixels: rgba, publicCache: true, preloadMiss: true });
  const result = kino ? enhanced.replace("<canvas hidden", '<canvas hidden elementtiming="hero"') :
    plain.replace("<img ", '<img id="kino-hero" loading="eager" elementtiming="hero" ');
  same(result.split('elementtiming="hero"').length, 2);
  return result;
}

export function code() {
  const script = runtime("KNL4", true);
  return { raw: fingerprint(script), response: resource("application/javascript", script) };
}

function checkFile(f) {
  assert(Number.isSafeInteger(f.bytes) && f.bytes > 0);
  assert.match(f.sha256, /^[0-9a-f]{64}$/);
}

// Validate all candidates, including the ones that lost, before seeking
// files on disk. A stored name must never be treated as an arbitrary path.
export function check(row, media) {
  const { kino, variants, versions } = media;
  const { details, tools, seed, steps, info, asset } = kino;
  same([kino.scene, kino.rgba, tools.node, tools.sharp, seed, steps, details.flags],
    [row.scene, row.rgba, versions.node, versions.sharp.sharp, 0, 16000, 1]);
  for (const k of ["source", "wasm", "oracle"]) same(details[k], row.rgba);
  for (const k of ["fitMs", "packMs", "verifyMs"]) assert(Number.isFinite(details[k]) && details[k] > 0);
  for (const k of ["sha256", "params"]) assert.match(details[k], /^[0-9a-f]{64}$/);
  assert(Number.isFinite(kino.repackMs) && kino.repackMs > 0);
  checkFile(asset);
  same([info.width, info.height, info.bytes, info.profile, info.cuts.length],
    [row.width, row.height, asset.bytes, "KNL4", 5]);
  same([info.cuts[0], info.cuts.at(-1)], [0, row.height]);
  assert(info.cuts.every((v, i, a) => Number.isSafeInteger(v) && (!i || v > a[i - 1])));
  const selected = choose(row, variants);
  const witness = variants.at(-1).tools;
  if (witness) same(witness, { cjxl: versions.cjxl, djxl: versions.djxl });
  return { ...selected, reference: variants[0], cached: { ...asset, file: "image.kino" } };
}

export function verifyBodies(row, media, bodies, script) {
  const winners = check(row, media);
  checkFile(script);
  same(Object.keys(bodies), arms);
  for (const k of arms) {
    const html = resource("text/html", markup(row, k), false);
    const expected = { "/": fingerprint(html.body), [pathFor(k)]: entry(winners[k]) };
    if (k === "cached") {
      expected["/decoder.js"] = script;
      expected["/fallback.png"] = entry(winners.reference);
    }
    same(bodies[k], expected);
  }
  return winners;
}

export function build(root, row, script) {
  const dir = join(root, row.scene), base = get(join(dir, "lossless.json"));
  same([base.scene, base.split, base.original, base.reference, base.master, base.width, base.height],
    [row.scene, "kodak", "png", row.reference, row.reference, row.width, row.height]);
  const variants = base.records.concat(get(join(dir, "extra/receipt.json")));
  const media = { kino: get(join(dir, "kino/receipt.json")), variants, versions: base.versions };
  const winners = check(row, media);
  const bytes = new Map();
  for (const [i, v] of [...variants, winners.cached].entries()) {
    const folder = i === variants.length ? "kino" : i >= 11 ? "extra" : "";
    const data = readFileSync(join(dir, folder, v.file));
    same(fingerprint(data), entry(v));
    bytes.set(v.file, data);
  }
  const pages = {}, bodies = {};
  for (const k of arms) {
    const kino = k === "cached";
    const response = resource(kino ? "application/octet-stream" : "image/" + codecs[k], bytes.get(winners[k].file));
    const routes = new Map([["/", resource("text/html", markup(row, k), false)], [pathFor(k), response]]);
    if (kino) {
      routes.set("/decoder.js", script.response);
      routes.set("/fallback.png", resource("image/png", bytes.get(winners.reference.file)));
    }
    pages[k] = routes;
    bodies[k] = describe(routes);
  }
  verifyBodies(row, media, bodies, fingerprint(script.response.body));
  return { pages, media, bodies };
}
