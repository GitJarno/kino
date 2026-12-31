// Rebuild one public comparison without a browser or website checkout.
// A fresh fit may differ across machines. Never replace a measured file.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { lstatSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { isMain } from "../../../web/scripts/is-main.mjs";
import { digest, unpack } from "../receipts.mjs";
import { build, code, pathFor } from "./page.mjs";
import { fingerprint, labels, photos } from "./plan.mjs";
import { check, fetchPhoto } from "./source.mjs";

const same = assert.deepEqual;
const pin = "b18c6daa3465e2867106a1a06b28e5813cfb160ed4607c6ad1c77c51378aacfa";
const sealed = new URL("../evidence/kodak-preflight.json.br", import.meta.url);

export function parse(args) {
  const [id, output, input] = args;
  const rows = photos(), index = rows.findIndex(r => r.scene === id);
  assert(args.length === 3 && index >= 0 && output && !output.startsWith("-") &&
    input && (input === "--fetch" || !input.startsWith("-")),
  "usage: one.mjs kodim01 NEW_DIRECTORY (LOCAL_PNG | --fetch)");
  return { row: rows[index], index, root: resolve(output), input };
}

export function original(row) {
  same(digest(readFileSync(sealed)), pin);
  const study = unpack(sealed);
  const screen = study.screens.find(v => v.row.scene === row.scene);
  same(screen.row, row);
  return screen;
}

export function compareFiles(built, archived) {
  const compact = v => ({ bytes: v.bytes, sha256: v.sha256 });
  const inventory = data => Object.fromEntries([
    ...data.media.variants.map(v => ["candidate/" + v.file, compact(v)]),
    ["candidate/image.kino", compact(data.media.kino.asset)],
    ...Object.entries(data.bodies).flatMap(([k, resources]) =>
      Object.entries(resources).map(([path, value]) => ["page/" + k + path, compact(value)])),
  ]);
  const a = inventory(built), b = inventory(archived);
  same(built.media.variants.length, 18);
  same(Object.keys(a).sort(), Object.keys(b).sort());
  const differences = [];
  for (const [key, file] of Object.entries(a))
    if (file.bytes !== b[key].bytes || file.sha256 !== b[key].sha256)
      differences.push({ key, actual: file, archived: b[key] });
  const costs = Object.fromEntries(labels.map(k => {
    const bill = built.bodies[k];
    const image = bill[pathFor(k)].bytes, html = bill["/"].bytes, decoder = bill["/decoder.js"]?.bytes ?? 0;
    return [k, { image, html, decoder, firstVisitBody: image + html + decoder }];
  }));
  return { costs, differences, matches: !differences.length };
}

// The original PNG may carry a gamma tag and a text chunk. Keep
// that original unchanged. Use the already verified untagged PNG
// control for the viewer, which admits only normalized image files.
export function witness(media, bytes) {
  const match = media.variants.filter(v => v.codec === "png" && v.family === "plain9");
  same(match.length, 1);
  const [{ file, exact, sha256, bytes: length }] = match;
  same([file, exact, fingerprint(bytes)], ["exact-source-plain9.png", true, { bytes: length, sha256 }]);
  return bytes;
}

export async function recreate({ row, index, input, root }) {
  const previous = original(row);
  assert(statSync(dirname(root)).isDirectory());
  assert(!lstatSync(root, { throwIfNoEntry: false }), "choose a new output directory");
  const source = input === "--fetch" ? await fetchPhoto(row) : readFileSync(input);
  check(source, row);
  const { main } = await import("../lossless-controls.mjs");
  const { extend } = await import("./extra.mjs");
  const { compare } = await import("../../../web/scripts/compare-photo.mjs");
  mkdirSync(root, { mode: 0o700 });
  const dir = join(root, row.scene);
  mkdirSync(dir);
  const write = (p, bytes) => writeFileSync(join(root, p), bytes, { flag: "wx" });
  const json = (p, value) => write(p, JSON.stringify(value, null, 2) + "\n");
  write(join(row.scene, "source.png"), source);
  json("sources.json", { rows: [{ ...row, master: row.reference }], split: "kodak", original: "png" });
  await main(root, "1");
  await extend(dir, row);
  execFileSync(process.execPath, [join(import.meta.dirname, "fit.mjs"), root, String(index), "24"],
    { stdio: "inherit" });
  const built = build(root, row, code());
  const result = compareFiles(built, previous);
  const image = k => built.pages[k].get(pathFor(k)).body;
  const png = witness(built.media, readFileSync(join(dir, "exact-source-plain9.png")));
  for (const k of ["avif", "webp"]) {
    const doc = await compare(image("cached"), image(k), png, "Kodak dataset photograph " + row.scene,
      "Kodak PhotoCD dataset · " + row.scene);
    write("compare-" + k + ".html", doc);
  }
  json("comparison.json", { row, ...result, media: built.media, bodies: built.bodies });
  return result;
}

if (isMain(import.meta)) {
  const result = await recreate(parse(process.argv.slice(2)));
  console.table(result.costs);
  console.log("File and estimated first-visit response bytes. cached = Kino KNL4. No timings collected.");
  console.log(result.matches ? "All candidate and response hashes match the archive." :
    "Hashes differ. See differences in comparison.json. This run cannot reproduce the original bytes.");
  if (!result.matches) process.exitCode = 1;
}
