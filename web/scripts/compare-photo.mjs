// Build an offline instrument, never a deployable page. The native
// comparator may use reversible 10-bit AVIF. It is not a fallback image.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { join } from "node:path";
import { decodeParallel } from "../src/parallel.js";
import { isMain } from "./is-main.mjs";
import { staticInput } from "./static-input.mjs";

const require = createRequire(import.meta.url);
const file = name => readFile(join(import.meta.dirname, name), "utf8");
const digest = (data, format = "hex") => createHash("sha256").update(data).digest(format);
const escape = text => text.replaceAll("&", "&amp;").replaceAll('"', "&quot;")
  .replaceAll("<", "&lt;").replaceAll(">", "&gt;");
const number = n => n.toLocaleString("en-US");
const labels = { avif: "AVIF", png: "PNG", webp: "WebP" };

export function fill(template, values) {
  // One pass. Never interpret placeholders in author-supplied descriptions.
  return template.replace(/@@([A-Z_]+)@@/g, (_, key) => {
    assert(Object.hasOwn(values, key), "unknown placeholder");
    return values[key];
  });
}

export async function compare(kino, native, source, alt, credit = "") {
  assert(typeof alt === "string" && alt.trim() && !alt.includes("\0") && !credit.includes("\0"),
    "describe the photograph for screen reader users");
  const sharp = require("sharp"), esbuild = require("esbuild");
  const image = bytes => sharp(bytes, { limitInputPixels: 2097152 });
  const raw = picture => picture.toColourspace("srgb").ensureAlpha().raw().toBuffer();
  const original = image(source), input = await original.metadata();
  staticInput(source, input, { allowJpeg: true });
  const { width, height } = input;
  const rgba = await raw(original);
  const bytes = decodeParallel(kino, { width, height }).rgba;
  assert(Buffer.from(bytes).equals(rgba), "Kino pixels differ from the source");

  const other = image(native), meta = await other.metadata();
  assert.deepEqual([meta.width, meta.height], [width, height]);
  const format = meta.format === "heif" && meta.compression === "av1" ? "avif" : meta.format;
  assert(Object.hasOwn(labels, format) && (meta.pages ?? 1) === 1 && (meta.orientation ?? 1) === 1 &&
    !meta.hasProfile && !meta.exif && !meta.xmp && !meta.iptc && !meta.comments?.length,
  "expected a single stripped AVIF, WebP or PNG file");
  assert((await raw(other)).equals(rgba), "native pixels differ from the source");
  // An original photograph can contain identifying metadata. Rebuild
  // the witness from pixels and include no source paths or original bytes.
  const reference = await sharp(rgba, { raw: { width, height, channels: 4 } })
    .removeAlpha().png({ compressionLevel: 3 }).toBuffer();
  assert((await raw(image(reference))).equals(rgba));
  const hash = digest(rgba), label = labels[format];
  const proof = JSON.stringify({ width, height, expected: hash, mime: "image/" + format, label,
    native: Buffer.from(native).toString("base64"), kino: Buffer.from(kino).toString("base64"),
    reference: reference.toString("base64") });

  const folder = "photo-view/";
  const bundle = esbuild.buildSync({ entryPoints: [join(import.meta.dirname, folder, "view.js")],
    write: false, minify: true, target: "es2022", format: "iife", bundle: true });
  const js = bundle.outputFiles[0].text.trim();
  const css = (await file(folder + "style.css")).trim() +
    "\n:root{--width:" + width + "px;--fit:" + (70 * width / height) + "vh}";
  assert(!/<\/script/i.test(js + proof) && !/<\/style/i.test(css));
  const delta = 1 - kino.length / native.length;
  return fill(await file(folder + "index.html"), {
    WIDTH: width, HEIGHT: height, FORMAT: label, EXT: format, NATIVE: number(native.length),
    KINO: number(kino.length), ALT: escape(alt), CREDIT: escape(credit),
    RATE: delta === 0 ? "Equal" : (Math.abs(delta) * 100).toFixed(1) + "%",
    DIRECTION: delta === 0 ? "file sizes" : delta > 0 ? "smaller" : "larger",
    HASH: hash, PROOF: proof, CSS: css, CSS_HASH: digest(css, "base64"), JS: js, JS_HASH: digest(js, "base64"),
  });
}

if (isMain(import.meta)) {
  const [kino, native, source, output, alt, credit, ...rest] = process.argv.slice(2);
  assert(kino && native && source && output && alt && !rest.length,
    "usage: compare-photo.mjs PHOTO.kino NATIVE SOURCE NEW.html ALT [CREDIT]");
  const html = await compare(await readFile(kino), await readFile(native), await readFile(source), alt, credit);
  await writeFile(output, html, { flag: "wx" });
}
