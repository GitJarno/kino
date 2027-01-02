// Build an opaque photograph from a single normalized source. Price the
// complete page against the cheapest verified native alternative. A byte
// decision on a static page does not certify performance on a device.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { lstat, mkdir, readFile, stat, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { availableParallelism } from "node:os";
import { dirname, join } from "node:path";
import { parseArgs } from "node:util";
import { dimensions } from "../src/knl4-framing.js";
import { decodeParallel } from "../src/parallel.js";
import { isMain } from "./is-main.mjs";
import { fitParallel, prepareParallel } from "./knl3/prepare.mjs";
import { packWeb } from "./pack-web.mjs";
import { staticInput } from "./static-input.mjs";

const require = createRequire(import.meta.url);
const sha256 = b => createHash("sha256").update(b).digest("hex");
const usage = "usage: prepare-photo.mjs INPUT NEW_DIRECTORY ALT [--br] [--public-cache | --public-cache-wide] [--avif | --overlap] [--quick | --reuse PHOTO.kino]";
const options = { br: { type: "boolean" }, "public-cache": { type: "boolean" }, "public-cache-wide": { type: "boolean" },
  avif: { type: "boolean" }, overlap: { type: "boolean" }, quick: { type: "boolean" }, reuse: { type: "string" } };

function checkFit({ quick = false, reuse, overlap = false, avif }) {
  assert(typeof quick === "boolean" && !(quick && reuse), "--quick requires a fresh fit");
  assert(typeof overlap === "boolean" && !(overlap && (reuse || avif)), "--overlap requires a fresh fit without --avif");
}

export function parse(args) {
  const { values, positionals, tokens } = parseArgs({ args, options, allowPositionals: true, tokens: true });
  const flags = tokens.filter(t => t.kind === "option").map(t => t.name);
  const [input, dir, alt] = positionals;
  assert(positionals.length === 3 && input && dir && !alt.includes("\0") &&
    new Set(flags).size === flags.length && (values.reuse === undefined || values.reuse), usage);
  assert(!(values["public-cache"] && values["public-cache-wide"]), usage);
  checkFit(values);
  return { input, dir, alt, quick: !!values.quick, reuse: values.reuse, avif: !!values.avif, overlap: !!values.overlap, brotli: !!values.br,
    publicCache: !!(values["public-cache"] || values["public-cache-wide"]), ...(values["public-cache-wide"] && { wideCache: true }) };
}

export function pixels(rgba, width, height, cache, wideCache = false) {
  dimensions(width, height);
  assert(typeof wideCache === "boolean" && (!wideCache || cache === true), "wide pixel caching requires a public asset");
  if (wideCache) assert(width * height <= 1572864, "wide pixel cache limit is 1,572,864 pixels");
  else assert(!cache || width * height <= 786432, "public pixel cache limit is 786,432 pixels");
  assert(rgba.length === 4 * width * height, "expected sRGB RGBA8");
  let color = false;
  for (let i = 0; i < rgba.length; i += 4) {
    assert(rgba[i + 3] === 255, "KNL4 requires opaque pixels");
    if (rgba[i] !== rgba[i + 1] || rgba[i] !== rgba[i + 2]) color = true;
  }
  assert(color, "use KNL3 or a native format for grayscale images");
}

export function verifyKino(bytes, expected, rgba) {
  const decoded = decodeParallel(bytes, expected);
  assert(Buffer.from(decoded.rgba).equals(rgba), "KNL4 and source pixels differ");
}

export function choose(candidates, encoding) {
  assert(candidates.length > 0 && ["identity", "br"].includes(encoding));
  const price = item => item.report.totals[encoding].native;
  return candidates.reduce((a, b) => price(b) < price(a) ? b : a);
}

async function nativeOptions(source, avif, sharp) {
  const { width, height, rgba } = source;
  const raw = { width, height, channels: 4 };
  const encoders = {
    webp: p => p.webp({ lossless: true, effort: 6, quality: 100 }),
    png: p => p.png({ compressionLevel: 9, adaptiveFiltering: true }),
    ...(avif && { avif: p => p.avif({ lossless: true, effort: 9, chromaSubsampling: "4:4:4", bitdepth: 8 }) }),
  };
  const result = [];
  for (const [format, encode] of Object.entries(encoders)) {
    const start = performance.now();
    const data = await encode(sharp(rgba, { raw }).removeAlpha()).toBuffer();
    const encodeMs = performance.now() - start;
    const image = sharp(data), meta = await image.metadata();
    assert.equal(staticInput(data, meta), format);
    assert.deepEqual([meta.width, meta.height], [width, height]);
    const reference = await image.toColourspace("srgb").ensureAlpha().raw().toBuffer();
    assert(reference.equals(rgba), "native round trip changed the source in " + format);
    result.push({ format, encodeMs, data });
  }
  return result;
}

export async function buildPhoto(config) {
  const { input, dir, alt, reuse, avif, publicCache, wideCache = false, brotli, quick, overlap } = config;
  checkFit(config);
  try {
    await lstat(dir);
    throw Error("choose a new output directory");
  } catch (e) { if (e.code !== "ENOENT") throw e; }
  assert((await stat(dirname(dir))).isDirectory(),
    "create the output parent first");
  const sharp = require("sharp"), esbuild = require("esbuild");
  const source = await readFile(input);
  const image = sharp(source, { limitInputPixels: 2097152 });
  const meta = await image.metadata();
  const format = staticInput(source, meta, { allowJpeg: true });
  const { width, height } = meta;
  const rgba = await image.toColourspace("srgb").ensureAlpha().raw().toBuffer();
  pixels(rgba, width, height, publicCache, wideCache);
  const expected = { width, height };
  let kino, fitting;
  if (reuse) {
    kino = await readFile(reuse);
    verifyKino(kino, expected, rgba);
  }
  const steps = quick ? 4000 : 16000, python = process.env.PYTHON || "python3";
  const sourcePixels = { ...expected, rgba };
  let natives, finish;
  if (overlap && availableParallelism() > 1 &&
      sharp.format.webp?.output.buffer && sharp.format.png?.output.buffer) {
    const controller = new AbortController();
    try {
      [natives, finish] = await Promise.all([
        nativeOptions(sourcePixels, false, sharp),
        fitParallel(rgba, width, height, { python, steps, signal: controller.signal }),
      ]);
    } catch (error) {
      controller.abort();
      throw error;
    }
  } else {
    // Check optional AVIF support and exact pixels before an expensive fit.
    natives = await nativeOptions(sourcePixels, avif, sharp);
  }
  if (!reuse) {
    const { data, details } = finish ? finish() : prepareParallel(rgba, width, height, { python, steps });
    fitting = { steps, ...details };
    kino = data;
  }
  const plans = [];
  for (const native of natives) {
    const packed = await packWeb(kino, native.data, alt, { publicCache, wideCache, preloadMiss: publicCache, brotli });
    plans.push({ ...native, ...packed });
  }
  const encoding = brotli ? "br" : "identity";
  const { format: best, data, files, report: page } = choose(plans, encoding);
  const price = page.totals[encoding], native = "native." + best;
  const report = {
    schema: 1, tools: { node: process.version, sharp: sharp.versions.sharp, esbuild: esbuild.version },
    source: { format, width, height, rgbaSha256: sha256(rgba), bytes: source.length },
    kino: { file: "image.kino", bytes: kino.length, sha256: sha256(kino), reused: !!reuse, fitting },
    natives: plans.map(p => ({ format: p.format, bytes: p.data.length, sha256: sha256(p.data),
      encodeMs: p.encodeMs, totals: p.report.totals })),
    native, page, imageBytesSaved: data.length - kino.length,
    pageBytesSaved: price.native - price.kino, shippedBytes: price[page.selected],
  };
  await mkdir(dir);
  const write = (name, value) => writeFile(join(dir, name), value, { flag: "wx" });
  await write(report.kino.file, kino);
  await write(native, data);
  await mkdir(join(dir, "site"));
  for (const [name, bytes] of files) await write(join("site", name), bytes);
  await write("report.json", JSON.stringify(report, null, 2) + "\n");
  return report;
}

if (isMain(import.meta)) {
  const report = await buildPhoto(parse(process.argv.slice(2)));
  console.log(JSON.stringify({ native: report.native, selected: report.page.selected,
    encoding: report.page.encoding, ...report.page.totals[report.page.encoding],
    steps: report.kino.fitting?.steps ?? null, shippedBytes: report.shippedBytes, rgbaSha256: report.source.rgbaSha256 }, null, 2));
}
