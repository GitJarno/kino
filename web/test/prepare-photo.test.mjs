import assert from "node:assert/strict";
import { mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fitParallel, prepareParallel } from "../scripts/knl3/prepare.mjs";
import { buildPhoto, choose, parse, pixels, verifyKino } from "../scripts/prepare-photo.mjs";
import { COMMON, PREFIX } from "../src/knl4-framing.js";
import { displayLearnedCached } from "../src/display-learned.js";
import { documents, runtime } from "../scripts/pack-web.mjs";

const require = createRequire(import.meta.url);
const fixture = new URL("../../tests/vectors/web/knl4_257x129.kino", import.meta.url);
const width = 257, height = 129, rgba = Buffer.alloc(4 * width * height, 255);
for (let i = 0; i < rgba.length; i++) if (i % 4 !== 3) rgba[i] = (i * 13 + (i >>> 4)) & 255;

test("decoded pixel storage, Brotli and AVIF require independent opt-ins", () => {
  const args = ["input.png", "new", ""];
  assert.deepEqual(parse(args), { input: args[0], dir: "new", alt: "", reuse: undefined,
    quick: false, avif: false, overlap: false, publicCache: false, brotli: false });
  assert.equal(parse([...args, "--reuse", "a.kino", "--br"]).reuse, "a.kino");
  const wide = parse([...args, "--public-cache-wide"]);
  assert.equal(wide.publicCache, true);
  assert.equal(wide.wideCache, true);
  assert.throws(() => parse([...args, "--public-cache", "--public-cache-wide"]));
  assert.equal(parse([...args, "--quick", "--avif"]).quick, true);
  assert.equal(parse([...args, "--overlap", "--quick"]).overlap, true);
  for (const extra of [["--quick", "--reuse", "a.kino"], ["--quick", "--quick"],
    ["--overlap", "--avif"], ["--reuse", "a.kino", "--overlap"], ["--overlap", "--overlap"],
    ["--br", "--br"], ["--force-kino"], ["--reuse"], ["--reuse="], ["extra"]])
    assert.throws(() => parse([...args, ...extra]));
  assert.throws(() => parse(args.slice(0, 2)));
});

test("reject unsupported photographs and cache sizes before a fit", () => {
  pixels(rgba, width, height, true);
  assert.throws(() => pixels(rgba, width, 3, false));
  assert.throws(() => pixels(rgba, 8193, 4, false));
  assert.throws(() => pixels(rgba, 1024, 769, true), /cache limit/);
  assert.throws(() => pixels(rgba, 2048, 769, true, true), /cache limit/);
  assert.throws(() => pixels(rgba, 2048, 768, true, true), /RGBA8/);
  assert.throws(() => pixels(rgba, width, height, false, true), /public asset/);
  assert.throws(() => pixels(rgba, 2048, 1025, false));
  assert.throws(() => pixels(Buffer.alloc(16, 255), 1, 4), /grayscale/);
  assert.throws(() => pixels(Buffer.alloc(16), 1, 4), /opaque/);
});

test("wide storage is KNL4-only and hints use the correct home slot version", async () => {
  await assert.rejects(displayLearnedCached(null, "", null, { wideCache: true }), /KNL4/);
  for (const profile of ["KNL1", "KNL3", "KNA1"])
    assert.throws(() => runtime(profile, true, true), /KNL4/);
  assert.throws(() => runtime("KNL4", false, true), /KNL4/);
  const plan = { width: 1024, height: 768, image: "a.kino", module: "a.js", native: "a.webp",
    publicCache: true, pixels: "0".repeat(64), alt: "Lake", preloadMiss: true };
  const small = documents(plan).guard;
  assert.equal(documents({ ...plan, wideCache: true }).guard, small);
  assert(small.includes("knl3-srgba8-v1/"));
  const large = documents({ ...plan, height: 769, wideCache: true }).guard;
  assert(large.includes("knl3-srgba8-v2/0/"));
  assert(!large.includes("knl3-srgba8-v1/"));
});

test("reuse binds a file to every channel of this exact image and its geometry", async () => {
  const bytes = await readFile(fixture);
  verifyKino(bytes, { width, height }, rgba);
  const bad = Buffer.from(rgba);
  bad[bad.length - 2] ^= 1;
  assert.throws(() => verifyKino(bytes, { width, height }, bad), /source pixels differ/);
  assert.throws(() => verifyKino(bytes, { width: height, height: width }, rgba));
});

test("native selection includes the document and follows actual compression", () => {
  const item = (bytes, identity, br) => ({ bytes, report: { totals: {
    identity: { native: identity }, br: { native: br } } } });
  const a = item(11, 33, 22), b = item(10, 34, 20);
  assert.equal(choose([a, b], "identity"), a);
  assert.equal(choose([a, b], "br"), b);
  assert.equal(choose([b, item(10, 33, 20)], "br"), b);
  assert.throws(() => choose([], "br"));
});

test("async fitting validates inputs and propagates launch failures", async t => {
  const root = await mkdtemp(join(tmpdir(), "kino-missing-"));
  t.after(() => rm(root, { force: true, recursive: true }));
  const python = join(root, "python");
  await assert.rejects(fitParallel(rgba, width, height, { python, steps: 0 }), /Invalid KNL3 input/);
  await assert.rejects(fitParallel(rgba, width, height, { python }), { code: "ENOENT" });
});

test("background and synchronous fits pack the same verified file", {
  skip: process.platform === "win32" && "test fitter uses a shebang",
}, async t => {
  const root = await mkdtemp(join(tmpdir(), "kino-fit-"));
  t.after(() => rm(root, { force: true, recursive: true }));
  const python = join(root, "fit.cjs");
  const stub = body => writeFile(python, "#!/usr/bin/env node\n" + body, { mode: 0o755 });
  const model = (await readFile(fixture)).subarray(COMMON, PREFIX);
  await stub(`
    const assert = require("node:assert/strict");
    const [w, h, ...options] = process.argv.slice(3);
    assert.deepEqual(options, ["--steps", "4000"]);
    assert.equal(require("node:fs").readFileSync(0).length, w * h * 4);
    process.stdout.write(Buffer.from([1]));
    process.stdout.write(Buffer.from("${model.toString("base64")}", "base64"));
  `);
  const options = { python, steps: 4000 };
  const stable = ({ data, details: { fitMs, packMs, verifyMs, ...details } }) => {
    assert(fitMs > 0 && packMs >= 0 && verifyMs >= 0);
    return { data, details };
  };
  for (const [w, h] of [[1, 4], [width, height]]) {
    const pixels = rgba.subarray(0, 4 * w * h);
    const finish = await fitParallel(pixels, w, h, options);
    assert.deepEqual(stable(finish()), stable(prepareParallel(pixels, w, h, options)));
  }
  await stub("process.stdout.write(Buffer.from([0]));");
  assert.throws(await fitParallel(rgba, width, height, options), /three-plane fit/);
  await stub("process.exit(42);");
  await assert.rejects(fitParallel(Buffer.alloc(4 * 1024 * 1024), 1024, 1024, options), { code: 42 });
  await stub("setTimeout(() => process.exit(1), 5000);");
  const controller = new AbortController();
  const pending = fitParallel(rgba, width, height, { python, signal: controller.signal });
  controller.abort();
  await assert.rejects(pending, { name: "AbortError" });
});

let packages = true;
for (const name of ["sharp", "esbuild"]) {
  try { require.resolve(name); } catch { packages = false; }
}
test("a cheaper native page ships without Kino code, metadata or duplicate media", {
  skip: !packages && "optional photo build needs sharp and esbuild",
}, async () => {
  const sharp = require("sharp"), root = await mkdtemp(join(tmpdir(), "kino-photo-"));
  try {
    const input = join(root, "photo.png"), dir = join(root, "result");
    await sharp(rgba, { raw: { width, height, channels: 4 } }).png().toFile(input);
    const config = { ...parse([input, dir, "Pattern", "--br"]), reuse: fixture };
    await assert.rejects(() => buildPhoto({ ...config, quick: true }), /fresh fit/);
    await assert.rejects(() => buildPhoto({ ...config, quick: "yes", reuse: undefined }), /fresh fit/);
    await assert.rejects(() => buildPhoto({ ...config, overlap: true }), /fresh fit/);
    const report = await buildPhoto(config);
    assert.equal(report.page.selected, "native");
    assert.equal(report.kino.reused, true);
    assert.equal(report.shippedBytes, report.page.totals.br.native);
    assert(report.pageBytesSaved < 0);
    const assets = Object.keys(report.page.assets).sort();
    assert.deepEqual((await readdir(join(dir, "site"))).sort(), assets);
    assert.equal(assets.length, 3);
    assert(!assets.some(f => f.includes(".js") || f.endsWith(".kino")));
    const alternative = sharp(await readFile(join(dir, report.native)));
    const meta = await alternative.metadata();
    assert(!meta.exif && !meta.icc && !meta.xmp);
    assert.deepEqual(await alternative.ensureAlpha().raw().toBuffer(), rgba);
    const record = await readFile(join(dir, "report.json"), "utf8");
    assert(!record.includes(root));
    await assert.rejects(() => buildPhoto(config), /new output directory/);
    assert.equal(await readFile(join(dir, "report.json"), "utf8"), record);
  } finally { await rm(root, { force: true, recursive: true }); }
});
