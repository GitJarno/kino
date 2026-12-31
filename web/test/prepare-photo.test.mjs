import assert from "node:assert/strict";
import { mkdtemp, readFile, readdir, rm } from "node:fs/promises";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { buildPhoto, choose, parse, pixels, verifyKino } from "../scripts/prepare-photo.mjs";

const require = createRequire(import.meta.url);
const fixture = new URL("../../tests/vectors/web/knl4_257x129.kino", import.meta.url);
const width = 257, height = 129, rgba = Buffer.alloc(4 * width * height, 255);
for (let i = 0; i < rgba.length; i++) if (i % 4 !== 3) rgba[i] = (i * 13 + (i >>> 4)) & 255;

test("decoded pixel storage, Brotli and AVIF require independent opt-ins", () => {
  const args = ["input.png", "new", ""];
  assert.deepEqual(parse(args), { input: args[0], dir: "new", alt: "", reuse: undefined,
    quick: false, avif: false, publicCache: false, brotli: false });
  assert.equal(parse([...args, "--reuse", "a.kino", "--br"]).reuse, "a.kino");
  assert.equal(parse([...args, "--quick", "--avif"]).quick, true);
  for (const extra of [["--quick", "--reuse", "a.kino"], ["--quick", "--quick"],
    ["--br", "--br"], ["--force-kino"], ["--reuse"], ["--reuse="], ["extra"]])
    assert.throws(() => parse([...args, ...extra]));
  assert.throws(() => parse(args.slice(0, 2)));
});

test("reject unsupported photographs and cache sizes before a fit", () => {
  pixels(rgba, width, height, true);
  assert.throws(() => pixels(rgba, width, 3, false));
  assert.throws(() => pixels(rgba, 8193, 4, false));
  assert.throws(() => pixels(rgba, 1024, 769, true), /cache limit/);
  assert.throws(() => pixels(rgba, 2048, 1025, false));
  assert.throws(() => pixels(Buffer.alloc(16, 255), 1, 4), /grayscale/);
  assert.throws(() => pixels(Buffer.alloc(16), 1, 4), /opaque/);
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
