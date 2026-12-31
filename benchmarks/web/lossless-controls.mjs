// Lossless means exact straight RGBA except RGB under zero alpha. All rival
// bitstreams are decoded and checked before any of them can be selected.
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { link, mkdtemp, readFile, rename, rm, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { digest } from "./receipts.mjs";
import { checkYCgCo, ycgcoRe } from "./ycgco.mjs";

const run = promisify(execFile);
const sharp = createRequire(import.meta.url)("sharp");

export function checkPixels(reference, actual, label) {
  assert(reference.length && reference.length % 4 === 0, "expected RGBA8");
  assert.equal(actual.length, reference.length, label);
  for (let i = 0; i < reference.length; i += 4) {
    const a = reference[i + 3];
    if (actual[i + 3] !== a || (a && (actual[i] !== reference[i] ||
        actual[i + 1] !== reference[i + 1] || actual[i + 2] !== reference[i + 2]))) {
      throw Error(label + " changed visible RGBA at pixel " + i / 4);
    }
  }
}

// A multi-source breadth-first search extends the nearest visible RGB
// in Manhattan distance. The queue order (raster, then W/E/N/S) breaks ties.
export function fills(rgba, width, height) {
  assert(Number.isSafeInteger(width) && width > 0 && Number.isSafeInteger(height) && height > 0);
  const size = width * height;
  assert.equal(rgba.length, 4 * size);
  if (!rgba.some((v, i) => i % 4 === 3 && !v)) {
    return { source: rgba, black: rgba, frequent: rgba, edge: rgba };
  }
  const black = Buffer.from(rgba), frequent = Buffer.from(rgba), edge = Buffer.from(rgba);
  const seen = new Uint8Array(size), queue = new Uint32Array(size), counts = new Map();
  let end = 0, mode = 0, high = 0;
  for (let i = 0; i < size; i++) {
    if (!rgba[4 * i + 3]) {
      black.writeUIntBE(0, 4 * i, 3);
      continue;
    }
    const rgb = black.readUIntBE(4 * i, 3), count = (counts.get(rgb) ?? 0) + 1;
    counts.set(rgb, count);
    if (count > high) { mode = rgb; high = count; }
    queue[end++] = i;
    seen[i] = 1;
  }
  function visit(from, to) {
    if (seen[to]) return;
    seen[to] = 1;
    queue[end++] = to;
    frequent.writeUIntBE(mode, 4 * to, 3);
    edge.writeUIntBE(edge.readUIntBE(4 * from, 3), 4 * to, 3);
  }
  for (let j = 0; j < end; j++) {
    const i = queue[j];
    if (i % width) visit(i, i - 1);
    if (i % width !== width - 1) visit(i, i + 1);
    if (i >= width) visit(i, i - width);
    if (i + width < size) visit(i, i + width);
  }
  return { source: rgba, black, frequent, edge };
}

export function checkMagic(data, codec) {
  const sig = data.toString("hex", 0, 12);
  const magic = {
    png: sig.startsWith("89504e470d0a1a0a"),
    webp: sig.startsWith("52494646") && sig.endsWith("57454250") && data.readUInt32LE(4) + 8 === data.length,
    avif: sig.slice(8) === "6674797061766966",
    jxl: sig.startsWith("ff0a") || sig === "0000000c4a584c200d0a870a",
  };
  assert(magic[codec], "unexpected " + codec + " signature or size");
}

async function pixels(data, row) {
  const { data: raw, info } = await sharp(data).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  assert.equal(info.width, row.width);
  assert.equal(info.height, row.height);
  assert.equal(info.channels, 4);
  return raw;
}

export async function avifInfo(path, row, alpha, reversible) {
  const result = await run("ffprobe", ["-v", "error", "-show_entries",
    "stream=codec_name,pix_fmt,width,height,color_range,color_space,color_transfer,color_primaries", "-of", "json", path]);
  const { streams } = JSON.parse(result.stdout);
  assert.equal(streams.length, alpha ? 2 : 1);
  for (const [i, info] of streams.entries()) {
    assert.equal(info.codec_name, "av1");
    assert.equal(info.width, row.width);
    assert.equal(info.height, row.height);
    assert.equal(info.color_range, "pc");
    if (reversible) assert.equal(info.pix_fmt, i ? "gray10le" : "yuv444p10le");
    else if (i) assert.equal(info.pix_fmt, "gray");
    else assert(["gbrp", "gray"].includes(info.pix_fmt));
  }
  if (reversible) await checkYCgCo(path, streams);
  return streams;
}

export async function aom(input, file, alpha, gray, screen, speed = 1, tiled = false) {
  assert.equal(typeof tiled, "boolean");
  // Avoid a YUV round-trip. Grayscale is only used for genuinely achromatic colors.
  // Retain the original speed-1 controls. The additional slowest control
  // explicitly tags only its color plane with sRGB primaries and transfer.
  const srgb = ",setparams=range=full:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=0";
  const transform = (gray ? "extractplanes=g" : "format=gbrp") + (speed === 0 ? srgb : "");
  const matte = "alphaextract" + (speed === 0 ? ",setparams=range=full:color_primaries=2:color_trc=2:colorspace=2" : "");
  const graph = alpha
    ? ["-filter_complex", "[0:v]split[rgb][a];[a]" + matte + "[alpha];[rgb]" + transform + "[fg]", "-map", "[fg]", "-map", "[alpha]"]
    : ["-vf", transform];
  const { stderr } = await run("ffmpeg", ["-nostdin", "-y", "-nostats", "-v", "info", "-i", input, ...graph,
    "-frames:v", "1", "-c:v", "libaom-av1", "-cpu-used", String(speed), "-usage", "allintra", "-still-picture", "1",
    "-crf", "0", "-b:v", "0", "-color_range", "pc", "-colorspace:v:0", "rgb", "-threads", "1",
    ...(tiled ? ["-tiles", "2x2"] : []),
    ...(speed === 0 ? ["-color_primaries:v:0", "bt709", "-color_trc:v:0", "iec61966-2-1"] : []),
    ...(screen ? ["-aom-params", "tune-content=screen"] : []), file]);
  const diagnostics = stderr.split("\n").filter(line => line.startsWith("[")).join("\n");
  assert(!/invalid|failed|not supported|ignored|unrecognized/i.test(diagnostics), diagnostics);
  const version = stderr.match(/\[libaom-av1 @ [^\]]+\] ([0-9.]+)/)?.[1];
  assert(version, "missing libaom version");
  return version;
}

async function versions() {
  const result = { sharp: sharp.versions, node: process.version };
  for (const program of ["ffmpeg", "ffprobe", "cjxl", "djxl", "cwebp"]) {
    const { stdout, stderr } = await run(program, [program.endsWith("jxl") ? "--version" : "-version"]);
    result[program] = (stdout || stderr).trim().split("\n")[0];
    assert(result[program]);
  }
  return result;
}

export function select(records) {
  const selected = {};
  for (const codec of ["avif", "webp", "png", "jxl"]) {
    const rows = records.filter(r => r.codec === codec && r.family !== "original");
    assert(rows.length && rows.every(r => r.exact === true && Number.isSafeInteger(r.bytes) && r.bytes > 0),
      "missing or invalid " + codec + " control");
    rows.sort((a, b) => a.bytes - b.bytes || (a.file > b.file ? 1 : a.file < b.file ? -1 : 0));
    selected[codec] = rows[0].file;
  }
  return selected;
}

// sources.json.original defaults to "webp" for the title corpus. "png" also
// counts the reference file as its own delivery arm. "none" has no such arm.
export async function readSource(dir, row, original = "webp") {
  assert(["webp", "png", "none"].includes(original), "unknown original input type");
  const png = await readFile(join(dir, "source.png"));
  assert.equal(digest(png), row.reference, "source PNG hash mismatch");
  checkMagic(png, "png");
  const info = await sharp(png).metadata();
  assert(info.depth === "uchar" && (info.pages ?? 1) === 1, "expected one 8-bit PNG reference");
  const source = await pixels(png, row);
  const records = [];
  if (original !== "none") {
    const file = original === "webp" ? "original.webp" : "source.png";
    const bytes = original === "webp" ? await readFile(join(dir, file)) : png;
    if (original === "webp") {
      checkMagic(bytes, "webp");
      assert.equal(digest(bytes), row.master, "original WebP hash mismatch");
      assert.equal(bytes.length, row.bytes);
      checkPixels(source, await pixels(bytes, row), file);
    }
    records.push({ file, codec: original, family: "original", fill: "source",
      bytes: bytes.length, sha256: digest(bytes), encodeMs: null, exact: true });
  }
  return { source, records };
}

async function controls(dir, row, { split, original }, tools, temp, keepSelected) {
  const reportPath = join(dir, "lossless.json");
  const previous = await readFile(reportPath).catch(error => {
    if (error.code !== "ENOENT") throw error;
  });
  if (previous) {
    const old = JSON.parse(previous);
    assert(old.scene === row.scene && old.reference === row.reference && old.master === row.master &&
      Array.isArray(old.records), "refusing to overwrite an unrelated report");
  }
  const { source, records } = await readSource(dir, row, original);
  const alpha = source.some((v, i) => i % 4 === 3 && v < 255);
  const tried = new Map(), aliases = {};
  const raw = { width: row.width, height: row.height, channels: 4 };
  const entry = join(temp, "entry.png");
  const start = performance.now();

  for (const [fill, rgba] of Object.entries(fills(source, row.width, row.height))) {
    checkPixels(source, rgba, fill);
    const hash = digest(rgba);
    if (tried.has(hash)) { aliases[fill] = tried.get(hash); continue; }
    tried.set(hash, fill);
    const base = sharp(rgba, { raw });
    if (!alpha) base.removeAlpha();
    await base.clone().png().toFile(entry);
    const gray = rgba.every((v, i) => i % 4 || (v === rgba[i + 1] && v === rgba[i + 2]));

    async function add(codec, family, encode) {
      const file = "exact-" + fill + "-" + family + "." + codec;
      const path = join(temp, file);
      const clock = performance.now();
      const version = await encode(path);
      const encodeMs = performance.now() - clock;
      const bytes = await readFile(path);
      checkMagic(bytes, codec);
      if (codec === "webp") assert.equal(bytes.toString("ascii", 12, 16), "VP8L");
      const info = codec === "avif" ? await avifInfo(path, row, alpha, family === "ycgco-re") : undefined;
      if (family === "aom0-screen") {
        assert.equal(info[0].color_primaries, "bt709");
        assert.equal(info[0].color_transfer, "iec61966-2-1");
        assert.equal(info[0].color_space, "gbr");
      }
      let decoded = bytes;
      if (codec === "jxl") {
        const out = join(temp, file + ".png");
        await run("djxl", [path, out, "--num_threads=1"]);
        decoded = await readFile(out);
        checkMagic(decoded, "png");
      }
      checkPixels(source, await pixels(decoded, row), file);
      records.push({ file, codec, family, fill, bytes: bytes.length, sha256: digest(bytes), encodeMs, exact: true,
        info, aom: typeof version === "string" ? version : undefined });
    }

    await add("avif", "sharp9", p => base.clone().avif({ lossless: true, effort: 9, chromaSubsampling: "4:4:4" }).toFile(p));
    for (const screen of [false, true]) {
      await add("avif", screen ? "aom1-screen" : "aom1", p => aom(entry, p, alpha, gray, screen));
    }
    await add("avif", "aom0-screen", p => aom(entry, p, alpha, gray, true, 0));
    await add("avif", "ycgco-re", p => ycgcoRe(rgba, row, alpha, p));
    for (const adaptiveFiltering of [false, true]) {
      await add("png", adaptiveFiltering ? "filtered9" : "plain9",
        p => base.clone().png({ compressionLevel: 9, adaptiveFiltering }).toFile(p));
    }
    // Both WebP and JXL can choose their own hidden RGB. Also try retaining
    // the same extensions as AVIF. The original source is a separate control.
    if (fill === "source") {
      await add("webp", "sharp6", p => base.clone().webp({ lossless: true, effort: 6 }).toFile(p));
      await add("webp", "cwebp9", p => run("cwebp", ["-z", "9", entry, "-o", p]));
      await add("jxl", "cjxl9", p => run("cjxl", [entry, p, "-d", "0", "-e", "9", "--num_threads=1", "--keep_invisible=0"]));
    }
    if (alpha) {
      await add("webp", "cwebp9-exact", p => run("cwebp", ["-z", "9", "-exact", entry, "-o", p]));
      await add("jxl", "cjxl9-exact", p => run("cjxl", [entry, p, "-d", "0", "-e", "9", "--num_threads=1", "--keep_invisible=1"]));
    }
  }
  const { scene, reference, master, width, height } = row;
  const winners = select(records);
  const report = { scene, split, original, reference, master, width, height, versions: tools, aliases, records,
    keepSelected, wallMs: performance.now() - start, ...winners };
  // Do not publish partial tries if a CLI fails or a decoded pixel changes.
  // Pruning only discards files in this invocation's fresh temporary directory.
  await writeFile(join(temp, "lossless.json"), JSON.stringify(report, null, 2) + "\n");
  for (const { file, codec, family, sha256 } of records) {
    if (family === "original" || (keepSelected && file !== winners[codec])) continue;
    const target = join(dir, file);
    await link(join(temp, file), target).catch(async error => {
      if (error.code !== "EEXIST") throw error;
      assert.equal(digest(await readFile(target)), sha256, "conflicting control " + file);
    });
  }
  await rename(join(temp, "lossless.json"), reportPath);
  console.log(scene, records.length, report.avif, report.webp, report.jxl, report.png);
}

export async function main(root, ...args) {
  const resume = args.at(-1) === "--resume";
  if (resume) args.pop();
  const keepSelected = args.at(-1) === "--keep-selected";
  if (keepSelected) args.pop();
  const [jobs = "2"] = args;
  assert(root && args.length <= 1 && /^[1-8]$/.test(jobs),
    "usage: lossless-controls.mjs ROOT [JOBS] [--keep-selected] [--resume]");
  sharp.concurrency(1);
  const { rows, split, failures, original = "webp" } = JSON.parse(await readFile(join(root, "sources.json")));
  assert(!failures?.length && rows.length &&
    rows.every(r => typeof r.scene === "string" && /^[A-Za-z0-9_-]+$/.test(r.scene)), "missing or invalid inputs");
  assert.equal(new Set(rows.map(r => r.scene)).size, rows.length);
  const tools = await versions();
  const work = rows.slice(), errors = [];
  async function worker() {
    while (work.length && !errors.length) {
      const row = work.shift(), dir = join(resolve(root), row.scene);
      try {
        if (resume) {
          const previous = await readFile(join(dir, "lossless.json")).catch(error => {
            if (error.code !== "ENOENT") throw error;
          });
          if (previous) {
            const c = JSON.parse(previous);
            assert.deepEqual([c.scene, c.split, c.master, c.reference, c.width, c.height, c.original, c.keepSelected],
              [row.scene, split, row.master, row.reference, row.width, row.height, original, keepSelected]);
            assert.deepEqual(c.versions, tools);
            await readSource(dir, row, original);
            const best = select(c.records);
            for (const [codec, file] of Object.entries(best)) assert.equal(c[codec], file);
            assert(c.records.some(r => r.family === "ycgco-re") && c.records.some(r => r.family === "aom0-screen"));
            for (const r of c.records) {
              if (keepSelected && r.file !== best[r.codec] && r.family !== "original") continue;
              assert(/^[a-zA-Z0-9._-]+$/.test(r.file));
              const file = await readFile(join(dir, r.file));
              assert.equal(file.length, r.bytes);
              assert.equal(digest(file), r.sha256);
            }
            console.log(row.scene, "verified prior grid");
            continue;
          }
        }
        const temp = await mkdtemp(join(dir, ".controls-"));
        try { await controls(dir, row, { split, original }, tools, temp, keepSelected); }
        finally { await rm(temp, { recursive: true, force: true }); }
      } catch (error) {
        errors.push(new Error("lossless controls failed on " + row.scene, { cause: error }));
      }
    }
  }
  await Promise.all(Array.from({ length: Number(jobs) }, worker));
  if (errors.length) throw new AggregateError(errors, "incomplete lossless grid");
}
if (process.argv[1] === fileURLToPath(import.meta.url)) await main(...process.argv.slice(2));
