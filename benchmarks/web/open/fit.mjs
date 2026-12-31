// Invoke independent shards with the same COUNT, different INDEX values.
// A completed file is re-verified, a partial directory is never a result.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { isMain } from "../../../web/scripts/is-main.mjs";
import { prepare } from "../../../web/scripts/knl3/prepare.mjs";
import { repackParallel } from "../../../web/scripts/repack-parallel.mjs";
import { decodeParallel } from "../../../web/src/parallel.js";
import { digest } from "../receipts.mjs";
import { fingerprint, photos } from "./plan.mjs";
import { check } from "./source.mjs";

const same = assert.deepEqual;
const sharp = createRequire(import.meta.url)("sharp");
sharp.concurrency(1);
sharp.cache(false);

export async function pixels(bytes, row) {
  const { data, info } = await sharp(bytes).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  same([info.width, info.height, info.channels, digest(data)], [row.width, row.height, 4, row.rgba]);
  assert(data.every((v, i) => (i & 3) !== 3 || v === 255));
  return data;
}

export async function fit(dir, row, tools, python) {
  const png = readFileSync(join(dir, "source.png"));
  check(png, row);
  const rgba = await pixels(png, row);
  const out = join(dir, "kino");
  if (!existsSync(out)) {
    const { data, details } = prepare(rgba, row.width, row.height, { python, steps: 16000, preserveHidden: false });
    same(details.source, row.rgba);
    const start = performance.now();
    const { data: packed, info } = repackParallel(data);
    const repackMs = performance.now() - start;
    assert(Buffer.from(decodeParallel(packed, row).rgba).equals(rgba));
    const report = { scene: row.scene, tools, seed: 0, steps: 16000, details, repackMs, info,
      asset: fingerprint(packed), rgba: row.rgba };
    const tmp = mkdtempSync(join(dir, ".kinofit-"));
    writeFileSync(join(tmp, "image.kino"), packed, { flag: "wx" });
    writeFileSync(join(tmp, "receipt.json"), JSON.stringify(report) + "\n", { flag: "wx", flush: true });
    renameSync(tmp, out);
  }
  const done = JSON.parse(readFileSync(join(out, "receipt.json")));
  const data = readFileSync(join(out, "image.kino"));
  same([done.scene, done.tools, done.seed, done.steps, done.asset, done.rgba],
    [row.scene, tools, 0, 16000, fingerprint(data), row.rgba]);
  assert(Buffer.from(decodeParallel(data, row).rgba).equals(rgba));
  return done;
}

export function shard(root, part = "0", count = "1") {
  assert(root && /^(0|[1-9]\d?)$/.test(part) && /^[1-9]\d?$/.test(count) && +count <= 24 && +part < +count,
    "usage: ROOT [INDEX COUNT] with zero-based INDEX");
  return photos().filter((_, i) => i % +count === +part);
}

if (isMain(import.meta)) {
  const args = process.argv.slice(2);
  assert(args.length === 1 || args.length === 3);
  const rows = shard(...args);
  const python = process.env.PYTHON || "python3";
  const versions = "import json,platform,numpy,torch;print(json.dumps([platform.python_version(), numpy.__version__, torch.__version__]))";
  const [py, numpy, torch] = JSON.parse(execFileSync(python, ["-B", "-c", versions]));
  const tools = { node: process.version, py, numpy, torch, sharp: sharp.versions.sharp };
  for (const row of rows) {
    const r = await fit(join(args[0], row.scene), row, tools, python);
    console.log(new Date().toISOString(), row.scene, "exact", r.asset.bytes, Math.round(r.details.fitMs));
  }
}
