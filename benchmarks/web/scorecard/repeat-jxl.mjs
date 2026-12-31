// Independently reproduce effort 10 for all 24 Kodak originals.
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmdirSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { isMain } from "../../../web/scripts/is-main.mjs";
import { fingerprint } from "../open/plan.mjs";
import { check } from "../open/source.mjs";
import { digest, unpack } from "../receipts.mjs";

const same = assert.deepEqual;
const args = ["-d", "0", "-e", "10", "--num_threads=1", "--keep_invisible=0"];
const proof = "Encoding [Modular, lossless, effort: 10]";

function preflight() {
  const path = new URL("../evidence/kodak-preflight.json.br", import.meta.url);
  same(digest(readFileSync(path)), "b18c6daa3465e2867106a1a06b28e5813cfb160ed4607c6ad1c77c51378aacfa");
  return unpack(path);
}

export function review(log, plan = preflight()) {
  for (const name of ["cjxl", "djxl"]) assert(log[name].startsWith(name + " v0.11.1 "));
  same([log.version, log.args, log.photos.length, plan.screens.length], [1, args, 24, 24]);
  for (const [j, result] of log.photos.entries()) {
    const { row, media } = plan.screens[j];
    const variants = media.variants.filter(v => v.family === "cjxl10");
    same(variants.length, 1);
    const [{ bytes, sha256 }] = variants;
    same(result, { scene: row.scene, reference: row.reference, decoded: row.rgba,
      file: { bytes, sha256 }, logged: proof });
  }
  return log.photos.length;
}

async function repeat(root, output) {
  assert(root && output && !existsSync(output));
  const plan = preflight();
  const { pixels } = await import("../open/fit.mjs");
  const version = k => execFileSync(k, ["--version"], { encoding: "utf8" }).split("\n")[0];
  const log = { version: 1, args, cjxl: version("cjxl"), djxl: version("djxl"), photos: [] };
  for (const { row } of plan.screens) {
    const original = join(root, row.scene, "source.png"), png = readFileSync(original);
    check(png, row);
    const source = await pixels(png, row);
    const dir = mkdtempSync(join(tmpdir(), "jxl-repeat-"));
    const target = join(dir, "check.jxl"), decoded = join(dir, "check.png");
    try {
      const r = spawnSync("cjxl", [original, target, ...args], { encoding: "utf8" });
      same([r.status, r.error, r.signal], [0, undefined, null]);
      const logged = r.stderr.split(/\r?\n/).find(s => s.startsWith("Encoding ["));
      same(logged, proof);
      assert(!/invalid|unsupported|ignoring|unknown option/i.test(r.stderr));
      const file = fingerprint(readFileSync(target));
      execFileSync("djxl", [target, decoded, "--num_threads=1"], { stdio: "pipe" });
      const rgba = await pixels(readFileSync(decoded), row);
      assert(rgba.equals(source));
      log.photos.push({ scene: row.scene, reference: row.reference, decoded: digest(rgba), file, logged });
      console.log(row.scene, file.bytes);
    } finally {
      for (const path of [target, decoded]) if (existsSync(path)) unlinkSync(path);
      rmdirSync(dir);
    }
  }
  writeFileSync(output, JSON.stringify(log, null, 2) + "\n", { flag: "wx" });
  return review(log, plan);
}

if (isMain(import.meta)) {
  const [mode, root, output] = process.argv.slice(2);
  assert(root && ((mode === "check" && process.argv.length === 4) || (mode === "repeat" && process.argv.length === 5)));
  const count = mode === "check" ? review(JSON.parse(readFileSync(root))) : await repeat(root, output);
  console.log("Matched", count, "original effort-10 file hashes and decoded images.");
}
