// The remaining six AVIF settings and cjxl effort 10 (standard range).
// Expert effort 11 is outside this registered comparison. Cross-check both the AV1 tiling and the decoded samples.
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, renameSync, unlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { promisify } from "node:util";
import { isMain } from "../../../web/scripts/is-main.mjs";
import { aom, avifInfo } from "../lossless-controls.mjs";
import { extra, tiles } from "../avif-grid.mjs";
import { ycgcoRe } from "../ycgco.mjs";
import { pixels, shard } from "./fit.mjs";
import { fingerprint } from "./plan.mjs";
import { check } from "./source.mjs";

const run = promisify(execFile);
const same = assert.deepEqual;

export async function extend(dir, row) {
  const src = join(dir, "source.png"), png = readFileSync(src);
  check(png, row);
  const rgba = await pixels(png, row);
  const out = join(dir, "extra");
  if (!existsSync(out)) {
    const tmp = mkdtempSync(join(dir, ".native-"));
    const records = [];
    for (const [family, rev, speed, screen, tiled = false] of extra) {
      const file = family + ".avif", path = join(tmp, file);
      const start = performance.now();
      const version = rev ? await ycgcoRe(rgba, row, false, path, speed, screen, tiled) :
        await aom(src, path, false, false, screen, speed, tiled);
      const encodeMs = performance.now() - start;
      const data = readFileSync(path);
      assert((await pixels(data, row)).equals(rgba));
      records.push({ family, file, codec: "avif", ...fingerprint(data), exact: true, rgba: row.rgba,
        aom: version, encodeMs, info: await avifInfo(path, row, false, rev), tileGrid: await tiles(path) });
    }
    const file = "cjxl10.jxl", path = join(tmp, file), verify = join(tmp, "decoded.png");
    const tools = {};
    for (const name of ["cjxl", "djxl"]) {
      const { stdout, stderr } = await run(name, ["--version"]);
      tools[name] = (stdout || stderr).trim().split("\n")[0];
      assert(tools[name]);
    }
    const start = performance.now();
    const { stderr } = await run("cjxl", [src, path, "-d", "0", "-e", "10", "--num_threads=1", "--keep_invisible=0"]);
    const encodeMs = performance.now() - start;
    assert(!/invalid|unsupported|ignoring|unknown option/i.test(stderr));
    await run("djxl", [path, verify, "--num_threads=1"]);
    assert((await pixels(readFileSync(verify), row)).equals(rgba));
    unlinkSync(verify);
    records.push({ family: "cjxl10", file, codec: "jxl", ...fingerprint(readFileSync(path)),
      exact: true, rgba: row.rgba, encodeMs, tools });
    writeFileSync(join(tmp, "receipt.json"), JSON.stringify(records) + "\n", { flag: "wx", flush: true });
    renameSync(tmp, out);
  }
  const done = JSON.parse(readFileSync(join(out, "receipt.json")));
  same(done.map(r => r.file), [...extra.map(([name]) => name + ".avif"), "cjxl10.jxl"]);
  for (const r of done) {
    same(fingerprint(readFileSync(join(out, r.file))), { sha256: r.sha256, bytes: r.bytes });
    same([r.exact, r.rgba], [true, row.rgba]);
  }
  return done;
}

if (isMain(import.meta)) {
  const args = process.argv.slice(2);
  assert(args.length === 1 || args.length === 3);
  for (const row of shard(...args)) {
    const r = await extend(join(args[0], row.scene), row);
    console.log(new Date().toISOString(), row.scene, r.length, "exact");
  }
}
