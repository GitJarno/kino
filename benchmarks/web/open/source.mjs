// This is the only network step. Use pre-downloaded PNGs in ROOT/source
// to skip it entirely. Never replace a mismatched input.
import assert from "node:assert/strict";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { isMain } from "../../../web/scripts/is-main.mjs";
import { fingerprint, photos, source } from "./plan.mjs";

export function check(data, row) {
  assert.deepEqual(fingerprint(data), { bytes: row.bytes, sha256: row.reference }, row.scene);
}

export async function fetchPhoto(row) {
  const url = source + row.scene + ".png";
  const response = await fetch(url, { signal: AbortSignal.timeout(60000), redirect: "error" });
  assert.equal(response.status, 200);
  const chunks = [];
  let length = 0;
  for await (const chunk of response.body) {
    length += chunk.length;
    assert(length <= row.bytes);
    chunks.push(chunk);
  }
  const bytes = Buffer.concat(chunks);
  check(bytes, row);
  return bytes;
}

export async function init(root, online) {
  const folder = join(root, "source");
  if (online) mkdirSync(folder, { recursive: true });
  const rows = photos();
  for (const row of rows) {
    const dir = join(root, row.scene), f = join(folder, row.scene + ".png");
    const target = join(dir, "source.png");
    if (!existsSync(f) && online) writeFileSync(f, await fetchPhoto(row), { flag: "wx" });
    const data = readFileSync(f);
    check(data, row);
    mkdirSync(dir, { recursive: true });
    if (!existsSync(target)) writeFileSync(target, data, { flag: "wx" });
    check(readFileSync(target), row);
  }
  const input = join(root, "sources.json");
  const spec = { rows: rows.map(row => ({ ...row, master: row.reference })), split: "kodak", original: "png" };
  if (!existsSync(input)) writeFileSync(input, JSON.stringify(spec) + "\n", { flag: "wx" });
  assert.deepEqual(JSON.parse(readFileSync(input)), spec);
  console.log("Verified", rows.length, "original PNG files");
}

if (isMain(import.meta)) {
  const [mode, root] = process.argv.slice(2);
  assert(["fetch", "local"].includes(mode) && root && process.argv.length === 4,
    "usage: node source.mjs fetch|local ROOT");
  await init(root, mode === "fetch");
}
