// Bind the preparation and observation code without requiring a private
// checkout or a particular Git history. An audit needs only the evidence.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { digest } from "../receipts.mjs";

const root = join(import.meta.dirname, "../../..");
export const protocolFile = "d56b626e17a779b8f4a8ca5e2600de3e1cca1c71e1be7c30beb5297d5c0c9611";
export const protocolBytes = () => digest(readFileSync(new URL("./PROTOCOL.md", import.meta.url)));

export function program() {
  const sources = [
    "benchmarks/web/tools/package.json", "benchmarks/web/tools/package-lock.json",
    "web/scripts/is-main.mjs", "web/scripts/pack-web.mjs", "web/scripts/repack-parallel.mjs",
    "web/scripts/static-input.mjs",
    ...["encode.mjs", "encode.wasm", "fit.py", "oracle.mjs", "parallel.mjs", "prepare.mjs"]
      .map(f => "web/scripts/knl3/" + f),
    ...readdirSync(join(root, "web/src")).filter(f => f.endsWith(".js")).map(f => "web/src/" + f),
    ...["avif-grid", "instruments", "lossless-controls", "persist", "receipts", "scorecard/matched",
      "stats", "teardown", "transport", "ycgco"].map(f => "benchmarks/web/" + f + ".mjs"),
    ...["PROTOCOL.md", "kodak.json", ...["audit", "collect", "extra", "fit", "observe", "page", "plan",
      "provenance", "registry", "run", "source", "validate"].map(f => f + ".mjs")].map(f => "benchmarks/web/open/" + f),
  ];
  const inventory = Object.fromEntries(sources.sort().map(f => [f, digest(readFileSync(join(root, f)))]));
  assert.equal(inventory["benchmarks/web/open/PROTOCOL.md"], protocolFile);
  return inventory;
}
