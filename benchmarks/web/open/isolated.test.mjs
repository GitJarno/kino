// Rehearse a fresh import outside the repository. Neither optional npm
// packages nor the unrelated venue replay should be needed to audit.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";
import { program } from "./provenance.mjs";
import { invalidity } from "./validate.mjs";

test("the public collector and audit import with no venue, site, photo or npm installation", () => {
  const root = join(import.meta.dirname, "../../..");
  const work = mkdtempSync(join(tmpdir(), "kino-open-"));
  try {
    writeFileSync(join(work, "package.json"), '{"type":"module"}');
    for (const f of Object.keys(program())) {
      assert(!/venue|\/paint\/|\/evidence\//.test(f));
      const target = join(work, f);
      mkdirSync(dirname(target), { recursive: true });
      copyFileSync(join(root, f), target);
    }
    const check = `
      import "./benchmarks/web/open/collect.mjs";
      import { report } from "./benchmarks/web/open/audit.mjs";
      import { verify, sequence } from "./benchmarks/web/open/registry.mjs";
      import { program } from "./benchmarks/web/open/provenance.mjs";
      import { unpack } from "./benchmarks/web/receipts.mjs";
      import assert from "node:assert/strict";
      const plan = unpack(process.argv[1]);
      assert.equal(typeof report, "function");
      assert.equal(sequence().length, 720);
      assert.equal(verify(plan).items.size, 24);
      assert.throws(() => verify(plan, true));
      console.log(JSON.stringify(program()));
    `;
    const path = join(import.meta.dirname, "../evidence/kodak-plan.json.br");
    const result = execFileSync(process.execPath, ["--no-global-search-paths", "--input-type=module", "-e", check, path],
      { cwd: work, encoding: "utf8", env: { ...(process.platform === "win32" && { SystemRoot: process.env.SystemRoot }) } });
    assert.deepEqual(JSON.parse(result), program());
  } finally { rmSync(work, { recursive: true, force: true }); }
});

test("collector errors retain only a bounded category and source location", () => {
  const stack = "data:image/png;base64,private\n at file:///local/user/validate.mjs:20:3";
  assert.deepEqual(invalidity({ name: "AssertionError", stack }), { kind: "AssertionError", rule: "validate.mjs:20:3" });
  assert.deepEqual(invalidity({ name: "private", stack: "not a known location" }), { kind: "Error", rule: null });
});
