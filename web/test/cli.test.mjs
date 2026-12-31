import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";

test("absolute paths through a symlink run the CLI instead of silently exiting", () => {
  const dir = mkdtempSync(join(tmpdir(), "kino-cli-"));
  try {
    symlinkSync(join(import.meta.dirname, "../scripts"), join(dir, "via"), "junction");
    for (const name of ["pack-web", "repack-parallel", "tune-alpha-webp"]) {
      const file = join(dir, "via", name + ".mjs");
      const result = spawnSync(process.execPath, [file], { encoding: "utf8" });
      assert.equal(result.status, 1, name);
      assert.match(result.stderr, /usage:/);
    }
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
