import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { parse, workspace } from "./run.mjs";

test("the public runner stays offline unless asked and rejects contradictory stages", () => {
  assert.deepEqual(parse(["study"]), { path: resolve("study"), fetch: false, prepare: true, measure: true });
  assert.equal(parse(["study", "--fetch", "--prepare-only"]).measure, false);
  assert.equal(parse(["study", "--measure-only"]).prepare, false);
  for (const extra of [["--prepare-only", "--measure-only"], ["--measure-only", "--fetch"],
    ["--fetch", "--fetch"], ["--install"], ["--resume"]]) assert.throws(() => parse(["study", ...extra]));
});

test("never place photos inside the source checkout or overwrite a journal", () => {
  assert.throws(() => workspace(parse([import.meta.dirname, "--fetch"])), /outside/);
  const root = mkdtempSync(join(tmpdir(), "kino-work-"));
  const path = join(root, "study");
  try {
    assert.throws(() => workspace(parse([path])));
    assert(!existsSync(path));
    const { real, paths } = workspace(parse([path, "--fetch"]));
    mkdirSync(join(real, "source"));
    writeFileSync(join(real, "source", "kodim01.png"), "stand-in");
    assert.deepEqual(workspace(parse([path])).paths, paths);
    writeFileSync(paths[2], "partial");
    assert.throws(() => workspace(parse([path, "--fetch"])), /overwrite/);
  } finally { rmSync(root, { force: true, recursive: true }); }
});
