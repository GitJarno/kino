// Invoke the same programs as a manual run. Only --fetch authorizes the
// download step. There is no auto-install, sample replacement or re-timing.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { accessSync, constants, existsSync, mkdirSync, realpathSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { isMain } from "../../../web/scripts/is-main.mjs";
import { cleanRevision } from "../instruments.mjs";
import { unpack } from "../receipts.mjs";
import { report } from "./audit.mjs";

const require = createRequire(import.meta.url);
const repo = realpathSync(join(import.meta.dirname, "../../.."));
const files = ["preflight.jsonl", "preflight.json.br", "timing.jsonl", "timing.json.br", "report.json"];
const usage = "usage: run.mjs WORK [--fetch] [--prepare-only | --measure-only]";

export function parse([path, ...args]) {
  const fetch = args.includes("--fetch"), prepare = !args.includes("--measure-only");
  const measure = !args.includes("--prepare-only");
  assert(path && !path.startsWith("-") && new Set(args).size === args.length &&
    args.every(a => ["--fetch", "--prepare-only", "--measure-only"].includes(a)) &&
    (prepare || (measure && !fetch)), usage);
  return { path: resolve(path), fetch, prepare, measure };
}

export function workspace({ path, fetch }) {
  // Resolve the existing directory or its parent before creating anything.
  const real = existsSync(path) ? realpathSync(path) : join(realpathSync(dirname(path)), relative(dirname(path), path));
  const child = relative(repo, real);
  assert(isAbsolute(child) || child.startsWith(".." + sep) || child === "..", "keep WORK outside the checkout");
  if (fetch && !existsSync(real)) mkdirSync(real, { mode: 0o700 });
  if (!fetch) accessSync(join(real, "source", "kodim01.png"), constants.R_OK);
  const paths = files.map(f => join(real, f));
  for (const f of paths) assert(!existsSync(f), "refusing to repeat or overwrite " + f);
  return { real, paths };
}

function checkTools({ prepare, measure }) {
  require("sharp");
  const probe = (cmd, ...args) => execFileSync(cmd, args, { stdio: "pipe", timeout: 60000 });
  if (measure) {
    require("esbuild");
    require("playwright");
    assert(process.env.CHROME_PATH, "set CHROME_PATH to a compatible headless Chromium executable");
    accessSync(process.env.CHROME_PATH, constants.X_OK);
    probe("openssl", "version");
  }
  if (prepare) {
    for (const tool of ["ffmpeg", "ffprobe", "cjxl", "djxl", "cwebp"])
      probe(tool, tool.endsWith("jxl") ? "--version" : "-version");
    probe(process.env.PYTHON || "python3", "-B", "-c", "import numpy, torch");
  }
}

export function run(config) {
  const revision = cleanRevision();
  const { real, paths: [refs, plan, log, archive, output] } = workspace(config);
  checkTools(config);
  const call = (name, ...args) => execFileSync(process.execPath, [join(import.meta.dirname, name), ...args],
    { cwd: repo, stdio: "inherit" });
  if (config.prepare) {
    call("source.mjs", config.fetch ? "fetch" : "local", real);
    call("../lossless-controls.mjs", real, "2", "--resume");
    call("extra.mjs", real);
    call("fit.mjs", real);
  }
  if (!config.measure) return;
  assert.equal(cleanRevision(), revision);
  call("collect.mjs", "qualify", real, refs, plan);
  assert.equal(cleanRevision(), revision);
  call("collect.mjs", "collect", real, log, archive, plan);
  const result = report(unpack(plan), unpack(archive));
  writeFileSync(output, JSON.stringify(result, null, 2) + "\n", { flag: "wx", flush: true });
  console.log(output, result.decision);
  if (!result.decision.valid) process.exitCode = 1;
}

if (isMain(import.meta)) run(parse(process.argv.slice(2)));
