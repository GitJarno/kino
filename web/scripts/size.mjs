// Measures raw, gzip-9, and Brotli-11 byte sizes of web/src/ (ESM files + bundled single-file).

import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const srcDir = path.join(root, "src");
const files = ["tables.js", "parser.js", "flat.js", "wgsl-entropy.js", "wgsl-synth.js", "decoder.js", "index.js"];

const br11 = (buf) =>
  zlib.brotliCompressSync(buf, {
    params: {
      [zlib.constants.BROTLI_PARAM_QUALITY]: 11,
      [zlib.constants.BROTLI_PARAM_MODE]: zlib.constants.BROTLI_MODE_TEXT,
    },
  }).byteLength;

const gz9 = (buf) => zlib.gzipSync(buf, { level: 9 }).byteLength;

// Strip comments and leading indentation conservatively (preserving strings & template literals).
function stripMinimal(src) {
  return src
    .replace(/^\s*\/\/.*$/gm, "")
    .replace(/^[ \t]+/gm, "")
    .replace(/\n{2,}/g, "\n")
    .trim() + "\n";
}

// Optional esbuild bundle+minify check when esbuild is installed on PATH.
function tryEsbuild() {
  try {
    const out = execFileSync("esbuild", [
      path.join(srcDir, "index.js"),
      "--bundle",
      "--format=esm",
      "--minify",
    ], { encoding: "buffer", stdio: ["ignore", "pipe", "ignore"] });
    return out;
  } catch {
    return null;
  }
}

console.log("File                 |   Raw B | Gzip-9 B |  Br-11 B | Strip Br-11 B");
console.log("---------------------|---------|----------|----------|--------------");
let allRaw = "", allStrip = "", neuralRaw = "", wgslRaw = "";
for (const file of files) {
  const txt = fs.readFileSync(path.join(srcDir, file), "utf8");
  const rawBuf = Buffer.from(txt, "utf8");
  const stripBuf = Buffer.from(stripMinimal(txt), "utf8");
  allRaw += txt + "\n";
  allStrip += stripMinimal(txt);
  if (file !== "flat.js" && file !== "index.js") neuralRaw += txt + "\n";
  if (file.startsWith("wgsl-")) wgslRaw += txt + "\n";
  console.log(
    `${file.padEnd(20)} | ${String(rawBuf.byteLength).padStart(7)} | ${String(gz9(rawBuf)).padStart(8)} | ${String(br11(rawBuf)).padStart(8)} | ${String(br11(stripBuf)).padStart(13)}`,
  );
}

const totalBuf = Buffer.from(allRaw, "utf8");
const stripBuf = Buffer.from(allStrip, "utf8");
const neuralBuf = Buffer.from(neuralRaw, "utf8");
const wgslBuf = Buffer.from(wgslRaw, "utf8");

console.log("---------------------|---------|----------|----------|--------------");
console.log(`${"WGSL only (2 files)".padEnd(20)} | ${String(wgslBuf.byteLength).padStart(7)} | ${String(gz9(wgslBuf)).padStart(8)} | ${String(br11(wgslBuf)).padStart(8)} | ${String(br11(Buffer.from(stripMinimal(wgslRaw)))).padStart(13)}`);
console.log(`${"Neural Core (no flat)".padEnd(20)} | ${String(neuralBuf.byteLength).padStart(7)} | ${String(gz9(neuralBuf)).padStart(8)} | ${String(br11(neuralBuf)).padStart(8)} | ${String(br11(Buffer.from(stripMinimal(neuralRaw)))).padStart(13)}`);
console.log(`${"ALL web/src/ (7)".padEnd(20)} | ${String(totalBuf.byteLength).padStart(7)} | ${String(gz9(totalBuf)).padStart(8)} | ${String(br11(totalBuf)).padStart(8)} | ${String(br11(stripBuf)).padStart(13)}`);

const esb = tryEsbuild();
if (esb) {
  console.log(`${"esbuild --minify".padEnd(20)} | ${String(esb.byteLength).padStart(7)} | ${String(gz9(esb)).padStart(8)} | ${String(br11(esb)).padStart(8)} |`);
}
