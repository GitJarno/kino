// Package a static hero with a verified native alternative. The public
// page contains no source paths, telemetry or runtime routing decisions.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { join } from "node:path";
import { isMain } from "./is-main.mjs";
import { brotliCompressSync } from "node:zlib";
import { toWebP } from "../src/alpha.js";
import { decodeLossless } from "../src/lossless.js";
import { dimensions } from "../src/lossless-shared.js";
import { staticInput } from "./static-input.mjs";

const require = createRequire(import.meta.url);
const digest = (data, encoding = "hex") => createHash("sha256").update(data).digest(encoding);
const asset = (bytes, ext) => digest(bytes).slice(0, 32) + "." + ext;
const escape = text => text.replaceAll("&", "&amp;").replaceAll('"', "&quot;")
  .replaceAll("<", "&lt;").replaceAll(">", "&gt;");

async function validate(bytes, fallback, profile) {
  const sharp = require("sharp");
  const raster = data => sharp(data, { limitInputPixels: 8388608 });
  const native = raster(fallback), meta = await native.metadata();
  const ext = staticInput(fallback, meta);
  const { width, height } = meta;
  dimensions(width, height);
  const raw = image => image.toColourspace("srgb").ensureAlpha().raw().toBuffer();
  const reference = await raw(native);
  const expected = { width, height };
  let rgba;
  if (profile === "KNA1") {
    const restored = raster(toWebP(bytes, expected));
    const info = await restored.metadata();
    assert.deepEqual([info.width, info.height], [width, height]);
    rgba = await raw(restored);
  } else if (profile === "KNL4") {
    const { decodeParallel } = await import("../src/parallel.js");
    rgba = decodeParallel(bytes, expected).rgba;
  } else {
    const decode = profile === "KNL3" ? (await import("../src/learned.js")).decodeLossless : decodeLossless;
    rgba = decode(bytes, expected).rgba;
  }
  assert.equal(rgba.length, width * height * 4);
  assert.equal(reference.length, rgba.length);
  for (let i = 0; i < rgba.length; i++) {
    if ((i & 3) !== 3 && !rgba[i | 3]) continue;
    if (reference[i] !== rgba[i]) throw Error("Native fallback differs at visible channel " + i);
  }
  return { width, height, ext, pixels: digest(rgba) };
}

export function runtime(profile, cache, wideCache = false) {
  assert(typeof wideCache === "boolean" && (!wideCache || (cache === true && profile === "KNL4")),
    "wide pixel caching requires a public KNL4 asset");
  const worker = profile === "KNL3" || profile === "KNL4";
  const family = profile === "KNL4" ? "Parallel" : "Learned";
  const api = worker ? "display" + family + (cache ? "Cached" : "Native")
    : profile === "KNA1" ? "displayAlpha" : "displayNative";
  const file = worker ? family.toLowerCase() : profile === "KNA1" ? "alpha" : "native";
  const source = `import { ${api} ${worker ? ",serve" + family : ""} } from "./display-${file}.js";
    ${worker ? 'if(typeof document==="undefined")serve' + family + '();' : ""}
    export const show=(target,signal)=>${api}(target,target.dataset.kino,null,
      {priority:"high",signal${worker ? ",workerURL:import.meta.url" : ""}${cache ? ",rgbaSha256:target.dataset.rgba" : ""}${wideCache ? ",wideCache:true" : ""}});`;
  const { outputFiles } = require("esbuild").buildSync({
    stdin: { contents: source, resolveDir: join(import.meta.dirname, "../src") },
    bundle: true, minify: true, target: "es2022", format: "esm", write: false,
  });
  assert.equal(outputFiles.length, 1);
  return Buffer.from(outputFiles[0].contents);
}

// Check only the public slot's metadata while the module is in flight.
// The decoder still verifies the actual bytes and digest before display.
const earlyLookup = split => `let pending=true;(async()=>{try{
let h=c.dataset.rgba,r=await caches.match(location.origin+"/.kino-pixels/"+(parseInt(h[0],16)%4),{cacheName:"kino-knl-pixels"});
r?.body?.cancel().catch(()=>{});
if(!pending||!c.isConnected||s.signal.aborted||r?.status===200&&r.headers.get("X-Kino-Pixels")==="knl3-srgba8-${split ? "v2/0" : "v1"}/"+c.width+"/"+c.height+"/"+h)return;
let l=document.createElement("link");l.rel="preload";l.as="fetch";l.crossOrigin="anonymous";l.fetchPriority="high";l.href=c.dataset.kino;document.head.append(l)
}catch{}})();`;

// Also used by the offline audit to reproduce both generated documents
// from content identifiers and dimensions, without loading the raster.
export function documents({ width, height, image, module, native, alt, publicCache, wideCache = false, pixels, dark = false, preloadMiss = false }) {
  assert(typeof wideCache === "boolean" && (!wideCache || publicCache === true),
    "wide pixel caching requires a public asset");
  assert(typeof preloadMiss === "boolean" && (!preloadMiss || publicCache === true),
    "preload on a pixel miss requires --public-cache");
  const background = dark ? ";background:#111" : "";
  const styles = selector => `body{margin:0${background}}main{max-width:${width}px;aspect-ratio:${width}/${height}}${selector}{display:block;width:100%;height:auto}`;
  const nativeCSS = styles("main img"), kinoCSS = styles("main img,canvas:not([hidden])");
  const head = css => '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">' +
    '<link rel="icon" href="data:,"><style>' + css + '</style>';
  const size = `width="${width}" height="${height}"`;
  const label = escape(alt);
  const img = `<img ${size} alt="${label}" fetchpriority="high" src="./${native}">`;
  const plain = head(nativeCSS) + "<body><main>" + img + "</main>";
  const aria = alt ? `role="img" aria-label="${label}"` : 'aria-hidden="true"';
  const marker = publicCache ? ` data-rgba="${pixels}"` : "";
  // Keep the failure path independent of the decoder module. Even an
  // import error or a hung stream can trigger just one native replacement.
  const guard = `(async()=>{const c=document.getElementById("kino-hero");c.hidden=false;let t,s;
function recover(){if(!c.isConnected)return;if(s)s.abort();let i=new Image(c.width,c.height);i.id=c.id;
i.alt=c.getAttribute("aria-label")||"";i.fetchPriority="high";i.src="./${native}";c.replaceWith(i)}
try{s=new AbortController();t=setTimeout(recover,60000);
${preloadMiss ? earlyLookup(wideCache && width * height > 786432) : ""}let m=await import("./${module}");${preloadMiss ? "pending=false;" : ""}if(c.isConnected)await m.show(c,s.signal)}
catch(e){recover()}finally{clearTimeout(t)}})()`;
  // A decoded-pixel hit must work even when the ordinary HTTP cache was
  // evicted. Eagerly fetching the file would defeat that property.
  // The target has already been parsed. On an opt-in cache probe, let
  // the inline module run without queuing behind deferred page code.
  const guardTag = '<script type="module"' + (preloadMiss ? " async" : "") + ">" + guard + "</script>";
  const enhanced = head(kinoCSS) +
    (publicCache ? "" : `<link rel="preload" as="fetch" href="./${image}" crossorigin media="(scripting: enabled)" fetchpriority="high">`) +
    `<link rel="modulepreload" href="./${module}" media="(scripting: enabled)" fetchpriority="high">` +
    `<body><main><noscript>${img}</noscript><canvas hidden id="kino-hero" ${size} ${aria} data-kino="./${image}"${marker}></canvas></main>` +
    guardTag;
  return { plain, enhanced, nativeCSS, kinoCSS, guard, guardTag };
}

export async function packWeb(bytes, fallback, alt,
  { publicCache = false, wideCache = false, brotli = false, forceKino = false, dark = false, preloadMiss = false } = {}) {
  assert(typeof alt === "string" && !alt.includes("\0"), "supply alt text, or an empty string for a decorative image");
  const profile = Buffer.from(bytes.subarray(0, 4)).toString("latin1");
  assert(["KNL1", "KNL3", "KNL4", "KNA1"].includes(profile), "expected a KNL1, KNL3, KNL4 or KNA1 file");
  const { width, height, ext, pixels } = await validate(bytes, fallback, profile);
  if (wideCache) {
    assert(width * height <= 1572864, "wide pixel cache limit is 1,572,864 pixels");
  } else {
    assert(!publicCache || (["KNL3", "KNL4"].includes(profile) && width * height <= 786432),
      "pixel caching requires a public KNL3 or KNL4 asset at or below 3 MiB decoded");
  }
  const js = runtime(profile, publicCache, wideCache);
  const image = asset(bytes, "kino"), module = asset(js, "js"), native = asset(fallback, ext);
  const { plain, enhanced, nativeCSS, kinoCSS, guard } =
    documents({ width, height, image, module, native, alt, publicCache, wideCache, pixels, dark, preloadMiss });
  const plainBody = Buffer.from(plain), enhancedBody = Buffer.from(enhanced);
  const brHtml = brotliCompressSync(enhancedBody), brScript = brotliCompressSync(js);
  const brPlain = brotliCompressSync(plainBody);
  const totals = {
    identity: { kino: enhancedBody.length + js.length + bytes.length, native: plainBody.length + fallback.length },
    br: { kino: brHtml.length + brScript.length + bytes.length, native: brPlain.length + fallback.length },
  };
  const encoding = brotli ? "br" : "identity", costs = totals[encoding];
  const selected = forceKino || costs.kino < costs.native ? "kino" : "native";
  const files = new Map([[native, fallback]]);
  if (selected === "kino") {
    files.set(image, bytes);
    files.set(module, js);
    if (brotli) files.set(module + ".br", brScript);
  }
  files.set("index.html", selected === "kino" ? enhancedBody : plainBody);
  if (brotli) files.set("index.html.br", selected === "kino" ? brHtml : brPlain);
  const assets = Object.fromEntries([...files].map(([name, data]) =>
    [name, { bytes: data.length, sha256: digest(data) }]));
  const report = { profile, width, height, selected, encoding, forceKino, publicCache, dark, totals, assets,
    ...(preloadMiss && { preloadMiss }), ...(wideCache && { wideCache }),
    styleHash: "sha256-" + digest(selected === "kino" ? kinoCSS : nativeCSS, "base64"),
    guardHash: selected === "kino" ? "sha256-" + digest(guard, "base64") : undefined };
  return { files, report };
}

if (isMain(import.meta)) {
  const [src, native, dir, alt, ...flags] = process.argv.slice(2);
  assert(src && native && dir && alt !== undefined && new Set(flags).size === flags.length &&
    !(flags.includes("--public-cache") && flags.includes("--public-cache-wide")) &&
    flags.every(v => ["--public-cache", "--public-cache-wide", "--preload-miss", "--br", "--force-kino", "--dark"].includes(v)),
    "usage: pack-web.mjs FILE.kino FALLBACK NEW_DIRECTORY ALT [--br] [--public-cache | --public-cache-wide] [--preload-miss] [--force-kino] [--dark]");
  const result = await packWeb(await readFile(src), await readFile(native), alt, {
    publicCache: flags.includes("--public-cache") || flags.includes("--public-cache-wide"),
    wideCache: flags.includes("--public-cache-wide"), brotli: flags.includes("--br"), forceKino: flags.includes("--force-kino"),
    dark: flags.includes("--dark"), preloadMiss: flags.includes("--preload-miss"),
  });
  await mkdir(dir);
  for (const [name, data] of result.files) await writeFile(join(dir, name), data, { flag: "wx" });
  console.log(JSON.stringify(result.report, null, 2));
}
