// Compile an isolated public film profile from the normative SDK planners.
// All specialization happens at build time. The browser never evaluates JS
// source strings or loads a second decoder. The general SDK is unchanged.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { KinoDecoder } from "../src/decoder.js";
import { readHeader } from "../src/hero-corrections.js";
import { parseHero } from "../src/hero-input.js";
import { packArmWeights, extWGSL, waveWGSL, coarseWGSL, detailWGSL, ransWGSL } from "../src/wgsl-entropy.js";
import { stageSpec, stageWGSL, packCoarseWGSL, upHWGSL, upVWGSL,
  previewQWGSL, previewUpWGSL, blitCanvasWGSL } from "../src/wgsl-synth.js";

const dir = join(import.meta.dirname, "../src");
const sha = data => createHash("sha256").update(data).digest("hex");
function once(input, before, after) {
  assert.equal(input.split(before).length, 2, "stale hero specialization: " + before);
  return input.replace(before, () => after);
}

export function heroMetadata(bytes) {
  const { h: { width, height, stage1End: prefix } } = readHeader(bytes);
  const meta = { width, height, bytes: bytes.length, prefix,
    sha256: sha(bytes), prefixSha256: sha(bytes.subarray(0, prefix)) };
  parseHero(bytes, meta);
  return meta;
}

// Only the matrix layout enters the entropy shader, never image weights.
function layout(ni, n) {
  const zeros = size => new Int32Array(size);
  return packArmWeights({ w1: zeros(ni * n), w2: zeros(n * n), b1: zeros(n), b2: zeros(n),
    sm: zeros(ni), sl: zeros(ni), wm: zeros(n), wl: zeros(n) }, ni, n);
}

// Render at the original resolution. Sample the quarter-resolution features
// exactly as previewUpWGSL, preserving its dither and UNORM8 quantization.
function preview() {
  const source = previewUpWGSL(), blit = blitCanvasWGSL();
  let head = source.slice(0, source.indexOf("@compute"));
  head = once(head, "@group(0) @binding(3) var<storage,read_write> O:array<u32>;", "");
  const vs = blit.slice(blit.indexOf("@vertex"), blit.indexOf("let c=unpack"));
  const body = source.slice(source.indexOf("var rgb="));
  return head + vs + "let id=vec2<u32>(p.xy);" +
    once(body, "O[id.y*u.w+id.x]=pack4x8unorm(vec4<f32>(rgb,1.0));",
      "return unpack4x8unorm(pack4x8unorm(vec4<f32>(rgb,1.0)));");
}

// In f32 the final convolution's scratch tile is dead after its barrier.
// Store the 3x3 luminance neighbourhood in that tile's first channel.
// This fits the 16 KiB WebGPU workgroup limit.
function shareTile(code) {
  const old = "var<workgroup> YL:array<f32,1024>;";
  assert(code.lastIndexOf("workgroupBarrier();", code.indexOf("YL[o")) > code.lastIndexOf("T["));
  const shared = once(code, old, "").replace(/YL\[([^\]]+)\]/g, "T[$1].x");
  assert(!shared.includes("YL") && shared.includes("].x=dot("));
  return shared;
}

export function heroShaders() {
  const h = { scales: 8, qCh: 24, hCh: 24, fCh: 16, fullCrossGate: true };
  const stage = name => stageWGSL(stageSpec(name, h), "f32");
  const a = layout(22, 16), d = layout(10, 8);
  const wave = waveWGSL(a.L, a.mats, "TILEWIDTH");
  assert.equal(wave.split("TILEWIDTHu").length, 4);
  assert.equal(wave.split("TILEWIDTH").length, 5);
  const common = { ext: extWGSL(),
    // q0 is a spare uniform word. Tile width remains plane-dependent.
    wave: wave.replaceAll("TILEWIDTHu", "u.q0").replace("TILEWIDTH", "i32(u.q0)"),
    pC: packCoarseWGSL("f32"), "uH:1": upHWGSL(1, "f32"), "uH:2": upHWGSL(2, "f32"),
    "uV:1:1:1": upVWGSL(1, 1, 1, "f32"), "uV:1:2:1": upVWGSL(1, 2, 1, "f32"),
    "uV:2:2:1": upVWGSL(2, 2, 1, "f32"), "sq:2:24": stage("q") };
  const rest = { coarse: coarseWGSL(), "d:8": detailWGSL(d.L, d.mats), rans: ransWGSL(4),
    "uV:2:3:4": upVWGSL(2, 3, 4, "f32"), "sh:3:2:24": stage("h"), "sf:16:1": shareTile(stage("f")) };
  return { common: Object.keys(common), rest: Object.keys(rest),
    shaders: { ...common, ...rest, head: previewQWGSL(2, 2, "f32") },
    blit: blitCanvasWGSL(), preview: preview() };
}

function specialized() {
  const read = (file, id) => {
    const source = readFileSync(join(dir, file), "utf8");
    assert.equal(sha(source), id, "review hero specialization after changing " + file);
    return source;
  };
  read("wgsl-entropy.js", "bf6cf55174938d822afbfa1df6653752ef2bff0e54ad7b8a8edb85398331f5d1");
  read("wgsl-synth.js", "d87663e8bed18de2e0752f7d9aaa1781eb7d548838d21d53b0e30007c61d9068");
  const source = read("decoder.js", "7c6124f932f6915aae456d1fef95d69234d766807253640ceb744877d1608250");
  const prelude = source.slice(0, source.indexOf("async function loadWasm"))
    .replace(/^import .* from ".\/flat.js";$/m, "")
    .replace(/^const strips = .*$/m, "const strips = (n, step, f) => f(0, n);");
  let methods = ["_planCausal", "_planDetail", "_planSynth", "_mkCoreBufs"]
    .map(name => KinoDecoder.prototype[name].toString()).join("\n");
  const swap = (before, after) => { methods = once(methods, before, after); };
  swap("this.#format", 'synthesisFormat("f32")');
  swap("keepQ ? 0 : outB), BU.STORAGE | BU.COPY_SRC", "keepQ ? 0 : outB), BU.STORAGE | BU.COPY_DST");
  swap("if (h.halfOwnOnly)", "if (false)");
  swap("stripH: sH = 0", "stripH: sH = 0, reuse");
  // Only planes 9 through 4 enter lin2 and the quarter feature textures.
  // Plane 3 and detail data are first consumed by the half pass.
  swap("let lin2 = null;", "let lin2 = reuse?.lin2;");
  swap("if (h.qCh > 0 || !h.halfOwnOnly || previewOnly)", "if (!reuse)");
  swap("let fqV = null;", "let fqV = reuse?.fqV;");
  swap("if (h.qCh > 0)", "if (!reuse)");
  swap("if (previewOnly && h.hasPreviewHead)", "if (previewOnly)");
  const i = methods.indexOf("const pvUp ="), j = methods.indexOf("return { temps, texs };", i);
  assert(i > 0 && j > i);
  methods = methods.slice(0, i) + "return { temps, texs, retained:{lin2,fqV}, view:pvV };" +
    methods.slice(j + "return { temps, texs };".length);
  swap("makeEntropyUniform({ w, h: hi, off: qOffsets[p]", "widthU(tw, { w, h: hi, off: qOffsets[p]");
  // Bake shader generators into the module and use the exact same keys
  // as the planner, except that all four tile widths now share one shader.
  methods = methods.replace(/this\._pipe\(([^,\n]+), (?:\(\) => )?\w+(?:\([^()]*\))?\)/g,
    (_, key) => "this._pipes[" + (key.startsWith("`w:") ? '"wave"' :
      key.startsWith("`pvQ:") ? '"head"' : key) + "]");
  assert(!methods.includes("this._pipe("));
  return prelude + `
    function widthU(tw, options) {
      const data = makeEntropyUniform(options);
      new Uint32Array(data.buffer)[14] = tw;
      return data;
    }
    class Plan { ${methods} }
    import { showHero } from "./hero-render.js";
    const api = { Plan, Arena, packU, uploadStorage, ...${JSON.stringify(heroShaders())} };
    export const show = (canvas, metadata, options) => showHero(canvas, metadata, api, options);
  `;
}

// Build-time access for the experimental predictor benchmark. The public
// loader still uses exactly the standard sources, options and entry point.
export function heroBuildOptions({ page = false } = {}) {
  const contents = specialized() + (page ? 'document.getElementById("kino-module").ready(show);' : "");
  return { stdin: { contents, resolveDir: dir, sourcefile: "hero.mjs" },
    format: "esm", target: "es2022", minify: true, bundle: true, write: false,
    mangleProps: /^_|^(?:qOffsets|stage1End|stage2End|stage3End|stage1Start|tileW|armH0|armH1|halfOwnOnly|fullCrossGate|hasPreviewHead|planeParams|bytesRead|skipMask|numStates|stBuffer|scaleOf|qTotal|previewOnly|stripH|ifce|synth|causal|detail|qCh|hCh|fCh|dither)$/,
  };
}

export function heroModule(options) {
  const { buildSync } = createRequire(import.meta.url)("esbuild");
  return buildSync(heroBuildOptions(options)).outputFiles[0].contents;
}
