// Fixed direct-paint profile. General SDK users should use KinoDecoder.
import { parseHeader, parseWeightBlock, parseStageChunk, computeGeometry,
  tileWidthForPlane, tileGrid, statesPerTile } from "./parser.js";
import { LBN, getGpuTables } from "./tables.js";
import { packArmWeights } from "./wgsl-entropy.js";
import { replaceImage } from "./native-image.js";

const MAX = 1 << 20;
function check(condition) { if (!condition) throw Error("Invalid KNP3 photo"); }

// Complete, opaque sRGB U3+ Max, with or without the preview head. The
// preview weights still have to be consumed even on a full-only display.
export function preparePhoto(bytes, canvas) {
  check(bytes instanceof Uint8Array && bytes.length <= MAX);
  const h = parseHeader(bytes), { width, height, stage1End, stage2End, stage3End } = h;
  check(!h.mode && !h.primaries && (h.flags & ~1) === 18 && h.tileW === 128 &&
    h.qCh === 24 && h.hCh === 24 && h.fCh === 16 && h.armH0 === 16 && h.armH1 === 8 &&
    width === canvas.width && height === canvas.height && stage3End === bytes.length &&
    ((width === 720 && height === 720 && h.scales === 7) ||
     (width === 1440 && height === 480 && h.scales === 8)));
  const weights = parseWeightBlock(bytes.subarray(0, stage1End), h);
  check(weights.synth.b3.every(Number.isFinite) && (!h.hasPreviewHead || weights.synth.r4b.every(Number.isFinite)) &&
    weights.planeParams.every(x => x.floor < LBN));
  let start = weights.stage1Start;
  const masks = [(1 << (h.P - 4)) - 1, 1, 7];
  const chunks = [stage1End, stage2End, stage3End].map((end, i) => {
    const chunk = parseStageChunk(bytes, start, end);
    check(start + chunk.bytesRead === end && !(chunk.skipMask & ~masks[i]));
    start = end;
    return chunk;
  });
  // Check state capacity before allocating GPU resources.
  const geometry = computeGeometry(width, height, h.scales), { dims, scaleOf } = geometry;
  for (let p = h.P - 1; p >= 3; p--) {
    const chunk = chunks[p === 3 ? 1 : 0];
    if (chunk.skipMask & (1 << (p === 3 ? 0 : h.P - 1 - p))) continue;
    const sc = scaleOf[p], tw = tileWidthForPlane(h.tileW, p, sc);
    statesPerTile(chunk.numStates, tileGrid(...dims[sc], tw).tiles);
  }
  return { h, weights, chunks, geometry };
}

// The fixed HTTP/2 endpoint sends an exact, uncompressed Content-Length.
// Refuse redirects, wrong origins, overflow, truncation and stale geometry.
async function image(signal, integrity) {
  if (integrity !== undefined) check("integrity" in Request.prototype && /^sha256-[A-Za-z0-9+/]{43}=$/.test(integrity));
  const r = await fetch(location.origin + "/image.kino", { redirect: "error", priority: "high", signal, integrity });
  const n = Number(r.headers.get("content-length"));
  check(r.status === 200 && Number.isInteger(n) && n >= 32 && n <= MAX);
  const bytes = new Uint8Array(n), reader = r.body.getReader();
  let end = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    bytes.set(value, end);
    end += value.length;
  }
  check(end === n);
  return bytes;
}

// Opaque f32 canvas only. The existing planners decide the shader code,
// packing, dimensions, bindings, tiling, ordering and per-plane skips.
async function draw(canvas, device, { Plan, Arena, uploadStorage }, { h, weights: W, chunks, geometry: G }) {
  const ctx = canvas.getContext("webgpu"), format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, colorSpace: "srgb", alphaMode: "opaque" });
  const view = ctx.getCurrentTexture().createView(), plan = new Plan();
  plan.device = device;
  plan._tb = uploadStorage(device, getGpuTables());
  plan._sm = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" });
  const arena = new Arena(device.limits.minUniformBufferOffsetAlignment), ops = [];
  const c = packArmWeights(W.arm.causal, 22, h.armH0), d = packArmWeights(W.arm.detail, 10, h.armH1);
  const a = arena.push(c.data), b = arena.push(d.data);
  const { QB, EB, PB } = plan._mkCoreBufs(G, h.width * h.height * 4, false);
  const planes = Array.from({ length: G.P - 4 }, (_, i) => G.P - 1 - i);
  const temp = [plan._tb, QB, EB, PB,
    ...plan._planCausal(ops, arena, h, G, W, chunks[0], planes, QB, EB, a, c, 0),
    ...plan._planCausal(ops, arena, h, G, W, chunks[1], [3], QB, EB, a, c, 0),
    ...plan._planDetail(ops, arena, h, G, W, chunks[2], QB, EB, PB, b, d, 0)];
  const { temps, texs } = plan._planSynth(ops, arena, h, G, W, QB, QB);
  const uniforms = arena.upload(device), enc = device.createCommandEncoder();
  const bind = (pass, pipe, entries) => {
    pass.setPipeline(pipe);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }));
  };
  for (const op of ops) {
    const pass = enc.beginComputePass();
    bind(pass, op.pipe, op.entries(uniforms));
    pass.dispatchWorkgroups(...op.wg);
    pass.end();
  }
  const blit = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(blit, 0, new Uint32Array([h.width, h.height, 0, 0]));
  const pass = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: "clear", storeOp: "store" }] });
  bind(pass, plan._blitPipe(format), [{ binding: 0, resource: { buffer: blit } }, { binding: 1, resource: { buffer: QB } }]);
  pass.draw(3);
  pass.end();
  device.queue.submit([enc.finish()]);
  await device.queue.onSubmittedWorkDone();
  for (const r of [...temp, ...temps, ...texs, uniforms, blit]) r.destroy();
}

export async function displayPhoto(canvas, api, integrity) {
  const cancel = new AbortController();
  let device, timer;
  async function acquire() {
    const adapter = await navigator.gpu.requestAdapter();
    cancel.signal.throwIfAborted();
    device = await adapter.requestDevice({ requiredFeatures: ["shader-f16", "float32-filterable"],
      requiredLimits: { maxComputeWorkgroupStorageSize: 20480 } });
    if (cancel.signal.aborted) device.destroy();
    cancel.signal.throwIfAborted();
  }
  async function paint() {
    const [, bytes] = await Promise.all([acquire(), image(cancel.signal, integrity)]);
    const frame = preparePhoto(bytes, canvas);
    async function submit() {
      for (const kind of ["validation", "internal", "out-of-memory"]) device.pushErrorScope(kind);
      await draw(canvas, device, api, frame);
      const errors = await Promise.all([device.popErrorScope(), device.popErrorScope(), device.popErrorScope()]);
      if (errors.some(Boolean)) throw Error("GPU error");
    }
    await Promise.race([submit(), device.lost.then(() => { throw Error("Lost GPU"); })]);
    const { mode, primaries, width, height } = frame.h;
    return { backend: "webgpu", mode, primaries, width, height };
  }
  try {
    return await Promise.race([paint(), new Promise((_, reject) => {
      timer = setTimeout(() => reject(Error("Photo timeout")), 12000);
    })]);
  } catch (error) {
    cancel.abort();
    device?.destroy();
    await replaceImage(canvas, location.origin + "/fallback", { priority: "high" });
    return { backend: "fallback", error: String(error) };
  } finally { clearTimeout(timer); }
}
