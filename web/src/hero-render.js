// A two-submit direct-render path. Full-only display and the progressive
// variant use the same f32 output. A submission timestamp is NOT a paint.
import { check, checkMetadata, parseHero, receiveHero } from "./hero-input.js";
import { getGpuTables } from "./tables.js";
import { packArmWeights } from "./wgsl-entropy.js";
import { checkTarget, replaceImage } from "./native-image.js";

function compile(device, api, format, early, onError) {
  const plan = new api.Plan();
  plan.device = device;
  plan._tb = api.uploadStorage(device, getGpuTables());
  plan._sm = device.createSampler({ magFilter: "linear", minFilter: "linear" });
  plan._pipes = {};
  const module = code => device.createShaderModule({ code });
  const render = code => {
    const m = module(code);
    return device.createRenderPipelineAsync({ layout: "auto", vertex: { module: m, entryPoint: "vs" },
      fragment: { module: m, entryPoint: "fs", targets: [{ format }] } });
  };
  const submit = names => names.map(k => device.createComputePipelineAsync({
    layout: "auto", compute: { module: module(api.shaders[k]), entryPoint: "main" }
  }).then(p => { plan._pipes[k] = p; }));
  const common = submit(api.common);
  const preview = early ? Promise.all([render(api.preview), ...submit(["head"]), ...common]) : null;
  const full = Promise.all([render(api.blit), ...submit(api.rest), ...common]);
  // Background compilation can reject while a slow transfer is in progress.
  preview?.catch(onError);
  full.catch(onError);
  return { plan, preview, full };
}

function submitFrame(canvas, api, session, frame, preview, render) {
  const { h, G, W, chunks, upper } = frame;
  const { plan, format } = session;
  const dev = plan.device, ops = [];
  const arena = new api.Arena(dev.limits.minUniformBufferOffsetAlignment);
  const causal = packArmWeights(W.arm.causal, 22, 16), c = arena.push(causal.data);
  const { QB, EB, PB } = session.buffers ??= plan._mkCoreBufs(G, h.width * h.height * 4, false);
  const garbage = [];
  if (!session.retained) {
    garbage.push(...plan._planCausal(ops, arena, h, G, W, chunks[0], upper, QB, EB, c, causal, 0));
  }
  if (!preview) {
    const detail = packArmWeights(W.arm.detail, 10, 8);
    garbage.push(...plan._planCausal(ops, arena, h, G, W, chunks[1], [3], QB, EB, c, causal, 0),
      ...plan._planDetail(ops, arena, h, G, W, chunks[2], QB, EB, PB, arena.push(detail.data), detail, 0));
  }
  const { temps, texs, retained, view } = plan._planSynth(ops, arena, h, G, W, QB, QB,
    { previewOnly: preview, reuse: session.retained });
  const blit = arena.push(api.packU(32, [[0, h.width], [1, h.height], [5, 1]],
    preview ? [[2, 1 / h.width], [3, 1 / h.height]] : []));
  const uni = arena.upload(dev), enc = dev.createCommandEncoder();
  const bind = (pass, pipe, entries) => {
    pass.setPipeline(pipe);
    pass.setBindGroup(0, dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }));
  };
  // Each dispatch has its own WebGPU usage scope. All inter-dispatch
  // dependencies, including the preview-to-full reuse, stay on one queue.
  const compute = enc.beginComputePass();
  for (const op of ops) {
    bind(compute, op.pipe, op.entries(uni));
    compute.dispatchWorkgroups(...op.wg);
  }
  compute.end();
  // The KPR1 side information is applied to the packed RGBA8 output
  // between the last compute dispatch and the blit. No extra frame or
  // GPU readback, and no patch can affect the preview's coarse state.
  if (frame.patches) {
    const data = api.uploadStorage(dev, frame.patches.rgba, GPUBufferUsage.COPY_SRC);
    for (const { src, dst, length } of frame.patches.runs)
      enc.copyBufferToBuffer(data, src, QB, dst, length);
    garbage.push(data);
  }
  if (!session.ctx) {
    const ctx = session.ctx = canvas.getContext("webgpu");
    ctx.configure({ device: dev, format, colorSpace: "srgb", alphaMode: "opaque" });
  }
  const pass = enc.beginRenderPass({ colorAttachments: [{
    view: session.ctx.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store"
  }] });
  bind(pass, render, [{ binding: 0, resource: { buffer: uni, ...blit } },
    ...preview ? [{ binding: 1, resource: view }, { binding: 2, resource: plan._sm }] :
      [{ binding: 1, resource: { buffer: QB } }]]);
  pass.draw(3);
  pass.end();
  dev.queue.submit([enc.finish()]);
  const submitted = performance.now();
  // Queue submissions retain the resources they reference. Between
  // submissions only the shared coarse buffers and features must survive.
  if (preview) {
    session.retained = retained;
    session.keep = [...retained.lin2, ...texs.slice(0, 2)];
    garbage.push(...temps.filter(b => !session.keep.includes(b)), ...texs.slice(2));
  } else {
    garbage.push(...temps, ...texs, QB, EB, PB, plan._tb, ...session.keep);
  }
  for (const item of [...garbage, uni]) item.destroy();
  return submitted;
}

export async function showHero(canvas, meta, api, { signal, preview = true } = {}) {
  const m = { ...meta }, { width, height } = m;
  checkMetadata(m);
  checkTarget(canvas, width, height, signal);
  const control = new AbortController();
  const cancel = cause => control.abort(cause);
  const stop = () => cancel(signal.reason);
  const ensure = () => {
    checkTarget(canvas, width, height, control.signal);
    check(canvas.isConnected);
  };
  const deadline = setTimeout(() => cancel(Error("KNP3 timeout")), 12000);
  const abort = new Promise((_, reject) => {
    control.signal.addEventListener("abort", () => reject(control.signal.reason), { once: true });
  });
  signal?.addEventListener("abort", stop, { once: true });
  const diagnostics = {}, progress = { remaining: m.bytes };
  const early = preview && m.bytes - m.prefix >= 8192;
  let device;
  async function acquire() {
    const adapter = await navigator.gpu.requestAdapter();
    ensure();
    check(adapter && !adapter.info?.isFallbackAdapter);
    device = await adapter.requestDevice({ requiredFeatures: ["shader-f16", "float32-filterable"] });
    if (control.signal.aborted) device.destroy();
    ensure();
    device.lost.then(() => cancel(Error("Lost GPU")));
    for (const kind of ["validation", "internal", "out-of-memory"]) device.pushErrorScope(kind);
    const format = navigator.gpu.getPreferredCanvasFormat();
    const session = { format, keep: [], ...compile(device, api, format, early, cancel) };
    diagnostics.device = performance.now();
    return session;
  }
  async function load() {
    check(navigator.gpu && crypto.subtle);
    let resolve;
    const prefix = new Promise(r => { resolve = r; });
    const full = receiveHero(m.src, m, control.signal, early ? resolve : null, progress);
    const timestamp = key => { diagnostics[key] = performance.now(); };
    full.then(() => timestamp("verified"), cancel);
    if (early) prefix.then(() => timestamp("prefix"), cancel);
    const session = await acquire();
    if (early && progress.remaining >= 8192) {
      const first = await Promise.race([Promise.all([prefix, session.preview]), full.then(() => null)]);
      if (first && progress.remaining >= 8192) {
        const [bytes, [pipeline]] = first;
        const frame = parseHero(bytes, m);
        ensure();
        diagnostics.preview = submitFrame(canvas, api, session, frame, true, pipeline);
      }
    }
    const [bytes, [pipeline]] = await Promise.all([full, session.full]);
    const frame = parseHero(bytes, m);
    ensure();
    diagnostics.submit = submitFrame(canvas, api, session, frame, false, pipeline);
    const [errors] = await Promise.all([Promise.all([device.popErrorScope(), device.popErrorScope(),
      device.popErrorScope()]), device.queue.onSubmittedWorkDone()]);
    ensure();
    check(!errors.some(Boolean));
    return { element: canvas, native: false, diagnostics, release: () => device.destroy() };
  }
  try {
    return await Promise.race([load(), abort]);
  } catch (error) {
    cancel(error);
    device?.destroy();
    checkTarget(canvas, width, height, signal);
    if (!m.fallback || !canvas.isConnected) throw error;
    const element = await replaceImage(canvas, m.fallback, { signal, priority: "high" });
    return { element, native: true, error, diagnostics };
  } finally {
    clearTimeout(deadline);
    signal?.removeEventListener("abort", stop);
  }
}
