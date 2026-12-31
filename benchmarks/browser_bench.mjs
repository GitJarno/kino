// Chromium bytes-to-pixels benchmark. All resources are fulfilled by Playwright.
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { execFileSync } from 'node:child_process';

const { values: args } = parseArgs({ options: {
  ...Object.fromEntries(['kino', 'avif', 'webp', 'rust', 'wasm', 'sdk', 'out',
    'cold', 'warm', 'network-runs'].map(k => [k, { type: 'string' }])),
  help: { type: 'boolean' }, headed: { type: 'boolean' },
} });
if (args.help) {
  console.log(`node browser_bench.mjs --kino image.kino --rust reference.rgba
  --avif image.avif --webp image.webp [--wasm decoder.wasm] [--out results.json]
  [--cold 5] [--warm 30] [--network-runs 3] [--headed] [--sdk index.js]
Rust output must be straight RGBA8 row-major or a PNG (requires Python and Pillow).`);
  process.exit(0);
}
const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const sdk = resolve(args.sdk ?? fileURLToPath(new URL('../web/src/index.js', import.meta.url)));
if (!existsSync(sdk)) throw Error('Missing web/src/index.js. Build the web decoder or set --sdk.');
const runs = { cold: +(args.cold ?? 5), warm: +(args.warm ?? 30), network: +(args['network-runs'] ?? 3) };
if (Object.values(runs).some(n => !Number.isSafeInteger(n) || n < 1)) throw Error('Invalid run count');
const inputs = {};
for (const key of ['kino', 'avif', 'webp', 'rust', ...(args.wasm ? ['wasm'] : [])]) {
  if (!args[key]) throw Error('Missing --' + key);
  inputs[key] = readFileSync(args[key]);
}
const data = inputs.kino;
if (data.length < 32 || data.toString('ascii', 0, 4) !== 'KNP3' || data[4] !== 1)
  throw Error('Expected KNP3 v1');
if (![0, 2].includes(data[5])) throw Error('WebGPU progressive comparison requires a neural stream');
const width = data.readUInt16LE(8), height = data.readUInt16LE(10);
const boundaries = [20, 24, 28].map(offset => data.readUInt32LE(offset));
const [a, b, c] = boundaries;
if (!width || !height || width > 16384 || height > 16384 || !(32 < a && a < b && b < c && (data[5] ? c < data.length : c === data.length)))
  throw Error('Inconsistent dimensions or stage boundaries');
if (extname(args.rust).toLowerCase() === '.png') {
  inputs.rust = execFileSync(process.env.PYTHON || 'python3', ['-c',
    'from PIL import Image; import sys; im=Image.open(sys.argv[1]); assert im.size==tuple(map(int,sys.argv[2:])); sys.stdout.buffer.write(im.convert("RGBA").tobytes())',
    args.rust, String(width), String(height)], { maxBuffer: width * height * 4 + 1024 });
}
if (inputs.rust.length !== width * height * 4) throw Error('Rust reference length mismatch');

const networks = {
  '3G': { mbps: 1.6, rtt: 150 }, '4G': { mbps: 12, rtt: 50 },
  '5G': { mbps: 80, rtt: 20 }, Fiber: { mbps: 300, rtt: 10 },
};
const paths = ['webgpu', 'avif', ...(args.wasm ? ['wasm'] : []), 'webp'];
const mac = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const executablePath = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH ||
  [chromium.executablePath(), mac, '/Applications/Chromium.app/Contents/MacOS/Chromium'].find(existsSync);
const browser = await chromium.launch({ executablePath, headless: !args.headed });
const metadata = { sdk_sha256: {}, headless: !args.headed, chromium: browser.version(), playwright: require('playwright/package.json').version,
  width, height, boundaries, mode: data[5], flags: data[6], channels: [...data.subarray(12, 15)],
  runs, networks, paths,
  files: Object.fromEntries(Object.entries(inputs).map(([k, buf]) =>
    [k, { bytes: buf.length, sha256: createHash('sha256').update(buf).digest('hex') }])) };

// Runs in the page. Native and WASM use a common upload and blit.
// The timer excludes asset loading and presentation setup. Cold includes decoder init.
async function setup({ width, height, boundaries, wasm }) {
  const read = async name => new Uint8Array(await (await fetch('/input/' + name)).arrayBuffer());
  const [kino, avif, webp, rust, sdk] = await Promise.all([
    read('kino'), read('avif'), read('webp'), read('rust'), import('/sdk/index.js'),
  ]);
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw Error('WebGPU adapter unavailable');
  const requiredFeatures = ['timestamp-query', 'shader-f16'].filter(f => adapter.features.has(f));
  const device = await adapter.requestDevice({ requiredFeatures, requiredLimits: {
    maxBufferSize: Math.min(adapter.limits.maxBufferSize, 256 * 1024 * 1024),
    maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 256 * 1024 * 1024),
  } });
  const errors = [];
  device.addEventListener('uncapturederror', e => errors.push(e.error.message));
  const canvas = document.querySelector('canvas');
  canvas.width = width;
  canvas.height = height;
  const gpuCanvas = document.createElement('canvas');
  document.body.append(gpuCanvas);
  for (const surface of [canvas, gpuCanvas]) {
    surface.style.cssText = 'position:fixed;inset:0;max-width:100vw;max-height:100vh';
  }
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'premultiplied',
    colorSpace: kino[18] ? 'display-p3' : 'srgb' });
  const module = device.createShaderModule({ code: `
    @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
      return vec4f(array<vec2f,3>(vec2f(-1,-1), vec2f(3,-1), vec2f(-1,3))[i], 0, 1);
    }
    @group(0) @binding(0) var src: texture_2d<f32>;
    @fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
      let uv = p.xy / vec2f(${width}.0, ${height}.0);
      let c = textureLoad(src, vec2i(uv * vec2f(textureDimensions(src))), 0);
      return vec4f(c.rgb * c.a, c.a);
    }` });
  const pipeline = await device.createRenderPipelineAsync({
    layout: 'auto', vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format }] },
  });
  const timed = device.features.has('timestamp-query');
  const querySet = timed && device.createQuerySet({ type: 'timestamp', count: 2 });
  const result = timed && device.createBuffer({ size: 16,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const readback = timed && device.createBuffer({ size: 16,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const wasmBytes = wasm ? await read('wasm') : null;
  const decoders = new Map();
  async function decoder(path) {
    if (!decoders.has(path)) {
      const instance = await sdk.KinoDecoder.create(path === 'webgpu' ? { device }
        : { preferWebGPU: false, wasmUrl: wasmBytes });
      if (instance.backend !== path) throw Error('Unexpected backend: ' + instance.backend);
      decoders.set(path, instance);
    }
    return decoders.get(path);
  }

  async function decode(path, bytes) {
    if (path === 'webgpu' || path === 'wasm') return (await decoder(path)).decode(bytes);
    return createImageBitmap(new Blob([bytes], { type: 'image/' + path }),
      { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
  }

  async function draw(frame, preview = false) {
    const w = frame.width, h = frame.height;
    if (!(w && h) || (!preview && (w !== width || h !== height))) throw Error('Frame dimensions differ');
    const texture = device.createTexture({
      size: [w, h], format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    if (frame instanceof ImageBitmap) {
      device.queue.copyExternalImageToTexture({ source: frame }, { texture }, [w, h]);
    } else {
      const pixels = frame.rgba;
      if (pixels?.byteLength !== w*h*4) throw Error('Expected straight RGBA8 pixels');
      device.queue.writeTexture({ texture }, pixels, { bytesPerRow: w*4 }, [w, h]);
    }
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: context.getCurrentTexture().createView(),
        loadOp: 'clear', storeOp: 'store' }],
      ...(timed ? { timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {}),
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: texture.createView() }] }));
    pass.draw(3);
    pass.end();
    if (timed) {
      enc.resolveQuerySet(querySet, 0, 2, result, 0);
      enc.copyBufferToBuffer(result, 0, readback, 0, 16);
    }
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    const done = performance.now();
    texture.destroy();
    frame.close?.();
    if (errors.length) throw Error(errors.join('\n'));
    return done;
  }

  window.sample = async path => {
    const input = ({ avif, webp })[path] ?? kino;
    gpuCanvas.hidden = path !== 'webgpu';
    canvas.hidden = !gpuCanvas.hidden;
    const start = performance.now();
    if (path === 'webgpu') {
      // Direct canvas path avoids any output readback in the timed GPU trial.
      const frame = await (await decoder(path)).decodeToCanvas(input, gpuCanvas);
      const wall_ms = performance.now() - start;
      if (errors.length) throw Error(errors.join('\n'));
      return { wall_ms, gpu_decode_ms: frame.gpuMs, gpu_render_ms: null };
    }
    const frame = await decode(path, input);
    const done = await draw(frame);
    let gpu_render_ms = null;
    if (timed) {
      await readback.mapAsync(GPUMapMode.READ);
      const [begin, end] = new BigUint64Array(readback.getMappedRange());
      gpu_render_ms = Number(end - begin) / 1e6;
      readback.unmap();
    }
    return { wall_ms: done - start, gpu_render_ms, gpu_decode_ms: frame.gpuMs ?? null };
  };

  function parity(frame) {
    const rgba = frame.rgba;
    if (rgba?.length !== rust.length || errors.length) throw Error('Invalid GPU readback ' + errors.join());
    let max_abs_diff = 0, pixels_over_1 = 0;
    for (let i = 0; i < rust.length; i += 4) {
      let diff = 0;
      for (let ch = 0; ch < 4; ++ch) diff = Math.max(diff, Math.abs(rgba[i+ch]-rust[i+ch]));
      max_abs_diff = Math.max(max_abs_diff, diff);
      if (diff > 1) ++pixels_over_1;
    }
    return { pixels: width*height, pixels_over_1, max_abs_diff, pass: max_abs_diff <= 1 };
  }
  window.parity = async () => parity(await decode('webgpu', kino));

  // Producer uses absolute deadlines. A slow decoder never delays future deadlines.
  window.deliver = async ({ path, mbps, rtt }) => {
    gpuCanvas.hidden = true;
    canvas.hidden = false;
    const bytes = path === 'avif' ? avif : kino;
    const ends = path === 'avif' ? [bytes.length] : [boundaries[0], boundaries[1], bytes.length];
    const start = performance.now();
    const elapsed = () => performance.now() - start;
    const arrivals = [], stages = [];
    let received = 0;
    const stream = new ReadableStream({
      async start(controller) {
        let flight = 14000, limit = flight, flightStart = rtt, deadline = rtt;
        while (received < bytes.length) {
          if (received === limit) {
            flightStart = Math.max(deadline, flightStart + rtt);
            deadline = flightStart;
            flight *= 2;
            limit += flight;
          }
          const end = Math.min(received + 4096, limit, ends[arrivals.length]);
          deadline += (end-received)*8/(1000*mbps);
          while (deadline > elapsed()) await new Promise(r => setTimeout(r, deadline-elapsed()));
          controller.enqueue(bytes.slice(received, end));
          received = end;
          if (end === ends[arrivals.length]) arrivals.push(elapsed());
        }
        controller.close();
      },
    });
    const painted = () => new Promise(resolve => requestAnimationFrame(() => setTimeout(resolve, 0)));
    async function paint(stage, frame) {
      const index = path === 'avif' ? 0 : stage-1;
      if (index !== stages.length || received < ends[index]) throw Error('Out-of-order progressive frame');
      const done = await draw(frame, stage === 1);
      const seen = received;
      await painted();
      stages.push({ stage, required_bytes: ends[index], received_at_render: seen,
        received_at_paint: received,
        arrival_ms: arrivals[index], rendered_ms: done-start, paint_ms: elapsed() });
      if (stage === 3 && path === 'webgpu') stages.at(-1).parity = parity(frame);
    }
    if (path === 'avif') {
      const complete = await new Response(stream).arrayBuffer();
      await paint(3, await decode(path, complete));
    } else {
      await (await decoder('webgpu')).decodeProgressive(stream, frame => paint(frame.stage, frame));
    }
    if (stages.length !== ends.length) throw Error('Missing progressive frame(s)');
    return stages;
  };
  return { architecture: adapter.info?.architecture, features: requiredFeatures };
}

async function openPage() {
  const page = await browser.newPage();
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin !== 'http://localhost') return route.abort();
    const path = url.pathname;
    if (path === '/') return route.fulfill({ contentType: 'text/html', body: '<canvas></canvas>' });
    if (path.startsWith('/input/')) {
      const key = path.slice(7);
      if (Object.hasOwn(inputs, key)) return route.fulfill({ body: inputs[key],
        contentType: key === 'wasm' ? 'application/wasm' : 'application/octet-stream' });
    }
    if (path.startsWith('/sdk/')) {
      const file = path === '/sdk/index.js' ? sdk : resolve(dirname(sdk), path.slice(5));
      if (file.startsWith(dirname(sdk)+sep) && existsSync(file) && /\.(m?js|wgsl)$/.test(file)) {
        const body = readFileSync(file);
        const hash = createHash('sha256').update(body).digest('hex');
        if (metadata.sdk_sha256[path] && metadata.sdk_sha256[path] !== hash)
          throw Error('SDK changed during benchmark');
        metadata.sdk_sha256[path] = hash;
        return route.fulfill({ body, contentType: file.endsWith('.wgsl') ? 'text/plain' : 'text/javascript' });
      }
    }
    return route.fulfill({ status: 404 });
  });
  await page.goto('http://localhost/');
  metadata.adapter = await page.evaluate(setup, { width, height, boundaries, wasm: !!args.wasm });
  return page;
}

function stats(numbers) {
  const v = numbers.filter(Number.isFinite).sort((a, b) => a-b);
  const n = v.length;
  return n ? { n, median: (v[(n-1)>>1]+v[n>>1])/2, p95: v[Math.ceil(.95*n)-1] } : null;
}

function rotate(items, i) {
  const first = i % items.length;
  return items.slice(first).concat(items.slice(0, first));
}

const samples = [], delivery = [];
try {
  for (let i = 0; i < runs.cold; i++) {
    for (const path of rotate(paths, i)) {
      const page = await openPage();
      const result = await page.evaluate(p => window.sample(p), path);
      samples.push({ phase: 'cold', path, round: i, ...result });
      await page.close();
    }
  }
  const page = await openPage();
  for (const path of paths) await page.evaluate(p => window.sample(p), path);
  const parity = await page.evaluate(() => window.parity());
  for (let i = 0; i < runs.warm; ++i) {
    for (const path of rotate(paths, i)) {
      const result = await page.evaluate(p => window.sample(p), path);
      samples.push({ phase: 'warm', path, round: i, ...result });
    }
  }
  // Compile preview-only pipelines once. Otherwise the first link always pays
  // a one-off compilation cost and the remaining links inherit a warm decoder.
  const networkPrimer = await page.evaluate(() =>
    window.deliver({ path: 'webgpu', mbps: Infinity, rtt: 0 }));
  for (let i = 0; i < runs.network; ++i) {
    for (const network of rotate(Object.keys(networks), i)) {
      for (const path of rotate(['webgpu', 'avif'], i)) {
        const stages = await page.evaluate(p => window.deliver(p), { path, ...networks[network] });
        delivery.push({ network, path, round: i, stages });
      }
    }
  }
  const latency = [];
  for (const phase of ['cold', 'warm']) {
    for (const path of paths) {
      const group = samples.filter(s => s.path === path && s.phase === phase);
      const summary = { phase, path };
      for (const key of ['wall_ms', 'gpu_render_ms', 'gpu_decode_ms'])
        summary[key] = stats(group.map(s => s[key]));
      latency.push(summary);
    }
  }
  const progressive = [];
  for (const network of Object.keys(networks)) {
    for (const path of ['webgpu', 'avif']) {
      const group = delivery.filter(s => s.network === network && s.path === path);
      for (const [index, frame] of group[0].stages.entries()) {
        const summary = { network, path, stage: frame.stage, bytes: frame.required_bytes };
        for (const key of ['arrival_ms', 'rendered_ms', 'paint_ms'])
          summary[key] = stats(group.map(s => s.stages[index][key]));
        progressive.push(summary);
      }
    }
  }
  const report = { metadata, parity, stage1_in_first_flight: boundaries[0] <= 14000,
    latency, progressive, samples, delivery, networkPrimer };
  const json = JSON.stringify(report, null, 2) + '\n';
  if (args.out) writeFileSync(args.out, json);
  else process.stdout.write(json);
  const failed = [parity, networkPrimer.at(-1).parity, ...delivery.map(d => d.stages.at(-1).parity)].find(p => p && !p.pass);
  if (failed) {
    console.error(`Parity failed on ${failed.pixels_over_1} pixel(s) (max ${failed.max_abs_diff} LSB)`);
    process.exitCode = 1;
  }
} finally {
  await browser.close();
}
