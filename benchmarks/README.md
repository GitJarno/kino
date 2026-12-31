# KNP3 v1 benchmarks

Run the examples from this directory. Use Python 3.10+ with NumPy and Pillow
10.1+, and Node 22+ with Playwright for Chromium. Use one frame of 8-bit
sRGB PNG per scene. Convert other color spaces before benchmarking. The
Python tools compare code values and do no ICC transformations.

## Tools

Executables resolve from PATH. An uppercase variable such as CJXL, FFMPEG,
SSIMULACRA2 or BUTTERAUGLI_MAIN can select a binary. Use the same environment
throughout an experiment. Node modules resolve locally or through NODE_PATH.

| Purpose | Requirements |
| --- | --- |
| JPEG XL | cjxl and djxl |
| WebP | cwebp and dwebp |
| AVIF | avifenc and avifdec with AOM and quality flags, or FFmpeg with libaom and AVIF support |
| AVIF defaults without avifenc | sharp with AVIF support, plus FFmpeg for decoding and explicit PSNR tuning |
| Perceptual metrics | ssimulacra2, butteraugli_main or butteraugli |
| Video metrics | FFmpeg with libvmaf and optional CAMBI |
| Browser | Playwright Chromium or PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH, with WebGPU and shader-f16 |

## One scene

```sh
python3 test_bench.py
python3 metrics.py scene.png decoded.png
python3 rivals.py scene.png --out-dir results/scene --qualities 20 35 50 65 80 90 \
  --chroma 4:4:4 --jobs 2 --lossless
python3 metrics.py scene.png decoded.png --kino frame.kino >> results/scene/kino.jsonl
python3 report.py results --out-dir tables
python3 visual_sheet.py scene.png --kino frame.kino --decoded decoded.png \
  --rivals results/scene/rivals.json --crop 0 0 128 96 \
  --stage1 coarse.png --stage2 ll.png --output sheet.png
node browser_bench.mjs --kino frame.kino --rust decoded.png \
  --avif matched.avif --webp matched.webp --out browser.json
```

Append one measured row for every .kino rate using its actual stream and
corresponding reference-decoder output. Repeat for each scene in a separate
directory. Use the same unique scene stem or pass --scene to both commands.
The report reads JSONL recursively. Each row has scene, codec, bytes, metrics
and either profile for .kino or variant for anchors. Generated rows include
source hashes. Conflicting source hashes or anchor versions stop aggregation.
U2+, U3+, U3+ Max, Flat and Neural + Flat Alpha remain separate.

### Anchor selection

The AVIF backend can be pinned with --avif avifenc, --avif sharp or
--avif ffmpeg. Auto prefers avifenc, then sharp. Both leave the primary
tune at the encoder default. The PSNR curve uses an explicit AOM setting.
With sharp, that curve uses FFmpeg and may use a different libaom build.
For a matched backend use avifenc, or use FFmpeg for both explicit SSIM and
PSNR tuning. The latter is labeled ssim. Effort maps to speed 10 minus
effort for the CLI encoders. FFmpeg uses CRF round((100 − quality) × 63 / 100).
Compare measured bytes across encoders. Quality parameters are local to
each encoder.

The default AVIF chroma setting is 4:4:4. Select --chroma 4:2:0 for a
separate run. If available, ffprobe checks the encoded layout. Fully opaque
inputs become RGB before encoding. Transparent inputs retain alpha, which
may be quantized under encoder defaults. JPEG XL uses efforts 7 and 9.
WebP uses method 6. The optional lossless point is separate from the lossy curve.

The output directory contains rivals.jsonl, the grouped rivals.json and a
content-addressed cache of bitstreams and PNG decodes. Paths in each row
are relative to that directory. The cache key includes input hash, settings,
versions and recipe. File hashes are checked on reuse and metrics recomputed.
Use a fresh directory per chroma or encoder experiment. The crop sheet uses
the nearest byte count for each selected rival, breaking ties toward the
smaller file. Headers describe full-frame quality. Repeat --crop for more
regions. Omit both stage options for a single comparison, including Flat.
Only quarter-size Stage 1 previews receive bilinear enlargement.

### Measurement conventions

- PSNR uses peak 255, full-range BT.601 and unrounded Y', Cb and Cr.
  Zero error produces JSON null with the metric listed under infinite_psnr.
- Y-SSIM uses valid 11 by 11 Gaussian windows with sigma 1.5, K1 0.01 and
  K2 0.03. Very small inputs use the largest fitting odd window. MS-SSIM
  pools contrast-structure at finer scales and SSIM at the coarsest scale.
  Short pyramids renormalize the available exponents.
- Transparent images are composited onto black and white in 8-bit sRGB.
  Black gives premultiplied RGB. Pool both mean squared errors before PSNR.
  Other metrics use equal-weight means. Both composites are retained.
- SSIMULACRA2 and Butteraugli come from the official CLIs. SSIMULACRA2
  requires at least 8 by 8 pixels. FFmpeg converts to limited-range BT.709
  4:2:0 and runs the default libvmaf model on one frame. A CAMBI failure
  triggers a VMAF-only retry. Unavailable scores are null. --no-video skips
  both. Treat video scores on stills as supplementary.
- bd_rate returns (percent, reason). Each curve needs three distinct
  non-dominated points after dropping unavailable scores. Equal byte sizes
  keep the best quality and quality ties keep the cheapest rate. Butteraugli
  and CAMBI use decreasing scores. Integrate PCHIP of log bytes analytically
  over the positive common quality interval only. Negative means fewer
  .kino bytes. report.md and report.json include scene counts, arithmetic
  means of percentages and geometric means of rate ratios. Undefined
  comparisons are excluded and their reasons appear in JSON.

### Browser protocol

Supply equivalent images at matched rates or quality and record the selection
rule. Use --rust with straight row-major RGBA8 or a PNG from the Rust decoder.
PNG loading uses PYTHON or python3 with Pillow. Supply --wasm decoder.wasm to
include that backend. Playwright intercepts local resource loads in memory.
The runner also checks standard macOS browser locations.

The default run rotates codec order across 5 cold and 30 warm rounds.
Cold uses fresh browser contexts within one browser process, with bytes,
module, device and upload pipeline already loaded. First decoder creation is
timed. Warm uses one primed context. Wall time covers decode to completed
canvas work. WebGPU uses decodeToCanvas directly. Native createImageBitmap
and WASM use a texture upload and draw. GPU timestamps cover SDK compute
or the presentation pass respectively. Compare wall times across paths.
Unobservable GPU intervals are null. Browser timestamps can be quantized.

The runner primes progressive shaders once without pacing and keeps this
trial separate from the network summaries. Each of 3 network rounds uses
a paced ReadableStream with 4096-byte maximum
chunks split at stage boundaries. A 14,000-byte first flight follows one
request RTT. Subsequent windows double at RTT intervals subject to link
serialization. This models an established connection without loss or server
delay. The 3G, 4G, 5G and fiber settings use 1.6, 12, 80 and 300 Mbps and
150, 50, 20 and 10 ms RTT respectively. Native AVIF waits for the full body.
Neural + Flat Alpha includes the alpha payload before final paint.

Arrival, GPU completion and the first post-animation-frame task are logged
separately. Paint is a browser scheduling proxy. The first-flight flag tests
the Stage 1 byte budget. Actual paint includes transfer and rendering delay.
The report retains raw trials, medians and nearest-rank p95. Adjust --cold,
--warm and --network-runs for the desired sample count. Every channel of
every pixel, borders included, is checked on full decode and progressive
Stage 3. A difference above one LSB produces a nonzero exit.
