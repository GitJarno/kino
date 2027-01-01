<p align="center">
  <img src="docs/assets/kino-banner.svg" alt=".kino — A 5 KB neural model inside every photo" width="100%">
</p>

<p align="center">
  <a href="#results-across-49-public-photographs">Results</a> ·
  <a href="#first-visit-speed--trade-offs">Speed &amp; Trade-Offs</a> ·
  <a href="#how-knl4-works">Architecture</a> ·
  <a href="#verify-everything-offline">Verify Offline</a> ·
  <a href="#try-it-locally">Try It</a> ·
  <a href="#profiles">Profiles</a> ·
  <a href="#honest-limits">Honest Limits</a>
</p>

**Kino** (`.kino`) is an experimental web image format built around a simple question: *what happens if every photograph carries its own tiny, per-image integer neural probability model inside the file?*

Its lossless **KNL4** profile packs a **4,972-byte** quantized neural model directly into the header. Four workers decode horizontal bands in parallel with **no GPU, no external weights, and zero pixel error** (`MSE = 0, PSNR = ∞`). The current JavaScript and WebAssembly SIMD decoder with pixel caching is **8,087 bytes** after Brotli compression. The archived Kodak study below used the earlier 7,969-byte decoder. Alongside lossless delivery, Kino includes **KNP3**, an experimental progressive lossy neural + flat-palette profile with a Rust reference CLI and WebGPU decoder.

**First live deployment:** [kinoon.fi](https://kinoon.fi) is the first known website serving `.kino` images in production (heroes, posters, and transparent wordmarks over WebGPU, with automatic native fallback).

<p align="center">
  <img src="docs/assets/visual-comparison.webp" alt="Identical bit-exact pixels across PNG, AVIF, WebP, JPEG XL, and .kino on three CC0 photographs" width="100%">
</p>

---

## Results across 49 public photographs

<p align="center">
  <img src="docs/assets/kodak-gb82-size.svg" alt="Bit-exact lossless compression across Kodak 24 and GB82 25 CC0 public photographs" width="100%">
</p>

Across two independent, 100% public lossless photo corpora — the classic **Kodak 24** (`768×512` / `512×768`) and the external **GB82 25 CC0** generalization set (`576×576`, zero tuning) — Kino produced smaller bit-exact files than **PNG, best-of-11 lossless AVIF, lossless WebP, and lossless JPEG XL on all 49 of 49 photographs**.

<!-- review:start -->
### Kodak 24 — file size, cold TLS traffic, and 12 Mbit/s render speed

On first visits to all **24 original Kodak photographs**, Kino KNL4 used **20.52% fewer image bytes** and **18.55% fewer encrypted TLS bytes** (including the TLS handshake, HTTP/2 framing, HTML, and the 7,969-byte decoder) than the smallest of 11 lossless AVIF encodes per photo — winning **24/24** photos against AVIF, WebP, and JPEG XL.

| Delivery (Kodak 24) | Image B | Cold TLS B | TLS saving | Cold p50 ms | Cold p75 ms | Cold p90 ms | Repeat p75 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Kino KNL4** | **9,453,292** | **9,823,459** | — | **404** | **436** | **472** | 88 |
| JPEG XL (best e9/e10) | 10,140,962 | 10,304,438 | −4.67% | 424 | 456 | 488 | 88 |
| WebP lossless | 11,203,870 | 11,369,050 | −13.59% | 436 | 472 | 504 | **84** |
| Smallest AVIF (of 11) | 11,894,025 | 12,060,844 | −18.55% | 484 | 516 | 552 | 104 |
| Tiled AVIF (2×2) | 11,956,901 | 12,123,796 | −18.97% | 468 | 500 | 540 | 88 |
| Original PNG | 15,394,305 | — | −38.59% file | — | — | — | — |

- **Transfer gate:** **PASS** against AVIF and WebP (24/24 smaller pages; −18.79% response bodies vs AVIF, −13.79% vs WebP, −4.75% vs JPEG XL e9/e10).
- **12 Mbit/s cold speed gate:** **PASS** against Smallest AVIF (−80 ms p75, upper ratio 0.887) and Tiled AVIF (−64 ms p75, upper ratio 0.897). Kino rendered earlier on **48/48** matched first visits against WebP (−36 ms) and JPEG XL (−20 ms), while missing the strict 28-test Bonferroni `< 0.95` upper bound (`0.963` vs WebP, `0.982` vs JPEG XL).
- **Repeat visits:** Immediate returns used 21,533 TLS bytes for Kino vs 7,500 bytes for AVIF/WebP; WebP led repeat p75 at 12 Mbit/s (84 ms vs 88 ms) and 80 Mbit/s (52 ms vs 68 ms).

### GB82 25 CC0 — external generalization & Firefox 156 pixel-exactness

Without per-dataset tuning on 25 CC0 public-domain photographs (`576×576`), Kino KNL3 saved **36.01% vs PNG**, **24.57% vs lossless AVIF**, **18.63% vs lossless WebP**, and **9.37% vs JPEG XL effort 9** (25/25 wins). Because decode uses pure integer arithmetic, Kino matched reference PNG pixels **25/25** in both Chromium 156 and Firefox 156 — whereas best-of-grid AVIF matched **4/25** in Firefox (**0/20** on reversible YCgCo-Re, **4/5** on conventional 8-bit RGB) and JPEG XL was unsupported (**0/25**).
<!-- review:end -->

For complete per-photo bills, confidence intervals, and full protocols, see [Kodak 24 Results](benchmarks/web/evidence/KODAK.md), [TLS Wire Study](benchmarks/web/wire/README.md), and [GB82 Generalization](benchmarks/web/evidence/GB82.md).

---

## First-visit speed & trade-offs

<p align="center">
  <img src="docs/assets/kodak-render-speed.svg" alt="First-visit render speed and honest cold vs repeat trade-offs on Kodak 24" width="100%">
</p>

On constrained (`1.6 Mbit/s`) and everyday (`12 Mbit/s`) cold connections, saving 18–20% over the wire easily pays back the 7.9 KB decoder download and 4-worker WASM decode time. On fast (`80 Mbit/s`) links and cached repeat visits, native **WebP** wins because browser-native C++ decoding has lower startup overhead than JavaScript + WebAssembly.

---

## How KNL4 works

<p align="center">
  <img src="docs/assets/knl4-architecture.svg" alt="Kino KNL4 architecture: 4,972-byte per-photo integer MLP and 4 parallel WASM SIMD bands" width="100%">
</p>

1. **Per-photo integer model (`4,972 B`):** At encode time, a tiny 2-hidden-layer (`16 × 16`) neural network is fitted to the specific photograph in reversible color space (`G`, `R − G`, `B − G`), using local causal neighbors, previous-plane errors, and 2D phase features. Weights are quantized to `i8`/`i16`/`i32` and embedded inside the file header.
2. **Exact residual coding (rANS):** For each pixel, the integer network predicts the residual's center and spread, selecting one of up to 96 compact frequency tables. Every residual is stored losslessly — difficult pixels cost more bits rather than losing fidelity.
3. **4-band parallel WASM SIMD decode (`7.9 KiB` Brotli):** KNL4 splits rows into four independent bands with phase-aligned cuts and interleaves their streams so four Web Workers decode concurrently with deterministic integer math and Adler-32 verification before publishing pixels.

See [KNL4 Specification](docs/KNL4.md) and [KNL3 Integer Inference Spec](docs/KNL3.md) for the exact equations and wire format.

---

## Experimental lossy profile (KNP3)

When lossy delivery is acceptable, Kino also includes **KNP3**: a hierarchical subband neural synthesis format with 3-stage progressive streaming, Mode 1 lossless flat-palette coding (for UI/diagrams), Mode 2 neural RGB + palette alpha, and zero-byte R2 anti-banding dither.

On 6 held-out 4.32 MP photographs (`1800×2400`, `U3+`, full details in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

| Anchor codec | SSIMULACRA2 BD-rate ↓ | RGB PSNR BD-rate ↓ | VMAF BD-rate ↓ | Warm WebGPU decode |
| --- | ---: | ---: | ---: | --- |
| `AVIF e=9` (default, 4:4:4) | **−18.99%** | **−8.54%** | **−7.84%** | `17–20 ms` (Metal 3) |
| `JPEG XL e=9` | **−31.66%** | **−34.06%** *(5/6)* | **−22.77%** | `17–20 ms` (Metal 3) |
| `WebP m=6` | **−48.53%** | **−38.22%** | **−32.64%** | `17–20 ms` (Metal 3) |

---

## Verify everything offline

No npm install, browser, GPU, or network access is needed. From a checkout with **Node 24** and **Python 3.12**:

```sh
# 1. Verify every README headline table & number directly from pinned archives
node benchmarks/web/review.mjs

# 2. Run independent Python standard-library replays of all 1,440 timed visits & 336 TLS bills
python3 -B -I -S benchmarks/web/scorecard/check_kodak.py
python3 -B -I -S benchmarks/web/scorecard/check_wire.py

# 3. Verify all 25 GB82 CC0 photos, Firefox 156 exactness, and 24 JXL effort-10 hashes
node benchmarks/web/scorecard/gb82.mjs
node benchmarks/web/scorecard/repeat-jxl.mjs check benchmarks/web/evidence/jxl-ten.json

# 4. Run Rust codec tests, WASM smoke tests, and Web SDK unit tests
cargo test --workspace --locked
npm --prefix web run test:unit
node crates/kino-wasm/tests/smoke.mjs
```

Want to re-encode from actual public PNGs on your own hardware? To reproduce the archived decoder hash, run the single-photo comparison from [the study-compatible revision](https://github.com/GitJarno/kino/tree/3574981eedf6f62107f321f37a7cd08f9edab78c).

```sh
node benchmarks/web/open/one.mjs kodim01 "$HOME/kino-one" --fetch
```

See [benchmarks/web/open/README.md](benchmarks/web/open/README.md) for the locked toolchain and full 24-photo replication instructions.

---

## Try it locally

### Interactive browser demo (KNL4, KNL3, KNL1 & KNP3)

Serve the repository over localhost and open [`web/example.html`](web/example.html) — no build step required:

```sh
python3 -m http.server 8000 --bind 127.0.0.1
# Open http://127.0.0.1:8000/web/example.html
```

The demo decodes the bundled `KNL4`, `KNL3`, and `KNP3` test vectors directly in your browser, reports decode time and pixel SHA-256, and lets you drop in any local `.kino` file.

### Encode your own lossless photo

Install the [encoder dependencies](benchmarks/web/open/README.md#tools-for-fresh-measurements), then start from an opaque 8-bit sRGB image:

```sh
node web/scripts/prepare-photo.mjs photo.png result "Mountain lake at dawn"
# Faster build (~12s vs ~29s, +1.2% size on Kodak):
node web/scripts/prepare-photo.mjs photo.png result-quick "Mountain lake at dawn" --quick
```

The builder fits the model, encodes KNL4, verifies every single RGBA pixel, compares total page bytes (including HTML and decoder) against native fallbacks, and automatically keeps native delivery on ties or losses. See [docs/WEB_ASSETS.md](docs/WEB_ASSETS.md) for deployment headers, CSP, and the offline split-slider pixel comparison viewer (`compare-photo.mjs`).

---

## Profiles

Read the first four ASCII bytes of any `.kino` file to identify its profile:

| Magic | Purpose | Decoder | Spec & Guide |
| --- | --- | --- | --- |
| `KNL4` | Lossless opaque photos (4 parallel bands) | 7.9 KiB Brotli JS + WASM SIMD | [docs/KNL4.md](docs/KNL4.md) · [web/](web/) |
| `KNL3` | Lossless photos & RGBA with per-image integer MLP | Single-worker WASM SIMD | [docs/KNL3.md](docs/KNL3.md) |
| `KNL1` | Fast lossless local prediction (no training) | Pure streaming JavaScript | [docs/KNL1.md](docs/KNL1.md) |
| `KNA1` | Existing VP8 WebP color + lossless alpha mask | JS mask + native WebP | [docs/KNA1.md](docs/KNA1.md) |
| `KNP3` | Progressive lossy neural, flat palette & alpha | Rust CLI, WebGPU & WASM | [SPEC.md](SPEC.md) · [docs/ENCODING.md](docs/ENCODING.md) |

---

## Honest limits

We keep negative and mixed findings front and center so you know where Kino helps and where it doesn't:

- **Offline encode cost:** Fitting a per-photo model takes ~28.7 s median (16,000 steps) or ~12.3 s with `--quick` (4,000 steps, +1.2% file size on Kodak) on an Apple M4 Pro CPU — suited to build-time / static hero assets, not real-time uploads.
- **Fast links & cached repeats:** Native lossless WebP renders faster at 80 Mbit/s cold (`124 ms` vs `136 ms`) and on cached repeats (`52–84 ms` vs `68–88 ms`) because it avoids JS/WASM startup and extra return HTML.
- **Worker memory:** KNL4 reserves `7 MiB` of WebAssembly linear memory across four workers (plus buffers and decoded RGBA). Use it for one primary hero image at a time, not thumbnail grids.
- **Lossless vs. lossy:** If lossy compression is acceptable for your page, a tuned lossy AVIF or WebP will be an order of magnitude smaller than *any* lossless format (including KNL4).
- **Single-host lab study:** Browser timing measurements come from controlled local HTTP/2 replays on one Apple M4 Pro running Chromium headless shell 156 (with cross-engine pixel verification in Firefox 156). Mobile hardware, Safari, and live WAN field latency remain future work.

---

## Contributing & License

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

Kino is licensed under the [Apache License 2.0](LICENSE). When redistributing the bundled KNP3 WebAssembly binary, include [crates/kino-wasm/pkg/THIRD_PARTY_NOTICES.txt](crates/kino-wasm/pkg/THIRD_PARTY_NOTICES.txt). The trainer's differentiable SSIMULACRA2 loss adapts components from JPEG XL under [BSD 3-Clause](LICENSES/libjxl-BSD-3-Clause.txt); see [NOTICE](NOTICE).
