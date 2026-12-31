# Kino benchmark results

These measurements describe one encoder run on a small image set. Results can change with the encoder revision, hardware and images.
See [Kino](../README.md) for a quick start.

The [archive](../benchmarks/results_summary.json) contains individual scores,
byte counts, timings and source hashes. You can [recalculate the BD-rates](#7-check-the-results)
from these records. The original source PNGs are unavailable here, so an
independent run on identical inputs requires a separate copy of the corpus.

Negative BD-rate means Kino used fewer bytes at the same score. Each metric
can favor a different codec. The default trainer tunes for perceptual quality.

## 1. Test Suite & Evaluation Protocol

### Test corpus

The suite contains 12 original 8-bit sRGB images, including photographs,
synthetic graphics and a gradient. Scores describe the entire image.
Illustrative crops are omitted from this source release.

| Category | Scenes | Dimensions | `.kino` Mode / Profile |
|---|---|---:|---|
| **Held-Out 4.32 MP Photography** (`6` scenes) | `scene_01_foliage`, `scene_02_water`, `scene_03_sunset`, `scene_04_architecture`, `scene_05_food`, `scene_06_night` | `1800×2400` (`4.32 MP`) | Mode 0 (`U3+`, 3 rates: `λ ∈ {0.0008, 0.0018, 0.0040}`) |
| **Web banners** (`2` scenes) | `hero_wide_1440x480`, `hero_square_720x720` | `1440×480`, `720×720` (`0.52–0.69 MP`) | Mode 0 (`U2+`, 3 rates: `λ ∈ {0.0008, 0.0018, 0.0040}`) |
| **Transparent RGBA Cutout** (`1` scene) | `alpha_cutout` (anti-aliased translucent overlay + fine spikes) | `720×720` RGBA (`0.52 MP`) | Mode 2 (`U2+` + 40-level smoothed Flat Alpha, 3 rates) |
| **Smooth Gradient** (`1` scene) | `gradient_band` (subtle dark-to-mid gradient) | `720×720` (`0.52 MP`) | Mode 0 (`U2+` + 0-byte triangular R2 dither, 2 rates) |
| **UI & Vector Graphics** (`2` scenes) | `ui_card` (dark dashboard UI + typography), `vector_card` (flat geometric illustration) | `960×540` (`ui_card`), `720×720` (`vector_card`) | Mode 1 (`Flat Palette`, `<= 256` colors) |

### Anchor Codecs & Tool Versions

- **AVIF (default perceptual, 4:4:4):** `sharp 0.35.5` (`libaom 3.15.1`, `libheif 1.23.5`, `libvips 8.18.7`, decoded via `FFmpeg 7.1.1`), efforts `e=6` and `e=9`, `chromaSubsampling: "4:4:4"`, opaque alpha stripped before encoding.
- **AVIF (`tune=psnr`, 4:4:4):** `FFmpeg 7.1.1` (`libaom-av1 3.12.1`), explicit `tune=psnr`, `4:4:4`, efforts `e=6` (`cpu-used=4`) and `e=9` (`cpu-used=1`).
- **JPEG XL:** `cjxl` / `djxl 0.11.1`, efforts `e=7` and `e=9`.
- **WebP:** `cwebp` / `dwebp 1.6.0`, method `m=6` (lossy sweep + separate lossless point for graphics).
- **Perceptual & Distortion Metrics:** Official `ssimulacra2` and `butteraugli_main` (3-norm and max-norm) from JPEG XL `0.11.1`; `libvmaf 3.0.0` (VMAF + CAMBI banding index via FFmpeg); full-range BT.601 RGB/Y/Cb/Cr PSNR, Y-SSIM, and MS-SSIM.
- **Transparent RGBA Scoring:** Both `.kino` and every rival decode are composited onto solid black (`#000000`) and solid white (`#FFFFFF`) in 8-bit sRGB; MSE is pooled across both composites for PSNR, and all perceptual metrics use equal-weight means across both backgrounds.
- **BD-Rate Integration:** Analytic PCHIP integration of `log(bytes)` strictly over the **positive common quality overlap** (`0` extrapolation). Each curve requires at least 3 distinct non-dominated points. Multi-scene aggregates report the **geometric mean of rate ratios** (matching [`benchmarks/report.py`](../benchmarks/report.py)).
- **Cross-Decoder Conformance Verification:** Every `.kino` file passed `kino verify` (`0` symbol differences across 1-thread vs 14-thread CPU decode, `clean_termination: true`, `arm_peak_sum < 2^24`, `0` CPU pixel differences; full per-file reports archived in `results_summary.json`). All 6 browser-benchmarked streams additionally passed [`SPEC.md` §9](../SPEC.md#9-conformance--reference-profiles) WebGPU-to-Rust pixel conformance in live Chrome (`0 / 14,688,000` pixels differing by `> 1 LSB`, `max_abs_diff = 1`).

---

## 2. Held-Out 4.32 MP Photography (`1800×2400`, `U3+`, `n = 6`)

The H100 took 97–134 seconds to encode each photograph.

### Geometric Mean BD-Rate Across All 6 Held-Out Scenes

*(All columns use `6/6` scenes unless noted: `Butteraugli-3` uses `5/6`, `Butteraugli-max` uses `4/6`, and `JPEG XL` `RGB PSNR` uses `5/6`.)*

| Anchor Codec | `SSIMULACRA2` ↓ | `Butteraugli-3` ↓ *(5/6)* | `Butteraugli-max` ↓ *(4/6)* | `RGB PSNR` ↓ | `Y PSNR` ↓ | `MS-SSIM` ↓ | `Y-SSIM` ↓ | `VMAF` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`AVIF e=6` (default, 4:4:4)** | **−20.20%** | **−5.68%** | **−1.60%** | **−10.33%** | **−8.14%** | **−9.46%** | **−3.69%** | **−2.91%** |
| **`AVIF e=9` (default, 4:4:4)** | **−18.99%** | **−2.84%** | +7.05% | **−8.54%** | **−6.53%** | **−8.40%** | **−2.41%** | **−7.84%** |
| **`AVIF e=6` (`tune=psnr`, 4:4:4)** | **−33.94%** | **−13.26%** | **−5.64%** | +4.54% | +4.04% | **−27.88%** | **−13.59%** | **−3.37%** |
| **`AVIF e=9` (`tune=psnr`, 4:4:4)** | **−31.09%** | **−8.97%** | +5.83% | +8.51% | +8.16% | **−24.92%** | **−10.39%** | +0.96% |
| **`JPEG XL e=7`** | **−33.06%** | **−18.46%** | **−6.27%** | **−35.24%** *(5/6)* | **−28.67%** | **−28.12%** | **−26.78%** | **−21.87%** |
| **`JPEG XL e=9`** | **−31.66%** | **−16.96%** | **−2.36%** | **−34.06%** *(5/6)* | **−27.78%** | **−27.45%** | **−25.95%** | **−22.77%** |
| **`WebP m=6`** | **−48.53%** | **−35.29%** | **−28.31%** | **−38.22%** | **−32.48%** | **−41.23%** | **−36.67%** | **−32.64%** |

### Per-Scene Breakdown vs. `AVIF e=9` (default, 4:4:4)

| Scene | `.kino` Size Range (`bpp`) | `SSIMULACRA2` ↓ | `Butteraugli-3` ↓ | `RGB PSNR` ↓ | `MS-SSIM` ↓ | `Y-SSIM` ↓ | `VMAF` ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| `scene_01_foliage` | `256–490 KB` (`0.47–0.91`) | **−30.90%** | **−21.32%** | **−36.40%** | **−23.86%** | **−24.18%** | **−26.20%** |
| `scene_02_water` | `111–390 KB` (`0.21–0.72`) | **−28.82%** | **−15.97%** | **−13.30%** | **−14.40%** | **−2.77%** | **−21.40%** |
| `scene_03_sunset` | `218–516 KB` (`0.40–0.95`) | **−2.86%** | — *(2 usable pts)* | +7.08% | +0.52% | +9.87% | +3.20% |
| `scene_04_architecture` | `162–381 KB` (`0.30–0.70`) | **−16.60%** | +14.94% | **−1.89%** | +4.43% | +6.73% | +9.32% |
| `scene_05_food` | `241–562 KB` (`0.45–1.04`) | **−19.62%** | +9.48% | **−8.30%** | **−8.74%** | **−2.69%** | **−4.72%** |
| `scene_06_night` | `89–202 KB` (`0.16–0.37`) | **−11.75%** | +4.08% | +10.15% | **−5.38%** | +2.68% | **−1.74%** |
| **Geometric Mean** | | **−18.99%** | **−2.84%** *(5/6)* | **−8.54%** | **−8.40%** | **−2.41%** | **−7.84%** |

*(Notes: On `scene_03_sunset`, one `.kino` point was Pareto-dominated on `Butteraugli-3` and `Butteraugli-max`, leaving only two usable non-dominated points—below the strict 3-point minimum for PCHIP BD-rate integration. On `scene_05_food`, where `CAMBI` had valid 3-point overlap, `.kino` achieved **−67.81%** `CAMBI` BD-rate vs `AVIF e=9`. Exact exclusion reasons for every dashed cell are stored in `benchmarks/results_summary.json`.)*

---

## 3. Web banners (`0.52–0.69 MP`, `U2+`, `n = 2`)

| Anchor Codec | `SSIMULACRA2` ↓ | `Butteraugli-3` ↓ | `Butteraugli-max` ↓ | `RGB PSNR` ↓ | `MS-SSIM` ↓ | `Y-SSIM` ↓ | `VMAF` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`AVIF e=6` (default, 4:4:4)** | **−5.62%** | +5.55% | +11.19% | +2.15% | +8.81% | +2.50% | +23.01% |
| **`AVIF e=9` (default, 4:4:4)** | **−4.00%** | +9.44% | +24.48% | +4.75% | +11.57% | +5.85% | +21.22% |
| **`AVIF e=9` (`tune=psnr`, 4:4:4)** | **−11.07%** | +3.85% | +11.38% | +24.72% | **−3.38%** | +5.88% | +21.94% |
| **`JPEG XL e=9`** | **−36.08%** | **−21.81%** | **−8.63%** | **−36.37%** | **−24.82%** | **−28.31%** | **−22.34%** |
| **`WebP m=6`** | **−34.91%** | **−16.62%** | **−14.48%** | **−20.61%** | **−22.30%** | **−19.77%** | **−1.86%** |

Both banners are crops of the same photograph. Against default AVIF at
effort 9, SSIMULACRA2 BD-rate was **−4.52%** for the square crop
(28.8–61.1 KB) and **−3.47%** for the wide crop (35.0–73.4 KB).
Model weights accounted for 2,519–2,852 bytes per file, or 3.9–8.7%
of the encoded size.

---

## 4. Transparent RGBA Cutout (`alpha_cutout`, `720×720`, Mode 2)

`.kino` Mode 2 files: `12,153 B` (`S2 75.8`, `PSNR 43.22 dB`), `13,507 B` (`S2 82.4`, `PSNR 45.80 dB`), `14,753 B` (`S2 85.3`, `PSNR 47.33 dB`).

| Anchor Codec | `SSIMULACRA2` ↓ | `Butteraugli-3` ↓ | `Butteraugli-max` ↓ | `RGB PSNR` ↓ | `MS-SSIM` ↓ | `Y-SSIM` ↓ | `VMAF` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`AVIF e=6` (default, 4:4:4)** | **−18.17%** | **−11.76%** | **−17.44%** | **−22.05%** | **−9.30%** | **−0.79%** | **−23.25%** |
| **`AVIF e=9` (default, 4:4:4)** | **−16.51%** | **−9.01%** | **−13.01%** | **−19.64%** | **−6.80%** | +2.84% | **−23.18%** |
| **`AVIF e=9` (`tune=psnr`, 4:4:4)** | **−73.77%** | **−73.28%** | **−73.23%** | **−73.28%** | **−73.81%** | **−72.80%** | **−74.23%** |
| **`JPEG XL e=9`** | **−65.46%** | **−62.73%** | **−63.61%** | **−70.39%** | **−62.90%** | **−59.88%** | **−66.89%** |
| **`WebP m=6`** | **−59.45%** | **−57.46%** | **−60.55%** | **−66.86%** | **−56.32%** | **−53.76%** | **−61.64%** |

---

## 5. Mode 1 Flat Graphics & Smooth Gradients

### Mode 1 Flat Palette (`ui_card` `960×540`, `vector_card` `720×720`)

| Scene | Codec | Bytes ↓ | `SSIMULACRA2` ↑ | `Butteraugli-max` ↓ | `RGB PSNR` ↑ | `VMAF` ↑ | `CAMBI` ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| `ui_card` | **`.kino` Mode 1 Flat** | **`15,770 B`** | **94.95** | **0.85** | **57.30 dB** | **97.30** | **0.031** |
| `ui_card` | `AVIF e=9` (matched size) | `15,147 B` | 73.98 | 4.89 | 39.74 dB | 92.36 | 3.189 |
| `ui_card` | `AVIF e=9` (highest quality) | `30,249 B` | 92.15 | 0.81 | 50.57 dB | 96.53 | 0.382 |
| `ui_card` | `WebP m=6 lossless` | `28,228 B` | 100.00 | 0.00 | ∞ | 97.43 | 0.032 |
| `ui_card` | `JPEG XL e=9` (highest quality) | `68,488 B` | 90.14 | 1.45 | 45.02 dB | 96.87 | 2.468 |
| `vector_card` | **`.kino` Mode 1 Flat** | **`7,940 B`** | **94.27** | **0.91** | **58.61 dB** | **97.39** | 2.888 |
| `vector_card` | `AVIF e=9` (highest quality) | `39,144 B` | 91.83 | 1.66 | 47.24 dB | 97.65 | 1.536 |
| `vector_card` | `WebP m=6 lossless` | `21,006 B` | 100.00 | 0.00 | ∞ | 97.43 | 2.874 |
| `vector_card` | `JPEG XL e=9` (highest quality) | `73,481 B` | 89.40 | 1.38 | 34.47 dB | 94.92 | 1.430 |

### Smooth Gradient (`gradient_band`, `720×720`)

| Codec | Bytes ↓ | `SSIMULACRA2` ↑ | `Butteraugli-3` ↓ | `Butteraugli-max` ↓ | `RGB PSNR` ↑ | `CAMBI` ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **`.kino` `U2+` + R2 dither (`λ = 0.0040`)** | **`2,683 B`** | **89.83** | **0.743** | 1.74 | **50.43 dB** | **0.0065** |
| **`.kino` `U2+` + R2 dither (`λ = 0.0016`)** | **`2,859 B`** | **90.98** | **0.617** | 1.65 | **51.41 dB** | **0.0154** |
| `AVIF e=9` (matched size) | `2,585 B` | 86.39 | 0.809 | 1.85 | 50.39 dB | 0.1462 |
| `AVIF e=9` (highest quality) | `5,513 B` | 88.47 | 0.668 | 1.45 | 51.35 dB | 0.1496 |
| `JPEG XL e=9` (matched size) | `2,866 B` | 87.72 | 0.880 | 2.08 | 49.31 dB | 0.0072 |
| `JPEG XL e=9` (matched `S2`) | `4,171 B` | 90.83 | 0.561 | 1.29 | 52.55 dB | 0.0121 |
| `WebP m=6` (matched size) | `2,808 B` | 74.33 | 1.468 | 3.40 | 45.03 dB | 0.1839 |

---

## 6. Browser decoding and simulated delivery

The browser ran on one Apple Silicon machine with Chrome 159 and WebGPU
(Metal 3, `shader-f16`). Network profiles simulate an established connection
by pacing bytes in memory. Paint time is a browser scheduling estimate.
The experiment excludes initial SDK download and mobile hardware.

Measured via [`benchmarks/browser_bench.mjs`](../benchmarks/browser_bench.mjs) with 3 cold fresh-context rounds, 20 interleaved warm rounds, and 2 paced `ReadableStream` rounds per network profile (`3G`, `4G`, `5G`, `Fiber`). Every `.kino` WebGPU output passed [`SPEC.md` §9](../SPEC.md#9-conformance--reference-profiles) pixel conformance (`0` pixels over `1 LSB`, `max_abs_diff = 1` vs Rust `kino decode`).

### Warm & Cold Decode Latency (Median ms; GPU Compute Median in Parentheses)

| Scene | Resolution | `.kino` WebGPU Warm Wall (GPU) | `.kino` WebGPU Cold Wall | `.kino` WASM 1T Warm | Native `AVIF` Warm | Native `WebP` Warm |
|---|---|---:|---:|---:|---:|---:|
| `scene_02_water` | `1800×2400` | **`17.20 ms`** (`12.19 ms`) | `74.90 ms` | — | `19.30 ms` | `24.50 ms` |
| `scene_06_night` | `1800×2400` | **`18.25 ms`** (`13.11 ms`) | `76.60 ms` | — | `21.45 ms` | `19.30 ms` |
| `scene_01_foliage` | `1800×2400` | **`20.15 ms`** (`14.16 ms`) | `85.80 ms` | — | `37.25 ms` | `35.75 ms` |
| `hero_wide_1440x480` | `1440×480` | `21.10 ms` (`17.66 ms`) | `66.70 ms` | `331.55 ms` | `7.80 ms` | `6.20 ms` |
| `hero_square_720x720` | `720×720` | `21.85 ms` (`18.58 ms`) | `66.30 ms` | `246.20 ms` | `6.55 ms` | `5.00 ms` |
| `alpha_cutout` *(Mode 2)* | `720×720` | `225.00 ms` (`28.61 ms` GPU) | `289.60 ms` | `459.70 ms` | `5.95 ms` | `4.10 ms` |

*(For reference, native multi-threaded Rust `kino verify` on 14 CPU threads decoded the 4.32 MP `U3+` files in `102–290 ms`, the `0.52–0.69 MP` `U2+` files in `57–111 ms`, and Mode 1 Flat files in `51–64 ms`; full per-file 1-thread and 14-thread timings are recorded in `benchmarks/results_summary.json`.)*

### Simulated delivery times in milliseconds

Compare Stage 1 for the first preview and Stage 3 for the complete image.
On simulated 3G, Kino finished earlier for both web banners and later for
all three large photographs. The AVIF path waited for the entire file.
The two delivery trials per profile give a rough estimate of timing.

| Scene (`.kino` vs nearest tested `AVIF` size) | Simulated network | `.kino` Stage 1 (Bytes) | `.kino` Stage 2 (Bytes) | `.kino` Stage 3 (Full) | Native `AVIF` (Full) |
|---|---|---:|---:|---:|---:|
| `hero_square_720x720` (`41.9 KB` vs `49.4 KB`) | `3G` | **`238 ms`** (`12.0 KB`) | `397 ms` (`28.1 KB`) | **`454 ms`** | `496 ms` |
| `hero_square_720x720` (`41.9 KB` vs `49.4 KB`) | `4G` | **`83 ms`** (`12.0 KB`) | `133 ms` (`28.1 KB`) | **`150 ms`** | `180 ms` |
| `hero_wide_1440x480` (`50.3 KB` vs `59.9 KB`) | `3G` | **`329 ms`** (`14.6 KB`) | `430 ms` (`34.5 KB`) | **`513 ms`** | `559 ms` |
| `scene_01_foliage` (`349.8 KB` vs `324.8 KB`) | `3G` | **`690 ms`** (`82.9 KB`) | `1,799 ms` (`303.4 KB`) | `2,015 ms` | `1,912 ms` |
| `scene_01_foliage` (`349.8 KB` vs `324.8 KB`) | `4G` | **`211 ms`** (`82.9 KB`) | `377 ms` (`303.4 KB`) | `394 ms` | `394 ms` |
| `scene_02_water` (`214.4 KB` vs `129.9 KB`*) | `3G` | **`610 ms`** (`67.8 KB`) | `1,352 ms` (`214.4 KB`) | `1,369 ms` | `921 ms` |
| `scene_06_night` (`135.2 KB` vs `103.7 KB`*) | `3G` | **`519 ms`** (`50.2 KB`) | `936 ms` (`132.2 KB`) | `960 ms` | `792 ms` |

*\*Note on rival selection: our benchmark driver selected the nearest-byte discrete `AVIF e=9` sweep point from `rivals.json` and passed it explicitly to `browser_bench.mjs` via `--avif`. On `scene_02_water` and `scene_06_night`, that discrete point happened to be smaller and lower quality (`S2 48.0` vs `.kino`'s `67.3` on `scene_02_water`).*

### SDK & Runtime Footprint (Measured with Node `24.22.1`)

| Component | Raw Bytes | Gzip-9 Bytes | Brotli-11 Bytes |
|---|---:|---:|---:|
| WebGPU WGSL shaders (2 files: `wgsl-entropy.js` + `wgsl-synth.js`) | `28,863 B` | `10,068 B` | **`8,889 B`** (stripped) / `9,101 B` |
| Neural WebGPU core (5 files: excluding `flat.js` and `index.js`) | `68,592 B` | `21,989 B` | **`19,016 B`** (stripped) / `19,668 B` |
| Complete Web SDK (all 7 zero-dependency ESM modules, concatenated) | `77,777 B` | `24,680 B` | **`21,101 B`** (stripped) / `21,953 B` |
| Complete Web SDK (all 7 ESM modules compressed separately) | `77,777 B` | — | **`24,313 B`** |
| Prebuilt WASM fallback (`crates/kino-wasm/pkg/kino_wasm.wasm`, non-WebGPU only) | `71,109 B` | — | **`29,177 B`** |

---

## 7. Check the results

From the repository root, use Python 3.10+ with NumPy and Pillow installed.

```sh
python3 benchmarks/check_results.py
```

This checks the per-scene BD-rates and aggregate means against the archived
byte counts and scores. It prints the SSIMULACRA2 summary. It does not
re-encode images, measure their quality again or validate the browser timings.

For a new experiment, follow the [benchmark guide](../benchmarks/README.md).
Its integration test generates a synthetic scene. To match the number of
browser trials here, pass `--cold 3 --warm 20 --network-runs 2` to
`browser_bench.mjs`.
