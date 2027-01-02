# Kino browser SDK

Kino is an experimental web image format. A browser needs a matching
decoder. Import the profile you encode and keep a native fallback with
the same intrinsic dimensions. The file extension alone does not
identify a decoder.

| Signature | Package export | Typical use |
|---|---|---|
| KNP3 | `kino-web-sdk` | Neural or flat image, optionally progressive |
| KNL1 | `kino-web-sdk/lossless` | Exact RGBA in JavaScript |
| KNL3 | `kino-web-sdk/learned` | Exact pixels using WebAssembly SIMD |
| KNL4 | `kino-web-sdk/parallel` | One exact opaque RGB hero in four bands |
| KNA1 | `kino-web-sdk/alpha` | Rebuild a WebP from its original VP8 frame and lossless mask |

This package contains ES modules. The CLI tools, study and optional
KNP3 WebAssembly fallback live in the
[codec repository](https://github.com/GitJarno/kino).
Inspect the source version that shipped with your assets. An npm
archive size is different from the cost of a single bundled decoder.

## Verify a complete image

This KNL4 example also works from Node. The optional expected dimensions
come from trusted page metadata. Use the same dimensions for the canvas
backing store before rendering.

```js
import { decodeParallel } from "kino-web-sdk/parallel";

export function readHero(bytes, width, height) {
  const { rgba } = decodeParallel(bytes, { width, height });
  return rgba; // Uint8ClampedArray, row-major RGBA8
}
```

For KNL1 and KNL3 use `decodeLossless` from the corresponding package
export. Use `toWebP` from `kino-web-sdk/alpha` for KNA1.

## Display a single KNL4 hero

Bundle the following entry as one ES module and serve the same
content-addressed URL to the window and workers. Include the target
canvas with a role, accessible label and intrinsic width and height in
the document. Provide a native image for disabled scripting as well.
For a complete generated page with preloads, fallback handling and a
watchdog, use the repository's `web/scripts/pack-web.mjs`.

```js
import { displayParallelNative, serveParallel } from "kino-web-sdk/display-parallel";

if (typeof document === "undefined") {
  serveParallel();
} else {
  const target = document.querySelector("#hero");
  const result = await displayParallelNative(target, "/hero.kino", "/hero.webp", {
    workerURL: import.meta.url,
    priority: "high",
  });
  // When removing a published image in a single-page app, call result.release?.().
}
```

The native display path uses browser resampling and replaces the canvas
with an image. Use `displayParallel` to paint a canvas directly. Pass
`signal` to cancel obsolete requests and handle rejection in the caller.
Cancellation and changes to the canvas dimensions suppress stale output
and fallback. Other decoding errors use the supplied fallback. The page
must also handle a missing entry module or a failed native image.

KNL4 allows one concurrent four-worker group per loaded module. Its four
WebAssembly instances use 5.5 MiB of linear memory in addition to worker
and image buffers. A second simultaneous request uses the fallback when
supplied. KNL3 has a single-worker path in `kino-web-sdk/display-learned`.
Bundle each profile separately to avoid downloading both WebAssembly
kernels for a single image. These modules need permission to start module
workers, compile WebAssembly in them and display blob images for native
scaling.

Only opt into `displayParallelCached` or `displayLearnedCached` for
public immutable images. Provide the expected `rgbaSha256` in trusted
page metadata. This uses explicit persistent storage even if the image's
HTTP response tells the browser not to retain it. See the repository's
`docs/WEB_ASSETS.md` before using it. For KNL4 photos above 786,432
pixels and up to 1,572,864 pixels, `wideCache: true` on
`displayParallelCached` permits using two existing storage slots.
The four slots still hold up to 12 MiB of decoded pixels in total.
Large entries can displace two smaller images.

## A fixed, centered cover slot

The repository CLI can reuse an existing opaque KNL3 model for a
specific `object-fit: cover` rectangle. The full image stays available.
For a 1440 × 480 source in a centered 1440 × 367 slot at 1×, run

```sh
node web/scripts/repack-cover.mjs full.kino 1440x367 new-hero
```

This keeps 368 rows. Removing 56 rows from each side preserves the
sampling center. The new directory contains independent KNL3 and KNL4
files, a PNG reference, a lossless WebP fallback and a manifest with the
source hash, retained rectangle, pixel hash and file sizes. The command
requires Sharp. It verifies all four decodes against the retained pixels.

Bind the cropped asset and fallback to that slot alone. Preserve the
slot's CSS dimensions and use the manifest's intrinsic dimensions and
pixel hash. The optional fourth argument retains additional source
pixels on each cut edge for filtering. Compare final browser frames at
each supported size and pixel density. The geometry calculation alone
cannot certify resampling, animated pans, focal points, or layout
changes. Use the original when the page cannot guarantee the slot.

## KNP3

Import `KinoDecoder` from the root export and use
`await KinoDecoder.create({ wasmUrl })` with the separately served
KNP3 WebAssembly binary. Use `decode`, `decodeProgressive` or
`decodeToCanvas`, and call `destroy()` when finished. Without a GPU or
a WebAssembly fallback only the flat mode is available. The optional
`precision: "f32"` trades memory for synthesis precision on supported
WebGPU adapters. It cannot guarantee exact agreement for every input.
