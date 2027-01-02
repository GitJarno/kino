# KNL4 experimental parallel lossless profile

KNL4 lets four workers decode one opaque image concurrently. Each handles
a contiguous range of rows with independent entropy state and prediction
history. All four ranges use the same fitted [KNL3](KNL3.md) probability
model. A decoder can also process them sequentially. There is no global
model, GPU requirement or quality setting at display time.

## What this experiment tests

Learning a probability model for lossless coding has precedents in
[L3C](https://arxiv.org/abs/1811.12817) and
[SReC](https://arxiv.org/abs/2004.02872). Image-specific fitting also
appears in [Fitted Neural Lossless Image Compression](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Fitted_Neural_Lossless_Image_Compression_CVPR_2025_paper.pdf).
The [JPEG XL design](https://github.com/libjxl/libjxl/blob/main/doc/xl_overview.md)
describes independently decodable groups for parallel processing.

The narrower question here is whether reusing one tiny integer model,
choosing cuts near a whole phase cycle and interleaving the four streams
can save bytes and time after accounting for a browser module and its workers.
The [public Kodak 24 study](../benchmarks/web/evidence/KODAK.md) measures
complete page bytes, encrypted TLS traffic and first-visit render speed
against native lossless AVIF, WebP and JPEG XL. Neither is a comparison
with the research models above or evidence of priority.

## Files

Numbers use little-endian byte order. The first four bytes are ASCII.
Width is 1 through 8,192, height is 4 through 8,192 and their product
cannot exceed 2,097,152. The image is 8-bit sRGB with implicit alpha 255.
Reject any other flags or band count.

| Byte offset | Encoding | Meaning |
|---:|---|---|
| 0 | 4 bytes | ASCII KNL4 |
| 4 | u16 | Image width |
| 6 | u16 | Image height |
| 8 | u8 | Opaque three-plane flags, exactly 1 |
| 9 | u8 | Band count, exactly 4 |
| 10 | u16 | Prefix size, exactly 5,072 |
| 12 | u32 | Exact file length including this prefix |
| 16 | u32 | Adler-32 of bytes 0–15 followed by bytes 20–5,071 |
| 20 | 80 bytes | Four 20-byte KNL3 fixed headers in top-to-bottom order |
| 100 | 4,972 bytes | One shared KNL3 three-plane model, including phase increments |
| 5,072 | variable | Interleaved table and entropy data |

Use half-open ranges below. For band `k` in 0 through 3, read the
20-byte header at `20 + 20*k`. Its flags must be 1, its width must be
the outer width and its height must be positive. Band heights must sum
to the outer height. Its total file length `Tk` describes a reconstructed
KNL3 file including its own fixed header and the shared model. Require
all [KNL3 framing limits](KNL3.md#framing-and-resource-limits) before
allocating output. In particular, its table count is 1 through 96, its
header length `Hk` is 5,156 through 32,768 and its group count `Gk`
is `ceil(height_k / floor(8192 / width))`. Require

```text
Hk + 8*Gk <= Tk <= Hk + 8*Gk + 12*width*height_k
Lk = Tk - 4992
file length = 5072 + sum(Lk)
```

The suffix length `Lk` includes the band's own tables and entropy data.
Set `R = ceil(max(Lk) / 8192)`. For each round `r` in `[0,R)`, visit
bands in ascending order. Consume the next `b-a` bytes of the outer
stream and append them to this band's suffix.

```text
a = floor(r * Lk / R)
b = floor((r + 1) * Lk / R)
```

Use arithmetic wide enough for all products. There are no chunk tags,
offset fields or padding. Reconstruct each KNL3 input by concatenating
the fixed header, the shared model and its deinterleaved suffix.
Decode it exactly as a standalone KNL3 file with coordinates starting
at (0,0), including the checksum over its reconstructed bytes. Reject
any invalid band, extra data or early EOF. Join the four RGBA results
vertically and publish only after all checks pass. These checks detect
accidental corruption. Authenticate files separately when required.

## Encoder and display

The [repacker](../web/scripts/repack-parallel.mjs) accepts a fitted
opaque RGB KNL3 file. It searches near quarter-height boundaries for
rows where the vertical phase is close to zero. This reduces the phase
shift at each local restart. The exact cuts are encoder choices. The
decoder only needs the stored heights.

Use the [web builder](WEB_ASSETS.md) for a generated page with a verified
native fallback. For custom integration, bundle a single entry as an ES
module and serve it at an immutable URL. Set the canvas backing width
and height to the intrinsic dimensions. Include an accessible label.

```js
import { displayParallelNative, serveParallel } from "kino-web-sdk/display-parallel";

if (typeof document === "undefined") {
  serveParallel();
} else {
  const target = document.querySelector("canvas");
  const result = await displayParallelNative(target, "/hero.kino", "/hero.webp", {
    workerURL: import.meta.url, priority: "high", signal: AbortSignal.timeout(60000)
  });
  // Call result.release?.() when the published image is removed.
}
```

The application must also handle an aborted or failed call, blocked
bootstrap and disabled scripting. The example uses native image scaling.
Use `displayParallel` for direct, unscaled canvas display or
`displayParallelCached` with a trusted `rgbaSha256` for the
[public pixel cache](KNL3.md#optional-storage-of-decoded-pixels).

For **public, immutable** KNL4 images only, pass `wideCache: true`
to `displayParallelCached` to raise the per-image cap from 786,432 to
1,572,864 pixels. This explicitly stores decoded pixels even if the
HTTP cache would discard them. The default still uses one slot.
Images above 3 MiB of decoded RGBA use a pair of existing slots
(0 and 1, or 2 and 3). The tail is written first. A failed write or
collision can leave just one part. The reader needs both entries,
the exact length of each part, and the trusted digest of the complete
image. Both lookups must match within 32 ms, with 96 ms in total
including verification. They share the two available reads. A miss
takes the ordinary decoder path. The file format is unchanged.

The receiver permits one active four-worker group per loaded module.
Concurrent requests take the native fallback if supplied. Cancel an
obsolete request explicitly. Aborts and changes to the backing dimensions
suppress stale publication. Each worker uses a WebAssembly build of the
KNL3 decoder specialized for opaque RGB bands. It requires the flags byte
to equal 1.
Each instance reserves 22 pages of 64 KiB, or 5.5 MiB of linear memory
across four workers. Also budget for JS buffers, workers and decoded images.
The synchronous API is `decodeParallel(bytes, { width, height })` from
`kino-web-sdk/parallel`.

## Reproducible vector

The [binary test vector](../tests/vectors/web/knl4_257x129.kino) can be
decoded without a fitted image or encoder. The [test](../web/test/parallel.test.mjs)
creates a 257 by 129 RGBA
buffer. Each zero-based byte index `i` has value
`(13*i + floor(i/16)) mod 256`, except every alpha byte is 255. Use
flags 1 and a zero model with the vertical u16 increment set to 27,487.
The included encoder selects cuts 0, 31, 62, 93 and 129. Its four suffix
lengths are 7,269, 7,269, 7,264 and 8,415 bytes, so it takes two rounds.

| Item | Bytes | SHA-256 |
|---|---:|---|
| Decoded RGBA | 132,612 | `bd035fb7d879fbd09957ff006f7dbd9d26f21a3e19c04bebdf6062fc5cca6c1c` |
| Fitted input syntax | 34,651 | `22c13b16df0b4186549af3d04680636f8889b51977e5faca215374b99c1c1eac` |
| Repacked KNL4 | 35,289 | `17b743437be5ade4b656d88c4ae44326da30a324bd5108497caa84b2cb9bbcf4` |

The [independent scalar reader](../benchmarks/web/bands/scalar.mjs)
can check the WebAssembly output.
