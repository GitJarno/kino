# Deliver an exact web asset

The browser needs a small decoder for each of these experimental
`.kino` profiles. Use a matching native image as a fallback. The static
builder verifies the files and charges HTML and the decoder before
choosing what to serve. For a photograph that can tolerate loss, use the
separate [KNP3 encoder](ENCODING.md#photographs) and compare against a
perceptually matched native encode. Exact delivery has a different cost.

| Profile | Good starting input | Browser path |
|---|---|---|
| [KNL1](KNL1.md) | Flat art or mixed colors | Streaming JavaScript |
| [KNL3](KNL3.md) | Detailed RGB images that must stay exact | Worker and integer WebAssembly SIMD |
| [KNL4](KNL4.md) | A single opaque hero, up to 2,097,152 pixels | Four workers with the same integer decoder |
| [KNA1](KNA1.md) | Static VP8 WebP with an alpha plane | Reconstruct WebP and use the native image decoder |

## One photograph in one command

Use a source checkout with Node 24, Sharp and esbuild. A fresh fit also
needs Python, NumPy and CPU PyTorch. The [public test setup](../benchmarks/web/open/README.md)
lists the versions. Start from an already oriented, unprofiled, opaque
sRGB color image. A JPEG input establishes its decoded pixels as the
reference. Input conventions and AVIF tooling are detailed below.

```sh
PYTHON=python3 node web/scripts/prepare-photo.mjs photo.png result "Mountain lake at dawn"
```

[The builder](../web/scripts/prepare-photo.mjs) fits the 16,000-step
model on this image, encodes four parallel bands and decodes the final
file for an exact RGBA check. On Kodak 24, median total preparation took
about 28.7 seconds on an Apple M4 Pro CPU. Run it at build time.
Use a new directory on each run. Each side can be at most 8,192 pixels,
with height at least four and area at most 2,097,152 pixels. Grayscale
and transparency need a different profile.

For faster iteration append `--quick` to a new fit. This uses 4,000
steps per active plane. It retains all verification and cannot be
combined with `--reuse`. In matched controls on 12 images, median
preparation time fell from 28.3 to 12.3 seconds while Kodak 24 total
file bytes rose by 1.20% (still smaller than lossless AVIF on 24/24 images).
New input images can differ. The main browser trials use the full fit.
The actual step count appears in `report.json` at `kino.fitting.steps`
for fresh fits.

Fresh builds now encode the four bands directly from the fitted model.
In `kino.fitting`, `profile` is `KNL4` and `sha256` identifies the final
file. Earlier reports hashed an intermediate KNL3 file. `packMs` covers
band encoding and framing, `repackMs` is zero and `verifyMs` includes
the final WebAssembly decode and independent JavaScript checks of all
four bands. The preparation times above used the earlier builder.

By default, the builder finishes all native checks before fitting.
On a build host with spare CPU and memory, add `--overlap` to fit the
model while encoding and checking WebP and PNG. Both tasks finish before
band packing. This can shorten the build while increasing peak memory
or total CPU time. Measure wall time around the whole command because
the reported stages can overlap. The option works with `--quick` and
requires a fresh fit without `--avif`. On a single CPU the builder
keeps the usual order.

| Output | Purpose |
|---|---|
| `result/image.kino` | Verified KNL4 file, even when the native page wins |
| `result/native.*` | Cheapest tested native alternative for the chosen transfer encoding |
| `result/report.json` | Source pixel digest, per-candidate sizes, both page estimates, selected assets and CSP hashes |
| `result/site/` | The only files to serve, with the [server settings](#package) below |

The alternatives start from raw pixels to avoid carrying input metadata
into a public fallback. They are lossless WebP at effort 6 and PNG at
compression 9 with adaptive filtering. Add `--avif` to try one 8-bit
Sharp lossless 4:4:4 encode at effort 9, which also needs ffprobe.
This quick choice does not exhaust native settings. The published
[comparison](../benchmarks/web/open/PROTOCOL.md) tests eleven AVIF settings.

By default the choice uses uncompressed HTML and JS. Add `--br` only if
the origin serves the supplied Brotli sidecars. The calculation charges
one decoder transfer when Kino is used. It assumes cacheable assets, a
compatible browser and no recovery fetch. The native page wins ties.
`pageBytesSaved` is the native estimate minus the Kino estimate, even
when negative. `shippedBytes` is the selected estimate. To measure
browser behavior, use the [separate timing test](#choose-with-measured-display-times).

For public, immutable inputs up to 786,432 pixels, `--public-cache`
also enables the early preload on a cache miss. For a larger KNL4
photo up to 1,572,864 pixels, use `--public-cache-wide` instead. Both
options store decoded pixels independently of HTTP cache directives.
Never enable either option for private or revocable media.

The wide option may help when people return to the same large photo.
It uses two of the four existing 3 MiB slots for photos above 786,432
pixels. This can evict two smaller photos at once. The limit stays at
12 MiB of stored pixels per origin, plus browser overhead. Budget
separately for copies in memory during reading, verification and
writing. Both the script and page can grow. Measure first views,
return visits and a native alternative on the intended devices.

Reuse an existing fit without Python by supplying
`--reuse PATH.kino`. The command still compares all RGBA samples to the
source, tests native alternatives and regenerates the delivery page.

```sh
node web/scripts/prepare-photo.mjs photo.png second "Mountain lake at dawn" \
  --reuse result/image.kino --br --public-cache
```

## Open a pixel comparison offline

Generate one HTML file from a verified `.kino`, a stripped native
image, the source and an accessible description. Supply an optional
photo credit as the last argument. Substitute the actual native
filename from the report.

```sh
node web/scripts/compare-photo.mjs result/image.kino result/native.webp \
  photo.png compare.html "Mountain lake at dawn"
```

Open `compare.html` directly in a modern browser. It embeds both
encoded files and a PNG rebuilt from the source pixels. The builder
refuses a mismatch. The viewer decodes the files again in the browser,
counts differing pixels, checks the reference digest and offers a
split slider, a magnified difference map and a 100% view. Black means
zero difference in the map. A browser without support for a native
comparator gets a clearly labelled reference PNG where possible.
This includes some 10-bit reversible AVIFs which are useful for
testing and unsuitable as general fallbacks. If a browser decodes
the native image to different pixels, the viewer keeps the mismatch
visible and offers the verified reference PNG in a separate view.
The difference map still compares the original native decode with Kino.

The [optional browser test](../web/test/compare-offline.mjs) opens
local HTML with networking disabled. It checks matching images, a
single-pixel change, an unreadable native image and a broken Kino
file. With the locked tools on NODE_PATH, set CHROME_PATH to a
Chromium executable and run

```sh
export CHROME_PATH
node web/test/compare-offline.mjs
```

The displayed numbers are **file sizes**. This standalone comparison
deliberately contains redundant data. Keep it separate from deployment
and timing. It includes the native file verbatim. Check permissions
and remove identifying metadata before sharing it.

## Encode

Run from the repository root with Node 24, Sharp and esbuild available to
Node. The study used Sharp 0.35.5 and esbuild 0.28.1. For AVIF input or
fallback, also put [ffprobe](https://ffmpeg.org/ffprobe.html) with the
[seekable fd protocol](https://ffmpeg.org/ffmpeg-protocols.html#fd)
on the executable path. The probe reads a private, read-only file
descriptor and needs temporary space for one copy of the input.
KNL3 additionally
uses Python with NumPy and CPU PyTorch. Its fitting time can be substantial.
Use a single correctly oriented sRGB or grayscale image that expands
to eight bits per channel, without an embedded color profile. Convert other color spaces
explicitly. The lossless CLI reads PNG, WebP, AVIF or JPEG. Its output
matches the pixels decoded by Sharp, so a JPEG source keeps its original
losses. Choose one encoder for each output.

```sh
node web/scripts/encode-lossless.mjs art.png art.kino
PYTHON=python3 node web/scripts/encode-lossless.mjs exact.png exact.kino --learned
node web/scripts/repack-parallel.mjs exact.kino parallel.kino
node web/scripts/encode-alpha.mjs title.webp title.kino
```

By default both lossless encoders keep hidden RGB values under fully
transparent pixels. Pass `--visible` only if those colors may be discarded.
KNA1 keeps the original VP8 frame and the decoded alpha mask. It cannot
recover information already lost in a WebP source.

The optional parallel step takes a fitted opaque, three-plane KNL3
image with at least four rows. It reuses the fitted model and checks
every output pixel. It trades a little compression and more memory for
parallel decoding. Budget for four workers and 5.5 MiB of WebAssembly
linear memory alone. Keep this option for a single prominent image.

## Package

Use the smallest native alternative you would actually serve. Supply a
new directory and accessible alternative text. Use an empty string for
a decorative image. The report goes to standard output.

```sh
node web/scripts/pack-web.mjs art.kino art.png art-web "Vector diagram"
node web/scripts/pack-web.mjs exact.kino exact.webp exact-web "Mountain lake at dawn" --br
node web/scripts/pack-web.mjs parallel.kino exact.webp parallel-web "Mountain lake at dawn" --br
node web/scripts/pack-web.mjs title.kino title.webp title-web "Transparent logo" --br --dark
```

The builder rejects a dimension change or any difference in alpha or
visible RGB under Sharp decoding. The fallback can be PNG, WebP or
AVIF. The builder checks source headers as well as decoded metadata.
For [PNG](https://www.w3.org/TR/png-3/#11IHDR) it also accepts 1, 2
and 4-bit grayscale samples and palette indices. It keeps the original
compressed file as the comparator. It excludes animation and color
chunks such as cICP, gAMA and cHRM, even if an individual tag could be
consistent with sRGB. For [AVIF](https://aomediacodec.github.io/av1-avif/)
it checks the still-image properties including pixel depths, [AV1
configuration](https://aomediacodec.github.io/av1-isobmff/) and any
nclx values. It requires a full-range 8-bit stream with sRGB transfer
and BT.709 primaries. An [unspecified AV1 matrix](https://aomediacodec.github.io/av1-spec/av1-spec.pdf)
is allowed only for monochrome AVIF, with matching single-channel
properties, a monochrome configuration and a grayscale stream.
These conservative checks cover ordinary static
assets, not every possible metadata extension or color-management rule.
Test the fallback in your actual browsers.
An independent decoder's pixel agreement cannot guarantee browser
support or profile handling. In particular, keep 10-bit reversible
color experiments out of this fallback.

The output contains `index.html` and content-addressed assets. A cold
request uses the native image alone when its complete response body
cost is lower or tied. Otherwise the page preloads Kino and the external
module, reserves the aspect ratio and publishes a decoded image at
native CSS scaling. The native file stays available. A script download
error, decoder failure or 60-second watchdog triggers the native image.
Disabled scripting uses [noscript](https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/noscript).
These examples assume browsers with ES modules, async functions and
dynamic imports. Keep a native page for other clients.

| Option | Effect |
|---|---|
| `--br` | Select using compressed HTML and JS costs and emit Brotli sidecars alongside the originals. |
| `--dark` | Use a #111 page background for light artwork such as white film titles. This changes both alternatives and their style hashes. |
| `--public-cache` | Opt into [verified decoded pixels](KNL3.md#optional-storage-of-decoded-pixels) for public, immutable KNL3 or KNL4 sources up to 3 MiB decoded. Omit the Kino file preload so a hit saves the request even if the HTTP cache has evicted the file. On a miss, the request starts later. |
| `--public-cache-wide` | Opt into [one or two slots](KNL4.md#encoder-and-display) for public, immutable KNL4 images up to 6 MiB decoded. Choose only one cache option. |
| `--preload-miss` | With either cache option, check the home slot while the decoder loads. On a prompt miss or stale entry, hint that the browser can start the file request. A matching header alone never authorizes a hit. |
| `--force-kino` | Emit the Kino path even when more expensive, for conformance checks. |

Use a trusted HTTPS origin. Serve files relative to the generated page.
Content types are `text/html`, `application/javascript`,
`application/octet-stream` for Kino and the corresponding native image
type. When negotiating a sidecar, keep the original URL and MIME type
and return `Content-Encoding: br` and `Vary: Accept-Encoding`. Keep the
hashed files fresh and revalidate the document. For public hashed assets
send [`Cache-Control: public, max-age=31536000, immutable`](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Cache-Control#immutable).

The document and its workers load the same module. Without cache reuse,
a cold visit can incur extra transfers beyond the single transfer in the
cost model. KNL3 and KNL4 have separate WebAssembly kernels. The builder
includes only the one for the selected profile. When bundling your own
scripts, use a separate entry for each profile to avoid shipping both
kernels.

The builder copies the native file, including any metadata. Use only
inputs intended for the audience of the page.

The optional early check uses a [named cache lookup](https://w3c.github.io/ServiceWorker/#cache-storage-match).
It cancels the returned stream without reading any pixels. A matching
header suppresses the [preload hint](https://html.spec.whatwg.org/multipage/links.html#link-type-preload).
After import the same bounded decoder lookup still checks the complete
pixel buffer and its digest. A late reply or a storage error leaves
the decision to that decoder. The extra lookup, extra HTML and changing
cache contents can cost time or an unnecessary request. Disabled scripts
use the native file. Never use these options for private images. Measure
the actual site before enabling them.

Keep the opt-in bootstrap immediately after its target. It is an
[asynchronous inline module](https://html.spec.whatwg.org/multipage/scripting.html#attr-script-async)
so the cache check can run while other page modules are loading. On a verified
repeat the browser avoids requesting the image file and starting workers.

If the site restricts scripts, authorize the exact inline bootstrap
using the reported `guardHash` and authorize the stylesheet using
`styleHash`. Recompute the hashes after changing their contents.
The [script policy](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Content-Security-Policy/script-src)
must also permit the external same-origin script. Allow `connect-src 'self'`,
`img-src 'self' blob: data:` (the empty favicon uses a data URL) and
`worker-src 'self'` for KNL3 and KNL4. Set the [worker's own
policy](https://developer.mozilla.org/en-US/docs/Web/API/Web_Workers_API/Using_web_workers#content_security_policy)
on the worker's JavaScript response. For example, `default-src 'none'; script-src 'self' 'wasm-unsafe-eval'`
allows compilation in the worker without granting the same capability
to the document. A policy that blocks the bootstrap while scripting remains
enabled can leave the image blank. Use the plain native asset when the
site cannot grant the required policy.

## Verify

Run the unit and offline photo-comparison tests with Node 24:

```sh
npm --prefix web run test:unit
```

With the optional locked tools (`benchmarks/web/tools/`) and `CHROME_PATH`
set to a Chromium executable, you can also run the offline browser comparison
check (`node web/test/compare-offline.mjs`) and the full public Kodak 24
benchmark suite documented in [benchmarks/web/open/README.md](../benchmarks/web/open/README.md).
The builder's default is a response-size decision; it does not model latency,
headers, CPU cost, or cache reuse.

The [monochrome test file](../tests/vectors/web/gray_32x20.bin)
is a lossless AVIF. Each sample at zero-based row-major index `i` is
`(31 * i) % 256`. The test checks the digest and all 640 decoded
samples. Reproduce the input with a single-threaded libaom build of
FFmpeg. Different encoder versions may give different file bytes.

```sh
node -e 'process.stdout.write(Buffer.from(Array.from({length:640},(_,i)=>(31*i)%256)))' |
  ffmpeg -nostdin -loglevel error -f rawvideo -pix_fmt gray -s 32x20 -i pipe:0 \
    -vf setparams=range=full:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=2 \
    -frames:v 1 -c:v libaom-av1 -cpu-used 7 -usage allintra -still-picture 1 \
    -crf 0 -b:v 0 -color_range pc -colorspace unknown -color_primaries bt709 \
    -color_trc iec61966-2-1 -threads 1 gray_32x20.avif
```
