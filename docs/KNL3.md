# KNL3 research profile

KNL3 predicts a probability distribution for **each exact sample**. A tiny
network estimates a local center and spread from already reconstructed
neighbors and earlier color planes. The predictions select small entropy
tables. The file carries every residual, so a difficult pixel costs more
bits and still reconstructs exactly. All network parameters travel inside
the file. The decoder uses integer operations and has no external model,
machine learning runtime or GPU dependency.

This is a candidate lossless profile. The profile has a distinct magic.
KNL1 and KNP3 retain their own syntax. The study considers 8-bit sRGB RGBA. The hidden-RGB flag controls whether colors under zero
alpha survive. A full-RGBA encoder must preserve them. Browser compositing may
round even when the decoded straight samples are equal.

## Framing and resource limits

All multibyte integers are little-endian. Signed fields use two's complement.
The whole header, including the fixed prefix, is at most 32,768 bytes.

| Offset | Type | Field |
| --- | --- | --- |
| 0 | 4 bytes | ASCII KNL3 |
| 4 | u16 | Width in pixels |
| 6 | u16 | Height in pixels |
| 8 | u8 | Flags |
| 9 | u8 | Entropy table count, from 1 through 96 |
| 10 | u16 | Header size including models and tables |
| 12 | u32 | Exact file length |
| 16 | u32 | Adler-32 over bytes 0–15 followed by bytes 20–end |
| 20 | u16 | Horizontal phase increment dx |
| 22 | u16 | Vertical phase increment dy |

Dimensions must be from 1 through 8,192, and the product cannot exceed
8,388,608 pixels. The three defined flags are opaque (1), grayscale (2) and
preserve hidden RGB (4). Reject reserved bits and the simultaneous opaque
and preserve flags. Opaque implies alpha 255. Grayscale implies R = G = B
for all retained colors. When neither opaque nor preserve is set, omit
every color symbol under zero alpha. At an omitted location set all
coded planes to zero for future prediction and emit transparent black.

Partition the image into consecutive groups of floor(8192 / width) rows,
with the final group possibly shorter. Each group holds an eight-byte
prefix and zero or more u16 words. Its first u32 is its total byte length.
The second is its initial entropy state. No group can hold more than two
words per symbol. Bound the group length before decoding by eight plus
four times the number of pixels in that group times the coded plane
count. This upper bound includes possible hidden color samples. Enforce
the sum of those bounds plus the header on the total length, then check
exact consumption. Reject extra or truncated input. Each group is at
most 131,080 bytes.
The streaming implementation stages one header or one group in that
space. The caller’s network chunk, models, row state and final RGBA
require separate storage. Withhold output until the stream ends with all lengths,
rANS states and checksum verified. Adler-32 detects accidental corruption
and provides no authenticity guarantee.

## Exact color lifting and scan order

Let U8 and S8 wrap to unsigned and signed bytes, respectively. A right
shift rounds toward negative infinity. Scan in group order, then by row,
then by ascending plane, then left to right. The logical planes are A (0),
G (1), R-G (2), and B-G (3). Omit plane 0 for opaque data. Omit planes
2 and 3 for grayscale. In those omitted chroma planes treat the signed
difference as zero in the color inverse.

    r = S8(R - G)
    b = S8(B - G)
    P1 = G
    P2 = r + 128
    P3 = b + 128

Invert by subtracting 128 from P2 and P3 and using P1 directly as G.
Emit U8(G+r), U8(G), U8(G+b) and A.
Preserve context across group boundaries. Treat every outside-image
neighbor and its stored error as zero.

## Per-plane predictor

Use one model per transmitted plane in scan order, immediately after the
24-byte fixed prefix. The following definitions fully specify integer inference.
Training is an encoder decision. The model predicts a coding distribution,
so the decoder needs neither a quality factor nor a training seed.

For the current plane denote neighboring samples by W, WW, WWW, N, NN, NNN,
NW, NE, NWW, NNW, NNE, NEE. Each letter contributes a one-pixel step in the
corresponding direction. Set M to W+N-NW clamped to the interval between
W and N. The stored error E of a decoded sample X is S8(X-M). Compute this
error also at omitted color locations with X=0. Denote the stored errors
at W, N, NW, NE by L, T, D, J.

Start with these 25 signed features in order. E(P) is the stored error
at neighbor P.

    W-NW, N-NW, NE-N, W-WW, N-NN, L, T, D, J,
    W+N-NW-M, W-M, N-M, NE-M, WW-M, NN-M,
    NE-NNE, NEE-NE, NW-W+WW-NWW, NW-N+NN-NNW,
    WW-WWW, NN-NNN, E(WW), E(NN), E(NEE), E(NNE)

For each earlier color plane, starting with the immediately previous
plane and ending at G, append eight signed features. Append its error at
this pixel, its current sample minus each of its W, N, NW, NE neighbors,
then its stored errors at W, N and east. The row of that earlier color
plane has already been decoded. Do not include alpha in this loop.

For each chroma plane append two additional signed features. The first
is G+M-128 without wrapping, using G at this pixel. The second is 255
minus the first. This ends the signed features, whose count is S.

Choose orientation t = -1 for G when W+N < 2×NW, or for any other plane
when W < N. Otherwise t = +1. Multiply every signed feature by t. The
stored errors remain unchanged.

Append three magnitude features |M-128|, min(M,255-M), |L|+|T|+|D|+|J|.
For the two chroma planes also append |G-128| and min(G,255-G) using the
already decoded G of this pixel. For each non-opaque color plane append A
and 255-A. Denote the number of signed plus magnitude features by F.

Each network has two hidden layers of 16 units each. The model payload
uses row-major order. All array indices begin at zero.

| Field | Type | Shape |
| --- | --- | --- |
| W0 | i8 | (S + F + 4) × 16 |
| B0 | i16 | 16 |
| W1 | i8 | 16 × 16 |
| B1 | i32 | 16 |
| W2 | i16 | 2 × 16 |
| B2 | i32 | 2 |

The sum of absolute weights in each W2 row must be at most 32,767. Each
absolute B2 value must be at most 1,000,000,000. These bounds keep final
weighted sums and rounding offsets in signed 32-bit range.

For each feature d use x = min(255, |d|). For x below 16 use index x.
Otherwise let e=floor(log2 x) and use 8e-24+floor(8x / 2^e). Lookup L64
at this index in the fixed table below.

    0 21 37 52 64 75 85 93 102 109 115 122 128 134 139 144
    151 159 167 174 181 188 193 199 207 216 224 233 239 246 253 258
    266 276 285 293 301 308 313 319 328 338 347 355 362 370 376 382

For hidden unit j, start from B0[j]. For each feature i, use weight
W0[S+i,j] plus, when i<S, W0[i,j] times the sign of the feature, using
+1 at zero. Add (weight × L64 + 8) >> 4 for each feature separately.
Also compute four phase values from the zero-based image coordinates x, y.
They let the model account for repeating patterns such as resampling artifacts.
The increments are literal unsigned fields, so no spectral analysis takes
place in the decoder. Define

    px = floor(x × dx / 2048) mod 32
    py = floor(y × dy / 2048) mod 32
    level(p) = |(p mod 32) - 16|
    phase = [level(px), level(px+8), level(py), level(py+8)]

Add phase[k] × W0[S+F+k,j] for k from 0 to 3 to the same hidden sum.
These four products have no logarithmic transform or additional shift.
Wrap the sum to signed 16 bits. Apply f(x)=max(x,x>>3).

Compute the second layer as W1 times the first hidden vector plus B1,
wrapping each output sum to signed 32 bits. Right shift by eight, saturate
to signed 16 bits and apply f. Compute (a,b) as W2 times this second hidden
vector plus B2. Convert the result to a center, sign and entropy class.

    v = (a + 512) >> 10
    k = min(3072, |v|)
    q = sign(v) * min(1016, (k*(k+256) + 4096) >> 13)
    center = (q + 4) >> 3
    fraction = q - 8*center
    flip = -1 when fraction < 0, otherwise +1
    rate = clamp(((b + 32768) >> 16) + 14, 0, 31)
    context = 5*rate + |fraction|

For a decoded unsigned residual z use delta=z/2 for even z and
delta=-(z+1)/2 for odd z. Then X=U8(M + t × (center + flip × delta)).

## Entropy tables and groups

After the models, a 160-byte map selects an entropy table for every
context. Table indices begin at zero. Reject any index outside the count. Each table begins with a
nonzero u32 mask whose only permitted bits are 0 through 27. Set bits
indicate the used tokens in ascending order. Frequencies of used tokens
sum to 4,096. For each except the last, read one byte a. When a<128 the
frequency is a+1. Otherwise read a nonzero byte b and use
1 + (a & 127) + 128b. The last frequency consumes the remainder.
Reject nonpositive remaining counts or trailing header bytes.

At the beginning of each group require an initial state s at least 65,536.
The low twelve bits of s select the token whose cumulative interval covers
that position. Call its frequency f and interval start c. Update s to
f × floor(s/4096) + (s mod 4096) - c. Whenever normalization is required
and s<65,536, append a u16 word by replacing s with s × 65,536 + word.
Abort on group underflow.

Normalize after every token. For a token u below 8 use z=u. Otherwise
let n=floor(u/4)-1 and use z=(4+(u mod 4)) × 2^n + (s mod 2^n). Replace
s with floor(s / 2^n) and normalize again. At each group boundary require
s=65,536 and exactly zero unread bytes. Require exactly the prescribed
number of groups and complete consumption of the file.

## Encoder interoperability notes

An encoder may choose its own integer model and normalized frequency
tables. To invert the residual transformation for a retained sample X
use the signed byte

    d = S8((t × (X - M) - center) × flip)
    z = 2 × d when d ≥ 0, otherwise -2 × d - 1
    n = max(0, floor(log2(max(1, z))) - 2)
    u = 4 × n + floor(z / 2^n)

For each group initialize s = 65,536 and visit its symbols in reverse
decode order. Emitting a word stores s mod 65,536 and replaces s by
floor(s / 65,536). For n > 0, first emit a word if s ≥ 2^(32-n), then
replace s by s × 2^n + (z mod 2^n). With frequency f and interval start c
for token u, emit a word if s ≥ f × 2^20. Replace s by
floor(s / f) × 4096 + (s mod f) + c. The group's initial decoder state is
the final encoder state. Write the emitted words in reverse emission order.

For example, a 1 × 1 opaque grayscale image of black can use a zeroed
1,336-byte model, a zeroed 160-byte map, one frequency mask equal to 1
and a single eight-byte group starting at state 65,536. Its size is
1,532 bytes. The two phase increments can be arbitrary for this model.
The hand-built fixtures in the companion test suite include this example,
a nonzero color prediction, both maximum axis lengths and a group boundary.

## Reference implementation

The [scalar decoder](../web/scripts/knl3/oracle.mjs) implements these
equations directly in JavaScript. The [SIMD encoder](../web/scripts/knl3/knl3.c)
and [optimized decoder](../web/scripts/knl3/knl3-fast.c) use a ring of
four rows per plane, expanded signed feature tables and integer dot
products on pairs of weights. The decoder precalculates the combination
of orientation, rounding and reflection. A two-byte sentinel allows a
lookahead read at the end of the group. Consuming the sentinel is always
an error. The browser package requires
WebAssembly SIMD. It includes the compiled kernel as hex data, with no
second binary download. Use the asynchronous stream API in a browser.
It shares compiled code across requests in the same realm. Each call
creates an independent WebAssembly instance. The synchronous byte API
requires an environment that allows synchronous module compilation.
The [reader](../web/src/knl3-core.js) checks expected dimensions before
allocating the output. The optimized build uses 1,835,008 bytes of linear
memory per decode plus four bytes per output pixel, input chunks, JS
objects and the browser's image surfaces. The verification decoder and
encoder have substantially higher memory requirements.

The decoder splits each 4,096-slot rANS table into 256 pages of 16
consecutive slots. A page covered by one symbol stores the decode entry
directly. A page spanning multiple symbols stores an index into a second
array of 16-slot pages. At most 27 pages can need this second lookup,
because a table has at most 28 symbols and each split page contains at
least one internal symbol boundary. This layout uses 688 32-bit entries
per table and preserves the wire representation.

Build from the repository root with clang targeting wasm32, Node 22 or
later and either Rust's bundled rust-lld or an explicit `WASM_LD`.
The checked build used Apple clang 21.0.0 and LLD 23.1.1. Rebuilding
overwrites both generated kernels. Different compiler versions can emit
different instructions. Both kernels have no imports.

```sh
bash web/scripts/knl3/build.sh
node web/scripts/knl3/verify-build.mjs
node web/scripts/knl3/vectors.mjs
node web/scripts/knl3/checks.mjs
node --test web/test/learned.test.mjs
```

### Offline encoding

The [fitter](../web/scripts/knl3/fit.py) uses a single CPU thread, NumPy
and PyTorch. Its two predicted values parameterize a mixture of discretized
logistic distributions at scales s and 5s with weights 0.95 and 0.05.
Fit each plane from seed 0 with AdamW for 16,000 steps, 1,024 random
samples per step and a cosine learning rate from 0.012 to 0.00075.
Quantize the fitted parameters, then collect the actual symbol counts
from the integer model. Merge tables to the count limit and while estimated
code plus header cost decreases. The encoded file includes all overhead.
The encoder verifies every retained sample through both decoders.

The command-line wrapper reads a single oriented 8-bit untagged sRGB or
grayscale image via Sharp. It preserves all hidden RGB by default.
`--visible` explicitly allows canonicalization to transparent black.
Use `PYTHON` for the Python executable. It defaults to `python3`.

```sh
node web/scripts/knl3/roundtrip.mjs python3
python3 web/scripts/knl3/test_fit.py
node web/scripts/encode-lossless.mjs input.png output.kino --learned
```

### Browser presentation

Use `displayLearned`, `displayLearnedNative`, and `serveLearned` from
`kino-web-sdk/display-learned` (see [display-learned.js](../web/src/display-learned.js)). Bundle as
one same-origin ES module. Use a versioned immutable URL. Pass the module's
own trusted URL as `workerURL` and give the canvas the exact intrinsic
dimensions, an accessible name and its layout box before the fetch.
Authorize worker scripts and WebAssembly under the site's existing content
security policy. Native scaling also requires blob image URLs.

The window fetches once and transfers the response stream to the worker.
This requires transferable ReadableStreams. The adapter checks transfer
support before fetching, and the scaled adapter probes bitmap support
first. Independent HTML preloads can still cause network traffic if an
adapter falls back. Each module admits two concurrent downloads with
dedicated workers. Further requests wait in order. A successful worker
is available for the same trusted URL for five seconds of idle time.
Failure or cancellation of a running job destroys its worker. An
aborted queued request never starts its adapter download.
The worker transfers a complete, verified RGBA buffer back. Use
`displayLearned` for a 1:1 canvas or `displayLearnedNative` for a CSS
image with native resampling. The latter uses a locally constructed BMP
after a channel and alpha probe. Release its blob URL using
`result.release?.()` after the element leaves use. With either API,
abort an old request through its signal before recycling a canvas.
Cancellation and geometry changes never request the fallback. Other
failures use the supplied same-size native asset. Include a scripting-disabled image and handle
module loading errors independently, as generated by
[pack-web.mjs](../web/scripts/pack-web.mjs). A decoded-pixel win alone
does not establish that a site's delivery pipeline is faster.

### Optional storage of decoded pixels

Use `displayLearnedCached` from [display-learned.js](../web/src/display-learned.js) only
for public, immutable images intended for persistent reuse. The
[Cache API](https://developer.mozilla.org/en-US/docs/Web/API/Cache)
can retain responses independently of HTTP cache directives. Do not use
this option for private, restricted, revocable or no-store content.
Budget up to 12 MiB of raw pixels on this origin, plus browser overhead.
The host can remove all four slots with
`await caches.delete("kino-knl-pixels")` after pending writes finish.

Provide `rgbaSha256` in trusted page metadata alongside the dimensions.
Use the lowercase hex SHA-256 of exactly the decoded straight RGBA8 bytes
in row-major order. This digest identifies a cached result. It does not
authenticate a fresh file. Host the file and script on trusted origins.
The scaled adapter verifies dimensions, length and digest before using a
stored response. Each digest maps to one of four replaceable slots of up
to 3 MiB. A collision, slow read, quota or permission error, oversized
image, or missing secure context takes the normal worker path. The SDK
sets a 32 ms lookup timer. When the metadata matches before that timer
fires, it allows up to 96 ms in total from the original start, including
body verification. Browser scheduling can delay a timer. An explicit
read timeout still applies to the whole read.
The adapter limits outstanding reads to two and writes to one per module.
After a miss, the adapter schedules a write after publishing the image.
The result includes `hit`, `readMs` and either a `stored` promise resolving
to a boolean or null for a hit. HTTP preloading can still transfer bytes
on a pixel hit. Measure this on the intended page and cache policy.
