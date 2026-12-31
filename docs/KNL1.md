# Kino lossless web profile, KNL1

Draft 1. KNL1 is a single-frame format for 8-bit sRGB with straight alpha.
The original encoder can preserve all four channels, including colors at
zero opacity. Its display setting replaces those hidden colors with black.
All other samples must be exact. No palette limit, GPU or external model
is required. KNP3 readers reject this signature. Use explicit capability
selection or provide a native fallback. The extension is `.kino`.

The prediction rule is shared by the JavaScript encoder and decoder.
The Rust decoder is an independent implementation. This profile combines
established techniques including median edge prediction, reversible integer
color lifting, context clustering and range asymmetric numeral systems
(rANS). Its design targets a small web decoder that can reconstruct successive
groups of rows during download. Only a validated final frame may be painted.
The checksum detects accidental damage and provides no authentication.

## Framing

Integer fields are unsigned and little-endian. The maximum width and height
are 8192 each, the maximum pixel count is 8,388,608 and both dimensions must
be positive. Check bounds before allocation. Files have no external padding.

| Offset | Bytes | Field |
|---|---|---|
| 0 | 4 | ASCII `KNL1` |
| 4 | 2 | Width W |
| 6 | 2 | Height H |
| 8 | 1 | Flags, bits 6 and 7 must be zero |
| 9 | 1 | Number of distributions K in 1…32 |
| 10 | 2 | First group offset B in 21…4096 |
| 12 | 4 | Exact file length in B+8…8192+16WH |
| 16 | 4 | Adler-32 over bytes [0,16) concatenated with [20,end) |
| 20 | B−20 | Context map followed by K frequency tables |
| B | Remaining | Groups of rows, in order |

Flag bit 0 means opaque. Bit 1 means monochrome. Bit 2 preserves hidden RGB
and disables the missing-neighbor adjustments for color planes. Bit 3 selects
the directional alpha predictor. Bits 4 and 5 give the color transform index
from 0 to 3. Absent flags have value zero.

Expand the context map to **648** distribution indices. Each byte describes
one run. Bits 0…4 give an index less than K. Bits 5…7 give the run length
minus one. Reject overshoot.

Each distribution starts with a nonzero 32-bit mask whose four most
significant bits must be zero. Bit t denotes presence of token t in 0…27.
Frequencies of absent tokens are zero. Read positive frequencies in increasing
token order so that the sum is exactly 4096. Infer the last present frequency
as the remaining mass. For each earlier present token, byte a below 128
means frequency a+1. Otherwise read byte b greater than zero and use
1+(a mod 128)+128b. Require the reader position to equal B after table K.

A group holds min(remaining rows, floor(8192/W)) rows. Each begins with an
even 32-bit byte length of at least 8, counting its own length field and the
32-bit initial rANS state. The remaining bytes are 16-bit renormalization
words. End precisely at the file limit after H rows.

## Decoder

For each group initialize S from the stored state, requiring S ≥ 65536.
After each of the following state reductions, if S < 65536, replace S with
65536S plus the next word. Reading beyond this group is invalid. All state
values fit an unsigned 32-bit integer.

1. With the distribution selected by the current context, find the unique
   token t whose cumulative interval [start, start+frequency) contains
   S mod 4096. Set S to frequency × floor(S/4096) + (S mod 4096) − start.
   Renormalize.
2. If t < 8, z = t. Otherwise let n = floor(t/4) − 1. Set z to
   (4 + (t mod 4)) × 2ⁿ + (S mod 2ⁿ). Set S to floor(S/2ⁿ) and renormalize.
3. At the end of each group require all words consumed and S = 65536.

Decode one row at a time, top to bottom. Within a row, visit the four
planes in order, left to right in each plane. Planes are alpha, pivot,
red difference and blue difference. Missing alpha is 255 when opaque.
Monochrome omits both difference planes and sets them to 128. For a pixel
of zero alpha with flag bit 2 clear, consume no color symbols, set all
coded color plane samples and error classes to zero, and output black.
The prediction history persists across group boundaries. Outside the image
all samples and error classes are zero except that an omitted plane retains
its constant value.

For each coded position, L, T and D are the left, above and upper-left
samples in that plane. For a color plane with bit 2 clear, apply the
following substitutions in order.

1. If left alpha is zero use T for L when upper alpha is nonzero. Otherwise
   use the upper-right sample if its alpha is nonzero, or 128 if neither is
   available.
2. If upper alpha is zero set T to L.
3. If upper-left alpha is zero set D to T.

The prediction P is L+T−D clamped to the interval spanned by L and T.
On the alpha plane with bit 3 set, use L if |L−D| > |T−D| and T otherwise.
Let len(v) be zero for v = 0 or the number of bits in a positive integer v.
The error class of any previously coded sample is len(z) for its own token.
Using the adjusted neighbors and the original error classes, compute

```text
spread = max(L,T,D) - min(L,T,D)
kind = (0 < P < 255) if plane == 0 else (alpha < 255)
context = ((2 * plane + kind) * 9 + len(spread)) * 9 + max(left_class, upper_class)
z = read_symbol(context_map[context])
delta = z / 2 if z is even else -(z + 1) / 2
sample = (P + delta) mod 256
```

All modulo results are nonnegative. Let r and b be the two decoded
difference samples minus 128. Let g be the pivot, except for transform 3
where g is the pivot minus floor((77r+29b+128)/256). Compute
A = (g+r) mod 256, G = g mod 256 and C = (g+b) mod 256. Emit RGB in the
order A,G,C for transforms 0 and 3, G,A,C for 1, and A,C,G for 2.
Append the decoded alpha without premultiplication.

## Encoding and verification

An encoder can choose any valid distributions. The reference encoder
clusters local symbol counts by estimated bit cost, then refines membership
with five cross-entropy assignment steps. It tries channel pivots and alpha
prediction settings and picks the shortest complete file. Encoding reverses
the decoder steps, starting each group's rANS state at 65536. This makes
the receiver's first symbol available at the start of the group.

Use the [odd-sized test vector](../tests/vectors/README.md) to check exact
round trips. The command-line tool accepts
`kino decode-lossless input.kino output.rgba`. The client APIs are
`decodeLossless(Uint8Array)` and `await decodeLosslessStream(response.body)`.
Each returns width, height and an RGBA Uint8ClampedArray.

## Web resource bounds

At most 8192 pixels occur in a group. Each of four coded samples per
pixel can consume at most one u16 for the token and another for the
suffix. A conforming group therefore fits in 131,080 bytes including
its framing. The streaming JS implementation keeps that much input
scratch space, reconstructs the checksum incrementally and reuses its
two rows of predictors. It also needs the output array (4WH bytes),
up to 32 × 4096 × 4 bytes for entropy tables and the browser's own
fetch and display resources. Both APIs accept a second argument
`{ width, height }` so a mismatched resource can be rejected from
the first 20 bytes.

The file bound also holds when the group headers total more than
8192 bytes. A symbol consuming two words must finish with S ≥ 2³¹.
The token starts at S ≥ 2¹⁶, reduces to at least 16, refills to at
least 2²⁰, shifts by at most five bits, then refills again. The next
token in that group reduces to at least 2¹⁹ and cannot consume two
words. At most four symbols per pixel therefore use at most six words
per pixel in a group, rounding the symbol count up to 4 × group pixels.
Each full group holds more than 4096 pixels. With N = WH, the maximum
including all framing is at most 4096 + 8(1 + N/4096) + 12N bytes,
which is below 8192 + 16N.

## Publishing

Use `displayLossless` from `kino-web-sdk/display-lossless` for direct
canvas display. Where CSS downsampling must follow the engine's image
path, use `displayNative` from `kino-web-sdk/display-native`. Both accept
`(canvas, url, fallback, { signal, priority })`. Set the intrinsic size
and accessible name on the canvas. A native fallback must have matching
dimensions. An aborted operation rejects without publishing a replacement.
If both downloads fail, the application handles the rejection.

The scaled adapter packs a top-down, 32-bit BITMAPV4HEADER with RGBA byte
masks, straight alpha and sRGB color into a temporary local Blob. This
requires room for a second raster, browser decoding and a content security
policy that permits `blob:` images. Before use it decodes a 2 × 2 sample
and reads it back to check row order, channel masks and alpha. Unsupported
decoders or denied canvas readback select the fallback. An image is inserted
only after successful decode and dimension checks. When removing a returned
image call `result.release?.()` to free its Blob URL. Keep the URL valid
while the user may still print or save the image. Navigation also releases
the document's Blob URLs.

In both modes keep a native no-script alternative and handle a missing or
invalid loader independently of its code. The static page builder in
[pack-web.mjs](../web/scripts/pack-web.mjs) emits an inline bootstrap guard
and reports its CSP hashes.
