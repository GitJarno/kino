# KNA1 for existing WebP artwork

KNA1 is a Kino transport profile for a single VP8 key frame with an
independently coded 8-bit transparency plane. It leaves the original
compressed color data intact. It can reduce the cost of the soft outlines
of a title without introducing another lossy color generation. It needs
both the original VP8 and a lossless extraction of the original opacity.
It cannot take raw RGB as its input. Count the client code in comparisons
with the original and with a native WebP whose alpha has also been tuned.

## Input and output

Only accept a static WebP with the RIFF size matching the file, the
10-byte VP8X header containing only the alpha flag, followed by ALPH and
VP8 chunks in that order. Require zero reserved bits, legal lengths,
zero padding at odd chunk boundaries and the same unscaled dimensions
everywhere. Refuse animation, metadata, color profiles, other chunk
orders and VP8L color. Require ALPH preprocessing flag P = 0. An input
with level reduction can trigger optional alpha dithering on decode.
Rebuilding it with P = 0 could change that behavior even if a default
decode matches. Keep the original file for unsupported inputs.

Decode the input using a trusted WebP implementation. Give the encoder its
straight alpha. After encoding, reconstruct and decode the output. Verify
that the VP8 bytes and the entire straight RGBA raster match. The encoder
API takes the mask explicitly. The command below uses Sharp for extraction
and checks both equalities before writing a new file.

    node web/scripts/encode-alpha.mjs original.webp title.kino
    node --test web/test/alpha*.test.mjs
    python3 benchmarks/web/alpha_reference.py --json <title.kino

The independent Python decoder reports SHA-256 digests of the mask and
the entire reconstructed WebP, including headers and padding. It does
not include a VP8 decoder. The conformance study also decodes the final
WebP and checks its pixels against the original.

The [binary test vector](../tests/vectors/web/kna1_67x47.kino) is derived
from a [synthetic WebP](../tests/vectors/web/kna1_67x47.bin). The alpha bytes
are the fourth channel of [this RGBA raster](../tests/vectors/web/knl1_67x47.rgba).
Color already contains the source's lossy encoding. There is no promise
of recovering pixels from before that encoding.

## Wire layout

All integers are unsigned little-endian. Let N be width times height.
Each dimension is in 1…8192 and N is at most 8,388,608.

| Offset | Bytes | Contents |
| ---: | ---: | --- |
| 0 | 4 | ASCII `KNA1` |
| 4 | 2 | Width |
| 6 | 2 | Height |
| 8 | 4 | Mask length M, 53…min(2N+65536, 12N+2422) |
| 12 | 4 | VP8 payload length F, 11…2N+65536 |
| 16 | 4 | Adler-32 over bytes 0…15 followed by 20 through EOF |
| 20 | M | [NF lossless alpha](ALPHA_MASK.md) |
| 20+M | F | Original VP8 compressed frame, omitting RIFF headers and padding |

Reject trailing bytes or an incomplete stream. Check the header against
the expected display dimensions before allocating the payload. A decoder
may start computing the mask once all M bytes have arrived. Ensure internal
dimensions agree. Wait for EOF and validate the checksum before publication.
The checksum detects accidental damage. It provides no origin authentication.

Interpret the first three VP8 bytes as a little-endian frame tag. Require
a displayed key frame, version 0 through 3, and a first partition size in
1…F−10. Bytes 3…5 are hex `9d 01 2a`. Require bytes 6…9 to contain the
two dimensions with zero scale bits. Delegate complete VP8 syntax validation
to the native decoder and reject decode failures.

Reconstruct a [WebP extended file](https://www.rfc-editor.org/rfc/rfc9649.html#section-2.7.1.2)
with alpha-only VP8X flags, 24-bit dimensions minus one, and an ALPH chunk
of length N+1. Use a zero flag byte for uncompressed, unfiltered alpha,
then the decoded row-major plane. Follow with the VP8 chunk. Write zero
padding after each odd-length payload and compute the RIFF length from the
result. The new alpha chunk can differ byte-for-byte from the original.

## Browser use

Use the `kino-web-sdk/display-alpha` entry in a script bundle. Reserve the
intrinsic size on a canvas with an accessible label. Supply the original
WebP as the native fallback. The adapter verifies the whole stream and
waits for the new image to decode before replacing the canvas.

    import { displayAlpha } from "kino-web-sdk/display-alpha";
    const target = document.querySelector("canvas[data-title]");
    const result = await displayAlpha(target, "/title.kino", "/original.webp", {
      priority: "high", signal: controller.signal,
    });

After removing the image call `result.release?.()` to release its Blob
URL. Keep it valid while the image is in use, including save or print.
The browser also releases the document's URLs on unload.

Use a content security policy that allows same-origin fetches and blob
images. A failed transfer, invalid data or unsupported image goes through
the native fallback. Aborting the signal stops publication. The caller
must handle a failed fallback, and provide native markup for disabled
JavaScript and a script-load failure path (see [pack-web.mjs](../web/scripts/pack-web.mjs)).
The file is not a native `<img>` source.
