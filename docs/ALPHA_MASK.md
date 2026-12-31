# NF exact alpha in KNA1

NF carries one 8-bit alpha plane. It does not encode color or premultiply samples.
The output is exactly `width * height` bytes in row-major order. Both dimensions
are positive integers at most 8192, with at most 8,388,608 pixels in total.
Reject a mismatch with the enclosing image dimensions before allocating the
raster or entropy tables.

The JavaScript entry points are `encodeAlphaMask(alpha, width, height)`
from `kino-web-sdk/encode-alpha` and `decodeAlphaMask(bytes, width, height)`
from `kino-web-sdk/alpha`. Both return a new `Uint8Array`. The
encoder accepts an exact-size `Uint8Array` or `Uint8ClampedArray`. The decoder
accepts one complete `Uint8Array` substream, including an unaligned view.
Only the decoder is required for playback. Other module exports share the
integer prediction rules with the encoder and are internal to the codec.

## Layout

Integers are unsigned and little-endian except for the binary range code.
The fields below appear in the listed order without padding.

| Field | Bytes | Valid values |
| --- | ---: | --- |
| Magic | 2 | ASCII `NF`, hex `4e 46` |
| Width, height | 2 each | Must match the enclosing dimensions |
| Mask flag | 1 | 0 direct, 1 masked |
| High value H | 1 | 0 disabled, or 128 through 255 if masked |
| Mask length | 4 if masked | At least 5, counts only the following section |
| Binary range code | Mask length if masked | Block and pixel decisions below |
| Number K of rANS models | 1 | 1 through 32 |
| Context map | 36 to 288 | Runs covering exactly 288 contexts |
| Models | Variable | K token distributions |
| Initial rANS state | 4 | At least 65,536 |
| rANS refill words | 2 each | Consumed in forward byte order |

Reject truncated fields, an odd refill tail, unused bytes in either entropy
section, invalid final states or any field outside its specified range. For
N pixels, reject lengths outside `53 .. 2422 + 12*N` bytes. The fixed upper
bound covers 12 header bytes, 5 initial range bytes, 1 count, 288 runs,
32 models of at most 66 bytes and a 4-byte rANS state. Each block and pixel
has at most two binary decisions with at most two refill bytes apiece. There
are at most N blocks. Each residual uses at most two 16-bit refills.
The enclosing KNA1 profile also limits NF to 2N + 65536 bytes. Check
both limits before allocating the mask when parsing that profile.

The enclosing KNA1 integrity check is still necessary. Changing a high value,
for example, can yield another structurally valid stream. Valid streams for
the same plane need not be unique.

## Class mask

Class 0 means transparent, class 2 means H, and class 1 requires a residual.
Class 2 exists only when H is enabled. In direct mode all in-bounds pixels and
blocks have class 1. In both modes pixels and blocks outside the image have
class 0 and zero alpha. Process all scans left to right, then top to bottom.
Compass letters denote unit steps from the current sample. For example, NEE
means one row up and two columns right.

In masked mode, decode the grid of 8 by 8 blocks first. Clip the last row
and column to the real dimensions. For a block, set `k = 3*W + N` using
adjacent block classes. Test class 0 with model k. On a miss, if H is enabled,
test class 2 with model `k + 9`. All 18 models start with probability 2048.
A block that misses all tests is class 1. Otherwise fill the entire block
with its successful class and alpha.

Next scan the pixels of class-1 blocks in **image raster order**. Test class 0
then class 2 when H is enabled, reversing these tests if both W and N have
class 2. Stop at the first hit. A miss on every test gives class 1. Store class
and any known alpha. Each test of class v uses a 15-bit index into a separate
bank of 32,768 binary models.

| Bit positions, low first | Set each bit when |
| --- | --- |
| 0 through 10 | W, WW, WWW, N, NW, NE, NWW, NEE, NN, NNW, NNE respectively equal v |
| 11 through 13 | W, N, NE respectively equal `2 - v` |
| 14 | v is 2 |

Initialize each model's probability from `[136, 896, 2048, 3200, 3960]`,
indexed by the number of set bits among 0, 3, 4 and 5.

### Binary range decisions

Start range R at `2^32 - 1`. Read the first five section bytes as one
big-endian integer C. Require the leading byte to be zero and `C < R`.
Every model starts with use count zero. For each decision, take the selected
model's probability p and compute `B = floor(R / 4096) * p`.

1. A hit means `C < B`. Set `R = B` on a hit. On a miss subtract B from both
   C and R.
2. If the new R is below `2^24`, shift once by replacing R with `256*R` and
   C with `256*C + nextByte`. Shift a second time only if R after the first
   shift is below 4096. This guarantees a positive split at the next decision.
3. Choose divisor d from the **previous** use count. It is 2 below 2 uses,
   4 below 5, 8 below 10, and 32 thereafter. Add `floor((4096-p)/d)` to p
   on a hit or subtract `floor(p/d)` on a miss. Increment the use count,
   which may saturate at 10.

After all class decisions, require C to equal zero and the section to end
exactly at the current cursor.

## Residual entropy code

Expand each map byte b to `1 + floor(b/32)` copies of model index `b mod 32`.
Every index must be below K. Stop at 288 entries and reject an overrun.

Each model starts with a nonzero 32-bit bitmap of tokens 0 through 31.
Process set bits in increasing token order, allocating adjacent slots starting
at zero in a 4096-slot table. For each token except the last, read one byte a.
For `a < 128` its frequency is `1 + a`. Otherwise read a **nonzero** byte b
and use `1 + (a mod 128) + 128*b`. Each explicit frequency must be less than
the remaining slots. Assign the last token all remaining slots.

After the models, read the initial unsigned 32-bit state S. For each residual
context, get the selected model from the map, then the token t covering slot
`j = S mod 4096`. Let f be the token's frequency and o its first slot.

1. Replace S with `f * floor(S / 4096) + j - o`. Refill if S is below 65,536
   by setting `S = 65536*S + nextWord`.
2. If t is below 16 the folded value z is t. Otherwise let
   `b = floor(t/4) - 2` and `z = (4 + t mod 4)*2^b + S mod 2^b`.
   Set `S = floor(S / 2^b)`, then apply the same refill rule once.

Require `S = 65536` and exact byte consumption after the last residual,
including when there were no residuals.

## Predicting residuals

All following divisions round down, including negative values. Predictions
P and running means use units of 1/16 alpha. The residual alphabet V is the
increasing list from 0 through 255, excluding 0 and any enabled H in masked
mode. Let L be the last zero-based index of V.

Start bias at zero. Maintain one mean and use count per edge pattern, all
initially zero. Store prediction errors and pattern keys in two zero-filled
rows indexed by row parity, with zero padding on either side. **Do not clear
these rows between scans of the same parity.** Skip whole class-0 or class-2
blocks without changing either row. For a class-0 or class-2 pixel inside a
class-1 block, set its error to zero and leave its pattern untouched. All
other pixels consume one residual each.

For the current pixel, compute `M = median(W, N, W+N-NW)` from **alpha**
samples. The edge number E is 1 if any cardinal neighbor has class 0 plus 2 if
any has class 2. Use the complete class mask, including east and south.

### Interior pixels, E = 0

Let D be the range (maximum minus minimum) of W, N, NW and NE alpha samples.
Compute `F = 4*(W+N) + 2*(NW+NE) + WW + NN + NNW + NNE`. When D exceeds 6,
set `P = 16*M`. Otherwise use `P = (3*F + 16*M)/4` if bias is nonnegative,
or `P = (F + 48*M)/4` if negative. Leave the pattern slot unchanged.

### Edge pixels, E > 0

Write the pattern key as eight base-3 class digits W, east, N, S, NW, NE,
SW and SE, most significant first. Store it in the current pattern slot.
Consider neighbors W, N, NW and NE in that order, only if they have class 1.
Their cost is zero if their stored pattern equals this key. Otherwise count
how many of their four cardinal classes differ from this pixel's corresponding
cardinal classes. Select minimum cost, breaking ties in scan-list order.

Let A be the winner's alpha and B initially equal A. If no candidate exists,
use cost 5 and `A = B = M`. For cost at most 1, if the pixel two steps along
the winning direction has class 1, replace B with `2*A` minus its alpha,
clipped to the range 1 through 254.

If this pattern has prior uses, let Q be its running mean. Otherwise Q is
32 for E = 1, `16*(H-2)` for E = 2 or `16*M` for E = 3.

| Cost | P with prior uses | P without prior uses |
| --- | --- | --- |
| 0 | `10*A + 6*B` | `10*A + 6*B` |
| 1 | `(32*A + 16*B + Q)/4` | `8*(A+B)` |
| 2 | `(80*A + 3*Q)/8` | `16*A` |
| 3 or more | Q | Q |

### Context, folded value and updates

Round `r = (P+8)/16` and clip to 0 through 255. Let c be the greatest index
with `V[c] <= r`, defaulting to zero. Set `d = P - 16*V[c]` and
`m = min(c, L-c)`. Define `bucket(x, thresholds)` as the number of thresholds
less than or equal to x. Brackets around a comparison mean 1 for true and 0
for false.

* For E = 0 use `kind = 2*(3*[r>0] + bucket(D,[1,3])) + [abs(d)>=3]`.
* For E > 0 use match 0 for zero cost, 1 for cost 1 or 2, otherwise 2 with
  prior pattern uses or 3 without. Set
  `kind = 12 + 3*(4*(E-1) + match) + bucket(m,[3,15])`.

Using the error rows, compute `e = max(W, N, (NW+NE)/2)`. Decode z using
context `6*kind + bucket(e,[1,2,5,16,48])`. Reject `z > L`.

* If `z > 2*m`, set u to z when `c = m`, otherwise to `L-z`.
* Otherwise let `step = (z+1)/2`. Add step to c when z is odd and d is
  nonnegative, or z is even and d is negative. Subtract it in all other cases.

Output `v = V[u]` and store error `abs(u-c)`. For an interior pixel set
`bias = floor(7*bias/8) + abs(16*v-16*M) - abs(16*v-F)`. For an edge pixel
initialize an unused mean to `16*v`. Otherwise add `floor((16*v-Q)/b)` to Q,
where b is 2 for one previous use, 4 for two through four, and 8 thereafter.
Increment that pattern's use count, which may saturate at 8.

## Conformance

A direct 1 by 1 plane with alpha 2 can be encoded as hex
`4e4601000100000001`, 36 copies of `e0`, then `0100000000000100`.
The top-left transparent border predicts 2. The single model has only token 0
with frequency 4096, leaving the initial state unchanged.

Run `node --test web/test/alpha-mask.test.mjs` from the repository root.
The suite includes hand-built streams, a fixed mixed-block vector, exact
round trips and malformed input cases. Encoder model fitting and the choice
of direct versus masked mode are outside the decoding contract.
