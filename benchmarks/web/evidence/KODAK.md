# Actual-size photos on a minimal page

This is the [frozen test](../open/PROTOCOL.md) on all 24 original
[Kodak photos](https://r0k.us/graphics/kodak/). Every method receives
the full PNG at
768 × 512 or 512 × 768. No resizing, resampling, automatic crop, prior
photo model or image selection. KNL4 fits each photo independently and
sends the learned parameters with the image.

**Kino passed the transfer test.** Every first visit cost less in
response bodies than every tested native treatment for that photo.
Against the smallest lossless AVIF, the saving was 18.79%. Against
lossless WebP it was 13.79%.

**The combined speed test failed.** At 12 Mbit/s, Kino appeared
before both AVIFs, WebP and JPEG XL on all 48 matched first visits.
Both AVIF comparisons cleared the speed rule. The observed 7.6%
p75 reduction against WebP had an adjusted upper ratio of 0.963.
The rule required a ratio below 0.95 across the uncertainty bound.
WebP led at 80 Mbit/s. The saving against JPEG XL missed the required
margin on both transfer and speed.

## What the visitor receives

Use the smallest byte count among the 11 lossless AVIF settings for
each photo. Also include the reversible 2 × 2 tiled AVIF to challenge
decode speed. Use the smaller of two lossless WebPs and the smaller of
JPEG XL efforts 9 and 10. Every selected image decodes to the exact
PNG samples. Each arm gets its own minimal HTML with the same visible
geometry and one full-size photo, at device pixel ratio 1. Kino pays
for its JavaScript and Wasm decoder every first visit. The file column
excludes those costs. Page bytes include the actual image, markup and
decoder response bodies. This table excludes request and protocol
overhead. Repeat navigation reuses the same browser context.

| 24 photos | Image B | Page B | Mean page B | Return mean B |
| --- | ---: | ---: | ---: | ---: |
| Kino KNL4 | 9,453,292 | 9,663,057 | 402,627 | 771 |
| Smallest AVIF | 11,894,025 | 11,898,501 | 495,771 | 187 |
| Tiled AVIF | 11,956,901 | 11,961,377 | 498,391 | 187 |
| WebP | 11,203,870 | 11,208,346 | 467,014 | 187 |
| JPEG XL | 10,140,962 | 10,145,408 | 422,725 | 185 |

See [per-photo results](kodak-prices.csv) for every bill. The last column
subtracts the corresponding Kino page from each page, in bytes.

Sum one bill per photo after verifying equal bills for each pass and
link. Smaller refers to the count out of 24. The upper bound is for
the ratio of total first-visit response bytes, Kino divided by the
control. A pass requires at least 5% lower total bytes, at least 18
individual wins and an upper bound below 0.95.

| Versus | File saving | Body saving | Smaller files | Smaller pages | Upper | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Smallest AVIF | 20.52% | 18.79% | 24 | 24 | 0.822 | Pass |
| Tiled AVIF | 20.94% | 19.21% | 24 | 24 | 0.820 | Pass |
| WebP | 15.62% | 13.79% | 24 | 24 | 0.873 | Pass |
| JPEG XL | 6.78% | 4.75% | 24 | 24 | 0.960 | Fail |

## When the photograph appears

First-visit time from navigation to the photo's reported render at
12 Mbit/s and 50 ms latency. The photo must also be the final largest
contentful paint. Require the p75 ratio upper bound below 0.95,
p50 below parity and p90 at most 1.05 times the control. Counts compare
the two treatments in each matched block.

| First, 12 Mbit/s | p50 ms | p75 ms | p90 ms | p95 ms | Upper | Earlier / tied / later | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kino KNL4 | 404 | 436 | 472 | 472 | — | — | — |
| Smallest AVIF | 484 | 516 | 552 | 560 | 0.887 | 48 / 0 / 0 | Pass |
| Tiled AVIF | 468 | 500 | 540 | 544 | 0.897 | 48 / 0 / 0 | Pass |
| WebP | 436 | 472 | 504 | 516 | 0.963 | 48 / 0 / 0 | Fail |
| JPEG XL | 424 | 456 | 488 | 492 | 0.982 | 48 / 0 / 0 | Fail |

P75 in milliseconds on all three links. The 1.6 Mbit/s link has 150 ms
latency. The 80 Mbit/s link has 20 ms. Times on the other links and
returns cannot substitute for the primary first-visit result.

| Visit, Mbit/s | Kino KNL4 | Smallest AVIF | Tiled AVIF | WebP | JPEG XL |
| --- | ---: | ---: | ---: | ---: | ---: |
| cold, 1.6 | 2556 | 3032 | 3020 | 2828 | 2648 |
| repeat, 1.6 | 188 | 216 | 204 | 192 | 208 |
| cold, 12 | 436 | 516 | 500 | 472 | 456 |
| repeat, 12 | 88 | 104 | 88 | 84 | 88 |
| cold, 80 | 136 | 152 | 140 | 124 | 140 |
| repeat, 80 | 68 | 68 | 56 | 52 | 56 |

All 144 Kino returns used a verified pixel-cache slot without starting
a decoder worker. The second navigation still needs more HTML than
native delivery. WebP led the 12 and 80 Mbit/s return comparisons.
At 12 Mbit/s, the nominal 95% intervals for first-visit p75 ratios
were 0.843–0.897 against tiled AVIF and 0.897–0.955 against WebP.

## Laptop variation

Split the 48 first visits per arm at 12 Mbit/s into halves by the
one-minute system load recorded before each matched block. Lower
ranged from 10.32 to 17.02 and higher from 17.31 to 46.81.
Also split by pass and by order within the block.
Each entry shows Kino p75 / control p75 in ms, followed by earlier,
tied and later counts. Each comparison retains 24 blocks per half.
These checks describe this laptop, with no exclusions or new decision.

| Split | Smallest AVIF | Tiled AVIF | WebP | JPEG XL |
| --- | ---: | ---: | ---: | ---: |
| Lower load | 420 / 512 (24/0/0) | 420 / 492 (24/0/0) | 420 / 468 (24/0/0) | 420 / 448 (24/0/0) |
| Higher load | 436 / 516 (24/0/0) | 436 / 500 (24/0/0) | 436 / 472 (24/0/0) | 436 / 456 (24/0/0) |
| First pass | 436 / 516 (24/0/0) | 436 / 500 (24/0/0) | 436 / 468 (24/0/0) | 436 / 452 (24/0/0) |
| Second pass | 436 / 520 (24/0/0) | 436 / 500 (24/0/0) | 436 / 476 (24/0/0) | 436 / 456 (24/0/0) |
| Kino earlier in order | 436 / 516 (24/0/0) | 436 / 500 (24/0/0) | 436 / 468 (24/0/0) | 436 / 452 (24/0/0) |
| Kino later in order | 436 / 516 (24/0/0) | 436 / 500 (24/0/0) | 436 / 472 (24/0/0) | 436 / 456 (24/0/0) |

## Encoder work

Milliseconds per input during preparation. Native totals sum encoding
times across the candidates for one format. The Kino total includes
fitting, coding, verification and repacking. These elapsed times include
other work on the host. They do not rank encoder speed.

| Encoder work | p50 ms | p75 ms | p90 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Kino fit only | 25714.4 | 27372 | 33212.7 | 35365.4 |
| Kino total | 28733.8 | 31327.5 | 38157.1 | 38294.6 |
| AVIF search | 194598.7 | 228871.9 | 266705.9 | 267640 |
| WebP search | 6476.5 | 7987.6 | 8975.9 | 10764.5 |
| JPEG XL search | 13006.7 | 15537.7 | 18076.2 | 18419.1 |

For scale, the median single Sharp effort-6 WebP encode took 353 ms.
Kino needed a median 25.7 seconds for fitting alone and 28.7 seconds
across all steps. These costs favor preparing a frequently reused photo
ahead of time. The AVIF search includes 11 different encodes. The
original PNGs totaled 15,394,305 B. The two additional PNG settings
totaled 16,831,251 B and 15,854,847 B.

The extra JPEG XL effort-10 encodes were prepared on the same host as
effort 9. Those early supplementary rows preserve the file and decode
checks. Their records lack a separate tool version string. The
collector now records encoder and decoder versions for fresh runs.
A [separate re-encode](jxl-ten.json) with cjxl and djxl 0.11.1
reproduced all 24 original effort-10 files byte for byte, including
the encoder's explicit effort confirmation and exact RGBA check.
It cannot recover the earlier version strings. None of the new
durations replace those in the study.

## Review and reproduction

The [preflight](kodak-preflight.json.br) covers 384 checks, including
reference PNG visits and delayed AVIF responses. The [timing archive](kodak.json.br)
contains two randomized passes, five arms, three link profiles and two
visits per fresh browser. The second pass reverses the order within
each photo and link. The SHA-256 reference for the full screenshot
and the intrinsic pixel digest are compared separately, after reporting
paint. A visit must yield two stable captures. This checks the final
image. Intermediate frames can differ. Bit equality implies zero squared
error and infinite PSNR relative to this PNG.

All 720 processes closed normally. All pre-launch thermal readings
were nominal. The one-minute system load ranged from 9.15 to 52.04.
The run used Chromium headless shell 156.0.8078.4 with Metal on an
M4 Pro. It is a controlled local replay with simulated link conditions.

Use 60,000 paired resamples of whole photos retaining both passes.
One-sided percentile upper bounds adjust for all 28 comparisons
(four transfer, 24 timing) at a family level of 5%. Nearest-rank
quantiles are taken within each arm before division. With 24 photos
and one host the estimates do not establish population guarantees.

Run from the root with Node 24, then Python 3.12. The second calculation
uses Node for Brotli and for the comparison output. It independently
reconstructs the schedule, all response bills and the statistical
decisions using the Python standard library.

```sh
B=benchmarks/web
node "$B/open/audit.mjs" "$B/evidence/kodak-preflight.json.br" "$B/evidence/kodak.json.br"
node "$B/scorecard/repeat-jxl.mjs" check "$B/evidence/jxl-ten.json"
python3 -B -I -S "$B/scorecard/check_kodak.py"
```

To re-encode and repeat all visits, see the [replication guide](../open/README.md).
The source manifest supplies individual hashes. This repository does
not redistribute the photos.
