# A public test of exact image delivery

This experiment asks whether the previously measured savings carry to
a different, independently downloadable collection. It does not replace
any [venue decision](../paint/PROTOCOL.md). There are no private inputs,
site assets or application code. The only preliminary work on these
photographs was source verification and a feasibility check that the
installed JPEG XL encoder accepts effort 10 on the first PNG. No Kino
or competing size or navigation comparison informed the design.

## Fixed inputs and choices

Use all 24 originals from the [Kodak Lossless True Color Image Suite](https://r0k.us/graphics/kodak/),
in numbered order. [Pin](kodak.json) each PNG and its 8-bit RGBA digest.
Keep the native 768 × 512 or 512 × 768 dimensions and require opaque
color. No cropping, scaling, alpha composition, denoising, content
selection or substitutions. The photographs are obtained separately
by the person running the experiment. No redistribution of those images
or of encoded copies in this repository.

Use the current four-band KNL4 profile with one per-image, 16,000-step
fit from seed zero and the ordinary public-cache, preload-on-miss
loader. No cross-image training. Repack once, including all model bytes.
For each photo, take the smallest AVIF of the same 11 lossless settings
as in the [venue experiment](../paint/PROTOCOL.md#inputs-and-comparison-arms).
Also time the reversible-color 2 × 2 tiled AVIF, even if it is the same
file. Include Sharp effort 6 and cwebp -z 9 for WebP, and cjxl distance
zero at efforts 9 **and 10**. Keep the smaller of each pair. The source
and two extra PNG compression settings are size references. Use raw file
bytes to select within codec, with filename as the tie-break. Verify
every encoded candidate against the signed-off RGBA input before
selection. Keep all measurements. A missing photo or failed comparison
prevents a positive decision. The baseline is the strongest of these
settings by the stated rule, not a limit on native encoders.

## Cost and paint

All five arms use the same local, immutable media responses and a
no-store Brotli HTML document. Use a single visible photograph at
natural size and DPR 1, with no animation, competing images, external
requests or application hydration. Native images are eager and
high priority. Charge the real browser bundles, compressed markup,
all actual HTTP response bodies and any duplicated or fallback
traffic. Separately report image-only bytes. Do not equate body bytes
with TCP, HTTP headers, TLS overhead, server storage or encode time.

Two independently shuffled passes use matched rows of the 24 photos
at each of 1.6 Mbit/s with 150 ms latency, 12 with 50 ms, and 80 with
20 ms. Randomize all five arms within each row by a fixed digest and
reverse their order on pass two. Each arm gets a fresh Chromium process
and one additional return navigation in the same context. Record each
visit and host conditions. No discretionary exclusions or replacement
runs. The first visit is primary. A return must be reported separately.
A system or collector failure stops the decision, with the original
records retained. Smoke tests, PNG qualification and timing pilots
are excluded.

Require matching decoded RGBA, matching final screenshot to the
independently rendered PNG, two stable captures per visit and complete
response accounting. Measure the element's first reported render time
and final LCP attribution. A photograph that fails to paint, an LCP
mismatch or a missing measurement cannot count as a win. These browser
clocks are distinct from the off-clock final equality check. The
headline time is the nearest-rank p75, accompanied by p50 and p90.
Show the first-visit mean body totals across photos and per-photo
deltas. Use ratios of totals for byte savings and ratios of marginal
percentiles for speed. Ties count as zero improvement.

## Decision fixed before encoding

* Primary transfer comparisons are KNL4 against the selected AVIF and
  WebP. Call a reduction material for a comparison only with at least
  5% aggregate savings, a reduction on at least 18 of 24 individual
  photos and a simultaneous upper confidence bound for the byte ratio
  below 0.95. Give JPEG XL the same test. Report the tiled alternative
  too. Use one sample per photo for bytes after proving identical bills
  across passes and links.
* The primary speed test is first-visit p75 at 12 Mbit/s against both
  AVIF choices and WebP. Require the upper bound below 0.95, plus
  p50 below parity and p90 at most 1.05 times the control on that link.
  Report JPEG XL by the same rule. A broad first-visit speed claim
  requires every comparison on all three links. Show every repeat and
  every failure. A faster p75 alone cannot confer a win.
* Use 60,000 paired bootstraps of the 24 photo IDs, retaining both passes
  together. One-sided percentile upper bounds use the nearest rank at
  1 − 0.05/28 across four byte ratios and 24 speed ratios (four controls
  × three links × two visit classes). Report nominal intervals as
  descriptive. The fixed, small sample and a single actively used
  laptop limit generalization. These bounds describe sensitivity to
  photo sampling, including its limitations with discrete times. They
  do not represent a random sample of people or devices.

Archive raw opt-in package bills, encoder provenance, timing visits,
schedule, hashes, browser identity and invalidity reasons. A published
audit should run without fetching the photos or any site code.
