# Do response savings survive TLS and HTTP/2 overhead?

Separate follow-up to the [public Kodak 24 study](../open/PROTOCOL.md).
While the main study measures compressed HTTP response bodies, this
follow-up counts opaque encrypted bytes on real loopback TCP streams
carrying HTTP/2 over TLS — including the TLS handshake, certificate,
request headers, response framing, flow control, scripts, and all page
traffic in both directions. It excludes DNS, IP/TCP headers,
retransmissions, radio overhead, and final connection teardown.

## Fixed comparisons

Each of the 24 Kodak photos is tested with four-band KNL4 (`cached`)
against the smallest of 11 lossless AVIF encodes, 2 × 2 reversible tiled
AVIF, the smaller of two lossless WebP encodes, and the smaller of JPEG XL
efforts 9 and 10. Two additional labels (`copy` and `again`) repeat the
smallest AVIF and Kino pages in fresh browsers to verify meter stability.

Each treatment uses a new Chromium process, empty cache, fresh loopback
port, and the 12 Mbit/s / 50 ms RTT profile, followed by one immediate
return in a second tab of the same browser context: 168 fresh launches,
336 navigations total, in deterministic digest order ([design.mjs](design.mjs)).

## Results on Kodak 24

On first visits, Kino KNL4 exchanged **9,823,459 encrypted bytes**
against **12,060,844** for the smallest lossless AVIF (**−18.55%**,
95% bootstrap interval 17.88%–19.27%), **11,369,050** for lossless WebP
(**−13.59%**), and **10,304,438** for JPEG XL e9/e10 (**−4.67%**).
Kino used fewer encrypted bytes on **24 of 24** first visits against
every native control. Immediate return visits used **21,533 B** for Kino
versus **7,500 B** for AVIF/WebP and **7,470 B** for JPEG XL because Kino
HTML carries slightly more inline bootstrap markup.

| Format (24 Kodak photos) | Body B | Upload B | Download B | TLS Total B | Return TLS B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kino KNL4 | 9,663,057 | 63,709 | 9,759,750 | 9,823,459 | 21,533 |
| JPEG XL (e9/e10) | 10,145,408 | 63,015 | 10,241,423 | 10,304,438 | 7,470 |
| WebP lossless | 11,208,346 | 62,596 | 11,306,454 | 11,369,050 | 7,500 |
| Smallest AVIF | 11,898,501 | 62,947 | 11,997,897 | 12,060,844 | 7,500 |
| Tiled AVIF | 11,961,377 | 62,952 | 12,060,844 | 12,123,796 | 7,500 |

## Reproduce offline

Run from the repository root with Node 24 and Python 3.12:

```sh
D=benchmarks/web
node --test "$D/wire/counter.test.mjs"
node "$D/wire/report.mjs" "$D/evidence/wire-kodak.json.br"
python3 -B -I -S "$D/scorecard/check_wire.py"
```

For a fresh collection on your own machine, first prepare `$WORK` with
the [Kodak guide](../open/README.md), then run:

```sh
node "$D/wire/collect.mjs" pilot kodak "$WORK" "$WORK/check.jsonl" "$WORK/check.br" "$WORK/preflight.json.br"
node "$D/wire/collect.mjs" collect kodak "$WORK" "$WORK/tcp.jsonl" "$WORK/tcp.br" "$WORK/preflight.json.br"
node "$D/wire/report.mjs" "$WORK/tcp.br" "$WORK/preflight.json.br"
```
