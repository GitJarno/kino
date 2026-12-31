# Reproducing Kino's public web benchmarks

All web delivery benchmarks in this repository use **100% public, independently
downloadable photography** with zero withheld images and zero proprietary site
dependencies.

## Included studies

1. **[Kodak 24 lossless web delivery](evidence/KODAK.md)** ([protocol](open/PROTOCOL.md), [replication guide](open/README.md))
   - 24 original Kodak PNGs (`768×512` / `512×768`), 384 preflight checks, 1,440 timed Chromium 156 visits across `1.6`, `12`, and `80 Mbit/s` (cold & repeat), and 24 byte-reproduced JPEG XL effort-10 receipts.
2. **[Kodak 24 encrypted TLS stream metering](wire/README.md)**
   - 336 real loopback HTTP/2-over-TLS navigations counting both upload and download bytes (including TLS handshake, framing, HTML, and the 7,969-byte Kino decoder), plus duplicate calibration controls (`copy` and `again`).
3. **[GB82 25 CC0 generalization & Firefox 156 pixel-exactness](evidence/GB82.md)**
   - 25 CC0 public-domain photographs (`576×576`, zero tuning) + 10 CC0 screen-content PNGs comparing Kino KNL3/KNL1 against PNG, AVIF, WebP, and JPEG XL, with full cross-engine exactness checks in Firefox 156.

## Offline verification (Node 24 + Python 3.12, zero installs)

Run from the repository root:

```sh
# Verify README.md numbers against all pinned public archives
node benchmarks/web/review.mjs
node --test benchmarks/web/scorecard/review.test.mjs

# Audit Kodak 24 timing, transfer bills, and JXL effort-10 hashes
node benchmarks/web/open/audit.mjs benchmarks/web/evidence/kodak-preflight.json.br benchmarks/web/evidence/kodak.json.br > /dev/null
node benchmarks/web/scorecard/repeat-jxl.mjs check benchmarks/web/evidence/jxl-ten.json
python3 -B -I -S benchmarks/web/scorecard/check_kodak.py

# Audit Kodak 24 encrypted TLS bills and kodak-traffic.csv
node benchmarks/web/wire/report.mjs benchmarks/web/evidence/wire-kodak.json.br > /dev/null
python3 -B -I -S benchmarks/web/scorecard/check_wire.py

# Audit GB82 25 CC0 savings and Firefox 156 pixel-exactness
node benchmarks/web/scorecard/gb82.mjs

# Run all public benchmark unit & isolation tests
node --test benchmarks/web/open/*.test.mjs benchmarks/web/wire/counter.test.mjs benchmarks/web/{stats,alpha-reference}.test.mjs
```

## Fresh measurements on your own machine

Follow [open/README.md](open/README.md) to install the optional locked toolchain (`benchmarks/web/tools/`) and re-encode either one Kodak image (`node benchmarks/web/open/one.mjs kodim01 "$HOME/kino-one" --fetch`) or the full 24-photo suite.
