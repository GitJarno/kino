#!/bin/bash
# Build the pinned source in this checkout. Only a fresh validation can opt in.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d ./metal-build.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
xcrun -sdk macosx metal -fno-fast-math -O3 -c metrics.metal -o "$tmp/metrics.air"
xcrun -sdk macosx metallib "$tmp/metrics.air" -o "$tmp/metrics.metallib"
rm -f fit.json
mv "$tmp/metrics.metallib" metrics.metallib
