#!/bin/sh
# Builds pkg/kino_wasm.wasm and prints its size. Uses wasm-opt (binaryen) if it is installed.
set -eu
cd "$(dirname "$0")/../.."
cargo build -p kino-wasm --release --target wasm32-unknown-unknown
built=${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/kino_wasm.wasm
out=crates/kino-wasm/pkg/kino_wasm.wasm
mkdir -p "$(dirname "$out")"
if command -v wasm-opt >/dev/null; then
    # The features rustc enables by default; none that it does not.
    wasm-opt -O3 --converge --enable-bulk-memory --enable-mutable-globals \
        --enable-nontrapping-float-to-int --enable-sign-ext --enable-multivalue \
        --enable-reference-types "$built" -o "$out"
else
    cp "$built" "$out"
fi
echo "raw: $(wc -c <"$out") bytes"
if command -v brotli >/dev/null; then
    echo "brotli -q 11: $(brotli -q 11 -c "$out" | wc -c) bytes"
fi
