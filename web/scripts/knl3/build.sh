#!/bin/bash
# Build the fixed KNL3 SIMD binaries. The packaged decoder inlines its kernel.
set -eu
here="$(dirname "$0")"
test -d "$here"
cd "$here"
test -f knl3.c && test -f knl3-fast.c
ld="${WASM_LD:-}"
if [ -z "$ld" ]; then
  compiler="${RUSTC:-rustc}"
  arch="$("$compiler" -vV | sed -n 's/^host: //p')"
  ld="$("$compiler" --print sysroot)/lib/rustlib/$arch/bin/rust-lld"
fi
test -x "$ld"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/knl3.XXXXXXXX")"
trap 'rm -rf "$tmp"' EXIT
for tool in decode encode; do
  flags=
  source=knl3-fast.c
  if [ "$tool" = encode ]; then flags=-DENCODER=1; source=knl3.c; fi
  "${CLANG:-clang}" -target wasm32 -msimd128 -ffreestanding -fno-builtin -nostdlib -O3 $flags \
    -c "$source" -o "$tmp/$tool.o"
  flavor=
  if [[ "$ld" == *rust-lld ]]; then flavor="-flavor wasm"; fi
  "$ld" $flavor --no-entry --export=buf --export=out --export=init --export=group --strip-all \
    "$tmp/$tool.o" -o "$tmp/$tool.wasm"
done
test -f ../../src/learned.js
node --input-type=module - "$tmp" <<'JS'
import {readFileSync as read, writeFileSync as write} from 'node:fs';
const path=process.argv[2];
const binary=read(path+'/decode.wasm');
// Brotli can preserve repeating byte sequences at every offset with hex.
write("../../src/knl3-kernel.js",'// Generated from web/scripts/knl3/knl3-fast.c by build.sh.\nexport default "' + binary.toString("hex") + '";\n');
write("encode.wasm",read(path+'/encode.wasm'));
JS
