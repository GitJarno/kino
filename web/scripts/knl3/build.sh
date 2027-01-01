#!/bin/bash
# Build the general KNL3 kernels and the opaque KNL4 kernel.
# The static page packer inlines exactly one decoder per profile.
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
for tool in decode encode opaque; do
  flags=
  source=knl3-fast.c
  if [ "$tool" = opaque ]; then flags=-DKNL4_OPAQUE; fi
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
// Brotli can preserve repeating byte sequences at every offset with hex.
for (const [profile, tool] of [["knl3", "decode"], ["knl4", "opaque"]]) {
  const bytes = read(path + "/" + tool + ".wasm");
  write("../../src/" + profile + "-kernel.js",
    '// Generated from web/scripts/knl3/knl3-fast.c by build.sh.\nexport default "' + bytes.toString("hex") + '";\n');
}
write("encode.wasm",read(path+'/encode.wasm'));
JS
