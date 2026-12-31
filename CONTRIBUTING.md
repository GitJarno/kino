# Contributing to Kino

For bugs, include the command or API call, commit, platform, and expected
output. A small synthetic image helps others reproduce the problem.
Follow the [security policy](SECURITY.md) for sensitive reports.

For changes to any bitstream, describe the compatibility impact and update
the [specification](SPEC.md) (or the [profile-specific spec](README.md#profiles))
and [conformance vectors](tests/vectors/) together. Explain any changed
pixels or bytes. For performance claims, report the hardware, input sizes,
settings, and baseline — and separate encoding time, decoding time, and
network delivery.

## Run the checks

Run these commands from the repository root with stable Rust, Node.js 24,
and Python 3.12. All offline checks use built-in modules only. Optional
encoder and photo-packaging commands use the
[locked toolchain](benchmarks/web/open/README.md#tools-for-fresh-measurements).

```sh
cargo test --workspace --locked
cargo build --locked --profile release-fast -p kino-cli
npm --prefix web run test:unit
node crates/kino-wasm/tests/smoke.mjs
node benchmarks/web/review.mjs
node --test benchmarks/web/scorecard/review.test.mjs
node --test benchmarks/web/open/*.test.mjs benchmarks/web/wire/counter.test.mjs benchmarks/web/{stats,alpha-reference}.test.mjs
python3 -B -I -S benchmarks/web/scorecard/check_kodak.py
python3 -B -I -S benchmarks/web/scorecard/check_wire.py
node benchmarks/web/scorecard/gb82.mjs
```

To test a fresh KNP3 WebAssembly decoder without replacing the bundled file:

```sh
rustup target add wasm32-unknown-unknown
cargo build --locked --release -p kino-wasm --target wasm32-unknown-unknown
node crates/kino-wasm/tests/smoke.mjs target/wasm32-unknown-unknown/release/kino_wasm.wasm
```

The [packaging script](crates/kino-wasm/build.sh) replaces the bundled
binary and uses Binaryen's `wasm-opt` if installed. Review the
[notices](crates/kino-wasm/pkg/THIRD_PARTY_NOTICES.txt) when dependencies
change. Keep `web/LICENSE` identical to the root `LICENSE`.

To test the local browser demo (`KNL4`, `KNL3`, `KNL1`, and `KNP3`), serve
the checkout with `python3 -m http.server 8000 --bind 127.0.0.1` and open
`http://127.0.0.1:8000/web/example.html`. The reference CLI also supports
staged KNP3 output:

```sh
./target/release-fast/kino verify tests/vectors/u3_64x48.kino
./target/release-fast/kino decode tests/vectors/u3_64x48.kino out.png
```

## Check the part you changed

| Area | Command | Requirements |
|---|---|---|
| WebGPU | `npm --prefix web test` | Chrome or Chromium with WebGPU and `shader-f16` (`CHROME_PATH`) |
| KNP3 Encoder | `python -m trainer.test_smoke` | [Python environment](docs/ENCODING.md#photographs) and the built CLI (runs on CPU) |
| KNP3 Archived BD-rates | `python3 benchmarks/check_results.py` | NumPy and Pillow |
| Benchmark tools | `python3 benchmarks/test_bench.py` | [Codec and measurement tools](benchmarks/README.md#tools) |

When making a web-delivery claim, include the complete page cost (HTML +
decoder + image) and a strong native browser control. Keep first visits and
repeats separate, preserve failed or mixed runs, and explain protocol
changes before collecting new measurements. See the
[public Kodak 24 study](benchmarks/web/open/README.md) for a complete
reproducible template.

In your pull request, summarize the change and list the checks you ran.
Only include files you have permission to share. Contributions are covered
by the [Apache License 2.0](LICENSE).
