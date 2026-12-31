# Encoding Kino images

For exact 8-bit images beyond a palette, or to repack a static WebP with
alpha, see [encoding and delivering an exact web asset](WEB_ASSETS.md).
Those profiles have separate Node entry points.

Run commands from the repository root. Start with an 8-bit sRGB PNG.
Build the [Rust CLI](../crates/kino-cli/) with stable Rust and Cargo.

```sh
cargo build --locked --profile release-fast -p kino-cli
```

## Icons, diagrams and screenshots

The palette encoder runs on the CPU without Python. It preserves up to 256
distinct RGBA colors exactly. For images with more colors it quantizes the
palette and reports the error in the output JSON.

```sh
./target/release-fast/kino encode-flat screenshot.png screenshot.kino --max-colors 256
./target/release-fast/kino decode screenshot.kino roundtrip.png
```

## Photographs

Use Python 3.12 in a virtual environment. The requirements also include
Numba for faster palette coding and Modal for optional cloud jobs.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r trainer/requirements.txt
python -m trainer.train photo.png photo.kino --lam 0.0018 --steps 1200 --rdoq perceptual --bcn
./target/release-fast/kino verify photo.kino
./target/release-fast/kino decode photo.kino preview.png --stage 1
./target/release-fast/kino decode photo.kino final.png
```

The trainer fits a model to each photograph. A larger `--lam` favors smaller
files. The default profile is U2+ below 0.5 megapixels and U3+ above that
threshold. Images with up to 256 colors use the palette path. Other images
with transparency get a separate alpha plane.

Use `--device cpu`, `--device cuda` or `--device mps` to select a device.
Run `python -m trainer.train --help` for the full set of options.

## Local acceleration

Build the release-fast CLI from the same commit as the trainer. The native
packer accepts opaque and alpha photos. It verifies source symbols, clean
termination and single-thread versus multithread decode. The default trainer
also checks the result with the independent Python decoder. Palette images
keep their existing lossless path.

```bash
cargo build --locked --profile release-fast -p kino-cli
python -m trainer.train photo.png photo.kino --native-cli target/release-fast/kino --quiet
python -m trainer.test_smoke
```

On Apple Silicon, use Xcode's Metal toolchain and a PyTorch build with
`torch.mps.load_metallib` (tested with 2.14.1). Rebuild and revalidate after
changing machines, the trainer, or the toolchain. The check runs local GPU
work. No cloud account is required.

```bash
bash trainer/build_metal.sh
python -m trainer.check_metal --cli target/release-fast/kino --report benchmark.json
python -m trainer.train photo.png photo.kino --device mps --metal --native-cli target/release-fast/kino --profile u3+max --lam 0.0018 --psy-train 1 --steps 1200 --bcn-rounds 3 --quiet
```

The check compares outputs and gradients against the reference, then measures
the existing and tiled perceptual loss in alternating order. The tiled path
keeps four statistics in 18 KiB of threadgroup memory and recomputes them in
reverse. It must match on five shapes and achieve a median speed ratio of at
least 1.05 on both 320 × 457 and 1280 × 720 inputs. The separate quantization
check requires identical grids and weights. Local decisions live in
`trainer/fit.json`. These measurements cover individual operations.

For an experimental candidate, add `--bounded` and set `--steps 640`. This
uses six perceptual sweeps with shared curvature instead of Newton refits
and rate steering. It can trade compression or quality for speed. It rejects
explicit byte and score targets. Check actual size and decoded quality against
the full recipe before adoption. The regular recipe treats `--max-bytes` as
a search budget. Verify the packed length if delivery needs a strict limit.

Batch clients can call `trainer.photo.train_photo` in a fresh subprocess with
a private output directory per immutable input and recipe. It checkpoints
the fit for interrupted runs. Keep reference and accelerated jobs separate.

## Optional cloud encoding

The [Modal runner](../trainer/modal_app.py) sends your image to the signed-in
Modal workspace and incurs GPU charges. Only use it with images you can
share with that service. The local commands above need no Modal account.

```sh
modal run trainer/modal_app.py::encode photo.png photo.kino --gpu H100 --profile u3+ --lam 0.0018
```
