"""Trains shared starting weights on a folder of pictures (Reptile).

    python -m trainer.meta_init training/ start.pt --lams 0.0008,0.0016,0.0032,0.0064 --keep-out evaluation/
    python -m trainer.train input.png output.kino --init-weights start.pt --steps 400

Each round takes a random crop, trains it briefly from the shared weights the way the encoder will, and moves the shared
weights part of the way to where that crop ended. What they converge to is a point from which any similar picture is a
few hundred steps away. One set is kept per rate; the encoder picks the nearest.

Training and evaluation pictures must not overlap, or results measured with the weights mean nothing. --keep-out names
the evaluation pictures: the script refuses to start if one of them, or a resized or recompressed copy, is in the
training folder. The checkpoint also records digests of what it was trained on.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .optimize import State
from .psy import Terms
from .spec_codec import PROFILES, Config
from .train import Options, Recipe, fit, load_pixels, load_start, make_config, pick_device, save_start

SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".avif"}


def pictures(folder: str | Path) -> list[Path]:
    root = Path(folder)
    found = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in SUFFIXES)
    if not found:
        raise SystemExit(f"no pictures in {folder}")
    return found


def fingerprint(rgb: np.ndarray) -> tuple[str, np.ndarray]:
    """(digest of the pixels, 256 gradient signs that survive scaling and recompression)"""
    from PIL import Image

    grey = np.asarray(Image.fromarray(rgb).convert("L").resize((17, 17), Image.Resampling.BOX), np.int16)
    return hashlib.sha256(np.array(rgb.shape).tobytes() + rgb.tobytes()).hexdigest(), np.concatenate(
        (np.diff(grey, axis=1)[:16].ravel(), np.diff(grey, axis=0)[:, :16].ravel())
    ) > 0


def check_separate(train: dict[str, tuple], held: dict[str, tuple], limit: int = 40):
    """Stops when a picture appears in both sets. Unrelated pictures differ in about 256 of the 512 signs."""
    clash = [
        f"{a} = {b}"
        for a, (da, sa) in train.items()
        for b, (db, sb) in held.items()
        if da == db or int((sa != sb).sum()) <= limit
    ]
    if clash:
        raise SystemExit("training and evaluation pictures overlap:\n  " + "\n  ".join(clash))


def random_crop(images: list[np.ndarray], size: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """A crop of [height, width] from a random picture, mirrored half of the time. Favours the busier of two places."""
    a, (h, w) = images[rng.integers(len(images))], size
    if a.shape[0] < h or a.shape[1] < w:
        raise ValueError(f"a {a.shape[1]} x {a.shape[0]} picture is smaller than the {w} x {h} crop")
    spots = [(rng.integers(a.shape[0] - h + 1), rng.integers(a.shape[1] - w + 1)) for _ in range(2)]
    y, x = max(spots, key=lambda s: a[s[0] : s[0] + h : 4, s[1] : s[1] + w : 4].std())
    crop = a[y : y + h, x : x + w]
    return (crop[:, ::-1] if rng.random() < 0.5 else crop).copy()


def train_rate(
    images: list[np.ndarray],
    cfg: Config,
    lam: float,
    rounds: int,
    steps: int,
    outer: float = 0.5,
    seed: int = 0,
    device: str = "auto",
    start: dict | None = None,
    log=None,
) -> dict:
    """Shared weights for one rate: {"net": {...}, "ctx": {...}}."""
    dev, rng = pick_device(device), np.random.default_rng(seed)
    recipe = Recipe(
        steps=steps, freeze_noise=1.0, freeze_latents=1.0
    )  # the noisy stage only: rounding is the encoder's job
    shared, st, clock = start, None, time.perf_counter()
    torch.manual_seed(seed)
    for i in range(rounds):
        crop = random_crop(images, (cfg.height, cfg.width), rng)
        target = torch.from_numpy(crop.astype(np.float32) / 255).permute(2, 0, 1)[None].contiguous().to(dev)
        st = State(cfg, target, lam, Terms(), seed=seed, init=shared, like=st)
        shared = shared or st.weights()
        fit(st, recipe)
        pace = outer * (1 - 0.9 * i / max(rounds - 1, 1))
        new = st.weights()
        shared = {part: {k: v + pace * (new[part][k] - v) for k, v in shared[part].items()} for part in shared}
        if log and (i % log == 0 or i + 1 == rounds):
            result = f"J {st.objective()['j']:.5f} after {steps} steps, {time.perf_counter() - clock:.0f} s"
            print(f"lambda {lam:g} round {i + 1}/{rounds}: {result}", file=sys.stderr, flush=True)
    return shared


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m trainer.meta_init",
        description="Train shared starting weights",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("images", help="folder of training pictures")
    ap.add_argument("output", help="checkpoint to write (.pt)")
    ap.add_argument(
        "--keep-out",
        action="append",
        default=[],
        help="folder or file of evaluation pictures that must not be trained on (repeatable)",
    )
    ap.add_argument("--profile", choices=tuple(PROFILES), default="u3+")
    ap.add_argument("--lams", default="0.0008,0.0016,0.0032,0.0064", help="rates to train, comma separated")
    ap.add_argument("--rounds", type=int, default=200, help="crops per rate")
    ap.add_argument("--steps", type=int, default=200, help="training steps per crop")
    ap.add_argument(
        "--crop", default="1024x768", help="width x height; at least 768 on one side covers all eight scales"
    )
    ap.add_argument(
        "--outer-lr", type=float, default=0.5, help="share of the way moved per round, falling to a tenth of it"
    )
    ap.add_argument("--resume", default="", help="continue from this checkpoint")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if not a.keep_out:
        print("warning: no --keep-out given, so overlap with evaluation pictures is not checked", file=sys.stderr)
    read = lambda paths: {str(p): load_pixels(p)[0][..., :3] for p in paths}
    images = read(pictures(a.images))
    prints = {k: fingerprint(v) for k, v in images.items()}
    check_separate(prints, {k: fingerprint(v) for folder in a.keep_out for k, v in read(pictures(folder)).items()})
    w, h = (int(v) for v in a.crop.lower().split("x"))
    cfg, rates = make_config(w, h, Options(profile=a.profile)), []
    for lam in (float(v) for v in a.lams.split(",")):
        start = load_start(a.resume, cfg, lam) if a.resume else None
        rates.append(
            (
                lam,
                train_rate(
                    list(images.values()),
                    cfg,
                    lam,
                    a.rounds,
                    a.steps,
                    a.outer_lr,
                    a.seed,
                    a.device,
                    start,
                    max(1, a.rounds // 20),
                ),
            )
        )
        save_start(
            a.output, cfg, rates, [digest for digest, _ in prints.values()]
        )  # after every rate, so a stopped run keeps what it has
    return 0


if __name__ == "__main__":
    sys.exit(main())
