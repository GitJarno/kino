"""The encoder on Modal GPUs: single pictures, rate sweeps and shared starting weights, in parallel.

    modal run trainer/modal_app.py::encode photo.png photo.kino --gpu L40S --profile u3+ --lam 0.0016
    modal run trainer/modal_app.py::sweep pictures/ out/ --lams 0.0008,0.0016,0.0032 --parallel 4 --steps 1200
    modal run trainer/modal_app.py::meta training/ start.pt --keep-out evaluation/ --lams 0.0008,0.0016 --rounds 200

Options that `encode` and `sweep` do not know go to trainer.train unchanged. Jobs run in whatever workspace the Modal
command line is logged in to; nothing here names one. The caller needs only the `modal` package.

Every job reports its own seconds and an estimated price, and each run prints the total. The estimate covers the
function, the imports before it and the idle window after it, at the list prices below. The Modal dashboard has the
billed amount.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import modal

_LOADED = time.time()
_jobs_seen = 0

HERE = Path(__file__).resolve().parent
CORES, MEMORY_MIB, IDLE_SECONDS = 8.0, 16384, 2
GPU_USD_PER_SECOND = {"H100": 0.001192, "L40S": 0.000553}  # list prices when this was written; --gpu-usd overrides them
HOST_USD_PER_SECOND = CORES * 0.0000131 + MEMORY_MIB / 1024 * 0.00000222

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(HERE / "requirements.txt"))
    .env({"NUMBA_CACHE_DIR": "/tmp/numba", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(str(HERE), "/root/trainer", ignore=["**/__pycache__/**", "*.pt", "*.kino", "*.png"])
)
app = modal.App("kino-encoder", image=image)
limits = dict(cpu=CORES, memory=MEMORY_MIB, scaledown_window=IDLE_SECONDS, retries=0)


def _telemetry(clock: float, gpu: str, usd: float) -> dict:
    """Seconds and price of the job that ends now. The first job of a container also carries its start-up."""
    global _jobs_seen
    import torch

    now, cuda = time.time(), torch.cuda.is_available()
    start_up = clock - _LOADED if _jobs_seen == 0 else 0.0
    _jobs_seen += 1
    return dict(
        gpu=gpu,
        device=torch.cuda.get_device_name() if cuda else "cpu",
        gpu_seconds=round(now - clock, 3),
        start_up_seconds=round(start_up, 3),
        first_in_container=_jobs_seen == 1,
        peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3) if cuda else 0.0,
        usd_estimate=round((now - clock + start_up + (IDLE_SECONDS if _jobs_seen == 1 else 0)) * usd, 6),
    )


@app.function(gpu="H100", timeout=900, **limits)
def encode_job(name: str, picture: bytes, options: list[str], start: bytes, gpu: str, usd: float) -> dict:
    """One encode: {"name", "kino", "report"}, or {"name", "error"} so that one bad picture does not end a sweep."""
    clock = time.time()
    import tempfile
    import traceback

    from trainer import train

    with tempfile.TemporaryDirectory() as tmp:
        source, weights = Path(tmp) / ("input" + Path(name).suffix), Path(tmp) / "start.pt"
        source.write_bytes(picture)
        if start:
            weights.write_bytes(start)
        extra = ["--init-weights", str(weights)] if start else []
        try:
            data, report, _ = train.run(train.build_parser().parse_args([str(source), "-", *options, *extra]))
        except Exception:
            return dict(name=name, error=traceback.format_exc(), report=dict(job=_telemetry(clock, gpu, usd)))
    return dict(
        name=name,
        kino=data,
        report=report | dict(options=options, shared_start=bool(start), job=_telemetry(clock, gpu, usd)),
    )


@app.function(cpu=2.0, memory=8192, timeout=600, retries=0)
def separation_job(training: dict[str, bytes], keep_out: dict[str, bytes]) -> list[str]:
    """Fails before any GPU starts when an evaluation picture is among the training pictures. Returns pixel digests."""
    prints = {k: _fingerprints(v) for k, v in (("training", training), ("evaluation", keep_out))}
    from trainer.meta_init import check_separate

    check_separate(prints["training"], prints["evaluation"])
    return [digest for digest, _ in prints["training"].values()]


def _pixels(data: bytes):
    import io

    from trainer.train import load_pixels

    return load_pixels(io.BytesIO(data))[0][..., :3]


def _fingerprints(files: dict[str, bytes]) -> dict:
    from trainer.meta_init import fingerprint

    return {k: fingerprint(_pixels(v)) for k, v in files.items()}


@app.function(gpu="H100", timeout=7200, **limits)
def meta_job(
    training: list[bytes],
    lam: float,
    profile: str,
    crop: str,
    rounds: int,
    steps: int,
    outer: float,
    seed: int,
    start: bytes,
    gpu: str,
    usd: float,
) -> dict:
    """Shared starting weights of one rate, as the bytes of a one-rate checkpoint."""
    clock = time.time()
    import tempfile

    from trainer.meta_init import train_rate
    from trainer.train import Options, load_start, make_config, save_start

    width, height = (int(v) for v in crop.lower().split("x"))
    cfg = make_config(width, height, Options(profile=profile))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "weights.pt"
        if start:
            path.write_bytes(start)
        shared = train_rate(
            [_pixels(p) for p in training],
            cfg,
            lam,
            rounds,
            steps,
            outer,
            seed,
            "auto",
            load_start(path, cfg, lam) if start else None,
            max(1, rounds // 20),
        )
        save_start(path, cfg, [(lam, shared)])
        return dict(lam=lam, weights=path.read_bytes(), job=_telemetry(clock, gpu, usd))


@app.function(cpu=2.0, memory=4096, timeout=300, retries=0)
def merge_job(parts: list[bytes], digests: list[str]) -> bytes:
    """One checkpoint from one-rate checkpoints."""
    import io

    import torch

    loaded = [torch.load(io.BytesIO(p), map_location="cpu", weights_only=True) for p in parts]
    out = io.BytesIO()
    torch.save(
        loaded[0]
        | dict(sources=digests, rates=sorted((r for ck in loaded for r in ck["rates"]), key=lambda r: r["lam"])),
        out,
    )
    return out.getvalue()


# ---------------------------------------------------------------------------------------------------------------------
# Entry points: these run on the caller's machine and need no PyTorch
# ---------------------------------------------------------------------------------------------------------------------
def _parser(name: str, *paths: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=f"modal run trainer/modal_app.py::{name}")
    for p in paths:
        ap.add_argument(p)
    ap.add_argument("--gpu", type=str.upper, default="H100", help="H100, L40S or any other type Modal offers")
    ap.add_argument(
        "--gpu-usd", type=float, default=0.0, help="GPU price per second for the estimate, if not the built-in one"
    )
    ap.add_argument("--parallel", type=int, default=4, help="containers at the same time")
    return ap


def _price(a: argparse.Namespace) -> float:
    if not a.gpu_usd and a.gpu not in GPU_USD_PER_SECOND:
        raise SystemExit(f"no price known for {a.gpu}: pass --gpu-usd")
    return (a.gpu_usd or GPU_USD_PER_SECOND[a.gpu]) + HOST_USD_PER_SECOND


def _files(path: str) -> dict[str, bytes]:
    root, kinds = Path(path), {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".avif"}
    found = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in kinds)
    if not found:
        raise SystemExit(f"no pictures in {path}")
    return {str(p.relative_to(root)) if root.is_dir() else p.name: p.read_bytes() for p in found}


def _total(jobs: list[dict], clock: float):
    print(
        json.dumps(
            dict(
                jobs=len(jobs),
                gpu_seconds=round(sum(j["gpu_seconds"] for j in jobs), 2),
                start_up_seconds=round(sum(j["start_up_seconds"] for j in jobs), 2),
                usd_estimate=round(sum(j["usd_estimate"] for j in jobs), 4),
                wall_seconds=round(time.time() - clock, 1),
            )
        )
    )


@app.local_entrypoint()
def encode(*arguments: str):
    a, options = _parser("encode", "input", "output").parse_known_args(arguments)
    options, start = _take_start(options)
    clock, source = time.time(), Path(a.input)
    r = encode_job.with_options(gpu=a.gpu, max_containers=1).remote(
        source.name, source.read_bytes(), options, start, a.gpu, _price(a)
    )
    if "error" in r:
        raise SystemExit(r["error"])
    Path(a.output).write_bytes(r["kino"])
    print(json.dumps(r["report"], indent=1))
    _total([r["report"]["job"]], clock)


@app.local_entrypoint()
def sweep(*arguments: str):
    ap = _parser("sweep", "inputs", "out_dir")
    ap.add_argument("--lams", default="0.0008,0.0016,0.0032,0.0064")
    ap.add_argument("--profiles", default="auto", help="comma separated")
    a, options = ap.parse_known_args(arguments)
    options, start = _take_start(options)
    clock, usd, out, jobs, failed = time.time(), _price(a), Path(a.out_dir), [], 0
    plan = [
        (name, data, profile, lam)
        for name, data in _files(a.inputs).items()
        for profile in a.profiles.split(",")
        for lam in a.lams.split(",")
    ]
    calls = [
        (name, data, ["--profile", profile, "--lam", lam, *options], start, a.gpu, usd)
        for name, data, profile, lam in plan
    ]
    results = encode_job.with_options(gpu=a.gpu, max_containers=a.parallel).starmap(calls)
    for (name, _, profile, lam), r in zip(plan, results):
        jobs.append(r["report"]["job"])
        if "error" in r:
            failed += 1
            print(f"{name} {profile} {lam} failed:\n{r['error']}", file=sys.stderr)
            continue
        target = out / Path(name).with_suffix("") / f"{r['report'].get('profile', 'flat')}_{lam}.kino"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(r["kino"])
        target.with_suffix(".json").write_text(json.dumps(r["report"], indent=1) + "\n")
        rep, job = r["report"], r["report"]["job"]
        size = f"{rep['total_bytes']:>8d} B  {rep['bpp']:.4f} bpp"
        score = rep.get("ssimulacra2_estimate")  # absent for palette images and pictures too small for the metric
        quality = f"PSNR {rep['psnr']:.2f}" + (f"  SSIMULACRA2 {score:.2f}" if score is not None else "")
        spent = f"{job['gpu_seconds']:.1f} s  ${job['usd_estimate']:.4f}"
        print(f"{name:32s} {rep.get('profile', 'flat'):8s} {lam:>7s}  {size}  {quality}  {spent}", flush=True)
    _total(jobs, clock)
    if failed:
        raise SystemExit(f"{failed} of {len(plan)} jobs failed")


@app.local_entrypoint()
def meta(*arguments: str):
    ap = _parser("meta", "images", "output")
    ap.add_argument(
        "--keep-out", action="append", default=[], help="evaluation pictures that must not be trained on (repeatable)"
    )
    ap.add_argument("--lams", default="0.0008,0.0016,0.0032,0.0064")
    ap.add_argument("--profile", default="u3+")
    ap.add_argument("--crop", default="1024x768")
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--outer-lr", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="")
    a = ap.parse_args(arguments)
    if not a.keep_out:
        print("warning: no --keep-out given, so overlap with evaluation pictures is not checked", file=sys.stderr)
    clock, usd, training = time.time(), _price(a), _files(a.images)
    digests = separation_job.remote(training, {k: v for folder in a.keep_out for k, v in _files(folder).items()})
    start = Path(a.resume).read_bytes() if a.resume else b""
    calls = [
        (
            list(training.values()),
            float(lam),
            a.profile,
            a.crop,
            a.rounds,
            a.steps,
            a.outer_lr,
            a.seed,
            start,
            a.gpu,
            usd,
        )
        for lam in a.lams.split(",")
    ]
    parts = list(meta_job.with_options(gpu=a.gpu, max_containers=a.parallel).starmap(calls))
    Path(a.output).write_bytes(merge_job.remote([p["weights"] for p in parts], digests))
    _total([p["job"] for p in parts], clock)


def _take_start(options: list[str]) -> tuple[list[str], bytes]:
    """Pulls --init-weights out of the passed-through options: the file is here, not in the container."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--init-weights", default="")
    a, rest = ap.parse_known_args(options)
    return rest, Path(a.init_weights).read_bytes() if a.init_weights else b""
