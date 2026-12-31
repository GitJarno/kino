"""Generate multi-rate AVIF, JPEG XL and WebP anchors for a single scene."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

if __package__:
    from .metrics import metrics, tool
else:
    from metrics import metrics, tool


def run(*command):
    process = subprocess.run(list(map(str, command)), capture_output=True, text=True)
    if process.returncode:
        raise RuntimeError(f"{Path(command[0]).name} failed: {process.stderr.strip()}")
    return process.stdout + process.stderr


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def required(name):
    exe = tool(name)
    if not exe:
        raise RuntimeError(f"Missing {name}. Set {name.upper()} or add it to PATH.")
    return exe


# Input has been normalized to 8-bit RGB(A) with no ancillary metadata.
SHARP = """
const sharp = require('sharp');
const [src, dst, quality, effort, chromaSubsampling, alpha] = process.argv.slice(1);
let image = sharp(src);
if (alpha === '0') image = image.removeAlpha();
image.avif({quality: +quality, effort: +effort, chromaSubsampling})
     .toFile(dst).catch(e => { console.error(e); process.exitCode = 1; });
"""


def avif_backends(choice):
    """Use a native encoder default when available. Never relabel a PSNR run."""
    if choice in ("auto", "avifenc") and tool("avifenc") and tool("avifdec"):
        version = run(tool("avifenc"), "--version").strip()
        if "aom" not in version.lower():
            raise RuntimeError("avifenc needs the aom encoder")
        versions = {"avifenc": version, "avifdec": run(tool("avifdec"), "--version").strip()}
        return [("avifenc", tune, versions) for tune in ("default", "psnr")]
    if choice == "avifenc":
        raise RuntimeError("avifenc and avifdec are required")
    ffmpeg = required("ffmpeg")
    log = run(ffmpeg, "-hide_banner", "-f", "lavfi", "-i", "color=size=16x16",
              "-frames:v", 1, "-c:v", "libaom-av1", "-f", "null", "-")
    version = re.search(r"\[libaom-av1 @ [^\]]+\]\s+v?([0-9][^\n]*)", log)
    if not version:
        raise RuntimeError("Cannot identify the libaom version used by FFmpeg")
    versions = {"ffmpeg": run(ffmpeg, "-version").split()[2], "libaom": version[1]}
    primary = ("ffmpeg", "ssim", versions)
    if choice in ("auto", "sharp") and tool("node"):
        try:
            info = json.loads(run(tool("node"), "-p", "JSON.stringify(require('sharp').versions)"))
        except RuntimeError:
            if choice == "sharp":
                raise
        else:
            primary = ("sharp", "default", {k: info[k] for k in ("sharp", "aom", "heif", "vips")}
                       | {"decoder_ffmpeg": versions["ffmpeg"]})
    elif choice == "sharp":
        raise RuntimeError("Node and sharp are required")
    return [primary, ("ffmpeg", "psnr", versions)]


def configurations(chroma, lossless, avif):
    for backend, tune, versions in avif_backends(avif):
        for effort in (6, 9):
            yield dict(codec="avif", encoder=backend, effort=effort, tune=tune,
                       speed=None if backend == "sharp" else 10-effort,
                       chroma=chroma, versions=versions)
    for effort in (7, 9):
        versions = {n: run(required(n), "--version").split()[1] for n in ("cjxl", "djxl")}
        yield dict(codec="jxl", encoder="cjxl", effort=effort, versions=versions)
    versions = {n: run(required(n), "-version").splitlines()[0] for n in ("cwebp", "dwebp")}
    for exact in ([False, True] if lossless else [False]):
        yield dict(codec="webp", encoder="cwebp", method=6, lossless=exact, versions=versions)


def label(settings):
    if settings["codec"] == "avif":
        return f"AVIF e={settings['effort']} ({settings['tune']}, {settings['chroma']})"
    if settings["codec"] == "jxl":
        return f"JXL e={settings['effort']}"
    return "WebP m=6" + (" lossless" if settings["lossless"] else "")


def _avif(src, encoded, decoded, cfg, q, alpha):
    backend = cfg["encoder"]
    effort, chroma, tune = cfg["effort"], cfg["chroma"], cfg["tune"]
    subsampling = chroma.replace(":", "")
    speed = cfg["speed"]
    if backend == "avifenc":
        switches = ["-a", "tune=psnr"] if tune == "psnr" else []
        run(tool("avifenc"), "-c", "aom", "-j", 1, "-s", speed, "-y", subsampling,
            "-q", q, "--qalpha", 100, *switches, src, encoded)
        run(tool("avifdec"), "-d", 8, encoded, decoded)
    ffmpeg = tool("ffmpeg")
    if backend == "sharp":
        run(tool("node"), "-e", SHARP, src, encoded, q, effort, chroma, int(alpha))
    elif backend == "ffmpeg":
        convert = f"scale=out_range=pc:out_color_matrix=bt601,format=yuv{subsampling}p"
        planes = ["-vf", convert]
        if alpha:
            planes = ["-filter_complex", f"[0:v]split[c][a];[c]{convert}[rgb];[a]alphaextract[mask]",
                      "-map", "[rgb]", "-map", "[mask]", "-crf:v:1", 0]
        run(ffmpeg, "-v", "error", "-i", src, *planes, "-c:v", "libaom-av1", "-threads", 1,
            "-still-picture", 1, "-cpu-used", speed, "-tune", tune, "-crf:v:0", cfg["crf"],
            "-color_range:v:0", "pc", "-colorspace:v:0", "smpte170m", encoded)
    if tool("ffprobe"):
        info = json.loads(run(tool("ffprobe"), "-v", "error", "-show_entries",
                              "stream=pix_fmt", "-of", "json", encoded))
        streams = info["streams"]
        if len(streams) != 1+int(alpha) or subsampling not in streams[0]["pix_fmt"]:
            raise ValueError(f"AVIF stream layout disagrees with settings: {streams}")
    if backend == "avifenc":
        return
    merge = ["-filter_complex", "[0:v:0]format=rgb24[c];[c][0:v:1]alphamerge,format=rgba"] if alpha else []
    run(ffmpeg, "-v", "error", "-i", encoded, *merge, "-frames:v", 1, decoded)


def encode(src, encoded, decoded, cfg, quality, alpha):
    if cfg["codec"] == "avif":
        _avif(src, encoded, decoded, cfg, quality, alpha)
    elif cfg["codec"] == "jxl":
        run(tool("cjxl"), src, encoded, "-e", cfg["effort"], "-q", quality,
            "--num_threads=1", "--quiet")
        run(tool("djxl"), encoded, decoded, "--bits_per_sample=8", "--num_threads=1", "--quiet")
    else:
        options = ["-lossless", "-exact"] if cfg["lossless"] else ["-q", quality]
        run(tool("cwebp"), "-quiet", "-m", 6, *options, src, "-o", encoded)
        run(tool("dwebp"), "-quiet", encoded, "-o", decoded)
    with Image.open(decoded) as im:
        if alpha != (im.convert("RGBA").getextrema()[3][0] < 255):
            raise ValueError("Alpha presence changed in decoded anchor")


def generate(source, out_dir, qualities=(20, 35, 50, 65, 80, 90), *, chroma="4:4:4",
             lossless=False, jobs=1, video=True, avif="auto", scene=None):
    source, out = Path(source), Path(out_dir)
    if len(set(qualities)) < 3 or len(set(qualities)) != len(qualities) or not all(
            1 <= q <= 100 for q in qualities):
        raise ValueError("Supply at least three distinct qualities in [1,100]")
    if chroma not in ("4:4:4", "4:2:0"):
        raise ValueError("Unsupported chroma subsampling")
    with Image.open(source) as im:
        if im.format != "PNG":
            raise ValueError("Expected a PNG source")
        rgba = im.convert("RGBA")
    alpha = rgba.getextrema()[3][0] < 255
    reference_hash = digest(source)
    scene = scene or source.stem
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    settings = list(configurations(chroma, lossless, avif))
    tasks = [(s, q) for s in settings for q in ([None] if s.get("lossless") else qualities)]
    with TemporaryDirectory(dir=out) as directory:
        src = Path(directory) / "input.png"
        normalized = rgba if alpha else rgba.convert("RGB")
        normalized.info.clear()
        normalized.save(src)

        def point(job):
            cfg, q = job
            if cfg["encoder"] == "ffmpeg":
                cfg = cfg | {"crf": round((100-q)*63/100)}
            params = dict(reference_sha256=reference_hash, alpha=alpha, settings=cfg,
                          quality=q, recipe=1)
            key = sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
            folder = cache / key
            encoded = folder / ("image." + cfg["codec"])
            decoded = folder / "decoded.png"
            proof = folder / "hashes.json"
            if not proof.exists():
                with TemporaryDirectory(dir=directory) as work:
                    e, d = Path(work)/encoded.name, Path(work)/decoded.name
                    encode(src, e, d, cfg, q, alpha)
                    folder.mkdir(exist_ok=True)
                    e.replace(encoded)
                    d.replace(decoded)
                    proof.write_text(json.dumps([digest(encoded), digest(decoded)]))
            hashes = [digest(encoded), digest(decoded)]
            if hashes != json.loads(proof.read_text()):
                raise ValueError(f"Cache integrity check failed for {key}")
            return params | dict(scene=scene, codec=cfg["codec"], variant=label(cfg),
                                 bytes=encoded.stat().st_size, sha256=hashes[0],
                                 decoded_sha256=hashes[1],
                                 encoded=encoded.relative_to(out).as_posix(),
                                 decoded=decoded.relative_to(out).as_posix(),
                                 metrics=metrics(src, decoded, video=video))

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(point, tasks))
    summary = dict(scene=scene, reference_sha256=reference_hash, width=rgba.width,
                   height=rgba.height, alpha=alpha, video=video, curves={
                       label(s): [r for r in rows if r["variant"] == label(s)] for s in settings})
    (out/"rivals.jsonl").write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in rows))
    (out/"rivals.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--qualities", nargs="+", type=int, default=[20, 35, 50, 65, 80, 90])
    parser.add_argument("--scene")
    parser.add_argument("--avif", choices=["auto", "avifenc", "sharp", "ffmpeg"], default="auto")
    parser.add_argument("--chroma", choices=["4:4:4", "4:2:0"], default="4:4:4")
    parser.add_argument("--lossless", action="store_true", help="Also encode WebP lossless")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    points = generate(args.source, args.out_dir, args.qualities, chroma=args.chroma,
                      lossless=args.lossless, jobs=args.jobs, video=not args.no_video,
                      avif=args.avif, scene=args.scene)
    print(f"{len(points)} points in {args.out_dir}")
