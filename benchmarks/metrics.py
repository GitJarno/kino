"""Full-reference 8-bit sRGB metrics and exact, bounded BD-rate integration.

PSNR uses full-range BT.601 Y', Cb, Cr (peak 255). Y-SSIM uses an 11x11
Gaussian, sigma 1.5, valid centers and population moments. MS-SSIM uses
2x2 box reduction, edge replication for odd dimensions and the standard
five exponents, renormalized over available scales on small images.
"""

import argparse
from hashlib import sha256
import struct
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

METRICS = ("ssimulacra2", "butteraugli_3", "butteraugli_max", "psnr_rgb",
           "psnr_y", "psnr_cb", "psnr_cr", "ssim_y", "ms_ssim", "vmaf", "cambi")
LOWER = {"butteraugli_3", "butteraugli_max", "cambi"}
PSNR = ("psnr_rgb", "psnr_y", "psnr_cb", "psnr_cr")


def tool(name):
    """Resolve unqualified programs or an explicit uppercase environment override."""
    path = shutil.which(os.getenv(name.upper(), name))
    return os.path.abspath(path) if path else None


def _frontier(rates, scores, sign):
    if len(rates) != len(scores):
        raise ValueError("unpaired rates and scores")
    best = {}
    for rate, score in zip(rates, scores):
        if score is None:
            continue
        rate, score = float(rate), sign * float(score)
        if not math.isfinite(rate) or rate <= 0 or not math.isfinite(score):
            raise ValueError("rates must be positive and all values finite")
        best[rate] = max(score, best.get(rate, -math.inf))
    # Keep the cheapest point achieving each quality. No reversal of a local dip.
    x, y = [], []
    for rate, score in sorted(best.items()):
        if not x or score > x[-1]:
            x.append(score)
            y.append(math.log(rate))
    if len(x) < 3:
        raise ValueError("need >= 3 distinct non-dominated points on each curve")
    return x, y


def _integral(x, y, lo, hi):
    """Integrate the piecewise cubic Hermite polynomial analytically on [lo, hi]."""
    h = [b - a for a, b in zip(x, x[1:])]
    m = [(b - a) / w for a, b, w in zip(y, y[1:], h)]

    def end(a, b, u, v):
        # One-sided shape-preserving derivative for strictly increasing data.
        return max(0., ((2 * a + b) * u - a * v) / (a + b))

    d = [end(h[0], h[1], m[0], m[1])]
    for i in range(1, len(m)):
        u, v = 2 * h[i] + h[i-1], h[i] + 2 * h[i-1]
        d.append((u + v) / (u / m[i-1] + v / m[i]))
    d.append(end(h[-1], h[-2], m[-1], m[-2]))
    total = 0.
    for i, width in enumerate(h):
        a, b = max(lo, x[i]), min(hi, x[i+1])
        if b <= a:
            continue
        c2 = 3 * m[i] - 2 * d[i] - d[i+1]
        c3 = d[i] + d[i+1] - 2 * m[i]

        def primitive(z):
            t = (z - x[i]) / width
            return width * t * (y[i] + width * t * (d[i]/2 + t * (c2/3 + t * c3/4)))

        total += primitive(b) - primitive(a)
    return total


def bd_rate(ref_bytes, ref_metric, test_bytes, test_metric, *, lower_is_better=None):
    """Return (percent change in test bytes, reason), negative means savings.

    Require three frontier points per curve and positive common span, with
    no extrapolation. Infer direction from the anchor endpoints if omitted.
    """
    try:
        if lower_is_better is None:
            pairs = sorted((float(b), float(q)) for b, q in zip(ref_bytes, ref_metric)
                           if q is not None)
            lower_is_better = bool(pairs and pairs[-1][1] < pairs[0][1])
        sign = -1 if lower_is_better else 1
        xr, yr = _frontier(ref_bytes, ref_metric, sign)
        xt, yt = _frontier(test_bytes, test_metric, sign)
        lo, hi = max(xr[0], xt[0]), min(xr[-1], xt[-1])
        if hi <= lo:
            return None, "no positive quality overlap"
        delta = (_integral(xt, yt, lo, hi) - _integral(xr, yr, lo, hi)) / (hi - lo)
        percent = 100 * math.expm1(delta)
        if not math.isfinite(percent) or percent <= -100:
            raise ValueError("rate ratio out of range")
        return percent, None
    except (TypeError, ValueError, ArithmeticError) as exc:
        return None, str(exc)


def _mean(a, kernel):
    for axis in (1, 0):
        windows = np.lib.stride_tricks.sliding_window_view(a, len(kernel), axis=axis)
        a = np.einsum("ijk,k->ij", windows, kernel)
    return a


def _ssim(x, y):
    weights = np.array([.0448, .2856, .3001, .2363, .1333])
    scores = []
    for _ in weights:
        radius = min(5, (min(x.shape) - 1) // 2)
        k = np.exp(-.5 * (np.arange(-radius, radius+1) / 1.5)**2)
        k /= k.sum()
        u, v = _mean(x, k), _mean(y, k)
        # Keep each moment independent, including when input arrays share storage.
        uu, vv = np.square(u), np.square(v)
        vx = np.maximum(0, np.subtract(_mean(np.square(x), k), uu))
        vy = np.maximum(0, np.subtract(_mean(np.square(y), k), vv))
        squared_bias = np.square(np.subtract(u, v))
        error = _mean(np.square(np.subtract(x, y)), k)
        variance = np.maximum(0, np.subtract(error, squared_bias))
        lum = 1 - np.divide(squared_bias, np.add(uu, vv) + 2.55**2)
        cs = 1 - np.divide(variance, np.add(vx, vy) + 7.65**2)
        scores.append((float(cs.mean()), float(np.multiply(lum, cs).mean())))
        if len(scores) == len(weights) or min(x.shape) < 21:
            break

        def halve(a):
            p = np.pad(a, [(0, n % 2) for n in a.shape], mode="edge")
            return p.reshape(p.shape[0]//2, 2, -1, 2).mean(axis=(1, 3))

        x, y = halve(x), halve(y)
    terms = [v[0] for v in scores[:-1]] + [scores[-1][1]]
    w = weights[:len(terms)]
    if len(terms) < len(weights):
        w = w / w.sum()
    return scores[0][1], float(np.prod(np.clip(terms, 0, 1) ** w))


def _numeric(command):
    run = subprocess.run(command, capture_output=True, text=True, check=True)
    return run.stdout.strip() + "\n" + run.stderr.strip()


def _video(ref, dist):
    # The first libvmaf input is the distorted frame. Explicit conversion
    # avoids a platform-dependent RGB matrix and range.
    result = dict(vmaf=None, cambi=None)
    ffmpeg = tool("ffmpeg")
    if not ffmpeg:
        return result
    scale = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
    graph = f"[0:v]{scale}[d];[1:v]{scale}[r];[d][r]libvmaf=log_fmt=json:log_path=score.json"
    # CAMBI rejects small frames on some builds. Never upscale to get a score.
    for option in (":feature=name=cambi", ""):
        run = subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", dist, "-i", ref,
                              "-lavfi", graph+option, "-f", "null", "-"],
                             cwd=ref.parent, capture_output=True)
        if run.returncode:
            continue
        log = json.loads((ref.parent / "score.json").read_text())
        stats = log["frames"][0]["metrics"]
        for key in result:
            if key in stats and math.isfinite(stats[key]):
                result[key] = stats[key]
        break
    return result


def _external(x, y, video):
    result = dict(ssimulacra2=None, butteraugli_max=None, butteraugli_3=None,
                  vmaf=None, cambi=None)
    ssim2 = tool("ssimulacra2")
    butter = tool("butteraugli_main") or tool("butteraugli")
    with tempfile.TemporaryDirectory() as directory:
        ref, dist = (Path(directory).resolve() / n for n in ("ref.png", "dist.png"))
        Image.fromarray(x).save(ref)
        Image.fromarray(y).save(dist)
        if ssim2 and min(x.shape[:2]) >= 8:
            result["ssimulacra2"] = float(_numeric([ssim2, ref, dist]).splitlines()[0])
        if butter:
            output = _numeric([butter, ref, dist])
            maximum = re.search(r"(?m)^\s*([-+.\deE]+)\s*$", output)
            pnorm = re.search(r"3-norm:\s*([-+.\deE]+)", output)
            if maximum:
                result["butteraugli_max"] = float(maximum[1])
            if pnorm:
                result["butteraugli_3"] = float(pnorm[1])
        if video:
            result.update(_video(ref, dist))
    return {k: v if v is not None and math.isfinite(v) else None for k, v in result.items()}


def _luma(x):
    return (299*x[..., 0] + 587*x[..., 1] + 114*x[..., 2]) / 1000


def _score(x, y, video):
    out = _external(x, y, video)
    a, b = x.astype(float), y.astype(float)
    ya, yb = _luma(a), _luma(b)
    delta = a-b
    dy = _luma(delta)
    out["ssim_y"], out["ms_ssim"] = _ssim(ya, yb)
    errors = (delta, dy, (delta[..., 2]-dy)/1.772, (delta[..., 0]-dy)/1.402)
    return out, {k: float(np.mean(e*e)) for k, e in zip(PSNR, errors)}


def _psnr(mse):
    return {k: 10*math.log10(255**2/e) if e else None for k, e in mse.items()} | {
        "infinite_psnr": [k for k, e in mse.items() if not e]}


def metrics(reference_png, decoded_png, *, video=True):
    """Composite in sRGB code values, round to 8 bits on black and white.

    Black is premultiplied RGB. Pool squared errors before PSNR, average
    other scores, retain both views. Null with infinite_psnr means exact.
    """
    def read(path):
        with Image.open(path) as im:
            if im.format != "PNG":
                raise ValueError("expected PNG input")
            return im.convert("RGBA")

    ref, dist = read(reference_png), read(decoded_png)
    if ref.size != dist.size:
        raise ValueError("image dimensions differ")
    alpha = any(im.getextrema()[3][0] != 255 for im in (ref, dist))
    if not alpha:
        out, mse = _score(np.asarray(ref.convert("RGB")), np.asarray(dist.convert("RGB")), video)
        return out | _psnr(mse)

    views, errors = {}, []
    for name in ("black", "white"):
        bg = Image.new("RGBA", ref.size, name)
        x, y = [np.asarray(Image.alpha_composite(bg, img).convert("RGB")) for img in (ref, dist)]
        out, mse = _score(x, y, video)
        views[name] = out | _psnr(mse)
        errors.append(mse)
    pooled = {k: (errors[0][k]+errors[1][k])/2 for k in PSNR}
    average = {}
    for k in out:
        a, b = views["black"][k], views["white"][k]
        average[k] = (a+b)/2 if a is not None and b is not None else None
    return average | _psnr(pooled) | {"composites": views}


def kino_info(stream):
    """Read the fixed header for labeling and cumulative payload accounting."""
    data = Path(stream).read_bytes()
    if len(data) < 32 or data[:5] != b"KNP3\x01" or data[5] > 2:
        raise ValueError("Expected a KNP3 v1 stream")
    mode = data[5]
    width, height = struct.unpack_from("<HH", data, 8)
    a, b, c = struct.unpack_from("<III", data, 20)
    if not (0 < width <= 16384 and 0 < height <= 16384):
        raise ValueError("Invalid KNP3 dimensions")
    if not (32 <= a <= b <= c <= len(data)) or (mode != 2 and c != len(data)):
        raise ValueError("Invalid KNP3 stage boundaries")
    if mode != 1 and not (32 < a < b < c):
        raise ValueError("Empty neural stage")
    if (mode == 1 and a != c) or (mode == 2 and c == len(data)):
        raise ValueError("Inconsistent KNP3 payload length")
    profile = {1: "Flat", 2: "Neural + Flat Alpha"}.get(mode)
    if not profile:
        widths = tuple(data[12:15])
        profile = {(0, 24, 16): "U2+", (24, 24, 12): "U3+",
                   (24, 24, 16): "U3+ Max"}.get(widths, "Neural " + str(widths))
    return dict(codec="kino", profile=profile, width=width, height=height,
                bytes=len(data), stage_ends=[a, b, c], sha256=sha256(data).hexdigest())


def kino_point(reference, decoded, stream, scene=None, *, video=True):
    info = kino_info(stream)
    with Image.open(reference) as im:
        if im.size != (info["width"], info["height"]):
            raise ValueError("KNP3 dimensions differ from the reference")
    return info | dict(scene=scene or Path(reference).stem,
                       decoded_sha256=sha256(Path(decoded).read_bytes()).hexdigest(),
                       reference_sha256=sha256(Path(reference).read_bytes()).hexdigest(),
                       metrics=metrics(reference, decoded, video=video))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_png")
    parser.add_argument("decoded_png")
    parser.add_argument("--no-video", action="store_true", help="Skip libvmaf and CAMBI")
    parser.add_argument("--kino", type=Path, help="Emit one report-ready JSONL point")
    parser.add_argument("--scene")
    args = parser.parse_args()
    if args.kino:
        row = kino_point(args.reference_png, args.decoded_png, args.kino, args.scene,
                         video=not args.no_video)
    else:
        row = metrics(args.reference_png, args.decoded_png, video=not args.no_video)
    print(json.dumps(row, indent=None if args.kino else 2, allow_nan=False))
