"""Lossless 1:1 comparison sheet using the nearest byte-size rival points."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .metrics import kino_point
    from .rivals import digest
else:
    from metrics import kino_point
    from rivals import digest


def scores(point):
    metrics = point["metrics"]

    def show(k):
        if k in metrics.get("infinite_psnr", []):
            return "inf"
        value = metrics.get(k)
        return "n/a" if value is None else f"{value:.3f}"

    return [f"{point['bytes']:,} B", f"SSIMULACRA2   {show('ssimulacra2')}",
            f"Butteraugli 3   {show('butteraugli_3')}",
            f"Butteraugli max   {show('butteraugli_max')}",
            f"RGB PSNR   {show('psnr_rgb')} dB"]


def sheet(reference, kino, decoded, rivals, output, *, crops=None, stage1=None, stage2=None,
          background="white", lossless=False):
    reference, rivals = Path(reference), Path(rivals)
    point = kino_point(reference, decoded, kino, video=False)
    summary = json.loads(rivals.read_text())
    if summary["reference_sha256"] != point["reference_sha256"]:
        raise ValueError("Anchor reference does not match")
    size = (point["width"], point["height"])

    def view(path, preview=False):
        with Image.open(path) as im:
            rgba = im.convert("RGBA")
        if rgba.size != size:
            if not preview or rgba.size != tuple((n+3)//4 for n in size):
                raise ValueError(f"Unexpected image dimensions for {path}")
            rgba = rgba.resize(size, Image.Resampling.BILINEAR)
        return Image.alpha_composite(Image.new("RGBA", size, background), rgba).convert("RGB")

    original, final = view(reference), view(decoded)
    panels = [("Original", original, [f"{reference.stat().st_size:,} B (PNG)", "Reference"]),
              (".kino (KNP3)", final, scores(point))]
    for codec in ("avif", "jxl", "webp"):
        candidates = [p for curve in summary["curves"].values() for p in curve
                      if p["codec"] == codec and p["settings"].get("effort", 9) == 9
                      and p["settings"].get("tune") != "psnr"
                      and (codec != "webp" or p["settings"]["lossless"] == lossless)]
        if not candidates:
            raise ValueError(f"No matching {codec} curve in the supplied rival summary")
        rival = min(candidates, key=lambda p: (abs(p["bytes"]-point["bytes"]), p["bytes"]))
        if digest(rivals.parent/rival["encoded"]) != rival["sha256"]:
            raise ValueError("Encoded anchor has changed")
        if digest(rivals.parent/rival["decoded"]) != rival["decoded_sha256"]:
            raise ValueError("Decoded anchor has changed")
        panels.append((rival["variant"], view(rivals.parent/rival["decoded"]), scores(rival)))

    groups = [("1:1 crops", panels)]
    if stage1 or stage2:
        if not (stage1 and stage2) or point["profile"] == "Flat":
            raise ValueError("Progressive strips require both stages of a neural stream")
        a, b, _ = point["stage_ends"]
        groups.append(("Progressive delivery", [
            ("Stage 1 / Coarse", view(stage1, True), [f"{a:,} B"]),
            ("Stage 2 / LL", view(stage2), [f"{b:,} B"]),
            ("Stage 3 / Final", final, [f"{point['bytes']:,} B"])]))

    crops = crops or [(0, 0, *size)]
    for x, y, w, h in crops:
        if min(x, y) < 0 or min(w, h) <= 0 or x+w > size[0] or y+h > size[1]:
            raise ValueError("Crop outside the image")
    title, body = ImageFont.load_default(size=17), ImageFont.load_default(size=14)
    gap = 16
    col = max(240, *(w for _, _, w, _ in crops),
              *(int(title.getlength(p[0]))+8 for _, group in groups for p in group))
    header = [58 + 19*max(len(p[2]) for p in group) for _, group in groups]
    height = gap + sum(header) + len(groups)*sum(h+35 for _, _, _, h in crops)
    canvas = Image.new("RGB", (gap+5*(col+gap), height), "#fafafa")
    draw = ImageDraw.Draw(canvas)
    y0 = gap
    for (name, group), header_h in zip(groups, header):
        draw.text((gap, y0), f"{name}   /   {background} background", "#17655c", font=title)
        for i, (name, image, details) in enumerate(group):
            left = gap + i*(col+gap)
            draw.text((left, y0+29), name, "#132833", font=title)
            for j, line in enumerate(details):
                draw.text((left, y0+54+j*19), line, "#3b4a55", font=body)
        y0 += header_h
        for x, y, w, h in crops:
            draw.text((gap, y0), f"x {x}   y {y}   /   {w} x {h} px", "#53626d", font=body)
            for i, (_, image, _) in enumerate(group):
                canvas.paste(image.crop((x, y, x+w, y+h)), (gap+i*(col+gap), y0+21))
            y0 += h+35
    canvas.save(output, format="PNG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("--kino", required=True)
    parser.add_argument("--decoded", required=True)
    parser.add_argument("--rivals", required=True, help="rivals.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--crop", dest="crops", nargs=4, type=int, action="append",
                        metavar=("X", "Y", "W", "H"))
    parser.add_argument("--stage1")
    parser.add_argument("--stage2")
    parser.add_argument("--background", choices=["black", "white"], default="white")
    parser.add_argument("--lossless", action="store_true", help="Select WebP lossless")
    sheet(**vars(parser.parse_args()))
