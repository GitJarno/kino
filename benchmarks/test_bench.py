"""Small deterministic integration test. No trained weights or network needed."""

from collections import Counter
import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image

if __package__:
    from . import metrics, report, rivals, visual_sheet
else:
    import metrics
    import report
    import rivals
    import visual_sheet


def solid_stream():
    """U2+ constant RGB bias, 39 skipped tensors, all latent planes skipped."""
    payload = struct.pack("<3f", .25, .5, .75) + bytes(16+3*5) + b"\0\xff"*39 + bytes(8)
    ends = []
    for mask in (1, 1, 7):
        payload += struct.pack("<3H", 8, mask, 0) + bytes(8*5)
        ends.append(32 + len(payload))
    return struct.pack("<4s4BHH4BHBB3I", b"KNP3", 1, 0, 0, 3, 128, 96,
                       0, 24, 16, 0x24, 128, 0, 0, *ends) + payload


def test_integration():
    a, b = [100, 200, 400], [75, 150, 300]
    for q in ([1, 2, 3], [3, 2, 1]):
        rate, reason = metrics.bd_rate(a, q, b, q)
        assert reason is None and math.isclose(rate, -25)
    for q in ([3, 4, 5], [4, 5, 6], [1, 1, 2], [1, 2], [1, 2, None]):
        rate, reason = metrics.bd_rate(a, [1, 2, 3], b, q)
        assert rate is None and reason
    # Analytic integral of log-rate with end slopes 1/2 and 5/2 is 7/3.
    q = [0, 1, 2]
    rate, _ = metrics.bd_rate([1, math.e, math.exp(3)], q, [1, math.exp(1.5), math.exp(3)], q)
    assert math.isclose(rate, 100*math.expm1(1/3))
    rate, _ = metrics.bd_rate(a, [1, 2, 3], [150, 300, 600], [2, 3, 4])
    assert math.isclose(rate, -25)
    rows = []
    for scene, ratio in (("a", .5), ("b", 2)):
        for size, score in zip(a, q):
            for codec, factor in (("kino", ratio), ("anchor", 1)):
                rows.append(dict(scene=scene, bytes=size*factor, variant="reference",
                                 codec=codec, metrics={"ssim_y": score/2}))
    means = report.aggregate(rows)["comparisons"][0]["means"]["ssim_y"]
    assert abs(means["geometric"]) < 1e-10 and math.isclose(means["arithmetic"], 25)
    rows.append(rows[1] | {"scene": "missing"})
    pair = report.aggregate(rows)["comparisons"][0]
    assert pair["scenes"]["missing"]["ssim_y"]["reason"] == "missing test"
    assert pair["means"]["ssim_y"]["n"] == 2 and pair["means"]["ssim_y"]["total"] == 3


def test_smoke():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        ref, final, stream = root/"test.png", root/"final.png", root/"solid.kino"
        y, x = np.indices((96, 128))
        rgb = np.stack((2*x, y*2, (x^y)*2), axis=-1).astype("uint8")
        image = Image.fromarray(rgb).convert("RGBA")
        image.save(ref)
        exact = metrics.metrics(ref, ref)
        assert set(exact["infinite_psnr"]) == set(metrics.PSNR)
        # Exercise all five scales and compare a constant patch to its closed form.
        patch = np.full((240, 384), 128.0)
        ssim, multiscale = metrics._ssim(patch, patch.copy())
        assert math.isclose(ssim, 1) and math.isclose(multiscale, 1)
        ssim, _ = metrics._ssim(patch, np.full_like(patch, 64.0))
        assert math.isclose(ssim, (2*128*64+2.55**2)/(128**2+64**2+2.55**2))
        assert abs(exact["ms_ssim"]-1) < 1e-10 and abs(exact["ssim_y"]-1) < 1e-10
        if metrics.tool("ssimulacra2"):
            assert exact["ssimulacra2"] == 100
        if metrics.tool("butteraugli_main"):
            assert exact["butteraugli_3"] == exact["butteraugli_max"] == 0
        # Hidden RGB must disappear. White must still detect an alpha-only change.
        a, b = root/"a.png", root/"b.png"
        Image.new("RGBA", image.size, (255, 0, 0, 0)).save(a)
        Image.new("RGBA", image.size, (0, 0, 0, 0)).save(b)
        assert "psnr_rgb" in metrics.metrics(a, b, video=False)["infinite_psnr"]
        Image.new("RGBA", image.size, (0, 0, 0, 128)).save(b)
        alpha = metrics.metrics(a, b, video=False)
        assert alpha["composites"]["black"]["psnr_rgb"] is None
        assert alpha["infinite_psnr"] == ["psnr_cb", "psnr_cr"]
        assert math.isclose(alpha["composites"]["white"]["psnr_rgb"], 20*math.log10(255/128))
        assert math.isclose(alpha["psnr_rgb"], 10*math.log10(2*(255/128)**2))

        rows = rivals.generate(ref, root, (25, 55, 85), jobs=6, video=False, lossless=True)
        counts = Counter(r["variant"] for r in rows if not r["settings"].get("lossless"))
        assert len(counts) == 7 and set(counts.values()) == {3}
        for row in rows:
            assert not row["alpha"] and (root/row["encoded"]).stat().st_size == row["bytes"]
            assert set(metrics.METRICS) <= row["metrics"].keys()
            assert 0 < row["metrics"]["ssim_y"] <= 1.0000001
            if row["settings"].get("lossless"):
                assert "psnr_rgb" in row["metrics"]["infinite_psnr"]
        assert rows == [json.loads(s) for s in (root/"rivals.jsonl").read_text().splitlines()]
        assert all(r["decoded_sha256"] == rivals.digest(root/r["decoded"]) for r in rows)

        stream.write_bytes(solid_stream())
        Image.new("RGB", image.size, (64, 128, 191)).save(final)
        point = metrics.kino_point(ref, final, stream, video=False)
        assert point["profile"] == "U2+"
        (root/"kino.jsonl").write_text(json.dumps(point, allow_nan=False)+"\n")
        result = report.write(root, root)
        assert len(result["comparisons"]) == 8
        assert "U2+" in (root/"report.md").read_text()
        assert result["comparisons"][0]["means"]["ms_ssim"]["n"] == 0
        output = root/"crop.png"
        crop = (13, 9, 64, 48)
        visual_sheet.sheet(ref, stream, final, root/"rivals.json", output,
                           crops=[crop], stage1=final, stage2=final)
        with Image.open(output) as sheet:
            assert sheet.format == "PNG"
            pixels = np.asarray(sheet)
            assert np.array_equal(pixels[190:238, 16:80], rgb[9:57, 13:77])
            assert (64, 128, 191) == sheet.getpixel((16, sheet.height - 15))


if __name__ == "__main__":
    start = time.monotonic()
    test_integration()
    test_smoke()
    print(f"PASS: 7 x 3 lossy points + lossless, metrics, BD-rate, report, crops and stages "
          f"({time.monotonic()-start:.2f} s)")
