"""Independently total the Kodak 24 TLS streams from the recorded socket cutoffs."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replicate import CACHES, EVIDENCE, node, read, samples

PLAN = ("kodak-plan", "1f155e7721f4d734b8831bb1ee3fc375381af46d53d9946aaea88744bbd24e97")
LOG = "d2e7d2ad29dc0e854a4787dbe6eeab1a9fbb6d99a1cf4bde5419528a23ca61b1"
LABELS = ("avif", "copy", "tiled", "webp", "jxl", "cached", "again")
SEED = "kino-tcp-1"
METHODS = {"cached": "KNL4", "avif": "AVIF-smallest", "tiled": "AVIF-tiled", "webp": "WebP", "jxl": "JPEG-XL"}


def sort(keys, salt):
    return sorted(keys, key=lambda x: sha256(f"{SEED}/{salt}/{x}".encode()).digest())


def delta(cut, previous):
    assert cut["settled"] and 2 <= cut["intervals"] <= 25
    sockets = cut["sockets"]
    assert sockets and len(sockets) >= len(previous)
    for i, s in enumerate(sockets):
        assert s["pending"] == 0 and not s["errors"]
        assert s["browserWritten"] == s["originRead"] == s["down"]
        assert s["browserRead"] == s["originWritten"] == s["up"]
        for name in ("up", "down"):
            assert type(s[name]) is int and s[name] >= (previous[i][name] if i < len(previous) else 0)
    return [sum(s[f] for s in sockets) - sum(s[f] for s in previous) for f in ("up", "down")]


def navigation(v, cut, previous, requests, screen, label):
    arm = {"copy": "avif", "again": "cached"}.get(label, label)
    assert v["status"] == 200 and not v["errors"]
    assert v["rgba"] == screen["row"]["rgba"]
    assert v["screens"] == [dict(page=screen["page"], photo=v["rgba"])] * 2
    for png in screen["pair"]["results"]:
        assert png["rgba"] == v["rgba"] and png["screens"] == v["screens"]
    bodies = screen["bodies"][arm]
    requests.extend(v["requests"])
    assert cut["requests"] == requests
    upload, download = delta(cut, previous)
    items = dict(document=0, decoder=0, image=0, common=0)
    paths = set()
    for r in v["requests"]:
        path = r["path"]
        assert path not in paths
        paths.add(path)
        assert bodies[path] == dict(bytes=r["bytes"], sha256=r["hash"])
        if path.startswith("/image."):
            key = "image"
        elif path.startswith("/common/"):
            key = "common"
        else:
            key = {"/": "document", "/decoder.js": "decoder"}[path]
        items[key] += r["bytes"]
    body = sum(items.values())
    assert upload > 0 and download > body > 0 and "/" in paths
    if previous:
        assert paths == {"/"}
    else:
        assert items["image"] > 0 and bool(items["decoder"]) == (arm == "cached")
    both = upload + download
    return dict(**items, upload=upload, download=download, body=body, both=both, overhead=both - body)


def controls(a, b, observed, cold):
    for k in ("body", "document", "image", "decoder", "common"):
        assert [x[k] for x in a] == [x[k] for x in b]
    distances = [0] * len(a)
    for f in ("upload", "download", "both"):
        diff = [y[f] - x[f] for x, y in zip(a, b)]
        assert observed[f] == dict(net=sum(diff), absolute=sum(map(abs, diff)), largest=max(map(abs, diff)))
        if f != "both":
            distances = [s + abs(d) for s, d in zip(distances, diff)]
    baseline = sum(x["both"] for x in a)
    assert observed["baseline"] == baseline
    assert observed["fraction"] == sum(distances) / baseline
    assert observed["peak"] == max(d / x["both"] for d, x in zip(distances, a))
    if not cold:
        assert observed["ok"] is None
        return True
    ok = 200 * sum(distances) < baseline and all(100 * d < x["both"] for d, x in zip(distances, a))
    assert observed["ok"] == ok
    return ok


def group(result, ids, bills):
    ids = sorted(ids)
    assert result["photos"] == len(ids)
    draws = samples(len(ids), SEED)
    passes = []
    for cache in CACHES:
        obs = result[cache]
        by = {k: [bills[i, k, cache] for i in ids] for k in LABELS}
        total = {k: {f: sum(v[f] for v in rows) for f in rows[0]} for k, rows in by.items()}
        assert total == obs["byLabel"]
        cold = cache == "cold"
        for k, other, name in (("avif", "copy", "avif"), ("cached", "again", "kino")):
            passes.append(controls(by[k], by[other], obs["control"][name], cold))
        for k in ("avif", "tiled", "webp", "jxl"):
            a, b = ([r["both"] for r in by[label]] for label in ("cached", k))
            effect = dict(wins=sum(x < y for x, y in zip(a, b)), saving=1 - sum(a) / sum(b),
                          bodySaving=1 - total["cached"]["body"] / total[k]["body"])
            if cold:
                ratios = sorted(sum(a[i] for i in d) / sum(b[i] for i in d) for d in draws)
                effect["interval"] = [1 - ratios[58499], 1 - ratios[1499]]
            assert effect == obs["comparisons"][k]
    assert result["calibration"] == all(passes)
    return all(passes)


def sheet_row(trial, cache, launch, cut, bill):
    label = trial["label"]
    key = {"copy": "avif", "again": "cached"}.get(label, label)
    fields = ("image", "decoder", "document", "common", "body", "upload", "download", "both", "overhead")
    return ["kodak", trial["scene"], METHODS[key], cache, "primary" if key == label else "duplicate",
            str(launch), str(len(cut["sockets"])), *[str(bill[k]) for k in fields]]


def audit():
    file, pin = PLAN
    plan = read(EVIDENCE / (file + ".json.br"), pin)
    path = EVIDENCE / "wire-kodak.json.br"
    raw = read(path, LOG)
    result = json.loads(node("wire/report.mjs", path))
    assert (raw["kind"], raw["pilot"], raw["version"], raw["plan"]) == ("kodak", False, 2, pin)
    assert raw["browser"] == plan["host"]["browser"]
    for field in ("flags", "shell", "playwright", "os", "platform", "cpu", "node"):
        assert raw["host"][field] == plan["host"][field]
    cases = {}
    for screen in plan["screens"]:
        scene = screen["row"]["scene"]
        assert scene not in cases
        cases[scene] = screen
    assert len(cases) == 24
    order = [dict(index=i, scene=scene, label=k)
             for i, scene in enumerate(sort(cases, "scenes")) for k in sort(LABELS, scene)]
    bills = {}
    lines = [["sample", "scene", "method", "visit", "role", "launch", "connections",
              "image_B", "decoder_B", "document_B", "shared_B", "body_B", "upload_B", "download_B", "total_B", "extra_B"]]
    for launch, (trial, r) in enumerate(zip(order, raw["records"], strict=True), 1):
        assert r["trial"] == trial and not r["error"]
        pair, requests, previous = r["pair"], [], []
        assert pair["browser"] == raw["browser"]
        assert not pair.get("error") and pair["cleanup"] in ("ordinary", "graceful")
        scene, k = trial["scene"], trial["label"]
        for cache, v, cut in zip(CACHES, pair["results"], r["cuts"], strict=True):
            assert v["cache"] == cache
            bills[scene, k, cache] = navigation(v, cut, previous, requests, cases[scene], k)
            lines.append(sheet_row(trial, cache, launch, cut, bills[scene, k, cache]))
            previous = cut["sockets"]
    assert result["visits"] == len(bills) == 336
    assert result["valid"] and group(result["groups"]["all"], list(cases), bills)
    csv_path = EVIDENCE / "kodak-traffic.csv"
    with csv_path.open("r", encoding="ascii", newline="") as stream:
        assert len(lines) == 337 and list(csv.reader(stream, strict=True)) == lines
    print("Kodak verified 336 TLS bills, all calibration controls, four contrasts, intervals, and kodak-traffic.csv.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    audit()
