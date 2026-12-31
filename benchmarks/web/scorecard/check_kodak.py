"""Cross-check the public photo experiment from its raw origin and browser records."""

from itertools import product
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replicate import CACHES, EVIDENCE, LINKS, charge, compare, node, quantiles, read, samples, schedule

SEED = "kino-open-1"
LABELS = ("avif", "tiled", "webp", "jxl", "cached")
PREFLIGHT = "b18c6daa3465e2867106a1a06b28e5813cfb160ed4607c6ad1c77c51378aacfa"
ARCHIVE = "51755a9d0a858248873aba070a4e04b06e80705dd0edd253403a0272988bb227"


def references(plan):
    ids = {}
    manifest = json.loads((EVIDENCE.parent / "open" / "kodak.json").read_text())
    assert manifest == [v["row"] for v in plan["screens"]]
    for j, screen in enumerate(plan["screens"]):
        row = screen["row"]
        name = row["scene"]
        assert name == f"kodim{j + 1:02}"
        assert sorted((row["height"], row["width"])) == [512, 768]
        routes = screen["bodies"]
        for kind, n in (("avif", 11), ("webp", 2), ("jxl", 2)):
            variants = [v for v in screen["media"]["variants"] if v["codec"] == kind]
            assert len(variants) == n and all(v["exact"] for v in variants)
            winner = min(variants, key=lambda v: (v["bytes"], v["file"]))
            assert routes[kind]["/image." + kind] == {k: winner[k] for k in ("bytes", "sha256")}
            if kind == "avif":
                tiles, = [v for v in variants if v["family"] == "ycgco0-tiles"]
                assert routes["tiled"]["/image.avif"] == {k: tiles[k] for k in ("bytes", "sha256")}
        assert routes["cached"]["/image.kino"] == screen["media"]["kino"]["asset"]
        expected = {"photo": row["rgba"], "page": screen["page"]}
        groups = screen["probes"]
        assert set(groups) == set(LABELS) | {"avif/split", "tiled/split"}
        pairs = [screen["pair"]]
        for arm, test in groups.items():
            if "/" in arm:
                event, = test["split"]
                assert event["prefix"] == 1024 and event["end"] >= event["start"] + 98
            else:
                assert not test["split"]
            pairs.append(test["pair"])
        for pair in pairs:
            assert len(pair["results"]) == 2
            for v in pair["results"]:
                assert v["rgba"] == row["rgba"] and v["screens"] == [expected] * 2
        ids[name] = routes, expected
    assert len(ids) == 24
    return ids


def audit():
    plan_path, log_path = (EVIDENCE / f"{n}.json.br" for n in ("kodak-preflight", "kodak"))
    plan, log = read(plan_path, PREFLIGHT), read(log_path, ARCHIVE)
    result = json.loads(node("open/audit.mjs", plan_path, log_path))
    photos = references(plan)
    assert log["revision"] == plan["revision"]
    sequence = schedule(photos, LABELS, SEED, "blocks/")
    bills, times, measured = {}, {}, 0
    for (index, scene, link, rep, arm), record in zip(sequence, log["records"], strict=True):
        t = record["trial"]
        assert (index, scene, link, rep, arm) == tuple(t[k] for k in ("index", "scene", "link", "pass", "arm"))
        pair = record["pair"]
        assert record["valid"] and record["reason"] is None
        assert pair["cleanup"] in ("ordinary", "graceful") and not pair.get("error")
        routes, expected = photos[scene]
        for cache, v in zip(CACHES, pair["results"], strict=True):
            assert v["cache"] == cache and v["status"] == 200 and not v["errors"]
            assert v["rgba"] == expected["photo"] and v["screens"] == [expected] * 2
            cost = charge(v, routes[arm], programme=False)
            assert bills.setdefault((scene, cache, arm), cost) == cost
            measured += cost["body"]
            h, = v["after"]["hero"]
            lcp = v["after"]["lcp"][-1]
            assert (h["id"], h["render"]) == (lcp["id"], lcp["render"])
            assert 0 < h["render"] < v["before"]["at"] and h["id"] == "kino-hero"
            key = scene, link, cache, rep, arm
            assert key not in times
            times[key] = h["render"]
    assert measured == result["measured"]
    assert len(times) == 1440 == result["visits"] and len(bills) == 240
    ids, controls = sorted(photos), LABELS[:-1]
    draws = samples(len(ids), SEED)
    by_size, by_time = {}, {}
    for cache, arm in product(CACHES, LABELS):
        for k, total in result["bytes"][cache][arm].items():
            assert total == sum(bills[i, cache, arm][k] for i in ids)
        if arm == "cached" or cache != "cold":
            continue
        printed = result["bytes"]["contrasts"][arm]
        pairs = [[(bills[i, cache, k]["body"],) for k in ("cached", arm)] for i in ids]
        by_size[arm] = compare(pairs, printed, draws, 28, speed=False)
    for link, cache in product(LINKS, CACHES):
        cell = result["cells"][f"{link}/{cache}"]
        for arm in LABELS:
            q = quantiles(times[i, link, cache, j, arm] for i, j in product(ids, (0, 1)))
            assert q == cell["arms"][arm]["hero"]
        for arm in controls:
            pairs = [[tuple(times[i, link, cache, j, k] for j in (0, 1)) for k in ("cached", arm)] for i in ids]
            by_time[link, cache, arm] = compare(pairs, cell["contrasts"][arm], draws, 28, speed=True)
    transfer = by_size["avif"] and by_size["webp"]
    speed = all(by_time["regular", "cold", arm] for arm in controls[:3])
    extended = transfer and speed and by_size["jxl"] and by_time["regular", "cold", "jxl"]
    broad = all(by_time[link, "cold", arm] for link, arm in product(LINKS, controls))
    assert result["decision"] == dict(valid=True, transfer=transfer, speed=speed, both=speed and transfer,
                                      includingJxl=extended, broadSpeed=broad)
    print("Replayed 384 preflights, 1440 timed visits, 240 response bills, 28 intervals and all decisions.")


if __name__ == "__main__":
    audit()
