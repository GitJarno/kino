"""Stand-alone statistical checks shared by the public Kodak verification scripts.

Node supplies Brotli decompression and separately prints the JS reports
we compare against. All assignments, costs, order statistics and paired
bootstrap calculations here use only Python's standard library.
"""

from hashlib import sha256, shake_256
from itertools import count, product
import json
from math import ceil
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
CACHES = ("cold", "repeat")
LINKS = ("constrained", "regular", "fast")
DRAWS = 60000


def node(*args):
    env = dict(os.environ, NODE_PATH="", NODE_OPTIONS="")
    return subprocess.check_output(["node", *args], cwd=ROOT, env=env)


def read(path, digest):
    if not __debug__:
        raise RuntimeError("run without -O so that checks remain enabled")
    assert sha256(path.read_bytes()).hexdigest() == digest, path.name
    return json.loads(node("-e", "process.stdout.write(require('node:zlib').brotliDecompressSync("
                           "require('node:fs').readFileSync(process.argv[1])))", path))


def schedule(scenes, labels, seed, prefix):
    """Reversed second passes with deterministic digest salts."""
    def key(s):
        return sha256(f"{seed}/{s}".encode()).digest()

    for run in range(2):
        pairs = sorted(product(scenes, LINKS), key=lambda p: key(f"{prefix}{run}/{p[0]}/{p[1]}"))
        for j, (scene, link) in enumerate(pairs):
            order = sorted(labels, key=lambda a: key(f"{scene}/{link}/{a}"), reverse=bool(run))
            for arm in order:
                yield j + run * len(pairs), scene, link, run, arm


def charge(visit, routes, *, programme=False):
    """Derive the bill from sent bodies. Check the browser saw each one."""
    requests = visit["requests"]
    last = visit["final" if programme else "after"]
    timing = last["navigation"] + last["resources"]
    transfer = [r for r in timing if r["path"] != "blob" and r["transfer"] > 0]
    assert all(r["protocol"] == "h2" for r in transfer)
    paths = [r["path"] for r in requests]
    assert sorted(paths) == sorted(set(paths)) == sorted(r["path"] for r in transfer)
    for r in requests:
        assert routes[r["path"]] == {"bytes": r["bytes"], "sha256": r["hash"]}
    end = visit.get("firstRequests", len(paths))
    assert end == len(paths)
    bill = {r["path"]: r["bytes"] for r in requests[:end]}
    image = sum(n for k, n in bill.items() if k.startswith("/image."))
    decoder = bill.get("/decoder.js", 0)
    total = sum(bill.values())
    assert bool(image) == (visit["cache"] == "cold")
    assert not any(k.startswith("/fallback") for k in paths)
    assert total == bill["/"] + image + decoder
    return dict(body=total, image=image, document=bill["/"], decoder=decoder, count=end, fallback=0)


def quantiles(data):
    a = sorted(data)
    return {f"p{p}": a[(len(a) * p - 1) // 100] for p in (50, 75, 90, 95)}


def samples(n, seed):
    """Use complete cycles only, rejecting the partial unsigned range."""
    cutoff = 2 ** 32 // n * n

    def stream():
        for page in count():
            data = shake_256(f"kino-web-bootstrap/{page}/{seed}".encode()).digest(65536)
            for i in range(0, len(data), 4):
                x = int.from_bytes(data[i:i + 4], "big")
                if x < cutoff:
                    yield x % n

    source = stream()
    return [bytes(next(source) for _ in range(n)) for _ in range(DRAWS)]


def compare(rows, contrasts, draws, family, *, speed):
    """Each row is one photo. Both observations follow each sampled ID."""
    n = len(rows)
    assert all(len(a) == len(b) == (2 if speed else 1) for a, b in rows)
    first, second = zip(*rows)
    a = [v for row in first for v in row]
    b = [v for row in second for v in row]
    wins = sum(x < y for x, y in zip(a, b))
    ties = sum(x == y for x, y in zip(a, b))
    assert (contrasts["n"], contrasts["wins"], contrasts["ties"], contrasts["losses"]) == (
        len(a), wins, ties, len(a) - wins - ties)
    if speed:
        rank = (3 * 2 * n - 1) // 4

        def value(values, draw):
            return sorted(x for i in draw for x in values[i])[rank]

        ratios = [value(first, d) / value(second, d) for d in draws]
        p, q = quantiles(a), quantiles(b)
        point = p["p75"] / q["p75"]
        median, tail = p["p50"] / q["p50"], p["p90"] / q["p90"]
        assert contrasts["median"] == median and contrasts["tail"] == tail
    else:
        point = sum(a) / sum(b)
        ratios = [sum(a[i] for i in d) / sum(b[i] for i in d) for d in draws]
    ratios.sort()
    upper = ratios[ceil(DRAWS * (1 - 0.05 / family)) - 1]
    assert contrasts["ratio"] == point
    assert contrasts["nominal"] == [ratios[1499], ratios[58499]]
    assert contrasts["upper"] == upper
    extra = median < 1 and tail <= 1.05 if speed else point <= .95 and wins >= 18
    assert contrasts["pass"] == (upper < .95 and extra)
    return contrasts["pass"]
