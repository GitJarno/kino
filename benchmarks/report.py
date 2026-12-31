"""Aggregate scene JSONL files into per-profile BD-rate Markdown and JSON."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean

if __package__:
    from .metrics import METRICS, LOWER, bd_rate
else:
    from metrics import METRICS, LOWER, bd_rate


def load(root):
    for path in sorted(Path(root).rglob("*.jsonl")):
        for i, line in enumerate(path.read_text().splitlines(), 1):
            if line.strip():
                row = json.loads(line)
                if not all(key in row for key in ("scene", "codec", "bytes", "metrics")):
                    raise ValueError(f"{path}:{i}: incomplete benchmark row")
                yield row


def compare(anchor, test, metric):
    def series(curve):
        return [r["bytes"] for r in curve], [r["metrics"].get(metric) for r in curve]
    x, y = series(anchor)
    a, b = series(test)
    pct, reason = bd_rate(x, y, a, b, lower_is_better=metric in LOWER)
    if not anchor or not test:
        reason = "missing anchor" if not anchor else "missing test"
    elif all(v is None for v in y) or all(v is None for v in b):
        reason = "metric unavailable or infinite"
    return dict(percent=pct, reason=reason,
                anchor_scores=sum(v is not None for v in y), test_scores=sum(v is not None for v in b))


def aggregate(rows):
    scenes = defaultdict(lambda: defaultdict(list))
    hashes, versions = {}, {}
    profiles, anchors = set(), set()
    for r in rows:
        scene = r["scene"]
        kino = r["codec"].lower().lstrip(".") == "kino"
        name = r.get("profile", "KNP3") if kino else r["variant"]
        (profiles if kino else anchors).add(name)
        if r.get("reference_sha256"):
            if hashes.setdefault(scene, r["reference_sha256"]) != r["reference_sha256"]:
                raise ValueError(f"Different source images for {scene}")
        if not kino:
            settings = r.get("settings", {})
            signature = {k: v for k, v in settings.items() if k != "crf"}
            if versions.setdefault(name, signature) != signature:
                raise ValueError(f"Mixed encoder settings for {name}")
        scenes[scene][(kino, name)].append(r)
    if not profiles or not anchors:
        raise ValueError("Need .kino and rival JSONL points")
    results = []
    for profile in sorted(profiles):
        for anchor in sorted(anchors):
            details = {}
            for scene, curves in sorted(scenes.items()):
                ref, test = curves.get((False, anchor), []), curves.get((True, profile), [])
                details[scene] = {m: compare(ref, test, m) for m in METRICS}
            means = {}
            for metric in METRICS:
                values = [d[metric]["percent"] for d in details.values()
                          if d[metric]["percent"] is not None]
                geo = 100 * math.expm1(fmean(math.log1p(v/100) for v in values)) if values else None
                means[metric] = dict(n=len(values), total=len(details),
                                     arithmetic=fmean(values) if values else None, geometric=geo)
            results.append(dict(profile=profile, anchor=anchor, scenes=details, means=means))
    return dict(unit="percent", negative="fewer .kino bytes", anchors=versions,
                references=hashes, comparisons=results)


def markdown(report):
    def fmt(x):
        return "—" if x is None else f"{x:+.2f}%"

    def row(name, values):
        return "| " + str(name).replace("|", "\\|") + " | " + " | ".join(values) + " |"

    lines = ["# KNP3 v1 BD-rate", "",
             "Negative values indicate smaller .kino files. Means weight scenes equally. "
             "Geometric means use rate ratios. Dashes mark unavailable comparisons. "
             "See JSON for the reason in each cell.", ""]
    for pair in report["comparisons"]:
        lines += [f"## {pair['profile']} vs {pair['anchor']}", "",
                  row("Scene", METRICS), row("---", ["---:"]*len(METRICS))]
        for name, stats in pair["scenes"].items():
            lines.append(row(name, [fmt(stats[m]["percent"]) for m in METRICS]))
        for key in ("geometric", "arithmetic"):
            lines.append(row(key.title(), [fmt(pair["means"][m][key]) for m in METRICS]))
        lines.append(row("Scenes used", [f"{v['n']}/{v['total']}" for v in pair["means"].values()]))
        lines.append("")
    return "\n".join(lines)


def write(root, out):
    report = aggregate(load(root))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    (out/"report.md").write_text(markdown(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory of scene JSONL files")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    write(args.root, args.out_dir)
