"""Recalculate the archived BD-rates from the recorded byte counts and scores."""

import json
from math import isclose
from pathlib import Path

if __package__:
    from .report import aggregate
else:
    from report import aggregate


def points(scenes):
    for name, scene in scenes.items():
        for point in scene["kino"]:
            yield dict(point, scene=name, codec="kino")
        for variant, curve in scene["rivals"].items():
            for point in curve:
                yield dict(point, scene=name, codec="anchor", variant=variant)


def check(archive):
    report = aggregate(points(archive["scenes"]))
    pairs = {(p["profile"], p["anchor"]): p for p in report["comparisons"]}
    count = 0
    for recorded in archive["bd_rate_comparisons"]:
        key = recorded["profile"], recorded["anchor"]
        actual = pairs.pop(key)
        if recorded["means"].keys() != actual["means"].keys():
            raise ValueError(f"{key}: metric set changed")
        scene_names = {name for name, data in archive["scenes"].items()
                       if any(point["profile"] == key[0] for point in data["kino"])}
        if scene_names != recorded["scenes"].keys():
            raise ValueError(f"{key}: scene set changed")
        for metric, mean in recorded["means"].items():
            computed = actual["means"][metric]
            if computed["n"] != mean["n"]:
                raise ValueError(f"{key} {metric}: scene count changed")
            for field in ("geometric", "arithmetic"):
                compare(mean[field], computed[field], f"{key} {metric} {field}")
            for name, scores in recorded["scenes"].items():
                compare(scores[metric]["percent"], actual["scenes"][name][metric]["percent"],
                        f"{key} {metric} {name}")
        count += 1
        score = actual["means"]["ssimulacra2"]
        print(f"{key[0]:20} {key[1]:26} {score['geometric']:+7.2f}%  n={score['n']}")
    if not count or any(p["means"]["ssimulacra2"]["n"] for p in pairs.values()):
        raise ValueError("Incomplete set of archived comparisons")
    print(f"Verified {count} comparisons. Displayed metric: SSIMULACRA2 BD-rate.")


def compare(expected, actual, label):
    if expected is None or actual is None:
        if expected is actual:
            return
    elif isclose(expected, actual, abs_tol=1e-8):
        return
    raise ValueError(f"{label}: archived {expected}, computed {actual}")


if __name__ == "__main__":
    check(json.loads(Path(__file__).with_name("results_summary.json").read_text()))
