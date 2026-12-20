"""Rebuild the quality and runtime comparisons using only the standard library."""

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
SIZES = {"lsrw": 50, "sice": 58, "NPE": 8, "MEF": 17, "DICM": 69, "LIME": 10, "VV": 24}
MODELS = sorted(
    [
        "Zero-DCE",
        "SCI",
        "IAT",
        "Retinexformer",
        "HVI-CIDNet",
        "PairLIE",
        "Zero-DCE++",
        "PSENet",
        "FourLLIE",
    ]
)
CALLS = {"original": 1, "gain": 4, "rfr": 5, "spa": 10, "scalar": 1, "full": 1}
METRICS = ("qalign", "musiq", "niqe", "clipiqa", "brisque")
SIGNS = (1, 1, -1, 1, -1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def files():
    manifest = ROOT / "SHA256SUMS"
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(
            ROOT in path.parents and sha(path) == expected,
            f"Checksum mismatch for {name}",
        )
    print("Release checksums OK")


def rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def read_cases():
    cases = defaultdict(dict)
    photos = {}
    for r in rows("per_image.csv"):
        d, k, m, a = (r[f] for f in ("dataset", "key", "model", "method"))
        require(d in SIZES and m in MODELS and a in CALLS, f"Unknown entry {d} {m} {a}")
        key = (d, k, m)
        require(a not in cases[key], f"Duplicate {key} {a}")
        require(int(r["calls"]) == CALLS[a], f"Forward count changed for {key} {a}")
        for field in ("source_sha", "rgb_sha"):
            require(re.fullmatch("[0-9a-f]{64}", r[field]), f"Malformed hash at {key}")
        shape = (int(r["h"]), int(r["w"]), 3)
        identity = (r["source_sha"], shape)
        require(
            photos.setdefault((d, k), identity) == identity, f"Unpaired photo {key}"
        )
        r["scores"] = tuple(float(r[j]) for j in METRICS)
        require(all(map(math.isfinite, r["scores"])), f"Nonfinite score {key}")
        for field in ("ms", "peak_mib"):
            value = r[field]
            require(
                value == ""
                if a == "scalar"
                else math.isfinite(float(value)) and float(value) > 0,
                f"Invalid {field} {key}",
            )
        cases[key][a] = r
    require(
        len(set(photos.values())) == sum(SIZES.values()), "Repeated or missing source"
    )
    for d, n in SIZES.items():
        require(sum(s == d for s, _ in photos) == n, f"Wrong count for {d}")
    require(
        len(cases) == len(photos) * len(MODELS)
        and all(set(v) == set(CALLS) for v in cases.values()),
        "Incomplete model or method coverage",
    )
    return cases


def mean_vectors(values):
    return tuple(map(fmean, zip(*values)))


def gains(after, before):
    return tuple(100 * s * (x - y) / abs(y) for s, x, y in zip(SIGNS, after, before))


def aggregate(group):
    scores = {a: mean_vectors(r[a]["scores"] for r in group) for a in CALLS}
    return {a: gains(v, scores["original"]) for a, v in scores.items()}


def compare(cases):
    groups = defaultdict(list)
    domains = defaultdict(list)
    for (d, _, m), r in cases.items():
        groups[d, m].append(r)
        domains[d].append(r)
    cells = [aggregate(g) for g in groups.values()]
    domain = [aggregate(g) for g in domains.values()]
    ref = {r["method"]: r for r in rows("overall.csv")}
    report = {}
    print(
        "Method        Q-Align    MUSIQ     NIQE CLIP-IQA  BRISQUE   Mean-3   Mean-5       ms  avg MiB"
    )
    for a in CALLS:
        v = mean_vectors(d[a] for d in domain)
        report[a] = v
        perf = "       --       --"
        if a != "scalar":
            ms, mem = [
                fmean(float(r[a][f]) for r in cases.values())
                for f in ("ms", "peak_mib")
            ]
            perf = f"{ms:9.2f}{mem:9.2f}"
            for field, value in zip(
                [*["gain_" + j for j in METRICS], "gain_G", "ms_mean", "peak_mean"],
                (*v, fmean(v[:3]), ms, mem),
            ):
                require(
                    abs(value - float(ref[a][field])) < 1e-7,
                    f"Summary mismatch {a} {field}",
                )
        print(
            f"{a:12}"
            + "".join(f"{t:9.3f}" for t in (*v, fmean(v[:3]), fmean(v)))
            + perf
        )
    for row in rows("full_vs_controls_comparisons.csv"):
        j = METRICS.index(row["metric"])
        value = report["full"][j] - report[row["comparator"]][j]
        require(abs(value - float(row["relative_pp"])) < 1e-7, "Control mismatch")
    image_wins = sum(
        all(
            s * (x - y) > 0
            for x, y, s in zip(r["full"]["scores"], r["original"]["scores"], SIGNS)
        )
        for r in cases.values()
    )
    wins = (
        sum(min(d["full"]) > 0 for d in domain),
        sum(min(c["full"]) > 0 for c in cells),
        image_wins,
    )
    require(wins == (7, 24, 422), f"Different joint counts {wins}")
    print(
        f"All five improve vs original in {wins[0]}/7 datasets, {wins[1]}/63 cells and {wins[2]}/{len(cases)} model-image pairs."
    )
    return report


def archives(cases, folder):
    meta = json.loads((DATA / "checkpoints.json").read_text())
    for model in MODELS:
        path = folder / (model + ".zip")
        require(sha(path) == meta[model]["archive"], f"Damaged archive {model}")
        with ZipFile(path) as z:
            index = json.loads(z.read("index.json"))
            require(
                index["checkpoint"] == meta[model]["checkpoint"]
                and index["model"] == model
                and len(index["images"]) == 236,
                f"Invalid edit index {model}",
            )
            members = set(z.namelist())
            for (ds, key, m), methods in cases.items():
                if m != model:
                    continue
                row = methods["full"]
                rec = index["images"][row["source_sha"]]
                require(
                    (rec["dataset"], rec["key"], rec["output"], rec["shape"])
                    == (ds, key, row["rgb_sha"], [int(row["h"]), int(row["w"]), 3]),
                    f"Edit mismatch for {model} {key}",
                )
                require(
                    all(
                        item["entry"] in members for item in rec["parameters"].values()
                    ),
                    "Missing parameter array",
                )
        print(f"{model:16} 236 input/output hash pairs OK")


def bursts():
    b = list(rows("burst_records.csv"))
    require(
        len({(r["model"], r["arm"], r["scene"]) for r in b}) == len(b) == 360,
        "Burst coverage mismatch",
    )
    for key in ("relative", "persistent", "mean"):
        before, after = [
            fmean(float(r[key]) for r in b if r["arm"] == method)
            for method in ("original", "full")
        ]
        value = 100 * (after / before - 1)
        ref = next(
            r
            for r in rows("burst_stats.csv")
            if r["method"] == "full" and r["base"] == "original" and r["outcome"] == key
        )
        require(abs(value - float(ref["change"])) < 1e-7, "Burst mismatch")
        print(f"Burst {key:12} {value:+.3f}%")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--edits", type=Path, help="Directory with the nine delta archives")
    args = p.parse_args()
    files()
    cases = read_cases()
    compare(cases)
    bursts()
    if args.edits or (ROOT / "edits").is_dir():
        archives(cases, args.edits or ROOT / "edits")
    print("PASS")
