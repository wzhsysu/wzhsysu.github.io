"""Recompute simultaneous intervals for the five quality measures."""

import numpy as np

from verify import METRICS, MODELS, SIGNS, SIZES, read_cases, rows

ARMS = ("full", "original", "scalar", "rfr", "gain", "spa")


def bootstrap(cases, draws=100000, seed=8803, batch=2000):
    rng = np.random.default_rng(seed)
    boot = np.zeros((draws, len(ARMS) - 1, len(METRICS)))
    for dataset, n in SIZES.items():
        keys = sorted({key for d, key, m in cases if d == dataset})
        values = np.array(
            [
                [[cases[dataset, k, m][a]["scores"] for a in ARMS] for m in MODELS]
                for k in keys
            ]
        ).mean(axis=1)
        strata = ("Huawei", "Nikon") if dataset == "lsrw" else ("",)
        for start in range(0, draws, batch):
            block = boot[start : start + batch]
            weights = np.zeros((len(block), n))
            for label in strata:
                selected = np.array([key.startswith(label) for key in keys])
                count = selected.sum()
                weights[:, selected] = rng.multinomial(
                    count, np.ones(count) / count, size=len(block)
                )
            if not np.all(weights.sum(1) == n):
                raise ValueError("Unrecognized camera stratum")
            avg = (weights @ values.reshape(n, -1)).reshape(
                len(block), len(ARMS), len(METRICS)
            ) / n
            block += (
                100
                * np.array(SIGNS)
                * (avg[:, :1] - avg[:, 1:])
                / abs(avg[:, 1:2])
                / len(SIZES)
            )
    return boot


if __name__ == "__main__":
    cases = read_cases()
    primary = bootstrap(cases, 10000, 8703, 10000)[:, :, :3].mean(axis=2)
    # Each column measures Full minus the named control. Subtract two of these
    # columns to recover a control-vs-original contrast on the same resamples.
    contrasts = {a: primary[:, i] for i, a in enumerate(ARMS[1:])}
    contrasts["full"] = np.zeros(len(primary))
    for r in rows("paired.csv"):
        diff = contrasts[r["b"]] - contrasts[r["a"]]
        pair = np.percentile(diff, [2.5, 97.5])
        np.testing.assert_allclose(
            pair, [float(r["G_lo"]), float(r["G_hi"])], atol=1e-7, rtol=0
        )
        print(f"{r['a']} vs {r['b']}  G 95% [{pair[0]:+.3f}, {pair[1]:+.3f}]")
    bounds = np.percentile(bootstrap(cases), [0.5, 99.5], axis=0)
    for r in rows("full_vs_controls_comparisons.csv"):
        m, j = r["comparator"], r["metric"]
        pair = bounds[:, ARMS.index(m) - 1, METRICS.index(j)]
        np.testing.assert_allclose(
            pair, [float(r[k]) for k in ("lower99", "upper99")], atol=1e-7, rtol=0
        )
        print(
            f"{m:10} {j:10} {float(r['relative_pp']):+.3f} [{pair[0]:+.3f}, {pair[1]:+.3f}]"
        )
    print("PASS • 25 paired intervals, 100,000 draws")
