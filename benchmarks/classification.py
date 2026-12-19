"""Classification benchmark: LAC vs APS vs RAPS sets on overlapping Gaussian blobs.

Run: python benchmarks/classification.py
"""

from __future__ import annotations

import numpy as np

from predset import (
    APS,
    LAC,
    RAPS,
    SoftmaxRegression,
    SplitConformalClassifier,
    mean_set_size,
    set_coverage,
    singleton_rate,
)
from predset.datasets import gaussian_blobs

ALPHA = 0.1
REPS = 50


def main() -> None:
    scores = {"LAC": LAC, "APS": APS, "RAPS (lam=0.1, k=1)": lambda: RAPS(0.1, 1)}
    stats: dict[str, list[tuple[float, float, float]]] = {k: [] for k in scores}
    for rep in range(REPS):
        d = gaussian_blobs(4000, n_classes=8, spread=1.2, seed=rep)
        tr, ca, te = slice(0, 1000), slice(1000, 2000), slice(2000, 4000)
        for name, make in scores.items():
            cp = SplitConformalClassifier(SoftmaxRegression(), make(), seed=rep)
            cp.fit(d.X[tr], d.y[tr]).calibrate(d.X[ca], d.y[ca])
            sets = cp.predict_set(d.X[te], ALPHA)
            stats[name].append(
                (set_coverage(sets, d.y[te]), mean_set_size(sets), singleton_rate(sets))
            )
    print(f"8-class blobs (spread 1.2), alpha={ALPHA}, {REPS} repeats, calib=1000, test=2000\n")
    print(f"| score | coverage (target {1 - ALPHA:.2f}) | mean set size | singleton rate |")
    print("|---|---|---|---|")
    for name, rows in stats.items():
        m = np.mean(rows, axis=0)
        print(f"| {name} | {m[0]:.3f} | {m[1]:.3f} | {m[2]:.3f} |")


if __name__ == "__main__":
    main()
