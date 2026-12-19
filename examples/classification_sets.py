"""Prediction sets with a guaranteed 90% coverage, and what ambiguity does to set size.

Run: python examples/classification_sets.py
"""

from __future__ import annotations

from predset import APS, SoftmaxRegression, SplitConformalClassifier, mean_set_size, set_coverage
from predset.datasets import gaussian_blobs

for spread in (0.5, 1.0, 1.5):
    d = gaussian_blobs(6000, n_classes=6, spread=spread, seed=1)
    cp = SplitConformalClassifier(SoftmaxRegression(), APS(), seed=0)
    cp.fit(d.X[:2000], d.y[:2000]).calibrate(d.X[2000:4000], d.y[2000:4000])
    sets = cp.predict_set(d.X[4000:], alpha=0.1)
    print(
        f"spread={spread}: coverage={set_coverage(sets, d.y[4000:]):.3f} "
        f"mean set size={mean_set_size(sets):.2f}"
    )
