"""Venn-Abers calibration of an overconfident classifier, versus raw scores and Platt scaling.

Data: two overlapping Gaussian classes in 5 dimensions. Raw scores come from an
unregularised logistic model trained on only 100 points (overconfident). Then 500
calibration points, 1000 test points, 15 repeats.

Run: python benchmarks/calibration.py   (about ten seconds)
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from predset import (
    SoftmaxRegression,
    VennAbers,
    brier_score,
    expected_calibration_error,
    log_loss,
)
from predset.datasets import gaussian_blobs

FloatArray = npt.NDArray[np.float64]


def logit_scores(clf: SoftmaxRegression, X: FloatArray) -> FloatArray:
    proba = np.clip(clf.predict_proba(X), 1e-9, 1.0 - 1e-9)
    return np.asarray(np.log(proba[:, 1]) - np.log(proba[:, 0]))


def platt(s: FloatArray, y: FloatArray, t: FloatArray) -> FloatArray:
    """Sigmoid of an affine map of the score, fitted by Newton iterations on log loss."""
    z = np.column_stack([np.ones_like(s), s])
    w = np.zeros(2)
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-z @ w))
        hess = (z * (p * (1 - p))[:, None]).T @ z + 1e-9 * np.eye(2)
        w -= np.linalg.solve(hess, z.T @ (p - y))
    return np.asarray(1.0 / (1.0 + np.exp(-(w[0] + w[1] * t))))


rows: dict[str, list[tuple[float, float, float]]] = {"raw": [], "Platt": [], "Venn-Abers": []}
widths = []
for seed in range(15):
    d = gaussian_blobs(1600, n_classes=2, n_features=5, spread=2.2, seed=seed)
    y = d.y.astype(float)
    clf = SoftmaxRegression(l2=0.0).fit(d.X[:100], d.y[:100])
    s_cal, s_test = logit_scores(clf, d.X[100:600]), logit_scores(clf, d.X[600:])
    y_cal, y_test = y[100:600], y[600:]
    va = VennAbers().fit(s_cal, y_cal)
    p0, p1 = va.predict_interval(s_test)
    widths.append(float(np.mean(p1 - p0)))
    candidates = {
        "raw": 1.0 / (1.0 + np.exp(-s_test)),
        "Platt": platt(s_cal, y_cal, s_test),
        "Venn-Abers": va.predict_proba(s_test),
    }
    for name, p in candidates.items():
        rows[name].append(
            (brier_score(p, y_test), log_loss(p, y_test), expected_calibration_error(p, y_test))
        )

print("| probabilities | Brier | log loss | ECE (10 bins) |")
print("|---|---|---|---|")
for name, vals in rows.items():
    b, ll, ece = np.mean(vals, axis=0)
    print(f"| {name} | {b:.4f} | {ll:.4f} | {ece:.4f} |")
print(f"\nmean Venn-Abers interval width (p1 - p0): {np.mean(widths):.4f}")
