"""Venn-Abers calibration of binary classifier scores (Vovk & Petej, 2014).

An isotonic calibrator is fitted twice per test point, once with the test point tentatively
labelled 0 and once labelled 1. The two fits give a probability interval ``[p0, p1]`` that is
guaranteed to contain a calibrated probability under exchangeability, and the merged
``p1 / (1 - p0 + p1)`` is a well-calibrated point estimate. The width ``p1 - p0`` is an honest
signal of how little data supports the score.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def pool_adjacent_violators(y: FloatArray, w: FloatArray | None = None) -> FloatArray:
    """Non-decreasing least-squares fit of ``y`` (already ordered by the covariate)."""
    n = y.size
    weights = np.ones(n) if w is None else w
    means = np.empty(n)
    wsum = np.empty(n)
    counts = np.empty(n, dtype=np.intp)
    top = -1
    for i in range(n):
        top += 1
        means[top], wsum[top], counts[top] = y[i], weights[i], 1
        while top > 0 and means[top - 1] >= means[top]:
            total = wsum[top - 1] + wsum[top]
            means[top - 1] = (means[top - 1] * wsum[top - 1] + means[top] * wsum[top]) / total
            wsum[top - 1] = total
            counts[top - 1] += counts[top]
            top -= 1
    return np.repeat(means[: top + 1], counts[: top + 1])


class VennAbers:
    """Binary Venn-Abers predictor over one-dimensional scores."""

    def __init__(self) -> None:
        self._scores: FloatArray | None = None
        self._labels: FloatArray | None = None

    def fit(self, scores: npt.ArrayLike, labels: npt.ArrayLike) -> Self:
        s = np.asarray(scores, dtype=np.float64).ravel()
        y = np.asarray(labels, dtype=np.float64).ravel()
        if s.shape != y.shape:
            raise ValueError(f"scores and labels differ in shape: {s.shape} vs {y.shape}")
        if s.size == 0:
            raise ValueError("need at least one calibration example")
        if not np.isfinite(s).all():
            raise ValueError("scores must be finite")
        if not np.isin(y, (0.0, 1.0)).all():
            raise ValueError("labels must be 0 or 1")
        order = np.argsort(s, kind="stable")
        self._scores, self._labels = s[order], y[order]
        return self

    def predict_interval(self, scores: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Lower and upper calibrated probabilities ``(p0, p1)`` of class 1."""
        if self._scores is None or self._labels is None:
            raise RuntimeError("call fit() before predicting")
        t = np.asarray(scores, dtype=np.float64).ravel()
        if not np.isfinite(t).all():
            raise ValueError("scores must be finite")
        # The fit depends on a test score only through its insertion position, so solve
        # once per distinct position and share the result between test points.
        positions = np.searchsorted(self._scores, t, side="left")
        unique, inverse = np.unique(positions, return_inverse=True)
        lo, hi = np.empty(unique.size), np.empty(unique.size)
        for k, pos in enumerate(unique):
            labels = np.insert(self._labels, pos, 0.0)
            lo[k] = pool_adjacent_violators(labels)[pos]
            labels[pos] = 1.0
            hi[k] = pool_adjacent_violators(labels)[pos]
        return lo[inverse], hi[inverse]

    def predict_proba(self, scores: npt.ArrayLike) -> FloatArray:
        """Merged calibrated probability of class 1: ``p1 / (1 - p0 + p1)``."""
        p0, p1 = self.predict_interval(scores)
        return np.asarray(p1 / (1.0 - p0 + p1), dtype=np.float64)
