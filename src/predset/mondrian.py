"""Mondrian (group-conditional) conformal prediction.

Plain split conformal only guarantees *marginal* coverage: averaged over the whole
population, so a minority group can be systematically under-covered. Mondrian conformal
calibrates a separate threshold inside each category (Vovk et al., 2003), giving coverage
``>= 1 - alpha`` *within every category*, at the price of fewer calibration points per
threshold (a category with fewer than ``1 / alpha - 1`` points gets an infinite threshold).
"""

from __future__ import annotations

from typing import Self

import numpy as np
import numpy.typing as npt

from predset.classification import SplitConformalClassifier
from predset.classifiers import as_labels
from predset.models import as_2d
from predset.quantile import conformal_quantile
from predset.regression import SplitConformalRegressor

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]
BoolArray = npt.NDArray[np.bool_]


def _as_groups(groups: npt.ArrayLike, n_rows: int) -> IntArray:
    g = np.asarray(groups)
    if g.ndim != 1 or g.shape[0] != n_rows:
        raise ValueError(f"expected {n_rows} group labels, got shape {g.shape}")
    if not np.issubdtype(g.dtype, np.integer):
        raise ValueError("group labels must be integers")
    out: IntArray = g.astype(np.intp)
    return out


class MondrianConformalRegressor:
    """Per-group conformal intervals on top of a :class:`SplitConformalRegressor`."""

    def __init__(self, base: SplitConformalRegressor) -> None:
        self.base = base
        self.group_scores_: dict[int, FloatArray] = {}

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        self.base.fit(X, y)
        return self

    def calibrate(self, X: npt.ArrayLike, y: npt.ArrayLike, groups: npt.ArrayLike) -> Self:
        """Score the calibration set and bucket the scores by group."""
        Xa = as_2d(X)
        g = _as_groups(groups, Xa.shape[0])
        self.base.calibrate(Xa, y)
        assert self.base.calibration_scores_ is not None
        scores = self.base.calibration_scores_
        self.group_scores_ = {int(k): scores[g == k] for k in np.unique(g)}
        return self

    def threshold(self, group: int, alpha: float) -> float:
        """Threshold for one group; unseen groups get ``+inf`` (no calibration data)."""
        if not self.group_scores_:
            raise RuntimeError("call calibrate() before predicting intervals")
        scores = self.group_scores_.get(int(group))
        if scores is None:
            return float("inf")
        return conformal_quantile(scores, alpha)

    def predict_interval(
        self, X: npt.ArrayLike, groups: npt.ArrayLike, alpha: float = 0.1
    ) -> tuple[FloatArray, FloatArray]:
        Xa = as_2d(X)
        g = _as_groups(groups, Xa.shape[0])
        pred = self.base.predict(Xa)
        lower = np.empty(Xa.shape[0])
        upper = np.empty(Xa.shape[0])
        for k in np.unique(g):
            mask = g == k
            lo, hi = self.base.score.interval(pred[mask], self.threshold(int(k), alpha))
            lower[mask], upper[mask] = lo, hi
        return lower, upper


class ClassConditionalClassifier:
    """Label-conditional prediction sets: ``P(Y in C(X) | Y = k) >= 1 - alpha`` for each ``k``.

    Calibrates one threshold per true class using only that class's calibration examples.
    Useful when rare classes matter (e.g. diagnosis) and marginal coverage would hide them.
    """

    def __init__(self, base: SplitConformalClassifier) -> None:
        self.base = base
        self.class_scores_: dict[int, FloatArray] = {}
        self._n_classes = 0

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        self.base.fit(X, y)
        return self

    def calibrate(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        Xa = as_2d(X)
        labels = as_labels(y, Xa.shape[0])
        self.base.calibrate(Xa, labels)
        assert self.base.calibration_scores_ is not None
        scores = self.base.calibration_scores_
        self.class_scores_ = {int(k): scores[labels == k] for k in np.unique(labels)}
        self._n_classes = self.base.predict_proba(Xa[:1]).shape[1]
        return self

    def thresholds(self, alpha: float) -> FloatArray:
        """Per-class thresholds; classes unseen in calibration get ``+inf``."""
        if not self.class_scores_:
            raise RuntimeError("call calibrate() before predicting sets")
        out = np.full(self._n_classes, np.inf)
        for k, s in self.class_scores_.items():
            out[k] = conformal_quantile(s, alpha)
        return out

    def predict_set(self, X: npt.ArrayLike, alpha: float = 0.1) -> BoolArray:
        q = self.thresholds(alpha)
        proba = self.base.predict_proba(X)
        matrix = self.base.score.matrix(proba, self.base._noise(proba.shape[0]))
        out: BoolArray = matrix <= q[None, :]
        return out
