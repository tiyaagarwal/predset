"""Weighted conformal prediction under covariate shift (Tibshirani et al., 2019).

If calibration data come from ``P_X`` but test points from ``Q_X`` (same ``P(Y | X)``),
exchangeability fails and split conformal can under-cover. Weighting each calibration score
by the likelihood ratio ``w(x) = dQ/dP (x)`` restores the guarantee: the threshold for a
test point ``x`` is the ``1 - alpha`` quantile of the calibration scores weighted by
``w(x_i)`` plus a point mass ``w(x)`` at ``+inf``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Self

import numpy as np
import numpy.typing as npt

from predset.classifiers import SoftmaxRegression
from predset.models import as_2d
from predset.quantile import weighted_conformal_quantiles
from predset.regression import SplitConformalRegressor

FloatArray = npt.NDArray[np.float64]

WeightFn = Callable[[FloatArray], FloatArray]


class LogisticDensityRatio:
    """Estimate ``w(x) = q(x) / p(x)`` by classifying source (0) vs target (1) samples.

    By Bayes' rule ``q(x)/p(x) = [P(t | x) / P(s | x)] * (n_s / n_t)``. Weights are clipped to
    ``max_weight`` to bound variance (the usual bias/variance trade-off).
    """

    def __init__(self, *, max_weight: float = 50.0, l2: float = 1e-4) -> None:
        if max_weight <= 0:
            raise ValueError("max_weight must be positive")
        self.max_weight = max_weight
        self._clf = SoftmaxRegression(l2=l2)
        self._prior_ratio = 1.0

    def fit(self, X_source: npt.ArrayLike, X_target: npt.ArrayLike) -> Self:
        xs, xt = as_2d(X_source), as_2d(X_target)
        if xs.shape[1] != xt.shape[1]:
            raise ValueError("source and target must have the same number of features")
        if xs.shape[0] == 0 or xt.shape[0] == 0:
            raise ValueError("source and target samples must be non-empty")
        labels = np.concatenate([np.zeros(xs.shape[0]), np.ones(xt.shape[0])]).astype(np.intp)
        self._clf.fit(np.vstack([xs, xt]), labels)
        self._prior_ratio = xs.shape[0] / xt.shape[0]
        return self

    def __call__(self, X: npt.ArrayLike) -> FloatArray:
        p = self._clf.predict_proba(as_2d(X))
        w = p[:, 1] / np.maximum(p[:, 0], 1e-12) * self._prior_ratio
        out: FloatArray = np.minimum(w, self.max_weight)
        return out


class WeightedConformalRegressor:
    """Split conformal regression that stays valid under a known/estimated covariate shift."""

    def __init__(self, base: SplitConformalRegressor, weight_fn: WeightFn) -> None:
        self.base = base
        self.weight_fn = weight_fn
        self._cal_weights: FloatArray | None = None

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        self.base.fit(X, y)
        return self

    def calibrate(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        Xa = as_2d(X)
        self.base.calibrate(Xa, y)
        self._cal_weights = self._weights(Xa)
        return self

    def _weights(self, X: FloatArray) -> FloatArray:
        w = np.asarray(self.weight_fn(X), dtype=np.float64).ravel()
        if w.shape[0] != X.shape[0] or not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("weight_fn must return one finite, non-negative weight per row")
        return w

    def predict_interval(
        self, X: npt.ArrayLike, alpha: float = 0.1
    ) -> tuple[FloatArray, FloatArray]:
        scores, w_cal = self.base.calibration_scores_, self._cal_weights
        if scores is None or w_cal is None:
            raise RuntimeError("call calibrate() before predicting intervals")
        Xa = as_2d(X)
        w_test = self._weights(Xa)
        q = weighted_conformal_quantiles(scores, w_cal, w_test, alpha)
        pred = self.base.predict(Xa)
        # Invert the score once per distinct threshold (equal weights share a threshold).
        lower, upper = np.empty(pred.shape[0]), np.empty(pred.shape[0])
        for value in np.unique(q):
            mask = q == value
            lower[mask], upper[mask] = self.base.score.interval(pred[mask], float(value))
        return lower, upper
