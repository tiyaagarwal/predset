"""Models whose output is a pair of columns rather than a single point prediction.

Both return an ``(n, 2)`` array from ``predict`` so they plug into the conformal wrappers
together with the matching score in :mod:`predset.scores`.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import numpy.typing as npt

from predset.models import QuantileRegression, Regressor, RidgeRegression, as_2d

FloatArray = npt.NDArray[np.float64]


class QuantilePair:
    """Lower and upper conditional quantile estimates, columns ``(lo, hi)``.

    The default is a pair of :class:`QuantileRegression` models at ``alpha / 2`` and
    ``1 - alpha / 2``. Crossing quantiles are repaired by swapping, so ``lo <= hi``.
    """

    def __init__(
        self,
        lower: Regressor | None = None,
        upper: Regressor | None = None,
        *,
        nominal_alpha: float = 0.1,
    ) -> None:
        if not 0.0 < nominal_alpha < 1.0:
            raise ValueError(f"nominal_alpha must be in (0, 1), got {nominal_alpha!r}")
        self.lower: Regressor = lower or QuantileRegression(nominal_alpha / 2)
        self.upper: Regressor = upper or QuantileRegression(1 - nominal_alpha / 2)

    def fit(self, X: FloatArray, y: FloatArray) -> Self:
        self.lower.fit(X, y)
        self.upper.fit(X, y)
        return self

    def predict(self, X: FloatArray) -> FloatArray:
        lo = self.lower.predict(X)
        hi = self.upper.predict(X)
        return np.column_stack([np.minimum(lo, hi), np.maximum(lo, hi)])


class MeanScale:
    """A mean model plus a difficulty model, columns ``(mu, sigma)``.

    The difficulty model is fitted to the absolute in-sample residuals of the mean model and
    its output is floored at ``min_scale`` so the normalised score is always defined.
    """

    def __init__(
        self,
        mean: Regressor | None = None,
        scale: Regressor | None = None,
        *,
        min_scale: float = 1e-3,
    ) -> None:
        if min_scale <= 0:
            raise ValueError(f"min_scale must be positive, got {min_scale}")
        self.mean: Regressor = mean or RidgeRegression(1.0)
        self.scale: Regressor = scale or RidgeRegression(1.0)
        self.min_scale = min_scale

    def fit(self, X: FloatArray, y: FloatArray) -> Self:
        X = as_2d(X)
        self.mean.fit(X, y)
        self.scale.fit(X, np.abs(y - self.mean.predict(X)))
        return self

    def predict(self, X: FloatArray) -> FloatArray:
        X = as_2d(X)
        sigma = np.maximum(self.scale.predict(X), self.min_scale)
        return np.column_stack([self.mean.predict(X), sigma])
