"""Split conformal predictive distributions (Vovk et al., 2019).

Using the *signed* calibration residuals ``r_i = y_i - f(x_i)``, the randomised predictive
distribution function at a test point is

    Pi(y) = (#{r_i < y - f(x)} + U * (#{r_i == y - f(x)} + 1)) / (n + 1),    U ~ Uniform(0, 1).

``Pi(y)`` evaluated at the true target is exactly Uniform(0, 1) under exchangeability, so the
predictive distribution is calibrated in the probability-integral-transform sense, for any
model. Quantiles of ``Pi`` give prediction intervals that need not be symmetric.
"""

from __future__ import annotations

import math
from typing import Self

import numpy as np
import numpy.typing as npt

from predset.models import Regressor, as_2d
from predset.regression import _as_targets

FloatArray = npt.NDArray[np.float64]


class SplitConformalPredictiveSystem:
    """Predictive distribution around any point-prediction :class:`Regressor`."""

    def __init__(self, model: Regressor, *, seed: int = 0) -> None:
        self.model = model
        self._rng = np.random.default_rng(seed)
        self._residuals: FloatArray | None = None

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        Xa = as_2d(X)
        self.model.fit(Xa, _as_targets(y, Xa.shape[0]))
        return self

    def calibrate(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        Xa = as_2d(X)
        ya = _as_targets(y, Xa.shape[0])
        if ya.size == 0:
            raise ValueError("calibration set is empty")
        self._residuals = np.sort(ya - self.model.predict(Xa))
        return self

    def _sorted(self) -> FloatArray:
        if self._residuals is None:
            raise RuntimeError("call calibrate() before querying the distribution")
        return self._residuals

    def cdf(self, X: npt.ArrayLike, y: npt.ArrayLike) -> FloatArray:
        """Randomised predictive CDF value at ``y`` for each row of ``X`` (paired)."""
        r = self._sorted()
        shift = np.asarray(y, dtype=np.float64).ravel() - self.model.predict(as_2d(X))
        below = np.searchsorted(r, shift, side="left")
        ties = np.searchsorted(r, shift, side="right") - below
        u = self._rng.uniform(size=shift.shape)
        out: FloatArray = (below + u * (ties + 1)) / (r.size + 1.0)
        return out

    def _order_statistic(self, X: npt.ArrayLike, rank: int) -> FloatArray:
        """Prediction plus the ``rank``-th smallest residual (``-inf`` / ``+inf`` outside)."""
        r = self._sorted()
        pred = self.model.predict(as_2d(X))
        if rank < 1:
            return np.full(pred.shape, -np.inf)
        if rank > r.size:
            return np.full(pred.shape, np.inf)
        return np.asarray(pred + r[rank - 1], dtype=np.float64)

    def quantile(self, X: npt.ArrayLike, p: float) -> FloatArray:
        """Predictive ``p``-quantile: the ``ceil(p (n + 1))``-th smallest residual plus the fit."""
        if not 0.0 < p < 1.0:
            raise ValueError(f"p must be in (0, 1), got {p!r}")
        return self._order_statistic(X, math.ceil(round(p * (self._sorted().size + 1), 9)))

    def predict_interval(
        self, X: npt.ArrayLike, alpha: float = 0.1
    ) -> tuple[FloatArray, FloatArray]:
        """Equal-tailed interval, rounding ranks outward so each tail is at most ``alpha / 2``."""
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
        n = self._sorted().size
        lower_rank = math.floor(round(alpha / 2 * (n + 1), 9))
        upper_rank = math.ceil(round((1.0 - alpha / 2) * (n + 1), 9))
        return self._order_statistic(X, lower_rank), self._order_statistic(X, upper_rank)
