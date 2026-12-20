"""Asymmetric conformalized quantile regression (Romano et al., 2019, Section 3.2).

Symmetric CQR adds one correction ``q`` to both sides of the estimated band. When the noise
is skewed, the two tails need different corrections. Here the lower and upper errors
``lo - y`` and ``y - hi`` are calibrated separately at level ``alpha / 2`` each; the union
bound still gives ``P(y in interval) >= 1 - alpha`` and each tail is controlled on its own:
``P(y < lower) <= alpha / 2`` and ``P(y > upper) <= alpha / 2``.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import numpy.typing as npt

from predset.models import Regressor, as_2d
from predset.quantile import conformal_quantile
from predset.regression import _as_targets

FloatArray = npt.NDArray[np.float64]


class AsymmetricCQR:
    """Split conformal regression for a model that predicts ``(lo, hi)`` columns."""

    def __init__(self, model: Regressor) -> None:
        self.model = model
        self._lower_scores: FloatArray | None = None
        self._upper_scores: FloatArray | None = None

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        Xa = as_2d(X)
        self.model.fit(Xa, _as_targets(y, Xa.shape[0]))
        return self

    def calibrate(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        Xa = as_2d(X)
        ya = _as_targets(y, Xa.shape[0])
        if ya.size == 0:
            raise ValueError("calibration set is empty")
        band = self.model.predict(Xa)
        self._lower_scores = band[:, 0] - ya
        self._upper_scores = ya - band[:, 1]
        return self

    def corrections(self, alpha: float) -> tuple[float, float]:
        """Lower and upper corrections ``(q_lo, q_hi)``, each at level ``alpha / 2``."""
        if self._lower_scores is None or self._upper_scores is None:
            raise RuntimeError("call calibrate() before predicting intervals")
        return (
            conformal_quantile(self._lower_scores, alpha / 2),
            conformal_quantile(self._upper_scores, alpha / 2),
        )

    def predict_interval(
        self, X: npt.ArrayLike, alpha: float = 0.1
    ) -> tuple[FloatArray, FloatArray]:
        q_lo, q_hi = self.corrections(alpha)
        band = self.model.predict(as_2d(X))
        return band[:, 0] - q_lo, band[:, 1] + q_hi
