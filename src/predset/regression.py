"""Split conformal regression.

Fit a model on one part of the data, compute nonconformity scores on a held-out
calibration set, and use their finite-sample quantile to turn point predictions into
intervals. If calibration and test points are exchangeable, each interval contains the
true target with probability at least ``1 - alpha`` (and, for continuous scores, at most
``1 - alpha + 1 / (n_calib + 1)``), whatever the model and the data distribution.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import numpy.typing as npt

from predset.models import Regressor, as_2d
from predset.quantile import conformal_quantile
from predset.scores import AbsoluteResidual, RegressionScore

FloatArray = npt.NDArray[np.float64]


def _as_targets(y: npt.ArrayLike, n_rows: int) -> FloatArray:
    ya = np.asarray(y, dtype=np.float64).ravel()
    if ya.shape[0] != n_rows:
        raise ValueError(f"X has {n_rows} rows but y has {ya.shape[0]}")
    if not np.isfinite(ya).all():
        raise ValueError("y contains NaN or infinite values")
    return ya


class SplitConformalRegressor:
    """Wrap a :class:`~predset.models.Regressor` with split conformal intervals.

    ``alpha`` is chosen at prediction time, so one calibration serves every level.
    """

    def __init__(self, model: Regressor, score: RegressionScore | None = None) -> None:
        self.model = model
        self.score: RegressionScore = score if score is not None else AbsoluteResidual()
        self.calibration_scores_: FloatArray | None = None

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        """Fit the underlying model on the proper training set."""
        Xa = as_2d(X)
        self.model.fit(Xa, _as_targets(y, Xa.shape[0]))
        return self

    def calibrate(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        """Score a calibration set disjoint from the training data."""
        Xa = as_2d(X)
        ya = _as_targets(y, Xa.shape[0])
        if ya.size == 0:
            raise ValueError("calibration set is empty")
        self.calibration_scores_ = self.score.score(ya, self.model.predict(Xa))
        return self

    @property
    def n_calibration(self) -> int:
        return 0 if self.calibration_scores_ is None else int(self.calibration_scores_.size)

    def threshold(self, alpha: float) -> float:
        if self.calibration_scores_ is None:
            raise RuntimeError("call calibrate() before predicting intervals")
        return conformal_quantile(self.calibration_scores_, alpha)

    def predict(self, X: npt.ArrayLike) -> FloatArray:
        """Raw output of the underlying model (point predictions, or e.g. quantile columns)."""
        return self.model.predict(as_2d(X))

    def predict_interval(
        self, X: npt.ArrayLike, alpha: float = 0.1
    ) -> tuple[FloatArray, FloatArray]:
        """Lower and upper bounds of the ``1 - alpha`` prediction intervals."""
        q = self.threshold(alpha)
        return self.score.interval(self.predict(X), q)
