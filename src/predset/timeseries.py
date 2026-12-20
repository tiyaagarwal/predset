"""Conformal prediction for time series: EnbPI (Xu & Xie, 2021) and lag-feature helpers.

EnbPI trains a bootstrap ensemble once. Each training point's residual comes from the
aggregate of only those models whose bootstrap sample *excluded* it (an out-of-bag,
leave-one-out style ensemble), so no held-out calibration block is needed. At test time the
interval is the ensemble forecast widened by a quantile of the most recent residuals, and
after every observed target the residual window slides, which lets the width track
non-stationary noise without refitting.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Self

import numpy as np
import numpy.typing as npt

from predset.models import Regressor, as_2d
from predset.quantile import conformal_quantile

FloatArray = npt.NDArray[np.float64]


def lag_features(series: npt.ArrayLike, n_lags: int) -> tuple[FloatArray, FloatArray]:
    """Design matrix of the previous ``n_lags`` values and the aligned next-step targets."""
    s = np.asarray(series, dtype=np.float64).ravel()
    if n_lags < 1 or s.size <= n_lags:
        raise ValueError("need n_lags >= 1 and more observations than lags")
    idx = np.arange(n_lags)[None, :] + np.arange(s.size - n_lags)[:, None]
    return s[idx], s[n_lags:]


class EnbPI:
    """Ensemble batch prediction intervals with a sliding residual window."""

    def __init__(
        self,
        model_factory: Callable[[], Regressor],
        *,
        n_models: int = 20,
        window: int | None = None,
        seed: int = 0,
    ) -> None:
        if n_models < 2:
            raise ValueError("n_models must be at least 2")
        if window is not None and window < 1:
            raise ValueError("window must be positive")
        self.model_factory = model_factory
        self.n_models = n_models
        self.window = window
        self.seed = seed
        self.models_: list[Regressor] = []
        self._residuals: deque[float] = deque(maxlen=window)

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        Xa = as_2d(X)
        ya = np.asarray(y, dtype=np.float64).ravel()
        n = Xa.shape[0]
        if ya.shape[0] != n:
            raise ValueError(f"X has {n} rows but y has {ya.shape[0]}")
        if n < 2:
            raise ValueError("need at least 2 samples")
        rng = np.random.default_rng(self.seed)
        in_bag = np.zeros((self.n_models, n), dtype=bool)
        models: list[Regressor] = []
        preds = np.empty((self.n_models, n))
        for b in range(self.n_models):
            sample = rng.integers(0, n, size=n)
            in_bag[b, sample] = True
            model = self.model_factory()
            model.fit(Xa[sample], ya[sample])
            models.append(model)
            preds[b] = model.predict(Xa)
        oob = ~in_bag
        counts = oob.sum(axis=0)
        # Points that landed in every bootstrap sample fall back to the full ensemble mean.
        loo = np.where(
            counts > 0,
            (preds * oob).sum(axis=0) / np.maximum(counts, 1),
            preds.mean(axis=0),
        )
        self.models_ = models
        self._residuals = deque(np.abs(ya - loo).tolist(), maxlen=self.window)
        return self

    @property
    def n_residuals(self) -> int:
        return len(self._residuals)

    def predict(self, X: npt.ArrayLike) -> FloatArray:
        if not self.models_:
            raise RuntimeError("call fit() before predicting")
        Xa = as_2d(X)
        out: FloatArray = np.mean([m.predict(Xa) for m in self.models_], axis=0)
        return out

    def width(self, alpha: float = 0.1) -> float:
        """Current half-width: the conformal quantile of the residual window."""
        if not self.models_:
            raise RuntimeError("call fit() before predicting")
        return conformal_quantile(np.fromiter(self._residuals, dtype=np.float64), alpha)

    def predict_interval(
        self, X: npt.ArrayLike, alpha: float = 0.1
    ) -> tuple[FloatArray, FloatArray]:
        center = self.predict(X)
        q = self.width(alpha)
        return center - q, center + q

    def update(self, X: npt.ArrayLike, y: npt.ArrayLike) -> None:
        """Slide the residual window forward with newly revealed targets."""
        ya = np.asarray(y, dtype=np.float64).ravel()
        resid = np.abs(ya - self.predict(X))
        if not np.isfinite(resid).all():
            raise ValueError("y contains NaN or infinite values")
        self._residuals.extend(resid.tolist())


def run_enbpi(
    model_factory: Callable[[], Regressor],
    series: npt.ArrayLike,
    *,
    n_lags: int = 5,
    n_train: int = 300,
    alpha: float = 0.1,
    n_models: int = 20,
    window: int | None = 200,
    seed: int = 0,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """One-step-ahead EnbPI on a series; returns ``(lower, upper, targets)`` after training."""
    X, y = lag_features(series, n_lags)
    if not 2 <= n_train < y.size:
        raise ValueError("n_train must leave at least one point to forecast")
    enb = EnbPI(model_factory, n_models=n_models, window=window, seed=seed).fit(
        X[:n_train], y[:n_train]
    )
    lower, upper = np.empty(y.size - n_train), np.empty(y.size - n_train)
    for i, t in enumerate(range(n_train, y.size)):
        lo, hi = enb.predict_interval(X[t : t + 1], alpha)
        lower[i], upper[i] = lo[0], hi[0]
        enb.update(X[t : t + 1], y[t : t + 1])
    return lower, upper, y[n_train:]
