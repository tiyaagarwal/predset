"""Resampling-based conformal regression: jackknife+, CV+ and jackknife-minmax.

Unlike split conformal, every training point also serves as a calibration point, using the
model that did *not* see it. Jackknife+ / CV+ (Barber et al., 2021) guarantee coverage of at
least ``1 - 2 alpha`` in the worst case and in practice are close to ``1 - alpha``.
The min-max variant is more conservative but keeps the ``1 - alpha`` guarantee.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal, Self

import numpy as np
import numpy.typing as npt

from predset.models import Regressor, as_2d
from predset.quantile import conformal_quantile

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]

Method = Literal["jackknife+", "cv+", "minmax"]


def lower_quantile(values: FloatArray, alpha: float) -> FloatArray:
    """Column-wise ``floor(alpha (n + 1))``-th smallest entry (``-inf`` if that rank is 0).

    ``values`` has shape ``(n, m)``: ``n`` leave-out candidates for each of ``m`` test points.
    """
    n = values.shape[0]
    rank = math.floor(round(alpha * (n + 1), 9))
    if rank < 1:
        return np.full(values.shape[1], -np.inf)
    out: FloatArray = np.partition(values, rank - 1, axis=0)[rank - 1]
    return out


def upper_quantile(values: FloatArray, alpha: float) -> FloatArray:
    """Column-wise ``ceil((1 - alpha)(n + 1))``-th smallest entry (``+inf`` if above ``n``)."""
    n = values.shape[0]
    rank = math.ceil(round((1.0 - alpha) * (n + 1), 9))
    if rank > n:
        return np.full(values.shape[1], np.inf)
    out: FloatArray = np.partition(values, rank - 1, axis=0)[rank - 1]
    return out


class CrossConformalRegressor:
    """Jackknife+, CV+ or jackknife-minmax intervals around any :class:`Regressor`.

    ``model_factory`` returns a fresh, unfitted model on each call. With ``n_folds=None`` the
    fit is leave-one-out (``n`` models); otherwise ``K``-fold (``K`` models).
    """

    def __init__(
        self,
        model_factory: Callable[[], Regressor],
        *,
        method: Method = "jackknife+",
        n_folds: int | None = None,
        seed: int = 0,
    ) -> None:
        if method not in ("jackknife+", "cv+", "minmax"):
            raise ValueError(f"unknown method {method!r}")
        if n_folds is not None and n_folds < 2:
            raise ValueError("n_folds must be at least 2")
        self.model_factory = model_factory
        self.method: Method = method
        self.n_folds = n_folds
        self.seed = seed
        self.models_: list[Regressor] = []
        self.fold_of_: IntArray | None = None
        self.residuals_: FloatArray | None = None

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        Xa = as_2d(X)
        ya = np.asarray(y, dtype=np.float64).ravel()
        n = Xa.shape[0]
        if ya.shape[0] != n:
            raise ValueError(f"X has {n} rows but y has {ya.shape[0]}")
        if not np.isfinite(ya).all():
            raise ValueError("y contains NaN or infinite values")
        k = n if self.n_folds is None else self.n_folds
        if n < 2 or k > n:
            raise ValueError(f"need at least {max(k, 2)} samples for {k} folds, got {n}")
        perm = np.random.default_rng(self.seed).permutation(n)
        fold_of = np.empty(n, dtype=np.intp)
        fold_of[perm] = np.arange(n) % k
        models: list[Regressor] = []
        residuals = np.empty(n)
        for f in range(k):
            held = fold_of == f
            model = self.model_factory()
            model.fit(Xa[~held], ya[~held])
            models.append(model)
            residuals[held] = np.abs(ya[held] - model.predict(Xa[held]))
        self.models_, self.fold_of_, self.residuals_ = models, fold_of, residuals
        return self

    @property
    def n_train(self) -> int:
        return 0 if self.residuals_ is None else int(self.residuals_.size)

    def predict(self, X: npt.ArrayLike) -> FloatArray:
        """Mean prediction of the leave-out models."""
        preds = np.stack([m.predict(as_2d(X)) for m in self._fitted()])
        return np.asarray(preds.mean(axis=0), dtype=np.float64)

    def _fitted(self) -> list[Regressor]:
        if self.residuals_ is None:
            raise RuntimeError("call fit() before predicting intervals")
        return self.models_

    def predict_interval(
        self, X: npt.ArrayLike, alpha: float = 0.1
    ) -> tuple[FloatArray, FloatArray]:
        models = self._fitted()
        assert self.residuals_ is not None and self.fold_of_ is not None  # for mypy
        Xa = as_2d(X)
        preds = np.stack([m.predict(Xa) for m in models])  # (K, m)
        if self.method == "minmax":
            q = conformal_quantile(self.residuals_, alpha)
            return preds.min(axis=0) - q, preds.max(axis=0) + q
        # Jackknife+ / CV+: each training point i uses the model of its own fold.
        per_point = preds[self.fold_of_]  # (n, m)
        r = self.residuals_[:, None]
        return lower_quantile(per_point - r, alpha), upper_quantile(per_point + r, alpha)
