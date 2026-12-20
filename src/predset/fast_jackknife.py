"""Exact leave-one-out jackknife+ for ridge regression without refitting.

Refitting ``n`` ridge models costs ``O(n d^3)``-ish work. The Sherman-Morrison identity gives
every leave-one-out coefficient vector from a single fit:

    theta_{-i} = theta - A^{-1} z_i e_i / (1 - h_i),

where ``z_i = (1, x_i)``, ``A = Z'Z + alpha diag(0, 1, ..., 1)`` (unpenalised intercept),
``e_i`` is the in-sample residual and ``h_i = z_i' A^{-1} z_i`` the leverage. The result
matches :class:`~predset.resampling.CrossConformalRegressor` with leave-one-out ridge to
floating-point precision, at the cost of one fit plus an ``(m, n)`` matrix product.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import numpy.typing as npt

from predset.models import as_2d
from predset.resampling import lower_quantile, upper_quantile

FloatArray = npt.NDArray[np.float64]


def _design(X: FloatArray) -> FloatArray:
    out: FloatArray = np.hstack([np.ones((X.shape[0], 1)), X])
    return out


class RidgeJackknifePlus:
    """Jackknife+ intervals around ridge regression in one fit (closed-form leave-one-out)."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha < 0:
            raise ValueError(f"alpha must be non-negative, got {alpha}")
        self.alpha = alpha
        self._inv: FloatArray | None = None
        self._theta: FloatArray | None = None
        self._Z: FloatArray | None = None
        self.loo_residuals_: FloatArray | None = None
        self.leverage_: FloatArray | None = None
        self._signed_loo: FloatArray = np.empty(0)

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        Xa = as_2d(X)
        ya = np.asarray(y, dtype=np.float64).ravel()
        n = Xa.shape[0]
        if ya.shape[0] != n:
            raise ValueError(f"X has {n} rows but y has {ya.shape[0]}")
        if n < 2:
            raise ValueError("need at least 2 samples")
        if not np.isfinite(ya).all():
            raise ValueError("y contains NaN or infinite values")
        Z = _design(Xa)
        penalty = self.alpha * np.eye(Z.shape[1])
        penalty[0, 0] = 0.0
        inv = np.linalg.pinv(Z.T @ Z + penalty)
        theta = inv @ (Z.T @ ya)
        leverage = np.einsum("ij,jk,ik->i", Z, inv, Z)
        if np.any(leverage >= 1.0 - 1e-10):
            raise ValueError("a training point has leverage 1; increase alpha or add data")
        resid = ya - Z @ theta
        self._inv, self._theta, self._Z = inv, theta, Z
        self.leverage_ = leverage
        self._signed_loo = resid / (1.0 - leverage)
        self.loo_residuals_ = np.abs(self._signed_loo)
        return self

    def _fitted(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        if self._inv is None or self._theta is None or self._Z is None:
            raise RuntimeError("call fit() before predicting intervals")
        return self._inv, self._theta, self._Z

    def predict(self, X: npt.ArrayLike) -> FloatArray:
        _, theta, _ = self._fitted()
        out: FloatArray = _design(as_2d(X)) @ theta
        return out

    def loo_predictions(self, X: npt.ArrayLike) -> FloatArray:
        """Matrix ``(n, m)``: prediction at each test point of the model leaving out row ``i``."""
        inv, theta, Z = self._fitted()
        Zt = _design(as_2d(X))
        cross = Zt @ inv @ Z.T  # (m, n)
        out: FloatArray = (Zt @ theta)[None, :] - (cross * self._signed_loo[None, :]).T
        return out

    def predict_interval(
        self, X: npt.ArrayLike, alpha: float = 0.1
    ) -> tuple[FloatArray, FloatArray]:
        self._fitted()
        assert self.loo_residuals_ is not None
        per_point = self.loo_predictions(X)
        r = self.loo_residuals_[:, None]
        return lower_quantile(per_point - r, alpha), upper_quantile(per_point + r, alpha)
