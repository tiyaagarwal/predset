"""Model protocols and small NumPy reference models.

The conformal wrappers accept any object that satisfies :class:`Regressor` (for example a
scikit-learn estimator). The reference models here keep examples and tests free of extra
dependencies.
"""

from __future__ import annotations

from typing import Protocol, Self, runtime_checkable

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@runtime_checkable
class Regressor(Protocol):
    """Anything with ``fit(X, y)`` and ``predict(X)``."""

    def fit(self, X: FloatArray, y: FloatArray) -> object: ...

    def predict(self, X: FloatArray) -> FloatArray: ...


def as_2d(X: npt.ArrayLike) -> FloatArray:
    """Coerce features to a 2-D float array (a 1-D input is one feature per row)."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"X must be 1-D or 2-D, got shape {arr.shape}")
    return arr


class RidgeRegression:
    """Ridge regression with an unpenalised intercept, solved in closed form."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha < 0:
            raise ValueError(f"alpha must be non-negative, got {alpha}")
        self.alpha = alpha
        self.coef_: FloatArray | None = None
        self.intercept_: float = 0.0

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        Xa = as_2d(X)
        ya = np.asarray(y, dtype=np.float64).ravel()
        if Xa.shape[0] != ya.shape[0]:
            raise ValueError(f"X has {Xa.shape[0]} rows but y has {ya.shape[0]}")
        if Xa.shape[0] == 0:
            raise ValueError("cannot fit on zero samples")
        x_mean = Xa.mean(axis=0)
        y_mean = float(ya.mean())
        Xc = Xa - x_mean
        gram = Xc.T @ Xc + self.alpha * np.eye(Xa.shape[1])
        # lstsq handles the alpha = 0 rank-deficient case gracefully.
        coef, *_ = np.linalg.lstsq(gram, Xc.T @ (ya - y_mean), rcond=None)
        self.coef_ = coef
        self.intercept_ = y_mean - float(x_mean @ coef)
        return self

    def predict(self, X: npt.ArrayLike) -> FloatArray:
        if self.coef_ is None:
            raise RuntimeError("model is not fitted")
        Xa = as_2d(X)
        if Xa.shape[1] != self.coef_.shape[0]:
            raise ValueError(f"expected {self.coef_.shape[0]} features, got {Xa.shape[1]}")
        out: FloatArray = Xa @ self.coef_ + self.intercept_
        return out
