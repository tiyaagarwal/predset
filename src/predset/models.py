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
    if not np.isfinite(arr).all():
        raise ValueError("X contains NaN or infinite values")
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


def polynomial_features(X: npt.ArrayLike, degree: int) -> FloatArray:
    """Per-feature powers ``x, x^2, ..., x^degree`` (no cross terms), column-stacked."""
    if degree < 1:
        raise ValueError(f"degree must be >= 1, got {degree}")
    Xa = as_2d(X)
    out: FloatArray = np.hstack([Xa**p for p in range(1, degree + 1)])
    return out


def pinball_loss(y: npt.ArrayLike, pred: npt.ArrayLike, tau: float) -> float:
    """Mean pinball (quantile) loss of ``pred`` as a ``tau``-quantile of ``y``."""
    if not 0.0 < tau < 1.0:
        raise ValueError(f"tau must be in (0, 1), got {tau!r}")
    r = np.asarray(y, dtype=np.float64) - np.asarray(pred, dtype=np.float64)
    return float(np.mean(np.maximum(tau * r, (tau - 1.0) * r)))


class QuantileRegression:
    """Linear ``tau``-quantile regression, fitted by iteratively reweighted least squares.

    Minimises the pinball loss. Each IRLS step solves a weighted ridge problem with weights
    ``tau / |r|`` (``r >= 0``) or ``(1 - tau) / |r|`` (``r < 0``), the residual magnitude
    floored at ``eps`` so interpolated points do not blow up. This is an approximation to
    the exact linear-programming solution; conformal validity never depends on its accuracy.
    """

    def __init__(
        self, tau: float = 0.5, *, alpha: float = 1e-6, max_iter: int = 200, eps: float = 1e-6
    ) -> None:
        if not 0.0 < tau < 1.0:
            raise ValueError(f"tau must be in (0, 1), got {tau!r}")
        if alpha < 0 or max_iter < 1 or eps <= 0:
            raise ValueError("alpha must be >= 0, max_iter >= 1 and eps > 0")
        self.tau = tau
        self.alpha = alpha
        self.max_iter = max_iter
        self.eps = eps
        self.coef_: FloatArray | None = None
        self.intercept_: float = 0.0

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        Xa = as_2d(X)
        ya = np.asarray(y, dtype=np.float64).ravel()
        if Xa.shape[0] != ya.shape[0]:
            raise ValueError(f"X has {Xa.shape[0]} rows but y has {ya.shape[0]}")
        if Xa.shape[0] == 0:
            raise ValueError("cannot fit on zero samples")
        design = np.hstack([np.ones((Xa.shape[0], 1)), Xa])
        penalty = self.alpha * np.eye(design.shape[1])
        penalty[0, 0] = 0.0
        beta, *_ = np.linalg.lstsq(design.T @ design + penalty, design.T @ ya, rcond=None)
        for _ in range(self.max_iter):
            r = ya - design @ beta
            w = np.where(r >= 0, self.tau, 1.0 - self.tau) / np.maximum(np.abs(r), self.eps)
            gram = design.T @ (design * w[:, None]) + penalty
            new, *_ = np.linalg.lstsq(gram, design.T @ (w * ya), rcond=None)
            converged = bool(np.max(np.abs(new - beta)) < 1e-10)
            beta = new
            if converged:
                break
        self.intercept_ = float(beta[0])
        self.coef_ = np.asarray(beta[1:], dtype=np.float64)
        return self

    def predict(self, X: npt.ArrayLike) -> FloatArray:
        if self.coef_ is None:
            raise RuntimeError("model is not fitted")
        Xa = as_2d(X)
        if Xa.shape[1] != self.coef_.shape[0]:
            raise ValueError(f"expected {self.coef_.shape[0]} features, got {Xa.shape[1]}")
        out: FloatArray = Xa @ self.coef_ + self.intercept_
        return out


class KNNRegressor:
    """Brute-force ``k``-nearest-neighbour regression (Euclidean, uniform weights).

    Useful as a local difficulty model: fitted to absolute residuals it estimates the noise
    level near each point without assuming a global functional form (see ``MeanScale``).
    """

    def __init__(self, k: int = 15) -> None:
        if k < 1:
            raise ValueError(f"k must be positive, got {k}")
        self.k = k
        self._X: FloatArray | None = None
        self._y: FloatArray | None = None

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        Xa = as_2d(X)
        ya = np.asarray(y, dtype=np.float64).ravel()
        if Xa.shape[0] != ya.shape[0]:
            raise ValueError(f"X has {Xa.shape[0]} rows but y has {ya.shape[0]}")
        if Xa.shape[0] == 0:
            raise ValueError("cannot fit on zero samples")
        self._X, self._y = Xa, ya
        return self

    def predict(self, X: npt.ArrayLike) -> FloatArray:
        if self._X is None or self._y is None:
            raise RuntimeError("model is not fitted")
        Xa = as_2d(X)
        if Xa.shape[1] != self._X.shape[1]:
            raise ValueError(f"expected {self._X.shape[1]} features, got {Xa.shape[1]}")
        k = min(self.k, self._X.shape[0])
        out = np.empty(Xa.shape[0])
        train_sq = np.einsum("ij,ij->i", self._X, self._X)
        for start in range(0, Xa.shape[0], 512):  # chunk to bound the distance matrix
            block = Xa[start : start + 512]
            d2 = np.einsum("ij,ij->i", block, block)[:, None] - 2.0 * block @ self._X.T + train_sq
            idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
            out[start : start + 512] = self._y[idx].mean(axis=1)
        return out
