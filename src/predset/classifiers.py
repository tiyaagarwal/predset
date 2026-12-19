"""Classifier protocol and a NumPy softmax-regression reference model."""

from __future__ import annotations

from typing import Protocol, Self, runtime_checkable

import numpy as np
import numpy.typing as npt

from predset.models import as_2d

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]


@runtime_checkable
class Classifier(Protocol):
    """Anything with ``fit(X, y)`` for integer labels ``0..K-1`` and ``predict_proba(X)``."""

    def fit(self, X: FloatArray, y: IntArray) -> object: ...

    def predict_proba(self, X: FloatArray) -> FloatArray: ...


def softmax(z: FloatArray) -> FloatArray:
    """Row-wise softmax, stable for large logits."""
    shifted = z - z.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    out: FloatArray = e / e.sum(axis=1, keepdims=True)
    return out


def as_labels(y: npt.ArrayLike, n_rows: int) -> IntArray:
    """Validate integer class labels ``0..K-1``."""
    arr = np.asarray(y)
    if arr.ndim != 1 or arr.shape[0] != n_rows:
        raise ValueError(f"y must be 1-D with {n_rows} entries, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer) and not np.all(np.equal(np.mod(arr, 1), 0)):
        raise ValueError("class labels must be integers")
    labels = arr.astype(np.intp)
    if labels.size and int(np.min(labels)) < 0:
        raise ValueError("class labels must be non-negative")
    return labels


class SoftmaxRegression:
    """Multinomial logistic regression with L2 penalty, fitted by accelerated gradient descent.

    Features are standardised internally. The step size is ``1 / L`` for the Lipschitz
    constant ``L`` of the gradient, so the iteration converges without tuning.
    """

    def __init__(self, l2: float = 1e-4, *, max_iter: int = 500, tol: float = 1e-8) -> None:
        if l2 < 0 or max_iter < 1 or tol <= 0:
            raise ValueError("l2 must be >= 0, max_iter >= 1 and tol > 0")
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol
        self.n_classes_: int = 0
        self._mean: FloatArray | None = None
        self._std: FloatArray | None = None
        self._W: FloatArray | None = None

    def _design(self, X: FloatArray) -> FloatArray:
        assert self._mean is not None and self._std is not None
        Z = (X - self._mean) / self._std
        out: FloatArray = np.hstack([Z, np.ones((Z.shape[0], 1))])
        return out

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike, n_classes: int | None = None) -> Self:
        Xa = as_2d(X)
        labels = as_labels(y, Xa.shape[0])
        if Xa.shape[0] == 0:
            raise ValueError("cannot fit on zero samples")
        k = int(n_classes if n_classes is not None else np.max(labels) + 1)
        if k < 2 or int(np.max(labels)) >= k:
            raise ValueError("need at least 2 classes and labels < n_classes")
        self.n_classes_ = k
        self._mean = Xa.mean(axis=0)
        std = Xa.std(axis=0)
        self._std = np.where(std > 0, std, 1.0)
        D = self._design(Xa)
        n = D.shape[0]
        Y = np.zeros((n, k))
        Y[np.arange(n), labels] = 1.0
        penalty = np.full((D.shape[1], 1), self.l2)
        penalty[-1] = 0.0  # do not penalise the intercept
        lipschitz = 0.5 * float(np.linalg.norm(D, 2) ** 2) / n + self.l2
        step = 1.0 / lipschitz
        W = np.zeros((D.shape[1], k))
        V, t = W.copy(), 1.0
        for _ in range(self.max_iter):
            grad = D.T @ (softmax(D @ V) - Y) / n + penalty * V
            W_new = V - step * grad
            t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
            V = W_new + ((t - 1.0) / t_new) * (W_new - W)
            done = bool(np.max(np.abs(W_new - W)) < self.tol)
            W, t = W_new, t_new
            if done:
                break
        self._W = W
        return self

    def predict_proba(self, X: npt.ArrayLike) -> FloatArray:
        if self._W is None:
            raise RuntimeError("model is not fitted")
        Xa = as_2d(X)
        assert self._mean is not None
        if Xa.shape[1] != self._mean.shape[0]:
            raise ValueError(f"expected {self._mean.shape[0]} features, got {Xa.shape[1]}")
        return softmax(self._design(Xa) @ self._W)

    def predict(self, X: npt.ArrayLike) -> IntArray:
        out: IntArray = self.predict_proba(X).argmax(axis=1).astype(np.intp)
        return out


def check_proba(proba: npt.ArrayLike) -> FloatArray:
    """Validate a ``(n, K)`` matrix of class probabilities (finite, in [0, 1], rows sum to 1)."""
    arr = np.asarray(proba, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError(f"probabilities must be a 2-D (n, K) array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("probabilities contain NaN or infinite values")
    if (arr < -1e-9).any() or (arr > 1 + 1e-9).any():
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.allclose(arr.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("each row of probabilities must sum to 1")
    return arr
