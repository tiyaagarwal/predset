"""Synthetic datasets with known ground truth, for tests and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class RegressionData:
    X: FloatArray
    y: FloatArray
    noise_scale: FloatArray
    """Standard deviation of the noise at each point (the "true" difficulty)."""


def heteroscedastic(
    n: int, *, n_features: int = 1, seed: int | None = None
) -> RegressionData:
    """``y = sin(2 x_0) + x . beta / d + eps`` with ``sd(eps) = 0.1 + |x_0|``.

    ``x`` is uniform on ``[-2, 2]^d``. The noise grows away from the origin, so
    constant-width intervals over-cover near zero and under-cover in the tails, which
    makes this the canonical stress test for adaptive methods.
    """
    if n < 0 or n_features < 1:
        raise ValueError("n must be >= 0 and n_features >= 1")
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2.0, 2.0, size=(n, n_features))
    beta = np.linspace(1.0, -1.0, n_features)
    scale = 0.1 + np.abs(X[:, 0])
    y = np.sin(2.0 * X[:, 0]) + X @ beta / n_features + rng.normal(size=n) * scale
    return RegressionData(X=X, y=y, noise_scale=scale)


def train_calib_test_split(
    n_train: int, n_calib: int, n_test: int, seed: int | None = None
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Random disjoint index sets for a three-way split of ``n_train + n_calib + n_test``."""
    perm = np.random.default_rng(seed).permutation(n_train + n_calib + n_test)
    return perm[:n_train], perm[n_train : n_train + n_calib], perm[n_train + n_calib :]


@dataclass(frozen=True)
class ClassificationData:
    X: FloatArray
    y: npt.NDArray[np.intp]


def gaussian_blobs(
    n: int, *, n_classes: int = 5, n_features: int = 2, spread: float = 1.0, seed: int | None = None
) -> ClassificationData:
    """Overlapping Gaussian classes with centres on a circle of radius 2 (first two axes).

    ``spread`` is the within-class standard deviation; larger values mean more overlap, so
    some points are intrinsically ambiguous and sets must grow to keep coverage.
    """
    if n < 0 or n_classes < 2 or n_features < 2 or spread <= 0:
        raise ValueError("need n >= 0, n_classes >= 2, n_features >= 2 and spread > 0")
    rng = np.random.default_rng(seed)
    angles = 2.0 * np.pi * np.arange(n_classes) / n_classes
    centres = np.zeros((n_classes, n_features))
    centres[:, 0] = 2.0 * np.cos(angles)
    centres[:, 1] = 2.0 * np.sin(angles)
    y = rng.integers(0, n_classes, size=n).astype(np.intp)
    X = centres[y] + rng.normal(scale=spread, size=(n, n_features))
    return ClassificationData(X=X, y=y)


def covariate_shift(
    n_source: int, n_target: int, *, shift: float = 1.0, seed: int | None = None
) -> tuple[RegressionData, RegressionData]:
    """Source ``x ~ N(0, 1)``, target ``x ~ N(shift, 1)``; shared ``y | x``.

    ``y = x + eps`` with ``sd(eps) = 0.2 + 0.4 |x|``: harder where the target concentrates, so
    an unweighted calibration set (dominated by easy points) under-covers the target. The exact
    density ratio is ``exp(shift * x - shift**2 / 2)``, see :func:`gaussian_shift_weights`.
    """
    if n_source < 0 or n_target < 0:
        raise ValueError("sample sizes must be non-negative")
    rng = np.random.default_rng(seed)

    def draw(n: int, mean: float) -> RegressionData:
        x = rng.normal(loc=mean, size=(n, 1))
        scale = 0.2 + 0.4 * np.abs(x[:, 0])
        return RegressionData(X=x, y=x[:, 0] + rng.normal(size=n) * scale, noise_scale=scale)

    return draw(n_source, 0.0), draw(n_target, shift)


def gaussian_shift_weights(X: npt.ArrayLike, shift: float) -> FloatArray:
    """Exact ``dQ/dP`` for ``P = N(0, 1)``, ``Q = N(shift, 1)`` along the first feature."""
    x = np.asarray(X, dtype=np.float64)
    x0 = x if x.ndim == 1 else x[:, 0]
    out: FloatArray = np.exp(shift * x0 - 0.5 * shift**2)
    return out


def drifting_stream(
    n: int, *, drift: str = "volatility", seed: int | None = None
) -> tuple[FloatArray, FloatArray]:
    """A time series ``y_t`` and a naive forecast ``pred_t`` whose error law changes over time.

    ``drift`` selects the break: ``"volatility"`` (noise sd ramps from 0.5 to 3),
    ``"level"`` (the forecast bias jumps by 2 at the midpoint) or ``"none"`` (stationary).
    Returns ``(y, pred)``; the forecast is the constant 0, so scores are ``|y_t|``.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    if drift == "volatility":
        y = z * np.linspace(0.5, 3.0, n)
    elif drift == "level":
        y = z + np.where(np.arange(n) >= n // 2, 2.0, 0.0)
    elif drift == "none":
        y = z
    else:
        raise ValueError(f"unknown drift {drift!r}")
    return y, np.zeros(n)


def ar_series(
    n: int,
    *,
    phi: tuple[float, ...] = (0.6, -0.3),
    noise_sd: float = 1.0,
    seed: int | None = None,
) -> FloatArray:
    """Stationary-ish AR(p) series ``x_t = sum_k phi_k x_{t-k} + noise_sd * eps_t``.

    A burn-in of 100 steps is discarded so the first returned point is near stationarity.
    """
    if n < 0 or noise_sd <= 0:
        raise ValueError("need n >= 0 and noise_sd > 0")
    rng = np.random.default_rng(seed)
    p, burn = len(phi), 100
    x = np.zeros(n + burn + p)
    eps = rng.normal(scale=noise_sd, size=x.size)
    for t in range(p, x.size):
        x[t] = sum(phi[k] * x[t - 1 - k] for k in range(p)) + eps[t]
    return x[p + burn :]
