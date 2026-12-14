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
