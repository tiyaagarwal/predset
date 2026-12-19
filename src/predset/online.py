"""Adaptive conformal inference (ACI; Gibbs & Candes, 2021) for non-exchangeable streams.

Under distribution drift the split-conformal guarantee breaks. ACI keeps a running
miscoverage level ``alpha_t`` and nudges it after every observation:

    alpha_{t+1} = alpha_t + gamma * (alpha - err_t),   err_t = 1[y_t not in C_t]

with no assumption on the data. Telescoping gives the deterministic long-run guarantee

    | (1/T) sum_t err_t - alpha | <= (max(alpha_1, 1 - alpha_1) + gamma) / (gamma T),

which :func:`aci_error_bound` returns and the tests check on adversarial streams.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import numpy.typing as npt

from predset.quantile import conformal_quantile

FloatArray = npt.NDArray[np.float64]


def aci_error_bound(
    alpha: float, gamma: float, horizon: int, alpha_1: float | None = None
) -> float:
    """Deterministic bound on ``|average miscoverage - alpha|`` after ``horizon`` steps."""
    if gamma <= 0 or horizon < 1:
        raise ValueError("gamma must be positive and horizon >= 1")
    a1 = alpha if alpha_1 is None else alpha_1
    return (max(a1, 1.0 - a1) + gamma) / (gamma * horizon)


class AdaptiveConformal:
    """Online interval calibration with the ACI level update.

    ``window`` caps how many recent scores form the calibration set (``None`` keeps all).
    Use :meth:`threshold` to get the current score cut-off, then :meth:`update` with whether
    the realised target was covered.
    """

    def __init__(
        self, alpha: float = 0.1, gamma: float = 0.005, *, window: int | None = None
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
        if gamma <= 0:
            raise ValueError(f"gamma must be positive, got {gamma!r}")
        if window is not None and window < 1:
            raise ValueError("window must be positive")
        self.alpha = alpha
        self.gamma = gamma
        self.alpha_t = alpha
        self._scores: deque[float] = deque(maxlen=window)
        self.errors: list[float] = []

    def add_score(self, score: float) -> None:
        """Append a realised nonconformity score to the calibration pool."""
        if math.isnan(score):
            raise ValueError("score is NaN")
        self._scores.append(float(score))

    def threshold(self) -> float:
        """Score cut-off at the current level: ``+inf`` if ``alpha_t <= 0`` (covers all)."""
        if not self._scores:
            return math.inf
        if self.alpha_t <= 0.0:
            return math.inf
        if self.alpha_t >= 1.0:
            return -math.inf  # empty set / interval
        return conformal_quantile(np.fromiter(self._scores, dtype=np.float64), self.alpha_t)

    def update(self, covered: bool) -> float:
        """Apply the ACI step after observing coverage; returns the new ``alpha_t``."""
        err = 0.0 if covered else 1.0
        self.errors.append(err)
        self.alpha_t += self.gamma * (self.alpha - err)
        return self.alpha_t

    @property
    def running_miscoverage(self) -> float:
        return float(np.mean(self.errors)) if self.errors else 0.0


def run_aci_regression(
    y: npt.ArrayLike,
    pred: npt.ArrayLike,
    alpha: float = 0.1,
    gamma: float = 0.005,
    *,
    window: int | None = 200,
    warmup: int = 50,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Run ACI over a stream with a fixed point forecaster and absolute-residual scores.

    The first ``warmup`` points only seed the calibration pool. Returns the lower and upper
    bounds for the remaining points and the trajectory of ``alpha_t``.
    """
    ya = np.asarray(y, dtype=np.float64).ravel()
    pa = np.asarray(pred, dtype=np.float64).ravel()
    if ya.shape != pa.shape:
        raise ValueError(f"y and pred differ in shape: {ya.shape} vs {pa.shape}")
    if not 0 <= warmup < ya.size:
        raise ValueError("warmup must be in [0, len(y))")
    aci = AdaptiveConformal(alpha, gamma, window=window)
    for t in range(warmup):
        aci.add_score(abs(ya[t] - pa[t]))
    n = ya.size - warmup
    lower, upper, levels = np.empty(n), np.empty(n), np.empty(n)
    for i, t in enumerate(range(warmup, ya.size)):
        q = aci.threshold()
        lower[i], upper[i] = pa[t] - q, pa[t] + q
        levels[i] = aci.alpha_t
        aci.update(bool(lower[i] <= ya[t] <= upper[i]))
        aci.add_score(abs(ya[t] - pa[t]))
    return lower, upper, levels
