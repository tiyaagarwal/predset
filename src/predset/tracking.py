"""Quantile tracking for online conformal prediction (the proportional term of conformal PID).

Instead of re-ranking a calibration pool, track the score threshold directly with online
(sub)gradient descent on the pinball loss:

    q_{t+1} = q_t + eta * (err_t - alpha),    err_t = 1[score_t > q_t].

If every score lies in ``[0, B]`` and ``q_1`` is in ``[0, B]``, the iterate stays in
``[-eta * alpha, B + eta * (1 - alpha)]`` and telescoping gives the deterministic bound

    | (1/T) sum_t err_t - alpha | <= (B + eta) / (eta * T),

for arbitrary (even adversarial) score sequences. Memory is O(1): no score pool is kept.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def tracking_error_bound(score_bound: float, eta: float, horizon: int) -> float:
    """Deterministic bound on ``|average miscoverage - alpha|`` for scores in ``[0, B]``."""
    if score_bound <= 0 or eta <= 0 or horizon < 1:
        raise ValueError("score_bound and eta must be positive and horizon >= 1")
    return (score_bound + eta) / (eta * horizon)


class QuantileTracker:
    """Online threshold ``q_t`` whose long-run miscoverage converges to ``alpha``."""

    def __init__(self, alpha: float = 0.1, eta: float = 0.05, *, initial: float = 0.0) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
        if eta <= 0:
            raise ValueError(f"eta must be positive, got {eta!r}")
        self.alpha = alpha
        self.eta = eta
        self.q = float(initial)
        self.errors: list[float] = []

    def update(self, score: float) -> float:
        """Observe the realised score at the current threshold; return the new threshold."""
        if np.isnan(score):
            raise ValueError("score is NaN")
        err = 1.0 if score > self.q else 0.0
        self.errors.append(err)
        self.q += self.eta * (err - self.alpha)
        return self.q

    @property
    def running_miscoverage(self) -> float:
        return float(np.mean(self.errors)) if self.errors else 0.0


def track_regression(
    y: npt.ArrayLike, pred: npt.ArrayLike, alpha: float = 0.1, eta: float = 0.05
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Run the tracker over a stream with absolute-residual scores.

    Returns ``(lower, upper, thresholds)`` where interval ``t`` uses the threshold set before
    ``y_t`` was seen.
    """
    ya = np.asarray(y, dtype=np.float64).ravel()
    pa = np.asarray(pred, dtype=np.float64).ravel()
    if ya.shape != pa.shape:
        raise ValueError(f"y and pred differ in shape: {ya.shape} vs {pa.shape}")
    tracker = QuantileTracker(alpha, eta)
    q = np.empty(ya.size)
    for t in range(ya.size):
        q[t] = tracker.q
        tracker.update(abs(ya[t] - pa[t]))
    return pa - q, pa + q, q
