"""Conformal test martingale for detecting a break in exchangeability (Vovk et al., 2003).

Every conformal guarantee in this package assumes exchangeability. This module watches the
assumption. Each new nonconformity score gets a *smoothed* conformal p-value against the
scores seen so far; under exchangeability these p-values are i.i.d. Uniform(0, 1), so the
power martingale

    M_t = M_{t-1} * eps * p_t^(eps - 1),    M_0 = 1,

is a nonnegative martingale. Ville's inequality gives ``P(sup_t M_t >= 1 / delta) <= delta``,
a false-alarm bound that holds at every time simultaneously, so the stream can be monitored
continuously without multiple-testing corrections. If scores drift upward, p-values pile up
near zero and the martingale grows exponentially.
"""

from __future__ import annotations

import bisect
import math

import numpy as np
import numpy.typing as npt


class ExchangeabilityMartingale:
    """Online power-martingale detector over a stream of nonconformity scores."""

    def __init__(self, epsilon: float = 0.5, *, delta: float = 0.01, seed: int = 0) -> None:
        if not 0.0 < epsilon < 1.0:
            raise ValueError(f"epsilon must be in (0, 1), got {epsilon!r}")
        if not 0.0 < delta < 1.0:
            raise ValueError(f"delta must be in (0, 1), got {delta!r}")
        self.epsilon = epsilon
        self.delta = delta
        self._rng = np.random.default_rng(seed)
        self._sorted: list[float] = []
        self.log_martingale = 0.0
        self.max_log_martingale = 0.0
        self.alarm_time: int | None = None
        self.n_seen = 0

    @property
    def martingale(self) -> float:
        return math.exp(min(self.log_martingale, 700.0))

    @property
    def alarmed(self) -> bool:
        return self.alarm_time is not None

    def pvalue(self, score: float) -> float:
        """Smoothed conformal p-value of ``score`` against the scores seen so far."""
        n = len(self._sorted)
        greater = n - bisect.bisect_right(self._sorted, score)
        ties = bisect.bisect_right(self._sorted, score) - bisect.bisect_left(self._sorted, score)
        theta = float(self._rng.uniform())
        return (greater + theta * (ties + 1)) / (n + 1)

    def update(self, score: float) -> float:
        """Consume one score; returns the new martingale value."""
        if math.isnan(score):
            raise ValueError("score is NaN")
        p = max(self.pvalue(score), 1e-300)
        bisect.insort(self._sorted, score)
        self.n_seen += 1
        self.log_martingale += math.log(self.epsilon) + (self.epsilon - 1.0) * math.log(p)
        self.max_log_martingale = max(self.max_log_martingale, self.log_martingale)
        if self.alarm_time is None and self.max_log_martingale >= math.log(1.0 / self.delta):
            self.alarm_time = self.n_seen
        return self.martingale


def detect_change(
    scores: npt.ArrayLike, epsilon: float = 0.5, *, delta: float = 0.01, seed: int = 0
) -> int | None:
    """Index (1-based count of scores seen) at which the first alarm fires, or ``None``."""
    mart = ExchangeabilityMartingale(epsilon, delta=delta, seed=seed)
    for s in np.asarray(scores, dtype=np.float64).ravel():
        mart.update(float(s))
        if mart.alarmed:
            return mart.alarm_time
    return None
