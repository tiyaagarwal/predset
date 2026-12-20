import numpy as np
import pytest

from predset import QuantilePair, RidgeRegression
from predset.asymmetric import AsymmetricCQR


def _skewed(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, 1))
    y = X[:, 0] + rng.exponential(scale=1.0, size=n)  # right-skewed noise
    return X, y


def test_each_tail_is_controlled_and_total_covers() -> None:
    alpha = 0.1
    below, above, n_total = 0, 0, 0
    for seed in range(8):
        X, y = _skewed(3000, seed)
        cp = AsymmetricCQR(QuantilePair(nominal_alpha=alpha))
        cp.fit(X[:1000], y[:1000]).calibrate(X[1000:2000], y[1000:2000])
        lo, hi = cp.predict_interval(X[2000:], alpha)
        below += int(np.sum(y[2000:] < lo))
        above += int(np.sum(y[2000:] > hi))
        n_total += y[2000:].size
    assert below / n_total <= alpha / 2 + 0.01
    assert above / n_total <= alpha / 2 + 0.01
    assert 1 - (below + above) / n_total >= 1 - alpha - 0.01


def test_corrections_differ_under_skew() -> None:
    X, y = _skewed(4000, 0)
    cp = AsymmetricCQR(RidgeQuantiles()).fit(X[:2000], y[:2000]).calibrate(X[2000:], y[2000:])
    q_lo, q_hi = cp.corrections(0.1)
    assert abs(q_lo - q_hi) > 0.05


class RidgeQuantiles:
    """A deliberately crude band: ridge mean +/- 1 (so the two tails need unequal fixes)."""

    def __init__(self) -> None:
        self.mean = RidgeRegression(1.0)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeQuantiles":
        self.mean.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        m = self.mean.predict(X)
        return np.column_stack([m - 1.0, m + 1.0])


def test_requires_calibration() -> None:
    with pytest.raises(RuntimeError):
        AsymmetricCQR(QuantilePair()).predict_interval([[0.0]])
