import numpy as np
import pytest

from predset import RidgeRegression
from predset.datasets import heteroscedastic
from predset.predictive import SplitConformalPredictiveSystem


def _fitted(
    seed: int, n_cal: int = 1500
) -> tuple[SplitConformalPredictiveSystem, np.ndarray, np.ndarray]:
    d = heteroscedastic(500 + n_cal + 3000, seed=seed)
    cps = SplitConformalPredictiveSystem(RidgeRegression(1.0), seed=seed)
    cps.fit(d.X[:500], d.y[:500]).calibrate(d.X[500 : 500 + n_cal], d.y[500 : 500 + n_cal])
    return cps, d.X[500 + n_cal :], d.y[500 + n_cal :]


def test_pit_values_are_uniform() -> None:
    cps, X, y = _fitted(0)
    pit = cps.cdf(X, y)
    assert abs(pit.mean() - 0.5) < 0.02
    hist, _ = np.histogram(pit, bins=10, range=(0, 1))
    assert hist.min() > 0.8 * 300 and hist.max() < 1.2 * 300


def test_quantiles_are_monotone_and_cdf_is_bounded() -> None:
    cps, X, _ = _fitted(1)
    q = [cps.quantile(X[:1], p)[0] for p in np.linspace(0.05, 0.95, 19)]
    assert np.all(np.diff(q) >= 0)
    grid = np.linspace(-6, 6, 50)
    vals = cps.cdf(np.repeat(X[:1], 50, axis=0), grid)
    assert vals.shape == grid.shape and vals.min() >= 0 and vals.max() <= 1
    assert vals[-1] > 0.95 and vals[0] < 0.05


def test_interval_coverage() -> None:
    cps, X, y = _fitted(2)
    lo, hi = cps.predict_interval(X, 0.1)
    assert abs(np.mean((lo <= y) & (y <= hi)) - 0.9) < 0.02


def test_tiny_calibration_gives_infinite_tails() -> None:
    d = heteroscedastic(60, seed=0)
    cps = SplitConformalPredictiveSystem(RidgeRegression()).fit(d.X[:50], d.y[:50])
    cps.calibrate(d.X[50:], d.y[50:])
    lo, hi = cps.predict_interval(d.X[:2], 0.01)
    assert np.all(np.isinf(lo)) and np.all(np.isinf(hi))


def test_validation() -> None:
    cps = SplitConformalPredictiveSystem(RidgeRegression())
    with pytest.raises(RuntimeError):
        cps.quantile([[0.0]], 0.5)
    cps.fit([[0.0], [1.0]], [0.0, 1.0]).calibrate([[0.5]], [0.5])
    with pytest.raises(ValueError):
        cps.quantile([[0.0]], 1.0)
