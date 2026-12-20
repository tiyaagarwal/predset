import time

import numpy as np
import pytest

from predset import CrossConformalRegressor, RidgeRegression
from predset.datasets import heteroscedastic
from predset.fast_jackknife import RidgeJackknifePlus


@pytest.mark.parametrize("ridge_alpha", [0.0, 0.5, 10.0])
def test_matches_explicit_refitting(ridge_alpha: float) -> None:
    data = heteroscedastic(80, seed=4)
    Xt = heteroscedastic(15, seed=5).X
    slow = CrossConformalRegressor(lambda: RidgeRegression(ridge_alpha)).fit(data.X, data.y)
    fast = RidgeJackknifePlus(ridge_alpha).fit(data.X, data.y)
    lo_s, hi_s = slow.predict_interval(Xt, alpha=0.1)
    lo_f, hi_f = fast.predict_interval(Xt, alpha=0.1)
    assert np.allclose(lo_s, lo_f, atol=1e-8) and np.allclose(hi_s, hi_f, atol=1e-8)


def test_loo_residuals_match_refit() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(size=40)
    fast = RidgeJackknifePlus(1.0).fit(X, y)
    assert fast.loo_residuals_ is not None
    for i in (0, 7, 39):
        keep = np.arange(40) != i
        m = RidgeRegression(1.0).fit(X[keep], y[keep])
        assert fast.loo_residuals_[i] == pytest.approx(abs(y[i] - m.predict(X[i : i + 1])[0]))


def test_much_faster_than_refitting() -> None:
    data = heteroscedastic(600, seed=1)
    t0 = time.perf_counter()
    RidgeJackknifePlus(1.0).fit(data.X, data.y).predict_interval(data.X[:50])
    fast = time.perf_counter() - t0
    t0 = time.perf_counter()
    CrossConformalRegressor(lambda: RidgeRegression(1.0)).fit(data.X, data.y).predict_interval(
        data.X[:50]
    )
    assert fast < time.perf_counter() - t0


def test_errors() -> None:
    with pytest.raises(RuntimeError):
        RidgeJackknifePlus().predict_interval([[0.0]])
    with pytest.raises(ValueError):
        RidgeJackknifePlus(-1.0)
    with pytest.raises(ValueError):
        RidgeJackknifePlus().fit([[1.0], [2.0]], [1.0])
