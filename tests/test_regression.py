import math

import numpy as np
import numpy.typing as npt
import pytest

from predset.datasets import heteroscedastic
from predset.metrics import interval_coverage
from predset.models import RidgeRegression
from predset.regression import SplitConformalRegressor

FloatArray = npt.NDArray[np.float64]


def _one_trial(seed: int, n_calib: int, alpha: float, n_test: int = 200) -> float:
    data = heteroscedastic(200 + n_calib + n_test, seed=seed)
    X, y = data.X, data.y
    cp = SplitConformalRegressor(RidgeRegression(1.0))
    cp.fit(X[:200], y[:200]).calibrate(X[200 : 200 + n_calib], y[200 : 200 + n_calib])
    lo, hi = cp.predict_interval(X[200 + n_calib :], alpha)
    return interval_coverage(y[200 + n_calib :], lo, hi)


@pytest.mark.parametrize(("n_calib", "alpha"), [(99, 0.1), (19, 0.05), (250, 0.2)])
def test_average_coverage_matches_exact_finite_sample_value(n_calib: int, alpha: float) -> None:
    # For continuous scores, E[coverage] = ceil((n+1)(1-alpha)) / (n+1) exactly, which lies
    # in [1 - alpha, 1 - alpha + 1/(n+1)). The model is deliberately misspecified
    # (linear fit to a sine with heteroscedastic noise): validity does not depend on it.
    expected = math.ceil((n_calib + 1) * (1 - alpha) - 1e-9) / (n_calib + 1)
    assert 1 - alpha <= expected < 1 - alpha + 1 / (n_calib + 1)
    covs = np.array([_one_trial(seed, n_calib, alpha) for seed in range(400)])
    stderr = covs.std(ddof=1) / math.sqrt(covs.size)
    assert abs(covs.mean() - expected) < 4 * stderr + 1e-3


def test_too_small_calibration_set_gives_infinite_intervals() -> None:
    data = heteroscedastic(30, seed=0)
    cp = SplitConformalRegressor(RidgeRegression()).fit(data.X[:20], data.y[:20])
    cp.calibrate(data.X[20:], data.y[20:])  # n = 10 < 1/alpha - 1 for alpha = 0.05
    lo, hi = cp.predict_interval(data.X[:3], alpha=0.05)
    assert np.all(np.isneginf(lo)) and np.all(np.isposinf(hi))


def test_intervals_are_centred_and_nested_in_alpha() -> None:
    data = heteroscedastic(500, seed=1)
    cp = SplitConformalRegressor(RidgeRegression()).fit(data.X[:250], data.y[:250])
    cp.calibrate(data.X[250:], data.y[250:])
    assert cp.n_calibration == 250
    pred = cp.predict(data.X[:5])
    lo90, hi90 = cp.predict_interval(data.X[:5], 0.1)
    lo50, hi50 = cp.predict_interval(data.X[:5], 0.5)
    np.testing.assert_allclose((lo90 + hi90) / 2, pred)
    assert np.all(lo90 <= lo50) and np.all(hi50 <= hi90)


class _ConstantModel:
    """A deliberately useless model: validity must hold anyway."""

    def fit(self, X: FloatArray, y: FloatArray) -> object:
        return self

    def predict(self, X: FloatArray) -> FloatArray:
        return np.zeros(X.shape[0])


def test_any_model_is_valid_even_a_constant() -> None:
    covs = []
    for seed in range(200):
        data = heteroscedastic(300, seed=seed)
        cp = SplitConformalRegressor(_ConstantModel()).calibrate(data.X[:99], data.y[:99])
        lo, hi = cp.predict_interval(data.X[99:], 0.2)
        covs.append(interval_coverage(data.y[99:], lo, hi))
    assert float(np.mean(covs)) == pytest.approx(0.8, abs=0.01)


def test_errors() -> None:
    cp = SplitConformalRegressor(RidgeRegression())
    with pytest.raises(RuntimeError, match="calibrate"):
        cp.predict_interval([[0.0]])
    assert cp.n_calibration == 0
    with pytest.raises(ValueError, match="rows"):
        cp.fit([[0.0], [1.0]], [0.0])
    with pytest.raises(ValueError, match="NaN"):
        cp.fit([[0.0]], [float("nan")])
    cp.fit([[0.0], [1.0]], [0.0, 1.0])
    with pytest.raises(ValueError, match="empty"):
        cp.calibrate(np.empty((0, 1)), [])
