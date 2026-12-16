import numpy as np
import pytest

from predset.datasets import heteroscedastic
from predset.models import QuantileRegression, RidgeRegression, pinball_loss, polynomial_features


def test_pinball_loss_known_values() -> None:
    assert pinball_loss([1.0, 3.0], [2.0, 2.0], 0.5) == pytest.approx(0.5)
    # Under-prediction costs tau per unit, over-prediction costs 1 - tau.
    assert pinball_loss([2.0], [1.0], 0.9) == pytest.approx(0.9)
    assert pinball_loss([1.0], [2.0], 0.9) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        pinball_loss([1.0], [1.0], 1.0)


def test_median_regression_recovers_line_despite_outliers() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 400)
    y = 2.0 * x + 1.0 + rng.normal(scale=0.05, size=400)
    y[:20] += 100.0  # gross outliers wreck least squares but not the median
    qr = QuantileRegression(0.5).fit(x, y)
    ols = RidgeRegression(0.0).fit(x, y)
    assert qr.coef_ is not None and abs(qr.coef_[0] - 2.0) < 0.15
    assert abs(qr.intercept_ - 1.0) < 0.15
    assert ols.coef_ is not None and abs(ols.intercept_ - 1.0) > 2.0


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.9])
def test_training_fraction_below_prediction_is_close_to_tau(tau: float) -> None:
    data = heteroscedastic(2000, seed=3)
    X = polynomial_features(data.X, 3)
    qr = QuantileRegression(tau).fit(X, data.y)
    below = float(np.mean(data.y <= qr.predict(X)))
    assert abs(below - tau) < 0.02


def test_fit_is_a_local_minimum_of_pinball_loss() -> None:
    data = heteroscedastic(500, seed=4)
    X = polynomial_features(data.X, 2)
    qr = QuantileRegression(0.8).fit(X, data.y)
    best = pinball_loss(data.y, qr.predict(X), 0.8)
    rng = np.random.default_rng(0)
    assert qr.coef_ is not None
    for _ in range(25):
        other = QuantileRegression(0.8)
        other.coef_ = qr.coef_ + rng.normal(scale=0.05, size=qr.coef_.shape)
        other.intercept_ = qr.intercept_ + rng.normal(scale=0.05)
        assert pinball_loss(data.y, other.predict(X), 0.8) >= best - 1e-4


def test_quantile_regression_validation() -> None:
    with pytest.raises(ValueError):
        QuantileRegression(0.0)
    with pytest.raises(RuntimeError):
        QuantileRegression().predict([[1.0]])
    with pytest.raises(ValueError):
        QuantileRegression().fit([[1.0], [2.0]], [1.0])
    with pytest.raises(ValueError):
        polynomial_features([[1.0]], 0)
    assert polynomial_features([[2.0, 3.0]], 2).tolist() == [[2.0, 3.0, 4.0, 9.0]]
