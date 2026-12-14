import numpy as np
import pytest

from predset.models import Regressor, RidgeRegression, as_2d


def test_ridge_recovers_linear_function_without_penalty() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = X @ np.array([1.5, -2.0, 0.5]) + 3.0
    model = RidgeRegression(alpha=0.0).fit(X, y)
    assert model.coef_ is not None
    np.testing.assert_allclose(model.coef_, [1.5, -2.0, 0.5], atol=1e-9)
    assert model.intercept_ == pytest.approx(3.0)
    np.testing.assert_allclose(model.predict(X), y, atol=1e-9)


def test_penalty_shrinks_coefficients_but_not_intercept() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 2))
    y = X @ np.array([2.0, 2.0]) + 10.0
    weak = RidgeRegression(alpha=0.0).fit(X, y)
    strong = RidgeRegression(alpha=1e6).fit(X, y)
    assert weak.coef_ is not None and strong.coef_ is not None
    assert np.abs(strong.coef_).max() < 0.01 < np.abs(weak.coef_).min()
    assert strong.intercept_ == pytest.approx(10.0, abs=0.5)


def test_one_dimensional_features_are_columns() -> None:
    model = RidgeRegression(0.0).fit([0.0, 1.0, 2.0], [1.0, 3.0, 5.0])
    np.testing.assert_allclose(model.predict([3.0]), [7.0])


def test_rank_deficient_design_does_not_crash() -> None:
    X = np.ones((10, 2))
    model = RidgeRegression(0.0).fit(X, np.arange(10.0))
    np.testing.assert_allclose(model.predict(X), np.full(10, 4.5))


def test_satisfies_protocol() -> None:
    assert isinstance(RidgeRegression(), Regressor)


def test_errors() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        RidgeRegression(-1.0)
    with pytest.raises(RuntimeError, match="not fitted"):
        RidgeRegression().predict([[1.0]])
    with pytest.raises(ValueError, match="rows"):
        RidgeRegression().fit([[1.0], [2.0]], [1.0])
    with pytest.raises(ValueError, match="zero samples"):
        RidgeRegression().fit(np.empty((0, 1)), [])
    with pytest.raises(ValueError, match="features"):
        RidgeRegression().fit([[1.0], [2.0]], [1.0, 2.0]).predict([[1.0, 2.0]])
    with pytest.raises(ValueError, match="1-D or 2-D"):
        as_2d(np.zeros((2, 2, 2)))
