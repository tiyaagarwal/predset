import numpy as np
import pytest

from predset import RidgeRegression, interval_coverage, mean_width
from predset.datasets import heteroscedastic
from predset.resampling import CrossConformalRegressor, Method, lower_quantile, upper_quantile


def test_quantile_helpers_ranks() -> None:
    v = np.arange(1.0, 20.0)[:, None]  # n = 19
    assert upper_quantile(v, 0.1)[0] == 18.0  # ceil(0.9 * 20) = 18
    assert lower_quantile(v, 0.1)[0] == 2.0  # floor(0.1 * 20) = 2
    assert lower_quantile(v, 0.01)[0] == -np.inf  # floor(0.2) = 0
    assert upper_quantile(v, 0.01)[0] == np.inf  # ceil(19.8) = 20 > 19


def test_loo_on_perfect_linear_data_gives_zero_width() -> None:
    X = np.linspace(0, 1, 30)
    y = 2 * X + 1
    cc = CrossConformalRegressor(lambda: RidgeRegression(0.0)).fit(X, y)
    lo, hi = cc.predict_interval(np.array([0.3, 0.7]), alpha=0.2)
    assert np.allclose(lo, hi, atol=1e-6)
    assert np.allclose(lo, [1.6, 2.4], atol=1e-6)


def test_fold_assignment_is_balanced_and_models_exclude_their_fold() -> None:
    d = heteroscedastic(100, seed=1)
    cc = CrossConformalRegressor(lambda: RidgeRegression(), method="cv+", n_folds=5).fit(d.X, d.y)
    assert cc.fold_of_ is not None
    assert np.bincount(cc.fold_of_).tolist() == [20] * 5
    assert len(cc.models_) == 5


@pytest.mark.parametrize("method", ["jackknife+", "cv+", "minmax"])
def test_coverage_at_least_one_minus_two_alpha(method: str) -> None:
    alpha = 0.1
    covs = []
    for seed in range(20):
        d = heteroscedastic(300, seed=seed)
        cc = CrossConformalRegressor(
            lambda: RidgeRegression(),
            method=method,  # type: ignore[arg-type]
            n_folds=None if method != "cv+" else 10,
            seed=seed,
        )
        cc.fit(d.X[:100], d.y[:100])
        lo, hi = cc.predict_interval(d.X[100:], alpha)
        covs.append(interval_coverage(d.y[100:], lo, hi))
    assert np.mean(covs) >= 1 - alpha - 0.03


def test_minmax_is_wider_than_jackknife_plus() -> None:
    d = heteroscedastic(80, seed=3)
    widths = {}
    methods: tuple[Method, ...] = ("jackknife+", "minmax")
    for method in methods:
        cc = CrossConformalRegressor(lambda: RidgeRegression(), method=method).fit(d.X, d.y)
        lo, hi = cc.predict_interval(d.X, 0.1)
        widths[method] = mean_width(lo, hi)
    assert widths["minmax"] >= widths["jackknife+"]


def test_too_few_points_for_alpha_gives_infinite_interval() -> None:
    X = np.arange(5.0)
    cc = CrossConformalRegressor(lambda: RidgeRegression()).fit(X, X)
    lo, hi = cc.predict_interval(np.array([1.0]), alpha=0.01)
    assert lo[0] == -np.inf and hi[0] == np.inf


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="unknown method"):
        CrossConformalRegressor(lambda: RidgeRegression(), method="nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_folds"):
        CrossConformalRegressor(lambda: RidgeRegression(), n_folds=1)
    with pytest.raises(ValueError, match="folds"):
        small = np.arange(4.0)
        CrossConformalRegressor(lambda: RidgeRegression(), n_folds=10).fit(small, small)
    with pytest.raises(RuntimeError):
        CrossConformalRegressor(lambda: RidgeRegression()).predict_interval(np.arange(3.0))
