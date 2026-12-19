import numpy as np
import pytest

from predset import RidgeRegression, SplitConformalRegressor, interval_coverage
from predset.datasets import covariate_shift, gaussian_shift_weights
from predset.shift import LogisticDensityRatio, WeightedConformalRegressor


def test_exact_weights_integrate_to_one_under_source() -> None:
    x = np.random.default_rng(0).normal(size=400_000)
    assert gaussian_shift_weights(x, 1.0).mean() == pytest.approx(1.0, abs=0.02)


def test_estimated_ratio_matches_truth_for_gaussian_shift() -> None:
    d_s, d_t = covariate_shift(20_000, 20_000, shift=1.0, seed=0)
    est = LogisticDensityRatio(max_weight=1e6).fit(d_s.X, d_t.X)
    grid = np.linspace(-1.5, 2.5, 9)[:, None]
    ratio = est(grid) / gaussian_shift_weights(grid, 1.0)
    assert np.all(np.abs(np.log(ratio)) < 0.15)


def test_ratio_estimator_clips_and_validates() -> None:
    d_s, d_t = covariate_shift(500, 500, shift=3.0, seed=1)
    est = LogisticDensityRatio(max_weight=5.0).fit(d_s.X, d_t.X)
    assert float(np.max(est(np.array([[6.0]])))) <= 5.0
    with pytest.raises(ValueError):
        LogisticDensityRatio(max_weight=0)
    with pytest.raises(ValueError, match="features"):
        LogisticDensityRatio().fit(np.zeros((3, 2)), np.zeros((3, 1)))
    with pytest.raises(ValueError, match="non-empty"):
        LogisticDensityRatio().fit(np.zeros((0, 1)), np.zeros((3, 1)))


def _run(shift: float, weighted: bool, seed: int) -> float:
    alpha = 0.1
    src, tgt = covariate_shift(6000, 4000, shift=shift, seed=seed)
    base = SplitConformalRegressor(RidgeRegression(alpha=0.0))
    if weighted:
        model = WeightedConformalRegressor(base, lambda X: gaussian_shift_weights(X, shift))
    else:
        model = WeightedConformalRegressor(base, lambda X: np.ones(X.shape[0]))
    model.fit(src.X[:3000], src.y[:3000]).calibrate(src.X[3000:], src.y[3000:])
    lo, hi = model.predict_interval(tgt.X, alpha)
    return interval_coverage(tgt.y, lo, hi)


def test_weighting_restores_coverage_under_shift() -> None:
    plain = np.mean([_run(1.5, False, s) for s in range(5)])
    weighted = np.mean([_run(1.5, True, s) for s in range(5)])
    assert plain < 0.86
    assert weighted >= 0.88


def test_unit_weights_match_split_conformal() -> None:
    src, tgt = covariate_shift(1000, 200, shift=0.0, seed=4)
    base = SplitConformalRegressor(RidgeRegression()).fit(src.X[:500], src.y[:500])
    base.calibrate(src.X[500:], src.y[500:])
    expected = base.predict_interval(tgt.X, 0.1)
    w = WeightedConformalRegressor(base, lambda X: np.ones(X.shape[0]))
    w.calibrate(src.X[500:], src.y[500:])
    lo, hi = w.predict_interval(tgt.X, 0.1)
    assert np.allclose(lo, expected[0]) and np.allclose(hi, expected[1])


def test_bad_weight_fn_and_uncalibrated() -> None:
    src, _ = covariate_shift(100, 0, seed=0)
    w = WeightedConformalRegressor(
        SplitConformalRegressor(RidgeRegression()), lambda X: -np.ones(X.shape[0])
    )
    with pytest.raises(RuntimeError):
        w.predict_interval(src.X)
    w.fit(src.X[:50], src.y[:50])
    with pytest.raises(ValueError, match="weight_fn"):
        w.calibrate(src.X[50:], src.y[50:])
