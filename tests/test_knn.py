import numpy as np
import pytest

from predset import KNNRegressor, MeanScale, RidgeRegression, SplitConformalRegressor
from predset.datasets import heteroscedastic
from predset.diagnostics import covered_mask, stratified_coverage
from predset.scores import NormalizedResidual


def test_k1_interpolates_training_data() -> None:
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(50, 2)), rng.normal(size=50)
    assert np.allclose(KNNRegressor(1).fit(X, y).predict(X), y)


def test_matches_naive_implementation() -> None:
    rng = np.random.default_rng(1)
    X, y, T = rng.normal(size=(120, 3)), rng.normal(size=120), rng.normal(size=(20, 3))
    got = KNNRegressor(7).fit(X, y).predict(T)
    want = [y[np.argsort(((X - t) ** 2).sum(1))[:7]].mean() for t in T]
    assert np.allclose(got, want)


def test_k_larger_than_n_averages_everything() -> None:
    m = KNNRegressor(50).fit([[0.0], [1.0], [2.0]], [1.0, 2.0, 6.0])
    assert m.predict([[10.0]])[0] == pytest.approx(3.0)


def test_knn_difficulty_model_gives_adaptive_coverage() -> None:
    alpha = 0.1
    d = heteroscedastic(9000, seed=0)
    cp = SplitConformalRegressor(
        MeanScale(RidgeRegression(1.0), KNNRegressor(40)), NormalizedResidual()
    )
    cp.fit(d.X[:3000], d.y[:3000]).calibrate(d.X[3000:6000], d.y[3000:6000])
    lo, hi = cp.predict_interval(d.X[6000:], alpha)
    covered = covered_mask(d.y[6000:], lo, hi)
    bins = stratified_coverage(covered, d.noise_scale[6000:], n_bins=4)
    assert min(b[2] for b in bins) > 0.83


def test_errors() -> None:
    with pytest.raises(ValueError):
        KNNRegressor(0)
    with pytest.raises(RuntimeError):
        KNNRegressor().predict([[0.0]])
    with pytest.raises(ValueError):
        KNNRegressor().fit([[0.0]], [1.0, 2.0])
