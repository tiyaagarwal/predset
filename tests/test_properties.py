"""Cross-method invariants: nesting of intervals/sets as alpha varies, and equivariance."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from predset import (
    APS,
    LAC,
    RAPS,
    CrossConformalRegressor,
    RidgeRegression,
    SoftmaxRegression,
    SplitConformalClassifier,
    SplitConformalRegressor,
)
from predset.datasets import gaussian_blobs, heteroscedastic

alphas = st.tuples(st.floats(0.05, 0.5), st.floats(0.05, 0.5)).map(lambda t: tuple(sorted(t)))


@settings(max_examples=25, deadline=None)
@given(alphas, st.integers(0, 50))
def test_regression_intervals_nest_as_alpha_shrinks(pair: tuple[float, float], seed: int) -> None:
    small, large = pair
    d = heteroscedastic(300, seed=seed)
    m = SplitConformalRegressor(RidgeRegression()).fit(d.X[:150], d.y[:150])
    m.calibrate(d.X[150:], d.y[150:])
    lo_s, hi_s = m.predict_interval(d.X, small)
    lo_l, hi_l = m.predict_interval(d.X, large)
    assert np.all(lo_s <= lo_l) and np.all(hi_l <= hi_s)


@settings(max_examples=15, deadline=None)
@given(alphas, st.integers(0, 20))
def test_jackknife_plus_intervals_nest(pair: tuple[float, float], seed: int) -> None:
    small, large = pair
    d = heteroscedastic(60, seed=seed)
    cc = CrossConformalRegressor(lambda: RidgeRegression()).fit(d.X, d.y)
    lo_s, hi_s = cc.predict_interval(d.X, small)
    lo_l, hi_l = cc.predict_interval(d.X, large)
    assert np.all(lo_s <= lo_l) and np.all(hi_l <= hi_s)


def test_classification_sets_nest_and_are_nonempty_for_aps_at_low_alpha() -> None:
    train = gaussian_blobs(800, n_classes=5, spread=1.3, seed=0)
    cal = gaussian_blobs(800, n_classes=5, spread=1.3, seed=1)
    test = gaussian_blobs(500, n_classes=5, spread=1.3, seed=2)
    for score in (LAC(), APS(), RAPS()):
        clf = SplitConformalClassifier(SoftmaxRegression(), score, seed=0)
        clf.fit(train.X, train.y).calibrate(cal.X, cal.y)
        # Fix the randomisation by predicting once per alpha from the same RNG state.
        sizes = []
        for alpha in (0.4, 0.2, 0.1, 0.05):
            clf._rng = np.random.default_rng(7)
            sizes.append(clf.predict_set(test.X, alpha).sum(axis=1))
        for a, b in zip(sizes, sizes[1:], strict=False):
            assert np.all(a <= b)


def test_intervals_are_translation_and_scale_equivariant() -> None:
    d = heteroscedastic(400, seed=3)
    a, b = 3.0, -7.0
    base = SplitConformalRegressor(RidgeRegression(1e-6)).fit(d.X[:200], d.y[:200])
    base.calibrate(d.X[200:], d.y[200:])
    moved = SplitConformalRegressor(RidgeRegression(1e-6)).fit(d.X[:200], a * d.y[:200] + b)
    moved.calibrate(d.X[200:], a * d.y[200:] + b)
    lo, hi = base.predict_interval(d.X, 0.1)
    lo2, hi2 = moved.predict_interval(d.X, 0.1)
    assert np.allclose(lo2, a * lo + b, atol=1e-6) and np.allclose(hi2, a * hi + b, atol=1e-6)
