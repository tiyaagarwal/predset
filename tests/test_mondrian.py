import numpy as np
import pytest

from predset import (
    APS,
    LAC,
    RidgeRegression,
    SoftmaxRegression,
    SplitConformalClassifier,
    SplitConformalRegressor,
    interval_coverage,
)
from predset.datasets import gaussian_blobs
from predset.mondrian import ClassConditionalClassifier, MondrianConformalRegressor


def _grouped_data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group 1 is 10x noisier than group 0, so one global threshold mis-covers both."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 1))
    g = (rng.random(n) < 0.3).astype(np.intp)
    y = 2 * X[:, 0] + rng.normal(size=n) * np.where(g == 1, 1.0, 0.1)
    return X, y, g


def test_per_group_coverage_holds_where_global_threshold_fails() -> None:
    alpha = 0.1
    X, y, g = _grouped_data(6000, 0)
    Xt, yt, gt = _grouped_data(20000, 1)
    mond = MondrianConformalRegressor(SplitConformalRegressor(RidgeRegression()))
    mond.fit(X[:2000], y[:2000]).calibrate(X[2000:], y[2000:], g[2000:])
    lo, hi = mond.predict_interval(Xt, gt, alpha)
    for k in (0, 1):
        cov = interval_coverage(yt[gt == k], lo[gt == k], hi[gt == k])
        assert 0.88 <= cov <= 0.93

    plain = SplitConformalRegressor(RidgeRegression()).fit(X[:2000], y[:2000])
    plain.calibrate(X[2000:], y[2000:])
    plo, phi = plain.predict_interval(Xt, alpha)
    cov0 = interval_coverage(yt[gt == 0], plo[gt == 0], phi[gt == 0])
    cov1 = interval_coverage(yt[gt == 1], plo[gt == 1], phi[gt == 1])
    assert cov0 > 0.97 and cov1 < 0.85  # marginal coverage hides the imbalance


def test_unseen_group_is_unbounded_and_errors() -> None:
    X, y, g = _grouped_data(400, 2)
    mond = MondrianConformalRegressor(SplitConformalRegressor(RidgeRegression()))
    with pytest.raises(RuntimeError):
        mond.threshold(0, 0.1)
    mond.fit(X[:200], y[:200]).calibrate(X[200:], y[200:], g[200:])
    assert mond.threshold(7, 0.1) == np.inf
    with pytest.raises(ValueError, match="integers"):
        mond.calibrate(X[200:], y[200:], g[200:].astype(float))
    with pytest.raises(ValueError, match="group labels"):
        mond.predict_interval(X, g[:3])


def test_class_conditional_coverage_per_class() -> None:
    alpha = 0.1
    train = gaussian_blobs(1500, n_classes=4, spread=1.4, seed=0)
    cal = gaussian_blobs(6000, n_classes=4, spread=1.4, seed=1)
    test = gaussian_blobs(20000, n_classes=4, spread=1.4, seed=2)
    ccc = ClassConditionalClassifier(
        SplitConformalClassifier(SoftmaxRegression(), APS(), seed=3)
    )
    ccc.fit(train.X, train.y).calibrate(cal.X, cal.y)
    sets = ccc.predict_set(test.X, alpha)
    for k in range(4):
        hit = sets[test.y == k, k].mean()
        assert 0.88 <= hit <= 0.93, (k, hit)


def test_class_conditional_requires_calibration_and_handles_missing_class() -> None:
    train = gaussian_blobs(300, n_classes=3, seed=0)
    ccc = ClassConditionalClassifier(SplitConformalClassifier(SoftmaxRegression(), LAC()))
    ccc.fit(train.X, train.y)
    with pytest.raises(RuntimeError):
        ccc.thresholds(0.1)
    keep = train.y != 2
    ccc.calibrate(train.X[keep], train.y[keep])
    q = ccc.thresholds(0.2)
    assert q[2] == np.inf and np.isfinite(q[:2]).all()
