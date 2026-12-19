import numpy as np
import pytest

from predset import (
    CQRScore,
    QuantilePair,
    RidgeRegression,
    SplitConformalRegressor,
)
from predset.datasets import heteroscedastic
from predset.diagnostics import (
    coverage_gap,
    covered_mask,
    group_coverage,
    stratified_coverage,
    worst_slab_coverage,
)


def test_covered_mask_and_group_coverage() -> None:
    c = covered_mask([1, 2, 3, 4], [0, 0, 5, 3], [2, 1, 6, 4])
    assert c.tolist() == [True, False, False, True]
    assert group_coverage(c, [0, 0, 1, 1]) == {0: 0.5, 1: 0.5}
    assert coverage_gap(c, [0, 0, 1, 1], 0.1) == pytest.approx(0.4)


def test_stratified_bins_are_equal_count_and_ordered() -> None:
    rng = np.random.default_rng(0)
    v = rng.normal(size=103)
    bins = stratified_coverage(rng.random(103) < 0.5, v, n_bins=5)
    assert sum(b[3] for b in bins) == 103
    assert all(bins[i][1] <= bins[i + 1][0] for i in range(4))


def test_worst_slab_finds_planted_hole() -> None:
    n = 1000
    f = np.linspace(0, 1, n)
    covered = np.ones(n, dtype=bool)
    covered[400:480] = False  # an 8% hole
    s = worst_slab_coverage(covered, f, delta=0.08)
    assert s.coverage == 0.0
    assert 0.39 <= s.lo <= 0.41 and 0.47 <= s.hi <= 0.49
    assert worst_slab_coverage(np.ones(n), f, 0.1).coverage == 1.0


def test_validation() -> None:
    with pytest.raises(ValueError):
        group_coverage([True], [0, 1])
    with pytest.raises(ValueError, match="n_bins"):
        stratified_coverage([True, False], [0.0, 1.0], n_bins=3)
    with pytest.raises(ValueError, match="delta"):
        worst_slab_coverage([True], [0.0], delta=0.0)
    with pytest.raises(ValueError, match="empty"):
        group_coverage([], [])


def test_cqr_has_better_worst_slab_coverage_than_absolute_residual() -> None:
    alpha = 0.1
    tr, ca, te = (heteroscedastic(n, seed=s) for n, s in ((2000, 0), (3000, 1), (20000, 2)))

    def feats(X: np.ndarray) -> np.ndarray:
        return np.hstack([X, X**2, X**3, np.sin(2 * X)])

    split = SplitConformalRegressor(RidgeRegression()).fit(feats(tr.X), tr.y)
    split.calibrate(feats(ca.X), ca.y)
    lo, hi = split.predict_interval(feats(te.X), alpha)
    slab_split = worst_slab_coverage(covered_mask(te.y, lo, hi), te.X[:, 0], 0.1)

    cqr = SplitConformalRegressor(QuantilePair(nominal_alpha=alpha), CQRScore())
    cqr.fit(feats(tr.X), tr.y)
    cqr.calibrate(feats(ca.X), ca.y)
    lo, hi = cqr.predict_interval(feats(te.X), alpha)
    slab_cqr = worst_slab_coverage(covered_mask(te.y, lo, hi), te.X[:, 0], 0.1)
    assert slab_cqr.coverage > slab_split.coverage
