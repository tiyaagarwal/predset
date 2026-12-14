import math

import numpy as np
import pytest

from predset.datasets import heteroscedastic, train_calib_test_split
from predset.metrics import interval_coverage, interval_score, mean_width


def test_coverage_counts_closed_intervals() -> None:
    y = [0.0, 1.0, 2.0, 3.0]
    assert interval_coverage(y, [0.0] * 4, [1.0] * 4) == 0.5


def test_width_and_unbounded_width() -> None:
    assert mean_width([0.0, 1.0], [2.0, 2.0]) == 1.5
    assert mean_width([-math.inf], [0.0]) == math.inf


def test_interval_score_penalises_misses() -> None:
    # Covered: score is width. Missed by 1 at alpha=0.1: width + 20.
    assert interval_score([0.5], [0.0], [1.0], 0.1) == pytest.approx(1.0)
    assert interval_score([2.0], [0.0], [1.0], 0.1) == pytest.approx(21.0)
    assert interval_score([-1.0], [0.0], [1.0], 0.5) == pytest.approx(5.0)


def test_metric_validation() -> None:
    with pytest.raises(ValueError, match="shape"):
        interval_coverage([1.0], [0.0, 0.0], [1.0])
    with pytest.raises(ValueError, match="empty"):
        mean_width([], [])
    with pytest.raises(ValueError, match="alpha"):
        interval_score([1.0], [0.0], [1.0], 0.0)


def test_heteroscedastic_noise_matches_declared_scale() -> None:
    data = heteroscedastic(20000, n_features=2, seed=3)
    assert data.X.shape == (20000, 2)
    assert np.all(np.abs(data.X) <= 2.0)
    mean = np.sin(2 * data.X[:, 0]) + data.X @ np.array([1.0, -1.0]) / 2
    z = (data.y - mean) / data.noise_scale
    assert abs(float(z.mean())) < 0.03
    assert float(z.std()) == pytest.approx(1.0, abs=0.03)


def test_heteroscedastic_is_reproducible_and_validates() -> None:
    a, b = heteroscedastic(10, seed=1), heteroscedastic(10, seed=1)
    np.testing.assert_array_equal(a.y, b.y)
    with pytest.raises(ValueError):
        heteroscedastic(10, n_features=0)


def test_split_is_a_disjoint_partition() -> None:
    tr, ca, te = train_calib_test_split(5, 3, 2, seed=0)
    assert (len(tr), len(ca), len(te)) == (5, 3, 2)
    assert sorted(np.concatenate([tr, ca, te]).tolist()) == list(range(10))
