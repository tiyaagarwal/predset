import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from predset.quantile import (
    conformal_quantile,
    conformal_rank,
    weighted_conformal_quantile,
    weighted_conformal_quantiles,
)

alphas = st.floats(min_value=0.01, max_value=0.99)
score_lists = st.lists(
    st.floats(min_value=-1e6, max_value=1e6, allow_nan=False), min_size=1, max_size=200
)


def test_rank_matches_textbook_values() -> None:
    assert conformal_rank(19, 0.05) == 19  # (20)(0.95) = 19 exactly
    assert conformal_rank(99, 0.1) == 90
    assert conformal_rank(100, 0.1) == 91  # ceil(90.9)
    assert conformal_rank(9, 0.05) == 10  # too small -> n + 1 (infinite)


def test_too_few_scores_gives_infinity() -> None:
    assert conformal_quantile([1.0, 2.0, 3.0], 0.1) == math.inf
    assert conformal_quantile([], 0.5) == math.inf


def test_quantile_picks_the_expected_order_statistic() -> None:
    scores = np.arange(1.0, 100.0)  # 1..99, n = 99
    assert conformal_quantile(scores[::-1], 0.1) == 90.0


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_rejects_bad_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        conformal_quantile([1.0, 2.0], alpha)


def test_rejects_nan_scores() -> None:
    with pytest.raises(ValueError, match="NaN"):
        conformal_quantile([1.0, float("nan")], 0.5)


def test_rejects_negative_n() -> None:
    with pytest.raises(ValueError):
        conformal_rank(-1, 0.1)


@given(score_lists, alphas)
def test_quantile_is_a_calibration_score_or_infinite(scores: list[float], alpha: float) -> None:
    q = conformal_quantile(scores, alpha)
    assert q == math.inf or q in scores


@given(score_lists, alphas)
def test_empirical_coverage_of_calibration_set(scores: list[float], alpha: float) -> None:
    # At least ceil((n+1)(1-alpha)) - 1 >= (n+1)(1-alpha) - 1 calibration scores are <= q.
    q = conformal_quantile(scores, alpha)
    n = len(scores)
    covered = sum(s <= q for s in scores)
    assert covered >= (n + 1) * (1 - alpha) - 1 - 1e-9


@given(score_lists, alphas, alphas)
def test_quantile_is_monotone_in_alpha(scores: list[float], a: float, b: float) -> None:
    lo, hi = sorted((a, b))
    assert conformal_quantile(scores, lo) >= conformal_quantile(scores, hi)


@given(score_lists, alphas)
def test_equal_weights_reduce_to_unweighted(scores: list[float], alpha: float) -> None:
    w = np.ones(len(scores))
    assert weighted_conformal_quantile(scores, w, 1.0, alpha) == conformal_quantile(scores, alpha)


def test_weights_shift_the_quantile_towards_heavy_points() -> None:
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    light = weighted_conformal_quantile(scores, [1, 1, 1, 1], 0.0, 0.5)
    heavy_low = weighted_conformal_quantile(scores, [10, 1, 1, 1], 0.0, 0.5)
    assert heavy_low == 1.0 < light


def test_heavy_test_weight_forces_infinity() -> None:
    assert weighted_conformal_quantile([1.0, 2.0], [1.0, 1.0], 100.0, 0.1) == math.inf


@pytest.mark.parametrize(
    ("weights", "test_weight", "match"),
    [([1.0], 1.0, "shape"), ([-1.0, 1.0], 1.0, "non-negative"), ([0.0, 0.0], 0.0, "zero")],
)
def test_weighted_validation(weights: list[float], test_weight: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        weighted_conformal_quantile([1.0, 2.0], weights, test_weight, 0.1)


def test_weighted_rejects_nan() -> None:
    with pytest.raises(ValueError, match="NaN"):
        weighted_conformal_quantile([float("nan")], [1.0], 1.0, 0.1)


def test_vectorised_weighted_quantiles_match_scalar_version() -> None:
    rng = np.random.default_rng(0)
    s = rng.normal(size=60)
    w = rng.exponential(size=60)
    tw = rng.exponential(size=25)
    for alpha in (0.05, 0.2, 0.5):
        expected = [weighted_conformal_quantile(s, w, t, alpha) for t in tw]
        assert np.array_equal(weighted_conformal_quantiles(s, w, tw, alpha), expected)
    assert weighted_conformal_quantiles(s, w, [1e9], 0.0001)[0] == np.inf
