import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from predset.venn_abers import VennAbers, pool_adjacent_violators


def test_pav_is_monotone_and_preserves_mean() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    fit = pool_adjacent_violators(y)
    assert np.all(np.diff(fit) >= -1e-12)
    assert fit.mean() == pytest.approx(y.mean())


def test_pav_known_example() -> None:
    fit = pool_adjacent_violators(np.array([1.0, 3.0, 2.0, 4.0]))
    assert fit.tolist() == [1.0, 2.5, 2.5, 4.0]


@given(st.lists(st.floats(-10, 10), min_size=1, max_size=40))
@settings(max_examples=50)
def test_pav_idempotent_on_monotone_output(values: list[float]) -> None:
    fit = pool_adjacent_violators(np.array(values))
    assert np.allclose(pool_adjacent_violators(fit), fit)


def test_interval_ordered_and_in_unit_range() -> None:
    rng = np.random.default_rng(1)
    s = rng.uniform(size=300)
    y = (rng.uniform(size=300) < s).astype(float)
    p0, p1 = VennAbers().fit(s, y).predict_interval(np.linspace(0, 1, 25))
    assert np.all(p0 <= p1) and p0.min() >= 0 and p1.max() <= 1


def test_calibrates_overconfident_scores() -> None:
    rng = np.random.default_rng(2)
    true_p = rng.uniform(0.2, 0.8, size=4000)
    y = (rng.uniform(size=4000) < true_p).astype(float)
    overconfident = 1.0 / (1.0 + np.exp(-4.0 * np.log(true_p / (1 - true_p))))
    va = VennAbers().fit(overconfident[:2000], y[:2000])
    p = va.predict_proba(overconfident[2000:])
    err_raw = np.mean((overconfident[2000:] - true_p[2000:]) ** 2)
    err_cal = np.mean((p - true_p[2000:]) ** 2)
    assert err_cal < err_raw / 3


def test_interval_narrows_with_more_data() -> None:
    rng = np.random.default_rng(3)

    def width(n: int) -> float:
        s = rng.uniform(size=n)
        y = (rng.uniform(size=n) < s).astype(float)
        p0, p1 = VennAbers().fit(s, y).predict_interval([0.5])
        return float(p1[0] - p0[0])

    assert width(2000) < width(30)


def test_validation() -> None:
    with pytest.raises(ValueError):
        VennAbers().fit([0.1, 0.2], [0, 2])
    with pytest.raises(ValueError):
        VennAbers().fit([0.1], [0, 1])
    with pytest.raises(RuntimeError):
        VennAbers().predict_proba([0.5])


def test_shared_positions_match_one_at_a_time() -> None:
    rng = np.random.default_rng(5)
    s = np.round(rng.uniform(size=120), 1)  # many ties and repeated insertion positions
    y = (rng.uniform(size=120) < s).astype(float)
    va = VennAbers().fit(s, y)
    batch = va.predict_interval(np.array([0.0, 0.3, 0.3, 0.7, 1.0, 0.7]))
    for j, t in enumerate([0.0, 0.3, 0.3, 0.7, 1.0, 0.7]):
        single = va.predict_interval([t])
        assert batch[0][j] == single[0][0] and batch[1][j] == single[1][0]
