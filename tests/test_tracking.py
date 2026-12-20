import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from predset.datasets import drifting_stream
from predset.tracking import QuantileTracker, track_regression, tracking_error_bound


@given(
    st.lists(st.floats(0.0, 5.0), min_size=50, max_size=400),
    st.floats(0.01, 0.5),
    st.floats(0.02, 0.5),
)
@settings(max_examples=60)
def test_deterministic_bound_on_arbitrary_scores(
    scores: list[float], alpha: float, eta: float
) -> None:
    tr = QuantileTracker(alpha, eta, initial=2.5)
    for s in scores:
        tr.update(s)
    bound = tracking_error_bound(5.0, eta, len(scores))
    assert abs(tr.running_miscoverage - alpha) <= bound + 1e-9


def test_bound_holds_for_adversarial_alternation() -> None:
    tr = QuantileTracker(0.1, 0.05)
    for t in range(2000):
        tr.update(5.0 if t % 2 else 0.0)  # extremes only
    assert abs(tr.running_miscoverage - 0.1) <= tracking_error_bound(5.0, 0.05, 2000) + 1e-9


@pytest.mark.parametrize("drift", ["volatility", "level"])
def test_tracks_coverage_under_drift(drift: str) -> None:
    y, pred = drifting_stream(6000, drift=drift, seed=0)
    lo, hi, _ = track_regression(y, pred, alpha=0.1, eta=0.1)
    assert abs(np.mean((lo <= y) & (y <= hi)) - 0.9) < 0.03


def test_validation() -> None:
    with pytest.raises(ValueError):
        QuantileTracker(alpha=1.0)
    with pytest.raises(ValueError):
        QuantileTracker(eta=0.0)
    with pytest.raises(ValueError):
        QuantileTracker().update(float("nan"))
    with pytest.raises(ValueError):
        track_regression([1, 2], [1])
