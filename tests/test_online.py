import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from predset.datasets import drifting_stream
from predset.online import AdaptiveConformal, aci_error_bound, run_aci_regression


def _coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, warmup: int) -> float:
    return float(np.mean((lo <= y[warmup:]) & (y[warmup:] <= hi)))


def test_alpha_update_rule() -> None:
    aci = AdaptiveConformal(0.1, 0.05)
    assert aci.update(covered=False) == pytest.approx(0.1 + 0.05 * (0.1 - 1.0))
    assert aci.update(covered=True) == pytest.approx(0.1 - 0.045 + 0.05 * 0.1)


def test_threshold_edge_levels() -> None:
    aci = AdaptiveConformal(0.1, 0.5)
    assert aci.threshold() == math.inf  # no scores yet
    for s in (1.0, 2.0, 3.0):
        aci.add_score(s)
    aci.alpha_t = 0.0
    assert aci.threshold() == math.inf
    aci.alpha_t = 1.0
    assert aci.threshold() == -math.inf
    with pytest.raises(ValueError):
        aci.add_score(float("nan"))


def test_window_forgets_old_scores() -> None:
    aci = AdaptiveConformal(0.5, 0.01, window=3)
    for s in (100.0, 1.0, 2.0, 3.0):
        aci.add_score(s)
    assert aci.threshold() <= 3.0


@pytest.mark.parametrize("drift", ["volatility", "level", "none"])
def test_long_run_coverage_under_drift_meets_deterministic_bound(drift: str) -> None:
    y, pred = drifting_stream(20_000, drift=drift, seed=0)
    gamma, alpha, warmup = 0.01, 0.1, 100
    lo, hi, _ = run_aci_regression(y, pred, alpha, gamma, window=300, warmup=warmup)
    miss = 1.0 - _coverage(y, lo, hi, warmup)
    assert abs(miss - alpha) <= aci_error_bound(alpha, gamma, y.size - warmup)


def test_aci_beats_static_split_conformal_under_volatility_drift() -> None:
    y, pred = drifting_stream(10_000, drift="volatility", seed=1)
    q_static = float(np.quantile(np.abs(y[:500]), 0.9))  # calibrated while volatility is low
    static_cov = float(np.mean(np.abs(y[500:]) <= q_static))
    lo, hi, _ = run_aci_regression(y, pred, 0.1, 0.01, window=300, warmup=500)
    assert static_cov < 0.6
    assert _coverage(y, lo, hi, 500) > 0.88


@settings(max_examples=40, deadline=None)
@given(
    st.lists(st.booleans(), min_size=1, max_size=400),
    st.floats(0.02, 0.5),
    st.floats(0.005, 0.2),
)
def test_bound_holds_for_arbitrary_coverage_sequences(
    covered: list[bool], alpha: float, gamma: float
) -> None:
    """The ACI bound is deterministic: it holds even when coverage outcomes are adversarial,
    provided alpha_t only leaves [0, 1] in the direction that forces a covered/uncovered step."""
    aci = AdaptiveConformal(alpha, gamma)
    for c in covered:
        # Respect the structural constraint: at alpha_t <= 0 the set is everything (covered),
        # at alpha_t >= 1 it is empty (miss).
        if aci.alpha_t <= 0:
            c = True
        elif aci.alpha_t >= 1:
            c = False
        aci.update(c)
    bound = aci_error_bound(alpha, gamma, len(covered))
    assert abs(aci.running_miscoverage - alpha) <= bound + 1e-9


def test_validation() -> None:
    with pytest.raises(ValueError):
        AdaptiveConformal(0.0)
    with pytest.raises(ValueError):
        AdaptiveConformal(0.1, gamma=0)
    with pytest.raises(ValueError):
        AdaptiveConformal(window=0)
    with pytest.raises(ValueError):
        aci_error_bound(0.1, 0.0, 10)
    with pytest.raises(ValueError, match="warmup"):
        run_aci_regression(np.zeros(5), np.zeros(5), warmup=5)
    with pytest.raises(ValueError, match="drift"):
        drifting_stream(10, drift="nope")
